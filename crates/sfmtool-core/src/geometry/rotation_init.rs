// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Far-field rotation initialization ([`rotation_init`]).
//!
//! Builds an initial multi-camera reconstruction from cluster tracks by using
//! the two point populations for what each observes: parallax-free
//! (far-field) correspondences fix rotations between arbitrary image pairs
//! through conjugate homographies `H = K R K⁻¹`, independent of baseline;
//! parallax-bearing (near-field) correspondences then supply the metric side —
//! a seed baseline, structure, and translation growth — with rotations held.
//! Four stages, in order: the rotation edge graph and global rotations, which
//! are the rotation-only start's
//! [`homography_rotation_edges`](crate::geometry::rotation_only::homography_rotation_edges())
//! and
//! [`average_rotations`](crate::geometry::rotation_only::average_rotations())
//! (`specs/core/geometry/rotation-only-start.md`), then the seed baseline and
//! its structure (`seed_baseline`), and rotation-locked translation growth.
//!
//! Everything runs in the canonical camera frame (the camera looks along
//! `−Z`). The pair table pass and all selections are deterministic, and the
//! RANSAC estimator derives its sampling from the input seed, so identical
//! inputs and seed reproduce identical output.
//!
//! See `specs/core/geometry/rotation-init.md` for the design.

use nalgebra::{Matrix3, Point3, Rotation3, UnitQuaternion, Vector3};

use crate::camera::CameraModel;
use crate::geometry::bundle_adjust::{
    bundle_adjust, BaCameras, FreePointPolicy, DEFAULT_PROTECTED_LOSS_SCALE, DEFAULT_SCHEDULE,
};
use crate::geometry::resect_translation::resect_translation;
use crate::geometry::rotation_only::{
    average_rotations_by_image, homography_rotation_edges_and_clusters, HomographyRotationEdges,
    HomographyRotationEdgesOptions, ImageClusters,
};
use crate::progress::Progress;
use crate::reconstruction::triangulation::{triangulate_batch, Triangulation};
use crate::CameraIntrinsics;

// ── Tuning (see the spec) ────────────────────────────────────────────────────

/// The seed sign needs at least this many in-front triangulations.
const SEED_MIN_CHEIRALITY: usize = 10;
/// An unposed image must observe at least this many triangulated points to
/// attempt resection.
const GROW_MIN_POINTS: usize = 12;
/// Trim gate (px) for the rotation-locked resection.
const RESECT_MAX_ERROR_PX: f64 = 8.0;
/// Survivor floor for the rotation-locked resection.
const RESECT_MIN_INLIERS: usize = 10;
/// LM iteration budget per round of the finishing bundle adjustment.
const BA_MAX_ITERS: usize = 60;
/// Trim survivors a point needs to stay in a bundle-adjustment solve.
const BA_MIN_TRACK: usize = 2;
/// Degenerate floor for the bundle adjustment.
const BA_MIN_OBS: usize = 12;

/// Default of [`RotationInitOptions::min_images`].
pub const DEFAULT_MIN_IMAGES: usize = 8;
/// Default of [`RotationInitOptions::max_images`].
pub const DEFAULT_MAX_IMAGES: usize = 14;

/// Settings of [`rotation_init`].
#[derive(Clone, Debug)]
pub struct RotationInitOptions {
    /// SplitMix64 seed for the homography RANSAC; same inputs and seed give
    /// bit-identical output.
    pub seed: u64,
    /// The largest connected component of the rotation edge graph must hold
    /// at least this many images (and at least 2), or the call returns `None`.
    pub min_images: usize,
    /// Core size budget: the translation growth stops once this many images
    /// are posed. Below 2 the call returns `None`.
    pub max_images: usize,
}

impl Default for RotationInitOptions {
    fn default() -> Self {
        Self {
            seed: 0,
            min_images: DEFAULT_MIN_IMAGES,
            max_images: DEFAULT_MAX_IMAGES,
        }
    }
}

/// Result of [`rotation_init`]: a posed core for a caller's refinement
/// machinery.
#[derive(Clone, Debug)]
pub struct RotationInit {
    /// Posed image indices, ascending.
    pub image_indexes: Vec<u32>,
    /// World-to-camera rotations (WXYZ), aligned with `image_indexes`.
    pub quaternions_wxyz: Vec<[f64; 4]>,
    /// World-to-camera translations, aligned with `image_indexes`. The seed
    /// pair's baseline defines unit scale.
    pub translations: Vec<[f64; 3]>,
    /// World points indexed by cluster id (`NaN` where absent): a position, or
    /// a unit world-frame direction where `point_at_infinity` says so.
    pub points: Vec<[f64; 3]>,
    /// Per cluster, whether its `points` row is a direction. The far-field
    /// clusters -- those a parallax-free conjugate homography explained --
    /// enter the final adjustment as directions, and its storage decision then
    /// stores every point, far-field or not, as a position or a direction by
    /// what its rays support.
    pub point_at_infinity: Vec<bool>,
    /// Per-posed-image fraction of its observations surviving the final
    /// adjustment's last trim gate, aligned with `image_indexes`.
    pub inlier_fractions: Vec<f64>,
}

// ── Stage 3: seed baseline and structure ─────────────────────────────────────

/// Two-view triangulation of per-correspondence ray pairs for a candidate
/// relative pose (camera `a` at the origin). Returns the per-correspondence
/// triangulations and the in-front count.
fn triangulate_two_view(
    r1: &[Vector3<f64>],
    r2: &[Vector3<f64>],
    r_rel: &Matrix3<f64>,
    t: &Vector3<f64>,
) -> (Vec<Triangulation>, usize) {
    let n = r1.len();
    let center_b = Point3::from(-(r_rel.transpose() * t));
    let mut dirs = Vec::with_capacity(2 * n);
    let mut centers = Vec::with_capacity(2 * n);
    let mut offsets = Vec::with_capacity(n + 1);
    for k in 0..n {
        offsets.push(dirs.len());
        dirs.push(r1[k]);
        centers.push(Point3::origin());
        dirs.push(r_rel.transpose() * r2[k]);
        centers.push(center_b);
    }
    offsets.push(dirs.len());
    let tris = triangulate_batch(&dirs, &centers, &offsets)
        .expect("a direction and a centre pushed together, offsets ascending over them");
    let in_front = tris.iter().filter(|t| t.in_front_of_all_cameras).count();
    (tris, in_front)
}

/// Seed the metric frame from the component edge with the most near-field
/// correspondences: linear translation direction over the near rows, sign by
/// triangulation cheirality, near clusters triangulated into `points` (world
/// = the rotations' gauge, camera `a` at the origin). Returns the seed images
/// and the second camera's translation (unit scale).
fn seed_baseline(
    cam: &CameraIntrinsics,
    edges: &HomographyRotationEdges,
    in_comp: &[bool],
    rot: &[Option<Matrix3<f64>>],
    points: &mut [[f64; 3]],
) -> Option<(usize, usize, Vector3<f64>)> {
    let mut best: Option<(usize, usize)> = None; // (near count, edge index)
    for (idx, (e, c)) in edges.edges.iter().zip(&edges.correspondences).enumerate() {
        if !in_comp[e.image_a as usize] || !in_comp[e.image_b as usize] {
            continue;
        }
        let nc = c.far_field.iter().filter(|&&f| !f).count();
        if best.is_none_or(|(bc, _)| nc > bc) {
            best = Some((nc, idx));
        }
    }
    let (_, eidx) = best?;
    let (a, b) = (
        edges.edges[eidx].image_a as usize,
        edges.edges[eidx].image_b as usize,
    );
    let c = &edges.correspondences[eidx];
    let (rw_a, rw_b) = (rot[a]?, rot[b]?);
    let r_rel = rw_b * rw_a.transpose();

    // Near-field unit rays and cluster ids.
    let mut r1 = Vec::new();
    let mut r2 = Vec::new();
    let mut cids = Vec::new();
    for k in 0..c.cluster_indexes.len() {
        if c.far_field[k] {
            continue;
        }
        let d1 = cam.pixel_to_ray(c.positions_a[k][0], c.positions_a[k][1]);
        let d2 = cam.pixel_to_ray(c.positions_b[k][0], c.positions_b[k][1]);
        r1.push(Vector3::new(d1[0], d1[1], d1[2]).normalize());
        r2.push(Vector3::new(d2[0], d2[1], d2[2]).normalize());
        cids.push(c.cluster_indexes[k]);
    }
    if r1.len() < SEED_MIN_CHEIRALITY {
        return None;
    }

    // The epipolar constraint is linear in the translation direction:
    // x₂ · (t × R_rel x₁) = 0 ⇒ each near row contributes
    // w = (R_rel x₁) × x₂ with w · t = 0; t is the null direction of Σ w wᵀ.
    let mut ata = Matrix3::<f64>::zeros();
    for k in 0..r1.len() {
        let w = (r_rel * r1[k]).cross(&r2[k]);
        ata += w * w.transpose();
    }
    let eig = ata.symmetric_eigen();
    let mut kmin = 0usize;
    let mut kmax = 0usize;
    for j in 1..3 {
        if eig.eigenvalues[j] < eig.eigenvalues[kmin] {
            kmin = j;
        }
        if eig.eigenvalues[j] > eig.eigenvalues[kmax] {
            kmax = j;
        }
    }
    if eig.eigenvalues[kmax] <= 0.0 {
        return None;
    }
    let t_dir = eig.eigenvectors.column(kmin).into_owned();
    let norm = t_dir.norm();
    if !norm.is_finite() || norm < 1e-12 {
        return None;
    }
    let t_dir = t_dir / norm;

    // Sign by triangulation cheirality: majority in front wins, minimum
    // SEED_MIN_CHEIRALITY.
    let (tris_p, front_p) = triangulate_two_view(&r1, &r2, &r_rel, &t_dir);
    let (tris_n, front_n) = triangulate_two_view(&r1, &r2, &r_rel, &(-t_dir));
    let (t, tris, front) = if front_n > front_p {
        (-t_dir, tris_n, front_n)
    } else {
        (t_dir, tris_p, front_p)
    };
    if front < SEED_MIN_CHEIRALITY {
        return None;
    }

    // Seed structure: in-front near clusters, camera-a frame → world
    // (t_a = 0, so X = Rw[a]ᵀ · x_a).
    for (k, tri) in tris.iter().enumerate() {
        if tri.in_front_of_all_cameras {
            let xw = rw_a.transpose() * tri.point.coords;
            points[cids[k] as usize] = [xw.x, xw.y, xw.z];
        }
    }
    Some((a, b, t))
}

// ── Stage 4: translation growth ──────────────────────────────────────────────

/// Rebuild every cluster's point from the posed images' observations
/// (ray-midpoint batch triangulation; fewer than two observations ⇒ `NaN`).
fn retriangulate_posed(
    image_clusters: &ImageClusters,
    posed: &[bool],
    cam: &CameraIntrinsics,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &mut [[f64; 3]],
) {
    let mut rows: Vec<(u32, Vector3<f64>, Point3<f64>)> = Vec::new();
    for (i, obs) in image_clusters.iter().enumerate() {
        if !posed[i] {
            continue;
        }
        let r_inv = quats[i].inverse();
        let center = Point3::from(-(r_inv * trans[i]));
        for &(cid, pos) in obs {
            let d = cam.pixel_to_ray(pos[0], pos[1]);
            rows.push((cid, r_inv * Vector3::new(d[0], d[1], d[2]), center));
        }
    }
    rows.sort_by_key(|r| r.0);

    let mut dirs = Vec::with_capacity(rows.len());
    let mut centers = Vec::with_capacity(rows.len());
    let mut offsets = Vec::new();
    let mut track_cid = Vec::new();
    let mut prev: Option<u32> = None;
    for &(cid, dir, center) in &rows {
        if prev != Some(cid) {
            offsets.push(dirs.len());
            track_cid.push(cid);
            prev = Some(cid);
        }
        dirs.push(dir);
        centers.push(center);
    }
    offsets.push(dirs.len());

    for p in points.iter_mut() {
        *p = [f64::NAN; 3];
    }
    let tris = triangulate_batch(&dirs, &centers, &offsets)
        .expect("a direction and a centre pushed together, offsets ascending over them");
    for (t, tri) in tris.iter().enumerate() {
        if offsets[t + 1] - offsets[t] >= 2 {
            points[track_cid[t] as usize] = [tri.point.x, tri.point.y, tri.point.z];
        }
    }
}

// ── The kernel ───────────────────────────────────────────────────────────────

/// Build an initial multi-camera reconstruction from cluster tracks by
/// far-field rotation initialization. See `specs/core/geometry/rotation-init.md` and
/// the module docs for the mechanism.
///
/// `cluster_indexes` must be nondecreasing (each distinct cluster is a
/// contiguous run); `image_indexes` and `positions_xy` are the image id and
/// full-pixel keypoint position per observation; all images share
/// `width × height` and the focal `f0` (typically a focal-vote consensus),
/// with the principal point at the image centre. `options` holds the
/// homography RANSAC seed and the component-size floor and core size budget;
/// same inputs and options give bit-identical output.
///
/// Every image is modelled as a distortion-free `SimplePinhole` at `f0`, so
/// the positions must be pinhole pixels: distorted input gives wrong poses
/// with no error.
///
/// Returns `None` when the arrays are empty or their lengths differ, `f0` is
/// not finite and positive, `options.max_images < 2`, the edge builder
/// refuses the observations (`cluster_indexes` decreases, a position is not
/// finite, or an image index is at or above
/// [`MAX_ROTATION_IMAGES`](crate::geometry::rotation_only::MAX_ROTATION_IMAGES)), no rotation edge
/// validates, the largest connected component has fewer than
/// `options.min_images` (or 2) images, or the seed baseline fails: fewer than
/// 10 near-field rows, no usable translation direction, or fewer than 10
/// points in front under either sign.
pub fn rotation_init(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    width: u32,
    height: u32,
    f0: f64,
    options: &RotationInitOptions,
) -> Option<RotationInit> {
    let RotationInitOptions {
        seed,
        min_images,
        max_images,
    } = *options;
    let n_obs = cluster_indexes.len();
    if n_obs == 0 || image_indexes.len() != n_obs || positions_xy.len() != n_obs {
        return None;
    }
    if !(f0.is_finite() && f0 > 0.0) || max_images < 2 {
        return None;
    }
    let n_pts = *cluster_indexes.iter().max()? as usize + 1;
    let pp = [width as f64 / 2.0, height as f64 / 2.0];

    // Stage 1: rotation edge graph. The builder refuses what this function
    // reports as `None`: unsorted clusters, non-finite positions, an image
    // index past its table limit.
    let (edges, image_clusters): (HomographyRotationEdges, ImageClusters) =
        homography_rotation_edges_and_clusters(
            cluster_indexes,
            image_indexes,
            positions_xy,
            width,
            height,
            f0,
            &HomographyRotationEdgesOptions { seed },
            &Progress::none(),
        )
        .ok()?;
    if edges.edges.is_empty() {
        return None;
    }
    let n_img = image_clusters.len();

    // Stage 2: global rotations over the largest connected component.
    let unit_weights = vec![1.0; edges.edges.len()];
    let (comp, rot, _root, _sweeps) =
        average_rotations_by_image(&edges.edges, &unit_weights, n_img, &Progress::none()).ok()?;
    if comp.len() < min_images.max(2) {
        return None;
    }

    // Stage 3: seed baseline and structure.
    let cam = CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: f0,
            principal_point_x: pp[0],
            principal_point_y: pp[1],
        },
        width,
        height,
        rolling_shutter: None,
    };
    let mut in_comp = vec![false; n_img];
    for &i in &comp {
        in_comp[i] = true;
    }
    let mut points = vec![[f64::NAN; 3]; n_pts];
    let (seed_a, seed_b, t_seed) = seed_baseline(&cam, &edges, &in_comp, &rot, &mut points)?;

    let mut quats: Vec<UnitQuaternion<f64>> = (0..n_img)
        .map(|i| match rot[i] {
            Some(m) => UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(m)),
            None => UnitQuaternion::identity(),
        })
        .collect();
    let mut trans: Vec<Vector3<f64>> = vec![Vector3::zeros(); n_img];
    trans[seed_b] = t_seed;
    let mut posed = vec![false; n_img];
    posed[seed_a] = true;
    posed[seed_b] = true;
    let mut n_posed = 2usize;

    // Stage 4: translation growth by rotation-locked resection, most
    // triangulated observations first, retriangulating over the posed set
    // after each round.
    loop {
        let mut cands: Vec<(usize, usize)> = Vec::new(); // (finite obs count, image)
        for &i in &comp {
            if posed[i] {
                continue;
            }
            let cnt = image_clusters[i]
                .iter()
                .filter(|(cid, _)| points[*cid as usize][0].is_finite())
                .count();
            if cnt >= GROW_MIN_POINTS {
                cands.push((cnt, i));
            }
        }
        cands.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));

        let mut added = false;
        for &(_cnt, i) in &cands {
            if n_posed >= max_images {
                break;
            }
            let mut world = Vec::new();
            let mut uv = Vec::new();
            for &(cid, pos) in &image_clusters[i] {
                let p = points[cid as usize];
                if p[0].is_finite() {
                    world.push(p);
                    uv.push(pos);
                }
            }
            if let Some(res) = resect_translation(
                &cam,
                &quats[i],
                &world,
                &uv,
                RESECT_MAX_ERROR_PX,
                RESECT_MIN_INLIERS,
            ) {
                trans[i] = res.translation;
                posed[i] = true;
                n_posed += 1;
                added = true;
            }
        }
        if added {
            retriangulate_posed(&image_clusters, &posed, &cam, &quats, &trans, &mut points);
        }
        if !added || n_posed >= max_images {
            break;
        }
    }

    // Far-field clusters: union over the component's validated edges, and the
    // representation they enter the finishing adjustment in —
    // started finite, a dominant far cloud rewards baseline collapse (the LM
    // walks the scale gauge until the near field crosses the trim depth
    // floor and the core degenerates to a panorama). As directions they start
    // at zero inverse depth, which carries no translation column; the storage
    // decision at the end of the adjustment then stores each by its rays.
    let mut far_mask = vec![false; n_pts];
    for (e, c) in edges.edges.iter().zip(&edges.correspondences) {
        if !in_comp[e.image_a as usize] || !in_comp[e.image_b as usize] {
            continue;
        }
        for k in 0..c.cluster_indexes.len() {
            if c.far_field[k] {
                far_mask[c.cluster_indexes[k] as usize] = true;
            }
        }
    }

    // Finishing staged bundle adjustment (full default schedule) at fixed f0
    // over the posed set's observations.
    let mut obs_img: Vec<u32> = Vec::new();
    let mut obs_pt: Vec<u32> = Vec::new();
    let mut uv: Vec<[f64; 2]> = Vec::new();
    for (i, obs) in image_clusters.iter().enumerate() {
        if !posed[i] {
            continue;
        }
        for &(cid, pos) in obs {
            obs_img.push(i as u32);
            obs_pt.push(cid);
            uv.push(pos);
        }
    }
    let ba = bundle_adjust(
        &BaCameras::shared(&cam, quats.len()),
        &mut quats,
        &mut trans,
        &mut points,
        &uv,
        &obs_img,
        &obs_pt,
        Some(&far_mask),
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &DEFAULT_SCHEDULE,
        BA_MAX_ITERS,
        BA_MIN_TRACK,
        BA_MIN_OBS,
        &Progress::none(),
    )
    // One `SimplePinhole` built above, and observations gathered from the
    // posed images over `points`, so the kernel has nothing to refuse.
    .expect("the gathered kernel input is consistent");

    // The scale gauge is flat under the adjustment (it can wander); pin it
    // back to the contract: the seed pair's baseline is unit. Directions stay
    // unit and are not rescaled.
    let point_at_infinity = ba.point_at_infinity.clone();
    let center = |i: usize| -(quats[i].inverse() * trans[i]);
    let baseline = (center(seed_b) - center(seed_a)).norm();
    if baseline.is_finite() && baseline > 1e-12 {
        let scale = 1.0 / baseline;
        for (i, t) in trans.iter_mut().enumerate() {
            if posed[i] {
                *t *= scale;
            }
        }
        for (cid, p) in points.iter_mut().enumerate() {
            if !point_at_infinity[cid] && p[0].is_finite() {
                for c in p.iter_mut() {
                    *c *= scale;
                }
            }
        }
    }

    // Per-posed-image surviving inlier fraction at the final trim gate.
    let final_trim = DEFAULT_SCHEDULE.last().unwrap().trim_px;
    let mut obs_total = vec![0usize; n_img];
    let mut obs_kept = vec![0usize; n_img];
    for (k, &i) in obs_img.iter().enumerate() {
        obs_total[i as usize] += 1;
        if ba.residual_norms[k] < final_trim {
            obs_kept[i as usize] += 1;
        }
    }

    let image_indexes_out: Vec<u32> = (0..n_img).filter(|&i| posed[i]).map(|i| i as u32).collect();
    let quaternions_wxyz = image_indexes_out
        .iter()
        .map(|&i| {
            let q = quats[i as usize].into_inner();
            [q.w, q.i, q.j, q.k]
        })
        .collect();
    let translations = image_indexes_out
        .iter()
        .map(|&i| {
            let t = trans[i as usize];
            [t.x, t.y, t.z]
        })
        .collect();
    let inlier_fractions = image_indexes_out
        .iter()
        .map(|&i| {
            let i = i as usize;
            if obs_total[i] > 0 {
                obs_kept[i] as f64 / obs_total[i] as f64
            } else {
                0.0
            }
        })
        .collect();

    Some(RotationInit {
        image_indexes: image_indexes_out,
        quaternions_wxyz,
        translations,
        points,
        point_at_infinity,
        inlier_fractions,
    })
}

#[cfg(test)]
mod tests;
