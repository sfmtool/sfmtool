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
//! are the rotation-only start's pair table, its
//! [`rotation_edge_candidates_by_displacement`](crate::geometry::rotation_only::rotation_edge_candidates_by_displacement())
//! rule,
//! [`homography_rotation_edges`](crate::geometry::rotation_only::homography_rotation_edges())
//! over those candidates and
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

use crate::analysis::reprojection_noise::camera_keypoint_resolution_px;
use crate::camera::CameraModel;
use crate::geometry::bundle_adjust::{
    bundle_adjust, bundle_adjust_in_passes, median_noise, AdjustmentPassesError,
    AdjustmentPassesOptions, BaCameras, BaSchedule, FreePointPolicy, Inclusion,
    ObservationInclusion, PointInclusion, DEFAULT_PROTECTED_LOSS_SCALE,
};
use crate::geometry::resect_translation::resect_translation;
use crate::geometry::rotation_only::{
    average_rotations_by_image, covisible_image_pairs_and_clusters, homography_edges_of_pairs,
    rotation_edge_candidates_by_displacement, HomographyRotationEdges, ImageClusters,
    RotationOnlyError, MAX_ROTATION_ONLY_CLUSTERS,
};
use crate::progress::{Cancelled, Progress};
use crate::progress_note;
use crate::reconstruction::bundle_adjust::check_schedule;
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
/// LM iteration budget per round of the finishing adjustment under
/// [`RotationInitOptions::schedule`].
const BA_MAX_ITERS: usize = 60;
/// Trim survivors a point needs to stay in a round of
/// [`RotationInitOptions::schedule`].
const BA_MIN_TRACK: usize = 2;
/// Degenerate floor of a round of [`RotationInitOptions::schedule`].
const BA_MIN_OBS: usize = 12;

/// Default of [`RotationInitOptions::min_images`].
pub const DEFAULT_MIN_IMAGES: usize = 8;
/// Default of [`RotationInitOptions::max_images`].
pub const DEFAULT_MAX_IMAGES: usize = 14;

/// How [`rotation_init`] shares its `Progress`'s range among its five
/// stages, in order: the rotation edges, the averaging, the seed baseline,
/// the translation growth and the finishing adjustment. The shares are their
/// times on a synthetic far-field capture of 24 images
/// (`specs/core/geometry/rotation-init.md` § "Progress").
const STAGE_WEIGHTS: [f32; 5] = [0.15, 0.01, 0.01, 0.01, 0.82];
/// How the rotation edges' share splits between the pair table and the
/// homography fits: the table took 4% to 5% of the stage on the same
/// capture (`specs/core/geometry/rotation-init.md` § "Progress").
const EDGE_STAGE_WEIGHTS: [f32; 2] = [0.05, 0.95];

/// Settings of [`rotation_init`].
#[derive(Clone, Debug)]
pub struct RotationInitOptions {
    /// SplitMix64 seed for the homography RANSAC; same inputs and seed give
    /// bit-identical output.
    pub seed: u64,
    /// The largest connected component of the rotation edge graph must hold
    /// at least this many images (and at least 2), or the call poses nothing
    /// ([`RotationInitNotPosed::ComponentTooSmall`]).
    pub min_images: usize,
    /// Core size budget: the translation growth stops once this many images
    /// are posed. At least 2.
    pub max_images: usize,
    /// `None`, the default: the finishing adjustment is the adjustment in
    /// passes ([`bundle_adjust_in_passes`]) under [`Self::passes`]. `Some`:
    /// the staged kernel ([`bundle_adjust`]) under this trim schedule, as the
    /// finishing adjustment ran before the passes, with each image's
    /// observations counted as inliers under its last trim; it stays while
    /// the schedule's types do, and goes with them. At
    /// least one round, each with a trim that is a positive number of pixels
    /// or infinity and a positive finite loss scale.
    pub schedule: Option<Vec<BaSchedule>>,
    /// The settings of the passes, read where [`Self::schedule`] is `None`.
    /// The inlier fractions read their inlier test,
    /// `passes.classes.inlier_sigmas`.
    pub passes: AdjustmentPassesOptions,
}

impl Default for RotationInitOptions {
    /// Seed 0, the core size bounds [`DEFAULT_MIN_IMAGES`] and
    /// [`DEFAULT_MAX_IMAGES`], and the finishing adjustment in passes at the
    /// passes' own defaults, with the consensus start.
    fn default() -> Self {
        Self {
            seed: 0,
            min_images: DEFAULT_MIN_IMAGES,
            max_images: DEFAULT_MAX_IMAGES,
            schedule: None,
            passes: AdjustmentPassesOptions::default(),
        }
    }
}

/// What [`rotation_init`] returns for input it accepts: a posed core, or the
/// reason the data gave none.
#[derive(Clone, Debug)]
pub enum RotationInitOutcome {
    /// The core was posed.
    Posed(RotationInit),
    /// The data gave no core, for this reason.
    NotPosed(RotationInitNotPosed),
}

impl RotationInitOutcome {
    /// The posed core, or `None` when the call posed nothing.
    pub fn posed(self) -> Option<RotationInit> {
        match self {
            Self::Posed(core) => Some(core),
            Self::NotPosed(_) => None,
        }
    }
}

/// Why [`rotation_init`] posed no core from input it accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationInitNotPosed {
    /// No candidate image pair validated as a rotation edge.
    NoRotationEdge,
    /// The largest connected component of the rotation edge graph has fewer
    /// images than `min_images` (or 2).
    ComponentTooSmall {
        /// The images in the component.
        images: usize,
        /// The floor it was held to: `options.min_images`, at least 2.
        min_images: usize,
    },
    /// The seed edge, the component edge with the most near-field
    /// correspondences, has fewer than 10 of them.
    SeedTooFewNearRows {
        /// Its near-field correspondences.
        rows: usize,
    },
    /// The seed edge's near-field rows give no usable translation direction.
    SeedNoDirection,
    /// Fewer than 10 of the seed edge's near-field
    /// correspondences triangulate in front of both cameras under either sign
    /// of the translation.
    SeedTooFewInFront {
        /// The most in front under either sign.
        in_front: usize,
    },
}

impl RotationInitNotPosed {
    /// The reason's name in snake case, as the binding's `"outcome"` key
    /// gives it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::NoRotationEdge => "no_rotation_edge",
            Self::ComponentTooSmall { .. } => "component_too_small",
            Self::SeedTooFewNearRows { .. } => "seed_too_few_near_rows",
            Self::SeedNoDirection => "seed_no_direction",
            Self::SeedTooFewInFront { .. } => "seed_too_few_in_front",
        }
    }
}

impl std::fmt::Display for RotationInitNotPosed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoRotationEdge => write!(f, "no image pair validated as a rotation edge"),
            Self::ComponentTooSmall { images, min_images } => write!(
                f,
                "the largest connected component of the rotation edges has {images} images, \
                 fewer than {min_images}"
            ),
            Self::SeedTooFewNearRows { rows } => write!(
                f,
                "the seed edge has {rows} near-field correspondences, fewer than \
                 {SEED_MIN_CHEIRALITY}"
            ),
            Self::SeedNoDirection => write!(
                f,
                "the seed edge's near-field correspondences give no translation direction"
            ),
            Self::SeedTooFewInFront { in_front } => write!(
                f,
                "{in_front} of the seed edge's near-field correspondences triangulate in front \
                 of both cameras, fewer than {SEED_MIN_CHEIRALITY}"
            ),
        }
    }
}

/// What [`rotation_init`] refuses: input that does not fit, a table it cannot
/// allocate, or a cancellation.
#[derive(Clone, Debug, PartialEq)]
pub enum RotationInitError {
    /// There are no observations.
    NoObservations,
    /// An array's length differs from that of `cluster_indexes`.
    Length {
        /// The array whose length is wrong.
        array: &'static str,
        /// Its length.
        len: usize,
        /// The length of `cluster_indexes`.
        expected: usize,
    },
    /// `f0` is not finite and positive.
    Focal {
        /// Its value.
        value: f64,
    },
    /// `options.max_images` is below 2.
    MaxImages {
        /// Its value.
        value: usize,
    },
    /// A cluster index is at or above [`MAX_ROTATION_ONLY_CLUSTERS`].
    ClusterIndexTooLarge {
        /// The cluster index.
        cluster: u32,
    },
    /// The rotation edge builder refused the observations: `cluster_indexes`
    /// decreases, a position is not finite, an image index is at or above
    /// [`MAX_ROTATION_IMAGES`](crate::geometry::rotation_only::MAX_ROTATION_IMAGES),
    /// or its per-image tables could not be allocated.
    Observations(RotationOnlyError),
    /// A table of `count` entries could not be allocated.
    OutOfMemory {
        /// What the table holds.
        what: &'static str,
        /// The entries asked for.
        count: usize,
    },
    /// `options.schedule` is one the staged kernel refuses: empty, or a round
    /// whose trim or loss scale is out of range
    /// (`reconstruction::bundle_adjust::check_schedule`'s reason).
    Schedule(String),
    /// A setting of `options.passes` is out of its range.
    Passes(AdjustmentPassesError),
    /// The caller cancelled the `Progress`.
    Cancelled,
}

impl From<Cancelled> for RotationInitError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<RotationOnlyError> for RotationInitError {
    fn from(e: RotationOnlyError) -> Self {
        match e {
            RotationOnlyError::Cancelled => Self::Cancelled,
            e => Self::Observations(e),
        }
    }
}

impl std::fmt::Display for RotationInitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoObservations => {
                write!(f, "cluster_indexes is empty: there are no observations")
            }
            Self::Length {
                array,
                len,
                expected,
            } => write!(
                f,
                "{array} has {len} entries but cluster_indexes has {expected}"
            ),
            Self::Focal { value } => write!(f, "f0 is {value}, and must be finite and positive"),
            Self::MaxImages { value } => {
                write!(f, "max_images is {value}, and must be at least 2")
            }
            Self::ClusterIndexTooLarge { cluster } => write!(
                f,
                "cluster index {cluster} is too large: at most {MAX_ROTATION_ONLY_CLUSTERS} \
                 clusters are supported"
            ),
            Self::Observations(e) => e.fmt(f),
            Self::OutOfMemory { what, count } => {
                write!(f, "could not allocate {what} for {count} entries")
            }
            Self::Schedule(reason) => write!(f, "{reason}"),
            Self::Passes(e) => write!(f, "the passes' settings: {e}"),
            Self::Cancelled => write!(f, "the call was cancelled"),
        }
    }
}

impl std::error::Error for RotationInitError {}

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
    /// World points indexed by cluster id (`NaN` where absent, and where the
    /// passes left the point set aside): a position, or a unit world-frame
    /// direction where `point_at_infinity` says so.
    pub points: Vec<[f64; 3]>,
    /// Per cluster, whether its `points` row is a direction. The far-field
    /// clusters -- those a parallax-free conjugate homography explained --
    /// enter the final adjustment as directions, and its storage decision then
    /// stores every point, far-field or not, as a position or a direction by
    /// what its rays support.
    pub point_at_infinity: Vec<bool>,
    /// Per posed image, aligned with `image_indexes`, the share of its
    /// observations that are inliers of the finishing adjustment: kept by the
    /// passes, of a point they kept, with a residual within their inlier test
    /// (`passes.classes.inlier_sigmas` times the noise level the adjusted
    /// state measures), or under [`RotationInitOptions::schedule`] with a
    /// residual below its last trim.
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
/// and the second camera's translation (unit scale), or why the seed failed.
///
/// The component holds at least two images, which an edge joins, so a seed
/// edge exists and both its images have rotations.
fn seed_baseline(
    cam: &CameraIntrinsics,
    edges: &HomographyRotationEdges,
    in_comp: &[bool],
    rot: &[Option<Matrix3<f64>>],
    points: &mut [[f64; 3]],
) -> Result<(usize, usize, Vector3<f64>), RotationInitNotPosed> {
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
    let (_, eidx) = best.expect("a component of two or more images holds an edge");
    let (a, b) = (
        edges.edges[eidx].image_a as usize,
        edges.edges[eidx].image_b as usize,
    );
    let c = &edges.correspondences[eidx];
    let rotation = |i: usize| rot[i].expect("every image of the component has a rotation");
    let (rw_a, rw_b) = (rotation(a), rotation(b));
    let r_rel = rw_b * rw_a.transpose();

    // Near-field unit rays and cluster ids.
    let mut r1 = Vec::new();
    let mut r2 = Vec::new();
    let mut cids = Vec::new();
    for k in 0..c.cluster_indexes.len() {
        if c.far_field[k] {
            continue;
        }
        // A row whose keypoint the lens maps no ray to is not a row.
        let (Some(d1), Some(d2)) = (
            cam.pixel_to_ray(c.positions_a[k][0], c.positions_a[k][1]),
            cam.pixel_to_ray(c.positions_b[k][0], c.positions_b[k][1]),
        ) else {
            continue;
        };
        r1.push(Vector3::new(d1[0], d1[1], d1[2]).normalize());
        r2.push(Vector3::new(d2[0], d2[1], d2[2]).normalize());
        cids.push(c.cluster_indexes[k]);
    }
    if r1.len() < SEED_MIN_CHEIRALITY {
        return Err(RotationInitNotPosed::SeedTooFewNearRows { rows: r1.len() });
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
        return Err(RotationInitNotPosed::SeedNoDirection);
    }
    let t_dir = eig.eigenvectors.column(kmin).into_owned();
    let norm = t_dir.norm();
    if !norm.is_finite() || norm < 1e-12 {
        return Err(RotationInitNotPosed::SeedNoDirection);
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
        return Err(RotationInitNotPosed::SeedTooFewInFront { in_front: front });
    }

    // Seed structure: in-front near clusters, camera-a frame → world
    // (t_a = 0, so X = Rw[a]ᵀ · x_a).
    for (k, tri) in tris.iter().enumerate() {
        if tri.in_front_of_all_cameras {
            let xw = rw_a.transpose() * tri.point.coords;
            points[cids[k] as usize] = [xw.x, xw.y, xw.z];
        }
    }
    Ok((a, b, t))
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
            let Some(d) = cam.pixel_to_ray(pos[0], pos[1]) else {
                continue;
            };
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
/// homography RANSAC seed, the component-size floor and core size budget,
/// and the finishing adjustment's settings: the adjustment in passes by
/// default, the staged kernel under an explicit schedule; same inputs and
/// options give bit-identical output.
///
/// Every image is modelled as a distortion-free `SimplePinhole` at `f0`, so
/// the positions must be pinhole pixels: distorted input gives wrong poses
/// with no error.
///
/// Returns [`RotationInitOutcome::Posed`] with the core, or
/// [`RotationInitOutcome::NotPosed`] with the reason the data gave none: no
/// rotation edge validates, the largest connected component has fewer than
/// `options.min_images` (or 2) images, or the seed baseline fails (fewer than
/// 10 near-field rows, no usable translation direction, or fewer than 10
/// points in front under either sign).
///
/// `progress` reports five phases, `Rotation edges` (a count of the
/// observations the pair table passed over, unit `observation`, then of
/// candidate pairs tried, unit `pair`), `Rotation averaging` (a count of
/// sweeps, unit `sweep`), `Seed baseline`, `Translation growth` (a count of
/// posed images, unit `image`) and `Finishing adjustment` (the passes'
/// consensus start, passes and their solves' rounds and iterations, or under a
/// schedule its rounds and iterations). It is also how the call is asked to
/// stop, which it is every 65,536 observations of the pair table, before each
/// pair, each sweep, each resection and inside the adjustment.
///
/// # Errors
///
/// A [`RotationInitError`], before anything is computed, when
/// `cluster_indexes` is empty, `image_indexes` or `positions_xy` is not as
/// long as it, `f0` is not finite and positive, `options.max_images < 2`, or
/// a cluster index is at or above [`MAX_ROTATION_ONLY_CLUSTERS`];
/// [`RotationInitError::Observations`] when `cluster_indexes` decreases, a
/// position is not finite, or an image index is at or above
/// [`MAX_ROTATION_IMAGES`](crate::geometry::rotation_only::MAX_ROTATION_IMAGES);
/// [`RotationInitError::OutOfMemory`] when the point table cannot be
/// allocated; [`RotationInitError::Schedule`] and
/// [`RotationInitError::Passes`], before anything is computed, for an
/// `options.schedule` or `options.passes` setting out of range;
/// [`RotationInitError::Cancelled`] when `progress` was cancelled.
#[allow(clippy::too_many_arguments)]
pub fn rotation_init(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    width: u32,
    height: u32,
    f0: f64,
    options: &RotationInitOptions,
    progress: &Progress<'_>,
) -> Result<RotationInitOutcome, RotationInitError> {
    let RotationInitOptions {
        seed,
        min_images,
        max_images,
        ref schedule,
        ref passes,
    } = *options;
    let n_obs = cluster_indexes.len();
    for (array, len) in [
        ("image_indexes", image_indexes.len()),
        ("positions_xy", positions_xy.len()),
    ] {
        if len != n_obs {
            return Err(RotationInitError::Length {
                array,
                len,
                expected: n_obs,
            });
        }
    }
    let Some(&max_cluster) = cluster_indexes.iter().max() else {
        return Err(RotationInitError::NoObservations);
    };
    if !(f0.is_finite() && f0 > 0.0) {
        return Err(RotationInitError::Focal { value: f0 });
    }
    if max_images < 2 {
        return Err(RotationInitError::MaxImages { value: max_images });
    }
    if max_cluster as usize >= MAX_ROTATION_ONLY_CLUSTERS {
        return Err(RotationInitError::ClusterIndexTooLarge {
            cluster: max_cluster,
        });
    }
    match schedule {
        Some(schedule) => {
            check_schedule(schedule).map_err(|e| RotationInitError::Schedule(e.to_string()))?
        }
        None => passes.check().map_err(RotationInitError::Passes)?,
    }
    let n_pts = max_cluster as usize + 1;
    progress.check_cancel()?;
    let pp = [width as f64 / 2.0, height as f64 / 2.0];
    let [edges_progress, averaging_progress, seed_progress, growth_progress, finish_progress] =
        progress.split(STAGE_WEIGHTS);

    // Stage 1: rotation edge graph. The pair table refuses decreasing
    // clusters, non-finite positions and an image index past its table limit;
    // the candidates are `rotation_init`'s rule over it, the homography
    // edges those candidates validated.
    let (edges, image_clusters): (HomographyRotationEdges, ImageClusters) = {
        let phase = edges_progress.phase("Rotation edges");
        let [table_progress, fit_progress] = phase.split(EDGE_STAGE_WEIGHTS);
        let (covisible, image_clusters) = covisible_image_pairs_and_clusters(
            cluster_indexes,
            image_indexes,
            positions_xy,
            &table_progress,
        )?;
        let diagonal = (width as f64).hypot(height as f64);
        let candidates =
            rotation_edge_candidates_by_displacement(&covisible, diagonal, &Default::default())?;
        let edges = homography_edges_of_pairs(
            &image_clusters,
            &candidates.image_pairs(),
            pp,
            f0,
            seed,
            &fit_progress,
        )?;
        (edges, image_clusters)
    };
    if edges.edges.is_empty() {
        return Ok(RotationInitOutcome::NotPosed(
            RotationInitNotPosed::NoRotationEdge,
        ));
    }
    let n_img = image_clusters.len();

    // Stage 2: global rotations over the largest connected component.
    let unit_weights = vec![1.0; edges.edges.len()];
    let (comp, rot, _root, _sweeps) = {
        let phase = averaging_progress.phase("Rotation averaging");
        average_rotations_by_image(&edges.edges, &unit_weights, n_img, &phase)?
    };
    if comp.len() < min_images.max(2) {
        return Ok(RotationInitOutcome::NotPosed(
            RotationInitNotPosed::ComponentTooSmall {
                images: comp.len(),
                min_images: min_images.max(2),
            },
        ));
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
    let mut points: Vec<[f64; 3]> = Vec::new();
    points
        .try_reserve_exact(n_pts)
        .map_err(|_| RotationInitError::OutOfMemory {
            what: "points",
            count: n_pts,
        })?;
    points.resize(n_pts, [f64::NAN; 3]);
    let seeded = {
        let _phase = seed_progress.phase("Seed baseline");
        seed_baseline(&cam, &edges, &in_comp, &rot, &mut points)
    };
    let (seed_a, seed_b, t_seed) = match seeded {
        Ok(seed) => seed,
        Err(reason) => return Ok(RotationInitOutcome::NotPosed(reason)),
    };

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
    let mut growth_phase = growth_progress.phase("Translation growth");
    let growth_total = Some(max_images.min(comp.len()) as u64);
    growth_phase.count(n_posed as u64, growth_total, "image");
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
            growth_phase.check_cancel()?;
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
                growth_phase.count(n_posed as u64, growth_total, "image");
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
    progress_note!(growth_phase, "{n_posed} images posed");
    drop(growth_phase);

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

    // The finishing adjustment at fixed f0 over the posed set's observations.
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
    let finish_phase = finish_progress.phase("Finishing adjustment");
    let cameras = BaCameras::shared(&cam, quats.len());
    // Per observation, whether it counts toward its image's inlier fraction.
    let (point_at_infinity, inlier) = match schedule {
        Some(schedule) => {
            let ba = bundle_adjust(
                &cameras,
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
                schedule,
                BA_MAX_ITERS,
                BA_MIN_TRACK,
                BA_MIN_OBS,
                &finish_phase,
            )
            // One `SimplePinhole` built above, observations gathered from the
            // posed images over `points`, and a schedule checked on entry, so
            // the kernel has nothing to refuse.
            .expect("the gathered kernel input is consistent");
            // Surviving the last trim gate; the schedule is not empty.
            let final_trim = schedule.last().map_or(f64::INFINITY, |s| s.trim_px);
            let inlier: Vec<bool> = ba.residual_norms.iter().map(|&r| r < final_trim).collect();
            (ba.point_at_infinity, inlier)
        }
        None => {
            // A far-field cluster starts as the direction of its observed rays
            // in the world. The kernel reads a marked row as a direction, and
            // the midpoint the growth triangulated is near the cameras or
            // behind them for rays this close to parallel, so read as a
            // direction from the world origin it can miss every observation;
            // the schedule's re-triangulation rounds replaced it, and the
            // passes do not re-triangulate a point in the solve.
            let mut far_rays = vec![Vector3::zeros(); n_pts];
            for (k, &cid) in obs_pt.iter().enumerate() {
                if far_mask[cid as usize] {
                    let i = obs_img[k] as usize;
                    if let Some(d) = cam.pixel_to_ray(uv[k][0], uv[k][1]) {
                        far_rays[cid as usize] += quats[i].inverse() * Vector3::from(d);
                    }
                }
            }
            for (cid, ray) in far_rays.iter().enumerate() {
                if far_mask[cid] {
                    let norm = ray.norm();
                    points[cid] = if norm > 0.0 {
                        [ray.x / norm, ray.y / norm, ray.z / norm]
                    } else {
                        [f64::NAN; 3]
                    };
                }
            }
            // A point no posed image observes, or one the growth could not
            // place (seen in fewer than two posed images), takes no part, so
            // no step tests it.
            let mut inclusion = Inclusion::everything(uv.len(), n_pts, quats.len());
            let mut observed = vec![false; n_pts];
            for &p in &obs_pt {
                observed[p as usize] = true;
            }
            for (p, entry) in inclusion.points.iter_mut().enumerate() {
                if !observed[p] || !points[p][0].is_finite() {
                    *entry = PointInclusion::Excluded;
                }
            }
            let run = bundle_adjust_in_passes(
                &cameras,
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
                None,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
                None,
                inclusion,
                passes,
                &finish_phase,
            )
            // The same input as the kernel's, with settings checked on entry,
            // so the passes have nothing to refuse.
            .expect("the gathered passes input is consistent");
            let (mut point_at_infinity, norms): (Vec<bool>, Vec<f64>) = match run.solve {
                Some(solve) => (
                    solve.point_at_infinity,
                    solve
                        .residual_norms
                        .iter()
                        .map(|&r| if r.is_nan() { f64::INFINITY } else { r })
                        .collect(),
                ),
                // No solve ran: the start had no residual to measure the
                // noise over, or the call was cancelled before the first.
                None => (far_mask.clone(), vec![f64::INFINITY; uv.len()]),
            };
            // A point the passes left set aside is not supported by its
            // observations, and comes back unplaced.
            for (p, entry) in run.inclusion.points.iter().enumerate() {
                if *entry == PointInclusion::Inconsistent {
                    points[p] = [f64::NAN; 3];
                    point_at_infinity[p] = false;
                }
            }
            // An inlier is an observation the passes kept, of a point they
            // kept, within their inlier test at the noise level the adjusted
            // state measures.
            let resolution = camera_keypoint_resolution_px(&cam).max(f64::from(f32::EPSILON));
            let sigma_px = median_noise(
                &norms,
                &obs_img,
                &obs_pt,
                &run.inclusion,
                resolution,
                &passes.noise,
            )
            .expect("the passes' inclusion describes the observations")
            .sigma_px;
            let bound = sigma_px.map_or(0.0, |s| passes.classes.inlier_sigmas * s);
            let inlier: Vec<bool> = (0..uv.len())
                .map(|o| {
                    run.inclusion.observations[o] == ObservationInclusion::Included
                        && run.inclusion.points[obs_pt[o] as usize] == PointInclusion::Included
                        && norms[o] < bound
                })
                .collect();
            (point_at_infinity, inlier)
        }
    };
    drop(finish_phase);
    // A cancelled adjustment returns the state it reached; the call reports
    // the cancel rather than that state.
    progress.check_cancel()?;

    // The scale gauge is flat under the adjustment (it can wander); pin it
    // back to the contract: the seed pair's baseline is unit. Directions stay
    // unit and are not rescaled.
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

    // Per-posed-image inlier fraction.
    let mut obs_total = vec![0usize; n_img];
    let mut obs_kept = vec![0usize; n_img];
    for (&i, &inlier) in obs_img.iter().zip(&inlier) {
        obs_total[i as usize] += 1;
        if inlier {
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

    Ok(RotationInitOutcome::Posed(RotationInit {
        image_indexes: image_indexes_out,
        quaternions_wxyz,
        translations,
        points,
        point_at_infinity,
        inlier_fractions,
    }))
}

#[cfg(test)]
mod tests;
