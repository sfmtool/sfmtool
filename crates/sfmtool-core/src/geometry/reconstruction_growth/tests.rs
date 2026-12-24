// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::camera::CameraModel;
use crate::geometry::batch_resection::{resect_images_batch, ResectOptions};
use crate::geometry::bundle_adjust::{FreePointPolicy, StuckResectionOptions};
use nalgebra::{Matrix3, Rotation3};

const W: u32 = 800;
const H: u32 = 800;
const F0: f64 = 700.0;

/// Deterministic LCG so fixtures need no `rand` and are bitwise-stable.
struct Lcg(u64);

impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    fn gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn test_cam(f: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: f,
            principal_point_x: W as f64 / 2.0,
            principal_point_y: H as f64 / 2.0,
        },
        width: W,
        height: H,
        rolling_shutter: None,
    }
}

/// Ground-truth orbit capture: cameras on a circle of radius 10 looking at
/// the origin, world points on a jittered cylinder of radius ~4. A point at
/// cylinder angle `phi` is visible only from cameras within the front-facing
/// cone (`cos(theta - phi) > vis_cos`), so covisibility is local — a long
/// orbit closes a loop rather than being globally rigid from the start.
struct Scene {
    cluster: Vec<u32>,
    image: Vec<u32>,
    pos: Vec<[f64; 2]>,
    quats: Vec<UnitQuaternion<f64>>,
    centers: Vec<Vector3<f64>>,
    /// World point per cluster id.
    world: Vec<Vector3<f64>>,
}

impl Scene {
    fn seed(&self, n: usize) -> (Vec<[f64; 4]>, Vec<[f64; 3]>, Vec<u32>) {
        let q = (0..n)
            .map(|i| {
                let q = self.quats[i].into_inner();
                [q.w, q.i, q.j, q.k]
            })
            .collect();
        let t = (0..n)
            .map(|i| {
                let t = -(self.quats[i] * self.centers[i]);
                [t.x, t.y, t.z]
            })
            .collect();
        (q, t, (0..n as u32).collect())
    }
}

fn orbit_scene(n_img: usize, n_pts: usize, noise: f64, vis_cos: f64, rng: &mut Lcg) -> Scene {
    use std::f64::consts::TAU;
    let cam = test_cam(F0);
    let r_orbit = 10.0;

    let mut quats = Vec::with_capacity(n_img);
    let mut centers = Vec::with_capacity(n_img);
    let mut thetas = Vec::with_capacity(n_img);
    for i in 0..n_img {
        let th = TAU * i as f64 / n_img as f64;
        let c = Vector3::new(
            r_orbit * th.sin(),
            rng.uniform(-0.3, 0.3),
            r_orbit * th.cos(),
        );
        let target = Vector3::new(
            rng.uniform(-0.2, 0.2),
            rng.uniform(-0.2, 0.2),
            rng.uniform(-0.2, 0.2),
        );
        let z_cam = -(target - c).normalize();
        let x_cam = Vector3::y().cross(&z_cam).normalize();
        let y_cam = z_cam.cross(&x_cam);
        let r = Matrix3::from_rows(&[x_cam.transpose(), y_cam.transpose(), z_cam.transpose()]);
        quats.push(UnitQuaternion::from_rotation_matrix(
            &Rotation3::from_matrix_unchecked(r),
        ));
        centers.push(c);
        thetas.push(th);
    }

    let mut cluster = Vec::new();
    let mut image = Vec::new();
    let mut pos = Vec::new();
    let mut world = Vec::new();
    let mut cid = 0u32;
    for _ in 0..n_pts {
        let phi = rng.uniform(0.0, TAU);
        let r_cyl = 4.0 + rng.uniform(-1.0, 1.0);
        let x = Vector3::new(r_cyl * phi.sin(), rng.uniform(-3.0, 3.0), r_cyl * phi.cos());
        let mut members: Vec<(u32, [f64; 2])> = Vec::new();
        for i in 0..n_img {
            if (thetas[i] - phi).cos() <= vis_cos {
                continue;
            }
            let pc = quats[i] * (x - centers[i]);
            if pc.z >= -1e-6 {
                continue;
            }
            let Some((u, v)) = cam.ray_to_pixel([pc.x, pc.y, pc.z]) else {
                continue;
            };
            if !(0.0..W as f64).contains(&u) || !(0.0..H as f64).contains(&v) {
                continue;
            }
            members.push((i as u32, [u, v]));
        }
        if members.len() < 2 {
            continue;
        }
        for (i, p) in members {
            cluster.push(cid);
            image.push(i);
            pos.push([p[0] + noise * rng.gaussian(), p[1] + noise * rng.gaussian()]);
        }
        world.push(x);
        cid += 1;
    }
    Scene {
        cluster,
        image,
        pos,
        quats,
        centers,
        world,
    }
}

/// Replace a fraction of one image's observation positions with junk
/// (uniform in-frame pixels), returning how many rows stayed good.
fn corrupt_image(scene: &mut Scene, img: u32, junk_fraction: f64, rng: &mut Lcg) -> (usize, usize) {
    let mut n_junk = 0;
    let mut n_good = 0;
    for k in 0..scene.image.len() {
        if scene.image[k] != img {
            continue;
        }
        if rng.next_f64() < junk_fraction {
            scene.pos[k] = [rng.uniform(0.0, W as f64), rng.uniform(0.0, H as f64)];
            n_junk += 1;
        } else {
            n_good += 1;
        }
    }
    (n_good, n_junk)
}

// ── Alignment metrics ────────────────────────────────────────────────────────

fn polar_rotation(m: &Matrix3<f64>) -> Matrix3<f64> {
    let svd = m.svd(true, true);
    let p = svd.u.unwrap() * svd.v_t.unwrap();
    if p.determinant() < 0.0 {
        -p
    } else {
        p
    }
}

fn rotation_angle(r: &Matrix3<f64>) -> f64 {
    (((r.trace() - 1.0) / 2.0).clamp(-1.0, 1.0)).acos()
}

/// Gauge-align estimated rotations to ground truth and return per-image
/// angular errors in degrees.
fn aligned_rotation_errors(gt: &[Matrix3<f64>], est: &[Matrix3<f64>]) -> Vec<f64> {
    let mut sum = Matrix3::<f64>::zeros();
    for (g, e) in gt.iter().zip(est) {
        sum += g.transpose() * e;
    }
    let gauge = polar_rotation(&sum);
    gt.iter()
        .zip(est)
        .map(|(g, e)| rotation_angle(&(e * (g * gauge).transpose())).to_degrees())
        .collect()
}

/// Similarity fit of `xs` onto `ys`; per-point residual norms and the spread
/// of `ys`.
fn similarity_residuals(xs: &[Vector3<f64>], ys: &[Vector3<f64>]) -> (Vec<f64>, f64) {
    let n = xs.len() as f64;
    let cx = xs.iter().sum::<Vector3<f64>>() / n;
    let cy = ys.iter().sum::<Vector3<f64>>() / n;
    let mut cov = Matrix3::<f64>::zeros();
    let mut var_x = 0.0;
    for (x, y) in xs.iter().zip(ys) {
        cov += (y - cy) * (x - cx).transpose();
        var_x += (x - cx).norm_squared();
    }
    let r = polar_rotation(&cov);
    let s = (r.transpose() * cov).trace() / var_x.max(1e-300);
    let res = xs
        .iter()
        .zip(ys)
        .map(|(x, y)| ((y - cy) - s * (r * (x - cx))).norm())
        .collect();
    let spread = (ys.iter().map(|y| (y - cy).norm_squared()).sum::<f64>() / n).sqrt();
    (res, spread)
}

/// Posed-camera center and rotation errors of a growth result against the
/// scene ground truth: `(max center residual / spread, max rotation error
/// deg)`.
fn camera_errors(scene: &Scene, out: &ReconstructionGrowth) -> (f64, f64) {
    let mut est_c = Vec::new();
    let mut gt_c = Vec::new();
    let mut est_r = Vec::new();
    let mut gt_r = Vec::new();
    for i in 0..out.posed.len() {
        if !out.posed[i] {
            continue;
        }
        let q = out.quaternions_wxyz[i];
        let rq = UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]));
        let t = Vector3::new(
            out.translations[i][0],
            out.translations[i][1],
            out.translations[i][2],
        );
        est_c.push(-(rq.inverse() * t));
        gt_c.push(scene.centers[i]);
        est_r.push(rq.to_rotation_matrix().into_inner());
        gt_r.push(scene.quats[i].to_rotation_matrix().into_inner());
    }
    let (res, spread) = similarity_residuals(&est_c, &gt_c);
    let max_c = res.iter().cloned().fold(0.0, f64::max) / spread;
    let rot_errs = aligned_rotation_errors(&gt_r, &est_r);
    let max_r = rot_errs.iter().cloned().fold(0.0, f64::max);
    (max_c, max_r)
}

fn grow(
    scene: &Scene,
    cam: &CameraIntrinsics,
    n_seed: usize,
    opts: &GrowOptions,
) -> ReconstructionGrowth {
    let (q, t, idx) = scene.seed(n_seed);
    grow_reconstruction(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        cam,
        &q,
        &t,
        &idx,
        opts,
        &Progress::none(),
    )
    .unwrap()
}

fn assert_growth_bits_eq(a: &ReconstructionGrowth, b: &ReconstructionGrowth) {
    let bits3 = |v: &[[f64; 3]]| -> Vec<[u64; 3]> {
        v.iter()
            .map(|r| [r[0].to_bits(), r[1].to_bits(), r[2].to_bits()])
            .collect()
    };
    assert_eq!(a.posed, b.posed);
    for (qa, qb) in a.quaternions_wxyz.iter().zip(&b.quaternions_wxyz) {
        assert_eq!(
            qa.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            qb.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    assert_eq!(bits3(&a.translations), bits3(&b.translations));
    assert_eq!(bits3(&a.points), bits3(&b.points));
    assert_eq!(a.point_at_infinity, b.point_at_infinity);
    assert_eq!(a.focal.to_bits(), b.focal.to_bits());
    assert_eq!(
        a.residual_norms
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        b.residual_norms
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    );
}

// ── Growth on a synthetic orbit ──────────────────────────────────────────────

#[test]
fn orbit_grows_to_full_registration() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(16, 240, 0.2, 0.4, &mut rng);
    let out = grow(&scene, &test_cam(F0), 3, &GrowOptions::default());

    assert!(out.posed.iter().all(|&p| p), "posed {:?}", out.posed);
    let (max_c, max_r) = camera_errors(&scene, &out);
    assert!(max_c < 0.02, "center error {max_c} of spread");
    assert!(max_r < 0.5, "rotation error {max_r} deg");
    assert!(
        (out.focal - F0).abs() / F0 < 0.01,
        "released focal {} vs truth {F0}",
        out.focal
    );

    // Residuals: most observations reproject tightly at the final state.
    let finite: Vec<f64> = out
        .residual_norms
        .iter()
        .copied()
        .filter(|r| r.is_finite())
        .collect();
    assert!(
        finite.len() * 10 >= out.residual_norms.len() * 9,
        "finite residuals {}/{}",
        finite.len(),
        out.residual_norms.len()
    );
    let med = median(&finite);
    assert!(med < 1.0, "median residual {med} px");

    // Structure: triangulated points match the ground-truth cloud under a
    // similarity fit. Every point of the cylinder is near, so none is stored
    // as a direction.
    assert!(!out.point_at_infinity.iter().any(|&d| d));
    let mut est_p = Vec::new();
    let mut gt_p = Vec::new();
    for (c, p) in out.points.iter().enumerate() {
        if p[0].is_finite() {
            est_p.push(Vector3::new(p[0], p[1], p[2]));
            gt_p.push(scene.world[c]);
        }
    }
    assert!(est_p.len() * 10 >= scene.world.len() * 9);
    let (res, spread) = similarity_residuals(&est_p, &gt_p);
    assert!(median(&res) < 0.02 * spread);
}

/// Append `n` clusters `dist` from the origin, spread over every bearing in the
/// horizontal plane, each observed by every camera that images it: a far field
/// whose rays carry no usable depth at the orbit's baseline.
fn add_far_clusters(scene: &mut Scene, n: usize, dist: f64, noise: f64, rng: &mut Lcg) -> usize {
    use std::f64::consts::TAU;
    let cam = test_cam(F0);
    let mut cid = scene.world.len() as u32;
    let first = scene.world.len();
    for _ in 0..n {
        let phi = rng.uniform(0.0, TAU);
        let x = Vector3::new(
            dist * phi.sin(),
            rng.uniform(-0.1, 0.1) * dist,
            dist * phi.cos(),
        );
        let mut members: Vec<(u32, [f64; 2])> = Vec::new();
        for i in 0..scene.quats.len() {
            let pc = scene.quats[i] * (x - scene.centers[i]);
            if pc.z >= -1e-6 {
                continue;
            }
            let Some((u, v)) = cam.ray_to_pixel([pc.x, pc.y, pc.z]) else {
                continue;
            };
            if !(0.0..W as f64).contains(&u) || !(0.0..H as f64).contains(&v) {
                continue;
            }
            members.push((i as u32, [u, v]));
        }
        if members.len() < 3 {
            continue;
        }
        for (i, p) in members {
            scene.cluster.push(cid);
            scene.image.push(i);
            scene
                .pos
                .push([p[0] + noise * rng.gaussian(), p[1] + noise * rng.gaussian()]);
        }
        scene.world.push(x);
        cid += 1;
    }
    scene.world.len() - first
}

#[test]
fn far_clusters_are_stored_as_directions_and_growth_still_registers() {
    // The orbit with a far field around it. By default the adjustments decide
    // each point's representation, so the far clusters end as directions, the
    // near ones as positions, and the registration is the one the crossing
    // off gives. With the crossing off every point stays a position.
    let mut rng = Lcg(7);
    let mut scene = orbit_scene(16, 240, 0.2, 0.4, &mut rng);
    let n_near = scene.world.len();
    let n_far = add_far_clusters(&mut scene, 60, 1.0e6, 0.2, &mut rng);
    assert!(n_far >= 30, "only {n_far} far clusters are seen");

    let crossed = grow(&scene, &test_cam(F0), 3, &GrowOptions::default());
    let kept = grow(
        &scene,
        &test_cam(F0),
        3,
        &GrowOptions {
            free_points: FreePointPolicy::NO_CROSS,
            ..Default::default()
        },
    );
    assert!(!kept.point_at_infinity.iter().any(|&d| d));
    assert_representation_consistent(&crossed);
    assert_representation_consistent(&kept);
    assert!(
        crossed.posed.iter().all(|&p| p),
        "posed {:?}",
        crossed.posed
    );
    assert_eq!(crossed.posed, kept.posed);

    let near_dirs = crossed.point_at_infinity[..n_near]
        .iter()
        .filter(|&&d| d)
        .count();
    let far_dirs = crossed.point_at_infinity[n_near..]
        .iter()
        .filter(|&&d| d)
        .count();
    assert_eq!(near_dirs, 0, "near points stored as directions");
    assert!(
        far_dirs * 10 >= n_far * 8,
        "{far_dirs} of {n_far} far clusters stored as directions"
    );
    // A direction comes back a unit row along its true bearing, and its
    // observations reproject through the rotations alone.
    let (max_c, max_r) = camera_errors(&scene, &crossed);
    assert!(max_c < 0.02, "center error {max_c} of spread");
    assert!(max_r < 0.5, "rotation error {max_r} deg");
    for c in n_near..scene.world.len() {
        if crossed.point_at_infinity[c] {
            let row = crossed.points[c];
            let norm = (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt();
            assert!((norm - 1.0).abs() < 1e-9, "direction {c} not unit: {norm}");
        }
    }
    let far_residuals: Vec<f64> = (0..scene.cluster.len())
        .filter(|&k| crossed.point_at_infinity[scene.cluster[k] as usize])
        .map(|k| crossed.residual_norms[k])
        .collect();
    assert!(far_residuals.iter().all(|r| r.is_finite()));
    let med = median(&far_residuals);
    assert!(med < 1.0, "median direction residual {med} px");
}

#[test]
fn an_image_that_sees_only_far_clusters_stored_as_directions_is_not_registered() {
    // Image 16 keeps only its observations of the far field: once an
    // adjustment stores those clusters as directions it has no position to
    // resect against, and a direction says nothing of a camera centre, so it
    // stays un-posed while every other image registers as before. Over several
    // draws, since whether a resection would latch onto the unit rows, were
    // they gathered, depends on the draw.
    for seed in [7, 9, 11, 13, 21] {
        far_only_image_is_not_registered(seed);
    }
}

/// [`an_image_that_sees_only_far_clusters_stored_as_directions_is_not_registered`]
/// on one draw.
fn far_only_image_is_not_registered(seed: u64) {
    let mut rng = Lcg(seed);
    let mut scene = orbit_scene(17, 240, 0.2, 0.4, &mut rng);
    let extra = 16u32;
    let keep: Vec<bool> = scene.image.iter().map(|&i| i != extra).collect();
    let mut it = keep.iter();
    scene.cluster.retain(|_| *it.next().unwrap());
    let mut it = keep.iter();
    scene.pos.retain(|_| *it.next().unwrap());
    scene.image.retain(|&i| i != extra);
    let n_near = scene.world.len();
    let n_far = add_far_clusters(&mut scene, 300, 1.0e6, 0.2, &mut rng);
    let extra_far = (0..scene.image.len())
        .filter(|&k| scene.image[k] == extra && scene.cluster[k] as usize >= n_near)
        .count();
    assert!(
        n_far >= 30 && extra_far >= 20,
        "seed {seed}: {n_far} far clusters, {extra_far} seen by the image"
    );
    assert!(
        (0..scene.image.len())
            .all(|k| scene.image[k] != extra || scene.cluster[k] as usize >= n_near),
        "seed {seed}: the image still sees a near cluster"
    );

    let out = grow(&scene, &test_cam(F0), 3, &GrowOptions::default());
    assert!(
        !out.posed[extra as usize],
        "seed {seed}: registered against directions"
    );
    assert_representation_consistent(&out);
    assert_eq!(out.posed.iter().filter(|&&p| p).count(), 16, "seed {seed}");
    let (max_c, max_r) = camera_errors(&scene, &out);
    assert!(max_c < 0.02, "seed {seed}: center error {max_c} of spread");
    assert!(max_r < 0.5, "seed {seed}: rotation error {max_r} deg");
}

#[test]
fn a_position_is_usable_for_resection_and_a_direction_or_nan_is_not() {
    assert!(usable_for_resection(&[1.0, 2.0, 3.0], false));
    assert!(!usable_for_resection(&[0.0, 0.0, 1.0], true));
    assert!(!usable_for_resection(&[f64::NAN; 3], false));
}

/// Cluster ids, image ids, keypoints, rows and the direction mask of a
/// handful of observations.
type Observed = (Vec<u32>, Vec<u32>, Vec<[f64; 2]>, Vec<[f64; 3]>, Vec<bool>);

/// Three clusters seen by image 0 -- a position, a direction and a `NaN` row
/// -- and the position also by image 1.
fn three_kinds() -> Observed {
    let cluster = vec![0, 0, 1, 2];
    let image = vec![0, 1, 0, 0];
    let pos = vec![
        [400.0, 400.0],
        [410.0, 400.0],
        [100.0, 120.0],
        [300.0, 300.0],
    ];
    let points = vec![[0.0, 0.0, -5.0], [0.6, 0.0, -0.8], [f64::NAN; 3]];
    let is_dir = vec![false, true, false];
    (cluster, image, pos, points, is_dir)
}

#[test]
fn gathering_takes_only_positions() {
    let (cluster, _image, pos, points, is_dir) = three_kinds();
    let bearings = vec![Vector3::new(0.0, 0.0, -1.0); pos.len()];
    let (rows, uv, world, brs) =
        gather_correspondences(&[0, 2, 3], &cluster, &pos, &bearings, &points, &is_dir);
    assert_eq!(rows, vec![0]);
    assert_eq!(uv, vec![pos[0]]);
    assert_eq!(world, vec![points[0]]);
    assert_eq!(brs.len(), 1);
}

#[test]
fn the_next_best_view_count_is_of_positions_in_un_posed_images() {
    let (cluster, image, _pos, points, is_dir) = three_kinds();
    let counts = next_best_view_counts(&cluster, &image, &[false, false], &points, &is_dir);
    assert_eq!(counts, vec![1, 1]);
    let counts = next_best_view_counts(&cluster, &image, &[false, true], &points, &is_dir);
    assert_eq!(counts, vec![1, 0]);
}

#[test]
fn the_inlier_fraction_is_over_positions_alone() {
    // Image 0 at the origin looking along -Z: the position projects exactly
    // onto its keypoint, and the direction's keypoint is where the direction
    // projects. Read as a position under a translated camera it would be
    // pixels off; as a direction it is not counted at all.
    let cam = test_cam(F0);
    let r = UnitQuaternion::identity();
    let t = Vector3::new(0.3, 0.0, 0.0);
    let x = [0.0, 0.0, -5.0];
    let d = [0.6, 0.0, -0.8];
    let c = Vector3::new(x[0], x[1], x[2]) + t;
    let (u0, v0) = cam.ray_to_pixel([c.x, c.y, c.z]).unwrap();
    let (u1, v1) = cam.ray_to_pixel(d).unwrap();
    let cluster = vec![0, 1, 2];
    let pos = vec![[u0, v0], [u1, v1], [10.0, 10.0]];
    let points = vec![x, d, [f64::NAN; 3]];
    let is_dir = vec![false, true, false];
    let f = image_inlier_fraction(&cam, &r, &t, &[0, 1, 2], &cluster, &pos, &points, &is_dir);
    assert_eq!(f, 1.0);
    // With no position among its observations the fraction is 0.
    let f = image_inlier_fraction(&cam, &r, &t, &[1, 2], &cluster, &pos, &points, &is_dir);
    assert_eq!(f, 0.0);
}

/// Of each posed image's observations of placed clusters, a direction's among
/// them, the nearest half by its own residuals are marked, however large they
/// are, and none of an un-posed image or of an unplaced cluster.
#[test]
fn the_nearest_observations_are_each_image_s_own() {
    let cam = test_cam(F0);
    let points = vec![
        [0.0, 0.0, -5.0],
        [0.5, 0.0, -5.0],
        [0.0, 0.5, -5.0],
        [0.6, 0.0, -0.8],
        [f64::NAN; 3],
    ];
    let is_dir = vec![false, false, false, true, false];
    // The horizontal offsets of the five clusters' keypoints in each image.
    let offsets = [
        [1.0, 2.0, 3.0, 0.5, 0.0],
        [90.0, 60.0, 80.0, 70.0, 0.0],
        [0.0; 5],
    ];
    let (mut cluster, mut image, mut pos) = (Vec::new(), Vec::new(), Vec::new());
    for (c, x) in points.iter().enumerate() {
        for (i, offsets) in offsets.iter().enumerate() {
            let (u, v) = cam.ray_to_pixel(*x).unwrap_or((400.0, 400.0));
            cluster.push(c as u32);
            image.push(i as u32);
            pos.push([u + offsets[c], v]);
        }
    }
    let marked = nearest_observations(
        &cam,
        &cluster,
        &image,
        &pos,
        &[UnitQuaternion::identity(); 3],
        &[Vector3::zeros(); 3],
        &points,
        &is_dir,
        &[true, true, false],
        0.5,
    );
    let of_image = |i: u32| -> Vec<u32> {
        (0..marked.len())
            .filter(|&k| marked[k] && image[k] == i)
            .map(|k| cluster[k])
            .collect()
    };
    assert_eq!(of_image(0), vec![0, 3]);
    assert_eq!(of_image(1), vec![1, 3]);
    assert!(of_image(2).is_empty());
}

/// How far a point moves, over one growth adjustment from the true state,
/// because one of its observations, displaced by `px`, is there.
fn pull_of_a_displaced_observation(px: f64) -> f64 {
    let mut scene = orbit_scene(12, 240, 0.2, 0.4, &mut Lcg(3));
    let n_img = scene.quats.len();
    let k = 20;
    scene.pos[k][0] += px;
    let point_with = |counted: bool| {
        let mut quats = scene.quats.clone();
        let mut trans: Vec<Vector3<f64>> = (0..n_img)
            .map(|i| -(scene.quats[i] * scene.centers[i]))
            .collect();
        let mut points: Vec<[f64; 3]> = scene.world.iter().map(|x| [x.x, x.y, x.z]).collect();
        let mut ba_mask = vec![true; scene.cluster.len()];
        ba_mask[k] = counted;
        run_grow_ba(
            &test_cam(F0),
            &scene.cluster,
            &scene.image,
            &scene.pos,
            &mut quats,
            &mut trans,
            &mut points,
            &mut vec![false; scene.world.len()],
            &vec![true; n_img],
            &(0..n_img).collect::<Vec<_>>(),
            &ba_mask,
            None,
            &PointOrder::Rank(vec![0.0; scene.world.len()]),
            &GrowOptions::default(),
            &mut 0,
            &Progress::none(),
        )
        .unwrap();
        Vector3::from(points[scene.cluster[k] as usize])
    };
    (point_with(true) - point_with(false)).norm()
}

/// An observation 3 px off, over 5σ, about 1.2 px, and under the guard, 20σ,
/// is solved over and pulls its point: a growth adjustment's set-aside floor,
/// 13.3 px here, keeps it from being set aside.
#[test]
fn a_growth_adjustment_sets_aside_nothing_under_the_floor() {
    let pull = pull_of_a_displaced_observation(3.0);
    assert!(pull > 1e-3, "3 px off moves the point {pull}");
}

#[test]
fn a_rollback_restores_the_representation_with_the_rest() {
    let quats = vec![UnitQuaternion::identity(); 2];
    let trans = vec![Vector3::new(1.0, 2.0, 3.0); 2];
    let points = vec![[0.0, 0.0, -5.0], [0.6, 0.0, -0.8], [f64::NAN; 3]];
    let is_dir = vec![false, true, false];
    let ba_mask = vec![true, false, true];
    let saved = Rollback::take(&quats, &trans, &points, &is_dir, &ba_mask, 2);

    // What a verification adjustment may change, all of it.
    let (mut q, mut t, mut p, mut d, mut m) = (
        quats.clone(),
        trans.clone(),
        points.clone(),
        is_dir.clone(),
        ba_mask.clone(),
    );
    q[1] = UnitQuaternion::from_scaled_axis(Vector3::new(0.1, 0.0, 0.0));
    t[1] = Vector3::zeros();
    p[0] = [0.0, 0.0, 1.0];
    p[2] = [1.0, 1.0, 1.0];
    d[0] = true;
    d[1] = false;
    m[1] = true;
    let mut since = 0;

    saved.restore(&mut q, &mut t, &mut p, &mut d, &mut m, &mut since);
    assert_eq!(q, quats);
    assert_eq!(t, trans);
    assert_eq!(p[0], points[0]);
    assert_eq!(p[1], points[1]);
    assert!(p[2][0].is_nan());
    assert_eq!(d, is_dir);
    assert_eq!(m, ba_mask);
    assert_eq!(since, 2);
}

#[test]
fn focal_release_pulls_toward_truth() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(16, 240, 0.2, 0.4, &mut rng);
    // Growth runs at a 5%-off focal; the finishing release recovers it.
    let f_off = 1.05 * F0;
    let out = grow(&scene, &test_cam(f_off), 3, &GrowOptions::default());
    assert!(out.posed.iter().all(|&p| p));
    assert!(
        (out.focal - F0).abs() < (f_off - F0).abs(),
        "release did not improve: {} vs input {f_off}",
        out.focal
    );
    assert!(
        (out.focal - F0).abs() / F0 < 0.02,
        "released focal {} vs truth {F0}",
        out.focal
    );
}

#[test]
fn determinism_same_inputs() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(14, 200, 0.2, 0.4, &mut rng);
    let opts = GrowOptions {
        seed: 42,
        ..Default::default()
    };
    let a = grow(&scene, &test_cam(F0), 3, &opts);
    let b = grow(&scene, &test_cam(F0), 3, &opts);
    assert_growth_bits_eq(&a, &b);
}

// ── Bounded adjustments ──────────────────────────────────────────────────────

#[test]
fn ba_window_at_or_above_posed_reproduces_unbounded() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(14, 200, 0.2, 0.4, &mut rng);
    let unbounded = grow(&scene, &test_cam(F0), 3, &GrowOptions::default());
    let windowed = grow(
        &scene,
        &test_cam(F0),
        3,
        &GrowOptions {
            ba_window: 14,
            ..Default::default()
        },
    );
    assert_growth_bits_eq(&unbounded, &windowed);
}

#[test]
fn bounded_window_still_registers_full_orbit() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(16, 240, 0.2, 0.4, &mut rng);
    let out = grow(
        &scene,
        &test_cam(F0),
        3,
        &GrowOptions {
            ba_window: 5,
            ..Default::default()
        },
    );
    assert!(out.posed.iter().all(|&p| p), "posed {:?}", out.posed);
    let (max_c, max_r) = camera_errors(&scene, &out);
    assert!(max_c < 0.05, "center error {max_c} of spread");
    assert!(max_r < 2.0, "rotation error {max_r} deg");
}

#[test]
fn anchor_every_matches_frontier_on_converged_loop() {
    // Below the finishing adjustment's ~120-camera spread subset the
    // finishing pass is effectively global, so frontier-only and anchored
    // runs converge to the same answer on this scene — a strict
    // "anchored beats frontier" comparison here measures platform float
    // noise (an earlier version of this test flipped orderings at 1e-10
    // between platforms). At unit-test scale the anchor path is exercised
    // and must not degrade the result; the strict comparison needs a
    // loop longer than the finishing subset — see the `#[ignore]`d test
    // below, and the spec's testing-requirements note.
    let mut rng = Lcg(19);
    let scene = orbit_scene(30, 420, 0.4, 0.35, &mut rng);
    let frontier = grow(
        &scene,
        &test_cam(F0),
        3,
        &GrowOptions {
            ba_window: 5,
            ..Default::default()
        },
    );
    let anchored = grow(
        &scene,
        &test_cam(F0),
        3,
        &GrowOptions {
            ba_window: 5,
            anchor_every: 3,
            ..Default::default()
        },
    );
    assert!(frontier.posed.iter().all(|&p| p));
    assert!(anchored.posed.iter().all(|&p| p));
    let (front_c, _) = camera_errors(&scene, &frontier);
    let (anch_c, _) = camera_errors(&scene, &anchored);
    assert!(
        anch_c < 0.05,
        "anchored max center error {anch_c} of spread"
    );
    assert!(
        anch_c <= front_c * 1.05 + 1e-6,
        "anchored max center error {anch_c} materially worse than \
         frontier-only {front_c}"
    );
}

#[test]
#[ignore = "long loop (> finishing subset); minutes-scale — run manually"]
fn anchor_every_beats_frontier_only_on_long_loop() {
    // The discriminative version: 140 cameras exceed the finishing
    // adjustment's ~120-camera spread subset, so the finishing pass stays
    // partial, frontier-only drift survives to the final state, and the
    // anchored run must beat it by a real margin.
    let mut rng = Lcg(19);
    let scene = orbit_scene(140, 700, 0.5, 0.35, &mut rng);
    let frontier = grow(
        &scene,
        &test_cam(F0),
        3,
        &GrowOptions {
            ba_window: 6,
            ..Default::default()
        },
    );
    let anchored = grow(
        &scene,
        &test_cam(F0),
        3,
        &GrowOptions {
            ba_window: 6,
            anchor_every: 3,
            ..Default::default()
        },
    );
    let n_front = frontier.posed.iter().filter(|&&p| p).count();
    let n_anch = anchored.posed.iter().filter(|&&p| p).count();
    assert!(n_front >= 130, "frontier-only posed only {n_front}/140");
    assert!(n_anch >= 130, "anchored posed only {n_anch}/140");
    let (front_c, _) = camera_errors(&scene, &frontier);
    let (anch_c, _) = camera_errors(&scene, &anchored);
    assert!(
        anch_c < 0.8 * front_c,
        "anchored max center error {anch_c} should beat frontier-only \
         {front_c} by a real margin"
    );
}

#[test]
fn ba_cluster_cap_still_registers() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(14, 200, 0.2, 0.4, &mut rng);
    let n_cl = scene.world.len();
    let out = grow(
        &scene,
        &test_cam(F0),
        3,
        &GrowOptions {
            ba_cluster_cap: n_cl / 2,
            ..Default::default()
        },
    );
    assert!(out.posed.iter().all(|&p| p));
    let (max_c, max_r) = camera_errors(&scene, &out);
    assert!(max_c < 0.05, "center error {max_c} of spread");
    assert!(max_r < 2.0, "rotation error {max_r} deg");
}

// ── Gates: deferral, verified force-accept, restore-on-reject ────────────────

#[test]
fn junk_dominated_image_is_deferred_then_force_accepted() {
    let mut rng = Lcg(7);
    let mut scene = orbit_scene(14, 320, 0.2, 0.4, &mut rng);
    // The victim sits opposite the seed (0..3) on the orbit, so by the time
    // growth reaches it the acceptance gate is armed with a clean median.
    let victim = 7u32;
    let (n_good, n_junk) = corrupt_image(&mut scene, victim, 0.8, &mut rng);
    assert!(
        n_good >= 15,
        "fixture needs a P3P-findable consensus: {n_good}"
    );
    assert!(n_junk > 3 * n_good, "fixture must be junk-dominated");

    let out = grow(&scene, &test_cam(F0), 3, &GrowOptions::default());
    assert!(
        out.posed[victim as usize],
        "junk-dominated image should force-accept through its consensus"
    );
    // Its verified pose is accurate despite the junk observations.
    let q = out.quaternions_wxyz[victim as usize];
    let rq = UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]));
    let t = out.translations[victim as usize];
    let est_center = -(rq.inverse() * Vector3::new(t[0], t[1], t[2]));
    // Compare in the reconstruction gauge via all posed cameras.
    let (max_c, max_r) = camera_errors(&scene, &out);
    assert!(max_c < 0.05, "center error {max_c} of spread");
    assert!(max_r < 2.0, "rotation error {max_r} deg");
    assert!(est_center.iter().all(|v| v.is_finite()));
}

/// The verification adjustment's rule, through the adjustment growth runs: an
/// image posed about 18 px off, as the neighbour-initialised fallback poses a
/// force-accepted image, is brought in by a growth adjustment whose guard
/// spares its observations, and left where it is by one whose guard does not.
/// The passes' resection is kept from running, as it found no consensus on the
/// test data's force-accepted images, so only the solve can move the image.
#[test]
fn the_guard_sparing_a_new_image_lets_the_adjustment_bring_it_in() {
    let mut rng = Lcg(3);
    let scene = orbit_scene(12, 240, 0.2, 0.4, &mut rng);
    let cam = test_cam(F0);
    let n_img = scene.quats.len();
    let victim = 6;
    let spared: Vec<bool> = scene.image.iter().map(|&i| i as usize == victim).collect();
    let passes = AdjustmentPassesOptions {
        max_passes: GROW_MAX_PASSES,
        resection: StuckResectionOptions {
            resect: ResectPoseOptions {
                min_consensus: usize::MAX,
                ..ResectPoseOptions::default()
            },
            ..StuckResectionOptions::default()
        },
        ..AdjustmentPassesOptions::default()
    };
    let run = |guard_spared: Option<&[bool]>| {
        let mut quats = scene.quats.clone();
        let mut trans: Vec<Vector3<f64>> = (0..n_img)
            .map(|i| -(scene.quats[i] * scene.centers[i]))
            .collect();
        // 1.5° about the camera's own vertical, its centre kept: about 18 px
        // at the 700 px focal, against a guard of 20σ, under 5 px.
        quats[victim] = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 1.5f64.to_radians())
            * quats[victim];
        trans[victim] = -(quats[victim] * scene.centers[victim]);
        let mut points: Vec<[f64; 3]> = scene.world.iter().map(|x| [x.x, x.y, x.z]).collect();
        let adjusted = adjust_images(
            &cam,
            &scene.cluster,
            &scene.image,
            &scene.pos,
            &mut quats,
            &mut trans,
            &mut points,
            &vec![false; scene.world.len()],
            &vec![true; scene.cluster.len()],
            vec![true; n_img],
            &PointOrder::Rank(vec![0.0; scene.world.len()]),
            CameraRelease::HELD,
            passes.clone(),
            FreePointPolicy::default(),
            guard_spared,
            &Progress::none(),
        )
        .unwrap();
        let within = (0..scene.cluster.len())
            .filter(|&k| scene.image[k] as usize == victim && adjusted.residual_norms[k] < 1.0)
            .count();
        // Relative to image 0, so that the gauge the adjustment leaves free
        // does not count.
        let error = ((quats[victim] * quats[0].inverse())
            * (scene.quats[victim] * scene.quats[0].inverse()).inverse())
        .angle()
        .to_degrees();
        (error, within)
    };
    let (spared_error, spared_within) = run(Some(&spared));
    let (guarded_error, guarded_within) = run(None);
    let n_victim = spared.iter().filter(|&&s| s).count();
    assert!(
        spared_error < 0.05,
        "the spared image ends {spared_error}° off"
    );
    assert!(
        spared_within * 10 >= n_victim * 9,
        "{spared_within} of {n_victim} within 1 px"
    );
    // The guarded image is left where it started, 1.5° off against the
    // others.
    assert!(
        guarded_error > 1.4,
        "the guarded image moved to {guarded_error}°"
    );
    assert_eq!(guarded_within, 0);
}

/// Add an image at the centre of image `base`, turned `delta_deg` about the
/// vertical from it, that observes the first `n_good + n_junk` of `base`'s
/// points in the frame: `n_good` at their projections with 0.2 px of noise,
/// the rest displaced from them by 50 to 120 px, as mismatches with nearby
/// features are. Returns the new image's index; its rows are the last of
/// each cluster's run, `n_good` good ones first in cluster order.
fn add_turned_neighbour(
    scene: &mut Scene,
    base: usize,
    delta_deg: f64,
    n_good: usize,
    n_junk: usize,
    rng: &mut Lcg,
) -> usize {
    let cam = test_cam(F0);
    let image = scene.quats.len();
    let q = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), delta_deg.to_radians())
        * scene.quats[base];
    let c = scene.centers[base];
    scene.quats.push(q);
    scene.centers.push(c);
    let seen: BTreeSet<u32> = (0..scene.image.len())
        .filter(|&k| scene.image[k] as usize == base)
        .map(|k| scene.cluster[k])
        .collect();
    let mut rows: Vec<(u32, u32, [f64; 2])> = (0..scene.cluster.len())
        .map(|k| (scene.cluster[k], scene.image[k], scene.pos[k]))
        .collect();
    let mut added = 0;
    for &cl in &seen {
        if added == n_good + n_junk {
            break;
        }
        let pc = q * (scene.world[cl as usize] - c);
        if pc.z >= -1e-6 {
            continue;
        }
        let Some((u, v)) = cam.ray_to_pixel([pc.x, pc.y, pc.z]) else {
            continue;
        };
        if !(0.0..W as f64).contains(&u) || !(0.0..H as f64).contains(&v) {
            continue;
        }
        let (du, dv) = if added < n_good {
            (0.2 * rng.gaussian(), 0.2 * rng.gaussian())
        } else {
            let r = rng.uniform(50.0, 120.0);
            let a = rng.uniform(0.0, std::f64::consts::TAU);
            (r * a.cos(), r * a.sin())
        };
        rows.push((cl, image as u32, [u + du, v + dv]));
        added += 1;
    }
    assert_eq!(added, n_good + n_junk, "image {base} sees too few points");
    // The new image has the largest index, so this keeps every other row in
    // its place.
    rows.sort_by_key(|r| (r.0, r.1));
    scene.cluster = rows.iter().map(|r| r.0).collect();
    scene.image = rows.iter().map(|r| r.1).collect();
    scene.pos = rows.iter().map(|r| r.2).collect();
    image
}

/// A growth adjustment spares the nearest half of each image's observations
/// from the guard, so a force-accept's verification adjustment brings in an
/// image the fallback poses well off its true pose. The image sits at a
/// neighbour's centre, turned 8° from it, and 12 of its 22 observations are
/// mismatches tens of pixels off: too few good ones for a P3P consensus, so
/// its resection refines from the neighbours' poses and lands where under 0.1
/// of its observations are within 3 px, below the gate, while at its true pose
/// 10 of 22 are, above it. So growth defers it and registers it, if at all, by
/// the force-accept, whose adjustment has to move it to its true pose. Over 8
/// consecutive captures growth brings the image to within 0.1° of its true
/// pose, its good observations within 1 px, on at least 6, and never keeps it
/// 1° off or more. With the guard sparing every observation of every image,
/// mismatches with the rest, it brings it in on 4 of them, and with no sparing
/// on none. The junk decides single captures, so the count is what is
/// asserted.
#[test]
fn a_force_accepted_image_the_fallback_poses_off_is_brought_in() {
    let cam = test_cam(F0);
    let seeds = 1..=8;
    let mut brought_in = Vec::new();
    for seed in seeds {
        let mut rng = Lcg(seed);
        let mut scene = orbit_scene(12, 240, 0.2, 0.4, &mut rng);
        let (n_good, n_junk) = (10, 12);
        let victim = add_turned_neighbour(&mut scene, 6, 8.0, n_good, n_junk, &mut rng);
        let rows: Vec<usize> = (0..scene.image.len())
            .filter(|&k| scene.image[k] as usize == victim)
            .collect();

        // Growth's resection, from the neighbour's pose against the true points,
        // finds no consensus and scores under the gate, which the true pose
        // clears.
        let uv: Vec<[f64; 2]> = rows.iter().map(|&k| scene.pos[k]).collect();
        let world: Vec<[f64; 3]> = rows
            .iter()
            .map(|&k| {
                let x = scene.world[scene.cluster[k] as usize];
                [x.x, x.y, x.z]
            })
            .collect();
        let bearings: Vec<Vector3<f64>> = uv
            .iter()
            .map(|p| Vector3::from(cam.pixel_to_ray(p[0], p[1]).unwrap()))
            .collect();
        let neighbour = (scene.quats[6], -(scene.quats[6] * scene.centers[6]));
        let resected = resect_one(
            &cam,
            &uv,
            &world,
            &bearings,
            &[neighbour],
            &ResectPoseOptions::default(),
        )
        .unwrap();
        assert!(resected.consensus.is_none());
        assert!(
            resected.inlier_fraction < 0.1,
            "the fallback scores {}",
            resected.inlier_fraction
        );
        let truth = inlier_fraction_within(
            &cam,
            &scene.quats[victim],
            &(-(scene.quats[victim] * scene.centers[victim])),
            &uv,
            &world,
            INLIER_PX,
        );
        assert_eq!(truth, n_good as f64 / (n_good + n_junk) as f64);

        let out = grow(&scene, &cam, 3, &GrowOptions::default());
        if !out.posed[victim] {
            continue;
        }
        // Relative to image 0, so that the gauge does not count.
        let rot = |i: usize| {
            let q = out.quaternions_wxyz[i];
            UnitQuaternion::from_quaternion(Quaternion::new(q[0], q[1], q[2], q[3]))
        };
        let error = ((rot(victim) * rot(0).inverse())
            * (scene.quats[victim] * scene.quats[0].inverse()).inverse())
        .angle()
        .to_degrees();
        assert!(error < 1.0, "seed {seed}: kept {error}° off");
        let good_fit = rows[..n_good].iter().all(|&k| out.residual_norms[k] < 1.0);
        if error < 0.1 && good_fit {
            brought_in.push(seed);
        }
    }
    assert!(
        brought_in.len() >= 6,
        "brought in on seeds {brought_in:?} of 8 only"
    );
}

/// A seed image whose camera is misplaced, with good keypoints and 10
/// observations to join it to the rest, is brought to its true pose by
/// growth's ordinary adjustments. Its residuals all point one way and start
/// at 9 to 75 px, over a guard of 20σ, about 4 px, and 10 observations are
/// too few for the passes' resection, so without the sparing of its nearest
/// ones the adjustments leave it where it started.
#[test]
fn a_misplaced_seed_image_with_few_observations_is_brought_in() {
    let cam = test_cam(F0);
    let victim = 1;
    for (seed, delta_deg) in [(3, 1.0f64), (4, 2.0), (5, 6.0)] {
        let mut scene = orbit_scene(12, 240, 0.2, 0.4, &mut Lcg(seed));
        // Ten of the image's observations, spread over its run.
        let own: Vec<usize> = (0..scene.image.len())
            .filter(|&k| scene.image[k] == victim)
            .collect();
        let kept: Vec<usize> = (0..10).map(|j| own[j * own.len() / 10]).collect();
        let keep = |k: usize| scene.image[k] != victim || kept.contains(&k);
        let rows: Vec<usize> = (0..scene.image.len()).filter(|&k| keep(k)).collect();
        scene.cluster = rows.iter().map(|&k| scene.cluster[k]).collect();
        scene.pos = rows.iter().map(|&k| scene.pos[k]).collect();
        scene.image = rows.iter().map(|&k| scene.image[k]).collect();

        let (mut q, mut t, idx) = scene.seed(3);
        let i = victim as usize;
        let turned = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), delta_deg.to_radians())
            * scene.quats[i];
        q[i] = [turned.w, turned.i, turned.j, turned.k];
        t[i] = (-(turned * scene.centers[i])).into();
        let out = grow_reconstruction(
            &scene.cluster,
            &scene.image,
            &scene.pos,
            &cam,
            &q,
            &t,
            &idx,
            &GrowOptions::default(),
            &Progress::none(),
        )
        .unwrap();
        assert!(out.posed.iter().all(|&p| p), "seed {seed}");
        let (max_c, max_r) = camera_errors(&scene, &out);
        assert!(max_r < 0.3, "seed {seed}: rotation error {max_r}°");
        assert!(max_c < 0.02, "seed {seed}: center error {max_c} of spread");
    }
}

#[test]
fn all_junk_image_is_force_rejected() {
    let mut rng = Lcg(7);
    let mut scene = orbit_scene(14, 240, 0.2, 0.4, &mut rng);
    // Opposite the seed, so the gate is armed before growth reaches it (a
    // seed-adjacent junk image would be the FIRST resection, which is ungated
    // by design — nothing has been accepted to gate against yet).
    let victim = 7u32;
    corrupt_image(&mut scene, victim, 1.0, &mut rng);

    let out = grow(&scene, &test_cam(F0), 3, &GrowOptions::default());
    assert!(
        !out.posed[victim as usize],
        "an all-junk image must not survive force-accept verification"
    );
    assert_eq!(out.posed.iter().filter(|&&p| p).count(), 13);
    // Its observations are invalid in the output.
    for (k, &i) in scene.image.iter().enumerate() {
        if i == victim {
            assert!(out.residual_norms[k].is_infinite());
        }
    }
    // The rejected force-accept restored the prior state: the remaining
    // cameras are as accurate as a clean growth.
    let (max_c, max_r) = camera_errors(&scene, &out);
    assert!(max_c < 0.02, "center error {max_c} of spread");
    assert!(max_r < 0.5, "rotation error {max_r} deg");
}

#[test]
fn a_rejected_force_accept_among_directions_leaves_them_as_they_were() {
    // The all-junk force-accept again, now with a far field the adjustments
    // store as directions, so the state the rejection restores holds
    // directions (the restore itself is `a_rollback_restores_the_
    // representation_with_the_rest`). Every direction comes back a unit row
    // of the far field and every near point a position.
    let mut rng = Lcg(7);
    let mut scene = orbit_scene(14, 240, 0.2, 0.4, &mut rng);
    let n_near = scene.world.len();
    let n_far = add_far_clusters(&mut scene, 60, 1.0e6, 0.2, &mut rng);
    let victim = 7u32;
    corrupt_image(&mut scene, victim, 1.0, &mut rng);

    let out = grow(&scene, &test_cam(F0), 3, &GrowOptions::default());
    assert!(!out.posed[victim as usize]);
    assert_eq!(out.posed.iter().filter(|&&p| p).count(), 13);
    let far_dirs = out.point_at_infinity[n_near..]
        .iter()
        .filter(|&&d| d)
        .count();
    assert!(
        far_dirs * 10 >= n_far * 8,
        "{far_dirs} of {n_far} far clusters"
    );
    assert!(!out.point_at_infinity[..n_near].iter().any(|&d| d));
    assert_representation_consistent(&out);
    let (max_c, max_r) = camera_errors(&scene, &out);
    assert!(max_c < 0.02, "center error {max_c} of spread");
    assert!(max_r < 0.5, "rotation error {max_r} deg");
}

/// Every row `point_at_infinity` marks is a unit direction, and no other row is
/// one: the representation travels with the row through every adjustment,
/// refill and restore. Returns the number of directions.
fn assert_representation_consistent(out: &ReconstructionGrowth) -> usize {
    let unit = |p: &[f64; 3]| ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0).abs() < 1e-9;
    for (c, row) in out.points.iter().enumerate() {
        assert_eq!(
            unit(row),
            out.point_at_infinity[c],
            "cluster {c}: row {row:?}, point_at_infinity {}",
            out.point_at_infinity[c]
        );
    }
    out.point_at_infinity.iter().filter(|&&d| d).count()
}

#[test]
fn the_finishing_adjustment_s_representation_is_the_one_returned() {
    // A far field 10^5 units out, where the finishing adjustment, at the
    // released focal and over its own observation set, stores a point in the
    // other representation than the growth adjustments left it in; and a
    // partly junk image. The result's rows and flags agree throughout.
    let mut rng = Lcg(9);
    let mut scene = orbit_scene(14, 240, 0.2, 0.4, &mut rng);
    let n_near = scene.world.len();
    let n_far = add_far_clusters(&mut scene, 120, 1.0e5, 0.5, &mut rng);
    corrupt_image(&mut scene, 5, 0.6, &mut rng);

    let out = grow(&scene, &test_cam(F0), 3, &GrowOptions::default());
    let dirs = assert_representation_consistent(&out);
    assert!(dirs >= 10, "{dirs} directions of {n_far} far clusters");
    assert!(!out.point_at_infinity[..n_near].iter().any(|&d| d));
    let (max_c, max_r) = camera_errors(&scene, &out);
    assert!(max_c < 0.02, "center error {max_c} of spread");
    assert!(max_r < 0.5, "rotation error {max_r} deg");
}

// ── Degenerate inputs ────────────────────────────────────────────────────────

#[test]
fn no_seed_poses_returns_input_state() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(10, 120, 0.2, 0.4, &mut rng);
    let out = grow_reconstruction(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &test_cam(F0),
        &[],
        &[],
        &[],
        &GrowOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert!(out.posed.iter().all(|&p| !p));
    assert!(out.points.iter().all(|p| p[0].is_nan()));
    assert!(out.residual_norms.iter().all(|r| r.is_infinite()));
    assert_eq!(out.focal, F0);
    for q in &out.quaternions_wxyz {
        assert_eq!(q, &[1.0, 0.0, 0.0, 0.0]);
    }
}

#[test]
fn all_images_below_min_obs_returns_input_state() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(10, 120, 0.2, 0.4, &mut rng);
    let (q, t, idx) = scene.seed(3);
    let out = grow_reconstruction(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &test_cam(F0),
        &q,
        &t,
        &idx,
        &GrowOptions {
            min_obs: 100_000,
            ..Default::default()
        },
        &Progress::none(),
    )
    .unwrap();
    // Seed poses pass through (quaternions modulo the input unit
    // re-normalization); nothing else registers.
    assert_eq!(out.posed.iter().filter(|&&p| p).count(), 3);
    for (k, &i) in idx.iter().enumerate() {
        for (a, b) in out.quaternions_wxyz[i as usize].iter().zip(&q[k]) {
            assert!((a - b).abs() < 1e-14);
        }
        assert_eq!(out.translations[i as usize], t[k]);
    }
    assert_eq!(out.focal, F0);
    // The seed still triangulates its covisible clusters.
    assert!(out.points.iter().any(|p| p[0].is_finite()));
}

#[test]
fn no_triangulable_clusters_returns_input_state() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(10, 120, 0.2, 0.4, &mut rng);
    // A single seed pose triangulates nothing, so no image ever has a valid
    // 2D-3D candidate set.
    let (q, t, idx) = scene.seed(1);
    let out = grow_reconstruction(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &test_cam(F0),
        &q,
        &t,
        &idx,
        &GrowOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.posed.iter().filter(|&&p| p).count(), 1);
    for (a, b) in out.quaternions_wxyz[0].iter().zip(&q[0]) {
        assert!((a - b).abs() < 1e-14);
    }
    assert_eq!(out.translations[0], t[0]);
    assert!(out.points.iter().all(|p| p[0].is_nan()));
    assert_eq!(out.focal, F0);
}

#[test]
fn empty_inputs_return_empty_growth() {
    let out = grow_reconstruction(
        &[],
        &[],
        &[],
        &test_cam(F0),
        &[],
        &[],
        &[],
        &GrowOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert!(out.posed.is_empty());
    assert!(out.points.is_empty());
    assert!(out.residual_norms.is_empty());
    assert_eq!(out.focal, F0);
}

// ── resect_images_batch ──────────────────────────────────────────────────────

/// Ground-truth structure and seed poses for the batch resection tests.
type BatchFixture = (Vec<[f64; 3]>, Vec<[f64; 4]>, Vec<[f64; 3]>, Vec<u32>);

fn batch_fixture(scene: &Scene) -> BatchFixture {
    let points: Vec<[f64; 3]> = scene.world.iter().map(|w| [w.x, w.y, w.z]).collect();
    let (q, t, idx) = scene.seed(3);
    (points, q, t, idx)
}

#[test]
fn batch_resection_registers_all_images_against_structure() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(14, 240, 0.2, 0.4, &mut rng);
    let (points, q, t, idx) = batch_fixture(&scene);
    let image_list: Vec<u32> = (0..14).collect();
    let out = resect_images_batch(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &test_cam(F0),
        &points,
        &image_list,
        &q,
        &t,
        &idx,
        &ResectOptions::default(),
    )
    .unwrap();
    assert!(
        out.accepted.iter().all(|&a| a),
        "accepted {:?}",
        out.accepted
    );
    // The structure is ground truth, so poses match without a gauge fit.
    for (k, &i) in image_list.iter().enumerate() {
        let qk = out.quaternions_wxyz[k];
        let rq = UnitQuaternion::from_quaternion(Quaternion::new(qk[0], qk[1], qk[2], qk[3]));
        let tk = Vector3::new(
            out.translations[k][0],
            out.translations[k][1],
            out.translations[k][2],
        );
        let center = -(rq.inverse() * tk);
        assert!(
            (center - scene.centers[i as usize]).norm() < 0.05,
            "image {i} center off by {}",
            (center - scene.centers[i as usize]).norm()
        );
        let rel = rq.angle_to(&scene.quats[i as usize]).to_degrees();
        assert!(rel < 0.3, "image {i} rotation off by {rel} deg");
        assert!(out.inlier_fractions[k] > 0.9);
    }
}

#[test]
fn batch_resection_is_deterministic_and_matches_single_calls() {
    let mut rng = Lcg(7);
    let scene = orbit_scene(14, 240, 0.2, 0.4, &mut rng);
    let (points, q, t, idx) = batch_fixture(&scene);
    let image_list: Vec<u32> = (0..14).collect();
    let opts = ResectOptions {
        seed: 5,
        ..Default::default()
    };
    let run = |list: &[u32]| {
        resect_images_batch(
            &scene.cluster,
            &scene.image,
            &scene.pos,
            &test_cam(F0),
            &points,
            list,
            &q,
            &t,
            &idx,
            &opts,
        )
        .unwrap()
    };
    let a = run(&image_list);
    let b = run(&image_list);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for k in 0..image_list.len() {
        assert_eq!(bits(&a.quaternions_wxyz[k]), bits(&b.quaternions_wxyz[k]));
        assert_eq!(bits(&a.translations[k]), bits(&b.translations[k]));
    }
    assert_eq!(bits(&a.inlier_fractions), bits(&b.inlier_fractions));
    assert_eq!(a.accepted, b.accepted);

    // Each image's RANSAC is a pure function of (seed, image index), so a
    // one-image call matches its batch row bit for bit.
    for (k, &i) in image_list.iter().enumerate() {
        let single = run(&[i]);
        assert_eq!(
            bits(&single.quaternions_wxyz[0]),
            bits(&a.quaternions_wxyz[k])
        );
        assert_eq!(bits(&single.translations[0]), bits(&a.translations[k]));
        assert_eq!(
            single.inlier_fractions[0].to_bits(),
            a.inlier_fractions[k].to_bits()
        );
        assert_eq!(single.accepted[0], a.accepted[k]);
    }
}

#[test]
fn batch_resection_gates_junk_and_min_obs() {
    let mut rng = Lcg(7);
    let mut scene = orbit_scene(14, 240, 0.2, 0.4, &mut rng);
    corrupt_image(&mut scene, 13, 1.0, &mut rng);
    let (points, q, t, idx) = batch_fixture(&scene);
    let out = resect_images_batch(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &test_cam(F0),
        &points,
        &[12, 13],
        &q,
        &t,
        &idx,
        &ResectOptions::default(),
    )
    .unwrap();
    assert!(out.accepted[0], "clean image should register");
    assert!(!out.accepted[1], "all-junk image must not clear the gate");

    // min_obs above any candidate count skips every image.
    let skipped = resect_images_batch(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &test_cam(F0),
        &points,
        &[12],
        &q,
        &t,
        &idx,
        &ResectOptions {
            min_obs: 100_000,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!skipped.accepted[0]);
    assert_eq!(skipped.quaternions_wxyz[0], [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(skipped.inlier_fractions[0], 0.0);

    // All-NaN structure: nothing to resect against, empty growth.
    let nan_points = vec![[f64::NAN; 3]; points.len()];
    let none = resect_images_batch(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &test_cam(F0),
        &nan_points,
        &[12],
        &q,
        &t,
        &idx,
        &ResectOptions::default(),
    )
    .unwrap();
    assert!(!none.accepted[0]);
}

/// Parallel arrays of different lengths, decreasing cluster indexes and a
/// camera whose rolling shutter cannot be applied are refused before anything
/// is computed.
#[test]
fn inputs_out_of_shape_are_refused() {
    let cam = test_cam(F0);
    let opts = GrowOptions::default();
    let length = |array, len, reference, expected| GrowError::Length {
        array,
        len,
        reference,
        expected,
    };
    let pos = [[1.0, 2.0]; 3];
    assert_eq!(
        grow_reconstruction(
            &[0, 0, 1],
            &[0, 1],
            &pos,
            &cam,
            &[],
            &[],
            &[],
            &opts,
            &Progress::none()
        )
        .unwrap_err(),
        length("image_indexes", 2, "cluster_indexes", 3)
    );
    assert_eq!(
        grow_reconstruction(
            &[0, 0, 1],
            &[0, 1, 0],
            &pos[..1],
            &cam,
            &[],
            &[],
            &[],
            &opts,
            &Progress::none()
        )
        .unwrap_err(),
        length("positions_xy", 1, "cluster_indexes", 3)
    );
    assert_eq!(
        grow_reconstruction(
            &[0, 0, 1],
            &[0, 1, 0],
            &pos,
            &cam,
            &[[1.0, 0.0, 0.0, 0.0]],
            &[],
            &[0],
            &opts,
            &Progress::none()
        )
        .unwrap_err(),
        length("translations", 0, "posed_indexes", 1)
    );
    assert_eq!(
        grow_reconstruction(
            &[0, 0, 1],
            &[0, 1, 0],
            &pos,
            &cam,
            &[],
            &[],
            &[0],
            &opts,
            &Progress::none()
        )
        .unwrap_err(),
        length("quaternions_wxyz", 0, "posed_indexes", 1)
    );
    assert_eq!(
        grow_reconstruction(
            &[0, 1, 0],
            &[0, 1, 0],
            &pos,
            &cam,
            &[],
            &[],
            &[],
            &opts,
            &Progress::none()
        )
        .unwrap_err(),
        GrowError::ClusterIndexesDecrease { index: 2 }
    );
    let shutter = CameraIntrinsics {
        rolling_shutter: Some(crate::camera::RollingShutter {
            scanlines: crate::camera::RollingShutterScanlines::Rows,
            rates: [1e-3, 0.0, 0.0],
        }),
        ..cam
    };
    assert!(matches!(
        grow_reconstruction(
            &[0, 0, 1],
            &[0, 1, 0],
            &pos,
            &shutter,
            &[],
            &[],
            &[],
            &opts,
            &Progress::none()
        )
        .unwrap_err(),
        GrowError::Camera(_)
    ));
}

/// What a growth reported: the phases it entered, in order, and its counts
/// of the unit `image`.
#[derive(Default)]
struct Reported {
    phases: Vec<String>,
    image_counts: Vec<(u64, Option<u64>)>,
}

/// A `Progress` reports the registration phase with a count of posed images,
/// a phase per adjustment with the kernel's rounds under it, and the
/// finishing phase; and reporting changes no bit of the result.
#[test]
fn growth_reports_its_phases_and_the_posed_count() {
    use crate::progress::Event;
    use std::sync::Mutex;

    let mut rng = Lcg(11);
    let scene = orbit_scene(12, 200, 0.2, 0.4, &mut rng);
    let cam = test_cam(F0);
    let opts = GrowOptions::default();
    let (q, t, idx) = scene.seed(3);

    let reported = Mutex::new(Reported::default());
    let sink = |event: Event<'_>| {
        let mut r = reported.lock().unwrap();
        match event {
            Event::Enter { phase, .. } => r.phases.push(phase.to_string()),
            Event::Count {
                done,
                total,
                unit: "image",
            } => r.image_counts.push((done, total)),
            _ => {}
        }
    };
    let out = grow_reconstruction(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &cam,
        &q,
        &t,
        &idx,
        &opts,
        &Progress::to(&sink),
    )
    .unwrap();
    assert_growth_bits_eq(&out, &grow(&scene, &cam, 3, &opts));

    let r = reported.into_inner().unwrap();
    assert_eq!(r.phases[0], "Register images");
    // 12 images with 3 seeded: the count starts at 3 and rises by one per
    // registered image to 12.
    let want: Vec<(u64, Option<u64>)> = (3..=12).map(|done| (done, Some(12))).collect();
    assert_eq!(r.image_counts, want);
    // Nine registrations at an adjustment every third give three growth
    // adjustments, and the finishing adjustment is the last one entered.
    let adjustments: Vec<&str> = r
        .phases
        .iter()
        .map(String::as_str)
        .filter(|name| name.ends_with("adjustment"))
        .collect();
    assert_eq!(
        adjustments,
        [
            "Growth adjustment",
            "Growth adjustment",
            "Growth adjustment",
            "Finishing adjustment"
        ]
    );
    // The kernel's own phases are reported under each adjustment's.
    assert!(r.phases.len() > 1 + adjustments.len(), "{:?}", r.phases);
}

/// A `Progress` cancelled before the call, or during an adjustment, stops the
/// growth with `GrowError::Cancelled`.
#[test]
fn a_cancelled_growth_returns_cancelled() {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut rng = Lcg(11);
    let scene = orbit_scene(12, 200, 0.2, 0.4, &mut rng);
    let cam = test_cam(F0);
    let opts = GrowOptions::default();
    let (q, t, idx) = scene.seed(3);
    let run = |progress: &Progress<'_>| {
        grow_reconstruction(
            &scene.cluster,
            &scene.image,
            &scene.pos,
            &cam,
            &q,
            &t,
            &idx,
            &opts,
            progress,
        )
    };

    let flag = AtomicBool::new(true);
    assert_eq!(
        run(&Progress::none().cancelled_by(&flag)).unwrap_err(),
        GrowError::Cancelled
    );

    // Cancelled when the named phase is entered; the count of phases entered
    // after it shows the growth went no further.
    for stop_at in ["Growth adjustment", "Finishing adjustment"] {
        let flag = AtomicBool::new(false);
        let later = std::sync::atomic::AtomicUsize::new(0);
        let sink = |event: Event<'_>| {
            if let Event::Enter { phase, .. } = event {
                if flag.load(Ordering::Relaxed) && phase.ends_with("adjustment") {
                    later.fetch_add(1, Ordering::Relaxed);
                }
                if phase == stop_at {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        };
        assert_eq!(
            run(&Progress::to(&sink).cancelled_by(&flag)).unwrap_err(),
            GrowError::Cancelled,
            "{stop_at}"
        );
        assert_eq!(later.load(Ordering::Relaxed), 0, "{stop_at}");
    }
}

/// Options with no meaning are refused before anything is computed: an
/// acceptance gate that is negative or not finite, and a floor of 0, under
/// which an image with no correspondence could be resected.
#[test]
fn options_without_a_meaning_are_refused() {
    let mut rng = Lcg(11);
    let scene = orbit_scene(6, 40, 0.2, 0.4, &mut rng);
    let cam = test_cam(F0);
    let (q, t, idx) = scene.seed(2);
    let run = |opts: &GrowOptions| {
        grow_reconstruction(
            &scene.cluster,
            &scene.image,
            &scene.pos,
            &cam,
            &q,
            &t,
            &idx,
            opts,
            &Progress::none(),
        )
    };
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
        let err = run(&GrowOptions {
            accept_gate: value,
            ..Default::default()
        })
        .unwrap_err();
        assert!(
            matches!(err, GrowError::AcceptGate { value: v } if v.to_bits() == value.to_bits()),
            "{value}: {err:?}"
        );
        assert!(err.to_string().starts_with("accept_gate is "), "{err}");
    }
    assert_eq!(
        run(&GrowOptions {
            min_obs: 0,
            ..Default::default()
        })
        .unwrap_err(),
        GrowError::MinObs
    );
    // The bounds themselves are accepted.
    assert!(run(&GrowOptions {
        accept_gate: 0.0,
        min_obs: 1,
        ..Default::default()
    })
    .is_ok());
}

/// Growth reads no report of the poses set-aside observations agree on, so
/// neither its growth adjustments nor its finishing adjustment fit them: with
/// 5% of the keypoints moved to random pixels the passes set observations
/// aside, and no "set-aside poses" phase is entered.
#[test]
fn growth_fits_no_set_aside_poses() {
    use crate::progress::Event;
    use std::sync::Mutex;

    let mut rng = Lcg(11);
    let mut scene = orbit_scene(12, 200, 0.2, 0.4, &mut rng);
    let mut moved = Lcg(1003);
    for p in scene.pos.iter_mut() {
        if moved.uniform(0.0, 1.0) < 0.05 {
            *p = [moved.uniform(0.0, W as f64), moved.uniform(0.0, H as f64)];
        }
    }
    let cam = test_cam(F0);
    let (q, t, idx) = scene.seed(3);
    let entered = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, .. } = event {
            entered.lock().unwrap().push(phase.to_string());
        }
    };
    grow_reconstruction(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &cam,
        &q,
        &t,
        &idx,
        &GrowOptions::default(),
        &Progress::to(&sink),
    )
    .unwrap();
    let entered = entered.into_inner().unwrap();
    assert!(
        entered.iter().any(|p| p == "Finishing adjustment"),
        "{entered:?}"
    );
    assert!(
        entered.iter().any(|p| p == "decide inclusion"),
        "{entered:?}"
    );
    assert!(
        !entered.iter().any(|p| p == "set-aside poses"),
        "{entered:?}"
    );
}
