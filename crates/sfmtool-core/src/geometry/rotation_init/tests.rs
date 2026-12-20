// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::*;
use crate::geometry::bundle_adjust::DEFAULT_SCHEDULE;
use crate::geometry::rotation_only::test_scenes::{
    aligned_rotation_errors, far_field_scene, rx, ry, similarity_residuals, test_cam, Lcg, Pose,
    Scene, F0, H, W,
};
use crate::progress::Event;

fn options(seed: u64, min_images: usize, max_images: usize) -> RotationInitOptions {
    RotationInitOptions {
        seed,
        min_images,
        max_images,
        ..Default::default()
    }
}

fn outcome(
    scene: &Scene,
    options: &RotationInitOptions,
    progress: &Progress<'_>,
) -> Result<RotationInitOutcome, RotationInitError> {
    rotation_init(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        W,
        H,
        F0,
        options,
        progress,
    )
}

fn not_posed(
    scene: &Scene,
    options: &RotationInitOptions,
) -> Result<RotationInitNotPosed, RotationInitError> {
    match outcome(scene, options, &Progress::none())? {
        RotationInitOutcome::Posed(_) => panic!("the scene was expected to pose nothing"),
        RotationInitOutcome::NotPosed(reason) => Ok(reason),
    }
}

fn run(scene: &Scene, seed: u64, min_images: usize, max_images: usize) -> Option<RotationInit> {
    outcome(
        scene,
        &options(seed, min_images, max_images),
        &Progress::none(),
    )
    .expect("the scene is valid input")
    .posed()
}

/// A capture from one centre: every image turns about the same point, so
/// every correspondence fits a conjugate homography and no edge has a near
/// field. `garbage` clusters are observed by every image at random pixels,
/// which no homography explains, so they are each edge's near field.
fn rotation_scene(garbage: usize, rng: &mut Lcg) -> Scene {
    let cam = test_cam();
    let n_img = 10usize;
    let mid = (n_img - 1) as f64 / 2.0;
    let poses: Vec<Pose> = (0..n_img)
        .map(|i| Pose {
            r: rx(rng.uniform(-0.01, 0.01)) * ry((i as f64 - mid) * 0.04),
            c: Vector3::zeros(),
        })
        .collect();
    let mut scene = Scene {
        cluster: Vec::new(),
        image: Vec::new(),
        pos: Vec::new(),
        poses,
        world: Vec::new(),
        far_cid_start: 0,
    };
    let mut next_cid = 0u32;
    for _ in 0..250 {
        let dir = Vector3::new(rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4), -1.0).normalize();
        let x = dir * rng.uniform(5.0, 50.0);
        let members: Vec<(u32, [f64; 2])> = (0..n_img)
            .filter_map(|i| scene.poses[i].project(&cam, x).map(|p| (i as u32, p)))
            .collect();
        if members.len() < 2 {
            continue;
        }
        for (img, p) in members {
            scene.cluster.push(next_cid);
            scene.image.push(img);
            scene
                .pos
                .push([p[0] + 0.2 * rng.gaussian(), p[1] + 0.2 * rng.gaussian()]);
        }
        scene.world.push(x);
        next_cid += 1;
    }
    for _ in 0..garbage {
        for img in 0..n_img as u32 {
            scene.cluster.push(next_cid);
            scene.image.push(img);
            scene
                .pos
                .push([rng.uniform(0.0, W as f64), rng.uniform(0.0, H as f64)]);
        }
        next_cid += 1;
    }
    scene
}

// ── Rotations, seed, and structure on a far-field-rich scene ─────────────────

#[test]
fn far_field_scene_recovers_rotations_sub_degree() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    let out = run(&scene, 0, 8, 14).expect("far-field scene must initialize");
    assert!(
        out.image_indexes.len() >= 8,
        "posed {}",
        out.image_indexes.len()
    );

    let gt: Vec<Matrix3<f64>> = out
        .image_indexes
        .iter()
        .map(|&i| scene.poses[i as usize].r)
        .collect();
    let est: Vec<Matrix3<f64>> = out
        .quaternions_wxyz
        .iter()
        .map(|q| {
            UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]))
                .to_rotation_matrix()
                .into_inner()
        })
        .collect();
    let errs = aligned_rotation_errors(&gt, &est);
    let max_err = errs.iter().cloned().fold(0.0, f64::max);
    assert!(max_err < 1.0, "rotation errors (deg): {errs:?}");

    // The clusters the finishing adjustment modelled at infinity come back as
    // unit directions, and they are overwhelmingly from the far cloud.
    let at_infinity: Vec<u32> = out
        .points
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            p[0].is_finite()
                && ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 1.0).abs() < 1e-9
        })
        .map(|(c, _)| c as u32)
        .collect();
    assert!(!at_infinity.is_empty());
    let far_hits = at_infinity
        .iter()
        .filter(|&&c| c >= scene.far_cid_start)
        .count();
    assert!(
        far_hits * 10 >= at_infinity.len() * 8,
        "direction rows should be dominated by the far cloud: {far_hits}/{}",
        at_infinity.len()
    );
}

#[test]
fn seed_and_growth_recover_translations_and_structure_up_to_similarity() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    let out = run(&scene, 0, 8, 14).expect("far-field scene must initialize");

    // Camera centers match ground truth up to similarity.
    let est_centers: Vec<Vector3<f64>> = out
        .image_indexes
        .iter()
        .zip(out.quaternions_wxyz.iter().zip(&out.translations))
        .map(|(_, (q, t))| {
            let rq =
                UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]));
            -(rq.inverse() * Vector3::new(t[0], t[1], t[2]))
        })
        .collect();
    let gt_centers: Vec<Vector3<f64>> = out
        .image_indexes
        .iter()
        .map(|&i| scene.poses[i as usize].c)
        .collect();
    let (res, spread) = similarity_residuals(&est_centers, &gt_centers);
    let max_res = res.iter().cloned().fold(0.0, f64::max);
    assert!(
        max_res < 0.05 * spread,
        "center residuals {res:?} vs spread {spread}"
    );

    // Near structure matches ground truth under the same kind of fit: pair
    // recovered near-cluster points with their world positions.
    let mut est_pts = Vec::new();
    let mut gt_pts = Vec::new();
    for cid in 0..scene.far_cid_start as usize {
        let p = out.points[cid];
        if p[0].is_finite() {
            est_pts.push(Vector3::new(p[0], p[1], p[2]));
            gt_pts.push(scene.world[cid]);
        }
    }
    assert!(
        est_pts.len() >= 50,
        "too few near points: {}",
        est_pts.len()
    );
    let (res, spread) = similarity_residuals(&est_pts, &gt_pts);
    let mut sorted = res.clone();
    sorted.sort_by(f64::total_cmp);
    let med = sorted[sorted.len() / 2];
    assert!(
        med < 0.02 * spread,
        "median structure residual {med} vs spread {spread}"
    );

    // Inlier fractions are meaningful and high on a clean synthetic capture.
    assert!(out
        .inlier_fractions
        .iter()
        .all(|&f| (0.0..=1.0).contains(&f)));
    assert!(
        out.inlier_fractions.iter().sum::<f64>() / out.inlier_fractions.len() as f64 > 0.7,
        "inlier fractions {:?}",
        out.inlier_fractions
    );

    // The seed baseline gauge: the two closest-spaced posed cameras cannot be
    // farther apart than the unit seed baseline, and the structure sits at a
    // plausible near-field depth in that gauge (the depth-floor collapse of a
    // finite-far-point adjustment would shrink both by an order of magnitude).
    let rq0 = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
        out.quaternions_wxyz[0][0],
        out.quaternions_wxyz[0][1],
        out.quaternions_wxyz[0][2],
        out.quaternions_wxyz[0][3],
    ));
    let t0 = Vector3::new(
        out.translations[0][0],
        out.translations[0][1],
        out.translations[0][2],
    );
    let mean_depth = est_pts.iter().map(|p| -(rq0 * p + t0).z).sum::<f64>() / est_pts.len() as f64;
    assert!(
        mean_depth > 1.0,
        "near structure collapsed toward the cameras: mean depth {mean_depth}"
    );
}

// ── The finishing adjustment ─────────────────────────────────────────────────

/// The median and worst rotation error, in degrees, of `out`'s poses against
/// `scene`'s after aligning them.
fn rotation_errors_deg(scene: &Scene, out: &RotationInit) -> (f64, f64) {
    let gt: Vec<Matrix3<f64>> = out
        .image_indexes
        .iter()
        .map(|&i| scene.poses[i as usize].r)
        .collect();
    let est: Vec<Matrix3<f64>> = out
        .quaternions_wxyz
        .iter()
        .map(|q| {
            UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]))
                .to_rotation_matrix()
                .into_inner()
        })
        .collect();
    let mut errs = aligned_rotation_errors(&gt, &est);
    errs.sort_by(f64::total_cmp);
    (errs[errs.len() / 2], errs[errs.len() - 1])
}

/// The phases the finishing adjustment opens below its own, by name.
fn adjustment_phases(scene: &Scene, options: &RotationInitOptions) -> Vec<String> {
    let entered = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, depth } = event {
            entered.lock().unwrap().push((phase.to_string(), depth));
        }
    };
    outcome(scene, options, &Progress::to(&sink))
        .unwrap()
        .posed()
        .expect("the far-field scene poses a core");
    let entered = entered.into_inner().unwrap();
    let start = entered
        .iter()
        .position(|(phase, depth)| *depth == 0 && phase == "Finishing adjustment")
        .unwrap();
    entered[start + 1..]
        .iter()
        .map(|(phase, _)| phase.clone())
        .collect()
}

/// By default the finishing adjustment is the adjustment in passes, which
/// opens the consensus start, then a phase per pass with its solve's rounds
/// and its decisions; an explicit schedule runs the staged kernel, which
/// opens only its rounds.
#[test]
fn the_default_finishing_adjustment_runs_the_passes() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    let passes = adjustment_phases(&scene, &options(0, 8, 14));
    assert_eq!(passes.first().map(String::as_str), Some("consensus start"));
    assert!(passes.iter().any(|p| p == "pass"), "{passes:?}");
    assert!(passes.iter().any(|p| p == "decide inclusion"), "{passes:?}");
    let schedule = adjustment_phases(
        &scene,
        &RotationInitOptions {
            schedule: Some(DEFAULT_SCHEDULE.to_vec()),
            ..options(0, 8, 14)
        },
    );
    assert!(!schedule.is_empty(), "{schedule:?}");
    assert!(schedule.iter().all(|p| p == "round"), "{schedule:?}");
}

/// A core of only the seed pair, with 10% of the keypoints moved to random
/// pixels: the pair's relative rotation ends within hundredths of a degree,
/// where the schedule turned it by 5.7° and the passes from the far field's
/// midpoints by more
/// (`specs/core/geometry/bundle-adjustment-measurements.md` § "The rotation
/// initialisation on the passes").
#[test]
fn a_contaminated_two_image_core_holds_its_rotation() {
    let mut rng = Lcg(14);
    let mut scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    let mut moved = Lcg(1003);
    for p in scene.pos.iter_mut() {
        if moved.uniform(0.0, 1.0) < 0.1 {
            *p = [moved.uniform(0.0, W as f64), moved.uniform(0.0, H as f64)];
        }
    }
    let out = run(&scene, 0, 2, 40).expect("the pair is posed");
    assert_eq!(out.image_indexes.len(), 2);
    let (rotation, _) = rotation_errors_deg(&scene, &out);
    assert!(rotation < 0.05, "relative rotation off by {rotation}°");
    // About half of each image's observations are inliers: those of the far
    // field and of the near points the pair triangulates, but not the moved
    // ones.
    assert!(
        out.inlier_fractions.iter().all(|&f| f > 0.3),
        "{:?}",
        out.inlier_fractions
    );
    // The points the passes set aside, those of moved keypoints among them,
    // come back unplaced: every point placed fits its observations in both
    // posed images.
    let cam = test_cam();
    let mut placed = 0;
    for (k, &cid) in scene.cluster.iter().enumerate() {
        let x = Vector3::from(out.points[cid as usize]);
        let Some(slot) = out.image_indexes.iter().position(|&i| i == scene.image[k]) else {
            continue;
        };
        if !x.x.is_finite() {
            continue;
        }
        let q = out.quaternions_wxyz[slot];
        let r = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]));
        let pc = if out.point_at_infinity[cid as usize] {
            r * x
        } else {
            r * x + Vector3::from(out.translations[slot])
        };
        let (u, v) = cam
            .ray_to_pixel([pc.x, pc.y, pc.z])
            .expect("a placed point is in front of the camera");
        let [pu, pv] = scene.pos[k];
        let error = (u - pu).hypot(v - pv);
        assert!(error < 3.0, "cluster {cid} is {error} px off");
        placed += 1;
    }
    assert!(placed > 100, "{placed} observations of placed points");
}

/// A core of 12 of 24 images whose far-field midpoints read, as directions
/// from the world origin, miss their observations: the passes start each
/// far-field cluster at the direction of its observed rays, so every image
/// fits and the rotations are those of the clean scene.
#[test]
fn far_field_clusters_start_at_their_rays_direction() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(24, 130, 160, 0.2, &mut rng);
    let out = run(&scene, 0, 2, 40).expect("the far-field scene poses a core");
    assert_eq!(out.image_indexes.len(), 12);
    let (median, worst) = rotation_errors_deg(&scene, &out);
    assert!(median < 0.005 && worst < 0.01, "{median}°, {worst}°");
    assert!(
        out.inlier_fractions.iter().all(|&f| f > 0.95),
        "{:?}",
        out.inlier_fractions
    );
}

// ── Captures that pose nothing ───────────────────────────────────────────────

#[test]
fn component_below_min_images_is_not_posed() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    // The component can never reach 20 images in a 10-image capture.
    assert_eq!(
        not_posed(&scene, &options(0, 20, 24)),
        Ok(RotationInitNotPosed::ComponentTooSmall {
            images: 10,
            min_images: 20
        })
    );
}

#[test]
fn all_parallax_scene_has_no_rotation_edge() {
    // No far cloud and strong baselines: every candidate homography is either
    // under-supported or fails the conjugate-rotation orthogonality floor.
    let cam = test_cam();
    let mut rng = Lcg(5);
    let n_img = 10usize;
    let mid = (n_img - 1) as f64 / 2.0;
    let poses: Vec<Pose> = (0..n_img)
        .map(|i| Pose {
            r: rx(rng.uniform(-0.02, 0.02)) * ry((i as f64 - mid) * 0.05),
            c: Vector3::new((i as f64 - mid) * 0.8, rng.uniform(-0.1, 0.1), 0.0),
        })
        .collect();
    let mut cluster = Vec::new();
    let mut image = Vec::new();
    let mut pos = Vec::new();
    let mut next_cid = 0u32;
    for _ in 0..250 {
        let x = Vector3::new(
            rng.uniform(-4.0, 4.0),
            rng.uniform(-4.0, 4.0),
            rng.uniform(-8.0, -3.0),
        );
        let members: Vec<(u32, [f64; 2])> = (0..n_img)
            .filter_map(|i| poses[i].project(&cam, x).map(|p| (i as u32, p)))
            .collect();
        if members.len() < 2 {
            continue;
        }
        for (img, p) in members {
            cluster.push(next_cid);
            image.push(img);
            pos.push([p[0] + 0.2 * rng.gaussian(), p[1] + 0.2 * rng.gaussian()]);
        }
        next_cid += 1;
    }
    let out = rotation_init(
        &cluster,
        &image,
        &pos,
        W,
        H,
        F0,
        &RotationInitOptions::default(),
        &Progress::none(),
    );
    assert!(
        matches!(
            out,
            Ok(RotationInitOutcome::NotPosed(
                RotationInitNotPosed::NoRotationEdge
            ))
        ),
        "{out:?}"
    );
}

/// From one centre every correspondence is far field, so the seed edge has
/// no near-field row to take a baseline from.
#[test]
fn single_centre_capture_has_too_few_near_rows() {
    let scene = rotation_scene(0, &mut Lcg(3));
    assert_eq!(
        not_posed(&scene, &RotationInitOptions::default()),
        Ok(RotationInitNotPosed::SeedTooFewNearRows { rows: 0 })
    );
}

/// Random pixels in every image are near-field rows that no translation
/// explains, so few of them triangulate in front of both seed cameras.
#[test]
fn near_rows_without_a_baseline_have_too_few_in_front() {
    let scene = rotation_scene(16, &mut Lcg(3));
    let reason = not_posed(&scene, &RotationInitOptions::default());
    assert!(
        matches!(
            reason,
            Ok(RotationInitNotPosed::SeedTooFewInFront { in_front }) if in_front < 10
        ),
        "{reason:?}"
    );
}

#[test]
fn not_posed_reasons_have_names_and_messages() {
    let cases = [
        (
            RotationInitNotPosed::NoRotationEdge,
            "no_rotation_edge",
            "no image pair validated as a rotation edge",
        ),
        (
            RotationInitNotPosed::ComponentTooSmall {
                images: 5,
                min_images: 8,
            },
            "component_too_small",
            "the largest connected component of the rotation edges has 5 images, fewer than 8",
        ),
        (
            RotationInitNotPosed::SeedTooFewNearRows { rows: 3 },
            "seed_too_few_near_rows",
            "the seed edge has 3 near-field correspondences, fewer than 10",
        ),
        (
            RotationInitNotPosed::SeedNoDirection,
            "seed_no_direction",
            "the seed edge's near-field correspondences give no translation direction",
        ),
        (
            RotationInitNotPosed::SeedTooFewInFront { in_front: 4 },
            "seed_too_few_in_front",
            "4 of the seed edge's near-field correspondences triangulate in front of both \
             cameras, fewer than 10",
        ),
    ];
    for (reason, name, message) in cases {
        assert_eq!(reason.name(), name);
        assert_eq!(reason.to_string(), message);
    }
}

// ── Determinism ──────────────────────────────────────────────────────────────

#[test]
fn determinism_same_seed() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    let a = run(&scene, 42, 8, 14).expect("run a");
    let b = run(&scene, 42, 8, 14).expect("run b");
    assert_eq!(a.image_indexes, b.image_indexes);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (qa, qb) in a.quaternions_wxyz.iter().zip(&b.quaternions_wxyz) {
        assert_eq!(bits(qa), bits(qb));
    }
    for (ta, tb) in a.translations.iter().zip(&b.translations) {
        assert_eq!(bits(ta), bits(tb));
    }
    for (pa, pb) in a.points.iter().zip(&b.points) {
        assert_eq!(bits(pa), bits(pb));
    }
    assert_eq!(bits(&a.inlier_fractions), bits(&b.inlier_fractions));
}

// ── Refused input ────────────────────────────────────────────────────────────

fn call(
    cluster: &[u32],
    image: &[u32],
    pos: &[[f64; 2]],
    f0: f64,
    options: &RotationInitOptions,
) -> Result<RotationInitOutcome, RotationInitError> {
    rotation_init(cluster, image, pos, W, H, f0, options, &Progress::none())
}

#[test]
fn input_errors_name_the_input() {
    let ok = RotationInitOptions::default();
    let cases: Vec<(
        Result<RotationInitOutcome, RotationInitError>,
        RotationInitError,
        &str,
    )> = vec![
        (
            call(&[], &[], &[], F0, &ok),
            RotationInitError::NoObservations,
            "cluster_indexes is empty: there are no observations",
        ),
        (
            call(&[0, 0], &[0], &[[0.0; 2]; 2], F0, &ok),
            RotationInitError::Length {
                array: "image_indexes",
                len: 1,
                expected: 2,
            },
            "image_indexes has 1 entries but cluster_indexes has 2",
        ),
        (
            call(&[0, 0], &[0, 1], &[[0.0; 2]; 3], F0, &ok),
            RotationInitError::Length {
                array: "positions_xy",
                len: 3,
                expected: 2,
            },
            "positions_xy has 3 entries but cluster_indexes has 2",
        ),
        (
            call(&[0, 0], &[0, 1], &[[0.0; 2]; 2], 0.0, &ok),
            RotationInitError::Focal { value: 0.0 },
            "f0 is 0, and must be finite and positive",
        ),
        (
            call(&[0, 0], &[0, 1], &[[0.0; 2]; 2], -1.0, &ok),
            RotationInitError::Focal { value: -1.0 },
            "f0 is -1, and must be finite and positive",
        ),
        (
            call(&[0, 0], &[0, 1], &[[0.0; 2]; 2], f64::INFINITY, &ok),
            RotationInitError::Focal {
                value: f64::INFINITY,
            },
            "f0 is inf, and must be finite and positive",
        ),
        (
            call(&[0, 0], &[0, 1], &[[0.0; 2]; 2], F0, &options(0, 8, 1)),
            RotationInitError::MaxImages { value: 1 },
            "max_images is 1, and must be at least 2",
        ),
        (
            call(
                &[0, 0],
                &[0, 1],
                &[[0.0; 2]; 2],
                F0,
                &RotationInitOptions {
                    schedule: Some(Vec::new()),
                    ..Default::default()
                },
            ),
            RotationInitError::Schedule("the schedule has no rounds to run".to_string()),
            "the schedule has no rounds to run",
        ),
        (
            call(
                &[0, 0],
                &[0, 1],
                &[[0.0; 2]; 2],
                F0,
                &RotationInitOptions {
                    passes: AdjustmentPassesOptions {
                        max_passes: 0,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            ),
            RotationInitError::Passes(AdjustmentPassesError::Setting {
                setting: "max_passes",
                value: 0.0,
                requirement: "at least 1",
            }),
            "the passes' settings: max_passes is 0; it must be at least 1",
        ),
        (
            call(&[0, 1 << 27], &[0, 1], &[[0.0; 2]; 2], F0, &ok),
            RotationInitError::ClusterIndexTooLarge { cluster: 1 << 27 },
            "cluster index 134217728 is too large: at most 134217728 clusters are supported",
        ),
        (
            call(&[0, 2, 1], &[0, 1, 2], &[[0.0; 2]; 3], F0, &ok),
            RotationInitError::Observations(RotationOnlyError::ClusterIndexesDecrease { index: 2 }),
            "cluster_indexes must be nondecreasing, and cluster_indexes[2] is less than the \
             entry before it",
        ),
        (
            call(&[0, 0], &[0, 1], &[[0.0, 0.0], [f64::NAN, 0.0]], F0, &ok),
            RotationInitError::Observations(RotationOnlyError::NonFinitePosition { index: 1 }),
            "positions_xy[1] is not finite",
        ),
        (
            call(&[0, 0], &[0, 1 << 27], &[[0.0; 2]; 2], F0, &ok),
            RotationInitError::Observations(RotationOnlyError::ImageIndexTooLarge {
                image: 1 << 27,
            }),
            "image index 134217728 is too large: at most 134217728 images are supported",
        ),
    ];
    for (got, error, message) in cases {
        assert_eq!(got.as_ref().err(), Some(&error));
        assert_eq!(error.to_string(), message);
    }
    // The NaN focal compares unequal to itself, so it is matched by shape.
    assert!(matches!(
        call(&[0, 0], &[0, 1], &[[0.0; 2]; 2], f64::NAN, &ok),
        Err(RotationInitError::Focal { value }) if value.is_nan()
    ));
}

/// The largest cluster index below the cap is accepted: the call refuses
/// nothing, and two observations give no rotation edge before any table is
/// sized by the index.
#[test]
fn cluster_index_below_the_cap_is_accepted() {
    let last = (MAX_ROTATION_ONLY_CLUSTERS - 1) as u32;
    let out = call(
        &[0, last],
        &[0, 1],
        &[[0.0; 2]; 2],
        F0,
        &RotationInitOptions::default(),
    );
    assert!(
        matches!(
            out,
            Ok(RotationInitOutcome::NotPosed(
                RotationInitNotPosed::NoRotationEdge
            ))
        ),
        "{out:?}"
    );
}

// ── Progress and cancellation ────────────────────────────────────────────────

/// The five stages are phases at the top depth, in order; the pairs, the
/// sweeps and the posed images are counted, and growth stops at
/// `max_images`, where the posed count ends.
#[test]
fn reports_its_stages_and_stops_growth_at_max_images() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    let phases = Mutex::new(Vec::new());
    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, depth: 0 } => phases.lock().unwrap().push(phase.to_string()),
        Event::Count { done, total, unit } => {
            counts.lock().unwrap().push((unit.to_string(), done, total))
        }
        _ => {}
    };
    let out = outcome(&scene, &options(0, 6, 7), &Progress::to(&sink))
        .unwrap()
        .posed()
        .expect("the far-field scene poses a core");
    assert_eq!(
        phases.into_inner().unwrap(),
        [
            "Rotation edges",
            "Rotation averaging",
            "Seed baseline",
            "Translation growth",
            "Finishing adjustment"
        ]
    );
    let counts = counts.into_inner().unwrap();
    let last = |unit: &str| {
        counts
            .iter()
            .rev()
            .find(|(u, _, _)| u == unit)
            .map(|&(_, done, total)| (done, total))
    };
    let (pairs, pair_total) = last("pair").unwrap();
    assert_eq!(Some(pairs), pair_total);
    assert!(last("sweep").unwrap().0 >= 1);
    let images: Vec<(u64, Option<u64>)> = counts
        .iter()
        .filter(|(u, _, _)| u == "image")
        .map(|&(_, done, total)| (done, total))
        .collect();
    assert_eq!(images.first(), Some(&(2, Some(7))));
    assert_eq!(images.last(), Some(&(7, Some(7))));
    assert_eq!(out.image_indexes.len(), 7);
}

#[test]
fn a_cancelled_progress_stops_the_call() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    let flag = AtomicBool::new(true);
    assert!(matches!(
        outcome(
            &scene,
            &RotationInitOptions::default(),
            &Progress::none().cancelled_by(&flag)
        ),
        Err(RotationInitError::Cancelled)
    ));
}

/// A cancel that arrives as a stage starts stops the call with
/// `Cancelled`, rather than handing back what the stage reached: the growth
/// before its first resection, so the adjustment never starts, and the
/// finishing adjustment inside its first round.
#[test]
fn a_cancel_during_a_stage_stops_the_call() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    for stage in ["Translation growth", "Finishing adjustment"] {
        let flag = AtomicBool::new(false);
        let entered = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Enter { phase, depth } = event {
                entered.lock().unwrap().push((phase.to_string(), depth));
                if depth == 0 && phase == stage {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        };
        let out = outcome(
            &scene,
            &RotationInitOptions::default(),
            &Progress::to(&sink).cancelled_by(&flag),
        );
        assert!(matches!(out, Err(RotationInitError::Cancelled)), "{stage}");
        let entered = entered.into_inner().unwrap();
        let stage_at = entered
            .iter()
            .position(|(phase, depth)| *depth == 0 && phase == stage)
            .unwrap();
        // After the cancel no other stage starts, and the adjustment opens
        // only its first round.
        assert!(
            entered[stage_at + 1..].iter().all(|(_, depth)| *depth > 0),
            "{stage}: {entered:?}"
        );
        assert!(entered.len() - stage_at - 1 <= 1, "{stage}: {entered:?}");
    }
}
