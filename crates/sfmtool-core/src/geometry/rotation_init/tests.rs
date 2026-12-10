// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::geometry::rotation_only::test_scenes::{
    aligned_rotation_errors, far_field_scene, rx, ry, similarity_residuals, test_cam, Lcg, Pose,
    Scene, F0, H, W,
};

fn run(scene: &Scene, seed: u64, min_images: usize, max_images: usize) -> Option<RotationInit> {
    rotation_init(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        W,
        H,
        F0,
        &RotationInitOptions {
            seed,
            min_images,
            max_images,
        },
    )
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

// ── Budgets and failure modes ────────────────────────────────────────────────

#[test]
fn growth_stops_at_max_images() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    let out = run(&scene, 0, 6, 6).expect("capped run must still initialize");
    assert_eq!(out.image_indexes.len(), 6);
}

#[test]
fn component_below_min_images_returns_none() {
    let mut rng = Lcg(11);
    let scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    // The component can never reach 20 images in a 10-image capture.
    assert!(run(&scene, 0, 20, 24).is_none());
}

#[test]
fn all_parallax_scene_returns_none() {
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
    assert!(rotation_init(
        &cluster,
        &image,
        &pos,
        W,
        H,
        F0,
        &RotationInitOptions::default()
    )
    .is_none());
}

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

#[test]
fn empty_and_invalid_inputs_return_none() {
    assert!(rotation_init(&[], &[], &[], W, H, F0, &RotationInitOptions::default()).is_none());
    // Mismatched lengths.
    assert!(rotation_init(
        &[0, 0],
        &[0],
        &[[0.0, 0.0]; 2],
        W,
        H,
        F0,
        &RotationInitOptions::default()
    )
    .is_none());
    // Non-positive focal.
    assert!(rotation_init(
        &[0, 0],
        &[0, 1],
        &[[0.0, 0.0]; 2],
        W,
        H,
        0.0,
        &RotationInitOptions::default()
    )
    .is_none());
}

/// A capture that initializes with its clusters in runs does not once one
/// run is split: the edge builder refuses decreasing cluster indexes.
#[test]
fn decreasing_cluster_indexes_return_none() {
    let mut rng = Lcg(11);
    let mut scene = far_field_scene(10, 130, 160, 0.2, &mut rng);
    assert!(run(&scene, 0, 8, 14).is_some());
    let last = scene.cluster.len() - 1;
    scene.cluster.swap(0, last);
    scene.image.swap(0, last);
    scene.pos.swap(0, last);
    assert!(run(&scene, 0, 8, 14).is_none());
}
