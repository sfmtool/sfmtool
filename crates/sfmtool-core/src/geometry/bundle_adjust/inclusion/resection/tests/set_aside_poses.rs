// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The fit of a pose to each image's set-aside observations on the scene of
//! the resection's tests: set-aside observations that fit one other pose
//! report it, scattered ones agree on none, the floor, the share of the
//! set-aside observations and the share of the included ones each decide
//! `other_pose`, the images listed, and thread counts.

use super::*;

/// Image 1's other pose: 2° about a tilted axis and 0.15 scene units off.
fn other_pose(scene: &Scene) -> (UnitQuaternion<f64>, Vector3<f64>) {
    let turn = UnitQuaternion::from_scaled_axis(
        Vector3::new(0.3, 1.0, -0.2).normalize() * 2f64.to_radians(),
    );
    (
        turn * scene.quats[1],
        scene.trans[1] + Vector3::new(0.1, -0.05, 0.1),
    )
}

/// Image 1's observations of the first `finite` finite points and the first
/// `directions` points at infinity, moved to where `pose` sees them and set
/// aside as mismatches; returns the inclusion and the rows moved.
fn set_aside_at(
    scene: &mut Scene,
    pose: (UnitQuaternion<f64>, Vector3<f64>),
    finite: usize,
    directions: usize,
) -> (Inclusion, Vec<usize>) {
    let mut inclusion = scene.inclusion(&[]);
    let mut moved = Vec::new();
    for o in scene.rows(1).collect::<Vec<_>>() {
        let p = scene.obs_pt[o] as usize;
        let pick = if p < N_FINITE {
            p < finite
        } else {
            p - N_FINITE < directions
        };
        if pick {
            let [u, v] = scene.project(1, p, &pose.0, &pose.1);
            scene.uv[o] = [u + NOISE_PX * jitter(o, 40), v + NOISE_PX * jitter(o, 41)];
            inclusion.observations[o] = ObservationInclusion::Mismatch;
            moved.push(o);
        }
    }
    (inclusion, moved)
}

fn fit(scene: &Scene, inclusion: &Inclusion) -> Vec<SetAsidePoseReport> {
    fit_set_aside_poses(
        &scene.ba_cameras(),
        &scene.quats,
        &scene.trans,
        &scene.points,
        Some(&scene.at_infinity),
        &scene.uv,
        &scene.obs_img,
        &scene.obs_pt,
        inclusion,
        SIGMA_PX,
        &ImageClassOptions::default(),
        &ResectPoseOptions::default(),
        &Progress::none(),
    )
}

#[test]
fn set_aside_observations_that_fit_another_pose_report_it() {
    let mut scene = Scene::new();
    let pose = other_pose(&scene);
    let (inclusion, _) = set_aside_at(&mut scene, pose, 60, 5);
    let report = fit(&scene, &inclusion);

    assert_eq!(report.len(), 1);
    let r = &report[0];
    assert_eq!(r.image, 1);
    // The RANSAC reads the finite points; the counts read the directions too.
    assert_eq!((r.set_aside, r.correspondences), (65, 60));
    assert_eq!(r.included, N_FINITE + N_DIRECTIONS - 65);
    assert_eq!(r.agreeing, Some(65));
    assert_eq!(r.included_agreeing, Some(0));
    assert!(r.other_pose);
    let (q, t) = r.pose.unwrap();
    let (deg, dist) = pose_error(&q, &t, &pose.0, &pose.1);
    assert!(deg < 0.05 && dist < 0.01, "{deg}° {dist}");
    let rotation = r.rotation_deg.unwrap();
    assert!((rotation - 2.0).abs() < 0.05, "{rotation}");
    // The centre's move over the median distance to the image's points.
    let centre = camera_centre(&scene.quats[1], &scene.trans[1]);
    let mut depths: Vec<f64> = (0..N_FINITE)
        .map(|p| (Vector3::from(scene.points[p]) - centre).norm())
        .collect();
    let expected = (camera_centre(&pose.0, &pose.1) - centre).norm() / median_in_place(&mut depths);
    let shift = r.centre_shift_depths.unwrap();
    assert!(
        (shift - expected).abs() < 0.01 * expected,
        "{shift} {expected}"
    );
}

#[test]
fn scattered_set_aside_observations_agree_on_no_pose() {
    let mut scene = Scene::new();
    let mut inclusion = scene.inclusion(&[]);
    for (k, o) in scene
        .rows(1)
        .take(60)
        .collect::<Vec<_>>()
        .into_iter()
        .enumerate()
    {
        scene.uv[o] = [320.0 + 300.0 * jitter(k, 50), 240.0 + 220.0 * jitter(k, 51)];
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    let report = fit(&scene, &inclusion);
    assert_eq!(report.len(), 1);
    let r = &report[0];
    assert_eq!((r.image, r.set_aside, r.correspondences), (1, 60, 60));
    // Over the floor, but no 12 of them fit one pose: the RANSAC finds none.
    assert!(!r.other_pose);
    assert_eq!(
        (r.pose, r.agreeing, r.included_agreeing),
        (None, None, None)
    );
}

#[test]
fn the_floor_and_both_shares_decide_other_pose() {
    let scene = Scene::new();
    let pose = other_pose(&scene);

    // Under the floor of 12 correspondences: no RANSAC, no pose.
    let mut under = scene.clone();
    let (inclusion, _) = set_aside_at(&mut under, pose, 11, 0);
    let r = &fit(&under, &inclusion)[0];
    assert_eq!((r.set_aside, r.correspondences), (11, 11));
    assert_eq!(
        (r.pose, r.agreeing, r.included_agreeing),
        (None, None, None)
    );
    assert_eq!((r.rotation_deg, r.centre_shift_depths), (None, None));
    assert!(!r.other_pose);
    // At the floor they agree on it.
    let mut at = scene.clone();
    let (inclusion, _) = set_aside_at(&mut at, pose, 12, 0);
    let r = &fit(&at, &inclusion)[0];
    assert_eq!(r.agreeing, Some(12));
    assert!(r.other_pose);

    // 20 that agree among 50 set aside: under half of them.
    let mut share = scene.clone();
    let (mut inclusion, _) = set_aside_at(&mut share, pose, 20, 0);
    for (k, o) in share
        .rows(1)
        .filter(|&o| (20..50).contains(&(share.obs_pt[o] as usize)))
        .collect::<Vec<_>>()
        .into_iter()
        .enumerate()
    {
        share.uv[o] = [320.0 + 300.0 * jitter(k, 52), 240.0 + 220.0 * jitter(k, 53)];
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    let r = &fit(&share, &inclusion)[0];
    assert_eq!(r.set_aside, 50);
    assert_eq!(r.agreeing, Some(20));
    assert!(!r.other_pose);

    // Set-aside observations that fit the image's own pose: the included ones
    // agree with it too, so it is no other pose.
    let mut inclusion = scene.inclusion(&[]);
    for o in scene.rows(1).take(40) {
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    let r = &fit(&scene, &inclusion)[0];
    assert_eq!(r.agreeing, Some(40));
    assert_eq!(r.included_agreeing, Some(N_FINITE + N_DIRECTIONS - 40));
    assert!(r.rotation_deg.unwrap() < 0.05);
    assert!(!r.other_pose);
}

#[test]
fn only_fitting_images_with_set_aside_observations_of_included_points_are_listed() {
    let mut scene = Scene::new();
    let pose = other_pose(&scene);
    let (mut inclusion, moved) = set_aside_at(&mut scene, pose, 60, 0);
    // Image 0 stuck and image 2 unconstrained, each with observations set
    // aside; image 3 with nothing set aside.
    for o in scene
        .rows(0)
        .take(30)
        .chain(scene.rows(2).take(30))
        .collect::<Vec<_>>()
    {
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    inclusion.images[0] = ImageClass::Stuck;
    inclusion.images[2] = ImageClass::Unconstrained;
    // Of image 1's set-aside observations, one of an inconsistent point and
    // one of an excluded point are not read.
    let p_inconsistent = scene.obs_pt[moved[0]] as usize;
    let p_excluded = scene.obs_pt[moved[1]] as usize;
    inclusion.points[p_inconsistent] = PointInclusion::Inconsistent;
    inclusion.points[p_excluded] = PointInclusion::Excluded;
    let report = fit(&scene, &inclusion);
    assert_eq!(report.len(), 1);
    let r = &report[0];
    assert_eq!((r.image, r.set_aside, r.agreeing), (1, 58, Some(58)));
    assert_eq!(r.included, N_FINITE + N_DIRECTIONS - 60);
    assert!(r.other_pose);
}

#[test]
fn the_fit_does_not_depend_on_the_thread_count() {
    let mut scene = Scene::new();
    let pose = other_pose(&scene);
    let (mut inclusion, _) = set_aside_at(&mut scene, pose, 60, 5);
    for o in scene.rows(3).take(40).collect::<Vec<_>>() {
        scene.uv[o][0] += 30.0;
        inclusion.observations[o] = ObservationInclusion::Mismatch;
    }
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fit(&scene, &inclusion))
    };
    let one = run(1);
    assert_eq!(one.iter().map(|r| r.image).collect::<Vec<_>>(), [1, 3]);
    assert_eq!(one, run(4));
}
