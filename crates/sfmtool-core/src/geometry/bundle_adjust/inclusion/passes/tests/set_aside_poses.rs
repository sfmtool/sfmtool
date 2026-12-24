// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The set-aside poses on the passes' synthetic scene: where part of an
//! image's observations fit another pose, the passes set them aside and
//! report that pose; observations moved to scattered pixels agree on none;
//! a cancel during the fit reports none; the fit counts over its own share
//! of the progress range; and the report moves nothing.

use super::*;

/// The image whose observations are split between two poses.
const SPLIT: usize = 6;

/// Image `SPLIT`'s other pose: its true one turned by 2°.
fn other_pose(s: &Scene) -> (UnitQuaternion<f64>, Vector3<f64>) {
    let turn = UnitQuaternion::from_scaled_axis(
        Vector3::new(0.2, 1.0, 0.3).normalize() * 2f64.to_radians(),
    );
    let q = turn * s.truth_quats[SPLIT];
    // The same centre, so that the turn alone moves the pixels.
    let centre = -(s.truth_quats[SPLIT].inverse() * s.truth_trans[SPLIT]);
    (q, -(q * centre))
}

/// The scene with image `SPLIT`'s observations of every other finite point
/// projected through its other pose: 2° moves them about 17 px, a hundred
/// times the noise, while the other half, with the rest of the images, hold
/// the image at its true pose.
fn split_scene() -> (Scene, Vec<usize>) {
    let mut s = Scene::new();
    s.perturb();
    let (q, t) = other_pose(&s);
    let mut moved = Vec::new();
    for o in s.rows_of_image(SPLIT) {
        let p = s.obs_pt[o] as usize;
        if p < N_FINITE && p.is_multiple_of(2) {
            let c = q * Vector3::from(s.truth_points[p]) + t;
            let (u, v) = s.cam.ray_to_pixel([c.x, c.y, c.z]).unwrap();
            s.uv[o] = [u, v];
            moved.push(o);
        }
    }
    (s, moved)
}

#[test]
fn observations_that_fit_another_pose_are_reported_with_it() {
    let (mut s, moved) = split_scene();
    let out = passes(&mut s);
    assert_eq!(out.end, PassesEnd::Settled);
    // The passes set the moved observations aside and keep the image fitting.
    assert_eq!(out.inclusion.images[SPLIT], ImageClass::Fitting);
    let set_aside: Vec<usize> = s
        .rows_of_image(SPLIT)
        .into_iter()
        .filter(|&o| out.inclusion.observations[o] == ObservationInclusion::Mismatch)
        .collect();
    assert_eq!(set_aside, moved);

    let flagged: Vec<&SetAsidePoseReport> = out
        .set_aside_poses
        .iter()
        .filter(|r| r.other_pose)
        .collect();
    assert_eq!(flagged.len(), 1, "{:?}", out.set_aside_poses);
    let r = flagged[0];
    assert_eq!(r.image, SPLIT);
    assert_eq!((r.set_aside, r.correspondences), (moved.len(), moved.len()));
    assert_eq!(r.agreeing, Some(moved.len()));
    assert_eq!(r.included_agreeing, Some(0));
    // The pose they agree on is the other pose, 2° from the image's, in the
    // frame the passes left the scene in: the image's rotation relative to
    // image 0 against the other pose's relative to image 0's true one.
    let (q, _) = r.pose.unwrap();
    let rel = q * s.quats[0].inverse();
    let truth = other_pose(&s).0 * s.truth_quats[0].inverse();
    let deg = (rel * truth.inverse()).angle().to_degrees();
    assert!(deg < 0.05, "{deg}");
    let rotation = r.rotation_deg.unwrap();
    assert!((rotation - 2.0).abs() < 0.05, "{rotation}");
}

#[test]
fn scattered_mismatches_agree_on_no_pose() {
    let mut s = Scene::new();
    s.perturb();
    // Half of image 4's observations of finite points moved to pixels
    // scattered over the frame.
    let mut moved = 0;
    for (k, o) in s.rows_of_image(4).into_iter().enumerate() {
        if (s.obs_pt[o] as usize) < N_FINITE && k.is_multiple_of(2) {
            s.uv[o] = [320.0 + 300.0 * jitter(k, 60), 240.0 + 220.0 * jitter(k, 61)];
            moved += 1;
        }
    }
    let out = passes(&mut s);
    let r = out.set_aside_poses.iter().find(|r| r.image == 4).unwrap();
    assert!(r.set_aside >= moved - 2, "{} of {moved}", r.set_aside);
    assert!(r.correspondences >= 12);
    assert_eq!((r.pose, r.agreeing), (None, None));
    assert!(out.set_aside_poses.iter().all(|r| !r.other_pose));
}

#[test]
fn the_report_moves_nothing_and_can_be_turned_off() {
    let (start, _) = split_scene();
    let mut on = start.clone();
    let reported = passes(&mut on);
    let mut off = start.clone();
    let quiet = passes_with(
        &mut off,
        start.everything(),
        None,
        &AdjustmentPassesOptions {
            set_aside_poses: false,
            ..AdjustmentPassesOptions::default()
        },
        &Progress::none(),
    )
    .unwrap();
    assert!(!reported.set_aside_poses.is_empty());
    assert!(quiet.set_aside_poses.is_empty());
    assert_eq!(bits(&on), bits(&off));
    assert_eq!(reported.inclusion, quiet.inclusion);
    assert_eq!(reported.passes, quiet.passes);
}

/// A cancel as the fit begins ends the call stopped with nothing reported and
/// the state the passes settled at, the state of a call with the fit off.
#[test]
fn a_cancel_during_the_fit_reports_none() {
    let (start, _) = split_scene();
    let flag = AtomicBool::new(false);
    let sink = |e: Event<'_>| {
        if let Event::Enter {
            phase: "set-aside poses",
            ..
        } = e
        {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let mut cancelled = start.clone();
    let out = passes_with(
        &mut cancelled,
        start.everything(),
        None,
        &AdjustmentPassesOptions::default(),
        &Progress::to(&sink).cancelled_by(&flag),
    )
    .unwrap();
    assert!(flag.load(Ordering::Relaxed));
    assert_eq!(out.end, PassesEnd::Stopped);
    assert!(out.set_aside_poses.is_empty());

    let mut off = start.clone();
    let quiet = passes_with(
        &mut off,
        start.everything(),
        None,
        &AdjustmentPassesOptions {
            set_aside_poses: false,
            ..AdjustmentPassesOptions::default()
        },
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(bits(&cancelled), bits(&off));
    assert_eq!(out.inclusion, quiet.inclusion);
}

/// The fit reports its count over the last 2% of the passes' range, its own:
/// the bar does not move back when it starts, and it reaches the whole. With
/// two or more images listed, a count over the whole range would put the
/// first image at half the bar or less.
#[test]
fn the_fit_moves_the_bar_forward() {
    use std::sync::Mutex;

    // A second image listed: half of image 4's observations of finite points
    // moved to scattered pixels, as in the test above.
    let (mut s, _) = split_scene();
    for (k, o) in s.rows_of_image(4).into_iter().enumerate() {
        if (s.obs_pt[o] as usize) < N_FINITE && k.is_multiple_of(2) {
            s.uv[o] = [320.0 + 300.0 * jitter(k, 60), 240.0 + 220.0 * jitter(k, 61)];
        }
    }
    let seen = Mutex::new((false, 0.0f32, Vec::new()));
    let sink = |e: Event<'_>| {
        let mut seen = seen.lock().unwrap();
        match e {
            Event::Enter {
                phase: "set-aside poses",
                ..
            } => seen.0 = true,
            Event::Fraction { of_whole } if seen.0 => seen.2.push(of_whole),
            Event::Fraction { of_whole } => seen.1 = seen.1.max(of_whole),
            _ => {}
        }
    };
    let out = passes_with(
        &mut s.clone(),
        s.everything(),
        None,
        &AdjustmentPassesOptions::default(),
        &Progress::to(&sink),
    )
    .unwrap();
    assert!(out.set_aside_poses.len() >= 2, "{:?}", out.set_aside_poses);
    let (entered, before, during) = seen.into_inner().unwrap();
    assert!(entered);
    assert!(!during.is_empty());
    assert!(before < 0.98, "{before}");
    assert!(
        during.iter().all(|&f| f >= 0.98 - 1e-6),
        "{before} then {during:?}"
    );
    let last = during.iter().copied().fold(0.0, f32::max);
    assert!(last > 0.999, "{last}");
}
