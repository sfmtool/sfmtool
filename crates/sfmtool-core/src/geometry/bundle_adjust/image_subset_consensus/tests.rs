// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The consensus of several image subset adjustments on the four test-data
//! ground truths: perturbed poses come back and the images the runs disagree
//! on are flagged, a rig's runs agree, the result does not depend on the
//! order of the seeds or the thread count, an image's consensus pose does not
//! depend on the signs or the order of its quaternions, a run in a frame of
//! another scale is brought into the reference's by its cameras' orientations,
//! points come only from images a majority placed, an image no run placed keeps
//! its pose, subsets that cannot be adjusted end with nothing written, points at
//! infinity stay directions, cancellation and the phases, and refusals.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::*;
use crate::geometry::bundle_adjust::image_subset::tests::{
    retain_by, scene, summary, with_directions, Scene, State, DINO, KERRY, SEATTLE, SEOUL_BULL,
};
use crate::geometry::rotation::rotation_angle;
use crate::progress::Event;

/// One consensus from `state`, written in place.
fn run(
    s: &Scene,
    state: &mut State,
    size: usize,
    options: &ImageSubsetConsensusOptions,
    progress: &Progress<'_>,
) -> Result<ImageSubsetConsensus, ImageSubsetConsensusError> {
    bundle_adjust_image_subset_consensus(
        &s.cameras(),
        &mut state.quats,
        &mut state.trans,
        &mut state.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(&s.at_infinity),
        s.frames.as_deref(),
        size,
        options,
        progress,
    )
}

/// The images the runs agree on.
fn agreed(out: &ImageSubsetConsensus) -> Vec<usize> {
    (0..out.images.len())
        .filter(|&i| out.images[i].agreed())
        .collect()
}

/// The worst rotation error, in degrees, of any image of each run, in the
/// frame of the images that run placed: what one run alone gives.
fn worst_single_run(s: &Scene, out: &ImageSubsetConsensus) -> f64 {
    out.runs
        .iter()
        .map(|r| {
            let state = State {
                quats: r.quats.clone(),
                trans: r.trans.clone(),
                points: s.points.clone(),
            };
            let placed: Vec<usize> = (0..s.n_img())
                .filter(|&i| {
                    let a = &r.adjustment;
                    match a.subset.iter().position(|&j| j == i) {
                        Some(k) => a.subset_classes[k] == ImageClass::Fitting,
                        None => a.refined.iter().any(|x| x.image == i && x.fits()),
                    }
                })
                .collect();
            let errors = s.errors(&state, &placed);
            errors.iter().map(|e| e.0).fold(0.0, f64::max)
        })
        .fold(0.0, f64::max)
}

#[test]
fn the_consensus_brings_perturbed_poses_back_and_flags_what_the_runs_dispute() {
    // Every pose turned by 0.2° and moved by 0.5% of the extent; three seeds
    // at the size where one run works and below it. (path, start seed, size,
    // fewest images agreed, median and worst rotation of every placed image,
    // worst of the agreed, in degrees.)
    let cases = [
        // Measured: 79 agreed, 0.011°, 0.067°, 0.051°, the worst single run
        // 0.75°.
        (DINO, 12, 10, 75, 0.02, 0.12, 0.1),
        // Measured: 24 agreed, 0.023°, 0.056°, 0.041°, the worst single run
        // 0.48°.
        (SEATTLE, 11, 10, 18, 0.04, 0.12, 0.08),
        // Measured: 17 agreed, 0.035°, 0.057°, 0.057°, the worst single run
        // 0.086°.
        (SEOUL_BULL, 10, 16, 15, 0.07, 0.12, 0.12),
    ];
    for (path, start_seed, size, min_agreed, rot_med, rot_max, agreed_max) in cases {
        let s = scene(path);
        let mut state = s.perturbed(start_seed, 0.2, 0.005);
        let out = run(s, &mut state, size, &Default::default(), &Progress::none()).unwrap();
        assert_eq!(out.end, ImageSubsetConsensusEnd::Placed, "{path}");
        assert_eq!(out.runs.len(), 3);
        assert_eq!(out.aligned_runs(), 3, "{path}");
        let reference = out.reference_run.unwrap();
        assert!(out.runs[reference].to_consensus.is_some());
        let placed: Vec<usize> = (0..s.n_img()).filter(|&i| out.images[i].placed()).collect();
        assert_eq!(placed.len(), s.n_img(), "{path}: every image placed");
        let ok = agreed(&out);
        assert!(ok.len() >= min_agreed, "{path}: {} agreed", ok.len());
        let errors = s.errors(&state, &placed);
        let [med, worst, _, _] = summary(&errors);
        let worst_agreed = ok.iter().map(|&i| errors[i].0).fold(0.0, f64::max);
        assert!(
            med < rot_med && worst < rot_max && worst_agreed < agreed_max,
            "{path}: {med}°, worst {worst}°, worst agreed {worst_agreed}°"
        );
        assert!(out.points.contains(&ImageSubsetPoint::Triangulated));
        assert!(
            out.inliers as f64 > 0.7 * s.uv.len() as f64,
            "{path}: {} of {} inliers",
            out.inliers,
            s.uv.len()
        );
        // Each run's own report is kept.
        for (r, &seed) in out.runs.iter().zip(&[0u64, 1, 2]) {
            assert_eq!(r.seed, seed);
            assert_eq!(r.adjustment.end, ImageSubsetAdjustmentEnd::Placed);
            assert_eq!(r.quats.len(), s.n_img());
        }
    }

    // Below the size where one run works, the seoul bull's runs at 6 images
    // place images degrees off: the consensus flags each image over 1° off,
    // and agrees only on images within 0.2°.
    // Measured: 3 images 1.05° to 3.2° off, all flagged; the 4 agreed within
    // 0.11°; the worst single run 2.1° off.
    let s = scene(SEOUL_BULL);
    let mut state = s.perturbed(10, 0.2, 0.005);
    let out = run(s, &mut state, 6, &Default::default(), &Progress::none()).unwrap();
    assert_eq!(out.end, ImageSubsetConsensusEnd::Placed);
    let placed: Vec<usize> = (0..s.n_img()).filter(|&i| out.images[i].placed()).collect();
    // In the frame of the images the runs agree on, which one run alone
    // placing an image cannot pull.
    let errors = s.errors(&state, &agreed(&out));
    let far: Vec<usize> = placed
        .iter()
        .copied()
        .filter(|&i| errors[i].0 > 1.0)
        .collect();
    assert!(!far.is_empty(), "no image over 1° off");
    for &i in &far {
        assert!(
            out.images[i].flag.is_some(),
            "image {i}, {}° off",
            errors[i].0
        );
    }
    for i in agreed(&out) {
        assert!(
            errors[i].0 < 0.2,
            "agreed image {i} is {}° off",
            errors[i].0
        );
    }
    assert!(worst_single_run(s, &out) > 1.0);
    // A flag of the spread reads the spread over the bound.
    let sigma = out.sigma_px.unwrap();
    for image in &out.images {
        if image.flag == Some(ConsensusFlag::Spread) {
            assert!(image.spread_px.unwrap() > DEFAULT_FLAG_SPREAD_SIGMAS * sigma);
        }
        if image.flag.is_none() {
            assert!(image.spread_px.unwrap() <= DEFAULT_FLAG_SPREAD_SIGMAS * sigma);
            assert!(image.runs >= 2);
        }
    }
}

#[test]
fn a_rigs_runs_agree_on_every_image() {
    // Kerry Park's 24 frames of two fisheyes, three runs of 6 frames.
    // Measured: all 48 agreed, the median 0.045° and the worst 0.37° off.
    let s = scene(KERRY);
    let mut state = s.perturbed(12, 0.2, 0.005);
    let out = run(s, &mut state, 6, &Default::default(), &Progress::none()).unwrap();
    assert_eq!(out.end, ImageSubsetConsensusEnd::Placed);
    // Each run's subset is six whole frames, both images of each.
    let frames = s.frames.as_ref().unwrap();
    for r in &out.runs {
        let subset = &r.adjustment.subset;
        assert_eq!(subset.len(), 12);
        for i in 0..s.n_img() {
            let mate = subset.iter().any(|&j| frames[j] == frames[i]);
            assert_eq!(subset.contains(&i), mate, "image {i}");
        }
    }
    let ok = agreed(&out);
    assert!(ok.len() >= 45, "{} agreed", ok.len());
    let errors = s.errors(&state, &ok);
    let worst = ok.iter().map(|&i| errors[i].0).fold(0.0, f64::max);
    let [med, _, _, _] = summary(&ok.iter().map(|&i| errors[i]).collect::<Vec<_>>());
    assert!(med < 0.08 && worst < 0.6, "{med}°, worst {worst}°");
}

#[test]
fn the_result_does_not_depend_on_the_order_of_the_seeds_or_the_thread_count() {
    let s = scene(SEATTLE);
    let start = s.perturbed(11, 0.2, 0.005);
    let on = |threads: usize, seeds: Vec<u64>| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut state = start.clone();
        let options = ImageSubsetConsensusOptions {
            seeds,
            ..Default::default()
        };
        let out = pool.install(|| run(s, &mut state, 6, &options, &Progress::none()).unwrap());
        (state, out)
    };
    let (a_state, a) = on(1, vec![0, 1, 2]);
    let (b_state, b) = on(4, vec![2, 0, 1]);
    assert_eq!(a_state, b_state);
    // Unit quaternions compare equal to their negatives; the components do
    // not.
    let components =
        |s: &State| -> Vec<_> { s.quats.iter().map(|q| q.quaternion().coords).collect() };
    assert_eq!(components(&a_state), components(&b_state));
    assert_eq!(a.images, b.images);
    assert_eq!(a.points, b.points);
    assert_eq!(a.residual_norms, b.residual_norms);
    assert_eq!(a.sigma_px, b.sigma_px);
    let seed_of = |o: &ImageSubsetConsensus| o.runs[o.reference_run.unwrap()].seed;
    assert_eq!(seed_of(&a), seed_of(&b));
    // Another set of seeds is another consensus.
    let (c_state, _) = on(4, vec![3, 4, 5]);
    assert_ne!(a_state, c_state);
}

/// `q` as `-q`: the same rotation, every component negated.
fn negated(q: UnitQuaternion<f64>) -> UnitQuaternion<f64> {
    UnitQuaternion::new_unchecked(-q.into_inner())
}

#[test]
fn a_consensus_pose_does_not_depend_on_the_quaternions_signs_or_order() {
    // Three poses turned about one axis, whose per-component median rotation
    // is the one of the middle angle, and whose centres' per-axis median is
    // none of them.
    let base = UnitQuaternion::from_euler_angles(0.3, -0.5, 0.8);
    let turned = |angle: f64| base * UnitQuaternion::from_scaled_axis(Vector3::z() * angle);
    let poses = [
        (7, turned(0.01), Vector3::new(0.0, 0.3, 0.0), 2.0),
        (2, turned(0.02), Vector3::new(0.1, 0.0, 0.0), 4.0),
        (5, turned(0.05), Vector3::new(0.3, 0.1, 0.0), 9.0),
    ];
    let centre = Vector3::new(0.1, 0.1, 0.0);
    // The displacements are 0.01 + √0.05/4, 0.1/4 and 0.03 + 0.2/4.
    let spread = 0.01 + 0.05f64.sqrt() / 4.0;
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for signs in 0..8 {
            let flipped = |k: usize| signs >> k & 1 == 1;
            let by: Vec<PlacedPose> = order
                .iter()
                .map(|&k| {
                    let (seed, q, centre, distance) = poses[k];
                    PlacedPose {
                        seed,
                        rotation: if flipped(k) { negated(q) } else { q },
                        centre,
                        distance,
                    }
                })
                .collect();
            let case = format!("order {order:?}, signs {signs:03b}");
            let pose = consensus_pose(&by).unwrap();
            // The sign is the smallest seed's, pose 1's, wherever it comes.
            let expected = if flipped(1) {
                -poses[1].1.coords
            } else {
                poses[1].1.coords
            };
            let off = (pose.rotation.coords - expected).norm();
            assert!(off < 1e-12, "{case}: {off} from the middle rotation");
            assert!((pose.centre - centre).norm() < 1e-12, "{case}");
            assert!((pose.spread.unwrap() - spread).abs() < 1e-9, "{case}");
        }
    }

    // One pose is its own consensus, with nothing to spread from; no pose has
    // none.
    let one = [PlacedPose {
        seed: 0,
        rotation: turned(0.05),
        centre,
        distance: 3.0,
    }];
    let pose = consensus_pose(&one).unwrap();
    assert!(pose.rotation.angle_to(&turned(0.05)) < 1e-9 && pose.spread.is_none());
    assert!(consensus_pose(&[]).is_none());
}

/// A run that placed every image and point of `s` at the poses and points
/// given.
fn whole_run(
    s: &Scene,
    quats: Vec<UnitQuaternion<f64>>,
    centres: &[Vector3<f64>],
    points: Vec<[f64; 3]>,
) -> RunState {
    let trans = quats.iter().zip(centres).map(|(q, c)| -(q * c)).collect();
    RunState {
        seed: 0,
        adjustment: ImageSubsetAdjustment {
            subset: (0..s.n_img()).collect(),
            weakly_linked: None,
            subset_classes: vec![ImageClass::Fitting; s.n_img()],
            subset_observations: Vec::new(),
            passes: None,
            sigma_px: Some(1.0),
            placement_sigma_px: Some(1.0),
            refined: Vec::new(),
            carried: Vec::new(),
            refined_from_carried: Vec::new(),
            points: vec![ImageSubsetPoint::Adjusted; points.len()],
            point_at_infinity: s.at_infinity.clone(),
            residual_norms: Vec::new(),
            inliers: 0,
            end: ImageSubsetAdjustmentEnd::Placed,
        },
        quats,
        trans,
        points,
    }
}

#[test]
fn a_run_in_a_frame_seven_times_the_size_is_aligned_by_its_orientations() {
    // The reference is Seattle's ground truth; the run is the same state in a
    // frame turned, moved and seven times the size.
    let s = scene(SEATTLE);
    let n = s.n_img();
    let centres: Vec<Vector3<f64>> = (0..n).map(|i| s.centre(i)).collect();
    let reference = whole_run(s, s.quats.clone(), &centres, s.points.clone());
    let turn = UnitQuaternion::from_euler_angles(0.4, 1.1, -0.7);
    let shift = Vector3::new(3.0, -20.0, 11.0);
    let moved = |x: &Vector3<f64>| 7.0 * (turn * x) + shift;
    let quats: Vec<_> = s.quats.iter().map(|q| q * turn.inverse()).collect();
    let run_centres: Vec<_> = centres.iter().map(moved).collect();
    let points: Vec<[f64; 3]> = s
        .points
        .iter()
        .map(|&x| moved(&Vector3::from(x)).into())
        .collect();
    let all = vec![true; n];
    let turned_off = |fit: &Se3Transform| {
        rotation_angle(&(turn.to_rotation_matrix().matrix() * fit.rotation.to_rotation_matrix()))
    };

    let run = whole_run(s, quats.clone(), &run_centres, points.clone());
    let fit = align_runs(&run, &reference, &all, &all).unwrap();
    assert!((7.0 * fit.scale - 1.0).abs() < 1e-9, "scale {}", fit.scale);
    assert!(turned_off(&fit) < 1e-7);
    // In the reference's frame the run's poses, and its distances from each
    // image to what it observes, are the reference's.
    let there = Member::new(0, &run, &fit, &all, &s.obs_img, &s.obs_pt);
    let here = Member::new(
        1,
        &reference,
        &Se3Transform::identity(),
        &all,
        &s.obs_img,
        &s.obs_pt,
    );
    for i in 0..n {
        assert!(there.rotation[i].angle_to(&here.rotation[i]) < 1e-7);
        assert!((there.centre[i] - here.centre[i]).norm() < 1e-8 * s.extent);
        let ratio = there.distance[i] / here.distance[i];
        assert!((ratio - 1.0).abs() < 1e-8, "image {i}: {ratio}");
    }

    // Centres off by a tenth of the extent do not turn the run, and four
    // images turned by 20° are trimmed from its rotation.
    let noisy = s.perturbed(3, 0.0, 0.1);
    let noisy_centres: Vec<_> = (0..n)
        .map(|i| moved(&-(noisy.quats[i].inverse() * noisy.trans[i])))
        .collect();
    let mut some_turned = quats;
    for q in &mut some_turned[..4] {
        *q = UnitQuaternion::from_scaled_axis(Vector3::x() * 20f64.to_radians()) * *q;
    }
    let run = whole_run(s, some_turned, &noisy_centres, points);
    let fit = align_runs(&run, &reference, &all, &all).unwrap();
    assert!(turned_off(&fit) < 1e-7, "{} rad", turned_off(&fit));

    // Two common images are too few, and centres mirrored through a point
    // have no positive scale.
    let mut two = vec![false; n];
    two[..2].fill(true);
    assert!(align_runs(&run, &reference, &two, &all).is_none());
    let mirrored: Vec<_> = centres.iter().map(|c| -c).collect();
    let run = whole_run(s, s.quats.clone(), &mirrored, s.points.clone());
    assert!(align_runs(&run, &reference, &all, &all).is_none());
}

#[test]
fn points_are_triangulated_only_from_images_a_majority_placed() {
    // The seoul bull at 5 images, where one run alone places some images and a
    // majority of the runs others.
    let s = scene(SEOUL_BULL);
    let start = s.perturbed(14, 0.2, 0.005);
    let mut state = start.clone();
    let out = run(s, &mut state, 5, &Default::default(), &Progress::none()).unwrap();
    let mut by_majority = vec![0; s.points.len()];
    let mut by_any = vec![0; s.points.len()];
    for (&i, &p) in s.obs_img.iter().zip(&s.obs_pt) {
        let image = &out.images[i as usize];
        by_majority[p as usize] += usize::from(image.by_majority());
        by_any[p as usize] += usize::from(image.placed());
    }
    let (mut only_with_too_few, mut with_one_majority) = (0, 0);
    for p in 0..s.points.len() {
        if by_majority[p] < 2 {
            assert_eq!(out.points[p], ImageSubsetPoint::Kept, "point {p}");
            assert_eq!(state.points[p], start.points[p], "point {p}");
            only_with_too_few += usize::from(by_any[p] >= 2);
            with_one_majority += usize::from(by_majority[p] == 1 && by_any[p] >= 2);
        }
    }
    // Measured: 159 of the 275 points, which the images one run placed would
    // give two observations.
    assert!(only_with_too_few > 80, "{only_with_too_few} points");
    // Measured: 119 of them have one observation in an image a majority placed,
    // so using the other images' observations with it would triangulate them.
    assert!(with_one_majority > 60, "{with_one_majority} points");
    // Measured: 101 points are triangulated.
    let triangulated = out
        .points
        .iter()
        .filter(|&&p| p == ImageSubsetPoint::Triangulated)
        .count();
    assert!(triangulated > 50, "{triangulated} points");
}

#[test]
fn an_image_no_run_placed_keeps_its_pose_and_one_run_is_too_few() {
    // Seattle with image 2 left no observation: no run places it.
    let mut s = scene(SEATTLE).clone();
    let keep: Vec<bool> = s.obs_img.iter().map(|&i| i != 2).collect();
    retain_by(&mut s.obs_img, &keep);
    retain_by(&mut s.obs_pt, &keep);
    retain_by(&mut s.uv, &keep);
    let start = s.perturbed(11, 0.2, 0.005);
    let mut state = start.clone();
    let out = run(&s, &mut state, 10, &Default::default(), &Progress::none()).unwrap();
    assert_eq!(out.end, ImageSubsetConsensusEnd::Placed);
    assert_eq!(out.images[2].flag, Some(ConsensusFlag::Unplaced));
    assert_eq!(out.images[2].runs, 0);
    assert_eq!(
        (state.quats[2], state.trans[2]),
        (start.quats[2], start.trans[2])
    );
    assert!(out.agreed() >= 18, "{} agreed", out.agreed());

    // With a bound no spread reaches, an image is flagged only for its runs:
    // one placed by a single run of the three is too few.
    let options = ImageSubsetConsensusOptions {
        flag_spread_sigmas: f64::INFINITY,
        ..Default::default()
    };
    let mut state = start.clone();
    let out = run(&s, &mut state, 6, &options, &Progress::none()).unwrap();
    assert_eq!(out.flagged(ConsensusFlag::Spread), 0);
    for image in &out.images {
        let few = image.runs == 1 || (image.runs > 0 && 2 * image.runs <= out.aligned_runs());
        assert_eq!(image.flag == Some(ConsensusFlag::TooFewRuns), few);
    }
}

#[test]
fn subsets_that_cannot_be_adjusted_end_with_nothing_written() {
    // Every observation of its own point: no subset shares a point, so every
    // run is degenerate.
    let mut s = scene(SEATTLE).clone();
    s.points = s.obs_pt.iter().map(|&p| s.points[p as usize]).collect();
    s.at_infinity = s
        .obs_pt
        .iter()
        .map(|&p| s.at_infinity[p as usize])
        .collect();
    s.obs_pt = (0..s.uv.len() as u32).collect();
    let start = s.perturbed(11, 0.2, 0.005);
    let mut state = start.clone();
    let out = run(&s, &mut state, 6, &Default::default(), &Progress::none()).unwrap();
    assert_eq!(out.end, ImageSubsetConsensusEnd::NoRun);
    assert!(out.reference_run.is_none() && out.sigma_px.is_none());
    assert!(out
        .runs
        .iter()
        .all(|r| r.adjustment.end == ImageSubsetAdjustmentEnd::Degenerate));
    assert_eq!(out.flagged(ConsensusFlag::Unplaced), s.n_img());
    assert_eq!(state, start);
}

#[test]
fn points_at_infinity_stay_directions() {
    let (s, first_dir) = with_directions(scene(SEATTLE));
    let mut options = ImageSubsetConsensusOptions::default();
    options.run.free_points.cross = false;
    let mut state = s.perturbed(11, 0.2, 0.005);
    let out = run(&s, &mut state, 10, &options, &Progress::none()).unwrap();
    assert_eq!(out.end, ImageSubsetConsensusEnd::Placed);
    let sigma = out.sigma_px.unwrap();
    let mut norms = Vec::new();
    for p in first_dir..s.points.len() {
        assert!(out.point_at_infinity[p], "direction {p} became a position");
        if out.points[p] != ImageSubsetPoint::Triangulated {
            continue;
        }
        let n = Vector3::from(state.points[p]).norm();
        assert!((n - 1.0).abs() < 1e-9, "direction {p} has norm {n}");
    }
    for o in 0..s.uv.len() {
        let p = s.obs_pt[o] as usize;
        if p >= first_dir && out.points[p] == ImageSubsetPoint::Triangulated {
            norms.push(out.residual_norms[o]);
        }
    }
    assert!(norms.len() > s.n_img() * 20, "{} observations", norms.len());
    // Measured: 0.84 σ.
    let median = median_in_place(&mut norms);
    assert!(median < 1.7 * sigma, "{median} px at σ {sigma}");
}

#[test]
fn a_cancel_writes_nothing_and_each_run_is_a_phase() {
    let s = scene(SEATTLE);
    let start = s.perturbed(11, 0.2, 0.005);

    // Cancelled before the call: no run runs.
    let flag = AtomicBool::new(true);
    let mut state = start.clone();
    let out = run(
        s,
        &mut state,
        6,
        &Default::default(),
        &Progress::none().cancelled_by(&flag),
    )
    .unwrap();
    assert_eq!(out.end, ImageSubsetConsensusEnd::Cancelled);
    assert!(out.runs.is_empty());
    assert_eq!(state, start);

    // Cancelled as the triangulation would open: every run ran, nothing is
    // written.
    let flag = AtomicBool::new(false);
    let phases = Mutex::new(Vec::new());
    let runs_done = Mutex::new(0usize);
    let sink = |e: Event<'_>| match e {
        Event::Enter { phase, depth: 0 } => phases.lock().unwrap().push(phase.to_string()),
        Event::Leave { depth: 0, .. } => {
            let mut done = runs_done.lock().unwrap();
            *done += 1;
            if *done == 3 {
                flag.store(true, Ordering::Relaxed);
            }
        }
        _ => {}
    };
    let mut state = start.clone();
    let out = run(
        s,
        &mut state,
        6,
        &Default::default(),
        &Progress::to(&sink).cancelled_by(&flag),
    )
    .unwrap();
    assert_eq!(out.end, ImageSubsetConsensusEnd::Cancelled);
    assert_eq!(out.runs.len(), 3);
    assert_eq!(state, start);
    let run_phase = "run one seed's image subset adjustment";
    assert_eq!(*phases.lock().unwrap(), [run_phase, run_phase, run_phase]);

    // Uncancelled, a phase per run and one for the points.
    phases.lock().unwrap().clear();
    let sink = |e: Event<'_>| {
        if let Event::Enter { phase, depth: 0 } = e {
            phases.lock().unwrap().push(phase.to_string());
        }
    };
    let mut state = start.clone();
    run(s, &mut state, 6, &Default::default(), &Progress::to(&sink)).unwrap();
    assert_eq!(
        *phases.lock().unwrap(),
        [
            run_phase,
            run_phase,
            run_phase,
            "triangulate from the consensus poses"
        ]
    );
}

#[test]
fn bad_input_is_refused_and_nothing_is_written() {
    let s = scene(SEATTLE);
    let start = s.perturbed(11, 0.2, 0.005);
    let with = |seeds: Vec<u64>, flag_spread_sigmas: f64| ImageSubsetConsensusOptions {
        seeds,
        flag_spread_sigmas,
        ..Default::default()
    };
    let cases = [
        (
            with(vec![4], 40.0),
            6,
            ImageSubsetConsensusError::TooFewSeeds { count: 1 },
        ),
        (
            with(vec![1, 2, 1], 40.0),
            6,
            ImageSubsetConsensusError::SeedRepeated { seed: 1 },
        ),
        (
            with(vec![0, 1], 0.0),
            6,
            ImageSubsetConsensusError::FlagSpread { value: 0.0 },
        ),
        (
            with(vec![0, 1], 40.0),
            1,
            ImageSubsetConsensusError::Run(ImageSubsetAdjustmentError::SubsetTooSmall {
                images: 1,
            }),
        ),
    ];
    for (options, size, expected) in cases {
        let mut state = start.clone();
        let e = run(s, &mut state, size, &options, &Progress::none()).unwrap_err();
        assert_eq!(e, expected);
        assert_eq!(state, start);
    }
    let mut state = start.clone();
    let e = run(
        s,
        &mut state,
        6,
        &with(vec![0, 1], f64::NAN),
        &Progress::none(),
    )
    .unwrap_err();
    assert!(matches!(e, ImageSubsetConsensusError::FlagSpread { value } if value.is_nan()));
    // A point index past the points is the run's refusal of the arrays.
    let mut bad = s.clone();
    bad.obs_pt[0] = bad.points.len() as u32;
    let mut state = start.clone();
    let e = run(&bad, &mut state, 6, &Default::default(), &Progress::none()).unwrap_err();
    assert!(matches!(
        e,
        ImageSubsetConsensusError::Run(ImageSubsetAdjustmentError::Input(_))
    ));
    assert_eq!(state, start);
}
