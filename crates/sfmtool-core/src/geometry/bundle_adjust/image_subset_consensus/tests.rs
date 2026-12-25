// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The consensus of several image subset adjustments on the four test-data
//! ground truths: perturbed poses come back and the images the runs disagree
//! on are flagged, a rig's runs agree, the result does not depend on the
//! order of the seeds or the thread count, an image no run placed keeps its
//! pose, subsets that cannot be adjusted end with nothing written, points at
//! infinity stay directions, cancellation and the phases, and refusals.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::*;
use crate::geometry::bundle_adjust::image_subset::tests::{
    retain_by, scene, summary, with_directions, Scene, State, DINO, KERRY, SEATTLE, SEOUL_BULL,
};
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
        // Measured: 79 agreed, 0.011°, 0.067°, the worst single run 0.75°.
        (DINO, 12, 10, 75, 0.02, 0.12, 0.12),
        // Measured: 24 agreed, 0.026°, 0.056°, the worst single run 0.48°.
        (SEATTLE, 11, 10, 18, 0.04, 0.15, 0.15),
        // Measured: 17 agreed, 0.036°, 0.064°.
        (SEOUL_BULL, 10, 16, 15, 0.05, 0.2, 0.2),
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
    // Measured: 3 images 1.6° to 3.1° off, all flagged; the 4 agreed within
    // 0.16°; the worst single run 2.1° off.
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
    // Measured: all 48 agreed, the median 0.040° and the worst 0.38° off.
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
    let median = median_in_place(&mut norms);
    assert!(median < 5.0 * sigma, "{median} px at σ {sigma}");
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
