// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The consensus fit in the viewer: what a run moves, keeps, counts and
//! selects, and its default bound's rounds. What the fit itself decides is
//! tested in `sfmtool_core`; what is tested here is the wrapping.

use nalgebra::Point3;
use sfmtool_core::progress::Progress;

use super::*;
use crate::action_log::Entry;
use crate::background::TaskState;
use crate::image_detail::Look;
use crate::scene::{ImageRef, PointRef, ReconId};
use crate::state::AppState;

/// Where the resectable node holds the points its keypoints were computed
/// from, which is where a fit that reads only clean observations puts them.
fn truth() -> Vec<Point3<f64>> {
    crate::scene_graph::tests::resectable_node("/runs/truth.sfmr")
        .recon()
        .point_set
        .points
        .iter()
        .map(|p| p.position)
        .collect()
}

/// The resectable node, whose keypoints sit at the exact projections of its
/// points, with two points spoiled.
///
/// - `contaminated`, the first point with at least five observations: its
///   observation 1 is moved 30 px along each axis, toward the middle of its
///   image, and its stored position nudged, so a fit over every observation
///   is pulled off the truth and the consensus fit is not.
/// - `split`, the first other point with an even count of at least four: half
///   of its observations are moved, each by its own offset, so no strict
///   majority of them agrees on a place and it has no consensus.
struct Spoiled {
    state: AppState,
    id: ReconId,
    contaminated: u32,
    bad_image: u32,
    bad_pixel: [f32; 2],
    split: u32,
}

fn spoiled() -> Spoiled {
    let mut node = crate::scene_graph::tests::resectable_node("/runs/run_a.sfmr");
    let recon = node.recon_mut();
    let counts = recon.point_set.observation_counts.clone();
    let offsets = recon.point_set.observation_offsets.clone();
    let contaminated = counts.iter().position(|&c| c >= 5).expect("a long track");
    let split = counts
        .iter()
        .enumerate()
        .position(|(p, &c)| p != contaminated && c >= 4 && c % 2 == 0)
        .expect("an even track");
    let size: Vec<[f32; 2]> = recon
        .image_set
        .images
        .iter()
        .map(|image| {
            let camera = &recon.image_set.cameras[image.camera_index as usize];
            [camera.width as f32, camera.height as f32]
        })
        .collect();
    let tracks = recon.point_set.tracks.clone();
    let keypoints = recon.point_set.keypoints_xy.as_mut().expect("inline");
    // Toward the middle, so the moved pixel stays in its image.
    let mut shift = |row: usize, by: [f32; 2]| {
        let [w, h] = size[tracks[row].image_index as usize];
        for (axis, extent) in [(0, w), (1, h)] {
            let sign = if keypoints[[row, axis]] > extent / 2.0 {
                -1.0
            } else {
                1.0
            };
            keypoints[[row, axis]] += sign * by[axis];
        }
        [keypoints[[row, 0]], keypoints[[row, 1]]]
    };
    let bad_row = offsets[contaminated] + 1;
    let bad_pixel = shift(bad_row, [30.0, 30.0]);
    for k in 0..counts[split] as usize / 2 {
        shift(
            offsets[split] + k,
            [20.0 + 12.0 * k as f32, 35.0 - 9.0 * k as f32],
        );
    }
    let bad_image = tracks[bad_row].image_index;
    recon.point_set.points[contaminated].position += nalgebra::Vector3::new(0.05, -0.04, 0.03);

    let mut state = AppState::new();
    state.append_node(node);
    let id = state.scene[0].id;
    Spoiled {
        state,
        id,
        contaminated: contaminated as u32,
        bad_image,
        bad_pixel,
        split: split as u32,
    }
}

/// The newest Action Log row.
fn newest(state: &AppState) -> &Entry {
    state.action_log.entries().last().expect("a row")
}

/// Where `state`'s node holds the point that started life at index `origin`.
fn live_position(state: &AppState, origin: u32) -> Point3<f64> {
    let edited = state.scene[0].edited();
    let index = edited
        .live_index_of_base(origin)
        .expect("the point is still somewhere");
    edited.point(index).expect("a live point").point().position
}

/// The image of every observation of the point `state`'s node holds at
/// `index`, in track order.
fn track_images(state: &AppState, index: u32) -> Vec<u32> {
    state.scene[0]
        .edited()
        .point(index)
        .expect("a live point")
        .observations()
        .iter()
        .map(|o| o.image_index)
        .collect()
}

#[test]
fn the_consensus_point_edit_moves_a_contaminated_point_and_keeps_its_observations() {
    let truth = truth();
    let mut s = spoiled();
    let p = s.contaminated;
    let images = track_images(&s.state, p);

    // The same point solved over every observation, in a copy, for how far
    // the moved keypoint pulls it.
    let mut every = spoiled();
    every
        .state
        .retriangulate_point(
            PointRef::new(every.id, p as usize),
            RetriangulateFit::AllObservations,
        )
        .expect("the fixture retriangulates");
    let pulled = (live_position(&every.state, p) - truth[p as usize]).norm();

    let found = s
        .state
        .retriangulate_point(PointRef::new(s.id, p as usize), RetriangulateFit::CONSENSUS)
        .expect("the fixture retriangulates")
        .expect("a consensus run reports what it found");
    let now = s.state.scene[0]
        .edited()
        .live_index_of_base(p)
        .expect("the point survived");
    let placed = (live_position(&s.state, p) - truth[p as usize]).norm();
    assert!(
        placed < 1e-3 * pulled,
        "the consensus fit read the moved keypoint: {placed} against {pulled}"
    );
    // Every observation stays, in its order, the moved one included.
    assert_eq!(track_images(&s.state, now), images);
    assert_eq!(
        found.disagreeing,
        [DisagreeingObservation {
            point: now,
            observation: 1,
            image: s.bad_image,
        }]
    );
    assert!(found.no_consensus.is_empty());
    assert_eq!(found.moved, 1);
    let sigma = found.bound.median_noise_px.expect("the default bound");
    assert_eq!(found.bound.bound_px, 5.0 * sigma);

    // The disagreeing observation is selected: its point, and its image with
    // its keypoint asked into view.
    let image = ImageRef::new(s.id, s.bad_image as usize);
    assert_eq!(
        s.state.selected_point,
        Some(PointRef::new(s.id, now as usize))
    );
    assert_eq!(s.state.selected_image, Some(image));
    assert_eq!(
        s.state.look,
        Some((image, Look::Reveal { pixel: s.bad_pixel }))
    );
    assert_eq!(
        found.selected,
        Some(ConsensusSelection {
            point: now,
            image: Some(s.bad_image),
        })
    );

    let node = &s.state.scene[0];
    let label = format!("Retriangulated point {p} in run_a with the consensus fit");
    assert_eq!(node.history.current_version().label, label);
    // The edit's row, then the two selection rows it made after it.
    let edit = s
        .state
        .action_log
        .entries()
        .rev()
        .find(|entry| entry.text.starts_with(&label))
        .expect("the edit's row");
    assert!(
        edit.text.starts_with(&format!("{label} at ")),
        "{}",
        edit.text
    );
    assert!(
        edit.text
            .contains(": finite, 1 disagreeing observation kept, now point "),
        "{}",
        edit.text
    );
}

#[test]
fn the_consensus_run_of_every_point_moves_counts_and_selects() {
    let truth = truth();
    let mut s = spoiled();
    let before = s.state.scene[0].edited().observation_count();
    let split_before = live_position(&s.state, s.split);
    let points_before = s.state.scene[0].recon().point_set.points.clone();
    let task = s
        .state
        .start_retriangulate_all_points(s.id, RetriangulateFit::CONSENSUS)
        .expect("the fixture is well posed")
        .expect("a task");
    s.state.finish_background_tasks();

    let node = &s.state.scene[0];
    assert_eq!(node.history.versions().len(), 2);
    assert_eq!(
        node.history.current_version().label,
        "Retriangulated run_a with the consensus fit"
    );
    // No observation was removed or disabled, and no point.
    assert_eq!(node.edited().observation_count(), before);
    assert_eq!(node.point_count(), points_before.len());
    // The contaminated point is placed on the observations that agree, and
    // the point with no consensus is left exactly where it was.
    let p = s.contaminated;
    assert!((live_position(&s.state, p) - truth[p as usize]).norm() < 1e-6);
    assert_eq!(live_position(&s.state, s.split), split_before);

    let found = match s.state.task(task) {
        Some(TaskState::Finished(finished)) => {
            assert_eq!(
                finished.operation.name,
                "Retriangulate all points with the consensus fit"
            );
            finished
                .consensus_found
                .as_deref()
                .expect("the record keeps what the fit found")
                .clone()
        }
        _ => panic!("the task has finished"),
    };
    assert_eq!(found.no_consensus, [s.split]);
    assert_eq!(
        found.disagreeing,
        [DisagreeingObservation {
            point: p,
            observation: 1,
            image: s.bad_image,
        }]
    );
    let image = ImageRef::new(s.id, s.bad_image as usize);
    assert_eq!(
        s.state.selected_point,
        Some(PointRef::new(s.id, p as usize))
    );
    assert_eq!(s.state.selected_image, Some(image));
    assert_eq!(
        found.selected,
        Some(ConsensusSelection {
            point: p,
            image: Some(s.bad_image),
        })
    );

    let edit = s
        .state
        .action_log
        .entries()
        .rev()
        .find(|entry| entry.text.starts_with("Retriangulated run_a"))
        .expect("the run's row");
    assert!(!edit.failed, "{}", edit.text);
    let moved = format!(": {} of {} points moved", found.moved, points_before.len());
    for part in [
        "Retriangulated run_a with the consensus fit at ",
        moved.as_str(),
        ", 1 left where they were with no consensus",
        ", 1 disagreeing observation kept",
    ] {
        assert!(edit.text.contains(part), "{part} / {}", edit.text);
    }

    // Undo puts every point back, byte for byte.
    s.state.undo(s.id).expect("one version to take back");
    assert_eq!(s.state.scene[0].recon().point_set.points, points_before);
}

#[test]
fn a_cancelled_consensus_run_pushes_no_version() {
    let mut s = spoiled();
    let before = live_position(&s.state, s.contaminated);
    s.state
        .start_retriangulate_all_points(s.id, RetriangulateFit::CONSENSUS)
        .expect("the fixture is well posed");
    s.state.cancel_background_tasks();
    s.state.finish_background_tasks();

    assert_eq!(s.state.scene[0].history.versions().len(), 1);
    assert_eq!(live_position(&s.state, s.contaminated), before);
    let entry = newest(&s.state);
    assert!(entry.failed, "{}", entry.text);
    assert_eq!(
        entry.text,
        "Retriangulate all points with the consensus fit of run_a cancelled"
    );
}

#[test]
fn a_bound_given_is_read_as_given() {
    let mut s = spoiled();
    let found = s
        .state
        .retriangulate_point(
            PointRef::new(s.id, s.contaminated as usize),
            RetriangulateFit::Consensus {
                bound_px: Some(2.0),
            },
        )
        .expect("the fixture retriangulates")
        .expect("a consensus run");
    assert_eq!(
        found.bound,
        ConsensusBound {
            bound_px: 2.0,
            median_noise_px: None,
            round: 1,
        }
    );
    assert!(
        newest_edit(&s.state).contains(" with the consensus fit at 2.000 px: "),
        "{}",
        newest_edit(&s.state)
    );
    // A bound that is not a finite, positive number of pixels is refused in
    // the core's words, and pushes nothing.
    let why = s
        .state
        .retriangulate_point(
            PointRef::new(s.id, s.split as usize),
            RetriangulateFit::Consensus {
                bound_px: Some(-1.0),
            },
        )
        .expect_err("a negative bound");
    assert!(why.contains("finite, positive number of pixels"), "{why}");
    assert_eq!(s.state.scene[0].history.versions().len(), 2);
}

/// The text of the newest row that is not a selection.
fn newest_edit(state: &AppState) -> String {
    state
        .action_log
        .entries()
        .rev()
        .find(|entry| entry.text.starts_with("Retriangulated"))
        .expect("an edit's row")
        .text
        .clone()
}

/// The selection goes to the point with the most disagreeing observations,
/// the lowest index among equals, and to its first; with none, to the first
/// point with no consensus; with neither, nowhere.
#[test]
fn the_run_selects_the_point_with_the_most_disagreeing_observations() {
    let disagreeing = |point, observation, image| DisagreeingObservation {
        point,
        observation,
        image,
    };
    let found = |disagreeing: Vec<DisagreeingObservation>, no_consensus: Vec<u32>| ConsensusFound {
        bound: ConsensusBound {
            bound_px: 1.0,
            median_noise_px: None,
            round: 1,
        },
        moved: 0,
        no_consensus,
        disagreeing,
        selected: None,
    };
    let many = found(
        vec![
            disagreeing(3, 0, 1),
            disagreeing(5, 1, 4),
            disagreeing(5, 2, 6),
            disagreeing(7, 0, 2),
            disagreeing(7, 3, 9),
        ],
        vec![2],
    );
    assert_eq!(many.to_select(), Some((5, Some(4), 1)));
    let none = found(Vec::new(), vec![8, 11]);
    assert_eq!(none.to_select(), Some((8, None, 0)));
    assert_eq!(found(Vec::new(), Vec::new()).to_select(), None);
}

/// On a value whose points were placed through moved keypoints, the median
/// noise reads far above the keypoints' own, and the default bound is read
/// again on each round's answer: the run keeps a later round, at a tighter
/// bound, that names more of the moved observations than round 1 does.
#[test]
fn the_default_bound_is_read_again_in_rounds_on_a_contaminated_value() {
    let mut node = crate::scene_graph::tests::resectable_node("/runs/run_a.sfmr");
    let recon = node.recon_mut();
    let tracks = recon.point_set.tracks.clone();
    let keypoints = recon.point_set.keypoints_xy.as_mut().expect("inline");
    // Every fifth observation moved by tens of pixels, each its own way.
    for row in (0..tracks.len()).step_by(5) {
        let k = (row / 5) as f32;
        keypoints[[row, 0]] += 25.0 * (k * 0.7).sin();
        keypoints[[row, 1]] += 25.0 * (k * 1.3).cos();
    }
    let moved: Vec<bool> = (0..tracks.len()).map(|row| row % 5 == 0).collect();
    let edited = sfmtool_core::EditedReconstruction::new(std::sync::Arc::new(node.recon().clone()));
    // Every point placed through every observation, the moved ones included.
    let (placed, _, _, _) = retriangulate_every_point(
        &edited,
        RetriangulateFit::AllObservations,
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    let placed = sfmtool_core::EditedReconstruction::new(placed.base);
    let offsets = placed.base.point_set.observation_offsets.clone();
    let named = |report: &RetriangulateReport| {
        report
            .disagreeing
            .iter()
            .filter(|d| moved[offsets[d.point as usize] + d.observation as usize])
            .count()
    };

    let (_, _, report, bound) =
        retriangulate_every_point(&placed, RetriangulateFit::CONSENSUS, &Progress::none())
            .expect("the fixture retriangulates");
    let bound = bound.expect("a consensus run states its bound");
    let first = default_consensus_bound(&placed, &Progress::none()).expect("a measured noise");
    assert!(bound.round > 1, "{bound:?}");
    assert!(bound.bound_px < first.bound_px, "{bound:?} / {first:?}");
    let (_, _, once, _) = retriangulate_every_point(
        &placed,
        RetriangulateFit::Consensus {
            bound_px: Some(first.bound_px),
        },
        &Progress::none(),
    )
    .expect("the fixture retriangulates");
    assert!(
        named(&report) > named(&once),
        "round {} named {} moved observations, round 1 {}",
        bound.round,
        named(&report),
        named(&once)
    );
}

/// A cancel while the default bound's median noise is measured ends the run
/// as cancelled, and keeps no noise for the base, so the next run measures it.
#[test]
fn a_cancel_while_the_default_bound_is_measured_ends_the_run() {
    use std::sync::atomic::AtomicBool;
    let s = spoiled();
    let edited = s.state.scene[0].edited().clone();
    let flag = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&flag);
    assert!(matches!(
        retriangulate_every_point(&edited, RetriangulateFit::CONSENSUS, &cancelled),
        Err(RunEnd::Cancelled)
    ));
    assert!(matches!(
        RetriangulateFit::CONSENSUS.resolve(&edited, &cancelled),
        Err(RunEnd::Cancelled)
    ));
    let (_, bound) = RetriangulateFit::CONSENSUS
        .resolve(&edited, &Progress::none())
        .expect("measured on a later call");
    assert!(bound.and_then(|b| b.median_noise_px).is_some());
}

/// The default bound's measurement reports inside its `consensus bound` stage
/// and within a range of its own, so the bar it moves is not full before the
/// first round starts.
#[test]
fn the_default_bound_is_measured_in_a_range_ahead_of_the_rounds() {
    use sfmtool_core::progress::Event;
    use std::sync::Mutex;
    let s = spoiled();
    let edited = s.state.scene[0].edited().clone();
    /// What the run reported up to its first round.
    #[derive(Default)]
    struct Seen {
        reached_round: bool,
        /// Each stage entered, by name and depth.
        stages: Vec<(String, u8)>,
        /// The greatest fraction of the whole.
        fraction: f32,
    }
    let seen = Mutex::new(Seen::default());
    let sink = |event: Event<'_>| {
        let mut seen = seen.lock().unwrap();
        if seen.reached_round {
            return;
        }
        match event {
            Event::Enter { phase: "round", .. } => seen.reached_round = true,
            Event::Enter { phase, depth } => seen.stages.push((phase.to_string(), depth)),
            Event::Fraction { of_whole } => seen.fraction = seen.fraction.max(of_whole),
            _ => {}
        }
    };
    retriangulate_every_point(&edited, RetriangulateFit::CONSENSUS, &Progress::to(&sink))
        .expect("the fixture retriangulates");
    let Seen {
        reached_round,
        stages,
        fraction,
    } = seen.into_inner().unwrap();
    assert!(reached_round);
    let depth = |name: &str| stages.iter().find(|(n, _)| n == name).map(|(_, d)| *d);
    let bound = depth("consensus bound").expect("a consensus bound stage");
    assert_eq!(depth("residuals"), Some(bound + 1), "{stages:?}");
    assert!(fraction > 0.0 && fraction < 0.5, "{fraction}");
}
