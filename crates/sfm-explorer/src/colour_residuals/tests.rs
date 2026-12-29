// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour residual cache's keying, *Compute colour residuals* filling it,
//! and the histograms of its answer.

use super::*;
use crate::scene::PointRef;
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state, colour_state_of, with_images_not_calibrated,
};

// -- Fixtures the panel's tests share ----------------------------------------

/// A residual of `level` and `chroma` stops, with a level uncertainty that
/// differs from one level to the next, so a histogram of the level over its
/// uncertainty has other bins than one of the level.
fn residual(level: f32, chroma: f32) -> ColourResidual {
    ColourResidual {
        stops_rgb: [level; 3],
        level_stops: level,
        chroma_stops: chroma,
        level_uncertainty_stops: 0.05 + level.abs(),
        chroma_uncertainty_stops: 0.04,
        read_texels: 400,
        view_count: 3,
    }
}

/// The answer holding `views`, each a point, an image and its level and
/// chroma in stops, or `None` for a view of an image with no photograph.
pub(crate) fn residuals_of(views: &[(u32, u32, Option<[f32; 2]>)]) -> ColourResiduals {
    let views = views.iter().map(|&(point, image, value)| ViewResidual {
        point,
        image,
        residual: value
            .map(|[level, chroma]| residual(level, chroma))
            .ok_or(NoColourResidualReason::NoPhotograph),
    });
    ColourResiduals::new(views.collect())
}

/// Seven views of points 2 and 4, the last with no residual. The levels are in
/// the bins `[0]`, `[3]`, `[1, 4]` and `[2, 5]` of a fifth of a stop from -0.4,
/// and the chromas in bins of a fifth from zero.
pub(crate) fn seven_views() -> ColourResiduals {
    residuals_of(&[
        (2, 0, Some([-0.3, 0.1])),
        (2, 1, Some([0.0, 0.1])),
        (2, 3, Some([0.25, 0.2])),
        (4, 0, Some([-0.1, 0.3])),
        (4, 1, Some([0.1, 0.4])),
        (4, 2, Some([0.3, 0.7])),
        (4, 4, None),
    ])
}

/// Land `residuals` on the node `id` as those of the version at its cursor.
pub(crate) fn land(state: &mut AppState, id: ReconId, residuals: ColourResiduals) {
    let index = (state.scene.iter().position(|node| node.id == id)).expect("a node");
    let document = (state.scene[index].history.current_version()).document_serial;
    let residuals = Box::new(residuals);
    state.land_colour_residuals(
        index,
        ColourResidualsRun {
            document,
            residuals,
        },
    );
}

// -- The answer --------------------------------------------------------------

/// The histograms are of the level and of the chroma in stops, over every view
/// that has a residual; the chroma's axis does not go below zero for the mean
/// less two standard deviations.
#[test]
fn the_histograms_bin_the_level_and_the_chroma_in_stops() {
    let residuals = seven_views();
    let level = residuals.level.as_ref().expect("views with a residual");
    let edges = |h: &Histogram| -> Vec<i64> {
        (h.edges.iter().map(|edge| (edge * 1000.0).round() as i64)).collect()
    };
    let items = |h: &Histogram| -> Vec<Vec<usize>> {
        let items = |bin: &Vec<(usize, f64)>| bin.iter().map(|&(view, _)| view).collect();
        h.bins.iter().map(items).collect()
    };
    assert_eq!(edges(level), [-400, -200, 0, 200, 400, 600]);
    assert_eq!(
        items(level),
        [vec![0], vec![3], vec![1, 4], vec![2, 5], vec![]]
    );
    assert!((level.mean - 0.25 / 6.0).abs() < 1e-6, "{}", level.mean);
    let chroma = residuals.chroma.as_ref().expect("views with a residual");
    assert_eq!(edges(chroma), [0, 200, 400, 600, 800]);
    assert_eq!(items(chroma), [vec![0, 1], vec![2, 3], vec![4], vec![5]]);

    assert_eq!((residuals.views().len(), residuals.with_residual()), (7, 6));
    assert_eq!(
        residuals.without_residual(),
        [(NoColourResidualReason::NoPhotograph, 1)]
    );
    let none = residuals_of(&[(0, 0, None)]);
    assert_eq!((none.level, none.chroma), (None, None));
}

/// Over 400 values the outer bins take every value past the others, so no view
/// is left out of a histogram however far off it is.
#[test]
fn the_views_past_the_percentiles_are_in_the_end_bins() {
    let far = [(0, 0, Some([-5.0, 0.0])), (0, 1, Some([7.0, 6.0]))];
    let near = (0..600).map(|k| {
        let value = k as f32 / 600.0;
        (1 + k, k % 5, Some([value - 0.5, value]))
    });
    let residuals = residuals_of(&far.into_iter().chain(near).collect::<Vec<_>>());
    let level = residuals.level.as_ref().unwrap();
    assert_eq!(level.ends, [true, true]);
    assert_eq!(level.bins.iter().map(Vec::len).sum::<usize>(), 602);
    assert_eq!(level.bins[0][0].0, 0);
    assert_eq!(level.bins.last().unwrap().last().unwrap().0, 1);
    let chroma = residuals.chroma.as_ref().unwrap();
    assert_eq!(chroma.ends, [false, true]);
}

#[test]
fn a_point_s_views_are_found_by_the_point_and_the_image() {
    let residuals = seven_views();
    assert_eq!(residuals.of_point(2), 0..3);
    assert_eq!(residuals.of_point(4), 3..7);
    assert!(residuals.of_point(3).is_empty() && residuals.of_point(9).is_empty());
    assert_eq!(residuals.view_of(4, 2), Some(5));
    assert_eq!(residuals.view_of(2, 2), None);
}

/// Each point's largest level is by magnitude, so a negative one can be it;
/// a point none of whose views has a residual has no value, nor has one with
/// no view, before, between or past the points that have.
#[test]
fn a_point_s_largest_level_is_by_magnitude() {
    let residuals = residuals_of(&[
        (6, 0, Some([0.1, 0.9])),
        (2, 0, Some([0.2, 0.0])),
        (2, 1, Some([-0.5, 0.0])),
        (2, 2, None),
        (3, 0, None),
        (4, 0, Some([0.25, 0.0])),
        (4, 1, Some([-0.125, 0.0])),
    ]);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let nan = f32::NAN;
    assert_eq!(
        bits(&residuals.max_level_stops_of(&[0, 2, 3, 4, 5, 6, 9])),
        bits(&[nan, 0.5, nan, 0.25, nan, 0.1, nan])
    );
    assert_eq!(residuals.max_level_stops_of(&[4]), [0.25]);
    assert!(residuals.max_level_stops_of(&[]).is_empty());
}

// -- The operation -----------------------------------------------------------

/// Compute the residuals of `id` to the end of the run; the newest row's text.
fn compute(state: &mut AppState, id: ReconId) -> String {
    state.start_colour_residuals(id).expect("calibrated");
    state.finish_background_tasks();
    let entry = state.action_log.entries().last().expect("a row");
    assert!(!entry.failed, "{}", entry.text);
    entry.text.clone()
}

/// The views and what core reads of them, by the version's point indexes.
pub(crate) fn read_by_core(state: &AppState, id: ReconId) -> Vec<ViewResidual> {
    let node = state.node(id).unwrap();
    let pool = RegionPool::for_kernel_call();
    let (value, map) = node.edited().materialize();
    let indexes = map.inverse_dense(value.point_count() as u32);
    colour_residuals(&value, &state.photographs, None, &pool, &Progress::none())
        .unwrap()
        .into_iter()
        .map(|view| ViewResidual {
            point: indexes[view.point as usize],
            image: view.image,
            residual: view.residual,
        })
        .collect()
}

/// The operation reads every view, edits nothing and is found again for the
/// version it is of: an edit misses, its undo hits, a redo misses, and a second
/// reconstruction has its own.
#[test]
fn the_cache_answers_for_the_version_and_the_reconstruction_it_was_computed_for() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    assert!(state.colour_residuals(id).is_none());
    let text = compute(&mut state, id);
    let count = calibrated_demo().point_set.tracks.len();
    assert_eq!(
        text,
        format!("Computed the colour residuals of demo: {count} of {count} views")
    );
    let node = state.node(id).unwrap();
    assert_eq!(node.history.versions().len(), 1, "it edits nothing");
    let held = state.colour_residuals(id).expect("computed").views();
    assert_eq!(held.len(), count);
    assert_eq!(held, read_by_core(&state, id));

    state.delete_point(PointRef::new(id, 1)).unwrap();
    assert!(state.colour_residuals(id).is_none(), "an edit");
    assert!(state.colour_residuals.latest(id).is_some());
    state.undo(id).unwrap();
    assert!(state.colour_residuals(id).is_some(), "its undo");
    state.redo(id).unwrap();
    assert!(state.colour_residuals(id).is_none(), "its redo");

    // The version with an overlay is read by its own point indexes: point 1 has
    // no view and point 2 is still point 2.
    compute(&mut state, id);
    let held = state.colour_residuals(id).expect("computed");
    assert!(held.of_point(1).is_empty() && !held.of_point(2).is_empty());
    assert_eq!(held.views(), read_by_core(&state, id));
    state.undo(id).unwrap();
    assert!(state.colour_residuals(id).is_none(), "one answer is kept");
    state.redo(id).unwrap();

    let second = state.append_node(SceneNode::demo(calibrated_demo().clone()));
    assert!(state.colour_residuals(second).is_none(), "a second file");
    assert!(state.colour_residuals.latest(second).is_none());
    assert!(state.colour_residuals(id).is_some());
    state.close_node(id).unwrap();
    assert!(state.colour_residuals.latest(id).is_none(), "a close");
}

/// Two nodes that share a document serial keep their own answers.
#[test]
fn the_cache_holds_one_answer_per_reconstruction() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let second = state.append_node(SceneNode::demo(calibrated_demo().clone()));
    let document = state
        .node(id)
        .unwrap()
        .history
        .current_version()
        .document_serial;
    let cache = &mut state.colour_residuals;
    let views = |level| Box::new(residuals_of(&[(0, 0, Some([level, 0.0]))]));
    cache.insert(id, document, views(0.1));
    assert!(cache.latest(second).is_none());
    cache.insert(second, document, views(0.2));
    let level = |cache: &ColourResidualCache, node| {
        cache.latest(node).unwrap().1.views()[0]
            .residual
            .unwrap()
            .level_stops
    };
    assert_eq!((level(cache, id), level(cache, second)), (0.1, 0.2));
    cache.insert(id, document, views(0.3));
    assert_eq!((level(cache, id), level(cache, second)), (0.3, 0.2));
    cache.clear();
    assert!(cache.latest(second).is_none());
}

/// A second request for a version whose run is under way is the same run, and
/// a request after an edit is another. A run that lands after an edit is kept
/// for the version it read, which its row names.
#[test]
fn a_run_belongs_to_the_version_it_was_started_for() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let document = state
        .node(id)
        .unwrap()
        .history
        .current_version()
        .document_serial;
    assert_eq!(state.residuals_state(id).run, None);
    let task = state.start_colour_residuals(id).unwrap();
    assert_eq!(state.start_colour_residuals(id), Ok(task));
    let run = state.residuals_state(id).run.expect("under way");
    assert!(run.task == task && run.bar.is_some(), "{run:?}");

    state.delete_point(PointRef::new(id, 1)).unwrap();
    assert_eq!(state.residuals_state(id).run, None);
    let second = state.start_colour_residuals(id).unwrap();
    assert_ne!(second, task);
    let run = state.residuals_state(id).run.expect("waiting");
    assert_eq!((run.task, run.bar), (second, None));
    state.cancel_background_task(second);
    assert_eq!(state.residuals_state(id).run, None);

    state.finish_background_tasks();
    let text = &state.action_log.entries().last().unwrap().text;
    assert!(text.ends_with(&format!(" views, for {document}")), "{text}");
    assert!(state.colour_residuals(id).is_none());
    assert_eq!(state.colour_residuals.latest(id).unwrap().0, document);
    state.undo(id).unwrap();
    assert!(state.colour_residuals(id).is_some());
}

/// A cancelled run leaves the cache as it was, is no longer the version's run,
/// and the next request starts another.
#[test]
fn a_cancelled_run_leaves_no_answer() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let task = state.start_colour_residuals(id).unwrap();
    state.cancel_background_task(task);
    assert_eq!(state.residuals_state(id).run, None, "it is stopping");
    state.finish_background_tasks();
    let entry = state.action_log.entries().last().unwrap();
    assert!(
        entry.failed && entry.text.ends_with("cancelled"),
        "{}",
        entry.text
    );
    assert!(state.colour_residuals.latest(id).is_none());
    assert_ne!(state.start_colour_residuals(id), Ok(task));
    state.finish_background_tasks();
    assert!(state.colour_residuals(id).is_some());
}

/// What the residuals cannot be computed of is refused before a task starts.
#[test]
fn a_reconstruction_with_no_residuals_is_refused_with_the_reason() {
    let (mut state, id) = colour_state();
    let why = state.start_colour_residuals(id).unwrap_err();
    assert_eq!(
        why,
        "demo has no colour residuals: no image is calibrated in its colour model. \
         Calibrate Colour Model fits one."
    );
    assert_eq!(state.residuals_state(id).refusal, Some(why));
    assert_eq!(state.running_tasks().count(), 0);

    let mut recon = calibrated_demo().clone();
    recon.point_set.keypoints_xy = None;
    let (mut state, id) = colour_state_of(recon);
    let why = state.start_colour_residuals(id).unwrap_err();
    assert!(why.contains("it stores no keypoints"), "{why}");
}

/// The views without a residual are kept, each with its reason: those of the
/// images not calibrated and of a point that has only one calibrated view.
#[test]
fn a_view_with_no_residual_is_kept_with_its_reason() {
    let recon = with_images_not_calibrated(calibrated_demo(), &[0, 1]);
    let (mut state, id) = colour_state_of(recon);
    compute(&mut state, id);
    let residuals = state.colour_residuals(id).unwrap();
    let of_uncalibrated = residuals.views().iter().filter(|v| v.image < 2).count();
    assert!(of_uncalibrated > 0);
    assert_eq!(
        residuals.without_residual()[0],
        (NoColourResidualReason::ImageNotCalibrated, of_uncalibrated)
    );
    assert_eq!(
        residuals
            .level
            .as_ref()
            .unwrap()
            .bins
            .iter()
            .map(Vec::len)
            .sum::<usize>(),
        residuals.with_residual()
    );
}
