// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench as a half of the history: what each step does to the version list,
//! what an undo of one restores, and what the Action Log says about it.
//!
//! The steps themselves are `sfmtool-core`'s and are tested there, over a
//! synthetic textured plane whose numbers are known to the pixel
//! (`crates/sfmtool-core/src/bench/tests.rs`). What is under test here is the
//! half core does not have: one version per step, the document half left alone
//! by all but the commit, the dirty question asked of the document half only,
//! and a report that comes home to a bench the item has left. The normal steps,
//! the fit and the geometry search run on the demo scene, whose photographs
//! differ from image to image and agree with the value, so that their answers
//! also show the viewer handed each step the photograph of each image.

use std::sync::Arc;

use sfmtool_core::bench::{BenchItem, StageKind, Verdict};
use sfmtool_core::camera::image::ImageU8;

use crate::action_log::Kind;
use crate::background::{Finished, Operation};
use crate::scene::{ImageRef, PointRef, ReconId, SceneNode};
use crate::state::edits::tests::projected_embedded_demo;
use crate::state::AppState;

// ── Fixtures ────────────────────────────────────────────────────────────

/// The point every test here puts on the bench: [`projected_embedded_demo`]
/// gives it three observations, in images 0, 1 and 2, at their exact
/// projections, which is what makes a triangulation of it well conditioned.
pub(crate) const POINT: u32 = 2;

/// A state holding one `embedded_patches` node with a photograph cached for
/// every image, so the steps that read pixels find them without a file on disk.
///
/// Crate-visible: the background tests build their bench jobs over this, so the
/// test that holds each operation's cancellable declaration to its claim runs
/// the real work.
pub(crate) fn state() -> (AppState, ReconId) {
    state_of(projected_embedded_demo(12))
}

/// [`state`] over a reconstruction the caller has built or altered.
pub(crate) fn state_of(recon: sfmtool_core::SfmrReconstruction) -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    let camera = &state.scene[0].recon().image_set.cameras[0];
    let (w, h) = (camera.width, camera.height);
    for image in 0..state.scene[0].image_count() {
        // A pattern rather than a constant: a flat field gives the correlation
        // kernels nothing to register against, and a refusal would be the
        // fixture's rather than the code's. Its periods are a few pixels and
        // they differ between the axes, because the patch of the demo's frames
        // is only a few pixels across: a pattern coarser than the template
        // hands the member gate a one-dimensional tile, and every
        // member is refused before anything fits it.
        let data: Vec<u8> = (0..(w * h * 3))
            .map(|i| {
                let p = i / 3;
                ((p % w) % 9 * 14 + (p / w) % 7 * 18) as u8
            })
            .collect();
        state.insert_photograph(id, image, ImageU8::new(w, h, 3, data).unwrap());
    }
    (state, id)
}

/// The node's one bench, at its cursor.
fn bench(state: &AppState, id: ReconId) -> &Arc<sfmtool_core::bench::Bench> {
    state.bench(id).expect("a loaded node has a bench")
}

/// How many versions the node holds.
fn versions(state: &AppState, id: ReconId) -> usize {
    state.node(id).expect("loaded").history.versions().len()
}

/// The `Arc` of the item at `position`, as an address, which is what says
/// whether a step shared it or rebuilt it.
fn item_address(state: &AppState, id: ReconId, position: usize) -> usize {
    match &bench(state, id).entries()[position].item {
        BenchItem::Track(track) => Arc::as_ptr(track) as usize,
        BenchItem::Measurement(measurement) => Arc::as_ptr(measurement) as usize,
    }
}

/// The seed the Image Detail context menu makes: a pixel, with the node's own
/// default patch radius where the gesture starts a cluster and none where it
/// adds to one.
fn pixel_seed(pixel: [f64; 2], radius_px: Option<f64>) -> crate::bench::Seed {
    crate::bench::Seed::Pixel { pixel, radius_px }
}

/// Put [`POINT`] on the bench and give back the label it took.
pub(crate) fn put_on_bench(state: &mut AppState, id: ReconId) -> String {
    state
        .put_point_on_bench(PointRef::new(id, POINT as usize), None)
        .expect("a live point")
}

/// Which rows [`put_with_rows_the_bars_refuse`] leaves the bars to turn `out`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refused {
    /// The rows the default bars fail, with at least one left to pass them.
    Some,
    /// Every row.
    Every,
}

/// Put [`POINT`] on the bench with rows the thresholds would turn `out` were
/// they not pinned `in`, and give back the label and those rows' images.
///
/// The fixture's photographs are one pattern in every image rather than views
/// of one surface, so the default bars already fail some rows: their tiles
/// do not match the bitmap rendered from the reference row
/// ([`Refused::Some`]). For [`Refused::Every`] the reprojection error bar is
/// set below every row's error as well. The put pins every row `in`, so the
/// rows stay `in` until their pins are handed back to the thresholds.
pub(crate) fn put_with_rows_the_bars_refuse(
    state: &mut AppState,
    id: ReconId,
    refused: Refused,
) -> (String, Vec<u32>) {
    use sfmtool_core::bench::bar_checks;
    let label = put_on_bench(state, id);
    state.settle_bench_evaluation();
    if refused == Refused::Every {
        let track = state.bench_track(id, &label).expect("on the bench");
        let least = track
            .observations
            .iter()
            .filter_map(|o| o.track.as_ref()?.reprojection_error)
            .fold(f64::INFINITY, f64::min);
        assert!(least > 0.0 && least.is_finite(), "{least}");
        let mut thresholds = track.thresholds.clone();
        thresholds.max_projection_error_px = least / 2.0;
        state
            .apply_bench_thresholds(id, &label, &thresholds)
            .expect("a thresholds step");
        state.settle_bench_evaluation();
    }
    let track = state.bench_track(id, &label).expect("on the bench");
    assert!(
        track
            .observations
            .iter()
            .all(|o| o.verdict == Verdict::In && o.pinned),
        "the put's pins did not hold"
    );
    let fails = |o: &sfmtool_core::bench::Observation| {
        !bar_checks(o, track.stage_kind(), &track.thresholds)
            .expect("a reading")
            .clears_every_bar()
    };
    let images: Vec<u32> = track
        .observations
        .iter()
        .filter(|o| fails(o))
        .map(|o| o.image)
        .collect();
    let expected = match refused {
        Refused::Some => 1..track.observations.len(),
        Refused::Every => track.observations.len()..track.observations.len() + 1,
    };
    assert!(expected.contains(&images.len()), "{images:?}");
    (label, images)
}

/// The Action Log's entries, oldest first, as `(kind, text)`.
fn rows(state: &AppState) -> Vec<(Kind, String)> {
    state
        .action_log
        .entries()
        .map(|entry| (entry.kind, entry.text.clone()))
        .collect()
}

/// The label of the focused item on `id`'s bench, owned.
fn focused(state: &AppState, id: ReconId) -> Option<String> {
    state.focused_item_label(id).map(str::to_string)
}

// ── The demo scene ──────────────────────────────────────────────────────
//
// The steps whose answer these tests check against the truth run on the demo
// scene (`crate::test_support::demo_scene`): photographs of a textured ground
// and cube, with a value whose every keypoint, position and normal is exact.
// On [`state`]'s pattern a step can only be seen to run; here what it finds
// can be held to the surface it was run on.

/// A ground point of the demo scene, which four of its five cameras see.
pub(crate) fn scene_ground_point() -> usize {
    crate::test_support::demo_scene_point([0.0, 0.0, 1.0], 4)
}

/// A point on the cube's `-b` face, which four of its five cameras see.
fn scene_face_point() -> usize {
    crate::test_support::demo_scene_point([0.6, -0.8, 0.0], 4)
}

/// The angle between two directions, in degrees.
fn degrees_between(a: nalgebra::Vector3<f64>, b: nalgebra::Vector3<f64>) -> f64 {
    a.normalize()
        .dot(&b.normalize())
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

/// The normal of the patch the track called `label` stands on.
fn bench_normal(state: &AppState, id: ReconId, label: &str) -> nalgebra::Vector3<f64> {
    match &state.bench_track(id, label).expect("on the bench").stage {
        sfmtool_core::bench::Stage::Track(payload) => payload
            .patch_frame
            .as_ref()
            .expect("a framed track")
            .normal(),
        sfmtool_core::bench::Stage::Cluster(_) => panic!("a track-stage item"),
    }
}

/// The demo scene's state with `point`'s patch frame turned `by` degrees
/// about its own `u` axis, so its normal starts that far from the surface's,
/// and `point` put on the bench. Gives back the state, the node, the label
/// and the surface's normal.
pub(crate) fn scene_bench_with_turned_normal(
    point: usize,
    by: f64,
) -> (AppState, ReconId, String, nalgebra::Vector3<f64>) {
    let mut recon = crate::test_support::demo_scene().recon.clone();
    let truth = recon.point_set.points[point].normal.cast::<f64>();
    let row = |column: &ndarray::Array2<f32>| {
        nalgebra::Vector3::from_fn(|c, _| f64::from(column[[point, c]]))
    };
    let u = row(recon
        .point_set
        .patch_u_halfvec_xyz
        .as_ref()
        .expect("framed"));
    let v = row(recon
        .point_set
        .patch_v_halfvec_xyz
        .as_ref()
        .expect("framed"));
    let turn =
        nalgebra::Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(u), by.to_radians());
    let turned = turn * v;
    let column = recon
        .point_set
        .patch_v_halfvec_xyz
        .as_mut()
        .expect("framed");
    for c in 0..3 {
        column[[point, c]] = turned[c] as f32;
    }
    let (mut state, id) = crate::test_support::demo_scene_state_of(recon);
    let label = state
        .put_point_on_bench(PointRef::new(id, point), None)
        .expect("a live point");
    (state, id, label, truth)
}

// ── The list, the focused item and the discard ──────────────────────────

#[test]
fn putting_a_second_item_on_and_discarding_it_are_two_versions_and_focusing_none() {
    let (mut state, id) = state();
    let first = put_on_bench(&mut state, id);
    let before = versions(&state, id);
    let first_address = item_address(&state, id, 0);

    let second = state
        .start_bench_cluster(
            ImageRef::new(id, 0),
            &pixel_seed([120.0, 90.0], Some(6.0)),
            None,
        )
        .expect("a pixel on the sensor")
        .label;
    assert_eq!(bench(&state, id).len(), 2);
    assert_eq!(
        focused(&state, id).as_deref(),
        Some(second.as_str()),
        "a new item is the focused one"
    );

    state.focus_bench_item(id, &first).expect("on the bench");
    assert_eq!(focused(&state, id).as_deref(), Some(first.as_str()));

    state.discard_bench_item(id, &second).expect("on the bench");
    assert_eq!(bench(&state, id).len(), 1);
    assert_eq!(
        versions(&state, id) - before,
        2,
        "the put and the discard are two versions, and the focus none"
    );
    assert_eq!(
        item_address(&state, id, 0),
        first_address,
        "a step on the list rebuilt an item it did not touch"
    );

    state.undo(id).expect("a discard to undo");
    let bench = bench(&state, id);
    assert_eq!(bench.len(), 2, "the undo put the item back");
    assert_eq!(
        focused(&state, id).as_deref(),
        Some(first.as_str()),
        "the undo left the focused item alone"
    );
    assert_eq!(item_address(&state, id, 0), first_address);
}

/// The two gestures the Image Detail context menu carries: a cluster started at
/// a pixel and a candidate added at one, each one version and one `Bench` row.
///
/// The second observation is in the **same image** as the first, which is what
/// the menu entry's rule turns on: a second sighting in one image joins as a
/// candidate like any other, and it is the verdict a track cannot hold twice.
#[test]
fn the_two_pixel_gestures_are_one_version_and_one_bench_row_each() {
    let (mut state, id) = state();
    state.action_log.clear();
    let before = versions(&state, id);

    let label = state
        .start_bench_cluster(
            ImageRef::new(id, 0),
            &pixel_seed([120.0, 90.0], Some(6.0)),
            None,
        )
        .expect("a pixel on the sensor")
        .label;
    state
        .add_bench_observation(
            &label,
            ImageRef::new(id, 0),
            &pixel_seed([124.0, 93.0], None),
        )
        .expect("a second sighting in one image is allowed");

    assert_eq!(versions(&state, id) - before, 2);
    let track = state.bench_track(id, &label).expect("on the bench");
    assert_eq!(track.observations.len(), 2);
    assert_eq!(track.observations[1].image, 0, "the same image as the seed");
    assert_eq!(track.observations[1].verdict, Verdict::Out);

    let rows = rows(&state);
    assert_eq!(rows.len(), 2, "one row per step: {rows:?}");
    assert!(rows.iter().all(|(kind, _)| *kind == Kind::Bench));
    assert!(rows[0].1.starts_with("Started "), "{}", rows[0].1);
    assert!(rows[1].1.starts_with("Added "), "{}", rows[1].1);

    // And the undo walks them back one at a time, as every other step does.
    state.undo(id).expect("the added observation");
    assert_eq!(
        state
            .bench_track(id, &label)
            .expect("on the bench")
            .observations
            .len(),
        1,
    );
}

#[test]
fn putting_a_point_on_twice_focuses_the_track_it_already_made() {
    let (mut state, id) = state();
    let first = put_on_bench(&mut state, id);
    state
        .start_bench_cluster(
            ImageRef::new(id, 0),
            &pixel_seed([120.0, 90.0], Some(6.0)),
            None,
        )
        .expect("a pixel on the sensor");
    let before = versions(&state, id);

    let again = put_on_bench(&mut state, id);
    assert_eq!(again, first, "a second item was put on for one point");
    assert_eq!(bench(&state, id).len(), 2);
    assert_eq!(focused(&state, id).as_deref(), Some(first.as_str()));
    assert_eq!(
        versions(&state, id),
        before,
        "focusing the item already there pushed a version"
    );
}

// ── The focused item ────────────────────────────────────────────────────

#[test]
fn focusing_and_unfocusing_push_no_version_and_write_one_selection_row_each() {
    let (mut state, id) = state();
    let first = put_on_bench(&mut state, id);
    state
        .start_bench_cluster(
            ImageRef::new(id, 0),
            &pixel_seed([120.0, 90.0], Some(6.0)),
            None,
        )
        .expect("a pixel on the sensor");
    let before = versions(&state, id);

    state.action_log.clear();
    state.focus_bench_item(id, &first).expect("on the bench");
    assert_eq!(versions(&state, id), before, "a focus pushed a version");
    assert_eq!(
        rows(&state),
        [(Kind::Selection, format!("Editing {first}"))]
    );

    state.action_log.clear();
    state.unfocus_bench_item();
    assert_eq!(versions(&state, id), before, "an unfocus pushed a version");
    assert_eq!(focused(&state, id), None);
    assert!(state.focused_item().is_none());
    assert_eq!(
        rows(&state),
        [(Kind::Selection, format!("Stopped editing {first}"))]
    );

    // Neither is a step, so neither is left to undo: the undo takes back the
    // cluster's put.
    state.undo(id).expect("the cluster's put");
    assert_eq!(bench(&state, id).len(), 1);
}

#[test]
fn focusing_what_is_focused_and_unfocusing_nothing_write_no_effect_rows() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let before = versions(&state, id);

    state.action_log.clear();
    state.focus_bench_item(id, &label).expect("on the bench");
    state.unfocus_bench_item();
    state.unfocus_bench_item();
    let rows = rows(&state);
    assert_eq!(rows.len(), 3, "{rows:?}");
    assert!(rows[0].1.contains("no effect"), "{rows:?}");
    assert!(rows[2].1.contains("no effect"), "{rows:?}");
    assert!(rows.iter().all(|(kind, _)| *kind == Kind::Selection));
    assert_eq!(versions(&state, id), before);
}

#[test]
fn focusing_a_label_that_is_not_on_the_bench_is_refused_in_a_sentence() {
    let (mut state, id) = state();
    put_on_bench(&mut state, id);
    let why = state
        .focus_bench_item(id, "nothing-is-called-this")
        .expect_err("not on the bench");
    assert_eq!(
        why,
        "Nothing on the bench is called nothing-is-called-this."
    );
}

#[test]
fn every_step_that_puts_an_item_on_focuses_it() {
    let (mut state, id) = state();
    let put = put_on_bench(&mut state, id);
    assert_eq!(focused(&state, id).as_deref(), Some(put.as_str()));

    let cluster = state
        .start_bench_cluster(
            ImageRef::new(id, 0),
            &pixel_seed([120.0, 90.0], Some(6.0)),
            None,
        )
        .expect("a pixel on the sensor")
        .label;
    assert_eq!(focused(&state, id).as_deref(), Some(cluster.as_str()));

    let copy = state.duplicate_bench_item(id, &put).expect("on the bench");
    assert_eq!(focused(&state, id).as_deref(), Some(copy.as_str()));

    let split = state
        .split_bench_track(id, &put, &[2])
        .expect("three observations, one moved");
    assert_eq!(focused(&state, id).as_deref(), Some(split.as_str()));
}

#[test]
fn discarding_the_focused_item_unfocuses_it_and_the_undo_does_not_focus_it_again() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state.discard_bench_item(id, &label).expect("on the bench");
    assert!(state.focused_item().is_none());

    state.undo(id).expect("the discard");
    assert_eq!(bench(&state, id).len(), 1, "the undo put the item back");
    assert!(state.focused_item().is_none());
}

#[test]
fn a_rename_keeps_the_item_focused_and_its_selected_observations() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state
        .select_bench_observations(id, &label, &[0, 2])
        .expect("the focused item");

    state
        .rename_bench_item(id, &label, "renamed")
        .expect("a free label");
    assert_eq!(focused(&state, id).as_deref(), Some("renamed"));
    assert_eq!(state.selected_bench_observations(id, "renamed"), [0, 2]);

    state.undo(id).expect("the rename");
    assert_eq!(
        focused(&state, id).as_deref(),
        Some(label.as_str()),
        "the item under its old label is still the focused one"
    );
}

#[test]
fn the_selected_observations_clear_when_the_focused_item_changes() {
    let (mut state, id) = state();
    let first = put_on_bench(&mut state, id);
    state
        .select_bench_observations(id, &first, &[1])
        .expect("the focused item");
    let cluster = state
        .start_bench_cluster(
            ImageRef::new(id, 0),
            &pixel_seed([120.0, 90.0], Some(6.0)),
            None,
        )
        .expect("a pixel on the sensor")
        .label;
    assert!(state.bench_rows.is_none(), "the put focused another item");

    state.focus_bench_item(id, &first).expect("on the bench");
    assert_eq!(
        state.selected_bench_observations(id, &first),
        [] as [usize; 0]
    );
    let refused = state.select_bench_observations(id, &cluster, &[0]);
    assert!(refused.is_err(), "rows selected on an item not focused");
}

#[test]
fn an_undo_past_the_put_unfocuses_and_an_undo_after_unfocusing_takes_back_the_verdict() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state
        .set_bench_verdict(id, &label, 1, Verdict::Out)
        .expect("observation 1 exists");

    // Unfocusing is not a step, so the undo after it takes back the verdict
    // rather than bringing the focused item back.
    state.unfocus_bench_item();
    state.undo(id).expect("the verdict");
    assert_eq!(
        state
            .bench_track(id, &label)
            .expect("on the bench")
            .observations[1]
            .verdict,
        Verdict::In,
        "the undo was spent on something other than the verdict"
    );
    assert!(state.focused_item().is_none());

    // Focused again, an undo past the put leaves nothing to be focused.
    state.focus_bench_item(id, &label).expect("on the bench");
    state.undo(id).expect("the put");
    assert!(bench(&state, id).is_empty());
    assert!(
        state.focused_item().is_none(),
        "focused on an item not there"
    );

    // The redo does not focus it again.
    state.redo(id).expect("the put");
    assert!(state.focused_item().is_none());
}

#[test]
fn there_is_one_focused_item_for_the_viewer() {
    let (mut state, a) = state();
    let on_a = put_on_bench(&mut state, a);
    let b = state.append_node(SceneNode::demo(projected_embedded_demo(12)));
    let on_b = put_on_bench(&mut state, b);

    assert_eq!(focused(&state, b).as_deref(), Some(on_b.as_str()));
    assert_eq!(focused(&state, a), None, "node a kept a focused item");

    state.focus_bench_item(a, &on_a).expect("on a's bench");
    assert_eq!(focused(&state, a).as_deref(), Some(on_a.as_str()));
    assert_eq!(focused(&state, b), None, "node b kept a focused item");

    state.close_node(a).expect("nothing is running");
    assert!(state.focused_item().is_none(), "closing a left it focused");
}

#[test]
fn a_busy_node_does_not_refuse_focusing_or_unfocusing() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state.unfocus_bench_item();
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    assert!(state.busy_refusal(id).is_some(), "the task holds the node");

    state.focus_bench_item(id, &label).expect("not a step");
    assert!(state.focused_item().is_some());
    // Ticking Edit over the point the item came from focuses it too, and so
    // does a tick with no point selected, which goes back to the item.
    state.unfocus_bench_item();
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, POINT as usize))
    );
    state.set_editing(id, true).expect("focusing, not a put");
    assert_eq!(focused(&state, id).as_deref(), Some(label.as_str()));
    state.unfocus_bench_item();
    state.deselect_point();
    state.set_editing(id, true).expect("focusing, not a put");
    assert_eq!(focused(&state, id).as_deref(), Some(label.as_str()));
    state.set_editing(id, false).expect("an unfocus");
    assert!(state.focused_item().is_none());

    state.finish_background_tasks();
}

/// A selected point the version at the cursor no longer holds is no selection
/// to a tick of *Edit*, as it is to the box: the tick goes back to the most
/// recent item rather than trying to put a missing point on the bench.
#[test]
fn ticking_edit_over_a_point_the_version_no_longer_holds_goes_back_to_the_item() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state.unfocus_bench_item();
    let other = PointRef::new(id, 0);
    state.select_point(other);
    state.delete_point(other).expect("a live point");
    for stale in [other, PointRef::new(id, 999)] {
        state.unfocus_bench_item();
        state.selected_point = Some(stale);
        assert_eq!(state.selected_point_held_in(id), None);
        let before = versions(&state, id);
        state.set_editing(id, true).expect("an item to go back to");
        assert_eq!(focused(&state, id).as_deref(), Some(label.as_str()));
        assert_eq!(versions(&state, id), before, "a focus is no version");
    }
}

// ── The selection rules ─────────────────────────────────────────────────
//
// While an item is focused, the selected node is its node and the selected
// point its origin followed to the cursor, or no point. Each test below is a
// row of the transitions table in `specs/gui/track-view.md`.

/// A cluster started on `id` at a pixel of image 0, focused, and its label.
fn start_cluster(state: &mut AppState, id: ReconId) -> String {
    state
        .start_bench_cluster(
            ImageRef::new(id, 0),
            &pixel_seed([120.0, 90.0], Some(6.0)),
            None,
        )
        .expect("a pixel on the sensor")
        .label
}

/// A second node, appended and so selected, and its id.
fn second_node(state: &mut AppState) -> ReconId {
    state.append_node(SceneNode::demo(projected_embedded_demo(12)))
}

#[test]
fn selecting_another_point_unfocuses_with_one_row_and_no_version() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let before = versions(&state, id);
    state.action_log.clear();

    state.select_point(PointRef::new(id, 0));
    assert!(state.focused_item().is_none(), "another point kept it");
    assert_eq!(state.selected_point, Some(PointRef::new(id, 0)));
    assert_eq!(versions(&state, id), before, "a selection pushed a version");
    let rows = rows(&state);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(
        rows[0],
        (Kind::Selection, format!("Stopped editing {label}"))
    );
    assert!(rows[1].1.starts_with("Selected point "), "{rows:?}");
}

#[test]
fn selecting_the_origin_clearing_the_point_or_an_image_of_the_node_keeps_it() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let origin = PointRef::new(id, POINT as usize);
    assert_eq!(
        state.selected_point,
        Some(origin),
        "the put selected no origin"
    );

    state.select_point(origin);
    assert_eq!(focused(&state, id).as_deref(), Some(label.as_str()));
    state.select_image(Some(ImageRef::new(id, 1)));
    assert_eq!(focused(&state, id).as_deref(), Some(label.as_str()));
    state.select_camera(Some(crate::scene::CameraRef::new(id, 0)));
    assert_eq!(focused(&state, id).as_deref(), Some(label.as_str()));
    state.select_recon(id);
    assert_eq!(focused(&state, id).as_deref(), Some(label.as_str()));
    state.deselect_point();
    assert_eq!(focused(&state, id).as_deref(), Some(label.as_str()));
    state.clear_selection();
    assert_eq!(focused(&state, id).as_deref(), Some(label.as_str()));
}

#[test]
fn any_selection_on_another_node_unfocuses() {
    let (mut state, a) = state();
    let label = put_on_bench(&mut state, a);
    let b = second_node(&mut state);
    assert!(
        state.focused_item().is_none(),
        "opening b kept the item on a"
    );

    let refocus = |state: &mut AppState| {
        state
            .focus_bench_item(a, &label)
            .expect("on the bench of a");
        assert_eq!(state.selected_recon, Some(a), "focusing did not select a");
    };
    refocus(&mut state);
    state.select_image(Some(ImageRef::new(b, 0)));
    assert!(state.focused_item().is_none(), "an image of b kept it");
    refocus(&mut state);
    state.select_camera(Some(crate::scene::CameraRef::new(b, 0)));
    assert!(state.focused_item().is_none(), "a camera of b kept it");
    refocus(&mut state);
    state.select_point(PointRef::new(b, POINT as usize));
    assert!(state.focused_item().is_none(), "a point of b kept it");
    refocus(&mut state);
    state.select_recon(b);
    assert!(state.focused_item().is_none(), "the node row of b kept it");
    assert_eq!(state.selected_recon, Some(b));
}

#[test]
fn focusing_selects_the_node_and_the_origin_or_clears_the_point() {
    let (mut state, a) = state();
    let point = put_on_bench(&mut state, a);
    let cluster = start_cluster(&mut state, a);
    let b = second_node(&mut state);
    state.select_point(PointRef::new(b, 0));

    // A track with an origin: its node and origin.
    state
        .focus_bench_item(a, &point)
        .expect("on the bench of a");
    assert_eq!(state.selected_recon, Some(a));
    assert_eq!(state.selected_point, Some(PointRef::new(a, POINT as usize)));

    // An item with no point: its node, no point, and an image of that node
    // kept.
    state.select_image(Some(ImageRef::new(a, 1)));
    state
        .focus_bench_item(a, &cluster)
        .expect("on the bench of a");
    assert_eq!(state.selected_recon, Some(a));
    assert_eq!(state.selected_point, None);
    assert_eq!(state.selected_image, Some(ImageRef::new(a, 1)));
    // While it is focused, any point is another point.
    state.select_point(PointRef::new(a, POINT as usize));
    assert!(state.focused_item().is_none());
}

#[test]
fn every_put_selects_what_it_focused() {
    let (mut state, id) = state();
    state.select_image(Some(ImageRef::new(id, 0)));
    let put = put_on_bench(&mut state, id);
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, POINT as usize))
    );

    start_cluster(&mut state, id);
    assert_eq!(state.selected_point, None, "a cluster has no point");
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 0)));

    state.focus_bench_item(id, &put).expect("on the bench");
    let copy = state.duplicate_bench_item(id, &put).expect("on the bench");
    assert_eq!(focused(&state, id).as_deref(), Some(copy.as_str()));
    assert_eq!(state.selected_point, None, "a duplicate has no origin");

    state.focus_bench_item(id, &put).expect("on the bench");
    let split = state
        .split_bench_track(id, &put, &[2])
        .expect("three observations, one moved");
    assert_eq!(focused(&state, id).as_deref(), Some(split.as_str()));
    assert_eq!(state.selected_point, None, "a split has no origin");
}

#[test]
fn clearing_edit_and_discarding_select_the_origin_or_clear_the_point() {
    let (mut state, id) = state();
    let put = put_on_bench(&mut state, id);
    let origin = PointRef::new(id, POINT as usize);

    state.deselect_point();
    state.set_editing(id, false).expect("an unfocus");
    assert_eq!(state.selected_point, Some(origin));
    assert_eq!(state.selected_recon, Some(id));

    state.focus_bench_item(id, &put).expect("on the bench");
    state.deselect_point();
    state.discard_bench_item(id, &put).expect("on the bench");
    assert!(state.focused_item().is_none());
    assert_eq!(
        state.selected_point,
        Some(origin),
        "the discard left no origin"
    );

    let cluster = start_cluster(&mut state, id);
    state.set_editing(id, false).expect("an unfocus");
    assert_eq!(state.selected_point, None);
    assert_eq!(state.selected_recon, Some(id));
    state.focus_bench_item(id, &cluster).expect("on the bench");
    state
        .discard_bench_item(id, &cluster)
        .expect("on the bench");
    assert_eq!(state.selected_point, None);
    assert_eq!(state.selected_recon, Some(id));
}

#[test]
fn an_item_whose_origin_was_deleted_is_focused_with_no_point() {
    let (mut state, id) = state();
    let put = put_on_bench(&mut state, id);
    // The deletion's map carries the selected origin to nothing, which is the
    // selection following the map and not a selection: the item stays focused.
    state
        .delete_point(PointRef::new(id, POINT as usize))
        .expect("a live point");
    assert_eq!(state.selected_point, None);
    assert_eq!(focused(&state, id).as_deref(), Some(put.as_str()));

    state.unfocus_bench_item();
    state.select_point(PointRef::new(id, 0));
    state.focus_bench_item(id, &put).expect("on the bench");
    assert_eq!(state.selected_point, None);
    state.set_editing(id, false).expect("an unfocus");
    assert_eq!(state.selected_point, None);
}

#[test]
fn a_commit_keeps_the_item_focused_and_its_undo_leaves_no_point() {
    let (mut state, id) = state();
    let put = put_on_bench(&mut state, id);
    let written = state.commit_bench_track(id, &put).expect("a track stage");
    assert_eq!(focused(&state, id).as_deref(), Some(put.as_str()));
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, written.point as usize))
    );
    state.undo(id).expect("the commit");
    assert_eq!(focused(&state, id).as_deref(), Some(put.as_str()));

    // A duplicate has no origin, and gains one by its commit.
    let copy = state.duplicate_bench_item(id, &put).expect("on the bench");
    assert_eq!(state.selected_point, None);
    let written = state.commit_bench_track(id, &copy).expect("a track stage");
    assert_eq!(written.replaced, None, "a copy creates a point");
    assert_eq!(focused(&state, id).as_deref(), Some(copy.as_str()));
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, written.point as usize))
    );
    // Clearing Edit now selects the written point.
    state.set_editing(id, false).expect("an unfocus");
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, written.point as usize))
    );
    state.focus_bench_item(id, &copy).expect("on the bench");

    // The undo takes the point and the copy's origin back: still focused,
    // and no point selected.
    state.undo(id).expect("the commit");
    assert_eq!(focused(&state, id).as_deref(), Some(copy.as_str()));
    assert_eq!(state.selected_point, None);
}

#[test]
fn an_undo_past_the_put_unfocuses_and_leaves_the_selection_alone() {
    let (mut state, id) = state();
    state.select_image(Some(ImageRef::new(id, 1)));
    put_on_bench(&mut state, id);
    let selected = (state.selected_point, state.selected_image);
    state.undo(id).expect("the put");
    assert!(state.focused_item().is_none());
    assert_eq!((state.selected_point, state.selected_image), selected);
}

#[test]
fn the_recent_items_are_most_recent_first_once_each_and_pruned_on_close() {
    let (mut state, a) = state();
    let point = put_on_bench(&mut state, a);
    let cluster = start_cluster(&mut state, a);
    state
        .focus_bench_item(a, &point)
        .expect("on the bench of a");
    state
        .focus_bench_item(a, &cluster)
        .expect("on the bench of a");
    state
        .focus_bench_item(a, &point)
        .expect("on the bench of a");
    let labels = |state: &AppState| -> Vec<String> {
        state
            .recent_items
            .iter()
            .filter_map(|recent| {
                state
                    .bench(recent.node)
                    .and_then(|bench| bench.label_of(recent.item))
                    .map(str::to_string)
            })
            .collect()
    };
    assert_eq!(labels(&state), [point.clone(), cluster.clone()]);
    assert_eq!(
        state.most_recent_item_of(sfmtool_core::bench::ItemKind::Track),
        Some((a, point.clone()))
    );

    // Not on the bench at the cursor: passed over, and back after the undo.
    state
        .discard_bench_item(a, &point)
        .expect("on the bench of a");
    assert_eq!(
        state.most_recent_item_of(sfmtool_core::bench::ItemKind::Track),
        Some((a, cluster.clone()))
    );
    state.undo(a).expect("the discard");
    assert_eq!(
        state.most_recent_item_of(sfmtool_core::bench::ItemKind::Track),
        Some((a, point.clone()))
    );

    // An item on a second node goes first; closing its node drops it.
    let b = second_node(&mut state);
    let on_b = put_on_bench(&mut state, b);
    assert_eq!(
        state.most_recent_item_of(sfmtool_core::bench::ItemKind::Track),
        Some((b, on_b))
    );
    state.close_node(b).expect("nothing is running");
    assert_eq!(state.recent_items.len(), 2);
    assert_eq!(
        state.most_recent_item_of(sfmtool_core::bench::ItemKind::Track),
        Some((a, point))
    );

    state.close_all().expect("nothing is running");
    assert!(state.recent_items.is_empty());
}

// ── Undo, redo and the document edit between two bench steps ────────────

#[test]
fn a_verdict_and_a_stage_change_are_two_versions_and_the_evaluations_after_them_none() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state.settle_bench_evaluation();
    let before = versions(&state, id);

    state
        .set_bench_verdict(id, &label, 1, Verdict::Out)
        .expect("observation 1 exists");
    state.settle_bench_evaluation();
    state
        .start_bench_stage(id, &label, StageKind::Cluster)
        .expect("a track with a patch frame downgrades");
    state.finish_background_tasks();
    state.settle_bench_evaluation();

    assert_eq!(versions(&state, id) - before, 2);
    let measured = state
        .bench_track(id, &label)
        .expect("still on the bench")
        .observations[0]
        .cluster
        .as_ref()
        .expect("the cluster stage seeds every observation")
        .zncc
        .is_some();
    assert!(measured, "the evaluation measured nothing");
    assert_eq!(
        state
            .bench_track(id, &label)
            .expect("on the bench")
            .stage_kind(),
        StageKind::Cluster
    );

    // Back out, one step at a time, and the bench is what it was at each.
    state.undo(id).expect("the stage change");
    assert_eq!(
        state
            .bench_track(id, &label)
            .expect("on the bench")
            .stage_kind(),
        StageKind::Track
    );
    state.undo(id).expect("the verdict");
    assert_eq!(
        state
            .bench_track(id, &label)
            .expect("on the bench")
            .observations[1]
            .verdict,
        Verdict::In
    );

    // And forward again, which replays them in the order they were made.
    state.redo(id).expect("the verdict");
    assert_eq!(
        state
            .bench_track(id, &label)
            .expect("on the bench")
            .observations[1]
            .verdict,
        Verdict::Out
    );
    state.redo(id).expect("the stage change");
    assert_eq!(
        state
            .bench_track(id, &label)
            .expect("on the bench")
            .stage_kind(),
        StageKind::Cluster
    );
}

#[test]
fn a_document_edit_between_two_bench_steps_is_a_version_whose_undo_leaves_the_bench_alone() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state
        .set_bench_verdict(id, &label, 1, Verdict::Out)
        .expect("observation 1 exists");
    let before = versions(&state, id);
    let points = state.scene[0].point_count();

    // A point the bench knows nothing about, deleted between two bench steps.
    state
        .delete_point(PointRef::new(id, 5))
        .expect("a live point");
    state
        .set_bench_verdict(id, &label, 2, Verdict::Out)
        .expect("observation 2 exists");
    assert_eq!(versions(&state, id) - before, 2);

    state.undo(id).expect("the second verdict");
    state.undo(id).expect("the deletion");
    assert_eq!(state.scene[0].point_count(), points, "the point is back");
    let track = state.bench_track(id, &label).expect("on the bench");
    assert_eq!(
        track.observations[1].verdict,
        Verdict::Out,
        "undoing a document edit moved the bench"
    );
    assert_eq!(track.observations[2].verdict, Verdict::In);
}

// ── The commit ──────────────────────────────────────────────────────────

#[test]
fn a_commit_replaces_the_origin_point_and_an_undo_restores_the_pair() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state.selected_point = Some(PointRef::new(id, POINT as usize));
    let points = state.scene[0].point_count();
    let before = versions(&state, id);

    state.commit_bench_track(id, &label).expect("a track stage");

    assert_eq!(versions(&state, id) - before, 1, "a commit is one version");
    assert_eq!(
        state.scene[0].point_count(),
        points,
        "a replacement changed the point count"
    );
    let selected = state.selected_point.expect("the selection followed");
    assert_ne!(selected.point, POINT, "a replaced point takes a new index");
    assert!(
        state.scene[0].edited().point(selected.point).is_some(),
        "the selection followed to no point"
    );

    state.undo(id).expect("the commit");
    assert_eq!(
        state.selected_point.map(|point| point.point),
        Some(POINT),
        "the undo left the selection on a point the commit deleted"
    );
    assert_eq!(state.scene[0].point_count(), points);
    assert!(
        state.scene[0].edited().point(POINT).is_some(),
        "the undo did not restore the point the commit replaced"
    );
    let track = state.bench_track(id, &label).expect("still on the bench");
    assert_eq!(
        track.origin.map(|origin| origin.point),
        Some(POINT),
        "the undo left the track seated on what the commit wrote"
    );
}

/// A commit selects the row it wrote, wherever the selection was standing.
///
/// The map carries a selection that was already on the origin, and says nothing
/// about one that was elsewhere -- and a commit is a gesture about one point
/// whose landing index is the one thing the person who asked for it cannot work
/// out.
#[test]
fn a_commit_selects_the_point_it_wrote_from_a_selection_elsewhere() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let elsewhere = PointRef::new(id, 0);
    state.select_point(elsewhere);

    let written = state.commit_bench_track(id, &label).expect("a track stage");

    assert_eq!(written.replaced, Some(POINT), "this one replaces");
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, written.point as usize)),
        "the commit left the selection where it found it"
    );
}

/// The creating commit selects what it created, which no map could have done:
/// `PointMap::Created` is the identity forward, so a selection left to follow it
/// stays wherever it was.
#[test]
fn a_commit_that_creates_a_point_selects_the_point_it_created() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    // An origin that resolves to nothing leaves the commit creating a point
    // rather than replacing one.
    state
        .delete_point(PointRef::new(id, POINT as usize))
        .expect("a live point");
    state.deselect_point();
    let points = state.scene[0].point_count();

    let written = state.commit_bench_track(id, &label).expect("a track stage");

    assert_eq!(written.replaced, None, "this one creates");
    assert_eq!(
        state.scene[0].point_count(),
        points + 1,
        "a creation did not grow the point count"
    );
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, written.point as usize)),
        "nothing was selected, and nothing is"
    );

    // The version that created the point is the one that holds it, so stepping
    // off it drops the selection rather than carrying it to an index that held
    // nothing -- which is what an undo across any creation does.
    state.undo(id).expect("the commit");
    assert_eq!(state.selected_point, None);
    state.redo(id).expect("the commit");
    assert_eq!(
        state.selected_point, None,
        "a redo invents no selection the undo dropped"
    );
}

/// Pressing *Commit* again on a track the point already holds writes nothing:
/// no version, no new index, and the no-effect row every bench step answers a
/// nothing-to-do with.
#[test]
fn committing_a_track_the_point_already_holds_pushes_no_version() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let first = state.commit_bench_track(id, &label).expect("a track stage");
    let after_first = versions(&state, id);
    let points = state.scene[0].point_count();
    let bench_address = item_address(&state, id, 0);
    state.action_log.clear();

    for _ in 0..4 {
        let written = state.commit_bench_track(id, &label).expect("a track stage");
        assert!(!written.changed, "a repeated commit wrote something");
        assert_eq!(written.point, first.point, "it named another point");
        assert_eq!(written.replaced, None, "nothing was replaced");
    }

    assert_eq!(
        versions(&state, id),
        after_first,
        "a version per press of the button"
    );
    assert_eq!(
        state.scene[0].point_count(),
        points,
        "a point per press of the button"
    );
    assert_eq!(
        item_address(&state, id, 0),
        bench_address,
        "the bench item was rebuilt for nothing"
    );
    assert!(
        state.scene[0].edited().point(first.point).is_some(),
        "the point the track is seated on stopped resolving"
    );
    assert_eq!(
        state.selected_point,
        Some(PointRef::new(id, first.point as usize)),
        "the point it named is not the selection"
    );
    let rows = rows(&state);
    assert_eq!(rows.len(), 4, "one row per press: {rows:?}");
    for (kind, text) in &rows {
        assert_eq!(*kind, Kind::Bench, "a no-effect row is a Bench row");
        assert_eq!(
            text,
            &format!(
                "Committed {label}: no effect, point {} already holds this track",
                first.point
            )
        );
    }
}

/// A point whose reference observation only the display render picked is
/// written by its first commit even with nothing edited, so that a save names
/// the reference rather than `-1`: one version, and the document dirty. The
/// point it wrote carries no mark, so the press after it has no effect.
#[test]
fn the_first_commit_of_an_unedited_display_pick_writes_it() {
    // Settle the point on what the bench writes, so that the record the commit
    // would write differs from the point's only by the mark.
    let (mut settle, id) = state();
    let label = put_on_bench(&mut settle, id);
    let first = settle
        .commit_bench_track(id, &label)
        .expect("a track stage");
    let (mut recon, map) = settle.scene[0].edited().materialize();
    let point = map.forward(first.point).expect("the point is live") as usize;
    let mut references = vec![sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION; recon.point_count()];
    references[point] = 0;
    recon.point_set.reference_observations = Some(references);

    // Committed twice, with the mark set or not; answers whether each wrote,
    // and the versions and dirtiness after the first.
    let commit_twice = |marked: bool| {
        let mut recon = recon.clone();
        let mut marks = vec![false; recon.point_count()];
        marks[point] = marked;
        recon.point_set.display_only_references = Some(marks);
        let (mut state, id) = state_of(recon);
        let label = state
            .put_point_on_bench(PointRef::new(id, point), None)
            .expect("a live point");
        let before = versions(&state, id);
        let first = state.commit_bench_track(id, &label).expect("a track stage");
        let after_first = (versions(&state, id) - before, state.is_dirty(id));
        let second = state.commit_bench_track(id, &label).expect("a track stage");
        assert_eq!(
            second.point, first.point,
            "the second press named another point"
        );
        (first.changed, second.changed, after_first)
    };

    assert_eq!(
        commit_twice(false),
        (false, false, (0, false)),
        "a stored reference: the unedited commit has no effect"
    );
    assert_eq!(
        commit_twice(true),
        (true, false, (1, true)),
        "a display pick: the first commit writes it, the second has no effect"
    );
}

/// And the press after something moved writes again: the no-effect reading is
/// about what the point holds now, not about having committed once already.
#[test]
fn a_commit_after_a_sighting_is_turned_out_writes_again() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let first = state.commit_bench_track(id, &label).expect("a track stage");
    let before = versions(&state, id);

    state
        .set_bench_verdict(id, &label, 2, Verdict::Out)
        .expect("observation 2 exists");
    let written = state.commit_bench_track(id, &label).expect("a track stage");

    assert!(written.changed, "the track lost a sighting");
    assert_eq!(written.replaced, Some(first.point));
    assert_eq!(
        versions(&state, id) - before,
        2,
        "the verdict and the commit are a version each"
    );

    // And an undo of the commit takes the point back, so the next press writes
    // it again rather than reading the value as already holding the track.
    state.undo(id).expect("the commit");
    let again = state.commit_bench_track(id, &label).expect("a track stage");
    assert!(again.changed, "the point the commit wrote is gone");
}

#[test]
fn a_commit_is_an_edit_row_and_every_other_bench_step_is_a_bench_row() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state.action_log.clear();

    state
        .set_bench_verdict(id, &label, 1, Verdict::Out)
        .expect("observation 1 exists");
    state
        .apply_bench_thresholds(id, &label, &sfmtool_core::bench::Thresholds::default())
        .expect("on the bench");
    state
        .rename_bench_item(id, &label, "bull-nose")
        .expect("on the bench");
    state
        .commit_bench_track(id, "bull-nose")
        .expect("a track stage");

    let rows = rows(&state);
    // One row per step, and the commit's own move of the selection onto the
    // point it wrote after it.
    assert_eq!(rows.len(), 5, "one row per step: {rows:?}");
    assert_eq!(
        rows.iter().map(|(kind, _)| *kind).collect::<Vec<_>>(),
        [
            Kind::Bench,
            Kind::Bench,
            Kind::Bench,
            Kind::Edit,
            Kind::Selection
        ],
        "only the commit's row is an Edit"
    );
    assert!(rows[0].1.starts_with("Turned "), "{}", rows[0].1);
    assert!(rows[3].1.starts_with("Committed track:"), "{}", rows[3].1);
    assert!(rows[4].1.starts_with("Selected point "), "{}", rows[4].1);
}

#[test]
fn a_step_that_changes_nothing_pushes_no_version() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    // Setting the verdict observation 0 already carries pins it, which is a
    // change; setting it again is not.
    state
        .set_bench_verdict(id, &label, 0, Verdict::In)
        .expect("observation 0 is already in");
    let before = versions(&state, id);

    state
        .set_bench_verdict(id, &label, 0, Verdict::In)
        .expect("observation 0 is already in and pinned");
    state
        .start_bench_stage(id, &label, StageKind::Track)
        .expect("already at the track stage");
    state.focus_bench_item(id, &label).expect("on the bench");

    assert_eq!(versions(&state, id), before);
}

// ── Dirty ───────────────────────────────────────────────────────────────

#[test]
fn a_run_of_bench_steps_over_a_clean_value_is_clean_and_a_commit_is_dirty() {
    let (mut state, id) = state();
    // A node that came from no file is clean until something is done to it,
    // which is the state every other dirty test starts from.
    assert!(!state.is_dirty(id));

    let label = put_on_bench(&mut state, id);
    state
        .set_bench_verdict(id, &label, 1, Verdict::Out)
        .expect("observation 1 exists");
    assert!(
        !state.is_dirty(id),
        "a bench step made the reconstruction unsaved work"
    );

    state.commit_bench_track(id, &label).expect("a track stage");
    assert!(state.is_dirty(id), "a commit left the node clean");

    state.undo(id).expect("the commit");
    assert!(!state.is_dirty(id), "undoing the commit left it dirty");
}

/// The photographs a photometric step reads are decoded **on the worker**.
///
/// Asserted by the one thing a headless test can see of it: a node with
/// nothing decoded and no readable photographs starts the task all the same,
/// and the refusal comes home through it. Decoding here would have refused the
/// gesture instead -- and would have spent the seconds of the read on the GUI
/// thread before the task it defers to had begun.
#[test]
fn a_photometric_step_decodes_on_the_worker() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state.photographs.clear();
    state.action_log.clear();
    let before = versions(&state, id);

    state.start_bench_fit(id, &label).expect("the task started");
    assert!(
        state.running_tasks().next().is_some(),
        "the step read the photographs here instead of deferring"
    );
    state.finish_background_tasks();

    assert_eq!(
        versions(&state, id),
        before,
        "a refused fit pushed a version"
    );
    let rows = rows(&state);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(rows[0].1.contains("Cannot read"), "{rows:?}");
}

/// A normal step's op loads the photographs on the worker, and one that cannot
/// be read fails the task with the sentence every photometric step has for it,
/// led by what the step set out to do. No version is pushed.
#[test]
fn a_normal_step_fails_on_the_worker_for_a_photograph_it_cannot_read() {
    use super::NormalStep;
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    state.photographs.clear();
    let name = state.scene[0].recon().image_set.images[0].name.clone();
    let before = versions(&state, id);
    for step in [NormalStep::grown_plane(), NormalStep::masked_plane()] {
        state.action_log.clear();
        let expected = format!("Cannot {} {label}: Cannot read {name}.", step.verb());
        let started = state.start_bench_normal(id, &label, step);
        started.expect("the start reads no photograph");
        assert!(state.running_tasks().next().is_some());
        state.finish_background_tasks();
        assert_eq!(rows(&state), vec![(Kind::Bench, expected)]);
        assert_eq!(versions(&state, id), before);
    }
}

// ── A report that comes home late ───────────────────────────────────────

#[test]
fn a_report_lands_on_the_item_it_measured() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let before = versions(&state, id);
    let mut measured = (**state.bench_track(id, &label).expect("on the bench")).clone();
    measured.observations[0]
        .track
        .as_mut()
        .expect("a slot")
        .plain_zncc = Some(0.5);

    let item = label.clone();
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::BenchTrack {
                label: item,
                track: Box::new(measured),
                version_label: "Fitted a track".to_string(),
                text: "Fitted a track".to_string(),
            }),
        )
        .expect("nothing else is running");
    state.finish_background_tasks();

    assert_eq!(versions(&state, id) - before, 1);
    assert_eq!(
        state
            .bench_track(id, &label)
            .expect("on the bench")
            .observations[0]
            .track
            .as_ref()
            .and_then(|m| m.plain_zncc),
        Some(0.5)
    );
}

#[test]
fn a_report_for_an_item_that_is_gone_is_discarded_with_one_row() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let measured = (**state.bench_track(id, &label).expect("on the bench")).clone();
    let before = versions(&state, id);
    state.action_log.clear();

    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::BenchTrack {
                label: "nothing-is-called-this".to_string(),
                track: Box::new(measured),
                version_label: "Fitted a track".to_string(),
                text: "Fitted a track".to_string(),
            }),
        )
        .expect("nothing else is running");
    state.finish_background_tasks();

    assert_eq!(
        versions(&state, id),
        before,
        "a report with nothing to describe pushed a version"
    );
    let rows = rows(&state);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(
        rows[0].1.contains("no longer on"),
        "the row did not say why: {}",
        rows[0].1
    );
    assert_eq!(rows[0].0, Kind::Bench);
}

/// What the track alone decides is decided **before** the worker, so a step
/// that was never going to happen costs no decode and refuses in the caller's
/// own hand.
///
/// The mirror of [`a_photometric_step_decodes_on_the_worker`]: that one says a
/// question about the photographs belongs to the task, and this one says a
/// question about the track does not.
#[test]
fn a_photometric_step_refuses_what_the_track_alone_decides() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    // Down to the cluster stage, then all but one sighting turned out: the
    // upgrade back has nothing to triangulate from.
    state
        .start_bench_stage(id, &label, StageKind::Cluster)
        .expect("the task started");
    state.finish_background_tasks();
    for observation in 1..3 {
        state
            .set_bench_verdict(id, &label, observation, Verdict::Out)
            .expect("a live observation");
    }
    state.action_log.clear();
    let before = versions(&state, id);

    let refusal = state
        .start_bench_stage(id, &label, StageKind::Track)
        .expect_err("one sighting triangulates nothing");
    assert_eq!(
        refusal,
        format!(
            "Cannot set the stage of {label}: 1 observations are in, and the track stage needs \
             two or more"
        )
    );
    assert!(
        state.running_tasks().next().is_none(),
        "a refusal started a task"
    );
    assert_eq!(versions(&state, id), before, "a refusal pushed a version");
    // One row, in the refusal's own words, which is what the panel's status
    // line shows.
    assert_eq!(rows(&state), vec![(Kind::Bench, refusal)]);
}

// ── The descriptor search ───────────────────────────────────────────────

/// The search is a bench step like the others: one version, one `Bench` row,
/// and the candidates it added are in the track under the search's own
/// provenance, at the place and the size the index's warp says.
///
/// The fixture is [`crate::sift_index::tests::searchable`]: a workspace of
/// real `.sift` files with one patch planted in the query image and carried
/// into two others under warps the test states, indexed into a real `.kdf`.
#[test]
fn a_descriptor_search_seeds_a_candidate_at_the_warped_pixel_and_shape() {
    use crate::sift_index::tests as fixture;

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, label) = fixture::searchable(dir.path());
    state.action_log.clear();
    let before = versions(&state, id);
    let center = {
        let track = state.bench_track(id, &label).expect("on the bench");
        let keypoint = track.observations[0]
            .track
            .as_ref()
            .and_then(|m| m.keypoint)
            .expect("a committed track carries its keypoints");
        [f64::from(keypoint[0]), f64::from(keypoint[1])]
    };

    state
        .start_bench_descriptor_search(id, &label, 0, None, None)
        .expect("there is an index and the image has keypoints");
    assert!(
        state.running_tasks().next().is_some(),
        "the search ran inline"
    );
    state.finish_background_tasks();

    assert_eq!(versions(&state, id), before + 1, "one version for the step");
    let track = state.bench_track(id, &label).expect("still on the bench");
    assert_eq!(
        track.observations.len(),
        4,
        "the three the point had, plus the one image the search found that it did not hold"
    );
    let added = track.observations.last().expect("the search added one");
    assert_eq!(added.image, fixture::FOUND_IMAGE);
    assert_eq!(added.verdict, sfmtool_core::bench::Verdict::Out);
    assert_eq!(
        added.provenance,
        sfmtool_core::bench::Provenance::Search {
            inliers: fixture::PLANTED as u32
        }
    );
    // The image the track already holds was found and left exactly as it was.
    assert!(
        track
            .observations
            .iter()
            .filter(|o| o.image == fixture::HELD_IMAGE)
            .count()
            == 1,
        "a search proposed a second sighting of an image the track already names"
    );

    let seed = added
        .cluster
        .as_ref()
        .expect("a searched seed is a cluster seed");
    let want = fixture::warp_to_found(center);
    assert!(
        (seed.seed_position[0] - want[0]).abs() < 1.0
            && (seed.seed_position[1] - want[1]).abs() < 1.0,
        "{:?} against {want:?}",
        seed.seed_position
    );
    // The shape is the observation's own under the warp's linear part. The
    // track came from a committed point and has no cluster seed of its own, so
    // what is warped is the identity `add_observation` falls back to.
    let linear = fixture::linear_of(fixture::warp_to_found);
    for (row, want) in seed.seed_shape.iter().zip(linear.iter()) {
        for (got, want) in row.iter().zip(want.iter()) {
            assert!((got - want).abs() < 1e-6, "{got} against {want}");
        }
    }

    // One row, of kind `Bench`, carrying the report's own sentence under the
    // item's name.
    let rows = rows(&state);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].0, Kind::Bench);
    assert!(
        rows[0].1.starts_with(&format!(
            "{label}: Searched from observation 0 of 3: 2 images matched, 1 candidate added, \
             1 already in the track"
        )),
        "{}",
        rows[0].1
    );
}

/// The search names the node's images, whatever rows the index has them in.
/// An index of the same features with its rows in another order than the build
/// writes them in finds the same image at the same place and says the same
/// sentence.
#[test]
fn a_descriptor_search_reads_the_index_s_rows_by_image_name() {
    use crate::sift_index::tests as fixture;

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, label) = fixture::searchable(dir.path());
    let search = |state: &mut AppState| {
        state
            .start_bench_descriptor_search(id, &label, 0, None, None)
            .expect("there is an index and the image has keypoints");
        state.finish_background_tasks();
        let track = state.bench_track(id, &label).expect("on the bench").clone();
        let said = state.scene[0].history.current_version().label.clone();
        state.undo(id).expect("the search is a version");
        (track, said)
    };
    let (by_name, said) = search(&mut state);
    assert_eq!(by_name.observations.len(), 4);

    fixture::hold_reversed_index(&mut state, id);
    let (reversed, said_reversed) = search(&mut state);
    assert_eq!(said_reversed, said);
    assert_eq!(reversed.observations[..3], by_name.observations[..3]);
    let [got, want] = [&reversed, &by_name].map(|track| &track.observations[3]);
    assert_eq!(got.image, want.image);
    assert_eq!(got.provenance, want.provenance);
    let at = |o: &sfmtool_core::bench::Observation| o.cluster.as_ref().unwrap().seed_position;
    let apart = (at(got)[0] - at(want)[0]).hypot(at(got)[1] - at(want)[1]);
    assert!(apart < 0.01, "{apart} px apart");
}

/// At the track stage the search reads the photographs it places its candidates
/// in, and no other: with that of an image it found gone it fails naming it,
/// and with that of an image it neither found nor aligns to gone it runs.
#[test]
fn a_descriptor_search_reads_the_photographs_of_what_it_found() {
    use crate::sift_index::tests as fixture;

    for (gone, read) in [
        (fixture::FOUND_IMAGE, true),
        (fixture::UNINDEXED_IMAGE, false),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (mut state, id, label) = fixture::searchable(dir.path());
        assert!(
            !state
                .bench_track(id, &label)
                .expect("on the bench")
                .observations
                .iter()
                .any(|o| o.image == gone),
            "test setup: the track is aligned to image {gone}"
        );
        let (path, name) = {
            let recon = state.node(id).expect("the node").recon();
            let name = recon.image_set.images[gone as usize].name.clone();
            (recon.workspace_dir.join(&name), name)
        };
        std::fs::remove_file(&path).expect("the photograph was there");
        state.action_log.clear();
        let before = versions(&state, id);
        state
            .start_bench_descriptor_search(id, &label, 0, None, None)
            .expect("there is an index and the image has keypoints");
        state.finish_background_tasks();
        let rows = rows(&state);
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(rows[0].1.contains(&name), read, "{}", rows[0].1);
        assert_eq!(versions(&state, id), before + usize::from(!read));
    }
}

/// The search needs no SIFT index, comes home as one version and one
/// `Bench` row, and finds what the photographs show.
///
/// On the demo scene, a point of the cube's `-b` face with the observation in
/// its last image taken out of its track: the search proposes that image, and
/// no other, at the observation's exact keypoint. Image 0 sees the face from
/// behind and is not proposed.
#[test]
fn a_geometry_search_needs_no_sift_index_and_finds_the_sighting_the_track_lacks() {
    let point = scene_face_point();
    let fixture = crate::test_support::demo_scene();
    let mut edited = sfmtool_core::EditedReconstruction::new(Arc::new(fixture.recon.clone()));
    let mut record = edited
        .point(point as u32)
        .expect("a live point")
        .to_record();
    let taken = record.observations.len() - 1;
    let removed = record.observations.remove(taken);
    let keypoint = removed.keypoint_xy.expect("an inline keypoint");
    if let Some(reference) = record.reference_observation.as_mut() {
        if *reference as usize == taken {
            *reference = -1;
        }
    }
    edited
        .replace_point(point as u32, record)
        .expect("a live point");
    let (recon, _) = edited.materialize();
    assert_eq!(
        recon.point_set.track_image_indices(point).unwrap(),
        [1, 2, 3],
        "test setup: the replaced point keeps its slot and loses image 4"
    );
    let (mut state, id) = crate::test_support::demo_scene_state_of(recon);
    let label = state
        .put_point_on_bench(PointRef::new(id, point), None)
        .expect("a live point");
    assert!(
        state.sift_index(id).is_none(),
        "the fixture unexpectedly has a SIFT index"
    );
    state.action_log.clear();
    let before = versions(&state, id);

    state
        .start_bench_geometry_search(id, &label, 0)
        .expect("a framed track and decoded photographs are enough");
    assert!(
        state.running_tasks().next().is_some(),
        "the search ran inline"
    );
    state.finish_background_tasks();

    assert_eq!(versions(&state, id), before + 1, "one report, one version");
    let rows = rows(&state);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0].0, Kind::Bench);
    assert!(
        rows[0].1.starts_with(&format!(
            "{label}: Geometry search from observation 0 of 3: 1 image matched, 1 candidate added"
        )),
        "the geometry report is not distinguishable: {}",
        rows[0].1
    );
    let track = state.bench_track(id, &label).expect("on the bench");
    assert_eq!(track.observations.len(), 4, "the three held, and one found");
    let found = &track.observations[3];
    assert_eq!(found.image, 4, "the image the track lacked");
    assert_eq!(found.verdict, Verdict::Out);
    let site = found.site().expect("a proposed sighting has a place");
    let off = (site[0] - f64::from(keypoint[0])).hypot(site[1] - f64::from(keypoint[1]));
    assert!(
        off < 0.5,
        "{site:?} is {off} px from the keypoint {keypoint:?}"
    );
}

/// On a node with no `.sift` file and a feature tool the run cannot extract
/// with, the search has nothing to ask: the task fails, saying why and what makes
/// the files, and pushes no version.
#[test]
fn a_descriptor_search_that_cannot_have_an_index_fails_saying_why() {
    use crate::sift_index::tests as fixture;

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = fixture::state_in(dir.path());
    let label = put_on_bench(&mut state, id);
    state.action_log.clear();
    let before = versions(&state, id);

    let task = state.start_bench_descriptor_search(id, &label, 0, None, None);
    let task = task.expect("it starts").expect("a task");
    state.finish_background_tasks();
    let failure = format!(
        "Cannot search {label}: the workspace has no SIFT index of these images: no image has \
         SIFT features to index. No image has a .sift file of the feature tool 'none', which \
         the reconstruction records, and only sfmtool's features are extracted here. Extract them with that tool, as `sfm sift \
         --extract` does in a workspace that names it, or use Switch SIFT Extraction to \
         sfmtool in SfM Explorer."
    );
    assert_eq!(rows(&state), vec![(Kind::Bench, failure)]);
    assert_eq!(versions(&state, id), before, "a failure pushed a version");
    // Nothing could be built, so it did not take the slow queue.
    let finished = state.finished_task(task).expect("it is over");
    assert_eq!(finished.queue, crate::background::Queue::Fast);
}

/// Each normal step runs on the worker and comes home under its own name.
///
/// On the demo scene, a ground point that four cameras see, its patch turned 15
/// degrees off the ground. The grown plane turns it back onto the ground, to
/// within half a degree, pushes one version, and its Action Log row names the
/// step and says how many views joined. Settings core would refuse are refused
/// before a task starts. How close each estimate comes over other surfaces is
/// core's to test.
#[test]
fn a_normal_step_runs_on_the_worker_and_is_named_for_what_it_did() {
    use super::NormalStep;
    use sfmtool_core::bench::GrownPlaneNormalOptions;
    let (mut state, id, label, truth) = scene_bench_with_turned_normal(scene_ground_point(), 15.0);
    let start = degrees_between(bench_normal(&state, id, &label), truth);
    assert!(
        (start - 15.0).abs() < 1e-3,
        "test setup: {start} degrees off"
    );

    state.action_log.clear();
    let before = versions(&state, id);
    state
        .start_bench_normal(id, &label, NormalStep::grown_plane())
        .expect("a framed finite track with four sightings");
    assert!(
        state.running_tasks().next().is_some(),
        "it runs on the worker"
    );
    state.finish_background_tasks();
    let logged = rows(&state);
    assert_eq!(versions(&state, id), before + 1, "{logged:?}");
    let named = format!("Grown-plane normal of {label}");
    assert_eq!(
        state
            .node(id)
            .expect("loaded")
            .history
            .versions()
            .last()
            .expect("a version")
            .label,
        named
    );
    assert!(
        logged
            .iter()
            .any(|(_, text)| text.starts_with(&format!("{named}: "))
                && text.contains("views joined")
                && text.contains("turned")),
        "{logged:?}"
    );
    let off = degrees_between(bench_normal(&state, id, &label), truth);
    assert!(
        off < 0.5,
        "the grown plane left the normal {off} degrees off the ground"
    );

    let before = versions(&state, id);
    let refused = state.start_bench_normal(
        id,
        &label,
        NormalStep::of::<sfmtool_ops::GrownPlaneNormal>(&GrownPlaneNormalOptions {
            resolution: 1025,
        }),
    );
    assert!(
        refused
            .as_ref()
            .is_err_and(|why| why.contains("`resolution`: 1025 is outside the range")),
        "{refused:?}"
    );
    assert!(
        state.running_tasks().next().is_none(),
        "a refusal started a task"
    );
    assert_eq!(versions(&state, id), before);
}

/// *Masked Plane Normal* runs on the worker under its own operation and comes
/// home as one version named for the step, with an Action Log row that carries
/// the step's report: its Grown Plane stage, its masked fit and the turn. It
/// keeps the cell state the fit left for the track, and a second press starts
/// from that state (its row says so) and replaces it.
///
/// On the demo scene, a ground point that four cameras see, its patch turned
/// 15 degrees off the ground: the step turns it back onto the ground, to
/// within half a degree. How close it comes over other surfaces is core's to
/// test.
#[test]
fn the_masked_plane_normal_runs_on_the_worker_and_keeps_its_state_for_the_next() {
    use super::NormalStep;
    let (mut state, id, label, truth) = scene_bench_with_turned_normal(scene_ground_point(), 15.0);
    let kept = |state: &AppState| {
        let track = state.bench_track(id, &label).expect("on the bench");
        state.masked_plane_states.for_track(id, &label, track)
    };
    assert!(
        kept(&state).is_none(),
        "test setup: a state before the step"
    );

    for press in 0..2 {
        state.action_log.clear();
        let before = versions(&state, id);
        state
            .start_bench_normal(id, &label, NormalStep::masked_plane())
            .expect("a framed finite track with four sightings");
        assert_eq!(
            state.running_tasks().next().map(|task| task.operation.name),
            Some("Masked plane normal"),
            "it runs on the worker under its own name"
        );
        state.finish_background_tasks();
        let logged = rows(&state);
        assert_eq!(
            versions(&state, id),
            before + 1,
            "press {press}: {logged:?}"
        );
        let named = format!("Masked-plane normal of {label}");
        assert_eq!(
            state
                .node(id)
                .expect("loaded")
                .history
                .versions()
                .last()
                .expect("a version")
                .label,
            named
        );
        assert!(
            logged.iter().any(
                |(_, text)| text.starts_with(&format!("{named}: Grown Plane "))
                    && text.contains("masked fit")
                    && text.contains("turned")
                    && text.contains("from the per-cell state given") == (press == 1)
            ),
            "press {press}: {logged:?}"
        );
        assert!(
            kept(&state).is_some(),
            "press {press} kept no state for the track"
        );
        let off = degrees_between(bench_normal(&state, id, &label), truth);
        assert!(
            off < 0.5,
            "press {press} left the normal {off} degrees off the ground"
        );
    }
}

/// The cell state a *Masked Plane Normal* keeps is handed to the next press
/// only while the track still has the patch frame that step left it at: an
/// undo of the step, or another normal step that turns the patch, makes it
/// unused, a redo back to the step's version makes it used again, and closing
/// the reconstruction forgets it.
#[test]
fn the_masked_plane_state_is_not_used_once_the_patch_moves_and_is_forgotten_on_close() {
    use super::NormalStep;
    let (mut state, id, label, _) = scene_bench_with_turned_normal(scene_ground_point(), 15.0);
    let kept = |state: &AppState| {
        let track = state.bench_track(id, &label).expect("on the bench");
        state.masked_plane_states.for_track(id, &label, track)
    };
    state
        .start_bench_normal(id, &label, NormalStep::masked_plane())
        .expect("a framed finite track");
    state.finish_background_tasks();
    assert!(kept(&state).is_some(), "the step keeps its state");

    state.undo(id).expect("the step is undone");
    assert!(kept(&state).is_none(), "an undone step's state is not used");
    state.redo(id).expect("and redone");
    assert!(
        kept(&state).is_some(),
        "a redo lands on the step's own frame"
    );

    state
        .start_bench_normal(id, &label, NormalStep::grown_plane())
        .expect("a framed finite track");
    state.finish_background_tasks();
    assert!(
        kept(&state).is_none(),
        "another step that turns the patch leaves the state unused"
    );
    // The state is still held, for the frame it was left at.
    assert_eq!(state.masked_plane_states.len(), 1);
    state.close_node(id).expect("nothing is running");
    assert_eq!(
        state.masked_plane_states.len(),
        0,
        "a closed reconstruction's states are forgotten"
    );
}

/// *Masked Plane Normal* keeps, with its state, where each view of the fit
/// shows each cell in its photograph, one row per view with the keypoint the
/// view was read at. Track View is given them only while the track has the
/// patch frame the step left: not after an undo, again after the redo, and
/// not after another step turns the patch. A row is given for its
/// observation only while that observation sits at the keypoint it was read
/// at: moving one sighting takes that row away and leaves the others.
#[test]
fn the_masked_plane_cells_are_shown_for_the_frame_and_the_keypoints_they_were_read_at() {
    use super::geometry::PatchEdit;
    use super::NormalStep;
    let (mut state, id, label, _) = scene_bench_with_turned_normal(scene_ground_point(), 15.0);
    let shown = |state: &AppState| {
        let track = state.bench_track(id, &label).expect("on the bench");
        state.masked_plane_states.cells_for_track(id, &label, track)
    };
    // The observations the cells have a row for.
    let rows_of = |state: &AppState| -> Vec<usize> {
        let track = state.bench_track(id, &label).expect("on the bench");
        let cells = shown(state).expect("cells are shown");
        (0..track.observations.len())
            .filter(|&observation| cells.row_of(track, observation).is_some())
            .collect()
    };
    assert!(shown(&state).is_none(), "test setup: cells before the step");

    state
        .start_bench_normal(id, &label, NormalStep::masked_plane())
        .expect("a framed finite track");
    state.finish_background_tasks();
    let cells = shown(&state).expect("the step keeps its cells");
    let per_side = cells.state.cells_per_side as usize;
    assert!(per_side >= 2, "{per_side} cells a side");
    assert_eq!(cells.state.classes.len(), per_side * per_side);
    assert_eq!(
        cells.rows.len(),
        4,
        "one row for each of the four views of the fit"
    );
    let track = state.bench_track(id, &label).expect("on the bench").clone();
    for row in &cells.rows {
        assert_eq!(row.positions.len(), per_side * per_side);
        assert!(row.matched() > 0, "image {} matched no cell", row.image);
        let observation = (track.observations.iter())
            .position(|o| o.image == row.image)
            .expect("the row's image is one the track observes");
        assert_eq!(
            row.keypoint,
            track.observations[observation].site(),
            "the row carries the keypoint its view was read at"
        );
    }
    assert_eq!(rows_of(&state), vec![0, 1, 2, 3]);

    state.undo(id).expect("the step is undone");
    assert!(shown(&state).is_none(), "an undone step's cells are shown");
    state.redo(id).expect("and redone");
    assert!(
        shown(&state).is_some_and(|again| Arc::ptr_eq(&again, &cells)),
        "a redo lands on the step's own frame"
    );

    // One sighting moved: the patch stays, so the cells are still the
    // track's, and that observation's row is no longer shown.
    let moved = 1;
    let [x, y] = track.observations[moved].site().expect("a keypoint");
    state
        .edit_bench_patch(
            id,
            &label,
            &PatchEdit::Sight {
                observation: moved,
                pixel: [x + 2.0, y],
            },
        )
        .expect("a sighting on the photograph");
    assert_eq!(rows_of(&state), vec![0, 2, 3]);
    state.undo(id).expect("the sighting is put back");
    assert_eq!(rows_of(&state), vec![0, 1, 2, 3]);

    state
        .start_bench_normal(id, &label, NormalStep::grown_plane())
        .expect("a framed finite track");
    state.finish_background_tasks();
    assert!(
        shown(&state).is_none(),
        "cells are shown after another step turned the patch"
    );
}

/// A fit's **version label** carries the classification, not just the item.
///
/// Finite or at infinity is the fit's real outcome on a distant track, and a
/// history row reading only "Fitted X" hides the one thing a person scrolling it
/// is looking for -- which fit crossed the boundary, and on what evidence. The
/// Action Log keeps the whole report, counts and all.
///
/// On the demo scene, a ground point that four cameras see, stored 5 cm from
/// where it stands: the fit reads its sightings in the photographs and places
/// it back on the ground, to within a millimetre, and says it is finite.
#[test]
fn a_fit_s_version_label_carries_the_classification_and_the_log_the_whole_report() {
    let point = scene_ground_point();
    let mut recon = crate::test_support::demo_scene().recon.clone();
    let truth = recon.point_set.points[point].position;
    recon.point_set.points[point].position.x += 0.05;
    let (mut state, id) = crate::test_support::demo_scene_state_of(recon);
    let label = state
        .put_point_on_bench(PointRef::new(id, point), None)
        .expect("a live point");
    state.action_log.clear();
    state
        .start_bench_fit(id, &label)
        .expect("a framed track with four sightings fits");
    state.finish_background_tasks();

    let version = state
        .node(id)
        .expect("loaded")
        .history
        .versions()
        .last()
        .expect("the fit pushed a version")
        .label
        .clone();
    assert!(
        version.starts_with(&format!("Fitted {label}: ")),
        "the label should name the item and then say something: {version}"
    );
    assert!(
        version.contains("finite at ("),
        "and what it says is which representation the rays earned: {version}"
    );
    let placed = match &state.bench_track(id, &label).expect("on the bench").stage {
        sfmtool_core::bench::Stage::Track(payload) => payload.position.expect("a fitted place"),
        sfmtool_core::bench::Stage::Cluster(_) => panic!("a fit leaves a track"),
    };
    let off = (placed - truth).norm();
    assert!(
        off < 1e-3,
        "the fit placed the point {off} m from where it stands"
    );
    assert!(
        version.contains("threshold") && version.contains("px noise"),
        "with the test it was judged on, and the noise level: {version}"
    );

    let rows = rows(&state);
    let row = rows
        .iter()
        .find(|(kind, text)| *kind == Kind::Bench && text.starts_with("Fitted "))
        .map(|(_, text)| text.clone())
        .unwrap_or_else(|| panic!("no fit row in {rows:?}"));
    assert!(
        row.contains("placed") && row.contains("measured"),
        "the log row is the whole report: {row}"
    );
}

/// A drag that leaves and comes back to where it started is not a move, and the
/// exact comparison that decided it was is defeated by the pixel round trip: a
/// pointer's pixel becomes a ray, meets the patch's plane and is projected back,
/// and the number that comes home is the one it left to within the arithmetic's
/// last bits. The history filled with rows saying "by 0.000 units".
#[test]
fn a_drag_out_and_back_to_where_it_started_pushes_nothing() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let track = state.bench_track(id, &label).expect("on the bench").clone();
    let site = track.observations[0].site().expect("a sighting");

    let before = versions(&state, id);
    let out = crate::bench::PatchEdit::TranslateToPixel {
        viewpoint: sfmtool_core::bench::Viewpoint::Observation(0),
        pixel: [site[0] + 4.0, site[1] - 3.0],
    };
    let edited = state
        .edit_bench_patch(id, &label, &out)
        .expect("a pixel on the sensor");
    assert!(edited.changed, "the drag out moved the patch");
    assert_eq!(versions(&state, id), before + 1);

    let back = crate::bench::PatchEdit::TranslateToPixel {
        viewpoint: sfmtool_core::bench::Viewpoint::Observation(0),
        pixel: site,
    };
    let edited = state
        .edit_bench_patch(id, &label, &back)
        .expect("a pixel on the sensor");
    assert!(edited.changed, "the drag back moved it again");
    assert_eq!(versions(&state, id), before + 2);

    // And now the release on the place it already sits pushes nothing, with a
    // row that says why rather than silence.
    state.action_log.clear();
    let edited = state
        .edit_bench_patch(id, &label, &back)
        .expect("a pixel on the sensor");
    assert!(!edited.changed, "the patch already sits there");
    assert_eq!(versions(&state, id), before + 2, "a no-effect step pushed");
    let rows = rows(&state);
    assert_eq!(rows.len(), 1, "one row, saying nothing happened: {rows:?}");
    assert_eq!(rows[0].0, Kind::Bench);
    assert!(rows[0].1.contains("no effect"), "{}", rows[0].1);
    assert!(!rows[0].1.contains("0.000 units"), "{}", rows[0].1);
}

/// An edge is moved **across itself**, so every resize cursor names the
/// direction perpendicular to the edge and never the edge's own.
///
/// The axis-aligned pair is self-evident enough that it was the only pair
/// asserted, which is how the diagonals came to name the slope the edge has.
/// Both bench layers read this one function, so both showed it.
#[test]
fn a_resize_cursor_names_the_way_the_edge_moves_not_the_way_it_lies() {
    use egui::{CursorIcon, Vec2};

    // The raster's `y` runs downward, so `(1, 1)` slopes down to the right and
    // lies north-west to south-east; it is dragged north-east to south-west.
    let cases = [
        (Vec2::new(1.0, 0.0), CursorIcon::ResizeVertical),
        (Vec2::new(0.0, 1.0), CursorIcon::ResizeHorizontal),
        (Vec2::new(1.0, 1.0), CursorIcon::ResizeNeSw),
        (Vec2::new(1.0, -1.0), CursorIcon::ResizeNwSe),
    ];
    for (direction, wanted) in cases {
        for turned in [direction, -direction] {
            // The same line either way round: an edge has no head and no tail.
            assert_eq!(
                super::resize_cursor(turned),
                wanted,
                "an edge running {turned:?} is dragged across itself"
            );
        }
    }

    // A degenerate edge names no direction, so it asks for nothing in
    // particular rather than whatever `atan2(0, 0)` happens to be.
    assert_eq!(super::resize_cursor(Vec2::ZERO), CursorIcon::Move);
}

/// The geometry search reads the photographs of the track's own images and of
/// the images that could see its patch, and no others. In the fixture the
/// point's patch faces only its own three cameras; one more image is moved to
/// the pose of the first, so it is read although the track does not name it,
/// and the images the patch faces away from are placeholders.
#[test]
fn a_geometry_search_reads_only_the_images_that_could_see_the_patch() {
    use sfmtool_core::bench::Stage;
    use sfmtool_core::patch::view_selection::view_could_see_patch;

    let mut recon = projected_embedded_demo(12);
    let image_count = recon.image_set.images.len();
    let moved = 3;
    {
        let [first, .., image] = &mut recon.image_set.images[..=moved] else {
            unreachable!("the demo has more than three images");
        };
        image.quaternion_wxyz = first.quaternion_wxyz;
        image.translation_xyz = first.translation_xyz;
    }
    let (mut state, id) = state_of(recon);
    let label = put_on_bench(&mut state, id);

    let (_, track, sources) = state
        .bench_geometry_search_inputs(id, &label)
        .expect("a framed track");
    let Stage::Track(payload) = &track.stage else {
        panic!("a committed point goes on the bench at the track stage");
    };
    let patch = payload.patch_frame.as_ref().expect("a framed track");
    let image_set = &state.scene[0].recon().image_set;
    let could_see: Vec<usize> = (0..image_count)
        .filter(|&i| {
            let image = &image_set.images[i];
            view_could_see_patch(
                patch,
                None,
                &image_set.cameras[image.camera_index as usize],
                &crate::scene::cam_from_world(image),
            )
        })
        .collect();
    assert_eq!(could_see, [0, 1, 2, moved], "test setup");
    assert!(
        image_count > moved + 1,
        "test setup: some images are culled"
    );
    assert!(
        track
            .observations
            .iter()
            .all(|o| (o.image as usize) < moved),
        "test setup: the moved image is not in the track"
    );
    assert_eq!(sources.read_images(), [0, 1, 2, moved]);

    state.action_log.clear();
    state
        .start_bench_geometry_search(id, &label, 0)
        .expect("a framed track and decoded photographs are enough");
    state.finish_background_tasks();
    let rows = rows(&state);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(
        rows[0].1.starts_with(&format!(
            "{label}: Geometry search from observation 0 of 3:"
        )),
        "{}",
        rows[0].1
    );
}

/// The geometry search's photographs of a measured track are culled through
/// its surface, as the search renders it. The point's patch is widened
/// twentyfold, so that its heights move its projection by whole pixels, and
/// its surface is measured one half-extent farther from the cameras than its
/// square; one image not in the track is moved sideways to where the flat
/// square lies off its frame but the surface reaches into it: that image's
/// photograph is read, not left a placeholder the search would sample.
#[test]
fn a_geometry_search_reads_an_image_only_the_measured_surface_reaches_into() {
    use sfmtool_core::bench::{GeometrySearchOptions, Stage};
    use sfmtool_core::patch::view_selection::view_could_see_patch;
    use sfmtool_sfmr_format::{pack_visibility_bits, PatchSurfaceStatus};

    let moved = 3;
    let resolution = GeometrySearchOptions::default().selection.resolution as usize;
    let mut recon = projected_embedded_demo(12);
    for halfvec in [
        recon.point_set.patch_u_halfvec_xyz.as_mut(),
        recon.point_set.patch_v_halfvec_xyz.as_mut(),
    ] {
        halfvec
            .expect("framed")
            .row_mut(POINT as usize)
            .mapv_inplace(|x| x * 20.0);
    }
    let mut recon = recon
        .to_patch_surfaces(&sfmtool_core::progress::Progress::none())
        .expect("a framed value");
    {
        let mut columns = (**recon.point_set.patch_surface.as_ref().expect("held")).clone();
        assert_eq!(columns.resolution, resolution, "test setup");
        columns
            .height_codes_y_x
            .index_axis_mut(ndarray::Axis(0), POINT as usize)
            .fill(-127);
        columns.status[POINT as usize] = PatchSurfaceStatus::Measured as u8;
        let seen = pack_visibility_bits(&vec![true; resolution * resolution]);
        let first = recon.point_set.observation_offsets[POINT as usize];
        let count = recon.point_set.observation_counts[POINT as usize] as usize;
        for row in first..first + count {
            columns
                .visibility_y_x_bits
                .row_mut(row)
                .assign(&ndarray::ArrayView1::from(&seen[..]));
        }
        recon.point_set.patch_surface = Some(Arc::new(columns));
    }
    // The track and its surface, as the bench puts the point on.
    let (mut state, id) = state_of(recon.clone());
    let label = put_on_bench(&mut state, id);
    let track = state.bench_track(id, &label).expect("on the bench").clone();
    assert!(
        track
            .observations
            .iter()
            .all(|o| (o.image as usize) < moved),
        "test setup: the moved image is not in the track"
    );
    let surface = GeometrySearchOptions::default()
        .render_surface(&track, state.node(id).expect("loaded").edited())
        .expect("the track is searched through its measured surface");
    let Stage::Track(payload) = &track.stage else {
        panic!("a point goes on the bench at the track stage");
    };
    let patch = payload.patch_frame.clone().expect("a framed track");

    // Slide the moved image's camera sideways from image 0's pose until
    // the flat square leaves its frame.
    let step = 0.2 * f64::from(crate::state::edits::tests::PATCH_HALF_EXTENT);
    let culls = |recon: &sfmtool_core::SfmrReconstruction| {
        let image_set = &recon.image_set;
        let image = &image_set.images[moved];
        let camera = &image_set.cameras[image.camera_index as usize];
        let pose = crate::scene::cam_from_world(image);
        (
            view_could_see_patch(&patch, None, camera, &pose),
            view_could_see_patch(&patch, Some(surface.heights()), camera, &pose),
        )
    };
    let start = recon.image_set.images[0].clone();
    let mut only_through = false;
    for k in 0..2000 {
        let image = &mut recon.image_set.images[moved];
        image.quaternion_wxyz = start.quaternion_wxyz;
        image.translation_xyz =
            start.translation_xyz + nalgebra::Vector3::new(step * f64::from(k), 0.0, 0.0);
        let (flat, through) = culls(&recon);
        if !flat {
            only_through = through;
            break;
        }
    }
    assert!(
        only_through,
        "test setup: a pose the flat cull rejects and the surface cull keeps"
    );
    let (mut state, id) = state_of(recon);
    let label = put_on_bench(&mut state, id);
    let (_, _, sources) = state
        .bench_geometry_search_inputs(id, &label)
        .expect("a framed track");
    assert!(
        sources.read_images().contains(&moved),
        "{:?}",
        sources.read_images()
    );
}

/// A re-bench after Convert to Embedded Patches takes the converted point's
/// bitmap, which is the render of its reference row as the conversion left
/// it. Where the item kept the person's edit of that row, the bitmap does not
/// stay beside it: a row turned out drops the bitmap with its reference, and a
/// row sighted elsewhere drops the bitmap and keeps the reference, as the same
/// steps do on a track with a patch frame. An unedited row keeps both.
#[test]
fn a_rebench_drops_a_bitmap_its_kept_reference_row_no_longer_matches() {
    use sfmtool_core::bench::{create_track, Bench, CreateTrackOptions, Stage};

    let dir = tempfile::tempdir().expect("a temporary directory");
    let (mut state, id) = crate::state::edits::tests::convertible_state(dir.path());
    state
        .start_convert_to_embedded_patches(id)
        .expect("well posed");
    state.finish_background_tasks();
    let (made, report) = create_track(
        &Bench::new(),
        state.scene[0].edited(),
        3,
        &CreateTrackOptions::default(),
    )
    .expect("the point goes on");
    let mut fresh = (**made.track(&report.label).expect("on")).clone();
    let r = 1;
    let Stage::Track(payload) = &mut fresh.stage else {
        panic!("a track");
    };
    assert!(
        payload.patch_frame.is_some(),
        "the converted point has a patch frame"
    );
    // The fixture has no photographs to render from; a stored bitmap stands
    // in for the conversion's render of row `r`.
    payload.bitmap = Some(ndarray::Array3::zeros((4, 4, 4)));
    payload.reference = Some(r);

    let outcome = |old: &sfmtool_core::bench::EditableTrack| {
        let Stage::Track(p) = super::with_patch_frame_of(old, &fresh).stage else {
            panic!("a track");
        };
        (p.bitmap.is_some(), p.reference)
    };

    assert_eq!(
        outcome(&fresh),
        (true, Some(r)),
        "an unedited row keeps both"
    );

    let mut turned_out = fresh.clone();
    turned_out.observations[r].verdict = Verdict::Out;
    turned_out.observations[r].pinned = true;
    assert_eq!(outcome(&turned_out), (false, None));

    let mut sighted = fresh.clone();
    let measurement = sighted.observations[r].track.as_mut().expect("a track row");
    let [x, y] = measurement.keypoint.expect("a keypoint");
    measurement.keypoint = Some([x + 7.0, y - 3.0]);
    assert_eq!(outcome(&sighted), (false, Some(r)));
}

/// A normal step's `decode images` note says that its photographs were found in
/// the viewer's cache. The step makes the region pool for its kernel call, and
/// its `read regions` note counts how the call's reads reached their pixels. The grown
/// plane reads every view of the fixture's track through copied regions, which
/// the pool of `RegionPool::for_kernel_call` holds, so the note counts region
/// pyramids and no read on tiles.
#[test]
fn a_normal_step_notes_how_its_reads_reached_their_pixels() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let job = state
        .bench_normal_job(id, &label, super::NormalStep::grown_plane())
        .expect("the fixture's track is readable");
    let collector = crate::progress::Collector::new(false);
    let finished = job(&collector.progress());
    assert!(
        matches!(finished, Finished::BenchTrack { .. }),
        "the step turned the track"
    );
    let detail = collector.take();
    let decoded = crate::test_support::phase_note(&detail, "decode images").expect("a note");
    assert!(
        decoded.starts_with("0 read from disk, 3 reused from the cache, cache "),
        "{decoded}"
    );
    let note =
        crate::test_support::phase_note(&detail, "read regions").expect("a read regions note");
    let counts: Vec<u64> = note
        .split(", ")
        .map(|part| {
            part.split(' ')
                .next()
                .and_then(|n| n.parse().ok())
                .expect("each part opens with its count")
        })
        .collect();
    let [assembled, reused, tiled] = counts[..] else {
        panic!("three counts in {note:?}");
    };
    assert_eq!(
        note,
        format!("{assembled} region pyramids assembled, {reused} reused, {tiled} reads on tiles")
    );
    assert!(assembled > 0, "{note}");
    assert!(assembled + reused > 1, "{note}");
    assert_eq!(tiled, 0, "{note}");
}

/// The geometry search makes the region pool for its view selection and notes
/// how the selection's reads reached their pixels: the fixture's track views
/// and its candidate read through copied regions, which the pool of
/// `RegionPool::for_kernel_call` holds.
#[test]
fn the_geometry_search_notes_how_its_reads_reached_their_pixels() {
    let (mut state, id) = state();
    let label = put_on_bench(&mut state, id);
    let job = state
        .bench_geometry_search_job(id, &label, 0)
        .expect("the fixture has a framed track and decoded photographs");
    let collector = crate::progress::Collector::new(false);
    let finished = job(&collector.progress());
    assert!(
        matches!(finished, Finished::BenchTrack { .. }),
        "the search ran"
    );
    let note = crate::test_support::phase_note(&collector.take(), "read regions")
        .expect("a read regions note");
    let assembled: u64 = note
        .split(' ')
        .next()
        .and_then(|n| n.parse().ok())
        .expect("the note opens with its count");
    assert!(assembled > 0, "{note}");
    assert!(note.ends_with(", 0 reads on tiles"), "{note}");
}

/// On a node that holds patch surfaces, *Masked Plane Normal* measures the
/// patch's surface onto the bench track and its Action Log row says so;
/// *Commit* writes it as the point's measured patch surface; and Undo takes
/// the commit and then the step back, the track's surface with them, while
/// Redo brings both back. On the same node without patch surfaces the step's
/// row says nothing of a surface and the commit gives the node none.
///
/// On the demo scene, a ground point that four cameras see, its patch turned
/// 15 degrees off the ground.
#[test]
fn the_masked_plane_normal_commits_its_surface_on_a_node_with_patch_surfaces() {
    use super::NormalStep;
    use sfmtool_sfmr_format::PatchSurfaceStatus;
    let (state, id, _, _) = scene_bench_with_turned_normal(scene_ground_point(), 15.0);
    let turned = state.node(id).expect("loaded").recon().clone();
    for surfaces in [true, false] {
        let recon = if surfaces {
            turned
                .to_patch_surfaces(&sfmtool_core::progress::Progress::none())
                .expect("a framed value")
        } else {
            turned.clone()
        };
        let (mut state, id) = crate::test_support::demo_scene_state_of(recon);
        let label = state
            .put_point_on_bench(PointRef::new(id, scene_ground_point()), None)
            .expect("a live point");
        let track_status = |state: &AppState| {
            state
                .bench_track(id, &label)
                .and_then(|track| track.track()?.patch_surface_in_frame())
                .map(|rows| rows.status)
        };
        assert_eq!(
            track_status(&state),
            surfaces.then_some(PatchSurfaceStatus::Unmeasured),
            "the track carries the point's unmeasured surface where the node holds one"
        );
        state.action_log.clear();
        state
            .start_bench_normal(id, &label, NormalStep::masked_plane())
            .expect("a framed finite track");
        state.finish_background_tasks();
        let logged = rows(&state);
        assert!(
            logged.iter().any(|(_, text)| text
                .starts_with(&format!("Masked-plane normal of {label}: "))
                && text.contains("; with a measured patch surface of ") == surfaces
                && text.contains("patch surface") == surfaces),
            "{logged:?}"
        );
        assert_eq!(
            track_status(&state),
            surfaces.then_some(PatchSurfaceStatus::Measured)
        );

        let committed = state.commit_bench_track(id, &label).expect("committed");
        let point_status = |state: &AppState, point: u32| {
            state
                .node(id)
                .expect("loaded")
                .edited()
                .point(point)
                .and_then(|view| view.patch_surface_status())
        };
        assert_eq!(
            point_status(&state, committed.point),
            surfaces.then_some(PatchSurfaceStatus::Measured)
        );
        if !surfaces {
            continue;
        }
        state.undo(id).expect("the commit is undone");
        assert_eq!(
            point_status(&state, scene_ground_point() as u32),
            Some(PatchSurfaceStatus::Unmeasured),
            "the undone commit leaves the point unmeasured"
        );
        assert_eq!(track_status(&state), Some(PatchSurfaceStatus::Measured));
        state.undo(id).expect("the step is undone");
        assert_eq!(track_status(&state), Some(PatchSurfaceStatus::Unmeasured));
        state.redo(id).expect("the step is redone");
        assert_eq!(track_status(&state), Some(PatchSurfaceStatus::Measured));
        state.redo(id).expect("the commit is redone");
        assert_eq!(
            point_status(&state, committed.point),
            Some(PatchSurfaceStatus::Measured)
        );
    }
}
