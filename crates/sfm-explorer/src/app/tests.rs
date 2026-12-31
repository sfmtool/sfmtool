// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a frame decides before it draws. Headless: these are questions about
//! the state, asked the way the frame asks them.

use super::{selected_point_source, sync_track_rays, track_ray_source};
use crate::click::Click;
use crate::scene::{ImageRef, PointRef};
use crate::state::edits::tests as edits;
use crate::state::AppState;

/// Run the adjustment the way the viewer does, and wait for it.
fn adjust(state: &mut AppState, id: crate::scene::ReconId) {
    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("the fixture is well posed");
    state.finish_background_tasks();
}

/// A node with a point worth selecting, and its id.
fn selected(index: u32) -> (AppState, PointRef) {
    let (mut state, id) = edits::adjustable_state();
    let point = PointRef::new(id, index as usize);
    state.select_point(point);
    (state, point)
}

/// The rays are built from a point *and* the value it was read out of, so a
/// new version of the same point is a different source.
///
/// This is the bug it is here for: a bundle adjustment that renumbers nothing
/// leaves the selection exactly where it was and replaces every position under
/// it. Comparing the selection alone said nothing had changed, and the rays
/// stayed drawn from the version before.
#[test]
fn a_new_version_of_the_selected_point_is_a_new_ray_source() {
    let (mut state, point) = selected(0);
    let before = track_ray_source(&state).expect("a selection with a live point");
    assert_eq!(before.0, point);

    let id = point.recon;
    adjust(&mut state, id);

    let after = track_ray_source(&state).expect("the point survived");
    assert_ne!(
        before, after,
        "the rays would have been left on the version before",
    );
    assert_eq!(
        after.0, before.0,
        "this case is the one where the selection does not move",
    );
}

/// Undo is the same question in reverse, and was the same bug.
#[test]
fn undoing_back_to_a_version_is_a_new_ray_source_again() {
    let (mut state, point) = selected(0);
    let id = point.recon;
    adjust(&mut state, id);
    let adjusted = track_ray_source(&state).expect("a live point");

    state.undo(id).expect("there is something to undo");
    let undone = track_ray_source(&state).expect("the point is back");
    assert_ne!(adjusted, undone, "undo left the rays where they were");

    state.redo(id).expect("there is something to redo");
    let redone = track_ray_source(&state).expect("a live point");
    assert_ne!(undone, redone, "redo left the rays where they were");
    assert_eq!(
        adjusted, redone,
        "the same version is the same source, so nothing is rebuilt twice",
    );
}

/// The frustums of the images that observe the selected point are lit from that
/// point's **track**, which is the version's rather than the index's, so they
/// are gated on the same source the rays are.
///
/// The adjustment is the case that makes the difference visible: it renumbers
/// nothing, so a comparison of the selection alone reads as no change at all and
/// the colours would be left describing the version before.
#[test]
fn a_new_version_under_the_selection_is_a_new_point_source() {
    let (mut state, point) = selected(0);
    let before = selected_point_source(&state).expect("a selection in a loaded node");

    adjust(&mut state, point.recon);

    assert_eq!(
        state.selected_point,
        Some(point),
        "this case is the one where the selection does not move",
    );
    let after = selected_point_source(&state).expect("the node is still loaded");
    assert_ne!(before, after, "the colours would have been left behind");
}

/// A commit puts the rays on the point it wrote, wherever they were.
///
/// Two changes at once, and each on its own would leave them wrong: the
/// selection moves to the written point, and the version under it is the one the
/// commit pushed.
#[test]
fn a_commit_puts_the_ray_source_on_the_point_it_wrote() {
    let (mut state, id) = crate::bench::tests::state();
    let label = crate::bench::tests::put_on_bench(&mut state, id);
    // Somewhere other than the track's origin, which is where the map would
    // have left it.
    state.select_point(PointRef::new(id, 0));
    let before = track_ray_source(&state).expect("a live point");

    let written = state.commit_bench_track(id, &label).expect("a track stage");

    let after = track_ray_source(&state).expect("the written point is live");
    assert_ne!(before, after, "the rays were left on the point before");
    assert_eq!(
        after.0,
        PointRef::new(id, written.point as usize),
        "the rays are not on what the commit wrote",
    );

    // Undo takes the written point away again, and the rays with it: the
    // selection lands back on the point the commit replaced.
    state.undo(id).expect("the commit");
    let undone = track_ray_source(&state).expect("the replaced point is back");
    assert_ne!(undone, after);
    assert_eq!(
        undone.0,
        PointRef::new(id, written.replaced.expect("this one replaces") as usize),
    );
}

/// Nothing to draw is a source of its own, so the rays are cleared rather than
/// left behind: no selection, and a point this version does not have.
#[test]
fn a_point_that_is_not_there_has_no_ray_source() {
    let (mut state, point) = selected(0);
    assert!(track_ray_source(&state).is_some());

    state.deselect_point();
    assert_eq!(track_ray_source(&state), None, "a cleared selection");

    state.select_point(point);
    state.delete_point(point).expect("it deletes");
    assert_eq!(
        track_ray_source(&state),
        None,
        "a deleted point still draws rays",
    );
}

/// A node that is not on screen draws no rays.
///
/// The scene pass draws whatever the rays' region holds and has no node of its
/// own in the draw loop, so nothing else stops a hidden node's rays hanging in
/// the air over the node that is still shown.
#[test]
fn a_hidden_node_has_no_ray_source() {
    // The second node first: a node arriving clears the point selection, which
    // is a file taking focus rather than anything this is about.
    let (mut state, _) = edits::adjustable_state();
    let other = state.append_node(crate::scene::SceneNode::demo(
        sfmtool_core::SfmrReconstruction::demo(8),
    ));
    let point = PointRef::new(state.scene[0].id, 0);
    state.select_point(point);
    assert!(track_ray_source(&state).is_some(), "the point is selected");

    // The node's own eye.
    state.scene[0].visible = false;
    assert_eq!(track_ray_source(&state), None, "the eye was closed");
    state.scene[0].visible = true;
    assert!(track_ray_source(&state).is_some(), "and opened again");

    // Solo somewhere else, which hides this one without touching its eye.
    state.solo = Some(other);
    assert_eq!(track_ray_source(&state), None, "solo is elsewhere");
    state.solo = None;
    assert!(track_ray_source(&state).is_some(), "and released");
}

// ── What a click on a picked point does ─────────────────────────────────

/// The Action Log's texts, oldest first.
fn texts(state: &AppState) -> Vec<String> {
    state
        .action_log
        .entries()
        .map(|entry| entry.text.clone())
        .collect()
}

/// A double-click reaches this twice, because the second click of one is a
/// click in its own right: the first selects, the second stages.
///
/// What it has to leave behind is one bench item, Track View raised,
/// and one Action Log row per thing that actually happened -- one selection,
/// however many clicks named the same point.
#[test]
fn a_double_click_on_a_point_stages_it_once_and_raises_track_view() {
    let (mut state, id) = edits::adjustable_state();
    let point = PointRef::new(id, 11);
    state.hide_panel(crate::dock::Tab::TrackView);

    super::apply_point_click(&mut state, point, false, Click::Select);
    super::apply_point_click(&mut state, point, true, Click::Select);

    assert_eq!(state.selected_point, Some(point));
    let bench = state.scene[0].history.current_bench();
    assert_eq!(bench.entries().len(), 1, "the double-click staged twice");
    assert!(state.is_panel_open(crate::dock::Tab::TrackView));

    let rows = texts(&state);
    let selections = rows.iter().filter(|t| t.starts_with("Selected ")).count();
    assert_eq!(
        selections, 1,
        "the second click logged a selection: {rows:?}"
    );
    let staged = rows
        .iter()
        .filter(|t| t.contains("on the bench as"))
        .count();
    assert_eq!(staged, 1, "the point was staged twice: {rows:?}");
}

/// A single click is the selection and nothing else: the gesture that stages a
/// track is the double, and a reader clicking through a cloud collects no
/// bench items.
#[test]
fn a_single_click_on_a_point_only_selects_it() {
    let (mut state, id) = edits::adjustable_state();
    let point = PointRef::new(id, 11);

    super::apply_point_click(&mut state, point, false, Click::Select);

    assert_eq!(state.selected_point, Some(point));
    assert!(state.scene[0].history.current_bench().entries().is_empty());
}

/// A Ctrl-click on a point in the 3D view selects it where another point is
/// selected, and on the point already selected deselects it (G1); a click on
/// the selected point keeps it selected. None of them stages a track.
#[test]
fn a_ctrl_click_on_the_selected_point_deselects_it() {
    let (mut state, id) = edits::adjustable_state();
    let point = PointRef::new(id, 11);
    let other = PointRef::new(id, 12);

    super::apply_point_click(&mut state, other, false, Click::Select);
    super::apply_point_click(&mut state, point, false, Click::Toggle);
    assert_eq!(state.selected_point, Some(point), "a Ctrl-click selects");
    super::apply_point_click(&mut state, point, false, Click::Select);
    assert_eq!(state.selected_point, Some(point), "a click toggled it off");
    super::apply_point_click(&mut state, point, false, Click::Toggle);
    assert_eq!(state.selected_point, None, "a Ctrl-click kept it");
    assert_eq!(
        texts(&state).last().map(String::as_str),
        Some("Deselected point")
    );
    assert!(state.scene[0].history.current_bench().entries().is_empty());
}

// ── An Alt+click in the 3D view ─────────────────────────────────────────

/// A viewer holding a click read back at its pixel, made with Alt held or
/// not, single or double.
fn clicked(alt: bool, double: bool) -> crate::viewer_3d::Viewer3D {
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    viewer.pending_click_is_alt = alt;
    viewer.pending_click_is_double = double;
    viewer.pending_click_kind = Click::Select;
    viewer
}

/// Resolve the click `viewer` holds against `pick`, with no depth under it.
fn resolve(
    state: &mut AppState,
    viewer: &mut crate::viewer_3d::Viewer3D,
    pick: Option<crate::scene_renderer::PickTarget>,
) {
    super::apply_viewport_click(state, viewer, [10, 10], None, pick, 0.0);
}

/// An Alt+click sets the orbit target and is not one of G1's clicks, which
/// never move the 3D view: on a point or a frustum it selects nothing, on
/// empty space it clears nothing, and an Alt double-click stages no track and
/// enters no camera view. The same clicks without Alt do each of those, so
/// the fixture is one in which they can happen.
#[test]
fn an_alt_click_in_the_3d_view_selects_nothing() {
    use crate::scene_renderer::PickTarget;
    let (mut state, id) = edits::adjustable_state();
    let point = PointRef::new(id, 11);
    let image = ImageRef::new(id, 1);
    let before = texts(&state);

    for double in [false, true] {
        let mut viewer = clicked(true, double);
        resolve(&mut state, &mut viewer, Some(PickTarget::Point(point)));
        resolve(&mut state, &mut viewer, Some(PickTarget::Image(image)));
        assert_eq!(state.selected_point, None, "double: {double}");
        assert_eq!(state.selected_image, None, "double: {double}");
        assert!(viewer.camera_view.is_none(), "double: {double}");
        assert!(viewer.pending_camera_view().is_none(), "double: {double}");
    }
    assert!(state.scene[0].history.current_bench().entries().is_empty());
    assert_eq!(texts(&state), before, "an Alt+click wrote a row");

    let mut viewer = clicked(false, false);
    resolve(&mut state, &mut viewer, Some(PickTarget::Point(point)));
    assert_eq!(state.selected_point, Some(point));
    resolve(&mut state, &mut clicked(true, false), None);
    assert_eq!(
        state.selected_point,
        Some(point),
        "an Alt+click on empty space cleared the point"
    );
    resolve(&mut state, &mut viewer, None);
    assert_eq!(state.selected_point, None, "a click on empty space kept it");

    let mut viewer = clicked(false, true);
    resolve(&mut state, &mut viewer, Some(PickTarget::Image(image)));
    assert_eq!(state.selected_image, Some(image));
    assert!(viewer.camera_view.is_some() || viewer.pending_camera_view().is_some());
    resolve(&mut state, &mut viewer, Some(PickTarget::Point(point)));
    assert_eq!(state.scene[0].history.current_bench().entries().len(), 1);
}

// ── The `,` / `.` image-step keys ───────────────────────────────────────

/// A demo node, selected, with the panel structs a frame's shortcuts need.
///
/// `Parts` owns them so a test can hand `menu::shortcuts` the same `UiParts`
/// the frame builds.
struct Parts {
    state: AppState,
    viewer_3d: crate::viewer_3d::Viewer3D,
    image_browser: crate::image_browser::ImageBrowser,
    image_detail: crate::image_detail::ImageDetail,
    track_view: crate::track_view::TrackView,
    intrinsics_detail: crate::intrinsics_detail::IntrinsicsDetail,
}

impl Parts {
    fn new() -> Self {
        let mut state = AppState::new();
        state.append_node(crate::scene::SceneNode::demo(
            sfmtool_core::SfmrReconstruction::demo(8),
        ));
        Self::with_state(state)
    }

    fn with_state(state: AppState) -> Self {
        Parts {
            state,
            viewer_3d: crate::viewer_3d::Viewer3D::new(),
            image_browser: crate::image_browser::ImageBrowser::new(),
            image_detail: crate::image_detail::ImageDetail::new(),
            track_view: crate::track_view::TrackView::new(),
            intrinsics_detail: crate::intrinsics_detail::IntrinsicsDetail::new(),
        }
    }

    fn recon(&self) -> crate::scene::ReconId {
        self.state
            .selected_recon
            .expect("the demo node is selected")
    }

    /// Run one frame's worth of accelerators with `key` pressed, the way
    /// `App::run_egui_pass` runs them: at the top of the frame, before the dock
    /// is drawn.
    ///
    /// `typing` puts the keyboard where a text field would, which is the state
    /// `egui_wants_keyboard_input` reports and every accelerator is gated on.
    fn press(&mut self, key: egui::Key, typing: bool) {
        self.press_with(key, egui::Modifiers::NONE, typing);
    }

    /// [`Parts::press`] with `modifiers` held.
    fn press_with(&mut self, key: egui::Key, modifiers: egui::Modifiers, typing: bool) {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            events: vec![egui::Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers,
            }],
            ..Default::default()
        };
        let Parts {
            state,
            viewer_3d,
            image_browser,
            image_detail,
            track_view,
            intrinsics_detail,
        } = self;
        crate::test_support::run_frame_headless(&ctx, input, |ui| {
            if typing {
                ui.ctx()
                    .memory_mut(|m| m.request_focus(egui::Id::unique("a_text_field")));
            }
            let mut parts = super::UiParts {
                app_state: state,
                viewer_3d,
                image_browser,
                image_detail,
                track_view,
                intrinsics_detail,
            };
            super::menu::shortcuts(ui, &mut parts);
        });
    }
}

/// The plain case: the stock layout, the 3D Viewer in front, `.` forward and
/// `,` back, wrapping at both ends.
#[test]
fn the_step_keys_walk_the_image_set_and_wrap() {
    let mut parts = Parts::new();
    let id = parts.recon();
    let n = parts.state.scene[0].recon().image_set.images.len();
    assert!(n >= 3, "the fixture has {n} images");
    parts.state.select_image(Some(ImageRef::new(id, 0)));

    parts.press(egui::Key::Period, false);
    assert_eq!(parts.state.selected_image, Some(ImageRef::new(id, 1)));
    parts.press(egui::Key::Comma, false);
    assert_eq!(parts.state.selected_image, Some(ImageRef::new(id, 0)));
    // Back off the front wraps to the end, and forward off the end to the
    // front.
    parts.press(egui::Key::Comma, false);
    assert_eq!(parts.state.selected_image, Some(ImageRef::new(id, n - 1)));
    parts.press(egui::Key::Period, false);
    assert_eq!(parts.state.selected_image, Some(ImageRef::new(id, 0)));
}

/// The bug this exists for: the keys used to be handled inside the 3D Viewer's
/// tab body, so they went silent whenever another tab was in front of it -- and
/// the stock layout puts Image Detail one click away in that very node.
#[test]
fn the_step_keys_work_with_image_detail_in_front_of_the_viewport() {
    let mut parts = Parts::new();
    let id = parts.recon();
    parts.state.select_image(Some(ImageRef::new(id, 0)));
    // Image Detail and the 3D Viewer share a node in the stock layout, so
    // raising one hides the other.
    parts.state.show_panel(crate::dock::Tab::ImageDetail);
    assert!(
        !parts.state.panel_is_in_front(crate::dock::Tab::Viewer3D),
        "the viewport is still the tab in front"
    );

    parts.press(egui::Key::Period, false);
    assert_eq!(parts.state.selected_image, Some(ImageRef::new(id, 1)));
    parts.press(egui::Key::Comma, false);
    assert_eq!(parts.state.selected_image, Some(ImageRef::new(id, 0)));
}

/// Typed into a text field, a comma is a comma.
#[test]
fn the_step_keys_do_nothing_while_a_text_field_holds_the_keyboard() {
    let mut parts = Parts::new();
    let id = parts.recon();
    parts.state.select_image(Some(ImageRef::new(id, 0)));

    parts.press(egui::Key::Period, true);
    parts.press(egui::Key::Comma, true);
    assert_eq!(
        parts.state.selected_image,
        Some(ImageRef::new(id, 0)),
        "a typed key stepped the selection"
    );
}

// ── Ctrl+D, Track View's *Duplicate* ────────────────────────────────────

/// With an item focused, Ctrl+D puts a copy beside it and focuses the copy,
/// as the toolbar's *Duplicate* does.
#[test]
fn ctrl_d_duplicates_the_focused_item() {
    let (mut state, id) = edits::adjustable_state();
    let point = PointRef::new(id, 11);
    super::apply_point_click(&mut state, point, false, Click::Select);
    super::apply_point_click(&mut state, point, true, Click::Select);
    let original = state
        .focused_item_label(id)
        .expect("the double-click focused the staged track")
        .to_string();
    let mut parts = Parts::with_state(state);

    parts.press_with(egui::Key::D, egui::Modifiers::COMMAND, false);

    let bench = parts.state.bench(id).unwrap();
    assert_eq!(bench.entries().len(), 2, "Ctrl+D put no copy on the bench");
    let copy = parts.state.focused_item_label(id).unwrap().to_string();
    assert_ne!(copy, original, "the copy is not the focused item");
    let rows = texts(&parts.state);
    let row = format!("Duplicated {original} as {copy} ");
    assert!(rows.iter().any(|t| t.starts_with(&row)), "{rows:?}");
}

/// With nothing focused on the bench there is nothing to duplicate, and Ctrl+D
/// writes nothing.
#[test]
fn ctrl_d_does_nothing_without_a_focused_item() {
    let mut parts = Parts::new();
    let before = texts(&parts.state);

    parts.press_with(egui::Key::D, egui::Modifiers::COMMAND, false);

    assert_eq!(texts(&parts.state), before);
}

/// In Surface Tiling Mode, Ctrl+D is the mode's duplicate: the copy's verdicts
/// are handed back to the thresholds, and once its evaluation has settled the
/// rows they turned `out` are dropped, as with the toolbar's button.
#[test]
fn ctrl_d_in_surface_tiling_mode_unpins_the_copy_and_drops_its_out_rows() {
    use crate::bench::tests::{put_with_rows_the_bars_refuse, Refused};
    let (mut state, id) = crate::bench::tests::state();
    let (label, refused) = put_with_rows_the_bars_refuse(&mut state, id, Refused::Some);
    assert_eq!(state.focused_item_label(id), Some(label.as_str()));
    let mut parts = Parts::with_state(state);
    parts.track_view.set_surface_tiling(true);

    parts.press_with(egui::Key::D, egui::Modifiers::COMMAND, false);
    // The frames after it: the copy's evaluation settles, and the drop runs.
    parts.state.settle_bench_evaluation();
    parts.state.drive_surface_tiling();

    let copy = parts.state.focused_item_label(id).unwrap().to_string();
    assert_ne!(copy, label);
    let rows = texts(&parts.state);
    let track = parts.state.bench_track(id, &copy).expect("the copy");
    assert!(track.observations.iter().all(|o| !o.pinned), "{rows:?}");
    assert_eq!(track.observations.len(), 3 - refused.len(), "{rows:?}");
    assert!(
        track
            .observations
            .iter()
            .all(|o| !refused.contains(&o.image)),
        "a row the thresholds turned out was kept: {rows:?}"
    );
    let handed = rows
        .iter()
        .position(|t| t.starts_with("Handed ") && t.contains(&copy))
        .unwrap_or_else(|| panic!("no unpin row: {rows:?}"));
    assert!(
        rows[handed + 1..]
            .iter()
            .any(|t| t.starts_with(&format!("Dropped {} out ", refused.len()))),
        "no drop after the unpin: {rows:?}"
    );
}

// ── What a double-click on a Bench row does to the 3D view ──────────────

/// The similarity the bench fixture's node is drawn under here, so a target
/// read in the node's own coordinates misses where the point is drawn.
fn framing() -> sfmtool_core::Se3Transform {
    sfmtool_core::Se3Transform::new(
        sfmtool_core::RotQuaternion::from_axis_angle(nalgebra::Vector3::new(0.3, -0.7, 0.6), 0.9)
            .unwrap(),
        nalgebra::Vector3::new(4.0, -2.5, 1.25),
        2.0,
    )
}

/// The bench fixture with its point staged and its node drawn under
/// [`framing`], and the label the point took.
fn staged_and_framed() -> (AppState, crate::scene::ReconId, String) {
    let (mut state, id) = crate::bench::tests::state();
    state.set_node_transform(id, framing()).expect("a reframe");
    let label = crate::bench::tests::put_on_bench(&mut state, id);
    (state, id, label)
}

/// A viewer looking at `point` from a few units away, with `point` a little
/// off the middle of the view: inside the middle where a pan alone reaches
/// it, and off the target so that moving onto it is a motion.
fn looking_near(point: nalgebra::Point3<f64>) -> crate::viewer_3d::Viewer3D {
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    viewer.panel_size = [1600, 900];
    viewer.camera.world_up = nalgebra::Vector3::z();
    let eye = point + nalgebra::Vector3::new(0.0, -6.0, 0.5);
    let aim = point + nalgebra::Vector3::new(0.4, 0.0, -0.3);
    viewer.camera.camera = sfmtool_core::Camera::look_at(eye, aim, nalgebra::Vector3::z());
    viewer
}

/// The track's own point on `id`'s bench, in the node's coordinates.
fn bench_position(
    state: &AppState,
    id: crate::scene::ReconId,
    label: &str,
) -> nalgebra::Point3<f64> {
    match &state.bench_track(id, label).expect("on the bench").stage {
        sfmtool_core::bench::Stage::Track(payload) => payload.position.expect("triangulated"),
        sfmtool_core::bench::Stage::Cluster(_) => panic!("{label} is a cluster"),
    }
}

/// A double-click on a staged point's Bench row ends the 3D view where a
/// double-click on that point in the viewport ends it -- the same position,
/// orientation and orbit target -- with the point put through the node's
/// transform, and still focuses the item and raises Track View on it.
#[test]
fn a_double_click_on_a_bench_row_moves_the_view_as_one_on_its_point_does() {
    let (mut state, id, label) = staged_and_framed();
    state.unfocus_bench_item();
    state.hide_panel(crate::dock::Tab::TrackView);
    let point = PointRef::new(id, crate::bench::tests::POINT as usize);
    let Some(crate::scene::WorldPoint::At(drawn)) = crate::scene::world_point(&state.scene, point)
    else {
        panic!("the fixture's point is a place");
    };

    // The viewport's double-click on the point.
    let mut in_viewport = looking_near(drawn);
    let start = in_viewport.camera.camera.clone();
    assert!(in_viewport.move_target_to(drawn, 0.0), "no viewport move");
    in_viewport.finish_transition();

    // The Scene tree's double-click on the point's Bench row.
    let mut from_row = looking_near(drawn);
    let position = state.bench(id).unwrap().entries().len() - 1;
    super::apply_bench_edit(&mut state, &mut from_row, id, position, 0.0);
    from_row.finish_transition();

    let (a, b) = (&in_viewport.camera.camera, &from_row.camera.camera);
    assert!(
        (b.position - start.position).norm() > 1e-3,
        "the view did not move"
    );
    assert!(
        (b.target() - drawn).norm() < 1e-9,
        "target {:?}",
        b.target()
    );
    // With the target, these two are the whole end state: the orbit distance
    // is the target's distance along the view direction.
    assert!(b.orientation.angle_to(&a.orientation) < 1e-9, "turned");
    assert!((b.position - a.position).norm() < 1e-9, "moved elsewhere");

    assert_eq!(state.focused_item_label(id), Some(label.as_str()));
    assert!(state.is_panel_open(crate::dock::Tab::TrackView));
}

/// A double-click on a row that names a point, in the Track Table or the Scene
/// tree, does what one on the point's feature in Image Detail does (G2): the
/// point is selected, its track put on the bench, focused, and Track View
/// raised, and the 3D view ends where a double-click on the point in the
/// viewport ends it. While a camera is held for Move Camera the view stays
/// where it is (G4).
#[test]
fn a_double_click_on_a_point_row_stages_it_and_moves_the_view_onto_it() {
    for from in [crate::dock::Tab::TrackTable, crate::dock::Tab::SceneGraph] {
        let (mut state, id) = crate::bench::tests::state();
        state.set_node_transform(id, framing()).expect("a reframe");
        state.hide_panel(crate::dock::Tab::TrackView);
        let point = PointRef::new(id, crate::bench::tests::POINT as usize);
        let Some(crate::scene::WorldPoint::At(drawn)) =
            crate::scene::world_point(&state.scene, point)
        else {
            panic!("the fixture's point is a place");
        };

        // The viewport's double-click on the point.
        let mut in_viewport = looking_near(drawn);
        let start = in_viewport.camera.camera.clone();
        assert!(in_viewport.move_target_to(drawn, 0.0), "no viewport move");
        in_viewport.finish_transition();

        let mut from_row = looking_near(drawn);
        super::apply_point_open(&mut state, &mut from_row, point, from, 0.0);
        from_row.finish_transition();

        let (a, b) = (&in_viewport.camera.camera, &from_row.camera.camera);
        assert!(
            (b.position - start.position).norm() > 1e-3,
            "{from:?}: the view did not move"
        );
        assert!((b.target() - drawn).norm() < 1e-9, "{from:?}: target");
        assert!(
            b.orientation.angle_to(&a.orientation) < 1e-9,
            "{from:?}: turned"
        );
        assert!(
            (b.position - a.position).norm() < 1e-9,
            "{from:?}: moved elsewhere"
        );

        assert_eq!(state.selected_point, Some(point), "{from:?}");
        let bench = state.bench(id).expect("a bench");
        assert_eq!(bench.entries().len(), 1, "{from:?}: nothing staged");
        let label = bench.entries()[0].label.clone();
        assert_eq!(
            state.focused_item_label(id),
            Some(label.as_str()),
            "{from:?}"
        );
        assert!(
            state.is_panel_open(crate::dock::Tab::TrackView),
            "{from:?}: Track View was not raised"
        );

        // The same double-click with a camera held moves nothing.
        let image = ImageRef::new(id, 0);
        state.select_image(Some(image));
        let mut held = looking_near(drawn);
        held.jump_to_camera_view(image, &state.scene[0])
            .expect("a posed image is looked through");
        crate::camera_lock::enter(&mut held, &mut state).expect("a posed image");
        held.finish_transition();
        let before = held.camera.camera.clone();
        super::apply_point_open(&mut state, &mut held, point, from, 0.0);
        assert!(
            held.transition_end().is_none(),
            "{from:?}: a held camera moved"
        );
        assert_eq!(held.camera.camera.position, before.position, "{from:?}");
        assert_eq!(
            held.camera.camera.orientation, before.orientation,
            "{from:?}"
        );
    }
}

/// The view goes to the bench track's own point, where the bench layer draws
/// its patch, and not to the stored point it came from once a hand edit has
/// moved the two apart.
#[test]
fn a_double_click_on_an_edited_bench_row_goes_to_the_moved_patch() {
    let (mut state, id, label) = staged_and_framed();
    let track = state.bench_track(id, &label).unwrap().clone();
    let site = track.observations[0].site().expect("a sighting");
    let edit = crate::bench::PatchEdit::TranslateToPixel {
        viewpoint: sfmtool_core::bench::Viewpoint::Observation(0),
        pixel: [site[0] + 4.0, site[1] - 3.0],
    };
    assert!(state.edit_bench_patch(id, &label, &edit).unwrap().changed);
    let moved = framing().apply_to_point(&bench_position(&state, id, &label));
    let point = PointRef::new(id, crate::bench::tests::POINT as usize);
    let Some(crate::scene::WorldPoint::At(stored)) = crate::scene::world_point(&state.scene, point)
    else {
        panic!("the fixture's point is a place");
    };
    assert!(
        (moved - stored).norm() > 1e-3,
        "the edit did not move the patch"
    );

    let mut viewer = looking_near(moved);
    let position = state.bench(id).unwrap().entries().len() - 1;
    super::apply_bench_edit(&mut state, &mut viewer, id, position, 0.0);
    viewer.finish_transition();

    assert!((viewer.camera.camera.target() - moved).norm() < 1e-9);
}

/// A cluster-stage item has no place in the world, so a double-click on its
/// row focuses it and leaves the 3D view where it was.
#[test]
fn a_double_click_on_a_cluster_row_leaves_the_view_alone() {
    let (mut state, id) = crate::bench::tests::state();
    let label = state
        .start_bench_cluster(
            ImageRef::new(id, 0),
            &crate::bench::Seed::Pixel {
                pixel: [120.0, 90.0],
                radius_px: Some(6.0),
            },
            None,
        )
        .expect("a pixel on the sensor")
        .label;
    state.unfocus_bench_item();
    let mut viewer = looking_near(nalgebra::Point3::origin());
    let start = viewer.camera.camera.clone();

    super::apply_bench_edit(&mut state, &mut viewer, id, 0, 0.0);
    viewer.finish_transition();

    assert_eq!(
        viewer.camera.camera.position, start.position,
        "the view moved"
    );
    assert_eq!(
        viewer.camera.camera.orientation, start.orientation,
        "the view turned"
    );
    assert_eq!(state.focused_item_label(id), Some(label.as_str()));
}

/// A Scene tree double-click on a distance's row selects the measurement,
/// raises Annotation View, and frames the measurement's finite endpoints
/// keeping the view's orientation, both projecting inside the view; a
/// measurement with no finite endpoint leaves the view where it is.
#[test]
fn opening_a_measurement_raises_its_panel_and_frames_its_finite_endpoints() {
    use crate::annotations::distance::DistanceRef;
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state.hide_panel(crate::dock::Tab::AnnotationView);
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    let orientation = viewer.camera.camera.orientation;
    let measurement = DistanceRef::new(id, 0);
    super::apply_annotation_open(&mut state, &mut viewer, measurement.into(), 0.0);
    assert_eq!(state.selected_distance(), Some(measurement));
    assert!(state.is_panel_open(crate::dock::Tab::AnnotationView));
    let (position, end_orientation, _, camera_view) =
        viewer.transition_end().expect("the view moves");
    assert!(
        end_orientation.angle_to(&orientation) < 1e-12,
        "the view turned"
    );
    assert_eq!(camera_view, None);
    let aspect = 16.0 / 9.0;
    let tan_y = (viewer.camera.vertical_fov(aspect) / 2.0).tan();
    for p in crate::annotations::distance::world_endpoints(&state.scene, measurement) {
        let local = end_orientation * (p - position);
        let depth = -local.z;
        assert!(depth > 0.0);
        let ndc = [
            local.x / (depth * tan_y * aspect),
            local.y / (depth * tan_y),
        ];
        assert!(ndc.iter().all(|a| a.abs() <= 0.5 + 1e-9), "{ndc:?}");
    }

    // Measurement 3's endpoint B is at infinity, so its one finite endpoint is
    // centred at the orbit distance the view had. A measurement past the rows
    // has no endpoint, and the view stays where it is.
    let mut one = crate::viewer_3d::Viewer3D::new();
    let distance = one.camera.camera.target_distance;
    super::apply_annotation_open(&mut state, &mut one, DistanceRef::new(id, 3).into(), 0.0);
    let (_, _, end_distance, _) = one.transition_end().expect("the view centres the endpoint");
    assert_eq!(end_distance, distance);
    let mut still = crate::viewer_3d::Viewer3D::new();
    super::apply_annotation_open(&mut state, &mut still, DistanceRef::new(id, 9).into(), 0.0);
    assert!(
        still.transition_end().is_none(),
        "the view moved for nothing"
    );
}

/// A double-click on a distance's row raises Annotation View beside the
/// Scene tree, never over it (G2, G9): docked behind the tree, the panel stays
/// there while the measurement goes on the bench.
#[test]
fn opening_a_measurement_never_covers_the_scene_tree() {
    use crate::dock::Tab;
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    crate::test_support::dock_behind_the_scene_tree(&mut state, Tab::AnnotationView);
    assert_eq!(state.focused_item(), None);
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    let measurement = crate::annotations::distance::DistanceRef::new(id, 0);
    super::apply_annotation_open(&mut state, &mut viewer, measurement.into(), 0.0);
    assert_eq!(state.focused_distance_label(id), Some("distance #0"));
    assert!(state.panel_is_in_front(Tab::SceneGraph));
    assert!(!state.panel_is_in_front(Tab::AnnotationView));
}

/// A Scene tree double-click on an edge's row puts the edge on the bench,
/// focuses it, selects it, raises Annotation View and moves no view; a put refused while a
/// task holds the node is one failed row and raises nothing.
#[test]
fn opening_an_annotation_puts_it_on_the_bench_and_raises_its_panel() {
    use crate::annotations::EdgeRef;
    use crate::background::{Finished, Operation};
    use crate::dock::Tab;
    let (mut state, id) = crate::annotations::edge::fixture::editable_edged_state();
    state.hide_panel(Tab::AnnotationView);
    assert!(!state.is_panel_open(Tab::AnnotationView));
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    super::apply_annotation_open(&mut state, &mut viewer, EdgeRef::new(id, 1).into(), 0.0);
    assert_eq!(state.focused_edge_label(id), Some("edge #1"));
    assert_eq!(state.selected_edge(), Some(EdgeRef::new(id, 1)));
    assert!(state.panel_is_in_front(Tab::AnnotationView));
    assert!(
        viewer.transition_end().is_none(),
        "no vertex has a position to frame"
    );

    state.hide_panel(Tab::AnnotationView);
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    let rows = state.action_log.entries().count();
    super::apply_annotation_open(&mut state, &mut viewer, EdgeRef::new(id, 0).into(), 0.0);
    assert!(!state.is_panel_open(Tab::AnnotationView));
    assert_eq!(state.bench_edge(id, "edge #0"), None);
    let last = state.action_log.entries().last().expect("a row");
    assert!(state.action_log.entries().count() > rows);
    assert!(last.failed);
    assert_eq!(Some(last.text.clone()), state.busy_refusal(id));
}

/// A double-click on an edge's row frames its vertices that have a position in
/// the 3D view, as a measurement's row frames its finite endpoints: centred on
/// them, with the view's orientation kept.
#[test]
fn opening_an_edge_frames_its_vertices_that_have_a_position() {
    use crate::annotations::EdgeRef;
    let (mut state, id) = crate::annotations::edge::fixture::cliff_state();
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    let orientation = viewer.camera.camera.orientation;
    let edge = EdgeRef::new(id, 0);
    super::apply_annotation_open(&mut state, &mut viewer, edge.into(), 0.0);
    let (position, end_orientation, distance, _) = viewer.transition_end().expect("a move");
    assert!(end_orientation.angle_to(&orientation) < 1e-12);
    let points = crate::annotations::edge::world_vertices(&state.scene, edge);
    assert_eq!(points.len(), 3, "of the four vertices");
    for p in points {
        let local = end_orientation * (p - position);
        assert!(-local.z > 0.0 && local.xy().norm() < distance, "{local:?}");
    }
}

/// A double-click on an edge's row raises Annotation View beside the
/// Scene tree, never over it (G2, G9): docked behind the tree, the panel stays
/// there while the edge goes on the bench.
#[test]
fn opening_an_annotation_never_covers_the_scene_tree() {
    use crate::annotations::EdgeRef;
    use crate::dock::Tab;
    let (mut state, id) = crate::annotations::edge::fixture::editable_edged_state();
    crate::test_support::dock_behind_the_scene_tree(&mut state, Tab::AnnotationView);
    assert_eq!(state.focused_item(), None);
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    super::apply_annotation_open(&mut state, &mut viewer, EdgeRef::new(id, 1).into(), 0.0);
    assert_eq!(state.focused_edge_label(id), Some("edge #1"));
    assert!(state.panel_is_in_front(Tab::SceneGraph));
    assert!(!state.panel_is_in_front(Tab::AnnotationView));
}

/// A `wgpu` device on the noop backend, for the frame's writes into the
/// renderer's buffers.
fn noop_device() -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("noop adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        .expect("noop device")
}

/// The track rays are written into the overlay ribbon store only when their
/// key changes: a frame with the same selected point, version, visibility and
/// transform writes nothing for them. A hidden node's rays are emptied, and
/// come back when it is shown.
#[test]
fn the_track_rays_are_written_only_when_their_key_changes() {
    let (device, queue) = noop_device();
    let (mut state, point) = selected(0);
    let mut renderer = crate::scene_renderer::SceneRenderer::new();
    let mut prev = None;
    let progress = sfmtool_core::progress::Progress::none();
    let mut sync = |state: &mut AppState,
                    renderer: &mut crate::scene_renderer::SceneRenderer,
                    transform_changed: bool| {
        sync_track_rays(
            state,
            renderer,
            &mut prev,
            transform_changed,
            (&device, &queue),
            &progress,
        )
    };

    assert!(sync(&mut state, &mut renderer, false), "the first frame");
    let rays = renderer.track_ray_count();
    assert!(rays > 0, "the fixture draws rays");
    let writes = renderer.track_ray_writes();

    assert!(!sync(&mut state, &mut renderer, false));
    assert_eq!(renderer.track_ray_writes(), writes, "an unchanged key");

    assert!(sync(&mut state, &mut renderer, true), "a moved node");
    assert_eq!(renderer.track_ray_writes(), writes + 1);

    assert_eq!(state.scene[0].id, point.recon);
    state.scene[0].visible = false;
    assert!(sync(&mut state, &mut renderer, false), "a hidden node");
    assert_eq!(renderer.track_ray_count(), 0, "its rays are emptied");

    state.scene[0].visible = true;
    assert!(sync(&mut state, &mut renderer, false), "shown again");
    assert_eq!(renderer.track_ray_count(), rays);
}

/// The track rays of a reconstruction without inline keypoints read the
/// `.sift` files they need themselves, with nothing in the cache before.
#[test]
fn the_track_rays_read_the_sift_files_they_need() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = crate::state::edits::tests::convertible_state(dir.path());
    // Point 8 is seen in images 0 and 1.
    state.select_point(PointRef::new(id, 8));
    assert!(state.sift_cache.is_empty());

    let (device, queue) = noop_device();
    let mut renderer = crate::scene_renderer::SceneRenderer::new();
    sync_track_rays(
        &mut state,
        &mut renderer,
        &mut None,
        false,
        (&device, &queue),
        &sfmtool_core::progress::Progress::none(),
    );
    assert_eq!(renderer.track_ray_count(), 2);
}

// ── A camera-view step lands with its photograph ────────────────────────

/// A frame's camera view as `prepare_uploads` draws it: the step settled,
/// then the background of the image camera view shows, over a node of the
/// demo's 8 images whose photographs are on disk, image `i` 8 + 2i px wide
/// and 4 tall so the texture's size names the image, all but image 5, whose
/// file is missing. Every read waits in `tasks` until the test runs it.
struct CameraViewFrames {
    state: AppState,
    viewer: crate::viewer_3d::Viewer3D,
    renderer: crate::scene_renderer::SceneRenderer,
    gpu: (wgpu::Device, wgpu::Queue),
    tasks: crate::state::TaskQueue,
    ctx: egui::Context,
    id: crate::scene::ReconId,
    _dir: tempfile::TempDir,
}

const MISSING: usize = 5;

impl CameraViewFrames {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut recon = sfmtool_core::SfmrReconstruction::demo(16);
        recon.workspace_dir = dir.path().to_path_buf();
        for (i, image) in recon.image_set.images.iter_mut().enumerate() {
            image.name = format!("{i}.png");
            if i != MISSING {
                image::RgbImage::from_pixel(8 + 2 * i as u32, 4, image::Rgb([i as u8, 0, 0]))
                    .save(dir.path().join(&image.name))
                    .unwrap();
            }
        }
        let mut state = AppState::new();
        let id = state.append_node(crate::scene::SceneNode::demo(recon));
        state.photographs = std::sync::Arc::new(sfmtool_core::camera::PhotographCache::new(
            sfmtool_core::camera::PhotographCacheOptions {
                budget_bytes: 1 << 30,
                ..Default::default()
            },
        ));
        let (requests, tasks) = crate::state::PhotographRequests::queued();
        state.photograph_requests = requests;
        let mut viewer = crate::viewer_3d::Viewer3D::new();
        viewer.panel_size = [64, 64];
        let mut renderer = crate::scene_renderer::SceneRenderer::new();
        renderer.set_size_for_test(64, 64);
        Self {
            state,
            viewer,
            renderer,
            gpu: noop_device(),
            tasks,
            ctx: egui::Context::default(),
            id,
            _dir: dir,
        }
    }

    fn image(&self, index: usize) -> ImageRef {
        ImageRef::new(self.id, index)
    }

    /// One frame's camera view.
    fn frame(&mut self) {
        let (device, queue) = (&self.gpu.0, &self.gpu.1);
        super::settle_camera_view(
            &mut self.viewer,
            &self.state,
            &mut self.renderer,
            (device, queue),
            &self.ctx,
        );
        let Some(image) = self.viewer.camera_view.as_ref().map(|view| view.image) else {
            return;
        };
        let node = self.state.node(image.recon).unwrap();
        let path = crate::state::photograph_path(node.recon(), image.index()).unwrap();
        let source = crate::state::PhotographSource {
            cache: &self.state.photographs,
            requests: &self.state.photograph_requests,
            path: &path,
        };
        let ctx = &self.ctx;
        self.renderer.upload_bg_image(
            device,
            queue,
            node.recon(),
            image,
            || crate::state::display_layout(source, ctx),
            |layout, level| crate::state::display_level(source, layout, level, ctx),
        );
    }

    /// The image whose photograph the background draws, and the texture's
    /// width.
    fn shown(&self) -> Option<(ImageRef, u32)> {
        self.renderer
            .bg_image_shown_for_test()
            .map(|(image, _, (width, _))| (image, width))
    }

    /// Where looking through image `index` puts the viewport camera.
    fn position_of(&self, index: usize) -> nalgebra::Point3<f64> {
        let node = self.state.node(self.id).unwrap();
        crate::viewer_3d::transformed_pose(&node.recon().image_set.images[index], node.transform())
            .1
    }

    /// Look through image `index` and run frames and reads until its
    /// photograph is drawn and `also` holds, at most ten of each.
    fn look_through(&mut self, index: usize, also: impl Fn(&Self) -> bool) {
        let image = self.image(index);
        let node = self.state.node(self.id).unwrap();
        self.viewer.jump_to_camera_view(image, node).unwrap();
        for _ in 0..10 {
            self.frame();
            if self.shown().map(|(shown, _)| shown) == Some(image) && also(self) {
                return;
            }
            self.tasks.run_off_this_thread();
        }
        panic!("image {index}'s photograph was never drawn, or the condition never held");
    }

    /// Step camera view to image `index`, as `,` / `.` and playback do.
    fn step(&mut self, index: usize) {
        let node = self.state.node(self.id).unwrap();
        self.viewer
            .switch_camera_view(ImageRef::new(self.id, index), node)
            .unwrap();
    }

    fn kept_level_of(&self, index: usize) -> bool {
        let node = self.state.node(self.id).unwrap();
        let path = crate::state::photograph_path(node.recon(), index).unwrap();
        self.state
            .photograph_requests
            .kept_levels()
            .iter()
            .any(|(kept, _)| *kept == path)
    }
}

/// A step onto an image whose photograph has not been read leaves the camera
/// and the photograph on the image stepped from, frame after frame, while the
/// header and then the level are read; the frame the level is ready moves the
/// camera onto the image and draws its photograph, both at once.
#[test]
fn a_camera_view_step_lands_with_its_photograph_in_one_frame() {
    let mut frames = CameraViewFrames::new();
    frames.look_through(0, |_| true);
    let from = frames.viewer.camera.camera.position;
    assert_eq!(from, frames.position_of(0));
    assert_eq!(frames.shown(), Some((frames.image(0), 8)));

    // Image 3 is no neighbour of image 0, so nothing has read it ahead.
    frames.step(3);
    let mut waited = 0;
    for _ in 0..10 {
        frames.frame();
        if frames.viewer.switching_to().is_none() {
            break;
        }
        waited += 1;
        assert_eq!(frames.viewer.camera.camera.position, from, "moved early");
        assert_eq!(
            frames.viewer.camera_view.as_ref().map(|view| view.image),
            Some(frames.image(0))
        );
        assert_eq!(frames.shown(), Some((frames.image(0), 8)), "photo changed");
        frames.tasks.run_off_this_thread();
    }
    assert!(waited >= 2, "the header and the level were read: {waited}");
    assert_eq!(frames.viewer.camera.camera.position, frames.position_of(3));
    assert_eq!(
        frames.viewer.camera_view.as_ref().map(|view| view.image),
        Some(frames.image(3))
    );
    assert_eq!(frames.shown(), Some((frames.image(3), 14)));
}

/// With no step waiting, the levels of the images either side of the one
/// shown are read ahead, so a step onto one lands in the first frame with no
/// read, and so does the step back, the level stepped from being kept.
#[test]
fn read_ahead_lands_a_step_and_the_step_back_with_no_read() {
    let mut frames = CameraViewFrames::new();
    frames.look_through(0, |frames| {
        frames.kept_level_of(1) && frames.kept_level_of(7)
    });

    frames.step(1);
    frames.frame();
    assert_eq!(frames.viewer.switching_to(), None, "the step waited");
    assert_eq!(frames.viewer.camera.camera.position, frames.position_of(1));
    assert_eq!(frames.shown(), Some((frames.image(1), 10)));

    // The next frame reads ahead around image 1, which asks nothing for
    // image 0, kept, and the step back lands at once.
    frames.frame();
    frames.step(0);
    frames.frame();
    assert_eq!(frames.viewer.switching_to(), None, "the step back waited");
    assert_eq!(frames.viewer.camera.camera.position, frames.position_of(0));
    assert_eq!(frames.shown(), Some((frames.image(0), 8)));
}

/// A step onto an image whose photograph cannot be read moves the camera as
/// soon as the read says so, and draws no photograph.
#[test]
fn a_camera_view_step_onto_an_unreadable_photograph_lands_with_none() {
    let mut frames = CameraViewFrames::new();
    frames.look_through(0, |_| true);
    frames.step(MISSING);
    frames.frame();
    assert!(
        frames.viewer.switching_to().is_some(),
        "landed before the read"
    );
    frames.tasks.run_off_this_thread();
    frames.frame();
    assert_eq!(frames.viewer.switching_to(), None);
    assert_eq!(
        frames.viewer.camera.camera.position,
        frames.position_of(MISSING)
    );
    assert_eq!(frames.shown(), None);
}

/// Taking the camera in hand while a step waits for its photograph takes the
/// step's camera, the one the selection names: the lock, camera view and the
/// selection all name it, no step waits, the camera is at its stored pose, and
/// the background draws no photograph of another image, then its own once it
/// lands.
#[test]
fn taking_the_camera_in_hand_while_a_step_waits_takes_the_step_s_camera() {
    let mut frames = CameraViewFrames::new();
    frames.look_through(0, |_| true);
    // As `,` / `.` do: the selection moves at once, the view waits.
    let target = frames.image(3);
    frames.state.select_image(Some(target));
    frames.step(3);
    frames.frame();
    assert!(
        frames.viewer.switching_to().is_some(),
        "landed before the read"
    );

    crate::camera_lock::enter(&mut frames.viewer, &mut frames.state)
        .expect("the camera is taken in hand");
    let names_the_target = |frames: &CameraViewFrames| {
        let lock = frames.viewer.camera_lock.as_ref().expect("still held");
        assert_eq!(lock.image, target, "the lock took another camera");
        assert_eq!(
            frames.viewer.camera_view.as_ref().map(|view| view.image),
            Some(target),
            "camera view is not on the camera held"
        );
        assert_eq!(frames.state.selected_image, Some(target));
        assert_eq!(frames.viewer.switching_to(), None, "a step still waits");
        assert_eq!(frames.viewer.camera.camera.position, frames.position_of(3));
    };
    // Checked after each frame's uploads, which is what that frame draws.
    let draws_no_other_photograph = |frames: &CameraViewFrames| {
        if let Some((image, _)) = frames.shown() {
            assert_eq!(image, target, "another image's photograph is drawn");
        }
    };
    names_the_target(&frames);
    frames.frame();
    names_the_target(&frames);
    draws_no_other_photograph(&frames);
    assert_eq!(frames.shown(), None, "drawn before its photograph landed");
    for _ in 0..4 {
        frames.tasks.run_off_this_thread();
        frames.frame();
        names_the_target(&frames);
        draws_no_other_photograph(&frames);
    }
    assert_eq!(
        frames.shown(),
        Some((target, 14)),
        "its photograph never landed"
    );
}

/// Run frames and reads while the ease in flight is held, at most ten of
/// each, until image `index`'s level is kept, then land the ease and check
/// that the frame it lands in draws the photograph with no read.
fn ease_lands_on_a_kept_level(frames: &mut CameraViewFrames, index: usize, width: u32) {
    let image = frames.image(index);
    assert!(frames.viewer.in_transition(), "no ease was started");
    assert!(frames.viewer.camera_view.is_none(), "camera view kept");
    for _ in 0..10 {
        frames.frame();
        if frames.kept_level_of(index) {
            break;
        }
        frames.tasks.run_off_this_thread();
    }
    assert!(frames.kept_level_of(index), "the level was not read ahead");
    assert!(frames.viewer.in_transition(), "the ease landed early");
    frames.viewer.finish_transition();
    frames.frame();
    assert_eq!(
        frames.viewer.camera_view.as_ref().map(|view| view.image),
        Some(image)
    );
    assert_eq!(frames.shown(), Some((image, width)), "the landing waited");
}

/// An eased entry into camera view, which drops camera view until it lands,
/// reads ahead the level of the image it lands on, so the frame it lands in
/// draws that image's photograph.
#[test]
fn an_eased_entry_reads_ahead_the_photograph_it_lands_on() {
    let mut frames = CameraViewFrames::new();
    let image = frames.image(3);
    let node = frames.state.node(frames.id).unwrap();
    let mut log = crate::action_log::ActionLog::default();
    frames.viewer.enter_camera_view(image, node, 0.0, &mut log);
    ease_lands_on_a_kept_level(&mut frames, 3, 14);
}

/// So does an eased switch from one camera to another, a double-click in
/// camera view, to an image no read ahead around the one shown asked for.
#[test]
fn an_eased_switch_reads_ahead_the_photograph_it_lands_on() {
    let mut frames = CameraViewFrames::new();
    frames.look_through(0, |_| true);
    let image = frames.image(4);
    let node = frames.state.node(frames.id).unwrap();
    let mut log = crate::action_log::ActionLog::default();
    frames
        .viewer
        .animated_switch_camera_view(image, node, 0.0, &mut log);
    assert!(
        !frames.kept_level_of(4),
        "image 4 was read before the switch"
    );
    ease_lands_on_a_kept_level(&mut frames, 4, 16);
}
