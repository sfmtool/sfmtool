// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless tests for the viewport's context menu and for the bench
//! figure's handles.
//!
//! egui needs no GPU to lay out a frame, so these drive the real thing:
//! `Viewer3D::show` through `Context::run_ui`, with the pick the GPU would have
//! reported handed in as the parameter `dock.rs` hands it in as, and read back
//! after the frame at the pixel the viewport asked for, as
//! `App::process_pick_readback` hands it back. What they
//! assert is what the viewport *decides* -- whether the menu opened and on
//! which point, which handle a press took and what the release asked for --
//! rather than anything about pixels.
//!
//! egui resolves clicks against the widget rects registered on the *previous*
//! pass, so every gesture here is several frames and only the state the last
//! one left behind is trusted. The handle gestures aim at the figure the last
//! frame built, projected back through the camera it was drawn with, which is
//! the very picture a person would have pressed on.

use eframe::egui;
use nalgebra::{Point3, Vector3};
use sfmtool_core::bench::{EditableTrack, Stage};
use sfmtool_core::patch::cloud::OrientedPatch;
use sfmtool_core::{Camera, SfmrReconstruction};

use super::bench_track::{self, BenchGesture, HANDLE_HIT_RADIUS};
use super::{
    MenuTarget, Viewer3D, ALIGN_NORMAL_TO_Z_LABEL, EDIT_ON_BENCH_LABEL, RETRIANGULATE_POINT_LABEL,
    SET_TO_ORIGIN_LABEL, TRANSLATE_TO_ORIGIN_LABEL, TRANSLATE_TO_XY_PLANE_LABEL,
};
use crate::annotations::distance::PointSpot;
use crate::bench::annotation::distance::NEW_MEASUREMENT_HERE_LABEL;
use crate::bench::geometry::{self, PatchEdit};
use crate::image_menu::ImageMenuAction;
use crate::platform::ScrollInput;
use crate::save_patch::SAVE_PATCH_LABEL;
use crate::scene::{ImageRef, PointRef, ReconId, SceneNode};
use crate::scene_renderer::PickTarget;
use crate::state::edits::PointGesture;
use crate::state::AppState;

const VIEWPORT: egui::Vec2 = egui::vec2(1200.0, 800.0);
/// Well inside the viewport, and far from the HUD's top-right corner.
const OVER_A_POINT: egui::Pos2 = egui::pos2(400.0, 500.0);

fn demo_state() -> AppState {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(64)));
    state
}

/// The point the pick reports under the cursor for these tests.
fn picked(state: &AppState) -> PointRef {
    PointRef::new(state.selected_recon.expect("a selected reconstruction"), 7)
}

/// One frame of `Viewer3D::show`, wired the way `dock.rs` wires it.
fn run_frame(
    viewer: &mut Viewer3D,
    ctx: &egui::Context,
    state: &mut AppState,
    events: Vec<egui::Event>,
    pointer: egui::Pos2,
    pick: Option<PickTarget>,
    busy: Option<&str>,
) {
    let mut nowhere = egui::Rect::NOTHING;
    run_bench_frame(
        viewer,
        ctx,
        state,
        events,
        pointer,
        pick,
        busy,
        None,
        &mut nowhere,
    );
}

/// One frame with the node's bench handed in as well, and the rect the viewport
/// occupied reported back.
///
/// The rect is what a test projects the figure through to aim at a handle: the
/// viewport takes `ui.available_size()` at the cursor, so this is the very rect
/// `show` allocated.
#[allow(clippy::too_many_arguments)]
fn run_bench_frame(
    viewer: &mut Viewer3D,
    ctx: &egui::Context,
    state: &mut AppState,
    events: Vec<egui::Event>,
    pointer: egui::Pos2,
    pick: Option<PickTarget>,
    busy: Option<&str>,
    bench: Option<(&EditableTrack, Option<usize>, bool)>,
    rect: &mut egui::Rect,
) -> Frame {
    run_reading_frame(
        viewer,
        ctx,
        state,
        events,
        pointer,
        pick,
        &|_| Some(pick),
        busy,
        bench,
        rect,
    )
}

/// One frame with the GPU's 5×5 read modelled as the app runs it: copied
/// before the pass at the pixel [`Viewer3D::readback_pixel`] named, and read
/// after it, reporting what `read` says is at that pixel, or nothing for a
/// read that has not arrived. `pick` is the hover pick of an earlier frame,
/// handed to the panel as `dock.rs` hands it.
#[allow(clippy::too_many_arguments)]
fn run_reading_frame(
    viewer: &mut Viewer3D,
    ctx: &egui::Context,
    state: &mut AppState,
    events: Vec<egui::Event>,
    pointer: egui::Pos2,
    pick: Option<PickTarget>,
    read: &dyn Fn([u32; 2]) -> Option<Option<PickTarget>>,
    busy: Option<&str>,
    bench: Option<(&EditableTrack, Option<usize>, bool)>,
    rect: &mut egui::Rect,
) -> Frame {
    let copied = viewer.readback_pixel();
    // The image menu a frustum's right-click opens, set as `dock.rs` sets it.
    viewer.image_menu = viewer.image_menu_node().and_then(|id| state.image_menu(id));
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), VIEWPORT)),
        events,
        ..Default::default()
    };
    // `platform::pointer_in_rect` does not read egui's pointer, so the test has
    // to place it where the window would have.
    crate::platform::set_test_pointer_pos(Some(pointer));
    let mut output = ctx.run_ui(input, |ui| {
        let scroll_input = ScrollInput::from_ctx(ui.ctx(), false);
        egui::CentralPanel::default().show(ui, |ui| {
            let node = &state.scene[0];
            *rect = ui.available_rect_before_wrap();
            let bench = bench.map(|(track, selected, busy)| bench_track::BenchTrack {
                node: node.id,
                track,
                edited: node.edited(),
                transform: node.transform(),
                selected,
                busy,
            });
            viewer.show(
                ui,
                node,
                &state.scene,
                state.solo,
                None,
                state.selected_image,
                state.show_grid,
                state.length_scale,
                None,
                &[],
                &scroll_input,
                state.show_controls_help,
                state.show_fps,
                state.show_target_indicator,
                None,
                None,
                pick,
                busy,
                bench,
                &mut state.action_log,
            );
        });
    });
    output.textures_delta.clear();
    if let Some(pixel) = copied {
        if let Some(reported) = read(pixel) {
            viewer.pick_read(pixel, reported);
        }
    }
    Frame {
        cursor: output.platform_output.cursor_icon,
        texts: crate::test_support::output_texts(&output),
    }
}

/// What one frame of the viewport asked for and painted.
struct Frame {
    /// The cursor it asked for.
    cursor: egui::CursorIcon,
    /// Every string it painted.
    texts: Vec<String>,
}

/// Move the pointer there and settle, so the viewport's own rect is registered.
fn settled() -> (Viewer3D, egui::Context, AppState) {
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();
    let mut state = demo_state();
    for _ in 0..2 {
        run_frame(
            &mut viewer,
            &ctx,
            &mut state,
            vec![egui::Event::PointerMoved(OVER_A_POINT)],
            OVER_A_POINT,
            None,
            None,
        );
    }
    viewer.point_menu = None;
    (viewer, ctx, state)
}

/// One secondary button event.
fn secondary(pos: egui::Pos2, pressed: bool) -> egui::Event {
    egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Secondary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    }
}

/// Press and release the right button at one place: a click, then two frames
/// with the pointer still. The menu opens on the first of them, once the pick
/// at the click's pixel is read, and egui lays a popup out unseen on the frame
/// it opens, so its entries take a press from the second.
fn right_click(
    viewer: &mut Viewer3D,
    ctx: &egui::Context,
    state: &mut AppState,
    pick: Option<PickTarget>,
    busy: Option<&str>,
) {
    for events in [
        vec![egui::Event::PointerMoved(OVER_A_POINT)],
        vec![secondary(OVER_A_POINT, true)],
        vec![secondary(OVER_A_POINT, false)],
        Vec::new(),
        Vec::new(),
    ] {
        run_frame(viewer, ctx, state, events, OVER_A_POINT, pick, busy);
    }
}

/// Click the menu entry `label`, which has to be on screen already.
fn click_entry(
    viewer: &mut Viewer3D,
    ctx: &egui::Context,
    state: &mut AppState,
    pick: Option<PickTarget>,
    busy: Option<&str>,
    label: &str,
) {
    let rect = viewer
        .menu_entry_rects
        .iter()
        .find(|(text, _)| *text == label)
        .map(|(_, rect)| *rect)
        .unwrap_or_else(|| panic!("the menu offered no {label}"));
    let at = rect.center();
    for events in [
        vec![egui::Event::PointerMoved(at)],
        vec![egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        vec![egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
    ] {
        run_frame(viewer, ctx, state, events, at, pick, busy);
    }
}

/// Choose `entry` of the point menu's `Retriangulate Point ▸`: open the
/// submenu with a click on its item, let a frame lay its entries out, and
/// click the entry.
fn choose_retriangulate(
    viewer: &mut Viewer3D,
    ctx: &egui::Context,
    state: &mut AppState,
    pick: Option<PickTarget>,
    entry: &str,
) {
    click_entry(viewer, ctx, state, pick, None, RETRIANGULATE_POINT_LABEL);
    assert_eq!(viewer.point_menu, None, "opening the submenu ran a fit");
    let at = viewer
        .menu_entry_rects
        .iter()
        .find(|(text, _)| *text == RETRIANGULATE_POINT_LABEL)
        .map(|(_, rect)| rect.center())
        .expect("the submenu's item");
    run_frame(viewer, ctx, state, Vec::new(), at, pick, None);
    click_entry(viewer, ctx, state, pick, None, entry);
}

#[test]
fn a_right_click_on_a_point_opens_its_menu_and_names_the_point() {
    let (mut viewer, ctx, mut state) = settled();
    let point = picked(&state);
    right_click(
        &mut viewer,
        &ctx,
        &mut state,
        Some(PickTarget::Point(point)),
        None,
    );
    assert_eq!(
        viewer.menu_target,
        Some(MenuTarget::Point(PointSpot::centre(point)))
    );
    // Opening the menu asks the app for nothing: a right-click selects
    // nothing (G3).
    assert_eq!(viewer.point_menu, None);
    let offered: Vec<&str> = viewer
        .menu_entry_rects
        .iter()
        .map(|(text, _)| *text)
        .collect();
    assert_eq!(
        offered,
        [
            EDIT_ON_BENCH_LABEL,
            RETRIANGULATE_POINT_LABEL,
            NEW_MEASUREMENT_HERE_LABEL,
            SAVE_PATCH_LABEL,
        ]
    );
}

/// A right-click on a point selects nothing (G3): the selected point and the
/// focused bench track stay as they were, once the panel's gestures are applied
/// as `app.rs` applies them. While the menu is open its point is the one the
/// scene pass draws with the hover highlight, and once the menu closes it is
/// not.
#[test]
fn a_right_click_on_a_point_selects_nothing_and_marks_the_point_while_its_menu_is_open() {
    let mut state = demo_state();
    let id = state.selected_recon.expect("a selected reconstruction");
    let focused = PointRef::new(id, 3);
    state
        .put_point_on_bench(focused, None)
        .expect("a live point");
    let (mut viewer, ctx, mut state) = settled_over(state);
    let selected = state.selected_point;
    let actions = state.action_log.len();
    assert_eq!(state.focused_origin(), Some(focused));
    let point = picked(&state);
    assert_ne!(Some(point), selected);
    let pick = Some(PickTarget::Point(point));

    right_click(&mut viewer, &ctx, &mut state, pick, None);
    assert_eq!(offered(&viewer).first(), Some(&EDIT_ON_BENCH_LABEL));
    if let Some(request) = viewer.point_menu.take() {
        state.apply_point_gesture(request, crate::dock::Tab::Viewer3D);
    }
    assert_eq!(state.selected_point, selected, "the right-click selected");
    assert_eq!(
        state.focused_origin(),
        Some(focused),
        "the track left focus"
    );
    assert_eq!(
        state.action_log.len(),
        actions,
        "the right-click wrote a row"
    );
    assert_eq!(viewer.menu_point(), Some(point));
    assert_eq!(viewer.hover_highlight(None, selected), Some(point));

    // Escape closes the menu, and the point is drawn as nothing special.
    let escape = egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    for events in [vec![escape], Vec::new()] {
        run_frame(
            &mut viewer,
            &ctx,
            &mut state,
            events,
            OVER_A_POINT,
            pick,
            None,
        );
    }
    assert!(offered(&viewer).is_empty(), "the menu is still open");
    assert_eq!(viewer.menu_point(), None);
    assert_eq!(viewer.hover_highlight(None, selected), None);
}

/// The hover label names what is under the pointer only while the pointer is
/// over the viewport. The read-back runs only then, so once the pointer has
/// left the window the pick the renderer last read is stale, and it is handed
/// in still, as `dock.rs` hands it in.
#[test]
fn the_hover_label_goes_when_the_pointer_leaves_the_window() {
    let (mut viewer, ctx, mut state) = settled();
    let pick = Some(PickTarget::Point(picked(&state)));
    let mut nowhere = egui::Rect::NOTHING;
    let label = |texts: &[String]| texts.iter().any(|text| text.starts_with("Point3D #7"));
    let over = run_bench_frame(
        &mut viewer,
        &ctx,
        &mut state,
        vec![egui::Event::PointerMoved(OVER_A_POINT)],
        OVER_A_POINT,
        pick,
        None,
        None,
        &mut nowhere,
    );
    assert!(label(&over.texts), "no hover label: {:?}", over.texts);

    let off = egui::pos2(-1.0, -1.0);
    for events in [vec![egui::Event::PointerGone], Vec::new()] {
        let gone = run_bench_frame(
            &mut viewer,
            &ctx,
            &mut state,
            events,
            off,
            pick,
            None,
            None,
            &mut nowhere,
        );
        assert!(!label(&gone.texts), "a stale hover label: {:?}", gone.texts);
    }
    assert_eq!(viewer.hover_pixel, None);
}

#[test]
fn a_right_click_on_nothing_opens_no_menu() {
    let (mut viewer, ctx, mut state) = settled();
    right_click(&mut viewer, &ctx, &mut state, None, None);
    assert_eq!(viewer.menu_target, None);
    assert_eq!(viewer.point_menu, None);
    assert!(viewer.menu_entry_rects.is_empty());
}

#[test]
fn a_right_drag_is_the_zoom_and_puts_no_menu_up() {
    let (mut viewer, ctx, mut state) = settled();
    let point = picked(&state);
    let pick = Some(PickTarget::Point(point));
    // Press here, release well past egui's own click threshold: a drag, which
    // is the viewport's zoom, and never a menu.
    let away = OVER_A_POINT + egui::vec2(0.0, 80.0);
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        vec![secondary(OVER_A_POINT, true)],
        OVER_A_POINT,
        pick,
        None,
    );
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        vec![egui::Event::PointerMoved(away)],
        away,
        pick,
        None,
    );
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        vec![secondary(away, false)],
        away,
        pick,
        None,
    );
    run_frame(&mut viewer, &ctx, &mut state, Vec::new(), away, pick, None);
    assert_eq!(viewer.menu_target, None);
    assert_eq!(viewer.point_menu, None);
}

/// A right press that moves less than egui's click threshold before it is
/// released is a right-click: it opens the point's menu and leaves the camera
/// where it was, since only a drag past the threshold is the zoom (G3).
#[test]
fn a_right_click_that_moves_a_little_opens_the_menu_and_leaves_the_camera() {
    let (mut viewer, ctx, mut state) = settled();
    let point = picked(&state);
    let pick = Some(PickTarget::Point(point));
    let (position, target) = (viewer.camera.position(), viewer.camera.target());
    // Two pixels down and then two more: under egui's 6-point threshold at
    // every frame, as a hand that shakes while it clicks moves.
    let steps = [
        OVER_A_POINT + egui::vec2(0.0, 2.0),
        OVER_A_POINT + egui::vec2(0.0, 4.0),
    ];
    let release = steps[1];
    let mut frames = vec![(vec![secondary(OVER_A_POINT, true)], OVER_A_POINT)];
    frames.extend(steps.map(|at| (vec![egui::Event::PointerMoved(at)], at)));
    frames.push((vec![secondary(release, false)], release));
    frames.extend([(Vec::new(), release), (Vec::new(), release)]);
    for (events, at) in frames {
        run_frame(&mut viewer, &ctx, &mut state, events, at, pick, None);
    }
    assert_eq!(viewer.camera.position(), position);
    assert_eq!(viewer.camera.target(), target);
    assert_eq!(
        viewer.menu_target,
        Some(MenuTarget::Point(PointSpot::centre(point)))
    );
}

/// A drag waits for egui to rule a click out before it moves the camera, and
/// then catches up: a drag of 44 points that crosses the threshold on its way
/// orbits as far as one 44-point step would, not 44 less the motion made
/// under the threshold.
#[test]
fn a_drag_orbits_by_the_whole_motion_including_what_the_click_threshold_held_back() {
    let (mut viewer, ctx, mut state) = settled();
    let primary = |pos: egui::Pos2, pressed: bool| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    let release = OVER_A_POINT + egui::vec2(44.0, 0.0);
    let mut frames = vec![(vec![primary(OVER_A_POINT, true)], OVER_A_POINT)];
    for x in [2.0, 4.0, 24.0, 44.0] {
        let at = OVER_A_POINT + egui::vec2(x, 0.0);
        frames.push((vec![egui::Event::PointerMoved(at)], at));
    }
    frames.push((vec![primary(release, false)], release));
    for (events, at) in frames {
        run_frame(&mut viewer, &ctx, &mut state, events, at, None, None);
    }

    let (mut expected, _, _) = settled();
    expected.camera.orbit(44.0, 0.0);
    let off = (viewer.camera.position() - expected.camera.position()).norm();
    assert!(
        off < 1e-9,
        "the drag orbited to {:?}, a 44-point orbit to {:?}",
        viewer.camera.position(),
        expected.camera.position(),
    );
}

/// Move to `at` and right-click there in one frame, as a quick hand or an
/// agent's `click` can, then draw `settle` more frames with the pointer still.
///
/// The hover pick handed to the panel stays `hovered` throughout: the read of
/// an earlier frame, taken where the pointer was before the move. `read` is
/// what the GPU reports on each frame, given whether the viewport had it
/// copied at the click's pixel, or `None` on a frame whose read has not
/// arrived. Returns the menu target and the point gesture after each frame,
/// the click's first.
fn move_and_right_click(
    viewer: &mut Viewer3D,
    ctx: &egui::Context,
    state: &mut AppState,
    at: egui::Pos2,
    hovered: Option<PickTarget>,
    read: &dyn Fn(usize, bool) -> Option<Option<PickTarget>>,
    settle: usize,
) -> Vec<(Option<MenuTarget>, Option<PointGesture>)> {
    // A frame with nothing new, for the rect the viewport occupies, which is
    // what says which pixel of the pick buffer is under the click.
    let mut rect = egui::Rect::NOTHING;
    let before = viewer.hover_pixel;
    run_reading_frame(
        viewer,
        ctx,
        state,
        Vec::new(),
        OVER_A_POINT,
        hovered,
        &|_| Some(hovered),
        None,
        None,
        &mut rect,
    );
    assert_eq!(
        viewer.hover_pixel, before,
        "the pointer moved before the click"
    );
    let clicked = super::texture_pixel(at, rect, ctx.pixels_per_point());
    let mut seen = Vec::new();
    for frame in 0..=settle {
        let events = if frame == 0 {
            vec![
                egui::Event::PointerMoved(at),
                secondary(at, true),
                secondary(at, false),
            ]
        } else {
            Vec::new()
        };
        run_reading_frame(
            viewer,
            ctx,
            state,
            events,
            at,
            hovered,
            &|pixel| read(frame, pixel == clicked),
            None,
            None,
            &mut rect,
        );
        seen.push((viewer.menu_target, viewer.point_menu));
    }
    seen
}

/// A right-click made in the same frame as the move onto its point names that
/// point, not the one the hover pick still reports from the old place, and
/// the menu opens on it once the read at the click's pixel arrives. Nothing
/// opens before then.
#[test]
fn a_right_click_straight_after_a_move_opens_the_menu_on_the_point_under_the_click() {
    let (mut viewer, ctx, mut state) = settled();
    let node = state.selected_recon.expect("a selected reconstruction");
    let (old, new) = (PointRef::new(node, 7), PointRef::new(node, 8));
    let at = OVER_A_POINT + egui::vec2(150.0, -90.0);
    // The read still copied at the old place reports the old point; the one
    // copied at the click's pixel, the new one.
    let read =
        |_: usize, at_click: bool| Some(Some(PickTarget::Point(if at_click { new } else { old })));
    let seen = move_and_right_click(
        &mut viewer,
        &ctx,
        &mut state,
        at,
        Some(PickTarget::Point(old)),
        &read,
        3,
    );
    assert_eq!(
        seen[0],
        (None, None),
        "the menu opened on the click's frame, before its pick was read"
    );
    let opened = Some(MenuTarget::Point(PointSpot::centre(new)));
    assert_eq!(seen[2], (opened, None));
    assert_eq!(seen[3].0, opened);
    assert_eq!(
        offered(&viewer),
        [
            EDIT_ON_BENCH_LABEL,
            RETRIANGULATE_POINT_LABEL,
            NEW_MEASUREMENT_HERE_LABEL,
            SAVE_PATCH_LABEL,
        ]
    );
}

/// The read the click waits on can take more than a frame to come back; the
/// menu waits for it and then opens.
#[test]
fn a_right_click_waits_for_a_slow_read_and_then_opens_the_menu() {
    let (mut viewer, ctx, mut state) = settled();
    let point = picked(&state);
    // Nothing comes back for the first three frames.
    let read = |frame: usize, at_click: bool| {
        (frame >= 3 && at_click).then_some(Some(PickTarget::Point(point)))
    };
    let seen = move_and_right_click(&mut viewer, &ctx, &mut state, OVER_A_POINT, None, &read, 5);
    assert!(
        seen[..4].iter().all(|(target, _)| target.is_none()),
        "the menu opened before its read: {seen:?}"
    );
    let opened = Some(MenuTarget::Point(PointSpot::centre(point)));
    assert_eq!(seen[4], (opened, None));
    assert_eq!(seen[5].0, opened);
    assert!(!viewer.awaits_menu_pick());
}

/// A right-click on empty space opens no menu, though the hover pick, read at
/// the place the pointer came from, still names a point.
#[test]
fn a_right_click_on_empty_space_opens_no_menu_though_a_point_was_hovered() {
    let (mut viewer, ctx, mut state) = settled();
    let hovered = picked(&state);
    let at = OVER_A_POINT + egui::vec2(-200.0, 120.0);
    let read = |_: usize, at_click: bool| Some((!at_click).then_some(PickTarget::Point(hovered)));
    let seen = move_and_right_click(
        &mut viewer,
        &ctx,
        &mut state,
        at,
        Some(PickTarget::Point(hovered)),
        &read,
        3,
    );
    assert!(
        seen.iter().all(|seen| *seen == (None, None)),
        "a menu opened over empty space: {seen:?}"
    );
    assert!(viewer.menu_entry_rects.is_empty());
    assert!(!viewer.awaits_menu_pick());
}

#[test]
fn choosing_edit_on_bench_reports_the_point_the_menu_opened_on() {
    let (mut viewer, ctx, mut state) = settled();
    let point = picked(&state);
    let pick = Some(PickTarget::Point(point));
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        None,
        EDIT_ON_BENCH_LABEL,
    );
    assert_eq!(viewer.point_menu, Some(PointGesture::EditOnBench(point)));
}

/// A right-click on a frustum opens the image menu, the one a Scene tree image
/// row and an Image Browser thumbnail open, with all its entries, and selects
/// nothing (G3, G8).
#[test]
fn a_right_click_on_a_frustum_opens_the_image_menu_and_selects_nothing() {
    let (mut viewer, ctx, mut state) = settled();
    let image = ImageRef::new(state.selected_recon.expect("a node"), 2);
    right_click(
        &mut viewer,
        &ctx,
        &mut state,
        Some(PickTarget::Image(image)),
        None,
    );
    assert_eq!(viewer.menu_target, Some(MenuTarget::Image(image)));
    assert_eq!(viewer.point_menu, None, "the right-click asked to select");
    let entries: Vec<&str> = crate::image_menu::ENTRIES
        .iter()
        .map(|(_, label)| *label)
        .collect();
    assert_eq!(offered(&viewer), entries);
}

/// An entry chosen on a frustum's image menu reports that image and that
/// entry, for the dock to carry out through the path the other three places
/// take.
#[test]
fn choosing_an_image_menu_entry_reports_the_image_the_menu_opened_on() {
    let (mut viewer, ctx, mut state) = settled();
    let image = ImageRef::new(state.selected_recon.expect("a node"), 2);
    let pick = Some(PickTarget::Image(image));
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    assert_eq!(viewer.image_menu_action, None);
    let move_camera = crate::image_menu::ENTRIES[2].1;
    click_entry(&mut viewer, &ctx, &mut state, pick, None, move_camera);
    assert_eq!(
        viewer.image_menu_action,
        Some((image, ImageMenuAction::MoveCamera))
    );
}

/// `Retriangulate Point ▸` opens on `All Observations` and `Consensus`, and
/// each reports the point the menu was opened on with its own fit.
#[test]
fn choosing_retriangulate_reports_the_point_the_menu_opened_on() {
    use crate::state::edits::{RetriangulateFit, ALL_OBSERVATIONS_LABEL, CONSENSUS_LABEL};
    let (mut viewer, ctx, mut state) = settled();
    let point = picked(&state);
    let pick = Some(PickTarget::Point(point));
    for (entry, fit) in [
        (ALL_OBSERVATIONS_LABEL, RetriangulateFit::AllObservations),
        (CONSENSUS_LABEL, RetriangulateFit::CONSENSUS),
    ] {
        right_click(&mut viewer, &ctx, &mut state, pick, None);
        viewer.point_menu = None;
        choose_retriangulate(&mut viewer, &ctx, &mut state, pick, entry);
        assert_eq!(
            viewer.point_menu,
            Some(PointGesture::Retriangulate(point, fit)),
            "{entry}"
        );
    }
}

/// The viewport's half of the double-click: the click is recorded with the
/// flag that says it was one, and the pick that decides what it lands on
/// arrives a frame later through the GPU readback. `app.rs` resolves the two
/// together (`apply_point_click`), which is where Edit on Bench is asked for.
#[test]
fn a_double_click_is_recorded_on_the_pending_click() {
    let (mut viewer, ctx, mut state) = settled();

    primary_clicks(&mut viewer, &ctx, &mut state, 1);
    assert!(viewer.pending_click.is_some(), "the click was not recorded");
    assert!(!viewer.pending_click_is_double, "one click read as two");

    // Taken the way the readback takes it, so the second gesture is recorded
    // into an empty slot exactly as it is in the viewer.
    viewer.pending_click = None;
    primary_clicks(&mut viewer, &ctx, &mut state, 2);
    assert!(viewer.pending_click.is_some(), "the click was not recorded");
    assert!(viewer.pending_click_is_double, "two clicks read as one");
}

/// What `app.rs` does to the viewport after a double-click on a point: pan so
/// the target lands on it. The orientation is kept, the camera moves only
/// across the view direction, and the orbit distance becomes the point's depth.
#[test]
fn moving_the_target_to_a_point_pans_across_the_view_direction() {
    let mut viewer = Viewer3D::new();
    let eye = Point3::new(0.0, -10.0, 0.0);
    viewer.camera.world_up = Vector3::z();
    viewer.camera.camera = Camera::look_at(eye, Point3::origin(), Vector3::z());
    let orientation = viewer.camera.camera.orientation;
    let point = Point3::new(2.0, -4.0, 1.5);

    assert!(
        viewer.move_target_to(point, 0.0),
        "no transition was started"
    );
    let transition = viewer
        .target_transition
        .as_ref()
        .expect("a transition in flight");
    assert!(transition.end_orientation.angle_to(&orientation) < 1e-12);
    assert!((transition.end_distance - 6.0).abs() < 1e-12);
    assert!((transition.end_position - Point3::new(2.0, -10.0, 1.5)).norm() < 1e-12);
    // The end state's target is the point itself.
    let mut end = viewer.camera.camera.clone();
    end.position = transition.end_position;
    end.orientation = transition.end_orientation;
    end.target_distance = transition.end_distance;
    assert!((end.target() - point).norm() < 1e-12);
}

/// A point behind the camera is not on the view axis after any pan, so the
/// viewport is left where it is.
#[test]
fn moving_the_target_to_a_point_behind_the_camera_does_nothing() {
    let mut viewer = Viewer3D::new();
    viewer.camera.world_up = Vector3::z();
    viewer.camera.camera =
        Camera::look_at(Point3::new(0.0, -10.0, 0.0), Point3::origin(), Vector3::z());

    assert!(!viewer.move_target_to(Point3::new(1.0, -12.0, 0.0), 0.0));
    assert!(viewer.target_transition.is_none());
}

/// A viewer 10 units down −Y from the origin, looking at it with Z up, in a
/// 16:9 viewport, and the world point at `ndc` in that viewport at `depth`.
fn looking_along_y(ndc: [f64; 2], depth: f64) -> (Viewer3D, Point3<f64>) {
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1600, 900];
    let aspect = 1600.0 / 900.0;
    let eye = Point3::new(0.0, -10.0, 0.0);
    viewer.camera.world_up = Vector3::z();
    viewer.camera.camera = Camera::look_at(eye, Point3::origin(), Vector3::z());
    let tan_y = (viewer.camera.vertical_fov(aspect) / 2.0).tan();
    let point = eye
        + Vector3::y() * depth
        + Vector3::x() * (ndc[0] * depth * tan_y * aspect)
        + Vector3::z() * (ndc[1] * depth * tan_y);
    (viewer, point)
}

/// The end state of the transition in flight: where the point lands in the
/// viewport under it, and its target.
fn landing(viewer: &mut Viewer3D, point: Point3<f64>) -> ([f64; 2], Point3<f64>) {
    let transition = viewer
        .target_transition
        .take()
        .expect("a transition in flight");
    viewer.camera.camera.position = transition.end_position;
    viewer.camera.camera.orientation = transition.end_orientation;
    viewer.camera.camera.target_distance = transition.end_distance;
    viewer.camera.world_up = transition.end_world_up;
    let ndc = viewer
        .viewport_ndc(
            transition.end_orientation,
            point - transition.end_position,
            1600.0 / 900.0,
        )
        .expect("the point is in front of the end state");
    (ndc, viewer.camera.camera.target())
}

/// Image Detail's double-click on a feature whose point is already inside the
/// middle 2/3 of the viewport moves as the viewport's own double-click does:
/// a pan, with no turn.
#[test]
fn a_point_in_the_middle_two_thirds_is_panned_to_without_turning() {
    let (mut viewer, point) = looking_along_y([0.6, -0.6], 8.0);
    let orientation = viewer.camera.camera.orientation;

    assert!(viewer.turn_and_move_target_to(point, 0.0));
    let transition = viewer.target_transition.as_ref().unwrap();
    assert!(transition.end_orientation.angle_to(&orientation) < 1e-12);
    let (ndc, target) = landing(&mut viewer, point);
    assert!(
        ndc[0].abs() < 1e-9 && ndc[1].abs() < 1e-9,
        "landed at {ndc:?}"
    );
    assert!((target - point).norm() < 1e-9);
}

/// A point outside the middle 2/3 turns the camera first, as little as brings
/// it inside the middle 1/2, and then pans onto it. The turn is judged from
/// the camera's position before the pan, where the point sits on the edge of
/// that region; the camera stays level.
#[test]
fn a_point_near_the_edge_is_turned_to_before_the_pan() {
    let (mut viewer, point) = looking_along_y([0.9, 0.8], 8.0);
    let start = viewer.camera.camera.position;
    let orientation = viewer.camera.camera.orientation;

    assert!(viewer.turn_and_move_target_to(point, 0.0));
    let end_orientation = viewer.target_transition.as_ref().unwrap().end_orientation;
    assert!(end_orientation.angle_to(&orientation) > 1e-3, "no turn");
    let turned = viewer
        .viewport_ndc(end_orientation, point - start, 1600.0 / 900.0)
        .unwrap();
    // Inside the middle 1/2, and not turned much further than that: levelling
    // the camera after the aim can carry one axis a little way inside the
    // edge, but the point stays on the edge on the other.
    assert!(
        turned.iter().all(|a| a.abs() <= 0.5 && a.abs() > 0.4),
        "turned to {turned:?}"
    );
    assert!(
        turned.iter().any(|a| a.abs() > 0.49),
        "turned to {turned:?}"
    );
    // Level: the end right axis is perpendicular to the world's up.
    let right = end_orientation.inverse() * Vector3::x();
    assert!(right.dot(&Vector3::z()).abs() < 1e-12);

    viewer.camera.camera.position = start;
    let (ndc, target) = landing(&mut viewer, point);
    assert!(
        ndc[0].abs() < 1e-9 && ndc[1].abs() < 1e-9,
        "landed at {ndc:?}"
    );
    assert!((target - point).norm() < 1e-9);
}

/// A point behind the camera is turned to and looked at directly, where the
/// viewport's own double-click, a pan alone, can do nothing.
#[test]
fn a_point_behind_the_camera_is_turned_to() {
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1600, 900];
    viewer.camera.world_up = Vector3::z();
    viewer.camera.camera =
        Camera::look_at(Point3::new(0.0, -10.0, 0.0), Point3::origin(), Vector3::z());
    let point = Point3::new(3.0, -15.0, 1.0);

    assert!(viewer.turn_and_move_target_to(point, 0.0));
    let (ndc, target) = landing(&mut viewer, point);
    assert!(
        ndc[0].abs() < 1e-9 && ndc[1].abs() < 1e-9,
        "landed at {ndc:?}"
    );
    assert!((target - point).norm() < 1e-9);
}

/// A double-click on a point at infinity whose bearing is outside the middle
/// 1/2 of the viewport turns the camera in place, level, until the bearing is
/// inside it. The position and the orbit distance stay: there is no place to
/// put the target on.
#[test]
fn a_bearing_outside_the_middle_half_is_turned_to_in_place() {
    let (mut viewer, point) = looking_along_y([0.9, -0.8], 8.0);
    let start = viewer.camera.camera.clone();
    let bearing = (point - start.position).normalize();

    assert!(viewer.turn_toward_bearing(bearing, 0.0));
    let transition = viewer.target_transition.as_ref().unwrap();
    assert_eq!(transition.end_position, start.position);
    assert_eq!(transition.end_distance, start.target_distance);
    let turned = viewer
        .viewport_ndc(transition.end_orientation, bearing, 1600.0 / 900.0)
        .unwrap();
    assert!(
        turned.iter().all(|a| a.abs() <= 0.5 && a.abs() > 0.4),
        "turned to {turned:?}"
    );
    assert!(
        turned.iter().any(|a| a.abs() > 0.49),
        "turned to {turned:?}"
    );
    let right = transition.end_orientation.inverse() * Vector3::x();
    assert!(right.dot(&Vector3::z()).abs() < 1e-12, "the turn rolled");
}

/// A bearing already inside the middle 1/2 is where the turn would bring it,
/// so the double-click leaves the view alone.
#[test]
fn a_bearing_in_the_middle_half_is_left_where_it_is() {
    let (mut viewer, point) = looking_along_y([0.4, 0.3], 8.0);
    let bearing = point - viewer.camera.camera.position;

    assert!(!viewer.turn_toward_bearing(bearing, 0.0));
    assert!(viewer.target_transition.is_none());
}

/// A bearing behind the camera is turned to and looked along.
#[test]
fn a_bearing_behind_the_camera_is_looked_along() {
    let (mut viewer, _) = looking_along_y([0.0, 0.0], 8.0);
    let bearing = Vector3::new(1.0, -2.0, 0.5);

    assert!(viewer.turn_toward_bearing(bearing, 0.0));
    let transition = viewer.target_transition.as_ref().unwrap();
    let ndc = viewer
        .viewport_ndc(transition.end_orientation, bearing, 1600.0 / 900.0)
        .unwrap();
    assert!(
        ndc[0].abs() < 1e-9 && ndc[1].abs() < 1e-9,
        "turned to {ndc:?}"
    );
}

/// A turn in place is a free look, so camera view is kept through it, as nodal
/// pan keeps it: the transition hands the same view back when it completes.
#[test]
fn turning_toward_a_bearing_keeps_camera_view() {
    let (mut viewer, point) = looking_along_y([0.95, 0.0], 8.0);
    let image = crate::scene::ImageRef::new(ReconId::from_raw(7), 3);
    viewer.camera_view = Some(super::CameraViewMode {
        image,
        name: "image_003.jpg".to_string(),
        r_world_from_cam: viewer.camera.camera.orientation.inverse(),
        switching_to: None,
    });

    assert!(viewer.turn_toward_bearing(point - viewer.camera.camera.position, 0.0));
    assert_eq!(viewer.camera_view.as_ref().map(|v| v.image), Some(image));
    let transition = viewer.target_transition.as_ref().unwrap();
    assert_eq!(
        transition.pending_camera_view.as_ref().map(|v| v.image),
        Some(image),
        "the turn left camera view"
    );
}

/// A 16:9 viewer, and the demo reconstruction's node, for looking through one
/// of its cameras.
fn through_a_demo_camera() -> (Viewer3D, SceneNode, crate::scene::ImageRef) {
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1600, 900];
    let node = SceneNode::demo(SfmrReconstruction::demo(64));
    let image = crate::scene::ImageRef::new(node.id, 0);
    (viewer, node, image)
}

/// The world bearing of `pixel` in `image`, as the lens model maps it.
fn feature_bearing(
    node: &SceneNode,
    image: crate::scene::ImageRef,
    pixel: [f32; 2],
) -> Vector3<f64> {
    let recon = node.recon();
    let photo = &recon.image_set.images[image.index()];
    let lens = &recon.image_set.cameras[photo.camera_index as usize];
    let ray = lens
        .pixel_to_ray(f64::from(pixel[0]), f64::from(pixel[1]))
        .unwrap();
    let (world_pose, _) = super::transformed_pose(photo, node.transform());
    world_pose.inverse() * Vector3::new(ray[0], ray[1], ray[2])
}

/// Where `bearing` lands under the end state of the transition in flight.
fn landing_ndc(viewer: &Viewer3D, bearing: Vector3<f64>) -> [f64; 2] {
    let transition = viewer.target_transition.as_ref().expect("a transition");
    let aspect = 1600.0 / 900.0;
    let tan_y = (super::camera::vertical_fov(transition.end_fov, aspect) / 2.0).tan();
    super::ndc_of(transition.end_orientation, bearing, tan_y, aspect)
        .expect("the feature is in front of the end state")
}

/// A Track View row's double-click looks through the row's camera and turns
/// the view until the row's feature is inside the middle 1/2. A feature at the
/// corner of the photograph is near the viewport's edge when looked straight
/// through, so the view turns, level with the photograph's up, and the result
/// is still camera view on that image.
#[test]
fn looking_through_toward_a_corner_feature_turns_it_into_the_middle() {
    let (mut viewer, node, image) = through_a_demo_camera();
    let straight = viewer.compute_camera_view(image, &node);
    let lens = &node.recon().image_set.cameras[0];
    let pixel = [lens.width as f32 * 0.02, lens.height as f32 * 0.02];
    let bearing = feature_bearing(&node, image, pixel);
    let mut log = crate::action_log::ActionLog::default();

    viewer.look_through_toward_feature(image, &node, pixel, 0.0, &mut log);
    let transition = viewer.target_transition.as_ref().unwrap();
    assert!(
        transition.end_orientation.angle_to(&straight.orientation) > 1e-3,
        "the view did not turn"
    );
    assert_eq!(transition.end_position, straight.position);
    assert_eq!(transition.end_fov, straight.fov);
    assert_eq!(
        transition.pending_camera_view.as_ref().map(|v| v.image),
        Some(image),
        "the turn did not end in camera view"
    );
    let right = transition.end_orientation.inverse() * Vector3::x();
    assert!(
        right.dot(&straight.world_up).abs() < 1e-9,
        "the turn rolled"
    );
    let ndc = landing_ndc(&viewer, bearing);
    assert!(ndc.iter().all(|a| a.abs() <= 0.5), "landed at {ndc:?}");
}

/// A feature at the principal point is already in the middle when looked
/// straight through, so the view lands on the camera's own pose, as a
/// double-click elsewhere does.
#[test]
fn looking_through_toward_a_central_feature_is_looking_straight_through() {
    let (mut viewer, node, image) = through_a_demo_camera();
    let straight = viewer.compute_camera_view(image, &node);
    let (cx, cy) = node.recon().image_set.cameras[0].principal_point();
    let mut log = crate::action_log::ActionLog::default();

    viewer.look_through_toward_feature(image, &node, [cx as f32, cy as f32], 0.0, &mut log);
    let transition = viewer.target_transition.as_ref().unwrap();
    assert!(transition.end_orientation.angle_to(&straight.orientation) < 1e-12);
}

/// A free view rolled a quarter turn about its view direction, as looking
/// through a camera held on its side and then panning out of it leaves it.
fn rolled_on_its_side() -> Viewer3D {
    let mut viewer = Viewer3D::new();
    // The default view looks along +Y and down, so +X is square to it.
    viewer.camera.world_up = Vector3::x();
    let forward = viewer.camera.camera.forward();
    viewer.camera.set_orientation_from_forward(forward);
    viewer
}

/// Frames of `right_toward_z_up` at 60 Hz until it stops, and how many it took.
fn right_until_still(viewer: &mut Viewer3D) -> usize {
    let mut frames = 1;
    while viewer.right_toward_z_up(1.0 / 60.0) {
        frames += 1;
        assert!(frames < 600, "the view never came level");
    }
    frames
}

#[test]
fn maintain_z_up_levels_the_view_and_keeps_where_it_looks() {
    let mut viewer = rolled_on_its_side();
    let position = viewer.camera.camera.position;
    let target = viewer.camera.target();
    let forward = viewer.camera.camera.forward();

    let frames = right_until_still(&mut viewer);

    assert_eq!(viewer.camera.world_up, Vector3::z());
    assert!(
        viewer.camera.camera.right().z.abs() < 1e-9,
        "the view is still rolled"
    );
    assert_eq!(viewer.camera.camera.position, position);
    assert!((viewer.camera.camera.forward() - forward).norm() < 1e-9);
    assert!((viewer.camera.target() - target).norm() < 1e-9);
    // A quarter turn, at 60 Hz.
    assert!((33..=39).contains(&frames), "took {frames} frames");
}

#[test]
fn maintain_z_up_leaves_a_camera_view_rolled() {
    let mut viewer = rolled_on_its_side();
    viewer.camera_view = Some(super::CameraViewMode {
        image: crate::scene::ImageRef::new(ReconId::from_raw(7), 3),
        name: "image_003.jpg".to_string(),
        r_world_from_cam: viewer.camera.camera.orientation.inverse(),
        switching_to: None,
    });
    assert!(!viewer.right_toward_z_up(1.0 / 60.0));
    assert_eq!(viewer.camera.world_up, Vector3::x());

    // Leaving camera view is what starts the turn.
    viewer.leave_camera_view();
    assert!(viewer.right_toward_z_up(1.0 / 60.0));
    assert_ne!(viewer.camera.world_up, Vector3::x());
}

#[test]
fn with_maintain_z_up_off_the_roll_is_kept() {
    let mut viewer = rolled_on_its_side();
    viewer.maintain_z_up = false;
    assert!(!viewer.right_toward_z_up(1.0 / 60.0));
    assert_eq!(viewer.camera.world_up, Vector3::x());
}

/// A transition sets `world_up` on every frame, so the turn waits for it to end
/// and then starts from rest.
#[test]
fn maintain_z_up_waits_for_a_transition() {
    let mut viewer = rolled_on_its_side();
    right_toward_a_few_frames(&mut viewer);
    let camera = &viewer.camera.camera;
    viewer.start_transition(
        camera.position,
        camera.orientation,
        camera.target_distance,
        viewer.camera.fov,
        viewer.camera.world_up,
        None,
        false,
        0.0,
    );
    let up = viewer.camera.world_up;
    assert!(!viewer.right_toward_z_up(1.0 / 60.0));
    assert_eq!(viewer.camera.world_up, up);
    assert_eq!(viewer.righting_speed, 0.0);
}

fn right_toward_a_few_frames(viewer: &mut Viewer3D) {
    for _ in 0..5 {
        assert!(viewer.right_toward_z_up(1.0 / 60.0));
    }
    assert!(viewer.righting_speed > 0.0);
}

/// `count` primary press/release pairs at one place, in one frame: what egui
/// counts as a single click, a double-click, and so on.
fn primary_clicks(viewer: &mut Viewer3D, ctx: &egui::Context, state: &mut AppState, count: usize) {
    let mut events = vec![egui::Event::PointerMoved(OVER_A_POINT)];
    for _ in 0..count {
        for pressed in [true, false] {
            events.push(egui::Event::PointerButton {
                pos: OVER_A_POINT,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
        }
    }
    run_frame(viewer, ctx, state, events, OVER_A_POINT, None, None);
}

#[test]
fn a_busy_node_greys_both_entries() {
    let (mut viewer, ctx, mut state) = settled();
    let point = picked(&state);
    let pick = Some(PickTarget::Point(point));
    let busy = Some("run_a is busy: Bundle adjust is still running.");
    right_click(&mut viewer, &ctx, &mut state, pick, busy);
    // Drawn rather than hidden, so a reader can see the operation exists and
    // read why it cannot run right now.
    let offered: Vec<&str> = viewer
        .menu_entry_rects
        .iter()
        .map(|(text, _)| *text)
        .collect();
    assert_eq!(
        offered,
        [
            EDIT_ON_BENCH_LABEL,
            RETRIANGULATE_POINT_LABEL,
            NEW_MEASUREMENT_HERE_LABEL,
            SAVE_PATCH_LABEL,
        ]
    );
    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        busy,
        EDIT_ON_BENCH_LABEL,
    );
    assert_eq!(viewer.point_menu, None, "a greyed entry cannot be chosen");
    // And `Retriangulate Point` is a greyed item, not a submenu: a click
    // on it opens neither of its fits.
    let at = viewer
        .menu_entry_rects
        .iter()
        .find(|(text, _)| *text == RETRIANGULATE_POINT_LABEL)
        .map(|(_, rect)| rect.center())
        .expect("the greyed item");
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        busy,
        RETRIANGULATE_POINT_LABEL,
    );
    run_frame(&mut viewer, &ctx, &mut state, Vec::new(), at, pick, busy);
    assert!(
        !viewer
            .menu_entry_rects
            .iter()
            .any(|(text, _)| *text == crate::state::edits::ALL_OBSERVATIONS_LABEL),
        "a busy node's retriangulation opened its fits"
    );
    assert_eq!(viewer.point_menu, None, "a greyed entry cannot be chosen");
}

/// On a node whose observations carry no pixel, `Retriangulate Point` is a
/// greyed item rather than a submenu, on the edit's own gate (G3): a click on
/// it opens neither fit and asks for nothing.
#[test]
fn retriangulate_point_is_greyed_on_a_node_with_no_pixel_per_observation() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(
        crate::test_support::without_inline_keypoints(SfmrReconstruction::demo(64)),
    ));
    assert!(crate::state::edits::retriangulate_refusal(&state.scene[0], None).is_some());
    let (mut viewer, ctx, mut state) = settled_over(state);
    let point = picked(&state);
    let pick = Some(PickTarget::Point(point));
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    let at = viewer
        .menu_entry_rects
        .iter()
        .find(|(text, _)| *text == RETRIANGULATE_POINT_LABEL)
        .map(|(_, rect)| rect.center())
        .expect("drawn rather than hidden");
    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        None,
        RETRIANGULATE_POINT_LABEL,
    );
    run_frame(&mut viewer, &ctx, &mut state, Vec::new(), at, pick, None);
    assert!(
        !viewer
            .menu_entry_rects
            .iter()
            .any(|(text, _)| *text == crate::state::edits::ALL_OBSERVATIONS_LABEL),
        "a node with no pixel per observation offered its fits"
    );
    assert_eq!(viewer.point_menu, None);
}

// ---- The bench figure's handles --------------------------------------------

/// How many half-lengths the eye stands off the patch: far enough that the whole
/// figure is on screen, near enough that the square is a couple of hundred panel
/// pixels across and its handles are well apart.
const STANDOFF: f64 = 12.0;

/// The tangent half-length a track at infinity is given here, which at the
/// viewport's own field of view puts its square about a hundred panel pixels
/// from its centre.
const BEARING_HALF: f64 = 0.1;

/// Somewhere in the viewport well clear of the figure, which is drawn about the
/// middle.
const EMPTY: egui::Pos2 = egui::pos2(120.0, 700.0);

/// The staged bench track, and a viewer looking square at its patch with two
/// frames already drawn -- the second against the first's figure, which is what
/// a press is hit-tested against.
struct Staged {
    viewer: Viewer3D,
    ctx: egui::Context,
    state: AppState,
    id: ReconId,
    label: String,
    /// The rect the viewport occupied, for projecting the figure back onto it.
    rect: egui::Rect,
}

impl Staged {
    /// The track as the bench now holds it.
    fn track(&self) -> EditableTrack {
        (**self
            .state
            .bench_track(self.id, &self.label)
            .expect("a track"))
        .clone()
    }

    /// Settle the view on `track` again, so the figure a press is aimed at is
    /// the one this track draws.
    fn settle(&mut self, track: &EditableTrack) {
        for _ in 0..2 {
            run_bench_frame(
                &mut self.viewer,
                &self.ctx,
                &mut self.state,
                Vec::new(),
                EMPTY,
                None,
                None,
                Some((track, None, false)),
                &mut self.rect,
            );
        }
    }

    /// The version labels the node holds, oldest first.
    fn versions(&self) -> Vec<String> {
        self.state
            .node(self.id)
            .expect("loaded")
            .history
            .versions()
            .iter()
            .map(|version| version.label.clone())
            .collect()
    }
}

/// A viewer with the staged track on its bench, looking square at the patch.
fn staged() -> Staged {
    let (state, id, label) = bench_track::tests::staged();
    let mut staged = Staged {
        viewer: Viewer3D::new(),
        ctx: egui::Context::default(),
        state,
        id,
        label,
        rect: egui::Rect::NOTHING,
    };
    let track = staged.track();
    look_square_at(&mut staged.viewer, &patch_frame_of(&track));
    staged.settle(&track);
    staged
}

/// The track's patch, as an owned value.
fn patch_frame_of(track: &EditableTrack) -> OrientedPatch {
    track
        .track()
        .and_then(|payload| payload.patch_frame.clone())
        .expect("a track from a point carries the stored patch")
}

/// Point the viewport square at the patch, [`STANDOFF`] half-lengths off it.
///
/// The patch frame's own `v` is the viewport's up, so the square's `u` runs along
/// the panel's `x` and a drag along the screen is a drag along an axis of the
/// patch.
fn look_square_at(viewer: &mut Viewer3D, patch_frame: &OrientedPatch) {
    let eye = patch_frame.center + patch_frame.normal() * (patch_frame.half_extent[0] * STANDOFF);
    viewer.camera.world_up = patch_frame.v_axis;
    viewer.camera.camera = Camera::look_at(eye, patch_frame.center, patch_frame.v_axis);
    viewer.view_initialized = true;
}

/// Point it along the patch's own `u` instead, which is the view in which the
/// plane is edge-on and a pixel of pointer motion is an unbounded distance
/// along it.
fn look_edge_on(viewer: &mut Viewer3D, patch_frame: &OrientedPatch) {
    let eye = patch_frame.center + patch_frame.u_axis * (patch_frame.half_extent[0] * STANDOFF);
    viewer.camera.world_up = patch_frame.v_axis;
    viewer.camera.camera = Camera::look_at(eye, patch_frame.center, patch_frame.v_axis);
    viewer.view_initialized = true;
}

/// Point it `degrees` off the patch's own normal, leaning toward `+u`, and
/// `standoff` half-lengths out.
///
/// The view the **normal's** handle is read in: at zero it is
/// [`look_square_at`], where the segment projects to a point, and the further
/// off it goes the longer the segment lies across the screen -- while the plane,
/// which the three other handles read, foreshortens by the same turn. `standoff`
/// is the second half of that, a nearer eye making the segment larger on screen
/// without making the view any less end-on.
fn look_off_normal(
    viewer: &mut Viewer3D,
    patch_frame: &OrientedPatch,
    degrees: f64,
    standoff: f64,
) {
    let (sin, cos) = degrees.to_radians().sin_cos();
    let out = patch_frame.normal() * cos + patch_frame.u_axis * sin;
    let eye = patch_frame.center + out * (patch_frame.half_extent[0] * standoff);
    viewer.camera.world_up = patch_frame.v_axis;
    viewer.camera.camera = Camera::look_at(eye, patch_frame.center, patch_frame.v_axis);
    viewer.view_initialized = true;
}

/// The figure the last frame built, which is the one on screen.
fn figure(viewer: &Viewer3D) -> &bench_track::Figure {
    viewer.bench_figure.as_ref().expect("a figure was built")
}

/// Where a `(xyz, w)` endpoint of the figure lands in the panel.
fn on_panel(staged: &Staged, at: [f32; 4]) -> egui::Pos2 {
    staged
        .viewer
        .camera
        .project_homogeneous(
            Vector3::new(f64::from(at[0]), f64::from(at[1]), f64::from(at[2])),
            f64::from(at[3]),
            staged.rect,
        )
        .expect("the figure is in front of the eye")
}

/// The centre dot, in panel px.
fn dot(staged: &Staged) -> egui::Pos2 {
    on_panel(staged, figure(&staged.viewer).centre)
}

/// Corner `k` of the square, in panel px.
fn corner(staged: &Staged, k: usize) -> egui::Pos2 {
    on_panel(staged, figure(&staged.viewer).square[k].a)
}

/// The midpoint of edge `k`, which runs from corner `k` to corner `k + 1`.
fn edge_mid(staged: &Staged, k: usize) -> egui::Pos2 {
    let (a, b) = (corner(staged, k), corner(staged, (k + 1) % 4));
    a + (b - a) * 0.5
}

/// The normal's segment, centre first and arrow tip second, in panel px.
fn normal_segment(staged: &Staged) -> (egui::Pos2, egui::Pos2) {
    let arrow = figure(&staged.viewer)
        .normal
        .expect("a finite patch frame carries its normal");
    (
        on_panel(staged, arrow.shaft.a),
        on_panel(staged, arrow.shaft.b),
    )
}

/// Where observation `observation`'s circle sits, in panel px.
fn circle(staged: &Staged, observation: usize) -> egui::Pos2 {
    let mark = figure(&staged.viewer)
        .marks
        .iter()
        .find(|mark| mark.observation == observation)
        .expect("that observation draws a mark");
    on_panel(staged, mark.segment.b)
}

/// The figure a frame builds does not depend on the camera: orbiting off the
/// normal, to the side, nearly down it and straight down it, and zooming in
/// all leave it equal to the figure the first view built, so the upload, which
/// writes only a figure that differs, writes nothing for it
/// (`scene_renderer::bench_track::tests::an_upload_of_the_figure_last_written_writes_nothing`).
#[test]
fn a_camera_move_leaves_the_bench_figure_as_it_was() {
    let mut staged = staged();
    let track = staged.track();
    let patch_frame = patch_frame_of(&track);
    let before = figure(&staged.viewer).clone();
    assert!(
        before.normal.is_some(),
        "the arrow is part of what is compared"
    );

    for (degrees, standoff) in [
        (30.0, STANDOFF),
        (80.0, STANDOFF),
        (0.5, STANDOFF),
        (0.0, 4.0),
    ] {
        look_off_normal(&mut staged.viewer, &patch_frame, degrees, standoff);
        staged.settle(&track);
        assert_eq!(
            figure(&staged.viewer),
            &before,
            "{degrees} degrees off the normal, {standoff} half-lengths out"
        );
    }
    staged.viewer.camera.fov *= 0.5;
    staged.settle(&track);
    assert_eq!(figure(&staged.viewer), &before, "zoomed in");
}

/// What one gesture over the bench figure produced.
struct Dragged {
    /// What the release asked of the app, if the press had hold of a handle.
    gesture: Option<BenchGesture>,
    /// The cursor the viewport asked for while the pointer hovered the handle,
    /// before any button went down.
    cursor: egui::CursorIcon,
    /// How far the **eye** moved over the gesture, in scene units. Zero is the
    /// claim a handle drag makes: the scene holds still for the whole of it.
    orbited: f64,
}

/// Drive one press-move-release over the figure and report what it produced.
///
/// `steps` are pointer positions after the press, as offsets from it in panel
/// px, so a test can put one below egui's own drag threshold and the next above
/// it. That distinction is the whole of what the press-decides-the-handle rule
/// is about: the viewport orbits on the first pixels of motion egui calls a
/// drag, and a handle taken only then would already have lost the gesture.
#[allow(clippy::too_many_arguments)]
fn gesture(
    staged: &mut Staged,
    track: &EditableTrack,
    busy: bool,
    press: egui::Pos2,
    steps: &[egui::Vec2],
    escape: bool,
) -> Dragged {
    let button = |pos: egui::Pos2, pressed: bool| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    let escape_key = egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    let last = steps.last().map_or(press, |step| press + *step);
    let mut frames: Vec<Vec<egui::Event>> = vec![
        vec![egui::Event::PointerMoved(press)],
        vec![egui::Event::PointerMoved(press), button(press, true)],
    ];
    for step in steps {
        frames.push(vec![egui::Event::PointerMoved(press + *step)]);
    }
    frames.push(if escape {
        vec![egui::Event::PointerMoved(last), escape_key]
    } else {
        vec![egui::Event::PointerMoved(last)]
    });
    frames.push(vec![egui::Event::PointerMoved(last), button(last, false)]);

    let was = staged.viewer.camera.position();
    staged.viewer.bench_gesture = None;
    let mut cursor = egui::CursorIcon::Default;
    for (index, events) in frames.into_iter().enumerate() {
        let pointer = match events.first() {
            Some(egui::Event::PointerMoved(pos)) => *pos,
            _ => press,
        };
        let output = run_bench_frame(
            &mut staged.viewer,
            &staged.ctx,
            &mut staged.state,
            events,
            pointer,
            None,
            None,
            Some((track, None, busy)),
            &mut staged.rect,
        );
        // The hover frame, before any button is down: what the viewport asks
        // for there is the cursor a person sees over the handle.
        if index == 0 {
            cursor = output.cursor;
        }
    }
    Dragged {
        gesture: staged.viewer.bench_gesture.take(),
        cursor,
        orbited: (staged.viewer.camera.position() - was).norm(),
    }
}

/// The resize cursor that points **across** `direction`, worked out here rather
/// than called out of the viewport so a test says what it wants independently of
/// what the code does.
fn cursor_across(direction: egui::Vec2) -> egui::CursorIcon {
    let angle = direction
        .y
        .atan2(direction.x)
        .to_degrees()
        .rem_euclid(180.0);
    match angle {
        a if a < 22.5 || a >= 157.5 => egui::CursorIcon::ResizeVertical,
        a if a < 67.5 => egui::CursorIcon::ResizeNeSw,
        a if a < 112.5 => egui::CursorIcon::ResizeHorizontal,
        _ => egui::CursorIcon::ResizeNwSe,
    }
}

/// The axis one resize cursor lies along, as a panel direction.
fn cursor_axis(cursor: egui::CursorIcon) -> egui::Vec2 {
    match cursor {
        egui::CursorIcon::ResizeVertical => egui::vec2(0.0, 1.0),
        egui::CursorIcon::ResizeHorizontal => egui::vec2(1.0, 0.0),
        // The raster's `y` runs downward, so north-west to south-east is `x`
        // and `y` growing together.
        egui::CursorIcon::ResizeNwSe => egui::vec2(1.0, 1.0).normalized(),
        egui::CursorIcon::ResizeNeSw => egui::vec2(1.0, -1.0).normalized(),
        other => panic!("{other:?} is not a resize cursor"),
    }
}

/// The edit a gesture asked for, or a panic naming what it asked for instead.
fn edit_of(dragged: &Dragged) -> PatchEdit {
    match &dragged.gesture {
        Some(BenchGesture::Edit(edit)) => *edit,
        other => panic!("the gesture named something else: {other:?}"),
    }
}

/// A click on a handle of the bench figure is the figure's: it requests no
/// point pick, so it cannot select a point under the handle and so unfocus the
/// item. The same click off the figure does request one.
#[test]
fn a_click_on_a_handle_requests_no_point_pick() {
    let mut staged = staged();
    let track = staged.track();
    for press in [dot(&staged), corner(&staged, 0), edge_mid(&staged, 1)] {
        staged.viewer.pending_click = None;
        let clicked = gesture(&mut staged, &track, false, press, &[], false);
        assert!(clicked.gesture.is_none(), "a click edited the track");
        assert!(
            staged.viewer.pending_click.is_none(),
            "a click on a handle at {press:?} reached the point pick"
        );
    }
    assert_eq!(
        staged.state.focused_item_label(staged.id),
        Some(staged.label.as_str())
    );

    gesture(&mut staged, &track, false, EMPTY, &[], false);
    assert!(
        staged.viewer.pending_click.is_some(),
        "a click off the figure requested no pick"
    );
}

#[test]
fn a_press_on_an_edge_resizes_and_orbits_nothing_while_the_same_motion_off_it_orbits() {
    let mut staged = staged();
    let track = staged.track();
    // Two panel pixels, then thirty: the first is under egui's drag threshold
    // and the second past it, where the orbit would start.
    let steps = [egui::vec2(2.0, 0.0), egui::vec2(30.0, 0.0)];
    let edge = edge_mid(&staged, 1);

    let dragged = gesture(&mut staged, &track, false, edge, &steps, false);
    assert_eq!(
        dragged.orbited, 0.0,
        "the scene orbited under a handle drag",
    );
    assert!(
        matches!(
            edit_of(&dragged),
            PatchEdit::Resize {
                moved_edge: Some(sfmtool_core::bench::Edge::PlusU),
                ..
            }
        ),
        "the press did not take the `+u` edge",
    );

    // The same motion from empty viewport is the orbit it always was.
    let dragged = gesture(&mut staged, &track, false, EMPTY, &steps, false);
    assert!(dragged.gesture.is_none(), "empty viewport edited the track");
    assert!(
        dragged.orbited > 0.0,
        "a press off the handles should still orbit",
    );
}

#[test]
fn an_edge_dragged_lands_under_the_release_point_with_the_far_edge_held() {
    let mut staged = staged();
    let track = staged.track();
    let press = edge_mid(&staged, 1);
    let far_before = edge_mid(&staged, 3);
    // Out along the square's own `+u`, which the view puts along the panel's x.
    let step = egui::vec2((press.x - dot(&staged).x) * 0.8, 0.0);

    let dragged = gesture(&mut staged, &track, false, press, &[step], false);
    let edit = edit_of(&dragged);
    let before = staged.versions().len();
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &edit)
        .expect("a place the ray reaches");
    let labels = staged.versions();
    assert_eq!(labels.len(), before + 1, "one gesture, one version");
    let sentence = labels.last().expect("a version");
    assert!(
        sentence.starts_with(&format!("Resized {} to a half-length of", staged.label)),
        "the version's label does not name the resize in scene units: {sentence}",
    );

    // Redraw and read the square back off the figure: the dragged edge is under
    // the release point and the far one has not moved.
    let resized = staged.track();
    staged.settle(&resized);
    let landed = edge_mid(&staged, 1);
    let wanted = press + step;
    assert!(
        (landed - wanted).length() < 1.0,
        "the dragged edge should land on {wanted:?}, it landed on {landed:?}",
    );
    let far_after = edge_mid(&staged, 3);
    assert!(
        (far_after - far_before).length() < 1.0,
        "the far edge moved from {far_before:?} to {far_after:?}",
    );
    let after = patch_frame_of(&resized);
    assert_eq!(
        after.half_extent[0], after.half_extent[1],
        "a patch frame is square"
    );
}

#[test]
fn a_corner_dragged_onto_its_neighbour_is_a_quarter_turn_and_one_version() {
    let mut staged = staged();
    let track = staged.track();
    let press = corner(&staged, 2);
    let step = corner(&staged, 3) - press;

    let dragged = gesture(&mut staged, &track, false, press, &[step], false);
    assert_eq!(
        dragged.cursor,
        cursor_across(corner(&staged, 2) - dot(&staged)),
        "a corner's cursor lies along the arc it turns on",
    );
    let PatchEdit::Spin { angle_rad } = edit_of(&dragged) else {
        panic!("the press did not take a corner");
    };
    assert!(
        (angle_rad.to_degrees().abs() - 90.0).abs() < 0.5,
        "a corner dragged onto its neighbour is a quarter turn, not {}",
        angle_rad.to_degrees(),
    );

    let before = staged.versions().len();
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &edit_of(&dragged))
        .expect("a finite angle");
    let labels = staged.versions();
    assert_eq!(labels.len(), before + 1, "one gesture, one version");
    assert!(
        labels
            .last()
            .expect("a version")
            .starts_with(&format!("Spun {} by ", staged.label)),
        "{:?}",
        labels.last(),
    );
    let was = patch_frame_of(&track);
    let turned = patch_frame_of(&staged.track());
    assert_eq!(turned.center, was.center, "a turn moves the patch nowhere");
    assert!((turned.normal() - was.normal()).norm() < 1e-12);
}

/// How far off the normal the eye stands for the **dot's** own tests.
///
/// A view exactly down the normal collapses the whole arrow onto the centre, so
/// the arrowhead -- which is hit-tested ahead of everything, sitting as it does
/// at the far end of the segment that leaves the centre -- takes the dot's
/// presses. That is the arrangement rather than an accident: the aim is at its
/// best in exactly the view where the arrow is shortest, and a few degrees of
/// lean pulls the head clear.
const DOT_LEAN_DEG: f64 = 15.0;

/// Lean the view off the normal by [`DOT_LEAN_DEG`] and check the head really
/// has come clear of the dot, so a test that means the dot presses the dot.
fn look_past_the_arrowhead(staged: &mut Staged, track: &EditableTrack) {
    look_off_normal(
        &mut staged.viewer,
        &patch_frame_of(track),
        DOT_LEAN_DEG,
        STANDOFF,
    );
    staged.settle(track);
    let (_, tip) = normal_segment(staged);
    assert!(
        (tip - dot(staged)).length() > 2.0 * HANDLE_HIT_RADIUS,
        "the lean should carry the arrowhead clear of the dot's own reach",
    );
}

#[test]
fn a_dot_drag_is_one_version_whose_label_names_the_move() {
    let mut staged = staged();
    let track = staged.track();
    look_past_the_arrowhead(&mut staged, &track);
    let press = dot(&staged);

    let dragged = gesture(
        &mut staged,
        &track,
        false,
        press,
        &[egui::vec2(24.0, -16.0)],
        false,
    );
    assert_eq!(dragged.cursor, egui::CursorIcon::Move, "the dot slides it");
    // The dot's own constraint: the travel is read on `u` and `v` alone, so
    // the displacement has no component along the normal at all.
    let PatchEdit::Translate { by } = edit_of(&dragged) else {
        panic!("the press did not take the dot");
    };
    assert_eq!(by[2], 0.0, "the dot drifted the patch off its own plane");

    let before = staged.versions().len();
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &edit_of(&dragged))
        .expect("a place the ray reaches");
    let labels = staged.versions();
    assert_eq!(labels.len(), before + 1, "one gesture, one version");
    assert!(
        labels
            .last()
            .expect("a version")
            .starts_with(&format!("Moved {} by ", staged.label)),
        "{:?}",
        labels.last(),
    );
    // In the patch's own plane, with the axes and the size untouched.
    let was = patch_frame_of(&track);
    let now = patch_frame_of(&staged.track());
    assert_eq!(now.half_extent, was.half_extent);
    assert!((now.normal() - was.normal()).norm() < 1e-12);
    let offset = now.center - was.center;
    assert!(offset.norm() > 0.0, "the patch did not move");
    assert!(
        offset.dot(&was.normal()).abs() < 1e-12,
        "the patch left its own plane: {offset:?}",
    );
}

#[test]
fn escape_leaves_no_edit_and_a_drag_that_ends_where_it_started_pushes_nothing() {
    let mut staged = staged();
    let track = staged.track();
    look_past_the_arrowhead(&mut staged, &track);
    let press = dot(&staged);

    let cancelled = gesture(
        &mut staged,
        &track,
        false,
        press,
        &[egui::vec2(24.0, -16.0)],
        true,
    );
    assert!(
        cancelled.gesture.is_none(),
        "escape left a gesture behind: {:?}",
        cancelled.gesture,
    );

    // And a gesture that ends where it began is a step that changes nothing,
    // which pushes no version -- the way a verdict an observation already holds
    // does.
    let steps = [egui::vec2(24.0, -16.0), egui::vec2(0.0, 0.0)];
    let still = gesture(&mut staged, &track, false, press, &steps, false);
    let before = staged.versions().len();
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &edit_of(&still))
        .expect("the place it already sits at");
    assert_eq!(
        staged.versions().len(),
        before,
        "a drag that ended where it started pushed a version",
    );
}

#[test]
fn an_edge_on_view_takes_no_press_and_a_busy_node_takes_none_either() {
    let mut staged = staged();
    let track = staged.track();
    let steps = [egui::vec2(2.0, 0.0), egui::vec2(30.0, 0.0)];

    // Busy first, while the view is still square on and the press would
    // otherwise land on the dot.
    let press = dot(&staged);
    let held = gesture(&mut staged, &track, true, press, &steps, false);
    assert!(
        held.gesture.is_none(),
        "a handle took a press while a task held the node: {:?}",
        held.gesture,
    );
    assert!(held.orbited > 0.0, "the viewport should navigate instead");

    // Then edge-on, where a pixel of pointer motion is an unbounded distance
    // along the plane.
    look_edge_on(&mut staged.viewer, &patch_frame_of(&track));
    staged.settle(&track);
    let press = dot(&staged);
    let flat = gesture(&mut staged, &track, false, press, &steps, false);
    assert!(
        flat.gesture.is_none(),
        "a handle took a press on an edge-on plane: {:?}",
        flat.gesture,
    );
    assert!(flat.orbited > 0.0, "the viewport should navigate instead");
    assert_eq!(
        flat.cursor,
        egui::CursorIcon::Default,
        "an edge-on plane offers no handle, so it offers no cursor",
    );
}

#[test]
fn a_click_on_an_observations_circle_selects_its_row() {
    let mut staged = staged();
    // The fixture's keypoints are their point's exact projections, so every
    // mark sits on the centre dot. Move one off it, which is what a mark says
    // when the photograph and the geometry disagree.
    let track = staged.track();
    let site = track.observations[0].site().expect("a sighting");
    staged
        .state
        .edit_bench_patch(
            staged.id,
            &staged.label,
            &PatchEdit::Sight {
                observation: 0,
                pixel: [site[0] + 12.0, site[1] + 9.0],
            },
        )
        .expect("a pixel on the sensor");
    let track = staged.track();
    staged.settle(&track);

    let at = circle(&staged, 0);
    assert!(
        (at - dot(&staged)).length() > 12.0,
        "the fixture's mark should be well clear of the centre dot",
    );
    let clicked = gesture(&mut staged, &track, false, at, &[], false);
    assert_eq!(clicked.cursor, egui::CursorIcon::PointingHand);
    assert_eq!(
        clicked.gesture,
        Some(BenchGesture::SelectRow(0, crate::click::Click::Select))
    );
    // And the click never reached the points under it.
    assert!(
        staged.viewer.pending_click.is_none(),
        "a click the figure caught also asked for a pick",
    );
}

/// A Ctrl-click on an observation's circle is G12's Ctrl-click on its row:
/// the figure reports it with the Ctrl-click, which the dock turns into adding
/// the row or taking it out, and the click picks nothing under the circle.
#[test]
fn a_ctrl_click_on_an_observations_circle_is_a_ctrl_click_on_its_row() {
    let mut staged = staged();
    let track = staged.track();
    let site = track.observations[0].site().expect("a sighting");
    staged
        .state
        .edit_bench_patch(
            staged.id,
            &staged.label,
            &PatchEdit::Sight {
                observation: 0,
                pixel: [site[0] + 12.0, site[1] + 9.0],
            },
        )
        .expect("a pixel on the sensor");
    let track = staged.track();
    staged.settle(&track);
    let at = circle(&staged, 0);
    let ctrl = |modifiers: egui::Modifiers, staged: &mut Staged| {
        run_bench_frame(
            &mut staged.viewer,
            &staged.ctx,
            &mut staged.state,
            vec![egui::Event::ModifiersChanged(modifiers)],
            at,
            None,
            None,
            Some((&track, None, false)),
            &mut staged.rect,
        );
    };

    ctrl(
        egui::Modifiers::CTRL | egui::Modifiers::COMMAND,
        &mut staged,
    );
    let clicked = gesture(&mut staged, &track, false, at, &[], false);
    ctrl(egui::Modifiers::NONE, &mut staged);
    assert_eq!(
        clicked.gesture,
        Some(BenchGesture::SelectRow(0, crate::click::Click::Toggle))
    );
    assert!(
        staged.viewer.pending_click.is_none(),
        "a Ctrl-click the figure caught also asked for a pick",
    );
}

/// The staged track taken to the sky, with a proper tangent frame about the
/// bearing the first observation looks along -- so its rays still meet the
/// tangent plane and the figure is the one a track at infinity draws.
fn as_bearing(state: &AppState, id: ReconId, track: &EditableTrack) -> EditableTrack {
    let seen_from = state
        .node(id)
        .expect("a loaded node")
        .edited()
        .base
        .image_set
        .images[track.observations[0].image as usize]
        .camera_center();
    let mut track = track.clone();
    let Stage::Track(payload) = &mut track.stage else {
        unreachable!("the staged track is at the track stage");
    };
    payload.at_infinity = true;
    payload.position = None;
    let patch_frame = payload.patch_frame.as_mut().expect("a patch");
    let direction = (patch_frame.center - seen_from).normalize();
    // The world axis the bearing leans on least, so the tangent frame it builds
    // is well conditioned.
    let up = [Vector3::x(), Vector3::y(), Vector3::z()]
        .into_iter()
        .min_by(|a, b| direction.dot(a).abs().total_cmp(&direction.dot(b).abs()))
        .expect("three axes");
    *patch_frame = OrientedPatch::from_infinity_direction(
        Point3::from(direction),
        up,
        [BEARING_HALF, BEARING_HALF],
    );
    track
}

/// The three handles of a track at infinity work through the same steps: the
/// dot moves the bearing, an edge changes the tangent half-length, and a corner
/// spins the square about the bearing.
#[test]
fn the_three_handles_of_a_track_at_infinity_move_the_bearing_the_size_and_the_spin() {
    let mut staged = staged();
    let track = as_bearing(&staged.state, staged.id, &staged.track());
    let was = patch_frame_of(&track);
    // Looking along the bearing: a direction is projected rotation-only, so
    // where the eye stands does not enter into it.
    staged.viewer.camera.world_up = was.v_axis;
    staged.viewer.camera.camera = Camera::look_at(
        Point3::origin(),
        Point3::from(was.center.coords),
        was.v_axis,
    );
    staged.viewer.view_initialized = true;
    staged.settle(&track);

    let edited = staged
        .state
        .node(staged.id)
        .expect("a loaded node")
        .edited()
        .clone();
    let applied = |edit: &PatchEdit| {
        crate::bench::geometry::apply(&track, &edited, edit)
            .expect("the step takes a bearing")
            .0
    };

    // The dot: the bearing moves and comes back onto the unit sphere.
    let press = dot(&staged);
    let dragged = gesture(
        &mut staged,
        &track,
        false,
        press,
        &[egui::vec2(30.0, 0.0)],
        false,
    );
    let slid = patch_frame_of(&applied(&edit_of(&dragged)));
    assert_eq!(slid.w, 0.0, "a bearing stays a bearing");
    assert!((slid.center.coords.norm() - 1.0).abs() < 1e-12);
    assert!(
        (slid.center - was.center).norm() > 1e-6,
        "the bearing did not move",
    );

    // An edge: the tangent half-length changes and the square stays square.
    let press = edge_mid(&staged, 1);
    let step = egui::vec2((press.x - dot(&staged).x) * 0.6, 0.0);
    let dragged = gesture(&mut staged, &track, false, press, &[step], false);
    let bigger = patch_frame_of(&applied(&edit_of(&dragged)));
    assert_eq!(bigger.w, 0.0);
    assert_eq!(bigger.half_extent[0], bigger.half_extent[1]);
    assert!(
        bigger.half_extent[0] > was.half_extent[0] * 1.1,
        "the tangent half-length did not grow: {} from {}",
        bigger.half_extent[0],
        was.half_extent[0],
    );

    // A corner: the square spins about the bearing, which moves nowhere.
    let press = corner(&staged, 2);
    let step = corner(&staged, 3) - press;
    let dragged = gesture(&mut staged, &track, false, press, &[step], false);
    let spun = patch_frame_of(&applied(&edit_of(&dragged)));
    assert_eq!(spun.center, was.center, "a turn moves the bearing nowhere");
    assert_eq!(spun.half_extent, was.half_extent);
    assert!(
        (spun.u_axis - was.u_axis).norm() > 1e-3,
        "the square did not spin",
    );
}

/// A corner's cursor lies **along** the arc it turns on and an edge's lies
/// **across** the edge, so running the pointer down an edge and onto the corner
/// turns the cursor by the difference between the two gestures.
///
/// There is no rotation cursor in egui's set to give a corner, so the direction
/// is the whole of what says a corner turns. It is checked against the figure's
/// own geometry on screen rather than against the call the viewport makes: what
/// is claimed is a fact about the picture.
#[test]
fn a_corner_turns_the_cursor_along_its_arc_where_an_edge_lies_across_itself() {
    let mut staged = staged();
    let track = staged.track();
    let centre = dot(&staged);

    // Within the 22.5-degree quantization a resize cursor has, two directions
    // count as square to each other when their cosine is under sin 22.5.
    let square_to = |cursor: egui::CursorIcon, direction: egui::Vec2| {
        cursor_axis(cursor).dot(direction.normalized()).abs() < 22.5_f32.to_radians().sin()
    };

    for k in 0..4 {
        let at = corner(&staged, k);
        let radius = at - centre;
        let cursor = gesture(&mut staged, &track, false, at, &[], false).cursor;
        assert!(
            square_to(cursor, radius),
            "corner {k} stands {radius:?} off the centre, so it travels across that; \
             the cursor was {cursor:?}, which lies {:?}",
            cursor_axis(cursor),
        );

        // And the edge running out of that same corner, which is dragged across
        // itself: the two cursors differ, which is the switch a person sees.
        let along = corner(&staged, (k + 1) % 4) - at;
        let midpoint = edge_mid(&staged, k);
        let on_edge = gesture(&mut staged, &track, false, midpoint, &[], false).cursor;
        assert!(
            square_to(on_edge, along),
            "edge {k} runs {along:?} and is moved across itself, not {on_edge:?}",
        );
        assert_ne!(
            cursor, on_edge,
            "a square's corner and the edge leaving it are 45 degrees apart, \
             so the cursor has to change between them",
        );
    }
}

// ---- The normal's segment ---------------------------------------------------

/// How far off the normal the eye stands for the segment's own tests: far
/// enough that the segment lies well across the screen and the press is nowhere
/// near the dot, near enough that the plane is still square-on and the three
/// other handles are live beside it.
const OFF_NORMAL_DEG: f64 = 60.0;

/// The eye's place for [`OFF_NORMAL_DEG`], as a world point.
fn off_normal_eye(patch_frame: &OrientedPatch) -> Point3<f64> {
    let (sin, cos) = OFF_NORMAL_DEG.to_radians().sin_cos();
    patch_frame.center
        + (patch_frame.normal() * cos + patch_frame.u_axis * sin)
            * (patch_frame.half_extent[0] * STANDOFF)
}

/// A press on the normal's segment moves the patch along the normal, and the
/// point the press had hold of follows the pointer.
///
/// That is the claim in the picture: the segment keeps its length, so the
/// material point at the press's own fraction of it lands where the release
/// was. Read off the **redrawn** figure, which is the one a person would see.
#[test]
fn a_normal_drag_moves_the_patch_along_its_normal_and_orbits_nothing() {
    let mut staged = staged();
    let track = staged.track();
    let was = patch_frame_of(&track);
    look_off_normal(&mut staged.viewer, &was, OFF_NORMAL_DEG, STANDOFF);
    staged.settle(&track);

    let (centre, tip) = normal_segment(&staged);
    let along = tip - centre;
    assert!(
        along.length() > 4.0 * HANDLE_HIT_RADIUS,
        "the fixture's view should draw a segment long enough to press away from the dot",
    );
    let press = centre + along * 0.5;
    let release = tip;

    let dragged = gesture(&mut staged, &track, false, press, &[release - press], false);
    assert_eq!(
        dragged.orbited, 0.0,
        "the scene orbited under a handle drag",
    );
    let PatchEdit::Translate { by } = edit_of(&dragged) else {
        panic!("the press did not take the normal's segment");
    };
    assert_eq!(
        [by[0], by[1]],
        [0.0, 0.0],
        "the normal's segment moved the patch across its own plane",
    );
    assert!(by[2].abs() > 0.0, "the drag asked for no distance");

    let before = staged.versions().len();
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &edit_of(&dragged))
        .expect("a finite distance");
    let labels = staged.versions();
    assert_eq!(labels.len(), before + 1, "one gesture, one version");
    let sentence = labels.last().expect("a version");
    assert!(
        sentence.starts_with(&format!("Moved {} by ", staged.label))
            && sentence.contains(" units along its normal to ("),
        "the version's label does not name the offset: {sentence}",
    );

    // The patch moved along its normal and nowhere else, keeping its axes and
    // its size.
    let now = patch_frame_of(&staged.track());
    assert_eq!(now.half_extent, was.half_extent);
    assert!((now.normal() - was.normal()).norm() < 1e-12);
    let moved = now.center - was.center;
    assert!(
        (moved - was.normal() * moved.dot(&was.normal())).norm() < 1e-9 * moved.norm().max(1.0),
        "the patch left its own normal: {moved:?}",
    );

    // And the picture: the half-way point of the segment is the material point
    // the press had hold of, so the redrawn figure puts it under the release.
    let moved_track = staged.track();
    staged.settle(&moved_track);
    let (centre, tip) = normal_segment(&staged);
    let landed = centre + (tip - centre) * 0.5;
    assert!(
        (landed - release).length() < 1.0,
        "the place the press had hold of should land on {release:?}, it landed on {landed:?}",
    );

    // The same motion from empty viewport is the orbit it always was.
    let dragged = gesture(
        &mut staged,
        &moved_track,
        false,
        EMPTY,
        &[release - press],
        false,
    );
    assert!(dragged.gesture.is_none(), "empty viewport edited the track");
    assert!(
        dragged.orbited > 0.0,
        "a press off the handles should orbit"
    );
}

/// Escape abandons the gesture, and a drag that ends where it started asks for
/// an offset the step reads as none.
#[test]
fn escape_leaves_no_offset_and_a_normal_drag_that_ends_where_it_started_pushes_nothing() {
    let mut staged = staged();
    let track = staged.track();
    look_off_normal(
        &mut staged.viewer,
        &patch_frame_of(&track),
        OFF_NORMAL_DEG,
        STANDOFF,
    );
    staged.settle(&track);

    let (centre, tip) = normal_segment(&staged);
    let press = centre + (tip - centre) * 0.5;
    let step = (tip - centre) * 0.4;

    let cancelled = gesture(&mut staged, &track, false, press, &[step], true);
    assert!(
        cancelled.gesture.is_none(),
        "escape left a gesture behind: {:?}",
        cancelled.gesture,
    );

    let still = gesture(
        &mut staged,
        &track,
        false,
        press,
        &[step, egui::vec2(0.0, 0.0)],
        false,
    );
    let before = staged.versions().len();
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &edit_of(&still))
        .expect("the depth it already stands at");
    assert_eq!(
        staged.versions().len(),
        before,
        "a drag that ended where it started pushed a version",
    );
}

/// The two degenerate views are one bar read from its two ends, so this is one
/// test: seen almost down the normal the segment takes no press, and that is
/// exactly the view in which the plane handles are at their best.
#[test]
fn a_view_down_the_normal_refuses_the_segment_where_the_plane_handles_are_at_their_best() {
    let mut staged = staged();
    let track = staged.track();
    // Inside the bar, and near enough that the segment is still tens of pixels
    // long: what refuses it is the angle and not its size on screen.
    look_off_normal(
        &mut staged.viewer,
        &patch_frame_of(&track),
        crate::bench::geometry::MIN_PLANE_ANGLE_DEG - 1.0,
        3.0,
    );
    staged.settle(&track);

    let (centre, tip) = normal_segment(&staged);
    let press = centre + (tip - centre) * 0.6;
    assert!(
        (press - dot(&staged)).length() > HANDLE_HIT_RADIUS,
        "the press should be out of the dot's own reach, on the segment alone",
    );

    let steps = [egui::vec2(2.0, 0.0), egui::vec2(30.0, 0.0)];
    let refused = gesture(&mut staged, &track, false, press, &steps, false);
    assert!(
        refused.gesture.is_none(),
        "the segment took a press seen end-on: {:?}",
        refused.gesture,
    );
    assert!(
        refused.orbited > 0.0,
        "the viewport should navigate instead"
    );
    assert_eq!(
        refused.cursor,
        egui::CursorIcon::Default,
        "a refused handle offers no cursor",
    );

    // The same view, square on the plane: the dot is exactly where it should be
    // used, which is what makes the pair complementary.
    let centre = dot(&staged);
    let slid = gesture(&mut staged, &track, false, centre, &steps, false);
    assert!(
        matches!(edit_of(&slid), PatchEdit::Translate { .. }),
        "the plane handles should be at their best in this view",
    );
    assert_eq!(slid.orbited, 0.0);
}

/// The normal's segment is dragged **along** itself where an edge is dragged
/// across itself, so its cursor lies on the segment rather than square to it.
///
/// Checked against the figure's own geometry on screen, at several rolls of the
/// camera, so the claim is about the direction the segment runs in and not
/// about the panel's own axes.
#[test]
fn the_normal_segments_cursor_lies_along_it_where_an_edges_lies_across_itself() {
    let mut staged = staged();
    let track = staged.track();
    let patch_frame = patch_frame_of(&track);
    let eye = off_normal_eye(&patch_frame);
    let forward = (patch_frame.center - eye).normalize();
    // The patch's `v` taken into the image plane, which is the unrolled up, and
    // the axis a roll about the view direction turns it toward.
    let flat_up = (patch_frame.v_axis - forward * patch_frame.v_axis.dot(&forward)).normalize();
    let right = forward.cross(&flat_up).normalize();

    // Within the 22.5-degree quantization a resize cursor has, two directions
    // count as the same when their cosine is over cos 22.5 and as square to
    // each other when it is under sin 22.5.
    let cosine = |cursor: egui::CursorIcon, direction: egui::Vec2| {
        cursor_axis(cursor).dot(direction.normalized()).abs()
    };

    for roll in [0.0_f64, 35.0, 70.0, 110.0] {
        let (sin, cos) = roll.to_radians().sin_cos();
        let up = flat_up * cos + right * sin;
        staged.viewer.camera.world_up = up;
        staged.viewer.camera.camera = Camera::look_at(eye, patch_frame.center, up);
        staged.viewer.view_initialized = true;
        staged.settle(&track);

        let (centre, tip) = normal_segment(&staged);
        let along = tip - centre;
        let cursor = gesture(&mut staged, &track, false, centre + along * 0.5, &[], false).cursor;
        assert!(
            cosine(cursor, along) > 22.5_f32.to_radians().cos(),
            "the segment runs {along:?} and is dragged along itself, so its cursor should \
             lie on it; at roll {roll} it was {cursor:?}, which lies {:?}",
            cursor_axis(cursor),
        );
        // An edge running the same way is dragged across itself, so the two
        // cursors are the ones a person would tell apart.
        let across = cursor_across(along);
        assert_ne!(
            cursor, across,
            "at roll {roll} the segment took the cursor an edge of the same slope would",
        );
        assert!(cosine(across, along) < 22.5_f32.to_radians().sin());
    }
}

// ---- The arrowhead ----------------------------------------------------------

/// How far off the normal the eye stands for the arrowhead's **aiming** tests:
/// inside [`geometry::AIM_ANGLE_DEG`], so the gesture is the aim, and far
/// enough off it that the head is drawn well clear of the dot at the centre.
const AIMING_DEG: f64 = 25.0;

/// The arrowhead, in panel px: the far end of the very segment the normal
/// handle is.
fn arrowhead(staged: &Staged) -> egui::Pos2 {
    normal_segment(staged).1
}

/// One primary button event.
fn primary(pos: egui::Pos2, pressed: bool) -> egui::Event {
    egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    }
}

/// A press on the arrowhead turns the patch's normal, and the viewport does not
/// orbit while it is held.
#[test]
fn an_arrowhead_drag_tilts_the_patch_and_orbits_nothing() {
    let mut staged = staged();
    let track = staged.track();
    let was = patch_frame_of(&track);
    look_off_normal(&mut staged.viewer, &was, AIMING_DEG, STANDOFF);
    staged.settle(&track);

    let head = arrowhead(&staged);
    assert!(
        (head - dot(&staged)).length() > 2.0 * HANDLE_HIT_RADIUS,
        "this view should draw the head clear of the dot",
    );
    let step = egui::vec2(0.0, 40.0);

    let dragged = gesture(&mut staged, &track, false, head, &[step], false);
    assert_eq!(
        dragged.orbited, 0.0,
        "the scene orbited under a handle drag",
    );
    let PatchEdit::Tilt { normal } = edit_of(&dragged) else {
        panic!("the press did not take the arrowhead");
    };
    assert!(
        Vector3::from(normal).norm() > 0.0,
        "the drag named no direction",
    );

    let before = staged.versions().len();
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &edit_of(&dragged))
        .expect("a finite direction");
    let labels = staged.versions();
    assert_eq!(labels.len(), before + 1, "one gesture, one version");
    let sentence = labels.last().expect("a version");
    assert!(
        sentence.starts_with(&format!("Tilted {} by ", staged.label))
            && sentence.contains(" degrees"),
        "the version's label does not name the tilt: {sentence}",
    );

    // The square turned about its own centre and nowhere else: the centre and
    // the size are where they were, and the normal is not.
    let tilted = staged.track();
    let now = patch_frame_of(&tilted);
    assert_eq!(now.center, was.center);
    assert_eq!(now.half_extent, was.half_extent);
    assert!(
        (now.normal() - was.normal()).norm() > 1e-3,
        "the patch did not turn",
    );

    // The same motion from empty viewport is the orbit it always was.
    let dragged = gesture(&mut staged, &tilted, false, EMPTY, &[step], false);
    assert!(dragged.gesture.is_none(), "empty viewport edited the track");
    assert!(
        dragged.orbited > 0.0,
        "a press off the handles should orbit"
    );
}

/// How near the patch this test stands the eye, in half-lengths: inside
/// [`geometry::AIM_LEVER`], and outside [`geometry::NORMAL_LENGTH`] so the
/// arrowhead is still in front of the camera to be pressed at all.
const CLOSE_STANDOFF: f64 = 3.0;

/// The standoff is only the regression it claims to be from inside the lever,
/// and both are constants, so the claim is settled when this compiles.
const _: () = assert!(CLOSE_STANDOFF < geometry::AIM_LEVER);

/// The press is taken from **inside** the aim's own lever, where the patch
/// nearly fills the window.
///
/// The regression for a plane stood `AIM_LEVER` half-lengths out along the
/// normal: toward an eye that close it lay *behind* the camera, so the ray met
/// nothing, no drag was taken, and the press fell through to the viewport's
/// orbit -- while the hit test and the cursor, which read no plane, went on
/// showing the arrowhead as live. A handle that shows its cursor and then
/// navigates is worse than one that refuses, so what is asserted is the whole
/// path: the press is taken, it tilts, and the scene does not turn under it.
#[test]
fn an_arrowhead_close_to_the_eye_takes_the_press_rather_than_orbiting() {
    let mut staged = staged();
    let track = staged.track();
    let was = patch_frame_of(&track);
    look_off_normal(&mut staged.viewer, &was, 10.0, CLOSE_STANDOFF);
    staged.settle(&track);

    let head = arrowhead(&staged);
    let dragged = gesture(
        &mut staged,
        &track,
        false,
        head,
        &[egui::vec2(0.0, 25.0)],
        false,
    );
    assert_eq!(
        dragged.orbited, 0.0,
        "the press fell through to the viewport's navigation",
    );
    let PatchEdit::Tilt { normal } = edit_of(&dragged) else {
        panic!("the press did not take the arrowhead");
    };
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &PatchEdit::Tilt { normal })
        .expect("a finite direction");
    assert!(
        (patch_frame_of(&staged.track()).normal() - was.normal()).norm() > 1e-3,
        "the patch did not turn",
    );
}

/// Escape abandons the gesture, and a drag that ends where it started asks for
/// the normal the patch already faces, which the step reads as no turn.
#[test]
fn escape_leaves_no_tilt_and_an_arrowhead_drag_that_ends_where_it_started_pushes_nothing() {
    let mut staged = staged();
    let track = staged.track();
    look_off_normal(
        &mut staged.viewer,
        &patch_frame_of(&track),
        AIMING_DEG,
        STANDOFF,
    );
    staged.settle(&track);

    let head = arrowhead(&staged);
    let step = egui::vec2(0.0, 30.0);

    let cancelled = gesture(&mut staged, &track, false, head, &[step], true);
    assert!(
        cancelled.gesture.is_none(),
        "escape left a gesture behind: {:?}",
        cancelled.gesture,
    );

    let still = gesture(
        &mut staged,
        &track,
        false,
        head,
        &[step, egui::vec2(0.0, 0.0)],
        false,
    );
    let before = staged.versions().len();
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &edit_of(&still))
        .expect("the direction it already faces");
    assert_eq!(
        staged.versions().len(),
        before,
        "a drag that ended where it started pushed a version",
    );
}

/// One frame of the viewport over `track`, for a test that has to look at the
/// drag between the press and the release rather than only at what it produced.
fn bench_frame(
    staged: &mut Staged,
    track: &EditableTrack,
    events: Vec<egui::Event>,
    pointer: egui::Pos2,
) {
    run_bench_frame(
        &mut staged.viewer,
        &staged.ctx,
        &mut staged.state,
        events,
        pointer,
        None,
        None,
        Some((track, None, false)),
        &mut staged.rect,
    );
}

/// The gesture is decided at the **press** and held for the whole drag.
///
/// Driven frame by frame rather than through [`gesture`], because what is
/// claimed is a fact about the middle of the drag: the aim carries the normal
/// well past [`geometry::AIM_ANGLE_DEG`], so a press made at the end of it
/// would swing, and the drag that made it is an aim from the first frame to the
/// last.
#[test]
fn the_arrowheads_gesture_is_chosen_at_the_press_and_does_not_change_under_it() {
    let mut staged = staged();
    let track = staged.track();
    let patch_frame = patch_frame_of(&track);
    look_off_normal(&mut staged.viewer, &patch_frame, AIMING_DEG, STANDOFF);
    staged.settle(&track);

    let head = arrowhead(&staged);
    // Well out along the head's own radius from the centre, which is the way
    // the aim's plane carries the normal away from the eye.
    let far = head + (head - dot(&staged)).normalized() * 400.0;
    staged.viewer.bench_gesture = None;

    bench_frame(
        &mut staged,
        &track,
        vec![egui::Event::PointerMoved(head)],
        head,
    );
    bench_frame(
        &mut staged,
        &track,
        vec![egui::Event::PointerMoved(head), primary(head, true)],
        head,
    );
    let took = staged
        .viewer
        .bench_drag
        .expect("the press should have taken the arrowhead")
        .handle;
    assert_eq!(
        took,
        bench_track::Handle::Arrowhead(geometry::Tilt::Aim),
        "this view is the aim's",
    );
    bench_frame(
        &mut staged,
        &track,
        vec![egui::Event::PointerMoved(far)],
        far,
    );
    assert_eq!(
        staged
            .viewer
            .bench_drag
            .expect("the drag should still be held")
            .handle,
        took,
        "the gesture changed character halfway through",
    );
    bench_frame(
        &mut staged,
        &track,
        vec![egui::Event::PointerMoved(far), primary(far, false)],
        far,
    );

    let edit = match staged.viewer.bench_gesture.take() {
        Some(BenchGesture::Edit(edit)) => edit,
        other => panic!("the release named something else: {other:?}"),
    };
    staged
        .state
        .edit_bench_patch(staged.id, &staged.label, &edit)
        .expect("a finite direction");

    // And the normal it reached is past the bar, so a press made now would
    // swing: the aim ran the normal through the place the two gestures part.
    let eye = staged.viewer.camera.position();
    assert!(
        matches!(
            geometry::tilt_gesture(&patch_frame_of(&staged.track()), eye),
            Some(geometry::Tilt::Swing(_)),
        ),
        "the drag should have carried the normal past the bar it was chosen by",
    );
}

/// The arrowhead takes the cursor of the gesture it is about to make, and the
/// swing's is checked against **the picture**: the head travels along the arc
/// it turns on, so its cursor lies square to its own radius from the centre --
/// the corner's reading, and that arc's tangent.
#[test]
fn the_arrowheads_cursor_is_the_gesture_it_is_about_to_make() {
    let mut staged = staged();
    let track = staged.track();
    let patch_frame = patch_frame_of(&track);

    // Near the line of sight, where the aim is free in two directions at once.
    look_off_normal(&mut staged.viewer, &patch_frame, AIMING_DEG, STANDOFF);
    staged.settle(&track);
    let head = arrowhead(&staged);
    assert_eq!(
        gesture(&mut staged, &track, false, head, &[], false).cursor,
        egui::CursorIcon::AllScroll,
        "an aim is free in two directions, which is the scroll-all cursor",
    );

    // Across it, where the head swings about one axis. Read at several rolls of
    // the camera, so the claim is about the direction the radius runs in and
    // not about the panel's own axes.
    let eye = off_normal_eye(&patch_frame);
    let forward = (patch_frame.center - eye).normalize();
    let flat_up = (patch_frame.v_axis - forward * patch_frame.v_axis.dot(&forward)).normalize();
    let right = forward.cross(&flat_up).normalize();
    for roll in [0.0_f64, 35.0, 70.0, 110.0] {
        let (sin, cos) = roll.to_radians().sin_cos();
        let up = flat_up * cos + right * sin;
        staged.viewer.camera.world_up = up;
        staged.viewer.camera.camera = Camera::look_at(eye, patch_frame.center, up);
        staged.viewer.view_initialized = true;
        staged.settle(&track);

        let head = arrowhead(&staged);
        let radius = head - dot(&staged);
        let cursor = gesture(&mut staged, &track, false, head, &[], false).cursor;
        assert!(
            cursor_axis(cursor).dot(radius.normalized()).abs() < 22.5_f32.to_radians().sin(),
            "the head stands {radius:?} off the centre and travels across that, so its \
             cursor should be the tangent; at roll {roll} it was {cursor:?}, which lies {:?}",
            cursor_axis(cursor),
        );
        // A corner of the square at the same slope reads the same way, which is
        // the point: the two are one gesture about two axes.
        assert_eq!(cursor, cursor_across(radius));
    }
}

// ---- The patch menu --------------------------------------------------------

/// Somewhere inside the square and on none of its handles: halfway from the
/// centre to a corner, which on a square this size is tens of pixels from the
/// dot, the corners, the edges and the circles clustered at the centre.
fn inside_the_square(staged: &Staged) -> egui::Pos2 {
    let (centre, corner) = (dot(staged), corner(staged, 0));
    centre + (corner - centre) * 0.5
}

/// Right-click at `at` with the staged track handed in and `pick` reported
/// under the cursor, then settle a frame with the pointer somewhere else, so
/// what is asserted is what the latch kept rather than what is under the
/// pointer.
fn right_click_on_bench(
    staged: &mut Staged,
    track: Option<&EditableTrack>,
    at: egui::Pos2,
    pick: Option<PickTarget>,
    busy: Option<&str>,
) {
    staged.viewer.point_menu = None;
    for (events, pointer) in [
        (vec![egui::Event::PointerMoved(at)], at),
        (vec![secondary(at, true)], at),
        (vec![secondary(at, false)], at),
        (vec![egui::Event::PointerMoved(EMPTY)], EMPTY),
        (Vec::new(), EMPTY),
    ] {
        run_bench_frame(
            &mut staged.viewer,
            &staged.ctx,
            &mut staged.state,
            events,
            pointer,
            pick,
            busy,
            track.map(|track| (track, None, busy.is_some())),
            &mut staged.rect,
        );
    }
}

/// The entries the menu laid out on the last frame, by label.
fn offered(viewer: &Viewer3D) -> Vec<&'static str> {
    viewer
        .menu_entry_rects
        .iter()
        .map(|(text, _)| *text)
        .collect()
}

#[test]
fn a_right_click_on_the_square_opens_the_patch_menu_even_over_a_point() {
    let mut staged = staged();
    let track = staged.track();
    let at = inside_the_square(&staged);
    let point = PointRef::new(staged.id, 7);
    right_click_on_bench(
        &mut staged,
        Some(&track),
        at,
        Some(PickTarget::Point(point)),
        None,
    );
    assert_eq!(
        staged.viewer.menu_target,
        Some(MenuTarget::Patch(staged.id))
    );
    assert_eq!(
        staged.viewer.point_menu, None,
        "the point under it was not named"
    );
    // Laid out with the pointer long gone from the square: the latch held.
    assert_eq!(
        offered(&staged.viewer),
        [
            SET_TO_ORIGIN_LABEL,
            ALIGN_NORMAL_TO_Z_LABEL,
            TRANSLATE_TO_ORIGIN_LABEL,
            TRANSLATE_TO_XY_PLANE_LABEL,
        ]
    );
}

#[test]
fn a_right_click_on_a_point_away_from_the_square_opens_the_point_menu() {
    let mut staged = staged();
    let track = staged.track();
    let point = PointRef::new(staged.id, 7);
    right_click_on_bench(
        &mut staged,
        Some(&track),
        EMPTY,
        Some(PickTarget::Point(point)),
        None,
    );
    assert_eq!(
        staged.viewer.menu_target,
        Some(MenuTarget::Point(PointSpot::centre(point)))
    );
    assert_eq!(
        offered(&staged.viewer),
        [
            EDIT_ON_BENCH_LABEL,
            RETRIANGULATE_POINT_LABEL,
            NEW_MEASUREMENT_HERE_LABEL,
            SAVE_PATCH_LABEL,
        ]
    );
}

#[test]
fn a_right_click_on_empty_space_beside_the_square_opens_nothing() {
    let mut staged = staged();
    let track = staged.track();
    right_click_on_bench(&mut staged, Some(&track), EMPTY, None, None);
    assert_eq!(staged.viewer.menu_target, None);
    assert!(staged.viewer.menu_entry_rects.is_empty());
}

#[test]
fn with_no_focused_item_the_square_is_not_there_to_click() {
    let mut staged = staged();
    let at = inside_the_square(&staged);
    staged.viewer.bench_figure = None;
    right_click_on_bench(&mut staged, None, at, None, None);
    assert_eq!(staged.viewer.menu_target, None);
    assert!(staged.viewer.menu_entry_rects.is_empty());
}

#[test]
fn choosing_a_patch_entry_reports_the_node_and_the_reframe() {
    let mut staged = staged();
    let track = staged.track();
    let at = inside_the_square(&staged);
    right_click_on_bench(&mut staged, Some(&track), at, None, None);
    let rect = staged
        .viewer
        .menu_entry_rects
        .iter()
        .find(|(text, _)| *text == ALIGN_NORMAL_TO_Z_LABEL)
        .map(|(_, rect)| *rect)
        .expect("the entry is up");
    let on = rect.center();
    for events in [
        vec![egui::Event::PointerMoved(on)],
        vec![primary(on, true)],
        vec![primary(on, false)],
    ] {
        run_bench_frame(
            &mut staged.viewer,
            &staged.ctx,
            &mut staged.state,
            events,
            on,
            None,
            None,
            Some((&track, None, false)),
            &mut staged.rect,
        );
    }
    assert_eq!(
        staged.viewer.patch_menu,
        Some((
            staged.id,
            crate::display_transform::PatchReframe::AlignNormalToZ
        ))
    );
}

#[test]
fn a_busy_node_greys_the_patch_entries() {
    let mut staged = staged();
    let track = staged.track();
    let at = inside_the_square(&staged);
    right_click_on_bench(&mut staged, Some(&track), at, None, Some("busy"));
    assert_eq!(
        staged.viewer.menu_target,
        Some(MenuTarget::Patch(staged.id))
    );
    assert_eq!(offered(&staged.viewer).len(), 4, "greyed, not hidden");
}

/// A Ctrl+wheel notch zooms the viewport as far as a plain notch does. egui
/// also turns a Ctrl+scroll into a zoom factor of its own, spread over the
/// frames after it, and reading that as a pinch zoomed the notch a second
/// time.
#[test]
fn a_control_wheel_notch_zooms_as_far_as_a_plain_one() {
    let distance_after = |modifiers: egui::Modifiers| {
        let (mut viewer, ctx, mut state) = settled();
        let before = viewer.camera.camera.target_distance;
        let mut events = vec![
            egui::Event::ModifiersChanged(modifiers),
            egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Line,
                delta: egui::vec2(0.0, 1.0),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers,
            },
        ];
        // Long enough for egui's smoothing to have handed out all of it.
        for _ in 0..40 {
            run_frame(
                &mut viewer,
                &ctx,
                &mut state,
                std::mem::take(&mut events),
                OVER_A_POINT,
                None,
                None,
            );
        }
        viewer.camera.camera.target_distance / before
    };
    let plain = distance_after(egui::Modifiers::NONE);
    assert!(
        plain < 1.0,
        "a notch away from the person zooms in: {plain}"
    );
    let control = distance_after(egui::Modifiers::COMMAND);
    assert!((control - plain).abs() < 1e-9, "{control} against {plain}");
}

/// A trackpad pinch still zooms the viewport. A macOS pinch reaches egui as
/// `Event::Zoom` (winit's `PinchGesture` through `egui_winit`), which the
/// viewport reads through `platform::pinch_zoom_delta`; a pinch of 1.2 takes
/// the camera 2% of the way to its target (`ViewportCamera::zoom` at 0.2).
#[test]
fn a_trackpad_pinch_zooms_the_viewport() {
    let (mut viewer, ctx, mut state) = settled();
    let before = viewer.camera.camera.target_distance;
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        vec![egui::Event::Zoom(1.2)],
        OVER_A_POINT,
        None,
        None,
    );
    let ratio = viewer.camera.camera.target_distance / before;
    assert!(
        (ratio - 0.98).abs() < 1e-6,
        "the distance changed by {ratio}"
    );
}

// ── The measurement item's two entries ──────────────────────────────────

/// A viewport settled over `state`, as [`settled`] settles one over the demo.
fn settled_over(mut state: AppState) -> (Viewer3D, egui::Context, AppState) {
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();
    for _ in 0..2 {
        run_frame(
            &mut viewer,
            &ctx,
            &mut state,
            vec![egui::Event::PointerMoved(OVER_A_POINT)],
            OVER_A_POINT,
            None,
            None,
        );
    }
    viewer.point_menu = None;
    (viewer, ctx, state)
}

/// With a measurement item focused, a right-click on a point offers *Set
/// Endpoint A Here* and *Set Endpoint B Here* after the point's own two;
/// choosing one reports that endpoint and the point. With none focused the two are not offered.
#[test]
fn a_focused_measurement_adds_the_set_endpoint_entries_to_the_point_menu() {
    use crate::annotations::distance::EndpointSide;
    use crate::bench::annotation::distance::set_endpoint_here_label;
    let (mut state, id) = crate::annotations::distance::fixture::referenced_state(Some("m"));
    state
        .put_measurement_on_bench(crate::annotations::distance::DistanceRef::new(id, 0))
        .unwrap();
    let (mut viewer, ctx, mut state) = settled_over(state);
    let point = PointRef::new(id, 0);
    let pick = Some(PickTarget::Point(point));

    viewer.endpoint_target = state.endpoint_target();
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    let offered: Vec<&str> = viewer.menu_entry_rects.iter().map(|(t, _)| *t).collect();
    assert_eq!(
        offered,
        [
            EDIT_ON_BENCH_LABEL,
            RETRIANGULATE_POINT_LABEL,
            NEW_MEASUREMENT_HERE_LABEL,
            set_endpoint_here_label(EndpointSide::A),
            set_endpoint_here_label(EndpointSide::B),
            SAVE_PATCH_LABEL,
        ]
    );
    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        None,
        set_endpoint_here_label(EndpointSide::B),
    );
    assert!(
        matches!(
            viewer.point_menu,
            Some(PointGesture::SetEndpointHere(spot, EndpointSide::B)) if spot.point == point
        ),
        "{:?}",
        viewer.point_menu
    );

    // The entry closed the menu; with no measurement item focused the next
    // one has the point's own two entries only.
    viewer.endpoint_target = None;
    viewer.point_menu = None;
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    let offered: Vec<&str> = viewer.menu_entry_rects.iter().map(|(t, _)| *t).collect();
    assert_eq!(
        offered,
        [
            EDIT_ON_BENCH_LABEL,
            RETRIANGULATE_POINT_LABEL,
            NEW_MEASUREMENT_HERE_LABEL,
            SAVE_PATCH_LABEL,
        ]
    );
}

/// The two entries are greyed, and a click on one asks for nothing, on a
/// point with no reference pixel; the point's own entries stay live.
#[test]
fn the_set_endpoint_entries_are_greyed_on_a_point_with_no_reference_pixel() {
    use crate::annotations::distance::EndpointSide;
    use crate::bench::annotation::distance::set_endpoint_here_label;
    let (mut state, id) = crate::annotations::distance::fixture::referenced_state(Some("m"));
    state
        .put_measurement_on_bench(crate::annotations::distance::DistanceRef::new(id, 0))
        .unwrap();
    let (mut viewer, ctx, mut state) = settled_over(state);
    viewer.endpoint_target = state.endpoint_target();
    // Point 1 has no reference observation.
    let point = PointRef::new(id, 1);
    let pick = Some(PickTarget::Point(point));
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    assert_eq!(viewer.menu_entry_rects.len(), 6);
    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        None,
        set_endpoint_here_label(EndpointSide::A),
    );
    assert_eq!(viewer.point_menu, None, "a greyed entry asked for its step");
    // The click closed the menu; the point's own entry, in a menu opened
    // again, still runs.
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    viewer.point_menu = None;
    choose_retriangulate(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        crate::state::edits::ALL_OBSERVATIONS_LABEL,
    );
    assert_eq!(
        viewer.point_menu,
        Some(PointGesture::Retriangulate(
            point,
            crate::state::edits::RetriangulateFit::AllObservations
        ))
    );
}

// ── New Measurement from Here ───────────────────────────────────────────

/// *New Measurement from Here* is offered on a point whether or not an item is
/// focused, after the point's own two entries, and choosing it asks for the
/// gesture on that point.
#[test]
fn the_point_menu_offers_new_measurement_from_here() {
    let (state, id) = crate::annotations::distance::fixture::referenced_state(Some("m"));
    let (mut viewer, ctx, mut state) = settled_over(state);
    viewer.measurement_start = state.measurement_start();
    let point = PointRef::new(id, 0);
    let pick = Some(PickTarget::Point(point));
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    let offered: Vec<&str> = viewer.menu_entry_rects.iter().map(|(t, _)| *t).collect();
    assert_eq!(
        offered,
        [
            EDIT_ON_BENCH_LABEL,
            RETRIANGULATE_POINT_LABEL,
            NEW_MEASUREMENT_HERE_LABEL,
            SAVE_PATCH_LABEL,
        ]
    );
    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        None,
        NEW_MEASUREMENT_HERE_LABEL,
    );
    assert!(
        matches!(
            viewer.point_menu,
            Some(PointGesture::NewMeasurementHere(spot)) if spot.point == point
        ),
        "{:?}",
        viewer.point_menu
    );
}

/// The entry is greyed, and a click on it asks for nothing, on a point with
/// no reference pixel and on a node whose bench refuses a step.
#[test]
fn new_measurement_from_here_is_greyed_where_it_cannot_start() {
    use crate::background::{Finished, Operation};
    let (state, id) = crate::annotations::distance::fixture::referenced_state(Some("m"));
    let (mut viewer, ctx, mut state) = settled_over(state);
    viewer.measurement_start = state.measurement_start();
    // Point 1 has no reference observation.
    let pick = Some(PickTarget::Point(PointRef::new(id, 1)));
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        None,
        NEW_MEASUREMENT_HERE_LABEL,
    );
    assert_eq!(viewer.point_menu, None, "a greyed entry asked for its step");

    // Point 0 has one, and a task holding the node greys it.
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    viewer.measurement_start = state.measurement_start();
    let pick = Some(PickTarget::Point(PointRef::new(id, 0)));
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        None,
        NEW_MEASUREMENT_HERE_LABEL,
    );
    assert_eq!(viewer.point_menu, None, "a greyed entry asked for its step");
}

// ── The spot under the pointer ──────────────────────────────────────────

/// A display transform that turns, moves and scales the node, so a reading
/// of the pointer that skips it lands elsewhere on the patch, or off it.
fn turned_moved_scaled() -> sfmtool_core::Se3Transform {
    sfmtool_core::Se3Transform::new(
        sfmtool_core::RotQuaternion::from_nalgebra(nalgebra::UnitQuaternion::from_euler_angles(
            0.4, -0.3, 1.1,
        )),
        Vector3::new(2.0, -1.0, 0.5),
        1.7,
    )
}

/// The measurement fixture's node under [`turned_moved_scaled`] in the Patches
/// style, settled, with the camera 3 units (in the reconstruction's own) in
/// front of point 0's patch and 20° off its normal, and the rect the viewport
/// occupies.
///
/// With `bitmaps` the fixture gains a constant grey patch bitmap per point, so
/// the node draws its points as surfels, as a file with bitmaps does; without,
/// it has patch frames and nothing to texture them with, and draws dots in the
/// Patches style.
fn facing_point_0(bitmaps: bool) -> (Viewer3D, egui::Context, AppState, ReconId, egui::Rect) {
    facing_point_0_with(bitmaps, |_| {})
}

/// [`facing_point_0`] with `edit` made to the bitmaps it adds, before the
/// node is built from the fixture.
fn facing_point_0_with(
    bitmaps: bool,
    edit: impl FnOnce(&mut ndarray::Array4<u8>),
) -> (Viewer3D, egui::Context, AppState, ReconId, egui::Rect) {
    let mut recon = crate::annotations::distance::fixture::referenced_reconstruction(Some("m"));
    if bitmaps {
        let points = recon.point_set.points.len();
        let mut grey = ndarray::Array4::from_elem((points, 8, 8, 4), 128u8);
        edit(&mut grey);
        recon.point_set.patch_bitmaps_y_x_rgba = Some(std::sync::Arc::new(grey));
    }
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(
        std::path::Path::new("measured.sfmr"),
        recon,
    ));
    state.set_node_transform(id, turned_moved_scaled()).unwrap();
    state.scene[0].point_style = crate::scene::PointStyle::Patches;
    assert_eq!(state.scene[0].draws_patches(), bitmaps);
    let (mut viewer, ctx, mut state) = settled_over(state);
    // Nothing turns the camera between frames.
    viewer.maintain_z_up = false;
    let node = state.node(id).unwrap();
    let transform = node.transform();
    let patch = node.edited().point(0).unwrap().patch_frame().unwrap();
    let centre = transform.apply_to_point(&patch.center);
    let turn = |v: Vector3<f64>| transform.rotation.rotate_vector(&v);
    let a = 20f64.to_radians();
    let off_normal = turn(patch.normal()) * a.cos() + turn(patch.u_axis) * a.sin();
    let up = turn(patch.v_axis);
    viewer.camera.world_up = up;
    viewer.camera.camera =
        Camera::look_at(centre + off_normal * (3.0 * transform.scale), centre, up);
    let mut rect = egui::Rect::NOTHING;
    run_bench_frame(
        &mut viewer,
        &ctx,
        &mut state,
        vec![egui::Event::PointerMoved(OVER_A_POINT)],
        OVER_A_POINT,
        None,
        None,
        None,
        &mut rect,
    );
    (viewer, ctx, state, id, rect)
}

/// Where the place `(s, t)` of point 0's patch, drawn `scale` times its
/// stored size, is on screen: through the node's transform and the camera.
fn on_screen(
    viewer: &Viewer3D,
    state: &AppState,
    id: ReconId,
    rect: egui::Rect,
    [s, t]: [f64; 2],
    scale: f64,
) -> egui::Pos2 {
    let node = state.node(id).unwrap();
    let patch = node.edited().point(0).unwrap().patch_frame().unwrap();
    let place = node
        .transform()
        .apply_to_point(&patch.to_world(s * scale, t * scale));
    viewer
        .camera
        .project_homogeneous(place.coords, 1.0, rect)
        .expect("the patch is in front of the camera")
}

/// Press and release the right button at `pos`: a click there, settled as
/// [`right_click`] settles it.
fn right_click_at(
    viewer: &mut Viewer3D,
    ctx: &egui::Context,
    state: &mut AppState,
    pos: egui::Pos2,
    pick: Option<PickTarget>,
) {
    for events in [
        vec![egui::Event::PointerMoved(pos)],
        vec![secondary(pos, true)],
        vec![secondary(pos, false)],
        Vec::new(),
        Vec::new(),
    ] {
        run_frame(viewer, ctx, state, events, pos, pick, None);
    }
}

/// The texel the menu stands on, after a right-click.
fn menu_texel(viewer: &Viewer3D) -> Option<[f64; 2]> {
    match viewer.menu_target {
        Some(MenuTarget::Point(spot)) => spot.texel,
        other => panic!("the menu is not on a point: {other:?}"),
    }
}

fn assert_texel_near(texel: Option<[f64; 2]>, [s, t]: [f64; 2]) {
    let [hs, ht] = texel.unwrap_or_else(|| panic!("no texel, against ({s}, {t})"));
    assert!(
        (hs - s).abs() < 1e-3 && (ht - t).abs() < 1e-3,
        "({hs}, {ht}) against ({s}, {t})"
    );
}

/// Endpoint `k` of the measurement item `label` resolves to point 0 near
/// texel `(s, t)` of its patch.
fn assert_endpoint_on_point_0(state: &AppState, id: ReconId, label: &str, k: usize, st: [f64; 2]) {
    use sfmtool_core::reconstruction::measurement_endpoint::{
        resolve_measurement_endpoint, MeasurementEndpointOptions,
    };
    let item = state.bench_measurement(id, label).expect("on the bench");
    let endpoint = item.as_distance().unwrap().endpoints[k].expect("the endpoint is placed");
    // Point 0's reference observation is in image 1.
    assert_eq!(endpoint.image, 1);
    let resolved = resolve_measurement_endpoint(
        state.node(id).unwrap().edited(),
        endpoint.image,
        endpoint.pixel,
        &MeasurementEndpointOptions::default(),
    )
    .expect("the endpoint resolves");
    assert_eq!(resolved.chosen().point, 0);
    assert_texel_near(Some(resolved.chosen().patch_coords), st);
}

/// A right-click at an off-centre spot of a point's patch, under a display
/// transform, records that spot's texel on the frame the menu opens; *New
/// Measurement from Here* chosen after the pointer has moved onto the entry
/// carries that texel, and the measurement it starts has endpoint A at the
/// pixel of the reference image that shows the spot, which resolves back to
/// the point at that texel.
#[test]
fn new_measurement_from_here_starts_at_the_spot_right_clicked() {
    let (mut viewer, ctx, mut state, id, rect) = facing_point_0(true);
    viewer.measurement_start = state.measurement_start();
    let point = PointRef::new(id, 0);
    let pick = Some(PickTarget::Point(point));
    let spot = [0.55, -0.35];
    let at = on_screen(&viewer, &state, id, rect, spot, 1.0);
    right_click_at(&mut viewer, &ctx, &mut state, at, pick);
    assert_texel_near(menu_texel(&viewer), spot);
    let opened = menu_texel(&viewer);

    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        None,
        NEW_MEASUREMENT_HERE_LABEL,
    );
    let entry = viewer
        .menu_entry_rects
        .iter()
        .find(|(text, _)| *text == NEW_MEASUREMENT_HERE_LABEL)
        .map_or(at, |(_, r)| r.center());
    let gesture = viewer.point_menu.expect("the entry asked for its step");
    assert_eq!(
        gesture,
        PointGesture::NewMeasurementHere(PointSpot {
            point,
            texel: opened
        }),
        "the entry carries the texel of the frame the menu opened on, not of \
         the pointer on the entry at {entry:?}"
    );

    state.apply_point_gesture(gesture, crate::dock::Tab::Viewer3D);
    let label = state
        .focused_measurement_label(id)
        .expect("a measurement item is focused")
        .to_string();
    assert_endpoint_on_point_0(&state, id, &label, 0, spot);
}

/// The texel is the one under the click, though the menu opens on the pick
/// read back after it and the pointer has moved on by then: a right-click
/// made with the move onto the spot, then the pointer moved to another spot
/// of the same patch while the read is on its way.
#[test]
fn the_texel_is_read_where_the_right_click_landed_not_where_the_pointer_went() {
    let (mut viewer, ctx, mut state, id, rect) = facing_point_0(true);
    let point = PointRef::new(id, 0);
    let spot = [0.55, -0.35];
    let at = on_screen(&viewer, &state, id, rect, spot, 1.0);
    let later = on_screen(&viewer, &state, id, rect, [-0.5, 0.4], 1.0);
    let clicked = super::texture_pixel(at, rect, ctx.pixels_per_point());
    let read = |pixel: [u32; 2]| Some((pixel == clicked).then_some(PickTarget::Point(point)));
    let mut seen = egui::Rect::NOTHING;
    for (events, pointer) in [
        (
            vec![
                egui::Event::PointerMoved(at),
                secondary(at, true),
                secondary(at, false),
            ],
            at,
        ),
        (vec![egui::Event::PointerMoved(later)], later),
        (Vec::new(), later),
        (Vec::new(), later),
    ] {
        run_reading_frame(
            &mut viewer,
            &ctx,
            &mut state,
            events,
            pointer,
            None,
            &read,
            None,
            None,
            &mut seen,
        );
    }
    assert_eq!(seen, rect, "the viewport moved under the test");
    assert_texel_near(menu_texel(&viewer), spot);
}

/// *Set Endpoint A Here* and *Set Endpoint B Here* each set their endpoint to
/// the pixel that shows the spot the menu was opened on.
#[test]
fn the_set_endpoint_entries_take_the_spot_right_clicked() {
    use crate::annotations::distance::EndpointSide;
    use crate::bench::annotation::distance::set_endpoint_here_label;
    let (mut viewer, ctx, mut state, id, rect) = facing_point_0(true);
    state
        .put_measurement_on_bench(crate::annotations::distance::DistanceRef::new(id, 0))
        .unwrap();
    let label = state.focused_measurement_label(id).unwrap().to_string();
    let point = PointRef::new(id, 0);
    let pick = Some(PickTarget::Point(point));
    for (side, k, spot) in [
        (EndpointSide::A, 0, [-0.7, 0.45]),
        (EndpointSide::B, 1, [0.3, 0.8]),
    ] {
        viewer.endpoint_target = state.endpoint_target();
        let at = on_screen(&viewer, &state, id, rect, spot, 1.0);
        right_click_at(&mut viewer, &ctx, &mut state, at, pick);
        assert_texel_near(menu_texel(&viewer), spot);
        let opened = menu_texel(&viewer);
        viewer.point_menu = None;
        click_entry(
            &mut viewer,
            &ctx,
            &mut state,
            pick,
            None,
            set_endpoint_here_label(side),
        );
        let gesture = viewer.point_menu.expect("the entry asked for its step");
        assert_eq!(
            gesture,
            PointGesture::SetEndpointHere(
                PointSpot {
                    point,
                    texel: opened
                },
                side
            )
        );
        state.apply_point_gesture(gesture, crate::dock::Tab::Viewer3D);
        assert_endpoint_on_point_0(&state, id, &label, k, spot);
    }
}

/// The menu stands on the point's centre, and its entries take the
/// reference pixel, where the pointer is not on the drawn square: off its
/// edge on the point's dot, with the node's points drawn as dots, and at zero
/// patch opacity. A surfel drawn larger shows each texel farther out.
#[test]
fn the_point_menu_takes_the_point_s_centre_off_its_drawn_square() {
    let (mut viewer, ctx, mut state, id, rect) = facing_point_0(true);
    viewer.measurement_start = state.measurement_start();
    let point = PointRef::new(id, 0);
    let pick = Some(PickTarget::Point(point));

    // Past the square's edge, where the pick still names the point.
    let at = on_screen(&viewer, &state, id, rect, [1.3, 0.0], 1.0);
    right_click_at(&mut viewer, &ctx, &mut state, at, pick);
    assert_eq!(menu_texel(&viewer), None);
    viewer.point_menu = None;
    click_entry(
        &mut viewer,
        &ctx,
        &mut state,
        pick,
        None,
        NEW_MEASUREMENT_HERE_LABEL,
    );
    let gesture = viewer.point_menu.expect("the entry asked for its step");
    assert_eq!(
        gesture,
        PointGesture::NewMeasurementHere(PointSpot::centre(point))
    );
    state.apply_point_gesture(gesture, crate::dock::Tab::Viewer3D);
    let label = state.focused_measurement_label(id).unwrap().to_string();
    let a = state
        .bench_measurement(id, &label)
        .unwrap()
        .as_distance()
        .unwrap()
        .endpoints[0]
        .unwrap();
    let reference =
        crate::annotations::distance::reference_pixel(state.node(id).unwrap().edited(), 0).unwrap();
    assert_eq!((a.image, a.pixel), (reference.image, reference.pixel));

    // On the square, read at the size the surfel is drawn.
    let inside = on_screen(&viewer, &state, id, rect, [0.5, 0.5], 1.0);
    right_click_at(&mut viewer, &ctx, &mut state, inside, pick);
    assert_texel_near(menu_texel(&viewer), [0.5, 0.5]);
    viewer.surfel_scale = Some(2.0);
    right_click_at(&mut viewer, &ctx, &mut state, inside, pick);
    assert_texel_near(menu_texel(&viewer), [0.25, 0.25]);

    // No surfel is drawn at zero opacity, nor in the Dots style.
    viewer.surfel_scale = None;
    right_click_at(&mut viewer, &ctx, &mut state, inside, pick);
    assert_eq!(menu_texel(&viewer), None);
    viewer.surfel_scale = Some(1.0);
    state.scene[0].point_style = crate::scene::PointStyle::Dots;
    right_click_at(&mut viewer, &ctx, &mut state, inside, pick);
    assert_eq!(menu_texel(&viewer), None);
}

/// A node in the Patches style with patch frames and no bitmaps draws its
/// points as dots, so a right-click on the place its square would cover
/// takes the point's centre.
#[test]
fn a_patches_node_with_no_bitmaps_takes_the_point_s_centre() {
    let (mut viewer, ctx, mut state, id, rect) = facing_point_0(false);
    let pick = Some(PickTarget::Point(PointRef::new(id, 0)));
    let inside = on_screen(&viewer, &state, id, rect, [0.5, 0.5], 1.0);
    right_click_at(&mut viewer, &ctx, &mut state, inside, pick);
    assert_eq!(menu_texel(&viewer), None);
}

/// A point whose own bitmap row is all zeros, as a file writes where the
/// reference rule picks no observation, gets no surfel in a node that draws
/// patches and is drawn as a dot, so a right-click on the place its square
/// would cover takes the point's centre.
#[test]
fn a_point_with_an_empty_bitmap_row_takes_its_centre() {
    let (mut viewer, ctx, mut state, id, rect) = facing_point_0_with(true, |bitmaps| {
        bitmaps.index_axis_mut(ndarray::Axis(0), 0).fill(0);
    });
    let point = state.node(id).unwrap().edited().point(0).unwrap();
    assert!(point.patch_frame().is_some(), "point 0 keeps its frame");
    let pick = Some(PickTarget::Point(PointRef::new(id, 0)));
    let inside = on_screen(&viewer, &state, id, rect, [0.5, 0.5], 1.0);
    right_click_at(&mut viewer, &ctx, &mut state, inside, pick);
    assert_eq!(menu_texel(&viewer), None);
}

// ── Save Patch ──────────────────────────────────────────────────────────

/// *Save Patch...* is the point menu's last entry. On a point with a patch
/// frame it is live, even while a task holds the node, since saving changes
/// nothing, and choosing it asks for the save on that point; on the point
/// with no patch frame it is drawn greyed and a click on it asks for
/// nothing.
#[test]
fn save_patch_is_live_on_a_point_with_a_patch_frame_and_greyed_without_one() {
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(crate::test_support::framed(16)));
    let (mut viewer, ctx, mut state) = settled_over(state);
    let busy = Some("A task is running on this reconstruction.");

    let point = PointRef::new(id, 7);
    let pick = Some(PickTarget::Point(point));
    right_click(&mut viewer, &ctx, &mut state, pick, busy);
    assert_eq!(offered(&viewer).last(), Some(&SAVE_PATCH_LABEL));
    viewer.point_menu = None;
    click_entry(&mut viewer, &ctx, &mut state, pick, busy, SAVE_PATCH_LABEL);
    assert_eq!(viewer.point_menu, Some(PointGesture::SavePatch(point)));

    let frameless = PointRef::new(id, crate::test_support::FRAMELESS_POINT);
    let pick = Some(PickTarget::Point(frameless));
    viewer.point_menu = None;
    right_click(&mut viewer, &ctx, &mut state, pick, None);
    assert_eq!(offered(&viewer).last(), Some(&SAVE_PATCH_LABEL));
    viewer.point_menu = None;
    click_entry(&mut viewer, &ctx, &mut state, pick, None, SAVE_PATCH_LABEL);
    assert_eq!(viewer.point_menu, None, "a greyed entry asked for the save");
}

/// `Z` with the image held for Move Camera selected is refused, as `Home` and
/// Zoom to Fit are: looking through the image again would ease the viewport
/// back onto the stored pose and drop the move with no word, which is
/// `Escape`'s to do. The viewport stays at the pending pose, in camera view,
/// with the camera in hand.
#[test]
fn z_on_the_held_camera_is_refused_and_keeps_the_move() {
    let (mut viewer, ctx, mut state) = settled();
    let id = state.selected_recon.expect("a selected reconstruction");
    let image = crate::scene::ImageRef::new(id, 3);
    state.select_image(Some(image));
    viewer
        .jump_to_camera_view(image, &state.scene[0])
        .expect("a posed image is looked through");
    crate::camera_lock::enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(45.0, 10.0);
    let position = viewer.camera.camera.position;
    let orientation = viewer.camera.camera.orientation;

    let z = egui::Event::Key {
        key: egui::Key::Z,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        vec![z],
        OVER_A_POINT,
        None,
        None,
    );

    assert!(viewer.camera_lock.is_some(), "the held camera was let go");
    assert!(viewer.camera_view.is_some(), "Z left camera view");
    assert!(
        viewer.transition_end().is_none(),
        "a transition was started"
    );
    assert_eq!(viewer.camera.camera.position, position);
    assert_eq!(viewer.camera.camera.orientation, orientation);
    let newest = state.action_log.entries().last().expect("a log entry");
    assert!(newest.failed, "{}", newest.text);
    assert_eq!(newest.text, super::LOOK_LOCK_REFUSAL);
}

// ── Images with no pose ─────────────────────────────────────────────────

/// The demo reconstruction with image `UNPOSED` given a NaN translation, which
/// is how a `.sfmr` row marks an image with no pose.
const UNPOSED: usize = 3;

fn with_an_unposed_image() -> (SceneNode, ImageRef, ImageRef) {
    let mut recon = SfmrReconstruction::demo(64);
    recon.image_set.images[UNPOSED].translation_xyz = Vector3::new(f64::NAN, 0.0, 0.0);
    let node = SceneNode::demo(recon);
    let posed = ImageRef::new(node.id, 0);
    let unposed = ImageRef::new(node.id, UNPOSED);
    (node, posed, unposed)
}

/// Whether the viewport camera's position and orientation are finite.
fn finite_camera(viewer: &Viewer3D) -> bool {
    viewer.camera.camera.position.iter().all(|c| c.is_finite())
        && viewer
            .camera
            .camera
            .orientation
            .coords
            .iter()
            .all(|c| c.is_finite())
}

/// Every look-through entry on `Viewer3D` refuses an image with no pose in
/// the shared check's words, naming the image, and leaves the viewport as it
/// was rather than putting it at NaN.
#[test]
fn every_look_through_entry_refuses_an_image_with_no_pose() {
    let (node, posed, unposed) = with_an_unposed_image();
    let name = node.recon().image_set.images[UNPOSED].name.clone();
    let why = super::look_through_refusal(&node, unposed).expect("no pose");
    assert!(why.contains(&name) && why.contains("no pose"), "{why}");
    assert_eq!(super::look_through_refusal(&node, posed), None);

    let mut log = crate::action_log::ActionLog::default();
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1600, 900];
    let position = viewer.camera.camera.position;

    // The animated entries: from free navigation, and toward a feature.
    viewer.enter_camera_view(unposed, &node, 0.0, &mut log);
    assert!(
        viewer.transition_end().is_none(),
        "a transition was started"
    );
    assert_eq!(viewer.camera.camera.position, position);
    let newest = log.entries().last().expect("a refusal row");
    assert!(newest.failed, "{}", newest.text);
    assert_eq!(newest.text, why);
    let rows = log.entries().len();
    viewer.look_through_toward_feature(unposed, &node, [10.0, 10.0], 0.0, &mut log);
    assert!(
        viewer.transition_end().is_none(),
        "a transition was started"
    );
    assert_eq!(log.entries().len(), rows + 1);
    assert!(log.entries().last().expect("a refusal row").failed);

    // The immediate entries the MCP surface and Move Camera use.
    assert_eq!(viewer.jump_to_camera_view(unposed, &node), Err(why.clone()));
    assert_eq!(
        viewer.jump_through_toward_feature(unposed, &node, [10.0, 10.0]),
        Err(why.clone())
    );
    assert!(viewer.camera_view.is_none());
    assert_eq!(viewer.camera.camera.position, position);

    // From camera view of a posed image: the animated switch keeps the view
    // it is in.
    viewer
        .jump_to_camera_view(posed, &node)
        .expect("a posed image is looked through");
    let looking_from = viewer.camera.camera.position;
    viewer.animated_switch_camera_view(unposed, &node, 0.0, &mut log);
    assert!(
        viewer.transition_end().is_none(),
        "a transition was started"
    );
    assert_eq!(viewer.camera_view.as_ref().map(|v| v.image), Some(posed));
    assert_eq!(viewer.camera.camera.position, looking_from);
    assert!(log.entries().last().expect("a refusal row").failed);
    assert!(finite_camera(&viewer));
}

/// A step with `,`/`.`, `[`/`]` or playback onto an image with no pose leaves
/// camera view where the viewport stands, so the next step goes on from the
/// selection rather than coming back to the refused image.
#[test]
fn a_step_onto_an_image_with_no_pose_leaves_camera_view() {
    let (node, posed, unposed) = with_an_unposed_image();
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1600, 900];
    viewer
        .jump_to_camera_view(posed, &node)
        .expect("a posed image is looked through");
    let looking_from = viewer.camera.camera.position;

    let why = viewer
        .switch_camera_view(unposed, &node)
        .expect_err("an image with no pose was stepped onto");
    assert!(
        why.contains("no pose") && why.ends_with("Left camera view."),
        "{why}"
    );
    assert!(viewer.camera_view.is_none(), "camera view was kept");
    assert_eq!(viewer.camera.camera.position, looking_from);
    assert!(finite_camera(&viewer));

    // Outside camera view a step moves nothing and refuses nothing.
    assert_eq!(viewer.switch_camera_view(unposed, &node), Ok(()));
}

/// `Z` with an image that has no pose selected is refused with a failed row
/// naming the image, and the viewport stays where it was.
#[test]
fn z_on_an_image_with_no_pose_is_refused() {
    let (mut viewer, ctx, mut state) = settled();
    let id = state.selected_recon.expect("a selected reconstruction");
    state.scene[0].recon_mut().image_set.images[UNPOSED].translation_xyz =
        Vector3::new(f64::NAN, 0.0, 0.0);
    let name = state.scene[0].recon().image_set.images[UNPOSED]
        .name
        .clone();
    state.select_image(Some(ImageRef::new(id, UNPOSED)));
    let position = viewer.camera.camera.position;

    let z = egui::Event::Key {
        key: egui::Key::Z,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        vec![z],
        OVER_A_POINT,
        None,
        None,
    );

    assert!(viewer.camera_view.is_none(), "Z entered camera view");
    assert!(
        viewer.transition_end().is_none(),
        "a transition was started"
    );
    assert_eq!(viewer.camera.camera.position, position);
    let newest = state.action_log.entries().last().expect("a log entry");
    assert!(newest.failed, "{}", newest.text);
    assert!(newest.text.contains(&name), "{}", newest.text);
}

// ── A camera-view step waits for its photograph ─────────────────────────

/// Where looking through image `index` of `node` puts the viewport camera.
fn camera_position_of(node: &SceneNode, index: usize) -> Point3<f64> {
    super::transformed_pose(&node.recon().image_set.images[index], node.transform()).1
}

/// A step records the image it goes to and leaves the camera where it is,
/// camera view on the image stepped from; finishing it moves the camera onto
/// the image, with the relative orientation kept, and ends the wait. A second
/// step replaces the first and a step back to the image shown ends it.
#[test]
fn a_step_moves_the_camera_only_when_it_is_finished() {
    let node = SceneNode::demo(SfmrReconstruction::demo(64));
    let image = |index| ImageRef::new(node.id, index);
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1600, 900];
    viewer
        .jump_to_camera_view(image(0), &node)
        .expect("a posed image is looked through");
    let shown = viewer.camera.camera.position;
    assert_eq!(shown, camera_position_of(&node, 0));
    let orientation = viewer.camera.camera.orientation;

    assert_eq!(viewer.switch_camera_view(image(1), &node), Ok(()));
    assert_eq!(
        viewer.switching_to().map(|target| target.image),
        Some(image(1))
    );
    assert_eq!(viewer.camera.camera.position, shown, "the camera moved");
    assert_eq!(viewer.camera.camera.orientation, orientation);
    let view = viewer.camera_view.as_ref().expect("still in camera view");
    assert_eq!(view.image, image(0));
    assert_eq!(view.target(), image(1));

    // A second step replaces the first; one back to the image shown ends it.
    assert_eq!(viewer.switch_camera_view(image(2), &node), Ok(()));
    assert_eq!(
        viewer.switching_to().map(|target| target.image),
        Some(image(2))
    );
    assert_eq!(viewer.switch_camera_view(image(0), &node), Ok(()));
    assert_eq!(viewer.switching_to(), None);
    assert_eq!(viewer.camera.camera.position, shown);

    assert_eq!(viewer.switch_camera_view(image(2), &node), Ok(()));
    viewer.finish_camera_view_switch(&node);
    assert_eq!(viewer.switching_to(), None);
    assert_eq!(viewer.camera.camera.position, camera_position_of(&node, 2));
    let view = viewer.camera_view.as_ref().expect("still in camera view");
    assert_eq!(view.image, image(2));
    // Looking straight through image 0 is looking straight through image 2.
    let (pose_2, _) = super::transformed_pose(&node.recon().image_set.images[2], node.transform());
    assert!(viewer.camera.camera.orientation.angle_to(&pose_2) < 1e-9);
}

/// Leaving camera view, entering it again on another image and an animated
/// switch all end a waiting step; so does finishing it on a node that no
/// longer holds the image under its name, which leaves the camera where it
/// is.
#[test]
fn a_waiting_step_ends_with_the_camera_view_it_was_made_in() {
    let node = SceneNode::demo(SfmrReconstruction::demo(64));
    let image = |index| ImageRef::new(node.id, index);
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1600, 900];
    let mut log = crate::action_log::ActionLog::default();
    let step = |viewer: &mut Viewer3D| {
        viewer
            .jump_to_camera_view(image(0), &node)
            .expect("a posed image is looked through");
        viewer.switch_camera_view(image(1), &node).unwrap();
        assert!(viewer.switching_to().is_some());
    };

    step(&mut viewer);
    viewer.leave_camera_view();
    assert!(viewer.camera_view.is_none());
    viewer.jump_to_camera_view(image(3), &node).unwrap();
    assert_eq!(viewer.switching_to(), None, "came back with camera view");

    step(&mut viewer);
    viewer.jump_to_camera_view(image(3), &node).unwrap();
    assert_eq!(viewer.switching_to(), None, "kept by a jump");

    step(&mut viewer);
    viewer.animated_switch_camera_view(image(4), &node, 0.0, &mut log);
    assert_eq!(viewer.switching_to(), None, "kept by an animated switch");

    // A version that gave image 1's index to another image.
    step(&mut viewer);
    let mut renamed = SfmrReconstruction::demo(64);
    renamed.image_set.images[1].name = "another_image.jpg".to_string();
    let mut renamed = SceneNode::demo(renamed);
    renamed.id = node.id;
    let position = viewer.camera.camera.position;
    viewer.finish_camera_view_switch(&renamed);
    assert_eq!(viewer.switching_to(), None);
    assert_eq!(viewer.camera.camera.position, position, "the camera moved");
    assert_eq!(viewer.camera_view.as_ref().map(|v| v.image), Some(image(0)));
}

/// A step from a camera view whose turn is still easing lands the turn
/// first, so the step is not undone when the turn ends.
#[test]
fn a_step_during_a_turn_in_camera_view_is_kept_when_the_turn_ends() {
    let node = SceneNode::demo(SfmrReconstruction::demo(64));
    let image = |index| ImageRef::new(node.id, index);
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1600, 900];
    viewer.jump_to_camera_view(image(0), &node).unwrap();
    // Far to the right, outside the middle of the view.
    let aside = viewer.camera.camera.orientation.inverse() * Vector3::new(1.0, 0.0, -0.2);
    assert!(viewer.turn_toward_bearing(aside, 0.0));
    assert!(viewer.in_transition());

    viewer.switch_camera_view(image(1), &node).unwrap();
    assert!(!viewer.in_transition(), "the turn was left running");
    assert_eq!(
        viewer.switching_to().map(|target| target.image),
        Some(image(1))
    );
}
