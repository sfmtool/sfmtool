// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless tests for the viewport HUD and the input arbitration around it.
//!
//! egui needs no GPU to lay out a frame, so these drive the real thing:
//! `show_hud` followed by `Viewer3D::show`, through `Context::run_ui`, exactly
//! as `dock.rs` calls them. The assertions target what the HUD *decides* — is
//! it expanded, which sections did it draw, what rect did it claim — and what
//! the viewport does with pointer and keyboard input while the HUD is in the
//! way.
//!
//! Note that egui resolves hover, clicks and drags against the widget rects
//! registered on the *previous* pass, and an `Area` only settles at its
//! anchored position on its second frame. Every helper here therefore runs
//! several frames and only trusts the state left behind by the last one.

use std::sync::Arc;

use eframe::egui;
use ndarray::{Array2, Array4};
use sfmtool_core::SfmrReconstruction;

use super::section_id;
use crate::platform::ScrollInput;
use crate::scene::{ImageRef, PointStyle, ReconId, SceneNode};
use crate::state::AppState;
use crate::viewer_3d::display::{Field, FieldValue};
use crate::viewer_3d::Viewer3D;

const VIEWPORT: egui::Vec2 = egui::vec2(1200.0, 800.0);

// ── Fixtures ────────────────────────────────────────────────────────────

/// App state holding a plain demo reconstruction — no patch frames, so the
/// Patches section must stay away.
fn demo_state() -> AppState {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(64)));
    state
}

/// The id of the one node `demo_state` loads.
fn recon_id(state: &AppState) -> ReconId {
    state.selected_recon.expect("a selected reconstruction")
}

/// The same, plus the patch half-vectors and bitmaps the surfel pass needs,
/// and drawn in the Patches style, so the Patches section turns on. The values
/// are arbitrary — nothing here renders them, only `draws_patches` looks.
fn patch_state() -> AppState {
    let mut state = demo_state();
    let recon = state.scene[0].recon_mut();
    let n = recon.point_set.points.len();
    recon.point_set.patch_u_halfvec_xyz = Some(Array2::<f32>::from_elem((n, 3), 0.1));
    recon.point_set.patch_v_halfvec_xyz = Some(Array2::<f32>::from_elem((n, 3), 0.1));
    recon.point_set.patch_bitmaps_y_x_rgba =
        Some(Arc::new(Array4::<u8>::from_elem((n, 8, 8, 4), 200)));
    state.scene[0].point_style = PointStyle::Patches;
    state
}

/// Somewhere no widget and no viewport rect reaches, so a frame that does not
/// say where the pointer is is a frame with the pointer out of the way.
const POINTER_PARKED: egui::Pos2 = egui::pos2(-100.0, -100.0);

/// One frame of input.
struct Frame {
    events: Vec<egui::Event>,
    pointer: egui::Pos2,
    /// Simulate a widget holding the keyboard (a `DragValue` being typed into).
    grab_keyboard: bool,
    viewport: Option<egui::Vec2>,
}

impl Frame {
    fn new() -> Self {
        Self {
            events: Vec::new(),
            pointer: POINTER_PARKED,
            grab_keyboard: false,
            viewport: None,
        }
    }

    fn at(mut self, pos: egui::Pos2) -> Self {
        self.pointer = pos;
        self.events.push(egui::Event::PointerMoved(pos));
        self
    }

    fn button(mut self, pos: egui::Pos2, pressed: bool) -> Self {
        self.pointer = pos;
        self.events.push(egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        });
        self
    }

    fn wheel(mut self, delta: egui::Vec2) -> Self {
        self.events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta,
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: egui::Modifiers::default(),
        });
        self
    }

    fn key_down(mut self, key: egui::Key) -> Self {
        self.events.push(egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::default(),
        });
        self
    }

    fn key_up(mut self, key: egui::Key) -> Self {
        self.events.push(egui::Event::Key {
            key,
            physical_key: None,
            pressed: false,
            repeat: false,
            modifiers: egui::Modifiers::default(),
        });
        self
    }

    /// Press Alt. egui keeps the modifiers a `ModifiersChanged` event set until
    /// the next one, so Alt stays held until [`Self::releasing_alt`].
    fn holding_alt(mut self) -> Self {
        self.events
            .push(egui::Event::ModifiersChanged(egui::Modifiers::ALT));
        self
    }

    /// Let go of Alt, and of every other modifier.
    fn releasing_alt(mut self) -> Self {
        self.events
            .push(egui::Event::ModifiersChanged(egui::Modifiers::NONE));
        self
    }

    fn grabbing_keyboard(mut self) -> Self {
        self.grab_keyboard = true;
        self
    }

    fn sized(mut self, size: egui::Vec2) -> Self {
        self.viewport = Some(size);
        self
    }
}

/// Run one frame of the app-level `,` / `.` step, `show_hud` and
/// `Viewer3D::show`, wired the way `app.rs` and `dock.rs` wire them.
///
/// The step is in here because it is the one binding of the three that is no
/// longer the viewport's own, and the keyboard arbitration it answers to is the
/// arbitration this module is about.
fn run_frame(viewer: &mut Viewer3D, ctx: &egui::Context, state: &mut AppState, frame: Frame) {
    let size = frame.viewport.unwrap_or(VIEWPORT);
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), size)),
        events: frame.events,
        ..Default::default()
    };
    // `platform::pointer_in_rect` does not read egui's pointer — on Windows it
    // reads the position the window's pointer messages last recorded — so the
    // test has to place it there too, or every geometric gate would see the
    // pointer parked at the origin.
    crate::platform::set_test_pointer_pos(Some(frame.pointer));
    let grab_keyboard = frame.grab_keyboard;
    crate::test_support::run_frame_headless(ctx, input, |ui| {
        draw(ui, viewer, state, grab_keyboard);
    });
}

/// The input for a frame with nothing happening in it.
fn quiet_input() -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), VIEWPORT)),
        ..Default::default()
    }
}

/// One frame's UI: the body [`run_frame`] runs, apart so that a test can run it
/// through `painted_text_rects` to find where a label was drawn.
fn draw(ui: &mut egui::Ui, viewer: &mut Viewer3D, state: &mut AppState, grab_keyboard: bool) {
    if grab_keyboard {
        ui.ctx()
            .memory_mut(|m| m.request_focus(egui::Id::unique("a_widget_being_typed_into")));
    }
    let scroll_input = ScrollInput::from_ctx(ui.ctx(), false);
    if !ui.ctx().egui_wants_keyboard_input() {
        viewer.handle_image_step(ui, state);
    }
    egui::CentralPanel::default().show(ui, |ui| {
        viewer.show_hud(ui, state, Some((1, 2, 3, 4)), true);
        // The node borrows only `state.scene`, so the rest of `AppState`
        // stays reachable alongside it — the same split `dock.rs` relies on.
        let node = &state.scene[0];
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
            None,
            None,
            None,
            &mut state.action_log,
        );
    });
}

/// Two settling frames: one to register widget rects, one for the HUD's `Area`
/// to reach its anchored position. Also absorbs the initial zoom-to-fit, so a
/// camera snapshot taken afterwards is stable.
fn warm_up(viewer: &mut Viewer3D, ctx: &egui::Context, state: &mut AppState) {
    for _ in 0..2 {
        run_frame(viewer, ctx, state, Frame::new());
    }
}

/// Hover, press, release at `pos` — the three frames egui needs to register a
/// click on a widget.
fn click_at(viewer: &mut Viewer3D, ctx: &egui::Context, state: &mut AppState, pos: egui::Pos2) {
    run_frame(viewer, ctx, state, Frame::new().at(pos));
    run_frame(viewer, ctx, state, Frame::new().button(pos, true));
    run_frame(viewer, ctx, state, Frame::new().button(pos, false));
}

/// A viewer + context + state that have already settled, with the HUD
/// expanded: it starts collapsed to its gear, and most tests here are about
/// the panel's controls.
fn settled(state: &mut AppState) -> (Viewer3D, egui::Context) {
    let mut viewer = Viewer3D::new();
    viewer.hud_open = true;
    let ctx = egui::Context::default();
    warm_up(&mut viewer, &ctx, state);
    (viewer, ctx)
}

/// Everything about the camera that any input path in this file can move.
#[derive(PartialEq, Debug)]
struct CameraSnapshot {
    position: [f64; 3],
    orientation: [f64; 4],
    distance: f64,
    fov: f64,
}

fn snapshot(viewer: &Viewer3D) -> CameraSnapshot {
    let p = viewer.camera.camera.position;
    let q = viewer.camera.camera.orientation;
    CameraSnapshot {
        position: [p.x, p.y, p.z],
        orientation: [q.w, q.i, q.j, q.k],
        distance: viewer.camera.camera.target_distance,
        fov: viewer.camera.fov,
    }
}

/// A point comfortably inside the HUD.
fn inside_hud(viewer: &Viewer3D) -> egui::Pos2 {
    viewer.hud_rect.expect("the HUD was built").center()
}

/// A point in the viewport well clear of the HUD and of the axis gizmo.
fn inside_viewport() -> egui::Pos2 {
    egui::pos2(400.0, 400.0)
}

// ── The egui behaviour the arbitration rests on ─────────────────────────

/// The spec leaves one rule resting on egui internals rather than our own
/// geometry: an `Area` on a higher layer is supposed to claim the pointer, so
/// the `allocate_painter` response underneath reports neither drag nor click.
/// It does hold in egui 0.34 — this pins it, because if it ever stops holding
/// the viewport would start orbiting while the user drags a HUD slider.
#[test]
fn an_area_on_a_higher_layer_swallows_drag_and_click_from_the_painter_beneath() {
    struct Probe {
        dragged: bool,
        clicked: bool,
        hovered: bool,
        area: egui::Rect,
    }

    fn probe_frame(ctx: &egui::Context, events: Vec<egui::Event>, with_area: bool) -> Probe {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), VIEWPORT)),
            events,
            ..Default::default()
        };
        let mut probe = Probe {
            dragged: false,
            clicked: false,
            hovered: false,
            area: egui::Rect::NOTHING,
        };
        crate::test_support::run_frame_headless(ctx, input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                if with_area {
                    let area = egui::Area::new(egui::Id::unique("probe"))
                        .order(egui::Order::Middle)
                        .fixed_pos(egui::pos2(900.0, 20.0))
                        .show(ui.ctx(), |ui| {
                            ui.set_width(180.0);
                            egui::Frame::popup(ui.style()).show(ui, |ui| ui.label("hud"));
                        });
                    probe.area = area.response.rect;
                }
                let (response, _) =
                    ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
                probe.dragged = response.dragged();
                probe.clicked = response.clicked();
                probe.hovered = response.hovered();
            });
        });
        probe
    }

    fn press(pos: egui::Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        }
    }

    for with_area in [false, true] {
        let ctx = egui::Context::default();
        probe_frame(&ctx, vec![], with_area);
        let probe = probe_frame(&ctx, vec![], with_area);
        // Aim at the middle of where the area settled (or the same spot with no
        // area at all, as the control).
        let start = if with_area {
            probe.area.center()
        } else {
            egui::pos2(950.0, 40.0)
        };
        let end = start + egui::vec2(40.0, 40.0);

        probe_frame(&ctx, vec![egui::Event::PointerMoved(start)], with_area);
        probe_frame(
            &ctx,
            vec![egui::Event::PointerMoved(start), press(start, true)],
            with_area,
        );
        let dragging = probe_frame(&ctx, vec![egui::Event::PointerMoved(end)], with_area);
        probe_frame(&ctx, vec![press(end, false)], with_area);

        let ctx = egui::Context::default();
        probe_frame(&ctx, vec![], with_area);
        probe_frame(&ctx, vec![egui::Event::PointerMoved(start)], with_area);
        probe_frame(&ctx, vec![press(start, true)], with_area);
        let clicking = probe_frame(&ctx, vec![press(start, false)], with_area);

        if with_area {
            assert!(!dragging.dragged, "the area let a drag through");
            assert!(!dragging.hovered, "the area let hover through");
            assert!(!clicking.clicked, "the area let a click through");
        } else {
            // The control: without the area the very same input does reach the
            // painter, so the assertions above are testing the layering and not
            // a mistake in how the frames are driven.
            assert!(dragging.dragged, "the bare painter should have dragged");
            assert!(
                clicking.clicked,
                "the bare painter should have been clicked"
            );
        }
    }
}

// ── Collapsed / expanded ────────────────────────────────────────────────

/// A new viewer starts with the HUD collapsed to its gear, in a viewport big
/// enough for the panel to open itself, so the gear is the default's doing and
/// not the size rule's.
#[test]
fn the_hud_starts_collapsed_to_its_gear() {
    let mut state = demo_state();
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();
    warm_up(&mut viewer, &ctx, &mut state);

    assert!(!viewer.hud_open, "the HUD should start collapsed");
    let rect = viewer.hud_rect.expect("the gear claims a rect");
    assert!(
        rect.width() < 60.0 && rect.height() < 60.0,
        "the HUD started at {rect:?}, which is more than a gear"
    );
}

/// Expanded, the panel draws its sections. The counterpart of the next test.
#[test]
fn an_expanded_hud_draws_its_sections() {
    let mut state = demo_state();
    let (viewer, ctx) = settled(&mut state);

    let rect = viewer.hud_rect.expect("the panel claims a rect");
    assert!(
        rect.width() > 200.0,
        "HUD opened at {} wide, which is a gear rather than the panel",
        rect.width()
    );
    assert!(
        egui::collapsing_header::CollapsingState::load(&ctx, section_id("layers")).is_some(),
        "an expanded HUD did not draw its sections"
    );
}

/// Collapsed, the sections are not merely closed but never drawn — so nothing
/// inside them can be hit, and their widgets cost nothing to skip. Starts from
/// a HUD that was never expanded, since egui remembers a section's open state
/// once drawn and collapsing the panel does not erase that memory.
#[test]
fn a_collapsed_hud_never_draws_its_sections() {
    let mut state = demo_state();
    let mut viewer = Viewer3D::new();
    viewer.hud_open = false;
    let ctx = egui::Context::default();
    warm_up(&mut viewer, &ctx, &mut state);

    assert!(
        egui::collapsing_header::CollapsingState::load(&ctx, section_id("layers")).is_none(),
        "a collapsed HUD drew its sections"
    );
}

/// The names AccessKit gives the buttons of one quiet frame.
fn button_names(viewer: &mut Viewer3D, ctx: &egui::Context, state: &mut AppState) -> Vec<String> {
    widget_names(viewer, ctx, state, egui::accesskit::Role::Button)
}

/// The names AccessKit gives the widgets of `role` in one quiet frame.
fn widget_names(
    viewer: &mut Viewer3D,
    ctx: &egui::Context,
    state: &mut AppState,
    role: egui::accesskit::Role,
) -> Vec<String> {
    let mut output = ctx.run_ui(quiet_input(), |ui| draw(ui, viewer, state, false));
    output.textures_delta.clear();
    output
        .platform_output
        .accesskit_update
        .expect("AccessKit is on")
        .nodes
        .iter()
        .filter(|(_, node)| node.role() == role)
        .filter_map(|(_, node)| node.label().map(str::to_string))
        .collect()
}

/// The Layers section's checkboxes are Points, Camera Images, Grid, Points at
/// ∞, Target indicator and the three of the drawn annotations, and there is no
/// Patches checkbox, even with a node that draws patches: how a node draws its
/// points is its own point style, in the Scene panel, and Points is the one
/// master switch over them.
#[test]
fn the_layers_section_has_no_patches_checkbox() {
    let mut state = patch_state();
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    viewer.hud_open = true;
    for _ in 0..3 {
        run_frame(&mut viewer, &ctx, &mut state, Frame::new());
    }
    let checkboxes = widget_names(
        &mut viewer,
        &ctx,
        &mut state,
        egui::accesskit::Role::CheckBox,
    );
    for layer in [
        "Points",
        "Camera Images",
        "Grid",
        "Points at ∞",
        "Target indicator",
        "Show all measurements",
        "Show all edges",
        "Edge vertex annotations",
    ] {
        assert!(
            checkboxes.iter().any(|name| name == layer),
            "no {layer} checkbox in {checkboxes:?}"
        );
    }
    assert!(
        !checkboxes.iter().any(|name| name == "Patches"),
        "a Patches checkbox is drawn: {checkboxes:?}"
    );
}

/// The close button and the gear are named by their glyph and then the words
/// of their hover text, not by the glyph alone.
#[test]
fn the_close_button_and_the_gear_are_named_by_glyph_and_purpose() {
    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);
    ctx.enable_accesskit();
    let open = button_names(&mut viewer, &ctx, &mut state);
    assert!(
        open.iter()
            .any(|name| name == "\u{1f5d9} Collapse display controls"),
        "{open:?}"
    );

    viewer.hud_open = false;
    warm_up(&mut viewer, &ctx, &mut state);
    let collapsed = button_names(&mut viewer, &ctx, &mut state);
    assert!(
        collapsed
            .iter()
            .any(|name| name == "\u{2699} Display controls"),
        "{collapsed:?}"
    );
}

/// Clicks the close button, then the gear it collapses to. Both directions in
/// one test because each needs the other's end state to start from.
#[test]
fn the_close_button_collapses_the_hud_and_the_gear_expands_it_again() {
    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);

    // The close button sits at the panel's top-right, inside the frame margin.
    let expanded = viewer.hud_rect.expect("the panel claims a rect");
    let close = egui::pos2(expanded.right() - 14.0, expanded.top() + 16.0);
    click_at(&mut viewer, &ctx, &mut state, close);
    assert!(
        !viewer.hud_open,
        "the close button did not collapse the HUD"
    );

    // Let the gear settle, then confirm it claims no more than a gear's worth.
    warm_up(&mut viewer, &ctx, &mut state);
    let collapsed = viewer.hud_rect.expect("the gear still claims a rect");
    assert!(
        collapsed.width() < 60.0 && collapsed.height() < 60.0,
        "collapsed HUD claimed {collapsed:?}, which is more than a gear"
    );
    click_at(&mut viewer, &ctx, &mut state, collapsed.center());
    assert!(viewer.hud_open, "clicking the gear did not expand the HUD");
    warm_up(&mut viewer, &ctx, &mut state);
    assert!(
        viewer.hud_rect.expect("the panel is back").width() > 200.0,
        "the HUD did not return to the full panel"
    );
}

#[test]
fn a_viewport_too_small_for_the_panel_keeps_the_hud_collapsed() {
    let mut state = demo_state();
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();
    viewer.hud_open = true;

    let tiny = egui::vec2(320.0, 240.0);
    for _ in 0..3 {
        run_frame(&mut viewer, &ctx, &mut state, Frame::new().sized(tiny));
    }

    let rect = viewer.hud_rect.expect("the gear is still there");
    assert!(
        rect.width() < 60.0,
        "the panel expanded into a {tiny:?} viewport and claimed {rect:?}"
    );
    assert!(
        viewer.hud_open,
        "the request to open should be remembered, only refused"
    );
}

/// The size rule only keeps the HUD from opening itself. A click on the gear
/// in a viewport too small for the panel opens it anyway, it stays open over
/// later frames, and the close button collapses it again, after which the
/// size rule is back in charge.
#[test]
fn a_click_on_the_gear_opens_the_hud_in_a_viewport_too_small_for_it() {
    let mut state = demo_state();
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();
    // Asked to open, so the gear below is the size rule's doing.
    viewer.hud_open = true;

    // Between the panel's own width and the size it opens itself at.
    let narrow = egui::vec2(452.0, 800.0);
    let frame = || Frame::new().sized(narrow);
    for _ in 0..3 {
        run_frame(&mut viewer, &ctx, &mut state, frame());
    }
    let gear = viewer.hud_rect.expect("the gear is there");
    assert!(gear.width() < 60.0, "the panel opened itself in {narrow:?}");

    // `click_at`, in the narrow viewport.
    let click = |viewer: &mut Viewer3D, state: &mut AppState, at: egui::Pos2| {
        run_frame(viewer, &ctx, state, frame().at(at));
        run_frame(viewer, &ctx, state, frame().button(at, true));
        run_frame(viewer, &ctx, state, frame().button(at, false));
    };
    click(&mut viewer, &mut state, gear.center());
    for _ in 0..3 {
        run_frame(&mut viewer, &ctx, &mut state, frame());
    }
    let panel = viewer.hud_rect.expect("the panel is there");
    assert!(
        panel.width() > 200.0,
        "a click on the gear did not open the panel in {narrow:?}: {panel:?}"
    );

    let close = egui::pos2(panel.right() - 14.0, panel.top() + 16.0);
    click(&mut viewer, &mut state, close);
    for _ in 0..3 {
        run_frame(&mut viewer, &ctx, &mut state, frame());
    }
    assert!(
        !viewer.hud_open,
        "the close button did not collapse the HUD"
    );
    assert!(
        viewer.hud_rect.expect("the gear is back").width() < 60.0,
        "the HUD did not collapse to the gear"
    );
}

// ── Anchoring ───────────────────────────────────────────────────────────

#[test]
fn the_hud_anchors_to_the_top_right_of_whatever_viewport_it_is_given() {
    let mut state = demo_state();
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();

    let mut corner_for = |size: egui::Vec2| {
        for _ in 0..3 {
            run_frame(&mut viewer, &ctx, &mut state, Frame::new().sized(size));
        }
        viewer.hud_rect.expect("the HUD was built")
    };

    let wide = corner_for(egui::vec2(1200.0, 800.0));
    let narrow = corner_for(egui::vec2(700.0, 800.0));

    assert!(
        wide.right() > 1100.0,
        "HUD did not follow the wide viewport's right edge: {wide:?}"
    );
    assert!(
        narrow.right() < 700.0 && narrow.right() > 600.0,
        "HUD did not re-anchor when the viewport narrowed: {narrow:?}"
    );
    assert!(
        narrow.top() < 60.0,
        "HUD drifted away from the top edge: {narrow:?}"
    );
}

// ── Sections ────────────────────────────────────────────────────────────

/// The Patches section is drawn while some node draws patches: one whose
/// style is Patches and which carries patch bitmaps. A node with bitmaps drawn
/// as dots, and a node in the Patches style with none, leave it out.
#[test]
fn the_patches_section_is_drawn_only_while_a_node_draws_patches() {
    let mut drawn_as_dots = patch_state();
    drawn_as_dots.scene[0].point_style = PointStyle::Dots;
    let mut patches_style_without_data = demo_state();
    patches_style_without_data.scene[0].point_style = PointStyle::Patches;
    for (name, mut state, expected) in [
        ("plain", demo_state(), false),
        ("with patches", patch_state(), true),
        ("with patches drawn as dots", drawn_as_dots, false),
        (
            "patches style without patch data",
            patches_style_without_data,
            false,
        ),
    ] {
        let mut viewer = Viewer3D::new();
        let ctx = egui::Context::default();
        viewer.hud_open = true;
        for _ in 0..3 {
            run_frame(&mut viewer, &ctx, &mut state, Frame::new());
        }

        // Every other section is drawn either way — otherwise this would pass
        // just as happily on a HUD that drew nothing at all.
        for always in ["layers", "size", "camera", "advanced", "debug"] {
            assert!(
                egui::collapsing_header::CollapsingState::load(&ctx, section_id(always)).is_some(),
                "{name}: the {always} section was missing"
            );
        }
        let drawn =
            egui::collapsing_header::CollapsingState::load(&ctx, section_id("patches")).is_some();
        assert_eq!(drawn, expected, "{name}: Patches section visibility");
    }
}

#[test]
fn the_size_sliders_write_through_to_app_state() {
    let mut state = patch_state();
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();
    viewer.hud_open = true;
    for _ in 0..3 {
        run_frame(&mut viewer, &ctx, &mut state, Frame::new());
    }

    // The HUD reads and writes `AppState` in place rather than keeping its own
    // copies, so values set outside it survive a frame untouched.
    state.point_size_log2 = 1.5;
    state.patch_opacity = 0.25;
    state.edl_line_thickness = 4.0;
    state.target_fog_multiplier = 20.0;
    run_frame(&mut viewer, &ctx, &mut state, Frame::new());
    assert_eq!(state.point_size_log2, 1.5);
    assert_eq!(state.patch_opacity, 0.25);
    // The Advanced sliders had no widget at all before the HUD; a stale copy
    // in the HUD would quietly reset them every frame.
    assert_eq!(state.edl_line_thickness, 4.0);
    assert_eq!(state.target_fog_multiplier, 20.0);
}

#[test]
fn the_defaults_the_debug_section_toggles_start_on() {
    // The two overlays the Debug section governs were unconditionally painted
    // before the HUD existed, so their toggles have to default to on or the
    // move would silently remove them.
    let state = AppState::new();
    assert!(state.show_controls_help);
    assert!(state.show_fps);
    assert!(state.show_points_at_infinity);
}

// ── Input arbitration ───────────────────────────────────────────────────

#[test]
fn scrolling_over_the_hud_does_not_zoom_the_viewport() {
    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);
    // Expand first, so the HUD is a panel-sized obstacle rather than a gear.
    viewer.hud_open = true;
    warm_up(&mut viewer, &ctx, &mut state);

    let before = snapshot(&viewer);
    let over_hud = inside_hud(&viewer);
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().at(over_hud).wheel(egui::vec2(0.0, 6.0)),
    );
    assert_eq!(
        snapshot(&viewer),
        before,
        "a wheel event over the HUD moved the camera"
    );

    // Control: the same wheel event over bare viewport does zoom, so the
    // assertion above is about the exclusion and not about the event never
    // arriving.
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new()
            .at(inside_viewport())
            .wheel(egui::vec2(0.0, 6.0)),
    );
    assert_ne!(
        snapshot(&viewer),
        before,
        "the same wheel event over the viewport should have zoomed"
    );
}

#[test]
fn dragging_over_the_hud_does_not_orbit_the_viewport() {
    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);
    viewer.hud_open = true;
    warm_up(&mut viewer, &ctx, &mut state);

    let before = snapshot(&viewer);
    let start = inside_hud(&viewer);
    let end = start + egui::vec2(30.0, 30.0);
    run_frame(&mut viewer, &ctx, &mut state, Frame::new().at(start));
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().button(start, true),
    );
    run_frame(&mut viewer, &ctx, &mut state, Frame::new().at(end));
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().button(end, false),
    );
    assert_eq!(
        snapshot(&viewer),
        before,
        "a drag that started on the HUD orbited the camera"
    );

    // Control: the same gesture on bare viewport does orbit.
    let start = inside_viewport();
    let end = start + egui::vec2(30.0, 30.0);
    run_frame(&mut viewer, &ctx, &mut state, Frame::new().at(start));
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().button(start, true),
    );
    run_frame(&mut viewer, &ctx, &mut state, Frame::new().at(end));
    assert_ne!(
        snapshot(&viewer),
        before,
        "the same drag over the viewport should have orbited"
    );
}

#[test]
fn clicking_the_hud_does_not_reach_the_pick_buffer() {
    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);
    viewer.hud_open = true;
    warm_up(&mut viewer, &ctx, &mut state);

    let target = inside_hud(&viewer);
    run_frame(&mut viewer, &ctx, &mut state, Frame::new().at(target));
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().button(target, true),
    );
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().button(target, false),
    );
    assert!(
        viewer.pending_click.is_none(),
        "a click on the HUD queued a pick, which would have deselected"
    );
    assert!(
        viewer.hover_pixel.is_none(),
        "the HUD leaked a hover position into the depth readback"
    );

    // Control: a click on bare viewport still queues a pick.
    let target = inside_viewport();
    run_frame(&mut viewer, &ctx, &mut state, Frame::new().at(target));
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().button(target, true),
    );
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().button(target, false),
    );
    assert!(
        viewer.pending_click.is_some(),
        "a click on the viewport should still request a pick"
    );
}

#[test]
fn fly_keys_are_disarmed_while_a_widget_holds_the_keyboard() {
    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);

    // Baseline: W alone flies.
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().key_down(egui::Key::W),
    );
    assert!(viewer.fly_keys_held, "W should arm the fly keys");
    let before = snapshot(&viewer);

    // Typing the same W into a HUD `DragValue` must not.
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().key_down(egui::Key::W).grabbing_keyboard(),
    );
    assert!(
        !viewer.fly_keys_held,
        "W typed into a widget still armed the fly keys"
    );
    assert_eq!(
        snapshot(&viewer),
        before,
        "W typed into a widget moved the camera"
    );
}

/// Rolling the view by hand asks for a view that is not level, so E turns
/// Maintain Z-up off, says so in the Action Log, and the roll then stays.
#[test]
fn e_turns_maintain_z_up_off_and_the_roll_stays() {
    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);
    assert!(viewer.maintain_z_up, "Maintain Z-up should be on at launch");

    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().key_down(egui::Key::E),
    );
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().key_up(egui::Key::E),
    );
    assert!(!viewer.maintain_z_up, "E left Maintain Z-up on");
    assert_eq!(
        state.action_log.entries().last().map(|e| e.text.as_str()),
        Some("Maintain Z-up off")
    );

    let rolled = viewer.camera.world_up;
    assert_ne!(rolled, nalgebra::Vector3::z(), "E did not roll the view");
    for _ in 0..30 {
        run_frame(&mut viewer, &ctx, &mut state, Frame::new());
    }
    assert_eq!(viewer.camera.world_up, rolled, "the roll was turned back");
}

/// The Target indicator checkbox keeps the orbit target drawn without Alt
/// held, and its Action Log entry is the text `set_viewer_3d_display` writes
/// for the same field.
#[test]
fn the_target_indicator_checkbox_keeps_the_target_drawn() {
    use crate::viewer_3d::display::{Field, FieldValue};

    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);
    assert!(!state.show_target_indicator, "off at launch");
    assert!(
        !viewer.target_indicator_visible,
        "the indicator showed with Alt up and the checkbox clear"
    );

    let label = Field::ShowTargetIndicator.label();
    let painted = crate::test_support::painted_text_rects(&ctx, quiet_input(), |ui| {
        draw(ui, &mut viewer, &mut state, false);
    });
    let rect = painted
        .iter()
        .find(|text| text.text == label)
        .map(|text| text.rect)
        .expect("the Layers section draws the Target indicator checkbox");
    click_at(&mut viewer, &ctx, &mut state, rect.center());

    assert!(
        state.show_target_indicator,
        "the click did not tick the box"
    );
    let entry = state
        .action_log
        .entries()
        .last()
        .expect("the click recorded");
    assert_eq!(entry.text, "Target indicator on");
    assert_eq!(
        entry.text,
        Field::ShowTargetIndicator.text(FieldValue::Flag(true))
    );
    run_frame(&mut viewer, &ctx, &mut state, Frame::new());
    assert!(
        viewer.target_indicator_visible,
        "the indicator is not drawn with the box ticked"
    );
}

/// With the Target indicator checkbox clear, holding Alt shows the indicator
/// and letting go of Alt hides it again.
#[test]
fn holding_alt_shows_the_target_indicator_while_the_box_is_clear() {
    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);
    assert!(!state.show_target_indicator, "off at launch");

    // A flash after a target change also shows the indicator; let any run
    // out, so what is measured below is Alt alone. Each headless frame
    // advances egui's clock by its predicted frame time.
    for _ in 0..120 {
        if viewer.target_flash_start.is_none() {
            break;
        }
        run_frame(&mut viewer, &ctx, &mut state, Frame::new());
    }
    assert!(viewer.target_flash_start.is_none(), "the flash never ended");
    run_frame(&mut viewer, &ctx, &mut state, Frame::new());
    assert!(
        !viewer.target_indicator_visible,
        "the indicator showed with Alt up and the checkbox clear"
    );

    run_frame(&mut viewer, &ctx, &mut state, Frame::new().holding_alt());
    assert!(
        viewer.target_indicator_visible,
        "holding Alt did not show the indicator"
    );
    assert!(
        viewer.target_flash_start.is_none(),
        "Alt alone started a flash"
    );

    // A frame with no new event keeps Alt where the last one left it.
    run_frame(&mut viewer, &ctx, &mut state, Frame::new());
    assert!(
        viewer.target_indicator_visible,
        "the indicator went while Alt was still held"
    );

    run_frame(&mut viewer, &ctx, &mut state, Frame::new().releasing_alt());
    assert!(
        !viewer.target_indicator_visible,
        "the indicator stayed after Alt was let go"
    );
    assert!(!state.show_target_indicator, "Alt ticked the checkbox");
}

#[test]
fn viewport_shortcuts_are_suppressed_while_a_widget_holds_the_keyboard() {
    let mut state = demo_state();
    let (mut viewer, ctx) = settled(&mut state);
    let id = recon_id(&state);
    state.select_image(Some(ImageRef::new(id, 0)));

    // Baseline: `.` steps the selected image.
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().key_down(egui::Key::Period),
    );
    assert_eq!(
        state.selected_image,
        Some(ImageRef::new(id, 1)),
        "'.' should step the image selection"
    );

    // The same keystroke typed into a widget must not.
    run_frame(
        &mut viewer,
        &ctx,
        &mut state,
        Frame::new().key_down(egui::Key::Period).grabbing_keyboard(),
    );
    assert_eq!(
        state.selected_image,
        Some(ImageRef::new(id, 1)),
        "a typed '.' stepped the image selection"
    );
}

// ── Colour Correction ───────────────────────────────────────────────────

/// The Patches section's *Colour Correction* box starts clear, a click ticks
/// it and writes `AppState::patch_colour_correction`, which the frame hands
/// the renderer, and the click records the entry `set_viewer_3d_display`
/// writes for the same field.
#[test]
fn the_colour_correction_box_starts_clear_and_a_click_ticks_it() {
    let state =
        patches_box_ticked_by_a_click(Field::PatchColourCorrection, "Colour Correction", |state| {
            state.patch_colour_correction
        });
    assert!(
        !state.patch_view_direction,
        "the click ticked the other box"
    );
}

/// The *View Direction* box after it does the same for
/// `AppState::patch_view_direction`, and the two are independent.
#[test]
fn the_view_direction_box_starts_clear_and_a_click_ticks_it() {
    let state =
        patches_box_ticked_by_a_click(Field::PatchViewDirection, "View Direction", |state| {
            state.patch_view_direction
        });
    assert!(
        !state.patch_colour_correction,
        "the click ticked the other box"
    );
}

/// The state after a click on the Patches section's check box of `field`,
/// labelled `name`, which was clear at launch, is ticked by the click and
/// records it.
fn patches_box_ticked_by_a_click(
    field: Field,
    name: &str,
    ticked: fn(&AppState) -> bool,
) -> AppState {
    let mut state = patch_state();
    assert!(!ticked(&state), "off at launch");
    let mut viewer = Viewer3D::new();
    viewer.hud_open = true;
    let ctx = egui::Context::default();
    // The Patches section starts closed.
    let mut section = egui::collapsing_header::CollapsingState::load_with_default_open(
        &ctx,
        section_id("patches"),
        false,
    );
    section.set_open(true);
    section.store(&ctx);
    warm_up(&mut viewer, &ctx, &mut state);

    let label = field.label();
    assert_eq!(label, name);
    let painted = crate::test_support::painted_text_rects(&ctx, quiet_input(), |ui| {
        draw(ui, &mut viewer, &mut state, false);
    });
    let rect = painted
        .iter()
        .find(|text| text.text == label)
        .map(|text| text.rect)
        .expect("the Patches section draws the checkbox");
    click_at(&mut viewer, &ctx, &mut state, rect.center());

    assert!(ticked(&state), "the click did not tick it");
    let entry = state
        .action_log
        .entries()
        .last()
        .expect("the click recorded");
    assert_eq!(entry.text, format!("{name} on"));
    assert_eq!(entry.text, field.text(FieldValue::Flag(true)));
    state
}
