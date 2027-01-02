// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless tests for the Scene Graph panel and the multi-node state machine
//! behind it.
//!
//! egui needs no GPU to lay out a frame, so the panel tests run the real thing
//! through `Context::run_ui` (the `track_view/body/tests.rs` pattern): the
//! tree is really built, `CollapsingState` really stores its expansion under
//! [`row_id`], and clicks are really delivered by pointer events. Clicks aim at
//! the rects the panel recorded on the previous frame
//! ([`SceneGraphPanel::hit_rect`]), because a collapsible virtualized tree has
//! no geometry a test could predict from outside.
//!
//! The rest — cache purge, selection fallback, the finer-selection invariant,
//! `[` / `]` stepping, label disambiguation — is `AppState` behaviour and needs
//! no frame at all.

use std::sync::Arc;

use eframe::egui;
use nalgebra::Vector3;
use sfmtool_core::reconstruction::ObservationSource;
use sfmtool_core::{RotQuaternion, Se3Transform, SfmrReconstruction};

use super::{point_style_row_id, row_id, SceneGraphPanel};
use crate::align::{AlignOptions, AlignSource};
use crate::click::Click;
use crate::image_menu::ImageMenuAction;
use crate::index_files::IndexFileState;
use crate::scene::{CameraRef, ImageRef, NodeTint, PointRef, PointStyle, SceneNode, TINT_PALETTE};
use crate::state::edits::{op_refusal, ConfiguredOp};
use crate::state::{AppState, CachedSiftFeatures};
use crate::viewer_3d::Viewer3D;

const VIEWPORT: egui::Vec2 = egui::vec2(320.0, 900.0);

// ── Fixtures ────────────────────────────────────────────────────────────

/// A demo reconstruction padded to `images` images named `<prefix>_<i>.jpg`, so
/// two nodes can be made to share image names or not, at will, and so a camera
/// list can be made longer than the panel shows at once.
///
/// Only the image *list* grows: nothing exercised here reads the per-image
/// columns, and `SfmrReconstruction::demo` fixes the camera ring at 8.
fn recon_named(points: usize, images: usize, prefix: &str) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(points);
    let template = recon.image_set.images[0].clone();
    while recon.image_set.images.len() < images {
        recon.image_set.images.push(template.clone());
    }
    recon.image_set.images.truncate(images);
    for (i, image) in recon.image_set.images.iter_mut().enumerate() {
        image.name = format!("{prefix}_{i:03}.jpg");
    }
    recon
}

/// A node loaded from `path`, the way `File > Open` would build it.
fn file_node(path: &str, images: usize, prefix: &str) -> SceneNode {
    SceneNode::from_path(std::path::Path::new(path), recon_named(32, images, prefix))
}

/// State holding `n` file-backed nodes that all share image names — the
/// comparison case: the same shoot solved several times.
pub(crate) fn shared_shoot(n: usize) -> AppState {
    let mut state = AppState::new();
    for i in 0..n {
        state.append_node(file_node(&format!("/runs/run_{i}.sfmr"), 8, "IMG"));
    }
    // Land on the first node, as if the user had clicked back to it.
    let first = state.scene[0].id;
    state.select_recon(first);
    state
}

/// [`shared_shoot`]`(1)` whose node states no pixel: a `sift_files` value
/// without inline keypoints, as a load gives for a version 16 file whose
/// `.sift` files cannot be read.
fn keypointless_shoot() -> AppState {
    let recon = crate::test_support::without_inline_keypoints(recon_named(32, 8, "IMG"));
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/run_0.sfmr"),
        recon,
    ));
    let first = state.scene[0].id;
    state.select_recon(first);
    state
}

/// A node whose eight images resolve to **two** cameras: the first four
/// through camera 0, the rest through camera 1.
///
/// `kerry_park` in miniature — a rig is what makes the difference between an
/// image and the intrinsics it was taken through visible at all, and a
/// one-camera node cannot tell the two selection fields apart.
fn two_camera_node(path: &str) -> SceneNode {
    let mut recon = recon_named(32, 8, "IMG");
    let second = recon.image_set.cameras[0].clone();
    recon.image_set.cameras.push(second);
    for image in recon.image_set.images.iter_mut().skip(4) {
        image.camera_index = 1;
    }
    recon.metadata.camera_count = recon.image_set.cameras.len() as u32;
    SceneNode::from_path(std::path::Path::new(path), recon)
}

/// [`two_camera_node`] with its second camera referenced by nothing — a state
/// a `.sfmr` allows and the tree has to show honestly rather than hide.
fn unused_camera_node(path: &str) -> SceneNode {
    let mut node = two_camera_node(path);
    for image in node.recon_mut().image_set.images.iter_mut() {
        image.camera_index = 0;
    }
    node
}

/// A node carrying `cameras` intrinsics records (at least two), for the
/// expand-by-default threshold, where only the count matters.
fn camera_count_node(path: &str, cameras: usize) -> SceneNode {
    let mut node = two_camera_node(path);
    let template = node.recon().image_set.cameras[0].clone();
    while node.recon().image_set.cameras.len() < cameras {
        node.recon_mut().image_set.cameras.push(template.clone());
    }
    node.recon_mut().metadata.camera_count = node.recon().image_set.cameras.len() as u32;
    node
}

/// A node whose reconstruction has *distinct* camera poses — unlike
/// [`recon_named`], which clones one image's pose for every row. Alignment fits
/// on camera centres, so it needs a real camera ring.
fn posed_node(path: &str) -> SceneNode {
    SceneNode::from_path(std::path::Path::new(path), SfmrReconstruction::demo(64))
}

/// A similarity with a rotation, a translation and a scale change, so a fit
/// that only handles some of the three cannot pass.
fn known_similarity() -> Se3Transform {
    Se3Transform::new(
        RotQuaternion::from_axis_angle(Vector3::new(0.3, -0.7, 0.6), 0.9).unwrap(),
        Vector3::new(4.0, -2.5, 1.25),
        2.0,
    )
}

/// `recon` with every point and camera pose put through `t`.
fn transformed(recon: &SfmrReconstruction, t: &Se3Transform) -> SfmrReconstruction {
    let mut out = recon.clone();
    for p in &mut out.point_set.points {
        p.position = t.apply_to_point(&p.position);
    }
    for image in &mut out.image_set.images {
        let (rotation, translation) = t.apply_to_camera_pose(
            &RotQuaternion::from_nalgebra(image.quaternion_wxyz),
            &image.translation_xyz,
        );
        image.quaternion_wxyz = *rotation.as_nalgebra();
        image.translation_xyz = translation;
    }
    out
}

/// Two nodes: `run_a` as loaded, `run_b` the same scene under
/// [`known_similarity`]. The comparison case the whole feature exists for.
fn misaligned_pair() -> AppState {
    let mut state = AppState::new();
    let a = posed_node("/runs/run_a.sfmr");
    let b_recon = transformed(a.recon(), &known_similarity());
    state.append_node(a);
    let mut b = SceneNode::from_path(std::path::Path::new("/runs/run_b.sfmr"), b_recon);
    b.label = "run_b".to_string();
    state.append_node(b);
    state
}

/// Worst distance between the node's points *as displayed* and `target`'s.
fn worst_display_error(node: &SceneNode, target: &SceneNode, target_frame: &Se3Transform) -> f64 {
    node.recon()
        .point_set
        .points
        .iter()
        .zip(target.recon().point_set.points.iter())
        .map(|(s, t)| {
            (node.transform().apply_to_point(&s.position)
                - target_frame.apply_to_point(&t.position))
            .norm()
        })
        .fold(0.0, f64::max)
}

// ── Frame driving ───────────────────────────────────────────────────────

/// Run one frame of the panel with `events` delivered, returning its response.
pub(crate) fn run_frame(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    events: Vec<egui::Event>,
) -> super::SceneGraphResponse {
    run_frame_in(panel, ctx, state, events, VIEWPORT)
}

/// [`run_frame`] in a window of `size` points.
fn run_frame_in(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    events: Vec<egui::Event>,
    size: egui::Vec2,
) -> super::SceneGraphResponse {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), size)),
        events,
        ..Default::default()
    };
    let mut response = None;
    crate::test_support::run_frame_headless(ctx, input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            response = Some(panel.show(ui, state));
        });
    });
    response.expect("the panel ran")
}

/// The strings one frame of the panel painted, at a panel `width` of the
/// caller's choosing.
///
/// The counts row elides on the width left over after the label, so a test of
/// that has to vary the width and read back what was actually drawn rather
/// than what was asked for.
fn painted_at_width(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    width: f32,
) -> Vec<String> {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(width, VIEWPORT.y),
        )),
        ..Default::default()
    };
    crate::test_support::painted_texts(ctx, input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            panel.show(ui, state);
        });
    })
}

/// The counts drawn on the one reconstruction row, at panel width `width`.
///
/// `None` once the panel is narrow enough that egui clips the row past the
/// three toggles and paints neither label nor counts — the end of what elision
/// has any say over.
fn counts_at_width(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    width: f32,
) -> Option<String> {
    // Two frames: egui settles a layout against the previous pass, so the
    // first frame at a new width is still measuring the old one.
    painted_at_width(panel, ctx, state, width);
    painted_at_width(panel, ctx, state, width)
        .into_iter()
        .find(|text| text.contains(" pts"))
}

/// A panel + context that have already settled: egui resolves hover and clicks
/// against the widget rects registered on the *previous* pass, so nothing can
/// be clicked until at least one frame has been laid out.
fn settled(state: &mut AppState) -> (SceneGraphPanel, egui::Context) {
    let mut panel = SceneGraphPanel::new();
    let ctx = egui::Context::default();
    for _ in 0..2 {
        run_frame(&mut panel, &ctx, state, Vec::new());
    }
    (panel, ctx)
}

fn press(pos: egui::Pos2, pressed: bool) -> egui::Event {
    button(pos, egui::PointerButton::Primary, pressed)
}

fn button(pos: egui::Pos2, button: egui::PointerButton, pressed: bool) -> egui::Event {
    egui::Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: egui::Modifiers::default(),
    }
}

/// Right-click the element recorded under `id`, opening its context menu. The
/// menu's own rows are laid out (and recorded) on the frames that follow.
pub(crate) fn open_context_menu(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    id: egui::Id,
) {
    let pos = panel
        .hit_rect(id)
        .unwrap_or_else(|| panic!("{id:?} was not drawn on the previous frame"))
        .center();
    run_frame(panel, ctx, state, vec![egui::Event::PointerMoved(pos)]);
    run_frame(
        panel,
        ctx,
        state,
        vec![button(pos, egui::PointerButton::Secondary, true)],
    );
    run_frame(
        panel,
        ctx,
        state,
        vec![button(pos, egui::PointerButton::Secondary, false)],
    );
    // One more settling frame so the menu's contents register their rects.
    run_frame(panel, ctx, state, Vec::new());
}

/// Right-click a reconstruction row and open its `Align to ▸` submenu, leaving
/// the target buttons and the option radios laid out and clickable.
fn open_align_menu(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    node: crate::scene::ReconId,
) {
    open_context_menu(panel, ctx, state, row_id(node, "node_label"));
    click(panel, ctx, state, row_id(node, "align_menu"));
    run_frame(panel, ctx, state, Vec::new());
}

/// Right-click at an explicit position rather than at a recorded element, for
/// the parts of a row that are not a widget of their own.
fn right_click_at(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    pos: egui::Pos2,
) {
    run_frame(panel, ctx, state, vec![egui::Event::PointerMoved(pos)]);
    run_frame(
        panel,
        ctx,
        state,
        vec![button(pos, egui::PointerButton::Secondary, true)],
    );
    run_frame(
        panel,
        ctx,
        state,
        vec![button(pos, egui::PointerButton::Secondary, false)],
    );
    run_frame(panel, ctx, state, Vec::new());
}

/// Every string painted with the pointer resting at `pos`, the tooltip it
/// raises included.
///
/// Two frames, because egui puts a tooltip up only once the pointer has stopped
/// moving and the frame carrying the move is the frame it was still moving in.
/// The delays go to zero first: a headless frame has no wall clock to pass, and
/// what is under test is which sentence comes up rather than how long a reader
/// waits for it.
pub(crate) fn hover_texts_at(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    pos: egui::Pos2,
) -> Vec<String> {
    ctx.all_styles_mut(|style| {
        style.interaction.tooltip_delay = 0.0;
        style.interaction.tooltip_grace_time = 0.0;
    });
    run_frame(panel, ctx, state, vec![egui::Event::PointerMoved(pos)]);
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), VIEWPORT)),
        ..Default::default()
    };
    crate::test_support::painted_texts(ctx, input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            panel.show(ui, state);
        });
    })
}

/// Whether a reconstruction row's context menu is on screen: its entries lay
/// their own rects out only on the frames the menu is actually shown.
fn context_menu_open(panel: &SceneGraphPanel, node: crate::scene::ReconId) -> bool {
    panel.hit_rect(row_id(node, "reset_transform")).is_some()
}

/// Hover, press, release on the element recorded under `id` — the three frames
/// egui needs to register a click. Returns the response of the frame the click
/// landed in.
pub(crate) fn click(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    id: egui::Id,
) -> super::SceneGraphResponse {
    let pos = panel
        .hit_rect(id)
        .unwrap_or_else(|| panic!("{id:?} was not drawn on the previous frame"))
        .center();
    click_at(panel, ctx, state, pos)
}

pub(crate) fn click_at(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    pos: egui::Pos2,
) -> super::SceneGraphResponse {
    run_frame(panel, ctx, state, vec![egui::Event::PointerMoved(pos)]);
    run_frame(panel, ctx, state, vec![press(pos, true)]);
    run_frame(panel, ctx, state, vec![press(pos, false)])
}

/// Whether a row was drawn at all: `CollapsingState` is only stored for a
/// header that actually ran.
fn drawn(ctx: &egui::Context, id: egui::Id) -> bool {
    egui::collapsing_header::CollapsingState::load(ctx, id).is_some()
}

fn set_open(ctx: &egui::Context, id: egui::Id, open: bool) {
    let mut state =
        egui::collapsing_header::CollapsingState::load_with_default_open(ctx, id, false);
    state.set_open(open);
    state.store(ctx);
}

// ── Tree structure ──────────────────────────────────────────────────────

#[test]
fn every_loaded_node_gets_a_row_with_its_three_groups() {
    let mut state = shared_shoot(3);
    let ids: Vec<_> = state.scene.iter().map(|n| n.id).collect();
    let (_panel, ctx) = settled(&mut state);

    for id in ids {
        assert!(drawn(&ctx, row_id(id, "node")), "node row missing");
        assert!(
            drawn(&ctx, row_id(id, "camera_images")),
            "Camera Images row missing"
        );
        assert!(
            drawn(&ctx, row_id(id, "intrinsics")),
            "Camera Intrinsics row missing"
        );
        assert!(drawn(&ctx, row_id(id, "points")), "Points row missing");
    }
}

#[test]
fn the_image_rows_appear_only_once_the_camera_images_group_is_expanded() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    assert!(
        panel.hit_rect(row_id(id, "image_0")).is_none(),
        "the collapsed Camera Images group still laid out its rows"
    );
    set_open(&ctx, row_id(id, "camera_images"), true);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert!(
        panel.hit_rect(row_id(id, "image_0")).is_some(),
        "expanding the Camera Images group did not draw any image rows"
    );
}

#[test]
fn the_image_list_lays_out_only_the_visible_rows() {
    // 400 images against a 220px-tall list: a non-virtualized list would lay
    // out every one of them.
    let mut state = AppState::new();
    state.append_node(file_node("/runs/big.sfmr", 400, "IMG"));
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(id, "camera_images"), true);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());

    let laid_out = (0..400)
        .filter(|i| panel.hit_rect(row_id(id, &format!("image_{i}"))).is_some())
        .count();
    assert!(
        laid_out > 0 && laid_out < 60,
        "{laid_out} of 400 image rows were laid out; the list is not virtualized"
    );
}

/// Give every point of `recon` a patch frame and, with `bitmaps`, the bitmap
/// the surfel pass textures it with.
fn give_patches(recon: &mut SfmrReconstruction, bitmaps: bool) {
    use ndarray::{Array2, Array4};

    let n = recon.point_set.points.len();
    recon.point_set.patch_u_halfvec_xyz = Some(Array2::<f32>::from_elem((n, 3), 0.1));
    recon.point_set.patch_v_halfvec_xyz = Some(Array2::<f32>::from_elem((n, 3), 0.1));
    recon.point_set.patch_bitmaps_y_x_rgba =
        bitmaps.then(|| Arc::new(Array4::<u8>::from_elem((n, 8, 8, 4), 200)));
}

/// A node made from a file starts in the style its data draws best: patches
/// when the file carries patch frames and bitmaps, dots when it carries
/// neither or frames alone.
#[test]
fn a_node_starts_in_the_patches_style_only_when_its_file_carries_patch_data() {
    let opened = |frames: bool, bitmaps: bool| {
        let mut recon = recon_named(32, 8, "IMG");
        if frames {
            give_patches(&mut recon, bitmaps);
        }
        SceneNode::from_path(std::path::Path::new("/runs/run.sfmr"), recon).point_style
    };
    assert_eq!(opened(true, true), PointStyle::Patches, "a patch file");
    assert_eq!(opened(false, false), PointStyle::Dots, "a sift file");
    assert_eq!(
        opened(true, false),
        PointStyle::Dots,
        "frames with no bitmaps"
    );
}

/// The Dots/Squares/Patches selector is drawn under the Points row on a node
/// with patch data and on no other.
#[test]
fn the_point_style_selector_appears_only_for_a_node_that_carries_patch_data() {
    let mut state = shared_shoot(2);
    let plain = state.scene[0].id;
    let patched = state.scene[1].id;
    // Added after the node was made, so it is still in the Dots style: the
    // selector follows the data, not the style.
    give_patches(state.scene[1].recon_mut(), true);
    let (panel, _ctx) = settled(&mut state);

    for style in PointStyle::ALL {
        assert!(
            panel.hit_rect(point_style_row_id(patched, style)).is_some(),
            "a node with patch bitmaps got no {style:?} button"
        );
        assert!(
            panel.hit_rect(point_style_row_id(plain, style)).is_none(),
            "a node without patch bitmaps got a {style:?} button anyway"
        );
    }
}

/// At the Scene panel's default width, 227 px in a 1280 x 720 window, the
/// selector's three buttons sit whole inside the panel on their own line, and
/// the Points row keeps the word "Points" whole, left of the ∞ toggle, which
/// stays inside the panel. With points at infinity the label and the toggle
/// are both drawn, and the intrinsics row above is wider than the panel, which
/// widens the tree's layout past what is visible.
#[test]
fn the_point_style_selector_stays_inside_a_narrow_panel() {
    let mut recon = recon_named(32, 8, "IMG");
    give_patches(&mut recon, true);
    store_as_bearings(&mut recon, 12);
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/a_long_reconstruction_name.sfmr"),
        recon,
    ));
    let id = state.scene[0].id;
    let mut panel = SceneGraphPanel::new();
    let ctx = egui::Context::default();
    let width = 227.0;
    painted_at_width(&mut panel, &ctx, &mut state, width);
    let painted = painted_at_width(&mut panel, &ctx, &mut state, width);
    for style in PointStyle::ALL {
        let rect = panel
            .hit_rect(point_style_row_id(id, style))
            .unwrap_or_else(|| panic!("no {style:?} button"));
        assert!(
            rect.right() <= width && rect.width() >= 20.0,
            "the {style:?} button is clipped at {rect:?} in a {width} px panel"
        );
    }
    let label = panel
        .hit_rect(row_id(id, "points_label"))
        .expect("the Points label");
    let infinity = panel
        .hit_rect(row_id(id, "points_infinity"))
        .expect("the ∞ toggle");
    assert!(
        label.right() <= infinity.left(),
        "the Points label at {label:?} runs under the ∞ toggle at {infinity:?}"
    );
    assert!(
        infinity.right() <= width,
        "the ∞ toggle at {infinity:?} ends past the {width} px panel"
    );
    // The word is drawn whole: the painted text starts with it, and the label
    // is at least as wide as the word laid out in the row's font.
    let text = painted
        .iter()
        .find(|text| text.starts_with("Points"))
        .unwrap_or_else(|| panic!("no Points label in {painted:?}"));
    let font = egui::TextStyle::Body.resolve(&ctx.global_style());
    let word = ctx.fonts_mut(|fonts| {
        fonts
            .layout_no_wrap("Points".to_owned(), font, egui::Color32::PLACEHOLDER)
            .size()
            .x
    });
    assert!(
        label.width() >= word,
        "the Points label {text:?} is {} px wide, narrower than the word ({word} px)",
        label.width()
    );
}

/// The selector's line is a control of the Points row, so it sits directly
/// under the row even with the group expanded: between the Points row and the
/// `selected:` row, not after the selection list.
#[test]
fn the_point_style_line_sits_between_the_points_row_and_the_selection_rows() {
    let mut recon = recon_named(32, 8, "IMG");
    give_patches(&mut recon, true);
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/patched.sfmr"),
        recon,
    ));
    let id = state.scene[0].id;
    state.select_point(PointRef::new(id, 5));
    let ctx = egui::Context::default();
    set_open(&ctx, row_id(id, "points"), true);
    let mut panel = SceneGraphPanel::new();
    for _ in 0..2 {
        run_frame(&mut panel, &ctx, &mut state, Vec::new());
    }
    let header = panel
        .hit_rect(row_id(id, "points_label"))
        .expect("the Points row");
    let style = panel
        .hit_rect(point_style_row_id(id, PointStyle::Dots))
        .expect("the Dots button");
    let selected = panel
        .hit_rect(row_id(id, "point_selected"))
        .expect("the selected: row");
    assert!(
        header.bottom() <= style.top() && style.bottom() <= selected.top(),
        "the Style line at {style:?} is not between the Points row at {header:?} \
         and the selected: row at {selected:?}"
    );
}

/// A click on another style switches the node to it and logs the switch in
/// the Scene panel's words; a click on the style already in force logs
/// nothing.
#[test]
fn clicking_a_point_style_sets_it_and_logs_it() {
    let mut state = AppState::new();
    let mut recon = recon_named(32, 8, "IMG");
    give_patches(&mut recon, true);
    state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/patched.sfmr"),
        recon,
    ));
    let id = state.scene[0].id;
    assert_eq!(state.scene[0].point_style, PointStyle::Patches);
    let (mut panel, ctx) = settled(&mut state);

    let rows = state.action_log.entries().count();
    click(
        &mut panel,
        &ctx,
        &mut state,
        point_style_row_id(id, PointStyle::Patches),
    );
    assert_eq!(state.scene[0].point_style, PointStyle::Patches);
    assert_eq!(
        state.action_log.entries().count(),
        rows,
        "choosing the style in force logged a change"
    );

    click(
        &mut panel,
        &ctx,
        &mut state,
        point_style_row_id(id, PointStyle::Squares),
    );
    assert_eq!(state.scene[0].point_style, PointStyle::Squares);
    click(
        &mut panel,
        &ctx,
        &mut state,
        point_style_row_id(id, PointStyle::Dots),
    );
    assert_eq!(state.scene[0].point_style, PointStyle::Dots);
    let logged: Vec<String> = state
        .action_log
        .entries()
        .skip(rows)
        .map(|entry| entry.text.clone())
        .collect();
    assert_eq!(
        logged,
        [
            "Point style of patched: Squares",
            "Point style of patched: Dots"
        ]
    );
}

/// Store the first `n` points of `recon` as points at infinity, along the
/// directions their positions lie in.
fn store_as_bearings(recon: &mut SfmrReconstruction, n: usize) {
    for point in recon.point_set.points.iter_mut().take(n) {
        point.position = nalgebra::Point3::from(point.position.coords.normalize());
        point.w = 0.0;
    }
    recon.rebuild_derived_fields();
    recon.metadata.infinity_point_count = recon.point_set.infinity_point_count as u32;
    assert_eq!(
        recon.point_set.infinity_point_count, n,
        "the fixture has too few points"
    );
}

#[test]
fn the_infinity_mini_toggle_appears_only_when_the_node_has_points_at_infinity() {
    let mut state = shared_shoot(2);
    let none = state.scene[0].id;
    let some = state.scene[1].id;
    store_as_bearings(state.scene[1].recon_mut(), 12);
    let (panel, _ctx) = settled(&mut state);

    assert!(panel.hit_rect(row_id(some, "points_infinity")).is_some());
    assert!(panel.hit_rect(row_id(none, "points_infinity")).is_none());
}

// ── The bench groups ────────────────────────────────────────────────────

/// A node with a bench holding one track-stage item -- a point put on it -- and
/// one cluster-stage item started from a pixel, with the labels of the two.
///
/// The fixture is the bench module's own, photographs and all, because a stage
/// change reads them.
fn benched() -> (AppState, crate::scene::ReconId, String, String) {
    let (mut state, id) = crate::bench::tests::state();
    let point = crate::bench::tests::put_on_bench(&mut state, id);
    let cluster = state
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
    (state, id, point, cluster)
}

/// The label of the group a bench row is drawn under, read off what the panel
/// painted: the rows are laid out under their group's body, so which group an
/// item is in is the count beside each title.
fn bench_titles(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
) -> Vec<String> {
    painted_at_width(panel, ctx, state, VIEWPORT.x)
        .into_iter()
        .filter(|text| text.starts_with("Bench "))
        .collect()
}

#[test]
fn the_bench_is_two_groups_one_per_stage() {
    let (mut state, id, point, cluster) = benched();
    let (mut panel, ctx) = settled(&mut state);

    assert!(drawn(&ctx, row_id(id, "bench_points")), "no Bench Points");
    assert!(
        drawn(&ctx, row_id(id, "bench_clusters")),
        "no Bench Clusters"
    );
    assert_eq!(
        bench_titles(&mut panel, &ctx, &mut state),
        ["Bench Points (1)", "Bench Clusters (1)"],
        "the two groups and their counts"
    );
    // Each item is drawn under the group its stage belongs to, which is what
    // the rows' own rects say.
    assert!(panel
        .hit_rect(row_id(id, &format!("bench_item_{point}")))
        .is_some());
    assert!(panel
        .hit_rect(row_id(id, &format!("bench_item_{cluster}")))
        .is_some());
}

/// The point of the split: an item taken down to the cluster stage leaves the
/// points group for the clusters group.
#[test]
fn an_item_changes_group_when_its_stage_changes() {
    let (mut state, id, point, _cluster) = benched();
    let (mut panel, ctx) = settled(&mut state);
    assert_eq!(
        bench_titles(&mut panel, &ctx, &mut state),
        ["Bench Points (1)", "Bench Clusters (1)"]
    );

    state
        .start_bench_stage(id, &point, sfmtool_core::bench::StageKind::Cluster)
        .expect("a track with a frame downgrades");
    state.finish_background_tasks();

    assert_eq!(
        bench_titles(&mut panel, &ctx, &mut state),
        ["Bench Clusters (2)"],
        "the item did not move, or the emptied group was still drawn"
    );
    assert!(
        panel
            .hit_rect(row_id(id, &format!("bench_item_{point}")))
            .is_some(),
        "the item it moved is drawn under the group it moved to"
    );
}

/// An empty group is not drawn at all, which is what the one bench group did
/// with an empty bench -- and the other group is drawn all the same.
#[test]
fn a_group_with_nothing_in_it_is_not_drawn() {
    let (mut state, id) = crate::bench::tests::state();
    let (mut panel, ctx) = settled(&mut state);
    assert!(
        bench_titles(&mut panel, &ctx, &mut state).is_empty(),
        "an empty bench drew a group"
    );

    crate::bench::tests::put_on_bench(&mut state, id);
    assert_eq!(
        bench_titles(&mut panel, &ctx, &mut state),
        ["Bench Points (1)"],
        "a bench of one track drew a clusters group"
    );
    assert!(!drawn(&ctx, row_id(id, "bench_clusters")));
}

/// [`benched`], with a second node appended after it and selected, so that
/// what a gesture on the first node's Bench rows does to the node selection
/// can be seen.
fn benched_behind_another() -> (AppState, crate::scene::ReconId, String, String) {
    let (mut state, id, point, cluster) = benched();
    let other = state.append_node(SceneNode::demo(
        crate::state::edits::tests::projected_embedded_demo(12),
    ));
    state.select_recon(other);
    assert_ne!(state.selected_recon, Some(id));
    (state, id, point, cluster)
}

/// The number of versions `id`'s history holds.
fn versions(state: &AppState, id: crate::scene::ReconId) -> usize {
    state.node(id).expect("loaded").history.versions().len()
}

/// A single click on a Bench row selects the node it is under and does nothing
/// to the bench: the node row's own pair, click to select and double-click to
/// act, is the pattern the bench rows follow, and a pass of clicks down the
/// tree pushes no versions.
#[test]
fn a_single_click_on_a_bench_row_selects_its_node_only() {
    let (mut state, id, point, cluster) = benched_behind_another();
    let (mut panel, ctx) = settled(&mut state);
    let before = versions(&state, id);
    // Selecting the other node unfocused the cluster, so nothing is focused.
    let active = state.focused_item().copied();
    assert_eq!(active, None);
    assert!(state.bench(id).is_some_and(|b| b.id(&cluster).is_some()));

    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, &format!("bench_item_{point}")),
    );
    assert_eq!(response.click_bench_item, Some((id, 0)));
    assert_eq!(response.click, Click::Select);
    assert_eq!(response.edit_bench_item, None);
    assert_eq!(
        panel.take_bench_edit(),
        None,
        "a single click asked for a raise"
    );
    state.click_bench_item(id, 0, response.click);
    assert_eq!(state.selected_recon, Some(id));

    assert_eq!(versions(&state, id), before, "a click pushed a version");
    assert_eq!(
        state.focused_item().copied(),
        active,
        "a click changed the focused item"
    );
}

/// A double-click on a Bench row focuses that item, selects the node it is
/// under and raises Track View, from either group, and pushes no version.
#[test]
fn a_double_click_on_a_bench_row_edits_its_item() {
    let (_, _, point, _) = benched();
    // The cluster, put on last, is the focused item, so the point row is the
    // one a double-click moves the focus to; and the point is focused first
    // for the cluster row's turn, so both are a real change.
    for (which, group) in [(0, "Bench Points"), (1, "Bench Clusters")] {
        let (mut state, id, point_label, cluster_label) = benched_behind_another();
        let label = if which == 0 {
            point_label
        } else {
            cluster_label
        };
        if which == 1 {
            state.focus_bench_item(id, &point).expect("on the bench");
            state.select_recon(state.scene[1].id);
        }
        let (mut panel, ctx) = settled(&mut state);
        state.hide_panel(crate::dock::Tab::TrackView);

        let pos = panel
            .hit_rect(row_id(id, &format!("bench_item_{label}")))
            .unwrap_or_else(|| panic!("the {group} row"))
            .center();
        click_at(&mut panel, &ctx, &mut state, pos);
        let response = click_at(&mut panel, &ctx, &mut state, pos);
        let (node, position) = response
            .edit_bench_item
            .unwrap_or_else(|| panic!("a {group} double-click reported nothing"));
        assert_eq!(node, id);
        assert_eq!(
            state.bench(id).expect("a bench").entries()[position].label,
            label,
            "the position names the item in the whole bench"
        );
        let before = versions(&state, id);
        let (node, position) = panel.take_bench_edit().expect("the panel kept the request");
        state.edit_bench_item_at(node, position);

        assert_eq!(state.selected_recon, Some(id), "the node was not selected");
        assert_eq!(
            state.focused_item_label(id),
            Some(label.as_str()),
            "{group}"
        );
        assert_eq!(versions(&state, id), before, "a focus pushed a version");
        let editing = format!("Editing {label}");
        assert!(
            state.action_log.entries().any(|entry| {
                entry.kind == crate::action_log::Kind::Selection && entry.text == editing
            }),
            "no {editing:?} row"
        );
        assert!(state.is_panel_open(crate::dock::Tab::TrackView));
    }
}

/// A double-click on the item already focused asked for the panel, and the
/// panel is what it gets: no version, and no no-effect row.
#[test]
fn a_double_click_on_the_focused_item_only_raises_the_panel() {
    let (mut state, id, _point, cluster) = benched();
    let position = state
        .bench(id)
        .expect("a bench")
        .position(&cluster)
        .expect("on the bench");
    state.hide_panel(crate::dock::Tab::TrackView);
    let before = versions(&state, id);
    let rows = state.action_log.entries().count();

    state.edit_bench_item_at(id, position);

    assert_eq!(versions(&state, id), before, "a version was pushed");
    let written = state
        .action_log
        .entries()
        .skip(rows)
        .filter(|entry| {
            matches!(
                entry.kind,
                crate::action_log::Kind::Bench | crate::action_log::Kind::Selection
            )
        })
        .count();
    assert_eq!(written, 0, "a bench or selection row was written");
    assert!(state.is_panel_open(crate::dock::Tab::TrackView));
}

/// The frame takes the dock out of the state while a tab body draws, so the
/// raise the double-click asks for is kept by the panel past that swap and
/// applied by `app.rs` afterwards, as Image Detail's *Edit on Bench* is. Here
/// the double-click lands while the dock is swapped out, and the raise still
/// reaches the real dock once the request is drained.
#[test]
fn the_double_click_raise_survives_the_swapped_out_dock() {
    let (mut state, id, point, _cluster) = benched();
    let (mut panel, ctx) = settled(&mut state);
    state.hide_panel(crate::dock::Tab::TrackView);
    let pos = panel
        .hit_rect(row_id(id, &format!("bench_item_{point}")))
        .expect("the Bench Points row")
        .center();

    let dock = std::mem::replace(&mut state.dock, egui_dock::DockState::new(Vec::new()));
    click_at(&mut panel, &ctx, &mut state, pos);
    click_at(&mut panel, &ctx, &mut state, pos);
    let placeholder = std::mem::replace(&mut state.dock, dock);
    assert!(
        placeholder.find_tab(&crate::dock::Tab::TrackView).is_none(),
        "the panel raised inside the swap"
    );

    let (node, position) = panel.take_bench_edit().expect("the panel kept the request");
    state.edit_bench_item_at(node, position);
    assert!(state.is_panel_open(crate::dock::Tab::TrackView));
    assert_eq!(state.focused_item_label(id), Some(point.as_str()));
}

/// *Discard* is on a row of either group, and names the item the row is about.
#[test]
fn discard_works_from_either_group() {
    let (mut state, id, point, cluster) = benched();
    let (mut panel, ctx) = settled(&mut state);

    for label in [&cluster, &point] {
        open_context_menu(
            &mut panel,
            &ctx,
            &mut state,
            row_id(id, &format!("bench_item_{label}")),
        );
        let response = click(
            &mut panel,
            &ctx,
            &mut state,
            row_id(id, &format!("bench_discard_{label}")),
        );
        let (_, position) = response
            .discard_bench_item
            .unwrap_or_else(|| panic!("Discard on {label} reported nothing"));
        assert_eq!(
            &state.bench(id).expect("a bench").entries()[position].label,
            label
        );
        state
            .discard_bench_item(id, label)
            .expect("on the bench, as the dock would");
        run_frame(&mut panel, &ctx, &mut state, Vec::new());
    }
    assert!(state.bench(id).expect("a bench").is_empty());
}

/// *Clear the Bench* is on either group's header, takes both groups' items off
/// in one version, and one undo puts them all back.
#[test]
fn clear_the_bench_works_from_either_group_header() {
    for group in ["bench_points", "bench_clusters"] {
        let (mut state, id, point, cluster) = benched();
        let (mut panel, ctx) = settled(&mut state);
        let versions = state.node(id).expect("a node").history.versions().len();

        open_context_menu(
            &mut panel,
            &ctx,
            &mut state,
            row_id(id, &format!("{group}_header")),
        );
        let response = click(
            &mut panel,
            &ctx,
            &mut state,
            row_id(id, &format!("{group}_clear")),
        );
        assert_eq!(
            response.clear_bench,
            Some(id),
            "Clear the Bench on {group} reported nothing"
        );
        state
            .clear_bench(id)
            .expect("a bench to clear, as the dock would");
        assert!(state.bench(id).expect("a bench").is_empty());
        assert_eq!(
            state.node(id).expect("a node").history.versions().len(),
            versions + 1,
            "clearing is one version"
        );

        state.undo(id).expect("the clear to undo");
        let labels: Vec<&str> = state
            .bench(id)
            .expect("a bench")
            .entries()
            .iter()
            .map(|entry| entry.label.as_str())
            .collect();
        assert!(labels.contains(&point.as_str()) && labels.contains(&cluster.as_str()));
    }
}

/// Clearing an empty bench is no step.
#[test]
fn clearing_an_empty_bench_pushes_no_version() {
    let (mut state, id, _, _) = benched();
    state.clear_bench(id).expect("the first clear");
    let versions = state.node(id).expect("a node").history.versions().len();
    state
        .clear_bench(id)
        .expect("an empty bench is not an error");
    assert_eq!(
        state.node(id).expect("a node").history.versions().len(),
        versions
    );
}

/// Each group remembers its own expansion: collapsing the points group leaves
/// the clusters group's rows drawn.
#[test]
fn each_group_collapses_on_its_own() {
    let (mut state, id, point, cluster) = benched();
    let (mut panel, ctx) = settled(&mut state);

    set_open(&ctx, row_id(id, "bench_points"), false);
    // Several frames: a collapsing header animates shut and keeps drawing its
    // body while it does.
    for _ in 0..30 {
        run_frame(&mut panel, &ctx, &mut state, Vec::new());
    }

    assert!(
        panel
            .hit_rect(row_id(id, &format!("bench_item_{point}")))
            .is_none(),
        "a collapsed group still drew its rows"
    );
    assert!(
        panel
            .hit_rect(row_id(id, &format!("bench_item_{cluster}")))
            .is_some(),
        "collapsing one group closed the other"
    );
}

// ── Clicks and toggles ──────────────────────────────────────────────────

#[test]
fn clicking_a_reconstruction_row_reports_it_as_the_selection() {
    let mut state = shared_shoot(2);
    let second = state.scene[1].id;
    let (mut panel, ctx) = settled(&mut state);

    let response = click(&mut panel, &ctx, &mut state, row_id(second, "node_label"));
    assert_eq!(response.select_recon, Some(second));
    // The panel reports; `dock.rs` applies. Nothing was selected behind its back.
    assert_ne!(state.selected_recon, Some(second));
}

#[test]
fn clicking_an_image_row_reports_the_image_it_names() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(id, "camera_images"), true);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());

    let response = click(&mut panel, &ctx, &mut state, row_id(id, "image_2"));
    assert_eq!(response.select_image, Some(ImageRef::new(id, 2)));
}

/// An image row keeps working once the virtualized list has scrolled off its
/// first slice — its identity is the image index, not its place in whatever
/// slice is currently rendered.
#[test]
fn an_image_row_still_selects_after_the_list_has_scrolled() {
    let mut state = AppState::new();
    state.append_node(file_node("/runs/long.sfmr", 200, "IMG"));
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(id, "camera_images"), true);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());

    // Scroll row 150 into view the only way the panel offers: a selection made
    // elsewhere.
    state.select_image(Some(ImageRef::new(id, 150)));
    run_frame(&mut panel, &ctx, &mut state, Vec::new());

    let response = click(&mut panel, &ctx, &mut state, row_id(id, "image_150"));
    assert_eq!(response.select_image, Some(ImageRef::new(id, 150)));
}

#[test]
fn the_eye_and_cursor_toggles_write_through_to_the_node() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    assert!(state.scene[0].visible && state.scene[0].interactive);

    click(&mut panel, &ctx, &mut state, row_id(id, "node_eye"));
    assert!(!state.scene[0].visible, "the eye did not hide the node");
    assert!(
        state.scene[0].interactive,
        "the eye also flipped the interaction cursor"
    );

    click(&mut panel, &ctx, &mut state, row_id(id, "node_cursor"));
    assert!(
        !state.scene[0].interactive,
        "the cursor toggle did not turn interaction off"
    );
    assert!(
        !state.scene[0].visible,
        "the cursor toggle also moved the eye"
    );

    // And back again — a toggle that only worked once would still pass above.
    click(&mut panel, &ctx, &mut state, row_id(id, "node_eye"));
    assert!(state.scene[0].visible);
}

#[test]
fn the_group_eyes_drive_their_own_layers_only() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "camera_images_eye"),
    );
    assert!(!state.scene[0].show_camera_images);
    assert!(
        state.scene[0].show_points,
        "the Camera Images eye hid the points"
    );

    click(&mut panel, &ctx, &mut state, row_id(id, "points_eye"));
    assert!(!state.scene[0].show_points);
    assert!(
        state.scene[0].visible,
        "a group eye should not touch the master eye"
    );
}

#[test]
fn the_infinity_mini_toggle_drives_only_the_infinity_points() {
    let mut state = shared_shoot(1);
    store_as_bearings(state.scene[0].recon_mut(), 12);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    click(&mut panel, &ctx, &mut state, row_id(id, "points_infinity"));
    assert!(!state.scene[0].show_points_at_infinity);
    assert!(
        state.scene[0].show_points,
        "the ∞ toggle also hid the finite points"
    );
}

#[test]
fn the_selected_reconstruction_is_marked_in_the_tree() {
    let mut state = shared_shoot(2);
    let first = state.scene[0].id;
    let second = state.scene[1].id;
    let (mut panel, ctx) = settled(&mut state);

    // The accent bar is painted, not written, so what is recorded for it is the
    // rect it was painted into — present only on the row that carries it.
    assert!(
        panel.hit_rect(row_id(first, "node_selected_bar")).is_some(),
        "the selected node got no marker"
    );
    assert!(
        panel
            .hit_rect(row_id(second, "node_selected_bar"))
            .is_none(),
        "an unselected node was marked too"
    );

    state.select_recon(second);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert!(
        panel
            .hit_rect(row_id(second, "node_selected_bar"))
            .is_some()
            && panel.hit_rect(row_id(first, "node_selected_bar")).is_none(),
        "the marker did not follow the selection"
    );
}

/// The space the bar occupies is reserved on every row, marked or not, so the
/// names line up down the tree and the selection does not shove one sideways.
#[test]
fn the_selection_marker_takes_no_room_from_the_row_it_is_not_on() {
    let mut state = shared_shoot(2);
    let first = state.scene[0].id;
    let second = state.scene[1].id;
    let (panel, _ctx) = settled(&mut state);

    assert_eq!(
        panel.hit_rect(row_id(first, "node_label")).unwrap().left(),
        panel.hit_rect(row_id(second, "node_label")).unwrap().left(),
        "the selected row starts at a different x from the unselected one",
    );
}

#[test]
fn the_points_group_shows_the_selected_point_id_and_never_a_listing() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(id, "points"), true);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert!(
        panel.hit_rect(row_id(id, "point_selected")).is_none(),
        "a selection row appeared with nothing selected"
    );

    state.select_point(PointRef::new(id, 7));
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert!(
        panel.hit_rect(row_id(id, "point_selected")).is_some(),
        "the selected point got no row"
    );

    // Clicking it re-selects the same point (useful after selecting elsewhere).
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "point_selected"));
    assert_eq!(response.select_point, Some(PointRef::new(id, 7)));
}

/// A double-click on the `selected:` row asks `app.rs` to open its point
/// (`app::apply_point_open`) and keeps the request past the frame; a single
/// click asks for nothing, and a Ctrl double-click, which is two Ctrl-clicks
/// (G1), asks for nothing either.
#[test]
fn a_double_click_on_the_selected_point_row_asks_to_open_it() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let point = PointRef::new(id, 7);
    state.select_point(point);
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(id, "points"), true);
    // Past the group's opening animation, so the row stays where it is aimed
    // at.
    for _ in 0..20 {
        run_frame(&mut panel, &ctx, &mut state, Vec::new());
    }
    let pos = panel
        .hit_rect(row_id(id, "point_selected"))
        .expect("the selected point's row")
        .center();

    let response = click_at(&mut panel, &ctx, &mut state, pos);
    assert_eq!(
        response.select_point,
        Some(point),
        "the click missed the row"
    );
    assert_eq!(response.open_point, None, "a single click opened");
    let response = click_at(&mut panel, &ctx, &mut state, pos);
    assert_eq!(response.open_point, Some(point), "nothing asked");
    assert_eq!(
        panel.take_point_open(),
        Some(point),
        "the panel kept nothing"
    );
    assert_eq!(panel.take_point_open(), None, "the request was kept twice");

    // Far enough apart in time that the Ctrl-clicks below are not taken for
    // the third click of the double-click above.
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), VIEWPORT)),
        time: Some(10.0),
        ..Default::default()
    };
    crate::test_support::run_frame_headless(&ctx, raw, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            panel.show(ui, &mut state);
        });
    });
    let response = ctrl_click_at(&mut panel, &ctx, &mut state, pos, 2);
    assert_eq!(response.click, Click::Toggle);
    assert_eq!(response.open_point, None, "a Ctrl double-click opened");
    assert_eq!(panel.take_point_open(), None);
}

/// A point hovered in another panel gets no row in the tree: the tree clears
/// the point hover as the pointer enters it, so a `hovered:` row would vanish
/// before the pointer reached it, and could never be clicked.
#[test]
fn the_points_group_draws_no_row_for_a_point_hovered_elsewhere() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(id, "points"), true);
    state.hovered_point = Some(PointRef::new(id, 3));

    let texts = painted_at_width(&mut panel, &ctx, &mut state, VIEWPORT.x);
    assert!(
        !texts.iter().any(|t| t.contains("hovered:")),
        "the hovered point got a row: {texts:?}"
    );
    assert!(
        texts.iter().any(|t| t == "No point selected"),
        "the group did not say no point is selected: {texts:?}"
    );

    state.select_point(PointRef::new(id, 7));
    let texts = painted_at_width(&mut panel, &ctx, &mut state, VIEWPORT.x);
    let rows: Vec<&String> = texts.iter().filter(|t| t.contains("pt3d_")).collect();
    assert_eq!(rows.len(), 1, "expected only the selected row: {texts:?}");
    assert!(rows[0].starts_with("selected: "), "{rows:?}");
}

#[test]
fn hovering_an_image_row_reports_it_for_cross_panel_hover() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(id, "camera_images"), true);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());

    let pos = panel.hit_rect(row_id(id, "image_3")).unwrap().center();
    run_frame(
        &mut panel,
        &ctx,
        &mut state,
        vec![egui::Event::PointerMoved(pos)],
    );
    let response = run_frame(
        &mut panel,
        &ctx,
        &mut state,
        vec![egui::Event::PointerMoved(pos)],
    );
    assert!(response.has_pointer, "the panel did not claim the pointer");
    assert_eq!(response.hovered_image, Some(ImageRef::new(id, 3)));
}

#[test]
fn the_image_list_scrolls_to_a_selection_made_elsewhere_but_not_to_its_own() {
    let mut state = AppState::new();
    state.append_node(file_node("/runs/long.sfmr", 200, "IMG"));
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(id, "camera_images"), true);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert!(
        panel.hit_rect(row_id(id, "image_150")).is_none(),
        "row 150 is visible without scrolling, so this test proves nothing"
    );

    // A selection change from another panel scrolls the row into view.
    state.select_image(Some(ImageRef::new(id, 150)));
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert!(
        panel.hit_rect(row_id(id, "image_150")).is_some(),
        "the selected row was not scrolled into view"
    );

    // With the selection unchanged the list stays where the user left it: a
    // second frame must not re-apply the scroll.
    let before = panel.hit_rect(row_id(id, "image_150")).unwrap();
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert_eq!(
        panel.hit_rect(row_id(id, "image_150")),
        Some(before),
        "the list kept scrolling itself with the selection unchanged"
    );
}

/// The other half of the interaction-cursor contract: switching a node's picks
/// off must not make it uninspectable. The tree is the control surface, so a
/// display-only node can always be selected deliberately.
///
/// (The GPU half — `pickable == 0` produces no hover or selection from the
/// readback — is asserted in `scene_renderer/upload/tests.rs`.)
#[test]
fn a_non_interactive_node_can_still_be_selected_from_the_tree() {
    let mut state = shared_shoot(2);
    let second = state.scene[1].id;
    state.scene[1].interactive = false;
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(second, "camera_images"), true);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());

    let response = click(&mut panel, &ctx, &mut state, row_id(second, "node_label"));
    assert_eq!(response.select_recon, Some(second));

    let response = click(&mut panel, &ctx, &mut state, row_id(second, "image_1"));
    assert_eq!(response.select_image, Some(ImageRef::new(second, 1)));
    assert!(
        !state.scene[1].interactive,
        "selecting from the tree quietly re-armed the node's picks"
    );
}

#[test]
fn an_empty_scene_draws_no_rows() {
    let mut state = AppState::new();
    let (panel, _ctx) = settled(&mut state);
    assert!(panel.hit_rect(egui::Id::unique("anything")).is_none());
}

// ── The reconstruction row's context menu ───────────────────────────────

/// The row is one target all the way across, not just the name's own glyphs.
/// A right-click in the gap between the name and the counts is the natural one,
/// and it used to land on nothing at all.
#[test]
fn the_context_menu_opens_from_anywhere_along_the_reconstruction_row() {
    let mut state = misaligned_pair();
    let b = state.scene[1].id;
    let (mut panel, ctx) = settled(&mut state);

    let row = panel.hit_rect(row_id(b, "node_label")).expect("the row");
    // Far enough right to be past the name and short of the counts — bare row.
    let gap = egui::pos2(row.right() - row.width() / 3.0, row.center().y);
    right_click_at(&mut panel, &ctx, &mut state, gap);

    assert!(
        context_menu_open(&panel, b),
        "right-clicking the row away from its name opened no menu"
    );
}

/// And on the name itself, which is the part of the row a user actually aims
/// at. Worth its own test because a click there does *not* reach the row by
/// default: egui gives a bare label `Sense::click_and_drag()` so its text can be
/// selected, and a label drawn after the row wins every hit that lands on a
/// glyph. Aiming at the row's centre — as the tests around this one do — sails
/// straight past that, because the name is at its left end.
#[test]
fn the_context_menu_opens_on_the_reconstructions_name() {
    let mut state = misaligned_pair();
    let b = state.scene[1].id;
    let (mut panel, ctx) = settled(&mut state);

    let row = panel.hit_rect(row_id(b, "node_label")).expect("the row");
    // The name is drawn from the row's left edge, past the selection marker.
    let on_the_name = egui::pos2(row.left() + 12.0, row.center().y);

    // The same spot selects on a left click — checked first, because the menu
    // the right click opens lands under the pointer and would eat this one.
    let response = click_at(&mut panel, &ctx, &mut state, on_the_name);
    assert_eq!(
        response.select_recon,
        Some(b),
        "left-clicking the name did not select the reconstruction"
    );

    right_click_at(&mut panel, &ctx, &mut state, on_the_name);
    assert!(
        context_menu_open(&panel, b),
        "right-clicking the reconstruction's name opened no menu"
    );
}

/// Hovering the name says which file the node came from, in full. The label is
/// the stem alone, so a second run of the same capture loaded from another
/// directory reads identically until the hover says otherwise.
#[test]
fn hovering_the_reconstructions_name_names_its_file() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let path = state
        .node(id)
        .expect("loaded")
        .path
        .clone()
        .expect("a file");
    let (mut panel, ctx) = settled(&mut state);

    let row = panel.hit_rect(row_id(id, "node_label")).expect("the row");
    let on_the_name = egui::pos2(row.left() + 12.0, row.center().y);
    let hovered = hover_texts_at(&mut panel, &ctx, &mut state, on_the_name);

    let expected = path.display().to_string();
    assert!(
        hovered.contains(&expected),
        "{expected:?} was not the tooltip: {hovered:?}"
    );
}

/// A node that came from no file says so rather than naming a path it has not
/// got.
#[test]
fn hovering_an_unsaved_reconstructions_name_says_it_came_from_no_file() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(8)));
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    let row = panel.hit_rect(row_id(id, "node_label")).expect("the row");
    let on_the_name = egui::pos2(row.left() + 12.0, row.center().y);
    let hovered = hover_texts_at(&mut panel, &ctx, &mut state, on_the_name);

    assert!(
        hovered
            .iter()
            .any(|t| t == "This reconstruction came from no file."),
        "the hover did not say the node has no file: {hovered:?}"
    );
}

/// The row spans the panel rather than wrapping the name, so there is no dead
/// strip along it for a click to fall into.
#[test]
fn the_reconstruction_row_is_as_wide_as_the_panel() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (panel, _ctx) = settled(&mut state);

    let row = panel.hit_rect(row_id(id, "node_label")).expect("the row");
    assert!(
        row.right() >= VIEWPORT.x - 20.0,
        "the row stops at {} in a {}-wide panel",
        row.right(),
        VIEWPORT.x,
    );
}

/// egui keys a popup on the id of the widget it hangs off. The row used to
/// carry an auto-generated one — a count of what had been laid out before it —
/// which the accent bar shifted the moment the row became the selection, so an
/// open menu lost its identity and silently stopped being drawn.
#[test]
fn the_context_menu_survives_the_rows_selection_changing_under_it() {
    let mut state = misaligned_pair();
    let a = state.scene[0].id;
    let b = state.scene[1].id;
    state.select_recon(a);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(b, "node_label"));
    assert!(context_menu_open(&panel, b), "the menu never opened");

    // `Select` from this very menu does exactly this, so the menu has to be able
    // to outlive it.
    state.select_recon(b);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert!(
        context_menu_open(&panel, b),
        "the menu vanished when the row it belongs to became the selection"
    );
}

/// In a window taller than the reconstruction row's context menu, the menu is
/// drawn whole: its last entry, `Close`, is pressed with no scrolling.
///
/// The menu's entries are in a scroll area so that a short window can reach
/// them all, and a scroll area left at the 400 points egui offers a popup
/// while measuring it would cut the menu off there in every window.
#[test]
fn the_context_menu_is_drawn_whole_in_a_window_it_fits() {
    let mut state = AppState::new();
    state.append_node(posed_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));

    let close = panel
        .hit_rect(row_id(id, "close_node"))
        .expect("the menu has a Close entry");
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, VIEWPORT);
    assert!(
        screen.contains_rect(close),
        "{close:?} is not in {screen:?}"
    );
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "close_node"));
    assert_eq!(response.close_node, Some(id));
}

/// In a window shorter than the reconstruction row's context menu, the menu
/// is no taller than the window and scrolls, so its last entry, `Close`, can
/// be brought into the window and pressed.
///
/// The window is 400 points high, less than the 600 point minimum a person can
/// drag the viewer's window to, so the menu does not fit however few entries
/// apply. Without the scroll area egui draws the menu past the window's bottom
/// edge and clips it there, and no wheel turn brings `Close` up.
#[test]
fn the_context_menu_scrolls_to_its_last_entry_in_a_short_window() {
    const SHORT: egui::Vec2 = egui::vec2(320.0, 400.0);
    let mut state = AppState::new();
    state.append_node(posed_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let mut panel = SceneGraphPanel::new();
    let ctx = egui::Context::default();
    crate::style::install(&ctx);
    let frame = |panel: &mut SceneGraphPanel, state: &mut AppState, events| {
        run_frame_in(panel, &ctx, state, events, SHORT)
    };
    for _ in 0..2 {
        frame(&mut panel, &mut state, Vec::new());
    }
    let row = panel
        .hit_rect(row_id(id, "node_label"))
        .expect("the row is drawn")
        .center();
    frame(&mut panel, &mut state, vec![egui::Event::PointerMoved(row)]);
    for pressed in [true, false] {
        let click = button(row, egui::PointerButton::Secondary, pressed);
        frame(&mut panel, &mut state, vec![click]);
    }
    frame(&mut panel, &mut state, Vec::new());

    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, SHORT);
    let rect_of = |panel: &SceneGraphPanel, what: &str| {
        panel
            .hit_rect(row_id(id, what))
            .unwrap_or_else(|| panic!("the menu has no {what} entry"))
    };
    // The menu is open with its first entries in the window and `Close` below
    // the window's bottom edge.
    let reset = rect_of(&panel, "reset_transform");
    assert!(
        screen.contains_rect(reset),
        "{reset:?} is not in {screen:?}"
    );
    let mut close = rect_of(&panel, "close_node");
    assert!(
        close.top() >= screen.bottom(),
        "Close at {close:?} is already in the window {screen:?}, so nothing here scrolls"
    );

    // Turn the wheel over the menu until it stops moving.
    let over = reset.center();
    frame(
        &mut panel,
        &mut state,
        vec![egui::Event::PointerMoved(over)],
    );
    for _ in 0..40 {
        let wheel = egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Line,
            delta: egui::vec2(0.0, -3.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: egui::Modifiers::NONE,
        };
        frame(&mut panel, &mut state, vec![wheel]);
        for _ in 0..3 {
            frame(&mut panel, &mut state, Vec::new());
        }
        let now = rect_of(&panel, "close_node");
        if now == close {
            break;
        }
        close = now;
    }
    assert!(
        screen.contains_rect(close),
        "Close is at {close:?} after scrolling, outside the window {screen:?}"
    );

    // And a click on it there reaches it.
    let pos = close.center();
    frame(&mut panel, &mut state, vec![egui::Event::PointerMoved(pos)]);
    frame(&mut panel, &mut state, vec![press(pos, true)]);
    let response = frame(&mut panel, &mut state, vec![press(pos, false)]);
    assert_eq!(response.close_node, Some(id));
}

/// The other order: the row's selected state changed, and only *then* is the
/// menu asked for.
#[test]
fn the_context_menu_opens_on_a_row_whose_selection_just_changed() {
    let mut state = misaligned_pair();
    let a = state.scene[0].id;
    let b = state.scene[1].id;
    state.select_recon(a);
    let (mut panel, ctx) = settled(&mut state);

    // Click the row and apply the selection the way `dock.rs` does.
    let response = click(&mut panel, &ctx, &mut state, row_id(b, "node_label"));
    assert_eq!(response.select_recon, Some(b), "the row did not select");
    state.select_recon(b);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());

    open_context_menu(&mut panel, &ctx, &mut state, row_id(b, "node_label"));
    assert!(
        context_menu_open(&panel, b),
        "no menu on a row that had just been selected"
    );
}

/// Double-click still frames the node, and a right-click is not a selection.
#[test]
fn the_row_keeps_select_on_click_and_zoom_on_double_click() {
    let mut state = shared_shoot(2);
    let second = state.scene[1].id;
    let (mut panel, ctx) = settled(&mut state);

    let pos = panel
        .hit_rect(row_id(second, "node_label"))
        .expect("the row")
        .center();
    click_at(&mut panel, &ctx, &mut state, pos);
    let response = click_at(&mut panel, &ctx, &mut state, pos);
    assert_eq!(
        response.zoom_to_node,
        Some(second),
        "double-clicking the row did not ask for a zoom-to-fit"
    );

    let response = run_frame(
        &mut panel,
        &ctx,
        &mut state,
        vec![
            button(pos, egui::PointerButton::Secondary, true),
            button(pos, egui::PointerButton::Secondary, false),
        ],
    );
    assert_eq!(
        response.select_recon, None,
        "a right-click on the row selected it as well as opening its menu"
    );
}

/// The toggles keep their own clicks: the row-wide target must not swallow
/// them, and they are not a place the node's menu comes from either.
#[test]
fn the_eye_and_cursor_toggles_are_not_part_of_the_rows_target() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    let response = click(&mut panel, &ctx, &mut state, row_id(id, "node_eye"));
    assert!(!state.scene[0].visible, "the eye stopped hiding the node");
    assert_eq!(
        response.select_recon, None,
        "the row underneath the eye took the click too"
    );

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_cursor"));
    assert!(
        !context_menu_open(&panel, id),
        "right-clicking a toggle opened the node's menu"
    );
}

// ── Align to… ───────────────────────────────────────────────────────────

#[test]
fn the_align_menu_lists_every_other_loaded_node() {
    let mut state = misaligned_pair();
    let a = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    open_align_menu(&mut panel, &ctx, &mut state, a);

    assert!(
        panel.hit_rect(row_id(a, "align_to_run_b")).is_some(),
        "the other node is not offered as a target"
    );
    assert!(
        panel.hit_rect(row_id(a, "align_to_run_a")).is_none(),
        "a node was offered as a target for itself"
    );
}

#[test]
fn picking_a_target_reports_the_align_with_the_chosen_options() {
    let mut state = misaligned_pair();
    let (a, b) = (state.scene[0].id, state.scene[1].id);
    let (mut panel, ctx) = settled(&mut state);

    open_align_menu(&mut panel, &ctx, &mut state, b);
    let response = click(&mut panel, &ctx, &mut state, row_id(b, "align_to_run_a"));

    assert_eq!(
        response.align_node,
        Some((b, a, AlignOptions::default())),
        "the source, target or options did not reach the response"
    );
    // The panel reports; `dock.rs` applies. Nothing was fitted behind its back.
    assert!(!state.scene[1].has_transform());
}

#[test]
fn the_align_options_are_remembered_and_travel_with_the_request() {
    let mut state = misaligned_pair();
    let (a, b) = (state.scene[0].id, state.scene[1].id);
    let (mut panel, ctx) = settled(&mut state);

    open_align_menu(&mut panel, &ctx, &mut state, b);
    click(&mut panel, &ctx, &mut state, row_id(b, "align_points"));
    click(&mut panel, &ctx, &mut state, row_id(b, "align_rigid"));
    let response = click(&mut panel, &ctx, &mut state, row_id(b, "align_to_run_a"));

    assert_eq!(
        response.align_node,
        Some((
            b,
            a,
            AlignOptions {
                source: AlignSource::Points,
                estimate_scale: false,
            }
        )),
    );
}

#[test]
fn the_point_mode_is_offered_when_a_node_has_no_feature_indexes() {
    let mut state = misaligned_pair();
    let (a, b) = (state.scene[0].id, state.scene[1].id);
    // Node A carries embedded keypoints, so the fit matches points by keypoint
    // position rather than by feature index; the menu does not grey it out.
    let tracks = state.scene[0].recon().point_set.tracks.len();
    let images = state.scene[0].recon().image_set.images.len();
    let set = &mut state.scene[0].recon_mut().point_set;
    set.keypoints_xy = Some(ndarray::Array2::<f32>::from_elem((tracks, 2), 100.0));
    set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; images],
    };
    let (mut panel, ctx) = settled(&mut state);

    open_align_menu(&mut panel, &ctx, &mut state, b);
    click(&mut panel, &ctx, &mut state, row_id(b, "align_points"));
    let response = click(&mut panel, &ctx, &mut state, row_id(b, "align_to_run_a"));

    let (source, target, options) = response.align_node.expect("the target is clickable");
    assert_eq!((source, target), (b, a));
    assert_eq!(
        options.source,
        AlignSource::Points,
        "the Points radio did not switch the mode"
    );
}

#[test]
fn reset_transform_is_offered_only_once_a_node_has_one() {
    let mut state = misaligned_pair();
    let (a, b) = (state.scene[0].id, state.scene[1].id);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(b, "node_label"));
    let response = click(&mut panel, &ctx, &mut state, row_id(b, "reset_transform"));
    assert_eq!(
        response.reset_transform, None,
        "an untransformed node offered a reset that would do nothing"
    );

    state.align_node(b, a, AlignOptions::default());
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(b, "node_label"));
    let response = click(&mut panel, &ctx, &mut state, row_id(b, "reset_transform"));
    assert_eq!(response.reset_transform, Some(b));
}

// ── Tint ────────────────────────────────────────────────────────────────

/// Open a reconstruction row's `Tint ▸` submenu, leaving its entries laid out
/// and clickable.
fn open_tint_menu(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    node: crate::scene::ReconId,
) {
    open_context_menu(panel, ctx, state, row_id(node, "node_label"));
    click(panel, ctx, state, row_id(node, "tint_menu"));
    run_frame(panel, ctx, state, Vec::new());
}

#[test]
fn the_tint_menu_offers_original_and_the_whole_palette() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    open_tint_menu(&mut panel, &ctx, &mut state, id);

    assert!(
        panel.hit_rect(row_id(id, "tint_original")).is_some(),
        "the Tint menu offers no way back to the original colors"
    );
    for color in TINT_PALETTE.iter() {
        assert!(
            panel
                .hit_rect(row_id(id, &format!("tint_{}", color.name)))
                .is_some(),
            "the palette entry {:?} was not drawn",
            color.name,
        );
    }
}

#[test]
fn picking_a_tint_writes_it_to_the_node_and_picking_original_takes_it_off() {
    let mut state = shared_shoot(2);
    let id = state.scene[0].id;
    let chosen = &TINT_PALETTE[5]; // Vermillion
    let (mut panel, ctx) = settled(&mut state);
    assert_eq!(state.scene[0].tint, NodeTint::Original);

    open_tint_menu(&mut panel, &ctx, &mut state, id);
    click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, &format!("tint_{}", chosen.name)),
    );

    // A tint is per-node display state, so unlike `Solo` it is written straight
    // into the node rather than reported for `dock.rs` to apply.
    assert_eq!(state.scene[0].tint, NodeTint::Tint(chosen));
    assert_eq!(
        state.scene[1].tint,
        NodeTint::Original,
        "tinting one node tinted its neighbour"
    );

    // The menu is still standing, which is the point of it: a color is chosen
    // by looking at the viewport, so the next entry has to be one click away.
    click(&mut panel, &ctx, &mut state, row_id(id, "tint_original"));
    assert_eq!(state.scene[0].tint, NodeTint::Original);
}

/// The swatch is how a tinted node is identifiable in the tree rather than only
/// in the viewport. Painted, not written, so what is recorded is the rect.
#[test]
fn only_a_tinted_row_gets_a_swatch() {
    let mut state = shared_shoot(2);
    let (first, second) = (state.scene[0].id, state.scene[1].id);
    state.scene[0].tint = NodeTint::Tint(&TINT_PALETTE[1]);
    let (panel, _ctx) = settled(&mut state);

    assert!(
        panel.hit_rect(row_id(first, "node_tint_swatch")).is_some(),
        "the tinted node got no swatch"
    );
    assert!(
        panel.hit_rect(row_id(second, "node_tint_swatch")).is_none(),
        "an untinted node was given a swatch anyway"
    );
    // Reserved on every row, marked or not, so a tint does not shove the name
    // sideways (the accent bar's rule).
    assert_eq!(
        panel.hit_rect(row_id(first, "node_label")).unwrap().left(),
        panel.hit_rect(row_id(second, "node_label")).unwrap().left(),
    );
}

/// Tinting is a display change and nothing else: walking through the menu must
/// not move the selection, least of all onto the row the menu belongs to.
#[test]
fn working_the_tint_menu_leaves_the_selection_where_it_was() {
    let mut state = shared_shoot(2);
    let (first, second) = (state.scene[0].id, state.scene[1].id);
    state.select_image(Some(ImageRef::new(first, 2)));
    let (mut panel, ctx) = settled(&mut state);

    open_tint_menu(&mut panel, &ctx, &mut state, second);
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(second, &format!("tint_{}", TINT_PALETTE[0].name)),
    );

    assert_eq!(response.select_recon, None, "the tint menu selected a node");
    assert_eq!(state.selected_recon, Some(first));
    assert_eq!(state.selected_image, Some(ImageRef::new(first, 2)));
    assert_eq!(state.scene[1].tint, NodeTint::Tint(&TINT_PALETTE[0]));
}

#[test]
fn an_untinted_node_writes_the_original_colors_convention() {
    // `a == 0` is what every scene shader reads as "leave my colors alone".
    assert_eq!(NodeTint::Original.to_uniform(), [0.0; 4]);
    assert_eq!(NodeTint::Original.rgb(), None);

    let tint = NodeTint::Tint(&TINT_PALETTE[0]);
    let uniform = tint.to_uniform();
    assert_eq!(uniform[3], crate::scene::TINT_STRENGTH);
    assert!(
        uniform[3] > 0.0 && uniform[3] < 1.0,
        "a tint is a mix, not a repaint"
    );
    assert_eq!(tint.rgb(), Some(TINT_PALETTE[0].rgb));
}

/// A tint's colour reaches the shaders in linear light, the light they mix in,
/// so the sRGB scene target encodes a fully tinted colour back to the palette
/// entry's own bytes.
#[test]
fn a_tint_reaches_the_shaders_in_linear_light() {
    use egui::ecolor::gamma_u8_from_linear_f32;
    for entry in &TINT_PALETTE {
        let uniform = NodeTint::Tint(entry).to_uniform();
        let encoded = [0, 1, 2].map(|k| gamma_u8_from_linear_f32(uniform[k]));
        assert_eq!(encoded, entry.rgb, "{}", entry.name);
        // A channel strictly between 0 and 255 is darker in linear light.
        for (linear, byte) in uniform.iter().zip(entry.rgb) {
            if byte > 0 && byte < 255 {
                assert!(*linear < f32::from(byte) / 255.0, "{}", entry.name);
            }
        }
    }
}

/// The palette is meant to be told apart at a glance, so no two entries may be
/// near-identical — and none of them may be the background this viewer paints
/// on, which is what an eighth, black Okabe–Ito entry would have amounted to.
///
/// The floor is the palette's own closest pair, Orange and Vermillion, 82 apart
/// in summed channel distance; a crude metric, but enough to catch a duplicate
/// or a near-black entry added later.
#[test]
fn the_palette_entries_are_mutually_distinguishable() {
    for (i, a) in TINT_PALETTE.iter().enumerate() {
        let sum: u32 = a.rgb.iter().map(|&c| c as u32).sum();
        assert!(sum > 120, "{:?} is too dark to read as a tint", a.name);
        for b in TINT_PALETTE.iter().skip(i + 1) {
            let distance: u32 = (0..3)
                .map(|k| (a.rgb[k] as i32 - b.rgb[k] as i32).unsigned_abs())
                .sum();
            assert!(
                distance >= 82,
                "{:?} and {:?} are only {distance} apart",
                a.name,
                b.name,
            );
        }
    }
}

// ── Solo ────────────────────────────────────────────────────────────────

#[test]
fn the_solo_toggle_reports_the_row_it_sits_on() {
    let mut state = shared_shoot(3);
    let second = state.scene[1].id;
    let (mut panel, ctx) = settled(&mut state);

    let response = click(&mut panel, &ctx, &mut state, row_id(second, "node_solo"));
    assert_eq!(response.toggle_solo, Some(second));
    // The panel reports; `dock.rs` applies. Solo is app state, not node state,
    // so nothing was soloed behind its back — and no eye moved either.
    assert_eq!(state.solo, None);
    assert!(state.scene.iter().all(|n| n.visible));
}

/// Solo lives on the row, so the row-wide click target must not swallow it and
/// it must not be a place the node's menu comes from — the eye's contract.
#[test]
fn the_solo_toggle_is_not_part_of_the_rows_target() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    let response = click(&mut panel, &ctx, &mut state, row_id(id, "node_solo"));
    assert_eq!(response.toggle_solo, Some(id));
    assert_eq!(
        response.select_recon, None,
        "the row underneath the solo toggle took the click too"
    );

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_solo"));
    assert!(
        !context_menu_open(&panel, id),
        "right-clicking the solo toggle opened the node's menu"
    );
}

/// Clicking `S` on the soloed node ends the solo rather than re-soloing it.
#[test]
fn the_solo_toggle_reports_the_soloed_node_again_to_switch_it_off() {
    let mut state = shared_shoot(2);
    let first = state.scene[0].id;
    state.toggle_solo(first);
    let (mut panel, ctx) = settled(&mut state);

    let response = click(&mut panel, &ctx, &mut state, row_id(first, "node_solo"));
    assert_eq!(response.toggle_solo, Some(first));
    state.toggle_solo(first); // what `dock.rs` does with it
    assert_eq!(state.solo, None);
}

// ── Solo state (no frame needed) ────────────────────────────────────────

/// Effective visibility is one rule — eye AND solo — and every consumer reads
/// it. Here it is directly.
#[test]
fn soloing_hides_every_other_node_without_touching_their_eyes() {
    use crate::scene::is_visible;

    let mut state = shared_shoot(3);
    let second = state.scene[1].id;
    // One node the user had already hidden by hand, which is what makes
    // "restore what was there" a real requirement rather than "show everything".
    state.scene[2].visible = false;

    state.toggle_solo(second);
    assert!(!is_visible(&state.scene[0], state.solo));
    assert!(is_visible(&state.scene[1], state.solo));
    assert!(!is_visible(&state.scene[2], state.solo));
    // The eyes are untouched: solo overlays them rather than editing them.
    assert!(state.scene[0].visible && state.scene[1].visible && !state.scene[2].visible);

    state.toggle_solo(second);
    assert_eq!(state.solo, None);
    assert!(is_visible(&state.scene[0], state.solo));
    assert!(is_visible(&state.scene[1], state.solo));
    assert!(
        !is_visible(&state.scene[2], state.solo),
        "un-soloing revealed a node the user had hidden before the solo"
    );
}

#[test]
fn soloing_a_second_node_moves_the_solo_rather_than_adding_to_it() {
    use crate::scene::is_visible;

    let mut state = shared_shoot(3);
    let (a, b) = (state.scene[0].id, state.scene[1].id);

    state.toggle_solo(a);
    state.toggle_solo(b);

    assert_eq!(state.solo, Some(b));
    assert!(!is_visible(&state.scene[0], state.solo));
    assert!(is_visible(&state.scene[1], state.solo));
}

#[test]
fn an_eye_toggled_while_soloed_takes_effect_when_the_solo_ends() {
    use crate::scene::is_visible;

    let mut state = shared_shoot(2);
    let (a, b) = (state.scene[0].id, state.scene[1].id);
    state.toggle_solo(a);

    // Switching the hidden node's eye off while it is soloed away: it changes
    // nothing on screen now, and everything the moment the solo ends.
    state.scene[1].visible = false;
    assert!(!is_visible(&state.scene[1], state.solo));

    state.toggle_solo(a);
    assert!(is_visible(&state.scene[0], state.solo));
    assert!(!is_visible(&state.scene[1], state.solo));

    // And the soloed node's own eye still applies while it is soloed: solo says
    // "hide the others", not "force this one on".
    state.toggle_solo(b);
    assert!(!is_visible(&state.scene[1], state.solo));
}

#[test]
fn closing_the_soloed_node_ends_the_solo() {
    use crate::scene::is_visible;

    let mut state = shared_shoot(3);
    let second = state.scene[1].id;
    state.toggle_solo(second);

    state.close_node(second).expect("nothing is running");

    // A solo naming a node that is gone would hide the whole scene, with
    // nothing left on screen to explain why.
    assert_eq!(state.solo, None);
    assert!(state.scene.iter().all(|n| is_visible(n, state.solo)));
}

#[test]
fn closing_another_node_leaves_the_solo_alone() {
    let mut state = shared_shoot(3);
    let (first, second) = (state.scene[0].id, state.scene[1].id);
    state.toggle_solo(second);

    state.close_node(first).expect("nothing is running");
    assert_eq!(state.solo, Some(second));

    state.close_all().expect("nothing is running");
    assert_eq!(state.solo, None);
}

#[test]
fn opening_a_file_ends_a_solo_so_the_new_node_is_not_born_hidden() {
    let mut state = shared_shoot(2);
    let first = state.scene[0].id;
    state.toggle_solo(first);

    state.append_node(file_node("/runs/new.sfmr", 8, "IMG"));

    assert_eq!(state.solo, None);
}

#[test]
fn stepping_carries_an_active_solo_to_the_node_it_lands_on() {
    let mut state = shared_shoot(3);
    let ids: Vec<_> = state.scene.iter().map(|n| n.id).collect();
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();

    // No solo, no solo: stepping never starts one.
    step(&mut viewer, &ctx, &mut state, true);
    assert_eq!(state.solo, None);

    state.toggle_solo(ids[1]);
    step(&mut viewer, &ctx, &mut state, true);
    assert_eq!(state.selected_recon, Some(ids[2]));
    assert_eq!(
        state.solo,
        Some(ids[2]),
        "the solo stayed behind on the node we stepped away from, so `]` \
         appeared to do nothing at all"
    );
}

// ── Transforms (no frame needed) ────────────────────────────────────────

#[test]
fn every_node_loads_in_its_own_frame() {
    let state = misaligned_pair();
    assert!(state.scene.iter().all(|n| !n.has_transform()));
}

#[test]
fn aligning_puts_the_source_node_where_the_target_is_drawn() {
    for source in [AlignSource::Cameras, AlignSource::Points] {
        let mut state = misaligned_pair();
        let (a, b) = (state.scene[0].id, state.scene[1].id);

        state.align_node(
            b,
            a,
            AlignOptions {
                source,
                estimate_scale: true,
            },
        );

        let error =
            worst_display_error(&state.scene[1], &state.scene[0], &Se3Transform::identity());
        assert!(
            error < 1e-9,
            "{source:?}: worst displayed error {error} after aligning run_b onto run_a"
        );
        assert!(state.scene[1].has_transform());
        // The target is never modified.
        assert!(!state.scene[0].has_transform());
    }
}

#[test]
fn an_align_lands_in_the_targets_currently_displayed_frame() {
    let mut state = misaligned_pair();
    let (a, b) = (state.scene[0].id, state.scene[1].id);
    // Pretend run_a was itself aligned onto something earlier, so it is already
    // displayed somewhere other than its own coordinates.
    let target_frame = Se3Transform::new(
        RotQuaternion::from_axis_angle(Vector3::new(1.0, 0.0, 0.0), 1.1).unwrap(),
        Vector3::new(-7.0, 3.0, 0.5),
        0.25,
    );
    *state.scene[0].history.transform_mut() = target_frame.clone();

    state.align_node(b, a, AlignOptions::default());

    // `source.transform = target.transform ∘ T_fit`: run_b lands on top of run_a
    // *as drawn*, so aligning C→B after B→A chains as expected.
    let error = worst_display_error(&state.scene[1], &state.scene[0], &target_frame);
    assert!(error < 1e-9, "worst displayed error {error} after chaining");
}

#[test]
fn an_aligned_nodes_cameras_are_looked_through_where_they_are_drawn() {
    let mut state = misaligned_pair();
    let (a, b) = (state.scene[0].id, state.scene[1].id);
    state.align_node(b, a, AlignOptions::default());

    // The pose `enter_camera_view` builds its end state from. run_b's camera 3,
    // through run_b's transform, has to land on run_a's camera 3 — same photo,
    // two solves, one viewpoint — or "look through this camera" would show the
    // transformed scene from an untransformed viewpoint.
    let (rotation, centre) = crate::viewer_3d::transformed_pose(
        &state.scene[1].recon().image_set.images[3],
        state.scene[1].transform(),
    );
    let expected = &state.scene[0].recon().image_set.images[3];
    assert!(
        (centre - expected.camera_center()).norm() < 1e-9,
        "camera centre {centre:?} is not the target's {:?}",
        expected.camera_center(),
    );
    assert!(
        rotation.angle_to(&expected.quaternion_wxyz) < 1e-9,
        "the composed orientation is off by {} rad",
        rotation.angle_to(&expected.quaternion_wxyz),
    );
}

#[test]
fn the_status_message_reports_the_fit() {
    let mut state = misaligned_pair();
    let (a, b) = (state.scene[0].id, state.scene[1].id);

    state.align_node(b, a, AlignOptions::default());

    let status = state.status_message().expect("a status message");
    assert!(
        status.starts_with("Aligned run_b → run_a: ")
            && status.contains(" cameras, RMS ")
            && status.contains("; images paired: 0 by file hash, "),
        "unexpected status line: {status}"
    );
}

#[test]
fn a_failed_align_leaves_the_transform_alone_and_says_why() {
    let mut state = misaligned_pair();
    let (a, b) = (state.scene[0].id, state.scene[1].id);
    for (i, image) in state.scene[1]
        .recon_mut()
        .image_set
        .images
        .iter_mut()
        .enumerate()
    {
        image.name = format!("unrelated_{i:03}.jpg");
    }

    state.align_node(b, a, AlignOptions::default());

    assert!(
        !state.scene[1].has_transform(),
        "a failed fit still moved the node"
    );
    let status = state.status_message().expect("a status message");
    assert!(
        status.starts_with("Align run_b → run_a failed: "),
        "unexpected status line: {status}"
    );
}

#[test]
fn aligning_a_node_to_itself_does_nothing() {
    let mut state = misaligned_pair();
    let b = state.scene[1].id;
    state.align_node(b, b, AlignOptions::default());
    assert!(!state.scene[1].has_transform());
}

#[test]
fn resetting_a_transform_returns_the_node_to_its_own_frame() {
    let mut state = misaligned_pair();
    let (a, b) = (state.scene[0].id, state.scene[1].id);
    state.align_node(b, a, AlignOptions::default());
    assert!(state.scene[1].has_transform());

    state
        .reset_node_transform(b)
        .expect("a node with a transform");

    assert!(!state.scene[1].has_transform());
    assert_eq!(state.scene[1].transform().scale, 1.0);
    // Both are versions of the node's framing, so the reset steps back to
    // the fit and the fit steps back to the node's own frame.
    state.undo(b).expect("undo the reset");
    assert!(state.scene[1].has_transform());
    state.undo(b).expect("undo the fit");
    assert!(!state.scene[1].has_transform());
    assert!(!state.scene[1].is_dirty());
}

// ── Node lifecycle (no frame needed) ────────────────────────────────────

#[test]
fn labels_are_disambiguated_when_two_files_share_a_stem() {
    let mut state = AppState::new();
    state.append_node(file_node("/a/run.sfmr", 8, "IMG"));
    state.append_node(file_node("/b/run.sfmr", 8, "IMG"));
    state.append_node(file_node("/c/run.sfmr", 8, "IMG"));
    state.append_node(file_node("/d/other.sfmr", 8, "IMG"));

    let labels: Vec<_> = state.scene.iter().map(|n| n.label.as_str()).collect();
    assert_eq!(labels, ["run", "run (2)", "run (3)", "other"]);
}

#[test]
fn closing_a_node_purges_its_caches_and_selection() {
    let mut state = shared_shoot(2);
    let first = state.scene[0].id;
    let second = state.scene[1].id;
    let photograph =
        crate::state::photograph_path(state.scene[0].recon(), 0).expect("the node has an image 0");
    state.insert_photograph(
        first,
        0,
        sfmtool_core::camera::image::ImageU8::new(2, 2, 3, vec![9; 12]).unwrap(),
    );
    for id in [first, second] {
        state.sift_cache.insert(
            ImageRef::new(id, 0),
            CachedSiftFeatures {
                positions_xy: vec![[0.0, 0.0]],
                affine_shapes: vec![[[1.0, 0.0], [0.0, 1.0]]],
                read_count: 1,
                other_extraction: None,
            },
        );
    }
    state.select_image(Some(ImageRef::new(first, 3)));
    state.hovered_point = Some(PointRef::new(first, 1));

    state.close_node(first).expect("nothing is running");

    assert_eq!(state.scene.len(), 1);
    assert!(
        state.sift_cache.keys().all(|k| k.recon == second),
        "the SIFT cache kept entries for the closed node"
    );
    // The photographs are keyed by path, not by node, and are kept for the
    // next node that reads the same file.
    assert!(
        state.photographs.peek(&photograph).is_some(),
        "closing a node dropped a decoded photograph"
    );
    assert_eq!(state.selected_image, None, "selection outlived its node");
    assert_eq!(state.hovered_point, None, "hover outlived its node");
    // The other node's entries are untouched.
    assert!(state.sift_cache.contains_key(&ImageRef::new(second, 0)));
}

#[test]
fn closing_the_selected_node_falls_back_to_the_first_remaining() {
    let mut state = shared_shoot(3);
    let ids: Vec<_> = state.scene.iter().map(|n| n.id).collect();
    state.select_recon(ids[1]);

    state.close_node(ids[1]).expect("nothing is running");
    assert_eq!(state.selected_recon, Some(ids[0]));

    // Closing an unselected node leaves the selection alone.
    state.close_node(ids[2]).expect("nothing is running");
    assert_eq!(state.selected_recon, Some(ids[0]));

    // An empty scene means no selection at all.
    state.close_node(ids[0]).expect("nothing is running");
    assert_eq!(state.selected_recon, None);
    assert!(state.scene.is_empty());
}

#[test]
fn close_all_empties_the_scene_and_keeps_the_photographs() {
    let mut state = shared_shoot(2);
    let id = state.scene[0].id;
    let photograph =
        crate::state::photograph_path(state.scene[0].recon(), 0).expect("the node has an image 0");
    state.insert_photograph(
        id,
        0,
        sfmtool_core::camera::image::ImageU8::new(2, 2, 3, vec![9; 12]).unwrap(),
    );
    state.select_image(Some(ImageRef::new(id, 0)));

    state.close_all().expect("nothing is running");
    assert!(state.scene.is_empty());
    assert_eq!(state.selected_recon, None);
    assert_eq!(state.selected_image, None);
    // Reopening the same file reuses the pixels; the cache's byte budget,
    // not the scene, bounds what it holds.
    assert!(
        state.photographs.peek(&photograph).is_some(),
        "closing everything dropped a decoded photograph"
    );
}

#[test]
fn selecting_a_reconstruction_clears_finer_selection_from_other_nodes() {
    let mut state = shared_shoot(2);
    let first = state.scene[0].id;
    let second = state.scene[1].id;
    state.select_image(Some(ImageRef::new(first, 2)));
    state.selected_point = Some(PointRef::new(first, 5));
    // Hover is exempt — it is transient and may touch any visible node.
    state.hovered_image = Some(ImageRef::new(first, 9));

    state.select_recon(second);
    assert_eq!(state.selected_recon, Some(second));
    assert_eq!(state.selected_image, None);
    assert_eq!(state.selected_point, None);
    assert_eq!(
        state.hovered_image,
        Some(ImageRef::new(first, 9)),
        "hover was cleared, but it is exempt from the invariant"
    );

    // Re-selecting the node the selection already lives in changes nothing.
    state.select_image(Some(ImageRef::new(second, 1)));
    state.select_recon(second);
    assert_eq!(state.selected_image, Some(ImageRef::new(second, 1)));
}

#[test]
fn selecting_an_image_or_point_selects_its_reconstruction_too() {
    let mut state = shared_shoot(2);
    let first = state.scene[0].id;
    let second = state.scene[1].id;
    state.select_recon(first);

    state.select_image(Some(ImageRef::new(second, 4)));
    assert_eq!(state.selected_recon, Some(second));

    state.select_point(PointRef::new(first, 4));
    assert_eq!(state.selected_recon, Some(first));
    assert_eq!(
        state.selected_image, None,
        "the image selection belonged to the node we just left"
    );
}

#[test]
fn opening_a_file_appends_a_node_rather_than_replacing_the_scene() {
    let mut state = AppState::new();
    state.append_node(file_node("/runs/a.sfmr", 8, "IMG"));
    state.append_node(file_node("/runs/b.sfmr", 8, "IMG"));
    assert_eq!(state.scene.len(), 2);
    assert_eq!(state.selected_recon, Some(state.scene[1].id));
}

// ── `[` / `]` stepping ──────────────────────────────────────────────────

/// Deliver one `[` or `]` press to `handle_recon_step`, the way `dock.rs` does.
fn step(viewer: &mut Viewer3D, ctx: &egui::Context, state: &mut AppState, forward: bool) {
    let key = if forward {
        egui::Key::CloseBracket
    } else {
        egui::Key::OpenBracket
    };
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), VIEWPORT)),
        events: vec![egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::default(),
        }],
        ..Default::default()
    };
    crate::test_support::run_frame_headless(ctx, input, |ui| viewer.handle_recon_step(ui, state));
}

#[test]
fn bracket_keys_step_the_selected_reconstruction_in_tree_order() {
    let mut state = shared_shoot(3);
    let ids: Vec<_> = state.scene.iter().map(|n| n.id).collect();
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();

    step(&mut viewer, &ctx, &mut state, true);
    assert_eq!(state.selected_recon, Some(ids[1]));
    step(&mut viewer, &ctx, &mut state, true);
    assert_eq!(state.selected_recon, Some(ids[2]));
    // Wraps.
    step(&mut viewer, &ctx, &mut state, true);
    assert_eq!(state.selected_recon, Some(ids[0]));
    step(&mut viewer, &ctx, &mut state, false);
    assert_eq!(state.selected_recon, Some(ids[2]));
}

#[test]
fn stepping_carries_the_selection_to_the_same_named_image() {
    let mut state = shared_shoot(2);
    let ids: Vec<_> = state.scene.iter().map(|n| n.id).collect();
    // Shift the second node's images by one, so the same name sits at a
    // different index — an index-based carry-over would land on the wrong photo.
    state.scene[1].recon_mut().image_set.images.rotate_left(1);
    let name = state.scene[0].recon().image_set.images[3].name.clone();
    let expected = state.scene[1]
        .recon()
        .image_set
        .images
        .iter()
        .position(|i| i.name == name)
        .expect("the name is present in the second node");
    assert_ne!(
        expected, 3,
        "the fixture did not actually shift the indices"
    );

    state.select_image(Some(ImageRef::new(ids[0], 3)));
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();
    step(&mut viewer, &ctx, &mut state, true);

    assert_eq!(state.selected_recon, Some(ids[1]));
    assert_eq!(state.selected_image, Some(ImageRef::new(ids[1], expected)));
}

#[test]
fn stepping_clears_the_finer_selection_when_the_name_is_absent() {
    let mut state = AppState::new();
    state.append_node(file_node("/runs/a.sfmr", 16, "LEFT"));
    state.append_node(file_node("/runs/b.sfmr", 16, "RIGHT"));
    let ids: Vec<_> = state.scene.iter().map(|n| n.id).collect();
    state.select_recon(ids[0]);
    state.select_image(Some(ImageRef::new(ids[0], 2)));
    state.selected_point = Some(PointRef::new(ids[0], 5));

    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();
    step(&mut viewer, &ctx, &mut state, true);

    assert_eq!(state.selected_recon, Some(ids[1]));
    assert_eq!(state.selected_image, None);
    assert_eq!(state.selected_point, None);
}

#[test]
fn stepping_carries_the_camera_view_to_the_same_named_image() {
    let mut state = shared_shoot(2);
    let ids: Vec<_> = state.scene.iter().map(|n| n.id).collect();
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();

    // Enter camera view on the first node's image 3, without the animation:
    // `switch_camera_view` needs an active view, so seed one directly.
    let image = ImageRef::new(ids[0], 3);
    viewer.camera_view = Some(crate::viewer_3d::CameraViewMode {
        image,
        name: state.scene[0].recon().image_set.images[image.index()]
            .name
            .clone(),
        r_world_from_cam: state.scene[0].recon().image_set.images[3]
            .quaternion_wxyz
            .inverse(),
        switching_to: None,
    });
    state.select_image(Some(image));

    step(&mut viewer, &ctx, &mut state, true);
    // The step waits for the photograph; the frame it lands in finishes it.
    let target = viewer.switching_to().expect("a step").image;
    assert_eq!(target.recon, ids[1], "the camera view stayed behind");
    viewer.finish_camera_view_switch(&state.scene[1]);
    let now = viewer.camera_view.as_ref().expect("still in camera view");
    assert_eq!(now.image, target);
    assert_eq!(
        state.scene[1].recon().image_set.images[now.image.index()].name,
        state.scene[0].recon().image_set.images[3].name,
    );
}

#[test]
fn stepping_drops_a_camera_view_whose_image_has_no_counterpart() {
    let mut state = AppState::new();
    state.append_node(file_node("/runs/a.sfmr", 16, "LEFT"));
    state.append_node(file_node("/runs/b.sfmr", 16, "RIGHT"));
    let ids: Vec<_> = state.scene.iter().map(|n| n.id).collect();
    state.select_recon(ids[0]);
    let image = ImageRef::new(ids[0], 1);
    state.select_image(Some(image));
    let mut viewer = Viewer3D::new();
    viewer.camera_view = Some(crate::viewer_3d::CameraViewMode {
        image,
        name: state.scene[0].recon().image_set.images[image.index()]
            .name
            .clone(),
        r_world_from_cam: state.scene[0].recon().image_set.images[1]
            .quaternion_wxyz
            .inverse(),
        switching_to: None,
    });

    let ctx = egui::Context::default();
    step(&mut viewer, &ctx, &mut state, true);
    assert!(
        viewer.camera_view.is_none(),
        "the camera view kept pointing into the node we stepped away from"
    );
}

#[test]
fn stepping_does_nothing_with_a_single_node_loaded() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    state.select_image(Some(ImageRef::new(id, 2)));
    let mut viewer = Viewer3D::new();
    let ctx = egui::Context::default();

    step(&mut viewer, &ctx, &mut state, true);
    assert_eq!(state.selected_recon, Some(id));
    assert_eq!(
        state.selected_image,
        Some(ImageRef::new(id, 2)),
        "stepping to the only node cleared the selection"
    );
}

// ── Window title and stats ──────────────────────────────────────────────

#[test]
fn the_window_title_names_the_first_file_and_counts_the_rest() {
    let mut state = AppState::new();
    assert_eq!(state.window_title(), "SfM Explorer");

    state.append_node(file_node("/runs/run_a.sfmr", 8, "IMG"));
    assert_eq!(state.window_title(), "SfM Explorer - run_a.sfmr");

    state.append_node(file_node("/runs/run_b.sfmr", 8, "IMG"));
    state.append_node(file_node("/runs/run_c.sfmr", 8, "IMG"));
    assert_eq!(state.window_title(), "SfM Explorer - run_a.sfmr (+2)");
}

#[test]
fn a_nameless_first_node_leaves_the_base_window_title_alone() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(8)));
    assert_eq!(state.window_title(), "SfM Explorer");
    state.append_node(file_node("/runs/run_a.sfmr", 8, "IMG"));
    assert_eq!(state.window_title(), "SfM Explorer");
}

#[test]
fn the_stats_overlay_sums_visible_nodes_and_leads_with_the_count() {
    use crate::viewer_3d::overlay::scene_stats_text;

    let mut state = shared_shoot(2);
    store_as_bearings(state.scene[0].recon_mut(), 3);
    let one_node_points = state.scene[0].recon().point_set.points.len();
    let one_node_images = state.scene[0].recon().image_set.images.len();

    let text = scene_stats_text(&state.scene, None, None, false, 60.0);
    assert_eq!(
        text,
        format!(
            "2 reconstructions | {} points (3 at infinity) | {} images",
            2 * one_node_points,
            2 * one_node_images
        )
    );

    // Hiding a node takes it out of the totals — and with one left, the
    // reconstruction count leads no more.
    state.scene[1].visible = false;
    let text = scene_stats_text(&state.scene, None, None, false, 60.0);
    assert_eq!(
        text,
        format!("{one_node_points} points (3 at infinity) | {one_node_images} images")
    );
}

/// Solo reaches the totals the same way an eye does — the overlay describes
/// what is on screen, and the two switches are composed by one rule.
#[test]
fn the_stats_overlay_counts_only_the_soloed_node() {
    use crate::viewer_3d::overlay::scene_stats_text;

    let mut state = shared_shoot(3);
    let second = state.scene[1].id;
    let points = state.scene[1].recon().point_set.points.len();
    let images = state.scene[1].recon().image_set.images.len();

    state.toggle_solo(second);
    assert_eq!(
        scene_stats_text(&state.scene, state.solo, None, false, 60.0),
        format!("{points} points | {images} images"),
        "the stats line still counted the nodes the solo is hiding"
    );

    // A soloed node whose own eye is off is drawn by nobody.
    state.scene[1].visible = false;
    assert_eq!(
        scene_stats_text(&state.scene, state.solo, None, false, 60.0),
        "0 points | 0 images"
    );
}

#[test]
fn the_hover_overlay_names_the_reconstruction_only_when_several_are_loaded() {
    use crate::scene_renderer::PickTarget;
    use crate::viewer_3d::overlay::hover_overlay_text;

    let mut state = shared_shoot(1);
    let first = state.scene[0].id;
    let name = state.scene[0].recon().image_set.images[1].name.clone();

    let image_pick = Some(PickTarget::Image(ImageRef::new(first, 1)));
    let point_pick = Some(PickTarget::Point(PointRef::new(first, 88)));
    assert_eq!(
        hover_overlay_text(&state.scene, image_pick, None),
        format!("Camera: {name}")
    );
    assert_eq!(
        hover_overlay_text(&state.scene, point_pick, None),
        "Point3D #88"
    );

    state.append_node(file_node("/runs/run_b.sfmr", 8, "IMG"));
    assert_eq!(
        hover_overlay_text(&state.scene, image_pick, None),
        format!("Camera: run_0 / {name}")
    );
    assert_eq!(
        hover_overlay_text(&state.scene, point_pick, None),
        "Point3D run_0 #88"
    );
}

// ── The Camera Images group and the reconstruction row counts ──────────

#[test]
fn the_image_group_is_labelled_camera_images_and_counts_the_images() {
    // The rename is a bug fix: the row counts `recon.images.len()`, which is
    // images and not the intrinsics they share — eight against two here.
    let mut state = AppState::new();
    state.append_node(two_camera_node("/runs/rig.sfmr"));
    let (mut panel, ctx) = settled(&mut state);

    let texts = painted_at_width(&mut panel, &ctx, &mut state, 1200.0);
    assert!(
        texts.iter().any(|t| t == "Camera Images (8)"),
        "no Camera Images group row was painted; got {texts:?}"
    );
    assert!(
        !texts.iter().any(|t| t.starts_with("Cameras (")),
        "the old Cameras label is still being painted: {texts:?}"
    );
}

#[test]
fn the_reconstruction_row_counts_points_images_and_cameras() {
    let mut state = AppState::new();
    state.append_node(two_camera_node("/runs/rig.sfmr"));
    let (mut panel, ctx) = settled(&mut state);

    assert_eq!(
        counts_at_width(&mut panel, &ctx, &mut state, 400.0).as_deref(),
        Some("32 pts · 8 imgs · 2 cams")
    );
}

#[test]
fn the_counts_drop_cameras_then_images_as_the_panel_narrows() {
    let mut state = AppState::new();
    state.append_node(two_camera_node("/runs/rig.sfmr"));
    let (mut panel, ctx) = settled(&mut state);

    let full = "32 pts · 8 imgs · 2 cams".to_string();
    let two = "32 pts · 8 imgs".to_string();
    let one = "32 pts".to_string();

    // Swept rather than asserted at three chosen widths: where each count drops
    // out depends on the font, but the order they drop in does not.
    let mut seen: Vec<String> = Vec::new();
    let mut width = 400.0;
    while let Some(counts) = counts_at_width(&mut panel, &ctx, &mut state, width) {
        if seen.last() != Some(&counts) {
            seen.push(counts);
        }
        width -= 8.0;
    }
    assert_eq!(
        seen,
        vec![full.clone(), two, one],
        "the counts did not elide cameras, then images, exactly once each"
    );

    // And back: the elision is on available width, not a state the row keeps.
    assert_eq!(
        counts_at_width(&mut panel, &ctx, &mut state, 400.0),
        Some(full)
    );
}

// ── The Camera Intrinsics group ─────────────────────────────────────────

#[test]
fn the_intrinsics_group_labels_and_counts_the_cameras_and_lists_them() {
    let mut state = AppState::new();
    state.append_node(two_camera_node("/runs/rig.sfmr"));
    let (mut panel, ctx) = settled(&mut state);

    let texts = painted_at_width(&mut panel, &ctx, &mut state, 1200.0);
    assert!(
        texts.iter().any(|t| t == "Camera Intrinsics (2)"),
        "no Camera Intrinsics group row was painted; got {texts:?}"
    );
    // Two cameras, so the group is open by itself and the rows are there to
    // read: index, model, size, focal length, and how many images use it.
    assert!(
        texts
            .iter()
            .any(|t| t == "#0  PINHOLE  1920×1080  f 1000.0  4 images"),
        "the first camera row is not what the spec draws; got {texts:?}"
    );
    assert!(
        texts
            .iter()
            .any(|t| t == "#1  PINHOLE  1920×1080  f 1000.0  4 images"),
        "the second camera row is missing; got {texts:?}"
    );
}

/// No eye on the group row: intrinsics have no geometry of their own to hide,
/// so the column is left blank rather than filled with a glyph that would
/// answer nothing.
#[test]
fn the_intrinsics_group_row_carries_no_eye() {
    let mut state = AppState::new();
    state.append_node(two_camera_node("/runs/rig.sfmr"));
    let (mut panel, ctx) = settled(&mut state);

    let texts = painted_at_width(&mut panel, &ctx, &mut state, 1200.0);
    let eyes = texts
        .iter()
        .filter(|t| t.as_str() == super::EYE_GLYPH)
        .count();
    assert_eq!(
        eyes, 3,
        "expected exactly the node, Camera Images and Points eyes; got {texts:?}"
    );
}

#[test]
fn clicking_a_camera_row_reports_the_camera_it_names() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));
    let (mut panel, ctx) = settled(&mut state);

    let response = click(&mut panel, &ctx, &mut state, row_id(id, "intrinsics_1"));
    assert_eq!(response.select_camera, Some(CameraRef::new(id, 1)));
    // A camera click is not an image click: the row denotes a set of them.
    assert_eq!(response.select_image, None);
    assert_eq!(response.zoom_to_camera, None);
}

/// Double-click frames every image taken through that camera — the tree's
/// third double-click target, and consistent with the other two: it frames
/// what the row denotes.
#[test]
fn double_clicking_a_camera_row_asks_to_frame_its_images() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));
    let (mut panel, ctx) = settled(&mut state);

    let pos = panel
        .hit_rect(row_id(id, "intrinsics_1"))
        .expect("the camera row")
        .center();
    click_at(&mut panel, &ctx, &mut state, pos);
    let response = click_at(&mut panel, &ctx, &mut state, pos);
    assert_eq!(response.zoom_to_camera, Some(CameraRef::new(id, 1)));
}

#[test]
fn the_intrinsics_group_is_open_at_a_handful_of_cameras_and_collapsed_beyond() {
    let mut few = AppState::new();
    let few_id = few.append_node(camera_count_node("/runs/rig.sfmr", 2));
    let (panel, _ctx) = settled(&mut few);
    assert!(
        panel.hit_rect(row_id(few_id, "intrinsics_0")).is_some(),
        "two cameras should list themselves rather than hide behind a triangle"
    );

    let mut many = AppState::new();
    let many_id = many.append_node(camera_count_node("/runs/solve.sfmr", 5));
    let (panel, _ctx) = settled(&mut many);
    assert!(
        panel.hit_rect(row_id(many_id, "intrinsics_0")).is_none(),
        "past a handful the group should stay out of the way like the image list"
    );
}

/// A camera that varies parameters per image carries the tag naming them on
/// its row, and the other camera's row is as it was.
#[test]
fn a_camera_row_carries_the_tag_of_its_per_image_parameters() {
    let mut node = two_camera_node("/runs/rig.sfmr");
    node.recon_mut().image_set.per_image_adjustments = vec![
        sfmtool_core::reconstruction::PerImageAdjustments {
            focal: true,
            principal_point: true,
            ..Default::default()
        },
        Default::default(),
    ];
    let mut state = AppState::new();
    state.append_node(node);
    let (mut panel, ctx) = settled(&mut state);

    let texts = painted_at_width(&mut panel, &ctx, &mut state, 1200.0);
    assert!(
        texts
            .iter()
            .any(|t| t == "#0  PINHOLE  1920×1080  f 1000.0  4 images  per image: f, pp"),
        "the first camera row does not name its per-image parameters; got {texts:?}"
    );
    assert!(
        texts
            .iter()
            .any(|t| t == "#1  PINHOLE  1920×1080  f 1000.0  4 images"),
        "the second camera row changed; got {texts:?}"
    );
}

#[test]
fn a_camera_no_image_references_reads_zero_images() {
    let mut state = AppState::new();
    state.append_node(unused_camera_node("/runs/rig.sfmr"));
    let (mut panel, ctx) = settled(&mut state);

    let texts = painted_at_width(&mut panel, &ctx, &mut state, 1200.0);
    assert!(
        texts.iter().any(|t| t.ends_with("0 images")),
        "an unreferenced camera should say so rather than be hidden; got {texts:?}"
    );
}

/// Hovering a camera row shows a tooltip and nothing else: cross-panel hover is
/// a two-field protocol, and a third field would have to be threaded through
/// every panel to preview a selection that is one click away.
#[test]
fn hovering_a_camera_row_raises_no_cross_panel_hover() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));
    let (mut panel, ctx) = settled(&mut state);

    let pos = panel
        .hit_rect(row_id(id, "intrinsics_1"))
        .expect("the camera row")
        .center();
    run_frame(
        &mut panel,
        &ctx,
        &mut state,
        vec![egui::Event::PointerMoved(pos)],
    );
    let response = run_frame(
        &mut panel,
        &ctx,
        &mut state,
        vec![egui::Event::PointerMoved(pos)],
    );
    assert!(response.has_pointer, "the panel did not claim the pointer");
    assert_eq!(response.hovered_image, None);
}

// ── The cross-panel sibling highlight (no frame needed) ─────────────────

#[test]
fn the_sibling_set_is_the_images_that_share_the_selected_camera() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));
    state.select_camera(Some(CameraRef::new(id, 1)));

    let node = &state.scene[0];
    assert_eq!(
        crate::scene::camera_sibling_images(node, state.selected_camera),
        vec![4, 5, 6, 7],
        "the sibling set is not the second camera's images"
    );
}

/// Correct but uninformative: highlighting every image in a single-camera
/// reconstruction says nothing, so it is suppressed.
#[test]
fn the_sibling_highlight_is_suppressed_when_every_image_shares_the_camera() {
    let mut state = AppState::new();
    let id = state.append_node(unused_camera_node("/runs/rig.sfmr"));
    state.select_camera(Some(CameraRef::new(id, 0)));

    let node = &state.scene[0];
    assert!(
        crate::scene::camera_sibling_images(node, state.selected_camera).is_empty(),
        "a whole-node highlight should be suppressed"
    );
    // The unreferenced camera highlights nothing either — and specifically is
    // not caught by the suppression rule, which is about *every* image.
    assert!(crate::scene::camera_sibling_images(node, Some(CameraRef::new(id, 1))).is_empty());
}

#[test]
fn a_camera_selected_in_another_node_highlights_nothing_here() {
    let mut state = AppState::new();
    let first = state.append_node(two_camera_node("/runs/rig_a.sfmr"));
    state.append_node(two_camera_node("/runs/rig_b.sfmr"));

    let other = &state.scene[1];
    assert!(
        crate::scene::camera_sibling_images(other, Some(CameraRef::new(first, 1))).is_empty(),
        "a ref into another node must not index into this one"
    );
}

/// What a double-click frames: that camera's images, where they are *drawn*.
#[test]
fn the_camera_zoom_frames_only_its_own_images_through_the_node_transform() {
    let mut state = AppState::new();
    state.append_node(two_camera_node("/runs/rig.sfmr"));
    let transform = known_similarity();
    *state.scene[0].history.transform_mut() = transform.clone();

    let node = &state.scene[0];
    let centres = crate::scene::camera_world_centres(node, 1);
    assert_eq!(
        centres.len(),
        4,
        "framed the whole node rather than one lens"
    );
    let expected = transform.apply_to_point(&node.recon().image_set.images[4].camera_center());
    assert!((centres[0] - expected).norm() < 1e-9);

    // A camera nothing uses frames nothing, rather than a degenerate point.
    let mut unused = AppState::new();
    unused.append_node(unused_camera_node("/runs/rig.sfmr"));
    assert!(crate::scene::camera_world_centres(&unused.scene[0], 1).is_empty());

    // An image with no pose has no centre, and is left out rather than
    // handed to the fit as NaN.
    let mut unposed = AppState::new();
    unposed.append_node(two_camera_node("/runs/rig.sfmr"));
    unposed.scene[0].recon_mut().image_set.images[4].translation_xyz =
        Vector3::new(f64::NAN, 0.0, 0.0);
    let centres = crate::scene::camera_world_centres(&unposed.scene[0], 1);
    assert_eq!(centres.len(), 3);
    assert!(centres
        .iter()
        .all(|c| c.iter().all(|value| value.is_finite())));
}

// ── The image / camera selection coupling (no frame needed) ────────────
//
// The truth table in `specs/gui/camera-intrinsics.md` § "The selection
// coupling", one test per row. All of it is `AppState`: the invariant is
// enforced in the two setters precisely so that no panel has to remember it.

#[test]
fn selecting_an_image_selects_the_camera_it_was_taken_through() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));

    state.select_image(Some(ImageRef::new(id, 5)));
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 5)));
    assert_eq!(state.selected_camera, Some(CameraRef::new(id, 1)));

    state.select_image(Some(ImageRef::new(id, 2)));
    assert_eq!(state.selected_camera, Some(CameraRef::new(id, 0)));
}

#[test]
fn reselecting_the_image_already_selected_changes_nothing() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));

    state.select_image(Some(ImageRef::new(id, 5)));
    state.select_image(Some(ImageRef::new(id, 5)));
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 5)));
    assert_eq!(state.selected_camera, Some(CameraRef::new(id, 1)));
}

#[test]
fn a_camera_can_be_selected_with_no_image_selected() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));

    state.select_camera(Some(CameraRef::new(id, 1)));
    assert_eq!(state.selected_camera, Some(CameraRef::new(id, 1)));
    assert_eq!(state.selected_image, None);
}

#[test]
fn selecting_the_camera_the_selected_image_uses_keeps_the_image() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));

    state.select_image(Some(ImageRef::new(id, 5)));
    state.select_camera(Some(CameraRef::new(id, 1)));
    assert_eq!(
        state.selected_image,
        Some(ImageRef::new(id, 5)),
        "clicking the intrinsics of the image on screen threw the image away"
    );
    assert_eq!(state.selected_camera, Some(CameraRef::new(id, 1)));
}

#[test]
fn selecting_a_different_camera_clears_the_image() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));

    state.select_image(Some(ImageRef::new(id, 5)));
    state.select_camera(Some(CameraRef::new(id, 0)));
    assert_eq!(state.selected_image, None);
    assert_eq!(state.selected_camera, Some(CameraRef::new(id, 0)));
}

#[test]
fn clearing_the_image_keeps_the_camera_and_a_second_clear_takes_it() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));

    state.select_image(Some(ImageRef::new(id, 5)));
    state.select_image(None);
    assert_eq!(state.selected_image, None);
    assert_eq!(
        state.selected_camera,
        Some(CameraRef::new(id, 1)),
        "dismissing the photograph also dismissed the lens"
    );

    // Esc a second time, finding no image, clears the camera.
    state.select_camera(None);
    assert_eq!(state.selected_camera, None);
}

#[test]
fn clearing_the_camera_out_from_under_a_selected_image_clears_the_image_too() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));

    state.select_image(Some(ImageRef::new(id, 5)));
    state.select_camera(None);

    // Not a path any UI takes today — the Esc sequence clears the image first.
    // The invariant is that no caller *can* reach the forbidden state, though,
    // not that none currently tries, so the setter has to close it here rather
    // than trust the order it is called in.
    assert_eq!(state.selected_camera, None);
    assert_eq!(
        state.selected_image, None,
        "an image outlived the camera it was taken through"
    );
}

#[test]
fn selecting_another_reconstruction_filters_both_selections() {
    let mut state = AppState::new();
    let first = state.append_node(two_camera_node("/runs/rig_a.sfmr"));
    let second = state.append_node(two_camera_node("/runs/rig_b.sfmr"));

    state.select_image(Some(ImageRef::new(first, 5)));
    state.select_recon(second);
    assert_eq!(state.selected_image, None);
    assert_eq!(state.selected_camera, None);

    // A selection inside the node being selected survives it.
    state.select_image(Some(ImageRef::new(second, 5)));
    state.select_recon(second);
    assert_eq!(state.selected_image, Some(ImageRef::new(second, 5)));
    assert_eq!(state.selected_camera, Some(CameraRef::new(second, 1)));
}

/// Closing a node and replacing one unwind its selections through the same
/// `forget_recon`, so the camera goes the way the image already did.
#[test]
fn closing_the_owning_node_clears_both_selections() {
    let mut state = AppState::new();
    let first = state.append_node(two_camera_node("/runs/rig_a.sfmr"));
    state.append_node(two_camera_node("/runs/rig_b.sfmr"));

    state.select_image(Some(ImageRef::new(first, 5)));
    state.close_node(first).expect("nothing is running");
    assert_eq!(state.selected_image, None);
    assert_eq!(state.selected_camera, None);

    // And the whole-scene path.
    let second = state.scene[0].id;
    state.select_camera(Some(CameraRef::new(second, 1)));
    state.close_all().expect("nothing is running");
    assert_eq!(state.selected_camera, None);
}

// ── Resect Image ────────────────────────────────────────────────────────

/// A node a resection can actually run on: the demo camera ring, with every
/// observation recomputed as an inline keypoint from the node's own geometry.
///
/// [`recon_named`] clones one pose for every image and `demo` keeps its
/// observations in `.sift` companions that no test has on disk — neither of
/// which a resection can work from. Here every point is observed by every
/// camera that can see it, at the pixel that camera actually projects it to.
pub(crate) fn resectable_node(path: &str) -> SceneNode {
    use sfmtool_core::reconstruction::{ObservationSource, TrackObservation};

    let mut recon = SfmrReconstruction::demo(120);
    let camera = recon.image_set.cameras[0].clone();
    let mut tracks = Vec::new();
    let mut counts = Vec::new();
    let mut keypoints: Vec<[f32; 2]> = Vec::new();
    for (p, point) in recon.point_set.points.iter().enumerate() {
        let mut count = 0u32;
        for (i, image) in recon.image_set.images.iter().enumerate() {
            let local = image.quaternion_wxyz * point.position.coords + image.translation_xyz;
            let Some((u, v)) = camera.ray_to_pixel([local.x, local.y, local.z]) else {
                continue;
            };
            if u < 0.0 || v < 0.0 || u >= camera.width as f64 || v >= camera.height as f64 {
                continue;
            }
            tracks.push(TrackObservation {
                image_index: i as u32,
                point_index: p as u32,
            });
            keypoints.push([u as f32, v as f32]);
            count += 1;
        }
        counts.push(count);
    }
    let images = recon.image_set.images.len();
    let mut keypoints_xy = ndarray::Array2::<f32>::zeros((keypoints.len(), 2));
    for (row, uv) in keypoints.iter().enumerate() {
        keypoints_xy[[row, 0]] = uv[0];
        keypoints_xy[[row, 1]] = uv[1];
    }
    recon.point_set.keypoints_xy = Some(keypoints_xy);
    recon.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; images],
    };
    recon.metadata.feature_source = "embedded_patches".to_string();
    recon.point_set.tracks = tracks;
    recon.point_set.observation_counts = counts;
    recon.rebuild_derived_fields();
    SceneNode::from_path(std::path::Path::new(path), recon)
}

/// [`resectable_node`] with a square patch frame per point, which is what an
/// observation's footprint is read off.
///
/// The extent is a twentieth of a scene unit against a demo scene a few units
/// across, so a point's frame projects to a handful of pixels: small enough
/// that the rule has something to compare and large enough that it is not a
/// collapsed measurement.
pub(crate) fn prunable_node(path: &str) -> SceneNode {
    let mut node = resectable_node(path);
    let recon = node.recon_mut();
    let n = recon.point_set.points.len();
    let mut u = ndarray::Array2::<f32>::zeros((n, 3));
    let mut v = ndarray::Array2::<f32>::zeros((n, 3));
    for p in 0..n {
        // Every other point an octave wider, so half the population has
        // something finer to be covered by.
        let half = if p % 2 == 0 { 0.05 } else { 0.0125 };
        u[[p, 0]] = half;
        v[[p, 1]] = half;
    }
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);
    // A node of its own, whose overlay has the frames' columns too, so that a
    // pending edit of it can be merged.
    let recon = recon.clone();
    SceneNode::from_path(std::path::Path::new(path), recon)
}

/// A state holding one resectable node, with its image list expanded and the
/// panel settled, ready to be right-clicked.
fn resectable_scene() -> AppState {
    let mut state = AppState::new();
    state.append_node(resectable_node("/runs/run_a.sfmr"));
    state
}

/// Expand a node's Camera Images group and settle the panel on it.
pub(crate) fn with_image_list(
    state: &mut AppState,
) -> (SceneGraphPanel, egui::Context, crate::scene::ReconId) {
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(state);
    set_open(&ctx, row_id(id, "camera_images"), true);
    run_frame(&mut panel, &ctx, state, Vec::new());
    run_frame(&mut panel, &ctx, state, Vec::new());
    (panel, ctx, id)
}

#[test]
fn the_resect_entry_is_on_image_rows_and_not_on_the_reconstruction_row() {
    let mut state = shared_shoot(1);
    let (mut panel, ctx, id) = with_image_list(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "image_0"));
    assert!(
        panel.hit_rect(row_id(id, "resect_0")).is_some(),
        "the image row's menu offered no Resect Image"
    );

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    assert!(
        context_menu_open(&panel, id),
        "the reconstruction row's menu did not open"
    );
    assert!(
        panel.hit_rect(row_id(id, "resect_0")).is_none(),
        "Resect Image leaked onto the reconstruction row's menu"
    );
}

#[test]
fn choosing_resect_image_reports_the_image() {
    let mut state = shared_shoot(1);
    let (mut panel, ctx, id) = with_image_list(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "image_2"));
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "resect_2"));
    assert_eq!(
        response.image_menu,
        Some((ImageRef::new(id, 2), ImageMenuAction::Resect))
    );
}

/// The entry runs without cluster patches, since the run builds them, and is
/// greyed with the reason while an operation holds the node.
#[test]
fn resect_is_live_without_cluster_patches_and_greyed_on_a_busy_node() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    assert_eq!(state.cluster_patches(id), None);
    let (mut panel, ctx, _) = with_image_list(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "image_0"));
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "resect_0"));
    assert_eq!(
        response.image_menu,
        Some((ImageRef::new(id, 0), ImageMenuAction::Resect))
    );

    let (open, held) = std::sync::mpsc::channel::<()>();
    let job = move |_: &sfmtool_core::progress::Progress<'_>| {
        let _ = held.recv();
        crate::background::Finished::Cancelled
    };
    state
        .start_background_task(
            crate::background::Operation::BUNDLE_ADJUST,
            id,
            Box::new(job),
        )
        .expect("nothing else is running");
    let busy = state.busy_refusal(id).expect("it runs");
    assert_greyed_with(&mut panel, &ctx, &mut state, &busy);
    drop(open);
    state.finish_background_tasks();
}

/// [`hover_texts_at`] shortly after a click, such as the right click that
/// opened a menu.
///
/// A headless frame advances egui's clock by 1/60 s, and egui shows a tooltip
/// only when the last click is at least 0.1 s older than the last pointer move
/// and the pointer's smoothed velocity has fallen to zero. So the pointer rests
/// before it moves onto `pos` and again after, and the texts are those of the
/// frame after that, with no event in it.
pub(crate) fn hover_texts_after_a_click(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    pos: egui::Pos2,
) -> Vec<String> {
    ctx.all_styles_mut(|style| {
        style.interaction.tooltip_delay = 0.0;
        style.interaction.tooltip_grace_time = 0.0;
    });
    for _ in 0..8 {
        run_frame(panel, ctx, state, Vec::new());
    }
    run_frame(panel, ctx, state, vec![egui::Event::PointerMoved(pos)]);
    for _ in 0..12 {
        run_frame(panel, ctx, state, Vec::new());
    }
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), VIEWPORT)),
        ..Default::default()
    };
    crate::test_support::painted_texts(ctx, input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            panel.show(ui, state);
        });
    })
}

/// Open image 0's menu, and check its `Resect Image` entry hovers `refusal` and
/// does nothing when clicked.
fn assert_greyed_with(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    refusal: &str,
) {
    let id = state.scene[0].id;
    open_context_menu(panel, ctx, state, row_id(id, "image_0"));
    let pos = panel
        .hit_rect(row_id(id, "resect_0"))
        .expect("the menu is up")
        .center();
    let texts = hover_texts_after_a_click(panel, ctx, state, pos);
    assert!(texts.iter().any(|t| t == refusal), "{texts:?}");
    let response = click(panel, ctx, state, row_id(id, "resect_0"));
    assert_eq!(response.image_menu, None, "the greyed Resect Image ran");
}

#[test]
fn resect_is_greyed_on_a_reconstruction_with_too_few_posed_images() {
    let mut state = AppState::new();
    // Three images: the target plus two others, one short of the floor.
    state.append_node(file_node("/runs/thin.sfmr", 3, "IMG"));
    let (mut panel, ctx, id) = with_image_list(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "image_0"));
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "resect_0"));
    assert_eq!(
        response.image_menu, None,
        "the greyed Resect Image still emitted the action"
    );
}

#[test]
fn resect_is_live_on_an_image_that_is_not_posed() {
    // Resect Image is how an unposed image is given a pose, so it needs only
    // what any target needs: three other posed images.
    let mut state = shared_shoot(1);
    state.scene[0].recon_mut().image_set.images[1].translation_xyz =
        Vector3::new(f64::NAN, 0.0, 0.0);
    let (mut panel, ctx, id) = with_image_list(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "image_1"));
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "resect_1"));
    assert_eq!(
        response.image_menu,
        Some((ImageRef::new(id, 1), ImageMenuAction::Resect))
    );
}

#[test]
fn resect_is_live_on_an_embedded_patches_node() {
    // A resectable node carries embedded patches: clusters are used as tracks
    // of their own and need no feature index, so nothing greys it.
    let mut state = resectable_scene();
    let (mut panel, ctx, id) = with_image_list(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "image_0"));
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "resect_0"));
    assert_eq!(
        response.image_menu,
        Some((ImageRef::new(id, 0), ImageMenuAction::Resect))
    );
}

// ── Move Camera ─────────────────────────────────────────────────────────

#[test]
fn the_image_row_offers_move_camera_and_reports_the_image_it_was_chosen_on() {
    let mut state = shared_shoot(1);
    let (mut panel, ctx, id) = with_image_list(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "image_2"));
    assert!(
        panel.hit_rect(row_id(id, "move_camera_2")).is_some(),
        "the image row's menu offered no Move Camera"
    );
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "move_camera_2"));
    assert_eq!(
        response.image_menu,
        Some((ImageRef::new(id, 2), ImageMenuAction::MoveCamera))
    );

    // It is an image's action, not a reconstruction's: the row above offers
    // alignment and closing, not a camera to take in hand.
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    assert!(
        panel.hit_rect(row_id(id, "move_camera_2")).is_none(),
        "Move Camera leaked onto the reconstruction row's menu"
    );
}

/// An image with no pose has no camera to look through, so its menu greys
/// *Move Camera* with the reason as hover text, as it greys *Resect Image*,
/// and a click on it asks for nothing.
#[test]
fn move_camera_is_greyed_on_an_image_that_is_not_posed() {
    let mut state = shared_shoot(1);
    state.scene[0].recon_mut().image_set.images[2].translation_xyz =
        Vector3::new(f64::NAN, 0.0, 0.0);
    let (mut panel, ctx, id) = with_image_list(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "image_2"));
    let pos = panel
        .hit_rect(row_id(id, "move_camera_2"))
        .expect("the menu is up")
        .center();
    let texts = hover_texts_after_a_click(&mut panel, &ctx, &mut state, pos);
    assert!(
        texts
            .iter()
            .any(|t| t == crate::image_menu::MOVE_CAMERA_NOT_POSED_HINT),
        "{texts:?}"
    );
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "move_camera_2"));
    assert_eq!(response.image_menu, None, "the greyed Move Camera ran");
}

// -- Convert to Embedded Patches ------------------------------------------

/// The entry is live on a `sift_files` node and reports the node it was opened
/// on.
#[test]
fn the_convert_entry_is_live_on_a_sift_files_node() {
    let mut state = shared_shoot(1);
    let (mut panel, ctx) = settled(&mut state);
    let id = state.scene[0].id;

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    assert!(
        panel.hit_rect(row_id(id, "to_embedded_patches")).is_some(),
        "the reconstruction row's menu offered no {}",
        super::menus::CONVERT_TO_EMBEDDED_PATCHES
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "to_embedded_patches"),
    );
    assert_eq!(response.convert_to_embedded_patches, Some(id));
}

/// On a node that already carries embedded patches it is drawn and dead: there
/// is no `.sift` left to copy a keypoint from.
#[test]
fn the_convert_entry_is_greyed_on_an_embedded_patches_node() {
    let mut state = resectable_scene();
    let (mut panel, ctx) = settled(&mut state);
    let id = state.scene[0].id;

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    assert!(
        panel.hit_rect(row_id(id, "to_embedded_patches")).is_some(),
        "the entry was hidden rather than greyed"
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "to_embedded_patches"),
    );
    assert_eq!(
        response.convert_to_embedded_patches, None,
        "an embedded_patches node offered to be converted again"
    );
}

/// And dead while an operation is running on that node, which is the state's
/// own refusal rather than a second rule.
#[test]
fn the_convert_entry_is_greyed_while_the_node_is_busy() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    // A worker held open, so the node is still busy when the menu is drawn.
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::background::Operation::TO_EMBEDDED_PATCHES,
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "to_embedded_patches"),
    );
    assert_eq!(
        response.convert_to_embedded_patches, None,
        "the entry was live on a busy node"
    );

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

// -- Convert to Patch Surfaces and Drop Patch Surfaces ---------------------

/// The node and the id of the op that `response` runs with no dialog.
fn runs(
    response: &crate::scene_graph::SceneGraphResponse,
) -> Option<(crate::scene::ReconId, &'static str)> {
    (response.run_op.as_ref()).map(|(id, op)| (*id, op.id()))
}

/// The node and the id of the op whose settings dialog `response` opens.
fn opens(
    response: &crate::scene_graph::SceneGraphResponse,
) -> Option<(crate::scene::ReconId, &'static str)> {
    (response.open_op_settings.as_ref()).map(|(id, op)| (*id, op.id()))
}

/// Whether a click on each of the two entries of `id`'s menu reports the node,
/// as `(convert, drop)`; each entry is asserted drawn, live or greyed.
fn patch_surface_clicks(state: &mut AppState, id: crate::scene::ReconId) -> (bool, bool) {
    let mut reported = [false; 2];
    for (k, name) in ["convert_to_patch_surfaces", "drop_patch_surfaces"]
        .into_iter()
        .enumerate()
    {
        let (mut panel, ctx) = settled(state);
        open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
        assert!(
            panel.hit_rect(row_id(id, name)).is_some(),
            "the menu drew no {name} entry"
        );
        let response = click(&mut panel, &ctx, state, row_id(id, name));
        reported[k] = runs(&response) == Some((id, name));
    }
    (reported[0], reported[1])
}

/// The two entries sit directly under `Convert to Embedded Patches`, in that
/// order. On a node with patch frames and no patch surface the conversion is
/// live and the drop dead; once converted, the reverse; and on a node with no
/// patch frames both are dead.
#[test]
fn the_patch_surface_entries_sit_under_the_conversion_and_follow_the_mode() {
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let rect = |name: &str| {
        panel
            .hit_rect(row_id(id, name))
            .unwrap_or_else(|| panic!("no {name} entry"))
    };
    let (embedded, convert, drop) = (
        rect("to_embedded_patches"),
        rect("convert_to_patch_surfaces"),
        rect("drop_patch_surfaces"),
    );
    assert!(
        embedded.bottom() <= convert.top() && convert.bottom() <= drop.top(),
        "{embedded:?} {convert:?} {drop:?}"
    );
    assert!(drop.top() - embedded.bottom() < 2.0 * convert.height() + 1.0);

    assert_eq!(patch_surface_clicks(&mut state, id), (true, false));
    state
        .start_op(
            id,
            &ConfiguredOp::at_defaults(&sfmtool_ops::ConvertToPatchSurfaces),
        )
        .expect("a framed node");
    state.finish_background_tasks();
    assert_eq!(patch_surface_clicks(&mut state, id), (false, true));

    let mut state = resectable_scene();
    let id = state.scene[0].id;
    assert_eq!(patch_surface_clicks(&mut state, id), (false, false));
}

// -- The colour model's entries ---------------------------------------------

/// Whether a click on each of the colour model's three entries of `id`'s
/// menu, in order, reports the node; each entry is asserted drawn.
fn colour_model_clicks(state: &mut AppState, id: crate::scene::ReconId) -> [bool; 3] {
    let names = [
        "calibrate_colour_model",
        "calibrate_uncalibrated_images",
        "drop_colour_model",
    ];
    names.map(|name| {
        let (mut panel, ctx) = settled(state);
        open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
        assert!(
            panel.hit_rect(row_id(id, name)).is_some(),
            "the menu drew no {name} entry"
        );
        let response = click(&mut panel, &ctx, state, row_id(id, name));
        match name {
            "drop_colour_model" => runs(&response) == Some((id, name)),
            _ => opens(&response) == Some((id, name)),
        }
    })
}

/// The three entries sit directly under `Drop Patch Surfaces`, in order. On
/// the demo scene's identity model only Calibrate Colour Model is live, which opens its
/// settings dialog; on a
/// calibrated one the calibration of the images not calibrated is dead with
/// every image calibrated, and the drop is live, its hover text saying how
/// many images are calibrated and how many cameras have a calibrated
/// response; on one with an image not calibrated that calibration is live and opens
/// its settings dialog; and on a node with no patch frames, which
/// holds the identity model, all three are dead.
#[test]
fn the_colour_model_entries_sit_under_the_patch_surface_pair_and_follow_the_model() {
    use crate::state::edits::colour_model_tests::{
        calibrated_demo, colour_state, colour_state_of, with_images_not_calibrated,
    };
    let (mut state, id) = colour_state();
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let rect = |name: &str| {
        panel
            .hit_rect(row_id(id, name))
            .unwrap_or_else(|| panic!("no {name} entry"))
    };
    let rects = [
        rect("drop_patch_surfaces"),
        rect("calibrate_colour_model"),
        rect("calibrate_uncalibrated_images"),
        rect("drop_colour_model"),
    ];
    for pair in rects.windows(2) {
        assert!(pair[0].bottom() <= pair[1].top(), "{rects:?}");
        assert!(
            pair[1].top() - pair[0].bottom() < pair[1].height(),
            "{rects:?}"
        );
    }
    assert_eq!(colour_model_clicks(&mut state, id), [true, false, false]);

    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    assert_eq!(colour_model_clicks(&mut state, id), [true, false, true]);
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let pos = panel
        .hit_rect(row_id(id, "drop_colour_model"))
        .expect("the menu is up")
        .center();
    let texts = hover_texts_after_a_click(&mut panel, &ctx, &mut state, pos);
    assert!(
        texts.iter().any(|t| t.contains(
            "Undo (Ctrl+Z) puts the colour model back. 5 of 5 images are calibrated; the last \
             joint calibration's held-out leftover is R 0."
        ) && t.contains(" stops; cameras with a calibrated response: ")),
        "{texts:?}"
    );

    let one_left = with_images_not_calibrated(calibrated_demo(), &[2]);
    let (mut state, id) = colour_state_of(one_left);
    assert_eq!(colour_model_clicks(&mut state, id), [true, true, true]);

    let mut state = resectable_scene();
    let id = state.scene[0].id;
    assert_eq!(colour_model_clicks(&mut state, id), [false, false, false]);
}

/// The texts drawn on the Colour Model row of `state`'s first node, in a panel
/// `width` wide.
fn colour_model_row_texts(state: &mut AppState, width: f32) -> Vec<String> {
    let mut panel = SceneGraphPanel::new();
    let ctx = egui::Context::default();
    painted_at_width(&mut panel, &ctx, state, width);
    let mut texts = painted_at_width(&mut panel, &ctx, state, width);
    let row = texts
        .iter()
        .position(|text| text == "Colour Model")
        .expect("the row is drawn");
    texts.drain(row..row + 2).collect()
}

/// The row says how many images are calibrated and the largest channel's
/// leftover, leaves the leftover out where it does not fit, and says `not
/// calibrated` on the identity model.
#[test]
fn the_colour_model_row_says_how_much_is_calibrated() {
    use crate::state::edits::colour_model_tests::{
        calibrated_demo, colour_state, colour_state_of, with_images_not_calibrated,
    };
    let (mut state, _) = colour_state();
    assert_eq!(
        colour_model_row_texts(&mut state, 400.0),
        ["Colour Model", "not calibrated"]
    );

    let recon = with_images_not_calibrated(calibrated_demo(), &[2]);
    let leftover = recon
        .colour_model()
        .calibration()
        .expect("calibrated")
        .held_out_leftover_stops_rgb;
    let largest = leftover[0].max(leftover[1]).max(leftover[2]);
    let (mut state, _) = colour_state_of(recon);
    assert_eq!(
        colour_model_row_texts(&mut state, 400.0),
        [
            "Colour Model".to_string(),
            format!("4 of 5 images \u{b7} leftover {largest:.2} stops")
        ]
    );
    assert_eq!(
        colour_model_row_texts(&mut state, 250.0),
        ["Colour Model", "4 of 5 images"]
    );
    // A row above that runs past the panel's edge does not make room.
    state.scene[0].label = "a_reconstruction_with_a_long_name".repeat(3);
    assert_eq!(
        colour_model_row_texts(&mut state, 250.0),
        ["Colour Model", "4 of 5 images"]
    );
}

/// What the Colour Model row of `state`'s first node reports in a panel `width`
/// wide: its button's name, its status label's name, and whether that label
/// ends inside the panel.
fn colour_model_row_report(state: &mut AppState, width: f32) -> (String, String, bool) {
    use egui::accesskit::Role;
    let mut panel = SceneGraphPanel::new();
    let mut driver = crate::test_support::FormDriver::new(egui::vec2(width, VIEWPORT.y));
    for _ in 0..2 {
        driver.frame(Vec::new(), &mut |ui| {
            panel.show(ui, state);
        });
    }
    let name = driver.the(Role::Label, "Colour Model").rect;
    let on_the_row = |role: Role| {
        let mut found = driver.widgets.iter().filter(|widget| {
            widget.role == role
                && widget.rect.y_range().contains(name.center().y)
                && widget.rect.right() > name.right()
        });
        let widget = found.next().expect("the row has one");
        assert!(found.next().is_none(), "{role:?} in {:#?}", driver.widgets);
        widget
    };
    let status = on_the_row(Role::Label);
    (
        on_the_row(Role::Button).name.clone(),
        status.name.clone(),
        status.rect.right() <= width,
    )
}

/// The row's button has one name at every panel width, its name and its
/// fullest status. Its status label is what is drawn: the shortest status is
/// drawn even where it runs past the panel's edge, as at 181 points, the
/// Scene panel of a window 1000 points wide, and 227 is the panel's width in a
/// window of the default size.
#[test]
fn the_colour_model_rows_name_does_not_follow_the_panels_width() {
    use crate::state::edits::colour_model_tests::{calibrated_demo, colour_state, colour_state_of};
    let (mut state, _) = colour_state();
    for (width, whole) in [(181.0, false), (227.0, true), (400.0, true)] {
        assert_eq!(
            colour_model_row_report(&mut state, width),
            (
                "Colour Model not calibrated".to_string(),
                "not calibrated".to_string(),
                whole
            ),
            "{width}"
        );
    }

    let (mut state, _) = colour_state_of(calibrated_demo().clone());
    let (full_name, full_status, _) = colour_model_row_report(&mut state, 400.0);
    assert!(
        full_status.starts_with("5 of 5 images \u{b7} leftover "),
        "{full_status}"
    );
    assert_eq!(full_name, format!("Colour Model {full_status}"));
    for (width, whole) in [(181.0, false), (227.0, true)] {
        assert_eq!(
            colour_model_row_report(&mut state, width),
            (full_name.clone(), "5 of 5 images".to_string(), whole),
            "{width}"
        );
    }
}

/// The row is directly under the Camera Intrinsics group, with its name on
/// the same x as the group's, and above Camera Images.
#[test]
fn the_colour_model_row_lines_up_with_the_groups() {
    let (mut state, _) = crate::state::edits::colour_model_tests::colour_state();
    let (mut panel, ctx) = settled(&mut state);
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, VIEWPORT)),
        ..Default::default()
    };
    let painted = crate::test_support::painted_text_rects(&ctx, input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            panel.show(ui, &mut state);
        });
    });
    let rect = |prefix: &str| {
        painted
            .iter()
            .find(|p| p.text.starts_with(prefix))
            .unwrap_or_else(|| panic!("no {prefix}"))
            .rect
    };
    let [above, row, below] = ["Camera Intrinsics (", "Colour Model", "Camera Images ("].map(rect);
    assert!((row.left() - above.left()).abs() < 1.0, "{row:?} {above:?}");
    assert!((row.left() - below.left()).abs() < 1.0, "{row:?} {below:?}");
    assert!(above.bottom() <= row.top() && row.bottom() <= below.top());
}

/// A click on the row selects its reconstruction, a double-click also asks
/// for the Colour Model panel, which the scene panel keeps for `app.rs`, a
/// Ctrl double-click asks for nothing (G1, G2), and the row's menu is the
/// colour model's three entries (G3, G8), which a click on a greyed entry
/// leaves up and a click on a live one closes.
#[test]
fn the_colour_model_row_selects_opens_and_has_the_colour_models_menu() {
    let (mut state, id) = crate::state::edits::colour_model_tests::colour_state();
    let (mut panel, ctx) = settled(&mut state);
    let row = row_id(id, super::colour_model::ROW);
    let pos = panel.hit_rect(row).expect("the row was drawn").center();
    let one = click_at(&mut panel, &ctx, &mut state, pos);
    assert_eq!(one.select_recon, Some(id));
    assert_eq!(one.open_colour_model, None);
    let two = click_at(&mut panel, &ctx, &mut state, pos);
    assert_eq!(two.open_colour_model, Some(id));
    assert_eq!(panel.take_colour_model_open(), Some(id));
    assert_eq!(panel.take_colour_model_open(), None, "taken twice");

    let (mut panel, ctx) = settled(&mut state);
    let ctrl = ctrl_click_at(&mut panel, &ctx, &mut state, pos, 2);
    assert_eq!(ctrl.open_colour_model, None);
    assert_eq!(panel.take_colour_model_open(), None);

    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row);
    for (name, drawn) in [
        ("calibrate_colour_model", true),
        ("calibrate_uncalibrated_images", true),
        ("drop_colour_model", true),
        ("clear_inconsistent_colour", false),
        ("close_node", false),
    ] {
        assert_eq!(panel.hit_rect(row_id(id, name)).is_some(), drawn, "{name}");
    }
    // Greyed on the identity model.
    let greyed = row_id(id, "drop_colour_model");
    let refused = click(&mut panel, &ctx, &mut state, greyed);
    assert_eq!(runs(&refused), None);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    let entry = row_id(id, "calibrate_colour_model");
    assert!(panel.hit_rect(entry).is_some(), "the menu closed");
    let chosen = click(&mut panel, &ctx, &mut state, entry);
    assert_eq!(opens(&chosen), Some((id, "calibrate_colour_model")));
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert!(panel.hit_rect(entry).is_none(), "the menu stayed open");
}

/// Whether a click on `Clear Inconsistent Colour` in `id`'s menu reports the
/// node; the entry is asserted drawn.
fn clear_inconsistent_colour_clicked(state: &mut AppState, id: crate::scene::ReconId) -> bool {
    let (mut panel, ctx) = settled(state);
    open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
    assert!(
        panel
            .hit_rect(row_id(id, "clear_inconsistent_colour"))
            .is_some(),
        "the menu drew no clear_inconsistent_colour entry"
    );
    click(
        &mut panel,
        &ctx,
        state,
        row_id(id, "clear_inconsistent_colour"),
    )
    .clear_inconsistent_colour
        == Some(id)
}

/// `Clear Inconsistent Colour` sits directly under `Drop Colour Model`. On
/// the demo scene's identity model it is dead, its hover text the gate's
/// sentence naming `Calibrate Colour Model`; on a calibrated model it is live
/// and reports the node it was opened on.
#[test]
fn the_clear_inconsistent_colour_entry_sits_under_the_colour_model_and_needs_a_calibration() {
    use crate::state::edits::colour_model_tests::{calibrated_demo, colour_state, colour_state_of};
    let (mut state, id) = colour_state();
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let rect = |name: &str| {
        panel
            .hit_rect(row_id(id, name))
            .unwrap_or_else(|| panic!("no {name} entry"))
    };
    let (above, entry) = (rect("drop_colour_model"), rect("clear_inconsistent_colour"));
    assert!(above.bottom() <= entry.top(), "{above:?} {entry:?}");
    assert!(
        entry.top() - above.bottom() < entry.height(),
        "{above:?} {entry:?}"
    );
    let texts = hover_texts_after_a_click(&mut panel, &ctx, &mut state, entry.center());
    assert!(
        texts.iter().any(|t| t
            == "The colour model of demo calibrates no image, and clearing inconsistent colour \
                compares the views of a point through it. Calibrate Colour Model first."),
        "{texts:?}"
    );
    assert!(!clear_inconsistent_colour_clicked(&mut state, id));

    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    assert!(clear_inconsistent_colour_clicked(&mut state, id));
}

/// `Bundle Adjust...` is live on a node with a pixel per observation and a
/// posed image, sits directly above `Retriangulate All Points`, and reports the
/// node it was opened on rather than the selection.
#[test]
fn the_bundle_adjust_entry_is_live_on_an_adjustable_node() {
    let mut state = resectable_scene();
    state.append_node(resectable_node("/runs/run_b.sfmr"));
    let selected = state.scene[0].id;
    let id = state.scene[1].id;
    state.selected_recon = Some(selected);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let entry = panel
        .hit_rect(row_id(id, "bundle_adjust"))
        .unwrap_or_else(|| {
            panic!(
                "the reconstruction row's menu offered no {}",
                super::menus::BUNDLE_ADJUST
            )
        });
    let below = panel
        .hit_rect(row_id(id, "retriangulate_all_points"))
        .expect("the retriangulation entry");
    assert!(
        below.top() >= entry.bottom() - 1.0,
        "the bundle adjust entry is not directly above the retriangulation"
    );
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "bundle_adjust"));
    assert_eq!(
        response.bundle_adjust,
        Some(id),
        "the entry reported the selection rather than the row it was opened on"
    );
}

/// On a node whose observations are `.sift` feature indexes it is drawn and
/// dead, on the edit's own gate: there is no pixel to reproject against.
#[test]
fn the_bundle_adjust_entry_is_greyed_without_inline_keypoints() {
    let mut state = keypointless_shoot();
    let (mut panel, ctx) = settled(&mut state);
    let id = state.scene[0].id;
    assert!(crate::bundle_adjust_prompt::refusal(state.scene[0].edited()).is_some());

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    assert!(
        panel.hit_rect(row_id(id, "bundle_adjust")).is_some(),
        "the entry was hidden rather than greyed"
    );
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "bundle_adjust"));
    assert_eq!(
        response.bundle_adjust, None,
        "a node with no pixel per observation offered to be adjusted"
    );
}

/// And dead while an operation is running on that node.
#[test]
fn the_bundle_adjust_entry_is_greyed_while_the_node_is_busy() {
    let mut state = resectable_scene();
    let id = state.scene[0].id;
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::background::Operation::BUNDLE_ADJUST,
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "bundle_adjust"));
    assert_eq!(
        response.bundle_adjust, None,
        "the entry was live on a busy node"
    );

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// `Retriangulate All Points ▸` is live on a node whose observations carry a
/// pixel, opens on `All Observations` then `Consensus`, and each entry
/// reports the node it was opened on with its own fit.
#[test]
fn the_retriangulate_entry_is_live_on_a_node_with_keypoints() {
    use crate::state::edits::RetriangulateFit;
    let mut state = resectable_scene();
    let (mut panel, ctx) = settled(&mut state);
    let id = state.scene[0].id;

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    assert!(
        panel
            .hit_rect(row_id(id, "retriangulate_all_points"))
            .is_some(),
        "the reconstruction row's menu offered no {}",
        super::menus::RETRIANGULATE_ALL_POINTS
    );
    // Opening the submenu runs nothing.
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "retriangulate_all_points"),
    );
    assert_eq!(
        response.retriangulate_all_points, None,
        "the submenu ran a fit"
    );
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    let all = panel
        .hit_rect(row_id(id, "retriangulate_all_points_all_observations"))
        .expect("the submenu offered All Observations");
    let consensus = panel
        .hit_rect(row_id(id, "retriangulate_all_points_consensus"))
        .expect("the submenu offered Consensus");
    assert!(
        consensus.top() >= all.bottom() - 1.0,
        "Consensus is not under All Observations"
    );

    for (name, fit) in [
        (
            "retriangulate_all_points_all_observations",
            RetriangulateFit::AllObservations,
        ),
        (
            "retriangulate_all_points_consensus",
            RetriangulateFit::CONSENSUS,
        ),
    ] {
        let (mut panel, ctx) = settled(&mut state);
        open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
        click(
            &mut panel,
            &ctx,
            &mut state,
            row_id(id, "retriangulate_all_points"),
        );
        run_frame(&mut panel, &ctx, &mut state, Vec::new());
        let response = click(&mut panel, &ctx, &mut state, row_id(id, name));
        assert_eq!(
            response.retriangulate_all_points,
            Some((id, fit)),
            "{name} reported another node or another fit"
        );
    }
}

/// On a node whose observations are `.sift` feature indexes it is drawn and
/// dead: there is no pixel to cast a ray through.
#[test]
fn the_retriangulate_entry_is_greyed_without_inline_keypoints() {
    let mut state = keypointless_shoot();
    let (mut panel, ctx) = settled(&mut state);
    let id = state.scene[0].id;

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    assert!(
        panel
            .hit_rect(row_id(id, "retriangulate_all_points"))
            .is_some(),
        "the entry was hidden rather than greyed"
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "retriangulate_all_points"),
    );
    assert_eq!(
        response.retriangulate_all_points, None,
        "a node with no pixel per observation offered to be retriangulated"
    );
}

/// And dead while an operation is running on that node, which is the state's
/// own refusal rather than a second rule.
#[test]
fn the_retriangulate_entry_is_greyed_while_the_node_is_busy() {
    let mut state = resectable_scene();
    let id = state.scene[0].id;
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::background::Operation::RETRIANGULATE_ALL_POINTS,
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "retriangulate_all_points"),
    );
    assert_eq!(
        response.retriangulate_all_points, None,
        "the entry was live on a busy node"
    );

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// `Refit All Points` is live on an embedded_patches node with a patch frame
/// per point, is drawn directly under `Retriangulate All Points` and above
/// `Refine All Normals`, and reports the node it was opened on rather
/// than the selection.
#[test]
fn the_refit_entry_is_live_on_an_embedded_patches_node() {
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    state.append_node(prunable_node("/runs/run_b.sfmr"));
    let selected = state.scene[0].id;
    let id = state.scene[1].id;
    state.selected_recon = Some(selected);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let above = panel
        .hit_rect(row_id(id, "retriangulate_all_points"))
        .expect("the retriangulation entry");
    let entry = panel
        .hit_rect(row_id(id, "refit_all_points"))
        .unwrap_or_else(|| {
            panic!(
                "the reconstruction row's menu offered no {}",
                super::menus::REFIT_ALL_POINTS
            )
        });
    let below = panel
        .hit_rect(row_id(id, "refine_all_normals"))
        .expect("the refine entry");
    assert!(
        entry.top() >= above.bottom() - 1.0 && entry.top() - above.bottom() < entry.height(),
        "the refit entry is not directly under the retriangulation"
    );
    assert!(
        below.top() >= entry.bottom() - 1.0 && below.top() - entry.bottom() < entry.height(),
        "the refit entry is not directly above the refinement of the normals"
    );
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "refit_all_points"));
    assert_eq!(
        response.refit_all_points,
        Some(id),
        "the entry reported the selection rather than the row it was opened on"
    );
}

/// The refit entry's dead state and its hover sentence on a node it cannot
/// run on, and that clicking it reports nothing.
fn assert_refit_entry_dead(state: &mut AppState, id: crate::scene::ReconId, why: &str) {
    let node = state.node(id).expect("loaded");
    let refusal = crate::state::edits::refit_refusal(node, state.busy_refusal(id).as_deref())
        .expect("the entry is refused");
    assert!(refusal.contains(why), "{refusal}");
    let (mut panel, ctx) = settled(state);
    open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
    assert!(
        panel.hit_rect(row_id(id, "refit_all_points")).is_some(),
        "the entry was hidden rather than greyed"
    );
    let response = click(&mut panel, &ctx, state, row_id(id, "refit_all_points"));
    assert_eq!(response.refit_all_points, None, "the entry was live");
}

/// On a node whose observations are `.sift` feature indexes it is drawn and
/// dead, and its sentence names the conversion.
#[test]
fn the_refit_entry_is_greyed_without_inline_keypoints() {
    let mut state = keypointless_shoot();
    let id = state.scene[0].id;
    assert_refit_entry_dead(&mut state, id, "Convert to Embedded Patches");
}

/// On a node whose points carry no patch frame it is drawn and dead: a fit
/// registers the frame into every view.
#[test]
fn the_refit_entry_is_greyed_without_patch_frames() {
    let mut state = resectable_scene();
    let id = state.scene[0].id;
    assert_refit_entry_dead(&mut state, id, "no patch frame");
}

/// And dead while an operation is running on that node, in the busy sentence.
#[test]
fn the_refit_entry_is_greyed_while_the_node_is_busy() {
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::background::Operation::REFIT_ALL_POINTS,
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    assert_refit_entry_dead(&mut state, id, "is busy");

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// `Refine All Normals ▸` is live on an embedded_patches node with a patch
/// frame per point, is drawn directly under `Refit All Points` and above
/// `Fill Surface Gaps...`, opens on `Grown Plane` and
/// `Masked Plane` in that order, and each entry reports the node the menu was
/// opened on rather than the selection, with its own step.
#[test]
fn the_refine_submenu_is_live_on_an_embedded_patches_node() {
    use crate::normal_step::NormalStep;
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    state.append_node(prunable_node("/runs/run_b.sfmr"));
    let selected = state.scene[0].id;
    let id = state.scene[1].id;
    state.selected_recon = Some(selected);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let above = panel
        .hit_rect(row_id(id, "refit_all_points"))
        .expect("the refit entry");
    let entry = panel
        .hit_rect(row_id(id, "refine_all_normals"))
        .unwrap_or_else(|| {
            panic!(
                "the reconstruction row's menu offered no {}",
                super::menus::REFINE_ALL_NORMALS
            )
        });
    let below = panel
        .hit_rect(row_id(id, "fill_surface_gaps"))
        .expect("the fill entry");
    assert!(
        entry.top() >= above.bottom() - 1.0 && entry.top() - above.bottom() < entry.height(),
        "the refine entry is not directly under the refit"
    );
    assert!(
        below.top() >= entry.bottom() - 1.0 && below.top() - entry.bottom() < entry.height(),
        "the refine entry is not directly above the fill of the surface gaps"
    );
    // Opening the submenu runs nothing.
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "refine_all_normals"),
    );
    assert_eq!(response.run_op, None, "the submenu ran a step");
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    let grown = panel
        .hit_rect(row_id(id, "refine_all_normals_grown_plane"))
        .unwrap_or_else(|| {
            panic!(
                "the submenu offered no {}",
                super::menus::REFINE_BY_GROWN_PLANE
            )
        });
    let masked = panel
        .hit_rect(row_id(id, "refine_all_normals_masked_plane"))
        .unwrap_or_else(|| {
            panic!(
                "the submenu offered no {}",
                super::menus::REFINE_BY_MASKED_PLANE
            )
        });
    assert!(
        masked.top() >= grown.bottom() - 1.0 && masked.top() - grown.bottom() < grown.height(),
        "Masked Plane is not directly under Grown Plane"
    );

    for (name, step) in [
        ("refine_all_normals_grown_plane", NormalStep::grown_plane()),
        (
            "refine_all_normals_masked_plane",
            NormalStep::masked_plane(),
        ),
    ] {
        let (mut panel, ctx) = settled(&mut state);
        open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
        click(
            &mut panel,
            &ctx,
            &mut state,
            row_id(id, "refine_all_normals"),
        );
        run_frame(&mut panel, &ctx, &mut state, Vec::new());
        let response = click(&mut panel, &ctx, &mut state, row_id(id, name));
        assert_eq!(
            response.run_op,
            Some((id, step.refine_all().expect("the defaults are taken"))),
            "{name} reported the selection or another step"
        );
    }
}

/// `With Settings...` is the submenu's last entry, below the two steps. It
/// opens the dialog on the node the menu was opened on and runs nothing.
#[test]
fn the_refine_submenus_settings_entry_asks_for_the_dialog() {
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    state.append_node(prunable_node("/runs/run_b.sfmr"));
    let id = state.scene[1].id;
    state.selected_recon = Some(state.scene[0].id);
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "refine_all_normals"),
    );
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    let settings = row_id(id, "refine_all_normals_with_settings");
    let above = panel
        .hit_rect(row_id(id, "refine_all_normals_masked_plane"))
        .expect("the masked-plane entry");
    let entry = panel.hit_rect(settings).expect("the settings entry");
    assert!(entry.top() >= above.bottom() - 1.0);
    let response = click(&mut panel, &ctx, &mut state, settings);
    assert_eq!(response.refine_all_normals_with_settings, Some(id));
    assert_eq!(response.run_op, None);

    state.open_refine_all_normals(id);
    assert_eq!(
        state.normal_settings_prompt.target(),
        Some(crate::normal_settings_prompt::NormalTarget::Recon(id))
    );
}

/// The refine entry's dead state and its hover sentence on a node it cannot
/// run on, and that clicking it reports nothing.
fn assert_refine_entry_dead(state: &mut AppState, id: crate::scene::ReconId, why: &str) {
    let node = state.node(id).expect("loaded");
    let op = ConfiguredOp::at_defaults(&sfmtool_ops::RefineAllNormals);
    let refusal =
        op_refusal(node, state.busy_refusal(id).as_deref(), &op).expect("the entry is refused");
    assert!(refusal.contains(why), "{refusal}");
    let (mut panel, ctx) = settled(state);
    open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
    assert!(
        panel.hit_rect(row_id(id, "refine_all_normals")).is_some(),
        "the entry was hidden rather than greyed"
    );
    let response = click(&mut panel, &ctx, state, row_id(id, "refine_all_normals"));
    assert_eq!(response.run_op, None, "the entry was live");
}

/// It is greyed by the refit's reasons in the refit's order: on a node whose
/// observations are `.sift` feature indexes, with a sentence naming the
/// conversion; on a node whose points carry no patch frame; and while an
/// operation is running on the node, in the busy sentence.
#[test]
fn the_refine_entry_is_greyed_for_the_refit_s_reasons() {
    let mut state = keypointless_shoot();
    let id = state.scene[0].id;
    assert_refine_entry_dead(&mut state, id, "convert it to embedded patches");

    let mut state = resectable_scene();
    let id = state.scene[0].id;
    assert_refine_entry_dead(&mut state, id, "no patch frame");

    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::state::edits::operation_of(&sfmtool_ops::RefineAllNormals)
                .expect("it edits one reconstruction"),
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    assert_refine_entry_dead(&mut state, id, "is busy");

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// A state holding two nodes, `run_a` and `run_b`, of [`prunable_node`]'s
/// value converted to patch surfaces: what `Fill Surface Gaps...` can start on.
fn surfaced_scene() -> AppState {
    let mut state = AppState::new();
    for path in ["/runs/run_a.sfmr", "/runs/run_b.sfmr"] {
        let mut node = prunable_node(path);
        let surfaced = node
            .recon()
            .to_patch_surfaces(&sfmtool_core::progress::Progress::none())
            .expect("every point has a frame");
        *node.recon_mut() = surfaced;
        state.append_node(node);
    }
    state
}

/// `Fill Surface Gaps...` is live on a node that holds patch surfaces, is drawn
/// directly under `Refine All Normals` and above `Expand All Track
/// Views...`, and reports the node it was opened on rather than the
/// selection, which opens the dialog of the run's settings on that node and
/// starts nothing.
#[test]
fn the_fill_surface_gaps_entry_is_live_on_a_node_with_patch_surfaces_and_opens_its_dialog() {
    let mut state = surfaced_scene();
    let selected = state.scene[0].id;
    let id = state.scene[1].id;
    state.selected_recon = Some(selected);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let above = panel
        .hit_rect(row_id(id, "refine_all_normals"))
        .expect("the refine entry");
    let entry = panel
        .hit_rect(row_id(id, "fill_surface_gaps"))
        .unwrap_or_else(|| {
            panic!(
                "the reconstruction row's menu offered no {}",
                "Fill Surface Gaps..."
            )
        });
    let below = panel
        .hit_rect(row_id(id, "expand_all_track_views"))
        .expect("the expand entry");
    assert!(
        entry.top() >= above.bottom() - 1.0 && entry.top() - above.bottom() < entry.height(),
        "the fill entry is not directly under the refinement of the normals"
    );
    assert!(
        below.top() >= entry.bottom() - 1.0 && below.top() - entry.bottom() < entry.height(),
        "the fill entry is not directly above the expansion of the track views"
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "fill_surface_gaps"),
    );
    assert_eq!(response.run_op, None, "the entry ran");
    let (chosen, op) = response.open_op_settings.expect("the entry was dead");
    assert_eq!(
        chosen, id,
        "the entry reported the selection rather than the row it was opened on"
    );

    state.open_op_settings(chosen, op);
    let prompt = &state.op_settings_prompts["fill_surface_gaps"];
    assert_eq!(prompt.target(), Some(id));
    assert!(state.running_tasks().next().is_none(), "the entry ran");
}

/// The fill entry's dead state and its hover sentence on a node it cannot
/// run on, and that clicking it reports nothing.
fn assert_fill_entry_dead(state: &mut AppState, id: crate::scene::ReconId, why: &str) {
    let node = state.node(id).expect("loaded");
    let fill = ConfiguredOp::at_defaults(&sfmtool_ops::FillSurfaceGaps);
    let refusal =
        op_refusal(node, state.busy_refusal(id).as_deref(), &fill).expect("the entry is refused");
    assert!(refusal.contains(why), "{refusal}");
    let (mut panel, ctx) = settled(state);
    open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
    assert!(
        panel.hit_rect(row_id(id, "fill_surface_gaps")).is_some(),
        "the entry was hidden rather than greyed"
    );
    let response = click(&mut panel, &ctx, state, row_id(id, "fill_surface_gaps"));
    assert!(response.open_op_settings.is_none(), "the entry was live");
}

/// It is greyed, with the gate's sentence: on a node that holds no patch
/// surfaces, naming the conversion and the step that measures them; for the
/// refit's reasons before that, a node with no inline keypoints and one with
/// no patch frame; and while an operation is running on the node, in the busy
/// sentence.
#[test]
fn the_fill_surface_gaps_entry_is_greyed_without_patch_surfaces_and_while_busy() {
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    assert_fill_entry_dead(&mut state, id, "holds no patch surface;");

    let mut state = keypointless_shoot();
    let id = state.scene[0].id;
    assert_fill_entry_dead(&mut state, id, "convert it to embedded patches");

    let mut state = resectable_scene();
    let id = state.scene[0].id;
    assert_fill_entry_dead(&mut state, id, "no patch frame");

    let mut state = surfaced_scene();
    let id = state.scene[0].id;
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::background::Operation::REFIT_ALL_POINTS,
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    assert_fill_entry_dead(&mut state, id, "is busy");

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// `Expand All Track Views...` is live on a node that carries inline
/// keypoints and a patch frame per point, is drawn directly under `Fill
/// Surface Gaps...` and above `Prune Covered Observations...`, and reports the node
/// it was opened on rather than the selection, which opens the dialog of the
/// run's settings on that node and starts nothing.
#[test]
fn the_expand_entry_is_live_on_a_node_with_patch_frames_and_opens_its_dialog() {
    let mut state = AppState::new();
    for path in ["/runs/run_a.sfmr", "/runs/run_b.sfmr"] {
        state.append_node(prunable_node(path));
    }
    let selected = state.scene[0].id;
    let id = state.scene[1].id;
    state.selected_recon = Some(selected);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let above = panel
        .hit_rect(row_id(id, "fill_surface_gaps"))
        .expect("the fill entry");
    let entry = panel
        .hit_rect(row_id(id, "expand_all_track_views"))
        .unwrap_or_else(|| {
            panic!(
                "the reconstruction row's menu offered no {}",
                "Expand All Track Views..."
            )
        });
    let below = panel
        .hit_rect(row_id(id, "prune_covered_observations"))
        .expect("the prune entry");
    assert!(
        entry.top() >= above.bottom() - 1.0 && entry.top() - above.bottom() < entry.height(),
        "the expand entry is not directly under the fill of the surface gaps"
    );
    assert!(
        below.top() >= entry.bottom() - 1.0 && below.top() - entry.bottom() < entry.height(),
        "the expand entry is not directly above the prune"
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "expand_all_track_views"),
    );
    let (chosen, op) = response.open_op_settings.expect("the entry was dead");
    assert_eq!(
        chosen, id,
        "the entry reported the selection rather than the row it was opened on"
    );

    state.open_op_settings(chosen, op);
    let prompt = &state.op_settings_prompts["expand_all_track_views"];
    assert_eq!(prompt.target(), Some(id));
    assert!(state.running_tasks().next().is_none(), "the entry ran");
}

/// The expand entry's dead state and its hover sentence on a node it cannot
/// run on, and that clicking it reports nothing.
fn assert_expand_entry_dead(state: &mut AppState, id: crate::scene::ReconId, why: &str) {
    let node = state.node(id).expect("loaded");
    let op = ConfiguredOp::at_defaults(&sfmtool_ops::ExpandAllTrackViews);
    let refusal =
        op_refusal(node, state.busy_refusal(id).as_deref(), &op).expect("the entry is refused");
    assert!(refusal.contains(why), "{refusal}");
    let (mut panel, ctx) = settled(state);
    open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
    assert!(
        panel
            .hit_rect(row_id(id, "expand_all_track_views"))
            .is_some(),
        "the entry was hidden rather than greyed"
    );
    let response = click(
        &mut panel,
        &ctx,
        state,
        row_id(id, "expand_all_track_views"),
    );
    assert!(response.open_op_settings.is_none(), "the entry was live");
}

/// It is greyed, with the gate's sentence, for the refit's reasons: a node
/// with no inline keypoints, naming the conversion, and one with no patch
/// frame; and while an operation is running on the node, in the busy
/// sentence.
#[test]
fn the_expand_entry_is_greyed_without_keypoints_or_patch_frames_and_while_busy() {
    let mut state = keypointless_shoot();
    let id = state.scene[0].id;
    assert_expand_entry_dead(&mut state, id, "convert it to embedded patches");

    let mut state = resectable_scene();
    let id = state.scene[0].id;
    assert_expand_entry_dead(&mut state, id, "no patch frame");

    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::state::edits::operation_of(&sfmtool_ops::ExpandAllTrackViews)
                .expect("it edits one reconstruction"),
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    assert_expand_entry_dead(&mut state, id, "is busy");

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// The row of the prune's entry, which is the entry of an op.
const PRUNE_ROW: &str = "prune_covered_observations";

/// Clicks the prune's entry on `id`, and gives whether it asked for the dialog
/// of the run's settings.
fn click_prune_entry(state: &mut AppState, id: crate::scene::ReconId) -> bool {
    let (mut panel, ctx) = settled(state);
    open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
    assert!(
        panel.hit_rect(row_id(id, PRUNE_ROW)).is_some(),
        "the entry was hidden"
    );
    let chosen = click(&mut panel, &ctx, state, row_id(id, PRUNE_ROW)).open_op_settings;
    let prune: &dyn sfmtool_ops::DynOp = &sfmtool_ops::PruneCoveredObservations;
    assert!(chosen.is_none() || chosen == Some((id, prune)));
    chosen.is_some()
}

/// `Prune Covered Observations...` is live on a node that carries a patch
/// frame per point, directly under `Expand All Track Views...`, and reports
/// the node it was opened on rather than the selection.
#[test]
fn the_prune_entry_is_live_on_a_node_with_patch_frames() {
    let mut state = AppState::new();
    for path in ["/runs/run_a.sfmr", "/runs/run_b.sfmr"] {
        state.append_node(prunable_node(path));
    }
    state.selected_recon = Some(state.scene[0].id);
    let id = state.scene[1].id;
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let [above, entry] = ["expand_all_track_views", PRUNE_ROW]
        .map(|row| panel.hit_rect(row_id(id, row)).expect(row));
    let gap = entry.top() - above.bottom();
    assert!((-1.0..entry.height()).contains(&gap), "{above:?} {entry:?}");
    assert!(click_prune_entry(&mut state, id));
}

/// It is drawn and dead on a node whose points carry no patch frame, which
/// the op refuses, and while an operation is running on the node.
#[test]
fn the_prune_entry_is_greyed_without_patch_frames_and_while_busy() {
    let mut state = resectable_scene();
    let id = state.scene[0].id;
    assert!(!click_prune_entry(&mut state, id));

    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::state::edits::operation_of(&sfmtool_ops::PruneCoveredObservations)
                .expect("it edits one reconstruction"),
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    assert!(!click_prune_entry(&mut state, id));

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// Clicks `Build Patch Cover...` on the row of `id`, and gives whether it was live.
fn click_cover_entry(state: &mut AppState, id: crate::scene::ReconId) -> bool {
    const ROW: &str = "build_patch_cover";
    let (mut panel, ctx) = settled(state);
    open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
    let [above, entry] =
        [PRUNE_ROW, ROW].map(|row| panel.hit_rect(row_id(id, row)).expect("drawn"));
    let gap = entry.top() - above.bottom();
    assert!((-1.0..entry.height()).contains(&gap), "{above:?} {entry:?}");
    let chosen = click(&mut panel, &ctx, state, row_id(id, ROW)).open_op_settings;
    let cover: &dyn sfmtool_ops::DynOp = &sfmtool_ops::BuildPatchCover;
    assert!(chosen.is_none() || chosen == Some((id, cover)));
    chosen.is_some()
}

/// `Build Patch Cover...` is directly under `Prune Covered Observations...`. It is
/// live on a node with patch frames, where it reports the node it was opened on
/// rather than the selection, and dead on one whose observations are `.sift`
/// features, where its reason names the conversion.
#[test]
fn the_cover_entry_is_live_with_patch_frames_and_dead_on_sift_files() {
    let mut state = AppState::new();
    for path in ["/runs/run_a.sfmr", "/runs/run_b.sfmr"] {
        state.append_node(prunable_node(path));
    }
    state.selected_recon = Some(state.scene[0].id);
    let id = state.scene[1].id;
    assert!(click_cover_entry(&mut state, id));

    let mut state = keypointless_shoot();
    let id = state.scene[0].id;
    assert!(!click_cover_entry(&mut state, id));
    let cover = ConfiguredOp::at_defaults(&sfmtool_ops::BuildPatchCover);
    let refusal = op_refusal(&state.scene[0], None, &cover).expect("refused");
    assert!(
        refusal.ends_with("so convert it to embedded patches first."),
        "{refusal}"
    );
}

/// Every registered op has an entry on the reconstruction row's menu, or this
/// test says why not (`specs/ops.md` § "The surfaces"). An op `start_op` takes
/// has a row keyed by its id, or an entry in the image menu when it takes an image
/// of the node; an op with a path of its own is listed here with why it has none.
#[test]
fn every_op_is_on_the_menu_or_says_why_not() {
    const ONE_TRACK: &str = "it turns one track on the bench, from Track View's toolbar";
    let own_path = [
        ("grown_plane_normal", ONE_TRACK),
        ("masked_plane_normal", ONE_TRACK),
    ];
    let mut state = AppState::new();
    state.append_node(prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let drawn = |row: &str| panel.hit_rect(row_id(id, row)).is_some();
    let mut listed = 0;
    for op in sfmtool_ops::registry::OPS {
        let op_id = op.id();
        if op_id == "resect_image" {
            assert!(!drawn(op_id), "it is on the image menu");
            let on_images = crate::image_menu::ENTRIES.map(|(_, label)| label);
            assert!(on_images.contains(&op.meta().title));
            continue;
        }
        let own = own_path.iter().find(|(id, _)| *id == op_id);
        listed += usize::from(own.is_some());
        let taken = crate::state::edits::operation_of(*op).is_ok();
        assert_ne!(taken, own.is_some(), "{op_id} is to be on one path");
        match own.map(|(_, why)| *why) {
            None => assert!(drawn(op_id), "{op_id} has no entry"),
            Some(why) => {
                assert!(!drawn(op_id), "{op_id} has an entry, though {why}");
                assert_eq!(op.inputs()[0].object_type.name(), "track", "{op_id}: {why}");
            }
        }
    }
    assert_eq!(
        listed,
        own_path.len(),
        "an op listed here is not registered"
    );
}

// ── The Index Files rows ───────────────────────────────────────────────

/// Wide enough that the status text beside a row's name is not clipped away.
const INDEX_ROW_WIDTH: f32 = 600.0;

/// The strings one settled frame painted, at a width the rows fit in.
fn index_row_texts(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
) -> Vec<String> {
    painted_at_width(panel, ctx, state, INDEX_ROW_WIDTH);
    painted_at_width(panel, ctx, state, INDEX_ROW_WIDTH)
}

/// A node with `.sift` files and built index files, and the state holding it.
fn indexed(dir: &std::path::Path) -> (AppState, crate::scene::ReconId) {
    let (state, id, _) = crate::sift_index::tests::searchable(dir);
    (state, id)
}

#[test]
fn the_index_files_rows_say_none_on_a_node_with_neither_file() {
    let mut state = shared_shoot(1);
    let (mut panel, ctx) = settled(&mut state);
    let texts = index_row_texts(&mut panel, &ctx, &mut state);
    for row in ["Index Files", "SIFT Index", "Cluster Patches"] {
        assert!(
            texts.iter().any(|t| t == row),
            "the {row} row is not drawn: {texts:?}"
        );
    }
    assert!(
        texts.iter().any(|t| t == "0 of 2 current"),
        "the group row does not count the current files: {texts:?}"
    );
    assert_eq!(
        texts.iter().filter(|t| *t == "none").count(),
        2,
        "the two rows do not say there is no file: {texts:?}"
    );
}

#[test]
fn the_index_files_rows_count_what_current_files_hold() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = indexed(dir.path());
    let descriptors = state.sift_index(id).expect("built").feature_count();
    let clusters = state.cluster_patches(id).expect("built").clusters;
    let (mut panel, ctx) = settled(&mut state);
    let texts = index_row_texts(&mut panel, &ctx, &mut state);
    for expected in [
        "2 of 2 current".to_string(),
        format!("{descriptors} descriptors"),
        format!("{clusters} clusters"),
    ] {
        assert!(
            texts.contains(&expected),
            "the rows do not say {expected:?}: {texts:?}"
        );
    }
}

/// With features extracted again there are no index files of them, and each row
/// says so.
#[test]
fn the_index_files_rows_say_none_when_the_features_changed() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = indexed(dir.path());
    // One image's features extracted again after the build.
    {
        let recon = state.node(id).expect("loaded").recon();
        crate::sift_index::tests::write_sift(
            &recon.sift_path_for_image(2).unwrap(),
            &recon.image_set.images[2].name,
            &vec![vec![5u8; 128]; 3],
            &[[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
        );
    }
    state.look_for_index_files(id);

    let (mut panel, ctx) = settled(&mut state);
    let texts = index_row_texts(&mut panel, &ctx, &mut state);
    for (state, rows) in [("0 of 2 current", 1), ("none", 2)] {
        let drawn = texts.iter().filter(|t| *t == state).count();
        assert_eq!(drawn, rows, "{state:?}: {texts:?}");
    }
}

/// A tooltip that names a node's index file looks for it as it opens: a `.sift`
/// file put back is not seen by a frame, and is seen by it. A frame that goes on
/// showing it does not look again.
#[test]
fn a_tooltip_that_opens_looks_for_the_index_files() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = indexed(dir.path());
    let sift = state
        .node(id)
        .unwrap()
        .recon()
        .sift_path_for_image(4)
        .unwrap();
    let aside = sift.with_extension("aside");
    let (mut panel, ctx) = settled(&mut state);
    std::fs::rename(&sift, &aside).unwrap();
    state.look_for_index_files(id);
    std::fs::rename(&aside, &sift).unwrap();
    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    let name = on_the_index_label(&panel, id);
    hover_texts_at(&mut panel, &ctx, &mut state, name);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);

    // The frames that go on showing it do not look again, also while the
    // pointer moves on the row.
    std::fs::rename(&sift, &aside).unwrap();
    for step in 0..3 {
        let at = on_the_index_label(&panel, id) + egui::vec2(step as f32, 0.0);
        run_frame(
            &mut panel,
            &ctx,
            &mut state,
            vec![egui::Event::PointerMoved(at)],
        );
        assert_eq!(panel.index_tooltip, Some(id), "it closed");
    }
    std::fs::rename(&aside, &sift).unwrap();
    let now = state.sift_index_state(id);
    assert_eq!(now, IndexFileState::Current, "a second look");
}

/// A right-click on the group row or on either file's row opens no menu, with
/// both files there and with neither: a step builds what it reads, and nobody
/// opens or closes a file.
#[test]
fn the_index_files_rows_open_no_menu() {
    let dir = tempfile::tempdir().unwrap();
    let (built, id) = indexed(dir.path());
    let other = tempfile::tempdir().unwrap();
    let (unbuilt, other_id) = crate::sift_index::tests::state_in(other.path());
    for (mut state, id) in [(built, id), (unbuilt, other_id)] {
        for row in ["index_files_row", "sift_index", "cluster_patches"] {
            // A panel of its own, so that no menu is open over the row.
            let (mut panel, ctx) = settled(&mut state);
            open_context_menu(&mut panel, &ctx, &mut state, row_id(id, row));
            assert!(!egui::Popup::is_any_open(&ctx), "{row}");
        }
        // The reconstruction's own row has one, so the click does reach a row.
        let (mut panel, ctx) = settled(&mut state);
        open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
        assert!(egui::Popup::is_any_open(&ctx), "test setup");
    }
}

/// The reconstruction row's menu offers the switch of the SIFT extraction, above
/// *Convert to Embedded Patches*, on a node that records another feature tool,
/// and choosing it asks the dock for one. A node that records `sfmtool` has no
/// such entry.
#[test]
fn the_reconstruction_row_s_menu_offers_the_switch_only_where_another_tool_is_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = crate::sift_index::tests::state_in(dir.path());
    let entry = row_id(id, "switch_sift_extraction");
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let switch = panel.hit_rect(entry).expect("the switch was not drawn");
    let convert = panel
        .hit_rect(row_id(id, "to_embedded_patches"))
        .expect("the conversion was not drawn");
    assert!(switch.min.y < convert.min.y, "{switch:?} {convert:?}");
    let response = click(&mut panel, &ctx, &mut state, entry);
    assert_eq!(response.switch_sift_extraction, Some(id));

    let contents = &mut state.scene[0].recon_mut().metadata.workspace.contents;
    contents.feature_tool = "sfmtool".into();
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    assert!(egui::Popup::is_any_open(&ctx), "test setup");
    assert_eq!(panel.hit_rect(entry), None);
}

/// On a node whose observations are feature indexes the entry is drawn greyed,
/// since the switch would leave them naming other features, and a click on it
/// asks for nothing.
#[test]
fn the_switch_is_greyed_on_a_node_of_feature_indexes() {
    let mut state = AppState::new();
    let demo = SceneNode::demo(sfmtool_core::SfmrReconstruction::demo(12));
    let id = state.append_node(demo);
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let entry = row_id(id, "switch_sift_extraction");
    assert!(panel.hit_rect(entry).is_some(), "the entry was not drawn");
    let response = click(&mut panel, &ctx, &mut state, entry);
    assert_eq!(response.switch_sift_extraction, None);
}

/// A point over the row's `SIFT Index` label rather than over its status text.
/// The label is drawn from the row's left edge and the status follows it, so
/// the left end is the part a reader aims at and the part that answered nothing
/// while the label sensed its own clicks.
fn on_the_index_label(panel: &SceneGraphPanel, id: crate::scene::ReconId) -> egui::Pos2 {
    let row = panel
        .hit_rect(row_id(id, "sift_index"))
        .expect("the SIFT Index row was not drawn");
    egui::pos2(row.left() + 12.0, row.center().y)
}

/// Hovering the name says which `.kdf` it is and how much is in it, over
/// the name rather than over the status text the label used to leave it to.
#[test]
fn hovering_the_sift_index_row_names_the_file_and_counts_it() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = indexed(dir.path());
    let index = state.sift_index(id).expect("built");
    let path = index.path.display().to_string();
    let expected = format!(
        "{path}\n{} descriptors of {} images",
        index.feature_count(),
        index.images
    );
    let (mut panel, ctx) = settled(&mut state);

    let on_the_name = on_the_index_label(&panel, id);
    let hovered = hover_texts_at(&mut panel, &ctx, &mut state, on_the_name);
    assert!(
        hovered.contains(&expected),
        "{expected:?} was not the tooltip: {hovered:?}"
    );
}

/// With no index there, the hover says so and then says where the first step
/// that needs one builds it: a bare path would read as a file that is sitting there.
#[test]
fn hovering_a_node_with_no_index_says_where_one_is_built() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let dir = tempfile::tempdir().unwrap();
    state.scene[0].recon_mut().workspace_dir = dir.path().to_path_buf();
    let directory = crate::sift_index::index_directory(&state.scene[0]);
    assert!(directory.ends_with(".sfm-sift-indexes"), "{directory:?}");
    let (mut panel, ctx) = settled(&mut state);

    let on_the_name = on_the_index_label(&panel, id);
    let hovered = hover_texts_at(&mut panel, &ctx, &mut state, on_the_name);
    let expected = format!(
        "No SIFT index file is there.\nThe first step that needs one builds it in {}",
        directory.display()
    );
    assert!(
        hovered.contains(&expected),
        "{expected:?} was not the tooltip: {hovered:?}"
    );
}

/// A node with no workspace directory has nowhere to build one, so the
/// hover names no directory.
#[test]
fn hovering_a_node_with_no_workspace_names_no_directory() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(
        crate::state::edits::tests::projected_embedded_demo(12),
    ));
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    let on_the_name = on_the_index_label(&panel, id);
    let hovered = hover_texts_at(&mut panel, &ctx, &mut state, on_the_name);
    let expected = "No SIFT index file is there.".to_string();
    assert!(
        hovered.contains(&expected),
        "{expected:?} was not the tooltip: {hovered:?}"
    );
}

// ── The Camera Intrinsics rows' menu ────────────────────────────────────

/// A camera row's menu offers `Switch Camera Model…`, which the panel keeps
/// for `app.rs` to open, since opening it raises the Camera Intrinsics panel.
#[test]
fn a_camera_rows_menu_offers_switch_camera_model() {
    let mut state = AppState::new();
    state.append_node(two_camera_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "intrinsics_1"));
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "switch_camera_model_1"),
    );
    let camera = crate::scene::CameraRef::new(id, 1);
    assert_eq!(response.switch_camera_model, Some(camera));
    assert_eq!(panel.take_switch_camera_model(), Some(camera));
    assert_eq!(panel.take_switch_camera_model(), None);
}

/// The entry is greyed on another camera of a node with a proposal open, and
/// the node's own edits are greyed with the proposal's sentence.
#[test]
fn a_proposal_greys_the_other_cameras_entry_and_the_nodes_edits() {
    let mut state = resectable_scene();
    let id = state.scene[0].id;
    {
        let recon = state.scene[0].recon_mut();
        let second = recon.image_set.cameras[0].clone();
        recon.image_set.cameras.push(second);
        for image in recon.image_set.images.iter_mut().skip(4) {
            image.camera_index = 1;
        }
    }
    state
        .open_camera_model_proposal(crate::scene::CameraRef::new(id, 0), None)
        .expect("opens");
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "intrinsics_1"));
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "switch_camera_model_1"),
    );
    assert_eq!(response.switch_camera_model, None, "the greyed entry ran");

    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "retriangulate_all_points"),
    );
    assert_eq!(
        response.retriangulate_all_points, None,
        "a node with a proposal open offered another edit"
    );
}

// ── Measurements ────────────────────────────────────────────────────────

/// A node that stores distances and no edge has the Annotations group, with
/// one row per distance, and a row reads as the distance's row text; a node
/// that stores neither has no group.
#[test]
fn the_annotations_group_lists_the_distances_of_a_node_with_no_edge() {
    let mut state = AppState::new();
    let plain = state.append_node(file_node("/runs/plain.sfmr", 3, "p"));
    let (panel, ctx) = settled(&mut state);
    assert!(!drawn(&ctx, row_id(plain, "annotations")));
    assert!(panel
        .hit_rect(row_id(plain, "annotation_distance_0"))
        .is_none());

    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let (mut panel, ctx) = settled(&mut state);
    assert!(drawn(&ctx, row_id(id, "annotations")));
    for i in 0..5 {
        assert!(
            panel
                .hit_rect(row_id(id, &format!("annotation_distance_{i}")))
                .is_some(),
            "row {i} was not drawn"
        );
    }
    let texts = painted_at_width(&mut panel, &ctx, &mut state, 1200.0);
    assert!(texts.iter().any(|t| t == "Annotations (5)"), "{texts:?}");
    assert!(
        texts.iter().any(|t| t
            == "Distance #2  bare pixel  1 m  \u{26a0} endpoint B: no patch reaches the pixel"),
        "{texts:?}"
    );
}

/// A row's hover text says that an endpoint was extrapolated and how far.
#[test]
fn a_measurement_rows_hover_says_how_far_an_endpoint_was_extrapolated() {
    let (mut state, id) = crate::annotations::distance::fixture::extrapolated_state(Some("m"));
    let (mut panel, ctx) = settled(&mut state);
    let row = panel.hit_rect(row_id(id, "annotation_distance_2")).unwrap();
    let texts = hover_texts_at(&mut panel, &ctx, &mut state, row.center());
    let said = "  Extrapolated 0.050 patch widths past the patch's border";
    let lines = texts.iter().flat_map(|t| t.lines());
    assert_eq!(lines.filter(|line| *line == said).count(), 1, "{texts:?}");
}

/// A click on a row selects that measurement and asks for nothing else; a
/// double-click asks for it to be opened, which the panel keeps for `app.rs`.
#[test]
fn a_measurement_rows_click_selects_it_and_its_double_click_opens_it() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let (mut panel, ctx) = settled(&mut state);
    let row = row_id(id, "annotation_distance_1");
    let response = click(&mut panel, &ctx, &mut state, row);
    let measurement = crate::annotations::distance::DistanceRef::new(id, 1);
    assert_eq!(response.select_annotation, Some(measurement.into()));
    assert_eq!(response.open_annotation, None);
    assert_eq!(response.select_image, None);
    assert_eq!(response.select_point, None);
    assert_eq!(panel.take_annotation_open(), None);

    let pos = panel.hit_rect(row).expect("the row was drawn").center();
    let second = click_at(&mut panel, &ctx, &mut state, pos);
    assert_eq!(second.open_annotation, Some(measurement.into()));
    assert_eq!(panel.take_annotation_open(), Some(measurement.into()));
    assert_eq!(panel.take_annotation_open(), None, "taken twice");
}

/// A right-click on a distance's row selects nothing (rule G3): no frame of
/// it reports a selection or an open, and the panel keeps nothing for
/// `app.rs`.
#[test]
fn a_right_click_on_a_measurement_row_selects_nothing() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let (mut panel, ctx) = settled(&mut state);
    let pos = panel
        .hit_rect(row_id(id, "annotation_distance_1"))
        .expect("the row was drawn")
        .center();
    let mut responses = vec![run_frame(
        &mut panel,
        &ctx,
        &mut state,
        vec![egui::Event::PointerMoved(pos)],
    )];
    for pressed in [true, false] {
        responses.push(run_frame(
            &mut panel,
            &ctx,
            &mut state,
            vec![button(pos, egui::PointerButton::Secondary, pressed)],
        ));
    }
    responses.push(run_frame(&mut panel, &ctx, &mut state, Vec::new()));
    for response in &responses {
        assert_eq!(response.select_annotation, None);
        assert_eq!(response.open_annotation, None);
        assert_eq!(response.select_recon, None);
        assert_eq!(response.select_image, None);
        assert_eq!(response.select_point, None);
    }
    assert_eq!(panel.take_annotation_open(), None);
}

// ── Scale to Median Measurement... ──────────────────────────────────────

/// `Scale to Median Measurement...` is live on a node whose measurements give
/// a scale, sits directly under `Bake Transform`, and reports the node it was
/// opened on rather than the selection.
#[test]
fn the_scale_to_median_measurement_entry_is_live_on_a_measured_node() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state.append_node(file_node("/runs/run_b.sfmr", 8, "IMG"));
    let other = state.scene[1].id;
    state.selected_recon = Some(other);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let entry = panel
        .hit_rect(row_id(id, "scale_to_median_measurement"))
        .unwrap_or_else(|| {
            panic!(
                "the reconstruction row's menu offered no {}",
                super::menus::SCALE_TO_MEDIAN_MEASUREMENT
            )
        });
    let bake = panel
        .hit_rect(row_id(id, "bake_transform"))
        .expect("the bake entry");
    assert!(
        entry.top() >= bake.bottom() - 1.0 && entry.top() - bake.bottom() < entry.height(),
        "the entry is not directly under Bake Transform: {bake:?} then {entry:?}"
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "scale_to_median_measurement"),
    );
    assert_eq!(
        response.scale_to_median_measurement,
        Some(id),
        "the entry reported the selection rather than the row it was opened on"
    );
}

/// Open the reconstruction row's menu on `id`, and give back what a click on
/// `Scale to Median Measurement...` reported and the texts painted with the
/// pointer resting on it.
fn scale_entry_refused(
    state: &mut AppState,
    id: crate::scene::ReconId,
) -> (Option<crate::scene::ReconId>, Vec<String>) {
    let (mut panel, ctx) = settled(state);
    open_context_menu(&mut panel, &ctx, state, row_id(id, "node_label"));
    let at = panel
        .hit_rect(row_id(id, "scale_to_median_measurement"))
        .expect("the entry was hidden rather than greyed")
        .center();
    let hovered = hover_texts_after_a_click(&mut panel, &ctx, state, at);
    let response = click(
        &mut panel,
        &ctx,
        state,
        row_id(id, "scale_to_median_measurement"),
    );
    (response.scale_to_median_measurement, hovered)
}

#[test]
fn the_scale_entry_is_greyed_on_a_node_with_no_measurements() {
    let mut state = shared_shoot(1);
    let id = state.scene[0].id;
    let why = crate::measurement_scale_prompt::refusal(state.node(id).unwrap())
        .expect("the demo stores no measurement");
    let (clicked, hovered) = scale_entry_refused(&mut state, id);
    assert_eq!(clicked, None, "the greyed entry ran");
    assert!(
        hovered.contains(&why),
        "{why:?} was not hovered: {hovered:?}"
    );
}

#[test]
fn the_scale_entry_is_greyed_where_no_measurement_gives_a_factor() {
    let recon = crate::annotations::distance::fixture::keeping(
        crate::annotations::distance::fixture::measured_reconstruction(Some("m")),
        &[2, 3],
    );
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/measured.sfmr"),
        recon,
    ));
    let why = crate::measurement_scale_prompt::refusal(state.node(id).unwrap())
        .expect("neither measurement gives a factor");
    assert!(
        why.starts_with("None of the 2 distance measurements"),
        "{why}"
    );
    let (clicked, hovered) = scale_entry_refused(&mut state, id);
    assert_eq!(clicked, None, "the greyed entry ran");
    assert!(
        hovered.contains(&why),
        "{why:?} was not hovered: {hovered:?}"
    );
}

#[test]
fn the_scale_entry_is_greyed_while_the_node_is_busy() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::background::Operation::BUNDLE_ADJUST,
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    let why = state.busy_refusal(id).expect("busy");
    let (clicked, hovered) = scale_entry_refused(&mut state, id);
    assert_eq!(clicked, None, "the entry was live on a busy node");
    assert!(
        hovered.contains(&why),
        "{why:?} was not hovered: {hovered:?}"
    );
    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

#[test]
fn the_scale_entry_is_greyed_while_a_camera_model_proposal_is_open() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state
        .open_camera_model_proposal(crate::scene::CameraRef::new(id, 0), None)
        .expect("opens");
    let (clicked, hovered) = scale_entry_refused(&mut state, id);
    assert_eq!(clicked, None, "the entry was live under a proposal");
    let why = crate::camera_model_proposal::PROPOSAL_OPEN_HINT.to_string();
    assert!(
        hovered.contains(&why),
        "{why:?} was not hovered: {hovered:?}"
    );
}

// ── Ctrl-click (G1) ─────────────────────────────────────────────────────────

/// Ctrl alone, as egui reports it on Windows and Linux (`ctrl` and `command`).
fn ctrl() -> egui::Modifiers {
    egui::Modifiers::CTRL | egui::Modifiers::COMMAND
}

/// Click at `pos` with Ctrl held, `times` times in the frame that releases,
/// then let Ctrl go. Returns the response of the frame the click landed in.
fn ctrl_click_at(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    pos: egui::Pos2,
    times: usize,
) -> super::SceneGraphResponse {
    let held = egui::Event::ModifiersChanged(ctrl());
    run_frame(
        panel,
        ctx,
        state,
        vec![held, egui::Event::PointerMoved(pos)],
    );
    let mut events = Vec::new();
    for _ in 0..times {
        events.extend([press(pos, true), press(pos, false)]);
    }
    let response = run_frame(panel, ctx, state, events);
    let released = egui::Event::ModifiersChanged(egui::Modifiers::NONE);
    run_frame(panel, ctx, state, vec![released]);
    response
}

fn ctrl_click(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    id: egui::Id,
    times: usize,
) -> super::SceneGraphResponse {
    let pos = panel
        .hit_rect(id)
        .unwrap_or_else(|| panic!("{id:?} was not drawn on the previous frame"))
        .center();
    ctrl_click_at(panel, ctx, state, pos, times)
}

/// A Ctrl-click on a reconstruction, image, camera or point row reports the
/// row's selection with the Ctrl-click, which the dock hands to the row
/// kind's `AppState::click_*`; a plain click reports a click. A Ctrl
/// double-click is two Ctrl-clicks: it frames nothing and enters no camera
/// view.
#[test]
fn a_ctrl_click_on_a_row_reports_the_ctrl_click() {
    let mut state = AppState::new();
    let id = state.append_node(two_camera_node("/runs/rig.sfmr"));
    state.select_point(PointRef::new(id, 0));
    let (mut panel, ctx) = settled(&mut state);
    set_open(&ctx, row_id(id, "camera_images"), true);
    set_open(&ctx, row_id(id, "points"), true);
    run_frame(&mut panel, &ctx, &mut state, Vec::new());

    let response = ctrl_click(&mut panel, &ctx, &mut state, row_id(id, "node_label"), 1);
    assert_eq!(response.select_recon, Some(id));
    assert_eq!(response.click, Click::Toggle);
    let response = ctrl_click(&mut panel, &ctx, &mut state, row_id(id, "image_1"), 1);
    assert_eq!(response.select_image, Some(ImageRef::new(id, 1)));
    assert_eq!(response.click, Click::Toggle);
    let response = ctrl_click(&mut panel, &ctx, &mut state, row_id(id, "intrinsics_1"), 1);
    assert_eq!(response.select_camera, Some(CameraRef::new(id, 1)));
    assert_eq!(response.click, Click::Toggle);
    let response = ctrl_click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "point_selected"),
        1,
    );
    assert_eq!(response.select_point, Some(PointRef::new(id, 0)));
    assert_eq!(response.click, Click::Toggle);
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "image_1"));
    assert_eq!(response.click, Click::Select);

    for row in ["node_label", "image_1", "intrinsics_1"] {
        let response = ctrl_click(&mut panel, &ctx, &mut state, row_id(id, row), 2);
        assert_eq!(response.click, Click::Toggle, "{row}");
        assert_eq!(
            response.zoom_to_node, None,
            "{row}: a Ctrl double-click framed"
        );
        assert_eq!(
            response.zoom_to_camera, None,
            "{row}: a Ctrl double-click framed"
        );
        assert_eq!(
            response.request_camera_view, None,
            "{row}: a Ctrl double-click entered camera view"
        );
    }
}

/// A Ctrl-click on a distance's row reports it with the Ctrl-click, and a
/// Ctrl double-click puts nothing on the bench and opens no panel.
#[test]
fn a_ctrl_click_on_a_measurement_row_reports_the_ctrl_click() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let (mut panel, ctx) = settled(&mut state);
    let row = row_id(id, "annotation_distance_1");
    let response = ctrl_click(&mut panel, &ctx, &mut state, row, 1);
    let measurement = crate::annotations::distance::DistanceRef::new(id, 1);
    assert_eq!(response.select_annotation, Some(measurement.into()));
    assert_eq!(response.click, Click::Toggle);

    let response = ctrl_click(&mut panel, &ctx, &mut state, row, 2);
    assert_eq!(response.open_annotation, None);
    assert_eq!(panel.take_annotation_open(), None);
}

/// A Ctrl-click on the focused item's Bench row unfocuses it, as clearing
/// *Edit* does, and pushes no version; a Ctrl-click on another item's row
/// selects its node as a click does and focuses nothing; a Ctrl double-click
/// focuses nothing and raises no panel.
#[test]
fn a_ctrl_click_on_the_focused_bench_row_unfocuses_it() {
    let (mut state, id, point, _) = benched();
    let focused = state
        .focused_item_label(id)
        .expect("the cluster put on last is focused")
        .to_string();
    let (mut panel, ctx) = settled(&mut state);
    let before = versions(&state, id);

    // The point's row, which is not the focused item's.
    let row = row_id(id, &format!("bench_item_{point}"));
    let response = ctrl_click(&mut panel, &ctx, &mut state, row, 1);
    assert_eq!(response.click, Click::Toggle);
    let (node, position) = response.click_bench_item.expect("the row reported");
    state.click_bench_item(node, position, response.click);
    assert_eq!(state.focused_item_label(id), Some(focused.as_str()));
    assert_eq!(state.selected_recon, Some(id));

    let row = row_id(id, &format!("bench_item_{focused}"));
    let response = ctrl_click(&mut panel, &ctx, &mut state, row, 1);
    let (node, position) = response.click_bench_item.expect("the row reported");
    state.click_bench_item(node, position, response.click);
    assert_eq!(state.focused_item(), None, "the Ctrl-click kept it focused");
    assert_eq!(state.selected_recon, Some(id));
    assert_eq!(
        versions(&state, id),
        before,
        "the Ctrl-click pushed a version"
    );

    run_frame(&mut panel, &ctx, &mut state, Vec::new());
    let response = ctrl_click(&mut panel, &ctx, &mut state, row, 2);
    assert_eq!(response.edit_bench_item, None);
    assert_eq!(panel.take_bench_edit(), None, "a Ctrl double-click raised");
}

// ── Annotations ─────────────────────────────────────────────────────────

/// A node that stores edges and no distance has the Annotations group, with
/// one row per edge, and a row reads as the edge's row text; a node that
/// stores neither has no group.
#[test]
fn the_annotations_group_lists_the_edges_of_a_node_with_no_distance() {
    let mut state = AppState::new();
    let plain = state.append_node(file_node("/runs/plain.sfmr", 3, "p"));
    let (panel, ctx) = settled(&mut state);
    assert!(!drawn(&ctx, row_id(plain, "annotations")));
    assert!(panel.hit_rect(row_id(plain, "annotation_edge_0")).is_none());

    let (mut state, id) = crate::annotations::edge::fixture::edged_state();
    let (mut panel, ctx) = settled(&mut state);
    assert!(drawn(&ctx, row_id(id, "annotations")));
    for i in 0..3 {
        assert!(
            panel
                .hit_rect(row_id(id, &format!("annotation_edge_{i}")))
                .is_some(),
            "row {i} was not drawn"
        );
    }
    assert!(panel.hit_rect(row_id(id, "annotation_edge_3")).is_none());
    let texts = painted_at_width(&mut panel, &ctx, &mut state, 1200.0);
    assert!(texts.iter().any(|t| t == "Annotations (3)"), "{texts:?}");
    assert!(
        texts
            .iter()
            .any(|t| t == "Edge #2  eave  3 vertices in 2 images"),
        "{texts:?}"
    );
}

/// An Annotations row's hover text lists each vertex with its image, pixel,
/// tangent and flagged sides, then the gesture.
#[test]
fn hovering_an_annotation_row_lists_its_vertices() {
    let (mut state, id) = crate::annotations::edge::fixture::edged_state();
    let (mut panel, ctx) = settled(&mut state);
    let row = panel
        .hit_rect(row_id(id, "annotation_edge_1"))
        .expect("the row was drawn");
    let hovered = hover_texts_at(&mut panel, &ctx, &mut state, row.center());
    let expected = "Vertex 0: image_001.jpg at (13.0, 20.0), tangent (0.60, 0.80), surface on \
                    the right\n\
                    Vertex 1: image_002.jpg at (14.0, 20.0), tangent (0.60, 0.80), surface on \
                    the right\n\
                    Click to select, double-click to edit on the bench in Annotation View";
    assert!(
        hovered.iter().any(|text| text == expected),
        "{expected:?} was not the tooltip: {hovered:?}"
    );
}

/// A node that stores both kinds has one Annotations group that counts both,
/// the distances first and then the edges, each in stored order, before the
/// Index Files group.
#[test]
fn one_annotations_group_lists_the_distances_and_then_the_edges() {
    use sfmtool_core::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex};
    let vertex = |image: u32| EdgeVertex {
        image,
        xy: [30.0, 40.0],
        tangent_xy: [1.0, 0.0],
        surface_left: true,
        surface_right: false,
    };
    let mut recon = crate::annotations::distance::fixture::measured_reconstruction(Some("m"));
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&[EdgeAnnotationRow {
        vertices: vec![vertex(0), vertex(1)],
        label: "ridge".into(),
    }]));
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(
        std::path::Path::new("both.sfmr"),
        recon,
    ));
    let (mut panel, ctx) = settled(&mut state);
    let texts = painted_at_width(&mut panel, &ctx, &mut state, 1200.0);
    let headers = |texts: &[String], of: &str| texts.iter().filter(|t| t.starts_with(of)).count();
    assert!(texts.iter().any(|t| t == "Annotations (6)"), "{texts:?}");
    assert_eq!(headers(&texts, "Measurements ("), 0, "{texts:?}");
    assert_eq!(headers(&texts, "Annotations ("), 1, "{texts:?}");
    let top = |key: &str| {
        panel
            .hit_rect(row_id(id, key))
            .unwrap_or_else(|| panic!("{key} was not drawn"))
            .min
            .y
    };
    let tops = [
        "annotations_header",
        "annotation_distance_0",
        "annotation_distance_1",
        "annotation_distance_2",
        "annotation_distance_3",
        "annotation_distance_4",
        "annotation_edge_0",
        "index_files_row",
    ]
    .map(top);
    assert!(tops.is_sorted_by(|a, b| a < b), "{tops:?}");
}

/// A click on an Annotations row selects that edge and asks for nothing
/// else; the second click of a double-click selects it again and asks for it
/// to be put on the bench, and frames nothing. The selected edge's row is the
/// one drawn selected.
#[test]
fn an_annotation_rows_click_selects_it_and_nothing_else() {
    let (mut state, id) = crate::annotations::edge::fixture::edged_state();
    let (mut panel, ctx) = settled(&mut state);
    let row = row_id(id, "annotation_edge_1");
    let edge = crate::annotations::EdgeRef::new(id, 1);
    let pos = panel.hit_rect(row).expect("the row was drawn").center();
    let first = click(&mut panel, &ctx, &mut state, row);
    assert_eq!(panel.take_annotation_open(), None);
    let second = click_at(&mut panel, &ctx, &mut state, pos);
    // The first click selects and opens nothing; the second, a double-click,
    // also asks for the edge to be put on the bench, kept for `app.rs` until
    // it is taken.
    assert_eq!(first.open_annotation, None);
    assert_eq!(second.open_annotation, Some(edge.into()));
    assert_eq!(panel.take_annotation_open(), Some(edge.into()));
    assert_eq!(panel.take_annotation_open(), None);
    for response in [first, second] {
        assert_eq!(response.select_annotation, Some(edge.into()));
        assert_eq!(response.click, Click::Select);
        assert_eq!(response.select_recon, None);
        assert_eq!(response.select_image, None);
        assert_eq!(response.select_point, None);
        assert_eq!(response.delete_annotation, None);
        assert_eq!(response.zoom_to_node, None);
        assert_eq!(response.request_camera_view, None);
    }
    assert_eq!(panel.take_bench_edit(), None);

    // The dock applies the click; that edge's row is then the one painted
    // with the selection fill.
    run_frame(&mut panel, &ctx, &mut state, vec![egui::Event::PointerGone]);
    assert_eq!(
        annotation_rows_drawn_selected(&mut panel, &ctx, &mut state, id),
        Vec::<usize>::new()
    );
    state.click_annotation(edge, Click::Select);
    assert_eq!(
        annotation_rows_drawn_selected(&mut panel, &ctx, &mut state, id),
        [1]
    );
}

/// Which of the fixture's three Annotations rows one frame paints with the
/// selection fill, the background of a selected row.
fn annotation_rows_drawn_selected(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    id: crate::scene::ReconId,
) -> Vec<usize> {
    rows_drawn_selected(panel, ctx, state, id, "annotation_edge", 3)
}

/// Which of the rows `{rows}_0` to `{rows}_{count - 1}` of node `id` one
/// frame paints with the selection fill, the background of a selected row.
fn rows_drawn_selected(
    panel: &mut SceneGraphPanel,
    ctx: &egui::Context,
    state: &mut AppState,
    id: crate::scene::ReconId,
    rows: &str,
    count: usize,
) -> Vec<usize> {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::pos2(0.0, 0.0), VIEWPORT)),
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            panel.show(ui, state);
        });
    });
    output.textures_delta.clear();
    let fill = ctx.global_style().visuals.selection.bg_fill;
    let filled: Vec<egui::Rect> = crate::test_support::output_rects(&output)
        .into_iter()
        .filter(|rect| rect.fill == fill)
        .map(|rect| rect.rect)
        .collect();
    (0..count)
        .filter(|index| {
            let row = panel
                .hit_rect(row_id(id, &format!("{rows}_{index}")))
                .expect("the row was drawn");
            filled.iter().any(|rect| rect.contains(row.center()))
        })
        .collect()
}

/// A stored measurement and a stored edge share one selection, so at most
/// one Annotations row is drawn selected: a click on an
/// edge's row leaves the selected measurement's row unselected, and a click
/// on a measurement's row leaves the edge's.
#[test]
fn one_annotations_row_is_drawn_selected() {
    let (mut state, id) = crate::annotations::edge::fixture::measured_and_edged_state();
    let (mut panel, ctx) = settled(&mut state);
    let distance = crate::annotations::distance::DistanceRef::new(id, 1);
    let edge = crate::annotations::EdgeRef::new(id, 2);
    let mut drawn = |state: &mut AppState| {
        (
            rows_drawn_selected(&mut panel, &ctx, state, id, "annotation_distance", 5),
            rows_drawn_selected(&mut panel, &ctx, state, id, "annotation_edge", 3),
        )
    };
    state.click_annotation(distance, Click::Select);
    assert_eq!(drawn(&mut state), (vec![1], vec![]));
    state.click_annotation(edge, Click::Select);
    assert_eq!(drawn(&mut state), (vec![], vec![2]));
    state.click_annotation(distance, Click::Select);
    assert_eq!(drawn(&mut state), (vec![1], vec![]));
}

/// A right-click on an Annotations row selects nothing (rule G3) and opens
/// the row's menu: *Edit on Bench* asks for the edge to be put on the bench,
/// and *Delete* asks for it to be deleted.
#[test]
fn a_right_click_on_an_annotation_row_selects_nothing_and_opens_its_menu() {
    let (mut state, id) = crate::annotations::edge::fixture::edged_state();
    let edge = crate::annotations::EdgeRef::new(id, 1);
    let (mut panel, ctx) = settled(&mut state);
    let pos = panel
        .hit_rect(row_id(id, "annotation_edge_1"))
        .expect("the row was drawn")
        .center();
    let mut responses = vec![run_frame(
        &mut panel,
        &ctx,
        &mut state,
        vec![egui::Event::PointerMoved(pos)],
    )];
    for pressed in [true, false] {
        responses.push(run_frame(
            &mut panel,
            &ctx,
            &mut state,
            vec![button(pos, egui::PointerButton::Secondary, pressed)],
        ));
    }
    responses.push(run_frame(&mut panel, &ctx, &mut state, Vec::new()));
    for response in &responses {
        assert_eq!(response.select_annotation, None);
        assert_eq!(response.open_annotation, None);
        assert_eq!(response.delete_annotation, None);
        assert_eq!(response.select_recon, None);
    }
    assert!(egui::Popup::is_any_open(&ctx), "no menu opened");

    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "annotation_edge_1_edit"),
    );
    assert_eq!(response.open_annotation, Some(edge.into()));
    assert_eq!(response.delete_annotation, None);
    assert_eq!(response.select_annotation, None);

    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "annotation_edge_1"),
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "annotation_edge_1_delete"),
    );
    assert_eq!(response.delete_annotation, Some(edge.into()));
    assert_eq!(response.open_annotation, None);
    assert_eq!(response.select_annotation, None);
}

/// While a background task holds the node the row's *Delete* is greyed, so a
/// click on it asks for nothing, and *Edit on Bench* stays live.
#[test]
fn an_annotation_rows_delete_is_greyed_while_the_node_is_busy() {
    use crate::background::{Finished, Operation};
    let (mut state, id) = crate::annotations::edge::fixture::edged_state();
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "annotation_edge_0"),
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "annotation_edge_0_delete"),
    );
    assert_eq!(response.delete_annotation, None);
    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "annotation_edge_0"),
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "annotation_edge_0_edit"),
    );
    assert_eq!(
        response.open_annotation,
        Some(crate::annotations::EdgeRef::new(id, 0).into())
    );
}

/// A Ctrl double-click on an Annotations row is two Ctrl-clicks (rule G1):
/// it asks for nothing to be put on the bench.
#[test]
fn a_ctrl_double_click_on_an_annotation_row_opens_nothing() {
    let (mut state, id) = crate::annotations::edge::fixture::edged_state();
    let (mut panel, ctx) = settled(&mut state);
    let row = row_id(id, "annotation_edge_1");
    let pos = panel.hit_rect(row).expect("the row was drawn").center();
    let second = ctrl_click_at(&mut panel, &ctx, &mut state, pos, 2);
    assert_eq!(
        second.select_annotation,
        Some(crate::annotations::EdgeRef::new(id, 1).into())
    );
    assert_eq!(second.click, Click::Toggle);
    assert_eq!(second.open_annotation, None);
}

/// An annotation item is listed under Bench Annotations, the third bench
/// group, by its item label; its hover text gives its kind, its own label
/// and its vertex count, and a click on its row reports the item.
#[test]
fn an_annotation_item_is_listed_under_bench_annotations() {
    let (mut state, id) = crate::annotations::edge::fixture::editable_edged_state();
    let (mut panel, ctx) = settled(&mut state);
    assert_eq!(
        bench_titles(&mut panel, &ctx, &mut state),
        Vec::<String>::new(),
        "no bench group on an empty bench"
    );
    state
        .put_annotation_on_bench(crate::annotations::EdgeRef::new(id, 2))
        .expect("the put runs");
    let (mut panel, ctx) = settled(&mut state);
    assert!(drawn(&ctx, row_id(id, "bench_annotations")));
    assert_eq!(
        bench_titles(&mut panel, &ctx, &mut state),
        ["Bench Annotations (1)"]
    );
    let row = row_id(id, "bench_item_edge #2");
    let rect = panel.hit_rect(row).expect("the item's row was drawn");
    let hovered = hover_texts_at(&mut panel, &ctx, &mut state, rect.center());
    assert!(
        hovered
            .iter()
            .any(|text| text.contains("edge #2 \u{b7} edge \"eave\" \u{b7} 3 vertices in 2 images")),
        "{hovered:?}"
    );
    run_frame(&mut panel, &ctx, &mut state, vec![egui::Event::PointerGone]);
    let response = click(&mut panel, &ctx, &mut state, row);
    assert_eq!(response.click_bench_item, Some((id, 0)));
}

/// The items of both kinds of annotation share one Bench Annotations group,
/// which counts both and lists them in the bench's own order, here an edge, a
/// distance and an edge with a track between them; each row reports its item by
/// its position on the whole bench, and a collapsed group hides both kinds.
#[test]
fn one_bench_annotations_group_lists_both_kinds_in_the_benchs_order() {
    use crate::annotations::{DistanceRef, EdgeRef};
    let (mut state, id) = crate::annotations::edge::fixture::measured_and_edged_state();
    let put = |state: &mut AppState, annotation: crate::annotations::AnnotationRef| {
        state
            .put_annotation_on_bench(annotation)
            .expect("the put runs");
    };
    put(&mut state, EdgeRef::new(id, 2).into());
    put(&mut state, DistanceRef::new(id, 1).into());
    let track = crate::bench::tests::put_on_bench(&mut state, id);
    put(&mut state, EdgeRef::new(id, 0).into());
    let (mut panel, ctx) = settled(&mut state);
    assert_eq!(
        bench_titles(&mut panel, &ctx, &mut state),
        ["Bench Points (1)", "Bench Annotations (3)"]
    );

    let labels = ["edge #2", "distance #1", "edge #0"];
    let row = |label: &str| row_id(id, &format!("bench_item_{label}"));
    let top = |key: egui::Id| panel.hit_rect(key).expect("the row was drawn").min.y;
    let tops = [
        top(row(&track)),
        top(row_id(id, "bench_annotations_header")),
        top(row(labels[0])),
        top(row(labels[1])),
        top(row(labels[2])),
    ];
    assert!(tops.is_sorted_by(|a, b| a < b), "{tops:?}");

    for (label, position) in labels.into_iter().zip([0, 1, 3]) {
        let response = click(&mut panel, &ctx, &mut state, row(label));
        assert_eq!(response.click_bench_item, Some((id, position)), "{label}");
    }

    let mut group =
        egui::collapsing_header::CollapsingState::load(&ctx, row_id(id, "bench_annotations"))
            .expect("the group keeps its expansion");
    group.set_open(false);
    group.store(&ctx);
    // The first frame starts the closing and the last ones draw it closed.
    for _ in 0..30 {
        run_frame(&mut panel, &ctx, &mut state, Vec::new());
    }
    for label in labels {
        assert!(panel.hit_rect(row(label)).is_none(), "{label} is drawn");
    }
}

/// A Ctrl-click on an Annotations row reports it with the Ctrl-click, which
/// the dock hands to `AppState::click_annotation`.
#[test]
fn a_ctrl_click_on_an_annotation_row_reports_the_ctrl_click() {
    let (mut state, id) = crate::annotations::edge::fixture::edged_state();
    let (mut panel, ctx) = settled(&mut state);
    let row = row_id(id, "annotation_edge_1");
    let response = ctrl_click(&mut panel, &ctx, &mut state, row, 1);
    let edge = crate::annotations::EdgeRef::new(id, 1);
    assert_eq!(response.select_annotation, Some(edge.into()));
    assert_eq!(response.click, Click::Toggle);
}
