// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Scene Graph panel — the tree of loaded reconstructions.
//!
//! A fifth dock tab titled **"Scene"**, and the control surface for everything
//! the scene graph adds: which reconstructions are loaded, which of their layers
//! are drawn, which of them capture pointer picks, which one the sequence-shaped
//! panels follow, and how a node leaves. See `specs/gui/scene-graph.md`
//! ("Scene Graph Panel").
//!
//! ## Shape of the tree
//!
//! ```text
//! ▾ 👁 S 🖱 ▪ run_a       1.2M pts · 243 imgs · 2 cams   ← S = solo, ▪ = tint
//!   ▾   Camera Intrinsics (2)      ← no eye: intrinsics draw nothing
//!         #0  OPENCV_FISHEYE  480×480  f 240.1  26 images
//!       Colour Model  243 of 243 images · leftover 0.21 stops
//!   ▾ 👁 Camera Images (243)
//!       IMG_0001.jpg              ← virtualized, `ScrollArea::show_rows`
//!   ▾ 👁 Points (1,204,551)      ∞
//!       Style  Dots  Patches       ← the point style selector, only with patch data
//!       selected: pt3d_a1b2c3_88231   ← the selection row only
//!   ▾   Measurements (2)       ← stored measurements, when there are any
//!         Distance #0  12 cm  → 11.94 cm  −0.5%
//!   ▾   Index Files  1 of 2 current
//!         SIFT Index       1.2M descriptors   ← current / none
//!         Cluster Patches  none               ← current / stale / none
//! ```
//!
//! Expansion state lives in [`egui::collapsing_header::CollapsingState`] under
//! **explicit ids** ([`row_id`]) rather than `CollapsingHeader`'s
//! id-salt-plus-parent scheme, following the viewport HUD: that keeps a row's
//! open/closed state addressable from outside the panel, which is how the tests
//! tell an expanded subtree from a collapsed one.
//!
//! ## How the module is laid out
//!
//! This file owns the tree walk and the panel entry point: the collapsing
//! header per node, the reconstruction row, the Points group and the response
//! the dock reads back. The rest is one module per kind of thing a row is made
//! of:
//!
//! - [`mod@cameras`] — the Camera Intrinsics and Camera Images groups, and the
//!   virtualized image list, whose rows open the image menu
//!   ([`crate::image_menu`]) that the Image Browser strip opens too.
//! - [`mod@colour_model`] — the Colour Model row.
//! - [`mod@measurements`] — the Measurements group, one row per stored
//!   measurement.
//! - [`mod@menus`] — the context menus of the other row kinds.
//! - [`mod@widgets`] — the eye and glyph toggles every row is built from, and
//!   the two spellings of a count.
//!
//! Everything is private to `scene_graph`; the cut is about where to look, not
//! about a boundary anyone outside crosses.
//!
//! ## What the panel does not do
//!
//! The Points group expands to the **selected point's row only**, never a
//! full per-point listing: millions of rows are not navigable, and past about
//! 16.7M row-pixels egui's `f32` scroll coordinates lose integer precision, so
//! such a list would misbehave mechanically as well as ergonomically.

use eframe::egui;
use sfmtool_core::bench::{BenchEntry, BenchItem, StageKind};
use sfmtool_ops::DynOp;

use crate::action_log::{
    interactive_text, point_style_text, visibility_text, ActionLog, Kind, Layer,
};
use crate::align::AlignOptions;
use crate::click::Click;
use crate::index_files::IndexFileState;
use crate::measurements::MeasurementRef;
use crate::scene::{point_id, CameraRef, ImageRef, PointRef, PointStyle, ReconId, SceneNode};
use crate::state::AppState;

mod cameras;
mod colour_model;
mod measurements;
mod menus;
mod widgets;

use cameras::{show_camera_images_group, show_camera_intrinsics_group};
use colour_model::show_colour_model_row;
use measurements::show_measurements_group;
pub(crate) use menus::SWITCH_CAMERA_MODEL;
use menus::{cluster_patches_menu, index_files_menu, node_context_menu};
use widgets::{counts_text, eye_toggle, glyph_toggle, point_style_selector, with_thousands};

/// Height of one tree row. Fixed so the image list can be virtualized, and so
/// the eye/cursor toggles line up down the tree regardless of label height.
/// It is egui's interact height (`Spacing::interact_size.y`), which a
/// selectable image row's button takes, so the virtualized list's rows are as
/// tall as it assumes.
const ROW_HEIGHT: f32 = 20.0;

/// Height cap on a list drawn inside an expanded group: the virtualized image
/// list under Camera Images, and the camera list under Camera Intrinsics.
/// Bounded rather than unbounded so a 50K-image node cannot push every node
/// below it off the panel.
const LIST_MAX_HEIGHT: f32 = 220.0;

/// Horizontal space between the items of the point style line, narrower
/// than egui's default so the label and three buttons fit the Scene panel's
/// default width.
const STYLE_LINE_SPACING: f32 = 3.0;

/// Horizontal padding inside each button of the point style line, half of
/// egui's default for the same reason as [`STYLE_LINE_SPACING`].
const STYLE_LINE_BUTTON_PADDING: f32 = 4.0;

/// Width reserved for each toggle glyph, so labels align across rows whether or
/// not a row has an interaction cursor.
const TOGGLE_WIDTH: f32 = 18.0;

/// Master-eye glyph. Dimmed rather than swapped when off — egui's bundled fonts
/// have no closed-eye counterpart.
const EYE_GLYPH: &str = "👁";

/// Interaction-cursor glyph (the Blender-outliner eye/cursor pairing): whether
/// pointer picks in the 3D viewport reach this node.
const CURSOR_GLYPH: &str = "🖱";

/// The ∞ mini-toggle on the Points group row.
const INFINITY_GLYPH: &str = "∞";

/// Solo toggle — "show only this reconstruction".
///
/// A letter rather than a pictograph, and deliberately: `S` is what a mixer's
/// solo button has said for fifty years, it needs no bundled emoji to exist,
/// and no glyph in egui's fonts says "only this one" any more clearly. It dims
/// when off exactly like the eye and the cursor beside it.
const SOLO_GLYPH: &str = "S";

/// Side of the square tint swatch painted on a tinted node's row.
const SWATCH_SIZE: f32 = 8.0;

/// Width of the accent bar marking the selected reconstruction.
///
/// Painted rather than written: egui's bundled *proportional* family has no
/// vertical-bar glyph (U+2502 and U+258D are both absent — Hack has them, but
/// the tree is not monospaced), and a filled rect is the better bar anyway.
const SELECTED_BAR_WIDTH: f32 = 3.0;

/// Stable id of one tree row's expansion state, independent of the `Ui` that
/// hosts it.
///
/// Keyed by the node's [`ReconId`], which is never reused — so a closed node
/// cannot hand its expansion state to a later one, and the same file opened
/// twice is two nodes with expansion state of their own.
pub(crate) fn row_id(recon: ReconId, key: &str) -> egui::Id {
    egui::Id::unique(("scene_graph_row", recon, key))
}

/// The [`row_id`] of one button of a node's point style selector.
fn point_style_row_id(recon: ReconId, style: PointStyle) -> egui::Id {
    row_id(
        recon,
        match style {
            PointStyle::Dots => "point_style_dots",
            PointStyle::Squares => "point_style_squares",
            PointStyle::Patches => "point_style_patches",
        },
    )
}

/// What the Scene panel reports back to `dock.rs`.
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct SceneGraphResponse {
    /// An image row was clicked.
    pub(crate) select_image: Option<ImageRef>,
    /// A Camera Intrinsics row was clicked.
    pub(crate) select_camera: Option<CameraRef>,
    /// A Camera Intrinsics row was double-clicked — frame every image taken
    /// through it in the 3D viewport.
    pub(crate) zoom_to_camera: Option<CameraRef>,
    /// The Points group's `selected:` row was clicked.
    pub(crate) select_point: Option<PointRef>,
    /// The Points group's `selected:` row was double-clicked: put the point's
    /// track on the bench, raise Track View on it and move the 3D viewport
    /// onto the point (`app::apply_point_open`). The raise is a layout
    /// operation, so the panel also keeps the request for
    /// [`SceneGraphPanel::take_point_open`], which `app.rs` drains once the
    /// dock is back in the state.
    pub(crate) open_point: Option<PointRef>,
    /// An image row was double-clicked — enter/switch camera view.
    pub(crate) request_camera_view: Option<ImageRef>,
    /// Image under the pointer, for cross-panel hover. The tree produces no
    /// point hover.
    pub(crate) hovered_image: Option<ImageRef>,
    /// Whether the pointer is inside this panel — which makes it the owner of
    /// both hover fields for the frame: it sets `hovered_image` and clears
    /// the point hover.
    pub(crate) has_pointer: bool,
    /// A reconstruction row was clicked, or `Select` chosen from its menu.
    pub(crate) select_recon: Option<ReconId>,
    /// Which of G1's clicks made the selection a row reported this frame:
    /// set where a row's click is read, and `Select` for a menu's `Select`.
    pub(crate) click: Click,
    /// A Bench row was clicked: the item at this position on the node's whole
    /// bench (`AppState::click_bench_item`). A click selects the node; a
    /// Ctrl-click on the focused item's row unfocuses it.
    pub(crate) click_bench_item: Option<(ReconId, usize)>,
    /// A reconstruction row was double-clicked, or `Zoom to Fit` chosen.
    pub(crate) zoom_to_node: Option<ReconId>,
    /// The row's `S` was clicked: solo this node, or end the solo if it is
    /// already the soloed one. A view mode rather than node state, so unlike
    /// the eyes it travels through the response to `AppState::toggle_solo`
    /// instead of being written into the node.
    pub(crate) toggle_solo: Option<ReconId>,
    /// `Align to ▸ <node>` chosen: `(source, target, options)`. The source is
    /// the row the menu was opened on; the target is the node picked from the
    /// submenu, and is never itself modified.
    pub(crate) align_node: Option<(ReconId, ReconId, AlignOptions)>,
    /// `Reset Transform` chosen — return this node to its own frame.
    pub(crate) reset_transform: Option<ReconId>,
    /// `Bake Transform` chosen: write this node's display transform into its
    /// reconstruction and return it to its own frame, as one version.
    pub(crate) bake_transform: Option<ReconId>,
    /// `Scale to Median Measurement...` chosen from a reconstruction's context
    /// menu: ask, through `AppState::open_measurement_scale`, which unit to
    /// scale this node to, and on `Apply` scale it by the median of the
    /// factors its distance measurements imply, as its next version.
    pub(crate) scale_to_median_measurement: Option<ReconId>,
    /// `Convert to Embedded Patches` chosen from a reconstruction's context
    /// menu: give every point a patch frame and carry each observation's
    /// keypoint inline, as the node's next version. A bulk edit, and a long
    /// one, so `AppState::start_convert_to_embedded_patches` sends it to a
    /// worker after the frame.
    pub(crate) convert_to_embedded_patches: Option<ReconId>,
    /// `Convert to Patch Surfaces` chosen from a reconstruction's context
    /// menu: give every point an unmeasured patch surface, as the node's next
    /// version, through `AppState::start_convert_to_patch_surfaces`, which
    /// sends it to a worker after the frame.
    pub(crate) convert_to_patch_surfaces: Option<ReconId>,
    /// `Drop Patch Surfaces` chosen from a reconstruction's context menu:
    /// discard every patch surface, measured ones included, as the node's next
    /// version, through `AppState::start_drop_patch_surfaces`, which sends it
    /// to a worker after the frame.
    pub(crate) drop_patch_surfaces: Option<ReconId>,
    /// `Calibrate Colour Model` or `Calibrate Images Not Calibrated` chosen
    /// from a reconstruction's context menu: calibrate the node's colour model
    /// jointly, or only its images that are not calibrated, as the node's next
    /// version. Each reads every photograph the points observe, so
    /// `AppState::start_calibrate_colour_model` sends it to a worker after the
    /// frame.
    pub(crate) calibrate_colour_model:
        Option<(ReconId, crate::state::edits::ColourCalibrationKind)>,
    /// `Drop Colour Model` chosen from a reconstruction's context menu: reset
    /// the node's colour model to the identity model, as its next version,
    /// through `AppState::start_drop_colour_model`, which sends it to a worker
    /// after the frame.
    pub(crate) drop_colour_model: Option<ReconId>,
    /// `Clear Inconsistent Colour` chosen from a reconstruction's context
    /// menu: judge every view of the node by colour and retire those that
    /// differ over too much of their patch, as its next version. It reads
    /// every photograph the points observe, so
    /// `AppState::start_clear_inconsistent_colour` sends it to a worker after
    /// the frame.
    pub(crate) clear_inconsistent_colour: Option<ReconId>,
    /// `Bundle Adjust...` chosen from a reconstruction's context menu: ask,
    /// through `AppState::open_bundle_adjust`, whether the focal lengths are
    /// released, and on `Run` refine every pose and point of this node as its
    /// next version.
    pub(crate) bundle_adjust: Option<ReconId>,
    /// `Add Images...` chosen from a reconstruction's context menu: list,
    /// through `AppState::open_add_images`, the workspace's photographs this
    /// node does not hold, and on `Add` append the checked ones as unposed
    /// images, as its next version.
    pub(crate) add_images: Option<ReconId>,
    /// `Sort Images by Name` chosen from a reconstruction's context menu: put
    /// the node's images in the image name order as its next version, through
    /// `AppState::sort_images_by_name`, on the GUI thread after the frame.
    pub(crate) sort_images_by_name: Option<ReconId>,
    /// An entry of `Retriangulate All Points ▸` chosen from a reconstruction's
    /// context menu: re-solve every point from its own observations at the
    /// poses and the lenses the value already holds, by the fit the entry
    /// names, as the node's next version. A bulk edit, and a long one, so
    /// `AppState::start_retriangulate_all_points` sends it to a worker after
    /// the frame.
    pub(crate) retriangulate_all_points: Option<(ReconId, crate::state::edits::RetriangulateFit)>,
    /// `Refit All Points` chosen from a reconstruction's context menu: fit
    /// every point to the render of its reference observation and commit it,
    /// as the node's next version. A bulk edit that reads every photograph the
    /// points observe, so `AppState::start_refit_all_points` sends it to a
    /// worker after the frame.
    pub(crate) refit_all_points: Option<ReconId>,
    /// An entry that runs an op at the settings the entry stands for, chosen
    /// from a reconstruction's context menu, as a step of `Refine All
    /// Normals ▸` is: `AppState::start_op` sends the run to a worker after the
    /// frame.
    pub(crate) run_op: Option<(ReconId, crate::state::edits::ConfiguredOp)>,
    /// `Refine All Normals ▸ With Settings...` chosen from a reconstruction's
    /// context menu: ask which step to run and with what settings, through
    /// `AppState::open_refine_all_normals`.
    pub(crate) refine_all_normals_with_settings: Option<ReconId>,
    /// `Fill Surface Gaps` chosen from a reconstruction's context menu: add a
    /// measured patch between each pair of neighbouring patch surfaces that
    /// look like one surface and overlap little, as the node's next version.
    /// A bulk edit that reads every photograph the points observe, so
    /// `AppState::start_fill_surface_gaps` sends it to a worker after the
    /// frame.
    pub(crate) fill_surface_gaps: Option<ReconId>,
    /// An op's entry chosen from a reconstruction's context menu: ask for the
    /// run's settings, through `AppState::open_op_settings`, whose `Run`
    /// starts the op.
    pub(crate) open_op_settings: Option<(ReconId, &'static dyn DynOp)>,
    /// `Build SIFT Files` / `Switch SIFT Extraction to sfmtool and Build SIFT
    /// Files` chosen, from any Scene tree menu that offers the index-files
    /// build. Extracts features from every photograph of the node, so
    /// `AppState::start_build_sift_files` sends it to a worker after the frame.
    pub(crate) build_sift_files: Option<ReconId>,
    /// `Build Index Files` / `Rebuild Index Files` chosen, from a Search
    /// Files row's menu or from the reconstruction row's. Reads every `.sift`
    /// file and photograph of the node, so `AppState::start_build_index_files`
    /// sends it to a worker after the frame.
    pub(crate) build_index_files: Option<ReconId>,
    /// `Open...` chosen on the Cluster Patches row, which asks the dock for a
    /// `.matches` chooser. The panel names no path: a chooser is not an egui
    /// widget, so it lives where the other file questions do.
    pub(crate) open_cluster_patches: Option<ReconId>,
    /// `Close Cluster Patches` chosen on the Cluster Patches row.
    pub(crate) close_cluster_patches: Option<ReconId>,
    /// `Close` chosen from a reconstruction's context menu.
    pub(crate) close_node: Option<ReconId>,
    /// A Bench row was double-clicked: focus that item, select its node,
    /// raise the panel that edits it and move the 3D viewport onto a track's point
    /// (`app::apply_bench_edit`). The item is named by its position
    /// on the bench rather than by its label, so this response stays a `Copy`
    /// value. The raise is a layout operation, so the panel also keeps the
    /// request for [`SceneGraphPanel::take_bench_edit`], which `app.rs` drains
    /// once the dock is back in the state; the dock applies nothing of it.
    pub(crate) edit_bench_item: Option<(ReconId, usize)>,
    /// `Discard` chosen on a Bench row, the item named the same way.
    pub(crate) discard_bench_item: Option<(ReconId, usize)>,
    /// `Switch Camera Model…` chosen on a Camera Intrinsics row: open a camera
    /// model proposal on that camera. It raises the Camera Intrinsics panel,
    /// a layout operation, so the panel keeps the request for
    /// [`SceneGraphPanel::take_switch_camera_model`], which `app.rs` drains
    /// once the dock is back in the state; the dock applies nothing of it.
    pub(crate) switch_camera_model: Option<CameraRef>,
    /// The Colour Model row was double-clicked: raise the Colour Model panel,
    /// which follows the reconstruction its click selected. A layout
    /// operation, so the panel keeps the request for
    /// [`SceneGraphPanel::take_colour_model_open`], which `app.rs` drains once
    /// the dock is back in the state; the dock applies nothing of it.
    pub(crate) open_colour_model: Option<ReconId>,
    /// `Clear the Bench` chosen on either bench group's header row.
    pub(crate) clear_bench: Option<ReconId>,
    /// An entry of the image menu chosen on an image row: the image and the
    /// entry. The dock carries it out after the frame, through the same path
    /// as the Image Browser strip's menu (`crate::image_menu`).
    pub(crate) image_menu: Option<(ImageRef, crate::image_menu::ImageMenuAction)>,
    /// A Measurements row was clicked: select that measurement and nothing
    /// else.
    pub(crate) select_measurement: Option<MeasurementRef>,
    /// A Measurements row was double-clicked, or *Edit on Bench* chosen in its
    /// menu: put the measurement on the bench and focus it, raise Measurement
    /// View and frame the measurement in the 3D view
    /// (`app::apply_measurement_open`). The raise is a layout operation, so
    /// the panel also keeps the request for
    /// [`SceneGraphPanel::take_measurement_open`], which `app.rs` drains once
    /// the dock is back in the state.
    pub(crate) open_measurement: Option<MeasurementRef>,
    /// *Delete* chosen in a Measurements row's menu.
    pub(crate) delete_measurement: Option<MeasurementRef>,
}

/// Scene Graph panel state.
///
/// Only what the tree has to remember between frames; expansion lives in egui's
/// own memory under [`row_id`], and everything else is read from `AppState`.
#[derive(Default)]
pub(crate) struct SceneGraphPanel {
    /// The image selection as of the previous frame. An image list scrolls its
    /// selected row into view only when this *changes*, so the panel does not
    /// fight the user's own scrolling.
    prev_selected_image: Option<ImageRef>,
    /// Screen rect of every row and toggle drawn on the last frame, keyed by
    /// [`row_id`]. A collapsible, virtualized tree has no geometry an outside
    /// caller can predict, so this is how anything that needs to point *at* a
    /// row finds it — the panel tests today, keyboard navigation later.
    hits: std::collections::HashMap<egui::Id, egui::Rect>,
    /// The `Align to ▸` popup's two settings. Panel state rather than app
    /// state: they configure the *next* fit and nothing outside the menu reads
    /// them, but they have to survive the frame the popup is open.
    align_options: AlignOptions,
    /// A Bench row's double-click, kept for `app.rs` to apply after the dock
    /// is back in the state. See [`SceneGraphPanel::take_bench_edit`].
    bench_edit: Option<(ReconId, usize)>,
    /// A Camera Intrinsics row's `Switch Camera Model…`, kept for `app.rs` to
    /// apply after the dock is back in the state. See
    /// [`SceneGraphPanel::take_switch_camera_model`].
    switch_camera_model: Option<CameraRef>,
    /// A Measurements row's double-click, kept for `app.rs` to apply after
    /// the dock is back in the state. See
    /// [`SceneGraphPanel::take_measurement_open`].
    measurement_open: Option<MeasurementRef>,
    /// The `selected:` row's double-click, kept for `app.rs` to apply after
    /// the dock is back in the state. See [`SceneGraphPanel::take_point_open`].
    point_open: Option<PointRef>,
    /// The node one of whose Index Files rows had its tooltip up on the last
    /// frame, which says when one opens.
    index_tooltip: Option<ReconId>,
    /// The Colour Model row's double-click, kept for `app.rs` to apply after
    /// the dock is back in the state. See
    /// [`SceneGraphPanel::take_colour_model_open`].
    colour_model_open: Option<ReconId>,
}

impl SceneGraphPanel {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Take the Bench row double-click the last frame reported, if any.
    ///
    /// Drained by `app.rs` once the dock is back in the state, for the reason
    /// the Image Detail panel's point gesture is drained there: the gesture
    /// ends in raising Track View, and applied inside the tab body the raise
    /// would land on the placeholder dock and be thrown away with it.
    pub(crate) fn take_bench_edit(&mut self) -> Option<(ReconId, usize)> {
        self.bench_edit.take()
    }

    /// Take the `Switch Camera Model…` the last frame reported, if any.
    ///
    /// Drained by `app.rs` once the dock is back in the state, for the reason
    /// [`Self::take_bench_edit`] is: opening the proposal raises the Camera
    /// Intrinsics panel.
    pub(crate) fn take_switch_camera_model(&mut self) -> Option<CameraRef> {
        self.switch_camera_model.take()
    }

    /// Take the Measurements row double-click the last frame reported, if
    /// any.
    ///
    /// Drained by `app.rs` once the dock is back in the state, for the reason
    /// [`Self::take_bench_edit`] is: the gesture raises Measurement View.
    pub(crate) fn take_measurement_open(&mut self) -> Option<MeasurementRef> {
        self.measurement_open.take()
    }

    /// Take the `selected:` row double-click the last frame reported, if any.
    ///
    /// Drained by `app.rs` once the dock is back in the state, for the reason
    /// [`Self::take_bench_edit`] is: the gesture raises Track View.
    pub(crate) fn take_point_open(&mut self) -> Option<PointRef> {
        self.point_open.take()
    }

    /// Take the Colour Model row double-click the last frame reported, if any.
    ///
    /// Drained by `app.rs` once the dock is back in the state, for the reason
    /// [`Self::take_bench_edit`] is: the gesture raises the Colour Model panel.
    pub(crate) fn take_colour_model_open(&mut self) -> Option<ReconId> {
        self.colour_model_open.take()
    }

    /// Where a row or toggle was drawn on the last frame, if it was drawn.
    ///
    /// Test-only for now — the recording itself is unconditional so that what
    /// the tests aim at is the very layout the app produces, with no
    /// test-specific code path to drift out of step.
    #[cfg(test)]
    pub(crate) fn hit_rect(&self, id: egui::Id) -> Option<egui::Rect> {
        self.hits.get(&id).copied()
    }

    /// Draw the tree and report what the user did with it.
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, state: &mut AppState) -> SceneGraphResponse {
        let panel_rect = ui.available_rect_before_wrap();
        // What every *other* node offers as an alignment target, taken before
        // the mutable walk below: the tree holds one node at a time, and the
        // `Align to ▸` submenu on that node has to name all the rest.
        // The nodes running or waiting tasks lock, and the sentence that
        // refuses an edit of each: taken here for the same reason `targets`
        // is, since the walk below borrows the scene mutably.
        let busy: Vec<(ReconId, String)> = state.locked_nodes();
        // The camera an open proposal is on, which greys the node's other
        // edits and the other cameras' `Switch Camera Model…`.
        let proposal = state
            .camera_model_proposal
            .as_ref()
            .map(|proposal| proposal.camera_ref());
        // The Index Files rows are truthful on a node whose bench is empty, so
        // the look that Track View and the bench do happens here too, once per
        // node per frame. What it found is held, so a frame in which nothing
        // moved costs one stat a node (`specs/gui/sift-index.md`).
        let ids: Vec<ReconId> = state.scene.iter().map(|node| node.id).collect();
        for id in ids {
            state.refresh_index_files(id);
        }
        // What each node's rows and menus say about its index files, read out
        // before the mutable walk below for the reason `targets` is.
        let index_files: std::collections::HashMap<ReconId, IndexFilesRows> = state
            .scene
            .iter()
            .map(|node| (node.id, IndexFilesRows::of(state, node.id)))
            .collect();
        // The image menu's view of each node, for the image rows' menus, read
        // out before the walk for the same reason.
        let image_menus: std::collections::HashMap<ReconId, crate::image_menu::ImageMenu> = state
            .scene
            .iter()
            .filter_map(|node| Some((node.id, state.image_menu(node.id)?)))
            .collect();
        let targets: Vec<AlignTarget> = state
            .scene
            .iter()
            .map(|n| AlignTarget {
                id: n.id,
                label: n.label.clone(),
            })
            .collect();
        self.hits.clear();
        let mut response = SceneGraphResponse::default();
        if let Some(pos) = ui.input(|i| i.pointer.hover_pos()) {
            response.has_pointer = panel_rect.contains(pos);
        }

        // Before the empty-scene bail: an agent may be about to open the first
        // file, and the endpoint is exactly what a human wants to read off the
        // window at that moment.
        show_mcp_header(ui, state);

        if state.scene.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label("No reconstruction loaded");
            });
            self.prev_selected_image = None;
            return response;
        }

        // Read the selection out before the mutable walk over `scene` below:
        // every field of `AppState` is one borrow, and the node eyes need `&mut`.
        let selected_recon = state.selected_recon;
        let solo = state.solo;
        let selected_image = state.selected_image;
        let selected_camera = state.selected_camera;
        let selected_point = state.selected_point;
        let selected_measurement = state.selected_measurement;
        let hovered_image = state.hovered_image;
        let focused_item = state.focused_item().copied();
        // Auto-scroll fires on a selection change from *another* panel; a click
        // inside this one lands in the response and is applied after the frame,
        // so by construction it cannot also trigger a scroll.
        let selection_moved = self.prev_selected_image != selected_image;
        self.prev_selected_image = selected_image;

        // The eyes, the interaction cursor and the tint are written straight
        // into the node — they *are* per-node display state, with nothing for
        // `dock.rs` to arbitrate — so the log has to travel alongside the nodes
        // rather than being reached through `state`, which is borrowed for the
        // walk. See `AppState::scene_and_log`.
        let (scene, log) = state.scene_and_log();
        let mut out = TreeOutput {
            response,
            hits: &mut self.hits,
            align_options: &mut self.align_options,
            targets: &targets,
            busy,
            proposal,
            index_files: &index_files,
            image_menus: &image_menus,
            focused_item,
            log,
            index_menu_opened: None,
            index_tooltip: None,
        };

        egui::ScrollArea::vertical()
            .id_salt("scene_graph_tree")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                for node in scene.iter_mut() {
                    let ctx = NodeContext {
                        selected: selected_recon == Some(node.id),
                        soloed: solo == Some(node.id),
                        visible: crate::scene::is_visible(node, solo),
                        selected_image,
                        selected_camera,
                        selected_point,
                        selected_measurement,
                        hovered_image,
                        selection_moved,
                    };
                    show_node(ui, node, &ctx, &mut out);
                }
            });

        if let Some(edit) = out.response.edit_bench_item {
            self.bench_edit = Some(edit);
        }
        if let Some(camera) = out.response.switch_camera_model {
            self.switch_camera_model = Some(camera);
        }
        if let Some(measurement) = out.response.open_measurement {
            self.measurement_open = Some(measurement);
        }
        if let Some(point) = out.response.open_point {
            self.point_open = Some(point);
        }
        // What a menu or a tooltip says goes by the index files as they are
        // when it opens, and not as this frame's one stat a node had them. It
        // is laid out from the look on the next frame.
        let TreeOutput {
            response,
            index_menu_opened,
            index_tooltip,
            ..
        } = out;
        let tooltip_opened = index_tooltip.filter(|id| self.index_tooltip != Some(*id));
        self.index_tooltip = index_tooltip;
        if let Some(id) = index_menu_opened.or(tooltip_opened) {
            state.look_for_index_files(id);
            ui.ctx().request_repaint();
        }
        if let Some(id) = response.open_colour_model {
            self.colour_model_open = Some(id);
        }
        response
    }
}

/// The header line naming the live MCP endpoint, and how many tool calls it
/// has served.
///
/// Draws nothing when no endpoint is running, which is the usual case. The
/// counter is live so a human can see the agent working, and the endpoint is
/// selectable text because pasting it into a client config is the thing people
/// want to do with it.
#[cfg(feature = "mcp")]
fn show_mcp_header(ui: &mut egui::Ui, state: &AppState) {
    let Some(mcp) = &state.mcp else {
        return;
    };
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("MCP").strong());
        ui.add(egui::Label::new(egui::RichText::new(mcp.endpoint()).monospace()).selectable(true))
            .on_hover_text(
                "An agent can drive this window through this endpoint. Started with --mcp.",
            );
        ui.weak(match mcp.requests {
            1 => "· 1 call".to_string(),
            n => format!("· {n} calls"),
        });
    });
    ui.separator();
}

#[cfg(not(feature = "mcp"))]
fn show_mcp_header(_ui: &mut egui::Ui, _state: &AppState) {}

/// One loaded node as an `Align to ▸` menu entry.
struct AlignTarget {
    id: ReconId,
    label: String,
}

/// What one frame of the tree produced.
struct TreeOutput<'a> {
    response: SceneGraphResponse,
    hits: &'a mut std::collections::HashMap<egui::Id, egui::Rect>,
    align_options: &'a mut AlignOptions,
    /// Every loaded node, including the one being drawn (filtered out where the
    /// menu is built).
    targets: &'a [AlignTarget],
    /// The nodes running background operations lock and the sentence that
    /// refuses an edit of each, empty when nothing locks a node. Read out
    /// before the walk, because the walk holds the scene and `AppState` is one
    /// borrow.
    busy: Vec<(ReconId, String)>,
    /// The camera an open camera model proposal is on, read out before the
    /// walk for the same reason.
    proposal: Option<CameraRef>,
    /// What each node's Index Files rows say, read out before the walk for
    /// the same reason.
    index_files: &'a std::collections::HashMap<ReconId, IndexFilesRows>,
    /// The image menu's view of each node, read out before the walk for the
    /// same reason.
    image_menus: &'a std::collections::HashMap<ReconId, crate::image_menu::ImageMenu>,
    /// The focused item, whose Bench row is drawn selected, read out before
    /// the walk for the same reason.
    focused_item: Option<crate::bench::FocusedItem>,
    /// Where the toggles that write straight into a node record what they did.
    log: &'a mut ActionLog,
    /// The node of a menu that opened on this frame and says something that
    /// goes by the node's index files.
    index_menu_opened: Option<ReconId>,
    /// The node of an Index Files row whose tooltip is up on this frame.
    index_tooltip: Option<ReconId>,
}

impl TreeOutput<'_> {
    /// Why an edit of `id` is refused right now, or `None` --
    /// `AppState::busy_refusal`'s answer, carried in.
    fn busy_refusal(&self, id: ReconId) -> Option<&str> {
        self.busy
            .iter()
            .find(|(busy, _)| *busy == id)
            .map(|(_, why)| why.as_str())
    }

    /// Why an edit of `id` from a menu is greyed right now, or `None`: the
    /// busy refusal, then an open camera model proposal's --
    /// `AppState::edit_refusal`'s answer, carried in.
    fn edit_refusal(&self, id: ReconId) -> Option<&str> {
        self.busy_refusal(id).or_else(|| {
            self.proposal
                .filter(|camera| camera.recon == id)
                .map(|_| crate::camera_model_proposal::PROPOSAL_OPEN_HINT)
        })
    }

    /// Note a menu of `row`, of node `id`, that opens on this frame and goes by
    /// the node's index files.
    fn note_index_menu(&mut self, id: ReconId, row: &egui::Response) {
        if row.clicked_by(egui::PointerButton::Secondary) {
            self.index_menu_opened = Some(id);
        }
    }

    /// Record where a row or toggle landed, and hand the response back through.
    fn hit(&mut self, id: egui::Id, response: egui::Response) -> egui::Response {
        self.mark(id, response.rect);
        response
    }

    /// Record where something the panel *painted* landed. The selection accent
    /// bar is no widget, so it has no response to record — but whether it was
    /// drawn is exactly what a test asking "is this row marked selected?" wants.
    fn mark(&mut self, id: egui::Id, rect: egui::Rect) {
        self.hits.insert(id, rect);
    }

    /// Record a toggle in the tree, and hand its response back through, so a
    /// row stays one statement: draw it, note where it landed, log what it did.
    fn logged(
        &mut self,
        id: egui::Id,
        response: egui::Response,
        text: impl FnOnce() -> String,
    ) -> egui::Response {
        let response = self.hit(id, response);
        // `clicked()` rather than `changed()`: a glyph toggle flips the flag
        // itself and reports no change, being an `egui::Button`.
        if response.clicked() {
            self.log.record(Kind::Scene, text());
        }
        response
    }
}

/// The selection/hover context one node's subtree is drawn against.
struct NodeContext {
    selected: bool,
    /// This node is the soloed one.
    soloed: bool,
    /// Whether the node is actually drawn — its own eye AND the solo override.
    /// The master eye is lit from *this* rather than from `node.visible`, so a
    /// node another node's solo is hiding reads as dark without its own flag
    /// having been touched.
    visible: bool,
    selected_image: Option<ImageRef>,
    /// The selected intrinsics. By the coupling invariant this is `Some`
    /// whenever `selected_image` is, and names that image's camera — so one
    /// highlight rule on the camera rows covers both "the camera you picked"
    /// and "the camera the image you picked was taken through".
    selected_camera: Option<CameraRef>,
    selected_point: Option<PointRef>,
    selected_measurement: Option<MeasurementRef>,
    hovered_image: Option<ImageRef>,
    selection_moved: bool,
}

/// One reconstruction row and, when expanded, its group rows.
fn show_node(ui: &mut egui::Ui, node: &mut SceneNode, ctx: &NodeContext, out: &mut TreeOutput) {
    let state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        row_id(node.id, "node"),
        // Open by default: with one file loaded that is the whole panel, and
        // with a handful it is still the view that answers "what is in here".
        true,
    );
    let header = state.show_header(ui, |ui| {
        show_node_header(ui, node, ctx, out);
    });
    header.body(|ui| {
        show_camera_intrinsics_group(ui, node, ctx, out);
        show_colour_model_row(ui, node, out);
        show_camera_images_group(ui, node, ctx, out);
        show_points_group(ui, node, ctx, out);
        show_measurements_group(ui, node, ctx, out);
        show_bench_groups(ui, node, out);
        show_index_files_group(ui, node, out);
    });
}

/// What one node's Index Files rows say, taken off `AppState` before the tree
/// walk borrows the scene.
///
/// Rows rather than a question asked while drawing, because each file's state
/// is derived when it is opened or built and when a version moves the image
/// set, never per frame (`specs/gui/index-files.md`).
pub(super) struct IndexFilesRows {
    /// The SIFT index's row.
    pub(super) index: IndexFileRow,
    /// The cluster-patches file's row.
    pub(super) patches: IndexFileRow,
    /// What the build entry is called: a first build or a rebuild.
    pub(super) build_label: &'static str,
    /// Why a build cannot start, or `None` when it can.
    pub(super) build_refusal: Option<String>,
    /// What the `.sift` build entry above the build is called: a build, or a
    /// switch of the feature tool and a build.
    pub(super) sift_build_label: &'static str,
    /// What the build does to the node's workspace definition first, which
    /// the entry's hover describes: nothing, a switch from another tool, or a
    /// conversion of a version 1 record.
    pub(super) sift_record_change: crate::sift_files::RecordChange,
    /// Why the `.sift` build cannot start, or `None` when it can.
    pub(super) sift_build_refusal: Option<String>,
    /// Why closing the cluster patches would do nothing, or `None` when they
    /// are open.
    pub(super) close_refusal: Option<String>,
    /// Whether the build is the operation running right now.
    pub(super) building: bool,
}

/// What one of the two file rows says.
pub(super) struct IndexFileRow {
    /// What the row is called.
    name: &'static str,
    /// What the hover calls the file when there is none.
    noun: &'static str,
    /// Which state the file is in.
    state: IndexFileState,
    /// The file, when there is one.
    path: Option<String>,
    /// Why nothing could tell whether there is one.
    look_error: Option<String>,
    /// Where a build would put one, as the words after "A build writes".
    build_writes: String,
    /// What the status text reads when the file is current: its size in the
    /// units that say what it holds.
    current: Option<String>,
    /// The counts line of the hover, when there is a file.
    counts: Option<String>,
    /// The sentence naming the first discrepancy, when it is stale.
    stale_reason: Option<String>,
    /// The sentence a node a build is refused on for want of a `.sfmr` file is
    /// told, which is also what the hover says in place of where a build
    /// writes.
    save_first: Option<String>,
}

impl IndexFilesRows {
    fn of(state: &AppState, id: ReconId) -> Self {
        let save_first = state.index_files_home_refusal(id);
        let index = state.sift_index(id);
        let index_row = IndexFileRow {
            name: "SIFT Index",
            noun: "SIFT index",
            state: state.sift_index_state(id),
            path: index.map(|index| index.path.display().to_string()),
            look_error: state.sift_index_look_error(id),
            // Its name is not said, since it depends on what the `.sift` files
            // hold when the build reads them.
            build_writes: state.node(id).map_or_else(String::new, |node| {
                format!(
                    "one in {}",
                    crate::sift_index::index_directory(node).display()
                )
            }),
            current: index
                .map(|index| format!("{} descriptors", with_thousands(index.feature_count()))),
            counts: index.map(|index| {
                format!(
                    "{} descriptors of {} images",
                    with_thousands(index.feature_count()),
                    with_thousands(index.images)
                )
            }),
            stale_reason: None,
            save_first: save_first.clone(),
        };
        let patches = state.cluster_patches(id);
        let patches_row = IndexFileRow {
            name: "Cluster Patches",
            noun: "cluster-patches",
            state: state.cluster_patches_state(id),
            path: patches.map(|file| file.path.display().to_string()),
            look_error: None,
            build_writes: state
                .cluster_patches_path(id)
                .map_or_else(String::new, |path| path.display().to_string()),
            current: patches.map(|file| format!("{} clusters", with_thousands(file.clusters))),
            counts: patches.map(|file| {
                format!(
                    "{} clusters of {} members over {} images",
                    with_thousands(file.clusters),
                    with_thousands(file.members),
                    with_thousands(file.images)
                )
            }),
            stale_reason: patches.and_then(|file| file.stale_reason().map(str::to_string)),
            save_first,
        };
        let close_refusal = patches
            .is_none()
            .then(|| "No cluster patches file is open beside this reconstruction.".to_string());
        Self {
            index: index_row,
            patches: patches_row,
            build_label: state.index_files_build_label(id),
            build_refusal: state.build_index_files_refusal(id),
            sift_build_label: state.sift_files_build_label(id),
            sift_record_change: state.sift_record_change(id),
            sift_build_refusal: state.build_sift_files_refusal(id),
            close_refusal,
            building: state.building_index_files(id),
        }
    }

    /// What the group row reads to the right of its name: how many of the two
    /// files are current.
    fn status(&self) -> String {
        if self.building {
            return "building...".to_string();
        }
        format!("{} of 2 current", self.current_count())
    }

    fn current_count(&self) -> usize {
        [self.index.state, self.patches.state]
            .iter()
            .filter(|state| **state == IndexFileState::Current)
            .count()
    }

    /// The group row's status is in the warning colour when either file is
    /// stale, dimmed when neither is there, and plain otherwise.
    fn state(&self) -> IndexFileState {
        let states = [self.index.state, self.patches.state];
        if states.contains(&IndexFileState::Stale) {
            IndexFileState::Stale
        } else if states.iter().all(|state| *state == IndexFileState::None) {
            IndexFileState::None
        } else {
            IndexFileState::Current
        }
    }

    /// What hovering the group row says: what the two files are for, and each
    /// one's state.
    fn hover(&self) -> String {
        format!(
            "The files a bench search reads.\nSIFT index: {}\nCluster patches: {}",
            self.index.state.name(),
            self.patches.state.name()
        )
    }
}

impl IndexFileRow {
    /// What the row reads to the right of its name.
    fn status(&self, building: bool) -> String {
        if building {
            return "building...".to_string();
        }
        match (self.state, &self.current) {
            (IndexFileState::Current, Some(current)) => current.clone(),
            (state, _) => state.name().to_string(),
        }
    }

    /// The whole of what hovering the row says.
    ///
    /// The path first, because the one question a row of three words cannot
    /// answer is *which file*. It is the file there is, or, when there is none,
    /// where a build would put one, said in words that do not read as a file
    /// that is there. A look that failed says why instead, and a node a build is
    /// refused on gets the sentence its menu entries are greyed with.
    fn hover(&self) -> String {
        let instead = self.look_error.as_ref().or(self.save_first.as_ref());
        let mut text = match (&self.path, instead) {
            (Some(path), _) => path.clone(),
            (None, Some(instead)) => instead.clone(),
            (None, None) => format!(
                "No {} file is there.\nA build writes {}",
                self.noun, self.build_writes
            ),
        };
        if let Some(counts) = &self.counts {
            text.push('\n');
            text.push_str(counts);
        }
        if let Some(why) = &self.stale_reason {
            text.push('\n');
            text.push_str(why);
        }
        text
    }
}

/// The status text in the colour its state is told apart by: the warning
/// colour when stale, dimmed when there is nothing, plain when current.
fn status_text(ui: &egui::Ui, text: String, state: IndexFileState) -> egui::RichText {
    let status = egui::RichText::new(text).small();
    match state {
        IndexFileState::Stale => status.color(ui.visuals().warn_fg_color),
        IndexFileState::None => status.weak(),
        IndexFileState::Current => status,
    }
}

/// One row of the Index Files group: its whole width one click target with
/// the menu `menu` opens, then its name and its status drawn on top.
///
/// The target is claimed before its contents for the reason the
/// reconstruction row's is: a right-click anywhere along it opens the menu,
/// and an explicit id keeps the popup's identity off a count of what was
/// allocated before it. **The texts are drawn non-interactive**
/// (`selectable(false)`): egui's default gives a bare label
/// `Sense::click_and_drag()` so its text can be dragged out, and being drawn
/// after the row it wins every pointer hit that lands on it, which would leave
/// the name the one part of the row with no menu and no hover.
#[allow(clippy::too_many_arguments)]
fn index_files_row(
    ui: &mut egui::Ui,
    node: ReconId,
    id: egui::Id,
    name: &str,
    status: egui::RichText,
    hover: String,
    out: &mut TreeOutput,
    menu: impl FnOnce(&mut egui::Ui, &mut TreeOutput),
) {
    let available = ui.available_rect_before_wrap();
    let rect = egui::Rect::from_min_size(available.min, egui::vec2(available.width(), ROW_HEIGHT));
    let row = ui.interact(rect, id, egui::Sense::click());
    let row = out.hit(id, row).on_hover_text(hover);
    out.note_index_menu(node, &row);
    if row.is_tooltip_open() {
        out.index_tooltip = Some(node);
    }
    crate::context_menu::on_secondary_click(&row).show(|ui| menu(ui, out));
    ui.add(egui::Label::new(name).selectable(false));
    ui.add(egui::Label::new(status).selectable(false));
}

/// `Index Files   1 of 2 current`, and under it one row per file: the SIFT
/// index and the cluster patches a bench search reads, as rows of the node
/// they belong to.
///
/// Last among the group rows, after Points and after Patches: they are the one
/// part of a node that is *files beside it* rather than something the node
/// holds. No eye, because nothing here is drawn in the viewport, and clicking
/// a row selects nothing. Open by default, so the two states read without a
/// click; the group row's own count says as much when it is folded.
fn show_index_files_group(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let Some(rows) = out.index_files.get(&node.id) else {
        return;
    };
    let id = node.id;
    let state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        row_id(id, "index_files"),
        true,
    );
    let header = state.show_header(ui, |ui| {
        ui.set_height(ROW_HEIGHT);
        // The blank eye column, allocated as Camera Intrinsics allocates it,
        // so this label sits on the same x as the group rows that have an eye.
        ui.allocate_exact_size(egui::vec2(TOGGLE_WIDTH, ROW_HEIGHT), egui::Sense::hover());
        let status = status_text(ui, rows.status(), rows.state());
        index_files_row(
            ui,
            id,
            row_id(id, "index_files_row"),
            "Index Files",
            status,
            rows.hover(),
            out,
            |ui, out| index_files_menu(ui, id, rows, out),
        );
    });
    header.body(|ui| {
        for (row, key) in [
            (&rows.index, "sift_index"),
            (&rows.patches, "cluster_patches"),
        ] {
            ui.horizontal(|ui| {
                ui.set_height(ROW_HEIGHT);
                let status = status_text(ui, row.status(rows.building), row.state);
                index_files_row(
                    ui,
                    id,
                    row_id(id, key),
                    row.name,
                    status,
                    row.hover(),
                    out,
                    |ui, out| match key {
                        "sift_index" => index_files_menu(ui, id, rows, out),
                        _ => cluster_patches_menu(ui, id, rows, out),
                    },
                );
            });
        }
    });
}

/// What hovering a reconstruction row says: the `.sfmr` it came from, spelled
/// in full.
///
/// A node that came from no file says so in the vocabulary the `File > Save`
/// item's own refusal uses (`specs/gui/saving.md`), rather than naming a path
/// it does not have.
fn node_hover(node: &SceneNode) -> String {
    match &node.path {
        Some(path) => path.display().to_string(),
        None => "This reconstruction came from no file.".to_string(),
    }
}

/// `[👁] [S] [🖱] ▪ label   1.2M pts · 243 imgs · 2 cams` — the reconstruction
/// row's content, drawn to the right of the collapsing triangle.
///
/// Everything past the three toggles is a single click target spanning the row:
/// select, zoom-to-fit and the context menu all hang off it, so none of them
/// depends on the user finding the name's own few pixels.
fn show_node_header(
    ui: &mut egui::Ui,
    node: &mut SceneNode,
    ctx: &NodeContext,
    out: &mut TreeOutput,
) {
    ui.set_height(ROW_HEIGHT);
    let id = node.id;
    let eye = eye_toggle(
        ui,
        row_id(id, "node_eye"),
        &mut node.visible,
        Some(ctx.visible),
        "Show reconstruction",
        "Show this reconstruction",
    );
    let visible = node.visible;
    out.logged(row_id(id, "node_eye"), eye, || {
        visibility_text(&node.label, Layer::Node, visible)
    });

    // Solo lives on the row rather than in the context menu (the spec left that
    // open): it is a *transient* view mode used over and over while comparing —
    // solo A, look, solo B, look, off — and a menu would cost two clicks and a
    // popup over the viewport every time. Tint, set once per node, stays in the
    // menu. Painted lit only on the soloed node, so the row is also where you
    // read *which* node is soloed.
    //
    // The flip lands in a throwaway local: solo is app state, not node state,
    // so what counts is the request in the response — `dock.rs` applies it, and
    // `ctx.soloed` is what the glyph is drawn from next frame.
    let mut soloed = ctx.soloed;
    let solo = glyph_toggle(
        ui,
        row_id(id, "node_solo"),
        &mut soloed,
        None,
        SOLO_GLYPH,
        "Solo",
        "Solo: draw only this reconstruction. Click again to show them all — \
         the other nodes' eyes are left exactly as you set them.",
    );
    if out.hit(row_id(id, "node_solo"), solo).clicked() {
        out.response.toggle_solo = Some(id);
    }

    let cursor = glyph_toggle(
        ui,
        row_id(id, "node_cursor"),
        &mut node.interactive,
        None,
        CURSOR_GLYPH,
        "Interactive",
        "Let hover and clicks in the 3D viewport reach this reconstruction",
    );
    let interactive = node.interactive;
    out.logged(row_id(id, "node_cursor"), cursor, || {
        interactive_text(&node.label, interactive)
    });

    // Everything from here to the right edge is one target, claimed *before*
    // its contents are drawn: a tree row should answer a click anywhere along
    // it — on the name, in the gap, on the counts — the way any outliner does,
    // and hunting for the few pixels the name happens to occupy is how the
    // context menu came to look like it did not exist.
    //
    // Under an explicit id, not the auto-generated one a bare widget would
    // carry. egui keys a popup's open state on `response.id`, and an auto id is
    // a count of what was allocated before it in this `Ui` — so anything that
    // changed the row's contents would move the menu's identity out from under
    // it. The contents below are all hover-only, so none of them competes with
    // this rect for the click; the toggles above sit outside it.
    let available = ui.available_rect_before_wrap();
    let row_rect =
        egui::Rect::from_min_size(available.min, egui::vec2(available.width(), ROW_HEIGHT));
    let row = ui.interact(
        row_rect,
        row_id(node.id, "node_label"),
        egui::Sense::click(),
    );
    // The file the node is attached to, on the target that spans the row, so it
    // comes up over the name as well as over the gap. The label says the stem
    // and the window title says the file name, and neither says which directory
    // -- which is the question that arises the moment two runs of one capture
    // are loaded together.
    let row = out
        .hit(row_id(node.id, "node_label"), row)
        .on_hover_text(node_hover(node));
    if row.clicked() {
        out.response.select_recon = Some(node.id);
        out.response.click = Click::now(ui);
    }
    // A Ctrl double-click is two Ctrl-clicks, and frames nothing (G1).
    if row.double_clicked() && !Click::now(ui).toggles() {
        out.response.zoom_to_node = Some(node.id);
    }
    out.note_index_menu(node.id, &row);
    // Built with an explicit `close_behavior` for the sake of one setting:
    // egui's default menu closes on *any* click inside it, which would tear the
    // whole menu down the moment the user set one of the two `Align to` radio
    // buttons. `CloseOnClickOutside` leaves closing to the explicit
    // `ui.close()` on each item that actually does something.
    crate::context_menu::on_secondary_click(&row)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            // The viewer's longest menu, taller than a window at its minimum
            // height, so it scrolls where it does not fit.
            crate::context_menu::scroll_to_fit(ui, |ui| node_context_menu(ui, node, out));
        });

    // Reserved whether or not it is painted, so the name does not jump sideways
    // as the selection moves and so every id downstream of it holds still.
    let (bar, _) = ui.allocate_exact_size(
        egui::vec2(SELECTED_BAR_WIDTH, ROW_HEIGHT),
        egui::Sense::hover(),
    );
    if ctx.selected {
        ui.painter()
            .rect_filled(bar, 1.0, ui.visuals().selection.bg_fill);
        out.mark(row_id(node.id, "node_selected_bar"), bar);
    }

    // The tint swatch: a tinted node has to be identifiable in the tree as well
    // as in the viewport, or the only way to find out which node is the orange
    // one is to hide the others. Painted rather than a widget, like the accent
    // bar — it answers nothing, and a widget here would compete with the
    // row-wide target for the click. Its space is reserved on every row for the
    // same reason the bar's is.
    let (swatch, _) =
        ui.allocate_exact_size(egui::vec2(SWATCH_SIZE, ROW_HEIGHT), egui::Sense::hover());
    if let Some([r, g, b]) = node.tint.rgb() {
        let square =
            egui::Rect::from_center_size(swatch.center(), egui::vec2(SWATCH_SIZE, SWATCH_SIZE));
        ui.painter()
            .rect_filled(square, 2.0, egui::Color32::from_rgb(r, g, b));
        out.mark(row_id(node.id, "node_tint_swatch"), square);
    }

    // A leading `*` while the node is not at the version its file holds -- the
    // same marker the window title carries, on the row that names the node it
    // is about, which is the one that matters when several are loaded.
    let mut label = egui::RichText::new(if node.is_dirty() {
        format!("*{}", node.label)
    } else {
        node.label.clone()
    });
    if ctx.selected {
        label = label.strong();
    }
    // `selectable(false)` on both texts, and it is load-bearing rather than
    // cosmetic: egui's default `selectable_labels` gives a bare label
    // `Sense::click_and_drag()` so its text can be dragged out, and being drawn
    // *after* the row it would win every pointer hit that landed on a glyph.
    // That is how the name — the one part of the row a user actually aims at —
    // came to be the one part that answered nothing.
    ui.add(egui::Label::new(label).selectable(false));

    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        let counts = counts_text(ui, node);
        ui.add(egui::Label::new(egui::RichText::new(counts).weak().small()).selectable(false));
    });
}

/// The entry on either bench group's header that takes every item off the
/// bench ([`crate::state::AppState::clear_bench`]).
pub(crate) const CLEAR_THE_BENCH_LABEL: &str = "Clear the Bench";

/// The bench, as three groups: `[▸] Bench Points (2)`, `[▸] Bench Clusters (1)`
/// and `[▸] Bench Measurements (1)`.
///
/// Tracks are split by stage because the stages are two different things -- a
/// track-stage item stands at a position and a cluster-stage one is a set of
/// image patches with no geometry behind them (`specs/gui/bench.md`) -- and one
/// mixed list said which only in a row's hover text. An item that is taken up
/// or down moves between the two. Measurements are a third kind of item and
/// have a group of their own.
///
/// A group with nothing in it is not drawn, which is what the one bench group
/// did when the bench was empty. The three are one bench all the same: the
/// focused item is drawn selected in whichever group holds it.
fn show_bench_groups(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    show_bench_stage_group(ui, node, out, BenchGroup::Points);
    show_bench_stage_group(ui, node, out, BenchGroup::Clusters);
    show_bench_stage_group(ui, node, out, BenchGroup::Measurements);
}

/// One of the Scene tree's Bench groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchGroup {
    /// Track-stage tracks.
    Points,
    /// Cluster-stage tracks.
    Clusters,
    /// Measurements.
    Measurements,
}

impl BenchGroup {
    /// The group's title.
    fn title(self) -> &'static str {
        match self {
            BenchGroup::Points => "Bench Points",
            BenchGroup::Clusters => "Bench Clusters",
            BenchGroup::Measurements => "Bench Measurements",
        }
    }

    /// The key its rows' ids are made from.
    fn key(self) -> &'static str {
        match self {
            BenchGroup::Points => "bench_points",
            BenchGroup::Clusters => "bench_clusters",
            BenchGroup::Measurements => "bench_measurements",
        }
    }

    /// Whether `item` is drawn in this group.
    fn holds(self, item: &BenchItem) -> bool {
        match (self, item) {
            (BenchGroup::Points, BenchItem::Track(track)) => track.stage_kind() == StageKind::Track,
            (BenchGroup::Clusters, BenchItem::Track(track)) => {
                track.stage_kind() == StageKind::Cluster
            }
            (BenchGroup::Measurements, BenchItem::Measurement(_)) => true,
            _ => false,
        }
    }
}

/// A Bench row's text and its hover text.
fn bench_row_text(node: &SceneNode, entry: &BenchEntry) -> (String, String) {
    match &entry.item {
        BenchItem::Track(track) => {
            let (kept, out_count) = track.verdict_counts();
            (
                format!("{}  {kept} in", entry.label),
                format!(
                    "{} · the {} stage · {kept} in, {out_count} out",
                    entry.label,
                    track.stage_kind()
                ),
            )
        }
        BenchItem::Measurement(measurement) => {
            let endpoints = measurement
                .as_distance()
                .map(|d| d.endpoints)
                .unwrap_or([None, None]);
            let images: Vec<String> = endpoints
                .iter()
                .zip(["A", "B"])
                .map(|(endpoint, side)| match endpoint {
                    Some(e) => format!(
                        "endpoint {side} in {}",
                        crate::measurements::image_name(node.recon(), e.image)
                    ),
                    None => format!("endpoint {side} not placed"),
                })
                .collect();
            (
                entry.label.clone(),
                format!("{} · {}", entry.label, images.join(", ")),
            )
        }
    }
}

/// One of the bench groups: the items it holds, in the bench's own order, the
/// focused one marked.
///
/// No eye: nothing on the bench is drawn from this row, and an item is not part
/// of the reconstruction. The groups are here because the tree is where a
/// node's parts are listed, and they are per node because an item names that
/// node's images and poses (`specs/gui/bench.md`).
///
/// A click on a row selects the node it is under and does nothing to the
/// bench, the way a click on the node's own row selects it; a double-click
/// focuses the item and raises the panel that edits it on it, Track View for a
/// track and Measurement View for a measurement, and a secondary click offers
/// *Discard*. A secondary click on the group's own header offers *Clear the
/// Bench*, which takes off every item of every group, since they are one
/// bench. An item is named by its **position on the bench**, which is the
/// position it holds in the whole list rather than in the group it is drawn
/// under, so every group's rows reach the same item.
fn show_bench_stage_group(
    ui: &mut egui::Ui,
    node: &SceneNode,
    out: &mut TreeOutput,
    group: BenchGroup,
) {
    let key = group.key();
    let bench = node.history.current_bench();
    let items: Vec<(usize, &BenchEntry)> = bench
        .entries()
        .iter()
        .enumerate()
        .filter(|(_, entry)| group.holds(&entry.item))
        .collect();
    if items.is_empty() {
        return;
    }
    let id = node.id;
    let focused = out
        .focused_item
        .filter(|focused| focused.node == id)
        .map(|focused| focused.item);
    let state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        row_id(id, key),
        true,
    );
    let title = group.title();
    let header = state.show_header(ui, |ui| {
        ui.set_height(ROW_HEIGHT);
        let title = ui.add(
            egui::Label::new(format!("{title} ({})", items.len()))
                .selectable(false)
                .sense(egui::Sense::click()),
        );
        let title = out.hit(row_id(id, &format!("{key}_header")), title);
        crate::context_menu::on_secondary_click(&title).show(|ui| {
            let clear = ui.button(CLEAR_THE_BENCH_LABEL);
            if out
                .hit(row_id(id, &format!("{key}_clear")), clear)
                .clicked()
            {
                out.response.clear_bench = Some(id);
                ui.close();
            }
        });
    });
    header.body(|ui| {
        for (position, entry) in items {
            let selected = focused == Some(entry.id);
            let (text, hover) = bench_row_text(node, entry);
            let row = ui
                .push_id(("bench_item", entry.label.as_str()), |ui| {
                    ui.add(egui::Button::selectable(selected, text))
                })
                .inner
                .on_hover_text(hover);
            let row = out.hit(row_id(id, &format!("bench_item_{}", entry.label)), row);
            if row.clicked() {
                out.response.click_bench_item = Some((id, position));
                out.response.click = Click::now(ui);
            }
            if row.double_clicked() && !Click::now(ui).toggles() {
                out.response.edit_bench_item = Some((id, position));
            }
            crate::context_menu::on_secondary_click(&row).show(|ui| {
                let discard = ui.button("Discard");
                let key = format!("bench_discard_{}", entry.label);
                if out.hit(row_id(id, &key), discard).clicked() {
                    out.response.discard_bench_item = Some((id, position));
                    ui.close();
                }
            });
        }
    });
}

/// `[▸] [👁] Points (1,204,551 · 12 at ∞) [∞]`, then the line
/// `Style [Dots|Patches]` directly under it, then, expanded, the selection
/// row. The point style selector is drawn only on a node that carries patch
/// data, the one kind of node on which the two styles draw differently.
///
/// Built from `CollapsingState`'s parts rather than `show_header(..).body(..)`
/// so the selector line sits between the header and the body: it is a control
/// of the Points row, not one more row of the selection list.
fn show_points_group(
    ui: &mut egui::Ui,
    node: &mut SceneNode,
    ctx: &NodeContext,
    out: &mut TreeOutput,
) {
    let at_infinity = node.infinity_point_count();
    let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        row_id(node.id, "points"),
        false,
    );
    let id = node.id;
    let header = ui.horizontal(|ui| {
        // As `CollapsingState::show_header` lays its toggle out: the button
        // takes the full indent width.
        let spacing = ui.spacing().item_spacing;
        ui.spacing_mut().item_spacing.x = 0.0;
        state.show_toggle_button(ui, egui::collapsing_header::paint_default_icon);
        ui.spacing_mut().item_spacing = spacing;
        ui.set_height(ROW_HEIGHT);
        let eye = eye_toggle(
            ui,
            row_id(id, "points_eye"),
            &mut node.show_points,
            None,
            "Show points",
            "Show this node's 3D points",
        );
        let shown = node.show_points;
        out.logged(row_id(id, "points_eye"), eye, || {
            visibility_text(&node.label, Layer::Points, shown)
        });
        // The ∞ toggle sits at the row's visible right edge and the label takes
        // what is left, dropping its counts rather than the word: a wider row
        // elsewhere in the tree widens the layout past the panel, and an edge
        // taken from the layout alone would put the toggle out of sight.
        let row = ui.available_rect_before_wrap();
        let right = row.right().min(ui.clip_rect().right()).max(row.left());
        let row = egui::Rect::from_min_max(row.min, egui::pos2(right, row.bottom()));
        let layout = egui::Layout::right_to_left(egui::Align::Center);
        ui.scope_builder(egui::UiBuilder::new().max_rect(row).layout(layout), |ui| {
            if at_infinity > 0 {
                let infinity = glyph_toggle(
                    ui,
                    row_id(id, "points_infinity"),
                    &mut node.show_points_at_infinity,
                    None,
                    INFINITY_GLYPH,
                    "Show points at infinity",
                    "Draw this node's w = 0 points — directions with no parallax",
                );
                let shown = node.show_points_at_infinity;
                out.logged(row_id(id, "points_infinity"), infinity, || {
                    visibility_text(&node.label, Layer::PointsAtInfinity, shown)
                });
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let label = points_label_text(ui, node.point_count(), at_infinity);
                let label = ui.add(egui::Label::new(label).selectable(false));
                out.mark(row_id(id, "points_label"), label.rect);
            });
        });
    });
    // The point style selector, on its own line directly under the Points
    // row: the row and the word buttons do not fit one line of the panel's
    // default width without eliding the word "Points" away. The line's items
    // sit closer and its buttons are narrower than the panel's usual spacing
    // and padding, so its three buttons fit that width whole.
    if node.has_patch_data() {
        ui.indent(row_id(id, "point_style"), |ui| {
            ui.horizontal(|ui| {
                ui.set_height(ROW_HEIGHT);
                ui.spacing_mut().item_spacing.x = STYLE_LINE_SPACING;
                ui.spacing_mut().button_padding.x = STYLE_LINE_BUTTON_PADDING;
                ui.add(egui::Label::new(egui::RichText::new("Style").weak()).selectable(false));
                let before = node.point_style;
                for (style, response) in point_style_selector(ui, &mut node.point_style) {
                    out.hit(point_style_row_id(id, style), response);
                }
                if node.point_style != before {
                    out.log
                        .record(Kind::Scene, point_style_text(&node.label, node.point_style));
                }
            });
        });
    }
    state.show_body_indented(&header.response, ui, |ui| {
        // No `hovered:` row beside this one: the point hover comes from
        // another panel, and the tree clears it as the pointer enters (G6 in
        // `interaction-rules.md`), so such a row would vanish before the
        // pointer could reach it.
        let Some(point) = ctx.selected_point.filter(|p| p.recon == id) else {
            // Deliberately not a listing: see the module docs.
            ui.weak("No point selected");
            return;
        };
        let row = ui.add(egui::Button::selectable(
            true,
            format!("selected: {}", point_id(node, point.index())),
        ));
        let row = out.hit(row_id(id, "point_selected"), row);
        if row.clicked() {
            out.response.select_point = Some(point);
            out.response.click = Click::now(ui);
        }
        // A Ctrl double-click is two Ctrl-clicks, and opens nothing (G1).
        if row.double_clicked() && !Click::now(ui).toggles() {
            out.response.open_point = Some(point);
        }
    });
}

/// `Points (1,204,551 · 12 at ∞)`, cut to the width left of the row: the
/// points-at-infinity count goes first (the ∞ toggle beside it already says
/// there are some), then the point count. The word itself always stays, so the
/// row says what it is.
fn points_label_text(ui: &egui::Ui, points: usize, at_infinity: usize) -> String {
    let count = with_thousands(points);
    let available = ui.available_width();
    let font = egui::TextStyle::Body.resolve(ui.style());
    let fits = |text: &str| {
        let galley =
            ui.painter()
                .layout_no_wrap(text.to_owned(), font.clone(), egui::Color32::PLACEHOLDER);
        galley.size().x <= available
    };
    let candidates = [
        (at_infinity > 0)
            .then(|| format!("Points ({count} · {} at ∞)", with_thousands(at_infinity))),
        Some(format!("Points ({count})")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|text| fits(text))
        .unwrap_or_else(|| "Points".to_string())
}

#[cfg(test)]
pub(crate) mod tests;
