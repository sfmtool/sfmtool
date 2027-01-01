// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Image detail panel — full-resolution image display for the selected camera,
//! with SIFT feature overlays and heatmap visualization modes.
//!
//! [`ImageDetail::show`] orchestrates the panel each frame; the heavier pieces
//! live in sibling modules:
//! - [`input`] — drag/scroll/pinch/keyboard/gesture view manipulation.
//! - [`overlay`] — the feature-overlay draw modes, hit-testing, and tooltip.
//! - [`mod@intrinsics`] — the intrinsics overlay layer, drawn independently of
//!   the feature mode and composing with whichever one is active; while a
//!   camera model proposal is open on the image's camera, its change field
//!   and observation layer.
//! - [`mod@bench_track`]: the bench layer, the focused editable track drawn
//!   over everything else in the bench's own colours.
//! - [`mod@measurements`] and [`mod@edges`]: the measurements and the edges,
//!   drawn over the bench layer.
//! - [`mod@view`] -- what the pan and the zoom mean, as a pure function over the
//!   frame's geometry, so the row-click reveal and the wire's
//!   `set_image_detail_view` are one computation.

mod bench_track;
mod edges;
mod input;
mod intrinsics;
mod measurements;
mod new_vertex;
mod overlay;
mod photograph_tiles;
#[cfg(test)]
mod tests;
mod view;

pub(crate) use edges::draw_along_edge;
pub(crate) use intrinsics::{
    show_intrinsics_controls, CameraLayer, ChangeLayer, ImageIntrinsicsKey, LayerModel,
};
pub(crate) use new_vertex::NewVertexTool;
pub(crate) use overlay::{BenchMenu, START_CLUSTER_LABEL};
pub(crate) use photograph_tiles::DrawnTiles;
#[cfg(feature = "mcp")]
pub(crate) use view::look_at;
pub(crate) use view::{Look, ViewGeometry};

use crate::camera_model_proposal::{CameraModelProposal, ObservationReprojection};
use crate::click::Click;
use crate::document::VersionSerial;
use crate::platform::{GestureEvent, ScrollInput};
use crate::scene::{ImageRef, PointRef, ReconId};
use crate::state::edits::PointGesture;
use crate::state::{
    CachedSiftFeatures, DisplayLayout, FeatureDisplaySettings, IntrinsicsDisplaySettings,
    OverlayMode, PhotographSource, BUILDING_MIPMAP_LABEL,
};
use sfmtool_core::camera::CameraIntrinsics;
use sfmtool_core::spatial::PointCloud2;
use sfmtool_core::EditedReconstruction;
use std::collections::HashMap;

use intrinsics::View;

/// What the panel says in place of a photograph whose layout is still being
/// read.
pub(crate) const DECODING_LABEL: &str = "Loading image…";

/// What the panel says in place of a photograph that could not be read.
pub(crate) const UNREADABLE_LABEL: &str = "Failed to load image";

/// What the panel says in place of a photograph its workspace file refuses
/// (the file cannot be read, or its `mipmap_options` is invalid), above the
/// file's error, which names the file and the key.
pub(crate) const WORKSPACE_FILE_ERROR_LABEL: &str = "Workspace file error:";

/// A spinner over [`BUILDING_MIPMAP_LABEL`], centred in what is left of the
/// panel. The spinner asks for the frames it turns in, so the panel repaints
/// while it waits; the run of *Build mipmaps* that makes the mipmap ends
/// with a repaint too.
fn show_building_mipmap(ui: &mut egui::Ui) {
    let height = ui.available_height();
    ui.vertical_centered(|ui| {
        let content = ui.spacing().interact_size.y * 2.0 + ui.spacing().item_spacing.y;
        ui.add_space(((height - content) / 2.0).max(0.0));
        ui.spinner();
        ui.label(BUILDING_MIPMAP_LABEL);
    });
}

/// [`WORKSPACE_FILE_ERROR_LABEL`] over `error`, the workspace file's error
/// that names the file and the key, centred in what is left of the panel
/// and wrapped to its width, in place of a photograph the workspace file
/// refuses. Nothing repaints: the panel draws it again when another frame
/// comes.
fn show_workspace_file_error(
    ui: &mut egui::Ui,
    error: &sfmtool_core::workspace::WorkspaceConfigError,
) {
    let height = ui.available_height();
    ui.vertical_centered(|ui| {
        let line = ui.spacing().interact_size.y;
        ui.add_space(((height - 3.0 * line) / 2.0).max(0.0));
        ui.label(egui::RichText::new(WORKSPACE_FILE_ERROR_LABEL).strong());
        ui.label(error.to_string());
    });
}

/// A spinner and [`BUILDING_MIPMAP_LABEL`] painted at the middle of
/// `panel_rect` with `painter`, on a backing that keeps them legible over
/// the coarsest level drawn beneath. Painted rather than laid out as
/// widgets, so nothing over the picture takes the pointer from it. The
/// spinner asks for the frames it turns in, as [`show_building_mipmap`]'s
/// does.
fn paint_building_mipmap(ui: &egui::Ui, painter: &egui::Painter, panel_rect: egui::Rect) {
    let size = ui.spacing().interact_size.y;
    let gap = ui.spacing().item_spacing.y;
    let text = painter.layout_no_wrap(
        BUILDING_MIPMAP_LABEL.to_string(),
        egui::TextStyle::Body.resolve(ui.style()),
        ui.visuals().text_color(),
    );
    let content = egui::vec2(text.size().x.max(size), size + gap + text.size().y);
    let backing = egui::Rect::from_center_size(panel_rect.center(), content)
        .expand(ui.spacing().window_margin.leftf());
    painter.rect_filled(
        backing,
        ui.visuals().window_corner_radius,
        ui.visuals().window_fill.gamma_multiply(0.85),
    );
    let top = panel_rect.center().y - content.y / 2.0;
    let spinner = egui::Rect::from_center_size(
        egui::pos2(panel_rect.center().x, top + size / 2.0),
        egui::vec2(size, size),
    );
    egui::Spinner::new().paint_at(ui, spinner);
    let at = egui::pos2(
        panel_rect.center().x - text.size().x / 2.0,
        top + size + gap,
    );
    painter.galley(at, text, ui.visuals().text_color());
}

/// The least the zoom limit is, relative to the fit: 32× is pixel-level
/// inspection for a photograph that fits the panel at a quarter of its size or
/// larger. See [`view::zoom_limit`].
pub(crate) const ZOOM_LIMIT_FLOOR: f32 = 32.0;
/// Panel points one source pixel can always be enlarged to, however large the
/// photograph: what raises the zoom limit above [`ZOOM_LIMIT_FLOOR`] for one
/// that fits at less than a quarter of its size. See [`view::zoom_limit`].
pub(crate) const PIXEL_ZOOM: f32 = 8.0;
/// Minimum overlap in pixels between image and panel when panning.
const PAN_MARGIN: f32 = 50.0;
/// How far in from the panel's edge a revealed pixel still counts as out of
/// view, as a fraction of the panel's size per axis. See
/// [`view::Look::Reveal`].
const REVEAL_MARGIN: f32 = 0.05;

/// Where the features of the image a frame draws come from.
#[derive(Clone, Copy)]
enum FeatureSource<'a> {
    /// The image's `.sift` file.
    Sift(&'a CachedSiftFeatures),
    /// The reconstruction's inline keypoints: it is an `embedded_patches` one,
    /// or the image's `.sift` file is missing, unreadable or not the one the
    /// reconstruction was built from.
    Inline,
    /// Not looked up on this frame: the image is the previous one, kept while
    /// the selected one loads, and the features the panel was handed are the
    /// selected one's. An overlay already built stays, whatever it was built
    /// from; one that has to be built takes the inline keypoints, and is built
    /// again from the `.sift` file, if there is one, once the image is the
    /// selected one.
    NotLookedUp,
}

impl FeatureSource<'_> {
    /// Whether `overlay` was built from this source.
    fn built(&self, overlay: &FeatureOverlayState) -> bool {
        match self {
            FeatureSource::Sift(_) => overlay.from_sift,
            FeatureSource::Inline => !overlay.from_sift,
            FeatureSource::NotLookedUp => true,
        }
    }
}

/// Prepared feature overlay state for the current image in the detail panel.
struct FeatureOverlayState {
    /// The image this overlay was built for. A ref, so a file replacement that
    /// leaves the same index selected still invalidates it.
    image: ImageRef,
    /// The node version this overlay was built for. A point edit leaves the
    /// image set alone, so nothing here is keyed by an index that moved, but
    /// it does change which points are live, and the overlay is a statement
    /// about the live ones: the features it draws, and the point each one
    /// selects. Serials are minted once and never reused, so a new version and
    /// a cursor move back onto an old one both arrive here as a different
    /// value.
    version: VersionSerial,
    /// Whether the features are the image's `.sift` file's rather than the
    /// reconstruction's inline keypoints. A file that appears, or is put back,
    /// changes nothing else here.
    from_sift: bool,
    overlay_mode: OverlayMode,
    tracked_only: bool,
    max_features: Option<usize>,
    min_feature_size: Option<f32>,
    max_feature_size: Option<f32>,
    features: Vec<DisplayFeature>,
    tree: PointCloud2<f32>,
}

/// Which image a frame of the panel draws. See [`ImageDetail::what_to_show`].
enum Shown {
    /// The selected image.
    Requested,
    /// The image shown before, while the selected one's first tiles load.
    Previous(ImageRef),
    /// The selected image's coarsest level, which the build of its mipmap
    /// has published, under the spinner, while the photograph is `Building`.
    Coarsest,
    /// Nothing yet: the panel says the image is loading.
    Nothing,
}

/// Image detail panel state.
pub(crate) struct ImageDetail {
    /// The photograph tiles uploaded for the images shown, and the layout of
    /// the one shown last.
    tiles: photograph_tiles::PhotographTiles,
    /// Prepared feature overlay for the current image.
    feature_overlay: Option<FeatureOverlayState>,
    /// The intrinsics layer's products, keyed by the image intrinsics they
    /// were drawn through ([`ImageIntrinsicsKey`]: the camera and the image's
    /// intrinsic adjustment) and the model they were computed from: the
    /// current camera, or an open camera model proposal's proposed camera by
    /// its generation, so the one is never served for the other.
    ///
    /// Bounded by the number of distinct cameras across the loaded nodes, plus
    /// one entry per image with a non-zero adjustment that has been shown, and
    /// the same again for the open proposal, so there is no eviction beyond
    /// [`ImageDetail::forget_recon`] and the replacement of an older
    /// proposal's entries.
    intrinsics: HashMap<(ImageIntrinsicsKey, LayerModel), CameraLayer>,
    /// The **Change to proposed** field of the proposal last drawn, by the
    /// image intrinsics it was drawn through, the proposal's generation and the
    /// grid density.
    change_layer: Option<(ImageIntrinsicsKey, u64, usize, ChangeLayer)>,
    /// The observation layer of the image last drawn under a proposal, by the
    /// image and the proposal's generation.
    observation_layer: Option<(ImageRef, u64, Vec<ObservationReprojection>)>,
    /// The pixel the context menu was last opened at, in source-image
    /// coordinates, for the entries that act at it.
    ///
    /// The menu's entries are laid out on later frames, by which time the
    /// pointer has moved off the place the user named, so what an entry reads
    /// is what the opening frame recorded. The bench entries carry it back out
    /// in their own response fields.
    menu_pixel: Option<[f32; 2]>,
    /// The vertex of the focused edge item whose mark the context menu was
    /// last opened on, for *Remove Vertex* and *Move Vertex to This Image*, kept
    /// for the reason `menu_pixel` is.
    menu_vertex: Option<crate::measurement_marks::VertexTarget>,
    /// Offset of image center from panel center, in panel pixels.
    pan: egui::Vec2,
    /// Zoom level. 1.0 = fit image to panel. >1.0 = zoomed in.
    zoom: f32,
    /// The highest `zoom` the frame being drawn allows, from its fit
    /// ([`view::zoom_limit`]). Set before the frame's input runs.
    zoom_limit: f32,
    /// Displayed image extent that the current [`ImageDetail::pan`] was
    /// measured against, from the last frame that drew one. `None` until a
    /// frame has drawn, and again after a view reset. See
    /// [`ImageDetail::rescale_view`].
    last_display_size: Option<egui::Vec2>,
    /// A look asked for an image while the panel still drew the one before it
    /// (or nothing), applied on the frame that first draws that image.
    held_look: Option<(ImageRef, Look)>,
    /// The bench layer's handle the pointer has hold of, while it has one.
    ///
    /// Held on the panel rather than derived each frame because a drag is a
    /// gesture and not a state of the pointer: what is being dragged was
    /// decided when the button went down, and the pointer wanders off the
    /// handle the moment it starts moving.
    bench_drag: Option<bench_track::Drag>,
    /// Whether the view is following a drag, set on the first frame a drag
    /// pans or zooms it and cleared once no button is down.
    ///
    /// The view waits for egui to rule a click out before it moves, so the
    /// frame that starts the drag applies all the motion since the press, not
    /// that frame's alone, and what was grabbed is back under the pointer.
    view_dragging: bool,
    /// What a gesture on a feature asked of the app, drained by `app.rs` after
    /// the frame.
    ///
    /// Held here rather than carried out in the panel's response because it
    /// ends in a layout operation: Edit on Bench raises Track View, and the
    /// frame swaps the dock out of the state while a tab body draws. See
    /// [`ImageDetail::take_point_gesture`].
    point_gesture: Option<PointGesture>,
    /// The point a double-click on a tracked feature named, for `app.rs` to
    /// move the 3D viewport's orbit target onto after the frame. The `Edit on
    /// Bench` entry does not set it: only the double-click moves the viewport,
    /// as in the viewport itself. See [`ImageDetail::take_target_point`].
    target_point: Option<PointRef>,
    /// *Start cluster on the bench here*, at the image and pixel the menu was
    /// opened on, drained by `app.rs` after the frame for the same reason: it
    /// raises Track View on the cluster. See [`ImageDetail::take_cluster_start`].
    cluster_start: Option<(ImageRef, [f32; 2])>,
    /// *New Measurement from Here*, at the image and pixel the menu was opened
    /// on, drained by `app.rs` after the frame for the same reason: it raises
    /// Annotation View on the new item. See
    /// [`ImageDetail::take_measurement_start`].
    measurement_start: Option<(ImageRef, [f32; 2])>,
    /// The last frame's *New Edge from Here*, waiting for
    /// [`ImageDetail::take_edge_start`].
    edge_start: Option<(ImageRef, [f32; 2])>,
    /// The measurements this panel draws, brought up to date by the dock each
    /// frame with the toolbar's *Show all measurements* and built again only
    /// when what they are built from changes ([`crate::measurement_marks`]).
    pub(crate) measurements: crate::measurement_marks::MeasurementLayerCache,
    /// The edges this panel draws, brought up to date by the dock each frame
    /// with the toolbar's *Show all edges* and built again only when what they
    /// are built from changes ([`mod@edges`]).
    pub(crate) edges: edges::EdgeLayerCache,
    /// A press a measurement's mark or line, an edge's or the off-screen
    /// indicator holds, from the press until the button comes up, for the
    /// reason [`ImageDetail::bench_drag`] is held.
    measurement_press: Option<crate::measurement_marks::Press>,
    /// The photograph this panel drew last and the frame it drew it in, which
    /// [`ImageDetail::measurement_press`] is carried on from.
    last_drawn: Option<measurements::DrawnPhotograph>,
    /// What the pointer is over among the measurements and the edges, for
    /// the hover text.
    measurement_hover: Option<crate::measurement_marks::Target>,
    /// What a right-click where the pointer is opens the menu on:
    /// `measurement_hover`, or, while that is the vertex *Add vertices* would
    /// add, what is drawn under it.
    menu_target: Option<crate::measurement_marks::Target>,
    /// What a press adds a vertex to and how, while *Add vertices* is on, read
    /// by the dock each frame.
    pub(crate) new_vertex: Option<NewVertexTool>,
}

/// A feature to draw on the image detail panel.
struct DisplayFeature {
    /// Feature position in image pixel coordinates (x, y).
    position: [f32; 2],
    /// 2x2 affine shape matrix [[a11, a12], [a21, a22]].
    affine_shape: [[f32; 2]; 2],
    /// The 3D point index this feature maps to, or `u32::MAX` if untracked.
    point_index: u32,
    /// Max pairwise angle (degrees) between observing rays for this feature's
    /// 3D point — the track's widest triangulation baseline. NaN for untracked
    /// features or when not populated.
    max_track_angle_deg: f32,
    /// Inverse-depth z-score (`depth / σ_depth`) of this feature's 3D point.
    /// NaN for untracked / infinity points or when not populated.
    inverse_depth_z: f32,
    /// Condition number of this feature's 3D point's triangulation normal
    /// matrix. NaN for untracked / infinity points or when not populated.
    condition_number: f32,
}

impl DisplayFeature {
    fn is_tracked(&self) -> bool {
        self.point_index != u32::MAX
    }
}

/// Sentinel value for untracked features.
const UNTRACKED: u32 = u32::MAX;

/// Response from the image detail panel.
///
/// Point indices are local to the reconstruction the panel was shown with;
/// `dock.rs` pairs them back into [`crate::scene::PointRef`]s.
pub(crate) struct ImageDetailResponse {
    /// If Some, the user clicked a feature — select this 3D point.
    pub(crate) select_point: Option<usize>,
    /// A click landed where it selects nothing: empty photograph, a keypoint
    /// the solve matched to no point, or the panel around the photograph, and
    /// on no bench handle or mark and no measurement. The dock clears the
    /// selected point, as a click on empty space in the 3D view does (G1). A
    /// Ctrl-click there names no item and changes nothing, so it leaves this
    /// `false`, as does a Control+Shift click, which is Create Track Here.
    pub(crate) clear_point: bool,
    /// Which of G1's clicks made `select_point` or `select_bench_row`. A
    /// Ctrl-click on a bench mark is G12's Ctrl-click on its Track View row.
    pub(crate) click: Click,
    /// Point index currently under the pointer (for cross-panel hover).
    pub(crate) hovered_point: Option<usize>,
    /// Whether the pointer is currently inside the detail panel.
    pub(crate) has_pointer: bool,
    /// The pixel a right-click just opened the context menu at, in
    /// source-image coordinates. Set on the frame the menu opens and kept by
    /// the panel, because the menu's entries are drawn a frame later, by which
    /// time the pointer has moved.
    pub(crate) context_menu_pixel: Option<[f32; 2]>,
    /// The point the context menu stands on, on a frame the menu is open: the
    /// one the feature at the pixel the menu was opened at observes, hit-tested
    /// as *Edit on Bench* is. The panel draws it with the hover highlight,
    /// since a right-click selects nothing (G3). `None` while no menu is open,
    /// and while the menu stands on no tracked feature.
    pub(crate) menu_point: Option<usize>,
    /// The pixel the context menu's `Start cluster on the bench here` was
    /// clicked for: a cluster-stage track starts there, on the node's bench.
    ///
    /// Read by the panel itself, like `edit_on_bench`: the gesture raises
    /// Track View, so `show` keeps it for [`ImageDetail::take_cluster_start`].
    pub(crate) start_bench_cluster: Option<[f32; 2]>,
    /// The pixel the context menu's `Add observation to bench track here` was
    /// clicked for: a candidate joins the focused item there.
    pub(crate) add_bench_observation: Option<[f32; 2]>,
    /// The endpoint the context menu's `Set Endpoint A Here` or `Set Endpoint
    /// B Here` was clicked for, with the pixel the menu was opened at: that
    /// endpoint of the focused measurement item is set to the image shown and
    /// that pixel. Applied by the dock, since the step raises no panel.
    pub(crate) set_endpoint_here: Option<(crate::annotations::distance::EndpointSide, [f32; 2])>,
    /// The vertex of the focused edge item the context menu's *Remove Vertex*
    /// was clicked for, by its index. Applied by the dock.
    pub(crate) remove_vertex: Option<usize>,
    /// The vertex of the focused edge item the context menu's *Move Vertex to
    /// This Image* was clicked for, by its index, and the vertex it becomes.
    /// Applied by the dock.
    pub(crate) move_vertex: Option<(usize, sfmtool_core::EdgeVertex)>,
    /// The pixel the context menu's `New Measurement from Here` was clicked
    /// for: a measurement item starts there, on the node's bench, with
    /// endpoint A at that pixel of the image shown.
    ///
    /// Read by the panel itself, like `start_bench_cluster`: the gesture
    /// raises Annotation View, so `show` keeps it for
    /// [`ImageDetail::take_measurement_start`].
    pub(crate) new_measurement: Option<[f32; 2]>,
    /// The pixel *Create Track Here* was asked for at, in source-image
    /// coordinates: the context menu's entry, at the pixel the menu was opened
    /// at, or a Control+Shift click, at the pixel clicked. A track is built
    /// there, put on the node's bench and committed.
    ///
    /// Applied by the dock, since the step raises no panel: the point it
    /// commits becomes the selection, which Track View already follows.
    pub(crate) create_track_here: Option<[f32; 2]>,
    /// `Edit on Bench` was chosen on a feature, or one was double-clicked:
    /// put the point it observes on the bench and raise Track View.
    ///
    /// Read by the panel itself rather than by the dock, because the gesture
    /// ends in a layout operation and so has to outlive the tab body: `show`
    /// turns it into the [`PointGesture`] `app.rs` drains after the frame.
    pub(crate) edit_on_bench: Option<usize>,
    /// `Save Patch...` was chosen on a feature: ask for a path and write the
    /// point it observes as a patch file. Read by the panel itself, as
    /// `edit_on_bench` is, and turned into the same [`PointGesture`] the 3D
    /// view's point menu reports.
    pub(crate) save_patch: Option<usize>,
    /// The pixel *Find Nearby Tracks* was chosen at, in source-image
    /// coordinates: the pixel the context menu was opened at. The tracks the
    /// photographs agree on near it are put on the node's bench and the new
    /// ones committed, as one version.
    ///
    /// Applied by the dock, as `create_track_here` is: the step raises no
    /// panel, and the focused item's point becomes the selection, which Track
    /// View already follows.
    pub(crate) find_nearby_tracks: Option<[f32; 2]>,
    /// A mark of the bench layer was clicked: select this observation's row of
    /// the focused item in Track View. The layer is on top, so a click it
    /// catches leaves `select_point` alone.
    pub(crate) select_bench_row: Option<usize>,
    /// The edit a drag of one of the bench layer's handles just finished, in
    /// the form the core steps take. The dock applies it through
    /// `AppState::edit_bench_patch`, which is the call the wire's eight patch
    /// tools make: one version, one Action Log row, one undo.
    pub(crate) bench_edit: Option<crate::bench::PatchEdit>,
    /// What a click, a double-click or a handle drag on a drawn measurement
    /// or edge asked for, applied by the dock. The marks are on top, so a press
    /// they take selects no feature's point and pans nothing.
    pub(crate) measurement_gesture: Option<crate::measurement_marks::MeasurementGesture>,
    /// The vertex a press asked for while *Add vertices* is on. Applied by the
    /// dock through [`crate::state::AppState::place_vertex`].
    pub(crate) place_vertex: Option<crate::bench::annotation::adding::VertexPlacement>,
    /// The pixel the context menu's *New Edge from Here* was clicked for. Kept
    /// by the panel for [`ImageDetail::take_edge_start`], as `new_measurement` is,
    /// since it raises Annotation View too.
    pub(crate) new_edge: Option<[f32; 2]>,
    /// What the panel ended this frame looking at, or `None` on a frame that
    /// drew no image.
    ///
    /// Published rather than asked for: the panel is the only thing that knows
    /// how big its body is, and it knows that only while it is drawing. The
    /// dock puts it on `AppState`, where the wire's view tools read it
    /// ([`mod@view`]).
    pub(crate) view: Option<ViewGeometry>,
    /// The level the frame drew the photograph at, and how many of its
    /// visible tiles were not drawn at that level yet, or `None` on a frame
    /// that drew no image. Published beside [`Self::view`] for the wire's
    /// `get_image_detail_view`.
    pub(crate) tiles: Option<DrawnTiles>,
}

impl ImageDetailResponse {
    /// Apply what a click did to the point selection, for the panel shown
    /// with reconstruction `recon`, as the dock does after drawing the panel.
    ///
    /// A click on a feature goes through [`crate::state::AppState::click_point`],
    /// so a Ctrl-click on the selected point deselects it, and a click on
    /// nothing a click selects drops the selected point (G1).
    pub(crate) fn apply_point_click(&self, state: &mut crate::state::AppState, recon: ReconId) {
        if let Some(point) = self.select_point {
            state.click_point(PointRef::new(recon, point), self.click);
        } else if self.clear_point {
            state.deselect_point();
        }
    }
}

impl ImageDetail {
    pub(crate) fn new() -> Self {
        Self {
            tiles: photograph_tiles::PhotographTiles::new(),
            feature_overlay: None,
            intrinsics: HashMap::new(),
            change_layer: None,
            observation_layer: None,
            menu_pixel: None,
            menu_vertex: None,
            pan: egui::Vec2::ZERO,
            zoom: 1.0,
            zoom_limit: ZOOM_LIMIT_FLOOR,
            last_display_size: None,
            held_look: None,
            bench_drag: None,
            view_dragging: false,
            point_gesture: None,
            target_point: None,
            cluster_start: None,
            measurement_start: None,
            edge_start: None,
            measurements: Default::default(),
            edges: Default::default(),
            measurement_press: None,
            last_drawn: None,
            measurement_hover: None,
            menu_target: None,
            new_vertex: None,
        }
    }

    /// Take what this panel's last frame asked of the app, if anything.
    ///
    /// Drained by `app.rs` once the dock is back in the state, for the reason
    /// the viewport's point menu is drained there: applied inside the tab body
    /// the raise would land on the placeholder dock and be thrown away with it.
    pub(crate) fn take_point_gesture(&mut self) -> Option<PointGesture> {
        self.point_gesture.take()
    }

    /// Take the point the last frame's double-click on a tracked feature
    /// named, if any. Drained by `app.rs` with
    /// [`ImageDetail::take_point_gesture`], since the 3D viewport is not this
    /// panel's to move.
    pub(crate) fn take_target_point(&mut self) -> Option<PointRef> {
        self.target_point.take()
    }

    /// Take the *Start cluster on the bench here* the last frame chose, if
    /// any: the image and the pixel in it. Drained by `app.rs` with
    /// [`ImageDetail::take_point_gesture`], and for the same reason.
    pub(crate) fn take_cluster_start(&mut self) -> Option<(ImageRef, [f32; 2])> {
        self.cluster_start.take()
    }

    /// Take the *New Measurement from Here* the last frame chose, if any: the
    /// image and the pixel in it. Drained by `app.rs` with
    /// [`ImageDetail::take_point_gesture`], and for the same reason.
    pub(crate) fn take_measurement_start(&mut self) -> Option<(ImageRef, [f32; 2])> {
        self.measurement_start.take()
    }

    /// Take the *New Edge from Here* the last frame chose, if any, as
    /// [`ImageDetail::take_measurement_start`] is taken.
    pub(crate) fn take_edge_start(&mut self) -> Option<(ImageRef, [f32; 2])> {
        self.edge_start.take()
    }

    /// Drop everything cached for a reconstruction that has left the scene.
    ///
    /// A [`ReconId`] is never reused, so these entries could only ever go stale
    /// rather than alias — this is about the GPU textures they hold, not about
    /// correctness.
    pub(crate) fn forget_recon(&mut self, id: ReconId) {
        self.tiles.forget_recon(id);
        self.held_look = self.held_look.filter(|(image, _)| image.recon != id);
        if self
            .feature_overlay
            .as_ref()
            .is_some_and(|overlay| overlay.image.recon == id)
        {
            self.feature_overlay = None;
        }
        self.intrinsics.retain(|(key, _), _| key.camera.recon != id);
        if self
            .change_layer
            .as_ref()
            .is_some_and(|(key, ..)| key.camera.recon == id)
        {
            self.change_layer = None;
        }
        if self
            .observation_layer
            .as_ref()
            .is_some_and(|(image, ..)| image.recon == id)
        {
            self.observation_layer = None;
        }
    }

    /// The cached intrinsics-layer report for `camera`, the camera `model`
    /// names with the adjustment `image` names applied, rebuilt when the grid
    /// density changes.
    ///
    /// Called from the toolbar as well as from the draw pass, so the popup's
    /// footer and the on-image legend are reading one computation rather than
    /// two that could disagree. A proposed entry replaces the camera's entries
    /// of any older proposal, since only the open proposal's are ever drawn.
    pub(crate) fn intrinsics_layer(
        &mut self,
        image: ImageIntrinsicsKey,
        model: LayerModel,
        camera: &CameraIntrinsics,
        grid_cols: usize,
    ) -> &mut CameraLayer {
        let key = (image, model);
        let stale = self
            .intrinsics
            .get(&key)
            .is_none_or(|layer| layer.grid.0 != grid_cols.max(1));
        if stale {
            if let LayerModel::Proposed(generation) = model {
                self.intrinsics.retain(|(k, m), _| {
                    k.camera != image.camera
                        || !matches!(m, LayerModel::Proposed(g) if *g != generation)
                });
            }
            self.intrinsics
                .insert(key, CameraLayer::compute(camera, grid_cols));
        }
        self.intrinsics
            .get_mut(&key)
            .expect("just inserted when stale")
    }

    /// The two reports the gear popup's footer reads, computed if they are not
    /// cached: the current camera's layer, and the change field of
    /// `proposal` when it is open on the camera with a fitted camera. `camera`
    /// is the image's intrinsics, the camera `key` names with `key`'s
    /// adjustment applied.
    pub(crate) fn popup_layers(
        &mut self,
        camera: Option<(ImageIntrinsicsKey, &CameraIntrinsics)>,
        proposal: Option<&CameraModelProposal>,
        grid_cols: usize,
    ) -> (Option<&CameraLayer>, Option<&ChangeLayer>) {
        let Some((key, camera)) = camera else {
            return (None, None);
        };
        self.intrinsics_layer(key, LayerModel::Current, camera, grid_cols);
        let proposal = proposal.filter(|p| p.camera_ref() == key.camera);
        let has_change = match proposal {
            Some(proposal) => self.change_layer(proposal, key, grid_cols).is_some(),
            None => false,
        };
        (
            self.intrinsics.get(&(key, LayerModel::Current)),
            self.change_layer
                .as_ref()
                .filter(|_| has_change)
                .map(|(.., layer)| layer),
        )
    }

    /// The **Change to proposed** field of `proposal` over one image of its
    /// camera, both cameras with the adjustment `image` names applied, cached
    /// by the image intrinsics, the proposal's generation and the grid density.
    ///
    /// `None` when the proposal's fit was refused, which leaves no proposed
    /// camera to compare with.
    pub(crate) fn change_layer(
        &mut self,
        proposal: &CameraModelProposal,
        image: ImageIntrinsicsKey,
        grid_cols: usize,
    ) -> Option<&mut ChangeLayer> {
        let refit = proposal.fit.as_ref().ok()?;
        let cols = grid_cols.max(1);
        // A camera that cannot take the image's adjustment has no change
        // field to draw, rather than one drawn without the correction.
        let current = image.apply(&proposal.source)?;
        let proposed = image.apply(&refit.camera)?;
        let stale = !matches!(
            &self.change_layer,
            Some((k, g, n, _)) if *k == image && *g == proposal.generation && *n == cols
        );
        if stale {
            self.change_layer = Some((
                image,
                proposal.generation,
                cols,
                ChangeLayer::compute(&current, &proposed, cols, refit.theta_fit_deg),
            ));
        }
        self.change_layer.as_mut().map(|(.., layer)| layer)
    }

    /// The observation layer of `image` under `proposal`, cached by the image
    /// and the proposal's generation.
    fn observation_layer(
        &mut self,
        image: ImageRef,
        proposal: &CameraModelProposal,
    ) -> &[ObservationReprojection] {
        let stale = !matches!(
            &self.observation_layer,
            Some((i, g, _)) if *i == image && *g == proposal.generation
        );
        if stale {
            self.observation_layer = Some((
                image,
                proposal.generation,
                proposal.image_reprojections(image.index()),
            ));
        }
        self.observation_layer
            .as_ref()
            .map_or(&[], |(_, _, layer)| layer.as_slice())
    }

    /// Reset pan and zoom to fit the image in the panel.
    fn reset_view(&mut self) {
        self.pan = egui::Vec2::ZERO;
        self.zoom = 1.0;
        // Nothing left to carry, so skip the next frame's rescale rather than
        // measure a zero pan against a stale extent.
        self.last_display_size = None;
    }

    /// Hold the framed region of the image fixed when the displayed extent
    /// changes.
    ///
    /// The view deliberately outlives the image it was set on: switching
    /// images, switching reconstructions and resizing the panel all keep
    /// whatever region was being inspected, so two images can be compared by
    /// flipping between them while zoomed in. `pan` alone cannot do that — it
    /// is in panel pixels, so the same value frames a different part of an
    /// image of another resolution. What does survive is `pan / display_size`:
    /// the offset of the image centre from the panel centre as a fraction of
    /// the displayed image, which is exactly the normalized image coordinate
    /// `0.5 - pan / display_size` sitting at the panel centre. Rescaling `pan`
    /// by the extent ratio holds that coordinate fixed, per axis so a change of
    /// aspect ratio is handled too. In the common case — two images of equal
    /// size in an unchanged panel — the ratio is 1 and the view carries over
    /// untouched.
    fn rescale_view(&mut self, display_size: egui::Vec2) {
        let Some(previous) = self.last_display_size else {
            return;
        };
        if previous.x <= 0.0 || previous.y <= 0.0 {
            return;
        }
        self.pan.x *= display_size.x / previous.x;
        self.pan.y *= display_size.y / previous.y;
    }

    /// Apply zoom centered at a cursor position (in panel coordinates relative to panel center).
    fn zoom_at(&mut self, zoom_factor: f32, cursor_rel: egui::Vec2) {
        let old_zoom = self.zoom;
        self.zoom = (self.zoom * zoom_factor).clamp(1.0, self.zoom_limit);
        let ratio = self.zoom / old_zoom;
        // Adjust pan so the point under the cursor stays fixed.
        self.pan = self.pan * ratio + cursor_rel * (1.0 - ratio);
    }

    /// Point the view at what `look` names, in the frame `geometry` describes.
    ///
    /// The one door a request from outside the panel comes through: the
    /// row-click reveal from both modes of Track View, and the wire's
    /// `set_image_detail_view`. What each request *means* is
    /// [`view::look_at`]'s, a pure function over the geometry, so a pixel an
    /// agent asked to be centred lands exactly where a reveal of the same pixel
    /// would put it; what is here is only the writing of the answer back onto
    /// the fields.
    fn look(&mut self, look: &Look, geometry: ViewGeometry) {
        let next = view::look_at(geometry, look);
        self.pan = egui::vec2(next.pan[0], next.pan[1]);
        self.zoom = next.zoom;
    }

    /// Run the bench layer's handles for this frame: pick a drag up at the
    /// press, follow it, cancel it or finish it, and say which handle the
    /// pointer is on.
    ///
    /// Called before the view's own input so that the pan can be suppressed
    /// from the press onward. The hit test is against the geometry this frame
    /// starts from, which is the geometry the person pressed on: the view has
    /// not moved yet, and it will not move while the button is down over a
    /// handle.
    ///
    /// Both ends of a drag are recorded in **source-image** pixels, so panning
    /// or zooming mid-drag moves the handle with the photograph rather than
    /// under the pointer.
    #[allow(clippy::too_many_arguments)]
    fn update_bench_drag(
        &mut self,
        ui: &egui::Ui,
        interact_response: &egui::Response,
        track: Option<&sfmtool_core::bench::EditableTrack>,
        lock: bool,
        // Control and Shift held: the press is Create Track Here's, and takes
        // no handle.
        chord: bool,
        image_set: &sfmtool_core::ImageSet,
        img_idx: usize,
        image_rect: egui::Rect,
        effective_scale: f32,
        response: &mut ImageDetailResponse,
        // Set when the button came up this frame on a press a handle had
        // taken: the click, if egui calls it one, is the handle's.
        released: &mut bool,
    ) -> Option<bench_track::Handle> {
        // A drag that outlives the image it started in, or the track it was
        // editing, is dropped: its handle names something that is not up.
        if track.is_none() || self.bench_drag.is_some_and(|drag| drag.image != img_idx) {
            self.bench_drag = None;
        }
        let track = track?;
        let layer = bench_track::Layer::build(
            image_set,
            img_idx,
            track,
            image_rect,
            effective_scale,
            lock,
        )?;
        let to_image = |pos: egui::Pos2| -> [f64; 2] {
            [
                f64::from((pos.x - image_rect.min.x) / effective_scale),
                f64::from((pos.y - image_rect.min.y) / effective_scale),
            ]
        };
        let (pressed, down, pointer) = ui.input(|i| {
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_down(),
                i.pointer.interact_pos().or(i.pointer.hover_pos()),
            )
        });

        // **The press decides the handle, not the drag.** egui calls a gesture
        // a drag only once the pointer has left the press by a few pixels, the
        // frame the view's pan starts on too. Waiting for `drag_started` would
        // hit-test a pointer that far from the press, which a small handle is
        // often no longer under, and the gesture would be a pan. So the handle
        // is taken at the press, against the geometry this frame starts from --
        // which is the geometry the person pressed on, since nothing has panned
        // yet -- and from that moment the pan is suppressed.
        if self.bench_drag.is_none()
            && pressed
            && !chord
            && !crate::platform::other_mouse_button_down()
        {
            if let Some((press, handle)) = pointer
                .filter(|_| interact_response.contains_pointer())
                .and_then(|press| layer.hit(press).map(|handle| (press, handle)))
            {
                self.bench_drag = Some(bench_track::Drag {
                    image: img_idx,
                    handle,
                    from: to_image(press),
                    to: to_image(press),
                    moved: false,
                    cancelled: false,
                });
            }
        }
        if let Some(drag) = &mut self.bench_drag {
            if let Some(pos) = interact_response.interact_pointer_pos().or(pointer) {
                let to = to_image(pos);
                drag.moved |= to != drag.from;
                drag.to = to;
            }
            // Escape abandons the gesture. The drag is kept until the button
            // comes up so the view does not start panning halfway through it.
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                drag.cancelled = true;
            }
        }
        // The button coming up ends it, whether or not egui ever called it a
        // drag: a press that never moved is a **click**, which selects the row
        // under it and leaves the track alone.
        if !down {
            if let Some(drag) = self.bench_drag.take() {
                *released = true;
                if drag.moved {
                    response.bench_edit = bench_track::Layer::edit(image_set, track, &drag, lock);
                }
            }
        }
        self.bench_drag.map(|drag| drag.handle).or_else(|| {
            ui.input(|i| i.pointer.hover_pos())
                .filter(|_| interact_response.contains_pointer())
                .and_then(|pos| layer.hit(pos))
        })
    }

    /// The view and the frame it is held in, as [`mod@view`] states them.
    fn geometry(
        &self,
        image: ImageRef,
        image_size: egui::Vec2,
        panel_size: egui::Vec2,
    ) -> ViewGeometry {
        ViewGeometry {
            image,
            image_size: [image_size.x, image_size.y],
            panel_size: [panel_size.x, panel_size.y],
            pan: [self.pan.x, self.pan.y],
            zoom: self.zoom,
        }
    }

    /// Clamp pan so the image overlaps the panel by at least PAN_MARGIN pixels.
    fn clamp_pan(&mut self, display_size: egui::Vec2, panel_size: egui::Vec2) {
        let max_pan_x = (display_size.x + panel_size.x) / 2.0 - PAN_MARGIN;
        let max_pan_y = (display_size.y + panel_size.y) / 2.0 - PAN_MARGIN;
        self.pan.x = self.pan.x.clamp(-max_pan_x, max_pan_x);
        self.pan.y = self.pan.y.clamp(-max_pan_y, max_pan_y);
    }

    /// Which image this frame draws when `requested` is selected, whose
    /// layout is `layout` as the cache answered it and whose photograph is
    /// `photograph`.
    ///
    /// `requested` itself once the level its first frame uploads first (the
    /// overview's) is uploaded, which this asks the cache for and uploads, at
    /// the view the panel will carry over to it with `look` applied; also when it is the image
    /// shown already, when the cache cannot read it, so the panel says so,
    /// and when it is not in the image set. Until then the image the panel
    /// showed before, when it is of the same reconstruction and has tiles
    /// uploaded, so stepping or animating never flashes an empty image area;
    /// and nothing, which the panel draws as "Loading image…", when there is
    /// no such image.
    fn what_to_show(
        &mut self,
        ctx: &egui::Context,
        requested: ImageRef,
        layout: Option<&DisplayLayout>,
        photograph: Option<PhotographSource<'_>>,
        panel_size: egui::Vec2,
        look: Option<Look>,
    ) -> Shown {
        let shown = self
            .tiles
            .shown()
            .map(|(image, layout)| (image, layout.size()));
        // A photograph waiting for its mipmap draws the coarsest level once the
        // build has published it, whatever was drawn before.
        if let (Some(DisplayLayout::Building(Some(coarsest))), Some(_)) = (layout, photograph) {
            self.tiles.show_coarsest(ctx, requested, coarsest);
            return Shown::Coarsest;
        }
        if shown.is_some_and(|(image, _)| image == requested) {
            return Shown::Requested;
        }
        let landed = match (layout, photograph) {
            (Some(DisplayLayout::Known(known)), Some(source)) => {
                let size = known.level_size(0);
                let size = [size.0 as f32, size.1 as f32];
                let panel_size = [panel_size.x, panel_size.y];
                let geometry = |image, image_size| ViewGeometry {
                    image,
                    image_size,
                    panel_size,
                    pan: [self.pan.x, self.pan.y],
                    zoom: self.zoom,
                };
                // The view the panel carries over to the new image, from the
                // one it holds over the image it showed last.
                let carried = match (shown, self.last_display_size) {
                    (Some((image, [w, h])), Some(_)) => {
                        geometry(image, [w as f32, h as f32]).carried_to(requested, size)
                    }
                    _ => geometry(requested, size).carried_to(requested, size),
                };
                let carried = look.map_or(carried, |look| view::look_at(carried, &look));
                self.tiles.fetch(ctx, &carried, requested, known, source)
            }
            (Some(DisplayLayout::Loading), Some(_)) => false,
            // A mipmap takes seconds to make, so the panel does not keep the
            // image it showed before meanwhile: it says what it waits on.
            (Some(DisplayLayout::Building(_)), Some(_)) => return Shown::Nothing,
            _ => true,
        };
        if landed {
            return Shown::Requested;
        }
        match shown {
            Some((previous, _))
                if previous.recon == requested.recon && self.tiles.has_resident(previous) =>
            {
                Shown::Previous(previous)
            }
            _ => Shown::Nothing,
        }
    }

    /// Ask the photograph cache, a frame ahead, for the tiles of `image` that
    /// the panel would upload on the frame it shows `image` in place of the
    /// image of `view`, the view it ended this frame on: what animation
    /// playback calls for the image it shows next, so its decode starts
    /// before the frame that draws it.
    pub(crate) fn prefetch(
        &self,
        ctx: &egui::Context,
        view: &ViewGeometry,
        image: ImageRef,
        source: PhotographSource<'_>,
    ) {
        self.tiles.prefetch(ctx, view, image, source);
    }

    /// Show the image detail panel.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn show(
        &mut self,
        ui: &mut egui::Ui,
        edited: &EditedReconstruction,
        recon_id: ReconId,
        version: VersionSerial,
        selected_image: Option<usize>,
        // Where a caller has asked the panel to look on this frame, in
        // `selected_image`'s own source pixels. See [`ImageDetail::look`].
        look: Option<Look>,
        selected_point: Option<usize>,
        hovered_point: Option<usize>,
        bench: BenchMenu<'_>,
        gesture_events: &[GestureEvent],
        scroll_input: &ScrollInput,
        sift_features: Option<&CachedSiftFeatures>,
        // The selected image's photograph, as the panel asks the cache for
        // it; `None` when the image set has no such image.
        photograph: Option<PhotographSource<'_>>,
        feature_display: &FeatureDisplaySettings,
        intrinsics_display: &mut IntrinsicsDisplaySettings,
        // The open camera model proposal, drawn by the intrinsics layer when it
        // is on the image's camera.
        proposal: Option<&CameraModelProposal>,
    ) -> ImageDetailResponse {
        let mut response = ImageDetailResponse {
            select_point: None,
            clear_point: false,
            click: Click::Select,
            hovered_point: None,
            has_pointer: false,
            context_menu_pixel: None,
            menu_point: None,
            start_bench_cluster: None,
            add_bench_observation: None,
            set_endpoint_here: None,
            remove_vertex: None,
            move_vertex: None,
            new_measurement: None,
            create_track_here: None,
            edit_on_bench: None,
            save_patch: None,
            find_nearby_tracks: None,
            select_bench_row: None,
            bench_edit: None,
            measurement_gesture: None,
            place_vertex: None,
            new_edge: None,
            view: None,
            tiles: None,
        };

        // If no image selected, show placeholder
        let Some(img_idx) = selected_image else {
            ui.centered_and_justified(|ui| {
                ui.label("No image selected");
            });
            self.feature_overlay = None;
            return response;
        };

        let requested = ImageRef::new(recon_id, img_idx);

        // The layout and the tiles come from the shared photograph cache, read
        // and decoded on the rayon pool, never here. An image the panel has
        // drawn keeps its layout and its uploaded tiles, so a photograph the
        // cache has since dropped still draws what was uploaded. A newly
        // selected image is drawn once the tiles it uploads first have
        // landed; until then the panel keeps drawing the image it showed
        // before, or says it is loading when it showed none.
        let layout = photograph.map(|source| crate::state::display_layout(source, ui.ctx()));
        let panel_size = ui.available_rect_before_wrap().size();
        let pending_look = look.or_else(|| {
            self.held_look
                .filter(|(image, _)| *image == requested)
                .map(|(_, look)| look)
        });
        let shown = self.what_to_show(
            ui.ctx(),
            requested,
            layout.as_ref(),
            photograph,
            panel_size,
            pending_look,
        );
        let building = matches!(shown, Shown::Coarsest);
        let source = match sift_features {
            Some(cached) if edited.has_feature_indexes() => FeatureSource::Sift(cached),
            _ => FeatureSource::Inline,
        };
        let (image_ref, photograph, look, source, holding) = match shown {
            Shown::Requested | Shown::Coarsest => {
                // A look asked for while the previous image was held is for
                // this one, and is applied on the frame that first draws it.
                let held = self
                    .held_look
                    .take()
                    .filter(|(image, _)| *image == requested)
                    .map(|(_, look)| look);
                // The coarsest level is the selected photograph at low
                // resolution, drawn at its own level-0 geometry: a look
                // applies to it and carries over, and it takes the gestures
                // the photograph does, but none of the photograph's tiles is
                // asked for while its mipmap is made.
                let photograph = photograph.filter(|_| !building);
                (requested, photograph, look.or(held), source, false)
            }
            Shown::Previous(previous) => {
                if let Some(look) = look {
                    self.held_look = Some((requested, look));
                }
                (previous, None, None, FeatureSource::NotLookedUp, true)
            }
            Shown::Nothing => {
                if let Some(look) = look {
                    self.held_look = Some((requested, look));
                }
                if matches!(layout, Some(DisplayLayout::Building(_))) {
                    show_building_mipmap(ui);
                } else {
                    ui.centered_and_justified(|ui| {
                        ui.label(DECODING_LABEL);
                    });
                }
                return response;
            }
        };
        let img_idx = image_ref.index();
        let known = match &layout {
            Some(DisplayLayout::Known(known)) if !holding => Some(known),
            _ => None,
        };
        let layout_size = self.tiles.layout(image_ref, known).map(|l| l.size());

        // Determine whether to show features based on overlay mode
        let show_features = feature_display.overlay_mode != OverlayMode::None;

        // Rebuild the overlay when the settings it was built under changed
        // (mode, filters) or when the value underneath it did. The version is
        // in the key because an edit that renumbers nothing still moves what
        // the overlay says: a deleted point's features have to stop being drawn
        // and stop being selectable, or a click lands on an index the version
        // no longer has a point at. So is the source, since a `.sift` file can
        // appear or be put back under an overlay of the inline keypoints.
        let cache_valid = self.feature_overlay.as_ref().is_some_and(|c| {
            c.image == image_ref
                && c.version == version
                && source.built(c)
                && c.overlay_mode == feature_display.overlay_mode
                && c.tracked_only == feature_display.tracked_only
                && c.max_features == feature_display.max_features
                && c.min_feature_size == feature_display.min_feature_size
                && c.max_feature_size == feature_display.max_feature_size
        });
        if show_features && !cache_valid {
            self.load_display_features(edited, image_ref, version, source, feature_display);
        } else if !show_features {
            // In None mode, still load tracked features for selected point display
            let tracked_overlay_valid = self.feature_overlay.as_ref().is_some_and(|c| {
                c.image == image_ref && c.version == version && source.built(c) && c.tracked_only
            });
            if !tracked_overlay_valid {
                self.load_tracked_features(edited, image_ref, version, source);
            }
        }

        // Display the image fitted to the panel, at the photograph's level-0
        // size: every coordinate below, the overlays' included, is in level-0
        // pixels whichever level the tiles are drawn from.
        let Some(size) = layout_size else {
            if let Some(DisplayLayout::WorkspaceFileError(e)) = &layout {
                show_workspace_file_error(ui, e);
                return response;
            }
            ui.centered_and_justified(|ui| match layout {
                Some(DisplayLayout::Building(_) | DisplayLayout::Loading) => {
                    ui.label(DECODING_LABEL);
                }
                Some(
                    DisplayLayout::Known(_)
                    | DisplayLayout::Unreadable
                    | DisplayLayout::WorkspaceFileError(_),
                )
                | None => {
                    ui.label(UNREADABLE_LABEL);
                }
            });
            return response;
        };
        let image_size = egui::vec2(size[0] as f32, size[1] as f32);

        let panel_rect = ui.available_rect_before_wrap();
        let panel_size = panel_rect.size();
        let panel_center = panel_rect.center();

        // Base scale: fits the image to the panel at zoom=1.0
        let base_scale = (panel_size.x / image_size.x).min(panel_size.y / image_size.y);
        let effective_scale = base_scale * self.zoom;
        let display_size = egui::vec2(
            image_size.x * effective_scale,
            image_size.y * effective_scale,
        );

        // Carry the framed region across an image or reconstruction switch and
        // across a panel resize — all of which reach here as a change of extent.
        self.rescale_view(display_size);
        self.clamp_pan(display_size, panel_size);

        // The zoom limit is this frame's: it rises with the photograph's size
        // against the panel, so a zoom carried over from a larger photograph,
        // or from a larger panel, can be past it. Brought back about the panel
        // centre, which keeps the framed region's centre where it was.
        self.zoom_limit = view::zoom_limit(base_scale);
        if self.zoom > self.zoom_limit {
            self.zoom_at(self.zoom_limit / self.zoom, egui::Vec2::ZERO);
        }

        // A row click elsewhere named a feature in this image, or a tool asked
        // for a place, a rectangle or the whole frame; look there. After the
        // rescale and the clamp, because both are statements about the view
        // this frame starts from and a reveal's test is whether *that* view
        // holds the pixel.
        if let Some(look) = look {
            self.look(&look, self.geometry(image_ref, image_size, panel_size));
        }

        // Re-derived, because a look that named a zoom moved it.
        let effective_scale = base_scale * self.zoom;
        let display_size = egui::vec2(
            image_size.x * effective_scale,
            image_size.y * effective_scale,
        );

        // Image rect with pan offset
        let image_center = panel_center + self.pan;
        let image_rect = egui::Rect::from_center_size(image_center, display_size);

        // Allocate the full panel rect for interaction (not just the image rect),
        // so we can handle scroll/drag even when the image is smaller than the panel.
        let interact_rect = panel_rect;
        let interact_id = ui.scope_id().with("image_detail_interact");
        // While the previous image is held, what is drawn is not the selected
        // image, so no click, drag or menu acts on it (G13 in
        // specs/gui/interaction-rules.md); hover and the view's own wheel and
        // keys still work on what is drawn.
        let sense = if holding {
            egui::Sense::hover()
        } else {
            egui::Sense::click_and_drag()
        };
        let interact_response = ui.interact(interact_rect, interact_id, sense);
        response.has_pointer = interact_response.hovered();

        // Draw the image (clipped to panel) from the photograph tiles of the
        // level that matches the zoom.
        let painter = ui.painter_at(panel_rect);
        response.tiles = self.tiles.draw(
            ui.ctx(),
            &painter,
            image_ref,
            photograph,
            image_rect,
            effective_scale,
            ui.ctx().pixels_per_point(),
        );

        // --- Create Track Here's Control+Shift click, before anything else ---
        //
        // Read against the geometry the click was made on, before the view
        // input moves it, and at the pixel clicked rather than a feature near
        // it. It is the whole of what the click means: no handle is taken at
        // its press, and no point or bench row is selected by it. The second
        // click of a double-click is not a second request, and a refusal is
        // the step's own row rather than silence.
        let chord = ui.input(|i| crate::bench::track_at_pixel::is_create_track_chord(i.modifiers));
        if chord && interact_response.clicked() && !interact_response.double_clicked() {
            response.create_track_here = ui.input(|i| i.pointer.interact_pos()).map(|pos| {
                [
                    (pos.x - image_rect.min.x) / effective_scale,
                    (pos.y - image_rect.min.y) / effective_scale,
                ]
            });
        }

        // --- The bench layer's handles, before the view's own input ---
        //
        // A drag that began on a handle is an edit of the track and must not
        // also pan the photograph: the pointer can only mean one of the two,
        // and what it means was decided where the button went down. A click
        // on a handle is the handle's in the same way: it selects no point
        // under it and stages none, so a click on the focused item's own
        // outline cannot pick a feature of another point and so unfocus it.
        let mut handle_released = false;
        let hovered_handle = self.update_bench_drag(
            ui,
            &interact_response,
            // A view-only bench draws its item and offers no handle on it.
            bench
                .focused_track
                .filter(|_| bench.view_only_label.is_none()),
            bench.lock,
            chord,
            &edited.base.image_set,
            img_idx,
            image_rect,
            effective_scale,
            &mut response,
            &mut handle_released,
        );

        self.carry_measurement_press(measurements::DrawnPhotograph {
            frame: ui.ctx().cumulative_frame_nr(),
            image: image_ref,
            name: edited
                .base
                .image_set
                .images
                .get(img_idx)
                .map(|image| image.name.clone()),
        });

        // The edges' vertices of other images, projected into this one before a
        // press is matched to what is drawn.
        self.edges.project(&edited.base.image_set, image_ref);

        // --- The measurements' and the edges' marks and lines, under the handles ---
        //
        // A press on a mark or a line is theirs (G7): it pans nothing and
        // selects no feature under it. The focused item's marks are handles,
        // whose drag sets the endpoint's or the vertex's pixel on release, and
        // so are the tips of a focused edge item's arrows, whose drag turns
        // the vertex's tangent.
        let measured = self.update_measurement_press(
            ui,
            &interact_response,
            &painter,
            &measurements::Placement {
                image: image_ref,
                image_size,
                image_rect,
                scale: effective_scale,
                panel_rect,
            },
            self.bench_drag.is_some() || handle_released || chord,
            &mut response,
        );
        let handle_released = handle_released || measured;

        // What a double-click means, settled before the view input runs and
        // against the geometry the gesture was made on: on a feature that
        // observes a point it is Edit on Bench, and anywhere else it is the
        // zoom `handle_input` applies. On a handle it is neither, and a
        // Ctrl double-click, which is two Ctrl-clicks (G1), is neither too.
        let toggle = Click::now(ui).toggles();
        let double_click_point =
            (interact_response.double_clicked() && !chord && !handle_released && !toggle)
                .then(|| self.point_under_pointer(ui, image_rect, effective_scale))
                .flatten();
        response.edit_on_bench = double_click_point;

        // --- Input handling ---
        self.handle_input(
            ui,
            &interact_response,
            panel_rect,
            panel_center,
            panel_size,
            display_size,
            scroll_input,
            gesture_events,
            self.bench_drag.is_some() || self.measurement_press.is_some(),
            // A Control+Shift double-click is two requests for a track, the
            // second refused while the first runs; it is not also a zoom. Nor
            // is a Ctrl double-click.
            double_click_point.is_some() || chord || handle_released || toggle,
        );

        // Recompute image rect after pan/zoom changes from input
        let effective_scale = base_scale * self.zoom;
        let display_size = egui::vec2(
            image_size.x * effective_scale,
            image_size.y * effective_scale,
        );
        // The extent `pan` is now measured against, for the next frame's rescale.
        self.last_display_size = Some(display_size);
        // And the view this frame settled on, for the wire, which has no other
        // way to know how big this panel's body is.
        response.view = Some(self.geometry(image_ref, image_size, panel_size));
        let image_center = panel_center + self.pan;
        let image_rect = egui::Rect::from_center_size(image_center, display_size);

        // --- Intrinsics layer, beneath the features ---
        //
        // `I` toggles it while the pointer is over the panel, alongside the
        // panel's existing `Z`: it is a control users flip constantly once it
        // composes, which is the whole reason it is a layer. A text input or
        // number box that has the keyboard keeps the letter.
        if response.has_pointer
            && !ui.ctx().egui_wants_keyboard_input()
            && ui.input(|i| i.key_pressed(egui::Key::I))
        {
            intrinsics_display.enabled = !intrinsics_display.enabled;
        }
        // The image set and its cameras are the base's: no point edit moves an
        // image, and a bulk edit that does hands the node a new base. The layer
        // is drawn through the image's own intrinsics, its camera with its
        // intrinsic adjustment applied.
        let image_set = &edited.base.image_set;
        let camera_ref = ImageIntrinsicsKey::of_image(recon_id, image_set, img_idx);
        let camera = camera_ref.and_then(|_| crate::scene::image_intrinsics(image_set, img_idx));
        let varies = camera_ref
            .map(|key| image_set.camera_per_image_adjustments(key.camera.index()))
            .unwrap_or_default();
        let view = View {
            origin: image_rect.min,
            scale: base_scale * self.zoom,
            fit: base_scale,
        };
        let intrinsics_readout = match (intrinsics_display.enabled, camera_ref, &camera) {
            (true, Some(camera_ref), Some(camera)) => self.draw_intrinsics(
                &painter,
                camera_ref,
                camera,
                varies,
                img_idx,
                proposal,
                &view,
                panel_rect,
                intrinsics_display,
                ui.input(|i| i.pointer.hover_pos()),
            ),
            _ => None,
        };

        // --- Feature overlays ---
        let placed = measurements::Placement {
            image: image_ref,
            image_size,
            image_rect,
            scale: effective_scale,
            panel_rect,
        };
        self.draw_overlays(
            ui,
            &painter,
            &interact_response,
            edited,
            feature_display,
            selected_point,
            hovered_point,
            bench,
            image_rect,
            panel_rect,
            effective_scale,
            intrinsics_readout.as_deref(),
            &placed,
            &mut response,
        );
        // A click a handle took selects no feature's point: the handle is on
        // top, and one click is one answer.
        if handle_released {
            response.select_point = None;
        }

        // What the entries drawn on later frames act at. Recorded after the
        // draw, so an entry clicked on the frame the menu opened at reads the
        // same pixel the next frame's would.
        if let Some(pixel) = response.context_menu_pixel {
            self.menu_pixel = Some(pixel);
            self.menu_vertex = self.menu_vertex_under_pointer();
        }

        // The one gesture this panel cannot answer inside a tab body: the
        // point index the menu entry or the double-click named becomes the
        // request `app.rs` applies once the dock is back in the state.
        if let Some(point) = response.edit_on_bench {
            self.point_gesture = Some(PointGesture::EditOnBench(PointRef::new(recon_id, point)));
        }
        if let Some(point) = response.save_patch {
            self.point_gesture = Some(PointGesture::SavePatch(PointRef::new(recon_id, point)));
        }
        if let Some(point) = double_click_point {
            self.target_point = Some(PointRef::new(recon_id, point));
        }
        // The other one: a cluster started here raises Track View on it.
        if let (Some(pixel), Some(image)) = (response.start_bench_cluster, selected_image) {
            self.cluster_start = Some((ImageRef::new(recon_id, image), pixel));
        }
        // And a measurement started here raises Annotation View on it.
        if let (Some(pixel), Some(image)) = (response.new_measurement, selected_image) {
            self.measurement_start = Some((ImageRef::new(recon_id, image), pixel));
        }
        if let (Some(pixel), Some(image)) = (response.new_edge, selected_image) {
            self.edge_start = Some((ImageRef::new(recon_id, image), pixel));
        }

        // The one mark that draws over the features rather than under them.
        if let Some(camera) = &camera {
            if intrinsics_display.enabled {
                intrinsics::draw_principal_point(&painter, camera, &view, panel_rect);
            }
        }

        // The bench layer, last and over everything: it is about the track
        // being worked on rather than about the reconstruction, so no overlay
        // mode turns it off and none of them draws on top of it.
        if let Some(track) = bench.focused_track {
            bench_track::draw(
                &painter,
                ui,
                &interact_response,
                edited,
                img_idx,
                track,
                image_rect,
                effective_scale,
                self.bench_drag.as_ref(),
                hovered_handle,
                bench.lock,
                &mut response,
            );
        }
        // A click that nothing above took and that picked no tracked feature
        // landed on nothing a click selects, so it clears the point a click
        // there could have selected (G1). A Ctrl-click there names no item and
        // changes nothing.
        response.clear_point = interact_response.clicked()
            && !chord
            && !handle_released
            && !Click::now(ui).toggles()
            && response.select_point.is_none()
            && response.select_bench_row.is_none();
        // The edges and the measurements, over everything, for the reason the
        // bench layer is: a focused item of either kind is the bench's layer
        // here.
        self.draw_measurements(
            ui,
            &painter,
            &interact_response,
            edited,
            &placed,
            feature_display.show_edge_vertex_annotations,
        );

        // Over everything: the picture is the coarsest level until the
        // mipmap is made.
        if building {
            paint_building_mipmap(ui, &painter, panel_rect);
        }

        response
    }

    /// Build the tracked-only feature list from `source` (for None overlay mode).
    fn load_tracked_features(
        &mut self,
        edited: &EditedReconstruction,
        image: ImageRef,
        version: VersionSerial,
        source: FeatureSource<'_>,
    ) {
        let recon = &*edited.base;
        let img_idx = image.index();
        // With no `.sift` features, build the tracked-feature list from the
        // reconstruction's inline keypoints. Every observation belongs to a
        // point, so all are tracked.
        let FeatureSource::Sift(cached) = source else {
            let features = inline_image_features(edited, img_idx);
            let tree = build_feature_tree(&features);
            log::info!(
                "Loaded {} inline tracked features for image {}",
                features.len(),
                img_idx,
            );
            self.feature_overlay = Some(FeatureOverlayState {
                image,
                version,
                from_sift: false,
                overlay_mode: OverlayMode::None,
                tracked_only: true,
                max_features: None,
                min_feature_size: None,
                max_feature_size: None,
                features,
                tree,
            });
            return;
        };

        let feature_to_point = &recon.point_set.image_feature_to_point[img_idx];
        let num_features = cached.positions_xy.len();
        let mut features = Vec::with_capacity(feature_to_point.len());
        for (&feat_idx, &point_idx) in feature_to_point {
            let fi = feat_idx as usize;
            // The map is the base's, so a row it still names may be a point
            // this version deleted (no feature at all, it is the deleted point
            // that must stop being drawn) or one an edit replaced (the same
            // feature, selecting the addition that superseded it).
            let Some(live) = edited.live_index_of_base(point_idx) else {
                continue;
            };
            if fi < num_features {
                features.push(DisplayFeature {
                    position: cached.positions_xy[fi],
                    affine_shape: cached.affine_shapes[fi],
                    point_index: live,
                    max_track_angle_deg: f32::NAN,
                    inverse_depth_z: f32::NAN,
                    condition_number: f32::NAN,
                });
            }
        }
        let tree = build_feature_tree(&features);
        log::info!(
            "Loaded {} tracked features for image {}",
            features.len(),
            img_idx,
        );
        self.feature_overlay = Some(FeatureOverlayState {
            image,
            version,
            from_sift: true,
            overlay_mode: OverlayMode::None,
            tracked_only: true,
            max_features: None,
            min_feature_size: None,
            max_feature_size: None,
            features,
            tree,
        });
    }

    /// Build display feature list for overlay modes (Features/ReprojError/TrackLength).
    fn load_display_features(
        &mut self,
        edited: &EditedReconstruction,
        image: ImageRef,
        version: VersionSerial,
        source: FeatureSource<'_>,
        settings: &FeatureDisplaySettings,
    ) {
        let recon = &*edited.base;
        let img_idx = image.index();
        // With no `.sift` features, build them from the inline per-observation
        // keypoints, with affine shapes derived by projecting each point's
        // patch frame. Every one is tracked (no untracked keypoints), so
        // `tracked_only` is a no-op; the max-features cap and then the size
        // filters apply just like the SIFT path.
        let FeatureSource::Sift(cached) = source else {
            let mut features = inline_image_features(edited, img_idx);
            // Keep the largest features when capping, mirroring the SIFT path
            // (whose cache is pre-sorted by decreasing size).
            if let Some(max) = settings.max_features {
                if features.len() > max {
                    features.sort_by(|a, b| {
                        feature_size(&b.affine_shape).total_cmp(&feature_size(&a.affine_shape))
                    });
                    features.truncate(max);
                }
            }
            features.retain(|f| {
                let size = feature_size(&f.affine_shape);
                settings.min_feature_size.is_none_or(|mn| size >= mn)
                    && settings.max_feature_size.is_none_or(|mx| size <= mx)
            });
            populate_feature_diagnostics(&mut features, edited, settings.overlay_mode);
            let tree = build_feature_tree(&features);
            log::info!(
                "Loaded {} inline features for image {} (mode: {:?})",
                features.len(),
                img_idx,
                settings.overlay_mode,
            );
            self.feature_overlay = Some(FeatureOverlayState {
                image,
                version,
                from_sift: false,
                overlay_mode: settings.overlay_mode,
                tracked_only: settings.tracked_only,
                max_features: settings.max_features,
                min_feature_size: settings.min_feature_size,
                max_feature_size: settings.max_feature_size,
                features,
                tree,
            });
            return;
        };

        let feature_to_point = &recon.point_set.image_feature_to_point[img_idx];
        let num_features = cached.positions_xy.len();

        // Apply max_features limit
        let limit = settings
            .max_features
            .map_or(num_features, |m| m.min(num_features));

        // Apply min_feature_size filter: features are sorted by decreasing size,
        // so scan from the end of the prefix to find the cutoff.
        let effective_count = if let Some(min_size) = settings.min_feature_size {
            let mut cutoff = limit;
            for i in (0..limit).rev() {
                if feature_size(&cached.affine_shapes[i]) >= min_size {
                    cutoff = i + 1;
                    break;
                }
                if i == 0 {
                    cutoff = 0;
                }
            }
            cutoff
        } else {
            limit
        };

        let mut features = Vec::with_capacity(effective_count);
        for i in 0..effective_count {
            // Skip features larger than max_feature_size
            if let Some(max_size) = settings.max_feature_size {
                if feature_size(&cached.affine_shapes[i]) > max_size {
                    continue;
                }
            }

            // Through the version: a base row this version deleted leaves the
            // feature untracked rather than pointing at a dead index, and one
            // an edit replaced points at the addition that superseded it.
            let point_index = feature_to_point
                .get(&(i as u32))
                .and_then(|&base| edited.live_index_of_base(base))
                .unwrap_or(UNTRACKED);

            // Skip untracked features if tracked_only is set
            if settings.tracked_only && point_index == UNTRACKED {
                continue;
            }

            features.push(DisplayFeature {
                position: cached.positions_xy[i],
                affine_shape: cached.affine_shapes[i],
                point_index,
                max_track_angle_deg: f32::NAN,
                inverse_depth_z: f32::NAN,
                condition_number: f32::NAN,
            });
        }

        // Populate per-point diagnostics only when the active overlay consumes
        // them. Each iterates a point's observations, so we pay only on demand.
        populate_feature_diagnostics(&mut features, edited, settings.overlay_mode);

        let tree = build_feature_tree(&features);

        let tracked_count = features.iter().filter(|f| f.is_tracked()).count();
        log::info!(
            "Loaded {} features ({} tracked) for image {} (mode: {:?})",
            features.len(),
            tracked_count,
            img_idx,
            settings.overlay_mode,
        );
        self.feature_overlay = Some(FeatureOverlayState {
            image,
            version,
            from_sift: true,
            overlay_mode: settings.overlay_mode,
            tracked_only: settings.tracked_only,
            max_features: settings.max_features,
            min_feature_size: settings.min_feature_size,
            max_feature_size: settings.max_feature_size,
            features,
            tree,
        });
    }

    /// Clear the cached image (e.g., when reconstruction changes).
    #[allow(dead_code)]
    pub(crate) fn clear(&mut self) {
        self.tiles.clear();
        self.held_look = None;
        self.feature_overlay = None;
        self.intrinsics.clear();
        self.change_layer = None;
        self.observation_layer = None;
        self.reset_view();
    }
}

/// Compute the size of a feature from its 2x2 affine shape matrix.
/// Size = average of column norms.
fn feature_size(affine: &[[f32; 2]; 2]) -> f32 {
    let col0_norm = (affine[0][0] * affine[0][0] + affine[1][0] * affine[1][0]).sqrt();
    let col1_norm = (affine[0][1] * affine[0][1] + affine[1][1] * affine[1][1]).sqrt();
    0.5 * (col0_norm + col1_norm)
}

/// Build a 2-D kd-tree over feature positions for hit-testing / hover.
///
/// Indices into the cloud are indices into `features`.
fn build_feature_tree(features: &[DisplayFeature]) -> PointCloud2<f32> {
    let flat: Vec<f32> = features.iter().flat_map(|f| f.position).collect();
    PointCloud2::<f32>::new(&flat, features.len())
}

/// Feature list for an image whose `.sift` features are not at hand (see
/// [`FeatureSource`]): every observation landing in `img_idx`, as a tracked
/// feature at its inline keypoint, and none where the reconstruction carries no
/// keypoints. The affine
/// shape is derived by projecting the point's patch frame into this image
/// (`observation_affine_shape`); it falls back to a degenerate (zero) shape when
/// the point has no usable patch frame, in which case `draw_feature_ellipse`
/// skips the ellipse and only the centre dot draws. O(total observations):
/// embedded recons have no per-image keypoint index (`image_feature_to_point`
/// is empty).
///
/// The walk is over the version's **live** indexes rather than the base's rows:
/// base points less the deleted set, then the additions. A point this version
/// deleted contributes no feature, and one it added or modified contributes the
/// track it holds now.
fn inline_image_features(edited: &EditedReconstruction, img_idx: usize) -> Vec<DisplayFeature> {
    if !edited.has_keypoints() {
        return Vec::new();
    }
    let mut features = Vec::new();
    for point_idx in edited.live_indexes() {
        let Some(view) = edited.point(point_idx) else {
            continue;
        };
        for (k, obs) in view.observations().iter().enumerate() {
            if obs.image_index as usize == img_idx {
                let Some(position) = view.keypoint_xy(k) else {
                    continue;
                };
                let affine_shape = edited
                    .observation_affine_shape(point_idx, img_idx, position)
                    .unwrap_or([[0.0; 2]; 2]);
                features.push(DisplayFeature {
                    position,
                    affine_shape,
                    point_index: point_idx,
                    max_track_angle_deg: f32::NAN,
                    inverse_depth_z: f32::NAN,
                    condition_number: f32::NAN,
                });
            }
        }
    }
    features
}

/// Populate the per-point diagnostics an overlay mode consumes (only for the
/// modes that need them; each iterates a point's observations, so we pay only
/// on demand).
fn populate_feature_diagnostics(
    features: &mut [DisplayFeature],
    edited: &EditedReconstruction,
    mode: OverlayMode,
) {
    match mode {
        OverlayMode::MaxTrackAngle => {
            for feature in features.iter_mut() {
                if feature.is_tracked() {
                    feature.max_track_angle_deg =
                        compute_max_track_angle_deg(edited, feature.point_index);
                }
            }
        }
        OverlayMode::DepthReliability | OverlayMode::ConditionNumber => {
            for feature in features.iter_mut() {
                if feature.is_tracked() {
                    let Some(view) = edited.point(feature.point_index) else {
                        continue;
                    };
                    let (cond, z) =
                        crate::metrics::compute_point_diagnostics(&edited.base.image_set, &view);
                    feature.condition_number = cond;
                    feature.inverse_depth_z = z;
                }
            }
        }
        _ => {}
    }
}

/// Compute the max pairwise angle (degrees) between world-space rays from
/// observing cameras to a 3D point. Single-observation points return 0.0.
///
/// **A point at infinity is a bearing and every sighting of it casts the same
/// ray**, so its widest pair is zero degrees whatever the baseline. The three
/// stored numbers are that direction rather than a place, and subtracting a
/// camera centre from them would measure the spread of rays to a point one unit
/// from the world origin -- a confident wrong number, and a different one from
/// what Track View reports for the same row.
fn compute_max_track_angle_deg(edited: &EditedReconstruction, point_idx: u32) -> f32 {
    let Some(view) = edited.point(point_idx) else {
        return f32::NAN;
    };
    crate::metrics::compute_max_ray_angle_deg(&edited.base.image_set, &view)
}
