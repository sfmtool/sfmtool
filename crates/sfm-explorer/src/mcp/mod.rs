// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An opt-in [Model Context Protocol][mcp] control surface for the running
//! viewer, so an agent can drive the window the human is looking at.
//!
//! See `specs/gui/mcp-server.md`. Started with `sfm-explorer --mcp`, the viewer
//! hosts a small HTTP server on loopback; a connected agent can enumerate the
//! scene graph, open and close `.sfmr` files, move the selection and the 3D
//! camera, choose what the Image Detail panel draws over its photograph, edit a
//! loaded reconstruction and walk its history, save it, and take a screenshot
//! of the viewport.
//!
//! ## The shape of this module, and why
//!
//! Application state stays single-threaded on the GUI thread. `AppState`,
//! [`Viewer3D`] and the renderer are threaded through the frame as `&mut`, and
//! the panels rely on that — [`crate::dock::TabContext`] hands out seven
//! simultaneous `&mut` borrows, and the SIFT cache is
//! split-borrowed against the scene on purpose. So the server never touches app
//! state: it builds a [`Command`], hands it to the GUI thread over a channel,
//! wakes the event loop, and waits for the answer.
//!
//! That gives the module three layers, in dependency order:
//!
//! - [`tools`] — the tool table and the wire parse. Names, descriptions,
//!   `inputSchema`, and JSON arguments to [`Command`].
//! - [`apply_with_window`] and [`render`] — the whole command vocabulary, applied to
//!   `(&mut AppState, &mut Viewer3D)` and a [`crate::window::WindowHost`].
//!   **No `App`, no GPU handle**, which is what keeps every tool but
//!   `screenshot` under headless test.
//! - [`server`] — the `rmcp` handler and the `axum`/`tokio` plumbing that
//!   carries a [`Request`] to the GUI thread and its [`Reply`] back.
//!
//! Beside them, [`call_check`] gives a caller outside the viewer the catalog
//! and the parse of [`tools`], for `sfm explorer-call` to check a call with
//! before it sends one. Its items are the crate's only public MCP interface.
//!
//! [mcp]: https://modelcontextprotocol.io/

use std::path::PathBuf;

use serde_json::Value;

use crate::bench::annotation::AnnotationStep;
use crate::scene::{CameraRef, ImageRef, PointRef, ReconId};
use crate::state::AppState;
use crate::viewer_3d::Viewer3D;

mod add_images;
mod annotations;
mod bench;
mod call_check;
mod choices;
mod colour_model;
mod display;
mod edit;
mod fill_surface_gaps;
mod find_points;
mod frame;
mod input;
mod layout;
mod logged;
mod measurements;
mod op_values;
mod panel_rect;
mod read;
pub(crate) mod server;
pub(crate) mod tools;
mod track_table_query;
mod view;
mod viewer_3d_display;
mod widgets;
pub(crate) mod window;
mod write;

pub(crate) mod render;

#[cfg(test)]
mod tests;

pub use call_check::{tool_catalog, validate_tool_call, CatalogTool, ToolExample};
pub(crate) use input::InputQueue;
pub(crate) use server::serve;

use logged::{query_text, screenshot_size};
use panel_rect::panel_crop;

/// One entry of `bundle_adjust`'s `cameras` list: what one camera releases,
/// where it differs from the call's defaults. A field left out takes the
/// default the call states for every camera.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CameraReleaseOverride {
    /// The camera's index among the reconstruction's cameras.
    pub(crate) camera_intrinsics_index: usize,
    /// Release its focal length, or `None` for the call's `release_focal`.
    pub(crate) release_focal: Option<bool>,
    /// Release its lens distortion, or `None` for the call's
    /// `release_distortion`.
    pub(crate) release_distortion: Option<bool>,
    /// Release its principal point, or `None` for the call's
    /// `release_principal_point`.
    pub(crate) release_principal_point: Option<bool>,
    /// Release each of its images' focal scale, or `None` for the call's
    /// `release_image_focal`.
    pub(crate) release_image_focal: Option<bool>,
    /// Release each of its images' principal-point offset, or `None` for the
    /// call's `release_image_principal_point`.
    pub(crate) release_image_principal_point: Option<bool>,
    /// Release each of its images' radial correction, or `None` for the
    /// call's `release_image_radial_bspline`.
    pub(crate) release_image_radial_bspline: Option<bool>,
    /// Release each of its images' rolling-shutter rates, or `None` for the
    /// call's `release_image_rolling_shutter`.
    pub(crate) release_image_rolling_shutter: Option<bool>,
    /// The scanlines its images' rates are solved on, or `None` for the
    /// call's `rolling_shutter_scanlines`.
    pub(crate) rolling_shutter_scanlines:
        Option<sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice>,
}

/// Everything the MCP surface can ask the viewer to do. One variant per tool.
///
/// A reconstruction is named by its **label**, so these carry a `String` that
/// [`apply_with_window`] resolves against `AppState::scene`. `Option<String>` means "the
/// selected reconstruction if omitted"; the editing tools take a plain
/// `String`, because an edit names the node it edits rather than landing on
/// whatever the human last clicked. The `ReconId` never crosses the wire:
/// a label is unique across the scene and survives every edit of the node it
/// names (see "Addressing" in `specs/gui/mcp-server.md`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Command {
    GetScene,
    ListCameraImages {
        reconstruction_label: Option<String>,
        offset: usize,
        limit: usize,
    },
    GetCameraImage {
        reconstruction_label: Option<String>,
        camera_image: CameraImageSel,
    },
    GetCameraIntrinsics {
        reconstruction_label: Option<String>,
        camera_intrinsics_index: usize,
    },
    /// Every image of one camera with its intrinsic adjustment.
    GetIntrinsicAdjustments {
        reconstruction_label: Option<String>,
        camera_intrinsics_index: usize,
    },
    /// The colour model's figures: the last joint calibration's, each camera's
    /// curves, and the histograms the Colour Model panel draws.
    GetColourModel {
        reconstruction_label: Option<String>,
    },
    /// Every image's colour record, a page at a time.
    GetColourRecords {
        reconstruction_label: Option<String>,
        offset: usize,
        limit: usize,
    },
    /// The colour residual of every view, a page at a time, computed where the
    /// cache has none of the version at the cursor.
    GetColourResiduals {
        reconstruction_label: Option<String>,
        offset: usize,
        limit: usize,
    },
    /// The track table query: the points that pass the bounds, a page at a
    /// time, with the values asked for.
    FindPoints {
        request: find_points::FindPointsRequest,
    },
    GetPoint {
        point: crate::goto_point::PointQuery,
    },
    /// Every measurement of one reconstruction, with the readings the Scene
    /// tree rows show.
    ListMeasurements {
        reconstruction_label: Option<String>,
    },
    /// One measurement whole: its endpoints with their resolutions, and the
    /// result. `item` names a measurement item on the bench instead of a
    /// stored row, which is then read live.
    GetMeasurement {
        reconstruction_label: Option<String>,
        measurement_kind: crate::measurements::MeasurementKind,
        measurement_index: Option<usize>,
        item: Option<String>,
    },
    /// Every stored annotation of one reconstruction, as the Scene tree rows
    /// show them.
    ListAnnotations {
        reconstruction_label: Option<String>,
    },
    /// One stored annotation whole: for an edge, its label and its vertices.
    /// `item` names an annotation item on the bench instead of a stored row.
    GetAnnotation {
        reconstruction_label: Option<String>,
        annotation_kind: crate::annotations::AnnotationKind,
        annotation_index: Option<usize>,
        item: Option<String>,
    },
    /// The scale one reconstruction's stored distance measurements give it in
    /// one unit, as the Scale to Median Measurement dialog shows it. `None`
    /// for the unit is the one the dialog opens on.
    GetMeasurementScale {
        reconstruction_label: Option<String>,
        unit: Option<sfmtool_core::LengthUnit>,
    },
    /// The offers of Measurement View's *Switch image…* popup for one
    /// endpoint of a measurement item. `None` is the focused item.
    GetMeasurementEndpointViews {
        reconstruction_label: String,
        item: Option<String>,
        endpoint: crate::measurements::EndpointSide,
    },
    /// A point's reference pixel: the image and keypoint of its reference
    /// observation, which the 3D view's point menu sets an endpoint to where
    /// its right-click was not on the point's drawn patch.
    GetPointReferencePixel {
        reconstruction_label: String,
        point: crate::goto_point::PointQuery,
    },
    /// The Action Log from a revision onward: what happened while the agent
    /// was not looking, whoever did it.
    ///
    /// `actors` is never empty — the parse refuses `[]`, since a call that can
    /// return nothing by construction has asked no question, and fills an
    /// omitted field with every actor.
    GetActionLog {
        since_revision: u64,
        limit: usize,
        actors: Vec<crate::action_log::Actor>,
        /// Whether each row carries the breakdown of where its time went.
        ///
        /// What *was* recorded, which is a different question from the level
        /// [`Command::SetTimingDetail`] sets: an entry keeps the detail it was
        /// recorded with, so asking for it here re-times nothing.
        detail: bool,
    },
    OpenReconstruction {
        path: PathBuf,
    },
    CloseReconstruction {
        target: CloseTarget,
        /// Close even when a node being closed has changes that are not on
        /// disk, losing them, where the window's Close would ask first. The
        /// wire's `force_close_no_confirmation_no_save`.
        discard_unsaved: bool,
    },
    SelectReconstruction {
        reconstruction_label: String,
    },
    SelectCameraImage {
        reconstruction_label: Option<String>,
        camera_image: CameraImageSel,
    },
    SelectCameraIntrinsics {
        reconstruction_label: Option<String>,
        camera_intrinsics_index: usize,
    },
    SelectPoint {
        point: crate::goto_point::PointQuery,
    },
    /// Select a measurement, or one of its endpoints, as a click on its row or
    /// its block does.
    SelectMeasurement {
        reconstruction_label: Option<String>,
        measurement_kind: crate::measurements::MeasurementKind,
        measurement_index: usize,
        endpoint: Option<crate::measurements::EndpointSide>,
    },
    /// Select a stored annotation, as a click on its row does.
    SelectAnnotation {
        reconstruction_label: Option<String>,
        annotation_kind: crate::annotations::AnnotationKind,
        annotation_index: usize,
    },
    ClearSelection {
        scope: SelectionScope,
    },
    SetReconstructionDisplay {
        reconstruction_label: String,
        change: DisplayChange,
    },
    /// Set one node's display transform outright, as the three pieces of a
    /// similarity the wire carries it in.
    SetReconstructionTransform {
        reconstruction_label: String,
        rotation_wxyz: [f64; 4],
        translation: [f64; 3],
        scale: f64,
    },
    /// Set it from the focused item's patch, in one of the four ways the
    /// viewport's patch menu offers.
    SetReconstructionTransformFromPatch {
        reconstruction_label: String,
        mode: crate::display_transform::PatchReframe,
    },
    /// Write the display transform into the node's data, as one version.
    BakeReconstructionTransform {
        reconstruction_label: String,
    },
    /// Scale the node to a physical unit by the median of the factors its
    /// distance measurements imply, as one version: the dialog's Apply.
    /// `None` for the unit is the one the dialog opens on.
    ScaleReconstructionToMedianMeasurement {
        reconstruction_label: String,
        unit: Option<sfmtool_core::LengthUnit>,
    },
    SoloReconstruction {
        reconstruction_label: Option<String>,
    },
    GetImageDetailDisplay,
    /// Every field an `Option`, `None` meaning "leave it alone".
    ///
    /// The parse has already resolved the mode name, checked the two ladders
    /// and the size bounds, so [`apply_with_window`] only writes and records —
    /// which is what makes a refusal atomic without a rollback.
    SetImageDetailDisplay {
        change: ImageDetailDisplayChange,
    },
    /// Where the Image Detail panel is looking: the photograph, the zoom, and
    /// the rectangle of it on screen.
    GetImageDetailView,
    /// Point the Image Detail panel at one place in one photograph.
    ///
    /// The 2D counterpart of [`Command::SetView`], and one target per call for
    /// the same reason: "centre this pixel" and "fit this rectangle" are
    /// different questions, and a call carrying both would have no answer.
    SetImageDetailView {
        request: ImageDetailViewRequest,
    },
    /// The 3D viewport's display controls, the HUD's checkboxes and sliders,
    /// and the tool strip's tool, as one flat document.
    GetViewer3dDisplay,
    /// The fields the call named, each already checked against its slider's
    /// range and rounded to the decimals the slider shows, so
    /// [`apply_with_window`] writes and records, refusing only the eraser
    /// brush while a camera is in hand.
    SetViewer3dDisplay {
        change: Viewer3dDisplayChange,
    },
    /// The Track Table panel's query: its bounds, sort, columns shown,
    /// selected-image box and filter of the 3D view, as one document.
    GetTrackTableQuery,
    /// The fields of the Track Table panel's query the call named, every
    /// column already named by its wire name, merged into the query by
    /// [`apply_with_window`], which refuses only a column that holds a bound
    /// or the sort and that `columns` leaves out.
    SetTrackTableQuery {
        change: crate::track_table_panel::TrackTableQueryChange,
    },
    /// Whether the operations to come record their finer stages.
    GetTimingDetail,
    /// The same switch the Action Log toolbar's **Detailed timing** checkbox
    /// throws, and through the same call, so the level cannot be raised
    /// without the window saying who raised it.
    ///
    /// This decides what gets *recorded*; `GetActionLog`'s `detail` asks for
    /// what was.
    SetTimingDetail {
        enabled: bool,
    },
    SetView {
        view: ViewCommand,
        /// Ease into the view over the viewer's usual transition rather than
        /// jumping there.
        animate: bool,
    },
    GetWindowLayout,
    SetWindowLayout {
        /// The document as it arrived, unparsed, so that one the viewer will
        /// not accept is a *domain* error in the layout parser's own words —
        /// path and all — rather than a malformed request.
        document: Value,
    },
    ShowPanel {
        panel: crate::dock::Tab,
    },
    HidePanel {
        panel: crate::dock::Tab,
    },
    /// Close the window and end the viewer, as File ▸ Quit does.
    Quit {
        /// Quit even when a reconstruction has changes that are not on disk,
        /// losing them, where File ▸ Quit would ask first. The wire's
        /// `force_quit_no_confirmation_no_save`.
        discard_unsaved: bool,
    },
    /// One node's version list, its cursor, and what a save would find.
    GetReconstructionHistory {
        reconstruction_label: String,
    },
    Undo {
        reconstruction_label: String,
    },
    Redo {
        reconstruction_label: String,
    },
    /// The Edit History panel's jump, by the serial the panel and the log
    /// spell (`"v12"`).
    JumpToVersion {
        reconstruction_label: String,
        serial: String,
    },
    /// Write the node out: over its own path when the call named none, and to
    /// a named path otherwise, which re-points the node at it.
    SaveReconstruction {
        reconstruction_label: String,
        path: Option<PathBuf>,
        /// Write a minimal copy to `path` instead, leaving the node as it is.
        minimal: bool,
        /// State the `workspace.relative_path` the file records, rather than
        /// measuring it; needs `path`.
        workspace_path: Option<String>,
    },
    /// Write one point as a patch file at a path, as the point menus'
    /// *Save Patch...* does after its dialog.
    SavePointPatch {
        reconstruction_label: String,
        point: crate::goto_point::PointQuery,
        path: PathBuf,
    },
    DeletePoint {
        reconstruction_label: String,
        point: crate::goto_point::PointQuery,
    },
    /// Delete a stored measurement: a direct edit of the reconstruction.
    DeleteMeasurement {
        reconstruction_label: String,
        measurement_kind: crate::measurements::MeasurementKind,
        measurement_index: usize,
    },
    /// Delete a stored annotation: a direct edit of the reconstruction.
    DeleteAnnotation {
        reconstruction_label: String,
        annotation_kind: crate::annotations::AnnotationKind,
        annotation_index: usize,
    },
    /// Put a stored annotation on the bench and focus it, or focus its item
    /// where it is on the bench already.
    PutAnnotationOnBench {
        reconstruction_label: String,
        annotation_kind: crate::annotations::AnnotationKind,
        annotation_index: usize,
    },
    /// Start a new edge item with one vertex, at a pixel of a camera image
    /// with its tangent and side flags, and focus it.
    CreateBenchEdge {
        reconstruction_label: String,
        camera_image: CameraImageSel,
        pixel: [f64; 2],
        tangent: [f64; 2],
        surface_left: bool,
        surface_right: bool,
    },
    /// Write an annotation item into the node's reconstruction. `None` is the
    /// focused item.
    CommitBenchAnnotation {
        reconstruction_label: String,
        item: Option<String>,
    },
    /// Add a vertex to an edge item, at the end or at the index `vertex`.
    /// With no `tangent` the vertex takes the offered one; with no flags,
    /// those of the vertex before it. `item` `None` is the focused item, here
    /// and in the seven step commands below.
    AddBenchEdgeVertex {
        reconstruction_label: String,
        item: Option<String>,
        vertex: Option<usize>,
        camera_image: CameraImageSel,
        pixel: [f64; 2],
        tangent: Option<[f64; 2]>,
        sides: Option<sfmtool_core::bench::EdgeSides>,
    },
    /// Move a vertex of an edge item to a pixel of a camera image, with its
    /// tangent there where the image is another one.
    SetBenchEdgeVertex {
        reconstruction_label: String,
        item: Option<String>,
        vertex: usize,
        camera_image: CameraImageSel,
        pixel: [f64; 2],
        tangent: Option<[f64; 2]>,
    },
    /// Set the tangent of one vertex of an edge item.
    SetBenchEdgeVertexTangent {
        reconstruction_label: String,
        item: Option<String>,
        vertex: usize,
        tangent: [f64; 2],
    },
    /// Set the two side flags of one vertex of an edge item.
    SetBenchEdgeVertexSides {
        reconstruction_label: String,
        item: Option<String>,
        vertex: usize,
        surface_left: bool,
        surface_right: bool,
    },
    /// Set the two side flags of every vertex of an edge item.
    SetBenchEdgeSides {
        reconstruction_label: String,
        item: Option<String>,
        surface_left: bool,
        surface_right: bool,
    },
    /// Put the vertices of an edge item in the opposite order, each tangent
    /// negated and each pair of flags exchanged.
    ReverseBenchEdge {
        reconstruction_label: String,
        item: Option<String>,
    },
    /// Take one vertex out of an edge item.
    RemoveBenchEdgeVertex {
        reconstruction_label: String,
        item: Option<String>,
        vertex: usize,
    },
    /// Set an annotation item's own label, the one the file stores.
    SetBenchAnnotationLabel {
        reconstruction_label: String,
        item: Option<String>,
        label: String,
    },
    /// Put a stored measurement on the bench and focus it, or focus its item
    /// where it is on the bench already.
    PutMeasurementOnBench {
        reconstruction_label: String,
        measurement_kind: crate::measurements::MeasurementKind,
        measurement_index: usize,
    },
    /// Start a new measurement item at a pixel of a camera image and focus
    /// it.
    CreateBenchMeasurement {
        reconstruction_label: String,
        camera_image: CameraImageSel,
        pixel: [f64; 2],
    },
    /// Whether Measurement View's Auto-Commit is ticked.
    GetMeasurementAutoCommit,
    /// Tick or clear Measurement View's Auto-Commit, through the call the
    /// checkbox makes, so a tick commits what the focused item holds
    /// uncommitted.
    SetMeasurementAutoCommit {
        enabled: bool,
    },
    /// Write a measurement item into the node's reconstruction. `None` is the
    /// focused item.
    CommitBenchMeasurement {
        reconstruction_label: String,
        item: Option<String>,
    },
    /// Set a measurement item's own label. `None` is the focused item.
    SetBenchMeasurementLabel {
        reconstruction_label: String,
        item: Option<String>,
        label: String,
    },
    /// Move one endpoint of a measurement item to an image and a pixel.
    /// `None` is the focused item.
    SetBenchMeasurementEndpoint {
        reconstruction_label: String,
        item: Option<String>,
        endpoint: crate::measurements::EndpointSide,
        camera_image: CameraImageSel,
        pixel: [f64; 2],
    },
    /// Set a measurement item's stated distance from text. `None` is the
    /// focused item.
    SetBenchMeasurementDistance {
        reconstruction_label: String,
        item: Option<String>,
        distance: String,
    },
    /// Delete many points of one reconstruction as one version.
    DeletePoints {
        reconstruction_label: String,
        points: Vec<u32>,
    },
    /// Re-solve one point from its own observations, at the poses and the
    /// lenses the reconstruction already holds, by the fit `fit` names.
    RetriangulatePoint {
        reconstruction_label: String,
        point: crate::goto_point::PointQuery,
        fit: crate::state::edits::RetriangulateFit,
    },
    /// Re-solve every point of one node the same way.
    RetriangulateAllPoints {
        reconstruction_label: String,
        fit: crate::state::edits::RetriangulateFit,
    },
    /// Fit every point of one node to the render of its reference
    /// observation, as Track View's Fit and Commit do for one track.
    RefitAllPoints {
        reconstruction_label: String,
    },
    /// Add a measured patch between each pair of one node's neighbouring
    /// patch surfaces that look like one surface and overlap little.
    FillSurfaceGaps {
        request: fill_surface_gaps::FillSurfaceGapsRequest,
    },
    /// The report of the run of Fill Surface Gaps behind the version at one
    /// node's cursor, its fill-ins worst first.
    GetFillSurfaceGapsReport {
        reconstruction_label: String,
        page: fill_surface_gaps::ReportPage,
    },
    /// Run an op of `sfmtool-ops` on one node, at the settings the call gives:
    /// what the tool of every op `AppState::start_op` takes parses to.
    RunOp {
        reconstruction_label: String,
        op: crate::state::edits::ConfiguredOp,
    },
    /// What the op run that made one version of a node reported, with the
    /// records of `points` in its values per point.
    GetOpValues {
        reconstruction_label: String,
        /// The version, as `"v12"`; the newest an op run made where `None`.
        serial: Option<String>,
        points: Vec<crate::goto_point::PointQuery>,
    },
    DeleteCameraImage {
        reconstruction_label: String,
        camera_image: CameraImageSel,
    },
    /// Put one camera image at a pose, as one version of its reconstruction.
    ///
    /// The pose is world-from-camera in the reconstruction's own frame, in the
    /// pieces the wire carries them: a rotation quaternion and a camera centre.
    MoveCameraImage {
        reconstruction_label: String,
        camera_image: CameraImageSel,
        rotation_wxyz: [f64; 4],
        translation: [f64; 3],
    },
    ResectCameraImage {
        reconstruction_label: String,
        camera_image: CameraImageSel,
    },
    /// Add one camera image's observations of the points it sees and does not
    /// observe, as one version of its reconstruction.
    AddCameraImageToTracks {
        reconstruction_label: String,
        camera_image: CameraImageSel,
    },
    /// Append photographs of the workspace to one reconstruction as images
    /// without poses, as one version, each with the camera it names or the
    /// one the camera rule chooses.
    AddCameraImages {
        reconstruction_label: String,
        images: Vec<sfmtool_core::reconstruction::add_images::ImageToAdd>,
    },
    /// Put one reconstruction's images in the image name order, as one
    /// version: its Sort Images by Name.
    SortCameraImagesByName {
        reconstruction_label: String,
    },
    /// Name the `sfmtool` feature tool in one reconstruction's workspace
    /// definition, as one version: its Switch SIFT Extraction to sfmtool.
    SwitchSiftExtraction {
        reconstruction_label: String,
    },
    /// The photographs `add_camera_images` would be offered for one
    /// reconstruction, as its Add Images dialog lists them.
    ListCameraImageCandidates {
        reconstruction_label: Option<String>,
    },
    /// Bundle-adjust one node. `release_focal`, `release_distortion`,
    /// `release_principal_point`, `release_image_focal`,
    /// `release_image_principal_point`, `release_image_radial_bspline` and
    /// `release_image_rolling_shutter` are the release every camera takes, and
    /// `rolling_shutter_scanlines` the scanlines every camera's rates are
    /// solved on, `None` for each camera's stored setting or `Unknown`;
    /// `cameras` overrides them camera by camera. `free_points_cross` is the
    /// adjustment's `free_points` switch, `decision_steps` whether the
    /// decision steps run between solves, and `image_prior` the widths of the
    /// prior on the per-image releases.
    BundleAdjust {
        reconstruction_label: String,
        release_focal: bool,
        release_distortion: bool,
        release_principal_point: bool,
        release_image_focal: bool,
        release_image_principal_point: bool,
        release_image_radial_bspline: bool,
        release_image_rolling_shutter: bool,
        rolling_shutter_scanlines:
            Option<sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice>,
        cameras: Vec<CameraReleaseOverride>,
        free_points_cross: bool,
        decision_steps: bool,
        image_prior: sfmtool_core::geometry::ImagePriorOptions,
    },
    /// Switch one camera of a node to a model fitted to it, as one version: a
    /// change of model, or, for a spline camera switched to its own model, a
    /// refit of its spline to a new coefficient count or domain end.
    SwitchCameraModel {
        reconstruction_label: String,
        request: crate::state::edits::SwitchCameraModelRequest,
    },
    /// `switch_camera_model { proposal: true }`: apply the camera model
    /// proposal open on the node, as its Apply does. `camera` is the
    /// `camera_intrinsics_index` the call named, if it named one, which must be
    /// the proposal's.
    ApplyCameraModelProposal {
        reconstruction_label: String,
        camera: Option<usize>,
    },
    /// Open or refit a camera model proposal on one camera, as the Camera
    /// Intrinsics panel's `Switch Model…` does. Every field of the request but
    /// the camera is `None` where the call left it out.
    ProposeCameraModel {
        reconstruction_label: String,
        request: crate::state::edits::SwitchCameraModelRequest,
        /// Tick or clear Preview retriangulation; `None` leaves it.
        preview_retriangulation: Option<bool>,
        /// Step the preview's blend (`true`) or set it to its goal at once;
        /// `None` leaves it.
        animate: Option<bool>,
    },
    /// Drop the proposal open on the node, as its Cancel does.
    CancelCameraModelProposal {
        reconstruction_label: String,
    },
    /// Convert one node's observations from `sift_files` to
    /// `embedded_patches`, then render bitmaps from readable photographs
    /// without photometric adaptation.
    ConvertToEmbeddedPatches {
        reconstruction_label: String,
    },
    /// Give every point of one node an unmeasured patch surface, as one
    /// version.
    ConvertToPatchSurfaces {
        reconstruction_label: String,
    },
    /// Discard one node's patch surfaces, measured ones included, as one
    /// version.
    DropPatchSurfaces {
        reconstruction_label: String,
    },
    /// Calibrate one node's colour model jointly from its photographs, as one
    /// version.
    CalibrateColourModel {
        reconstruction_label: String,
    },
    /// Calibrate the images of one node's colour model that are not
    /// calibrated, against its calibrated records, as one version.
    CalibrateUncalibratedImages {
        reconstruction_label: String,
    },
    /// Reset one node's colour model to the identity model, as one version.
    DropColourModel {
        reconstruction_label: String,
    },
    /// Judge every view of one node by colour through its colour model and
    /// retire those that differ over too much of their patch, as one version.
    ClearInconsistentColour {
        reconstruction_label: String,
    },
    /// One node's bench: the items, their kinds, origins, stages and counts,
    /// and the focused item when it is on that bench.
    GetBench {
        reconstruction_label: String,
    },
    /// One track on it, with every observation's provenance, verdict and
    /// measurements.
    GetBenchTrack {
        reconstruction_label: String,
        /// `None` is the focused item, which is what a bench panel's gesture
        /// means when it names no item.
        track: Option<String>,
    },
    /// Start a cluster-stage track from a place in one camera image.
    CreateBenchCluster {
        reconstruction_label: String,
        camera_image: CameraImageSel,
        seed: crate::bench::Seed,
        /// The label to put the item on the bench under, before the `" (n)"`
        /// suffix a taken label gets; `None` mints one.
        label: Option<String>,
    },
    /// Put a point of the reconstruction on the bench as a track-stage track.
    CreateBenchTrack {
        reconstruction_label: String,
        point: crate::goto_point::PointQuery,
        /// The label to put the item on the bench under, before the `" (n)"`
        /// suffix a taken label gets; `None` mints one.
        label: Option<String>,
    },
    /// Put many points of one reconstruction on the bench as track-stage
    /// tracks, as one version.
    CreateBenchTracks {
        reconstruction_label: String,
        /// Each point, with the label to put its item on the bench under
        /// before the `" (n)"` suffix a taken label gets; `None` mints one.
        points: Vec<(crate::goto_point::PointQuery, Option<String>)>,
    },
    /// Build a track at a pixel of one camera image, put it on the bench and
    /// commit it, on a worker: Image Detail's *Create Track Here*.
    CreateTrackAtPixel {
        reconstruction_label: String,
        camera_image: CameraImageSel,
        /// Where, in that image's own pixels.
        pixel: [f64; 2],
        /// The label to put the item on the bench under, before the `" (n)"`
        /// suffix a taken label gets; `None` mints one.
        label: Option<String>,
    },
    /// Find the tracks near a pixel of one camera image, put them on the bench
    /// and commit the new ones, on a worker: Image Detail's *Find Nearby
    /// Tracks*.
    FindNearbyTracks {
        reconstruction_label: String,
        camera_image: CameraImageSel,
        /// Where, in that image's own pixels.
        pixel: [f64; 2],
        /// Whether the tracks that are not existing points are committed.
        commit: bool,
        /// The group label, in place of `<stem>@<x>,<y>`.
        label: Option<String>,
    },
    /// Focus one item on a node's bench: the item Track View edits. No
    /// version.
    FocusBenchItem {
        reconstruction_label: String,
        item: String,
    },
    /// Leave no item focused, every item staying on its bench: Track View's
    /// *Edit* box cleared. No version, and no node named, since there is one
    /// focused item for the viewer.
    UnfocusBenchItem,
    RenameBenchItem {
        reconstruction_label: String,
        item: String,
        /// The label it should take.
        label: String,
    },
    DiscardBenchItem {
        reconstruction_label: String,
        item: String,
    },
    /// Put a copy of one item on the bench beside it. A copy has no origin, so
    /// a commit of it creates a point rather than replacing one.
    DuplicateBenchItem {
        reconstruction_label: String,
        /// Omitted means the focused item.
        item: Option<String>,
    },
    AddBenchTrackObservation {
        reconstruction_label: String,
        track: Option<String>,
        camera_image: CameraImageSel,
        seed: crate::bench::Seed,
    },
    /// Move the track-stage patch, by a displacement on its own axes or to a
    /// pixel of one photograph. Every sighting follows.
    TranslateBenchPatch {
        reconstruction_label: String,
        track: Option<String>,
        /// Exactly one of the two ways to name where it goes.
        to: TranslateTarget,
    },
    /// Resize the track-stage patch, by a world half-length or to a pixel of
    /// one photograph.
    ResizeBenchPatch {
        reconstruction_label: String,
        track: Option<String>,
        /// Exactly one of the two ways to name the size.
        to: ResizeTarget,
    },
    /// Put one edge of a cluster sighting's parallelogram under a pixel, with
    /// the opposite edge left where it is.
    ResizeBenchShape {
        reconstruction_label: String,
        track: Option<String>,
        /// The observation whose parallelogram is being dragged.
        observation: usize,
        /// Which edge of its square.
        edge: sfmtool_core::bench::Edge,
        /// Where its midpoint should land, in that image's own px.
        pixel: [f64; 2],
    },
    /// Turn the track-stage patch about its own outward normal.
    SpinBenchPatch {
        reconstruction_label: String,
        track: Option<String>,
        /// How far, positive about the patch's outward normal.
        angle_deg: f64,
    },
    /// Turn one cluster sighting's parallelogram in its own image's pixels.
    SpinBenchShape {
        reconstruction_label: String,
        track: Option<String>,
        /// The observation whose shape turns.
        observation: usize,
        /// How far, positive from `+x` toward `+y` of the image raster.
        angle_deg: f64,
    },
    /// Turn the track-stage patch to face a new outward normal. The centre
    /// does not move, so no keypoint does.
    TiltBenchPatch {
        reconstruction_label: String,
        track: Option<String>,
        /// The outward normal wanted, in the reconstruction's own coordinates.
        normal: [f64; 3],
    },
    /// Put one observation's own sighting at a pixel, by hand.
    SightBenchObservation {
        reconstruction_label: String,
        track: Option<String>,
        /// The observation's position in the track's list.
        observation: usize,
        /// Where, in that observation's own image's px.
        pixel: [f64; 2],
    },
    /// Give one cluster sighting its affine shape outright.
    ShapeBenchObservation {
        reconstruction_label: String,
        track: Option<String>,
        /// The observation's position in the track's list.
        observation: usize,
        /// Keypoint-frame units to that image's pixels.
        shape: [[f64; 2]; 2],
    },
    /// Set one observation's verdict by hand, which pins it.
    SetBenchObservationVerdict {
        reconstruction_label: String,
        track: Option<String>,
        /// The observation's position in the track's list.
        observation: usize,
        verdict: sfmtool_core::bench::Verdict,
    },
    /// Pin the named observations at the verdicts they have, moving none.
    PinBenchObservations {
        reconstruction_label: String,
        track: Option<String>,
        rows: PinRows,
    },
    /// Clear the pins of the named observations and let the bars decide them
    /// together.
    UnpinBenchObservations {
        reconstruction_label: String,
        track: Option<String>,
        rows: PinRows,
    },
    /// Make one observation the track's reference and pin it.
    SetBenchTrackReference {
        reconstruction_label: String,
        track: Option<String>,
        /// The observation's position in the track's list.
        observation: usize,
    },
    /// Set the track's bars and paint the proposed verdicts onto its unpinned
    /// observations, which is the one gesture the panel's button is.
    ApplyBenchTrackThresholds {
        reconstruction_label: String,
        track: Option<String>,
        thresholds: ThresholdChange,
    },
    /// Move the named observations onto a second track beside this one.
    SplitBenchTrack {
        reconstruction_label: String,
        track: Option<String>,
        observations: Vec<usize>,
    },
    /// Replace the selected observations of the focused item: Track View's
    /// highlighted rows. An empty list clears them.
    SelectBenchObservations {
        reconstruction_label: String,
        /// `None` is the focused item; a named one must be it.
        track: Option<String>,
        observations: Vec<usize>,
    },
    /// Write the track into the node's reconstruction.
    CommitBenchTrack {
        reconstruction_label: String,
        track: Option<String>,
    },
    /// Fit the track at the stage it is in, on a worker: the step that moves
    /// it, and which ends by reading its own result.
    FitBenchTrack {
        reconstruction_label: String,
        track: Option<String>,
        /// The noise level to classify at, in place of the measured one.
        sigma_px: Option<f64>,
    },
    /// Turn the track's patch to an estimated normal, on a worker.
    FitBenchTrackNormal {
        reconstruction_label: String,
        track: Option<String>,
        step: crate::normal_step::NormalStep,
    },
    /// Move the track between its two representations, on a worker.
    SetBenchTrackStage {
        reconstruction_label: String,
        track: Option<String>,
        stage: sfmtool_core::bench::StageKind,
        /// The noise level the upgrade classifies at, in place of the measured one.
        sigma_px: Option<f64>,
    },
    /// Ask the node's SIFT index which other photographs hold the patch
    /// around one observation, and add each `out` and unpinned, on a worker.
    SearchBenchTrackDescriptors {
        reconstruction_label: String,
        track: Option<String>,
        /// Which observation to search from, by its position in
        /// `get_bench_track`'s list.
        observation: usize,
        /// The constellation's radius in the searched image's own pixels, or
        /// `None` for the radius that holds about fifty of its keypoints.
        radius_px: Option<f64>,
        /// Fewest agreeing correspondences an image needs, or `None` for the
        /// query's own bar.
        min_inliers: Option<usize>,
    },
    /// Project the track's patch into every camera of the node and add each
    /// photometrically admitted photograph, `out` and unpinned, on a worker.
    SearchBenchTrackGeometry {
        reconstruction_label: String,
        track: Option<String>,
        /// Which observation supplies the reference appearance, by its
        /// position in `get_bench_track`'s list.
        observation: usize,
    },
    /// The settings of one alternative of a tool's setting that is a choice.
    /// The parse has already looked it up, so it names one there is.
    GetChoiceSettings {
        /// The tool that takes the setting.
        tool: String,
        /// The dotted path of the setting.
        setting: String,
        /// The alternative, after those chosen on the way to it.
        choice: String,
    },
    /// What each queue is running and what each ran last, or, with an
    /// `operation_id`, what became of that one task.
    GetBackgroundTasks {
        /// The task asked after, running or finished, or `None` for both
        /// queues.
        operation_id: Option<u64>,
    },
    /// Ask running background tasks to stop: the ones named, or every one.
    CancelBackgroundTasks {
        /// The tasks to stop, or `None` for every running task.
        operation_ids: Option<Vec<u64>>,
    },
    /// A picture of the presented window, or of one panel's body cropped from
    /// it.
    ///
    /// `hud: false` is only reachable with `panel: Some(Tab::Viewer3D)`; the
    /// parse refuses it anywhere else, because no other panel has a picture
    /// underneath what is drawn on it.
    ///
    /// `crop` is a rectangle of the target `[x, y, width, height]` in its
    /// physical pixels, applied before `max_dimension`. `widgets` adds the
    /// `get_widgets` listing of the same target and crop, from the frame the
    /// picture is of; the parse refuses it with `hud: false`.
    Screenshot {
        panel: Option<crate::dock::Tab>,
        hud: bool,
        max_dimension: Option<u32>,
        crop: Option<[u32; 4]>,
        widgets: bool,
    },
    /// Every widget egui drew in the window, or in one panel's body, with the
    /// dialogs and menus drawn above them.
    GetWidgets {
        panel: Option<crate::dock::Tab>,
        crop: Option<[u32; 4]>,
    },
    /// Pointer or keyboard input into the window: `click`, `hover`, `drag`,
    /// `scroll`, `press_key` and `type_text`, delivered over the next few
    /// frames as the events a real mouse and keyboard make.
    Input(input::InputCommand),
}

/// How a tool named a camera image: by its index in the reconstruction, or by
/// the `.sfmr` relative path that is its name.
///
/// Both, because the surface hands out both — a track observation reports an
/// index, a `list_camera_images` row reports both — and an agent arrives
/// holding whichever it last read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CameraImageSel {
    Index(usize),
    Name(String),
}

/// What `close_reconstruction` was asked to close.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CloseTarget {
    One(String),
    All,
}

/// How much of the selection `clear_selection` drops.
///
/// Follows the viewer's own rule that dismissing a photograph says nothing
/// about the lens: [`SelectionScope::CameraImage`] leaves the intrinsics
/// selected, exactly as `AppState::select_image(None)` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectionScope {
    All,
    CameraImage,
    CameraIntrinsics,
    Point,
}

/// A `set_reconstruction_display` request: every field is one of `SceneNode`'s
/// own, and every `None` is left alone.
///
/// `tint` is doubly optional on purpose. The outer `None` is "the call did not
/// mention the tint"; the inner `None` is "clear it back to the node's own
/// colors", which is what a JSON `null` asks for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DisplayChange {
    pub(crate) visible: Option<bool>,
    pub(crate) interactive: Option<bool>,
    pub(crate) show_points: Option<bool>,
    pub(crate) show_camera_images: Option<bool>,
    pub(crate) point_style: Option<crate::scene::PointStyle>,
    pub(crate) show_points_at_infinity: Option<bool>,
    pub(crate) tint: Option<Option<String>>,
}

/// A `set_image_detail_display` request: the Image Detail panel's controls,
/// with every field a call did not name left alone.
///
/// The feature overlay and its filters at the top level and the intrinsics
/// layer in a sub-struct, which is the shape of the document on the wire and
/// the shape of the toolbar it drives.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ImageDetailDisplayChange {
    pub(crate) overlay_mode: Option<crate::state::OverlayMode>,
    /// Doubly optional: the outer `None` is "the call did not mention the
    /// cap", the inner one is "lift it", which is what a JSON `null` asks for.
    pub(crate) max_features: Option<Option<usize>>,
    pub(crate) feature_size_px: Option<display::FeatureSize>,
    pub(crate) tracked_only: Option<bool>,
    pub(crate) show_all_measurements: Option<bool>,
    pub(crate) intrinsics: IntrinsicsChange,
}

/// A `set_viewer_3d_display` request: the fields it named with the value for
/// each, in the document's order, and the tool when it named one. A field the
/// call did not name is not in it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Viewer3dDisplayChange {
    pub(crate) fields: Vec<(
        crate::viewer_3d::display::Field,
        crate::viewer_3d::display::FieldValue,
    )>,
    pub(crate) tool: Option<crate::viewer_3d::brush::Tool>,
}

/// A `set_image_detail_view` request: which photograph to look at, the one
/// thing to look at in it, and how close.
///
/// The photograph is doubly implied on purpose. A call that names one selects
/// it; a call that names none looks in the one already selected -- except where
/// the target itself names a photograph, which `bench_observation` does, and
/// then that is the one selected. So an agent walking a bench track's
/// observations names only the observation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ImageDetailViewRequest {
    pub(crate) reconstruction_label: Option<String>,
    pub(crate) camera_image: Option<CameraImageSel>,
    pub(crate) target: ImageDetailTarget,
    /// The magnification to look at the target at, where the target takes one.
    /// Absolute, with 1.0 the fit; clamped to the panel's range, and the reply
    /// says where it landed.
    pub(crate) zoom: Option<f32>,
}

/// The one thing a `set_image_detail_view` call asks to look at.
///
/// An enum rather than optional fields, as [`ViewCommand`] is: these are
/// intents with different arithmetic behind them, and a call carrying two of
/// them has asked two questions.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ImageDetailTarget {
    /// A place in the photograph's own pixels, brought to the panel centre.
    Pixel([f32; 2]),
    /// A rectangle of the photograph, `[x0, y0, x1, y1]` in its own pixels,
    /// fitted to the panel. The one target that settles the zoom itself.
    Rect([f32; 4]),
    /// A 3D point, at its observation in the photograph being looked at.
    Point(crate::goto_point::PointQuery),
    /// A `.sift` feature of that photograph, by its index in the file.
    Feature(u32),
    /// One observation of a bench track, which names its own photograph.
    BenchObservation {
        /// `None` is the focused item, as everywhere else on the bench.
        track: Option<String>,
        /// Its position in the track's observation list.
        observation: usize,
    },
    /// The whole photograph: zoom 1, centred.
    Fit,
}

/// The `intrinsics` sub-block of an [`ImageDetailDisplayChange`].
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct IntrinsicsChange {
    pub(crate) enabled: Option<bool>,
    pub(crate) axes: Option<bool>,
    pub(crate) rings: Option<bool>,
    pub(crate) distortion: Option<bool>,
    /// Doubly optional, as `max_features` is: an explicit `null` is "back to
    /// the automatic scale".
    pub(crate) distortion_scale: Option<Option<f32>>,
    pub(crate) grid_cols: Option<usize>,
    pub(crate) field: Option<crate::state::FieldMode>,
    pub(crate) axes_on_current_model: Option<bool>,
}

/// An `apply_bench_track_thresholds` request: the bars the painting judges an
/// observation against, with every bar a call did not name left where the track
/// has it.
///
/// Left where the track has it rather than reset to the default, because the
/// bars are the track's own state and a call that moves one bar has said
/// nothing about the others. The panel's sliders are the same statement
/// made with a hand, and they start from the same place.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ThresholdChange {
    pub(crate) min_zncc: Option<f64>,
    pub(crate) min_zncc_middle: Option<f64>,
    pub(crate) cluster_min_zncc: Option<f64>,
    pub(crate) cluster_min_zncc_middle: Option<f64>,
    pub(crate) max_shift_px: Option<f64>,
    pub(crate) max_zncc_self_similarity_radius: Option<f64>,
    pub(crate) max_projection_error_px: Option<f64>,
    pub(crate) geometry_search_min_relative_zncc: Option<f64>,
    pub(crate) geometry_search_min_relative_zncc_long_move: Option<f64>,
}

impl ThresholdChange {
    /// `thresholds` with the bars this call named moved.
    pub(super) fn applied_to(
        &self,
        thresholds: &sfmtool_core::bench::Thresholds,
    ) -> sfmtool_core::bench::Thresholds {
        let mut next = thresholds.clone();
        if let Some(value) = self.min_zncc {
            next.min_zncc = value;
        }
        if let Some(value) = self.min_zncc_middle {
            next.min_zncc_middle = value;
        }
        if let Some(value) = self.cluster_min_zncc {
            next.cluster_min_zncc = value;
        }
        if let Some(value) = self.cluster_min_zncc_middle {
            next.cluster_min_zncc_middle = value;
        }
        if let Some(value) = self.max_shift_px {
            next.max_shift_px = value;
        }
        if let Some(value) = self.max_zncc_self_similarity_radius {
            next.max_zncc_self_similarity_radius = value;
        }
        if let Some(value) = self.max_projection_error_px {
            next.max_projection_error_px = value;
        }
        if let Some(value) = self.geometry_search_min_relative_zncc {
            next.geometry_search_min_relative_zncc = value;
        }
        if let Some(value) = self.geometry_search_min_relative_zncc_long_move {
            next.geometry_search_min_relative_zncc_long_move = value;
        }
        next
    }
}

/// How `translate_bench_patch` named where the patch goes.
///
/// One enum and not a bag of optional fields, because these are two *intents*
/// and not two spellings of one: a displacement on the patch's own axes is a
/// statement out in the world, where the normal part is a statement about depth
/// no sighting could make, and a pixel is a statement in one photograph. A
/// call carrying both would have no answer, so the wire takes exactly one.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum TranslateTarget {
    /// `[u, v, n]` on the patch's own orthonormal axes, in scene units.
    By([f64; 3]),
    /// A pixel of one photograph, which the centre of the square drawn there
    /// lands under.
    Pixel {
        /// The photograph the pixel is in, and so the square it is read
        /// against.
        viewpoint: ViewpointSel,
        /// Where, in that image's own px.
        pixel: [f64; 2],
    },
}

/// Which observations `pin_bench_observations` and `unpin_bench_observations`
/// name.
///
/// A pin or an unpin may name several rows, or all of them, because it moves
/// their pins together in one step. One row named by `observation` is kept
/// apart from a list of one, because the reply answers it in the single form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PinRows {
    /// One observation, by its position in the track's list.
    One(usize),
    /// Several, by their positions.
    Listed(Vec<usize>),
    /// Every observation of the track.
    All,
}

/// Which photograph a pixel form names its pixel in: the wire's spelling of
/// `sfmtool_core::bench::Viewpoint`.
///
/// Either an observation, whose image shows the patch slid across its line of
/// sight onto its keypoint's ray, or a camera image in either of its two spellings, which
/// shows the
/// patch as it stands: the ghost outline's square in an image the track has no
/// sighting in. The camera image is resolved against the node when the call
/// runs, as every other `camera_image` is.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ViewpointSel {
    /// An observation of the track, by its position in the track's list.
    Observation(usize),
    /// A camera image of the reconstruction.
    CameraImage(CameraImageSel),
}

/// How `resize_bench_patch` named the size, for the reason
/// [`TranslateTarget`] is an enum.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ResizeTarget {
    /// A world half-length, with the edge that moves or `None` for both about a
    /// held centre.
    HalfLength {
        /// The new half-length, in the reconstruction's own units.
        half_length: f64,
        /// Which edge moves, the far one held.
        moved_edge: Option<sfmtool_core::bench::Edge>,
    },
    /// One edge of the outline drawn in a photograph, put under a pixel.
    Pixel {
        /// The photograph whose outline is being dragged.
        viewpoint: ViewpointSel,
        /// Which edge of the patch's square.
        edge: sfmtool_core::bench::Edge,
        /// Where its midpoint should land, in that image's own px.
        pixel: [f64; 2],
    },
}

/// The things `set_view` can be asked for.
///
/// One enum rather than a bag of optional fields, because these are *intents*
/// and not representations: "frame the scene" and "put the camera exactly
/// here" are different questions, and a call that carried both would have no
/// answer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ViewCommand {
    /// Frame everything drawn, or one named reconstruction.
    Fit {
        reconstruction_label: Option<String>,
    },
    /// Look through a camera image, as double-click and `Z` do.
    LookThrough {
        reconstruction_label: Option<String>,
        camera_image: CameraImageSel,
    },
    /// Leave camera-view mode, keeping the camera where it is.
    ExitCameraView,
    /// Bring a 3D point to the middle of the viewport, turning first when it
    /// is far from the middle: a double-click on a tracked feature in Image
    /// Detail. A point at infinity is turned toward.
    Point(crate::goto_point::PointQuery),
    /// Look through the camera image of one observation of a bench track,
    /// turned toward it: a double-click on a Track View row.
    BenchObservation {
        reconstruction_label: Option<String>,
        /// `None` is the focused item.
        track: Option<String>,
        /// Its position in `get_bench_track`'s list.
        observation: usize,
    },
    /// The explicit camera, in whatever pieces the call carried.
    Place(Placement),
    /// The field of view alone.
    Fov { fov_short_axis_deg: f64 },
    /// A move, a turn and an orbit from where the view stands, applied in
    /// that order, any of them absent.
    Relative(RelativeView),
}

impl ViewCommand {
    /// Whether this form leaves camera view, and so ends a Move Camera lock
    /// before it runs, as `,` and `.` do.
    ///
    /// Two forms keep camera view: the field of view alone, and a relative
    /// form that only turns. A turn is the free look a drag in camera view
    /// makes, which leaves the camera where it is.
    pub(crate) fn leaves_camera_view(&self) -> bool {
        match self {
            ViewCommand::Fov { .. } => false,
            ViewCommand::Relative(relative) => {
                relative.movement.is_some() || relative.orbit.is_some()
            }
            _ => true,
        }
    }
}

/// `set_view`'s relative forms, as one call carried them.
///
/// One command rather than three, because the forms may ride together and the
/// order they are applied in is part of what the call means: see
/// `view::relative` for the order and why.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct RelativeView {
    /// `move`, the distances along the level axes.
    pub(crate) movement: Option<Movement>,
    /// `turn`, the camera turned in place.
    pub(crate) turn: Option<Angles>,
    /// `orbit`, the camera swung around the orbit target.
    pub(crate) orbit: Option<Angles>,
    pub(crate) fov_short_axis_deg: Option<f64>,
}

/// `set_view`'s `move`: distances forward, right and up along the level axes
/// (`ViewportCamera::move_level`), in `unit` or, without one, in the view's own
/// unit.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Movement {
    pub(crate) forward: f64,
    pub(crate) right: f64,
    pub(crate) up: f64,
    /// One of `sfmtool_core::WORLD_SPACE_UNITS`, checked at the parse.
    pub(crate) unit: Option<&'static str>,
}

/// `set_view`'s `turn` and `orbit`: two angles in degrees. A positive yaw is
/// counter-clockwise about `world_up` seen from above, and a positive pitch
/// turns toward `world_up` -- the view direction for a turn, so the camera
/// looks up, and the camera's bearing from the target for an orbit, so the
/// camera rises.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Angles {
    pub(crate) yaw_deg: f64,
    pub(crate) pitch_deg: f64,
}

/// The explicit camera -- a position, an orientation and a target distance --
/// as the pieces one call carried.
///
/// Every field is optional and every absent one is preserved from the standing
/// view, which is what makes the look-at form (`position` with `target`), the
/// exact form (`quaternion_wxyz` with its companions) and a single piece on
/// its own the same command with different fields filled in, rather than three
/// commands that would each need their own placement arithmetic.
///
/// Which combinations determine a camera at all is settled in
/// [`tools::parse`], which sees what the call named; what a combination means
/// is settled in `view::set_view`, which sees the view it is changing.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Placement {
    pub(crate) position: Option<[f64; 3]>,
    pub(crate) target: Option<[f64; 3]>,
    pub(crate) forward: Option<[f64; 3]>,
    pub(crate) quaternion_wxyz: Option<[f64; 4]>,
    pub(crate) target_distance: Option<f64>,
    pub(crate) up: Option<[f64; 3]>,
    pub(crate) world_up: Option<[f64; 3]>,
    pub(crate) fov_short_axis_deg: Option<f64>,
}

/// A tool's refusal: everything the viewer can say no to, in the style its own
/// status line uses — what was asked, and what is actually there.
///
/// Distinct from a protocol error. This becomes a `CallToolResult` with
/// `isError: true`, which tells the client the request was well-formed and the
/// *viewer* declined; a malformed request never reaches [`apply_with_window`] at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolError(pub(crate) String);

impl ToolError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// What a tool produced.
///
/// Two shapes rather than one, because `screenshot` answers with a picture and
/// every other tool answers with JSON, and squeezing an image through a JSON
/// field would mean a magic key that the transport has to know to look for.
pub(crate) enum ToolOutput {
    Json(Value),
    Png {
        bytes: Vec<u8>,
        width: u32,
        height: u32,
        /// One line describing what was in frame, for the text block that
        /// accompanies the image.
        caption: String,
        /// The `get_widgets` listing of the pictured target, from the same
        /// frame, when the call asked for `widgets: true`.
        widgets: Option<Value>,
    },
}

/// A tool's answer: what it produced, or a message for `isError: true`.
pub(crate) type Reply = Result<ToolOutput, ToolError>;

/// The answer of every tool other than `screenshot`: JSON, or a message.
///
/// Widened to a [`Reply`] at the [`apply_with_window`] dispatch, so nothing below it has to
/// name the shape it is not.
pub(super) type JsonReply = Result<Value, ToolError>;

/// Whether [`apply_with_window`] finished the job, needs the frame to complete
/// first, or ends the viewer.
pub(crate) enum Outcome {
    Done(Reply),
    Deferred(Deferred),
    /// A `quit` that was not refused, with its reply.
    ///
    /// Its own variant because the quit is the frame's to carry out, after the
    /// reply has been handed to the server: [`apply_as_agent`] asks the event
    /// loop to end after this frame, the way File ▸ Quit does, and refuses every
    /// call after it; `App::drain_mcp` sends the reply; and
    /// `run_with_args` lets the server finish writing it before the endpoint
    /// stops. A process exit here would end the call with no answer.
    Quit(Value),
}

/// A command whose answer cannot exist yet.
///
/// Four tools are in here, waiting on different things, and the five input
/// tools. `App` holds the first four until the readback phase and answers them
/// there, after the frame they were waiting on has been drawn and presented --
/// which is also where the `wgpu::Device` already is, and so what keeps
/// [`apply_with_window`] free of a GPU handle. The input tools wait in
/// `App::mcp_input` instead, and are answered after the egui pass of their
/// last frame.
pub(crate) enum Deferred {
    Screenshot {
        /// Which pixels to read once the frame has been presented.
        source: ScreenshotSource,
        max_dimension: Option<u32>,
        /// The one-line description of what is in frame, built while the state
        /// was still borrowed. Held here so the readback phase does not have to
        /// reach back into `AppState` to describe a picture it already took.
        caption: String,
        /// A rectangle of the target to crop the picture to, in its pixels.
        crop: Option<[u32; 4]>,
        /// Whether the reply carries the widget listing of the same target.
        widgets: bool,
        /// The widgets of the frame the picture is of, captured after its
        /// egui pass. Every screenshot takes one, since the caption leads with
        /// the dialogs and menus that are open; `None` until that pass.
        frame: Option<std::sync::Arc<widgets::WidgetFrame>>,
    },
    /// A `get_widgets` call waiting for a frame to have been laid out.
    ///
    /// Answered after the egui pass that captured `frame`, without waiting
    /// for the surface copy a screenshot needs.
    Widgets {
        panel: Option<crate::dock::Tab>,
        crop: Option<[u32; 4]>,
        frame: Option<std::sync::Arc<widgets::WidgetFrame>>,
    },
    /// A background operation this call started, whose answer is either its
    /// result or a handle, whichever the clock reaches first.
    Background(BackgroundReply),
    /// A view request the Image Detail panel has not drawn yet, whose answer is
    /// the view the frame that draws it settles on.
    ImageDetailView(PendingView),
    /// Pointer or keyboard input waiting to be delivered, a step per frame.
    ///
    /// The drain hands it to `App::mcp_input` rather than to the other
    /// deferred calls: input commands run one after another, and the frame
    /// feeds their events to egui before its pass rather than reading
    /// anything after it.
    Input(Box<input::PendingInput>),
}

/// A `set_image_detail_view` call waiting for the panel to draw the photograph
/// it named.
///
/// The look is already standing on `AppState` and the panel applies it on the
/// frame it draws that photograph; what is waited for is the *reading*, since
/// the panel is the only thing that knows how big its body is and therefore
/// what fit means in it. As with [`BackgroundReply`], nothing blocks and no
/// frame is held: each frame asks [`display::pending_view_reply`] whether the
/// answer is there yet.
pub(crate) struct PendingView {
    /// The photograph whose frame the reply is waiting on.
    pub(crate) image: ImageRef,
    /// When the call was made, which the deadline is measured from.
    pub(crate) started: std::time::Instant,
    /// The publication serial the panel stood at when the call was made.
    ///
    /// The reply is owed a reading **newer** than this. "The panel has drawn
    /// that photograph" is not enough on its own: it may have drawn it before
    /// the call and before the layout moved, and answering from that reading is
    /// how a reply comes to report a panel size the next frame contradicts.
    pub(crate) after: u64,
}

/// A tool call waiting on the operation it started.
///
/// The wait is not a wait: nothing blocks and no frame is held. Each frame asks
/// [`edit::background_reply`] whether this can be answered yet, which it can as
/// soon as the operation finishes or as soon as
/// [`REPLY_DIRECTLY_WITHIN`] has passed, whichever comes first.
pub(crate) struct BackgroundReply {
    /// Which operation this call started, so a poll can still tell it from the
    /// one that replaced it.
    pub(crate) operation_id: u64,
    /// What it is called, for the handle.
    pub(crate) operation_name: &'static str,
    /// The queue it runs from, for the handle.
    pub(crate) queue: crate::background::Queue,
    /// What the call answers with once the operation has landed.
    pub(crate) answer: Answer,
    /// The label of the node it runs on, or the one an open's file suggests,
    /// for the handle.
    pub(crate) label: String,
    /// When the task was queued, which the window below is measured from: the
    /// moment the call started it, whether it ran at once or waited.
    pub(crate) queued: std::time::Instant,
}

/// What a call that started a background operation answers with once the
/// operation has landed, the handle aside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Answer {
    /// The version the operation left on this node, as every edit answers.
    Version(ReconId),
    /// The version a camera model proposal's Apply left on this node, with
    /// the switch's report as `fit`, as `switch_camera_model` answers.
    SwitchedCamera(ReconId),
    /// The point a *Create Track Here* committed on this node, with the
    /// version the commit left, or the cascade's refusal with every member's
    /// stage.
    CreatedTrack(ReconId),
    /// What a *Find Nearby Tracks* found on this node and what became of each
    /// track, with the version it left.
    FoundNearby(ReconId),
    /// The page of points a `find_points` call asked for, read from the track
    /// table cache its *Find points* filled.
    FoundPoints(Box<find_points::FindPointsPage>),
    /// The page of views a `get_colour_residuals` call asked for, read from
    /// the colour residual cache its *Compute colour residuals* filled.
    ColourResiduals(Box<colour_model::ColourResidualsPage>),
    /// The reconstruction the open made, as `open_reconstruction` answers, with
    /// whether the path was already open when the call was made.
    Opened { already_open: bool },
}

/// How long a tool that starts a background operation waits for it before
/// answering with a handle instead of a result.
///
/// A threshold about **when a wait stops feeling immediate**, not about what
/// any particular reconstruction costs. Below roughly a tenth of a second a
/// response reads as instantaneous; up to about a second a caller stays in the
/// flow of what it was doing and simply sees the system working; past that,
/// attention wanders and the wait wants explaining. Two tenths sits just past
/// instantaneous and well short of anything anyone would call slow, so a handle
/// comes back only for an operation that genuinely is slow, and an operation
/// that answers normally has answered inside the window where nobody had begun
/// to wonder.
pub(crate) const REPLY_DIRECTLY_WITHIN: std::time::Duration = std::time::Duration::from_millis(200);

/// Which pixels a deferred screenshot reads.
///
/// The first two are the one presented surface texture, whole or cropped; the
/// third is the viewport's own render target, which is what `hud: false` asks
/// for — the same view with nothing egui painted over it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScreenshotSource {
    /// The presented surface, whole: the window as the human sees it.
    Window,
    /// The presented surface, cropped to one panel's body.
    ///
    /// The rectangle is **not** resolved here. A panel a `show_panel` earlier
    /// in the same batch opened has no rectangle until this frame's egui pass
    /// has laid the dock out, so the tab travels and the frame reads
    /// `LeafNode::viewport` after the pass.
    Panel(crate::dock::Tab),
    /// The viewport's own `edl output` texture — `viewer_3d` with `hud: false`.
    ViewportRender,
}

/// One tool call in flight: what to do, and where the answer goes.
pub(crate) struct Request {
    pub(crate) command: Command,
    pub(crate) reply: tokio::sync::oneshot::Sender<Reply>,
}

/// Apply one command to the viewer, with no window behind it.
///
/// [`apply_with_window`] against a `test_support::NoWindow` host, which is the
/// windowless case: `get_window` and `set_window` refuse with "no window", and
/// every other tool behaves exactly as it does in the viewer. Kept as its own
/// function for the callers that have no window to offer and should not have to
/// invent one — which today is the tests, the real frame always having a window
/// by the time it drains, so this is compiled for them.
#[cfg(test)]
pub(crate) fn apply(state: &mut AppState, viewer: &mut Viewer3D, command: Command) -> Outcome {
    apply_with_window(state, viewer, &mut crate::test_support::NoWindow, command)
}

/// Apply one command to the viewer.
///
/// Takes no `App` and no GPU handle, which is what makes every tool but
/// `screenshot` testable in a headless `cargo test`: `App` owns a
/// `wgpu::Device`, a surface and a window, and constructing one needs a GPU and
/// a display that this crate's lib tests deliberately do without. The one
/// GPU-shaped command leaves through [`Outcome::Deferred`] instead, and the one
/// window-shaped command through [`crate::window::WindowHost`], which a fake can stand
/// in for.
pub(crate) fn apply_with_window(
    state: &mut AppState,
    viewer: &mut Viewer3D,
    host: &mut dyn crate::window::WindowHost,
    command: Command,
) -> Outcome {
    match command {
        Command::GetScene => {
            bench::look_for_every_index(state);
            done(Ok(render::scene(state, viewer)))
        }
        Command::ListCameraImages {
            reconstruction_label,
            offset,
            limit,
        } => done(read::list_camera_images(
            state,
            reconstruction_label.as_deref(),
            offset,
            limit,
        )),
        Command::GetCameraImage {
            reconstruction_label,
            camera_image,
        } => done(read::get_camera_image(
            state,
            reconstruction_label.as_deref(),
            &camera_image,
        )),
        Command::GetCameraIntrinsics {
            reconstruction_label,
            camera_intrinsics_index,
        } => done(read::get_camera_intrinsics(
            state,
            reconstruction_label.as_deref(),
            camera_intrinsics_index,
        )),
        Command::GetIntrinsicAdjustments {
            reconstruction_label,
            camera_intrinsics_index,
        } => done(read::get_intrinsic_adjustments(
            state,
            reconstruction_label.as_deref(),
            camera_intrinsics_index,
        )),
        Command::GetColourModel {
            reconstruction_label,
        } => done(colour_model::get_colour_model(
            state,
            reconstruction_label.as_deref(),
        )),
        Command::GetColourRecords {
            reconstruction_label,
            offset,
            limit,
        } => done(colour_model::get_colour_records(
            state,
            reconstruction_label.as_deref(),
            offset,
            limit,
        )),
        Command::GetColourResiduals {
            reconstruction_label,
            offset,
            limit,
        } => colour_model::get_colour_residuals(
            state,
            reconstruction_label.as_deref(),
            offset,
            limit,
        ),
        Command::GetPoint { point } => done(read::get_point(state, &point)),
        Command::ListMeasurements {
            reconstruction_label,
        } => done(measurements::list_measurements(
            state,
            reconstruction_label.as_deref(),
        )),
        Command::ListAnnotations {
            reconstruction_label,
        } => done(annotations::list_annotations(
            state,
            reconstruction_label.as_deref(),
        )),
        Command::GetAnnotation {
            reconstruction_label,
            annotation_kind,
            annotation_index,
            item,
        } => done(annotations::get_annotation(
            state,
            reconstruction_label.as_deref(),
            annotation_kind,
            annotation_index,
            item.as_deref(),
        )),
        Command::GetMeasurementScale {
            reconstruction_label,
            unit,
        } => done(measurements::get_measurement_scale(
            state,
            reconstruction_label.as_deref(),
            unit,
        )),
        Command::GetMeasurement {
            reconstruction_label,
            measurement_kind,
            measurement_index,
            item,
        } => done(measurements::get_measurement(
            state,
            reconstruction_label.as_deref(),
            measurement_kind,
            measurement_index,
            item.as_deref(),
        )),
        Command::GetMeasurementEndpointViews {
            reconstruction_label,
            item,
            endpoint,
        } => done(measurements::get_measurement_endpoint_views(
            state,
            &reconstruction_label,
            item.as_deref(),
            endpoint,
        )),
        Command::GetPointReferencePixel {
            reconstruction_label,
            point,
        } => done(measurements::get_point_reference_pixel(
            state,
            &reconstruction_label,
            &point,
        )),
        Command::FindPoints { request } => find_points::find_points(state, request),
        Command::GetActionLog {
            since_revision,
            limit,
            actors,
            detail,
        } => done(read::get_action_log(
            state,
            since_revision,
            limit,
            &actors,
            detail,
        )),
        Command::OpenReconstruction { path } => write::open_reconstruction(state, &path),
        Command::CloseReconstruction {
            target,
            discard_unsaved,
        } => done(write::close_reconstruction(state, target, discard_unsaved)),
        Command::SelectReconstruction {
            reconstruction_label,
        } => done(write::select_reconstruction(state, &reconstruction_label)),
        Command::SelectCameraImage {
            reconstruction_label,
            camera_image,
        } => done(write::select_camera_image(
            state,
            reconstruction_label.as_deref(),
            &camera_image,
        )),
        Command::SelectCameraIntrinsics {
            reconstruction_label,
            camera_intrinsics_index,
        } => done(write::select_camera_intrinsics(
            state,
            reconstruction_label.as_deref(),
            camera_intrinsics_index,
        )),
        Command::SelectPoint { point } => done(write::select_point(state, &point)),
        Command::SelectMeasurement {
            reconstruction_label,
            measurement_kind,
            measurement_index,
            endpoint,
        } => done(measurements::select_measurement(
            state,
            reconstruction_label.as_deref(),
            measurement_kind,
            measurement_index,
            endpoint,
        )),
        Command::SelectAnnotation {
            reconstruction_label,
            annotation_kind,
            annotation_index,
        } => done(annotations::select_annotation(
            state,
            reconstruction_label.as_deref(),
            annotation_kind,
            annotation_index,
        )),
        Command::ClearSelection { scope } => done(write::clear_selection(state, scope)),
        Command::SetReconstructionDisplay {
            reconstruction_label,
            change,
        } => done(write::set_reconstruction_display(
            state,
            &reconstruction_label,
            change,
        )),
        Command::SetReconstructionTransform {
            reconstruction_label,
            rotation_wxyz,
            translation,
            scale,
        } => done(edit::set_reconstruction_transform(
            state,
            &reconstruction_label,
            rotation_wxyz,
            translation,
            scale,
        )),
        Command::SetReconstructionTransformFromPatch {
            reconstruction_label,
            mode,
        } => done(edit::set_reconstruction_transform_from_patch(
            state,
            &reconstruction_label,
            mode,
        )),
        Command::BakeReconstructionTransform {
            reconstruction_label,
        } => done(edit::bake_reconstruction_transform(
            state,
            &reconstruction_label,
        )),
        Command::ScaleReconstructionToMedianMeasurement {
            reconstruction_label,
            unit,
        } => done(edit::scale_reconstruction_to_median_measurement(
            state,
            &reconstruction_label,
            unit,
        )),
        Command::SoloReconstruction {
            reconstruction_label,
        } => done(write::solo_reconstruction(
            state,
            reconstruction_label.as_deref(),
        )),
        Command::GetImageDetailDisplay => done(display::get(state)),
        Command::SetImageDetailDisplay { change } => done(display::set(state, &change)),
        Command::GetImageDetailView => done(display::get_view(state)),
        Command::SetImageDetailView { request } => display::set_view(state, &request),
        Command::GetViewer3dDisplay => done(viewer_3d_display::get(state, viewer)),
        Command::SetViewer3dDisplay { change } => {
            done(viewer_3d_display::set(state, viewer, &change))
        }
        Command::GetTrackTableQuery => done(track_table_query::get(state)),
        Command::SetTrackTableQuery { change } => done(track_table_query::set(state, &change)),
        Command::GetTimingDetail => done(display::get_timing_detail(state)),
        Command::SetTimingDetail { enabled } => done(display::set_timing_detail(state, enabled)),
        Command::SetView { view, animate } => done(view::set_view(state, viewer, view, animate)),
        Command::GetWindowLayout => done(layout::get_window_layout(state, host)),
        Command::SetWindowLayout { document } => {
            done(layout::set_window_layout(state, host, &document))
        }
        Command::ShowPanel { panel } => done(layout::show_panel(state, host, panel)),
        Command::HidePanel { panel } => done(layout::hide_panel(state, host, panel)),
        Command::Quit { discard_unsaved } => match write::quit(state, discard_unsaved) {
            Ok(reply) => Outcome::Quit(reply),
            Err(refusal) => Outcome::Done(Err(refusal)),
        },
        Command::GetReconstructionHistory {
            reconstruction_label,
        } => done(edit::get_reconstruction_history(
            state,
            &reconstruction_label,
        )),
        Command::Undo {
            reconstruction_label,
        } => {
            let reply = edit::undo(state, &reconstruction_label);
            moved_cursor(state, viewer, reply)
        }
        Command::Redo {
            reconstruction_label,
        } => {
            let reply = edit::redo(state, &reconstruction_label);
            moved_cursor(state, viewer, reply)
        }
        Command::JumpToVersion {
            reconstruction_label,
            serial,
        } => {
            let reply = edit::jump_to_version(state, &reconstruction_label, &serial);
            moved_cursor(state, viewer, reply)
        }
        Command::SaveReconstruction {
            reconstruction_label,
            path,
            minimal,
            workspace_path,
        } => done(edit::save_reconstruction(
            state,
            &reconstruction_label,
            path.as_deref(),
            minimal,
            workspace_path.as_deref(),
        )),
        Command::SavePointPatch {
            reconstruction_label,
            point,
            path,
        } => done(edit::save_point_patch(
            state,
            &reconstruction_label,
            &point,
            &path,
        )),
        Command::DeletePoint {
            reconstruction_label,
            point,
        } => done(edit::delete_point(state, &reconstruction_label, &point)),
        Command::DeleteMeasurement {
            reconstruction_label,
            measurement_kind,
            measurement_index,
        } => done(measurements::delete_measurement(
            state,
            &reconstruction_label,
            measurement_kind,
            measurement_index,
        )),
        Command::DeleteAnnotation {
            reconstruction_label,
            annotation_kind,
            annotation_index,
        } => done(annotations::delete_annotation(
            state,
            &reconstruction_label,
            annotation_kind,
            annotation_index,
        )),
        Command::PutAnnotationOnBench {
            reconstruction_label,
            annotation_kind,
            annotation_index,
        } => done(annotations::put_annotation_on_bench(
            state,
            &reconstruction_label,
            annotation_kind,
            annotation_index,
        )),
        Command::CreateBenchEdge {
            reconstruction_label,
            camera_image,
            pixel,
            tangent,
            surface_left,
            surface_right,
        } => done(annotations::create_bench_edge(
            state,
            &reconstruction_label,
            &camera_image,
            pixel,
            tangent,
            sfmtool_core::bench::EdgeSides {
                left: surface_left,
                right: surface_right,
            },
        )),
        Command::CommitBenchAnnotation {
            reconstruction_label,
            item,
        } => done(annotations::commit_bench_annotation(
            state,
            &reconstruction_label,
            item.as_deref(),
        )),
        Command::AddBenchEdgeVertex {
            reconstruction_label,
            item,
            vertex,
            camera_image,
            pixel,
            tangent,
            sides,
        } => done(annotations::add_bench_edge_vertex(
            state,
            &reconstruction_label,
            item.as_deref(),
            vertex,
            &camera_image,
            pixel,
            tangent,
            sides,
        )),
        Command::SetBenchEdgeVertex {
            reconstruction_label,
            item,
            vertex,
            camera_image,
            pixel,
            tangent,
        } => done(annotations::set_bench_edge_vertex(
            state,
            &reconstruction_label,
            item.as_deref(),
            vertex,
            &camera_image,
            pixel,
            tangent,
        )),
        Command::SetBenchEdgeVertexTangent {
            reconstruction_label,
            item,
            vertex,
            tangent,
        } => done(annotations::step_bench_annotation(
            state,
            &reconstruction_label,
            item.as_deref(),
            AnnotationStep::SetVertexTangent { vertex, tangent },
        )),
        Command::SetBenchEdgeVertexSides {
            reconstruction_label,
            item,
            vertex,
            surface_left,
            surface_right,
        } => done(annotations::step_bench_annotation(
            state,
            &reconstruction_label,
            item.as_deref(),
            AnnotationStep::SetVertexSides {
                vertex,
                sides: sfmtool_core::bench::EdgeSides {
                    left: surface_left,
                    right: surface_right,
                },
            },
        )),
        Command::SetBenchEdgeSides {
            reconstruction_label,
            item,
            surface_left,
            surface_right,
        } => done(annotations::step_bench_annotation(
            state,
            &reconstruction_label,
            item.as_deref(),
            AnnotationStep::SetSides(sfmtool_core::bench::EdgeSides {
                left: surface_left,
                right: surface_right,
            }),
        )),
        Command::ReverseBenchEdge {
            reconstruction_label,
            item,
        } => done(annotations::step_bench_annotation(
            state,
            &reconstruction_label,
            item.as_deref(),
            AnnotationStep::Reverse,
        )),
        Command::RemoveBenchEdgeVertex {
            reconstruction_label,
            item,
            vertex,
        } => done(annotations::step_bench_annotation(
            state,
            &reconstruction_label,
            item.as_deref(),
            AnnotationStep::RemoveVertex { vertex },
        )),
        Command::SetBenchAnnotationLabel {
            reconstruction_label,
            item,
            label,
        } => done(annotations::step_bench_annotation(
            state,
            &reconstruction_label,
            item.as_deref(),
            AnnotationStep::SetLabel(label),
        )),
        Command::PutMeasurementOnBench {
            reconstruction_label,
            measurement_kind,
            measurement_index,
        } => done(measurements::put_measurement_on_bench(
            state,
            &reconstruction_label,
            measurement_kind,
            measurement_index,
        )),
        Command::CreateBenchMeasurement {
            reconstruction_label,
            camera_image,
            pixel,
        } => done(measurements::create_bench_measurement(
            state,
            &reconstruction_label,
            &camera_image,
            pixel,
        )),
        Command::GetMeasurementAutoCommit => done(measurements::get_measurement_auto_commit(state)),
        Command::SetMeasurementAutoCommit { enabled } => {
            done(measurements::set_measurement_auto_commit(state, enabled))
        }
        Command::CommitBenchMeasurement {
            reconstruction_label,
            item,
        } => done(measurements::commit_bench_measurement(
            state,
            &reconstruction_label,
            item.as_deref(),
        )),
        Command::SetBenchMeasurementLabel {
            reconstruction_label,
            item,
            label,
        } => done(measurements::set_bench_measurement_label(
            state,
            &reconstruction_label,
            item.as_deref(),
            &label,
        )),
        Command::SetBenchMeasurementEndpoint {
            reconstruction_label,
            item,
            endpoint,
            camera_image,
            pixel,
        } => done(measurements::set_bench_measurement_endpoint(
            state,
            &reconstruction_label,
            item.as_deref(),
            endpoint,
            &camera_image,
            pixel,
        )),
        Command::SetBenchMeasurementDistance {
            reconstruction_label,
            item,
            distance,
        } => done(measurements::set_bench_measurement_distance(
            state,
            &reconstruction_label,
            item.as_deref(),
            &distance,
        )),
        Command::DeletePoints {
            reconstruction_label,
            points,
        } => done(edit::delete_points(state, &reconstruction_label, &points)),
        Command::RetriangulatePoint {
            reconstruction_label,
            point,
            fit,
        } => done(edit::retriangulate_point(
            state,
            &reconstruction_label,
            &point,
            fit,
        )),
        Command::RetriangulateAllPoints {
            reconstruction_label,
            fit,
        } => edit::retriangulate_all_points(state, &reconstruction_label, fit),
        Command::RefitAllPoints {
            reconstruction_label,
        } => edit::refit_all_points(state, &reconstruction_label),
        Command::FillSurfaceGaps { request } => {
            fill_surface_gaps::fill_surface_gaps(state, &request)
        }
        Command::GetFillSurfaceGapsReport {
            reconstruction_label,
            page,
        } => done(fill_surface_gaps::get_fill_surface_gaps_report(
            state,
            &reconstruction_label,
            page,
        )),
        Command::RunOp {
            reconstruction_label,
            op,
        } => edit::run_op(state, &reconstruction_label, &op),
        Command::GetOpValues {
            reconstruction_label,
            serial,
            points,
        } => done(op_values::get_op_values(
            state,
            &reconstruction_label,
            serial.as_deref(),
            &points,
        )),
        // Camera view follows its photograph to the index the deletion gives
        // it, or ends where the photograph deleted was the one looked through.
        Command::DeleteCameraImage {
            reconstruction_label,
            camera_image,
        } => {
            let reply = edit::delete_camera_image(state, &reconstruction_label, &camera_image);
            if reply.is_ok() {
                crate::camera_lock::follow_camera_view_image(viewer, state);
            }
            done(reply)
        }
        Command::MoveCameraImage {
            reconstruction_label,
            camera_image,
            rotation_wxyz,
            translation,
        } => done(edit::move_camera_image(
            state,
            &reconstruction_label,
            &camera_image,
            rotation_wxyz,
            translation,
        )),
        Command::ResectCameraImage {
            reconstruction_label,
            camera_image,
        } => edit::resect_camera_image(state, &reconstruction_label, &camera_image),
        Command::AddCameraImageToTracks {
            reconstruction_label,
            camera_image,
        } => edit::add_camera_image_to_tracks(state, &reconstruction_label, &camera_image),
        Command::AddCameraImages {
            reconstruction_label,
            images,
        } => add_images::add_camera_images(state, &reconstruction_label, images),
        // Camera view follows its photograph to the index the sort gives it,
        // the viewport being `Viewer3D`'s and not the state's.
        Command::SortCameraImagesByName {
            reconstruction_label,
        } => {
            let reply = edit::sort_camera_images_by_name(state, &reconstruction_label);
            if reply.is_ok() {
                crate::camera_lock::follow_camera_view_image(viewer, state);
            }
            done(reply)
        }
        Command::SwitchSiftExtraction {
            reconstruction_label,
        } => done(edit::switch_sift_extraction(state, &reconstruction_label)),
        Command::ListCameraImageCandidates {
            reconstruction_label,
        } => done(add_images::list_camera_image_candidates(
            state,
            reconstruction_label.as_deref(),
        )),
        Command::BundleAdjust {
            reconstruction_label,
            release_focal,
            release_distortion,
            release_principal_point,
            release_image_focal,
            release_image_principal_point,
            release_image_radial_bspline,
            release_image_rolling_shutter,
            rolling_shutter_scanlines,
            cameras,
            free_points_cross,
            decision_steps,
            image_prior,
        } => edit::bundle_adjust(
            state,
            &reconstruction_label,
            sfmtool_core::reconstruction::bundle_adjust::CameraRelease {
                focal: release_focal,
                distortion: release_distortion,
                principal_point: release_principal_point,
                image_focal: release_image_focal,
                image_principal_point: release_image_principal_point,
                image_radial_bspline: release_image_radial_bspline,
                image_rolling_shutter: release_image_rolling_shutter,
            },
            rolling_shutter_scanlines,
            &cameras,
            sfmtool_core::BundleAdjustOptions {
                free_points: sfmtool_core::geometry::FreePointPolicy {
                    cross: free_points_cross,
                },
                image_prior,
                ..sfmtool_core::BundleAdjustOptions::default()
            },
            decision_steps,
        ),
        Command::SwitchCameraModel {
            reconstruction_label,
            request,
        } => done(edit::switch_camera_model(
            state,
            &reconstruction_label,
            &request,
        )),
        Command::ApplyCameraModelProposal {
            reconstruction_label,
            camera,
        } => edit::apply_camera_model_proposal(state, &reconstruction_label, camera),
        Command::ProposeCameraModel {
            reconstruction_label,
            request,
            preview_retriangulation,
            animate,
        } => done(edit::propose_camera_model(
            state,
            &reconstruction_label,
            &request,
            preview_retriangulation,
            animate,
        )),
        Command::CancelCameraModelProposal {
            reconstruction_label,
        } => done(edit::cancel_camera_model_proposal(
            state,
            &reconstruction_label,
        )),
        Command::ConvertToEmbeddedPatches {
            reconstruction_label,
        } => edit::convert_to_embedded_patches(state, &reconstruction_label),
        Command::ConvertToPatchSurfaces {
            reconstruction_label,
        } => edit::patch_surfaces(state, &reconstruction_label, false),
        Command::DropPatchSurfaces {
            reconstruction_label,
        } => edit::patch_surfaces(state, &reconstruction_label, true),
        Command::CalibrateColourModel {
            reconstruction_label,
        } => edit::colour_model(state, &reconstruction_label, edit::ColourModelEdit::Joint),
        Command::CalibrateUncalibratedImages {
            reconstruction_label,
        } => edit::colour_model(
            state,
            &reconstruction_label,
            edit::ColourModelEdit::ImagesNotCalibrated,
        ),
        Command::DropColourModel {
            reconstruction_label,
        } => edit::colour_model(state, &reconstruction_label, edit::ColourModelEdit::Drop),
        Command::ClearInconsistentColour {
            reconstruction_label,
        } => edit::clear_inconsistent_colour(state, &reconstruction_label),
        Command::GetBench {
            reconstruction_label,
        } => done(bench::get_bench(state, &reconstruction_label)),
        Command::GetBenchTrack {
            reconstruction_label,
            track,
        } => done(bench::get_bench_track(
            state,
            &reconstruction_label,
            track.as_deref(),
        )),
        Command::CreateBenchCluster {
            reconstruction_label,
            camera_image,
            seed,
            label,
        } => done(bench::create_bench_cluster(
            state,
            &reconstruction_label,
            &camera_image,
            &seed,
            label.as_deref(),
        )),
        Command::CreateBenchTrack {
            reconstruction_label,
            point,
            label,
        } => done(bench::create_bench_track(
            state,
            &reconstruction_label,
            &point,
            label.as_deref(),
        )),
        Command::CreateBenchTracks {
            reconstruction_label,
            points,
        } => done(bench::create_bench_tracks(
            state,
            &reconstruction_label,
            &points,
        )),
        Command::CreateTrackAtPixel {
            reconstruction_label,
            camera_image,
            pixel,
            label,
        } => bench::create_track_at_pixel(
            state,
            &reconstruction_label,
            &camera_image,
            pixel,
            label.as_deref(),
        ),
        Command::FindNearbyTracks {
            reconstruction_label,
            camera_image,
            pixel,
            commit,
            label,
        } => bench::find_nearby_tracks(
            state,
            &reconstruction_label,
            &camera_image,
            pixel,
            commit,
            label.as_deref(),
        ),
        Command::FocusBenchItem {
            reconstruction_label,
            item,
        } => done(bench::focus_bench_item(state, &reconstruction_label, &item)),
        Command::UnfocusBenchItem => done(bench::unfocus_bench_item(state)),
        Command::RenameBenchItem {
            reconstruction_label,
            item,
            label,
        } => done(bench::rename_bench_item(
            state,
            &reconstruction_label,
            &item,
            &label,
        )),
        Command::DiscardBenchItem {
            reconstruction_label,
            item,
        } => done(bench::discard_bench_item(
            state,
            &reconstruction_label,
            &item,
        )),
        Command::DuplicateBenchItem {
            reconstruction_label,
            item,
        } => done(bench::duplicate_bench_item(
            state,
            &reconstruction_label,
            item.as_deref(),
        )),
        Command::AddBenchTrackObservation {
            reconstruction_label,
            track,
            camera_image,
            seed,
        } => done(bench::add_bench_track_observation(
            state,
            &reconstruction_label,
            track.as_deref(),
            &camera_image,
            &seed,
        )),
        Command::TranslateBenchPatch {
            reconstruction_label,
            track,
            to,
        } => done(bench::translate_bench_patch(
            state,
            &reconstruction_label,
            track.as_deref(),
            &to,
        )),
        Command::ResizeBenchPatch {
            reconstruction_label,
            track,
            to,
        } => done(bench::resize_bench_patch(
            state,
            &reconstruction_label,
            track.as_deref(),
            &to,
        )),
        Command::ResizeBenchShape {
            reconstruction_label,
            track,
            observation,
            edge,
            pixel,
        } => done(bench::resize_bench_shape(
            state,
            &reconstruction_label,
            track.as_deref(),
            observation,
            edge,
            pixel,
        )),
        Command::SpinBenchPatch {
            reconstruction_label,
            track,
            angle_deg,
        } => done(bench::spin_bench_patch(
            state,
            &reconstruction_label,
            track.as_deref(),
            angle_deg,
        )),
        Command::SpinBenchShape {
            reconstruction_label,
            track,
            observation,
            angle_deg,
        } => done(bench::spin_bench_shape(
            state,
            &reconstruction_label,
            track.as_deref(),
            observation,
            angle_deg,
        )),
        Command::TiltBenchPatch {
            reconstruction_label,
            track,
            normal,
        } => done(bench::tilt_bench_patch(
            state,
            &reconstruction_label,
            track.as_deref(),
            normal,
        )),
        Command::SightBenchObservation {
            reconstruction_label,
            track,
            observation,
            pixel,
        } => done(bench::sight_bench_observation(
            state,
            &reconstruction_label,
            track.as_deref(),
            observation,
            pixel,
        )),
        Command::ShapeBenchObservation {
            reconstruction_label,
            track,
            observation,
            shape,
        } => done(bench::shape_bench_observation(
            state,
            &reconstruction_label,
            track.as_deref(),
            observation,
            shape,
        )),
        Command::SetBenchObservationVerdict {
            reconstruction_label,
            track,
            observation,
            verdict,
        } => done(bench::set_bench_observation_verdict(
            state,
            &reconstruction_label,
            track.as_deref(),
            observation,
            verdict,
        )),
        Command::PinBenchObservations {
            reconstruction_label,
            track,
            rows,
        } => done(bench::pin_bench_observations(
            state,
            &reconstruction_label,
            track.as_deref(),
            rows,
        )),
        Command::UnpinBenchObservations {
            reconstruction_label,
            track,
            rows,
        } => done(bench::unpin_bench_observations(
            state,
            &reconstruction_label,
            track.as_deref(),
            rows,
        )),
        Command::SetBenchTrackReference {
            reconstruction_label,
            track,
            observation,
        } => done(bench::set_bench_track_reference(
            state,
            &reconstruction_label,
            track.as_deref(),
            observation,
        )),
        Command::ApplyBenchTrackThresholds {
            reconstruction_label,
            track,
            thresholds,
        } => done(bench::apply_bench_track_thresholds(
            state,
            &reconstruction_label,
            track.as_deref(),
            &thresholds,
        )),
        Command::SplitBenchTrack {
            reconstruction_label,
            track,
            observations,
        } => done(bench::split_bench_track(
            state,
            &reconstruction_label,
            track.as_deref(),
            &observations,
        )),
        Command::SelectBenchObservations {
            reconstruction_label,
            track,
            observations,
        } => done(bench::select_bench_observations(
            state,
            &reconstruction_label,
            track.as_deref(),
            &observations,
        )),
        Command::CommitBenchTrack {
            reconstruction_label,
            track,
        } => done(bench::commit_bench_track(
            state,
            &reconstruction_label,
            track.as_deref(),
        )),
        Command::FitBenchTrack {
            reconstruction_label,
            track,
            sigma_px,
        } => bench::fit_bench_track(state, &reconstruction_label, track.as_deref(), sigma_px),
        Command::FitBenchTrackNormal {
            reconstruction_label,
            track,
            step,
        } => bench::fit_bench_track_normal(state, &reconstruction_label, track.as_deref(), step),
        Command::SetBenchTrackStage {
            reconstruction_label,
            track,
            stage,
            sigma_px,
        } => bench::set_bench_track_stage(
            state,
            &reconstruction_label,
            track.as_deref(),
            stage,
            sigma_px,
        ),
        Command::SearchBenchTrackDescriptors {
            reconstruction_label,
            track,
            observation,
            radius_px,
            min_inliers,
        } => bench::search_bench_track_descriptors(
            state,
            &reconstruction_label,
            track.as_deref(),
            observation,
            radius_px,
            min_inliers,
        ),
        Command::SearchBenchTrackGeometry {
            reconstruction_label,
            track,
            observation,
        } => bench::search_bench_track_geometry(
            state,
            &reconstruction_label,
            track.as_deref(),
            observation,
        ),
        Command::GetChoiceSettings {
            tool,
            setting,
            choice,
        } => done(choices::get_choice_settings(&tool, &setting, &choice)),
        Command::GetBackgroundTasks { operation_id } => {
            done(read::get_background_tasks(state, operation_id))
        }
        Command::CancelBackgroundTasks { operation_ids } => done(edit::cancel_background_tasks(
            state,
            operation_ids.as_deref(),
        )),
        Command::Screenshot {
            panel,
            hud,
            max_dimension,
            crop,
            widgets,
        } => {
            // A minimized window renders nothing to photograph, and whether its
            // swapchain still presents at all is platform-dependent — so this
            // is refused rather than attempted, naming the call that fixes it.
            // Checked here, against the window snapshot, so it is under
            // headless test with the rest of the vocabulary.
            if is_minimized(state) {
                return done(Err(ToolError::new(MINIMIZED)));
            }
            // A panel that is not drawn cannot be photographed, and both ways
            // that happens have an answer the agent can act on. Checked against
            // the dock at *apply* time, so a `show_panel` earlier in the same
            // batch satisfies them — and headlessly, since the dock is a plain
            // field.
            if let Some(panel) = panel {
                if let Err(error) = drawn_panel(state, panel, PanelUse::Photograph) {
                    return done(Err(error));
                }
            }
            let source = match (panel, hud) {
                (None, _) => ScreenshotSource::Window,
                (Some(crate::dock::Tab::Viewer3D), false) => ScreenshotSource::ViewportRender,
                (Some(panel), _) => ScreenshotSource::Panel(panel),
            };
            // Against the size the target was last laid out at, which is the
            // size the picture comes back at in every frame but the one that
            // opened the panel; the readback checks again against the frame.
            if let Some(crop) = crop {
                if let Err(error) =
                    crop_fits(crop, screenshot_size(state, viewer, source, None), panel)
                {
                    return done(Err(error));
                }
            }
            Outcome::Deferred(Deferred::Screenshot {
                source,
                max_dimension,
                caption: screenshot_caption(state, viewer, source, crop),
                crop,
                widgets,
                frame: None,
            })
        }
        Command::GetWidgets { panel, crop } => {
            if is_minimized(state) {
                return done(Err(ToolError::new(MINIMIZED_LISTING)));
            }
            if let Some(panel) = panel {
                if let Err(error) = drawn_panel(state, panel, PanelUse::List) {
                    return done(Err(error));
                }
            }
            if let Some(crop) = crop {
                let source = panel.map_or(ScreenshotSource::Window, ScreenshotSource::Panel);
                if let Err(error) =
                    crop_fits(crop, screenshot_size(state, viewer, source, None), panel)
                {
                    return done(Err(error));
                }
            }
            Outcome::Deferred(Deferred::Widgets {
                panel,
                crop,
                frame: None,
            })
        }
        Command::Input(command) => {
            // The same checks, against the same snapshot, as the two tools
            // that read the window: what is not drawn cannot be pointed at.
            if is_minimized(state) {
                return done(Err(ToolError::new(MINIMIZED_INPUT)));
            }
            let panel = command.panel();
            if let Some(panel) = panel {
                if let Err(error) = drawn_panel(state, panel, PanelUse::Point) {
                    return done(Err(error));
                }
            }
            // Against the size the target was last laid out at; the frame the
            // pointer is aimed in checks again.
            let points = command.points_px();
            if !points.is_empty() {
                let source = panel.map_or(ScreenshotSource::Window, ScreenshotSource::Panel);
                let size = screenshot_size(state, viewer, source, None);
                if size[0] > 0 && size[1] > 0 {
                    for at in points {
                        if let Err(error) = input::check_inside(at, size, panel) {
                            return done(Err(error));
                        }
                    }
                }
            }
            Outcome::Deferred(Deferred::Input(Box::new(input::PendingInput::new(command))))
        }
    }
}

/// Whether the window snapshot this frame took says the window is minimized.
fn is_minimized(state: &AppState) -> bool {
    state.window.as_ref().map(|info| info.state) == Some(crate::window::WindowState::Minimized)
}

/// A crop checked against the target's last laid-out size.
///
/// A size of zero means the target has not been laid out yet (a panel a
/// `show_panel` in the same batch opened, or no window at all), and the check
/// is left to the frame, which knows the size.
fn crop_fits(
    crop: [u32; 4],
    size: [u32; 2],
    panel: Option<crate::dock::Tab>,
) -> Result<(), ToolError> {
    if size[0] == 0 || size[1] == 0 {
        return Ok(());
    }
    widgets::check_crop(crop, size, panel)
}

/// What a tool wanted a panel on screen for, which is what its refusal says
/// there is nothing of.
#[derive(Clone, Copy)]
enum PanelUse {
    /// `screenshot`.
    Photograph,
    /// `get_widgets`.
    List,
    /// The input tools.
    Point,
}

/// Whether `panel` is on screen to be photographed or listed, or why it is
/// not.
///
/// Closed and behind-a-sibling are different mistakes with different fixes, so
/// they get different messages — and a screenshot of a tab that is not in front
/// would be a picture of the tab that is.
fn drawn_panel(
    state: &AppState,
    panel: crate::dock::Tab,
    purpose: PanelUse,
) -> Result<(), ToolError> {
    let nothing = match purpose {
        PanelUse::Photograph => "to photograph",
        PanelUse::List => "to list",
        PanelUse::Point => "to point at",
    };
    let Some(path) = state.dock.find_tab(&panel) else {
        return Err(ToolError::new(format!(
            "The {} panel is closed, so there is nothing of it {nothing}. Send show_panel \
             {{ \"panel_name\": \"{}\" }} first.",
            panel.title(),
            panel.wire_name(),
        )));
    };
    let leaf = state
        .dock
        .leaf(path.node_path())
        .map_err(|_| ToolError::new("The panel is no longer docked."))?;
    let front = leaf.tabs.get(leaf.active.0).copied();
    if front != Some(panel) {
        let in_front = front.map(|tab| tab.title()).unwrap_or("another tab");
        let consequence = match purpose {
            PanelUse::Photograph => format!("a picture of it would be a picture of {in_front}"),
            PanelUse::List => format!("a listing of it would be a listing of {in_front}"),
            PanelUse::Point => format!("the pointer would land on {in_front} instead"),
        };
        return Err(ToolError::new(format!(
            "The {} panel is behind {in_front} in its node, so {consequence}. Send show_panel \
             {{ \"panel_name\": \"{}\" }} first.",
            panel.title(),
            panel.wire_name(),
        )));
    }
    Ok(())
}

/// Why a `screenshot` of a minimized window is refused.
///
/// A picture of a window the human cannot see answers nothing an agent asked
/// of a shared viewer, so the refusal names the call that makes one possible.
pub(super) const MINIMIZED: &str =
    "The window is minimized, so nothing is being rendered to photograph. Send \
     set_window_layout { \"window\": { \"state\": \"normal\" } } first.";

/// Why a `get_widgets` of a minimized window is refused: the same reason, said
/// of a listing.
pub(super) const MINIMIZED_LISTING: &str =
    "The window is minimized, so nothing is being laid out to list. Send \
     set_window_layout { \"window\": { \"state\": \"normal\" } } first.";

/// Why an input tool is refused while the window is minimized.
pub(super) const MINIMIZED_INPUT: &str =
    "The window is minimized, so nothing is laid out to point at or type into. Send \
     set_window_layout { \"window\": { \"state\": \"normal\" } } first.";

fn done(reply: JsonReply) -> Outcome {
    Outcome::Done(reply.map(ToolOutput::Json))
}

/// A cursor move's answer, with the viewport following the value it landed on.
///
/// A step of the cursor can change the pose of the very camera the viewport is
/// looking through, and camera view follows the value rather than remembering
/// where a hand left it -- so the re-snap the Edit menu's own Undo and Redo make
/// around these `AppState` calls is made here too, the viewport being
/// [`Viewer3D`]'s and not the state's. `camera_lock::resnap_camera_view` is a
/// no-op with no camera view open, and while a camera is held in hand it only
/// moves camera view and the lock to their photograph's new index and has the
/// lock take its stored pose again from the version landed on, leaving the
/// viewport at the pending pose.
///
/// Only where the move succeeded: a refusal landed on no version, and snapping
/// then would take a free-look offset away from the human for nothing.
fn moved_cursor(state: &mut AppState, viewer: &mut Viewer3D, reply: JsonReply) -> Outcome {
    if reply.is_ok() {
        crate::camera_lock::resnap_camera_view(viewer, state);
    }
    done(reply)
}

/// The sentence that rides along with a screenshot: what was photographed, at
/// what size, and — where the 3D view is in it — what was in frame.
///
/// Built here, while `AppState` is still borrowed, rather than at readback:
/// the picture and the description of it should be of the same instant, and
/// the readback phase runs after the UI has had a whole frame to change things.
/// The size is the panel's *last* laid-out size, which is the size the picture
/// comes back at in every frame but the one that opened the panel.
fn screenshot_caption(
    state: &AppState,
    viewer: &Viewer3D,
    source: ScreenshotSource,
    crop: Option<[u32; 4]>,
) -> String {
    let [width, height] = screenshot_size(state, viewer, source, None);
    let mut subject = match source {
        ScreenshotSource::Window => format!("The window, {width}×{height}"),
        ScreenshotSource::ViewportRender => {
            format!("The 3D Viewer panel without its HUD, {width}×{height}")
        }
        ScreenshotSource::Panel(panel) => {
            format!("The {} panel, {width}×{height}", panel.title())
        }
    };
    if let Some([x, y, crop_width, crop_height]) = crop {
        subject.push_str(&format!(
            ", cropped to [{x}, {y}, {crop_width}, {crop_height}]"
        ));
    }
    // The frame description belongs to the pictures the 3D view is in: for
    // every other panel it would describe something the picture does not show.
    let shows_scene = matches!(
        source,
        ScreenshotSource::Window
            | ScreenshotSource::ViewportRender
            | ScreenshotSource::Panel(crate::dock::Tab::Viewer3D)
    );
    if !shows_scene {
        return format!("{subject}.");
    }
    format!("{subject}. {}", frame_description(state, viewer))
}

/// What the 3D viewport has in it: which reconstructions are drawn, how much of
/// them, and the camera image being looked through.
fn frame_description(state: &AppState, viewer: &Viewer3D) -> String {
    let stats = crate::scene::visible_stats(&state.scene, state.solo);
    let drawn: Vec<&str> = state
        .scene
        .iter()
        .filter(|node| crate::scene::is_visible(node, state.solo))
        .map(|node| node.label.as_str())
        .collect();
    let looking_through = viewer
        .camera_view
        .as_ref()
        .and_then(|camera_view| {
            state
                .node(camera_view.image.recon)
                .and_then(|node| node.recon().image_set.images.get(camera_view.image.index()))
        })
        .map(|image| format!(", looking through {}", image.name))
        .unwrap_or_default();
    format!(
        "In the 3D viewport: {} drawn ({}), {} points, {} camera images{}.",
        drawn.len(),
        if drawn.is_empty() {
            "nothing loaded".to_string()
        } else {
            drawn.join(", ")
        },
        stats.points,
        stats.images,
        looking_through,
    )
}

// ── Resolution: a wire handle to the thing it names ──────────────────────

/// The reconstruction a tool named, or the selected one when it named none.
///
/// The error names what *is* loaded, because the two ways to get here — a
/// typo, and a reconstruction the human closed in between — both want the same
/// list to recover from.
pub(super) fn resolve_reconstruction(
    state: &AppState,
    label: Option<&str>,
) -> Result<ReconId, ToolError> {
    let Some(label) = label else {
        return state.selected_recon.ok_or_else(|| {
            ToolError::new(
                "No reconstruction is selected — name one with reconstruction_label, or open \
                 a file first.",
            )
        });
    };
    state
        .scene
        .iter()
        .find(|node| node.label == label)
        .map(|node| node.id)
        .ok_or_else(|| {
            ToolError::new(format!(
                "No loaded reconstruction is labelled {label:?}{}",
                loaded_list(state)
            ))
        })
}

/// The camera image a tool named, as an index into `reconstruction`.
pub(super) fn resolve_camera_image(
    state: &AppState,
    reconstruction: ReconId,
    selector: &CameraImageSel,
) -> Result<ImageRef, ToolError> {
    let node = state
        .node(reconstruction)
        .ok_or_else(|| ToolError::new(crate::state::NOT_LOADED))?;
    let index = match selector {
        CameraImageSel::Index(index) => {
            if *index >= node.recon().image_set.images.len() {
                return Err(ToolError::new(format!(
                    "{} has {} camera images — index {index} is out of range.",
                    node.label,
                    node.recon().image_set.images.len()
                )));
            }
            *index
        }
        CameraImageSel::Name(name) => node
            .recon()
            .image_set
            .images
            .iter()
            .position(|image| image.name == *name)
            .ok_or_else(|| {
                ToolError::new(format!(
                    "{} has no camera image named {name:?} — names are .sfmr relative paths, as \
                     in \"images/IMG_0042.jpg\"; list_camera_images reports them.",
                    node.label
                ))
            })?,
    };
    Ok(ImageRef::new(reconstruction, index))
}

/// The camera intrinsics record a tool named, as an index into
/// `reconstruction`.
pub(super) fn resolve_camera_intrinsics(
    state: &AppState,
    reconstruction: ReconId,
    index: usize,
) -> Result<CameraRef, ToolError> {
    let node = state
        .node(reconstruction)
        .ok_or_else(|| ToolError::new(crate::state::NOT_LOADED))?;
    if index >= node.recon().image_set.cameras.len() {
        return Err(ToolError::new(format!(
            "{} has {} camera intrinsics records — index {index} is out of range.",
            node.label,
            node.recon().image_set.cameras.len()
        )));
    }
    Ok(CameraRef::new(reconstruction, index))
}

/// The 3D point a tool named.
///
/// Goes through the same parse and the same lookup the Go to Point dialog uses
/// ([`crate::goto_point`]), so a point id a human copied out of Track View
/// pastes straight into a tool call, and the two paths cannot disagree
/// about what an id means.
pub(super) fn resolve_point(
    state: &AppState,
    query: &crate::goto_point::PointQuery,
) -> Result<PointRef, ToolError> {
    crate::goto_point::resolve_point_query(&state.scene, state.selected_recon, query)
        .map_err(ToolError)
}

/// The 3D point a tool named, **inside** the reconstruction the same call
/// named.
///
/// The editing tools name their reconstruction and their point separately, and
/// the two have to agree: a bare index is a coordinate in that node's value,
/// and a qualified id that resolves somewhere else is a refusal rather than an
/// edit quietly applied to the wrong file. Goes through the same parse and
/// lookup [`resolve_point`] does, with the named node standing where the
/// selected one usually does, so an id means the same thing here as it does in
/// `get_point`.
pub(super) fn resolve_point_in(
    state: &AppState,
    reconstruction: ReconId,
    query: &crate::goto_point::PointQuery,
) -> Result<PointRef, ToolError> {
    let point = crate::goto_point::resolve_point_query(&state.scene, Some(reconstruction), query)
        .map_err(ToolError)?;
    if point.recon != reconstruction {
        let named = state.node(reconstruction).map(|node| node.label.as_str());
        let holder = state.node(point.recon).map(|node| node.label.as_str());
        return Err(ToolError::new(format!(
            "That point id belongs to {}, not to {}.",
            holder.unwrap_or("another reconstruction"),
            named.unwrap_or("the reconstruction named"),
        )));
    }
    Ok(point)
}

/// `" — loaded: a, b."`, or a note that nothing is, to hang off a
/// "no such reconstruction" message.
fn loaded_list(state: &AppState) -> String {
    if state.scene.is_empty() {
        return " — nothing is loaded.".to_string();
    }
    let labels: Vec<String> = state
        .scene
        .iter()
        .map(|node| format!("{:?}", node.label))
        .collect();
    format!(" — loaded: {}.", labels.join(", "))
}

/// Apply a frame's worth of commands **as the agent**, recording what they did.
///
/// The drain's application phase, with the channel left out so it is reachable
/// from a headless test. Three things happen here that [`apply_with_window`] cannot do for
/// itself:
///
/// - the Action Log's ambient actor is moved to
///   [`Mcp`](crate::action_log::Actor::Mcp) for the whole batch and restored
///   afterwards — one move per frame rather than an `Actor` argument on every
///   `AppState` method;
/// - a **read** is recorded, because it changes no state and so has no state
///   method to log through — and it is recorded from the command *before* the
///   command is applied, so a deferred `screenshot` lines up in order with the
///   commands around it rather than at readback;
/// - a **refusal** is recorded, in the same words the agent receives, because
///   the methods below return their failures rather than logging them.
///
/// A mutating tool that succeeds writes nothing here: the `AppState` and
/// `Viewer3D` methods it called already did, in the same words the GUI's own
/// path produces. Three of them word their own **refusal** as well -- the
/// resection, the adjustment and the camera move own the vocabulary of
/// the operation they refused -- so a failed entry is written here only when the
/// batch's application recorded none, which is what keeps one failure to one
/// entry.
///
/// **Once the viewer is quitting, nothing more is applied.** `quitting` is the
/// caller's flag that the event loop ends after this frame: a `quit` that is not
/// refused sets it, and from then on every command, the rest of this batch and
/// any in a later one, reads included, is refused with `write::QUITTING` and
/// recorded as any refusal is. A write answered as done would otherwise be lost
/// with the viewer, never saved.
///
/// A fourth thing happens before an **editing** command is applied: a camera the
/// human is holding on the node it names ([`crate::camera_lock`]) is ended, as a
/// commit when it has been moved, and a camera model proposal open on that node
/// ([`crate::camera_model_proposal`]) is applied, or dropped when its fit was
/// refused. An edit landing under a held lock would leave
/// the reviewer holding a camera whose stored pose had moved beneath them, and
/// the lock is the viewport's rather than the state's -- which is why the step
/// is here, where the GUI thread applies the command, and not in the tool.
pub(crate) fn apply_as_agent(
    state: &mut AppState,
    viewer: &mut Viewer3D,
    host: &mut dyn crate::window::WindowHost,
    commands: Vec<Command>,
    quitting: &mut bool,
) -> Applied {
    debug_assert_eq!(
        state.action_log.actor(),
        crate::action_log::Actor::User,
        "the agent's commands were applied with the actor already moved",
    );
    state.action_log.set_actor(crate::action_log::Actor::Mcp);
    let mut stale: Vec<ReconId> = Vec::new();
    let outcomes = commands
        .into_iter()
        .map(|command| {
            log::debug!("MCP: applying {command:?}");
            let tool = command.tool_name();
            let kind = command.kind();
            if *quitting {
                let error = ToolError::new(write::QUITTING);
                state
                    .action_log
                    .fail(kind, format!("{tool} failed: {error}"));
                return Outcome::Done(Err(error));
            }
            let run = command.run();
            let query = query_text(state, viewer, &command);
            let renumbers = command.renumbers().map(str::to_string);
            // Before the revision is read, so that the sentence a committed
            // lock records belongs to the commit rather than to the edit that
            // displaced it -- and so that its refusal, if it has one, does not
            // stand in for the tool's own.
            let edits = command
                .edits()
                .and_then(|label| resolve_reconstruction(state, Some(label)).ok());
            stale.extend(
                edits.and_then(|id| crate::camera_lock::exit_implicitly_for(viewer, state, id)),
            );
            // A camera model proposal open on the node an edit names, or on
            // the node a close names, is applied first by the implicit rule,
            // as an edit ending a held lock commits it. Where that starts the
            // background task, the command meets the busy node and is refused
            // with its sentence.
            if let Some(id) = command
                .ends_proposal()
                .and_then(|label| resolve_reconstruction(state, Some(label)).ok())
            {
                stale.extend(state.end_camera_model_proposal_on(id));
            }
            // A view command that leaves camera view (a fit, a look-through, a
            // placement, an explicit exit, a move or an orbit) is a step away
            // from a camera in hand, exactly as `,` and `.` are: the lock ends
            // first, as a commit when it has been moved. A field-of-view change
            // and a turn keep camera view and so keep the lock, as the zoom
            // controls and a free-look drag do. The lock ends before the form
            // runs, whether or not the form then refuses, because the commit
            // reads the pose the viewport is still holding.
            if matches!(command, Command::SetView { view: ref v, .. } if v.leaves_camera_view()) {
                stale.extend(crate::camera_lock::exit_implicitly(viewer, state));
            }
            let before = state.action_log.revision();
            let outcome = apply_with_window(state, viewer, host, command);
            *quitting |= matches!(outcome, Outcome::Quit(_));
            if matches!(outcome, Outcome::Done(Ok(_))) {
                stale.extend(
                    renumbers
                        .as_deref()
                        .and_then(|label| resolve_reconstruction(state, Some(label)).ok()),
                );
            }
            match (&outcome, query) {
                (Outcome::Done(Err(error)), _) if !recorded_a_failure(state, before) => state
                    .action_log
                    .fail(kind, format!("{tool} failed: {error}")),
                (Outcome::Done(Err(_)), _) => {}
                // A read that folds goes through `query`, which puts the
                // tool in both the kind and the run; `screenshot` has no run
                // and is recorded as the discrete act it is.
                (_, Some(text)) => match run {
                    Some(run) => state.action_log.query(run, text),
                    None => state.action_log.record(kind, text),
                },
                (_, None) => {}
            }
            outcome
        })
        .collect();
    state.action_log.set_actor(crate::action_log::Actor::User);
    Applied { outcomes, stale }
}

/// What a frame's batch of commands did.
pub(crate) struct Applied {
    /// One outcome per command, in the order they were applied.
    pub(crate) outcomes: Vec<Outcome>,
    /// The nodes a command renumbered ([`Command::renumbers`]), for the caller
    /// to drop what its panels cached about the image set they had.
    pub(crate) stale: Vec<ReconId>,
}

/// Whether anything applied since revision `before` recorded a refusal of its
/// own.
///
/// The two bulk edits word their own refusals, because the vocabulary of "this
/// resection could not be attempted" belongs to the resection and not to the
/// tool that asked for it. The drain's `{tool} failed: …` row would be a second
/// line saying the same thing, so it is written only where the state wrote
/// none.
fn recorded_a_failure(state: &AppState, before: u64) -> bool {
    state.action_log.since(before).any(|entry| entry.failed)
}
