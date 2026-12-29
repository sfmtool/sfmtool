// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Action Log's view of MCP commands.

use crate::action_log::Kind;
use crate::state::AppState;
use crate::viewer_3d::Viewer3D;

use super::panel_rect::panel_body_size;
use super::{render, CameraImageSel, Command, ScreenshotSource};

// ── The Action Log's view of a command ───────────────────────────────────
//
// A mutating tool writes no entry of its own: it calls the same `AppState` and
// `Viewer3D` methods the GUI calls, and those record — which is what makes the
// actor column trustworthy, since two rows reading the same did the same thing.
// What is left for the drain is the two things no state method can know: the
// name of the tool, for a refusal, and the fact that a read happened at all.
//
// Which reads fold is the drain's knowledge too: a poll is one row per tool,
// but a screenshot is a picture the agent took and presumably looked at, so
// ten in a second are ten lines.

impl Command {
    /// The tool this command came from, as the wire names it.
    pub(crate) fn tool_name(&self) -> &'static str {
        match self {
            Command::GetScene => "get_scene",
            Command::ListCameraImages { .. } => "list_camera_images",
            Command::GetCameraImage { .. } => "get_camera_image",
            Command::GetCameraIntrinsics { .. } => "get_camera_intrinsics",
            Command::GetIntrinsicAdjustments { .. } => "get_intrinsic_adjustments",
            Command::GetColourModel { .. } => "get_colour_model",
            Command::GetColourRecords { .. } => "get_colour_records",
            Command::GetColourResiduals { .. } => "get_colour_residuals",
            Command::GetPoint { .. } => "get_point",
            Command::ListMeasurements { .. } => "list_measurements",
            Command::GetMeasurementScale { .. } => "get_measurement_scale",
            Command::ListAnnotations { .. } => "list_annotations",
            Command::GetAnnotation { .. } => "get_annotation",
            Command::GetMeasurement { .. } => "get_measurement",
            Command::GetMeasurementEndpointViews { .. } => "get_measurement_endpoint_views",
            Command::GetPointReferencePixel { .. } => "get_point_reference_pixel",
            Command::FindPoints { .. } => "find_points",
            Command::GetActionLog { .. } => "get_action_log",
            Command::OpenReconstruction { .. } => "open_reconstruction",
            Command::CloseReconstruction { .. } => "close_reconstruction",
            Command::SelectReconstruction { .. } => "select_reconstruction",
            Command::SelectCameraImage { .. } => "select_camera_image",
            Command::SelectCameraIntrinsics { .. } => "select_camera_intrinsics",
            Command::SelectPoint { .. } => "select_point",
            Command::SelectMeasurement { .. } => "select_measurement",
            Command::SelectAnnotation { .. } => "select_annotation",
            Command::ClearSelection { .. } => "clear_selection",
            Command::SetReconstructionDisplay { .. } => "set_reconstruction_display",
            Command::SetReconstructionTransform { .. } => "set_reconstruction_transform",
            Command::SetReconstructionTransformFromPatch { .. } => {
                "set_reconstruction_transform_from_patch"
            }
            Command::BakeReconstructionTransform { .. } => "bake_reconstruction_transform",
            Command::ScaleReconstructionToMedianMeasurement { .. } => {
                "scale_reconstruction_to_median_measurement"
            }
            Command::SoloReconstruction { .. } => "solo_reconstruction",
            Command::GetImageDetailDisplay => "get_image_detail_display",
            Command::SetImageDetailDisplay { .. } => "set_image_detail_display",
            Command::GetImageDetailView => "get_image_detail_view",
            Command::SetImageDetailView { .. } => "set_image_detail_view",
            Command::GetViewer3dDisplay => "get_viewer_3d_display",
            Command::SetViewer3dDisplay { .. } => "set_viewer_3d_display",
            Command::GetTrackTableQuery => "get_track_table_query",
            Command::SetTrackTableQuery { .. } => "set_track_table_query",
            Command::GetTimingDetail => "get_timing_detail",
            Command::SetTimingDetail { .. } => "set_timing_detail",
            Command::SetView { .. } => "set_view",
            Command::GetWindowLayout => "get_window_layout",
            Command::SetWindowLayout { .. } => "set_window_layout",
            Command::ShowPanel { .. } => "show_panel",
            Command::HidePanel { .. } => "hide_panel",
            Command::Quit { .. } => "quit",
            Command::GetReconstructionHistory { .. } => "get_reconstruction_history",
            Command::Undo { .. } => "undo",
            Command::Redo { .. } => "redo",
            Command::JumpToVersion { .. } => "jump_to_version",
            Command::SaveReconstruction { .. } => "save_reconstruction",
            Command::SavePointPatch { .. } => "save_point_patch",
            Command::DeletePoint { .. } => "delete_point",
            Command::DeletePoints { .. } => "delete_points",
            Command::RetriangulatePoint { .. } => "retriangulate_point",
            Command::RetriangulateAllPoints { .. } => "retriangulate_all_points",
            Command::RefitAllPoints { .. } => "refit_all_points",
            Command::FillSurfaceGaps { .. } => "fill_surface_gaps",
            Command::GetFillSurfaceGapsReport { .. } => "get_fill_surface_gaps_report",
            Command::RunOp { op, .. } => op.id(),
            Command::GetOpValues { .. } => "get_op_values",
            Command::DeleteCameraImage { .. } => "delete_camera_image",
            Command::MoveCameraImage { .. } => "move_camera_image",
            Command::ResectCameraImage { .. } => "resect_camera_image",
            Command::AddCameraImageToTracks { .. } => "add_camera_image_to_tracks",
            Command::AddCameraImages { .. } => "add_camera_images",
            Command::SortCameraImagesByName { .. } => "sort_camera_images_by_name",
            Command::SwitchSiftExtraction { .. } => "switch_sift_extraction_to_sfmtool",
            Command::ListCameraImageCandidates { .. } => "list_camera_image_candidates",
            Command::BundleAdjust { .. } => "bundle_adjust",
            Command::SwitchCameraModel { .. } => "switch_camera_model",
            Command::ApplyCameraModelProposal { .. } => "switch_camera_model",
            Command::ProposeCameraModel { .. } => "propose_camera_model",
            Command::CancelCameraModelProposal { .. } => "cancel_camera_model_proposal",
            Command::ConvertToEmbeddedPatches { .. } => "convert_to_embedded_patches",
            Command::ConvertToPatchSurfaces { .. } => "convert_to_patch_surfaces",
            Command::DropPatchSurfaces { .. } => "drop_patch_surfaces",
            Command::CalibrateColourModel { .. } => "calibrate_colour_model",
            Command::CalibrateUncalibratedImages { .. } => "calibrate_uncalibrated_images",
            Command::DropColourModel { .. } => "drop_colour_model",
            Command::ClearInconsistentColour { .. } => "clear_inconsistent_colour",
            Command::GetBench { .. } => "get_bench",
            Command::GetBenchTrack { .. } => "get_bench_track",
            Command::CreateBenchCluster { .. } => "create_bench_cluster",
            Command::CreateBenchTrack { .. } => "create_bench_track",
            Command::CreateBenchTracks { .. } => "create_bench_tracks",
            Command::CreateTrackAtPixel { .. } => "create_track_at_pixel",
            Command::FindNearbyTracks { .. } => "find_nearby_tracks",
            Command::FocusBenchItem { .. } => "focus_bench_item",
            Command::UnfocusBenchItem => "unfocus_bench_item",
            Command::RenameBenchItem { .. } => "rename_bench_item",
            Command::DiscardBenchItem { .. } => "discard_bench_item",
            Command::DuplicateBenchItem { .. } => "duplicate_bench_item",
            Command::AddBenchTrackObservation { .. } => "add_bench_track_observation",
            Command::TranslateBenchPatch { .. } => "translate_bench_patch",
            Command::ResizeBenchPatch { .. } => "resize_bench_patch",
            Command::ResizeBenchShape { .. } => "resize_bench_shape",
            Command::SpinBenchPatch { .. } => "spin_bench_patch",
            Command::SpinBenchShape { .. } => "spin_bench_shape",
            Command::TiltBenchPatch { .. } => "tilt_bench_patch",
            Command::SightBenchObservation { .. } => "sight_bench_observation",
            Command::ShapeBenchObservation { .. } => "shape_bench_observation",
            Command::SetBenchObservationVerdict { .. } => "set_bench_observation_verdict",
            Command::PinBenchObservations { .. } => "pin_bench_observations",
            Command::UnpinBenchObservations { .. } => "unpin_bench_observations",
            Command::SetBenchTrackReference { .. } => "set_bench_track_reference",
            Command::ApplyBenchTrackThresholds { .. } => "apply_bench_track_thresholds",
            Command::SplitBenchTrack { .. } => "split_bench_track",
            Command::SelectBenchObservations { .. } => "select_bench_observations",
            Command::CommitBenchTrack { .. } => "commit_bench_track",
            Command::PutMeasurementOnBench { .. } => "put_measurement_on_bench",
            Command::PutAnnotationOnBench { .. } => "put_annotation_on_bench",
            Command::CreateBenchEdge { .. } => "create_bench_edge",
            Command::CommitBenchAnnotation { .. } => "commit_bench_annotation",
            Command::AddBenchEdgeVertex { .. } => "add_bench_edge_vertex",
            Command::SetBenchEdgeVertex { .. } => "set_bench_edge_vertex",
            Command::SetBenchEdgeVertexTangent { .. } => "set_bench_edge_vertex_tangent",
            Command::SetBenchEdgeVertexSides { .. } => "set_bench_edge_vertex_sides",
            Command::SetBenchEdgeSides { .. } => "set_bench_edge_sides",
            Command::ReverseBenchEdge { .. } => "reverse_bench_edge",
            Command::RemoveBenchEdgeVertex { .. } => "remove_bench_edge_vertex",
            Command::SetBenchAnnotationLabel { .. } => "set_bench_annotation_label",
            Command::DeleteAnnotation { .. } => "delete_annotation",
            Command::CreateBenchMeasurement { .. } => "create_bench_measurement",
            Command::GetMeasurementAutoCommit => "get_measurement_auto_commit",
            Command::SetMeasurementAutoCommit { .. } => "set_measurement_auto_commit",
            Command::CommitBenchMeasurement { .. } => "commit_bench_measurement",
            Command::SetBenchMeasurementLabel { .. } => "set_bench_measurement_label",
            Command::SetBenchMeasurementDistance { .. } => "set_bench_measurement_distance",
            Command::SetBenchMeasurementEndpoint { .. } => "set_bench_measurement_endpoint",
            Command::DeleteMeasurement { .. } => "delete_measurement",
            Command::FitBenchTrack { .. } => "fit_bench_track",
            Command::FitBenchTrackNormal { .. } => "fit_bench_track_normal",
            Command::SetBenchTrackStage { .. } => "set_bench_track_stage",
            Command::SearchBenchTrackDescriptors { .. } => "search_bench_track_descriptors",
            Command::SearchBenchTrackGeometry { .. } => "search_bench_track_geometry",
            Command::GetChoiceSettings { .. } => "get_choice_settings",
            Command::GetBackgroundTasks { .. } => "get_background_tasks",
            Command::CancelBackgroundTasks { .. } => "cancel_background_tasks",
            Command::Screenshot { .. } => "screenshot",
            Command::GetWidgets { .. } => "get_widgets",
            Command::Input(input) => input.tool_name(),
        }
    }

    /// The node whose **data** this command is about to change, read before it
    /// is applied.
    ///
    /// What a camera held in hand is ended for: the value under it is about to
    /// move. Distinct from [`Self::renumbers`], which is read afterwards and is
    /// about the caches a succeeded command invalidated -- the cursor moves are
    /// there and not here, because a cursor move under a held lock is what
    /// `camera_lock::resnap_camera_view` follows, moving the lock to its
    /// photograph's new index and taking its stored pose again from the
    /// version the cursor lands on, rather than something the lock has to be
    /// given up for.
    pub(super) fn edits(&self) -> Option<&str> {
        match self {
            Command::DeletePoint {
                reconstruction_label,
                ..
            }
            | Command::DeletePoints {
                reconstruction_label,
                ..
            }
            | Command::RetriangulatePoint {
                reconstruction_label,
                ..
            }
            | Command::RetriangulateAllPoints {
                reconstruction_label,
                ..
            }
            | Command::RefitAllPoints {
                reconstruction_label,
            }
            | Command::RunOp {
                reconstruction_label,
                ..
            }
            | Command::FillSurfaceGaps {
                request:
                    super::fill_surface_gaps::FillSurfaceGapsRequest {
                        reconstruction_label,
                        ..
                    },
            }
            | Command::DeleteCameraImage {
                reconstruction_label,
                ..
            }
            | Command::MoveCameraImage {
                reconstruction_label,
                ..
            }
            | Command::ResectCameraImage {
                reconstruction_label,
                ..
            }
            | Command::AddCameraImageToTracks {
                reconstruction_label,
                ..
            }
            | Command::AddCameraImages {
                reconstruction_label,
                ..
            }
            // A camera held in hand is named by its image's index, which the
            // sort moves.
            | Command::SortCameraImagesByName {
                reconstruction_label,
            }
            | Command::SwitchSiftExtraction {
                reconstruction_label,
            }
            | Command::BundleAdjust {
                reconstruction_label,
                ..
            }
            | Command::SwitchCameraModel {
                reconstruction_label,
                ..
            }
            | Command::ApplyCameraModelProposal {
                reconstruction_label,
                ..
            }
            // Not an edit, but it opens a proposal, which ends a held lock as
            // an edit does.
            | Command::ProposeCameraModel {
                reconstruction_label,
                ..
            }
            | Command::BakeReconstructionTransform {
                reconstruction_label,
            }
            // Moves every camera centre, so a camera held in hand would be
            // left standing at a pose of the old scale.
            | Command::ScaleReconstructionToMedianMeasurement {
                reconstruction_label,
                ..
            }
            | Command::ConvertToEmbeddedPatches {
                reconstruction_label,
            }
            | Command::ConvertToPatchSurfaces {
                reconstruction_label,
            }
            | Command::DropPatchSurfaces {
                reconstruction_label,
            }
            | Command::CalibrateColourModel {
                reconstruction_label,
            }
            | Command::CalibrateUncalibratedImages {
                reconstruction_label,
            }
            | Command::DropColourModel {
                reconstruction_label,
            }
            | Command::ClearInconsistentColour {
                reconstruction_label,
            }
            // The one bench step that writes the reconstruction. Every other
            // one changes the bench beside it, which is not the value a lock
            // is held over.
            | Command::CommitBenchTrack {
                reconstruction_label,
                ..
            } => Some(reconstruction_label),
            _ => None,
        }
    }

    /// The node on which an open camera model proposal is ended, by the
    /// implicit rule, before this command is applied.
    ///
    /// Every command [`Self::edits`] names but the two that are the proposal's
    /// own (opening one, and applying it), and the commands that give a node a
    /// version which that list leaves out. A close ends it in
    /// `close_reconstruction` itself, which knows which nodes it closes.
    pub(super) fn ends_proposal(&self) -> Option<&str> {
        match self {
            Command::ApplyCameraModelProposal { .. } | Command::ProposeCameraModel { .. } => None,
            Command::CreateTrackAtPixel {
                reconstruction_label,
                ..
            }
            | Command::FindNearbyTracks {
                reconstruction_label,
                ..
            }
            // The two measurement edits push a version of the value. They move
            // nothing a held camera stands on, so they are not `edits`.
            | Command::CommitBenchMeasurement {
                reconstruction_label,
                ..
            }
            | Command::DeleteMeasurement {
                reconstruction_label,
                ..
            }
            // The two annotation edits, for the same reason.
            | Command::CommitBenchAnnotation {
                reconstruction_label,
                ..
            }
            | Command::DeleteAnnotation {
                reconstruction_label,
                ..
            }
            // A reframe pushes a version too, though it is not an edit.
            | Command::SetReconstructionTransform {
                reconstruction_label,
                ..
            }
            | Command::SetReconstructionTransformFromPatch {
                reconstruction_label,
                ..
            } => Some(reconstruction_label),
            _ => self.edits(),
        }
    }

    /// The node this command may have renumbered, once it has succeeded.
    ///
    /// A bulk edit gives the node a whole new base and a cursor move lands on
    /// one, so an image index or a point index a panel cached is afterwards a
    /// statement about something else. The drain drops those caches for the
    /// nodes named here, exactly as the menus and the Edit History panel do
    /// around the same `AppState` calls. A point edit is not here, for the same
    /// reason the GUI keeps its caches across one: the base does not move.
    ///
    /// A camera move renumbers no image and deletes no point, so with no point
    /// edit pending it renumbers nothing (a pending one is folded in first,
    /// closing up deleted slots), but it installs a whole new base either way,
    /// so what the panels cached *about* the geometry describes a value the
    /// node no longer holds. It is here for that, which is the same drop the
    /// lock's own commit makes in the window.
    ///
    /// The bundle adjustment and the resection are **not** here, though they
    /// renumber as hard as anything does: they run in the background, so the node
    /// has not been renumbered yet when this is read. The frame drops those caches
    /// when the version actually lands, off `Polled::installed`.
    pub(super) fn renumbers(&self) -> Option<&str> {
        match self {
            Command::DeleteCameraImage {
                reconstruction_label,
                ..
            }
            // Every image takes the index its name gives it.
            | Command::SortCameraImagesByName {
                reconstruction_label,
            }
            // Nothing is renumbered, but the `.sift` files the panels cached are
            // looked for elsewhere afterwards.
            | Command::SwitchSiftExtraction {
                reconstruction_label,
            }
            // The bake installs a whole new base and renumbers nothing of its
            // own, which is the camera move's case.
            | Command::BakeReconstructionTransform {
                reconstruction_label,
            }
            // The bake's case: a whole new base, nothing renumbered.
            | Command::ScaleReconstructionToMedianMeasurement {
                reconstruction_label,
                ..
            }
            | Command::MoveCameraImage {
                reconstruction_label,
                ..
            }
            // The switch renumbers nothing of its own either, but it installs a whole new
            // base with another camera, which is what the intrinsics panel and
            // the image overlay cached their curves from.
            | Command::SwitchCameraModel {
                reconstruction_label,
                ..
            }
            // Its Apply pushes the switch alone on the GUI thread on a node
            // whose observations carry no pixel, which is the direct switch's
            // case; the version the background task pushes otherwise drops the
            // caches when it lands.
            | Command::ApplyCameraModelProposal {
                reconstruction_label,
                ..
            }
            | Command::Undo {
                reconstruction_label,
            }
            | Command::Redo {
                reconstruction_label,
            }
            | Command::JumpToVersion {
                reconstruction_label,
                ..
            }
            // A commit writes a point where its origin was, and a replaced
            // point takes a new index, so the panels' cached tables are a
            // statement about a value the node no longer holds -- which is the
            // drop the window makes around the same call.
            | Command::CommitBenchTrack {
                reconstruction_label,
                ..
            }
            // A retriangulated point is a delete-and-re-add and takes a new
            // index for the same reason, so the same drop applies. Its
            // whole-value sibling is not here, for the reason the adjustment is
            // not: it runs in the background and has renumbered nothing yet.
            | Command::RetriangulatePoint {
                reconstruction_label,
                ..
            } => Some(reconstruction_label),
            _ => None,
        }
    }

    /// What the entry the drain writes for this command folds with.
    ///
    /// A read folds per tool, so a poll is one row however often it asks —
    /// except `screenshot`, which is discrete: a reader wants to know how many
    /// pictures were taken and of what. A mutating command records through the
    /// `AppState` / `Viewer3D` method it calls, which chooses its own run, and
    /// a refusal never folds, so `None` is the answer for everything else.
    pub(crate) fn run(&self) -> crate::action_log::Run {
        match self.kind() {
            Kind::Query(tool) if !matches!(self, Command::Screenshot { .. }) => Some(tool),
            _ => None,
        }
    }

    /// The Action Log kind a refusal of this command is filed under.
    ///
    /// A failed entry never coalesces, so this is about where the row belongs
    /// rather than about folding — but it should still be the kind the tool's
    /// success would have been.
    pub(crate) fn kind(&self) -> Kind {
        match self {
            Command::GetScene
            | Command::ListCameraImages { .. }
            | Command::ListCameraImageCandidates { .. }
            | Command::GetCameraImage { .. }
            | Command::GetCameraIntrinsics { .. }
            | Command::GetIntrinsicAdjustments { .. }
            | Command::GetColourModel { .. }
            | Command::GetColourRecords { .. }
            | Command::GetColourResiduals { .. }
            | Command::GetPoint { .. }
            | Command::ListMeasurements { .. }
            | Command::GetMeasurementScale { .. }
            | Command::ListAnnotations { .. }
            | Command::GetAnnotation { .. }
            | Command::GetMeasurement { .. }
            | Command::GetMeasurementEndpointViews { .. }
            | Command::GetPointReferencePixel { .. }
            | Command::FindPoints { .. }
            | Command::GetActionLog { .. }
            | Command::GetWindowLayout
            | Command::GetImageDetailDisplay
            | Command::GetImageDetailView
            | Command::GetViewer3dDisplay
            | Command::GetTrackTableQuery
            | Command::GetTimingDetail
            | Command::GetMeasurementAutoCommit
            | Command::GetReconstructionHistory { .. }
            | Command::GetFillSurfaceGapsReport { .. }
            | Command::GetOpValues { .. }
            | Command::GetChoiceSettings { .. }
            | Command::GetBackgroundTasks { .. }
            | Command::GetBench { .. }
            | Command::GetBenchTrack { .. }
            | Command::GetWidgets { .. }
            | Command::Screenshot { .. } => Kind::Query(self.tool_name()),
            Command::OpenReconstruction { .. }
            | Command::CloseReconstruction { .. }
            | Command::SaveReconstruction { .. }
            | Command::SavePointPatch { .. } => Kind::File,
            // The kind every edit, cursor move and refusal of one is filed
            // under, whoever asked for it.
            Command::Undo { .. }
            | Command::Redo { .. }
            | Command::JumpToVersion { .. }
            | Command::DeletePoint { .. }
            | Command::DeletePoints { .. }
            | Command::RetriangulatePoint { .. }
            | Command::RetriangulateAllPoints { .. }
            | Command::RefitAllPoints { .. }
            | Command::FillSurfaceGaps { .. }
            | Command::RunOp { .. }
            | Command::DeleteCameraImage { .. }
            | Command::MoveCameraImage { .. }
            | Command::ResectCameraImage { .. }
            | Command::AddCameraImageToTracks { .. }
            | Command::AddCameraImages { .. }
            | Command::SortCameraImagesByName { .. }
            | Command::SwitchSiftExtraction { .. }
            | Command::BundleAdjust { .. }
            | Command::SwitchCameraModel { .. }
            | Command::ApplyCameraModelProposal { .. }
            | Command::BakeReconstructionTransform { .. }
            | Command::ScaleReconstructionToMedianMeasurement { .. }
            | Command::ConvertToEmbeddedPatches { .. }
            | Command::ConvertToPatchSurfaces { .. }
            | Command::DropPatchSurfaces { .. }
            | Command::CalibrateColourModel { .. }
            | Command::CalibrateUncalibratedImages { .. }
            | Command::DropColourModel { .. }
            | Command::ClearInconsistentColour { .. }
            // The two bench steps whose row is an `Edit`, because each is one
            // (`specs/gui/edits/commit-track.md`, `specs/gui/measurement-view.md`).
            | Command::CommitBenchTrack { .. }
            | Command::CommitBenchMeasurement { .. }
            | Command::DeleteMeasurement { .. }
            | Command::CommitBenchAnnotation { .. }
            | Command::DeleteAnnotation { .. }
            | Command::CancelBackgroundTasks { .. } => Kind::Edit,
            // Every other bench step writes the bench beside the
            // reconstruction, which is the kind the panel's own refusals carry.
            Command::CreateBenchCluster { .. }
            | Command::CreateBenchTrack { .. }
            | Command::CreateBenchTracks { .. }
            // Its row puts the track on the bench; the commit that follows
            // writes its own `Edit` row.
            | Command::CreateTrackAtPixel { .. }
            // Its refusals are the bench's; a run that commits writes its row
            // as an `Edit` itself.
            | Command::FindNearbyTracks { .. }
            | Command::PutMeasurementOnBench { .. }
            | Command::CreateBenchMeasurement { .. }
            | Command::PutAnnotationOnBench { .. }
            | Command::CreateBenchEdge { .. }
            | Command::AddBenchEdgeVertex { .. }
            | Command::SetBenchEdgeVertex { .. }
            | Command::SetBenchEdgeVertexTangent { .. }
            | Command::SetBenchEdgeVertexSides { .. }
            | Command::SetBenchEdgeSides { .. }
            | Command::ReverseBenchEdge { .. }
            | Command::RemoveBenchEdgeVertex { .. }
            | Command::SetBenchAnnotationLabel { .. }
            | Command::SetBenchMeasurementLabel { .. }
            | Command::SetBenchMeasurementDistance { .. }
            | Command::SetBenchMeasurementEndpoint { .. }
            | Command::RenameBenchItem { .. }
            | Command::DiscardBenchItem { .. }
            | Command::DuplicateBenchItem { .. }
            | Command::AddBenchTrackObservation { .. }
            | Command::TranslateBenchPatch { .. }
            | Command::ResizeBenchPatch { .. }
            | Command::ResizeBenchShape { .. }
            | Command::SpinBenchPatch { .. }
            | Command::SpinBenchShape { .. }
            | Command::TiltBenchPatch { .. }
            | Command::SightBenchObservation { .. }
            | Command::ShapeBenchObservation { .. }
            | Command::SetBenchObservationVerdict { .. }
            | Command::PinBenchObservations { .. }
            | Command::UnpinBenchObservations { .. }
            | Command::SetBenchTrackReference { .. }
            | Command::ApplyBenchTrackThresholds { .. }
            | Command::SplitBenchTrack { .. }
            | Command::FitBenchTrack { .. }
            | Command::FitBenchTrackNormal { .. }
            | Command::SetBenchTrackStage { .. }
            | Command::SearchBenchTrackDescriptors { .. }
            | Command::SearchBenchTrackGeometry { .. } => Kind::Bench,
            Command::SelectReconstruction { .. }
            | Command::SelectCameraImage { .. }
            | Command::SelectCameraIntrinsics { .. }
            | Command::SelectPoint { .. }
            | Command::SelectMeasurement { .. }
            | Command::SelectAnnotation { .. }
            | Command::SelectBenchObservations { .. }
            // Not bench steps: the focused item is beside the selection and
            // outside every version.
            | Command::FocusBenchItem { .. }
            | Command::UnfocusBenchItem
            | Command::ClearSelection { .. } => Kind::Selection,
            Command::SetReconstructionDisplay { .. }
            | Command::SoloReconstruction { .. }
            // A reframe pushes a version and is still not an edit: nothing it
            // does reaches the file, which is the bench step's case exactly.
            | Command::SetReconstructionTransform { .. }
            | Command::SetReconstructionTransformFromPatch { .. } => Kind::Scene,
            // The kind the HUD's own controls record under: the Image Detail
            // toolbar is the same sort of thing on a different panel, and the
            // Action Log toolbar's timing checkbox on a third.
            // The panel's view is a panel control like the rest of them: the
            // zoom and the pan are what its own wheel and drag move, and
            // nothing about them reaches the reconstruction.
            Command::SetImageDetailDisplay { .. }
            | Command::SetImageDetailView { .. }
            | Command::SetViewer3dDisplay { .. }
            | Command::SetTrackTableQuery { .. }
            | Command::SetTimingDetail { .. }
            // The checkbox's own row is a `Display` row, as Detailed timing's
            // is; a commit its tick makes writes its own `Edit` row.
            | Command::SetMeasurementAutoCommit { .. } => Kind::Display,
            // A proposal is viewer state, as a camera held in hand is; its
            // rows are `View` rows until Apply writes an `Edit`.
            Command::SetView { .. }
            | Command::ProposeCameraModel { .. }
            | Command::CancelCameraModelProposal { .. } => Kind::View,
            // Its own kind: what the input then does is recorded as it would be
            // for a person, under whatever kind that is.
            Command::Input(_) => Kind::Input,
            Command::ShowPanel { .. } | Command::HidePanel { .. } => Kind::Layout,
            // The session the viewer started with is the one it ends.
            Command::Quit { .. } => Kind::Session,
            // One call, two portions, and a refusal has to be filed somewhere:
            // under the panels when it carried a panel portion — the coarser of
            // the two, and the one a reader looks for a layout refusal in —
            // and under the window otherwise.
            Command::SetWindowLayout { document } => {
                if document.get("layout").is_some() {
                    Kind::Layout
                } else {
                    Kind::Window
                }
            }
        }
    }
}

/// The Action Log text for a **read-only** tool, or `None` for a mutating one.
///
/// Written by the drain from the command rather than by the tool, because a
/// read changes no state and so has no state method to log through. Built
/// *before* the command is applied, so a deferred `screenshot` lines up in
/// order with the commands around it rather than at readback.
pub(crate) fn query_text(state: &AppState, viewer: &Viewer3D, command: &Command) -> Option<String> {
    // A call that named no reconstruction read the selected one, and the log
    // should say which that was rather than leaving the row ambiguous.
    let named = |label: &Option<String>| match label {
        Some(label) => label.clone(),
        None => state
            .selected_recon
            .and_then(|id| render::label_of(state, id))
            .unwrap_or_else(|| "(none selected)".to_string()),
    };
    Some(match command {
        Command::GetScene => "get_scene".to_string(),
        Command::ListCameraImages {
            reconstruction_label,
            offset,
            limit,
        } => format!(
            "list_camera_images {} {offset}..{}",
            named(reconstruction_label),
            offset + limit
        ),
        Command::ListCameraImageCandidates {
            reconstruction_label,
        } => format!(
            "list_camera_image_candidates {}",
            named(reconstruction_label)
        ),
        Command::GetCameraImage {
            reconstruction_label,
            camera_image,
        } => format!(
            "get_camera_image {} {}",
            named(reconstruction_label),
            camera_image_text(camera_image)
        ),
        Command::GetCameraIntrinsics {
            reconstruction_label,
            camera_intrinsics_index,
        } => format!(
            "get_camera_intrinsics {} #{camera_intrinsics_index}",
            named(reconstruction_label)
        ),
        Command::GetIntrinsicAdjustments {
            reconstruction_label,
            camera_intrinsics_index,
        } => format!(
            "get_intrinsic_adjustments {} #{camera_intrinsics_index}",
            named(reconstruction_label)
        ),
        Command::GetColourModel {
            reconstruction_label,
        } => format!("get_colour_model {}", named(reconstruction_label)),
        Command::GetColourRecords {
            reconstruction_label,
            offset,
            limit,
        } => format!(
            "get_colour_records {} {offset}..{}",
            named(reconstruction_label),
            offset.saturating_add(*limit)
        ),
        Command::GetColourResiduals {
            reconstruction_label,
            offset,
            limit,
        } => format!(
            "get_colour_residuals {} {offset}..{}",
            named(reconstruction_label),
            offset.saturating_add(*limit)
        ),
        Command::GetPoint { point } => format!("get_point {}", point_text(point)),
        Command::ListMeasurements {
            reconstruction_label,
        } => format!("list_measurements {}", named(reconstruction_label)),
        Command::GetMeasurement {
            reconstruction_label,
            measurement_kind,
            measurement_index,
            item,
        } => match (item, measurement_index) {
            (Some(item), _) => format!(
                "get_measurement {} item {item}",
                named(reconstruction_label)
            ),
            (None, index) => format!(
                "get_measurement {} {} #{}",
                named(reconstruction_label),
                measurement_kind.name(),
                index.map_or_else(|| "?".to_string(), |i| i.to_string())
            ),
        },
        Command::ListAnnotations {
            reconstruction_label,
        } => format!("list_annotations {}", named(reconstruction_label)),
        Command::GetAnnotation {
            reconstruction_label,
            annotation_kind,
            annotation_index,
            item,
        } => match (item, annotation_index) {
            (Some(item), _) => {
                format!("get_annotation {} item {item}", named(reconstruction_label))
            }
            (None, index) => format!(
                "get_annotation {} {} #{}",
                named(reconstruction_label),
                annotation_kind.name(),
                index.map_or_else(|| "?".to_string(), |i| i.to_string())
            ),
        },
        Command::GetMeasurementEndpointViews {
            reconstruction_label,
            item,
            endpoint,
        } => format!(
            "get_measurement_endpoint_views {reconstruction_label} {} endpoint {}",
            item.as_deref().unwrap_or("(focused item)"),
            endpoint.letter()
        ),
        Command::GetPointReferencePixel {
            reconstruction_label,
            point,
        } => format!(
            "get_point_reference_pixel {reconstruction_label} {}",
            point_text(point)
        ),
        Command::FindPoints { request } => format!(
            "find_points {} {}..{}",
            named(&request.reconstruction_label),
            request.offset,
            request.offset + request.limit
        ),
        Command::GetActionLog { since_revision, .. } => {
            format!("get_action_log since {since_revision}")
        }
        Command::GetWindowLayout => "get_window_layout".to_string(),
        Command::GetChoiceSettings {
            tool,
            setting,
            choice,
        } => format!("get_choice_settings {tool} {setting} {choice}"),
        Command::GetBackgroundTasks { operation_id } => match operation_id {
            Some(id) => format!("get_background_tasks #{id}"),
            None => "get_background_tasks".to_string(),
        },
        Command::GetImageDetailDisplay => "get_image_detail_display".to_string(),
        Command::GetImageDetailView => "get_image_detail_view".to_string(),
        Command::GetViewer3dDisplay => "get_viewer_3d_display".to_string(),
        Command::GetTrackTableQuery => "get_track_table_query".to_string(),
        Command::GetTimingDetail => "get_timing_detail".to_string(),
        Command::GetMeasurementAutoCommit => "get_measurement_auto_commit".to_string(),
        Command::GetReconstructionHistory {
            reconstruction_label,
        } => format!("get_reconstruction_history {reconstruction_label}"),
        Command::GetFillSurfaceGapsReport {
            reconstruction_label,
            page,
        } => format!(
            "get_fill_surface_gaps_report {reconstruction_label} {}..{}",
            page.offset,
            page.offset + page.limit
        ),
        Command::GetOpValues {
            reconstruction_label,
            serial,
            points,
        } => format!(
            "get_op_values {reconstruction_label} {} for {} points",
            serial.as_deref().unwrap_or("(the newest run)"),
            points.len()
        ),
        Command::GetBench {
            reconstruction_label,
        } => format!("get_bench {reconstruction_label}"),
        Command::GetBenchTrack {
            reconstruction_label,
            track,
        } => format!(
            "get_bench_track {reconstruction_label} {}",
            track.as_deref().unwrap_or("(the focused item)")
        ),
        Command::Screenshot {
            panel,
            hud,
            max_dimension,
            crop,
            widgets,
        } => {
            let source = match (panel, hud) {
                (None, _) => ScreenshotSource::Window,
                (Some(crate::dock::Tab::Viewer3D), false) => ScreenshotSource::ViewportRender,
                (Some(panel), _) => ScreenshotSource::Panel(*panel),
            };
            // A crop is the picture's size before `max_dimension` shrinks it,
            // exactly as a whole target is.
            let [width, height] = match crop {
                Some([_, _, width, height]) => scaled_size([*width, *height], *max_dimension),
                None => screenshot_size(state, viewer, source, *max_dimension),
            };
            let target = match source {
                ScreenshotSource::Window => "window",
                ScreenshotSource::ViewportRender => crate::dock::Tab::Viewer3D.wire_name(),
                ScreenshotSource::Panel(panel) => panel.wire_name(),
            };
            let without_hud = if matches!(source, ScreenshotSource::ViewportRender) {
                " without HUD"
            } else {
                ""
            };
            let with_widgets = if *widgets { " with widgets" } else { "" };
            format!(
                "screenshot {target}{} {width}×{height}{without_hud}{with_widgets}",
                crop_text(crop)
            )
        }
        Command::GetWidgets { panel, crop } => format!(
            "get_widgets {}{}",
            panel.map_or("window", |panel| panel.wire_name()),
            crop_text(crop)
        ),
        _ => return None,
    })
}

/// `images/IMG_0007.jpg`, or `#7` where the call named an index.
fn camera_image_text(selector: &CameraImageSel) -> String {
    match selector {
        CameraImageSel::Index(index) => format!("#{index}"),
        CameraImageSel::Name(name) => name.clone(),
    }
}

/// A point query as the user would have typed it.
fn point_text(query: &crate::goto_point::PointQuery) -> String {
    match query {
        crate::goto_point::PointQuery::Index(index) => format!("#{index}"),
        crate::goto_point::PointQuery::Qualified { hash, index } => format!("pt3d_{hash}_{index}"),
    }
}

/// The size a screenshot taken this frame would come back at.
///
/// The window, the panel or the viewport as last laid out, shrunk by
/// `max_dimension` exactly as the readback shrinks the pixels — so the log
/// line, the caption and the image agree. A panel's rectangle is the one this
/// frame's predecessor laid out, which is the right size in every frame but the
/// one that opened the panel.
pub(super) fn screenshot_size(
    state: &AppState,
    viewer: &Viewer3D,
    source: ScreenshotSource,
    max_dimension: Option<u32>,
) -> [u32; 2] {
    let [width, height] = match source {
        ScreenshotSource::Window => state
            .window
            .as_ref()
            .map(|info| info.inner_size)
            .unwrap_or([0, 0]),
        ScreenshotSource::ViewportRender => viewer.panel_size,
        ScreenshotSource::Panel(panel) => {
            let scale = state
                .window
                .as_ref()
                .map(|info| info.scale_factor)
                .unwrap_or(1.0);
            panel_body_size(&state.dock, panel, scale as f32).unwrap_or([0, 0])
        }
    };
    scaled_size([width, height], max_dimension)
}

/// ` crop 0,0 400×200`, or nothing when the call named no crop.
fn crop_text(crop: &Option<[u32; 4]>) -> String {
    match crop {
        Some([x, y, width, height]) => format!(" crop {x},{y} {width}×{height}"),
        None => String::new(),
    }
}

/// A size shrunk by `max_dimension` exactly as the readback shrinks the pixels.
fn scaled_size([width, height]: [u32; 2], max_dimension: Option<u32>) -> [u32; 2] {
    let Some(limit) = max_dimension else {
        return [width, height];
    };
    let longest = width.max(height);
    if longest <= limit || longest == 0 {
        return [width, height];
    }
    let scale = f64::from(limit) / f64::from(longest);
    [
        ((f64::from(width) * scale).round() as u32).max(1),
        ((f64::from(height) * scale).round() as u32).max(1),
    ]
}
