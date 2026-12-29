// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The tool table, and the parse from a `tools/call` argument object to a
//! [`Command`].
//!
//! Tool names and argument names *are* the API — they live in client configs
//! and in the prompts people write against them — so the vocabulary here obeys
//! one rule without exception: **one entity, one spelled-out word, in tool
//! names, arguments and reply fields alike.** No abbreviations, and no word
//! that names two things. See "The wire vocabulary" in
//! `specs/gui/mcp-server.md` for what that buys and what it costs.
//!
//! The catalog families live in [`mod@catalog`] and the parser stays here. Together
//! they state what each tool accepts; a catalog-wide test walks both halves so
//! an advertised schema and its parser cannot drift.

use serde_json::{json, Map, Value};
use sfmtool_core::bench::{check_label, BenchError};
use sfmtool_ops::{DynOp, Op, ResectImage};

use super::input::{InputCommand, ModifierKeys, PointerTarget, ScrollDelta, MAX_DRAG_POINTS};
use super::{
    Angles, CameraImageSel, CloseTarget, Command, DisplayChange, Movement, Placement, RelativeView,
    SelectionScope, ToolError, ViewCommand,
};
use crate::action_log::Actor;
use crate::dock::Tab;
use crate::goto_point::{parse_point_query, PointQuery};
use crate::scene::PointStyle;
use crate::state::edits::{operation_of, ConfiguredOp};

/// What a tool does to the viewer, which is all the MCP annotations need to
/// know.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolKind {
    /// Changes nothing.
    Read,
    /// Changes the scene, the selection, the view, or what a loaded
    /// reconstruction holds. Never a file on disk: an edit makes a new version
    /// in memory, and undo puts it back.
    Write,
    /// Writes a file the call names. Two tools, `save_reconstruction` and
    /// `save_point_patch`, and the reason the kind exists at all: they are the
    /// calls on this surface that can overwrite, by name, something the human
    /// cannot undo.
    Save,
    /// Presses what a person could press: `click`, `hover`, `drag`, `scroll`,
    /// `press_key` and `type_text`. What the input then does is decided by the
    /// widget it lands on, and that includes File ▸ Save, File ▸ Quit and the
    /// items that open a file chooser, so these are advertised as destructive
    /// with `Save`.
    Input,
    /// Ends the viewer. One tool, `quit`, and destructive with `Save` and
    /// `Input`: a forced quit loses every change that is not on disk.
    Quit,
    /// Unloads reconstructions. One tool, `close_reconstruction`, and
    /// destructive with `Quit`: a forced close loses the closed nodes' changes
    /// that are not on disk, and no undo brings back a node that is gone.
    Close,
}

/// The topic a tool is listed under, for a reader who wants the tools in
/// groups rather than as one list. Every tool has exactly one, a required
/// field of [`ToolSpec`], and the variants are declared in the order the
/// groups are listed: `tools/list` reports the tools grouped in that order,
/// and the tables of `specs/gui/mcp-server.md` § "The tool surface" follow it.
///
/// A category is not on the wire as a field. MCP has no field for one, so it
/// reaches a reader through the catalog outside the viewer
/// (`sfm_explorer::tool_catalog`) and the order of `tools/list`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ToolCategory {
    SceneAndSelection,
    FilesAndVersions,
    CameraImagesIntrinsicsAndPoints,
    Measurements,
    Annotations,
    Editing,
    Bench,
    BenchObservationsAndPatches,
    DisplayAndView,
    WindowAndPanels,
    BackgroundTasksAndActionLog,
    ScreenshotsAndInput,
}

impl ToolCategory {
    /// Every category, in the order they are listed.
    #[cfg(test)]
    pub(crate) const ALL: [ToolCategory; 12] = [
        ToolCategory::SceneAndSelection,
        ToolCategory::FilesAndVersions,
        ToolCategory::CameraImagesIntrinsicsAndPoints,
        ToolCategory::Measurements,
        ToolCategory::Annotations,
        ToolCategory::Editing,
        ToolCategory::Bench,
        ToolCategory::BenchObservationsAndPatches,
        ToolCategory::DisplayAndView,
        ToolCategory::WindowAndPanels,
        ToolCategory::BackgroundTasksAndActionLog,
        ToolCategory::ScreenshotsAndInput,
    ];

    /// The heading the category's tools are listed under.
    pub(crate) fn title(self) -> &'static str {
        match self {
            ToolCategory::SceneAndSelection => "Scene and selection",
            ToolCategory::FilesAndVersions => "Files and versions",
            ToolCategory::CameraImagesIntrinsicsAndPoints => "Camera images, intrinsics and points",
            ToolCategory::Measurements => "Measurements",
            ToolCategory::Annotations => "Annotations",
            ToolCategory::Editing => "Editing a reconstruction",
            ToolCategory::Bench => "The bench",
            ToolCategory::BenchObservationsAndPatches => "Bench track observations and patches",
            ToolCategory::DisplayAndView => "Display and view",
            ToolCategory::WindowAndPanels => "Window and panels",
            ToolCategory::BackgroundTasksAndActionLog => "Background tasks and the Action Log",
            ToolCategory::ScreenshotsAndInput => "Screenshots and input",
        }
    }
}

/// One advertised tool.
pub(crate) struct ToolSpec {
    pub(crate) name: &'static str,
    pub(crate) description: &'static str,
    pub(crate) kind: ToolKind,
    pub(crate) category: ToolCategory,
    pub(crate) schema: Value,
    /// At least one call of the tool, written by hand with a caption, which
    /// `sfm_explorer::tool_catalog` hands to readers outside the viewer.
    /// `mcp::tests::catalog` runs each through [`parse`], so an example that
    /// stops fitting the tool's arguments fails the tests.
    pub(crate) examples: Vec<super::ToolExample>,
}

/// Every tool this surface advertises, in the order `tools/list` reports them:
/// grouped by [`ToolCategory`], in the families' order within a category.
mod catalog;

pub(crate) fn catalog() -> &'static [ToolSpec] {
    static CATALOG: std::sync::OnceLock<Vec<ToolSpec>> = std::sync::OnceLock::new();
    CATALOG.get_or_init(catalog::build_catalog)
}

// ── The parse ────────────────────────────────────────────────────────────

/// Build the [`Command`] a `tools/call` asked for.
///
/// The schemas in `catalog` are closed and typed, so a compliant client will not
/// reach most of these errors; they are here because a tool call arrives from
/// whatever the agent actually sent, and "silently did something else" is the
/// one answer this surface must never give.
pub(crate) fn parse(
    name: &str,
    arguments: Option<&Map<String, Value>>,
) -> Result<Command, ToolError> {
    static EMPTY: std::sync::OnceLock<Map<String, Value>> = std::sync::OnceLock::new();
    let map = arguments.unwrap_or_else(|| EMPTY.get_or_init(Map::new));
    let args = Args { tool: name, map };

    // A tool's closed input schema is the single source of truth for its
    // top-level vocabulary. Unknown names deliberately skip this lookup and
    // reach the match's existing unknown-tool error below.
    if let Some(spec) = catalog().iter().find(|spec| spec.name == name) {
        let allowed = spec.schema["properties"]
            .as_object()
            .expect("every tool schema has object properties")
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        args.reject_unknown(&allowed)?;
    }

    let command = match name {
        "get_scene" => Command::GetScene,
        "list_camera_images" => Command::ListCameraImages {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            offset: args.optional_usize("offset")?.unwrap_or(0),
            limit: args
                .optional_usize_at_least("limit", 1)?
                .unwrap_or(super::read::DEFAULT_LIMIT),
        },
        "get_camera_image" => Command::GetCameraImage {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
        },
        "get_camera_intrinsics" => Command::GetCameraIntrinsics {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            camera_intrinsics_index: args.required_usize("camera_intrinsics_index")?,
        },
        "get_intrinsic_adjustments" => Command::GetIntrinsicAdjustments {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            camera_intrinsics_index: args.required_usize("camera_intrinsics_index")?,
        },
        "get_colour_model" => Command::GetColourModel {
            reconstruction_label: args.optional_string("reconstruction_label")?,
        },
        "get_colour_records" => Command::GetColourRecords {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            offset: args.optional_usize("offset")?.unwrap_or(0),
            limit: args
                .optional_usize_at_least("limit", 1)?
                .unwrap_or(super::read::DEFAULT_LIMIT),
        },
        "get_colour_residuals" => Command::GetColourResiduals {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            offset: args.optional_usize("offset")?.unwrap_or(0),
            limit: args
                .optional_usize_at_least("limit", 1)?
                .unwrap_or(super::read::DEFAULT_LIMIT),
        },
        "get_point" => Command::GetPoint {
            point: args.point("point")?,
        },
        "find_points" => Command::FindPoints {
            request: super::find_points::FindPointsRequest {
                reconstruction_label: args.optional_string("reconstruction_label")?,
                bounds: args.column_bounds("bounds")?,
                seen_in_camera_image: match args.get("seen_in_camera_image") {
                    None | Some(Value::Null) => None,
                    Some(_) => Some(args.camera_image("seen_in_camera_image")?),
                },
                order_by: args.order_by("order_by")?,
                columns: args.track_table_columns("columns")?,
                offset: args.optional_usize("offset")?.unwrap_or(0),
                limit: args
                    .optional_usize_at_least("limit", 1)?
                    .unwrap_or(super::read::DEFAULT_LIMIT)
                    .min(super::read::MAX_LIMIT),
            },
        },
        "get_action_log" => Command::GetActionLog {
            since_revision: args.optional_u64("since_revision")?.unwrap_or(0),
            limit: args
                .optional_usize_at_least("limit", 1)?
                .unwrap_or(super::read::ACTION_LOG_DEFAULT_LIMIT),
            actors: args.actors("actors")?,
            detail: args.optional_bool("detail")?.unwrap_or(false),
        },
        "open_reconstruction" => Command::OpenReconstruction {
            path: std::path::PathBuf::from(args.required_string("path")?),
        },
        "close_reconstruction" => {
            let all = args.optional_bool("all")?.unwrap_or(false);
            let label = args.optional_string("reconstruction_label")?;
            let discard_unsaved = args
                .optional_bool("force_close_no_confirmation_no_save")?
                .unwrap_or(false);
            match (all, label) {
                (true, None) => Command::CloseReconstruction {
                    target: CloseTarget::All,
                    discard_unsaved,
                },
                (false, Some(label)) => Command::CloseReconstruction {
                    target: CloseTarget::One(label),
                    discard_unsaved,
                },
                (true, Some(_)) => {
                    return Err(args.error(
                        "takes either reconstruction_label or all: true, not both — \"close this \
                         one\" and \"close everything\" are different requests.",
                    ))
                }
                (false, None) => {
                    return Err(args
                        .error("needs a reconstruction_label, or all: true to clear the scene."))
                }
            }
        }
        "select_reconstruction" => Command::SelectReconstruction {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "select_camera_image" => Command::SelectCameraImage {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
        },
        "select_camera_intrinsics" => Command::SelectCameraIntrinsics {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            camera_intrinsics_index: args.required_usize("camera_intrinsics_index")?,
        },
        "select_point" => Command::SelectPoint {
            point: args.point("point")?,
        },
        "list_measurements" => Command::ListMeasurements {
            reconstruction_label: args.optional_string("reconstruction_label")?,
        },
        "list_annotations" => Command::ListAnnotations {
            reconstruction_label: args.optional_string("reconstruction_label")?,
        },
        "get_annotation" => Command::GetAnnotation {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            annotation_kind: args.annotation_kind()?,
            annotation_index: args.optional_usize("annotation_index")?,
            item: args.optional_string("item")?,
        },
        "get_measurement_scale" => Command::GetMeasurementScale {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            unit: args.length_unit()?,
        },
        "get_measurement" => Command::GetMeasurement {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            measurement_kind: args.measurement_kind()?,
            measurement_index: args.optional_usize("measurement_index")?,
            item: args.optional_string("item")?,
        },
        "select_measurement" => Command::SelectMeasurement {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            measurement_kind: args.measurement_kind()?,
            measurement_index: args.required_usize("measurement_index")?,
            endpoint: match args.optional_string("endpoint")? {
                None => None,
                Some(name) => Some(args.endpoint_side(&name)?),
            },
        },
        "select_annotation" => Command::SelectAnnotation {
            reconstruction_label: args.optional_string("reconstruction_label")?,
            annotation_kind: args.annotation_kind()?,
            annotation_index: args.required_usize("annotation_index")?,
        },
        "get_measurement_endpoint_views" => Command::GetMeasurementEndpointViews {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            endpoint: args.endpoint_side(&args.required_string("endpoint")?)?,
        },
        "get_point_reference_pixel" => Command::GetPointReferencePixel {
            reconstruction_label: args.required_string("reconstruction_label")?,
            point: args.point("point")?,
        },
        "set_bench_measurement_endpoint" => Command::SetBenchMeasurementEndpoint {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            endpoint: args.endpoint_side(&args.required_string("endpoint")?)?,
            camera_image: args.camera_image("camera_image")?,
            pixel: args.required_pixel_f64("pixel")?,
        },
        "clear_selection" => {
            let scope = match args.optional_string("scope")?.as_deref() {
                None | Some("all") => SelectionScope::All,
                Some("camera_image") => SelectionScope::CameraImage,
                Some("camera_intrinsics") => SelectionScope::CameraIntrinsics,
                Some("point") => SelectionScope::Point,
                Some(other) => {
                    return Err(args.error(format!(
                        "does not know the scope {other:?} — expected all, camera_image, \
                         camera_intrinsics or point."
                    )))
                }
            };
            Command::ClearSelection { scope }
        }
        "set_reconstruction_display" => {
            let change = DisplayChange {
                visible: args.optional_bool("visible")?,
                interactive: args.optional_bool("interactive")?,
                show_points: args.optional_bool("show_points")?,
                show_camera_images: args.optional_bool("show_camera_images")?,
                point_style: match args.optional_string("point_style")? {
                    None => None,
                    Some(name) => Some(PointStyle::from_wire_name(&name).ok_or_else(|| {
                        args.error(format!(
                            "does not know the point style {name:?} — expected dots, squares or patches."
                        ))
                    })?),
                },
                show_points_at_infinity: args.optional_bool("show_points_at_infinity")?,
                // Doubly optional: absent leaves the tint alone, an explicit
                // null clears it.
                tint: match args.map.get("tint") {
                    None => None,
                    Some(Value::Null) => Some(None),
                    Some(Value::String(name)) => Some(Some(name.clone())),
                    Some(_) => return Err(args.error("wants tint to be a palette name or null.")),
                },
            };
            if change == DisplayChange::default() {
                return Err(args.error("was given nothing to change."));
            }
            Command::SetReconstructionDisplay {
                reconstruction_label: args.required_string("reconstruction_label")?,
                change,
            }
        }
        "set_reconstruction_transform" => {
            let transform = args
                .map
                .get("transform")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    args.error(
                        "needs transform, an object carrying rotation_wxyz, translation and \
                         scale.",
                    )
                })?;
            let inner = Args {
                tool: "set_reconstruction_transform.transform",
                map: transform,
            };
            inner.reject_unknown_nested()?;
            let rotation_wxyz = inner.required_vec4("rotation_wxyz")?;
            let translation = inner.required_vec3("translation")?;
            let scale = inner.required_f64("scale")?;
            if rotation_wxyz.iter().all(|c| *c == 0.0) {
                return Err(inner.error("needs a rotation_wxyz with some length to normalise."));
            }
            if !(scale.is_finite() && scale > 0.0) {
                return Err(inner.error(format!(
                    "needs a positive, finite scale, not {}.",
                    sfmtool_core::readable::Readable(scale)
                )));
            }
            Command::SetReconstructionTransform {
                reconstruction_label: args.required_string("reconstruction_label")?,
                rotation_wxyz,
                translation,
                scale,
            }
        }
        "set_reconstruction_transform_from_patch" => {
            let mode = args.required_string("mode")?;
            let mode =
                crate::display_transform::PatchReframe::from_wire_name(&mode).ok_or_else(|| {
                    args.error(format!(
                        "does not know the mode {mode:?}: expected set_to_origin, \
                         align_normal_to_z, translate_to_origin or translate_to_xy_plane."
                    ))
                })?;
            Command::SetReconstructionTransformFromPatch {
                reconstruction_label: args.required_string("reconstruction_label")?,
                mode,
            }
        }
        "bake_reconstruction_transform" => Command::BakeReconstructionTransform {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "scale_reconstruction_to_median_measurement" => {
            Command::ScaleReconstructionToMedianMeasurement {
                reconstruction_label: args.required_string("reconstruction_label")?,
                unit: args.length_unit()?,
            }
        }
        "solo_reconstruction" => Command::SoloReconstruction {
            reconstruction_label: args.optional_string("reconstruction_label")?,
        },
        "get_image_detail_display" => Command::GetImageDetailDisplay,
        // Every vocabulary this tool has is static — seven modes, two ladders,
        // the bounds on a size filter — so the whole call is validated here and
        // `apply` cannot fail. That is what makes a refusal atomic.
        "set_image_detail_display" => Command::SetImageDetailDisplay {
            change: super::display::parse_change(&args)?,
        },
        "get_image_detail_view" => Command::GetImageDetailView,
        // The one-target rule, the zoom's range and the targets that refuse a
        // zoom are all settled here, before a `Command` exists: what is left
        // for the tool body is resolving the handles, which is the part that
        // needs the scene.
        "set_image_detail_view" => Command::SetImageDetailView {
            request: super::display::parse_view(&args)?,
        },
        "get_viewer_3d_display" => Command::GetViewer3dDisplay,
        // The ranges are the HUD sliders' and static, so the whole call is
        // checked here and `apply` cannot fail, as `set_image_detail_display`.
        "set_viewer_3d_display" => Command::SetViewer3dDisplay {
            change: super::viewer_3d_display::parse_change(&args)?,
        },
        "get_track_table_query" => Command::GetTrackTableQuery,
        // The column names and the bound syntax are `find_points`', checked
        // here; what is left for `apply` is the one refusal that depends on
        // the query already held.
        "set_track_table_query" => Command::SetTrackTableQuery {
            change: super::track_table_query::parse_change(&args)?,
        },
        "get_timing_detail" => Command::GetTimingDetail,
        // Required rather than a toggle, for the reason `solo_reconstruction`
        // takes the state it wants: an agent issuing a toggle cannot know the
        // outcome without reading first, and a retried call would undo itself.
        "set_timing_detail" => Command::SetTimingDetail {
            enabled: args.required_bool("enabled")?,
        },
        "set_view" => parse_set_view(&args)?,
        "get_window_layout" => Command::GetWindowLayout,
        "set_window_layout" => {
            let document = Value::Object(args.map.clone());
            // Carried through unparsed: `WindowLayout::from_value` reads it in
            // the tool body, so a document the viewer will not accept is a
            // refusal the agent and the Action Log both see, in the layout
            // parser's own words with its path. The one thing checked here is
            // the tool's own rule — that a call has to ask for something —
            // which is the parser's own definition of empty, so the two cannot
            // come to disagree about what an empty document is.
            if crate::layout::WindowLayout::from_value(&document)
                .is_ok_and(|document| document.is_empty())
            {
                return Err(args.error("was given nothing to do — pass window, layout, or both."));
            }
            Command::SetWindowLayout { document }
        }
        "show_panel" => Command::ShowPanel {
            panel: args.panel("panel_name")?,
        },
        "hide_panel" => Command::HidePanel {
            panel: args.panel("panel_name")?,
        },
        "quit" => Command::Quit {
            discard_unsaved: args
                .optional_bool("force_quit_no_confirmation_no_save")?
                .unwrap_or(false),
        },
        "get_reconstruction_history" => Command::GetReconstructionHistory {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "undo" => Command::Undo {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "redo" => Command::Redo {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "jump_to_version" => Command::JumpToVersion {
            reconstruction_label: args.required_string("reconstruction_label")?,
            serial: args.required_string("serial")?,
        },
        "save_reconstruction" => Command::SaveReconstruction {
            reconstruction_label: args.required_string("reconstruction_label")?,
            path: args.optional_string("path")?.map(std::path::PathBuf::from),
            minimal: args.optional_bool("minimal")?.unwrap_or(false),
            workspace_path: args.optional_string("workspace_path")?,
        },
        "save_point_patch" => Command::SavePointPatch {
            reconstruction_label: args.required_string("reconstruction_label")?,
            point: args.point("point")?,
            path: std::path::PathBuf::from(args.required_string("path")?),
        },
        "delete_point" => Command::DeletePoint {
            reconstruction_label: args.required_string("reconstruction_label")?,
            point: args.point("point")?,
        },
        "delete_measurement" => Command::DeleteMeasurement {
            reconstruction_label: args.required_string("reconstruction_label")?,
            measurement_kind: args.measurement_kind()?,
            measurement_index: args.required_usize("measurement_index")?,
        },
        "delete_annotation" => Command::DeleteAnnotation {
            reconstruction_label: args.required_string("reconstruction_label")?,
            annotation_kind: args.annotation_kind()?,
            annotation_index: args.required_usize("annotation_index")?,
        },
        "put_annotation_on_bench" => Command::PutAnnotationOnBench {
            reconstruction_label: args.required_string("reconstruction_label")?,
            annotation_kind: args.annotation_kind()?,
            annotation_index: args.required_usize("annotation_index")?,
        },
        // The side flags have no default: a caller states both.
        "create_bench_edge" => Command::CreateBenchEdge {
            reconstruction_label: args.required_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
            pixel: args.required_pixel_f64("pixel")?,
            tangent: args.required_direction("tangent")?,
            surface_left: args.required_bool("surface_left")?,
            surface_right: args.required_bool("surface_right")?,
        },
        "commit_bench_annotation" => Command::CommitBenchAnnotation {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
        },
        // With no tangent the step takes the offered one, and with no flags
        // those of the vertex before; one flag alone states neither.
        "add_bench_edge_vertex" => Command::AddBenchEdgeVertex {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            vertex: args.optional_usize_at_least("vertex", 1)?,
            camera_image: args.camera_image("camera_image")?,
            pixel: args.required_pixel_f64("pixel")?,
            tangent: args.optional_numbers::<2>("tangent")?,
            sides: args.optional_edge_sides()?,
        },
        "set_bench_edge_vertex" => Command::SetBenchEdgeVertex {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            vertex: args.required_usize("vertex")?,
            camera_image: args.camera_image("camera_image")?,
            pixel: args.required_pixel_f64("pixel")?,
            tangent: args.optional_numbers::<2>("tangent")?,
        },
        "set_bench_edge_vertex_tangent" => Command::SetBenchEdgeVertexTangent {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            vertex: args.required_usize("vertex")?,
            tangent: args.required_direction("tangent")?,
        },
        "set_bench_edge_vertex_sides" => Command::SetBenchEdgeVertexSides {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            vertex: args.required_usize("vertex")?,
            surface_left: args.required_bool("surface_left")?,
            surface_right: args.required_bool("surface_right")?,
        },
        "set_bench_edge_sides" => Command::SetBenchEdgeSides {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            surface_left: args.required_bool("surface_left")?,
            surface_right: args.required_bool("surface_right")?,
        },
        "reverse_bench_edge" => Command::ReverseBenchEdge {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
        },
        "remove_bench_edge_vertex" => Command::RemoveBenchEdgeVertex {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            vertex: args.required_usize("vertex")?,
        },
        "set_bench_annotation_label" => Command::SetBenchAnnotationLabel {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            label: args.required_string("label")?,
        },
        "put_measurement_on_bench" => Command::PutMeasurementOnBench {
            reconstruction_label: args.required_string("reconstruction_label")?,
            measurement_kind: args.measurement_kind()?,
            measurement_index: args.required_usize("measurement_index")?,
        },
        "create_bench_measurement" => Command::CreateBenchMeasurement {
            reconstruction_label: args.required_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
            pixel: args.required_pixel_f64("pixel")?,
        },
        "get_measurement_auto_commit" => Command::GetMeasurementAutoCommit,
        // Required rather than a toggle, as `set_timing_detail` takes it.
        "set_measurement_auto_commit" => Command::SetMeasurementAutoCommit {
            enabled: args.required_bool("enabled")?,
        },
        "commit_bench_measurement" => Command::CommitBenchMeasurement {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
        },
        "set_bench_measurement_label" => Command::SetBenchMeasurementLabel {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            label: args.required_string("label")?,
        },
        "set_bench_measurement_distance" => Command::SetBenchMeasurementDistance {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
            distance: args.distance_text("distance")?,
        },
        "delete_points" => Command::DeletePoints {
            reconstruction_label: args.required_string("reconstruction_label")?,
            points: args.point_indexes("points")?,
        },
        "delete_camera_image" => Command::DeleteCameraImage {
            reconstruction_label: args.required_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
        },
        "move_camera_image" => {
            let pose = args
                .map
                .get("world_from_camera")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    args.error(
                        "needs world_from_camera, an object carrying rotation_wxyz and \
                         translation.",
                    )
                })?;
            let inner = Args {
                tool: "move_camera_image.world_from_camera",
                map: pose,
            };
            inner.reject_unknown_nested()?;
            Command::MoveCameraImage {
                reconstruction_label: args.required_string("reconstruction_label")?,
                camera_image: args.camera_image("camera_image")?,
                rotation_wxyz: inner.required_vec4("rotation_wxyz")?,
                translation: inner.required_vec3("translation")?,
            }
        }
        "resect_camera_image" => Command::ResectCameraImage {
            reconstruction_label: args.required_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
        },
        "add_camera_image_to_tracks" => Command::AddCameraImageToTracks {
            reconstruction_label: args.required_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
        },
        "add_camera_images" => Command::AddCameraImages {
            reconstruction_label: args.required_string("reconstruction_label")?,
            images: args.images_to_add("images")?,
        },
        "sort_camera_images_by_name" => Command::SortCameraImagesByName {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "switch_sift_extraction_to_sfmtool" => Command::SwitchSiftExtraction {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "list_camera_image_candidates" => Command::ListCameraImageCandidates {
            reconstruction_label: args.optional_string("reconstruction_label")?,
        },
        "bundle_adjust" => Command::BundleAdjust {
            reconstruction_label: args.required_string("reconstruction_label")?,
            release_focal: args.optional_bool("release_focal")?.unwrap_or(false),
            release_distortion: args.optional_bool("release_distortion")?.unwrap_or(false),
            release_principal_point: args
                .optional_bool("release_principal_point")?
                .unwrap_or(false),
            release_image_focal: args.optional_bool("release_image_focal")?.unwrap_or(false),
            release_image_principal_point: args
                .optional_bool("release_image_principal_point")?
                .unwrap_or(false),
            release_image_radial_bspline: args
                .optional_bool("release_image_radial_bspline")?
                .unwrap_or(false),
            release_image_rolling_shutter: args
                .optional_bool("release_image_rolling_shutter")?
                .unwrap_or(false),
            rolling_shutter_scanlines: args.scanlines_choice("rolling_shutter_scanlines")?,
            cameras: args.camera_releases("cameras")?,
            free_points_cross: args.optional_bool("free_points_cross")?.unwrap_or(true),
            decision_steps: args.optional_bool("decision_steps")?.unwrap_or(false),
            image_prior: args.image_prior("image_prior")?,
        },
        // The proposal form applies the open proposal, whose fit is already
        // stated, so it takes none of the fit's arguments.
        "switch_camera_model" if args.optional_bool("proposal")?.unwrap_or(false) => {
            for key in [
                "camera_model",
                "coeff_count",
                "spline_domain_deg",
                "theta_fit_deg",
                "drop_per_image_adjustments",
            ] {
                if args.map.get(key).is_some_and(|value| !value.is_null()) {
                    return Err(ToolError::new(format!(
                        "switch_camera_model with proposal: true applies the open proposal \
                         and takes no {key}; change the proposal with propose_camera_model."
                    )));
                }
            }
            Command::ApplyCameraModelProposal {
                reconstruction_label: args.required_string("reconstruction_label")?,
                camera: args.optional_usize("camera_intrinsics_index")?,
            }
        }
        "switch_camera_model" => Command::SwitchCameraModel {
            reconstruction_label: args.required_string("reconstruction_label")?,
            request: crate::state::edits::SwitchCameraModelRequest {
                camera: args.required_usize("camera_intrinsics_index")?,
                camera_model: args.optional_string("camera_model")?,
                coeff_count: args.optional_usize("coeff_count")?,
                spline_domain_deg: args.optional_f64("spline_domain_deg")?,
                theta_fit_deg: args.optional_f64("theta_fit_deg")?,
                drop_image_adjustments: args.per_image_drops("drop_per_image_adjustments")?,
            },
        },
        "propose_camera_model" => Command::ProposeCameraModel {
            reconstruction_label: args.required_string("reconstruction_label")?,
            request: crate::state::edits::SwitchCameraModelRequest {
                camera: args.required_usize("camera_intrinsics_index")?,
                camera_model: args.optional_string("camera_model")?,
                coeff_count: args.optional_usize("coeff_count")?,
                spline_domain_deg: args.optional_f64("spline_domain_deg")?,
                theta_fit_deg: args.optional_f64("theta_fit_deg")?,
                drop_image_adjustments: args.per_image_drops("drop_per_image_adjustments")?,
            },
            preview_retriangulation: args.optional_bool("preview_retriangulation")?,
            animate: args.optional_bool("animate")?,
        },
        "cancel_camera_model_proposal" => Command::CancelCameraModelProposal {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "convert_to_embedded_patches" => Command::ConvertToEmbeddedPatches {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "convert_to_patch_surfaces" => Command::ConvertToPatchSurfaces {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "drop_patch_surfaces" => Command::DropPatchSurfaces {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "calibrate_colour_model" => Command::CalibrateColourModel {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "calibrate_uncalibrated_images" => Command::CalibrateUncalibratedImages {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "drop_colour_model" => Command::DropColourModel {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "clear_inconsistent_colour" => Command::ClearInconsistentColour {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "retriangulate_point" => Command::RetriangulatePoint {
            reconstruction_label: args.required_string("reconstruction_label")?,
            point: args.point("point")?,
            fit: args.retriangulate_fit()?,
        },
        "retriangulate_all_points" => Command::RetriangulateAllPoints {
            reconstruction_label: args.required_string("reconstruction_label")?,
            fit: args.retriangulate_fit()?,
        },
        "refit_all_points" => Command::RefitAllPoints {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        // An op's tool with an arm of its own: its argument is a normal step,
        // read as `fit_bench_track_normal` reads one.
        "refine_all_normals" => Command::RunOp {
            reconstruction_label: args.required_string("reconstruction_label")?,
            op: args
                .normal_step(Some(crate::normal_step::NormalStep::masked_plane()))?
                .refine_all()
                .map_err(|e| args.error(format!("refuses its settings: {e}")))?,
        },
        "fill_surface_gaps" => Command::FillSurfaceGaps {
            request: args.fill_surface_gaps_request()?,
        },
        "get_fill_surface_gaps_report" => Command::GetFillSurfaceGapsReport {
            reconstruction_label: args.required_string("reconstruction_label")?,
            page: super::fill_surface_gaps::ReportPage {
                offset: args.optional_usize("offset")?.unwrap_or(0),
                limit: args
                    .optional_usize_at_least("limit", 1)?
                    .unwrap_or(super::read::DEFAULT_LIMIT)
                    .min(super::read::MAX_LIMIT),
                include_dropped: args.optional_bool("include_dropped")?.unwrap_or(false),
            },
        },
        "get_op_values" => Command::GetOpValues {
            reconstruction_label: args.required_string("reconstruction_label")?,
            serial: args.optional_string("serial")?,
            points: args.optional_points("points", super::read::MAX_LIMIT)?,
        },
        "get_bench" => Command::GetBench {
            reconstruction_label: args.required_string("reconstruction_label")?,
        },
        "get_bench_track" => Command::GetBenchTrack {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
        },
        "create_bench_cluster" => Command::CreateBenchCluster {
            reconstruction_label: args.required_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
            seed: parse_seed(&args)?,
            label: args.new_item_label("label")?,
        },
        "create_bench_track" => Command::CreateBenchTrack {
            reconstruction_label: args.required_string("reconstruction_label")?,
            point: args.point("point")?,
            label: args.new_item_label("label")?,
        },
        "create_bench_tracks" => Command::CreateBenchTracks {
            reconstruction_label: args.required_string("reconstruction_label")?,
            points: args.bench_points("points")?,
        },
        "create_track_at_pixel" => Command::CreateTrackAtPixel {
            reconstruction_label: args.required_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
            pixel: args
                .optional_numbers::<2>("pixel")?
                .ok_or_else(|| args.error("needs pixel."))?,
            label: args.new_item_label("label")?,
        },
        "find_nearby_tracks" => Command::FindNearbyTracks {
            reconstruction_label: args.required_string("reconstruction_label")?,
            camera_image: args.camera_image("camera_image")?,
            pixel: args
                .optional_numbers::<2>("pixel")?
                .ok_or_else(|| args.error("needs pixel."))?,
            commit: args.optional_bool("commit")?.unwrap_or(true),
            label: args.new_item_label("label")?,
        },
        "focus_bench_item" => Command::FocusBenchItem {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.required_string("item")?,
        },
        "unfocus_bench_item" => Command::UnfocusBenchItem,
        "rename_bench_item" => Command::RenameBenchItem {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.required_string("item")?,
            label: args.required_string("label")?,
        },
        "discard_bench_item" => Command::DiscardBenchItem {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.required_string("item")?,
        },
        "add_bench_track_observation" => Command::AddBenchTrackObservation {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            camera_image: args.camera_image("camera_image")?,
            seed: parse_seed(&args)?,
        },
        "duplicate_bench_item" => Command::DuplicateBenchItem {
            reconstruction_label: args.required_string("reconstruction_label")?,
            item: args.optional_string("item")?,
        },
        "translate_bench_patch" => Command::TranslateBenchPatch {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            to: translate_target(&args)?,
        },
        "sight_bench_observation" => Command::SightBenchObservation {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observation: args.required_usize("observation")?,
            pixel: args.required_pixel_f64("pixel")?,
        },
        "shape_bench_observation" => Command::ShapeBenchObservation {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observation: args.required_usize("observation")?,
            shape: args
                .optional_affine("shape")?
                .ok_or_else(|| args.error("needs shape: a 2x2 affine.".to_string()))?,
        },
        "resize_bench_patch" => Command::ResizeBenchPatch {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            to: resize_target(&args)?,
        },
        "resize_bench_shape" => Command::ResizeBenchShape {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observation: args.required_usize("observation")?,
            edge: args.edge("edge")?,
            pixel: args.required_pixel_f64("pixel")?,
        },
        "tilt_bench_patch" => Command::TiltBenchPatch {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            normal: args.required_vec3("normal")?,
        },
        "spin_bench_patch" => Command::SpinBenchPatch {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            angle_deg: args.required_f64("angle_deg")?,
        },
        "spin_bench_shape" => Command::SpinBenchShape {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observation: args.required_usize("observation")?,
            angle_deg: args.required_f64("angle_deg")?,
        },
        "set_bench_observation_verdict" => Command::SetBenchObservationVerdict {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observation: args.required_usize("observation")?,
            verdict: args.verdict("verdict")?,
        },
        "pin_bench_observations" => Command::PinBenchObservations {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            rows: args.pin_rows()?,
        },
        "unpin_bench_observations" => Command::UnpinBenchObservations {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            rows: args.pin_rows()?,
        },
        "set_bench_track_reference" => Command::SetBenchTrackReference {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observation: args.required_usize("observation")?,
        },
        "apply_bench_track_thresholds" => Command::ApplyBenchTrackThresholds {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            thresholds: super::ThresholdChange {
                min_zncc: args.optional_f64("min_zncc")?,
                min_zncc_middle: args.optional_f64("min_zncc_middle")?,
                cluster_min_zncc: args.optional_f64("cluster_min_zncc")?,
                cluster_min_zncc_middle: args.optional_f64("cluster_min_zncc_middle")?,
                max_shift_px: args.optional_f64("max_shift_px")?,
                max_zncc_self_similarity_radius: args
                    .optional_f64("max_zncc_self_similarity_radius")?,
                max_projection_error_px: args.optional_f64("max_projection_error_px")?,
                geometry_search_min_relative_zncc: args
                    .optional_f64("geometry_search_min_relative_zncc")?,
                geometry_search_min_relative_zncc_long_move: args
                    .optional_f64("geometry_search_min_relative_zncc_long_move")?,
            },
        },
        "split_bench_track" => Command::SplitBenchTrack {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observations: args.observations("observations")?,
        },
        "select_bench_observations" => Command::SelectBenchObservations {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observations: args.observations("observations")?,
        },
        "commit_bench_track" => Command::CommitBenchTrack {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
        },
        "fit_bench_track" => Command::FitBenchTrack {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            sigma_px: args.sigma_px("sigma_px")?,
        },
        "fit_bench_track_normal" => Command::FitBenchTrackNormal {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            step: args.normal_step(None)?,
        },
        "set_bench_track_stage" => Command::SetBenchTrackStage {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            stage: args.stage("stage")?,
            sigma_px: args.sigma_px("sigma_px")?,
        },
        "search_bench_track_descriptors" => Command::SearchBenchTrackDescriptors {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observation: args.required_usize("observation")?,
            radius_px: args.optional_f64("radius_px")?,
            min_inliers: args.optional_usize("min_inliers")?,
        },
        "search_bench_track_geometry" => Command::SearchBenchTrackGeometry {
            reconstruction_label: args.required_string("reconstruction_label")?,
            track: args.optional_string("track")?,
            observation: args.required_usize("observation")?,
        },
        "get_choice_settings" => {
            let tool = args.required_string("tool")?;
            let setting = args.required_string("setting")?;
            let choice = args.required_string("choice")?;
            // Looked up here so that `sfm explorer-call` refuses a name there
            // is none of without a viewer.
            super::choices::get_choice_settings(&tool, &setting, &choice)?;
            Command::GetChoiceSettings {
                tool,
                setting,
                choice,
            }
        }
        "get_background_tasks" => Command::GetBackgroundTasks {
            operation_id: args.optional_u64("operation_id")?,
        },
        "cancel_background_tasks" => Command::CancelBackgroundTasks {
            operation_ids: args.operation_ids("operation_ids")?,
        },
        "screenshot" => {
            let panel = match args.map.get("panel_name") {
                None | Some(Value::Null) => None,
                Some(_) => Some(args.panel("panel_name")?),
            };
            let hud = args.optional_bool("hud")?.unwrap_or(true);
            // `hud` is a statement about the picture *underneath* what egui
            // painted, and only the 3D Viewer has one. Refused elsewhere rather
            // than read as a request to draw the frame differently: a panel
            // drawn differently for a screenshot would hand the agent a picture
            // the human never saw.
            if !hud && panel != Some(Tab::Viewer3D) {
                return Err(args.error(
                    "takes hud only with panel_name \"viewer_3d\": hud applies to the 3D Viewer \
                     only; the other panels have no picture underneath what is drawn on them.",
                ));
            }
            let widgets = args.optional_bool("widgets")?.unwrap_or(false);
            if widgets && !hud {
                return Err(args.error(
                    "takes widgets: true only with the HUD: the render target under it has no \
                     widgets on it. Leave hud out to list the widgets of the 3D Viewer panel.",
                ));
            }
            Command::Screenshot {
                panel,
                hud,
                max_dimension: args
                    .optional_usize_at_least(
                        "max_dimension",
                        super::frame::MIN_MAX_DIMENSION as usize,
                    )?
                    .map(|d| d.min(u32::MAX as usize) as u32),
                crop: args.crop("crop_px")?,
                widgets,
            }
        }
        "get_widgets" => Command::GetWidgets {
            panel: match args.map.get("panel_name") {
                None | Some(Value::Null) => None,
                Some(_) => Some(args.panel("panel_name")?),
            },
            crop: args.crop("crop_px")?,
        },
        "click" => Command::Input(InputCommand::Click {
            target: pointer_target(&args)?,
            button: args.mouse_button("mouse_button")?,
            count: match args.optional_usize("count")? {
                None | Some(1) => 1,
                Some(2) => 2,
                Some(_) => {
                    return Err(args.error(
                        "wants count to be 1 or 2: a click or a double click. egui reads a \
                         third click as a triple click, which no widget of this viewer answers.",
                    ))
                }
            },
            modifiers: args.modifier_keys("modifiers")?,
        }),
        "hover" => match args.optional_bool("leave")? {
            Some(true) => {
                let with: Vec<&str> = ["at_px", "widget", "panel_name"]
                    .into_iter()
                    .filter(|key| args.map.contains_key(*key))
                    .collect();
                if !with.is_empty() {
                    return Err(args.error(format!(
                        "was given {} with leave: true. The pointer leaves the window, so there \
                         is nothing to aim at; give leave alone.",
                        with.join(" and ")
                    )));
                }
                Command::Input(InputCommand::Leave)
            }
            _ => Command::Input(InputCommand::Hover {
                target: pointer_target(&args)?,
            }),
        },
        "drag" => Command::Input(InputCommand::Drag {
            panel: match args.map.get("panel_name") {
                None | Some(Value::Null) => None,
                Some(_) => Some(args.panel("panel_name")?),
            },
            path_px: args.drag_path("path_px")?,
            button: args.mouse_button("mouse_button")?,
            modifiers: args.modifier_keys("modifiers")?,
        }),
        "scroll" => Command::Input(InputCommand::Scroll {
            target: pointer_target(&args)?,
            delta: args.scroll_delta()?,
            modifiers: args.modifier_keys("modifiers")?,
        }),
        "press_key" => {
            let panel = match args.map.get("panel_name") {
                None | Some(Value::Null) => None,
                Some(_) => Some(args.panel("panel_name")?),
            };
            let at_px = args.optional_numbers::<2>("at_px")?;
            Command::Input(InputCommand::PressKey {
                key: args.key("key")?,
                modifiers: args.modifier_keys("modifiers")?,
                over: (panel.is_some() || at_px.is_some())
                    .then_some(PointerTarget::At { panel, at_px }),
            })
        }
        "type_text" => {
            let text = args.required_string("text")?;
            if text.is_empty() {
                return Err(args.error("has nothing to type: text is empty."));
            }
            Command::Input(InputCommand::TypeText {
                text,
                widget: args.widget("widget")?,
            })
        }
        // A tool with no arm of its own is an op's, named by the op's id. Resect
        // Image has one, resect_camera_image, which names the image as the other
        // tools do.
        other => match sfmtool_ops::registry::op(other)
            .filter(|op| operation_of(*op).is_ok() && op.id() != ResectImage::ID)
        {
            Some(op) => Command::RunOp {
                reconstruction_label: args.required_string("reconstruction_label")?,
                op: args.configured_op(op)?,
            },
            None => {
                return Err(ToolError::new(format!(
                    "There is no tool named {other:?}. Call tools/list for what this viewer \
                     offers."
                )))
            }
        },
    };
    Ok(command)
}

/// The three seed forms the two bench creates share, told apart by which field
/// is present.
///
/// A `.sift` feature carries its own position and its own keypoint frame, so a
/// call that named one has said everything there is to say about where the
/// observation goes: a pixel or a shape alongside it would be a second answer
/// to a question already answered, and is refused rather than silently losing
/// to one or the other. A pixel takes at most one statement of size, since an
/// affine shape already says how large the patch is.
fn parse_seed(args: &Args) -> Result<crate::bench::Seed, ToolError> {
    let present = |key: &str| args.map.contains_key(key);
    if let Some(feature) = args.optional_u32("feature")? {
        let with: Vec<&str> = ["pixel", "radius_px", "affine"]
            .into_iter()
            .filter(|key| present(key))
            .collect();
        if !with.is_empty() {
            return Err(args.error(format!(
                "was given {} with feature — a .sift feature carries its own position and its \
                 own shape.",
                with.join(" and ")
            )));
        }
        return Ok(crate::bench::Seed::Feature { feature });
    }
    let Some(pixel) = args.optional_numbers::<2>("pixel")? else {
        return Err(args.error(
            "needs somewhere to seed from: a pixel, a pixel with radius_px or affine, or a \
             feature.",
        ));
    };
    if present("radius_px") && present("affine") {
        return Err(args.error(
            "was given both radius_px and affine — an affine shape already says how large the \
             patch is.",
        ));
    }
    if let Some(shape) = args.optional_affine("affine")? {
        return Ok(crate::bench::Seed::Affine { pixel, shape });
    }
    Ok(crate::bench::Seed::Pixel {
        pixel,
        radius_px: args.radius("radius_px")?.map(f64::from),
    })
}

/// `set_view`: one of its absolute forms or the relative family, and whether
/// to ease into it.
///
/// `animate` applies to every form that moves the camera, which is every form
/// but `exit_camera_view`: leaving camera view keeps the camera where it is, so
/// there is nothing to ease, and a flag that did nothing would leave the agent
/// believing it had asked for something.
fn parse_set_view(args: &Args) -> Result<Command, ToolError> {
    let animate = args.optional_bool("animate")?.unwrap_or(false);
    let view = parse_view_command(args)?;
    if animate && view == ViewCommand::ExitCameraView {
        return Err(args.error(
            "was given animate with exit_camera_view, which leaves the camera where it is — \
             there is no move to animate.",
        ));
    }
    Ok(Command::SetView { view, animate })
}

/// `set_view`'s forms, told apart by which field is present.
///
/// The absolute forms are exclusive and the check is up front, because they
/// are *intents* rather than representations: a call carrying both `fit` and
/// `position` has no answer, and guessing one would move the camera somewhere
/// the agent did not ask for. The explicit camera is one form however many of
/// its pieces a call carries, so any of them puts the call in it. The relative
/// forms (`move`, `turn`, `orbit`) each start from where the view stands, so
/// they may ride together, in the fixed order `view::relative` applies them,
/// but not beside an absolute form, which would leave them nothing to start
/// from that the caller could have seen.
fn parse_view_command(args: &Args) -> Result<ViewCommand, ToolError> {
    let present = |key: &str| args.map.contains_key(key);
    let explicit: Vec<&str> = PLACEMENT_KEYS
        .into_iter()
        .filter(|key| present(key))
        .collect();
    let forms: Vec<&str> = [
        "fit",
        "look_through",
        "exit_camera_view",
        "point",
        "bench_observation",
    ]
    .into_iter()
    .filter(|key| present(key))
    .chain(explicit.first().copied())
    .collect();
    let relative: Vec<&str> = RELATIVE_KEYS
        .into_iter()
        .filter(|key| present(key))
        .collect();
    if let (Some(relative), Some(absolute)) = (relative.first(), forms.first()) {
        return Err(args.error(format!(
            "was given {relative} and {absolute} at once — the relative forms (move, turn, \
             orbit) start from the view as it stands, so they combine only with one another, \
             fov_short_axis_deg and animate. Send {absolute} in a call of its own first, then \
             {relative}."
        )));
    }
    if forms.len() > 1 {
        return Err(args.error(format!(
            "was given {} at once — fit, look_through, exit_camera_view, point, \
             bench_observation and the explicit camera are exclusive, one per call.",
            forms.join(" and ")
        )));
    }

    let fov = args.optional_f64("fov_short_axis_deg")?;
    // Only the explicit camera and the relative forms carry a field of view.
    // The other forms set the field of view themselves or keep it, so a width
    // sent beside one of them would be silently dropped.
    if let (Some(_), Some(form)) = (fov, forms.first().filter(|_| explicit.is_empty())) {
        return Err(args.error(format!(
            "was given fov_short_axis_deg beside {form}, which sets the field of view itself \
             or keeps it — fov_short_axis_deg combines only with the explicit camera and the \
             relative forms (move, turn, orbit). Send it in a call of its own after {form}."
        )));
    }

    if present("fit") {
        return Ok(ViewCommand::Fit {
            reconstruction_label: args.optional_string("fit")?,
        });
    }
    if let Some(look_through) = args.map.get("look_through") {
        let map = look_through.as_object().ok_or_else(|| {
            args.error("wants look_through to be an object naming a camera image.")
        })?;
        let inner = Args {
            tool: "set_view.look_through",
            map,
        };
        inner.reject_unknown_nested()?;
        return Ok(ViewCommand::LookThrough {
            reconstruction_label: inner.optional_string("reconstruction_label")?,
            camera_image: inner.camera_image("camera_image")?,
        });
    }
    if present("point") || present("bench_observation") {
        if present("point") {
            return Ok(ViewCommand::Point(args.point("point")?));
        }
        let map = args.map["bench_observation"].as_object().ok_or_else(|| {
            args.error("wants bench_observation to be an object naming an observation.")
        })?;
        let inner = Args {
            tool: "set_view.bench_observation",
            map,
        };
        inner.reject_unknown_nested()?;
        return Ok(ViewCommand::BenchObservation {
            reconstruction_label: inner.optional_string("reconstruction_label")?,
            track: inner.optional_string("track")?,
            observation: inner.required_usize("observation")?,
        });
    }
    if present("exit_camera_view") {
        if args.optional_bool("exit_camera_view")? != Some(true) {
            return Err(args.error(
                "reads exit_camera_view: false as no request at all — omit it, or pass true.",
            ));
        }
        return Ok(ViewCommand::ExitCameraView);
    }
    if !explicit.is_empty() {
        return Ok(ViewCommand::Place(parse_placement(args, fov)?));
    }
    if !relative.is_empty() {
        return Ok(ViewCommand::Relative(RelativeView {
            movement: parse_movement(args)?,
            turn: parse_angles(args, "turn")?,
            orbit: parse_angles(args, "orbit")?,
            fov_short_axis_deg: fov,
        }));
    }
    match fov {
        Some(fov_short_axis_deg) => Ok(ViewCommand::Fov { fov_short_axis_deg }),
        None => Err(args.error(
            "was given nothing to do — pass fit, look_through, exit_camera_view, point, \
             bench_observation, a piece of the explicit camera (position, target, forward, \
             target_distance or quaternion_wxyz), a relative move, turn or orbit, or \
             fov_short_axis_deg alone.",
        )),
    }
}

/// The arguments that put a `set_view` call in the relative family, in the
/// order they are applied.
const RELATIVE_KEYS: [&str; 3] = ["move", "turn", "orbit"];

/// `set_view`'s `move`, if the call carried one.
///
/// A unit is checked against the format's list here; whether it can be
/// converted to the view's unit depends on the scene, and is settled when the
/// call is applied.
fn parse_movement(args: &Args) -> Result<Option<Movement>, ToolError> {
    let Some(value) = args.map.get("move") else {
        return Ok(None);
    };
    let map = value
        .as_object()
        .ok_or_else(|| args.error("wants move to be an object of distances."))?;
    let inner = Args {
        tool: "set_view.move",
        map,
    };
    inner.reject_unknown_nested()?;
    let distance = |key: &str| inner.optional_f64(key);
    let (forward, right, up) = (distance("forward")?, distance("right")?, distance("up")?);
    if forward.is_none() && right.is_none() && up.is_none() {
        return Err(inner.error("was given no distance — pass forward, right or up."));
    }
    let unit = match inner.optional_string("unit")? {
        None => None,
        Some(unit) => Some(
            sfmtool_core::WORLD_SPACE_UNITS
                .iter()
                .map(|&(name, _)| name)
                .find(|name| *name == unit)
                .ok_or_else(|| {
                    inner.error(format!(
                        "wants unit to be one of {} — got {unit:?}. Omit it to move in the \
                         view's own unit.",
                        world_space_unit_names()
                    ))
                })?,
        ),
    };
    Ok(Some(Movement {
        forward: forward.unwrap_or(0.0),
        right: right.unwrap_or(0.0),
        up: up.unwrap_or(0.0),
        unit,
    }))
}

/// `set_view`'s `turn` or `orbit`, if the call carried it.
fn parse_angles(args: &Args, key: &'static str) -> Result<Option<Angles>, ToolError> {
    let Some(value) = args.map.get(key) else {
        return Ok(None);
    };
    let map = value
        .as_object()
        .ok_or_else(|| args.error(format!("wants {key} to be an object of angles.")))?;
    let tool = match key {
        "turn" => "set_view.turn",
        _ => "set_view.orbit",
    };
    let inner = Args { tool, map };
    inner.reject_unknown_nested()?;
    let (yaw_deg, pitch_deg) = (
        inner.optional_f64("yaw_deg")?,
        inner.optional_f64("pitch_deg")?,
    );
    if yaw_deg.is_none() && pitch_deg.is_none() {
        return Err(inner.error("was given no angle — pass yaw_deg or pitch_deg."));
    }
    Ok(Some(Angles {
        yaw_deg: yaw_deg.unwrap_or(0.0),
        pitch_deg: pitch_deg.unwrap_or(0.0),
    }))
}

/// The world-space unit names, as a refusal lists them: `mm, cm, m, in, ft`.
pub(super) fn world_space_unit_names() -> String {
    sfmtool_core::WORLD_SPACE_UNITS
        .iter()
        .map(|&(name, _)| name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Every argument that puts a `set_view` call in the explicit camera form.
///
/// `up` and `world_up` are in the list even though neither determines a
/// camera: a call carrying one of them alone has asked for a roll and nothing
/// to roll, and the refusal that says so belongs with the rest of the family
/// rather than in the catch-all at the end of [`parse_set_view`].
const PLACEMENT_KEYS: [&str; 7] = [
    "position",
    "target",
    "forward",
    "quaternion_wxyz",
    "target_distance",
    "up",
    "world_up",
];

/// The pieces of the explicit camera one call carried.
///
/// What a call does not carry is preserved, so this parse is not about which
/// pieces are missing but about which combinations *cannot* be honoured: a
/// piece that would over-determine the camera, and a piece the resolved form
/// would never read. Both are refused. An argument silently ignored leaves the
/// agent believing it asked for something it did not, which is the same reason
/// the schemas are closed.
fn parse_placement(args: &Args, fov: Option<f64>) -> Result<Placement, ToolError> {
    let present = |key: &str| args.map.contains_key(key);
    if present("quaternion_wxyz") {
        // The exact form states the orientation outright, so nothing that
        // would derive one may ride along, and its roll travels in world_up.
        if present("target") {
            return Err(args.error(
                "was given both target and quaternion_wxyz — the look-at form and the exact \
                 form are exclusive.",
            ));
        }
        if present("forward") {
            return Err(args.error(
                "was given both forward and quaternion_wxyz -- the exact form states the \
                 orientation, so there is no direction to derive one from.",
            ));
        }
        if present("up") {
            return Err(args.error(
                "was given up with quaternion_wxyz -- the exact form carries its roll in \
                 world_up.",
            ));
        }
        return Ok(Placement {
            position: Some(args.required_vec3("position")?),
            quaternion_wxyz: Some(args.required_vec4("quaternion_wxyz")?),
            target_distance: Some(args.required_f64("target_distance")?),
            world_up: args.optional_vec3("world_up")?,
            fov_short_axis_deg: fov,
            ..Placement::default()
        });
    }
    let pair = present("position") && present("target");
    if pair && present("target_distance") {
        return Err(args.error(
            "was given position, target and target_distance -- the separation of position and \
             target is the distance.",
        ));
    }
    if pair && present("forward") {
        return Err(args.error(
            "was given position, target and forward -- the pair already fixes the view \
             direction.",
        ));
    }
    if present("world_up") {
        return Err(args.error(
            "was given world_up outside the exact form -- pass up to roll a view whose \
             direction is being derived.",
        ));
    }
    if present("up") && !pair && !present("forward") {
        return Err(args.error(
            "was given up with nothing to roll -- up steers the roll only where the orientation \
             is being derived, from forward or from position with target.",
        ));
    }
    Ok(Placement {
        position: args.optional_vec3("position")?,
        target: args.optional_vec3("target")?,
        forward: args.optional_vec3("forward")?,
        target_distance: args.optional_f64("target_distance")?,
        up: args.optional_vec3("up")?,
        fov_short_axis_deg: fov,
        ..Placement::default()
    })
}

/// One tool call's argument object, with the accessors that turn a JSON value
/// into a typed argument or into a message saying what was wrong with it.
pub(super) struct Args<'a> {
    tool: &'a str,
    map: &'a Map<String, Value>,
}

impl<'a> Args<'a> {
    /// The accessors over a nested object, named for the path that reaches it
    /// — `set_image_detail_display.intrinsics` — so a refusal from inside one
    /// says which sub-object it is about.
    pub(super) fn new(tool: &'a str, map: &'a Map<String, Value>) -> Self {
        Self { tool, map }
    }

    /// The raw value under `key`, for the doubly-optional arguments where an
    /// explicit `null` means something other than "absent".
    pub(super) fn get(&self, key: &str) -> Option<&Value> {
        self.map.get(key)
    }
}

impl Args<'_> {
    /// `"<tool> <complaint>"`, so every message from this module reads as a
    /// sentence about the tool that was called.
    pub(super) fn error(&self, complaint: impl std::fmt::Display) -> ToolError {
        ToolError::new(format!("{} {complaint}", self.tool))
    }

    pub(super) fn wrong_type(&self, key: &str, expected: &str, got: &Value) -> ToolError {
        self.error(format!(
            "wants {key} to be {expected} — got {}.",
            describe(got)
        ))
    }

    /// Refuse an argument the tool does not have.
    ///
    /// The schemas say `additionalProperties: false`, but a schema is only
    /// enforced by clients that enforce it. An ignored typo would leave the
    /// agent believing it asked for something it did not, and the whole reason
    /// this surface returns its resulting state is so that never happens.
    fn reject_unknown(&self, allowed: &[&str]) -> Result<(), ToolError> {
        let unknown: Vec<String> = self
            .map
            .keys()
            .filter(|key| !allowed.contains(&key.as_str()))
            .map(|key| format!("{key:?}"))
            .collect();
        if unknown.is_empty() {
            return Ok(());
        }
        let known = if allowed.is_empty() {
            "it takes none".to_string()
        } else {
            format!("it takes {}", allowed.join(", "))
        };
        Err(self.error(format!("has no argument {} — {known}.", unknown.join(", "))))
    }

    /// Use the advertised closed object for a nested argument. Optional fields
    /// precede the schema's required order, preserving the existing error text.
    ///
    /// `self.tool` is the path `<tool>.<field>`. Where the field is an array,
    /// as `bundle_adjust.cameras` is, the closed object is its `items`, and
    /// these accessors are over one element of it.
    pub(super) fn reject_unknown_nested(&self) -> Result<(), ToolError> {
        let (tool, field) = self
            .tool
            .split_once('.')
            .expect("nested argument has a tool and field path");
        let spec = catalog()
            .iter()
            .find(|spec| spec.name == tool)
            .expect("nested argument belongs to an advertised tool");
        let mut schema = &spec.schema["properties"][field];
        if schema.get("items").is_some() {
            schema = &schema["items"];
        }
        let properties = schema["properties"]
            .as_object()
            .expect("nested argument schema has object properties");
        let required = schema
            .get("required")
            .map(|required| required.as_array().expect("required is an array"))
            .map_or(&[][..], Vec::as_slice);
        let mut allowed = properties
            .keys()
            .filter(|name| {
                !required
                    .iter()
                    .any(|key| key.as_str() == Some(name.as_str()))
            })
            .map(String::as_str)
            .collect::<Vec<_>>();
        allowed.extend(required.iter().map(|key| {
            let name = key.as_str().expect("required property is a string");
            assert!(
                properties.contains_key(name),
                "required property is advertised"
            );
            name
        }));
        self.reject_unknown(&allowed)
    }

    pub(super) fn optional_string(&self, key: &str) -> Result<Option<String>, ToolError> {
        match self.map.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(other) => Err(self.wrong_type(key, "a string", other)),
        }
    }

    /// The label a create tool is asked to put its item on the bench under,
    /// or `None` when the call names none. A label core's `check_label`
    /// refuses, one of nothing but whitespace or one holding a control
    /// character, is refused here, as `rename_bench_item` refuses one, so the
    /// call is turned away before it starts any work.
    fn new_item_label(&self, key: &str) -> Result<Option<String>, ToolError> {
        let label = self.optional_string(key)?;
        match label.as_deref().map(check_label) {
            Some(Err(BenchError::EmptyLabel)) => Err(self.error(format!(
                "wants {key} to be something other than whitespace."
            ))),
            Some(Err(BenchError::ControlCharacter(c))) => Err(self.error(format!(
                "wants {key} without a control character — got one holding {c:?}."
            ))),
            Some(Err(other)) => Err(self.error(format!("cannot take that {key}: {other}."))),
            Some(Ok(())) | None => Ok(label),
        }
    }

    fn required_string(&self, key: &str) -> Result<String, ToolError> {
        self.optional_string(key)?
            .ok_or_else(|| self.error(format!("needs {key}.")))
    }

    /// A stated distance as the text the panel's field reads: a string as it
    /// is, or a JSON number written out, which reads as a bare number.
    fn distance_text(&self, key: &str) -> Result<String, ToolError> {
        match self.map.get(key) {
            None | Some(Value::Null) => Err(self.error(format!("needs {key}."))),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(Value::Number(n)) => Ok(n.to_string()),
            Some(other) => Err(self.wrong_type(key, "a string or a number", other)),
        }
    }

    /// The endpoint `name` spells on the wire, `a` or `b`.
    fn endpoint_side(&self, name: &str) -> Result<crate::measurements::EndpointSide, ToolError> {
        crate::measurements::EndpointSide::from_wire_name(name).ok_or_else(|| {
            self.error(format!(
                "does not know the endpoint {name:?} — expected a or b."
            ))
        })
    }

    /// The physical length unit a call names as `unit`, or `None` where it
    /// names none.
    fn length_unit(&self) -> Result<Option<sfmtool_core::LengthUnit>, ToolError> {
        match self.optional_string("unit")? {
            None => Ok(None),
            Some(name) => sfmtool_core::LengthUnit::from_name(&name)
                .map(Some)
                .ok_or_else(|| {
                    self.error(format!(
                        "does not know the unit {name:?} — expected mm, cm, m, in or ft."
                    ))
                }),
        }
    }

    /// The `measurement_kind` a measurement tool names, `distance` when it
    /// names none.
    fn measurement_kind(&self) -> Result<crate::measurements::MeasurementKind, ToolError> {
        match self.optional_string("measurement_kind")? {
            None => Ok(crate::measurements::MeasurementKind::Distance),
            Some(name) => crate::measurements::MeasurementKind::from_name(&name).ok_or_else(|| {
                self.error(format!(
                    "does not know the measurement_kind {name:?} — expected distance."
                ))
            }),
        }
    }

    /// The `annotation_kind` an annotation tool names, `edge` when it names
    /// none.
    fn annotation_kind(&self) -> Result<crate::annotations::AnnotationKind, ToolError> {
        match self.optional_string("annotation_kind")? {
            None => Ok(crate::annotations::AnnotationKind::Edge),
            Some(name) => crate::annotations::AnnotationKind::from_name(&name).ok_or_else(|| {
                self.error(format!(
                    "does not know the annotation_kind {name:?} — expected edge."
                ))
            }),
        }
    }

    pub(super) fn optional_bool(&self, key: &str) -> Result<Option<bool>, ToolError> {
        match self.map.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(other) => Err(self.wrong_type(key, "true or false", other)),
        }
    }

    fn required_bool(&self, key: &str) -> Result<bool, ToolError> {
        self.optional_bool(key)?
            .ok_or_else(|| self.error(format!("needs {key}.")))
    }

    pub(super) fn optional_usize(&self, key: &str) -> Result<Option<usize>, ToolError> {
        match self.map.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .map(|n| Some(n as usize))
                .ok_or_else(|| self.wrong_type(key, "a whole number, zero or more", value)),
        }
    }

    /// An optional whole number that the schema gives a `"minimum"`, refused
    /// below it, so the parser accepts what the schema advertises and no less.
    fn optional_usize_at_least(&self, key: &str, min: usize) -> Result<Option<usize>, ToolError> {
        match self.optional_usize(key)? {
            Some(n) if n < min => {
                Err(self.error(format!("wants {key} to be {min} or more — got {n}.")))
            }
            other => Ok(other),
        }
    }

    pub(super) fn required_usize(&self, key: &str) -> Result<usize, ToolError> {
        self.optional_usize(key)?
            .ok_or_else(|| self.error(format!("needs {key}.")))
    }

    fn optional_u64(&self, key: &str) -> Result<Option<u64>, ToolError> {
        match self.map.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .map(Some)
                .ok_or_else(|| self.wrong_type(key, "a whole number, zero or more", value)),
        }
    }

    /// The background tasks a call named, or `None` where it named none.
    ///
    /// An empty array is refused for the reason [`Self::actors`] refuses one:
    /// a call that names no task has not asked for anything to stop.
    fn operation_ids(&self, key: &str) -> Result<Option<Vec<u64>>, ToolError> {
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(None),
            Some(value) => value,
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, "an array of operation ids", value))?;
        if array.is_empty() {
            return Err(self.error(format!(
                "was given an empty {key}, which names nothing to cancel — omit it to cancel \
                 every running task."
            )));
        }
        array
            .iter()
            .map(|id| {
                id.as_u64()
                    .ok_or_else(|| self.wrong_type(key, "an array of operation ids", value))
            })
            .collect::<Result<Vec<u64>, ToolError>>()
            .map(Some)
    }

    /// The actors a call named, or every actor where it named none.
    ///
    /// An empty array is refused rather than read as "everything": a call that
    /// can return nothing by construction has not asked a question, and reading
    /// it as its opposite would be the surface guessing.
    fn actors(&self, key: &str) -> Result<Vec<Actor>, ToolError> {
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(Actor::ALL.to_vec()),
            Some(value) => value,
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, "an array of actor names", value))?;
        if array.is_empty() {
            return Err(self.error(format!(
                "was given an empty {key}, which can return nothing — omit it for every actor, or \
                 name some of {}.",
                Actor::all_wire_names()
            )));
        }
        let mut actors = Vec::with_capacity(array.len());
        for element in array {
            let name = element
                .as_str()
                .ok_or_else(|| self.wrong_type(key, "an array of actor names", value))?;
            let actor = Actor::from_wire_name(name).ok_or_else(|| {
                self.error(format!(
                    "does not know the actor {name:?} — the actors are {}.",
                    Actor::all_wire_names()
                ))
            })?;
            if !actors.contains(&actor) {
                actors.push(actor);
            }
        }
        Ok(actors)
    }

    pub(super) fn optional_f64(&self, key: &str) -> Result<Option<f64>, ToolError> {
        match self.map.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_f64()
                .map(Some)
                .ok_or_else(|| self.wrong_type(key, "a number", value)),
        }
    }

    pub(super) fn required_f64(&self, key: &str) -> Result<f64, ToolError> {
        self.optional_f64(key)?
            .ok_or_else(|| self.error(format!("needs {key}.")))
    }

    fn optional_vec3(&self, key: &str) -> Result<Option<[f64; 3]>, ToolError> {
        self.optional_numbers::<3>(key)
    }

    fn required_vec3(&self, key: &str) -> Result<[f64; 3], ToolError> {
        self.optional_vec3(key)?
            .ok_or_else(|| self.error(format!("needs {key}.")))
    }

    fn required_vec4(&self, key: &str) -> Result<[f64; 4], ToolError> {
        self.optional_numbers::<4>(key)?
            .ok_or_else(|| self.error(format!("needs {key}.")))
    }

    pub(super) fn optional_numbers<const N: usize>(
        &self,
        key: &str,
    ) -> Result<Option<[f64; N]>, ToolError> {
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(None),
            Some(value) => value,
        };
        let expected = format!("an array of {N} numbers");
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, &expected, value))?;
        if array.len() != N {
            return Err(self.error(format!(
                "wants {key} to be {expected} — got {}.",
                array.len()
            )));
        }
        let mut out = [0.0; N];
        for (slot, element) in out.iter_mut().zip(array) {
            *slot = element
                .as_f64()
                .filter(|n| n.is_finite())
                .ok_or_else(|| self.wrong_type(key, &expected, value))?;
        }
        Ok(Some(out))
    }

    /// A pixel in a camera image, as the edits that take one want it.
    ///
    /// `f32` because that is what a `.sfmr` keypoint is and what every edit
    /// below this takes; the wire's number is `f64` and narrows here rather
    /// than in each tool body.
    pub(super) fn pixel(&self, key: &str) -> Result<[f32; 2], ToolError> {
        let [x, y] = self
            .optional_numbers::<2>(key)?
            .ok_or_else(|| self.error(format!("needs {key}: a pixel [x, y].")))?;
        Ok([x as f32, y as f32])
    }

    /// A pixel in a camera image, in the wire's own `f64`.
    ///
    /// Distinct from [`Self::pixel`], which narrows to the `f32` a `.sfmr`
    /// keypoint is: the patch tools read their pixel against a lens and a plane
    /// in `f64`, and narrowing on the way in would put a rounding of the
    /// caller's number between the ray and the answer.
    pub(super) fn required_pixel_f64(&self, key: &str) -> Result<[f64; 2], ToolError> {
        self.optional_numbers::<2>(key)?
            .ok_or_else(|| self.error(format!("needs {key}: a pixel [x, y].")))
    }

    /// A direction in a camera image's pixel axes, `[dx, dy]`. Whether it
    /// names a direction (finite and not zero) is the step's to say.
    fn required_direction(&self, key: &str) -> Result<[f64; 2], ToolError> {
        self.optional_numbers::<2>(key)?
            .ok_or_else(|| self.error(format!("needs {key}: a direction [dx, dy].")))
    }

    /// The two side flags of an edge vertex where the call gives them, or
    /// `None` where it gives neither. One flag alone is refused: the other
    /// has no default, since a vertex states both together.
    fn optional_edge_sides(&self) -> Result<Option<sfmtool_core::bench::EdgeSides>, ToolError> {
        match (
            self.optional_bool("surface_left")?,
            self.optional_bool("surface_right")?,
        ) {
            (Some(left), Some(right)) => Ok(Some(sfmtool_core::bench::EdgeSides { left, right })),
            (None, None) => Ok(None),
            (Some(_), None) | (None, Some(_)) => Err(self.error(
                "needs surface_left and surface_right together, or neither, which gives the \
                 vertex the flags of the vertex before it.",
            )),
        }
    }

    /// Which edge of a patch's square, by its name on the wire.
    fn edge(&self, key: &str) -> Result<sfmtool_core::bench::Edge, ToolError> {
        let word = self.required_string(key)?;
        word.parse().map_err(|why: String| self.error(why))
    }

    /// [`Self::edge`] for the resize that may name none, where no edge means
    /// both of them about a held centre.
    fn optional_edge(&self, key: &str) -> Result<Option<sfmtool_core::bench::Edge>, ToolError> {
        match self.optional_string(key)? {
            None => Ok(None),
            Some(word) => word
                .parse()
                .map(Some)
                .map_err(|why: String| self.error(why)),
        }
    }

    /// A patch radius in pixels: positive, or absent for the viewer's own
    /// default.
    ///
    /// Zero and negative are refused rather than passed on, because a patch
    /// with no extent is not a smaller patch: it is a request the edit has no
    /// answer for, and the prompt the human uses cannot express it either.
    fn radius(&self, key: &str) -> Result<Option<f32>, ToolError> {
        match self.optional_f64(key)? {
            None => Ok(None),
            Some(radius) if radius.is_finite() && radius > 0.0 => Ok(Some(radius as f32)),
            Some(_) => Err(self.error(format!(
                "wants {key} to be a radius greater than zero, or absent for the median radius \
                 the image's own patches project to."
            ))),
        }
    }

    /// A noise level in pixels for the bench's point-or-bearing test: positive
    /// and finite, or absent for the reconstruction's measured one.
    ///
    /// Checked here rather than left to the fit, which would refuse it only
    /// after the worker had decoded the photographs; a fit refuses what it can
    /// before reading one.
    fn sigma_px(&self, key: &str) -> Result<Option<f64>, ToolError> {
        match self.optional_f64(key)? {
            None => Ok(None),
            Some(sigma) if sigma.is_finite() && sigma > 0.0 => Ok(Some(sigma)),
            Some(_) => Err(self.error(format!(
                "wants {key} to be a noise level in pixels greater than zero, or absent for \
                 the reconstruction's measured reprojection noise."
            ))),
        }
    }

    /// A `.sift` feature index, which is a `u32` because that is what a
    /// feature index is everywhere below this.
    fn optional_u32(&self, key: &str) -> Result<Option<u32>, ToolError> {
        match self.optional_u64(key)? {
            None => Ok(None),
            Some(index) => u32::try_from(index)
                .map(Some)
                .map_err(|_| self.wrong_type(key, "a feature index", &json!(index))),
        }
    }

    /// A 2x2 affine shape, row by row.
    fn optional_affine(&self, key: &str) -> Result<Option<[[f64; 2]; 2]>, ToolError> {
        let expected = "a 2x2 array of numbers";
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(None),
            Some(value) => value,
        };
        let rows = value
            .as_array()
            .filter(|rows| rows.len() == 2)
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        let mut shape = [[0.0; 2]; 2];
        for (out, row) in shape.iter_mut().zip(rows) {
            let row = row
                .as_array()
                .filter(|row| row.len() == 2)
                .ok_or_else(|| self.wrong_type(key, expected, value))?;
            for (slot, element) in out.iter_mut().zip(row) {
                *slot = element
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| self.wrong_type(key, expected, value))?;
            }
        }
        Ok(Some(shape))
    }

    /// `bundle_adjust`'s prior on the per-image releases: the core function's
    /// default when absent or `null`.
    ///
    /// A closed object of `loose`, `floor` and `fixed`, each optional; each of
    /// those a closed object of `focal`, `principal_point`, `radial_bspline`
    /// and `rolling_shutter`, each a positive number, a left-out one at its
    /// default, and `fixed` also `null`, which derives the widths.
    fn image_prior(
        &self,
        key: &str,
    ) -> Result<sfmtool_core::geometry::ImagePriorOptions, ToolError> {
        let mut options = sfmtool_core::geometry::ImagePriorOptions::default();
        let expected = "an object of loose, floor and fixed";
        let map = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(options),
            Some(value) => value
                .as_object()
                .ok_or_else(|| self.wrong_type(key, expected, value))?,
        };
        let inner = Args {
            tool: "bundle_adjust.image_prior",
            map,
        };
        inner.reject_unknown(&["loose", "floor", "fixed"])?;
        let widths =
            |field: &str,
             default: sfmtool_core::geometry::ImagePriorWidths|
             -> Result<Option<sfmtool_core::geometry::ImagePriorWidths>, ToolError> {
                let expected =
                    "an object of focal, principal_point, radial_bspline and rolling_shutter";
                let map = match inner.map.get(field) {
                    None | Some(Value::Null) => return Ok(None),
                    Some(value) => value
                        .as_object()
                        .ok_or_else(|| inner.wrong_type(field, expected, value))?,
                };
                let tool = format!("bundle_adjust.image_prior.{field}");
                let widths = Args { tool: &tool, map };
                widths.reject_unknown(&[
                    "focal",
                    "principal_point",
                    "radial_bspline",
                    "rolling_shutter",
                ])?;
                let mut out = default;
                for (name, slot) in [
                    ("focal", &mut out.focal),
                    ("principal_point", &mut out.principal_point),
                    ("radial_bspline", &mut out.radial_bspline),
                    ("rolling_shutter", &mut out.rolling_shutter),
                ] {
                    if let Some(width) = widths.optional_f64(name)? {
                        if !(width.is_finite() && width > 0.0) {
                            return Err(widths.error(format!(
                                "wants {name} to be a positive number — got {width}."
                            )));
                        }
                        *slot = width;
                    }
                }
                Ok(Some(out))
            };
        if let Some(loose) = widths("loose", options.loose)? {
            options.loose = loose;
        }
        if let Some(floor) = widths("floor", options.floor)? {
            options.floor = floor;
        }
        options.fixed = widths("fixed", options.loose)?;
        Ok(options)
    }

    /// `bundle_adjust`'s scanlines choice: `"ROWS"`, `"COLUMNS"` or
    /// `"UNKNOWN"`, or `None` when absent or `null`, for each camera's stored
    /// setting.
    fn scanlines_choice(
        &self,
        key: &str,
    ) -> Result<
        Option<sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice>,
        ToolError,
    > {
        self.optional_string(key)?
            .map(|name| {
                sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice::parse(
                    &name,
                )
                .map_err(|_| {
                    self.error(format!(
                        "wants {key} to be \"ROWS\", \"COLUMNS\" or \"UNKNOWN\" — got {name:?}."
                    ))
                })
            })
            .transpose()
    }

    /// The per-image parameters a camera model switch drops, by the names a
    /// camera's `per_image_adjustments` lists; empty when absent or `null`.
    /// An unknown name or one named twice is refused.
    fn per_image_drops(
        &self,
        key: &str,
    ) -> Result<Vec<sfmtool_core::reconstruction::bundle_adjust::ImageAdjustmentParameter>, ToolError>
    {
        use sfmtool_core::reconstruction::bundle_adjust::ImageAdjustmentParameter;
        let expected = "an array of \"focal\", \"principal_point\", \"radial_bspline\" and \
                        \"rolling_shutter\"";
        let Some(value) = self.map.get(key).filter(|v| !v.is_null()) else {
            return Ok(Vec::new());
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        let mut drops = Vec::with_capacity(array.len());
        for element in array {
            let name = element
                .as_str()
                .ok_or_else(|| self.wrong_type(key, expected, value))?;
            let parameter = ImageAdjustmentParameter::from_name(name).ok_or_else(|| {
                self.error(format!("wants {key} to be {expected} — got {name:?}."))
            })?;
            if drops.contains(&parameter) {
                return Err(self.error(format!("names {name:?} twice in {key}.")));
            }
            drops.push(parameter);
        }
        Ok(drops)
    }

    /// `bundle_adjust`'s per-camera release overrides; empty when absent.
    ///
    /// Each element is a closed object: `camera_intrinsics_index`, required,
    /// and `release_focal`, `release_distortion`, `release_principal_point`,
    /// `release_image_focal`, `release_image_principal_point`,
    /// `release_image_radial_bspline`, `release_image_rolling_shutter` and
    /// `rolling_shutter_scanlines`, each optional. A field left out stays
    /// `None`, for the call's default to fill.
    fn camera_releases(&self, key: &str) -> Result<Vec<super::CameraReleaseOverride>, ToolError> {
        let expected = "an array of objects, each with camera_intrinsics_index and optionally \
                        release_focal, release_distortion, release_principal_point, \
                        release_image_focal, release_image_principal_point, \
                        release_image_radial_bspline, release_image_rolling_shutter and \
                        rolling_shutter_scanlines";
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(Vec::new()),
            Some(value) => value,
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        array
            .iter()
            .map(|element| {
                let map = element
                    .as_object()
                    .ok_or_else(|| self.wrong_type(key, expected, value))?;
                let inner = Args {
                    tool: "bundle_adjust.cameras",
                    map,
                };
                inner.reject_unknown_nested()?;
                Ok(super::CameraReleaseOverride {
                    camera_intrinsics_index: inner.required_usize("camera_intrinsics_index")?,
                    release_focal: inner.optional_bool("release_focal")?,
                    release_distortion: inner.optional_bool("release_distortion")?,
                    release_principal_point: inner.optional_bool("release_principal_point")?,
                    release_image_focal: inner.optional_bool("release_image_focal")?,
                    release_image_principal_point: inner
                        .optional_bool("release_image_principal_point")?,
                    release_image_radial_bspline: inner
                        .optional_bool("release_image_radial_bspline")?,
                    release_image_rolling_shutter: inner
                        .optional_bool("release_image_rolling_shutter")?,
                    rolling_shutter_scanlines: inner
                        .scanlines_choice("rolling_shutter_scanlines")?,
                })
            })
            .collect()
    }

    /// `add_camera_images`' images: a list of `{image_name,
    /// camera_intrinsics_index?}`, in the order they are to be appended.
    fn images_to_add(
        &self,
        key: &str,
    ) -> Result<Vec<sfmtool_core::reconstruction::add_images::ImageToAdd>, ToolError> {
        let expected =
            "an array of objects, each with image_name and optionally camera_intrinsics_index";
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Err(self.error(format!("needs {key}."))),
            Some(value) => value,
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        array
            .iter()
            .map(|element| {
                let map = element
                    .as_object()
                    .ok_or_else(|| self.wrong_type(key, expected, value))?;
                let inner = Args {
                    tool: "add_camera_images.images",
                    map,
                };
                inner.reject_unknown_nested()?;
                Ok(sfmtool_core::reconstruction::add_images::ImageToAdd {
                    name: inner.required_string("image_name")?,
                    camera: match inner.optional_usize("camera_intrinsics_index")? {
                        None => None,
                        Some(index) => Some(u32::try_from(index).map_err(|_| {
                            inner.wrong_type(
                                "camera_intrinsics_index",
                                "a camera intrinsics index",
                                &json!(index),
                            )
                        })?),
                    },
                })
            })
            .collect()
    }

    /// `find_points`' bounds: a list of `{column, min?, max?}`, each column a
    /// track table column's wire name, and a `min` above its `max` refused.
    pub(super) fn column_bounds(
        &self,
        key: &str,
    ) -> Result<Vec<sfmtool_core::analysis::track_table::ColumnBounds>, ToolError> {
        let expected = "an array of objects, each with a column and optionally min and max";
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(Vec::new()),
            Some(value) => value,
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        let path = format!("{}.{key}", self.tool);
        array
            .iter()
            .map(|element| {
                let map = element
                    .as_object()
                    .ok_or_else(|| self.wrong_type(key, expected, value))?;
                let inner = Args { tool: &path, map };
                inner.reject_unknown_nested()?;
                let column = inner
                    .optional_string("column")?
                    .ok_or_else(|| inner.error("needs column — a track table column's name."))?;
                let column = super::find_points::parse_column(self.tool, &column)?;
                let (min, max) = (inner.bound_end("min")?, inner.bound_end("max")?);
                if let (Some(lo), Some(hi)) = (min, max) {
                    if lo > hi {
                        return Err(self.error(format!(
                            "wants each bound's min to be at most its max — got min {lo} and \
                             max {hi} for {}.",
                            column.wire_name()
                        )));
                    }
                }
                Ok(sfmtool_core::analysis::track_table::ColumnBounds { column, min, max })
            })
            .collect()
    }

    /// One end of a `find_points` bound: a number, or the string `"inf"` for
    /// `+∞`, which JSON cannot write as a number. `{"min": "inf"}` keeps
    /// exactly the values that are `+∞`, the `centroid_distance` of a point
    /// at infinity. Any other string is refused rather than read as no bound.
    fn bound_end(&self, key: &str) -> Result<Option<f64>, ToolError> {
        match self.map.get(key) {
            Some(Value::String(text)) if text == "inf" => Ok(Some(f64::INFINITY)),
            Some(Value::String(text)) => Err(self.error(format!(
                "wants {key} to be a number or the string \"inf\" — got the string {text:?}."
            ))),
            _ => self.optional_f64(key),
        }
    }

    /// `find_points`' sort: `{column, descending?}`, ascending by default.
    pub(super) fn order_by(
        &self,
        key: &str,
    ) -> Result<
        Option<(
            sfmtool_core::analysis::track_table::TrackTableColumn,
            sfmtool_core::analysis::track_table::SortOrder,
        )>,
        ToolError,
    > {
        use sfmtool_core::analysis::track_table::SortOrder;
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(None),
            Some(value) => value,
        };
        let map = value.as_object().ok_or_else(|| {
            self.wrong_type(
                key,
                "an object with a column and optionally descending",
                value,
            )
        })?;
        let path = format!("{}.{key}", self.tool);
        let inner = Args { tool: &path, map };
        inner.reject_unknown_nested()?;
        let column = inner
            .optional_string("column")?
            .ok_or_else(|| inner.error("needs column — a track table column's name."))?;
        let column = super::find_points::parse_column(self.tool, &column)?;
        let order = if inner.optional_bool("descending")?.unwrap_or(false) {
            SortOrder::Descending
        } else {
            SortOrder::Ascending
        };
        Ok(Some((column, order)))
    }

    /// A list of track table columns by wire name, or `None` when absent.
    fn track_table_columns(
        &self,
        key: &str,
    ) -> Result<Option<Vec<sfmtool_core::analysis::track_table::TrackTableColumn>>, ToolError> {
        let expected = "an array of track table column names";
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(None),
            Some(value) => value,
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        array
            .iter()
            .map(|element| {
                let name = element
                    .as_str()
                    .ok_or_else(|| self.wrong_type(key, expected, value))?;
                super::find_points::parse_column(self.tool, name)
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    /// Point indexes into the named reconstruction, as a list of whole
    /// numbers. A point index is a `u32` everywhere below this.
    fn point_indexes(&self, key: &str) -> Result<Vec<u32>, ToolError> {
        let expected = "an array of point indexes";
        let value = self
            .map
            .get(key)
            .ok_or_else(|| self.error(format!("needs {key}: {expected}.")))?;
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        array
            .iter()
            .map(|element| {
                element
                    .as_u64()
                    .and_then(|index| u32::try_from(index).ok())
                    .ok_or_else(|| self.wrong_type(key, expected, value))
            })
            .collect()
    }

    /// At most `most` points, each read as [`Self::point`] reads one; none
    /// where the call gives no `key`.
    fn optional_points(&self, key: &str, most: usize) -> Result<Vec<PointQuery>, ToolError> {
        let expected = "an array of point indexes and point ids";
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(Vec::new()),
            Some(value) => value,
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        if array.len() > most {
            return Err(self.error(format!(
                "takes at most {most} {key} in one call, and was given {}.",
                array.len()
            )));
        }
        array
            .iter()
            .map(|element| match element {
                Value::String(text) => parse_point_query(text).map_err(ToolError),
                other => other
                    .as_u64()
                    .map(|index| PointQuery::Index(index as usize))
                    .ok_or_else(|| self.wrong_type(key, expected, value)),
            })
            .collect()
    }

    /// The entries of `create_bench_tracks`: each a point, read as
    /// [`Self::point`] reads one, and the label its item goes on under, read as
    /// [`Self::new_item_label`] reads one.
    fn bench_points(&self, key: &str) -> Result<Vec<(PointQuery, Option<String>)>, ToolError> {
        let expected = "an array of objects, each with point and optionally label";
        let value = self
            .map
            .get(key)
            .ok_or_else(|| self.error(format!("needs {key}: {expected}.")))?;
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        array
            .iter()
            .map(|element| {
                let map = element
                    .as_object()
                    .ok_or_else(|| self.wrong_type(key, expected, value))?;
                let inner = Args {
                    tool: "create_bench_tracks.points",
                    map,
                };
                inner.reject_unknown_nested()?;
                Ok((inner.point("point")?, inner.new_item_label("label")?))
            })
            .collect()
    }

    /// The observations a split names, by their positions in the track's list.
    fn observations(&self, key: &str) -> Result<Vec<usize>, ToolError> {
        let expected = "an array of observation indexes";
        let value = self
            .map
            .get(key)
            .ok_or_else(|| self.error(format!("needs {key}: {expected}.")))?;
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        array
            .iter()
            .map(|element| {
                element
                    .as_u64()
                    .map(|index| index as usize)
                    .ok_or_else(|| self.wrong_type(key, expected, value))
            })
            .collect()
    }

    /// The observations a pin or an unpin names: `observation`, one index, or
    /// `observations` in its place, a list of indexes or `"all"`.
    fn pin_rows(&self) -> Result<super::PinRows, ToolError> {
        use super::PinRows;
        let one = self.optional_usize("observation")?;
        let many = self.map.get("observations").filter(|v| !v.is_null());
        match (one, many) {
            (Some(_), Some(_)) => Err(self.error("takes observation or observations, not both.")),
            (Some(observation), None) => Ok(PinRows::One(observation)),
            (None, Some(Value::String(word))) if word == "all" => Ok(PinRows::All),
            (None, Some(value)) if value.is_array() => {
                Ok(PinRows::Listed(self.observations("observations")?))
            }
            (None, Some(value)) => Err(self.wrong_type(
                "observations",
                "an array of observation indexes, or \"all\"",
                value,
            )),
            (None, None) => Err(self.error("needs observation, or observations to name several.")),
        }
    }

    /// A verdict, in the two words the bench spells them with.
    fn verdict(&self, key: &str) -> Result<sfmtool_core::bench::Verdict, ToolError> {
        use sfmtool_core::bench::Verdict;
        match self.optional_string(key)?.as_deref() {
            Some("in") => Ok(Verdict::In),
            Some("out") => Ok(Verdict::Out),
            Some(other) => Err(self.error(format!(
                "does not know the verdict {other:?} — it is in or out."
            ))),
            None => Err(self.error(format!("needs {key} — in or out."))),
        }
    }

    /// A stage, in the two words the bench spells them with.
    fn stage(&self, key: &str) -> Result<sfmtool_core::bench::StageKind, ToolError> {
        use sfmtool_core::bench::StageKind;
        match self.optional_string(key)?.as_deref() {
            Some("cluster") => Ok(StageKind::Cluster),
            Some("track") => Ok(StageKind::Track),
            Some(other) => Err(self.error(format!(
                "does not know the stage {other:?} — the stages are cluster and track."
            ))),
            None => Err(self.error(format!("needs {key} — cluster or track."))),
        }
    }

    /// `fill_surface_gaps`' arguments: the node, and each setting the call
    /// states. The values are not judged here: the run's own check refuses
    /// one it does not take, in its own sentence, when the call starts it.
    fn fill_surface_gaps_request(
        &self,
    ) -> Result<super::fill_surface_gaps::FillSurfaceGapsRequest, ToolError> {
        let max_fits = match self.optional_usize("max_fits")? {
            None => None,
            Some(value) => Some(u32::try_from(value).map_err(|_| {
                self.error(format!(
                    "wants max_fits to be at most {} — got {value}.",
                    u32::MAX
                ))
            })?),
        };
        Ok(super::fill_surface_gaps::FillSurfaceGapsRequest {
            reconstruction_label: self.required_string("reconstruction_label")?,
            keypoint_sigma_px: self.optional_f64("keypoint_sigma_px")?,
            noise_bar_sigmas: self.optional_f64("noise_bar_sigmas")?,
            max_size_ratio: self.optional_f64("max_size_ratio")?,
            min_separation: self.optional_f64("min_separation")?,
            max_separation: self.optional_f64("max_separation")?,
            min_shared_share: self.optional_f64("min_shared_share")?,
            max_slope_difference: self.optional_f64("max_slope_difference")?,
            min_views: self.optional_usize("min_views")?,
            min_included_share: self.optional_f64("min_included_share")?,
            settled_half_extents: self.optional_f64("settled_half_extents")?,
            max_fits,
        })
    }

    /// The fit `fit` names, with `consensus_px` for the consensus fit: the
    /// fit over every observation where `fit` is absent. A bound is refused
    /// where it is not a finite, positive number of pixels, in the core's own
    /// words, and with the fit over every observation, which reads none.
    fn retriangulate_fit(&self) -> Result<crate::state::edits::RetriangulateFit, ToolError> {
        use crate::state::edits::RetriangulateFit;
        let bound_px = self.optional_f64("consensus_px")?;
        match self.optional_string("fit")?.as_deref() {
            None | Some("all_observations") => match bound_px {
                None => Ok(RetriangulateFit::AllObservations),
                Some(_) => Err(self.error(
                    "reads consensus_px only with fit \"consensus\"; the fit over every \
                     observation has no bound.",
                )),
            },
            Some("consensus") => {
                if let Some(bound_px) = bound_px {
                    sfmtool_core::reconstruction::triangulation::ConsensusOptions::new(bound_px)
                        .map_err(|e| self.error(format!("refuses consensus_px: {e}.")))?;
                }
                Ok(RetriangulateFit::Consensus { bound_px })
            }
            Some(other) => Err(self.error(format!(
                "does not know the fit {other:?} — the fits are all_observations and consensus."
            ))),
        }
    }

    /// `op` at the settings every argument but the node's label gives, read by
    /// the op's schema and checked by the op. A refusal names the setting's
    /// path.
    fn configured_op(&self, op: &'static dyn DynOp) -> Result<ConfiguredOp, ToolError> {
        let mut given = self.map.clone();
        given.remove("reconstruction_label");
        ConfiguredOp::new(op, Value::Object(given)).map_err(|error| {
            self.error(match error.setting() {
                Some((path, why)) => format!("refuses `{path}`: {why}"),
                None => format!("refuses its settings: {error}"),
            })
        })
    }

    /// The normal step `normal` names, `{ "op": <id>, "params": {…} }`, read as
    /// the `track_normal` op choice (`sfmtool_params::OpChoice`), whose refusal
    /// names the setting's path; `omitted` where the call gives no `normal`,
    /// and a refusal listing the ops where there is none. The step's own check
    /// of its settings together is run here too, in the words its toolbar
    /// button's refusal has.
    fn normal_step(
        &self,
        omitted: Option<crate::normal_step::NormalStep>,
    ) -> Result<crate::normal_step::NormalStep, ToolError> {
        use sfmtool_ops::{registry, TrackNormalFamily};
        use sfmtool_params::{OpChoice, ParamField, ParamPath};
        let value = match self.map.get("normal") {
            None | Some(Value::Null) => {
                return omitted.ok_or_else(|| {
                    let ids: Vec<&str> = registry::TRACK_NORMAL.iter().map(|m| m.op.id()).collect();
                    self.error(format!(
                        "needs normal, an object {{\"op\": ..., \"params\": {{...}}}} \
                         whose op is one of {}.",
                        ids.join(", ")
                    ))
                });
            }
            Some(value) => value,
        };
        let refused = |e: &dyn std::fmt::Display| self.error(format!("refuses {e}"));
        let choice: OpChoice<TrackNormalFamily> =
            OpChoice::from_field_value(value, &ParamPath::root().key("normal"))
                .map_err(|e| refused(&e))?;
        let step = crate::normal_step::NormalStep::from_choice(&choice)
            .ok_or_else(|| refused(&"`normal.op`: not a registered op"))?;
        step.configured().map_err(|e| match e {
            sfmtool_ops::OpError::Params(e) => {
                refused(&e.under(&ParamPath::root().key("normal").key("params")))
            }
            e => refused(&format!("`normal`: {e}")),
        })?;
        Ok(step)
    }

    /// A rectangle of a target `[x, y, width, height]`, in whole physical
    /// pixels, with room in it.
    ///
    /// Whether it fits the target is the viewer's question, not the parse's:
    /// only the viewer knows how big the target is.
    fn crop(&self, key: &str) -> Result<Option<[u32; 4]>, ToolError> {
        let Some(numbers) = self.optional_numbers::<4>(key)? else {
            return Ok(None);
        };
        let expected = "[x, y, width, height] in whole pixels, with a width and a height";
        let mut out = [0u32; 4];
        for (slot, number) in out.iter_mut().zip(numbers) {
            if number < 0.0 || number.fract() != 0.0 || number > f64::from(u32::MAX) {
                return Err(self.error(format!("wants {key} to be {expected}.")));
            }
            *slot = number as u32;
        }
        if out[2] == 0 || out[3] == 0 {
            return Err(self.error(format!(
                "wants {key} to be {expected} — a crop with no area has nothing in it."
            )));
        }
        Ok(Some(out))
    }

    /// A panel argument, by the name the layout file spells it with.
    fn panel(&self, key: &str) -> Result<Tab, ToolError> {
        let name = self.optional_string(key)?.ok_or_else(|| {
            self.error(format!("needs {key} — one of {}.", Tab::all_wire_names()))
        })?;
        Tab::from_wire_name(&name).ok_or_else(|| {
            self.error(format!(
                "does not know the panel {name:?} — the panels are {}.",
                Tab::all_wire_names()
            ))
        })
    }

    /// A camera image argument, in either of its two spellings.
    pub(super) fn camera_image(&self, key: &str) -> Result<CameraImageSel, ToolError> {
        match self.map.get(key) {
            Some(Value::String(name)) => Ok(CameraImageSel::Name(name.clone())),
            Some(value) if value.as_u64().is_some() => Ok(CameraImageSel::Index(
                value.as_u64().expect("just checked") as usize,
            )),
            Some(value) => Err(self.wrong_type(key, "an image index or an image name", value)),
            None => Err(self.error(format!(
                "needs {key} — an index, or the image's .sfmr relative path."
            ))),
        }
    }

    /// A point argument, through the same parser the Go to Point dialog uses.
    ///
    /// A bare JSON integer is the index form spelled as a number rather than as
    /// a string, which is what a caller reading an index out of a track will
    /// naturally send; everything else goes to
    /// [`parse_point_query`], whose error messages already show both accepted
    /// shapes.
    pub(super) fn point(&self, key: &str) -> Result<PointQuery, ToolError> {
        match self.map.get(key) {
            Some(value) if value.as_u64().is_some() => Ok(PointQuery::Index(
                value.as_u64().expect("just checked") as usize,
            )),
            Some(Value::String(text)) => parse_point_query(text).map_err(ToolError),
            Some(value) => Err(self.wrong_type(key, "a point index or a point id", value)),
            None => Err(self.error(format!(
                "needs {key} — an index, or a pt3d_<hash>_<index> id."
            ))),
        }
    }
}

/// What a value is, for a message that has to say what arrived instead.
///
/// The kind and not the value: an argument that was wrong is usually long, and
/// a message that quotes the whole of it buries the part that matters.
fn describe(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "true or false",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Where `click` or `hover` aims: `at_px` with an optional `panel_name`, or
/// `widget`, and never both.
fn pointer_target(args: &Args<'_>) -> Result<PointerTarget, ToolError> {
    let widget = args.widget("widget")?;
    let at_px = args.optional_numbers::<2>("at_px")?;
    let panel = match args.map.get("panel_name") {
        None | Some(Value::Null) => None,
        Some(_) => Some(args.panel("panel_name")?),
    };
    match (widget, at_px) {
        (Some(_), Some(_)) => Err(args.error(
            "was given both widget and at_px. A widget is aimed at its centre and a point is \
             aimed at itself, so give one.",
        )),
        (Some(_), None) if panel.is_some() => Err(args.error(
            "takes panel_name only with at_px: a widget id already names its place in the \
             window.",
        )),
        (Some(value), None) => Ok(PointerTarget::Widget(value)),
        (None, Some(at)) => Ok(PointerTarget::At {
            panel,
            at_px: Some(at),
        }),
        (None, None) => Err(args.error(
            "needs either at_px, a point [x, y] in the pixels of the window or of panel_name's \
             body, or widget, an id from get_widgets.",
        )),
    }
}

impl Args<'_> {
    /// A widget id as a listing spells it: 16 lowercase hex digits, as the
    /// value of the egui id it names. Uppercase is refused, as the schema's
    /// pattern refuses it, so the parser and the schema accept the same ids.
    fn widget(&self, key: &str) -> Result<Option<u64>, ToolError> {
        let Some(text) = self.optional_string(key)? else {
            return Ok(None);
        };
        let hex = text.len() == 16
            && text
                .chars()
                .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c));
        hex.then(|| u64::from_str_radix(&text, 16).ok())
            .flatten()
            .map(Some)
            .ok_or_else(|| {
                self.error(format!(
                    "wants {key} to be a widget id as get_widgets reports one: 16 lowercase \
                     hex digits, like \"003233f928812d8a\"."
                ))
            })
    }

    /// A mouse button by its wire name, left when the call names none.
    fn mouse_button(&self, key: &str) -> Result<egui::PointerButton, ToolError> {
        match self.optional_string(key)?.as_deref() {
            None | Some("left") => Ok(egui::PointerButton::Primary),
            Some("middle") => Ok(egui::PointerButton::Middle),
            Some("right") => Ok(egui::PointerButton::Secondary),
            Some(other) => Err(self.error(format!(
                "does not know the mouse button {other:?} — the buttons are left, middle and \
                 right."
            ))),
        }
    }

    /// A drag's path: from 2 to [`MAX_DRAG_POINTS`] points `[x, y]`.
    fn drag_path(&self, key: &str) -> Result<Vec<[f64; 2]>, ToolError> {
        let expected = "an array of points [x, y]";
        let value = self
            .map
            .get(key)
            .filter(|value| !value.is_null())
            .ok_or_else(|| {
                self.error(format!(
                    "needs {key}, the points [x, y] the pointer passes through, the press at the \
                     first and the release at the last."
                ))
            })?;
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, expected, value))?;
        if array.len() < 2 || array.len() > MAX_DRAG_POINTS {
            return Err(self.error(format!(
                "wants {key} to hold from 2 to {MAX_DRAG_POINTS} points — got {}. A press and \
                 release at one point is a click, and each point is a frame, so a longer path \
                 would outlast the call.",
                array.len()
            )));
        }
        array
            .iter()
            .map(|point| {
                let pair = point.as_array().filter(|pair| pair.len() == 2);
                let numbers =
                    pair.map(|pair| pair.iter().map(|n| n.as_f64().filter(|n| n.is_finite())));
                match numbers.map(|mut n| (n.next().flatten(), n.next().flatten())) {
                    Some((Some(x), Some(y))) => Ok([x, y]),
                    _ => Err(self.wrong_type(key, expected, value)),
                }
            })
            .collect()
    }

    /// A scroll's distance: `delta_lines` or `delta_px`, exactly one, and not
    /// zero.
    fn scroll_delta(&self) -> Result<ScrollDelta, ToolError> {
        let lines = self.optional_numbers::<2>("delta_lines")?;
        let px = self.optional_numbers::<2>("delta_px")?;
        let delta =
            match (lines, px) {
                (Some(_), Some(_)) => return Err(self.error(
                    "was given both delta_lines and delta_px. A mouse wheel reports lines and a \
                     trackpad reports pixels, and one scroll comes from one of them, so give one.",
                )),
                (Some(lines), None) => ScrollDelta::Lines(lines),
                (None, Some(px)) => ScrollDelta::Px(px),
                (None, None) => return Err(self.error(
                    "needs delta_lines, [x, y] in mouse wheel notches, or delta_px, [x, y] in the \
                     physical pixels a trackpad reports.",
                )),
            };
        let [x, y] = match delta {
            ScrollDelta::Lines(xy) | ScrollDelta::Px(xy) => xy,
        };
        if x == 0.0 && y == 0.0 {
            return Err(self.error("has nothing to scroll: both components of the delta are 0."));
        }
        Ok(delta)
    }

    /// The modifier keys a call holds, none when it names none.
    fn modifier_keys(&self, key: &str) -> Result<ModifierKeys, ToolError> {
        let names = ModifierKeys::WIRE_NAMES.join(", ");
        let mut keys = ModifierKeys::default();
        let value = match self.map.get(key) {
            None | Some(Value::Null) => return Ok(keys),
            Some(value) => value,
        };
        let array = value
            .as_array()
            .ok_or_else(|| self.wrong_type(key, "an array of modifier names", value))?;
        for element in array {
            let name = element
                .as_str()
                .ok_or_else(|| self.wrong_type(key, "an array of modifier names", value))?;
            if !keys.add(name) {
                return Err(self.error(format!(
                    "does not know the modifier {name:?} — the modifiers are {names}."
                )));
            }
        }
        Ok(keys)
    }

    /// A key by egui's name for it, as `egui::Key::from_name` reads one.
    fn key(&self, key: &str) -> Result<egui::Key, ToolError> {
        let name = self
            .optional_string(key)?
            .ok_or_else(|| self.error(format!("needs {key}: {}", key_names())))?;
        egui::Key::from_name(&name).ok_or_else(|| {
            self.error(format!(
                "does not know the key {name:?}. {} Modifiers go in modifiers, not in {key}.",
                key_names()
            ))
        })
    }
}

/// Every key name egui reads, as a sentence: the letters, digits and function
/// keys as ranges, and every other name in full.
fn key_names() -> String {
    let others: Vec<&str> = egui::Key::ALL
        .iter()
        .map(|key| key.name())
        .filter(|name| {
            let single = name.len() == 1 && name.chars().all(|c| c.is_ascii_alphanumeric());
            let function = name.len() > 1
                && name.starts_with('F')
                && name[1..].chars().all(|c| c.is_ascii_digit());
            !single && !function
        })
        .collect();
    format!(
        "The key names are egui's: the letters A to Z, the digits 0 to 9, F1 to F35, and {}.",
        others.join(", ")
    )
}

/// Which of `translate_bench_patch`'s two forms a call made, refusing one that
/// made both or neither.
///
/// The refusal is here rather than in the schema because JSON Schema's `oneOf`
/// would report "does not match the schema" and leave the caller to work out
/// which half it got wrong; a sentence naming both spellings is what an agent
/// can act on.
fn translate_target(args: &Args<'_>) -> Result<super::TranslateTarget, ToolError> {
    let by = args.optional_vec3("by")?;
    let viewpoint = pixel_viewpoint(args)?;
    let pixel = args.optional_numbers::<2>("pixel")?;
    match (by, viewpoint, pixel) {
        (Some(by), None, None) => Ok(super::TranslateTarget::By(by)),
        (None, Some(viewpoint), Some(pixel)) => {
            Ok(super::TranslateTarget::Pixel { viewpoint, pixel })
        }
        (Some(_), _, _) => Err(args.error(
            "was given by as well as a pixel or the photograph it is in. A displacement on \
             the patch's own axes and a pixel of one photograph are two ways to say where the \
             patch goes, so give one."
                .to_string(),
        )),
        _ => Err(args.error(
            "needs either by, a displacement [u, v, n] on the patch's own axes in scene units, \
             or a pixel with the photograph it is in, as observation or camera_image."
                .to_string(),
        )),
    }
}

/// The photograph a pixel form names, as exactly one of `observation` and
/// `camera_image`, or `None` when the call named neither.
///
/// Both at once is refused here, with a sentence naming the two, rather than
/// one quietly winning: they name different squares, the patch slid onto a
/// sighting's keypoint's ray and the patch as it stands, so a call carrying
/// both has no one answer.
fn pixel_viewpoint(args: &Args<'_>) -> Result<Option<super::ViewpointSel>, ToolError> {
    let observation = args.optional_usize("observation")?;
    let camera_image = match args.map.get("camera_image") {
        None | Some(Value::Null) => None,
        Some(_) => Some(args.camera_image("camera_image")?),
    };
    match (observation, camera_image) {
        (Some(_), Some(_)) => Err(args.error(
            "was given both observation and camera_image. The first reads the pixel against \
             the patch slid onto that sighting's keypoint's ray and the second against the \
             patch as it stands, so give one."
                .to_string(),
        )),
        (Some(observation), None) => Ok(Some(super::ViewpointSel::Observation(observation))),
        (None, Some(image)) => Ok(Some(super::ViewpointSel::CameraImage(image))),
        (None, None) => Ok(None),
    }
}

/// Which of `resize_bench_patch`'s two forms a call made, for the reason
/// [`translate_target`] is its own function.
fn resize_target(args: &Args<'_>) -> Result<super::ResizeTarget, ToolError> {
    let half_length = args.optional_f64("half_length")?;
    let viewpoint = pixel_viewpoint(args)?;
    let pixel = args.optional_numbers::<2>("pixel")?;
    // Each form has an edge argument of its own, and neither is read by the
    // other, so one given with the wrong form is refused rather than ignored.
    let given = |key: &str| !matches!(args.map.get(key), None | Some(Value::Null));
    match (half_length, viewpoint, pixel) {
        (Some(_), None, None) if given("edge") => Err(args.error(
            "was given edge with half_length. edge names the edge a pixel moves; with \
             half_length, name the edge that moves as moved_edge."
                .to_string(),
        )),
        (Some(half_length), None, None) => Ok(super::ResizeTarget::HalfLength {
            half_length,
            moved_edge: args.optional_edge("moved_edge")?,
        }),
        (None, Some(_), Some(_)) if given("moved_edge") => Err(args.error(
            "was given moved_edge with a pixel. moved_edge belongs to the half_length form; \
             with a pixel, name the edge it moves as edge."
                .to_string(),
        )),
        (None, Some(viewpoint), Some(pixel)) => Ok(super::ResizeTarget::Pixel {
            viewpoint,
            edge: args.edge("edge")?,
            pixel,
        }),
        (Some(_), _, _) => Err(args.error(
            "was given half_length as well as a pixel or the photograph it is in. A world \
             half-length and an edge under a pixel are two ways to say how large the patch is, \
             so give one."
                .to_string(),
        )),
        _ => Err(args.error(
            "needs either half_length, a world half-length, or an edge and a pixel with the \
             photograph it is in, as observation or camera_image."
                .to_string(),
        )),
    }
}
