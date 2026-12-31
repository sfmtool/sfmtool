// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `get_viewer_3d_display` and `set_viewer_3d_display`: the 3D viewport's
//! display controls, the checkboxes and sliders of its HUD, and the tool its
//! tool strip has on, as one flat document.
//!
//! The fields, their wire names, their ranges and their Action Log texts all
//! come from [`crate::viewer_3d::display::Field`], the list the HUD draws its
//! widgets from, so a range here and a slider's range are one constant, and the
//! row an agent's change leaves is the row a person's click leaves.
//!
//! As with `set_image_detail_display`, **every refusal of a value is at the
//! parse**: the ranges are static, so [`parse_change`] checks the whole call
//! before a `Command` exists. The one refusal [`set`] makes is of the state:
//! the eraser brush while a camera is in hand. A call naming a good field and
//! a bad one, or the brush during a lock, changes nothing.

use serde_json::{json, Map, Value};

use super::tools::Args;
use super::{JsonReply, ToolError, Viewer3dDisplayChange};
use crate::state::AppState;
use crate::viewer_3d::brush::{Tool, BRUSH_LOCK_REFUSAL};
use crate::viewer_3d::display::{
    record_viewer_3d_display_changes, Control, Field, FieldValue, Viewer3dDisplay,
};
use crate::viewer_3d::Viewer3D;

/// `get_viewer_3d_display`: the whole document, no arguments.
pub(super) fn get(state: &AppState, viewer: &Viewer3D) -> JsonReply {
    Ok(document(state, viewer))
}

/// `set_viewer_3d_display`: write the fields the call named, record what that
/// changed, and answer with the whole document.
///
/// The record is the diff of the document before and after the write, so a
/// field set to the value it had leaves no row. The tool is recorded as the
/// tool strip records it.
///
/// The eraser brush is refused while a camera is in hand, before anything is
/// written, as the tool strip greys its button then.
pub(super) fn set(
    state: &mut AppState,
    viewer: &mut Viewer3D,
    change: &Viewer3dDisplayChange,
) -> JsonReply {
    if change.tool == Some(Tool::EraserBrush) && viewer.brush_refusal().is_some() {
        return Err(ToolError::new(format!(
            "set_viewer_3d_display cannot choose the eraser brush now: {BRUSH_LOCK_REFUSAL}"
        )));
    }
    let before = Viewer3dDisplay::snapshot(state, viewer);
    for &(field, value) in &change.fields {
        field.write(state, viewer, value);
    }
    let after = Viewer3dDisplay::snapshot(state, viewer);
    record_viewer_3d_display_changes(&mut state.action_log, &before, &after);
    if let Some(tool) = change.tool {
        viewer.set_tool(tool, &mut state.action_log);
    }
    Ok(document(state, viewer))
}

/// The document both tools answer with: every field under its wire name, in
/// the HUD's order, and the tool.
fn document(state: &AppState, viewer: &Viewer3D) -> Value {
    let mut fields: Map<String, Value> = Viewer3dDisplay::snapshot(state, viewer)
        .fields()
        .map(|(field, value)| (field.wire_name().to_string(), wire_value(value)))
        .collect();
    fields.insert(TOOL.to_string(), json!(viewer.tool.wire_name()));
    json!({ "viewer_3d_display": fields })
}

/// The tool's name in the document.
const TOOL: &str = "tool";

/// A value as the wire carries it.
///
/// A number goes through its shortest `f32` spelling, so a point size of 1.5
/// reads `1.5` and an EDL width of 2.4 reads `2.4` rather than the `f64` the
/// `f32` widens to, `2.4000000953674316`.
fn wire_value(value: FieldValue) -> Value {
    match value {
        FieldValue::Flag(on) => json!(on),
        FieldValue::Number(number) => {
            let widened = number
                .to_string()
                .parse::<f64>()
                .unwrap_or(f64::from(number));
            json!(widened)
        }
    }
}

/// Every argument `set_viewer_3d_display` takes, and the whole of what its
/// parse refuses: a value of the wrong type, a number that is not finite or is
/// outside its slider's range, a tool it does not know, and a call that names
/// nothing.
///
/// A number inside the range is rounded to the decimals its slider shows,
/// which is what the slider itself does to the value it holds whenever the HUD
/// is drawn.
pub(super) fn parse_change(args: &Args) -> Result<Viewer3dDisplayChange, ToolError> {
    let mut fields = Vec::new();
    for field in Field::ALL {
        let name = field.wire_name();
        let value = match field.control() {
            Control::Checkbox => args.optional_bool(name)?.map(FieldValue::Flag),
            Control::Slider(range) => match args.optional_f64(name)? {
                None => None,
                Some(number) => {
                    if !range.contains(number) {
                        return Err(args.error(format!(
                            "wants {name} to be a number from {} — got {}.",
                            range.describe(),
                            sfmtool_core::readable::Readable(number)
                        )));
                    }
                    Some(FieldValue::Number(range.round(number)))
                }
            },
        };
        if let Some(value) = value {
            fields.push((field, value));
        }
    }
    let tool = match args.optional_string(TOOL)? {
        None => None,
        Some(name) => Some(Tool::from_wire_name(&name).ok_or_else(|| {
            args.error(format!(
                "does not know the tool {name:?} — the tools are {}.",
                tool_names().join(", ")
            ))
        })?),
    };
    if fields.is_empty() && tool.is_none() {
        return Err(args.error("was given nothing to change."));
    }
    Ok(Viewer3dDisplayChange { fields, tool })
}

/// Every tool's wire name, in the tool strip's order.
fn tool_names() -> Vec<&'static str> {
    Tool::ALL.map(Tool::wire_name).to_vec()
}

/// The schema of `set_viewer_3d_display`'s arguments: one optional property per
/// field, a slider's carrying its range as `minimum` and `maximum`.
///
/// Built from the same list the parse walks, so the catalog walk in
/// `mcp::tests` holds the two to one statement.
pub(super) fn properties() -> Vec<(&'static str, Value)> {
    let mut properties: Vec<(&'static str, Value)> = Field::ALL
        .into_iter()
        .map(|field| (field.wire_name(), property(field)))
        .collect();
    properties.push((
        TOOL,
        json!({
            "type": "string",
            "enum": tool_names(),
            "description": "What an unmodified left drag in the viewport does, the tool strip's \
                            choice: navigate (orbit, pan, zoom and click to select) or \
                            eraser_brush (paint the visible points of the selected \
                            reconstruction and delete them on release, as one version; Alt + \
                            left drag orbits). eraser_brush is refused while a camera is being \
                            moved.",
        }),
    ));
    properties
}

fn property(field: Field) -> Value {
    let description = description(field);
    match field.control() {
        Control::Checkbox => json!({ "type": "boolean", "description": description }),
        Control::Slider(range) => {
            let (minimum, maximum) = range.decimal_ends();
            json!({
                "type": "number",
                "minimum": minimum,
                "maximum": maximum,
                "description": format!(
                    "{description} From {}; rounded to {} decimal{}, as the HUD's slider shows it.",
                    range.describe(),
                    range.decimals,
                    if range.decimals == 1 { "" } else { "s" },
                ),
            })
        }
    }
}

/// What each field does, for the schema.
fn description(field: Field) -> &'static str {
    match field {
        Field::ShowPoints => {
            "Draw the 3D points (the HUD's Points), as dots, squares or patches by each \
             reconstruction's point_style."
        }
        Field::ShowCameraImages => "Draw the camera frustums and their images (Camera Images).",
        Field::ShowGrid => "Draw the ground grid (Grid).",
        Field::ShowPointsAtInfinity => "Draw points at infinity, w = 0 (Points at ∞).",
        Field::ShowTargetIndicator => {
            "Draw the orbit target's indicator all the time (Target indicator). Off by default, \
             when it shows only while Alt is held and for a moment after the target moves."
        }
        Field::ShowAllMeasurements => {
            "Draw every stored measurement of every visible reconstruction (Show all \
             measurements). Off by default, when only the selected measurement and the focused \
             measurement item are drawn."
        }
        Field::ShowAllEdges => {
            "Draw every stored edge of every visible reconstruction (Show all edges). Off by \
             default, when only the selected edge and the focused edge item are drawn. A vertex \
             with no 3D position is not drawn and the edge is broken there."
        }
        Field::ShowEdgeVertexAnnotations => {
            "Draw, at each vertex of a drawn edge, its tangent as an arrow and a small surface on \
             each flagged side, on the plane of the patch that side's position is read from (Edge \
             vertex annotations). On by default. A plane the vertex's image sees nearly edge-on \
             has neither."
        }
        Field::PointSizeLog2 => {
            "Point size as log2 of a multiplier on the automatic size: 0 is the automatic size, \
             1 twice it (the HUD's Points slider)."
        }
        Field::InfinityPointPx => "Size of a point at infinity on screen, in pixels.",
        Field::LengthScale => {
            "The scene scale, in scene units, that the grid, frustums and target are sized by \
             (the HUD's Scene slider)."
        }
        Field::PatchOpacity => {
            "Opacity of the patch surfels. At 0 the points that have a patch are drawn as dots."
        }
        Field::PatchSizeLog2 => "Patch size as log2 of a multiplier on the stored size.",
        Field::PatchAlphaCutoff => {
            "Patch texels whose alpha is below this are not drawn (Edge cutoff). A texel whose \
             alpha is 0 carries no colour and is not drawn at any cutoff."
        }
        Field::PatchColourCorrection => {
            "Draw each patch whose bitmap is the render of one calibrated photograph in the \
             reconstruction's common colour space, through its colour model, as the patch's own \
             camera would have stored it at the common exposure and colour balance with the \
             photograph's vignetting taken out (Colour Correction). Off by default. A patch \
             whose photograph is not calibrated, or whose bitmap is not the render of one \
             photograph, is drawn as stored, and so is every patch of a reconstruction with no \
             calibrated image. Only the drawing changes."
        }
        Field::PatchViewDirection => {
            "Draw each patch at the brightness its point's view-direction term predicts for the \
             direction the 3D camera sees it from, held within the range the term takes over the \
             point's own calibrated photographs and its reference photograph (View Direction). \
             Off by default. A patch is unchanged from its reference photograph's direction, and \
             from every direction where its point has no term or its bitmap is not the render of \
             one photograph. With it on, two screenshots from different positions differ in \
             brightness as well as in viewpoint. Only the drawing changes."
        }
        Field::MaintainZUp => {
            "Turn the view back to +Z up whenever it is not looking through a camera (Maintain \
             Z-up). Turning it on eases a rolled view back to level over the next frames."
        }
        Field::EdlLineThickness => "Width of the depth-edge shading, in pixels (EDL width).",
        Field::FrustumSizeMultiplier => "Frustum depth, as a multiple of the scene scale.",
        Field::TargetSizeMultiplier => "Target indicator radius, as a multiple of the scene scale.",
        Field::TargetFogMultiplier => {
            "How slowly the target indicator fades where scene geometry is in front of it; \
             larger fades it more slowly."
        }
        Field::ShowControlsHelp => "Paint the controls cheat sheet (Controls help).",
        Field::ShowFps => "Show the frame rate in the scene stats line (Frame rate).",
        Field::ShowMcpStatusLine => {
            "Show an agent's own actions in the status line under the stats, prefixed MCP: \
             (MCP status line). On by default. Off, the line is empty while the newest entry it \
             would show is an agent's, which keeps the agent's calls out of a screenshot; an \
             action a person takes still shows."
        }
    }
}
