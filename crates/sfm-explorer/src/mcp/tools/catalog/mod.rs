// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Catalog families, and the sort that puts their tools in wire order; schema
//! fragments shared by those families.

use super::{ToolCategory, ToolKind, ToolSpec};
use crate::dock::Tab;
use crate::mcp::ToolExample;
use crate::window::WindowState;
use serde_json::{json, Map, Value};

/// The label of the reconstruction the examples name: the `.sfmr` stem of the
/// solve in the Getting Started tutorial, whose date a reader's own solve
/// replaces.
const DINO: &str = "20261115-00-solve-dino_dog_toy_1-85";

mod background;
mod bench;
mod edit;
mod input;
mod read;
mod viewer;

pub(super) fn build_catalog() -> Vec<ToolSpec> {
    let mut specs = read::specs();
    specs.extend(viewer::specs());
    specs.extend(edit::specs());
    specs.extend(bench::specs());
    specs.extend(background::specs());
    specs.extend(input::specs());
    // The wire lists the tools grouped by category, in the order the
    // categories are declared. The sort is stable, so within a category the
    // tools keep the order of the families above.
    specs.sort_by_key(|spec| spec.category);
    specs
}

/// One example call of a tool: what it does, and its arguments, which must be
/// a JSON object.
///
/// The examples name what the Getting Started solve of the `dino_dog_toy`
/// photographs holds: the reconstruction [`DINO`], its camera images by their
/// `images/dino_dog_toy_NN.jpg` names, and point indexes and pixels a reader's
/// own solve will give other values to.
fn example(caption: &'static str, arguments: Value) -> ToolExample {
    let Value::Object(arguments) = arguments else {
        panic!("the arguments of the example {caption:?} are not a JSON object");
    };
    ToolExample { caption, arguments }
}

// ── Schema fragments ─────────────────────────────────────────────────────

/// The schema of a tool that takes `normal`, a normal step with its settings:
/// [`object`] of the tool's other properties and it, required unless
/// `omitted` says what a call without it runs.
///
/// It lists the ops of the `track_normal` family with what each is good for,
/// and not their settings, which `get_choice_settings` gives
/// (`specs/params.md` § "Alternatives are listed, and their settings given on
/// request").
fn normal_step_object(
    optional: &[(&str, Value)],
    required: &[(&str, Value)],
    omitted: Option<&str>,
) -> Value {
    use sfmtool_ops::TrackNormalFamily;
    use sfmtool_params::{FieldType, OpFamily};
    let mut normal = FieldType::OpChoice(TrackNormalFamily::choice_type()).to_json_schema(
        "get_choice_settings lists them: give it this tool's name, setting \"normal\" and \
         the op's id as choice.",
    );
    let mut description = "The normal step: op names it and params sets it.".to_string();
    if let Some(omitted) = omitted {
        description.push(' ');
        description.push_str(omitted);
    }
    normal["description"] = Value::String(description);
    let normal = ("normal", normal);
    match omitted {
        Some(_) => object(&[optional, &[normal]].concat(), required),
        None => object(optional, &[required, &[normal]].concat()),
    }
}

/// The schema of a tool whose settings are the `params` of an op: [`object`]
/// of the tool's `required` properties and, optional, one property per field of
/// `params`, as the params' own JSON Schema gives it
/// (`sfmtool_params::Schema::to_json_schema`), with its description, default
/// and range.
fn op_params_object(params: &sfmtool_params::Schema, required: &[(&str, Value)]) -> Value {
    // No field of these params is a choice between ops, so there is no
    // sentence about where a choice's settings are listed.
    let params = params.to_json_schema("");
    let settings: Vec<(&str, Value)> = params["properties"]
        .as_object()
        .expect("a params schema is an object")
        .iter()
        .map(|(name, schema)| (name.as_str(), schema.clone()))
        .collect();
    object(&settings, required)
}

/// The tool of an op `AppState::start_op` takes, which the parse gives
/// `Command::RunOp` for: named by the op's id, with the op's doc and what the
/// call does beside it, and the op's settings as arguments.
fn op_tool(op: &dyn sfmtool_ops::DynOp, examples: Vec<ToolExample>) -> ToolSpec {
    let meta = op.meta();
    let description = format!(
        "{} Does what the Scene panel's {} does, at the settings given. The next version is a \
         whole new base, so a point index read before the call may no longer mean what it meant. A \
         run that changes nothing makes a version that holds the same reconstruction and replies \
         changed: false, or, where edits were pending, one with them merged and changed: true. \
         values holds what the run measured, with only the count of entries of a \
         value that has one per point, per image or per camera, whose entries get_op_values \
         gives. Runs on a worker \
         thread, so one still going after 200 ms replies with running: true and an operation_id \
         instead of the version; cancel_background_tasks stops it.",
        meta.doc, meta.title,
    );
    ToolSpec {
        name: op.id(),
        // The catalog is built once and lives as long as the process.
        description: description.leak(),
        kind: ToolKind::Write,
        category: ToolCategory::Editing,
        schema: op_params_object(
            &op.params_schema(),
            &[("reconstruction_label", edited_label_schema())],
        ),
        examples,
    }
}

/// An object schema from its optional and required properties.
fn object(optional: &[(&str, Value)], required: &[(&str, Value)]) -> Value {
    let mut properties = Map::new();
    for (name, schema) in optional.iter().chain(required) {
        properties.insert((*name).to_string(), schema.clone());
    }
    json!({
        "type": "object",
        "properties": properties,
        "required": required.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
        // Closed on purpose. A misspelled argument that is silently ignored
        // leaves the agent believing it asked for something it did not.
        "additionalProperties": false,
    })
}

fn flag(description: &str) -> Value {
    json!({ "type": "boolean", "description": description })
}

/// `bundle_adjust`'s scanlines choice, call-wide or for one camera:
/// `"ROWS"`, `"COLUMNS"` or `"UNKNOWN"`.
fn scanlines_schema(description: &str) -> Value {
    json!({
        "type": "string",
        "enum": ["ROWS", "COLUMNS", "UNKNOWN"],
        "description": description,
    })
}

/// One camera's widths of the prior on its per-image releases, as
/// `bundle_adjust`'s `image_prior` states each of its three: `focal`,
/// `principal_point`, `radial_bspline` and `rolling_shutter`, each a positive
/// number, a left-out one at its default.
fn prior_widths_schema(description: &str) -> Value {
    json!({
        "type": ["object", "null"],
        "description": description,
        "properties": {
            "focal": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": "The focal scale's width, of its log ln(1 + focal), read as a fraction.",
            },
            "principal_point": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": "The principal-point offset's width, a fraction of the image's short side.",
            },
            "radial_bspline": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": "The radial correction's width, in units of the radius over the focal.",
            },
            "rolling_shutter": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": "The rolling-shutter rates' width, in radians per short side of readout.",
            },
        },
        "additionalProperties": false,
    })
}

fn reconstruction_label_schema() -> Value {
    json!({
        "type": "string",
        "description":
            "Which reconstruction, by the label get_scene reports. Omit for the selected one. A \
             label is unique across the scene and survives every edit, which is why it rather \
             than any internal id is the handle.",
    })
}

/// The kind of a measurement, which names the subsection of the file its rows
/// are numbered in.
fn measurement_kind_schema() -> Value {
    json!({
        "type": "string",
        "enum": crate::measurements::MeasurementKind::ALL.map(|kind| kind.name()),
        "description": "The kind of measurement, the subsection of the file's measurements \
                        its index counts in. Defaults to distance, the one kind.",
    })
}

/// The kind of a stored annotation, which names the subdirectory of the file
/// its rows are numbered in.
fn annotation_kind_schema() -> Value {
    json!({
        "type": "string",
        "enum": crate::annotations::AnnotationKind::ALL.map(|kind| kind.name()),
        "description": "The kind of annotation, the subdirectory of the file's annotations \
                        section its index counts in. Defaults to edge, the one kind.",
    })
}

/// The tangent of an edge at a vertex, as a direction in the vertex's image.
fn edge_tangent_schema() -> Value {
    json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 2,
        "maxItems": 2,
        "description":
            "The edge's direction at the vertex, [dx, dy] in the camera image's pixel axes (x \
             right, y down), pointing the way the vertex index increases. Any length but zero; \
             it is held as a unit vector.",
    })
}

/// A vertex of an edge item, by its index in the edge.
fn edge_vertex_schema() -> Value {
    json!({
        "type": "integer",
        "minimum": 0,
        "description":
            "Which vertex of the edge, by its index from 0, as get_annotation with item lists \
             the vertices.",
    })
}

/// A stored annotation's row within its kind's rows, as list_annotations lists
/// it.
fn annotation_index_schema() -> Value {
    json!({
        "type": "integer",
        "minimum": 0,
        "description": "The annotation's index within its kind's rows, as list_annotations \
                        reports it.",
    })
}

/// The physical unit a reconstruction is scaled to by its measurements.
fn scale_unit_schema() -> Value {
    json!({
        "type": "string",
        "enum": sfmtool_core::LengthUnit::NAMES,
        "description": "The physical unit to scale to. Omitted, the unit the Scale to Median \
                        Measurement dialog opens on: the reconstruction's world_space_unit, \
                        or where it declares none the unit most of its usable measurements \
                        are stated in, a tie going to the first of mm, cm, m, in, ft.",
    })
}

/// A measurement's row within its kind's rows, as list_measurements lists it.
fn measurement_index_schema() -> Value {
    json!({
        "type": "integer",
        "minimum": 0,
        "description": "The measurement's index within its kind's rows, as list_measurements \
                        reports it.",
    })
}

/// The reconstruction argument of a tool that edits one, reads its history or
/// writes it out.
///
/// Required rather than defaulting to the selection, which is the one place
/// this surface departs from "omit for the selected one": the selection is the
/// *human's*, it moves under the agent between calls, and an edit that landed
/// on whatever was last clicked would be an edit the agent could not check it
/// had asked for. A read of the history is required for the same reason its
/// answer would otherwise be about a node the caller did not name.
fn edited_label_schema() -> Value {
    json!({
        "type": "string",
        "description":
            "Which reconstruction, by the label get_scene reports. Named rather than defaulting \
             to the selected one: the selection belongs to the human at the window and can move \
             between calls.",
    })
}

/// The label of a measurement or an annotation, the text the `.sfmr` file
/// stores for it. `what` names whose label it is. The step refuses a label the
/// format's `validate_stored_label` refuses, and the lengths here are its.
fn stored_label_schema(what: &str) -> Value {
    json!({
        "type": "string",
        "minLength": 1,
        "maxLength": sfmtool_core::STORED_LABEL_MAX_CHARACTERS,
        "description": format!(
            "{what}: one line of text, not only white space, with no control character."
        ),
    })
}

/// One track table column, by its wire name.
fn track_table_column_schema() -> Value {
    json!({
        "type": "string",
        "enum": sfmtool_core::analysis::track_table::TrackTableColumn::ALL
            .iter()
            .map(|column| column.wire_name())
            .collect::<Vec<_>>(),
        "description": "A track table column, by its name.",
    })
}

/// A list of bounds on track table columns, `{column, min?, max?}` each, as
/// `find_points` and `set_track_table_query` take them.
fn track_table_bounds_schema(description: &str) -> Value {
    json!({
        "type": "array",
        "description": description,
        "items": object(
            &[
                (
                    "min",
                    json!({
                        "description":
                            "The least value kept, inclusive: a number, or \"inf\" for \
                             +infinity. Omit for no lower bound.",
                        "anyOf": [
                            { "type": "number" },
                            { "type": "string", "enum": ["inf"] },
                        ],
                    }),
                ),
                (
                    "max",
                    json!({
                        "description":
                            "The greatest value kept, inclusive: a number, or \"inf\" for \
                             +infinity. Omit for no upper bound.",
                        "anyOf": [
                            { "type": "number" },
                            { "type": "string", "enum": ["inf"] },
                        ],
                    }),
                ),
            ],
            &[("column", track_table_column_schema())],
        ),
    })
}

/// A sort by one track table column, `{column, descending?}`, as
/// `find_points` and `set_track_table_query` take it.
fn track_table_order_by_schema() -> Value {
    object(
        &[(
            "descending",
            flag("Sort the largest values first. Defaults to false."),
        )],
        &[("column", track_table_column_schema())],
    )
}

/// A pixel in one camera image's own pixel coordinates.
fn pixel_schema() -> Value {
    json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 2,
        "maxItems": 2,
        "description":
            "A pixel [x, y] in the camera image's own coordinates, as get_point reports an \
             observation's xy.",
    })
}

/// A camera image argument, which takes either of the two handles the surface
/// hands out.
///
/// The field is named for the entity rather than for an attribute, because it
/// has no single spelling: a track observation reports an index, a
/// `list_camera_images` row reports both, and an agent arrives holding
/// whichever it read. Contrast `camera_intrinsics_index`, which can name its
/// attribute because an intrinsics record has exactly one handle.
fn camera_image_schema() -> Value {
    json!({
        "description":
            "Which camera image: its index in the reconstruction, or its name — the .sfmr \
             relative path, as in \"images/IMG_0042.jpg\".",
        "anyOf": [
            { "type": "integer", "minimum": 0 },
            { "type": "string" },
        ],
    })
}

/// The photograph a bench patch tool's pixel is in, named as a camera image in
/// place of an observation: the ghost outline's square rather than a
/// sighting's.
fn pixel_view_schema() -> Value {
    json!({
        "description":
            "The camera image the pixel is in, by index or by .sfmr relative path, in place \
             of observation: the pixel is read against the patch as it stands (the ghost \
             outline Image Detail draws where the track has no sighting), not slid onto a \
             keypoint's ray. Give this or observation, not both.",
        "anyOf": [
            { "type": "integer", "minimum": 0 },
            { "type": "string" },
        ],
    })
}

/// One endpoint of a distance measurement, by its letter.
fn endpoint_schema() -> Value {
    json!({
        "type": "string",
        "enum": ["a", "b"],
        "description": "Which endpoint: a is the format's endpoint 0, b its endpoint 1.",
    })
}

/// An item on the bench, by its label.
///
/// A label and not an index: an item is named by its label everywhere -- in the
/// Scene tree, on the panel's tabs and in every Action Log row -- and the
/// bench's own refusal for one that names nothing is in those terms.
fn bench_item_schema() -> Value {
    json!({
        "type": "string",
        "description":
            "Which item on the bench, by the label get_bench reports. A label is minted from \
             what the item was made from — a point id, or an image and a pixel — unless the \
             call that created it or rename_bench_item gave it one of your own.",
    })
}

/// The label a create tool puts its item on the bench under, which is
/// optional: a call that names none gets one minted from what the item was
/// made from.
fn new_item_label_schema() -> Value {
    json!({
        "type": "string",
        "description":
            "The label to put the item on the bench under, so it needs no rename_bench_item \
             afterwards. A label another item already holds takes the first free \" (2)\", \
             \" (3)\", ... suffix, and the reply names the label it took. Omit for one minted \
             from what the item was made from. Something other than whitespace, with no \
             control character (newline, tab, NUL).",
    })
}

/// The track a bench tool acts on, which is optional: a call that names none
/// acts on the focused item, as a gesture in Track View's Edited mode does.
fn bench_track_schema() -> Value {
    json!({
        "type": "string",
        "description":
            "Which track on the bench, by its label. Omit for the focused item, which is the \
             item Track View is editing and what a create or focus_bench_item last focused; \
             with no item on this bench focused, a call that omits it is refused.",
    })
}

/// The noise level a bench fit or upgrade classifies a track at, which is
/// optional: a call that gives none uses the reconstruction's measured one.
fn bench_sigma_px_schema() -> Value {
    json!({
        "type": "number",
        "exclusiveMinimum": 0,
        "description":
            "The per-axis pixel noise the point-or-bearing test weights the sightings' \
             rays by. Omit for the reconstruction's measured reprojection noise. A \
             reconstruction with no finite point measures none, and a fit or upgrade there \
             is refused unless this is given.",
    })
}

/// One sighting's affine shape: the detector's canonical keypoint frame mapped
/// onto that image's pixels.
fn affine_schema() -> Value {
    json!({
        "type": "array",
        "items": {
            "type": "array",
            "items": { "type": "number" },
            "minItems": 2,
            "maxItems": 2,
        },
        "minItems": 2,
        "maxItems": 2,
        "description":
            "The affine shape, as [[a11, a12], [a21, a22]]: the detector's canonical keypoint \
             frame mapped onto this image's pixels, which is what a .sift feature's shape is. A \
             shape is a scale rather than a size, so it is read over the cluster's own radius.",
    })
}

/// One observation of a bench track, by its position in the track's list.
fn observation_schema() -> Value {
    json!({
        "type": "integer",
        "minimum": 0,
        "description":
            "Which observation, by its position in get_bench_track's observations list. \
             Observations are appended and no bench step renumbers them, so the position is \
             stable across bench steps; delete_camera_image renumbers them.",
    })
}

/// Which edge of a patch's square a resize drags.
///
/// Named rather than numbered, and by side as well as axis, because a resize
/// holds the **opposite** edge still: which of the two edges of an axis moves
/// is the whole of the difference between the patch growing one way and the
/// other.
fn edge_schema() -> Value {
    json!({
        "type": "string",
        "enum": ["+u", "-u", "+v", "-v"],
        "description":
            "Which edge of the patch's square to drag: +u and -u are the two edges across the \
             patch's first axis, +v and -v the two across its second. The opposite edge stays \
             where it is, so the patch grows or shrinks toward the one you name.",
    })
}

/// One bar of the threshold painting: a number, or absent to leave the bar
/// where the track has it.
fn threshold_schema(description: &str) -> Value {
    json!({ "type": "number", "description": description })
}

/// The seed forms `create_bench_cluster` and `add_bench_track_observation`
/// share, as optional properties.
///
/// Optional rather than required because the three forms are alternatives and a
/// schema cannot say "one of these"; which combinations are a seed at all is
/// settled in [`super::parse_seed`], which sees what the call named.
fn seed_properties() -> Vec<(&'static str, Value)> {
    vec![
        ("pixel", pixel_schema()),
        (
            "radius_px",
            json!({
                "type": "number",
                "exclusiveMinimum": 0,
                "description":
                    "The patch's half-width at that pixel, in this image's own pixels. With \
                     create_bench_cluster, omit for the median radius the image's existing \
                     patches project to; with add_bench_track_observation, omit for the scale \
                     the track already works at.",
            }),
        ),
        (
            "affine",
            json!({
                "type": "array",
                "items": {
                    "type": "array",
                    "items": { "type": "number" },
                    "minItems": 2,
                    "maxItems": 2,
                },
                "minItems": 2,
                "maxItems": 2,
                "description":
                    "The affine shape at that pixel, as [[a11, a12], [a21, a22]]: the detector's \
                     canonical keypoint frame mapped onto this image's pixels, which is what a \
                     .sift feature's shape is. A shape is a scale rather than a size, so it is \
                     read over the cluster's own radius.",
            }),
        ),
        (
            "feature",
            json!({
                "type": "integer",
                "minimum": 0,
                "description":
                    "Seed from a .sift feature of this camera image instead, by its index in \
                     that file. It carries its own position and its own shape, so pixel, \
                     radius_px and affine are not accepted with it.",
            }),
        ),
    ]
}

fn point_schema() -> Value {
    json!({
        "description":
            "Which 3D point: a bare index into the selected reconstruction, or a full \
             pt3d_<hash>_<index> id, which names its own reconstruction and so resolves \
             wherever the selection happens to be.",
        "anyOf": [
            { "type": "integer", "minimum": 0 },
            { "type": "string" },
        ],
    })
}

/// A panel argument: one of the names in `Tab::ALL`, spelled as the layout
/// file spells them (`Tab::wire_name`).
///
/// `panel_name` rather than `panel`, because the field carries a name and not
/// a panel — the same rule that makes the reconstruction argument
/// `reconstruction_label`.
fn panel_name_schema() -> Value {
    json!({
        "type": "string",
        "enum": Tab::ALL.map(|tab| tab.wire_name()),
        "description":
            "Which panel, by the name get_window_layout and the layout file use.",
    })
}

fn window_state_schema() -> Value {
    json!({
        "type": "string",
        "enum": WindowState::ALL.map(|state| state.wire_name()),
        "description":
            "What the window should be. \"normal\" restores it from all three of minimized, \
             maximized and fullscreen.",
    })
}

/// The `window` section of a layout document: the same five keys the file
/// carries, since the file and the wire are one document with one parser.
fn window_section_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "description":
            "Where the window goes. Every key is optional and what the section does not carry is \
             preserved; omit the section to leave the window alone.",
        "properties": {
            "state": window_state_schema(),
            "outer_position": int_pair_schema(
                "The top-left corner of the window's normal rectangle, in physical pixels in \
                 desktop coordinates.",
                None,
            ),
            "inner_size": int_pair_schema(
                "The drawable area of the window's normal rectangle, in physical pixels. The \
                 platform has the last word on it, so read the reply rather than assuming the \
                 request.",
                Some(1),
            ),
            "monitor": {
                "type": "object",
                "additionalProperties": false,
                "description":
                    "The monitor the rectangle was measured on, as get_window_layout writes it. \
                     A rectangle that lands nowhere visible on this desktop is mapped onto the \
                     current monitor by the share of it the window occupied. Needs a rectangle \
                     to fit.",
                "properties": {
                    "position": int_pair_schema(
                        "The monitor's top-left corner, physical pixels.",
                        None,
                    ),
                    "size": int_pair_schema("The monitor's size, physical pixels.", Some(1)),
                },
                "required": ["position", "size"],
            },
            "focus": {
                "type": "boolean",
                "description":
                    "Bring the window to the front. A platform may decline to let an application \
                     take focus; the reply's focused says whether it worked.",
            },
        },
    })
}

/// A two-element array of whole numbers: a size, or a position.
fn int_pair_schema(description: &str, minimum: Option<i64>) -> Value {
    let mut items = json!({ "type": "integer" });
    if let Some(minimum) = minimum {
        items["minimum"] = json!(minimum);
    }
    json!({
        "type": "array",
        "items": items,
        "minItems": 2,
        "maxItems": 2,
        "description": description,
    })
}

fn tint_names_with_null() -> Vec<Value> {
    crate::scene::TINT_PALETTE
        .iter()
        .map(|color| json!(color.name))
        .chain(std::iter::once(Value::Null))
        .collect()
}

fn vec3_schema(description: &str) -> Value {
    json!({
        "type": "array",
        "items": { "type": "number" },
        "minItems": 3,
        "maxItems": 3,
        "description": description,
    })
}

fn set_view_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "fit": {
                "type": ["string", "null"],
                "description":
                    "Frame the scene: a reconstruction label to frame that one, or null to frame \
                     everything drawn.",
            },
            "look_through": {
                "type": "object",
                "description": "Look through one camera image, as double-clicking its frustum does.",
                "properties": {
                    "reconstruction_label": reconstruction_label_schema(),
                    "camera_image": camera_image_schema(),
                },
                "required": ["camera_image"],
                "additionalProperties": false,
            },
            "exit_camera_view": {
                "type": "boolean",
                "description": "Leave camera view, keeping the camera where it is.",
            },
            "point": {
                "description":
                    "Put a 3D point at the middle of the view, as double-clicking a tracked \
                     feature in Image Detail does: the camera turns first when the point is far \
                     from the middle, then moves sideways until the orbit target is on it, so \
                     the point keeps its size on screen. Leaves camera view. A point at infinity has \
                     no place to pan to, so the camera turns toward it instead and stays where \
                     it is. A bare index into the selected reconstruction, or a full \
                     pt3d_<hash>_<index> id. Moves no selection.",
                "anyOf": [
                    { "type": "integer", "minimum": 0 },
                    { "type": "string" },
                ],
            },
            "bench_observation": {
                "type": "object",
                "description":
                    "Look through the camera image of one observation of a bench track, turned \
                     until the observation is in the middle of the view, as double-clicking its \
                     Track View row does. set_image_detail_view's bench_observation is the same \
                     request in the Image Detail panel.",
                "properties": {
                    "reconstruction_label": reconstruction_label_schema(),
                    "track": bench_track_schema(),
                    "observation": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Its position in get_bench_track's observations list.",
                    },
                },
                "required": ["observation"],
                "additionalProperties": false,
            },
            "position": vec3_schema(
                "Camera position in world coordinates. On its own it moves the camera and \
                 carries the target along, keeping the orientation.",
            ),
            "target": vec3_schema(
                "The point the camera looks at. With position, the look-at form; on its own it \
                 re-centres the view on that point, keeping the orientation and the distance.",
            ),
            "forward": vec3_schema(
                "The direction the camera looks, the derived.forward the view block reports. \
                 Need not be a unit vector. On its own it swings the camera around what it is \
                 looking at rather than turning it in place.",
            ),
            "up": vec3_schema(
                "The roll, where the orientation is being derived -- with forward, or with \
                 position and target. Defaults to the view's current world_up.",
            ),
            "quaternion_wxyz": {
                "type": "array",
                "items": { "type": "number" },
                "minItems": 4,
                "maxItems": 4,
                "description":
                    "World-to-camera rotation, WXYZ, in the .sfmr convention get_camera_image's \
                     quaternion_wxyz uses: p_cam = R·(p_world - position), and the camera looks \
                     down its -Z axis with +X right and +Y up in the image (OpenGL style, not \
                     COLMAP's +Z forward and +Y down), so forward is R^T·(0,0,-1) and up is \
                     R^T·(0,1,0). Present makes this the exact form, which restores a view read \
                     from get_scene verbatim.",
            },
            "target_distance": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description":
                    "Distance to the orbit target along the camera's forward axis. On its own it \
                     dollies: the target stays put and the camera moves. Not accepted alongside \
                     position and target, whose separation is already the distance.",
            },
            "world_up": vec3_schema(
                "Navigation up, which carries the roll, for the exact form. Elsewhere the roll \
                 is up.",
            ),
            "move": {
                "type": "object",
                "description":
                    "Relative form: move the camera and its target from where they stand, \
                     keeping the orientation, along the level axes of the world. forward is \
                     the direction the camera faces laid flat on the XY plane (its Z part taken \
                     out), so a camera looking down moves forward over the ground rather than \
                     into it; right is level and to the camera's right; up is world +Z, \
                     whatever the view's roll. Negative distances go back, left and down. \
                     Leaves camera view, as a fly key does. Applied first when it rides with \
                     turn or orbit, so forward is the way the camera faced when the call \
                     arrived.",
                "properties": {
                    "forward": { "type": "number", "description": "Distance forward; negative moves back. Default 0." },
                    "right": { "type": "number", "description": "Distance to the right; negative moves left. Default 0." },
                    "up": { "type": "number", "description": "Distance along +Z; negative moves down. Default 0." },
                    "unit": {
                        "type": "string",
                        "enum": sfmtool_core::WORLD_SPACE_UNITS
                            .iter()
                            .map(|&(name, _)| name)
                            .collect::<Vec<_>>(),
                        "description":
                            "The unit the distances are in. Omitted, they are in the view's \
                             own unit, the view block's world_space_unit: the selected \
                             reconstruction's unit as its display transform draws it, null for \
                             scene units. Given, they are converted to the view's unit, which \
                             must then be a physical one: a unit on a view in scene units (no \
                             selection, a selection with no unit, or a display scale between \
                             the units) is refused.",
                    },
                },
                "required": [],
                "additionalProperties": false,
            },
            "turn": {
                "type": "object",
                "description":
                    "Relative form: turn the camera in place, as a free-look drag does. The \
                     position does not move and the target swings around the camera at the \
                     same distance. In camera view it stays in camera view and the photograph \
                     stays up, exactly as dragging in camera view does. Angles are about the \
                     view's world_up, which in camera view is that camera's own up. Applied \
                     after move and before orbit.",
                "properties": {
                    "yaw_deg": {
                        "type": "number",
                        "description":
                            "Degrees about world_up, counter-clockwise seen from above: \
                             positive turns the camera left, negative turns it right. Default 0.",
                    },
                    "pitch_deg": {
                        "type": "number",
                        "description":
                            "Degrees toward world_up: positive looks up, negative looks down. \
                             Stops just short of straight up or down. Default 0.",
                    },
                },
                "required": [],
                "additionalProperties": false,
            },
            "orbit": {
                "type": "object",
                "description":
                    "Relative form: swing the camera around the orbit target (the view block's \
                     derived.target) at the same distance, as a left-drag does outside camera \
                     view. The target does not move. Leaves camera view, as an Alt-drag in \
                     camera view does. Angles are about the view's world_up through the target. \
                     Applied last, around the target move and turn left in front of the \
                     camera.",
                "properties": {
                    "yaw_deg": {
                        "type": "number",
                        "description":
                            "Degrees about world_up through the target, counter-clockwise seen \
                             from above: positive carries the camera to its own right around \
                             the target (so the view turns left), negative to its left. \
                             Default 0.",
                    },
                    "pitch_deg": {
                        "type": "number",
                        "description":
                            "Degrees toward world_up: positive raises the camera so it looks \
                             down on the target more steeply, negative lowers it. Stops just \
                             short of directly above or below the target. Default 0.",
                    },
                },
                "required": [],
                "additionalProperties": false,
            },
            "animate": {
                "type": "boolean",
                "description":
                    "True to ease into the view over about 200 ms, as the viewer's own \
                     double-clicks and Z do, so a person watching can follow where the view \
                     went. False or omitted, the view jumps there. The reply is the view the \
                     call ends at either way, but a screenshot taken during the ease shows the \
                     camera partway there. Any form but exit_camera_view, which does not move \
                     the camera.",
            },
            "fov_short_axis_deg": {
                "type": "number",
                "minimum": 5,
                "maximum": 160,
                "description":
                    "Field of view of the shorter viewport dimension — vertical in a landscape \
                     window, horizontal in a portrait one. May accompany an explicit camera \
                     placement or the relative forms, or be sent alone.",
            },
        },
        "additionalProperties": false,
    })
}
