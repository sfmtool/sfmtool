// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::mcp::tools::ToolCategory;

// ── The schema and its parser ───────────────────────────────────────────

/// Every property a tool advertises is one its parser accepts.
///
/// Over the whole catalog rather than tool by tool, so a tool added later is
/// covered without anyone remembering to add a test — which is the only way
/// this check keeps working.
#[test]
fn every_advertised_argument_is_one_the_parser_knows() {
    for spec in tools::catalog() {
        let properties = spec.schema["properties"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        for name in properties.keys() {
            // Send the argument alone with a deliberately wrong type. A parser
            // that knows the name complains about the *value*; one that does
            // not complains about the name, which is what this rules out.
            let mut arguments = Map::new();
            arguments.insert(name.clone(), json!("<probe>"));
            if let Err(error) = tools::parse(spec.name, Some(&arguments)) {
                assert!(
                    !error.0.contains("has no argument"),
                    "{} advertises {name:?} but rejects it: {error}",
                    spec.name
                );
            }
        }
    }
}

/// One valid call for every catalog entry, kept as an exact set so adding a
/// tool also requires choosing arguments that exercise its parser.
fn representative_tool_calls() -> Vec<(&'static str, Value)> {
    vec![
        ("get_scene", json!({})),
        ("list_camera_images", json!({})),
        ("list_camera_image_candidates", json!({})),
        ("get_camera_image", json!({ "camera_image": 0 })),
        (
            "get_camera_intrinsics",
            json!({ "camera_intrinsics_index": 0 }),
        ),
        (
            "get_intrinsic_adjustments",
            json!({ "camera_intrinsics_index": 0 }),
        ),
        ("get_colour_model", json!({})),
        ("get_colour_records", json!({ "offset": 0, "limit": 10 })),
        ("get_colour_residuals", json!({ "offset": 0, "limit": 10 })),
        ("get_point", json!({ "point": 0 })),
        (
            "find_points",
            json!({
                "bounds": [{ "column": "track_length", "min": 2 }],
                "seen_in_camera_image": 0,
                "order_by": { "column": "rms_error_px", "descending": true },
                "columns": ["track_length", "repeat_observations"],
                "offset": 0,
                "limit": 10,
            }),
        ),
        ("get_action_log", json!({})),
        ("get_timing_detail", json!({})),
        ("get_window_layout", json!({})),
        ("get_image_detail_display", json!({})),
        ("get_image_detail_view", json!({})),
        ("get_viewer_3d_display", json!({})),
        (
            "set_viewer_3d_display",
            json!({ "point_size_log2": 1.5, "show_target_indicator": true }),
        ),
        ("get_track_table_query", json!({})),
        (
            "set_track_table_query",
            json!({
                "bounds": [{ "column": "centroid_distance", "min": "inf" }],
                "order_by": { "column": "rms_error_px", "descending": true },
                "columns": ["crop", "track_length", "rms_error_px", "centroid_distance"],
                "seen_in_selected_camera_image": true,
                "filter_3d": "dim",
            }),
        ),
        (
            "set_image_detail_view",
            json!({ "reconstruction_label": "alpha", "pixel": [142.0, 197.5], "zoom": 4.0 }),
        ),
        (
            "get_reconstruction_history",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "get_op_values",
            json!({ "reconstruction_label": "alpha", "serial": "v1", "points": [3] }),
        ),
        (
            "get_fill_surface_gaps_report",
            json!({ "reconstruction_label": "alpha", "limit": 10 }),
        ),
        ("open_reconstruction", json!({ "path": "scene.sfmr" })),
        (
            "close_reconstruction",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "select_reconstruction",
            json!({ "reconstruction_label": "alpha" }),
        ),
        ("select_camera_image", json!({ "camera_image": 0 })),
        (
            "select_camera_intrinsics",
            json!({ "camera_intrinsics_index": 0 }),
        ),
        ("select_point", json!({ "point": 0 })),
        (
            "list_annotations",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "get_annotation",
            json!({ "annotation_kind": "edge", "annotation_index": 0 }),
        ),
        (
            "get_measurement_scale",
            json!({ "reconstruction_label": "alpha", "unit": "mm" }),
        ),
        (
            "select_annotation",
            json!({ "annotation_kind": "edge", "annotation_index": 0, "vertex": 1 }),
        ),
        (
            "get_distance_endpoint_views",
            json!({ "reconstruction_label": "alpha", "endpoint": "a" }),
        ),
        (
            "get_point_reference_pixel",
            json!({ "reconstruction_label": "alpha", "point": 0 }),
        ),
        ("clear_selection", json!({ "scope": "all" })),
        (
            "set_reconstruction_display",
            json!({ "reconstruction_label": "alpha", "visible": true }),
        ),
        (
            "set_reconstruction_transform",
            json!({
                "reconstruction_label": "alpha",
                "transform": {
                    "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "translation": [0.0, 0.0, 0.0],
                    "scale": 1.0,
                },
            }),
        ),
        (
            "set_reconstruction_transform_from_patch",
            json!({ "reconstruction_label": "alpha", "mode": "set_to_origin" }),
        ),
        (
            "bake_reconstruction_transform",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "scale_reconstruction_to_median_measurement",
            json!({ "reconstruction_label": "alpha", "unit": "cm" }),
        ),
        (
            "solo_reconstruction",
            json!({ "reconstruction_label": "alpha" }),
        ),
        ("set_image_detail_display", json!({ "tracked_only": true })),
        ("set_timing_detail", json!({ "enabled": true })),
        ("set_view", json!({ "fit": "alpha" })),
        ("set_window_layout", json!({ "layout": "default" })),
        ("show_panel", json!({ "panel_name": "scene" })),
        ("hide_panel", json!({ "panel_name": "scene" })),
        (
            "quit",
            json!({ "force_quit_no_confirmation_no_save": true }),
        ),
        ("undo", json!({ "reconstruction_label": "alpha" })),
        ("redo", json!({ "reconstruction_label": "alpha" })),
        (
            "jump_to_version",
            json!({ "reconstruction_label": "alpha", "serial": "v1" }),
        ),
        (
            "save_reconstruction",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "save_point_patch",
            json!({
                "reconstruction_label": "alpha",
                "point": 0,
                "path": "alpha-point0.sfmr-patch.json",
            }),
        ),
        (
            "delete_point",
            json!({ "reconstruction_label": "alpha", "point": 0 }),
        ),
        (
            "delete_points",
            json!({ "reconstruction_label": "alpha", "points": [0, 1] }),
        ),
        (
            "delete_annotation",
            json!({ "reconstruction_label": "alpha", "annotation_kind": "edge", "annotation_index": 0 }),
        ),
        (
            "put_annotation_on_bench",
            json!({ "reconstruction_label": "alpha", "annotation_kind": "edge", "annotation_index": 0 }),
        ),
        (
            "create_bench_edge",
            json!({
                "reconstruction_label": "alpha",
                "camera_image": 0,
                "pixel": [12.5, 40.0],
                "tangent": [1.0, 0.0],
                "surface_left": true,
                "surface_right": false,
            }),
        ),
        (
            "commit_bench_annotation",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "add_bench_edge_vertex",
            json!({
                "reconstruction_label": "alpha",
                "camera_image": 0,
                "pixel": [12.5, 40.0],
            }),
        ),
        (
            "set_bench_edge_vertex",
            json!({
                "reconstruction_label": "alpha",
                "vertex": 0,
                "camera_image": 0,
                "pixel": [12.5, 40.0],
            }),
        ),
        (
            "set_bench_edge_vertex_tangent",
            json!({ "reconstruction_label": "alpha", "vertex": 0, "tangent": [0.0, 1.0] }),
        ),
        (
            "set_bench_edge_vertex_sides",
            json!({
                "reconstruction_label": "alpha",
                "vertex": 0,
                "surface_left": true,
                "surface_right": true,
            }),
        ),
        (
            "set_bench_edge_sides",
            json!({
                "reconstruction_label": "alpha",
                "surface_left": true,
                "surface_right": true,
            }),
        ),
        (
            "reverse_bench_edge",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "remove_bench_edge_vertex",
            json!({ "reconstruction_label": "alpha", "vertex": 0 }),
        ),
        (
            "set_bench_annotation_label",
            json!({ "reconstruction_label": "alpha", "label": "rim" }),
        ),
        (
            "create_bench_distance",
            json!({
                "reconstruction_label": "alpha",
                "camera_image": 0,
                "pixel": [12.5, 40.0],
            }),
        ),
        ("get_annotation_auto_commit", json!({})),
        ("set_annotation_auto_commit", json!({ "enabled": false })),
        (
            "set_bench_stated_distance",
            json!({ "reconstruction_label": "alpha", "distance": "4.2 cm" }),
        ),
        (
            "set_bench_distance_endpoint",
            json!({
                "reconstruction_label": "alpha",
                "endpoint": "b",
                "camera_image": 0,
                "pixel": [12.5, 40.0],
            }),
        ),
        (
            "retriangulate_point",
            json!({ "reconstruction_label": "alpha", "point": 0 }),
        ),
        (
            "retriangulate_all_points",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "refit_all_points",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "refine_all_normals",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "fill_surface_gaps",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "expand_all_track_views",
            json!({
                "reconstruction_label": "alpha",
                "geometry": { "min_relative_zncc": 0.5 },
            }),
        ),
        (
            "prune_covered_observations",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "delete_camera_image",
            json!({ "reconstruction_label": "alpha", "camera_image": 0 }),
        ),
        (
            "move_camera_image",
            json!({
                "reconstruction_label": "alpha",
                "camera_image": 0,
                "world_from_camera": {
                    "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                    "translation": [0.0, 0.0, 0.0],
                },
            }),
        ),
        (
            "resect_camera_image",
            json!({ "reconstruction_label": "alpha", "camera_image": 0 }),
        ),
        (
            "add_camera_image_to_tracks",
            json!({ "reconstruction_label": "alpha", "camera_image": 0 }),
        ),
        (
            "add_camera_images",
            json!({
                "reconstruction_label": "alpha",
                "images": [{ "image_name": "images/new.jpg", "camera_intrinsics_index": 0 }],
            }),
        ),
        (
            "sort_camera_images_by_name",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "switch_sift_extraction_to_sfmtool",
            json!({ "reconstruction_label": "alpha" }),
        ),
        ("bundle_adjust", json!({ "reconstruction_label": "alpha" })),
        (
            "switch_camera_model",
            json!({ "reconstruction_label": "alpha", "camera_intrinsics_index": 0 }),
        ),
        (
            "propose_camera_model",
            json!({ "reconstruction_label": "alpha", "camera_intrinsics_index": 0 }),
        ),
        (
            "cancel_camera_model_proposal",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "convert_to_embedded_patches",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "convert_to_patch_surfaces",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "drop_patch_surfaces",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "calibrate_colour_model",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "calibrate_uncalibrated_images",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "drop_colour_model",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "clear_inconsistent_colour",
            json!({ "reconstruction_label": "alpha" }),
        ),
        ("get_bench", json!({ "reconstruction_label": "alpha" })),
        (
            "get_bench_track",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "create_bench_cluster",
            json!({
                "reconstruction_label": "alpha",
                "camera_image": 0,
                "pixel": [142.0, 197.5],
                "radius_px": 7.5,
            }),
        ),
        (
            "create_bench_track",
            json!({ "reconstruction_label": "alpha", "point": 0 }),
        ),
        (
            "create_bench_tracks",
            json!({
                "reconstruction_label": "alpha",
                "points": [{ "point": 0, "label": "nose" }, { "point": "pt3d_a1b2c3d4_1" }],
            }),
        ),
        (
            "create_track_at_pixel",
            json!({
                "reconstruction_label": "alpha",
                "camera_image": 0,
                "pixel": [142.0, 197.5],
            }),
        ),
        (
            "find_nearby_tracks",
            json!({
                "reconstruction_label": "alpha",
                "camera_image": 0,
                "pixel": [142.0, 197.5],
                "commit": false,
                "label": "nose",
            }),
        ),
        (
            "focus_bench_item",
            json!({ "reconstruction_label": "alpha", "item": "bull-nose" }),
        ),
        ("unfocus_bench_item", json!({})),
        (
            "rename_bench_item",
            json!({
                "reconstruction_label": "alpha",
                "item": "IMG_0042@142,198",
                "label": "bull-nose",
            }),
        ),
        (
            "discard_bench_item",
            json!({ "reconstruction_label": "alpha", "item": "bull-nose" }),
        ),
        (
            "duplicate_bench_item",
            json!({ "reconstruction_label": "alpha", "item": "bull-nose" }),
        ),
        (
            "add_bench_track_observation",
            json!({
                "reconstruction_label": "alpha",
                "track": "bull-nose",
                "camera_image": 0,
                "pixel": [142.0, 197.5],
            }),
        ),
        (
            "translate_bench_patch",
            json!({
                "reconstruction_label": "alpha",
                "observation": 0,
                "pixel": [142.0, 197.5],
            }),
        ),
        (
            "sight_bench_observation",
            json!({
                "reconstruction_label": "alpha",
                "observation": 0,
                "pixel": [142.0, 197.5],
            }),
        ),
        (
            "shape_bench_observation",
            json!({
                "reconstruction_label": "alpha",
                "observation": 0,
                "shape": [[7.1, -0.4], [0.4, 7.1]],
            }),
        ),
        (
            "resize_bench_patch",
            json!({
                "reconstruction_label": "alpha",
                "observation": 0,
                "edge": "+u",
                "pixel": [150.0, 197.5],
            }),
        ),
        (
            "resize_bench_shape",
            json!({
                "reconstruction_label": "alpha",
                "observation": 0,
                "edge": "+u",
                "pixel": [150.0, 197.5],
            }),
        ),
        (
            "tilt_bench_patch",
            json!({ "reconstruction_label": "alpha", "normal": [0.1, -0.2, 0.97] }),
        ),
        (
            "spin_bench_patch",
            json!({ "reconstruction_label": "alpha", "angle_deg": 12.5 }),
        ),
        (
            "spin_bench_shape",
            json!({
                "reconstruction_label": "alpha",
                "observation": 0,
                "angle_deg": 12.5,
            }),
        ),
        (
            "set_bench_observation_verdict",
            json!({
                "reconstruction_label": "alpha",
                "observation": 0,
                "verdict": "in",
            }),
        ),
        (
            "pin_bench_observations",
            json!({ "reconstruction_label": "alpha", "observations": [0, 1] }),
        ),
        (
            "unpin_bench_observations",
            json!({ "reconstruction_label": "alpha", "observations": "all" }),
        ),
        (
            "set_bench_track_reference",
            json!({ "reconstruction_label": "alpha", "observation": 2 }),
        ),
        (
            "apply_bench_track_thresholds",
            json!({ "reconstruction_label": "alpha", "min_zncc": 0.8 }),
        ),
        (
            "split_bench_track",
            json!({ "reconstruction_label": "alpha", "observations": [1] }),
        ),
        (
            "select_bench_observations",
            json!({ "reconstruction_label": "alpha", "observations": [1] }),
        ),
        (
            "commit_bench_track",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "fit_bench_track",
            json!({ "reconstruction_label": "alpha" }),
        ),
        (
            "fit_bench_track_normal",
            json!({ "reconstruction_label": "alpha", "normal": { "op": "grown_plane_normal" } }),
        ),
        (
            "set_bench_track_stage",
            json!({ "reconstruction_label": "alpha", "stage": "track" }),
        ),
        (
            "search_bench_track_descriptors",
            json!({ "reconstruction_label": "alpha", "observation": 0 }),
        ),
        (
            "search_bench_track_geometry",
            json!({ "reconstruction_label": "alpha", "observation": 0 }),
        ),
        (
            "get_choice_settings",
            json!({
                "tool": "refine_all_normals",
                "setting": "normal",
                "choice": "grown_plane_normal",
            }),
        ),
        ("get_background_tasks", json!({})),
        ("cancel_background_tasks", json!({})),
        ("screenshot", json!({})),
        (
            "get_widgets",
            json!({ "panel_name": "scene", "crop_px": [0, 0, 100, 50] }),
        ),
        (
            "click",
            json!({ "panel_name": "scene", "at_px": [10, 10], "mouse_button": "right" }),
        ),
        ("hover", json!({ "widget": "003233f928812d8a" })),
        (
            "drag",
            json!({
                "panel_name": "viewer_3d",
                "path_px": [[10, 10], [40, 10]],
                "mouse_button": "left",
                "modifiers": ["alt"],
            }),
        ),
        (
            "scroll",
            json!({
                "panel_name": "viewer_3d",
                "at_px": [10, 10],
                "delta_lines": [0, -1],
                "modifiers": ["control"],
            }),
        ),
        (
            "press_key",
            json!({ "key": "Z", "modifiers": ["command"], "panel_name": "viewer_3d" }),
        ),
        (
            "type_text",
            json!({ "text": "pt3d", "widget": "003233f928812d8a" }),
        ),
    ]
}

/// The catalog, parser and command metadata are three descriptions of the same
/// tool. Exercise the parser rather than constructing commands by hand so name
/// and read-only drift on either side is caught at the boundary.
#[test]
fn every_advertised_tool_parses_to_matching_command_metadata() {
    let catalog = tools::catalog();
    let calls = representative_tool_calls();
    let catalog_names: std::collections::BTreeSet<_> =
        catalog.iter().map(|spec| spec.name).collect();
    let fixture_names: std::collections::BTreeSet<_> =
        calls.iter().map(|(name, _)| *name).collect();

    assert_eq!(
        catalog_names.len(),
        catalog.len(),
        "duplicate tool in catalog"
    );
    assert_eq!(
        fixture_names.len(),
        calls.len(),
        "duplicate tool in fixture"
    );
    assert_eq!(
        fixture_names, catalog_names,
        "representative calls must cover exactly the advertised tools"
    );

    for spec in catalog {
        let arguments = calls
            .iter()
            .find_map(|(name, arguments)| (*name == spec.name).then_some(arguments))
            .expect("catalog and fixture names were checked above")
            .as_object()
            .expect("representative arguments are objects");
        let command = tools::parse(spec.name, Some(arguments))
            .unwrap_or_else(|error| panic!("{} representative call: {error}", spec.name));

        assert_eq!(command.tool_name(), spec.name, "{} command name", spec.name);
        assert_eq!(
            matches!(command.kind(), Kind::Query(_)),
            spec.kind == ToolKind::Read,
            "{} read-only classification",
            spec.name
        );
    }
}

/// Every representative call carries every argument its schema marks
/// required, so a client that validates against the schema can form at least
/// that call. A tool whose alternative arguments are all listed as required
/// fails here, since no single valid call can carry both alternatives.
#[test]
fn every_representative_call_satisfies_its_schema_s_required_list() {
    let calls = representative_tool_calls();
    for spec in tools::catalog() {
        let arguments = calls
            .iter()
            .find_map(|(name, arguments)| (*name == spec.name).then_some(arguments))
            .expect("every tool has a representative call");
        let required = spec.schema["required"].as_array().cloned();
        for required in required.iter().flatten() {
            let required = required.as_str().expect("a property name");
            assert!(
                arguments.get(required).is_some(),
                "{} marks {required:?} required, but its valid call {arguments} has none",
                spec.name
            );
        }
    }
}

/// Every tool has at least one example, and each example is a call the viewer
/// accepts: its arguments pass [`crate::validate_tool_call`], the parse
/// `tools/call` and `sfm explorer-call` run, and carry every argument the
/// schema marks required. So an example that stops fitting its tool's
/// arguments fails here rather than on a reader's screen.
#[test]
fn every_tool_has_examples_that_its_parser_accepts() {
    for spec in tools::catalog() {
        assert!(!spec.examples.is_empty(), "{} has no example", spec.name);
        let mut seen = Vec::new();
        for example in &spec.examples {
            let caption = example.caption;
            assert!(
                !caption.trim().is_empty() && !caption.ends_with('.'),
                "{} has an example captioned {caption:?}: a caption is one short \
                 sentence with no full stop",
                spec.name
            );
            if let Err(error) = crate::validate_tool_call(spec.name, Some(&example.arguments)) {
                panic!("{} example {caption:?} does not parse: {error}", spec.name);
            }
            for required in spec.schema["required"].as_array().into_iter().flatten() {
                let required = required.as_str().expect("a property name");
                assert!(
                    example.arguments.contains_key(required),
                    "{} example {caption:?} lacks {required:?}, which the schema requires",
                    spec.name
                );
            }
            assert!(
                !seen.contains(&&example.arguments),
                "{} has two examples with the arguments {:?}",
                spec.name,
                example.arguments
            );
            seen.push(&example.arguments);
        }
    }
}

/// `translate_bench_patch` and `resize_bench_patch` each take one of two
/// forms. The schema requires only the reconstruction, each form parses on its
/// own, and the parser refuses a call that gives both forms, neither, or an
/// edge argument that belongs to the other form.
#[test]
fn the_bench_patch_forms_are_optional_in_the_schema_and_exclusive_in_the_parser() {
    for tool in ["translate_bench_patch", "resize_bench_patch"] {
        let spec = tools::catalog()
            .iter()
            .find(|spec| spec.name == tool)
            .expect("advertised");
        assert_eq!(
            spec.schema["required"],
            json!(["reconstruction_label"]),
            "{tool}"
        );
    }

    let parse = |tool: &str, arguments: Value| {
        tools::parse(tool, Some(arguments.as_object().expect("an object")))
    };
    for (tool, arguments) in [
        (
            "translate_bench_patch",
            json!({ "reconstruction_label": "a", "by": [0.1, 0.0, 0.0] }),
        ),
        (
            "translate_bench_patch",
            json!({ "reconstruction_label": "a", "camera_image": 2, "pixel": [1.0, 2.0] }),
        ),
        (
            "resize_bench_patch",
            json!({ "reconstruction_label": "a", "half_length": 0.5 }),
        ),
        (
            "resize_bench_patch",
            json!({ "reconstruction_label": "a", "half_length": 0.5, "moved_edge": "-v" }),
        ),
    ] {
        parse(tool, arguments.clone())
            .unwrap_or_else(|error| panic!("{tool} {arguments}: {error}"));
    }

    for (tool, arguments, expected) in [
        (
            "translate_bench_patch",
            json!({
                "reconstruction_label": "a", "by": [0.1, 0.0, 0.0],
                "observation": 0, "pixel": [1.0, 2.0],
            }),
            "give one",
        ),
        (
            "translate_bench_patch",
            json!({ "reconstruction_label": "a" }),
            "needs either by",
        ),
        (
            "resize_bench_patch",
            json!({ "reconstruction_label": "a" }),
            "needs either half_length",
        ),
        (
            "resize_bench_patch",
            json!({
                "reconstruction_label": "a", "half_length": 0.5,
                "observation": 0, "edge": "+u", "pixel": [1.0, 2.0],
            }),
            "give one",
        ),
        (
            "resize_bench_patch",
            json!({ "reconstruction_label": "a", "half_length": 0.5, "edge": "+u" }),
            "moved_edge",
        ),
        (
            "resize_bench_patch",
            json!({
                "reconstruction_label": "a", "observation": 0, "edge": "+u",
                "moved_edge": "+u", "pixel": [1.0, 2.0],
            }),
            "moved_edge belongs to the half_length form",
        ),
    ] {
        let error = parse(tool, arguments.clone()).expect_err("refused");
        assert!(error.0.contains(expected), "{tool} {arguments}: {error}");
    }
}

/// A misspelled argument is refused by every advertised tool. Starting from
/// the representative valid calls keeps this check independent of each
/// branch's other validation rules.
#[test]
fn every_advertised_tool_refuses_an_unknown_top_level_argument() {
    for (name, arguments) in representative_tool_calls() {
        let mut arguments = arguments.as_object().cloned().expect("an object");
        arguments.insert("unknown_argument".into(), json!(true));
        let error = tools::parse(name, Some(&arguments)).expect_err("rejected");
        assert!(
            error
                .0
                .starts_with(&format!("{name} has no argument \"unknown_argument\" — ")),
            "{name}: {error}"
        );
    }
}

/// The closed objects nested in each tool's arguments, as `(tool, field,
/// object schema, is_array)`: an argument whose schema is an object with
/// `additionalProperties: false`, or an array of such objects.
fn closed_nested_objects() -> Vec<(&'static str, String, Value, bool)> {
    let closed = |schema: &Value| {
        schema["additionalProperties"] == json!(false) && schema["properties"].is_object()
    };
    let mut found = Vec::new();
    for spec in tools::catalog() {
        let properties = spec.schema["properties"]
            .as_object()
            .expect("an object schema");
        for (field, schema) in properties {
            let (object, is_array) = match schema.get("items") {
                Some(items) => (items, true),
                None => (schema, false),
            };
            if closed(object) {
                found.push((spec.name, field.clone(), object.clone(), is_array));
            }
        }
    }
    found
}

/// Exercise every closed object nested in a tool's arguments, found by
/// walking the catalog. The schema supplies the probe names; the parser must
/// recognize each advertised name and reject a name absent from the schema.
///
/// `set_window_layout` is left out: its document is read by the layout
/// parser in the tool body, not by `tools::parse`, and
/// `set_window_layout_advertises_the_document` ties its `window` keys to
/// `crate::window::WINDOW_KEYS`.
#[test]
fn nested_argument_names_agree_with_the_catalog() {
    // A valid call carrying the nested object, for each one the
    // representative call does not carry already.
    let bases = [
        (
            "set_view",
            "look_through",
            json!({ "look_through": { "camera_image": 0 } }),
        ),
        (
            "set_view",
            "bench_observation",
            json!({ "bench_observation": { "observation": 0 } }),
        ),
        ("set_view", "move", json!({ "move": { "forward": 1.0 } })),
        ("set_view", "turn", json!({ "turn": { "yaw_deg": 1.0 } })),
        ("set_view", "orbit", json!({ "orbit": { "yaw_deg": 1.0 } })),
        (
            "set_image_detail_display",
            "feature_size_px",
            json!({ "feature_size_px": { "min": 1.0, "max": 2.0 } }),
        ),
        (
            "set_image_detail_display",
            "intrinsics",
            json!({ "intrinsics": { "axes": true } }),
        ),
        (
            "bundle_adjust",
            "cameras",
            json!({
                "reconstruction_label": "alpha",
                "cameras": [{ "camera_intrinsics_index": 0 }],
            }),
        ),
        (
            "bundle_adjust",
            "image_prior",
            json!({
                "reconstruction_label": "alpha",
                "image_prior": {
                    "loose": { "focal": 0.1 },
                    "floor": { "focal": 0.001 },
                    "fixed": { "focal": 0.01 },
                },
            }),
        ),
        (
            "refine_all_normals",
            "normal",
            json!({ "reconstruction_label": "alpha", "normal": { "op": "grown_plane_normal" } }),
        ),
        (
            "expand_all_track_views",
            "sift_index",
            json!({ "reconstruction_label": "alpha", "sift_index": { "min_inliers": 6 } }),
        ),
    ];
    let calls = representative_tool_calls();
    let walked = closed_nested_objects();
    let mut checked = 0;
    for (tool, field, object, is_array) in walked {
        if tool == "set_window_layout" {
            continue;
        }
        let properties = object["properties"].as_object().expect("nested object");
        // A closed object one level deeper, such as each of `image_prior`'s
        // widths, is walked below from the same base call, which must carry
        // it.
        let mut deeper = Vec::new();
        for (name, schema) in properties {
            let inner = schema.get("items").unwrap_or(schema);
            if inner["additionalProperties"] == json!(false) && inner["properties"].is_object() {
                assert!(
                    !is_array && schema.get("items").is_none(),
                    "{tool}.{field}.{name} is a closed object inside an array, which this \
                     test does not walk"
                );
                for (deep, deep_schema) in inner["properties"].as_object().expect("properties") {
                    assert!(
                        !(deep_schema["additionalProperties"] == json!(false)
                            && deep_schema["properties"].is_object()),
                        "{tool}.{field}.{name}.{deep} is a closed object two levels deeper \
                         than this test walks"
                    );
                }
                deeper.push((name.clone(), inner.clone()));
            }
        }
        let base = bases
            .iter()
            .find(|(t, f, _)| *t == tool && *f == field)
            .map(|(_, _, call)| call.clone())
            .or_else(|| {
                calls
                    .iter()
                    .find(|(name, call)| *name == tool && call.get(&field).is_some())
                    .map(|(_, call)| call.clone())
            })
            .unwrap_or_else(|| panic!("{tool}.{field} needs a valid call to probe from"));
        tools::parse(tool, base.as_object())
            .unwrap_or_else(|error| panic!("{tool}.{field} base call: {error}"));
        fn element<'a>(arguments: &'a mut Value, field: &str, is_array: bool) -> &'a mut Value {
            if is_array {
                &mut arguments[field][0]
            } else {
                &mut arguments[field]
            }
        }

        for name in properties.keys() {
            let mut arguments = base.clone();
            element(&mut arguments, &field, is_array)[name] = json!("<probe>");
            if let Err(error) = tools::parse(tool, arguments.as_object()) {
                assert!(
                    !error.0.contains("has no argument") && !error.0.contains("unknown key"),
                    "{tool}.{field} advertises {name:?} but rejects it: {error}"
                );
            }
        }

        for (name, inner) in &deeper {
            assert!(
                base[&field][name].is_object(),
                "{tool}.{field}'s base call needs {name} to probe it"
            );
            for deep in inner["properties"].as_object().expect("properties").keys() {
                let mut arguments = base.clone();
                arguments[&field][name][deep] = json!("<probe>");
                if let Err(error) = tools::parse(tool, arguments.as_object()) {
                    assert!(
                        !error.0.contains("has no argument"),
                        "{tool}.{field}.{name} advertises {deep:?} but rejects it: {error}"
                    );
                }
            }
            let mut arguments = base.clone();
            arguments[&field][name]["unknown_argument"] = json!(true);
            let error = tools::parse(tool, arguments.as_object()).expect_err("unknown nested key");
            assert!(
                error.0.starts_with(&format!(
                    "{tool}.{field}.{name} has no argument \"unknown_argument\" — "
                )),
                "{tool}.{field}.{name}: {error}"
            );
            checked += 1;
        }

        let mut arguments = base;
        element(&mut arguments, &field, is_array)["unknown_argument"] = json!(true);
        let error = tools::parse(tool, arguments.as_object()).expect_err("unknown nested key");
        // A normal step is read through its params schema, which words the
        // refusal itself, and so are the settings of `expand_all_track_views`,
        // which are its op's params.
        let expected = if field == "normal" {
            format!(
                "{tool} refuses `normal.unknown_argument`: unknown key; the keys here are `op`, `params`"
            )
        } else if tool == "expand_all_track_views" {
            format!("{tool} refuses `{field}.unknown_argument`: unknown key; the keys here are ")
        } else {
            format!("{tool}.{field} has no argument \"unknown_argument\" — ")
        };
        assert!(error.0.starts_with(&expected), "{tool}.{field}: {error}");
        checked += 1;
    }
    assert!(
        checked >= 10,
        "the walk found only {checked} nested objects"
    );
}

#[test]
fn schema_driven_unknown_argument_errors_remain_compatible() {
    let arguments = json!({ "reconstruction_labelz": "alpha" })
        .as_object()
        .cloned()
        .expect("an object");
    let error = tools::parse("list_camera_images", Some(&arguments)).expect_err("rejected");
    assert_eq!(
        error.0,
        "list_camera_images has no argument \"reconstruction_labelz\" — it takes \
         reconstruction_label, offset, limit."
    );

    let arguments = json!({
        "look_through": { "camera_image": 0, "unknown_argument": true }
    })
    .as_object()
    .cloned()
    .expect("an object");
    let error = tools::parse("set_view", Some(&arguments)).expect_err("rejected");
    assert_eq!(
        error.0,
        "set_view.look_through has no argument \"unknown_argument\" — it takes \
         reconstruction_label, camera_image."
    );

    for (tool, arguments, expected) in [
        (
            "set_reconstruction_transform",
            json!({
                "transform": { "unknown_argument": true },
            }),
            "set_reconstruction_transform.transform has no argument \"unknown_argument\" — \
             it takes rotation_wxyz, translation, scale.",
        ),
        (
            "move_camera_image",
            json!({
                "world_from_camera": { "unknown_argument": true },
            }),
            "move_camera_image.world_from_camera has no argument \"unknown_argument\" — \
             it takes rotation_wxyz, translation.",
        ),
    ] {
        assert_eq!(
            tools::parse(tool, arguments.as_object())
                .expect_err("rejected")
                .0,
            expected
        );
    }

    let arguments = json!({ "unknown_argument": true })
        .as_object()
        .cloned()
        .expect("an object");
    assert_eq!(
        tools::parse("get_scene", Some(&arguments))
            .expect_err("rejected")
            .0,
        "get_scene has no argument \"unknown_argument\" — it takes none."
    );

    let arguments = json!({ "offset": "bad", "unknown_argument": true })
        .as_object()
        .cloned()
        .expect("an object");
    assert!(
        tools::parse("list_camera_images", Some(&arguments))
            .expect_err("rejected")
            .0
            .contains("has no argument \"unknown_argument\""),
        "unknown-key validation must precede value validation"
    );

    assert_eq!(
        tools::parse("not_a_tool", Some(&arguments))
            .expect_err("rejected")
            .0,
        "There is no tool named \"not_a_tool\". Call tools/list for what this viewer offers."
    );
}

/// The names a tool had when a distance and an edge each had their own are
/// refused as names of no tool, and so is a stored annotation named by the
/// old arguments: no alias, and no kind to fall back on.
#[test]
fn the_measurement_tools_of_before_are_no_tools() {
    for name in [
        "list_measurements",
        "get_measurement",
        "get_measurement_endpoint_views",
        "get_measurement_auto_commit",
        "set_measurement_auto_commit",
        "select_measurement",
        "delete_measurement",
        "put_measurement_on_bench",
        "create_bench_measurement",
        "commit_bench_measurement",
        "set_bench_measurement_label",
        "set_bench_measurement_distance",
        "set_bench_measurement_endpoint",
    ] {
        assert_eq!(
            tools::parse(name, None).expect_err("no such tool").0,
            format!(
                "There is no tool named \"{name}\". Call tools/list for what this viewer offers."
            )
        );
    }
    let old = json!({ "measurement_kind": "distance", "measurement_index": 0 });
    let error = tools::parse("get_annotation", old.as_object()).expect_err("no such argument");
    assert!(
        error.0.starts_with(
            "get_annotation has no argument \"measurement_index\", \"measurement_kind\""
        ) || error.0.starts_with(
            "get_annotation has no argument \"measurement_kind\", \"measurement_index\""
        ),
        "{error}"
    );
}

/// The tool that sets a stored label states the format's rule: the schema has
/// its longest length, and the description, which spells the number out, the
/// same one.
#[test]
fn the_label_tool_states_the_format_s_limit() {
    let limit = sfmtool_core::STORED_LABEL_MAX_CHARACTERS;
    let spec = tools::catalog()
        .iter()
        .find(|spec| spec.name == "set_bench_annotation_label")
        .expect("a tool in the catalog");
    let label = &spec.schema["properties"]["label"];
    assert_eq!(label["maxLength"], json!(limit));
    assert_eq!(label["minLength"], json!(1));
    let stated = format!("more than {limit} characters");
    assert!(spec.description.contains(&stated));
}

/// A whole number below its schema's `"minimum"` is refused at the parse, and
/// the minimum itself is taken.
#[test]
fn integer_arguments_below_their_schema_minimum_are_refused() {
    for (tool, key) in [
        ("list_camera_images", "limit"),
        ("get_colour_records", "limit"),
        ("get_colour_residuals", "limit"),
        ("get_action_log", "limit"),
        ("screenshot", "max_dimension"),
    ] {
        let spec = tools::catalog()
            .iter()
            .find(|spec| spec.name == tool)
            .expect("a tool in the catalog");
        let minimum = spec.schema["properties"][key]["minimum"]
            .as_u64()
            .expect("the schema gives a minimum");
        assert!(minimum >= 1, "{tool}.{key}");

        let below = json!({ key: minimum - 1 });
        let error = tools::parse(tool, below.as_object()).expect_err("below the minimum");
        assert_eq!(
            error.0,
            format!(
                "{tool} wants {key} to be {minimum} or more — got {}.",
                minimum - 1
            )
        );

        let at = json!({ key: minimum });
        tools::parse(tool, at.as_object()).expect("the minimum itself");
    }
}

#[test]
fn every_tool_advertises_an_object_schema_and_a_description() {
    for spec in tools::catalog() {
        assert_eq!(spec.schema["type"], "object", "{}", spec.name);
        assert!(
            spec.schema["additionalProperties"] == json!(false),
            "{} must close its schema",
            spec.name
        );
        assert!(
            spec.description.len() > 40,
            "{} needs a description an agent can choose it from",
            spec.name
        );
    }
}

/// Every description an agent reads, the tool's own and each one in its schema,
/// is single-spaced. A long description is a Rust string spread over several
/// source lines, and a line break written without a trailing `\` keeps the
/// next line's indentation as a run of spaces inside the text.
#[test]
fn catalog_descriptions_have_no_runs_of_spaces() {
    fn check(tool: &str, at: &str, value: &Value) {
        match value {
            Value::Object(map) => {
                for (key, child) in map {
                    if key == "description" {
                        if let Some(text) = child.as_str() {
                            assert!(
                                !text.contains("  "),
                                "{tool}: the description at {at} has a run of spaces: {text:?}"
                            );
                        }
                    }
                    check(tool, &format!("{at}/{key}"), child);
                }
            }
            Value::Array(items) => {
                for (i, child) in items.iter().enumerate() {
                    check(tool, &format!("{at}/{i}"), child);
                }
            }
            _ => {}
        }
    }
    for spec in tools::catalog() {
        assert!(
            !spec.description.contains("  "),
            "{}: its description has a run of spaces: {:?}",
            spec.name,
            spec.description
        );
        check(spec.name, "schema", &spec.schema);
    }
}

/// The two tools that take a normal step list every member of the family with
/// what it is good for, and `get_choice_settings`, which the schema names,
/// gives every setting of each one.
/// The settings are in neither tool's schema.
#[test]
fn the_normal_step_tools_list_every_op_and_the_settings_are_a_call_away() {
    let family = sfmtool_ops::registry::TRACK_NORMAL;
    let ids: Vec<&str> = family.iter().map(|member| member.op.id()).collect();
    for (tool, required) in [
        ("fit_bench_track_normal", true),
        ("refine_all_normals", false),
    ] {
        let spec = tools::catalog()
            .iter()
            .find(|spec| spec.name == tool)
            .expect("advertised");
        let marked = spec.schema["required"]
            .as_array()
            .expect("a list")
            .contains(&json!("normal"));
        assert_eq!(marked, required, "{tool}");
        let normal = &spec.schema["properties"]["normal"];
        let description = normal["description"].as_str().expect("described");
        assert_eq!(
            description.contains("With no normal, masked_plane_normal at its defaults"),
            !required,
            "{tool}: {description}"
        );
        let op = &normal["properties"]["op"];
        assert_eq!(op["enum"], json!(ids), "{tool}");
        let listed = op["description"].as_str().expect("described");
        let params = &normal["properties"]["params"];
        assert!(params["properties"].is_null(), "{tool}: {params}");
        let how = params["description"].as_str().expect("described");
        assert!(how.contains("get_choice_settings"), "{tool}: {how}");
        for member in family {
            let id = member.op.id();
            assert!(listed.contains(member.op.meta().good_for), "{tool}: {id}");
            let reply = crate::mcp::choices::get_choice_settings(tool, "normal", id)
                .unwrap_or_else(|e| panic!("{tool} {id}: {e}"));
            assert_eq!(reply["tool"], tool);
            assert_eq!(reply["path"], "normal.params");
            let given: Vec<&str> = (reply["settings"].as_array().expect("a list").iter())
                .map(|row| row["key"].as_str().expect("a key"))
                .collect();
            let schema = member.op.params_schema();
            let own: Vec<&str> = schema.fields.iter().map(|field| field.name).collect();
            assert!(!own.is_empty(), "{id}");
            assert_eq!(given, own, "{tool} {id}");
        }
    }
}

/// Every registered op has a tool, or is the choice of one: the tool of an op
/// `AppState::start_op` takes is named by its id and gives the op's doc and its
/// settings. Resect Image's is `resect_camera_image`. Six tools have a description
/// written for them, and
/// `refine_all_normals` takes a normal step in place of its op's settings
/// (`specs/ops.md` § "The surfaces").
#[test]
fn every_op_has_a_tool() {
    use sfmtool_ops::registry;
    let tool = |name: &str| {
        let spec = tools::catalog().iter().find(|spec| spec.name == name);
        spec.unwrap_or_else(|| panic!("there is no tool {name}"))
    };
    let own_description = [
        "refine_all_normals",
        "expand_all_track_views",
        "convert_to_patch_surfaces",
        "drop_patch_surfaces",
        "drop_colour_model",
        "fill_surface_gaps",
    ];
    for op in registry::OPS {
        let id = op.id();
        if registry::track_normal_member(id).is_some() {
            let normal = &tool("fit_bench_track_normal").schema["properties"]["normal"];
            let ids = normal["properties"]["op"]["enum"].as_array();
            assert!(ids.expect("a list").contains(&json!(id)), "{id}: {normal}");
            continue;
        }
        // Named and described as the other tools of one camera image are, and no
        // tool has the op's own id.
        if id == "resect_image" {
            assert_eq!(tool("resect_camera_image").kind, ToolKind::Write);
            let arguments = json!({ "reconstruction_label": "run_a", "image_index": 1 });
            let error = tools::parse(id, arguments.as_object()).expect_err("no such tool");
            assert!(error.0.starts_with("There is no tool named"), "{error}");
            continue;
        }
        let spec = tool(id);
        assert_eq!(spec.kind, ToolKind::Write, "{id}");
        assert_eq!(spec.schema["required"], json!(["reconstruction_label"]));
        crate::state::edits::operation_of(*op).unwrap_or_else(|why| panic!("{id}: {why}"));
        if !own_description.contains(&id) {
            assert!(spec.description.starts_with(op.meta().doc), "{id}");
        }
        if id == "refine_all_normals" {
            continue;
        }
        let settings = op.params_schema().to_json_schema("");
        let mut expected = settings["properties"].clone();
        let label = &spec.schema["properties"]["reconstruction_label"];
        expected["reconstruction_label"] = label.clone();
        assert_eq!(spec.schema["properties"], expected, "{id}");
    }
}

/// `expand_all_track_views` advertises its op's params and nothing else
/// beside the node's label: each setting's schema is the one the params'
/// own JSON Schema gives, with its description, default and range, and no
/// setting is required.
#[test]
fn expand_all_track_views_advertises_its_op_s_params() {
    use sfmtool_params::Params;
    let spec = tools::catalog()
        .iter()
        .find(|spec| spec.name == "expand_all_track_views")
        .expect("advertised");
    assert_eq!(spec.schema["required"], json!(["reconstruction_label"]));
    let mut advertised = spec.schema["properties"]
        .as_object()
        .cloned()
        .expect("an object schema");
    assert!(advertised.remove("reconstruction_label").is_some());
    let op = sfmtool_ops::registry::op("expand_all_track_views").expect("registered");
    let params = op.params_schema().to_json_schema("");
    assert_eq!(Value::Object(advertised), params["properties"]);
    assert_eq!(
        params,
        sfmtool_core::bench::ExpandTrackViewsOptions::schema().to_json_schema("")
    );
    for (name, default) in [
        ("min_relative_zncc", 0.7),
        ("min_relative_zncc_long_move", 0.85),
    ] {
        let bar = &spec.schema["properties"]["geometry"]["properties"][name];
        assert_eq!(bar["default"], json!(default), "{bar}");
        assert_eq!(
            (&bar["minimum"], &bar["maximum"]),
            (&json!(0.0), &json!(1.0))
        );
        assert!(bar["description"].is_string(), "{bar}");
    }
}

/// A name `get_choice_settings` knows nothing by is refused by the parse, with
/// the names there are.
#[test]
fn get_choice_settings_refuses_an_unknown_name_with_the_valid_ones() {
    for (tool, setting, choice, named) in [
        (
            "get_point",
            "normal",
            "grown_plane_normal",
            "refine_all_normals",
        ),
        ("refine_all_normals", "step", "grown_plane_normal", "normal"),
        (
            "refine_all_normals",
            "normal",
            "grown_plane",
            "grown_plane_normal",
        ),
        (
            "refine_all_normals",
            "normal.params.fits",
            "grown_plane_normal",
            "resolution",
        ),
        (
            "refine_all_normals",
            "normal.params.start",
            "masked_plane_normal.last",
            "normal.params",
        ),
    ] {
        let arguments = json!({ "tool": tool, "setting": setting, "choice": choice });
        let refusal = tools::parse("get_choice_settings", arguments.as_object())
            .expect_err("there is no such name")
            .to_string();
        assert!(refusal.contains(named), "{refusal}");
    }
}

/// The names are the API, so the vocabulary rule is asserted rather than left
/// to review: no abbreviation, and no bare `camera` or `image` — the two words
/// that each name two things.
#[test]
fn the_wire_vocabulary_holds_across_the_catalog() {
    let mut names: Vec<&str> = Vec::new();
    for spec in tools::catalog() {
        names.push(spec.name);
        // A length's unit is whatever the scene defines, so prose calls it
        // scene units and never world units (specs/GLOSSARY.md, "world-space
        // unit").
        let text = format!("{} {}", spec.description, spec.schema).to_lowercase();
        assert!(
            !text.contains("world units") && !text.contains("world unit "),
            "{}: says world units where the glossary's word is scene units",
            spec.name
        );
        let properties = spec.schema["properties"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        for property in properties.keys() {
            assert!(
                !property.contains("recon_") && property != "recon",
                "{}: {property:?} abbreviates reconstruction",
                spec.name
            );
            assert!(
                property != "camera" && property != "image",
                "{}: {property:?} is a word that names two things",
                spec.name
            );
            // Off a camera, a bare `model` could be any model; the wire says
            // which (specs/GLOSSARY.md, `camera_model`).
            assert!(
                property != "model",
                "{}: a camera model argument is camera_model",
                spec.name
            );
            // A panel argument carries a *name*, so it says so — the same rule
            // that makes the reconstruction argument `reconstruction_label`.
            assert!(
                property != "panel",
                "{}: a panel argument carries a name, so it is panel_name",
                spec.name
            );
        }
        // An argument that carries a unit names its quantity and then the
        // unit, `<quantity>_<unit>` (`yaw_deg`, `radius_px`,
        // `fov_short_axis_deg`), so a unit is never an argument's whole name,
        // at the top level or in a nested object.
        let mut every_argument = Vec::new();
        argument_names(&spec.schema, &mut every_argument);
        for argument in &every_argument {
            assert!(
                !BARE_UNIT_NAMES.contains(&argument.as_str()),
                "{}: {argument:?} is a bare unit; name the quantity, as `angle_deg`",
                spec.name
            );
            // A quaternion has two names: `quaternion_wxyz` for a
            // world-to-camera pose rotation, as the .sfmr stores one, and
            // `rotation_wxyz` for the rotation of a named transform
            // (specs/GLOSSARY.md, `quaternion_wxyz`).
            assert!(
                !argument.ends_with("_wxyz")
                    || argument == "quaternion_wxyz"
                    || argument == "rotation_wxyz",
                "{}: {argument:?} is a quaternion; a pose's is quaternion_wxyz and a \
                 transform's rotation_wxyz",
                spec.name
            );
        }
    }
    assert!(!names.iter().any(|name| name.contains("recon_")));
    let unique: std::collections::BTreeSet<&&str> = names.iter().collect();
    assert_eq!(unique.len(), names.len(), "tool names must be unique");

    // `hud` is the one initialism on the surface, and it is here because it is
    // the GUI's own word for the overlay (specs/gui/viewport-hud.md), which the
    // agent and the human have to be able to say the same way. Asserted by name
    // so a second one cannot arrive quietly.
    let hud_takers: Vec<&str> = tools::catalog()
        .iter()
        .filter(|spec| {
            spec.schema["properties"]
                .as_object()
                .is_some_and(|properties| properties.contains_key("hud"))
        })
        .map(|spec| spec.name)
        .collect();
    assert_eq!(hud_takers, ["screenshot"]);
}

/// The units the catalog's `<quantity>_<unit>` suffixes use (`_deg`, `_px`,
/// `_percent`), their other spellings, and the other units a viewer argument
/// could carry. None of them is an argument's whole name. The singular `pixel`
/// is left out on purpose: it names a position in an image, a thing rather
/// than a unit, and it is the argument `set_image_detail_view` and the bench
/// tools take.
const BARE_UNIT_NAMES: &[&str] = &[
    "deg",
    "degree",
    "degrees",
    "rad",
    "radian",
    "radians",
    "px",
    "pixels",
    "percent",
    "pct",
    "m",
    "meter",
    "meters",
    "metre",
    "metres",
    "s",
    "sec",
    "second",
    "seconds",
    "ms",
    "milliseconds",
    "units",
    "scene_units",
];

/// Every argument name in `schema`: its own properties, and those of every
/// object nested in them, in an array's items or in a shared definition.
fn argument_names(schema: &Value, out: &mut Vec<String>) {
    if let Some(properties) = schema.get("properties").and_then(Value::as_object) {
        for (name, nested) in properties {
            out.push(name.clone());
            argument_names(nested, out);
        }
    }
    if let Some(items) = schema.get("items") {
        argument_names(items, out);
    }
    for shared in schema["$defs"].as_object().into_iter().flatten() {
        argument_names(shared.1, out);
    }
    for key in ["oneOf", "anyOf", "allOf"] {
        if let Some(branches) = schema.get(key).and_then(Value::as_array) {
            for branch in branches {
                argument_names(branch, out);
            }
        }
    }
}

/// The wire names retired by a clean break are refused rather than kept as
/// aliases: `set_solo` is now `solo_reconstruction`, `set_bench_track_verdict`
/// is split into `set_bench_observation_verdict`, `pin_bench_observations` and
/// `unpin_bench_observations`, `get_background_task` and
/// `cancel_background_task` are now `get_background_tasks` and
/// `cancel_background_tasks`, and the spins' `degrees` is now `angle_deg`.
#[test]
fn the_retired_wire_names_are_refused() {
    for retired in [
        "set_solo",
        "set_bench_track_verdict",
        "get_background_task",
        "cancel_background_task",
    ] {
        assert!(
            tools::catalog().iter().all(|spec| spec.name != retired),
            "{retired} is still advertised"
        );
        let error = tools::parse(retired, None).expect_err("an unknown tool");
        assert!(error.0.contains(retired), "{error}");
    }

    for (name, mut arguments) in [
        (
            "spin_bench_patch",
            json!({ "reconstruction_label": "alpha", "degrees": 12.5 }),
        ),
        (
            "spin_bench_shape",
            json!({ "reconstruction_label": "alpha", "observation": 0, "degrees": 12.5 }),
        ),
    ] {
        let error = tools::parse(name, arguments.as_object()).expect_err("rejected");
        assert!(
            error
                .0
                .starts_with(&format!("{name} has no argument \"degrees\" — ")),
            "{name}: {error}"
        );
        // The same call with the quantity named parses.
        let map = arguments.as_object_mut().expect("an object");
        let angle = map.remove("degrees").expect("a degrees argument");
        map.insert("angle_deg".into(), angle);
        tools::parse(name, Some(map)).expect("angle_deg is the argument");
    }

    // A renamed panel's old wire name is an unknown panel, and the refusal
    // lists the new one.
    for (retired, current) in [
        ("background_task", "background_tasks"),
        ("measurement_view", "annotation_view"),
    ] {
        let arguments = json!({ "panel_name": retired });
        let error =
            tools::parse("show_panel", arguments.as_object()).expect_err("an unknown panel");
        assert!(error.0.contains(&format!("\"{retired}\"")), "{error}");
        assert!(error.0.contains(current), "{error}");
    }
}

/// The tool that hands back a picture advertises what it can photograph.
#[test]
fn screenshot_advertises_the_panel_the_hud_and_the_size() {
    let catalog = tools::catalog();
    let spec = catalog
        .iter()
        .find(|spec| spec.name == "screenshot")
        .expect("the tool is in the catalog");
    let properties = spec.schema["properties"]
        .as_object()
        .expect("an object schema");
    let mut keys: Vec<&str> = properties.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["crop_px", "hud", "max_dimension", "panel_name", "widgets"]
    );
    // The panel names are the layout file's, so there is no second spelling of
    // them anywhere.
    assert_eq!(
        properties["panel_name"]["enum"],
        json!(Tab::ALL.map(|tab| tab.wire_name()))
    );
}

/// The one tool that cannot answer in the frame it arrives in says so, rather
/// than returning an empty or stale picture.
#[test]
fn screenshot_defers_to_the_frame() {
    let (mut state, mut viewer) = two_reconstructions();
    match apply(&mut state, &mut viewer, screenshot(None, true, None)) {
        Outcome::Deferred(super::super::Deferred::Screenshot { caption, .. }) => {
            // The caption is built here, while the state is still borrowed, so
            // the picture and the description of it are of the same instant.
            assert!(caption.contains("alpha"), "{caption}");
            assert!(caption.contains("beta"), "{caption}");
        }
        _ => panic!("screenshot must defer"),
    }
}

#[test]
fn only_the_reads_are_annotated_read_only() {
    let catalog = tools::catalog();
    let reads: Vec<&str> = catalog
        .iter()
        .filter(|spec| spec.kind == ToolKind::Read)
        .map(|spec| spec.name)
        .collect();
    assert_eq!(
        reads,
        [
            "get_scene",
            "get_reconstruction_history",
            "list_camera_images",
            "list_camera_image_candidates",
            "get_camera_image",
            "get_camera_intrinsics",
            "get_intrinsic_adjustments",
            "get_colour_model",
            "get_colour_records",
            "get_colour_residuals",
            "get_point",
            "find_points",
            "get_point_reference_pixel",
            "get_measurement_scale",
            "list_annotations",
            "get_annotation",
            "get_distance_endpoint_views",
            "get_annotation_auto_commit",
            "get_op_values",
            "get_fill_surface_gaps_report",
            "get_choice_settings",
            "get_bench",
            "get_bench_track",
            "get_image_detail_display",
            "get_image_detail_view",
            "get_viewer_3d_display",
            "get_track_table_query",
            "get_window_layout",
            "get_action_log",
            "get_timing_detail",
            "get_background_tasks",
            "screenshot",
            "get_widgets",
        ]
    );
    // Thirty-two JSON reads, the one read that hands back a picture,
    // one hundred and one writes, six input tools, the two that write a file, the one
    // that closes reconstructions and the one that quits.
    assert_eq!(catalog.len(), 144, "the catalog has grown or shrunk");
    assert_eq!(
        catalog
            .iter()
            .filter(|spec| spec.kind == ToolKind::Write)
            .count(),
        101
    );
    // Two tools can overwrite a file by name, six can press what a person can
    // press, File ▸ Save included, one ends the viewer and one unloads
    // reconstructions, each losing what is not on disk when forced; those ten
    // are the ones annotated destructive.
    let saves: Vec<&str> = catalog
        .iter()
        .filter(|spec| spec.kind == ToolKind::Save)
        .map(|spec| spec.name)
        .collect();
    assert_eq!(saves, ["save_reconstruction", "save_point_patch"]);
    let inputs: Vec<&str> = catalog
        .iter()
        .filter(|spec| spec.kind == ToolKind::Input)
        .map(|spec| spec.name)
        .collect();
    assert_eq!(
        inputs,
        ["click", "hover", "drag", "scroll", "press_key", "type_text"]
    );
    let quits: Vec<&str> = catalog
        .iter()
        .filter(|spec| spec.kind == ToolKind::Quit)
        .map(|spec| spec.name)
        .collect();
    assert_eq!(quits, ["quit"]);
    let closes: Vec<&str> = catalog
        .iter()
        .filter(|spec| spec.kind == ToolKind::Close)
        .map(|spec| spec.name)
        .collect();
    assert_eq!(closes, ["close_reconstruction"]);
    // And the annotation a client reads says the same.
    let destructive: Vec<&str> = catalog
        .iter()
        .filter(|spec| {
            let advertised = serde_json::to_value(super::super::server::advertise(spec))
                .expect("an advertised tool serializes");
            advertised["annotations"]["destructiveHint"] == json!(true)
        })
        .map(|spec| spec.name)
        .collect();
    assert_eq!(
        destructive,
        [
            "close_reconstruction",
            "save_reconstruction",
            "save_point_patch",
            "quit",
            "click",
            "hover",
            "drag",
            "scroll",
            "press_key",
            "type_text",
        ]
    );
}

/// The spec's prose carries counts the code owns, and a count written out in
/// words is the first thing to go stale: the panel list said eight while the
/// viewer had ten for two releases, and the tool count has been three
/// different numbers. So the sentences that carry one are read back here,
/// against the catalog and the tab list themselves.
#[test]
fn the_spec_s_counts_are_the_catalog_s_and_the_panels() {
    let spec = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs/gui/mcp-server.md"),
    )
    .expect("specs/gui/mcp-server.md is in the repo beside the crate");
    let prose = spec.to_lowercase();
    let catalog = tools::catalog();

    let total = format!("{} tools", spelled(catalog.len()));
    assert!(
        prose.contains(&total),
        "the spec never says {total:?}: § \"The tool surface\" and § \"Testing\" carry the count"
    );
    let reads = catalog
        .iter()
        .filter(|spec| spec.kind == ToolKind::Read)
        .count();
    let reads_sentence = format!("{} of them reads", spelled(reads));
    assert!(
        prose.contains(&reads_sentence),
        "the spec never says {reads_sentence:?}"
    );
    // § "The tool surface" gives the write count twice -- in the sentence that
    // opens the section and again in the one about the annotations -- and the
    // two had drifted apart, forty-seven against forty-four. Both sentences
    // wrap, so they are looked for in a copy with the line breaks taken out;
    // the assertions above match inside one line and use `prose` as it is.
    let unwrapped = prose.split_whitespace().collect::<Vec<_>>().join(" ");
    let writes = catalog
        .iter()
        .filter(|spec| spec.kind == ToolKind::Write)
        .count();
    let inputs = catalog
        .iter()
        .filter(|spec| spec.kind == ToolKind::Input)
        .count();
    let saves = catalog
        .iter()
        .filter(|spec| spec.kind == ToolKind::Save)
        .count();
    for sentence in [
        format!(
            "{} write, {} send input, {} write a file each, one closes reconstructions, \
             and one quits the viewer",
            spelled(writes),
            spelled(inputs),
            spelled(saves)
        ),
        format!("the {} writes `destructivehint: false`", spelled(writes)),
    ] {
        assert!(
            unwrapped.contains(&sentence),
            "the spec never says {sentence:?}: § \"The tool surface\" carries the count twice"
        );
    }

    // The bench family says its own size three times -- once in the heading
    // sentence and twice in the back-references that split it -- and the three
    // have to be one number. They were "twenty-three" and "the twenty-two".
    // `create_track_at_pixel` and `find_nearby_tracks` are of the family
    // without the word: what they produce is points, and the bench is where
    // the tracks wait on them.
    let bench = catalog
        .iter()
        .filter(|spec| {
            spec.name.contains("bench")
                || spec.name == "create_track_at_pixel"
                || spec.name == "find_nearby_tracks"
        })
        .count();
    let family = format!("{} tools that read and work the", spelled(bench));
    assert!(
        prose.contains(&family),
        "the spec never says {family:?}: § \"The bench family\" carries the count"
    );
    let back = format!("of the {}", spelled(bench));
    assert_eq!(
        prose.matches(&back).count(),
        2,
        "the two sentences that split the bench family should both say {back:?}"
    );

    let panels = format!(
        "the {} names are the layout file's",
        spelled(Tab::ALL.len())
    );
    assert!(prose.contains(&panels), "the spec never says {panels:?}");
    for tab in Tab::ALL {
        let name = format!("`{}`", tab.wire_name());
        assert!(
            spec.contains(&name),
            "{name} is a panel on the wire and is in no sentence of the spec"
        );
    }
}

/// § "The tool surface"'s tables name every tool the catalog does, and no
/// others, each under its own category's heading, the headings in the order
/// the categories are listed.
///
/// Those tables are the first thing anyone writing a client reads, so a name
/// in them that is not on the wire is worse than no table at all:
/// `cancel_background` sat there while the wire had always said
/// `cancel_background_task`, and nothing said so. The counts beside them are
/// read back in the test above; this reads back the names, which is the part a
/// client actually calls, and the category each is listed under.
///
/// Only the names. What each row *says* a tool does is prose, and prose is what
/// review is for.
#[test]
fn the_spec_s_tool_tables_name_the_catalog_by_category() {
    let spec = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs/gui/mcp-server.md"),
    )
    .expect("specs/gui/mcp-server.md is in the repo beside the crate")
    // A Windows checkout with core.autocrlf has the spec in CRLF, and the
    // headings are found by the line breaks around them.
    .replace("\r\n", "\n");
    const HEADER: &str = "| Tool | Kind | What it does |";
    assert_eq!(
        spec.matches(HEADER).count(),
        ToolCategory::ALL.len(),
        "§ \"The tool surface\" has one table per category"
    );

    let mut rest = spec.as_str();
    for category in ToolCategory::ALL {
        // Each table follows its category's title, alone on a line in bold.
        let heading = format!("\n**{}**\n", category.title());
        let (_, after) = rest.split_once(&heading).unwrap_or_else(|| {
            panic!("no {heading:?} after the previous category's table, in the listed order")
        });
        let (between, body) = after
            .split_once(HEADER)
            .expect("each category heading is followed by its table");
        assert!(
            !between.contains("\n**"),
            "{heading:?} is not right before its table"
        );

        // The table runs from its header row to the first line that is not a
        // row. One row can name two tools (`undo` / `redo` share a line), so
        // every backticked word in the first cell counts.
        let mut tabled: Vec<&str> = Vec::new();
        let mut end = body.len();
        for (offset, line) in line_offsets(body) {
            let Some(first_cell) = line
                .strip_prefix("| ")
                .and_then(|row| row.split('|').next())
            else {
                // The rest of the header line and the `|---|` rule come first
                // and name nothing; the blank line after the last row ends the
                // table.
                if tabled.is_empty() {
                    continue;
                }
                end = offset;
                break;
            };
            tabled.extend(first_cell.split('`').skip(1).step_by(2));
        }
        rest = &body[end..];

        tabled.sort_unstable();
        tabled.dedup();
        let mut catalogued: Vec<&str> = tools::catalog()
            .iter()
            .filter(|spec| spec.category == category)
            .map(|spec| spec.name)
            .collect();
        catalogued.sort_unstable();

        let missing: Vec<&&str> = catalogued.iter().filter(|n| !tabled.contains(n)).collect();
        let extra: Vec<&&str> = tabled.iter().filter(|n| !catalogued.contains(n)).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "§ \"The tool surface\"'s {heading:?} table is not that category of the catalog: \
             missing {missing:?}, listing {extra:?} which no tool of the category is called"
        );
    }
}

/// Each line of `text` with the byte offset it starts at.
fn line_offsets(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.split_inclusive('\n').scan(0, |offset, line| {
        let start = *offset;
        *offset += line.len();
        Some((start, line.trim_end_matches(['\r', '\n'])))
    })
}

/// The catalog lists its tools grouped by category, the groups in the order
/// [`ToolCategory::ALL`] gives, and every category has a tool and a title of
/// its own.
///
/// A category is a required field of every [`tools::ToolSpec`], so a tool
/// without one does not compile; this checks what the compiler cannot: that
/// `ALL` is the declared order the wire is sorted by, and that no heading
/// would stand over an empty group or repeat another's words.
#[test]
fn the_catalog_lists_its_tools_by_category_in_the_listed_order() {
    assert!(
        ToolCategory::ALL.windows(2).all(|pair| pair[0] < pair[1]),
        "ToolCategory::ALL is not in the order the categories are declared, which is the \
         order the wire is sorted by"
    );
    let position = |category: ToolCategory| {
        ToolCategory::ALL
            .iter()
            .position(|listed| *listed == category)
            .unwrap_or_else(|| panic!("{category:?} is missing from ToolCategory::ALL"))
    };

    let catalog = tools::catalog();
    for pair in catalog.windows(2) {
        assert!(
            position(pair[0].category) <= position(pair[1].category),
            "{} ({}) is listed after {} ({}): the catalog is not grouped by category",
            pair[1].name,
            pair[1].category.title(),
            pair[0].name,
            pair[0].category.title(),
        );
    }
    for category in ToolCategory::ALL {
        assert!(
            catalog.iter().any(|spec| spec.category == category),
            "no tool is in {category:?}, so its heading would list nothing"
        );
    }

    let mut titles: Vec<&str> = ToolCategory::ALL.iter().map(|c| c.title()).collect();
    titles.sort_unstable();
    titles.dedup();
    assert_eq!(
        titles.len(),
        ToolCategory::ALL.len(),
        "two categories share a title"
    );
}

/// A small number as the spec's prose spells it: `54` is `fifty-four`.
fn spelled(n: usize) -> String {
    const UNITS: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    match n {
        0..=19 => UNITS[n].to_string(),
        20..=99 if n.is_multiple_of(10) => TENS[n / 10].to_string(),
        20..=99 => format!("{}-{}", TENS[n / 10], UNITS[n % 10]),
        100 => "one hundred".to_string(),
        101..=199 => format!("one hundred and {}", spelled(n - 100)),
        _ => panic!("no word for {n}: the spec would not spell it out either"),
    }
}

/// The two halves of the layout surface advertise the document they share.
#[test]
fn set_window_layout_advertises_the_document() {
    let catalog = tools::catalog();
    let spec = catalog
        .iter()
        .find(|spec| spec.name == "set_window_layout")
        .expect("the tool is in the catalog");
    let properties = spec.schema["properties"]
        .as_object()
        .expect("an object schema");
    let mut keys: Vec<&str> = properties.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["layout", "sfm_explorer_layout", "window"]);

    let mut window_keys: Vec<&str> = properties["window"]["properties"]
        .as_object()
        .expect("the window section has a schema")
        .keys()
        .map(String::as_str)
        .collect();
    window_keys.sort_unstable();
    let mut parsed = crate::window::WINDOW_KEYS;
    parsed.sort_unstable();
    assert_eq!(window_keys, parsed);
}

/// Every description text in `value`, at any depth of a schema.
fn schema_descriptions(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, inner) in map {
                match (key.as_str(), inner) {
                    ("description", Value::String(text)) => out.push(text.clone()),
                    _ => schema_descriptions(inner, out),
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|item| schema_descriptions(item, out)),
        _ => {}
    }
}

/// An edit that gives the node a whole new base first folds the pending point
/// edits in, which closes up a deleted point's slot, so a description that
/// says the edit keeps every index also says when it does not. A description
/// without the exception sends an agent off with point indexes read before a
/// `delete_point`. Spec audit of 2026-10-06.
#[test]
fn no_description_promises_indexes_stay_without_the_pending_fold() {
    for spec in tools::catalog() {
        let text = spec.description;
        let promises = [
            "renumbers nothing",
            "nothing is renumbered",
            "still means what it meant",
        ]
        .iter()
        .any(|phrase| text.contains(phrase));
        if promises {
            assert!(
                text.contains("unless a point edit is pending"),
                "{} keeps every index without naming the pending point edits: {text}",
                spec.name
            );
        }
    }
}

/// `delete_camera_image` renumbers the bench's observations with the image
/// set, so no tool tells an agent that an observation's position is never
/// renumbered, and the delete's own description says what it does to the
/// bench. Bug bash of PR #672.
#[test]
fn no_description_promises_observations_are_never_renumbered() {
    for spec in tools::catalog() {
        let mut texts = vec![spec.description.to_string()];
        schema_descriptions(&spec.schema, &mut texts);
        for text in texts {
            assert!(
                !text.contains("never renumbered") && !text.contains("life of the track"),
                "{} says observations are never renumbered: {text}",
                spec.name
            );
        }
    }
    let delete = tools::catalog()
        .iter()
        .find(|spec| spec.name == "delete_camera_image")
        .expect("delete_camera_image is in the catalog");
    assert!(
        delete.description.contains("bench"),
        "delete_camera_image says nothing about the bench: {}",
        delete.description
    );
}
