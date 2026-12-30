// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use ToolKind::{Close, Quit, Write};

pub(super) fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "open_reconstruction",
            description: "Load an .sfmr file into the scene as a new reconstruction, and select \
                          it. Opening a path that is already open adds a second node for it, \
                          with a history of its own; `already_open` says whether that happened. \
                          The open is a background task: it reads the file, builds every \
                          thumbnail the file does not carry (from each image's .sift, else its \
                          photograph) and renders every patch bitmap it does not carry, for \
                          display only. One that finishes within 200 ms replies with the \
                          reconstruction; one still going replies with running: true and an \
                          operation_id to poll with get_background_tasks, and the node appears \
                          when it lands. The open runs from the fast queue, so it waits while \
                          the fast queue runs another task (a handle given while it waits \
                          carries waiting: true) and runs at once beside a slow task such as \
                          a bundle adjustment. \
                          Read the returned `label` back rather than assuming it: a colliding \
                          file stem is disambiguated as \"name (2)\".",
            kind: Write,
            category: ToolCategory::FilesAndVersions,
            schema: object(
                &[],
                &[(
                    "path",
                    json!({
                        "type": "string",
                        "description": "Path to an .sfmr file, as the viewer's process can see it.",
                    }),
                )],
            ),
            examples: vec![
                example(
                    "Open the Getting Started solve, by a path from where the viewer was started",
                    json!({ "path": "sfmr/20261115-00-solve-dino_dog_toy_1-85.sfmr" }),
                ),
            ],
        },
        ToolSpec {
            name: "close_reconstruction",
            description: "Unload one reconstruction, or all of them. This removes it from the \
                          viewer; it does not delete or modify any file. Refused when a \
                          reconstruction being closed has changes that are not on disk, naming \
                          them, where the window's Close would ask whether to save: once closed, \
                          no undo brings those changes back.",
            kind: Close,
            category: ToolCategory::FilesAndVersions,
            schema: json!({
                "type": "object",
                "description":
                    "Name one reconstruction to close, or pass all: true to clear the scene.",
                "properties": {
                    "reconstruction_label": {
                        "type": "string",
                        "description": "The reconstruction to close.",
                    },
                    "all": {
                        "type": "boolean",
                        "description": "Close every loaded reconstruction.",
                    },
                    "force_close_no_confirmation_no_save": {
                        "type": "boolean",
                        "description":
                            "Close even when a reconstruction being closed has changes that \
                             are not on disk, losing them, with no prompt. Default false. Long \
                             on purpose, so it is not set by accident.",
                    },
                },
                "additionalProperties": false,
            }),
            examples: vec![
                example(
                    "Close the reconstruction, which is refused while it has unsaved changes",
                    json!({ "reconstruction_label": DINO }),
                ),
                example("Close every reconstruction", json!({ "all": true })),
                example(
                    "Close the reconstruction and lose its unsaved changes",
                    json!({
                        "reconstruction_label": DINO,
                        "force_close_no_confirmation_no_save": true,
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "select_reconstruction",
            description: "Make one reconstruction the one the file- and sequence-shaped panels \
                          follow. Selections belonging to other reconstructions are dropped, \
                          which is the invariant that stops two panels showing two different \
                          files' selections.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[],
                &[(
                    "reconstruction_label",
                    json!({ "type": "string", "description": "The reconstruction to select." }),
                )],
            ),
            examples: vec![
                example("Select the reconstruction", json!({ "reconstruction_label": DINO })),
            ],
        },
        ToolSpec {
            name: "select_camera_image",
            description: "Select a camera image — and with it the intrinsics record it was shot \
                          through, and the reconstruction that owns it. The selected image's \
                          frustum is drawn in cyan, so this is visible in a screenshot.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[("reconstruction_label", reconstruction_label_schema())],
                &[("camera_image", camera_image_schema())],
            ),
            examples: vec![
                example(
                    "Select camera image 2, `images/dino_dog_toy_03.jpg`, by its index",
                    json!({ "reconstruction_label": DINO, "camera_image": 2 }),
                ),
                example(
                    "Select the same camera image by its name, in the selected reconstruction",
                    json!({ "camera_image": "images/dino_dog_toy_03.jpg" }),
                ),
            ],
        },
        ToolSpec {
            name: "select_camera_intrinsics",
            description: "Select a camera intrinsics record. Clears the selected camera image \
                          unless that image uses these intrinsics.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[("reconstruction_label", reconstruction_label_schema())],
                &[(
                    "camera_intrinsics_index",
                    json!({
                        "type": "integer",
                        "minimum": 0,
                        "description": "Index of the intrinsics record to select.",
                    }),
                )],
            ),
            examples: vec![
                example(
                    "Select camera intrinsics record 0, the solve's one lens",
                    json!({ "reconstruction_label": DINO, "camera_intrinsics_index": 0 }),
                ),
            ],
        },
        ToolSpec {
            name: "select_point",
            description: "Select a 3D point, and with it the reconstruction that owns it. A \
                          qualified pt3d_<hash>_<index> id names its own reconstruction, so this \
                          can move the selection to a different one. The selected point's track \
                          rays are drawn in orange. A point other than the focused bench item's \
                          origin unfocuses that item (no version); bench calls can name their \
                          track instead.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(&[], &[("point", point_schema())]),
            examples: vec![
                example(
                    "Select the point at index 42 of the selected reconstruction",
                    json!({ "point": 42 }),
                ),
            ],
        },
        ToolSpec {
            name: "select_measurement",
            description: "Select a measurement, and with it the reconstruction that holds it, as \
                          a click on its Scene tree row does: nothing else is selected and the \
                          views do not move. A measurement is an annotation of the kind \
                          distance, and one annotation is selected at a time, so it replaces \
                          a selected annotation of either kind, and the vertex selected in \
                          that. A focused annotation item that did not come from this \
                          measurement is unfocused. Naming a vertex, one of the \
                          distance's two endpoints, does what a click on its block in \
                          Annotation View does: it selects the measurement, then the \
                          endpoint's camera image, and Image Detail pans (never zooms) to \
                          show the endpoint's pixel when its view does not; the selected \
                          point is left alone. While the item that came from this measurement \
                          is focused, the vertex selected is the item's. Answers the \
                          selection block of get_scene, in which annotation names the \
                          measurement, its annotation_index the measurement_index passed \
                          here, and vertex the endpoint. select_annotation selects an edge.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    ("measurement_kind", measurement_kind_schema()),
                    (
                        "vertex",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Also select this endpoint: 0 is endpoint a, 1 \
                                            endpoint b.",
                        }),
                    ),
                ],
                &[("measurement_index", measurement_index_schema())],
            ),
            examples: vec![
                example(
                    "Select distance measurement 0",
                    json!({ "reconstruction_label": DINO, "measurement_index": 0 }),
                ),
                example(
                    "Select endpoint A of distance measurement 0, which also selects the camera image it is in",
                    json!({ "reconstruction_label": DINO, "measurement_index": 0, "vertex": 0 }),
                ),
            ],
        },
        ToolSpec {
            name: "select_annotation",
            description: "Select a stored annotation of the kind edge, and with it the \
                          reconstruction that holds \
                          it, as a click on its Scene tree row does: nothing else is selected \
                          and the views do not move. One annotation is selected at a time, so \
                          it replaces a selected annotation of either kind, and the vertex \
                          selected in that. A focused annotation item that did not come from \
                          this annotation is unfocused. Naming a vertex does what a click on \
                          its row in Annotation View does: it selects the annotation, then the \
                          vertex's camera image, and Image Detail pans (never zooms) to show \
                          the vertex's pixel when its view does not. While the item that came \
                          from this annotation is focused, the vertex selected is the item's \
                          at that index. Answers the selection block of get_scene, in which \
                          annotation and vertex name what is selected. select_measurement \
                          selects a distance, the annotation that states a length. This selects one of the \
                          reconstruction's stored annotations, not an annotation of a tool in \
                          tools/list.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    ("annotation_kind", annotation_kind_schema()),
                    (
                        "vertex",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description": "Also select this vertex of the edge, by its index \
                                            from 0, as get_annotation lists the vertices.",
                        }),
                    ),
                ],
                &[("annotation_index", annotation_index_schema())],
            ),
            examples: vec![
                example(
                    "Select stored edge 0",
                    json!({ "reconstruction_label": DINO, "annotation_index": 0 }),
                ),
                example(
                    "Select vertex 1 of stored edge 0, which also selects the camera image it is in",
                    json!({ "reconstruction_label": DINO, "annotation_index": 0, "vertex": 1 }),
                ),
            ],
        },
        ToolSpec {
            name: "clear_selection",
            description: "Drop the selection, wholly or one kind of it. Selection is visible — a \
                          selected image tints its frustum, a selected point draws its track — so \
                          this is how to get a clean render before a screenshot. Clearing just \
                          the camera image keeps its intrinsics selected: dismissing a photograph \
                          says nothing about the lens.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[(
                    "scope",
                    json!({
                        "type": "string",
                        "enum": ["all", "camera_image", "camera_intrinsics", "point"],
                        "description": "How much to clear. Defaults to all.",
                    }),
                )],
                &[],
            ),
            examples: vec![
                example("Clear the whole selection", json!({})),
                example("Clear only the selected point", json!({ "scope": "point" })),
                example(
                    "Clear the selected camera image, keeping its intrinsics selected",
                    json!({ "scope": "camera_image" }),
                ),
            ],
        },
        ToolSpec {
            name: "set_reconstruction_display",
            description: "Change how one reconstruction is drawn: its master eye, whether pointer \
                          picks reach it, the per-group eyes, its point style and its comparison \
                          tint. Every field is optional and every omitted one is left alone. \
                          None of this touches the reconstruction's data.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[
                    ("visible", flag("Master eye. Off draws nothing of it.")),
                    (
                        "interactive",
                        flag(
                            "Whether pointer hover and click-pick in the 3D viewport reach this \
                             reconstruction. Off is display-only: it still renders and occludes.",
                        ),
                    ),
                    (
                        "show_points",
                        flag("Group eye: the 3D points, in whichever point_style they are drawn."),
                    ),
                    (
                        "point_style",
                        json!({
                            "type": "string",
                            "enum": ["dots", "squares", "patches"],
                            "description":
                                "How the points are drawn: dots draws every point as a dot; \
                                 squares draws each point that has a patch as its flat, \
                                 textured square and the rest as dots; patches draws them as \
                                 squares too, except that a measured patch surface is drawn as \
                                 that surface. Settable on a reconstruction with no patch data, \
                                 where squares and patches draw every point as a dot. A file \
                                 with patch data opens as patches, any other as dots.",
                        }),
                    ),
                    (
                        "show_camera_images",
                        flag("Group eye: the camera frustums and image quads."),
                    ),
                    (
                        "show_points_at_infinity",
                        flag("Sub-toggle of show_points: the w = 0 directions."),
                    ),
                    (
                        "tint",
                        json!({
                            "type": ["string", "null"],
                            "enum": tint_names_with_null(),
                            "description":
                                "A comparison tint mixed into everything this reconstruction \
                                 draws, from a fixed colour-blind-safe palette, or null for its \
                                 own colours.",
                        }),
                    ),
                ],
                &[(
                    "reconstruction_label",
                    json!({ "type": "string", "description": "The reconstruction to restyle." }),
                )],
            ),
            examples: vec![
                example(
                    "Draw the points as patches",
                    json!({ "reconstruction_label": DINO, "point_style": "patches" }),
                ),
                example(
                    "Hide the camera frustums and tint the reconstruction sky blue",
                    json!({ "reconstruction_label": DINO, "show_camera_images": false, "tint": "Sky Blue" }),
                ),
            ],
        },
        ToolSpec {
            name: "set_reconstruction_transform",
            description: "Set the display transform one reconstruction is drawn under: the \
                          similarity from its own coordinates into the shared world, as \
                          get_scene reports it in transform. The identity returns it to its own \
                          frame, which is the Scene panel's Reset Transform. One version of the \
                          reconstruction whose data is untouched, so the reconstruction does not \
                          go dirty and undo steps back out of it; nothing reaches a file until \
                          bake_reconstruction_transform writes the transform into the data and a \
                          save writes that.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "transform",
                        json!({
                            "type": "object",
                            "description":
                                "The similarity p' = scale * (rotation p) + translation, from \
                                 the reconstruction's own coordinates into the world.",
                            "properties": {
                                "rotation_wxyz": {
                                    "type": "array",
                                    "items": { "type": "number" },
                                    "minItems": 4,
                                    "maxItems": 4,
                                    "description": "The rotation, WXYZ. Normalised on arrival.",
                                },
                                "translation": vec3_schema("The translation, in scene units."),
                                "scale": {
                                    "type": "number",
                                    "exclusiveMinimum": 0,
                                    "description": "The uniform scale.",
                                },
                            },
                            "required": ["rotation_wxyz", "translation", "scale"],
                            "additionalProperties": false,
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Return the display transform to the identity",
                    json!({
                        "reconstruction_label": DINO,
                        "transform": {
                            "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                            "translation": [0.0, 0.0, 0.0],
                            "scale": 1.0,
                        },
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "set_reconstruction_transform_from_patch",
            description: "Set one reconstruction's display transform from the focused item's \
                          patch on its bench, in one of the four ways the 3D viewport's patch menu offers: \
                          set_to_origin draws the scene in the patch's coordinate system (centre at the \
                          origin, u on +X, normal on +Z); align_normal_to_z tips the scene about \
                          the patch's centre until its normal is +Z; translate_to_origin moves the \
                          patch's centre to the origin; translate_to_xy_plane moves the scene \
                          along Z alone so the patch's centre sits at z = 0. Each composes onto \
                          the transform the reconstruction already carries and keeps its scale. \
                          One version, like set_reconstruction_transform. Refused when no item on \
                          the bench is focused, the focused item is a cluster, the track has no \
                          patch frame, or the track is at infinity.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "mode",
                        json!({
                            "type": "string",
                            "enum": crate::display_transform::PatchReframe::ALL
                                .map(|mode| mode.wire_name()),
                            "description": "Which of the four, as the menu labels them, \
                                            snake-cased.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Tip the scene about the focused track's patch until its normal points along +Z",
                    json!({ "reconstruction_label": DINO, "mode": "align_normal_to_z" }),
                ),
            ],
        },
        ToolSpec {
            name: "bake_reconstruction_transform",
            description: "Write one reconstruction's display transform into its points, camera \
                          poses and bench, and return it to its own frame, as one version. The \
                          picture does not move: what changes is which side of the display the \
                          numbers live on, so a save_reconstruction afterwards carries the new \
                          frame. A bulk edit that renumbers nothing unless a point edit is \
                          pending, in which case the deleted slots close up first, as \
                          delete_point describes, and undo puts both the data \
                          and the transform back. Refused on a reconstruction whose transform is \
                          the identity.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example(
                    "Write the display transform into the reconstruction, as one version",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "scale_reconstruction_to_median_measurement",
            description: "Scale one reconstruction to a physical unit by the median of the \
                          factors its stored distance measurements imply, as one version: the \
                          Scale to Median Measurement dialog's Apply. Every coordinate, camera \
                          centre and bench patch frame is multiplied by the factor \
                          get_measurement_scale reports, and world_space_unit becomes the \
                          unit. A bulk edit that renumbers nothing unless a point edit is \
                          pending, in which case the deleted slots close up first, as \
                          delete_point describes; undo puts the data and the bench back. The \
                          display transform and the 3D view's camera are left as they are, so \
                          the reconstruction is drawn the factor times larger from the same \
                          camera; set_view with fit frames it again. Refused, in the words of \
                          the greyed menu entry and Apply button, on a reconstruction with no \
                          stored distance measurement, one none of whose measurements gives a \
                          factor, and while a background task holds it.",
            kind: Write,
            category: ToolCategory::Measurements,
            schema: object(
                &[("unit", scale_unit_schema())],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Scale the reconstruction to centimetres by its distance measurements",
                    json!({ "reconstruction_label": DINO, "unit": "cm" }),
                ),
            ],
        },
        ToolSpec {
            name: "solo_reconstruction",
            description: "Draw only one reconstruction, or end the solo. At most one is soloed at \
                          a time and soloing a second moves the solo. Solo is independent of \
                          selection and never writes the per-reconstruction eyes, so ending it \
                          restores exactly the visibility that was set by hand.",
            kind: Write,
            category: ToolCategory::SceneAndSelection,
            schema: object(
                &[(
                    "reconstruction_label",
                    json!({
                        "type": ["string", "null"],
                        "description":
                            "The reconstruction to draw alone, or null to end the solo.",
                    }),
                )],
                &[],
            ),
            examples: vec![
                example("Draw only this reconstruction", json!({ "reconstruction_label": DINO })),
                example("End the solo", json!({ "reconstruction_label": null })),
            ],
        },
        ToolSpec {
            name: "set_image_detail_display",
            description: "Change what the Image Detail panel draws over its photograph. Every \
                          field is optional at either level and every omitted one is left alone; \
                          the reply is the whole document, as get_image_detail_display returns \
                          it. The panel does not have to be open — this is what it will show when \
                          show_panel opens it — and nothing here selects an image: \
                          select_camera_image chooses the photograph the overlay is drawn on. An \
                          unknown overlay_mode or intrinsics field, an off-ladder \
                          distortion_scale or grid_cols, a max_features below 1 and a \
                          feature_size_px whose min exceeds its max are refused whole, leaving \
                          the call's other fields unapplied.",
            kind: Write,
            category: ToolCategory::DisplayAndView,
            schema: object(
                &[
                    (
                        "overlay_mode",
                        json!({
                            "type": "string",
                            "enum": crate::state::OverlayMode::ALL.map(|mode| mode.wire_name()),
                            "description":
                                "Which feature overlay to draw: \"none\" for the clean \
                                 photograph, \"features\" for the keypoints themselves, and the \
                                 five heatmaps for one metric each over the tracked features.",
                        }),
                    ),
                    (
                        "max_features",
                        json!({
                            "type": ["integer", "null"],
                            "minimum": 1,
                            "description":
                                "Show at most this many features per image — the largest ones, \
                                 since features are stored largest first — or null for all of \
                                 them. 0 is refused: \"no features\" is overlay_mode \"none\".",
                        }),
                    ),
                    (
                        "feature_size_px",
                        crate::mcp::display::feature_size_schema(),
                    ),
                    (
                        "tracked_only",
                        flag(
                            "Show only features with a 3D point behind them, which is the CLI's \
                             --filter-sfm.",
                        ),
                    ),
                    (
                        "show_all_measurements",
                        flag(
                            "Draw every measurement with an endpoint in the image shown (the \
                             toolbar's Show all measurements). Off, only the selected \
                             measurement and the focused measurement item are drawn.",
                        ),
                    ),
                    (
                        "show_all_edges",
                        flag(
                            "Draw every stored edge with a vertex in the image shown (the \
                             toolbar's Show all edges). Off, only the selected edge and the \
                             focused edge item are drawn.",
                        ),
                    ),
                    (
                        "show_edge_vertex_annotations",
                        flag(
                            "Draw, at each vertex of a drawn edge, an arrow along its tangent \
                             and a tick toward each side with a surface (the toolbar's Edge \
                             vertex annotations, on at launch). Off, a drawn edge keeps its \
                             marks and lines, and the focused edge item its arrows and \
                             ticks too.",
                        ),
                    ),
                    ("intrinsics", crate::mcp::display::intrinsics_schema()),
                ],
                &[],
            ),
            examples: vec![
                example(
                    "Colour the tracked features by reprojection error, hiding the untracked ones",
                    json!({ "overlay_mode": "reproj_error", "tracked_only": true }),
                ),
                example(
                    "Show the intrinsics layer with its distortion field",
                    json!({ "intrinsics": { "enabled": true, "distortion": true } }),
                ),
            ],
        },
        ToolSpec {
            name: "set_image_detail_view",
            description: "Point the Image Detail panel at one place in one photograph — the 2D \
                          counterpart of set_view, and the tool to call before a screenshot of \
                          the image_detail panel. Exactly one target per call: pixel centres a \
                          place, rect fits a region, point centres a 3D point's observation in \
                          the photograph being looked at, feature centres a .sift feature of it, \
                          bench_observation centres one sighting of a bench track (and selects \
                          the camera image it is in, unless camera_image names another), and \
                          fit shows the whole photograph. zoom is absolute, 1.0 being the fit, \
                          and applies to every target but rect and fit, which settle their \
                          own; it is clamped to the panel's range and the reply says where it \
                          landed. The panel is opened if it was closed, and a call that arrives \
                          before it has drawn a photograph is answered once it has. The reply \
                          is get_image_detail_view's document for the view the panel applies.",
            kind: Write,
            category: ToolCategory::DisplayAndView,
            schema: object(
                &[
                    ("reconstruction_label", reconstruction_label_schema()),
                    (
                        "camera_image",
                        json!({
                            "type": ["integer", "string"],
                            "description":
                                "The camera image to look at, by index or by its .sfmr relative \
                                 path. Selected first, as select_camera_image would. Omitted, \
                                 the target's own camera image is used where it names one \
                                 (bench_observation), and the selected one otherwise.",
                        }),
                    ),
                    (
                        "pixel",
                        json!({
                            "type": "array",
                            "items": { "type": "number" },
                            "minItems": 2,
                            "maxItems": 2,
                            "description":
                                "[x, y] in the photograph's own pixels, brought to the centre of \
                                 the panel.",
                        }),
                    ),
                    (
                        "rect",
                        json!({
                            "type": "array",
                            "items": { "type": "number" },
                            "minItems": 4,
                            "maxItems": 4,
                            "description":
                                "[x0, y0, x1, y1] in the photograph's own pixels: zoom so this \
                                 rectangle fills the panel, centred. It settles its own zoom, so \
                                 a zoom argument beside it is refused.",
                        }),
                    ),
                    (
                        "point",
                        json!({
                            "type": ["integer", "string"],
                            "description":
                                "A 3D point, by index or by a pt3d_<hash>_<index> id: centre its \
                                 observation in the camera image being looked at. Refused when \
                                 its track holds no sighting there — this never chooses the \
                                 camera image for you — or where get_point gives that \
                                 sighting a null xy.",
                        }),
                    ),
                    (
                        "feature",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description":
                                "A .sift feature of the camera image being looked at, by its \
                                 index in that file: centre it. Read through the same cache the \
                                 panel draws its ellipses from.",
                        }),
                    ),
                    (
                        "bench_observation",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description":
                                "One observation of a bench track, by its position in \
                                 get_bench_track's list: centre where it sits, and select the \
                                 camera image it is a sighting in.",
                        }),
                    ),
                    ("track", bench_track_schema()),
                    (
                        "fit",
                        flag(
                            "True for the whole photograph: zoom 1.0, centred — what Z does in \
                             the panel. It settles its own zoom, so a zoom argument beside it \
                             is refused.",
                        ),
                    ),
                    (
                        "zoom",
                        json!({
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "description":
                                "Absolute magnification, 1.0 being the whole photograph fitted to \
                                 the panel. The closest the panel goes is 32.0, or more for a \
                                 photograph that fits at less than a quarter of its size: as \
                                 far as one photograph pixel spanning 8.0 panel points. Clamped \
                                 to that range, and the reply reports the zoom that was applied.",
                        }),
                    ),
                ],
                &[],
            ),
            examples: vec![
                example(
                    "Show the whole of `images/dino_dog_toy_03.jpg`",
                    json!({ "camera_image": "images/dino_dog_toy_03.jpg", "fit": true }),
                ),
                example(
                    "Centre a pixel of the selected camera image at 4 times the fitted zoom",
                    json!({ "pixel": [1012.0, 734.5], "zoom": 4.0 }),
                ),
                example(
                    "Centre the observation of the point at index 42 in `images/dino_dog_toy_02.jpg`, at 8 times the fitted zoom",
                    json!({ "camera_image": "images/dino_dog_toy_02.jpg", "point": 42, "zoom": 8.0 }),
                ),
                example(
                    "Centre observation 1 of the bench track `nose`, selecting its camera image",
                    json!({ "reconstruction_label": DINO, "track": "nose", "bench_observation": 1 }),
                ),
            ],
        },
        ToolSpec {
            name: "set_viewer_3d_display",
            description: "Change the 3D viewport's display controls, the checkboxes and sliders \
                          of its Display HUD: which layers are drawn (points, camera images, grid, \
                          points at infinity, the orbit target's indicator), point and \
                          patch sizes, whether patches are drawn in the common colour space \
                          (patch_colour_correction) and at the brightness their \
                          view-direction terms predict from the 3D camera \
                          (patch_view_direction), the scene scale, Maintain Z-up, the \
                          Advanced sliders, \
                          the Debug overlays (the controls help, the frame rate and whether the \
                          status line shows an agent's actions, show_mcp_status_line), and the \
                          tool strip's tool (navigate or eraser_brush; the brush is refused \
                          while a camera is being moved). \
                          Every field is optional and every omitted one \
                          is left alone; the reply is the whole document, as \
                          get_viewer_3d_display returns it. It works whether or not the HUD is \
                          open. A number outside its slider's range or not finite, a value of \
                          the wrong type and a call naming nothing are refused whole, leaving the \
                          call's other fields unapplied; a number inside the range is rounded to \
                          the decimals the slider shows. The field of view is not here: set_view \
                          sets it. Each changed field writes one Action Log entry in the words \
                          the HUD's own control records.",
            kind: Write,
            category: ToolCategory::DisplayAndView,
            schema: object(&crate::mcp::viewer_3d_display::properties(), &[]),
            examples: vec![
                example("Draw the points larger", json!({ "point_size_log2": 2.0 })),
                example(
                    "Keep the agent's own calls off the status line, for a screenshot",
                    json!({ "show_mcp_status_line": false }),
                ),
            ],
        },
        ToolSpec {
            name: "set_track_table_query",
            description: "Change the Track Table panel's query, leaving every field the call \
                          omits alone; the reply is the whole document, as get_track_table_query \
                          returns it. bounds replaces every bound box: each column named gets \
                          its min and max, a number or \"inf\" for +infinity as find_points \
                          takes them, and every other column's boxes are cleared, so [] clears \
                          them all. order_by sorts by one column, and null puts the rows back in \
                          point order. columns names the columns shown, the picture columns \
                          crop and patch among them, and hides the rest, the defect counts \
                          included; a column holding a bound or the sort cannot be left out, \
                          and without columns a column a new bound or sort lands on is shown. \
                          seen_in_selected_camera_image ticks or clears Seen in selected image, \
                          and filter_3d is off, dim or hide for Filter the 3D view. The column \
                          names are find_points' and the panel's; a name that is neither, a \
                          picture column as a bound or a sort, two bounds on one column, a min \
                          above its max and a call naming nothing are refused whole. A column \
                          the reconstruction cannot supply is accepted, since the query is kept \
                          for whichever reconstruction is selected, and the panel says what it \
                          cannot apply. The panel need not be open: a closed one is opened, and \
                          it takes the query on its next frame. Each changed control writes one \
                          Action Log entry in the panel's words.",
            kind: Write,
            category: ToolCategory::DisplayAndView,
            schema: object(
                &[
                    (
                        "bounds",
                        track_table_bounds_schema(
                            "The bounds the panel's boxes hold, at most one per column. Every \
                             column not named has its boxes cleared.",
                        ),
                    ),
                    ("order_by", {
                        let mut schema = track_table_order_by_schema();
                        schema["type"] = json!(["object", "null"]);
                        schema["description"] =
                            json!("The column the rows are sorted by, or null for point order.");
                        schema
                    }),
                    (
                        "columns",
                        json!({
                            "type": "array",
                            "items": {
                                "type": "string",
                                "enum": crate::track_table_panel::panel_column_names(),
                            },
                            "description":
                                "The columns shown, by name: crop and patch, the picture \
                                 columns, and any track table column. Every column not named \
                                 is hidden. The Point column is always shown.",
                        }),
                    ),
                    (
                        "seen_in_selected_camera_image",
                        flag(
                            "Keep only the points seen in the camera image selected in the \
                             reconstruction the panel shows: the Seen in selected image box.",
                        ),
                    ),
                    (
                        "filter_3d",
                        json!({
                            "type": "string",
                            "enum": ["off", "dim", "hide"],
                            "description":
                                "Filter the 3D view: off, or dim or hide the points of the \
                                 reconstruction the panel shows that its rows do not list.",
                        }),
                    ),
                ],
                &[],
            ),
            examples: vec![
                example(
                    "Show the points with an RMS error of 2 px or more, the worst first, and dim the rest in the 3D view",
                    json!({
                        "bounds": [{ "column": "rms_error_px", "min": 2.0 }],
                        "order_by": { "column": "rms_error_px", "descending": true },
                        "filter_3d": "dim",
                    }),
                ),
                example(
                    "Show only the points the selected camera image sees",
                    json!({ "seen_in_selected_camera_image": true }),
                ),
            ],
        },
        ToolSpec {
            name: "set_timing_detail",
            description: "Record the finer stages inside each operation, or stop recording them. \
                          This is the level the next operation is timed at; get_action_log's \
                          detail argument asks for what was already recorded. The case it exists \
                          for: an agent that has found a slow row turns detail on, runs the \
                          operation again, reads the log back with detail set, and turns it off. \
                          It takes effect on the next operation, so nothing already recorded is \
                          re-timed and an entry keeps the detail it was recorded with. It is the \
                          Action Log toolbar's Detailed timing checkbox, and setting it writes \
                          the same Action Log entry ticking that checkbox does, so the human at \
                          the window can see that an agent raised the level.",
            kind: Write,
            category: ToolCategory::BackgroundTasksAndActionLog,
            schema: object(
                &[],
                &[(
                    "enabled",
                    flag("True to record the detailed stages, false to record only the overview."),
                )],
            ),
            examples: vec![
                example("Record the detailed stages of each operation", json!({ "enabled": true })),
            ],
        },
        ToolSpec {
            name: "set_view",
            description: "Move the 3D viewport camera — the tool to call immediately before \
                          screenshot. Seven absolute forms, exactly one per call: frame \
                          everything or one reconstruction (fit), look through a camera image \
                          (look_through), leave camera view (exit_camera_view), put a 3D point \
                          in the middle of the view (point), look through one bench \
                          observation's camera image toward it (bench_observation), place the \
                          explicit camera, or set fov_short_axis_deg alone. The explicit camera \
                          takes its pieces one at a time and preserves what a call does not \
                          carry: position with target is the look-at form and quaternion_wxyz \
                          with target_distance restores a view read from get_scene, while target \
                          alone re-centres the view, forward alone orbits the camera around what \
                          it is looking at, and target_distance alone dollies. Three relative \
                          forms start from the view as it stands instead: move (distances \
                          forward, right and up along the level axes, optionally in a stated \
                          unit), turn (yaw and pitch in place, which keeps camera view) and \
                          orbit (yaw and pitch around the orbit target). They may be combined \
                          with one another, and are then applied in the order move, turn, \
                          orbit, but not with an absolute form. Positive yaw is \
                          counter-clockwise about world_up seen from above, so turn yaw_deg: \
                          -35 turns right 35 degrees. Distances are in the view block's \
                          world_space_unit (null for scene units) unless move.unit says \
                          otherwise. fov_short_axis_deg may ride along with the explicit camera \
                          or the relative forms. By default a view change jumps, so a screenshot taken \
                          straight afterward shows the new view. With animate: true it eases \
                          there as the viewer's own gestures do, which helps a person watching \
                          the window follow the move; wait for the ease before a screenshot.",
            kind: Write,
            category: ToolCategory::DisplayAndView,
            schema: set_view_schema(),
            examples: vec![
                example("Frame the reconstruction", json!({ "fit": DINO })),
                example("Frame everything drawn", json!({ "fit": null })),
                example(
                    "Look through camera image `images/dino_dog_toy_03.jpg`",
                    json!({
                        "look_through": {
                            "reconstruction_label": DINO,
                            "camera_image": "images/dino_dog_toy_03.jpg",
                        },
                    }),
                ),
                example("Leave camera view", json!({ "exit_camera_view": true })),
                example(
                    "Bring the point at index 42 to the middle of the view, easing there",
                    json!({ "point": 42, "animate": true }),
                ),
                example(
                    "Put the camera at a position, looking at the origin",
                    json!({ "position": [0.0, -4.0, 2.0], "target": [0.0, 0.0, 0.0] }),
                ),
                example(
                    "Move the camera forward 0.5 scene units and turn it 10 degrees down",
                    json!({ "move": { "forward": 0.5 }, "turn": { "pitch_deg": -10.0 } }),
                ),
                example(
                    "Orbit the camera 30 degrees around what it looks at, easing there",
                    json!({ "orbit": { "yaw_deg": 30.0 }, "animate": true }),
                ),
            ],
        },
        ToolSpec {
            name: "set_window_layout",
            description: "Place the window, arrange the panels, or both: the argument is a \
                          layout document, in the shape get_window_layout returns and the Panels \
                          menu saves, so a whole reply — or a file a human saved — can be sent \
                          back unedited. Both sections are optional and a call must carry one. \
                          The window section is applied first: its rectangle is the window's \
                          *normal* rectangle, so a size sent to a maximized window changes what \
                          it restores to and leaves it maximized, and what the section does not \
                          carry is preserved. The layout section replaces the whole arrangement \
                          — a panel it does not mention is closed, though every panel keeps its \
                          own state — or is the string \"default\" for the default layout, \
                          every panel open. A document that does not validate is refused whole, \
                          naming what was wrong and where, and nothing is applied.",
            kind: Write,
            category: ToolCategory::WindowAndPanels,
            schema: object(
                &[
                    (
                        "sfm_explorer_layout",
                        json!({
                            "type": "integer",
                            "description":
                                "The document version, 2. Optional: send it when passing a file \
                                 or a whole get_window_layout reply back unedited.",
                        }),
                    ),
                    ("window", window_section_schema()),
                    (
                        "layout",
                        json!({
                            "description":
                                "The panel arrangement, as get_window_layout's document carries \
                                 one, or \"default\" for the stock arrangement.",
                            "anyOf": [
                                { "type": "object" },
                                { "type": "string", "enum": ["default"] },
                            ],
                        }),
                    ),
                ],
                &[],
            ),
            examples: vec![
                example("Return the panels to the default layout", json!({ "layout": "default" })),
                example("Maximize the window", json!({ "window": { "state": "maximized" } })),
            ],
        },
        ToolSpec {
            name: "show_panel",
            description: "Open a panel at its home position, or — if it is already open — raise \
                          it, making it the front tab of its node without moving anything. Where \
                          an opened panel lands is the viewer's own home rule; send a layout \
                          document through set_window_layout to put one somewhere specific.",
            kind: Write,
            category: ToolCategory::WindowAndPanels,
            schema: object(&[], &[("panel_name", panel_name_schema())]),
            examples: vec![
                example("Open the Track View panel, or raise it", json!({ "panel_name": "track_view" })),
            ],
        },
        ToolSpec {
            name: "hide_panel",
            description: "Close a panel. Hiding one that is already closed succeeds and changes \
                          nothing. The panel keeps its state while it is closed, and show_panel \
                          brings it back.",
            kind: Write,
            category: ToolCategory::WindowAndPanels,
            schema: object(&[], &[("panel_name", panel_name_schema())]),
            examples: vec![
                example("Close the Action Log panel", json!({ "panel_name": "action_log" })),
            ],
        },
        ToolSpec {
            name: "quit",
            description: "Close the window and end the viewer, as File ▸ Quit does. Use this \
                          rather than ending the process. Refused when a reconstruction has \
                          changes that are not on disk, naming them, where File ▸ Quit would ask \
                          whether to save. The reply comes back before the viewer ends; a call \
                          made after it is refused, not applied, and once the viewer has ended \
                          finds no endpoint.",
            kind: Quit,
            category: ToolCategory::WindowAndPanels,
            schema: object(
                &[(
                    "force_quit_no_confirmation_no_save",
                    flag(
                        "Quit even when a reconstruction has changes that are not on disk, \
                         losing them, with no prompt. Default false. Long on purpose, so it is \
                         not set by accident.",
                    ),
                )],
                &[],
            ),
            examples: vec![
                example(
                    "Quit, which is refused while a reconstruction has unsaved changes",
                    json!({}),
                ),
                example(
                    "Quit and lose every unsaved change",
                    json!({ "force_quit_no_confirmation_no_save": true }),
                ),
            ],
        },
    ]
}
