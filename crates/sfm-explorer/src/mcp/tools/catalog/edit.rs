// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use sfmtool_params::Params;

use super::*;
use ToolKind::{Read, Save, Write};

pub(super) fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "undo",
            description: "Step one reconstruction's history back a version, exactly as the Edit \
                          menu's Undo does. Refused when it is already on its first version. The \
                          reply is the version now showing.",
            kind: Write,
            category: ToolCategory::FilesAndVersions,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example("Step back one version", json!({ "reconstruction_label": DINO })),
            ],
        },
        ToolSpec {
            name: "redo",
            description: "Step one reconstruction's history forward a version. Refused when \
                          there is nothing ahead of the cursor, since an edit made after an undo \
                          discards what was ahead. The reply is the version now showing.",
            kind: Write,
            category: ToolCategory::FilesAndVersions,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example("Step forward one version", json!({ "reconstruction_label": DINO })),
            ],
        },
        ToolSpec {
            name: "jump_to_version",
            description: "Move one reconstruction's cursor straight to a version, which is what \
                          clicking a row of the Edit History panel does. The move is the run of \
                          undos or redos between the two, so the selection lands where stepping \
                          would have put it, and it is refused whole when any version on the way, \
                          the destination included, has had its value released.",
            kind: Write,
            category: ToolCategory::FilesAndVersions,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "serial",
                        json!({
                            "type": "string",
                            "description":
                                "Which version, spelled as get_reconstruction_history and \
                                 the Action Log spell it: \"v12\".",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Go back to version v0, the reconstruction as it was opened",
                    json!({ "reconstruction_label": DINO, "serial": "v0" }),
                ),
            ],
        },
        ToolSpec {
            name: "save_reconstruction",
            description: "Write one reconstruction to disk. With no path it is written over the \
                          file it came from, and a reconstruction that came from no file is \
                          refused; with a path it is written there and the node is re-pointed at \
                          it, taking that file's name as its label, so read the reply's \
                          reconstruction_label back before the next call. The version written is \
                          the one at the cursor, and it becomes the version the history calls \
                          clean. With minimal: true and a path, it instead writes a minimal copy \
                          there, the file sfm xform --minimal writes: no thumbnails, no patch \
                          bitmaps and no absolute workspace path. The node keeps its \
                          path, label and history, and is no cleaner than before; a minimal copy \
                          over the node's own file is refused. workspace_path states the \
                          workspace.relative_path the file records instead of the measured one.",
            kind: Save,
            category: ToolCategory::FilesAndVersions,
            schema: object(
                &[
                    (
                        "path",
                        json!({
                            "type": "string",
                            "description":
                                "Where to write it, as the viewer's process can see it. Omit \
                                 to write over the file the reconstruction came from; \
                                 required with minimal.",
                        }),
                    ),
                    (
                        "minimal",
                        json!({
                            "type": "boolean",
                            "description":
                                "Write a minimal copy to path instead of saving the node. \
                                 Default false.",
                        }),
                    ),
                    (
                        "workspace_path",
                        json!({
                            "type": "string",
                            "description":
                                "The workspace.relative_path to record in the file, as the \
                                 reader will walk it from the file's own directory, instead \
                                 of the path measured from where the file is written. \
                                 \".\" for a file written inside its workspace. Requires \
                                 path: a save of the node's own file leaves it where it is, \
                                 so the measured path is already right, and an override \
                                 only means something for a copy written elsewhere.",
                        }),
                    ),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Save over the file the reconstruction was opened from",
                    json!({ "reconstruction_label": DINO }),
                ),
                example(
                    "Save to a new file, whose name becomes the reconstruction's label",
                    json!({ "reconstruction_label": DINO, "path": "sfmr/dino-edited.sfmr" }),
                ),
                example(
                    "Write a minimal copy, with no thumbnails or patch bitmaps, leaving the reconstruction as it is",
                    json!({ "reconstruction_label": DINO, "path": "sfmr/dino-minimal.sfmr", "minimal": true }),
                ),
            ],
        },
        ToolSpec {
            name: "save_point_patch",
            description: "Write one point as a patch file (.sfmr-patch.json) at a path, as the \
                          3D view's and Image Detail's Save Patch... entry does once its dialog \
                          names one: the point, its patch frame, patch surface and stored \
                          bitmap, and for each photograph that sees it the keypoint, camera \
                          centre, visibility bits and the pixel each texel lands on. It is \
                          written from the version at the cursor, the committed reconstruction, \
                          never from a track on the bench, and the node is left as it was. An \
                          existing file at the path is replaced. Refused, in the menu entry's \
                          words, for a point with no patch frame, a reconstruction with no \
                          patch frames or no keypoints, and a point observed in an image with \
                          no pose.",
            kind: Save,
            category: ToolCategory::FilesAndVersions,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("point", point_schema()),
                    (
                        "path",
                        json!({
                            "type": "string",
                            "description":
                                "Where to write the patch file, as the viewer's process can \
                                 see it, conventionally ending in .sfmr-patch.json.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Write the point at index 42 as a patch file",
                    json!({ "reconstruction_label": DINO, "point": 42, "path": "point-42.sfmr-patch.json" }),
                ),
            ],
        },
        ToolSpec {
            name: "delete_point",
            description: "Delete one 3D point and its whole track. A point edit: every other \
                          point keeps the index it had, so indexes an agent is holding stay \
                          good, and undo puts it back. The deleted point's slot stays open only \
                          until the next edit that gives the node a whole new base, or a save \
                          that is not a minimal copy: \
                          that edit closes it up first, so every point after it moves down by \
                          one, a point retriangulate_point or commit_bench_track re-added goes \
                          back to the index it had, and a point new to the base follows the last \
                          surviving one. Re-read point indexes after such an edit. Image indexes \
                          do not move.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("point", point_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Delete the point at index 42 and its track",
                    json!({ "reconstruction_label": DINO, "point": 42 }),
                ),
            ],
        },
        ToolSpec {
            name: "delete_measurement",
            description: "Delete one stored measurement from the reconstruction, as Delete in \
                          its Scene tree row's menu does: a direct edit, one version labelled \
                          like \"Deleted distance #2 in dino\", undoable. Each row after it \
                          takes the index one lower, and the selected measurement and every \
                          measurement item's origin follow; an item whose origin was the \
                          deleted row stays on the bench, and committing it adds the \
                          measurement back as a new row. Allowed on a sift_files \
                          reconstruction; refused while a background task or a camera model \
                          proposal holds the node.",
            kind: Write,
            category: ToolCategory::Measurements,
            schema: object(
                &[("measurement_kind", measurement_kind_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("measurement_index", measurement_index_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Delete stored distance measurement 0",
                    json!({ "reconstruction_label": DINO, "measurement_index": 0 }),
                ),
            ],
        },
        ToolSpec {
            name: "delete_annotation",
            description: "Delete one stored annotation from the reconstruction, as Delete in \
                          its Scene tree row's menu does: a direct edit, one version labelled \
                          like \"Deleted edge #2 in dino\", undoable. Each row after it takes \
                          the index one lower, and the selected annotation and every \
                          annotation item's origin follow; an item whose origin was the \
                          deleted row stays on the bench, and committing it adds the \
                          annotation back as a new row. Allowed on a sift_files \
                          reconstruction; refused while a background task or a camera model \
                          proposal holds the node.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[("annotation_kind", annotation_kind_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("annotation_index", annotation_index_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Delete stored edge 0",
                    json!({ "reconstruction_label": DINO, "annotation_index": 0 }),
                ),
            ],
        },
        ToolSpec {
            name: "delete_points",
            description: "Delete many 3D points of one reconstruction, and their tracks, as one \
                          version that one undo reverses. The same point edit as delete_point, \
                          with the same reply: every other point keeps its index, and the \
                          deleted slots close up first under a later edit that gives the node a \
                          new base, as delete_point describes. The list need not be sorted, and \
                          a point named twice counts once. Every index is checked first: a list \
                          naming a point that is out of range or already deleted is refused and \
                          deletes nothing, and so is an empty list.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "points",
                        json!({
                            "type": "array",
                            "items": { "type": "integer", "minimum": 0 },
                            "description":
                                "The points to delete, by their indexes in the reconstruction \
                                 reconstruction_label names.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Delete the points at indexes 42, 43 and 57, as one version",
                    json!({ "reconstruction_label": DINO, "points": [42, 43, 57] }),
                ),
            ],
        },
        ToolSpec {
            name: "retriangulate_point",
            description: "Re-solve one 3D point from its own observations, at the poses and the \
                          lenses the reconstruction already holds. Moves no camera and no other \
                          point. A point edit, so every other index stays good; a point whose \
                          geometry changes is deleted and re-added, so it takes a new index, \
                          which the reply's report names ('now point N') along with what its \
                          observations supported - a verdict such as finite, at infinity or \
                          'behind a camera that sees it, so at infinity' - and 'unchanged' where \
                          the answer is the geometry it had. A point the reconstruction holds at a fixed \
                          coordinate is refused, and a point fewer than two of whose \
                          observations state a usable ray keeps the geometry it had. With fit \
                          consensus the point is solved on the observations a strict majority \
                          of its track agree on, within consensus_px or by default 5 times the \
                          reconstruction's median noise; every observation stays in the track, \
                          a point no majority agrees on keeps the geometry it had, the reply's \
                          consensus object counts and lists the disagreeing observations, and \
                          the call selects the point and the image of its first disagreeing \
                          observation. Undo puts it back.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[
                    ("fit", retriangulate_fit_schema()),
                    ("consensus_px", consensus_px_schema()),
                ],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("point", point_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Solve the point at index 42 again from its observations",
                    json!({ "reconstruction_label": DINO, "point": 42 }),
                ),
                example(
                    "Solve the point at index 42 again on the observations most of its track \
                     agree on",
                    json!({ "reconstruction_label": DINO, "point": 42, "fit": "consensus" }),
                ),
            ],
        },
        ToolSpec {
            name: "retriangulate_all_points",
            description: "Re-solve every 3D point of one reconstruction from its own \
                          observations, at the poses and the lenses it already holds. Moves no \
                          camera and no lens: this is the structure re-read at a geometry \
                          somebody else decided. A bulk edit giving the node a whole new base, \
                          but it deletes no point and creates none, so every index still means \
                          what it meant unless a point edit is pending, in which case the \
                          deleted slots close up first, as delete_point describes. Points the reconstruction holds at a fixed coordinate \
                          are left alone, a ranged point keeps its distance and only its \
                          direction is re-read, and a point fewer than two of whose observations \
                          state a usable ray keeps the geometry it had. The report counts the \
                          points moved, crossed to or from infinity, refused by each rule, \
                          kept and held. With fit consensus each point is solved on the \
                          observations a strict majority of its track agree on, within \
                          consensus_px or by default 5 times the reconstruction's median \
                          noise, measured again on each answer in up to 4 rounds while it \
                          falls; every observation stays in its track, a point no majority \
                          agrees on keeps the geometry it had, the reply's consensus object \
                          counts and lists those points and the disagreeing observations, and \
                          the run selects the first disagreeing observation of the point with \
                          the most, or else the first point with no consensus. One version, \
                          and it runs on a worker thread, so a \
                          retriangulation still going after 200 ms replies with running: true \
                          and an operation_id instead of the version; cancel_background_tasks \
                          stops it. Needs a pixel per observation and at least one posed image.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[
                    ("fit", retriangulate_fit_schema()),
                    ("consensus_px", consensus_px_schema()),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Solve every point again from its observations",
                    json!({ "reconstruction_label": DINO }),
                ),
                example(
                    "Solve every point again on the observations most of its track agree on, \
                     within 2 px",
                    json!({
                        "reconstruction_label": DINO,
                        "fit": "consensus",
                        "consensus_px": 2.0,
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "refit_all_points",
            description: "Fit every 3D point of one reconstruction to the render of its \
                          reference observation, as Track View's Fit followed by Commit does \
                          for one track with every observation kept: each observation's \
                          keypoint is aligned to that render again, the point is \
                          re-triangulated (or, at infinity, its direction re-read), its patch \
                          is placed at the answer and its stored bitmap rendered again, and \
                          each observation's readings are taken again. Moves no camera and no \
                          lens, and reads every photograph the points observe; one that cannot \
                          be read refuses the run. A bulk edit giving the node a whole new \
                          base, but it deletes no point and creates none, so every index still \
                          means what it meant unless a point edit is pending, in which case the \
                          deleted slots close up first, as delete_point describes. Points the \
                          reconstruction holds at a fixed coordinate are left out, a ranged \
                          point keeps its distance and only its direction is refit, and a \
                          point the fit refuses keeps every column it had. The report counts \
                          the points refit, unchanged, ranged, released, crossed to or from \
                          infinity, left as they were and why, and held. One version, and it \
                          runs on a worker thread, so a refit still going after 200 ms replies \
                          with running: true and an operation_id instead of the version; \
                          cancel_background_tasks stops it. Needs inline keypoints, a patch \
                          frame per point and at least one posed image.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example(
                    "Fit every point to the render of its reference observation",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "get_choice_settings",
            description: "The settings of one alternative of a tool's setting. Some settings \
                          are a choice between alternatives that have settings of their own, \
                          such as normal of refine_all_normals; that tool's schema lists the \
                          alternatives with what each is good for, and this gives one \
                          alternative's settings: key, type, range, default, unit and \
                          description of each, with path, where they go in the call. A \
                          setting that is itself such a choice comes with its alternatives, \
                          each with the setting and choice that open it here, and a group \
                          of settings with how many it holds and the setting \
                          and choice that open it. The same in \
                          every session: it reads nothing of the scene.",
            kind: Read,
            category: ToolCategory::Editing,
            schema: object(
                &[],
                &[
                    (
                        "tool",
                        json!({
                            "type": "string",
                            "enum": crate::mcp::choices::tools(),
                            "description": "The tool that takes the setting.",
                        }),
                    ),
                    (
                        "setting",
                        json!({
                            "type": "string",
                            "description":
                                "The setting that is the choice, such as \"normal\". Dots name \
                                 one nested in an alternative, and a path on to a group of \
                                 settings gives only that group.",
                        }),
                    ),
                    (
                        "choice",
                        json!({
                            "type": "string",
                            "description":
                                "The alternative, such as \"grown_plane_normal\". For a nested \
                                 choice, the alternatives on the way to it joined with dots, as \
                                 the reply that lists it gives them.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "List the settings of the masked-plane normal",
                    json!({
                        "tool": "refine_all_normals",
                        "setting": "normal",
                        "choice": "masked_plane_normal",
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "refine_all_normals",
            description: "Turn the patch of every finite 3D point of one reconstruction \
                          to the normal that the step normal names finds, as Track \
                          View's button for the step followed by Commit does for one \
                          track with every observation kept. With no normal it is \
                          masked_plane_normal at the settings Track View's Masked Plane \
                          Normal runs; the description of op says what each step is good \
                          for. Where the reconstruction holds patch surfaces, \
                          masked_plane_normal gives each point it \
                          turns the patch surface it measures, its patch turned to \
                          that surface's normal at the centre where the surface's slope \
                          there is significant against its noise, or leaves it unmeasured \
                          where it measures none; where it holds none no surface is \
                          measured or added. Every step but masked_plane_normal measures no surface, \
                          so where the reconstruction holds patch surfaces each measured \
                          point it answers for, turned or with its normal left \
                          unchanged, is left unmeasured, its patch the flat square of \
                          its frame. The stored \
                          bitmap is rendered again and each observation's readings taken again. \
                          The step trusts \
                          the keypoints it is given, so refit_all_points first where they may \
                          be off, and moves none of them, so a second run starts from the same \
                          keypoints; refit_all_points afterwards relocalizes them against the \
                          turned patches. Moves no camera, no lens and no point's \
                          centre, and reads every photograph the points observe; one that \
                          cannot be read refuses the run. Points at infinity are skipped and \
                          counted. Held and ranged points are refined too and keep their \
                          constraint, since the centre does not move. A point whose normal the \
                          step leaves unchanged, or that it refuses, keeps every column it had. \
                          A bulk edit giving the node a whole new base, but it deletes no point \
                          and creates none, so every index still means what it meant unless a \
                          point edit is pending, in which case the deleted slots close up \
                          first, as delete_point describes. The report counts the points \
                          turned, unchanged, with low confidence, by Grown Plane \
                          alone, the points whose normal was left unchanged and why, the points left as \
                          they were and why, the points at infinity skipped, and the median \
                          turn, and values has the same counts by name; get_op_values gives \
                          what became of each point. A run that turns no normal and discards \
                          no measured patch surface makes a version that holds the same \
                          reconstruction and replies changed: false, or, where edits were \
                          pending, one with them merged and changed: true. \
                          One version, and it runs on a worker thread, so a refinement \
                          still going after 200 ms replies with running: true and an \
                          operation_id instead of the version; cancel_background_tasks stops \
                          it. Needs inline keypoints, a patch frame per point and at least one \
                          posed image.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: normal_step_object(
                &[],
                &[("reconstruction_label", edited_label_schema())],
                Some("With no normal, masked_plane_normal at its defaults."),
            ),
            examples: vec![
                example(
                    "Turn every point's patch to its masked-plane normal",
                    json!({ "reconstruction_label": DINO }),
                ),
                example(
                    "Turn every point's patch to its grown-plane normal",
                    json!({
                        "reconstruction_label": DINO,
                        "normal": { "op": "grown_plane_normal" },
                    }),
                ),
                example(
                    "Turn them to their masked-plane normals, reading each point by colour \
                     where the colour test judges its views",
                    json!({
                        "reconstruction_label": DINO,
                        "normal": {
                            "op": "masked_plane_normal",
                            "params": { "colour_reading": true },
                        },
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "fill_surface_gaps",
            description: "Add a measured patch between each pair of neighbouring patch surfaces \
                          of one reconstruction that look like one surface and overlap little, \
                          as the Scene panel's Fill Surface Gaps does, which runs at the \
                          defaults. The new patch is a fill-in, the pair its site and the two \
                          patches its neighbours. A pair is a site when both points are finite \
                          with a measured patch surface, of similar size, 1.5 to 3 half-extents \
                          apart, seen together by enough images, their surfaces extended to the \
                          midpoint meeting within the noise bar with no crease, and no other \
                          patch already in the gap. Each fill-in is placed at the midpoint and \
                          measured from the photographs as a track made by hand on the bench \
                          is, taking only its place, size and list of images from its \
                          neighbours, and is written when its fit settles on its site with \
                          enough observations and a measured surface. Moves and removes \
                          nothing: every point of the input keeps its index and every column, \
                          and the fill-ins are new points after them, free points with a patch \
                          frame, a measured patch surface, keypoints and readings, with no mark \
                          that says they are fill-ins, unless a point edit is pending, in which \
                          case the deleted slots close up first, as delete_point describes. \
                          Points at infinity are skipped and counted. Reads every photograph \
                          the points observe; one that cannot be read refuses the run. One \
                          version, which undo removes; a run that writes no fill-in pushes none \
                          and says so. The Action Log sentence counts the fill-ins written, the \
                          sites, the candidate pairs, how many fill-ins agree with both \
                          neighbours, the sites dropped and the pairs refused by reason, and \
                          names the three fill-ins that agree worst. It runs on a worker \
                          thread, so a run still going after 200 ms replies with running: true \
                          and an operation_id instead of the version; cancel_background_tasks \
                          stops it, and get_fill_surface_gaps_report reads its report once it \
                          has landed. A run that lands within 200 ms replies with the version, \
                          the sentence as report and, as fill_surface_gaps, what \
                          get_fill_surface_gaps_report returns for it at its defaults, whether \
                          or not it wrote a fill-in. A fill-in's agreement with its \
                          neighbours shows that the measurement repeats, not that the camera \
                          poses are right. A second run fills no gap the first filled and may \
                          add fill-ins next to the first run's. Needs inline keypoints, a patch \
                          frame per point, at least one posed image and patch surfaces \
                          (convert_to_patch_surfaces, then refine_all_normals with its \
                          default step, masked_plane_normal, which measures them); where none is measured the run \
                          finds no pair.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[
                    (
                        "keypoint_sigma_px",
                        json!({
                            "type": "number",
                            "description":
                                "Standard deviation of a keypoint's localization, per axis, in \
                                 source-image pixels: the noise of the photographs and the \
                                 localizer, not of the solve. The bar that decides whether two \
                                 surfaces meet, and each agreement's z, are stated in it. \
                                 Defaults to 0.1; more than 0.",
                        }),
                    ),
                    (
                        "noise_bar_sigmas",
                        json!({
                            "type": "number",
                            "description":
                                "Standard deviations at which two readings disagree: the bar for a \
                                 depth edge and for a crease, and the bar of the agreement count. \
                                 Defaults to 3; more than 0.",
                        }),
                    ),
                    (
                        "max_size_ratio",
                        json!({
                            "type": "number",
                            "description":
                                "Largest ratio of the two neighbours' half-extents. Defaults to \
                                 1.5; at least 1.",
                        }),
                    ),
                    (
                        "min_separation",
                        json!({
                            "type": "number",
                            "description":
                                "Smallest distance between the neighbours' centres across the \
                                 pair's normal, in their mean half-extents; a closer pair \
                                 overlaps enough to be compared directly. Defaults to 1.5; more \
                                 than 0.",
                        }),
                    ),
                    (
                        "max_separation",
                        json!({
                            "type": "number",
                            "description":
                                "Largest distance between the neighbours' centres, in their mean \
                                 half-extents. Defaults to 3; at least min_separation.",
                        }),
                    ),
                    (
                        "min_shared_share",
                        json!({
                            "type": "number",
                            "description":
                                "Share of the images of the neighbour with fewer of them that must \
                                 observe both. Defaults to 0.5; more than 0 and at most 1.",
                        }),
                    ),
                    (
                        "max_slope_difference",
                        json!({
                            "type": "number",
                            "description":
                                "Largest bend between the two surfaces that is not a crease, in \
                                 half-extents of height per half-extent of length. Defaults to \
                                 0.39; 0 or more.",
                        }),
                    ),
                    (
                        "min_views",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description":
                                "Observations a fill-in needs to be written, or its site's shared \
                                 images where those are fewer. Defaults to 3; at least 2.",
                        }),
                    ),
                    (
                        "min_included_share",
                        json!({
                            "type": "number",
                            "description":
                                "Share of its texels a fill-in's measured surface must include. \
                                 Defaults to 0.5; from 0 to 1.",
                        }),
                    ),
                    (
                        "settled_half_extents",
                        json!({
                            "type": "number",
                            "description":
                                "How far one fit may move a fill-in's centre for it to count as \
                                 settled, in half-extents. Defaults to 0.05; more than 0.",
                        }),
                    ),
                    (
                        "max_fits",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description":
                                "Most fits of a fill-in after its normal is measured. Defaults to \
                                 8; at least 1.",
                        }),
                    ),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Fill the gaps between neighbouring patch surfaces, at the defaults",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "expand_all_track_views",
            description: "Add to every 3D point of one reconstruction an observation in each \
                          camera image that sees the point's patch and that its track's \
                          thresholds take in, as the Scene panel's Expand All Track Views... \
                          does, whose dialog holds these settings. For each point it does what \
                          Track View's Geometry Search and descriptor search followed by Commit \
                          do for one track with every observation kept. Two sources propose \
                          camera images, both on by default. The geometry admits each camera image \
                          that sees the patch from its front and whose ZNCC to the track's \
                          reference appearance, at the place within 6 patch texels of the \
                          projection where a keypoint search finds the patch, reaches \
                          geometry.min_relative_zncc times the track's self-agreement, and \
                          geometry.min_relative_zncc_long_move times it where that place is \
                          over 3 texels off; one whose best match is at the edge of the search \
                          is refused. Each admitted camera image the track does not \
                          observe is a candidate observation at the place found. The node's SIFT index finds each camera image in which at \
                          least sift_index.min_inliers of the keypoints around the track's \
                          reference observation match under one affine warp, and each such \
                          camera image is a candidate observation where a keypoint search \
                          finds the patch near the pixel the warp gives, or at that pixel \
                          where it finds nothing; \
                          a camera image both propose has a candidate at each place. Where the \
                          node's workspace has no SIFT index of its images, or an image has no \
                          .sift file, the run builds them there first, which can take longer \
                          than the rest of it. Features of another tool than sfmtool are not \
                          extracted: the .sift files that tool made are used, and the run \
                          fails where there are none, unless sift_index.enabled is false. \
                          Where there is no index for another reason, the geometry alone is \
                          asked and the report says why. The \
                          evaluation adds the candidates that clear the default thresholds of a \
                          track, at most one per camera image, so a descriptor match alone adds \
                          nothing. Removes and moves no observation, and moves no point, no \
                          patch and no camera. An added keypoint is the place found or, \
                          where the index's search finds nothing, the warp's pixel; \
                          refit_all_points afterwards localizes it with the \
                          rest of its track. Points \
                          at infinity are searched too. A point that is skipped keeps every \
                          column it had. Reads the photograph of every camera image; one that \
                          cannot be read refuses the run. A bulk edit giving the node a whole \
                          new base, but it deletes no point and creates none, so every index \
                          still means what it meant unless a point edit is pending, in which \
                          case the deleted slots close up first, as delete_point describes. \
                          The report counts the observations added, the points that gained one \
                          out of those searched, the candidates, what each source added, how \
                          many of the added moved from the projection and how far, the images \
                          refused at the edge of the search, how many of the index's moved \
                          from the places its warps give and how far, and \
                          the points skipped and why, and values has the same counts by name; \
                          get_op_values gives what became of each point. A run that adds no \
                          observation makes a version that holds the same reconstruction and \
                          replies changed: false, or, where edits were pending, one with \
                          them merged and changed: true. One version, and it runs on a worker \
                          thread, so a run still going after 200 ms replies with running: true \
                          and an operation_id instead of the version; cancel_background_tasks \
                          stops it. Needs inline keypoints, a patch frame per point, at least \
                          one posed image and a source of views switched on.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: op_params_object(
                &sfmtool_core::bench::ExpandTrackViewsOptions::schema(),
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Add to every point the observations the geometry and the SIFT index find, at the \
                     defaults",
                    json!({ "reconstruction_label": DINO }),
                ),
                example(
                    "Admit only camera images that match a track's reference appearance \
                     closely",
                    json!({
                        "reconstruction_label": DINO,
                        "geometry": { "min_relative_zncc": 0.9 },
                    }),
                ),
            ],
        },
        op_tool(
            &sfmtool_ops::PruneCoveredObservations,
            vec![
                example(
                    "Retire every observation a finer one covers, at the defaults",
                    json!({ "reconstruction_label": DINO }),
                ),
                example(
                    "Retire them, and keep only the points left with three observations or more",
                    json!({ "reconstruction_label": DINO, "min_observations": 3 }),
                ),
            ],
        ),
        ToolSpec {
            name: "delete_camera_image",
            description: "Delete one camera image, its observations, and any track left with \
                          none. A bulk edit: every image index at or after the deleted one moves \
                          down by one and the surviving points are renumbered, so indexes read \
                          before the call no longer mean what they meant. The bench moves with \
                          the image set in the same version: every bench observation in the \
                          deleted image is dropped and those in later images move down by one, \
                          so observation positions read from get_bench_track before the call may \
                          name other observations after it, and an item whose observations were \
                          all in the deleted image is discarded. Deleting the only image is \
                          refused.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Delete the camera image `images/dino_dog_toy_03.jpg` and its observations",
                    json!({ "reconstruction_label": DINO, "camera_image": "images/dino_dog_toy_03.jpg" }),
                ),
            ],
        },
        ToolSpec {
            name: "move_camera_image",
            description: "Put one camera image at a pose, as one version of its reconstruction. \
                          The pose is world-from-camera in the reconstruction's own frame: \
                          rotation_wxyz carries camera axes onto world axes, so it is the \
                          inverse (conjugate) of the world-to-camera quaternion_wxyz \
                          get_camera_image reports, in the same camera frame that looks down -Z \
                          with +Y up; translation is the camera centre, which is what \
                          get_camera_image reports as center. \
                          The tracks that image observes are re-triangulated around the new pose \
                          where two or more pixels see them; a bearing only it sees turns with \
                          it, and anything else keeps its position. The image set stays put and \
                          nothing is renumbered unless a point edit is pending, in which case \
                          the deleted slots close up first, as delete_point describes. Undo (Ctrl+Z in the window) puts the stored pose \
                          back.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                    (
                        "world_from_camera",
                        json!({
                            "type": "object",
                            "description":
                                "Where to put the camera, in the reconstruction's own frame.",
                            "properties": {
                                "rotation_wxyz": {
                                    "type": "array",
                                    "items": { "type": "number" },
                                    "minItems": 4,
                                    "maxItems": 4,
                                    "description":
                                        "Camera-to-world rotation, WXYZ: R·(0,0,-1) is the \
                                         direction the camera looks and R·(0,1,0) its up. The \
                                         conjugate of get_camera_image's quaternion_wxyz. \
                                         Normalised on arrival.",
                                },
                                "translation": vec3_schema(
                                    "The camera centre in world coordinates.",
                                ),
                            },
                            "required": ["rotation_wxyz", "translation"],
                            "additionalProperties": false,
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Put camera image 2 at the origin, looking along -Z with +Y up",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_image": 2,
                        "world_from_camera": {
                            "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                            "translation": [0.0, 0.0, 0.0],
                        },
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "resect_camera_image",
            description: "Re-estimate one camera image's pose against structure held out from \
                          it, and install the answer as the reconstruction's next version; a \
                          camera image with no pose is given one. The \
                          correspondences are the reconstruction's tracks and the clusters of \
                          the workspace's cluster patches of its images. The run first builds \
                          what the workspace is missing of the files they are made from: the \
                          .sift files, the SIFT index and the cluster patches, which can take \
                          minutes and writes them in the workspace. A bulk edit: the points \
                          the image observes are re-triangulated and the surviving ones are \
                          renumbered, while the image set stays put. Runs on a worker thread, \
                          so one still going after 200 ms replies with running: true and an \
                          operation_id instead of the version. cancel_background_tasks stops \
                          it, which leaves the reconstruction as it was and keeps the files \
                          already built. The version's reply carries values, what the resection \
                          reported: among others correspondences and inliers, by source, and \
                          rotation_deg and translation, how far the camera moved, null for an \
                          image that had no pose. A refused estimate pushes no version, and \
                          neither does a run that cannot build the files it needs.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Estimate the pose of `images/dino_dog_toy_03.jpg` again",
                    json!({ "reconstruction_label": DINO, "camera_image": "images/dino_dog_toy_03.jpg" }),
                ),
            ],
        },
        ToolSpec {
            name: "add_camera_image_to_tracks",
            description: "Add one camera image's observations of the points it sees and does \
                          not already observe, as one version of its reconstruction. For each \
                          such point the patch is projected into the image; where it is in \
                          frame, not grazing and facing the camera, the image is searched for \
                          it against the point's stored bitmap or its reference observation's \
                          render, and \
                          the sighting is added when its ZNCC reaches the image's pooled bar or \
                          the point's own track's bar and its keypoint lies within the image's \
                          positional bound of the projection. Nothing else moves: no point, \
                          frame, bitmap or camera, and nothing is re-triangulated, so every \
                          index still means what it meant unless a point edit is pending, in \
                          which case the deleted slots close up first, as delete_point \
                          describes. The step to take after \
                          resect_camera_image. Runs on a worker thread, so one still going \
                          after 200 ms replies with running: true and an operation_id instead \
                          of the version; cancel_background_tasks stops it. A call that adds \
                          nothing pushes no version. The Action Log row names how many tracks \
                          were joined and why the other candidates were refused. Needs a posed \
                          image whose photograph can be read, and a reconstruction with \
                          embedded patches and a patch frame per point.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Add the observations `images/dino_dog_toy_03.jpg` makes of the points it sees",
                    json!({ "reconstruction_label": DINO, "camera_image": "images/dino_dog_toy_03.jpg" }),
                ),
            ],
        },
        ToolSpec {
            name: "add_camera_images",
            description: "Append photographs of the workspace to one reconstruction as camera \
                          images without poses, as one version, in the order given and after \
                          the images it holds, so no image or point index moves. Each is named \
                          by its path relative to the workspace directory and read through the \
                          camera_intrinsics_index given, which must be the photograph's size, \
                          or without one through the camera the rule chooses: the camera of the \
                          image of its numbered sequence nearest it in number, else the one \
                          camera of its size. list_camera_image_candidates lists the \
                          photographs the Add Images dialog offers, with that choice. Each new \
                          image observes no point, carries the readings, file hash and \
                          thumbnail made from its photograph, and draws no frustum until \
                          something gives it a pose. Refused for a rig reconstruction, a \
                          sift_files one (convert_to_embedded_patches first), one with no \
                          workspace directory, and, for the first image that breaks a rule, a \
                          name that is no image name or is already an image of the \
                          reconstruction or is given twice, a photograph that cannot be read, a \
                          camera that is not its size, and a choice of several or no cameras. \
                          One refusal adds nothing. Runs on a worker thread, as it decodes every \
                          photograph, so one still going after 200 ms replies with running: \
                          true and an operation_id; cancel_background_tasks stops it.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "images",
                        json!({
                            "type": "array",
                            "minItems": 1,
                            "description": "The photographs to add, in the order they are \
                                            appended.",
                            "items": object(
                                &[(
                                    "camera_intrinsics_index",
                                    json!({
                                        "type": "integer",
                                        "minimum": 0,
                                        "description": "The camera to read it through. Omit \
                                                        for the one the rule chooses.",
                                    }),
                                )],
                                &[(
                                    "image_name",
                                    json!({
                                        "type": "string",
                                        "description": "The photograph's path relative to the \
                                                        workspace directory, with / between \
                                                        its components.",
                                    }),
                                )],
                            ),
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Add two frames, each through the camera the rule chooses",
                    json!({
                        "reconstruction_label": DINO,
                        "images": [
                            { "image_name": "images/dino_dog_toy_86.jpg" },
                            { "image_name": "images/dino_dog_toy_87.jpg" },
                        ],
                    }),
                ),
                example(
                    "Add a photograph through camera 1",
                    json!({
                        "reconstruction_label": DINO,
                        "images": [
                            { "image_name": "extra/close_up.jpg", "camera_intrinsics_index": 1 },
                        ],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "sort_camera_images_by_name",
            description: "Put one reconstruction's camera images in the image name order, as \
                          one version: the order of their names with each file number compared \
                          by value, so frame_9.jpg comes before frame_10.jpg, the order \
                          add_camera_images leaves behind when it appends a frame from the \
                          middle of a sequence. Every image keeps its name, pose, camera, \
                          readings and observations and takes a new index, so image indexes \
                          read before the call no longer mean what they meant; no point moves. \
                          The bench's observations and measurement endpoints follow their \
                          images in the same version, each in its place. The reply's \
                          images_moved counts the images that took a new index. Refused for a \
                          rig reconstruction and for one whose images are in that order \
                          already. The node keeps its index files. Undo puts the old order \
                          back.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![example(
                "Put the camera images of the reconstruction in the order of their names",
                json!({ "reconstruction_label": DINO }),
            )],
        },
        ToolSpec {
            name: "switch_sift_extraction_to_sfmtool",
            description: "Switch the SIFT extraction one reconstruction records to the sfmtool \
                          feature tool, as one version, for a reconstruction that records \
                          another tool (colmap, opencv) and has no .sift files: the viewer \
                          extracts with sfmtool only. The record becomes that tool with its \
                          default options and the feature_prefix_dir sfm ws init derives for \
                          them. It extracts nothing: the first step that needs the .sift \
                          files, the SIFT index or the cluster patches builds them. The \
                          workspace's .sfm-workspace.json is not changed. Undo puts the old \
                          record back and a save writes the new one into the .sfmr. Refused \
                          when the reconstruction records sfmtool already, and when its \
                          observations are .sift feature indexes, which name features of the \
                          old files.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![example(
                "Let the viewer extract features for a reconstruction made with COLMAP's",
                json!({ "reconstruction_label": DINO }),
            )],
        },
        ToolSpec {
            name: "bundle_adjust",
            description: "Refine every pose and every point of one reconstruction against its \
                          observations, as one version. A bulk edit, and it runs on a worker \
                          thread, so the window stays live while it solves. An adjustment that \
                          finishes quickly replies with the version it pushed and a report \
                          carrying the counts and the median residual before and after; one that \
                          is still going after 200 ms replies instead with running: true and an \
                          operation_id, and the outcome is then read out of get_action_log or \
                          stopped with cancel_background_tasks. Needs inline keypoints. Each \
                          camera the posed images use is solved through its own lens, and what \
                          each camera releases is decided camera by camera: release_focal, \
                          release_distortion and release_principal_point are the defaults every \
                          camera takes, and cameras overrides them for the cameras it names. A \
                          camera with none of them is held. release_image_focal and \
                          release_image_principal_point solve each image's own focal and \
                          principal point, held toward the mean of the camera's images by a \
                          prior whose width the solve derives (image_prior sets it), with the \
                          camera's value moved to that mean. On an SFMTOOL_PINHOLE camera, \
                          release_image_radial_bspline and release_image_rolling_shutter solve \
                          each image's radial correction and rolling-shutter rates, held toward \
                          the mean of the camera's images, which is held through each round, \
                          the radial correction's then moved into the camera's spline; the \
                          rates are solved on \
                          the rolling_shutter_scanlines, and under UNKNOWN once with each \
                          setting, side by side, the trailing solve stopped once it cannot \
                          catch up, the lower cost kept. The reply's image_adjustments says, per \
                          camera that released something per image, how far its images spread, \
                          the prior's widths, the images beyond two widths, and the scanlines \
                          the rates were solved on with both costs where they were raced and \
                          where the trailing solve was stopped. The \
                          label says what each camera \
                          released, and the report names each released camera's focal and \
                          principal point before and after. By default every free point \
                          is solved in inverse depth and stored as a position or a direction by \
                          the point-or-bearing test at the end of the solve, and the report says \
                          at what noise level and how many crossed each way; \
                          free_points_cross: false keeps each point as it is. By default \
                          the adjustment is one solve over every observation, close to least \
                          squares. decision_steps: true runs it in passes instead, which \
                          between solves set aside the observations and the points that do not \
                          fit at the noise level the residuals measure, take back those that \
                          fit again and re-pose a stuck image. No point is deleted either way. \
                          The reply's passes says how the passes ended, the noise level, and \
                          lists the observations and points set aside, all of them kept, and \
                          the stuck and unconstrained images.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[
                    (
                        "release_focal",
                        flag(
                            "The default for every camera: solve its focal length as well as \
                             the poses and points. Refused, naming the camera, when a camera \
                             the posed images use that takes it has a model whose focal the \
                             adjustment cannot solve. Defaults to false, which holds each focal \
                             where it is.",
                        ),
                    ),
                    (
                        "release_distortion",
                        flag(
                            "The default for every camera: solve its lens distortion together \
                             with its focal: k1 on SIMPLE_RADIAL_FISHEYE, the radial spline on \
                             SFMTOOL_FISHEYE and SFMTOOL_PINHOLE. Refused, naming the camera, \
                             for a camera that takes it without its focal, since neither k1 nor \
                             the spline can change the scale at the centre of the image, and \
                             for a camera the posed images use whose model has no such \
                             distortion; hold such a camera through cameras. Defaults to false.",
                        ),
                    ),
                    (
                        "release_principal_point",
                        flag(
                            "The default for every camera: solve its principal point, the pixel \
                             its optical axis passes through, as well as the poses and points. \
                             Accepted on every camera model, with or without the focal. A step \
                             that would put the principal point off the image is rejected. With \
                             a narrow field of view the data barely tell a principal-point shift \
                             from a turn of every image, so read how far it moved in the report. \
                             Defaults to false.",
                        ),
                    ),
                    (
                        "release_image_focal",
                        flag(
                            "The default for every camera: solve a focal length for each of its \
                             images, a scale of the camera's, as well as the poses and points. \
                             The camera's focal moves to the mean of its images', so this \
                             releases it too, and stands for the focal a distortion release \
                             needs. Refused, naming the camera, on a model whose focal the \
                             adjustment cannot solve. Defaults to false.",
                        ),
                    ),
                    (
                        "release_image_principal_point",
                        flag(
                            "The default for every camera: solve a principal point for each of \
                             its images, an offset of the camera's, as well as the poses and \
                             points. The camera's principal point moves to the mean of its \
                             images', so this releases it too. Accepted on every camera model. \
                             Defaults to false.",
                        ),
                    ),
                    (
                        "release_image_radial_bspline",
                        flag(
                            "The default for every camera: solve a radial correction for each \
                             of its images, two coefficients added to the camera's spline for \
                             that image, as well as the poses and points. The mean of the \
                             camera's images' corrections is held through each round and then \
                             moved into the camera's spline. Refused, naming the camera, \
                             on a model other than SFMTOOL_PINHOLE, and on an SFMTOOL_PINHOLE \
                             whose spline domain end is not positive and finite. Defaults to \
                             false.",
                        ),
                    ),
                    (
                        "release_image_rolling_shutter",
                        flag(
                            "The default for every camera: solve each of its images' \
                             rolling-shutter rates, how far the camera turned while the sensor \
                             read the image out, as well as the poses and points, read on the \
                             scanlines rolling_shutter_scanlines chooses. The mean of the \
                             camera's images' rates is held. Refused, naming the camera, on a \
                             model other than SFMTOOL_PINHOLE. Defaults to false.",
                        ),
                    ),
                    (
                        "rolling_shutter_scanlines",
                        scanlines_schema(
                            "The default for every camera that releases its images' \
                             rolling-shutter rates: whether its sensor reads one row (ROWS) or \
                             one column (COLUMNS) at a time, or UNKNOWN, which solves once with \
                             each, side by side, stops the trailing one once it cannot catch up \
                             and keeps the one with the lower cost, taking up to twice as long. \
                             The setting the rates were solved on is written into the camera. \
                             Omitted, each camera's stored setting, or UNKNOWN where it stores \
                             none; ignored for a camera that does not release its rates.",
                        ),
                    ),
                    (
                        "image_prior",
                        json!({
                            "type": "object",
                            "description":
                                "The widths of the prior that holds each image's intrinsic \
                                 adjustment toward the mean of its camera's images: the focal's \
                                 of the log focal scale ln(1 + focal), read as a fraction, the \
                                 principal point's a fraction of the image's short side, the \
                                 radial correction's in units of the radius over the focal, and \
                                 the rolling-shutter rates' in radians per short side of \
                                 readout. loose is the first round's widths and the most a \
                                 derived width may be (default 0.1 for the focal and the \
                                 principal point, 0.01 for the other two), floor the least \
                                 (default 0.001, and 0.0001 for the other two), and fixed, when \
                                 given, the widths every round runs under, derived from \
                                 nothing. Omitted, each camera's widths are derived from the \
                                 solve.",
                            "properties": {
                                "loose": prior_widths_schema("The first round's widths and the most a derived width may be."),
                                "floor": prior_widths_schema("The least a derived width may be."),
                                "fixed": prior_widths_schema("Widths every round runs under, derived from nothing; null or omitted derives them."),
                            },
                            "additionalProperties": false,
                        }),
                    ),
                    (
                        "free_points_cross",
                        flag(
                            "Solve every free point in inverse depth and store it as a position \
                             or a direction by the point-or-bearing test at the end of the \
                             solve, so a point whose rays give no depth becomes a direction and \
                             a direction whose rays give one a position. Defaults to true; false \
                             keeps each point in the representation it has.",
                        ),
                    ),
                    (
                        "decision_steps",
                        flag(
                            "Run the decision steps between solves, the Bundle Adjust dialog's \
                             'Set aside observations and points that do not fit': the \
                             adjustment runs in passes, each measuring the noise of the \
                             residuals, setting aside the observations and the points that do \
                             not fit at it, taking back those that fit again and re-posing an \
                             image the solve left stuck, until the decisions settle. What is \
                             set aside is kept and listed in the reply. Defaults to false, one \
                             solve over every observation under a loss scale far wider than \
                             the residuals, close to least squares. Send true when the cameras \
                             are already close to right and some observations are bad; leave \
                             it false when cameras may be misplaced, as in an early solve or \
                             after adding points that join two groups of cameras, since the \
                             points that show the error would be set aside as bad.",
                        ),
                    ),
                    (
                        "cameras",
                        json!({
                            "type": "array",
                            "description":
                                "Per-camera overrides of release_focal, release_distortion, \
                                 release_principal_point, release_image_focal, \
                                 release_image_principal_point, release_image_radial_bspline, \
                                 release_image_rolling_shutter and rolling_shutter_scanlines. \
                                 Each entry names a camera by camera_intrinsics_index, the index \
                                 get_camera_intrinsics and get_camera_image report, and states \
                                 what it releases; a field left out takes the call's default. A \
                                 camera no entry names takes the defaults. Refused for an index \
                                 the reconstruction has no camera at, or one named twice. A \
                                 camera no posed image uses is not in the solve, and its release \
                                 is ignored.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "camera_intrinsics_index": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "description": "The camera's index among the reconstruction's cameras.",
                                    },
                                    "release_focal": flag("Solve this camera's focal length. Omit for the call's release_focal."),
                                    "release_distortion": flag("Solve this camera's lens distortion, together with its focal. Omit for the call's release_distortion."),
                                    "release_principal_point": flag("Solve this camera's principal point. Omit for the call's release_principal_point."),
                                    "release_image_focal": flag("Solve each of this camera's images' focal scale. Omit for the call's release_image_focal."),
                                    "release_image_principal_point": flag("Solve each of this camera's images' principal-point offset. Omit for the call's release_image_principal_point."),
                                    "release_image_radial_bspline": flag("Solve each of this camera's images' radial correction. Omit for the call's release_image_radial_bspline."),
                                    "release_image_rolling_shutter": flag("Solve each of this camera's images' rolling-shutter rates. Omit for the call's release_image_rolling_shutter."),
                                    "rolling_shutter_scanlines": scanlines_schema("The scanlines this camera's images' rates are solved on. Omit for the call's rolling_shutter_scanlines."),
                                },
                                "required": ["camera_intrinsics_index"],
                                "additionalProperties": false,
                            },
                        }),
                    ),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Refine every pose and point, holding each lens as it is",
                    json!({ "reconstruction_label": DINO }),
                ),
                example(
                    "Refine every pose and point and each camera's principal point",
                    json!({ "reconstruction_label": DINO, "release_principal_point": true }),
                ),
            ],
        },
        ToolSpec {
            name: "switch_camera_model",
            description: "Switch one camera intrinsics record to a camera model fitted to it, \
                          and install the answer as the reconstruction's next version. Two \
                          forms. The direct form, with camera_intrinsics_index and the fit's \
                          arguments, is a lens-only switch: the new model is fitted to the old \
                          one where the old one is trusted; poses, points, keypoints and \
                          tracks do not move, and the stored errors of the points the camera's \
                          images observe are recomputed. No index moves unless a point edit is \
                          pending, in which case the deleted slots close up first, as \
                          delete_point describes. With camera_model omitted the target is the \
                          camera's own model, which for an SFMTOOL_FISHEYE or SFMTOOL_PINHOLE \
                          camera is a refit of its spline to another coefficient count or \
                          domain end: fitted over the whole new domain and kept monotone, the \
                          domain end kept exactly unless spline_domain_deg is given. This is \
                          how a spline's count or domain changes; bundle_adjust then refines \
                          the coefficients it has. drop_per_image_adjustments drops per-image \
                          parameters first, and the new model is fitted to the camera that \
                          leaves; a kept radial correction or kept rolling-shutter rates on a \
                          target other than SFMTOOL_PINHOLE are refused. Where an \
                          SFMTOOL_PINHOLE camera's switch moves its spline's domain end, each \
                          image's radial correction is refitted to the new domain the way the \
                          camera's curve is. The direct form's reply carries the \
                          version, the Action Log sentence, and fit: the fit's rms and max \
                          pixel distance from the old camera, theta_fit_deg and its source, the \
                          spline domain, the range of incidence angles where the monotonicity \
                          constraint bound, radial_corrections (the images' refitted radial \
                          corrections and the rms and max pixel distance between each image's \
                          curve before and after, or null where none was refitted), and the \
                          median reprojection error of the camera's \
                          observations before and after. A camera model proposal open on the \
                          reconstruction (propose_camera_model) is applied first; cancel it \
                          first to make the direct switch alone. The proposal form, with \
                          proposal: true and none of the fit's arguments, applies the open \
                          proposal as the panel's Apply does: the switch and the \
                          retriangulation of every track the camera's images observe, in one \
                          version. Where the proposal's job already holds that version for the \
                          current generation (its triangulation state is ready) it is \
                          installed at once and the reply is the version; otherwise it runs \
                          on a worker thread, so one still going after 200 ms replies with \
                          running: true and an operation_id instead of the version; on a \
                          reconstruction whose observations carry no inline \
                          keypoints it is the switch alone, and the sentence says why. A \
                          refusal names the camera and the rule.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[
                    (
                        "camera_intrinsics_index",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description": "The camera's index in the reconstruction's camera \
                                            table, as get_camera_intrinsics takes it. Required \
                                            in the direct form; in the proposal form, \
                                            optional and refused unless it is the proposal's \
                                            camera.",
                        }),
                    ),
                    (
                        "camera_model",
                        json!({
                            "type": "string",
                            "description":
                                "The target model, case-insensitive: SFMTOOL_FISHEYE, \
                                 SFMTOOL_PINHOLE or a COLMAP lens model. \
                                 Omit for the camera's own model.",
                        }),
                    ),
                    (
                        "coeff_count",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 32,
                            "description":
                                "The spline coefficient count of a spline target, 0 or 2 to \
                                 32. Omit for the camera's own count when the target is its \
                                 own spline model, and 8 otherwise. Refused for a model \
                                 without a spline.",
                        }),
                    ),
                    (
                        "spline_domain_deg",
                        json!({
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "maximum": 180,
                            "description":
                                "Where a spline target's domain ends, as an incidence angle in \
                                 degrees (below 90 for SFMTOOL_PINHOLE). Omit to keep the \
                                 camera's own in a refit of its spline, and for the far image \
                                 corner otherwise. get_camera_intrinsics reports the outermost \
                                 keypoint's angle to set it from.",
                        }),
                    ),
                    (
                        "theta_fit_deg",
                        json!({
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "maximum": 180,
                            "description":
                                "The largest incidence angle the fit samples. Omit for the \
                                 camera's trusted bound, or its observations' extent for a \
                                 model without one; a refit of a spline samples its whole \
                                 domain. Given, even a refit of a spline is fitted over this \
                                 angle alone.",
                        }),
                    ),
                    ("drop_per_image_adjustments", drop_per_image_adjustments_schema()),
                    (
                        "proposal",
                        flag(
                            "Apply the camera model proposal open on the reconstruction \
                             instead of fitting one: the switch and the retriangulation of the \
                             camera's tracks, as one version. Takes none of the fit's \
                             arguments.",
                        ),
                    ),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Switch camera intrinsics record 0 to an SFMTOOL_PINHOLE model fitted to it",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_intrinsics_index": 0,
                        "camera_model": "SFMTOOL_PINHOLE",
                    }),
                ),
                example(
                    "Apply the camera model proposal open on the reconstruction",
                    json!({ "reconstruction_label": DINO, "proposal": true }),
                ),
            ],
        },
        ToolSpec {
            name: "propose_camera_model",
            description: "Open a camera model proposal on one camera, or refit the one open on \
                          it, exactly as the Camera Intrinsics panel's Switch Model... and its \
                          controls do, and select that camera. The proposal is the camera \
                          fitted to another model, or a spline camera refitted to another \
                          coefficient count or domain end, shown in the panel beside the \
                          current camera before it is applied; it pushes no version. Each \
                          argument takes the default switch_camera_model gives it. A call whose \
                          fit arguments equal the open proposal's keeps it and its generation. \
                          A fit the core refuses still opens a proposal, which carries the \
                          refusal and cannot be applied; an unknown model, or a coeff_count on \
                          a model without a spline, opens nothing. Refused on a busy \
                          reconstruction, on one with no posed image, and while a proposal is \
                          open on another camera of the same reconstruction. A proposal open \
                          on another reconstruction is applied first, as selecting another \
                          reconstruction applies it. The reply is the proposed block \
                          get_camera_intrinsics also reports, which carries the per-image \
                          parameters the camera varies, each with whether it is dropped, \
                          whether the target requires the drop and whether the switch refits \
                          it to a moved spline domain end, the fit with its \
                          radial_corrections, the observation \
                          comparison once the proposal's job has switched the camera, and a \
                          triangulation block whose state is off, pending, ready (with the \
                          preview's counts and lost_points, the points that lose their \
                          position) or refused. The job runs after the reply, so poll \
                          get_camera_intrinsics until triangulation.state is ready for the \
                          generation this call returned. Apply with switch_camera_model \
                          { proposal: true }, drop with cancel_camera_model_proposal; an undo, \
                          a redo or a history jump on the reconstruction drops it, and any \
                          other edit tool naming the reconstruction, a close, or selecting \
                          another reconstruction applies it.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(
                &[
                    (
                        "camera_model",
                        json!({
                            "type": "string",
                            "description":
                                "The target model, case-insensitive. Omit for the camera's own \
                                 model, which for a spline camera is the refit of its spline.",
                        }),
                    ),
                    (
                        "coeff_count",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 32,
                            "description":
                                "The spline coefficient count of a spline target. Omit for the \
                                 camera's own count when the target is its own spline model, \
                                 and 8 otherwise.",
                        }),
                    ),
                    (
                        "spline_domain_deg",
                        json!({
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "maximum": 180,
                            "description":
                                "Where a spline target's domain ends, in degrees. Omit to keep \
                                 the camera's own in a refit of its spline, and for the far \
                                 image corner otherwise.",
                        }),
                    ),
                    (
                        "theta_fit_deg",
                        json!({
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "maximum": 180,
                            "description":
                                "The largest incidence angle the fit samples. Omit for the \
                                 default; given, even a refit of a spline is fitted over this \
                                 angle alone.",
                        }),
                    ),
                    ("drop_per_image_adjustments", drop_per_image_adjustments_schema()),
                    (
                        "preview_retriangulation",
                        json!({
                            "type": "boolean",
                            "description":
                                "Tick (true) or clear (false) the panel's Preview \
                                 retriangulation: the points and surfels of the camera's \
                                 tracks move in the 3D view to where Apply will put them, and \
                                 back when cleared. Omit to leave it as it is; off when a \
                                 proposal opens. Changing it alone keeps the generation.",
                        }),
                    ),
                    (
                        "animate",
                        json!({
                            "type": "boolean",
                            "description":
                                "Whether the preview's blend s moves over about 0.7 s (true, \
                                 the default) or is set to its goal at once (false), so the \
                                 next screenshot after triangulation.state reads ready shows \
                                 the end state. Omit to leave it as it is.",
                        }),
                    ),
                ],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "camera_intrinsics_index",
                        json!({
                            "type": "integer",
                            "minimum": 0,
                            "description": "The camera's index among the reconstruction's \
                                            cameras, as get_camera_intrinsics takes it.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Show camera intrinsics record 0 fitted to SFMTOOL_PINHOLE beside the current model, without applying it",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_intrinsics_index": 0,
                        "camera_model": "SFMTOOL_PINHOLE",
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "cancel_camera_model_proposal",
            description: "Drop the camera model proposal open on one reconstruction, as the \
                          panel's Cancel does. Nothing changes. Refused when none is open on it.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example(
                    "Drop the open camera model proposal",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "convert_to_embedded_patches",
            description: "Change how one reconstruction locates its observations: from a \
                         feature index into a .sift file to a patch frame per point with the \
                         keypoint carried inline. Every point keeps its position and track, \
                         and its index unless a point edit is pending, in which case the \
                         deleted slots close up first, as delete_point describes; its (u, v) \
                         frame uses the mean viewing direction and 7.5x \
                         the median projected keypoint scale as its half-extent. Each observation's keypoint \
                         and each image's identity hash come from its .sift file. The viewer \
                         then renders persistent reference bitmaps from readable photographs \
                         without photometric adaptation. If no photographs can be read, the \
                         conversion still succeeds without bitmaps. One version, and it runs \
                         on a worker thread, so a conversion still going after 200 ms replies \
                         with running: true and an operation_id instead of the version. \
                         Refused on a reconstruction that already carries embedded patches. \
                         Needs the workspace's .sift files where the reconstruction was made.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example(
                    "Change the observations from .sift feature indexes to keypoints stored in the file",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "convert_to_patch_surfaces",
            description: "Give every point of one reconstruction a patch surface that is not \
                          yet measured, as one version: each point unmeasured, every texel of \
                          its patch square included at height 0 and seen by every observation, \
                          at the stored patch bitmaps' resolution, or 24 without them. Each \
                          patch is still its flat square, and refine_all_normals with its \
                          default step, masked_plane_normal, then stores the surface it measures for each point it \
                          turns. Every point keeps its index unless a point edit is pending, in \
                          which case the deleted slots close up first, as delete_point \
                          describes. Reads no file. One version, and it runs on a worker \
                          thread, so a conversion still going after 200 ms replies with \
                          running: true and an operation_id instead of the version. The \
                          version's reply carries values, the counts of the report by name. \
                          Refused on a reconstruction with no patch frames (convert_to_embedded_patches \
                          gives it them) and on one that already holds patch surfaces; \
                          get_scene's patch_surfaces says which.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example(
                    "Give every point an unmeasured patch surface",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "drop_patch_surfaces",
            description: "Discard one reconstruction's patch surfaces, as one version: every \
                          height field, status and visibility row goes, measured surfaces \
                          included, and each patch is its flat square again. Each measured \
                          point's patch bitmap, colour and observation readings are rendered \
                          and read again on its flat square from the photographs; where a \
                          photograph cannot be read, the patch bitmaps are dropped and those \
                          points' readings cleared, and the report and values say which. Every point \
                          keeps its index unless a point edit is pending, as for \
                          convert_to_patch_surfaces. One version, on a worker thread, replying \
                          as convert_to_patch_surfaces does; undo puts the surfaces, bitmaps \
                          and readings back. Refused on a reconstruction that holds no patch \
                          surfaces.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![
                example(
                    "Discard the reconstruction's patch surfaces",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "calibrate_colour_model",
            description: "Calibrate one reconstruction's colour model jointly, as one version \
                          that replaces the model it holds: every image's exposure offset and \
                          channel offsets and every camera's vignetting and response are \
                          fitted together, \
                          with how bright each point's patch is from each side, \
                          from the colours each point's patch has in the photographs, at the \
                          calibration's default settings, as sfm xform \
                          --calibrate-colour-model does. An image the data do not determine is \
                          left not calibrated. Reads the photograph of every image some point \
                          observes; one that cannot be read refuses the run. No point moves \
                          and every point keeps its index unless a point edit is pending, as \
                          for convert_to_patch_surfaces. On a worker thread, replying as \
                          convert_to_patch_surfaces does, with the Action Log's sentence as \
                          report: the images calibrated, the held-out leftover per channel in \
                          stops (also in the version's label) and in stored levels, the \
                          points, observations and rounds it was fitted from, how many points \
                          have a view-direction term, which cameras \
                          keep a vignetting curve and why the others do not, and which \
                          cameras' responses were calibrated and why the others were not. A \
                          run that leaves the model as it was \
                          pushes no version and replies changed: false. Refused on a \
                          reconstruction with no inline keypoints, no patch frames or no posed \
                          image. get_scene's colour_model and get_camera_image's \
                          colour_calibrated read the result.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![example(
                "Calibrate the colour model from the reconstruction's own tracks",
                json!({ "reconstruction_label": DINO }),
            )],
        },
        ToolSpec {
            name: "calibrate_uncalibrated_images",
            description: "Calibrate the images of one reconstruction's colour model that are \
                          not calibrated, as one version: each such image's record is fitted \
                          against the calibrated images that see the same points, and kept \
                          where its standard error is below the held-out leftover of the last \
                          joint calibration in every channel; every calibrated record and \
                          every camera's vignetting and response stay as they are. As sfm xform \
                          --calibrate-colour-model images=uncalibrated does, at the default \
                          settings. Reads the photographs and replies as \
                          calibrate_colour_model does; the report counts the images newly \
                          calibrated, the images left not calibrated with the reasons the \
                          calibration gives (no view that can be compared with calibrated \
                          views, or a standard error not below the leftover) and the images \
                          calibrated already. A run that calibrates no image pushes no version \
                          and replies changed: false. Refused as calibrate_colour_model is, on \
                          a colour model with no calibrated image (calibrate_colour_model \
                          first) and on one whose every image is calibrated.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![example(
                "Calibrate the images added since the last joint calibration",
                json!({ "reconstruction_label": DINO }),
            )],
        },
        ToolSpec {
            name: "drop_colour_model",
            description: "Reset one reconstruction's colour model to the identity model, as \
                          one version: every image not calibrated, every camera with no \
                          vignetting curve and the identity response, and no calibration \
                          record, as sfm xform --drop-colour-model does. Reads no file. On a \
                          worker thread, replying as convert_to_patch_surfaces does, with a \
                          report naming how many images were calibrated, how many cameras had \
                          a curve and how many had a calibrated response, and values with \
                          the same counts by name; undo \
                          puts the model back. Refused on a reconstruction that holds the \
                          identity model.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![example(
                "Drop the reconstruction's colour model",
                json!({ "reconstruction_label": DINO }),
            )],
        },
        ToolSpec {
            name: "clear_inconsistent_colour",
            description: "Clear one reconstruction's inconsistent colour, as one version: \
                          every view of every point is compared, texel by texel and through \
                          the colour model, with what the point's other views agree on, a view \
                          is flagged where it differs by more than the reconstruction's own \
                          near-identical view pairs differ, and a view whose flagged share of \
                          its patch is over its point's limit (0.33 with a patch surface, 0.5 \
                          on a flat patch) is retired: its observation removed, and a point \
                          left with fewer than two observations dropped. A flagged reference \
                          view is chosen again. Writes no visibility bit. At the step's default \
                          settings, as sfm xform --clear-inconsistent-colour does. Reads the \
                          photograph of every image some point observes; one that cannot be \
                          read refuses the run. A bulk edit, so the surviving points are \
                          renumbered where a point is dropped. On a worker thread, replying as \
                          prune_covered_observations does, with the Action Log's sentence as \
                          report: the views retired (also in the version's label), the bar \
                          and the minimum region and what they were read from, the points \
                          whose views were compared through a view-direction term, the views \
                          judged, clean, kept whole and retired, the directions of the flagged \
                          views, the views not judged with their reasons, the points whose \
                          reference view was flagged and the points dropped. A run that changes \
                          nothing pushes no version and replies changed: false. Refused on a \
                          reconstruction whose colour model calibrates no image \
                          (calibrate_colour_model first) and on one with no inline keypoints.",
            kind: Write,
            category: ToolCategory::Editing,
            schema: object(&[], &[("reconstruction_label", edited_label_schema())]),
            examples: vec![example(
                "Retire the views whose colour differs from their point's other views",
                json!({ "reconstruction_label": DINO }),
            )],
        },
    ]
}

/// The `drop_per_image_adjustments` argument `switch_camera_model` and
/// `propose_camera_model` share.
fn drop_per_image_adjustments_schema() -> Value {
    json!({
        "type": "array",
        "items": {
            "type": "string",
            "enum": ["focal", "principal_point", "radial_bspline", "rolling_shutter"],
        },
        "uniqueItems": true,
        "description":
            "The per-image parameters the camera drops before the fit, by the names \
             get_camera_intrinsics lists in per_image_adjustments: each image's own value \
             is set to zero and their mean is folded into the camera (rolling-shutter \
             rates fold nothing), and the new model is fitted to the camera that leaves, \
             so the observation comparison covers what the drop costs. Each has to be one \
             the camera varies. Omit to keep every image's own values. A switch keeps the \
             focal and the principal point on any target; an SFMTOOL_PINHOLE target keeps \
             the rolling-shutter rates and the radial correction, refitting each image's \
             radial correction to the new domain where the switch moves the spline's domain \
             end. A kept parameter the target \
             cannot carry is refused by switch_camera_model, and dropped by \
             propose_camera_model, whose per_image_adjustment_drops list marks it required.",
    })
}

/// The `fit` argument of `retriangulate_point` and `retriangulate_all_points`.
fn retriangulate_fit_schema() -> Value {
    json!({
        "type": "string",
        "enum": ["all_observations", "consensus"],
        "description": "Which of each point's observations the solve reads: every usable one \
                        (all_observations, the default), or those a strict majority of its \
                        track agree on within consensus_px (consensus). The consensus fit keeps \
                        every observation in its track and reports the ones that disagree.",
    })
}

/// The `consensus_px` argument of `retriangulate_point` and
/// `retriangulate_all_points`.
fn consensus_px_schema() -> Value {
    json!({
        "type": "number",
        "exclusiveMinimum": 0,
        "description": "The consensus fit's bound in pixels: how far an observation may \
                        reproject from a place and still agree with it. Read only with fit \
                        consensus. Defaults to 5 times the reconstruction's median noise, the \
                        bound the adjustment in passes sets an observation aside at.",
    })
}
