// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use ToolKind::Write;

pub(super) fn specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "create_bench_cluster",
            description: "Start a cluster-stage track on the bench from a place in one camera \
                          image, and focus it. A cluster is a set of image \
                          patches that register onto one template, with no geometry behind them: \
                          it wants more observations, and set_bench_track_stage \"track\" is \
                          what triangulates it. It is evaluated on a worker as soon as it is \
                          on the bench, and again after every change. Seed it with a pixel (and a \
                          radius_px or an affine shape for the patch), or with a .sift feature, \
                          which carries its own position and shape. The reply names the item the \
                          rest of the bench tools take.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[seed_properties(), vec![("label", new_item_label_schema())]].concat(),
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Start a cluster labelled `ear` at a pixel of `images/dino_dog_toy_03.jpg`, 8 pixels in radius",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_image": "images/dino_dog_toy_03.jpg",
                        "pixel": [1012.0, 734.5],
                        "radius_px": 8.0,
                        "label": "ear",
                    }),
                ),
                example(
                    "Start a cluster from feature 120 of the camera image's .sift file",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_image": "images/dino_dog_toy_03.jpg",
                        "feature": 120,
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "create_bench_track",
            description: "Put one 3D point of the reconstruction on the bench as a track-stage \
                          track, and focus it, so its observations can be judged \
                          one at a time and the result committed back over the point. This is \
                          what Edit on Bench does at the window: the entry on a point's menu \
                          in the 3D viewport and on a feature's menu in Image Detail, and what \
                          double-clicking either of them does. Putting on a point a track \
                          already came from focuses that track rather than putting a second \
                          one on; that pushes no version and replies changed: false, with a \
                          report saying so. A label other than the one that track has is \
                          refused, naming the label it has (rename_bench_item renames it). \
                          When the point \
                          is the viewed point (the selected point, with no item focused on \
                          its node) and Track View's read-only bars differ from the \
                          defaults, the new track takes those bars, and the version label \
                          and report name them. The reply names the item.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[("label", new_item_label_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("point", point_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Put the point at index 42 on the bench as the track `nose`",
                    json!({ "reconstruction_label": DINO, "point": 42, "label": "nose" }),
                ),
            ],
        },
        ToolSpec {
            name: "create_bench_tracks",
            description: "Put many 3D points of one reconstruction on the bench as track-stage \
                          tracks, as one version, which one undo takes back: create_bench_track \
                          for a list. Each entry of points is a point and, optionally, the \
                          label its item goes on under; a label another item holds, or one an \
                          earlier entry's item took, takes the \" (2)\" suffix. A point a track \
                          already came from keeps that track and gets no second one, and a \
                          point named twice counts once. The focus is left where it is: no \
                          item is focused, so focus_bench_item one to edit it. The new track \
                          of the viewed point (the selected point, with no item focused on its \
                          node) takes Track View's read-only bars when they differ from the \
                          defaults, as create_bench_track's does. Every entry is checked first, \
                          and the whole list is refused, changing nothing, for an empty list, \
                          a point the reconstruction does not hold, a label for a point already \
                          on the bench other than the one its track has, and a point named \
                          twice under two labels. The reply's points has one entry per entry \
                          asked for, in order: the point, the item it names, and changed: \
                          false where that item was on the bench already and was not rebuilt. \
                          A call that puts nothing on pushes no version and replies changed: \
                          false.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "points",
                        json!({
                            "type": "array",
                            "items": object(
                                &[("label", new_item_label_schema())],
                                &[("point", point_schema())],
                            ),
                            "description":
                                "The points to put on the bench, each with the label its item \
                                 goes on under when you name one.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Put the points at indexes 42 and 43 on the bench, labelling the first `nose`",
                    json!({
                        "reconstruction_label": DINO,
                        "points": [{ "point": 42, "label": "nose" }, { "point": 43 }],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "create_track_at_pixel",
            description: "Build a track at one pixel of a posed camera image and commit it as a \
                          new point: what Create Track Here does at the window, from Image \
                          Detail's context menu or a Ctrl+Shift click. The track-at-pixel \
                          cascade tries its four members in order, clusters (the \
                          workspace's cluster patches of the node's images), transfer (the neighbouring points' own \
                          keypoints), sweep (a plane through the neighbours) and constellation \
                          (the node's SIFT index), and keeps the first track that passes its \
                          gates. The run first builds what the workspace is missing of the \
                          .sift files, the SIFT index and the cluster patches, which can take \
                          minutes and writes them in the workspace, and fails with the \
                          reason where it cannot have the index or the cluster patches. A \
                          track that is built is put on the bench and focused (one version) \
                          and committed (a second), so one undo takes the point back and \
                          leaves the track on the bench. The reply is commit_bench_track's \
                          (the version, the item and the point by index and id) with the \
                          member that built it. When every member refuses nothing is committed \
                          and the tool error carries the last member's stage and reason, then \
                          each member's in order. Refused in the call for an image that is not \
                          posed, a pixel off the photograph, and a reconstruction whose \
                          observations are .sift feature indexes. It runs on a worker thread \
                          and decodes every photograph, so a run still going after 200 ms \
                          replies with running: true and an operation_id to poll with \
                          get_background_tasks.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[("label", new_item_label_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                    ("pixel", pixel_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Build a track at a pixel of `images/dino_dog_toy_03.jpg` and commit it as a new point",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_image": "images/dino_dog_toy_03.jpg",
                        "pixel": [1012.0, 734.5],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "find_nearby_tracks",
            description: "Find the tracks the photographs agree on near one pixel of a posed \
                          camera image, put every usable one on the bench and commit the new \
                          ones as points, as one version: what Find Nearby Tracks does at the \
                          window, from Image Detail's context menu. The sources run strongest \
                          first and stop once two usable tracks lie within 20 px: the \
                          reconstruction's own points, the node's cluster patches file, guided \
                          matching over the .sift files, and the node's SIFT index; a far-field \
                          sweep of the pixel's own patch runs when they leave its distance open. \
                          The run first builds what the workspace is missing of the .sift \
                          files, the SIFT index and the cluster patches, which can take \
                          minutes and writes them in the workspace, and fails with the \
                          reason where it cannot have the index or the cluster patches. \
                          Guided matching needs the .sift file of every image; where one has \
                          none it is skipped and named in sources. The tracks are grouped into \
                          depth layers, ranked with a confidence that the pixel is on each, \
                          and labelled `<group> <rank><letter>`, `frame_13@412,230 1a` for the \
                          nearest the pixel on the best-ranked layer, which is focused. An \
                          existing point near the pixel goes on the bench as its own track, as \
                          create_bench_track puts it, under its label with ` pt <index>` and \
                          is never committed. A track whose built track has an existing \
                          point's sightings, or those of a track before it, is a duplicate: it \
                          gets no label, stays off the bench, and is counted in duplicates. A \
                          label another item holds takes the \" (2)\" suffix. One undo takes \
                          back the whole find, points and bench items together. The reply \
                          carries the group label, the layers (range, rank, confidence), every \
                          usable track (label, item, point by index and id when committed or \
                          existing, source, layer, rank, confidence, range, pixel in the \
                          queried image, and error when it could not be built or committed) \
                          and what each source did. Finding nothing usable pushes no version \
                          and replies with changed: false and no tracks. Refused in the call \
                          for an image that is not posed, a pixel off the photograph, and, \
                          when committing, a reconstruction whose observations are .sift \
                          feature indexes. It runs on a worker thread and decodes every \
                          photograph, so a run still going after 200 ms replies with running: \
                          true and an operation_id to poll with get_background_tasks.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[
                    (
                        "commit",
                        flag(
                            "Commit the tracks that are not existing points as new points. \
                             Default true; false puts every track on the bench and commits \
                             nothing.",
                        ),
                    ),
                    (
                        "label",
                        json!({
                            "type": "string",
                            "description":
                                "The group label the tracks' labels start with, in place of \
                                 `<image stem>@<x>,<y>`. Something other than whitespace, \
                                 with no control character (newline, tab, NUL).",
                        }),
                    ),
                ],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                    ("pixel", pixel_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Find the tracks near a pixel of `images/dino_dog_toy_03.jpg` and commit the new ones",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_image": "images/dino_dog_toy_03.jpg",
                        "pixel": [1012.0, 734.5],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "focus_bench_item",
            description: "Focus one item on the bench: the item Track View (a track) or \
                          Annotation View (an annotation, of either kind) shows with its Edit \
                          box ticked, and the item a bench tool acts on when it names none. \
                          There is one focused item for the whole viewer, so focusing an item \
                          unfocuses any other, on this bench or another. Not a step: it pushes \
                          no version and writes one Selection row in the Action Log, and a background task on the \
                          reconstruction does not refuse it. It selects the item's \
                          reconstruction and its origin point, or clears the point selection \
                          when the item has none; an annotation item, a \
                          measurement or an edge, instead selects its origin, the stored \
                          annotation it came from, or \
                          clears that selection when it has none, and leaves the point \
                          selection alone. The reply \
                          names the item, with changed: false when it was focused already.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("item", bench_item_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Focus the item `nose`, so Track View edits it",
                    json!({ "reconstruction_label": DINO, "item": "nose" }),
                ),
            ],
        },
        ToolSpec {
            name: "unfocus_bench_item",
            description: "Stop editing: every item stays on its bench and none is focused, which \
                          is Track View's or Annotation View's Edit box cleared. For a track it \
                          selects the item's origin point, or clears the point selection when \
                          the item has none, so the panel shows that point's committed track; an \
                          annotation leaves the selection as it is. It names no \
                          reconstruction, since there is one focused item for the viewer. Not a \
                          step: it pushes no version and writes one Selection row. The reply \
                          names the item it unfocused; with nothing focused, both are null and \
                          changed is false. get_bench then \
                          reports focused_item as null.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(&[], &[]),
            examples: vec![
                example("Leave no bench item focused", json!({})),
            ],
        },
        ToolSpec {
            name: "rename_bench_item",
            description: "Give one item on the bench a label of your own, which is what names it \
                          in every later call, in the Scene tree and in each Action Log row. The \
                          reply carries the new label. A label another item already holds is \
                          refused.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("item", bench_item_schema()),
                    (
                        "label",
                        json!({
                            "type": "string",
                            "description":
                                "The label the item should take. Unique on this bench, and \
                                 something other than whitespace, with no control character \
                                 (newline, tab, NUL).",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Relabel the item `nose` as `nose tip`",
                    json!({ "reconstruction_label": DINO, "item": "nose", "label": "nose tip" }),
                ),
            ],
        },
        ToolSpec {
            name: "discard_bench_item",
            description: "Take one item off the bench. It is a version like any other step, so \
                          undo puts the item back where it was; discarding the focused item \
                          unfocuses it, and the undo does not focus it again. Nothing of \
                          the reconstruction is touched, since nothing on the bench is part of \
                          it.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("item", bench_item_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Take the item `nose` off the bench",
                    json!({ "reconstruction_label": DINO, "item": "nose" }),
                ),
            ],
        },
        ToolSpec {
            name: "add_bench_track_observation",
            description: "Add one observation of a bench track, in a camera image, at the \
                          place the seed names — a pixel, a pixel with a radius_px or an affine \
                          shape, or a .sift feature. It joins out and unpinned, and the \
                          evaluation that first measures it turns it in when it clears the \
                          thresholds. On a track-stage \
                          track the pixel is also its keypoint, so a reading measures it there \
                          and, once it is turned in, a commit writes it without a fit. A second \
                          observation \
                          in an image the track already sees is allowed and is measured like any \
                          other; what it cannot do is be turned in while the other is. The reply \
                          names the index it took.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &{
                    let mut optional = seed_properties();
                    optional.push(("track", bench_track_schema()));
                    optional
                },
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Add an observation of the track `nose` at a pixel of `images/dino_dog_toy_05.jpg`",
                    json!({
                        "reconstruction_label": DINO,
                        "track": "nose",
                        "camera_image": "images/dino_dog_toy_05.jpg",
                        "pixel": [1104.0, 760.0],
                    }),
                ),
                example(
                    "Add an observation of the track `nose` at feature 85 of that image's .sift file",
                    json!({
                        "reconstruction_label": DINO,
                        "track": "nose",
                        "camera_image": "images/dino_dog_toy_05.jpg",
                        "feature": 85,
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "duplicate_bench_item",
            description: "Put a copy of one item on the bench beside it, and focus the copy \
                          — what a second patch over neighbouring ground is started \
                          from, since a patch already fitted to one piece of surface is most of \
                          the way to the piece next to it. The copy carries everything that \
                          describes the geometry and the judgements about it: the stage and its \
                          data, every observation with its keypoint, seed, shape, verdict and \
                          pin, the measurements, and the thresholds. The one thing it does not \
                          carry is the **origin**, so a commit of the copy creates a point rather \
                          than replacing the one the original came from. Its label is the \
                          original's with \" copy\" after it. Omit item for the focused item. \
                          The reply names the copy, which is the handle every later call uses.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[("item", bench_item_schema())],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Put a copy of the item `nose` on the bench, as `nose copy`",
                    json!({ "reconstruction_label": DINO, "item": "nose" }),
                ),
            ],
        },
        ToolSpec {
            name: "translate_bench_patch",
            description: "Move a bench track's patch -- the dot drag on the Image Detail panel's \
                          bench layer with Track View's Lock ticked (a sighting's dot, or the \
                          ghost outline's centre in an image the track has no sighting in), and \
                          the normal-segment drag in either panel and the dot drag in the 3D \
                          viewer. A \
                          track-stage track has one patch and every observation is a view of it, \
                          so this moves the patch and not a sighting: the centre moves, the axes \
                          and the size are kept, and every observation's keypoint is carried in \
                          3D: a keypoint marks where its photograph sees the patch's centre, so \
                          that photograph sees the patch slid across its line of sight onto the \
                          keypoint's ray, and that slid centre moves with the patch and is \
                          projected again. Name where it goes in \
                          exactly one of two ways. `by` is [u, v, n] on the patch's OWN \
                          orthonormal axes, in the reconstruction's scene units: u and v slide it \
                          across its own plane, n moves it along its outward normal, and both \
                          together are allowed. The n part is a statement no sighting can make \
                          -- a sighting says which ray the patch lies along and nothing about how \
                          far down it the surface is -- so it is where a patch's depth is settled, \
                          and the sightings then move by DIFFERENT amounts in their photographs, \
                          that spread being the parallax the old depth was wrong by. Or name a \
                          `pixel` and the photograph it is in, as exactly one of `observation` \
                          (the outline there is the patch slid across its line of sight onto \
                          that sighting's keypoint's ray, and the sighting lands under the pixel) or \
                          `camera_image` (an index or an \
                          .sfmr relative path; the outline there is the patch as it stands, and \
                          its own centre lands under the pixel; it is the only form that reaches \
                          an image the track has no sighting in). Nothing is pinned: where the \
                          patch is says \
                          nothing about whether a sighting belongs to it. A track at infinity \
                          refuses a `by` with an n part, its normal being its own bearing. A \
                          cluster-stage track has no shared geometry -- use \
                          sight_bench_observation there.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            // The two forms exclude each other, so every argument that names
            // where the patch goes is optional here, and the parser
            // (`translate_target`) enforces exactly one form with a sentence
            // that names both spellings.
            schema: object(
                &[
                    ("track", bench_track_schema()),
                    (
                        "by",
                        json!({
                            "type": "array",
                            "items": { "type": "number" },
                            "minItems": 3,
                            "maxItems": 3,
                            "description":
                                "[u, v, n] on the patch's own orthonormal axes, in the \
                                 reconstruction's scene units. Give this or a pixel with \
                                 its observation or camera_image, not both.",
                        }),
                    ),
                    ("observation", observation_schema()),
                    ("camera_image", pixel_view_schema()),
                    ("pixel", pixel_schema()),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Move the patch of the track `nose` 0.01 scene units along its own u axis",
                    json!({ "reconstruction_label": DINO, "track": "nose", "by": [0.01, 0.0, 0.0] }),
                ),
                example(
                    "Move the patch so that observation 0 of the track `nose` sees it at a pixel",
                    json!({
                        "reconstruction_label": DINO,
                        "track": "nose",
                        "observation": 0,
                        "pixel": [1014.0, 736.0],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "sight_bench_observation",
            description: "Put ONE observation's own sighting of a bench track at a pixel, by \
                          hand, leaving every other where it is. At the track stage this writes \
                          its keypoint, which is the pixel a commit writes; at the cluster stage \
                          it moves its seed and keeps its shape. Either way the measurements read \
                          at the old pixel are dropped, because none of them says anything about \
                          the new one, and the observation is pinned: a sighting you placed is \
                          one you have ruled on, so the thresholds leave its verdict alone. The \
                          panel's dot drag is this at the cluster stage, and at the track stage \
                          with Track View's Lock cleared: the fix for one keypoint that settled on \
                          the wrong detail. With the Lock ticked the track stage's dot moves the \
                          whole patch instead (translate_bench_patch), because there the patch is \
                          the thing every sighting is a view of. The Lock is the panel's own \
                          setting and the wire has no copy of it: which of the two tools you call \
                          is the choice it makes. This is also how a walk the last fit refused \
                          is accepted: an observation whose track block carries walked_to (in \
                          get_bench_track) is put there by passing walked_to as the pixel, which \
                          is what Track View's Accept walk does.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("observation", observation_schema()),
                    ("pixel", pixel_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Put the sighting of observation 1 of the track `nose` at a pixel, by hand",
                    json!({
                        "reconstruction_label": DINO,
                        "track": "nose",
                        "observation": 1,
                        "pixel": [1106.5, 758.0],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "shape_bench_observation",
            description: "Give ONE cluster-stage sighting its affine shape outright: the 2x2 map \
                          from the detector's canonical keypoint frame onto that image's pixels, \
                          shear and all. The general form of the two gestures over a \
                          parallelogram, where spin_bench_shape only turns it and \
                          resize_bench_shape only scales it. A shape is a scale rather than a \
                          size, so it is read over the cluster's own radius. The sighting is \
                          re-seeded where it is already drawn and its refinement is dropped, that \
                          having been an answer about the shape it was run at; the verdict is NOT \
                          pinned, because a shape is not a ruling on whether the sighting \
                          belongs. A track-stage track is refused: there the square is the \
                          patch's.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("observation", observation_schema()),
                    ("shape", affine_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Give observation 0 of the cluster `ear` an affine shape",
                    json!({
                        "reconstruction_label": DINO,
                        "track": "ear",
                        "observation": 0,
                        "shape": [[7.1, -0.4], [0.4, 7.1]],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "resize_bench_patch",
            description: "Resize a bench track's patch. Name the size in exactly one of two \
                          ways. `half_length` is a world half-length in the reconstruction's own \
                          units, and `moved_edge` says what becomes of the sightings: named \
                          (\"+u\", \"-u\", \"+v\", \"-v\"), that edge moves and the opposite one \
                          is held, so the centre shifts and every keypoint is carried with it in \
                          3D, as translate_bench_patch carries them; omitted, both edges move \
                          about a held centre and no keypoint moves at all. Either way a \
                          sighting never localized takes the new centre's projection. Or name an \
                          `edge`, a `pixel` and the photograph it is in, which \
                          is the edge drag on the Image Detail panel's bench layer: the pixel is \
                          unprojected onto the plane of the square drawn in that photograph, \
                          parallel to the patch's, so the edge lands there through whatever \
                          distortion the lens has. The photograph is exactly \
                          one of `observation`, whose outline is the patch slid across its line \
                          of sight onto that sighting's keypoint's ray, or \
                          `camera_image`, whose outline is the patch as it stands \
                          (the ghost outline of an image the track has no sighting in). \
                          A patch is square, so a resize is one scale and not two. Nothing \
                          is pinned. A cluster-stage track is refused: use resize_bench_shape.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            // Optional for the reason translate_bench_patch's are: the parser
            // (`resize_target`) enforces exactly one form.
            schema: object(
                &[
                    ("track", bench_track_schema()),
                    (
                        "half_length",
                        json!({
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "description":
                                "The patch's new half-length along both axes, in the \
                                 reconstruction's scene units. Give this or an edge and a \
                                 pixel with its observation or camera_image, not both.",
                        }),
                    ),
                    ("moved_edge", edge_schema()),
                    ("observation", observation_schema()),
                    ("camera_image", pixel_view_schema()),
                    ("edge", edge_schema()),
                    ("pixel", pixel_schema()),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Make the patch of the track `nose` 0.02 scene units across, about its centre",
                    json!({ "reconstruction_label": DINO, "track": "nose", "half_length": 0.01 }),
                ),
                example(
                    "Drag the +u edge of the patch of the track `nose` to a pixel of observation 0",
                    json!({
                        "reconstruction_label": DINO,
                        "track": "nose",
                        "observation": 0,
                        "edge": "+u",
                        "pixel": [1024.0, 734.5],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "resize_bench_shape",
            description: "Resize ONE cluster-stage sighting's parallelogram by putting one edge \
                          of it under a pixel, with the opposite edge left where it is -- the \
                          edge drag on the Image Detail panel's bench layer at the cluster \
                          stage. There is no shared geometry there, so the arithmetic runs in \
                          that image's pixels: the shape is scaled by one scalar, which keeps \
                          whatever anisotropy the detector read, and the sighting moves by half \
                          the change along the dragged edge's own direction, which is what holds \
                          the far edge still. Only that observation is touched. A track-stage \
                          track is refused: its square is the patch's, so use resize_bench_patch.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("observation", observation_schema()),
                    ("edge", edge_schema()),
                    ("pixel", pixel_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Drag the +u edge of observation 0 of the cluster `ear` to a pixel",
                    json!({
                        "reconstruction_label": DINO,
                        "track": "ear",
                        "observation": 0,
                        "edge": "+u",
                        "pixel": [1024.0, 734.5],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "tilt_bench_patch",
            description: "Turn a bench track's patch to face a new outward normal -- the \
                          arrowhead drag in the 3D viewer and in Image Detail, and the other \
                          gesture no sighting can make. A keypoint says which ray the patch lies \
                          along and nothing \
                          about which way the surface under it faces, so this is where the \
                          orientation of a patch is settled. The turn is the least rotation onto \
                          the normal named, about the axis square to the old normal and the new \
                          one, so no spin about the normal comes with it -- that is \
                          spin_bench_patch's. The centre and the half-length do not move, so no \
                          keypoint moves: a keypoint marks where its photograph sees the centre. \
                          The turn stops 80 degrees from any observation's camera, which is \
                          where that photograph would be looking along the surface rather than \
                          at it, and the reply's sentence names the observation that stopped it; \
                          the reply's normal is the unit normal the patch faces after the turn, \
                          which differs from the one named when the turn was stopped. \
                          Nothing is pinned, and a track at infinity is refused: its normal is \
                          its own bearing. The turn drops the patch bitmap, and the live \
                          evaluation renders it again from the photographs as the patch now \
                          faces; once get_bench_track's evaluation reads current, the track \
                          can be committed without a fit.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "normal",
                        json!({
                            "type": "array",
                            "items": { "type": "number" },
                            "minItems": 3,
                            "maxItems": 3,
                            "description":
                                "[x, y, z] in the reconstruction's own coordinates: the outward \
                                 normal the patch should face. Any non-zero length -- only the \
                                 direction is read.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Turn the patch of the track `nose` to face +Z",
                    json!({ "reconstruction_label": DINO, "track": "nose", "normal": [0.0, 0.0, 1.0] }),
                ),
            ],
        },
        ToolSpec {
            name: "spin_bench_patch",
            description: "Turn a bench track's patch about its own outward normal -- the corner \
                          drag on the Image Detail panel's bench layer at the track stage. The \
                          square turns in place, keeping its centre, its size and the face it \
                          shows, so what changes is only which way up it sits and no keypoint \
                          moves; a sighting never localized takes the centre's projection. \
                          That is what makes it a different step from a tilt, \
                          which turns the normal itself. A cluster-stage track is refused: it \
                          has no patch to turn, only one affine shape per sighting, so use \
                          spin_bench_shape.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "angle_deg",
                        json!({
                            "type": "number",
                            "description":
                                "How far to turn, in degrees, positive about the patch's outward \
                                 normal.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Turn the patch of the track `nose` 15 degrees about its normal",
                    json!({ "reconstruction_label": DINO, "track": "nose", "angle_deg": 15.0 }),
                ),
            ],
        },
        ToolSpec {
            name: "spin_bench_shape",
            description: "Turn ONE cluster-stage sighting's parallelogram in its own image's \
                          pixels -- the corner drag on the Image Detail panel's bench layer at \
                          the cluster stage. The shape spins about the sighting and keeps its \
                          size and its shear; the sighting itself does not move, and its \
                          refinement is dropped because that was an answer about the shape it \
                          was run at. A track-stage track is refused: there one patch turns \
                          about its own normal, so use spin_bench_patch.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[
                    ("track", bench_track_schema()),
                    ("observation", observation_schema()),
                ],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "angle_deg",
                        json!({
                            "type": "number",
                            "description":
                                "How far to turn, in degrees, positive from +x toward +y of the \
                                 image raster.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Turn the shape of observation 0 of the cluster `ear` 15 degrees",
                    json!({ "reconstruction_label": DINO, "track": "ear", "observation": 0, "angle_deg": 15.0 }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_observation_verdict",
            description: "Rule on one observation of a bench track by hand, in or out. A \
                          verdict set this way is pinned, which is what leaves it alone when \
                          the thresholds are applied and when the track is evaluated; \
                          unpin_bench_observations hands it back to the thresholds. A track \
                          cannot see one image twice, so turning an observation in while \
                          another observation of the same image is in is refused. A call that \
                          changes nothing, setting the verdict a pinned observation already \
                          has, pushes no version. The reply carries the verdict \
                          and the pin the observation has afterwards.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("observation", observation_schema()),
                    (
                        "verdict",
                        json!({
                            "type": "string",
                            "enum": ["in", "out"],
                            "description":
                                "in: the observation belongs to the track, and a commit writes \
                                 it. out: the track does not keep it; it stays in the list so \
                                 the refusal is visible.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Rule observation 2 of the track `nose` out, which pins it",
                    json!({ "reconstruction_label": DINO, "track": "nose", "observation": 2, "verdict": "out" }),
                ),
            ],
        },
        ToolSpec {
            name: "pin_bench_observations",
            description: "Pin observations of a bench track at the verdicts they have now, \
                          moving none, so the thresholds leave them alone when they are applied \
                          and when the track is evaluated: Track View's pushpin on an unpinned \
                          row, and the Keep heading's pin while no row is pinned. Name one row \
                          with observation, or several with observations, a list of indexes or \
                          \"all\", as one version; exactly one of the two. A call that changes \
                          nothing, a pin of rows all pinned already, pushes no version. The \
                          reply carries the verdict and the pin the observation has \
                          afterwards, or for observations one entry per named row.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[
                    ("track", bench_track_schema()),
                    ("observation", observation_schema()),
                    (
                        "observations",
                        pin_rows_schema("the observations to pin"),
                    ),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Pin observations 0, 1 and 2 of the track `nose` at their verdicts",
                    json!({ "reconstruction_label": DINO, "track": "nose", "observations": [0, 1, 2] }),
                ),
            ],
        },
        ToolSpec {
            name: "unpin_bench_observations",
            description: "Clear the pins on observations of a bench track and hand their \
                          verdicts back to the thresholds: the bars decide the rows together \
                          from their measurements, best score first and one in per image. \
                          Unpinning the row that holds the track's reference \
                          (stage_data.reference_observation) also hands the reference to the \
                          reference-view rule's pick at the next render. A bitmap that names \
                          no row (reference_observation null with a bitmap, a point stored at \
                          -1) is held by no pin, so unpinning hands nothing on there: the \
                          evaluation renders it from the rule's pick whatever the pins, unless \
                          the rule picks no row, where the mean stays. Name one row with \
                          observation, or several with observations, a list of indexes or \
                          \"all\", as one version; exactly one of the two. A call that changes \
                          nothing, an unpin of rows none of which is pinned, pushes no version. \
                          The reply carries the verdict and the pin the observation has \
                          afterwards, or for observations one entry per named row.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[
                    ("track", bench_track_schema()),
                    ("observation", observation_schema()),
                    (
                        "observations",
                        pin_rows_schema("the observations to hand back to the thresholds"),
                    ),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Unpin every observation of the track `nose`, handing their verdicts to the thresholds",
                    json!({ "reconstruction_label": DINO, "track": "nose", "observations": "all" }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_track_reference",
            description: "Make one observation of a track-stage bench track its reference, \
                          the row its patch bitmap is rendered from, and pin it: Track View's \
                          row entry Set as reference. While the row stays pinned every render \
                          renders the bitmap from it, whichever row the reference-view rule \
                          picks; unpinning it with unpin_bench_observations hands the reference \
                          back to the rule. The bitmap the track held is dropped unless the row \
                          was the reference already, and the live evaluation that follows \
                          renders the bitmap from the row and scores every row against it, so \
                          read get_bench_track until evaluation.state is current. Pinning a row \
                          by itself does not make it the reference. Refused at the cluster \
                          stage, for an observation that is out and for one with no keypoint. \
                          A call on the reference already held on a pinned row pushes no \
                          version. The reply carries the observation and was, the reference \
                          the track held before, or null. was names that row whether or not \
                          its bitmap had been rendered yet, so it can name a row for which \
                          get_bench_track reported reference_observation null while the \
                          render was pending.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("observation", observation_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Make observation 1 the reference of the track `nose`",
                    json!({ "reconstruction_label": DINO, "track": "nose", "observation": 1 }),
                ),
            ],
        },
        ToolSpec {
            name: "apply_bench_track_thresholds",
            description: "Set a bench track's bars and turn them into verdicts in one step: \
                          every unpinned observation is judged against them and takes the verdict \
                          they propose, and an observation ruled on by hand is left alone. A bar \
                          the call does not name stays where the track has it. The reply's report \
                          says how many were turned in, turned out, left pinned and left \
                          unmeasured. Track View's threshold boxes are this step: releasing \
                          one applies the nine bars as one version.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[
                    ("track", bench_track_schema()),
                    (
                        "min_zncc",
                        threshold_schema(
                            "The ZNCC a track-stage observation has to reach: the blur-matched \
                             ZNCC of its tile with the stored patch bitmap (blur_matched_zncc). \
                             The bench's default is 0.70. An observation with no \
                             blur_matched_zncc, as one has before the first render of \
                             the bitmap and while an unpin leaves the bitmap to be rendered \
                             again (its reason says which), is not judged and keeps its \
                             verdict. One with a blur_matched_zncc and no seed_shift_px, \
                             because the keypoint localizer could not read it, is judged by \
                             every bar but max_shift_px; one whose ray grazes the patch plane \
                             is turned out whatever its readings.",
                        ),
                    ),
                    (
                        "min_zncc_middle",
                        threshold_schema(
                            "The blur_matched_zncc_middle a track-stage observation has to reach: \
                             the same samples as its blur_matched_zncc, read over only the middle \
                             square of the patch. The bench's default is 0.50; 0 turns the bar \
                             off. An observation with no blur_matched_zncc_middle clears it.",
                        ),
                    ),
                    (
                        "cluster_min_zncc",
                        threshold_schema(
                            "The achieved template ZNCC a cluster-stage observation has to \
                             reach. The bench's default is 0.7.",
                        ),
                    ),
                    (
                        "cluster_min_zncc_middle",
                        threshold_schema(
                            "The zncc_middle a cluster-stage observation has to reach. The \
                             bench's default is 0.7, and 0 turns the bar off. An observation \
                             with no zncc_middle clears it.",
                        ),
                    ),
                    (
                        "max_shift_px",
                        threshold_schema(
                            "How far the correlation peak may sit from where the observation \
                             sits, in patch-grid px: the refinement's drift from the seed \
                             (shift_px) at the cluster stage, seed_shift_px at the track stage. \
                             At the track stage it is also the radius the evaluation looks for \
                             each peak within, so moving it evaluates the track again, how far \
                             from the patch's projection search_bench_track_geometry looks for \
                             it, and how \
                             far fit_bench_track may move a sighting; one it would move further \
                             keeps its place and reports walked_px and walked_to. The bench's \
                             default is 6, the keypoint localizer's own search radius.",
                        ),
                    ),
                    (
                        "max_zncc_self_similarity_radius",
                        threshold_schema(
                            "The largest zncc_self_similarity_radius an observation's own tile \
                             may have, in patch-grid px: how far the tile can slide over itself \
                             and still match, as along a straight edge or over a flat patch. The \
                             radius reads at most 3, which means 3 or more, so 3 turns nothing \
                             out. The bench's default is 2.5. An observation with no reading \
                             clears it.",
                        ),
                    ),
                    (
                        "max_projection_error_px",
                        threshold_schema(
                            "The largest reprojection error an observation may have, in \
                             source-image px: reprojection_error where the track is \
                             triangulated, projection_offset_px before it is. Track stage only. \
                             It judges the point as much as the sighting, so a mis-triangulated \
                             point fails it on every row. The bench's default is 40, and 0 \
                             turns it off. An observation with no reading clears it.",
                        ),
                    ),
                    (
                        "geometry_search_min_relative_zncc",
                        threshold_schema(
                            "The fraction of the track's own self-agreement a view's ZNCC has \
                             to reach for search_bench_track_geometry to add it. It judges no \
                             observation, so moving it changes no verdict. The bench's default \
                             is 0.7, view selection's own.",
                        ),
                    ),
                    (
                        "geometry_search_min_relative_zncc_long_move",
                        threshold_schema(
                            "The fraction a view has to reach as well where \
                             search_bench_track_geometry found the patch further from its \
                             projection than half of max_shift_px, since a match far from the \
                             projection is more likely another piece of surface that looks \
                             alike. It judges no observation either. The bench's default is \
                             0.85.",
                        ),
                    ),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Raise the ZNCC bar of the track `nose` to 0.8 and apply the verdicts it gives",
                    json!({ "reconstruction_label": DINO, "track": "nose", "min_zncc": 0.8 }),
                ),
            ],
        },
        ToolSpec {
            name: "split_bench_track",
            description: "Move the named observations off a bench track onto a second track \
                          beside it, whatever their verdicts were, and answer with the label the \
                          new item took. The half that comes off arrives at the cluster stage: a \
                          split questions the 3D hypothesis fitted to both halves, so carrying it \
                          onto the new half would state it as fact. Splitting off every \
                          observation, or none, is refused.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "observations",
                        json!({
                            "type": "array",
                            "items": { "type": "integer", "minimum": 0 },
                            "description":
                                "Which observations to take off, by their positions in \
                                 get_bench_track's list.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Move observations 3 and 4 of the track `nose` onto a new track",
                    json!({ "reconstruction_label": DINO, "track": "nose", "observations": [3, 4] }),
                ),
            ],
        },
        ToolSpec {
            name: "select_bench_observations",
            description: "Replace the selected observations of the focused bench track: Track \
                          View's highlighted rows, which its Split off N rows button takes and, \
                          when there is exactly one, the 3D viewer draws larger. An empty list \
                          clears them. get_bench_track reports them as selected_observations, \
                          including the ones a person clicked. Only the focused item has \
                          selected observations, so naming another track is refused. Pushes no \
                          version; an undo, a redo or a change of focused item clears them, and \
                          a rename keeps them.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "observations",
                        json!({
                            "type": "array",
                            "items": { "type": "integer", "minimum": 0 },
                            "description":
                                "Which observations to select, by their positions in \
                                 get_bench_track's list. Empty to clear the selection.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Select observations 1 and 2 of the track `nose` in Track View",
                    json!({ "reconstruction_label": DINO, "track": "nose", "observations": [1, 2] }),
                ),
            ],
        },
        ToolSpec {
            name: "commit_bench_track",
            description: "Write a bench track into the reconstruction as one version: its in \
                          observations become the track of a point, over the point it came from \
                          where it came from one and as a new point otherwise. Refused for a \
                          track still at the cluster stage, for one with fewer than two in \
                          observations, and on a reconstruction whose observations are .sift \
                          feature indexes rather than inline keypoints — each in the bench's own \
                          words. The track stays on the bench, seated on the point it wrote, and \
                          that point becomes the viewer's selection; the reply names it by index \
                          and by id. A commit onto a point that already holds exactly this track \
                          writes nothing: it pushes no version and answers changed: false with \
                          that point named as usual.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[("track", bench_track_schema())],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Write the track `nose` into the reconstruction",
                    json!({ "reconstruction_label": DINO, "track": "nose" }),
                ),
            ],
        },
        ToolSpec {
            name: "put_annotation_on_bench",
            description: "Put a stored annotation on the bench and focus it, as a double-click \
                          on its Scene tree Annotations row does, without raising \
                          Annotation View: one version labelled like \
                          \"Put edge #2 on the bench\", the item labelled by its kind and row \
                          (edge #2, with a suffix where another item holds that) and listed \
                          under Bench Annotations. The annotation is selected first. Where an \
                          item on the bench already came from that row, that item is focused \
                          and no version is pushed (changed: false). Allowed on a sift_files \
                          reconstruction, whose bench is view-only. The reply names the item; \
                          get_annotation with item reads it, commit_bench_annotation writes it \
                          back and discard_bench_item takes it off the bench. The step tools \
                          edit it: add_bench_edge_vertex, set_bench_edge_vertex, \
                          set_bench_edge_vertex_tangent, set_bench_edge_vertex_sides, \
                          set_bench_edge_sides, reverse_bench_edge, remove_bench_edge_vertex \
                          and set_bench_annotation_label.",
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
                    "Put stored edge 0 on the bench, as the item `edge #0`",
                    json!({ "reconstruction_label": DINO, "annotation_index": 0 }),
                ),
            ],
        },
        ToolSpec {
            name: "create_bench_edge",
            description: "Start a new edge on the bench and focus it: one version labelled \
                          like \"Put edge from IMG_0042@142,198 on the bench\", the item \
                          holding one vertex at the pixel of the camera image named, with the \
                          tangent and the two side flags given, and labelled edge from <image \
                          stem>@<rounded pixel> (with a suffix where another item holds that); \
                          its own label is edge N, the first N from 1 that no stored edge and \
                          no annotation item holds. tangent is the edge's direction at the \
                          vertex in the image's pixel axes, pointing the way the vertex index \
                          will increase; any finite direction that is not zero is taken and \
                          held as a unit vector. surface_left and surface_right say whether \
                          there is a surface to the left and to the right of the edge there, \
                          a driver's left and right when driving along the tangent on the \
                          image; both are required and at least one is true. The item has no \
                          stored row behind it, so its commit appends one, and a stored edge \
                          has at least two vertices: add_bench_edge_vertex adds the second, \
                          and with Auto-Commit ticked (get_measurement_auto_commit; on by \
                          default) that step writes the edge, or else \
                          commit_bench_annotation does. Refused, in the step's words, \
                          for a pixel outside [0, width) x [0, height) of the image, a \
                          tangent that is zero, both flags false, on a sift_files \
                          reconstruction (view-only bench) and while a background task holds \
                          the node. The reply names the item and carries camera_image, pixel, \
                          tangent as held, surface_left and surface_right, with \
                          auto_commit, committed, which is null, and, with Auto-Commit \
                          ticked, commit_refused, which says that an edge of one vertex is \
                          not stored, or that a camera model proposal is open.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                    ("pixel", pixel_schema()),
                    ("tangent", edge_tangent_schema()),
                    (
                        "surface_left",
                        flag("Whether there is a surface to the left of the edge at the vertex."),
                    ),
                    (
                        "surface_right",
                        flag("Whether there is a surface to the right of the edge at the vertex."),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Start an edge at a pixel of `images/dino_dog_toy_03.jpg`, running to the right with a surface on its left",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_image": "images/dino_dog_toy_03.jpg",
                        "pixel": [1012.0, 734.5],
                        "tangent": [1.0, 0.0],
                        "surface_left": true,
                        "surface_right": false,
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "commit_bench_annotation",
            description: "Write an annotation item into the reconstruction as one version: \
                          the row its origin names at the cursor is replaced, labelled like \
                          \"Committed edge #2 in dino\", and where it names none (the item is \
                          new, or its row was deleted) a row is appended, labelled like \
                          \"Added edge #4 in dino\". Only the annotations change: no point \
                          index moves. Refused, in the step's words, for an edge with fewer \
                          than two vertices, a label the file does not store (the rule is \
                          set_bench_annotation_label's), a \
                          vertex's image past the image set or its pixel outside its image, \
                          on a sift_files reconstruction (view-only bench) and while a \
                          background task or a camera model proposal holds the node. The item \
                          stays on the bench, seated on the row written, which becomes the \
                          selected annotation; the reply names it as annotation, with \
                          annotation_kind, annotation_index and replaced. A commit onto a row \
                          that already holds exactly what the item holds pushes no version \
                          and answers changed: false. Naming no item commits the focused one. \
                          Annotation View's Commit does the same for the item it shows. \
                          With Auto-Commit ticked each step tool of an edge commits the item \
                          already, so this is for an item that holds what its row does not: \
                          one edited with Auto-Commit clear, or whose step's commit was \
                          refused, or whose row was deleted or undone.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[("item", bench_item_schema())],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Write the item `edge #0` into the reconstruction",
                    json!({ "reconstruction_label": DINO, "item": "edge #0" }),
                ),
            ],
        },
        ToolSpec {
            name: "add_bench_edge_vertex",
            description: "Add a vertex to an edge item on the bench: one version labelled \
                          like \"Added vertex 2 of edge #1 at IMG_0042.jpg (412.0, 230.5)\". \
                          With Auto-Commit ticked (get_measurement_auto_commit; on by \
                          default) the item is also committed in the same version, as \
                          commit_bench_annotation does, the label gaining \" and committed \
                          edge #1 in dino\" (or \" and added edge #4 in dino\", as the second \
                          vertex of a new edge does), so one undo takes back both; cleared, \
                          the step leaves the reconstruction alone until \
                          commit_bench_annotation. The reply carries auto_commit, committed \
                          (the row, or null) and, where the commit was refused, \
                          commit_refused, the step then standing on the bench alone. The \
                          vertex is at the pixel of the camera \
                          image named, which may be any image of the reconstruction, whichever \
                          images the other vertices are in. It goes at the end of the edge, or \
                          takes the index vertex, from 1 to the number of vertices, the \
                          vertices from there on each moving up by one; none is added before \
                          vertex 0 (reverse_bench_edge, add at the end, and reverse again \
                          does that). tangent is the edge's direction at the vertex in its \
                          image's pixel axes, pointing the way the vertex index increases, \
                          held as a unit vector. With no tangent the vertex takes the offered \
                          one, worked out from its neighbours in its own image (the direction \
                          from the vertex before it, to the vertex after it, or the bisector \
                          of the two), and the call is refused, saying to pass tangent, where \
                          there is none to offer: no neighbour is in its image at another \
                          pixel, or the edge doubles back there. surface_left and \
                          surface_right are given together or not at all; with neither the \
                          vertex takes the flags of the vertex before it. Refused, in the \
                          step's words, for a pixel outside the image, a tangent that is \
                          zero, both flags false, a vertex index that is 0 or past the number \
                          of vertices, on a sift_files reconstruction (view-only bench) and \
                          while a background task holds the node. The reply names the item \
                          and carries annotation_label, vertex_count, the vertex as the item \
                          holds it (get_annotation's shape) and tangent_from: argument, \
                          previous_vertex, next_vertex or bisector. Naming no item acts on the \
                          focused one.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[
                    ("item", bench_item_schema()),
                    (
                        "vertex",
                        json!({
                            "type": "integer",
                            "minimum": 1,
                            "description":
                                "The index the new vertex takes, from 1 to the number of \
                                 vertices. Omitted, the vertex goes at the end.",
                        }),
                    ),
                    ("tangent", edge_tangent_schema()),
                    (
                        "surface_left",
                        flag("Whether there is a surface to the left of the edge at the vertex. \
                              Given with surface_right or not at all."),
                    ),
                    (
                        "surface_right",
                        flag("Whether there is a surface to the right of the edge at the vertex. \
                              Given with surface_left or not at all."),
                    ),
                ],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                    ("pixel", pixel_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Add a vertex at the end of the focused edge, with its tangent and the flags of the vertex before it",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_image": "images/dino_dog_toy_03.jpg",
                        "pixel": [1100.0, 760.5],
                        "tangent": [1.0, 0.3],
                    }),
                ),
                example(
                    "Add a vertex between vertices 0 and 1 of `edge #0`, taking the offered tangent",
                    json!({
                        "reconstruction_label": DINO,
                        "item": "edge #0",
                        "vertex": 1,
                        "camera_image": "images/dino_dog_toy_03.jpg",
                        "pixel": [1050.0, 745.0],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_edge_vertex",
            description: "Move one vertex of an edge item to a pixel of a camera image: one \
                          version labelled like \"Moved vertex 1 of edge #1 to IMG_0042.jpg \
                          (412.0, 230.5)\". With Auto-Commit ticked the item is committed \
                          with the step, and the reply says so, as add_bench_edge_vertex \
                          does. The vertex keeps its side flags. A move within its image \
                          keeps its tangent unless tangent is given; a move to another \
                          image needs tangent, the edge's direction in that image's pixel \
                          axes, and is refused without it. A vertex already at that image \
                          and pixel, as the file would store the pixel, with the tangent it \
                          has, pushes no version (changed: false). Refused, in the step's \
                          words, for a vertex past the vertices, a pixel outside the image, \
                          a tangent that is zero, on a sift_files reconstruction and while \
                          a background task holds the node. The reply names the item and \
                          carries annotation_label, vertex_count and the vertex as the item \
                          holds it. Naming no item acts on the focused one.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[
                    ("item", bench_item_schema()),
                    ("tangent", edge_tangent_schema()),
                ],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("vertex", edge_vertex_schema()),
                    ("camera_image", camera_image_schema()),
                    ("pixel", pixel_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Move vertex 1 of the focused edge within its image",
                    json!({
                        "reconstruction_label": DINO,
                        "vertex": 1,
                        "camera_image": "images/dino_dog_toy_03.jpg",
                        "pixel": [1104.5, 758.0],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_edge_vertex_tangent",
            description: "Set the tangent of one vertex of an edge item: one version \
                          labelled like \"Set the tangent of vertex 1 of edge #1 to (0.600, \
                          0.800)\". With Auto-Commit ticked the item is committed with the \
                          step, and the reply says so, as add_bench_edge_vertex does. Any \
                          finite direction that is not zero is taken and held as a unit \
                          vector; it is not compared with the neighbouring vertices. To \
                          take the offered tangent, read offered_tangent from \
                          get_annotation with item and pass it here. The tangent the vertex \
                          has already pushes no version (changed: false). Refused, in the \
                          step's words, for a vertex past the vertices and a tangent that \
                          is zero, on a sift_files reconstruction and while a background \
                          task holds the node. The reply is set_bench_edge_vertex's. Naming \
                          no item acts on the focused one.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("vertex", edge_vertex_schema()),
                    ("tangent", edge_tangent_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Point the tangent of vertex 0 of the focused edge down and to the right",
                    json!({ "reconstruction_label": DINO, "vertex": 0, "tangent": [1.0, 1.0] }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_edge_vertex_sides",
            description: "Set the two side flags of one vertex of an edge item: one version \
                          labelled like \"Set the sides of vertex 1 of edge #1 to left and \
                          right\". With Auto-Commit ticked the item is committed with the \
                          step, and the reply says so, as add_bench_edge_vertex does. \
                          surface_left and surface_right say whether there is a surface to \
                          the left and to the right of the edge there, a driver's left and \
                          right when driving along the vertex's tangent on its image; both \
                          are required and at least one is true. The flags the vertex has \
                          already push no version (changed: false). Refused, in the step's \
                          words, for a vertex past the vertices and both flags false, on a \
                          sift_files reconstruction and while a background task holds the \
                          node. The reply is set_bench_edge_vertex's. Naming no item acts \
                          on the focused one.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("vertex", edge_vertex_schema()),
                    (
                        "surface_left",
                        flag("Whether there is a surface to the left of the edge at the vertex."),
                    ),
                    (
                        "surface_right",
                        flag("Whether there is a surface to the right of the edge at the vertex."),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "State a surface on both sides of the edge at vertex 2 of the focused edge",
                    json!({
                        "reconstruction_label": DINO,
                        "vertex": 2,
                        "surface_left": true,
                        "surface_right": true,
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_edge_sides",
            description: "Set the two side flags of every vertex of an edge item at once: \
                          one version labelled like \"Set the sides of edge #1 to right\". \
                          With Auto-Commit ticked the item is committed with the step, and \
                          the reply says so, as add_bench_edge_vertex does. Each vertex's \
                          left and right are its own, along its own tangent on its own \
                          image. Both flags are required and at least one is true. Where \
                          every vertex has those flags already no version is pushed \
                          (changed: false). Refused, in the step's words, for both flags \
                          false, on a sift_files reconstruction and while a background task \
                          holds the node. The reply names the item and carries \
                          annotation_label and vertex_count. Naming no item acts on the \
                          focused one.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "surface_left",
                        flag("Whether there is a surface to the left of the edge at every vertex."),
                    ),
                    (
                        "surface_right",
                        flag("Whether there is a surface to the right of the edge at every vertex."),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "State a surface on the right of `edge #0` along its whole length",
                    json!({
                        "reconstruction_label": DINO,
                        "item": "edge #0",
                        "surface_left": false,
                        "surface_right": true,
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "reverse_bench_edge",
            description: "Put the vertices of an edge item in the opposite order: one \
                          version labelled like \"Reversed edge #1\". With Auto-Commit \
                          ticked the item is committed with the step, and the reply says \
                          so, as add_bench_edge_vertex does. Each vertex's tangent is \
                          negated, so it still points the way the vertex index increases, \
                          and its two side flags are exchanged, so each flag still states \
                          the same side of the edge in the photograph. Reversing twice \
                          gives the item back. Refused on a sift_files reconstruction and \
                          while a background task holds the node. The reply names the item \
                          and carries annotation_label and vertex_count; get_annotation \
                          with item reads the vertices. Naming no item acts on the focused \
                          one.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[("item", bench_item_schema())],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Reverse the focused edge",
                    json!({ "reconstruction_label": DINO }),
                ),
            ],
        },
        ToolSpec {
            name: "remove_bench_edge_vertex",
            description: "Take one vertex out of an edge item: one version labelled like \
                          \"Removed vertex 1 of edge #1\". With Auto-Commit ticked the item \
                          is committed with the step, and the reply says so, as \
                          add_bench_edge_vertex does. The other vertices keep their order, \
                          their tangents and their flags, and each one after it takes the \
                          index one lower. Refused, in the step's words, for a vertex past \
                          the vertices and for the only vertex of an edge (an edge on the \
                          bench keeps at least one; discard_bench_item takes the item off), \
                          on a sift_files reconstruction and while a background task holds \
                          the node. An edge left with one vertex stays on the bench and \
                          cannot be committed until it has two. The reply names the item \
                          and carries annotation_label and vertex_count. Naming no item \
                          acts on the focused one.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("vertex", edge_vertex_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Remove vertex 1 of the focused edge",
                    json!({ "reconstruction_label": DINO, "vertex": 1 }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_annotation_label",
            description: "Set an annotation item's own label, the one the file stores and \
                          the Scene tree's Annotations row shows, as one version labelled \
                          like \"Set the label of edge #1 to \"rim\"\". With Auto-Commit \
                          ticked the item is committed with the step, and the reply says \
                          so, as add_bench_edge_vertex does. It is not the item's bench \
                          label, which rename_bench_item changes. Labels need not be \
                          unique, and the text is kept as given. The label the item has \
                          already pushes no version (changed: false). Refused for a label \
                          that is empty or only white space, has more than 512 characters, or \
                          holds a control character (a newline, a tab, a NUL) or a line \
                          break, on a sift_files reconstruction \
                          and while a background task holds the node. The reply names the \
                          item and carries annotation_label and vertex_count. Naming no \
                          item acts on the focused one.",
            kind: Write,
            category: ToolCategory::Annotations,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "label",
                        stored_label_schema("The annotation's label"),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Label the focused edge `left rim`",
                    json!({ "reconstruction_label": DINO, "label": "left rim" }),
                ),
            ],
        },
        ToolSpec {
            name: "put_measurement_on_bench",
            description: "Put a stored measurement on the bench and focus it, as a double-click \
                          on its Scene tree Measurements row does, without raising Annotation \
                          View or framing the measurement: one version labelled like \"Put \
                          distance #2 on the bench\", the item labelled by its kind and row \
                          (distance #2, with a suffix where another item holds that). The \
                          measurement is selected first. Where an item on the bench already came \
                          from that row, that item is focused and no version is pushed \
                          (changed: false). Allowed on a sift_files reconstruction, whose bench \
                          is view-only: the item can be viewed and every step that edits it is \
                          refused. The reply names the item.",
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
                    "Put distance measurement 0 on the bench, as the item `distance #0`",
                    json!({ "reconstruction_label": DINO, "measurement_index": 0 }),
                ),
            ],
        },
        ToolSpec {
            name: "create_bench_measurement",
            description: "Start a new distance measurement on the bench and focus it, as New \
                          Measurement from Here in Image Detail's context menu does, without \
                          raising Annotation View: one version labelled like \"Put distance \
                          from IMG_0042@142,198 on the bench\", the item holding endpoint A at \
                          the pixel of the camera image named and nothing else, and labelled \
                          distance from <image stem>@<rounded pixel> (with a suffix where \
                          another item holds that); its own label is measurement N, the first \
                          N from 1 that no stored distance measurement and no measurement item \
                          holds. It has no stored row behind it, so its commit appends one, \
                          with endpoint B and the stated distance absent until \
                          set_bench_measurement_endpoint and set_bench_measurement_distance \
                          give them. With Auto-Commit ticked (get_measurement_auto_commit; on \
                          by default) that row is appended in the same version, labelled like \
                          \"Put distance from IMG_0042@142,198 on the bench and added distance \
                          #5 in dino\", and each later step commits the item again. To \
                          start from a 3D point, as the 3D view's point menu does on a \
                          right-click off the point's drawn patch, pass the camera_image and \
                          pixel get_point_reference_pixel gives. Refused, in \
                          the commit's words, for a pixel outside [0, width) x [0, height) of \
                          the image, on a sift_files reconstruction (view-only bench) and while \
                          a background task holds the node. The reply names the item, carries \
                          camera_image and pixel, and carries auto_commit, committed (the row \
                          appended, with measurement_kind, measurement_index and replaced, or \
                          null) and, where the commit was refused, commit_refused with the \
                          sentence.",
            kind: Write,
            category: ToolCategory::Measurements,
            schema: object(
                &[],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("camera_image", camera_image_schema()),
                    ("pixel", pixel_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Start a new measurement with endpoint A at a pixel of `images/dino_dog_toy_03.jpg`",
                    json!({
                        "reconstruction_label": DINO,
                        "camera_image": "images/dino_dog_toy_03.jpg",
                        "pixel": [1012.0, 734.5],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "get_measurement_auto_commit",
            description: "Whether Annotation View's Auto-Commit checkbox is ticked: whether \
                          each set_bench_measurement_* step and create_bench_measurement \
                          commit the measurement item, and each step tool of an edge the \
                          annotation item, into the reconstruction in the same version as \
                          the step. One setting for both kinds. On by default, and it \
                          lives only as long as the session.",
            kind: ToolKind::Read,
            category: ToolCategory::Measurements,
            schema: object(&[], &[]),
            examples: vec![
                example("Read whether Annotation View's Auto-Commit is ticked", json!({})),
            ],
        },
        ToolSpec {
            name: "set_measurement_auto_commit",
            description: "Tick or clear Annotation View's Auto-Commit checkbox, which writes \
                          the same Action Log entry the checkbox does (\"Auto-Commit on\", \
                          \"Auto-Commit off\"). Ticked, each set_bench_measurement_* step and \
                          create_bench_measurement also commit the item in the same version, \
                          and so does each step tool of an edge (add_bench_edge_vertex, \
                          set_bench_edge_vertex and the others) where the edge has two or \
                          more vertices; cleared, they leave the reconstruction alone until \
                          commit_bench_measurement or commit_bench_annotation. Ticking it \
                          commits the focused annotation item, a measurement or an edge, at once \
                          where it holds what its row does not and its commit is \
                          not refused, as the checkbox does. The reply is the document \
                          get_measurement_auto_commit returns, with committed naming the row \
                          that commit wrote, as measurement_kind and measurement_index or as \
                          annotation_kind and annotation_index, with replaced, or null.",
            kind: Write,
            category: ToolCategory::Measurements,
            schema: object(
                &[],
                &[(
                    "enabled",
                    flag("True to commit each step with the item, false to leave steps on the bench."),
                )],
            ),
            examples: vec![
                example(
                    "Clear Auto-Commit, so the steps on measurements and edges leave the reconstruction alone until a commit",
                    json!({ "enabled": false }),
                ),
            ],
        },
        ToolSpec {
            name: "commit_bench_measurement",
            description: "Write a measurement item into the reconstruction as one version, as \
                          Annotation View's Commit does: the row its origin names at the \
                          cursor is replaced, and where it names none (the item's row was \
                          deleted) a row is appended. Only the measurements change: no point \
                          index moves. An endpoint not placed and no stated distance are \
                          written as absent. Refused, in the panel's words, for a label the \
                          file does not store (the rule is set_bench_measurement_label's), \
                          a placed endpoint's image past the \
                          image set or its pixel outside its image, on a sift_files \
                          reconstruction (view-only bench) and while a background task holds \
                          the node. The item stays on \
                          the bench, seated on the row written, which becomes the selected \
                          measurement; the reply names it with replaced. A commit onto a row \
                          that already holds exactly what the item holds pushes no version \
                          and answers changed: false. Naming no item commits the focused one. \
                          With Auto-Commit ticked each set_bench_measurement_* step and \
                          create_bench_measurement commit the item already, so this is for an \
                          item that holds what its row does not: one whose step's commit was \
                          refused, or whose row was deleted or undone.",
            kind: Write,
            category: ToolCategory::Measurements,
            schema: object(
                &[("item", bench_item_schema())],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Write the item `distance #0` into the reconstruction",
                    json!({ "reconstruction_label": DINO, "item": "distance #0" }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_measurement_label",
            description: "Set a measurement item's own label, the text the file stores for \
                          the measurement, as Annotation View's label field does: one bench \
                          version labelled like \"Set the label of distance #2 to \\\"paw \
                          width\\\"\". With Auto-Commit ticked (get_measurement_auto_commit; on by default) the item is \
                          also committed in the same version, as commit_bench_measurement \
                          does, the label gaining \" and committed distance #2 in dino\" (or \
                          \" and added distance #4 in dino\"), so one undo takes back both; \
                          with it cleared the reconstruction is left alone until the item is \
                          committed. The reply carries auto_commit, committed (the row the \
                          item was committed under, with measurement_kind, measurement_index \
                          and replaced, or null) and, where the commit was refused and the \
                          step stands on the bench alone, commit_refused with the sentence. The label is kept as given, and refused where it is \
                          empty or only white space, has more than 512 characters, or holds a \
                          control character (a newline, a tab, a NUL) or a line break; it \
                          is not the item's \
                          name on the bench, which rename_bench_item sets. A label the \
                          item holds already pushes no version (changed: false). Refused on a \
                          sift_files reconstruction (view-only bench) and while a background \
                          task holds the node. Naming no item sets the focused one's. The reply \
                          names the item and carries measurement_label.",
            kind: Write,
            category: ToolCategory::Measurements,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "label",
                        stored_label_schema("The measurement's label"),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Label the item `distance #0` \"toy length\"",
                    json!({ "reconstruction_label": DINO, "item": "distance #0", "label": "toy length" }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_measurement_distance",
            description: "Set a measurement item's stated distance, as Annotation View's \
                          stated distance field does: one bench version labelled like \"Set the \
                          stated distance of distance #2 to 4.2 cm\". With Auto-Commit ticked (get_measurement_auto_commit; on by default) the item is \
                          also committed in the same version, as commit_bench_measurement \
                          does, the label gaining \" and committed distance #2 in dino\" (or \
                          \" and added distance #4 in dino\"), so one undo takes back both; \
                          with it cleared the reconstruction is left alone until the item is \
                          committed. The reply carries auto_commit, committed (the row the \
                          item was committed under, with measurement_kind, measurement_index \
                          and replaced, or null) and, where the commit was refused and the \
                          step stands on the bench alone, commit_refused with the sentence. The distance is a \
                          number with an optional unit suffix, read as the field reads one \
                          (\"12in\", \"30.48 cm\"); a bare \
                          number, or a JSON number, is in the reconstruction's \
                          world_space_unit, or in metres where it has none. Refused, in the \
                          panel's words, for text that does not read, a unit other than mm, \
                          cm, m, in and ft, and a value that is not finite and strictly \
                          positive, on a sift_files reconstruction (view-only bench) and while \
                          a background task holds the node. A distance the item states already \
                          pushes no version (changed: false). Naming no item sets the focused \
                          one's. The reply names the item and carries stated_distance and unit.",
            kind: Write,
            category: ToolCategory::Measurements,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "distance",
                        json!({
                            "description": "The stated distance: a number with an optional \
                                            unit suffix, as text, or a bare number.",
                            "anyOf": [
                                { "type": "string" },
                                { "type": "number" },
                            ],
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "State that the item `distance #0` measures 21.5 cm",
                    json!({ "reconstruction_label": DINO, "item": "distance #0", "distance": "21.5 cm" }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_measurement_endpoint",
            description: "Move one endpoint of a measurement item to a pixel of a camera \
                          image: one bench version labelled like \"Moved endpoint A of \
                          distance #2 to IMG_0004.jpg (412.3, 230.5)\" (\"Set endpoint B of \
                          ...\" for an endpoint not placed). With Auto-Commit ticked (get_measurement_auto_commit; on by default) the item is \
                          also committed in the same version, as commit_bench_measurement \
                          does, the label gaining \" and committed distance #2 in dino\" (or \
                          \" and added distance #4 in dino\"), so one undo takes back both; \
                          with it cleared the reconstruction is left alone until the item is \
                          committed. The reply carries auto_commit, committed (the row the \
                          item was committed under, with measurement_kind, measurement_index \
                          and replaced, or null) and, where the commit was refused and the \
                          step stands on the bench alone, commit_refused with the sentence. Any pixel inside the image is \
                          taken, not only one get_measurement_endpoint_views offers; the \
                          endpoint's point, texel and position follow from the image and \
                          pixel, so none of them is set. Refused, in the commit's words, for \
                          a pixel outside [0, width) x [0, height) of the image, on a \
                          sift_files reconstruction (view-only bench) and while a background \
                          task holds the node. An endpoint at that image and pixel already \
                          pushes no version (changed: false). Naming no item moves the focused \
                          one's. The reply names the item and carries endpoint, camera_image \
                          and pixel.",
            kind: Write,
            category: ToolCategory::Measurements,
            schema: object(
                &[("item", bench_item_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("endpoint", endpoint_schema()),
                    ("camera_image", camera_image_schema()),
                    ("pixel", pixel_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Put endpoint B of the item `distance #0` at a pixel of `images/dino_dog_toy_05.jpg`",
                    json!({
                        "reconstruction_label": DINO,
                        "item": "distance #0",
                        "endpoint": "b",
                        "camera_image": "images/dino_dog_toy_05.jpg",
                        "pixel": [1104.0, 760.0],
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "fit_bench_track",
            description: "Fit a bench track at the stage it is in — the step that MOVES it. At \
                          the track stage it localizes every sighting against the patch, \
                          refines each to sub-pixel, re-triangulates the in ones, re-centres \
                          the patch there and renders the patch bitmap again, the reference \
                          view's tile; at the cluster \
                          stage it is the refinement, which is what a reading is too. Nothing \
                          is dropped by a gate: a sighting that does not belong is turned out \
                          with set_bench_observation_verdict or by the thresholds, not deleted \
                          from the evidence. The fit ends by evaluating its own result, and the \
                          track is then evaluated again like after any other change. Refused for a track stage with fewer than two \
                          in observations, which an evaluation permits. It runs on a worker \
                          thread, so a fit still going after 200 ms replies with running: true \
                          and an operation_id to poll with get_background_tasks instead of the \
                          version it pushed. Needs the photographs, which are decoded on \
                          demand. Whether the track is a point or a bearing is decided by \
                          the point-or-bearing test at the reconstruction's measured \
                          reprojection noise, or at sigma_px when it is given.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[
                    ("track", bench_track_schema()),
                    ("sigma_px", bench_sigma_px_schema()),
                ],
                &[("reconstruction_label", edited_label_schema())],
            ),
            examples: vec![
                example(
                    "Fit the track `nose` and read it back",
                    json!({ "reconstruction_label": DINO, "track": "nose" }),
                ),
            ],
        },
        ToolSpec {
            name: "fit_bench_track_normal",
            description: "Estimate which way a track-stage bench track's patch faces and \
                          turn it there, keeping its centre, by the step that normal \
                          names. grown_plane_normal and masked_plane_normal are Track \
                          View's Grown Plane Normal and Masked Plane Normal, at the \
                          settings those buttons run when params is left out. The \
                          description of op \
                          says what each step is good for. Every step takes the \
                          keypoints it is given and moves none, so fit the track first \
                          where they may be off, and again afterwards to relocalize \
                          them against the turned patch. The \
                          report says what the step found: for grown_plane_normal the \
                          plane's sigma along its weakest and strongest directions, and \
                          when that precision is low; for \
                          masked_plane_normal the Grown Plane stage's turn, the masked \
                          fit's outcome and rounds, its sigma along its weakest and \
                          strongest directions, the member cells, the mask's share of \
                          the patch, the share off the plane, and the masked fit's own \
                          turn. A later masked_plane_normal on the same track in this \
                          session starts from the cells the last one left and skips the \
                          grown-plane stage, unless the call reads the cells with other \
                          params. \
                          On a reconstruction that holds patch surfaces \
                          masked_plane_normal also measures the patch's surface, its \
                          report ends with what it measured, and the track carries the \
                          surface (get_bench_track's stage_data.patch_surface) to \
                          commit_bench_track, which writes it. grown_plane_normal \
                          measures no surface: on a track that \
                          carries a measured surface it leaves the patch its flat \
                          square, unmeasured, also where it leaves the normal unchanged, \
                          and its report ends saying the measured surface was discarded. \
                          Every op's turn stops where any observation's camera would see \
                          the patch past the tilt cap, and the step ends by rendering \
                          its bitmap again and reading the track back. Refused at the \
                          cluster stage, at infinity, and with fewer than two in \
                          observations. Runs on a worker thread and answers as \
                          fit_bench_track does.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: normal_step_object(
                &[("track", bench_track_schema())],
                &[("reconstruction_label", edited_label_schema())],
                None,
            ),
            examples: vec![
                example(
                    "Turn the patch of the track `nose` to its grown-plane normal",
                    json!({
                        "reconstruction_label": DINO,
                        "track": "nose",
                        "normal": { "op": "grown_plane_normal" },
                    }),
                ),
                example(
                    "Turn it to its masked-plane normal, starting from the normal it has",
                    json!({
                        "reconstruction_label": DINO,
                        "track": "nose",
                        "normal": {
                            "op": "masked_plane_normal",
                            "params": { "start": "given" },
                        },
                    }),
                ),
            ],
        },
        ToolSpec {
            name: "set_bench_track_stage",
            description: "Move a bench track between its two representations. \"track\" \
                          triangulates the in observations, fits a patch to them and localizes \
                          each keypoint against it, which is what a commit needs; \"cluster\" \
                          drops the geometry and leaves the patches registering onto one \
                          template, which is what questioning a wrong position looks like. Runs \
                          on a worker thread and answers as fit_bench_track does. Setting \
                          the stage a track is already at changes nothing.",
            kind: Write,
            category: ToolCategory::Bench,
            schema: object(
                &[("track", bench_track_schema()), ("sigma_px", bench_sigma_px_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    (
                        "stage",
                        json!({
                            "type": "string",
                            "enum": ["cluster", "track"],
                            "description": "Which representation the track should be in.",
                        }),
                    ),
                ],
            ),
            examples: vec![
                example(
                    "Triangulate the cluster `ear` into a track",
                    json!({ "reconstruction_label": DINO, "track": "ear", "stage": "track" }),
                ),
                example(
                    "Drop the geometry of the track `nose`, leaving a cluster",
                    json!({ "reconstruction_label": DINO, "track": "nose", "stage": "cluster" }),
                ),
            ],
        },
        ToolSpec {
            name: "search_bench_track_descriptors",
            description: "Ask the node's SIFT index which OTHER photographs hold the patch \
                          around one observation of a bench track, and add each, out and \
                          unpinned, for the evaluation that follows to judge. \
                          It is a constellation query, not a lookup of one descriptor: the \
                          detected keypoints within radius_px of the observation are looked up in \
                          the index, the hits are grouped by image, and an image whose hits agree \
                          on a single affine warp with at least min_inliers of them is found. That \
                          warp applied to the observation's own pixel and shape is the seed the \
                          new observation takes, so it arrives where and at the size the warp \
                          says the patch is. At the track stage each photograph is then searched \
                          for the patch: around the patch's projection where the warp's place is \
                          within the track's max_shift_px of it, and around the warp's place \
                          where it is not or that finds nothing. The observation is put where \
                          the patch is found, or left at the warp's place. The report says how many \
                          moved, how far, and how many were not found. The evaluation that follows \
                          is what scores it. An image the \
                          track already has an observation in is left alone whatever its verdict, \
                          and so is the searched image itself. The run first builds the \
                          .sift files and the SIFT index that the workspace is missing, which \
                          can take minutes and writes them there, and fails with the reason \
                          where it cannot; get_bench reports the index's state under \
                          index_files.sift_index. Runs on a \
                          worker thread and answers as fit_bench_track does.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[
                    ("track", bench_track_schema()),
                    (
                        "radius_px",
                        json!({
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "description":
                                "The constellation's radius around the observation, in the \
                                 searched image's own pixels. Omit for the radius that holds \
                                 about fifty of that image's keypoints, which is the size the \
                                 query is worth asking at: the affine is a first-order \
                                 approximation about the patch centre, so a wider patch buys \
                                 recall and loses the accuracy of the warp.",
                        }),
                    ),
                    (
                        "min_inliers",
                        json!({
                            "type": "integer",
                            "minimum": 3,
                            "description":
                                "Fewest agreeing correspondences an image needs to be found. \
                                 Omit for the query's own bar.",
                        }),
                    ),
                ],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("observation", observation_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Find the other photographs that hold the patch around observation 0 of the track `nose`",
                    json!({ "reconstruction_label": DINO, "track": "nose", "observation": 0 }),
                ),
            ],
        },
        ToolSpec {
            name: "search_bench_track_geometry",
            description: "Ask the reconstruction's GEOMETRY which other photographs see the \
                          patch of a bench track, and add each, out and unpinned. This is the \
                          per-point form of the view expansion sfm embed-patches runs: the \
                          track's patch is projected into every camera of the node, the ones \
                          it does not face or that hold it behind them are dropped, the patch \
                          is looked for in each survivor's photograph within the track's \
                          max_shift_px of its projection, and what the photograph shows there \
                          is scored against a reference fused from \
                          the named observation and the track's in observations. A view is \
                          admitted when that score clears the track's own \
                          geometry_search_min_relative_zncc bar, and, where the patch was \
                          found further than half of max_shift_px from the projection, \
                          geometry_search_min_relative_zncc_long_move as well, so \
                          apply_bench_track_thresholds moves what the next search admits. A \
                          view whose best match is on the edge of the search is refused. The \
                          report says how many of the added moved half a texel or more and how \
                          far, and how many views were refused at the edge. An added \
                          observation arrives where the patch was found, \
                          with the projected patch shape and sweep provenance and no \
                          measurement — the evaluation that follows scores it and turns it in \
                          when it clears the thresholds. An \
                          image the track already has an observation in is left alone whatever \
                          its verdict, so repeating the search changes nothing. Needs the TRACK \
                          stage and a fitted patch; a cluster-stage track has no geometry to \
                          project and is refused. It reads no SIFT index, unlike \
                          search_bench_track_descriptors. Runs on a worker thread and answers \
                          as fit_bench_track does.",
            kind: Write,
            category: ToolCategory::BenchObservationsAndPatches,
            schema: object(
                &[("track", bench_track_schema())],
                &[
                    ("reconstruction_label", edited_label_schema()),
                    ("observation", observation_schema()),
                ],
            ),
            examples: vec![
                example(
                    "Add each photograph the patch of the track `nose` projects into and matches, scored against observation 0",
                    json!({ "reconstruction_label": DINO, "track": "nose", "observation": 0 }),
                ),
            ],
        },
    ]
}

/// The `observations` argument of a pin or an unpin: a list of indexes or
/// `"all"`, in place of `observation`.
fn pin_rows_schema(what: &str) -> Value {
    json!({
        "anyOf": [
            {
                "type": "array",
                "items": { "type": "integer", "minimum": 0 },
            },
            { "type": "string", "enum": ["all"] },
        ],
        "description": format!(
            "In place of observation: {what}, by their positions in get_bench_track's \
             list, or \"all\" for every observation of the track."
        ),
    })
}
