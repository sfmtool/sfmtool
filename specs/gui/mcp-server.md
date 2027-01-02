# SfM Explorer MCP Server

## Purpose

The SfM Explorer MCP server lets an AI agent drive a running SfM Explorer
window. Started with `sfm-explorer --mcp`, the viewer hosts a
[Model Context Protocol][mcp] (MCP) endpoint on a loopback HTTP address, port
8787 unless another is given. An agent connected to it can list the loaded
scene graph, open and close `.sfmr` files, move the selection and the 3D
camera, choose what the Image Detail panel draws over its photograph, arrange
the panels, size and place the window, read the Action Log, edit a loaded
reconstruction and undo or redo the edits, save it, and take a screenshot of
the window or of any panel in it. The endpoint is off unless `--mcp` is given.

It exists so that an agent working on this repository can look at a
reconstruction. Without it an agent can read `.sfmr` files with `sfm inspect`
and read the source, but it cannot see the scene, and looking at the scene is
often the fastest way to find out whether a solve is wrong and where. The
person keeps the window in front of them the whole time and watches it change
as the agent works.

The window itself is part of what the surface drives, because the window is
shared. The agent wants the 3D viewport to fill it before a screenshot and the
Action Log out of the way; the human wants the Action Log in front to see what
the agent just did, and the window back to the size they had it. Both ask for
that in the same vocabulary — one document carrying the window's placement and
the panel arrangement, which is also the file the Panels menu saves — and both
see the result in the Action Log.

The surface is deliberately narrow. The viewer's own invariants
(§ "Addressing", § "Threading") are what it is shaped around, not the other way
round: an edit over the wire is the same `AppState` call the menu makes, so it
is a version in the same history, undoable by whichever of the two did not make
it (§ "Editing reconstruction data").

[mcp]: https://modelcontextprotocol.io/

## Enabling it

Off unless asked for. The flag is on the viewer's own command line, which the
`sfm-explorer` binary reads, and is forwarded by the Python CLI:

```bash
sfm-explorer --mcp scene.sfmr          # default port, 127.0.0.1:8787
sfm-explorer --mcp 9000 scene.sfmr     # explicit port
sfm-explorer --mcp 0 scene.sfmr        # ephemeral port, printed at startup
sfm explorer --mcp 9000 scene.sfmr     # same, through the Python CLI
```

`crates/sfm-explorer/src/cli.rs` recognizes `--mcp`, `--mcp=PORT`, `--mcp PORT`,
`--no-default-layout` ([panel-layout.md](panel-layout.md) § "The default layout
file"), `--demo` ([architecture.md](architecture.md) § "Testing") and `-h` /
`--help`. Any other argument that starts with `-` (apart from a lone `-`) is
refused as an unknown option, a port that is not a number from 0 to 65535 is
refused (after `--mcp=`, or as a word of digits after `--mcp`), and every
remaining argument is a path.
Hand-rolled rather than `clap`: four flags and a list of paths fit in one short
function, and it keeps the viewer's dependency tree as it was. The
following-argument form has to look at what comes next, because
`--mcp scene.sfmr` is the common invocation and means the default port and a
file — so a next argument that is not all ASCII digits (after an optional
`+`, which `--mcp=+80` accepts too) is left alone rather than consumed. A next
argument of digits is always taken as the port, so `--mcp 70000` is refused
rather than read as the default port and a file named `70000`; a file whose
name is all digits is given as `./8080`, or before `--mcp`. The `--help` text
says the same.

On startup the server binds and prints one line to stdout, which is what a
human pastes into a client config:

```
SfM Explorer MCP endpoint: http://127.0.0.1:8787/mcp
```

**A bind failure is fatal and loud.** Two viewers on one port is the common
mistake, and a viewer that silently came up without the endpoint the agent was
told to use is worse than one that refused to start. The message names the port
and suggests `--mcp 0`. Binding happens on the calling thread, before the server
thread is spawned, which is what lets the error reach the caller at all. The
viewer returns it from `run_with_args` as a status-1 `RunError`, which the
binary prints and exits with. It binds before the `winit` event loop is
created, so a failed bind leaves the process's one event loop unused; the
server's wake reaches the event loop's proxy through a slot that is filled once
the loop exists, and a request that arrives before then waits in the channel
for the first frame.

**The window says so.** While the server is live the title carries a suffix —
`SfM Explorer - scene.sfmr [MCP :8787]` — and the Scene panel grows a header
line with the endpoint and a live request count, above the tree and above its
empty state. A window that something else can drive should never look like one
that nothing can. `AppState::mcp` holds the port and the count, so
`AppState::window_title` and the panel read the same thing without either
knowing the transport exists.

### Connecting an agent

For Claude Code, with the viewer already running:

```bash
claude mcp add --transport http sfm-explorer http://127.0.0.1:8787/mcp
```

**The endpoint has to be listening when the client starts, and only then.** A
client does its handshake and fetches `tools/list` once, at startup; a viewer
that was not up yet registers as a failed server with no tools. But because the
transport is stateless — no session, no standing connection, every call a fresh
POST — a viewer restarted afterwards is picked up with no reconnection at all,
since the next call simply lands in the new process. So an agent that has the
tools can own the viewer's lifecycle from then on: end it with `quit`
(§ "`quit`"), rebuild, relaunch on the same port, keep calling. Launching it
detached from the agent's own session is what keeps it alive across the client
restart that registered it in the first place.

**Without a registered client**, `sfm explorer-call TOOL ARGS` calls one tool
from the command line
([explorer-call-command.md](../cli/automation/explorer-call-command.md)).
It checks the call against this catalog and the parse in
[tools.rs](../../crates/sfm-explorer/src/mcp/tools.rs) before it sends it,
through the crate's two public MCP functions, `tool_catalog` and
`validate_tool_call` in
[call_check.rs](../../crates/sfm-explorer/src/mcp/call_check.rs), and
refuses a call to a viewer whose `tools/list` differs from that catalog unless
told to check only the tool name.

## The tool surface

One hundred and forty-six tools. Thirty-four read -- thirty-three that answer with JSON, and
`screenshot`, which closes the loop by handing back a picture -- one hundred and two
write, six send input, two write a file each, one closes reconstructions, and
one quits the viewer. `get_widgets`
and the six input tools, `click`, `hover`, `drag`, `scroll`, `press_key` and
`type_text`, read and press the viewer's widgets the way a person's eyes, mouse
and keyboard do (§ "`get_widgets`", § "`click` / `hover`", § "`drag`",
§ "`scroll`", § "`press_key` / `type_text`"). `quit` ends the viewer, as File ▸
Quit does (§ "`quit`").

Every tool has exactly one category, a heading it is listed under, so a
reader can take the tools a group at a time. The categories are the variants of
`ToolCategory` in [tools.rs](../../crates/sfm-explorer/src/mcp/tools.rs), each
with its title, and `tools/list` reports the tools grouped by category, in the
order of the tables below; within a category they keep the order of the catalog
families. A category is not a field of the advertised tool, since MCP has none
for it: it reaches a reader outside the viewer as `category` in
`sfmtool.explorer.tool_catalog` and as the headings of `sfm explorer-call
--list-tools` ([explorer-call-command.md](../cli/automation/explorer-call-command.md)).

Every tool also has at least one **example**, a call written by hand: a short
caption saying what the call does, and the arguments object. A tool with
several forms has one example for each main form (`clear_selection` one per
scope, `set_view` one for most of its forms), and a tool that takes no
arguments has one with `{}`. The examples are the `examples` field of
`ToolSpec`, written beside each tool's schema in the catalog families, and
they name what the Getting Started solve of the `dino_dog_toy` photographs
holds: its label `20261115-00-solve-dino_dog_toy_1-85`, whose date a reader's
own solve replaces, its camera images by
their `images/dino_dog_toy_NN.jpg` names, and point indexes, pixels and bench
labels that a reader's own solve gives other values to.
`mcp::tests::catalog::every_tool_has_examples_that_its_parser_accepts` fails
on a tool with no example, and on an example that `validate_tool_call`
refuses or that lacks an argument its schema requires, so an example cannot
drift from its tool. Like a category, an example is not on the wire: MCP has
no field for one, and JSON Schema's `examples` keyword in each `inputSchema`
would add every example to every `tools/list` an agent reads, where the
descriptions already say what each argument takes. The examples reach a
reader as `examples` in `sfmtool.explorer.tool_catalog` and under `sfm
explorer-call --schema TOOL`, each example's arguments with their keys in the
order the catalog writes them, at every depth; a tool's `inputSchema` lists its
properties in the order the catalog declares them, as `serde_json` keeps the
order of a `json!` object in this build (its `preserve_order` feature,
[archive-io-crate.md](../formats/archive-io-crate.md) § "JSON bytes have one
spelling").

**Scene and selection**

| Tool | Kind | What it does |
|------|------|--------------|
| `get_scene` | read | The whole scene graph, the selection, and the view state |
| `select_reconstruction` | write | Make one the reconstruction the file- and sequence-shaped panels follow |
| `select_camera_image` | write | Select a camera image — and with it the intrinsics it was shot through |
| `select_camera_intrinsics` | write | Select an intrinsics record |
| `select_point` | write | Select a 3D point |
| `select_annotation` | write | Select a stored annotation, a distance or an edge, as a click on its Annotations row does, or one of its vertices as a click on it in Annotation View does |
| `clear_selection` | write | Drop the selection, wholly or one kind of it |
| `set_reconstruction_display` | write | One reconstruction's eyes, point style, tint, interactivity |
| `set_reconstruction_transform` | write | Set one reconstruction's display transform outright, the identity included |
| `set_reconstruction_transform_from_patch` | write | Set it from the focused item's patch, in one of the four ways the viewport's patch menu offers |
| `bake_reconstruction_transform` | write | Write the display transform into the reconstruction and return it to its own frame, as one version |
| `solo_reconstruction` | write | Draw only one reconstruction, or end the solo |

**Files and versions**

| Tool | Kind | What it does |
|------|------|--------------|
| `open_reconstruction` | write | Load an `.sfmr` into the scene as a new node, always appending, filling in the thumbnails and patch bitmaps the file lacks, on a worker thread |
| `close_reconstruction` | close | Close one reconstruction, or all of them; refused while one being closed has changes that are not on disk, unless forced |
| `get_reconstruction_history` | read | One reconstruction's versions, its cursor, and what a save would find |
| `undo` / `redo` | write | Step one reconstruction's history back or forward a version |
| `jump_to_version` | write | Move its cursor straight to a version |
| `save_reconstruction` | write file | Write the version at the cursor to disk, or with `minimal` a minimal copy of it, with `workspace_path` stating the workspace path it records |
| `save_point_patch` | write file | Write one point of the version at the cursor as a patch file (`.sfmr-patch.json`) at a path, as the point menus' *Save Patch...* does |

**Camera images, intrinsics and points**

| Tool | Kind | What it does |
|------|------|--------------|
| `list_camera_images` | read | One reconstruction's camera images, paginated |
| `list_camera_image_candidates` | read | The photographs `add_camera_images` can add to one reconstruction, as its Add Images dialog lists them, each with the camera the rule chooses |
| `get_camera_image` | read | One camera image: pose, intrinsics, observation stats |
| `get_camera_intrinsics` | read | One intrinsics record, the camera images that use it, and the statistics of their per-image values |
| `get_intrinsic_adjustments` | read | Every camera image of one intrinsics record with its intrinsic adjustment |
| `get_colour_model` | read | What one reconstruction's colour model holds: the last joint calibration's figures, each camera's vignetting and response, and the Colour Model panel's histograms |
| `get_colour_records` | read | Every camera image's part of the colour model, paginated: its offsets, their standard errors, whether it is calibrated, and its connected set |
| `get_colour_residuals` | read | How far each view of each point is from what the colour model predicts for it, paginated, with the Colour Model panel's two histograms of that; computes them where the version has none with *Compute colour residuals*, on a worker thread |
| `get_point` | read | One 3D point: position, colour, RMS reprojection error (`rms_error_px`), patch frame, full track, and the viewed track's evaluation for the viewed point |
| `find_points` | read | The points of one reconstruction that pass bounds on the track table's columns, optionally only those one camera image sees, sorted by a column, a page at a time with the values asked for; computes the columns it lacks with *Find points*, on a worker thread |
| `get_point_reference_pixel` | read | A 3D point's reference pixel, the image and keypoint of its reference observation, which the 3D view's *New Measurement from Here* starts a measurement at and its *Set Endpoint A Here* and *Set Endpoint B Here* set a measurement endpoint to where the right-click was not on the point's drawn patch |

**Annotations**

| Tool | Kind | What it does |
|------|------|--------------|
| `list_annotations` | read | Every annotation one reconstruction stores, the distances and then the edges, each as its Scene tree row shows it: a distance with its reading, an edge with its counts |
| `get_annotation` | read | One annotation whole, a stored one or an item on the bench read live: its label and vertices, a distance's with each endpoint's resolution or refusal, its result and the median line, an edge's with each tangent and two side flags |
| `get_measurement_scale` | read | The scale one reconstruction's distance measurements give it in a physical unit, as the Scale to Median Measurement dialog shows it: the median factor, its statistics, each measurement's factor, and the ones that give none |
| `get_distance_endpoint_views` | read | The other images that show the place one endpoint of a distance item names, as Annotation View's *Switch image…* popup lists them |
| `get_edge_vertex_views` | read | The other images that show the place one vertex of an edge item is at, each with the edge's direction there, as the same popup lists them |
| `scale_reconstruction_to_median_measurement` | write | Scale the reconstruction to a physical unit by the median of its distance measurements' factors, as one version, leaving the 3D view where it is |
| `delete_annotation` | write | Delete one stored annotation from the reconstruction, the rows of its kind after it renumbered |
| `put_annotation_on_bench` | write | Put a stored annotation on the bench and focus it, or focus its item where it is on the bench already |
| `create_bench_distance` | write | Start a new distance item on the bench with endpoint A at a pixel of a camera image, and focus it, appending it as a new row in the same version while Auto-Commit is ticked |
| `create_bench_edge` | write | Start a new edge on the bench with one vertex, at a pixel of a camera image with its tangent and two side flags, and focus it |
| `commit_bench_annotation` | write | Write an annotation item into the reconstruction: its origin's row replaced, or a row appended |
| `get_annotation_auto_commit` | read | Whether Annotation View's Auto-Commit is ticked, which commits each step on an annotation item with it |
| `set_annotation_auto_commit` | write | Tick or clear Annotation View's Auto-Commit; a tick commits what the focused annotation item holds uncommitted |
| `set_bench_annotation_label` | write | Set an annotation item's own label, the one the file stores, as a step committed with the item while Auto-Commit is ticked |
| `set_bench_stated_distance` | write | Set a distance item's stated distance from a number with an optional unit, as a step committed with the item while Auto-Commit is ticked |
| `set_bench_distance_endpoint` | write | Move one endpoint of a distance item to a pixel of a camera image, as a step committed with the item while Auto-Commit is ticked |
| `add_bench_edge_vertex` | write | Add a vertex to an edge item, at the end or between two vertices, with its tangent given or worked out from its neighbours, as a step committed with the item while Auto-Commit is ticked |
| `set_bench_edge_vertex` | write | Move one vertex of an edge item to a pixel of a camera image, as a step committed with the item while Auto-Commit is ticked |
| `set_bench_edge_vertex_tangent` | write | Set the tangent of one vertex of an edge item, as a step committed with the item while Auto-Commit is ticked |
| `set_bench_edge_vertex_sides` | write | Set the two side flags of one vertex of an edge item, as a step committed with the item while Auto-Commit is ticked |
| `set_bench_edge_sides` | write | Set the two side flags of every vertex of an edge item, as a step committed with the item while Auto-Commit is ticked |
| `reverse_bench_edge` | write | Put the vertices of an edge item in the opposite order, each tangent negated and its flags exchanged, as a step committed with the item while Auto-Commit is ticked |
| `remove_bench_edge_vertex` | write | Take one vertex out of an edge item, as a step committed with the item while Auto-Commit is ticked |

**Editing a reconstruction**

| Tool | Kind | What it does |
|------|------|--------------|
| `delete_point` | write | Delete one 3D point and its track |
| `delete_points` | write | Delete many 3D points of one reconstruction and their tracks, as one version |
| `retriangulate_point` | write | Re-solve one 3D point from its own observations at the poses and lenses the reconstruction holds, by every observation or by the consensus fit (`fit`) |
| `retriangulate_all_points` | write | Re-solve every 3D point the same way, on a worker thread |
| `refit_all_points` | write | Fit every 3D point to the render of its reference observation and commit it, as Track View's Fit and Commit do for one track, on a worker thread |
| `get_choice_settings` | read | The settings of one alternative of a tool's setting that is a choice, such as one op of `normal`: each one's type, range, default, unit and description, with the groups of settings inside it by name |
| `refine_all_normals` | write | Turn every finite 3D point's patch to the normal the step `normal` names finds (masked-plane by default) and commit it, as Track View's button for the step and Commit do for one track, on a worker thread |
| `fill_surface_gaps` | write | Add a measured patch between each pair of neighbouring patch surfaces that look like one surface and overlap little, as new points after the reconstruction's own, with the run's settings, on a worker thread |
| `get_fill_surface_gaps_report` | read | The report of the `fill_surface_gaps` run behind the version one reconstruction is at: its counts, and its fill-ins, the one that agrees worst with a neighbour first, a page at a time, under the indexes of the version at the cursor |
| `expand_all_track_views` | write | Add to every 3D point an observation in each image that sees its patch and that its track's thresholds take in, as Track View's Geometry Search and Commit do for one track with every observation kept, with the settings of the op Expand All Track Views, on a worker thread |
| `get_op_values` | read | What the run of `refine_all_normals`, `expand_all_track_views`, `prune_covered_observations`, `resect_camera_image`, `convert_to_patch_surfaces`, `drop_patch_surfaces`, `drop_colour_model`, `fill_surface_gaps`, `build_patch_cover`, `calibrate_colour_model` or `calibrate_uncalibrated_images` that made one version of a reconstruction reported: the values of the whole run, and the records of the points the call names |
| `prune_covered_observations` | write | Retire every observation a finer one covers, and drop the points left with too few, on a worker thread |
| `build_patch_cover` | write | Replace every point with a patch cover, a few patches, each as large as the photographs agree on one surface, that together cover what they can of the photographs, with the settings of the op Build Patch Cover, on a worker thread |
| `delete_camera_image` | write | Delete one camera image, its observations, and any track left with none |
| `move_camera_image` | write | Put one camera image at a pose, as one version of its reconstruction |
| `resect_camera_image` | write | Re-estimate one image's pose as the node's next version, on a worker thread, building the cluster patches it reads where the workspace has none |
| `add_camera_image_to_tracks` | write | Add one image's observations of the points it sees, as the node's next version, on a worker thread |
| `add_camera_images` | write | Append photographs of the workspace to one reconstruction as images without poses, as the node's next version, on a worker thread |
| `sort_camera_images_by_name` | write | Put one reconstruction's images in the image name order, as the node's next version, every image index renumbered |
| `switch_sift_extraction_to_sfmtool` | write | Have one reconstruction that records another feature tool record `sfmtool` with its default options, as its next version, so that the steps extract the `.sift` files they need; extracts nothing itself |
| `bundle_adjust` | write | Refine every pose and point of one reconstruction, on a worker thread |
| `switch_camera_model` | write | Switch one camera to a model fitted to it, or refit its spline to another count or domain, as one version; or apply the open camera model proposal, retriangulating the camera's tracks |
| `propose_camera_model` | write | Open or refit a camera model proposal on one camera, as the Camera Intrinsics panel's *Switch Model…* does; no version |
| `cancel_camera_model_proposal` | write | Drop the camera model proposal open on one reconstruction; no version |
| `convert_to_embedded_patches` | write | Change one reconstruction's observations from `.sift` feature indexes to inline keypoints against a patch frame, on a worker thread |
| `convert_to_patch_surfaces` | write | Give every point of one reconstruction an unmeasured patch surface, on a worker thread |
| `drop_patch_surfaces` | write | Discard one reconstruction's patch surfaces, measured ones included, rendering those points again on the flat square, on a worker thread |
| `calibrate_colour_model` | write | Calibrate one reconstruction's colour model jointly from its photographs, with the settings of the op Calibrate Colour Model, as one version, on a worker thread |
| `calibrate_uncalibrated_images` | write | Calibrate the images of one reconstruction's colour model that are not calibrated, against its calibrated records, with the settings of the op Calibrate Images Not Calibrated, as one version, on a worker thread |
| `drop_colour_model` | write | Reset one reconstruction's colour model to the identity model, as one version, on a worker thread |
| `clear_inconsistent_colour` | write | Judge every view of one reconstruction by colour through its colour model and retire the views that differ over too much of their patch, as one version, on a worker thread |

**The bench**

| Tool | Kind | What it does |
|------|------|--------------|
| `get_bench` | read | One reconstruction's bench: every item on it, and the focused item when it is on that bench |
| `get_bench_track` | read | One track on the bench: its stage, thresholds and every observation |
| `create_bench_cluster` | write | Start a cluster-stage track from a place in one camera image |
| `create_bench_track` | write | Put a 3D point on the bench as a track-stage track |
| `create_bench_tracks` | write | Put many 3D points of one reconstruction on the bench as track-stage tracks, as one version, focusing none |
| `create_track_at_pixel` | write | Build a track at a pixel of one camera image, put it on the bench and commit it as a new point, on a worker thread: Image Detail's *Create Track Here* |
| `find_nearby_tracks` | write | Find the tracks near a pixel of one camera image, put every usable one on the bench and commit the new ones as points, as one version, on a worker thread: Image Detail's *Find Nearby Tracks* |
| `focus_bench_item` | write | Focus one item, the item Track View (a track) or Annotation View (an annotation) shows for editing; no version |
| `unfocus_bench_item` | write | Leave no item focused, every item staying on its bench: Track View's or Annotation View's Edit box cleared; no version |
| `rename_bench_item` | write | Give one item a label of your own |
| `discard_bench_item` | write | Take one item off the bench |
| `duplicate_bench_item` | write | Put a copy of one item on the bench beside it |
| `split_bench_track` | write | Move some observations onto a second track beside this one |
| `commit_bench_track` | write | Write a bench track into the reconstruction |
| `set_bench_track_stage` | write | Move a track between its cluster and track representations, on a worker thread |

**Bench track observations and patches**

| Tool | Kind | What it does |
|------|------|--------------|
| `add_bench_track_observation` | write | Add an observation of a bench track, in one camera image, unpinned and `out` until its first evaluation takes it in; on a track-stage track the pixel is its keypoint, so it commits without a fit |
| `translate_bench_patch` | write | Move the patch, on its own axes or to a pixel; every sighting follows |
| `sight_bench_observation` | write | Put one observation's own sighting at a pixel, by hand; the Image Detail dot with Track View's Lock cleared |
| `shape_bench_observation` | write | Give one cluster sighting its affine shape outright |
| `resize_bench_patch` | write | Size the patch, by a world half-length or by an edge under a pixel |
| `resize_bench_shape` | write | Put one edge of a cluster sighting's parallelogram under a pixel |
| `tilt_bench_patch` | write | Turn the patch to face a new outward normal, no further than its observations can see |
| `spin_bench_patch` | write | Turn the patch about its own outward normal |
| `spin_bench_shape` | write | Turn one cluster sighting's parallelogram in its image's pixels |
| `set_bench_observation_verdict` | write | Rule on one observation by hand, in or out, which pins it |
| `pin_bench_observations` | write | Pin one observation, a list of them or `"all"` at the verdicts they have, moving none, as one version |
| `unpin_bench_observations` | write | Clear the pins on one observation, a list of them or `"all"` and hand their verdicts back to the thresholds, as one version |
| `set_bench_track_reference` | write | Make one observation the track's reference, the row its patch bitmap is rendered from, and pin it: Track View's *Set as reference* |
| `apply_bench_track_thresholds` | write | Set a track's bars and paint the verdicts they propose; Track View's threshold boxes are this step on their release |
| `select_bench_observations` | write | Replace the selected observations of the focused item: Track View's highlighted rows |
| `fit_bench_track` | write | Localize, re-triangulate and re-render the bitmap of a bench track, then read it back, on a worker thread |
| `fit_bench_track_normal` | write | Turn a track-stage bench track's patch to the normal the step `normal` names finds (one of the two normal ops, with any of its settings), keeping its centre, then read it back, on a worker thread |
| `search_bench_track_descriptors` | write | Find the photographs holding the patch around one observation, and add each, unpinned and `out`, on a worker thread |
| `search_bench_track_geometry` | write | Project a track's surfel into every camera, and add each photograph that matches it, unpinned and `out`, on a worker thread |

**Display and view**

| Tool | Kind | What it does |
|------|------|--------------|
| `get_image_detail_display` | read | The Image Detail panel's controls — the feature overlay and its filters, and the intrinsics layer — as one document |
| `get_image_detail_view` | read | Where that panel is looking: the photograph, the zoom, the rectangle of it on screen, the pyramid level drawn and the tiles still to draw |
| `get_viewer_3d_display` | read | The 3D viewport's display controls — the HUD's layer toggles, sizes, Maintain Z-up and the rest of its checkboxes and sliders — as one flat document |
| `get_track_table_query` | read | The Track Table panel's query — its bounds, sort, columns shown, *Seen in selected image* box and *Filter the 3D view* — as one document, with the reconstruction it applies to |
| `set_image_detail_display` | write | Change any of the Image Detail panel's controls, leaving the rest alone |
| `set_image_detail_view` | write | Point that panel at a pixel, a rectangle, a point's observation, a feature, a bench observation, or the whole photograph |
| `set_viewer_3d_display` | write | Change any of the 3D viewport's display controls, leaving the rest alone |
| `set_track_table_query` | write | Change any field of the Track Table panel's query, leaving the rest alone, and open the panel when it is closed |
| `set_view` | write | Frame the scene, look through a camera image, bring a point or a bench observation to the middle of the view, set the viewport camera outright, or move, turn and orbit it from where it stands |

**Window and panels**

| Tool | Kind | What it does |
|------|------|--------------|
| `get_window_layout` | read | The window's placement and the panel arrangement as one document, the live window block, and each panel's open state |
| `set_window_layout` | write | Apply a window layout document: the window portion, the panel portion, or both |
| `show_panel` | write | Open a panel at its home position, or raise it if it is open |
| `hide_panel` | write | Close a panel |
| `quit` | quit | Close the window and end the viewer, as File ▸ Quit does; refused while a reconstruction has changes that are not on disk, unless forced |

**Background tasks and the Action Log**

| Tool | Kind | What it does |
|------|------|--------------|
| `get_action_log` | read | What has happened in the viewer, from a revision onward, filtered by who did it, optionally with each row's stages |
| `get_timing_detail` | read | Whether the detailed stages of an operation are being recorded |
| `set_timing_detail` | write | Record the detailed stages of an operation, or stop |
| `get_background_tasks` | read | What each background queue is running, how far along it is and what it has spent its time on, what waits in each queue, and what each queue's last task cost; or one task by its id |
| `cancel_background_tasks` | write | Stop the tasks named, or every task running on a worker or waiting for one, when they can be stopped |

**Screenshots and input**

| Tool | Kind | What it does |
|------|------|--------------|
| `screenshot` | observe | PNG of the window, or of one panel, optionally cropped and with its widget listing |
| `get_widgets` | read | Every widget drawn in the window or one panel, with its rectangle, role, name and state, and the dialogs and menus open above the dock |
| `click` | input | Press and release a mouse button at a point of the window or a panel, or on a widget from a listing, as a person's mouse does, and report what was under the pointer and the dialogs and menus open after it |
| `hover` | input | Move the pointer to a point or a widget and leave it there |
| `drag` | input | Press a mouse button at the first point of a path, move through the rest one point per frame with the button held, and release at the last |
| `scroll` | input | Move the pointer to a point or a widget and turn the mouse wheel or move two fingers on a trackpad there, with modifiers |
| `press_key` | input | Press and release one key, with modifiers, optionally with the pointer moved over a panel first |
| `type_text` | input | Type a string into the focused text input or number box, or into one named by its widget id |

Every tool is annotated: the thirty-three reads that answer with JSON and `screenshot` carry
`readOnlyHint: true`, the one hundred and two writes `destructiveHint: false` (none of them
deletes or overwrites a file the person made or loses a change no undo brings
back: `set_window_layout` changes the window and the dock, not the layout file the
menu saves; an **edit** makes a new version of a loaded value, which the human can
undo. None of them is for writing files on disk, though a step that reads the index files
first writes those that the workspace is missing, which can be built again from the
photographs), and every one of them
`openWorldHint: false`. Every `inputSchema` is closed (`additionalProperties:
false`).

**Ten tools are annotated `destructiveHint: true`**, and a client that
treats a destructive tool differently, with a confirmation or a stricter
policy, should treat these ten differently and none of the others:

- **`save_reconstruction`** and **`save_point_patch`**, the two tools whose
  `ToolKind` is `Save`. They are the only calls that name a file and can
  overwrite what no undo brings back.
- **The six input tools**, `click`, `hover`, `drag`, `scroll`, `press_key`
  and `type_text`, whose `ToolKind` is `Input`. Each does no more than press
  what a person could press, but what it presses is decided by the widget it
  lands on, and that includes the viewer's own destructive items: a click on File ▸
  Save writes the file as a person's click does, File ▸ Quit closes the viewer,
  and an item that opens a file chooser (`Open...`, `Save As...`, the Panels
  menu's `Save Layout...` and `Load Layout...`) stops the GUI thread until the
  human answers it, so every call waits behind it (§ "Non-goals"). A sequence
  of them can reach anything the menus can, so the annotation is on each call
  rather than on the few that land on those items.
- **`quit`**, the one tool whose `ToolKind` is `Quit`. It ends the viewer, and
  with `force_quit_no_confirmation_no_save` it loses every change that is not
  on disk.
- **`close_reconstruction`**, the one tool whose `ToolKind` is `Close`. It
  unloads reconstructions and leaves their files where they are, but with
  `force_close_no_confirmation_no_save` it loses the changes of the nodes it
  closes that are not on disk, and no undo brings back a node that is gone.
  Without the argument it is refused where it would lose a change, as `quit`
  is, so the annotation says what the call can do once forced, as `quit`'s
  does.

### The wire vocabulary

One rule, applied without exception: **one entity, one spelled-out word, in tool
names, arguments and reply fields alike.** No abbreviations, and no word that
names two things.

That costs a few characters per call and buys the only thing that matters here
— an agent reading `tools/list` can tell what a tool addresses without reading
prose, and a human reading the agent's transcript can tell what it did. Tool
names and argument names *are* the API: they live in client configs and in the
prompts people write against them, so a name is far more expensive to change
than to choose. `mcp::tests::catalog::the_wire_vocabulary_holds_across_the_catalog`
asserts the rule over the whole catalog rather than leaving it to review.

#### `reconstruction`

One loaded `.sfmr` is a **reconstruction**, spelled in full everywhere on the
wire — `open_reconstruction`, `close_reconstruction`, `select_reconstruction`,
`set_reconstruction_display`, and the `"reconstruction_label"` argument every
reconstruction-scoped tool takes. It is the word the domain uses, and it stays
unambiguous however the scene graph grows.

The Scene Graph panel calls each one a *node*, and that word stays in this
spec's prose wherever the subject really is that tree. On the wire it would name
a presentation rather than the thing, and a nested scene graph would want it
back. The Rust side likewise keeps its own names (`ReconId`, `SceneNode`,
`AppState::scene`); only the wire is normalized.

#### `camera_image` and `camera_intrinsics`

Two things in a `.sfmr` answer to the everyday word "camera", and the wire
vocabulary gives each its own name:

| Wire name | What it is | Where it lives |
|-----------|------------|----------------|
| `camera_image` | One **posed view** — extrinsics, a frustum, an image quad | inside a reconstruction (`SfmrImage`) |
| `camera_intrinsics` | One **lens** — model, size, distortion; shared by any number of camera images | inside a reconstruction (`CameraIntrinsics`) |
| `image` | *Reserved.* A picture that is not in a reconstruction | — not implemented — |

The first two are the Scene Graph panel's own two sibling groups under a node,
**Camera Images** and **Camera Intrinsics**; `SceneNode::show_camera_images` is
named for that distinction on purpose. The wire vocabulary follows the
**panel's** words rather than the Rust type names (`ImageRef`, `CameraRef`,
`AppState::selected_camera`), because the panel is what the human is looking at
while the agent works, and the two of them have to be able to talk about the
same thing.

**The third row is a reservation.** The flow this viewer is built toward is:
open a reconstruction, load a folder of *further* images that are not in it,
browse them, and resect the good ones in — and the machinery is half there
already, since `Resect Image` estimates a pose against the clusters of a
cluster-patches file, which reach keypoints the reconstruction never assigned
to the image. Once loose images are loadable, two
kinds of picture live in the same panel at the same time, and each needs its own
word.

So the posed one takes the compound: `list_camera_images`, `get_camera_image`,
`select_camera_image`. The bare `list_images` / `get_image` / `select_image` are
held for the pictures with no pose yet (§ "Loose images, and the names held for
them"), and cost six characters to keep free.

#### `panel`

One docked view is a **panel** — the word the Panels menu and
[panel-layout.md](panel-layout.md) use, several hundred times over, against a
handful of "pane". A panel has one handle, its name, so the argument spells
both: **`panel_name`**, by the rule below that makes a reconstruction's
argument `reconstruction_label`.

The twelve names are the layout file's, and there is no second spelling of them
anywhere: `scene`, `background_tasks`, `viewer_3d`, `image_browser`,
`image_detail`, `track_view`, `annotation_view`, `camera_intrinsics`, `action_log`,
`edit_history`, `track_table`, `colour_model` (`Tab::wire_name`). An unknown name is refused with a message
listing all twelve (`Tab::all_wire_names`), and that includes a name no panel
carries any more: `point_track`, `track_edit` and `background_task` are refused
like any other unknown name, with no alias. `Tab` stays the Rust name — it is
`egui_dock`'s word for the thing in a node, and the code is not the wire.

**`window_layout`** is the whole document — the window's placement and the panel
arrangement — and **`layout`** is its panel section, so the fields holding them
are named for the entities and not `layout_something`: they carry the things,
not handles to them. **`image_detail_display`** is the same kind of thing for
one panel: the Image Detail panel's controls as a document, with the feature
overlay and its filters at the top level and the intrinsics layer as an
**`intrinsics`** sub-block, which is how the panel's toolbar draws them — the
feature controls in a row, the layer behind one checkbox and a gear.
**`viewer_3d_display`** is the 3D viewport's HUD controls as a document, named
for the panel's wire name and flat, because none of the HUD's sections tells two
of its controls apart.

#### `<entity>` for the thing, `<entity>_<attribute>` for a reference to it

A field holding a whole entity is named for the entity; a field holding *one
attribute that identifies* an entity is named for both:

| Field | Holds |
|-------|-------|
| `camera_intrinsics` | intrinsics details, such as the `camera_model` and sensor size in an image reply |
| `camera_intrinsics_index` | the intrinsics handle in image rows, image and intrinsics replies, selection blocks, and tool arguments |
| `reconstruction_label` | just the label, identifying which reconstruction |
| `revision` | the Action Log's clock, on the log and on each entry |
| `since_revision` | just the revision, identifying where a read of the log starts — "the revision I have seen since" |

This is why the argument is `reconstruction_label` and not `reconstruction`. It
carries a label, not a reconstruction, and a reader comparing
`"reconstruction_label": "seoul_bull"` against a sibling
`"camera_image": { … }` should not have to infer that one is a handle and the
other an object. It is also why a camera image's cross-reference to its lens is
`camera_intrinsics_index` rather than `camera_index` — which would reintroduce
the bare `camera` the previous rule just removed, and read as plausibly "the
index of this camera image".

The intrinsics handle is always `camera_intrinsics_index`, even inside a
`selection.camera_intrinsics` block. `get_camera_image` puts the handle beside
its `camera_intrinsics` detail block, so it can be passed unchanged to
`get_camera_intrinsics` or `select_camera_intrinsics`.

**A reply always qualifies; an argument qualifies only when it has one
spelling.** A reply knows exactly which form it is emitting, so it always says
— `camera_image_index` in a track observation, `camera_image_indices` for the
set of images using an intrinsics record, `label` on a scene entry. An argument
is named for what it accepts, which is not always one thing:

```jsonc
select_camera_image       { …, "camera_image": 3 }
select_camera_intrinsics  { …, "camera_intrinsics_index": 0 }
```

An intrinsics record has one handle, its index, so the argument names it. A
camera image has two — an index and a name — and this surface hands out both: a
track observation reports an index, a `list_camera_images` row reports both, and
an agent arrives holding whichever it read. That field takes the entity's name
and its schema carries the union, so either spelling is a valid call.

#### One spelling per handle, except where two spell one identity

A reconstruction has one handle, its label, so `reconstruction_label` takes a
label and the field says so (§ "Addressing" for why the label is the handle).

A camera image and a point each have two — an index or a name, an id or a bare
index — and an agent arrives holding whichever the surface last handed it. Those
fields take the entity's name and their schema carries the union, so both
spellings are valid calls. A union of *representations* reads as one question
with two phrasings; a union of *intents* is the thing the five separate
selection tools, and `set_view`'s exclusive forms, keep out of a single tool.

#### `version` and its `serial`

One state a node's reconstruction has been in is a **version**, and its handle
is a **serial**, spelled `"v12"`, which is the form the Edit History panel puts on a
row and the Action Log puts in `Go to: … (v11 → v12)`. The wire takes back what
the viewer hands out, so `jump_to_version` accepts that spelling and no other,
and a human who has just read a serial off the panel can paste it into a call.

`serial` is the field on a version and the argument that names one;
`disk_serial` is the same attribute in the role of "the version the file holds",
and `cursor` the same attribute in the role of "the version being shown", by the
`<entity>_<attribute>` rule above. `label` on a version is the text the edit that
made it gave it, which is what the Edit History panel draws and what
`get_reconstruction_history` carries.

#### An edit names its reconstruction

`reconstruction_label` is optional on the reads and on the selection tools;
omitted, they take the selected reconstruction. On every tool in the editing
family, `get_reconstruction_history` and `save_reconstruction` included, it is
**required**.

The selection belongs to the human at the window. It moves while the agent
works, and an edit that landed on whatever was last clicked would be an edit the
agent had no way to check it had asked for. So the family that changes data says
which data, every time, and a call that names a label nothing answers to is
refused listing what is loaded rather than falling back to a default.

#### `camera_model`, never a bare `model`

A camera model named anywhere on the wire is `camera_model`: the
`switch_camera_model` argument, the `camera_model` field of
`get_camera_intrinsics` and of a `camera_intrinsics` detail block, and the
`camera_model_before` / `camera_model_after` of a switch's `fit`. A reply
object can hold a camera and something else at once, and an argument list
always does, so a bare `model` leaves the reader to work out which model it
is. The catalog test asserts that no tool takes an argument named `model`.
The one place the bare word stays is a serialized camera, such as the `.sfmr`
camera JSON, where the object is itself the camera ([../GLOSSARY.md](../GLOSSARY.md)).

#### `<quantity>_<unit>`, never a bare unit

An argument that carries a unit names the quantity first and the unit second:
`yaw_deg`, `fov_short_axis_deg`, `radius_px`, and the spins' `angle_deg`. A
bare `degrees` says how the number is measured but not what it measures. The
catalog test asserts that no argument, at the top level or in a nested object,
is named only for a unit (`degrees`, `radians`, `pixels`, `px`, `meters`,
`seconds`, `percent` and their other spellings, `units` and `scene_units`). A
proportion is a fraction, not a percent, named `<quantity>_fraction`:
`footprint_fraction`.

#### `quaternion_wxyz` for a pose, `rotation_wxyz` for a transform

A camera's rotation is **`quaternion_wxyz`** wherever the wire carries one:
`get_camera_image`'s pose, the view block in `get_scene` and every `set_view`
reply, and `set_view`'s exact form. It has one meaning in all of them, the
`.sfmr` pose convention (the per-image field of the format's
`images/quaternions_wxyz` column; see
[Coordinate System Conventions](../formats/sfmr-file-format.md#coordinate-system-conventions)):

- it is **world-to-camera**, `p_cam = R · p_world + t`, so the camera centre is
  `−Rᵀ · t`;
- the camera frame **looks down −Z**, with **+X right** and **+Y up** in the
  image. That is the OpenGL convention, not COLMAP's, where the camera looks
  down +Z with +Y down. So the direction a camera looks is `Rᵀ · (0, 0, −1)` and
  its up is `Rᵀ · (0, 1, 0)`.

The viewport camera keeps its attitude in the same convention
(`sfmtool_core::Camera::orientation`; see
[camera-views.md](camera-views.md)), and looking through a camera image copies
the image's quaternion into it with no axis flip. So in camera view, on a
reconstruction with no display transform, the view block's `quaternion_wxyz`
is the image's own. `mcp::tests::view::the_view_quaternion_is_the_camera_images_quaternion_in_camera_view`
pins that. Under a display transform the view is in the shared world while
`get_camera_image` reports the reconstruction's own frame, so the view's
quaternion is the image's times the conjugate of the transform's
`rotation_wxyz` (`viewer_3d::transformed_pose`). A caller who builds `R` and takes `Rᵀ · (0, 0, 1)` as forward, as
for a COLMAP pose, gets the direction behind the camera.

The rotation of a named transform is **`rotation_wxyz`**: the display transform's
`Se3Transform` (`transform` in `get_scene`, `set_reconstruction_transform`) and
`move_camera_image`'s `world_from_camera`, whose object name states the
direction. That one carries camera axes onto world axes, so it is the conjugate
of the image's `quaternion_wxyz`. The two names keep a reader from sending one
where the other is meant. The catalog test refuses any other argument name
ending in `_wxyz`, `orientation_wxyz` among them.

#### Where the GUI has no word, the code's word wins

The rules above take their vocabulary from the Scene Graph panel, because those
entities are ones the human is looking at while the agent works. Plenty of what
the surface reports has no panel label at all — the viewport camera is internal
state, not a named thing in the UI — and there the default is the **field name
in the code**, not a term of art imported from elsewhere. The default covers
what no rule above names: a quantity the rules above give a word to takes that
word wherever the wire carries it.

So the view block reports `position`, `target_distance`, `world_up` and
`near` — every one of them a `Camera` or `ViewportCamera` field, so every one
of them greppable from the wire. Its attitude is a camera rotation, which the
section above names, so `Camera::orientation` goes on the wire as
`quaternion_wxyz`: the format has that word for a camera's world-to-camera
quaternion and the view's is the same quantity. The same default gives a camera
image's `center` (`SfmrImage::camera_center`) and a point's `position`
(`Point3D::position`): two words for two positions, because the code uses two,
and each is unambiguous inside the object that carries it.

**The window has no GUI word either, so `winit`'s wins**: `outer_position`,
`inner_position`, `outer_size`, `inner_size`, `scale_factor` and `has_focus` are
`winit::window::Window` method names, and an agent reading one on the wire can
grep for what produced it. The four window states are winit's flags spelled as
adjectives — `maximized`, `minimized`, `fullscreen` — plus `normal` for none of
them, which is the word the user and Win32's `SW_SHOWNORMAL` both use.

### `get_scene`

The first call an agent makes, and the one that makes every other call
addressable. No arguments.

```jsonc
{
  "scene": [
    {
      "label": "seoul_bull",              // the handle everything else takes
      "path": "C:/work/seoul_bull.sfmr",  // demo data's is its demo.sfmr in a temporary workspace
      "content_hash": "a1b2c3d4",         // the hash this version's point ids are minted from
      "counts": { "points": 4210, "points_at_infinity": 0, "camera_images": 17,
                  "camera_intrinsics": 1, "observations": 19844 },
      "display": { "visible": true, "drawn": true, "interactive": true,
                   "show_points": true, "point_style": "dots",
                   "show_camera_images": true, "show_points_at_infinity": true,
                   "tint": null },
      "world_space_unit": "m",            // what the file declares; null for scene units
      "annotation_counts": { "distance": 0, "edge": 0 },  // per kind; list_annotations lists them
      "transformed": false,               // SceneNode::has_transform
      "transform": {                      // the display transform in force
        "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
        "translation": [0.0, 0.0, 0.0],
        "scale": 1.0
      },
      "feature_source": "sift_files",     // or "embedded_patches"
      "has_patch_data": false,            // narrower: the frames *and* the bitmaps
      "patch_surfaces": false,            // holds patch surfaces (convert_to_patch_surfaces)
      "colour_model": {                   // what the colour model holds (calibrate_colour_model)
        "calibrated_images": 17,          //   the images it holds as calibrated
        "cameras_with_response": 0,       //   the cameras whose response it holds as calibrated
        "points_with_view_direction_term": 0, //  the points that have a view-direction term
        "held_out_leftover_stops_rgb": [0.086, 0.075, 0.113]  // the last joint calibration's; null where none is
      },
      "index_files": {                   // the files a bench search of this node reads
        "sift_index": {
          "state": "current",             // or "none"
          "path": "C:/work/.sfm-sift-indexes/5d1f0c27a3e94b6d8f20c41b7e6a9d53.kdf",
          "descriptors": 20413, "images": 17
        },
        "cluster_patches": {
          "state": "current",             // or "none"
          "path": "C:/work/.sfm-cluster-patches/b81e6f02d47c4a95a3d06e1f98c27b34.matches",
          "clusters": 3412, "members": 9120, "images": 17
        }
      }
    }
  ],
  "selection": {
    "reconstruction_label": "seoul_bull",
    "camera_image": { "reconstruction_label": "seoul_bull", "index": 3,
                      "name": "images/IMG_0042.jpg" },
    "camera_intrinsics": { "reconstruction_label": "seoul_bull",
                           "camera_intrinsics_index": 0 },
    "point": null,
    "annotation": null,                   // of either kind; see § "The six selection tools"
    "vertex": null                        // the selected vertex, by index
  },
  "solo": null,                           // a reconstruction label, or null
  "view": {                               // see § "The view block"
    "position": [1.20, -4.40, 2.00],      // Camera::position
    "quaternion_wxyz": [0.92, 0.39, 0.00, 0.00],   // world→camera, camera looks down −Z
    "target_distance": 4.60,              // along forward, i.e. camera −Z
    "world_up": [0.0, 0.0, 1.0],          // navigation up; carries roll
    "fov_short_axis_deg": 45.0,           // the *shorter* viewport dimension
    "near": 0.081,                        // adaptive, recomputed every frame
    "world_space_unit": "m",              // what the lengths here are in; null for scene units
    "derived": {                          // all recoverable from the above
      "target": [0.00, 0.00, 0.30],       // position + forward · target_distance
      "forward": [-0.26, 0.87, -0.42],
      "up": [-0.12, 0.40, 0.91],
      "viewport_px": [1280, 720],
      "fov_horizontal_deg": 73.7,         // null before the panel is laid out
      "fov_vertical_deg": 45.0
    },
    "looking_through": null               // a camera image, in camera-view mode
  },
  "status_message": null,
  "background_tasks": [],                 // the running and waiting tasks; see below and § "get_background_tasks"
  "action_log_revision": 530,             // the Action Log's clock — see § "get_action_log"
  "window_title": "SfM Explorer - seoul_bull.sfmr [MCP :8787]",
  "window": { "state": "normal", … }      // see § "The window block"
}
```

`counts` is summary only. A 4 M-point cloud must never cross this boundary as
JSON: no tool returns a whole column or a whole track table, and `find_points`
returns at most a page of summary values (§ "`find_points`"). The bulk data is
what the `.sfmr` file and `sfm inspect` are for. The agent reads the file for the data and asks the
viewer for the *state*. `points_at_infinity` is read the way
`scene::visible_stats` reads it, so this number and the one in the viewport's
stats overlay are the same number. **Every count is the version's**, read
through the overlay and not off the base: a deleted point takes its whole track
out of `observations` and a committed one brings its own in, so an agent that
edits and reads back sees its own edit in the counts rather than what the file
held when it was opened.

**`window` is carried here as well as by `get_window_layout`**, everything but
the monitor list (§ "The window block"). "Can the human see this window, and how
much of the desktop is it" is a question an agent asks before deciding whether
a screenshot is worth taking at all, and a second call for it every time is a
call too many. It is `null` only before the window exists, which no tool call
can be answered ahead of.

**A node's `path` is spelled with the platform's separator throughout**, as
its index files' paths are ([index-files.md](index-files.md) § "Where the
files live"). The node rebuilds the path from its components where it takes
one, when a file is opened and when a Save As re-points it, so on Windows
`open_reconstruction { "path": "C:/work/global.sfmr" }` and File ▸ Open's
dialog give the same `C:\work\global.sfmr`, and one file has one spelling
however it was opened. A relative path stays relative. The examples in this
spec write `/`.

**`background_tasks` says whether the viewer is busy, and stops there.** It
lists every running task, the slow queue's first, then every waiting task, in
the order each queue will start them, and is empty whenever nothing is running.
Quiet tasks, the work the viewer starts by itself such as the bench's live
evaluation and a camera model proposal's job, are left out, so it is empty while only they run
([background-tasks.md](background-tasks.md) § "Quiet tasks").
Each running entry is the first eight fields of `get_background_tasks`'s
running reply and no more, and each waiting entry is its waiting reply, which
is six fields:

```jsonc
"background_tasks": [
  {
    "running": true,
    "operation": "Bundle adjust",
    "queue": "slow",
    "reconstruction_label": "dino_dog_toy-embedded",
    "operation_id": 2,
    "elapsed_s": 42.7,
    "fraction": 0.61,                     // absent where nothing has reported one
    "cancelling": true                    // present only once a cancel was asked for
  },
  {
    "running": true,                      // not finished
    "waiting": true,                      // and not started
    "operation": "Retriangulate all points",
    "queue": "slow",
    "reconstruction_label": "bull",
    "operation_id": 9
  }
]
```

An agent that already polls `get_scene` learns from this that an edit of those
labels would be refused, and that a start in that queue would wait, without a
second call. What it does **not** carry is anything whose size depends on the
operation: the phase table, which a three-round, sixty-iteration adjustment
reports hundreds of rows of, is `get_background_tasks`'s, and the open phase and
the status line go with it because they are narrative rather than something a
caller acts on. This is the most-polled tool on the surface, and an entry that
grew with the solve would be paid for on every poll by every agent.

It lists running and waiting tasks only, rather than the last ones too, for the
same reason and for a second one: an entry that went on describing a solve
that ended half an hour ago would make a non-empty list stop meaning "the
viewer is busy", which is the one thing it is read for. What the last tasks cost is
`get_background_tasks`'s answer and the Action Log's.

**`display` reports `visible` and `drawn` both.** `visible` is the node's own
master eye; `drawn` is the composition `visible && (no solo, or the solo is me)`
that `scene::is_visible` owns and the draw loop uses. A reconstruction hidden by
hand and one hidden by another's solo look identical in the viewport, and only
the pair says which is which — which matters because ending a solo restores the
first and not the second.

**`transform` is the display transform in force, and it is always present.** It
reads as the identity for a node that carries none, so an agent that wants the
numbers never branches on `transformed` first. The field names are the code's,
since the GUI has no words for them: `rotation`, `translation` and `scale` are
`Se3Transform`'s own three fields, and `rotation_wxyz` carries the component
order every other quaternion on this surface is in. `transformed` stays beside
it because it is the rule the Scene panel greys `Reset Transform` and
`Bake Transform` with, and one boolean is cheaper to poll than a comparison
against the identity that would have to choose its own tolerance.

**`world_space_unit` is what the file declares** -- one of `mm`, `cm`, `m`,
`in`, `ft` ([the format's World-Space Unit](../formats/sfmr-file-format.md#world-space-unit)),
or `null` for scene units, where the file names none. It says what the node's
own coordinates are in. What the *view's* coordinates are in is the view
block's `world_space_unit`, which can differ, because the display transform
draws the node at its own scale (§ "The view block").

`get_reconstruction_history`'s rows carry no transform. A reframe is a version
like any other, and its `label` says what it was; the only transform anyone is
looking at is the one at the cursor, and this block reports it.

### `list_camera_images` / `get_camera_image` / `get_camera_intrinsics` / `get_intrinsic_adjustments` / `get_point`

```jsonc
// list_camera_images { "reconstruction_label": "seoul_bull",
//                      "offset": 0, "limit": 50 }
{ "reconstruction_label": "seoul_bull", "total": 17, "offset": 0,
  "camera_images": [ { "index": 0, "name": "images/IMG_0039.jpg",
                       "camera_intrinsics_index": 0,
                       "center": [0.31, -1.90, 0.42],
                       "observations": 1204 } ] }

// get_camera_image { "reconstruction_label": "seoul_bull",
//                    "camera_image": "images/IMG_0042.jpg" }
{ "reconstruction_label": "seoul_bull", "index": 3,
  "name": "images/IMG_0042.jpg",
  "camera_intrinsics_index": 0,
  "camera_intrinsics": { "camera_model": "OPENCV",
                         "width": 270, "height": 480 },
  "intrinsic_adjustment": { "focal": 0.0, "principal_point": [0.0, 0.0],
                            "radial_bspline": [0.0, 0.0],
                            "rolling_shutter": [0.0, 0.0, 0.0] },
  "image_intrinsics": { "focal_lengths": [402.1, 402.1],
                        "principal_point": [135.0, 240.0],
                        "params": { "focal_length_x": 402.1, "focal_length_y": 402.1,
                                    "principal_point_x": 135.0, "principal_point_y": 240.0,
                                    "radial_distortion_k1": -0.031,
                                    "radial_distortion_k2": 0.004,
                                    "tangential_distortion_p1": 0.0,
                                    "tangential_distortion_p2": 0.0 },
                        "rolling_shutter": null },
  "quaternion_wxyz": [0.98, 0.01, -0.17, 0.04],
  "translation_xyz": [0.10, -1.88, 0.51],
  "center": [0.28, -1.85, 0.49],
  "observations": 1187,
  "reproj_error": { "mean": 0.61, "median": 0.48, "p95": 1.72 },
  "colour_calibrated": true }        // the colour model holds it as calibrated

// get_camera_intrinsics { "reconstruction_label": "seoul_bull",
//                         "camera_intrinsics_index": 0 }
{ "reconstruction_label": "seoul_bull", "camera_intrinsics_index": 0,
  "camera_model": "OPENCV", "width": 270, "height": 480,
  "params": { "focal_length_x": 402.1, "focal_length_y": 402.1,
              "principal_point_x": 135.0, "principal_point_y": 240.0,
              "radial_distortion_k1": -0.031, "radial_distortion_k2": 0.004,
              "tangential_distortion_p1": 0.0, "tangential_distortion_p2": 0.0 },
  "camera_image_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
  "per_image_adjustments": [],
  "rolling_shutter_scanlines": null,
  "per_image_statistics": null,          // the camera varies nothing per image
  "outermost_keypoint": {
    "observed": { "radius_px": 262.4, "theta_deg": 34.1,
                  "camera_image_index": 7, "xy": [12.8, 470.1] },
    "detected": null,                    // no readable .sift file
    "detected_camera_images": 0 } }

// get_camera_intrinsics on a camera that varies its focal and principal point
{ /* ...as above... */
  "per_image_adjustments": ["focal", "principal_point"],
  "per_image_statistics": {
    "camera_image_indices": [0, 1, 2, /* ... */ 16],
    "focal": { "unit": "focal scale", "display_unit": "%", "display_scale": 100.0,
               "components": [ { "mean": 0.0001, "standard_deviation": 0.0048,
                                 "min": -0.0094, "max": 0.0066,
                                 "beyond_two_standard_deviations": 0,
                                 "histogram": { "edges": [-0.01, -0.005, 0.0, 0.005, 0.01],
                                                "counts": [3, 5, 6, 3] } } ] },
    "principal_point": { "unit": "short side", "display_unit": "px",
                         "display_scale": 270.0,
                         "components": [ { "mean": 0.0, "standard_deviation": 0.0107,
                                           /* ... */ },
                                         { "mean": 0.0, "standard_deviation": 0.0112,
                                           /* ... */ } ] },
    "radial_bspline": null,              // not varied per image
    "rolling_shutter": null } }

// get_intrinsic_adjustments { "reconstruction_label": "seoul_bull",
//                             "camera_intrinsics_index": 0 }
{ "reconstruction_label": "seoul_bull", "camera_intrinsics_index": 0,
  "per_image_adjustments": ["focal", "principal_point"],
  "rolling_shutter_scanlines": null,
  "camera_images": [ { "index": 0, "name": "images/IMG_0039.jpg",
                       "in_statistics": true,
                       "intrinsic_adjustment": { "focal": 0.0031,
                                                 "principal_point": [0.0124, -0.0061],
                                                 "radial_bspline": [0.0, 0.0],
                                                 "rolling_shutter": [0.0, 0.0, 0.0] } } ] }

// get_point { "point": "pt3d_a1b2c3d4_1207" }
{ "id": "pt3d_a1b2c3d4_1207", "reconstruction_label": "seoul_bull",
  "index": 1207,
  "position": [0.02, 0.41, 0.88], "color": [173, 141, 96],
  "rms_error_px": 0.53,   // RMS of the track's reprojection errors, px
  "at_infinity": false,
  "patch_frame": { "center": [0.02, 0.41, 0.88],
                   "u_axis": [1.0, 0.0, 0.0], "v_axis": [0.0, 0.6, 0.8],
                   "normal": [0.0, -0.8, 0.6],
                   "half_extent": [0.004, 0.004] }, // null with no patch frame
  "normal_confidence": 212,                         // null without the column
  "view_direction_term": {                          // null for a point with none
    "coefficients_stops": [0.12, -0.04, 0.3],       // along the patch's u, v and normal
    "size_stops": 0.326, "range_stops": 0.11 },     // the range is null with no calibrated view
  "track": [ { "camera_image_index": 3, "name": "images/IMG_0042.jpg",
               "xy": [131.4, 208.9], "reproj_error": 0.44,
               // both null, with "xy_unavailable_reason", where the
               // observation's pixel cannot be read
               // with the file's observation readings only; null where not
               // measured or not read
               "stored_reading": {
                 "zncc_self_similarity_ellipse_axes": [1.21, 0.64],
                 "zncc_self_similarity_ellipse_axes_is_at_least": [false, false],
                 "zncc_self_similarity_ellipse_major_angle": 0.42,
                 "zncc_self_similarity_cos_view_angle": 0.93,
                 "zncc_self_similarity_tilt_angle": 2.71,
                 "zncc_self_similarity_zoom": [0.18, 0.21],
                 "plain_bitmap_zncc": 0.88, "blur_matched_bitmap_zncc": 0.91 } } ] }

// get_point { "point": 1207 }   // bare index, in the selected reconstruction

// get_point on the viewed point adds the viewed track's evaluation
{ "id": "pt3d_a1b2c3d4_1207", /* ...as above... */
  "evaluation": {
    "item": "pt3d_a1b2c3d4_1207",
    "state": "current",              // current | evaluating | refused | failed
    "reason": null,                  // the sentence of a refusal or failure
    "running": false,
    "thresholds": { "min_zncc": 0.70, "min_zncc_middle": 0.50,
                    "cluster_min_zncc": 0.7, "cluster_min_zncc_middle": 0.7,
                    "max_shift_px": 6.0,
                    "max_zncc_self_similarity_radius": 2.5,
                    "max_projection_error_px": 40.0,
                    "geometry_search_min_relative_zncc": 0.7,
                    "geometry_search_min_relative_zncc_long_move": 0.85 },
    "has_bitmap": true,              // the track has a stored bitmap
    "bitmap_for_judging": false,     // the bitmap was rendered only for the bars
    "reference_observation": 0,      // the row the bitmap is rendered from, or null
    "reference_view_observation": 0, // the row the reference-view rule picked
    "observations": [ { "observation": 0, "camera_image": 3,
                        "camera_image_name": "images/IMG_0042.jpg",
                        "provenance": { "kind": "origin" },
                        "verdict": "in", "pinned": true,
                        "pixel": [131.4, 208.9], "cluster": null,
                        "track": { /* get_bench_track's track measurement */ },
                        "colour_residual": {         // null for a view with none
                          "level_stops": 0.12, "level_uncertainty_stops": 0.07,
                          "chroma_stops": 0.03, "chroma_uncertainty_stops": 0.05,
                          "stops_rgb": [0.15, 0.11, 0.1] },
                        "patch_jacobian": [[5.2, 0.0], [0.0, 5.2]],
                        "patch_zoom": [0.19, 0.19],
                        "sampler": "bilinear_mip",
                        "sampler_minor_axis_loss": 0.77,
                        "verdict_by_bars": "out" } ] } }
```

**The `evaluation` block is the viewed track**, reported only when the point asked
for is the **viewed point**: the selected point on the selected node, with no
item focused on that node, while Track View is drawn
([bench.md](bench.md) § "The viewed track"). An agent reads the numbers a person
sees in Track View without putting the point on the bench. The rows have
`get_bench_track`'s shape (the same serializer), so every row reads `in` and
pinned, which is how the point arrives on the bench. `state` and `reason` are
the evaluation state as `get_bench_track` reports it, and `running` says whether
the evaluation is on a worker now. While the state is `evaluating` the
measurements are the last ones landed, or the stored readings a put carries
when none has landed. `thresholds` are the read-only bars Track View's threshold
boxes hold, and `verdict_by_bars` is each row's verdict by them -- `in`, `out`,
or `null` where nothing has measured the row, and for the pinned row holding the
reference where unpinning it would render the bitmap again from another row,
which the bars cannot judge until that render -- computed with core's
`verdicts_if_unpinned` over a copy of the track carrying those bars, the same
computation the panel colours by. `has_bitmap` says whether the track has a
stored patch bitmap, which the rows' `plain_zncc` and `blur_matched_zncc`
scores are read against (the bars judge `blur_matched_zncc`), and
`bitmap_for_judging` whether that bitmap is one for judging only (below);
`reference_observation` is the reference in use, the row the bitmap is rendered
from, null for a bitmap that is the render of no row (a mean of the views an
older file stores, one stored before the reference was recorded, or the render of an observation since
removed from the point) or where there is no bitmap; and
`reference_view_observation` is the row the reference-view rule picked. All
three are as `stage_data` reports them on the bench. On a file with patch
frames but no stored bitmaps, the bitmap is the one the viewer rendered for
display at open, and `reference_observation` is the observation it was
rendered from: the file's
reference observation, or the display render's own pick for a point the file
stores at `-1`. For any other point the block is absent:
there is no call that evaluates an arbitrary point on request, since that is a
separate operation with a cost. A `select_point` earlier in the same batch of
calls moves the viewed point with it, since `get_point` asks for the viewed
track again before answering while Track View is drawn.

**`stored_reading` is what the file records of each observation's render**,
present on every `track` entry where the reconstruction carries the
observation readings and absent otherwise: the eight columns of
[`../formats/sfmr-file-format.md`](../formats/sfmr-file-format.md) §
"Observation readings" under their column names, angles in radians and
lengths in grid px, a value not measured or not read as `null`. They are the
record of the render they name, not a reading of the current geometry; the
viewed track's `evaluation` block reads them back into its rows until its
evaluation lands.

**`patch_frame` is the point's patch frame**: its centre, its unit axes, its outward
normal and its world half-size along each axis, read through
`PointView::patch_frame`, which is also what putting the point on the bench reads.
`get_bench_track` reports a track-stage patch in the same block under
`stage_data.patch_frame`, so a committed point and the bench track it came from
can be compared field by field. `normal` is stated rather than left for the
caller to take as `u_axis × v_axis`: it is the outward normal
`tilt_bench_patch` takes, so a caller can read it and send it back. It is `null`
where the point has no patch frame, which is every point of a `sift_files`
value. For a point at infinity `center` is the bearing and the patch is tangent
to the direction sphere, which the `at_infinity` beside it says.

**The pose is `quaternion_wxyz` and `translation_xyz`, as the `.sfmr` stores
it**: world-to-camera into a camera frame that looks down −Z with +Y up, so
the camera looks along `Rᵀ · (0, 0, −1)` and `center` is `−Rᵀ · t`. It is in
the reconstruction's own frame, not the displayed one. § "`quaternion_wxyz` for a
pose, `rotation_wxyz` for a transform" gives the convention in full.

**An image's own intrinsics.** An image may carry an intrinsic adjustment of
its camera's focal and principal point, and on an `SFMTOOL_PINHOLE` camera a
radial correction and rolling-shutter rates
([../formats/sfmr-file-format.md](../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional)).
`get_camera_image` reports it as `intrinsic_adjustment`, as the file stores it:
`focal` the focal scale as a fraction (the image's focal is the camera's times
`1 + focal`), `principal_point` the offset in fractions of the image's short
side, `radial_bspline` the radial correction's two coefficients `[e_0, e_1]`
and `rolling_shutter` the rates `[ωx, ωy, ωz]` in radians per short side of
readout, all zero for an image read through its camera as it is. Beside it,
`image_intrinsics` gives what the adjustment comes to: the image's
`focal_lengths` `[fx, fy]`, in pixels, or in pixels per radian for a fisheye or
an `EQUIRECTANGULAR` camera, and `principal_point` `[cx, cy]` in pixels, its
`params`, every parameter of its intrinsics by name as `get_camera_intrinsics`
names the camera's (so an `SFMTOOL_PINHOLE` image's `bspline_c*` are the
camera's spline with the image's radial correction added), and its
`rolling_shutter`, `{ "scanlines": "ROWS" | "COLUMNS", "rates": [ωx, ωy, ωz] }`
or `null` where its rates are zero. The `camera_intrinsics` block stays the
shared camera's model and size, which no adjustment changes.
`get_camera_intrinsics` reports the shared camera; its `per_image_adjustments`
names which of `"focal"`, `"principal_point"`, `"radial_bspline"` and
`"rolling_shutter"` the camera varies per image, in the order the `.sfmr` file
lists them, and is empty when it varies none, and its
`rolling_shutter_scanlines` is the camera's scanlines setting, `"ROWS"`,
`"COLUMNS"` or `null` where the file records none. Every figure a
reply computes through one image reads that image's intrinsics: a `get_point`
track observation's `reproj_error`, and `get_camera_image`'s error summary.

**The statistics of a camera's per-image values** are
`get_camera_intrinsics`'s `per_image_statistics`, the numbers the Camera
Intrinsics panel states beside the parameters they adjust
([camera-intrinsics.md](camera-intrinsics.md#2-parameters)), computed by the
same call, `image_adjustment_statistics`
([image_adjustment_statistics.rs](../../crates/sfmtool-core/src/reconstruction/image_adjustment_statistics.rs)).
The block is `null` for a camera that varies nothing per image. Otherwise
`camera_image_indices` names the images they are over, the camera's posed
images or all of them where none is posed, the images
`drop_image_adjustments` takes its mean over, and each of `focal`,
`principal_point`, `radial_bspline` and `rolling_shutter` is `null` where the
camera does not vary it and otherwise holds one entry per component in
`components` (one for the focal, two for the principal point and the radial
correction, three for the rates), each with its `mean`,
`standard_deviation` (the population one), `min`, `max` and
`beyond_two_standard_deviations`, the count of images more than two standard
deviations from the mean. A varied parameter whose
values are all zero has statistics of zero, not `null`. The numbers are in the
unit the file stores (`unit`: the focal scale as a fraction, the short side,
the normalized radius, radians per short side of readout), and `display_unit`
and `display_scale` give the panel's unit and the factor to it: `%` and 100,
`px` and the camera's short side, `mrad per short side` and 1000 for the
rates, which the panel shows in Image Detail's unit, and 1 for the radial
correction, which it shows as stored. The focal is taken in log space, as
the bundle adjustment re-centres it and a drop folds it: its `mean` is the
geometric mean of `1 + s` less one, `exp(mean ln(1 + s)) − 1`, its
`standard_deviation` that of `ln(1 + s)`, and its `min` and `max` the smallest and largest `s`.
Each component's `histogram` is the one the panel draws beside its row
([camera-intrinsics.md](camera-intrinsics.md#2-parameters)), from the same
code, `Histogram`
([histogram.rs](../../crates/sfm-explorer/src/histogram.rs)):
`counts` holds each bin's number of images, adding up to the images in
`camera_image_indices`, and `edges` the bins' edges, one more than there are
bins, ascending, in the stored unit like the rest of the block. The edges are
chosen round in the display unit, so `edges` times `display_scale` reads as
multiples of a 1, 2 or 5 step, up to rounding. A bin holds the values from its
lower edge up to, and not including, its upper one; the focal is binned as `s`.
Over 400 images the first or last bin can be an end bin, wider than the others,
as in `get_colour_model`'s histograms
([below](#get_colour_model--get_colour_records)).

`get_intrinsic_adjustments` returns every camera image of one intrinsics
record, in index order, with its `intrinsic_adjustment` as `get_camera_image`
reports it and `in_statistics`, whether `per_image_statistics` is taken over
it, beside the record's `per_image_adjustments` and
`rolling_shutter_scanlines`, so an agent can check the panel's numbers against
the stored ones in one call. It is not paginated: a camera's images are a
reconstruction's at most, and the rows are small.

`get_camera_intrinsics`'s `outermost_keypoint` is how far out the camera's
photographs reach
([../core/reconstruction/outermost-keypoint.md](../core/reconstruction/outermost-keypoint.md)):
the keypoint furthest from the principal point among the reconstruction's
observations, and among every feature of the images' `.sift` files, each as a
radius and an incidence angle under this camera's model. `detected` is `null`
where no `.sift` file can be read. The files' positions are read on every call,
a few milliseconds per camera, and the angle is the one to give
`switch_camera_model`'s and `propose_camera_model`'s `spline_domain_deg`.

While a camera model proposal is open on the camera
(§ "`propose_camera_model` / `cancel_camera_model_proposal`"),
`get_camera_intrinsics` carries it as a `proposed` block beside the camera it
would replace, the block `propose_camera_model` answers with.

`list_camera_images` defaults to 50 rows and caps at 500 (`read::MAX_LIMIT`).
An `offset` past the end is an empty page and not a refusal: a caller walking a
reconstruction should learn it has reached the end from `total` and an empty
array, not from an error it has to tell apart from a real one.

**The reprojection figures come from the same source the panels read**, so a
number the agent is told matches the colour the human is looking at.
`get_camera_image`'s summary is `compute_observation_reprojection_errors`, which
the Image Detail panel's error heatmap uses; a track observation's is
`metrics::compute_observation_metrics`. `metrics` sits at the crate root
rather than inside a panel because Track View's header, the Image Detail overlay
and this tool quote its numbers, and no one surface owns a number several of
them quote.

Both can be absent, and say so rather than inventing a number.
`get_camera_image`'s `reproj_error` is `null` when the errors cannot be
computed. The source reads the observed pixels from the reconstruction's
inline keypoints when it has them, which every `embedded_patches`
reconstruction does, and otherwise from the image's `.sift` file, which a
`sift_files` reconstruction whose workspace has moved cannot find.

A track observation's `xy` is read in the same order, by
[`observation_xy`](../../crates/sfm-explorer/src/state/observation_xy.rs): the
inline keypoint, and the `.sift` feature the observation names only in a
reconstruction without inline keypoints (a version 16 `sift_files` file written
without them and opened while its `.sift` files could not be read). Where that
file is missing, cannot be read, is not the one the reconstruction was built
from or does not hold the feature, the row's `xy` and `reproj_error` are `null`
and its `xy_unavailable_reason` is the sentence that says so, as in *"The .sift
file of images/IMG_0042.jpg is not the one the reconstruction was built
from."*. A row with a pixel has no `xy_unavailable_reason`. A row's
`reproj_error` is also `null`, beside a pixel, where that camera's model has no
pixel for the point's ray, which the metric reports as `NaN` and JSON cannot
carry. For a perspective model that is a point behind the camera; a fisheye
observation more than 90° off the axis has an error like any other.

`params` is a name→value map rather than the model's positional parameter
vector, because a positional vector is unreadable without also shipping the
model's parameter order and an agent will get it wrong. The order is
`CameraIntrinsics::parameters`' declaration order — the order `sfm inspect`
prints and the Camera Intrinsics panel shows, so the three can be diffed
against each other.

`get_point` accepts either shape `goto_point::parse_point_query` accepts — a
bare index against the selected reconstruction, or a full `pt3d_<hash>_<index>`
id that names its own — and resolves it through `resolve_point_query`. One
parser, one set of error messages, and a point id copied out of Track View by a
human pastes straight into a tool call. A bare JSON integer is
accepted as the index form, since that is what a caller reading an index out of
a track will naturally send.

**A bare index is resolved against the version's own index space**, which is not
its point count. A version hands out indexes and never reuses them, so a
deletion leaves a hole and a replacement — what a committed bench track makes
of the point it came from — takes an index one past the end: the point
`get_scene` reports as the selection can sit above `counts.points`, and an index
below it can name nothing. So what is refused is an index that names no live
point, and the refusal says that rather than quoting a count.

### `get_colour_model` / `get_colour_records`

```jsonc
// get_colour_model { "reconstruction_label": "kerry_park" }
{ "reconstruction_label": "kerry_park",
  "camera_images": 48, "calibrated_images": 48,
  "calibration": {                       // the last joint calibration; null where none is
    "point_count": 380, "observation_count": 4210,
    "held_out_leftover_stops_rgb": [0.162, 0.162, 0.183],
    "held_out_leftover_levels_rgb": [/* … */],
    "held_out_leftover_common_stops": 0.15, "held_out_leftover_chromatic_stops": 0.06,
    "held_out_view_spread_common_stops": 0.11, "held_out_view_spread_chromatic_stops": 0.04 },
  "view_direction_term": {               // the figures the points' terms were fitted under, or null
    "leftover_stops": 0.12, "leftover_without_term_stops": 0.15,
    "coefficient_spread_stops": 0.2, "gain_noise_factor": 1.1,
    "min_views": 4, "point_count": 316 },
  "camera_intrinsics": [ {
    "camera_intrinsics_index": 0,
    "vignetting": { "kept": true, "coefficients_rgb": [/* per channel */], "covered_radius": 0.73 },
    "response": { "calibrated": false, "coefficient": 0.0, "covered_level": 0.0 } } ],
  "connected_sets": [ {                  // the most images first
    "connected_set": 0, "camera_images": 48,
    "histograms": {
      "exposure_offset_stops": { "mean": 0.0, "edges": [/* … */], "counts": [/* … */] },
      "channel_offset_r_stops": { /* … */ },
      "channel_offset_g_stops": { /* … */ },
      "channel_offset_b_stops": { /* … */ } } } ],
  "points": {
    "with_view_direction_term": 316, "without_view_direction_term": 64,
    "with_too_few_calibrated_views": 12, // of those without; null where no min_views is stored
    "histograms": {                      // null where no point has a term
      "view_direction_term_size_stops": { "mean": 0.31, "edges": [/* … */], "counts": [/* … */] } } } }

// get_colour_records { "reconstruction_label": "kerry_park", "limit": 1 }
{ "reconstruction_label": "kerry_park", "total": 48, "offset": 0,
  "colour_records": [ {
    "index": 0, "name": "images/fisheye_left/frame_000.jpg", "calibrated": true,
    "exposure_offset_stops": 0.423, "exposure_offset_standard_error_stops": 0.005,
    "channel_offsets_stops_rgb": [0.012, -0.004, -0.008],
    "channel_offset_standard_error_stops": 0.004,
    "connected_set": 0 } ] }
```

The numbers above are illustrations. Both tools report what the Colour Model
panel shows ([colour-model-panel.md](colour-model-panel.md)), from the same
functions, `image_figures`, `camera_figures`, `connected_sets` and
`point_figures` in
[figures.rs](../../crates/sfm-explorer/src/colour_model_panel/figures.rs), and
read only what the reconstruction stores, no photograph.

`get_colour_model`'s histograms of the images are of one connected set each,
since the exposure of one set relative to another is unknown. That of the
points' view-direction terms is of every point with a term, and `find_points`
lists the points of a bin by `view_direction_term_size_stops`. `edges` is one
longer than `counts`. Over 400 images, or points, the first or last bin can be
an end bin, which holds every value past that end and runs to the step past the
farthest one, so it can be wider than the others, though the panel draws it as
wide as they are. With the identity model `calibration` is `null` and
`connected_sets` is empty. A camera whose vignetting was not kept has `kept`
false and coefficients of zero.
The panel draws these curves; the reply gives what the file stores of them, and
[core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md#the-model)
gives the formulas.

`get_colour_records` pages as `list_camera_images` does: 50 rows by default, 500
at most, and an `offset` past the end is an empty page. An image that is not
calibrated is a row with `calibrated` false and every figure `null`; a standard
error the calibration does not know is `null` alone.

### `get_colour_residuals`

```jsonc
// get_colour_residuals { "reconstruction_label": "dino", "limit": 2 }
{ "reconstruction_label": "dino", "total": 23432, "with_residual": 23102,
  "without_residual": { "no_photograph": 270, "no_texel_read": 60 },
  "histograms": {                        // each null where no view has a residual
    "level_stops": { "mean": 0.001, "edges": [/* … */], "counts": [/* … */] },
    "chroma_stops": { "mean": 0.031, "edges": [/* … */], "counts": [/* … */] } },
  "offset": 0,
  "views": [
    { "point_index": 0, "point_id": "pt3d_1f0c2a77_0",
      "camera_image_index": 3, "camera_image_name": "images/IMG_0042.jpg",
      "colour_residual": {
        "level_stops": 0.12, "level_uncertainty_stops": 0.07,
        "chroma_stops": 0.03, "chroma_uncertainty_stops": 0.05,
        "stops_rgb": [0.13, 0.15, 0.08] },
      "view_count": 5, "read_texels": 412, "no_residual_reason": null },
    { "point_index": 0, "point_id": "pt3d_1f0c2a77_0",
      "camera_image_index": 9, "camera_image_name": "images/IMG_0048.jpg",
      "colour_residual": null, "view_count": null, "read_texels": null,
      "no_residual_reason": "no_photograph" } ] }
```

The numbers above are illustrations. The colour residual is that of
[core/reconstruction/colour-residual.md](../core/reconstruction/colour-residual.md),
and the reply is what the *Residuals* section of the Colour Model panel shows
([colour-model-panel.md](colour-model-panel.md#residuals)), in
[mcp/colour_model.rs](../../crates/sfm-explorer/src/mcp/colour_model.rs).

- **`views` is a page of the views of the points**, in order of the point's index
  and then of its track. It pages as `list_camera_images` does: 50 rows by
  default, 500 at most, and an `offset` past `total` is an empty page. A view
  with no residual is a row, with the reason by core's name
  (`NoColourResidualReason::name`).
- **`colour_residual`** has the fields `get_bench_track` gives one. `view_count`
  is the number of the point's views it is compared with, itself among them: at
  few views a residual is smaller than the same error gives at many.
- **The histograms** are of every view with a residual, whatever the page, as
  the panel bins them, end bins included.
- **A call the cache answers is answered in the frame it is drained.** Otherwise
  it starts **Compute colour residuals** and waits for it as
  [`find_points`](#find_points) waits for *Find points*: a reply when it lands
  within `REPLY_DIRECTLY_WITHIN`, and otherwise a handle, after which the caller
  polls `get_background_tasks` and calls again. A call made while a run for the
  version is under way, the panel's or another call's, waits for that run. The
  task reads every calibrated photograph and is in the slow queue, so it waits
  behind a bundle adjustment.
- **Refusals.** A reconstruction with no calibrated image and one that stores no
  keypoints, in the sentences the panel gives; and *"{label} changed before its
  colour residuals could be read back; call get_colour_residuals again."* where
  the version at the cursor is not the one the call was made at when its run
  lands. The run's answer is kept for the version it is of.

### `find_points`

A read that runs the track table query
([core/analysis/track-table.md](../core/analysis/track-table.md)) over one
reconstruction and answers with a page of the points that pass, each with its
values. It is what an agent calls instead of one `get_point` per point to find
"the worst points", "the points with a track of two" or "the points this image
sees that are badly triangulated". The handler is
[mcp/find_points.rs](../../crates/sfm-explorer/src/mcp/find_points.rs), and the
cache and the operation it starts are in
[track_table.rs](../../crates/sfm-explorer/src/track_table.rs).

```jsonc
// find_points
{
  "reconstruction_label": "dino",            // optional: defaults to the selected one
  "bounds": [ { "column": "track_length", "min": 3 },
              { "column": "rms_error_px", "max": 1.5 } ],   // optional
  "seen_in_camera_image": 2,                 // optional: an index or a name, as camera_image takes
  "order_by": { "column": "rms_error_px", "descending": true },  // optional
  "columns": ["track_length", "repeat_observations", "rms_error_px"],  // optional: the values to return
  "offset": 0, "limit": 50                   // as list_camera_images: default 50, at most 500
}
// reply
{
  "reconstruction_label": "dino",
  "live_points": 9941,
  "matched": 1204,
  "offset": 0,
  "points": [
    { "id": "pt3d_2db7e1f4_9873", "index": 9873,
      "track_length": 57, "repeat_observations": 0, "rms_error_px": 0.82 },
    // a self-similarity column brings its flag:
    // "max_zncc_self_similarity_radius": 3.0,
    // "max_zncc_self_similarity_radius_is_at_least": true
    …
  ]
}
```

- **The query is core's `query_points`.** A bound keeps the points whose
  value is at least `min` and at most `max`, both inclusive; a bound with
  neither end filters nothing, and every bound must pass. `min` and `max` are
  each a number or the string `"inf"` for `+∞`, so
  `{"column": "centroid_distance", "min": "inf"}` keeps exactly the points at
  infinity, any finite `max` on `centroid_distance` drops them, and a `max` of
  `"inf"` sets no upper end. Sorted by `centroid_distance` they come after
  every finite point ascending and first descending, ahead of any point with
  no value. `seen_in_camera_image`
  keeps the points with an observation in that image. `order_by` sorts by one
  column, ascending unless `descending` is true, stably, so equal values keep
  ascending point index; a point with no value sorts last in either direction
  and fails any bound that sets an end. Without `order_by` the points come in
  ascending point index. `matched` counts every point that passed, and
  `offset` and `limit` take a page of them in that order; an offset past the end
  is an empty page with `matched` still given. `live_points` is the number of
  live points the table has rows for.
- **The columns** are every track table column by its wire name, in core's
  order: `track_length`, `repeat_observations`, `back_facing_observations`,
  `rms_error_px`, `max_error_px`, `x`, `y`, `z`, `centroid_distance`,
  `normal_confidence`, `min_zncc`, `min_blur_matched_bitmap_zncc`,
  `max_zncc_self_similarity_radius`,
  `reference_zncc_self_similarity_radius`,
  `reference_zncc_self_similarity_elongation`, `max_ray_angle_deg`,
  `max_viewing_angle_deg`, `condition_number`, `inverse_depth_z`,
  `view_direction_term_size_stops`, `view_direction_term_range_stops` and
  `max_colour_residual_level_stops`, each
  defined in [core/analysis/track-table.md](../core/analysis/track-table.md)
  § "The columns". The tool's description names them all, with a sentence on
  each column a reader could take for another: `back_facing_observations` is a
  defect count as `repeat_observations` is, `max_error_px` is the worst
  observation where `rms_error_px` is the track's RMS,
  `min_blur_matched_bitmap_zncc` reads the stored blur-matched score
  against the bitmap where `min_zncc` reads `observation_confidence`, a
  `min_` or `max_` column is the minimum or maximum over the track's
  observations and not a bench bar of the same name (`min_zncc` and
  `max_zncc_self_similarity_radius` are also `apply_bench_track_thresholds`
  arguments), and the two `reference_` columns are the reference view's
  self-similarity. Any of them can be bounded, sorted by and returned.
- **`max_colour_residual_level_stops` is read from the colour residual cache**,
  the one `get_colour_residuals` and the Colour Model panel fill
  ([track-table.md](track-table.md#the-colour-residual-column)). *Find points*
  opens no photograph, so a call that names the column, in `bounds`, `order_by`
  or `columns`, is refused while the residuals of the version at the cursor are
  not computed: *"find_points reads the column max_colour_residual_level_stops
  from the colour residuals of {label}, which are not computed for the version
  at the cursor: call get_colour_residuals, which computes them, then call
  find_points again."*. A call that does not name it is unaffected.
- **A lower bound carries a flag.** Each returned value of
  `max_zncc_self_similarity_radius`, `reference_zncc_self_similarity_radius`
  and `reference_zncc_self_similarity_elongation` is followed in its point by
  a boolean under the column's name with `_is_at_least` after it, the core
  table's `TrackTable::is_at_least`: `true` where the true value may be larger
  than the one sent, a radius at the cap of 3 ("3 or further") or one whose
  region ran off the square searched or met a gap, and `false` where the value
  is exact or `null` ([core/analysis/track-table.md](../core/analysis/track-table.md)
  § "Lower bounds"). The elongation is `null` where its short axis is flagged.
  The flag is sent only for a returned column, and a bound or a sort reads the
  number alone: a `max` of `2.5` drops a capped row, and so does a `min` of
  `3.5`, though its true radius may be larger. The tool's description says
  so. The number stays a number rather than becoming a string such as
  `"3+"`, so a reply sorts and compares as the table does.
- **The values returned** are the columns `columns` names, each once, in the
  order named. Without `columns` they are the bound columns and the sorted
  column, in that order, followed by `track_length` and `rms_error_px`, each
  once. `id` is the point's portable id, the `pt3d_<hash>_<index>` form
  `get_point` takes, and `index` its index in the version at the cursor.
- **No value is `null`, and `+∞` is `"inf"`.** Core holds a point's missing
  value as a NaN, and JSON has no NaN, so a missing value is `null`: a point at
  infinity has `null` for `x`, `y`, `z`, `condition_number` and
  `inverse_depth_z` and `0` for `max_ray_angle_deg`, as the core table defines
  them, a track no observation of which was measured has `null` for
  `min_zncc`, a point with no patch frame has `null` for
  `max_viewing_angle_deg` and `back_facing_observations`, and a point with no
  view-direction term has `null` for its size and its range, and a point none of
  whose views has a colour residual `null` for its largest. JSON has no
  infinity either, so the `+∞` a point at infinity has for `centroid_distance`
  is sent as the string `"inf"`, which is a value, not "no value". A count and
  a byte (`track_length`, `repeat_observations`, `back_facing_observations`,
  `normal_confidence`) are integers. The positions are the `f64` the table
  holds; every other value goes through its shortest `f32` spelling, so a
  stored `0.82` reads `0.82` rather than `0.8199999928474426`.
- **The columns come from the track table cache.** The viewer keeps one core
  `TrackTable` per reconstruction for the version at its cursor, keyed by the
  reconstruction and its document serial
  (`AppState::track_tables`, a `TrackTableCache`). The Track Table panel reads
  the same cache, and its quiet table job fills it with the stored columns
  and the computed ones the panel needs
  ([track-table.md](track-table.md) § "Computing the columns"), so a column
  either computed serves both, and the panel and a call with the same bounds see
  the same points. A call does not start the panel's job; a running one is asked
  to stop when *Find points* is queued, and is queued again behind it. A bench step, and a run of an op that
  leaves the reconstruction unchanged, keep the document serial and so keep the table; an edit, an undo or a redo moves it,
  and the cached table is then for another version and is not read. A node
  holds at most one entry: a table computed for another serial replaces it,
  and closing the node drops it.
- **A call whose columns are all cached answers in the frame it is drained.**
  Otherwise it queues **Find points**, an asked-for operation on the fast queue
  that locks nothing, since it pushes no version
  ([background-tasks.md](background-tasks.md) § "Two queues"). Its job computes,
  with `TrackTable::compute`, a table of only the columns the cache lacks, from
  the value at the cursor when the call was made. When it lands the GUI thread
  merges that table into the cached one with `TrackTable::merge`, which moves
  the column arrays and keeps a column the cache already holds, runs the query
  and answers the call. A run that lands after the document serial has moved,
  because an edit or an undo came in while it ran, is dropped with the failed
  row *"Find points of {label} finished, but {label} has changed since it
  started, so its answer was dropped; call find_points again."*, and the call
  is refused with it. A run can also land at its own serial over a cached
  table that lacks a column the call found cached when it queued the run,
  because a run for another version replaced the entry while that version was
  at the cursor and the cursor came back. The run's own columns are merged
  into that table, but the lost ones are not recomputed: a lost bound or sort
  column fails the row *"Find points of {label} finished, but a run for another
  version of {label} replaced the values it needed, so its answer was dropped;
  call find_points again."*, and a lost returned column refuses the call with
  *"{label} changed before its points could be read back; call find_points
  again."*. Like every asked-for task it replies directly when it
  lands within `REPLY_DIRECTLY_WITHIN` and with a handle otherwise
  ([background-tasks.md](background-tasks.md) § "On the wire"); after a handle
  the caller polls `get_background_tasks` until the task has finished and then
  calls `find_points` again, which is answered from the cache. It is listed in
  `get_scene`'s `background_tasks` and by `get_background_tasks`, and is
  cancelled by `cancel_background_tasks`. A cancelled run caches nothing.
- **It runs beside a slow task.** Because it locks nothing, a busy node does
  not refuse it: a bundle adjustment holding the node leaves `find_points`
  reading the version on screen, which is the value the adjustment was handed.
  A camera model proposal open on the node does not refuse it either.
- **The Action Log.** The call writes its `Query` row when it is drained, as
  every read does (`find_points dino 0..50`). A call that starts *Find points*
  also gets the task's row when it lands, *"Found 1204 of 9941 points in
  dino"*, filed under the same `Query` kind, since every asked-for task writes
  the row it ends with ([background-tasks.md](background-tasks.md) § "When it
  finishes"). A call answered from the cache writes the `Query` row alone.
- **Refusals.** A column name that is not a track table column is refused at the
  parse, *"find_points does not know the column "error" — the columns are
  track_length, repeat_observations, …"*, in `bounds`, `order_by` and `columns` alike.
  The Track Table's picture columns, `crop` and `patch`, are refused there too,
  with a sentence of their own: *"find_points does not take the column "crop":
  picture columns belong to the Track Table panel only, and screenshot
  {"panel_name": "track_table"} shows them. The columns are track_length, …"*
  ([track-table.md](track-table.md) § "The Crop column"). A column the
  reconstruction cannot supply, `normal_confidence` on a file with no such
  stored column for one, is refused with *"{label} cannot supply the column
  normal_confidence: the columns it can supply are …"*
  (`track_table::cannot_supply_sentence`), the sentence the Track Table
  panel's note on such a column opens with ([track-table.md](track-table.md)
  § "What it shows"). A bound whose `min` is
  above its `max` is refused, *"find_points wants each bound's min to be at most
  its max — got min 5 and max 3 for track_length."*. A string for `min` or
  `max` other than `"inf"` is refused, *"find_points.bounds wants min to be a
  number or the string "inf" — got the string "infinity"."*, rather than read
  as no bound. A camera image out of
  range or not found by name gets the refusal every tool that takes
  `camera_image` gives.

**The reply is a page of summary values.** At most 500 rows of a few numbers
each, so it does not break the rule `get_scene` states: no tool returns a whole
column or a whole track table, and `find_points` returns at most a page of
summary values.

The three tracks the 2026-10-05 bug bash searched for with 9,941 `get_point`
calls take three calls:

- `{seen_in_camera_image: 2, bounds: [{column: "track_length", min: 16, max: 20}]}`
- `{seen_in_camera_image: 56, bounds: [{column: "track_length", min: 4, max: 4}]}`
- `{order_by: {column: "track_length", descending: true}, limit: 1}`

### `get_track_table_query` / `set_track_table_query`

These two read and write the Track Table panel's query
([track-table.md](track-table.md) § "The query is panel state") as one
document, so an agent can set up the table a person sees, and the 3D view it
filters, before a `screenshot`, without clicking through the boxes. The
handlers are
[mcp/track_table_query.rs](../../crates/sfm-explorer/src/mcp/track_table_query.rs),
and the document and the merge are
[track_table_panel/wire.rs](../../crates/sfm-explorer/src/track_table_panel/wire.rs).

`get_track_table_query` takes no arguments and returns the document, with the
label of the reconstruction the panel shows:

```jsonc
{
  "track_table_query": {
    "bounds": [ { "column": "track_length", "min": 3.0 },
                { "column": "centroid_distance", "min": "inf" } ],
    "order_by": { "column": "rms_error_px", "descending": true },   // or null: point order
    "columns": ["crop", "patch", "track_length", "rms_error_px",
                "centroid_distance", "max_ray_angle_deg"],
    "seen_in_selected_camera_image": false,
    "filter_3d": "off"                       // "off" | "dim" | "hide"
  },
  "reconstruction_label": "dino"             // the selected one, or null with none loaded
}
```

`set_track_table_query` takes any subset of the same five fields and leaves
every omitted one alone, as `set_viewer_3d_display` does:

```jsonc
{ "bounds": [ { "column": "rms_error_px", "max": 1.5 } ], "filter_3d": "dim" }
{ "order_by": null }
{ "columns": ["crop", "track_length", "max_ray_angle_deg"] }
```

The reply is the whole document, exactly as `get_track_table_query` would
return it.

- **One vocabulary with `find_points`.** `bounds` and `order_by` take the
  columns, the ends and the sort `find_points` takes, through the same parsers
  (`Args::column_bounds`, `Args::order_by`): `min` and `max` are each a number
  or `"inf"` for `+∞`, both inclusive, and `order_by` is
  `{column, descending?}`, ascending unless `descending` is true. So the
  panel's rows under a query set here are the points a `find_points` call with
  the same `bounds` and `order_by` matches, in the same order, for the
  reconstruction the panel shows. A bound reads the number alone, so a capped
  self-similarity radius (`3+`) is dropped by a `max` of `2.5` here as it is
  there.
- **What each field does.** `bounds` replaces every bound box: each column
  named gets its `min` and `max`, written into the boxes as a person would type
  them (`1.5`, `inf`), and every other column's boxes are cleared, so `[]`
  clears them all. A bound with neither end clears its column. `order_by: null`
  puts the rows back in point order, as a click on the Point heading does.
  `columns` names the columns the query shows and hides the rest, and takes the
  picture columns `crop` and `patch` beside every track table column; it
  decides every defect count too, as a tick or an untick in the Columns menu
  does, so a defect count it leaves out no longer shows itself.
  `seen_in_selected_camera_image` is the *Seen in selected image* box, which
  keeps the points of the camera image selected in the reconstruction the
  panel shows. `filter_3d` is *Filter the 3D view*: `"off"` clears the box,
  and `"dim"` and `"hide"` tick it with that choice.
- **The panel's rule for hidden columns holds.** A column that holds a bound
  or the sort is never hidden. Without `columns`, a bound or a sort that lands
  on a hidden column shows it; with `columns`, leaving out such a column is
  refused, *"set_track_table_query cannot leave the column rms_error_px out of
  columns: it holds a bound or the sort. List it in columns, or clear its bound
  and the sort, so that a hidden column never filters or orders the rows."*.
- **What the get reports.** `bounds` lists, in `TrackTableColumn::ALL` order,
  each column whose boxes set an end, with only the ends they set; a box whose
  text is not a number sets no bound and is left out. `columns` is the query's
  columns, the picture columns first: a defect count that shows itself because
  the reconstruction on show has a defect in it is not listed until a
  `columns` names it, and a column the reconstruction cannot supply is listed
  and not drawn. The reply says nothing of the rows: the panel computes them
  on its next frame, and `find_points` with the same bounds counts them.
- **Which reconstruction.** The query is one for whichever reconstruction is
  selected, as the panel's is, so a call names no reconstruction and the query
  carries over when another is selected. `reconstruction_label` names the one
  it applies to now. A column that reconstruction cannot supply is accepted,
  since the query is kept for one that can, and the panel says it is not
  applied ([track-table.md](track-table.md) § "What it shows").
- **The panel need not be open.** The panel keeps its query in its own state
  and publishes it on `AppState` (`AppState::track_table_query`, a
  `PublishedQuery`) at the end of every frame, drawn or not
  (`TrackTablePanel::after_dock`). The get reads that copy, and the set writes
  the merged query there, where the panel takes it at the start of its next
  frame. A call that finds the panel closed opens it as `show_panel` does, with
  the `Opened Track Table panel` row; a call that finds it open leaves it where
  it is, raised or behind another tab, where *Filter the 3D view* still holds.
- **Refusals are atomic.** At the parse: a column name that is neither a track
  table column nor a picture column, in `bounds` and `order_by` with
  `find_points`' sentence under this tool's name and in `columns` with *"…
  the Track Table's columns are crop, patch, track_length, …"*; a picture
  column as a bound or a sort, *"set_track_table_query does not bound or sort
  by the column "crop": a picture column holds no numbers, so it can only be
  shown, in columns. The columns it bounds and sorts by are track_length, …"*,
  of the shape of `find_points`' refusal of one; two bounds on one column,
  since the panel holds one minimum and one maximum per column; a `min` above
  its `max` and a string other than `"inf"`, in `find_points`' words; a
  `filter_3d` other than the three; and a call naming nothing. After the
  parse, the one refusal is a `columns` that leaves out a held column. A call
  refused changes nothing.
- **The Action Log.** The get writes its `Query` row. Every control the set
  changed is one `Display` row, as the agent, in the words of the panel's
  controls; a control that did not change writes nothing:

  | Field | Text |
  |-------|------|
  | `bounds` | `Track Table: minimum Error (px) 1.5` / `Track Table: maximum Distance cleared`, one row per box that changed, named as `get_widgets` names the box |
  | `order_by` | `Track Table: sorted by Error (px), decreasing` / `… increasing` / `Track Table: sorted by point` |
  | `columns` | `Track Table: Columns Patch, Track, Error (px)`, the headings the query then shows, once per call |
  | `seen_in_selected_camera_image` | `Track Table: Seen in selected image {on|off}` |
  | `filter_3d` | `Track Table: Filter the 3D view on, Dim` / `… on, Hide` / `Track Table: Filter the 3D view off` |

  The panel's own controls write no rows, so these are the agent's alone.

### `open_reconstruction` / `close_reconstruction`

```jsonc
// open_reconstruction { "path": "C:/work/global.sfmr" }
// -> the new reconstruction's entry, as get_scene renders it, plus `already_open`
{ "label": "global", "already_open": false, /* … */ }

// close_reconstruction { "reconstruction_label": "global" }  or  { "all": true }
{ "closed": ["global"], "discarded": [] }

// close_reconstruction { "reconstruction_label": "global",
//                        "force_close_no_confirmation_no_save": true }
{ "closed": ["global"], "discarded": ["global"] }
```

`open_reconstruction` is `AppState::start_open`, a background open
([background-tasks.md](background-tasks.md) § "Opening a file"): the file is
read, and the thumbnails and patch bitmaps it does not carry are built for
display, on a worker, before the node appears. It replies the way every
background tool does. An open that lands within `REPLY_DIRECTLY_WITHIN` answers
with the entry above; one still running or waiting answers with the handle,
`running: true`,
`operation: "Open"`, `queue: "fast"`, the file's stem as
`reconstruction_label` and an `operation_id` for `get_background_tasks`, and the
node appears when the open lands. An open runs from the fast queue, so one
started while another fast task runs waits behind it, and a handle given while
it waits carries `waiting: true`; one started while a slow task, such as a
bundle adjustment, runs starts at once. It **always appends**: opening a path
that is already open opens it a
second time, as a second node with a history of its own, and `already_open:
true`, decided when the call is made, says that happened. The returned `label`
may differ from the file stem, since `unique_label` disambiguates a collision as
`global (2)`, so the agent must read the label back rather than assume it.

A refusal to begin is a tool error, not a silent status line (§ "Errors"), and
immediate: a path that is not a file, or one that is not a reconstruction file,
such as a directory or a photograph, whose refusal says that the viewer opens
`.sfmr` files and names those a directory holds or how to make one
([background-tasks.md](background-tasks.md) § "Opening a file").
`start_open` returns it and writes no Action Log entry, so the caller words it:
the File menu records `Failed to load …`, the drain records
`open_reconstruction failed: …`, and either way one failure produces one entry.
A file that turns out unreadable once the open is running ends the task with
its failed entry, and the deferred reply carries the same sentence as its
refusal.

`close_reconstruction` takes `reconstruction_label` or `all: true`, and refuses
both at once: "close this one" and "close everything" are different requests,
and a call carrying both has no answer.

**It is refused while a reconstruction being closed has changes that are not
on disk**, the named node or, with `all: true`, any node, where the Scene
panel's Close or File ▸ Close All would put up the close prompt
([saving.md](saving.md) § "The close prompt"). It refuses as `quit` does (§
"`quit`"): the refusal names the dirty reconstructions in the prompt's
sentence (`close_prompt::unsaved_changes_sentence`), then the two ways on,
saving them with `save_reconstruction` or closing with
`force_close_no_confirmation_no_save: true`, and the nodes and their histories
stay as they were. A camera model proposal open on a node being closed is
applied first (§ "`propose_camera_model` / `cancel_camera_model_proposal`"),
so a node that Apply gives a version is dirty when it is asked about, as it
is in the window. A busy node is refused with the busy sentence before
that question, since no argument closes it.

**`force_close_no_confirmation_no_save`** is the prompt's Don't Save, given in
advance: the nodes close with no prompt and nothing is written, and the
reply's `discarded` lists the reconstructions whose changes were lost, empty
when none had any. The name is `quit`'s argument with the verb of this tool,
long on purpose for the same reason. It defaults to `false`.

### The six selection tools

```jsonc
// select_reconstruction     { "reconstruction_label": "global" }
// select_camera_image       { "reconstruction_label": "seoul_bull",
//                             "camera_image": 3 }
// select_camera_image       { "reconstruction_label": "seoul_bull",
//                             "camera_image": "images/IMG_0042.jpg" }
// select_camera_intrinsics  { "reconstruction_label": "seoul_bull",
//                             "camera_intrinsics_index": 0 }
// select_point              { "point": "pt3d_a1b2c3d4_1207" }  // or bare index
// select_annotation         { "reconstruction_label": "dino",
//                             "annotation_kind": "distance", "annotation_index": 2,
//                             "vertex": 0 }
// select_annotation         { "reconstruction_label": "dino",
//                             "annotation_kind": "edge", "annotation_index": 0,
//                             "vertex": 1 }
// clear_selection           { "scope": "all" }
//   scope: "all" | "camera_image" | "camera_intrinsics" | "point"
```

All six return the same thing — the resulting `selection` block, exactly as
`get_scene` renders it — so the agent sees what the invariants did to its
request rather than assuming it got what it asked for:

```jsonc
{ "selection": { "reconstruction_label": "seoul_bull", "camera_image": {...},
                 "camera_intrinsics": {...}, "point": null,
                 "annotation": { "reconstruction_label": "dino",
                                 "annotation_kind": "distance",
                                 "annotation_index": 2 },
                 "vertex": 0 } }
```

`annotation` is the one selected stored annotation, of either kind, or null.
`annotation_kind` is `distance` or `edge`, and `annotation_index` is the row
within that kind. The two together name a stored annotation to every tool that
takes one.

`vertex` is the index of the selected vertex
([bench.md](bench.md#the-selected-vertex)), null where none is. It is a vertex of
the annotation item focused on the bench, or, where none is focused, of
`annotation`. So it can be set while `annotation` is null: a focused item that
came from no stored row has vertices too. A distance's vertex 0 is
endpoint `a` and 1 is `b`.

A call carries one target, because `AppState`'s setters are coupled and each
coupling is what keeps two panels from ever showing two different files'
selections:

- `select_camera_image` also selects the intrinsics that image was shot through,
  and the reconstruction that owns it.
- `select_camera_intrinsics` clears the camera image, unless that image uses
  those intrinsics.
- `select_annotation` selects the one annotation, a distance or an edge, and
  its reconstruction, and nothing else, as a click on its Annotations row does
  (`AppState::select_annotation`): no image and no point, and the views do not
  move. It replaces whatever annotation was selected, of either kind. It takes
  `annotation_kind` and `annotation_index`, the row within that kind as
  `list_annotations` reports it, both required, and `reconstruction_label`,
  which defaults to the selected reconstruction. An index past the rows is
  refused with the count, `dino stores 2 edge annotations, so there is no
  annotation_index 2`, and a refused call changes nothing. It pushes no
  version, so it is taken while a background task holds the node, as every
  selection tool is.
- `select_annotation` naming a `vertex` does what a click on the vertex in
  Annotation View does, on the endpoint's block or the edge's row: the
  annotation, then the vertex's camera image with its pixel for Image Detail
  to reveal, then the vertex; the selected point stays
  ([annotation-view.md](annotation-view.md) § "The selection"). While the item
  that came from that row is focused, the vertex selected is the item's at that
  index. A vertex the annotation, or that item, does not have is refused with
  the count, `edge #0 has 3 vertices, so there is no vertex 3`, and selects
  nothing. A camera image other than the vertex's clears the vertex.
- Every other selection tool keeps the selected annotation only inside
  the reconstruction it leaves selected, and `clear_selection`
  with scope `all` clears it and the vertex.
- `select_reconstruction` drops finer selections belonging to other
  reconstructions.
- While a bench item is focused, `select_point` of any point but that item's
  origin unfocuses it, and `select_reconstruction`, `select_camera_image`,
  `select_camera_intrinsics` or `select_point` naming another reconstruction
  unfocuses it, each with a `Stopped editing` row and no version. An image or
  intrinsics of the item's own reconstruction, the origin, and
  `clear_selection` keep it focused ([track-view.md](track-view.md)
  § "Transitions"). While an annotation item is
  focused, `select_annotation` of any stored row but the item's origin
  unfocuses it in the same way, a row of the other kind included
  ([bench.md](bench.md) § "The focused item"). An agent that selects
  points while working on a track names the track on every bench call, which
  the bench tools allow.
- While a camera is held for Move Camera, `select_reconstruction`,
  `select_camera_image`, `select_camera_intrinsics`, `select_point`,
  or `select_annotation` naming another reconstruction
  than the held camera's ends the lock after the drain, as a commit when the
  camera has been moved and silently otherwise, as the same selection made by hand does
  ([edits/move-camera.md](edits/move-camera.md)).

The joint states are reached by composing calls. A camera image and a point can
be selected together when they belong to one reconstruction:
`select_camera_image` then `select_point` gets there, since the second filters
the image only on the reconstruction and so keeps it. Either order works.

`clear_selection` exists because deselecting is not `select_*` with a null, and
because selection is *visible*: a selected image tints its frustum cyan and a
selected point turns its track orange, so an agent that wants a clean render
before `screenshot` needs a way to say so. Its `scope` follows the viewer's own
rule — `"camera_image"` drops the camera image and keeps the intrinsics
(dismissing a photograph says nothing about the lens, per
`AppState::select_image`), `"all"` drops everything.

### `list_annotations` / `get_annotation`

```jsonc
// list_annotations  { "reconstruction_label": "seoul_bull" }
// get_annotation    { "reconstruction_label": "seoul_bull",
//                     "annotation_kind": "distance", "annotation_index": 0 }
// get_annotation    { "reconstruction_label": "seoul_bull", "item": "edge #0" }
```

The annotations a reconstruction stores, read as the Scene tree's Annotations
rows and Annotation View read them ([scene-graph.md](scene-graph.md)
§ "Tree rows", [annotation-view.md](annotation-view.md)): the measurements,
each a stated length between two endpoints, whose one kind is the *distance*,
and the geometric annotations
([stored-annotations.md](../core/reconstruction/stored-annotations.md)), which
mark a place in the photographs and state no quantity, whose one kind is the
*edge*. They are not the annotations of a tool, the hints each entry of
`tools/list` carries (§ "The tool surface").

A stored annotation is named by `annotation_kind`, `distance` or `edge`, and
`annotation_index`, its row within that kind. The kind is required wherever an
index is given, since the index alone names a row of each: *get_annotation
needs annotation_kind.* An index past the rows is refused with the count, *dino
stores 2 edge annotations, so there is no annotation_index 2*, as is any index
where there is none of the kind. `get_annotation` takes `item` instead for an
annotation item on the bench, and a call naming neither is refused. Both tools
read the version on screen and change nothing.

`list_annotations` answers the reconstruction's `reconstruction_label`, its
`world_space_unit`, its `annotation_counts` (as `get_scene` gives them, one
count per kind) and `annotations`, one entry per annotation, the distances
first and then the edges, each in stored order, empty for a reconstruction
that stores none.

**Every annotation is one document shape**, whatever its kind:

```jsonc
{ "annotation_kind": "edge", "annotation_index": 0,
  "label": "ridge",
  "row_text": "Edge #0  ridge  3 vertices in 2 images",  // the Scene tree row
  "vertex_count": 3,
  "camera_image_count": 2,        // the different images its vertices are in
  "vertices": [ { "vertex": 0,    // its index in the annotation
                  "camera_image": 3, "camera_image_name": "IMG_0004.jpg",
                  "pixel": [120.5, 250.25] }, ... ] }  // x, y in that image, top-left origin
```

A distance's two endpoints are its `vertices`, so an agent finds where any
annotation is in one field, and the index of an entry there is the `vertex`
that `select_annotation` takes and the `selection` block reports. Beside the
common fields a distance has its own:

```jsonc
{ "annotation_kind": "distance", "annotation_index": 0,
  "label": "ear to ear",
  "row_text": "Distance #0  ear to ear  12 cm  → 11.94 cm  −0.5%",
  "vertex_count": 2, "camera_image_count": 2,
  "stated_distance": 12.0, "unit": "cm",
  "result": { "state": "with_unit", "reconstructed_distance": 11.94,
              "error": -0.06, "error_percent": -0.5, "implied_scale": 1.005 },
  "vertices": [ { "vertex": 0, "endpoint": "a", "camera_image": 3,
                  "camera_image_name": "IMG_0004.jpg",
                  "pixel": [412.3, 230.5], "resolved": true,
                  "past_border_patch_widths": 0.0,
                  "extrapolated_from": null }, ... ] }
```

A distance always has two entries in `vertices`, and `vertex_count` 2: entry 0
is endpoint `a` and entry 1 endpoint `b`, and one that is not placed is null.
`camera_image_count` counts the images of the placed ones. `resolved`,
`past_border_patch_widths` and `extrapolated_from` are on an edge's vertices too, read
under their side flags.
`past_border_patch_widths` is how far the endpoint was extrapolated past the
nearest patch's border, or past the texel of its measured surface nearest the
place on the patch, as a fraction of the patch's full width, `0` where a
square holds the pixel and null where the endpoint has no position
([measurement-endpoint.md § "Past a square's border"](../core/reconstruction/measurement-endpoint.md#past-a-squares-border)).
`extrapolated_from` says which of the two was continued, `patch_plane` or
`measured_surface`, and is null where the endpoint was not extrapolated or has
no position. It is what says that an endpoint was extrapolated: a surface's
place can be `0` past it, over a texel.

`result.state` is one of `with_unit` (the file declares a `world_space_unit`:
the reconstructed distance and the error in the distance's own unit, the
error as a percentage, and `implied_scale`, stated over reconstructed),
`scene_units` (it declares none: `scene_distance`, and `unit_per_scene_unit`,
the length of one scene unit in the distance's unit), `at_infinity` and
`refused`, each of the last two naming the `endpoint`, `not_placed`, naming
the `endpoint` that is not placed, and `no_stated_distance`, for a
distance that states none and whose endpoints are both finite: its
`reconstructed_distance` in the file's `world_space_unit`, named by `unit`, or
in scene units where `unit` is null. A distance that states none has
a null `stated_distance` and keeps its `unit`. Every reading is in the
file's own coordinates: a display transform never scales one.

`get_annotation` gives the same document with more in each vertex.

**A distance's vertex** has, in place of `resolved`, its `position_unit` (the
file's `world_space_unit`, null where it declares none), its `resolution`
(`chosen`, an index into
`candidates`, and each candidate's `point`, `point_id`, `observation`,
`patch_coords`, `past_border_patch_widths`, `extrapolated_from`, not null where
no square holds the pixel and the position is extrapolated,
`extrapolated_from_texel`, the texel at whose height the surface is continued,
`row · R + column`, null for the other two, `position` or `direction`, `depth`,
`standing`, `exclusion` and a ranked candidate's `cost` factors, as
[measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)
names them) and its `refusal` (`sentence`, which names the remedy,
`short`, the words the row shows, and `nearest`, for a pixel no square reaches
the `point`, `observation` and `past_border_patch_widths` of the square that
ends nearest it, null otherwise), one of the two null. The distance also has
`median`, the header's comparison line (`count`,
`median_unit_per_scene_unit`, `deviation_percent` and `text`), null with fewer
than two distances that state a length and have a reading.

**An edge's vertex** has its tangent and side flags:

```jsonc
{ "vertex": 2,
  "camera_image": 1, "camera_image_name": "IMG_0004.jpg",
  "pixel": [120.5, 250.25],
  "tangent": [0.6000000238418579, 0.800000011920929],
  "surface_left": true, "surface_right": false,
  "position_unit": "m",
  "resolution": {
    "chosen_side": "left",             // whose chosen candidate is the position
    "left": { "resolution": { "chosen": 0, "candidates": [ /* an endpoint's */ ] },
              "refusal": null },
    "right": null,                     // not flagged
    "distance_between_sides": null },  // in scene units; both sides finite
  "refusal": null }
```

`tangent` is the edge's unit direction at the vertex in the pixel axes of the
vertex's own image, pointing the way the vertex index increases, and
`surface_left` and `surface_right` say whether there is a surface to the left
and to the right of the edge there, left and right being a driver's when
driving along the tangent on the image
([sfmr-file-format.md](../formats/sfmr-file-format.md#10-annotations-optional-version-17)).
The pixel and the tangent are the file's `float32` values, so a tangent
entered as `0.6` reads as the nearest `float32`.

The vertex's 3D position is read under its side flags
([measurement-endpoint.md § "An edge's vertex"](../core/reconstruction/measurement-endpoint.md#an-edges-vertex)),
the one Annotation View shows. Each flagged side of its `resolution` has its own
`resolution` or `refusal`, an endpoint's, the other null. Where no flagged side has
a position, `resolution` is null and `refusal` has the `sentence` that names the
side and the remedy, `short`, the words the row shows, `left` and `right`, each
flagged side's own refusal, and `unrestricted`, the `side` and the `resolution`
that would answer without the flags, null where none would. An item's vertices, and
the `vertex` in a step tool's reply, have the same fields.

`get_annotation` with `item` reads an annotation item on the bench as the
item holds it, with the steps on it that no commit has written, and a
distance's readings live, as Annotation View's edited mode reads them
([annotation-view.md](annotation-view.md) § "Live readings"). The document is
a stored annotation's, with what says where the item is held in place of
`annotation_index` and `row_text`:

```jsonc
{ "reconstruction_label": "seoul_bull",
  "item": "edge #0", "kind": "annotation", "focused": true,
  "annotation_kind": "edge",
  "origin": { "annotation_index": 0 },  // the row its commit would replace,
                                        // or null where it would append one
  "label": "ridge",
  "vertex_count": 3, "camera_image_count": 2,
  "vertices": [
    { "vertex": 0, /* a stored vertex's fields */
      "offered_tangent": { "tangent": [0.0, 1.0], "from": "next_vertex",
                           "reason": null } },
    { "vertex": 2, /* … */
      "offered_tangent": { "tangent": null, "from": null,
        "reason": "no neighbouring vertex is in this vertex's image at another pixel, so nothing gives a direction there" } }
  ] }
```

The first six fields after `reconstruction_label` head the item's entry in
`get_bench` too. A `pixel` is the item's own `float64`, which a commit narrows
to the file's `float32`. A distance item's `median` leaves the item's origin
out. A label that names no item on the bench, or a track, is refused saying
so (*"nose is a track, not an annotation."*).

**The offered tangent.** Each vertex of an edge item also carries
`offered_tangent`, what core's `offer_edge_vertex_tangent` answers for it
([editable-annotation.md](../core/bench/editable-annotation.md)): a tangent
worked out from the vertex's neighbours in its own image, by their pixels.
`tangent` is the unit vector and `from` says which neighbours it is from:
`next_vertex` (the direction to the next vertex), `previous_vertex` (the
direction from the one before) or `bisector` (both). Where nothing is offered,
`tangent` and `from` are null and `reason` is the sentence that says why: no
neighbour is in the vertex's image at another pixel, or the edge doubles back
at the vertex. It is an offer and not what the vertex holds, which is its
`tangent`: reading it changes nothing, and it is worked out again on every
read, so it follows the neighbours as they are added, moved and removed. A
caller takes it by passing it to `set_bench_edge_vertex_tangent`. A stored
annotation's vertices carry no `offered_tangent`. The read is not refused on
a view-only bench or while a task holds the node.

The selected annotation, which a click on an Annotations row and
`select_annotation` set, is the `selection` block's `annotation`
(§ "The six selection tools").

### `put_annotation_on_bench` / `create_bench_edge` / `commit_bench_annotation` / `delete_annotation`

```jsonc
// put_annotation_on_bench  { "reconstruction_label": "seoul_bull",
//                            "annotation_kind": "edge", "annotation_index": 0 }
// create_bench_edge        { "reconstruction_label": "seoul_bull",
//                            "camera_image": "IMG_0004.jpg", "pixel": [120.5, 250.25],
//                            "tangent": [3, 4],
//                            "surface_left": true, "surface_right": false }
// commit_bench_annotation  { "reconstruction_label": "seoul_bull", "item": "edge #0" }
// delete_annotation        { "reconstruction_label": "seoul_bull",
//                            "annotation_kind": "distance", "annotation_index": 0 }
```

The tools that put a stored annotation on the bench, write an annotation item
into the reconstruction and delete a stored annotation, each for a distance and
for an edge alike, and the one that starts a new edge
([bench.md](bench.md) § "Annotation items", § "Measurement items");
`create_bench_distance`, which starts a new distance, is in § "The bench
family". Each takes
`reconstruction_label`, and the two that name a stored annotation take
`annotation_kind` and `annotation_index`, both required. Each answers
as an edit does: the version at the cursor with its `label`, `changed`
(whether a version was pushed) and `report`, the Action Log row it wrote.
`discard_bench_item` takes an annotation item off the bench, and
`focus_bench_item`, `unfocus_bench_item`, `rename_bench_item` and
`clear_bench` treat it as any other item (§ "The bench family").

An edge item's vertices and its label are changed by the eight step tools of
§ "The edge item's step tools", and a distance item's label, stated distance
and endpoints by those of § "The bench family". An edge started with `create_bench_edge` has
one vertex, which a commit refuses, since a stored edge has at least two;
`add_bench_edge_vertex` adds the second.

`put_annotation_on_bench` is an Annotations row's double-click without the
raise of Annotation View, or the framing of a distance
(`AppState::put_annotation_on_bench`): the annotation
selected, put on the bench as `edge #0` or `distance #0` and focused, in one version, `Put edge #0 on the bench`,
or its item focused with no version where it is on the bench already. The
reply adds `item`, the item's label, and where the item was there already
(`changed: false`) its `report` says so: *Put edge #0 on the bench: no effect,
it is on the bench already as edge #0, now the focused item*, as
`create_bench_track`'s does, since its `label` is then the label of a version an
earlier step pushed. It is allowed on
a view-only bench and refused while a background task holds the node.

`create_bench_edge` starts a new edge (`AppState::start_edge`): an annotation
item with one vertex at `pixel` of `camera_image` (an index or a name), put on
the bench and focused in one version, `Put edge from IMG_0004@121,250 on the
bench`. The item is labelled by where it starts, the image stem and the
rounded pixel after `edge from `, with the bench's collision suffix; its own
label is `edge N`, the first `N` from 1 that no stored edge and no annotation
item on the bench holds. `tangent` is the edge's direction at the vertex,
`[dx, dy]` in the image's pixel axes, pointing the way the vertex index will
increase: any finite direction that is not zero is taken and held as a unit
vector. `surface_left` and `surface_right` are both required, with no default,
and at least one is true. The item has no origin. The reply adds `item`,
`camera_image` (the index), `pixel`, `tangent` as the item holds it, and the
two flags:

```jsonc
{ "reconstruction_label": "seoul_bull", "cursor": "v4", "serial": "v4",
  "label": "Put edge from IMG_0004@121,250 on the bench", "dirty": false,
  "report": "Put edge from IMG_0004@121,250 on the bench (v3 → v4)",
  "changed": true,
  "item": "edge from IMG_0004@121,250",
  "camera_image": 1, "pixel": [120.5, 250.25],
  "tangent": [0.6000000238418579, 0.800000011920929],
  "surface_left": true, "surface_right": false,
  "auto_commit": true, "committed": null,
  "commit_refused": "Cannot commit edge from IMG_0004@121,250: a stored edge has at least 2 vertices, and this one has 1." }
```

It is refused while a background task holds the node, on a view-only bench (in
the sentence that ends *then start the edge again.*), and in core's sentence
after *Cannot start an edge there:* for a pixel outside `[0, width) x [0,
height)` of the image, a tangent that is zero, and both flags false
([editable-annotation.md](../core/bench/editable-annotation.md)).

The reply also carries `auto_commit`, `committed` and `commit_refused`, with
the meanings of § "The bench family". A stored
edge has at least two vertices, so `committed` is always null here, and while
Annotation View's Auto-Commit is ticked `commit_refused` is *Cannot commit edge
from IMG_0004@121,250: a stored edge has at least 2 vertices, and this one has
1.*, or the proposal's sentence while a camera model proposal is open on the
node.

`commit_bench_annotation` takes `item`, the focused item where it names none,
and writes it into the reconstruction (`AppState::commit_bench_annotation`):
the row its origin names at the cursor replaced, `Committed edge #0 in
seoul_bull`, or a row appended where it names none, `Added edge #2 in
seoul_bull`, as one `Edit` version. The item stays on the bench, its origin on
the row written, which becomes the selected annotation. The reply adds `item`
and `annotation`, the row written:

```jsonc
{ "reconstruction_label": "seoul_bull", "cursor": "v5", "serial": "v5",
  "label": "Added edge #2 in seoul_bull", "dirty": true,
  "report": "Added edge #2 in seoul_bull (v3 → v5)",
  "changed": true,
  "item": "edge #0",
  "annotation": { "annotation_kind": "edge", "annotation_index": 2,
                  "replaced": false } }
```

A commit onto a row that already holds what the item holds pushes no version
and answers `changed: false`. It is refused while a background task or a
camera model proposal holds the node, on a view-only bench (in the sentence
that ends *then commit the annotation again.*), for a label that names no
item or a track, and in core's sentence after *Cannot commit
edge #0:* for an edge with fewer than two vertices, a label the file does not
store, and a placed vertex whose image is past the image set or whose pixel is
outside its image. A distance's endpoint not placed and a length not stated
are written as absent. *Commit* in Annotation View is this step. While the panel's
Auto-Commit is ticked, each step tool commits the item with its step
(§ "The bench family"), so this tool is for an item that holds what
its row does not. A caller that wants to build an edge on the bench and commit
it once clears the setting first, with `set_annotation_auto_commit`.

`delete_annotation` is *Delete* in an Annotations row's menu
(`AppState::delete_annotation`): one `Edit` version, `Deleted edge #0 in
seoul_bull`. Each row of its kind after it takes the index one lower, and the
selected annotation and every annotation item's origin follow; an item whose origin
was the deleted row stays on the bench, and its commit appends the annotation
again. It is allowed on a view-only bench and refused while a background task
or a camera model proposal holds the node.

### The edge item's step tools

```jsonc
// add_bench_edge_vertex          { "reconstruction_label": "seoul_bull", "item": "edge #0",
//                                  "camera_image": "IMG_0004.jpg", "pixel": [150.5, 290.25],
//                                  "vertex": 1,              // optional: at the end without it
//                                  "tangent": [3, 4],        // optional: the offered one without it
//                                  "surface_left": true, "surface_right": false }  // both or neither
// set_bench_edge_vertex          { "reconstruction_label": "seoul_bull", "vertex": 1,
//                                  "camera_image": "IMG_0004.jpg", "pixel": [152.0, 291.0],
//                                  "tangent": [3, 4] }       // needed for a move to another image
// set_bench_edge_vertex_tangent  { "reconstruction_label": "seoul_bull", "vertex": 1, "tangent": [1, 1] }
// set_bench_edge_vertex_sides    { "reconstruction_label": "seoul_bull", "vertex": 1,
//                                  "surface_left": true, "surface_right": true }
// set_bench_edge_sides           { "reconstruction_label": "seoul_bull",
//                                  "surface_left": false, "surface_right": true }
// reverse_bench_edge             { "reconstruction_label": "seoul_bull" }
// remove_bench_edge_vertex       { "reconstruction_label": "seoul_bull", "vertex": 1 }
// set_bench_annotation_label     { "reconstruction_label": "seoul_bull", "label": "left rim" }
```

The eight tools that edit an edge item on the bench, each one of core's
steps on an editable edge
([editable-annotation.md](../core/bench/editable-annotation.md)) made through
`AppState::step_bench_edge`, or, for the label, which
is a distance's too, `AppState::set_bench_annotation_label` ([bench.md](bench.md)
§ "Annotation items"). With `create_bench_edge` and `commit_bench_annotation` they build an
edge of two or more vertices from nothing and write it, and with
`put_annotation_on_bench` they edit a stored one.

Each takes `reconstruction_label` and `item`, the focused item where it names
none. A vertex is named by `vertex`, its index in the edge from 0, as
`get_annotation` with `item` lists the vertices. Each step is **one version**,
so `undo` takes it back and `redo` makes it again, and the item stays focused.
**The steps follow Annotation View's Auto-Commit**
([annotation-view.md](annotation-view.md) § "Auto-Commit"), which is ticked at
launch. While it is ticked the item is committed with the step, in the same
version, as `commit_bench_annotation` would: one `Edit` version labelled with
both, `Reversed edge #0 and committed edge #0 in seoul_bull`, or `… and added
edge #2 in seoul_bull` for the step that adds a new edge's second vertex, so
one `undo` takes back both. While it is clear a step is a bench version with one
`Bench` row, the node is not marked dirty, and the stored row changes only when
`commit_bench_annotation` is called. A step that leaves the item as the file
would store it
pushes no version and answers `changed: false`, its `report` the row with
*no effect* and why.

The reply is the edit reply with `item`, `annotation_label` (the annotation's
own label after the call; `label` is the version's), `vertex_count`, and, for
the four tools that add or change one vertex, `vertex`: that vertex as the
item holds it after the call, in the shape `get_annotation` with `item` gives
a vertex, its `offered_tangent` included. It also carries `auto_commit`, the
setting; `committed`, the row the item was committed under, as
`commit_bench_annotation`'s `annotation` names it (`annotation_kind`,
`annotation_index`, `replaced`), or `null` where the setting is clear or the
step changed nothing; and, where the commit was refused and the step stands on
the bench alone, `commit_refused`, the sentence. That is an edge with one
vertex, such as a stored edge of two with one removed, whose row then keeps
both, and any step while a camera model proposal is open on the node.

```jsonc
{ "reconstruction_label": "seoul_bull", "cursor": "v5", "serial": "v5",
  "label": "Added vertex 1 of edge from IMG_0004@121,250 at IMG_0004.jpg (150.5, 290.2), its tangent worked out from the vertex before it and added edge #2 in seoul_bull",
  "dirty": true, "report": "… (v4 → v5)", "changed": true,
  "item": "edge from IMG_0004@121,250", "annotation_label": "edge 1",
  "vertex_count": 2,
  "vertex": { "vertex": 1, "camera_image": 1, "camera_image_name": "IMG_0004.jpg",
              "pixel": [150.5, 290.25],
              "tangent": [0.6000000238418579, 0.800000011920929],
              "surface_left": true, "surface_right": false,
              "offered_tangent": { "tangent": [0.6000000238418579, 0.800000011920929],
                                   "from": "previous_vertex", "reason": null } },
  "tangent_from": "previous_vertex",
  "auto_commit": true,
  "committed": { "annotation_kind": "edge", "annotation_index": 2, "replaced": false } }
```

| Tool | The step | Its version's label, before the commit's |
|---|---|---|
| `add_bench_edge_vertex` | One more vertex at `pixel` of `camera_image`, which may be any image of the reconstruction. It goes at the end, or takes the index `vertex`, from 1 to the number of vertices, the vertices from there on each moving up by one. No vertex is added before vertex 0, since core's `add_edge_vertex` places a vertex after another one: an edge is extended at its start by `reverse_bench_edge`, an add at the end, and `reverse_bench_edge` again. | `Added vertex 2 of edge #0 at IMG_0004.jpg (150.5, 290.2)`, with `, its tangent worked out from the vertex before it` (or `the vertex after it`, or `the vertices before and after it`) where no `tangent` was given |
| `set_bench_edge_vertex` | The vertex moved to `pixel` of `camera_image`. It keeps its flags. Within its image it keeps its tangent unless `tangent` is given; a move to another image needs `tangent`, since the one held is a direction in the other image's axes. | `Moved vertex 1 of edge #0 to IMG_0004.jpg (152.0, 291.0)` |
| `set_bench_edge_vertex_tangent` | The vertex's tangent, any finite direction that is not zero, held as a unit vector. It is not compared with the neighbouring vertices. | `Set the tangent of vertex 1 of edge #0 to (0.707, 0.707)` |
| `set_bench_edge_vertex_sides` | The vertex's two flags, both required, at least one true. | `Set the sides of vertex 1 of edge #0 to left and right` (or `left`, or `right`) |
| `set_bench_edge_sides` | The two flags of every vertex. | `Set the sides of edge #0 to right` |
| `reverse_bench_edge` | The vertices in the opposite order, each tangent negated and each vertex's two flags exchanged, so every tangent still points the way the vertex index increases and every flag still states the same side of the edge in the photograph. | `Reversed edge #0` |
| `remove_bench_edge_vertex` | The vertex taken out; the others keep their order, tangents and flags. | `Removed vertex 1 of edge #0` |
| `set_bench_annotation_label` | The annotation's own label, kept as given. It is not the item's bench label, which `rename_bench_item` changes. | `Set the label of edge #0 to "left rim"` |

**A vertex added with no `tangent` takes the offered one.** The stored edge
requires a tangent at every vertex, and the viewer either takes the one the
caller enters or works one out
([geometric-annotations.md](../drafts/geometric-annotations.md) § 6). So
`add_bench_edge_vertex` without `tangent` gives the new vertex the tangent
`offer_edge_vertex_tangent` offers for it in its place, the value
`get_annotation` would show as its `offered_tangent`, and the reply's
`tangent_from` says which neighbours it came from (`previous_vertex`,
`next_vertex` or `bisector`); with `tangent` given, `tangent_from` is
`argument`. Where nothing is offered, because no neighbour is in the vertex's
image at another pixel or because the edge would double back at it, the call
is refused with the reason and what to pass: *Cannot add a vertex to edge #0
with no tangent given: no neighbouring vertex is in this vertex's image at
another pixel, so nothing gives a direction there. Pass tangent, the edge's
direction at the vertex as [dx, dy] in its image's pixel axes.* The tangent is
taken once: it does not follow the neighbours afterwards, and
`offered_tangent` shows what the offer has become.

**The flags of an added vertex.** `surface_left` and `surface_right` are given
together or not at all. With neither, the vertex takes the flags of the
vertex before it, also where that vertex is in another image. One flag alone
is refused.

**Refusals.** Every one of the eight is refused while a background task holds
the node and on a view-only bench (in the sentence that ends *then edit the
annotation again.*), for a label that names no item (*Nothing on the bench is
called nope.*) and for a track or a distance item (*"distance #3 is a
distance, not an edge."*; a distance's label is set as an edge's is). A camera model proposal does not refuse a
step; it refuses the commit, which leaves the step on the bench. A
`camera_image` that names no image is refused as every tool that takes one
refuses it, and an argument that is missing or of the wrong type by the
argument parser, which also refuses a `vertex` that is negative or
fractional, a `vertex` of 0 for `add_bench_edge_vertex`, and one side flag
given without the other. Core's refusals come in core's sentence after what
the step was, such as *Cannot move vertex 1 of edge #0:*:

- a `vertex` past the vertices (*the edge has 3 vertices, 0 to 2, so there is
  no vertex 3*), and for `add_bench_edge_vertex` an index past the number of
  vertices;
- a pixel outside `[0, width) x [0, height)` of its image;
- a tangent that is zero (*vertex 1's tangent (0, 0) is not a direction: it
  must be finite and not zero*);
- both flags false (*vertex 1 has neither side flag set: a vertex states a
  surface to the left of the edge, to the right, or both*);
- a move to another image with no `tangent`, with *Pass tangent, as [dx, dy]
  in that image's pixel axes.* after core's sentence;
- removing the only vertex of an edge (*this is the edge's only vertex, and an
  edge on the bench keeps at least one*); `discard_bench_item` takes the item
  off the bench;
- a label that breaks the file's rule for one
  ([sfmr-file-format.md § Labels](../formats/sfmr-file-format.md#labels)): it is
  empty or only white space, has more than 512 characters, or holds a control
  character or a line break (*a label has at most 512 characters, and this one
  has 513*).

A refused call pushes no version.

### `get_distance_endpoint_views`

```jsonc
{ "reconstruction_label": "seoul_bull", "item": "distance #0", "endpoint": "a" }
```

The offers of Annotation View's *Switch image…* popup for one endpoint of a
distance item, the focused item where `item` names none
([annotation-view.md](annotation-view.md) § "Switching an endpoint's
image"): core's `endpoint_views` at the endpoint's image and pixel
([measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)
§ "The views of an endpoint"). The reply names the `item`, the `endpoint`, its
`camera_image`, `camera_image_name` and `pixel`, `localization_unit` (the
file's `world_space_unit`, null for scene units), and `views`, the chosen
candidate's point first:

```jsonc
{ "point": 812, "point_id": "pt3d_9f2c41d0_812", "observation": 3,
  "camera_image": 10, "camera_image_name": "IMG_0011.jpg",
  "pixel": [388.2, 241.7], "patch_coords": [0.31, -0.12],
  "localization": 0.0021, "viewing_angle_deg": 18.4, "resolves_to": 812,
  "resolves_to_point_id": "pt3d_9f2c41d0_812", "resolves_elsewhere": false }
```

`localization` is the observation's stored `ℓ` on the patch, in scene units
(degrees for a point at infinity), null where it has no reading;
`resolves_to` is the point the endpoint resolves to at that pixel, null where
it would be refused there, and `resolves_elsewhere` says it is not the view's
own point. Refused, in the popup button's words, where the endpoint is not
placed or the resolver refuses it. It changes nothing, so it is not refused on
a view-only bench or while a task holds the node. Passing a view's
`camera_image` and `pixel` to `set_bench_distance_endpoint` makes the
switch.

### `get_edge_vertex_views`

```jsonc
{ "reconstruction_label": "seoul_bull", "item": "edge #0", "vertex": 3 }
```

The offers of the same popup for one vertex of an edge item, the focused item where
`item` names none ([annotation-view.md](annotation-view.md) § "Switching a vertex's
image"): core's `edge_vertex_views`. The reply names the `item` and the `vertex`, its
`camera_image`, `camera_image_name` and `pixel`, the `localization_unit`, and
`views`. Each view has the fields an endpoint's has, with `resolves_to` the point the
vertex would read there under its side flags, and three more: `tangent`, the edge's
direction in that image, and `surface_left` and `surface_right`, the vertex's flags,
exchanged where that image shows the surface mirrored. The three are null where the
edge has no direction there, and the vertex cannot be moved to that view.

`set_bench_edge_vertex` with a view's `camera_image`, `pixel` and `tangent` makes the
switch. It keeps the vertex's flags, so after a view that exchanges them
`set_bench_edge_vertex_sides` sets them. Refused for a vertex past the edge's, for an
item that is not an edge, and, in the popup button's words, for a vertex with no
position. It is not refused on a view-only bench or while a task holds the node,
since it changes nothing.

### `get_point_reference_pixel`

```jsonc
{ "reconstruction_label": "seoul_bull", "point": 812 }  // or a pt3d_<hash>_<index> id
```

A 3D point's **reference pixel**: the image and keypoint of its reference
observation (`tracks/reference_observations`), which *Set Endpoint A Here* and
*Set Endpoint B Here* in the 3D view's point menu set an endpoint of the
focused distance item to where the right-click that opened the menu was
not on the point's drawn patch ([annotation-view.md](annotation-view.md) §
"The spot under the pointer"), so an agent can place an endpoint from a point
as the menu does there. The tool has no pointer, so it never gives the spot on
the patch a right-click on it takes; a right-click through `click` does. The
point is named in the reconstruction named, as `retriangulate_point` names one.
The reply:

```jsonc
{ "reconstruction_label": "seoul_bull", "point": 812,
  "point_id": "pt3d_9f2c41d0_812", "observation": 0, "camera_image": 3,
  "camera_image_name": "IMG_0004.jpg", "pixel": [412.3, 230.5] }
```

`observation` is the reference observation's index in the point's track.
Refused, in the menu entries' words, for a point with no patch frame, with no
reference observation, or at infinity. It changes nothing, so it is not refused
on a view-only bench or while a task holds the node. Passing `camera_image`
and `pixel` to `set_bench_distance_endpoint` places the endpoint there, as
the menu entry does, and passing them to `create_bench_distance` starts a
measurement there, as *New Measurement from Here* in the same menu does.

### `set_reconstruction_display`

```jsonc
{ "reconstruction_label": "global", "visible": false }
{ "reconstruction_label": "global", "tint": "Sky Blue" }  // TINT_PALETTE name, or null
{ "reconstruction_label": "global", "show_points": true, "show_camera_images": false }
{ "reconstruction_label": "global", "point_style": "patches" }  // or "squares", "dots"
```

Every field is one of `SceneNode`'s own, and every omitted one is left alone.
The reply is the reconstruction's scene entry, so the agent reads back the whole
display state rather than the fields it happened to set.

`tint` takes a palette name from `scene::TINT_PALETTE`, or `null` for the
reconstruction's own colours; an unknown name is an error listing the seven,
rather than a free colour, for the reason the palette is fixed in the first
place. The tint is resolved **before** any field is written, so a refused call
has not applied the rest of itself on the way out.

`point_style` is the Scene panel's Dots/Squares/Patches selector
([scene-graph.md](scene-graph.md#point-style)): `"dots"` draws every point as a
dot; `"squares"` each point that has a patch as its flat, textured square and
the rest as dots; `"patches"` the same, except that a finite point whose patch
surface is measured is drawn as that surface
([patch-rendering.md](patch-rendering.md#measured-patch-surfaces)). On a
reconstruction with no measured patch surface `"squares"` and `"patches"` draw
the same, which is why `"patches"` is the name a file with patch data opens
in. Any other string is refused at the parse. It is settable on a
reconstruction with no patch data, where `"squares"` and `"patches"` draw every
point as a dot, for the reason a layer's eye is settable with nothing to draw:
refusing it would make an agent check for patch data before choosing how a
reconstruction is drawn. A change is logged under `Scene` as the selector logs
it, `Point style of <label>: Squares`.

### `set_reconstruction_transform` / `set_reconstruction_transform_from_patch` / `bake_reconstruction_transform`

```jsonc
set_reconstruction_transform {
  "reconstruction_label": "run_b",
  "transform": { "rotation_wxyz": [1, 0, 0, 0], "translation": [0, 0, 0], "scale": 1.0 }
}

set_reconstruction_transform_from_patch {
  "reconstruction_label": "run_b",
  "mode": "align_normal_to_z"        // set_to_origin | align_normal_to_z |
                                     // translate_to_origin | translate_to_xy_plane
}

bake_reconstruction_transform { "reconstruction_label": "run_b" }
```

The three set, frame from a patch, and bake a node's **display transform**
([scene-graph.md](scene-graph.md) § "The transform"). Each is named for the part
it acts on, the transform, addressed through the reconstruction that carries it.
None of them is a bench tool: the second reads the focused item's patch and
changes nothing on the bench, so none takes the `bench` infix.

The first two push a **reframe**, a version whose value half is untouched, so
the node does not go dirty, and record `Kind::Scene`. The third pushes an edit
and records `Kind::Edit`. All three are refused while a background task holds
the node, like every tool that pushes a version, and all three carry
`destructiveHint: false`: a bake is undoable, and none of them touches a file.
Each replies in the shape of an edit (§ "Editing reconstruction data"): the
version at the cursor, `changed`, `dirty`, and the sentence the step recorded as
`report`. `reconstruction_label` is required on all three, because each pushes a
version and changes what a screenshot shows, and an agent that aimed one at
whatever happened to be selected could not check that it landed where it meant.

**The reset is `set_reconstruction_transform` with the identity**, not a tool of
its own, in the way `solo_reconstruction` with `null` ends a solo. Given the
identity it records the sentence the Scene panel's `Reset Transform` writes, so
the log reads the same whoever asked, and on a node already at the identity it
is refused as that entry is greyed. The rotation is normalised on arrival; a zero quaternion
and a scale that is not positive and finite are refused at the parse. A
transform that carries the node out to where its distances cannot be measured
is refused too: when any corner of the box around the node's finite points,
camera centres and own origin lands at a squared distance from the world's
origin that is not a finite number, the call is refused with *"Cannot set the
transform of run_b: it moves the reconstruction out to 1e308 scene units, too
far for its distances to be measured."* Framing squares those distances, so
such a node would otherwise drop out of a fit without a word. The refusal and
the version label print an extreme number in exponent notation (`1.000e20
scene units, x1.000e20`), through core's `sfmtool_core::readable::Readable`,
which the bench's refusals that echo a caller's numbers use as well (*"(1e-300,
0, 0) is not a direction"*).

**The four patch actions are one tool with a `mode`.** They take the same
arguments, return the same reply and refuse for the same reasons, and differ
only in how much of the patch's frame the world adopts: all of it, its normal,
its centre, or its height. `mode` takes the menu labels snake-cased, which keeps
a label read off the screen directly usable in a call. The long name keeps clear
of `frame_`, which on this surface is `set_view`'s verb for moving the viewport
camera and so names the opposite half of the comparison. What each mode computes,
and why Set to Origin is `Mᵀ` and Align Normal to Z turns about the patch, is in
[viewer-3d-bench-layer.md](viewer-3d-bench-layer.md) § "The patch menu".

Refusals name what is missing rather than answering with a no-op: no
reconstruction of that label, no item on its bench focused, the focused item a
cluster, the focused track without a patch frame, the track at infinity, a
background task holding the node. `bake_reconstruction_transform` also refuses a
node whose transform is the identity, which is the tool half of the greyed menu
entry.

Together they close the loop an agent needs: `get_bench_track` says where the
patch is, `set_reconstruction_transform_from_patch` moves the world onto it,
`get_scene` reports the transform that resulted, `screenshot` shows it, and
`bake_reconstruction_transform` followed by `save_reconstruction` keeps it.
`undo` steps back out of any of them, the transform included.

### `get_measurement_scale` / `scale_reconstruction_to_median_measurement`

```jsonc
get_measurement_scale { "reconstruction_label": "dino", "unit": "mm" }
scale_reconstruction_to_median_measurement { "reconstruction_label": "dino", "unit": "mm" }
```

The Scene panel's `Scale to Median Measurement...` and the dialog it opens
([edits/scale-to-median-measurement.md](edits/scale-to-median-measurement.md)).
`unit` is one of `mm`, `cm`, `m`, `in` and `ft`; omitted, it is the unit the
dialog opens on: the file's `world_space_unit`, or where it declares none the
unit most of the usable measurements are stated in, a tie going to the first
of that list. The read's `reconstruction_label` defaults to the selected
reconstruction; the write's is required, as on every tool that pushes a
version.

`get_measurement_scale` is what the dialog shows, read from the node's cached
readings as the dialog reads them: the reconstruction's `world_space_unit`, the
`unit`, `factor` (the median per-measurement factor, what the write multiplies
every coordinate by) and `scale_text` (`1 scene unit = 1020 mm`), and where the
file declares a unit `correction`, the measurements' scale relative to that
unit, which is not the multiplier, and `correction_text` (`The file declares m.
By these measurements its scale is off by +2.00% (×1.020).`); `statistics` (`count`
and `total`, `median`, `mean`, `sample_std` and `sample_std_percent`,
`median_absolute_deviation`, `min`, `max`, `max_abs_deviation_percent` and
`disagrees`), with `disagreement_percent`, the bar `disagrees` is measured
against; `factors`, one per usable measurement with its `annotation_kind`,
`annotation_index`, `label`, `stated_distance` and `stated_unit`, the stated
distance in the unit (`stated_in_unit`), `scene_distance`, `factor`, the
signed `deviation_percent`, and `past_border_patch_widths` and
`extrapolated_from`, endpoint A's and B's; and `excluded`, each measurement that gives no
factor with its `reason` sentence. Where the measurements give no scale in the
unit, `refusal` is the sentence the dialog shows, `factor`, `statistics` and
the texts are null, and `excluded` lists every measurement when none was
usable. `apply_refusal` is why the write would be refused right now, in the
words of the greyed `Apply` button, and null when it would run.

`scale_reconstruction_to_median_measurement` is the dialog's `Apply`, through
the same `AppState` call. It leaves the 3D view's camera, the scene scale and
the node's display transform as they are, so the reconstruction is drawn the
factor times larger from the same camera, and a `set_view` with `fit` frames it
again. It replies in the shape
of an edit (§ "Editing reconstruction data"), records `Kind::Edit`, and is
refused while a background task holds the node, on a node that stores no
distance measurement, and on one none of whose measurements gives a factor,
in the words the greyed menu entry carries. A camera held in hand on the node
is ended first and an open camera model proposal applied, as for every edit.
No tool opens the dialog itself, as none opens the Bundle Adjust dialog: a
`click` with `mouse_button: "right"` on the reconstruction's row and a `click`
on the entry put it up for a screenshot.

### `solo_reconstruction`

```jsonc
{ "reconstruction_label": "global" }   // draw only this one
{ "reconstruction_label": null }       // end the solo, as does omitting it
```

Solo is one scene-level value — `AppState::solo`, an `Option<ReconId>` — so the
tool sets one scene-level value. At most one reconstruction is soloed at a time,
and soloing a second **moves** the solo: "show only this one" has one answer.
Naming the reconstruction to solo, or `null` to end it, says that directly, and
keeps a scene-wide effect out of a call that names a single reconstruction. The
reply carries the new `solo` and the whole `scene`, because a solo changes
`display.drawn` on every entry at once.

Two properties an agent has to know, both of them deliberate in the viewer:

- **Solo is independent of selection.** It changes what is *drawn* and nothing
  else, so it leaves `selected_reconstruction` and every finer selection exactly
  as they were. Soloing `global` while a camera image of `seoul_bull` is
  selected is a normal state, and the Image Detail panel goes on showing that
  image while the 3D viewport shows only `global`.
- **Solo does not touch the eyes.** `SceneNode::visible` is never written by
  soloing, so ending a solo restores precisely the visibility the user had —
  including reconstructions they had already hidden by hand.

`solo_reconstruction` sets rather than toggles, unlike the GUI's
`AppState::toggle_solo`. A toggle is fine for a click, where the user can see
the current state; an agent issuing one cannot know the outcome without reading
the scene first, and a retried call would undo itself.

### `get_image_detail_display` / `set_image_detail_display`

The Image Detail panel is the picture that says *where* a solve is wrong: a
reprojection-error heatmap over the photograph, the distortion field under it,
the principal point marked. What it draws is decided by the panel's toolbar —
seven feature overlay modes, three filters on the features, and the intrinsics
layer with its own sub-toggles — and every one of those is scene-level state on
`AppState` (`feature_display`, `intrinsics_display`), not a property of any
image or reconstruction. Which is why they are one document and one pair of
tools rather than a field on `set_reconstruction_display`: they describe how the
panel looks at *whatever* is selected. A `screenshot` of `image_detail` shows
whichever mode the human last picked; these two tools let the agent pick.

`get_image_detail_display` takes no arguments and returns the document:

```jsonc
{
  "image_detail_display": {
    "overlay_mode": "features",       // none | features | reproj_error | track_length
                                      // | max_track_angle | depth_reliability | condition_number
    "max_features": null,             // an integer ≥ 1, or null for all of them
    "feature_size_px": null,          // { "min": 0.0, "max": 50.0 }, or null for no size filter
    "tracked_only": true,             // only features with a 3D point behind them
    "show_all_measurements": false,   // every measurement with an endpoint in the image
    "show_all_edges": false,          // every stored edge with a vertex in the image
    "show_edge_vertex_annotations": true, // the arrows and ticks at a drawn stored edge's vertices
    "intrinsics": {
      "enabled": true,                // the layer at all; on by default
      "axes": true,                   // angular axes through the principal point
      "rings": false,                 // iso-angle rings
      "distortion": true,             // the displacement field, where the model has any
      "distortion_scale": null,       // 1 | 2 | 3 | 5 | 10 | 20 | 50, or null for auto
      "grid_cols": 16,                // 8 | 12 | 16 | 24 | 32
      "field": "distortion",          // distortion | change_to_proposed
      "axes_on_current_model": false  // while a proposal is open, axes through the current camera
    }
  }
}
```

`set_image_detail_display` takes any subset of the same fields, at either
level, and leaves every omitted one alone:

```jsonc
{ "overlay_mode": "reproj_error" }
{ "overlay_mode": "features", "tracked_only": false, "max_features": 500 }
{ "feature_size_px": { "min": 2.0, "max": 40.0 } }
{ "feature_size_px": null }                                  // the filter off; the values it held persist
{ "intrinsics": { "enabled": true, "rings": true, "distortion_scale": 10 } }
{ "intrinsics": { "distortion_scale": null } }               // back to auto
```

The reply is the whole document, exactly as `get_image_detail_display` would
return it, so the agent reads back the state rather than the fields it happened
to set — the same rule as `set_reconstruction_display`.

**The wire spellings are the code's.** `overlay_mode` takes the snake-cased
`OverlayMode` variant (`OverlayMode::wire_name`, `from_wire_name`,
`all_wire_names`, exactly as `Tab` spells the twelve panels), because the GUI's
labels — `Reproj Error`, `Max Track Angle` — are display text with spaces in
it, and § "Where the GUI has no word, the code's word wins" applies to a word
the GUI has only as a label. An unknown mode is refused with a message listing
all seven. `distortion_scale` and `grid_cols` are refused off their ladders
(`IntrinsicsDisplaySettings::SCALE_LADDER`, `GRID_LADDER`) with a message
listing the ladder, for the reason `tint` refuses a free colour: those are the
values the gear popup offers, and a value the popup cannot show is a value the
human cannot see they are looking at. `max_features` is refused below `1` —
"show no features" is `overlay_mode: "none"`'s job, and `0` would be a second
spelling of it that the `Max:` dropdown cannot display. A `feature_size_px` is
refused when either bound is negative or not finite, or when `min` exceeds
`max`.

**`field` is the intrinsics layer's field mode** (`FieldMode::wire_name`),
`distortion` or `change_to_proposed`; any other name is refused listing the
two. Opening a camera model proposal (`propose_camera_model`, or the panel's
`Switch Model…`) sets it to `change_to_proposed` and the proposal's ending puts
back the mode it replaced, so a `get_image_detail_display` while a proposal is
open reads `change_to_proposed` and one after it ends reads what the agent or
the human had before. Those two changes write no `Display` entry; the
proposal's own entries say it opened and ended. The change field is drawn only
while a proposal with a fitted camera is open on the shown image's camera;
elsewhere the distortion field is drawn whatever `field` says.
`axes_on_current_model` puts the axes and rings back on the current camera
while such a proposal is open
([camera-intrinsics.md](camera-intrinsics.md) § "The Change to proposed
field").

**`feature_size_px` is one thing on the wire because it is one checkbox in the
toolbar.** `FeatureDisplaySettings` keeps two `Option<f32>` — `min_feature_size`
and `max_feature_size` — beside two persisted drag values, and the toolbar
re-derives the pair from its single `Min/max size:` checkbox **every frame**:
ticked, both options are written from the drag values; unticked, both are
cleared. So the two are never independently `Some` while the panel is open, and
a tool that let an agent set one without the other would have its half undone
by the next frame. The document therefore reports the pair as one object or
`null`, and setting it writes **all four fields** — both options *and* both
drag values — so that the toolbar's next frame re-derives exactly what the
agent asked for. Setting it to `null` clears the two options and leaves the drag
values where they were, which is what unticking the checkbox does.

**Refusals are atomic, and they happen at the parse.** Every vocabulary here
is static — the seven modes, the two ladders, the bounds on a size filter — so
the whole call is validated in `tools` before a `Command` exists, and `apply`
cannot fail. A call naming a good field and a bad one changes nothing. Being
turned away at the parse also makes it a *protocol* error rather than a domain
one (§ "Errors"), so it never reaches the viewer and leaves no Action Log row;
`Kind::Display`, which `Command::kind` gives the command, is where the entries
a **successful** call writes go.

**Every field the call changed is one Action Log entry**, under `Display` and
in the words the HUD's own controls use — `{Control} {on|off}`, `{Control}
{value}` — because each is its own control to the person watching the window
(the same reasoning as `set_reconstruction_display`, [action-log.md](action-log.md)
§ "Catalogue"). An unchanged field records nothing. Each field is its own
run ([action-log.md](action-log.md) § "Coalescing"), so a call that changes
three fields leaves three rows, and only a repeat of the *same* field inside
the window — an agent stepping `distortion_scale` up the ladder, a human
dragging the size filter — folds into one line. The texts:

| Field | Text |
|-------|------|
| `overlay_mode` | `Overlay {label}` — the GUI label, e.g. `Overlay Reproj Error` |
| `max_features` | `Max features {n}` / `Max features all` |
| `feature_size_px` | `Feature size {min:.1}–{max:.1} px` / `Feature size filter off` |
| `tracked_only` | `Tracked only {on|off}` |
| `show_all_measurements` | `Show all measurements in Image Detail {on|off}`, a run of its own, apart from the 3D view's checkbox of the same name |
| `show_all_edges` | `Show all edges in Image Detail {on|off}` |
| `show_edge_vertex_annotations` | `Edge vertex annotations in Image Detail {on|off}` |
| `intrinsics.enabled` | `Intrinsics {on|off}` |
| `intrinsics.axes` / `rings` / `distortion` | `Intrinsics axes {on|off}` / `Intrinsics rings {on|off}` / `Intrinsics distortion {on|off}` |
| `intrinsics.distortion_scale` | `Distortion scale ×{n}` / `Distortion scale auto` |
| `intrinsics.grid_cols` | `Grid density {n}` |
| `intrinsics.field` | `Intrinsics field {label}` — `Distortion` or `Change to proposed` |
| `intrinsics.axes_on_current_model` | `Axes on current model {on|off}` |

**The human's changes to the same controls record the same texts**, as `User`:
the Image Detail toolbar, its gear popup and the `I` key all record what they
change. The Action Log's premise is that both actors see what the other did in
one place, and a heatmap mode the agent switched on has to be as visible in the
log as the grid the human switched off. The record is one function — the diff of
the two settings structs before and after a change, one `Kind::Display` entry
per field that differs, in the table's words — and **both actors call it**: the tool
around its write, the dock around the panel's frame. One function is what
guarantees the texts are identical; a second catalogue in the toolbar would
drift.

The settings hold whether or not the Image Detail panel is open, so a
`set_image_detail_display` against a closed panel is not refused: it is what
the panel will show when `show_panel` opens it. Nothing here selects an image —
the panel shows the selected camera image of the selected reconstruction, as it
always has, and `select_camera_image` is how the agent chooses which
photograph the overlay is drawn on.

### The Image Detail view

`set_image_detail_display` decides what is drawn on the photograph;
`get_image_detail_view` and `set_image_detail_view` decide **where the panel is
looking at it**. They are to the Image Detail panel what the view block and
`set_view` are to the 3D viewport, and they exist for the same reason: an agent
that can only fit the whole photograph cannot look at a feature, and a
`screenshot` of a 4000-pixel frame scaled into a panel shows nothing a
reprojection error is visible in.

`get_image_detail_view` takes no arguments and returns the document both tools
answer with:

```jsonc
{
  "image_detail_view": {
    "reconstruction_label": "bull",
    "camera_image": 4,
    "camera_image_name": "images/IMG_0042.jpg",
    "zoom": 6.0,                              // 1.0 fits the photograph to the panel
    "visible_rect_px": [128.0, 96.0, 448.0, 336.0],   // of the photograph, in its own pixels
    "panel_size_points": [800.0, 600.0],
    "image_size_px": [1920.0, 1080.0],
    "level": 0,                               // the pyramid level drawn, 0 = full resolution
    "tiles_pending": 0                        // visible tiles of that level not drawn yet
  }
}
```

**`level` and `tiles_pending` say how far the frame got with the pixels.** The
panel draws photograph tiles of the pyramid level that matches the zoom, and a
tile the photograph cache has not handed over yet is drawn from a coarser level
or not at all ([multi-panel-image-browser.md](multi-panel-image-browser.md)
§ "Image Detail"). `tiles_pending` counts that level's visible tiles the frame
did not draw from their own texture, so an agent that means to judge pixels in a
`screenshot` waits for `0` first. Both are `null` in the reply
`set_image_detail_view` works out from a standing reading, since no frame has
drawn the view it reports yet, and in the reply of a frame whose panel showed no
part of the photograph.

**It reports the panel's own last frame**, not the selection: a
`select_camera_image` sent a moment ago is not in it until the panel has drawn
again, which is the honest answer to "what is on screen" and the reading a
`screenshot` of the panel would show. Every field is `null` before the panel has
drawn a photograph at all -- a fresh session, a panel never opened, no camera
image selected -- because what "fitted" means is settled by a panel size that
does not exist yet.

**`visible_rect_px` is not clipped to the photograph.** At fit zoom the
letterboxed axis runs past both edges and a pan that pushed the image partly off
the panel runs past one. What is always true is that the rectangle's **centre**
is the image pixel at the centre of the panel, which is what every target below
aims -- so a caller checking where it landed compares that centre with what it
asked for.

`set_image_detail_view` takes **exactly one** target, and refuses none and more
than one. `reconstruction_label` and `camera_image` are optional either side of
it: a call that names a camera image selects it first, a call that names none
uses the one the target names where the target names one, and the selected one
otherwise.

```jsonc
// A place in the photograph, at the magnification to look at it with.
// set_image_detail_view { "pixel": [142.0, 197.5], "zoom": 8.0 }
//
// A region of it, fitted to the panel. It settles its own zoom.
// set_image_detail_view { "rect": [100.0, 100.0, 500.0, 250.0] }
//
// A 3D point's observation in the photograph being looked at.
// set_image_detail_view { "point": "pt3d_a1b2c3d4_1207", "zoom": 12.0 }
//
// A .sift feature of it, by its index in that file.
// set_image_detail_view { "camera_image": 4, "feature": 847, "zoom": 12.0 }
//
// One sighting of a bench track, which names its own photograph.
// set_image_detail_view { "reconstruction_label": "bull", "track": "bull-nose",
//                         "bench_observation": 3, "zoom": 8.0 }
//
// The whole photograph, which is what Z does in the panel.
// set_image_detail_view { "fit": true }
```

- **`pixel`**, **`point`**, **`feature`** and **`bench_observation`** all mean
  "put this place at the centre of the panel", and all take the optional
  `zoom`. **`rect`** and **`fit`** settle their own, so a `zoom` beside either
  is refused rather than silently dropped.
- **`zoom` is absolute**, 1.0 being the fit. The closest the panel goes is
  `max(32, 8 / fit_scale)`, where `fit_scale` is the panel points one
  photograph pixel spans at the fit: 32.0 for a photograph that fits at a
  quarter of its size or larger, and for a larger one as far as one photograph
  pixel spanning 8 points ([multi-panel-image-browser.md](multi-panel-image-browser.md)
  § "Image Detail: 2D pan and zoom navigation"). It is clamped to that range
  and **the reply reports the zoom that was applied**, so a caller that asked
  for 500 of a photograph that fits at half size reads back 32 rather than
  assuming it got what it sent.
- **`point` never chooses the photograph for you.** It is looked for in the one
  being looked at, and a track that holds no sighting there is a refusal naming
  `get_point`, which lists the camera images the track does hold. A point
  target that moved the selection would answer a question the caller did not
  ask. A sighting whose pixel cannot be read, a row `get_point` gives a null
  `xy`, is refused with that row's `xy_unavailable_reason`.
- **`bench_observation` does**, because a sighting *is* a place in a particular
  photograph; so walking a track's observations takes one argument per step.
  A `camera_image` given beside it still wins, as the paragraph above says: the
  view centres the sighting's pixel in the photograph `camera_image` names,
  which is how an agent asks where that pixel lies in another image.
  Where it sits is `bench::observation_site`'s, the same rule the panel's own
  bench mark, the Track View row click and `get_bench_track`'s `pixel` share
  ([bench.md](bench.md)).

**The call brings the panel to where its answer can be seen.** The photograph
is selected -- through `AppState::look_at_in_image`, which is the row click's
own path, so the Action Log row and the selection couplings are the ones every
other selection gets -- and the Image Detail panel is surfaced with
`show_panel`: opened where it was closed, raised where it was docked behind
another tab, since a panel that is not the front tab of its group draws nothing
and there would be no frame to answer from either. Surfaced only where it is not
already in front, because `show_panel` records a row of its own and an agent
walking a track's observations should leave one `Raised` line rather than one
per step. So a target that names a photograph needs neither a
`select_camera_image` nor a `show_panel` before it, and the only thing left to
refuse is a target that names none with none selected.

The reply is the same document `get_image_detail_view` returns, for the view
the panel applies: the arithmetic is the panel's own `look_at`
([multi-panel-image-browser.md](multi-panel-image-browser.md) § "Looking at a
place"), run here against the geometry the panel published, so what the reply
says and what the panel does are one computation rather than two that could
disagree.

**A call that arrives before the panel has published a geometry waits for the
frame that does.** The panel is the only thing that knows how big its body is,
so there is nothing to do the arithmetic in yet -- but the request itself
travels beside the selection and the panel applies it on the frame it draws that
photograph, so what is missing is the *reading* and not the view. The call
therefore defers (`Deferred::ImageDetailView`), exactly as a screenshot defers
for a frame that has not been rendered, and the frame that draws the photograph
answers it with what it published. Waiting is bounded: a photograph the
workspace no longer holds draws nothing however long it is given, so past half a
second the answer is a refusal saying the panel has not drawn it and that the
look is still standing.

Everything else a call can be refused for is refused before anything moves: no
target or two, a `zoom` with a target that settles its own, a rectangle of no
area, a point with no sighting in this photograph, a feature index the file does
not have, and no camera image selected and none named -- which names both
`camera_image` and `select_camera_image`.

### `get_viewer_3d_display` / `set_viewer_3d_display`

The 3D viewport's HUD ([viewport-hud.md](viewport-hud.md)) decides what a
`screenshot` of `viewer_3d` shows: which layers are drawn, how large the points
are, whether the orbit target's indicator is up. These two tools read and write
those controls as one document, the 3D counterpart of
`get_image_detail_display` / `set_image_detail_display`. Like those, they are
scene-level settings rather than properties of a reconstruction: the layer
toggles are master switches over every node, and the per-node eyes and point
style stay with `set_reconstruction_display`. There is no patches toggle:
patches are a way of drawing points, so `show_points` governs them, and
`patch_opacity` 0 draws the points that have a patch as dots.

`get_viewer_3d_display` takes no arguments and returns the document:

```jsonc
{
  "viewer_3d_display": {
    "show_points": true,              // Layers
    "show_camera_images": true,
    "show_grid": true,
    "show_points_at_infinity": true,
    "show_target_indicator": false,
    "show_all_measurements": false,   // every stored measurement, not only the selected one
    "show_all_edges": false,          // every stored edge, not only the selected one
    "show_edge_vertex_annotations": true,  // each vertex's tangent and flagged sides
    "point_size_log2": 0.0,           // Size: -3 to 3, 1 decimal
    "infinity_point_px": 3.0,         //       1 to 16 px, 1 decimal
    "length_scale": 0.655,            //       0.001 to 100, 3 decimals; set from the points at load
    "patch_opacity": 1.0,             // Patches: 0 to 1, 2 decimals
    "patch_size_log2": 0.0,           //          -3 to 3, 1 decimal
    "patch_alpha_cutoff": 0.0,        //          0 to 1, 2 decimals
    "patch_colour_correction": false, //          patches in the common colour space
    "patch_view_direction": false,    //          patches as bright as their terms say from here
    "maintain_z_up": true,            // Camera
    "edl_line_thickness": 2.4,        // Advanced: 0.5 to 8, 1 decimal
    "frustum_size_multiplier": 0.5,   //           0.05 to 5, 2 decimals
    "target_size_multiplier": 0.3,    //           0.05 to 5, 2 decimals
    "target_fog_multiplier": 10.0,    //           0.5 to 100, 1 decimal
    "show_controls_help": true,       // Debug
    "show_fps": true,
    "show_mcp_status_line": true,     //        the status line shows the agent's actions
    "tool": "navigate"                // the tool strip: "navigate" or "eraser_brush"
  }
}
```

`set_viewer_3d_display` takes any subset of the same fields and leaves every
omitted one alone:

```jsonc
{ "point_size_log2": 1.5, "show_target_indicator": true }
{ "show_grid": false, "show_camera_images": false }
{ "maintain_z_up": true }
{ "show_mcp_status_line": false }    // keep the agent's own calls off the status line
{ "tool": "eraser_brush" }
```

The reply is the whole document, exactly as `get_viewer_3d_display` would return
it, so the agent reads back the state rather than the fields it happened to set.
It works whether or not the HUD is open, as `set_image_detail_display` works on a
closed panel: the values are `AppState`'s and `Viewer3D`'s, and the HUD only
draws them.

**The document is flat, and its field names are the field names in the code.**
The HUD groups its controls into six sections, but a section is a layout
decision and not a name: the field names are already unique, so a nested
`{ "size": { "point_size_log2": … } }` would add a level without making any
field name clearer. Every field is named for the field it is stored in (`AppState`'s, and
`Viewer3D::maintain_z_up`), which is § "Where the GUI has no word, the code's
word wins" applied to labels like `Points` and `Scene` that would be ambiguous
on their own. The numbers are carried as the shortest decimal that reads back
as the stored `f32`, so an EDL width of 2.4 reads `2.4`.

**What is in it and what is not.** Every checkbox and slider of the HUD is a
field except the field of view. The field of view is part of the view: the view
block reports it as `fov_short_axis_deg`, `set_view` sets it, and its range
(`view::MIN_FOV_DEG` to `view::MAX_FOV_DEG`) is wider than the HUD slider's, so
a second way to set it here would accept less than the first. `maintain_z_up` is
navigation state too, but it is here because nothing else could turn it back
on: `set_view` turns it off when it is given a rolled `up` (§ "The view
block"), and Q and E turn it off, but only the HUD checkbox turns it on.
Turning it on does not move the view in the call. On the frames that follow, a
view whose `world_up` is not +Z eases back to level over about a second, as it
does when the checkbox is ticked
([viewport-navigation.md](viewport-navigation.md#maintain-z-up)), unless the
view is looking through a camera, whose own up is kept. A screenshot taken
straight after the call can therefore show the view part way through the turn.

**`tool` is the tool strip's choice**, what an unmodified left drag in the
viewport does: `"navigate"` or `"eraser_brush"`
([edits/eraser-brush.md](edits/eraser-brush.md)). It is here rather than in a
tool of its own because it is viewport state an agent sets before a `drag` and
reads back beside the rest, as `maintain_z_up` is. A change is recorded as the
strip's click records it, `Eraser brush tool` or `Navigate tool`. With the
brush on, a `drag` across the viewport paints and deletes; the version lands a
frame or two after the `drag` replies.

**`show_mcp_status_line` keeps an agent's calls off the status line.** It is
the HUD's Debug > **MCP status line** checkbox, on by default. Set false, the
viewport status line is empty while the newest entry it would show is the
agent's, refusals included, and a person's next action shows as before
([action-log.md](action-log.md#the-viewport-status-line)). The call that turns
it off is itself the agent's, so the line is empty from that call on. It is the
setting a screenshot of the window as a person would see it needs, with
`hover` `leave: true` (§ "`click` / `hover`") to take the pointer and its
hover label away. `get_scene`'s `status_message` reports the line as drawn, so
it reads `null` too while the line is empty.

**`patch_colour_correction` is the Patches section's Colour Correction box**,
off by default. Set true, each patch whose bitmap is the render of one
calibrated photograph is drawn in the reconstruction's common colour space, as
its own camera would have stored it, and every other patch as stored
([patch-rendering.md](patch-rendering.md#colour-correction)). The atlases are
written again on the next frame, before it is drawn, so a `screenshot` of
`viewer_3d` taken after the call shows the patches in the colours the field
says. It is accepted whether or not any image is calibrated: with none, it
draws every patch as stored.

**`patch_view_direction` is the box after it, View Direction**, off by default.
Set true, each patch whose point has a view-direction term is drawn at the
brightness the term gives for the direction the 3D camera sees it from
([patch-rendering.md](patch-rendering.md#view-direction)), so two screenshots
from different positions differ in brightness as well as in viewpoint. It is
accepted whether or not any point has a term: with none, it changes nothing.
`get_point`'s `view_direction_term` says whether a point has one, and how large
it is.

**Refusals are atomic, and all but one happen at the parse.** Every field's range is
the range of the HUD's slider for it, read from one list
(`viewer_3d::display::Field`), which the HUD builds its sliders from as well, so
the two cannot drift. A number outside its range or not finite, a value of the
wrong type, and a call naming nothing are refused before a `Command` exists,
with a message naming the field and its range (`set_viewer_3d_display wants
point_size_log2 to be a number from -3 to 3 — got 4.`). The ends are included,
and are compared as the decimals the message and the schema write them as, so
`0.001` is accepted for `length_scale` although `0.001` as an `f32` is a little
above it. A call naming a good
field and a bad one changes nothing, and the refusal is a protocol error
(§ "Errors"), so it leaves no Action Log row. An unknown `tool` is refused the
same way, with the list of tools. **The one refusal made after the parse** is
of the state: `tool: "eraser_brush"` while a camera is being moved (the Move
Camera lock, [edits/move-camera.md](edits/move-camera.md)), which the strip
greys its button for. It is a domain error, and the call's other fields are not
applied either. **A number inside its range is
rounded to the decimals its slider shows**, because the slider rounds the value
it holds to those decimals on every frame it is drawn: a `point_size_log2` of
`1.53` would become `1.5` the next time the HUD was open, and rounding on the
way in keeps the value the reply reports equal to the one the HUD shows.

**The value the viewer writes itself is held to the same range.** The viewer
sets `length_scale` from the points when a node arrives or a transform changes
(`viewer_3d::display::seed_length_scale`), and what it measures can be outside
the slider: a scene in millimetres measures in the hundreds. The measured value
is moved to the nearer end of the range and rounded to the slider's decimals
before it is stored, so the read never reports a value the set would refuse,
and what it reports is what the HUD shows. Every default is already a value its
slider holds.

**Every field the call changed is one Action Log entry**, under `Display`, as
the agent, in the words the HUD's own control records; a field that did not
change records nothing, and each field is its own run, so a call changing three
fields leaves three rows. The tool records the diff of the document before and
after its write; each changed field is written by `Field::record`, the function
the HUD's widgets record through too, so the texts are one definition:

| Field | Text |
|-------|------|
| `show_points` / `show_camera_images` / `show_grid` | `Points {on|off}` / `Camera Images {on|off}` / `Grid {on|off}` |
| `show_points_at_infinity` / `show_target_indicator` | `Points at ∞ {on|off}` / `Target indicator {on|off}` |
| `show_all_measurements` | `Show all measurements {on|off}` |
| `show_all_edges` / `show_edge_vertex_annotations` | `Show all edges {on|off}` / `Edge vertex annotations {on|off}` |
| `point_size_log2` / `infinity_point_px` / `length_scale` | `Point size {v:.1}` / `∞ point size {v:.1} px` / `Scene scale {v:.3}` |
| `patch_opacity` / `patch_size_log2` / `patch_alpha_cutoff` | `Patch opacity {v:.2}` / `Patch size {v:.1}` / `Patch edge cutoff {v:.2}` |
| `patch_colour_correction` / `patch_view_direction` | `Colour Correction {on|off}` / `View Direction {on|off}` |
| `maintain_z_up` | `Maintain Z-up {on|off}` |
| `edl_line_thickness` / `frustum_size_multiplier` / `target_size_multiplier` / `target_fog_multiplier` | `EDL width {v:.1}` / `Frustum size {v:.2}` / `Target size {v:.2}` / `Target fog {v:.1}` |
| `show_controls_help` / `show_fps` | `Controls help {on|off}` / `Frame rate {on|off}` |

The HUD does not diff a snapshot of its own frame the way the Image Detail
toolbar does. An `egui::Slider` rounds and clamps the value it is handed on
every frame it is drawn and reports that as a change, so a diff around the HUD
would record a row whenever it was handed a value the slider does not hold,
with nobody touching anything. The HUD therefore records a widget's change only
when a person was on the widget (`Field::record_widget`, which asks
`ActionLog::is_action`), and writes the entry through the same `Field::record`
path the tool does.

### The view block

The block reports the viewport camera's stored state, field for field, and puts
everything computable from it under `derived`.

`ViewportCamera` holds a `sfmtool_core::Camera` — a `position`, an `orientation`
quaternion (world→camera, on the wire as `quaternion_wxyz`; § "`quaternion_wxyz` for a
pose, `rotation_wxyz` for a transform"), and a `target_distance` along the
camera's forward (−Z) axis — plus `world_up`, `fov` and `near`. Those six are the state; `target`,
`forward` and `up` all fall out of them, as `position + forward · target_distance`
and two rotations of the quaternion's axes. Keeping the two groups apart tells a
reader which fields to write back and which are there to save them the
arithmetic.

**`world_up` carries the roll.** The navigation code maintains `orientation` as a
function of the forward direction and `world_up`
(`set_orientation_from_forward`), and `ViewportCamera::tilt` rolls the view by
rotating `world_up`. So `world_up` is live view state that changes as the user
tilts, and it is what makes `position` + `target` + `up` a complete description
of the camera.

While the HUD's **Maintain Z-up** is on, which it is at launch, the viewer turns
`world_up` back to +Z over the second after the view leaves camera view
([viewport-navigation.md](viewport-navigation.md#maintain-z-up)). So a
`set_view` that exits camera view, or places a free view while `world_up` is
still a camera's up, lands immediately, and the roll then eases back to level
over the following frames. A `set_view` whose `up` or `world_up` is not +Z asks
for a rolled view and turns Maintain Z-up off, as Q and E do, so the roll it
set is kept. `set_viewer_3d_display { "maintain_z_up": true }` turns it back on
(§ "`get_viewer_3d_display` / `set_viewer_3d_display`").

**`fov_short_axis_deg` is the field of view of the shorter viewport dimension** —
vertical in a landscape window, horizontal in a portrait one — which is how
`ViewportCamera::fov` keeps the amount of scene on screen steady as the window is
reshaped. The name states the axis because the value moves between axes; the two
fixed ones a person thinks in are under `derived`, next to the `viewport_px` they
are computed against. Both are `null` before the 3D panel has been laid out
once, since there is no aspect ratio to compute them against.

`near` is reported and **not settable**: `update_clip_planes` recomputes it every
frame from the scene bounds.

**`world_space_unit` is the unit the block's positions and distances are in**,
and the unit `set_view`'s `move` converts a stated unit to. It is not settable
and not camera state: it is read from the scene
([`render::view_world_space_unit`](../../crates/sfm-explorer/src/mcp/render.rs)),
and is `null` for scene units, as the self-similarity readings on the bench
wire report theirs ([GLOSSARY](../GLOSSARY.md), **world-space unit**).

**The view's unit is the selected reconstruction's**, as that reconstruction
is drawn. The viewport's world is shared by every loaded reconstruction, and
each is drawn in it through its display transform, a similarity whose scale
`s` stretches every length. So for a selected reconstruction that declares unit
`U`, one length of the view is `metres(U) / s` metres, and when that length is
one of the format's five units, that unit is the answer: at `s = 1` it is `U`
itself, and a scale that maps one unit onto another names the unit it lands on
(`mm` drawn at 0.001 reports `m`). The comparison allows a relative 1e-9, for
the rounding a scale such as 0.001 carries. The factors come from
`sfmtool_core::WORLD_SPACE_UNITS`, the format's table of the five units and
their lengths in metres. Selecting another reconstruction changes the view's
unit, as it changes what the other reads are about; the other reconstructions,
which may be in other units or none, do not enter it.

The view is in scene units, `null`, when nothing is selected, when the
selected reconstruction declares no unit, and when its display scale lands
between the units (`m` drawn at 2 makes one length of the view 0.5 m). The last
case is reported as `null` rather than as a conversion factor because
`world_space_unit` is a unit name, or `null`, everywhere on this surface: an
agent reading it never has to tell a name from a number, and the one place the
number matters, a `move` with a stated `unit`, is refused with a message that
gives the scale and the length it makes (§ "The relative forms").

### `set_view`

The tool an agent calls immediately before `screenshot`.

A form that leaves camera view (a fit, a look-through, a placement, an explicit
exit, a `move`, an `orbit`) is a step away from a camera the human holds in hand
([edits/move-camera.md](edits/move-camera.md)), exactly as `,` and `.` are: the
lock ends first, as a commit when it has been moved. `fov_short_axis_deg` and a
`turn` keep camera view and so keep the lock, as the zoom controls and a
free-look drag do; a turn under the lock turns the camera in hand, as the drag
does (`ViewCommand::leaves_camera_view`). The lock ends before the form is
applied, because the commit reads the pose the viewport is still holding, so a
leaving form that the viewer then refuses -- an unknown camera image, a
degenerate placement -- has still ended the lock, while the view itself stays
where the hand left it.

```jsonc
{ "fit": null }                             // frame everything drawn
{ "fit": "global" }                         // frame one reconstruction, by label
{ "look_through": { "reconstruction_label": "seoul_bull", "camera_image": 3 } }
{ "exit_camera_view": true }

// any form but exit_camera_view may ease there rather than jump
{ "look_through": { "camera_image": 3 }, "animate": true }

// a 3D point in the middle of the view, as Image Detail's double-click on it
{ "point": "pt3d_a1b2c3d4_1207" }                // or a bare index
// one bench observation, as Track View's double-click on its row
{ "bench_observation": { "reconstruction_label": "seoul_bull",
                         "track": "bull-nose", "observation": 3 } }

// look-at form: intuitive, and enough to determine the camera
{ "position": [2, -3, 1], "target": [0, 0, 0], "up": [0, 0, 1] }

// partial forms: what a call does not carry is preserved
{ "target": [0, 0, 0] }                          // re-centre on a point, orientation kept
{ "target": [0, 0, 0], "forward": [0, 0, -1] }   // view a point from a direction
{ "forward": [0, 0, -1] }                        // view the standing target from a direction
{ "position": [2, -3, 1] }                       // move the camera, orientation kept
{ "target_distance": 12.0 }                      // dolly: same target, new distance

// exact form: the stored state, so a view read from get_scene round-trips
{ "position": [2, -3, 1], "quaternion_wxyz": [0.92, 0.39, 0, 0],
  "target_distance": 4.0, "world_up": [0, 0, 1] }

// either explicit form may carry it, and it may also be sent alone
{ "fov_short_axis_deg": 50 }

// relative forms: from the view as it stands, any of the three, applied in
// the order move, turn, orbit
{ "move": { "forward": -2, "up": 1, "unit": "m" }, "turn": { "yaw_deg": -35 } }
{ "turn": { "yaw_deg": 10, "pitch_deg": -5 } }   // free look; keeps camera view
{ "orbit": { "yaw_deg": 30 } }                   // around derived.target
```

The reply is `{ "view": … }`, the same block `get_scene` embeds.

The absolute forms (everything above but the last three examples) are
**exclusive**, one per call, and the check is up front. These are
*intents* rather than representations: a call carrying both `fit` and `position`
has no answer, and guessing one would move the camera somewhere the agent did
not ask for. The relative forms are covered in § "The relative forms" below.
`fov_short_axis_deg` combines only with the explicit camera and the relative
forms, or is sent alone. Beside `fit`, `look_through`, `exit_camera_view`,
`point` or `bench_observation` it is refused, naming the form: a fit, an exit
and a point keep the field of view, and a look-through and a bench observation
set it to fit the camera image they look through (a fisheye camera image, and a
bench observation entered from camera view, keep the current one), so a width
sent with any of them would be dropped.
The look-at form takes `up` as the roll, defaulting to the current
`world_up`; a different one re-rolls the view exactly as `tilt` does. The exact
form restores a view verbatim, which is what `quaternion_wxyz` and
`target_distance` are reported for.

The explicit camera is a position, an orientation and a target distance, and
the explicit family apart from the exact form also takes them **a piece at a
time**: what a call does not carry is preserved. The exact form does not:
`quaternion_wxyz` requires `position` and `target_distance` in the same call,
since it is the form that restores a reported view verbatim. The orientation
comes from `forward` (a view direction, named for the derived field the view
block reports, with the roll taken from `up` defaulting to the current `world_up`), from `position` and `target`
together (the look-at form), from `quaternion_wxyz` (the exact form), or it
stands. The distance comes from `target_distance`, from the separation of
`position` and `target` when both are given, or it stands. The view is then
anchored: at `target` where the call names one, else at `position` where the
call names one, else at the standing orbit target -- so `forward` alone orbits
the camera around what it is looking at rather than turning it in place, and
`target_distance` alone is a dolly. The remaining end of the view follows from
the anchor, the orientation and the distance.

A call that over- or under-determines the camera is refused rather than
guessed at: `quaternion_wxyz` accepts only its exact-form companions,
`position` with `target` fixes the distance so `target_distance` may not ride
along, `forward` may not accompany the pair, and `up` steers a roll only where
the orientation is being derived (`forward`, or the look-at pair). Every form
refuses the arguments it does not read -- an argument silently ignored leaves
the agent believing it asked for something it did not. Every refusal of a
placement, a `fov_short_axis_deg` outside 5 to 160 degrees among them, comes
before anything moves, so a refused placement leaves the view as it was.

**`point` and `bench_observation` are the two double-clicks that aim the 3D
view at something.** `point` is what a double-click on a tracked feature in
Image Detail does to the viewport (`Viewer3D::turn_and_move_target_to`): the
camera turns in place first when the point is outside the middle two-thirds of
the view, then moves sideways until the orbit target is on the point, so the
point keeps its size on screen, and camera view is left. A point at infinity has no
place to move to, so the camera turns toward its bearing and stays where it is
(`Viewer3D::turn_toward_bearing`). The point is aimed at where it is drawn --
its position put through its node's transform (`scene::world_point`) -- and it
is not selected, for the reason `set_image_detail_view`'s `point` moves no
selection. `bench_observation` is what a double-click on a Track View row does
(`Viewer3D::look_through_toward_feature`): look through the observation's
camera image, turned until the observation is in the middle of the view. Where
the observation sits is `bench::observation_site`'s, the rule
`set_image_detail_view`'s `bench_observation` aims by, and `track` omitted is
the focused item. Each gesture's own code computes where the view ends: `point`
starts the gesture's transition and lands it at once
(`Viewer3D::finish_transition`), and `bench_observation` assigns the same end
state its animated entry eases toward (`Viewer3D::jump_through_toward_feature`).

`fit` and `look_through` go through the same paths the keyboard and
double-click use (`ViewportCamera::compute_fit` over `scene::FitPoints`,
`Viewer3D::jump_to_camera_view`), so the agent's framing is the framing a human
gets. `look_through` and `bench_observation` on a camera image with no pose
are refused before the view moves, with the sentence every look-through gesture
writes, *Cannot look through `<image>`: it carries no pose*
([camera-views.md](camera-views.md) § "Viewing camera N (common operation)").
Fitting is over *world* points — the reconstruction's own positions put
through its transform — so an aligned reconstruction is framed where it is
drawn. Points at infinity add no position: a reconstruction with finite points
is framed on those, and one with only points at infinity is looked at from the
starting position along their direction
([viewport-navigation.md](viewport-navigation.md) § "Points at Infinity"). A
fit also leaves camera view, exactly as the Z key's fit does at
the end of its animated transition: framing is a statement about the free
camera, and a fit that left the render looking through a camera image would
frame nothing the caller can see.

**A view change jumps unless the call sets `animate`.** `Viewer3D` eases the
camera over roughly 200 ms; an agent that sets the view and screenshots
immediately would photograph the middle of the ease, so by default every form
lands at once. An agent working beside a person can pass `"animate": true` to
any form but `exit_camera_view`, which moves nothing: the view then eases there
as the viewer's own double-clicks and Z do, so the person can follow where it
went. The form computes its end state exactly as the instant call does, and
`Viewer3D::ease_from` puts the camera back where it was and eases to that
state, entering or leaving camera view at the end of the ease; a camera view
that holds at both ends, on the same image, is kept throughout. The reply is
the view the call ends at either way. The ease starts on the next frame the
viewer draws rather than at the call, because an idle window draws no frames
and an ease timed from the last one would already be over. Every call cancels
any ease already running, so a change the human started does not slide over
the top of the one the agent asked for. `Viewer3D::jump_to_camera_view` is
`enter_camera_view`'s end state assigned rather than eased toward; the two share
one derivation (`compute_camera_view`) so they cannot drift apart on where a
camera looks from.

#### The relative forms

`move`, `turn` and `orbit` change the view from where it stands, so an
instruction written for a person -- "step back about 2 m, rise 1 m and turn
right about 35°" -- is one call, with no arithmetic on the view block first:

```jsonc
{ "move": { "forward": -2, "up": 1, "unit": "m" }, "turn": { "yaw_deg": -35 } }
```

| Form | Fields (each optional, default 0) | What moves | Camera view |
|------|-----------------------------------|------------|-------------|
| `move` | `forward`, `right`, `up`, and `unit` | The camera and its target, along the level axes; the orientation and distance stay | Left, as a fly key leaves it |
| `turn` | `yaw_deg`, `pitch_deg` | The view direction, about the camera; the position and distance stay | **Kept**, as a free-look drag keeps it |
| `orbit` | `yaw_deg`, `pitch_deg` | The camera, around the orbit target (`derived.target`); the target and distance stay | Left, as an Alt-drag in camera view leaves it |

Each form must carry at least one of its fields, so `{ "move": {} }` is refused
rather than read as no move.

**`move` goes along the level axes of the world**
([`ViewportCamera::move_level`](../../crates/sfm-explorer/src/viewer_3d/camera.rs)):
`forward` is the view direction with its Z component taken out, `right` is
`forward × +Z`, and `up` is +Z. Negative distances go back, left and down. This
is deliberately not the fly keys' frame. `W` and `R` move along the camera's own
forward and visual up (`fly_move`), which is right for a person steering with
the view in front of them, but an instruction is written about the world: "move
forward 2 m" from a camera pitched 30° down would take it 1 m into the ground
along the camera's forward, and "rise 1 m" along a pitched camera's up would
also carry it backward. The axis is the world's +Z rather than the view's
`world_up` for the same reason: in camera view `world_up` is the looked-through
camera's own up, which tilts with its pitch, and a view rolled with Q and E has
its own up too. Looking straight up or down, where the view direction has no
level part, `right` is the camera's own right laid flat and `forward` is
`+Z × right`. The right axis is the same one `D` strafes along whenever
`world_up` is +Z.

**`turn` is the free look** (`ViewportCamera::nodal_pan_by`, which
`nodal_pan`'s drag also goes through), about the view's `world_up`: the camera
stays where it is and the target swings around it at the same distance. In
camera view it is exactly a drag in camera view: camera view and the photograph
stay up, and the axes are the looked-through camera's up, which is what
`world_up` is there.

**`orbit` is the orbit** (`ViewportCamera::orbit_by`, which `orbit`'s drag
also goes through), about the view's `world_up` through the target. In camera
view it is the Alt-drag, which leaves camera view; outside it, it is the
left-drag.

**Signs.** Every yaw is counter-clockwise about `world_up` seen from above, the
right-hand rule about the up axis. For a `turn` a positive yaw turns the camera
left and a negative one right, so "turn right 35°" is `yaw_deg: -35`. For an
`orbit` a positive yaw carries the camera counter-clockwise around the target,
which takes it to its own right while the view turns left -- the same rotation
of the camera as a turn's, about an axis through the target rather than through
the camera. Every pitch is toward `world_up`: a turn's positive pitch looks up,
and an orbit's raises the camera so it looks down on the target more steeply.
Both stop 0.01 rad short of `world_up` and its opposite, as a drag does, so the
roll stays defined; the reply says where the view ended.

**They combine with one another, `fov_short_axis_deg` and `animate`, in a fixed
order: move, then turn, then orbit**, each from where the one before left the
camera, whatever order the call spells them in. That is the order an
instruction is read in, and it gives each form the axes the caller saw: the
move goes along the direction the camera faced when the call arrived, the turn
happens at the place the move reached, and the orbit swings around the target
the move and the turn left in front of the camera. The Action Log entry names
the steps in that order, `Moved 2 m back and 1 m up, then turned 35° right`, as
one `camera` run with the explicit camera's placements.

**They do not combine with an absolute form.** A relative form starts from the
view as it stands, and beside `fit` or `position` it would start from a view the
caller never saw. The refusal names the pair and what to do:

> `set_view was given move and position at once — the relative forms (move, turn, orbit) start from the view as it stands, so they combine only with one another, fov_short_axis_deg and animate. Send position in a call of its own first, then move.`

**Distances are in the view's unit unless `move.unit` says otherwise.** Without
`unit`, `forward`, `right` and `up` are in the view block's `world_space_unit`,
physical or scene units. With one of `mm`, `cm`, `m`, `in`, `ft`, they are
converted to the view's unit through `sfmtool_core::WORLD_SPACE_UNITS`, so
`{ "forward": 10, "unit": "ft" }` in a view in metres moves 3.048 m. A unit on a
view in scene units has nothing to convert to and is refused, with the reason
the view has no unit:

> `move.unit "m" needs the view to be in a physical unit, and it is in scene units: the selected reconstruction, bull, declares no world_space_unit, so there is nothing to convert m to. Select a reconstruction that declares a unit, send the distances without unit (in scene units), or give bull a physical unit with sfm xform --scale-to-median-measurement.`

The reason in the middle is one of three: `no reconstruction is selected` (and
the fix then says "the reconstruction"), the selected reconstruction declares
no `world_space_unit`, or it `is in mm but drawn at a display scale of 2, which
makes one length of the view 0.0005 m, none of mm, cm, m, in, ft`.

A name outside the five is refused at the parse (`set_view.move wants unit to
be one of mm, cm, m, in, ft — got "yd". Omit it to move in the view's own
unit.`). Every refusal comes before anything moves, so a refused call leaves
the view as it was, field of view included.

### `get_action_log`

Everything else on this surface lets the agent *act* and lets the human *see*
what it did. This is the other direction: what the human did, read as a
transcript.

```jsonc
{ "since_revision": 512 }                       // entries recorded or changed after revision 512
{ "since_revision": 0, "limit": 50 }            // from the start, at most 50
{ "since_revision": 512, "actors": ["user"] }   // what the human did since 512
{ "since_revision": 528, "detail": true }       // with each row's stages and messages
{}                                              // everything kept, every actor
```

```jsonc
{
  "revision": 530,                    // the log's current revision — send it back next time
  "oldest_revision": 3,               // of the entries the log still holds (CAPACITY, Clear)
  "truncated": false,                 // true when `limit` cut the reply short
  "entries": [
    {
      "revision": 513,
      "at": "2026-09-02T12:41:07.123-07:00",   // RFC 3339, the zone the panel formats in
      "actor": "user",                          // "user" | "mcp" | "viewer"
      "kind": "selection",                      // Kind::wire_name; "query" carries `tool`
      "failed": false,
      "text": "Selected image images/IMG_0007.jpg"
    },
    {
      "revision": 519,
      "at": "2026-09-02T12:41:09.004-07:00",
      "actor": "mcp",
      "kind": "layout",
      "failed": true,
      "text": "set_window_layout failed: layout.main: unknown key \"fracton\""
    },
    {
      "revision": 520,
      "at": "2026-09-02T12:41:10.115-07:00",
      "actor": "mcp",
      "kind": "edit",
      "failed": false,
      "took_ms": 412.6,
      "text": "Resected IMG_0007.jpg (seoul_bull): 3011 pts, ..."
    },
    {
      "revision": 522,
      "at": "2026-09-02T12:41:12.870-07:00",
      "actor": "mcp",
      "kind": "query",
      "tool": "get_scene",
      "failed": false,
      "text": "get_scene"
    }
  ]
}
```

**A revision is the log's clock.** `ActionLog` keeps a counter that goes up by
one on every record *and on every coalescing replacement*, and stamps the entry
it just wrote or replaced. So `since_revision: N` returns exactly the entries
whose current text the agent has not seen: a new entry once, and an entry that
a run folded into again, with its newest text and time. A timestamp could not
do this — two entries can share an instant, and a fold changes an entry's time
to the newest of the run, which is what the agent needs to be told about.
`revision` in the reply is the counter now, and sending it back as the next
`since_revision` reads the gap and nothing else; `since_revision: 0`, or an
omitted one, is the start.

**`took_ms` is what the action cost**, in milliseconds: the wall time from
recording it to the end of the frame that showed its result, GPU uploads and
draw included ([action-log.md](action-log.md) § "What an action cost"). It is
how an agent finds out that its own command was slow, and which one. The field
is **absent**, not null, on a row the viewer has not drawn a frame for yet and
on a row whose run folded under it — a reader that wants the number asks again,
and one that does not is handed nothing to special-case.

**Order is log order**, oldest first, because the agent reads it as a
transcript. `limit` defaults to `200` and is capped at `1000`
(`read::ACTION_LOG_DEFAULT_LIMIT`, `read::ACTION_LOG_MAX_LIMIT`); past it,
`truncated: true` and the agent continues from the last entry's `revision`.

**`detail` adds the account of `took_ms`**, and is off by default because the
breakdown is several times the size of the row it hangs off and an agent reading
the log to find out what happened does not want it. With it set a row carries
`elsewhere_ms` beside `took_ms` and a `detail` array of
`{ "kind": "phase", "name", "depth", "ms" }`, with `"cpu_ms"`, `"note"` and
`"runs"` where they apply, and `{ "kind": "message", "level", "depth", "text" }`,
in the order the panel draws them. `detail` is present but empty on a row that
recorded nothing, and `elsewhere_ms` is absent on a row the viewer has not drawn
yet. What a stage is, what folds and what `elsewhere` means are
[operation-progress.md](operation-progress.md).

The case it exists for is the second call: an agent reads the log, finds a slow
row, and asks again with `detail` set and `since_revision` just below that row.

**`actors` filters by who did it.** A set of the Action Log's three actors
(`Actor::wire_name`: `user`, `mcp`, `viewer`), and an entry is returned when its
actor is in the set. Omitted, it is all three, which is the whole log; an empty
set is refused at the parse, since a call that can return nothing by
construction has not asked a question. The read an agent makes most is
`actors: ["user"]`: what the human did, with none of the agent's own rows in it
— and since every query is the agent's, that filter is also what keeps a polling
loop's `get_scene` rows out of the answer without a switch of their own.
`actors: ["mcp"]` is the agent auditing itself, queries and refusals included,
`tool` beside `kind` on the query rows. `viewer` is the small third set the log
already keeps apart in its actor column: the session lines, and an animation
running out of images ([action-log.md](action-log.md)).

No `kinds` filter, for the same reason the panel has none: at one second of
coalescing, a session's log is readable whole.

**`oldest_revision`** is the revision of the oldest entry still held. An agent
whose `since_revision` is older than it has missed entries — dropped past
`CAPACITY`, or gone with the toolbar's Clear — and can say so rather than
assuming the gap was quiet. The counter never resets, Clear included.

**`get_action_log` is a read and is recorded as one**, a `Query` entry
`get_action_log since 512`, coalescing per tool like every other read but
`screenshot` — so a poll is one row, however often it asks — and out of its
own reply under
`actors: ["user"]`. A read of the log that the log did not record would be the
one action the human could not see. The row is written after the reply is built,
so a call never reports itself and always reports the one before it.

**`get_scene` carries the revision.** One field, `action_log_revision`, beside
`status_message`, so an agent that already reads `get_scene` knows whether
anything happened since its last `get_action_log` without a second call.
`status_message` stays: it is the status line, which is a different thing from
the log.

### `get_background_tasks`

What the viewer is busy with. Background tasks run from two queues, `slow` and
`fast`; each runs one task at a time, the two run at the same time, and a task
started while its queue is busy waits behind the ones already waiting there
([background-tasks.md](background-tasks.md) § "Two queues"). Quiet tasks, such
as the bench's live evaluation and a camera model proposal's job, are not reported: a queue running only a quiet
task answers `running: null`, and its waiting quiet tasks are not listed
([background-tasks.md](background-tasks.md) § "Quiet tasks"). With no argument it
answers about both queues:

```jsonc
// get_background_tasks {}
{
  "slow": {
    "running": { … },                         // the task below, or null
    "waiting": [ { … } ],                     // the waiting shape below, next first
    "last_finished": { … }                    // the finished shape below, or null
  },
  "fast": { "running": null, "waiting": [], "last_finished": null }
}
```

With `operation_id`, the id a handle carried, it answers about that one task,
waiting, running or finished. A waiting task, which has done no work and so
carries no elapsed, fraction or phases:

```jsonc
// get_background_tasks { "operation_id": 9 }
{
  "running": true,                            // it has not finished
  "waiting": true,                            // and it has not started
  "operation": "Retriangulate all points",
  "queue": "slow",
  "reconstruction_label": "bull",
  "operation_id": 9
}
```

A running task:

```jsonc
// get_background_tasks { "operation_id": 2 }
{
  "running": true,
  "operation": "Bundle adjust",
  "queue": "slow",                            // the queue it runs from
  "reconstruction_label": "dino_dog_toy-embedded",
  "operation_id": 2,                          // the id bundle_adjust's handle carried
  "elapsed_s": 42.7,                          // how long it has been going
  "fraction": 0.61,                           // of the whole, where anything reported one
  "cancelling": true,                         // asked to stop and not stopped yet; absent otherwise
  "cancellable": true,                        // whether cancel_background_tasks would do anything
  "progress": { "done": 2, "total": 3, "unit": "round" },   // the kernel's own count
  "status": "refining images/IMG_0042.jpg",   // what it says it is doing right now
  "phase": "damping ladder",                  // the stage it is inside
  "phases": [                                 // what it has spent its time on so far
    { "kind": "phase", "name": "gather arrays", "depth": 0, "ms": 2.1 },
    { "kind": "phase", "name": "solve", "depth": 0, "ms": 42600.0 },
    { "kind": "phase", "name": "round", "depth": 1, "ms": 42600.0, "runs": 2 },
    // The open one is in here too, carrying the time it has been open.
    { "kind": "phase", "name": "damping ladder", "depth": 2, "ms": 37800.0 }
  ]
}
```

A finished one, from the record of the last 16 finished tasks the viewer keeps
(`FINISHED_KEPT`):

```jsonc
{
  "running": false,
  "finished": true,
  "operation": "Bundle adjust",
  "queue": "slow",
  "reconstruction_label": "dino_dog_toy-embedded",
  "operation_id": 2,
  "elapsed_s": 95.3,                          // what the whole operation cost
  "failed": false,
  "text": "Bundle adjusted dino_dog_toy-embedded: 85 images, … (3 → 4)",
  "phases": [ … ]
}
```

An `operation_id` no task has had is refused with *"No background task has
operation_id {id}."*, and one whose record has been pushed out of the 16 with a
refusal that points at `get_action_log`, which holds its row.

**One call answers both "is it done" and "what did it cost".** The question an
agent brings here is a single one asked at an unknown moment (the solve it
started, is it still going, and what has it spent), and a surface that answered
only about a live operation would need a second tool for the other half, which a
caller would have to choose between before knowing which it had. So the two
replies are one shape: `running` tells them apart, `operation`, `queue`,
`reconstruction_label` and `operation_id` mean the same thing in both, and
`elapsed_s` is the seconds so far while it runs and the seconds in total once it
is over. `finished` is absent from a running reply and present in a finished
one. A waiting reply is the running one's first fields with `waiting: true`
added: `running` is true on every task that has not finished, the same reading
the handle and `get_scene` give it, and `waiting`, present only before the task
starts, says that it has not begun. The two-queue form puts the same shapes
under `running`, `waiting` and `last_finished`, so one parser reads every reply
this tool gives.

**`phases` carries `get_action_log`'s `detail` rows**, field for field and in
the same order (§ "get_action_log"), built by the same function from the same
collector, so one parser reads both. What it carries is the **transcript**: one
row per run of a stage and one per message, unfolded, which is what the
Background Tasks panel draws. The entry the operation leaves behind is the folded
summary of that transcript, so the two are one account of one solve presented
for two questions, and every run reported here is counted in the row the entry
folds it into. A reader that wants the shape of a finished operation rather than
its transcript asks `get_action_log { "detail": true }`. `elapsed_s` is in
seconds where the breakdown is in milliseconds, deliberately: this is a
wall-clock a reader compares against their own patience and is minutes-scale by
construction, where `ms` is a per-stage cost that is usually sub-second.

**The list is capped at the size an entry's is**, 128 rows
(`ActionLog::DETAIL_EVENTS`), with a `{ "kind": "message" }` row reading
`"{n} earlier events dropped"`. The size is not a limit picked for the wire: it
is the number the Action Log already applies to these rows. Each running task
in the two-queue form carries its own capped list.

It keeps the **last** rows rather than the first, which is the opposite of what
an entry's cap does, because these are not an entry's rows. `phases` is the
transcript the Background Tasks panel draws, unfolded, so nothing has collapsed
the repetition in it: the first 128 rows of a long solve are its first few
seconds and say nothing about where it has got to. An entry's first 128 rows are
its shape, because folding has already collapsed the repetition underneath
them. The panel has the same problem and answers it the same way, by following
its tail.

`operation_id` is the id a `bundle_adjust` handle carried, so an agent holding
one can tell an answer about its own run from an answer about a later one.
`fraction` is the collector's own mapped sum of what the stages reported and is
therefore measured rather than synthesised: a stage that reports nothing does
not move it, and nothing interpolates across one. `progress` is the innermost
count in the kernel's own unit, with `total` absent where the operation does not
know how many there are, and the whole block absent where it reports no count.
`status`, `phase` and `progress` are all absent rather than null where the
operation has said nothing. `cancelling` is `true` from the moment a cancel is
asked for, by `cancel_background_tasks` or the panel's button, until the task
lands, and absent otherwise; `get_scene`'s entry carries it too. It is the
panel's `stopping…`, and says the request was made and the stop is on its way.

### `cancel_background_tasks`

The Background Tasks panel's Cancel buttons. `operation_ids` names the tasks to
stop; without it, every running task is asked to stop and every waiting task is
taken out of its queue. Quiet tasks are left alone: they give way to every task
someone asks for by themselves, and no reply names one.

```jsonc
// cancel_background_tasks { "operation_ids": [2, 9, 5] }
{
  "cancelling": [                                 // the running tasks asked to stop
    { "operation": "Bundle adjust", "reconstruction_label": "dino_dog_toy-embedded",
      "operation_id": 2 }
  ],
  "removed": [                                    // the waiting tasks taken out
    { "operation": "Retriangulate all points", "reconstruction_label": "bull",
      "operation_id": 9 }
  ],
  "refused": [                                    // the tasks that cannot be
    { "operation": "Fit track", "reconstruction_label": "bull",
      "operation_id": 5, "reason": "Fit track of bull has already finished." }
  ]
}
```

For a running task the reply says the request was made, not that the operation
has stopped: each operation stops at its next poll of the cancel flag, writes a
failed Action Log entry and pushes no version, and `get_background_tasks`
reports it with `cancelling: true` until then and as finished with
`failed: true` once it has. A run that finishes
before it next polls the flag lands as it would have without the request. A
waiting task is gone by the time the reply is written: it is taken out of its
queue whatever its operation, its job never runs, it writes the failed entry
*"{operation} of {label} cancelled before it started"* under the actor who asked
for it, and `get_background_tasks` reports it as finished with `failed: true`
and that sentence as its `text`. A task named that has
finished is refused with *"{operation} of {label} has already finished."*, an id
no running task has with *"No background task with operation_id {id} is
running."*, and an operation that never polls the flag with *"{operation} cannot
be cancelled: it never asks whether it should stop."*, the sentence the
button's tooltip carries (`AppState::cancel_refusal` in
[background/mod.rs](../../crates/sfm-explorer/src/background/mod.rs)); the
other tasks named are still asked to stop. With no `operation_ids` and nothing
running the call is refused as a whole with *"Nothing is running in the
background."*, and an empty `operation_ids` is refused at the parse.
`get_background_tasks`'s `cancellable` says beforehand whether a running
operation can be cancelled.

### `get_timing_detail`, `set_timing_detail`

`get_action_log`'s `detail` asks for what was *recorded*. This pair decides what gets
recorded: `set_timing_detail { "enabled": true }` turns on the stages too fine
to carry always, and `get_timing_detail` reads the level back. Both answer
`{ "timing_detail": { "enabled": false } }`.

Setting it records the same `Display` entry the panel's **Detailed timing**
checkbox does, so a human at the window can see that an agent raised the level,
and one entry only when the value changes. It takes effect on the next
operation: nothing already recorded is re-timed, and turning it off strips
nothing from a row that has it.

Together they are how an agent investigates a slow operation without a restart
and without an environment variable: turn detail on, run the operation, read the
log with `detail`, turn it off.

### `screenshot`

```jsonc
{}                                              // the whole window
{ "panel_name": "viewer_3d" }                   // one panel's body
{ "panel_name": "image_detail", "max_dimension": 1024 }
{ "panel_name": "viewer_3d", "hud": false }     // the 3D render alone, nothing drawn over it
{ "panel_name": "scene", "crop_px": [0, 0, 412, 200] }   // a region of the panel
{ "panel_name": "scene", "widgets": true }              // the picture and its widget listing
```

Returns a text block and then an MCP `ImageContent` block — base64 PNG,
`mimeType: "image/png"`. The text block opens with the size of the returned PNG
and then names what was photographed at the target's own size: `1920×1129 px.
The window, 1920×1129. …` or `640×480 px. The Image Detail panel, 640×480.` The
two sizes measure different things and agree only when the call names no crop
or scaling. The first is the PNG after any `crop_px` and `max_dimension`,
written by the server when it builds the reply. The second is the uncropped,
unscaled target, built with the caption below; for a panel it is the panel's
last laid-out size, which differs from the picture in the frame that opened the
panel. For the window and for the 3D Viewer the caption keeps the frame
description too (which reconstructions are drawn, the point and camera-image
counts, and the camera image being looked through, if any), because those are
the pictures the 3D view is in. That caption is built during the *apply* phase, while `AppState` is still borrowed, so the picture and
the description of it are of the same instant. **The caption leads with the
dialogs and menus open in the frame** (§ "Dialogs and menus"): *"The Bundle
Adjust dialog is open. The Scene panel, 412×655."*, so a dialog the human
opened is said in words rather than left to be noticed in the picture.

**Without `panel_name` it is the window**: the frame the human is looking at, at
`inner_size` in physical pixels, menu bar and status line included. It is the
surface texture that was presented, copied before the present, so the picture is
of the frame the request woke and nothing composited differently.

**With `panel_name` it is that panel's body**, cropped from the same frame:
`LeafNode::viewport`, the tab body below the tab bar, in logical points from the
dock's layout of *this* frame, scaled to pixels and rounded. A panel in a
floating dock window is still inside the surface and crops the same way. A panel
that is **closed** is refused, naming `show_panel`; one that is **behind another
tab** in its node is refused, naming the tab in front and `show_panel` — a
screenshot of a tab that is not drawn would be a picture of the tab in front of
it. Both checks are against `AppState::dock` at apply time, so a `show_panel`
earlier in the same batch satisfies them, and both are headless.

**`viewer_3d` is a crop by default, and the render target on request.** The
default for every panel is a crop of the one presented frame, so the viewport's
comes with what is drawn over it — the HUD, the stats, the status line — because
that is what the human sees. But an agent judging a point cloud does not want a
status line across it, and the clean picture already exists: the `edl output`
texture the viewport renders into. **`hud: false`** returns that texture instead
of the crop, through the capture path in `scene_renderer/capture.rs`, so the two
pictures of the viewport differ only in what egui painted over it.

The two are very nearly the same size and not exactly: the crop is the tab
*body*, which `egui_dock` insets by its own `tab_body.inner_margin` before the
viewport allocates what is left, so the render is the crop less that margin on
each side — twelve logical points in each axis at the stock style. Each picture
says its own size in the caption.

**The window as a person would see it.** Between `hud: false` and the default
there is the picture a person at the window sees when no agent is at work: the
HUD and the stats drawn, but not the status line the agent's own calls write,
and no hover label left by its last `hover`. That is two settings rather than a
screenshot flag, for the reason `hud` is refused on the other panels below: a
picture drawn differently for the screenshot would not be one the human saw.
`set_viewer_3d_display { "show_mcp_status_line": false }` (§
"`get_viewer_3d_display` / `set_viewer_3d_display`") keeps the agent's entries
off the status line, and `hover { "leave": true }` (§ "`click` / `hover`")
takes the pointer out of the window. Both stay in force until something
changes them, so they are set once before a run of screenshots. The tool's
description says so, so an agent reading only the catalog finds them.

`hud` is accepted with `panel_name: "viewer_3d"` only. With another panel or
with no panel it is refused at the parse — *"hud applies to the 3D Viewer only;
the other panels have no picture underneath what is drawn on them"* — rather
than read as a request to draw the frame differently. The Image Detail panel's
overlays are content its own toggles control, not chrome, and a screenshot flag
that quietly changed what the panel drew would give the agent a picture the
human never saw; an agent that needs the raw photograph says so where the human
would, with `set_image_detail_display { "overlay_mode": "none", "intrinsics":
{ "enabled": false } }`, and the panel then shows what the screenshot
returns. `hud` is the
GUI's own word for the overlay ([viewport-hud.md](viewport-hud.md)), which is
why the initialism stands where the vocabulary rule would otherwise want a
spelled-out word.

**`crop_px`** crops the picture to a rectangle `[x, y, width, height]` of the
target, in the target's physical pixels (§ "The coordinate space"). The target
is the window, the panel's body, or with `hud: false` the render target. A
rectangle that reaches outside the target is refused, and the refusal names
the target's size, so a caller never receives a smaller picture than the one it
asked for without being told; one with no width or no height is refused at the
parse. The caption adds `, cropped to [x, y, width, height]` to the target's
size.

**`widgets: true`** adds the `get_widgets` reply for the same target and crop,
taken from **the frame the picture is of**, as a JSON text block after the
image. Two separate calls could return a picture and a listing of different
frames, and a caller could not tell. It is refused at the parse beside
`hud: false`, since the render target under the HUD has no widgets on it.

**`max_dimension`** applies after both crops, Lanczos3: what a downscaled point
cloud is asked to answer is "is this noisy", and a cheap filter's aliasing
invents exactly that. It scales the PNG only. The rectangles of a listing are
never scaled with it, and when it has scaled the picture the caption says by
what factor and that every `_px` rectangle is in the unscaled pixels, so a
caller scales once, on its own side.

**A minimized window is refused rather than photographed:**

> The window is minimized, so nothing is being rendered to photograph. Send
> `set_window_layout { "window": { "state": "normal" } }` first.

Whether a minimized window's swapchain still presents is platform-dependent,
and a picture of a window the human cannot see answers nothing an agent asked
of a shared viewer. The check is in `apply_with_window`, against the window
snapshot's `state` (§ "The window block"), so it is under headless test with
the rest of the vocabulary rather than only on a machine with a window.

`screenshot` cannot answer during the apply phase, since its answer is a frame
that has not been drawn yet (§ "Threading").

#### Mechanics

The surface is configured with `TextureUsages::COPY_SRC` added to the default
when `Surface::get_capabilities(&adapter).usages` allows it — DX12, Vulkan and
Metal all do in practice, and DX12 hands out a `Bgra8UnormSrgb` swapchain that
takes the usage. `lib.rs` ors the flag in and records whether it got it on `App`
(`surface_readable: bool`); the same configuration is what `resize` reconfigures
with, so the flag survives a resize.

In a frame with a deferred window or panel screenshot, and only then, the
frame's encoder copies the surface texture into a readback buffer **after the
egui pass and before `present`** (`App::encode_screenshot_copy`, the same
submit; the texture is not readable once it has been handed back to the
presentation engine), following `scene_renderer/readback.rs`'s 256-byte
row-alignment rule. `App::resolve_mcp_deferred` maps the buffer after the
present and answers every screenshot of that frame from the one copy — they are
all pictures of the same pixels, differing only in where they are cropped. The
surface format is whatever `get_default_config` chose, so the readback swizzles
`Bgra8Unorm[Srgb]` to RGBA — `image` has no BGRA8 colour type to encode from —
and passes `Rgba8Unorm[Srgb]` through; any other format is refused naming it. A
copy per screenshot frame, and no cost in any other frame.

Where the surface does not allow `COPY_SRC`, a screenshot of the window or of a
panel is refused: *"This platform's window surface cannot be read back, so there
is nothing to photograph."* — and the refusal points at `hud: false`, which
reads the render target and does not go through the surface. The alternative —
rendering every frame through an intermediate texture and blitting — is a
per-frame cost for a case no supported platform has shown; it is the fallback if
one does (§ "Open questions").

**The crop rectangle is resolved at readback, not at apply.** A panel opened by
a `show_panel` earlier in the batch has no rectangle until this frame's egui
pass has laid the dock out, so `Deferred::Screenshot` carries the `Tab` and the
frame reads `viewport` from `AppState::dock` after the pass. A rectangle that is
still `Rect::NOTHING` there — a panel that was not drawn after all — is refused
rather than cropped to nothing. Points become pixels through the frame's own
`egui::Context::pixels_per_point`, which is the window's scale factor composed
with egui's zoom and the only number the dock's rectangles are in step with.

**A `crop_px` is checked twice.** When the call is applied it is checked against
the target's last laid-out size, so a rectangle that is plainly outside is
refused before a frame is spent on it; a target with no size yet (a panel a
`show_panel` in the same batch opened) is left to the frame. At readback it is
checked again against the picture actually taken, which can differ in the frame
that opened a panel or resized the window, and only then applied.

**Every screenshot captures the frame's widgets**, not only one with
`widgets: true`, because the caption leads with the dialogs and menus that are
open. `App::capture_mcp_widgets` reads them after the egui pass
(§ "`get_widgets`", "Mechanics") and hands the capture to each waiting
screenshot, and the readback builds the caption and any listing from that
capture; a screenshot left waiting past a frame that stopped before its present
is given the newer frame's capture, so a picture and its listing stay of one
frame.

**In the Action Log** the `Query` text names the target: `screenshot window
1920×1129`, `screenshot image_detail 640×480`, `screenshot viewer_3d 1280×720
without HUD`, and with a crop and a listing `screenshot window crop 10,20 300×200
300×200 with widgets`. The size is the size the picture will be, after
`max_dimension`; for a panel, the crop's size is not known until the frame, so
the text records the panel's *last* laid-out size, which is the right size in
every frame but the one that opened it. That row is written when the call is
applied, before the frame it waits for has been drawn, so a refusal only that
frame can reach (a surface that cannot be read back or is in a format the
viewer cannot encode, a 3D viewport that has not rendered, a panel that was not
laid out, a crop outside the picture taken, a listing with no widgets read, a
picture that could not be encoded as PNG) is recorded at readback as a second
row:
a failed `screenshot failed: {message}`, as the agent's, with the message the
agent receives (`record_late_refusal` in
[frame.rs](../../crates/sfm-explorer/src/mcp/frame.rs)). The refusal is still
one failed entry; the row before it says what was asked for.

### `get_widgets`

Every widget egui drew in a frame, with its rectangle, role, name and state.
The viewer builds this information inside its own process every frame, and
the platform's accessibility tree carries the same thing out across the
operating system's accessibility bridge, where one read of it can take about
eighteen seconds on a GitHub-hosted Windows runner. Read here, it costs a frame
([architecture.md](architecture.md) § "Testing"). For an agent working with a
human it is what makes a screenshot actionable: the agent is told which
rectangle is the `Bundle Adjust...` item and can press it with `click`.

```jsonc
{}                                              // every widget in the window
{ "panel_name": "scene" }                       // one panel's body
{ "panel_name": "viewer_3d", "crop_px": [0, 0, 400, 200] }
```

```jsonc
{
  "target": { "panel_name": "scene", "size_px": [227, 466] },
  "dialogs": [],
  "menus": [],
  "widgets": [
    { "widget": "35426b39463b1c83", "role": "button", "name": "👁",
      "rect_px": [24, 66, 18, 18], "enabled": true, "sense": "click",
      "path": ["👁"] },
    { "widget": "003233f928812d8a", "role": null, "name": null,
      "rect_px": [102, 66, 119, 18], "enabled": true, "sense": "click",
      "path": [] },
    { "widget": "6c758eb27bee3e55", "role": "label", "name": "demo",
      "rect_px": [129, 68, 34, 15], "enabled": true, "sense": "none",
      "path": ["demo"] }
    // …
  ]
}
```

That is the demo reconstruction's row in the Scene panel: the row's click
target is an unnamed `ui.interact` rectangle, and the name `demo` is a separate
label drawn over it.

`target` is `{ "panel_name": null, "size_px": … }` for the window, and repeats
`crop_px` when one was given. `dialogs` and `menus` come first in every reply,
empty or not (§ "Dialogs and menus").

#### The coordinate space

Every rectangle and point this tool, `screenshot` and the input tools exchange
is in **physical pixels of the presented frame, relative to the target's
top-left corner**. The target is the window when no `panel_name` is given, and
the panel's body when one is. That body is the rectangle `screenshot` crops to,
so a rectangle read from `get_widgets` marks the same pixels in a screenshot of
the same panel. Rectangles are `[x, y, width, height]` and points `[x, y]`, in
`_px` fields as elsewhere on the surface (`visible_rect_px`). One coordinate
space for reading, cropping and clicking is what lets a caller pass a rectangle
it read straight to `click`. `max_dimension` scales a screenshot's PNG and
nothing else (§ "`screenshot`").

#### The fields

One entry per widget egui recorded in the frame that is **in the target and
visible**, in drawing order: back layer first, and within a layer in the order
egui registered them. A `Ui` with no accessibility node and nothing to click is
layout and is left out, as is an unnamed generic container, pane, menu body or
combo box list that cannot be clicked. A widget egui laid out without
drawing it is left out too: a menu's items in the frame the menu opens, which
egui only measures, have no accessibility node, and a menu with none of its
items left is not listed until the next frame.

- **`widget`**: the widget's id, 16 lowercase hex digits of egui's `Id`, which
  is also the node's AccessKit id. It stays the same across frames for as long
  as the widget keeps its egui id, and egui's id hashing is deterministic, so it
  is also the same across launches of the same build. Tests still address
  widgets by `name` and `path`, because a change to the code that builds a
  panel can change an id without changing anything a person sees.
- **`role`**: the AccessKit role in snake case (`button`, `check_box`,
  `label`, `text_input`, `slider`, `spin_button`, …). A number box (egui's
  `DragValue`) is a `spin_button`, also while it is open for typing, since egui
  gives its text field the box's role. A widget with no
  accessibility node, or one whose role is `Unknown`, has role `null`: it can
  still be clicked, but nothing in the tree says what it is. The Scene tree's
  row rectangles are an example. A scroll bar is a `scroll_bar`, a panel's or
  the dock's resize handle a `splitter`, an egui collapsing header (the
  Annotation View's "Chosen from N patches") a `disclosure_triangle`, and the
  dock's tab buttons are
  `button`s named `Close tab`, `Close all tabs` and `Collapse leaf`.
- **`name`**: the name a screen reader is given for the widget, or `null`,
  computed in the order AccessKit computes it (`Node::write_label` in
  `accesskit_consumer`). It is the node's own AccessKit label where it has one;
  for a label widget, the label's text, which egui puts in the node's value.
  A node with neither takes the names of the nodes its AccessKit `labelled_by`
  relation points at, in the relation's order, joined with a space. egui
  records that relation with `Response::labelled_by`, which clears the label
  the control gave itself, so a control named by a separate label is listed
  under the label's text: Image Detail's overlay dropdown is the `combo_box` named
  `Overlay:`, with the mode it shows as its `value`. egui's slider with text
  links its number box to its text the same way, so a slider and its
  `spin_button` share a name, and `role` tells them apart. The viewer links
  each of its controls that has a label beside it to that label in this way
  (the Go to Point field is the `text_input` named `Point index, or full ID
  with hash:`). A widget that shows text has that text in its name, so a
  person and an agent call it by the same word: the Track Table's **Track**
  heading is the `button` named `Sort by Track`, and Track View's *Proj. err*
  heading the one named `Sort by Proj. err`. A button that shows only a glyph
  is named by the glyph and then what it does, so its name starts with what a
  person sees and still says what it is for: the Scene tree's eye on a
  Points row is `👁 Show points`, and the Background Tasks panel's cancel
  button `🗙 Cancel`. A control that no visible text names is given a name of
  its own, which says what it sets and carries the unit where the control
  shows one: Track View's threshold boxes, followed only by a unit and a
  reading's name, are `minimum ZNCC whole (%)` to `maximum Proj. err (px)`, and Image
  Detail's two size boxes are `minimum size (px)` and `maximum size (px)`
  (the panels' specs list them: [track-view.md](track-view.md) § "The
  thresholds", [multi-panel-image-browser.md](multi-panel-image-browser.md) §
  "Feature Filtering", [camera-intrinsics.md](camera-intrinsics.md)). Where a node has
  its own label and the relation as well, which in egui takes a label given
  after `labelled_by` (`Response::accessible_name`), its own label wins, because that is
  AccessKit's rule and so the name the platform's accessibility tree carries
  for the same build (ARIA's name computation would put the relation first).
  A labelling node lends only its own name, not one it takes from a relation
  of its own. egui gives a widget with no name its tooltip as its label and
  as its description; on a node with role `null` or a `generic_container`,
  such as a Scene row's click target or an Action Log row, a label equal to
  the description is that tooltip and is not taken as the name, so the row
  is still named by the label drawn over it. A widget with any other role
  keeps a name equal to its tooltip, since the viewer names some icon
  buttons by their tooltip itself. The name is computed once, in `Tree::name` in
  [widgets.rs](../../crates/sfm-explorer/src/mcp/widgets.rs), and everything
  that names a widget reads it there: the
  listing's `name` and `path`, a pointer tool's `hit`, the `on "…"` of an
  Action Log row, and the refusals that describe a widget (`"Overlay:" in the
  Image Detail panel` rather than `an unnamed combo box in the Image Detail
  panel`).
- **`rect_px`**: the widget's interaction rectangle after clipping, in the
  target's pixels, each edge rounded on its own as the panel crop rounds. A
  widget that is clipped out entirely is left out.
- **`enabled`**, **`toggled`** (check boxes and radio buttons only; `null`
  when indeterminate) and **`value`** (text inputs, sliders, number boxes and
  combo boxes only, as a string; for a combo box, the text it shows for its
  choice; for a number box, its number, which does not change while it is
  being typed into until the box takes the typed number).
- **`sense`**: `click`, `drag`, `click_and_drag`, or `none`. It says whether
  `click` on this widget can do anything. egui's `Sense` has no bit for
  hovering, so a widget that only shows a tooltip is `none` like text that
  only displays.
- **`path`**: the names of the widget's named ancestors in the AccessKit
  tree, outermost first, ending with its own name. egui gives the widgets
  inside a panel few named ancestors (a collapsing header is not the parent of
  its contents), so inside a panel `path` is usually the name alone. It earns
  its place in dialogs and menus: a dialog's widgets carry its title
  (`["Go to Point", "Cancel"]`), and a menu's items carry the path of the widget
  that opened the menu: egui makes that widget the menu's parent in the tree,
  and the listing stops there and puts the opener's own path, found the same
  way, in front: `["File", "Quit"]`, and
  `["Tint", "Orange"]` for a submenu's items. That is how a test tells a menu
  item from a button elsewhere with the same name. An item drawn with a
  shortcut beside it carries the shortcut in its name, because AccessKit reads
  the button's text and its shortcut text into one label, and the platform's
  tree does the same: `["File", "Save As... Ctrl+Shift+S"]`,
  `["Go", "Go to Point... Ctrl+G"]` (`⌘` on macOS).
- **`submenu`**: `true` on a menu item that opens a submenu, and absent
  otherwise (§ "Dialogs and menus").
- **`panel_name`**: on a dock tab only, the panel it raises.

**`crop_px`** narrows the listing to the widgets, dialogs and menus that
overlap a rectangle of the target. A widget that overlaps it only partly is
listed with its whole rectangle. It is refused outside the target, naming the
target's size, as `screenshot`'s is.

**What is not in the listing.** Things egui paints without making them
widgets: the 3D viewport's HUD text, the Move Camera banner, the Image Detail
overlays, the points in the viewport. A widget listing cannot say whether
those are right, and the screenshot remains how an agent checks them.
Tooltips are not listed either (§ "Open questions").

**Dock tabs.** `egui_dock` handles each tab through `ui.interact`, and the
node AccessKit gets for it has role `Unknown` and no name, so the platform's
tree gives no way to press a tab. The dock state holds no tab rectangles, but
`egui_dock` builds each tab's widget id from its surface, node and position in
the node, so the listing recomputes those ids from the dock state, finds the
tabs among the frame's widgets, and lists each with role `tab`, the panel's
title as `name` and `path`, and `panel_name`.

**Refusals** are `screenshot`'s, said of a listing: a panel that is closed or
behind another tab (*"… so there is nothing of it to list"*, *"… so a listing
of it would be a listing of Image Browser"*), a minimized window, and a
`crop_px` outside the target. **In the Action Log** a call is a `Query` row
naming its target and crop, `get_widgets scene crop 0,0 100×50`.

#### Mechanics

**Where the data comes from.** All of it is public egui API, read after the
frame's egui pass by `WidgetFrame::capture` in `mcp::widgets`:

- The pass's `WidgetRects` hold every widget by layer: its id, rectangle,
  interaction rectangle, `Sense` and `enabled`. They are read from
  `ViewportState::prev_pass`, because `Context::run_ui` swaps the finished pass
  there when it ends. The rectangles are in layer coordinates, and
  `Context::layer_transform_to_global` maps them into the window. The layers
  are put in painting order, by `Order` and then by egui's area order, which is
  what "drawing order" and "topmost" mean. This is the list of what can be
  clicked.
- `PlatformOutput::accesskit_update` is a complete `TreeUpdate` every frame,
  keyed by `Id::accesskit_id`, so each widget's id finds its node: role, label,
  toggled state, value, and the parents that make up `path`. The viewer calls
  `enable_accesskit` unconditionally at startup (`lib.rs`), so the update is
  always there. The capture reads it before `handle_platform_output` consumes
  it, which is the one moment the pass's rectangles and its tree are both in
  hand.
- egui's area memory says where each dialog and menu is, and which layers are
  popups is found by id (§ "Dialogs and menus").

**When it is read.** `App::capture_mcp_widgets` captures a frame only when a
`get_widgets`, a `screenshot` or an input step is waiting for it, and keeps it
in window points; each request converts it into its own target's pixels, so one
capture answers every request of that frame whatever it targets. `get_widgets`
defers through `Outcome::Deferred` like `screenshot`, since the frame has to
have been laid out, and `App::resolve_mcp_widgets` answers it straight after
the egui pass: a listing needs the layout, not the pixels, so it does not wait
for the surface copy.

**Cost when nobody asks.** None. The listing is built only in a frame with a
request waiting, and the AccessKit update exists either way.

### Dialogs and menus

Anything drawn above the dock and its panels is reported in two blocks at the
head of every `get_widgets` reply and of every input tool's reply, including
when both are empty, and the screenshot caption leads with the same
information. An agent learns about a dialog the human opened, or a menu its own
click opened, from any of those calls. A call scoped to a panel, or cropped,
lists the dialogs and menus that overlap its target, so an agent reading the
Scene panel learns that a menu is over part of it.

```jsonc
"dialogs": [
  { "title": "Bundle Adjust", "rect_px": [610, 300, 700, 420],
    "widgets": [ /* entries as in get_widgets, the dialog's own */ ] }
],
"menus": [
  { "kind": "context_menu",
    "owner": { "panel_name": "scene", "widget": "003233f928812d8a", "name": null,
               "at_px": [140, 75] },
    "rect_px": [64, 60, 190, 212],
    "widgets": [
      { "widget": "…", "role": "button", "name": "Select", "enabled": true, … },
      { "widget": "…", "role": "button", "name": "Align to", "submenu": true, … },
      { "widget": "…", "role": "button", "name": "Bake Transform", "enabled": false, … }
    ] },
  { "kind": "submenu",
    "owner": { "widget": "…", "name": "Align to" },
    "rect_px": [254, 150, 160, 60], "widgets": [ … ] }
]
```

- **`dialogs`** are the viewer's own egui windows: `Bundle Adjust`, `Unsaved
  changes`, `Go to Point`, `Save As Minimal` and `Load Demo Data`. None of them is modal: a click outside one reaches whatever is under
  it, as it does for a person. The operating system's file chooser is not an
  egui window, and it stops the GUI thread, so it is never in this block
  (§ "Non-goals"). A floating dock window holds panels, not a dialog, and is
  not listed here.
- **`menus`** are egui popups: a `menu` from the menu bar (`File`, `Edit`,
  `Go`, `Panels`), a `context_menu` opened by a right click, a `submenu` hanging
  from an item of another menu, and a `dropdown` from a combo box or a menu
  button inside a panel, such as the Image Detail gear. `owner` is the widget
  the menu was opened from, with `panel_name` for the panel it is in; for a
  context menu opened on a widget with no name it also carries `at_px`, the
  point that was clicked, in the target's pixels. That covers the Image
  Browser strip, the 3D viewport and the Image Detail photograph, and also the
  Scene tree's rows, whose click target is an unnamed rectangle under the row's
  label. A test asks what was under `at_px` to learn which row it was.
- **`panel_name` is left out of an owner that is in no panel**: a menu bar
  button, and a submenu's owner, which is an item of another menu and can lie
  over a panel without being in it.
- A menu item that opens a submenu has **`submenu: true`**. egui paints the
  arrow after its text as a shape, which is not in the AccessKit tree, so its
  `name` and every `path` it appears in are its text alone. That is read from
  how the item was built (the AccessKit mark `HasPopup::Menu` that
  `context_menu::submenu` gives each submenu item, or an open submenu named
  after it), not from its role, since the platforms disagree on the role.
- **Their widgets are not repeated in the main list.** A dialog's and a menu's
  widgets are in its own `widgets`, with `rect_px` in the same target's pixels.
- **A menu that scrolls lists the entries in view.** The Scene panel's
  reconstruction row menu scrolls in a window too short for it
  ([scene-graph.md](scene-graph.md)). Its `widgets` then hold the entries in
  the window, as for any widget clipped out entirely, and a `scroll_bar`; a
  `scroll` over one of its entries brings the others into the next listing.

**How each is recognised.** A menu's owner is the widget whose id gives the
popup's area id: `egui::Popup` names its area `owner.with("popup")`, as
`egui::ComboBox` does, and a submenu is named
`SubMenu::id_from_widget_id(owner)`. Every context menu in the viewer goes
through `crate::context_menu::on_secondary_click`,
`on_secondary_click_where` or `once_decided`, which build
`Popup::menu(response)`, so each `Foreground` layer's owner is found over the
frame's widgets with nothing added at the call sites. A popup egui placed at
the pointer, or `once_decided` placed at the click
(`context_menu::position_of_id`), is a `context_menu`; one
hanging from a button is a `dropdown` when the button is in a panel body or a
floating dock window and a `menu` otherwise. A foreground area no widget of the
frame opened is not a popup, and its widgets stay in the main list. A menu that
an item has just closed is still drawn for one more frame as an area with
nothing in it; it is left out, since a reply listing it would say a menu is
open that is closing. A dialog is a `Middle`-order area that is not one of the
dock's floating windows (`egui_dock` names each after its surface) and whose
area node has role `Window` and a title, the window's AccessKit label. The
`Tooltip` and `Debug` layers are skipped.

**The two words are chosen against the wire vocabulary rule.** *Overlay*
already names the Image Detail panel's drawing layers and the viewport HUD, and
*layer* names those and a depth layer, so neither can also name these
([../GLOSSARY.md](../GLOSSARY.md)).

### `click` / `hover`

```jsonc
{ "panel_name": "scene", "at_px": [46, 53] }                          // left click
{ "panel_name": "scene", "at_px": [46, 53], "mouse_button": "right" }
{ "widget": "9f03c1a2b7e4d650", "count": 2 }                          // double click on a widget
{ "at_px": [400, 12], "modifiers": ["control", "shift"] }             // in window pixels
{ "panel_name": "image_detail", "at_px": [210, 160] }                 // hover only (the hover tool)
{ "leave": true }                                                     // hover: the pointer leaves the window
```

`click` takes either `at_px`, with an optional `panel_name`, or `widget`, an
id from a listing; both, neither, and `panel_name` beside `widget` are refused
at the parse. `mouse_button` is `left` (the default), `middle` or `right`.
`count` is 1 or 2, since egui reads a third click as a triple click, which no
widget of this viewer answers. `modifiers` holds any of `shift`, `control`,
`alt` and `command`. A Ctrl-click, which on the item already selected clears
that selection (G1 of [interaction-rules.md](interaction-rules.md)), is
`"modifiers": ["command"]`: `command` is Control on Windows and Linux and ⌘ on
macOS, which is how the viewer reads a Ctrl-click, so `control` makes one only
off macOS. `hover` takes the same target arguments and nothing else,
or instead `leave: true` alone (§ "The pointer leaving the window" below).

**What happens.** The pointer events go into egui's input for the coming
frames, the same `egui::Event`s `egui_winit` makes from a real mouse:

1. A frame is drawn with no input and its widgets are read. A `widget` id and
   a point in a panel are resolved against it: the call arrives before the
   frame's egui pass, and only a frame that has been laid out says where a
   widget or a panel is.
2. The pointer moves to the point, and one frame is drawn. egui resolves a
   press against the widget rectangles of the frame before it, and the 3D
   viewport's pick read-back also needs a frame over the point, so a press
   without this frame would miss. With `widget`, a widget that this frame no
   longer draws under the pointer has moved since the frame it was aimed in,
   as the title below a folding section does for about a fifth of a second.
   This step then runs again, aimed at the widget's centre in the frame just
   drawn, until the pointer is on the widget, at most 60 times
   (`input::MAX_FOLLOW_FRAMES`).
3. Press and release, in one frame. For `count: 2`, a second press and release
   follows in the same frame. egui counts a click as a double click when it
   comes within its double-click interval (0.3 s) of the frame time of the
   click before, so two clicks in one frame are a double click however long
   the viewer's frames take. In two frames they would not be: a frame of
   0.3 s or more between them, as one waiting on an occluded macOS window's
   drawable can take, would make them two single clicks. egui reports a click
   for each press and a double click on the second, so in that frame a
   widget's `clicked()` and `double_clicked()` both answer true and its
   `triple_clicked()` does not. A person's double click reaches egui the same
   way when it lands during a long frame, since `egui_winit` stamps the input
   with the frame's time, not the event's.
4. One more frame is drawn, and the reply is built after it. That frame is the
   one in which a menu or dialog opened by the click appears, so the reply's
   `dialogs` and `menus` include it. A right click first waits, drawing frames
   with no input, while the 3D view's right-click waits on the pick at its
   pixel and for one frame after its menu opens, at most 30 frames
   (`Viewer3D::awaits_menu_pick`): that menu opens on the frame after the pick
   is read back ([viewport-navigation.md](viewport-navigation.md) § "The point
   context menu").

The pointer stays at the point afterwards, as a person's does, so a submenu
opened by hovering stays open and the next `click` inside it lands. `hover`
is steps 1, 2 and 4.

**The pointer leaving the window.** Because the pointer stays, whatever it was
left over stays hovered: the 3D Viewer keeps drawing its hover label
(`Point3D #1314`) and the other panels keep highlighting what was under it, in
every screenshot after. `hover` with `leave: true`, given alone, takes the
pointer out of the window as a person's mouse moving off it does. In one frame
it sends egui's `Event::PointerGone`, the event `egui_winit` sends when the
cursor leaves the window, and puts the tracked pointer that
`platform::pointer_in_rect` reads outside the window. A second frame is drawn
and the reply is built after it. With no pointer, the 3D Viewer draws no hover
label (it draws one only while the pointer is over it), and
`AppState::forget_unowned_hover` clears the hovered image and point,
so no panel highlights them ([cross-panel-hover.md](cross-panel-hover.md)). It
is a form of `hover` rather than a tool of its own because it is the same act,
moving the pointer, to a place outside the window, and its reply is hover's:
`at_px` and `hit` are `null`, with the window's `dialogs` and `menus`. The next
`click`, `hover`, `drag` or `scroll` brings the pointer back. `leave: true`
with `at_px`, `widget` or `panel_name` is refused at the parse, since there is
nothing to aim at; `leave: false` is an ordinary `hover`.

**With `widget`**, the point is the centre of the widget's rectangle, and the
press goes through the same hit test as any other click. The click is refused,
naming what is on top, when something covers that point: a clickable widget
drawn after it, or a dialog or menu drawn above the one it is in, whose
background takes a press even where it has no widget. It does not press
through: a person could not click the widget there either. A widget that
cannot be clicked drawn over it, such as a Scene row's label, does not cover
it. A widget's rectangle can reach past its panel's body (a Scene row's label
runs past a narrow Scene panel), so a caller aiming with `at_px` in a panel
aims at a part of the widget inside the body. The call is also refused when the
widget is still moving after the 60 frames of step 2.

**The reply**:

```jsonc
{
  "at_px": [140, 75],
  "hit": { "widget": "003233f928812d8a", "role": null, "name": null, "panel_name": "scene" },
  "dialogs": [],
  "menus": [ { "kind": "context_menu", … } ]
}
```

`hit` is the topmost clickable widget at the point in the frame the press was
resolved against, which is what egui's hit test takes, or `null` for empty
space. For a Scene row that is the row's unnamed click target, not the `demo`
label drawn on it, which cannot be clicked. For `hover` it is the clickable
widget the pointer arrived over. `panel_name` is `null` for a widget in the
menu bar, a dialog or a menu. `at_px` is the point in the target's pixels; with
`widget` the target is the window. `dialogs` and `menus` are those of the
target the call named, or of the window when it named none or the click closed
that panel. The reply does not say what the click *did*. What it did changes
state that the tool already reporting that state can return (`get_scene`,
`get_window_layout`, `get_action_log`), and the Action Log records it as it
would for a person.

**Refusals**: a point outside the target, naming the target's size; a panel
that is closed or behind another tab (the check `screenshot` makes, in words
about pointing: *"… so there is nothing of it to point at"*, *"… so the pointer
would land on Image Detail instead"*); a minimized window; a covered widget; a
widget that is still moving after 60 frames; and a `widget` id that is not in
the frame. For that last one the refusal gives the
name the id had when a listing reported it and the ids that carry that name now
(*"It was named "Quit" when it was listed, and nothing named "Quit" is drawn
now"*), or says no listing reported the id. Each refusal is one failed Action
Log row, `{tool} failed: {reason}`, whether it is reached when the call is
applied or in the frame that aims it. By then at most the pointer has moved, to
where a widget that has since moved was, so no refusal leaves a command half
done.

**In the Action Log** a click is recorded as actor `MCP`, kind `Input`, with
its target, e.g. `click right scene 140,75 on "demo"`, written in the frame
that delivers the press, so it comes before the rows of whatever the click then
does, which the viewer records as it would a person's. The name after `on` is
what a person reads at the point: the hit's own name, or where it has none the
topmost named widget drawn over the point. `click` is followed by ` right` or
` middle` for another button and ` twice` for a double click, and the
modifiers follow the point as ` with Ctrl+Shift`, in egui's names for the keys
on the platform. A `hover` is `hover {target} {x},{y}` with the same
` on "…"`, written in the frame after the pointer arrives, so a `hover` that
follows a moving widget writes one row, for where it ended. `{target}` is a
panel's wire name or `window`; with `widget` it is `window` and the point is the
widget's centre. `hover` with `leave: true` is `hover off the window`.

#### Mechanics

**Remembered names.** Every capture, for whatever call, records the name of
each named widget under its id (`input::WidgetNames`), which is what lets a
refusal of an id that has gone name what now carries its name. The record is
forgotten whole past twenty thousand ids.

**Modifiers.** egui's `RawInput` carries no modifier state of its own,
only `ModifiersChanged` events, so a command with modifiers sends a
`ModifiersChanged` to them with its first press or key and, in the frame after
its last event, one back to the state egui held before. Each `Key` and
`PointerButton` event also carries the modifiers itself, as `egui_winit` sets
them: `command` is `ctrl` and `command` everywhere but macOS, where it is
`mac_cmd` and `command`.

### `drag`

```jsonc
{ "panel_name": "viewer_3d", "path_px": [[400, 300], [430, 300], [460, 300]] }   // orbit
{ "panel_name": "viewer_3d", "path_px": [[400, 300], [400, 360]],
  "modifiers": ["shift"] }                                                      // pan
{ "path_px": [[600, 40], [640, 40]], "mouse_button": "right" }                  // in window pixels
```

`drag` presses a mouse button at the first point of `path_px`, moves the
pointer through the rest of the points one per frame with the button held, and
releases it at the last point. It drives what only a held button reaches, such
as the 3D viewport's orbit, pan and zoom drags and a bench handle drag. `click`
presses and releases in one frame, so it cannot hold a button across frames.

`path_px` is the whole path, from 2 to 120 points `[x, y]`, in the physical
pixels of the window or, with `panel_name`, of that panel's body, the space
`click`'s `at_px` is in. The press point is the path's first point rather than
a separate argument, so the path is one list with no point said twice. There is
no `widget` form: a drag is aimed at points, and a caller that has a widget
reads its `rect_px` from the listing. `mouse_button` and `modifiers` are
`click`'s, and the modifiers are held from the press through the release. A
path of one point is refused, because a press and release at one point is
`click`; so is a path longer than 120 points, because each point is a frame and
the call has to be answered within the apply timeout
(`input::MAX_DRAG_POINTS`).

**What happens**, one step per frame:

1. A frame is drawn with no input, and every point of the path is resolved
   against it, so a point outside the target is refused before the button goes
   down.
2. The pointer moves to the first point.
3. The button goes down there.
4. The pointer moves to each later point, one frame each, with the button held.
5. The button is released at the last point, in a frame of its own: egui does
   not count a press and release in one frame as a drag.
6. One more frame is drawn, and the reply is built after it.

egui reads a drag as the distance the pointer moves between frames, so the
spacing of the points sets how fast the pointer moves. The 3D viewport turns
each frame's move into an orbit, pan or zoom step, so a path that covers the
same distance in more points moves the camera the same amount over more frames.

**The reply** is `click`'s: `at_px` is the last point, where the pointer stays;
`hit` is the topmost widget that takes a press at the first point, in the frame
the press was resolved against, or `null`; and `dialogs` and `menus` are those
open after the release. What the drag did is read back with the tool that
reports it, `get_scene`'s `view` for the camera.

**Refusals** are `click`'s, and are made for every point of the path: a point
outside the target, a panel that is closed or behind another tab, and a
minimized window. Each is one failed Action Log row, before the button goes
down.

**In the Action Log**, kind `Input`, written in the frame of the press: `drag
viewer_3d 400,300 to 460,300 through 3 points`, with ` right` or ` middle` after
`drag` for another button, ` on "…"` after the first point as for `click`, and
` with Shift` at the end for modifiers.

### `scroll`

```jsonc
{ "panel_name": "viewer_3d", "at_px": [340, 240], "delta_lines": [0, 1] }    // one wheel notch away: zoom in
{ "panel_name": "image_browser", "at_px": [500, 80], "delta_px": [-200, 0] } // a trackpad swipe
{ "panel_name": "camera_intrinsics", "at_px": [150, 200],
  "delta_lines": [0, -1], "modifiers": ["shift"] }                           // a list, sideways
{ "widget": "3b40fb8eeb670839", "delta_lines": [0, -3] }                     // over a widget
```

`scroll` moves the pointer to a point and delivers one scroll there, as a
mouse wheel or a trackpad does. It reaches what only a scroll reaches: the
wheel zoom of the 3D viewport and of Image Detail, the trackpad orbit and pan
of the viewport, the Image Browser's strip, and every list and table drawn in
an `egui::ScrollArea`.

It is aimed as `click` and `hover` are: `at_px` with an optional
`panel_name`, or `widget`. The distance is exactly one of two arrays `[x, y]`,
one per device, because egui and the panels read the two differently:

- **`delta_lines`** is a mouse wheel, in lines: one notch is 1. egui scrolls a
  list 40 points a line, the 3D viewport zooms 7.5% a line and Image Detail
  15%.
- **`delta_px`** is a trackpad, in the window's physical pixels, as `winit`
  reports a trackpad's `PixelDelta`. It is divided by the pixels per point on
  the way in, as `egui_winit` divides it, so a list moves by the same distance
  in the window's pixels.

**The sign is egui's**: a delta says which way the content moves. Positive `y`
moves the content down and shows what is above it, which is the wheel turned
away from the person; positive `x` moves it right and shows what is to its
left. So `delta_lines: [0, -1]` is one notch toward the person, which scrolls
a list down to later rows and zooms the 3D viewport out. Both arrays zero is
refused, as is giving both or neither.

`modifiers` is `click`'s list, held for the scroll. egui and the panels give
three of them a meaning: `shift` turns a list's vertical scroll horizontal (and
pans the viewport under a trackpad), `control` zooms where a panel zooms on a
trackpad scroll, and stops a list scrolling except on macOS (egui reads a
scroll with its command modifier as a zoom, and that modifier is Ctrl except
on macOS, where it is `command`), and `alt` is the viewport's target push and pull
([viewport-navigation.md](viewport-navigation.md) § "Controls").

**What happens**, one step per frame:

1. A frame is drawn with no input, and the target is resolved against it, as
   for `click`.
2. The pointer moves to the point, and follows a `widget` that is moving, as
   for `click`.
3. One `egui::Event::MouseWheel` is delivered there, the event `egui_winit`
   makes from a `winit` `MouseWheel`: `MouseWheelUnit::Line` for
   `delta_lines`, `MouseWheelUnit::Point` for `delta_px`, with phase `Move`
   (what Windows reports for a wheel) and the modifiers.
4. Frames are drawn with no input for as long as egui says it is still
   scrolling (`InputState::is_scrolling`). egui spreads a wheel notch, and a
   trackpad step of 8 points or more, over about a tenth of a second, and ends
   the scroll 150 ms after the last event; a reply built in the frame after the
   event would see a list part of the way there. The wait stops after 120
   frames whatever egui says (`input::MAX_SCROLL_COAST_FRAMES`).
5. The modifiers are released, one more frame is drawn, and the reply is built
   after it.

The panels that zoom or pan on a scroll (the 3D viewport, Image Detail and
the Image Browser) read the event in the frame it arrives in, through
`platform::ScrollInput`, and only when `platform::pointer_in_rect` puts the
pointer over them. On Windows that reads the cursor position the window
procedure tracks, so every pointer move of the input tools writes that
position too, as a mouse move does (§ "What synthetic input does not
exercise"). A list scrolls by egui's smoothed delta over the frames of step 4.

**The reply** is `click`'s: `at_px`, `hit` (the topmost clickable widget at
the point in the frame the scroll was resolved against, or `null`), and the
dialogs and menus open afterwards. What the scroll did is read back with the
tool that reports it: `get_scene`'s `view` for the viewport,
`get_image_detail_view` for Image Detail, and `get_widgets` or `screenshot`
for a list.

**Refusals** are `click`'s, each one failed Action Log row before the scroll is
delivered; the parse refuses no target, two targets, no delta, both deltas, a
zero delta and a delta that is not two numbers.

**In the Action Log**, kind `Input`, written in the frame of the scroll:
`scroll viewer_3d 340,240 by 0,1 line`, with ` on "…"` after the point as for
`click`, `lines` for more than one line, `px` for `delta_px`, and ` with Ctrl`
at the end for modifiers.

### `press_key` / `type_text`

```jsonc
{ "key": "Enter" }                                        // whatever has keyboard focus
{ "key": "Z", "modifiers": ["command"] }                  // Undo
{ "key": "I", "panel_name": "image_detail" }              // a shortcut read over a panel
{ "text": "pt3d_1a2b3c4d_17", "widget": "4be0…" }         // type_text into a text input
{ "text": "0.25", "widget": "91c3…" }                     // type_text into a number box
```

**`press_key`** sends one key: a press in one frame and the release in the
next, with the modifiers held across both, and one more frame, after which the
reply is built. `key` is egui's name for the key, as `egui::Key::from_name`
reads it: a letter (`M`), a digit, `Enter`, `Escape`, `Tab`, `Backspace`,
`Delete`, `Space`, the arrows (`ArrowUp`), `F1` to `F35`, and the punctuation
names (`Comma`, `Period`, `OpenBracket`). An unknown name is refused at the
parse, as every malformed argument is, so it is a protocol error with no Action
Log row; the refusal gives the letters, digits and function keys as ranges and
every other name in full. `modifiers` is the list `click` takes; `command` is
Control on Windows and Linux and ⌘ on macOS, which is how the viewer's own
shortcuts (`Ctrl+Z`, `Ctrl+S`) are declared. A letter is a key and not text:
`egui_winit` sends a person's letter as a key and a `Text` event, and
`press_key` sends the key alone, so it does not type into a text input.
`type_text` types.

A key goes where a person's would. The viewer reads keys in three ways, and
the tool reaches each:

- **Global shortcuts** from the menu bar (`consume_shortcut` in
  `app/menu.rs`: Undo, Redo, Save, Delete Point, Go to Point, Duplicate) and
  the keys a dialog reads while it is open (Enter runs, Escape cancels). These
  need no target. The 3D viewport's keys (`Z`, `Home`, the fly keys) and the
  Image Browser's animation keys (`Space`, the left and right arrows, `[`,
  `]`) are read whenever no text input has the keyboard, wherever the pointer
  is, so they need none either.
- **Keys read over a panel**: Image Detail's `I` and `Z`, which it reads while
  the pointer is over the photograph and no text input has the keyboard. With
  `panel_name` or `at_px`, the pointer moves there for a frame first, as
  `hover` does, and stays there; with
  `panel_name` and no `at_px` it goes to the centre of the panel's body. The
  frame before the move is drawn with no input, as `click`'s first is.
- **A focused text input or number box**: its own editing keys (`Backspace`,
  the arrows, `Enter` to confirm; on a number box `ArrowUp` and `ArrowDown`
  step the number). Focus is whatever the last click gave it, as for a person.

**`type_text`** enters a string into a text input or a number box as one of
egui's `Text` events per call, which is what an input method delivers when it
commits. The two roles it types into are `text_input` and `spin_button`; a
number box is egui's `DragValue`, which a click opens for typing as a text
field that keeps the `spin_button` role. With `widget`, it clicks the widget
first to focus it, following it as `click` does when it is moving, and refuses if
the widget has neither role, naming both, or if the click did not give it focus. The click does what a person's does. On a
text input it puts the cursor where it lands, so a field that opened with its
text selected (Go to Point, prefilled with the selected point's id) is typed
onto the end rather than over the selection; `type_text` without `widget`
types over it. On a number box that is not yet open for typing, the click opens
it with its whole number selected, so the typed text replaces the number; on
one already open, the click puts the cursor where it lands, as on a text input.
Without `widget`, a frame is drawn first to read what has focus, the text goes
to the focused widget, and the call is refused if nothing has focus, or if what
has focus takes no text, since text sent there would be dropped with no sign.
Empty text is refused at the parse. It types; it does not press Enter. A dialog
that confirms on Enter takes a `press_key` after it, so a test can check the
field's `value` before it confirms.

A number box takes the typed text as egui takes a person's: it parses the
text with the box's parser (egui's default reads a number and ignores
whitespace), clamps it to the box's range, and leaves the value as it was when
the text is not a number. When it does so depends on the box. egui's default is
to take each change as it is typed (Load Demo Data's number of points); the
Track View threshold boxes take the number only when the box is left, so a
`type_text` there is followed by `press_key` `Enter`, which closes the box and
commits the number. Either way the box's `value` in a listing is its number, so
it shows the typed number once the box has taken it.

Since the text is read with the box's own parser, it is the number as the box
shows it, which can differ from its `value`. The Track View ZNCC boxes show
percent: a box whose `value` is `0.7` shows 70, and `type_text` `85` then Enter
sets it to `0.85`, while `0.85` would set it to `0.0085`.

**The replies** carry `dialogs` and `menus` like the pointer tools, plus
`focused`: the listing entry of the widget that has keyboard focus afterwards,
or `null`. A key that opens or closes a dialog (Escape on `Go to Point`) shows
in the same reply. The listing they are taken from is of `panel_name`'s body
when the call named one, and of the window otherwise.

**In the Action Log**, kind `Input`: `press_key Ctrl+Z`, `press_key I over
image_detail` (and `over image_detail 210,160` when the call gave `at_px`),
`type_text 16 characters into the text input "Point index, or full ID with
hash:" in Go to Point`, and `type_text 2 characters into the number box
"minimum ZNCC whole (%)" in the Track View panel` for a number box. The row
names the dialog or panel the field sits in, and the field's name after its
kind; a field with no name is `the text input` or `the number box` alone. The
typed text itself is not recorded, because the log is visible to anyone
watching the window and the text could be a path the person did not mean to show. A `type_text` with
`widget` writes this one row and no row for the click that focused the input.

### What synthetic input does not exercise

The events go into egui's input and never pass through `winit`. That is the
intended scope for everything above egui. It also means a click or key over
MCP cannot catch a defect in how `winit` turns operating-system input into egui
input: the keyboard layout, dead keys and an input method's composition are
all resolved before these events, and a synthetic key starts after them. On
Windows, `EnableMouseInPointer` makes every mouse button arrive as
`WM_POINTER`, which `winit` reports as touch, and a right click reaches egui
only because `platform::windows::restore_mouse_button` rewrites it. The real left
button still arrives through egui's touch emulation, which a synthetic
`PointerButton` bypasses. The windowed suite keeps one test that sends real
input for this reason ([architecture.md](architecture.md) § "Testing").

On a real window on Windows, a synthetic left click selects a point in the 3D
viewport, toggles a HUD check box, opens a menu bar menu and runs its items,
and a right click opens a Scene row's context menu. Part of the viewer reads
the operating system's pointer rather than egui's: `platform::pointer_in_rect`
reads the cursor position the window procedure tracks from `WM_POINTER`
messages, and `platform::windows::mouse_button_state` the buttons. Every
pointer move of the input tools writes that position as well
(`platform::move_tracked_pointer`), as a real mouse move does, and the next
real mouse message overwrites it. So on Windows a `hover`, a `scroll`, or a
`press_key` with `panel_name` satisfies the checks built on it: Image
Detail's `Z` (reset the view) and its scroll, the 3D viewport's scroll and
pinch, and the Image Browser's scrolling all follow the synthetic pointer. On
Linux and macOS `pointer_in_rect` reads egui's pointer, which the tools move.
Nothing synthetic reaches the touchpad gestures DirectManipulation reports on
Windows; `scroll` with `delta_px` is the trackpad scroll those gestures are
turned into for egui (`platform::gesture_scroll_events`), and the panels that
read the gestures themselves read it as the trackpad scroll of a platform
without them.

The 3D viewport and Image Detail tell a middle or right drag from a left one
by `platform::middle_and_secondary_down`, which on Windows reads that button
state alone and on Linux and macOS reads egui's buttons. A synthetic `drag`
with `mouse_button` `middle` or `right` sets egui's button and not the
Windows state, so on Windows it moves the 3D camera, or pans Image Detail's
photograph, as a left drag with the same modifiers does, and on Linux and
macOS it pans or zooms as the real button does. The 3D viewport's Shift for a
pan and Ctrl for a zoom are read from egui and work on every platform.

### `get_window_layout`

Where the window is, and which panels are where. No arguments.

```jsonc
{
  "window_layout": {                // the file, verbatim: what Save Layout… writes right now
    "sfm_explorer_layout": 2,
    "window": { "state": "maximized", "outer_position": [120, 64], "inner_size": [1280, 720],
                "monitor": { "position": [0, 0], "size": [3840, 2160] } },
    "layout": { "main": { /* … */ }, "windows": [] }
  },
  "window": { /* the window block, live, with `monitors` — null with no window */ },
  "panels": {                       // one entry per panel, always all twelve
    "scene":             { "open": true,  "active": true },
    "background_tasks":  { "open": true,  "active": true },
    "viewer_3d":         { "open": true,  "active": true },
    "image_browser":     { "open": true,  "active": true },
    "image_detail":      { "open": true,  "active": false },
    "track_view":        { "open": true,  "active": true },
    "annotation_view":  { "open": true,  "active": false },
    "camera_intrinsics": { "open": true,  "active": false },
    "action_log":        { "open": true,  "active": false },
    "edit_history":      { "open": true,  "active": false },
    "track_table":       { "open": true,  "active": false },
    "colour_model":      { "open": true,  "active": false }
  }
}
```

**`window_layout` is the file.** Not a rendering of it, not a subset: the object
`WindowLayout::to_json` writes, parsed. An agent that saves it has a file the
Panels menu loads and the viewer reads at startup, and a file the human saved is
an argument `set_window_layout` takes. One schema, one parser, one set of
validation messages ([panel-layout.md](panel-layout.md) § "The window layout
file").

**The `window` block beside it is the observation.** Its `window_layout.window`
sibling is the *settable* placement — the state plus the **normal** rectangle,
what the window restores to — while the block is focus, scale factor, the
current (not normal) position and sizes, the monitor, `derived`, and `monitors`
read live from the host. The two agree for a normal window and differ for a
maximized one, and that difference is the information: the agent sees both what
the window is showing as and what it would come back to.

**`panels` is the arrangement indexed the other way.** "Is the Action Log open"
should not cost the agent a tree walk. `open` is whether the panel appears
anywhere in the document's `layout`; `active` is whether it is the front tab of
its node — a panel alone in a node is active, and the default layout leaves
`image_detail`, `camera_intrinsics`, `action_log` and `edit_history` behind a
sibling. A closed panel is
`active: false`.

Where there is no window — a headless `AppState` — `window` is `null` and the
document has no `window` section, rather than the tool refusing: the panels half
of the answer is still an answer. The snapshot is refreshed from the host first,
so a read is also the freshest observation anyone has.

### `set_window_layout`

The argument **is the document**, version tag optional:

```jsonc
{ "window": { "state": "maximized" } }
{ "window": { "state": "normal", "inner_size": [1600, 900] } }
{ "layout": { "main": { /* … */ }, "windows": [] } }
{ "layout": "default" }                                     // the default layout, every panel open
{ "window": { "state": "maximized" }, "layout": "default" } // both, in that order
{ "sfm_explorer_layout": 2, "window": { /* … */ }, "layout": { /* … */ } }  // a file, or a whole reply, sent back
```

The reply is `get_window_layout`'s.

The whole argument goes through `WindowLayout::from_value` — the file's parser,
so the wire and the file cannot differ about what a document is, and a violation
is a **domain error** in the parser's words with its path (`layout.main.second:
unknown key "fracton"`, `window.state: unknown window state "big"; …`). It
reaches the human too, as a failed Action Log entry, exactly as a refused
Panels ▸ Load Layout… does. The version tag is accepted so a reply or a file can
be sent back without editing, and checked when present. Two things are the
tool's own:

- **An empty call is refused at the parse**: `{}`, `{ "window": {} }` and
  `{ "sfm_explorer_layout": 2 }` all ask for nothing, and a call is a request.
  What counts as empty is the parser's own `WindowLayout::is_empty`, so the two
  halves cannot come to disagree about it.
- **Where there is no window, a `window` portion is refused** with the "no
  window" message; a call with only a `layout` portion succeeds there.

Application is `AppState::apply_window_layout`: **window portion first, panel
portion second**, so a call reads "make the window like this, then arrange the
panels" and a panel tree is laid out into the window it was meant for. A
platform refusal in the window portion stops the call before the panels; a
validation refusal applies nothing, because the document is parsed and validated
whole before any of it is applied.

The window portion **preserves what it does not carry**, and its rectangle is
the window's *normal* rectangle — so a size sent to a maximized window changes
what it restores to and leaves it maximized ([panel-layout.md](panel-layout.md)
§ "How a `window` section is applied"). A `window` carrying `monitor` is fitted
exactly as a file's is (§ "Fitting a rectangle to the desktop" there), which is
what lets a file saved at another desk be sent through the tool unchanged; a
rectangle sent without one is applied as written, because an agent that sends a
bare rectangle means that rectangle. The reply is a read-back rather than an
echo: what the platform does with a requested size is not knowable in advance —
the window's `with_min_inner_size` of `800 × 600` logical is the minimum the
*user's drag* respects, and on Windows a programmatic resize goes straight past
it — so an agent that needs to know what it got reads the reply. `focus` may
likewise be declined by a platform that does not let applications steal focus;
`focused` in the reply says whether it worked.

The panel portion **replaces** the arrangement: a panel the document does not
mention is closed. Every panel keeps its state either way (a re-opened Image
Detail shows the image it had), because panel structs live for the process and
the dock only decides which of them draw. `"default"` is a named layout rather
than a separate `reset_layout` tool because it *is* setting the layout, to the
one arrangement that has a name; an agent that has just made a mess of the window
wants one call back, not a document it has to reconstruct.

**The change is applied at the top of the frame**, in the drain, before egui
reads the window size for that frame's layout — so the frame the request woke is
laid out at the new size and a `screenshot` in the *next* call sees it. The reply
is read back from the window immediately after the change, by which time the OS
has processed it on Windows (the calls are synchronous there). On a platform that
animates or defers window changes the read-back may be a frame early; an agent
that needs certainty confirms with `get_window_layout`.

### `show_panel` / `hide_panel`

```jsonc
// show_panel  { "panel_name": "action_log" }
// hide_panel  { "panel_name": "action_log" }
```

Both reply with `get_window_layout`'s block, so the four tools that touch the
arrangement answer alike and the agent sees where the panel landed rather than
assuming.

`show_panel` is `AppState::show_panel`: the three home-position rules of
[panel-layout.md](panel-layout.md) § "Home positions", so a panel the agent
opens appears where the menu would have put it. On a panel that is already open
it raises — makes it the active tab of its node — which is the call an agent
makes to put the Action Log in front of the Image Browser for the human without
moving anything.

`hide_panel` is `AppState::hide_panel`, and **is idempotent**: hiding a panel
that is closed succeeds and changes nothing, exactly as the method does. Both
tools *set* rather than toggle, for the reason `solo_reconstruction` does — an
agent issuing a toggle cannot know the outcome without reading first, and a
retried call would undo itself.

Neither takes a position. Where a panel goes is the home rule's decision; an
agent that wants a panel *there* sends the tree through `set_window_layout`.

**In the Action Log**, the panel writes are the Panels menu's own rows with
`MCP` in the actor column, because they go through the same `AppState` methods
the menu does — `Opened Action Log panel`, `Raised Action Log panel`, `Closed
Action Log panel`. A `set_window_layout` records **one row per portion it
carried**: the window portion under `Kind::Window`, composed from the pieces in
application order, and the panel portion under `Kind::Layout` as `Set layout` for
a document or `Reset layout` for `"default"` — the menu's own words, since
`AppState::apply_window_layout` records nothing itself and its three callers word
the entry differently. None of them coalesce, so two panels closed in a row are
two rows. `get_window_layout` is a `Query` entry and never reaches the status
line. The texts are listed in [action-log.md](action-log.md).

### `quit`

```jsonc
// quit  {}
// → { "quitting": true, "discarded": [],
//     "message": "The viewer is quitting: its window closes and this endpoint stops once this reply has been sent." }

// quit  { "force_quit_no_confirmation_no_save": true }
// → { "quitting": true, "discarded": ["alpha"], "message": "…" }
```

Closes the window and ends the viewer, as File ▸ Quit does. It is how an agent
ends a viewer it launched; ending the process from outside is the fallback for a
viewer that does not answer.

**It is refused while a reconstruction has changes that are not on disk**, where
File ▸ Quit would put up the close prompt ([saving.md](saving.md) § "The close
prompt"). The test is the menu's own, `AppState::dirty_labels`, and the refusal
names the reconstructions in the prompt's sentence (`close_prompt::
unsaved_changes_sentence`), then the two ways on: save them with
`save_reconstruction`, or quit with `force_quit_no_confirmation_no_save: true`.
An agent cannot answer a modal, so where the menu asks, the tool says no. The
refusal is a failed `Session` row in the Action Log, `quit failed: …`.

**`force_quit_no_confirmation_no_save`** is the prompt's Don't Save, given in
advance: the viewer quits with no prompt and writes nothing, and the reply's
`discarded` lists the reconstructions whose changes were lost. The name is long
on purpose, so that no agent sets it without having read what it does. It
defaults to `false`.

**The reply arrives before the viewer ends.** `apply_with_window` answers a
`quit` it does not refuse with `Outcome::Quit` rather than ending anything;
`apply_as_agent` then sets the flag File ▸ Quit sets, which ends the event loop
after that frame, and `App::drain_mcp` sends the reply. `run_with_args` then
drops the viewer, which answers any call it was still holding with "The viewer
dropped the request without answering.", and stops the endpoint
(`server::Endpoint::stop`): the listener closes, so a later call is refused a
connection, and the server writes the replies it holds, waiting at most two
seconds, before the call returns. What runs in the background is abandoned, as
on any quit ([background-tasks.md](background-tasks.md)).

**Every call handled after a `quit` that succeeded is refused**, reads included,
with "The viewer is quitting, so this call was not applied." (`write::QUITTING`),
and is not applied: a write answered as done would be lost with the viewer,
never saved. That covers the rest of the quit's own batch and a batch in any
frame after it, each refusal a failed row under the tool's own kind, `{tool}
failed: …`, as any refusal is. A call that reaches the queue after the last
frame gets the same answer, with no row: `run_with_args` closes the queue and
answers what is in it (`App::refuse_mcp_after_quit`) before it drops the viewer,
and the server answers a call it can no longer queue the same way. A `quit` that
is refused changes nothing, so the calls after it are applied as usual.

### The window block

`get_scene` carries this beside `window_title`, and `get_window_layout` returns
it with one addition.

```jsonc
{
  "window": {
    "state": "normal",                // "normal" | "maximized" | "minimized" | "fullscreen"
    "focused": true,                  // Window::has_focus
    "scale_factor": 1.5,              // Window::scale_factor — physical px per logical pt
    "outer_position": [120, 64],      // Window::outer_position — physical px, desktop coordinates; null where the platform cannot say
    "inner_position": [128, 95],      // Window::inner_position — the drawable area's top-left corner, same units; null where outer_position is
    "outer_size": [1936, 1119],       // Window::outer_size — physical px, frame included
    "inner_size": [1920, 1080],       // Window::inner_size — physical px, the drawable area
    "monitor": {                      // Window::current_monitor, or null
      "name": "\\\\.\\DISPLAY1",
      "position": [0, 0],             // physical px, desktop coordinates
      "size": [3840, 2160],
      "scale_factor": 1.5
    },
    "derived": {
      "inner_size_logical": [1280, 720],
      "monitor_fraction": [0.504, 0.518],   // outer_size / monitor.size, per axis; null without a monitor
      "monitor_area_fraction": 0.261
    },
    "monitors": [ /* the four layout tools only: every monitor, same shape as `monitor`, the current one first */ ]
  }
}
```

**Physical pixels throughout, with the scale factor beside them.** They are what
winit reports natively, what the view block's `viewport_px` and a screenshot's
dimensions are in, and what a monitor's size is in — so an agent comparing "the
window" against "the picture I was handed" compares like with like. The logical
size is under `derived`, next to the scale factor it is computed from, for the
agent that wants to reason in the units the window was created in (`1280 × 720`
logical, `800 × 600` minimum).

**`state` is one word for four flags.** winit exposes `is_minimized`,
`is_maximized` and `fullscreen` separately, and a window can be minimized *and*
maximized at once (a maximized window the user minimized; restoring it brings
the maximized one back). The block reports the one that governs what the user
sees, in the order of precedence `minimized` > `fullscreen` > `maximized` >
`normal`, because that is the question an agent asks — "can the human see this
window, and how much of the desktop is it" — and the flags underneath it are the
viewer's business. `is_minimized` returning `None` (a platform that cannot say)
reads as not minimized.

**`outer_position` can be `null`.** Wayland does not tell a window where it is.
The field says so rather than reporting `[0, 0]`, and an `outer_position` in a
window layout fails on such a platform for the same reason. `inner_position` is
`null` there too.

**`inner_position` is where the window's `rect_px` are measured from.** A
widget listing of the whole window (`get_widgets` with no `panel_name`) gives
rectangles relative to the drawable area's top-left corner, so `inner_position`
plus a rectangle's centre is that widget's point on the desktop, in the physical
pixels a per-monitor DPI-aware process gives to `SetCursorPos`. That is how
`ui_basic`'s real right-click test aims the OS cursor
([architecture.md](architecture.md) § "Testing"). It is an observation only: a
layout document's `window` section has no `inner_position`, and a window is
placed by `outer_position`.

**`derived.monitor_fraction` is the answer to "how much of the desktop"**, per
axis, with the area under it; both are `null` when there is no current monitor
to compute against. A window straddling two monitors reports the one winit calls
current.

**Read `state` before believing the geometry.** A minimized window on Windows
reports an inner size of `0 × 0` and a position of `(-32000, -32000)`, because
that is what Win32 says about it; the block passes both through rather than
inventing plausible numbers, and `state` is the field that explains them.

**The block a tool returns is a snapshot, `AppState::window`** (§ "Threading"),
which is why `get_scene` can carry it without a window handle and why the
minimized check in `screenshot` is headless. `monitors` is not part of that
snapshot: the four layout tools add it to the block, read from the window at the
moment the tool runs, which is why `get_scene` does not carry it.

**The block is the window's *current* geometry.** What a layout document's
`window` section carries is the rectangle the window restores to, which is a
different number for a maximized window and the same one for a normal window
(§ "`get_window_layout`").

### The editing family

The tools that give a node a new version or move its cursor, plus the read
that lists the versions and the two that write a file of the node,
`save_reconstruction` and `save_point_patch`. What they share is
stated once here rather than under each tool.

**Each one is a single `AppState` call**, for example `delete_point`,
`delete_image`, `start_resect_image`, `start_bundle_adjust`, `retriangulate_point`,
`undo` and `save_node_as`.
It is the
same call the menu, the panel or the keyboard makes. So an agent's edit is a
version in the same history, with the same label, drawn on the same Edit History
rows, undone by the same Undo; the actor column is the only thing that differs,
and it differs because the drain moved the Action Log's actor for the batch
(§ "Threading"). A human can undo an agent's edit and an agent can undo a
human's. Neither is special-cased anywhere.

**Every edit answers with the version it pushed:**

```jsonc
{ "reconstruction_label": "seoul_bull",
  "serial": "v7",                       // the version this edit made
  "cursor": "v7",                       // and it is what the node now shows
  "label": "Deleted point 1207 in seoul_bull",
  "dirty": true,                        // the cursor is off the version on disk
  "report": "Deleted point 1207 in seoul_bull (v6 → v7)",
  "changed": true }                     // whether the reconstruction changed
```

**`changed` is whether the call moved the history**, except for a run of
`refine_all_normals`, `expand_all_track_views`, `prune_covered_observations`,
`resect_camera_image`, `convert_to_patch_surfaces`, `drop_patch_surfaces`,
`drop_colour_model`, `fill_surface_gaps`, `build_patch_cover`, `calibrate_colour_model` or
`calibrate_uncalibrated_images`. It is read off the cursor
before and after the call, or, for an edit that runs on a worker, off whether
the run pushed a version. An edit that was allowed to run and found nothing to
do pushes no version and answers `changed: false`, with `serial` and `cursor`
the version the node still stands at and `report` the edit's own no-effect
sentence, so an agent tells the two cases apart without comparing serials
across calls ([bench.md](bench.md) § "The wire"). Those eleven tools run an op
([../ops.md](../ops.md)), and every run of an op that finishes pushes a version, so
that one `undo` takes back one call. For them `changed` is whether that version has
another reconstruction than the one before it: a run that found nothing to do
answers `changed: false`, with `serial` and `cursor` the version it made. Where
the node had pending edits, such a run makes a version with them merged and answers
`changed: true`, and `report` and `label` end in `; pending edits merged`. Their
reply also has `values`, what the run measured
(§ "`prune_covered_observations`"). The cursor moves below
(`undo`, `redo`, `jump_to_version`) answer without it.

**`report` is the sentence the edit recorded**, and it is where each family's own
numbers are: the commit's account of the track it wrote, the
resection's inlier count and rotation, the adjustment's residual before and
after. Those numbers exist in exactly one place, the Action Log entry the
`AppState` method wrote, in the words the human is reading off the panel, and
the reply carries that text rather than a second rendering of the same report
that could come to disagree with it. `label` is the version's own label. For many
edits it is that sentence without the `(v6 → v7)` the entry appends; for the others,
the runs of ops among them, it can be shorter
([../ops.md](../ops.md#the-surfaces)).

**A refusal pushes no version**, answers as a domain error in the state's own
words, and leaves the Action Log one failed row. Which of the two writes that
row depends on who worded the refusal: most `AppState` edits return theirs, and
the drain records `{tool} failed: {message}`; the resection, the
adjustment and the camera move record their own (`Resect image of seoul_bull
refused: …`, `Bundle adjust of seoul_bull refused: …`, `Cannot move IMG_0004
(seoul_bull): …`), because the vocabulary of that refusal belongs to the
operation and not to the tool that asked for it. The
drain writes its row only when the application recorded no failure of its own,
so one refusal is one entry either way (§ "Threading").

**A bulk edit renumbers.** `delete_camera_image` moves every image index at or
past the deleted one, and with them the bench's observations, so an observation
position read from `get_bench_track` before it may name another observation
after it ([bench.md](bench.md) § "One history for the pair"); `sort_camera_images_by_name` gives
every image the index its name gives it, the bench's observations following
each in its place; it, the resection, the adjustment and every cursor move
renumber points. An agent holding an index it
read before such a call is holding a statement about something else, and should
re-read rather than reuse. A qualified `pt3d_<hash>_<index>` id survives, which
is what it is for. `build_patch_cover` replaces every point, so neither an index nor an
id read before it names a point of the version it makes.

**Point edits close up at the next whole new base.** A point edit
(`delete_point`, `delete_points`, `retriangulate_point`, `commit_bench_track`)
keeps every other index where it was by leaving the gone point's slot open. Every edit that gives
the node a whole new base, and a `save_reconstruction` that is not a minimal
copy, first folds those pending point edits into the value: a deleted point's
slot closes up and every point after it moves down, a replaced point goes back
to the base slot it replaced, and a point new to the base follows the last
surviving base point ([document-model.md](document-model.md) § "Two kinds of
edit"). The fold moves no image index. So `move_camera_image`, `switch_camera_model`,
`add_camera_image_to_tracks`, `add_camera_images`, `retriangulate_all_points`, `refit_all_points`,
`refine_all_normals`, `fill_surface_gaps`, `expand_all_track_views`,
`convert_to_embedded_patches`,
`convert_to_patch_surfaces`, `drop_patch_surfaces`, `calibrate_colour_model`,
`calibrate_uncalibrated_images`, `drop_colour_model`,
`bake_reconstruction_transform` and
`scale_reconstruction_to_median_measurement`, which move no
index of their own, renumber points whenever a point edit is pending, and
renumber nothing otherwise. `move_camera_image` and `switch_camera_model` are
with the renumbering edits in what the drain forgets afterwards either way: the
panels' cached geometry and lens curves. The proposal form of
`switch_camera_model` runs in the background, and the frame its version lands
in forgets them.

**A camera the human is holding is committed first.** An edit arriving on a node
somebody is placing a camera on with the Move Camera lock ends that lock before
it lands, as a commit when the camera has been moved and silently otherwise
([edits/move-camera.md](edits/move-camera.md)). The lock is viewport state, so
the step is the drain's rather than any tool's (§ "Threading"), and it holds for
every edit in this family rather than for `move_camera_image` alone.
`propose_camera_model` ends a held lock the same way, since the panel's
*Switch Model…* does.

**A camera model proposal open on the node is applied first.** An edit tool
naming a node with a proposal open (§ "`propose_camera_model` /
`cancel_camera_model_proposal`") applies the proposal by the implicit rule
before it runs, as the window does when the human steps away from the node,
and drops it instead where its fit was refused. The tools that count are every
one of this family that gives the node a version, the two reframes
(`set_reconstruction_transform`, `set_reconstruction_transform_from_patch`),
`create_track_at_pixel`,
`find_nearby_tracks`, `commit_bench_track` and `close_reconstruction`; the
cursor moves drop the proposal instead (§ "`undo` / `redo` /
`jump_to_version`"). The Apply runs as the `Switch camera model` background
task on a node whose observations carry a pixel, so the tool that set it off
then meets a busy node and is refused with the busy sentence; the agent waits
for the task as for any other and calls again. An agent that wants the direct
switch alone cancels the proposal first.

### `get_reconstruction_history`

The Edit History panel's reading of the same list, as JSON: the whole of what
the node has been, in order.

```jsonc
// get_reconstruction_history { "reconstruction_label": "seoul_bull" }
{
  "reconstruction_label": "seoul_bull",
  "path": "C:/work/seoul_bull.sfmr",   // null for a node that came from no file
  "cursor": "v7",                       // the version the viewer is showing
  "disk_serial": "v0",                  // the version its file holds; null with no file
  "dirty": true,                        // cursor ≠ disk_serial
  "can_undo": true,
  "can_redo": false,
  "versions": [
    { "serial": "v0", "label": "Opened seoul_bull from C:/work/seoul_bull.sfmr",
      "at": "2026-09-09T11:02:14.880-07:00",
      "held": true, "is_cursor": false, "is_on_disk": true },
    { "serial": "v6", "label": "Created point in images/IMG_0042.jpg (seoul_bull), radius 7.5 px",
      "at": "2026-09-09T11:07:41.020-07:00",
      "held": true, "is_cursor": false, "is_on_disk": false },
    { "serial": "v7", "label": "Deleted point 1207 in seoul_bull",
      "at": "2026-09-09T11:08:02.117-07:00",
      "held": true, "is_cursor": true, "is_on_disk": false }
  ]
}
```

**`held` is whether the version's value is still there.** The history's memory
budget releases the value of a version the cursor is not on
([document-model.md](document-model.md) § "The history budget"); the row keeps its
place, its label and its map, and what happened there is still known, but the
cursor can no longer go to it, so `jump_to_version` refuses a destination, or a
version on the way to one, whose `held` is false. The panel draws such a row
disabled and says the same thing in a tooltip.

**`at` is the format the Action Log's own rows use**, RFC 3339 to the
millisecond in the zone the panel formats in, because a version is read next
to the entries around it, and the two timestamps should be comparable without
arithmetic.

**`disk_serial` is `null` for a node that came from no file**, along with
`is_on_disk: false` on every row: no file holds any of its versions, and
`path` beside it says so. The viewer makes no such node itself, since demo
data is opened from the `demo.sfmr` its load writes
([background-tasks.md](background-tasks.md) § "Loading demo data"), so its
first version is on disk as an opened file's is. A node with no file is not
`dirty` until something is done to it ([saving.md](saving.md)), and a
`save_reconstruction` on it needs a path.

### `undo` / `redo` / `jump_to_version`

```jsonc
// undo             { "reconstruction_label": "seoul_bull" }
// redo             { "reconstruction_label": "seoul_bull" }
// jump_to_version  { "reconstruction_label": "seoul_bull", "serial": "v6" }
{ "reconstruction_label": "seoul_bull", "cursor": "v6", "serial": "v6",
  "label": "Created point in images/IMG_0042.jpg (seoul_bull), radius 7.5 px",
  "dirty": true }
```

`AppState::undo`, `redo` and `jump_to_version`, which is the whole of it: the
selection follows the maps, the panels' caches are dropped, and the entry names
the version and the two serials. There is no `report`, because a cursor move
made no version to report on; the reply names the one it landed on.

The ends are refusals in the state's own words: *"Nothing to undo in
`seoul_bull`."*, *"Nothing to redo in `seoul_bull`."*, *"`v6` is already what
`seoul_bull` shows."*, and for a jump past a released value *"Cannot go to `v2`:
its value, or one on the way to it, was released to keep `seoul_bull` inside the
history budget."* A node with an operation running or waiting on it refuses all
three with the sentence every other edit of it gets (*"`seoul_bull` is busy:
Bundle adjust is still running."*, or *"… is waiting to run."*). A camera model proposal open on the node is dropped by a
move the gate lets through, with a `View` row saying so, since it was fitted to
the camera of the version the cursor leaves. The three share one gate and one walk
(`AppState::move_cursor` in
[state/edits.rs](../../crates/sfm-explorer/src/state/edits.rs)), so these are
the same sentences the Edit menu and the Edit History panel log; the wire's
failed row wraps them as `undo failed: …`, as it does any refusal the state did
not log itself.

A serial the node never minted is the one refusal that is the wire's own. It is
refused here, before the state is asked, because the wire receives a string the
state never sees: the reply quotes it as it arrived and names
`get_reconstruction_history`, which lists the spellings the tool takes.

**A camera view follows the version.** A cursor move can change the pose of the
very camera the viewport is looking through, so a move that landed re-snaps
camera view onto the restored pose, exactly as the Edit menu's own Undo and Redo
do ([edits/move-camera.md](edits/move-camera.md) § "Undo"): the photograph goes
back with the pose rather than staying where a hand left it. The step is taken
where the GUI thread applies the command, the viewport being `Viewer3D`'s and
not the state's, and only where the move succeeded: a refusal landed on no
version, and snapping then would take a free-look offset away from the human for
nothing. A camera held in hand suppresses it, as it does in the window.

`jump_to_version` is on the surface because the Edit History panel offers it to
a human and an agent's reach into the history should match theirs. It is not
`undo` repeated: the move is one action and one entry, and it is refused whole
where any version it would pass through has been released.

### `save_reconstruction`

```jsonc
// save_reconstruction { "reconstruction_label": "seoul_bull" }
// save_reconstruction { "reconstruction_label": "seoul_bull",
//                       "path": "C:/work/seoul_bull_edited.sfmr" }
{ "reconstruction_label": "seoul_bull_edited",   // read this back: a save-as renames
  "path": "C:/work/seoul_bull_edited.sfmr",
  "serial": "v7" }                               // the version the file now holds

// save_reconstruction { "reconstruction_label": "seoul_bull",
//                       "path": "D:/published/seoul_bull.sfmr", "minimal": true }
{ "reconstruction_label": "seoul_bull",          // the node is not re-pointed
  "path": "D:/published/seoul_bull.sfmr",      // the copy
  "serial": "v7",                                // the version at the cursor
  "minimal": true }

// save_reconstruction { "reconstruction_label": "seoul_bull",
//                       "path": "D:/ws/ground_truth.sfmr", "minimal": true,
//                       "workspace_path": "." }        // recorded, not measured
```

With no path it is `AppState::save_node`, which writes over the file the node
came from and refuses a node that came from none: *"`{label}` came from no
file — use Save As to choose one."* Demo data has a file, its `demo.sfmr` in
the temporary workspace its load wrote, so Save writes over that. With a path it is `AppState::save_node_as`, which
writes there and **re-points the node at it**, taking that file's stem as the
node's label. So the reply's `reconstruction_label` is what the next call must
use, exactly as `open_reconstruction`'s returned label is.

No dialog is involved on either side. The path-taking half has always been the
`AppState` method; the file chooser belongs to the menu that calls it
([saving.md](saving.md)), and this surface opens no dialog on an agent's behalf:
a modal dialog would stop the GUI thread pumping, so every queued tool call
would time out against it.

`serial` is the version that reached the disk, which the history now calls
clean. A save with an overlay materialises first, and that materialisation is a
version like any other, so the serial in the reply can be one the call itself
made ([saving.md](saving.md) § "Materialise on save").

With `minimal: true` it is `AppState::save_minimal_copy`, File > Save As
Minimal: a copy without thumbnails, patch bitmaps or an absolute workspace
path, the file `sfm xform --minimal` writes
([saving.md](saving.md) § "Save As Minimal"). The node is **not** re-pointed
and **not** marked clean, so the reply's `path` is the copy's and its `serial`
is the version at the cursor. It needs a path, refusing without one with *"A
minimal copy is written to a path of its own; pass path with minimal: true."*,
and refuses the node's own file. `minimal` is an argument rather than a tool of
its own because it is the same write with a different definition of what is
written, as `save(minimal=True)` is in the binding.

`workspace_path` records that string as the file's `workspace.relative_path`, in
place of the path measured from the directory the file is written to. It is the
path a reader will walk from the file's own directory, so `"."` is a file that
sits inside its workspace, and it is taken as written, with `\` turned into `/`
because the field is POSIX. It works with `minimal` and without it, and **it
needs a `path`**, the same rule `minimal` has, refusing without one with *"A
workspace path only means something for a file written elsewhere; pass path with
workspace_path."* The reason is that a save of the node's own file leaves the
file where it already is, so the measured path is the right one by construction;
an override only says something about a copy written somewhere else. Stating one
on a plain save writes a version carrying the stated metadata, since the metadata
is inside the content hash ([saving.md](saving.md) § "Materialise on save").

### `save_point_patch`

```jsonc
// save_point_patch { "reconstruction_label": "seoul_bull", "point": 275,
//                    "path": "C:/work/seoul_bull-point275.sfmr-patch.json" }
{ "reconstruction_label": "seoul_bull",
  "point": 275,                                   // its index in that version
  "path": "C:/work/seoul_bull-point275.sfmr-patch.json",
  "serial": "v7" }                                // the version it was written from
```

`AppState::save_point_patch`, what the 3D view's and Image Detail's
*Save Patch...* entry calls once its dialog has named a path
([saving.md](saving.md) § "Save Patch"): the point, by index or by
`pt3d_` id as every point argument takes it, written as a patch file
([formats/sfmr-patch-file-format.md](../formats/sfmr-patch-file-format.md))
through `sfmtool_core::bench::save_point_patch`, which reads the version's
point with `track_of_point` and writes it with the bench's `save_patch`, from
the version at the cursor, the committed reconstruction the 3D view draws,
never from a track on the bench. The node is left as it was: no
version, no dirty mark, no re-pointing. A file already at the path is
replaced, which is why the tool is of the `Save` kind. The success row is
the menu's own, *"Saved point 275 of seoul_bull at v7 as a patch file to
…"*, and a refusal is the menu's sentence, *"Cannot save point 2 of
seoul_bull: Point 2 has no patch: its patch frame is zero."*, recorded as a
failed `File` row by the drain. It is refused for a point the version does
not hold, a reconstruction with no patch frames or no inline keypoints, a
point whose patch frame is zero, a point observed in an image with no pose,
and a path that cannot be written. `path` is required: the surface opens no
dialog (§ "Non-goals").

### `delete_point` / `delete_points` / `delete_camera_image`

```jsonc
// delete_point        { "reconstruction_label": "seoul_bull", "point": 1207 }
// delete_point        { "reconstruction_label": "seoul_bull", "point": "pt3d_a1b2c3d4_1207" }
// delete_points       { "reconstruction_label": "seoul_bull", "points": [1207, 88, 3410] }
// delete_camera_image { "reconstruction_label": "seoul_bull", "camera_image": 3 }
// delete_camera_image { "reconstruction_label": "seoul_bull",
//                       "camera_image": "images/IMG_0042.jpg" }
```

The two edits the document model was built on
([document-model.md](document-model.md) § "Two kinds of edit"): a **point edit**,
which leaves every other index where it was, and a **bulk edit**, which produces
a whole new base. Deleting the only image is refused: it would leave nothing.
A vertex of an edge annotation in the deleted image, stored or on the bench, moves to
another image that sees the same place, or is dropped
([measurement-endpoint.md § "Moving an edge's vertex to another image"](../core/reconstruction/measurement-endpoint.md#moving-an-edges-vertex-to-another-image)),
and the reply's log text says how many moved and how many were dropped. An endpoint
of a distance moves the same way
([measurement-endpoint.md § "Moving a distance's endpoint to another image"](../core/reconstruction/measurement-endpoint.md#moving-a-distances-endpoint-to-another-image)).
Where there is no such image a stored distance is dropped whole, and an item on the
bench has that endpoint cleared.

**A point and a reconstruction named in one call have to agree.** A bare index
is a coordinate in the reconstruction the call named, not in the selected one; a
qualified `pt3d_<hash>_<index>` id that resolves to a different node is refused
naming both. The resolution is `goto_point`'s, the same one `get_point` and the
Go to Point dialog use, so an id means the same thing wherever it is sent.

**`delete_points` is many point deletes as one version**, which one undo
reverses. It is `AppState::delete_points`, the call `delete_point` makes with a
one-element list ([document-model.md](document-model.md) § "Two kinds of
edit"), so the reply has `delete_point`'s shape. `points` are bare indexes into the
reconstruction the call names; they need not be sorted, and an index named twice
counts once. Every index is checked before any is deleted, so a list naming a
point that is out of range or already deleted is refused whole, as is an empty
list. The label names the point when the list holds one (`Deleted point 1207 in
seoul_bull`) and counts them otherwise (`Deleted 3 points in seoul_bull`). It is
how an agent cleans a reconstruction, and how a test makes a large delete
without a pointer.

### `move_camera_image`

One camera image put at a pose, as one version of its reconstruction. It is the
same `AppState::move_camera` a human reaches through the Move Camera lock
([edits/move-camera.md](edits/move-camera.md)): the same label, the same Action
Log line, the same undo, with the pose sent rather than steered.

```jsonc
// { "reconstruction_label": "seoul_bull", "camera_image": 3,
//   "world_from_camera": { "rotation_wxyz": [0.71, 0, 0.71, 0],
//                          "translation": [1.5, -0.2, 0.9] } }
{
  "reconstruction_label": "seoul_bull",
  "serial": "v8",
  "cursor": "v8",
  "label": "Moved camera IMG_0004.jpg (seoul_bull): 3.20 deg, 0.140 scene units",
  "dirty": true,
  "report": "Moved camera IMG_0004.jpg (seoul_bull): 3.20 deg, 0.140 scene units, 214 points re-solved, residual 1.9 → 0.8 px (v7 → v8)",
  "changed": true
}
```

**The pose is world-from-camera in the reconstruction's own frame.** The
rotation, `rotation_wxyz`, carries camera axes onto world axes, so it is the
conjugate of the world-to-camera `quaternion_wxyz` `get_camera_image` reports,
in the same −Z-forward, +Y-up camera frame. The translation *is* the camera
centre, which is the `center` field `get_camera_image` reports, so an agent
reads a pose, adjusts the centre, and sends it back with the conjugated
quaternion. The rotation is normalised on arrival. Where the camera then stands is read back with
`get_camera_image` rather than restated here, so the reply is the version this
edit pushed, like every other edit's.

The tracks that image observes are re-triangulated around the new pose where two
or more pixels still see them; a bearing only it sees turns with it, and
everything else keeps its position. The image set does not move and no point
is renumbered unless a point edit is pending (§ "The editing family"), but the
geometry a panel cached is a statement about a value the
node no longer holds, so the drain drops those caches as it does after a bulk
edit.

**The lock is not on the wire.** An agent has no viewport to steer, and the pose
is the whole input; there is nothing for a lock to add. What the wire owes a
lock a *human* is holding is to end it before an edit lands on that node,
committing it when it has been moved exactly as `,` / `.` or a double-click on
another frustum would, because an edit landing underneath one would leave the
reviewer holding a camera whose stored pose had moved beneath them. That is the
whole editing family's rule and not this tool's: it happens where the GUI thread
applies the command (§ "Threading"), the lock being the viewport's rather than
the state's.

The refusals are the tool's own (no such reconstruction, no such camera image)
and the core function's (the image carries no pose, the pose is not finite),
the latter worded by the state and recorded once.

### `resect_camera_image` / `bundle_adjust`

The two bulk edits.

```jsonc
// resect_camera_image { "reconstruction_label": "seoul_bull",
//                                "camera_image": "images/IMG_0042.jpg" }
// bundle_adjust { "reconstruction_label": "seoul_bull", "release_focal": true }
// bundle_adjust { "reconstruction_label": "kerry_park", "release_focal": true,
//                 "release_distortion": true }
// bundle_adjust { "reconstruction_label": "kerry_park", "release_focal": true,
//                 "release_distortion": true,
//                 "cameras": [{ "camera_intrinsics_index": 1, "release_focal": false,
//                               "release_distortion": false }] }
// bundle_adjust { "reconstruction_label": "seoul_bull", "release_principal_point": true }
// bundle_adjust { "reconstruction_label": "dino_dog_toy", "release_image_focal": true,
//                 "release_image_principal_point": true }
// bundle_adjust { "reconstruction_label": "dino_dog_toy", "release_image_principal_point": true,
//                 "image_prior": { "fixed": { "principal_point": 0.013 } } }
// bundle_adjust { "reconstruction_label": "dino_dog_toy", "release_image_radial_bspline": true,
//                 "release_image_rolling_shutter": true, "rolling_shutter_scanlines": "UNKNOWN" }
// bundle_adjust { "reconstruction_label": "seoul_bull", "free_points_cross": false }
// bundle_adjust { "reconstruction_label": "dino_dog_toy", "release_focal": true,
//                 "decision_steps": true }
```

`resect_camera_image` is the resection landed as the node's next
version ([edits/resect-image.md](edits/resect-image.md)). On a camera image
with no pose it gives the image one, and its report says `registered` in place
of the rotation and the translation. The image set does
not move, so image indexes and the selections keyed by them still mean what they
meant; the points the image observes are re-triangulated, so point indexes do
not. A refused *estimate* pushes no version.

**It runs on a worker thread**, as the op `resect_image` at its defaults
([../ops.md](../ops.md)), and replies as the tools of the other ops do: with the version,
`changed`, the report and `values`, the op's `ResectImageReport`, when the run finishes
within 200 ms, and with a `running: true` handle otherwise, which names the task's queue
and has `waiting: true` while the task waits in it. `get_op_values` reads the values
of a run that was still going. `cancel_background_tasks` stops it.

**It reads the workspace's cluster patches.** The correspondences are the
reconstruction's tracks and the clusters of the cluster patches of its images
([index-files.md](index-files.md)), as they are for the image menu's
`Resect Image`, and the tool is that entry's step. With none, the run builds them, after
the `.sift` files and the SIFT index where those are missing, which writes files in the
workspace and can take minutes. `get_background_tasks` shows which it is building as the
task's phase. A run that has something to build when it is started is in the slow queue,
and any other in the fast one ([background-tasks.md](background-tasks.md) § "Two
queues"). A cancelled run pushes no version and keeps the files it finished. A run that
cannot get the cluster patches fails with the reason, such as that no image has a `.sift`
file and none could be built. The image menu itself is not on
the wire: its four entries are the tools `resect_camera_image`,
`add_camera_image_to_tracks`, `move_camera_image` and `delete_camera_image`.

`bundle_adjust` is the node's own solver run over the value on screen
([edits/bundle-adjust.md](edits/bundle-adjust.md)), with the decisions the
dialog collects, camera by camera: whether each camera's focal is released,
whether its lens distortion (`k1` on `SIMPLE_RADIAL_FISHEYE`, the spline on
`SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE`) is released with it, and whether its
principal point is released, which any model can do with or without its focal,
whether each of its images' focal and principal point are released, and, on an
`SFMTOOL_PINHOLE` camera, whether each of its images' radial correction and
rolling-shutter rates are, with the scanlines the rates are solved on.
`release_focal`, `release_distortion`, `release_principal_point`,
`release_image_focal`, `release_image_principal_point`,
`release_image_radial_bspline` and `release_image_rolling_shutter` are the
defaults every camera of the node's image set takes, each `false` when left
out, and `rolling_shutter_scanlines` the scanlines every camera's rates are
solved on; `cameras` overrides them: a list of `{ camera_intrinsics_index,
release_focal?, release_distortion?, release_principal_point?,
release_image_focal?, release_image_principal_point?,
release_image_radial_bspline?, release_image_rolling_shutter?,
rolling_shutter_scanlines? }`, one entry per camera that differs, each naming
its camera by the index `get_camera_intrinsics` and `get_camera_image` report,
and a field it leaves out taking the call's default. A camera with none of the
seven releases is held. A per-image release left out is `false` even on a
camera that already varies that parameter, where the dialog opens the box
ticked ([edits/bundle-adjust.md](edits/bundle-adjust.md) § "The dialog"): a
call says the same thing whatever the reconstruction it runs on varies, as an
omitted `decision_steps` does, so a caller that wants the second solve to keep
solving what the first turned on names those releases again.

A per-image release solves each image's focal scale or principal-point offset,
the dialog's **Release focal length per image** and **Release principal point
per image**, held toward the mean of the camera's images by a prior, and moves
the camera's value to that mean, the focal's the geometric mean
([../core/geometry/bundle-adjustment.md](../core/geometry/bundle-adjustment.md)
§ "The per-image release"); with the shared release of the same kind beside it,
it is the same release. A per-image focal is refused on the models a shared
focal is, and stands for the focal a distortion needs. `image_prior` sets the
prior's widths, an object of `loose`, `floor` and `fixed`, each an object of
`focal` (of the log focal scale `ln(1 + focal)`, read as a fraction) and
`principal_point` (a fraction of the image's short side), each a positive
number, a left-out one at its default: `loose` is the first round's widths and the most a derived width may be (0.1 each), `floor`
the least (0.001 each), and `fixed`, given, the widths every round runs under,
derived from nothing. Omitted or `null`, each camera's widths are derived from
the solve. Each of the three also takes `radial_bspline` (in units of the
radius over the focal) and `rolling_shutter` (in radians per short side of
readout), 0.01 loose and 0.0001 floor by default. An unknown key at either
level, or a width that is not a positive number, is refused at the parse.

`release_image_radial_bspline` and `release_image_rolling_shutter` are the
dialog's **Release radial distortion per image** and **Release rolling shutter
per image**: each image's radial correction, two coefficients added to the
camera's spline for that image, and its rolling-shutter rates, held toward the
mean of the camera's images. That mean is held through each round, and the
radial correction's is then moved into the camera's spline
([../core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)).
Each is the core function's refusal, naming the camera, on a model other than
`SFMTOOL_PINHOLE`, and the radial correction also on an `SFMTOOL_PINHOLE` whose
spline domain end is not positive and finite. `rolling_shutter_scanlines` is
the dialog's **Scanlines** choice: `"ROWS"`, `"COLUMNS"` or `"UNKNOWN"`, any
other value refused at the parse. Omitted, call-wide and in the camera's entry,
it is the camera's stored setting, or `"UNKNOWN"` where the camera stores none:
an absent setting means the scanlines are not known, and none is assumed.
`"UNKNOWN"` solves the adjustment once with each setting, side by side, stops
the trailing solve once it cannot catch up, and keeps the lower cost, so it
takes up to twice as long. The setting the rates were solved on is
written into the camera. It is ignored for a camera that does not release its
rates. The report adds each such camera's scanlines, `, rolling shutter on
rows`, and under `"UNKNOWN"` both costs, `, rolling shutter on rows chosen:
cost 49350.0 with rows, 52349.0 with columns over 24931 observations, both
solves run to the end`, or, where the trailing solve was stopped, where and the
two costs there, `, rolling shutter on rows chosen: columns stopped at round
1, iteration 12: cost 16552.7 with rows, 17506.1 with columns (gap 953.4 over
24918 observations)`
([edits/bundle-adjust.md](edits/bundle-adjust.md) § "The Action Log").

An entry naming a camera the node does not have, or one camera
twice, is refused before anything starts, and a camera no posed image uses is
not in the solve, so what it is given is ignored. `free_points_cross` is the
dialog's crossing checkbox: by default every free point is solved in inverse
depth and stored as a position or a direction by the storage decision at the end
of the solve, and `false` keeps each point in the representation it has.
`decision_steps` is the dialog's **Set aside observations and points that do
not fit**: `false`, the default, as the dialog opens on a node not yet
adjusted, runs one solve over every
observation, close to least squares; `true` runs the adjustment in passes at their
defaults, which between solves set aside the observations and the points that
do not fit at the noise level the residuals measure, take back those that fit
again and re-pose a stuck image
([edits/bundle-adjust.md](edits/bundle-adjust.md) § "Mechanism"). `true` is for
cameras already close to right and some bad observations, since where cameras
are misplaced the observations that show it are set aside as bad
([edits/bundle-adjust.md](edits/bundle-adjust.md) § "The dialog"). An omitted
`decision_steps` is `false`, not the setting the dialog last ran on the node,
so a call says the same thing whatever was run before it; a run from the wire
is remembered for the dialog all the same. The tool takes no `schedule`: the
adjustment runs no trim schedule, and a call that names one is refused by
name, as any unknown argument is (§ "Errors"), rather than run without it.
The report adds the passes' clause, `, settled after 3 passes at a noise
level of 0.142 px: 37 observations set aside, 4 points set aside, 1 image
stuck (IMG_0042.jpg)`, or `, one solve over every observation at a noise
level of 0.142 px` ([edits/bundle-adjust.md](edits/bundle-adjust.md) § "The
Action Log"). Everything else is the core function's defaults. A
spline camera's coefficient
count and domain end are not the adjustment's: they are a refit of that camera,
`switch_camera_model` (below), made before the adjustment that refines the
coefficients.

It needs inline keypoints and a posed image, and says which is missing when it
refuses. Each camera's release is checked against its own model, and a release
it cannot take is the core function's refusal naming the camera: a focal on a
model whose focal the adjustment cannot solve, a distortion on a model with
none of the three kinds, and a distortion without the same camera's focal. So a
rig that mixes an `OPENCV_FISHEYE` camera with spline cameras is adjusted with
the defaults on and a `cameras` entry holding the `OPENCV_FISHEYE`. The
version's label says what each camera released, in the order focal, principal
point, lens distortion -- `, focal, principal point and lens distortion
released` when every camera released the same, ` on every camera` added over
several, and `, camera 0 focal and lens distortion released, camera 1 held`
when they differ. The report's focal clause names each released camera's focal
before and after, its principal-point clause each released camera's principal
point before and after, `, principal point (1020.0, 768.0) → (1013.1, 787.2)`,
and its free-point clause what the storage decision did,
`, free points decided at 0.412 px: 3 to finite, 25 to directions`. The label
names the parts released per image, `, focal and principal point released per
image`, and the report each such camera's prior, `, per-image widths focal
0.42 %, principal point 1.31 % of the short side (20.1 px), derived, 2 images
beyond two widths`.

Every run answers with `passes` beside the version and the report: whether
the decision steps ran, how the passes ended, how many ran, the noise level
at the state written back, and every item of the four lists the entry's
breakdown shows up to 50 of:

```jsonc
"passes": {
  "decision_steps": true,
  "end": "settled",                    // or "pass_limit"
  "passes": 3,
  "sigma_px": 0.142,                   // null where none was measured
  "set_aside_observations": [          // in the input's track order
    { "image_index": 3, "point_index": 17 },
    { "image_index": 5, "point_index": 12 }
  ],
  "set_aside_points": [12, 40],
  "stuck_images": [41],
  "unconstrained_images": [0]
}
```

The version pushed holds every one of them: a set-aside observation stays in
its track and a set-aside point is kept, so each index is the one `get_point`,
`select_point` and `delete_points` take after the call.

A run in which some camera released a per-image parameter answers with
`image_adjustments` beside the version and the report, one row per such camera,
and carries no such field otherwise:

```jsonc
"image_adjustments": [
  {
    "camera_intrinsics_index": 0,
    "release_image_focal": true,
    "release_image_principal_point": true,
    "release_image_radial_bspline": true,
    "release_image_rolling_shutter": true,
    "rolling_shutter_scanlines": "ROWS",       // the setting the rates were solved on; null without them
    "scanlines_race": {                        // under UNKNOWN; null where it was given or stored
      "rows_cost": 49350.0, "columns_cost": 52349.0, // in units of sigma_px squared
      "observations": 24931, "sigma_px": 0.146,
      "stopped_early": false,                  // true where the trailing solve was stopped
      "stop": null                             // or where it was stopped, below
    },
    "images": 85,                              // its posed images
    "focal_mean": 0.0, "focal_std": 0.0122,    // ln(1 + focal), read as fractions
    "principal_point_mean_px": [0.0, 0.0],     // the offsets, pixels
    "principal_point_std_px": [18.2, 18.4],
    "radial_bspline_mean": [0.0, 0.0],         // [e_0, e_1], units of the radius over the focal
    "radial_bspline_std": [0.0011, 0.0019],
    "rolling_shutter_mean": [0.0, 0.0, 0.0],   // [wx, wy, wz], rad per short side of readout
    "rolling_shutter_std": [0.0021, 0.0017, 0.0004],
    "prior": { "focal": 0.0120, "principal_point": 0.0127, // the final round's widths
               "radial_bspline": 0.0015, "rolling_shutter": 0.0020 },
    "prior_derived": true,                     // false under image_prior.fixed
    "spread": { "focal": 0.0120, "principal_point": 0.0127, // before the clamp
                "radial_bspline": 0.0015, "rolling_shutter": 0.0020 },
    "near_prior": [                            // beyond two widths from the mean
      { "image_index": 52, "parameter": "principal_point", "widths": 3.2 }
    ]
  }
]
```

A race whose trailing solve was stopped has `"stopped_early": true` and a
`stop` of the solve stopped, the round and the iteration, each counted from 1,
the gap there, and the winner's cost at the end of its solve; its
`rows_cost` and `columns_cost` are then the two solves' costs at the stop, over
the `observations` both rounds kept, in units of `sigma_px` squared, the mean
of the two round-start noise levels squared
([../core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)
§ "Stopping the trailing solve early"):

```jsonc
"stop": { "stopped": "COLUMNS", "round": 1, "iteration": 12,
          "gap": 953.4,               // units of sigma_px squared
          "winner_cost": 48612.4 }    // the winner's own final round, units of its sigma_n squared
```

The focal's, the principal point's and the radial correction's means are zero
to rounding, since the camera takes them; the rates' mean is held where it
started, zero for a camera whose images had none. The focal's
figures, `focal_mean`, `focal_std`, its width, its spread and a `focal` row's
`widths`, are of the log focal scale `ln(1 + focal)`, the parameter the solve
holds and re-centres, since a focal scale is multiplicative: for small values
it reads as a fraction of the focal, as `focal` does, and the camera's focal is
the geometric mean of its images'. The stored `focal` stays the scale itself.
A width or spread
the solve has none of, for a parameter not released per image or a width not
derived, is `null`, which is how JSON writes the report's `NaN`. A spread at or
beyond the floor or the loose width says the clamp decided the width.

**`bundle_adjust` runs on a worker thread**, so the window stays usable while it
solves and this call answers one of two ways
([background-tasks.md](background-tasks.md)).
An adjustment that finishes within 200 ms replies as any edit does, with the
cursor, the serial and the report, so a small reconstruction sees no difference.
One still running or waiting 200 ms after the call queued it replies with a
handle instead:

```jsonc
{
  "running": true,                          // present and true only in this case
  "waiting": true,                          // present only while it has not started
  "operation": "Bundle adjust",
  "queue": "slow",                          // the queue it runs from
  "reconstruction_label": "dino_dog_toy-embedded",
  "operation_id": 2                         // names this run, for cancel_background_tasks
}
```

`running` is the discriminator, so a reader tests one field. A call started
while the slow queue runs another task waits behind it, and its handle carries
`waiting: true`, absent once the task has started. The window is measured from
when the task was queued rather than from when it started, so a call whose task
waits gets the handle at 200 ms rather than an answer that arrives later. The
threshold is
about when a wait stops feeling immediate rather than about what any
reconstruction costs: under roughly 100 ms a reply reads as instantaneous, and a
second is where a caller starts wondering, so 200 ms answers normally inside the
window where nobody had begun to.

An agent that took a handle asks `get_background_tasks { "operation_id": … }`
how the run is going and, once it is over, what it cost
(§ "get_background_tasks"); the same answer
reaches the Action Log, with the whole operation's cost and the stages it
reported ([operation-progress.md](operation-progress.md)), whichever way the
call answered. `cancel_background_tasks` stops it;
the adjustment polls between rounds, between iterations and inside each
damping-ladder rung, and the bench's
photometric steps poll on either side of their decode and inside their kernels,
and a cancelled one
writes a failed entry, pushes no version, and keeps the breakdown of how far it
got.

**The tools that run on a worker** are the rows of § "The tool surface"'s
table that say so: this one, `open_reconstruction`,
`resect_camera_image`,
`add_camera_image_to_tracks`, `add_camera_images`, `prune_covered_observations`,
`build_patch_cover`,
`retriangulate_all_points`, `refit_all_points`, `refine_all_normals`,
`fill_surface_gaps`, `expand_all_track_views`,
`convert_to_embedded_patches`, `convert_to_patch_surfaces`,
`drop_patch_surfaces`, `calibrate_colour_model`, `calibrate_uncalibrated_images`,
`drop_colour_model`, `clear_inconsistent_colour`, `create_track_at_pixel`,
`find_nearby_tracks`, and the
bench's `fit_bench_track`, `fit_bench_track_normal`, `set_bench_track_stage`,
`search_bench_track_descriptors` and `search_bench_track_geometry`. Each starts
one of the operations of [background-tasks.md § "Two
queues"](background-tasks.md#two-queues), and each answers
through the same two-level reply. Every other edit is synchronous on the GUI
thread, and a reconstruction large enough to take more than the apply timeout
will still time out the call while the work goes on and finishes. An agent that gets a
timeout from one of those should read `get_reconstruction_history` rather than
retry, since the version may well have been pushed.

### `switch_camera_model`

```jsonc
// switch_camera_model { "reconstruction_label": "kerry_park",
//                       "camera_intrinsics_index": 0,
//                       "camera_model": "SFMTOOL_FISHEYE",
//                       "coeff_count": 8 }
// switch_camera_model { "reconstruction_label": "kerry_park",
//                       "camera_intrinsics_index": 0, "coeff_count": 12,
//                       "spline_domain_deg": 108.8 }
// switch_camera_model { "reconstruction_label": "kerry_park", "proposal": true }
```

One camera switched to a model fitted to it, as the node's next version
([edits/switch-camera-model.md](edits/switch-camera-model.md)), by the
reconstruction-level switch
([../core/reconstruction/switch-camera-model.md](../core/reconstruction/switch-camera-model.md)).
Two forms.

**The direct form** is a lens-only switch, the operation `sfm xform
--camera-model` also makes. Poses, points, keypoints and tracks do not move, and
nothing is renumbered unless a point edit is pending (§ "The editing family");
the stored errors of the points the camera's images observe are recomputed. An
agent that wants the camera's tracks moved as well opens a proposal, or follows
the direct switch with `retriangulate_all_points`. It is an edit tool naming the
node, so a proposal open on it is applied first (§ "The editing family"); an
agent that wants the direct switch alone cancels the proposal first.

- `camera_intrinsics_index` names the camera, as `get_camera_intrinsics` takes
  it. Required in this form.
- `camera_model` is the target, case-insensitive. Omitted, it is the camera's own
  model, and for an `SFMTOOL_FISHEYE` or `SFMTOOL_PINHOLE` camera the switch is
  then a **refit of its spline**: fitted over the whole new domain and kept
  monotone.
- `coeff_count` is a spline target's coefficient count. Omitted, it is the
  camera's own count when the target is its own spline model, and 8 otherwise.
- `spline_domain_deg` is where a spline target's domain ends, as an incidence
  angle. Omitted, a refit keeps the camera's own domain end exactly, and a
  change of model puts it at the far image corner. `get_camera_intrinsics`
  reports the outermost keypoint an agent sets it from.
- `theta_fit_deg` is the largest angle the fit samples. Omitted, it is the
  core switch's default; given, even a refit of a spline is fitted over that
  angle alone.
- `drop_per_image_adjustments` lists the per-image parameters the camera drops
  before the fit, by the names `get_camera_intrinsics`' `per_image_adjustments`
  uses (`focal`, `principal_point`, `radial_bspline`, `rolling_shutter`): each
  image's own value is set to zero and their mean folded into the camera, and
  the new model is fitted to the camera that leaves
  ([edits/switch-camera-model.md](edits/switch-camera-model.md) § "Dropping
  per-image parameters"). Omitted, every image keeps its own values. A name
  outside the four, one named twice, and one the camera does not vary are
  refused. A kept radial correction or kept rates the target cannot carry
  refuse the switch, naming them: only an `SFMTOOL_PINHOLE` target carries
  either. Where an `SFMTOOL_PINHOLE` refit moves the spline's domain end, each
  image's radial correction is refitted to the new domain, the way the
  camera's curve is
  ([../core/reconstruction/switch-camera-model.md](../core/reconstruction/switch-camera-model.md)
  § "Refitting the images' radial corrections"), so it need not be dropped.

The reply is an edit's (`cursor`, `serial`, `label`, `report`, `changed`) with a
`fit` object beside it: `camera_intrinsics_index`, `camera_model_before`,
`camera_model_after`, `dropped_per_image_adjustments` (the parameters dropped,
by the same names), `theta_fit_deg`, `theta_fit_source` (`spline_domain` for a
refit), `spline_domain_deg`, `rms_px` and `max_px` (the fitted camera's
distance from the old over the fit), `monotone_constraint` (`active`,
`active_angles`, `range_deg`), `radial_corrections` (`null` unless the switch
refitted the images' radial corrections to a moved domain end; then `rms_px`
and `max_px`, the distance between each image's curve before and after over
the fit's angles, `max_image`, the image the largest belongs to,
`monotone_constrained_images`, and `images`, one `{ "image", "radial_bspline",
"rms_px", "max_px", "monotone_constraint_active" }` per image refitted),
`observations`, the number of the camera's
observations with an error under both models, and beside it
`median_error_before_px` and `median_error_after_px`, the median of those
observations' errors under the old camera and the new. The label reads
`Refit spline of camera 0 of kerry_park: 8 → 12 coefficients, domain 150.2° →
108.8°` for a refit, naming a part it kept as kept, and `Switched camera 0 of
kerry_park from OPENCV_FISHEYE to SFMTOOL_FISHEYE` for a change of model, with
`, dropped per-image principal point` at the end of either for a switch that
dropped. A
camera the node does not have, a count on a model without a spline, and a
domain end the model cannot have are refused naming the camera, and push
nothing. It runs on the GUI thread: a fit takes milliseconds.

**The proposal form**, `proposal: true`, applies the camera model proposal open
on the node, as the panel's Apply does: the switch with the proposal's request,
followed by the retriangulation of every track the camera's images observe, in
one version labelled as the direct switch with `and retriangulated its tracks`
added. It takes none of the fit's arguments, `drop_per_image_adjustments`
among them, which the proposal already states, and refuses them; a `camera_intrinsics_index`, when given, has to be the
proposal's camera. Where the proposal's job already holds that version for the
current generation (its `triangulation.state` is `ready`), it is installed at
once on the GUI thread and the reply is an edit's, with the `fit` object.
Otherwise it runs as the `Switch camera model` background task and
replies as a background edit does (§ "`retriangulate_point` /
`retriangulate_all_points`"): the version, its sentence, which carries the fit's
numbers and the retriangulation's counts, and the same `fit` object the direct
form answers with, read off the switch the task made, when it finishes within
200 ms, and a handle otherwise. On a node whose observations carry no inline
keypoints it is the switch alone, on the GUI thread, and the sentence says why
the tracks were not retriangulated; that reply is the version at once, with the
`fit` object. Refused, leaving the proposal open: no proposal open on the node,
a fit the core refused, a busy node or viewer, and a switch refused because a
`.sift` file cannot be read.

### `propose_camera_model` / `cancel_camera_model_proposal`

```jsonc
// propose_camera_model { "reconstruction_label": "kerry_park",
//                        "camera_intrinsics_index": 0,
//                        "camera_model": "SFMTOOL_FISHEYE" }
{ "reconstruction_label": "kerry_park",
  "proposed": {
    "camera_intrinsics_index": 0, "camera_model": "SFMTOOL_FISHEYE",
    "refit_spline": false,
    "request": { "camera_model": "SFMTOOL_FISHEYE", "coeff_count": 8,
                 "theta_fit_deg": null, "spline_domain_deg": null,
                 "drop_per_image_adjustments": [] },
    "per_image_adjustment_drops": [],
    "generation": 1,
    "camera": { "camera_model": "SFMTOOL_FISHEYE", "width": 480, "height": 480,
                "params": { … } },
    "fit": { "camera_model_before": "OPENCV_FISHEYE",
             "camera_model_after": "SFMTOOL_FISHEYE",
             "theta_fit_deg": 84.5, "theta_fit_source": "trusted_bound",
             "spline_domain_deg": 150.1, "rms_px": 0.130, "radial_rms_px": 0.013,
             "max_px": 0.292,
             "dropped": ["aspect fy/fx 0.9978 dropped (single focal)"],
             "monotone_constraint": { "active": false, "active_angles": 0,
                                      "range_deg": null },
             "radial_corrections": null },
    "fit_report": "rms 0.130 px, radial 0.013 px, max 0.292 px over θ ≤ 84.5°; aspect fy/fx 0.9978 dropped (single focal)",
    "refusal": null,
    "observation_comparison": null,
    "preview_retriangulation": false, "animate": true, "s": 0.0,
    "triangulation": { "state": "off", "generation": 1 } } }

// get_camera_intrinsics { … } after
// propose_camera_model { …, "preview_retriangulation": true } and the job:
"proposed": { …,
  "observation_comparison": {
    "observations": 4210, "unmeasured": 0, "max_theta_deg": 101.2,
    "before": { "median_px": 0.298, "p90_px": 0.61, "max_px": 3.1 },
    "after": { "median_px": 0.301, "p90_px": 0.62, "max_px": 2.95 },
    "changed_over_1px": 12, "trusted_deg": 84.5, "past_trusted": 58,
    "past_trusted_before": { … }, "past_trusted_after": { … } },
  "preview_retriangulation": true, "animate": true, "s": 1.0,
  "triangulation": {
    "state": "ready", "generation": 1, "tracks": 3020, "move": 2950,
    "lose_position": 37,
    "lose_position_by_verdict": [
      { "verdict": 3, "reason": "behind a camera that sees them", "count": 37 } ],
    "kept": 3, "held": 0, "median_shift": 0.0123, "p90_shift": 0.045,
    "lost_points": [
      { "index": 5121, "verdict": 3,
        "reason": "behind a camera that sees it, so at infinity" }, … ] } }

// cancel_camera_model_proposal { "reconstruction_label": "kerry_park" }
{ "reconstruction_label": "kerry_park", "cancelled": true }
```

`propose_camera_model` opens a camera model proposal on one camera, or refits
the one open on it, exactly as the Camera Intrinsics panel's *Switch Model…* and
its controls do ([edits/switch-camera-model.md](edits/switch-camera-model.md)
§ "The proposal"), and selects that camera. It pushes nothing. Every argument
takes the name and the default `switch_camera_model` gives it, so an omitted
`camera_model` is the camera's own, which for a spline camera is the refit of
its spline, and an omitted `coeff_count` is the camera's own count for its own
spline model and 8 otherwise. Unlike the panel's Model list, the call takes a
camera's own polynomial model, and `theta_fit_deg` on a spline camera's own
model; the proposal it opens is the core's answer to that request, and the
panel shows it as it was opened. `drop_per_image_adjustments` ticks the
panel's Drop per image boxes it names, each a parameter the camera varies;
the drops the target requires are made whether it names them or not, so a
camera whose images carry a radial correction or rates opens a fitted proposal
for any target rather than a refused one.

A call whose fit arguments equal the open proposal's keeps it and its
`generation`; any other change refits and advances the generation. An unknown
model, and a `coeff_count` on a model without a spline, open nothing and are
refused. A fit the core refuses still opens a proposal, with `camera` and `fit`
`null` and the core's sentence in `refusal`, and it cannot be applied. The call
is refused on a busy node, on a node with no posed image, and while a proposal
is open on another camera of the same node, the three reasons the panel greys
its entries for. A proposal open on another node is applied first, since
opening this one selects another node. A held Move Camera lock on the node is
ended first (§ "The editing family").

The `proposed` block, which `get_camera_intrinsics` also carries for the
camera, holds what the proposal was fitted from (`request`, `null` where the
default holds, with `drop_per_image_adjustments` the drops the proposal makes,
those asked for and those the target requires), `per_image_adjustment_drops`, the
panel's Drop per image row (one `{ "parameter", "drop", "required",
"refitted" }` per per-image parameter the camera varies, `required` where the
target cannot carry it, so the proposal drops it whatever the call asked, and
`refitted` where the switch keeps it by refitting each image's value to a
moved spline domain end, the radial correction of an `SFMTOOL_PINHOLE` refit
given a new domain end), `refit_spline`
for a spline camera's own model, its
`generation`, the proposed `camera` as `get_camera_intrinsics` spells one, the
`fit` report (`camera_model_before`, `camera_model_after`, `theta_fit_deg` and
`theta_fit_source`, `spline_domain_deg`, `rms_px`, `radial_rms_px`, `max_px`,
`dropped` as sentences, `monotone_constraint`, and `radial_corrections` as
`switch_camera_model`'s `fit` carries it), and `fit_report`, the one
line the panel shows under its controls. It also carries what the proposal's
job has found ([edits/switch-camera-model.md](edits/switch-camera-model.md)
§ "The proposal's job"):

- `observation_comparison`: once the job's switch has returned, the
  reprojection errors of the camera's observations under the current camera
  (`before`) and the proposed one (`after`), each a `median_px`, `p90_px` and
  `max_px`, over one fixed set of `observations` (with `unmeasured`, those one
  model gave no pixel), with `max_theta_deg`, `changed_over_1px`, the current
  camera's `trusted_deg` and the same summaries for the `past_trusted`
  observations beyond it; `{ "refusal": … }` with the switch's sentence where
  it refused (a `.sift` file that cannot be read); `null` before the switch
  returns and for a refused fit.
- `preview_retriangulation` and `animate`, as the call below sets them, and
  `s`, the preview's blend at this frame, 0 at the stored positions and 1 at
  the targets.
- `triangulation`, with the `generation` it describes and a `state`: `off`
  while the preview is not asked for; `pending` while the job has no answer for
  the current generation; `refused` with `refusal`, `retriangulate_points`'
  sentence on a node whose observations carry no pixel, or the switch's or the
  retriangulation's; and `ready` with the counts the 3D view's banner shows:
  the proposal's `tracks`, how many `move`, how many `lose_position` and
  `lose_position_by_verdict` (the verdict's wire code, its reason in the
  banner's words and the count, largest first), how many are `kept` for too few
  usable rays and `held`, `median_shift` and `p90_shift` (the distance a finite
  point that moves travels, in the reconstruction's units, `null` where none
  moves), and `lost_points`, each point that loses its position by `index`
  with its `verdict` code and `reason`, `PointVerdict::label`, so an agent can
  select one and screenshot it.

`propose_camera_model` also takes `preview_retriangulation` (tick or clear the
panel's Preview retriangulation) and `animate`; either omitted is left as it
is, and a call that changes only these keeps the generation, so it neither
refits nor solves again. The call replies before the job has run, so its
`triangulation` is usually `pending`: an agent waits by polling
`get_camera_intrinsics` until the state is `ready` and the block's
`generation` is the one the call returned. The 200 ms-or-handle reply of the
background edits is not used, since that handle names a background task and
this job is not one. `animate` defaults to true. With `animate: false`, `s` is
set to its goal at once instead of being stepped: to 1 when the preview is
ticked and to 0 when it is cleared, already in the reply of the call that
ticks or clears it. Before the job has an answer there is
nothing to set it toward, so `s` takes 1 in the frame the answer lands, and a
new answer replaces the targets at once rather than running back first, so the
next screenshot after the state reads `ready` shows the end state.

`cancel_camera_model_proposal` drops the proposal open on the node, as the
panel's Cancel does, and is refused when none is open. Apply is
`switch_camera_model { proposal: true }`. An undo, a redo or a jump on the node
drops the proposal; an edit tool naming the node, a close, or selecting another
node applies it (§ "The editing family").

### `add_camera_image_to_tracks`

```jsonc
// add_camera_image_to_tracks { "reconstruction_label": "kerry_park",
//                              "camera_image": "fisheye_left/frame_23.jpg" }
```

The image menu's `Add Image to Tracks`
([edits/add-image-to-tracks.md](edits/add-image-to-tracks.md)): every point the
image does not observe is looked for in its photograph against the point's
stored bitmap or its reference observation's render, and the sightings that
agree with the point's patch as well as its other observations do are added, as
the node's next version. Nothing else moves and no index of its own moves, so image indexes
read before the call still mean what they meant, and point indexes do too
unless a point edit was pending, whose deleted slots close up first
(§ "The editing family"). It is the call to make
after `resect_camera_image`. It refuses, in the greyed entry's words, an unposed
image, a node with no points, a `sift_files` node, a node with no patch frames
and an image whose photograph cannot be found.

**It runs on a worker thread** and replies the way `bundle_adjust` does
(§ "`resect_camera_image` / `bundle_adjust`"): with the version and the Action
Log sentence when it finishes within 200 ms, with a `running: true` handle
otherwise, and `cancel_background_tasks` stops it.
A call that adds nothing pushes no version and answers `changed: false` at the
version the node still stands at. The Action Log row reads *"Added
frame_23.jpg to 12 tracks (361 candidates refused: 306 not in frame, 32 peak at
edge, 21 below bar, ...)"*.

### `add_camera_images` / `list_camera_image_candidates`

```jsonc
// list_camera_image_candidates { "reconstruction_label": "dino" }
// add_camera_images { "reconstruction_label": "dino",
//                     "images": [{ "image_name": "images/dino_dog_toy_86.jpg" },
//                                { "image_name": "extra/close_up.jpg",
//                                  "camera_intrinsics_index": 1 }] }
```

The reconstruction row's `Add Images...` and the list its dialog shows
([edits/add-images.md](edits/add-images.md)). `list_camera_image_candidates`
reads the photographs in the node's image directories that it does not hold,
in the image name order, each with its `image_name`, its `width` and `height`
from the file's header, the `camera_intrinsics_index` the camera rule chooses
and `camera_choice`, how: `sequence` (with `sequence_image`, the image of its
numbered sequence whose camera it takes), `only_camera_of_size`, `ambiguous`
(no camera; `cameras_of_size` lists the ones to name) or `no_camera_of_size`.
A row that cannot be added carries the reason in `refusal`; the others carry
`null`. `image_directories` names the directories listed.

`add_camera_images` appends the named photographs, any inside the workspace
and not only the listed ones, as images without poses, as the node's next
version, in the order given and after the images it holds, so no image index
moves, and no point index unless a point edit was pending, whose deleted slots
close up first (§ "The editing family"). An image named without a
`camera_intrinsics_index` takes the camera the rule chooses. Both tools refuse,
in the greyed entry's words, a rig node, a `sift_files` node and a node with
no workspace directory, and the write refuses a busy node too. A refusal of one
image, a name already in the node or given twice, a photograph that cannot be
read, a camera that is not its size or a choice of several or none, adds
nothing and is the core edit's sentence. **It runs on a worker thread** and
replies as `add_camera_image_to_tracks` does: with the version when it
finishes within 200 ms, with a `running: true` handle otherwise, and
`cancel_background_tasks` stops it. The Action Log row reads *"Added 2 images
to dino, without poses"*.

### `sort_camera_images_by_name`

```jsonc
// sort_camera_images_by_name { "reconstruction_label": "dino" }
```

The reconstruction row's `Sort Images by Name`
([edits/sort-images.md](edits/sort-images.md)). It puts the node's images in
the image name order as its next version, so a frame `add_camera_images`
appended after the others takes its place in its sequence. Every image keeps
its name and everything it carries and takes a new index, so an image index
read before the call names another image after it; no point index moves unless
a point edit was pending, whose deleted slots close up first (§ "The editing
family"). The bench's observations and measurement endpoints follow their
images in the same version, each keeping its place in its item's list. It runs
on the GUI thread and replies with the version, its `report`, `changed: true`
and `images_moved`, the count of images that took a new index. It refuses, in
the greyed entry's words, a busy node, a rig node and a node whose images are
in that order already. The Action Log row reads *"Sorted the 17 images of
seoul_bull by name: 9 moved"*.

### `switch_sift_extraction_to_sfmtool`

```jsonc
// switch_sift_extraction_to_sfmtool { "reconstruction_label": "dino" }
```

The reconstruction row's `Switch SIFT Extraction to sfmtool`
([index-files.md](index-files.md) § "Switching the SIFT extraction"). It names the
`sfmtool` feature tool, with its default options and their folder, in the workspace
definition the node holds, as its next version. It extracts nothing and writes no file,
and `undo` puts the old definition back. A step that needs the features of a node of
another tool fails until that tool's `.sift` files are there or this one is called. It
runs on the GUI thread and replies with the version and its `report`. It refuses a busy
node, a node that records `sfmtool` already and a node whose observations are `.sift`
feature indexes.


### `convert_to_embedded_patches`

The third bulk edit, and the one that changes how a node's observations are
located rather than what they say.

```jsonc
// convert_to_embedded_patches { "reconstruction_label": "seoul_bull" }
```

A `sift_files` reconstruction names each observation by a feature index into a
`.sift` file beside the workspace; an `embedded_patches` one carries a `(u, v)`
patch frame per point and a keypoint per observation inline. This is the
same frame and keypoint conversion as `sfm xform --to-embedded-patches`
with that command's own defaults
([sift-to-patch-reconstruction.md](../core/patch/sift-to-patch-reconstruction.md)):
each point gets a frame from its mean viewing direction with a half-extent of
`7.5 x` the median projected keypoint scale across its views (a full edge of 15
feature sizes), each observation's keypoint is
copied verbatim from its `.sift` detection, and each image's identity hash is
read from the `.sift` metadata. No photometric adaptation runs. The viewer then
renders each point's stored bitmap at those stored frames and keypoints from
readable photographs (the reference view's tile, and no bitmap where the
reference-view rule finds no eligible view;
[../core/patch/reference-view.md](../core/patch/reference-view.md)
§ "The stored bitmap"), using the same render-only path as file
opening. The result
reports `feature_source: "embedded_patches"` and, when at least one photograph
can be read, `has_patch_data: true`. If none can be read, the conversion still
succeeds without bitmaps and reports `has_patch_data: false`. A save persists
the conversion's bitmaps, unlike display-only bitmaps made when opening a file.

Every point keeps its position and its track, and its index too unless a point
edit was pending, whose deleted slots close up first (§ "The editing family"),
so with no such edit a point id a caller is holding still names the same point
and the selection does not move. The
`.sift` files have to still be where the reconstruction was made; a missing one
is the frame builder's refusal, worded by the state and recorded once.

**It runs on a worker thread** and answers the two ways `bundle_adjust` does: the
version and its report inside 200 ms, a `running: true` handle after it, with
`"operation": "Convert to embedded patches"`. It polls the cancel flag between
its three stages and between the images of its `.sift` read, so
`cancel_background_tasks` stops it, and a cancelled conversion pushes no version.

It is refused on a reconstruction that already carries embedded patches -- there
is no `.sift` left to copy a keypoint from -- in the same sentence the greyed
`Convert to Embedded Patches` entry in the Scene tree carries
([scene-graph.md](scene-graph.md)).

### `convert_to_patch_surfaces` / `drop_patch_surfaces`

The two edits that put a node into the patch surface mode and take it out
([../core/reconstruction/patch-surface.md](../core/reconstruction/patch-surface.md)),
the Scene tree's `Convert to Patch Surfaces` and `Drop Patch Surfaces`
([scene-graph.md](scene-graph.md)).

```jsonc
// convert_to_patch_surfaces { "reconstruction_label": "seoul_bull" }
// drop_patch_surfaces       { "reconstruction_label": "seoul_bull" }
```

`convert_to_patch_surfaces` gives every point an unmeasured patch surface
through `SfmrReconstruction::to_patch_surfaces`: every texel of a patch
included at height `0` and seen by every observation, and zero rows for a point
with no patch surface, at the stored patch bitmaps' resolution, or 24 without
them. Each patch is still its flat square; `refine_all_normals` with
`masked_plane_normal`, its default step, then stores the surface it measures for each point it turns
([../core/bench/masked-plane-normal.md § The measured patch surface](../core/bench/masked-plane-normal.md#the-measured-patch-surface)).
`drop_patch_surfaces` discards every height field, status and visibility row
through `SfmrReconstruction::drop_patch_surfaces`, measured surfaces included,
and renders each measured point's bitmap and colour and reads its observation
readings again on its flat square from the photographs, or, where one of them
cannot be read, drops the bitmap column and clears those points' readings.
`get_scene`'s `patch_surfaces` says which mode a node is in.

**Both run on a worker thread** and answer the two ways `bundle_adjust` does:
the version and its report inside 200 ms, a `running: true` handle after it,
with `"operation": "Convert to patch surfaces"` or `"Drop patch surfaces"`;
`cancel_background_tasks` stops either, and a cancelled one pushes no version.
The reports are the Action Log sentences, *"Converted seoul_bull to patch
surfaces: 280 points unmeasured, 24x24 texels"* and *"Dropped the patch
surfaces of 280 points of seoul_bull, discarding 31 measured surfaces; those
points' bitmaps and readings were rendered again on the flat square"*, whose
last clause says when they were cleared instead ([scene-graph.md](scene-graph.md)).
Both are ops of `sfmtool-ops`, run as `prune_covered_observations` is, so the reply
also has the run's `values`: the counts of the sentence, and `bitmaps_and_readings`
of the drop, `nothing_else`, `rendered_again` or `cleared`
([../ops.md](../ops.md#the-ops)).
Every point keeps its index unless a point edit was pending, whose deleted
slots close up first (§ "The editing family").
`convert_to_patch_surfaces` is refused on a node with no patch frames, naming
`Convert to Embedded Patches`, and on one that already holds patch surfaces;
`drop_patch_surfaces` on one that holds none; each in the sentence its greyed
entry in the Scene tree carries.

### `calibrate_colour_model` / `calibrate_uncalibrated_images` / `drop_colour_model`

The three edits that replace a node's colour model
([../core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md)),
the Scene tree's `Calibrate Colour Model...`, `Calibrate Images Not Calibrated...`
and `Drop Colour Model`
([edits/calibrate-colour-model.md](edits/calibrate-colour-model.md),
[edits/drop-colour-model.md](edits/drop-colour-model.md)).

```jsonc
// calibrate_colour_model        { "reconstruction_label": "seoul_bull" }
// calibrate_colour_model        { "reconstruction_label": "seoul_bull", "trim_share": 0.75 }
// calibrate_uncalibrated_images { "reconstruction_label": "seoul_bull" }
// calibrate_uncalibrated_images { "reconstruction_label": "seoul_bull", "min_texels": 40 }
// drop_colour_model             { "reconstruction_label": "seoul_bull" }
```

`calibrate_colour_model` runs `SfmrReconstruction::calibrate_colour_model`,
the joint calibration, which also fits the points' view-direction terms, and
`calibrate_uncalibrated_images` runs
`calibrate_uncalibrated_images`, which fits only the images the model holds as
not calibrated against its calibrated records; each reads the photograph of
every image some point observes, and
one that cannot be read fails the run.
All three are the ops of their names ([../ops.md](../ops.md#the-ops)), and the two
calibrations take
their op's settings, those of the entry's dialog
([edits/calibrate-colour-model.md](edits/calibrate-colour-model.md#the-settings-dialogs));
a setting out of its range is refused by its name. `drop_colour_model` runs
`drop_colour_model`, which leaves the identity model and reads no file. No
point moves: every point keeps its index unless a point edit was pending,
whose deleted slots close up first (§ "The editing family").

**All three run on a worker thread** and answer as `convert_to_patch_surfaces`
does, with `"operation": "Calibrate colour model"`, `"Calibrate images not
calibrated"` or `"Drop colour model"` in a handle; a cancelled one pushes no
version. The `report` is the Action Log sentence and the `label` the version's.
For the joint calibration both carry the held-out leftover. Its report also
says how many points have a view-direction term, and, where the fit on every
point did not converge, says so in the words of
[calibrate-colour-model.md](edits/calibrate-colour-model.md#the-version):

```jsonc
{ "reconstruction_label": "seoul_bull", "cursor": "v4", "serial": "v4",
  "label": "Calibrated the colour model of seoul_bull: 17 of 17 images, held-out leftover R 0.089, G 0.078, B 0.116 stops",
  "report": "Calibrated the colour model of seoul_bull: 17 of 17 images, held-out leftover R 0.089, G 0.078, B 0.116 stops and R 3.1, G 2.6, B 3.1 stored levels, from 259 points and 1235 observations in 4 rounds; view-direction terms: at 179 of 259 points, leftover 0.046 stops with them and 0.058 without; vignetting kept: by no camera; vignetting not kept: camera 0 (not determined: its curve is not told from none, p 0.126, not under the 0.05 needed); response calibrated: by no camera; response not calibrated: camera 0 (not determined: its coefficient is 0.20 standard errors from zero, under the 3 needed) (v3 → v4)",
  "dirty": true, "changed": true,
  "values": { "state": "calibrated", "point_count": 259, "observation_count": 1235, "rounds": 4, "converged": true,
              "held_out_leftover_stops_rgb": [0.089, 0.078, 0.116],
              "image_record_standard_errors": { "count": 17 },     // one per image: get_op_values gives them
              "camera_vignetting_reasons": { "count": 1 }, … } }   // one per camera
```

`values` is core's report `ColourCalibration` without the model and the points'
view-direction terms, which the reconstruction holds. A figure that nothing was there to
measure is `null`.

The other two report *"Calibrated 1 image of seoul_bull that was not calibrated: judged
against the held-out leftover 0.090 common and 0.048 chromatic stops, 16 images calibrated
already"*, with the images left not calibrated and their reasons where there are any, and
*"Dropped the colour model of seoul_bull: 17 of 17 images were calibrated, 1 of 1 camera
had a vignetting curve and 0 had a calibrated response"*. The `values` of the first are
core's report `UncalibratedImageCalibration` without the model, with the count of what it
holds per image, and those of the drop its counts. A joint calibration that
finds the model the node holds makes a version that holds the same reconstruction and
replies `"changed": false`, as every op's tool does (§ "The editing family"), its label
and its report both saying *"; the colour model is unchanged"*. A calibration of the
images not calibrated that calibrates none does the same. `get_scene`'s `colour_model` and `get_camera_image`'s
`colour_calibrated` read what each left.

Each is refused at once, in the sentence its greyed entry in the Scene tree
carries, in core's words: the two calibrations on observations with no inline keypoint,
points with no patch frame and no posed image;
`calibrate_uncalibrated_images` also on a colour model with no calibrated
image and on one whose every image is calibrated;
`drop_colour_model` on a node that holds the identity model.

### `clear_inconsistent_colour`

The Scene tree's `Clear Inconsistent Colour`
([edits/clear-inconsistent-colour.md](edits/clear-inconsistent-colour.md)):
every view of every point judged by colour through the colour model, and the
views that differ from their point's other views over too much of their patch
retired ([../core/reconstruction/clear-inconsistent-colour.md](../core/reconstruction/clear-inconsistent-colour.md)).

```jsonc
// clear_inconsistent_colour { "reconstruction_label": "dino" }
```

It runs `clear_inconsistent_colour_at_views` at the step's default settings,
reading the photograph of every image some point observes; one that cannot be
read refuses the run. It writes no visibility bit. It is a **bulk edit**: a
point left with fewer than two observations is dropped, and the surviving
points after it are renumbered, so a point index an agent read before the call
may no longer mean what it meant. It runs on a worker thread and answers as
`prune_covered_observations` does, with `"operation": "Clear inconsistent
colour"` in a handle; a cancelled one pushes no version. The `label` is the
version's, which counts the views retired, and the `report` the Action Log
sentence, in the words of
[clear-inconsistent-colour.md](edits/clear-inconsistent-colour.md#the-version):

```jsonc
{ "reconstruction_label": "dino", "cursor": "v2", "serial": "v2",
  "label": "Cleared inconsistent colour in dino: 364 of 23432 judged views retired",
  "report": "Cleared inconsistent colour in dino: 364 of 23432 judged views retired; bar 8.01, minimum region 14 texels, read from 5006 null views of 5006 near-identical pairs; noise floors fitted; view-direction term at 1186 points: coefficients spread by 0.40 stops, common leftover 0.074 stops; judged 23432 of 23432 views: 21791 clean, 1277 kept whole, 364 retired; flagged 1641 views: 566 brighter, 365 darker, 710 mostly chroma; reference view flagged: 70 points (replaced by a view with no flagged texel 70) (v1 → v2)",
  "dirty": true, "changed": true }
```

A run that retires no view and chooses no reference again pushes no version
and replies `"changed": false`, its report reading *"Cleared inconsistent
colour in dino: nothing changed; …"*. It is refused at once, in the sentence
its greyed entry in the Scene tree carries: on a colour model that calibrates
no image (`calibrate_colour_model` first) and on a node whose observations
carry no inline keypoint.

### `retriangulate_point` / `retriangulate_all_points`

The structure re-read at a geometry somebody else decided: every point named is
re-solved from its own observations, at the poses and the lenses the
reconstruction already holds, and no camera and no lens moves
([retriangulate-point.md](edits/retriangulate-point.md)).

```jsonc
// retriangulate_point      { "reconstruction_label": "seoul_bull", "point": 1207 }
// retriangulate_all_points { "reconstruction_label": "seoul_bull" }
// retriangulate_point      { "reconstruction_label": "seoul_bull", "point": 1207,
//                            "fit": "consensus" }
// retriangulate_all_points { "reconstruction_label": "seoul_bull",
//                            "fit": "consensus", "consensus_px": 2.0 }
```

Both take `fit`, which of each point's observations the solve reads:
`"all_observations"`, the default, reads every usable one, and `"consensus"`
reads those a strict majority of its track agree on within a pixel bound,
keeps every observation in its track, and selects one that disagrees
([edits/retriangulate-point.md](edits/retriangulate-point.md) § "The consensus
fit"), the entries `All Observations` and `Consensus` of the menus.
`consensus_px` states the bound; without it the bound is 5 times the
reconstruction's median noise, read again in rounds by
`retriangulate_all_points`. A `consensus_px` that is not a finite, positive
number, one given with the fit over every observation, and a `fit` the viewer
does not know are refused in a sentence.

`retriangulate_point` is a **point edit** and finishes inside the call: one
track's rays are a microsecond of arithmetic whatever the reconstruction's size.
It is delete-and-re-add, so a point whose geometry changes takes a new index
while every other index stays good, and the `report` the reply carries is the
edit's own Action Log sentence. That sentence is the core operation's status for
the point: first the verdict the observations supported, one of

- `finite`
- `finite, on the observations that agree`
- `at infinity`
- `at its held distance`
- `too thin to place, so at infinity`
- `no depth in its rays at the noise level, so at infinity`
- `behind a camera that sees it, so at infinity`
- `past the reprojection bar, so at infinity`
- `too few observations to place, so left where it was`
- `no place most of its observations agree on, so left where it was`

then how many observations the cheirality prune left out where it left any out,
then `unchanged` where the answer is the geometry the point had, then, under the
consensus fit, how many disagreeing observations were kept, and last `now
point N` where the point was rewritten and took index `N`. The verdict's words
are `PointVerdict::label` in
[`points.rs`](../../crates/sfmtool-core/src/reconstruction/triangulation/points.rs)
the prune count and `unchanged` are `RetriangulateOutcome`'s `Display` in
[`retriangulate.rs`](../../crates/sfmtool-core/src/reconstruction/triangulation/retriangulate.rs),
and `AppState::retriangulate_point` in
[`state/edits.rs`](../../crates/sfm-explorer/src/state/edits.rs) adds the
disagreeing count and `now point N`, and under the consensus fit names the fit
in the label and the bound after it, so the Action Log and the wire say the
same words:

```text
Retriangulated point 1207 in seoul_bull: finite, now point 5310 (v3 → v4)
Retriangulated point 1207 in seoul_bull with the consensus fit at 0.428 px
(5 × median noise 0.086 px): finite, 1 disagreeing observation kept, now point
5310 (v3 → v4)
```

That status is the answer an agent came for: a call that moved nothing because
the track is seen from one place says so, rather than reporting silent success,
and the new index is the one the next call about the point has to name.

`retriangulate_all_points` is a **bulk edit** that runs on a worker thread and
answers the two ways `bundle_adjust` does, with `"operation": "Retriangulate all
points"`, or `"Retriangulate all points with the consensus fit"` under the
consensus fit. It deletes no point and creates none, so every index still means what
it meant, unless a point edit was pending, whose deleted slots close up first
(§ "The editing family"); no cache is dropped for it until the version lands.
It polls the cancel flag between its stages, so `cancel_background_tasks` stops
it and a
cancelled retriangulation pushes no version. Its `report` counts the per-point
statuses: points moved, crossed to or from infinity, turned into directions by
each rule (too thin, no depth at the noise level, behind a camera, past the
reprojection bar), placed on the observations that agree, kept for too few
observations, left where they were with no consensus, disagreeing observations
kept, and held ([edits/retriangulate-point.md](edits/retriangulate-point.md)
§ "The version").

Under the consensus fit, either reply also carries a `consensus` object, in the
indexes of the version the call pushed, with every observation still in its
track (`mcp::edit::consensus_json`):

```jsonc
"consensus": {
  "bound_px": 0.428,            // the bound the run read
  "median_noise_px": 0.0856,    // what the default bound is 5 times; null for consensus_px
  "moved_points": 272,
  "no_consensus_count": 3,
  "no_consensus_points": [41, 177, 230],   // left where they were
  "disagreeing_count": 39,
  "disagreeing_observations": [
    { "point_index": 12, "observation": 4, "image_index": 9 }
    // ...
  ],
  "selected": { "point_index": 98, "image_index": 3 }   // null where nothing was selected
}
```

`observation` is the observation's position in its point's track. `selected` is
what the run selected: the first disagreeing observation of the point with the
most, as its point and its image, or, where none disagrees, the first point with
no consensus, with `image_index` null.

Both refuse in `AppState`'s own words, which are the words the greyed
`Retriangulate All Points` entry in the Scene tree carries: a reconstruction
whose observations are `.sift` feature indexes with no inline keypoint has no
pixel to cast a ray through, and one with no posed image has no pose to cast it
from. A point the value holds at a fixed coordinate is refused by name.

### `refit_all_points`

Track View's *Fit* followed by *Commit*, for every point at once: each point's
observations are aligned to the render of its reference observation, the point
is re-triangulated (or, at infinity, its direction is re-read), its patch is
placed at the answer and its stored bitmap is rendered again, and each
observation's readings are taken again. No camera and no lens moves
([edits/refit-all-points.md](edits/refit-all-points.md)).

```jsonc
// refit_all_points { "reconstruction_label": "seoul_bull" }
```

It is a **bulk edit** that runs on a worker thread and answers the two ways
`bundle_adjust` does, with `"operation": "Refit all points"`. It deletes no
point and creates none, so every index still means what it meant, unless a
point edit was pending, whose deleted slots close up first (§ "The editing
family"). It reads every photograph some point observes through the photograph
cache, and a photograph that cannot be read fails the run with *"Cannot read
<image>."* and pushes no version. It polls the cancel flag between the
photographs, in front of each stage and in front of each point's fit, so
`cancel_background_tasks` stops it and a cancelled refit pushes no version.

Its `report` is the Action Log sentence, which counts the per-point statuses:
the points refit out of those read, how many of them agree with what was stored,
how many ranged points were read at their distance and how many ranged points
were released, the points that crossed to or from infinity, the observations
that kept their keypoint past the shift bound, the observations the step
through a measured surface moved to its reach, the points left as they were
with the reason for each, the held points, and the median shift.

It refuses in `AppState`'s own words, which are the words the greyed `Refit All
Points` entry in the Scene tree carries: a reconstruction whose observations are
`.sift` feature indexes with no inline keypoint (the sentence names `Convert to
Embedded Patches`), one whose points carry no patch frame, and one with no posed
image. A reconstruction whose reprojection noise cannot be measured is refused
on the worker, as a failed entry.

### `refine_all_normals`

One of the bench's normal steps followed by *Commit*, for every finite point
at once, as the Scene tree's `Refine All
Normals ▸` submenu runs them: the patch is turned to the normal the step finds,
the stored bitmap is rendered again and each observation's readings are taken
again. No point's centre, no keypoint, no camera and no lens moves, and points
at infinity are skipped
([edits/refine-all-normals.md](edits/refine-all-normals.md)).

```jsonc
// refine_all_normals { "reconstruction_label": "seoul_bull" }
// refine_all_normals { "reconstruction_label": "seoul_bull",
//   "normal": { "op": "grown_plane_normal" } }
// refine_all_normals { "reconstruction_label": "seoul_bull",
//   "normal": { "op": "masked_plane_normal", "params": { "colour_reading": true } } }
```

`normal` is the step and its settings, `{ "op": …, "params": { … } }`, as
`fit_bench_track_normal` takes it (§ "The `normal` argument"). Without it the
step is `masked_plane_normal` at its defaults.

- `masked_plane_normal`, the submenu's *Masked Plane*: the grown-plane normal, then
  the plane fitted to only the cells of a square three patch widths across
  that lie on it, each point with no per-cell state; the normal is left
  unchanged only where Grown Plane turns nothing and the masked fit stops
  before its first step. Where the reconstruction holds patch surfaces, each
  point it turns gets the patch surface it measures, the patch turned to that
  surface's normal at its centre where the surface's slope there is
  significant against its noise, or is left unmeasured where it measures
  none; where it holds none, no surface is measured or added
  ([../core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md)
  § "The measured patch surface"). It costs several times the grown plane
  per point ([../core/bench/refine-normals.md](../core/bench/refine-normals.md)
  § "Choosing the step").
- `grown_plane_normal`, the submenu's *Grown Plane*: one plane is fitted
  to the photographs each point is seen in, and the patch is turned to it
  whenever a view joined unless the turn is large on weak evidence.

It is a **bulk edit** that runs on a worker thread and answers the two ways
`bundle_adjust` does, with `"operation": "Refine all normals"`. It deletes no
point and creates none, so every index still means what it meant, unless a
point edit was pending, whose deleted slots close up first (§ "The editing
family"). It reads every photograph some point observes through the photograph
cache, and a photograph that cannot be read fails the run with *"Cannot read
<image>."* and pushes no version. It polls the cancel flag between the
photographs, in front of each stage and in front of each point's step, so
`cancel_background_tasks` stops it and a cancelled refinement pushes no
version. The step trusts the keypoints it is given, so where they may be off,
`refit_all_points` comes first. It moves no keypoint, so a second refinement
starts from the same keypoints, and `refit_all_points` after it relocalizes
them on the turned patches.

Its `report` is the Action Log sentence, which counts the per-point statuses:
the points turned out of the finite points, how many of them agree with what
was stored, how many were turned to a plane found with low confidence, how many were
turned by Grown Plane alone and how many were given a measured patch surface,
the points whose normal the step kept with why (no view joined, a large turn on
weak evidence or no plane found), the points left as they were with the reason
for each, the points at infinity skipped, and the median turn. The
reply's `values` has the same counts by name, and `get_op_values` gives what
became of each point. A run
that turns no normal away from the stored one and discards no measured patch
surface makes a version that holds the same reconstruction, and answers
`changed: false` with the same sentence, or `changed: true` where it merged pending
edits.

It is the tool of the op Refine All Normals, and what §
"`prune_covered_observations`" says of an op's command, version and reply holds for
it. Its description is written for the tool, and its one setting is the step: the
op's `point_indexes` is no argument.

It refuses in the op's words, which are the words the greyed `Refine
All Normals` entry in the Scene tree carries for either step, for the reasons `refit_all_points`
refuses for and in its order: a reconstruction whose observations are `.sift`
feature indexes with no inline keypoint (the sentence says to convert it to
embedded patches), one whose points carry no patch frame, and one with no
posed image.

#### The `normal` argument

`refine_all_normals` and `fit_bench_track_normal` take one normal step as a
value of the `track_normal` op choice ([../ops.md](../ops.md)): `op` is the id
of a normal op and `params` its settings, each with the name, type, range and
default of the field of the op's options struct. A setting left out, or
`params` left out, is the op's default, which is what the op's button and menu
entry run at. The argument's schema lists the ops with what
each is good for and leaves out their settings, by the rule in
[../params.md](../params.md) § "Alternatives are listed, and their settings
given on request"; `get_choice_settings` gives one op's settings (§
"`get_choice_settings`"). The parse goes through the op's own
schema, so a refusal names the setting's path and what it takes, as in
*"fit_bench_track_normal refuses `normal.params.resolution`: 1 is outside the
range 2..=1024"*.

An op id that names no member, such as `grown_plane`, is refused with the two
ids. A value that is in range and that the step refuses, an odd `cell_side`, is
refused in the call as well, in the step's words.

The catalog of every tool is about 300 KB of JSON written without spaces, of
which the input schemas of the two tools are about 6 KB together.

### `get_choice_settings`

The settings of one **alternative** of a tool's setting that is a choice
between alternatives with settings of their own, which the tool's schema lists
without them ([../params.md](../params.md) § "Alternatives are listed, and
their settings given on request"). The settings it opens are `normal` of
`refine_all_normals` and of `fit_bench_track_normal`, and any group or choice
inside an op's params. It reads nothing of the scene.

```jsonc
// get_choice_settings { "tool": "refine_all_normals", "setting": "normal",
//   "choice": "grown_plane_normal" }
{
  "tool": "refine_all_normals",
  "setting": "normal",
  "choice": "grown_plane_normal",
  "label": "Grown Plane Normal",
  "description": "…",                // how it works
  "good_for": "…",                   // when to choose it, and its cost
  "path": "normal.params",           // where the settings go in the call
  "settings": [
    { "key": "resolution", "type": "integer", "minimum": 2, "maximum": 1024,
      "default": 24, "description": "…" }
  ]
}
```

`tool`, `setting` and `choice` are required. A reply gives the settings of the
one level asked for: a group nested in it is listed with how many settings it
holds and the `setting` and `choice` that open it. The two normal ops have no
such group, so one reply gives every setting of an op, in 1.1 to 2.4 KB. A tool with no such setting, a
setting or an alternative there is none of, is refused with the names there are,
by the parse, so `sfm explorer-call` refuses it without a viewer.

### `fill_surface_gaps`

The Scene tree's `Fill Surface Gaps...`
([edits/fill-surface-gaps.md](edits/fill-surface-gaps.md)): a measured patch,
a **fill-in**, is added between each pair of neighbouring patch surfaces that
look like one surface and overlap little, its **site**, as a new point after
the reconstruction's own. The operation, its rule and its report are
`bench::fill_surface_gaps`
([../core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md)).

```jsonc
// fill_surface_gaps { "reconstruction_label": "seoul_bull" }
// fill_surface_gaps { "reconstruction_label": "seoul_bull",
//                     "keypoint_sigma_px": 0.05, "max_separation": 2.5 }
```

**The settings are the operation's own**, the eleven of them the `sfm xform
--fill-surface-gaps` step takes
([../cli/reconstruction/xform/fill-surface-gaps-command.md](../cli/reconstruction/xform/fill-surface-gaps-command.md)),
each the option of the same name and the core default where the call states
none: `keypoint_sigma_px`, `noise_bar_sigmas`, `max_size_ratio`,
`min_separation`, `max_separation`, `min_shared_share`,
`max_slope_difference`, `min_views`, `min_included_share`,
`settled_half_extents` and `max_fits`
([../core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md)
§ "Parameters"). The steps that measure a fill-in run at their own defaults,
so the masked-plane normal's `colour_reading`, which the `sfm xform` step
also takes, is not taken here and is off.
The dialog of the menu entry has the same eleven. The advertised schema is that
of the op's params, with each default, unit and range, and the parse refuses a
value of the wrong type, one outside its range and one the op does not take,
each naming the setting, so `sfm explorer-call` refuses it without a viewer:

```text
fill_surface_gaps refuses `min_included_share`: 1.5 is outside the range 0.0..=1.0
```

The step's `report=PATH` is not an argument: the
report is read with `get_fill_surface_gaps_report`.

It is a **bulk edit** that runs on a worker thread, as the op `fill_surface_gaps`
([../ops.md](../ops.md)), and answers the two ways
`bundle_adjust` does, with `"operation": "Fill surface gaps"`. What
§ "`prune_covered_observations`" says of an op's parse, command, version and reply
holds for this tool; its description is written for it. Every point of
the input keeps its index and every column, and the fill-ins are the points
after them, unless a point edit was pending, whose deleted slots close up
first (§ "The editing family"). It reads every photograph some point observes
through the photograph cache, and a photograph that cannot be read fails the
run with *"Cannot read <image>."* and pushes no version. It polls the cancel
flag between the photographs, in front of each stage and of each site's
fill-in and inside the steps that measure one, so `cancel_background_tasks`
stops it and a cancelled run pushes no version.

A run that lands inside the reply window answers as the tool of every op does, with
the run's values beside the sentence:

```jsonc
{ "reconstruction_label": "seoul_bull", "serial": "v3", "cursor": "v3",
  "label": "Filled the surface gaps of seoul_bull", "dirty": true,
  "report": "Filled the surface gaps of seoul_bull: 45 fill-ins written at 54 sites of 596 pairs, … (v2 → v3)",
  "changed": true,
  "values": {
    "points_at_infinity": 1, "unmeasured_points": 29, "candidate_pairs": 596,
    "refusals": { "dissimilar_size": 129, /* … */ "next_to_site": 13 },
    "accepted": 45, "agreeing_with_both": 39, "noise_bar_sigmas": 3.0,
    "dropped": 9, "drops": { "step": 0, /* … */ "moved_off_site": 0 },
    "sites": { "count": 54 },        // the list, on request
    "colour_test": "not_available" } }
```

`report` is the Action Log sentence
([edits/fill-surface-gaps.md](edits/fill-surface-gaps.md) § "The version"):
the fill-ins written, the sites, the candidate pairs, how many fill-ins agree
with both neighbours, the sites dropped and the pairs refused by reason, the
points at infinity and those with no measured patch surface, and the three
fill-ins that agree worst. `values` has the same counts by name, and of the list of
the sites only the count. The fill-ins are read with `get_fill_surface_gaps_report`
once the run has landed, inside the window or after it.

A run that writes no fill-in makes a version that holds the same reconstruction and
answers `changed: false`, or, where edits were pending, a version with them merged and
`changed: true`. Its `report` and its `values` say what it found.
`get_fill_surface_gaps_report` passes it over. A second run over the first one's
answer usually ends so, each filled
pair refused as covered by its own fill-in.

It refuses in the words the greyed `Fill Surface Gaps...` entry in the Scene tree
carries, after `Fill surface gaps of seoul_bull refused:`: the reasons
`refit_all_points` refuses for, in its order (no inline keypoint, no patch frame, no
posed image), and then a reconstruction that holds no patch surfaces, whose sentence
says to convert it to patch surfaces and refine its normals with the masked-plane
normal, which `convert_to_patch_surfaces` and `refine_all_normals` do. A
reconstruction whose patch surfaces are all unmeasured is not refused: the run
finds no pair.

### `get_fill_surface_gaps_report`

A fill-in carries no mark in the reconstruction, so which points a run added
is known from its report alone. The viewer keeps the values of each run with the
version it made, for the session, and this read returns the report that
applies to the version at the cursor: that of the latest run that wrote a
fill-in and whose version is that one or a version it descends from
([edits/fill-surface-gaps.md](edits/fill-surface-gaps.md) § "Reviewing what
was added"). It is implemented in
[mcp/fill_surface_gaps.rs](../../crates/sfm-explorer/src/mcp/fill_surface_gaps.rs).

```jsonc
// get_fill_surface_gaps_report { "reconstruction_label": "seoul_bull" }
// get_fill_surface_gaps_report { "reconstruction_label": "seoul_bull",
//                                "offset": 50, "limit": 50, "include_dropped": true }
{ "reconstruction_label": "seoul_bull",
  "version": "v3",                 // the version the run made
  "cursor": "v4",                  // the version the indexes below are in
  "noise_bar_sigmas": 3.0,
  "points_at_infinity": 1, "unmeasured_points": 29, "candidate_pairs": 596,
  "refusals": { "dissimilar_size": 129, "too_close": 128, "too_few_shared_images": 35,
                "too_few_edge_texels": 4, "depth_edge": 78, "crease": 75,
                "covered": 80, "next_to_site": 13 },
  "sites": 54, "accepted": 45, "dropped": 9,
  "drops": { "step": 0, "no_finite_position": 0, "not_converged": 1, "too_few_views": 7,
             "not_localizable": 0, "mask_too_small": 1, "moved_off_site": 0 },
  "agreeing_with_both": 39,
  "fill_ins_at_cursor": 44,        // one was deleted since
  "offset": 0, "limit": 50,
  "fill_ins": [
    { "point": 302, "point_id": "pt3d_6e010380_302",
      "neighbours": [15, 273],     // null for one deleted since
      "centre": [-0.3030676532166041, 0.4224108905274734, 0.5872853500149535],
      "half_extent": 0.13194704816769284, "gap_px": 0.18532638,
      "views": 7, "added_by_search": 1,
      "included_share": 0.9548611, "moved_half_extents": 0.66154253,
      "agreement": [ { "parallax_px": -2.79517, "z": -19.74054, "texels": 199 },
                     { "parallax_px": -2.3904784, "z": -16.886177, "texels": 209 } ],
      "worst_abs_z": 19.74054 }
    /* … */ ],
  "dropped_sites": [               // only with include_dropped
    { "neighbours": [252, 254],
      "centre": [-7.460255059607481, -6.41190693848793, 0.4657057290044675],
      "half_extent": 0.3090535736212012, "gap_px": 0.08597842, "outcome": "not_converged",
      "reason": "the fit did not settle: its last run moved the centre by 0.149 half-extents" } ] }
```

- **The counts are the run's** and do not change with the cursor, under the
  names the Python binding's report dict gives them
  ([../core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md)
  § "Python binding"): `candidate_pairs` is the refusals plus `sites`, and
  `sites` is `accepted` plus `dropped`. `agreeing_with_both` counts the
  fill-ins within `noise_bar_sigmas`, the run's own setting, of both
  neighbours.
- **`fill_ins` is worst first**: by `worst_abs_z`, the larger `|z|` of the two
  agreements, descending, then by point index. A fill-in that overlaps
  neither neighbour enough to be compared has `worst_abs_z` null and comes
  last. `offset` and `limit` take a page of that order, `limit` defaulting to
  50 and capped at 500.
- **Indexes are those of the version at the cursor.** The report's indexes
  are those of the version the run made, and each is followed from it to the
  cursor through the version graph, as a `pt3d_` ID is resolved. A fill-in
  deleted since is left out, `fill_ins_at_cursor` counting the ones that
  remain, and a neighbour deleted since is null. `point` and `point_id` are
  what `select_point`, `get_point` and `delete_point` take.
- **An entry** has the site's two `neighbours`, the `centre` and `half_extent`
  the site placed the fill-in at and the `gap_px` between the neighbours'
  extended surfaces there; the fill-in's `views`, how many of them the
  geometry search added, the share of its texels its measured surface
  includes and how far it settled from the site's centre in half-extents; and
  its `agreement` with each neighbour, in the order of `neighbours`:
  `parallax_px`, its median distance from that neighbour's surface as pixels
  of parallax, `z`, that distance over its noise, and the `texels` compared,
  or null where the two overlap too little.
- **`include_dropped`** adds `dropped_sites`, the sites whose fill-in was
  measured and not written, in site order and at most `limit` of them, each
  with the drop's name as `outcome` and its sentence as `reason`.
- **It is refused where no report applies**: *"No run of Fill Surface Gaps made
  the version seoul_bull is at (v2) or a version before it. fill_surface_gaps
  makes one; a run that was undone, or that wrote no fill-in, leaves none, and
  a report lasts for the session: it is not saved with the file."*
- **A fill-in's agreement shows that the measurement repeats**, not that the
  camera poses are right
  ([../core/bench/fill-surface-gaps.md](../core/bench/fill-surface-gaps.md)
  § "What agreement shows").

### `expand_all_track_views`

The Scene tree's `Expand All Track Views...`
([edits/expand-all-track-views.md](edits/expand-all-track-views.md)): every
point of the reconstruction gains an observation in each image that sees its
patch and that its track's thresholds take in, as Track View's *Geometry
Search*, descriptor search and *Commit* do for one track with every
observation kept. No
observation is removed or moved, and no point and no camera moves. The tool
runs what the dialog's `Run` runs, the op Expand All Track Views
([../ops.md](../ops.md)).

```json
{ "reconstruction_label": "seoul_bull" }
{ "reconstruction_label": "seoul_bull", "geometry": { "min_relative_zncc": 0.9 } }
{ "reconstruction_label": "seoul_bull", "sift_index": { "enabled": false } }
```

**The arguments beside `reconstruction_label` are the op's params**, under
the op's names: one object per source of views. The schema of each is the
one the params' own JSON Schema gives (`op_params_object` in
[`catalog/mod.rs`](../../crates/sfm-explorer/src/mcp/tools/catalog/mod.rs)),
with each setting's description, default and range, and the parse reads them
by the params' schema and then asks the op's own check, so a setting added to
the op is an argument of the tool with no change here.

| Argument | Type | Default | What it is |
|---|---|---|---|
| `reconstruction_label` | string | required | the node to expand |
| `geometry.enabled` | boolean | `true` | whether the geometry is asked for views: the images whose camera sees the point's patch and whose render of it matches the track |
| `geometry.min_relative_zncc` | number, 0 to 1 | `0.7` | the bar an image's match score has to clear, relative to the track's own |
| `geometry.min_relative_zncc_long_move` | number, 0 to 1 | `0.85` | the bar it has to clear as well where the patch was found further from its projection than half the distance the search looks |
| `sift_index.enabled` | boolean | `true` | whether the node's SIFT index is asked for views: the images in which the keypoints around the track's reference observation are found again under one affine warp |
| `sift_index.constellation_target` | integer, from 1 | `50` | how many of the image's keypoints around the reference observation the index is queried with |
| `sift_index.min_inliers` | integer, from 3 | `8` | the fewest of those keypoints whose matches in an image have to agree on one affine warp |

Both sources are on by default, so a call that names neither asks the node's SIFT
index as well as the geometry. The index is the one the workspace has of the node's
images ([sift-index.md](sift-index.md)), which the run builds where it is missing. Where
it cannot, as in a workspace that cannot be written, the run asks the geometry alone and
its sentence says the index was not asked and why. On a node that records another feature
tool than `sfmtool` and has none of its `.sift` files the call fails, unless the index's
source is off ([index-files.md](index-files.md) § "Naming the first missing step"). A call
with both `"geometry": { "enabled": false }` and
`"sift_index": { "enabled": false }` leaves no source on and is refused.

**A refusal of a setting names it by its path**, at the parse, so `sfm
explorer-call` refuses it without a viewer:

```text
expand_all_track_views refuses `geometry.min_relative_zncc`: 1.5 is outside the range 0.0..=1.0
expand_all_track_views refuses `geometry.bar`: unknown key; the keys here are `enabled`, `min_relative_zncc`, `min_relative_zncc_long_move`
expand_all_track_views refuses `geometry.enabled`: no source of views is switched on, so there is nothing to ask for views; switch one on
```

It runs on a worker thread and comes back with the version, as
`refine_all_normals` does (§ "`refine_all_normals`"): the reply is the
version reply, whose `label` is `Expanded the track views of <label>` and
whose `report` is the Action Log's sentence, both written by the op
([edits/expand-all-track-views.md](edits/expand-all-track-views.md) § "The
version"). The sentence carries the counts of the op's values: the observations
added, the points that gained one out of the points searched, the candidates,
what each source added or why the SIFT index was not asked, how many of the
added the geometry moved, how far, and how many images it refused at the edge
of its search, how many the descriptor search moved and how far, and the points
skipped by reason. The reply's `values` has them
by name, and `get_op_values` gives what became of each point. A run that adds
no observation makes a version that holds the same reconstruction, and answers
`changed: false` with the same sentence, or `changed: true` where it merged pending
edits. What § "`prune_covered_observations`"
says of an op's parse, command, version and reply holds for this tool; its
description is written for it.

It is refused at once, starting nothing, for the reasons that grey the menu
entry. For a busy node, observations with no inline keypoints, points with no
patch frame and no posed image, the sentence begins `Expand all track views
of <label> refused:` and goes on with the menu entry's sentence. While a
camera model proposal is open on the node, the refusal is the proposal's
sentence alone, *"Apply or cancel the camera model proposal first."*, as for
every other edit of the node. A photograph that cannot be read fails the run
on the worker.

A run that reads the SIFT index builds it in the node's workspace where it is missing,
and first the `.sift` files of the images that have none
([sift-index.md](sift-index.md)). `get_background_tasks` shows that as the phases `build
SIFT features` and `build SIFT index`.

### `prune_covered_observations`

Every observation another one covers in the same photograph is retired, and the
points left with too few go with them
([edits/prune-covered-observations.md](edits/prune-covered-observations.md)).
It is the tool of the op Prune Covered Observations ([../ops.md](../ops.md)),
and what this section says of its schema, its parse, its command and its reply
holds for the tool of any op that `AppState::start_op` runs.

```jsonc
// prune_covered_observations { "reconstruction_label": "seoul_bull" }
// prune_covered_observations { "reconstruction_label": "seoul_bull",
//                              "footprint_fraction": 0.4545,
//                              "min_observations": 3 }
```

**The arguments beside `reconstruction_label` are the op's params**, each with
the description, default and range of its schema, and none is required:

| Argument | Type | Default | What it is |
|---|---|---|---|
| `footprint_fraction` | number, above 0 | `1.0` | what fraction of an observation's projected patch radius its footprint is |
| `ratio` | number, 1 or more | `2.0` | how many times finer the covering observation has to be |
| `min_fine_radius_px` | number, 0 or more | `1.0` | the projected radius below which a covering observation says nothing |
| `min_observations` | integer, 1 or more | `2` | how many observations a point needs to be kept |

The tool's description is the op's doc and what a call does beside it. The
catalog entry is `op_tool`'s
([`catalog/mod.rs`](../../crates/sfm-explorer/src/mcp/tools/catalog/mod.rs)),
which takes the op and the example calls. A tool with no arm of its own in the
parse is looked up in the registry by its name, which is the op's id, and
parses to `Command::RunOp`, the label and the op with its settings.

**A refusal of a setting names it by its path**, at the parse, so `sfm
explorer-call` refuses it without a viewer:

```text
prune_covered_observations refuses `ratio`: 0.5 is outside the range 1.0..
prune_covered_observations refuses `footprint_fraction`: the footprint fraction must be finite and above zero, and 0 is not
```

Nothing is re-solved and nothing moves: a surviving point keeps its position,
frame, bitmap, colour and constraint, and only its observation list is shorter.
It is a **bulk edit**, so the surviving points are renumbered and a point index
an agent read before the call no longer means what it meant. It answers the two
ways `bundle_adjust` does, with `"operation": "Prune covered observations"`, and
polls the cancel flag between its stages.

**The reply is an edit's with `values`**, what the run measured, under the names
of the op's values schema:

```jsonc
// expand_all_track_views { "reconstruction_label": "seoul_bull" }
{ /* the version reply */
  "changed": true,
  "values": { "points": { "count": 280 },   // one entry per point: its count alone
              "searched": 280, "expanded": 31, "candidates": 74, "added": 40,
              "added_by_geometry": 40, "added_by_sift_index": 0, "added_by_both": 0,
              "source_disagreements": 0,
              "added_moved": 9, "largest_move_px": 2.4, "refused_at_edge": 12,
              "added_sift_index_moved": 1, "largest_sift_index_move_px": 3.1,
              "sift_index_skipped": null,   // or why the index was not asked
              "skipped": { "no_observations": 0, "no_patch_frame": 0, /* … */ } } }
```

A value of the whole run is given as it is. A value with an entry per point, per
image or per camera (`PerElement`, [../params.md](../params.md#a-value-per-element))
is given as `{ "count": n }`, since a reconstruction can have hundreds of thousands
of points and more than ten thousand images; [`get_op_values`](#get_op_values) gives
the entries of the points, images and cameras a call names. Which
is which comes from the schema, so no op is named in the code. The prune has no
value per point.

A prune that retires nothing reports that it had no effect and answers
`changed: false`, with the version it made, which holds the same reconstruction as
the one before it. On a node with pending edits it answers `changed: true`, with a
version that has them merged. An operation that was refused makes no version and answers with
an error. A refusal begins `Prune covered observations of <label>
refused:` and goes on with the words the greyed `Prune Covered Observations...`
entry in the Scene tree carries, which are the op's: a reconstruction whose
points carry no patch frame has no footprint to read, one whose observations
carry no pixel has nowhere for a footprint to sit, and one no image of which
carries a pose projects nothing.

### `build_patch_cover`

The points are replaced by the patches of a patch cover
([edits/build-patch-cover.md](edits/build-patch-cover.md)). It is the tool of the op
Build Patch Cover, and what
[`prune_covered_observations`](#prune_covered_observations) says of its schema, its
parse, its command and its reply holds.

```jsonc
// build_patch_cover { "reconstruction_label": "seoul_bull" }
// build_patch_cover { "reconstruction_label": "seoul_bull", "stop_share": 0 }
```

The arguments beside `reconstruction_label` are the nine settings of
[../core/bench/patch-cover.md](../core/bench/patch-cover.md) § "Parameters". No point
index read before the call names a point after it, and `undo` brings the points back. The
reply's `values` have the counts of the run, the share of the photographs the patches
cover, the starts by how they ended and, of the list of the starts, its length. A run
that keeps no patch makes a version that has the points there were and answers
`changed: false`, or, where edits were pending, one with them merged and `changed: true`.
A `sift_files` reconstruction is refused in the words of the greyed `Build Patch
Cover...` entry, which say to convert it to embedded patches first.

### `get_op_values`

What the run of an op that made one version of a reconstruction reported, with
its record of each point, camera image and camera the call names. It reads the runs of
every op that goes through `AppState::start_op`, from its tool or from the Scene panel, and is
implemented in
[mcp/op_values.rs](../../crates/sfm-explorer/src/mcp/op_values.rs), which names no
op. The run's values are kept with the version it made
([../ops.md](../ops.md) § "The surfaces").

```jsonc
// get_op_values { "reconstruction_label": "seoul_bull", "serial": "v2",
//                 "points": [12, "pt3d_6e010380_40"] }
{ "reconstruction_label": "seoul_bull",
  "serial": "v2",                 // the version the run made
  "cursor": "v3",                 // the version a bare index of `points` is in
  "label": "Expanded the track views of seoul_bull",
  "op": "expand_all_track_views",
  "values": { "points": { "count": 280 }, "added": 40, /* … as the run's reply */ },
  "points": [
    { "point": 12, "index": 13,   // its index in v2
      "records": { "points": { "outcome": { "kind": "searched", "candidates": 1,
                                            "added": 1, "added_images": [4],
                                            "added_by_geometry": 1, /* … */ } } } },
    { "point": "pt3d_6e010380_40", "index": null, "records": null,
      "refused": "seoul_bull: the point pt3d_6e010380_40 names is not in …" } ],
  "camera_images": [], "camera_intrinsics": [] }   // the call named none
```

- **`serial`** is the version, as `jump_to_version` takes it. Without it the
  version is the newest one in the history that a run of an op made, also where
  the cursor has been moved before it.
- **`points`** is at most 500 points, each an index or a `pt3d_` id. Without it
  `points` is empty, and the call reads the values of the run, which is how to get
  them after a tool answered with a `running: true` handle.
- **A bare index is one of the version at the cursor**, and is followed from there
  to the run's version through the maps of the history. An id is found in the run's
  version, so the id of a point deleted since still reads its record.
- **`camera_images`** is at most 500 camera images, each an index or a name. A bare
  index is one of the version at the cursor, and the image is found in the run's
  version by its name, which an edit does not change. An entry of the reply has
  `camera_image` as it was given, `index` and `records`.
- **`camera_intrinsics_indexes`** is at most 500 indexes in the intrinsics table of
  the run's version. The reply's `camera_intrinsics` has an entry per index, with
  `camera_intrinsics_index`, the same number as `index`, and `records`. A camera has no
  name to follow it by, so the index is not one of the version at the cursor.
- **`records`** has one key per value of the op that is keyed by the element's type,
  the value's name, or its
  dotted path where it is inside a group, with the element's
  record there without its
  index, or null where the run reported nothing for it. The
  values per image are not among the records of a point.
- **An element that the run's version does not have** has `index` and `records` null
  and the reason in `refused`; the other elements of the call are answered.
- **A long list that belongs to no point**, `sites` of `fill_surface_gaps` or `starts`
  of `build_patch_cover`, is given as its count, as it is in the run's own reply.
  `get_fill_surface_gaps_report` reads the entries of the first, and no tool those of
  the second.
- **A version the history released** to keep within its memory budget
  ([document-model.md](document-model.md) § "The history budget") has lost its
  records. Its `values` are still given, and a call that names an element is refused.
- **It is refused where no op's run made the version**, naming the versions that
  one did, or saying that there is none. The values last for the session: they are
  not saved with the file.

### The bench family

Forty-eight tools that read and work the **bench** beside a node
([bench.md](bench.md)): the place where a track or an annotation is held and
judged before it is written into the reconstruction. Every one of them is one `AppState` call from
`crate::bench` -- the same call a Track View gesture or the Image
Detail menu entry makes -- so an agent's verdict, split or commit is a version
in the history the human is looking at, undoable by either of them. A tool that
only reads pushes no version, and neither does `select_bench_observations`,
which is a selection rather than an edit: it sets Track View's selected
rows, which are bench state but not a version, so it pushes none, and
`get_bench_track` reads them back as `selected_observations`
([bench.md](bench.md) § "The selected observations").

They are documented in [bench.md](bench.md) § "The wire", which is where the
bench's own vocabulary is: what an item is, what a stage is, and what a verdict
means. What this surface adds is the three things every tool family here adds.

**An item is named by its label**, exactly as a node is by
`reconstruction_label`. The bench tools take `item`, whatever the item's kind:
`get_bench`, `focus_bench_item`, `rename_bench_item` and `discard_bench_item`
work on an annotation item, a distance or an edge, as on a track. The track tools take `track`, and
**a call that names no track acts on the focused item**, which is what a
gesture in Track View's Edited mode means when it names no item. A label that
names nothing on the bench is refused naming it, and a tool given an item of
another kind is refused saying what it is (*"distance #3 is a distance, not a
track."*, *"edge #0 is an edge, not a distance."*).

**Three tools are an annotation item's, of either kind**:
`put_annotation_on_bench` and `commit_bench_annotation`
(§ "`put_annotation_on_bench` / `create_bench_edge` /
`commit_bench_annotation` / `delete_annotation`"), and
`set_bench_annotation_label`, which takes `reconstruction_label`, `item` (the
focused item where it names none) and `label`, and is Annotation View's label
field: one version, `Set the label of distance #2 to "paw width"`. Its reply
names the `item` and carries `annotation_label` and `vertex_count`. `get_bench`
lists an annotation item with `kind: "annotation"`, its `annotation_kind`, its
`origin` (`{ "annotation_index": n }` or null), its `label` and `counts`, its
`vertices` and the `camera_images` they are in, with `placed_endpoints` for a
distance, how many of its two endpoints are placed, and `get_annotation` with
`item` reads it whole.

**Eight tools are an edge item's**: `create_bench_edge`, which starts one, and
the seven that edit it, `add_bench_edge_vertex`, `set_bench_edge_vertex`,
`set_bench_edge_vertex_tangent`, `set_bench_edge_vertex_sides`,
`set_bench_edge_sides`, `reverse_bench_edge` and `remove_bench_edge_vertex`
(§ "The edge item's step tools"). `get_edge_vertex_views` reads where a vertex can be
moved.

**Three tools are a distance item's**, beside the read
`get_distance_endpoint_views`. `create_bench_distance` takes `reconstruction_label`, `camera_image` (an
index or a name) and `pixel`, and is *New Measurement from Here* without the
raise (`AppState::start_measurement`): a new distance item with endpoint A
at that pixel and nothing else, labelled by where it starts, `distance from
IMG_0042@142,198` (the image stem and the rounded pixel, with the bench's
collision suffix), put on the bench and focused in one version, `Put distance
from IMG_0042@142,198 on the bench`. Its own label is `measurement N`, the
first `N` from 1 that no stored distance and no distance item
on the bench holds. It has no origin, so its commit appends a row, with
endpoint B and the stated distance absent until
`set_bench_distance_endpoint` and `set_bench_stated_distance` give
them. An agent starts one
from a 3D point, as the 3D view's point menu does, by passing the
`camera_image` and `pixel` `get_point_reference_pixel` gives. It is refused
while a background task holds the node, on a view-only bench (in the sentence
that ends *then start the measurement again.*), and for a pixel
outside `[0, width) x [0, height)` of the image, in the commit's sentence. The
reply names the `item` and carries `camera_image` and `pixel`.
`set_bench_stated_distance` takes
`reconstruction_label`, `item` and `distance`, a string such as `"12in"` or
`"30.48 cm"` or a JSON number, and is the stated distance field: the text is
read by core's `parse_stated_distance`, a bare number in the reconstruction's
`world_space_unit` or in metres where it has none, and set in one bench
version, `Set the stated distance of distance #2 to 4.2 cm`. The reply names
the `item` and carries `stated_distance` and `unit`. Each answers `changed:
false` with the no-effect row as its `report` where the item holds that value
already, and is refused while a background task holds the node and on a
view-only bench; the distance is refused too for text that does not read, an
unknown unit, and a value that is not finite and strictly positive, in core's sentence
([annotation-view.md](annotation-view.md) § "The label and the stated
distance"). `set_bench_distance_endpoint` takes `reconstruction_label`,
`item` (the focused item where it names none), `endpoint` (`a` or `b`),
`camera_image` (an index or a name) and `pixel`, and moves that endpoint there
in one bench version: `Moved endpoint A of distance #2 to IMG_0004.jpg (412.3,
230.5)`, or `Set endpoint B of distance #2 to ...` for an endpoint not placed.
Any pixel inside the image is taken, not only one
`get_distance_endpoint_views` offers, and no tool sets an endpoint's point,
texel or 3D position, which follow from the image and pixel. It answers
`changed: false` where the endpoint is there already, and is refused while a
background task holds the node, on a view-only bench, and for a pixel outside
`[0, width) x [0, height)` of the image, in the commit's sentence
([annotation-view.md](annotation-view.md) § "Switching an endpoint's image").
The reply names the `item` and carries `endpoint`, `camera_image` and `pixel`.
Each is
refused in the panel's words ([bench.md](bench.md) § "Measurement items").

**Every step on an annotation item follows Annotation View's Auto-Commit**
([annotation-view.md](annotation-view.md) § "Auto-Commit"), which is ticked
at launch. While it is ticked, `create_bench_distance`,
`set_bench_stated_distance`, `set_bench_distance_endpoint`,
`set_bench_annotation_label` and the steps of an edge commit the item with the
step, in the same version, as `commit_bench_annotation` would: one `Edit`
version labelled with
both, `Set the label of distance #2 to "paw width" and committed distance #2
in dino`, or `Put distance from IMG_0042@142,198 on the bench and added
distance #5 in dino`, so one `undo` takes back both. While it is clear they
are bench versions that leave the reconstruction alone until
`commit_bench_annotation`. Each reply carries `auto_commit`, the setting;
`committed`, the row the item was committed under, as
`commit_bench_annotation`'s `annotation` names it (`annotation_kind`,
`annotation_index`, `replaced`), or `null` where the setting is clear or the
step changed nothing; and, where the commit was refused and the step stands on
the bench alone, `commit_refused`, the sentence. A step after which the row
already holds the item answers `committed` with that row and no second
version. The commit is refused while a camera model proposal is open on the
node, which none of the steps ends, unlike `commit_bench_annotation`.

`get_annotation_auto_commit` reads the setting and `set_annotation_auto_commit
{ "enabled": false }` sets it, as `get_timing_detail` and `set_timing_detail`
do the Action Log's checkbox (§ "`get_timing_detail`, `set_timing_detail`").
Both answer `{ "annotation_auto_commit": { "enabled": true } }`, and the set
adds `committed`. Setting it is the checkbox's call
(`AppState::set_annotation_auto_commit`): one `Display` row, `Auto-Commit on`
or `Auto-Commit off`, only when the value changes; and a tick commits the
focused annotation item at once where it holds what its row does
not and its commit is not refused, writing that commit's own `Edit` row.
`committed` names the row written, or is `null` where nothing was committed.
The setting lives for
the session.

**A `sift_files` node's bench is view-only.** `create_bench_track` puts a
point on it and every read works, but every tool that edits an item, and
`create_bench_cluster`, is refused before it reads anything else, in the
sentence that names `convert_to_embedded_patches` as the remedy and ends in
what to do after it: *then put the point on the bench again.* for a tool on a
track and *then start the cluster again.* for `create_bench_cluster`
([bench.md](bench.md) § "A view-only bench"). After the conversion,
`create_bench_track` on a point whose item has no patch frame rebuilds that
item with the point's frame, under its own label, as one version.

**There is one focused item for the viewer, and a bench can hold items with
none of them focused.** `focus_bench_item` focuses one item, a track, which
Track View edits, or an annotation, which Annotation View
shows, unfocusing whatever was focused on any node. `unfocus_bench_item`,
which takes no argument, is that panel's *Edit* box cleared: every item stays
on its bench and none is focused. Neither is a step: each pushes no version,
writes one `Selection` row, is not refused while a task holds the node, and answers as the
selection tools do, with what it left rather than a version -- the
`reconstruction_label` and `item` it focused or unfocused (both `null` from an
unfocus with nothing focused) and `changed`. **Both move the selection** as
the panels' gestures do: `focus_bench_item` selects the item's reconstruction
and its origin followed to the cursor. A track with no origin clears the point
selection. An annotation item leaves the point selection
alone and selects its stored annotation, or clears that
selection when it has none. `unfocus_bench_item` leaves the
reconstruction selected, and for a track selects the origin or clears the point
selection; for an annotation it leaves the selection as it is.
A discard of the focused item unfocuses it too, and selects as
`unfocus_bench_item` does. So `get_bench`'s `focused_item` is `null` over a
bench that has items, and also over every bench but the focused item's, and a
reader that took "non-empty" to mean "something is being edited" reads the wrong thing. A
track tool that names no `track` while no item on that bench is focused is
refused with the remedies: *"No item on bull's bench is focused. Name one with
track, focus one with focus_bench_item, or put one on with create_bench_track
or create_bench_cluster."* `activate_bench_item` and `deactivate_bench_item`
are not tools, and a call to either gets the unknown-tool error: the catalog
carries no alias for a tool whose behaviour is not the one that name
described, since an agent calling it would expect that behaviour.

**Every step answers as an edit answers**, with the version it pushed and the
sentence the Action Log recorded, plus the `item` it acted on -- a create and a
split naming what they made, a rename naming the label the item now holds, and
the commit naming the point it wrote. So `undo`, `redo` and `jump_to_version`
need no bench variant: the history they walk already holds the bench steps, and
`get_reconstruction_history` lists them among the rest. The sentence is the
**step's own**: a step that sets something else off -- putting the first item
on a bench finds the node's SIFT index, which writes a row after the step's --
writes that row as the viewer rather than as the caller, and the reply skips the
viewer's rows ([bench.md](bench.md) § "The wire"). It skips `Selection` rows for
the same reason: a commit selects the point it wrote
([edits/commit-track.md](edits/commit-track.md)), which is where the call left
the viewer looking rather than what the call did.

**A verdict is set on one observation; a pin or an unpin names one or
several.** The three tools are core's three verdict steps.
`set_bench_observation_verdict` takes `observation` and `verdict`, `in` or
`out`, and sets that row's verdict by hand, which pins it (core's
`set_verdict`); turning a row `in` while another row of the same image is `in`
is refused. `unpin_bench_observations` takes `observation`, one index, or in
its place `observations`, a list of indexes or `"all"`, and hands every pinned
one of them back to the thresholds in one step (core's `unpin_verdicts`), so
the bars decide them together and the history gains one version.
`pin_bench_observations` takes the same forms and pins every named row that is
not pinned at the verdict it has now, moving none, in one step (core's
`pin_verdicts`); it is what Track View's *Keep* heading pin does when no row is
pinned. A pin or an unpin takes exactly one of `observation` and
`observations`: a call carrying both, or neither, is refused. The reply to
`set_bench_observation_verdict`, and to a pin or an unpin that names its row
by `observation`, carries `observation`, `verdict` and `pinned`, the row's
verdict and pin afterwards; a pin or an unpin by `observations` carries
`observations`, one `{observation, verdict, pinned}` entry per named row.

**`set_bench_track_reference` makes one row the reference.** It takes
`observation` and is Track View's *Set as reference* (`AppState::set_bench_reference`,
core's `set_reference`): the row becomes the track's reference, the row its patch
bitmap is rendered from, and is pinned, as one version. The bitmap the track held
is dropped unless the row was the reference already, and the live evaluation
that follows renders it from the row and scores every row against it, so
`stage_data.reference_observation` names the row once `evaluation.state` reads
`current`. The reply carries `observation` and `was`, the reference the track
held before or null. `was` is the track's reference whether or not its bitmap
has been rendered, so it can name a row that `get_bench_track` showed as
`reference_observation: null` while a render was pending (after a step that
dropped the bitmap and kept the reference). It is refused at the cluster
stage, for an `out` row and for a row with no keypoint; a call on the
reference the track holds on a pinned row has no effect. Unpinning the
reference's row with `unpin_bench_observations` hands the reference back to the
reference-view rule's pick at the next render; where the rule picks another
row, the unpin clears every row's score and keeps the bitmap until the render
replaces it, its report ends `waiting for the bitmap to be rendered from
<image>`, and the bars judge nothing until the live evaluation renders the new
bitmap; where the unpin's repaint turns the reference's row `out`, the bitmap
goes with it and the report ends the same way. The live evaluation logs `Evaluated <label>: the
bars turned N in and M out` where its repaint moves verdicts.

**A step that had no effect answers successfully, with `changed: false`.**
Setting the verdict a pinned observation already has, unpinning rows none of which is
pinned, pinning rows all of which are pinned already, dragging the patch to the pixel
it already sits under, painting the verdicts the track already carries,
committing a track the point it wrote already holds: the
history is not moved, `serial` and `cursor` are the version the node still stands
at, and `report` is the step's **own** no-effect sentence rather than the
previous step's label. A commit that wrote nothing still names its point, as
every commit names the one it wrote -- the point that already holds the track,
with `replaced` null. `changed` is on every edit reply, not only the bench's.
Whether a step had an effect is core's to decide, with a tolerance in the units
of the value, because a pixel's round trip through a patch's plane does not
return bit for bit; the contract is written once in [bench.md](bench.md)
§ "The wire".

One commit with nothing edited is a change: the first commit of a point whose
reference observation only the display render picked (a file that stores it at
`-1`, opened with display patch bitmaps). It writes the point again so that a
save names the reference rather than `-1`, so it pushes a version, marks the
document dirty and answers `changed: true` with a new point index and
`replaced` naming the old one; a second commit of the same track has no effect
([../core/bench/editable-track.md](../core/bench/editable-track.md)
§ "The commit").

**A pixel off the photograph is brought inside it rather than refused.** The
five tools that name a pixel as a gesture -- `translate_bench_patch`,
`sight_bench_observation`, `resize_bench_patch`, `resize_bench_shape`,
`add_bench_track_observation` -- and `create_bench_cluster` take the nearest
pixel of `[0, width) x [0, height)`, and the reply says so with `clamped`,
`clamped_from` and the `pixel` used. [bench.md](bench.md) § "The wire" states
the rule and what it costs.

**A refusal is the bench's own sentence and pushes nothing**: *"Cannot commit
IMG_0042@142,198: the track is at the cluster stage; upgrade it before
committing"*, *"Cannot set that verdict: image 4 already has observation 1 in;
turn it out first"*, *"Nothing on the bench is called bull-nose."* The two
steps that read photographs refuse **inline** for everything the track alone
decides -- *"Cannot fit IMG_0042@142,198: 1 observations are in, and the track
stage needs two or more"* -- rather than starting a task that would decode a
dozen images before saying so ([bench.md](bench.md) § "The two steps that read
photographs").

**A create names its item in the same call.** `create_bench_cluster`,
`create_bench_track` and `create_track_at_pixel` take an optional `label`, the
label the item goes on the bench under, so an agent that wants its own names
needs no `rename_bench_item` afterwards, and the create stays one version and
one Action Log row. A label another item holds takes the first free ` (2)`,
` (3)`, ... suffix, the rule a minted label follows
([core/bench/bench.md](../core/bench/bench.md) § "Labels"). A rename onto a
taken label is refused instead, because a rename that took a different name
would leave the caller holding a label that names another item; a create's
reply always carries the label the item took, in `item`, so there is nothing to
misread. A label of nothing but whitespace, or one holding a control
character such as a newline, a tab or a NUL, is refused in the call, by core's
`check_label` (§ "Labels" again); `rename_bench_item` refuses the same labels.
A `create_bench_track` on a point already on the bench focuses that
track under the label it has and pushes no version. It answers `changed: false`
with a `report` of its own, *"Put point 1207 on the bench: no effect, it is on
the bench already as pt3d_a1b2c3d4_1207, now the focused item"*, because the
focus writes only a `Selection` row, which the reply skips. A `label` other
than the one that track has is refused, naming that label: *"Point 1207 is on
the bench already as pt3d_a1b2c3d4_1207, so it cannot go on as nose; rename
pt3d_a1b2c3d4_1207 to call it nose."* Dropping the requested name without a
word would leave the caller holding a label that names nothing.

**`create_bench_track` on the viewed point carries the read-only bars.** When the
point named is the viewed point (the selected point, with no item focused on its
node) and Track View's read-only bars differ from the defaults, the new track
takes those bars in the same version, and the reply's version `label` and its
`report` name the bars that differ: `Put point 1207 on the bench as
pt3d_a1b2c3d4_1207, with min ZNCC 80%`. A call naming any other point starts at
the defaults ([bench.md](bench.md) § "The viewed track").

**`create_bench_tracks` is many `create_bench_track`s as one version**, which
one undo takes back, as `delete_points` is many `delete_point`s:

```jsonc
// create_bench_tracks { "reconstruction_label": "bull",
//                       "points": [{ "point": 1207, "label": "nose" },
//                                  { "point": 88 },
//                                  { "point": "pt3d_a1b2c3d4_3410" }] }
```

It is `AppState::put_points_on_bench`, the call `create_bench_track` makes with
a one-entry list before it focuses the track. `points` holds one object per
point, each with `point`, an index or an id as `create_bench_track` takes it,
and an optional `label`. The argument is `points` because what each entry names
is a point, as in `delete_points`; the entries are objects because each carries
its own label. Each entry goes on as `create_bench_track` would put it: a label
another item holds, or one an earlier entry's item took, takes the ` (2)`
suffix; a point a track already came from keeps that track and gets no second
one, and an item with no patch frame is rebuilt with the point's, in the same
version. A point named twice counts once; where both entries name a label they
have to name the same one, and an entry with none takes the other's.

**Every entry is checked first, and a refusal changes nothing.** An empty list,
a point the reconstruction does not hold (named by its position, `points[3]:
...`), a label refused by `check_label`, a label for a point already on the
bench other than the one its track has, a point named twice under two labels,
and, when anything would change, a busy node: each refuses the whole call, and
nothing is put on. A refusal `create_bench_track` also has is in its words.

**It focuses nothing.** The focus and the selection stay as they were, and a
caller that wants to edit one of the tracks focuses it with `focus_bench_item`.
Focusing each track in turn would leave only the last one focused, and focusing
any one of them would pick a track the caller did not choose; a list put on the
bench is put there to be worked through, and which one comes first is the
caller's choice. The new track of the viewed point still takes Track View's
read-only bars: the batch moves no selection and no focus, so the viewed point
is the same for every entry, and an entry that names it is the put
`create_bench_track` would make of it.

The version's label names each kind of change, the puts and the rebuilds, by
the sentence `create_bench_track` writes for it when the call made one of that
kind, and counts it when the call made more: `Put 78 points on the bench`, with
`, point 1207 with min ZNCC 80%` when the viewed point's track took the bars,
and `Rebuilt 3 items from their points, which now carry a patch frame`, the two
phrases joined by `, and ` when the call made both ([bench.md](bench.md) §
"What a step writes"). The reply is the edit reply with `points`, one `{point,
item, changed}` per entry in the order asked: the point by index, the item it
names, and `changed: false` where that item was on the bench already and was not
rebuilt. A call whose every point is on the bench already pushes no
version and answers `changed: false` with a `report` of its own, `Put 3 points
on the bench: no effect, each is on the bench already`.

**`create_track_at_pixel` is Image Detail's *Create Track Here*.** It takes a
`camera_image` and a `pixel` and runs `AppState::start_create_track_at_pixel`,
the call the panel's menu entry and its Control+Shift click make: the
track-at-pixel cascade on a worker, which first builds the index files that are missing
([index-files.md](index-files.md) § "What reads them"), then the track put on the bench,
focused, and committed, two versions. It answers as `commit_bench_track`
does, with the commit's version, the `item` the track stays on the bench as and
the `point` it wrote, plus the `member` of the cascade that built it and a
`report` that is the sentence of the row that put it on the bench. It is not
named for the bench because what it produces is a point of the reconstruction:
the bench is where the track waits, seated on that point, in case it needs
work. Its refusals come at two times. In the call: a node that is busy, an image
with no pose, a pixel off the photograph (not clamped: a track is built at the
pixel named or nowhere) and a node whose observations are `.sift` features,
which no commit can write. After the worker: a run that cannot have the SIFT
index or the cluster patches, a tool error that says why, such as that no image
has a `.sift` file and none could be extracted; and every member refusing, which
is a tool error whose first line is the Action Log row's sentence, the last
member's stage and reason, and whose next lines are each member's stage and
reason in the order tried. Nothing is pushed in either case. It answers in two
levels like the other steps that run on a worker, and a handle's
`get_background_tasks` reports `Create track at pixel`.

**`find_nearby_tracks` is Image Detail's *Find Nearby Tracks*.** It takes a
`camera_image` and a `pixel`, and two arguments the menu entry does not offer:
`commit` (default `true`) and `label`, the group label in place of
`<stem>@<x>,<y>`. It runs `AppState::start_find_nearby_tracks`, the call the
entry makes: core's `find_nearby_tracks` on a worker, which first builds the index files
that are missing and reads the `.sift` files when
every image has one, then every usable track put on the bench under its label
and, with `commit`, the ones that are not existing points committed, all as one
version ([bench.md](bench.md) § "Find Nearby Tracks"). With `commit: false`
the tracks go on the bench and nothing is written to the reconstruction. The
reply is an edit's (the version, `changed`, and the row's sentence under
`report`) plus what was found:

```jsonc
{
  "changed": true,
  "report": "Found 3 nearby tracks in 2 layers at (412.0, 230.0) in frame_13.jpg, ...",
  "group_label": "frame_13@412,230",
  "layers": [{ "range": [4.1, 4.6], "rank": 1, "confidence": 0.87,
               "members": 2, "nearest_px": 3.2 }, ...],
  "tracks": [{ "label": "frame_13@412,230 1a pt 812", "item": "frame_13@412,230 1a pt 812",
               "point": { "index": 812, "id": "pt3d_a1b2c3d4_812" },
               "existing": true, "committed": false, "source": "points",
               "layer": 0, "rank": 1, "confidence": 0.87, "range": [4.1, 4.3],
               "pixel": [410.8, 232.9], "distance_px": 3.2, "n_views": 7 }, ...],
  "sources": [{ "source": "points", "found": 3, "skipped": null, "seconds": 0.004 }],
  "stopped_after": "points",
  "duplicates": 0,
  "far_field": null
}
```

`tracks` holds the usable tracks in label order, and a track whose build or
commit refused carries an `error` beside `item` (null when it never reached the
bench). A track whose built track repeats an existing point or a track before
it is left out of `tracks` and never reaches the bench; `duplicates` counts
them. A range's far end is `null` when it is infinite. A find with nothing
usable pushes no version and answers `changed: false` with no tracks. Its
refusals in the call are *Create Track Here*'s (a busy node, an image with no
pose, a pixel off the photograph, and with `commit` a node whose observations
are `.sift` features), and so is its failure where the run cannot have the SIFT
index or the cluster patches. A handle's `get_background_tasks` reports `Find
nearby tracks`.

**Evaluation is live, and fitting is a tool.** There is no call that evaluates a
track: every track on a bench is evaluated as soon as it is put there and again
after every change to its inputs -- a step on it, an undo or redo, a document
edit under it such as a bundle adjustment, or the search radius -- on a worker
of its own that pushes no version and writes no row ([bench.md](bench.md) §
"Live evaluation"). An evaluation measures every observation where it sits and
moves nothing -- no keypoint, no position, no frame -- and drops nothing: a row
it could not read carries a `reason` sentence in place of a score, which is what
an agent looking at a suspect track needs. `get_bench` and `get_bench_track`
carry each track's `evaluation`, whose `state` says which numbers they are
returning: `current` when they are the evaluation of the track as it stands,
`evaluating` when an evaluation of the current inputs is running or waits to
start (`running` says which) and the numbers are the previous evaluation's,
`refused` or `failed` with the `reason`. An agent that has just made a step
reads again until `state` is `current`. How far from each observation's own
pixel the correlation peak is looked for is the track's `max_shift_px` bar, set
with `apply_bench_track_thresholds`, so it is one version and moving it
evaluates the track again; there is no separate search radius.
`fit_bench_track` is the step that moves a track, and it ends by evaluating its
own result. A fit of a track-stage track
with fewer than two `in` observations is refused where an evaluation of the
same track is not. `fit_bench_track` and `set_bench_track_stage` take an optional
`sigma_px` (a positive number of pixels), the per-axis noise the point-or-bearing
test weights the sightings at in place of the reconstruction's measured
reprojection noise; a reconstruction holding no finite point measures none, and
a fit or upgrade there without it fails, saying so.

**`fit_bench_track_normal` turns the patch and keeps its centre.** It runs the
normal step its required `normal` names, with that step's settings (§ "The
`normal` argument"). `grown_plane_normal` and
`masked_plane_normal` are Track View's *Grown Plane Normal* and *Masked Plane
Normal*. `grown_plane_normal` moves no keypoint, so a
`fit_bench_track` after it relocalizes the keypoints on the turned patch, and
its `report` gives the plane's σ along its weakest and strongest directions and
says *low confidence* when that precision is low, as Track View's Action Log row
does ([track-view.md](track-view.md) § "The toolbar"). `masked_plane_normal` runs Grown
Plane Normal, then the plane fitted to the member cells of a square three patch
widths across around the point, round by round. It reads each view at its
keypoint and moves no keypoint. A later call on the same track in the session starts from the per-cell
state the last one left, and skips the Grown Plane stage, while the track still
has the patch frame that call left it at ([track-view.md](track-view.md) § "The toolbar"). Its `report` gives
the Grown Plane stage's turn, how the masked fit ended and after how many
rounds, its σ along its weakest and strongest directions, the member cells, the
mask's share of the patch, the share of it off the plane, and the masked fit's
own turn, and, on a node that holds patch surfaces, ends with what the step
measured of the patch's surface (`; with a measured patch surface of 512
texels`, or `; with no measured patch surface, as …`): there the track carries
that surface, which `get_bench_track`'s `stage_data.patch_surface` reports and
`commit_bench_track` writes ([track-view.md](track-view.md) § "The toolbar"). It
is refused in the call, before a photograph is read, at the cluster stage, with
no patch yet, at infinity and with fewer than two `in` observations, in a
sentence that starts *"Cannot take the grown-plane normal of …"* or *"Cannot take the masked-plane normal of …"*.
It runs on a worker and answers in the two levels `fit_bench_track` does: inside
the reply window, an edit's reply (`serial`, `cursor`, `label`, `dirty`,
`report`, `changed`), and after it a `running: true` handle whose `operation` is
`Grown plane normal` or `Masked plane normal`. Like the
other bench steps that run on a worker, the reply carries no `item`.

**A fit's sentence names the representation the rays earned.** Finite or at
infinity is the decision a fit makes over a distant track
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "Finite
points and bearings"), so the reply carries it in the deciding test's own terms
-- `at infinity along (0.553, -0.809, -0.198): depth score 4.2 and midpoint
bound 0.0 under the 25 threshold, at 0.216 px noise over 8 rays up to 0.312 deg
apart` -- along with how many sightings the walk bound left at their seeds. The
reason, the numbers it was judged on and the noise level are how an agent tells
a depth the photographs support from one they do not, so every fit's sentence
carries them. A number that means nothing for the outcome (a bearing's
distance, the likelihood ratio of a point fit that did not run) is left out
rather than printed as `NaN`. `get_bench_track`'s `stage_data` then says which the track
is: `at_infinity`, with the coordinate under `direction` for a bearing and
`position` for a place, the other `null`. That flag is the **track's** and not
its patch's `w`, so a point put on the bench from a node with no patch frames --
every row of a `sift_files` value -- publishes the bearing it is. Under one name an agent could read a
unit direction as a point one unit from the world origin, which is the one thing
a bearing is not; each observation's `track` block likewise carries `walked_px`
exactly when the last fit refused to move that sighting, the number being how far
the peak sat, with `walked_to`, the pixel the walk would have reached, and
`walked_blur_matched_zncc`, the blur-matched score of the tile there against
the stored bitmap (null where there is none), the one judged, to set beside
the row's `blur_matched_zncc` at its seed, with
`walked_blur_matched_zncc_middle` and `walked_blur_matched_zncc_grid` beside
it, and `walked_plain_zncc`, `walked_plain_zncc_middle` and
`walked_plain_zncc_grid`, the same tile read plain, and `clamped_at_reach`,
true where the last fit took the keypoint the step through the track's
measured surface held at its one grid px reach. **Both the
`cluster` and the `track` block carry a middle reading beside the whole-patch
one** (the cluster block's `zncc_middle` beside `zncc`, the track block's
`plain_zncc_middle` beside `plain_zncc` and `blur_matched_zncc_middle` beside
`blur_matched_zncc`): the same samples correlated over only the middle square
of the patch, half its width, so a high whole-patch reading with a low middle
reading is an agreement carried by the patch's surroundings rather than by the
pixel's own neighbourhood (see
[`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
middle ZNCC"). It is null where the whole-patch reading is, where the middle is
flat, and on a track read back from a committed point before its first
evaluation. **Both blocks also carry a ZNCC grid** (the cluster block's
`zncc_grid`, the track block's `plain_zncc_grid` and `blur_matched_zncc_grid`),
the same samples correlated over each cell of a three-by-three split of the
patch with every pixel weighted equally, as three rows of three from the
top-left in the layout the tile is drawn in (§ "The ZNCC grid" of the same
spec), with null in a cell the patch is flat over and null for the whole grid
where the whole-patch reading is null. No field of the `track` block is a bare
`zncc`. The grid covers the whole square
of the patch, corners included. **Both blocks also carry the ZNCC
self-similarity radius** (§ "The
ZNCC self-similarity radius" of the same spec): `zncc_self_similarity_radius`
and `zncc_self_similarity_radius_middle`, how far in grid px the tile
and its middle square slide over themselves and still match themselves, `3`
meaning 3 or more; `zncc_self_similarity_radius_grid`, the same for each
ninth, as three rows of three; and `zncc_self_similarity_surface`, the tile's ZNCC against itself at
every shift of the `(2r + 1)²` square as rows of numbers from `(dx, dy) = (-r,
-r)`, with null where the tile is flat, beside
`zncc_self_similarity_tolerance`, the deficit the tile was judged by, so the
region of matching shifts is the surface at or above `1 -` that value; and
`zncc_self_similarity_ellipse` and `zncc_self_similarity_ellipse_middle`, the
ellipse of that region for the whole tile and its middle, as
`{"grid_px", "image_px", "patch"}`: `grid_px` in patch-grid px (at the track
stage, the reconstruction's patch resolution `R` below), its semi-major axis the
radius; `image_px` in the photograph's px, null where the tile's centre does not
project; and `patch`, `{"kind", "unit", "ellipse"}` along the patch's `u` and
`v`, with either `kind` `"length"` and `unit` the reconstruction's
`world_space_unit` (null for scene units, where the file names none) or `kind`
`"angle"` and `unit` `"deg"` for a patch at infinity; `patch` is null at
the cluster stage, which has no patch. Each ellipse is `{"axes",
"axes_is_at_least", "major_angle", "matrix"}`: `axes` `[semi-major,
semi-minor]`, each capped at the largest radius searched in `grid_px`, which the
other units map;
`axes_is_at_least` per axis, true where the true length may be larger, because
the region at the level runs off the square searched, a shift with no reading
beside it could hide more of it, or the length reached the largest radius
searched (the cap); `major_angle` in radians in `[0, π)` from the frame's first
axis towards its second (grid and image `x` right towards `y` down, the patch's
`u` towards `v`), null for a circle; and `matrix`, the 2×2 `E` with
`dᵀ E⁻¹ d = 1` on the ellipse. `zncc_self_similarity_ellipse_grid` is each
ninth's ellipse in grid px, as three rows of three, null for a ninth with no
reading
([`../core/patch/zncc-self-similarity-radius.md`](../core/patch/zncc-self-similarity-radius.md)
§ "The ellipse in other units"). Each is null where the tile could not be read.
Each track-stage row also carries the geometry of its patch in its
photograph, which needs no photograph and is reported whatever the evaluation
says: `patch_jacobian`, the Jacobian of the warp from the patch grid to the
photograph at the patch's centre, `[[dx/dcol, dx/drow], [dy/dcol, dy/drow]]` in
photograph px per patch-grid px, read from the patch re-anchored where the row
sits; and `patch_zoom`, `[least, most]` patch-grid px per photograph px, the
reciprocals of its two singular values, which Track View's *Zoom* column
prints. The grid is the reconstruction's patch resolution `R`, which
`stage_data` reports as `patch_resolution`: the edge of its patch bitmaps
(`patch_bitmap_resolution` in the `.sfmr`), else the evaluation's 24. It is the
grid the shift and the `grid_px` ellipses are in, and not the 64 texels Track View
draws a tile at. Both are null at the cluster stage, on a track with no patch yet, for a
row with nothing saying where it sits, and for a patch whose centre is behind
the camera or outside the camera model's domain; `patch_zoom` is null as well for
a patch seen edge on ([`bench.md`](bench.md) § "The wire"). Each row also
carries `sampler`, the sampler its tile is rendered with by the evaluation, the
bitmap render and Track View, which the sampler rule reads from `patch_jacobian`:
`anisotropic` where one mip level for both axes would read the less compressed
axis `sampler_minor_axis_loss` times too coarsely, that is at least `1.5`, and
the larger singular value is at least `√2`, and `bilinear_mip` otherwise; both
are null where `patch_jacobian` is, and `sampler_minor_axis_loss` is null as
well where it is not finite
([`../core/camera/image-warping.md`](../core/camera/image-warping.md) §
"Choosing the sampler per view"). **A track-stage `track` block also carries
the reference view's readings**
([`../core/patch/reference-view.md`](../core/patch/reference-view.md)):
`viewing_angle_deg`, the angle between the patch's normal and the direction to
the camera at the keypoint, `0` facing the patch; `tilt_direction_deg`, the
direction in the patch's plane, in degrees from `u` towards `v`, of the ray from
the camera, null within `0.1°` of facing; `coverage`, the share of the `R×R`
tile's samples on the photograph; and `clipped_share`, the share of the
photograph's pixels inside the tile's outline that are `255` in any colour
channel. An `in` row also carries `pair_zncc`, the median of its pairwise ZNCCs
with the other `in` rows; `pair_zncc_grid`, the same per ninth, three rows of
three, null in a ninth with no reading; `cell_deficit`, the most its
`pair_zncc_grid` falls below the track's typical agreement, the median over
the `in` rows whose tile covers the ninth, in a ninth whose typical agreement
is at least `0.5` and where its own tile holds texture and lies wholly on the
photograph; and
`reference_view`, `{"is_reference", "cost", "cost_ratio", "terms",
"costliest_term", "excluded_by"}`, the reference-view rule's decision
([`../core/patch/reference-view.md`](../core/patch/reference-view.md) § "The
rule"). The rule gives each row a cost in grid px and picks the lowest:
`cost` is the row's, null for a row left out and where it is not finite, and
`cost_ratio` its cost over the pick's, `1` on the pick and null where the cost
or the ratio is not finite or there is none;
`terms` is `{"radius", "radius_read", "capped_radius", "angle", "agreement",
"cells", "coverage", "clipped", "clipped_allowance"}`, the self-similarity radius in grid px and
whether it is the row's own, the step on a radius read at the cap (`1.5`
where the radius is at the largest radius searched, a lower bound, else `1`),
the angle factor `1 + 0.25 tan θ` (null where it is not
finite), the four penalties, each `1` inside its band, and the track's
clipping allowance, the share of each row's clipped share the clipping
penalty does not charge, or null for a row left out;
`costliest_term` is the term that adds most to the row's cost over the pick's
(`sharpness`, `capped_radius`, `angle`, `agreement`, `cells`, `coverage`,
`clipped`), null for the pick and a row left out; `excluded_by` is why the rule left the row out
(`no_tile`, `coverage` for less than 90% of its tile on the photograph, or
`back_facing` for a row that sees the patch at 90° or more, edge on or from
behind, where no patch is drawn), or null. These are null on an `out` row,
which the rule
does not consider, and `stage_data` reports the row the rule picked as
`reference_view_observation`, null where it picked none; a step that turns a
row `out` clears its standing and has the rule pick again among the rows still
`in`, so `reference_view_observation` never names an `out` row. No bar judges
them.

**Each row also carries `colour_residual`**, what Track View's *Colour* column
prints: what the row's view shows less what the reconstruction's colour model
predicts for it, in stops, positive where it is brighter
([`../core/reconstruction/colour-residual.md`](../core/reconstruction/colour-residual.md)).
`level_stops` is the mean over the three channels, `chroma_stops` how far they
depart from it, `level_uncertainty_stops` and `chroma_uncertainty_stops` the
size expected of each in a view the model describes, and `stops_rgb` the value
per channel. It is read by the evaluation over the `in` rows, and an `out` row
is compared with those. It is null for a view with no residual, as every view is
where no image is calibrated, at the cluster stage and until an evaluation has
read it. While `evaluation.state` is `evaluating` it is the previous
evaluation's, as the numbers under `track` are, and null on a row whose numbers
the step removed. No bar judges it.

**`stage_data.patch_surface` is the patch surface a commit writes**, on a
node that holds patch surfaces: `{"status": "measured", "included_texels":
512}`, or `"unmeasured"` with every texel included, read in the track's patch
as it stands, so a patch moved off the surface it was measured in reads
unmeasured; `null` for a track that carries none, and on a node that holds no
patch surfaces at its surface's resolution (one whose surfaces were dropped
after the track was put on the bench), where a commit writes none
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
patch surface").

**`masked_plane_cells` says what Track View's *Heights* column
draws for the track**, beside `stage_data` and not in it, since it is session
state kept beside the track and no part of what a commit writes
([track-view.md](track-view.md) § "The masked-plane cells"). It is `null`
where the column's cells are all empty: no `masked_plane_normal` has run on
the track in the session, or the track no longer has the patch frame the last one left it
at. Otherwise it is `{"cells_per_side": 35, "height_scale": 0.012,
"observations": [{"observation": 0, "camera_image": 3, "matched_cells":
1201}, …]}`: the cells along one side of the square the step read, the height
in patch half-extents at which a cell is drawn in the full colour of its side
of the plane, and the rows that draw cells, each with how many of the cells
its view matched. A row is left out where the fit has no positions for its
image, and where its keypoint has moved since the step read it. An agent reads
it to know that a `screenshot` of `track_view` shows the cells and on which
rows. The column has no widget in `get_widgets`: its heading orders nothing,
so it is no button.

**`stage_data.reference_observation` is the reference in use**, the row the
track's stored bitmap is rendered from, and `stage_data.has_bitmap` says whether
there is a bitmap. `stage_data.bitmap_pending` says whether that bitmap is kept
only until the next render replaces it: an unpin handed the reference to the
reference-view rule, whose pick is another row, so no row is scored against it
and each read row's `reason` says so; the live evaluation's render, or pinning
the reference's row again, ends it. `stage_data.bitmap_for_judging` says whether that bitmap is
one rendered only so the bars can score the rows of a track whose `in` rows
make no bitmap, because fewer than two of them carry a keypoint or the rule
finds none of them eligible: from the rule's pick among every row with a
keypoint, `in` or `out`, so that loosening a bar can bring rows back, and none
where no row is eligible. It names no row, a commit
does not write it (where the reconstruction stores bitmaps the commit is
refused, and elsewhere it writes no reference observation), and the next
evaluation whose `in` rows make a bitmap replaces it
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
stored bitmap's reference"). It is null where the track has no bitmap and for a bitmap
that is the render of no row: a bitmap for judging, a fused mean an older
file stores, one stored before the
reference was recorded, or the render of an observation an edit has since
removed from the point
([`../core/patch/reference-view.md`](../core/patch/reference-view.md) § "The
stored bitmap"). Such a bitmap is held by no pin: the first evaluation that
renders the bitmap where the rule picks a row renders it from that pick, so for
a point stored at `-1` with a
bitmap (every point of a file older than `.sfmr` v12 that stores bitmaps) the
evaluation that renders from that pick reports `reference_observation` and
`reference_view_observation` equal, on the bench and in `get_point`'s
evaluation block alike; where the rule picks no row, that bitmap stands and
`reference_observation` stays null. Which row it is follows the pin of the row that holds it
([bench.md](bench.md) § "The reference"). While that row is pinned every render
renders from it, whichever row the rule picks, so `reference_observation` and
`reference_view_observation` can differ; a track put on the bench from a point
has every row pinned, so the point's stored reference stays until the person
unpins its row. Unpinning the row hands the reference to the rule's pick at
the next render. Where the rule picks another row, the unpin clears every
row's score against the bitmap and keeps the bitmap until the render replaces
it, so until the live evaluation renders the new bitmap `reference_observation`
still names the old row (a commit in between writes that bitmap and that row)
and the bars have judged nothing; the evaluation then renders from the pick, scores
the rows and judges them, and its Action Log row says what the bars moved.
While the row stays unpinned the reference follows the pick at every
evaluation, so the two fields differ on an unpinned row only until that render
and where the pick alternated between rows within one evaluation.
`set_bench_track_reference` makes a row the reference and pins it.
A step that sights the reference's row elsewhere drops the bitmap and keeps the
reference, and the live evaluation renders a new one from the same row; one
that takes the row off the track or turns it `out` drops both, and the live
evaluation renders a new one from the rule's pick. Either way it scores every
row against the new bitmap.

**A track-stage row's `blur_matched_zncc` is its score against the stored
bitmap**
([`../core/patch/blur-matched-zncc.md`](../core/patch/blur-matched-zncc.md)
§ "Scores against the stored bitmap"): the windowed ZNCC of its tile with the
bitmap over the samples both have, after the bitmap alone is blurred to the
row's sharpness where it is sharper along every direction by the ratio of 1.25,
with `blur_matched_zncc_middle` and `blur_matched_zncc_grid` read against the
same blurred bitmap. The min ZNCC bars, whole and middle, judge them, and the
cells are coloured by them. Beside them are `plain_zncc`, `plain_zncc_middle`
and `plain_zncc_grid`, the same read against the bitmap as stored, equal to
the blur-matched ones where the bitmap is not blurred; `bitmap_blur_sigma`, that blur's width in grid px, `0`
where read plain; and `sharper_than_bitmap`, true where the row's tile is
sharper than the bitmap along every direction. The reference's own row reads
`1` for both scores, whole, middle and every ninth, `0` for `bitmap_blur_sigma` and null for
`sharper_than_bitmap`. Each is null on a row of a track with no bitmap, before
the first render, on every row while an unpin that handed the reference on
leaves the kept bitmap pending its render, and on a row whose score could not
be read, and `reason` then says why (`there is no bitmap to score it against`
for the first, `the bitmap is to be rendered again before the row is scored`
for the second); the bars leave such a row's verdict where it is. No bar
judges the `plain_zncc` fields. A commit writes `blur_matched_zncc` as the
observation's confidence, and a track put on the bench from a point carries
that confidence as its `blur_matched_zncc`, with no `plain_zncc`, until the
first evaluation. The keypoint localizer aligns every row to the render of the
track's reference observation, and `seed_shift_px` is how far the peak of that
alignment sits from the row's keypoint, `0` on the reference's own row. Where
the localizer could not read the row `seed_shift_px` is null and `reason` names
its refusal, whether or not
the row has a score; where it has a score every bar but `max_shift_px` judges
it, and a row whose ray grazes the patch plane is painted `out` whatever its
readings. The
`thresholds` block and `apply_bench_track_thresholds` carry the matching bars,
eight in all: at the track stage `min_zncc`, `0.70` on a new track, and
`min_zncc_middle`, `0.50` on a new track, which judge the blur-matched score
against the stored bitmap and its middle; at the cluster stage
`cluster_min_zncc` and `cluster_min_zncc_middle`, `0.7` each, which judge the
achieved template ZNCC and its middle; a middle bar is off at `0`; and `max_zncc_self_similarity_radius`, in patch-grid px and `2.5` on a
new track, which judges `zncc_self_similarity_radius`: a row whose tile reads
further is painted `out`, a row with no reading clears it, and at `3`, the
largest radius read, it turns nothing out. `max_projection_error_px`, in
source-image px and `40` on a new track, judges `reprojection_error`, or
`projection_offset_px` before the track is triangulated, at the track stage
only; `0` turns it off, and a row with no reading clears it.
The bound is the track's `max_shift_px`, 6 px by default on the bench. **A refused
walk is accepted with `sight_bench_observation`**, passing `walked_to` as the
`pixel`: that is Track View's *Accept walk*, and like any placed sighting it pins
the observation and drops the measurements read at the seed. No tool of its own
carries it, because what it writes is exactly what that tool writes.

**Eight of the forty-eight are the patch a track is**, and they are the
wire's half of the handles the two panels offer
([multi-panel-image-browser.md](multi-panel-image-browser.md) § "The bench
layer"). **Each is named for the part it acts on** -- the patch, one sighting,
or a cluster sighting's parallelogram -- and **four verbs carry them, no two of
them synonyms**: `translate` moves the centre, `resize` changes the half-length,
`spin` turns the square about its normal and `tilt` turns the normal itself.

`translate_bench_patch` moves the patch, and it takes exactly one of two ways to
say where it goes: `by`, a displacement `[u, v, n]` on the patch's **own
orthonormal axes** in scene units, or a `pixel` with the photograph it is in,
which the centre of the square drawn there lands under. `resize_bench_patch`
sizes it, again by one of two: a world `half_length` with an optional
`moved_edge`, or an `edge` (`"+u"`, `"-u"`, `"+v"`, `"-v"`) and a `pixel` with
the photograph it is in, with the **opposite edge left where it is**.
`spin_bench_patch` turns it by `angle_deg` about its own normal. The pixel is
unprojected onto the plane of the square drawn in that photograph, parallel to
the patch's, so an edge lands there exactly through
whatever distortion the lens has, and because a patch is square the whole square
follows one scale. **A pixel form names its photograph as exactly one of
`observation` and `camera_image`.** An `observation` means that sighting's
outline, the patch slid across its line of sight onto its keypoint's ray, and the pixel
is in its image. A
`camera_image`, an index or an `.sfmr` relative path as everywhere else, means
the patch as it stands seen in that image: Image Detail's ghost outline, and the
only way to reach an image the track has no sighting in. Both at once is refused
with a sentence naming the two, and the reply carries whichever was used.

**The schema marks only `reconstruction_label` required on these two tools.**
Every argument of either form is optional in the schema, because JSON Schema's
`required` list cannot say "this group or that one", and listing both forms as
required would make every call the server accepts invalid against the schema.
The parser enforces the rule instead: a call that gives both forms, neither,
or an edge argument of the other form (`edge` with `half_length`, or
`moved_edge` with a pixel) is refused with a sentence that names the two
spellings, which an agent can act on more readily than a `oneOf` mismatch.

**The cluster stage's own two are tools of their own**, because there is no
shared geometry there and what is turned or sized is one sighting's
parallelogram: `resize_bench_shape` and `spin_bench_shape` take an
`observation` and do that image's pixel arithmetic, and
`shape_bench_observation` states the whole 2x2 `shape` outright. Each of
`resize_bench_patch`, `spin_bench_patch`, `resize_bench_shape` and
`spin_bench_shape` refuses the other stage and names the tool that belongs to
it, which is why each pair is two names rather than one with an optional
observation. `shape_bench_observation` has no track-stage counterpart, so it
names none: the step itself refuses a track-stage track, in the words *"Cannot
edit that patch: that is a cluster-stage step and this track is a track"*.

**The displacement's normal part and `tilt_bench_patch` name no pixel at
all**, being the wire's half of the two handles no sighting carries. The
`n` of a `by` moves the patch that many scene units along its own outward
normal, positive toward the face the patch shows: a sighting says which ray the
patch lies along and nothing about how far down it the surface is, and a mixed
`by` that moves it across the plane and along the normal at once is allowed.
The tilt turns the patch to face the outward `normal` named, by the **least**
rotation -- the one about the axis square to the old normal and the new one --
so no spin about the normal comes with it, that being `spin_bench_patch`'s; a
sighting says nothing about which way the surface under it faces either. Both
are settled by these tools or by the drags they share their steps with, the
normal's own segment and the arrowhead at the end of it, in the 3D viewer or in
Image Detail, where the drag is read through the photograph's own camera. A track at infinity refuses both, its normal being its own bearing,
while carrying a purely tangential `by` like any other.

**A tilt stops 80 degrees from any observation's camera**, which is where that
photograph would be looking along the surface rather than at it and its tile
would be a smear of a few pixels stretched over the square. The allowed normals
are the intersection of one spherical cap per observation, so the step walks the
arc toward what was asked and stops at the last allowed normal on it; the
sentence then ends *"stopped 80.0 degrees from IMG_0042.jpg"*, naming the
observation's image. An observation already past the cap constrains nothing, or
a track that starts outside the region could never be turned back into it. The
reply's `normal` is the unit normal the patch faces after the step, read back
off its patch frame, so a stopped tilt reports where it stopped rather than the
normal that was named.

**At the track stage the patch is the thing every sighting is a view of**, so
the two tools that move its centre -- the translation and a resize that names a
moved edge -- carry **every** observation's sighting with the patch, and the
outline moves in every image at once. A keypoint marks where its photograph
sees the patch's centre, so that photograph sees the patch slid across its line
of sight onto the keypoint's ray, at `q_i` where the ray meets the plane through
the centre facing that camera; a move by `d`
puts the keypoint at the projection of that slid centre carried with the patch
(`OrientedPatch::carried_slide_center`). Where the displacement runs
along the plane the photographs see nearly the same displacement; where it runs
along the normal they see *different* ones, and that spread is the parallax the
old depth was wrong by. The sighting the call came through lands under the
pixel it named, because the pixel is read against that sighting's slid square.
A resize that names **no** moved edge, a **spin** and a **tilt** all leave the
centre where it was, so they move no keypoint. The gestures are what make a patch
workable: it can be slid, turned, sized and aimed until it covers the piece of
surface a person means. None of
them pins anything, because where the patch is says nothing about whether a
sighting belongs to it. `sight_bench_observation` is the one that moves a single
sighting: the cluster stage's dot, where there is no shared geometry, the track
stage's dot with Track View's *Lock* cleared, and a script placing one keypoint
of a track-stage track by hand. The lock itself is not on the wire; the tool a
caller picks is the choice it makes. It writes that
observation alone, pins it, and drops the measurements read at the old pixel.

**`duplicate_bench_item` is how a second patch over neighbouring ground is
started.** A patch slid, turned and sized until it covers one piece of surface
is most of the work of covering the piece beside it, so the copy carries
everything that describes the geometry and the judgements about it -- the stage
and its data, every observation with its keypoint, seed, shape, verdict and pin,
the measurements, the thresholds -- and drops exactly one field: the **origin**.
That is what makes a commit *replace* a point, so without it the copy's commit
creates one, which is what it must do; otherwise the second commit would delete
what the first wrote. The copy is the focused item and the reply names it, as a
split's does.

**One of the forty-eight reports the index files**, the node's SIFT index and
its cluster patches, which are the node's rather than any track's: `get_bench`, under
`index_files`. No tool builds, opens or closes either
file: every step and reply that needs one finds it in the workspace
([sift-index.md](sift-index.md) § "When it is looked for again"), and the steps that read
one build it. The names such tools
had, `build_index_files`, `build_sift_files`, `open_index_files`, `close_index_files`,
`open_cluster_patches` and
`close_cluster_patches`, are refused as unknown tools, with no alias, as
`point_track` is (§ "`panel`").

**The reply says which state each file is in**, as they are on disk when it is made:
`current` when the workspace has one of this node's images, and `none`
otherwise ([sift-index.md](sift-index.md), [index-files.md](index-files.md)). The three
bench steps that read the files, `search_bench_track_descriptors`,
`create_track_at_pixel` and `find_nearby_tracks`, build what is `none` in their run, the
search the index alone, as `resect_camera_image` builds the cluster patches: from the slow
queue where there is something to build when they are started, with the build as the phase
that `get_background_tasks` shows. The path and the counts are `null` when there is no file.

**`search_bench_track_descriptors` is the third way an observation reaches a
track**, beside the pixel and the point, and the only one that proposes several
at once: it asks that index which photographs hold the patch around one
observation and seeds a candidate in each by the affine warp the index
recovered. At the track stage it then looks for the patch in each of those
photographs and moves the candidate onto it. Where the warp's place is within
`max_shift_px` of the patch's projection, it looks that far around the
projection. Where it is not, or that finds nothing, it looks around the warp's
place. A candidate found from neither stays at the warp's place. The
sentence it reports says how many moved, how far, and how many were not found.
It names its `observation`, because the patch it searches from is one
sighting's and not the track's; an image the track already names is left alone
whatever its verdict, and how many those were is in the sentence it reports.

**`search_bench_track_geometry` asks the same question of the reconstruction
instead of the index.** It projects the track's surfel into every camera of the
node, drops the ones that do not face it or hold it behind them, and scores each
survivor's rendered patch, where a keypoint search within `max_shift_px` of the
projection finds it, against a reference fused from the named `observation`
and the track's `in` sightings -- the per-point form of the view expansion `sfm
embed-patches` runs ([../core/bench/editable-track.md](../core/bench/editable-track.md)
§ "Searching by geometry"). The bars are the track's own
`geometry_search_min_relative_zncc` and, for a photograph found further than
half that distance from the projection,
`geometry_search_min_relative_zncc_long_move`, so
`apply_bench_track_thresholds` moves what the next search admits. It needs the
**track stage** and a fitted surfel, and is refused at the cluster stage, which
carries no geometry to project; it reads no index, so it answers on a node that
has none. Each admitted image arrives where the patch was found, with
`sweep` provenance and no verdict, a photograph whose best match is on the edge
of the search is refused, the sentence it reports says how many moved, how far
and how many were refused so, and an image the track already names is left
alone, so repeating the call changes nothing.

## Addressing

The wire vocabulary is chosen so that an id an agent reads in one reply is an id
it can send in the next, and so that ids stay meaningful when the human does
something in the GUI in between.

**Reconstructions are addressed by label.** `scene::unique_label` guarantees
labels are unique across the scene — that is why it exists — and a label
survives every edit of the node it names, and a node replaced under a fresh
`ReconId` keeps it. An agent holding
`"global"` still holds `"global"` afterwards; an agent holding `ReconId(4)`
holds nothing.

The label is the whole of it: unique across the scene, stable across an edit,
and the only reconstruction handle the wire carries in either direction. The
`ReconId` stays inside the process.

To tell whether the data under a label changed, an agent compares
`content_hash`, which `get_scene` reports for every reconstruction. It is **the
hash the version's own point ids are minted from**, which is what makes it
usable in both directions: an agent holding the field and an agent holding an id
read off a point of that version are holding the same eight digits, so the field
can be compared *and* an id can be written from it.

Which hash that is follows the id minting ([goto-point.md](goto-point.md)). A
version whose edit brought points into existence names those points by that
edit's own content hash -- a point no base holds has no base row to be named by
-- and that hash is a function of the base **and** of what was added to it, so
it is a genuine statement about the edit. Every other version names its points
by the hash of the base it is showing. A point edit that adds nothing therefore
leaves the field where it was, because it leaves every id where it was; only a
hash that some id actually carries ever appears here.

**Camera images are addressed by index or by name**, and `list_camera_images`
returns both. The name is the `.sfmr` relative path and is what appears in every
other tool's output, so an agent that grep'd a log for a filename can use it
directly.

**Points are addressed by `pt3d_<hash>_<index>` or by bare index**, per
`goto_point`.

**Intrinsics records are addressed by index only** — a `CameraIntrinsics` has no
name to address it by. Being the one handle it has is why the argument can be
`camera_intrinsics_index` at all: with a single spelling, the field can say
which attribute it carries, where `camera_image` cannot.

A ref to a reconstruction that has closed, or an index past the end, is a tool
error naming what is actually loaded — never a silent no-op. Refs go stale here
for exactly the reason they go stale inside the viewer, and the reply says so.

## Threading

The central constraint, and the reason the surface is a *command vocabulary*
rather than a view onto `AppState`:

> **Application state stays single-threaded on the GUI thread.** No
> `Arc<Mutex<AppState>>`, no shared read handle. Every MCP command is applied at
> exactly one point in the frame.

`AppState`, `Viewer3D` and the renderer are threaded through the frame as
`&mut`, and the existing panels rely on that — `TabContext` hands out seven
simultaneous `&mut` borrows, the SIFT cache and the photograph cache are
split-borrowed against the scene on purpose. Wrapping any of it in a lock to let an HTTP thread
peek would either deadlock against those borrows or force a redesign of half the
crate. It would also introduce the one bug class this design refuses to have: an
agent observing the scene mid-mutation.

So the server never touches app state. It builds a command, hands it to the GUI
thread, and waits for the answer.

```
 HTTP thread (tokio)                    GUI thread (winit)
 ───────────────────                    ──────────────────
 tools/call arrives
   │
   ├─ Command + oneshot::Sender ──────► mpsc::UnboundedReceiver
   ├─ proxy.send_event(McpRequest) ───► event loop wakes, request_redraw
   │                                      │
   │                                    run_ui_and_paint
   │                                      ├─ drain_mcp ◄── observes the window, applies every queued command
   │                                      ├─ prepare_uploads
   │                                      ├─ render_scene
   │                                      ├─ run_egui_pass
   │                                      │    ├─ feed_mcp_input ── an input step's events
   │                                      │    └─ capture_mcp_widgets ── the frame's widgets, if asked for
   │                                      ├─ resolve_mcp_widgets ── widget listings
   │                                      ├─ encode_screenshot_copy ── the surface, if one was asked for
   │                                      ├─ submit + present
   │                                      ├─ process_pick_readback
   │                                      └─ resolve_mcp_deferred ── screenshots
   ◄── oneshot reply ──────────────────────┘
   │
 tools/call returns
```

What this arrangement gives:

- **Commands land before uploads.** `drain_mcp` runs first in
  `run_ui_and_paint`, ahead of the title sync and `prepare_uploads`, so a
  command's effect is in the very frame the agent's request woke. An agent can
  `set_view` then `screenshot` and get the new view.
- **Waking is already solved.** `UserEvent` grows one variant, `McpRequest`;
  `EventLoopProxy` is `Send + Clone`, and `App::user_event` already calls
  `request_redraw`. An idle viewer that renders a couple of frames and stops
  wakes on the first request and goes back to sleep after it. The variant
  carries nothing — the request travels over the channel, and one wake covers
  however many requests arrived alongside it.
- **A reply is a snapshot.** It was built at one instant with exclusive access,
  so a `get_scene` can never straddle a load.
- **Screenshots defer honestly.** `drain_mcp` gets `Outcome::Deferred` back for
  a command whose answer needs the frame to have happened; `App` holds it until
  the readback phase, after the present, and replies there — so the picture is
  the frame the request woke, including whatever else was applied alongside it.
  A frame can bail before that — GPU state not up yet, a surface that could not
  be presented — so a redraw is requested again while anything is still
  deferred, and a deferred screenshot simply waits for the next frame. An idle
  viewer asks for no frames of its own, and without that the screenshot would
  sit until the caller's timeout rather than until the next frame.
- **The surface copy is the one thing that happens mid-frame.** A window or
  panel screenshot cannot be answered after the present, because the texture is
  gone by then; the copy into a readback buffer is encoded between the egui pass
  and the present, into the frame's own encoder, and only in a frame that has
  such a screenshot waiting (§ "screenshot", "Mechanics"). Everything after that
  — the map, the crop, the PNG — is still in the readback phase.
- **Input is the one thing fed into the egui pass.** `click`, `hover`, `drag`,
  `scroll`, `press_key` and `type_text` are applied in the drain like every
  command, which checks what the window snapshot can check (a minimized window, a panel that
  is closed or behind a tab, a point outside the target's last laid-out size)
  and queues them on `App::mcp_input` (`mcp::InputQueue`) as a list of
  per-frame steps, rather than on `App::mcp_deferred` with the other deferred
  calls. From there each runs a step per frame: `App::feed_mcp_input` appends
  the step's events to `RawInput.events` straight after `take_egui_input`, so
  they sit behind whatever the real mouse and keyboard sent that frame and ahead
  of the gesture events the pass adds; `App::capture_mcp_widgets` reads the
  widgets of every frame that carried a step and hands them to the command; and
  the reply is sent from there after the pass of the frame drawn after the last
  event. Commands run one after another, and a command refused in the frame
  that aims it is answered in that frame and the next one starts in it. A redraw
  is requested while any is waiting, since an idle viewer draws nothing of its
  own accord, and no event is added in a frame with no input call waiting. A
  real mouse moving over the window in between is not blocked; its events land
  in the same frames, as they would for two people sharing a mouse. Nothing but
  the events crosses into the pass: the state the input changes is changed by
  the panels and menus that read it, as for a person (§ "`click` / `hover`").

**The commands that must reach `winit` go through a trait**,
`crate::window::WindowHost`, for the same reason `screenshot` leaves through
`Outcome::Deferred`: to keep the command vocabulary applicable to
`(&mut AppState, &mut Viewer3D)` and nothing else. But a window change is not
deferred, and the difference is worth stating. A screenshot's answer does not
exist until the frame has been rendered; a window change can be applied on the
spot, its effect is wanted in *this* frame's layout, and its answer is a
read-back that a fake can produce as well as a real window can. Deferring it
would apply it after the present — a frame late — and would leave a
`set_window_layout` followed by a `get_window_layout` in one batch answering with
the old window. The trait is not the MCP surface's: it is where every window
change goes, the Panels menu's and the startup load's included
([panel-layout.md](panel-layout.md) § "The window").

**`AppState::window` is refreshed twice.** Once at the top of
`run_ui_and_paint`, *before* the drain, by `AppState::observe_window` — so
`get_scene`'s window block and a `screenshot`'s minimized check see this frame's
window — and again inside `apply_window_layout` after a change, so a later call
in the same batch, and the reply itself, see it. The first refresh happens on
**every** frame rather than only the ones the endpoint is live for, because Save
Layout… reads the same snapshot and the normal rectangle it remembers has to be
current at the moment the window is maximized. The cost is a handful of platform
calls a frame; an idle viewer renders none at all.

**Every reply is timeout-bounded** — 30 s on the HTTP side. The GUI thread can
legitimately stop pumping (a modal `rfd` file dialog is open, the user is
dragging the window on Windows), and an agent must get "the viewer is busy"
rather than a hung connection. Thirty seconds leaves a margin over the slowest
frames seen: on the hosted Windows CI runners, which draw through a software
device, the frame that first draws a scene just loaded has taken more than ten
seconds on some hosts, and every call waits for the next frame, whether it
reads or presses.

**The message says what is running when something is.** A timeout's second
sentence is a guess at the cause, and a guess that names something measurable
beats one that lists possibilities: with operations on workers the viewer
names each one and the node it is on, *"Bundle adjust on dino and Fit track on
bull are running in the background"*, and points at `get_background_tasks`;
with nothing running the two guesses above are all there is, and they are then
the right ones. The fact is read off a small shared notice
(`background::BusyNotice`, one entry per running task) written where a queue's
running task is set or taken, because the thread composing this message is the
one thread that cannot ask the state, being the one composing it precisely
because the GUI thread did not answer. The message does not promise that
`get_background_tasks` will answer either: every tool on this surface goes
through the same GUI thread.

**Every applied command records an Action Log entry as actor `MCP`**, and the
viewport status line shows the most recent entry that is not a successful
query, prefixed `MCP: `
when an agent took it. The human watching the window sees what the agent did, in
the place the viewer already reports what it did, and can tell it from something
they did themselves — and can scroll back through the rest of the session in the
Action Log panel. See [action-log.md](action-log.md).

The entries are mostly not composed here. A mutating tool calls the same
`AppState` and `Viewer3D` methods the GUI calls, and *those* record, so two rows
with the same text did the same thing whoever asked for it. What the drain adds
is the two things no state method can know: a **read** is recorded from the
command (a `Query` entry, which never reaches the status line — an agent polling
`get_scene` must not read its own polling back as the viewer's status), and a
**refusal** is recorded as a failed entry, `{tool} failed: {message}`, in the
same words the agent receives.

**A refusal the state already recorded is not recorded twice.** Some `AppState`
methods word their own — `start_op`, `start_bundle_adjust` and
`move_camera` among them, with several other edits and bench steps —
because their refusals belong to the operation's vocabulary rather than
to the tool that asked for it. A bench step of that kind leads a sentence it
hands on from a gate every edit shares with its own opening, so a refused
`fit_bench_track` on a busy node leaves *"Cannot fit {item}: {label} is busy:
… is still running."* rather than the busy sentence alone
([bench.md](bench.md) § "What a step writes"). So the drain writes its row only where the
application of that command recorded no failed entry of its own. The test is the
Action Log's revision before and after, which needs no list of which methods
those are and cannot fall out of step with one.

**The drain drops what the panels cached about a node an edit renumbered.** A
bulk edit gives a node a whole new base and a cursor move lands on one, so an
image index or a point index in the Image Browser's textures, the Image Detail
panel's rendered patches, Track View's prepared rows or the Camera
Intrinsics panel's derived quantities is afterwards a statement about something
else. Those panels are `App`'s fields and not `AppState`'s, which is why this is
the drain's job rather than the command vocabulary's: `apply_as_agent` reports
the nodes each successful command renumbered and the drain forgets them, exactly
as the Scene panel's menu and the Edit History panel do around the same
`AppState` calls. A point edit is not among them, for the same reason the GUI
keeps its caches across one. `move_camera_image` is among them even when it
renumbers nothing, which is when no point edit was pending: it installs a whole
new base, so the geometry those caches describe has moved even though every
index still means what it meant.

**The drain ends a camera held in hand before an editing command lands.** The
Move Camera lock is `Viewer3D`'s, and an edit applied under one would leave the
reviewer holding a camera whose stored pose had moved beneath them, so before
each editing command `apply_as_agent` resolves the node it names and ends a lock
held on that node, committing it where the camera has been moved and dropping it
silently otherwise, exactly as every other step away from a lock does
([edits/move-camera.md](edits/move-camera.md)). A commit made this way is a
version of its own, recorded before the edit that displaced it, and the node it
pushed on joins the ones whose panel caches the drain forgets. The cursor moves
are not among the commands that do this, for the same reason the Edit menu's own
Undo does not end a lock: a held camera survives a step of the cursor.

**A cursor move that landed re-snaps camera view**, in the same place and for
the same reason: the viewport is `Viewer3D`'s, and a version restored under it
can hold another pose for the very camera it is looking through. `undo`, `redo`
and `jump_to_version` call `camera_lock::resnap_camera_view` after the state's
own call, which is where the Edit menu makes the same call, so the photograph
goes back with the pose. It is a no-op with no camera view open; while a
camera is held in hand it moves camera view and the lock to their photograph's
new index, has the lock take its stored pose, intrinsics and observations again
from the version landed on, and does not snap; and it is skipped for a refused
move, which landed on no version.

One tool words its own entries, and for one reason — no state method owns the
change. `set_window_layout` goes through `AppState::apply_window_layout`, which
deliberately records nothing because its three callers word it differently: the
menu and the startup load say which *file* they loaded, and the tool says what
each of its two portions did. Its texts are listed in
[action-log.md](action-log.md).

The actor is ambient rather than an argument: `mcp::apply_as_agent` moves the
Action Log's actor to `Mcp` for the frame's batch and restores `User` after, so
not one `AppState` method signature carries an `Actor`.

## The Rust seam

`crates/sfm-explorer/src/mcp/`, in three layers so the interesting one is
testable without a window:

| Module | What it owns |
|--------|--------------|
| `tools` | The wire parse from JSON arguments to a `Command`; its `catalog` child declares each tool's name, description, category and `inputSchema` in families (reads, viewer controls, edits, bench, background/screenshot and input tools), and sorts them by category into `tools/list` order |
| `mod` + `read` / `write` / `view` / `render` | The command vocabulary, applied to `(&mut AppState, &mut Viewer3D)` |
| `layout` | The four layout tools and their shared reply, over `AppState`'s own document and panel operations |
| `display` | The `image_detail_display` document: its render, the parse of a change into `ImageDetailDisplayChange`, and the apply — over the two settings structs and the diff-and-record function in `crate::state` that the toolbar shares, unconditional because the human's changes are logged in every build |
| `viewer_3d_display` | The `viewer_3d_display` document: its render, the parse of a change into `Viewer3dDisplayChange` and the schema's properties, both walked from `crate::viewer_3d::display::Field`, and the apply, which diffs a snapshot before and after its write; the list itself is the viewer's, unconditional because the HUD draws its widgets from it in every build |
| `edit` | The editing family: the version list, the three cursor moves, the save, and one function per edit family, each of them one `AppState` call, wrapped in the reply that names the version it pushed |
| `window` | The `window` block renderer, and nothing else: what a window *is*, how a placement is applied, and the `WindowHost` seam are `crate::window`'s, unconditional because Panels ▸ Save Layout… needs them in every build |
| `frame` | The three phases `run_ui_and_paint` calls: the drain, the surface copy, and the deferred screenshot; and the two calls from the egui pass, which feed an input step's events in and read the frame's widgets out |
| `widgets` | The widget listing of one captured frame, and the lookups the input tools aim with |
| `input` | The six input tools: the parsed command, the steps each runs a frame at a time, their Action Log rows and replies, and the queue on `App` that runs them one after another |
| `mod::apply_as_agent` | The drain's application phase without the channel: the Action Log's actor switch, one `apply` per command, and the query and refusal entries |
| `server` | The `rmcp` handler and the `axum` / `tokio` plumbing |

`Command`, in [`mcp/mod.rs`](../../crates/sfm-explorer/src/mcp/mod.rs), is the
command vocabulary: one variant per tool, except that the six input tools
share `Input`, holding the arguments as the parse left them, and the tools of
the ops that `AppState::start_op` runs share `RunOp`, holding the op and its
settings. A reconstruction
is named by its label, which `apply` resolves against `AppState::scene`; an
`Option<String>` label means the selected reconstruction when the argument is
left out, and every editing variant that names a node takes a plain `String`,
because an edit names the node it edits (§ "An edit names its
reconstruction"). The variants and their doc comments are in `mod.rs` rather
than copied here. The methods in
[`mcp/logged.rs`](../../crates/sfm-explorer/src/mcp/logged.rs) read a command
for the drain: among them `tool_name`, the name the wire uses; `kind`, the
Action Log kind a refusal is filed under; `edits`, the node whose data the
command is about to change, read before it is applied so the drain can end a
camera held in hand on that node; and `renumbers`, the node a succeeded command may have renumbered, so
the drain can drop what the panels cached about it.

`Command::kind` for `SetWindowLayout` is `Kind::Layout` when the object carries a
`layout` key and `Kind::Window` otherwise, which is where a refusal of it is
filed. `SetImageDetailDisplay` is `Kind::Display` — the kind the HUD's own
controls record under, since the Image Detail toolbar is the same sort of thing
on a different panel — and `GetImageDetailDisplay` a `Kind::Query` like every
other read. `SetViewer3dDisplay` is `Kind::Display` too, being the HUD's own
controls, and `GetViewer3dDisplay` a `Kind::Query`. Every edit command, the three
cursor moves, `CommitBenchTrack` and `CancelBackgroundTasks` are `Kind::Edit`
and `SaveReconstruction` is `Kind::File`, which is where the GUI's own rows for
them go, so a refusal is filed where its success would have been.
Everything the window portion is made of — `WindowChange`, `WindowState`,
`WindowInfo`, `MonitorInfo`, `NormalRect`, `fit_to_monitor` and the `WindowHost`
trait — lives in `crate::window` and is spelled out in
[panel-layout.md](panel-layout.md) § "The window"; the document itself, and
`AppState::apply_window_layout`, in § "The document" there. What is left here is
the wire:

```rust
/// What a tool produced: JSON, or the one tool that answers with a picture.
pub(crate) enum ToolOutput {
    Json(Value),
    /// `widgets` is the listing a `widgets: true` screenshot carries, sent as a
    /// JSON text block after the image.
    Png { bytes: Vec<u8>, width: u32, height: u32, caption: String,
          widgets: Option<Value> },
}

/// A tool's answer: what it produced, or a message for `isError: true`.
pub(crate) type Reply = Result<ToolOutput, ToolError>;

/// Whether `apply` finished the job, or needs the frame to complete first.
pub(crate) enum Outcome {
    Done(Reply),
    Deferred(Deferred),
}

/// A command whose answer cannot exist yet.
pub(crate) enum Deferred {
    /// `frame` is the widgets of the frame the picture is of, captured after
    /// its egui pass for the caption and any listing; `None` until then.
    Screenshot { source: ScreenshotSource, max_dimension: Option<u32>, caption: String,
                 crop: Option<[u32; 4]>, widgets: bool,
                 frame: Option<Arc<widgets::WidgetFrame>> },
    /// A `get_widgets` call, answered straight after the egui pass that
    /// captured `frame`.
    Widgets { panel: Option<Tab>, crop: Option<[u32; 4]>,
              frame: Option<Arc<widgets::WidgetFrame>> },
    /// An input command, which the drain hands to `App::mcp_input` rather than
    /// holding with the others (§ "Threading").
    Input(Box<input::PendingInput>),
    /// A background operation, answered with its result or with a handle,
    /// whichever the clock reaches first (§ "The bench family").
    Background(BackgroundReply),
    /// A view the Image Detail panel has not drawn yet, answered with the
    /// reading the frame that draws it publishes (§ "The Image Detail view").
    ImageDetailView(PendingView),
}

/// Which pixels a deferred screenshot reads.
pub(crate) enum ScreenshotSource {
    /// The presented surface, whole.
    Window,
    /// The presented surface, cropped to a panel's body. The rectangle is not
    /// resolved here: the frame reads it after the egui pass.
    Panel(Tab),
    /// The viewport's own render target — `viewer_3d` with `hud: false`.
    ViewportRender,
}

// read::get_action_log(state, since_revision, limit, &actors) -> JsonReply
// read::ACTION_LOG_DEFAULT_LIMIT: usize = 200;  read::ACTION_LOG_MAX_LIMIT: usize = 1000;

impl App {
    /// Encode the surface copy into this frame's encoder when a window or
    /// panel screenshot is deferred, and hand back the buffer to map. Called
    /// between the egui pass and `present`; `None` in every other frame.
    fn encode_screenshot_copy(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
                              surface: &wgpu::Texture) -> Option<SurfaceCopy>;
    /// Map the copy, crop to each named panel's body, encode. Called after the
    /// present.
    fn resolve_mcp_deferred(&mut self, device: &wgpu::Device, queue: &wgpu::Queue,
                            surface: Option<SurfaceCopy>);
}

/// The crop rectangle's derivation, pure over the dock and the frame's scale,
/// which is what puts it under headless test.
fn panel_crop(dock: &DockState<Tab>, panel: Tab, pixels_per_point: f32,
              surface: [u32; 2]) -> Option<[u32; 4]>;

/// Apply one command. **Takes no `App` and no GPU handle** — which is what
/// makes every tool but `screenshot` testable in a headless
/// `cargo test`.
pub(crate) fn apply_with_window(state: &mut AppState, viewer: &mut Viewer3D,
                                host: &mut dyn WindowHost, command: Command) -> Outcome;

/// The same against a `NoWindow` host, which refuses a window portion with
/// "no window" and leaves every other tool as it is. Compiled for the tests,
/// its only callers: the frame always has a window by the time it drains.
#[cfg(test)]
pub(crate) fn apply(state: &mut AppState, viewer: &mut Viewer3D, command: Command) -> Outcome;

/// Apply a frame's worth of commands **as the agent**: the Action Log's actor
/// moved to `Mcp` for the batch, a `Query` entry per read, a failed entry per
/// refusal the application did not word itself. The drain is this plus the
/// channel, which is what puts the attribution under the same headless test as
/// the vocabulary.
pub(crate) fn apply_as_agent(state: &mut AppState, viewer: &mut Viewer3D,
                             host: &mut dyn WindowHost, commands: Vec<Command>) -> Applied;

/// What a batch did: one outcome per command, and the nodes a command
/// renumbered, for the caller's panels to forget.
pub(crate) struct Applied {
    pub(crate) outcomes: Vec<Outcome>,
    pub(crate) stale: Vec<ReconId>,
}

/// Start the server. Returns once it is bound and listening, or with the bind
/// error; the runtime lives on its own thread from here.
pub(crate) fn serve(port: u16, tx: UnboundedSender<Request>, busy: BusyNotice,
                    wake: impl Fn() + Send + Sync + 'static)
    -> Result<SocketAddr, ServeError>;
```

`apply_with_window` taking `(&mut AppState, &mut Viewer3D)` and a trait object
rather than `&mut App` is the one signature worth defending. `App` owns a
`wgpu::Device`, a surface and a window; a test that could construct one would
need a GPU and a display, and the crate's headless lib tests deliberately need
neither. Splitting the GPU-shaped command out into `Outcome::Deferred` —
handled in `mcp::frame`, where the device is passed in — and the window-shaped
one out behind `WindowHost` keeps the whole command vocabulary, its error
messages and its JSON shapes under headless test, and leaves exactly one tool
(`screenshot`) needing a GPU. `get_widgets` and the input tools need a drawn
frame but no GPU, so `mcp::tests::widgets` and `mcp::tests::input` run them
through `Context::run_ui` frames (§ "Testing").

`ToolOutput` has two shapes rather than one because `screenshot` answers with a
picture and every other tool answers with JSON; squeezing an image through a
JSON field would mean a magic key the transport has to know to look for. The
others build a plain `Result<Value, ToolError>` and widen it to
`ToolOutput::Json` where the reply is sent: at the `apply_with_window` dispatch
for one answered at once, and in the function that composes a deferred reply
for one answered later. So a tool answered at once never names the shape it is
not.

`App` carries four fields for this: `mcp_rx: Option<UnboundedReceiver<Request>>`,
`mcp_deferred: Vec<(Deferred, oneshot::Sender<Reply>)>`, `mcp_input:
InputQueue` (the input tools waiting their turn, § "Threading"), and
`surface_readable: bool` — whether the swapchain took `COPY_SRC`, which is what
a window screenshot's refusal reads. `App::drain_mcp`
takes the frame's `&Arc<Window>` and hands a clone of it to `apply_as_agent` as
the host, which is the whole of what `WindowHost` costs the caller. The request counter the
Scene panel shows lives on `AppState::mcp`, beside the port, so the panel and
the window title read one thing.

**Read tools take `&mut AppState`.** That looks wrong for a read and is not:
resolving an observation of a reconstruction without inline keypoints to a
pixel means reading the `.sift` file it points into, and the viewer memoizes
that in `AppState::sift_cache`. The pixel reported here and the one the 3D
view's track ray is cast through are one function's, `observation_xy`.

## Transport and protocol

**Streamable HTTP, via the official Rust SDK ([`rmcp`][rmcp] `~3.9`), mounted on
`axum` 0.8, on a `tokio` current-thread runtime on one dedicated thread.**

The SDK is here to absorb the protocol's revision history. MCP has run
2024-11-05 → 2025-03-26 → 2025-06-18 → 2025-11-25 → 2026-07-28, adding and then
removing sessions, the GET stream, `Last-Event-ID` resumability and
server-initiated requests along the way, and clients in the field speak several
of those. Keeping up with that is `rmcp`'s job, and it is what buys a viewer that
still works after somebody upgrades their client.

The current revision is genuinely simple — a single POST endpoint, no sessions,
no `initialize` handshake, and no SSE needed at all for a server that answers
every request with `application/json` — so the server is configured for exactly
that shape (`legacy_session_mode: false`, `json_response: true`) and the SDK
handles the older eras behind it. `rmcp` is pinned to an exact minor: which
revisions a given version negotiates is the reason it is a dependency at all,
and a silent minor bump could change it.

The cost is a dependency tree: `tokio`, `hyper`, `axum`, `rmcp`, in a workspace
with no async runtime otherwise. It is in the `sfmtool._sfmtool` extension
module of every wheel, since `sfm explorer` runs the viewer from there, and it
is compiled from the PyPI **sdist** on the user's own rustc wherever no wheel
fits.
Beside `wgpu`, `winit`, `egui` and `image`, which `sfm-explorer` already pulls
in, it is a modest addition — and it sits behind a Cargo feature so it can be
dropped:

```toml
[features]
default = ["mcp"]
mcp = ["dep:rmcp", "dep:tokio", "dep:axum", "dep:serde", "dep:base64"]
```

Default on, so the flag works in a stock build; `--no-default-features` drops it
for anyone trading the feature against build time. In a build without it, `--mcp`
is rejected at startup with a message naming the flag it needs, rather than
ignored. `serde_json` is absent from the list because it is unconditional:
Panels > Save/Load Layout reads and writes the layout file in every build.

A tool's JSON reply crosses the wire twice: as `structuredContent` for a client
that reads it as data, and as a text block for one that reads it as text. Both,
because which of the two a client surfaces to its model is the client's
decision.

**`initialize` answers with the viewer's own identity**, not the SDK's:
`serverInfo` is `{"name": "sfm-explorer", "title": "SfM Explorer", "version":
<the crate's version>}`. It has to be set explicitly, because `rmcp`'s
`ServerConfig::new` defaults it to `Implementation::from_build_env()` — and
those `env!` macros expand where the SDK is compiled, so the default is
`rmcp`'s crate name and `rmcp`'s version. That is the name a client lists the
server under and the version a human quotes when a call goes wrong, and neither
is any use if it names the library.

**`tools/list` must carry its cache hints.** SEP-2549 added `ttlMs` and
`cacheScope` to list results and made them mandatory in the current revisions;
`rmcp` models both as `Option` so one type can also serve the older ones, which
means a handler that leaves them unset compiles fine, passes a conformance check
against an older revision, and is then rejected outright by a current client —
the server shows as *connected*, its tool list fails schema validation, and its
tools are silently absent for that whole session.

`ttl_ms` is **0**, "do not cache". The catalog is a compile-time constant and
cannot change while a viewer runs, so a long TTL would be defensible — but it
changes across a *rebuild*, which is the normal state of affairs for a tool
whose purpose is being iterated on, and a client holding a cached list across a
relaunch would call tools the new binary does not have. The whole catalog is
cheap to re-fetch; a stale list is not cheap to debug. `cache_scope` is
`private`: there are no authorization contexts to share a result across.

[rmcp]: https://crates.io/crates/rmcp

### HTTP on loopback, not stdio

The value of this surface is attaching to the window the human already has open,
which is what a listening socket gives: the viewer runs, an agent connects and
disconnects as it likes, and the human watches the same window throughout. That
is the shape desktop applications with in-process MCP servers use — the Figma
desktop app hosts `http://127.0.0.1:3845/mcp`.

MCP's other transport, stdio, has the client launch the server as a child
process. It suits a tool with no life of its own, where the agent's session and
the server's are the same session; a GUI the user started, and whose stdout is
shared with logging, is the other case.

## Security

The endpoint hands out read access to any `.sfmr` path the process can read
(`open_reconstruction` takes a path), write access to any path the process can
write (`save_reconstruction` takes one too), and control of a window on the
user's desktop. All three are appropriate for a tool the user explicitly
started with a flag, and none is appropriate for anything reachable from
outside the machine.

1. **Off by default.** No flag, no listener, no port. This is the primary gate
   and the reason the rest can stay simple.
2. **Bind `127.0.0.1` only.** Not `0.0.0.0`, and there is no `--mcp-host` flag
   to make it otherwise. Adding one is a deliberate future decision with its own
   authentication story, not a convenience.
3. **Validate `Origin`.** The allowlist is the loopback origins on the endpoint's
   own port; anything else present in an `Origin` header gets `403 Forbidden`,
   per the transport spec. This is what stops a web page the user has open from
   driving their viewer through DNS rebinding. A real MCP client sends no
   `Origin` at all and is unaffected. `rmcp`'s `Host` allowlist — loopback by
   default — is left as it is.
4. **Two tools are for writing files, and none deletes one.** `save_reconstruction`
   writes an `.sfmr` over the node's own file or to a path it is given
   (§ "`save_reconstruction`"), and `save_point_patch` writes one point's patch
   file to a path it is given (§ "`save_point_patch`"). Nothing
   else in this surface is for writing a file, though an input tool can click File ▸
   Save as a person can (§ "The tool surface"), and a step that reads the index files
   first writes those that the workspace is missing, with the `.sift` files they are made
   from ([index-files.md](index-files.md) § "What reads them"). `close_reconstruction` unloads
   a reconstruction and leaves its file where it is.
5. **The window announces it.** Title suffix and Scene panel header, always,
   while the server is live.

`open_reconstruction` reads any path the process can, matching the viewer's own
File ▸ Open. The gate on that is the flag the user typed, and the docs say so.

## Errors

Two levels, and the distinction matters to a client:

- **Protocol errors** (JSON-RPC `error`): a malformed request, an unknown tool
  name, or arguments the tool cannot make sense of. The SDK produces the first;
  `tools::parse` produces the rest as `invalid_params`.
- **Domain errors** (`CallToolResult` with `isError: true`): everything the
  viewer refuses. An unknown reconstruction label, a camera image index out of
  range, an unreadable `.sfmr`, an unknown tint name, a degenerate `set_view`, a
  layout document that does not validate, a size for a window that is maximized,
  a screenshot of a minimized window, of a panel that is not drawn, or of a
  viewport that has not rendered yet, a crop outside its target, a listing or
  an input tool aimed at what is not drawn, a covered or vanished widget, text
  with nowhere to go, every edit the state declines, and the apply
  timeout.

The line is whose problem it is: a request that does not fit the advertised
schema is the client's, and a request the viewer will not carry out is the
viewer's.

Domain errors get a message an agent can act on, in the style the viewer already
uses for its status line: what was asked, what is actually there. *"No loaded
reconstruction is labelled `globl` — loaded: `seoul_bull`, `global`."*

**A domain error is also recorded in the Action Log**, as a failed entry reading
`{tool} failed: {message}` — so the human at the window sees the refusal in the
status line and in the panel, where before only a success reached them. It is
recorded by the drain rather than by the method that produced it, which is why
every `AppState` method the MCP layer calls returns its failure instead of
logging it, except for the methods that word their own, where the drain stands
down instead (§ "Threading"). A `screenshot` refused only at readback is
recorded by the frame that reached the refusal, in the same form
(§ "`screenshot`"). One failure, one entry, either way. Protocol errors
are **not** logged — they never reach the viewer, and a request the GUI thread
never saw belongs in the agent's own transcript.

**An unknown argument is refused by name rather than ignored.** The schemas say
`additionalProperties: false`, but a schema binds only the clients that enforce
it, and an ignored typo would leave an agent believing it asked for something it
did not — which is the failure the whole return-your-resulting-state design is
shaped to avoid.

## Testing

`crates/sfm-explorer/src/mcp/tests.rs` supplies shared headless fixtures; its
`tests/` children group the checks by read, display, view, write, log,
layout, catalog, server, edit, bench, render, widget listing, the names
controls are listed under, input, `find_points`, the Track Table query,
`build_patch_cover` and `fill_surface_gaps` with its report
concerns. The catalog child
keeps the exact name/classification and schema/parser fixtures together. These
tests need no GPU or window — which is
what the `apply_with_window(&mut AppState, &mut Viewer3D, &mut dyn WindowHost,
…)` signature is for. The fixture is a two-reconstruction scene whose
reconstructions each resolve to **two** intrinsics records, because a
one-camera reconstruction cannot tell the camera-image and camera-intrinsics
selections apart and every coupling rule looks like a no-op against it. A
`FakeWindow` implements `WindowHost` over the three flags a real window keeps
apart, records what it was asked in the order it was asked, and clamps a size
to a minimum of its own. The clamp stands in for any platform that does not
honour a requested size, so the read-back has something to differ from the
request about; it is not a model of `with_min_inner_size`, which a programmatic
resize on Windows goes past (§ "`set_window_layout`"
above, and `window_min_size` in `ui_basic`). The fixture seeds
`AppState::window` from one, so the window block has something to report even
where a test hands no host over.

- **Every command against that scene**: the JSON shape, the ids, and the
  `selection` block each of the six selection tools returns.
- **A camera's per-image values**: `get_camera_intrinsics`' `per_image_statistics`
  is `null` for a camera that varies nothing and otherwise the statistics of
  each varied parameter in its stored unit, with the panel's unit and scale,
  the focal's mean the geometric one, and each component's histogram as the
  panel bins it, its edges in the stored unit; `get_intrinsic_adjustments` lists every
  image of the camera with its values, and an unposed image outside the
  statistics (in `mcp/tests/read.rs`).
- **The colour model reads**: every record and histogram is the stored model's,
  a page is cut as asked, and the identity model answers with no calibration
  and every record not calibrated (in `mcp/tests/edit.rs`).
- **The selection invariants survive the boundary**: selecting a camera image
  sets its intrinsics; selecting an intrinsics record the selected camera image
  does not use clears that camera image; selecting the one it *does* use keeps
  it; selecting a reconstruction drops another's finer selection. These are
  `AppState`'s guarantees, and the point of the test is that MCP cannot route
  around them.
- **`select_camera_image` then `select_point` in one reconstruction leaves both
  selected**, in either order — the composition the joint selection states are
  reached by.
- **The view block round-trips**: a view read out of `get_scene`, sent back
  through `set_view`'s exact form after moving elsewhere, restores the same six
  stored fields *and* everything under `derived`.
- **Stale and out-of-range refs** produce errors naming what is loaded, for
  every ref-taking tool; `get_scene` survives a selection that has gone stale
  rather than panicking on it.
- **Label addressing survives a node being replaced**: a node replaced with a fresh
  `ReconId` still answers to the same label.
- **`find_points`**, in `mcp::tests::find_points`: a cold cache defers to
  *Find points* and answers when it lands, with the default values, `pt3d_`
  ids, the task's `Found … points` row and the call's `Query` row; a warm cache
  answers in the frame, and its bounds, descending sort and pages are a slice
  of one order; `seen_in_camera_image` by index and by name keeps exactly the
  points that image observes; a point at infinity has `null` for `x`, `y`, `z`
  and `condition_number` and `"inf"` for `centroid_distance`, a `min` of
  `"inf"` keeps it alone, a finite `max` drops it, and a `max` of `"inf"` with
  a descending sort keeps it and puts it first; `repeat_observations` counts
  an observation moved into an image its track already has; a bound and a
  descending sort on `max_error_px` match and order the points as core's
  table of that column does, with its values; a returned
  `max_zncc_self_similarity_radius` brings its `_is_at_least` flag, `true` at
  the cap and for a value flagged below it, and sorts the capped row first
  descending, and `track_length` brings none; the refusals name
  an unknown column, a column the reconstruction cannot supply with the ones
  it can, a `min` above a `max`, a bound string other than `"inf"` and an
  image out of range; a waiting *Find points* is listed by `get_scene`,
  handed back as a handle past the window and removed by
  `cancel_background_tasks`; a call runs beside a slow task that holds the
  node; and a call whose run lands after a run for another version replaced
  the cached table, so the table lacks a returned or a sort column the call
  found cached, is refused with "call find_points again". The cache's keying,
  its merge of a second run, its replacement after an edit, the dropped run that lands after one, and the close that drops it
  are in `track_table::tests`.
- **`get_colour_residuals`**, in `mcp::tests::colour_residuals`: a call with
  nothing cached waits for *Compute colour residuals* and answers when it lands,
  and a second call waits for the same run; the counts, the histograms and the
  rows, with and without a residual, are those of the cache; the pages are
  slices of one order; bad arguments, no calibrated image and an unknown label
  are refused; and so is a call whose version moved or whose run was cancelled.
  There too, `find_points` refuses its column of the residuals as a bound, a sort
  and a returned value until they are computed and after an edit, answers a call
  that does not name it, and then returns the largest magnitude of each point's
  views in order, with a track table cached and without.
- **`get_track_table_query` / `set_track_table_query`**, in
  `mcp::tests::track_table_query`: the get answers with the default query and
  the selected reconstruction's label, under a `Query` row; a set changes the
  fields it names and keeps the rest, its reply is the get's, `bounds` replaces
  every box and `[]` clears them, and a `null` `order_by` is point order;
  `filter_3d` takes `"off"`, `"dim"` and `"hide"` and refuses any other value;
  `columns` sets the columns shown, picture columns among them, a new bound on
  a hidden column shows it without `columns`, and a `columns` that leaves out a
  column holding a bound is refused whole; an unknown column is refused in
  `bounds`, `order_by` and `columns`, a picture column as a bound or a sort, two
  bounds on one column, a `min` above its `max`, a string other than `"inf"` and
  an empty call each with its sentence; every changed control is one `Display`
  row as the agent in the panel's words, and an unchanged one writes none; a
  set opens a closed panel, which takes the query on its next frame, a refused
  one leaves it closed, and a set leaves an open one where it is; and with a query set over the wire, the points the
  panel keeps in the 3D view are the points a `find_points` call with the same
  bounds matches. `track_table_panel::tests` holds that the panel publishes a
  person's edit of its query and takes a set while it is not drawn, and that a
  `columns` leaving out a defect count decides it.
- **Solo**: it moves rather than accumulating, leaves the selection alone, and
  keeps `visible` and `drawn` distinguishable.
- **A refusal is atomic**: an unknown tint lists the palette and leaves the
  call's other fields unapplied, and a `point_style` other than `"dots"`,
  `"squares"` and `"patches"` is refused at the parse, before anything is
  applied.
- **`point_style` round-trips**: a reconstruction with no patch data reads
  `"dots"` in `get_scene`, takes `"patches"`, `"squares"` and `"dots"` through
  `set_reconstruction_display`, reads each back in the reply, which is its
  `get_scene` entry, leaves the other reconstruction's style alone, and logs
  `Point style of <label>: Patches`, `: Squares` and `: Dots`; the scene entry has no
  `show_patches`, and the setter refuses one.
- **`get_image_detail_display` returns the defaults on a fresh state**, with
  `intrinsics.enabled` true, `feature_size_px` null and `overlay_mode`
  `"features"`; **`set_image_detail_display`** changes exactly the fields it
  names at either level and the reply equals the next `get`; every one of the
  seven mode names round-trips; a `feature_size_px` set through the tool
  survives one Image Detail panel frame (the toolbar's per-frame re-derivation
  finds the drag values it also wrote); `null` clears the filter and leaves the
  drag values; an unknown mode lists the seven, an off-ladder `distortion_scale`
  or `grid_cols` lists its ladder, `max_features: 0` and a size filter with
  `min > max` are refused, and each refusal leaves the call's good fields
  unapplied — and, being a protocol error, records nothing. The log gets **one
  `Display` entry per changed field** in the table's words, as `Mcp`, and
  nothing for a field set to the value it had; a call that changed three fields
  is read off the revision clock, which ticks once per write whether or not the
  run folds. The texts themselves are asserted one field at a time against the
  differ in `crate::state`, which is where both actors' entries come from.
- **The human's Image Detail changes are logged the same way**: a
  `Context::run_ui` frame that presses `I` over the panel records
  `Intrinsics off` as `User`, and a frame that changes nothing records nothing —
  the differ, not the widget, decides.
- **`get_viewer_3d_display` returns every field of `Field::ALL` and the HUD's
  defaults** (`show_target_indicator` false, `maintain_z_up` true, an EDL width
  that reads `2.4`); **`set_viewer_3d_display`** changes exactly the fields it
  names, writes `maintain_z_up` onto the viewer and turns it back on, and the
  reply equals the next `get`; a number inside its range is rounded to its
  slider's decimals (`1.53` to `1.5`); a number outside its range is refused
  with the range in the message, as are a value of the wrong type,
  `fov_short_axis_deg` and `show_patches` (unknown arguments) and an empty
  call, and none of those changes anything, and the document has no
  `show_patches`; a refused `1e300` is
  written in exponent form; every slider's range holds no value that is not
  finite. A scene scale seeded from the points at load reads back as a value
  the set accepts, and drawing the HUD leaves it unchanged; both ends of every
  slider are accepted and read back as the decimals they are written as; the
  schema's `minimum` and `maximum` are those same decimal ends; and a small
  negative value such as `-0.04` on `point_size_log2` rounds to `0.0`, not
  `-0.0`. The log gets one `Display` entry per
  changed field in the HUD's words, as `Mcp`, a repeat of the newest field folds
  into its row, and an unchanged field records nothing; every field's text is
  asserted against the words the HUD wrote before the list existed. In
  `viewer_3d::hud::tests`, a click on the **Target indicator** checkbox ticks
  it, records `Target indicator on` as `Field::text` spells it, and keeps the
  indicator drawn with Alt up; with the checkbox clear, holding Alt shows the
  indicator and letting go hides it.
- **Every `set_image_detail_view` target lands where it was aimed**, checked
  against the one thing the reply and the request can be compared on: the centre
  of `visible_rect_px`. A pixel, a point's observation and a feature each end at
  the panel centre; a rectangle ends filling the panel on its binding axis, and
  the same rectangle given from its far corner frames the same region; `fit` ends
  at zoom 1 on the middle of the photograph. A `bench_observation` ends on the
  photograph that sighting is in and moves the selection there. A zoom outside
  the panel's range comes back clamped, the limit past 32 for a photograph that
  fits at less than a quarter of its size, and the `zoom` argument's own
  description carries `ZOOM_LIMIT_FLOOR` and `PIXEL_ZOOM`, read off the panel. Each refusal is exercised: no target,
  two, a `zoom` beside a target that settles its own, a `track` with no
  `bench_observation`, a rectangle of no area, a point whose track has no
  sighting in the photograph being looked at (which leaves the selection where it
  was), an observation index past the end, and a target naming no photograph
  with none selected, whose sentence names both `camera_image` and
  `select_camera_image` and which leaves no request standing.
  `get_image_detail_view` reports the panel's last frame and does **not** follow
  a selection the panel has not drawn yet. Its `level` and `tiles_pending`, and
  those of a waiting call's reply, are the ones the drawing frame published, and
  a reply worked out from a standing reading reports both as null.
- **A view of a photograph the panel has not drawn waits for the frame that
  draws it.** With no frame ever drawn, `get_image_detail_view` answers in
  nulls while `set_image_detail_view` defers; a frame seeded as the dock seeds
  one -- the standing request taken, `look_at` run in a panel of a stated size,
  the reading published -- answers it with where it landed. A
  `bench_observation` and a `pixel` beside a `camera_image` both get there with
  nothing selected and the panel hidden, selecting the photograph and surfacing
  the panel on the way. Past the deadline, a wait nothing has drawn is answered
  with the refusal naming the photograph.
- **`get_window_layout` returns the file**: its `window_layout`, parsed back
  through `WindowLayout::from_json`, equals `state.window_layout()`; the `window`
  block beside it is the live one with `monitors`, current first; `panels` has
  every panel in `Tab::ALL`, with the default layout's behind-a-sibling tabs inactive and
  the rest active. A maximized fake makes the two disagree on purpose: the block
  reports the monitor-sized rectangle and the document the one it restores to.
  With no host, `window` is `null` and the document has no `window` section,
  while the panels are still answered.
- **`set_window_layout`** takes back each form the spec lists, including a whole
  `get_window_layout` reply sent back unedited and a file's text parsed and sent
  as the argument; `{}`, `{ "window": {} }` and `{ "sfm_explorer_layout": 2 }`
  are refused at the parse; a `window` portion with no host is refused with the
  "no window" message while a `layout`-only call succeeds there; a document that
  does not validate is refused with the parser's path-carrying message and
  neither the window nor the dock moves. A string other than `"default"` is
  refused, and so is a bad window state, in the parser's own words.
- **The window portion behaves as the table says**: it moves between all four
  states, from each of them to each of them; `normal` from a
  minimized-and-maximized fake clears both flags; a size against a maximized
  window changes what it restores to and leaves it maximized; a piece a call does
  not carry is preserved, so `{ "focus": true }` leaves the state, size and
  position as they were.
- **Both portions in one call**: the window is applied first, and a position
  refusal from the fake stops the call with the dock untouched.
- **The reply is a read-back**: a fake that clamps to its minimum replies with
  the clamped size, while the Action Log row says what was asked for.
- **`show_panel` / `hide_panel`**: hiding closes and reports `open: false`;
  hiding a closed panel succeeds and changes nothing; showing after hiding lands
  the panel in its default group-mate's node and in front; showing an open panel
  raises it and moves nothing else; an unknown name lists every panel name.
- **`quit`**: on a clean scene it answers `Outcome::Quit` with `quitting: true`
  and nothing discarded; with a dirty node it is refused naming that node, the
  node stays loaded and dirty, and the refusal is a failed `Session` row; forced,
  it quits and names the node in `discarded`; a non-boolean force is refused by
  the parse. A `delete_point` after a `quit` in one batch is refused as
  quitting, deletes nothing and is a failed row; a `get_scene` after it is
  refused in that batch and in a later one; after a refused `quit` a
  `delete_point` in the same batch is applied.
- **The panel writes record the menu's own entries** — `Closed …`, `Opened …`,
  `Raised …`, and `Reset layout` for `"default"` — each under `Kind::Layout` as
  actor `MCP`, and a document records `Set layout`. A call carrying both portions
  records two rows, the window one first and composed in application order; a
  refusal is one failed row, filed under the kind of the portion the call
  carried. The read records a `Query` that never reaches the status line.
- **`get_scene` embeds the window block** without `monitors`, and carries
  `action_log_revision` equal to the log's clock at the moment it answered.
- **`get_action_log` reads what happened**: the reply shape, row for row;
  `since_revision` returns the gap and only the gap, after a mutating call and
  after a coalesced run; `actors: ["user"]` returns the human's rows and none of
  the agent's, `["mcp"]` the agent's including its queries with `tool` beside
  `kind`, an omitted filter gives every actor, and `[]` and an unknown actor
  name are refused at the parse with the three names listed; `limit` truncates
  with `truncated: true` and the continuation reads the rest; a `limit` above
  the cap is capped; the call itself appears as a `Query` on the next read, and
  a repeat of it coalesces into one row.
- **`screenshot` while minimized is refused** with the message naming
  `set_window_layout`; not minimized, it still defers.
- **`screenshot` defers with what it will photograph**: no panel with
  `ScreenshotSource::Window` and a `window` caption; a panel with
  `Panel(tab)`, the panel's name and its last laid-out size in the caption and
  in the query text; `viewer_3d` keeping the frame description. A closed panel
  is refused naming `show_panel`, one behind another is refused naming the tab
  in front, an unknown name lists every panel name, and a `show_panel` followed by a
  `screenshot` of that panel in one batch is accepted.
- **`hud: false` with `viewer_3d`** defers with `ScreenshotSource::ViewportRender`
  and a query text ending `without HUD`; with another panel or with no panel it
  is refused at the parse with its message; `hud: true` is accepted anywhere and
  changes nothing.
- **The crop rectangle**: a dock with known `viewport` rectangles and a scale
  factor of 1.5 gives the expected pixel rectangle, clipped to the frame, and
  `None` for a panel the dock has never laid out. The readback's unpad and its
  BGRA swizzle are tested over a synthetic padded buffer, in `mcp::frame`.
- **The editing family, against a node an edit can run on**: the Scene Graph
  tests' own resectable node, which is `embedded_patches`, has a path, and is
  the fixture a resection and an adjustment both need, one thing rather than
  five near-copies of it. What is asserted is the boundary and not the edit:
  `delete_point` pushes a version whose serial, label and `report` the reply
  names, and leaves that one sentence in the log as `Mcp`; `delete_points`
  pushes one version for its whole list with the same reply, and a list naming
  a dead point, an empty list or one that is not whole numbers is refused and
  pushes nothing; `delete_camera_image` shrinks the image set; the resection and the adjustment push a
  version and report the estimate and the residuals. What each family *does* to
  a reconstruction is asserted in `state::edits::tests`, over the same
  `AppState` calls these make.
- **`move_camera_image` pushes a version the reply names**, with the camera
  standing where the call put it in the node's own frame, the `report` the
  sentence the edit recorded, and that one sentence in the log as `Mcp`; an
  image index past the image set is refused, pushes nothing and leaves one failed
  row.
- **A held Move Camera lock is committed before an edit lands on its node**,
  which is the wire's rule rather than the pose edit's: `move_camera_image`
  leaves the hand's move and the wire's as two versions, and a `delete_point`
  on the same node commits the lock too, its sentence recorded before the one
  that displaced it. The tool of an op commits it before its run starts, so the
  run reads the pose the hand left.
- **A refused edit pushes no version and is logged once**: an out-of-range
  camera image leaves one failed row, and a resection of a node with too few posed
  images leaves one failed row that is the **state's** sentence
  rather than the drain's `{tool} failed: …` wrapper.
- **The cursor moves answer with the version now showing**, undo then redo then
  a jump by serial, with no `report` on any of them; the ends refuse in the
  state's words (*"Nothing to undo in `run_a`."*), and a serial the node never
  minted is refused naming `get_reconstruction_history`.
- **Every refusal of a cursor move is pinned word for word**, on the wire and in
  the failed row it leaves: both ends, the cursor's own version, a serial the
  node never minted, and a jump past a released value; a busy node refuses
  `undo`, `redo` and `jump_to_version` alike with the busy sentence and leaves
  the cursor where it was.
- **A cursor move re-snaps a camera view onto the version it landed on**: with
  the viewport looking through an image the wire has moved, `undo`, `redo` and a
  jump by serial each leave it standing at the pose that version holds, to
  within a billionth of a degree and of a scene unit; a refused `undo` leaves a
  free-look offset where the human left it.
- **`get_reconstruction_history` lists what the panel lists**: every version in
  order, the cursor and disk flags on the right rows, `dirty`, `can_undo` /
  `can_redo`, an `at` in the log's own format, and `held: false` on a version
  whose value the test released, the budget's effect arranged directly, since reaching the real
  budget would mean a reconstruction of gigabytes. A node from no file reports
  `path`, `disk_serial` and every `is_on_disk` as null or false.
- **`save_reconstruction` writes and re-points**: a save-as to a temp directory
  produces the file, renames the node after it, leaves the node clean and
  returns the serial the disk now holds; a save with no path afterwards goes
  over that same file; a node that came from no file is refused a pathless save
  in the File menu's own words.
- **`save_reconstruction` with `minimal` writes a copy and leaves the node**:
  the copy has no thumbnails or absolute path and carries the viewer's
  provenance, the node keeps its path and its dirty mark, and a minimal save
  without a path is refused.
- **`save_reconstruction` with `workspace_path` states the path**: the file
  written carries the stated `workspace.relative_path` rather than one measured
  from where it landed, and a stated path with no path of its own is refused.
- **`save_point_patch` writes the point and leaves the node**: the file the
  format's reader reads back names the point's index, its position and its
  track's images, by index and by `pt3d_` id, and the node gains no version;
  a point with no patch frame, a path in a directory that does not exist and
  a call with no `path` are each refused, and the first two leave a failed
  `File` row.
- **`open_reconstruction` defers and answers with the reconstruction**: the
  pending reply names `Open`, the landed answer is the node's entry with
  `already_open: false`, and a second open of the same path is `scene (2)` with
  `already_open: true`.
- **Every editing tool requires its `reconstruction_label`**, walked over the
  whole family, and an unknown one is refused naming what is loaded. A
  `pt3d_<hash>_<index>` id resolving to a different node than the call named is
  refused rather than edited.
- **The editing arguments are parsed by shape**: a two-element `pixel`, a
  positive `radius_px`, a `serial` that is a string, the two booleans, an
  optional `path`, and an unknown argument on any of them refused by name; the
  optional ones default to what the schemas say.
- **A window portion through plain `apply`** — no host — is refused with "no
  window", so a caller that forgets the host fails loudly.
- **`get_background_tasks` reads one shape running and finished**: a session
  that has run nothing answers both queues with `running` and `last_finished`
  null and `waiting` empty; a held fake operation answers, by its
  `operation_id`, with the operation, its queue, the label, the id, the elapsed, `cancellable`, the
  kernel's count, the open phase and the stages so far, and is the slow queue's
  `running`; once it is over the same call answers `finished: true` about the
  same `operation_id` with a cost no shorter than the elapsed it was read at,
  and with how it ended in the Action Log's own `failed` and `text`, and is the
  slow queue's `last_finished`. An id no task has had is refused. Its `phases` is
  the transcript and that operation's `get_action_log` `detail` is the summary
  of it: every run the wire reported is counted in the row the entry folds it
  into, and the entry is then held to the panel's own rows through the agreement
  assertion every other breakdown test ends on. A breakdown longer than
  `DETAIL_EVENTS` keeps the last 128 rows after the dropped line, and reads the
  same after the operation ends as during it.
- **`get_scene` says the viewer is busy and stops there**: `background_tasks`
  is empty before an operation and again after it, and while one runs its entry
  carries exactly `running`, `operation`, `queue`, `reconstruction_label`,
  `operation_id`, `elapsed_s` and `fraction`. The whole key set is asserted, so
  a field added to it later is a deliberate act rather than a drift in the
  most-polled reply on the surface.
- **A task asked to stop says `cancelling: true`** in `get_background_tasks`
  and in `get_scene`'s entry from the request until it lands, and neither
  carries the field before the request or after the task has finished.
- **`cancel_background_tasks`** with no argument asks every running task to
  stop and lists each under `cancelling`; naming one task of two running in the
  two queues stops that one alone; and a named task that has finished, or an id
  no task has had, is listed under `refused` with its reason. The old names
  `get_background_task` and `cancel_background_task` are refused as unknown
  tools.
- **A deferred reply finds its task by id** when a task from the other queue
  landed after it and before the reply was resolved, and answers with its own
  task's outcome.
- **A waiting task reaches the wire as waiting**: a `bundle_adjust` started
  while the slow queue runs another task defers; inside the window measured
  from when it was queued there is no answer, and past it the handle carries
  `waiting: true`. `get_background_tasks` lists it under the slow queue's
  `waiting` and answers about it by id in the waiting shape, `get_scene` lists
  it after the running task, and `cancel_background_tasks` with no argument
  lists the running task under `cancelling` and this one under `removed`;
  its id then answers `finished` with the *cancelled before it started* row,
  and the deferred reply is that refusal.
- **The apply timeout's message follows what is running**: with nothing running
  it is the sentence it always was, and with operations running it names each
  operation and its node and points at `get_background_tasks` instead of
  guessing at a dialog. The notice it reads is written where a queue's running
  task is written, so it is empty before an operation, says what is running
  during it, and is empty again afterwards.
- **The bench family, over a node whose keypoints are each point's exact
  projection with a textured photograph cached for every image**: a cluster
  started at a pixel, an observation added at another and a verdict on it are
  three versions, and `get_bench_track` shows the verdict under the index the
  add reported; a point's rows arrive pinned, an unpin of a list and of
  `"all"` is one version each with an entry per named row, a second unpin of
  all is no version, and `observations` with `in`, with `observation` too, or
  naming an index past the end is refused; a pin of one row, of a list and of
  `"all"` is one version each and keeps every verdict, a second pin of all is
  no version, and a pin naming an index past the end is refused; an observation reports where it sits whether or not anything has
  read it -- the seed for a candidate the wire has just added, the keypoint for
  an observation a reading wrote; an affine seed keeps the shape it was given;
  the three seed
  forms are exclusive and a feature seed on a node with no `.sift` file is
  refused naming the file; a point put on the bench is an item `get_bench`
  lists, focused, at the track stage, seated on that point; a split answers with
  the label the half that came off took and that half is at the cluster stage; a
  thresholds call moves the bars it names and leaves the rest; a track put on
  the bench carries the 8 px shift bar, and with that bar at zero a fit leaves
  a sighting whose `track` block carries `walked_px`, a two-number `walked_to`
  and a `walked_plain_zncc`, and `sight_bench_observation` at `walked_to` pins it with
  its keypoint there and the walk fields gone; a commit answers
  with a version, writes one `Edit` row as `Mcp`, and `undo` takes it back,
  while a second commit of the same track answers `changed: false` at the cursor
  it was already at, naming that same point and pushing no version; a
  rename answers with the new label and the old one then names nothing; each
  refusal is the bench's own sentence and pushes no version; and the two steps
  that read photographs defer to a worker, land their version, and are what
  `get_background_tasks` reports afterwards, with the reads reporting
  `evaluation.state` as `evaluating` until the evaluation that follows lands and
  `current` after it, and the measurements reaching the wire under the
  observation indexes they were computed for. Moving `max_shift_px` with
  `apply_bench_track_thresholds` pushes one version and makes the track
  `evaluating`, and neither `set_bench_search_px` nor `evaluate_bench_track` is
  a tool. A stage change states its stage **once**; a fit on a node with nothing
  decoded still defers, and past the reply window answers with the handle; a
  step the **track**
  rules out refuses inline in the step's own sentence, starting no task and
  pushing no version; and the point a commit replaced is reachable by the very
  index `get_scene` reports as the selection, which is above that node's point
  count, and by the index and id the commit's own reply names it with. A `w = 0`
  point put on the bench comes back with `stage_data.at_infinity` true, its
  coordinate under `direction` as a unit vector and `position` null, where a
  finite one comes back the other way round; and a fit of that track reports the
  classification in its sentence and, on the demo's forty-five-degree camera arc,
  promotes it, which `stage_data` then says.
- **`create_bench_tracks` is one version that one undo takes back**: a list
  holding new points, a point already on the bench and a point named twice
  pushes one version labelled with the count, answers one entry per entry in
  order, the benched point's naming its item with `changed: false`, and leaves
  the focused item focused and the selection where it was; a one-point list is
  labelled as `create_bench_track` labels it and leaves nothing focused when
  nothing was; a list whose every point is on the bench pushes no version and
  answers `changed: false` with its own `report`; an empty list, a point past
  the end, a deleted point, another label for a benched point, a point named
  twice under two labels and a blank label each refuse the whole list, leaving
  the bench as it was with no version; and the viewed point's track takes the
  read-only bars, named in the version label, while the others start at the
  defaults. On a `sift_files` node converted after its points went on the
  bench, a batch rebuilds the frameless items in its one version, each
  answering `changed: true`, labelled with the puts and the rebuilds counted
  apart and joined by `, and `, and one undo takes the puts and the rebuilds
  back together; while the conversion holds the node, a batch that would
  change anything is refused in the busy sentence and pushes nothing, and one
  whose every point is on the bench already is not refused.
- **The selected observations are the bench's, and do not outlive their
  track**: `select_bench_observations` replaces the set sorted and without
  repeats, `get_bench_track` reads it back, it writes one `Selection` row and
  no version, and an empty list clears it; a verdict keeps it, a rename keeps
  it under the new label, and an undo clears it; a duplicate, and a focus of
  the first item after it, leave none; a split clears it; and a selection on a
  track that is not focused, or past the end of the list, is refused.
- **Focusing is not a step**: `focus_bench_item` and `unfocus_bench_item` push
  no version, each writes one `Selection` row, a second unfocus is a no-effect
  reply naming no item, a focus is not refused while a task holds the node,
  `get_bench` reports the focused item on its node and `null` on another, and
  `activate_bench_item` and `deactivate_bench_item` are unknown tools;
  `select_point` of the origin keeps the item focused and of another point
  unfocuses it with a `Stopped editing` row and no version, `focus_bench_item`
  selects the origin, and `unfocus_bench_item` selects it too.
- **`set_view` aims at a point and at a bench observation**: `point` puts the
  point's world position at the orbit target, leaves camera view and moves no
  selection, and is refused beside a second form;
  `bench_observation` looks through the camera image the observation is in,
  and an index past the end of the list is refused. `fov_short_axis_deg` beside
  `fit`, `look_through`, `exit_camera_view`, `point` or `bench_observation` is
  refused naming the form, while alone, with a piece of the explicit camera or
  with a relative form it is accepted.
- **The relative forms land where their axes and signs say**: `move` goes
  along the level axes from a camera looking down, `turn` with a positive yaw
  faces left and with a negative yaw and a positive pitch faces right and up,
  and `orbit` with a positive yaw swings the camera to its right around a
  target that stays, all checked numerically; given together they apply as
  move, turn, orbit whatever order the call spells them in; a turn in camera
  view keeps it and turns about the camera's up, while a move or an orbit
  leaves it; a relative form beside an absolute one, an empty one and an
  unknown unit are refused.
- **The unit is reported and converted**: `get_scene` reports a file's
  `world_space_unit` on its node and on the view, and `null` for a file with
  none; selecting another reconstruction changes the view's unit, and no
  selection is `null`; `mm` drawn at 0.001 reports `m`, while `mm` drawn at 2
  is `null` and a stated unit on it is refused naming the scale; ten feet moves
  3.048 m with a reconstruction in metres selected and ten units with one in
  feet; and a physical unit with no selection, or on a selection with no unit,
  is refused before anything moves, while the same distance without a unit
  moves in scene units.
- **`animate` eases to where the instant call lands**: the reply is the end
  view while the camera still stands at the start, and landing the ease puts
  it at the reply's view; an animated look-through enters camera view when the
  ease lands rather than when it starts; and `animate` beside
  `exit_camera_view` is refused.
- **`content_hash` is the hash the version's point ids carry**: an edit that
  creates a point moves it, the created point's id is built from the eight
  digits it reports, and an undo takes it back to where it was.
- **A cursor move keeps the photograph and the point selected**: a run of undos
  and redos across bench steps leaves `selection.camera_image` and
  `selection.point` exactly where they were, and so does a jump. Across a
  `delete_camera_image` the selection follows the photograph by name -- back to
  the index it held before the renumbering -- and a delete of the photograph
  being looked at clears it, which an undo does not undo. Camera view follows
  the photograph it looks through the same way, and ends where that photograph
  is the one a `delete_camera_image`, or a redo of one, takes away.
- **The counts are the version's**: a commit that writes one observation fewer
  than the point it replaces moves `get_scene`'s `observations` by one, and an
  undo moves it back.
- **The display transform round-trips**: `get_scene`'s `transform` reads as
  the identity until `set_reconstruction_transform` sets it, then as what was
  set, with `dirty` still false; an undo takes it back. Setting the identity on
  a node already there is refused, as is a bake of one, and a zero quaternion
  or a scale of zero is refused at the parse. The patch tool refuses a node with
  no item on its bench focused and names the focused item in its label once
  there is one; a bake is one `Edit` row, leaves the transform at the identity and
  the node dirty, and its undo restores the transform the bake consumed.
- **A run's records are read back** by `get_op_values`, in `mcp::tests::op_values`:
  without a `serial` it reads the newest run's version; with one, a bare index of
  the version at the cursor is followed back to the run's version past a deletion
  and a renumbering, and the id of the point deleted since still reads its record,
  which the later run's version refuses for that point alone; a version no op's run
  made is refused with the versions one did; and of a released version the values
  are given and a call that names an element is refused.
- **The spec's own counts are read back**: the tool count, the number of reads
  and the panel list in the prose above are asserted against `catalog()` and
  `Tab::ALL`, because a number written out in words is the first thing to go
  stale.
- **The catalog is one hundred and forty-six tools**, thirty-four of them reads, six of the
  `Input` kind, two of the `Save` kind, one of the `Quit` kind and one of the
  `Close` kind, those ten carrying `destructiveHint: true`;
  `set_window_layout`'s schema advertises `sfm_explorer_layout`, `window` and
  `layout`, with the `window` section's five keys under it, and `screenshot`'s
  advertises `panel_name`, `hud`, `max_dimension`, `crop_px` and `widgets`.
- **A listing says what the frame drew**, in `mcp::tests::widgets`, which
  captures `Context::run_ui` frames of a viewer-shaped UI with the real Scene
  panel in a dock, at a scale that is not 1, exactly as
  `App::capture_mcp_widgets` does: a panel listing's `rect_px`, offset by the
  body's origin, is the widget's rectangle in the window's listing, and the
  target's size is the size a screenshot of the panel comes back at; `crop_px`
  keeps the widgets that overlap it, each whole; each dock tab is a `tab` with
  its `panel_name`; a right click on a Scene row lists one `context_menu` owned
  by the row with `at_px`, and its items are not in the main list; a menu bar
  menu is a `menu` whose items' paths start with its name; a combo box in a
  panel opens a `dropdown`; a dialog is in `dialogs` and not in `widgets`;
  `path` tells two buttons of one name in different containers apart; and a
  point finds the topmost clickable widget, the row rather than its label and
  the menu once one covers the row. `get_widgets` defers and writes its `Query`
  row; it and `screenshot` refuse a closed panel, one behind a tab, a minimized
  window, a crop outside the target naming its size, a crop with no area and
  `widgets: true` beside `hud: false`; and a screenshot with a crop and a
  listing defers with both and says so in its caption and its row.
- **The viewer's controls are named**, in `mcp::tests::names`, which draws the
  real Image Detail toolbar and its gear popup, Track View's body with a track
  on the bench and with its Rename field open, and the Go to Point, Bundle
  Adjust and Save As Minimal dialogs, and reads the names their number boxes,
  dropdowns, text inputs and icon buttons are listed under; none of the
  number boxes, dropdowns and text inputs drawn there is unnamed, and a
  number box keeps its name while a click has it open for typing.
- **The input tools reach what a person's input reaches**, in `mcp::tests::input`,
  which runs each call a step per frame through the same `PendingInput` the
  viewer runs, in real egui passes that draw the viewer's own menu bar,
  shortcuts and dialogs (`app::Chrome`, the calls `run_egui_pass` makes) and a
  dock with the real Scene panel and the real Image Detail panel drawing a
  synthetic photograph: a right click on a Scene row replies with one
  `context_menu` owned by that row, and a hover on its `Align to` gives a
  `submenu` owned by it with no `panel_name` on the owner; a menu bar button
  opens its menu and a click on its `Go to Point...` item runs it, the reply
  listing the dialog and no menu; a click on a widget under an open menu is
  refused naming the menu; a click on the title of a section straight after the
  section above it was folded lands on that title, which is sliding up, and a
  hover there ends on it with one row; a click on a widget that moves in every
  frame is refused and presses nothing; `count: 2` is one frame with a click
  and a double click and no triple click, also when every frame takes half a second; `command` + `Z` undoes through the menu bar's shortcut, the MCP
  row before the person's `Undo:` row; Escape closes Go to Point and the reply
  no longer lists it; `I` over Image Detail toggles its intrinsics layer and
  elsewhere does not; `type_text` fills the Go to Point field's `value`, a
  second call types after it, and Enter then selects the point; `type_text`
  sets a number box named by its widget id, replacing its number, which a box
  that takes its value when left has after Enter; it types into a number box a
  click opened; text that is not a number leaves the value as it was and a
  number past the range is clamped; it sets Load Demo Data's number of points
  as it types, and holds a number below the box's 300 to 10,000 to 300; the modifiers are released afterwards; `type_text` is refused on
  a widget that is not a text input or number box, naming both roles, and with
  nothing focused; an unknown key is refused with the names; a
  point outside the target, a closed panel, a panel behind a tab, an unknown
  widget id (listed before, and never listed) and a minimized window are each
  refused in the words above as one failed row; the parse refuses no target,
  two targets, `panel_name` beside `widget`, a third click, an unknown button or
  modifier, a malformed id and empty text; and every field a listing or an
  input reply carries is a spelled-out wire name. A `drag` across a drag-sensing
  pad in the Background Tasks panel starts one drag and stops one, its deltas sum
  to the path's span, and it writes one row naming both ends; `mouse_button` and
  `modifiers` are held in every frame of it and the modifiers are released
  afterwards; a path with one point outside the target is refused before the
  press; and the parse refuses a missing path, one of fewer than 2 or more than
  120 points, and a point that is not two numbers. A `scroll` over a list
  larger than its `ScrollArea` both ways moves it by 40 points a line for
  `delta_lines` and by its pixels in points for `delta_px`, on both axes at
  once, and replies only once egui has finished the scroll; Shift turns a
  wheel's vertical scroll horizontal and is released afterwards; a scroll
  writes one row naming its point and its delta, and moves the pointer
  `platform::pointer_in_rect` tests against; a point outside the target is
  refused before anything is delivered; and the parse refuses no delta, both
  deltas, a zero delta, a malformed one, an unknown modifier and a
  `mouse_button`. The 3D viewport's and Image Detail's own tests check that a
  Ctrl+wheel notch zooms as far as a plain notch, and Image Detail's that a
  trackpad scroll pans the photograph the way its delta moves the content on
  both axes. In the windowed suite,
  `ui_basic`, a left `drag` across the 3D viewport orbits the camera: the
  position `get_scene` reports moves and the target distance does not.
- **Schema and parser cannot drift**: the cached catalog schema supplies the
  accepted top-level argument names to the parser, so a tool has one declaration
  of that vocabulary. The parser also derives the accepted names of every
  closed object nested in an argument from its catalog schema, including the
  elements of an array of objects such as `bundle_adjust`'s `cameras`. A
  catalog-wide regression adds an unknown key to every representative call, and
  a second walks the catalog for every closed nested object and probes both
  directions of its schema, one level further down where a nested object holds
  closed objects of its own: `bundle_adjust`'s `image_prior` names its keys and
  those of its three widths objects in the parser, and the walk probes both
  levels, so they cannot drift either. `set_window_layout`'s document is the exception: the
  layout parser reads it, and its `window` keys are one constant that a test
  compares with the schema. The vocabulary rule is asserted the same way, including
  that a panel argument is `panel_name` and never
  `panel`, and that `hud` — the one allowed initialism — is on `screenshot` and
  nowhere else, so a second one cannot arrive quietly.
- **Catalog and command metadata agree**: one valid representative call for
  every advertised tool is parsed and its command name and query classification
  are compared with the catalog. The fixture and catalog must contain exactly
  the same unique names, so adding a tool requires adding its valid call too.
- **The tool list carries its cache hints at the revision a real client
  negotiates.** The test initializes the way a current client does and then uses
  whatever version comes back, rather than hard-coding one — the SDK negotiates
  down from the newest revision, and pinning a version would make the test
  assert the SDK's default instead of the server's obligation.

**The protocol is tested over a real socket, in the same headless module.**
`serve` takes a wake *closure* rather than an `EventLoopProxy`, so nothing in
`server` depends on winit and a test can start a genuine server on port 0 with
an ordinary thread standing in for the GUI — one owner of the state, applying
one command at a time, which is exactly the discipline the real frame keeps.
Requests go out as hand-written HTTP/1.1 rather than through an HTTP client
dev-dependency: a POST with a JSON body is a dozen lines, and the bytes on the
wire are the point. That covers the `initialize` handshake and the `serverInfo`
it answers with, `tools/list`
matching the catalog, a `tools/call` reaching the stand-in GUI and returning
`structuredContent`, a viewer refusal arriving as `isError: true`, a malformed
argument arriving as a JSON-RPC error instead, a foreign `Origin` getting
`403` while the endpoint's own origin and a missing one both pass, a call
in flight when the endpoint is stopped still getting its reply after the port
has closed to new calls, and a call made after the GUI's end of the queue has
closed being refused as quitting with `isError: true`.

`crates/sfm-explorer/src/cli.rs` carries its own tests for the flag, including
the case that matters most: `--mcp scene.sfmr` must not eat the path as a port,
and `--mcp 70000` must be refused rather than read as a path.

**`screenshot` is the one tool with a real frame behind it**, so it also has
tests in `ui_basic` (`pixi run ui-test`, on all three desktop platforms), which
launch a viewer with `--mcp 0`, read the endpoint off its stdout and speak the
same hand-written HTTP to it. Those assert the size and decodability of the PNG
rather than its pixels, since what a frame *looks* like is not a stable thing
to assert: a
`screenshot` with no arguments decodes to the window's `inner_size`, one of a
panel decodes smaller in both axes, `max_dimension` bounds the longer side, the
render target is inside the `viewer_3d` crop and within a body margin of it, and
a panel that is closed or behind a sibling is refused by the real viewer with
the message the headless tests specify. What the headless tests assert about the
tool is everything before the pixels: that it defers, what it defers with, that
it refuses a minimized window, and that its caption is built while the state is
still borrowed. A `screenshot` of the Scene panel with `widgets: true` lists the
demo row's label inside the picture it came with.

**`get_widgets` and `click` are how the rest of `ui_basic` reads and drives the
window**: its menu, panel and HUD tests list widgets and click them over the
same endpoint rather than reading the platform's accessibility tree. Only the
Windows `window_appears` smoke test reads that tree, through UI Automation.
The Windows test that presses a real right mouse button aims it with the
window block's `inner_position` and a
listing's `rect_px`, and reads the menu it opened with `get_widgets`
([architecture.md](architecture.md) § "Testing").

**One editing test runs against a real viewer too**, in the same file and by the
same route: load the demo node, delete a point over the wire, read
`get_reconstruction_history` back, undo, and read the Action Log. Not because
any of that needs a frame, since it is all under headless test above, but
because the claim the editing family makes is that an agent's edit lands in the window the human is looking at, in
the same history and attributed to the agent, and a real viewer is the only
place that claim can be checked end to end.

**A `set_window_layout` window portion against a real window** is not covered:
maximize, read back `maximized`, restore, read back the original inner size —
the round trip, not pixel positions, since where a window manager actually puts
a window is its business. What `ui_basic` does cover of the document is the
startup load ([panel-layout.md](panel-layout.md) § "Testing").

## Editing reconstruction data

The surface edits reconstruction data, and the invariant it does that under is
the document model's, stated in value terms
([document-model.md](document-model.md)):

> **The loaded value is never mutated.** A node holds a *history* of versions
> with a cursor on one of them, and an edit is a function from the value at the
> cursor to the next value, pushed as a new version. Nothing writes through the
> value the previous version holds, so a version is still exactly what it was
> and undo is a move of the cursor rather than an inverse operation.

That is what makes an agent's edit safe to offer at all. The content hash still
describes the contents, because the contents of any given version never change;
`pt3d_<hash>_<index>` ids keep resolving across an edit through the version
graph ([goto-point.md](goto-point.md) § "The ID forms and the version graph");
the human can see what happened in the Edit History panel and go back
to any of it; and per-node `transform` stays what it always was, view state
that reaches the GPU as a model matrix and is not part of the value.

Which is also why the wire needs no vocabulary of its own for any of this. The
tools are the menu's own `AppState` calls (§ "The editing family"), the history
is the panel's own list (§ "`get_reconstruction_history`"), and the save is the
File menu's (§ "`save_reconstruction`"). An agent and a human editing the same
node take turns rather than working in two different worlds.

**A lens changes through a fit or a solve, never through values the caller
gives.** `switch_camera_model` replaces a camera with another model fitted to it
(§ "`switch_camera_model`"), and `bundle_adjust` refines a camera's focal length
and distortion where the call releases them (§ "`resect_camera_image` /
`bundle_adjust`"). No tool sets a camera's parameters to given numbers. Such a
tool would be an edit like the others under this model, but it has real work
behind it (a partial-parameter merge against `CameraModel`, and the re-upload of
every frustum, distorted mesh and image quad built from the lens that changed),
and it would need an edit spec of its own beside the rest in
[edits/](edits/README.md). A model switch can be shown as a proposal an agent
inspects before applying it, with `propose_camera_model` and the proposal form
of `switch_camera_model` (§ "`propose_camera_model` /
`cancel_camera_model_proposal`").

### Loose images, and the names held for them

The other reason the vocabulary is careful. The flow worth building toward is:
open a reconstruction, load a folder of images that are *not* in it, browse them
against the structure, and resect the ones that fit — which is `Resect Image`'s
existing question asked of a picture that has no pose yet rather than one whose
pose is in doubt.

Nothing here implements it. What this surface does is **not spend the names**:

| Tool | What it would do |
|------|------------------|
| `open_images` | Load a folder or a list of files as loose images |
| `list_images` | The loose set — no pose, no reconstruction, no track |
| `get_image` | One loose image: path, dimensions, EXIF, any `.sift` beside it |
| `select_image` | Select one for the Image Detail panel |

Each of those is the short name of an entity that genuinely has no
reconstruction behind it, sitting beside the `camera_*` tool that names the
posed thing. Spend `list_images` on camera images and every one of them has to
be named around the collision instead — or the surface has to break
compatibility to reclaim it.

Other candidates, in rough order of value:

- **MCP resources**, one per loaded reconstruction
  (`sfmr://seoul_bull/summary`), so a client can attach scene state as context
  without a tool call.
- **`subscriptions/listen` notifications** when the human changes the selection
  or opens a file, so an agent watching alongside a human stays in step. This is
  the one feature that needs SSE, which is why the server can answer every
  request with `application/json` today.
- **`run_align`**, exposing the Scene panel's `Align to…` — a real operation
  with a real answer, and the natural next verb after the read surface.

## Non-goals

- **Not a data channel.** No tool returns point arrays, descriptors, thumbnails,
  a whole track table column or a whole track table; `find_points` returns at
  most a page of summary values. The agent reads `.sfmr` files with `sfm inspect`; it
  asks the viewer about *state*.
- **Not a replacement for the CLI.** Solving, matching, transforming and
  exporting stay `sfm` subcommands. The viewer's MCP surface drives the viewer.
- **No remote access.** Loopback only, no auth, no TLS. A viewer on another
  machine is a different problem.
- **No headless mode.** The window is the point. An MCP server with no window
  behind it would be a worse `sfm inspect`.
- **No dialogs on an agent's behalf.** `save_reconstruction` takes a path and
  opens no chooser when it has none, and `save_point_patch` requires one. A modal `rfd` dialog stops the
  GUI thread pumping, so every queued tool call would time out behind a window
  only the human can answer. A `click` can still press a menu item that opens
  one, as a person's click would, and the same wait follows.
- **No input below egui.** `click`, `hover`, `drag`, `scroll`, `press_key`
  and `type_text` put events into egui's input, so they never pass through
  `winit`, the keyboard layout or an input method (§ "What synthetic input does not exercise"). The
  command vocabulary stays the way an agent changes the viewer; the input tools
  are for what only a widget does and for testing the widgets themselves.
- **No persistence of what an agent *set*.** The endpoint is not remembered
  between runs, and neither is any display state, arrangement or selection an
  agent set through it. What an agent *edits* is a different thing, and
  `save_reconstruction` is how that reaches a file. The viewer does
  restore a layout at startup — the one *the human* saved to
  `~/.sfm-explorer-default-layout.json` ([panel-layout.md](panel-layout.md)
  § "The default layout file")— and an agent that wants its arrangement to
  survive a restart asks the human to save it; `get_window_layout` hands over the
  document to point at.
- **No positioning a panel.** `show_panel` has no `where`: the home rule
  decides, and `set_window_layout` takes the whole tree. A `move_panel` with a
  destination vocabulary is a later question, if the tree turns out to be too
  blunt an instrument.
- **No choosing a monitor by name.** A window portion takes a position; an agent
  that wants the other monitor reads `monitors` and sends a position on it.
- **No exclusive fullscreen.** `fullscreen` is `Fullscreen::Borderless(None)`,
  on the current monitor. Video modes are a different feature.

## Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `--mcp PORT` | `8787` (`cli::DEFAULT_MCP_PORT`) | The loopback port to bind. `0` takes an ephemeral one, printed at startup. |
| `list_camera_images` `limit` | `50` (`read::DEFAULT_LIMIT`) | Rows per page. `0` is refused, as the schema's `"minimum": 1` says. |
| `list_camera_images` `limit` cap | `500` (`read::MAX_LIMIT`) | The most one call will return, whatever it asked for. |
| `find_points` `limit` | `50` (`read::DEFAULT_LIMIT`), at most `500` (`read::MAX_LIMIT`) | Points per page, as `list_camera_images`. |
| `get_colour_residuals` `limit` | `50` (`read::DEFAULT_LIMIT`), at most `500` (`read::MAX_LIMIT`) | Views per page, as `list_camera_images`. |
| `screenshot` `max_dimension` | none — the native size of whatever was photographed | Longest side of the returned PNG. Below `16` (`frame::MIN_MAX_DIMENSION`, the schema's `"minimum"`) is refused. |
| `get_action_log` `limit` | `200` (`read::ACTION_LOG_DEFAULT_LIMIT`) | Entries per call. `0` is refused, as the schema's `"minimum": 1` says. |
| `get_action_log` `limit` cap | `1000` (`read::ACTION_LOG_MAX_LIMIT`) | The most one call will return, whatever it asked for. |
| Breakdown rows per operation | `128` (`ActionLog::DETAIL_EVENTS`) | Rows `detail` and `get_background_tasks`'s `phases` carry, plus a line saying how many were dropped: the first of them for `detail`, which is folded, and the last for `phases`, which is a transcript. |
| Apply timeout | `30 s` (`server::APPLY_TIMEOUT`) | How long a tool call waits for the GUI thread. |
| `set_view` `fov_short_axis_deg` | `5`–`160` degrees (`view::MIN_FOV_DEG`, `view::MAX_FOV_DEG`) | Accepted range, matching what interactive FOV zoom clamps to. |
| `set_view` `turn` / `orbit` pitch limit | `0.01` rad from `world_up` and its opposite (`camera::POLE_MARGIN`) | Where a pitch stops, as a drag's does, so the roll stays defined. |
| `set_view` `move` `unit` | none: the view's own unit | One of `mm`, `cm`, `m`, `in`, `ft` (`sfmtool_core::WORLD_SPACE_UNITS`). |
| `set_image_detail_display` `intrinsics.distortion_scale` | `1, 2, 3, 5, 10, 20, 50` (`IntrinsicsDisplaySettings::SCALE_LADDER`), or `null` for auto | The only exaggerations accepted, being the ones the gear popup offers. |
| `set_image_detail_display` `intrinsics.grid_cols` | `8, 12, 16, 24, 32` (`IntrinsicsDisplaySettings::GRID_LADDER`) | The only densities accepted, for the same reason. |
| `set_image_detail_display` `max_features` | `≥ 1`, or `null` for all | `0` is refused: "no features" is `overlay_mode: "none"`. |
| `set_viewer_3d_display` numbers | Each slider's range and decimals (`viewer_3d::display::Field::control`) | The only values accepted, the ends included; a value inside is rounded to the decimals the slider shows. The ranges are listed beside the document in § "`get_viewer_3d_display` / `set_viewer_3d_display`". |
| `bundle_adjust` `release_focal` | `false`, every camera's focal is held | The default for every camera of one of the seven releases each row of the Bundle Adjust dialog collects. |
| `bundle_adjust` `release_distortion` | `false`, every camera's distortion is held | The second; `true` needs the same camera's focal. |
| `bundle_adjust` `release_principal_point` | `false`, every camera's principal point is held | The third; accepted on every model, with or without the focal. |
| `bundle_adjust` `release_image_focal` | `false`, every image's focal scale is held | The fourth; refused where `release_focal` is, and moves the camera's focal to its images' mean. |
| `bundle_adjust` `release_image_principal_point` | `false`, every image's principal-point offset is held | The fifth; accepted on every model, and moves the camera's principal point to its images' mean. |
| `bundle_adjust` `release_image_radial_bspline` | `false`, every image's radial correction is held | The sixth; accepted on `SFMTOOL_PINHOLE` alone, with a positive finite spline domain end. |
| `bundle_adjust` `release_image_rolling_shutter` | `false`, every image's rolling-shutter rates are held | The seventh; accepted on `SFMTOOL_PINHOLE` alone. |
| `bundle_adjust` `rolling_shutter_scanlines` | each camera's stored setting, or `"UNKNOWN"` where it stores none | The dialog's Scanlines choice opens on the same; an absent setting is never taken as rows. |
| `bundle_adjust` `image_prior` | each camera's widths derived from the solve, loose 0.1 and floor 0.001, and 0.01 and 0.0001 for the radial correction and the rates | The core function's `ImagePriorOptions::default()`; the dialog has no control for it. |
| `bundle_adjust` `cameras` | empty, every camera takes the call's defaults | An entry's left-out field takes the call's default, so an entry states only what differs. |
| `bundle_adjust` `free_points_cross` | `true`, free points cross | The core function's default, `FreePointPolicy::CROSS`; `false` is the dialog's crossing checkbox cleared. |
| `bundle_adjust` `decision_steps` | `false`, one solve over every observation | The dialog's checkbox on a node not yet adjusted, and not the setting it last ran there; `true` is the adjustment in passes at their defaults. |
| `switch_camera_model` `camera_model` | the camera's own model | Which makes the call a refit of a spline camera's spline. |
| `switch_camera_model` `coeff_count` | the camera's own count for its own spline model, else `8` (`DEFAULT_COEFF_COUNT`) | A refit changes only what it names. |
| `switch_camera_model` `spline_domain_deg` | the camera's own domain end in a refit, else the far image corner | Kept exactly, not taken through degrees and back. |
| `switch_camera_model` `drop_per_image_adjustments` | empty, every image keeps its own values | `propose_camera_model` adds the drops its target requires; the direct form refuses a kept parameter the target cannot carry. |
| `propose_camera_model` arguments | as `switch_camera_model`'s | The proposal is the fit the direct form would make for the same arguments. |

## Open questions

- **Discovery for multiple viewers.** With ephemeral ports, an agent has no way
  to find the running instances. A registry file — `~/.sfmtool/explorer-mcp.json`,
  written on bind and removed on exit — would solve it, at the cost of a stale
  file after a crash. Worth it only once running two viewers at once is common.
- **Should the human be able to turn it off?** A `Help ▸ MCP` menu item showing
  the endpoint and a Stop button costs little and is the honest counterpart to
  the title-bar announcement.
- **Screenshot resolution policy.** A native-size window on a 4K display is a
  lot of tokens. `max_dimension` defaulting to something like 1280 might
  serve agents better than defaulting to native — but a downscaled screenshot is
  a worse answer to "is this point cloud noisy". Decide with a real agent in the
  loop.
- **Should `get_scene` carry `window` at all?** It costs a few lines in every
  `get_scene` reply and saves an agent one call before deciding whether to
  screenshot. `get_scene` carries it alongside `window_title`, which it
  subsumes.
- **`focus: true` and the human.** An agent that steals focus while the human is
  typing in another application is being rude. The platform usually prevents it;
  if it does not, the window section's `focus` may want to become "request
  attention" (`Window::request_user_attention`) instead.
- **Reporting the default layout file in `get_window_layout`** (`default_file:
  { path, exists }`), so an agent can tell the human where to save the document
  it just read. Two fields; add if an agent asks.
- **Window and layout notifications.** The human resizing the window or dragging
  a tab reaches the agent only where the Action Log records it, which the dock
  rearrangements deliberately are not ([action-log.md](action-log.md)); a resize
  is still something the agent learns by asking. Same gap as selection changes,
  same answer.
- **An intermediate render target** if a platform's surface refuses `COPY_SRC`.
  None of the three supported backends has, and a per-frame blit for a case that
  has not arisen is the wrong trade until it does.
- **Should a panel screenshot include its tab bar?** The body is what the panel
  shows; the tab bar is the same titles every time. Excluded; include it if
  an agent needs to see which tab is in front, which `get_window_layout`'s
  `panels` already says.
- **Held keys.** The 3D viewport's fly keys act for as long as a key is down,
  and `press_key` holds a key for one frame, so no tool flies the camera. A
  `hold_ms` argument would cover them. There is none because `set_view` already
  moves the camera exactly, so only a test of the fly handling itself would need
  it.
- **Tooltips.** egui draws them on their own `Tooltip` layer after a hover
  delay, and the listing skips that layer. Listing them as a third kind in
  `menus` would be easy, but a test would have to wait out the delay.
- **Whether `get_widgets` should list painted-only text.** The HUD and the
  Move Camera banner draw text with no accessibility node, so the listing
  cannot report them. They could register nodes with no interaction, which
  would help screen readers as well as the listing; that is a change to the
  panels rather than to the surface.
