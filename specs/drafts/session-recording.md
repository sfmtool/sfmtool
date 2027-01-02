# Session Recording

**Status:** Draft. Amends [gui/edit-history.md](../gui/edit-history.md) and
[gui/action-log.md](../gui/action-log.md). Nothing in it is built. Decided by
the maintainer: a recording holds the starting `.sfmr` file, every action of
the session, and possibly snapshots of the reconstruction along the way; a
recording can be replayed both by an agent calling the Python API and by an
agent calling the viewer's MCP tools, so every recorded edit has a Python call
and an MCP tool call that take the same parameters; a recording holds no
point-index maps; a point can be identified without its index, by its
3D position or by an image and a pixel in it; images are identified by name; a
recording stores every point reference as a query (an image name and a pixel,
or a position and a radius) and never as an index; the Python bindings and
the MCP handlers resolve such a reference to a point index themselves, so an
edit call takes point references; the radius of the position form means
what the repository already uses to size a patch's `(u, v)` coordinate
system, the patch half-extent; the position form matches the points within a
ball of that radius; a reference to a finite point never matches a point at
infinity, nor the reverse; a point with no patch frame is recorded with
radius 0; and a record refers to a stored distance measurement by its two
endpoints, each an image name and a pixel; a measurement reference marks an
absent endpoint as absent, orders its two endpoints, treats an endpoint in
every respect as the observation form of a point reference, and carries the
measurement's stored label; a recording holds no measurement-row map;
`get_annotation` and `select_annotation` accept a measurement reference, so
that the calls are consistent; and recordings go in a directory inside the
workspace, where their `.sfmr` files are saved; and the starting file is saved
into the recording, not copied bit for bit, so that it carries the workspace
reference that is correct there. Stated by the maintainer as
preferences, not yet confirmed as decisions, and adopted here: the position
form always uses the point's homogeneous coordinates `xyzw`; and a
recording's directory alternates a `.sfmr` file and a `.jsonl` file of the
edits made after it. Not decided: everything under
[Open questions](#open-questions), which includes the names
this draft uses for the feature, the file and its records.

## Purpose

SfM Explorer is the viewer in which a person, or an agent, improves a
reconstruction by hand: deletes bad points, moves a camera, adds or corrects a
track, runs a bundle adjustment, and saves the result. This draft proposes that
the viewer can record such an editing session of one reconstruction to a file,
so that the session can be replayed later. A recording holds the reconstruction
the session started from, every edit in the order it was made with the
parameters it was made with, and the actions around the edits that show what
was looked at. A person or an agent can read it to see which edits were made
and why, and can run it again to get the same reconstruction.

Today a session leaves only its final state. The viewer keeps every version of
a loaded reconstruction and, for each step between two versions, what the step
did to point indexes, but only while the viewer runs:
[gui/edit-history.md](../gui/edit-history.md) lists "History across sessions"
under its non-goals, and a save writes the value at the cursor and none of the
versions before it ([gui/saving.md](../gui/saving.md) § "Non-goals"). The
Action Log lists what was done and by whom, but it is held in memory, it drops
its oldest entries past 10,000, and its entries are text that cannot be run
again ([gui/action-log.md](../gui/action-log.md) § "Non-goals"). So after a
long session nobody can tell which edits turned the starting file into the
saved one, in what order, or repeat them.

A recording has three uses:

- **Reproduce.** Run the same edits on the same starting file and get the same
  result, without a window.
- **Inspect.** Read which edits were made, with what parameters, by whom, and
  what was selected or looked at before each one.
- **Learn from and transfer.** Let an agent study how a reconstruction was
  improved by hand, and apply or compare the same edits on another
  reconstruction of the same images, where the point indexes mean nothing.

## What is decided

1. **Contents.** A recording holds the starting `.sfmr` file, every action of
   the session, and possibly snapshots of the reconstruction along the way.
2. **Two replay surfaces.** An agent that calls the Python API replays a
   recording, and so does an agent that calls the viewer's MCP tools. Every
   recorded edit therefore has a Python call and an MCP tool call that take the
   same parameters.
3. **A recording holds no point-index maps.** The map the edit history
   computes for each step is not part of the record.
4. **Points have descriptions that do not depend on numbering.** Besides its
   index, a point can be identified by its 3D position, or by one of its
   observations: an image and a pixel in it.
5. **Images are identified by name.** The name is the image name of
   [GLOSSARY.md](../GLOSSARY.md) § "Image names": the path relative to the
   workspace that `images/names.json.zst` holds.
6. **A recording stores a point reference as a query, never as an index.** The
   query has one of two forms: an image name and a pixel coordinate in that
   image, which is one of the point's observations; or a position and a
   radius.
7. **The call resolves the reference.** The Python bindings and the MCP
   handlers translate a query-based point reference into a point index for
   the operation. An edit call therefore takes point references and resolves
   them itself, and whoever replays a recording does no lookup of their own.
8. **The radius of the position form is a patch half-extent.** In the
   maintainer's words, "radius means the same thing we use to size the patch
   u/v coordinate system". It is the half-extent the `.sfmr` format and the
   patch specs define, with the format's convention for a point at infinity
   ([The position form is homogeneous](#the-position-form-is-homogeneous)).
9. **The match region of the position form is a ball.** A reference with
   position `p` and radius `r` matches a point whose position lies within `r`
   of `p`.
10. **A finite point and a point at infinity never match each other.** A
    position-form reference with `w = 0` matches only points with `w = 0`, and
    one to a finite point matches only finite points, whatever the distance
    or direction.
11. **A point with no patch frame gets radius 0** in a recorded position-form
    reference.
12. **A record refers to a stored distance measurement by its two endpoints**,
    each given as an image name and a pixel coordinate in that image
    ([How a record refers to a measurement](#how-a-record-refers-to-a-measurement)).
13. **An absent endpoint is marked as absent.** A measurement reference states
    each endpoint as present, with its image name and pixel coordinate, or as
    absent, so it can name a stored measurement with one or both endpoints
    absent.
14. **The two endpoints are an ordered pair**, first and second as the format
    stores them. A reference does not match a measurement that has the same
    endpoints the other way round.
15. **An endpoint is treated the same as the observation form of a point
    reference**, in the maintainer's words "fully the same": both are an
    image name and a pixel coordinate, and one pixel tolerance covers both.
    This draft reads that as the same fields, the same tolerance rule and
    defaults, and one resolver code path.
16. **A measurement reference carries the measurement's stored label**, and
    the label takes part in the match. A measurement's label is stored and
    explicit. A point or a track has no stored label, which is why a point
    reference has none.
17. **A recording holds no measurement-row map.**
18. **The read and selection calls for a measurement, `get_annotation` and
    `select_annotation`, accept a measurement reference.** The maintainer
    gave this as "let's make the APIs consistent and logical". This draft
    also applies that sentence, as a principle of the proposal and not as a
    decision, to every call that names a point or a measurement
    ([One shape for every call](#one-shape-for-every-call)).
19. **Recordings go in a directory inside the workspace.** The `.sfmr` files
    of a recording are saved there, so that they refer to the workspace's
    images and `.sift` files as any `.sfmr` in the workspace does. This draft
    reads the decision as one directory for each recording
    ([Storage and container](#storage-and-container)).
20. **The starting file is saved into the recording.** It is not copied bit
    for bit, because it needs the correct relative workspace reference
    ([The starting file](#the-starting-file)).

Beside these, the maintainer has stated two preferences that the draft adopts
and that are not yet firm decisions: the position form always uses the
point's homogeneous coordinates `xyzw`; and a recording's directory
alternates a `.sfmr` file and a `.jsonl` file of the edits made after it
([Storage and container](#storage-and-container)).

The rest of this draft is proposal. Each part says what it rests on in the code
and the specs as they stand.

## What an edit is today

A loaded reconstruction is a list of versions with a cursor
([gui/document-model.md](../gui/document-model.md)). An edit is a function from
the value at the cursor to the next value, pushed as a new version. A version
has three halves: the reconstruction value, the bench beside it, and the
display transform. A step that changes only the bench, or only the transform,
is a version too.

Three facts about that design are what a recording builds on:

- **Each edit is one `AppState` call**, and the menu, the panel, the keyboard
  and the MCP tool all make the same call
  ([gui/mcp-server.md](../gui/mcp-server.md) § "The editing family"). The call
  takes the resolved operation, not the gesture: a stroke of the eraser brush
  ends in `AppState::delete_points` with a list of point indexes
  ([gui/edits/eraser-brush.md](../gui/edits/eraser-brush.md)), and the Move
  Camera lock ends in `AppState::move_camera` with a pose
  ([gui/edits/move-camera.md](../gui/edits/move-camera.md)).
- **Each edit's mechanism is a function in `sfmtool-core`, bound to Python**
  ([gui/edits/README.md](../gui/edits/README.md)), so the same edit can run
  with no viewer.
- **Each step stores its `PointMap`**, and the step list is never pruned: not
  by the history budget, and not when a new edit after an undo discards the
  redo tail ([gui/edit-history.md](../gui/edit-history.md) § "The version
  graph"). Each step also stores a `MeasurementMap` for the rows of the stored
  measurements ([gui/document-model.md](../gui/document-model.md)). These maps
  stay in the viewer's history, where the selection and point IDs follow them.
  By decisions 3 and 17 a recording copies neither.

What a version does not hold is the edit's parameters or who made it. A
`Version` has a serial, a label, a time, the three halves and its unshared
size. The parameters are gone once the call returns, except for what the label
states in words. The actor is known only to the Action Log, which reads it from
its own current actor when the entry is written
([gui/action-log.md](../gui/action-log.md) § "Rust API").

## Proposal: record the resolved operation

A recording stores, for each edit, the operation the edit resolved to and that
operation's parameters. It does not store the gesture. A brush stroke depends
on the 3D view, the window size and which points were drawn; the set of points
it deleted does not. With the resolved operation, a replay needs no
window, and the two surfaces replay the same thing.

The place to capture it is the `AppState` method, since that is the one call
every source of an edit makes. The method knows the resolved parameters.
Where a parameter is a point, the method holds its index, and by decision 6
the recorder writes a point reference for it in place of the index, read from
the value the edit was applied to
([How a record refers to a point](#how-a-record-refers-to-a-point)).

An edit that runs on a background worker pushes its version when the task
lands. Its record is written then, as its Action Log entry is. A cancelled
task, a refused edit and an edit that found nothing to do push no version, so
they are not edits of the recording. They can be kept as context
([Context records](#proposal-context-records)). A run of an op that found nothing
to do is an edit: it pushes a version, which holds the reconstruction of the one
before it ([ops.md](../ops.md#the-surfaces)).

Some steps happen without being asked for. An MCP edit on a node where a person
holds a camera commits that camera first, and an edit on a node with a camera
model proposal open applies the proposal first
([gui/mcp-server.md](../gui/mcp-server.md) § "The editing family"). A save of a
value with pending point edits pushes a version of its own
([gui/saving.md](../gui/saving.md) § "Materialise on save"). Each of these
pushes a version, so each gets its own record, in the order the versions were
made.

## The edits, and the calls each surface has for them

This table lists the operations that push a version or move the cursor, with
the MCP tool and the Python call that exist for each today. Tool names are from
the tool catalog in
[mcp/tools/catalog](../../crates/sfm-explorer/src/mcp/tools/catalog), and
Python names from the binding sources that
[python-bindings.md](../python-bindings.md) indexes. `ER` stands for
`sfmtool.reconstruction.EditedReconstruction` and `SR` for
`sfmtool.reconstruction.SfmrReconstruction`.

| Edit | MCP tool | Python call | Gap |
|------|----------|-------------|-----|
| Delete points (also the eraser brush's stroke) | `delete_point`, `delete_points` | `ER.delete_point(index)`, `ER.delete_points(indices)` | Both surfaces take indexes (the tool also a point ID); by decision 7 each has to accept point references, `delete_points` an array of them ([The argument for many points](#the-argument-for-many-points)) |
| Delete image | `delete_camera_image` | `ER.materialize()`, then `SR.subset_by_image_indices(image_indices, drop_orphaned_points=True)` | The viewer's edit also renumbers the bench; no one Python call does all of it or returns the map |
| Delete measurement | `delete_annotation` | `SR.clone_with_changes(annotations=...)` replaces the whole section | No Python call deletes one row; `ER` has no binding of `with_annotations`. The tool names the row by `annotation_kind` and `annotation_index`; by decisions 2 and 12 both surfaces have to accept a measurement reference |
| Move camera | `move_camera_image` (`camera_image`, `world_from_camera` with `rotation_wxyz` and `translation`) | `ER.move_camera(image, quaternion_wxyz, translation)` | Same world-from-camera pose under different parameter names; Python takes the image index only |
| Resect image | `resect_camera_image` (`camera_image`) | `ER.resect_image_in_place(image, *, cluster_patches_path, min_obs, accept_gate, seed, max_cluster_residual_px)` | The tool's documented call names the image only; it reads the workspace's cluster patches of the images, which Python names by path |
| Add image to tracks | `add_camera_image_to_tracks` (`camera_image`) | `ER.add_image_to_tracks(image, images, *, …)` | The tool's documented call names the image only; the settings are varied in the binding ([gui/edits/add-image-to-tracks.md](../gui/edits/add-image-to-tracks.md)) |
| Bundle adjust | `bundle_adjust` (`release_focal`, `release_distortion`, `cameras`, `image_prior`, `decision_steps`, `free_points_cross`, …) | `ER.bundle_adjust(*, opt_f, opt_distortion, releases, image_prior, passes, free_points_cross, …)` | The release flags have different names on the two surfaces |
| Switch camera model | `switch_camera_model`, direct or with `proposal: true` | `ER.switch_camera_model(camera_model, *, cameras, coeff_count, theta_fit_deg, spline_domain_deg)` | The proposal form also retriangulates the camera's tracks, which Python cannot do in one call (next row) |
| Retriangulate | `retriangulate_point`, `retriangulate_all_points` | none for a reconstruction; `sfmtool.reconstruction.triangulate_points` takes arrays | Core's `retriangulate_points` is not bound; `retriangulate_point` takes an index or a point ID and has to accept a point reference |
| Refit all points | `refit_all_points` | `sfmtool.bench.refit_points(recon, images, *, …)` | The tool's documented call names the reconstruction only; the binding takes the fit's settings |
| Refine all normals | `refine_all_normals` (`normal`) | `sfmtool.ops.run("refine_all_normals", edited, params)` | Both take the step and its settings as the same `normal` value; Python also takes `point_indexes` |
| Fill surface gaps | `fill_surface_gaps` (the eleven settings) | `sfmtool.ops.run("fill_surface_gaps", edited, params)`, with the same settings | The tool's report is read with `get_fill_surface_gaps_report`, and Python returns the op's values |
| Expand all track views | `expand_all_track_views` (`geometry`) | `sfmtool.ops.run("expand_all_track_views", edited, params)` | Both take the op's params, the tool as arguments beside the label and Python as the dict `params`; Python returns the op's values, which the tool gives in its report sentence |
| Prune covered observations | `prune_covered_observations` (`footprint_fraction`, `ratio`, `min_fine_radius_px`, `min_observations`) | `sfmtool.ops.run("prune_covered_observations", edited, params)`, with the same settings | None |
| Build patch cover | `build_patch_cover` (the nine settings) | `sfmtool.ops.run("build_patch_cover", edited, params)`, with the same settings | The tool gives the starts as a count, and Python returns the list of them in the op's values |
| Convert to embedded patches | `convert_to_embedded_patches` | `SR.to_embedded_patches(…)` | The tool's documented call names the reconstruction only |
| Bake transform | `bake_reconstruction_transform` | `SR.apply_transform(…)` | The tool bakes the node's display transform and takes no transform; the record has to state the transform, and the bench's patch frames move with it |
| Scale to median measurement | `scale_reconstruction_to_median_measurement` | `SR.distance_measurement_scale(…)`, then a transform and the unit | No one Python call |
| Commit a bench track | `commit_bench_track` | `sfmtool.bench.commit(edited, track)` | none for the commit; the track it commits is the result of the bench steps before it (below) |
| Create Track Here | `create_track_at_pixel` (`camera_image`, `pixel`) | `sfmtool.bench.build_track_at_pixel(…)`, then `commit` | Two Python calls for one tool; the tool reads the node's index files |
| Find Nearby Tracks | `find_nearby_tracks` (`camera_image`, `pixel`, `commit`, `label`) | `sfmtool.bench.find_nearby_tracks(…)`, then `commit` for each new track | Several Python calls for one tool |
| Commit a measurement | `commit_bench_annotation` | `sfmtool.bench.commit_measurement(edited, measurement, origin_row)` | The tool follows the item's origin to its row; Python takes the row from the caller as `origin_row`, and has to accept a measurement reference there ([How a record refers to a measurement](#how-a-record-refers-to-a-measurement)) |
| Bench steps on a track | the bench family: `create_bench_track`, `add_bench_track_observation`, `translate_bench_patch`, `tilt_bench_patch`, `set_bench_observation_verdict`, `fit_bench_track`, `fit_bench_track_normal`, … | `sfmtool.bench`: `create_track`, `add_observation`, `translate_patch`, `tilt_patch`, `set_verdict`, `fit`, `grown_plane_normal`, … | `resize_bench_shape` and `spin_bench_shape` have no Python step of their own name; the bench list has `shape_observation`. `create_bench_track` and `create_bench_tracks` name points by index and have to accept point references. The viewer evaluates a track after every step with no call ([Bench steps](#bench-steps-and-the-live-evaluation)) |
| Bench steps on a measurement | `create_bench_distance`, `put_annotation_on_bench`, `set_bench_annotation_label`, `set_bench_stated_distance`, `set_bench_distance_endpoint` | `sfmtool.bench`: `start_measurement`, `put_measurement`, `set_measurement_label`, `set_stated_distance`, `set_measurement_endpoint` | With Auto-Commit ticked the viewer commits in the same version; Python commits with a second call. `put_annotation_on_bench` and `put_measurement` name the stored row by index and have to accept a measurement reference; the other steps name the bench item by its label |
| Reframe (set or reset the display transform, `Align to…`) | `set_reconstruction_transform`, `set_reconstruction_transform_from_patch` | none; the transform is the viewer's | `Align to…` has no MCP tool and reads a second reconstruction |
| Undo, redo, jump to a version | `undo`, `redo`, `jump_to_version` | none; Python has no history | [Cursor moves](#cursor-moves) |
| Save | `save_reconstruction` | `SR.save(…)` | A viewer save that materialises pending point edits stamps `operation`, `tool` and `tool_version` on the value before it hashes it ([Verifying a replay](#proposal-verifying-a-replay)) |

Four kinds of gap follow from the table, and decisions 2 and 7 mean the
proposal has to close each one:

- **Point arguments.** Every call that names a point takes an index today: the
  MCP tools a bare index or a point ID, the Python calls an index. Decision 7
  makes each of them accept a point reference and resolve it
  ([How a record refers to a point](#how-a-record-refers-to-a-point)).
- **A missing call.** Retriangulation has no Python call on a reconstruction,
  `Align to…` has no MCP tool, and deleting one measurement, deleting an image
  with its bench and measurements, and scaling to the median measurement have
  no single Python call.
- **Different parameters.** Several tools are documented with no settings and
  run with the viewer's defaults, while the Python call takes them as keywords
  with defaults of its own. A record has to state every setting the edit ran
  with, the defaults included, so that a replay with a later version of either
  surface does not run with defaults that have changed since. That in turn
  needs every tool to accept the settings its Python call accepts, under the
  same names.
- **Implicit inputs.** Some edits read files that are not the reconstruction:
  the photographs, the `.sift` files, and the index files beside the node
  ([GLOSSARY.md](../GLOSSARY.md) § "Files beside a reconstruction"). A tool
  reads the ones the node has open; a Python call is given them. A record has
  to say which files the edit read
  ([Open questions](#open-questions)).

The step's point map is not among the gaps. Most Python edit calls return
none, and no MCP tool does, but by decision 3 a recording holds no map and a
replay compares none, so this proposal asks neither surface for one.

### Bench steps and the live evaluation

A bench step is a version, so each one is an edit of the recording. The value
a commit writes depends on the steps before it.

The viewer keeps every bench track evaluated with no step asking for it: an
evaluation runs as a quiet task after each change to the track and pushes no
version ([gui/bench.md](../gui/bench.md) § "Live evaluation"). An unpinned
observation's verdict is set by the thresholds on every evaluation
([GLOSSARY.md](../GLOSSARY.md), **keep**, **pin**), and a commit writes the
observations whose verdict is `in`. In Python `evaluate` is a call the caller
makes. So a replay has to know where the viewer evaluated. Two ways to give it
that: the recording writes a record for each evaluation that landed before the
next step, or the replay follows a fixed rule (evaluate after every bench step,
before the next). Which one reproduces the viewer is an open question, because
a step can start before the evaluation of the step before it has landed.

### Cursor moves

Undo, redo and a jump move the cursor and make no version. A new edit after an
undo discards the redo tail. The recording keeps every step, as the history's
step list does, and records each cursor move with the serials it went from and
to. An MCP replay repeats the moves. A Python replay has no history, so it
either keeps the earlier values it needs or replays only the steps on the path
from the first version to the last cursor position, which the recorded parents
give. Both replays reach the same final value.

A version serial is minted from a counter shared by every node in the process,
so a replay mints other serials. A record names its step by the recorded
serial, and a replay keeps a table from recorded serials to its own.

## Proposal: one record per edit

One record for each step, in a form that favours neither surface:

| Field | Content | Source today |
|-------|---------|--------------|
| step | The recorded version serial, and the serial of the version it was made from | `History`'s step list |
| operation | A name for the edit, one for each row of the table above | new |
| parameters | Every setting the edit ran with, defaults included, under the names both surfaces take | the `AppState` call's arguments |
| actor | `user`, `mcp` or `viewer` | the Action Log's `Actor` and its wire names |
| time | When the version was made, as RFC 3339 | `Version::at` |
| label | The version's label, the sentence the Edit History panel shows | `Version::label` |
| point references | Not a field of its own: each point the parameters name is written there as a point reference, with its tolerance, and never as an index ([below](#how-a-record-refers-to-a-point)) | new |
| measurement references | Not a field of its own: each stored measurement the parameters name is written there as its ordered pair of endpoints, each an image name and a pixel or marked absent, with the measurement's stored label, and never as a row index ([How a record refers to a measurement](#how-a-record-refers-to-a-measurement)) | the row's `image_indexes`, `endpoints_xy` and `labels` entry, with the image names |
| created points | How many points the step created, and a point reference for each, in creation order ([Points created during the session](#points-created-during-the-session)) | `CreatedPoints`, the value after the step |
| result hash | A hash of the value after the step ([Verifying a replay](#proposal-verifying-a-replay)) | `content_xxh128`, in part |
| report | The numbers the edit reported, such as a bundle adjustment's residual before and after | the edit's report |

The operation name and the parameter names are the shared vocabulary decision 2
asks for. The proposal is that the Python keyword names and the MCP argument
names converge on them, so that a record's parameters can be passed to either
surface as they stand. The MCP wire vocabulary
([gui/mcp-server.md](../gui/mcp-server.md) § "The wire vocabulary") and the
Python names differ today in more than the table shows: the wire says
`camera_image` and accepts a name or an index, and Python says `image` and
takes an index. Which side changes, and whether the record uses a third
spelling, is an open naming question.

By decision 5 a record names an image by its image name. A replay resolves the
name against the image names of the value it holds. A camera has no name
([gui/mcp-server.md](../gui/mcp-server.md) § "Addressing"), so a record names a
camera by its index and, as the numbering-independent description, by the names
of the images taken through it. A bench item is named by its label, which is
unique on its bench.

A record holds no point map (decision 3) and no measurement-row map (decision
17), so a recording holds no index map of any kind. By decision 12 a record
names a stored measurement by its endpoints and not by its row, so no record
holds a row index for a map to translate
([How a record refers to a measurement](#how-a-record-refers-to-a-measurement)).

Three things follow, for someone reading or replaying a recording, from a
record holding no point map:

- **Following a point across steps means resolving again.** A reader who wants
  to know where a point named in one record is after a later step resolves a
  reference to it in that later version, which needs that version's value. A
  viewer that has the session's history loaded can still follow the point
  through its own maps; a recording does not carry them.
- **A replay compares no map.** What a replay checks is in
  [Verifying a replay](#proposal-verifying-a-replay).
- **What a step removed or created is read from its other fields.** The
  parameters name the points an edit acted on, the created-points field lists
  the points it made, and the report holds the counts the edit reported.

## How a record refers to a point

Decisions 6 and 7 fix the outline of this section: a record holds a query, and
the call that receives the query resolves it. The parts below that the
decisions do not force are marked as proposals.

### The two forms

- **The observation form.** An image name and a pixel coordinate in that
  image. It names the point that has an observation in that image whose
  keypoint is at that pixel, within a radius in pixels.
- **The position form.** A position and a radius. It names the point whose
  position is within the radius of the given one. The position is the point's
  homogeneous `xyzw`
  ([The position form is homogeneous](#the-position-form-is-homogeneous)).

A reconstruction stores every point with at least one observation
([formats/sfmr-file-format.md](../formats/sfmr-file-format.md), the
`tracks/observation_counts` constraint), and every observation's pixel in
`tracks/keypoints_xy`, in both feature modes. So every point of a saved file
has an observation form. Two values in memory are exceptions, and a recorder
has to handle each:

- A `sift_files` value read from a version 16 file may lack the keypoint
  column until a save gathers it from the `.sift` files
  ([formats/format-versions.md](../formats/format-versions.md) § "What a
  version change consists of"). Its points have no pixel to write.
- `SfmrReconstruction.subset_by_image_indices` with
  `drop_orphaned_points=False` keeps points with no observation. The viewer's
  own delete-image edit drops them, so this arises only for a value built
  outside the viewer.

For both, the position form is the only one available, or the recording
refuses to start on such a value. Which is open.

### The position form is homogeneous

The maintainer's stated preference, which this draft adopts and lists for
confirmation under [Open questions](#open-questions), is that the position
form always uses the point's homogeneous coordinates. The position is `xyzw`
for every point, finite or at infinity, as the point's row of
`positions_xyzw` holds it, and there is no separate form for a point at
infinity ([STANDARDS.md](../STANDARDS.md#points-at-infinity-are-supported)).

**Normalisation.** `(x, y, z, w)` and `(λx, λy, λz, λw)` are the same point, so
two references to one point compare equal only if the scale is fixed. The
`.sfmr` format permits any scale and recommends a normalised form: a finite
point divided through by its `w`, so `w = 1`, and a point at infinity stored
as a unit-length direction with `w = 0`
([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#w-normalisation)). It tells a
consumer that relies on that form to normalise on read. The proposal is that a
point reference is always written in that form, and that the resolver
normalises both the query and each row it compares it with, so a file written
by other tooling at another scale resolves the same way. The sign of a
`w = 0` direction is not a free scale: the format gives it a meaning, from
each camera centre toward the observed content, so a direction and its
opposite are different points and the resolver does not treat them as equal.
Whether every value `sfmtool` holds in memory is already in the normalised
form has to be checked by the step that builds the resolver.

**What the radius means** is decision 8: the same thing the repository uses to
size a patch's `(u, v)` coordinate system. That is the patch half-extent, and
its definitions are these:

- The `.sfmr` format stores a patch as two half-extent vectors `u` and `v`,
  and "the patch spans `center + s·u + t·v` for `(s, t) ∈ [-1, 1]²`, each
  vector carrying both its in-plane orientation and half-size". The corner
  offset is homogeneous: "with the point's coordinate `(center, w)`, a patch
  corner is `(center + s·u + t·v, w)`, so a patch is well-defined for finite
  and infinity points alike"
  ([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#per-point-patch-frame-optional)).
- For a point at infinity with direction `d`, the same section says "the
  corner `d + s·u + t·v` is again a direction, so the patch is a small
  oriented region of the sphere of directions around `d`", and that "`u` and
  `v` are tangent to the unit sphere (`⊥ d`) — carrying only the in-plane
  rotation and the angular half-sizes".
- The format names one number for a frame's size: "`e`, the **half-extent**,
  is the square root of the area the half-vectors span; for a square frame,
  `u ⊥ v` and `|u| = |v|`, it is `|u|`"
  ([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#patch-surface-optional-version-18)).
- Core's `OrientedPatch` holds the same frame as a centre, unit `u_axis` and
  `v_axis`, `w`, and `half_extent`, documented as "scene units (or angular at
  infinity), along (u, v)"; `OrientedPatch::from_infinity_direction` builds
  "the tangent-sphere frame for a **point at infinity** (`w = 0`)"
  ([core/patch/patch-cloud.md](../core/patch/patch-cloud.md),
  [patch/cloud.rs](../../crates/sfmtool-core/src/patch/cloud.rs)).
  `PatchExtent` is the policy that chooses "each patch's world-space
  half-size", and the patch cloud spec says of a point at infinity that "its
  patch extent is an **angle** (the tangent-vector magnitude of a frame
  tangent to the unit sphere)".

**What a reference matches** is decisions 9 and 10: a ball of radius `r`, of
the reference's own kind of point. A reference carries no normal and no
in-plane rotation, and a ball needs neither. Both the query and the row it is
compared with are in the normalised form above.

- **A finite point** (`w = 1`, position `p = (x, y, z)`). `r` is a length in
  the reconstruction's world-space unit, the scene's own unit where the file
  names none ([GLOSSARY.md](../GLOSSARY.md), **world-space unit**). The
  reference matches a finite point at position `q` when the Euclidean distance
  `|q − p|` is at most `r`. It matches no point at infinity.
- **A point at infinity** (`w = 0`, unit direction `d = (x, y, z)`). `r` is the
  magnitude of a half-vector tangent to the unit sphere at `d`, the format's
  angular half-size, which has no length unit and does not change when the
  reconstruction is scaled. The reference matches a point at infinity with
  unit direction `d'` when `d' · d > 0` and the offset that carries `d` to the
  direction of `d'` in the tangent plane at `d`, `d' / (d' · d) − d`, has
  magnitude at most `r`. That magnitude is the tangent of the angle between
  `d` and `d'`, so the region is the cone of directions within `atan r` of
  `d`, which is `r` radians to first order for the small sizes a patch has. A
  direction at a right angle to `d` or beyond it never matches. The reference
  matches no finite point.

The rule for a finite point is decision 9 as stated. The rule for a point at
infinity is this draft's reading of decision 9 together with decision 8. The
format says a patch corner at infinity is the direction `d + s·u + t·v` with
`u` and `v` tangent to the unit sphere, so a radius in that convention is the
magnitude of an offset in the tangent plane at `d`, and the ball is the set of
directions whose offset is at most `r`. Neither the format nor the decision
states that rule for matching directions. The other readings are the angle
between `d` and `d'` being at most `r` radians, and the chord `|d' − d|` being
at most `r`; the three agree to first order for small `r`. Which one the
resolver uses is listed for confirmation under
[Open questions](#open-questions).

**Radius 0** matches exactly that position: a finite point whose normalised
coordinates equal the reference's, or a point at infinity whose unit direction
equals the reference's, compared as the stored `float64` values. For that to
hold, the proposed resolver's normalisation has to leave a row that is
already normalised unchanged, which is a requirement on code that does not
exist yet. By decision 11 radius 0 is what a recorder writes for a point with
no patch frame: a file without the frame columns, or a row whose `u` is zero
([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#per-point-patch-frame-optional)).
Such a reference resolves in a replay only while the point's stored position
is bit for bit what it was when the reference was written. After any step
that moves the point, or in a replay whose earlier steps did not reproduce
its position exactly, it matches nothing and the call reports that.

**The radius a recorder writes for a point that has a patch frame** is not
settled by these decisions, which fix what `r` means and not how large it is.
The point's own half-extent, the format's `e`, is one choice, and it is as
large as the patch, so neighbouring points whose patches overlap can fall
inside the ball and the reference then matches several. A fraction of it is
another. This is listed under [Open questions](#open-questions).

**A point that changes between finite and at infinity.** Whether a track is
stored as a finite point or as a bearing is decided by the point-or-bearing
test: it fits both models to the track's rays and stores a bearing where a
depth does not explain the rays better than the noise could
([core/reconstruction/batch-triangulation-api.md](../core/reconstruction/batch-triangulation-api.md)
§ "Point or bearing", and the `likelihood` rule of
[core/reconstruction/triangulation-rules.md](../core/reconstruction/triangulation-rules.md)).
That spec says finite against infinity is a question of resolvability and not
of distance. So the same track can be `w = 1` in one reconstruction and
`w = 0` in another of the same images, and a step of a session can change a
point's representation: a bundle adjustment's storage decision at the end of
its solve ([GLOSSARY.md](../GLOSSARY.md), **storage decision**), and a
retriangulation or a refit, whose reports count the points that crossed to or
from infinity. Outside the viewer,
`SfmrReconstruction::materialize_points_at_infinity` gives every point at
infinity a finite position. By decision 10 a position-form reference written
before such a step does not resolve to that point after it. This is the same
situation as any step that moves points: a
position-form reference is good for the version it was written against. The
observation form is unaffected, which is a reason to write it wherever the
point has a keypoint.

### One point-reference type, one resolver

*Proposal.* There is one point-reference type, accepted wherever a call takes
a point, and one resolver, in `sfmtool-core`, that both surfaces call. The
Python binding and the MCP handler convert their arguments to the type and
call the resolver; neither holds matching logic of its own
([STANDARDS.md](../STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers)).

The viewer already resolves a point argument in one place. `get_point` accepts
what `goto_point::parse_point_query` accepts, a bare index or a
`pt3d_<hash>_<index>` point ID, as a `PointQuery`, and resolves it through
`resolve_point_query` ([gui/mcp-server.md](../gui/mcp-server.md) § "`list_camera_images` / `get_camera_image` / `get_camera_intrinsics` / `get_intrinsic_adjustments` / `get_point`",
[gui/goto-point.md](../gui/goto-point.md) § "Implementation"). That resolver
is the viewer's: it reads the scene's nodes and their version graphs, which a
point ID needs and a core value does not have. The proposal relates the two
this way:

- The two query forms are resolved in core, against one reconstruction value
  (an `EditedReconstruction`, so that pending point edits are seen).
- In the viewer, `PointQuery` gains the two query forms beside `Index` and
  `Qualified`, and `resolve_point_query` passes them to the core resolver for
  the node the call names. A point argument then has four spellings on the
  wire and one place that reads them.
- In Python, a point argument accepts an index or a point reference. A point
  ID stays a viewer form, since resolving one needs a version graph.

**The index and the point ID stay accepted as arguments.** Decision 6 is about
what a recording stores. A caller that is not replaying a recording, such as an
agent that has just read an index from `get_point` or a script that computed a
mask, keeps passing indexes. The existing point ID does not meet decision 6:
`pt3d_{hash}_{index}` names a point by the content hash of a base and the
point's row there ([gui/goto-point.md](../gui/goto-point.md) § "The ID forms
and the version graph"), so it holds an index, it resolves only where a loaded
node has held content with that hash, and it stops resolving once a replay's
values differ from the recorded ones by one bit.

A stored measurement's endpoint is also an image and a pixel, but it is
resolved by another rule: `resolve_measurement_endpoint` finds the observation
whose patch square holds the pixel
([core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)).
A point reference names the observation whose keypoint is at the pixel. The
two are kept apart, and a measurement endpoint in a record stays an image name
and a pixel with the measurement's own meaning. A pair of such endpoints is
also how a record names a stored measurement
([How a record refers to a measurement](#how-a-record-refers-to-a-measurement)).

### Resolution is all or nothing

*Proposal.* A call resolves every reference it was given before it changes
anything. When any reference matches no point, or more than one, the call
applies nothing and reports each failed reference with its position in the
argument and the reason: the image name is not in the reconstruction, no
observation in that image is within the radius, several are (with how many
and the nearest two distances), no position is within the radius, or several
are. This is the rule `delete_points` already follows for indexes: every index
is checked before any point is deleted
([gui/document-model.md](../gui/document-model.md) § "Two kinds of edit").

Bad input is an error value, never a panic
([STANDARDS.md](../STANDARDS.md#caller-input-never-panics)): a radius that is
negative or not finite, a pixel or a position that is not finite, parallel
arrays of different lengths, and an unknown image name each return an error
that the binding raises as `ValueError` and the MCP handler answers as a tool
error.

Two references in one call that resolve to the same point count once, as an
index named twice does in `delete_points` today.

### The resolver as a call of its own

*Proposal.* The resolver is also available without an edit: a Python function
and an MCP tool that take a list of point references and answer, for each one,
the index it resolves to in the given reconstruction, or why it does not. It
changes nothing. A caller uses it to see what an edit would act on before
making it. Run over the references of a recording against another
reconstruction of the same images, the same answer says which recorded edits
can be applied there and which cannot.

For a reconstruction with many points the resolver needs an index over the
observations of each image and one over the positions, built once per value
and not per call. `sfmtool-core` has a k-d tree over 3D points
([core/spatial/point-cloud-index.md](../core/spatial/point-cloud-index.md)).
Whether the per-image lookup is a k-d tree over keypoints or a grid, where the
indexes are cached, and how a point edit updates them are for the step that
builds the resolver.

### The argument for many points

A stroke of the eraser brush can delete thousands of points
([gui/edits/eraser-brush.md](../gui/edits/eraser-brush.md)), so the shape of a
many-point argument matters. Two shapes, with their consequences:

- **Parallel arrays.** In Python, the observation form is a list of image
  names with an `(N, 2)` array of pixels, and the position form an `(N, 4)`
  `xyzw` array, each with one radius for the call or an `(N,)` array of radii.
  This matches how the bindings already pass per-point data: the getters
  return `keypoints_xy` as `(M, 2)` `float32`, `positions_xyzw` as `(N, 4)`,
  and `track_image_indexes` and `track_point_indexes` as index columns
  ([python-bindings.md](../python-bindings.md) § "Reconstruction array
  getters"), and those arrays are read-only, so a caller that builds
  references from them indexes or copies and does not write into them.
  `image_names` builds a new list on each read, so a caller reads it once
  outside a loop. Arrays cannot mix the two forms in one argument, so a call
  takes two groups, one for each form, and either may be empty.
- **A list of objects.** Each reference is one object naming its form:
  `{"camera_image": "images/IMG_0042.jpg", "pixel": [412.5, 230.0]}` or
  `{"position_xyzw": [1.2, 0.4, 3.1, 1.0], "radius": 0.01}`. The forms mix
  freely and each can carry its own radius. JSON has no arrays of typed
  numbers, so on the wire this is the natural shape, and it repeats the image
  name for every point: a 5,000-point stroke in one image repeats one string
  5,000 times.

This draft proposes the list of objects for MCP, with a grouped variant that
names an image once and lists its pixels, and parallel arrays for Python, with
the record stored in the grouped form. Whether Python also accepts the list of
dicts, so that a record's parameters pass to either surface as they stand
([One record per edit](#proposal-one-record-per-edit)), is open: accepting
only arrays means a Python replay converts each record's references, which is
a reshaping and not a lookup, so decision 7 holds either way.

The MCP surface is not a data channel
([gui/mcp-server.md](../gui/mcp-server.md) § "Non-goals"). A point-reference
argument of thousands of entries is an input and not a returned array, but the
resolver tool's answer for the same list is thousands of rows, so it needs the
paging or the size limit `find_points` has.

### Tolerances

By decision 6 the position form carries a radius, and this draft proposes that
the observation form carries one too. The tolerance is part of the reference
and so part of every call that takes one, whoever makes the call. By decision
15 everything said here of the observation form's pixel radius holds for a
present endpoint of a measurement reference too: it is one rule with one
default. What the radii are, and their defaults, is open:

- **The observation form's radius is in pixels of the named image.** A
  recorder writes the keypoint the observation had in the version the edit
  was applied to. In a replay whose earlier steps reproduced that version bit
  for bit the keypoint is equal, so the radius can be zero. Zero makes any
  difference in a solver step before it a failure to resolve, so a small
  radius, well under the spacing between keypoints, is the alternative. In a
  transfer to another reconstruction of the same images the keypoints were
  detected or refined separately, and the radius has to be of the order of
  that difference, which is open and may need measuring.
- **Keypoints move during a session.** A refit moves each point's keypoints to
  where the photographs place them
  ([core/bench/refit-points.md](../core/bench/refit-points.md)), and a bench
  fit moves one track's. A reference is written against the version its edit
  was applied to, so in a replay this is no difference. It matters to a reader
  who resolves a reference against a version other than the one it was
  written for.
- **The position form's radius is a patch half-extent, and its region a
  ball** (decisions 8 and 9,
  [The position form is homogeneous](#the-position-form-is-homogeneous)): a
  length in the world-space unit for a finite point, and an angular half-size
  for a point at infinity. A point with no patch frame is recorded with
  radius 0 (decision 11), which matches only the exact stored position. A
  scale to the median measurement changes what a finite reference's `r`
  covers and leaves a `w = 0` reference's alone. A bundle adjustment moves
  every point, and a bake or a
  scale to the median measurement moves, rotates or scales all of them at
  once, so a position is only comparable with the version it was read from.
  In a replay that is the version the call resolves against. In a transfer the
  two reconstructions have to be aligned and brought to one scale first, and
  the radius is then a judgement about how well they agree.
- **The radius is stored with the reference or supplied by the caller.** A
  recorder can write the radius an exact replay needs, and a transfer then
  overrides it for the whole recording. Or a record stores no radius for the
  observation form and each call states one. The first keeps a record's
  parameters complete; the second keeps a recording from stating a tolerance
  that is wrong for most of its uses.
- **Several points can match.** Two points can have observations within the
  radius of one pixel. By the all-or-nothing rule the call fails and
  says so. Whether a caller may ask for the nearest match in place of a
  failure is open, and for a replay this draft proposes that it may not.

### Which form a recorder writes

Open, with the consequences of each choice:

- **Which form.** The observation form does not change under a bundle
  adjustment, a bake or a scale, and it is the form another reconstruction of
  the same images can match without being aligned. The position form does not
  depend on any one image staying in the reconstruction, and it is the only
  form for a point with no pixel (above). This draft proposes the observation
  form wherever the point has a keypoint. Writing both forms for every point
  gives a reader a second way to find the point, and then the resolver needs a
  rule for a reference whose two forms disagree.
- **Which observation.** A point has one observation for each image that sees
  it. Candidates: the point's reference observation where it stores one
  (`tracks/reference_observations`), else the first in image order; or the
  observation in the image the person was looking through when the edit was
  made, which says more about the session and is not always defined.
- **How many observations.** One observation resolves the point in a replay. A
  reference that carries several survives the deletion of an image in a
  transfer, and lets a resolver require that they agree on one point, which
  catches a wrong match. It also multiplies the size of a 5,000-point record,
  and needs a rule for references whose observations resolve to different
  points: fail, or take the majority.

## How a record refers to a measurement

Decision 12: a record refers to a stored distance measurement by its two
endpoints, each given as an image name and a pixel coordinate in that image.
Decisions 13 to 16 fix the reference's form:

- **Each endpoint is present or absent** (decision 13). A present endpoint
  holds its image name and pixel coordinate. An absent one is marked as
  absent, which is what the format's `0xFFFFFFFF` and `NaN` sentinels state
  for a stored row.
- **The endpoints are ordered** (decision 14): the first is the format's
  endpoint `0`, the viewer's A, and the second its endpoint `1`, B. A
  reference whose first endpoint is a row's endpoint `1` and whose second is
  its endpoint `0` does not match that row.
- **A present endpoint is the observation form of a point reference**
  (decision 15): the same fields, the same tolerance rule and defaults, and
  the same resolver code for comparing an image name and a pixel with a
  stored one ([Tolerances](#tolerances)). What differs is what is searched:
  a point reference is compared with the keypoints of the observations in
  that image, and an endpoint with the stored endpoints of the measurements.
- **The reference carries the measurement's stored label** (decision 16), the
  row's entry in `labels`, and the label takes part in the match. A
  measurement on the bench has two labels, and this is the measurement's own
  (`measurement 1`, or what `set_measurement_label` gave it), not the bench
  item's label (`distance #2`, `distance from IMG_0042@142,198`)
  ([core/bench/editable-measurement.md](../core/bench/editable-measurement.md)
  § "Starting a measurement").

A reference matches a stored row when the label is equal, each endpoint the
reference marks absent is absent in the row, and each endpoint it holds
matches the row's endpoint in the same place, by the observation form's rule.

Decision 7 is about point references. Decision 18 makes the read and
selection calls for a measurement accept a measurement reference, and this
draft applies the same to the edit calls, as decision 2 and the principle
under [One shape for every call](#one-shape-for-every-call) ask: the Python
bindings and the MCP handlers translate the reference to the measurement's
row, all or nothing, and whoever replays a recording does no lookup of their
own.

### What a stored measurement holds

The `.sfmr` format stores distance measurements under `annotations/distance/`,
one row for each
([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#10-annotations-optional-version-17)).
A row holds:

- `image_indexes`, shape `(N, 2)`: "the indexes into `images/` of the images in
  which endpoint `0` and endpoint `1` are observed, or `0xFFFFFFFF`" for an
  absent endpoint. Both endpoints may lie in the same image, and both may be
  absent.
- `endpoints_xy`, shape `(N, 2, 2)`, `float32`: the `(x, y)` pixel coordinates
  of endpoint `0` and endpoint `1`, in the keypoint convention, with `NaN` for
  both coordinates of an absent endpoint.
- `distances`, `float32`: the stated length, or `NaN` for a measurement that
  states none.
- `units`: the unit's code, required on every row.
- `labels`: a string, required on every row and not empty.

The format says why an endpoint is a pixel and not a point: "a measurement may
reference 3D points that have no clear definition in the reconstruction yet".
Its 3D position is read from the reconstruction each time, by
`resolve_measurement_endpoint`
([core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)).
So a measurement's endpoints are already in the form decision 12 names, except
that the file holds an image index where a record holds the image name
(decision 5).

A stored measurement has no identifier besides its row. The viewer and the
wire name it by `annotation_kind`, `distance`, and `annotation_index`
([gui/mcp-server.md](../gui/mcp-server.md) § "`list_annotations` /
`get_annotation`"), and two edits renumber the rows: deleting a measurement,
and deleting an image, which drops the measurements with an endpoint in it
that no other image sees
([gui/bench.md](../gui/bench.md) § "Measurement items").

### Which calls take a measurement reference

The calls that name a stored measurement by its row today, and so take a
measurement reference under that proposal:

- `delete_annotation` (`annotation_kind`, `annotation_index`), which has no single Python call
  ([the edit table](#the-edits-and-the-calls-each-surface-has-for-them)).
- `put_annotation_on_bench` (`annotation_kind`, `annotation_index`) and
  Python's `sfmtool.bench.put_measurement(bench, edited, kind, index, *,
  version=0)`.
- The commit of a measurement item that has an origin. Over MCP,
  `commit_bench_annotation` names the item, and the viewer follows the item's
  origin to a row through the history's measurement maps
  ([gui/bench.md](../gui/bench.md) § "Measurement items"). In Python,
  `sfmtool.bench.commit_measurement(edited, measurement, origin_row=None)`
  takes the row from the caller. A recording holds no map (decision 17) for a
  Python replay to follow the origin with, so this draft proposes that the
  record of such a commit holds a measurement reference to the row it
  replaces, written from that row as it stood before the commit, and that the
  Python call accepts the reference where it takes `origin_row` today.
- The reads and the selection, `get_annotation` and `select_annotation`,
  which by decision 18 accept a measurement reference.

**The label when it changes.** A reference written at a step holds the label
the row had at that step, as it holds the pixels the endpoints had then. A
step that sets a measurement's label therefore has two labels in its record:
the old one inside the reference that finds the row, and the new one as the
step's own parameter. With Auto-Commit ticked, `set_bench_annotation_label`
commits in the same version, and the reference to the row that commit
replaces holds the label from before the step. The same holds for a step that
moves an endpoint: the reference holds the endpoint's old pixel, and the
parameter the new one.

The steps on a measurement item (`set_bench_annotation_label`,
`set_bench_stated_distance`, `set_bench_distance_endpoint`, and in
Python `set_measurement_label`, `set_stated_distance` and
`set_measurement_endpoint`) name the item on the bench, not a stored row. A
bench item has an identity of its own: an `ItemId`, and a label that is unique
on its bench, which is how the wire's `item` argument and Python's
`Bench.measurement(label)` name it. A record of such a step names the item by
its label, as a record of a track step does, and needs no measurement
reference.

The row index stays accepted as an argument for a caller that is not
replaying a recording, as the point index does.

### A measurement created during the session

A measurement is made one endpoint at a time. `start_measurement` (the wire's
`create_bench_distance`) puts an item on the bench with endpoint A at an
image and a pixel and nothing else, and its label is minted from where it
starts (`distance from IMG_0042@142,198`). Endpoint B, the label and the
stated distance are later steps on that item
([gui/bench.md](../gui/bench.md) § "Measurement items").

- With Annotation View's Auto-Commit clear, the measurement is only a bench
  item until its commit. Every step before the commit names the item by its
  label, and the commit of an item with no origin appends a row. No step
  refers to a stored row, so no measurement reference is needed.
- With Auto-Commit ticked, as it is at launch, each step is committed in the
  same version. The first version appends a row that holds endpoint A alone,
  and the next step's commit replaces that row. The record of the second step
  names the item by its bench label, and its commit half has to name the row
  it replaces. That row has endpoint A alone. By decision 13 the reference
  holds endpoint A, marks endpoint B absent, and holds the row's label, so
  the row can be named. A Python replay of that step also needs the record of
  the commit to hold that reference, which is still this draft's proposal
  ([No measurement-row map](#no-measurement-row-map)). This is the usual way
  a measurement is made in the viewer.

### No measurement-row map

By decision 17 a recording holds no measurement-row map. No record holds a
row index, so no record needs a map to translate one.

The viewer uses that map for one thing across steps: following a bench item's
origin to the row its commit replaces. A Python replay has no history and no
map, and `commit_measurement` takes the row from its caller. So the proposal
above is still needed, and it is still a proposal: the record of a commit
that replaces a row holds a measurement reference to that row, written from
the row as it stood before the commit, and the Python call accepts it where
it takes `origin_row` today. The decision does not state this; it follows
from decisions 2 and 17 together, and the alternative is that a Python replay
keeps its own account of which row each bench item came from.

### What the decisions leave open

- **Two stored measurements whose ordered endpoints and labels are all
  equal.** The format requires every row to have a label
  ([../formats/sfmr-file-format.md § Labels](../formats/sfmr-file-format.md#labels))
  and does not require labels to be unique. A new measurement's own label is
  minted to differ from every stored and bench measurement's
  (`default_measurement_label`), but `set_measurement_label` accepts any text
  that follows the format's rule, and
  [gui/annotation-view.md](../gui/annotation-view.md) § "Auto-Commit" says
  of *Duplicate* that "the copy has no origin, so its commit would store the
  same measurement twice". The bench's rule that item labels are unique on a
  bench is about the bench label, not the stored one. So such rows can exist,
  and a reference to either is ambiguous: the call applies nothing and
  reports the reference and the rows it matched. Whether the edits should
  prevent such rows, or a reference needs something more to tell them apart,
  is open.
- **A reference with both endpoints absent.** It matches on the label alone,
  among the rows whose endpoints are both absent. Two such rows with one
  label are ambiguous in the same way. A measurement started in the viewer
  has endpoint A, but the format allows a row with neither endpoint, so a
  file can hold one.
- **How the label is compared.** A label is stored as given, without
  trimming. Whether the match is exact equality of the strings is open; this
  draft assumes it is.
- **The pixel radius and its default.** One question now covers the
  observation form of a point reference and the endpoints of a measurement
  reference (decision 15), and it is still open ([Tolerances](#tolerances)).
  A stored endpoint is a `float32` pair that an edit set from its parameters,
  and the format's entries for the section hold no value a solver computes,
  so whatever radius is chosen, a replay's endpoints equal the recorded ones.

## One shape for every call

Asked whether the read and selection calls for a measurement should accept a
reference, the maintainer answered "Yes, let's make the APIs consistent and
logical" (decision 18). This draft applies that sentence as a principle of
the whole proposal: every call that names a point or a measurement, on either
surface, accepts the reference forms, reads and selections included, with the
same argument shape and the same names across the calls and across the two
surfaces.

What that settles for this draft, as its application of the principle and to
be confirmed, not as numbered decisions:

- **The point reads and selections accept a point reference**: `get_point`,
  `select_point`, `get_point_reference_pixel`, and the forms of `set_view`
  and `set_image_detail_view` that name a point, beside the edits
  (`delete_point`, `delete_points`, `retriangulate_point`,
  `create_bench_track`, `create_bench_tracks`). In Python the same holds for
  the calls that take a point index, `EditedReconstruction.point` among them.
- **The edit calls that name a stored measurement accept a measurement
  reference**, as the read and selection calls do by decision 18.
- **An argument that names a point has one shape wherever it appears**, and
  so has one that names a measurement. A caller who has written a reference
  for one call can pass it to any other.

The concrete shape and the key names stay proposals. This draft's
placeholders are `camera_image`, `pixel`, `position_xyzw` and `radius` for a
point reference, and for a measurement reference two endpoints, each a
point-reference observation form or a marker for absent, and `label`. The
viewer already has a `PointRef` type, a node and a point index, so that name
is taken ([Open questions](#open-questions)).

**Calls that name other things.** The principle as given is about points and
measurements. The edit table's calls also name other targets, and this is
what each names them by today, listed so the extent is visible. This draft
proposes no change to them beyond what it already says elsewhere.

| Target | Named today by | Calls in the edit table |
|--------|----------------|-------------------------|
| A reconstruction | its label on the wire; the value itself in Python | every tool (`reconstruction_label`) |
| An image | a name or an index on the wire (`camera_image`); an index in Python (`image`, `image_indices`) | `delete_camera_image`, `move_camera_image`, `resect_camera_image`, `add_camera_image_to_tracks`, the bench tools that take a pixel. Decision 5 already has a record name it by image name |
| A camera | its index only (`camera_intrinsics_index`) | `switch_camera_model`, `propose_camera_model`, `bundle_adjust`'s `cameras`. This draft has a record name it by index with the names of its images beside it ([One record per edit](#proposal-one-record-per-edit)) |
| A bench item | its bench label (`item`, `track`), or no name for the focused item | the bench family |
| An observation of a bench track | its position in the item (`observation`, `observations`) | `set_bench_observation_verdict`, `pin_bench_observations`, `unpin_bench_observations`, `sight_bench_observation`, `set_bench_track_reference` and the patch tools that take a pixel in one observation |
| A feature of an image | its index in the image's `.sift` file (`feature`) | `create_bench_cluster` |
| A version | its serial (`serial`) | `jump_to_version` |

An observation's position in a bench item changes when an image is deleted
([gui/mcp-server.md](../gui/mcp-server.md) § "The editing family"), and a
serial differs in a replay ([Cursor moves](#cursor-moves)). Whether the
principle reaches these, and what an observation or a camera would be named
by, is open.

## Points created during the session

A point the session created has no index in the starting file. If records
named points by index, such a point would need a name of its own, such as the
step that created it and its ordinal among that step's creations. Under
decision 6 no point is named by an index, and a created point is named like
any other: once the step has run, the point has observations, and a later
record that acts on it holds one of them as an image name and a pixel.

So a later edit needs no step-and-ordinal scheme. Two smaller needs
remain, and this draft proposes meeting them with the record's own fields and
no separate naming scheme:

- **Saying which points a step created.** The record of a creating step lists
  a point reference for each point it created, in creation order, read from
  the value after the step. A reader then knows that a later record's
  reference names a point this step made, without resolving anything. The
  history holds the indexes for this today: a commit of a bench track that
  came off no point stores a `CreatedPoints`
  ([gui/edit-history.md](../gui/edit-history.md) § "The version graph").
- **Checking a replay's creations.** A replay resolves each listed reference
  in its own value after the step. A reference that does not resolve means
  the replay created a different point.

A point ID for a created point, the edit's content hash with the point's place
among the edit's creations, is not used in a record, for the reason given
above for point IDs in general: `point_edit_hash` covers the base's content
hash ([core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md)
§ "Hashes"), so it changes when a replay's base differs by one bit.

A point created and then acted on within one version has no value in which to
resolve a reference between the two. *Find Nearby Tracks* commits several new
points in one version, and a Python replay commits them one call at a time, so
whether both surfaces create them in the same order still has to be checked
for each such edit.

## Proposal: verifying a replay

A replay should be able to confirm, step by step, that it holds the value the
session held.

**What detects a replay that has diverged.** A record holds no index, so there
is no check of an index against a description, and by decision 3 it holds no
map to compare. Three things take their place, the first of which follows
from decisions 6 and 7 and the rest of which are proposed:

- **A reference that does not resolve.** A step whose point reference matches
  no point, or several, applies nothing and reports it
  ([Resolution is all or nothing](#resolution-is-all-or-nothing)). The replay
  stops at that step and names the reference. This catches a missing or moved
  point. It does not catch a reference that resolves to one point which is not
  the recorded one, which a radius larger than the keypoint spacing allows.
- **The step's created points.** Each reference the record lists for a created
  point resolves in the replay's value after the step.
- **The result check below**, a hash or a summary of the value after the step.

**What exists.** A reconstruction's content hash is `content_xxh128`: an XXH128
digest over the section hashes for the metadata, the cameras, the rigs and
frames where present, the images, the points, the tracks and the measurements
where present. It leaves out the `derived/` section and the write time
([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#2-content-hash-content_hashjsonzst)).
`SfmrReconstruction::content_xxh128` computes it from a value without writing a
file, at the cost of one serialisation of the value and one hash pass, which
the patch bitmaps dominate; the spec calls that affordable on an event and not
on a frame ([core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md)
§ "Hashes"). Python reads it as `SR.content_xxh128` and
`ER.base_content_hash()`. `get_scene` reports, as `content_hash`, the eight
digits the version's point IDs are minted from: the base's hash, or the edit's
own hash for a version whose edit created points
([gui/mcp-server.md](../gui/mcp-server.md) § "Addressing").

**The proposal** is a hash recorded after each step, which a replay computes
for its own value and compares. Four things about `content_xxh128` make it the
wrong hash to compare as it stands, and each needs a decision:

- **It covers the base, not the pending point edits.** A point edit leaves the
  base and its hash where they were. Hashing the value after a point edit
  means materialising it first. A cheaper hash of the edit alone, in the
  manner of `point_edit_hash`, would cover the step without serialising a
  million points for one deletion.
- **It covers the metadata.** A save in the viewer that materialises pending
  point edits stamps `operation`, `tool` `sfm-explorer` and the viewer's
  `tool_version` on the value before hashing it
  ([gui/saving.md](../gui/saving.md) § "Materialise on save"); a save of a
  value with none writes the metadata it has. A replay by
  another version of the viewer, or by Python, writes other metadata and gets
  another hash for the same points and poses. The recorded workspace path is
  in the metadata too.
- **It covers the thumbnails and the patch bitmaps**, which are most of the
  bytes. A hash over the geometry alone (poses, cameras, positions, tracks,
  keypoints) would be cheaper and would not change with how a bitmap was
  rendered.
- **It is an equality.** One differing bit in one position changes it.

**Solver steps.** The last point matters for the edits that run a solver or
read photographs. What the specs promise today:

- Refit All Points and Refine All Normals give the same output bit for bit for
  any thread count, from the same value and photographs
  ([core/bench/refit-points.md](../core/bench/refit-points.md) and
  [core/bench/refine-normals.md](../core/bench/refine-normals.md),
  § "Parallelism and determinism" in each).
- A resection of the same input gives a bit-identical result, and takes a
  `seed` ([gui/edits/resect-image.md](../gui/edits/resect-image.md) § "Testing").
- The bundle adjustment specs state that a raced solve equals two full solves
  to the bit ([core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)).
  They state nothing about thread counts or machines.
- No spec promises the same bits on two machines. Decoded JPEG pixels can
  differ by one level between x86 and arm64 ([demo-scene.md](demo-scene.md)
  § "Determinism of the JPEG encoder and decoder"), so every edit that reads
  photographs can differ between those machines whatever its own arithmetic
  does. That is the refit, the normal refinement, Add Image to Tracks, the
  bench's fit, searches and evaluation, Create Track Here and Find Nearby
  Tracks.

So a replay on the recording machine's architecture can expect equal hashes for
most steps, and a replay elsewhere cannot. Two ways to handle the steps that
may differ, which can be combined:

- **Compare with a tolerance.** The record stores a summary of the value after
  the step in place of, or beside, a hash: counts of points and observations,
  and per-step statistics such as the median residual. A replay passes when
  its discrete results match (the same points kept, the same observations in
  each track) and its numbers are within a tolerance. This needs a tolerance
  for each kind of number and a rule for when small differences in a solve
  change a discrete result later, such as a point a later prune drops.
- **Store a snapshot after the step.** The record points at a snapshot of the
  value the session held. A replay that does not match can stop, or can resume
  from the snapshot and say that it did. A snapshot after every solver step
  costs storage ([Storage](#storage-and-container)).

Whether the bundle adjustment, and each other edit that runs in parallel, is
bit-identical across thread counts should be measured before the choice is
made, since the answer decides how often a replay on the same machine needs
either.

**What the adopted layout gives.** In the layout this draft adopts for a
recording's directory, a `.sfmr` snapshot follows each records file
([Storage and container](#storage-and-container)). That snapshot is the value
the session held when the records file ended, so a replay of the file has a
stored value to compare with, and a replay that does not match can resume
from it. This supplies the "store a snapshot" option above at the snapshots
the recording takes, and it does not close the open questions:

- It checks a replay at the end of a records file, not after each step. A
  check after each step still needs a hash or a summary in each record.
- The comparison with a snapshot has the same choices: equal
  `content_xxh128`, which the metadata, the bitmaps and one differing bit
  defeat as described above, or a comparison of the geometry within a
  tolerance. The hash also covers the workspace reference, and every `.sfmr`
  of a recording is saved with the reference for its own directory (decision
  20, [The starting file](#the-starting-file)). So a replay's value has a
  snapshot's `content_xxh128` only if it carries the same workspace
  reference, which a replay that saves elsewhere, or does not save, does
  not. A comparison that leaves the metadata out does not depend on where a
  file sits.
- A replay starts from the recording's own starting file, not from the file
  the session opened, which is in general a different file with another hash.
- How closely the snapshots follow the solver steps depends on when a
  snapshot is taken, which is open. With a snapshot only at each save, a
  solver step in the middle of a records file has no stored result of its
  own.

## Proposal: context records

The actions around an edit show what was looked at before it was made. An
agent studying a session needs them to tell why a point was deleted: which
image was open, which track was being inspected, which measurement was read.
The proposal is to record them too, as context records between the edit
records. A replay does not need to reproduce them and may skip them.

They are the Action Log's entries that are not edits
([gui/action-log.md](../gui/action-log.md) § "What gets logged"), by kind:

| Action Log kind | Recorded as context | Why |
|-----------------|---------------------|-----|
| Selection | yes: the reconstruction, image, camera intrinsics, point or measurement selected, each clearing, and focusing or unfocusing a bench item (`Editing X`, `Stopped editing X`) | It is what the next edit was aimed at, and which track or measurement was being inspected |
| View | yes: `Framed …`, `Looking through {name}`, and taking, cancelling or releasing a camera with the Move Camera lock | It says which image the 3D view was looking through |
| Query | yes for an agent's reads of the reconstruction (`get_point`, `get_camera_image`, `find_points`, `get_annotation`, `screenshot`); open for the rest | They are what an agent looked at |
| File | yes: open, save and close, with paths | A save is where a snapshot may be taken |
| Display | open: the Track Table's query and *Filter the 3D view* say which points were visible; a point size slider says little | |
| Failed entries of any kind | yes | A refused edit shows what was tried |
| Scene (other than a reframe or an `Align to…`, which push a version and so are edits), Animation, Layout, Window, Input, Session | open; this draft proposes not recording them | They describe the window, not the reconstruction |

A context record holds the kind, the actor, the time and structured fields
(the image name, the point reference, the item label), not only the entry's
text. The Action Log folds a run of like entries within a second into one
([gui/action-log.md](../gui/action-log.md) § "Coalescing"), so a scrub through
forty images is one entry. Whether the recording keeps the folded form or
every value is open. Continuous navigation (orbit, pan, zoom) and hover are
not logged and would not be recorded.

A selected point in a context record is written as a point reference, as in
an edit record and never as an index, so that "the point that was selected
before the delete" can be found in another reconstruction too. The Action Log
entry itself names the point by its point ID (`Selected point {pt3d_id}`), so
the recorder writes the reference from the selected index and the value at
the cursor, not from the entry's text. A context record is not replayed, so
its reference is resolved only by a reader who asks, through the resolver
call.

## Storage and container

Decision 19, in the maintainer's words: "the recordings should go in a
directory inside the workspace, so the .sfmr files saved there can reference
the images and sift files appropriately". The `.sfmr` files of a recording
are saved in that directory and refer to the workspace's images and `.sift`
files as any `.sfmr` in the workspace does. This draft reads the decision as
one directory for each recording. By decision 20 the starting file is one of
the `.sfmr` files saved there ([The starting file](#the-starting-file)).

### Why a directory inside the workspace

A `.sfmr` file does not hold its photographs or its `.sift` files. It refers
to them through the workspace
([workspace/workspace.md](../workspace/workspace.md) § "Workspace References
in `.sfmr` Files"):

- **The workspace.** The file's metadata records the workspace under a
  `workspace` key, with a `relative_path` from the file's own directory, an
  `absolute_path`, and a copy of the workspace's feature settings. A reader
  resolves the workspace in three steps, each accepted only where the
  directory holds `.sfm-workspace.json`: the relative path joined to the
  file's directory, then the absolute path, then a search upward from the
  file's directory. The function is `resolve_workspace_dir`
  ([formats/archive-io-crate.md](../formats/archive-io-crate.md)).
- **The images.** Every name in `images/names.json.zst` is an image name,
  "relative to the workspace directory, not relative to the `.sfmr` file", so
  an image resolves to `{resolved_workspace}/{image name}`.
- **The `.sift` files**, for a `sift_files` reconstruction. Each is at
  `{workspace}/{image_parent}/{feature_prefix_dir}/{image_basename}.sift`,
  with the `feature_prefix_dir` taken from the file's own metadata.

A `.sfmr` saved anywhere under the workspace root resolves all three by the
existing rules, at any depth. [workspace/workspace.md](../workspace/workspace.md)
§ "Reconstruction Output" says "`.sfmr` reconstruction files can be placed
anywhere within the workspace", and `sfmr/` at the root is "a default
convention, not a requirement". A save measures the relative path from the
directory the file is written to (`SfmrReconstruction::measured_workspace_path`,
[gui/saving.md](../gui/saving.md) § "Materialise on save"), so a file in a
recording's directory records the path up to the root from there. If the
workspace is later moved or copied whole, the relative path still holds, and
if it does not, the upward search finds the root from any directory under
it. So a recording's directory needs nothing new, whatever it is called and
however deep it is.

A `.sfmr` saved outside the workspace cannot be found by the upward search,
so it resolves its images and `.sift` files only while its recorded relative
path or its recorded absolute path still leads to the workspace. The first
stops holding when the file or the workspace is moved without the other, and
the second when the workspace is moved or the file is taken to another
machine. That is the case the decision avoids. It also excludes the two
alternatives this section used to
list: a single container file that can sit anywhere, and a section inside the
saved `.sfmr`, which could not hold the starting file that decision 1 asks
for.

Two things the earlier comparison said about a directory still hold. Every
record can be on disk as soon as it is written, so a viewer that exits
abnormally loses nothing already written. And the starting file and the
snapshots are ordinary `.sfmr` files, which need no new reader.

### A recording needs a workspace

It follows that a reconstruction with no workspace cannot be recorded as the
decision describes.

- **A file whose workspace does not resolve.** The viewer can open one:
  [gui/saving.md](../gui/saving.md) says a file whose workspace directory is
  gone "opens without photographs, as an `embedded_patches` file with
  thumbnails and bitmaps can". Such a node has no workspace to put a
  recording's directory in. Whether recording is refused for it, with a
  sentence saying why, or the person is asked for a workspace, is open.
- **Demo data.** *Load Demo Data* writes the demo scene as a workspace in the
  system temporary directory and opens its `demo.sfmr`, and that directory is
  deleted when the viewer exits ([gui/saving.md](../gui/saving.md) § "The
  commands", [demo-scene.md](demo-scene.md) § "Load Demo Data"). A recording
  of the demo node made inside that workspace is deleted with it. A test can
  use it within one run. A person who wants to keep such a recording needs
  the workspace written somewhere that lasts, which is open.

### The starting file

**The starting file is saved into the recording** (decision 20). In the
maintainer's words: "The starting file is saved into the recording. Note not
copied bit-for-bit, because it needs the correct relative workspace
reference". So the recording holds its own starting `.sfmr`, written by a save
into the recording's directory. It is not a byte-for-byte copy of the file
that was opened, because the saved file has to carry the workspace reference
that is correct for where it now sits.

*Why a copy would be wrong.* A `.sfmr` records its workspace in its metadata,
under the `workspace` key: an `absolute_path`, a `relative_path` from the
file's own directory, and a copy of the workspace's settings. A reader tries
first the "relative path joined to the file's directory"
([formats/archive-io-crate.md](../formats/archive-io-crate.md),
`resolve_workspace_dir`; [workspace/workspace.md](../workspace/workspace.md)
§ "Path Resolution Strategy"). A file opened from `sfmr/` records `..`. The
same bytes in a recording's directory two levels down would point one level
short of the workspace, and would resolve only by the absolute path or the
upward search. A save measures the path from the directory it writes to
(`SfmrReconstruction::measured_workspace_path`,
[gui/saving.md](../gui/saving.md) § "Materialise on save"), which is what the
decision asks for.

*What differs between the opened file and the saved starting file*, and
whether `content_xxh128` covers each:

| What a save changes | When | In `content_xxh128` |
|---------------------|------|---------------------|
| `workspace.relative_path` | whenever the recording's directory is not at the same relative path from the workspace as the opened file's directory | yes: the format says "The `metadata_xxh128` includes the workspace configuration, so changing workspace paths will invalidate the hash" ([formats/sfmr-file-format.md](../formats/sfmr-file-format.md#2-content-hash-content_hashjsonzst)) |
| `operation` `edit`, `tool` `sfm-explorer`, `tool_version` | whenever the viewer's save pushes a version: a save with pending point edits, a save that gathers image readings or keypoints, which [gui/saving.md](../gui/saving.md) § "What a plain save writes" says "folds, stamps and pushes a version even with an empty overlay", and a save with a changed workspace path, which that section says goes through the same `AppState::materialize_for_save` | yes, they are in the metadata |
| Pending point edits folded into the points and tracks | where the value at the cursor has any | yes |
| The format version | where the opened file was below the current version; a writer writes only the current one | yes, per [core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md) § "Hashes", which lists the format version among what a write refreshes in the hashed content |
| Image readings, or a `sift_files` value's inline keypoints, gathered where the value lacks them | a value from a solve or an import, or one read from a version 16 file | yes |
| The write time | every save | no: `written.json.zst` is outside every section hash |
| The `derived/` section | every save recomputes it | no: it is verified and not part of `content_xxh128` |
| Thumbnails and patch bitmaps the open built for display | never written by a plain save | no |
| Thumbnails, patch bitmaps and `workspace.absolute_path` | dropped or emptied only if the starting file is saved as a minimal copy | yes |

So the saved starting file has the same `content_xxh128` as the opened file
only when all of these hold: the recording's directory has the same relative
path to the workspace as the opened file's directory, the opened file is at
the current format version and lacks nothing a save gathers, the value has no
pending point edits, and the save is not a minimal one. With a recording's
directory deeper than the opened file's, which the proposed
`recordings/<name>/` is for a file in `sfmr/`, the relative path differs and
the hash differs. The specs settle that the workspace reference is inside the
hash. A save that only changes the workspace path stamps too:
`materialize_for_save` in
[state/save.rs](../../crates/sfm-explorer/src/state/save.rs) returns early
only where there is nothing to fold, no workspace path to state and nothing to
gather, and otherwise sets `tool_version` before it records the stated path.
So a starting file saved by that code at another relative path differs from
the opened file in its provenance as well as in its workspace reference.

Two things follow from the hash differing:

- **Point IDs.** A `pt3d_{hash}_{index}` minted against the opened file does
  not name the starting file's content. Records hold no point ID, so a replay
  is unaffected; a person who copied an ID before the session finds it does
  not resolve against the recording's starting file opened on its own.
- **The recording should say which file the session started from**, since the
  saved starting file is a different file. As a proposal: the recording
  records the opened file's workspace-relative path and its
  `content_xxh128`. Where that is written, in the first records file or in a
  header of the recording, is open with the other layout questions.

*The save must not change the node.* A viewer save does three things to the
node besides writing a file. A save that folds or changes the workspace path
pushes a version onto the node's history. `History::set_disk_serial` then
names the version that reached the disk, which makes the node read as saved.
And *Save As* sets the node's path to the new file and its label to that
file's stem ([gui/saving.md](../gui/saving.md) § "The commands" and
§ "Materialise on save"). A recording's save into its own directory must do
none of these: the node keeps its path and label, its disk mark and its dirty
marker stay where the person's own saves put them, and no version appears in
the history that the person did not make, since such a version would itself
be a step to record. The viewer has one save that leaves the node alone:
`AppState::save_minimal_copy`, of which
[gui/mcp-server.md](../gui/mcp-server.md) § "`save_reconstruction`" says "the
node is **not** re-pointed and **not** marked clean". It writes a minimal
copy. A save of the whole value that leaves the node alone in the same way,
materialising pending point edits for the file without pushing a version, is
something this proposal has to add.

*Size.* The largest reconstruction measured is 1,354 MB in memory, of which
1,189 MB are thumbnails and patch bitmaps
([gui/document-model.md](../gui/document-model.md) § "The history budget").
Whether the starting file and the snapshots are saved whole or as minimal
copies is open. A minimal copy, as *Save As Minimal* writes
([gui/saving.md](../gui/saving.md) § "Save As Minimal"), drops those two
columns and can be rendered again from the photographs, and the bitmaps a
replay renders can then differ by the one level of pixel difference above.

*What the starting file holds when recording starts mid-session.* If
recording can start on a node that already has edits, the starting file is a
save of the value at the cursor at that moment, pending point edits folded
in, and the opened file's path and hash say less about it. Whether recording
can start then is open
([Turning recording on and off](#turning-recording-on-and-off)), and this
follows from the answer.

### What the decision leaves open

**The directory's names.** The workspace has no mandatory structure beyond its
marker file. Its named directories are conventions: `sfmr/` for
reconstructions, `matches/` and `tvg-matches/` for matches, the feature
directories beside the images, and `.sfm-mipmaps/` at the root for a cache
that can be deleted
([workspace/workspace.md](../workspace/workspace.md) § "Workspace Directory
Layout"). As naming proposals: a `recordings/` directory at the workspace
root, plain like `sfmr/` because a recording is data and not a cache, and one
directory for each recording inside it, named as `sfm solve` names its
outputs in `sfmr/`, a date, a two-digit counter and a label
(`20250115-00-frames_1-50`). Whether a recording may be put elsewhere under
the root, as a `.sfmr` may, is part of the same question.

**The files inside a recording's directory.** The maintainer's stated
preference, which this draft adopts and lists for confirmation under
[Open questions](#open-questions), in the maintainer's words: "The records
file probably one per saved .sfmr snapshot? E.g. save a .sfmr file, a .jsonl
file of edits after it, then another .sfmr file, etc". So a recording's
directory holds a sequence that alternates a `.sfmr` file and a JSON-lines
(`.jsonl`) file. The first `.sfmr` is the starting file, saved there by
decision 20. Each `.jsonl` file
holds the records of the edits made after the `.sfmr` file before it, one
record on each line, and the next `.sfmr` file is the next snapshot.

What follows from that layout:

- **A snapshot is a boundary in the records.** A replay can start from any
  `.sfmr` in the directory and apply only the `.jsonl` file after it. The
  `.sfmr` after a `.jsonl` file is the value the session held when that
  records file ended, so it is the expected result of replaying the file
  ([Verifying a replay](#proposal-verifying-a-replay)).
- **The records are plain text.** A JSON-lines file is read by a person or an
  agent with no tool, and a line can be appended as each edit lands. It is
  not one of the repository's ZIP and zstd archives
  ([formats/archive-container.md](../formats/archive-container.md)), so it
  has no section hashes, and a record that names thousands of points is one
  long line.
- **What the format rules require of it.**
  [formats/format-versions.md](../formats/format-versions.md) opens by
  naming what it covers: "Each of sfmtool's six on-disk formats (`.sfmr`,
  `.matches`, `.sift`, `.camrig`, `.kdf` and `.sfmr-patch.json`) records a
  format version, the five archive formats in their `metadata.json` and the
  patch file in its top-level `version` key", and "It holds for all six
  formats".
  [STANDARDS.md](../STANDARDS.md#every-file-format-has-the-same-io-shape)
  sets its I/O shape for "Every sfmtool on-disk format, one per format
  crate", and lists the same six. As written, neither rule covers a `.jsonl`
  records file, and neither says what a seventh format without a format crate
  would owe. Three other standards do apply whatever it is called. A file the
  viewer or a binding reads is caller input, so a malformed line is an error
  and never a panic
  ([STANDARDS.md](../STANDARDS.md#caller-input-never-panics)). The reader and
  its validation are in Rust, with no Python copy
  ([STANDARDS.md](../STANDARDS.md#logic-lives-in-rust-not-in-python-wrappers)).
  And a recording is read by later releases than the one that wrote it, which
  is the reason format-versions.md gives for a version. The workspace's own
  plain JSON files are the nearest existing case: `.sfm-workspace.json` and
  `.sfm-named-image-lists.json` each carry a `version` field, are read and
  checked in Rust, and are not among the five
  ([workspace/workspace.md](../workspace/workspace.md) § "Versions",
  [workspace/named-image-lists.md](../workspace/named-image-lists.md)). So
  the two standards above require a Rust reader that validates the records
  file, and this draft proposes that the file states a version, as those two
  workspace files do. Whether it is made a sixth format, with the two rules
  above
  extended to name it and to say where its reader lives, or is specified as
  a versioned workspace file like those two, is for the maintainer.
- **How the files are named.** The order has to be unambiguous and readable
  in a directory listing. As a naming proposal: a zero-padded sequence
  number that counts snapshots, with the records file sharing the number of
  the `.sfmr` it follows, so that the two sort together:

  ```
  recordings/20250115-00-seoul_bull/
  ├── 0000.sfmr      # the starting file
  ├── 0000.jsonl     # the edits made after 0000.sfmr
  ├── 0001.sfmr      # the snapshot that ends 0000.jsonl
  ├── 0001.jsonl
  └── 0002.sfmr
  ```

  Whether the names also carry a label or a time is part of the same
  proposal and open.
- **Where the context records go.** Either in the same `.jsonl` file as the
  edit records, in the order things happened, which keeps what was looked at
  next to the edit it led to and makes a replay skip lines; or in a second
  file beside it (`0000-context.jsonl`), which keeps the edit file short and
  loses the interleaving unless every line carries a sequence number or a
  time. Open.
- **What ends a records file.** A `.jsonl` file ends when the next snapshot
  is taken, so the open question of when a snapshot is taken (below) also
  decides how long each records file is. With a snapshot only at each save,
  a session saved once has one long records file; with one after every
  solver step, the files are short and the directory holds many large
  `.sfmr` files.
- **A recording that stops without a final snapshot.** If the viewer exits
  before a snapshot, the directory ends with a `.jsonl` file that has no
  `.sfmr` after it. Its records can still be replayed from the `.sfmr`
  before it, but there is no stored result to compare the replay with. If
  the viewer stops while writing, the last line can be cut short. A reader
  has to tell a cut line from a whole one, which a line that is not complete
  JSON does, and this draft proposes that it reports the cut line and reads
  the records before it. Whether closing a recording always writes a final
  snapshot is open.
- **An undo followed by a new edit.** The recording keeps every step
  ([Cursor moves](#cursor-moves)), and a `.jsonl` file is linear, so the
  lines read in the order things happened: the edit, the undo as a record of
  a cursor move, then the new edit. The undone edit's line stays in the file
  though its version is on no path to the final value. A snapshot is of the
  value at the cursor when it is taken, so one taken after the new edit
  holds the value without the undone edit, and one taken between the edit
  and the undo holds the value with it. A replay that applies every line in
  order, cursor moves included, reaches the snapshot after the file; a
  replay that skips undone steps has to work out from the cursor-move
  records which lines those are.

**Moving or copying a recording.** Its `.sfmr` files refer to the workspace's
images and, in `sift_files` mode, its `.sift` files, and to the index files
an edit read. A recording copied into another workspace replays only if that
workspace holds the same images under the same image names, and for edits
that read them the same `.sift` and index files. A `.sfmr` records per-image
hashes (`image_file_hashes`, or `sift_content_hashes` in `sift_files` mode),
so a mismatch can be detected. What a tool that exports a recording has to
gather, and whether there is one, is open.

**The workspace's other tools.** Two things about a directory of `.sfmr`
files inside the workspace:

- **`sfm ws upgrade`** "walks the tree for `.sfmr`, `.matches`, `.camrig` and
  `.kdf` files" and rewrites each file below the current version at its own
  path ([cli/workspace/ws-upgrade-command.md](../cli/workspace/ws-upgrade-command.md)
  § "What it does"). So as it stands it converts the starting file and the
  snapshots inside a recording. A rewrite at a new format version gives the
  file a new `content_xxh128`, since the hash covers the metadata and a write
  refreshes the format version in it
  ([core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md)
  § "Hashes"). A recording that names its files by hash, or stores a result
  hash for each step, then no longer agrees with its own files. Whether the
  upgrade skips recordings, converts them and rewrites the hashes the records
  hold, or leaves a recording readable only by the releases that read its
  `.sfmr` version is open, and the read window
  ([formats/format-versions.md](../formats/format-versions.md) § "The read
  window") bears on the last of these.
- **Other listings.** The workspace spec describes no command that lists or
  cleans a workspace's `.sfmr` files; its "Cleanup" section covers feature
  directories only, which are deleted by hand
  ([workspace/workspace.md](../workspace/workspace.md) § "Cleanup"). A person
  browsing the workspace sees snapshot files as reconstructions, and the
  viewer opens one as it opens any `.sfmr`. Whether
  a recording's directory is marked so that tools leave it alone is open.

**Snapshots.** How large a snapshot is follows from the numbers above: a full
`.sfmr` or a minimal one. When one is taken is open. Candidates: at each save,
where the viewer already writes the value; after each step that runs a solver;
at an interval of steps or of time; and at the end. In the adopted layout a
snapshot is a `.sfmr` file in the recording's directory, and each one ends a
records file and starts the next. What decision 20 says of the starting file
holds for every snapshot, as this draft reads decisions 19 and 20 together:
each is a save into the recording's directory, with the workspace reference
measured from there, and never a copy of a file saved elsewhere in the
workspace. Like the starting file's save, it must not move the node's path,
its disk mark or its history ([The starting file](#the-starting-file)). The
person's own *Save* and *Save As* during the session write to the node's path
or a path they choose. Each is a recorded action
([Context records](#proposal-context-records)), and where a save pushes a
version, an edit record; the file it writes is the person's and is not one
of the recording's files. A snapshot taken at each save therefore writes the
value twice, once to the person's path and once into the recording, with two
workspace references and so, in general, two content hashes.

**The files an edit reads.** A recording refers to the photographs, the
`.sift` files and the index files through the workspace it is in, which keeps
it small and makes it depend on the workspace staying as it was. A step that
reads the index files writes the missing ones during a session, so a replay
has to rebuild them or find them unchanged.

## Turning recording on and off

How recording starts and stops, and what the viewer shows while it records, are
open. The questions:

- Whether recording is on for every session, or started by the person. Always
  on gives a recording of the session nobody planned to keep. It also writes
  to disk in every session and needs a rule for where and for how long
  recordings are kept.
- Where it starts from. A recording needs a workspace to be put in (decision
  19), and its starting file is saved into it (decision 20). Starting one on
  a node with edits not on disk means either saving the value at the cursor
  as the starting file, pending point edits folded in, or recording from the
  version on disk with the steps already in the history, which the step list
  still holds, but without their parameters.
- Whether a recording covers one node or the whole scene. The history is per
  node, and this draft assumes one recording for each node. `Align to…` reads a
  second node, so a recording of it names that node's file as an input.
- The controls: a File menu entry, a command-line option of `sfm explorer`, an
  MCP tool, or all three. An agent that drives a session needs to start and
  stop a recording and to find its path without a window.
- What the viewer shows while it records: a mark in the window title or beside
  the node's row in the Scene tree, and where a failure to write a record is
  reported. A failed write must not lose the edit it was recording.
- What happens to the recording on Save As, which re-points the node at
  another file, and on closing the node.

Any pointer gesture these controls add follows the interaction rules G1 to G13
in [gui/interaction-rules.md](../gui/interaction-rules.md), and its spec cites
the rule it follows. If a recording gets a row in the Scene tree or a panel of
its own, G1 (what a click selects), G2 (what a double-click does), G3 (the
right-click menu) and G10 (a control is not a selection target) are the ones
that apply first.

## Open questions

**Names.** [GLOSSARY.md](../GLOSSARY.md) has settled none of these, and the
words this draft uses are proposals:

- The feature: *session recording*, with *recording* for one recorded session.
  *History* is the version list's word and *log* the Action Log's, so neither
  is free. *Session* is already the Action Log's word for one run of the
  viewer.
- One item of a recording: *record*, with *edit record* for a step and
  *context record* for the rest. *Entry* is the Action Log's word, and *step*
  the history's word for what lies between two versions.
- The directory that holds recordings, each recording's own directory, and
  the records file in it ([Storage and container](#storage-and-container)).
- The operation names and parameter names shared by the two surfaces, and
  which existing names change to match
  ([One record per edit](#proposal-one-record-per-edit)).
- The menu entry, the MCP tools and the Python module that read, write and
  replay a recording.

**Replay.**

- Whether a replay is a library function that applies a recording to a
  reconstruction (one Python call, one MCP tool), or only a documented
  procedure an agent follows record by record. Decision 2 requires that an
  agent can do the second; the first is a convenience and a test.
- Whether the bench's live evaluation is recorded or reproduced by a rule
  ([Bench steps](#bench-steps-and-the-live-evaluation)).
- How a replay treats a step the session undid: repeat it and the undo, or
  skip both ([Cursor moves](#cursor-moves)).
- Whether a replay may continue after a step whose check failed, and how it
  reports that.

**Point references.**

- For the maintainer to confirm: the position form always uses the point's
  homogeneous coordinates, `xyzw` for a finite point and for a point at
  infinity alike. The draft adopts it as the stated preference.
- What radius a recorder writes in a position-form reference to a point that
  has a patch frame: the point's own half-extent, which can take in
  neighbouring points, or a fraction of it
  ([The position form is homogeneous](#the-position-form-is-homogeneous)).
- For the maintainer to confirm: for a point at infinity, whether the ball of
  decision 9 is measured as the tangent offset this draft uses, as the angle
  between the two directions, or as the chord between them
  ([The position form is homogeneous](#the-position-form-is-homogeneous)).
- Whether a reference and the resolver always use the format's recommended
  normalised form (`w = 1`, or a unit direction with `w = 0`), and whether
  every value in memory already holds it.
- The radii and their defaults, and whether a radius is stored with the
  reference or supplied by the caller ([Tolerances](#tolerances)).
- Which form a recorder writes, which observation, and how many
  ([Which form a recorder writes](#which-form-a-recorder-writes)).
- What a recording does with a value whose points have no pixel or no
  observation ([The two forms](#the-two-forms)).
- The name of the type, of the resolver call and tool, and of the argument
  keys; `camera_image`, `pixel`, `position_xyzw` and `radius` in this draft
  are placeholders. The viewer's code already uses "point reference" for a
  `PointQuery` and has a `PointRef` type that pairs a node with an index, so
  the new type's name has to be told apart from both.
- The many-point argument: whether Python accepts the list of objects as well
  as parallel arrays, and the grouped form on the wire
  ([The argument for many points](#the-argument-for-many-points)).
- Whether a call may ask for the nearest match in place of a failure when
  several points match.

**Measurement references.** What decisions 12 to 18 leave open, each with its
consequences under
[What the decisions leave open](#what-the-decisions-leave-open):

- Two stored measurements whose ordered endpoints and labels are all equal,
  which neither the format nor the edits prevent: whether the edits should
  prevent them, or a reference needs more to tell them apart.
- What follows when two rows with both endpoints absent share a label, which
  a reference with both endpoints absent then cannot tell apart.
- Whether a label is compared by exact equality.
- Whether the record of a commit holds a reference to the row it replaces,
  which this draft proposes so that a Python replay needs no map
  ([No measurement-row map](#no-measurement-row-map)).

**One shape for every call.**

- For the maintainer to confirm: this draft's application of "consistent and
  logical" to the point calls, so that the reads and selections that name a
  point accept a point reference too
  ([One shape for every call](#one-shape-for-every-call)).
- The concrete argument shape and key names of the point reference and the
  measurement reference, which have to be the same across the calls and the
  two surfaces.
- Whether the principle reaches the calls that name a camera, a bench item,
  an observation of a bench track, a feature or a version, which that
  section lists with what each is named by today.

**Verification.** Which hash is recorded after a step, what it covers, and
whether solver steps are compared with a tolerance, backed by a snapshot, or
both ([Verifying a replay](#proposal-verifying-a-replay)). Whether the bundle
adjustment is bit-identical across thread counts, which has not been measured.

**Parameters.** Whether every MCP edit tool gains the settings its Python call
has, or the Python calls gain a way to ask for "the viewer's defaults at
version X". Whether a record's parameters are checked against the tool catalog
(`sfmtool.explorer.validate_tool_call`,
[cli/automation/explorer-call-command.md](../cli/automation/explorer-call-command.md))
when a recording is read.

**Context.** Which Action Log kinds are recorded, and whether folded entries
are recorded as one or as every value
([Context records](#proposal-context-records)).

**Storage.** What decision 19 leaves open, each with its consequences under
[What the decision leaves open](#what-the-decision-leaves-open):

- The name of the directory that holds recordings and of each recording's own
  directory; `recordings/` and the `sfm solve` output pattern are proposals.
- For the maintainer to confirm: a recording's directory alternates a `.sfmr`
  file and a `.jsonl` file of the edits made after it, the first `.sfmr`
  being the starting file. The draft adopts it as the stated preference.
- Whether the `.jsonl` records file is made a sixth format, with
  `format-versions.md` and the I/O-shape standard extended to name it, or is
  a versioned workspace file like `.sfm-workspace.json`. Either way the
  standards require a Rust reader that validates it, and this draft proposes
  that it states a version.
- The file names; a zero-padded sequence number shared by a `.sfmr` and the
  `.jsonl` after it is a proposal.
- Whether the context records go in the same `.jsonl` file as the edit
  records or in one beside it.
- Whether closing a recording always writes a final snapshot, and what a
  reader does with a trailing `.jsonl` file and with a line cut short; the
  draft proposes it reports the cut line and reads the records before it.
- Where the recording says which file the session started from; the draft
  proposes it records the opened file's workspace-relative path and
  `content_xxh128`, since the saved starting file is a different file with,
  in general, another hash ([The starting file](#the-starting-file)).
- Whether the starting file and the snapshots are saved whole or as minimal
  copies.
- The save that writes them without changing the node's path, disk mark or
  history, which the viewer does not have for a whole value today.
- What a recording moved or copied to another workspace needs with it.
- Whether `sfm ws upgrade`, which today would rewrite the `.sfmr` files
  inside a recording and so change their content hashes, skips recordings,
  converts them with their records, or leaves them.
- Whether a recording's directory is marked so that other tools and the
  viewer's file builds leave its `.sfmr` files alone.
- What recording does for a reconstruction whose workspace does not resolve,
  and for demo data, whose workspace is deleted when the viewer exits
  ([A recording needs a workspace](#a-recording-needs-a-workspace)).
- How large a snapshot is and when one is taken.

**Controls.** Everything under
[Turning recording on and off](#turning-recording-on-and-off).

**Privacy.** A recording holds absolute paths if it copies the Action Log's
texts (`Opened {label} from {path}`). Whether paths are stored relative to the
workspace, as a minimal `.sfmr` stores its workspace path, is open.

## Step plan

Each step is one change on its own branch, with its tests. Steps 1 to 3 change
no file format and are useful without the rest. The order after them depends
on the open questions.

1. **Close the surface gaps.** For each row of the table whose gap is a
   missing call or differing parameters: bind `retriangulate_points`, give the
   bulk edits that have no single Python call one (delete image with its
   measurements, delete one measurement, scale to the median measurement),
   and give each MCP edit tool the settings its Python call takes. Decide the
   shared operation and parameter names first, and record them in
   [GLOSSARY.md](../GLOSSARY.md). Tests: for each edit, the MCP tool and the
   Python call run on the demo scene with the same parameters give values with
   the same `content_xxh128`. The calls that take a point gain point
   references in step 3.
2. **Keep the parameters and the actor with each step.** The history's step
   list gains, for each step, the operation name, its parameters and the
   actor, in memory only. `get_reconstruction_history` reports them. Tests:
   each `AppState` edit stores the parameters it ran with; the eraser brush's
   stroke stores `delete_points` with its points and nothing about the view; a
   step taken over MCP stores `mcp`. The points are
   held as indexes in memory until step 3 gives them a reference form.
3. **Point references.** In `sfmtool-core`: the point-reference type with its
   two forms, a function that writes the reference of a point of a value, and
   the resolver, which resolves a list of references against a value all or
   nothing and reports each failure. Bound to Python as a call of its own and
   offered as an MCP tool. Then every edit call that takes a point accepts
   references on both surfaces, `ER.delete_points` and `delete_points` an
   array of them, through that one resolver. Tests: every point of each
   checked-in ground truth resolves to itself from the reference written for
   it, in both forms, at radius zero; an observation-form reference written
   before a bundle adjustment resolves to the same point after it; a
   position-form reference at radius zero, written before a bundle adjustment
   that moved its point, matches nothing after it, and the failure names the
   reference; a finite position-form reference resolves to a point placed
   within `r` of it and does not resolve to one placed further than `r`, at
   distances just inside and just outside; a `w = 0` reference resolves to a
   direction whose tangent offset is just under `r` and not to one just over
   it; a finite reference does not match a point at infinity placed in its
   direction at any radius, nor a `w = 0` reference a finite point; a point
   with no patch frame is written with radius 0; a list with one reference
   that matches nothing and one that matches two points changes nothing and
   reports both, with their places in the list; a point at infinity resolves by
   its observation
   and by its `xyzw` row with the radius as an angular half-size, which a
   scaling of the reconstruction does not change, while a finite reference's
   radius is a length that it does; a query at another homogeneous scale
   resolves as its normalised form does, and a `w = 0` query does not match
   the opposite direction; a negative or non-finite radius, an unknown image
   name and arrays of unequal length raise `ValueError` in Python and answer
   as tool errors over MCP; a 5,000-reference `delete_points` gives the same
   value as the same call by index; an index and a point ID are still accepted.
   The same step gives stored measurements their reference: a resolver in
   `sfmtool-core` from an ordered pair of endpoints, each present or marked
   absent, and a label, to a distance measurement's row, all or nothing. It
   compares a present endpoint through the code that compares the observation
   form of a point reference. `delete_annotation`,
   `put_annotation_on_bench`, `put_measurement`, `commit_measurement`,
   `get_annotation` and `select_annotation` accept it, with one argument
   shape. Tests: every stored measurement of the demo scene and of a file
   with several resolves to its own row from its reference; a reference with
   the two endpoints exchanged matches nothing; a reference with the right
   endpoints and another label matches nothing; a row with endpoint A alone
   resolves from a reference that marks endpoint B absent, and does not from
   one that gives B a pixel; a reference that marks B absent does not match a
   row that has both endpoints; a row with neither endpoint resolves from its
   label, and two such rows with one label make the reference fail, naming
   both; an endpoint is accepted or refused at the same distances as an
   observation-form point reference at the same radius, just inside and just
   outside it; after a `delete_annotation` of an earlier row, a reference
   written before it resolves to the row's new index; two rows with equal
   ordered endpoints and labels make a reference to either fail, naming both
   rows, and the call changes nothing; after a label change, a reference
   with the old label matches nothing and one with the new label resolves;
   an image name the reconstruction does not hold and a pixel that is not
   finite are errors, not panics; a row index is still accepted. Under
   [One shape for every call](#one-shape-for-every-call), `get_point` and
   `select_point` accept the same point reference `delete_points` does.
4. **Measure determinism.** Run each solver edit on the ground truths at
   several thread counts, and on x86 and arm64 in CI, and record which give
   equal hashes. This decides the verification rule, and belongs in a
   measurements file beside the spec ([TEMPLATE.md](../TEMPLATE.md)
   § "Measurement files").
5. **The recording's directory and its records.** Decide the open storage
   questions. Write the spec of the directory's layout and of the records,
   and, if the records are a format under `format-versions.md`, the format
   crate with the I/O shape
   [STANDARDS.md](../STANDARDS.md#every-file-format-has-the-same-io-shape)
   requires. Tests: a recording written from a history reads back equal; a
   `.sfmr` saved in a recording's directory resolves its workspace, its
   images and, for a `sift_files` reconstruction, its `.sift` files, at the
   depth the layout puts it, and still does after the workspace is moved; a
   `.jsonl` line cut short by an interrupted write is reported and the lines
   before it still read; a line that is whole JSON and not a valid record, and
   a records file of a version the reader does not know, are errors that name
   the file and the line, not panics; a recording with a context record a
   reader does not know still replays; a recording is refused, with the reason,
   for a
   reconstruction whose workspace does not resolve, if that is what is
   decided.
6. **Recording in the viewer.** The on and off controls, the mark shown while
   recording, the starting file, snapshots at the chosen times, and context
   records from the Action Log's entries. Tests: a session of each edit kind
   on the demo scene writes one edit record for each version, as one line of
   the `.jsonl` file after the latest `.sfmr`; a snapshot starts a new
   records file, and the files sort in the order they were written; an undo
   and a new edit leave the discarded step's line in the file, followed by
   the cursor move and the new edit, and a snapshot taken after them holds
   the value without the undone edit; a viewer stopped without a final
   snapshot leaves a trailing `.jsonl` file that still reads; a write that
   fails is reported and the edit still lands. The starting file and each
   snapshot are written by a save that leaves the node alone. Tests: starting
   a recording on a file in `sfmr/` writes a starting file whose recorded
   `workspace.relative_path` leads from the recording's directory to the
   workspace and differs from the opened file's, and whose `content_xxh128`
   differs from the opened file's for that reason; the starting file is not
   byte-equal to the opened file, and its points, tracks, cameras and images
   equal the opened file's; after the starting file and after a snapshot are
   written, the node's path, label, disk mark, dirty marker and version list
   are what they were before; a snapshot of a value with pending point edits
   holds them folded in while the node's history gains no version; the
   recording names the opened file's workspace-relative path and content
   hash; the person's *Save As* during a recording writes its own file and a
   record, and no file in the recording's directory.
7. **Replay.** A Python replay and an MCP replay of a recording, each passing
   a record's point references to the edit call as they are and checking the
   step's created points and the result after it. Tests: both replays
   of a recorded demo-scene session reach the recorded final value; no record
   of the recording holds a point index, a point-index map or a measurement
   row index; a session that makes a measurement, sets both endpoints, puts
   it on the bench again and deletes it replays to the recorded value on both
   surfaces, with Auto-Commit ticked and with it clear, the Python replay
   with it ticked resting on the proposal that a commit's record holds a
   reference to the row it replaces; a recording whose
   starting file was changed stops at the first step whose point reference
   does not resolve,
   naming the reference and the reason; a replay that omits the undone
   steps reaches the same value as one that repeats them.
8. **Transfer to another reconstruction.** Run the resolver call over a
   recording's point references against a second reconstruction of the same
   images, with a transfer's radii, and apply the edits whose references all
   resolve, reporting each step as applied or not. This step is the least
   defined and may become a draft of its own.
