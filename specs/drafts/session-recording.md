# Session Recording

**Status:** Draft. Amends [gui/edit-history.md](../gui/edit-history.md) and
[gui/action-log.md](../gui/action-log.md). Nothing in it is built. Decided by
the maintainer: a recording holds the starting `.sfmr` file, every action of
the session, and possibly snapshots of the reconstruction along the way; a
recording can be replayed both by an agent calling the Python API and by an
agent calling the viewer's MCP tools, so every recorded edit has a Python call
and an MCP tool call that take the same parameters; the point-index map of each
step is part of the record; a point can be identified without its index, by its
3D position or by an image and a pixel in it; images are identified by name.
Not decided: everything under [Open questions](#open-questions), which includes
the names this draft uses for the feature, the file and its records.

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
3. **The maps are recorded.** The point-index map the edit history computes for
   each step is part of that step's record.
4. **Points have descriptions that do not depend on numbering.** Besides its
   index, a point can be identified by its 3D position, or by one of its
   observations: an image and a pixel in it.
5. **Images are identified by name.** The name is the image name of
   [GLOSSARY.md](../GLOSSARY.md) § "Image names": the path relative to the
   workspace that `images/names.json.zst` holds.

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
  measurements ([gui/document-model.md](../gui/document-model.md)).

What a version does not hold is the edit's parameters or who made it. A
`Version` has a serial, a label, a time, the three halves and its unshared
size. The parameters are gone once the call returns, except for what the label
states in words. The actor is known only to the Action Log, which reads it from
its own current actor when the entry is written
([gui/action-log.md](../gui/action-log.md) § "Rust API").

## Proposal: record the resolved operation

A recording stores, for each edit, the operation the edit resolved to and that
operation's parameters. It does not store the gesture. A brush stroke depends
on the 3D view, the window size and which points were drawn; the list of point
indexes it deleted does not. With the resolved operation, a replay needs no
window, and the two surfaces replay the same thing.

The place to capture it is the `AppState` method, since that is the one call
every source of an edit makes. The method knows the resolved parameters, and
the version it pushes carries the map.

An edit that runs on a background worker pushes its version when the task
lands. Its record is written then, as its Action Log entry is. A cancelled
task, a refused edit and an edit that found nothing to do push no version, so
they are not edits of the recording. They can be kept as context
([Context records](#proposal-context-records)).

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
| Delete points (also the eraser brush's stroke) | `delete_point`, `delete_points` | `ER.delete_point(index)`, `ER.delete_points(indices)` | none |
| Delete image | `delete_camera_image` | `ER.materialize()`, then `SR.subset_by_image_indices(image_indices, drop_orphaned_points=True)` | The viewer's edit also renumbers the bench and drops measurements with an endpoint in the image; no one Python call does all of it or returns the map |
| Delete measurement | `delete_measurement` | `SR.clone_with_changes(measurements=...)` replaces the whole section | No Python call deletes one row; `ER` has no binding of `with_measurements` |
| Move camera | `move_camera_image` (`camera_image`, `world_from_camera` with `rotation_wxyz` and `translation`) | `ER.move_camera(image, quaternion_wxyz, translation)` | Same world-from-camera pose under different parameter names; Python takes the image index only |
| Resect image | `resect_camera_image` (`camera_image`) | `ER.resect_image_in_place(image, *, cluster_patches_path, min_obs, accept_gate, seed, max_cluster_residual_px)` | The tool's documented call names the image only; it reads the node's cluster-patches file, which Python names by path |
| Add image to tracks | `add_camera_image_to_tracks` (`camera_image`) | `ER.add_image_to_tracks(image, images, *, …)` | The tool's documented call names the image only; the settings are varied in the binding ([gui/edits/add-image-to-tracks.md](../gui/edits/add-image-to-tracks.md)) |
| Bundle adjust | `bundle_adjust` (`release_focal`, `release_distortion`, `cameras`, `image_prior`, `schedule`, `free_points_cross`, …) | `ER.bundle_adjust(*, opt_f, opt_distortion, releases, image_prior, schedule, free_points_cross, …)` | The release flags have different names on the two surfaces |
| Switch camera model | `switch_camera_model`, direct or with `proposal: true` | `ER.switch_camera_model(camera_model, *, cameras, coeff_count, theta_fit_deg, spline_domain_deg)` | The proposal form also retriangulates the camera's tracks, which Python cannot do in one call (next row) |
| Retriangulate | `retriangulate_point`, `retriangulate_all_points` | none for a reconstruction; `sfmtool.reconstruction.triangulate_points` takes arrays | Core's `retriangulate_points` is not bound |
| Refit all points | `refit_all_points` | `sfmtool.bench.refit_points(recon, images, *, …)` | The tool's documented call names the reconstruction only; the binding takes the fit's settings |
| Refine all normals | `refine_all_normals` (`method`) | `sfmtool.bench.refine_normals(recon, images, *, method, …)` | The tool's documented call takes `method` only; the binding takes the step's settings too |
| Prune covered observations | `prune_covered_observations` (`footprint_fraction`, `ratio`, `min_fine_radius_px`) | `ER.prune_covered_observations(*, footprint_fraction, ratio, min_fine_radius_px, min_observations)` | The tool has no `min_observations`, which is fixed at two on the wire ([gui/mcp-server.md](../gui/mcp-server.md) § "`prune_covered_observations`") |
| Convert to embedded patches | `convert_to_embedded_patches` | `SR.to_embedded_patches(…)` | The tool's documented call names the reconstruction only |
| Bake transform | `bake_reconstruction_transform` | `SR.apply_transform(…)` | The tool bakes the node's display transform and takes no transform; the record has to state the transform, and the bench's patch frames move with it |
| Scale to median measurement | `scale_reconstruction_to_median_measurement` | `SR.distance_measurement_scale(…)`, then a transform and the unit | No one Python call |
| Commit a bench track | `commit_bench_track` | `sfmtool.bench.commit(edited, track)` | none for the commit; the track it commits is the result of the bench steps before it (below) |
| Create Track Here | `create_track_at_pixel` (`camera_image`, `pixel`) | `sfmtool.bench.build_track_at_pixel(…)`, then `commit` | Two Python calls for one tool; the tool reads the node's index files |
| Find Nearby Tracks | `find_nearby_tracks` (`camera_image`, `pixel`, `commit`, `label`) | `sfmtool.bench.find_nearby_tracks(…)`, then `commit` for each new track | Several Python calls for one tool |
| Commit a measurement | `commit_bench_measurement` | `sfmtool.bench.commit_measurement(edited, measurement, origin_row)` | none |
| Bench steps on a track | the bench family: `create_bench_track`, `add_bench_track_observation`, `translate_bench_patch`, `tilt_bench_patch`, `set_bench_observation_verdict`, `fit_bench_track`, `fit_bench_track_normal`, … | `sfmtool.bench`: `create_track`, `add_observation`, `translate_patch`, `tilt_patch`, `set_verdict`, `fit`, `grown_plane_normal`, … | `resize_bench_shape` and `spin_bench_shape` have no Python step of their own name; the bench list has `shape_observation`. The viewer evaluates a track after every step with no call ([Bench steps](#bench-steps-and-the-live-evaluation)) |
| Bench steps on a measurement | `create_bench_measurement`, `put_measurement_on_bench`, `set_bench_measurement_label`, `set_bench_measurement_distance`, `set_bench_measurement_endpoint` | `sfmtool.bench`: `start_measurement`, `put_measurement`, `set_measurement_label`, `set_stated_distance`, `set_measurement_endpoint` | With Auto-Commit ticked the viewer commits in the same version; Python commits with a second call |
| Reframe (set or reset the display transform, `Align to…`) | `set_reconstruction_transform`, `set_reconstruction_transform_from_patch` | none; the transform is the viewer's | `Align to…` has no MCP tool and reads a second reconstruction |
| Undo, redo, jump to a version | `undo`, `redo`, `jump_to_version` | none; Python has no history | [Cursor moves](#cursor-moves) |
| Save | `save_reconstruction` | `SR.save(…)` | A viewer save that materialises pending point edits stamps `operation`, `tool` and `tool_version` on the value before it hashes it ([Verifying a replay](#proposal-verifying-a-replay)) |

Three kinds of gap follow from the table, and decision 2 means the proposal has
to close each one:

- **A missing call.** Retriangulation has no Python call on a reconstruction,
  `Align to…` has no MCP tool, and deleting one measurement, deleting an image
  with its bench and measurements, and scaling to the median measurement have
  no single Python call.
- **Different parameters.** Several tools are documented with no settings and
  run with the viewer's defaults, while the Python call takes them as keywords
  with defaults of its own. A record has to state every setting the edit ran
  with, the defaults included, so that a replay with a later version of either
  surface does not run with defaults that have changed since. That in turn needs every tool to accept
  the settings its Python call accepts, under the same names.
- **Implicit inputs.** Some edits read files that are not the reconstruction:
  the photographs, the `.sift` files, and the index files beside the node
  ([GLOSSARY.md](../GLOSSARY.md) § "Files beside a reconstruction"). A tool
  reads the ones the node has open; a Python call is given them. A record has
  to say which files the edit read
  ([Open questions](#open-questions)).

The Python calls do not return the step's map either. Only
`sfmtool.bench.commit`, `ER.prune_covered_observations` and `ER.materialize`
return one. The viewer derives the map of a bulk edit with `RowMap::by_scan`
over the two values ([core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md)
§ "The scanned row map"), which is not bound. A Python replay that checks its
map against the recorded one needs that binding, or needs each bulk edit to
return its map. The MCP tools return no map at all:
`get_reconstruction_history` lists the versions without them.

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
| point map | The step's `PointMap` | the step list |
| measurement map | The step's `MeasurementMap` | the step list |
| point references | For each point the parameters name: its index and its numbering-independent description ([below](#proposal-how-a-record-refers-to-a-point)) | new |
| created points | The indexes the step created, in creation order | `CreatedPoints::indexes` |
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

The maps of a long session are small. A point deletion's map is one `u32` for
each deleted point, and a bulk edit's is a sorted list of holes with an entry
for each addition ([gui/edit-history.md](../gui/edit-history.md) § "The maps").

## Proposal: how a record refers to a point

A record refers to a point in two ways at once.

**The index.** The point's index in the version the step was applied to. Along
a replay from the same starting file, with every step applied in order, the
indexes are the same ones, because every step's renumbering is reproduced. The
index is what both surfaces take: the MCP tools take a bare index or a point
ID, and the Python calls take an index.

**A numbering-independent description.** One or more of the point's
observations, each as an image name and the keypoint in that image, and the
point's position as `xyzw`, so a point at infinity is described by its
direction ([STANDARDS.md](../STANDARDS.md#points-at-infinity-are-supported)).

The description has two jobs:

- **A replay checks the index against it.** Before a replay applies a step, it
  reads the point at the recorded index and compares its observations and
  position with the description. If they do not match, the replay no longer
  holds the value the recorded session held, and it stops, naming the step and the point. It
  does not edit the point at that index.
- **A recorded edit can be applied to, or compared with, another
  reconstruction of the same images.** There the indexes mean nothing, and the
  point is found by its description: the point with an observation at that
  keypoint in that image, or the point nearest that position.

The existing point ID does part of this and not all of it. `pt3d_{hash}_{index}`
names a point by the content hash of a base and the point's row there
([gui/goto-point.md](../gui/goto-point.md) § "The ID forms and the version
graph"). It is independent of the session, but it resolves only where a loaded
node has held content with that hash, so it cannot name a point in a different
reconstruction, and it fails once a replay's values differ from the recorded
ones by one bit. A record can carry the point ID as well. It does not replace
the description.

### Tolerances

Matching a description is not an equality test, and what counts as a match is
open:

- **Keypoints move.** A refit moves each point's keypoints to where the
  photographs place them ([core/bench/refit-points.md](../core/bench/refit-points.md)),
  a bench fit moves one track's, and a camera model switch followed by a
  retriangulation changes positions but not keypoints. Within one replay the
  recorded keypoint is the keypoint at that step, so the check can be exact
  whenever the steps before it reproduced bit for bit. Against another
  reconstruction it needs a radius in pixels.
- **Positions move.** A bundle adjustment moves every point, and a bake or a
  scale to the median measurement moves, rotates or scales all of them at
  once. A position recorded before such a step is in another coordinate frame
  than a value after it. Within a replay the check compares the position at
  the same step. Against another reconstruction the two have to be aligned
  first, and the scale has to be known, before a distance means anything.
- **A point may have no usable observation in common.** A point seen in two
  images of which one was deleted, or a `sift_files` reconstruction whose
  observations are feature indexes into `.sift` files that were extracted
  again, leaves less to match on. How many observations a description holds,
  and which, is open.
- **Several points can match.** Two points can have observations within the
  radius of one keypoint. The rule for a description that matches more than one
  point, or none, has to be stated: this draft proposes that a replay stops and
  a transfer to another reconstruction reports the step as not applied.

## Proposal: points created during the session

A point the session created has no index in the starting file. The proposal is
to identify it by the step that created it and its ordinal among the points
that step created, and to carry it forward through the recorded maps like any
other point.

The history already records this for the edit that creates points today: the
commit of a bench track that came off no point stores a `CreatedPoints` with
the indexes it created in creation order
([gui/edit-history.md](../gui/edit-history.md) § "The version graph"), and the
point ID of such a point is the edit's content hash with the point's place
among that edit's creations. The recording's form differs in one respect: it
names the step by its place in the recording, not by `point_edit_hash`. That
hash covers the base's content hash, the observations and the triangulated
position ([core/reconstruction/edited-reconstruction.md](../core/reconstruction/edited-reconstruction.md)
§ "Hashes"), so it changes when a replay's base differs by one bit. The step
and the ordinal do not.

Whether an edit that creates points always creates them in the same order on
both surfaces has to be checked for each such edit. *Find Nearby Tracks*
commits several new points in one version, and the Python replay commits them
one call at a time.

## Proposal: verifying a replay

A replay should be able to confirm, step by step, that it holds the value the
session held.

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
| Query | yes for an agent's reads of the reconstruction (`get_point`, `get_camera_image`, `find_points`, `get_measurement`, `screenshot`); open for the rest | They are what an agent looked at |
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

A selected point in a context record uses the same point reference as an edit
record, so that "the point that was selected before the delete" can be found
in another reconstruction too.

## Storage and container

Where a recording is stored and in what container is not decided. The
project's own formats are ZIP archives with zstd-compressed entries and XXH128
section hashes ([formats/archive-container.md](../formats/archive-container.md)),
and [formats/format-versions.md](../formats/format-versions.md) governs any new
format or any change to one. Three options:

**A. A new container format beside the `.sfmr`.** One archive holding a
metadata entry, the records, and the starting file and snapshots either
embedded or named by path and content hash.

- It would be the project's sixth format. [STANDARDS.md](../STANDARDS.md#every-file-format-has-the-same-io-shape)
  then applies: a format crate, `read_`, `read_…_metadata`, `write_` and
  `verify_` in `sfmtool.fileio`, validation in the format crate, a version
  constant, `sfm ws upgrade` support and a spec under `specs/formats/` written
  to stand alone.
- The container's rules were made for columnar data written once. A recording
  grows one record at a time over hours. The archive has to be either
  rewritten at intervals or written at the end, and a viewer that exits
  abnormally before the end loses the recording. The `.sift` incremental
  extraction draft proposes append-only chunks for a similar need
  ([sift-incremental-extraction-amendment.md](sift-incremental-extraction-amendment.md)).

**B. A directory in the workspace.** A directory holding an append-only record
file, with the starting file and the snapshots as ordinary `.sfmr` files in it
or beside it.

- Every record is on disk as soon as it is written, so a crash loses nothing.
- Snapshots are `.sfmr` files and need no new reader.
- A directory is not one file to give to someone, has no whole-recording hash,
  and the record file is still a new format with a version of its own, though
  not a container format.

**C. A section inside the saved `.sfmr`.** The saved file carries the records
of the session that produced it.

- It changes the `.sfmr` format, so it takes a new `.sfmr` version and
  everything [formats/format-versions.md](../formats/format-versions.md) lists
  for one.
- A decision is needed on whether the section is inside `content_xxh128`. If
  it is, two files with the same reconstruction and different histories hash
  differently, and point IDs change with the history.
- It cannot hold the starting file, so decision 1 would be met only by a
  reference to it, and a session that is never saved has nowhere to record.

The existing rules do not decide between A and B. They are a reason against
C: decision 1 asks for the starting file in the recording, and a `.sfmr`
holding another whole `.sfmr` is outside what its format describes.

**The starting file.** Embedding it makes the recording complete by itself.
Referring to it by path and `content_xxh128` avoids a copy, and the replay
verifies the hash before it starts. The largest reconstruction measured is
1,354 MB in memory, of which 1,189 MB are thumbnails and patch bitmaps
([gui/document-model.md](../gui/document-model.md) § "The history budget"). A
minimal copy, as *Save As Minimal* writes
([gui/saving.md](../gui/saving.md) § "Save As Minimal"), drops those two
columns and can be rendered again from the photographs, but then its
`content_xxh128` is not the starting value's, and the bitmaps a replay renders
can differ by the one level of pixel difference above.

**Snapshots.** How large a snapshot is follows from the same numbers: a full
`.sfmr` or a minimal one. When one is taken is open. Candidates: at each save,
where the viewer already writes the value; after each step that runs a solver;
at an interval of steps or of time; and at the end. A snapshot at each save
costs nothing extra if the recording refers to the saved file by hash, and
nothing protects that file from being overwritten by the next save unless the
recording keeps its own copy.

**The files an edit reads.** A recording that refers to the photographs, the
`.sift` files and the index files by workspace path and hash stays small and
depends on the workspace staying as it was. *Build Index Files* and *Build SIFT
Files* write those files during a session, so a replay has to rebuild them or
find them unchanged.

## Turning recording on and off

How recording starts and stops, and what the viewer shows while it records, are
open. The questions:

- Whether recording is on for every session, or started by the person. Always
  on gives a recording of the session nobody planned to keep. It also writes
  to disk in every session and needs a rule for where and for how long
  recordings are kept.
- Where it starts from. A recording needs the starting file, so starting one
  on a node with edits not on disk means writing that value first, or
  recording from the version on disk with the steps already in the history,
  which the step list still holds with their maps but without their
  parameters.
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
- The file and its extension, if option A or B is chosen.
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

**Point references.** The tolerances listed under
[Tolerances](#tolerances): the pixel radius, how positions are compared across
a change of scale or alignment, how many observations a description holds, and
the rule for no match and for several.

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

**Storage.** The container, where the starting file and snapshots live, when
a snapshot is taken, and how the photographs and the files beside the
reconstruction are referred to ([Storage and container](#storage-and-container)).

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
   missing call or differing parameters: bind `retriangulate_points`, bind the
   scanned row map or return a map from each bulk edit's binding, give the
   bulk edits that have no single Python call one (delete image with its
   measurements, delete one measurement, scale to the median measurement),
   and give each MCP edit tool the settings its Python call takes. Decide the
   shared operation and parameter names first, and record them in
   [GLOSSARY.md](../GLOSSARY.md). Tests: for each edit, the MCP tool and the
   Python call run on the demo scene with the same parameters give values with
   the same `content_xxh128` and the same map.
2. **Keep the parameters and the actor with each step.** The history's step
   list gains, for each step, the operation name, its parameters and the
   actor, in memory only. `get_reconstruction_history` reports them and the
   step's maps. Tests: each `AppState` edit stores the parameters it ran with;
   the eraser brush's stroke stores `delete_points` with its indexes and
   nothing about the view; a step taken over MCP stores `mcp`.
3. **Point references.** A core function that describes a point (observations
   as image name and keypoint, position as `xyzw`) and one that finds the
   point matching a description in a value, with the tolerances as options,
   bound to Python. Tests: every point of each checked-in ground truth is
   found again by its own description; a description taken before a bundle
   adjustment is found after it within the stated tolerance; a description
   with no match and one with two matches are reported as such; a point at
   infinity is described and found by its direction.
4. **Measure determinism.** Run each solver edit on the ground truths at
   several thread counts, and on x86 and arm64 in CI, and record which give
   equal hashes. This decides the verification rule, and belongs in a
   measurements file beside the spec ([TEMPLATE.md](../TEMPLATE.md)
   § "Measurement files").
5. **The record and its container.** Decide the open storage questions. Write
   the format spec, and, if it is a container format, the format crate with
   the I/O shape [STANDARDS.md](../STANDARDS.md#every-file-format-has-the-same-io-shape)
   requires. Tests: a recording written from a history reads back equal;
   `verify_` refuses a changed entry; a recording with a context record a
   reader does not know still replays.
6. **Recording in the viewer.** The on and off controls, the mark shown while
   recording, the starting file, snapshots at the chosen times, and context
   records from the Action Log's entries. Tests: a session of each edit kind
   on the demo scene writes one edit record for each version; an undo and a
   new edit leave the discarded step in the recording; a write that fails is
   reported and the edit still lands.
7. **Replay.** A Python replay and an MCP replay of a recording, each checking
   point references before a step and the result after it. Tests: both replays
   of a recorded demo-scene session reach the recorded final value; a
   recording whose starting file was changed stops at the first step whose
   point reference does not match, naming it; a replay that omits the undone
   steps reaches the same value as one that repeats them.
8. **Transfer to another reconstruction.** Apply a recording's point edits to
   a second reconstruction of the same images by point reference, reporting
   each step as applied or not. This step is the least defined and may become
   a draft of its own.
