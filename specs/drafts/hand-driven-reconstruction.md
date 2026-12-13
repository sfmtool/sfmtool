**Status:** Draft

# Hand-driven reconstruction in SfM Explorer

A person builds a reconstruction from a workspace's images inside SfM Explorer
by calling the steps of reconstruction growth one at a time: start from two
images, register more images, triangulate clusters into points, adjust, and
look at what each step did before taking the next. Each step is one core
function, or a short fixed sequence of them, with its options in front of the
person. Nothing here is a one-click solve. The purpose is to make the parts
easy to try, so that people build an understanding of how each part behaves,
and so that what they learn shapes the pipelines built from the parts later.

Amends [../gui/scene-graph.md](../gui/scene-graph.md),
[../gui/index-files.md](../gui/index-files.md),
[../gui/sift-index.md](../gui/sift-index.md),
[../gui/bench.md](../gui/bench.md),
[../gui/edits/resect-image.md](../gui/edits/resect-image.md),
[../gui/mcp-server.md](../gui/mcp-server.md),
[../core/features/lazy-kdforest-query.md](../core/features/lazy-kdforest-query.md) and
[../formats/sfmr-file-format.md](../formats/sfmr-file-format.md). Builds on
[../core/geometry/reconstruction-growth.md](../core/geometry/reconstruction-growth.md),
the map of the core steps this exposes.

## What already exists

Much of this is in the viewer today, and the draft extends it rather than
adding a second way to do the same thing:

- The scene graph holds several reconstructions in one 3D space, for
  comparison ([../gui/scene-graph.md](../gui/scene-graph.md)).
- An image whose rotation or translation is not finite has no pose
  (`SfmrImage::is_posed`). Bundle adjustment, resection, the bench and
  *Move Camera* already treat such an image as unposed, and the image menu
  greys the entries that need a pose.
- A `.sfmr` with no points and no images reads and writes
  (`test_empty_reconstruction` in `sfmtool-sfmr-format`).
- Each reconstruction has **index files** beside it, a SIFT index and a
  cluster-patches `.matches` file, built by *Build Index Files*, with a none /
  current / stale state ([../gui/index-files.md](../gui/index-files.md)).
  *Resect Image* and *Create Track Here* read the clusters from it. This draft
  replaces the cluster-patches half of that arrangement (§ 2).
- The bench's cluster stage is a `.matches` cluster with its cluster-patches
  section, held in memory
  ([../core/bench/editable-track.md](../core/bench/editable-track.md) § "The
  two stages").
- The edits *Resect Image* (re-estimate a posed image's pose with its own
  observations held out), *Add Image to Tracks*, *Retriangulate Point*,
  *Bundle Adjust* and *Move Camera*.
- Core has the steps of growth as public functions:
  `count_observations_of_finite_points`, `gather_image_correspondences`,
  `pose_inlier_fraction`, `triangulate_unplaced_points`, `resect_pose`,
  `resect_images_most_correspondences_first`, `bundle_adjust_point_subset`
  and `bundle_adjust_point_subset_at_focals`, and for a start from two images
  `estimate_essential_rays`, `decompose_essential_rays` and
  `factorize_affine`, with `triangulate_points_from_observations` to place
  points.

## Rules every step follows

- **One step, one core call.** A step calls one core function, or a short
  sequence fixed in its spec, and shows that function's options with their
  core defaults. It adds no policy of its own: no thresholds of its own, no
  retries, no hidden fallbacks. Where a pipeline would choose an option, the
  person chooses it.
- **Every step is an edit.** A step that changes a reconstruction installs its
  result as the node's next version, so *Undo* steps back out of it
  ([../gui/document-model.md](../gui/document-model.md)).
- **Every step reports what it did** in the Action Log, with the numbers the
  core function returns: inliers, residuals, how many points were placed, how
  many images were registered, and why the others were not.
- **Every step is on the MCP endpoint** under its own tool name, so an agent
  can drive the same experiment a person does.
- **A refusal names what is missing**, as the existing edits' refusals do: no
  posed image, too few shared clusters, no clusters file.
- **Read-only measurements come before the step that acts on them.** Where a
  core function scores something a step then acts on (the next-best-view
  counts, an image's inlier fraction at its pose), the score is visible on its
  own first, so the person can see what the step will see.

## 1. Workspaces in the scene graph

Every `.sfmr` records its workspace, and almost everything a step reads
belongs to the workspace rather than to one reconstruction: the `.sift` files,
`camera_config.json`, the `.matches` files a reconstruction's clusters
file is chosen from. The scene graph shows that.

- **The tree's top level depends on how many workspaces are open.** With one
  workspace, the top level is its reconstructions, as now, and the window title names the workspace. With two or more, each
  workspace is a top-level row and its nodes are nested under it. Opening a
  second workspace moves the existing rows under their workspace's row, and
  closing it moves them back.
- **Nothing is keyed on a row's position.** Selection, expansion, focus and
  the MCP endpoint's addressing are keyed on the node, so a change of nesting
  moves rows without changing what is selected or what a tool call names.
- **A workspace row** has a visibility toggle for all its nodes, its path as
  hover text, and *Close Workspace*. It has no transform: reconstructions in
  one workspace are not necessarily in one frame (a ground truth and a raw
  solve, for example), so transforms stay per node.
- **File › Open Workspace...** opens a workspace directory with nothing
  loaded from it. **File › Open...** on a `.sfmr` file opens its
  workspace too, when it is not open yet.
- **File › New Workspace...** picks an image directory, then runs `sfm ws
  init`, SIFT extraction and cluster matching with cluster patches as
  background operations
  ([../gui/background-tasks.md](../gui/background-tasks.md)), each with its
  options shown and its progress reported.
- **The workspace a command acts in** is the workspace of the selected or
  focused node. With one workspace open the question never comes up. With
  several, a command that creates something (*New Reconstruction*, *Open...*'s
  default directory, *Save As*'s default directory) uses the selected node's
  workspace and asks only when no selection settles it.
- **A file whose recorded workspace cannot be found** goes under a *No
  workspace* row. Steps that read workspace files are greyed for it, with the
  reason as hover text.

## 2. A reconstruction's clusters file

A reconstruction node can hold one cluster-patches `.matches` file, its
**clusters file**, loaded as a child of the node in the Scene tree. It takes the
place of today's cluster-patches index file
([../gui/index-files.md](../gui/index-files.md)), which lives at the fixed path
`<stem>-cluster-patches.matches` beside the `.sfmr`, opens on sight, and is
current only when its image table is the node's row for row and it records the
content hash of the SIFT index open beside the node. The association stays a
one-to-one tie between a reconstruction and a clusters file; what changes is
that the person chooses the file, and that its state is judged from the `.sift`
files.

- **What loads.** *Load Clusters File...* on a reconstruction node loads a
  `.matches` file as its clusters file, replacing the one it held. The file
  loads when its backbone is clusters and it has the cluster-patches section.
  Any other file is refused with one sentence naming what it is: a pairwise
  backbone, or clusters with no cluster-patches section. *Unload Clusters File*
  removes it. Over MCP these are tools on the node.
- **Building one.** *Build Cluster Patches* runs what *Build Index Files* runs
  for the cluster patches today, writes the file to a path the person chooses,
  defaulting to the workspace's clusters file, and loads it as the node's
  clusters file.
- **Reopening.** Opening a `.sfmr` loads `<stem>-cluster-patches.matches`
  beside it when that file exists, and otherwise the workspace's clusters file
  when that exists, unless another node already holds the file: then the node
  opens with no clusters file, and the Action Log row of the open names the
  node that holds it. A file at any other path is loaded by hand each session;
  nothing records the choice.
- **Image matching.** A `.matches` file lists its images by name, and the
  steps that read its clusters map them onto the reconstruction's images by
  name, as `MatchesClusters` already does. A member in an image the
  reconstruction does not have is shown as such, and the steps skip it. The
  file's image table need not be the reconstruction's.
- **Current and stale, by `.sift` content.** A `.matches` file records each of
  its images' `.sift` content hash
  ([../formats/matches-file-format.md](../formats/matches-file-format.md)
  § "3. Images", `sift_content_hashes`). A clusters file is current when every
  image it shares with the reconstruction by name has the `.sift` content hash
  on disk that the file records, and stale otherwise, with a sentence naming
  the first image that differs. This replaces the chain of tests through the
  SIFT index's hash, and a file the command line wrote reads as current under
  it.
- **The steps that read clusters** (*Resect Image*, *Create Track Here*,
  *Triangulate Clusters*, the cluster table) read the node's own clusters file,
  so none of them asks which file. Each refuses when there is none, naming
  *Build Cluster Patches* and *Load Clusters File...*, or when it is stale,
  naming the image that differs.
- **A file is loaded under one reconstruction at a time.** Loading a clusters
  file that another node already holds is refused, naming that node, so two
  copies of one file are never edited and saved over each other. *Unload
  Clusters File* on the node that holds it frees it. Two paths name the same
  file when they resolve to the same canonical path. A step that reads
  clusters on a node without a clusters file names the node holding the
  workspace's file, when one does, in its refusal.
- **The workspace's clusters file is the default.** A reconstruction with no
  clusters file of its own loads the workspace's (§ "The workspace's index
  files"), so a reconstruction saved under a new name, such as a new `_v##`
  version, keeps its clusters. A `<stem>-cluster-patches.matches` beside the
  `.sfmr` is loaded in preference to it, so a file built for one reconstruction
  still opens with it.

### The workspace's index files

Today a reconstruction's SIFT index lives at `<stem>-sift-index.kdf` beside
the `.sfmr`, and is current only when its image table is the node's, row for
row ([../gui/sift-index.md](../gui/sift-index.md)). A reconstruction saved
under a new name leaves its index behind, so every new version of a `.sfmr`
needs its index adopted by hand or built again. The index describes the
workspace's `.sift` files, not one reconstruction, so it moves to the
workspace, and the clusters file built from it moves with it.

- **Where they live.** A workspace's index files are under
  `<workspace>/indexes/`, named after the last component of the feature folder
  the `.sift` files are in: `<feature_type>-<hash>-sift-index.kdf` and
  `<feature_type>-<hash>-cluster-patches.matches`. A workspace whose
  reconstructions use two feature settings has a pair for each.
- **What they cover.** *Build Index Files* builds the index over every image
  of the workspace that has a `.sift` file under that feature folder, and the
  clusters file from that index. It is offered on a reconstruction node and,
  with § 1, on the workspace row.
- **Current for a reconstruction, by name.** The index is current for a
  reconstruction when every one of the reconstruction's images is in the
  index's image table by name, with the `.sift` content hash on disk that the
  index recorded. It is stale otherwise, naming the first image missing or
  changed. Images the reconstruction does not have are not a discrepancy, and
  neither is a change to their `.sift` files.
- **Searches see only the reconstruction's images.** Today an index over more
  images than the node's is stale, because the descriptors of the other images
  would take places among the nearest neighbours that the node's own images
  should have had ([../gui/sift-index.md](../gui/sift-index.md) § "none,
  current, stale"). A search of the workspace's index passes the
  reconstruction's images as a filter, so a descriptor of any other image is
  skipped during the search and takes no place in the answer. This needs a
  filtered search in core's k-d forest
  ([../core/features/lazy-kdforest-query.md](../core/features/lazy-kdforest-query.md)),
  which it does not have today. Matches are mapped from the index's image
  table to the reconstruction's by name.
- **Nothing lives beside the `.sfmr` by default any more.** An index at the
  old `<stem>-sift-index.kdf` path is not looked for. *Open...* on the index
  row still adopts a file from any path, for the session.

### The cluster table

A panel built the way [Track Table](../gui/track-table.md) is: one row per
cluster of the selected reconstruction's clusters file, drawing only the rows
on screen.

- **Columns:** member count, the number of distinct images, the reference
  image, the reference member's position, member statuses (counts by
  `member_status`), the median and lowest achieved ZNCC, how many of the
  cluster's images are posed in the reconstruction, and whether the cluster is
  already a point there.
- **Filtering and sorting** on every column, with the query held as panel
  state as Track Table's is.
- **Hover and selection** cross into Image Detail, which draws the hovered or
  selected cluster's members in each image, and into the 3D view, which draws
  the rays from each posed member's camera.
- **Row actions:**
  - *Put on Bench*: the cluster goes onto the reconstruction's bench at the
    cluster stage, where the existing bench steps take over.
  - *Add to Reconstruction*: the selected clusters are triangulated into the
    reconstruction in one step (§ 4, *Triangulate Clusters*).

### Saving clusters made by hand

A cluster made or edited on the bench has a home: the reconstruction's
clusters file.

- **Commit to Clusters** writes the bench's cluster-stage item into the
  clusters file as a new cluster, or over the cluster it was taken from. The
  bench item stays on the bench until it is discarded.
- **The clusters file is part of the node's version.** A version of a node is
  today the reconstruction value and the bench as it stood
  ([../gui/bench.md](../gui/bench.md)); it becomes those two and the clusters
  file's value. One *Undo* walks all three, so a commit to the clusters is
  undone like any other step, and no step crosses two histories.
- **Saving.** The clusters file has its own unsaved-changes marker on its row.
  *Save* on the node writes whichever of the two files changed. *Save Clusters
  File As...* writes it to a new path and makes that the node's clusters file.
- **New Clusters File...** on a reconstruction node makes an empty
  cluster-patches `.matches` file with the reconstruction's images as its image
  table, and loads it as the node's clusters file.

## 3. A reconstruction with images and no poses or cameras

- **The `.sfmr` format spec states the rule core already follows:** an image
  whose rotation or translation has a non-finite component has no pose. It
  states no ray and has no camera centre. Its observations are stored like any
  other image's, and a step that needs a ray leaves them out, as bundle
  adjustment already does
  ([../core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)
  § "What goes into the solve"). The reader and writer accept such rows today:
  a copy of the seoul_bull ground truth with every pose set to NaN writes,
  reads back and loads.
- **An image can have no camera.** Today every image names a camera by index,
  and a file with no cameras is possible only with no images: a copy of the
  seoul_bull ground truth with its one camera removed is refused by the
  writer (`camera index 0 out of range`, checked for each observation's
  keypoint), and core reads `cameras[camera_indexes[i]]` throughout. A
  reconstruction made before the intrinsics are estimated has nothing to put
  there. The format gains a **no-camera index**, `u32::MAX` in
  `camera_indexes`, with the same standing as a non-finite pose:
  - An image with no camera has no pose and no observations. The writer and
    reader refuse a no-camera image with a finite pose or an observation.
  - `camera_count` may be 0 with images present.
  - Core gives one accessor, the image's camera as an `Option`, and every
    reader of an image's camera goes through it. A step that needs the camera
    refuses an image without one, naming it, as a step that needs a pose
    refuses an unposed image.
  - This is a format change, so it brings a version change, the reader's
    conversion and `sfm ws upgrade` support
    ([../formats/format-versions.md](../formats/format-versions.md)).
  - The other way to say "unknown camera", a camera whose intrinsics are NaN,
    is not taken: every image would still name a camera, but NaN would flow
    into every computation that reads one, where the no-camera index stops at
    the one accessor.
- **New Reconstruction** (on a workspace row, and on File) makes a node
  holding a chosen set of the workspace's images, every one without a pose,
  with no points. The images default to all of the workspace's images that
  have `.sift` files. The cameras come from the workspace's camera
  configuration or `.camrig` files, as `sfm solve` finds them. An image they
  give no camera for has none, and *Estimate Intrinsics* (§ 4) gives it one.
- **Add Images** adds more of the workspace's images to a reconstruction,
  without poses. The core edit it calls, and the camera each image is read
  through, are
  [../core/reconstruction/add-images.md](../core/reconstruction/add-images.md).
- An unposed image draws no frustum. The Image Browser shows it with a mark
  saying it has no pose, and the tree groups it under *Camera Images* with the
  others.

## 4. The steps

Each step lives on the menu of what it acts on: an image, a selection of
images, a reconstruction node, or a cluster table selection. Each is also an
MCP tool.

| Step | Acts on | Core functions | What it does |
|---|---|---|---|
| *Estimate Intrinsics* | a reconstruction, or a selection of its images | `estimate_intrinsics_from_matches` (the focal vote) | Estimates a focal length and camera model, pinhole or equidistant fisheye, from the clusters file alone, with no poses needed, as `sfm estimate-intrinsics` does. Shows the vote's report. On images with no camera it adds the camera and assigns it; on images that have one it opens the estimate as a camera model proposal in the Camera Intrinsics panel ([../gui/camera-intrinsics.md](../gui/camera-intrinsics.md)), which the person accepts or not. |
| *Set Camera* | a selection of images | none | Assigns a camera the person enters (model, focal length, principal point), or one of the reconstruction's cameras, to the selected images. For images with no camera, or to try a value by hand. |
| *Start from Two Images* | two unposed images | `estimate_essential_rays`, `decompose_essential_rays`, then `triangulate_points_from_observations` | Estimates the relative pose from the clusters the two images share, gives the first image the identity pose and the second the decomposed pose with a unit baseline, and triangulates the shared clusters. Shows the essential-matrix inlier count and the four decompositions' scores. |
| *Start from Images (Affine)* | three or more unposed images | `factorize_affine`, then `triangulate_points_from_observations` | Poses the images from an affine factorization of the clusters they share. |
| *Resect Image* | one image, posed or not, or a selection of images | `resect_images` | The existing edit, extended to unposed images (§ "Resect Image on an unposed image"). |
| *Resect Next Images* | a reconstruction | `resect_images_most_correspondences_first` | Poses up to a chosen number of unposed images, most correspondences first, and reports each image's outcome. |
| *Triangulate Clusters* | a reconstruction's clusters file, or a cluster table selection | `triangulate_unplaced_points` | Adds a point for each chosen cluster with at least two posed members whose triangulation passes the function's gates. Reports how many were placed and why the rest were not. |
| *Bundle Adjust* | a reconstruction | `bundle_adjust_point_subset` | The existing edit, with the point subset's options added: the budget, the observations per image, and the order. |

Read-only measurements, shown where the person decides the next step:

| Measurement | Where it shows | Core function |
|---|---|---|
| Next-best-view count | a badge on the Image Browser thumbnail and the image row's hover text in the Scene tree, for every unposed image | `count_observations_of_finite_points` |
| Inlier fraction at the current pose | the same two places, for every posed image | `pose_inlier_fraction` |
| Inlier fraction across focal lengths | a plot in the *Bundle Adjust* dialog, for a chosen set of focal lengths | `bundle_adjust_point_subset_at_focals` |

### Resect Image on an unposed image

*Resect Image* already estimates an image's pose from the reconstruction's
points and the clusters of the node's cluster-patches file, with the image's own
contribution to the structure held out. For an unposed image there is nothing
to hold out: an unposed image is in no triangulation, so step 2 of the
mechanism ([../gui/edits/resect-image.md](../gui/edits/resect-image.md) §
"Held-out structure") changes no point. Everything after it applies as it
stands, so registering an image is the same edit, not a second one.

What changes:

- **Core's `resect_images` accepts unposed targets**, and so does its binding
  `sfmtool.geometry.resect_images`. Its mechanism is specified in
  [../gui/edits/resect-image.md](../gui/edits/resect-image.md) §
  "Mechanism". `ResectImageError::NotPosed`
  goes away. The rule that at least three non-target images are posed stays.
- **The image menu stops greying the entry for an unposed image.** The other
  two conditions stay: three other posed images, and a current clusters
  file.
- **A refused unposed target stays unposed**, where a refused posed target
  keeps its stored pose.
- **The report says the image was registered** in place of the rotation and
  translation deltas, which need a stored pose. The Action Log row reads
  `Resected {image} ({label}): registered, inliers {k}/{n} ({f}), {m}
  re-triangulated`.
- **Step 4 is unchanged.** The points the newly posed image observes are
  re-triangulated with its observations included, as for a posed target.

*Resect Next Images* stays a separate step because it is a different
operation: it chooses which images to resect, in an order, resects them one
after another with the points each one places available to the next, and holds
nothing out.

Composites, such as growing until no image registers, come later. Each will be
a core composite built from these steps, offered beside them, once the seed
pipeline's rules settle.

## Order of work

Each item is one or more pull requests, and each leaves the viewer usable.

1. The workspace's index files: their place under `<workspace>/indexes/`,
   current for a reconstruction by name, and the filtered search in core's k-d
   forest. It stands alone and fixes the index lost on every new version of a
   `.sfmr`, so it goes first.
2. The `.sfmr` format: the statement on unposed images with a round-trip test,
   and the no-camera index with its version change.
3. *New Reconstruction*, *Add Images*, *Estimate Intrinsics*, *Set Camera*,
   and the drawing of an image with no pose or no camera.
4. The clusters file, replacing the cluster-patches index file: loading,
   current and stale by `.sift` content, and the existing steps (*Resect
   Image*, *Create Track Here*) reading it.
5. *Resect Image* on unposed images, *Resect Next Images*, *Triangulate
   Clusters*, and the next-best-view count. With these and *Bundle Adjust*, a
   person can grow a reconstruction that has a start.
6. *Start from Two Images* and *Start from Images (Affine)*.
7. The cluster table, with *Put on Bench* and *Add to Reconstruction*.
8. *Commit to Clusters*, with the clusters file in the node's version.
9. Workspaces in the scene graph, *Open Workspace* and *New Workspace*.

After the index files, the order puts the steps first, since they are what people experiment with,
and the workspace work last, since until it lands the command line sets up
workspaces.

## Non-goals

- A one-click solve in the viewer. `sfm solve` remains that.
- The seed pipeline's policy (its focal scan, release ladder and gates) as
  viewer steps. Its pieces that are core functions are exposed; its policy is
  not.
- Editing pairwise `.matches` files, or clusters without cluster patches.
- Rigs. Registering a rig frame as one pose needs a multi-camera resection,
  which core does not have.

## Open questions

- **The workspace's images.** "Every image of the workspace that has a `.sift`
  file" needs a way to list a workspace's images. The command line's image
  ranges and named lists
  ([../workspace/named-image-lists.md](../workspace/named-image-lists.md)) list
  images by argument; is there one walk of the workspace that every caller
  shares, or does the build take its images from the reconstruction and grow
  the index when a later reconstruction needs more?
- **The camera for a new reconstruction.** When neither the camera
  configuration nor the image metadata gives a focal length, should *New
  Reconstruction* refuse, or start from a default focal and leave it to *Bundle
  Adjust* and the focal plot?
- **Scale after a start from two images.** A unit baseline is the simplest
  choice. A workspace with measurements or GPS could set the scale instead, as
  a separate step.
