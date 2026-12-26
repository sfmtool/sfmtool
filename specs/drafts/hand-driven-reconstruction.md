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
[../gui/track-table.md](../gui/track-table.md),
[../gui/mcp-server.md](../gui/mcp-server.md),
[../core/bench/editable-track.md](../core/bench/editable-track.md),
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
content hash of the SIFT index open beside the node. A node still holds at
most one clusters file; what changes is that the person chooses the file, that
several nodes can hold the same file, and that its state is judged from the
`.sift` files.

The viewer reads a clusters file and never writes one, other than by building
it. It is the pool of clusters the matching found on its own: a person browses
it in the cluster table and copies from it. A cluster that a person makes,
edits or decides to keep goes into the reconstruction itself, as an unplaced
point (§ 5), so the clusters a person has judged and the points they have
placed are in one file and one history.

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
  when that exists. A file at any other path is loaded by hand each session;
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
  naming the image that differs. *Resect Image* greys its `TracksAndClusters`
  source instead (§ "Resect Image's options"), and *Triangulate Clusters* on
  the reconstruction's own unplaced points (§ 5) reads no clusters file.
- **Several nodes can hold one file.** The viewer does not write a clusters
  file it has loaded, so two nodes holding the same file cannot write over each
  other's changes, and every reconstruction of a workspace can hold the
  workspace's file at once.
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

The maintainer has since decided that an index is identified by its set of
images, so for the SIFT index the key and place in
[workspace-cache.md § "The SIFT index per workspace"](workspace-cache.md#the-sift-index-per-workspace)
stand in place of the ones below. The index is in `<workspace>/.sfm-sift-indexes/`,
and it serves only a reconstruction with exactly its images, so the
index over the whole workspace and the filtered search below are not chosen. The
cluster-patches file that *Resect Image* reads is decided too: it is derived as the
index is, into `<workspace>/.sfm-cluster-patches/`, for exactly the images it was
made over
([workspace-cache.md § "The cluster patches per workspace"](workspace-cache.md#the-cluster-patches-per-workspace)),
in place of the chosen file of § 2. Adding images a few at a time then builds both
files again at each run that asks, a cost that
[workspace-cache.md § "Which reconstructions share one"](workspace-cache.md#which-reconstructions-share-one)
gives. Whether a person can also give a node a file
of their own is open there. The maintainer has also decided that a run builds a missing
index itself, and that *Build Index Files* is removed once every step that reads the
files can build them.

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
  - *Add Unplaced*: the selected clusters are copied into the reconstruction
    as unplaced points (§ 5), each with its kept members as its observations,
    in one step and with no gate: no triangulation, no residual rule and no
    count of posed members. An image in which a cluster has two or more kept
    members is left out of that point, since a point observes an image at
    most once, and the Action Log row counts the images left out this way. A
    cluster left with fewer than two images is not copied, and is counted.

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
  without poses, and the viewer shows an image with no pose by a mark in the
  Image Browser and no frustum. Both are built:
  [../gui/edits/add-images.md](../gui/edits/add-images.md).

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
| *Resect Image* | one image, posed or not, or a selection of images | `resect_images` | The existing edit. On one image, posed or not, it is built (§ "Resect Image on an unposed image"); a selection of images is to come. Its options are shown (§ "Resect Image's options"). |
| *Set Starting Pose* | one unposed image | none | Gives the image a pose the person chooses: the pose the 3D view is seen from, or the pose of a posed image they name. Moves nothing else (§ "A starting pose"). |
| *Resect Next Images* | a reconstruction | `resect_images_most_correspondences_first` | Poses up to a chosen number of unposed images, most correspondences first, and reports each image's outcome. |
| *Triangulate Clusters* | a reconstruction's clusters file, a cluster table selection, or the reconstruction's own unplaced points | `triangulate_unplaced_points` | Adds a point for each chosen cluster with at least two posed members, or places each chosen unplaced point with at least two observations in posed images, at the least-squares point of those rays; the function applies no cheirality, angle or reprojection test ([../core/geometry/growth-steps.md](../core/geometry/growth-steps.md)). Reports how many were placed and why the rest were not. |
| *Bundle Adjust* | a reconstruction | `bundle_adjust_point_subset` | The existing edit, with the point subset's options added: the budget, the observations per image, and the order. |

Read-only measurements, shown where the person decides the next step:

| Measurement | Where it shows | Core function |
|---|---|---|
| Next-best-view count | a badge on the Image Browser thumbnail and the image row's hover text in the Scene tree, for every unposed image | `count_observations_of_finite_points` |
| Cluster support | beside the next-best-view count, for every unposed image | a core function beside `resect_images` that applies its cluster rules and stops before the estimate (§ "Cluster support") |
| Inlier fraction at the current pose | the same two places, for every posed image | `pose_inlier_fraction` |
| Inlier fraction across focal lengths | a plot in the *Bundle Adjust* dialog, for a chosen set of focal lengths | `bundle_adjust_point_subset_at_focals` |

### Resect Image on an unposed image

*Resect Image* on an unposed image is built: the same edit gives the image its
first pose, from the clusters of the node's cluster-patches file, and its
Action Log row says `registered` in place of the rotation and the translation
([../gui/edits/resect-image.md](../gui/edits/resect-image.md) § "An unposed
target").

*Resect Next Images* stays a separate step because it is a different
operation: it chooses which images to resect, in an order, resects them one
after another with the points each one places available to the next, and holds
nothing out.

Composites, such as growing until no image registers, come later. Each will be
a core composite built from these steps, offered beside them, once the seed
pipeline's rules settle.

### Why an added image may not register

Two photographs added with *Add Images* to a reconstruction of 34 posed images
(16320×12240 px photographs, embedded patches) show what the viewer lacks
today. *Resect Image* refused both.

- `20261122_155004.jpg` was refused with "inlier fraction 0.13 below the 0.30
  gate". Its estimate from the clusters alone was the same pose, to within
  0.02 scene units, for every seed and every `max_cluster_residual_px` tried,
  and the gate alone refused it. Given that pose outside the viewer, *Add
  Image to Tracks* joined 36 tracks; a resection from those tracks and the
  clusters gave 0.16 and was refused, and one from the tracks alone gave 0.42
  and was accepted, 0.12°
  from the clusters' pose, with a median residual of 1.5 px afterwards. In
  the viewer none of that was possible: *Resect Image* always uses
  `TracksAndClusters`, and the gate is over all pairs (`finite_estimate` in
  [resect_images.rs](../../crates/sfmtool-core/src/geometry/resect_images.rs)),
  so clusters that disagree with a pose lower its inlier fraction below the
  gate even where the tracks agree with it; *Move Camera* refuses
  an image with no pose ([../gui/edits/move-camera.md](../gui/edits/move-camera.md));
  and *Add Image to Tracks* needs a pose
  ([../gui/edits/add-image-to-tracks.md](../gui/edits/add-image-to-tracks.md)).
- `20261122_155155.jpg` was refused with "the best pose hypothesis has 3
  inliers (8 needed)". It shares its view with the posed image
  `20261122_155149.jpg` through 721 clusters on a stair balustrade, where the
  reconstruction has no points, and only 4 of those clusters have a member in
  a third, posed, image. A cluster gives a pair only through two non-target
  posed images ([../gui/edits/resect-image.md](../gui/edits/resect-image.md)
  § "Correspondence sources"), so 4 is all the clusters could give. A cluster the
  person made on the viewer's bench, on a part of the scene that 155149 and
  another posed image see, could not be upgraded to a track: the track stage's evaluation and fit need a
  posed view for every observation (`EvaluateError::NoView` and
  `FitError::NoView`, "An observation names an image no decoded, posed view
  was supplied for"). So an image like this cannot be resected by hand today.

PR #1671 records these as findings. The rest of this section, and § 5, are
what this draft does about them: the options *Resect Image* reads are shown, a
person can give an image a starting pose, a count says which images the
clusters support, and the tracks a person builds can hold observations in
unposed images.

### Resect Image's options

*Resect Image* follows the rule "One step, one core call": choosing it opens
a dialog with `resect_images`'s options at their core defaults, and *Resect*
runs it. The options are the source, `Tracks` or `TracksAndClusters`
(`ResectSource`); `accept_gate` (0.30), `min_obs` (8) and `seed` (0)
(`ResectOptions`); and `max_cluster_residual_px` (1.5), which is greyed under
`Tracks`, since only `TracksAndClusters` reads it (`ResectImageOptions`). The
MCP tool `resect_camera_image` takes the same options as optional arguments,
with the same defaults.

- **The source defaults to `TracksAndClusters`** when the node's clusters file
  is current, and to `Tracks` otherwise. `Tracks` means the reconstruction's
  own tracks, which with § 5 include its unplaced points, and nothing from the
  clusters file.
- **A missing or stale clusters file no longer greys the entry.** It greys
  `TracksAndClusters` in the dialog, with the file's state as the reason. This
  amends [../gui/edits/resect-image.md](../gui/edits/resect-image.md)
  § "Invocation", whose rule 2 greys the entry and whose sentence "A missing
  or stale file is never replaced by the tracks alone" becomes: the step never
  replaces one source with another on its own; the person chooses `Tracks`.
- **The Action Log row names the source and the gate** it ran with, so a row
  accepted at a lowered gate says so.

No "register anyway" choice is added. Once the gate is an option, accepting
an estimate the default gate refuses is the person setting `accept_gate`, in
the step's own terms, and the row says which gate it passed.

### A starting pose

*Set Starting Pose* gives an unposed image a pose the person chooses, so that
the steps that need a pose can run on it. It is on the image menu, greyed on a
posed image (*Move Camera* moves a posed one), and offers two poses: the 3D
view's camera as it stands, or the pose of a posed image the person names, for
example the neighbour the image was taken beside. It changes the image's
rotation and translation and nothing else: no point moves, and no observation
is added. It is an edit, so *Undo* takes the pose away again. Over MCP it is
`set_camera_image_starting_pose`, with the pose given as a rotation and a
translation or as the name of a posed image.

After it, the image is posed, so *Move Camera* can bring it closer by eye
with its photograph as the background, *Add Image to Tracks* adds the
observations the patches find at that pose, and *Resect Image* with `Tracks`
estimates the pose from those observations; on the finite path the starting
pose is not an input to the estimate. *Add Image to Tracks* is the
independent check: the starting pose only says where to look, and each
observation it adds is placed by the patch's appearance in the photograph, so
a resection from them that clears the gate is evidence that the pose is
right. A starting pose that is too far off finds few observations, or ones
that agree on no pose, and the resection is refused. This is the path
`20261122_155004.jpg` took outside the viewer, where its starting pose was the
clusters' estimate taken at a gate of 0.

### Cluster support

The next-best-view count, `count_observations_of_finite_points`, counts the
image's observations of finite points, so it reads 0 for every image *Add
Images* added, whatever the clusters say about it. Beside it, every unposed
image shows its **cluster support**:

- the number of cluster pairs it would have under `TracksAndClusters`: its
  clusters that pass the four rules of
  [../gui/edits/resect-image.md](../gui/edits/resect-image.md)
  § "Correspondence sources", with this image as the only target. This is
  `resect_images`'s cluster pass with the estimate left out, as a core
  function of its own beside it, so the count and the step cannot disagree;
- the posed image it shares the most clusters with, and how many, whether or
  not those clusters pass the rules.

The second line is what *Resect Image*'s refusal of an unposed target already
names, with how many of those clusters reach no other posed image
([../gui/edits/resect-image.md](../gui/edits/resect-image.md) § "An unposed
target"); the count shows it before the step is tried, for every unposed
image at once.

For `20261122_155155.jpg` the second line reads 721 clusters through
`20261122_155149.jpg` against a first line of at most 4, which tells the person
both that the clusters cannot register it and where to build tracks that can
(§ 5, "Hybrid tracks on the bench"). It is read-only and computed when the
node's clusters file is current; with no current file it shows nothing, with
the file's state as hover text.

## 5. Clusters in the reconstruction

A cluster that a person keeps is stored in the `.sfmr`, beside the points:
a placed point is a patch, a cluster is a point that has no position yet, and
a track can hold both kinds of observation, some in posed images and some in
unposed ones. All three live in one format, one edit history and one bench,
and the clusters file stays the pool they are copied from (§ 2).

### Unplaced points

- **A point whose position has a non-finite component has no position.** It
  is an **unplaced** point, the word growth already uses for such a row
  ([../GLOSSARY.md](../GLOSSARY.md), "placed / unplaced"); every
  other point is **placed**, as a position or as a direction. This is the rule
  for images in § 3: an image with a non-finite pose has no pose. A writer
  stores an unplaced point as `NaN` in all four of `positions_xyzw`'s
  columns, with one bit pattern, so equal content has equal bytes. Today the
  format refuses any non-finite coordinate
  ([../formats/sfmr-file-format.md](../formats/sfmr-file-format.md)
  § "`points3d/positions_xyzw.{N}.4.float64.zst`"), and `verify_sfmr` reports
  one.
- **Its observations are its cluster members**: each one an image and a
  keypoint, the member's refined position. Only kept members are written,
  each image at most once, and no per-observation status is stored: a
  rejected or unevaluated member is not a claim about the world, and a member
  the person wants to keep out is left out. The point's reference observation
  (`tracks/reference_observations`) names the cluster's reference member.
- **Its per-point columns hold what a point with no patch holds**: zero patch
  frame and bitmap rows, no patch surface, a zero normal, a reprojection error
  of `0.0` (no observation projects), the free constraint, and the colour of
  the photograph at the reference member's keypoint.
- **Each of its observations stores its own affine shape**, in a new
  per-observation column. For a placed point with a patch frame, seen by a
  posed image, the shape is not stored: it is derived from the patch frame at
  the observation's anchor
  ([../formats/sfmr-file-format.md](../formats/sfmr-file-format.md)
  § "Deriving keypoint shape, scale, and orientation"). That derivation needs
  a position and a pose as well as the frame, so it gives nothing for an
  observation of an unplaced point or an observation in an unposed image, and
  those are the
  observations whose shapes are stored. The column follows
  `points3d/underived_normals_xyz`: `tracks/underived_keypoint_shapes`, `K`
  rows, the `k`-th row the shape of the `k`-th such observation in
  observation order, absent when there are none. A row is that rule's matrix
  `A`, the projected half-axes in pixels with the patch frame's chirality,
  so a reader turns it into a cluster seed exactly as the bench's downgrade
  turns a derived shape into one
  ([../core/bench/editable-track.md](../core/bench/editable-track.md)
  § "Moving between the stages"). When an image gains a pose, its
  observations of placed points no longer have a stored shape: a writer
  derives theirs from the frame, and the next bench evaluation measures them
  against it.
- **This is a format change**: a new version, the reader's conversion of the
  older versions (which hold no unplaced point and no stored shape), `sfm ws
  upgrade` support, the format spec's sections and tests, as
  [../formats/format-versions.md](../formats/format-versions.md) § "What a
  version change consists of" says. The top-level metadata gains
  `unplaced_point_count` beside `infinity_point_count`.

### What reads points

Every reader of a reconstruction's points handles an unplaced point, as
every reader handles a point at infinity
([../STANDARDS.md](../STANDARDS.md#points-at-infinity-are-supported)): it
uses it where it can and skips it visibly, with a count, where it cannot. Core
gives one accessor, `Point3D::is_placed` beside `Point3D::is_at_infinity`,
and a placed-point mask over the point set, as `SfmrImage::is_posed` is the
one rule for a stored pose, so the test is written once. The readers to go
through, by area:

- the patch frame and bitmap rendering, normal estimation and derived
  normals, the patch surface, and observation readings;
- the 3D renderer, which draws nothing for an unplaced point, and Image
  Detail, which draws its observations as cluster members are drawn, with
  their affine shapes;
- the Track Table, whose geometric columns (position, distances, errors,
  angles, depth) are empty for an unplaced point, with a placed / unplaced
  column to filter on ([../gui/track-table.md](../gui/track-table.md));
- reprojection errors and their RMS, depth statistics, and the scene's
  bounds and centroid;
- bundle adjustment, which leaves an unplaced point out, as the growth
  kernel already does for its unplaced rows;
- the triangulation and retriangulation edits, *Add Image to Tracks* and
  *Resect Image* (§ "How the steps read them");
- export to COLMAP, which writes no unplaced point, and conversion to and from
  `pycolmap`;
- the `xform` filters and transforms (a transform leaves an unplaced point as
  it is; a filter on position or error keeps or drops it by a stated rule),
  alignment and merging, and point IDs.

### Hybrid tracks on the bench

A track-stage track may hold observations in unposed images. Such an
observation is a **hybrid** observation, and it is measured the way a cluster
member is: it has a seed pixel and an affine shape, refined in 2D against a
template cut around the track's reference, with its ZNCC, its shift from the
seed and a status. The track's fit, triangulation, normal estimation and patch
surface skip it, and evaluation reads it without a pose, so the evaluation's
and the fit's `NoView` refusals name only an observation in a posed image with
no decoded view. The reference is never a hybrid observation. Its verdict
rests on appearance alone, so the bars judge it by its ZNCC, and a pin by the
person is what makes one trustworthy; Track View shows the hybrid rows apart
from the others. When the image gets a pose, the next evaluation measures the
observation as an ordinary one, against the patch.

- **Seeds** come from a descriptor search, which already gives each image it
  finds an affine warp and so a seed pixel and shape
  ([../core/bench/editable-track.md](../core/bench/editable-track.md)
  § "Searching the SIFT index"), or from a pixel the person names in
  the unposed image's photograph. A geometry search does not find unposed
  images, since it projects the patch.
- **The commit** writes a hybrid observation as one of the point's
  observations: its keypoint, and with the format change its affine shape.
  It has no score against the bitmap, so its confidence and readings are
  written as not measured. The commit's floor of two `in` observations counts
  those in posed images, since those are what place the point.
- **A cluster-stage item may be committed**, writing an unplaced point with
  its `in` observations, their refined positions and shapes, and the
  cluster's reference as its reference observation. Today the commit refuses
  the cluster stage ([../core/bench/editable-track.md](../core/bench/editable-track.md)
  § "The commit"). Putting an unplaced point on the bench gives a cluster-stage
  item seeded from its keypoints and stored shapes.

For `20261122_155155.jpg`, a person puts a track on the bench where
`20261122_155149.jpg` and a second posed image see a surface, finds the
unposed image by descriptor search, pins the hybrid observation once its
template agrees, and commits. Eight or more such tracks that agree give
*Resect Image* the eight inliers its estimate needs.

### How the steps read them

- **Resect Image** needs no new source of pairs. A hybrid observation in the
  target is an observation of a placed point, which step 2 of
  [../gui/edits/resect-image.md](../gui/edits/resect-image.md) already
  re-triangulates from the non-target observations. An unplaced point needs
  two amendments to that spec. In step 2, an unplaced point any target
  observes with at least two non-target posed observations is re-triangulated
  from them as a finite point is, and gives a track pair; its held-out
  position is the estimate's input only, and in step 4 it stays unplaced, as
  a point at infinity keeps its stored direction, so *Resect Image* still
  places no point. And in § "Images without tracks", an image has tracks when
  it holds an observation of a placed point: an observation of an unplaced
  point ties the image to nothing that was triangulated. An unplaced point is
  read as a track, not as a cluster, so the member-agreement rule
  (`max_cluster_residual_px`) does not apply to it: the person who added or
  committed it has judged it, and a cluster that should face the rule stays
  in the clusters file. Under `Tracks`, then, the pairs are the
  reconstruction's own tracks and the clusters a person has put into it.
- **Triangulate Clusters** (`triangulate_unplaced_points`) acts on the
  `.sfmr`'s own unplaced points as well as on clusters from the clusters
  file: it writes only unplaced rows, which is what an unplaced point is.
- **The next-best-view count** reads observations of finite points, so an
  unposed image's hybrid observations count toward it, and an unplaced point's
  do not.
- **Bundle adjustment** leaves out hybrid observations, as it leaves out every
  observation in an unposed image
  ([../core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md)
  § "What goes into the solve").

## Order of work

Each item is one or more pull requests, and each leaves the viewer usable.

1. The workspace's index files: their place under `<workspace>/indexes/`,
   current for a reconstruction by name, and the filtered search in core's k-d
   forest. It stands alone and fixes the index lost on every new version of a
   `.sfmr`, so it goes first. The migration of
   [workspace-cache.md](workspace-cache.md#migration) takes its place, with no
   filtered search.
2. *Resect Image*'s options, *Set Starting Pose* and the cluster support
   count. None needs a format change, and the count reads the node's
   cluster-patches file as *Resect Image* does today. With them a person
   registers an image like `20261122_155004.jpg` in the viewer.
3. The `.sfmr` format: the statement on unposed images with a round-trip test,
   and the no-camera index with its version change.
4. *New Reconstruction*, *Estimate Intrinsics*, *Set Camera*, and the drawing
   of an image with no camera. (*Add Images* and the drawing of an image with no
   pose are built: [../gui/edits/add-images.md](../gui/edits/add-images.md).)
5. The clusters file, replacing the cluster-patches index file: loading,
   current and stale by `.sift` content, and the existing steps (*Resect
   Image*, *Create Track Here*) reading it.
6. *Resect Next Images*, *Triangulate Clusters*, and the next-best-view count.
   With these, *Bundle Adjust* and *Resect Image* on unposed images, which is
   built ([../gui/edits/resect-image.md](../gui/edits/resect-image.md) § "An
   unposed target"), a person can grow a reconstruction that has a start.
7. *Start from Two Images* and *Start from Images (Affine)*.
8. The cluster table, with *Put on Bench* and *Add to Reconstruction*.
9. Hybrid tracks on the bench, held in memory, with a commit that writes
   their observations as plain keypoints. This needs no format change: a file
   can already hold an observation in an unposed image
   ([../gui/edits/resect-image.md](../gui/edits/resect-image.md) § "An
   unposed target"), and its keypoint is only checked to be finite and inside
   the camera's frame
   ([../formats/sfmr-file-format.md](../formats/sfmr-file-format.md)
   § "`tracks/keypoints_xy.{M}.2.float32.zst`"). The shape the bench measured
   is not kept until the next item. With this a person resects an image like
   `20261122_155155.jpg` by hand.
10. Unplaced points and the `tracks/underived_keypoint_shapes` column, as one
    format change, with `Point3D::is_placed` and every reader of points going
    through it; then the cluster-stage commit, *Add Unplaced*, *Triangulate
    Clusters* on the reconstruction's own unplaced points, and *Resect Image*
    reading them.
11. Workspaces in the scene graph, *Open Workspace* and *New Workspace*.

After the index files, the order puts the steps first, since they are what people experiment with,
and the workspace work last, since until it lands the command line sets up
workspaces. The format change for unplaced points comes after the steps that
need none, so that a person can register the images that motivated it before
the format moves.

## Non-goals

- A one-click solve in the viewer. `sfm solve` remains that.
- The seed pipeline's policy (its focal scan, release ladder and gates) as
  viewer steps. Its pieces that are core functions are exposed; its policy is
  not.
- Editing pairwise `.matches` files, or clusters without cluster patches.
- Writing to a clusters file from the viewer, other than building one. A
  cluster a person keeps goes into the `.sfmr` (§ 5).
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
- **A pose from one correspondence.** With an affine shape stored for each
  observation of an unplaced point and of an unposed image, a correspondence
  carries more than a pixel: Köser and Koch's differential spatial resection
  (ECCV 2008) estimates a camera pose from a single local feature with its
  affine shape, given the patch's plane. Should *Resect Image*'s minimal
  sample use that where it has fewer than three finite pairs, as on an image
  with only a few hybrid observations?
- **Unplaced points and the member-agreement rule.** § 5 reads an unplaced
  point as a track, with no `max_cluster_residual_px` rule, because a person
  put it in the reconstruction. *Add Unplaced* copies many clusters in one
  step without judging each, so should *Resect Image* apply the rule to
  unplaced points that *Add Unplaced* wrote and no one has put on the bench
  since, which would need the point to record where it came from?
