# Index Files

A reconstruction's **index files** are the two files of its workspace that a bench
search reads: its **SIFT index**, a `.kdf` that holds every SIFT descriptor of its
images arranged for nearest-neighbour queries, and its **cluster patches**, a
`.matches` that holds those descriptors clustered into candidate tracks and each
cluster refined into a patch. The second is made from the first. The step that reads a
file builds it where the workspace has none, and nothing else in the viewer builds one.
The Scene tree shows both in one group. The index has a spec of its own,
[sift-index.md](sift-index.md); this one covers the pair, how they are built, the
cluster-patches file, and the edit that has the viewer extract the features of a
reconstruction made with another feature tool.

## Where the files live

The SIFT index is `<workspace>/.sfm-sift-indexes/<key>.kdf`, named by the images it is
of and the content of their `.sift` files
([sift-index.md](sift-index.md#where-the-file-lives)). The cluster patches are
`<workspace>/.sfm-cluster-patches/<key>.matches`, the key being 32 hex digits of what
the file is made from (§ "The key of the cluster patches"). So reconstructions of one
workspace with the same images share both files, and an edit that moves no image keeps
them. Both directories hold a `CACHEDIR.TAG`, as the mipmap directory does, so backup
tools can skip them, and both can be deleted: the next step that reads a file builds it
again. [`sfm ws clean`](../cli/workspace/ws-clean-command.md) deletes the files in both
that no `.sfmr` file in the workspace uses. The viewer
spells both paths in the platform's own separator, for the reason of
[sift-index.md](sift-index.md) § "Building one".

The cluster-patches file is a `.matches` file with a clusters section and a
cluster-patches section
([`../formats/matches-file-format.md`](../formats/matches-file-format.md)). It
holds what the two command-line steps write when they are run over the
node's index, which is how `scripts/track_at_pixel/dataset.py` makes one: `sfm
match --cluster`'s background-floor clustering run over the `.kdf`, then `sfm
cluster-patches`' refinement, both with their default options. Its image table is the
index's: the images that have a `.sift` file, in the index's order. Its consumers
match those to a reconstruction's by name
(`sfmtool_core::bench::MatchesClusters`).

### The key of the cluster patches

The key ([`ClusterPatchesKey`](../../crates/sfmtool-core/src/bench/cluster_patches/key.rs))
is the XXH3-128 of a record in canonical JSON, with its names sorted and no space:

```json
{
  "sift_index": "5d1f0c27a3e94b6d8f20c41b7e6a9d53",
  "clustering": { "d": 10, "alpha": 0.8, "min_size": 2, "max_leaf_checks": 128 },
  "refinement": { "radius": 6.0, "resolution": 25, "min_zncc": 0.85, "...": "..." },
  "mipmap_options": { "...": "..." },
  "matches_version": 10
}
```

- `sift_index` is the key of the index, which is of the images' names, the content of
  their `.sift` files and the `.kdf` format version. The index's file need not be there
  for the cluster patches to be found.
- `clustering` and `refinement` are the settings the build runs with, `refinement`
  every field of `ClusterRefineParams`. Nobody can change them in the viewer; they are in
  the key so that a release with other defaults makes a file of its own.
- `mipmap_options` are the workspace's, since the refinement reads levels of the
  photographs' pyramids and another filter gives other pixels. It is `null` where the
  reconstruction's directory is in no workspace.
- `matches_version` is the version of the `.matches` format that the build writes.

The file records the same object, as `matching_options.cluster_patches_key`. One whose
record does not give its own name, such as a renamed file, is taken as missing, with a
warning.

**What the key does not cover.** After each of these changes the file made before is
still found, until somebody deletes it:

- A photograph changed in place, with its `.sift` file left as it was, which keeps the
  index's key too.
- Other settings of the index's forest, which the index's key does not hold
  ([sift-index.md](sift-index.md#the-key)). The neighbour search is approximate, so an
  index with the same key and another forest can give slightly different clusters.
- A change of the build's code that changes no setting and no format version.

**Files beside the `.sfmr` are not read.** sfmtool up to 0.4.1 wrote
`<stem>-cluster-patches.matches` beside the reconstruction. The viewer neither looks for
such a file nor changes or deletes it, and says nothing of it. The row reads `none`
until a step builds the workspace's.

## What reads them

Four steps read the files. Each asks the workspace cache for them on its worker, as it
runs, and the cache builds what is missing, without a prompt: the `.sift` files of the
images that have none, then the index, then the cluster patches, each in a phase of its
own ([workspace-cache.md](../core/workspace/workspace-cache.md#the-cluster-patches)). The
builds can take minutes, so a run that has something to build when it is started is given
the slow queue ([background-tasks.md](background-tasks.md#two-queues)). A cancel stops the
step, which pushes no version, and keeps the files that are finished. When a run ends, the
node's rows look for what it built.

- **The descriptor search** (`search_bench_track_descriptors`, Track View's row
  menu) queries the SIFT index and reads no cluster patches, so it builds the index
  alone. With no index it has nothing to ask, and fails with the reason
  ([sift-index.md](sift-index.md) § "The search entry").
- **Create Track Here** (Image Detail's menu entry and its Control+Shift click,
  and `create_track_at_pixel` on the wire) reads both: the cluster patches for
  the track-at-pixel cascade's clusters member, and the SIFT index, with every
  image's `.sift` keypoints, for its constellation member
  ([bench.md](bench.md) § "Create Track Here"). It **needs** both, also where a member
  that reads neither would have built the track, so that what a run answers does not
  depend on whether the files could be had. Where it cannot have one it fails with the
  reason and pushes no version.
- **Find Nearby Tracks** ([bench.md](bench.md)) reads both in the same way, the cluster
  patches for its clusters source and the SIFT index for its constellation source, and
  needs both in the same way.
- **Resect Image** (the image menu's entry, and `resect_camera_image` on the
  wire) reads the cluster patches, whose clusters it uses beside the tracks as
  correspondences, each cluster as a track of its own
  ([edits/resect-image.md](edits/resect-image.md)). It **needs** the file, and fails with
  the reason where it cannot get one. The SIFT index is not read where the cluster patches
  are there.

**When a step cannot have a file.** The run fails for each of these reasons, before it
reads a photograph for its own work, and its row names what is missing:

- No image has a `.sift` file and none can be extracted (§ "Naming the first missing
  step"). Nothing is decoded and nothing is written.
- A `.sift` file, the index or the cluster patches are there and do not read. The error
  names the file.
- A build failed, as over a photograph that is missing or cannot be decoded.
- The SIFT index cannot be written in the workspace.
- The cluster patches cannot be written there, for *Create Track Here* and *Find Nearby
  Tracks*. *Resect Image* uses the ones that it has just made, with a warning.

Images left out of the index, as those without a file of another feature tool are, are a
warning and no failure where other images have one.

The workspace cache keeps the `.matches` that a step read for the next one.

## none and current

A file that is there is found by a key of what it is made from, so it answers for the
node as it stands, and there are two states, the same for both files:

| State | Meaning |
|-------|---------|
| `none` | The workspace has no such file of the node's images, or the last look could not tell. |
| `current` | The workspace has one. |

No file is ever out of date. A version that adds, removes or renames an image, or that
moves the workspace definition's `feature_prefix_dir`, and features extracted again, give
another key, for which there is a file or there is not. The file of the key before stays,
so an undo finds it again. A version that changes poses, points or the order of the images
keeps both files.

## Looking for them

`AppState::refresh_index_files` looks for the index and then the cluster
patches when the Scene tree draws, when Track View
draws, and when the first item goes onto the node's bench.
`AppState::look_for_index_files` is the same look asked at the end of a run that asked
for one of them, by a tooltip that names one as it opens, and by a reply that reports
them. What each asks, and
when it is read again, is [sift-index.md](sift-index.md) § "When it is looked for
again", which holds for both files. For the cluster patches a frame stats one path for
each node, and looks again only when the file there has moved or a version has moved the
node's images. A look (`WorkspaceCache::look_for_cluster_patches`,
[workspace-cache.md](../core/workspace/workspace-cache.md#the-cluster-patches)) stats
the `.sift` files, reads the file's metadata where it has changed, and reads no cluster.
Its parallel part runs on the threads that the index's look has for itself, so it does
not wait for a task that keeps the others busy.

A look builds nothing. The outcome is kept per node. The rows a look writes are
attributed to the viewer, for the reason the index's are: *"Found the cluster patches of
‹label›: ‹path› with ‹n› clusters"* when it finds a file the node did not have, and
nothing when there is none.

**Nobody opens or closes either file.** Each is found in the workspace by whatever needs
it, so there is nothing to open and none to close, and a cluster-patches file made
elsewhere is not read.

A file that is there and does not read is not a third state: the node reads `none`
for it, one failed Action Log row names the file and what the reader
said about it, and the row's hover says the same:
*"Cannot look for the cluster patches of ‹label›: ‹why›"*. No step replaces such a file.
Every step that reads it fails, naming it, until a person deletes the file. The next step
that reads one then builds it.

## Building them

The workspace's cache builds the two files, in the task of the step that asked for them
([workspace-cache.md](../core/workspace/workspace-cache.md)), at the paths their keys
name. It builds what is missing and nothing else: with the index there and no cluster
patches, it makes the cluster patches from the index that is there. A node that has never
been saved has its files built as any other, and the other nodes of the workspace with
the same images find them too.

**There is no way to build them ahead of a step.** The first step that needs a file waits
for the build, whose phases the Background Tasks panel shows and whose Cancel stops it.
From the command line, `sfm sift --extract` makes the `.sift` files in advance.

**Making a file again.** A `.sift` file that is there is used as it is, also one older
than its photograph, so features extracted from an earlier version of a photograph stay
until a person runs `sfm sift --extract`, which extracts an image again where its
photograph is newer than its file. The changed file gives the index and the cluster
patches other keys, so the next step builds both. An index or a cluster-patches file that
is damaged, or one that a person wants made again, is deleted by hand (§ "Looking for
them").

### The phases

The index half is [sift-index.md](sift-index.md) § "Building one": `read
descriptors`, `build forest`, `write index`. The cluster-patches half is
[`build_cluster_patches`](../../crates/sfmtool-core/src/bench/cluster_patches/build.rs) in
core, and is five more:

| Phase | What it does |
|-------|--------------|
| `count features` | Reads each image's `.sift` metadata: its feature count, its image size, its two hashes, as `sfm match --cluster` records them. Each file's content hash is checked against the one the index was built from, so features extracted again since then fail the build rather than give clusters of other features under this key. |
| `cluster features` | The background-floor clustering of `sfm match --cluster` over the index: a self-join of every descriptor at `d + 1 = 11` neighbours and 128 leaf checks, then the clustering with `d = 10`, `alpha = 0.8`, `min_size = 2` (`sfmtool_core::features::cluster_match::background_floor_clusters_lazy`, the function the `background_floor_clusters_kdf` binding calls). It reports them as the phases `neighbour search` and `clustering` inside this one, each with its count of `descriptor`s, and a cancel stops either. The members name their images by the index's rows, which are the file's image table. |
| `read photographs` | Asks the viewer's photograph cache for the photograph of every image in the index at once (`PhotographCache::get_many`, [core/camera/photograph-cache.md](../core/camera/photograph-cache.md)), which hands back the photographs whose tiles it keeps and decodes the rest in parallel, each in RGB order (`ImageU8::read_rgb`) cut into the tiles of a full pyramid, each as the tiled photograph made of its tiles. What it decodes stays in the cache for the panels and the bench's steps. Its note reads `{k} read from disk, {r} reused from the cache, cache {x} of {y} GiB`, with `, {f} read from mip level files` and `, {m} mipmaps made` before the occupancy when either is not 0, as the bench's `decode images` note does. |
| `refine patches` | `sfm cluster-patches`' refinement with its defaults: a 12-unit patch, 25 samples a side, ZNCC 0.85, a shift of at most 2 times the member's refined scale, a 2.5 px bar on each member's ZNCC self-similarity radius (`sfmtool_core::patch::cluster_refine::refine_cluster_patches`), then the warp-consistency residuals. It is one call of the kernel, whose `clusters` count, about every hundredth of the clusters, is the phase's count and whose cancellation check before each cluster is the build's. |
| `write cluster patches` | Writes the `.matches`, through a temporary sibling renamed over the target, in a directory it makes and tags where there is none. |

The members' detected positions and shapes are read out of the index's feature
geometry, which holds the `.sift` values bit for bit, rather than from the
`.sift` files; the refinement is handed each image's detections at their own
rows and zeros elsewhere, which is how `sfm cluster-patches` hands them. The
written geometry is the refinement's for the members it measured and the
detection for the rest, as that command writes it. The file records
`matching_options` of `mode`, `d`, `alpha`, `min_size`, `max_leaf_checks`, the
index's file name as `index`, its content hash as `index_content_xxh128`, and the key's
record as `cluster_patches_key`.

**Parity with the command line.** Over the same index and the same decoded
pixels the file is the command-line steps' file array for array, down to the
bits of every float. The decoded pixels are the same too: the viewer and the
command line both decode with `ImageU8::read_rgb`
([reading-and-writing-images.md](../core/camera/reading-and-writing-images.md)) and hand the
refinement RGB, so every array is identical.

### Progress and stopping

A build has three quarters of the step's bar, and the step the rest
([workspace-cache.md](../core/workspace/workspace-cache.md)). The two halves take an
eighth and seven eighths of the build's part when both are
built, and the cluster half takes all of it when the index is there; inside
the cluster half the five phases take 1, 32, 4, 24 and 3 sixty-fourths. On the
17-image seoul_bull capture the build is 1.1 s, 0.09 s of it the index, 0.58 s
the self-join and clustering and 0.36 s the refinement. The self-join counts the
descriptors it has answered, the metadata read and the decode count images,
and the refinement counts the clusters it has refined, about every hundredth
of them, as the core kernel reports them
([cluster-patch-refinement.md](../core/patch/cluster-patch-refinement.md)).

**Every phase but the write stops**, and a cancel asked for before the write leaves no
file. The self-join reads the flag in front of
every query, the metadata read and the decode in front of every image, and the
refinement in front of every cluster and at every read of a photograph. A build that stops or
fails in its cluster half after writing its index keeps the index, which the node finds
at the end of the run. A photograph the cache cannot
hand back, because it is missing, cannot be decoded or has a side over 65535
px, fails the cluster half naming its file. No partial file is left,
because the write is the last step and renames onto the target only once the file is
whole.

## Switching the SIFT extraction

A step that reads the index extracts the `.sift` file of each image that has none, with
the feature options and into the `feature_prefix_dir` of the workspace definition that
the node's `.sfmr` records (`metadata.workspace.contents`), not those of the workspace's
`.sfm-workspace.json`. It can do so only where that definition names the `sfmtool`
feature tool.

**No step extracts another tool's features, and none switches the tool.** On a node that
records another one (`colmap`, `opencv`, or `none`, which `SfmrReconstruction::demo`'s
sphere records), a step uses the `.sift` files that tool made, where they are there, and
builds the index and the cluster patches from them. Images without one are left out, with
a warning. Where no image has one, a step that needs the features fails, naming the tool
(§ "Naming the first missing step"), and a person makes that tool's files outside
the viewer, where a command does that, or switches the node to `sfmtool`.

*Switch SIFT Extraction to sfmtool* is that switch, an edit of its own in the
reconstruction row's menu ([scene-graph.md](scene-graph.md) § "Context menus"), drawn only
on a node that records another tool. It names `sfmtool` in the definition the viewer
holds: `feature_tool: "sfmtool"`, `feature_type: "sift-sfmtool"`, the tool's default
`feature_options`, and the `feature_prefix_dir` that `sfm ws init --feature-tool sfmtool`
derives from them, `features/sift-sfmtool-<hash>`, the hash being the XXH128 of the sorted
compact JSON of the tool, the type and the options
(`BuildSiftFilesOptions::sfmtool_defaults`). The default options are the version 2 ones,
with the `image_to_gray` object.

It extracts nothing and writes no file, the workspace's `.sfm-workspace.json` included.
It pushes one version, *"Switched the SIFT extraction to sfmtool"*, with an `Edit` row:
*"Switched the SIFT extraction of ‹label› from '‹tool›' to sfmtool: its .sift files go in
‹new prefix›, moved from ‹old prefix›"*. Undo puts the old definition back, and a save
writes the new one into the `.sfmr`. No point moves and no image is renumbered. The
`.sift` files are looked for in another folder afterwards, so the panels drop what they
cached of them and the node's rows look for the index files again.

**When it is refused.** It is greyed, with the sentence the edit and the wire also give
(`switch_sift_extraction_refusal`), on a busy node or one with a camera model proposal
open, and on a node whose observations are `.sift` feature indexes: those indexes name
features of the files the node was made from, and a new folder would not hold them, so the
sentence suggests converting the node to embedded patches. The wire also refuses a node
that records `sfmtool` already.

**Version 1 `sfmtool` settings.** A definition whose `feature_options` carry no
`image_to_gray` holds version 1 settings, and no `.sift` file is written from those
([workspace.md § Versions](../workspace/workspace.md#versions)). The switch does not apply
to it, since it names `sfmtool` already. A step that finds no `.sift` file there says:
*"‹label› records version 1 sfmtool settings, with no image_to_gray, and no .sift file is
written from version 1 settings. sfmtool 0.4.1 is the last release that converts them:
install it and run `sfm ws upgrade` on the workspace."*

## Naming the first missing step

The index files are made at the end of a chain of steps: the node's
images get `.sift` files, and the index files are built from those. A run builds the whole
chain itself, except where it can extract no features. Where no image has a `.sift` file
and the run could extract none, what it says ends on the reason and what a person can do:

- **Another feature tool is recorded.** The sentence is the workspace cache's
  (`WorkspaceCacheError::FeaturesOfAnotherTool`), so the viewer, the wire, Python and `sfm
  xform` say the same: *"No image has a .sift file of the feature tool 'colmap', which the
  reconstruction records, and only sfmtool's features are extracted here. Extract them
  with that tool, as `sfm sift --extract` does in a workspace that names it, or use Switch
  SIFT Extraction to sfmtool in SfM Explorer."* For `opencv` it says the same. For
  `sfmtool-undistort`, whose files only `sfm undistort` writes, the last sentence is *"Run
  `sfm undistort` again to write them, or use Switch SIFT Extraction to sfmtool in SfM
  Explorer."* For any other tool, `none` included, it names no command: *"Use Switch SIFT
  Extraction to sfmtool in SfM Explorer."* Where the observations are feature indexes,
  which the switch is refused for, the switch is left out.
- **There is nothing to extract from**, or the settings are version 1 ones
  (`AppState::sift_files_remedy`): a node with no images, one whose workspace directory is
  not there, which comes before the tool, and the version 1 sentence of § "Switching the
  SIFT extraction".

The four steps of § "What reads them" fail with it, and so does *Expand All Track Views*
with its SIFT index source on, for a node of another feature tool
([edits/expand-all-track-views.md](edits/expand-all-track-views.md)).

In front of it, the descriptor search, *Create Track Here* and *Find Nearby Tracks* say
which file the workspace does not have and why, naming the index, the first of the two,
where it has neither:

| Why | The sentence |
|-----|--------------|
| no image has a `.sift` file | *"the workspace has no SIFT index of these images: no image has SIFT features to index."*, and what a person can do |
| the index cannot be written | *"the workspace has no SIFT index of these images: the workspace cannot be written."* |
| the cluster patches cannot be written | *"the workspace has no cluster patches of these images: the workspace cannot be written."* |
| a file does not read, or a build failed | the error, which names the file |

A find over a node of another feature tool fails with, for example:

> Cannot find nearby tracks in image_0.jpg: the workspace has no SIFT index of these
> images: no image has SIFT features to index. No image has a .sift file of the
> feature tool 'colmap', which the reconstruction records, and only sfmtool's features are
> extracted here. Extract them with that tool, as `sfm sift --extract` does in a workspace
> that names it, or use Switch SIFT Extraction to sfmtool in SfM Explorer.

## The Scene tree rows

The node's last group row is **Index Files**, open by default, with the two
files under it ([scene-graph.md](scene-graph.md) § "Tree rows"):

```
▾   Index Files     2 of 2 current
      SIFT Index       37,167 descriptors
      Cluster Patches  5,117 clusters
```

The group row counts how many of the two are current, dimmed when neither is there.
Each child reads its size when current, and `none` dimmed. Its hover carries its file and
its counts, or, with none, the directory the first step that needs one builds it in, or
why the look could not tell. The three rows have no menu, and a right-click on one opens
none.

## The interface

The pair is in [index_files.rs](../../crates/sfm-explorer/src/index_files.rs),
the cluster patches in
[cluster_patches.rs](../../crates/sfm-explorer/src/cluster_patches.rs), and the
index in [sift_index.rs](../../crates/sfm-explorer/src/sift_index.rs), the outcome of each last
look held per node on `AppState`. The key and the build of the cluster patches are core's,
[cluster_patches.rs](../../crates/sfmtool-core/src/bench/cluster_patches.rs).

```rust
/// The state word both files use, on the rows and on the wire.
pub(crate) enum IndexFileState { None, Current }

/// The directory of `node`'s workspace that its cluster patches are in.
pub(crate) fn cluster_patches_directory(node: &SceneNode) -> PathBuf;

/// What a bench step asks for the files it reads, on its worker. Each request builds
/// what is missing and gives back what is left of the progress bar for the step.
pub(crate) struct IndexFilesRequest { /* … */ }

impl IndexFilesRequest {
    pub(crate) fn recon(&self) -> &SfmrReconstruction;
    /// The index, or the task's end where the run cannot have it.
    pub(crate) fn sift_index_and_rest<'p>(&self, progress: &Progress<'p>)
        -> Result<(OpenSiftIndex, Progress<'p>), Box<Finished>>;
    /// Both files, or the task's end where the run cannot have one of them.
    pub(crate) fn both_and_rest<'p>(&self, progress: &Progress<'p>)
        -> Result<(IndexFiles, Progress<'p>), Box<Finished>>;
}

/// The files of one run of a step that reads both.
pub(crate) struct IndexFiles {
    pub(crate) sift_index: OpenSiftIndex,
    pub(crate) clusters: MatchesClusters,
}

impl AppState {
    /// What a step on this node asks with, made when the step is started.
    pub(crate) fn index_files_request(&self, id: ReconId) -> Result<IndexFilesRequest,
    String>;

    /// The look for both files, the index first: a panel's each frame, and one
    /// that stats every `.sift` file.
    pub(crate) fn refresh_index_files(&mut self, id: ReconId);
    pub(crate) fn look_for_index_files(&mut self, id: ReconId);

    /// What the last look found: the file and its counts.
    pub(crate) fn cluster_patches(&self, id: ReconId) -> Option<&ClusterPatches>;
    pub(crate) fn cluster_patches_state(&self, id: ReconId) -> IndexFileState;
    /// Why the last look could not tell, or `None` when it could.
    pub(crate) fn cluster_patches_look_error(&self, id: ReconId) -> Option<String>;
}
```

**`both_and_rest` asks for the cluster patches first.** Their build makes the index too and
divides the bar between the two. The cache answers cluster patches that it made and could
not write, so `both_and_rest` looks for their file afterwards. The step asks before it
reads its photographs, so they are not held through a build.

The switch is in [sift_files.rs](../../crates/sfm-explorer/src/sift_files.rs), and its name
is core's, `sfmtool_core::workspace::cache::SWITCH_SIFT_EXTRACTION`, because the cache's
error names it:

```rust
pub(crate) fn extracts_with_sfmtool(recon: &SfmrReconstruction) -> bool;
/// Why the entry is greyed, for a node and its busy sentence.
pub(crate) fn switch_sift_extraction_refusal(node: &SceneNode, busy: Option<&str>)
    -> Option<String>;
pub(crate) fn switch_sift_extraction_hover(recon: &SfmrReconstruction) -> String;

impl AppState {
    pub(crate) fn switch_sift_extraction(&mut self, id: ReconId) -> Result<(), String>;
    /// Why no run can extract the node's features, for a reason other than its tool.
    pub(crate) fn sift_files_remedy(&self, id: ReconId) -> Option<String>;
}
```

## The wire

`switch_sift_extraction_to_sfmtool` `{ reconstruction_label }` is the switch, answering as
the other edits do ([mcp-server.md](mcp-server.md)). No tool builds, opens or closes
either file.

`get_bench` and each node of `get_scene` carry the `index_files` object, one
entry per file:

```json
{
  "sift_index": {
    "state": "current",
    "path": "/runs/.sfm-sift-indexes/5d1f0c27a3e94b6d8f20c41b7e6a9d53.kdf",
    "descriptors": 37167, "images": 17
  },
  "cluster_patches": {
    "state": "current",
    "path": "/runs/.sfm-cluster-patches/b81e6f02d47c4a95a3d06e1f98c27b34.matches",
    "clusters": 5117, "members": 12629, "images": 17
  }
}
```

`path` is the file. With none it is `null`, since the
name depends on what the `.sift` files hold when a step builds it, and so are the
counts.

## Testing

The key, the build and the look are core's, tested in
[bench/cluster_patches/tests.rs](../../crates/sfmtool-core/src/bench/cluster_patches/tests.rs)
and
[workspace/cache/cluster_patches/tests.rs](../../crates/sfmtool-core/src/workspace/cache/cluster_patches/tests.rs)
over a workspace of small synthetic photographs with extracted features:

- The key is the hash of the canonical record, and every setting in it changes it.
- A build writes one file at its key's path in a tagged directory, over the index's
  images.
- **The file equals, array for array and bit for bit, what the two command-line steps
  make**, re-derived independently from the same index and photographs, both with the
  photographs in core and out of core.
- A file whose name is not its record's key, one with no record and one with no
  cluster-patches section are taken as missing. An index of other features is refused.
- What cannot be read or written is an error that names it, and a cancel in any phase
  leaves no partial file and keeps the file that was there.
- The file is found by the features and by nothing else of the reconstruction: a value
  with its images reordered or its points edited finds it, also with the index deleted
  and a file of the old name beside the `.sfmr`, and one with an image less, with a
  `.sift` file written again or with other `mipmap_options` does not.

The viewer's own tests are
[cluster_patches/tests.rs](../../crates/sfm-explorer/src/cluster_patches/tests.rs)
and [index_files/tests.rs](../../crates/sfm-explorer/src/index_files/tests.rs),
headless over the index's workspace fixture, which writes a `.sift` file and a
photograph per image.

- **What a node holds:** the built file with its counts; none after an image is removed,
  and the first file again after the undo, with a row of the viewer's own; none after
  features are extracted again; a file that goes and comes back seen by the next frame;
  one that does not read told of once; one beside the `.sfmr` ignored, unchanged and not
  mentioned; an absent one silent; and a later session finding the file on sight.
- **The request for both files:** both made and then current; an index that is there kept,
  byte for byte, while the missing cluster patches are made; both made after the features
  changed, each beside the first one; fractions in both halves under the phases of each;
  a cancel in the cluster half keeping the index it wrote and writing no cluster
  patches; the photographs read once through the viewer's cache; and a photograph that is
  missing, too large or not decodable ending the run, named, with the index kept.
- **What a run says that found no features:** the feature tool and both ways on, the tool
  alone over feature indexes, the workspace directory that is not there, and version 1
  settings.
- **The bench steps that read the files**, in
  [index_files/tests/steps.rs](../../crates/sfm-explorer/src/index_files/tests/steps.rs),
  over a copy of six photographs with nothing built: the search building the features and
  the index alone, and the other two the cluster patches too; each given the slow queue
  where the index, the cluster patches or one `.sift` file is missing and the fast one
  otherwise, and keeping it; a file that comes back while the task waits built by nobody,
  and one that goes built in the fast queue; a cancel during the extraction leaving no
  index file; and each step failing, with the reason, one failed row and no version, over
  a node of another feature tool with no features, in a workspace where the index cannot
  be written, and over an index that does not read, the two that read the cluster patches
  also over cluster patches that do not read or cannot be written.

What the readers find is tested with their own steps. The rows are tested in
[scene_graph/tests.rs](../../crates/sfm-explorer/src/scene_graph/tests.rs), and the wire
in [mcp/tests/render.rs](../../crates/sfm-explorer/src/mcp/tests/render.rs) (the
`index_files` object on `get_bench` and `get_scene`, no tool that opens, closes or builds a
file, and the switch).

The switch is tested in
[sift_files/tests.rs](../../crates/sfm-explorer/src/sift_files/tests.rs), over a
node whose workspace holds a seoul_bull photograph per image: refused on an `sfmtool` node,
over feature indexes and on a busy node; one version with the default options and prefix,
no file written, `.sfm-workspace.json` as it was, and undone by Undo; a pending point edit
folded in; and a run that extracts nothing before it, extracts every image's features and
builds the index after it, the index not there after the undo and found again after the
redo. The same module tests that a run keeps a `.sift` file older than its photograph. The
entry is tested in [scene_graph/tests.rs](../../crates/sfm-explorer/src/scene_graph/tests.rs),
with the rows that open no menu.

That a run fails over another tool's features is tested for each op that needs them, in
[resect_ops.rs](../../crates/sfmtool-ops/tests/resect_ops.rs) and
[expand_ops.rs](../../crates/sfmtool-ops/tests/expand_ops.rs), for the descriptor search in
[bench/tests.rs](../../crates/sfm-explorer/src/bench/tests.rs) and on the wire, and for `sfm
xform` in [test_expand_track_views.py](../../tests/xform/test_expand_track_views.py).

## Non-goals

The viewer does not watch the filesystem, and does not verify a file's contents
beyond that its record gives its name. It deletes no file of either directory.
