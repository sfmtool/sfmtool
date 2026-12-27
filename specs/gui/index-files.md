# Index Files

A reconstruction's **index files** are the two files that a bench search reads:
its **SIFT index**, a `.kdf` in its workspace that holds every SIFT descriptor of
its images arranged for nearest-neighbour queries, and its **cluster patches**,
`<stem>-cluster-patches.matches` beside its `.sfmr`, which holds those descriptors
clustered into candidate tracks and each cluster refined into a patch. The second
is made from the first, so the viewer builds both with one operation, *Build Index
Files*, keeps each one's state per node, and shows both in one group of the Scene
tree. The index has a spec of its own, [sift-index.md](sift-index.md); this one
covers the pair, the operation that builds them, and the cluster-patches file.

## Where the files live

The SIFT index is `<workspace>/.sfm-sift-indexes/<key>.kdf`, named by the images
it is of and the content of their `.sift` files, so reconstructions of one
workspace with the same images share it
([sift-index.md](sift-index.md#where-the-file-lives)). The cluster patches of
`<dir>/<stem>.sfmr` are `<dir>/<stem>-cluster-patches.matches`: a sibling of the
reconstruction file, named after its stem, so two reconstructions saved in one
directory have a file each. Both paths are spelled in the platform's own
separator, also where cluster patches were opened by a path spelled another way,
for the reason the index's is ([sift-index.md](sift-index.md) § "Building one"). A
node with no path on disk has nowhere to put its cluster patches, and every entry
that would build the pair is greyed with *"Save ‹label› first: the cluster patches
are written beside the .sfmr file."*

The cluster-patches file is a `.matches` file with a clusters section and a
cluster-patches section
([`../formats/matches-file-format.md`](../formats/matches-file-format.md)). It
holds exactly what the two command-line steps write when they are run over the
node's index, which is how `scripts/track_at_pixel/dataset.py` makes one: `sfm
match --cluster`'s background-floor clustering run over the `.kdf`, then `sfm
cluster-patches`' refinement, both with their default options. Its consumers
match its images to a reconstruction's by name
(`sfmtool_core::bench::MatchesClusters`).

## What reads them

Three steps read the files, and each reads a file **only while it is
`current`**; one that is `none` or `stale` is treated as absent.

- **The descriptor search** (`search_bench_track_descriptors`, Track View's row
  menu) queries the SIFT index ([sift-index.md](sift-index.md)). With no index
  it is refused, and the refusal ends on what makes one (§ "Naming the first
  missing step").
- **Create Track Here** (Image Detail's menu entry and its Control+Shift click,
  and `create_track_at_pixel` on the wire) reads both: the cluster patches for
  the track-at-pixel cascade's clusters member, and the SIFT index, with every
  image's `.sift` keypoints, for its constellation member
  ([bench.md](bench.md) § "Create Track Here"). It is not refused when they are
  missing or stale, because its transfer and sweep members read neither: the
  member that would have read a file refuses and names what it lacked, and when
  every member refuses, the refusal says which files were not current and ends
  on what makes them (§ "Naming the first missing step"). The contents are
  read on the worker, the clusters out of the `.matches` and the keypoints out
  of the `.sift` files; what the node holds is the forest handle and the
  file's facts, as below.
- **Resect Image** (the image menu's entry, and `resect_camera_image` on the
  wire) reads the cluster patches, whose clusters it uses beside the tracks as
  correspondences, each cluster as a track of its own
  ([edits/resect-image.md](edits/resect-image.md)). It **needs** the file: when
  the file is `none` or `stale`, the entry is greyed and the step refused with
  one sentence that names the state (and a stale file's reason) and ends on
  what makes a current one (§ "Naming the first missing step"). It reads the
  whole `.matches` on every run, on the GUI thread, as the step itself runs
  there. The SIFT index is not read.

## none, current, stale

The words for a file's state are the same for both:

| State | Meaning |
|-------|---------|
| `none` | There is no file where it is looked for; or, for the cluster patches, none was opened by hand either, or they were closed. |
| `current` | The file answers for this node as it stands. |
| `stale` | Anything else, with a sentence naming the first discrepancy. Only the cluster patches can be. |

A SIFT index is found by a key of the node's images and their `.sift` files, so one
that is there is current ([sift-index.md](sift-index.md) § "none and current").

### When the cluster patches are stale

The cluster patches are current when all of these hold, and stale naming the
first that does not:

1. The file has both the clusters and the cluster-patches sections. A file with
   clusters and no refinement holds clusters that were never refined.
2. Its image table has as many rows as the node has images.
3. Row `i` of its image table names the node's image `i`. A cluster member
   names its image by row, so the rows have to be the node's, in its order.
4. It records the content hash of the index it was made from, under
   `matching_options.index_content_xxh128`.
5. The workspace has an index of the node's images.
6. That index's content hash is the one the file records.

The last three are the rule that ties the pair together: **a cluster-patches
file is only as current as the index it was made from.** The file records which
index that was by the `.kdf`'s whole-content hash
(`KdfFile::content_xxh128`), which covers every section of the index, so a
recorded hash equal to that index's means the clusters were made from the
descriptors that index holds. That those are the ones in the `.sift` files is what
the index's key says, so the `.sift` files are not read a second time for it. So
features extracted again make the cluster patches stale, for want of an index
until one is built and for being made from another after; and an index that is
missing leaves nothing to say what the clusters were made from.

Each index has a content hash of its own, which also covers the workspace's
location and the build's settings. A file made from an index that sfmtool 0.3 to
0.4.1 wrote beside the `.sfmr` reads stale beside the workspace's index of the same
images, and a build replaces it.

A cluster-patches file written by the command-line steps records the index's
file name under `index` and no content hash, so it reads stale by test 4 when
opened here; a build replaces it with one that records both.

### When the question is asked

The cluster patches' state is derived when the file is opened or built, and again
when either of two things has moved since: the node's image set (a version that
adds, removes, renames or reorders an image, or that moves the workspace
definition's `feature_prefix_dir`), or the SIFT index of its images (a different
path or a different content hash). The index's build, and each look that finds
another or none, ask the cluster patches again. The facts the verdict needs, the
file's image names and the hash it records, are read when the file opens, so
asking again reads no file. It is never asked per frame, and a cluster-patches file
changed on disk under a running viewer is found by opening it again or rebuilding.

## Looking for them

`AppState::refresh_index_files` looks for the index and then the cluster
patches, each where a build writes it, when the Scene tree draws, when Track View
draws, and when the first item goes onto the node's bench.
`AppState::look_for_index_files` is the same look asked by a step that reads the files
as it starts, by a menu or a tooltip that goes by them as it opens, and by a reply that
reports them. What each asks of the index, and when it
is read again, is [sift-index.md](sift-index.md) § "When it is looked for again". The
cluster patches are opened the first time either looks, read for
their metadata and image names only, two JSON entries of the archive
(`sfmtool_matches_format::read_matches_image_names`), and that is remembered per node,
the miss included. A look builds nothing: the index is built by a run of an op that reads
it or by the build below, and the cluster patches by the build alone. The rows a look
writes are attributed to the viewer, for the reason the index's are.

**A person can open and close the cluster patches, and not the index.** The cluster
patches are looked for by a name beside the `.sfmr` and not by a key, so a file made
somewhere else is found only when a person names it: *Open...* on their row, or
`open_cluster_patches`. *Close Cluster Patches*, or `close_cluster_patches`, lets go
of the file and leaves it on disk, and the node has none until a person opens or
builds one. The index is found in the workspace by whatever needs it, so there is
nothing to open, and none to close.

A file that does not open at all is not a fourth state: the node reads `none`
for it, and the Action Log carries one row naming the file and what the reader
said about it.

## Building them

*Build Index Files* is one background task, `Build index files`
([background-tasks.md](background-tasks.md)), that writes the index and then the
cluster patches from it, the first in the workspace at the path its key names and
the second beside the `.sfmr`, replacing what is there, and reads both back, so the node
has them with no further step. It is live
on a node that has been saved, whose images have at least one `.sift` file, and
that nothing is running on (`AppState::build_index_files_refusal`). A node whose
images have no `.sift` file gets them from *Build SIFT Files*, the entry above it
(§ "Building the .sift files"), and the refusal for want of them ends naming that
entry, or why it cannot build them (§ "Naming the first missing step").

**An index that is there is kept when the cluster patches are the file that is
missing or out of date.** When the workspace has the index of the node's images, and
the cluster patches are not current, the build skips the index and makes the
cluster patches from the index that is there, and its Action Log row says the index
was already there. Every other build writes both, so a node whose two files are
current rebuilds both, each in its place, and a node with no index gets
cluster patches made from the index the same build has just written. The entry
reads *Build Index Files* when the node has neither file and *Rebuild Index
Files* when it has either (`AppState::index_files_build_label`).

### The phases

The index half is [sift-index.md](sift-index.md) § "Building one": `read
descriptors`, `build forest`, `write index`. The cluster-patches half is five
more:

| Phase | What it does |
|-------|--------------|
| `count features` | Reads each image's `.sift` metadata: its feature count, its image size, its two hashes, as `sfm match --cluster` records them. The counts give the offsets in the index of each row's features, the row's image being the node's of the same name ([sift-index.md](sift-index.md) § "Rows and images"), and their sum is checked against the index's length. |
| `cluster features` | The background-floor clustering of `sfm match --cluster` over the index: a self-join of every descriptor at `d + 1 = 11` neighbours and 128 leaf checks, then the clustering with `d = 10`, `alpha = 0.8`, `min_size = 2` (`sfmtool_core::features::cluster_match::background_floor_clusters_lazy`, the function the `background_floor_clusters_kdf` binding calls). It reports them as the phases `neighbour search` and `clustering` inside this one, each with its count of `descriptor`s, and a cancel stops either. The members come back named by the index's rows and are renamed to the node's images, in ascending order within each cluster. |
| `read photographs` | Asks the viewer's photograph cache for every photograph at once (`PhotographCache::get_many`, [core/camera/photograph-cache.md](../core/camera/photograph-cache.md)), which hands back the photographs whose tiles it keeps and decodes the rest in parallel, each in RGB order (`ImageU8::read_rgb`) cut into the tiles of a full pyramid, each as the tiled photograph made of its tiles. What it decodes stays in the cache for the panels and the bench's steps. Its note reads `{k} read from disk, {r} reused from the cache, cache {x} of {y} GiB`, with `, {f} read from mip level files` and `, {m} mipmaps made` before the occupancy when either is not 0, as the bench's `decode images` note does. |
| `refine patches` | `sfm cluster-patches`' refinement with its defaults: a 12-unit patch, 25 samples a side, ZNCC 0.85, a shift of at most 2 times the member's refined scale, a 2.5 px bar on each member's ZNCC self-similarity radius (`sfmtool_core::patch::cluster_refine::refine_cluster_patches`), then the warp-consistency residuals. It is one call of the kernel, whose `clusters` count, about every hundredth of the clusters, is the phase's count and whose cancellation check before each cluster is the build's. The Action Log row of a finished build names the file, its clusters and members, how many members were not evaluated, and how many of those were refused for an affine shape elongated past `MAX_PATCH_ELONGATION`: *"… with 4420 clusters of 10985 members, 717 not evaluated (0 of them with an affine shape elongated past 16)"*. |
| `write cluster patches` | Writes the `.matches`, through a temporary sibling renamed over the target. |

The members' detected positions and shapes are read out of the index's feature
geometry, which holds the `.sift` values bit for bit, rather than from the
`.sift` files; the refinement is handed each image's detections at their own
rows and zeros elsewhere, which is how `sfm cluster-patches` hands them. The
written geometry is the refinement's for the members it measured and the
detection for the rest, as that command writes it. The file records
`matching_options` of `mode`, `d`, `alpha`, `min_size`, `max_leaf_checks`, the
index's file name as `index`, and its content hash as `index_content_xxh128`.

**Parity with the command line.** Over the same index and the same decoded
pixels the file is the command-line steps' file array for array, down to the
bits of every float. The decoded pixels are the same too: the viewer and the
command line both decode with `ImageU8::read_rgb`
([reading-and-writing-images.md](../core/camera/reading-and-writing-images.md)) and hand the
refinement RGB, so every array is identical.

### Progress and stopping

The two halves take an eighth and seven eighths of the bar when both are
built, and the cluster half takes the whole bar when the index is kept; inside
the cluster half the five phases take 1, 32, 4, 24 and 3 sixty-fourths. On the
17-image seoul_bull capture the build is 1.1 s, 0.09 s of it the index, 0.58 s
the self-join and clustering and 0.36 s the refinement. The self-join counts the
descriptors it has answered, the metadata read and the decode count images,
and the refinement counts the clusters it has refined, about every hundredth
of them, as the core kernel reports them
([cluster-patch-refinement.md](../core/patch/cluster-patch-refinement.md)).

**Every phase but the write stops.** The self-join reads the flag in front of
every query, the metadata read and the decode in front of every image, and the
refinement in front of every cluster and at every read of a photograph. A build that stops or
fails in its cluster half after writing its index still hands the index back,
so the node holds the file that is now on disk; the Action Log row says the
build was cancelled after it wrote the index, or that it built the index and
could not build the cluster patches, naming why. A photograph the cache cannot
hand back, because it is missing, cannot be decoded or has a side over 65535
px, fails the cluster half naming its file. The cluster patches that were
there before are left as they were, because the write is the last step and
renames over the target only once the file is whole.

## Building the .sift files

The index is read out of the node's `.sift` files, so a node whose images have
none cannot have its index files built. *Build SIFT Files* is the remedy, and it
sits directly above *Build Index Files* in every menu that offers that entry:
the Scene tree's four, and Track View's row menu, where *Build Index Files*
stands in for the search. It is one background task, `Build SIFT files`, from
the slow queue ([background-tasks.md](background-tasks.md)), which runs
`sfmtool_core::features::sift::build_sift_files`
([core/features/sift.md](../core/features/sift.md) § "Building `.sift`
files") over every image's photograph, `<workspace>/<image name>`, with the
task's progress, so the Background Tasks panel shows its count of images and
its Cancel stops it before the next image. Each file goes to
`<workspace>/<image dir>/<feature_prefix_dir>/<image name>.sift`, which is
where `SfmrReconstruction::sift_path_for_image` and so *Build Index Files* look
for it. An image whose `.sift` file is at least as new as the photograph is
skipped, so the entry is live when every file is already there: running it
then writes nothing. The files are `.sift` version 2, with each image's
sharpness and gradient structure tensor, and the build never writes one from
version 1 settings
([workspace.md § Versions](../workspace/workspace.md#versions)). The build
also makes the mipmap of each out-of-core photograph it decodes whose mipmap is
not current, from that decode, rather than leave *Build mipmaps* to decode
the photograph again; a mipmap it cannot make is a warning through the task's
progress, and the `.sift` file is still written.

**The options are the node's own.** The feature options and the
`feature_prefix_dir` come from the workspace definition the node's `.sfmr`
records (`metadata.workspace.contents`), not from the workspace's
`.sfm-workspace.json`, so the files land where this node looks for them.

**Only the `sfmtool` feature tool can build here.** On a node whose definition
names another tool (`colmap`, `opencv`, or `none`, which
`SfmrReconstruction::demo`'s sphere records), the entry reads *Switch SIFT
Extraction to sfmtool and Build SIFT Files*, and the build first
switches the definition the viewer holds to `feature_tool: "sfmtool"`,
`feature_type: "sift-sfmtool"`, the tool's default `feature_options`, and the
`feature_prefix_dir` that `sfm ws init --feature-tool sfmtool` derives from
them, `features/sift-sfmtool-<hash>`, the hash being the XXH128 of the sorted
compact JSON of the tool, the type and the options
(`BuildSiftFilesOptions::sfmtool_defaults`). The workspace's
`.sfm-workspace.json` is not written. The switch is pushed as one version,
*"Switched the SIFT extraction of ‹label› to sfmtool"*, only once every file
is built; Undo puts the old definition back, and a save writes the new one
into the `.sfmr`. A build that is cancelled or fails pushes no switch, and the
files it wrote stay, so the next build skips them. The default options are the
version 2 ones, with the `image_to_gray` object.

**A version 1 `sfmtool` definition is refused.** A definition whose
`feature_options` carry no `image_to_gray` holds version 1 settings, and no
`.sift` file is written from those. The entry keeps its label, *Build SIFT
Files*, and is greyed with the sentence *"‹label› records version 1 sfmtool
settings, with no image_to_gray, and no .sift file is written from version 1
settings. sfmtool 0.4.1 is the last release that converts them: install it
and run `sfm ws upgrade` on the workspace."*, whatever the node's
observations.

**When it is refused.** It is greyed, with the sentence the starter and the
wire also give (`AppState::build_sift_files_refusal`), on a busy node, on a
node with no images, on a node whose workspace directory is not there, on a
version 1 `sfmtool` definition (above), and, for a switch, on a node whose
observations are `.sift` feature indexes: those indexes name features of the
files the node was made from, and a new folder would not hold them, so the
sentence suggests converting the node to embedded patches.

**What it refreshes.** However the build ends, the node's SIFT index is looked for
again, since its key holds the `.sift` files' content hashes, and that asks the
cluster patches again too. The node
is also reported to the frame in `Polled::installed`, as a node with a new
version is, so Track View drops its cached answer to whether there are
`.sift` files to index and Image Detail drops its feature overlay. Its Action
Log row is a `Bench` row, *"Built the .sift files of ‹label›: N written and M
already up to date, in ‹prefix›"*, or an `Edit` row naming the switch or the
conversion when it pushed one, which ends *"…, in ‹new prefix›, moved from
‹old prefix›"*. The Background Tasks panel shows the build's first message,
*"Writing the .sift files into ‹prefix›"*, which after a switch or a
conversion ends *", moved from ‹old prefix›"*.

## Naming the first missing step

The index files are made at the end of a chain of steps: the node is saved,
its images get `.sift` files, and the index files are built from those. A
refusal that wants the index files ends on one sentence that names the
**first** step of that chain still missing, so the entry it names is one a
person can take (`AppState::index_files_remedy`). *Resect Image*, *Create Track
Here*'s refusal when every member refuses, and the descriptor search with no
index all end on it:

- On a node with no path on disk, the *save first* sentence, *"Save ‹label›
  first: the cluster patches are written beside the .sfmr file."*
- On a node none of whose images has a `.sift` file, *"No .sift file of
  ‹label› could be found to index: Build SIFT Files and then Build Index Files
  (the Index Files row in the Scene tree) make it."*, each entry under its
  present name (*Switch SIFT Extraction to sfmtool and Build SIFT Files*, or
  *Rebuild Index Files*). When the `.sift` files cannot be built, the sentence
  after *"…could be found to index."* is instead the one that greys *Build SIFT
  Files*, such as the one for version 1 `sfmtool` settings (§ "Building the
  .sift files"), and neither build is named.
- Otherwise, *"Build Index Files (the Index Files row in the Scene tree) makes
  it."*, under the entry's present name.

The last words say what the build makes for that refusal: *it* for Resect
Image's cluster patches, *both* for Create Track Here's two files, *one* for
the search's index. A busy node is not a missing step: the entry it greys says
so itself, and a refusal that ends on the remedy names the step to take once
the node is free.

The same rule greys *Build Index Files* itself. Its refusal for want of `.sift`
files, *"No .sift file of ‹label› could be found, so there are no descriptors
to index."*, ends with *"Build SIFT Files (the Index Files row in the Scene
tree) makes them."* under that entry's present name, or with why the `.sift`
files cannot be built (`AppState::sift_files_remedy`), in every menu that
offers the build and in the `build_index_files` refusal on the wire.

## The Scene tree rows

The node's last group row is **Index Files**, open by default, with the two
files under it ([scene-graph.md](scene-graph.md) § "Tree rows"):

```
▾   Index Files     2 of 2 current
      SIFT Index       37,167 descriptors
      Cluster Patches  5,117 clusters
```

The group row counts how many of the two are current, in the warning colour when
the cluster patches are stale and dimmed when neither is there. Each child reads
its size when current, `stale` in the warning colour, `none` dimmed, and
`building...` while the build runs; its hover carries its file, its counts, and
the sentence naming the first discrepancy, or where a build would write it. The
menus of the group row and of the index's row carry *Build Index Files*. The menu of
the cluster patches' row carries it with *Open...* and *Close Cluster Patches* under
it, the second greyed when none are open. *Open...* is the platform's native open
dialog, filtered to `.matches` files and opening in the directory of the file that is
open, or with none open in the directory of the node's `.sfmr`
(`AppState::cluster_patches_dialog_directory`). A dismissed dialog opens nothing
and logs nothing. Every one of these menus, and the reconstruction row's, carries
*Build SIFT Files* directly above *Build Index Files* (§ "Building the .sift
files"). A cluster-patches file opened by hand is adopted whatever its state, and
its row says why a stale one will not do.

## The interface

The pair is in [index_files.rs](../../crates/sfm-explorer/src/index_files.rs),
the cluster patches in
[cluster_patches.rs](../../crates/sfm-explorer/src/cluster_patches.rs), and the
index in [sift_index.rs](../../crates/sfm-explorer/src/sift_index.rs), each file
held per node on `AppState`.

```rust
/// The state word both files use, on the rows and on the wire. An index is
/// never `Stale`.
pub(crate) enum IndexFileState { None, Current, Stale }

pub(crate) const BUILD_INDEX_FILES: &str = "Build Index Files";
pub(crate) const REBUILD_INDEX_FILES: &str = "Rebuild Index Files";

/// Where `node`'s cluster patches go: `<stem>-cluster-patches.matches`.
pub(crate) fn cluster_patches_path(node: &SceneNode) -> Option<PathBuf>;

impl AppState {
    /// The look for both files, the index first: a panel's each frame, and a
    /// step's as it starts.
    pub(crate) fn refresh_index_files(&mut self, id: ReconId);
    pub(crate) fn look_for_index_files(&mut self, id: ReconId);
    pub(crate) fn build_index_files_refusal(&self, id: ReconId) -> Option<String>;
    /// The sentence a refusal that wants the index files ends on: the first
    /// step missing, with `made` the words for what the build makes there.
    pub(crate) fn index_files_remedy(&self, id: ReconId, made: &str) -> String;
    pub(crate) fn index_files_build_label(&self, id: ReconId) -> &'static str;
    pub(crate) fn start_build_index_files(&mut self, id: ReconId) -> Result<(), String>;
    /// The build's work, owning what it reads, for the starter and the tests.
    pub(crate) fn build_index_files_job(&self, id: ReconId) -> Result<Job, String>;
    /// Opens the named file, or with none named the one beside the `.sfmr`.
    pub(crate) fn open_cluster_patches(&mut self, id: ReconId, path: Option<PathBuf>)
        -> Result<(), String>;
    pub(crate) fn close_cluster_patches(&mut self, id: ReconId) -> Result<(), String>;
    /// Where the Cluster Patches row's *Open...* dialog opens: beside the open
    /// file, else beside the `.sfmr`; `None` for a node with neither.
    pub(crate) fn cluster_patches_dialog_directory(&self, id: ReconId) -> Option<PathBuf>;

    pub(crate) fn cluster_patches(&self, id: ReconId) -> Option<&ClusterPatches>;
    pub(crate) fn cluster_patches_state(&self, id: ReconId) -> IndexFileState;
    pub(crate) fn cluster_patches_path(&self, id: ReconId) -> Option<PathBuf>;
}
```

The `.sift` build is in
[sift_files.rs](../../crates/sfm-explorer/src/sift_files.rs):

```rust
pub(crate) const BUILD_SIFT_FILES: &str = "Build SIFT Files";
pub(crate) const SWITCH_AND_BUILD_SIFT_FILES: &str =
    "Switch SIFT Extraction to sfmtool and Build SIFT Files";

/// What a build does to the node's definition first.
pub(crate) enum RecordChange {
    Keep,
    Switch(String),
}

/// The entry's hover, for what the build does first.
pub(crate) fn build_sift_files_hover(change: &RecordChange) -> String;

impl AppState {
    pub(crate) fn sift_files_build_label(&self, id: ReconId) -> &'static str;
    /// The tool a build would switch away from, or `None` on an sfmtool node.
    pub(crate) fn sift_extraction_switch_from(&self, id: ReconId) -> Option<String>;
    /// What a build of `id` does to its definition first.
    pub(crate) fn sift_record_change(&self, id: ReconId) -> RecordChange;
    pub(crate) fn build_sift_files_refusal(&self, id: ReconId) -> Option<String>;
    /// The same refusal without the busy node, which passes.
    pub(crate) fn sift_files_lasting_refusal(&self, id: ReconId) -> Option<String>;
    /// What makes the `.sift` files: the entry under its present name, or why
    /// they cannot be built.
    pub(crate) fn sift_files_remedy(&self, id: ReconId) -> String;
    pub(crate) fn start_build_sift_files(&mut self, id: ReconId) -> Result<Option<u64>, String>;
    pub(crate) fn build_sift_files_job(&self, id: ReconId) -> Result<Job, String>;
    /// What the task's landing calls, however the build ended.
    pub(crate) fn sift_files_built(&mut self, id: ReconId);
}
```

`open_cluster_patches` requires the file to be there and to open, and refuses the step
when it is not or does not, which leaves what was open open unless it was the same file.
Opening again is how a person asks about cluster patches changed on disk. Closing
remembers it, so the next frame does not open them again.
Neither, and not the build, is a version.

## The wire

The operation and its files have one set of names on the wire
([mcp-server.md](mcp-server.md)):

- `build_sift_files` `{ reconstruction_label }` starts the `.sift` build on a
  worker and answers as `fit_bench_track` does, with the version the switch
  pushed or `changed: false` when there was none.
- `build_index_files` `{ reconstruction_label }` starts the build on a worker
  and answers as `fit_bench_track` does.
- `open_cluster_patches` `{ reconstruction_label, cluster_patches_path? }` opens the
  cluster patches by the rule above.
- `close_cluster_patches` `{ reconstruction_label }` lets go of them.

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
    "state": "current", "path": "/runs/demo-cluster-patches.matches",
    "clusters": 5117, "members": 12629, "images": 17, "stale_reason": null
  }
}
```

`path` is the file. With none it is `null` for the index, whose
name depends on what the `.sift` files hold when a build reads them, and the path a
build would write for the cluster patches. The counts are `null` when there is no
file.

## Testing

[cluster_patches/tests.rs](../../crates/sfm-explorer/src/cluster_patches/tests.rs)
and [index_files/tests.rs](../../crates/sfm-explorer/src/index_files/tests.rs),
headless over the index's workspace fixture, which writes a `.sift` file and a
photograph per image. Covered: the cluster-patches path being the `.sfmr`'s stem
beside it in one convention, and absent on an unsaved node; a build writing a file
with both sections, the node's images in its order and the index's content hash,
that reads current; **the file equalling, array for array and bit for bit, the two
command-line steps re-derived independently from the same index and photographs**
-- the self-join and clustering as the binding ran them, the detections read from
the `.sift` files, the photographs read through a cache of their own as `sfm
cluster-patches` reads them, the refinement in one call with the options it passes
-- with photographs whose patches pin a position, so members are measured, both in
core and out of core (the demo's 1920 x 1080 photographs in no workspace and in
one, the two reading the same stored levels); an index with its rows in another
order giving the same clusters, and one that lacks an image's features refused;
each staleness cause with its own sentence -- features extracted again, another
index, no index, a version that removes an image, a file over other
images, a clusters file with no patches section; the look at an absent file being
silent and remembered, and a later session finding both files with rows
of the viewer's own. The build: its label reading *Build* then *Rebuild*, and the
rebuild writing both in place; one build making both files current; an index that is
there kept, byte for byte, while the missing cluster patches are made; both made after
the features changed, the index beside the first one; fractions in both halves under
all eight phases, ending at the end; a cancel in the cluster half handing back the
index it wrote and writing no cluster patches; a missing photograph failing the
cluster half naming the file; cluster patches opened by a path spelled another way
kept spelled as the build spells them; the open and the close refusing when there is
nothing to do; and the *Open...* dialog's directory: beside the `.sfmr`, beside a file
opened from another directory, and none for a node from no file. The remedy: on a node
with no `.sift` file, Resect Image's refusal, the search's and Create Track Here's
note naming the `.sift` build before the index build, and the index build's own
refusal ending on the `.sift` build; on version 1 `sfmtool` settings, naming neither
build; and with a `.sift` file, the build alone, as *Rebuild* once a stale
cluster-patches file is open. The rows are tested in
[scene_graph/tests.rs](../../crates/sfm-explorer/src/scene_graph/tests.rs), the wire
in [mcp/tests/render.rs](../../crates/sfm-explorer/src/mcp/tests/render.rs) (the
`index_files` object on `get_bench` and `get_scene`, the tools, and a build over a
node whose cluster patches are missing keeping its index).

The `.sift` build is tested in
[sift_files/tests.rs](../../crates/sfm-explorer/src/sift_files/tests.rs), over a
node whose workspace holds a seoul_bull photograph per image: the label reading
the switch on a `colmap` node and the build on an `sfmtool` one; the refusals
without a workspace and for a switch over feature indexes; a build on an `sfmtool`
node writing every file at the node's own prefix, pushing no version, reporting
the node in `Polled::installed` and making *Build Index Files* live, and a second
build skipping every file; a switch pushing one version with the default options
and prefix, leaving `.sfm-workspace.json` as it was, and undone by Undo; a
cancelled switch pushing nothing; an index looked for again, and not there, when a
build rewrites a `.sift` file; the same when the switch is undone, and the index
found again after the redo; and the refusal of a version 1 `sfmtool` definition,
on embedded patches and on feature indexes, naming sfmtool 0.4.1 and writing
nothing. The entry's place above *Build Index Files* is tested in
[scene_graph/tests.rs](../../crates/sfm-explorer/src/scene_graph/tests.rs) and
[track_view/body/tests.rs](../../crates/sfm-explorer/src/track_view/body/tests.rs),
and the tool in
[mcp/tests/render.rs](../../crates/sfm-explorer/src/mcp/tests/render.rs).

## Non-goals

The viewer does not watch the filesystem, and does not verify a file's contents
beyond what its state needs. A build writes the files at the paths of § "Where the
files live" only; cluster patches under another name are made outside the viewer and
opened with *Open...* or `open_cluster_patches`.
