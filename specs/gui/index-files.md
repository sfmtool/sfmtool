# Index Files

A reconstruction's **index files** are the two files of its workspace that a bench
search reads: its **SIFT index**, a `.kdf` that holds every SIFT descriptor of its
images arranged for nearest-neighbour queries, and its **cluster patches**, a
`.matches` that holds those descriptors clustered into candidate tracks and each
cluster refined into a patch. The second is made from the first, so the viewer builds
both with one operation, *Build Index Files*, and shows both in one group of the Scene
tree. The index has a spec of its own, [sift-index.md](sift-index.md); this one covers
the pair, the operation that builds them, and the cluster-patches file.

## Where the files live

The SIFT index is `<workspace>/.sfm-sift-indexes/<key>.kdf`, named by the images it is
of and the content of their `.sift` files
([sift-index.md](sift-index.md#where-the-file-lives)). The cluster patches are
`<workspace>/.sfm-cluster-patches/<key>.matches`, the key being 32 hex digits of what
the file is made from (§ "The key of the cluster patches"). So reconstructions of one
workspace with the same images share both files, and an edit that moves no image keeps
them. Both directories hold a `CACHEDIR.TAG`, as the mipmap directory does, so backup
tools can skip them, and both can be deleted: a build makes the files again. The viewer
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
until a build writes the workspace's.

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
  ([bench.md](bench.md) § "Create Track Here"). It goes on without a file that could
  not be built, because its transfer and sweep members read neither: the
  member that would have read it refuses, and when every member refuses, the refusal
  says why each file was missing (§ "Naming the first missing step"). A file that is
  damaged, or whose build fails, is missing for the run too, and is a warning in the
  run's row.
- **Find Nearby Tracks** ([bench.md](bench.md)) reads both in the same way, the cluster
  patches for its clusters source and the SIFT index for its constellation source, and
  goes on without a source whose file it could not get. A find with nothing usable says
  why in its row.
- **Resect Image** (the image menu's entry, and `resect_camera_image` on the
  wire) reads the cluster patches, whose clusters it uses beside the tracks as
  correspondences, each cluster as a track of its own
  ([edits/resect-image.md](edits/resect-image.md)). It **needs** the file, and fails with
  the reason where it cannot get one. The SIFT index is not read where the cluster patches
  are there.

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
`AppState::look_for_index_files` is the same look asked by the build of the files
as it starts, at the end of a run that asked for one of them, by a menu or a tooltip
that goes by them as it opens, and by a reply that reports them. What each asks, and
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
*"Cannot look for the cluster patches of ‹label›: ‹why›"*. *Build Index Files* replaces it.
A step does not: *Resect Image* fails, naming the file, and the others go on without it,
with a warning that names it.

## Building them

*Build Index Files* is one background task, `Build index files`
([background-tasks.md](background-tasks.md)), that writes the index and then the
cluster patches from it, both through the workspace's cache
(`WorkspaceCache::build_sift_index` and `build_cluster_patches`), at the paths their keys
name, replacing what is there. The node then looks for both, so it
has them with no further step, unless its images or `.sift` files have changed since the
build read them. The other nodes of the workspace with those images find them too. It is
live on a node whose images have at least one `.sift` file, saved or not, and
that nothing is running on (`AppState::build_index_files_refusal`). A node whose
images have no `.sift` file gets them from *Build SIFT Files*, the entry above it
(§ "Building the .sift files"), and the refusal for want of them ends naming that
entry, or why it cannot build them (§ "Naming the first missing step").

**An index that is there is kept when only the cluster patches are missing.** When the
workspace has the index of the node's images and not the cluster patches, the build
skips the index and makes the cluster patches from the index that is there, and its
Action Log row says the index was already there. Every other build writes both, so a node whose two files are
current rebuilds both, each in its place, and a node with no index gets
cluster patches made from the index the same build has just written. The entry
reads *Build Index Files* when the node has neither file and *Rebuild Index
Files* when it has either (`AppState::index_files_build_label`).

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
| `refine patches` | `sfm cluster-patches`' refinement with its defaults: a 12-unit patch, 25 samples a side, ZNCC 0.85, a shift of at most 2 times the member's refined scale, a 2.5 px bar on each member's ZNCC self-similarity radius (`sfmtool_core::patch::cluster_refine::refine_cluster_patches`), then the warp-consistency residuals. It is one call of the kernel, whose `clusters` count, about every hundredth of the clusters, is the phase's count and whose cancellation check before each cluster is the build's. The Action Log row of a finished build names the file, its clusters and members, how many members were not evaluated, and how many of those were refused for an affine shape elongated past `MAX_PATCH_ELONGATION`: *"… with 4420 clusters of 10985 members, 717 not evaluated (0 of them with an affine shape elongated past 16)"*. |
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

The two halves take an eighth and seven eighths of the bar when both are
built, and the cluster half takes the whole bar when the index is kept; inside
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
fails in its cluster half after writing its index still hands the index back,
so the node finds the file that is now on disk; the Action Log row says the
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
the Scene tree's four, and Track View's row menu, which has both below the search on a
node with no index. It is one background task, `Build SIFT files`, from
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
again, since its key holds the `.sift` files' content hashes, and the cluster patches
with it, whose key holds the index's. The node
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

The index files are made at the end of a chain of steps: the node's
images get `.sift` files, and the index files are built from those. A run builds the whole
chain itself, except that it extracts no features for a node whose recorded feature tool is
not `sfmtool`, or is `sfmtool` with version 1 settings. So where no image has a `.sift` file
and the run could extract none, what it says ends on one sentence that names what makes
them (`AppState::sift_files_remedy`): *"Build SIFT Files (the Index Files row in the Scene
tree) makes them."*, under that entry's present name (*Switch SIFT Extraction to sfmtool
and Build SIFT Files* on a node of another tool), or, where the `.sift` files cannot be
built, the sentence that greys the entry, such as the one for version 1 `sfmtool` settings
(§ "Building the .sift files").

These say it: the descriptor search's failure, *Create Track Here*'s refusal when every
member refuses, *Find Nearby Tracks*' row when it found nothing usable, and the refusal
that greys *Build Index Files*, *"No .sift file of ‹label› could be found, so there are no
descriptors to index."*, in every menu that offers the build and on the wire.

In front of it, a run says why it had no file, for each one it went without:

| Why | Of the index | Of the cluster patches |
|-----|--------------|------------------------|
| no image has a `.sift` file | *"no image has SIFT features to index"* | *"no image has SIFT features to make them from"* |
| the workspace cannot be written | *"the workspace cannot be written"* | the same |
| a file does not read, or a build failed | the error, which names the file | the same |

A run that found nothing over a node of another feature tool ends, for example:

> There was no SIFT index: no image has SIFT features to index. There were no cluster
> patches: no image has SIFT features to make them from. Switch SIFT Extraction to sfmtool
> and Build SIFT Files (the Index Files row in the Scene tree) makes them.

## The Scene tree rows

The node's last group row is **Index Files**, open by default, with the two
files under it ([scene-graph.md](scene-graph.md) § "Tree rows"):

```
▾   Index Files     2 of 2 current
      SIFT Index       37,167 descriptors
      Cluster Patches  5,117 clusters
```

The group row counts how many of the two are current, dimmed when neither is there.
Each child reads its size when current, `none` dimmed, and
`building...` while the build runs. Its hover carries its file and its counts, or, with
none, the directory a build would write one in, or why the look could not tell. The menus
of the three rows are one: *Build SIFT Files* directly above *Build Index Files*
(§ "Building the .sift files"), as in the reconstruction row's menu.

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

pub(crate) const BUILD_INDEX_FILES: &str = "Build Index Files";
pub(crate) const REBUILD_INDEX_FILES: &str = "Rebuild Index Files";

/// The directory of `node`'s workspace that its cluster patches are in.
pub(crate) fn cluster_patches_directory(node: &SceneNode) -> PathBuf;

/// What a bench step asks for the files it reads, on its worker. Each request builds
/// what is missing and gives back what is left of the progress bar for the step.
pub(crate) struct IndexFilesRequest { /* … */ }

impl IndexFilesRequest {
    pub(crate) fn recon(&self) -> &SfmrReconstruction;
    /// For a step that needs the index: the task's end where there is none.
    pub(crate) fn sift_index_and_rest<'p>(&self, progress: &Progress<'p>)
        -> Result<(OpenSiftIndex, Progress<'p>), Box<Finished>>;
    /// For a step that can do without either file. Only a cancel ends it.
    pub(crate) fn both_and_rest<'p>(&self, progress: &Progress<'p>)
        -> Result<(IndexFiles, Progress<'p>), Box<Finished>>;
}

/// Each file, or why the run goes without it.
pub(crate) struct IndexFiles {
    pub(crate) sift_index: Result<OpenSiftIndex, String>,
    pub(crate) clusters: Result<MatchesClusters, String>,
    pub(crate) remedy: Option<String>,
}

impl IndexFiles {
    /// The sentences of the files it went without, or `None` when it had both.
    pub(crate) fn note(&self, no_index: &str, no_patches: &str) -> Option<String>;
}

impl AppState {
    /// What a step on this node asks with, made when the step is started.
    pub(crate) fn index_files_request(&self, id: ReconId) -> Result<IndexFilesRequest,
    String>;

    /// The look for both files, the index first: a panel's each frame, and one
    /// that stats every `.sift` file.
    pub(crate) fn refresh_index_files(&mut self, id: ReconId);
    pub(crate) fn look_for_index_files(&mut self, id: ReconId);
    pub(crate) fn build_index_files_refusal(&self, id: ReconId) -> Option<String>;
    pub(crate) fn index_files_build_label(&self, id: ReconId) -> &'static str;
    pub(crate) fn start_build_index_files(&mut self, id: ReconId) -> Result<Option<u64>, String>;
    /// The build's work, owning what it reads, for the starter and the tests.
    pub(crate) fn build_index_files_job(&self, id: ReconId) -> Result<Job, String>;

    /// What the last look found: the file and its counts.
    pub(crate) fn cluster_patches(&self, id: ReconId) -> Option<&ClusterPatches>;
    pub(crate) fn cluster_patches_state(&self, id: ReconId) -> IndexFileState;
    /// Why the last look could not tell, or `None` when it could.
    pub(crate) fn cluster_patches_look_error(&self, id: ReconId) -> Option<String>;
}
```

**`both_and_rest` asks for the cluster patches first.** Their build makes the index too and
divides the bar between the two. Where it came to nothing to index, or to a workspace that
cannot be written, there is no index either, and the run does not try to build one a second
time. The step asks before it reads its photographs, so they are not held through a build.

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

The build is no version: the files are the workspace's, and nothing of the
reconstruction moves.

## The wire

The operation and its files have one set of names on the wire
([mcp-server.md](mcp-server.md)):

- `build_sift_files` `{ reconstruction_label }` starts the `.sift` build on a
  worker and answers as `fit_bench_track` does, with the version the switch
  pushed or `changed: false` when there was none.
- `build_index_files` `{ reconstruction_label }` starts the build on a worker
  and answers as `fit_bench_track` does.

No tool opens or closes either file.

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
name depends on what the `.sift` files hold when a build reads them, and so are the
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
- **The build:** its label reading *Build* then *Rebuild*, and the rebuild writing both in
  place; an index that is there kept, byte for byte, while the missing cluster patches are
  made; both made after the features changed, each beside the first one; a node never
  saved built as any other; fractions in both halves under all eight phases, ending at the
  end; a cancel in the cluster half handing back the index it wrote and writing no cluster
  patches; and a missing photograph failing the cluster half naming the file.
- **The remedy:** the index build's refusal on a node with no `.sift` file ending on the
  `.sift` build, and naming no build on version 1 `sfmtool` settings.
- **The bench steps that read the files**, in
  [index_files/tests/steps.rs](../../crates/sfm-explorer/src/index_files/tests/steps.rs),
  over a copy of six photographs with nothing built: the search building the features and
  the index alone, and the other two the cluster patches too; each given the slow queue
  where the index, the cluster patches or one `.sift` file is missing and the fast one
  otherwise, and keeping it; a file that comes back while the task waits built by nobody,
  and one that goes built in the fast queue; a cancel during the extraction leaving no
  index file; and, in a workspace that cannot be written, the search failing with the reason
  and the other two going on and naming it.

What the readers find is tested with their own steps. The rows are tested in
[scene_graph/tests.rs](../../crates/sfm-explorer/src/scene_graph/tests.rs), and the wire
in [mcp/tests/render.rs](../../crates/sfm-explorer/src/mcp/tests/render.rs) (the
`index_files` object on `get_bench` and `get_scene`, no tool that opens or closes a file,
and a build over a node whose cluster patches are missing keeping its index).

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
beyond that its record gives its name. It deletes no file of either directory.
