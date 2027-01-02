# Workspace Cache

Many operations on a reconstruction read the photographs its images were made
from: they need, for each image, the camera, the pose and the pixels. The
workspace cache is the object they ask. It belongs to one workspace, the
directory that holds the photographs. Given a reconstruction and a set of its
images, it reads those photographs, checks that each has the size the image's
camera says, and answers one view per image, ready for the functions that
compare patches of the photographs. What it has read stays in memory under a
byte budget, so the next operation on the same images decodes nothing.

It also answers the workspace's [SIFT index](../../gui/sift-index.md) of a
reconstruction's images, a file with every SIFT descriptor of those images, by
which an operation finds the images that show a patch. Where the index, or the
`.sift` feature files it is made from, are not in the workspace yet, the request
builds them there first. It answers the workspace's
[cluster patches](../../gui/index-files.md) of the images in the same way: the index's
features grouped into candidate tracks, built where they are missing, with the index and
the feature files that they are made from.

The photographs themselves are kept by the
[photograph cache](../camera/photograph-cache.md), which knows files and not
reconstructions. The workspace cache is the step above it, which works out from
a reconstruction which files to ask for and what the answers are views of.

## Rust API

The cache is `sfmtool_core::workspace::cache`, in
[cache.rs](../../../crates/sfmtool-core/src/workspace/cache.rs). The
[Python class](#python-binding) is `sfmtool.workspace.WorkspaceCache`.

```rust
/// A handle: a clone is the same cache.
#[derive(Clone, Debug)]
pub struct WorkspaceCache { /* … */ }

impl WorkspaceCache {
    pub fn new(workspace_dir: &Path, photographs: Arc<PhotographCache>,
        options: WorkspaceCacheOptions) -> Self;
    /// A cache that answers with these photographs, one per image of the
    /// reconstruction in order, in place of the files. It builds nothing.
    pub fn with_photographs(workspace_dir: &Path, photographs: Vec<TiledPhotograph>)
        -> Self;
    pub fn workspace_dir(&self) -> &Path;
    /// Whether it serves the reconstructions of this directory.
    pub fn is_of(&self, workspace_dir: &Path) -> bool;
    pub fn photographs(&self) -> &Arc<PhotographCache>;

    /// The photographs of `images` read; one that cannot be, or is not its
    /// camera's size, fails the call.
    pub fn read_views(&self, recon: &SfmrReconstruction, images: &[usize],
        progress: &Progress<'_>) -> Result<ReadViews, WorkspaceCacheError>;

    /// The same, with such an image left out instead.
    pub fn read_available_views(&self, recon: &SfmrReconstruction, images: &[usize],
        progress: &Progress<'_>) -> Result<ReadViews, WorkspaceCacheError>;

    /// Whether each file is there and none is remembered as unreadable.
    /// Decodes nothing.
    pub fn check_photographs(&self, recon: &SfmrReconstruction, images: &[usize],
        progress: &Progress<'_>) -> Result<(), WorkspaceCacheError>;

    /// The workspace's SIFT index of the reconstruction's images, or why there
    /// is none. Builds what is missing, unless `build_missing` is off.
    pub fn sift_index(&self, recon: &SfmrReconstruction, progress: &Progress<'_>)
        -> Result<Result<OpenSiftIndex, SiftIndexAbsent>, WorkspaceCacheError>;

    /// The same, with what is left of `progress`'s range for the caller's work.
    pub fn sift_index_and_rest<'p>(&self, recon: &SfmrReconstruction, progress: &Progress<'p>)
        -> Result<(Result<OpenSiftIndex, SiftIndexAbsent>, Progress<'p>), WorkspaceCacheError>;

    /// Whether `sift_index` would build something, by the files as they are now.
    pub fn would_build_sift_index(&self, recon: &SfmrReconstruction,
        progress: &Progress<'_>) -> bool;

    /// Whether the index is there now. Builds nothing and waits for no build.
    pub fn look_for_sift_index(&self, recon: &SfmrReconstruction, progress: &Progress<'_>)
        -> SiftIndexLook;

    /// The workspace's cluster patches of the reconstruction's images, read whole,
    /// or why there are none. Builds what is missing, unless `build_missing` is off.
    pub fn cluster_patches(&self, recon: &SfmrReconstruction, progress: &Progress<'_>)
        -> Result<Result<Arc<MatchesData>, SiftIndexAbsent>, WorkspaceCacheError>;

    /// The same, with what is left of `progress`'s range for the caller's work.
    pub fn cluster_patches_and_rest<'p>(&self, recon: &SfmrReconstruction,
        progress: &Progress<'p>)
        -> Result<(Result<Arc<MatchesData>, SiftIndexAbsent>, Progress<'p>), WorkspaceCacheError>;

    /// Those that are there, read whole. Builds nothing and waits for no build.
    pub fn read_cluster_patches(&self, recon: &SfmrReconstruction, progress: &Progress<'_>)
        -> Result<Result<Arc<MatchesData>, SiftIndexAbsent>, WorkspaceCacheError>;

    /// Whether `cluster_patches` would build something, by the files as they are now.
    pub fn would_build_cluster_patches(&self, recon: &SfmrReconstruction,
        progress: &Progress<'_>) -> bool;

    /// Whether they are there now, by the file's metadata.
    pub fn look_for_cluster_patches(&self, recon: &SfmrReconstruction,
        progress: &Progress<'_>) -> ClusterPatchesLook;

    pub fn stats(&self) -> WorkspaceCacheStats;
}

pub struct WorkspaceCacheOptions {
    pub sift_index: KdfOpenOptions,  // how an index file is opened
    pub open_sift_indexes: usize,    // how many are kept open, 2 by default
    pub loaded_cluster_patches: usize, // how many are kept in memory, 1 by default
    pub build_missing: bool,         // on by default
}

/// An open index with its rows matched to the reconstruction's images and every
/// image's keypoints.
#[derive(Clone)]
pub struct OpenSiftIndex { /* … */ }
impl OpenSiftIndex {
    pub fn source(&self) -> SiftIndexSource<'_>; // what the descriptor searches take
    pub fn index(&self) -> &FoundSiftIndex;      // the file, its key, the forest
}

pub struct SiftIndexLook {
    pub found: Result<Result<FoundSiftIndex, SiftIndexAbsent>, WorkspaceCacheError>,
    /* … */
}
impl SiftIndexLook {
    /// Whether the index file has come, gone or changed since, by one stat.
    pub fn index_moved(&self) -> bool;
}

pub struct ClusterPatchesLook {
    /// The file with its key and its counts.
    pub found: Result<Result<FoundClusterPatches, SiftIndexAbsent>, WorkspaceCacheError>,
    /* … */
}
impl ClusterPatchesLook {
    pub fn file_moved(&self) -> bool; // as `index_moved`
}

pub const FIND_SIFT_INDEX_PHASE: &str = "find the SIFT index";
pub const BUILD_SIFT_FEATURES_PHASE: &str = "build SIFT features";
pub const BUILD_SIFT_INDEX_PHASE: &str = "build SIFT index";
pub const FIND_CLUSTER_PATCHES_PHASE: &str = "find the cluster patches";
pub const BUILD_CLUSTER_PATCHES_PHASE: &str = "build cluster patches";

#[derive(Clone)]
pub struct ReadViews { /* … */ }

impl ReadViews {
    /// One view per image, a one-pixel placeholder where there is no photograph.
    pub fn views(&self) -> Vec<ProjectedImage<'_>>;
    /// One entry per image, `None` where there is no photograph.
    pub fn available_views(&self) -> Vec<Option<ProjectedImage<'_>>>;
    pub fn photographs(&self) -> &[Option<Arc<TiledPhotograph>>];
    pub fn tally(&self) -> &GetManyTally;
    pub fn wrong_size_count(&self) -> usize;
}

pub struct WorkspaceCacheStats {
    pub photographs: PhotographCacheStats,
    pub open_sift_indexes: usize,
    pub loaded_cluster_patches: usize,
}

pub enum WorkspaceCacheError {
    Photograph { image: String, error: GetError },
    PhotographSize { index: usize, image: String, photograph: (u32, u32), camera: (u32, u32) },
    NoSuchImage { index: usize, image_count: usize },
    Cameras(String),
    OtherWorkspace { reconstruction: PathBuf, cache: PathBuf },
    SiftIndex(SiftIndexError),           // a .sift file or an index cannot be read
    /// Another tool's features are needed, and there are none.
    FeaturesOfAnotherTool { tool: String, observations_index_them: bool },
    SiftFiles(BuildSiftFilesError),      // features cannot be extracted
    BuildSiftIndex(BuildSiftIndexError), // the index cannot be built
    MipmapOptions(WorkspaceConfigError), // the workspace file cannot be read
    ClusterPatches { path: PathBuf, problem: String }, // the file cannot be read
    BuildClusterPatches(BuildClusterPatchesError),     // or cannot be built
    SuppliedPhotographs { photographs: usize, images: usize }, // not one per image
    Cancelled,
}
```

An operation that reads the photographs of `images`, and one that reads the index:

```rust
use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheOptions};

let options = WorkspaceCacheOptions::default();
let cache = WorkspaceCache::new(&recon.workspace_dir, Arc::clone(&photographs), options);
let read = {
    let phase = progress.phase("decode images");
    cache.read_views(&recon, &images, &phase)?
};
let (next, report) =
    refine_normals_by(&recon, &read.views(), &pool, &step, None, progress)?;

match cache.sift_index(&recon, progress)? {
    Ok(index) => search(index.source()),
    Err(absent) => go_on_without(absent), // NotBuilt, NoFeatures or NotWritable
}
```

Why it is shaped this way:

- **`ReadViews` owns what the views borrow.** A `ProjectedImage` borrows a
  camera, a pose and a photograph, so something has to hold the three while a
  kernel runs. `ReadViews` borrows neither the reconstruction nor the cache, so
  a worker thread can hold it. It holds no pixel under a budget over 0: each
  photograph reads its tiles through the photograph cache.
- **One entry per image of the reconstruction, not per image asked for**,
  because the patch kernels index their views by image index.
- **Two reads, because callers want two things.** Most operations fail on a
  photograph they cannot read, since a result computed without it would differ
  for a reason nobody sees. Some do without it. The second read has a method of
  its own rather than a setting of the first, so its caller sees by the name
  that it has to use `available_views`. A photograph that is not its camera's
  size is treated in both as one that cannot be read, since a kernel would
  sample it at the wrong pixels.
- **It opens no phase**, as `PhotographCache::get_many` opens none. The callers
  name the phase differently and say different things in its note, which they
  write from `tally` and `wrong_size_count`. The count of `images` is reported
  through the `Progress` they pass.
- **The photograph cache is given, in an `Arc`.** Caches of several workspaces
  can then share one budget. `stats` reports the shared cache, so it counts
  every workspace that uses it.
- **An absent index is an answer and not an error**, because an operation with
  another source goes on without one. What the caller cannot do anything about,
  such as a damaged file, is an error.
- **`would_build_sift_index` and `would_build_cluster_patches` are questions of their own**,
  because the viewer gives a run that builds another queue than one that does not,
  before the run starts. Each says `false` where the request could build nothing,
  because no image has a `.sift` file and none can be extracted
  ([background-tasks.md](../../gui/background-tasks.md#two-queues)).
- **A look and a request are two methods.** A panel that shows whether there is an
  index must not build one and must not wait for a build, and an operation that
  reads it must have it.
- **`sift_index_and_rest` and `cluster_patches_and_rest` divide the progress bar
  themselves**, because only the look
  tells whether anything is built, and the caller cannot divide its range before
  that. Where something is built, the build has three quarters of the range and the
  caller the last one; where nothing is, the caller has all of it.

## Reading a set of images

**Order and repeats.** `images` can come in any order and name an image twice.
Each is read once, and where several fail, the error is that of the lowest
index.

**The files are looked for first.** `read_views` begins with what
`check_photographs` does, so a missing file fails the call at the cost of a stat
per image and decodes nothing. Where one photograph is missing and another does
not decode, the missing one is therefore the one reported. Then the misses are
decoded in parallel, which is why neither read may be called from inside a
parallel loop. The sizes are compared last, once every photograph has been
read. `read_available_views` does not look first, since a missing file does not
stop it.

**What the check can tell.** `check_photographs` asks
`PhotographCache::check_file` of each image. That finds a file that is not
there, and a failure the photograph cache remembers for the file as it is now.
A file that has changed since it failed passes. A file that is there and does
not decode passes until a read has tried it, and so does a photograph of the
wrong size. A photograph put in the photograph cache with `insert` passes with
no file behind it while a tile of it is kept, since a read answers it.

**Cancelling.** Each request polls its `Progress` before each file it looks for
and as `get_many` does. What was decoded before stays in the photograph cache.

## Photographs that are not files

`with_photographs` makes a cache for a caller that holds the photographs decoded, such as
one that made them in memory. The photographs are kept for as long as the cache is, under
no budget, and no request looks at a photograph file, so none need exist. The three
photograph requests answer from them as from files:

- **The photographs belong to a reconstruction by their count.** A request for one with
  another count of images is refused with `SuppliedPhotographs`, whichever images it asks
  for, since which photograph is of which image is not known then. So every image that the
  reconstruction has, has a photograph, and an index past its last image is `NoSuchImage`.
- **A size that is not the camera's** fails `read_views` and is left out by
  `read_available_views`.
- **The tally** counts every image as `reused`. `photographs()` is a photograph cache of
  this one's own, which holds none of them, so its counts stay 0.

Such a cache writes no file. `sift_index` finds an index that the workspace has and
answers `NotBuilt` or `NoFeatures` otherwise, since features extracted from the
workspace's files would not be of the photographs supplied. `cluster_patches` finds a
file that is there too, and builds none.

## The SIFT index

Which file is the index of a reconstruction, and what is in it, is
[gui/sift-index.md](../../gui/sift-index.md). The cache looks for it, keeps it open
and builds what is missing.

**What a look reads.** It stats every `.sift` file and the index file. The key,
which needs the metadata of every `.sift` file, is kept for the state of the files it
was computed from, so it is read again only when a file has come, gone or changed its
length or modification time. The index file is opened again only when it has changed.
The states are read before what they are the states of, so a file that changes during
a look is seen by the next one. A file whose own contents name another key is not
used, and is warned of once for as long as it stays as it is.

**How an index is opened.** With the defaults of `KdfOpenOptions`, but for
`archive_readers`, which is one for each thread of the rayon pool: operations
search the index from every thread, and with fewer handles than threads the reads
wait for each other on Windows
([measured](../features/lazy-kdforest-query-measurements.md#number-of-archive-readers)).

**What stays open.** The cache holds the `open_sift_indexes` indexes asked for last,
each with the keypoints read for it. An index that somebody else still holds is not
opened a second time after the cache has let go of it, so there is one open forest for
a file in a process that uses one cache for the workspace.

**What a request builds.** Where an image has no `.sift` file, or the workspace has no
index of the images that have one:

1. The photographs of the images without a `.sift` file are looked for, and one that is
   missing fails the request before anything is extracted.
2. Their features are extracted with the settings that the reconstruction records, by
   [`build_sift_files`](../features/sift.md#building-sift-files), in the phase `build SIFT
   features`. A `.sift` file that is there is left as it is, also one that is older than
   its photograph.
3. The index of every image that has a `.sift` file then is built, unless it is there, in
   the phase `build SIFT index`, whose status is *"Building the SIFT index of N images"*.

Each phase is open only while that is built, so a surface tells by it which cache an
operation is building. The look is in a phase of its own, `find the SIFT index`.

**Features of another tool are not extracted.** Where the reconstruction records another
feature tool than `sfmtool`, a request uses the `.sift` files that tool made. Where no
image has one, it fails with `FeaturesOfAnotherTool`, whose message names the tool and what
a person can do:

- Get that tool's files. For `colmap` and `opencv` the message says to extract them with
  that tool, as `sfm sift --extract` does in a workspace that names it. For
  `sfmtool-undistort` it says to run `sfm undistort` again, the only command that writes
  those files. For any other tool, `none` included, it names no command.
- Use SfM Explorer's *Switch SIFT Extraction to sfmtool*
  ([gui/index-files.md](../../gui/index-files.md#switching-the-sift-extraction)), for every
  tool. This is left out where the observations are feature indexes into that tool's files,
  since the switch is refused there.

A request never changes what the reconstruction records.

**Images are left out** of the index where they have no file and others do, for another
tool, and where the record holds `sfmtool` settings that no `.sift` file is written from
any more. A warning says how many and why, and for `colmap` and `opencv` names the command
that extracts them. Where no image has a file and the tool is `sfmtool`, the answer is
`NoFeatures`.

**A workspace that cannot be written** answers `NotWritable`, with a warning that names
the file. If some `.sift` files could not be written and the index of the others is
there, that index is the answer.

**Two requests at once.** One request of a cache builds at a time. A second one that has
to build waits, with the status *"Waiting for another build of index files"*, and then
looks again: it finds what the first built, or builds the rest where the first was
cancelled or failed. Its own `Progress` cancels its wait. A request that finds its index
does not wait. Two processes that build one index each write a whole file, and the last
one written stays.

**Cancelling.** The extraction stops between images and the index build inside its three
phases. The `.sift` files that were written are whole and stay, and the index file is
put in its place only once it is whole, so the next request does the rest.

**With `build_missing` off** a request writes no `.sift` file and no index, and answers
`NotBuilt` or `NoFeatures`, also for another tool's features. It does not change what the
photograph cache does about
mipmaps. A build uses the rayon pool, so neither `sift_index` nor `cluster_patches` may
be called from inside a parallel loop.

## The cluster patches

Which file holds the cluster patches of a reconstruction's images, its key and what is in
it, is [gui/index-files.md](../../gui/index-files.md). The key and the build are core's
`bench::cluster_patches`:

```rust
/// Names one file by the SIFT index it is made from, the build's settings, the
/// workspace's `mipmap_options` and the `.matches` format version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClusterPatchesKey(/* … */);
impl ClusterPatchesKey {
    pub fn of(index: SiftIndexKey, mipmap_options: Option<&MipmapOptions>) -> Self;
    /// The JSON object the key is the hash of, which a build writes into the file.
    pub fn record(index: SiftIndexKey, mipmap_options: Option<&MipmapOptions>) -> Value;
    /// `<workspace_dir>/.sfm-cluster-patches/<key>.matches`.
    pub fn file_path(&self, workspace_dir: &Path) -> PathBuf;
    pub fn open_file(&self, workspace_dir: &Path, progress: &Progress<'_>)
        -> Result<Option<FoundClusterPatches>, MatchesError>;
}

pub fn build_cluster_patches(recon: &SfmrReconstruction, index: &FoundSiftIndex,
    photographs: &PhotographCache, progress: &Progress<'_>)
    -> Result<BuiltClusterPatches, BuildClusterPatchesError>;
```

**What a look reads.** Where the workspace has no `.sfm-cluster-patches` directory it is
one stat. Otherwise it stats the `.sift` files, whose state gives the index's key as it
does for the index, reads the workspace's `mipmap_options` and stats the file the key
names. The file's metadata is read once for each state of the file. The index's file is
not looked at, so cluster patches are found also where the index has been deleted.

**What a request reads.** It looks, in the phase `find the cluster patches`, and then reads the whole file, unless the cache still
holds it as it is on disk. The cache holds the `loaded_cluster_patches` files asked for
last, so resecting one image after another reads the file once. The file's image table is
the index's and not the reconstruction's, so a reader matches its images by name.

**What a request builds.** Where an image has no `.sift` file, or the workspace has no
cluster patches of the images that have one, `cluster_patches` builds what is missing, in
this order: the `.sift` files and the SIFT index, as a request for the index does and in
its phases, and then the cluster patches, in the phase `build cluster patches`, whose
status is *"Building the cluster patches of N images"*. Where the cluster patches are
there and every image that can have a `.sift` file has one, nothing is built, also where
the index has been deleted. A cancel keeps the files that are finished, so a request
cancelled while it makes the cluster patches keeps the index. Of the part of the bar that
a build has, the index takes an eighth where it is built from features that are there, and
the features and the index a half where features are extracted.

**A workspace that cannot be written.** Where the index cannot be, the answer is
`NotWritable`, with a warning that names the file. Where only the file of the cluster
patches cannot be, the answer is the cluster patches just made, with the warning *"The
cluster patches are not kept: ..."*, and the next request makes them again.

**`read_cluster_patches` builds nothing**, whatever `build_missing` says: a missing file is
`NotBuilt`, or `NoFeatures` where no image has a `.sift` file. It opens no phase. It is what
the request reads the file with, for a caller that wants only what is there.

## Removing files that nothing uses

The cache builds files and deletes none: each new set of images, new extraction and new
format version leaves another index and other cluster patches.
[`clean_workspace`](../../cli/workspace/ws-clean-command.md#interface), which `sfm ws
clean` calls, deletes those with the key of no `.sfmr` file in the workspace. A file that
it deletes while a cache holds it open, or that an unsaved reconstruction uses, is built
again by the next request that finds it missing.

## Which workspace a reconstruction belongs to

A cache serves one workspace and refuses a reconstruction of another with
`OtherWorkspace`, before it looks at a file. The directories compared are the
cache's and the reconstruction's `workspace_dir`.

One workspace can be spelled in several ways: a reconstruction read from a file
holds its canonical directory, the path the file recorded, or an ancestor of the
file's path as the caller spelled it
([`resolve_workspace_dir`](../../../crates/sfmtool-archive-io/src/workspace.rs)),
and one made in Python holds the path it was given. So the two match when they are equal as
written, which needs no look at the disk, or when both exist and are canonically
the same directory. A reconstruction made in memory has an empty
`workspace_dir`, which matches only a cache made with an empty one.

The rule decides only which cache serves a reconstruction. The key of a
photograph stays the reconstruction's own `workspace_dir` joined with the
image's name, so two spellings of one workspace cost a second decode and are
never wrong.

## Python binding

`sfmtool.workspace.WorkspaceCache(workspace_dir, photographs=None, build_missing=True)`,
in [workspace.rs](../../../crates/sfmtool-py/src/workspace.rs), is the cache that
`sfmtool.ops.run` and the function of each op take as `cache`:

```python
from sfmtool import ops
from sfmtool.workspace import WorkspaceCache

cache = WorkspaceCache(recon.workspace_dir)
done = ops.refine_all_normals(edited, cache=cache)
done = ops.expand_all_track_views(done.reconstruction, cache=cache)
print(cache.photographs.stats()["decodes"])  # each photograph once
```

`photographs` is the `sfmtool.photographs.PhotographCache` to read through, which caches of
several workspaces can share, or `None` for one at the default budgets. The attribute of
that name is the object given or made, and a function that takes a `PhotographCache`,
such as `ImagePyramidSet.read`, takes it. `workspace_dir` and `build_missing` read back
what was given. The class has no method: an op's run asks the requests. It has no form of
`with_photographs`, which `sfmtool.ops` offers as `images=`.

## Who reads through it

| Reader | Read | Phase |
|--------|------|-------|
| The bench's normal steps, Refine All Normals, Expand All Track Views, Drop Patch Surfaces, Fill Surface Gaps, Build Patch Cover, Calibrate Colour Model and Calibrate Images Not Calibrated, inside the run of their ops on every surface, `read_views` in [photographs.rs](../../../crates/sfmtool-ops/src/photographs.rs) | `read_views` | `decode images` |
| The viewer's other photometric steps, `ViewSources::decode` in [edits.rs](../../../crates/sfm-explorer/src/state/edits.rs) | `read_views` | `decode images` |
| *Add Image to Tracks*, `ViewSources::decode_available` | `read_available_views`, then, where the added image was left out, `read_views` of it for the reason | `decode images` |
| The Track Table's reference picks, `pick_reference` in [picks.rs](../../../crates/sfm-explorer/src/track_table_panel/picks.rs) | `read_available_views` of one point's images | none |
| `ImagePyramidSet.read` of a reconstruction, [patches/views.rs](../../../crates/sfmtool-py/src/patches/views.rs) | `read_views` | none |
| The colour calibrations, *Clear Inconsistent Colour* and the display bitmap render in core, which take a `&PhotographCache` | `read_available`, the crate's own form of `read_available_views` | `decode photographs` |

The SIFT index is read through it by the runs of an op that asks for the index, in the
viewer and from Python, and by the runs of the viewer's descriptor search, *Create Track
Here* and *Find Nearby Tracks*, all with `sift_index_and_rest`; by the viewer's rows, which
look and build nothing
([gui/sift-index.md](../../gui/sift-index.md#when-it-is-looked-for-again)).

The cluster patches are read through it by the runs of
[*Resect Image*](../../gui/edits/resect-image.md), in the viewer and from Python, and by
those of *Create Track Here* and *Find Nearby Tracks*, all with
`cluster_patches_and_rest`; and by the viewer's rows, which look.

- **The viewer has one cache for each workspace** of its loaded nodes
  (`AppState::workspace_cache`), all over its one photograph cache, so that its nodes and
  runs share the open indexes. It goes when the last node of the workspace closes.
- **`sfmtool.ops` takes the caller's**, or makes one for the run. With photographs that
  the caller supplies in place of the files it makes one with `with_photographs`.
- **An `sfm xform` run has one** for all its steps. A step that runs an op is given it, and
  another step that reads photographs its photograph cache.
- **An op's run is handed it** in its context (`OpContext::cache`,
  [ops.md](../../ops.md)) on every surface, and every registered op that reads
  photographs, the index or the cluster patches loads them through it inside its run.
- **`ImagePyramidSet.read` makes one for the call**, from the reconstruction's own
  `workspace_dir` and the caller's photograph cache, and so do the Track Table's picks,
  which read photographs alone.
- **The core functions call `read_available`**, which takes a `&PhotographCache`
  and reads in the reconstruction's own workspace, so it has no other workspace
  to refuse and fails only when it is cancelled.
- **`ImagePyramidSet.read` keeps a read of its own** for a list of paths and for
  a reconstruction with a `workspace_dir` given, which name files that are not
  the reconstruction's.
- **The cluster-patches build** reads a list of photograph files
  by path, through the photograph cache.

The bindings raise `get_err`'s exception for `Photograph` (`FileNotFoundError`,
`OSError` or `RuntimeError`), `InterruptedError` for `Cancelled`, what the binding of the
same read or build raises for `SiftIndex`, `SiftFiles`, `BuildSiftIndex`,
`ClusterPatches` and `BuildClusterPatches`, and `ValueError` for the rest.

## Testing

The tests are in
[cache/tests.rs](../../../crates/sfmtool-core/src/workspace/cache/tests.rs),
and the viewer's use of the cache is tested in
[state/edits/tests.rs](../../../crates/sfm-explorer/src/state/edits/tests.rs).

- A second read of the same images decodes nothing, by `stats`.
- A missing photograph fails `read_views` with no decode counted.
- A remembered failure fails the check until the file changes.
- A photograph of another size than its camera is refused by one read and left
  out by the other, and in the viewer fails the run, which pushes no version.
- Another spelling of the workspace directory is served, and another directory,
  one that is not there and an empty one are refused with nothing looked at.
- An image index or a camera index past the end is an error and no panic.
- A cancelled request decodes nothing.
- Supplied photographs answer every photograph request in a workspace with no file, with
  the views that files of the same pixels give, and those that are not one per image, of
  another size or for another workspace are refused.

The SIFT index is tested in
[cache/sift_index/tests.rs](../../../crates/sfmtool-core/src/workspace/cache/sift_index/tests.rs),
on one to three generated photographs of 96 x 72 pixels:

- A request builds the `.sift` files and the index that are missing, and nothing that is
  there; the next one builds nothing, opens no second forest and reports only its look.
- A build has three quarters of the bar, and a request that finds its index none.
- With `build_missing` off nothing is written, and the answer says why. So it is for a
  cache of supplied photographs, which finds an index that is there.
- A cancel while features are extracted, and one while the index is built, leave whole
  files only, and the next request does the rest.
- Two requests at once build once. The one that waits builds where the first was
  cancelled, and can be cancelled itself, and a look does not wait.
- Features of another tool are not extracted: the files that are there are used, with a
  warning of the images without one, and with none both requests fail, naming the tool
  and what a person can do for that tool.
  Features of old settings are not extracted either and are warned of.
- A missing photograph fails the request with nothing extracted, and a workspace that
  cannot be written is `NotWritable` with a warning.
- A reconstruction with its images in another order shares the forest and gets its own
  rows and keypoints.
- A look follows the files, and opens each file once.

The cluster patches are tested in
[cache/cluster_patches/tests.rs](../../../crates/sfmtool-core/src/workspace/cache/cluster_patches/tests.rs)
and
[bench/cluster_patches/tests.rs](../../../crates/sfmtool-core/src/bench/cluster_patches/tests.rs),
as [gui/index-files.md § Testing](../../gui/index-files.md#testing) lists: the file found
by the features and by nothing else of the reconstruction, the loaded file shared until
the file changes, and the key and the build. Of the requests:

- One builds the features, the index and the cluster patches that are missing, each in its
  phase and in that order, and nothing that is there, and `would_build_cluster_patches`
  says beforehand whether it does, as `would_build_sift_index` does for the index. Neither
  says so where no feature can be extracted and none is there.
- With `build_missing` off, and by `read_cluster_patches`, nothing is written.
- A cancel in each of the builds keeps the files that were finished and no partial one,
  and the next request builds the rest.
- A workspace where only the cluster patches cannot be written gives those just made, and
  one where the index cannot be is `NotWritable`, each with one warning.
- A build has three quarters of the bar, and a request that finds the file none.

## Non-goals

- **A single photograph cannot be asked for from inside a parallel loop.**
  [workspace-cache.md](../../drafts/workspace-cache.md) in the drafts proposes it.
- **Nothing is shared between processes.** Each has its own cache in memory;
  they share the files.
