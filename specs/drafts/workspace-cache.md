# A workspace cache that op runs read through

**Status:** Draft

An op is one operation on a reconstruction, such as Refine All Normals or
Expand All Track Views, defined once and run from the viewer, MCP, Python and
`sfm xform`. Some ops read files besides the reconstruction: the workspace's
photographs, and the SIFT index, a search structure over the descriptors of
the reconstruction's `.sift` files. Today an op declares which of these a run
reads, and the surface that starts the run loads them first and passes them in.
This draft proposes one object, the **workspace cache**, that holds what has
been loaded from a workspace's files. A run would be given the cache and would
ask it for a photograph or the index when it needs one, which loads it on the
first request and keeps it for the next. A SIFT index that is not there yet, and
the `.sift` files it is made from, would be built by that request, as a
photograph's mipmap is today. The declarations would then go away.

*Workspace cache* is this draft's proposed term. The object is in memory only.
What it builds is files in the workspace, as the
[mipmap directory](../core/camera/mipmaps.md) is.

The draft would change these specs when built:

- [ops.md](../ops.md): `Op::Resources`, `OpReads` and the context.
- [operations.md](operations.md): [Images as a port](operations.md#images-as-a-port),
  the settled choice on how an op declares what its run reads, and the
  context a pipeline shares.
- [core/camera/photograph-cache.md](../core/camera/photograph-cache.md): the
  photograph cache would become one part of the workspace cache.
- [gui/sift-index.md](../gui/sift-index.md),
  [gui/index-files.md](../gui/index-files.md) and
  [workspace.md § "The SIFT Index"](../workspace/workspace.md#the-sift-index):
  where the index file is, how it is found, who builds it and who holds it open.

The maintainer's direction is a cache at the level of the workspace, of which
the photograph cache and possibly the SIFT index are parts, and which loads on
request instead of from declarations. Everything more specific than that is a
proposal, except the points marked "Decided by the maintainer". Alternatives
are given beside each choice, and
[Open questions](#open-questions) lists what the maintainer has to decide.

## Proposed Rust API

The module would be `sfmtool_core::workspace::cache`.

```rust
/// What has been loaded from one workspace's files, shared by everything that
/// reads them. Every method takes `&self`, and a clone is another handle on
/// the same cache.
#[derive(Clone)]
pub struct WorkspaceCache { /* Arc of the shared state */ }

#[derive(Clone, Debug)]
pub struct WorkspaceCacheOptions {
    /// How an index file is opened, its block cache's bytes included.
    pub sift_index: KdfOpenOptions,
    /// How many open SIFT indexes are kept, the least recently asked for
    /// dropped first.
    pub open_sift_indexes: usize,
    /// Whether a request builds the `.sift` files and the index it finds
    /// missing. `false` writes nothing for them and answers why there is none.
    pub build_missing: bool,
}

impl WorkspaceCache {
    /// A cache for the workspace at `workspace_dir`, reading its photographs
    /// through `photographs`, which several workspaces can share.
    pub fn new(
        workspace_dir: &Path,
        photographs: Arc<PhotographCache>,
        options: WorkspaceCacheOptions,
    ) -> Self;

    /// The photograph cache, for code that reads photographs or tiles by path.
    pub fn photographs(&self) -> &Arc<PhotographCache>;

    /// The views of `recon` for a kernel, with the photographs of `images`
    /// read and every other image a placeholder that no kernel samples.
    /// `images` is all that a run reads, or what it has found that it needs
    /// so far: a run can call this again with others. The misses decode in
    /// parallel within the build budget. Not for a call from inside a parallel
    /// loop, which takes `read_photograph`.
    pub fn read_views(
        &self,
        recon: &SfmrReconstruction,
        images: &[usize],
        progress: &Progress<'_>,
    ) -> Result<ReadViews, WorkspaceCacheError>;

    /// The photograph of one image of `recon`, for a run whose workers find
    /// out while they work which image they need. Can be called from any
    /// thread, a worker of a parallel loop included. Waits while another
    /// caller decodes the same photograph, and stops when `progress` is
    /// cancelled.
    pub fn read_photograph(
        &self,
        recon: &SfmrReconstruction,
        image: usize,
        progress: &Progress<'_>,
    ) -> Result<Arc<TiledPhotograph>, WorkspaceCacheError>;

    /// The workspace's SIFT index of the images of `recon` that have a `.sift`
    /// file, with the keypoints it is searched with, or why there is none.
    /// Finds the file by its `SiftIndexKey`. With `build_missing`, extracts
    /// the `.sift` files that are not there and builds an index that is not
    /// there first. Not for a call from inside a parallel loop.
    pub fn sift_index(
        &self,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Result<OpenSiftIndex, SiftIndexAbsent>, WorkspaceCacheError>;

    /// Whether the photographs of `images` can be expected to be read: each
    /// file is there and none is remembered as unreadable. Decodes nothing.
    pub fn check_photographs(
        &self,
        recon: &SfmrReconstruction,
        images: &[usize],
    ) -> Result<(), WorkspaceCacheError>;

    pub fn stats(&self) -> WorkspaceCacheStats;
}

impl ReadViews {
    /// One view per image, borrowing the cameras, poses and photographs here.
    pub fn views(&self) -> Vec<ProjectedImage<'_>>;
}

/// An open index, and which of its images is which of the reconstruction it
/// was asked for. The forest and the keypoints are shared with every other
/// holder of the same index.
impl OpenSiftIndex {
    /// The form core's descriptor search takes.
    pub fn source(&self) -> SiftIndexSource<'_>;
}

pub enum WorkspaceCacheError {
    /// The photograph of this image cannot be read.
    Photograph { image: String, error: GetError },
    /// The photograph is not the size its camera says.
    PhotographSize { image: String, photograph: (u32, u32), camera: (u32, u32) },
    /// The index file or a `.sift` file cannot be read, or the index cannot
    /// be built.
    SiftIndex(KdfError),
    /// The features of a photograph cannot be extracted.
    SiftFiles(BuildSiftFilesError),
    /// The reconstruction belongs to another workspace.
    OtherWorkspace { reconstruction: PathBuf, cache: PathBuf },
    Cancelled,
}
```

The key an index is found by would be in core's `bench::sift_index`, in place of
`sift_index_path` and `sift_index_staleness`
([The key](#the-key)):

```rust
/// Names one SIFT index of a workspace, by the images it holds features of and
/// the content of their `.sift` files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SiftIndexKey(u128);

impl SiftIndexKey {
    /// The key of the images of `recon` that have a `.sift` file, or `None`
    /// when none has. Reads the metadata of each `.sift` file, and extracts
    /// nothing.
    pub fn of(
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Option<Self>, KdfError>;

    /// Where the index with this key is: `<workspace_dir>/.kdf-cache/<key>.kdf`.
    pub fn index_path(&self, workspace_dir: &Path) -> PathBuf;
}
```

In `sfmtool-ops`, the context would hold the cache and nothing else:

```rust
#[derive(Clone, Copy)]
pub struct OpContext<'a> {
    pub cache: &'a WorkspaceCache,
}
```

`Op::run` would take `&OpContext<'_>` in place of `Self::Resources<'_>`.

### Example

Expand All Track Views, whose run reads the index only when that source is
switched on:

```rust
fn run(
    inputs: ReconstructionInput,
    params: &ExpandTrackViewsOptions,
    ctx: &OpContext<'_>,
    progress: &Progress<'_>,
) -> Result<(ReconstructionOutput, ExpandTrackViewsReport), OpError> {
    let (recon, map) = inputs.merged(progress);
    let [p_index, p_read, p_run] = progress.split([0.2, 0.8, 9.0]);
    let index = if params.sift_index.enabled {
        ctx.cache.sift_index(&recon, &p_index)?
    } else {
        Err(SiftIndexAbsent::NotBuilt) // not asked for: the source is off
    };
    let images = PhotographScope::All.images(&inputs.reconstruction);
    let read = ctx.cache.read_views(&recon, &images, &p_read)?;
    let pool = RegionPool::for_kernel_call();
    let index = index.as_ref().map(|index| index.source()).map_err(|why| *why);
    let (next, report) =
        expand_track_views(&recon, &read.views(), &pool, index, params, &p_run)?;
    // ... the output, as today
}
```

A caller makes one cache and passes it to every run:

```rust
let cache = WorkspaceCache::new(&recon.workspace_dir, photographs, Default::default());
let ctx = OpContext { cache: &cache };
let run = op.run(&inputs, &params, &ctx, &progress)?;
```

An op that learns what to read while it runs. This one is made up, and its
helper functions stand for its own work. It gets its first images from the SIFT
index, and each worker then finds one more image to read:

```rust
// Between parallel passes: one request for the images the index named.
let first = images_the_index_names(&recon, &index, params, &p_query)?;
let read = ctx.cache.read_views(&recon, &first, &p_read)?;
let tracks = build_tracks(&recon, &read.views(), &pool, params, &p_build)?;

// Inside a parallel pass: each worker asks for the image its track leads to.
let phase = p_grow.phase("grow tracks");
let quiet = phase.silenced(); // cancelled with the phase, reports nothing
let grown = tracks
    .par_iter()
    .map(|track| {
        let image = next_image(track);
        let photograph = ctx.cache.read_photograph(&recon, image, &quiet)?;
        let view = ProjectedImage {
            camera: &cameras[image],
            cam_from_world: &poses[image],
            source: &photograph,
        };
        grow(track, &view, &pool, &quiet)
    })
    .collect::<Result<Vec<_>, OpError>>()?;
```

### Why it is shaped this way

- **The cache is given, not declared.** A new kind of file would add a method to
  the cache and no type, trait impl or surface code. Today a new resource needs
  a `Resource` variant, a field of `OpReads`, a `Resources` impl and a branch in
  each surface that prepares it.
- **The kernels keep their signatures.** `refine_normals_by` and
  `expand_track_views` take `&[ProjectedImage]`, and `ReadViews` provides it.
- **Each op decides when it loads.** Decided by the maintainer: an op can load
  at the start of the run, or dynamically if it only learns what to load while
  it runs. The cache serves both, and neither is the rule. See
  [When an op loads](#when-an-op-loads).
- **There are two requests because the photograph cache has two.** `read_views`
  would call `PhotographCache::get_many`, which decodes misses in parallel on
  the rayon pool. `read_photograph` would call `PhotographCache::get`, which
  answers an `Arc<TiledPhotograph>` or an error that says why, and is what code
  already inside a parallel loop calls
  ([photograph-cache.md § "Implementation notes"](../core/camera/photograph-cache.md#implementation-notes)).
  It would add the image's path, the check of the photograph's size against
  its camera, and the image's name in the error. In both, tiles are lazy below
  the photograph: with a budget over 0, a photograph the cache answers holds
  no tile, and reads an evicted one again when a kernel samples it
  ([photograph-cache.md § "Reads through the cache"](../core/camera/photograph-cache.md#reads-through-the-cache)).
- **An absent index is an answer and not an error**, as in
  [ops.md](../ops.md#why-it-is-shaped-this-way), because the op decides what
  to do without one.
- **No index file is named.** Today's file is named after a `.sfmr` file, and a
  reconstruction does not hold the path it was opened from, so a caller has to
  name the file. An index found by [its key](#the-key) needs only what the
  reconstruction holds and the `.sift` files on disk.
- **The region pool leaves the context.** Each surface makes one per run with
  `RegionPool::for_kernel_call` today, so the op would make it.

### When an op loads

**An op that knows what it reads before it works** can ask for all of it at the
start, with one `read_views`. The misses decode in parallel, and a missing file
fails the run before any work is done.

**An op that learns what to read while it runs** asks then. It has to handle
four things:

- **Workers wait on a shared decode.** Workers that want one photograph at the
  same time wait inside the op's loop while one of them decodes it, and do no
  other work meanwhile.
- **A missing file fails the run partway.** The work done so far is lost. The
  run returns an error and no output, so nothing half done reaches the caller.
  A kernel that loads in a parallel loop has to stop its other workers and
  return the first failure, as `expand_track_views` does today for a tile that
  cannot be read again.
- **Its kernel takes another argument.** A kernel that loads in its loop cannot
  take a prepared `&[ProjectedImage]`. It would take the cache, or a function
  that answers an image's photograph. An op that loads between passes keeps the
  kernels' signatures, since each pass gets the views of its own `read_views`.
- **Decodes in progress can exceed the build budget.** `get` is granted one
  decode even when the budget is used up, so workers that call it at once can
  exceed the budget by one whole decode each.
  [photograph-cache.md § "The build budget"](../core/camera/photograph-cache.md#the-build-budget)
  rules this out: a caller that wants several photographs asks with one
  `get_many`, never with `get` from many workers of one parallel loop. An op
  stays within that rule by loading between passes: one pass collects the images
  the next one needs, and one `read_views` asks for them. An op whose workers
  must ask one by one breaks it, and the code has no form that avoids this:
  `try_reserve_build` refuses instead of waiting, and only the panels' decodes
  use it. What `read_photograph` should do is an
  [open question](#open-questions).

**Which form each op would use.** Of the five registered ops, the four that read
photographs know which before they work, and today get them all before `run`:

| Op | Photographs | Form |
|----|-------------|------|
| Grown Plane Normal, Masked Plane Normal | of the images the track observes | at the start |
| Refine All Normals | of the images that live points observe | at the start |
| Expand All Track Views | of every image | at the start |
| Prune Covered Observations | none | none |

Expand All Track Views finds each point's candidate images only while it runs,
and reads every image's photograph because any image can be one. It could load
dynamically later, and nothing here depends on that.

No registered op needs the dynamic form. Two operations of the viewer that
[operations.md](operations.md#every-constant-as-an-op) plans to make ops would
have a use for it: Create Track at Pixel and Find Nearby Tracks. Both decode
the photograph of every image first today. Create Track at Pixel tries up to
four ways of finding the pixel in other photographs and stops at the first that
succeeds. One of them asks the SIFT index which images match, and measures the
pixel's patch in those, so it knows them only from that answer
([`track_at_pixel/members.rs`](../../crates/sfmtool-core/src/bench/track_at_pixel/members.rs)).

## What exists today

### Photographs

[`PhotographCache`](../../crates/sfmtool-core/src/camera/photograph_cache.rs)
already loads on request. It keeps tiles of decoded photographs, keyed by the
photograph's path, and checks the file's length and modification time on each
`get`. Its key is the workspace directory joined with the image's name, not
made canonical, so two reconstructions of one workspace share its entries.
One cache can serve several workspaces: it reads each workspace's
`mipmap_options` for itself.

What is not on request is the step above it. Every caller works out which
photographs it needs, asks for all of them, and builds the views. The code that
does this for a reconstruction's images is written several times, and the
copies differ:

| Where | A photograph that cannot be read | One that is not its camera's size |
|-------|----------------------------------|-----------------------------------|
| Viewer, [`ViewSources`](../../crates/sfm-explorer/src/state/edits.rs) | the step fails (`decode`), or the image is left out (`decode_available`) | not checked |
| Python, [`ops/photographs.rs`](../../crates/sfmtool-py/src/ops/photographs.rs), and `ImagePyramidSet.read` in [`views.rs`](../../crates/sfmtool-py/src/patches/views.rs) | the call raises | the call raises |
| Core, `ReadViews` in [`calibrate.rs`](../../crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs), and the same reads written out in [`inconsistent_colour.rs`](../../crates/sfmtool-core/src/reconstruction/inconsistent_colour.rs) and [`display_bitmaps.rs`](../../crates/sfmtool-core/src/patch/display_bitmaps.rs) | the image is left out | the image is left out |
| Viewer, `pick_reference` in [`picks.rs`](../../crates/sfm-explorer/src/track_table_panel/picks.rs), for the images of one point, with one `get` each | the image is left out | the image is left out |

`read_views` would replace these. The table shows it needs a way to leave
images out, for the callers that do so; the op runs of today all fail instead.
`ImagePyramidSet.read` also takes a list of paths, or a `workspace_dir` other
than the reconstruction's. `read_views` serves neither, so those two forms
would keep a read of their own.

The viewer holds one photograph cache for the whole application
(`AppState::photographs` in [`state.rs`](../../crates/sfm-explorer/src/state.rs)),
not one per workspace or per node. A Python process has none until a caller
makes one.

### The SIFT index

**Where the file is.** The index is a `.kdf` file beside one reconstruction,
`<stem>-sift-index.kdf`, and not one file per workspace
([gui/sift-index.md](../gui/sift-index.md#where-the-file-lives)). Core's
[`sift_index.rs`](../../crates/sfmtool-core/src/bench/sift_index.rs) names it
(`sift_index_path`), judges it (`sift_index_staleness`) and reads the keypoints
(`read_sift_index_keypoints`). A reconstruction saved under another name does
not find the index of the old one.

**What it records.** The file has an image table: each image's name, which is
its path relative to the workspace, the hash of its feature tool's settings, and
the content hash of its `.sift` file, or zeros for an image without one. It also
records the workspace's location and the feature settings and
`feature_prefix_dir` that the reconstruction records
([kdf-file-format.md](../formats/kdf-file-format.md#sift-references-and-descriptor-origins)).
It does not record the reconstruction.

**What makes it stale.** `sift_index_staleness` answers with a sentence at the
first of these: the table has another number of images than the reconstruction,
an image is not in the same row, or a `.sift` file on disk is gone, is new,
cannot be read or has another content hash. An index over more images than the
reconstruction's is stale too. The viewer asks again when a version changes
`image_fingerprint`, a digest of `feature_prefix_dir` and the image names in
order, which reads no file.

**Who builds it, and when.** Only the viewer's *Build Index Files* builds it,
when a person or an MCP client asks, and the code is in the viewer
(`build_index` in [`sift_index.rs`](../../crates/sfm-explorer/src/sift_index.rs)).
It writes one row for each image of the reconstruction, in the
reconstruction's order. No `sfm` command builds one. A Python script can write a
`.kdf` at any path with `write_kdf`.

**Who opens it.**

- **The viewer** opens the file when it first draws the node, and holds a
  `LazyKdForestU8` per node in `AppState::sift_indexes`, with its verdict. Two
  nodes with one index file open it twice. *Open...* adopts a file from any
  path. The keypoints are read again for each run.
- **Python** opens the file its caller names, judges it and reads the keypoints
  on every run
  ([`ops/sift_index.rs`](../../crates/sfmtool-py/src/ops/sift_index.rs)).
  `sfm xform` names the one beside its input, so a chain with two steps that
  read the index does all of this twice.

An open forest already reads its tree and descriptor blocks on request, through a
block cache of its own in the
[format crate](../../crates/sfmtool-kdf-format/src/cache.rs).

## What replaces each use of the declarations

`DynOp::reads` says what an op can read at any settings, and `DynOp::run_reads`
what a run at given settings reads. These are all their uses outside
`sfmtool-ops` and its tests, with what would replace each.

| Use today | Replacement |
|-----------|-------------|
| The viewer's [`op_job`](../../crates/sfm-explorer/src/state/edits/run_op.rs) asks `run_reads`, lists the images on the GUI thread, and has the worker decode them and read the keypoints before the run | The job gets the cache. The op lists and loads on the worker |
| Python's [`run_checked`](../../crates/sfmtool-py/src/ops.rs) asks `run_reads` and has three branches: nothing read, the index alone, and photographs | One branch, which passes the cache |
| Python's [`op_info(...)["reads"]`](../../crates/sfmtool-py/src/ops.rs), from `reads` | Removed, or kept as text in the op's doc. See [below](#knowing-in-advance-what-an-op-reads) |
| The docstrings of the functions of `sfmtool.ops` ([`ops/functions.rs`](../../crates/sfmtool-py/src/ops/functions.rs)) say whether `images`, `cache` and `sift_index_file` are used, from `reads` | One sentence each for `images` and `cache`, the same for every op. `sift_index_file` is removed |
| [`OpTransform`](../../src/sfmtool/xform/_op.py) takes `reads_photographs` and `reads_sift_index` from `op_info`, and [`apply_transforms`](../../src/sfmtool/xform/_apply.py) passes the cache and the index path to steps with them | Every op step gets the cache |
| Python tests that choose an op's arguments or expected reads by `op_info(...)["reads"]` | Pass the cache to every op |

MCP has no use of its own, since its op tools go through the viewer's
`start_op`.

The declarations also give the following behaviours.

### Refusing a run that cannot be served

**Today no surface refuses a run up front because a file cannot be read.**
The viewer's gate, `op_refusal`, is asked in each frame a menu is drawn, so it
reads no file. A missing photograph is reported from the worker, after
`get_many` has decoded every other photograph, and before the kernel starts.
`OpError::MissingResource` does not cover this: it means that the surface did
not prepare something the op declared, which is a programming error.

What is kept, and how:

- **Failing before the kernel starts** is kept for an op that loads at the
  start of `run`. The type system would no longer enforce it. A test can: run
  each such op on a reconstruction whose photographs are missing, and assert
  that it fails before it reports a phase of its own. It is given up for what
  an op loads while it works, where a missing file fails the run partway.
- **`check_photographs`** is the cheap question to the cache. `read_views` would
  ask it first, so a missing file fails the call at the cost of one stat per
  image, before it decodes anything. For an op that loads at the start this
  is earlier than today. It covers only the images it is given, so before a
  run it can cover only what is known by then, and nothing that the op finds
  out while it works. It cannot find a file that is there and does not
  decode, unless the cache already remembers the failure.
- **Before the run starts**, a surface cannot ask it for one op, since only the
  op knows which images it reads. The draft proposes not to ask, as today.
  The alternative is a method `Op::check_files(inputs, params, ctx)`, asked
  once when a person starts the run and never by a menu. It would list the
  images a second time, which is the declaration again in another form, and an
  op that loads dynamically could not list them all.
- **A missing index refuses nothing**, since the run builds it. What a surface
  could tell before the run is that the run will take long, by counting the
  images without a `.sift` file. [Building on demand](#building-on-demand) says
  what can still go wrong, and all of it is found while the run works.
- **`MissingResource`** goes away, since a context always has a cache.
- **A failed read would reach the surface as an `OpError`.** Today the surface
  reads the files, so the error is its own: Python raises
  `FileNotFoundError`, `OSError`, `RuntimeError`, `ValueError` or, for an index
  over a memory limit, `MemoryError`, by what went wrong. `OpError` would gain
  a variant that holds the `WorkspaceCacheError`, for which
  `OpError::is_refusal` answers `false`, with `Cancelled` becoming
  `OpError::Cancelled`. Python would raise the same exceptions from it.
  `OpError` is `Clone` and `PartialEq` and `KdfError` is neither, so the
  variant needs a form of `KdfError` that is, such as its kind, the kind of the
  I/O error where it holds one, and its message.
- **The refusal of the op itself** still comes before any file is read.
  `DynOp::run` calls `Op::check` before `Op::run`.

### The missing index

A missing index is built ([Building on demand](#building-on-demand)), so a run no
longer goes without one because nobody built it. What a run does without an index
would stay as it is: Expand All Track Views puts the reason in its values and its
outcome sentence, and asks its other source alone.

The reasons change. `NoFile` and `Stale`, with the texts "there is no index file"
and "the index file is stale" and Python's warning `The SIFT index is stale: …`,
go. These would remain:

| Reason | When |
|--------|------|
| `NotBuilt` | the cache may not build, and there is no index with the key of these images |
| `NoFeatures` | no image has a `.sift` file, and the run extracts none: the cache may not build, or the reconstruction records another feature tool than `sfmtool`, or version 1 settings |
| `NotWritable` | the files cannot be written, as in a read-only workspace |

A `.sift` file extracted again is not a reason any more. The run finds or builds
the index of the files as they are now.

A `.sift` file that is there and cannot be read makes an index stale today. It
would fail the run, since the key cannot be computed without it. Reading the
keypoints fails a run the same way today.

In the viewer, a run today uses the verdict the node holds, which is not made
again when a `.sift` file changes on disk. The cache would notice the change
([Identity and staleness](#identity-and-staleness)), so a run could build another
index while the Scene tree row still names the old one. The row should then take
its state from the cache when the run ends.

### Progress

The viewer splits the bar 1:9 between decoding and running, and gives decoding
no share where the run reads no photograph. Python splits it 1:1. With loading
inside the run, an op that loads at the start would divide its own `Progress`
once for every surface, as `calibrate_colour_model` in core does with 1:5. The
phase `decode images`
and its note, how many photographs were read from disk and how many were reused,
would come from `read_views`. The viewer writes a phase `read regions` after
the run from the region pool's counts; the op would write it, and Python would
get it too.

A share that is fixed in advance is wrong in both directions: a warm cache
finishes it at once and a cold one can take longer than the kernel. The cache
knows which photographs it holds, so an op could weight the split by the
misses. That is an improvement for later and nothing here depends on it.

A share fixed in advance is worst where the index is built, since that can take
minutes and usually takes no time. Whether `.sift` files are missing costs one
stat per image, so an op could ask that first and give the request most of the
bar when they are. The draft proposes to do this with the first op that builds.
The request would report the phases the two builds have today, `build_sift_files`
with its count of images, then `read descriptors`, `build forest` and
`write index`.

An op that loads while it works reports the loads inside its own progress. A
`read_views` between two passes gets a share of the bar like any other step.
For `read_photograph` from the workers of a loop there is no share: the time is
part of the loop's phase, whose count of points or tracks goes on. `get` reports
nothing for a decode, and the phases of a mipmap it makes, which from parallel
workers would overwrite one another. So the op passes it a silenced `Progress`,
as kernels do for the steps inside their loops, and puts the number of
photographs it loaded in its phase's note.

### Cancelling

`get_many` polls `progress` between photographs. The viewer also checks between
the decode and the read of the keypoints, which itself takes no `Progress`.
`sift_index` takes one, and would check it before each `.sift` file, both for
the key and for the keypoints, so the separate check is not needed. A build that
is cancelled inside it stops as [Building on demand](#building-on-demand) says.

`read_photograph` stops when its `Progress` is cancelled, as `get` does: while
it waits for another caller's decode, or after its own. It then returns
`Cancelled`, which a worker returns from its loop like any other cancel. A
silenced `Progress` keeps the cancellation. What was loaded stays in the cache.

### Knowing in advance what an op reads

This is given up. After the change nothing outside an op says whether it reads
photographs. Two things in the tree use that today: `op_info`, and the report
`sfm xform` prints at the end, which it prints only when a step reads
photographs. The report would be printed when the cache's `stats` show that a
photograph was asked for. It also compares the count of decodes with the count
of photographs the steps were to read, so `stats` would have to count the
distinct photographs asked for.

A pipeline runner would lose the same fact: with declarations it could find a
missing photograph for its fifth step before the first runs. `apply_transforms`
does not do this today. If the maintainer wants it kept, the smallest form is
one flag in `OpMeta`, "reads photographs", that is used for texts and early
checks and that no run depends on. An op that loads dynamically cannot state in
advance the full list of what it reads, only that it reads photographs, so a
flag fits both forms and a list does not. The flag would say that a run can
read photographs, since such an op may find that it needs none. A test could
check against the cache's `stats` that an op without the flag asked for no
photograph.

### Photographs that are not files

Python's `images=` runs an op on arrays the caller decoded, and the tests of
`sfmtool-ops` run on photographs made in memory. Neither has a file for a
cache to load. The proposal is a constructor for a cache of supplied
photographs:

```rust
/// A cache that answers `read_views` and `read_photograph` with `photographs`,
/// one per image of the reconstruction in order, and reads no photograph file.
pub fn with_photographs(workspace_dir: &Path, photographs: Vec<TiledPhotograph>) -> Self;
```

`PhotographCache::insert` is not enough. It exists for test fixtures, and once
a supplied photograph's tiles are evicted, the cache decodes the file at that
path. A cache of supplied photographs would build no `.sift` file and no index,
since those are made from the files. The alternative is to remove `images=` from
`sfmtool.ops` and keep the constructor for tests.

## Identity and staleness

Each kind of entry has a key, and a test of whether the entry still holds:

| Entry | Key | Still valid while |
|-------|-----|-------------------|
| Photograph tiles (built) | the photograph's path | the file's length and modification time, and the workspace's `mipmap_options`, are unchanged |
| Open index | its [key](#the-key) | the length and modification time of the file with that name are unchanged |
| Keypoints of one image | the `.sift` file's path | the same, for the `.sift` file |
| The key of a set of images | `feature_prefix_dir` and the image names, sorted | every `.sift` file's length and modification time are unchanged, and no image has gained or lost one |

An entry would hold nothing keyed by a node, a reconstruction's version or an
image index, so any reconstruction of the workspace could use it.

**An index is present or absent, and never stale.** The key of a
reconstruction's images holds the content hash of each `.sift` file on disk. A
`.sift` file extracted again with another result, or an image added or removed,
gives another key, so the old file is not found by it.

**Keeping the key saves reads.** Computing it reads the metadata of every
`.sift` file, as `sift_index_staleness` does. With the answer kept as the table
says, a repeated question costs one stat per image.

Length and modification time are the photograph cache's rule. They miss a file
rewritten at the same length within the clock's resolution. The content hash
in a `.sift` file's metadata would not, but reading it for every image is the
cost that keeping the key avoids.

**A rebuilt index.** A build streams into a temporary file and renames it over
the file with the same key, where there is one. The next request sees another
modification time and opens the new file. A run that holds the old one finishes
on it.

**Nothing is shared across processes.** The viewer, a Python process and an
`sfm` command each have their own caches, as they do for photographs today.
`sfm explorer` runs the viewer inside the `sfm` process and passes it no cache.
This draft does not propose to share more. What processes share is the
files: `.sift`, `.kdf` and the mip level files.

### Which workspace a reconstruction belongs to

A cache serves one workspace, and refuses a reconstruction of another with
`OtherWorkspace`. The two directories to compare are the cache's and the
reconstruction's `workspace_dir`. One workspace can be spelled in several ways.
[`resolve_workspace_dir`](../../crates/sfmtool-archive-io/src/workspace.rs)
gives a reconstruction read from a file its canonical directory where the
file's relative path finds it, and otherwise the recorded absolute path as
written, or an ancestor of the file's path as the caller spelled it. The Python
constructor of a reconstruction takes any path. Comparing the paths as written
could therefore refuse a reconstruction of the cache's own workspace.

The proposal is to compare them as the viewer's `same_file`
([`save.rs`](../../crates/sfm-explorer/src/state/save.rs)) compares two files:
canonically where both exist, and as written otherwise. Paths that are equal as
written need no look at the disk. The viewer would find a node's cache by the
same rule. A reconstruction made in memory has an empty `workspace_dir`, which
matches only a cache made with an empty one.

The rule decides only which cache serves a reconstruction. Photographs keep the
key they have today, the reconstruction's own `workspace_dir` joined with the
image's name, so two spellings of one workspace cost a second decode and are
never wrong.

## The SIFT index per workspace

**Decided by the maintainer:** the index belongs to the workspace and not to one
reconstruction, and an index is identified by the set of images it holds SIFT
features for together with the workspace's SIFT properties. The maintainer gave
an example of how: hash the two together, and use that as the index's key in a
`.kdf-cache/` directory, "or something like that". The rest of this section is a
proposal after that example.

### The key

The key would be the XXH3-128 of a compact JSON record of two things:

- **The SIFT properties**, as the `feature_prefix_dir` that the reconstruction
  records. That name already ends in a hash of the workspace's `feature_tool`,
  `feature_type` and `feature_options`
  ([workspace.md § "Feature Prefix Directory"](../workspace/workspace.md#feature-prefix-directory)),
  so no second hash of the settings is needed.
- **The images**, as the name and the `.sift` file's `content_xxh128` of each
  image that has a `.sift` file, sorted by name.

```json
{"feature_prefix_dir":"features/sift-sfmtool-<hash>",
 "images":[["frames/a.jpg","<content_xxh128>"],["frames/b.jpg","<content_xxh128>"]]}
```

The hash and the JSON are the project's own:
[`sfmtool-archive-io`](../../crates/sfmtool-archive-io/src/lib.rs) hashes every
section of the archive formats with XXH3-128, writes a digest as 32 hex digits
(`format_hash`), and writes JSON for hashing (`canonical_json_bytes`).

Why these parts:

- **The reconstruction's settings, not the workspace file's.** The maintainer's
  words are "the workspace sift properties", and taking the reconstruction's copy
  of them is this draft's choice, since the two can differ. A `.sfmr` holds a
  copy of the settings it was made with, and its `.sift` files are found by that
  copy. After `sfm ws init --force` with other settings the workspace file names
  another folder, while the reconstruction still reads the old one.
- **Content hashes, not names alone.** With the settings and the names alone, a
  file extracted again after its photograph changed would keep the key, and
  something would again have to find out that the index is stale.
  `content_xxh128` is stored in each `.sift` file and covers all of it, the
  photograph's own hash included
  ([sift-file-format.md](../formats/sift-file-format.md#content_hashjsonzst)).
- **Sorted**, so that the key is one of a set. Two reconstructions with the same
  images in another order get the same key.
- **Only images that have a `.sift` file.** An image without one adds nothing to
  the index. Where the cache builds, it extracts the missing files first, so this
  leaves out only images whose features cannot be extracted here.

The key does not depend on where the workspace is, so a workspace can be moved
with its indexes. It does not cover the forest's build settings. Today's test
does not either, and the file records them in its `provenance`.

**What a file says of itself.** The same key can be computed from a `.kdf` alone,
from its recorded `feature_prefix_dir` and image table, leaving out rows with a
zero hash. The cache would compute it when it opens a file and compare it with
the file's name. On a difference it would take the file as missing, with a
warning, and a build would replace it.

### Rows and images

Today the image index of a hit is the reconstruction's own, because the rows are
the reconstruction's images in order. An index that several reconstructions share
cannot promise that. The builder would write the rows sorted by name, without the
images that have no `.sift` file, and `SiftIndexSource` would gain the map
between the index's rows and the reconstruction's images, made by name. These
read the row as the image today and would use the map:

- `search_descriptors`, and the searches of Create Track at Pixel and Find
  Nearby Tracks.
- `expand_track_views`, which refuses an index with another number of images.
- The viewer's cluster-patches build, which takes the index's features image by
  image in the reconstruction's order.

The search breaks ties between images by row, and seeds each image's fit with it.
So a reconstruction whose images are not sorted by name can get slightly
different matches than from today's index.

### Where it lives

`<workspace>/.kdf-cache/<key>.kdf`, with the key as 32 hex digits.

- **At the workspace's root, not under the feature folder.** `feature_prefix_dir`
  is a folder beside each image directory, so a workspace with images in several
  directories has several, and one index can cover them all.
- **As a cache directory.** The workspace has one already, `.sfm-mipmaps/`
  ([mipmaps.md § "The mipmap directory"](../core/camera/mipmaps.md#the-mipmap-directory)),
  and the index's directory would follow its rules: it holds a `CACHEDIR.TAG`, it
  can be deleted at any time, and sfmtool writes no `.gitignore`, so a user who
  keeps a workspace in git adds the directory to their own. This repository's
  `.gitignore` would list it, since the datasets under `test-data/` are
  workspaces.
- **The name is open.** `.kdf-cache/` is the maintainer's example. The other
  names sfmtool gives to files at the root begin with `.sfm-`.

A reconstruction that was never saved can have an index too, as long as it has a
workspace. Today the viewer asks for a save first.

### Which reconstructions share one

- **The same images with the same features share a file**, whatever the order of
  the images, the poses or the points. A reconstruction saved under a new name
  keeps its index.
- **Fewer images need an index of their own.** The code cannot serve a
  reconstruction from an index over more images. A search returns the nearest
  descriptors of the whole index and has no filter by image, so descriptors of
  the other images would take places that the reconstruction's own should have.
  This is why such an index is stale today
  ([gui/sift-index.md](../gui/sift-index.md#none-current-stale)).
- **Each added or removed image needs another index**, if it has a `.sift` file.
  Today such a change makes the index stale, and a person decides when to build
  the next one. Here the next run that asks builds it, over all the images.
  Undoing the change would find the old index again, which today a rebuild has
  replaced.

[hand-driven-reconstruction.md § "The workspace's index files"](hand-driven-reconstruction.md#the-workspaces-index-files)
also puts the index in the workspace, in another form: `<workspace>/indexes/`,
with one index for each feature folder, over every image of the workspace that
has a `.sift` file, current or stale by name, and a search filtered by image. For
the SIFT index, the key and the place given here stand, since the maintainer's
decision identifies an index by its images. The filtered search is still
possible as an addition: it would let the cache serve a reconstruction from an
index over more images, where there is none with its own key. That matters most to
that draft's work, which adds images to a reconstruction a few at a time. It is an
[open question](#open-questions).

### Growth and cleanup

Each new set of images, and each new extraction, makes a new file at the next run
that asks, and nothing would remove the old ones. Today a rebuild replaces the
file of its reconstruction. Deleting a file or the directory is always safe, at
the cost of a build. The ways to remove files that the draft sees:

- **By hand**, which is all the first version would have.
- **A command**, as `sfm ws mipmaps --prune` is for mipmaps. It could delete each
  index that no reconstruction can ask for as the files are now: one of whose
  images has no `.sift` file any more, or one with another content hash. It
  cannot tell that an index is unused only because no reconstruction has that
  set of images, unless it reads every `.sfmr` file of the workspace.
- **A bound on the directory's size**, applied by a build. It needs an order in
  which to delete, and nothing records when an index was last used.

### Format and versions

**The `.kdf` format does not change.** The file holds what it holds now, in
another place and under another name. The format allows any order of the images.
One recorded value has to be right for the new place: `relative_path`, from the
file's directory to the workspace, which the build copies from the `.sfmr` today
because the two are in one directory. It would be `..`.

**Existing files are ignored.** sfmtool 0.3, 0.4 and 0.4.1 write
`<stem>-sift-index.kdf`. After the change nothing looks for it, and nothing moves
or deletes it. [format-versions.md](../formats/format-versions.md) asks for no
conversion, since the format's version stays: the file still reads, and what
changes is where one is looked for. The next run that asks builds a new one, and
the release notes would say so and that the old files can be deleted.

**`sfm ws upgrade` needs no change.** It walks the workspace for `.kdf` files and
so finds the new directory. The key holds no format version, so an index that a
later release upgrades in place keeps its name.

### The cluster patches

The viewer's other index file, `<stem>-cluster-patches.matches`, is made from the
index and names its images by row, in the reconstruction's order. Only *Build
Index Files* makes it. Removing that entry
([Menu entries to remove](#menu-entries-to-remove)) therefore needs another way to
make it, and the draft reads the ruling on building as covering it: the cache
would build it on a miss, as a later kind of entry, for the steps that read it.
Those are *Resect Image*, which refuses without it, and *Create Track Here* and
*Find Nearby Tracks*, which leave out a source.

The rulings do not say where the file would be. It stays beside the `.sfmr` until
that is decided, with its image table as it is. It is current only while the open
index has the content hash it records
([gui/index-files.md](../gui/index-files.md#when-the-cluster-patches-are-stale)).
That hash covers the workspace's recorded path too, so an index deleted and built
again after the workspace was moved has the same key and another content hash, and
the cluster patches would read as stale. Recording the key in place of the content
hash would avoid that. Its place is an [open question](#open-questions).

### Another draft on the index

[kdf-shared-descriptor-reads.md](kdf-shared-descriptor-reads.md) changes the
order in which one query reads descriptor blocks inside an open forest. It
does not affect the identity or the place of an index, and either can be built
first.

## Building on demand

**Decided by the maintainer:** "The op builds the cache, just like mipmaps are
built on demand. Then we can remove the "extract sift" and similar menu options
in sfm explorer". So a run that asks for an index that is not there builds it
through the workspace cache.

This reaches further than the index. An index is made from each image's `.sift`
file, so building it on demand means extracting features on demand too. The draft
proposes `.sift` files as a kind of entry that the cache builds on a miss.

### How mipmaps are built today

A photograph with a side over 1536 px is read through its
[mipmap](../core/camera/mipmaps.md), files under `.sfm-mipmaps/`. These points are
from [photograph-cache.md § "Making a mipmap"](../core/camera/photograph-cache.md#making-a-mipmap)
and [mipmaps.md § "How a mipmap is made"](../core/camera/mipmaps.md#how-a-mipmap-is-made):

- **Who.** `PhotographCache::get` and `get_many` make a mipmap that is missing or
  stale, on the caller's thread, as part of the call. A panel and a kernel's tile
  read never do. A panel that needs one has the viewer's quiet task *Build
  mipmaps* call `get_many`. `sfm sift --extract` and `sfm ws mipmaps` make them in
  advance.
- **Two callers in one process.** One makes it, and the others wait for it. If
  the maker is cancelled, a waiter goes on in its place.
- **Two processes.** There is no lock between them. Each file is written to a
  temporary file and renamed, both write the same bytes, and the last rename wins.
- **Progress and cancel.** The build reports its phases through the caller's
  `Progress` and polls it between stages. Finished files stay after a cancel, and
  the next build makes only the rest.
- **A workspace that cannot be written.** The files are held in memory and a
  warning says why.

### How features are extracted today

- **In the viewer** by one background task, *Build SIFT files*, which a person or
  an MCP client starts. It calls core's `build_sift_files`
  ([`files.rs`](../../crates/sfmtool-core/src/features/sift/files.rs)) with the
  feature options and the `feature_prefix_dir` that the node records. It extracts
  with the `sfmtool` tool only.
- **On the command line** by `sfm sift --extract`, with the workspace file's
  settings and any of the three tools, and by `sfm solve`, `sfm match`,
  `sfm to-colmap-db` and `sfm pick-images` for the files they need. COLMAP's and
  OpenCV's extractors are called from Python, so core cannot call them.
- **Which files.** Each writes a file that is missing or older than its
  photograph.
- **On a cancel or a failure**, `build_sift_files` keeps the files it has written,
  and a later build skips them. Each file is written to a temporary file and
  renamed (`write_atomically`), as a `.kdf` is, so neither is ever half written
  under its own name.

### What a request does

`sift_index` would do this, with `build_missing` set:

1. **Extract** each image of the reconstruction that has no `.sift` file, with
   `build_sift_files` and the settings the reconstruction records.
2. **Compute the [key](#the-key)** from the files as they are now.
3. **Open** the index with that key, or build it and open it. The build would move
   from the viewer to core.
4. **Read the keypoints.**

- **Only missing files are extracted.** One that is older than its photograph
  stays as it is. The observations of a `sift_files` reconstruction are feature
  numbers into the files it was made with, so writing them again because of a
  request would change what the reconstruction says. `sfm sift --extract` remains
  the way to do that.
- **Another feature tool cannot be built for.** Where the reconstruction records
  `colmap`, `opencv` or `sfmtool-undistort`, or version 1 settings, the images
  without a `.sift` file are left out, and with no `.sift` file at all the answer is
  `NoFeatures`. For `colmap` and `opencv` the run should then name
  `sfm sift --extract`, which extracts with the workspace file's settings and so
  helps only where those are still the reconstruction's. The cache does not switch
  the record, as the viewer's entry does today, because that changes the
  reconstruction.
- **A photograph that cannot be read fails the run**, naming it, as the read of
  the photographs does.
- **It is asked for between parallel passes**, never by the workers of one, since
  both builds use the rayon pool themselves.
- **Opening a reconstruction builds nothing**, and neither does drawing a panel.
  Only a step that a person, a client or a script starts asks for an index.

### What it costs

The first run in a workspace without features can take much longer than the op
itself:

- **Extraction.** `sfm sift --extract` took 141 s for 1196 4K frames on a 24-core
  machine ([sift.md](../core/features/sift.md)).
- **The index.** The comments in the viewer's `build_index` give 4.4 s, 46 s and
  30 s for reading, building and writing the index of 4054 images with 40 million
  descriptors, and about 0.2 s, 3.4 s and 2 s for 370 images with 3 million. The
  descriptors of the larger one take 5.2 GB in memory.

Expand All Track Views asks the index by default, so on a workspace with no
features `sfm xform --expand-track-views` would extract and index every image where
today it asks the geometry alone, and it can add other observations for it.
`sift_index.enabled=off` avoids both.

### When it stops, and when two want the same

- **A cancel** during the extraction keeps the files written, and one during the
  index's build leaves no index file. The next run goes on from there.
- **Two runs in one process** that want one index: the first builds and the other
  waits, as for a mipmap. The other stops waiting when its own `Progress` is
  cancelled, and goes on with the build if the first is cancelled.
- **Two processes** would both do the work, as for a mipmap. Neither sees a half
  written file, and the last rename wins. For an index this repeats minutes of
  work and gigabytes of memory, which a mipmap does not. A lock file would avoid
  it. No writer of a workspace's files uses one (the viewer locks only its
  temporary demo workspaces), so the draft proposes none.
- **A workspace that cannot be written.** A mipmap is then held in memory. The
  searches take a forest that is read from a file (`LazyKdForestU8`), so the same
  is not possible for an index without changing them. The draft proposes the
  answer `NotWritable`, with a warning that names the file.

### Where a build is not wanted

`build_missing: false` makes a cache that writes no `.sift` file and no index, and
answers `NotBuilt` or `NoFeatures`. It would not change what `PhotographCache` does
about mipmaps.

It matters first for this repository. The datasets under `test-data/` are
workspaces that the viewer opens in place, and they hold no `.sift` files.
[AGENTS.md](../../AGENTS.md) says not to run `sfm sift` or a solve there, since
the output would land in `test-data`. With building on demand, Expand All Track
Views on one of those files would write it there too, from the viewer or from
`sfm xform`. Mipmaps already do this: `dino_dog_toy`'s photographs are over 1536
px, and `.gitignore` lists `.sfm-mipmaps/`. The proposal:

- **Tests** that run an op which asks the index work on a copy of the dataset in a
  temporary directory, or pass a cache with `build_missing` off.
- **`.gitignore`** lists the index's directory, and the `features/` folders under
  `test-data/`.
- **The rule in AGENTS.md** names these runs too.

Whether a workspace can say for itself that nothing is to be built in it is an
[open question](#open-questions).

### Menu entries to remove

The ruling names "extract sift" and similar menu options. SfM Explorer has no entry
with that name. This is the draft's reading of what it means, for the maintainer
to confirm:

| Entry | Where | MCP tool | Background task |
|-------|-------|----------|-----------------|
| *Build SIFT Files* | the menus of the reconstruction row and of the *Index Files*, *SIFT Index* and *Cluster Patches* rows in the Scene tree, and Track View's row menu | `build_sift_files` | `Operation::BUILD_SIFT_FILES` |
| *Switch SIFT Extraction to sfmtool and Build SIFT Files*, the same entry on a node that records another tool | the same | the same | the same |
| *Build Index Files*, or *Rebuild Index Files* | the same | `build_index_files` | `Operation::BUILD_INDEX_FILES` |

Track View's row menu offers the two builds in place of *Find matches by SIFT
query* where the index is not current. It would always offer the search. The
sentences that send a person to the entries, such as *Resect Image*'s refusal, go
with them
([gui/index-files.md](../gui/index-files.md#naming-the-first-missing-step)).

Four points bear on the list, and the first three are
[open questions](#open-questions):

- **The switch to `sfmtool`** changes the reconstruction's record, as a version
  that can be undone. For a reconstruction made with COLMAP's or OpenCV's features
  and no `.sift` files it is the only way in the viewer to get an index, so
  removing the entry leaves none unless the switch stays as an edit of its own.
- **Preparing in advance.** A person can start the builds today and work on while
  they run. Without the entries the first step that needs the index waits for it.
- ***Open...*** on the two rows and ***Close Index Files***, with the MCP tools
  `open_index_files` and `close_index_files`, build nothing. The draft keeps them
  until the maintainer says otherwise.
- **Writing again what is there.** *Build SIFT Files* also replaces a `.sift` file
  older than its photograph, and *Rebuild Index Files* a damaged index. For the
  first, `sfm sift --extract` remains, and for the second, deleting the file.

**The steps behind the entries.** The viewer's descriptor search, *Create Track
Here*, *Find Nearby Tracks* and *Resect Image* read these files and are not ops
yet. Each has to build on a miss before the entries go, or nothing would make the
files for it. The first three run on the fast queue, where a long build would hold
up every later step, while the two builds run on the slow one. *Resect Image* reads
the cluster patches on the GUI thread, which must not wait for a build, so it has to
move to a worker first.

**The command line keeps its commands.** The ruling names only the viewer's menu.
`sfm sift --extract` stays, for preparing a workspace, for COLMAP's and OpenCV's
features and for extracting again. No `sfm` command builds an index today, and the
draft adds none.

[operations.md](operations.md) plans to make *Build SIFT Files* and *Build Index
Files* ops of the workspace. With the entries gone nothing would start those, so
that part of its plan falls away.

## Budgets and eviction

### Today

| What | Bound |
|------|-------|
| Photograph tiles and mip level files | `PhotographCacheOptions::budget_bytes`: a quarter of physical memory, from 1 GiB to 16 GiB, or `SFM_EXPLORER_PHOTOGRAPH_CACHE_MB` |
| Whole decodes in progress | `build_budget_bytes`, a separate budget |
| An open index's decoded blocks | `KdfOpenOptions::cache_bytes`: 256 MiB for each open file |
| Blocks being decoded, for each open file | `max_in_flight_bytes`: 64 MiB |
| An open index's row map, held while it is open | up to `max_address_map_bytes`: 768 MiB, a limit that refuses the file and does not evict |
| The keypoints of a run | none. Each keypoint is 24 bytes, a position and a 2×2 shape in `f32` |

Over its budget the photograph cache drops tiles never read before tiles that
were, the least recently asked for first, and finer levels before coarser. The
coarsest levels of an out-of-core photograph go last. Dropping an entry
releases only the cache's reference, so memory can exceed the budget by what
running kernels hold
([photograph-cache.md § "Budget and eviction"](../core/camera/photograph-cache.md#budget-and-eviction)).
`PhotographCache::stats` gives the tiles, files and bytes held, the budgets,
and the counts of hits, misses, decodes and mipmaps made.
[photograph-cache-stats-tooltip-amendment.md](photograph-cache-stats-tooltip-amendment.md)
proposes to show them in the viewer.

### Proposed first: one budget per kind, reported together

Each kind keeps the budget it has. `WorkspaceCacheOptions::open_sift_indexes`
bounds how many forests a workspace keeps open, and an index's keypoints are dropped with
it. `WorkspaceCacheStats` would hold `PhotographCacheStats`, and the
open indexes with the `KdfIoStats` and the keypoint bytes of each.

This changes no eviction code. The memory held stays near today's, since an
index is a small part of the photographs' budget on most machines. It has one
fault: a budget that one kind does not use is not available to another.

### What one shared budget would need

- **One count of bytes over all kinds.** The forest counts its blocks in the
  format crate, with a capacity fixed when the file is opened and divided
  between shards. It would need either a capacity that can be changed while it
  is open, or a counter the caller supplies.
- **An order between kinds.** "Least recently asked for" compares entries of
  one kind well. Between kinds the costs differ: a tile dropped costs a decode
  of a whole photograph in core, and a descriptor block one read and one
  decompression. Nothing measured says how to weigh them.
- **A rule for what cannot be evicted in parts.** The row map stays while the
  forest is open, so the only way to free it is to close the index.
- **The least each kind keeps**, so that decoding a few hundred photographs
  does not close an index that the same run is searching.

The draft proposes not to build this until a measurement shows a run that the
separate budgets hurt.

## Which crate

The proposal is `sfmtool-core`, as `workspace::cache`. Core has
`PhotographCache` and `LazyKdForest`, and core functions such as
`calibrate_colour_model` take a `&PhotographCache`, so a later change can give
them the workspace cache instead. `sfmtool-ops`, the viewer and `sfmtool-py`
all depend on core.

- **In `sfmtool-ops`** it would be enough for ops, but no core function could
  take it.
- **In a crate below core** it could not name `PhotographCache` or
  `LazyKdForest` unless they moved there with what they use.
- **In a new crate between core and ops** it would have the first
  disadvantage too, and gain only a boundary.

The workspace cache would be the only type that knows of all the kinds. The
photograph cache would not learn of indexes, and the format crate would not
learn of reconstructions.

## How each surface gets one

| Surface | Today | Proposed |
|---------|-------|----------|
| Viewer | one `PhotographCache` for the application, and an open index per node | one `WorkspaceCache` for each workspace directory among the open nodes, all sharing the application's one `PhotographCache`. Nodes with the same images share an open index |
| MCP | the viewer's | the viewer's |
| `sfmtool.ops` | `cache=`, a `PhotographCache`, or one of the run's own, and `sift_index_file=` | `cache=`, a `WorkspaceCache`, or one of the run's own, which finds the index |
| `sfm xform` | one `PhotographCache`, made for the first step that reads photographs, and the path of the index beside the input | one `WorkspaceCache` for all steps. Steps that are not ops get its photograph cache |
| A pipeline runner | not built | one `WorkspaceCache` for all steps, in the shared context that [Pipelines](operations.md#pipelines) describes |

**One cache per workspace.** Decided by the maintainer. Not chosen: one cache
per process for all workspaces, as `PhotographCache` is, which every key being
a path would allow and which would need no `OtherWorkspace`.
[Which workspace a reconstruction belongs to](#which-workspace-a-reconstruction-belongs-to)
says how the two are matched.

**Viewer.** Two workspaces open at once must not each have a quarter of
physical memory for photographs, which is why `new` takes the photograph cache
as an `Arc`. A node would keep the key of its images and the state that its row
shows, `none` or `current`, and `SiftIndex::forest` would move into the cache.
*Open...* adopts a `.kdf` from any path today, and shows a stale one as stale. It
could stay for a file whose [own key](#the-key) is the node's, and refuse any
other. `none` then means that no run has needed an index yet. The other steps
that read photographs through `ViewSources` could move to `read_views` one at a
time. `AppState::sift_cache`, keyed by a node's image, and the cluster patches,
held per node, could be later kinds of entry.

**Python.** The class would be
`WorkspaceCache(workspace_dir, photographs=None, build_missing=True)`.
Bindings that are not ops, such as `embed_patches`, keep taking a
`PhotographCache`. The op functions would take only the new class, since
accepting both would be two interfaces for one thing. A script that passes
`cache=PhotographCache()` to `sfmtool.ops` would have to change. So would one that
passes `sift_index_file=` or calls `sift_index_path`, which both go. A run finds
the index itself, and a caller who wants none switches that source off in the
op's settings.

**A run on several reconstructions.** An op with two reconstruction inputs
could get them from two workspaces, and a context with one cache could not
serve both. No op has two reconstruction inputs today. `OtherWorkspace` refuses
the case.

## Images as a port

[operations.md § "Images as a port"](operations.md#images-as-a-port) proposes to
try an `ImageSet`, an object that owns decoded photographs behind an `Arc` and
passes between ops on a port. It has two aims. One is a form of the views that
can be held without a borrow, and `ReadViews` is that. The other is that a
pipeline shows which steps read photographs.

The workspace cache would replace it for the photographs of a reconstruction.
The steps of a pipeline would share decodes through the cache under its budget.
An `ImageSet` would add an object that repeats what the reconstruction's image
names and the workspace already say. The second aim is given up, with the flag
[above](#knowing-in-advance-what-an-op-reads) as the way to keep it.

An image port would still be the right form for images that an op makes and
that are not files of the workspace, such as rectified or masked images passed
to the next step. No op does that today, so the draft leaves such a port until
one does.

## Migration

Each step is one PR and leaves every surface working.

1. **The cache with photographs.** Add `WorkspaceCache` with `read_views`,
   `check_photographs` and `stats`. Move the readers in
   [Photographs](#photographs) onto `read_views`. This gives the viewer the
   size check it lacks.
2. **Rows by name.** `SiftIndexSource` gains the map between the index's rows and
   the reconstruction's images, and the readers in
   [Rows and images](#rows-and-images) use it. The file stays where it is and is
   judged as today, so every result stays the same.
3. **The index moves to the workspace.** Add `SiftIndexKey`, and move the build to
   core. In the same PR the viewer's *Build Index Files* writes the index at the
   key's path and the viewer looks for it there, and so do the op runs of Python
   and `sfm xform`, so that no surface looks where another does not write.
   `sift_index_path`, `sift_index_staleness` and `sift_index_file=` go, `NotBuilt`
   replaces `NoFile` and `Stale`, and the specs, the glossary and this repository's
   `.gitignore` change with it. This step and step 2 do not need step 1.
4. **The index in the cache, built on demand.** Add `sift_index` with the open
   file, the kept key and the keypoints, and with `build_missing`. A run that reads
   the index gets it from the cache, in the viewer and in Python, where the
   `WorkspaceCache` is made for the call around the caller's photographs. So a
   miss is built from here on, though ops still receive prepared resources. Tests
   on checked-in workspaces and the rule in AGENTS.md change here. The menu entries
   stay.
5. **The cache in the context.** Every surface passes a `WorkspaceCache` in
   `OpContext` beside the resources it prepares, and
   `Op::run` receives the context beside its resources. `sfm xform` passes the
   cache to every op step, and its report and the docstrings of
   `sfmtool.ops` stop depending on `reads`, which step 6 empties.
   `op_info(...)["reads"]` is removed here too, since after step 6 it would say
   that an op which reads photographs reads nothing. `cache=` of `sfmtool.ops`
   takes the new class, and the constructor for supplied photographs is added
   for `images=` and the tests of `sfmtool-ops`. No op reads through the cache
   yet.
6. **The ops**, in one PR for each: the normal steps, Refine All Normals, then
   Expand All Track Views. Each declares `()` and loads inside `run`, at its
   start. A test checks that the results equal the ones before.
7. **Remove the declarations**: `Op::Resources`, `Op::run_reads`, `Resources`,
   `OpReads`, `Resource`, `DynOp::reads`, `DynOp::run_reads`,
   `OpContext::with_photographs`, `OpContext::with_sift_index` and
   `OpError::MissingResource`, with the code in each surface that used them,
   and the glossary's row **resource**. By then every op declares `()`.
   `PhotographScope` stays, as the way an op lists the images it reads.
8. **The viewer's other steps build on demand**: the descriptor search, *Create
   Track Here* and *Find Nearby Tracks* take the index from the cache, and the
   cluster patches become a kind of entry, for *Resect Image* too. This needs only
   step 4.
9. **Remove the menu entries** and their MCP tools and background tasks, as
   [Menu entries to remove](#menu-entries-to-remove) lists them once the maintainer
   has confirmed it. This is a visible change, so its PR carries screenshots of the
   menus before and after. It comes after step 8, since until then the entries are
   the only way to make the cluster patches.
10. **Later, each on its own**: `read_photograph`, with the first op whose
    workers load while they work; more kinds of entry; a way to remove old
    indexes; and a shared budget if a measurement asks for it.

Moving the viewer's background operations onto ops
([operations.md § "Migration plan"](operations.md#migration-plan), step 6)
does not depend on this. Each operation moved after step 7 needs no declaration
and no preparation code, so doing steps 1 to 7 first saves work there.

## Testing

- A second `read_views` over the same images decodes nothing, by `stats`.
- A missing photograph fails `read_views` with no decode counted.
- An index is opened once for two runs, and again after it is rebuilt.
- Two reconstructions with the same images in another order have one key and
  share one open index, and a hit names the right image in each.
- Removing an image that has a `.sift` file, extracting a `.sift` file again with
  another result, and another `feature_prefix_dir` each change the key. Moving
  the workspace, and adding an image without a `.sift` file, do not.
- A kept key changes when a `.sift` file does.
- An index over more images than the reconstruction's is not used.
- A request in a workspace with no `.sift` files writes them and the index, and a
  second request writes nothing. With one `.sift` file missing, only that one is
  written, and one older than its photograph is left as it is.
- With `build_missing` off, a request writes no file and answers `NotBuilt` or
  `NoFeatures`.
- A request cancelled while it extracts leaves whole `.sift` files and no index,
  and the next one extracts only the rest.
- Two threads that ask for one missing index build it once.
- A request for a reconstruction that records `colmap` and has no `.sift` files
  answers `NoFeatures` and does not change the record.
- Opening a reconstruction in the viewer writes no `.sift` file and no index.
- The key computed from a built file is the one in its name, and a file under
  another key's name is not used.
- An index built in the workspace finds the workspace by its recorded
  `relative_path`.
- A `<stem>-sift-index.kdf` beside the `.sfmr` is neither read nor changed.
- Each op that loads its photographs at the start fails on missing ones before
  it reports a phase of its own.
- An op that loads while it works fails on a photograph that is missing when it
  gets to it, naming the image, and returns no output.
- A run cancelled while it loads returns `Cancelled`, in either form.
- `read_photograph` called from many workers for one image decodes it once.
- A reconstruction whose `workspace_dir` is another spelling of the cache's
  directory is served, and one of another workspace is refused with
  `OtherWorkspace`.

## Open questions

- **Is a fact about what an op reads kept?** Either none, or one flag in
  `OpMeta` for texts and for a pipeline's early check.
- **How does `read_photograph` stay within the build budget?** Called from the
  workers of a loop it can exceed the budget by one whole decode for each
  ([When an op loads](#when-an-op-loads)). Either
  [photograph-cache.md](../core/camera/photograph-cache.md#the-build-budget)
  comes to allow that for such an op, as it already happens when kernels'
  workers read evicted tiles again; or the call answers "busy" where the budget
  is used up, as `try_decode_tiles` does for a panel, and the worker does other
  work first. A call that waits for the budget is not safe as the cache stands:
  a `get_many` holds its share while its decodes need workers of the same rayon
  pool, and those could all be waiting for that share. It can be answered with
  the first op that needs the call.
- **Should a surface ask whether the files are there before it starts a run?**
  The proposal is no. An op that loads at the start asks as its first act, and
  in the viewer the run then fails in the Action Log a moment after it starts,
  as today. An op that loads while it works can fail later, and asking before
  the run would not find every such file.
- **How does an op leave images out?** Every op of today fails on an unreadable
  photograph, and the viewer's Add Image to Tracks leaves the image out.
  `read_views` could take a policy, or there could be a second method.
- **How many open indexes does a workspace keep**, and what closes one? Today
  closing a node closes its index, unless a run still holds it. An index that
  several nodes share could close with the last of them, or stay until the bound
  drops it. *Close Index Files* on one node raises the same question.
- **Is a shared budget wanted from the start?** The proposal is separate
  budgets, reported together.
- **Does `images=` stay on `sfmtool.ops`?**
- **May `cache=` of `sfmtool.ops` stop accepting a `PhotographCache`?** The
  proposal is a clean break.
- **What is the index directory called?** `.kdf-cache/` after the maintainer's
  example, or a name that begins with `.sfm-` as the workspace's other files do.
- **Is the list of entries to remove right?** See
  [Menu entries to remove](#menu-entries-to-remove): the two builds under their
  four names, in five menus, with two MCP tools.
- **Does the switch to `sfmtool` features stay** as an edit of its own, and what
  does a step do for a reconstruction that records another tool?
- **Is there still a way to build in advance in the viewer**, or is `sfm sift
  --extract` enough?
- **Do the quick steps build?** One click of *Create Track Here* could start an
  extraction of every image, where today the step goes without the sources it has
  no file for. It could build, or use only what is there.
- **Can a workspace say that nothing is to be built in it**, for datasets that are
  opened in place, or is an option of the cache enough? What sets that option in
  the viewer and in `sfm xform` belongs to the same question.
- **What does a workspace that cannot be written get?** The proposal is a run
  without the index. A forest held in memory would match what mipmaps do.
- **May a reconstruction use an index over more images than its own?** It needs a
  search filtered by image in the k-d forest, and a rule for which of several
  such indexes to use. With building on demand it would also save a whole build for
  each image added
  ([Which reconstructions share one](#which-reconstructions-share-one)).
- **What removes old indexes?** By hand, a command, or a bound on the
  directory's size ([Growth and cleanup](#growth-and-cleanup)).
- **Do *Open...* and *Close Index Files* stay**, and does *Open...* take only a
  file whose key is the node's?
- **Where do the cluster patches go** when the cache builds them, and do they
  record the index's key ([The cluster patches](#the-cluster-patches))?
- **Which kinds come next?** Candidates are descriptors, cluster patches, and
  the viewer's `.sift` features for each image. The code gives no order.
- **The names** *workspace cache*, `WorkspaceCache`, `ReadViews` and
  `SiftIndexKey`, for the glossary.
