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
first request and keeps it for the next. The declarations would then go away.

*Workspace cache* is this draft's proposed term. It is in memory only. It is not
the [mipmap directory](../core/camera/mipmaps.md), which is files on disk.

The draft would change these specs when built:

- [ops.md](../ops.md): `Op::Resources`, `OpReads` and the context.
- [operations.md](operations.md): [Images as a port](operations.md#images-as-a-port),
  the settled choice on how an op declares what its run reads, and the
  context a pipeline shares.
- [core/camera/photograph-cache.md](../core/camera/photograph-cache.md): the
  photograph cache would become one part of the workspace cache.
- [gui/sift-index.md](../gui/sift-index.md): who holds the open index.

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

    /// The SIFT index in `file` with the keypoints it is searched with, or why
    /// there is none for `recon`.
    pub fn sift_index(
        &self,
        recon: &SfmrReconstruction,
        file: Option<&Path>,
        progress: &Progress<'_>,
    ) -> Result<Result<Arc<OpenSiftIndex>, SiftIndexAbsent>, WorkspaceCacheError>;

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

impl OpenSiftIndex {
    /// The form core's descriptor search takes.
    pub fn source(&self) -> SiftIndexSource<'_>;
}

pub enum WorkspaceCacheError {
    /// The photograph of this image cannot be read.
    Photograph { image: String, error: GetError },
    /// The photograph is not the size its camera says.
    PhotographSize { image: String, photograph: (u32, u32), camera: (u32, u32) },
    /// The index file or a `.sift` file cannot be read.
    SiftIndex(KdfError),
    /// The reconstruction belongs to another workspace.
    OtherWorkspace { reconstruction: PathBuf, cache: PathBuf },
    Cancelled,
}
```

In `sfmtool-ops`, the context would hold the cache and the one fact that is the
run's and not the workspace's, the index file of the reconstruction:

```rust
#[derive(Clone, Copy)]
pub struct OpContext<'a> {
    pub cache: &'a WorkspaceCache,
    /// The input's SIFT index file, where it has one.
    pub sift_index_file: Option<&'a Path>,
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
        ctx.cache.sift_index(&recon, ctx.sift_index_file, &p_index)?
    } else {
        Err(SiftIndexAbsent::NoFile) // not read: the source is off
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
let ctx = OpContext { cache: &cache, sift_index_file: index_file.as_deref() };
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
- **The index file is in the context.** The file is named after a `.sfmr` file,
  and a reconstruction does not hold the path it was opened from, so the cache
  cannot work the file out. See [The SIFT index](#the-sift-index) for the
  alternative.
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

The index is a `.kdf` file beside one reconstruction,
`<stem>-sift-index.kdf`, and not one file per workspace
([gui/sift-index.md](../gui/sift-index.md#where-the-file-lives)). Core's
[`sift_index.rs`](../../crates/sfmtool-core/src/bench/sift_index.rs) names it
(`sift_index_path`), judges it (`sift_index_staleness`) and reads the keypoints
(`read_sift_index_keypoints`).

- **The viewer** holds an open `LazyKdForestU8` per node in
  `AppState::sift_indexes`, with its verdict
  ([`sift_index.rs`](../../crates/sfm-explorer/src/sift_index.rs)). Two nodes
  with one index file open it twice. The keypoints are read again for each run.
- **Python** opens the file, judges it and reads the keypoints on every run
  ([`ops/sift_index.rs`](../../crates/sfmtool-py/src/ops/sift_index.rs)), so an
  `sfm xform` chain with two steps that read the index does it twice.

An open forest already reads its tree and descriptor blocks on request, through a
block cache of its own in the
[format crate](../../crates/sfmtool-kdf-format/src/cache.rs).

## What replaces each use of the declarations

`DynOp::reads` says what an op can read at any settings, and `DynOp::run_reads`
what a run at given settings reads. These are all their uses outside
`sfmtool-ops` and its tests, with what would replace each.

| Use today | Replacement |
|-----------|-------------|
| The viewer's [`op_job`](../../crates/sfm-explorer/src/state/edits/run_op.rs) asks `run_reads`, lists the images on the GUI thread, and has the worker decode them and read the keypoints before the run | The job gets the cache and the node's index path. The op lists and loads on the worker |
| Python's [`run_checked`](../../crates/sfmtool-py/src/ops.rs) asks `run_reads` and has three branches: nothing read, the index alone, and photographs | One branch, which passes the cache and `sift_index_file` |
| Python's [`op_info(...)["reads"]`](../../crates/sfmtool-py/src/ops.rs), from `reads` | Removed, or kept as text in the op's doc. See [below](#knowing-in-advance-what-an-op-reads) |
| The docstrings of the functions of `sfmtool.ops` ([`ops/functions.rs`](../../crates/sfmtool-py/src/ops/functions.rs)) say whether `images`, `cache` and `sift_index_file` are used, from `reads` | One sentence for each argument, the same for every op |
| [`OpTransform`](../../src/sfmtool/xform/_op.py) takes `reads_photographs` and `reads_sift_index` from `op_info`, and [`apply_transforms`](../../src/sfmtool/xform/_apply.py) passes the cache and the index path to steps with them | Every op step gets both |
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

### The missing or stale index

This behaviour would stay as it is. `sift_index` answers `NoFile` or `Stale`.
Expand All Track Views puts either in its values and its outcome sentence, and
asks its other source alone. A `.sift` file that cannot be read fails the run.
Python's warning that says why the index is stale would be sent by the cache
through `progress`, so the viewer's runs would show it too.

One thing would differ in the viewer. Today a run uses the verdict the node
holds, which is not made again when a `.sift` file changes on disk. The cache
would notice the change ([Identity and staleness](#identity-and-staleness)), so
the run could say "stale" while the Scene tree row still says "current". The
row should then take its verdict from the cache when the run ends.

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
`sift_index` takes one, and would check it before each `.sift` file, so the
separate check is not needed.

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
path. The alternative is to remove `images=` from `sfmtool.ops` and keep the
constructor for tests.

## Identity and staleness

Each kind of entry has a key, and a test of whether the entry still holds:

| Entry | Key | Still valid while |
|-------|-----|-------------------|
| Photograph tiles (built) | the photograph's path | the file's length and modification time, and the workspace's `mipmap_options`, are unchanged |
| Open index | the index file's path | the file's length and modification time are unchanged |
| Keypoints of one image | the `.sift` file's path | the same, for the `.sift` file |
| The verdict on an index | the index's content hash, and the reconstruction's image names in order with their `.sift` paths | every `.sift` file's length and modification time are unchanged |

An entry would hold nothing keyed by a node, a reconstruction's version or an
image index, so any reconstruction of the workspace could use it.

**The verdict is separate from the open file.** An index is current for a
reconstruction when its image table has the reconstruction's images by name,
in order, and each `.sift` file on disk has the content hash the index
recorded ([gui/sift-index.md](../gui/sift-index.md#none-current-stale)). One
index file can therefore be current for one reconstruction and stale for
another. `sift_index_staleness` reads the metadata of every `.sift` file;
keeping its answer under the key above reduces a repeated question to one stat
per image. The viewer keys its verdict by `image_fingerprint`, a digest of the
image names and `feature_prefix_dir`, which is nearly this key.

Length and modification time are the photograph cache's rule. They miss a file
rewritten at the same length within the clock's resolution. The content hash
in a `.sift` file's metadata would not, but reading it for every image is the
cost that the kept verdict avoids.

**A rebuilt index.** A build streams into a temporary file and renames it over
the index. The next request sees another modification time and opens the new
file. A run that holds the `Arc` of the old one finishes on it.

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

### The index per reconstruction, or per workspace

[hand-driven-reconstruction.md § "The workspace's index files"](hand-driven-reconstruction.md#the-workspaces-index-files)
proposes to move the index to `<workspace>/indexes/`, one for each feature
folder, over every image of the workspace. If that is built, the cache can work
out the file from the workspace and the reconstruction's feature folder.
`OpContext::sift_index_file` and Python's `sift_index_file=` then go away, and
the verdict becomes "every image of the reconstruction is in the index by name
with this hash". It needs a filtered search that the forest does not have.
The two drafts can be built in either order; this one keeps the file per
reconstruction until the other changes it.

[kdf-shared-descriptor-reads.md](kdf-shared-descriptor-reads.md) changes the
order in which one query reads descriptor blocks inside an open forest. It
does not affect the identity of an index, and either can be built first.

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
bounds how many forests stay open, and an index's keypoints are dropped with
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
| Viewer | one `PhotographCache` for the application, and an open index per node | one `WorkspaceCache` for each workspace directory among the open nodes, all sharing the application's one `PhotographCache` |
| MCP | the viewer's | the viewer's |
| `sfmtool.ops` | `cache=`, a `PhotographCache`, or one of the run's own | `cache=`, a `WorkspaceCache`, or one of the run's own |
| `sfm xform` | one `PhotographCache`, made for the first step that reads photographs | one `WorkspaceCache` for all steps. Steps that are not ops get its photograph cache |
| A pipeline runner | not built | one `WorkspaceCache` for all steps, in the shared context that [Pipelines](operations.md#pipelines) describes |

**One cache per workspace.** Decided by the maintainer. Not chosen: one cache
per process for all workspaces, as `PhotographCache` is, which every key being
a path would allow and which would need no `OtherWorkspace`.
[Which workspace a reconstruction belongs to](#which-workspace-a-reconstruction-belongs-to)
says how the two are matched.

**Viewer.** Two workspaces open at once must not each have a quarter of
physical memory for photographs, which is why `new` takes the photograph cache
as an `Arc`. A node would keep the path of its index and the verdict that its
row shows, and `SiftIndex::forest` would move into the cache. The other steps
that read photographs through `ViewSources` could move to `read_views` one at a
time. `AppState::sift_cache`, keyed by a node's image, and the cluster patches,
held per node, could be later kinds of entry.

**Python.** The class would be `WorkspaceCache(workspace_dir, photographs=None)`.
Bindings that are not ops, such as `embed_patches`, keep taking a
`PhotographCache`. The op functions would take only the new class, since
accepting both would be two interfaces for one thing. A script that passes
`cache=PhotographCache()` to `sfmtool.ops` would have to change.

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
2. **The index.** Add `sift_index` with the open file, the verdict and the
   keypoints. The viewer's nodes take the index from the cache, and so does a
   Python op run, from a `WorkspaceCache` made for the call around the caller's
   photographs. Ops still receive prepared resources.
3. **The cache in the context.** Every surface passes a `WorkspaceCache` in
   `OpContext` beside the resources it prepares, with the index file's path, and
   `Op::run` receives the context beside its resources. `sfm xform` passes the
   cache and the path to every op step, and its report and the docstrings of
   `sfmtool.ops` stop depending on `reads`, which step 4 empties.
   `op_info(...)["reads"]` is removed here too, since after step 4 it would say
   that an op which reads photographs reads nothing. `cache=` of `sfmtool.ops`
   takes the new class, and the constructor for supplied photographs is added
   for `images=` and the tests of `sfmtool-ops`. No op reads through the cache
   yet.
4. **The ops**, in one PR for each: the normal steps, Refine All Normals, then
   Expand All Track Views. Each declares `()` and loads inside `run`, at its
   start. A test checks that the results equal the ones before.
5. **Remove the declarations**: `Op::Resources`, `Op::run_reads`, `Resources`,
   `OpReads`, `Resource`, `DynOp::reads`, `DynOp::run_reads`,
   `OpContext::with_photographs`, `OpContext::with_sift_index` and
   `OpError::MissingResource`, with the code in each surface that used them,
   and the glossary's row **resource**. By then every op declares `()`.
   `PhotographScope` stays, as the way an op lists the images it reads.
6. **Later, each on its own**: `read_photograph`, with the first op whose
   workers load while they work; more kinds of entry; and a shared budget if a
   measurement asks for it.

Moving the viewer's background operations onto ops
([operations.md § "Migration plan"](operations.md#migration-plan), step 6)
does not depend on this. Each operation moved after step 5 needs no declaration
and no preparation code, so doing steps 1 to 5 first saves work there.

## Testing

- A second `read_views` over the same images decodes nothing, by `stats`.
- A missing photograph fails `read_views` with no decode counted.
- An index is opened once for two runs, and again after it is rebuilt.
- One open index is current for one reconstruction and stale for another that
  has its images in another order.
- A `.sift` file extracted again makes a kept verdict stale.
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
- **How many open indexes are kept**, and does closing a node in the viewer
  close its index? Today it does, unless a run still holds it.
- **Is a shared budget wanted from the start?** The proposal is separate
  budgets, reported together.
- **Does `images=` stay on `sfmtool.ops`?**
- **May `cache=` of `sfmtool.ops` stop accepting a `PhotographCache`?** The
  proposal is a clean break.
- **Is the index file per reconstruction or per workspace?** This is
  [hand-driven-reconstruction.md](hand-driven-reconstruction.md)'s question,
  and decides whether `sift_index_file` is permanent.
- **Which kinds come next?** Candidates are descriptors, cluster patches, and
  the viewer's `.sift` features for each image. The code gives no order.
- **The names** *workspace cache*, `WorkspaceCache` and `ReadViews`, for the
  glossary.
