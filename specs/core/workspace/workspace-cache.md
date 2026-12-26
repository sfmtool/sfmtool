# Workspace Cache

Many operations on a reconstruction read the photographs its images were made
from: they need, for each image, the camera, the pose and the pixels. The
workspace cache is the object they ask. It belongs to one workspace, the
directory that holds the photographs. Given a reconstruction and a set of its
images, it reads those photographs, checks that each has the size the image's
camera says, and answers one view per image, ready for the functions that
compare patches of the photographs. What it has read stays in memory under a
byte budget, so the next operation on the same images decodes nothing.

The photographs themselves are kept by the
[photograph cache](../camera/photograph-cache.md), which knows files and not
reconstructions. The workspace cache is the step above it, which works out from
a reconstruction which files to ask for and what the answers are views of.

## Rust API

The cache is `sfmtool_core::workspace::cache`, in
[cache.rs](../../../crates/sfmtool-core/src/workspace/cache.rs). It has no
Python class: the bindings that read a reconstruction's photographs make one
for the call (see [Who reads through it](#who-reads-through-it)).

```rust
/// A handle: a clone is the same cache.
#[derive(Clone, Debug)]
pub struct WorkspaceCache { /* … */ }

impl WorkspaceCache {
    pub fn new(workspace_dir: &Path, photographs: Arc<PhotographCache>) -> Self;
    pub fn workspace_dir(&self) -> &Path;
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

    pub fn stats(&self) -> WorkspaceCacheStats;
}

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

pub struct WorkspaceCacheStats { pub photographs: PhotographCacheStats }

pub enum WorkspaceCacheError {
    Photograph { image: String, error: GetError },
    PhotographSize { index: usize, image: String, photograph: (u32, u32), camera: (u32, u32) },
    NoSuchImage { index: usize, image_count: usize },
    Cameras(String),
    OtherWorkspace { reconstruction: PathBuf, cache: PathBuf },
    Cancelled,
}
```

An operation that reads the photographs of `images`:

```rust
use sfmtool_core::workspace::cache::WorkspaceCache;

let cache = WorkspaceCache::new(&recon.workspace_dir, Arc::clone(&photographs));
let read = {
    let phase = progress.phase("decode images");
    cache.read_views(&recon, &images, &phase)?
};
let (next, report) =
    refine_normals_by(&recon, &read.views(), &pool, &step, None, progress)?;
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

## Who reads through it

| Reader | Read | Phase |
|--------|------|-------|
| The viewer's photometric steps and op runs, `ViewSources::decode` in [edits.rs](../../../crates/sfm-explorer/src/state/edits.rs) | `read_views` | `decode images` |
| *Add Image to Tracks*, `ViewSources::decode_available` | `read_available_views`, then, where the added image was left out, `read_views` of it for the reason | `decode images` |
| The Track Table's reference picks, `pick_reference` in [picks.rs](../../../crates/sfm-explorer/src/track_table_panel/picks.rs) | `read_available_views` of one point's images | none |
| `sfmtool.ops.run` and the op functions, [ops/photographs.rs](../../../crates/sfmtool-py/src/ops/photographs.rs) | `read_views` | `decode images` |
| `ImagePyramidSet.read` of a reconstruction, [patches/views.rs](../../../crates/sfmtool-py/src/patches/views.rs) | `read_views` | none |
| The colour calibrations, *Clear Inconsistent Colour* and the display bitmap render in core, which take a `&PhotographCache` | `read_available`, the crate's own form of `read_available_views` | `decode photographs` |

- **Each reader makes a cache where it needs one**, from the reconstruction's own
  `workspace_dir` and the photograph cache it shares. A `WorkspaceCache` holds
  nothing of its own besides these two, so two of one workspace answer as one
  does.
- **The core functions call `read_available`**, which takes a `&PhotographCache`
  and reads in the reconstruction's own workspace, so it has no other workspace
  to refuse and fails only when it is cancelled.
- **`ImagePyramidSet.read` keeps a read of its own** for a list of paths and for
  a reconstruction with a `workspace_dir` given, which name files that are not
  the reconstruction's.
- **The cluster-patches build** in the viewer reads a list of photograph files
  by path, through the photograph cache.

The bindings raise `get_err`'s exception for `Photograph` (`FileNotFoundError`,
`OSError` or `RuntimeError`), `InterruptedError` for `Cancelled`, and
`ValueError` for the rest.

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

## Non-goals

- **The SIFT index and the cluster patches** are not read through the cache, a
  single photograph cannot be asked for from inside a parallel loop, and ops do
  not receive the cache. [workspace-cache.md](../../drafts/workspace-cache.md)
  in the drafts proposes these.
- **Nothing is shared between processes.** Each has its own cache in memory;
  they share the files.
