# `sfm sift` Command

## Overview

`sfm sift` detects SIFT keypoints and descriptors in a set of images and writes
one `.sift` file per image for `sfm match` and `sfm solve`; with `--draw` it
draws those keypoints onto copies of the images. Exactly one action mode must
be specified per invocation. The files are `.sift` version 2
([sift-file-format.md](../../formats/sift-file-format.md#format-versions)): each
records the grey conversion as `feature_options.image_to_gray` and the image's
sharpness and gradient structure tensor, taken from the decode its thumbnail is
made from.

The command is implemented in
[`src/sfmtool/_commands/sift.py`](../../../src/sfmtool/_commands/sift.py), with
extraction in [`src/sfmtool/sift/extract.py`](../../../src/sfmtool/sift/extract.py).
For a workspace whose feature tool is `sfmtool`, the Rust function
`build_sift_files` in
[`sfmtool-core`](../../../crates/sfmtool-core/src/features/sift/files.rs) writes
the same files `--extract` writes, for a Rust caller such as the viewer (see
[SIFT § Building `.sift` files](../../core/features/sift.md#building-sift-files)).

To inspect an existing `.sift` file, use `sfm inspect <FILE.sift>`.

## Command Syntax

```bash
sfm sift [PATHS...] --extract | --draw <DIR> [OPTIONS...]
```

`PATHS` are image files or directories. When omitted, the current directory is
used. Directories are expanded recursively, keeping only files ending in
`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff` or `.bmp` (in any letter case), the
photographs of
[workspace.md § Which files are photographs](../../workspace/workspace.md#which-files-are-photographs);
a file named directly is used whatever its extension.
[Nested workspaces and directories of pictures](../../workspace/workspace.md#directories-a-search-leaves-out)
are left out, and the command prints how many images that is. An image that `PATHS`
names more than once, such as by its directory and by its own path, is used
once, at its first place, and the printed counts and `--range` count it once;
nothing is printed about the repeat. It is spelled as the first directory in
`PATHS` whose expansion lists it gives it, which is that directory as typed and
then the names below it in their own letter case, and as the first path spells
it when none lists it. Two
paths name one image when they are equal once made absolute with `.` and `..`
folded, without regard to letter case on Windows. An image reached through a
link has another path, so it counts as another image. The command errors if no image remains after expansion
and `--range` filtering.

`-r/--range` also accepts the name of one of the workspace's named image lists:
a value with a letter in it is a name, one name with one range narrows the
list, and a slice after the name (`'walk1[:30]'`) takes part of the list by
position. A list replaces `PATHS`, and giving both is an error; the workspace
is the one found from the current directory, and only the list's members that
are image files, and are not in a directory a search leaves out, are used, in the
list's order or the slice's. The rules and errors are in [the
shared `-r/--range` option](../README.md#the-shared--r--range-option).

## Action Modes

Exactly one of these is required:

| Mode | Description |
|------|-------------|
| `--extract / -e` | Extract SIFT features from images, writing `.sift` files |
| `--draw / -d <DIR>` | Draw SIFT features as ellipses on copies of the images, saved in `<DIR>`, a new, empty or already marked directory, as `<stem>.sift<extension>` ([Drawings](#drawings)) |

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--filter-sfm` | path | | Only draw the features used in a `sift_files` `.sfmr` reconstruction ([with `--draw`](#the-features-of-a-reconstruction)) |
| `--range / -r` | string | | Range expression for file numbers (e.g., `1-100`, `1-100:2`, `5,10,15`), or the name of a named image list of the workspace, whose images are used in place of `PATHS`; one name with one range keeps the list's members whose frame number is in the range |
| `--num-threads / -t` | int | -1 (all) | Thread count for extraction (`colmap` and `opencv` only) |
| `--tool` | `colmap` \| `opencv` \| `sfmtool` | workspace | Use this feature tool instead of the workspace |
| `--dsp / --no-dsp` | bool | off | Domain size pooling; requires `--tool colmap` |

`--dsp / --no-dsp` is rejected without `--tool`, and with any `--tool` other
than `colmap`. In workspace mode domain size pooling comes from the workspace
configuration; change it by reinitializing the workspace with
`sfm ws init --dsp --force`.

The `sfmtool` tool is the toolkit's own SIFT (the Rust `sfmtool-core`
implementation), calibrated to match COLMAP's keypoint density and descriptor
convention. With `double_image` on, its default, it doubles an image before
detection unless the image's width or height reaches the options'
`double_image_below_long_side`, which a new workspace and `--tool sfmtool` set
to 4096 and an older workspace does not have
([SIFT § 1. Scale-space pyramid](../../core/features/sift.md#1-scale-space-pyramid)).
It needs no external library and parallelizes internally, so it ignores
`--num-threads`. It chooses how many images to decode and extract at
once from the core count, available memory and whether it doubles the
images, and the
`SFMTOOL_SIFT_EXTRACT_WORKERS` environment variable overrides that number (see
[Extraction-orchestration pipelining](#extraction-orchestration-pipelining)).

## Workspace and Tool Modes

The feature tool and its options come from one of two places:

- **Workspace mode** (no `--tool`): the command finds the workspace containing
  the common parent directory of the images and reads the feature tool, its
  options and `feature_prefix_dir` from its `.sfm-workspace.json` (see
  [workspace.md](../../workspace/workspace.md)). If no workspace is found, the
  command errors and asks for either `sfm ws init` or `--tool`.
- **Tool mode** (`--tool` given): the workspace is not consulted at all. The
  tool runs with its default options (plus `--dsp` for `colmap`). Both
  `--extract` and `--draw` use this tool's feature directory, even for images
  inside a workspace.

## Output Location

Each image `<dir>/<name>` gets one `.sift` file:

- In workspace mode: `<dir>/<feature_prefix_dir>/<name>.sift`.
- In tool mode: `<dir>/features/<type>-<xxh128>/<name>.sift`, where `<type>` is
  `sift-colmap` (with `-dsp` and `-max<N>` suffixes when those options differ
  from the defaults), `sift-opencv` or `sift-sfmtool`, and `<xxh128>` is a
  hash of the tool name, type and options.

`--extract` skips an image whose `.sift` file already exists and is at least as
new as the image (by modification time), and reports how many images were
skipped and how many were extracted.

## Mipmaps

In a workspace, `--extract` also makes the mipmap of each out-of-core
photograph among the images it extracted, those with a side over 1536 px and no side of 1 px, at
the settings of the workspace's `mipmap_options`, so a solve's workspace has
them before the viewer opens it ([mipmaps.md](../../core/camera/mipmaps.md)). Once every `.sift` file is
written, `image_files_to_sift_files` calls `PhotographCache.build_mipmaps`
([python-bindings.md § `photographs`](../../python-bindings.md#photographs))
over those images on one cache of budget 0: a mipmap already current is read,
not made again, an in-core photograph is not decoded, and each out-of-core one
whose mipmap is missing or stale is decoded again for its build, whichever the
feature tool. The build decodes the photograph itself rather than taking the
array the extraction decoded, which keeps the two apart and cannot hand the
build the wrong pixels, at the cost of a second decode, 0.8 to 1.7 s for a
200-megapixel photograph. The builds start after the extraction's decodes are freed, and
the cache's default build budget (a quarter of physical memory, between 1 and
16 GiB) bounds them, where the `sfmtool` tool's extraction runs as many images
as fit in half of physical memory, so they do not raise the command's peak memory: over two 24-megapixel
JPEGs it peaks at about 960 MiB with mipmaps made and without. The `.sift`
files are the same bytes whatever the workspace's `mipmap_options`.

When there is an out-of-core photograph, the summary has one more line after
the count of new `.sift` files:

```
New SIFT feature extraction (SFMTOOL): 3 / 3 image(s)
New mipmaps: 2 / 2 out-of-core image(s)
```

the first number the mipmaps made, the second the out-of-core photographs
extracted whose mipmaps are now current, made or found so. A photograph whose
mipmap could not be made, such as every photograph of a workspace whose
`mipmap_options` is invalid, is a line `Warning: no mipmap was made: <why>`
on standard error, naming it, and its `.sift` file is still written. For an
image in core, and for every image outside every workspace, the header is
read and nothing is written; when no image is out of core, nothing is
printed. Images skipped as up to date are not looked at. The same happens
where `sfm solve`, `sfm match`, `sfm to-colmap-db` and, for the `colmap` and
`opencv` tools, `sfm pick-images` extract missing features, since they extract
through `image_files_to_sift_files`.

## Version refusals

In a workspace, a version 1 workspace file is refused before anything else,
with or without `--extract`, naming the file and sfmtool 0.4.1, the last
release that upgrades it
([workspace.md § A command that uses a workspace requires version 2](../../workspace/workspace.md#a-command-that-uses-a-workspace-requires-version-2)).
A version 1 `.sift` file is refused by the reader, naming the file and
sfmtool 0.4.1, the last release that reads it
([sift-file-format.md § Format versions](../../formats/sift-file-format.md#format-versions)).

When `--extract` has at least one file to write, it refuses, before writing
anything:

- **version 1 settings**, feature options with no `image_to_gray`: no `.sift`
  file is written from them, and the error names sfmtool 0.4.1 as the last
  release that converts them;
- **a `colmap` or `opencv` conversion other than the tool's**: the error names
  the tool and the one conversion it makes;
- **the `sfmtool-undistort` tool**: the files of an undistorted workspace are
  made by `sfm undistort`, and the error says to run it again, into a new or
  empty directory.

The same refusals apply where [`sfm solve`](../reconstruction/solve-command.md),
[`sfm match`](match-command.md) and
[`sfm to-colmap-db`](../colmap-interop/to-colmap-db-command.md) extract missing
features; for `sfm to-colmap-db` the settings are its `.sfmr`'s record. In tool
mode outside a workspace, the tool's version 2 defaults name a new folder.

## Drawings

`--draw <DIR>` writes one drawing per image, named as the image with `.sift`
before the extension: `frame_01.jpg` is drawn at `<DIR>/frame_01.sift.jpg`. The
extension is spelled as the image spells it. `<DIR>` is created when it does not
exist, and the command [marks it](../../workspace/workspace.md#directories-a-search-leaves-out)
as holding no photographs, so the search of a directory above it leaves the
drawings out. A directory that holds files and is not marked is refused before
any work, so no photograph is overwritten; a run into a marked one replaces the
drawings of the same names.

Images of several directories are drawn at `<DIR>/<subdir>/<drawing>`, where
`<subdir>` is the image's directory relative to the deepest directory that holds
all the images, so `images/walk1/frame_01.jpg` and `images/walk2/frame_01.jpg`
give `<DIR>/walk1/frame_01.sift.jpg` and `<DIR>/walk2/frame_01.sift.jpg`. An
image in that deepest directory itself is drawn at `<DIR>/<drawing>`. Images on
different Windows drives or network shares share no directory, so `<subdir>` is
then the whole directory, starting with the drive letter, or with `UNC`, the
server and the share.

**What is drawn.** Each feature is its ellipse, in green, with a red disc at its
centre. The disc is centred on the pixel that covers the feature's position, and
the ellipse is drawn through the pixels that cover it: pixel (0, 0) covers
[0, 1) x [0, 1), so a feature at (10.7, 4.2) has its disc at column 10, row 4.

### The features of a reconstruction

`--filter-sfm <FILE.sfmr>` draws, for each image, only the features that the
tracks of the reconstruction use. The tracks refer to features by their index in
the `.sift` files that the reconstruction was built from, so those are the files
drawn, below each image in the feature folder that the reconstruction records,
also when `--tool` or the workspace names another folder.

- An `embedded_patches` reconstruction has no `.sift` files. It is refused, with
  status 2, before `<DIR>` is made.
- An image is found in the reconstruction as
  [`sfm flow --reconstruction`](../image-processing/flow-command.md#comparison-mode---reconstruction)
  finds it, by its path below the reconstruction's workspace, also through a
  folder of the workspace that is a link to storage elsewhere. An image outside
  that workspace is not drawn.
- An image of the reconstruction whose `.sift` file is missing, or has another
  content hash than the reconstruction records in
  [`sift_content_hashes`](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only),
  is not drawn. The error names the file.
- An image of the reconstruction that none of its tracks uses is drawn with no
  features, and a warning names it. So is an image in the workspace that the
  reconstruction does not contain, when it has a `.sift` file in the feature
  folder that `--tool` or the workspace names. Without that file it is not
  drawn.

### Images that are not drawn

An image is reported on stderr as an error, and the command continues with the
next one, when its `.sift` file is missing or damaged, when it cannot be read or
its drawing written, when `--filter-sfm` refuses it as above, or when its
drawing would replace one of the same run. The last happens to two images whose
paths differ only in letter case, when `<DIR>` is on a file system that ignores
letter case: the first is drawn and the second is not.

After the images, the command prints `Drew <n> of <m> images in <DIR>`. It
exits with status 1 when any image was not drawn, and with 0 otherwise.

## Extraction-orchestration pipelining

The Rust `build_sift_files` runs its images concurrently on the same plan:
decode on threads of its own, extraction and save on the rayon pool, and the
same choice of how many images at once
([SIFT § Building `.sift` files](../../core/features/sift.md#building-sift-files)).
The measurements below are of the Python backend.

The Python extraction backend (`extract_sift_with_sfmtool`) processes images in
three stages: load+decode (`sfmtool.fileio.read_image_rgb`, see
[reading-and-writing-images.md](../../core/camera/reading-and-writing-images.md)), extract (the Rust core, GIL released,
internally rayon-parallel), then save (`write_sift`, zstd+ZIP). Measured
per-image stage split (ms): extract dominates at **85–91%** of the work;
load+thumbnail+save together are only **~7% on large images (2040×1536), ~15% on
small (270×480)**, and the source-file re-read used for content hashing is
effectively free (OS page cache serves it after the decode).

A load ∥ extract ∥ save pipeline is therefore a **single-digit-percent** win on
local/SSD storage, and is limited less by the GIL than by **CPU saturation**:
the rayon extract already uses every core, so overlapping the save — or decoding
the next image — *contends* for cores rather than hiding idle time. The one
stage with genuine idle time to hide is the **disk read** (`read_image_rgb` already
releases the GIL) — *and*, on small images, the cores the per-image rayon extract
cannot itself saturate (measured: 1→4 threads scales only **3.1×** on a 270×480
image, ~23% idle), plus each image's serial floor (octave-0 build, setup). So
rather than a full three-stage pipeline, the backend implements several targeted,
low-risk overlaps:

- **Decode and extract several images concurrently**, yielding results in input
  order. A `ThreadPoolExecutor` of *K* workers runs up to *K*
  decode+extract pipelines at once (FIFO over the in-flight futures preserves
  order and re-raises decode/extract errors in order); the bounded look-ahead
  caps memory to ~*K* decoded frames + pyramids. This hides disk-read latency
  **and** overlaps one image's serial floor with another's parallel work, so the
  cores the per-image rayon leaves idle on small images get filled. Both
  `read_image_rgb` and the Rust extract release the GIL, and rayon's *single
  global pool* caps the extract's threads at the core count, so more in-flight
  extracts keep that pool fed rather than adding threads. The decodes are
  outside that pool: each runs on its Python worker thread, and for a JPEG wider
  than 128 px `jpeg-decoder` also starts one OS thread per colour component for
  the decode. So while images are being decoded the runnable threads can exceed
  the core count. A decode is short beside an extract (about 13 ms against
  several hundred on dino, below), so that overlap is brief. *K* must scale *with*
  the core count to fill a many-core host. The backend takes it from the
  `default_concurrent_images(width, height, params)` binding, the Rust count
  that `build_sift_files` also uses
  ([SIFT § Building `.sift` files](../../core/features/sift.md#building-sift-files)):
  the core count, capped by memory, since each in-flight image holds a decoded
  frame plus its f32 gaussian pyramid, measured at up to 164 B per source
  pixel when the image is doubled and 57 when it is not and counted as 192 and
  64, so *K* is capped to keep the in-flight set within half of physical
  memory. The
  per-image footprint is estimated from the first image's dimensions — decoded
  once on the calling thread to size the pool, then reused as image 0's input —
  assuming a batch of like-sized images (one workspace).
  `SFMTOOL_SIFT_EXTRACT_WORKERS` overrides everything (`1` restores
  one-at-a-time; a value below 1 counts as 1, and a non-integer value is
  ignored with a warning). Measured win (point-in-time, 4-core box, release
  build, seoul_bull 270×480): **~1.27× batch throughput** (100 imgs 37.6→29.6 ms/img at
  1→4+ workers), no single-image regression; because a 270×480 image already
  reaches ~4.5 effective cores, that box is near-saturated at *K*=4 and the win
  there is modest — the memory-bounded core-scaled default matters on many-core
  hosts, where the old constant `4` left most cores idle. (Illustrative
  snapshots, not invariants — rerun `bench-sift` to refresh.) See
  `_stream_sift_with_sfmtool` in `sift/extract_sfmtool.py`.
- **Stream `.sift` writes per image** instead of buffering a whole chunk
  (`chunk_size = 500` images) in memory — `extract_sift_with_sfmtool` is a
  generator that yields one result at a time, and `image_files_to_sift_files`
  in [`sift/extract.py`](../../../src/sfmtool/sift/extract.py) writes each as it
  arrives. A peak-memory win (hundreds of MB for dense, high-resolution inputs).
  The pipeline only runs on images that the up-to-date check in
  [Output Location](#output-location) did not skip.
- **The `write_sift` binding releases the GIL** (`py.detach`) around its
  zstd/ZIP compression and file write, so a save can run concurrently with other
  Rust work.
- **Overlap the save with the next extract — on the rayon pool, not a thread.**
  `image_files_to_sift_files` drains results into a `SiftWriteQueue` (the
  `sfmtool.fileio` PyO3 class, in
  [`fileio/sift.rs`](../../../crates/sfmtool-py/src/fileio/sift.rs)): `submit`
  checks and copies the data (GIL held) and `rayon::spawn`s the
  compression+write onto the **same global pool the extract uses**, then
  returns; `join_oldest` and `join` await saves and surface their errors in
  order. The save of image *i* thus overlaps the extract of image *i+1*. This
  is **unconditional** — no spare-core gate. Backpressure bounds the queue at a
  **two-save look-ahead** (the queue's `lookahead`, default 2): `submit` first
  joins the oldest save when two are already in flight, so at most ~2
  compressed images are buffered. (Distinct from the *extract* concurrency's
  *K*-image look-ahead above.)
  The drain is guaranteed on every exit: the write loop is a `with
  SiftWriteQueue()` block, whose clean exit calls `join` and whose exit by
  exception calls `drain` (a non-raising await of in-flight saves, so it can't
  mask an exception already unwinding), and `SiftWriteQueue::Drop` awaits any
  stragglers as a structural backstop — a spawned save never outlives the
  queue, so an error mid-stream can't leave a half-written `.sift` racing the
  next step. Each wait runs Python's signal handlers every 50 ms, so a
  Ctrl+C while `image_files_to_sift_files` waits for a save raises from the
  wait and cancels the queue: a save not yet started does not start, and
  one writing stops between two entries and leaves the file that was at its
  path, if any, as it was. A queue can take a `progress=` when it is made,
  which its saves are cancelled by and its waits count the files saved in;
  `image_files_to_sift_files` takes no `Progress`, so it makes its queue
  without one.

Why both the decode and the save are worth hiding: they are **fixed per-image
costs that do not shrink with core count**, while the rayon extract does.
Measured on dino (2040×1536): decode ≈ 13 ms, save (zstd/ZIP) ≈ 26 ms — both
constant — versus extract ≈ 1244 / 730 / 546 / 407 ms at 1 / 2 / 3 / 4 threads
(Amdahl fit `≈ 165 + 1088/p` ms). So the decode+save "gap between images" is a
small slice when extract dominates (few cores, large images) but a growing
fraction as cores scale and extract collapses toward its ~165 ms serial floor.

**Why the save goes on the rayon pool, not a worker thread (the contention
trap).** The decode is prefetched on Python threads (`read_image_rgb` releases
the GIL). It is not free: besides waiting on the disk it uses CPU, about 13 ms per
dino image, on its Python thread and, for a JPEG wider than 128 px, on the one
thread per colour component `jpeg-decoder` starts. Those threads are outside the
rayon pool too, so they can deschedule a rayon worker in the way described next;
that cost has not been measured separately, and a decode is about half a save's
CPU time. The save is *CPU-bound* (single-stream zstd). An earlier attempt offloaded it to a dedicated
`ThreadPoolExecutor` writer thread; that **regressed ~25–30%** (wall *and*
CPU-seconds) on a fully-subscribed box. Root cause: a separate OS thread pushes
the runnable-thread count to *N+1* on *N* cores, so the kernel deschedules a
rayon worker mid-chunk; the descheduled worker stalls at one of the extract's
many sync barriers (sequential octaves, separable-blur passes) and the others
**busy-spin**, burning CPU for no work (hence the CPU-seconds inflation ≫ the
~2 s of actual save work). Verified: the same concurrent save caused **0%
slowdown with spare cores**, and external tenant load reproduced the identical
inflation — i.e. the cause is core oversubscription, not the write path.

Submitting the save as a **rayon task** instead avoids this: the pool stays at
*N* threads, one worker runs the ~26 ms save while the extract's `par_iter`
proceeds on the other *N−1* (rayon routes chunks only to available workers, so no
barrier waits on the saving worker → no spin). The cost is only the genuine
`save/N` of lost worker-time. Measured back-to-back on a 4-core box, the in-pool
overlap is **CPU-neutral vs inline** (the +25 % inflation of the thread approach
is gone), so it is safe to enable unconditionally; the wall-time win itself
materialises on many-core boxes, where the extract's serial floor leaves workers
genuinely idle for the save to fill. Ordering is preserved (the generator yields
in input order; `join`/`join_oldest` re-raise decode/write errors), and writes
target distinct files so a single in-flight save keeps up (save ≪ extract). The
COLMAP/OpenCV backends share the same queue unchanged (they return eager lists).

## Usage Examples

```bash
# Extract features for the images of a named image list, frames 10-20
sfm sift --extract -r walk1_sharp -r 10-20

# Extract features for all images in workspace
sfm sift --extract

# Extract with specific tool override
sfm sift --extract --tool opencv

# Extract with the sfmtool (Rust) backend
sfm sift --extract --tool sfmtool

# Visualize features on images
sfm sift --draw ./sift_viz

# Visualize only features used in a reconstruction
sfm sift --draw ./sift_viz --filter-sfm sfmr/solve_001.sfmr
```
