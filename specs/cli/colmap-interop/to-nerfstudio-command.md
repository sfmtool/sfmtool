# `sfm to-nerfstudio` Command

## Overview

Converts a pinhole `.sfmr` workspace (typically produced by `sfm undistort`)
into the directory layout expected by [Nerfstudio](https://docs.nerf.studio/),
so the output is directly trainable with `ns-train` without any further
processing:

```bash
sfm undistort source.sfmr
sfm to-nerfstudio source_undistorted/sfmr/undistorted.sfmr my_dataset/
ns-train nerfacto --data my_dataset/
ns-train splatfacto --data my_dataset/
```

The conversion is purely a re-packaging step. Extrinsics, intrinsics, and 3D
points are read from the input reconstruction and re-emitted in nerfstudio's
coordinate convention and JSON layout. No new SfM work is performed.

The output matches what `ns-process-data` produces for the parts
nerfstudio reads (schema, coordinate frame, PLY structure).

## Command Syntax

```bash
sfm to-nerfstudio <INPUT.sfmr> [<OUTPUT_DIR>] [OPTIONS...]
```

`OUTPUT_DIR` is an optional positional argument (matching the positional
`OUTPUT` convention of `to-colmap-bin` and `to-colmap-db`).

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `OUTPUT_DIR` (positional) | path | `{stem}_nerfstudio/` next to input | Output dataset directory, [new or empty](#the-output-directory-is-new-or-empty) |
| `--num-downscales` | int ≥ 0 | 3 | Number of downsampled image pyramid levels (0 disables the pyramid) |
| `--jpeg-quality` | int 1–100 | 95 | JPEG quality for downsampled pyramid images |
| `--include-colmap` | flag | off | Also emit a `sparse/` directory with COLMAP `.bin` files |
| `--range / -r` | range expr or name | none | Export only images whose file number matches the range (e.g. `10-50` or `0-9,20-29`), or the members of the named image list it names. Observations on excluded images are dropped. |
| `--filter-points` | flag | off | With `--range`, also drop 3D points that have no remaining observations. Requires `--range`. |

`-r/--range` also accepts the name of one of the named image lists of the
reconstruction's workspace: a value with a letter in it is a name, one name
with one range narrows the list, and a slice after the name (`'walk1[:30]'`)
takes part of the list by position. The list is matched against the
reconstruction's image names, so the image files need not exist; it keeps the
reconstruction's images that are members, in the reconstruction's order,
ignores members the reconstruction does not hold, and is an error naming the
list when none are left. The subsetting is shared with `sfm to-colmap-bin`. The
rules and errors are in [the shared `-r/--range`
option](../README.md#the-shared--r--range-option).

Input cameras must all be pinhole (zero distortion). The command rejects any
reconstruction with a distorted camera and tells the user to run
`sfm undistort` first. A full panorama (`EQUIRECTANGULAR`) is rejected too, since
no pinhole describes it. It rejects the same way, naming the camera and the
correction, a reconstruction whose images carry a radial correction or
rolling-shutter rates
([sfmr-file-format.md](../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional)),
even on an `SFMTOOL_PINHOLE` camera whose own spline is zero: a frame's lens is
an `OPENCV` pinhole with no distortion, which holds neither. Both checks run
before any file is written.

## Output Structure

```
{output_dir}/
├── .sfm-not-photographs
├── transforms.json
├── sparse_pc.ply
├── images/
│   ├── <original_basename_or_frame_00001>.jpg
│   └── ...
├── images_2/        (width/2, height/2)
├── images_4/        (width/4, height/4)
├── images_8/        (width/8, height/8)
└── sparse/                  (only with --include-colmap)
    ├── cameras.bin
    ├── images.bin
    ├── points3D.bin
    ├── rigs.bin
    └── frames.bin
```

### The output directory is new or empty

The command writes only to a directory that does not exist yet or holds
nothing, the default one included. Any other is refused before anything is
written, with the first names in it, by the check `sfm undistort` makes
([undistort-command.md](../image-processing/undistort-command.md#the-output-directory-is-new-or-empty)).
`images/<file name>` in the reconstruction's workspace can be the photograph
itself, and in any other directory it can be another photograph.

What an export that failed or was stopped by Ctrl+C has written is left, and
so the next run into that directory is refused, as after a finished one, until
it is deleted. The message says so.

The images in the directory are copies of photographs, so the command
[marks it](../../workspace/workspace.md#directories-a-search-leaves-out)
with a `.sfm-not-photographs` file before it writes the first one, and a search
of a workspace that holds the directory does not take them. `transforms.json`
and `sparse/` do not name the file.

### What nerfstudio reads

The minimum nerfstudio needs to train is `transforms.json` plus `images/`.
`sparse_pc.ply` seeds initial Gaussians for `splatfacto` and is used for
viewer point-cloud display. The `images_N/` pyramids let nerfstudio's
`downscale_factor` setting load pre-resampled images instead of resizing on
the fly.

## How It Works

### 1. Coordinate Conversion

Nerfstudio's target convention is the same as `.sfmr`'s canonical
convention: a Z-up world with **world-from-camera** poses in OpenGL camera
axes (+x right, +y up, +z back — the camera looks down −Z). See the
"Coordinate System Conventions" section of
[`sfmr-file-format.md`](../../formats/sfmr-file-format.md). The exporter
therefore performs **no axis conversion**:

1. Build the 4×4 camera-from-world matrix from the WXYZ quaternion and
   translation in the reconstruction.
2. Invert to get world-from-camera. That matrix is serialized as-is.

The `applied_transform` (3×4) we emit is the **identity**:

```
[[1, 0, 0, 0],
 [0, 1, 0, 0],
 [0, 0, 1, 0]]
```

The field is still written — Nerfstudio consumers expect it — but it is a
no-op, and point cloud positions are written to `sparse_pc.ply` unchanged.

**Relationship to the old COLMAP-based export.** Before the `.sfmr` format
adopted the canonical convention, reconstructions held COLMAP-convention
data verbatim, and this exporter did the conversion itself: it negated the
Y and Z camera columns (OpenCV → OpenGL camera axes) and emitted
`applied_transform = [[1,0,0,0],[0,0,1,0],[0,-1,0,0]]` — the world
rotation `W` that Nerfstudio applies to COLMAP input. Exactly that
conversion now happens once, at the COLMAP import boundary (see
`from-colmap-bin` / `solve`), so the exporter's transform collapses to
identity. Exporting a canonical-convention file produces numerically
identical output to the old exporter run on the same scene's
COLMAP-convention file.

Implementation: `frame_transform_matrix` in
`src/sfmtool/_to_nerfstudio.py`. Quaternion → rotation matrix uses
`RotQuaternion.to_rotation_matrix` from the Rust bindings.

### 2. `transforms.json`

Built by `build_transforms_json` in `src/sfmtool/_to_nerfstudio.py`.

Single-camera reconstructions hoist intrinsics to the top level (matches
`ns-process-data` output):

```json
{
  "w": 2007,
  "h": 1511,
  "fl_x": 1471.812,
  "fl_y": 1471.812,
  "cx": 1003.5,
  "cy": 755.5,
  "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
  "camera_model": "OPENCV",
  "frames": [
    {
      "file_path": "images/<basename>.jpg",
      "transform_matrix": [[...], [...], [...], [0, 0, 0, 1]],
      "colmap_im_id": 1
    }
  ],
  "applied_transform": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
  "ply_file_path": "sparse_pc.ply"
}
```

Multi-camera reconstructions, and reconstructions with a non-zero per-image
intrinsic adjustment on any image, move intrinsics into each frame entry instead
of the top level, every frame carrying its own `w`, `h`, `fl_x`, `fl_y`, `cx`,
`cy` and distortion keys. Nerfstudio's dataparser reads each of these either
from the top level or from every frame, so one adjusted image puts the
intrinsics in every frame. `applied_transform` and `ply_file_path` are always
at the top level.

Field notes:

- `camera_model` is always `"OPENCV"` with `k1=k2=p1=p2=0.0`. `"PINHOLE"`
  would also work but `OPENCV` matches `ns-process-data` exactly and
  round-trips through more downstream tools.
- `frames` is ordered by image index in the source reconstruction.
- `colmap_im_id` is 1-based and contiguous, matching what
  `to-colmap-bin`'s `images.bin` would assign.
- Each frame's intrinsics are its image's, `image_intrinsics(i)`: its
  camera's with its intrinsic adjustment applied.
- Single- vs multi-camera is auto-detected via
  `len(unique(camera_indexes)) == 1`, and a reconstruction with an adjusted
  image counts as multi-camera.

### 3. `sparse_pc.ply`

ASCII PLY with one vertex element carrying x/y/z floats and r/g/b uint8
colors:

```
ply
format ascii 1.0
element vertex {N}
property float x
property float y
property float z
property uint8 red
property uint8 green
property uint8 blue
end_header
{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}
...
```

Point positions come from `recon.positions`, colors from `recon.colors`.
Positions are written as stored — the `.sfmr` world frame is already the
Nerfstudio world frame (`applied_transform` is identity), so cameras and
points share a frame with no re-transformation.

A PLY vertex is a finite position, so points at infinity (`w = 0`) are first
placed at a finite depth, far enough that their parallax is at most one pixel
in every camera that observes them, as `to-colmap-bin` places them
(`materialize_infinity_for_export` in `src/sfmtool/colmap/io.py`). The command
prints "`  Nerfstudio export: materializing N point(s) at infinity`" when it
moves any, and the PLY keeps one vertex per point. With `--include-colmap`,
`sparse/` holds the same finite points.

Hand-rolled writer (`write_sparse_ply`) — the format has one element type
and six fixed properties, so an external PLY library would add more
indirection than code. The reference `ns-process-data` output is also
`format ascii 1.0`, so we match it on disk.

### 4. Image Pyramid

For each level `i` in `1..=num_downscales`, the originals are downsampled by
`2**i` with `cv2.INTER_AREA` (better antialiasing than bilinear for
shrinking) and written to `images_{2**i}/` under the original's basename, in
the format its extension names, by `write_image_rgb` (a JPEG at
`--jpeg-quality`) or, for a source with alpha, `write_image_rgba`. Each
source image is read once and emits all pyramid levels in a single pass. It is
read with `read_image_rgb`, or `read_image_rgba` when it has an alpha channel
([reading-and-writing-images.md](../../core/camera/reading-and-writing-images.md)), so the
levels have 8 bits per channel, keep a source's alpha, and hold a grey source as
3 channels. `images/` is a byte copy of each original (§ "5. Image Placement
and Filenames"), so a 16-bit source gives a 16-bit image in `images/` beside
8-bit downscaled levels.

`--num-downscales 0` skips the pyramid entirely; nerfstudio will resample on
the fly.

### 5. Image Placement and Filenames

Originals are copied into `images/` with `shutil.copy2` (preserves mtime).
The destination basename is the source image's basename (`Path(name).name`,
dropping any subdirectory prefix).

If two source images would collapse to the same destination basename
(e.g., `cam0/img.jpg` and `cam1/img.jpg`), the command errors out. Names that
differ only in letter case count as the same on every file system, since a
dataset that holds both cannot be copied to a file system that ignores letter
case. We never duplicate files; the duplicate-naming behavior in
`ns-process-data`'s output is not replicated. The names are checked before
anything is written.

Once each image is copied and its pyramid written, the command prints its line,
`  [<done>/<total>] <image name>`. The exporter, `export_to_nerfstudio` in
[`_to_nerfstudio.py`](../../../src/sfmtool/_to_nerfstudio.py), reports into
the `sfmtool.progress.Progress` it is given
([python-progress.md](../../python-progress.md)): a phase per image, named by
the image, in which the image is placed and its pyramid written, and after
each image a count of the `images` placed. The command prints each image's
line from its `on_event` handler, pairing the phase's name with the count that
follows it. Cancelling the `Progress` stops the export before the next image
with `InterruptedError`, and the files already written are left.

### 6. COLMAP Export (`--include-colmap`)

When set, the command writes `sparse/{cameras,images,points3D,rigs,frames}.bin`
into the output directory using the existing `colmap.io.save_colmap_binary`
function (the same code path as `sfm to-colmap-bin`, so a camera with an
adjusted image is written once per image, and a rig whose sensor camera would
be split is refused before any file is written; see
[to-colmap-bin-command.md](to-colmap-bin-command.md#cameras)). Off by default —
nerfstudio doesn't read these files for training, and skipping them keeps
the output smaller.

## Module Layout

| File | Responsibility |
|------|----------------|
| `src/sfmtool/_commands/to_nerfstudio.py` | Click CLI shim (option parsing, .sfmr load, error wrapping) |
| `src/sfmtool/_to_nerfstudio.py` | Coordinate conversion, `transforms.json` builder, PLY writer, image placement, pyramid generation, top-level `export_to_nerfstudio` orchestrator |
| `src/sfmtool/_output_directory.py` | `require_new_or_empty_directory`, the check of the output directory, and `make_picture_directory`, which marks it |
| `src/sfmtool/colmap/io.py` (existing) | `save_colmap_binary` is reused for `--include-colmap` |
| `tests/test_to_nerfstudio.py` | Unit tests for coordinate conversion, PLY writer, filename strategy, plus end-to-end CLI tests (uses `pinhole_sfmr_17_images` fixture: undistort + to-nerfstudio over the seoul_bull dataset) |

## Out of Scope

- **Mask images.** `.sfmr` does not carry masks today. If/when it does,
  `mask_path` per frame can be added.
