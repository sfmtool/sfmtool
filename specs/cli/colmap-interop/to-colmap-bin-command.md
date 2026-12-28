# `sfm to-colmap-bin` Command

## Overview

`sfm to-colmap-bin` writes a reconstruction stored in a `.sfmr` file as COLMAP's
five-file binary sparse model, so it opens in the COLMAP GUI or any tool that reads that
format; `--range` exports a subset of images.

## Coordinate Convention

This command is a convention boundary: `.sfmr` data is stored in the
canonical Z-up / −Z-forward convention, while COLMAP binary files use
COLMAP's +Z-forward, Y-down convention. On export the canonical→COLMAP
conversion is applied — the camera-frame flip `S` on every pose (including
rig `sensor_from_rig` poses) and the inverse world canonicalization `W⁻¹`
on world-space data — so the written `.bin` files are genuine
COLMAP-convention data. `sfm from-colmap-bin` applies the forward
conversion, so an export/import round trip is stable. See the "Coordinate
System Conventions" section of
[`sfmr-file-format.md`](../../formats/sfmr-file-format.md) for the transform
definitions.

## Command Syntax

```bash
sfm to-colmap-bin <INPUT.sfmr> <OUTPUT_DIR> [OPTIONS]
```

`INPUT.sfmr` must exist and have the `.sfmr` extension (compared
case-insensitively); any other extension is a usage error.

### Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--range / -r` | range expression or name | (none) | Export only images whose file number matches the expression, or the members of the named image list it names. Observations on excluded images are dropped. |
| `--filter-points` | flag | off | With `--range`, also drop 3D points that have no remaining observations. Default is to keep all 3D points. |

`-r/--range` also accepts the name of one of the named image lists of the
reconstruction's workspace: a value with a letter in it is a name, one name
with one range narrows the list, and a slice after the name (`'walk1[:30]'`)
takes part of the list by position. The list is matched against the
reconstruction's image names, so the image files need not exist; it keeps the
reconstruction's images that are members, in the reconstruction's order,
ignores members the reconstruction does not hold, and is an error naming the
list when none are left. The rules and errors are in [the shared `-r/--range`
option](../README.md#the-shared--r--range-option).

`--filter-points` is only meaningful together with `--range`; supplying it
without it is an error. The range grammar matches `sfm sift -r`, `sfm match -r`,
`sfm solve -r`, and `sfm xform --include-range` (parsed with
`sfmtool.reconstruction.RangeExpr`, matched against file numbers recovered by
`number_from_filename`).

## Output Files

```
output_dir/
  cameras.bin
  images.bin
  points3D.bin
  rigs.bin       (always written; synthesized implicit values when no rig data)
  frames.bin     (always written; synthesized implicit values when no rig data)
```

The output directory is made when it is missing, and may hold other files, such as a COLMAP
database. It may not hold a file of a COLMAP model: `cameras`, `images`, `points3D`, `rigs` or
`frames`, with the extension `.bin` or `.txt`. The command then stops before it reads the
reconstruction, writes nothing and lists the files in the way, so it never replaces a model, such
as the one the reconstruction was imported from. The text files count because COLMAP reads the
binary model of a directory that holds both, so a new binary model would hide a text one. To export
again, give another directory or delete the earlier model first.

## Feature sources

COLMAP's `images.bin` stores, per image, a list of 2D keypoints that the
observations index into. How the export builds that list depends on the
reconstruction's feature source:

- **`sift_files`.** The keypoint positions are read from each image's `.sift`
  file in the workspace. One that is missing, or is not
  [the one the reconstruction was built from](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only),
  is an error that names it, before anything is written. The observations
  keep their feature indices into the `.sift` files.
- **`embedded_patches`.** The keypoints are stored inline, one per observation,
  and no `.sift` file is read. The export gives each image's observations dense
  feature indices `0..n` that exist only in the written `images.bin`; they do
  not correspond to any `.sift` file.

## Points at infinity

COLMAP stores every 3D point as a finite `(x, y, z)`. Points at infinity
(`w = 0`) in the input are placed at a finite depth before writing, far enough
that their parallax is at most one pixel in every camera that observes them, and
the command prints how many points it moved. A reconstruction without points at
infinity is written unchanged.

## Cameras

COLMAP has one set of intrinsics per camera and none per image, while a `.sfmr`
image can carry an intrinsic adjustment of its camera's focal and principal
point ([sfmr-file-format.md](../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional)).
So a camera with a non-zero adjustment on any of its images is written as one
COLMAP camera per image of it, each that image's intrinsics (its camera's with
its adjustment applied) in the camera's own model. Every other camera is
written once, as it is. The cameras keep their order, a split camera's images
following in image order, and `camera_id` is 1-based over the written list.

A COLMAP rig sensor holds one camera, so a reconstruction with rig data whose
sensor's camera would be split is refused with an error naming the camera,
before anything is written. The implicit rigs written for a reconstruction
without rig data are built from the written cameras, one per camera.

An image of an `SFMTOOL_PINHOLE` camera may also carry a radial correction and
rolling-shutter rates. No COLMAP camera model holds either,
nor the `SFMTOOL_PINHOLE` spline itself, so a reconstruction whose images carry
a non-zero value of either is refused before anything is written, with an error
naming the camera and the correction and pointing at `sfm undistort`, which
removes both with the distortion. This check comes before the split and the
rig check, so no path through the export, rig or not, writes an image without
its corrections. A camera whose model sfmtool does not write to COLMAP, such as an
`SFMTOOL_PINHOLE` or `SFMTOOL_FISHEYE` camera with no corrections, is refused
by the Rust writer, also before anything is written
([colmap-interop.md § Camera models](../../formats/colmap-interop.md#camera-models)).

Import does not fold cameras back: `sfm from-colmap-bin` reads each COLMAP
camera as one camera and gives no image an adjustment.

## Range Semantics

With `N` images in the input and `K` kept by `--range` or a named image list:

1. **Images.** Keep the `K` in their original relative order. Image IDs in
   `images.bin` are 1-based and contiguous over the kept set.
2. **Observations (tracks).** Keep every observation whose image is kept.
   For a `sift_files` reconstruction, feature indices within the kept images
   are preserved (see [Feature sources](#feature-sources)).
3. **3D points — default.** Keep every point. A point whose entire track
   referenced removed images becomes a point with zero observations in
   `points3D.bin` (track length 0, which is a normal in-format value). The
   point ID space stays 1:1 with the input, making side-by-side comparison
   against the original reconstruction straightforward.
4. **3D points — `--filter-points`.** Drop points with zero remaining
   observations, remap point IDs to be contiguous. Matches
   `xform --include-range` behavior.
5. **Cameras.** Kept unchanged, then split per image as in
   [Cameras](#cameras). Unused cameras are not pruned.
6. **Rig / frame data.** Frames that contain no kept image are dropped.
   Rigs and sensors are unchanged.

If `--range` matches no images, the command errors out with the available file
numbers listed.

## Usage Examples

```bash
# Export the full reconstruction for the COLMAP GUI
sfm to-colmap-bin sfmr/solve_001.sfmr colmap_export/
colmap gui --import_path colmap_export/ --image_path images/

# Export only the images of a named image list
sfm to-colmap-bin reconstruction.sfmr colmap_output/ -r hero_shots

# Export only images 10-50, keeping the full 3D point cloud
sfm to-colmap-bin sfmr/solve_001.sfmr colmap_export/ -r 10-50

# Same subset, but prune 3D points that no longer have any observations
sfm to-colmap-bin sfmr/solve_001.sfmr colmap_export/ -r 10-50 --filter-points
```

## Implementation

The image-subset logic lives in Rust, on `SfmrReconstruction`:

```rust
pub fn subset_by_image_indices(
    &self,
    image_indices: &[u32],
    drop_orphaned_points: bool,
) -> Result<Self, String>;
```

exposed to Python as `PySfmrReconstruction.subset_by_image_indices`. It
handles image/thumbnail/depth-stat filtering, track filtering with image
index remapping (each point's kept observations sorted by their new image
index, so the tracks stay sorted by point then image), optional
orphaned-point removal with contiguous point ID remapping, and rig/frame
filtering (dropping frames with no remaining images and remapping frame
indices).

The CLI shim, [`to_colmap_bin.py`](../../../src/sfmtool/_commands/to_colmap_bin.py),
checks the output directory with `require_files_absent` from
[`_output_directory.py`](../../../src/sfmtool/_output_directory.py), loads the
input and, when `--range` is given, calls
`apply_image_selection` from
[`_range_options.py`](../../../src/sfmtool/_commands/_range_options.py), which
it shares with `sfm to-nerfstudio`. For a range that helper parses `--range`
with `RangeExpr` and resolves file numbers to image indices via
`number_from_filename`; for a list it resolves the list with
`NamedImageLists.resolve_in_names` against the reconstruction's image names,
and applies a slice given after the name with `NamedImageLists.slice_members`.
Either way it then calls `subset_by_image_indices`. The shim then hands the result to
`save_colmap_binary` in [`colmap/io.py`](../../../src/sfmtool/colmap/io.py),
which calls `materialize_infinity_for_export` before converting and writing.
`save_colmap_binary` builds the written cameras with `_colmap_cameras`, which
refuses an image's radial correction or rolling-shutter rates
(`_refuse_lens_corrections` in
[`camera/cameras.py`](../../../src/sfmtool/camera/cameras.py)), and renumbers
the rig sensors' cameras with `_colmap_rig_frame_data`, which refuses a split
sensor camera. The Rust writer it calls,
[`write_colmap_binary`](../../../crates/sfmtool-colmap/src/colmap_io/write.rs),
writes the cameras it is handed and knows nothing of adjustments.

## Testing

CLI and end-to-end tests are in
[`tests/test_colmap_interop.py`](../../../tests/test_colmap_interop.py): the
non-`.sfmr` input error, a full export, a model already in the output
directory, points at infinity, `--range` with and
without `--filter-points`, and the range error cases.
[`tests/test_named_image_list_cli.py`](../../../tests/test_named_image_list_cli.py)
covers a named image list, narrowed and not, against a reconstruction whose
image files are absent, and its errors.
[`tests/test_per_image_intrinsics.py`](../../../tests/test_per_image_intrinsics.py)
checks a camera with an adjusted image written once per image with each image's
intrinsics beside a camera written whole, and the refusal of a split rig sensor
camera.
[`tests/test_per_image_lens_corrections.py`](../../../tests/test_per_image_lens_corrections.py)
checks the refusal of a radial correction and of rolling-shutter rates, with
nothing written.
