# `sfm epipolar` Command

## Overview

Visualizes epipolar geometry between image pairs in a reconstruction. Draws epipolar
lines (or, for non-perspective cameras, epipolar **curves**) through shared feature
observations, optionally with stereo rectification or undistortion.

## Command Syntax

```bash
# Single pair mode
sfm epipolar <RECONSTRUCTION.sfmr> <IMAGE1> <IMAGE2> --draw <OUTPUT> [OPTIONS...]

# Adjacent pairs batch mode
sfm epipolar <RECONSTRUCTION.sfmr> --pairs-dir <DIR> [OPTIONS...]
```

Image arguments accept filenames (e.g., `image_003.jpg`) or file numbers (e.g., `3`).

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--draw / -d` | path | | Save visualization to this path |
| `--max-features` | int | all | Maximum shared features to visualize |
| `--line-thickness` | int | 1 | Thickness of epipolar lines (pixels) |
| `--feature-size` | int | 3 | Size of feature markers (pixels) |
| `--rectify / --no-rectify` | bool | `false` | Apply stereo rectification (pinhole/radial models only) |
| `--undistort` | flag | | Remove lens distortion (mutually exclusive with `--rectify`) |
| `--draw-lines / --no-lines` | bool | `true` | Draw epipolar lines/curves vs. horizontal scanlines |
| `--side-by-side / --separate` | bool | `false` | Single combined image, or two separate files (the second suffixed `_other`) |
| `--sweep-with-max-features` | int | | Run sort-and-sweep matching ([descriptor-matching.md](../../core/features/descriptor-matching.md)) with this many features |
| `--sweep-window-size` | int | 30 | Window size for sweep matching |
| `--pairs-dir` | path | | Process all adjacent pairs, saving to directory |

## Modes

### Single pair

Requires `IMAGE1`, `IMAGE2`, and `--draw`. Produces one visualization showing epipolar
geometry between the two images.

### Adjacent pairs

Uses `--pairs-dir` to batch-process every image in the reconstruction against its
neighbour. Saves **one visualization per image** to the output directory, named
by that image's stem (`<stem>.png`). Each image is paired with its successor;
the last image is paired backward with its predecessor so it gets a
visualization too. When not `--side-by-side`, only the named image's frame is
saved.

## Camera models and epipolar curves

The default visualization draws the epipolar geometry **directly on the original
images**, accounting for the full camera distortion model. For pinhole and mild
radial-distortion cameras the result is a straight line; for fisheye / wide-FOV
models (`OPENCV_FISHEYE`, `FOV`, `RAD_TAN_THIN_PRISM_FISHEYE`, …) it is a curve,
because the locus of possible matches is not straight in distorted pixel space.

This is implemented by sampling each back-projected ray at a range of depths and
reprojecting through the destination camera model — see
[`specs/core/camera/epipolar-curves.md`](../../core/camera/epipolar-curves.md) for the algorithm,
endpoint behavior (epipole / vanishing point), and degeneracies.

`--rectify` requires a rectifying homography, which only exists for
pinhole/radial models; it is rejected for fisheye cameras. `--undistort` works
for fisheye but discards the wide-FOV periphery, so the default (curves on the
original images) is preferred for those cameras. A full panorama
(`EQUIRECTANGULAR`) has the default only: `--rectify`, `--undistort` and
sort-and-sweep matching are refused for a pair with one, since each needs a
perspective image.

## Usage Examples

```bash
# Visualize epipolar geometry between two images
sfm epipolar solve.sfmr 3 7 --draw epipolar_3_7.png

# Rectified side-by-side view
sfm epipolar solve.sfmr image_003.jpg image_007.jpg --draw rect.png --rectify --side-by-side

# Batch all adjacent pairs
sfm epipolar solve.sfmr --pairs-dir epipolar_viz/

# With sweep matching overlay
sfm epipolar solve.sfmr 3 7 --draw sweep.png --sweep-with-max-features 2000
```
