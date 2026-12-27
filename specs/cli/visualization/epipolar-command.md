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
| `--draw / -d` | path | | Save visualization to this path, replacing a file already there |
| `--max-features` | int | all | Maximum shared features to visualize |
| `--line-thickness` | int | 1 | Thickness of epipolar lines (pixels) |
| `--feature-size` | int | 3 | Size of feature markers (pixels) |
| `--rectify / --no-rectify` | bool | `false` | Apply stereo rectification (pinhole/radial models only) |
| `--undistort` | flag | | Remove lens distortion (mutually exclusive with `--rectify`) |
| `--draw-lines / --no-lines` | bool | `true` | Draw epipolar lines/curves vs. horizontal scanlines |
| `--side-by-side / --separate` | bool | `false` | Single combined image, or two separate files (the second suffixed `_other`, [which must not exist yet](#single-pair)) |
| `--sweep-with-max-features` | int | | Run sort-and-sweep matching ([descriptor-matching.md](../../core/features/descriptor-matching.md)) with this many features |
| `--sweep-window-size` | int | 30 | Window size for sweep matching |
| `--pairs-dir` | path | | Process all adjacent pairs, saving to this directory, which must be [new or empty](#the-output-directory-is-new-or-empty) |

## Modes

### Single pair

Requires `IMAGE1`, `IMAGE2`, and `--draw`. Produces one visualization showing epipolar
geometry between the two images.

With `--separate`, the default, the first image is saved at the `--draw` path
and the second beside it, with `_other` before the extension: `e.png` and
`e_other.png`. A file at the `--draw` path is replaced, since the command line
names it. A file at the `_other` path is not: when one exists, whatever it is,
the command stops with an error before it writes anything. So drawing to the
same path again needs the earlier `_other` file deleted first, or
`--side-by-side`, which writes the `--draw` path alone.

### Adjacent pairs

Uses `--pairs-dir` to draw every image of the reconstruction with its neighbour,
one picture per image. The images of one directory whose file names are the
same apart from the file number are a sequence, ordered by that number. Each
image is paired with the next one of its sequence, whatever the gap between
their numbers, and the last is paired with the one before it so it gets a
picture too. So no image is paired with one of another directory, such as the
other sensor of a rig or a frame of another video. When not `--side-by-side`,
only the named image's frame is saved.

An image with no neighbour, because its file name has no number or no other
image is in its sequence, is not drawn. The command prints how many there are
and the first five names. When no image has a neighbour, it stops with an error
and writes nothing.

A pair that cannot be drawn, such as one with no shared features, is reported on
stderr with its error, and the other pairs are still drawn. The command ends
with how many images it drew, and exits with status 1 when any pair failed.

#### Names of the pictures

| Images | Picture of `x/frame_01.jpg` |
|--------|-----------------------------|
| all in `x/` | `<DIR>/frame_01.png` |
| in `x/` and `y/` | `<DIR>/x/frame_01.png` |
| in `x/`, with two that share a stem, such as `frame_01.jpg` and `frame_01.png` | `<DIR>/frame_01.jpg.png` |

A picture's subdirectory is its image's directory relative to the deepest
directory that holds all the images of the reconstruction. Its file name is the
image's stem with `.png`. In a directory where two images have the same stem,
compared without regard to letter case, every picture keeps the image's
extension before `.png`.

Two images whose names differ only in letter case have one picture path on a
file system that does not tell letter case apart. The first is drawn and the
second is reported as failed.

#### The output directory is new or empty

`<DIR>` must not exist yet or must hold nothing. Any other is refused before
anything is written, by the check that `sfm undistort` uses
([undistort-command.md](../image-processing/undistort-command.md#the-output-directory-is-new-or-empty)),
so no photograph or other file is replaced, by whatever path the directory is
reached. The pictures have the photographs' own names, so a directory of PNG
photographs would otherwise lose them.

The pictures of an earlier run are refused too: to compare options, give each
run a directory of its own, and to draw into the same one again, delete it
first. A directory then holds the pictures of one run with one set of options,
and looking through it shows no picture left from another.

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

# Batch all adjacent pairs, once for each set of options
sfm epipolar solve.sfmr --pairs-dir epipolar_viz/
sfm epipolar solve.sfmr --pairs-dir epipolar_viz_rectified/ --rectify

# With sweep matching overlay
sfm epipolar solve.sfmr 3 7 --draw sweep.png --sweep-with-max-features 2000
```
