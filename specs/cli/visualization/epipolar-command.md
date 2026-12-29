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

`IMAGE1` and `IMAGE2` are image names, file numbers or paths, as
[§ Naming an image](#naming-an-image) says.

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--draw / -d` | path | | Save visualization to this path, replacing a file already there. Its extension names the format; one that is not written is refused first ([Output paths that cannot be written](../README.md#output-paths-that-cannot-be-written)) |
| `--max-features` | int | all | Maximum shared features to visualize |
| `--line-thickness` | int | 1 | Thickness of epipolar lines (pixels) |
| `--feature-size` | int | 3 | Size of feature markers (pixels) |
| `--rectify / --no-rectify` | bool | `false` | Remove lens distortion and rectify the pair ([below](#rectified-pictures); not for fisheye cameras) |
| `--undistort` | flag | | Remove lens distortion and draw straight lines ([below](#undistorted-pictures); mutually exclusive with `--rectify`) |
| `--draw-lines / --no-lines` | bool | `true` | Draw epipolar lines/curves vs. horizontal scanlines |
| `--side-by-side / --separate` | bool | `false` | Single combined image, or two separate files (the second suffixed `_other`, [which must not exist yet](#single-pair)) |
| `--sweep-with-max-features` | int | | Run sort-and-sweep matching ([descriptor-matching.md](../../core/features/descriptor-matching.md)) with this many features. Only for a `sift_files` reconstruction ([below](#where-the-features-come-from)) |
| `--sweep-window-size` | int | 30 | Window size for sweep matching |
| `--pairs-dir` | path | | Process all adjacent pairs, saving to this directory, which must be [new or empty](#the-output-directory-is-new-or-empty) |

## Where the features come from

The features drawn are those of the tracks that both images observe. For an
`embedded_patches` reconstruction, which has no `.sift` files, they are at its
own keypoints (`keypoints_xy`). For a `sift_files` one they are read from the
`.sift` files of its workspace, which must be a version 2 workspace. Points at
infinity are drawn as finite ones are.

A `.sift` file that is missing, or that is not the one the reconstruction was
built from, is an error that names the file, in every mode, before a drawing is
written. The second is found by comparing the file's content hash with the one
the reconstruction records in
[`sift_content_hashes`](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only):
the tracks hold indexes of features, which are other features in another
extraction of the photograph.

`--sweep-with-max-features` matches the descriptors of `.sift` files instead of
using the tracks. With an `embedded_patches` reconstruction it is refused
before anything is written, in both modes below, by an error that names the
feature source. Every other option works with both feature sources.

## Pixel positions

A marker is centred on the pixel that covers its feature: pixel (0, 0) covers
[0, 1) x [0, 1), so a feature at (10.7, 4.2) is marked at column 10, row 4. An
epipolar curve or line is drawn through the pixels that cover it. This holds in
the original, the undistorted and the rectified pictures.

## Photographs of another size

A photograph that is not the size of its camera is an error that gives both
sizes, in every mode, before anything is written for the pair. The features and
the camera describe an image of the camera's size, so they would be drawn in
the wrong places on it.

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

When it has drawn the pair, the command prints the whole image names of the two
images.

#### Naming an image

An image argument is compared with the image names of the reconstruction in this
order, and the first form that matches any image decides. The examples are for a
reconstruction of `images/left/frame_01.jpg` and `images/right/frame_01.jpg`.

| | Form | Example |
|---|------|---------|
| 1 | The whole image name. It always means that image, also when it is the file name or the number of others. | `images/left/frame_01.jpg` |
| 2 | An integer: the file number. No later form is tried for an integer. | `1`, which both images have, so it is an error |
| 3 | A path with a directory in it, relative to the current directory or absolute, that leads to the image's place in the workspace, as tab completion gives it. The photograph itself may be missing. When a file is there that the reconstruction does not hold, that is an error, and no later form is tried. | `left/frame_01.jpg` or `./left/frame_01.jpg`, typed in `images/` |
| 4 | The end of an image name, down to the file name alone. Not tried for a path with a `.` or `..` in it, which only means a place on disk. | `right/frame_01.jpg` |
| 5 | A path that leads out of the workspace and ends with a whole image name that has a directory, such as a path from before the workspace was moved. The longest such name is taken. | `D:/old/place/images/right/frame_01.jpg` |

When the form that decides matches several images, the command stops with an
error that lists them, and draws nothing. So `frame_01.jpg` is an error here,
also when typed in `images/left/`: a file name with no directory is never read as
a path, and `./frame_01.jpg` is. An argument that matches no image is an error
that lists the images with the most similar file names.

Forms 4 and 5 compare whole path components, so a directory in the argument is
never ignored: `up/frame_01.jpg` matches neither image, and the error suggests
both. An image at the root of the workspace has no directory in its name that
form 5 could compare, so a path from elsewhere does not match it.

A `\` is read as `/`. Letter case counts, except in form 3 on Windows.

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

A pair that cannot be drawn, such as one with no shared features, with a
[`.sift` file](#where-the-features-come-from) that is missing or not the
reconstruction's, with a
[photograph of another size](#photographs-of-another-size) or, with `--rectify`,
with [one camera centre](#images-with-one-camera-centre) or
[no rectified view](#rectified-pictures), is reported on
stderr with its error, and the other pairs are still drawn. So with a photograph
of another size, its own picture and those of the images drawn with it as their
neighbour are missing. The command ends with how many images it drew, and exits
with status 1 when any pair failed.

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
extension before `.png`. Directories whose names differ only in letter case
count as one directory here.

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

The command [marks the directory](../../workspace/workspace.md#directories-a-search-leaves-out)
as holding no photographs, so a search of the workspace takes none of the
pictures for an image.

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

`--rectify` works for every perspective model, COLMAP's and `SFMTOOL_PINHOLE`,
as [§ Rectified pictures](#rectified-pictures) says. It is refused for a pair
with a fisheye camera, which no homography rectifies.
`--undistort` works for every model but a panorama. For fisheye it discards the
wide-FOV periphery, so the default (curves on the original images) is preferred
for those cameras. A full panorama
(`EQUIRECTANGULAR`) has the default only: `--rectify`, `--undistort` and
sort-and-sweep matching are refused for a pair with one, before anything is
drawn, since each needs a perspective image.

### Undistorted pictures

`--undistort` warps each photograph to a pinhole camera of the same size,
resampling bilinearly, and draws the features and the straight epipolar lines
of the fundamental matrix of the two pinhole cameras.

| Camera | Pinhole of the picture |
|--------|------------------------|
| perspective (`PINHOLE`, `SIMPLE_RADIAL`, `OPENCV`, `SFMTOOL_PINHOLE`, …) | `CameraIntrinsics.best_fit_inside_pinhole`, the widest with no black border, as [`sfm undistort --fit inside`](../image-processing/undistort-command.md#cameras) uses |
| fisheye (`OPENCV_FISHEYE`, `SFMTOOL_FISHEYE`, …) | the camera's own focal lengths and principal point, so the middle of the picture keeps its scale |

`sfm undistort` refuses a fisheye camera, because the pinhole that holds a
view of 180° or more does not exist. Here the part of the photograph outside
the picture is left out instead.

The photograph and its features are read through the image's own intrinsics,
its camera's with the
[intrinsic adjustment](../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional)
of the image applied, and the pinhole is fitted to the camera without it. So
the adjustment is removed with the distortion, and an image with an offset
principal point can have a black strip along one side.

A shared feature is drawn when it lies inside both pictures. The command prints
how many do not, `--max-features` chooses from those that do, and a pair with
none is an error. With `--sweep-with-max-features`, the features that lie
inside the pictures are matched at their undistorted positions, through the
pinhole cameras.

### Rectified pictures

`--rectify` starts from the [undistorted pictures](#undistorted-pictures) of the
two images and their features there, so the image's own intrinsics, the features
left out and the pair with none left are as that section says, also with
`--sweep-with-max-features`. It then turns both pinhole cameras, by the
rotations of `cv2.stereoRectify`, until the baseline is parallel to both
picture planes and along their rows, or along their columns when that is
nearer, and draws both pictures through one new pinhole camera. With the
baseline along the rows, two matching features are on one row, and the line
drawn is the row halfway between the two.

Each rectified picture has the width and height of the camera, or, when the two
differ, the larger of the widths and the larger of the heights. The focal length of the new camera is the longest that
keeps both whole undistorted pictures in view, and the rest is black.

Some pairs of perspective images have no such view, and the command refuses
them with an error, before anything is written for the pair:

- A part of a picture is 90° or more from the axis of the turned camera, where
  no pinhole camera sees it. This is so when one camera is ahead of the other,
  with the epipole inside a picture, and when the two are turned far apart.
- The middle of a picture would be drawn at less than a tenth of its size,
  because a corner that is nearly 90° from the axis takes up the rest, or
  because the other picture covers a much wider view.

A walk forward gives many such pairs: with the ground truth of
`seattle_backyard`, 110 of the 114 pairs that are at most five images apart and
share a point are refused.

### Images with one camera centre

Two images with the same camera centre, such as tiles of one panorama, have no
baseline and so no epipolar lines. `--undistort` draws only their features.
`--rectify` turns both images so that the baseline is horizontal, so it refuses
the pair with an error that says it has none.

Poses give such centres a distance of rounding error rather than 0, and a
reconstruction can be in any unit. So for these two options the centres count
as one when their distance is at most 10⁻⁹ of the median distance from the two
images to the finite points they observe, plus 100 times the `float64` rounding
error of the larger centre's distance from the origin, which matters where a
geographic frame gives large coordinates. When the images observe no finite
point, 1 unit takes the place of the median distance. The default mode leaves
out the curves of a pair whose centres are less than 10⁻⁹ units apart
([epipolar-curves.md](../../core/camera/epipolar-curves.md)).

## Usage Examples

```bash
# Visualize epipolar geometry between two images
sfm epipolar solve.sfmr 3 7 --draw epipolar_3_7.png

# Rectified side-by-side view
sfm epipolar solve.sfmr image_003.jpg image_007.jpg --draw rect.png --rectify --side-by-side

# Straight epipolar lines on images without lens distortion
sfm epipolar solve.sfmr 3 7 --draw undistorted.png --undistort --side-by-side

# Batch all adjacent pairs, once for each set of options
sfm epipolar solve.sfmr --pairs-dir epipolar_viz/
sfm epipolar solve.sfmr --pairs-dir epipolar_viz_rectified/ --rectify

# With sweep matching overlay
sfm epipolar solve.sfmr 3 7 --draw sweep.png --sweep-with-max-features 2000
```
