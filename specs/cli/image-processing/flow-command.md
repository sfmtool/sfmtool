# `sfm flow` Command

The `sfm flow` command checks flow-based matching on one pair of images.
Flow-based matching finds SIFT keypoint correspondences between the images of an
ordered sequence, such as the frames of a video: it computes dense optical flow,
the motion of every pixel from one image to the other, moves one image's
keypoints along that flow, and pairs each moved keypoint with a nearby keypoint
of the other image whose descriptor is close enough
([flow-based-matching.md](../../core/features/flow-based-matching.md)). This
command computes the flow from the first image to the second, moves the first
image's SIFT keypoints along it, and reports how many land near a keypoint of
the second image. It can also draw the result, and compare it with the
correspondences a reconstruction holds for the same pair.

## Overview

The flow is DIS optical flow ([optical-flow.md](../../core/features/optical-flow.md))
from IMAGE1 to IMAGE2, computed on the grayscale images. Each IMAGE1 keypoint is
moved along the flow to its *advected position*. An advected position that lies
inside IMAGE2 and within `--tolerance` pixels of an IMAGE2 keypoint is a *hit*,
paired with the nearest IMAGE2 keypoint. The command prints:

- the flow magnitude (mean, max, median) and histograms of its horizontal and
  vertical components;
- the keypoint count of each image and the number of hits, with a histogram of
  hit distances;
- the L2 descriptor distance of each hit pair, and the hits whose distance is at
  most `--descriptor-threshold`, with their own histograms;
- with `--reconstruction`, the comparison counts described under
  "Comparison mode" below.

A hit is the nearest keypoint and nothing more: unlike the flow-based matcher,
the command does not choose among nearby keypoints by descriptor, and the
descriptor threshold filters only the printed statistics. Its default of 100 is
lower than the matcher's 250
([flow-based-matching.md](../../core/features/flow-based-matching.md) explains
the choice of 250).

### Prerequisites

- **Both images in one workspace.** With `--reconstruction` it is the
  reconstruction's workspace. Without it, each image is in the nearest workspace
  above it ([workspace.md](../../workspace/workspace.md#workspace-discovery)),
  so an image of a [nested
  workspace](../../workspace/workspace.md#directories-a-search-leaves-out) and one of the
  workspace around it are in different ones. An image in a folder of the
  workspace that is a link to storage elsewhere is in the workspace. Without
  `--reconstruction`, the links of a path are followed only when the path as
  typed is in no workspace, so an image reached through a link from one
  workspace into another is in the first. The workspace may itself be reached
  through a link or another drive letter. An image in no workspace, images in
  different workspaces, and with `--reconstruction` an image outside the
  reconstruction's workspace are each an error that names the image and exits
  with status 1.
- **A `.sift` file for each image**, as written by
  [`sfm sift --extract`](../image-feature/sift-command.md). It is looked up below
  the image's own directory
  ([workspace.md](../../workspace/workspace.md#feature-storage-convention)), in the
  `feature_prefix_dir` of the workspace, or with `--reconstruction` in the one the
  reconstruction records, whose features its tracks index. A missing file is an
  error that names the path looked for, and so, with `--reconstruction`, is a
  file whose content hash is not the one the reconstruction records in
  [`sift_content_hashes`](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only).
- **A `sift_files` reconstruction** for `--reconstruction`. The tracks of an
  `embedded_patches` one refer to no `.sift` features, so it is refused, with
  status 2 and an error that names the feature source, before the images or any
  `.sift` file is read.
- **Images of identical dimensions.** The flow is computed only between images
  of the same width and height; otherwise the command fails with
  `img_a and img_b must have the same shape`.

The first two are checked before a photograph is read or anything is written.

## Command Syntax

```bash
sfm flow <IMAGE1> <IMAGE2> [OPTIONS...]
```

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--draw / -d` | path | | Save visualization (omit for statistics only). Writes derived files next to the path: `<stem>_flow<ext>` for the flow field, plus `<stem>_A<ext>` and `<stem>_B<ext>` for the annotated images, or the path itself with `--side-by-side`. Missing directories are made |
| `--preset` | `fast` \| `default` \| `high_quality` | `default` | Flow quality preset |
| `--reconstruction / -r` | path | | `sift_files` `.sfmr` file to compare against; any other extension, and an `embedded_patches` one, is a usage error |
| `--max-features` | int ≥ 1 | all | Maximum number of hits or correspondences drawn. Affects the drawing only; the printed statistics always cover every keypoint. See the drawing modes for how it is applied |
| `--tolerance` | float ≥ 0.1 | 3.0 | Pixel distance within which an advected position counts as landing on an IMAGE2 keypoint, and within which a reconstruction correspondence counts as agreeing with the flow |
| `--descriptor-threshold` | float ≥ 0 | 100.0 | L2 descriptor distance at or below which a hit is counted as descriptor-filtered. Changes the printed statistics only, never which hits are drawn |
| `--feature-size` | int ≥ 1 | 4 | Feature marker radius (pixels) |
| `--line-thickness` | int ≥ 1 | 1 | Line thickness (pixels) |
| `--side-by-side / --separate` | bool | `false` | Single combined image or two separate files |

Out-of-range values are rejected by the option parser before any work is done.
So is a `--draw` path when one of the images it writes cannot be written there,
or when its extension names no image format that is written
([Output paths that cannot be written](../README.md#output-paths-that-cannot-be-written)).
An empty `--draw` value draws nothing.

## Visualization

With `--draw`, every mode writes `<stem>_flow<ext>`: the flow field as a colour
image of IMAGE1's size. Hue encodes the flow direction (an HSV hue wheel over
the flow angle) and saturation the magnitude, normalized to the field's 99th
percentile magnitude; brightness is always full, so zero flow is white. A
legend in the top-left corner shows the colours of right, left, down and up.

The annotated pair is drawn on IMAGE1 and IMAGE2 as two files, `<stem>_A<ext>`
and `<stem>_B<ext>`, or with `--side-by-side` as one image at the `--draw` path,
IMAGE1 on the left and IMAGE2 on the right. Since both images have the same
dimensions, the side-by-side image is twice the width of one image.

### Flow only (no `--reconstruction`)

Draws only the hits, each in its own colour from a categorical palette (the
colour tells one hit from another; it does not encode the flow). On IMAGE1 each
hit's keypoint is a filled dot. On IMAGE2 each hit has a filled dot at the
advected position, a ring at the IMAGE2 keypoint it landed near, and a line
between them. IMAGE1 keypoints that are not hits are not drawn. `--max-features
N` keeps the first N hits, in IMAGE1 keypoint order.

### Comparison mode (`--reconstruction`)

The reconstruction's correspondences for the pair are the feature pairs, one per
3D point, that observe the same point in both images. The command compares them
with the flow:

- **Green** — Agreement: the reconstruction correspondence's IMAGE1 feature
  advects to within `--tolerance` of its IMAGE2 feature
- **Red** — Reconstruction only: the correspondence's IMAGE1 feature advects
  farther than `--tolerance` from its IMAGE2 feature
- **Yellow** — Flow only: a hit whose feature pair is not a reconstruction
  correspondence

`--max-features N` shrinks the three categories in proportion to their sizes,
rounding each down but keeping at least one of any non-empty category, so up to
N + 2 markers can be drawn.

Each image is found in the reconstruction by its path relative to the
reconstruction's workspace, so on a rig `fisheye_left/frame_01.jpg` and
`fisheye_right/frame_01.jpg` are told apart. On Windows the letter case of the
path does not matter. An image outside the workspace is an error, even when its
file name is that of an image of the reconstruction, and so is an image inside
the workspace that the reconstruction does not contain. An image of the
reconstruction that is in a workspace nested in the reconstruction's is compared
like any other.

## Usage Examples

```bash
# Compute flow statistics between two images
sfm flow image_001.jpg image_002.jpg

# Visualize flow
sfm flow image_001.jpg image_002.jpg --draw flow.png --preset high_quality

# Compare flow against reconstruction
sfm flow image_001.jpg image_002.jpg --draw compare.png -r solve.sfmr
```

> Adjacent-pairs batch mode is not supported by `sfm flow`. Use `sfm epipolar
> --pairs-dir` for batched per-image visualizations, or wrap `sfm flow` in a
> shell loop for batch flow.
