# `sfm pano2rig` Command

## Overview

Converts equirectangular (360°) panorama images into a 6-face cubemap rig suitable for SfM
processing. Each panorama produces 6 perspective images (front, right, back, left, top,
bottom) with 90° field of view, plus a `.camrig` camera rig file.

NOTE: This command hasn't been validated across a variety of datasets. For real 360
captures from a dual-fisheye rig, it's likely better to reconstruct from the actual
fisheye images with the dual rig and a known distance between them.

## Command Syntax

```bash
sfm pano2rig <INPUT_DIR> --output <OUTPUT_DIR> [OPTIONS...]
```

The panoramas are the photographs directly in `INPUT_DIR`
([workspace.md § Which files are photographs](../../workspace/workspace.md#which-files-are-photographs)).
The command prints how many
[drawings](../image-feature/sift-command.md#drawings) of `sfm sift --draw` it
left out of them.

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--output / -o` | path | required | Output directory (must be inside a workspace) |
| `--face-size` | int | pano_width / 4 | Face image size in pixels |
| `--jpeg-quality` | int | 95 | JPEG quality for output (1–100) |

## Output Structure

Each face gets its own subdirectory, and the faces of one panorama share a frame
index — the panorama's position in the
[image name order](../../formats/archive-io-crate.md#image-name-order) of the
file names, so `pano_10000.jpg` follows `pano_9999.jpg` — so they pair up into
rig frames:

```
output_dir/
  front/frame_000000.jpg
  right/frame_000000.jpg
  back/frame_000000.jpg
  left/frame_000000.jpg
  top/frame_000000.jpg
  bottom/frame_000000.jpg
  front/frame_000001.jpg
  ...
  cubemap.camrig
```

The faces are JPEGs at `--jpeg-quality`, 8 bits per channel, written by
`write_image_rgb`
([reading-and-writing-images.md](../../core/camera/reading-and-writing-images.md)).

`cubemap.camrig` is a six-sensor `cubemap` rig written into `output_dir` — the rig
root. All six faces share one square 90°-FOV `PINHOLE` camera and one optical centre,
so every `sensor_from_rig` translation is zero and only the rotation varies per face;
sensor 0 (`front`) sits at the identity pose. Each sensor's image pattern is
`<face>/frame_%06d.jpg`. `sfm solve` auto-discovers the `.camrig` and runs rig-aware
SfM; see [`solve-command.md`](../reconstruction/solve-command.md) and
[`../../formats/camrig-file-format.md`](../../formats/camrig-file-format.md).

Sensor frames follow the canonical `.camrig`/`.sfmr` camera convention —
each face looks down its local **−Z** with **+X right, +Y up** (see the
"Coordinate and quaternion conventions" section of
[`camrig-file-format.md`](../../formats/camrig-file-format.md)). With sensor 0
at the identity, the `front` face looks along the rig's −Z axis and the
panorama's up direction is the rig's +Y; `right`/`back`/`left` rotate
about the rig's up axis and `top`/`bottom` about the rig's X axis. The
extracted face images themselves are pinhole renders of the equirectangular
panorama with pano-up as image up.

## Constraints

The output directory must be inside an initialized workspace (`sfm ws init`).

### No file is replaced

The output directory is often a workspace root, so it may hold other files.
Each of the six face directories must be missing or empty, though, and there
must be no `cubemap.camrig`. Otherwise the command stops before anything is
written and lists everything in the way, by `require_no_rig_output` in
[`_output_directory.py`](../../../src/sfmtool/_output_directory.py), which
`sfm insv2rig` calls too:

```
Error: The output directory C:\ws already holds front/ (with frame_000000.jpg and 2 more). Nothing was written. sfm pano2rig replaces no file: it writes cubemap.camrig only where there is none, and images only to new or empty directories. Give another directory with -o or, if what is listed is the output of an earlier or interrupted run and holds nothing you need, delete it first.
```

So panoramas that are themselves in `<OUTPUT_DIR>/front/`, and the faces of
another capture, are kept. The faces written before a failure, such as a
panorama that cannot be read, or before Ctrl+C are left, and the next run into
the same directory is refused until the directories its message lists are
deleted.

## Usage Examples

```bash
# Convert panoramas with default face size
sfm pano2rig ./panoramas --output ./faces

# Custom face size and quality
sfm pano2rig ./panoramas --output ./faces --face-size 1024 --jpeg-quality 90
```
