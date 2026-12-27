# `sfm insv2rig` Command

## Overview

Extracts dual-fisheye frames from Insta360 `.insv` video files. Each video frame produces
two fisheye images (one per lens) plus a `.camrig` camera rig file describing the
Insta360 X5 camera geometry.

The distance between the two sensors in the rig was determined by capturing a ruler with
an Insta360 X5 from nearby, and tweaking so the reconstruction scale was approximately
correct in meters. This means if part of your capture is close enough to subjects that
some parallax is comparable to the inter-camera distance, there's a chance to
get a reconstruction scaled for meters.

## Command Syntax

```bash
sfm insv2rig <INPUT_FILE> --output <OUTPUT_DIR>
```

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--output / -o` | path | required | Output directory (must be inside a workspace) |

## Rig Geometry

The Insta360 X5 rig is modeled as dual back-to-back fisheye cameras, with
sensor poses in the canonical `.camrig`/`.sfmr` camera convention — each
sensor looks down its local **−Z** with **+X right, +Y up** (see the
"Coordinate and quaternion conventions" section of
[`../../formats/camrig-file-format.md`](../../formats/camrig-file-format.md)):

- **Left lens** (sensor 0): identity rotation — it looks along the rig's
  −Z axis and defines the rig frame.
- **Right lens**: rotated 180° around the Y axis. This rotation reads the
  same in the canonical and COLMAP conventions — conjugation with the
  camera-frame flip leaves it unchanged (`S · Ry(180°) · S = Ry(180°)`).
- **Baseline**: 30.7 mm between optical centers along the optical axis.
  The right lens sits *behind* the left one, at rig-frame `+Z` (forward is
  −Z), giving a `sensor_from_rig` translation of `[0, 0, +0.0307]` m —
  the sign is opposite the COLMAP-convention value `[0, 0, −0.0307]` used
  before the canonical convention (the translation, unlike the rotation,
  flips sign under the convention conjugation).

## Process

1. Probes the `.insv` file with `ffprobe` to detect stream layout (dual-stream or
   side-by-side). Some `ffprobe` builds now and then print a description that is
   cut short, so `ffprobe` is run again when its output does not parse, up to
   three times in all
2. Extracts frames with `ffmpeg`, named `frame_%06d.jpg`. A dual-stream file's
   go straight to `fisheye_left/` and `fisheye_right/`, one stream to each
3. For a side-by-side file, extracts the whole frames to a temporary directory
   first, then splits each into left and right fisheye images, under
   `fisheye_left/` and `fisheye_right/`, each written by `write_image_rgb` as a
   JPEG at quality 95
   ([reading-and-writing-images.md](../../core/camera/reading-and-writing-images.md))
4. Writes a `.camrig` camera rig file

## Output

The fisheye images are written to `<OUTPUT_DIR>/fisheye_left/` and
`<OUTPUT_DIR>/fisheye_right/`. A `.camrig` file named after the input video
(`<INPUT_STEM>.camrig`) is written to `<OUTPUT_DIR>` — the rig root — describing
a two-sensor `fisheye_360` rig: both sensors share the calibrated Insta360 X5
`OPENCV_FISHEYE` camera, sensor 0 (`fisheye_left`) sits at the identity
`sensor_from_rig` pose and sensor 1 (`fisheye_right`) is rotated 180° about Y
with the calibrated baseline. The sensor image patterns are
`fisheye_left/frame_%06d.jpg` and `fisheye_right/frame_%06d.jpg`.

`sfm solve` auto-discovers the `.camrig` and runs rig-aware SfM; see
[`solve-command.md`](../reconstruction/solve-command.md) and
[`../../formats/camrig-file-format.md`](../../formats/camrig-file-format.md).

## Constraints

- Requires `ffmpeg` and `ffprobe` in PATH
- Output directory must be inside an initialized workspace

### No file is replaced

The output directory may hold other files, but `fisheye_left/` and
`fisheye_right/` must each be missing or empty, and there must be no
`<INPUT_STEM>.camrig`. Otherwise the command stops before anything is written
and lists everything in the way, with the message
[`sfm pano2rig`](pano2rig-command.md#no-file-is-replaced) gives. A second video
therefore needs an output directory of its own.

The temporary directory of a side-by-side file is made for the run by
`tempfile.mkdtemp`, inside the output directory as `_insv2rig_frames_*`, since
the whole frames can need as much space as the output. It is deleted at the
end, after a failure and after Ctrl+C, which also ends `ffmpeg` first. Only a
process that is killed leaves it, and no later run reads or deletes it.

The fisheye images written before a failure or Ctrl+C are left. The next run
into the same directory is refused until the directories its message lists are
deleted.

## Usage Examples

```bash
# Extract frames from Insta360 video
sfm insv2rig recording.insv --output ./fisheye_frames
```
