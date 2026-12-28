# `sfm heatmap` Command

## Overview

Visualizes reconstruction quality metrics as colored overlays on images. Each observed feature
is drawn as a colored circle, with color encoding the metric value.

The feature positions are the keypoints the reconstruction holds inline, so the
`.sift` files are not read, and an `embedded_patches` reconstruction is drawn
like a `sift_files` one. Only a `sift_files` reconstruction without inline
keypoints, loaded from an older file whose `.sift` files could not supply them,
has them read from each image's `.sift` file. A file that is then missing, or is
not
[the one the reconstruction was built from](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only),
is an error that names it, before any overlay is written.

## Command Syntax

```bash
sfm heatmap <RECONSTRUCTION.sfmr> --output <DIR> [OPTIONS...]
```

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--output / -o` | path | required | Output directory for heatmap images: new, empty or already [marked](../../workspace/workspace.md#directories-a-search-leaves-out) as holding no photographs, and marked by the command |
| `--metric` | `reproj` \| `tracks` \| `angle` \| `all` | `all` | Metric to visualize |
| `--colormap` | `viridis` \| `plasma` \| `jet` \| `coolwarm` \| `error` \| `tracks` | auto | Colormap (default depends on metric) |
| `--radius` | int | 5 | Radius of feature circles (pixels) |
| `--alpha` | float | 0.7 | Opacity of overlay (0.0–1.0) |

## Metrics

| Metric | Description | Default Colormap |
|--------|-------------|-----------------|
| `reproj` | Reprojection error in pixels | `error` |
| `tracks` | Track length (number of observations) | `tracks` |
| `angle` | Triangulation angle in degrees: the widest angle between two of the point's viewing rays, the track table's `max_ray_angle_deg` column ([track-table.md](../../core/analysis/track-table.md)); `0` for a point at infinity, which every camera sees along the same ray | `viridis` |
| `all` | Generate all three metrics | per-metric defaults |

Each output image includes a colorbar legend showing the value range.

## Output

Images are saved with the metric inserted *before* any trailing number in the
image stem — `{prefix}_{metric}{trailing_number}.png` (e.g., `image_001` with
metric `reproj` becomes `image_reproj_001.png`; a stem with no trailing number
just gets `_{metric}` appended). When `--metric all` is used, three images are
generated per input image.

The stem is the image's full relative path without its extension, with `/`
replaced by `__`, so per-sensor rig frames that share a basename (e.g.
`fisheye_left/frame_05` and `fisheye_right/frame_05`) have different names.

### When two images would share a file

Some images would still get one file name: `p/a.jpg`, `p/a.png` and `p__a.jpg`
all give `p__a_tracks.png`, and `f_1.jpg` and `f__1.jpg` both give
`f_tracks_1.png`. When any two images of the reconstruction would, compared
without regard to letter case, every heatmap of the run is written in the layout
of the pictures of `sfm epipolar --pairs-dir`
([Names of the pictures](epipolar-command.md#names-of-the-pictures)) instead:
in its image's directory relative to the deepest directory that holds all the
images, with the metric inserted into the image's own stem. In a directory where
two images would still share a name, every heatmap is named by the whole file name
of its image, extension included. Directories whose names differ only in letter
case count as one directory here:

| Image | Heatmap |
|-------|---------|
| `p/a.jpg` | `<DIR>/p/a.jpg_tracks.png` |
| `p/a.png` | `<DIR>/p/a.png_tracks.png` |
| `p__a.jpg` | `<DIR>/p__a_tracks.png` |
| `q/f_1.jpg` | `<DIR>/q/f_tracks_1.png` |

Two images whose names differ only in letter case then have one path on a file
system that does not tell letter case apart. The command stops with an error at
the second one, and leaves the heatmaps written before it.

Both layouts are `flat_picture_paths` in
[`_filenames.py`](../../../src/sfmtool/_filenames.py), which
[`sfm render-patches`](render-patches-command.md#output) uses too.

## Usage Examples

```bash
# Generate all heatmaps
sfm heatmap solve.sfmr -o heatmaps/

# Reprojection error only with custom colormap
sfm heatmap solve.sfmr -o heatmaps/ --metric reproj --colormap plasma

# Larger markers, more transparent
sfm heatmap solve.sfmr -o heatmaps/ --radius 8 --alpha 0.5
```
