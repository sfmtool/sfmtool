# `sfm densify` Command

## Overview

Densifies a 3D point cloud by finding new feature correspondences via sweep matching between
covisible image pairs. Optionally discovers additional pairs through frustum intersection
analysis.

NOTE: This command is experimental: it can create many false matches, and the default settings
are not well tuned. A possible future direction is folding it into `sfm xform` so densification
can be pipelined with point filtering and bundle adjustment.

## Command Syntax

```bash
sfm densify <INPUT.sfmr> <OUTPUT.sfmr> [OPTIONS...]
```

## Options

### Matching

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--max-features` | int | all | Maximum features per image (uses largest features) |
| `--sweep-window-size` | int | 30 | Window size for sort-and-sweep matching |
| `--distance-threshold` | float | | Maximum descriptor distance for matches |

### Pair Selection

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--close-pair-threshold` | int | 4 | Max image distance for "close" pairs |
| `--max-close-pairs` | int | | Maximum close pairs to keep |
| `--max-distant-pairs` | int | 5000 | Maximum distant pairs to keep |
| `--distant-pair-search-multiplier` | int | 3 | Search multiplier for distant pair candidates |
| `--frustum` | flag | | Find frustum intersection pairs (slower, finds pairs without shared points) |

### Bundle Adjustment

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--ba-release-focal` | flag | | Release the focal length |
| `--ba-release-principal-point` | flag | | Release the principal point |
| `--ba-release-distortion` | flag | | Release the distortion parameters |

### Point Filtering

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--filter-max-reproj-error` | float | 4.0 | Max reprojection error (pixels) |
| `--filter-min-track-length` | int | 3 | Minimum observations per point |
| `--filter-min-tri-angle` | float | 1.5 | Minimum triangulation angle (degrees) |
| `--filter-isolated-median-ratio` | float | 2.0 | Isolated point filter ratio (0 = disable) |

### Geometric Filtering

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--enable-geometric-filtering` | flag | | Enable motion-invariant geometric filtering |
| `--geometric-size-ratio-max` | float | 1.25 | Max feature size ratio |
| `--geometric-angle-diff-max` | float | 15.0 | Max feature angle difference (degrees) |

## Process

1. **Prune image pairs** — Select covisibility pairs (images already sharing 3D points).
   With `--frustum`, also find pairs whose camera frustums intersect but share no points.
2. **Match pairs** — Run sort-and-sweep matching on each pair to find new correspondences
   ([descriptor-matching.md](../../core/features/descriptor-matching.md)).
3. **Triangulate** — Triangulate new tracks from matched features.

The features come from the `.sift` files the reconstruction records. One that is
missing, or is not
[the one the reconstruction was built from](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only),
is an error that names it, before step 1.
4. **Bundle adjust** — Refine the combined reconstruction.
5. **Filter** — Remove points failing reprojection error, track length, triangulation angle,
   or isolation criteria.
6. **Align** — Align the result back to the original coordinate frame, from the
   two reconstructions' camera poses. When those poses fit a scale that is zero or
   negative, the camera-pose fit refuses it, and `sfm densify` stops with that
   reason as a one-line error rather than writing a mirrored result.

Step 2 matches each image through its own intrinsics. Steps 3 to 5 run through
pycolmap, which has no per-image intrinsics: the reconstruction would reach it as
one camera per image of each camera with an adjusted image
([to-colmap-bin-command.md](../colmap-interop/to-colmap-bin-command.md#cameras)),
and its bundle adjustment would refine each such camera, distortion included, from
one image's observations. So a reconstruction with a non-zero per-image intrinsic
adjustment
([sfmr-file-format.md](../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional))
is refused before any work, with an error naming a camera that has one and the
parts its images adjust: `focal`, `principal_point`, `radial_bspline` or
`rolling_shutter`. A radial correction or rolling-shutter rates sit on an
`SFMTOOL_PINHOLE` camera, which pycolmap does not know either.

### Edges

The result is built from the reconstruction pycolmap returns, which holds no
[edges](../../formats/sfmr-file-format.md#edges-annotationsedge), so the
output stores none. The output's photographs are the input's, but its images
are listed in the image name order
([sort-images.md](../../core/reconstruction/sort-images.md)), which the
input's need not be in: a reconstruction that had images added, or one with
rig frames, lists them in another order. So a vertex's image index does not
always name the same image in the output, and the command does not copy the
edges over. When the input stores any, the command says so before
`Densification complete!`:

```
Note: `sfm densify` does not carry edges over, so the output leaves out the 3 edges stored in the input.
```

When no pair is found to match, the command returns its input unchanged,
edges included, and prints no such line.

## Usage Examples

```bash
# Basic densification
sfm densify solve_001.sfmr densified.sfmr

# With frustum pairs and geometric filtering
sfm densify solve_001.sfmr densified.sfmr --frustum --enable-geometric-filtering

# Conservative settings
sfm densify solve_001.sfmr densified.sfmr \
  --filter-max-reproj-error 2.0 \
  --filter-min-track-length 4 \
  --filter-min-tri-angle 3.0

# Limit features for speed
sfm densify solve_001.sfmr densified.sfmr --max-features 4096 --sweep-window-size 50
```
