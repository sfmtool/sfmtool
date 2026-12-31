# `sfm xform` Command Design

## Overview

The `sfm xform` command provides a unified interface for applying transformations and
filters to SfM reconstructions. Multiple operations can be chained in a single pass,
applied sequentially in the order specified on the command line.

Densification is a separate, experimental command today (`sfm densify`); folding it into
`xform` so it can be pipelined with filtering and bundle adjustment is a possible future
direction (see [densify-command.md](../densify-command.md)).

## Command Syntax

```bash
sfm xform <input.sfmr> [<output.sfmr>] [OPTIONS...]
```

If `<output.sfmr>` is omitted, the result is written next to the input as
`<stem>-transformed.sfmr`. If that name is already taken, a numeric suffix is
appended starting at 2 (`<stem>-transformed-2.sfmr`, `-3`, ...).

### Order Matters

Transformations are applied sequentially. The output of each becomes the input to the next.

```bash
# Rotate, then translate
sfm xform in.sfmr out.sfmr --rotate 0,1,0,+25deg --translate 3,5,-2

# Translate, then rotate (different result!)
sfm xform in.sfmr out.sfmr --translate 3,5,-2 --rotate 0,1,0,+25deg
```

### Photographs

The steps that read photographs through pyramids (`--refine-normals`,
`--refine-keypoints`, `--localize-keypoints`, `--fill-surface-gaps`,
`--expand-track-views`, `--add-patch-bitmaps`, `--drop-patch-surfaces`, `--calibrate-colour-model` and
`--clear-inconsistent-colour`) read
them with
`ImagePyramidSet.read(recon, cache=…)`
([patch-cloud.md](../../../core/patch/patch-cloud.md#cameraviews)), or, for the
steps that run an op, with `sfmtool.ops.run(…, cache=…)`
([ops.md](../../../ops.md#the-surfaces)), the
photographs `workspace_dir / image_name` of the reconstruction as it stands at
that step, through one
[workspace cache](../../../core/workspace/workspace-cache.md) that `apply_transforms`
([_apply.py](../../../../src/sfmtool/xform/_apply.py)) makes with the default
budgets for the run, when the first step needs it. Every step that runs an op is passed
the `WorkspaceCache`, whether or not its op reads photographs (`takes_workspace_cache`),
and every other step that reads them its `PhotographCache` (`reads_photographs`); both
take `apply(recon, cache=None)`. The steps so share an open SIFT index too. They read the
photographs as the viewer reads them: the set holds no pixel, and the cache
keeps the photographs' tiles under its budget, so a photograph one step read
is there for the next while the budget holds it, and an in-core photograph
whose tiles were evicted is decoded again. A photograph out of core, one
in a workspace with a side over 1536 px and no side of 1 px, is read from its mipmap, made once,
by the first step that reads it, when it is missing or stale ([mipmaps.md](../../../core/camera/mipmaps.md)). In core the pixels are
those of `sfmtool.fileio.read_image_rgb`, so the steps write the file they
wrote when they read whole arrays, byte for byte. A missing photograph is a
`FileNotFoundError`, and a photograph not its camera's size a `ValueError`.
`--add-thumbnails`, which reads a photograph only for an image with no
verified `.sift` thumbnail, decodes it whole with `read_image_rgb` outside the
cache, since a thumbnail written to a file comes from the full-resolution
photograph however the workspace stores its mipmaps.

After the steps, a run whose steps asked the cache for a photograph, by the cache's own
counts, prints the cache's whole decodes,
mipmaps made and budget, and, when it decoded photographs whole more
times than there are of them, the line saying so, both as
[`sfm cluster-patches`](../../image-feature/cluster-patches-command.md#process)
prints them:

```
Transformation complete!
  Photographs: 17 whole decodes, 0 mipmaps made, cache budget 15.9 GiB
```

### Option Values

An option that takes a value accepts it either as the next argument or joined
with `=`, and the two spellings give the same step:

```bash
--translate 3,5,-2
--translate=3,5,-2
```

An option with a required value takes the next argument as its value even when
that argument begins with `-`, so `--translate -17.17,-0.42,-0.27` and
`--translate=-17.17,-0.42,-0.27` both translate by the same vector. An option
with an optional value (`--bundle-adjust`, `--refine-normals`, `--minimal`, ...)
takes the next argument only when it does not begin with `-`, so its value is
written joined when there is any doubt, as in `--minimal=wspath=.`. A value-free
option (`--drop-thumbnails`, `--align-to-input`, ...) given `=value` is an error.

The input and output paths may sit anywhere among the options, and `--` ends the
options so that a later argument beginning with `-` is read as a path. An option
the command does not declare is an error; there are no abbreviations.

## Available Operations

### Geometric Transformations

#### `--rotate <axisX>,<axisY>,<axisZ>,<angle>`

Rotates all 3D points and camera poses about the origin. Axis is normalized internally.
Angle requires a unit suffix: `deg`/`degrees` or `rad`/`radians`.

```bash
--rotate 0,1,0,90deg
--rotate 1,1,0,45deg
--rotate 0,0,1,1.5708rad
```

#### `--translate <X>,<Y>,<Z>`

Translates all 3D points and camera centers. Camera orientations unchanged.

```bash
--translate 3,5,-2
```

#### `--scale <S>`

Scales all 3D points and camera positions relative to the origin. Must be positive.

```bash
--scale 2.0
```

### Filtering Operations

#### `--include-range <RANGE_EXPR>` / `--exclude-range <RANGE_EXPR>`

Filters images by file number. Supports single numbers, ranges, and comma-separated
combinations. Also removes 3D points with no remaining observations and remaps indices.
Rig metadata is pruned alongside the images: any rig frame whose images are all removed
is dropped, and partially-kept frames are retained with the surviving sensors.

A stored edge follows the images
([stored-annotations.md](../../../core/reconstruction/stored-annotations.md)):
a vertex in a removed image moves to a kept image that sees the same place, and
is dropped where there is none, and an edge left with fewer than two
vertices is dropped whole. When an image filter moves or drops any, it prints how
many after its line about the points, each part only where its count is not
zero, and nothing otherwise. The dropped vertices include those of the edges
dropped whole:

```
  Edges: 2 of 8 vertices moved to other images, 3 dropped, 1 of 3 edges dropped
```

A stored distance follows them too: an endpoint in a removed image moves to a kept
image that sees the same place, with the stated length and the label unchanged, and
where one has none the distance is dropped whole. This line comes before the edges':

```
  Distances: 2 endpoints moved to other images, 1 of 3 distances dropped
```

The other image filters below do the same.

```bash
--include-range 10-50
--exclude-range "23-25,47"
```

#### `--include-glob <PATTERN>` / `--exclude-glob <PATTERN>`

Filters images by filename pattern, matched against the workspace-relative image name
(e.g. `subdir/fisheye_left/0001.jpg`) using Python's `fnmatch.fnmatch`. Note that
`fnmatch` is *not* shell globbing: `*` matches across `/` boundaries. As with range
filters, points with no remaining observations are removed and rig metadata is pruned;
an error is raised if the filter would keep zero images.

```bash
--include-glob "*fisheye_left*"
--exclude-glob "*/fisheye_right/*"
```

#### `--include-by-distribution <COUNT>[,verbose]`

Keeps a small, strategically-chosen subset of `COUNT` views instead of decimating blindly. A single
greedy loop drives the choice off the reconstructed point cloud: a farthest-point step always heads
to the part of the cloud that is currently worst-covered, and at each such target it adds only the
observers that open up genuinely new viewing angles on it (so covered points end up well
triangulated and the subset solves cleanly on its own). The unit of selection is the rig frame when
rig data is present (both fisheyes of a 360° pair kept together), otherwise the individual image.
Operates on the cloud as given — clean it first if needed (e.g. `--filter-by-reprojection-error`,
`--remove-isolated`) — and typically follow with `--remove-short-tracks 1` to drop stranded
single-observation points.

Append `,verbose` for a per-step trace of the selection loop.

```bash
--include-by-distribution 16
--include-by-distribution 16,verbose
--filter-by-reprojection-error 2.0 --include-by-distribution 16 --remove-short-tracks 1
```

See [select-by-distribution-command.md](select-by-distribution-command.md) for the full
specification — the farthest-point coverage loop, angular thinning of observers, the incremental
algorithm, and parameters.

#### `--select-points <COUNT>[,per_image=N][,min_per_image=M][,order=random|spread][,seed=S]`

Keeps at most `COUNT` points and their observations, taken in a seeded random
order (the default, which favours no point for its error or track) or a spread
order, with an optional cap on each image's observations and a floor (default
20, or the cap where that is lower) that an image left with fewer is topped
up to. The top-up favours long
tracks, so where it takes a large share of a small subset the subset's track
lengths and errors move away from the whole's, and the step warns;
`min_per_image=0` turns it off where the distribution matters. Every image
is kept and nothing moves; a point that lost an observation has its error
scored again.

```bash
--select-points 5000
--select-points 5000,per_image=300,order=spread,seed=1
```

See [select-points-command.md](select-points-command.md) for the keys, the
output and the relation to `--include-by-distribution`.

#### `--prune-covered-observations [footprint_fraction=F][,ratio=R][,min_fine_radius_px=P][,min_observations=N]`

Retires every observation that a finer observation of another point covers in
the same image, and drops the points left with fewer than `min_observations`
(default 2). Nothing moves and nothing is added. It reads each observation's
size off the point's patch frame, so it needs patch frames: run it on an
`embedded_patches` reconstruction or after `--to-embedded-patches`. The
defaults are those of the op `prune_covered_observations`, which the viewer's
edit of the same name shares, and `--op-help prune_covered_observations` prints
them.

```bash
--prune-covered-observations
--to-embedded-patches --prune-covered-observations footprint_fraction=0.333
```

See [prune-covered-observations-command.md](prune-covered-observations-command.md)
for the keys and the output.

#### `--remove-isolated <factor>,<value_spec>`

Removes 3D points whose nearest neighbor distance exceeds `factor * reference_value`.
The reference value is `median` or `<N>percent`/`<N>percentile`.

```bash
--remove-isolated 3.0,median
--remove-isolated 2.0,95percent
```

#### `--remove-short-tracks <size>`

Removes 3D points with track length (observation count) <= size.

```bash
--remove-short-tracks 2
```

#### `--remove-narrow-tracks <angle>`

Removes 3D points whose maximum viewing angle span is less than the threshold.

```bash
--remove-narrow-tracks 5deg
```

#### `--remove-large-features <size>`

Removes 3D points whose largest feature in the track exceeds `size` pixels.
"Feature size" is the average of the two column norms of the feature's affine-shape
matrix (an approximate per-feature radius in source-image pixels, with no rescale to
the reconstructed-image resolution), and the per-track value is the maximum across its
observations.

The feature source determines where the affine shape comes from:

- **`sift_files`** — reads the original `.sift` files associated with the
  reconstruction's workspace (resolved as
  `<workspace_dir>/<image_parent>/<feature_prefix_dir>/<name>.sift`), so the SIFT
  artifacts must still be present where the reconstruction was created. A missing
  file raises `FileNotFoundError`, and one that is not
  [the one the reconstruction was built from](../../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only)
  `ValueError`.
- **`embedded_patches`** — has no external `.sift` companion (and no per-observation
  feature-index column), so each observation's shape is derived by projecting the
  point's stored patch frame into the observing camera
  (`observation_affine_shape` / `max_embedded_feature_size_per_point`) — the same
  size measure the Track View reports. No workspace `.sift` files are needed.

```bash
--remove-large-features 50
```

#### `--filter-by-reprojection-error <threshold>`

Removes 3D points with reprojection error exceeding the threshold (in pixels).
Points at infinity (`w = 0`) are scored too: a point at infinity still projects
its bearing through rotation + intrinsics, so its reprojection error is
well-defined and a high-error point at infinity is removed like any other.

```bash
--filter-by-reprojection-error 2.0
```

#### `--filter-by-zncc-self-similarity-radius <threshold>`

Removes 3D points whose stored patch bitmap pins no 2D position: its
[ZNCC self-similarity radius](../../../core/patch/zncc-self-similarity-radius.md),
how far the bitmap can slide over itself and still match itself as well as a true
match between two views would, is over the threshold. A corner or a busy texture
reads under 1; a straight edge, which slides along itself, and a flat patch read 3.
That is the case the reprojection and agreement gates cannot see: an edge-like
patch slides along the edge while every view keeps agreeing.

The threshold is in **patch-grid px**, from 0 to 3. The radius is read
[the overlap way](../../../core/patch/zncc-self-similarity-radius.md#the-overlap-reading),
as the bench and the member gates read their tiles:
at each shift, only the samples inside the bitmap on both sides, and whose alpha is
above 0 on both sides, are correlated. A point passes when its radius is at or below
the threshold and fails when the radius is `NaN`; a point whose bitmap has no sample
carrying data (a zero row) has no reading and is **kept**. `0` turns
the filter off, and since the radius reads at most 3, a threshold of 3 or more
removes nothing; a negative threshold is an error. `sfm embed-patches` applies the
same bar, by default 2.5, to each point's round-1 bitmap.

This requires a reconstruction *with* per-point patch bitmaps, and reads no source
images. A reconstruction without them is rejected with a message naming
`sfm embed-patches` or `sfm xform --add-patch-bitmaps`.

```bash
--filter-by-zncc-self-similarity-radius 2.5
```

#### `--filter-by-patch-size <multiplier>`

Removes 3D points whose world-space patch size exceeds `multiplier` times the
median patch size across the reconstruction. A patch's characteristic world size
is the geometric mean of its two world half-extents,
`sqrt(|half_extent[0]| * |half_extent[1]|)`, so under the `feature_size` extent
policy it tracks the keypoint's SIFT scale and the largest patches are the
coarsest features. The keep threshold is data-derived per reconstruction —
`size <= multiplier * median(size)` — so it adapts to each cloud's own scale
rather than fixing an absolute world size. `multiplier` must be positive;
a non-positive value is rejected.

This requires an `embedded_patches` reconstruction, since it reads the per-point
patch frames that carry the world half-extents. A `sift_files` reconstruction
(which has no patch frames) is rejected with a message directing the user to
convert first with `sfm embed-patches` or `--to-embedded-patches`.

```bash
--filter-by-patch-size 3.0
```

### Points at Infinity

`--find-points-at-infinity` is *additive*: it appends new points and tracks, so
the point count grows. See
[find-points-at-infinity.md](find-points-at-infinity.md)
for the design.

#### `--find-points-at-infinity <eps_deg>[,<desc_thresh>[,<min_views>[,<sigma_px>]]]`

Discovers points at infinity by clustering keypoint world-space directions
across all images within `eps_deg` on the unit sphere, confirming each cluster
with mutual SIFT descriptor matching, deciding each surviving track with the
point-or-bearing likelihood-ratio test, and appending the tracks it calls
bearings as `w = 0` points. A track whose rays ask for a depth is a finite
point, not a point at infinity, and is left out.
`desc_thresh` is the maximum L2 SIFT descriptor distance (default `200`) and
`min_views` is the minimum number of distinct images a track must span
(default `2`, must be `>= 2`); a tighter `eps_deg` demands more nearly parallel
rays (more "infinite"), and a tighter `desc_thresh` rejects weak matches (raise
it to recover more, lower it to suppress coincidental matches on feature-dense
or self-similar scenes). `sigma_px` is the per-axis pixel noise the test
weights each candidate's rays by; by default it is measured from the
reconstruction's finite points, as `--classify-points-at-infinity` measures
it, and a value given must be finite and positive. `eps_deg` must be finite
and in `(0, 180]` and `desc_thresh` finite and positive; a value out of range
is refused when the step runs, before it reads any `.sift` file. This reads the original
`.sift` files from the reconstruction's workspace, so the SIFT artifacts must
still be present. The operation prints each of its phases as it starts and
the time it took, then the noise level, how many candidate
tracks it found and appended, and how many it dropped and why (a finite
verdict, a bearing behind a camera, too few usable rays).

```bash
--find-points-at-infinity 0.1
--find-points-at-infinity 0.1,200,2
--find-points-at-infinity 0.1,200,2,0.5
```

#### `--classify-points-at-infinity [<sigma_px>]`

Decides every *existing* point with the point-or-bearing likelihood-ratio test
and stores it the way the verdict says: a finite point whose rays ask for no
depth becomes a point at infinity (`w = 0`) at its fitted bearing, and a point
at infinity whose rays ask for one becomes a finite point at the fitted
position. The rays are weighted by `sigma_px`, the per-axis pixel noise, which
defaults to the noise the reconstruction measures from its finite points'
residuals (gross outliers left out). It finds no new points and leaves the
point count unchanged. It prints the noise level and where it came from (with
how many observations were excluded as outliers), how many points it promoted,
demoted and kept, and, when there are any, how many finite points it moved off
a stored position behind or on top of a camera, and how many it left as they
were: a finite point whose bearing is behind a camera, a point at infinity
whose fit gave no usable point, a finite point stored behind or on top of a
camera that neither a usable point nor its bearing describes, and a point with
fewer than two usable rays. While it runs longer than 5 s it prints every 5 s
how many images it has read, or how many observations, points or patches it has
handled, as `    12/85 images (14%)`. A
reconstruction with no observation of a finite point, given no `sigma_px`, is
left unchanged. It reads each observation's pixel, so a `sift_files`
reconstruction without inline keypoints needs its `.sift` files. The rule, and
what happens to normals, errors, patch frames and constraints, is in
[batch-triangulation-api.md](../../../core/reconstruction/batch-triangulation-api.md)
§ "Consumers".

```bash
--classify-points-at-infinity
--classify-points-at-infinity 0.5
```

#### `--max-features <N>`

Caps the per-image keypoint set used by `--find-points-at-infinity` to the `N`
largest features (by scale). Bounds memory and runtime on dense or many-image
solves; the largest-scale features tend to be the most repeatable across the
wide viewpoint changes a distant point is seen under. This is a single global
value (not an ordered transform), shared by every `--find-points-at-infinity`
in the chain. Passing `--max-features` without any `--find-points-at-infinity`
operation is rejected with a `UsageError` rather than silently ignored.

```bash
sfm xform in.sfmr out.sfmr --find-points-at-infinity 0.1,200,2 --max-features 2000
```

### Camera Model

#### `--camera-model <MODEL>[,coeffs=<N>,fit_to=<DEG>,spline_domain=<DEG>,cameras=<I>+<J>...]`

Replaces cameras with cameras of another model, each fitted to the one it
replaces over the angles where that one is trusted. Poses, points, keypoints,
patches and tracks are not changed; the stored errors of the points the switched
cameras' images observe are recomputed. The fit and the switch are specified in
[`../../../core/camera/refit-camera-intrinsics.md`](../../../core/camera/refit-camera-intrinsics.md) and
[`../../../core/reconstruction/switch-camera-model.md`](../../../core/reconstruction/switch-camera-model.md);
the transform calls `SfmrReconstruction.switch_camera_model`
([`xform/_switch_camera_model.py`](../../../../src/sfmtool/xform/_switch_camera_model.py)).

The first comma-separated field is the model, case-insensitive: any COLMAP lens
model in `CAMERA_MODEL_NAMES` (`SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`,
`RADIAL`, `OPENCV`, `OPENCV_FISHEYE`, `SIMPLE_FISHEYE`, `FISHEYE`, ...),
`SFMTOOL_FISHEYE` or `SFMTOOL_PINHOLE`. The two spline models are targets here
and nowhere else: they are still never a `solve` or `match` camera model, which
is why `CAMERA_MODEL_NAMES` leaves them out. `EQUIRECTANGULAR` is refused: it is
a full 360° × 180° panorama, and no lens is one. A camera that is
`EQUIRECTANGULAR` cannot be switched to another model either.
The other fields are `key=value`:

| Key | Default | Meaning |
|-----|---------|---------|
| `coeffs` | the camera's own count when it already has a spline of the target model; `8` otherwise | Spline coefficients, for `SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE` only. |
| `fit_to` | the camera's trusted bound, else its observations' largest incidence angle; the whole spline domain for a spline refitted as its own model | The largest incidence angle, in degrees, the fit samples. A value past the trusted bound is refused. |
| `spline_domain` | the far image corner; the camera's own domain end for a spline refitted as its own model | Where a spline target's domain ends, as an incidence angle in degrees. |
| `cameras` | every camera | Camera indexes to switch, separated by `+`. |

A target that contains the source's model fits to the copied parameters: the
same focal and coefficients, the new terms at zero, so `SIMPLE_RADIAL` to
`RADIAL` gives `k2 = 0`. A switch across radial coordinates (a polynomial fisheye
to a spline, a fisheye to a perspective model below 90°) gives the target's best
fit to the same lens. A perspective target is refused for a camera with
observations at 90° or more, and a fitted polynomial fisheye whose trusted bound
falls short of the fit, or a fitted `SIMPLE_RADIAL_FISHEYE` that folds inside it,
is refused too. A spline fit is not refused for turning
over: it is constrained to stay monotone, the closest invertible curve to the
source.
A spline camera switched to its own spline model (`SFMTOOL_FISHEYE` to
`SFMTOOL_FISHEYE`, `SFMTOOL_PINHOLE` to `SFMTOOL_PINHOLE`) without `fit_to=` is
a refit of its spline, which is how a spline's coefficient count and domain
change: the new spline is fitted over the whole new domain rather than the
observations' extent, constrained to stay monotone, with the domain end kept
exactly unless `spline_domain=` is given. The domain may be shorter or longer
than the old one. The fit line then reads `fit over the whole spline domain θ ≤
108.0°`, with the refit's rms and largest pixel distance from the old curve, and
the monotone constraint line where it bound. Without `coeffs=` the camera keeps
its own count, so `spline_domain=` alone moves only the domain; switching from
any other model defaults to 8. Bundle adjustment then
refines the refitted coefficients.
A refusal stops the command, names the camera, the rule and the value, and
writes nothing. The observations' pixels come from the inline keypoints, or
from the `.sift` files for a `sift_files` reconstruction without them.

For each switched camera the transform prints the source and target models, the
fitted parameters, the fit (its largest angle and where it came from, rms,
radial rms and max pixel error, the spline domain), where a spline fit's
monotonicity constraint bound (for example `monotone constraint bound at 1
angle, 113.2°, where the fit departs from the source`), each term the target cannot
represent (for example `aspect fy/fx 0.9978 dropped (single focal)`), the extent
(the new model's edge and corner angles, the source's trusted bound and fold),
and the observation comparison over one fixed set: median, 90th percentile and
maximum error before and after, how many changed by more than a pixel, and the
same for the observations past the source's trusted bound. Last comes the
camera's outermost keypoint under the new model
([`../../../core/reconstruction/outermost-keypoint.md`](../../../core/reconstruction/outermost-keypoint.md)):
observed, and detected where the images' `.sift` files can be read, for
example `outermost keypoint: 230.3 px, 95.8° observed; 259.2 px, 108.8° detected
(24 .sift files)`. On a circular fisheye the detected angle is the image
circle's, and `spline_domain=` can be set from it, in the switch or in a
later refit of the spline; the default domain of a switch stays the far corner.

```bash
--camera-model SFMTOOL_FISHEYE,coeffs=8
--camera-model SFMTOOL_FISHEYE,coeffs=8,fit_to=80,cameras=0
--camera-model RADIAL
# Refit camera 0, already SFMTOOL_FISHEYE, to 8 coefficients on a 108° domain.
--camera-model SFMTOOL_FISHEYE,coeffs=8,spline_domain=108,cameras=0
```

A camera that varies a per-image parameter the target cannot carry (the
radial correction or the rolling-shutter rates on a target other than
`SFMTOOL_PINHOLE`) is refused here; drop the parameter first with
`--drop-image-adjustments`, below, in the same command. An `SFMTOOL_PINHOLE`
camera switched to `SFMTOOL_PINHOLE` with a new `spline_domain=`, or a
`fit_to=`, keeps its images' radial corrections by refitting each to the new
domain
([`../../../core/reconstruction/switch-camera-model.md`](../../../core/reconstruction/switch-camera-model.md#refitting-the-images-radial-corrections)),
and prints how far the images' curves moved under the fit's line, for example
`radial corrections refitted to the new domain for 17 images: rms 0.016 px,
max 0.057 px (image 11)`.

```bash
# Shorten the spline domain of camera 0, refitting its images' radial corrections.
--camera-model SFMTOOL_PINHOLE,spline_domain=33,cameras=0
```

#### `--drop-image-adjustments parameters=<NAME>+<NAME>...[,cameras=<I>+<J>...]`

Stops cameras varying per-image parameters
([`../../../formats/sfmr-file-format.md`](../../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional)):
each chosen camera's flag for each parameter named is cleared, every image of
the camera has that part of its adjustment set to zero, and the mean over the
camera's posed images is folded into the camera, the focal's the geometric
mean, so the lens changes as little as it can. Rolling-shutter rates are
dropped with nothing folded, and the camera keeps its scanlines setting. Poses
and points are not moved; the stored errors of the points the camera's images
observe are recomputed from the inline keypoints where the reconstruction
carries them. The operation is
[`../../../core/reconstruction/drop-image-adjustments.md`](../../../core/reconstruction/drop-image-adjustments.md);
the transform, `DropImageAdjustmentsTransform`
([`xform/_drop_image_adjustments.py`](../../../../src/sfmtool/xform/_drop_image_adjustments.py)),
reads what each camera varies with
`SfmrReconstruction.varied_image_adjustments` and calls
`SfmrReconstruction.drop_image_adjustments` once for each camera that varies
a parameter named. It is
the CLI's counterpart of Switch Camera Model's Drop per image row
([`../../../gui/edits/switch-camera-model.md`](../../../gui/edits/switch-camera-model.md#dropping-per-image-parameters)).
Only `--bundle-adjust` turns a per-image parameter on, since it is what solves
it; this option only turns one off.

The value is a required, comma-separated list of `key=value` fields:

| Key | Default | Meaning |
|-----|---------|---------|
| `parameters` | required | The per-image parameters to drop, joined by `+`, by the names a camera's `per_image_adjustments` lists: `focal`, `principal_point`, `radial_bspline` and `rolling_shutter`. |
| `cameras` | every camera | Camera indexes to drop them from, joined by `+`, as `--camera-model` and `--bundle-adjust` take them. |

The option is named after the operation, `drop_image_adjustments`, and takes
the glossary's *drop*: it removes no image, as `--drop-thumbnails` removes no
row. A missing `parameters=`, an empty one, a name that is not one of the
four, an unknown key and a malformed value are usage errors when the arguments
are parsed; a camera index past the reconstruction's cameras is a usage error
when the step runs, before anything is written, and a folded camera that is
not a valid lens stops the command with the operation's own refusal. A camera that does not vary
a parameter named is left as it is, so the step drops from each camera only
what it varies. For each chosen camera it prints what it dropped, `Camera 0:
dropped focal, principal_point per image`, or `Camera 1: varies none of them
per image`. The recorded transform description lists the parameters in that
order and the cameras where `cameras=` was given, `Drop per-image adjustments
(parameters=focal+principal_point, cameras=0)`.

```bash
--drop-image-adjustments parameters=principal_point
--drop-image-adjustments parameters=radial_bspline+rolling_shutter,cameras=1
# Drop each image's principal-point offset, then solve one principal point per
# camera.
--drop-image-adjustments parameters=principal_point --bundle-adjust principal_point=on
# Drop the corrections a COLMAP model cannot carry, then switch to it.
--drop-image-adjustments parameters=radial_bspline+rolling_shutter --camera-model OPENCV_FISHEYE
```

### Optimization

#### `--bundle-adjust [cameras=0+1,cross=off,principal_point=on,image_focal=on,...,scanlines=rows,trend=off]`

Applies bundle adjustment, via pycolmap or sfmtool's own adjustment (below), to
refine camera poses and 3D point positions.
The value is optional, as for `--refine-normals`: bare `--bundle-adjust` takes no
parameters, `cameras=` (also `--bundle-adjust=cameras=0`) and
`principal_point=` apply to both paths below, and `cross=` and the per-image keys (`image_focal=`,
`image_principal_point=`, `image_radial_bspline=`, `image_rolling_shutter=`
and `scanlines=`, [below](#per-image-releases)) to the sfmtool path alone.

```bash
--remove-short-tracks 2 --bundle-adjust
```

pycolmap knows neither sfmtool spline model, so a reconstruction with any camera
of `SFMTOOL_FISHEYE` or `SFMTOOL_PINHOLE` (as `--camera-model` produces) is
adjusted by sfmtool's own reconstruction-level bundle adjustment instead
([`../../../core/reconstruction/bundle-adjust.md`](../../../core/reconstruction/bundle-adjust.md)),
and so is one with a non-zero per-image intrinsic adjustment on any image
([`../../../formats/sfmr-file-format.md`](../../../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional))
and any run given a per-image key,
since pycolmap has no per-image intrinsics and sfmtool's adjustment holds each
image's adjustment and writes it back, unchanged unless a per-image key releases
it, the radial correction, the
rolling-shutter rates and each camera's scanlines setting included (an image
carries those only on an `SFMTOOL_PINHOLE` camera, so it never reaches the
pycolmap path, whose COLMAP export refuses them),
with every camera's focal released, and the lens distortion released on each
camera whose model has some the solve can release: the spline, and `k1` on a
`SIMPLE_RADIAL_FISHEYE` camera beside it. The shared principal point is held
on both paths unless `principal_point=on` is given (below), and
`image_principal_point=on` moves it to its images' mean. That path needs inline keypoints (an
`embedded_patches` reconstruction) and a camera model whose focal it can release
for every posed image whose camera is released, and stops with the adjustment's
own refusal, naming the camera, otherwise; a rig with one spline camera and one
`OPENCV_FISHEYE` camera is refused bare rather than half-adjusted, and adjusts
with `cameras=` naming the spline camera. It runs the adjustment at its
default, the adjustment in passes at the passes' measured defaults
([`../../../core/geometry/bundle-adjustment.md § The passes`](../../../core/geometry/bundle-adjustment.md#the-passes)):
solves between which the observations that do not fit and the points whose
tracks do not are set aside, in units of the noise the residuals measure, and
a stuck image is resected. It prints how the passes ended, the noise level at
the answer and what they left set aside, `Passes settled after 3 passes at a
noise level of 0.077 px: 43 observations and 5 points set aside, 0 images
stuck, 0 unconstrained` (`stopped at the pass limit` where they ran out;
`format_passes` in
[`_bundle_adjust.py`](../../../../src/sfmtool/xform/_bundle_adjust.py)). It
removes nothing: the set-aside observations stay in their tracks, and the points
still set aside are kept, placed among the adjusted cameras
([`../../../core/reconstruction/bundle-adjust.md § 5`](../../../core/reconstruction/bundle-adjust.md#5-the-points-that-do-not-fit)),
and listed on a line of their own, `Points set aside and kept, by index: 12,
40, 97`, up to 50 of them and then how many more, where
`--filter-by-reprojection-error` can remove those that fit badly as a step of its own. It solves every free point in inverse
depth and stores it as a position or a direction by the storage decision at the
end of each solve
([`../../../core/geometry/bundle-adjustment.md`](../../../core/geometry/bundle-adjustment.md)
§ "Free points: inverse depth and the storage decision"), so a point at infinity
whose rays carry a depth comes back finite and a finite point whose rays carry
none comes back at infinity; and it rescales patch frames with their depth, as the viewer's Bundle
Adjust does. It prints the median residual before and after, each camera's
focal change and what was released, and what the decision did over the
whole adjustment of the passes, the counts being the points that come back in the other
representation from the one they went in with (a point that crossed in one
pass and back in a later one is in neither), at the last solve's level: `Free points
decided at 0.412 px: 3 to finite, 25 to directions`, with `, 2 not scored: too
few kept observations` when the final round kept fewer than two usable
observations of some free points, which are then stored in the representation
they were handed in with (or, handed in with no estimate, the one the
re-estimation gave them),
and `; the final round did not converge` when it stopped on its iteration
budget or settled with a distortion held at its step guard.

`cross=off` (any of `off`, `false`, `0`, `no`; `on` is the default) keeps every
point in the representation it has for the whole solve and prints no decision.
It belongs to the sfmtool path: pycolmap's adjustment solves every point finite
and reclassifies the points at infinity afterwards, so on a run that takes the
pycolmap path (every camera a COLMAP model, no image with a per-image
adjustment, and no per-image key) `cross=off` is a usage error rather than a
setting that would be ignored. Such a run goes through pycolmap as described
below, unchanged.

sfmtool's adjustment runs with the trend regularization of a released spline
at the kernel's default setting: a coefficient the observations barely reach
is placed on a global trend the supported coefficients decide, and an
`SFMTOOL_FISHEYE` map is kept reaching its farthest observation
([../../../core/geometry/bundle-adjustment.md](../../../core/geometry/bundle-adjustment.md)
§ "The solve", "The trend regularization"). `trend=off` (`on` is the default)
runs it with the second-difference penalty alone; it reaches the
reconstruction-level adjustment as `bspline_trend=None`, and the description
ends `, trend=off)`. A run that takes the pycolmap path has no spline camera
to release, so the setting does not apply there and either value runs it.

`cameras=0+1` releases the lens of the named cameras (camera indexes,
joined by `+`) and holds every other camera's intrinsics exactly as they are,
while the poses and points of every image are still refined. On the sfmtool path
each named camera releases what the bare option would release on it. On the
pycolmap path each other camera's intrinsics are held constant in the solve,
which otherwise runs as pycolmap's own bundle adjustment does: every registered
image, with the gauge fixed by two camera poses; it prints which cameras were
released and which held. An index past the reconstruction's cameras is a usage error.

`principal_point=on` (a boolean, spelled as for `cross=`; off is the default)
releases the shared principal point of every camera the run releases, on
either path, as `BundleAdjustTransform(release_principal_point=True)` and the
viewer's **Release principal point** do: pycolmap's `refine_principal_point`,
or the `principal_point` field of each released camera's `CameraRelease` on
sfmtool's path, which needs no focal and is accepted on every model but
`EQUIRECTANGULAR`, which has no principal point: sfmtool's path refuses it, and
pycolmap's leaves the camera as it is. A held
camera's principal point stays held. The key is the `CameraRelease` field's
name, as the per-image keys are. On sfmtool's path each camera's line then
names it and its change, as on the seoul_bull ground truth switched to
`SFMTOOL_PINHOLE,coeffs=4`: `Camera 0 (17 images): focal 333.908 -> 339.318; principal
point (135.0, 240.0) -> (124.7, 236.5); released: focal, principal point,
distortion`, and the recorded description lists it, `Bundle adjustment
(release: focal,principal_point,distortion)`. Beside `image_principal_point=on`
it is the same release, since the per-image release already moves the shared
value. With a narrow field of view the data barely tell the principal point
from a turn of every image, so its change is worth reading.

```bash
--bundle-adjust principal_point=on
--bundle-adjust cameras=0,principal_point=on
```

##### Per-image releases

`image_focal=on`, `image_principal_point=on`, `image_radial_bspline=on` and
`image_rolling_shutter=on` (each a boolean, spelled as for `cross=`; off is the
default) release that field of each image on every camera the run releases
(every camera, or those `cameras=` names), as the `CameraRelease` fields of the
same names do
([`../../../core/reconstruction/bundle-adjust.md`](../../../core/reconstruction/bundle-adjust.md#python-bindings)):
each image's focal scale, its principal-point offset, its radial correction
and its rolling-shutter rates. Each image is held toward its camera's mean by a
prior whose widths the adjustment derives. A per-image focal or principal point
moves the camera's shared value to its images' mean; the radial correction and
the rates are held at zero mean. A held camera releases nothing per image. Any
per-image key sends the run through sfmtool's adjustment, announced as
`Running bundle adjustment (sfmtool; a per-image release, which pycolmap
cannot hold)...` when no camera has a spline model, so on a reconstruction of
COLMAP models every released camera's focal is released too, which needs a
model whose focal the adjustment can release (a `SIMPLE_RADIAL` camera is
refused: `the focal cannot be released on camera 0, a SIMPLE_RADIAL; ...`),
the distortion is released only where it is `k1` of a
`SIMPLE_RADIAL_FISHEYE`, and `cross=off` is accepted. A camera that cannot
take a release is refused with
the adjustment's own sentence, naming the camera, before anything is written:
`the radial correction cannot be released per image on camera 0, a
SIMPLE_PINHOLE; ...` (the radial correction and the rates are released on an
`SFMTOOL_PINHOLE` camera alone, and the focal per image on the models whose
focal the adjustment can release).

`scanlines=rows`, `columns` or `unknown` (any case) chooses the scanlines the
rates are solved on, for every released camera: `unknown` solves with each and
keeps the lower cost, stopping the trailing solve early by the adjustment's
rule
([`../../../core/reconstruction/bundle-adjust.md`](../../../core/reconstruction/bundle-adjust.md#the-rolling-shutter-scanlines)).
Without the key each camera is solved on its stored setting, or as `unknown`
where it has none: no setting is assumed. The setting the rates were solved on
is written into the camera. Another value, or `scanlines=` without
`image_rolling_shutter=on`, is a usage error when the arguments are parsed.

```bash
--bundle-adjust image_focal=on,image_principal_point=on
--camera-model SFMTOOL_PINHOLE,coeffs=4 --bundle-adjust image_radial_bspline=on,image_rolling_shutter=on
--bundle-adjust cameras=1,image_rolling_shutter=on,scanlines=columns
```

After each camera's focal line, which names what was released (`released:
focal, distortion, radial distortion per image, rolling shutter per image`), a
camera that released a per-image field prints the widths of the prior its final
round ran under, whether they were derived or fixed, and how many of its images
ended more than two widths from the mean, and a camera that released the rates
prints the scanlines they were solved on and, where they were raced, the race:

```text
    Camera 0 (17 images): focal 333.908 -> 339.765; released: focal, distortion, radial distortion per image, rolling shutter per image
    Camera 0 per-image widths radial distortion 0.00500 of the focal (1.70 px), rolling shutter 2.91 mrad per short side, derived, 3 images beyond two widths
    Camera 0 rolling shutter on rows chosen: cost 1771.1 with rows, 1772.1 with columns over 1273 observations, both solves run to the end
```

The focal's width is a percentage of the focal (of `ln(1 + s)`), the
principal point's a percentage of the short side with its pixels, the radial
correction's a fraction of the focal (a radius in focal units) with its pixels
at the adjusted focal, and the rates' in milliradians per short side of
readout. A camera whose scanlines were given or stored reads `rolling shutter
on rows`; a race whose trailing solve was stopped reads `rolling shutter on
rows chosen: columns stopped at round 1, iteration 12: cost 16552.7 with rows,
17506.1 with columns (gap 953.4 over 24918 observations)`, the two costs at the
pair the stop was decided at. The lines follow the viewer's Action Log clauses
for the same run ([`../../../gui/edits/bundle-adjust.md`](../../../gui/edits/bundle-adjust.md)),
except that the rates' width is in milliradians, the pixel widths have two
decimals rather than one, and a count of no image beyond two widths is stated. They are
`format_image_prior_widths` and `format_scanlines` in
[`_bundle_adjust.py`](../../../../src/sfmtool/xform/_bundle_adjust.py). The
recorded transform description lists the keys given, `Bundle adjustment
(release: focal,distortion, image_rolling_shutter=on, scanlines=columns)`. `sfm
inspect --verbose` then gives the corrections' sizes in pixels
([`../inspect-command.md`](../inspect-command.md)).

```bash
--camera-model SFMTOOL_FISHEYE,coeffs=8 --bundle-adjust
--bundle-adjust cameras=1
--camera-model SFMTOOL_FISHEYE,coeffs=12,spline_domain=108.8,cameras=0 --bundle-adjust
```

The adjustment refines the spline coefficients a camera has; it does not change
their count or the spline's domain. Those are a refit of the camera,
`--camera-model` to its own spline model (above), which can come before
`--bundle-adjust` in the same command. After the solve each
camera's outermost keypoint is printed under the adjusted camera, observed and,
where the images' `.sift` files can be read, detected: `outermost keypoint:
230.3 px, 95.8° observed; 259.2 px, 108.8° detected (24 .sift files)`, the angle
to give `spline_domain=`.

Works on both `sift_files` and `embedded_patches` reconstructions. The transform
round-trips through COLMAP binary files, which need a 2D keypoint per
observation: for a `sift_files` recon these are read from the workspace `.sift`
files (indexed by each observation's feature index), each of which must be
[the one the reconstruction was built from](../../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only);
for an `embedded_patches`
recon they are taken from the inline `keypoints_xy` (no `.sift` companion is
required). An `embedded_patches` input is refined and written back in
`embedded_patches` mode, with the per-observation keypoints and the per-point
patch frames carried through unchanged — note that the patch `(u, v)` frames are
*not* re-fit to the adjusted geometry, so re-run `sfm embed-patches` (or
`--refine-normals`) afterward if the poses/points moved materially.

COLMAP's adjustment refuses a point with fewer than two observations, which an
image filter such as `--include-range` routinely leaves behind, so the pycolmap
path first deletes every such point and prints how many: `Deleted 12 point(s)
with fewer than two observations`. sfmtool's path needs no such step: it keeps a
point with one observation at its place in the frame of the camera that sees it.

#### `--refine-normals [OP][,KEY=VALUE]...`

Turns each finite point's patch to the normal that the op `OP` finds. With no
`OP` it is `masked_plane_normal`, the grown-plane
normal (one plane fitted to the photographs the point is seen in) followed by
the plane fitted to only the parts of a square three patch widths across
that lie on it, as the viewer's *Refine All Normals ▸ Masked Plane* does, a
few tenths of a second of one thread per point, leaving the point count,
positions, keypoints, poses and cameras unchanged; a point that already holds
a measured patch surface skips the grown-plane normal and continues from its
own frame, whatever produced that surface, and in a reconstruction that holds
patch surfaces each turned point gets the patch surface it measures.
`grown_plane_normal` runs the grown-plane normal alone, as *Refine All Normals
▸ Grown Plane* does, tens of milliseconds per point. `KEY=VALUE`
sets any setting of the op, in the text form of
[params.md](../../../params.md#the-text-form), and `--op-help OP` prints them
and exits.
It reads the workspace's photographs
(§ "Photographs"), so those must still be present where the reconstruction was
created. A turned point gets a new normal,
patch frame, colour and observation readings, and a new bitmap where the
reconstruction stores bitmaps; it adds no bitmap column. Every other point
keeps every column it had. An op or key that does not exist, or a value a
setting does not take, is a usage error.

The operation requires an `embedded_patches` reconstruction and rejects
`sift_files`, so the usual chain is `--to-embedded-patches --refine-normals`:
convert first, then refine, so the step reads the stored
per-observation keypoints and patch frames.

See [refine-normals-command.md](refine-normals-command.md) for what it writes
and prints.

```bash
--refine-normals
--to-embedded-patches --refine-normals
--to-embedded-patches --add-patch-bitmaps --refine-normals
--refine-normals grown_plane_normal,resolution=32
--refine-normals colour_reading=on
```

#### `--refine-keypoints [<params>]`

Refines each observation's stored 2D keypoint to sub-pixel by a local
photometric solve (forward-additive ECC Gauss–Newton against the point's
reference render, the tile of its reference observation, whose keypoint is not
moved; never worse than the seed). A pure in-place modifier: the
point count, positions, poses, cameras, normals, and the entire track structure
are unchanged — only `keypoints_xy` values move. It does **not** re-fit the
stored patch frames; with `bitmaps` (on by default) it additionally re-renders
the per-point patch textures at the refined keypoints (re-persisting the
unchanged frame beside them) so the output is self-contained, and `bitmaps=false`
skips that render. Because it is photometric it reads the workspace source
images, so those must still be present where the reconstruction was created.
The optional value is a comma-separated `key=value` string; with no value it
runs the binding defaults.

Like `--refine-normals` it requires an `embedded_patches` reconstruction and
rejects `sift_files` (the stored inline keypoints are the refiner's seeds), so
the canonical chain converts first.

See [refine-keypoints-command.md](refine-keypoints-command.md) for
the full parameter list and semantics.

```bash
--refine-keypoints
--refine-keypoints max_gn_steps=20,sampler=anisotropic
--refine-keypoints bitmaps=false
--to-embedded-patches --refine-keypoints --refine-normals
```

#### `--localize-keypoints [<params>]`

Localizes each observation's 2D keypoint by a discrete search that aligns it,
in one pass, to the point's reference render (the tile of its stored reference
observation, or of the reference-view rule's pick where it stores none),
starting at each observation's stored keypoint; the reference's keypoint is
not moved. **Structural**, unlike the two refine ops: views that won't
co-register are dropped, points whose kept-view count falls below `min_views`
(default 2) are culled, and `keypoints_xy` plus the entire track structure are
rebuilt from the survivors (via the same compaction helper the `embed-patches`
pipeline uses). Cameras, poses, and each surviving point's 3D geometry are
unchanged. Stored patch bitmaps are dropped as stale (the frames are kept, and
each point keeps its stored reference in `tracks/reference_observations`, as
the observation of that image in its rebuilt track, wherever that image is
still in the track, since no bitmap is written for it to disagree with; a
point that stores none, or whose stored image left the track, records the
reference its views were aligned to, or `-1` where they were aligned to
nothing) —
run `--add-patch-bitmaps`, or `--refine-keypoints` (which renders bitmaps by
default), to regenerate them; there is no `bitmaps` key on this op. Because it is
photometric it reads the workspace's photographs (§ "Photographs"), so those
must still be present where the reconstruction was created. The optional value is a
comma-separated `key=value` string; with no value it runs the binding defaults
plus `min_views=2`.

Like the refine ops it requires an `embedded_patches` reconstruction and
rejects `sift_files` (the stored per-point patch frames are the search
geometry), so the canonical chain converts first. It pairs naturally with
`--refine-keypoints` (search into the basin, then sharpen to sub-pixel);
`--refine-normals` can sit on either side of it — both orderings are
legitimate, pick per dataset.

See [localize-keypoints-command.md](localize-keypoints-command.md)
for the full parameter list and semantics.

```bash
--localize-keypoints
--localize-keypoints search=8,min_views=3
--to-embedded-patches --localize-keypoints --refine-keypoints
```

#### `--fill-surface-gaps [keypoint_sigma_px=S][,report=PATH][,...]`

Adds a patch between each pair of neighbouring measured patches that look
like one surface and overlap little or not at all, measured from the
workspace's photographs (§ "Photographs") as a point made on the bench by
hand is, and prints how many it added and how many agree with both
neighbours (`sfmtool.bench.fill_surface_gaps`,
[fill-surface-gaps.md](../../../core/bench/fill-surface-gaps.md)). The new
points follow the input's, and nothing else moves or is removed. It needs a
reconstruction that holds measured patch surfaces, so the usual chain is
`--to-patch-surfaces --refine-normals --fill-surface-gaps`; one that holds no
patch surface is refused with a sentence naming those two steps. The option
runs one pass, and giving it again fills the gaps the pass before left beside
its own patches. Its keys are the operation's settings and `report=PATH`,
which writes the run's report as JSON.

```bash
--to-patch-surfaces --refine-normals --fill-surface-gaps
--fill-surface-gaps keypoint_sigma_px=0.05
--fill-surface-gaps --fill-surface-gaps report=second-pass.json
```

See [fill-surface-gaps-command.md](fill-surface-gaps-command.md) for the
keys, the output and the report file.

#### `--expand-track-views [KEY=VALUE][,KEY=VALUE]...`

Adds to each point's track an observation in every image that sees the
point's patch and that the track's thresholds take in, the op Expand All
Track Views through `sfmtool.ops.run`
([expand-track-views.md](../../../core/bench/expand-track-views.md)). The
value sets the op's settings in the text form
([params.md](../../../params.md#the-text-form)), a key being a source of
views, a dot and a setting, as in `geometry.min_relative_zncc=0.5`; `sfm
xform --op-help expand_all_track_views` lists them. It removes and moves no
observation and moves no point. It reads the workspace's photographs
(§ "Photographs") and, unless `sift_index.enabled=off`, the workspace's SIFT index
of the reconstruction's images, which it builds in the workspace where it is missing, with
the `.sift` files it is made from
([sift-index.md](../../../gui/sift-index.md)). It requires an
`embedded_patches` reconstruction. A key
that does not exist, a value a setting does not take, or every source
switched off is a usage error.

```bash
--expand-track-views
--expand-track-views geometry.min_relative_zncc=0.5
--expand-track-views --refine-keypoints
```

See [expand-track-views-command.md](expand-track-views-command.md) for what
it writes and prints.

### Representation

#### `--to-embedded-patches [<params>]`

Converts a `sift_files` reconstruction into an `embedded_patches` one
([sfmr-file-format.md](../../../formats/sfmr-file-format.md), "Observation source")
**without any photometric adaptation**: each point gets a `(u, v)` patch frame
from the mean viewing direction (no normal refinement), each observation's inline
`keypoints_xy` is copied verbatim from its `.sift` feature, and each image's
`image_file_hashes` entry is read from the `.sift` metadata
(`image_file_xxh128` — a minimal metadata read). The point count, positions,
poses, and cameras are unchanged; the keypoints are exactly the original SIFT
detections. It runs none of the photometric steps of the
[sift→patch pipeline](../../../core/patch/sift-to-patch-reconstruction.md) (normal refinement
+ view selection + keypoint localization).

It reads the `.sift` files (keypoints, image hashes, and the default
`extent=feature_size` patch sizing), so they must still be present where the
reconstruction was created, and each must be
[the one the reconstruction was built from](../../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only).
After this op the reconstruction is
`embedded_patches`, so any later `.sift`-dependent operation in the same chain
will fail. The optional value is a comma-separated `key=value` string
(`normal`, `extent`, `extent_value`, `feature_reduce`, `pixel_reduce`,
`k_neighbors`); with no value it runs the defaults (`normal=mean_viewing`,
`extent=feature_size`, `extent_value=15`). `extent_value` is the full patch
edge, here 15 feature sizes, and is halved to the binding's half-extent; it is
the size `sfm embed-patches` and the viewer's conversion use, for the reasons in
[embed-patches-command.md](../embed-patches-command.md#why-the-patch-size-defaults-to-15).

```bash
--to-embedded-patches
--to-embedded-patches normal=mean_viewing,extent=feature_size,extent_value=11
--to-embedded-patches extent=fixed,extent_value=1.0
```

#### `--to-patch-surfaces`

Converts a reconstruction to patch surfaces, the mode in which
`--refine-normals`, whose default step is the masked-plane normal, stores
each patch surface it measures
([refine-normals-command.md](refine-normals-command.md),
[masked-plane-normal.md § The measured patch surface](../../../core/bench/masked-plane-normal.md#the-measured-patch-surface)).
Every point gets an unmeasured patch surface: each texel of its patch square
included at height `0` and seen by every observation, or zero rows for a point
with no patch surface, at the stored patch bitmaps' resolution, or 24 without
them (`SfmrReconstruction.to_patch_surfaces`,
[patch-surface.md](../../../core/reconstruction/patch-surface.md)). Each patch
is still its flat square, so nothing else changes. It takes no value and reads
no files; it echoes its count of points while it runs, as `--refine-normals`
does, and prints one line:

```
  Converted to patch surfaces: 280 points unmeasured, 24x24 texels
```

It requires patch frames, refusing a reconstruction without them with a
sentence that names `--to-embedded-patches`, and refuses one that already holds
patch surfaces, as `--to-embedded-patches` refuses one that already holds
embedded patches. The two chain in one command:

```bash
sfm xform in.sfmr out.sfmr --to-patch-surfaces --refine-normals
sfm xform in.sfmr out.sfmr --to-embedded-patches --to-patch-surfaces --refine-normals
```

`sfm inspect` reports the mode on its `Patch surfaces` line
([inspect-command.md](../inspect-command.md)).

#### `--drop-patch-surfaces`

Takes a reconstruction out of patch surfaces: every height field, status and
visibility row is discarded, **measured surfaces included**, and each patch is
its flat square again (`SfmrReconstruction.drop_patch_surfaces`,
[patch-surface.md](../../../core/reconstruction/patch-surface.md)). A
reconstruction without patch surfaces defines a point's stored bitmap and
readings as those of its flat square, so each point that was measured has its
bitmap, colour and observation readings rendered and read again on its flat
square from the workspace's photographs (§ "Photographs"); every other point
keeps its rows. It reads the photographs only where some point was measured
and the reconstruction stores bitmaps or readings, and a missing photograph
is a `FileNotFoundError`, as for every step that reads them. It takes no value
and prints how many points' surfaces it dropped and how many of them were
measured:

```
  Dropped the patch surfaces of 280 points, discarding 31 measured surfaces; those points' bitmaps and readings were rendered again on the flat square
```

The binding, called without photographs, drops the bitmap column and clears
those points' readings instead, and the line then ends `; the patch bitmaps
were dropped and those points' readings cleared`; the step reaches that only
for a reconstruction with no inline keypoints to read at. As the other drop
steps are, it is a no-op, with the line `No patch surfaces to drop`, on a
reconstruction that holds none.

### Colour Model

#### `--calibrate-colour-model [images=all|uncalibrated]`

Fits the reconstruction's colour model, per image an exposure offset and
three channel offsets and per camera a vignetting curve, from the brightness
of each point's views against one another in the workspace's photographs
(§ "Photographs"), and prints the images calibrated and the held-out
leftover ([colour-model.md](../../../core/reconstruction/colour-model.md)).
With no value, or `images=all`, it is a joint calibration, which replaces
the model; with `images=uncalibrated` only the images the model holds as not
calibrated are fitted, against the records of the last joint calibration,
which stay as they are. It needs an `embedded_patches` reconstruction, and
`images=uncalibrated` a model with a calibrated image. No reading uses the
model, so nothing else in the output changes.

```bash
--calibrate-colour-model
--calibrate-colour-model images=uncalibrated
```

See [calibrate-colour-model-command.md](calibrate-colour-model-command.md)
for the output and the summary.

#### `--drop-colour-model`

Resets the colour model to the identity model: every image not calibrated,
no camera with a vignetting curve and no calibration record. It reads no
file, and is a no-op, with the line `No colour model to drop`, on a
reconstruction that holds the identity model. See
[drop-colour-model-command.md](drop-colour-model-command.md).

#### `--clear-inconsistent-colour [<params>]`

Compares each view of each point with what the point's other views agree
on, texel by texel, through the colour model, in the workspace's
photographs (§ "Photographs"), and where a view differs by more than two
nearly identical views of the reconstruction differ, flags that view
there, and retires its observation where too much of its patch differs; a
point left with fewer than two observations is dropped. It writes no
visibility bit
([clear-inconsistent-colour.md](../../../core/reconstruction/clear-inconsistent-colour.md)).
Its optional `key=value` parameters are the settings of
`SfmrReconstruction.clear_inconsistent_colour`. It needs an
`embedded_patches` reconstruction whose colour model calibrates an image.

```bash
--calibrate-colour-model --clear-inconsistent-colour
--clear-inconsistent-colour max_flagged_share_surface=0.5
```

See [clear-inconsistent-colour-command.md](clear-inconsistent-colour-command.md)
for the keys, the output and the summary.

### Heavy Columns

A reconstruction carries, beside the geometry, two columns of pictures: a
128 x 128 thumbnail of every image and an RGBA bitmap of every surface patch.
Both are conveniences for a viewer, neither says anything about where a camera
or a point is, and together they are nearly all of a file's bytes. Four steps
remove either column from a file or put it back from the source photographs,
and `--minimal` is a shorthand over two of them. They run in command-line order
like every other step.

```bash
sfm xform in.sfmr out.sfmr --drop-thumbnails
sfm xform in.sfmr out.sfmr --drop-patch-bitmaps
sfm xform in.sfmr out.sfmr --add-thumbnails
sfm xform in.sfmr out.sfmr --add-patch-bitmaps [resolution=<R>,sampler=<S>]
sfm xform in.sfmr out.sfmr --minimal [wspath=<path>]
```

An `--add-*` step is a no-op, with one printed line, on a reconstruction that
already carries the column. To re-render at a different resolution, drop first:
`--drop-patch-bitmaps --add-patch-bitmaps resolution=32`. Bitmaps added at
another resolution, or with another sampler, than the stored
[observation readings](../../../formats/sfmr-file-format.md#observation-readings-optional)
were taken at drop those readings, which no longer describe the renders the
file names; added at the same ones, the readings stay, with the scores of any
point whose reference the render picked cleared. `--drop-patch-bitmaps` keeps
them.

**Drop, add and remove** are three different verbs here (see
[GLOSSARY.md](../../../GLOSSARY.md)): *drop* discards an optional column and
keeps every row, *add* fills an absent optional column from the source data,
and *remove* (`--remove-short-tracks` and the other point filters) deletes
points.

#### `--drop-thumbnails`

Discards the per-image thumbnail column
(`clone_with_changes(thumbnails_y_x_rgb=None)`). Reads no files and keeps every
row of everything. Valid on both feature sources; a no-op, with one printed
line, on a reconstruction without thumbnails.

#### `--drop-patch-bitmaps`

Discards the per-point patch bitmap column
(`clone_with_changes(patch_bitmaps=None)`). The patch frames
(`patch_u_halfvec_xyz`, `patch_v_halfvec_xyz`) and the normals stay, so the
patches keep their geometry and a later `--add-patch-bitmaps` or
`--refine-keypoints` can render onto them. The
`tracks/reference_observations` column stays as it was: each entry names the
observation the point's bitmap is to be rendered from again, so a later
`--add-patch-bitmaps` renders the same bitmaps
([sfmr-file-format.md](../../../formats/sfmr-file-format.md) § "9. Tracks").
Valid on both feature sources; a no-op, with one printed line, on a
reconstruction without bitmaps.

#### `--add-thumbnails`

Builds the thumbnail column from each image's **`.sift` copy first and its
source photograph second**.

**The `.sift` copy**, when it verifiably belongs to the image: in a
`sift_files` file, by its content hash against `sift_content_hashes`; in an
`embedded_patches` file, by its recorded `image_file_xxh128` against
`image_file_hashes`. An `embedded_patches` file records no `.sift` link at all,
so a `.sift` there is found only by the path `feature_prefix_dir` gives. A
`.sift` thumbnail is the row the extractor already reduced from the photograph,
so reading it is a 48 KiB decompression where the photograph is a full decode
and a resize, and the two give the same bytes. That is why it is read first.

**The photograph**, for an image whose `.sift` is missing or unverified:
`workspace_dir / name` is decoded to RGB by `sfmtool.fileio.read_image_rgb`,
with its EXIF orientation ignored
([reading-and-writing-images.md](../../../core/camera/reading-and-writing-images.md)), and
resized to 128 x 128 by area averaging. That is the SIFT extractors' own decode
and resize ([extract_sfmtool.py](../../../../src/sfmtool/sift/extract_sfmtool.py),
`thumbnail_of_rgb`), so each row is byte-identical to the `.sift` thumbnail an
extractor writes for the same photograph, and to the row a file carried before
`--drop-thumbnails`. In an
`embedded_patches` file a photograph read is first checked against the image's
stored `image_file_hashes` entry, the hash that says "this is still the
photograph the reconstruction was built from"; a mismatch fails the step.

The step prints how many rows came from each source. The column is whole or
absent and the format forbids a placeholder row, so an image that yields no row
from either source fails the step, and the error names every such image.

The viewer fills in a missing column for display in the same order, with its
own decode for the photograph
([multi-panel-image-browser.md](../../../gui/multi-panel-image-browser.md)
§ "Thumbnail loading").

#### `--add-patch-bitmaps [resolution=<R>,sampler=<S>]`

Renders an RGBA bitmap for every point that has a patch frame, **at the patch's
stored frame and each observation's stored keypoint, moving nothing**:
positions, normals, frames, keypoints and tracks come out exactly as they went
in. It reads the photographs (§ "Photographs"), and requires an `embedded_patches`
reconstruction with patch frames, like the other patch steps. A point with
fewer than two observations that render in frame gets a zero row, as
`--refine-keypoints` gives it.

`resolution` defaults to that of `PatchCloud.render_bitmaps`,
`SfmrReconstruction.default_bitmap_resolution`: the patch surface's resolution
where the reconstruction holds a patch surface, since the bitmap shares the
height field's texel grid, and the surface comes through the step unchanged.
Without a patch surface it is 24, the default of
`KeypointSubpixelParams::resolution`
([keypoint_subpixel/params.rs](../../../../crates/sfmtool-core/src/patch/keypoint_subpixel/params.rs))
and of the `resolution` key of `--refine-keypoints`; it
cannot default to the file's `patch_bitmap_resolution`, which is `null` whenever
the step has anything to do. A `resolution` other than the surface's renders
at that resolution and leaves every patch of the surface unmeasured at it.
`sampler` takes the values and default of the `sampler` key of
`--refine-keypoints`. Those are the only two keys: the other
sub-pixel parameters tune a solve this step does not run.

The render is the stored bitmap of a patch whose patch frame and keypoints are
settled. A point whose `tracks/reference_observations` entry names an
observation (one the file kept when its bitmaps were dropped) gets that
observation's tile at its keypoint and keeps the entry, so
`--drop-patch-bitmaps` followed by `--add-patch-bitmaps` at the same resolution
and sampler gives back the same references and, byte for byte, the bitmap of
every point that has one. The writers that render bitmaps after moving
keypoints or frames (`--refine-keypoints`, `sfm embed-patches`) render each point that has a reference from the `f32`
keypoints and frame the file stores, not their own `f64` working values, for
this reason. A point at `-1` gets the tile of the observation the
reference-view rule picks among its track, rendered at that observation's
keypoint, and its entry records which observation it is
([reference-view.md](../../../core/patch/reference-view.md) § "The stored
bitmap"); where the rule finds no eligible view, the point gets a zero row and
keeps `-1`. A `-1` beside a stored
bitmap means the point has no reference observation in its track; the bitmap
can then be the render of an observation a step removed from the point, since
`--filter-by-image-range`, `--include-by-distribution` and the other steps
that remove observations keep each point's bitmap and write `-1` where they
remove its reference observation. Dropping and adding the bitmaps gives such
a point the rule's pick.
[`render_patch_cloud_bitmaps`](../../../../crates/sfmtool-core/src/patch/stored_bitmap.rs)
renders the whole cloud, parallel over points. It takes one view per image as
an `Option`, leaving a `None` view out of every patch's views, and a
`Progress` that counts `patches` and can cancel it, and an
`UnreferencedPoints` that says whether a point at `-1` runs the rule (`Pick`)
or gets a zero row (`Skip`). It is bound as
`PatchCloud.render_bitmaps(recon, images, *, resolution=None, sampler="per_view",
referenced_only=False, progress=None)`, `None` being
`SfmrReconstruction.default_bitmap_resolution`, which returns the `(P, R, R, 4)` array and the `(P,)` int32
reference observations `clone_with_changes(patch_bitmaps=...,
reference_observations=...)` takes. A bench render renders one track the same way:
from its reference where the track holds one, and by the rule
(`render_patch_bitmap`) where it does not. The viewer's open runs the whole-cloud form for a
file whose bitmaps are absent.

For a point at `-1`, its bitmap therefore equals what `--refine-keypoints`
renders for a patch whose keypoints it did not move and whose every view passes the refiner's projection
gate (the refiner runs the rule over the views that pass it), and what the
bench commits. `--refine-normals` writes, for each point it turns, the bitmap
the bench commits, where the reconstruction stores bitmaps, and records the
reference it was rendered from; a point the rule finds no reference for is not
turned and keeps the bitmap it had.

#### What the four steps do not touch

None of the four moves a point, renumbers a row or changes a keypoint. The
`derived/` section is recomputed by the save as always.

#### `--minimal`

Writes the smallest file that still holds the whole reconstruction. It is a
shorthand for `--drop-patch-bitmaps --drop-thumbnails`, plus a clearing of the
metadata that is machine-local or incidental, and it is what a file meant for a
repository is written with:

```bash
sfm xform in.sfmr out.sfmr --minimal
sfm xform in.sfmr out.sfmr --minimal --add-thumbnails
```

It has two parts, which take effect at different times:

- **The column part is an ordered step.** At its position in the chain it does
  what `--drop-patch-bitmaps --drop-thumbnails` would do there. A later step sees
  a reconstruction without either column, so `--minimal --add-thumbnails` writes
  a file with thumbnails and minimal metadata. An `--add-*` step after it prints
  one line saying it restores part of the shorthand, so the combination reads as
  intended.
- **The metadata part is a property of the save.** The save rewrites
  `operation`, `tool`, `tool_version`, the counts and both workspace paths after
  every step has run, so `--minimal` anywhere in the chain marks the output, and
  the save (`SfmrReconstruction.save(..., minimal=True)`) writes it minimal.
  Giving it twice is the same as giving it once. The clearing is
  `SfmrReconstruction::clear_minimal_metadata`, run after the save's
  `stamp_save`, in
  [minimal.rs](../../../../crates/sfmtool-core/src/reconstruction/minimal.rs).
  That is the one definition of a minimal file: the viewer's
  `File > Save As Minimal...` writes through `to_minimal`, which drops both
  columns and runs the same stamp and clearing
  ([saving.md](../../../gui/saving.md) § "Save As Minimal").

Thumbnails are in the shorthand as well as bitmaps because the purpose is the
smallest file, and the `--add-*` steps rebuild both: the thumbnails from the
`.sift` files or the photographs, the bitmaps from the photographs.
A caller that wants the thumbnails kept writes `--minimal --add-thumbnails`.
The image readings (each image's sharpness and gradient structure tensor) are
not in the shorthand: they are 16 bytes per image and required, and a minimal
file keeps them ([Writing a `.sfmr`](../../README.md#writing-a-sfmr)).

##### `--minimal wspath=<path>`: stating the workspace path

The save measures `workspace.relative_path` from the output's directory to the
workspace, resolving both directories to their real locations first so that a
symlinked or aliased output gives the step or two between them rather than a walk
from the filesystem root. An output in the workspace directory itself records
`.`. `wspath=<path>` records `<path>` instead and measures nothing:

```bash
sfm xform in.sfmr ws/ground_truth.sfmr --minimal wspath=.
```

It is for a file whose home is not the directory it happens to be written from. A
ground truth checked into a repository inside its own workspace records `.`,
whether it was written there or staged elsewhere and moved in afterwards. The
value is taken as written, with `\` turned into `/` because the field is POSIX, so
nothing about it is interpreted: `wspath=.` is a file beside its workspace marker,
and `wspath=` with nothing after it records an empty value, which the format reads
as no path recorded.

`wspath` is the only key `--minimal` takes. An unknown key, a token without `=`,
an empty key and a repeated key are usage errors, the same grammar the other
`[PARAMS]` options use. The statement belongs to the save, as the rest of the
metadata part does, so the last `--minimal` in the chain that names one is what
the output records, and the step's `tool_options.transforms` entry names it. The
binding argument behind it is
`SfmrReconstruction.save(..., workspace_path=<path>)`, which needs an `operation`
because the stamp is what writes the field.

What it clears and what it keeps:

| Field | `--minimal` | Why |
|---|---|---|
| `metadata.json` `workspace.absolute_path` | **cleared** to `""` | Names one machine's filesystem, and sits in `metadata_xxh128`, so the same reconstruction written on two machines would hash differently. An empty value means none was recorded. |
| `workspace.relative_path` | recomputed by the save, from the output's directory to the workspace, as every `xform` save does, or recorded as `wspath` states it | It is how a reader finds the workspace from where the file is. |
| `workspace.contents` | kept | States which extractor and settings the features came from; `feature_prefix_dir` is how every `.sift`-reading step and the viewer's SIFT index build locate the features. |
| `tool_options` | **replaced** by `{"transforms": [...]}`, this invocation's own step list | An ordinary save *merges* its `transforms` record into the input's options, so a file accumulates the options of every operation behind it. The inherited keys describe an ancestor, which a root does not have. |
| `operation`, `tool`, `tool_version` | rewritten by the save as for any `xform` (`xform`, `sfmtool`, its version) | They describe the operation that wrote this file. |
| `version`, `feature_source`, the counts | kept, recomputed by the save | Format facts. |
| `world_space_unit` | kept when present | It states what the coordinates mean. |
| `written.json` `timestamp` | written by the save as always | Outside every section hash, so it adds nothing to the identity. |
| `derived/` | recomputed by the save, kept | Recomputable, and outside `content_xxh128` already. |
| `images/image_file_hashes` | kept | The identity of each photograph, which is what lets `--add-thumbnails` check that the photographs found are the ones reconstructed. |
| `images/thumbnails_y_x_rgb` | **dropped** | The shorthand. |
| `points3d/patch_bitmaps_y_x_rgba` | **dropped** | The shorthand. |
| `tracks/reference_observations` | kept | It names the observation each bitmap is to be rendered from, so `--add-patch-bitmaps` renders the same bitmaps back; the column is required with the patch frame. |
| `points3d/patch_u_halfvec_xyz`, `patch_v_halfvec_xyz`, `normals_xyz` | kept | Geometry: the patches keep their patch frames, so bitmaps can be rendered back onto them. |
| positions, colours, reprojection errors, tracks, keypoints, poses, cameras, image names | kept | The reconstruction itself. |

The other optional columns (`normal_confidence`, `observation_confidence`, the
observation readings and the point-constraint triple) are measurements or solve
state and are kept when
present. Nothing beyond the table is cleared: `--minimal` removes the columns
that are the size and the metadata that describes a machine or a history, not
every byte that could be recomputed. The same input written by `--minimal`
twice, to the same place relative to its workspace, by one sfmtool version, has
the same `content_xxh128` whatever machine wrote it.

### Scaling to Physical Units

#### `--scale-to-median-measurement <UNIT>`

Scales the reconstruction to `UNIT` (`mm`, `cm`, `m`, `in` or `ft`) by the median of the
scale factors its stored distance measurements give, and declares `UNIT` as its
`world_space_unit`. The measurements are resolved against the reconstruction as it stands at
this step, so earlier steps that drop points or images can change which endpoints resolve. A
measurement that gives no factor is left out with its reason; no usable measurement is an
error, and nothing is written.

See [scale-to-median-measurement-command.md](scale-to-median-measurement-command.md) for the
full specification, including the printed diagnostics and the errors.

```bash
--scale-to-median-measurement mm
```

### Alignment

#### `--align-to <other.sfmr>`

Aligns the current reconstruction to match another using a similarity transformation
(rotation, translation, scale) computed from shared images and 3D point correspondences.
The images are paired as `sfm align` pairs them, by the hash of the image file first and
then by name
([reconstruction-alignment.md](../../../core/analysis/reconstruction-alignment.md#pairing-the-images-image_pairingrs)),
and the progress line ends with the pairing's summary. No paired image is an error. The
fit is `sfm align --method points`'s: each reconstruction's tracks are triangulated again
through the other's cameras, a track seen in only one shared image is placed on the
other's patch squares, and a robust, uncertainty-weighted similarity is fitted to the
correspondences, so two reconstructions that share a single image still align when they
have patch frames
([reconstruction-alignment.md](../../../core/analysis/reconstruction-alignment.md#correspondences-by-points-cross_triangulationrs)).
The progress lines give the correspondence and inlier counts, the weighted and normalised
RMS (as `sfm align` prints them), the transform, and a `WARNING:` line for each sign that the two differ by more than a
similarity. A `sift_files` reference must be in a version 2 workspace, checked before any
step, since its keypoints are read from its `.sift` files when it carries no inline
keypoints.

```bash
--align-to ground_truth.sfmr
```

#### `--align-to-input`

Aligns back to the original input reconstruction. Useful after filtering operations
to keep the result in the original coordinate frame.

```bash
sfm xform in.sfmr out.sfmr --remove-short-tracks 2 --align-to-input
```

## Architecture

The implementation uses a `Transform` protocol:

```python
class Transform(Protocol):
    def apply(self, reconstruction: SfmrReconstruction) -> SfmrReconstruction: ...
```

Each operation is a class implementing this interface. The CLI parses arguments into an
ordered list of `Transform` objects and applies them sequentially. The reconstruction is
loaded once, transformed through the pipeline, and written once.

Click collects each repeatable option into its own tuple, which loses the order across
options, so the command reads its arguments a second time in
[`_arg_parser.py`](../../../../src/sfmtool/xform/_arg_parser.py). The command class,
`OrderedArgsCommand`, keeps the argument list Click was handed, and
`parse_xform_args` walks it with Click's token rules (see
[Option Values](#option-values)), building one `Transform` per transform option and
refusing an option it does not know. `check_against_click` then compares that walk with
Click's result: each transform option's values, in order, must equal Click's tuple for
that option, and the arguments that are not options must be the input and output paths.
A disagreement is a usage error, so an option Click accepted is never left out of the
chain.

The write is `SfmrReconstruction.save(path, operation="xform",
tool_options={"transforms": [...]})`, which stamps `operation`, `tool`,
`tool_version` and the counts, recomputes both workspace paths from the output's
location, with both directories resolved to their real locations before the
relative one is measured between them, and merges `transforms` into the
inherited `tool_options`. The stamp is `SfmrReconstruction::stamp_save` in
sfmtool-core. With `minimal=True`, set when `--minimal` is in the chain, it then
clears `absolute_path` and replaces `tool_options` through
`clear_minimal_metadata` (see [`--minimal`](#--minimal)). With
`workspace_path=<path>`, set by `--minimal wspath=<path>`, the stamp records that
path as `workspace.relative_path` and measures nothing
(see [`--minimal wspath=<path>`](#--minimal-wspathpath-stating-the-workspace-path)).

### Rust primitives behind the operations

Most operations bottom out in one of four editing primitives on
`SfmrReconstruction`, the first three in `crates/sfmtool-core/src/reconstruction/edit.rs`
and the fourth in `crates/sfmtool-core/src/reconstruction/point_subset.rs`, each of
which returns a new reconstruction:

| Primitive | Used by | Semantics |
|-----------|---------|-----------|
| `apply_se3_transform` | `--rotate`, `--translate`, `--scale`, `--scale-to-median-measurement`, `--align-to`, `--align-to-input` (invoked as `Se3Transform @ recon` from Python) | Applies a similarity to points and camera poses. Finite points get the full rotation+translation+scale; points at infinity and per-point normals are directions, so only the rotation acts (renormalized). Rig sensor translations are scaled; per-point patch `(u, v)` half-vectors rotate and scale with their point (rotation-only at infinity); patch bitmaps are pose-invariant and pass through unchanged. Per-image depth statistics scale with the transform's scale (the four observed lengths and the histogram bounds, six multiplications per image), and the histogram counts are carried, which is exact: equal buckets between scaled bounds hold every scaled depth in the bucket it was in. They are not re-derived, because the re-derivation also overwrites every per-point normal. The metadata block, `world_space_unit` included, passes through. The viewer's `Bake Transform` is this same call ([bake-transform.md](../../../gui/edits/bake-transform.md)). |
| `subset_by_image_indices` | `--include-range`, `--exclude-range`, `--include-glob`, `--exclude-glob`, `--include-by-distribution` (via `xform/_filter_by_image_range.py`); also `sfm to-colmap-bin --range`, `sfm to-nerfstudio --range`, and `sfm panorama` source subsetting | Keeps the listed images (in order), drops observations of removed images, sorts each point's kept observations by their new image index (so a reordered list keeps the tracks sorted by point then image, each per-observation column and reference observation moving with its observation), and prunes rig frames with no surviving image (remapping frame indices). With `drop_orphaned_points=true` (the xform filters' mode), points with zero remaining observations are removed and point IDs remapped contiguously. Works for both `sift_files` and `embedded_patches` reconstructions: the per-observation feature index or inline keypoint is filtered with the tracks. |
| `filter_points_by_mask` | `--remove-isolated`, `--remove-short-tracks`, `--remove-narrow-tracks`, `--remove-large-features` (`xform/_point_filters.py`), `--filter-by-reprojection-error`, `--filter-by-zncc-self-similarity-radius`, `--filter-by-patch-size` | Keeps points where the boolean mask is true, filters their observations, and remaps point IDs contiguously. Images, cameras, and rig data are unchanged. Works for both `sift_files` and `embedded_patches` (inline keypoints are filtered in lockstep); per-point patch rows follow their point. |
| `filter_observations_by_mask` | `--select-points` (`xform/_select_points.py`), with the masks `select_point_subset` returns | Keeps the points one mask marks and the observations the other marks, an observation of a dropped point going with it, and remaps point IDs contiguously. Every per-point and per-observation column moves with its point or observation; images, cameras and rig data are unchanged. A point that lost an observation has its RMS reprojection error scored again, from the inline keypoints or else the `.sift` files, and the depth statistics are recomputed. |

## Usage Examples

```bash
# Clean and align reconstruction
sfm xform raw.sfmr clean.sfmr \
  --remove-short-tracks 2 \
  --remove-isolated 3.0,median \
  --filter-by-reprojection-error 2.0 \
  --align-to ground_truth.sfmr

# Transform to world coordinates
sfm xform model.sfmr world.sfmr \
  --rotate 1,0,0,90deg \
  --translate 0,0,-5

# Iterative refinement
sfm xform raw.sfmr refined.sfmr \
  --remove-short-tracks 2 \
  --bundle-adjust \
  --filter-by-reprojection-error 2.0 \
  --remove-isolated 2.5,median \
  --scale 0.01

# Filter by image range and clean up
sfm xform full.sfmr subset.sfmr \
  --include-range 10-50 \
  --remove-short-tracks 2

# Filter, optimize, then scale to physical units
sfm xform input.sfmr output.sfmr \
  --remove-short-tracks 2 \
  --bundle-adjust \
  --scale-to-median-measurement mm

# Keep only the left fisheye of a 360° rig and clean up
sfm xform rig.sfmr left_only.sfmr \
  --include-glob "*fisheye_left*" \
  --remove-short-tracks 1

# The smallest file for a repository, with the thumbnails kept
sfm xform ground_truth.sfmr published/ground_truth.sfmr --minimal --add-thumbnails

# The same for a file checked in inside its own workspace, which records the
# workspace it sits in rather than the path it was written from
sfm xform candidate.sfmr ws/ground_truth.sfmr --minimal wspath=.

# Upgrade SIMPLE_RADIAL → RADIAL so bundle adjustment can refine k2

sfm xform input.sfmr refined.sfmr \
  --camera-model RADIAL \
  --bundle-adjust

# Drop each image's principal-point offset and solve one principal point per
# camera instead
sfm xform input.sfmr refined.sfmr \
  --drop-image-adjustments parameters=principal_point \
  --bundle-adjust principal_point=on
```
