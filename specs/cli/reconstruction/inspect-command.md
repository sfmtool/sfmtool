# `sfm inspect` Command

`sfm inspect` prints a summary of one sfmtool file (`.sfmr`, `.sift`,
`.matches`, `.camrig`) or image, explains a single 3D point given its `pt3d_`
id, or renders chosen points as a patch-strip image for judging their quality.
The file type is determined by extension. Without `--verbose` it prints a
compact label/value block; with `--verbose` it prints the full detail available
for that type.

For deep-analysis reports on a `.sfmr` reconstruction (covisibility graph,
frustum intersection, depth ranges, per-image metrics), use `sfm analyze`
(see `specs/cli/reconstruction/analyze-command.md`).

## Command Syntax

```bash
sfm inspect <PATH> [--verbose / -v]
sfm inspect <POINT_ID> [WORKSPACE] [--verbose / -v]
sfm inspect --strips <FILE.sfmr> [POINT ...] [-o OUT.png] [--strips-views N] [--context FRACTION]
```

`PATH` is a single file. A second path is taken as `WORKSPACE` and rejected
(see below), and a directory is rejected with the same `file not found` error
as a missing path.

`POINT_ID` is a 3D point reference of the form `pt3d_<hash>_<index>` (as shown
by the GUI and by verbose reconstruction reports — see the [Point ID section in
the sfmr format spec](../../formats/sfmr-file-format.md#point-id-portable-3d-point-references)).
The optional second argument `WORKSPACE` is a directory used to locate the
source `.sfmr`; its nearest ancestor containing `.sfm-workspace.json` (itself
included) is the workspace searched, and when there is none the directory itself
is searched. `WORKSPACE` defaults to the current directory, and is only valid
with a point ID (an error with a file `PATH`).

## Supported File Types

| Extension | Type | What is read |
|-----------|------|--------------|
| `.sfmr` | Reconstruction | Metadata, the image readings and the integrity check (default); the full reconstruction (verbose) |
| `.sift` | Feature file | Metadata, the image readings and the integrity check |
| `.matches` | Feature matches | Metadata and the integrity check (default); the full match data (verbose) |
| `.camrig` | Camera rig | Metadata and the integrity check (default); the full rig (verbose) |
| `.png` `.jpg` `.jpeg` `.tif` `.tiff` `.bmp` | Image | Image dimensions; the camera pycolmap infers from EXIF and the image readings of the decoded pixels (verbose) |
| `pt3d_<hash>_<index>` | 3D point | The content hashes of the workspace's `.sfmr` files, then the matching reconstruction (see below) |

An unsupported extension is rejected with a message listing the supported
types.

## 3D Point IDs

`sfm inspect pt3d_<hash>_<index>` resolves a point reference to its 3D point.
The `.sfmr` file is located by matching `<hash>` (the first 8 hex chars of the
file's `content_xxh128`) against the content hashes of the `.sfmr` files in the
workspace — searched in the order the format spec prescribes: the `sfmr/`
subdirectory first, then the workspace root, then the rest of the tree (hidden
directories skipped). Each candidate's hash is read by decompressing only
`content_hash.json.zst` (`read_sfmr_content_hash`), not the full reconstruction.
A missing match, or an index beyond the file's point count, is a clear error.

- **Default summary** — point ID, source file, finite (`w = 1`) vs at-infinity
  (`w = 0`), position/direction, color, reprojection error, observation count.
  Uses only the loaded reconstruction (no `.sift` needed).
- **Verbose** — the full triangulation analysis, which
  re-derives the point's observation rays from its observed pixels (the
  inline keypoints of an `embedded_patches` file, or of a `sift_files` one
  that carries them; otherwise the workspace `.sift` files, which must then be
  present): the point-or-bearing verdict at the reconstruction's
  measured noise level and the default threshold, with the depth score,
  midpoint bound, bearing cost and the plain least-squares fit's likelihood
  ratio beside it (`no verdict` when no level can be measured or the point has
  fewer than two usable rays); then the diagnostics: triangulated point and
  depth, condition number and eigenvalues, in-front flag, inverse-depth z-score
  (and σ), `resolvable_distance` against the camera extents, observing-camera
  baseline span, ray spread (the largest angle of a ray from the mean viewing
  direction, `max_angle_from_mean_deg`), and a per-observation list with each
  ray's incidence angle off the optical axis (flagging the near-fisheye-edge
  observations) and, for a `sift_files` file, its feature index.

  The analysis is `SfmrReconstruction::inspect_point` in
  [`point_inspect.rs`](../../../crates/sfmtool-core/src/analysis/point_inspect.rs),
  bound to Python as `SfmrReconstruction.inspect_point`. Its verdict is the
  point-or-bearing test that reclassification, discovery and the bench decide
  with (see
  [`specs/core/reconstruction/batch-triangulation-api.md`](../../core/reconstruction/batch-triangulation-api.md)
  § "Point or bearing"). It returns an `InspectPointError`, which the binding
  raises as `IndexError` for a point index past the points, `ValueError` for a
  reconstruction whose columns disagree with each other, `OSError` for a
  `.sift` file that cannot be read, and `InterruptedError` for a cancelled
  `progress`. The noise level the verdict uses is measured over the whole
  reconstruction, so on a large one, or one whose `.sift` files must be read,
  the command prints on stderr every 5 s how many images it has read or
  observations it has measured.

## Point Strips (`--strips`)

`sfm inspect --strips <FILE.sfmr> [POINT ...]` renders a chosen set of 3D points
as a patch-strip montage for visually evaluating point quality. `TARGET` is the
`.sfmr`; every remaining positional argument is a **point spec**, and the points
are rendered as montage rows **in the order listed**. Each row is laid out, from
the left:

1. a **label panel** — the point's `pt3d_<hash>_<index>` id, finite (`w=1`) vs
   `infinity` (`w=0`), the mean pairwise NCC (`NCC`) of its observation patches,
   the triangulation angle (`a`, finite points only), and `shown/total` views;
2. the **reference patch** — the stored per-point patch bitmap when the recon
   carries one with a texel whose alpha is above `0` (the un-blended RGB
   patch, a texel whose alpha is `0` drawn black whatever its colour bytes
   hold, since it carries no colour, with the bitmap's alpha channel shown as
   a grayscale tile beside it), otherwise the cross-view consensus: at each
   sample, the mean of the point's per-view core tiles ([Tiles](#tiles)) over
   the views whose tile carries image data there, black where none does;
3. the **observation strip** — one tile per observing view, the point's patch
   as that view shows it ([Tiles](#tiles)), padded with surrounding context and
   a border at the patch extent (see `--context`). Each tile is labeled with the image
   index (top) and, at the bottom, that observation's per-view NCC against the
   other views (`n`) and its reprojection error in pixels (`e`). Each tile also
   carries a **view-obliquity marker**: a magenta line from the patch-extent box
   centre to a dot, where the centre is a fronto-parallel view (camera on the
   surface normal) and the dot reaches the box edge as the view grazes the surface
   (90° off the normal). The dot is the unit vector from the patch centre toward
   that view's camera, projected onto the patch tangent plane, so its length and
   direction show how oblique — and thus how foreshortened/distortion-prone — that
   view of the surfel is. Points at infinity carry no marker.

### Tiles

Every tile, here and in [`sfm compare --strips`](compare-command.md#side-by-side-patch-strips---strips),
is rendered in the point's patch frame: its stored frame in an
`embedded_patches` reconstruction, the one `PatchCloud.from_reconstruction`
builds for a `sift_files` one, or the frame a normal refinement left it with
([Feature source](#feature-source)). The tile's columns step along the frame's
`u` and its rows along `-v`, so the frame's in-plane rotation is the tile's.
A tile is `OrientedPatch.render_view_tile` of that frame in the view's
photograph, at the patch's own position (no keypoint anchor), `32` samples a
side, one bilinear sample per texel (`sampler="bilinear"`).

For a point with a measured patch surface
([core/reconstruction/patch-surface.md](../../core/reconstruction/patch-surface.md)),
each view's tile is rendered through the surface that view's observation sees,
`BitmapSurface.of_observation(recon, point, observation)` passed as
`surface=`: each sample is the photograph where its place on the surface
projects, and a sample at an excluded texel or at one the observation's
visibility bits mark unseen carries no image data and is black, as a sample off
the photograph is. An unmeasured point, and every point of a reconstruction
that holds no patch surface, renders the flat square of its frame.

With context (`--context` here, `--strips-context` in `sfm compare`), the tile
is the frame widened about its centre (`OrientedPatch.with_half_extent`) and
rendered flat at the same sampling, and for a measured point the patch's own
square in its middle is replaced by its render through the surface, which lines
up with the flat render sample for sample. The surface's heights cover only the
patch's square, so around it the tile continues the plane they are stated
against, as SfM Explorer's Track View hover view does. The context side is the
patch's `32` plus the same margin on each side, so a requested side that
differs from `32` by an odd number is rounded down by one.

The NCC between two views' tiles (`n` per view, `NCC` per point) is the
Gaussian-weighted NCC over the samples of the patch's own square that both
tiles carry image data at, the mean over the colour channels; a sample at an
excluded or unseen texel, or off the photograph, in either tile takes no part.
A point's `NCC` is the mean over its pairs of views that share such a sample,
and a view's `n` the mean over its pairs; with no such pair it is `nan`. A
stored bitmap takes no part in the NCC.

### Point specs

Each spec is either:

- a **point id** `pt3d_<hash>_<index>` — its `<hash>` must match this
  reconstruction's content hash (the first 8 hex chars of `content_xxh128`);
  a mismatch is an error (the point id belongs to a different `.sfmr`); or
- a **point-index range expression** — `5`, `5-12`, `1,4,7`, … (the same
  `RangeExpr` grammar used by `--range` elsewhere), naming point indexes directly.

Indexes are kept in listed order and de-duplicated. An index beyond the
reconstruction's point count is an error.

### Feature source

- **`sift_files`** — first converted to `embedded_patches` (the minimal
  `--to-embedded-patches` bridge: mean-viewing patch frames, keypoints copied
  from `.sift`, at the strips' own size of 5 feature sizes edge to edge rather
  than the embedded-patch default of 15), then **only the listed finite
  points** are turned to their
  grown-plane normals by the op `refine_all_normals`, with the normal op
  `grown_plane_normal` and `point_indexes` those points
  ([core/bench/refine-normals.md](../../core/bench/refine-normals.md) §
  "Python binding"), on its default settings. It prints `--strips: turned T of
  N normals, mean agreement A`, with `A` the report's `mean_agreement` (`n/a`
  when no turned point has one). The converted value stores no bitmaps, so
  the run renders none, but it writes each turned point's reference
  observation; the command then renders those points' bitmaps there, at the
  turned frame (`PatchCloud.render_bitmaps(..., referenced_only=True)`), and
  shows them as the reference patch. A listed point the run leaves unchanged
  (no view joined the plane, a large turn on weak evidence, a refused point)
  keeps its mean-viewing normal and shows the cross-view consensus. When the
  run refuses the reconstruction as a whole, the command keeps the converted
  normals, prints `--strips: kept the stored normals (<reason>)` and renders
  them. The keypoint-preserving conversion gives the run the keypoints it
  trusts. Reads the workspace `.sift` files and source images.
- **`embedded_patches`** — rendered as stored (no conversion or refinement); the
  stored patch frames and bitmaps are used directly.

### Photographs

The strips read their photographs through one `PhotographCache` the run makes
with the default budgets, as the viewer reads them. A `sift_files`
reconstruction's photographs are all read once, with
`ImagePyramidSet.read(recon, cache=…)`, for the refinement, the bitmaps and the
strips; an `embedded_patches` one reads only the photographs its listed points
are seen in, each when a strip first renders a view of it, with
`ImagePyramidSet.read([path], cache=…)`. A strip samples a photograph with
`OrientedPatch.render_view_tile(…, set, image_index=…)`. A photograph out of core, one
in a workspace with a side over 1536 px and no side of 1 px, is read from its mipmap, made first
when it is missing or stale ([mipmaps.md](../../core/camera/mipmaps.md)). In core the pixels are those of
`sfmtool.fileio.read_image_rgb`, so the montage is the one rendered from whole
decoded arrays, byte for byte. Once the strips are rendered the command prints
the cache's whole decodes, mipmaps made and budget, and, when it decoded the
in-core photographs more times than there are of them, the line saying so,
both as
[`sfm cluster-patches`](../image-feature/cluster-patches-command.md#process)
prints them, after `--strips: ` (`--strips: Photographs: 17 whole decodes, 0
mipmaps made, cache budget 15.9 GiB`).

See `specs/core/patch/sift-to-patch-reconstruction.md` for the conversion.

### Points at infinity

A listed point at infinity (`w=0`) is rendered via its patch frame, the
tangent-sphere infinity patch the format stores for it; its reference patch is the
cross-view consensus (the refiner does not adapt infinity normals, so no bitmap
is produced).

### Options

- `-o` / `--output` — output image path (default: `<stem>_strips.png` in the
  current directory). Its extension names the format, one that is not written
  is refused first ([Output paths that cannot be
  written](../README.md#output-paths-that-cannot-be-written)), and missing
  directories are made.
- `--strips-views N` — cap the observation tiles (views) per point (`0` = all;
  default 8). When capped, an evenly-spaced representative subset is shown and
  the label reports `shown/total`.
- `--context FRACTION` — pad each per-observation tile with `FRACTION` of extra
  field of view around the patch (default `1.0`, i.e. +100%), drawing a green
  border at the patch extent; NCC is still scored on the inner patch only. `0`
  renders tight, borderless tiles. The reference patch always renders tight (no
  context), sized to match the boxed patch region in the observation tiles.

`-o` / `--strips-views` / `--context` are rejected unless `--strips` is given,
even when the value given equals the default.

A listed point with no observations is skipped, and a line says how many were.
When none of the listed points can be rendered, no image is written, a line says
so, and the command still exits 0.

## Integrity

For the four sfmtool formats, the matching `verify_*` function runs and the
result appears as an `Integrity:` line (`OK` or `FAILED`). When verification
fails, the error messages are printed and the command exits non-zero. Image
files have no integrity check.

## Default Summary

The default output is a compact label/value block. The fields per type:

- **`.sfmr`** — format version, operation (tool + version), image / camera /
  3D point / observation counts, rig counts (if present), integrity. When the
  reconstruction holds any points at infinity (`w == 0`), the 3D point count is
  annotated with how many are at infinity (e.g. `206,413  (105,773 at
  infinity)`), read from the format's stored `infinity_point_count`. Two lines
  say whether the file carries its heavy optional columns, since a file's size
  and whether a viewer will need the photographs both turn on them:
  `Thumbnails: yes` or `no`, and `Patch bitmaps: 24x24` (the stored
  resolution) or `no`. A third, `Patch surfaces: 24x24` (the resolution of the
  height field) or `no`, says whether the file holds patch surfaces, the mode
  `sfm xform --to-patch-surfaces` converts a reconstruction into
  ([xform-command.md](xform/xform-command.md#--to-patch-surfaces)). All three
  are read off the archive's entry names, which pin them, so nothing is
  decompressed. Where any patch has a
  [parent](../../formats/sfmr-file-format.md#points3dpatch_parent_point_indexesnuint32zst-version-23-with-the-patch-frame),
  a `Patches with a parent: 1,234` line gives how many have; a file with no
  link has no such line. An `Image readings` line gives the
  smallest, median and largest image sharpness and the conversion they were
  measured through (see [Image readings](#image-readings)). A file that
  stores [edges](../../formats/sfmr-file-format.md#edges-annotationsedge)
  has an `Edges` line before the integrity line, with the number of edges,
  the number of vertices they have together and the number of images those
  vertices are in, as in `Edges: 3 edges, 7 vertices in 4 images`. It prints
  no tangent and no side flag. A file that stores none has no such line.
- **`.sift`** — format version, image name and dimensions, feature count,
  feature tool, the image readings, integrity. The readings are four lines,
  `Sharpness`, `Gradient structure tensor` (`Exx`, `Eyy`, `Exy`), `Axis
  ratio` and `Coherence`. A file the readers refuse is refused with the
  reader's message: a version 1 file, with a message that names sfmtool 0.4.1
  as the last release that reads it, and a file with no `image_to_gray` or
  whose stored readings no image reads (a value that is not finite, or a
  negative sharpness, `Exx` or `Eyy`)
  ([sift-file-format.md § Implementations](../../formats/sift-file-format.md#implementations)).
- **`.matches`** — format version, matching method (tool + version), image
  count, then for a pairwise file the image-pair and match counts, or for a
  file whose backbone is clusters a `Backbone` line reading `clusters`, the
  cluster and cluster-member counts and whether cluster patches are stored;
  then whether two-view geometries are present, and integrity.
- **`.camrig`** — format version, name, rig type, sensor / camera counts,
  integrity. A file whose `metadata.json` the readers refuse is refused with
  the reader's message: a version 1 file, with a message that names sfmtool
  0.4.1 as the last release that reads it
  ([camrig-file-format.md § Format versions](../../formats/camrig-file-format.md#format-versions)),
  and a file with no sensors or no cameras, a `rig_attributes` that is not a
  JSON object, or a `spherical_tiles` rig without its four keys
  ([camrig-file-format.md § Implementations](../../formats/camrig-file-format.md#implementations)).
- **image** — format, dimensions, file size.

## Verbose Output (`--verbose` / `-v`)

- **`.sfmr`** — the full reconstruction report: metadata (including the
  operation's recorded **tool options** — the ordered `transforms` list for
  `xform`, solver flags for `solve`, etc.), workspace, per-camera parameter
  tables (the shared camera's parameters, with an `Adjusted per image:` line
  naming `focal`, `principal_point`, `radial_bspline` and `rolling_shutter` as
  the camera's `per_image_adjustments` lists them, for a camera whose images
  carry intrinsic adjustments, and a `Rolling-shutter scanlines: ROWS` or
  `COLUMNS` line for a camera with a scanlines setting), rig
  configuration, 3D point statistics with histograms, reprojection
  error, per-point depth-reliability diagnostics (inverse-depth z-score and
  condition number) followed by the point-or-bearing counts described below,
  observation statistics (the least, greatest, mean and median observations
  per point, then a histogram of track lengths), nearest-neighbor distances.
  The position range (the X, Y and Z ranges and histograms) and the
  nearest-neighbor distances are over the finite points only, since a point at
  infinity has a direction and no position. When the reconstruction holds
  points at infinity, both headings say how many were left out, as in
  `Position range (14 at infinity left out):`. When every point is at infinity
  the range reads `Position range: none, every point is at infinity`; a
  reconstruction with no points has no 3D point statistics section. With two or
  more points of which fewer than two are finite, the distances read `Nearest
  neighbor distances: none, fewer than two points are finite`; a
  reconstruction of a single point has no distances section. The reprojection
  error and the observation statistics are over every point.
  The 3D point count carries the same `(N at infinity)` annotation as the
  default summary when any points at infinity are present, and the
  `Thumbnails`, `Patch bitmaps`, `Patch surfaces` and, where any patch has
  one, `Patches with a parent` lines appear under the reconstruction
  summary, which also gives the mean observations per point and then, for a
  reconstruction that stores edges, the default summary's `Edges` line. Its
  `Image paths:` block groups the image names into numbered sequences, such
  as `images/dino_dog_toy_%02d.jpg (85 files, sequence 1-85)`, written with
  `/` on every platform, as the image names are. The median of
  an even count of points is the mean of the middle two, so it can end in
  `.5`. After the rig
  configuration an `Image readings:` block gives the conversion, the
  sharpness's smallest, median and largest value, a 32-bucket histogram of the
  sharpness and the five least sharp images by name, least sharp first; the
  same summary of a reconstruction that holds no readings, such as one a solve
  has built and not yet saved, prints `Image readings: none` instead. An empty
  absolute workspace path, which means none was recorded (as `sfm xform
  --minimal` writes), prints as `(none recorded)`.

  A camera whose images vary the radial correction or the rolling-shutter
  rates gets a line for each giving its size in pixels over the camera's
  images, the median and the maximum of each image's absolute value. A camera
  varies a correction when `SfmrReconstruction.varied_image_adjustments` names
  it: when its `per_image_adjustments` lists it or one of its images holds a
  non-zero value of it, so these lines appear for a camera whose images hold
  values its `Adjusted per image:` line does not list:

  ```text
      Radial correction at the spline domain end: median 0.81 px, max 3.66 px over 17 images
      Rolling-shutter displacement at the bottom edge centre: median 1.30 px, max 2.80 px over 17 images
  ```

  The radial correction's size is `f_i·e_i1`, the image's correction
  `Δδ_i(ρ_max) = e_i1` at its camera's spline domain end, in focal units,
  times the image's own focal
  ([sfmtool-camera-models.md § Per-image radial
  correction](../../formats/sfmtool-camera-models.md#per-image-radial-correction)).
  The rolling shutter's is how far the image's rates move the pixel at the
  centre of the edge whose scanlines are read farthest from the scanline
  through the camera's principal point: the bottom edge's centre `(width/2,
  height)` for `ROWS` when the principal point is in the top half or on the
  middle, else the top edge's, and the right or left edge's centre for
  `COLUMNS`. It is measured through the camera model rather than by its
  formula: the pixel is turned into a ray through the image's intrinsics
  without its rates (`CameraIntrinsics.with_adjustment` with the image's other
  fields) and projected back through `image_intrinsics(i)`, which has them. An
  image with zero rates counts as 0 px. A camera with no scanlines setting,
  whose rates the format then requires to be zero, gets no rolling-shutter
  line. The sizes are
  `image_correction_sizes` in
  [`_correction_sizes.py`](../../../src/sfmtool/analyze/_correction_sizes.py),
  which `sfm analyze --metrics` lists per image
  ([analyze-command.md](analyze-command.md#per-image-quality-metrics---metrics)).

  The point-or-bearing counts are the short form of `sfm analyze
  --depth-reliability`'s second part (see
  [analyze-command.md](analyze-command.md) § "Depth Reliability"): the
  likelihood-ratio test of
  [batch-triangulation-api.md](../../core/reconstruction/batch-triangulation-api.md)
  § "Point or bearing" run over every point at the measured reprojection noise
  and the default threshold, compared with how each point is stored. Nothing
  is fitted and nothing in the file changes; the disagreements are what
  `sfm xform --classify-points-at-infinity` would change, less the points it
  declines to (see [analyze-command.md](analyze-command.md)). While the test
  runs longer than 5 s, it prints on stderr every 5 s how many images it has
  read, or how many observations or points it has handled. On the
  [Kerry Park ground truth](../../../test-data/images/kerry_park/kerry_park_ground_truth_v01.sfmr)
  with its finite points 298, 294 and 295 stored as bearings, the copy
  described in [analyze-command.md](analyze-command.md) § "The point-or-bearing test":

  ```
    Point or bearing (likelihood-ratio test, threshold 25):
      Noise level: 0.2149 px, measured over 3,522 observations of finite points, 0 excluded as outliers
      Finite points called bearings: 0 of 379 scored
      Points at infinity called finite: 3 of 12 scored (points 298, 294, 295)
  ```

  On the file as stored the last two lines read `0 of 382 scored` and `0 of 9
  scored`, at 0.2142 px over 3,571 observations.

  The counts are out of the scored points; a point with fewer than two usable
  rays is in neither. The promoted points are named by index, highest depth
  score first, up to five. A reconstruction with no observation of a finite point, or whose
  `.sift` files cannot be read, prints `Point or bearing: unavailable` and the
  reason instead. `inspect` takes no override; `analyze` does.

- **`.sift`** — adds image file size and hashes, feature tool and content
  hashes, feature tool options, for a version 2 file an `Image to gray` line
  with the conversion its readings were measured through, and the top 5
  features by size.
- **`.matches`** — adds timestamp, workspace, matching options, a cluster-size
  histogram (cluster backbone only), matches-per-pair and descriptor-distance
  histograms, and two-view-geometry inlier statistics. For a cluster backbone
  the pairs are derived from the clusters and labeled `Matches per pair
  (derived)`; they carry no descriptor distances, so that histogram is
  omitted.
- **`.camrig`** — adds `rig_attributes`, content hash, and per-camera details.
- **image** — adds the pycolmap EXIF-inferred camera (model, dimensions,
  focal length), then the image readings of the photo itself: the file is
  decoded with `sfmtool.fileio.read_image_rgb` and read by
  `sfmtool.sift.image_readings_from_rgb`, the computation a `.sift` writer
  makes. The conversion is the workspace's when the image is inside one (its
  nearest ancestor with `.sfm-workspace.json`), as `recorded_image_to_gray`
  reads it from the workspace's `feature_tool` and `feature_options`, and
  otherwise the `sfmtool` feature tool's default, `tool_image_to_gray("sfmtool")`.
  The block's heading says which (`Image readings (the workspace's
  conversion):` or `Image readings (default conversion, no workspace):`), and
  its lines are `Conversion` and the four reading lines a `.sift` summary
  prints. A workspace file that cannot be read, or an image that cannot be
  decoded, prints `Image readings: unavailable (<reason>)`.

## Image readings

The readings are the per-image sharpness and gradient structure tensor of
[sift-file-format.md](../../formats/sift-file-format.md#sharpness), which a
version 2 `.sift` file records and a `.sfmr` file copies for each image. A
`.sfmr` file below version 16 is refused with the reader's message, which
names sfmtool 0.4.1 as the last release that reads it
([sfmr-file-format.md § Format versions](../../formats/sfmr-file-format.md#format-versions)).
A conversion prints as its formula, followed by `, rounded to N bits` when it
has a `quantize_bits`.

For one image, a `.sift` file or an image file, the lines are, for the first
image of `seoul_bull_sculpture`:

```text
Sharpness:                 0.01365
Gradient structure tensor: Exx 0.0008609, Eyy 0.001159, Exy -2.358e-05
Axis ratio:                0.297
Coherence:                 0.149
```

and a reconstruction's verbose block is, for a copy of that dataset's ground
truth:

```text
Image readings:
  Conversion: 0.2126*R + 0.7152*G + 0.0722*B
  Sharpness: min 0.01169, median 0.01727, max 0.023
    Sharpness distribution:
      ▂▂   ▂▂ ▂   ▂  █ ▅▂        ▂▂▂ ▅
      0.01169                    0.023
  Least sharp 5 images:
    0.01169  seoul_bull_sculpture_03.jpg
    0.01211  seoul_bull_sculpture_02.jpg
    0.01365  seoul_bull_sculpture_01.jpg
    0.01394  seoul_bull_sculpture_04.jpg
    0.01483  seoul_bull_sculpture_11.jpg
```

The axis ratio `|log(Exx / Eyy)|` and the coherence
`sqrt((Exx − Eyy)² + 4·Exy²) / (Exx + Eyy)`, with the natural logarithm, are
the `axis_ratio` and `coherence` of the image's `sfmtool.sift.ImageReadings`,
made from a `.sift` file's stored readings or measured from an image file
([sift.md](../../core/features/sift.md), `ImageReadings::axis_ratio` and
`ImageReadings::coherence`), printed to three decimals. They are two of the
values the format spec has a reader derive from the tensor
([§ Gradient structure tensor](../../formats/sift-file-format.md#gradient-structure-tensor)),
and the two that the format's
[measurements](../../formats/sift-file-format-measurements.md) found to pick
out blur along one direction that the sharpness misses. The axis ratio prints `inf` when exactly one of `Exx` and
`Eyy` is 0 and `n/a (flat image)` when both are; the coherence of a flat image
is 0. None of the four is a verdict: the format gives no threshold, because the
readings depend on scene content, so a number means something only against the
other images of the same capture.

For that reason a reconstruction's report gives the spread over its images
rather than any one image's value, and the verbose report names the least
sharp ones, the frames to look at first for blur. The derived values are
printed only for a single image; a reconstruction's report gives only the
sharpness.

## Usage Examples

```bash
# Compact summary of a reconstruction
sfm inspect sfmr/solve_001.sfmr

# Full reconstruction report
sfm inspect sfmr/solve_001.sfmr --verbose

# Inspect a feature file
sfm inspect image_001.sift -v

# Inspect a matches file
sfm inspect matches/exhaustive.matches

# Inspect a camera rig
sfm inspect tiles.camrig

# Inspect an image
sfm inspect photo.jpg -v

# Render chosen points as a patch-strip montage
sfm inspect --strips sfmr/solve_001.sfmr 0-9 pt3d_220747a8_96414 -o strips.png
```

## Testing

- [`tests/test_inspect.py`](../../../tests/test_inspect.py) — the default and
  verbose summaries of each file type, the image readings of a version 2
  `.sift`, a `.sfmr` and a reconstruction without readings, and an
  image inside and outside a workspace, the point-ID summary and its verbose
  triangulation analysis (on a `sift_files` and an `embedded_patches` file),
  the point-or-bearing counts, the position range and nearest-neighbor
  distances with points at infinity and with too few finite points, and the
  argument errors.
- [`tests/rust_bindings/reconstruction/test_patch_parents_rust_bindings.py`](../../../tests/rust_bindings/reconstruction/test_patch_parents_rust_bindings.py)
  — the `Patches with a parent` line in both summaries of a file with links,
  and its absence in those of a file with none.
- [`tests/test_cli_inspect_strips.py`](../../../tests/test_cli_inspect_strips.py)
  — point-spec parsing, the `--strips` montage, the rejection of the strips
  options without `--strips`, the obliquity marker geometry, and on a
  `sift_files` reconstruction the grown-plane refinement of the listed points
  (their turned normals and bitmaps, the agreement line, and a refused run
  keeping the stored normals).
- [`tests/test_strips_photographs.py`](../../../tests/test_strips_photographs.py)
  — the photographs read through the run's cache: every one for a
  `sift_files` reconstruction and only those its listed points are seen in
  for an `embedded_patches` one, each montage in core the one whole decoded
  arrays render, byte for byte, and, with the photographs enlarged to 1080 x
  1920 so they are out of core, every mipmap made and no photograph decoded
  whole; and the same for `compare --strips`, both
  reconstructions reading through the one cache, and the line counting the
  whole decodes of both workspaces' photographs when they are in two
  workspaces.
