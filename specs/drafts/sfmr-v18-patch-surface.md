# `.sfmr` Version 18: Patch Surface

**Status:** Draft. An amendment to
[formats/sfmr-file-format.md § Patch surface](../formats/sfmr-file-format.md#patch-surface-optional-version-18),
which defines `.sfmr` version 18's optional patch surface and which the
format crate and `sfmtool.fileio` read, write and verify, and of
[core/reconstruction/patch-surface.md](../core/reconstruction/patch-surface.md),
which says how the in-memory reconstruction holds it and keeps, resamples or
leaves unmeasured each patch through every edit. This draft holds what that
version still owes and is not built. Open questions are at the end.

Amends: [formats/sfmr-file-format.md](../formats/sfmr-file-format.md)
(version 18), under [formats/format-versions.md](../formats/format-versions.md).
Related: the [masked-plane normal](../core/bench/masked-plane-normal.md)
§ "The measured patch surface" is the producer of this data in the tree.
[sharper-patch-bitmap.md](sharper-patch-bitmap.md) decides that the stored
bitmap is the reference observation's render.

## What is built and what is not

The format spec defines the three entries, the two keys, the per-point
status (unmeasured or measured), the texel grid, the codes and their curve,
the position of a texel in space, the visibility bits and their packing, the
validity rules, the hash slots and the minimal-file rule, and `sfm ws
upgrade` converts version 16 and 17 files by load and save. The format crate
and `sfmtool.fileio` read, write and verify the three. The in-memory
reconstruction holds them (`PointSet::patch_surface`), Python reads them and
replaces them through `clone_with_changes`, and every edit keeps an
unmeasured patch unmeasured and a measured patch's rows, resamples them into
a frame that moved, or leaves the patch unmeasured where too little of it is
left. A measured point's stored bitmap is the colour of its surface as its
reference observation shows it, with no colour at its excluded texels and at
the texels the reference does not see
([formats/sfmr-file-format.md § `points3d/patch_bitmaps_y_x_rgba`](../formats/sfmr-file-format.md#points3dpatch_bitmaps_y_x_rgbanrr4uint8zst-optional)),
rendered through the surface
([core/patch/patch-cloud.md § Through a patch surface](../core/patch/patch-cloud.md#through-a-patch-surface)),
and each of its observations' readings is read on that observation's render
through the surface, over the included texels its visibility bits mark seen
([formats/sfmr-file-format.md § A measured point](../formats/sfmr-file-format.md#a-measured-point)),
by every writer, a commit from the bench included, whose evaluation renders
and reads a track through the measured surface it carries
([core/bench/editable-track.md § The patch surface](../core/bench/editable-track.md#the-patch-surface)),
and SfM Explorer's Track View draws each row's tile, and the tile in its
hover view, through the same surface
([gui/track-view.md § The patch surface](../gui/track-view.md#the-patch-surface)).
Member coherence renders a measured track's members through the surface,
and the reference-view rule, wherever it picks with no row given (the bench's
evaluation and bitmap render, the writers' render of a point with no stored
reference, Track Table's picks), ranks the views' tiles through the surface
with those pair readings, so its pick is among the tiles the bitmap can be
([core/patch/reference-view.md](../core/patch/reference-view.md),
[core/patch/member-coherence-validation.md](../core/patch/member-coherence-validation.md)).
Every render through the surface chooses its sampler from the Jacobian of
the map through it
([core/camera/image-warping.md § Choosing the sampler per view](../core/camera/image-warping.md#choosing-the-sampler-per-view)).
The masked-plane normal, run over a reconstruction that holds patch surfaces
(`bench::refine_normals` with it as the step, and so the viewer's *Refine All
Normals ▸ Masked Plane* and `sfm xform --refine-normals method=masked_plane`),
measures each point's surface from its cells and stores it measured, and on a
bench track (Track View's *Masked Plane Normal*, the wire's
`fit_bench_track_normal`, `sfmtool.bench.masked_plane_normal`) it puts the
surface on the track, which carries it, stated against the frame it was
measured in, to the commit that writes it; over a reconstruction that holds
none it measures none
([core/bench/masked-plane-normal.md § The measured patch surface](../core/bench/masked-plane-normal.md#the-measured-patch-surface),
[core/bench/editable-track.md § The patch surface](../core/bench/editable-track.md#the-patch-surface)).
Every other normal step measures no surface, so wherever it answers, on a
bench track or in `bench::refine_normals`, it leaves a measured point
unmeasured, the flat square of the frame it answered with, and its bitmap
and readings are that square's
([core/bench/editable-track.md § Estimating the normal](../core/bench/editable-track.md#estimating-the-normal)).
A reconstruction is converted into patch surfaces, every point unmeasured,
and out of them by `SfmrReconstruction::to_patch_surfaces` and
`drop_patch_surfaces`, which `sfm xform --to-patch-surfaces` and
`--drop-patch-surfaces`, SfM Explorer's *Convert to Patch Surfaces* and *Drop
Patch Surfaces* and the wire's `convert_to_patch_surfaces` and
`drop_patch_surfaces` call
([core/reconstruction/patch-surface.md](../core/reconstruction/patch-surface.md)).
SfM Explorer's Patches point style draws each measured patch surface as that
surface, ray-marched, and its Squares style draws every patch as its flat
square
([gui/patch-rendering.md § Measured patch surfaces](../gui/patch-rendering.md#measured-patch-surfaces)).
What remains:

1. **Heights texel by texel.** The masked-plane normal's heights are its
   cells' heights interpolated to the texels, two to six cells across the
   patch's square; nothing fits a texel's height to the photographs.
2. **Rows carried across a change of the surface.** An edit that moves
   frames without rendering (a bundle adjustment, a retriangulation, a
   resample of a measured patch into a moved frame, or a patch the carry
   leaves unmeasured) carries each observation's row, so a measured point can
   hold rows read through the surface it held before the edit, or rows read
   through the surface of a patch that is now unmeasured. Keeping to the
   definition needs those rows read again, or cleared where the edit has no
   photographs.
3. **Add Image to Tracks with the stored-bitmap template**
   (`TemplateSource::StoredBitmap`, `template="stored_bitmap"` in Python; the
   default is the rendered template) searches and refines the new view's flat
   render against the stored bitmap, which for a measured point follows its
   surface, and reads its alpha-0 texels as black ([Alpha 0 texels in the
   consumers](#alpha-0-texels-in-the-consumers)). The new view's stored row is
   read through the surface; the search is not.
4. **The localizer's sub-pixel step reads flat scores.** The localizer
   (`try_localize_patch_keypoints`: the bench evaluation's round, a fit's
   localize pass, `--localize-keypoints`) searches the integer grid on the
   flat square, as it is meant to: the search only has to land each view
   within the sub-pixel refiner's reach, and its widened context tile cannot
   slide a surface. Its own sub-pixel step, the quadratic through the 3×3
   scores around the integer peak, reads those flat scores too, so the
   keypoints `--localize-keypoints` writes on its own, and the evaluation's
   `seed_shift_px`, are not fitted through the surface. The sub-pixel
   refiner is: a fit's refine pass, Refit All Points and `--refine-keypoints`
   render each view of a measured point through the surface
   ([core/patch/keypoint-subpixel-refinement.md § Through a measured patch surface](../core/patch/keypoint-subpixel-refinement.md#through-a-measured-patch-surface)).
   The reference-view rule, where the localizer or the refiner resolves a
   reference with none given (`resolve_reference`), still ranks flat tiles.
5. **View selection against flat renders.** The bench's geometry search
   (`select_patch_views`) builds its reference from the track's views and
   scores each candidate on the flat square, for a measured track too. Its
   reference shares member coherence's support and render helpers, which take
   a surface per view, but a reference through the surface scored against
   flat candidates would compare unlike renders, so the reference and the
   candidates (a candidate has no visibility bits of its own:
   `BitmapSurface::of_new_observation`; the affine fast path cannot follow
   heights) move to the surface together.
6. **Member coherence over a whole cloud.**
   `validate_patch_cloud_member_coherence`
   (`PatchCloud.validate_member_coherence` in Python) takes no
   reconstruction, so it has no surface to pass and renders every member
   flat.
7. **Strips and `sfm render-patches` draw the flat square.** The patch-strip
   montages behind `compare --strips` and `inspect --strips` warp each view
   of a measured point with the flat square's `WarpMap.from_patch`, and `sfm
   render-patches` draws each stored bitmap on the patch's flat quad. Python
   renders through the surface with `sfmtool.patches.BitmapSurface`, passed
   as `surface=` to `OrientedPatch.render_view_tile` and
   `WarpMap.from_patch`
   ([core/patch/patch-cloud.md § Through a patch surface](../core/patch/patch-cloud.md#through-a-patch-surface)),
   and neither uses it.
8. **The release notes line**, in the release that ships version 18: the
   `.sfmr` format changed to version 18, adding the optional patch surface,
   and `sfm ws upgrade` converts version 16 and 17 files. The repository holds
   no release-notes file; the line goes in the release's notes when it is
   published.

## Alpha 0 texels in the consumers

A texel of a stored bitmap whose alpha is `0` carries no colour
([formats/sfmr-file-format.md § `points3d/patch_bitmaps_y_x_rgba`](../formats/sfmr-file-format.md#points3dpatch_bitmaps_y_x_rgbanrr4uint8zst-optional)),
and the writers store `0` in its colour bytes. Off the photograph that was
always so; a measured patch adds its excluded texels and the texels its
reference observation does not see, which can be a large share of a patch.
One consumer reads such a texel's colour bytes, so for a measured patch with
excluded or unseen texels it sees black there: **Add Image to Tracks with the
stored-bitmap template**
([core/reconstruction/add-image-to-tracks.md](../core/reconstruction/add-image-to-tracks.md)),
in its search. The localizer's `Template::from_bitmap` and the sub-pixel
refiner's `bitmap_core`, which `refine_view_against_reference` reads a
`ReferenceTemplate::Bitmap` through
([core/patch/keypoint-subpixel-refinement.md](../core/patch/keypoint-subpixel-refinement.md)),
read the colour bytes and not the alpha, so the black texels enter the
template the new view is searched and refined against. No other caller
passes a stored bitmap as the template; `--refine-keypoints` aligns to the
reference observation's render.

The scores against the stored bitmap (`BitmapScorer`, through
`bitmap_planes` and `stored_bitmap_planes`), and so every stored reading, the
Python patch renderer, SfM Explorer's patch draw and pictures of a stored
bitmap ([gui/patch-rendering.md](../gui/patch-rendering.md),
[gui/track-view.md § The header](../gui/track-view.md#the-header)) and `sfm
web-export`'s patch atlas
([cli/visualization/web-export-command.md § Atlases](../cli/visualization/web-export-command.md#atlases))
leave alpha-0 texels out. Leaving them out of the
localizer's and the refiner's template is not the same masking applied to the
same code: both z-normalise the template and every candidate's core over one
support, the window's pixels, fixed for a call and shared by the template and
every view, with its middle and grid parts, so it needs a support per
template, built from the bitmap's alpha and passed through
`ReferenceTemplate::Bitmap` into both kernels.

## Measured size

zstd at level 3, each array compressed whole, `R = 24`. The fields are what
one run of the [masked-plane normal](../core/bench/masked-plane-normal.md)
step gave for each point, mapped to texels (cells on the plane, or
continuous with it, included at their heights; the rest excluded), with the
visibility bits `1` at every included texel, so the numbers describe that
step's output today, not a limit of the format. The points are all those of
`seoul_bull_sculpture_ground_truth_v02`, `kerry_park_ground_truth_v02`,
`dino_dog_toy_ground_truth_v01` and `seattle_backyard_ground_truth_v01`, and
a 300-point sample of a reconstruction of 38,853 points with patch bitmaps,
made from 4K photographs.

| | seoul_bull | kerry_park | dino_dog_toy | seattle_backyard | 38,853 points |
|---|---|---|---|---|---|
| Height array, bytes per point | 289 | 317 | 407 | 390 | 340 |
| Current file, bytes per point | 201 (minimal) | 312 (minimal) | 496 (minimal) | 302 (minimal) | with bitmaps |
| The patch surface, as a share of the current file | +154% | +110% | +89% | +137% | about +20% |

- A file whose every patch is unmeasured stores the height array in under
  0.1 byte per point; the measured exclusions with every height `0`, in 28
  to 52. The status array adds one byte a point before compression.
- The visibility array, `1` at every included texel, took 1.7 to 8.7 bytes
  per observation.
- A measured field takes 67% to 84% of its raw 576 bytes: its heights vary
  at the scale of a texel. A reversible filter that predicts each code from
  its neighbours, before zstd, made the array 17% to 26% smaller on the four
  ground truths and about 3% on the large reconstruction; it is not proposed.
  Smoother heights would cost less; that is not measured.
- In the mapping, 0.7% to 20% of the patches had a height out of range, and
  up to 18% on the large reconstruction no included centre texel; those were
  stored with the default rows. The curve's round-trip error on the measured
  heights was at most 0.0069 half-extents (RMS 0.0009 to 0.0015).

At `R = 24` the patch surface roughly doubles a minimal file when every patch
carries a measured field.

## Squares larger than their surface

This follows from the definition; it is neither a rule nor a plan. A patch
is the included texels of its square, so its square need not fit inside its
surface: a larger square with excluded texels can describe an oblong or
asymmetric region of the surface. Producing such masks depends on generating
masks and normals together well enough, which does not exist yet. Nothing in
the arrays changes for it. It affects three things:

- **The half-extent no longer measures the patch's size.** A consumer that
  uses `e` as the patch's scale needs a size derived from the included
  texels.
- **Coarser texels and height steps.** At the same `R` a larger square has
  larger texels on the surface and, since heights are in half-extents,
  coarser height steps in world units.
- **The centre texels stay included.** The square stays centred on the
  point, so an asymmetric region can reach far to one side of the point but
  must contain a centre texel.

## Open questions

- **Filling the stored bitmap.** The bitmap is the patch's surface as the
  reference observation's photograph shows it, and the included texels the
  reference does not see, where its visibility bit is `0`, have no colour
  from it. The format spec stores no colour there today (alpha `0`, as off
  the photograph). Whether to fill them instead with a colour from an
  observation that does see the texel is open. A fill changes what the
  bitmap is, which the format spec defines as the reference observation's
  render alone, so it needs that definition changed, and perhaps a way to
  mark the filled texels (the alpha channel, or the reference's bits).
- **The blur decision over a mask.** A blur-matched score compares the
  observation's and the bitmap's ellipses, and blurs the bitmap, each over its
  own samples with data, while the correlation covers the samples both carry.
  On the four checked-in ground truths, whose partly-off-photograph
  observations cover at least 95% of their tiles but for four that cover 51%
  to 60% (three in `dino_dog_toy`, one in `seattle_backyard`), reading the bitmap's
  ellipse and blur over the pair's common samples instead moved the
  blur-matched score of 16 of the 143 pairs whose sample sets differ, by at
  most 0.0027. A measured patch's masks can differ far more between an
  observation and the reference; whether the decision should read the common
  samples, at the cost of an assessment per pair rather than per point, is
  open.
- **A floor on the samples a reading covers.** A reading over a small or
  off-centre set of samples still gives a confident-looking score. The score
  needs eight samples with weight in the window (`MIN_WINDOWED_SAMPLES`), and
  the ellipse has no floor at all. On `seoul_bull_sculpture`, keeping only a
  strip of the left 12, 5 or 2 of 24 columns changes the plain score by a mean
  of −0.016, −0.085 and −0.17, with a 90th percentile change of 0.086, 0.28 and
  0.49; with only eight texels counted, 11.5% of rows read above 0.95. The
  window is a Gaussian disk of σ = 0.6 half-extents: at `R = 24` it gives the
  texel at the middle of each edge 0.28 of the centre's weight and the corners
  outside the disk none, so the samples a tile loses
  at its edge weigh less than those at its centre but are not left out. The
  partly-off-photograph observations of the four checked-in ground truths keep
  at least 95% of their samples but for those four, which is why their scores
  moved so little at the 90th percentile under those masks. Whether the floor should be a weighted share of
  the window rather than a count of samples, and whether the ellipse needs
  one, is deferred: it is to be evaluated on the output of a producer of
  measured surfaces, which the masked-plane normal now is; it has not been
  evaluated on its masks yet.
- **No per-texel confidence.** A texel that continues its neighbours and a
  measured one look the same. Whether a consumer needs to tell them apart is
  open.
- **Only the patch's own square is stored.** A producer that reads a wider
  square, as the masked-plane normal reads one three times as wide, gets back
  only the central part on a later run. Whether that matters is not
  measured.
