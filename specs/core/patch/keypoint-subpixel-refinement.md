# Photometric Subpixel Keypoint Refinement

Photometric subpixel keypoint refinement takes the keypoints of one 3D point's
observations, already close to correct, and moves each to sub-pixel accuracy by
locally maximizing how well the image content around it matches the point's
reference render: the patch tile of the point's reference observation, rendered
at that observation's own keypoint. It samples each image at fractional
positions and follows its gradients. It does no global search and no view
selection, and it does not move the reference observation. Its typical caller
is [keypoint localization](patch-keypoint-localization.md), which places the
views against the same reference render on an integer grid first, but it is
usable on any approximately correct keypoint set.

This is the **high-accuracy** refinement: a continuous solve reaches the optimum
of the photometric objective, where a grid search is quantized to its grid. It
is the option to reach for when accuracy matters most.

## Rust API

The refiner is in
[keypoint_subpixel.rs](../../../crates/sfmtool-core/src/patch/keypoint_subpixel.rs),
with its parameters and result in
[keypoint_subpixel/params.rs](../../../crates/sfmtool-core/src/patch/keypoint_subpixel/params.rs).
It is bound as `PatchCloud.refine_keypoints` and run by the pipeline in
[_embed_patches.py](../../../src/sfmtool/_embed_patches.py).

```rust
pub fn refine_patch_keypoints<'s>(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],          // one per reconstruction image
    pool: &RegionPool,                     // the caller's, for this call
    patch_views: &[u32],                   // the views to refine
    patch_keypoints: Option<&[Option<[f64; 2]>]>, // parallel to patch_views
    reference: Option<usize>,              // position in patch_views of the reference
    surface: impl Fn(usize) -> Option<&'s BitmapSurface>, // per position in patch_views
    params: &KeypointSubpixelParams,
    progress: &Progress<'_>,               // times the renders when detailed; polled by the reads
) -> Result<KeypointRefinement, PatchKernelError>;

pub fn refine_patch_cloud_keypoints(
    cloud: &PatchCloud,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    patch_views: &[Vec<u32>],
    patch_keypoints: Option<&[Vec<Option<[f64; 2]>>]>,
    references: Option<&[Option<usize>]>,  // parallel to the cloud
    surfaces: Option<&(dyn Fn(usize) -> Vec<Option<BitmapSurface>> + Sync)>, // per patch
    params: &KeypointSubpixelParams,
    progress: &Progress<'_>,
) -> Result<Vec<KeypointRefinement>, PatchKernelError>;
// PatchKernelError: Input(PatchInputError), refused before anything is read,
// or Photograph(PhotographReadError)

pub enum ReferenceTemplate<'a> {
    Bitmap(&'a [u8]),                          // an R×R RGBA bitmap, as a .sfmr stores it
    Observation { image: u32, keypoint: [f64; 2] },
}

pub fn refine_view_against_reference(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    target_regions: &mut ViewRegions<'_>,    // reads the target's photograph
    template: ReferenceTemplate<'_>,
    target: u32,
    target_keypoint: [f64; 2],
    params: &KeypointSubpixelParams,
    progress: &Progress<'_>,                 // polled for cancellation by the reads
) -> Result<Option<([f64; 2], f64)>, PatchKernelError>; // the keypoint and its ECC score
```

**Why it is shaped this way.**

- **A view's surface is an argument.** `surface(k)` is the measured patch
  surface the view at position `k` of `patch_views` is rendered through: the
  point's height field with that observation's visibility bits
  (`BitmapSurface::of_point` for a stored point, `RenderSurface::of_image` on
  the bench), or `None` for the flat square. Callers already build these, one
  per observation, for the stored bitmap's render and the readings, so the
  refiner takes the same values rather than a reconstruction. Where every
  entry is `None`, as under `|_| None`, the refinement is the flat one
  ([Through a measured patch surface](#through-a-measured-patch-surface)).
  `refine_patch_cloud_keypoints` takes a function of the patch's position in
  the cloud that builds that patch's list as the patch is refined, as the
  localizer's batch does, so a whole cloud's surfaces are never held at once;
  `None` renders every patch through the flat square, as candidate spawning
  does (new points have no surface).
  `refine_view_against_reference` takes the target's surface as an argument
  of its own, and the reference's with its template (below).

- **The reference is an argument**, as in the localizer: the caller knows the
  point's stored reference observation, or the reference a bench track holds,
  and passes its position in `patch_views`; it is matched by image, so a
  reference given at the dropped slot of a repeated image still counts. `None`
  has the [reference-view rule](reference-view.md) pick one from the renders at
  the starting keypoints. Both kernels resolve the reference by one function
  (`keypoint_localize::resolve_reference`), with the same grazing pre-filter
  (`min_grazing_cos`): the rule never picks a view seen too near edge-on. A
  given reference is used as given; the localizer, which drops grazing views
  before it resolves, never reports a grazing one. Given the localizer's
  reported reference, the refiner therefore aligns to the same observation's
  render, and later `embed-patches` rounds keep a point's stored reference
  while it is in the patch views and renders. The `embed-patches` obliquity cut
  (`max_obliquity_deg`, 80° by default, stricter than this pre-filter's
  `0.1`, about 84°) runs before each round's sub-pixel pass and drops a
  reference like any other view; the refiner is then given a reference that
  is not in its patch views, sets it aside, and the rule picks again from the
  views left, which is the reference the output records. Where the localizer
  reported no reference, the refiner resolves again from the views and
  keypoints it is handed, which are the localizer's kept views at their new
  keypoints: the rule may then find an eligible view, and that view's
  render is the point's stored bitmap after the refinement, so it is what the
  refiner aligns to.
- **`refine_view_against_reference` refines one view and nothing else.** Adding
  an observation to an existing track
  ([add-image-to-tracks.md](../reconstruction/add-image-to-tracks.md)) has a
  template already, either the point's stored bitmap or its reference
  observation, and only the new view's keypoint is in question.
  `ReferenceTemplate` names those two cases, so the caller does not render the
  reference itself, and each carries what the template shows through a
  measured surface: a `Bitmap`'s `through_surface` says the bitmap is a
  measured point's, rendered through its surface; an `Observation`'s
  `surface` is the reference observation's, which its render follows. A
  bitmap's texels whose alpha is `0` carry no colour (an excluded texel, one
  the reference does not see, and one off its photograph) and never take
  part, whatever their colour bytes hold. The target's surface
  (`target_surface`, `BitmapSurface::of_new_observation` for an observation
  an edit adds) is a separate argument. Where the target or the template has
  a surface, the target is solved through its surface over the texels both
  show, as a view of a measured point is in `refine_patch_keypoints`
  ([Through a measured patch surface](#through-a-measured-patch-surface)).
  Otherwise it is solved on the flat square: over the whole window, or,
  where the template is a bitmap with a texel of the window whose alpha is
  `0`, over the bitmap's texels with colour, the template z-normalized over
  them. A bitmap with no such texel is read over the whole window, which is
  the same samples.
  It returns `None` when the bitmap is not on the refinement's grid, the
  reference does not render in frame (or through its surface) or has a
  different channel count from the target, the template and the target share
  fewer than eight texels, the target does not project into its frame, or the
  target's core at its seed is off the photograph by more than its solve over
  the pixels on it admits
  ([A core partly off the photograph](#a-core-partly-off-the-photograph)).
- **Input that does not fit together is refused before anything is read.**
  An image of `patch_views` past `views`, keypoints not parallel to the
  views they seed, a `target` or a template's `image` past `views`, images of
  `patch_views` whose photographs differ in channel count, as a grey and a
  colour photograph do (`ChannelCounts`, since every view is rendered and
  solved at one channel count), and, in the batch, a `patch_views`,
  `patch_keypoints` or `references` not parallel to the cloud are
  `PatchKernelError::Input` with a `PatchInputError` naming the argument
  (`patch_views[3]` for a patch of the batch). Every
  `patch_keypoints` entry of the batch is parallel to its patch views, an
  empty patch's empty. A reference position past the patch views names no
  view, so the reference-view rule picks one.
- **The batch form is parallel over points** (rayon). Its `Progress` receives a
  `patches` count, is polled for cancellation before each patch (a cancelled
  batch returns `PhotographReadError::Cancelled` in `PatchKernelError::Photograph`),
  and, when detailed, times
  each sampler's renders in its own detail phase. The count is of `patches`,
  about every hundredth of the way, in order whichever worker finishes first.
  The PyO3 binding `PatchCloud.refine_keypoints` calls it, with each point's
  seeds and the surface function, and reads the count from the
  `sfmtool.progress.Progress` it is given.
- **Every read goes through the region pool the caller made.** Each view is
  read through one `ViewRegions`, which its render-once tile, every direct
  render the solve falls back to, its tile again about a reached keypoint, the
  reference-view rule's renders and the stored bitmap's share
  ([view-region-pyramids.md](../camera/view-region-pyramids.md));
  `refine_view_against_reference` takes the target's from its caller, so the
  search that found its seed and this refinement share them, and reads the
  reference observation, where it is the template, once through regions of
  its own from the same pool. The
  keypoints are the same, bit for bit, whichever way a read reaches its pixels,
  and a read that fails is the call's `PhotographReadError`, in
  `PatchKernelError::Photograph`, in place of its
  result, the batch's the first patch's that failed.

**Example.** Refine a point's views from the localizer's keypoints, with the
first view as the reference, and render its stored bitmap:

```rust
let params = KeypointSubpixelParams { render_bitmaps: true, ..Default::default() };
let refined = refine_patch_keypoints(
    patch, views, &RegionPool::for_kernel_call(), &localized.views,
    Some(&seeds),   // the localizer's keypoints, one Some per view
    Some(0),        // localized.views[0] is the reference observation
    |_| None,       // the flat square: no measured surface
    &params,
    &Progress::none(),
)?;
assert_eq!(refined.reference, Some(0));
assert_eq!(refined.scores[0], 1.0);
```

## Contract and scope

This is a **local refiner**, and its guarantees hold only inside that scope:

- **Precondition: the seed is close.** Each input keypoint must already lie
  within the local convergence basin of the optimum (in practice ≲ 1 px). The
  algorithm linearizes around the seed; a seed outside the basin can converge
  to a wrong local optimum or be rejected, not rescued. Putting the keypoint in
  the basin is the caller's job (for example the localizer's discrete search).
- **Seeds come from the reconstruction.** `refine_keypoints` requires starting
  keypoints. On an `embedded_patches` reconstruction it seeds each view at that
  observation's stored keypoint, falling back per view to the reprojected
  centre for views carrying no observation (ones `select_views` admitted beyond
  the SIFT track). On a `sift_files` reconstruction, which stores none, a call
  without explicit `patch_keypoints` raises `ValueError`: a projection alone
  is not a keypoint for a local refiner, so convert to `embedded_patches` first
  or supply per-point seeds. (`refine_normals` is a normal optimizer rather
  than a local refiner, so its `use_stored_keypoints` flag stays a plain bool
  defaulting to `True`; explicit `False` anchors every view at the reprojected
  centre regardless of reconstruction kind, which is what the cross-validation
  script wants as a defined comparison reference.)
- **Scope: local only.** It searches no grid and visits no distant candidates;
  it takes a few Gauss–Newton steps from the seed.
- **Does not change membership, with one exception.** It never adds a view, and
  the only drop is the projection gate: a view in which the patch centre fails
  to project (behind the camera or outside the frame) is dropped, since the
  per-view offset is reported relative to that projection. A repeated image in
  the patch views is refined once.
- **The reference is not moved.** Its keypoint is returned exactly as given,
  with score `1.0`. Whatever error it carries is shared by every view aligned to
  it, so it moves the triangulated point rather than adding reprojection error;
  see [patch-keypoint-localization.md](patch-keypoint-localization.md#the-template-the-reference-render).
- **Never worse than the seed.** A step is accepted only if it raises the ECC
  score against the template and stays in frame; if none does, the seed is
  kept. The template does not change while the views move, so the final score
  of every view is at least its score at the seed.

## Objective

Each view other than the reference maximizes its **Enhanced Correlation
Coefficient** against the template `T`, over its 2-DOF offset `δ_v` within the
plane of its **frame**: the patch slid onto the view's seed keypoint
(`seed_frame`, through `OrientedPatch::anchored_at_keypoint`,
[patch-cloud.md](patch-cloud.md)), with the patch's axes and size, `δ_v`
counting from its centre. A view seeded at the projection, or whose seed the
slide refuses, is stated on the patch itself:

```
S_v(δ_v) = Σ_k w_k · ẑ(I_v(x_k(δ_v)))_k · T_k
```

where `k` runs over the `R×R` window support, `w_k` are the window weights,
`x_k(δ)` is the source sample point for grid pixel `k` at offset `δ`, and `ẑ`
is the weighted z-normalization. ECC is a zero-mean normalized correlation, so
it is invariant to a view's brightness and contrast (Psarakis & Evangelidis,
"An Enhanced Correlation-Based Method for Stereo Correspondence with Sub-Pixel
Accuracy," ICCV 2005; generalized to parametric alignment in Evangelidis &
Psarakis 2008). It is the continuous form of the score the localizer's grid
search maximizes.

**The template is the reference render**, fixed for the whole pass: the point's
reference observation's core at its own starting keypoint, rendered with that
observation's sampler.

It is never blurred: a blurred template places views no closer and lowers the
peak's curvature ([sharper-patch-bitmap.md](../../drafts/sharper-patch-bitmap.md)
Part 6). Since `T` does not depend on the offsets, the views are independent of
each other, and each is refined **once**. Where there is nothing to align to
(fewer than two views project, the point has no reference observation and the
reference-view rule finds no eligible view, the reference's core is out of
frame or flat at its keypoint, or the slide refuses its keypoint), every
view keeps its seed, unscored, and there is no reference: the
localizer does the same, so such a point comes out of both kernels with
`reference` `None`, and it has no stored bitmap.

## Algorithm: ECC (forward-additive Gauss–Newton)

For each view other than the reference, from its seed:

1. Sample the view's core at the current `δ` (fractional, through the
   view's sampler) and z-normalize it; form the ECC residual against `T`.
2. Take the ECC Gauss–Newton step on the 2-DOF offset. ECC's formulation
   handles the `ẑ` normalization analytically inside the step. The image
   Jacobian is `∂I/∂δ = ∇_src I · J`, where `∇_src I` comes from the sampler's
   analytic value-and-gradient interface ("Design details" below) and
   `J = ∂(image coords)/∂(patch grid)` is the warp Jacobian
   (`WarpMap::get_jacobian`), so the gradient is taken at the same level of
   detail as the value, with one render per step.
3. **Guard.** Accept the step only if it raises the score and keeps every
   sample in frame; otherwise backtrack by `line_search_shrink`, up to
   `line_search_max` times, and keep the current `δ` if no step improves. A
   step that would carry the view more than `max_offset_px` grid px from its
   seed is rejected. A near-singular system (low texture, the aperture
   problem) keeps the seed. "Every sample" is every support pixel the view is
   solved over: a view whose core is partly off the photograph at its seed is
   solved over the pixels on it
   ([A core partly off the photograph](#a-core-partly-off-the-photograph)).
4. Stop when the accepted step is below `convergence_px` or after
   `max_gn_steps` steps.
5. **Solve again at the reached keypoint.** Where the view moved more than
   `REANCHOR_MIN_OFFSET` (half a grid px), its frame becomes the patch slid
   onto the keypoint it reached, its tile is rendered again through that
   frame, and steps 1 to 4 run once more from offset zero, bounded by what is
   left of `max_offset_px` after the first move, so the two moves together
   stay within `max_offset_px` of the seed; with nothing left the second solve
   only scores the new render there. The second result is kept only where it
   scores at least what the first reached; otherwise the first stands, so the
   refinement still never ends below its seed. (The first solve reads every
   offset as a shift of one render within the frame's plane, where the patch
   slid onto that offset's keypoint sits on the same ray at another depth.
   Measured at the tile's corners on the Seoul bull, Kerry Park and dino
   ground truths, with their keypoints as stored and with keypoints moved 3 to
   25 px off the points' projections by rotating the cameras, by sliding the
   points within their planes and by taking the nearest SIFT detections, the
   departure's 95th percentile, on each of those, is at most 0.021 px under 1
   grid px of offset and 0.16 px from 1 to 2.)

Output per view: the refined `δ_v` mapped to `keypoint_v` by projecting the
centre of its frame moved by `δ_v`, as the localizer does
([patch-keypoint-localization.md](patch-keypoint-localization.md#mapping-a-shift-to-a-keypoint)).

### A core partly off the photograph

A view near the edge of its photograph can have part of its core off it at
its seed, where the localizer placed it
([patch-keypoint-localization.md § Views partly off the photograph](patch-keypoint-localization.md#views-partly-off-the-photograph)).
Such a view is solved over the support pixels that lie at least
`IN_FRAME_MARGIN` (2) grid px inside the photograph at the seed
(`core_inside_photograph`, read from the core's warp map, through the view's
surface where it has one), against the template z-normalized again over
them (`in_frame_template`: the template's values with `√w` taken out stand
for the reference's core there, since the ZNCC does not change under an
affine change of either side). The margin keeps the solve moving: a read of
the render-once tile at a fractional offset takes its cubic taps one grid px
past the pixel, and a step moves the read up to about one more, so a pixel
closer to the edge would turn every fractional read away and leave the view
at its seed. The pixels kept must hold at least `MIN_WINDOW_COVERAGE` (one
half) of the weight of the support the view would otherwise be solved over,
the localizer's coverage floor, and number at least eight; otherwise the view
keeps its seed, unscored, as a core wholly off the photograph does. The
support and template are fixed for the solve, so every score it compares is
over the same pixels, and the solve made again at the reached keypoint
(step 5) uses them too.

## Parameters (defaults)

| parameter | default | meaning |
|---|---|---|
| `resolution` | 24 | the `R×R` grid the template and the per-view ECC are scored on |
| `window` | `GaussianDisk { sigma: 0.6 }` | per-pixel scoring weight and support where the reference or the view is rendered on the flat square; where both are rendered through the surface each sample with data weighs the same (the window follows the render, `PatchWindow::for_render`, [patch-view-selection.md](patch-view-selection.md#the-shared-render-and-score-helpers)) |
| `sampler` | the sampler rule | which sampler renders each view, chosen once per view at its seed keypoint ("Sampling") |
| `max_gn_steps` | 10 | Gauss–Newton steps per view |
| `convergence_px` | 0.01 | stop once an accepted step is below this, patch-grid px |
| `max_offset_px` | 2 | the furthest a view may move from its seed, patch-grid px |
| `line_search_shrink` | 0.5 | backtracking factor for a rejected step |
| `line_search_max` | 8 | backtracking attempts before a step is abandoned |
| `min_grazing_cos` | 0.1 | the reference resolution's grazing pre-filter, shared with the localizer; it moves no view in or out of the refinement |
| `render_bitmaps` | `false` | also render the point's stored bitmap ("Outputs") |
| `reference_view` | `ReferenceViewOptions::default()` | the reference-view rule's options, where the refiner resolves a reference and where the stored bitmap's render (`render_patch_bitmap`) runs the rule ([reference-view.md](reference-view.md#each-parameter-and-its-reason)) |

## Sampling

The refiner samples each view's core from the **source pyramid** at the current
fractional `δ`, through the existing render machinery.

- **Interpolation** is the `SamplerChoice` every patch kernel takes: the sampler
  rule by default, or one `Sampler` (`Bilinear` / `BilinearMip` /
  `Anisotropic`) for every view. Anisotropic suits grazing or foreshortened
  views where a single tap under-samples; `BilinearMip` (one bilinear tap from
  the mip level nearest the warp's compression) bounds cross-scale aliasing at
  about bilinear cost; `Bilinear` is the cheapest tap. The rule picks
  `Anisotropic` for a view whose less compressed axis the single mip tap would
  read too coarsely and `BilinearMip` otherwise
  ([image-warping.md](../camera/image-warping.md) § "Choosing the sampler per
  view"). **Each view's sampler is chosen once**, for the observation at its
  seed keypoint, and the refine tile and every core read use
  it: the core only slides in the patch's plane, so its Jacobian, and the
  choice, hardly change as it moves. The reference's tile the stored bitmap is
  taken from (`render_view_tile`) applies the same rule on its own, at its
  keypoint.
- **Rendering** reuses `WarpMap::from_patch` and `remap_bilinear` /
  `remap_bilinear_mip` / `remap_aniso_with_pyramid`. Gradients come from the
  value-and-gradient variants of those functions ("Design details"), giving the
  analytic image gradient at the same interpolation and level of detail as the
  value, with no finite differences (which across a mip boundary would mix
  levels).

### Render-once context tile

Within one refinement the patch frame is fixed and only each view's 2-DOF
offset moves, so every render of a (point, view) pair is the same patch→image
map at a sub-pixel shift, and the solver evaluates about 10 to 14 of them per
pair (Gauss–Newton steps and line-search probes). The refiner therefore
prerenders **one** expanded, patch-grid-aligned tile per pair (`RefineTile`),
the localizer's context-tile idea
([keypoint-localization-search-cache.md](keypoint-localization-search-cache.md))
adapted to fractional reads:

- The tile is rendered through the view's frame, centred on its seed, and sized
  `R + 2·(⌈max_offset_px⌉ + 2)`, so every offset the line search can accept
  reads in bounds (an out-of-coverage read falls back to a direct render, which
  in practice does not happen). It stores the sampler's unquantized values
  **and** the pre-composed patch-grid image Jacobian `∇_src I · J` per texel,
  the same analytic gradient the direct path computes, so a Gauss–Newton step
  is a tile read, not a render.
- Planes are stored as **cubic B-spline coefficients** (Unser's IIR prefilter),
  and reads evaluate the cardinal cubic spline (a 4×4 kernel; integer shifts
  reproduce texels exactly). The interpolator matters: bilinear reads'
  phase-dependent smoothing displaced the ECC optimum by up to about 0.065 px
  (pixel locking), and Catmull-Rom still left about 0.02–0.045 px on
  near-Nyquist content; the prefiltered spline keeps the planted-offset
  recovery inside the < 0.02 px target ("Validation"). A 2× supersampled
  bilinear tile was measured and rejected: it quadruples the prerender, which
  becomes the dominant cost.
- **Coarse-grid gate.** A tile is built only when the patch grid samples at
  least as densely as the source (≤ about 1.2 source px per grid px, estimated
  from the projected core corners). A coarser grid would freeze the sampling
  phase of source content above the grid's Nyquist limit, which direct
  rendering samples continuously (measured as spurious displacement on a
  coarse-grid synthetic fixture), and a tile supersampled to the source's
  density costs more than the direct renders it replaces, so coarse views
  (large-scale keypoints, about 28% of dino's pairs) keep the exact direct
  path.
- **Measured** (dino, 85 images, 46k points, two rounds of `sfm
  embed-patches`): sub-pixel CPU time 596 → 401 s and wall time 18.6 → 12.6 s
  in round 1; command wall time 101 → 89 s. Membership and point survival
  against the direct-render path are identical (0.047% churn over two rounds,
  none in a single round); keypoints differ by a median of 0.03 px, with about
  2% more than 0.5 px apart on weakly determined patches. Re-scoring both
  keypoint sets with the same scorer shows the tile run's final ECC equal or
  better (mean +0.00015 overall; on the tail 88.9% of the moved observations
  score higher, mean +0.0028): the smoother spline value and gradient let the
  solve converge further where the `u8`-quantized direct evaluations stalled.

## Through a measured patch surface

A measured point's patch is its included texels, each displaced along the
frame's normal by its height
([patch-surface.md](../reconstruction/patch-surface.md)), and each
observation sees only the texels its visibility bits mark. A view given a
surface is refined against that patch rather than the flat square.

**How a keypoint shift moves the render.** The patch keeps its frame. A
view's keypoint names where its photograph sees the frame's centre, so the
view's render at its seed is the patch slid onto the seed's ray
(`seed_frame`), the surface riding with the frame
(`render_observation_tile` renders the same frame). The flat refiner models a
shift of the keypoint as a further move of that frame within its own plane,
`δ` grid px along its axes, and maps the reached offset back to a keypoint by
projecting the moved centre; the refiner through a surface keeps that model
unchanged. The surface rides with the frame, so the move carries every
texel's place on the surface, `X_k = C + s_k·u + t_k·v + h_k·e·n`, by the
same in-plane step `Δ(δ) = δ_u·wpp_u·û − δ_v·wpp_v·v̂`, its height along the
normal unchanged. The render at `δ` is therefore
`WarpMap::from_patch_surface` of the frame moved by `δ`, texel `k` reading
the photograph at `π(X_k + Δ(δ))`.

Two consequences follow, and they are why the surface path differs from the
flat one:

- **No render-once tile.** On the flat square, the render at `δ` is a
  sub-window of one render of a wider plane, which is what the
  [render-once context tile](#render-once-context-tile) reads. Through a
  surface, texel `k` keeps its own height `h_k` as it moves, so the render
  at `δ` is not a sub-window of any one render: two texels at different
  heights cross different places of the photograph for the same step. A view
  with a surface therefore renders directly at every offset its solve tries,
  as a coarse-grid view on the flat square does.
- **The derivative is the slide's, not the grid's.** The image Jacobian is
  `∂I/∂δ = ∇_src I · D_k`, with `D_k = ∂π(X_k + Δ)/∂δ`, the projection's
  derivative along the frame's in-plane axes at each texel's own place on the
  surface. The map's grid Jacobian (`WarpMap::get_jacobian`), which the flat
  path uses because there a slide and a step across the grid are the same
  move, here also follows the change in height between neighbouring texels,
  `∂h/∂col · e · n`, which a slide does not; on a sloped surface the two
  differ by a large part of a pixel per grid px.

**How `D_k` is computed.** By central differences of the warp: the maps
`from_patch_surface` builds for the frame moved one grid px either way along
each axis, `D_k[:, a] = (map(δ + e_a)_k − map(δ − e_a)_k) / 2`, one-sided
where one side is off the photograph. This is chosen over an analytic
`D_k = Dπ(X_k) · [wpp_u·û, −wpp_v·v̂]` for three reasons:

- *It reuses the surface machinery.* The maps are the same constructor that
  renders the value, so the derivative is that of the map the value is read
  through, including how it handles a point at infinity, an equirectangular
  seam (the `x` differences are taken the short way round) and the
  interpolated projection grid of a fisheye camera; an analytic form would
  restate `X_k` outside `from_patch_surface`.
- *Every camera model has it.* `ray_to_pixel_with_jacobian` has no analytic
  form for the multi-coefficient fisheye models or equirectangular, which
  would need this fallback anyway.
- *It is accurate and cheap enough.* The projection is smooth over one grid
  px (a fraction of a source px to a few px), so the central difference's
  error is second order in the step, far below the map's own `f32` rounding
  (about `10⁻⁴` of a px on a 4000 px photograph, relative error of order
  `10⁻⁴`). An error in `D_k` only turns the Gauss-Newton step; every step is
  accepted on the value's score, so it cannot make a view worse. The four
  maps are projections only, `4·R²` of them per Gauss-Newton step, with no
  photograph read; the render they accompany reads `R²` samples through the
  sampler.

**Which texels take part.** A view with a surface, or any view of a point
whose reference has one, is scored over the texels that both the
reference's surface and its own show (`BitmapSurface::shows_sample`: the
texel is included and that observation's bit marks it seen). The weights
follow the two renders: each texel weighs the same where the reference and
the view are both rendered through their surfaces, and the round window
applies where either is on the flat square
([patch-view-selection.md](patch-view-selection.md#the-shared-render-and-score-helpers)). The reference
is rendered once over the texels its surface shows, and for each view the
template is z-normalized again over the texels that view shares with it, so
an excluded texel, or one either observation does not see, is no part of the
view's score, of its Gauss-Newton step or of the in-frame test. A view left
with fewer than eight such texels keeps its seed, unscored. A view with no
surface of a point whose reference has none is refined exactly as on the
flat square, against the template over the whole window and through its
tile; this holds even where other views of the point have surfaces.

**Sampler, reference and stored bitmap.** A view with a surface chooses its
sampler from the map through it (`SamplerChoice::for_observation_on_surface`),
as every render through a surface does
([image-warping.md](../camera/image-warping.md#choosing-the-sampler-per-view)).
With no reference given, the reference-view rule picks among the views'
tiles through their surfaces (`resolve_reference`, shared with the
localizer, which passes it the same surfaces). With `render_bitmaps`, the stored bitmap is the reference's tile
through its surface (`render_observation_tile`).

**Who passes surfaces.** `PatchCloud.refine_keypoints` (and so `sfm xform
--refine-keypoints`) passes each observation's surface where the
reconstruction holds a patch surface at the refinement's resolution and the
point is measured. A bench fit's refine pass, and so Refit All Points, passes
the track's surface in its frame (`RenderSurface::of_track`), the surface its
evaluation renders through ([editable-track.md](../bench/editable-track.md)).
Add Image to Tracks passes the new view its surface with the default
visibility row and the template its reference's, for a measured point at the
kernels' grid
([add-image-to-tracks.md § Through a measured patch surface](../reconstruction/add-image-to-tracks.md#through-a-measured-patch-surface)).
Candidate spawning renders the flat square.

**Measured.** On copies of the Seoul bull (v02), Kerry Park (v02), dino and
Seattle backyard ground truths converted with `--add-patch-bitmaps
--to-patch-surfaces --refine-normals method=masked_plane`, `--refine-keypoints`
through the surface moves the non-reference keypoints of measured points by
a median of 0.02 to 0.06 px from where the flat refiner puts them (90th
percentile 0.10 to 0.27 px), and raises their ZNCC against the stored bitmap,
read through the surface, in 73% to 92% of them (mean +0.001 to +0.004).
That ZNCC is the quantity the surface path maximizes, so it is not
independent evidence; the points' RMS reprojection error at their unchanged
positions rises slightly (median +0.001 to +0.015 px), and after Refit All
Points re-triangulates them it falls on two of the four (median −0.006 to
+0.003 px). On a synthetic relief from a ray-caster (pink-noise albedo,
heights of RMS 0.05 half-extents) with the masked-plane surface, keypoints
refined from their exact projections end a median of 0.213 px from them
through the surface and 0.237 px on the flat square; refined from 0.5 px
off them, they end 0.22 px from them either way, so with the masked-plane
heights the surface places keypoints no closer to the
truth. A unit test with the
true heights ([surface_tests.rs](../../../crates/sfmtool-core/src/patch/keypoint_subpixel/surface_tests.rs)) recovers 0.5 px offsets to within 0.004 px
through the surface where the flat square leaves 0.3 to 0.55 px. The cost of
`refine_keypoints` on the measured copies is 1.45× (dino) to 2.8× (Kerry
Park) the flat refiner's; on the unconverted files it is unchanged.

### The split with the localizer

The localizer's integer search runs on the flat square, and both sub-pixel
steps run through the surface. The integer search only has to land each view
within the refiner's reach, a grid px or so, and its widened context tile is
read at every shift as a window of one render, which a render through a
surface cannot be: its texels move at their own heights. The localizer's own
sub-pixel step renders the integer peak and its eight neighbours through the
surface, by this refiner's slide model and over the same texels, and fits its
quadratic to those scores
([patch-keypoint-localization.md § Through a measured patch surface](patch-keypoint-localization.md#through-a-measured-patch-surface)),
so a keypoint that `--localize-keypoints` writes on its own, and the bench
evaluation's seed shift, are placed through the surface too; a bench fit runs
this refiner after it.

## Outputs

`KeypointRefinement` holds parallel arrays over the views, in the input order:

- `views`: the image indices, deduplicated, after the projection gate;
- `keypoints`: the refined keypoint per view, source px; the reference's is its
  starting keypoint, exactly, and a view whose solve the guard refused stays at
  its seed;
- `offsets_px`: the keypoint's distance from the point's projection, source px;
- `zncc` in the binding, `scores` in Rust: the final ECC score against the
  template: `1.0` for the reference, `NaN` where the view could not be scored
  (fewer than two views, or no template rendered);
- `reference`: the reference observation the views were aligned to, as an index
  into `views`, or `None` where there was none. It is reported whether or not
  `render_bitmaps` is on, so a caller that
  refines without bitmaps still stores which observation the keypoints were
  aligned to; with `render_bitmaps` it names the view `representative` is the
  tile of;
- `representative`: with `render_bitmaps` (the binding's
  `refine_keypoints(render_bitmaps=True)`), the point's **stored bitmap**,
  `R·R·4` RGBA, as [reference-view.md](reference-view.md#the-stored-bitmap)
  describes: the reference's `R×R` tile at its keypoint, which the refinement
  did not move, or `None` where there is no reference.

Two properties of the bitmap matter to consumers:

- **Each view is rendered with the refine `sampler`**, the sampler rule's
  choice by default, the same sampler its refinement read it with.
- **`None` is the uniform culled-point signal.** A point with fewer than two
  views after the projection gate has no bitmap, and so does a point with no
  reference, finite and infinity alike (a `w = 0` point renders through the
  same path and gets a real bitmap, not a zero row). `sfm embed-patches`
  **drops** such points instead of keeping them with an all-black bitmap.

How `sfm embed-patches` records each point's reference observation and renders
its stored bitmap from it is in
[embed-patches-command.md](../../cli/reconstruction/embed-patches-command.md).

### The stored bitmap of settled keypoints

The stored bitmap of a point whose keypoints are settled is
[`render_patch_bitmap`](../../../crates/sfmtool-core/src/patch/stored_bitmap.rs):
the tile of the view the reference-view rule picks among the views at the
given keypoints, moving nothing, or `None` where it finds no eligible view.
`render_patch_cloud_bitmaps` is its whole-cloud form, parallel over points:
`PatchCloud.render_bitmaps`, `sfm xform --add-patch-bitmaps`, the viewer's
display bitmaps for a file that carries patch frames and no bitmaps, and a
bench fit ([reference-view.md](reference-view.md#the-stored-bitmap)).
## Validation

It produces a better sub-pixel result than a parabolic or discrete estimate, so
it is not validated by equivalence to one:

- **Synthetic recovery.** On rendered views with a known planted sub-pixel
  offset (seed within the basin), recover `δ` to < 0.02 px when the sampler
  reads pyramid level 0: every `Sampler` at a patch grid at least as dense as
  the source, and `Bilinear` at any density.

  Above level 0 the target loosens with the level, because `δ` is located on a
  reconstruction whose samples are `2^ℓ` source px apart. A single bilinear tap
  reconstructs a piecewise-bilinear field whose amplitude response varies with
  the sub-sample phase; two views at different phases therefore correlate best
  slightly off the true offset, biased toward the level's own sample positions,
  by an amount that scales with the sample spacing. `BilinearMip` selects
  `ℓ = round(log₂ σ_major)` from the patch-grid → source scale, so a patch that
  minifies the source by ≳ 1.4× is refined on level ≥ 1 and recovers a planted
  offset a few percent short (a two-view fixture at `σ_major = 2.6` recovers a
  planted 0.78 px as 0.755 px; the equivalent `Bilinear` run, reading level 0,
  recovers 0.777 px). This is the accuracy side of the aliasing trade the level
  choice makes, not a defect of the mip composition: refining through level `ℓ`
  is numerically identical to refining a natively `2^ℓ`-downsampled image pair
  through `Bilinear`. `Anisotropic` blends two adjacent levels, which partly
  averages the per-level bias out.
- **Quality, not equivalence.** Refined keypoints are as good as or better than
  the seed by their score against the template and by reprojection.
- **The reference is unmoved.** Its keypoint comes back bit-identical, with
  score `1.0`.
- **Points at infinity.** A `w = 0` patch is refined, not skipped: synthetic
  recovery and the never-worse guard hold for it as for a finite patch. (The
  warp and the projection already handle `w = 0`, so the same objective,
  sampling and Jacobian apply; normal refinement, by contrast, skips such
  patches.)
- **No eligible view.** A patch every view sees from behind has no reference:
  every view keeps its seed, unscored, and there is no stored bitmap
  ([keypoint_subpixel/tests.rs](../../../crates/sfmtool-core/src/patch/keypoint_subpixel/tests.rs)).
- **Guard correctness.** A flat, out-of-frame or non-improving case keeps the
  seed. A core partly off the photograph is refined over its pixels on it,
  and one mostly off it keeps its seed, unscored
  (`a_view_partly_off_the_photograph_is_refined_over_its_pixels_on_it`,
  `a_view_mostly_off_the_photograph_keeps_its_start_unscored`). A seed outside the basin is a contract violation the refiner does not
  detect: it may converge to a wrong nearby optimum.

## Composition

- **The producer:** keypoint localization
  ([patch-keypoint-localization.md](patch-keypoint-localization.md), with its
  search in [keypoint-localization-search-cache.md](keypoint-localization-search-cache.md))
  aligns each view to the same reference render on the integer grid and lands
  each keypoint in the basin. The dependency is one way: this refiner needs
  only a patch, views, seeds and a reference.
- **Consumers:** `sfm embed-patches` runs the refiner after the localizer and
  writes the refined keypoints as the per-observation `keypoints_xy` (the
  geometric anchor is defined in
  [sfmr-file-format.md](../../formats/sfmr-file-format.md)); see
  [embed-patches-command.md](../../cli/reconstruction/embed-patches-command.md).
  Candidate spawning runs it on a spawned point when `SpawnParams::refine_subpixel`
  is set, against the localizer's reference. Add Image to Tracks refines its
  new view with `refine_view_against_reference`.

## Open questions

- **Inverse-compositional ECC** (precompute the template Hessian once instead
  of per step, the Lucas–Kanade variants of Baker & Matthews, IJCV 2004). The
  template is fixed for the whole pass, so the template-side precompute would
  be made once per point; whether it pays against the forward-additive step,
  whose per-step gradient is already cheap through the sampler's Jacobian, is
  not measured.

## Design details: the gradient-capable sampling interface

Per support pixel the Gauss–Newton step needs the value **and** `∂I/∂δ` (a 1×2
per channel) to accumulate the ECC normal equations. By the chain rule
`∂I/∂δ = ∇_src I · J`, where `∇_src I` is the image gradient in source-pixel
coordinates (from the interpolation) and `J = ∂(source coords)/∂(patch grid)`
is the warp Jacobian: `δ` is an in-plane patch-grid translation, so
`∂(source)/∂δ = J`. The pieces are in
[remap.rs](../../../crates/sfmtool-core/src/camera/remap.rs) and
[warp_map.rs](../../../crates/sfmtool-core/src/camera/warp_map.rs):

1. **Bilinear value and gradient**, `sample_bilinear_with_grad_u8(img, x, y, ch)
   -> (val, dI_dx, dI_dy)`, from the same four taps `v00, v10, v01, v11` as the
   value, with no extra fetch:

   ```
   dI_dx = (1-fy)·(v10 − v00) + fy·(v11 − v01)
   dI_dy = (1-fx)·(v01 − v00) + fx·(v11 − v10)
   ```

   `remap_bilinear_with_grad` and `remap_bilinear_mip_with_grad` apply it over
   a warp map.
2. **Anisotropic and pyramid value and gradient**, `remap_aniso_with_grad` (and
   the per-pixel `sample_aniso_with_grad`), computed at the **same level(s) and
   footprint as the value**: the per-level bilinear gradient is divided by the
   level's `2^level` to express it in level-0 source px (`x_level = x_0 /
   2^level`, so `∂I/∂x_0 = (∂I/∂x_level) / 2^level`), and the two levels are
   blended with the same `frac` the value uses. Finite differences across a mip
   boundary would mix levels, which is the reason to compute the gradient
   inside the sampler.
3. **The warp Jacobian**, `WarpMap::get_jacobian(col, row) ->
   Option<[[f32; 2]; 2]>` (`None` before the Jacobians are computed or past
   the map), the per-pixel `J` that `compute_svd` forms by central differences
   on the warp coordinates.

The refiner composes `∇_src I · J` per support pixel and channel; value-only
callers keep the plain `remap_*` functions.
