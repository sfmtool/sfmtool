# Patch-Keypoint Localization

Patch-keypoint localization finds, for a single 3D point, exactly where that
point's piece of surface appears in each image that sees it. Given the point's
patch (a small oriented square of surface), a set of views, a rough starting
keypoint in each of them, and which of those views is the point's reference
observation, it renders the reference observation's patch tile at its own
keypoint, slides every other view's tile over a small window to where it
matches that render best, and moves each keypoint there to sub-pixel. It
**drops the views that do not match**, and reports the views it kept. It is the
per-point keypoint step of the [sift-based → patch-based reconstruction
pipeline](sift-to-patch-reconstruction.md), of `sfm xform --refine-keypoints`,
of the bench's *Fit* and of Track at Pixel. The keypoints it produces are
defined geometrically in [sfmr-file-format.md](../../formats/sfmr-file-format.md)
("Observation source"); this spec is one way to obtain them, not part of their
definition.

Its integer search renders the flat square of the patch frame: its widened
context tile, read at every shift as a window of one render, cannot slide a
surface, whose texels move at their own heights. A point whose patch surface
is measured and not flat is localized by its sub-pixel step alone, through
the surface about each view's keypoint, with no integer search: the flat
square's search finds the lock, and the surface refines it. The view's start
and its eight neighbours are rendered through the surface and scored there,
and the quadratic is fitted to those scores; a view whose peak lies a grid px
or more away is moved one grid px toward it and held there
([Through a measured patch surface](#through-a-measured-patch-surface)). The
[sub-pixel refiner](keypoint-subpixel-refinement.md), which a fit runs after
it, renders a measured point's views through the surface too
([keypoint-subpixel-refinement.md § The split with the localizer](keypoint-subpixel-refinement.md#the-split-with-the-localizer)).

## Rust API

The kernel is in
[keypoint_localize.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize.rs),
with the one-pass alignment in
[keypoint_localize/align.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize/align.rs),
the parameters and result in
[keypoint_localize/params.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize/params.rs),
the shift search in
[keypoint_localize/search.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize/search.rs)
(described in [keypoint-localization-search-cache.md](keypoint-localization-search-cache.md)),
and the keypoint-to-grid mapping in
[keypoint_localize/seed.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize/seed.rs).

```rust
pub fn localize_patch_keypoints<'s>(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],          // one per reconstruction image
    pool: &RegionPool,                     // the caller's, for this call
    patch_views: &[u32],                   // the views to localize
    patch_keypoints: Option<&[Option<[f64; 2]>]>, // parallel to patch_views
    reference: Option<usize>,              // position in patch_views of the reference
    surface: impl Fn(usize) -> Option<&'s BitmapSurface>, // per position in patch_views
    params: &KeypointLocalizeParams,
    progress: &Progress<'_>,
) -> Result<KeypointLocalization, LocalizeError>;
// LocalizeError: OutOfMemory { bytes }, Photograph(PhotographReadError), Cancelled,
//                Input(PatchInputError)

pub fn localize_patch_cloud_keypoints(
    cloud: &PatchCloud,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    patch_views: &[Vec<u32>],
    patch_keypoints: Option<&[Vec<Option<[f64; 2]>>]>,
    references: Option<&[Option<usize>]>,  // parallel to the cloud
    surfaces: Option<&(dyn Fn(usize) -> Vec<Option<BitmapSurface>> + Sync)>, // per patch
    params: &KeypointLocalizeParams,
    progress: &Progress<'_>,
) -> Result<Vec<KeypointLocalization>, LocalizeError>;

pub fn keypoint_grid_offset(
    patch: &OrientedPatch, view: &ProjectedImage<'_>,
    keypoint: [f64; 2], params: &KeypointLocalizeParams,
) -> Option<[f64; 2]>;

pub fn view_cache_bytes(params: &KeypointLocalizeParams, channels: usize) -> usize;
```

**Why it is shaped this way.**

- **The reference is an argument, not something the kernel keeps.** The
  reference observation is stored with the point (`tracks/reference_observations`
  in the `.sfmr` file, an index within the point's own track) or held by a
  bench track (`TrackPayload::reference`), so the caller is the one that knows
  it. It passes the position of that observation in `patch_views`. `None` has the
  kernel ask the [reference-view rule](reference-view.md) instead, so a caller
  with no reference gets the same template a writer of the stored bitmap would
  pick.
- **Each starting keypoint is independently optional.** The patch views can mix
  views that carry a keypoint (an observation's stored position) with views
  that carry none (a view added by [view selection](patch-view-selection.md)
  observes nothing, so it has no keypoint); `None` starts that view at the
  point's projection `project_i(X_p)`. An all-`None` list is the same as no
  list.
- **The call is fallible because the buffers are the caller's to size.** The
  context tile grows as the square of `search` (below), so a caller that takes
  the radius from a person can ask for more than the machine holds;
  `localize_patch_keypoints` and the batch report `LocalizeError::OutOfMemory`
  instead of aborting the process, and `LocalizeError::Cancelled` when their
  `Progress` is cancelled.
- **Input that does not fit together is refused before anything is read.**
  An image of `patch_views` past `views`, keypoints not parallel to the
  views they seed, and, in the batch, a `patch_views`, `patch_keypoints` or
  `references` not parallel to the cloud are `LocalizeError::Input` with a
  `PatchInputError` naming the argument (`patch_views[3]` for a patch of the
  batch). The batch reads an empty `patch_keypoints` entry as an unseeded
  patch, so only a non-empty one must be parallel to its patch views. A
  reference position past the patch views is not an error: it names no
  view, so the reference-view rule picks one.
- **The surface is per view, from the caller.** A measured point's surface is
  one height field, but each observation sees its own texels of it (its
  visibility bits), and only the caller knows which observation a view is:
  `surface(k)` is the surface as the view at position `k` of `patch_views`
  sees it (`BitmapSurface::of_observation` or `of_point` for a stored point,
  `RenderSurface::of_image` for a bench track), `None` for the flat square.
  The batch form takes a function of the patch's position in the cloud that
  builds one patch's list as that patch is localized, so a whole cloud's
  surfaces are never held at once.
- **Every read goes through the region pool the caller made.** Each view kept
  past the pre-filter is read through one `ViewRegions`, which its renders for
  the reference-view rule, the template, its search, its search again about a
  found keypoint and its blur-matched score share
  ([view-region-pyramids.md](../camera/view-region-pyramids.md)). The result is
  the same, bit for bit, whichever way a read reaches its pixels. A read that
  fails is `LocalizeError::Photograph`, from the batch the first failing
  patch's, and a cancelled batch returns `LocalizeError::Cancelled`.
- **The batch form is parallel over points** (rayon) and takes a `Progress`
  that counts `patches` about every hundredth of the way, in order whichever
  worker finishes first, is polled for cancellation before each patch and
  between a patch's views, and, when detailed, times each sampler's renders
  in its own detail phase. A caller that shows the count, such as the Python
  binding's caller, reads it from the `Progress`.

The kernel is bound as `PatchCloud.localize_keypoints` and called per point by
the pipeline in [_embed_patches.py](../../../src/sfmtool/_embed_patches.py).

**Example.** The first view of the set is the point's reference observation.
It is the reference reported unless the grazing pre-filter turns it away or its
tile cannot be rendered at its keypoint:

```rust
let localized = localize_patch_keypoints(
    patch,
    views,
    &RegionPool::for_kernel_call(),
    patch_views,
    None,      // every view starts at the point's projection
    Some(0),   // patch_views[0] is the reference observation
    |_| None,  // the flat square: no measured surface
    &KeypointLocalizeParams::default(),
    &Progress::none(),
)?;
if let Some(reference) = localized.reference {
    let k = localized.views.iter().position(|&v| v == reference).unwrap();
    assert_eq!(localized.zncc[k], 1.0);
}
```

## What the keypoint encodes

The keypoint and its anchor relationship are defined in
[sfmr-file-format.md](../../formats/sfmr-file-format.md). For observation `j`
(`i = image_indexes[j]`, `p = point_indexes[j]`):

```
keypoint_j = project_i(X_p) + δ_j        # image px
```

`δ_j` is the shift of the surfel centre for view `i`, across the line of
sight: the reader recovers the shifted centre where the keypoint's ray meets
the plane through `X_p` facing camera `i`
(`OrientedPatch::anchored_at_keypoint`, [patch-cloud.md](patch-cloud.md)), the
centre of the patch slid onto that ray. The naive
keypoint, `project_i(X_p)`, can sit slightly off where the surfel's appearance
actually lands in a view; localization chooses `δ_j` so the keypoint sits on the
image content.

## The template: the reference render

Every view is aligned to one template, the **reference render**: the `R×R`
render of the point's reference observation at its own starting keypoint, with
the sampler the [sampler rule](../camera/image-warping.md) picks for that
observation. It is the tile a `.sfmr` stores as the point's patch bitmap
([reference-view.md](reference-view.md#the-stored-bitmap)), so the views are
placed against the same pixels every score on the bench reads them against.

**Which reference.**

1. The caller's: the position in `patch_views` of the point's stored reference
   observation, or on the bench the reference the track holds. It is matched
   by image, so a reference given at the dropped slot of a repeated image still
   counts.
2. Where the caller passes none, or the one it passes is turned away by the
   grazing pre-filter, the reference-view rule picks one from the views' renders
   at their starting keypoints, as every render of the stored bitmap does.
3. Where the rule finds no eligible view
   ([reference-view.md](reference-view.md#hard-limits)), or the photographs of
   the views it would compare differ in channel count
   ([Implementation details](#implementation-details)), there is no
   reference and no template: every view keeps its starting keypoint, unscored
   (step 3 of the algorithm below), and the point has no stored bitmap.

A single patch view is its own reference. The resolution is one function,
`resolve_reference`, which the sub-pixel refiner calls too, with the same
grazing pre-filter.

**The reference is not moved.** Aligning it to its own render would return it
where it is. Whatever error the
reference's keypoint carries is shared by every view aligned to it, so it moves
the triangulated point rather than adding reprojection error, and the
per-observation confidence, not the alignment, is where its uncertainty belongs.
The reference is returned at exactly the keypoint it was given, with ZNCC
`1.0`, and faces no gate after the grazing pre-filter.

**The template is never blurred.** A blurred template places views no closer
and lowers the curvature of the correlation peak, so the peak is placed less
precisely ([sharper-patch-bitmap.md](../../drafts/sharper-patch-bitmap.md)
Part 6). The agreement gates judge a view by its blur-matched score afterwards
(step 5), but the alignment reads the render as it is.

**One pass.** The template does not change while the views are aligned, so each
view is searched once. There are no rounds, no convergence test and no weights
that depend on the other views.

**When the reference changes** (*Set as reference* on the bench, unpinning the
reference row, a writer that picks again), the views are aligned to the new
reference at the next localization. A low score is not a reason to move a view;
only a localization moves it.

## Algorithm

For one point with patch views `G`:

1. **Deduplicate** the patch views in order (a point can carry two observations in
   one image), and **pre-filter grazing views**: drop a view whose ray is
   near-parallel to the plane (`|d̂ · n̂|` below `min_grazing_cos`), where the
   in-plane anchor is ill-conditioned, and a view the point does not project
   into.
2. **Seed.** Each remaining view's search is stated on its own **frame**: the
   patch slid onto its starting keypoint (`seed_frame`, through
   `OrientedPatch::anchored_at_keypoint`), with the patch's axes and size. Its
   offsets are in patch-grid px from that frame's centre along its axes, and
   the start is offset zero. A view with no starting keypoint, or one whose
   keypoint the slide refuses, starts from the patch itself, at the
   projection. The sampler for every render of the view is chosen once, at
   that keypoint.
3. **Resolve the reference** and render the template, as above. Where nothing
   renders to align to (the reference's tile leaves the frame or is flat at its
   keypoint, the slide refuses its keypoint, or the rule finds
   no eligible view), there is no reference: every view, the given reference included,
   keeps its starting keypoint exactly as given, unscored, and still faces the
   `max_shift_px` gate. The refiner does the
   same, so both report no reference for such a point.
4. **Per view other than the reference:**
   - render one **context tile** through the view's frame, the `R×R` core
     extended by `margin = ⌈search⌉` grid px on every side;
   - read the **member self-similarity gate** on the tile's core (below), and
     drop the view if it fails;
   - **search** the integer shift over `±margin` that maximizes the windowed
     ZNCC of the view's core against the template, by `search_strategy`
     (`Exhaustive` by default, which scores every cell and takes the
     highest; `PlusDescent` climbs from the zero shift to the nearest peak),
     then refine it to sub-pixel by the vertex of a quadratic fitted to the
     3×3 cells around the peak (see
     [Sub-pixel step](keypoint-localization-search-cache.md#sub-pixel-hand-off)).
     The view's offset is that shift, and its score is the ZNCC at the
     integer peak. A shift whose window is partly off the photograph is
     scored over its pixels on it
     ([Views partly off the photograph](#views-partly-off-the-photograph)).
     A view no shift could be scored for (under the coverage floor at every
     shift) is dropped. For a view of a measured point the 3×3
     scores the quadratic is fitted to are read through the surface instead,
     after the search made again below
     ([Through a measured patch surface](#through-a-measured-patch-surface)).
   - **render again at the found keypoint** where the shift is more than
     `REANCHOR_MIN_SHIFT` (1 grid px): the view's frame becomes the patch slid
     onto the keypoint the shift names, a context tile `REANCHOR_MARGIN` (2)
     grid px wider than the core on every side is rendered through it, and
     the shift is searched again over `±REANCHOR_MARGIN`. The new frame, shift
     and score are taken where that search finds a peak whose total shift from
     the start stays within `±margin` on both axes, so the search never
     reaches past `±search`; otherwise the first search's frame, shift and score
     stand. (Why, below.)
5. **Gates.** A searched view is dropped when its keypoint leaves the frame,
   when its keypoint sits more than `max_shift_px` from the point's projection
   (an absolute distance from `project_i(X_p)` in source px, not the move from
   its start), when its blur-matched score is finite and below
   `min_absolute_zncc`, or when it is below `min_relative_zncc` times the
   median blur-matched score of the views other than the reference. The
   **blur-matched score** is read where the alignment put the view, as the
   bench reads a row against the stored bitmap
   ([blur-matched-zncc.md](blur-matched-zncc.md) § "Scores against the stored
   bitmap"): the template as a stored bitmap (the reference's tile rendered at
   its keypoint by `render_observation_tile`, through its surface where it
   has one), the view's tile rendered at its final keypoint (through its own
   surface where it has one), and `BitmapScorer` blurring the bitmap alone to
   the tile's sharpness where it is sharper along every direction.
   The bitmap's blur assessment is read once per point, when the first view
   needs it. Where both gates are off nothing reads the score and no view is
   rendered for it.

The search, the context tile and the kernels that make them cheap are in
[keypoint-localization-search-cache.md](keypoint-localization-search-cache.md).
The quadratic step is an estimate; an accurate sub-pixel keypoint is the job of
the continuous refiner
([keypoint-subpixel-refinement.md](keypoint-subpixel-refinement.md)), which runs
after this. It resolves the reference by the same function, with the same
grazing pre-filter, so given the reference this reports it aligns to the same
observation's render; where this reports no reference, it resolves again
from the kept views at their new keypoints.

**Every render is from the source photograph.** The context tile is rendered
once per view from the source image, and every candidate shift reads it at an
integer offset, so no tile is ever re-warped from another tile and
interpolation blur cannot compound. A read at shift `d` is the view's frame
moved by `d` within its own plane. The patch slid onto the keypoint that shift
names sits on the same ray, at the depth of the plane through `X_p` facing the
camera, so the read departs from it by about `|d|·sin θ / depth` of the depth
(`θ` the viewing angle). It grows with the shift, and a little with the
keypoint's gap. Measured at the tile's corners on the Seoul bull, Kerry Park and
dino ground truths, with their keypoints as stored and with keypoints moved 3 to
25 px off the points' projections by rotating the cameras, by sliding the points
within their planes and by taking the nearest SIFT detections, its 95th
percentile, on each of those, is at most 0.05 px for shifts under 1 grid px,
0.28 px from 1 to 3 and 0.76 px from 3 to 10. Past 1 grid px the view is
rendered again through the patch slid onto the found keypoint, and the shift
left is under 2 grid px.

**A starting keypoint is not clipped.** The tile is centred on it, so the search
reaches `±search` grid px around wherever it starts, the search made again at
the found keypoint included, and `max_shift_px` then judges where the view
ended. `keypoint_grid_offset` gives how far a keypoint sits from the projection
in grid px on the params' own grid: the length of the patch's slide onto it,
read on the patch's axes turned to face the camera. The turn is the least
rotation taking the patch's normal onto the direction to the camera, built
from `atan2` of the sine and cosine of the angle between them so that it stays
finite and exact for a normal a few nanoradians from that direction or from
its opposite. A patch facing exactly away from the camera, where every half
turn about an axis in its plane is a least rotation, is turned by the half turn
about its own `v̂`, the one a bench tilt by a half turn makes, so its axes are
read as `(−û, v̂)`.

## Mapping a shift to a keypoint

`off[v]` locates the patch centre in patch-grid units on the view's frame `F_v`
(the patch slid onto the view's start, or onto the found keypoint after the
search is made again), measured from the frame's centre `c_v`. The keypoint is
the image projection of that centre:

```
center_v = c_v + off[v].s · wpp_u · û_p − off[v].t · wpp_v · v̂_p   # moved within F_v's plane
keypoint_j = ray_to_pixel_i(R_i · center_v + t_i)
```

Grid rows count downward from `+v̂`, so a positive `t` steps along `−v̂`, as in
`WarpMap::from_patch`. A view whose final offset is zero from a frame slid onto
its keypoint returns that keypoint as given. The reader's relationship
(`keypoint → anchor`, the format spec) slides the patch onto the emitted
keypoint's ray; its centre is on the same ray as `center_v`.

## Views partly off the photograph

A close view can show a point near the edge of its photograph, with part of
the patch off it. The context tile renders those pixels black and marks them
out of frame. The search scores a shift whose window has some of its support
pixels out of frame over the pixels in frame alone, so the true placement of
such a view is found rather than the best placement wholly in frame, which
for a view at the edge is a wrong one.

- **The score** (`score_cell_masked`) is the windowed ZNCC over the in-frame
  support pixels `V`: the template and the view's window are each centred
  and scaled again over `V`, per kept channel, and the channels averaged, as
  for a window wholly in frame. The template carries `√w` folded in, so its
  values over `V`, with `√w` taken out, stand for the reference's core
  there; the windowed ZNCC does not change under an affine change of either
  side.
- **The coverage floor.** The pixels in frame must hold at least
  `MIN_WINDOW_COVERAGE` (one half) of the window's weight, the **window
  coverage**; under it the shift is not scored. The window is symmetric about
  the patch centre, so a straight frame edge leaves at least half its weight
  in frame exactly when the centre, which is the view's keypoint, is on the
  photograph, and a keypoint off the photograph is not an observation the
  view can make. The floor comes from the window's shape alone; a corner of
  the frame only raises what it asks.
- **The ranking.** A ZNCC over fewer pixels is a noisier estimate, so a
  smaller overlap reaches a high score by chance more easily. A shift partly
  out of frame is ranked by the full-window ZNCC that carries the same
  evidence against chance: with Fisher's transform, `atanh(z)·√n` is about
  unit normal for unrelated content over `n` independent samples, so the
  score ranked is `tanh(atanh(z) · √ρ)`, where `ρ` is the in-frame pixels'
  effective sample size over the whole window's, at most `1` (the effective
  sample size of window weights `w` is `(Σw)² / Σw²`). The pixels of a
  render are correlated with their neighbours, which shrinks both sample
  sizes by about the same factor, so their ratio stands for the ratio of
  independent samples. A shift wholly in frame has `ρ = 1` and is ranked by
  its ZNCC unchanged. At `ρ = 3/4` a ZNCC of `0.9` ranks as `0.86`; at
  `ρ = 1/2`, as `0.78`.
- **The sub-pixel step.** The ranked scores pick the integer peak; the 3×3
  quadratic is fitted to the plain ZNCCs. The ranking's penalty changes from
  one cell to the next as the overlap does, so a quadratic through the ranked
  scores would pull the step toward the cell with more of its window in
  frame: on a synthetic view 14 px inside its photograph's edge, 0.09 px
  inward. Through the plain ZNCCs the edge view lands within 0.04 px of the
  truth there
  (`a_view_partly_off_the_photograph_is_aligned_to_its_true_position`). A
  view's `zncc` at a peak partly out of frame is the plain ZNCC over its
  in-frame pixels.

A tile with every pixel in frame has no such shift: its search is the dense
search over the correlation maps alone, bit for bit the search of any tile
wholly in frame. The shifts wholly in frame of a tile that has some pixels
out of frame are scored from those maps too, bit for bit
(`shifts_wholly_in_frame_score_the_same_whatever_else_is_out_of_frame`).

The rest of the localizer reads such a view consistently. The member gate
reads its core over the samples in frame (§ "The member self-similarity
gate"). The agreement gates read the blur-matched score, which correlates the
samples that carry data in both the view's tile and the bitmap, so the
pixels off the photograph take no part. The sub-pixel refiner solves a view
whose core is partly off the photograph at its start over the support pixels
two grid px inside it, under the same floor
([keypoint-subpixel-refinement.md](keypoint-subpixel-refinement.md#a-core-partly-off-the-photograph)).

## Through a measured patch surface

A measured point's patch is its included texels, each displaced along the
frame's normal by its height
([patch-surface.md](../reconstruction/patch-surface.md)), and each
observation sees only the texels its visibility bits mark.

**The window follows the render.** A score of renders through the surface
weighs every sample that carries data equally, since the surface's mask
already says which samples carry data; a score that reads a render on the
flat square weighs its samples by `window`, the round window, whether or not
the point is measured, since the flat square has data in the corners where
it departs most from the surface; and a score that compares a render through
the surface with one on the flat square reads the round window
(`PatchWindow::for_render`, `TileRender::pair`,
[patch-view-selection.md](patch-view-selection.md#the-shared-render-and-score-helpers)).
Every support a render on the flat square is read over is built for flat
renders, which each reader of one checks in a debug build
(`Support::debug_assert_scores_flat`). The reference-view rule that picks a
reference where the caller names none reads each view's tile through the
surface the caller gives it, as the stored bitmap's writer does.

**A view of a measured surface that is not flat gets the step through the
surface alone.** Its starting keypoint is where an earlier localization on
the flat square, or the step that placed it before, found its lock; the step
through the surface refines it. So the localizer renders no context tile for
it and runs no integer search: the step below scores the view's start and
its eight neighbours, the cell `(0, 0)` of the frame slid onto its start
standing as the integer peak. The step's reach is one grid px on each axis
(`SURFACE_STEP_REACH`), the cells it reads, and the step places the view by
this rule (`step_from_scores`):

- where a neighbour of the start scores higher than the start, the start is
  not the maximum of the cells read, and the view moves to the best-scoring
  cell, one grid px on each axis it differs on;
- otherwise the start is the maximum, and the offset is the vertex of the
  quadratic through the scores, by the rule of the flat step (§ "Sub-pixel
  hand-off" of
  [keypoint-localization-search-cache.md](keypoint-localization-search-cache.md#sub-pixel-hand-off)):
  the 3×3 fit where the scores are a peak to second order, else a parabola
  on each axis, which about a maximum is concave or has no curvature, an
  axis with no curvature or a missing neighbour staying at the start. A
  vertex one grid px or more from the start on an axis is held at one grid
  px on that axis.

A view moved to the best cell, or held at the reach, is placed there and
listed in `KeypointLocalization::clamped_at_reach`: its answer lay at or past
the step's reach, a sign its surface may no longer be near the lock its
keypoint was found at, as after a change of pose. It is not searched on the
flat square. Only a fit about the maximum whose vertex lies inside the reach
gives a sub-pixel position. Without the search, a parabola through an axis
whose scores curve upward about the start would have its vertex at a minimum
and point away from the better neighbour; the start being the maximum is
what makes the fit's vertex a peak. The member self-similarity gate reads
the view's own core on the flat square at its start. A view of a point whose surface is
flat, every texel included at height `0`, has the same renders on the flat
square as through the surface, and gets both steps, the integer search and
then the step through the surface, as an unmeasured point gets the search and
its flat step.

The sub-pixel step reads the patch itself for a view the caller gives a
surface, and for every view of a point whose reference has one:

- **The template** is the reference's render through its surface at its
  keypoint, over the window's texels it shows (`BitmapSurface::shows_sample`:
  included and marked seen), or the flat template over every texel of the
  window where the reference has no surface. For each view it is z-normalized again over the
  texels that view shares with it: those its own surface shows, every one
  where it has none.
- **The scores.** The integer peak and each of its eight neighbours is the
  view's frame moved by that cell within its own plane, the surface riding
  with the frame, which is the slide model of the refiner
  ([keypoint-subpixel-refinement.md § Through a measured patch surface](keypoint-subpixel-refinement.md#through-a-measured-patch-surface)):
  each texel's place on the surface moves by the same in-plane step, its
  height along the normal unchanged. Each cell is rendered directly from the
  photograph through `WarpMap::from_patch_surface` of the moved frame, with
  the sampler chosen from the map through the surface
  (`SamplerChoice::for_observation_on_surface`), and scored over the shared
  texels by the same per-channel windowed ZNCC the search computes. A
  neighbour outside the window of the search that found the peak, past
  `±search` of the view's start, or whose render leaves the photograph or the
  surface, is missing, as a cell out of the window or under the coverage
  floor is to the flat step. Where the render at the peak itself leaves the
  photograph or the surface, the shared texels are cut to those at least one
  grid px inside both there (`core_inside_photograph`), so each neighbour's
  render still lands, and the nine cells are scored over those alone,
  provided they hold at least `MIN_WINDOW_COVERAGE` of the shared texels'
  weight.
- **The step** is the vertex of the quadratic through those scores, by the
  same rule as on the flat square (§ "Sub-pixel hand-off" of
  [keypoint-localization-search-cache.md](keypoint-localization-search-cache.md#sub-pixel-hand-off)),
  and the view's `zncc` is the score at the integer peak through the surface.
  A view whose peak cannot be scored there (fewer than eight texels shared
  with the reference, no channel with texture over them, or a render at the
  peak off the photograph or the surface past what the cut above admits) is
  dropped, as a view the search
  could not score is. A reference whose surface shows fewer than eight texels
  at its keypoint, or whose render through it leaves the photograph or the
  surface, gives nothing to align to, and every view keeps its start,
  unscored, as where the reference has no tile.
- **The agreement gates** read the blur-matched score of each view's tile
  through its surface against the reference's bitmap through its surface
  (`render_observation_tile`), over the samples both show: the score the
  bench reads a measured track's rows by. The `max_shift_px` gate reads the
  keypoint the step placed. The member self-similarity gate reads the view's
  flat core.
- **A view with no surface of a point whose reference has none** is
  localized exactly as on the flat square, its scores and its gate readings
  included, even where other views of the point have surfaces.

**Who passes surfaces.** `PatchCloud.localize_keypoints` (and so `sfm xform
--localize-keypoints`) passes each observation's surface where the
reconstruction holds a patch surface at the localizer's resolution and the
point is measured (`BitmapSurface::of_point`). The bench's evaluation, and so
each row's `seed_shift_px`, and a bench fit's localize pass, and so Refit All
Points, pass the track's surface in its frame at the localizer's resolution
(`RenderSurface::of_track`, `of_image`). Add Image to Tracks, whose search is
`TrackReferences::search`, fits the same sub-pixel step through a measured
point's surface about its own flat integer peak
([add-image-to-tracks.md § Through a measured patch surface](../reconstruction/add-image-to-tracks.md#through-a-measured-patch-surface)).
Candidate spawning and `sfm embed-patches` render the flat square: their
points have no surface.

**Why the step re-scores, rather than handing the peak to the refiner.** The
other way to put the sub-pixel step on the surface is to stop at the flat
integer peak and run the sub-pixel refiner through the surface from there.
The fit already does that after the localizer; `--localize-keypoints` and the
evaluation's reading would have to run it too, and the agreement gates, which
the kernel applies at the keypoint it places, would have to wait for the
refiner or move out of the kernel to its callers, since the refiner never
drops a view. Re-scoring costs nine `R×R` renders per view and keeps the gates
where they are. On the measured copies of the four ground truths below, it
adds 0.04 s (Seoul bull) to 1.0 s (dino) to a localization that takes 0.02 to
0.49 s on the flat square, where running the refiner through the surface
after the localization takes 0.06 to 1.2 s, 18% to 43% more than the
re-scoring adds. Neither places keypoints much nearer the truth than the
other on the synthetic relief below.

**Measured.** On copies of the dino and Seoul bull (v02) ground truths
converted with `--add-patch-bitmaps --to-patch-surfaces --refine-normals`
(1237 of 1243 points measured on dino, 245 of 275 on the bull), a refit of
every point (`refit_points`), with each measured view placed by the step
through the surface alone, was compared with the refit of an earlier build
that searched every view on the flat square and read every score with the
round window:

| | dino | bull |
|---|---|---|
| leave-one-out reprojection, median / p90 px, searched first | 0.1191 / 0.299 | 0.1560 / 0.438 |
| leave-one-out reprojection, median / p90 px, step alone | 0.1123 / 0.290 | 0.1521 / 0.425 |
| measured rows nearer their leave-one-out reprojection | 56.0% | 53.9% |
| measured rows more than 2 px from where the search put them | 12 | 0 |
| measured rows held at the step's reach | 136 of 22,168 | 81 of 882 |
| refit → masked plane → refit: patches flagged inconsistent | 9.0% (11.4% searched first) | 19.0% (19.8%) |

The leave-one-out reprojection of a row is its point triangulated from the
same refit's other keypoints, projected into its image. Six of dino's twelve
rows more than 2 px apart are rows the search carried 5 to 11 px from the
ground truth's keypoints, to 3.8 to 9.8 px from their leave-one-out
reprojection; the step alone, held at its reach, leaves them 0.5 to 2.7 px
from it. The other six end 1.1 to 3.4 px from their leave-one-out
reprojection, where the search put them 0.1 to 0.9 px from it. The
inconsistency is the share of measured patches the surface-consistency check
of a refit, a masked-plane run and a second refit flags.
A unit test with the true heights
([surface_tests.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize/surface_tests.rs))
places keypoints within 0.02 to 0.04 px of the truth through the surface
where the flat step leaves 0.34 to 0.54 px.

## Outputs

`KeypointLocalization` holds parallel arrays over the **kept** views, in the
input order:

- `views`: the kept image indices. The reference observation is always kept
  when its render is the template. Every other view can be dropped, so the set
  can hold one view, or none, for the caller's `min_views` cull to remove.
  Where there was nothing to align to, every view is kept at its start unless
  the `max_shift_px` gate drops it;
- `keypoints`: the localized keypoint per kept view, source px; the reference's
  is its starting keypoint, exactly;
- `offsets_px`: the keypoint's distance from the point's projection, source px;
- `zncc`: the plain ZNCC against the template at the search's integer peak,
  read through the surface for a view whose sub-pixel step reads it there:
  `1.0` for the reference, `NaN` for a view that was not searched because there
  was no template. No gate reads it;
- `blur_matched_zncc`: the blur-matched score against the template at the
  final keypoint, the one the agreement gates judge: `1.0` for the reference,
  `NaN` for a view that was not searched, and for every view when both gates
  are off;
- `reference`: the image index of the reference observation the views were
  aligned to, or `None` where they were aligned to nothing;
- `clamped_at_reach`: the image indices of the kept views of a measured
  surface that is not flat that the step through the surface held at its
  reach (§ "Through a measured patch surface"), in the order of `views`.

## Parameters (defaults)

| parameter | default | meaning |
|---|---|---|
| `search` | 6 | the reach of each view's search around its starting keypoint, patch-grid px: the context tile's margin on every side, and the `±search` shift window |
| `max_shift_px` | 3 | drop a view whose keypoint sits more than this from the point's projection (source px); never applied to the reference |
| `min_relative_zncc` | 0.7 | drop a view whose blur-matched score against the template falls below this fraction of the median over the views other than the reference; `0` disables |
| `min_absolute_zncc` | 0.5 | drop a view whose blur-matched score against the template is finite and below this floor, however many views remain; `0` disables |
| `max_member_zncc_self_similarity_radius` | 2.5 | drop a view whose own core's [ZNCC self-similarity radius](zncc-self-similarity-radius.md) is above this (patch-grid px); `0` disables, and `3` or more rejects nothing; see [The member gate's default](#the-member-gates-default) |
| `min_grazing_cos` | 0.1 | pre-filter a view whose ray is near-parallel to the plane (`|d̂·n̂|` below this) |
| `resolution` | 24 | the `R×R` patch grid the template and the ZNCC are scored on |
| `window` | `GaussianDisk { sigma: 0.6 }` | per-pixel scoring weight and support, as the other patch kernels take it, of every score that reads a render on the flat square; a score of renders through a measured surface weighs each sample with data equally (§ "Through a measured patch surface") |
| `sampler` | the sampler rule | which sampler renders each view's tiles, chosen once per view at its starting keypoint ([image-warping.md](../camera/image-warping.md) § "Choosing the sampler per view"), so the localizer reads a view through the sampler the bench and the stored bitmap read it through |
| `search_strategy` | `Exhaustive` | how each view's shift grid is traversed: `Exhaustive` or `PlusDescent`; see [How the alignment was measured](#how-the-alignment-was-measured) |

The patch size is carried by the frame the kernel is handed (the `(u, v)`
half-vectors). Setting `min_absolute_zncc`, `min_relative_zncc` or
`max_member_zncc_self_similarity_radius` to `0` (or a non-finite value) disables
that gate exactly: the relative bar reads `0` as "off" rather than as a bar at
zero, so a caller that asked for no gate keeps even an anti-correlated view and
its number, which is what a *reading* of a track rather than a fit of one needs
([editable-track.md](../bench/editable-track.md)).

## The member self-similarity gate

A view whose own tile fixes no 2D position (a flat sky or water crop, a lone
straight edge) matches itself a few pixels away, so its ZNCC against anything
cannot place it. The member gate refuses such a view before it is searched.

It reads each view's own `R×R` core at its starting offset, cut from the context
tile rendered for its search, with the default `SelfSimilarityParams`
(`max_radius` `r = 3`), read
[the overlap way](zncc-self-similarity-radius.md#the-overlap-reading): at each
shift only the samples both windows hold inside the core are correlated, so no
pixel of the tile around the core enters the reading, and the radius does not
depend on the search radius. A core with a pixel out of frame is read over its
samples in frame, as the search scores it there: the edge of the photograph is
not texture of the view's, and read as data the black beyond it would pin a
flat view at the frame's corner.
The reference is not read: it is not moved, so it is not placed by its own
texture.

A view passes when its radius is at or below the bar
(`KeypointLocalizeParams::admits_member_zncc_self_similarity_radius`). A `NaN`
radius fails an active gate. A bar of `0` or a non-finite bar is off, and the
radius is then not read at all. The radius reads at most `r`, which stands for
"that far or further", so a bar of `r` or more reads every view and turns none
out. A flat tile reads `r` and so does a straight edge, since each matches
itself along the whole search.

### The member gate's default

The default, `DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS`, is `2.5` patch-grid
px, the same bar as the bench's `BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS`. The
user chose it from a sweep on the seoul_bull and kerry_park ground truths: two
measurements run with the gate off and with the gate at bars from 1 to 2.9. The
sweep was run when the localizer aligned views to a leave-one-out consensus of
the other views; the gate reads each view's own tile at its starting keypoint,
which did not change with the alignment, so the radii it judges are the same.

The sweeps read the radius of a tile rendered `r` px wider than the core, with
the core as the template. The overlap reading the gate uses reads a few
hundredths of a grid px shorter on average and gives a different verdict on 1%
to 3% of views at 2.5, nearly all a pass where the wider tile's reading fails,
so the bar means nearly the same on it
([zncc-self-similarity-radius.md](zncc-self-similarity-radius.md#why-only-the-bitmap-is-read)).

The [add-image-to-tracks harness](../../../scripts/add_image_to_tracks/README.md),
default rule, resected pose, summed over every image. *Recall* is the known
tracks rejoined, *> 2 px* the rejoined keypoints over 2 px from the ground
truth's, *extra* the tracks joined that the image was not in, *x bad* those whose
new observation's residual after retriangulation is over 2 px, and *x worse*
those whose largest residual grew by more than 1 px:

| member gate | seoul recall | > 2 px | extra | x bad | kerry recall | > 2 px | extra | x bad | x worse |
|---|---|---|---|---|---|---|---|---|---|
| off | 91.2% | 20 | 126 | 0 | 90.0% | 14 | 1432 | 2 | 18 |
| radius ≤ 1 | 39.7% | 10 | 50 | 0 | 24.4% | 10 | 299 | 3 | 13 |
| radius ≤ 1.5 | 66.7% | 17 | 74 | 0 | 46.7% | 12 | 625 | 5 | 15 |
| radius ≤ 2 | 76.8% | 19 | 94 | 0 | 66.2% | 12 | 846 | 0 | 7 |
| **radius ≤ 2.5 (default)** | **80.4%** | **19** | **106** | **0** | **73.8%** | **12** | **985** | **0** | **6** |
| radius ≤ 2.9 | 81.2% | 19 | 104 | 0 | 75.7% | 13 | 1010 | 0 | 6 |

The localizer over each ground truth's own tracks, every finite point, each view
seeded at the point's projection, each kept view's keypoint against the ground
truth's observation (1233 observations on seoul_bull, 2193 on kerry_park):

| member gate | seoul kept | err med / p90 px | > 2 px | points under 2 views | kerry kept | err med / p90 px | > 2 px | points under 2 views |
|---|---|---|---|---|---|---|---|---|
| off | 97.8% | 0.185 / 0.789 | 35 | 0 | 98.5% | 0.170 / 0.664 | 51 | 1 |
| radius ≤ 1.5 | 72.5% | 0.156 / 0.692 | 32 | 53 | 58.7% | 0.149 / 0.585 | 32 | 99 |
| radius ≤ 2 | 83.7% | 0.169 / 0.823 | 41 | 29 | 75.0% | 0.160 / 0.624 | 42 | 54 |
| **radius ≤ 2.5 (default)** | **87.0%** | **0.173 / 0.796** | **39** | **21** | **82.4%** | **0.161 / 0.602** | **43** | **39** |
| radius ≤ 2.9 | 88.0% | 0.173 / 0.792 | 39 | 17 | 84.4% | 0.164 / 0.633 | 45 | 33 |

At 2.5 the harness recovers 80.4% of the known tracks on seoul_bull and 73.8% on
kerry_park, against 91.2% and 90.0% with the gate off. On kerry_park it adds 0 bad extra
observations and 6 that make a track's largest residual worse, against 2 and 18
with the gate off. Against the current ground truths the sightings it turns
out are about as accurate as the ones it keeps: over the known tracks the
harness's default rule accepts with the gate off, those whose new view's core
reads the largest radius land within 1 px of the ground truth 96.6%
(seoul_bull, 119) and 98.7% (kerry_park, 318) of the time, against 97.9% and
98.5% for a radius under 1.

The lost recall is not taken as a reason to loosen the bar. On seoul_bull the
ground-truth sightings that read over 2.5 are mostly smooth surfaces (the
bull's bronze) seen where the patch covers only a few image pixels: at a texel
scale under 0.5 image px per patch-grid px, 48.6% of sightings read over 2.5,
against about 1% at 0.75 and above. Those patches should have been bigger, and
the ground truths are to be revised with SfM Explorer showing the radius. The
radius is measured in patch-grid px, so a grid finer than the image pixels it
samples renders a smooth tile that matches itself a few grid px away; whether
a radius read in image px would separate the views better is the open question
in [zncc-self-similarity-radius.md](zncc-self-similarity-radius.md).

## How the alignment was measured

Aligning to the reference render replaced congealing, which aligned each view
over several rounds to the robust (IRLS) mean of all the other views and scored
it by that leave-one-out ZNCC. The two are compared on the seoul_bull (259
tracks) and kerry_park (380 tracks) ground truths, every point with at least
three views, by the harness in
[`scripts/keypoint_localization/`](../../../scripts/keypoint_localization/README.md),
which has the commands, the full tables and the views kept. Congealing is built
from commit `83ffb08e`, the last with it; the alignment includes the 3×3
quadratic sub-pixel step. These figures were recorded on 2026-10-09.

**Protocol.** The poses the ground truth stores are taken as correct, and a
view's ground-truth keypoint is the projection of the patch centre. At a
displacement of 0 every view starts at its stored keypoint; at `d` px every
view starts `d` px from its ground-truth keypoint in a random direction. The
agreement bars and `max_shift_px` are off and the member gate is at its
default. Two variants differ in the reference:

- **Reference displaced**, the comparison on equal terms: the reference starts
  `d` px off like every other view, as its keypoint does in real use.
- **Reference stored**: the reference keeps its stored keypoint, which gives
  the alignment a template rendered at an almost correct keypoint and
  congealing none. This favours the alignment; it is how the alignment was
  first measured.

Two biases remain in both. The ground-truth points were triangulated from
keypoints that congealing placed, which favours congealing at 0 px. And the
ground-truth poses are themselves solved, so a residual of about 0.15 to 0.3 px
is the floor of either method.

Two errors are read per kept view:

- the **raw error**, its distance from the ground-truth keypoint. A view
  aligned to a displaced reference carries the reference's offset with it, so
  with the reference displaced the alignment's raw error is close to `d` even
  where the views agree perfectly with each other;
- the **re-triangulated residual**, its reprojection residual after the track
  is re-triangulated from its kept keypoints at the ground-truth poses. This
  leaves out an offset all views share, so it is the measure that compares the
  two methods with the reference displaced. A few tracks per run fail to
  re-triangulate (residual over 5 px; 0 to 5 per cell) and weigh heavily on
  the mean, so the median is the steadier figure.

**Re-triangulated residual, mean / median (px), reference displaced:**

| dataset | disp px | congealing | "+"-descent | exhaustive |
|---|---|---|---|---|
| seoul_bull | 0 | **0.357 / 0.261** | 0.428 / 0.263 | 0.436 / 0.264 |
| seoul_bull | 0.5 | 0.349 / 0.271 | **0.340 / 0.265** | 0.369 / 0.272 |
| seoul_bull | 1 | 0.355 / 0.279 | **0.346 / 0.262** | 0.373 / 0.263 |
| seoul_bull | 2 | 0.522 / 0.316 | 0.623 / 0.331 | **0.439 / 0.292** |
| seoul_bull | 3 | 0.954 / 0.427 | 1.276 / 0.633 | **0.796 / 0.412** |
| kerry_park | 0 | 0.207 / 0.160 | **0.202 / 0.156** | 0.232 / 0.157 |
| kerry_park | 0.5 | 0.216 / 0.164 | **0.204 / 0.158** | 0.236 / 0.159 |
| kerry_park | 1 | 0.252 / 0.177 | 2.469 / 0.163 | **0.240 / 0.160** |
| kerry_park | 2 | 0.672 / 0.290 | 4.387 / 0.437 | **0.527 / 0.254** |
| kerry_park | 3 | 2.185 / 0.751 | 1.942 / 1.469 | **1.297 / 0.712** |

The "+"-descent figures here and below are from before its walk moved on to a
diagonal neighbour that beats the cell it stopped at
([keypoint-localization-search-cache.md](keypoint-localization-search-cache.md#-descent)).
Run again since, its medians in this table move by at most 0.022 px.

**Raw error, mean / median (px), and the share of views more than 1.5 px from
the ground truth, reference displaced:**

| dataset | disp px | congealing | "+"-descent | exhaustive |
|---|---|---|---|---|
| seoul_bull | 0 | 0.559 / 0.306, 5.9% | 0.509 / 0.284, 5.9% | 0.607 / 0.284, 6.7% |
| seoul_bull | 1 | 0.904 / 0.754, 10.2% | 1.135 / 1.000, 13.1% | 1.176 / 1.000, 14.0% |
| seoul_bull | 3 | 2.727 / 2.644, 88.5% | 3.158 / 3.000, 95.9% | 3.022 / 3.000, 95.9% |
| kerry_park | 0 | 0.250 / 0.180, 0.6% | 0.247 / 0.174, 0.9% | 0.271 / 0.175, 1.4% |
| kerry_park | 1 | 0.746 / 0.659, 7.2% | 0.915 / 0.894, 7.2% | 0.931 / 0.897, 7.2% |
| kerry_park | 3 | 2.380 / 2.255, 73.9% | 2.984 / 2.970, 86.7% | 2.781 / 2.698, 83.8% |

**Reference stored, mean / median (px):**

| dataset | disp px | method | raw error | re-triangulated | over 1.5 px |
|---|---|---|---|---|---|
| seoul_bull | 1 | congealing | 0.796 / 0.614 | 0.363 / 0.278 | 8.3% |
| seoul_bull | 1 | "+"-descent | **0.510** / 0.290 | 0.363 / **0.265** | **5.8%** |
| seoul_bull | 1 | exhaustive | 0.604 / **0.289** | **0.359** / 0.269 | 6.6% |
| seoul_bull | 3 | congealing | 1.945 / 1.799 | 0.720 / 0.377 | 60.3% |
| seoul_bull | 3 | "+"-descent | 0.759 / 0.318 | 0.635 / 0.329 | 11.7% |
| seoul_bull | 3 | exhaustive | **0.636 / 0.306** | **0.407 / 0.275** | **7.4%** |
| kerry_park | 1 | congealing | 0.645 / 0.554 | 0.254 / 0.177 | 5.0% |
| kerry_park | 1 | "+"-descent | **0.263 / 0.182** | **0.210 / 0.158** | **1.0%** |
| kerry_park | 1 | exhaustive | 0.292 / **0.182** | 0.242 / 0.160 | 1.4% |
| kerry_park | 3 | congealing | 2.005 / 1.859 | 4.894 / 0.550 | 61.0% |
| kerry_park | 3 | "+"-descent | 1.156 / 0.332 | 1.205 / 0.571 | 24.6% |
| kerry_park | 3 | exhaustive | **0.681 / 0.278** | **0.635 / 0.301** | **10.7%** |

**Time per track** with the reference given, from the stored keypoints, by
track length, in ms: the best of three single-threaded runs of the harness
(`--threads 1`), each method run on a point straight after the others, so the
ratios hold better than the absolute times on this machine's mixed cores. The
long tracks are 10 tracks per length range of a DnDTabletop reconstruction
and 10, 10 and 20 of a DinoLedge one, spread evenly over each range by the
harness's `--bins` option:

| dataset | views | congealing | "+"-descent | exhaustive | exhaustive / "+"-descent | exhaustive / congealing |
|---|---|---|---|---|---|---|
| seoul_bull | 3-5 | 1.34 | **0.46** | 0.56 | 1.21 | 0.42 |
| seoul_bull | 6-10 | 2.65 | **0.87** | 1.05 | 1.21 | 0.40 |
| kerry_park | 3-5 | 1.91 | **1.02** | 1.13 | 1.12 | 0.60 |
| kerry_park | 6-10 | 3.57 | **1.82** | 2.08 | 1.15 | 0.58 |
| kerry_park | 11-20 | 5.08 | **2.98** | 3.47 | 1.16 | 0.68 |
| kerry_park | 21+ | 6.29 | **4.83** | 5.69 | 1.18 | 0.90 |
| DnDTabletop | 20-49 | 10.89 | **8.02** | 9.16 | 1.14 | 0.84 |
| DnDTabletop | 50-99 | 17.39 | **13.56** | 15.36 | 1.13 | 0.88 |
| DnDTabletop | 100-199 | 38.00 | **31.65** | 36.33 | 1.15 | 0.96 |
| DnDTabletop | 200-399 | **49.22** | 50.36 | 57.98 | 1.15 | 1.18 |
| DinoLedge | 20-49 | **7.55** | 7.57 | 8.44 | 1.11 | 1.12 |
| DinoLedge | 50-99 | **12.47** | 13.83 | 15.62 | 1.13 | 1.25 |
| DinoLedge | 100-199 | **8.15** | 22.81 | 23.16 | 1.02 | 2.84 |

At the default `search` of 6 (a 13×13 shift grid) the exhaustive search costs
1.1 to 1.2 times the "+"-descent per track at every length. Per search it
takes 113 µs against the descent's 50 µs, but rendering the views and the
reference is about 90% of the localizer's time either way, and a whole
`embed_patches` run takes the same time with either: the best of two runs is
0.84 to 0.87 s on kerry_park and 0.24 to 0.25 s on seoul_bull with all
threads. The cost grows with the window: at `search` 9 (19×19, wider than the
AVX2 grid kernel takes, so the scalar kernel runs) the exhaustive search costs
1.2 to 2.0 times the descent per track (1.7 to 2.0 on DnDTabletop, 1.2 to 1.8
on DinoLedge). That matters
to the bench, whose evaluation widens the window by the farthest starting
keypoint's offset: its `search` is the track's `max_shift_px` (6 by default)
plus that offset, so a seed more than 1 grid px off takes it past 7 and the
whole window is scored in the scalar kernel.

Where the point has no reference and the reference-view rule picks one, the
pick adds a mean of 1.4 ms per track on seoul_bull and 3.9 ms on kerry_park.

What it shows:

- **With the exhaustive search, the default, the alignment is as accurate as
  congealing or more by the median, on equal terms, and less accurate by the
  mean at small displacements.** With the reference displaced, its
  median re-triangulated residual is level with congealing's from the stored
  keypoints (0.264 against 0.261 px on seoul_bull, 0.157 against 0.160 on
  kerry_park) and at 0.5 px on seoul_bull (0.272 against 0.271), and lower at
  every other displacement: on seoul_bull 0.263, 0.292 and 0.412 against
  0.279, 0.316 and 0.427 at 1, 2 and 3 px; on kerry_park 0.159, 0.160, 0.254
  and 0.712 against 0.164, 0.177, 0.290 and 0.751 at 0.5 to 3 px. Its means
  are higher than congealing's from 0 to 0.5 px on both captures and at 1 px
  on seoul_bull (0.436 against 0.357 px on seoul_bull from the stored
  keypoints, 0.369 and 0.373 against 0.349 and 0.355 at 0.5 and 1 px), and
  lower from 2 px. The higher means do not come from a few tracks that fail
  to re-triangulate: at 0.5 and 1 px on seoul_bull no exhaustive track is
  over 5 px; with every track whose mean residual is over 2 px left out, the
  exhaustive search's mean is still higher (0.343 against 0.323 px on
  seoul_bull at 0 px, 0.212 against 0.200 and 0.225 against 0.209 on
  kerry_park at 0 and 0.5 px); and from 0 to 1 px it has more tracks whose
  mean residual is over 1 px, 7 to 12 per cell against 4 to 9. Its residuals
  have a heavier tail, spread over more tracks than congealing's.
- **The "+"-descent is level with the exhaustive search by the median near
  the truth, slightly better by the mean and the share of views on a side
  peak, and worse farther off.** From 0 to 1 px its median is within 0.007 px
  of the exhaustive search's; its mean is lower (0.340 and 0.346 against 0.369
  and 0.373 px on seoul_bull at 0.5 and 1 px, 0.202 and 0.204 against 0.232
  and 0.236 on kerry_park at 0 and 0.5 px) except on kerry_park at 1 px; and
  fewer of its views are more than 1.5 px off (from the stored keypoints 5.9%
  against 6.7% on seoul_bull and 0.9% against 1.4% on kerry_park, and with the
  reference stored at 1 px 5.8% and 1.0% against 6.6% and 1.4%). From 2 px its
  median is higher (0.331 and 0.633 on seoul_bull, 0.437 and 1.469 on
  kerry_park), where it stops at a nearer, lower peak; at 2 and 3 px it is
  above congealing too. On kerry_park at 1 and 2 px it also has tracks that
  fail to re-triangulate (means 2.469 and 4.387 px).
- **With the reference stored the alignment places views far closer**, from
  0.5 px up: at 3 px 7.4% (seoul_bull) and 10.7% (kerry_park) of the
  exhaustive search's views are more than 1.5 px off against congealing's
  60.3% and 61.0%. That advantage comes from the reference's correct keypoint,
  which in real use carries error too.
- **The raw errors with the reference displaced** favour congealing from
  0.5 px, by about the displacement, which is the reference's offset that every
  aligned view shares and that moves the point rather than adding reprojection
  error.
- **Why the alignment replaced congealing.** It scores and places each view
  against the same render the point stores, the one the bench, the scores and
  the stored bitmap read, so a view's keypoint and its score mean the same
  thing everywhere; it has no rounds, no weights and no basis cap; and with
  the exhaustive search it is as accurate or more by the median residual. It
  is not faster everywhere: per track it takes 0.40 to 0.90 times congealing's
  time on the ground truths and 0.84 to 0.96 times on DnDTabletop tracks of 20
  to 199 views, but 1.18 times on DnDTabletop tracks of 200 views or more and
  1.12 to 2.84 times on DinoLedge tracks of 20 to 199 views.
- **There is no coarse level.** Before the 3×3 fit, with the reference stored,
  a half-resolution coarse level lowered the error from starting keypoints
  3 px off, and 2 px off on kerry_park, and raised it from 0 to 1 px on both
  captures and from 2 px on seoul_bull (mean raw error 0.63 against 0.48 px
  from the stored keypoints on seoul_bull, 0.68 against 0.54 px at 2 px; 0.37
  against 0.29 px from the stored keypoints on kerry_park), at 1.5 to 1.7
  times the descent's time per track.
- **The exhaustive search is the default.** It finds the highest peak in the
  window, which on these captures is the true one more often than the peak
  nearest a start 2 px or more off is. Near the truth it is level with the
  descent by the median and slightly worse by the mean and the share of views
  on a side peak; that is the cost of the default. The
  "+"-descent remains as `SearchStrategy::PlusDescent` for a caller that wants
  the 11 to 18% of the time per track it saves.

### The agreement gates on the blur-matched score

The gates `min_absolute_zncc` and `min_relative_zncc` read the blur-matched
score against the reference render at each view's final keypoint. Their bars
were measured on the seoul_bull and kerry_park ground truths with the
reference stored and the gates off, by the `align_vs_congealing` example
recording each kept view's scores
([scripts/keypoint_localization/README.md](../../../scripts/keypoint_localization/README.md)),
one table per starting displacement, over the views the exhaustive search kept
(the reference left out): a **good** view is within 1 px of the ground-truth
keypoint, a **bad** one more than 1.5 px from it. Each cell is the share of
good / bad views a bar drops, for the search's plain ZNCC at its integer peak
(which the gates read before), the plain score against the reference render
at the final keypoint, and the blur-matched score there:

| dataset, disp | views | good / bad | absolute 0.5: search / plain / blur-matched | relative 0.7: search / plain / blur-matched |
|---|---|---|---|---|
| seoul_bull, 0 px | 868 | 776 / 68 | 0.6 / 0.6 / 0.6% of good; 14.7 / 14.7 / 14.7% of bad | 0.6 / 0.5 / 0.5%; 8.8 / 8.8 / 8.8% |
| seoul_bull, 0.5 px | 875 | 782 / 67 | 0.6 / 0.6 / 0.6%; 9.0 / 9.0 / 9.0% | 0.5 / 0.5 / 0.5%; 4.5 / 4.5 / 4.5% |
| seoul_bull, 1 px | 868 | 774 / 67 | 0.6 / 0.6 / 0.6%; 9.0 / 9.0 / 9.0% | 0.5 / 0.5 / 0.5%; 4.5 / 4.5 / 4.5% |
| kerry_park, 0 px | 2834 | 2768 / 45 | 0.4 / 0.4 / 0.4%; 15.6 / 17.8 / 15.6% | 0.3 / 0.3 / 0.3%; 13.3 / 13.3 / 11.1% |
| kerry_park, 0.5 px | 2814 | 2741 / 46 | 0.4 / 0.4 / 0.4%; 15.2 / 17.4 / 15.2% | 0.3 / 0.3 / 0.3%; 17.4 / 15.2 / 13.0% |
| kerry_park, 1 px | 2816 | 2732 / 45 | 0.4 / 0.4 / 0.4%; 15.6 / 17.8 / 15.6% | 0.3 / 0.3 / 0.3%; 11.1 / 13.3 / 15.6% |

The bitmap is blurred for 21% of kerry_park's views (602 of 2834 at 0 px,
raising the score by 0.028 at the median) and for 22 of seoul_bull's 868, so
on seoul_bull the blur-matched score is the plain one almost everywhere. The
bad views are few (45 to 68 per table), so one view moves a share by 1.5 to 2
points; at that resolution the three scores drop the same share of good views
at either bar, and the blur-matched score drops between two fewer and two more
bad views than the search's score. The absolute bar at 0.6, which drops 1.1% to
1.3% of kerry_park's good views on the search's score, drops 0.7% to 0.8% on
the blur-matched one. On four solves (dino_dog_toy, MossyRailing,
ChristmasTreeWithPresents, AltonaGalleryInTheParkBoyReading; 600 tracks each,
0 px) the three scores differ by at most 0.5 points at either bar. The
defaults stay at 0.5 and 0.7.

**What it costs.** Scoring a view blur-matched renders its tile once more at
the patch resolution, anchored at its final keypoint, and correlates it with
the template, blurring the template where the pair calls for it; the render
dominates. The search's context tile cannot stand in for it, since it is
rendered around the starting keypoint with a margin. Timed with the
`align_vs_congealing` example on one thread at 0 px with the reference stored,
`--default-gates` against the gates off, the mean of five runs after two to
warm up: a track takes 0.92 ms rather than 0.60 ms on seoul_bull (259
tracks) and 2.54 ms rather than 1.73 ms on kerry_park (380 tracks), about 1.5
times. With both gates off, as on the bench and in the example's other runs,
no view is scored this way and nothing is added.

### A spot check on four other reconstructions

400 tracks of each, from their stored keypoints with the default gates, the
reference given, before the 3×3 sub-pixel fit and while the "+"-descent was the
default search. The score column is each
method's own: congealing's leave-one-out ZNCC and the "+"-descent's plain
ZNCC against the reference, so the two are not the same measure:

| reconstruction | method | views kept | tracks with 2+ views | median score | ms per track |
|---|---|---|---|---|---|
| dino_dog_toy, 13 images | congealing | 90.3% | 383 | 0.950 | 2.41 |
| dino_dog_toy, 13 images | "+"-descent | 91.7% | 383 | 0.943 | 0.95 |
| dino_dog_toy, 85 images | congealing | 66.2% | 311 | 0.907 | 4.90 |
| dino_dog_toy, 85 images | "+"-descent | 69.8% | 310 | 0.856 | 1.81 |
| MossyRailing | congealing | 94.3% | 398 | 0.921 | 3.82 |
| MossyRailing | "+"-descent | 96.2% | 398 | 0.886 | 1.31 |
| ChristmasTreeWithPresents | congealing | 94.0% | 398 | 0.951 | 4.48 |
| ChristmasTreeWithPresents | "+"-descent | 95.0% | 397 | 0.935 | 1.97 |

The alignment keeps 1 to 4 percentage points more of the views and the same
number of tracks with two or more views to within one, and is 2.3 to 2.9 times
faster.

## Implementation details

**The render path is shared.** Each view's context tile is rendered by
`WarpMap::from_patch` and the sampler's remap, over the patch cloud's frame
([patch-cloud.md](patch-cloud.md)), which is camera-model agnostic through
`ray_to_pixel`. The renders through a measured surface are the refiner's
direct render (`render_core_on_surface` in
[keypoint_subpixel/kernels/render.rs](../../../crates/sfmtool-core/src/patch/keypoint_subpixel/kernels/render.rs)),
and the sub-pixel step through the surface is in
[keypoint_localize/surface.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize/surface.rs). The z-normalization is shared with
the other patch kernels ([patch-view-selection.md](patch-view-selection.md#the-shared-render-and-score-helpers)), not
duplicated, and the reference-view rule's render is
`stored_bitmap::render_reference`, the one every writer of the stored bitmap
calls.

**Mixed channel counts.** A view can be narrower than the template (a grayscale
frame beside a colour reference). Its search reads the template's leading kept
channels, which is all a narrower tile can line up with. The reference-view
rule compares the views' renders with each other, so where it would pick the
reference and the photographs of the views that pass the grazing pre-filter
differ in channel count, it picks none, and every view keeps its start,
unscored, as where the rule finds no eligible view. The sub-pixel refiner, which
renders every view at one channel count, refuses such views
([keypoint-subpixel-refinement.md](keypoint-subpixel-refinement.md)).

**Widening is quadratic, so the big buffers are asked for fallibly.** The context
tile is `R + 2 · margin` on a side and the shift grids are `(2 · margin + 1)²`
cells, so a caller that widens `search` asks for memory that grows as the
square of that radius, and an allocation the global allocator cannot make
**aborts the process**, which in a window takes everything unsaved with it.
`view_cache_bytes(params, channels)` is what one view's tile and the render
scratch behind it cost, so a caller can decide before it asks; the views are
searched one after another, so one tile is held at a time.
`localize_patch_keypoints` reserves the tile planes and the shift grids
through `try_reserve_exact`, and probes the render scratch at its own size
before a tile over 16 MB is built, reporting `LocalizeError::OutOfMemory` with
the size it asked for.

**Cancellation is polled where the time goes.** `localize_patch_keypoints`
polls its `Progress` after resolving the reference and before each view's
render, which is where a widened search spends its time, and reports
`LocalizeError::Cancelled`.

**Profiling.** [`SFMTOOL_PROFILE=1`](../README.md#phase-timing-with-sfmtool_profile) times the reference resolution, the renders,
the searches and their sub-phases, and counts the views each gate drops
([keypoint_localize/prof.rs](../../../crates/sfmtool-core/src/patch/keypoint_localize/prof.rs)).
