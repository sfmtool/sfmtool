# Patch-View Selection

Patch-view selection decides, for a single 3D point, which images actually see
the small piece of surface that point sits on. Given the point and its oriented
patch it returns the views that *photometrically* see that patch — the ones whose
pixels agree with the rest on what the patch looks like, not merely the ones the
geometry says it projects into. It is a standalone, separately-callable
algorithm, used by the [sift-based → patch-based reconstruction
pipeline](sift-to-patch-reconstruction.md) alongside
the [grown-plane normal](../bench/refine-normals.md) and
[keypoint localization](patch-keypoint-localization.md).

## Problem

A reconstruction's track for a point records the views where its feature matched
— often not every view that actually sees the surface the point sits on.
Expanding the track to those additional views gives the patch more support to
register and score against. This algorithm picks those views by geometric
visibility (the point projects into the frame, the patch faces the camera) plus a
**photometric** check that their pixels actually agree on the patch, so
self-occluded or disagreeing views are left out.

## Inputs

- One 3D point `X_p` with its **patch frame** (`u_p`, `v_p`, normal `n_p`).
- The point's **track** — the views that already observe it — used to build the
  reference appearance, and always admitted.
- The reconstruction's camera poses + intrinsics, and the source images.

## Algorithm

1. **Candidates.** The track views plus every other image that *geometrically*
   sees the surfel — the patch is front-facing (`OrientedPatch::is_front_facing`),
   the point is in front of the camera, and the patch's projected footprint
   overlaps the frame (`view_could_see_patch`, § "The geometric cull") — and
   whose render covers the reference support.
2. **Reference appearance.** Render the patch in each track view and combine them
   into a robust consensus — a reference image of what the surface looks like,
   from the views that already observe the point.
3. **Admit.** Render each candidate's patch (under the point's normal) and
   correlate it (windowed ZNCC) against the reference; admit those that clear a
   threshold tied to the track's own self-agreement (`min_relative_zncc`). Track views
   are always admitted.

This rejects self-occluded / disagreeing views that pure geometric visibility
would wrongly include.

### Through a measured patch surface

A caller whose point has a measured patch surface passes, per image, the
surface the patch's render in that view follows (`BitmapSurface`: the
patch's height field and the view's visibility bits), and the reference and
every candidate are rendered through it, so the two compared are rendered
alike:

- **Track views** take their own visibility bits. The reference's support is
  built through the surface, as member coherence builds its own
  ([member-coherence-validation.md § Members are rendered through a measured patch surface](member-coherence-validation.md#members-are-rendered-through-a-measured-patch-surface)):
  it holds only the samples every kept track view sees on the surface, and a
  view's valid share is taken over the samples on the included texels.
- **Candidates** have no visibility bits of their own, so each takes the
  default row, every included texel seen, the row an observation added by an
  edit is written with (`BitmapSurface::of_new_observation`, and on the bench
  `RenderSurface::of_image` for an image the track holds no bits for).
- **Every view whose heights are not all `0` is scored by the exact warp**
  through the surface (`WarpMap::from_patch_surface`): an affine map of the
  square cannot follow the heights, so § "Affine candidate scoring" does not
  apply to it. A flat field moves no sample off the square's map and takes
  the affine fast path as the flat square does.
- Each view's sampler is the one the sampler rule picks from the Jacobian of
  the map it is rendered through
  ([image-warping.md](../camera/image-warping.md) § "Choosing the sampler per
  view").
- **The geometric cull spans the heights** (§ "The geometric cull").

A caller with no surface passes none, and the selection is the same, bit for
bit, as one that reads only the flat square. The bench's geometry search is the caller
that passes surfaces
([editable-track.md § Searching by geometry](../bench/editable-track.md#searching-by-geometry));
`select_patch_cloud_views` and `PatchCloud.select_views` pass none, since a
patch cloud carries no surface.

On the four checked-in ground truths converted with `sfm xform
--add-patch-bitmaps --to-patch-surfaces --refine-normals`,
the geometry search through the surface, against the same search on the flat
square, both scoring each candidate at its projection without placing it
(§ "Placing a candidate before scoring it"), gives:

| dataset | measured points | self-agreement higher through the surface | held-out observation found, flat → surface | images admitted outside the track, flat → surface | time per search, flat → surface |
|---|---|---|---|---|---|
| seoul_bull v02 | 245 | 189 of 244 | 226 → 219 of 228 | 197 → 188 | 1.43 → 1.47 ms |
| kerry_park v02 | 354 | 208 | 336 → 335 of 345 | 1356 → 1353 | 3.7 → 4.7 ms |
| dino_dog_toy v01 | 1237 | 834 | 1221 → 1222 of 1228 | 14344 → 14703 | 7.4 → 8.3 ms |
| seattle_backyard v01 | 278 | 191 of 275 | 272 → 266 of 272 | 349 → 392 | 2.8 → 2.8 ms |

The search through the surface weighs every sample that carries data
equally, as every score of a measured point does (§ "The shared render and
score helpers"); the flat search weighs them by the window. The held-out
columns take every measured point with three or more observations, remove
one observation that is not the one searched from, with its visibility
bits, and search from the point's reference observation; the images
admitted outside the track are those the ground truth's track does not
name, which counts images that see the point but were never matched as well
as wrong ones. The times are on one thread of a host shared with other
work. On seoul_bull and seattle_backyard every flip of a held-out
observation is one the flat search finds and the search through the
surface does not, seven and six of them; on kerry_park and dino_dog_toy
the two counts differ by one. Three of seattle_backyard's six have no reference
through the surface, so they admit their track alone; the other ten on the
two datasets have a reference through the surface, with a self-agreement of
0.92 to 0.99, and their held-out view is not admitted against it.

[view_selection/tests.rs](../../../crates/sfmtool-core/src/patch/view_selection/tests.rs)
holds the kernel to this: a candidate through a ramp surface scores, bit for
bit, its exact render through the surface against a reference rendered
through it, where the flat square would take the affine fast path; a flat
field selects bit for bit as no surface, on a view where the affine and
exact scores differ; and the cull keeps a view that only the surface, one
half-extent farther from the camera, reaches into.

### Track-view anchoring (opt-in)

Steps 2 and 3's *track-view* half can be **anchored at the track views' stored
keypoints**: each track view's render is slid across its line of sight so it samples where
that image's feature actually is, rather than where the point currently
reprojects. The reference is then fused from what was matched, and each track
view's own returned score is taken through the same anchored render, so a track
view's reprojection residual neither smears the reference nor deflates the score a
caller might evict it on. See
[member-coherence validation](member-coherence-validation.md#members-are-sampled-at-their-keypoints-not-at-the-reprojection)
for why charging a geometric residual to a photometric measure is the wrong
reading.

**A candidate has no keypoint**, since it is by definition a view with no
observation. Its score is therefore "candidate at its projection against a
reference fused at keypoints", unless the caller asks for each candidate to be
placed first (§ "Placing a candidate before scoring it"). Track views with no
stored keypoint (a `sift_files` reconstruction, an overridden base list naming
an image the point does not observe) fall back to projection anchoring
individually.

Anchoring is **off by default** at both the kernel and the binding
(`keypoint_anchor=False`), because it changes the reference every score is taken
against: callers that were selecting views keep their behaviour, and a caller that
wants the anchored reading asks for it. Keypoints handed in *at* the reprojections
reproduce the unanchored selection exactly, so the parameter is a strict
generalization rather than a second render path.

### Placing a candidate before scoring it

An image's pose can be a few texels wrong. The patch's projection is then
beside the place where the photograph shows the patch, and a score taken there
refuses a view that shows it. A caller that passes a `CandidatePlacement` has
each candidate **placed** before it is scored:

```rust
pub struct CandidatePlacement {
    pub reference: Option<usize>, // the track view every candidate is aligned to
    pub reach: f64,               // how far from the projection to look, patch-grid px
    pub min_relative_zncc_long_move: f64,
}

pub struct CandidatePlace {
    pub projection: [f64; 2], // where the patch's centre projects, source px
    pub keypoint: [f64; 2],   // where the search found the patch, source px
    pub moved_px: f64,        // the distance between them, patch-grid px
}
```

- **The search is the one Add Image to Tracks places a new view by**,
  `TrackReferences`
  ([add-image-to-tracks.md](../reconstruction/add-image-to-tracks.md)). Its
  references, the track views rendered at their keypoints with margin, are
  built once per patch, after the trust gate. Each candidate that passes the
  geometric cull is searched from its projection: every whole-texel shift
  within the reach, then a sub-texel step, through the patch's measured
  surface where the caller passes one. `reference` names the track view the
  template is aligned to, a position in `track_views`; with `None`, or where
  that view repeats an image, the reference-view rule picks it.
- **It is scored where it was found**, by the same score against the same
  consensus reference, its render anchored at the found keypoint as a track
  view's is at its own. The bar keeps its meaning: a fraction of the track's
  self-agreement.
- **A best match on the edge of the search is refused**, and so is one past the
  reach, in a corner of the square searched: the true place may be outside.
  `ViewSelection::refused_at_edge` lists these images.
- **A long move has a stricter bar.** The further from the projection the best
  match is, the more likely it is another piece of surface that looks alike. A
  candidate found further than half the reach has to clear
  `min_relative_zncc_long_move` as well as `min_relative_zncc`.
- A candidate no shift of which can be scored, or whose projection is off its
  photograph, is not admitted.
- **A track that gives nothing to align to is not searched.** The search's
  references have to hold the whole patch in frame, where the consensus
  reference needs only the part its views share (§ "The shared render and score
  helpers"), so a track can have the second and not the first. Where
  `TrackReferences` settles no template, because fewer than two track views
  hold the whole patch, the reference's render is flat or the reference-view
  rule has no view to pick, each candidate is scored at its projection against
  `min_relative_zncc` alone, as without a placement. Its place is the
  projection, moved by `0`, and none is refused at the edge. A photograph that
  cannot be read and a cancelled run are errors, as anywhere in the selection.
- The reach is held to `0 ..= MAX_PLACEMENT_REACH_PX` (64), since the cost of a
  search grows as the square of its reach. One that is not a number is `0`,
  inside which only a match exactly at the projection is.

`ViewSelection::places` gives the place of each candidate admitted. With no
`CandidatePlacement` both lists are empty and every candidate is scored at its
projection. The bench's geometry search is the caller that places candidates.
Its descriptor search uses the placement's search alone, with no selection and
no bar, from the projection or from the place its matches give
([editable-track.md § Placing a searched candidate](../bench/editable-track.md#placing-a-searched-candidate)).
`select_patch_cloud_views`, and with it `PatchCloud.select_views` and `sfm
embed-patches`, places none: `sfm embed-patches` localizes the keypoints of
every admitted view in a pass of its own.

## Output

The patch's views `G` — the admitted views for the point (track views
first, then the photometrically-vetted candidates in ascending index order),
their per-view ZNCC to the reference, the track's self-agreement, and the
**track-view count**: how many leading admitted entries are track views, so a
consumer can split `G` by provenance without re-deriving the track. The
bench's geometry search reads that count to tell the views it added from the
track's own. A selection that places its candidates also returns where each
admitted one was found and which images were refused at the edge of the search.

## Parameters (defaults)

| parameter | default | meaning |
|---|---|---|
| `min_relative_zncc` | 0.7 | admit a candidate whose windowed ZNCC to the reference clears this fraction of the track's own self-agreement |
| `min_self_agreement` | 0.3 | trust gate: when the track's self-agreement (its views' mean ZNCC to the reference) is below this, there is no trustworthy reference, so the track is admitted verbatim with **no** candidate expansion. At or above it, the admission bar is `min_relative_zncc × self_agreement` |
| `min_track_views` | 2 | minimum number of *valid* track views (those passing the per-view validity gate over the common support) needed to build a reference; a track below this admits its views verbatim with no vetting |

When the track's self-agreement is below `min_self_agreement` the track is
admitted **verbatim** (no candidates added). The bar for actual vetting is
therefore simply `min_relative_zncc × self_agreement`, evaluated only when
`self_agreement ≥ min_self_agreement` — the floor decides *whether* to expand,
not how the bar is computed.

## Implementation

The selector is `select_patch_views` / `select_patch_cloud_views` in
[view_selection.rs](../../../crates/sfmtool-core/src/patch/view_selection.rs),
bound as `PatchCloud.select_views` and called per point by the pipeline in
[_embed_patches.py](../../../src/sfmtool/_embed_patches.py). It reuses the patch
render + `is_front_facing` for candidacy and the IRLS consensus + windowed ZNCC
for the reference and scoring — the same machinery as member coherence and
keypoint localization (§ [The shared render and score helpers](#the-shared-render-and-score-helpers)).

```rust
pub fn select_patch_views(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],      // one per reconstruction image
    pool: &RegionPool,                 // the caller's, for this call
    track_views: &[u32],
    track_keypoints: Option<&[Option<[f64; 2]>]>,
    view_surface: impl Fn(u32) -> Option<BitmapSurface>, // by image index; `|_| None` for the flat square
    placement: Option<&CandidatePlacement>, // `None` scores candidates at their projections
    params: &ViewSelectParams,
    progress: &Progress<'_>,
) -> Result<ViewSelection, PatchKernelError>;

pub fn select_patch_cloud_views(
    cloud: &PatchCloud,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    track_views: &[Vec<u32>],
    track_keypoints: Option<&[Vec<Option<[f64; 2]>>]>,
    params: &ViewSelectParams,
    progress: &Progress<'_>,
) -> Result<Vec<ViewSelection>, PatchKernelError>;
```

Before reading anything, both refuse input that does not fit the views with
`PatchKernelError::Input`, whose `PatchInputError` names the argument: an
image of `track_views` past `views`, `track_keypoints` not parallel to
`track_views`, and a placement's `reference` past `track_views`; the batch
also refuses `track_views` or `track_keypoints` not parallel to the cloud, and
names a patch's lists `track_views[i]` and `track_keypoints[i]`. Every other
error is `PatchKernelError::Photograph`.

`select_patch_views` takes a `Progress` and reports `build reference` and
`score views`, counts the views scored, and checks cancellation before and
after reference construction and between views — where a selection over a
capture's worth of images spends its time. A cancelled call returns
`PhotographReadError::Cancelled`, inside `PatchKernelError::Photograph`,
rather than a partial list of views, so an interactive caller never installs
half a selection.

Every pixel the selection reads goes through the render entry points
([view-region-pyramids.md](../camera/view-region-pyramids.md)) with the region
pool the caller made for the call: the affine fast path through
`render_source_affine` and the exact warp through `render_source_tile`, by
`normalized_source_stack`, the stack of § "The shared render and score
helpers" read that way. Each view of the patch is read through one
`ViewRegions`: a track view's reference render and its own score share theirs,
and a candidate's is dropped once it is scored. The selection is the same, bit
for bit, whichever way a read reaches its pixels, and a read that fails is the
call's error, its `PhotographReadError` inside `PatchKernelError::Photograph`,
in place of the selection; the batch
returns the first patch's that failed.
[patch/region_read_tests.rs](../../../crates/sfmtool-core/src/patch/region_read_tests.rs)
runs the batch over the seoul_bull ground truth's first 40 points, and one
selection beside it, through a pool every read fits in, over 32 px tiles
through an empty pool, and through a pool of half the first run's peak, and
checks that the selections are the same bit for bit and that a photograph
holding none of the pixels a read needs fails the batch with its `OutOfRange`
error.

There is one entry point rather than a reporting one beside a plain one,
because two would be two places for the gates to drift apart. A caller with no
one watching passes `Progress::none()`, which reports nothing and never
cancels. `select_patch_cloud_views` takes a `Progress` of its own: it counts
`patches` about every hundredth of the way, in order whichever worker
finishes first, polls for cancellation before each patch (a cancelled batch
returns `PhotographReadError::Cancelled` inside
`PatchKernelError::Photograph`), and hands each patch's body that
`Progress` only for the detail phases that time its renders under each
sampler. Each patch's own phases and view counts go to
nothing, since dozens of rayon threads writing them into one bar would
overwrite each other.

The per-patch kernels of two other batches, `refine_patch_keypoints` and
`member_zncc_matrix`, are single entry points that take a `Progress` in the
same way. Neither reports phases or counts of its own: the `Progress` times
its renders under each sampler in detail phases, and the batch that calls it
polls for cancellation before each patch.

Each view is rendered with the sampler the sampler rule picks for it
([image-warping.md](../camera/image-warping.md) § "Choosing the sampler per
view"): a track view at its keypoint, a candidate at its projection or at the
place it was found, as every
other kernel picks it for the same observation, from the map through the
view's surface where it has one.

`projected_patch_frame` is the selector consumer's projection companion: it
returns an admitted view's centre pixel and projected `u`/`v` half-frame under
the same homogeneous finite/infinity convention. The bench geometry search
takes a candidate's shape from it, without carrying a second projection
convention.

### The geometric cull

The pixel-free half of the candidate test is one public predicate:

```rust
/// Whether `camera` at `cam_from_world` could see `patch` at all: the patch
/// faces it, its centre is in front of it, and the patch's projected
/// footprint overlaps the image. Reads no pixels.
pub fn view_could_see_patch(
    patch: &OrientedPatch,
    surface: Option<&PatchSurfaceHeights>, // the field the view's render follows
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
) -> bool;
```

`select_patch_views` calls it for every candidate before it reads any pixel of
that view, so the selection and a caller that culls with it cannot drift apart.
A caller that fetches photographs can call it first and fetch only the views
that pass, putting a placeholder photograph in every other slot: a view the
predicate rejects is never sampled. The viewer's geometry search does this, so
it reads the photographs of the track's own images and of the images that pass,
not of every image ([photograph-cache.md](../camera/photograph-cache.md) § "The
geometric cull").

Through a surface (`surface: Option<&PatchSurfaceHeights>`, the field the
selection renders the view through), the grid is projected twice, displaced
along the patch normal to the field's lowest and to its highest included
height, and the bounding box takes both grids, with a sample's step to its
twin in the other grid among the neighbouring steps: every height between
the two moves a sample to a place inside that box. A flat field, a point at
infinity (whose heights move no sample) and `None` test the flat square
alone. The viewer culls with the field `GeometrySearchOptions::render_surface`
returns, the one the search renders the track through.

The cull is **conservative**: it rejects a view only when the full selection
would also reject it, so it changes the time a search takes and never its
result. The front-facing and cheirality tests are the same code the selection
runs. The footprint test projects a 9 × 9 grid spanning the patch's `[-1, 1]`
extent, in the camera frame a render uses (so a point at infinity goes through
its homogeneous weight), widens the pixels' bounding box by the largest step
between neighbouring samples plus one pixel, and rejects only when that box
lies entirely outside `[0, width) × [0, height)`. If any sample fails to
project, the view is kept. A render whose every sample misses the frame fails
the selection's coverage test anyway. The `the_cull_*` tests and
`culled_views_as_placeholders_select_identically` in
[view_selection/tests.rs](../../../crates/sfmtool-core/src/patch/view_selection/tests.rs)
hold it to that.

### Affine candidate scoring (2026-07)

The candidate gate score exists only to admit/reject — nothing downstream
reuses the candidate render — so scoring does not need the full per-pixel
projective warp (previously ~86% of selection CPU, one `WarpMap::from_patch` +
`remap_bilinear` per candidate). Under every sampler a candidate is
scored through an **affine** patch→image map fit on its four exactly-projected
patch corners, sampling only the reference-support pixels at the affine
positions (same bilinear taps and `u8` rounding as `remap_bilinear`, so values
match wherever the positions do). Track-view diagnostic scores share the same
path.

A view takes this path whatever its sampler, so under the default sampler rule
both the views the rule leaves on `BilinearMip` and the views it moves to
`Anisotropic` do.

**Mip levels.** Under `BilinearMip` the affine map is additionally composed
with the pyramid level it minifies into, so the fast path reads the same level
the per-pixel path would. The map's linear part `∂(source px)/∂(grid px)` is
constant over the patch, so its larger singular value `σ_major` is evaluated
once and fed to the **same** level rule the per-pixel path applies
(`ℓ = round(log₂ max(σ_major, 1))`, clamped to the pyramid). Every coefficient
is then divided by `2^ℓ` — the level coordinate convention `x_ℓ = x_0 / 2^ℓ`
that the pyramid's 2×2 box downsample defines, with pixel centres at `+0.5` on
every level, so no half-pixel term enters — and the support is sampled from
level `ℓ` with one bilinear tap, which is exactly what `remap_bilinear_mip`
does per pixel. One level covers the whole patch where the per-pixel path may
straddle a boundary; that, and `σ_major` computed from the affine fit rather
than per-pixel central differences, are the two places the mip fast path can
differ from the slow one, and both fold into the same accepted
admission-flip loss below.

**The anisotropic footprint.** Under `Anisotropic` the affine map stays in
level-0 px. Its Jacobian is constant over the patch, so one SVD of it, with the
same `f32` arithmetic `WarpMap::compute_svd` applies per pixel (`svd_2x2`),
gives every support pixel the same footprint: the levels from `σ_minor` and
the samples along one major axis, the direction in the photograph the map
compresses most (the Jacobian's left singular vector). Each support pixel then takes the per-pixel
path's anisotropic sample (`remap::aniso_sample`, the body of the scalar
remap) at its affine position, rounded to `f32` as a warp map stores it
(`sample_support_affine_aniso`, read through `render_source_affine`). On a
map that is exactly affine the two paths
give the same bytes wherever the per-pixel SVD, read from finite differences of
the stored positions, lands on the same side of every level and sample-count
boundary as the constant one (`affine_aniso_sampling_matches_the_per_pixel_path`
holds seven such maps to bit identity, two of them a rotation composed with a
scale along one axis, whose Jacobian has perpendicular columns). Over stripes
that run along the compressed direction every sample of a walk reads the same
stripe, which `affine_aniso_walks_along_the_image_axis_the_map_compresses`
checks on maps where that direction is turned 0.8 to 1.57 rad from the grid
direction that compresses most. On a real view the affine position
error adds to that as it does for the bilinear samplers: on a long-focus view
of a square turned 70° the support samples differ from the exact anisotropic
render by at most 2 grey levels, 0.39 on average
(`affine_aniso_sampling_matches_exact_render_on_an_oblique_view`, held to the
bilinear pairs' bound of 4 and 0.8). The walk along the major axis can read up
to `σ_major / 2` source px past the quad; those taps are clamped at the frame
edge exactly as the per-pixel path clamps them, so the border gate is the
level-0 one.

The **exact warp remains the fallback** — and the sole authority on
rejection — whenever:

- a corner fails to project (behind camera / outside the model domain),
- the 4th-corner residual exceeds **0.5 px** (`AFFINE_MAX_RESIDUAL_PX` — the
  residual measures the **asymmetric** component of the projective +
  distortion curvature of the map over the patch, and bounds the interior
  position error for that class only; curvature symmetric about the patch
  centre — e.g. radial distortion around a patch near the principal point —
  cancels in the residual and folds into the accepted admission-flip loss
  instead. Large patches and wide-angle / heavily distorted views exceed the
  bound and fall back. The bound is in **source** px on every level: it
  measures the warp's curvature, and holding it in source px is the
  conservative reading when the samples come from a coarser level, where the
  same deviation is `2^ℓ` times smaller), or
- the mapped quad comes within ~1.5 px of the frame border
  (`AFFINE_BORDER_MARGIN_PX` — keeps every affine sample safely in-bounds and
  leaves the out-of-frame-support rejection semantics entirely to the exact
  path). The margin is applied in the **sampled level's** pixels, so the mip
  path declines a `2^ℓ`-px-wide border band — strictly more conservative than
  the level-0 path, which is the safe direction.

**Accepted loss:** admission flips for candidates near the ZNCC bar (the
affine position error perturbs scores by up to ~gradient × residual).
Measured on dino (85 imgs / 46k pts, identical inputs): mean per-point
admitted-set Jaccard vs the exact path **0.9943** (90.3% of points identical;
1.0% below 0.9), total admitted −0.079% (852 614 vs 853 291), flip rate 0.58%
of admissions. Cost: candidate scoring 49.2 → 25.5 µs/call, selection CPU
196 → 108 s, selection wall 6.1 → 3.4 s (70% of candidates take the fast
path; the rest are residual/border fallbacks). The remaining fast-path cost is
memory-latency-bound (scattered bilinear gathers over full-resolution
sources); a coarse-to-fine gate (low-resolution pre-score, full score only
near the admission bar) is the identified follow-up if selection needs to get
cheaper still.

Measured on kerry_park fisheye (OPENCV_FISHEYE, 320 imgs @ 960×960 / 12.9k
pts, identical inputs) — the regime where the residual's blind spot to
centre-symmetric distortion actually bites: **95%** of candidates take the
affine path (the radial-distortion curvature largely cancels in the 4th-corner
residual, so the gate does *not* divert them), and the admission agreement
degrades measurably but stays bounded: mean Jaccard **0.9833** (74.3%
identical sets, 0.43% of points below 0.8), total admitted −0.099%, flip rate
1.46%. This is the accepted symmetric-distortion loss described above, not a
safety issue (in-bounds sampling is residual-independent).

Both figures were measured with `Sampler::Bilinear`, before it stopped being
the default. The mip composition does not change what the fast path
approximates — the affine position error and the border/residual gates are
identical — so the admission-agreement figures carry over; what changes is the
cost it displaces, since the exact `BilinearMip` warp additionally computes the
warp map's per-pixel SVD. Measured per candidate-scoring call on the synthetic
selection fixture: `Bilinear` 13.0 → 3.7 µs (3.5×), `BilinearMip` 25.4 → 3.7 µs
(6.8×) — the fast path's own cost is level-independent (one bilinear tap per
support pixel either way, from a smaller and better-cached level).

### Implementation details

`PatchCloud.select_views(recon, images, *, min_relative_zncc=0.7, …,
min_self_agreement=0.3, point_indexes=None)`, which reads the photographs
through a region pool made for the call and raises a read that fails, which a
photograph in memory never does, as `RuntimeError` naming the photograph, or
saying it is one in memory and carrying the read's message. The reference appearance is the
IRLS-weighted consensus of the track views' z-normalized patch renders over a
frozen common support (re-normalized per channel so a dot product is a windowed
ZNCC). A candidate is scored on the **reference's** surviving original channels
(a flat-in-the-candidate channel contributes 0), so the score is always a
correlation in one channel space — never the reference's channel A against a
candidate's channel B. Candidates are gated geometrically by
`view_could_see_patch`: `is_front_facing`, an explicit cheirality check (the
point must have positive camera-frame depth, since wide-fisheye / equirect
projection can map behind-camera points in-frame), and the footprint test. The track image indices are deduped order-preserving before use, so a
point with two observations in one image does not double-weight that view. The
self-agreement is the track views' mean ZNCC to the reference; when it is below
`min_self_agreement` (default 0.3) the track is admitted verbatim with no
expansion. The affine fast path covers every sampler: `Sampler::Bilinear`,
`Sampler::BilinearMip`, and `Sampler::Anisotropic`, whether the sampler rule
moved the view or the caller fixed that sampler. A point whose valid track-view count is below `min_track_views`
(default 2) likewise admits its track views verbatim. The render → z-normalize →
robust-consensus primitives are the shared helpers below, not
duplicated.

### The shared render and score helpers

View selection's reference, member coherence's matrix, keypoint localization,
the sub-pixel refiner and cluster refinement render a patch from several
photographs and correlate the renders through shared helpers in
[patch/normal_refine](../../../crates/sfmtool-core/src/patch/normal_refine.rs).
The module is named for the photometric normal refinement it once held; the
grown-plane normal ([refine-normals.md](../bench/refine-normals.md)) replaced
that refinement, and the module keeps only the shared pieces.

```rust
/// A posed photograph: everything a patch needs to be rendered from one view.
/// The tiled photograph is made once and borrowed for every render.
pub struct ProjectedImage<'a> {
    pub camera: &'a CameraIntrinsics,
    pub cam_from_world: &'a RigidTransform,
    pub source: &'a TiledPhotograph,
}

/// Per-pixel weight over the `R×R` patch when scoring (the NCC window);
/// `sigma` is in normalized patch coordinates, the patch spanning
/// `(s, t) ∈ [-1, 1]²`.
pub enum PatchWindow {
    Uniform,                      // the whole square, uniform
    Gaussian { sigma: f64 },      // a Gaussian over the square
    GaussianDisk { sigma: f64 },  // a Gaussian on the inscribed disk: the default
}
```

`GaussianDisk { sigma: 0.6 }` is every kernel's default window. It is radial,
so turning the patch about its normal turns the scored pixels with it and
leaves the score unchanged, and the corners, which a grazing view stretches
most, carry no weight. `Sampler` and `SamplerChoice`, re-exported here, are
specified in [image-warping.md](../camera/image-warping.md) § "Choosing the
sampler per view"; `viewing_angle` and `surface_to_camera` in
[reference-view.md](reference-view.md).

**The window follows the render.** The window weights a score of renders on
the flat square. A render through a measured point's surface carries data
only at the included texels its view sees, and that mask takes the window's
place: a score of renders through the surface weighs every sample that
carries data `1`, the corners of the square as much as its centre. A render
on the flat square has data at every sample on the photograph, including the
corners where it departs most from the surface, so a score that reads one
keeps the round window, whether or not the point is measured, and so does a
score that compares a render through the surface with one on the flat
square. Two functions decide it,

```rust
pub enum TileRender { FlatSquare, ThroughSurface }

impl TileRender {
    /// Through the surface only where both renders are.
    pub fn pair(self, other: TileRender) -> TileRender;
    /// Through the surface only where there is at least one render and each is.
    pub fn all(renders: impl IntoIterator<Item = TileRender>) -> TileRender;
}

impl PatchWindow {
    /// `self` for renders on the flat square, `Uniform` through the surface.
    pub fn for_render(self, render: TileRender) -> PatchWindow;
}
```

and every operation that scores a point builds its weights from them, from
how the renders it compares were made: the stored observation readings
([sfmr-file-format.md § The score window](../../formats/sfmr-file-format.md#the-score-window)),
keypoint localization, the one-view search Add Image to Tracks runs, the
sub-pixel refiner, member coherence (and so the reference-view rule's pair
ZNCCs), view selection and the bench's scores. A score that weighs a set of
renders under one set of weights, as member coherence's table, view
selection's reference and its candidates, and the localizer's agreement
gates do, reads the surface's weights only where every render of the set is
through the surface (`TileRender::all`). A render is through the surface
where the kernel's caller gives its view a surface
(`BitmapSurface::of_observation` and `RenderSurface::of_image` give one for
every observation of a measured point, a flat field every view sees whole
included); a measured point's stored bitmap is its reference's render
through its surface, and where the point is known by its status, as the
readings writer knows it, `PointSet::patch_surface_is_measured` says. The
localizer's and Add Image to Tracks' integer search reads a view's context
tile, which is on the flat square, so it reads the round window
([patch-keypoint-localization.md § Through a measured patch surface](patch-keypoint-localization.md#through-a-measured-patch-surface)).
The supports the keypoint kernels score over record the render their
weights are for, and each reader of a render on the flat square checks, in a
debug build, that its support is not one built for renders through the
surface (`Support::debug_assert_scores_flat`). A kernel run with no
surfaces, as `select_patch_cloud_views`, `PatchCloud.select_views` and
cluster refinement are, scores with the window it is given.

**The frozen common support.** `build_level_context` culls the views the patch
faces away from, keeps each view whose window-weighted share of valid pixels
(pixels whose warp lands on its photograph) is at least `min_valid_fraction`,
and takes the pixels valid in every kept view as the support. It needs two
views and `MIN_MASK_PIXELS` (8) pixels, and returns `None` otherwise. Every
view is scored over this one pixel set: the windowed means and norms of
different pixel sets would put the z-normalized renders in different spaces,
and their dot products would not be correlations. With keypoints, each view's
mask is built through the patch slid onto its keypoint's ray, the render the
stack reads.

**The z-normalized stack.** `normalized_source_stack` renders the kept views
over the support, each with its sampler, through `render_source_tile`, one
`ViewRegions` per view, as the view selection and member coherence read it. It
refuses the stack when a support pixel
leaves a view's photograph, since several views reading zeros at the same
pixels would agree on nothing. `znormalize_into_kept` normalizes each colour
channel of each view on its own: subtract the windowed mean, divide by the
windowed norm, and fold `√w` in, so a plain dot product of two views'
channels is their windowed ZNCC. Normalizing each channel apart makes the
score blind to a per-channel gain and offset, so it survives a camera's white
balance and exposure while still using colour. A channel whose windowed
norm² is below `FLAT_NORM_SQ_EPS` (`1e-6`) in any view carries no texture and
is dropped for every view, which keeps every dot product in one channel
space; the keep mask it returns lets view selection score a candidate on the
reference's channels. The moments are summed in `f64`, since the variance
`Σw·x² − mean·Σw·x` cancels and scales every value of the stack.

**Robust weights.** `irls_view_weights` weights the views of a stack against
their weighted mean `x̄_w`: from uniform weights, each pass takes each view's
residual `‖xᵢ − x̄_w‖` over its channels, a scale of `max(1.4826·MAD, ½·median)`
of the residuals, and a Tukey weight with cutoff `4.685·scale`, normalized to
sum to one. The median floor keeps a clean stack, whose residuals are all
alike and whose MAD is near zero, near uniform weights. A pass whose weights
all vanish keeps the previous ones and stops. View selection's reference is
the weighted mean these weights give.

## Limitations

- **No occlusion test.** Candidacy is geometric (front-facing, cheirality and
  footprint) and photometric; nothing compares a candidate's depth against the
  cloud, so on a non-convex or cluttered surface an occluded view is rejected
  only when its render disagrees with the reference.
- **No contrast floor.** "Not enough signal" is inferred from the
  self-agreement threshold. Self-agreement does not separate a textureless
  patch (little signal, untrustworthy) from a track whose views genuinely
  disagree (real signal, real disagreement); either can fall below
  `min_self_agreement`, and is then admitted verbatim.
