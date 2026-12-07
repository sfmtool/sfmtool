# Texel Agreement Reading

A point's measured patch surface stores, for each texel of a small square
grid laid on the point's patch, a height along the patch normal, and for each
of the point's photographs a bit per texel saying whether that photograph
shows the surface there. The texel agreement reading asks the photographs how
well they agree with one another at each texel, at the heights a caller
gives. It renders every view that sees the surface at those heights and
reports, for each texel, how far apart the views' images are over a small
window around it, how many views saw it, and how much each view contributes
to the disagreement. A caller uses it to decide whether a texel belongs to
the surface by how well the views agree there, and which views disagree
where the rest agree, so that their visibility bits can be cleared rather
than the texel excluded.

An optional offset search reads the same agreement at offsets from the
heights and reports, per texel, the offset of least residual. It is a
diagnostic. Its best offsets are not heights to use: on the four checked-in
ground truths they make overlapping patches agree worse than the stored
heights do, and a photograph left out of the search agrees no better with
the others at them ([§ The offset search](#the-offset-search)).

## Interface

The reading lives in
[texel_agreement.rs](../../../crates/sfmtool-core/src/patch/texel_agreement.rs),
in the `patch` module beside the renders through a measured surface it is
built from, and is bound as `SfmrReconstruction.read_texel_agreement`.

```rust
pub struct TexelAgreementOptions {
    pub window_radius: usize,                     // 1
    pub sampler: SamplerChoice,                   // per view
    pub offset_search: Option<TexelOffsetSearch>, // None
}

pub struct TexelOffsetSearch {
    pub search_half_extents: f64, // 1
    pub step_half_extents: f64,   // 0.05
}

pub struct TexelAgreementView<'a> {
    pub view: ProjectedImage<'a>,
    pub keypoint: Option<[f64; 2]>,
    pub visible: Vec<bool>,
}

pub struct TexelAgreement {
    pub resolution: usize,
    pub residuals: Vec<f32>,
    pub degrees_of_freedom: Vec<u32>,
    pub view_counts: Vec<u32>,
    pub view_residuals: Vec<f32>,
    pub offset_search: Option<TexelOffsetReading>,
}

pub struct TexelOffsetReading {
    pub offsets: Vec<f32>,
    pub residuals: Vec<f32>,
}

pub fn read_texel_agreement(
    patch: &OrientedPatch,
    heights: &[f64],
    views: &[TexelAgreementView<'_>],
    pool: &RegionPool,
    options: &TexelAgreementOptions,
    progress: &Progress<'_>,
) -> Result<TexelAgreement, TexelAgreementError>;

pub struct ReconstructionTexelAgreement {
    pub readings: Vec<(usize, TexelAgreement)>,
    pub unmeasured: Vec<usize>,
    pub at_infinity: Vec<usize>,
}

pub fn read_reconstruction_texel_agreement(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    points: Option<&[usize]>,
    pool: &RegionPool,
    options: &TexelAgreementOptions,
    progress: &Progress<'_>,      // counts `patches`; polled for cancellation
) -> Result<ReconstructionTexelAgreement, TexelAgreementError>;
```

`read_texel_agreement` reads one patch at heights the caller gives, as `f64`
with `NaN` for a texel off the surface, through visibility the caller gives
per view. It takes heights rather than a stored row of codes so that a caller
can read a surface the codes cannot hold: a candidate surface whose heights
reach past `±1` half-extent, or heights filled into texels the stored surface
excludes. `read_reconstruction_texel_agreement` reads the measured points of
a reconstruction at their stored heights, each from its own observations
through their stored keypoints and visibility bits, parallel across points.
It lists the points asked for that it does not read, by why, rather than
dropping them: `unmeasured` for a point whose surface is not measured, and
`at_infinity` for a measured point at infinity
([§ Points at infinity](#points-at-infinity)). With `points` set to `None` it
reads every measured point.

Each per-texel column holds one value per texel of the `R × R` grid,
row-major (`y · R + x`); `view_residuals` holds one row of `R²` per view
given (per observation of the track, from the reconstruction call). A texel
is **read** where its height is given and at least two views see it; at a
texel not read the float columns hold `NaN` and the counts `0`.

| Column | Meaning |
|--------|---------|
| `residuals` | The views' pooled variance about their mean over the window ([§ The residual](#the-residual)): `0` where the views agree exactly, about `1` where they share nothing but their own grey spread. |
| `degrees_of_freedom` | The residual's degrees of freedom: over the window's samples, each sample's view count less one. |
| `view_counts` | How many views see the texel: its visibility bit is set and it lands on the photograph. |
| `view_residuals` | Per view, its own squared deviation from the views' mean over the window, scaled to the residual's units; `NaN` where that view does not see the texel. |
| `offset_search.offsets` | With a search: the grid offset of least residual, in half-extents from the height given, a tie going to the offset nearest `0`. A diagnostic, not a height. |
| `offset_search.residuals` | With a search: the residual at that offset. |

The errors are a `TexelAgreementError`: options out of their range, heights
that are not `R²` long for an `R` of at least `2`, a visibility that is not
one entry per texel, more views than the counts hold (a window's texels
times one less than the views past `u32::MAX`), a patch at infinity or
one whose frame gives no normal, a reconstruction with no patch surface or no
inline keypoints, a point past the points, views that are not one per image,
inconsistent stored patch frames, a photograph that could not be read, and a
cancelled call. Nothing a caller passes panics.

```rust
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::texel_agreement::{
    read_reconstruction_texel_agreement, TexelAgreementOptions,
};
use sfmtool_core::progress::Progress;

let read = read_reconstruction_texel_agreement(
    &recon, &views, Some(&[3, 45]), &RegionPool::for_kernel_call(),
    &TexelAgreementOptions::default(), &Progress::none(),
)?;
for (point, reading) in &read.readings {
    let r = reading.resolution;
    println!("point {point}: centre residual {}", reading.residuals[r / 2 * r + r / 2]);
}
```

## The reading

### Rendering

Every view is rendered as an `R × R` tile through the patch re-anchored on
the view's keypoint, each texel at its height (plus the search's offset, the
same for every texel of a render). This is the render every stored bitmap and
observation reading takes through a measured surface
([patch-cloud.md § Through a patch surface](patch-cloud.md#through-a-patch-surface)),
built by the same per-texel projection (`WarpMap::from_patch_texel_heights`,
the heights-in-`f64` form of `WarpMap::from_patch_surface`) and read through
the same samplers and photograph regions, with the tile's values kept in
`f32` rather than rounded to 8 bits (`render_source_tile_with_grad_into`).
Each view's sampler is chosen once, from the flat patch frame's Jacobian, and
kept at every offset. A sample counts for a view where the view's visibility
bit for its texel is set and it lands on the photograph; a texel whose height
is `NaN` is off the surface and counts for no view.

The tile's colour is turned to grey by the matcher's BT.601 formula, without
its rounding to 8 bits. Each view's grey in each render is then normalised by
its own median and its median absolute deviation (times `1.4826`, at least
one 8-bit level) over the samples it sees in that render. This takes out each
photograph's exposure and contrast, so views compare by texture. Under a
search the normalisation is taken per render rather than once at the heights
given, so that an offset moving a view onto a region of lower contrast does
not shrink its residual.

### The residual

At each sample that `K ≥ 2` views see, the views' normalised values have a
mean, and the sample contributes their summed squared deviations from it,
with `K − 1` degrees of freedom. A texel's **residual** is the sum over the
texels of its window, the `(2ρ + 1)²` texels at most `ρ` columns and rows
from it that are on the surface, divided by the sum of their degrees of
freedom: the views' pooled variance about their mean, in units of each
view's spread squared. It is read only where at least two views see the
texel itself.

The measure needs no reference view: every view that sees a sample counts
the same there, and a view that sees only part of the window counts where it
sees. Its expected value is the variance of a view's noise where the views
agree, whatever their number, so residuals of texels seen by different
numbers of views compare. A view's own part, `view_residuals`, is its squared
deviation averaged over the window's samples it sees, each scaled by
`K / (K − 1)`, so that where every view sees every sample of the window the
views' parts average to the residual: a view whose part is far above the
others' is the one that disagrees.

The degrees of freedom are reported with the residual so that a caller
weighing two residuals knows how many terms each pools. The terms are not
independent: a sample blends neighbouring pixels, and on a photograph that
resolves the patch coarsely a `3 × 3` window spans about two pixels.

### The offset search

With a search, each view is also rendered at the heights plus each offset
`j · step` for every integer `j` with `|j| ≤ round(search / step)`, and each
texel reports the offset of least residual, a tie going to the offset nearest
`0`, then the lower one. The offsets are grid offsets, unrefined.

The search is a diagnostic. Two cross-checks that trust neither the stored
heights nor the reading say that its best offsets do not make a better
surface than the heights they start from
([texel-agreement-reading-measurements.md](texel-agreement-reading-measurements.md)):

- **Overlapping patches.** Where two points' patches overlap, their surfaces
  lie closer and more parallel at the stored heights than at the stored
  heights plus each one's best offsets, on all four checked-in ground truths
  and in 85–93% of overlapping pairs.
- **A held-out view.** Searched without one of its photographs, a point's
  best offsets leave that photograph agreeing with the others no better than
  at the stored heights (better in 37–50% of cases), though the offsets'
  direction carries some signal: the stored heights plus the offsets beat the
  stored heights minus them in 74–87% of cases.

A larger window, reading every view through the patch itself rather than
re-anchored on its keypoint, keeping only offsets that halve the residual,
refitting every point's keypoints to the surface first, and alternating that
refit with the masked-plane normal for three rounds each leave both checks
where they were or bring the offsets closer to the stored heights without
passing them. What the search shows is how the residual changes with height
near the surface, for study; the agreement at the heights given is the
reading.

### Points at infinity

A point at infinity's patch is a region of the sphere of directions, and a
height along its normal moves no view's projection, so its surface cannot be
read. `read_texel_agreement` refuses such a patch with
`TexelAgreementError::AtInfinity`, and `read_reconstruction_texel_agreement`
lists it in `at_infinity` rather than reading it.

## Parameters

The defaults are `TexelAgreementOptions::default()` and
`TexelOffsetSearch::default()` in
[texel_agreement.rs](../../../crates/sfmtool-core/src/patch/texel_agreement.rs).

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `window_radius` | `1` | The window's radius in texels: a `3 × 3` window. |
| `sampler` | per view | The sampler rule, as every tile render picks it. |
| `offset_search` | `None` | No search: one render of each view, at the heights given. |
| `search_half_extents` | `1` | With a search, how far the offsets reach either side, in half-extents. |
| `step_half_extents` | `0.05` | With a search, the offsets' spacing, in half-extents. |

**The window.** A `3 × 3` window is the least that holds a texture gradient
in both directions around the texel, so the agreement stays a property of
the texel and its immediate neighbours, which is what a decision about that
texel's membership needs. A wider window pools more terms and smooths the
residual map over more of the patch.

**The search.** `±1` half-extent at a step of `0.05` (41 offsets) is wide
enough to show the residual's shape across the whole range the height codes
hold from a texel at height `0`. Each offset renders every view once, so the
search costs 41 times the reading without it. A search may render at most
`MAX_TEXEL_OFFSETS` (1,001) offsets; past that the call is refused as a
mistake rather than a reading.

## Determinism and precision

The geometry (the frame, the heights and the projections) is `f64`, as every
warp map builds it. The grey samples, their normalisation and the residual
sums are `f32`: each sample is a blend of 8-bit pixels, and a texel's sums run
over at most `(2ρ + 1)²` samples of each view, a few hundred terms whose
`f32` rounding bound is under `10⁻⁴` of the sum. The view counts and the
degrees of freedom are `u32`; a window's degrees of freedom are at most its
texels times one less than the views, and a call for which that passes
`u32::MAX` is refused before anything is read, so no count overflows. Each point is read by one thread in a fixed order, so the
reading of a point is bit for bit the same for every thread count.

## Python binding

`SfmrReconstruction.read_texel_agreement(images, *, points=None,
window_radius=1, sampler="per_view", search_half_extents=None,
step_half_extents=0.05, progress=None)` takes the photographs as a list of
images or an `ImagePyramidSet`, and returns a dict of read-only arrays:
`points` (int64, the points read, ascending), the `(n, R, R)` float32
`residuals`, the `(n, R, R)` uint32 `degrees_of_freedom` and `view_counts`,
`view_residuals` (a list with one `(K, R, R)` float32 array per point read,
one row per observation of its track), `search_offsets` and
`search_residuals` (`(n, R, R)` float32, or `None` without a search), and the
int64 `unmeasured` and `at_infinity`. A point past the points is an
`IndexError`, a photograph that could not be read a `RuntimeError`, and every
other refusal a `ValueError`.

It reads the stored surface. A caller that wants to read another one, such as
the stored heights with excluded texels filled, stores it first with
`clone_with_changes(patch_height_codes_y_x=…, patch_visibility_y_x_bits=…)`.

```python
from sfmtool.patches import ImagePyramidSet
from sfmtool.reconstruction import SfmrReconstruction

recon = SfmrReconstruction.load("scene.sfmr")
got = recon.read_texel_agreement(ImagePyramidSet.read(recon), points=[3, 45])
residual = got["residuals"][0]  # point 3's agreement at its stored heights
```

## Measurements

[texel-agreement-reading-measurements.md](texel-agreement-reading-measurements.md)
holds the runs on the four checked-in ground truths, given measured surfaces
by the masked-plane normal: what the reading costs, and the cross-checks of
the offset search summarised in [§ The offset search](#the-offset-search).

## Testing

[texel_agreement/tests.rs](../../../crates/sfmtool-core/src/patch/texel_agreement/tests.rs)
reads the synthetic relief of the keypoint kernels' tests, a textured bowl
seen by four pinhole cameras whose true height at every texel is known:
the views agree far better at the true heights than on the flat square; the
diagnostic search finds the relief from a flat base and a bias added to it;
the degrees of freedom count each sample's views less one; a view takes part
only where its bits are set; the views' parts average to the residual; a
texel off the surface is neither read nor sampled; a tie in the search goes
to the offset nearest `0`; the per-texel map is the surface map at the codes'
heights; bad input and a cancelled call are refused; and a reconstruction
lists the points it does not read.
[test_texel_agreement_rust_bindings.py](../../../tests/rust_bindings/reconstruction/test_texel_agreement_rust_bindings.py)
reads the demo scene with a tilt stored on its true, flat surfaces: the
tilted surface agrees worse than the flat one, the search finds the tilt, and
the result's shapes, types and refusals are as stated.

## Non-goals

- The reading does not change a surface: deciding which texels belong to it,
  which views' bits to clear, or what height a texel takes is its caller's.
- It does not measure heights. The offset search's best offsets are a
  diagnostic, for the reasons in [§ The offset search](#the-offset-search).
