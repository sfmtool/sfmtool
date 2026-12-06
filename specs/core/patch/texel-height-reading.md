# Texel Height Reading

A point's measured patch surface stores, for each texel of a small square
grid laid on the point's patch, a height along the patch normal. Those
heights are set by a fit that works on cells several texels wide, and some
texels carry no height at all. The texel height reading asks the photographs
directly, texel by texel: it renders every view that sees the surface at the
stored heights and at a range of offsets from them, and reports, for each
texel, the offset at which the views agree best, how well they agree there
and at the stored height, how sharply that agreement peaks, and how many
views saw the texel. A caller uses it to give a texel a height of its own,
with a weight, where a fill from its neighbours would be a guess, and to
decide whether a texel belongs to the surface by how well the views agree at
its own best height.

## Interface

The reading lives in
[texel_heights.rs](../../../crates/sfmtool-core/src/patch/texel_heights.rs),
in the `patch` module beside the renders through a measured surface it is
built from, and is bound as `SfmrReconstruction.read_texel_heights`.

```rust
pub struct TexelHeightOptions {
    pub search_half_extents: f64, // 1
    pub step_half_extents: f64,   // 0.05
    pub window_radius: usize,     // 1
    pub sampler: SamplerChoice,   // per view
}

pub struct TexelHeightView<'a> {
    pub view: ProjectedImage<'a>,
    pub keypoint: Option<[f64; 2]>,
    pub visible: Vec<bool>,
}

pub struct TexelHeightReading {
    pub resolution: usize,
    pub offsets: Vec<f32>,
    pub residuals: Vec<f32>,
    pub base_residuals: Vec<f32>,
    pub curvatures: Vec<f32>,
    pub sigmas: Vec<f32>,
    pub view_counts: Vec<u16>,
    pub view_residuals: Vec<f32>,
}

pub fn read_texel_heights(
    patch: &OrientedPatch,
    heights: &[f64],
    views: &[TexelHeightView<'_>],
    pool: &RegionPool,
    options: &TexelHeightOptions,
    progress: &Progress<'_>,
) -> Result<TexelHeightReading, TexelHeightError>;

pub struct ReconstructionTexelHeights {
    pub readings: Vec<(usize, TexelHeightReading)>,
    pub unmeasured: Vec<usize>,
    pub at_infinity: Vec<usize>,
}

pub fn read_reconstruction_texel_heights(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    points: Option<&[usize]>,
    pool: &RegionPool,
    options: &TexelHeightOptions,
    patches_done: Option<&AtomicUsize>,
    progress: &Progress<'_>,
) -> Result<ReconstructionTexelHeights, TexelHeightError>;
```

`read_texel_heights` reads one patch at base heights the caller gives, as
`f64` with `NaN` for a texel off the surface, through visibility the caller
gives per view. It takes heights rather than a stored row of codes so that a
caller can read a surface the codes cannot hold: a candidate surface whose
heights reach past `±1` half-extent, or heights filled into texels the stored
surface excludes. `read_reconstruction_texel_heights` reads the measured
points of a reconstruction at their stored heights, each from its own
observations through their stored keypoints and visibility bits, parallel
across points. It lists the points asked for that it does not read, by why,
rather than dropping them: `unmeasured` for a point whose surface is not
measured, and `at_infinity` for a measured point at infinity
([§ Points at infinity](#points-at-infinity)). With `points` set to `None` it
reads every measured point.

Each column of a `TexelHeightReading` holds one value per texel of the
`R × R` grid, row-major (`y · R + x`), `view_residuals` one row of `R²` per
view given. A texel is **read** where its base height is given and at least
two views see it at some offset; at a texel not read every float column
holds `NaN` and `view_counts` holds `0`.

| Column | Meaning |
|--------|---------|
| `offsets` | The best offset, in half-extents along the patch normal, added to the base height. |
| `residuals` | The residual at the best grid offset, the least over the search ([§ The residual](#the-residual)): `0` where the views agree exactly, about `1` where they share nothing but their own grey spread. |
| `base_residuals` | The residual at the base height, offset `0`, where it is read there. |
| `curvatures` | The residual's second derivative in the offset at the best offset, per half-extent squared: how sharply the agreement peaks. `NaN` where the best offset is not refined. |
| `sigmas` | The standard deviation of the best offset, in half-extents; infinite where the curvature is `0` and `NaN` where it is `NaN`. |
| `view_counts` | How many views see the texel at the best grid offset. |
| `view_residuals` | Per view, its own squared deviation from the views' mean over the window at the best grid offset, scaled to the residual's units; `NaN` where that view does not see the texel there. |

The errors are a `TexelHeightError`: options out of their range, base
heights that are not `R²` long for an `R` of at least `2`, a visibility that
is not one entry per texel, a patch at infinity or one whose frame gives no
normal, a reconstruction with no patch surface or no inline keypoints, a
point past the points, views that are not one per image, inconsistent stored
patch frames, a photograph that could not be read, and a cancelled call.
Nothing a caller passes panics.

```rust
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::texel_heights::{
    read_reconstruction_texel_heights, TexelHeightOptions,
};
use sfmtool_core::progress::Progress;

let read = read_reconstruction_texel_heights(
    &recon, &views, Some(&[3, 45]), &RegionPool::for_kernel_call(),
    &TexelHeightOptions::default(), None, &Progress::none(),
)?;
for (point, reading) in &read.readings {
    let r = reading.resolution;
    println!("point {point}: centre offset {}", reading.offsets[r / 2 * r + r / 2]);
}
```

## The reading

### Rendering at each offset

The search's offsets are `j · step` for every integer `j` with
`|j| ≤ round(search / step)`, symmetric about `0`, so the base height is one
of them. At each offset every view is rendered as an `R × R` tile through
the patch re-anchored on the view's keypoint, each texel at its base height
plus the offset, all texels of a render at the same offset. This is the
render every stored bitmap and observation reading takes through a measured
surface ([patch-cloud.md § Through a patch surface](patch-cloud.md#through-a-patch-surface)),
built by the same per-texel projection (`WarpMap::from_patch_texel_heights`,
the heights-in-`f64` form of `WarpMap::from_patch_surface`) and read through
the same samplers and photograph regions, with the tile's values kept in
`f32` rather than rounded to 8 bits (`render_source_tile_with_grad_into`): an
offset that moves a view by a fraction of a pixel changes a sample by a
fraction of a level, which rounding would turn into steps of the residual.
Each view's sampler is chosen once,
from the flat patch frame's Jacobian, and kept at every offset, so that a
change of sampler between two offsets does not show as a change of
agreement. A sample counts for a view where the view's visibility bit for
its texel is set and it lands on the photograph; a texel whose base height
is `NaN` is off the surface and counts for no view.

The tile's colour is turned to grey by the matcher's BT.601 formula, without
its rounding to 8 bits. Each view's grey in each render is then normalised by
its own median and its median absolute deviation (times `1.4826`, at least one
8-bit level) over the samples it sees in that render. This takes out each
photograph's exposure and contrast, so views compare by texture. The
normalisation is taken per render rather than once at the base heights: a
normalisation fixed at the base heights would shrink the residual wherever an
offset moves a view onto a region of lower contrast, and pull the best offset
there.

### The residual

At each offset and each sample that `K ≥ 2` views see, the views' normalised
values have a mean, and the sample contributes their summed squared
deviations from it, with `K − 1` degrees of freedom. A texel's **residual**
at that offset is the sum over the texels of its window, the `(2ρ + 1)²`
texels at most `ρ` columns and rows from it that are on the surface, divided
by the sum of their degrees of freedom: the views' pooled variance about
their mean, in units of each view's spread squared. It is read only where at
least two views see the texel itself.

The measure needs no reference view: every view that sees a sample counts
the same there, and a view that sees only part of the window counts where it
sees. Its expected value is the variance of a view's noise where the views
agree, whatever their number, so residuals of texels seen by different
numbers of views compare. A view's own part, `view_residuals`, is its squared
deviation averaged over the window's samples it sees, each scaled by
`K / (K − 1)` so that its expected value is the residual's: a view whose
part is far above the others' is the one that disagrees.

### The best offset and its spread

The best grid offset is the one of least residual, a tie going to the offset
nearest `0`, and its residual `r₀` is the one reported. Where it has a read
neighbour on both sides, the parabola through the three gives the refined
offset, within half a step of it, and the curvature
`c = (r₋ − 2r₀ + r₊) / step²`.
At the end of the search, or beside an offset where the texel is not read,
the grid offset is kept unrefined and the curvature is `NaN`: a best offset
at the end of the search says that the agreement still rises past it.

The standard deviation is `σ = √(2 r₀ / (n c))`, with `n` the window's
degrees of freedom at the best grid offset. It is
the spread of a least-squares offset when the window's `n` residual terms are
independent with the variance `r₀`: near its minimum the summed squares are
`n r₀ + n c (δ − δ*)² / 2`, whose curvature over the noise variance `r₀` is
the offset's information. `r₀` is the grid value rather than the parabola's
vertex, which a residual of nearly `0` can take below `0`. The samples of
one view are not independent (the sampler blends neighbouring pixels, and a
window shares its samples with its neighbours'), and where the views barely
differ the residual is small whatever the height, so `σ` is a weight to
compare texels by rather than a calibrated error
([§ Measurements](#measurements)).

The window shares one offset across its texels, so the reading assumes the
base surface's shape is right over the window and measures how far it lies
from the photographs along the normal. Over a window of `3 × 3` texels that
holds wherever the surface is smooth at that scale.

### Points at infinity

A point at infinity's patch is a region of the sphere of directions, and a
height along its normal moves no view's projection, so its heights cannot be
read. `read_texel_heights` refuses such a patch with
`TexelHeightError::AtInfinity`, and `read_reconstruction_texel_heights` lists
it in `at_infinity` rather than reading it.

## Parameters

The defaults are `TexelHeightOptions::default()` in
[texel_heights.rs](../../../crates/sfmtool-core/src/patch/texel_heights.rs).

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `search_half_extents` | `1` | How far the offsets reach either side of each base height, in half-extents. |
| `step_half_extents` | `0.05` | The spacing of the offsets, in half-extents. |
| `window_radius` | `1` | The window's radius in texels: a `3 × 3` window. |
| `sampler` | per view | The sampler rule, as every tile render picks it. |

**The search.** A stored height is read from cells about a third of a
half-extent wide and from shifts searched a few samples either way, and the
surfaces those cells cannot follow, such as one face of a corner seen from a
patch frame nearly aligned with the other face, need heights up to about one
half-extent from the stored ones. A search of `±0.3` half-extents misses
those; `±1` reaches them, and reaches across the whole range the height
codes hold from a texel at height `0`. The cost is linear in the number of
offsets: `2 · round(search / step) + 1` renders of every view, 41 at the
defaults ([§ Measurements](#measurements) gives the time).

**The step.** At `0.05` half-extents the parabola through three offsets
places a texel as well as a finer step does: on seoul_bull, a step of `0.01`
moves the median distance of the offsets from the stored heights only from
0.166 to 0.168 half-extents, and the share within `0.05` from 25% to 24%, at
five times the cost. A coarser step leaves the
parabola to span more of the agreement's peak.

**The window.** A `3 × 3` window is the least that holds a texture gradient
in both directions around the texel, so a texel on an edge can be placed; a
wider one mixes texels whose heights differ and blurs the height map. On
seoul_bull and seattle_backyard a `9 × 9` window brings more offsets within
`0.05` of the stored heights (39% and 32% against 25% and 19%), and that is
the smoothing: it reads one offset over a third of the patch.

A search may render at most `MAX_TEXEL_HEIGHT_OFFSETS` (1,001) offsets; past
that the call is refused as a mistake rather than a reading.

## Determinism and precision

The geometry (the frame, the heights and the projections) is `f64`, as every
warp map builds it. The grey samples, their normalisation and the residual
sums are `f32`: each sample is a blend of 8-bit pixels, and a texel's sums run
over at most `(2ρ + 1)²` samples of each view, a few hundred terms whose
`f32` rounding bound is under `10⁻⁴` of the sum, far below the residual
differences between neighbouring offsets that the reading compares. The
outputs are `f32`; the height codes' finest step is about `0.0016`
half-extents. Each point is read by one thread in a fixed order, so the
reading of a point is bit for bit the same for every thread count.

## Python binding

`SfmrReconstruction.read_texel_heights(images, *, points=None,
search_half_extents=1.0, step_half_extents=0.05, window_radius=1,
sampler="per_view", progress=None)` takes the photographs as a list of
images or an `ImagePyramidSet`, and returns a dict of read-only arrays:
`points` (int64, the points read, ascending), the `(n, R, R)` float32
`offsets`, `residuals`, `base_residuals`, `curvatures` and `sigmas`, the
`(n, R, R)` uint16 `view_counts`, `view_residuals` (a list with one
`(K, R, R)` float32 array per point read, one row per observation of its
track) and the int64 `unmeasured` and `at_infinity`. A point past the points
is an `IndexError`, a photograph that could not be read a `RuntimeError`, and
every other refusal a `ValueError`.

It reads the stored surface. A caller that wants to read another one, such as
the stored heights with excluded texels filled, stores it first with
`clone_with_changes(patch_height_codes_y_x=…, patch_visibility_y_x_bits=…)`.

```python
from sfmtool.patches import ImagePyramidSet
from sfmtool.reconstruction import SfmrReconstruction

recon = SfmrReconstruction.load("scene.sfmr")
got = recon.read_texel_heights(ImagePyramidSet.read(recon), points=[3, 45])
heights = got["offsets"][0]  # point 3's offsets from its stored heights
```

## Measurements

[texel-height-reading-measurements.md](texel-height-reading-measurements.md)
holds the runs on the four checked-in ground truths, given measured surfaces
by the masked-plane normal. What they decided:

- **Cost.** The reading at the defaults takes 1.7 to 8.6 ms a point (the
  most for dino_dog_toy's 19 views a point), about a tenth of the
  masked-plane conversion that measures the surfaces, and 2.8 times a search
  of `±0.3`. The wider default is affordable.
- **Offsets at the stored heights.** Where a point's views have parallax,
  most included texels read within `0.05` half-extents of their stored
  height (82% on dino_dog_toy). Where the parallax is small the two disagree
  by tenths of a half-extent, and `σ` does not grow to match, so it is a
  relative weight.
- **Heights for regained texels.** On 51 points where a membership rule
  regains texels, the fill plus the best offset keeps the views' NCC where
  the stored surface had it (median ΔNCC +0.0012, 10th percentile −0.0048
  at `±1`), where the neighbour fill loses it (−0.0011, −0.0363). It
  reproduces an earlier prototype that rendered 13 offset copies of each
  surface, and the `±1` search recovers a house corner the `±0.3` search
  cannot reach.

## Testing

[texel_heights/tests.rs](../../../crates/sfmtool-core/src/patch/texel_heights/tests.rs)
reads the synthetic relief of the keypoint kernels' tests, a textured bowl
seen by four pinhole cameras whose true height at every texel is known: from
a flat base the offsets recover the relief; at the true heights they sit near
`0`, and a bias added to them comes back; `σ` is the parabola's spread over
the window's degrees of freedom; a view takes part only where its bits are
set; a texel off the surface is neither read nor sampled; a least residual at
the end of the search is not refined; the per-texel map is the surface map
at the codes' heights; bad input and a cancelled call are refused; and a
reconstruction lists the points it does not read.
[test_texel_heights_rust_bindings.py](../../../tests/rust_bindings/reconstruction/test_texel_heights_rust_bindings.py)
reads the demo scene with a tilt stored on its true, flat surfaces, and checks
that the offsets undo the tilt, the shapes and types of the result, and the
refusals.

## Non-goals

- The reading does not change a surface: it reports heights and residuals,
  and deciding which texels belong to the surface, or what height a texel
  takes, is its caller's.
- It does not search each texel's offset on its own: a window shares one
  offset, so a texel whose neighbours lie at very different heights reads the
  window's compromise.
