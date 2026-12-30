# Filling surface gaps

A reconstruction whose points carry patches, small oriented squares of
surface each measured from the photographs that see it, often covers a
surface with patches that do not touch: two neighbouring patches look like
parts of one surface, with a strip between them that no patch describes.
`bench::fill_surface_gaps` finds those pairs, places a new patch between each
pair so that it overlaps both, measures the new patch from the photographs,
and returns a new reconstruction that holds the accepted ones as added
points, with a report of what it found and how each added patch agrees with
its two neighbours.

It serves two uses. It makes a sparse set of patches denser. And it supports
checking a reconstruction: two patches that overlap describe the same piece
of surface twice, and whether the two descriptions agree is a test of the
patches and of the camera poses they were measured through. Patches that do
not overlap cannot be compared that way, and a patch measured between them
can be compared with both.

The new patch is a **fill-in** and the pair it goes between is its **site**;
the two patches of the pair are its **neighbours**. The words are this
operation's own.

## Rust API

The function, its options, its report and its error are in
[`bench/fill_surface_gaps.rs`](../../../crates/sfmtool-core/src/bench/fill_surface_gaps.rs),
re-exported from `sfmtool_core::bench`, and bound as
`sfmtool.bench.fill_surface_gaps` (§ "Python binding"). The site search is
in
[`fill_surface_gaps/sites.rs`](../../../crates/sfmtool-core/src/bench/fill_surface_gaps/sites.rs)
and the agreement in
[`fill_surface_gaps/agreement.rs`](../../../crates/sfmtool-core/src/bench/fill_surface_gaps/agreement.rs).

```rust
#[derive(Params)] // specs/params.md; the last two fields are `skip`
pub struct FillSurfaceGapsOptions {
    pub keypoint_sigma_px: f64,
    pub noise_bar_sigmas: f64,
    pub max_size_ratio: f64,
    pub min_separation: f64,
    pub max_separation: f64,
    pub min_shared_share: f64,
    pub max_slope_difference: f64,
    pub min_views: usize,
    pub min_included_share: f64,
    pub settled_half_extents: f64,
    pub max_fits: u32,
    pub masked_plane: MaskedPlaneNormalOptions,
    pub geometry_search: GeometrySearchOptions,
}

impl Default for FillSurfaceGapsOptions { /* § "Parameters" */ }

impl FillSurfaceGapsOptions {
    pub fn check(&self) -> Result<(), FillSurfaceGapsError>;
}

// What the run refuses of a value before it reads a photograph, for a caller to
// ask first. The value is judged with its pending point edits.
pub fn fill_surface_gaps_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), FillSurfaceGapsError>;

pub fn fill_surface_gaps(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &FillSurfaceGapsOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, FillSurfaceGapsReport), FillSurfaceGapsError>;

// This and the structs below it derive Values (specs/params.md).
#[derive(Default)]
pub struct FillSurfaceGapsReport {
    pub points_at_infinity: usize,
    pub unmeasured_points: usize,
    pub candidate_pairs: usize,
    pub refusals: SiteRefusals,
    pub accepted: usize,
    pub agreeing_with_both: usize, // |z| <= noise_bar_sigmas on both sides
    pub noise_bar_sigmas: f64,     // the run's setting
    pub dropped: usize,
    pub drops: FillInDropCounts,
    pub sites: Vec<FillSite>, // in the order the fill-ins were written
    // Whether the value's colour test decided the fill-ins' visibility bits.
    pub colour_test: Option<MaskedPlaneColourTest>,
}

impl FillSurfaceGapsReport {
    pub fn fill_ins(&self) -> impl Iterator<Item = (&FillSite, &FillIn)>;
    // By worst_abs_z descending, then by point; those with none last.
    pub fn worst_first(&self) -> Vec<(&FillSite, &FillIn)>;
    // The sites with the counts read off them, and nothing else found.
    pub fn of_sites(sites: Vec<FillSite>, noise_bar_sigmas: f64) -> Self;
}

pub struct SiteRefusals {
    pub dissimilar_size: usize,
    pub too_close: usize,
    pub too_few_shared_images: usize,
    pub too_few_edge_texels: usize,
    pub depth_edge: usize,
    pub crease: usize,
    pub covered: usize,
    pub next_to_site: usize,
}

impl SiteRefusals {
    pub fn total(&self) -> usize; // the pairs refused for any reason
    pub fn named(&self) -> [(&'static str, usize); 8]; // by field name, in order
}

// One count per FillInDrop, each field the drop's name.
pub struct FillInDropCounts {
    pub step: usize,
    pub no_finite_position: usize,
    pub not_converged: usize,
    pub too_few_views: usize,
    pub not_localizable: usize,
    pub mask_too_small: usize,
    pub moved_off_site: usize,
}

impl FillInDropCounts {
    pub fn total(&self) -> usize;
    pub fn named(&self) -> [(&'static str, usize); 7];
}

pub struct FillSite {
    pub neighbours: [u32; 2], // point indexes, the lower first
    pub centre: [f64; 3],     // where the fill-in was placed
    pub half_extent: f64,
    pub gap_px: f32,
    pub outcome: FillOutcome,
}

pub enum FillOutcome {
    Accepted(FillIn),
    Dropped(FillInDrop),
}

pub struct FillIn {
    pub point: u32, // its index in the returned reconstruction
    pub views: usize,
    pub added_by_search: usize,
    pub included_share: f32,
    pub moved_half_extents: f32,
    pub agreement: [Option<SurfaceAgreement>; 2], // one per neighbour
}

impl FillIn {
    pub fn worst_abs_z(&self) -> Option<f32>;
}

pub struct SurfaceAgreement {
    pub parallax_px: f32,
    pub z: f32,
    pub texels: u32,
}

pub enum FillInDrop {
    Step { step: &'static str, reason: String },
    NoFinitePosition,
    NotConverged { moved_half_extents: f64 },
    TooFewViews { views: usize, needed: usize },
    NotLocalizable { median_radius_px: f64 },
    MaskTooSmall { included_share: f64 },
    MovedOffSite { moved_half_extents: f64 },
}

impl FillInDrop {
    pub fn name(&self) -> &'static str; // its field of FillInDropCounts
}

pub enum FillSurfaceGapsError {
    NoKeypoints,
    NoPatchFrames,
    NoPatchSurfaces,
    BadPatchSurface(String),
    NoPosedImage,
    ViewsMissing { got: usize, expected: usize },
    ImageOutOfRange { point: u32, image: u32, image_count: usize },
    BadOption { name: &'static str, value: f64, expected: &'static str },
    BadMaskedPlaneOption(NormalError),
    Photograph(PhotographReadError),
    Cancelled,
}
```

### Why it is shaped this way

- **A whole reconstruction in, a whole reconstruction out**, as
  [`refine_normals`](refine-normals.md) and [`refit_points`](refit-points.md)
  are: the caller reads the photographs and passes one `ProjectedImage` per
  image, the input is not changed, and the output is a plain
  `SfmrReconstruction` a command can save and a viewer can push as one
  version. The input's points keep their indexes and every column, and the
  fill-ins follow them, so a caller holding point indexes holds them still.
- **The report lists sites, not pairs.** The candidate pairs outnumber the
  sites: on the dino ground truth a first run has 3,583 pairs for 992 sites,
  3.6 times as many, and a second run over its answer 13,499 for 273, 49
  times as many
  ([`fill-surface-gaps-measurements.md`](fill-surface-gaps-measurements.md)
  § "The dino ground truth"). So the refused pairs are counted by reason and
  only the sites are listed, each with its outcome.
  The counts add up: `candidate_pairs` is `refusals.total()` plus
  `sites.len()`, and every site is accepted or dropped.
- **One entry per site carries what a review needs**: the fill-in's point
  index, its two neighbours and its agreement with each.
  `FillSurfaceGapsReport::worst_first` lists the fill-ins that agree worst with
  a neighbour first, by `FillIn::worst_abs_z`.
- **The report is the values of the op** `fill_surface_gaps`
  ([`../../ops.md`](../../ops.md#the-ops)), as the options are its params, so
  every surface names the counts and the settings alike. In the values a dropped
  site's `outcome` is the drop's name and its sentence. `sites` is marked
  `advanced`: a surface gives its length and reads the entries on request.
- **The keypoint noise is an option with a stated default**, not a value read
  from the reconstruction (§ "The keypoint noise").
- **The error is an enum**, the whole-run refusals shared with the refit
  ([`refit-points.md`](refit-points.md)) under the same names, plus
  `NoPatchSurfaces`, `BadPatchSurface` for a patch surface that breaks the
  format's rules (which the search would index past), and the settings. A
  site's own failure is not an error: it is that site's `FillInDrop`, and
  the run goes on.

### Example

```rust
use sfmtool_core::bench::{fill_surface_gaps, FillSurfaceGapsOptions};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::progress::Progress;

let (filled, report) = fill_surface_gaps(
    &recon,
    &views, // one ProjectedImage per image of `recon`
    &RegionPool::for_kernel_call(),
    &FillSurfaceGapsOptions::default(),
    &Progress::none(),
)?;
assert_eq!(filled.point_count(), recon.point_count() + report.accepted);
// Worst first; a fill-in with no agreement on either side goes last.
let review = report.worst_first();
```

## Theory

A patch's **half-extent** is `e = sqrt(|u × v|)` of its frame's two
half-extent vectors, and its normal is along `u × v`
([`../reconstruction/patch-surface.md`](../reconstruction/patch-surface.md)).
A length between two patches is stated in their **mean half-extent**
`e_m = (e_A + e_B) / 2`.

### Which points take part

A point takes part as a neighbour when it is finite (`w ≠ 0`), its frame
gives a normal, and its patch surface is **measured**: the reconstruction
holds patch surfaces and the point's status says its height field was
measured from the photographs
([`masked-plane-normal.md`](masked-plane-normal.md) § "The measured patch
surface"). A reconstruction that holds no patch surface is refused
(`NoPatchSurfaces`).

- **A point at infinity is skipped** and counted in `points_at_infinity`. It
  is a direction, not a place, so it has no distance to another patch, is no
  neighbour, and is in the way of no fill-in. Nothing in the search reads its
  coordinates as a position.
- **A finite point with no measured surface** is counted in
  `unmeasured_points`. It is no neighbour, since there is no measured surface
  to extend, and where it has a patch frame it still counts as a patch
  already in a gap (§ "Covered").

### Sites

The candidate pairs are the pairs of such points whose centres are within
`max_separation · e_m` of each other. Each is put through these tests in
order, and a pair is counted in `SiteRefusals` under the first one it fails.

| Test | Rule | Refusal |
|------|------|---------|
| Size | the larger half-extent is at most `max_size_ratio` times the smaller | `dissimilar_size` |
| Facing | the two normals are less than 90° apart | `crease` |
| Separation | the distance between the centres across the pair's normal `n = normalize(n_A + n_B)` is at least `min_separation · e_m` | `too_close` |
| Shared images | the posed images that observe both number at least two and at least `min_shared_share` of the observing images of the patch with fewer | `too_few_shared_images` |
| Edge | each patch's surface has at least 10 included texels in the third of its square that faces the other | `too_few_edge_texels` |
| Midpoint | at least two of the shared images see the midpoint, so that the gap there can be stated as parallax | `too_few_shared_images` |
| Depth edge | the gap between the two extended surfaces at the midpoint is within the noise bar (§ "The noise bar") | `depth_edge` |
| Crease | the two extended surfaces' slopes at the midpoint differ by no more than `noise_bar_sigmas` standard deviations of their fits, or by no more than `max_slope_difference` | `crease` |
| Covered | no other patch is in the gap (§ "Covered") | `covered` |
| Spacing | the site's centre is not within `e_m` of a site already chosen (§ "Order") | `next_to_site` |

**Separation.** At `min_separation = 1.5` two patches of one size overlap by
a quarter of their width, and closer pairs overlap enough to be compared
directly. At `max_separation = 3` a patch of the mean size at the midpoint
overlaps each neighbour by a quarter of its width; further apart it would
overlap too little to be compared with either. At a separation of 2, two
patches that touch, it overlaps each by half.

**Extending the surfaces.** A patch's measured surface is a height per texel
above its square. Taking the frame's plane in its place would refuse pairs
on a surface with relief, where two neighbouring patches' frame normals
differ while their surfaces join. So each patch's surface is extended from
the part of it nearest the other patch: the included texels of
the third of its square that faces the other, as 3D points, with a plane
fitted to them by least squares in the midpoint's frame, `ζ = a + b·ξ + c·η`,
where `ζ` is along `n`, `ξ` along the direction between the patches, `η`
across it, and all three are measured from the midpoint of the two centres.
`a` is that surface's height at the midpoint and `(b, c)` its slope.

**Depth edge.** The gap `g = |a_A − a_B|` is the distance between the two
extended surfaces where they would meet. Two patches on either side of a
depth edge, one on an object and one on what is behind it, have a large gap.

**Crease.** The bend `β = ‖(b_A, c_A) − (b_B, c_B)‖` is the difference
between the two slopes. A pair is a crease when the bend is both significant,
over `noise_bar_sigmas` standard deviations of the two fits' slope errors
(from the fits' residuals), and large, over `max_slope_difference`. The
second bar lets a smooth curve through: the fill-in measures its own surface
as a height field, which describes a curve. The default of 0.39 is a bend of
21° between the two extended surfaces; on the dino ground truth it refuses
33 pairs as creases against 431 as depth edges
([`fill-surface-gaps-measurements.md`](fill-surface-gaps-measurements.md)
§ "The dino ground truth").

**Placement.** The fill-in's centre is placed at the midpoint, at the mean of
the two extended surfaces' heights there: `m + n · (a_A + a_B) / 2`. Its
half-extent is `e_m`.

### The noise bar

How far apart two surfaces may be and still be one surface is set by how
precisely the photographs place a surface, stated as pixels of parallax.

**The parallax rate** `k` at a place on a surface with normal `n` is the
pixels a point of the surface moves in one image per scene unit the surface
is displaced along `n`, when the point is held on another image's line of
sight. For an ordered pair of images `(i, j)`, a displacement `δ` along `n`
moves the surface point seen along `i`'s line of sight by `δ / |cos θ_i|`
along that line (`θ_i` between the line and `n`, with `|cos θ_i|` taken as
at least 0.2), and the pair's rate is how far the projection of that point
into `j` moves, per unit `δ`. `k` is the median over the ordered pairs of the
images that observe both patches. It is taken by projecting the displaced
point through each image's own camera, so it holds for every camera model.

**The bar.** A patch's surface is where its photographs agree, and each
photograph places the patch's content with a standard deviation of
`keypoint_sigma_px` per axis (§ "The keypoint noise"). Two independently
measured surfaces therefore differ by `√2 · keypoint_sigma_px` of parallax
from noise alone, and a pair is a depth edge when
`g · k > noise_bar_sigmas · √2 · keypoint_sigma_px`: 0.42 px at the defaults.
The plane fitted to a third of a patch averages the rounding of the stored
heights over its texels, so that rounding is not in the bar.

### The keypoint noise

`keypoint_sigma_px` is the noise of where a photograph puts a patch's
content, with the camera poses taken as exact. **It is a property of the
photographs and of the localizer, not of the solve**, so it is not read from
the reconstruction.

A reconstruction's own reprojection residual is not this number. The residual
holds the keypoint noise and also the solve's pose and lens error, so a bar
taken from it loosens as the solve gets worse: a poorly converged
reconstruction, whose surfaces disagree most, would be judged against the
loosest bar. On exact synthetic keypoints the residual is the round-off of a
stored keypoint, and a bar taken from it would refuse every pair whose
surfaces differ by the rounding of a stored height.

The default is `0.1` px. Measured on the three converged ground truths with
perspective cameras, from the median reprojection error of their
observations, the noise is 0.05 to 0.10 px per axis
([`fill-surface-gaps-measurements.md`](fill-surface-gaps-measurements.md)
§ "Keypoint noise"), and the default is the upper end of that range. The
seoul_bull photographs read 0.09 px under their newer solve and 0.22 px
under their older one, whose lens model is simpler: the difference is the
solve's error, not the photographs' noise.

The two ways of being wrong are not alike. With a value too large, a pair just past the true bar
becomes a site, and its fill-in is still measured from the photographs and
reported with its parallax in pixels, which does not depend on the value.
With a value too small, pairs on one surface are refused and fill-ins that
agree are reported as disagreeing. A caller that has measured the noise of an
image set on a converged reconstruction of it states that value.

### Covered

A patch is **in the gap** of a site when its centre is within one
half-extent `e_m` of the site's centre across the site's normal and within
two along it. A pair whose gap holds the centre of any other finite point
with a patch frame, measured or not, of any size, is refused as `covered`.

The rule reads centres only. A much larger patch whose square reaches into
the gap from a centre outside it does not cover the gap, and a much smaller
one whose centre is in it does.

### Order

The sites are chosen in one pass over the pairs that pass every test before
it, in the order of their gap in pixels `g · k`, ascending, and then of
their neighbours' indexes. A pair whose centre is within its `e_m` of a site
chosen earlier is refused as `next_to_site`, so that where several pairs
would place a fill-in at one place, such as the two diagonals of four patches
at the corners of a square, the best-aligned pair is filled. The fill-ins are
written in that same order, whatever order they were measured in (§
"Determinism and precision").

### Measurement

A fill-in is measured as a track made on the bench by hand is
([`editable-track.md`](editable-track.md)), with the core functions SfM
Explorer's Surface Tiling Mode drives
([`../../gui/track-view.md`](../../gui/track-view.md) § "Surface Tiling
Mode"):

1. **Seeds.** One pixel seed per image that observes both neighbours and
   sees the placed centre inside its photograph: the centre's projection,
   with the radius in pixels a patch of half-extent `e_m` facing that camera
   has there. A site with fewer than two seeds is dropped as `TooFewViews`
   before any step runs. The reference is the seed's image whose line of
   sight is nearest the mean viewing direction of the seeds' images, the normal the
   next step frames the patch with. Every seed is `in`.
2. **`set_stage` to the track stage** triangulates the seeds, frames the
   patch from the reference seed's size with **the mean viewing direction as
   its normal**, and runs the fit: every view is localized against the
   reference's render and the point is triangulated again.
3. **The bars judge every observation.** Every verdict is unpinned and the
   track evaluated, so an image whose content does not match is turned `out`
   by the same bars that judge a track on the bench.
4. **`search_geometry`** from the reference's observation proposes more
   images, each at the place where it finds the patch, and an evaluation
   judges them. Where step 3 turned the reference
   `out`, the search starts from the first `in` observation that has a pixel,
   and where there is none it is skipped. A search that refuses the track for
   any reason but a cancelled run or a photograph that cannot be read adds no
   image, and the steps that follow judge the track as it stands.
5. **`masked_plane_normal`** turns the patch to the plane the photographs
   show and measures its patch surface, with no per-cell state to start
   from.
6. **`fit`**, again until one fit moves the centre by under
   `settled_half_extents` half-extents, at most `max_fits` times.

Every step runs with `masked_plane.fit` as its fit options and that fit's
evaluation options.

**What a fill-in takes from its neighbours** is three things: the placed
centre, which reaches the steps only as the seeds' pixels; the half-extent,
as the seeds' radius; and the list of images. **What it does not take:** the
neighbours' frames and normals, since its normal starts at the mean viewing
direction and its reference is chosen against that direction; their height
fields, since the track carries no patch surface
until the masked-plane normal measures one; and their keypoints, bitmaps,
verdicts and observations, since every seed's provenance is a pixel.

### Acceptance

A measured fill-in is written when all of these hold, tested in this order,
and otherwise its site's outcome is the first that does not:

| Test | Rule | Drop |
|------|------|------|
| A place | the track resolved to a finite position, not a direction | `NoFinitePosition` |
| Converged | the last fit moved the centre by under `settled_half_extents` half-extents | `NotConverged` |
| Views | at least `min(min_views, shared images)` observations are `in` | `TooFewViews` |
| Localizable | the median ZNCC self-similarity radius of the `in` observations is at most the track's bar, `BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS` | `NotLocalizable` |
| Mask | the patch surface is measured and includes at least `min_included_share` of its texels | `MaskTooSmall` |
| On its site | the centre is in the gap of its own site (§ "Covered") | `MovedOffSite` |

A bench step that refuses the track drops the fill-in as `Step`, with the
step's name and its sentence, except that a refusal for too few observations
is `TooFewViews`, and that a geometry search that cannot run drops nothing
(step 4 of § "Measurement"). A read of a photograph that fails is not a drop: it fails
the run.

**Settled.** 0.05 half-extents is under one texel of a 24-texel patch, 0.083
half-extents wide, so the texels of the surface stay within a texel of where
the fit that follows the normal step leaves the patch. A fit places a view of
a measured surface that is not flat by the step through the surface alone,
which moves it at most one grid px
([`patch-keypoint-localization.md`](../patch/patch-keypoint-localization.md)
§ "Through a measured patch surface"), so a fill-in whose views must move
further takes several fits to settle. `max_fits` is 8 for that reason: on the
dino ground truth 3 fits leave 28 fill-ins unsettled and 8 leave 3
([`fill-surface-gaps-measurements.md`](fill-surface-gaps-measurements.md)
§ "How many fits"). A fill-in that settles sooner stops there, so a larger
`max_fits` changes no fill-in that a smaller one writes. Settling does not
show that a fill-in is on the surface: those that need more than 3 fits
disagree with their neighbours more often than the others (the same section),
which the report's agreement shows and no acceptance test reads.

**Mask.** A fill-in overlaps both neighbours only where its surface reaches
both halves of its square, so one that includes under half of its texels can
at best be compared with one.

**Localizable.** The bars of step 3 already turn `out` an observation whose
own self-similarity radius is over the bar, so a fill-in whose content does
not say where it is usually drops for too few views. The test stands for the
fill-in none of whose `in` observations has a reading.

**On its site** makes a second run safe (§ "A second run"). It reads the
site's normal, the mean of the neighbours' normals, to say which way is
across the gap. That is a test of where the measured fill-in ended, made
after the measurement; no step that measures the fill-in reads it.

### Agreement

For each neighbour, the report states how the fill-in's measured surface
agrees with the neighbour's over the part of the fill-in that lies on it.
Each included texel of the fill-in is a 3D point; its place in the
neighbour's patch coordinates is read along the neighbour's normal, and where
the neighbour's surface has a height there (bilinear between its texel
centres), the texel's **offset** is its distance from that surface along the
neighbour's normal, positive on the side the normal points to.

- `parallax_px` is the median over those texels of `offset · k`, with `k`
  the parallax rate at their centroid over the images that observe both the
  fill-in and the neighbour.
- `z` is the median of `offset · k / σ`, where
  `σ² = 2 · keypoint_sigma_px² + q_F² + q_N²` and each `q` is the rounding of
  one height to its stored code as parallax: the step between neighbouring
  codes at that code, over `√12`, times the patch's half-extent and `k`.
- `texels` is how many texels were compared. With fewer than 8, or with
  fewer than two images that see the overlap, the side has no agreement.

Unlike the depth-edge bar, the noise of a single texel keeps the rounding of
its two heights, since nothing averages it.

`FillSurfaceGapsReport::agreeing_with_both` counts the fill-ins with
`|z| ≤ noise_bar_sigmas` on both sides, and the run's info message states it.

### What agreement shows

A fill-in is measured from the same photographs, through the same camera
poses, as its neighbours. **Its agreement with them shows that the
measurement repeats**: a patch started from another place, on another texel
grid, from the mean viewing direction, arrives at the same surface. It is not
independent confirmation of the poses. Two patches measured through the same
wrong poses agree with each other on a surface that is wrong in the same way.

What it does give:

- **A disagreement is evidence.** A fill-in that agrees with one neighbour
  and not the other says which of two patches is off the surface the
  photographs show there, which the two patches alone, not overlapping, could
  not say.
- **More of the surface is checked.** Each fill-in overlaps two patches that
  overlapped each other little or not at all.

### A second run

**No site a run filled is a site of a later run over its answer.** An accepted
fill-in's centre is in the gap of its own site (the last acceptance test),
and the input's points are not moved, so the same pair gives the same site
centre and normal and is refused as `covered` by its own fill-in. No two
fill-ins are stacked at one place.

A later run can still add points, at other places:

- **A site whose fill-in was dropped is tried again**, since nothing records
  the attempt.
- **A fill-in is a patch like any other, so it is a neighbour of new
  sites.** A fill-in between two patches `max_separation` apart is
  `min_separation` from each, so where it settled a little off the midpoint,
  or is a little smaller than a neighbour, the pair it makes with that
  neighbour is a site of the next run. Two fill-ins can be a pair too, such
  as those on opposite sides of a square of four patches, whose midpoint is
  the square's centre.

On the dino ground truth the first run wrote 924 fill-ins and a second run
over its answer 192 more, none at a site of the first
([`fill-surface-gaps-measurements.md`](fill-surface-gaps-measurements.md)
§ "A second run"). Runs repeated until one adds no point leave every pair of
neighbouring patches closer than `min_separation`, covered, or refused.

### Fill-ins are ordinary points

A fill-in is measured from the photographs as a point made on the bench by
hand is, and it is written with the record a commit of its track writes
([`editable-track.md`](editable-track.md) § "Commit"): a free point with its
position, patch frame, measured patch surface, keypoints, readings and,
where the reconstruction stores them, its bitmap. **It carries no mark in the
file that says it is a fill-in, and the operation changes no file format.**
Which points a run added is in its report (`FillIn::point`), and they are the
points after the input's.

## Implementation notes

- **The site search reads no photograph.** It reads the stored patch frames,
  height codes and tracks, and the cameras and poses of the views it is
  handed. The poses are the views', as every bench step reads them; of the
  image rows of `recon` it reads only whether each carries a pose.
- **The neighbour search is a spatial index**, `spatial::PointCloud` over the
  centres of the finite points that have a patch
  ([`../spatial/point-cloud-index.md`](../spatial/point-cloud-index.md)).
  Each pair is owned by its larger patch (the lower index of two the same
  size): the larger half-extent is at least `e_m`, so a query of
  `max_separation` of its own half-extents finds every partner, and each pair
  is examined once. The covered test is a query of `√5 · e_m`, the furthest
  a covering centre can be, and the spacing test a second index over the
  candidate sites' centres. The index returns a query's hits in no stated
  order, so each list is sorted before it is used.
- **`covers` is one function** read by the covered refusal and by the
  on-its-site acceptance, which is what makes § "A second run" hold: the two
  cannot come to differ.
- **Writing is `add_point` of the commit's record.** A commit of a track with
  no origin, none of whose observations was pulled from a point, is
  `point_record` followed by `EditedReconstruction::add_point`, and the run
  calls those two, building every record in the parallel loop and adding
  them to one overlay in site order. Calling `commit` per fill-in would clone
  the overlay's added points for each one. With no deletion and no
  replacement, materialising the overlay keeps the input's indexes and
  appends the additions in the order they were added.
- **The parallax rate is taken over at most 32 images**, evenly spaced
  through the list where there are more, since it reads every ordered pair.

## Determinism and precision

**The output is the same for every thread count.** The pairs are judged and
the fill-ins measured in parallel, each against the reconstruction as it was
handed in and none reading another's answer; the sites are chosen and the
points written in the one order of § "Order". The fill-ins are measured in
the bulk kernels' point order of each site's lower-index neighbour, by its
reference image and then by its reference keypoint's row and column
([camera/view-region-pyramids.md](../camera/view-region-pyramids.md#rust-api)):
a site lies between its neighbours, so the sites measured together read
nearby tiles of the same photographs. Each answer is put back at its site,
so this order changes no answer. The bench steps a fill-in runs are
themselves deterministic. A test compares a one-thread run with the default
pool's, value and report, and another a run over the sites in their own
order on one thread with one in the bulk order on four threads through a
region pool of half the first run's peak, value and report.

**The site search and the agreement compute in `f64`.** A reconstruction's
positions are `f64` world coordinates, and the quantities compared are
differences between them of a few ten-thousandths of a half-extent (the
finest height step is 0.0016 half-extents), which `f32` loses for a patch
far from the world origin. The loops are over at most `R²` texels per patch,
576 at the default resolution, so computing in `f64` adds no measurable
time. The reported `gap_px`, `parallax_px`, `z`, `included_share` and
`moved_half_extents` are `f32`: they are read to two or three significant
digits.

## Parameters

Defined by `impl Default for FillSurfaceGapsOptions`. The first eleven are the settings
of the op, with their ranges and units in its schema. `masked_plane` and
`geometry_search` are `#[param(skip)]`: they configure the steps that measure a fill-in,
and only a typed caller sets them, but for `masked_plane.colour_reading`, which the
Python binding and the `sfm xform` step also take.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `keypoint_sigma_px` | `0.1` | Standard deviation of a keypoint's localization, per axis, source-image px (§ "The keypoint noise"). |
| `noise_bar_sigmas` | `3.0` | Standard deviations at which two readings disagree: the depth-edge bar and the significance of a crease. |
| `max_size_ratio` | `1.5` | Largest ratio of the two half-extents. |
| `min_separation` | `1.5` | Smallest distance between the centres across the pair's normal, in mean half-extents. |
| `max_separation` | `3.0` | Largest distance between the centres, in mean half-extents. |
| `min_shared_share` | `0.5` | Share of the smaller track's images that must observe both patches. |
| `max_slope_difference` | `0.39` | Largest bend that is not a crease, half-extents of height per half-extent of length. |
| `min_views` | `3` | Observations a fill-in needs, or its site's shared images where fewer. |
| `min_included_share` | `0.5` | Share of its texels a fill-in's measured surface must include. |
| `settled_half_extents` | `0.05` | Movement of the centre by one fit under which it has settled. |
| `max_fits` | `8` | Most fits after the normal step (§ "Acceptance", "Settled"). |
| `masked_plane` | `MaskedPlaneNormalOptions::default()` | The normal step, and through its `resolution` the patch resolution of the fits and evaluations. `warm_start` is not read. Its `colour_reading` is off by default, so a fill-in is read by ZNCC ([masked-plane-normal.md § The colour reading](masked-plane-normal.md#the-colour-reading)). |
| `geometry_search` | `GeometrySearchOptions::default()` | The search for more images. |

`check` refuses a `keypoint_sigma_px`, `noise_bar_sigmas`, `min_separation`
or `settled_half_extents` that is not a positive number, a `max_size_ratio`
under 1 or not finite, a `max_separation` under `min_separation` or not
finite, a `min_shared_share` outside `(0, 1]`, a `max_slope_difference` that
is negative or not finite, a `min_views` under 2, a `min_included_share`
outside `[0, 1]`, a `max_fits` of 0, and whatever the masked-plane normal's
own check refuses.

## The run

`progress` names three stages: `find sites`, which counts the candidate
pairs as `pairs`; `measure fill-ins`, which counts the sites as `sites`; and
`write back`. Over a value whose colour model calibrates an image and
stores no colour test, a fourth stage, `colour test`, comes before `measure
fill-ins`: the masked-plane normal's colour rule reads its noise floors,
bar and minimum region from the value there, once for every fill-in; where
the model stores them, the run takes them from it with no such stage
([masked-plane-normal.md § The colour rule](masked-plane-normal.md#the-colour-rule)).
`FillSurfaceGapsReport::colour_test` is what that reading answered:
`Applied`, `NotAvailable`, or `PhotographsMissing` where the views lacked
the photograph of an image some point observes, when every fill-in's bits
are decided by cell shift. The steps of one fill-in report nothing, being one of many in a
parallel loop, and read the run's cancel flag. A cancelled run returns
`Cancelled` and a run in which a photograph could not be read returns
`Photograph`; neither returns a reconstruction. The run ends with an info
message: the fill-ins written, the sites, the pairs, and how many fill-ins
agree with both neighbours.

Measured on the dino ground truth at `max_fits` 3, a fill-in costs at most 1.4
seconds of one core, and the site search is 0.1 s of a run of three minutes
([`fill-surface-gaps-measurements.md`](fill-surface-gaps-measurements.md) §
"The dino ground truth").

## Python binding

`sfmtool.bench.fill_surface_gaps(recon, images, *, keypoint_sigma_px=None,
noise_bar_sigmas=None, max_size_ratio=None, min_separation=None,
max_separation=None, min_shared_share=None, max_slope_difference=None,
min_views=None, min_included_share=None, settled_half_extents=None,
max_fits=None, colour_reading=None, progress=None)`
([`bench/fill_surface_gaps.rs`](../../../crates/sfmtool-py/src/bench/fill_surface_gaps.rs))
takes an `sfmtool.reconstruction.SfmrReconstruction` and `images` as
`sfmtool.bench.refit_points` does (one decoded image per image, or an
`ImagePyramidSet`). Each keyword is the option of the same name, `None` for
the Rust default; the measurement's steps run at their defaults, but for
`colour_reading`, which sets `masked_plane.colour_reading` (`None` leaves it
`False`). A caller
holding an `EditedReconstruction` folds it first with its `materialize`.

It returns `(SfmrReconstruction, report)`, the report a dict:
`points_at_infinity`, `unmeasured_points`, `candidate_pairs`, `refusals` (a
dict keyed by `SiteRefusals`' field names), `accepted`, `dropped`, `drops`
(a dict keyed by `FillInDropCounts`' field names: `step`, `no_finite_position`,
`not_converged`, `too_few_views`, `not_localizable`, `mask_too_small`,
`moved_off_site`) and `sites`, a list of dicts in site order. Each site has
`neighbours`, `centre`, `half_extent`, `gap_px` and `outcome`, which is
`"accepted"` or the drop's name. An accepted site adds `point`, `views`,
`added_by_search`, `included_share`, `moved_half_extents`, `agreement` (a
list of two entries, each `None` or a dict of `parallax_px`, `z` and
`texels`) and `worst_abs_z`; a dropped one adds `reason`, the drop's
sentence.

```python
from sfmtool.bench import fill_surface_gaps
from sfmtool.patches import ImagePyramidSet

filled, report = fill_surface_gaps(recon, ImagePyramidSet.read(recon))
worst_first = sorted(
    (s for s in report["sites"] if s["outcome"] == "accepted"),
    key=lambda s: -(s["worst_abs_z"] or 0.0),
)
```

The settings are refused before the photographs are decoded. The run goes
with the GIL released while the calling thread runs Python's signal handlers
every 50 ms ([`../../python-progress.md`](../../python-progress.md)). A
refusal of the whole run raises `ValueError` with its sentence, a cancelled
`progress` raises `InterruptedError`, and a read of a photograph that fails
raises as the other bench bindings raise it.

## Testing

[`bench/tests/fill_surface_gaps.rs`](../../../crates/sfmtool-core/src/bench/tests/fill_surface_gaps.rs)
runs on a textured plane seen by four pinholes. Its patches are set by hand
with flat measured surfaces, so each site rule is stated exactly and reads no
photograph, and only a site's fill-in is measured:

- a gap between two patches on the plane is filled: the fill-in is a new
  point after the input's, on the plane, of the neighbours' size, measured,
  agreeing with both, and the input's points are as they were;
- a second run over the answer adds nothing, each filled pair refused as
  covered;
- one thread and the default pool give the same value and report;
- a run in the bulk kernels' order gives the value and report of a run over
  the sites in their own order;
- a depth edge is refused at the default noise and is a site at ten times
  it, where the fill-in lands on the plane the photographs show, agrees with
  the neighbour on it and stands off the other by the gap;
- a roof and two patches facing apart are creases, and a roof whose halves
  are 100° apart is refused by the facing rule with the slope test turned
  off;
- a gap holding a patch, measured or not, is covered; overlapping pairs are
  too close; patches of dissimilar size, with too few shared images or with
  no texels facing the other are refused;
- of two sites at one place one is filled;
- points at infinity are no pair, are counted, and are left as they were;
- a fill-in is dropped as not converged, with too few views, and with too
  small a mask;
- a fill-in on a bumped, tilted surface that settles in its second fit is
  written at the default `max_fits`, on that surface, and dropped as not
  converged at one;
- every whole-run refusal and every setting `check` refuses;
- a photograph that cannot be read fails the run;
- the stages, the counts, and cancellation before and during the run.

Each test checks that the report's counts add up.
[`fill_surface_gaps/tests.rs`](../../../crates/sfmtool-core/src/bench/fill_surface_gaps/tests.rs)
tests the gap rule, the on-its-site acceptance test with centres in and out
of a site's gap, the shared images, a texel's place, and the drops' names
and counts. The drops `Step`, `NoFinitePosition`, `NotLocalizable` and
`MovedOffSite` have no test that reaches them through a run: each needs a
fit that fails in one particular way, which no small scene gives.
[`test_fill_surface_gaps_rust_bindings.py`](../../../tests/rust_bindings/bench/test_fill_surface_gaps_rust_bindings.py)
tests the binding on the seoul_bull ground truth: the report's shape and
counts, a second run, the keywords, the progress and the refusals, and
over the ground truth calibrated, that `colour_reading=True` measures other
fill-ins than the default.

## Non-goals

- **No list of points to examine.** A run is over the whole reconstruction.
  Its callers are `sfm xform --fill-surface-gaps`
  ([`fill-surface-gaps-command.md`](../../cli/reconstruction/xform/fill-surface-gaps-command.md)),
  through the Python binding, and the op `fill_surface_gaps`
  ([`../../ops.md`](../../ops.md#the-ops)), which SfM Explorer's *Fill Surface Gaps* and
  its MCP tool
  ([`../../gui/edits/fill-surface-gaps.md`](../../gui/edits/fill-surface-gaps.md)) and
  `sfmtool.ops.fill_surface_gaps` run;
  a run limited to the pairs of some points is proposed in
  [`../../drafts/fill-surface-gaps-amendment.md`](../../drafts/fill-surface-gaps-amendment.md).
- **It does not mark its points.** A fill-in is an ordinary point
  (§ "Fill-ins are ordinary points").
- **It does not derive the keypoint noise.** The caller states it, or takes
  the default; what deriving it would take is in
  [`../../drafts/fill-surface-gaps-amendment.md`](../../drafts/fill-surface-gaps-amendment.md#what-the-core-function-may-need-for-this).
- **It moves and removes nothing.** The input's points, cameras and poses are
  as they were; a pair that disagrees is reported, not corrected.
- **It does not fill past the neighbours.** A fill-in goes between two
  measured patches; a surface's outer edge, with a patch on one side only,
  is not extended.
