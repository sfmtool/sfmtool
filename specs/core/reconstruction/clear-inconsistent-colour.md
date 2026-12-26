# Clear Inconsistent Colour

A point of a reconstruction is seen in several photographs, and a surface
that scatters light evenly has the same colour in all of them once each
photograph's exposure, white balance, vignetting and tone curve are taken
out. Where one photograph shows a different colour at part of the point's
patch, that photograph is not showing the same surface there: something
stands in front of it, a highlight or sheen lies on it, or a shadow moved.
This step finds those places. It compares each view of each point with what
the point's other views agree on, texel by texel, through the
reconstruction's colour model, and where a view differs by more than the
reconstruction's own photographs differ between two nearly identical views
it flags that view there, as not showing the surface. A view that differs
over too much of its patch has its observation removed. The step writes no
visibility bit: a view it keeps holds the bits it held before.

The step does not say why a texel differs. An occluder, a highlight, sheen
and a shadow that moved are one case, in either direction: brighter, darker
or a shift in hue.

It is not a test of position and searches for none. It reads every view at
its stored keypoint and tolerates a displacement of one texel, so that a
sharp edge a fraction of a texel off does not read as a colour difference;
the bench's *Shift* reading is the product's report of position. It runs
after the position bars (the ZNCC and shift bars) have removed wrong and
mislocalized observations. A wrong match on repeated texture is consistent
in colour and passes: the step is not a match test.

## Rust API

The step lives in
[inconsistent_colour.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour.rs),
with its statistic in
[inconsistent_colour/statistic.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/statistic.rs),
its rule in
[inconsistent_colour/rule.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/rule.rs),
and the test it reads from a reconstruction before it judges a view (the
noise floors, the bar and the minimum region) in
[inconsistent_colour/colour_test.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/colour_test.rs).
The masked-plane normal calls that test too, to decide the visibility bits
of the views of a surface it measures (§ "What is written"), and reads the
statistic's expected error for two crops of a plane through
[inconsistent_colour/crop.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/crop.rs),
to fit that plane by colour under its colour reading
([masked-plane-normal.md § The colour reading](../bench/masked-plane-normal.md#the-colour-reading)).
Python calls it as `SfmrReconstruction.clear_inconsistent_colour`
([python-bindings.md § "Clearing inconsistent colour"](../../python-bindings.md#clearing-inconsistent-colour)),
and `sfm xform --clear-inconsistent-colour` runs it
([clear-inconsistent-colour-command.md](../../cli/reconstruction/xform/clear-inconsistent-colour-command.md)),
and SfM Explorer runs it as the `Clear Inconsistent Colour` edit
([clear-inconsistent-colour.md](../../gui/edits/clear-inconsistent-colour.md)).

```rust
pub const MAX_FLAGGED_SHARE_SURFACE: f32 = 0.33;
pub const MAX_FLAGGED_SHARE_FLAT: f32 = 0.5;
pub const POSITION_TOLERANCE_TEXELS: usize = 1;

pub struct ClearInconsistentColourOptions {
    pub texel_quantile: f64,            // 0.9973
    pub view_quantile: f64,             // 0.99
    pub max_flagged_share_surface: f32, // MAX_FLAGGED_SHARE_SURFACE
    pub max_flagged_share_flat: f32,    // MAX_FLAGGED_SHARE_FLAT
    pub min_null_pairs: usize,          // 100
    pub pair_max_angle_deg: f64,        // 5
    pub pair_max_scale_ratio: f64,      // 1.15
    pub sampler: SamplerChoice,         // the sampler rule, per view
    pub view_direction_term: bool,      // true
}

pub fn clear_inconsistent_colour(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    left_out_views: Option<&[bool]>,    // one flag per observation
    pool: &RegionPool,
    options: &ClearInconsistentColourOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, ClearInconsistentColourReport), ClearInconsistentColourError>;

pub fn clear_inconsistent_colour_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    left_out_views: Option<&[bool]>,    // one flag per observation
    pool: &RegionPool,
    options: &ClearInconsistentColourOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, ClearInconsistentColourReport), ClearInconsistentColourError>;

pub fn can_clear_inconsistent_colour(
    recon: &SfmrReconstruction,
) -> Result<(), ClearInconsistentColourError>;

pub enum ColourDecision { Clean, KeptWhole, Retired, NotJudged(NotJudgedReason) }

pub enum NotJudgedReason {
    ImageNotCalibrated, NoPhotograph, NoPatch, PointConstrained,
    TooFewCalibratedViews, NoTexelRead,
}

pub struct ViewDirectionTermReport {
    pub point_count: usize,
    pub coefficient_spread_stops: f32,
    pub leftover_common_stops: f32,
}

pub struct ClearInconsistentColourReport {
    pub bar: f32,
    pub min_region_texels: usize,
    pub null: NullSource,                 // NearIdenticalPairs or AllViews
    pub null_pair_count: usize,
    pub null_view_count: usize,
    pub noise_floors_levels: [[f32; 2]; 3],
    pub noise_floors_fitted: bool,
    pub view_direction_term: Option<ViewDirectionTermReport>,
    pub observations: Vec<ObservationColourDecision>,
    pub counts: ColourDecisionCounts,
    pub flat: ColourDecisionCounts,
    pub surface: ColourDecisionCounts,
    pub images: Vec<ColourDecisionCounts>,
    pub points: Vec<PointColourCounts>,
    pub reference_changes: Vec<ReferenceChange>,
    pub dropped_points: Vec<u32>,
    pub remade: RemadeBitmaps,
    pub changed: bool,
}
```

**Why it is shaped this way.**

- The two functions are the pair the colour calibration has
  ([colour-model.md](colour-model.md)): one reads the photographs through a
  photograph cache, the other takes each image's view, so a caller that
  already holds the photographs, and a test, pass them directly. Both take
  one options struct, the region pool of the call and a `&Progress`.
- `left_out_views` names the observations that take no part in what the views
  are judged against ([§ Left-out views](#left-out-views)). It is the argument
  of the same name of the calibration, one flag per observation in track
  order, and not an option for the reason given there
  ([colour-model.md § Rust API](colour-model.md#rust-api)).
- The result is a new reconstruction and a report, with the input left as it
  was. A reconstruction the step leaves unchanged comes back as the input's
  clone, with its content hash.
- `report.observations` has one entry per observation of the input, in
  track order, so a caller can show any view's decision, its read and
  flagged texel counts and its direction beside the view. The counts are
  the same decisions summed: over everything, over the views of flat points
  and of points with a measured patch surface, per image and per point.
  `ColourDecisionCounts::flagged_share_of_judged` of an image is the figure
  to look at for a photograph most of whose views differ from the others.
- **A view that is not judged is reported as not judged, with its reason,
  and never as clean.** `NotJudged` is a decision of its own and the counts
  keep it apart from `clean`. Such a view keeps its observation and its
  visibility bits.
- `view_direction_term` is an option because it changes what a view is
  compared with ([§ The view-direction term](#the-view-direction-term)). It
  applies to the points for which the colour model stores a term, so in a
  reconstruction that stores none it changes nothing. The
  report's field of the same name is `None` with it off, and with it on gives
  how many points were compared through a term, the stored spread of the
  coefficients between points, and the common leftover the views of those
  points were judged with, `κ_c √φ`. Where no point stores a term those are
  0, 0 and `κ_c`.
- `dropped_points` with the input's point count is the map from the input's
  points to the result's (`RowMap::by_removal`), which an edit that knows
  what it dropped states rather than has guessed.
- The two limits are named constants and options. The constants are chosen
  values, not measured ones, and say so; the options let a caller, and a
  test, run the step at another limit.
- Errors are an enum: an option out of its range, a colour model with no
  calibrated image, a reconstruction with no inline keypoints or unreadable
  patch frames, a wrong view count, left-out views that are not one flag per
  observation (`LeftOutViewCount`), a cancelled call, a photograph read
  that failed. No input panics.
- `can_clear_inconsistent_colour` is the check `clear_inconsistent_colour_at_views`
  makes of the reconstruction before it renders a view (a calibrated image,
  inline keypoints), so a caller that reads the photographs for the step, as the
  binding does, refuses first, with the step's own error.

```rust
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::inconsistent_colour::{
    clear_inconsistent_colour, ClearInconsistentColourOptions, ColourDecision,
};
use sfmtool_core::SfmrReconstruction;

let recon = SfmrReconstruction::load("scene.sfmr".as_ref(), &Progress::none())?;
let photographs = PhotographCache::new(PhotographCacheOptions::default());
let (out, report) = clear_inconsistent_colour(
    &recon,
    &photographs,
    None, // No view left out.
    &RegionPool::for_kernel_call(),
    &ClearInconsistentColourOptions::default(),
    &Progress::none(),
)?;
for o in report.observations.iter().filter(|o| o.decision == ColourDecision::Retired) {
    println!("point {} image {}: {:.0}% flagged", o.point, o.image, 100.0 * o.flagged_share());
}
```

## What is judged

Every view is judged that is of a calibrated image with a photograph, at a
point that stores a patch frame, is not held or ranged by a constraint, and
has at least two such views. Every other view is **not judged**:

| Reason | The view |
|---|---|
| `image_not_calibrated` | is of an image the colour model holds as not calibrated |
| `no_photograph` | is of an image with no photograph to hand, or one that is not the size its camera says |
| `no_patch` | is of a point that stores no patch frame |
| `point_constrained` | is of a point held or ranged by a constraint, whose observations the prune step also leaves ([prune-covered-observations.md](prune-covered-observations.md)) |
| `too_few_calibrated_views` | is the only view of its point in a calibrated image with a photograph, or every other such view is left out |
| `no_texel_read` | has no texel that it and another view both read |

A point at infinity with a patch is judged like any other, since the
comparison is between tiles. Where it has a measured surface, the
surface's geometry lets every included texel be read: the two geometric
rules are computed for a finite patch only.

A judged view is rendered at its stored keypoint, at the patch resolution,
through the point's measured surface where it has one and on the flat square
otherwise, and taken into the common colour space by the colour model
(`tile_in_common_colour`). A texel is **read** in a view where its tile
carries data, no photograph pixel under it is clipped (a channel at `255`;
the calibration's rule, per view), and, for a measured point, the stored surface's geometry
lets the camera see it. The visibility bits the view holds are not read. A
pixel with a channel at `0` is read
([colour-model.md § What is used](colour-model.md#what-is-used), under
"Clipping").

### Left-out views

A caller can name observations to leave out, the **left-out views**. A
left-out view is judged like any other, against the point's views that are not
left out, and takes no part in what the views are judged against:

- **The consensus.** It is in no view's consensus, nor in the median blur the
  consensus is compared at. In the region rule's order it is not one of the
  views flagged a few at a time and is not counted in the third of them, and
  the rule of a two-view point applies where two views are not left out.
- **The view-direction term.** No term is fitted to it: it is not among the
  views the gains are read against, nor among the `min_views` a point needs.
  It is compared through the term fitted to every view that is not left out.
- **The noise floors.** They are fitted to the differences of the views that
  are not left out, with the images' tile gains read from those too.
- **The null.** The near-identical pairs are chosen among all the views, and
  read, with left-out views still among them, and so are the views read in
  their place where there are too few pairs, each against the consensus of the
  views that are not left out. If the null were chosen from the views that are
  left, a caller that leaves out the views that differ most would lower the
  bar by doing so, and leave out more the next time.

What is decided for the other views is therefore what the same noise floors,
bar and minimum region decide where the reconstruction does not hold the
left-out ones. The decision for a left-out view has the same effect as for
any other: it is retired where it is flagged over the limit, and otherwise
keeps its observation. A left-out view can be its point's reference view, which
is replaced where it is flagged, and one with no flagged texel can be chosen as
the new reference, as any other view can.

The step judges by a stored test, where it judges by one at all, whichever
views are left out. The colour model does
not record which views its calibration left out, so a caller gives the
calibration and the step the same ones: the test the calibration stored is
then the one the step would read. A run that is given none, on a
reconstruction whose calibration left views out, judges by noise floors, a bar
and a minimum region that were read with those views left out, as it takes the
views into the common colour space by records fitted without them. The
`sfm xform` step and the viewer's edit leave no view out. The caller that chooses which views to leave out, a loop of
the two, is proposed in
[drafts/view-direction-term-stored.md § Part B](../../drafts/view-direction-term-stored.md#part-b-the-outer-loop).

## The statistic

Per point, over its judged views. The values are the common colour space's,
encoded with the sRGB encode to stored levels and not clamped, and
differences are taken in a level-and-chroma basis: `Y = (R+G+B)/√3`,
`C1 = (R−B)/√2`, `C2 = (R−2G+B)/√6`.

1. **Blur matching.** A view's blur is half a texel where its photograph has
   at least one pixel per texel and half a photograph pixel where it has
   fewer, `0.5 · max(1, 1/s)` texels for `s` photograph pixels per grid
   pixel, rounded to one of eight levels. A view and the others are compared
   at the larger of the view's own blur and the median blur of the others,
   each one that is sharper blurred up to it by a Gaussian over its read
   texels. Without this a far view is flagged for being soft and a close
   one for being sharp.
2. **The consensus** of a view is the per-texel, per-channel median of the
   point's other views over their read texels that are not flagged: with one
   other view that view, with two their mean. It leaves the view itself
   out, so the view's own noise is not in what it is compared with.
3. **The position-tolerant difference.** Per plane, the part of the view's
   value outside the range the consensus takes within
   `POSITION_TOLERANCE_TEXELS` of the texel (its 3 × 3 neighbourhood): zero
   inside the range, the signed distance to it outside. A displacement of up
   to one texel cannot produce it. Nothing is fitted to the tile.
4. **The expected error** of the difference, per plane `p`:

   ```
   σ_p² = f(m) · [ (n_a,p² + n_b,p² · min(1, 1/s²)) · J²  +  κ_c² · A_p  +  κ_x² · B_p ]  +  S_p
   ```

   `f(m)`, for `m` other views read at the texel, is the variance of a view
   less a median of `m` others over the variance of one view: `1 + v(m)`,
   with `v(m)` the variance of the median of `m` independent normal values
   over one's, the median of an even count being the mean of the two middle
   values. `v(m)` is 1, ½, `1 − √3/π ≈ 0.449`, 0.298, 0.287, 0.215, …,
   read by numerical integration up to `m = 32` and past it
   `(π/2 − c/m)/m`, with `c` 0.677 for an odd `m` and 2.12 for an even one.
   An even `m` has the smaller `m · v(m)`, its median being the mean of two
   values, and both approach `π/(2m)`. `f(m)` is what carries a point with
   two or three views: its differences are judged against a wider error, not
   by another rule.
   `κ_c` and `κ_x` are the spread of one view's own error, common and
   chromatic, in stops: the calibration's
   `held_out_view_spread_common_stops` and
   `held_out_view_spread_chromatic_stops`, each over `√(1 + ρ)`, with `ρ` its
   `held_out_record_variance_ratio_common` for the first and
   `held_out_record_variance_ratio_chromatic` for the second. Neither is the held-out leftover the
   calibration reports. The leftover is the spread of gains read against the
   median of a point's other views, so it holds the noise of those views,
   which `f(m)` adds; the view spread is without it
   ([colour-model.md § The spread of one view's own error](colour-model.md#the-spread-of-one-views-own-error)).
   And the gains are read through half fits and hold the errors of those
   fits' image records, `ρ` being the variance those errors add over the rest
   ([colour-model.md § The records' part of the leftover](colour-model.md#the-records-part-of-the-leftover)).
   So the noise of the other views is in `f(m)` alone, and the records'
   errors are in `S_p` alone, at the size each image's own record has. A
   calibration that did not measure the view spread has its held-out leftover
   taken in its place, and one that did not measure `ρ` has it taken as zero.
   The step's report and the text below call `κ_c` and `κ_x` the common and
   the chromatic leftover. `A_p` and `B_p` turn
   `κ_c²` and `κ_x²` into levels² of plane `p` at the consensus colour. An
   error of `e_c` stops in channel `c` moves plane `p` by
   `Σ_c u_pc a_c e_c`, with `u_p` the plane's row of the
   level-and-chroma basis and `a_c` the stored levels per stop of channel
   `c` at the consensus colour. The common leftover moves the three
   channels alike, so `A_p = (Σ_c u_pc a_c)²`. The chromatic leftover is
   the spread of each channel's error less the mean of the three,
   so the three errors sum to zero: their covariance is `(3/2) κ_x² (I −
   11ᵀ/3)`, which gives each channel the variance `κ_x²`, and
   `B_p = (3/2) (Σ_c u_pc² a_c² − (Σ_c u_pc a_c)²/3)`. On a grey, where the
   three `a_c` are equal, the chromatic leftover moves no level, so `B_p` is
   zero for the level plane and `(3/2) a²` for each chroma plane; off a grey
   the level plane takes a small part of it. `n_a` and `n_b` are two noise
   floors in stored levels, one that does not depend on the view's scale
   and one that falls as the sampler averages photograph pixels; `J²` is
   the squared slope of the encoded common colour against the stored value
   at the texel, which carries the noise through the record and the
   response. `S_p` is the record error of the difference: the colour
   records of the view's image and of the consensus views' images are
   estimated, and each is off by its standard errors for every view of the
   image. A record is an exposure offset and three channel offsets that sum
   to zero, and the calibration gives each image a standard error `σ_t` of
   its exposure offset and `σ_x` of each of its channel offsets
   ([colour-model.md § The standard errors of a record](colour-model.md#the-standard-errors-of-a-record)), so the
   record's error in the three channels has the covariance
   `Σ = σ_t² 11ᵀ + (3/2) σ_x² (I − 11ᵀ/3)`, split as the leftover is. Through
   the same slopes it moves plane `p` with the variance `uᵀ Σ u`, with
   `u_c = u_pc a_c`: `R_p(σ_t², σ_x²) = σ_t² A_p + σ_x² B_p`. So
   `S_p = R_p(σ_t² + v(m) σ̄_t², σ_x² + v(m) σ̄_x²)`, with `σ_t` and `σ_x`
   the view's image's and `σ̄_t²` and `σ̄_x²` the means of `σ_t²` and `σ_x²`
   over the images of the `m` views the consensus is taken over at the
   texel; `Σ` is linear in the two variances, so this is the mean of those
   images' covariances. An exposure error moves the three channels together,
   so on a grey all of it is in the level plane and none in the chroma
   planes, and the channel offsets' error moves no level there. The
   consensus is a median of values whose variances
   differ, and the variance of such a median turns on the density of the
   values near their centre: for many normal values of variances
   `σ_k² = N + R_k`, a part `N` the same for each and a part `R_k` of
   each one's own, it is `v(m) (mean_k σ_k⁻¹)⁻²`, which is `v(m) (N + mean_k R_k)`
   to first order in `R_k / N` and never more than that. So `v(m)` times
   the mean of the record variances is exact to first order where the
   noise is the larger part, which is where a record error is small, errs
   wide where it is not, and is exact for one or two other views, whose
   median is their mean. No term is per tile.
5. **`q`** is the sum over the three planes of the squared difference over
   its expected error. The **direction** of a view's flagged texels is read
   from the level plane: brighter, darker, or mostly chroma where their mean
   level difference is within one expected error. It is reported and
   decides nothing.

**The noise floors** are fitted once per run to the reconstruction's own
differences: per plane, a non-negative least-squares fit of each texel's
squared plain difference (no blur matching, no tolerance), less the terms
that are not fitted, on five regressors: the two floors' and three that take
up what registration error and blur add (the consensus's squared gradient,
the same over `s²`, and its squared Laplacian). The tolerant statistic then
leaves those three out. The Laplacian is read from the texel's eight
neighbours, as the sum of the four diagonal ones less the sum of the four
side ones, which is the five-point Laplacian on any quadratic but leaves out
the texel's own consensus value. That value's deviation is part of the
difference the row holds, so a Laplacian that held it would grow with that
difference on noise alone and take up part of the noise, fitting the floors
low. Each of eight rounds drops the texels whose squared
difference is over 6.635 times the round's prediction, the 0.99 quantile of
a χ² of one degree of freedom, and divides each kept squared difference by
0.9247, the mean of the squared values a unit normal takes under that bound,
so that it again estimates the prediction. Each row is scaled by one over
the prediction, so the least squares weigh it by one over the prediction
squared, which is the variance of its squared difference up to a constant
factor. A row's target, its squared difference less the terms that are
not fitted, is not clipped at zero: where those terms are near or above the
floors, a row whose noise came out low has a negative target, and raising it
to zero while keeping the high ones would fit the floors high. Only the
fitted coefficients are held non-negative. The fit reads at
most 500,000 texel rows, sampled evenly by a hash of the point, the view
and the texel. With fewer than 200 rows the floors are one stored level and
zero, and the report says they were not fitted.

**The tile gains divided out before the fit.** A view's tile is brighter or
darker as a whole than its point's other views by a gain the colour model
does not explain, partly its photograph's and partly the tile's own. Every
texel of the tile shares that gain, so it is not noise from sample to
sample; left in the differences, the fit takes it as noise and the floors
grow with it. So each view's light is divided by a gain before its
differences are taken for the fit, in
[inconsistent_colour/tile_gain.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/tile_gain.rs):

- **A view's gain** `x`, in stops, common to the three channels, is the
  median over its texels of `log2` of its linear light summed over the
  channels over the median of that light over every view of its point read
  at the texel, itself among them, at the texels at least two views read.
  The median is common to the point's views, so the gains of two views
  differ by what their light differs by, and dividing each view by its own
  gain brings them together; against each view's leave-one-out consensus,
  as the statistic reads it, every view would move toward a different
  median. The noise of a gain is `k s² / n` for the robust spread `s` of
  its `n` texels' ratios. `k`, which takes up that neighbouring texels are
  not independent, is read from the two interleaved halves of every tile
  (4 × 4 texel blocks alternating as on a chessboard): the median of
  `(x_A − x_B)² / (s² (1/n_A + 1/n_B))` over the tiles, over 0.455, the
  median of a χ² of one degree of freedom.
- **An image's trend** `t_i` is the median of its views' gains: one gain
  per photograph.
- **An image's spread** `σ_i²` is the variance of its views' own deviations
  from its trend. A view's `x − t_i` holds its own deviation and the noise
  of its gain, less the deviation of the median of the `n` views it was read
  against, which changes its variance by `b(n) σ̄²`: the median's variance
  (`v(n)` times one view's, as in `f(m)` above) less twice its covariance
  with the view (`1/n` of one view's variance for normal values), with
  `σ̄²` the pooled spread. Each spread is read by moments: the variance of the
  image's `x − t_i`, taken as the square of 1.4826 times their median
  absolute value so that glare or an occluder over a few tiles does not
  widen it, less the median over its views of the other two terms. The
  pooled `σ̄²` is read the same way over every view. An image's spread is
  then drawn toward the pooled one by the share of its estimate's sampling
  variance (`5.44 (σ̄² + c)² / n_i` for `n_i` views and `c` the median of
  the other two terms, the variance of a squared median-absolute-deviation
  spread of normal values were the image's spread the pooled one) in that
  plus the spread of the images' spreads beyond their sampling variance, so
  an image with few views takes about the pooled spread.
- **The gain divided out** of a view is `t_i + w (x − t_i)` with `w = σ_i²
  / (σ_i² + k s²/n)`: the trend, and of the view's deviation the share its
  image's spread says is the tile's own rather than the noise of its
  reading. The median's own deviation is common to the point's views and
  leaves the differences the fit reads as they are, so it takes no part in
  `w`. A view with no texel read by another view has the trend alone
  divided out. The squared slope `J²` of each texel is carried through the
  change of its encoded value.
- **The common leftover is not taken off again.** `κ_c` is the spread of a
  view's own brightness that the colour model does not explain, common to
  the three channels: what the gain divides
  out. Of it the division leaves the share `1 − w` of the tile's own
  deviation, a variance of `(1 − w)² σ_i²`, which is at most a quarter of
  the noise of the gain's reading `k s²/n`, itself the texels' own noise
  over their count. So the fit does not take `κ_c² · A_p` off a view's
  rows, which would take the same brightness spread off twice and leave
  the floors under the noise.
- **Nor is the part of the chromatic leftover and of the record error
  that moves the gain.** The gain is read from the light summed over the
  channels, so an error of `e_c` stops in channel `c` moves it by
  `Σ_c ℓ_c e_c`, `ℓ_c` the channel's share of the linear light at the
  consensus colour, and the division takes that out. What is left in each
  channel is `e_c − Σ_d ℓ_d e_d`, so plane `p` moves by `Σ_c v_pc e_c`
  with `v_pc = u_pc a_c − ℓ_c W_p` and `W_p = Σ_d u_pd a_d`. The chromatic
  leftover sums to zero over the channels in stops, not weighted by the
  light, so off a grey it moves a gain a little, as part of the tile's own
  deviation, which the gain divides out but for the share `1 − w`, left to
  the floors as that of the common leftover is; on a grey it moves none. Its term
  the fit takes off a view's rows is `(3/2) κ_x² (Σ_c v_pc² − (Σ_c
  v_pc)²/3)`, `B_p` with `v_pc` in place of `u_pc a_c`. Every view of an
  image shares its record error, which the image's trend divides out, the
  trend alone for a view that has no gain of its own, and each view of the
  consensus has its own gain divided out as well; its term is `S_p` with
  `v_pc` in place of `u_pc a_c` in `uᵀ Σ u`. The `v_pc` of a plane sum to
  zero over the channels, since the shares `ℓ_c` do, so an exposure error,
  the same in every channel, leaves nothing: the term is the channel
  offsets' part alone, `(3/2) (σ_x² + v(m) σ̄_x²) Σ_c v_pc²`. On a grey both
  terms are zero for the level plane, and the chroma planes' terms are as
  they are without the division. The trend is a median over points of other
  colours, so the shares at the view's own consensus colour stand in for
  those of the part the trend divided out.

The images' trends and spreads are read from at most 50,000 views, an
evenly thinned share of the points where there are more. Only this fit, and
the solve of a view's direction term where it is on, see the gains. The
statistic, the null, the bar and the minimum region compare the views with
no gain applied to any tile, and their expected error keeps the
`κ_c² · A_p` and `κ_x² · B_p` terms and the whole of `S_p`; the
view-direction term, where a view has one, changes the level plane's as the
next section says.

### The view-direction term

A patch does not look equally bright from every side: an uneven surface
scatters more light in some directions than in others, by an amount of its
own. With `view_direction_term` on, which is the default, a view is compared
with what its point's other views say the patch looks like **from the view's
own direction**. With it off, nothing in this section takes part.

With `d` the unit direction from the patch centre to a view's camera, in the
patch's frame (along `u`, along `v` and along the normal), the view's
brightness in stops is modelled as a level common to the point's views plus
`β · d`. The three numbers of `β` are the point's **view-direction
coefficients**. The level is not one of them: the consensus supplies it. The
solve is in
[inconsistent_colour/direction_term.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/direction_term.rs).

**What is read from the reconstruction, and what is solved again.** Calibrate
Colour Model fits a term per point and stores its coefficients, its status and
the figures `η`, `η₀`, `τ`, `k` and `min_views` the terms were fitted under
([colour-model.md § The view-direction terms](colour-model.md#the-view-direction-terms)).
The step reads the figures and the statuses. It does not read the
coefficients: they were fitted with the view being judged among the views, so
that view would be compared partly with itself. For each judged view the
step solves the point's term again from the point's other judged views, under
the stored figures.

**Which points have a term.** A point has one where

- its stored status is `fitted`; and
- at least `min_views` of its judged views (4 in a file the calibration
  writes) have a gain, as defined for the tile gains above, and their
  directions are not all one. This is the condition the calibration fits a
  term under, asked again because observations and photographs can have gone
  since.

The step asks for the stored count and for no count of its own. In a file
whose calibration gave terms from six views, only points of six views or more
are stored as `fitted`, and the step gives none of them a term once it has
fewer. Calibrating again gives terms from four.

A view is compared through a fit that leaves it out, so at four views three
gains are read for the level and the three coefficients. What they do not
determine, the prior below settles: that part of `β` stays near zero, and the
covariance `C` holds the spread `τ²` for it. The comparison then has a wider
expected error, so a view that differs at such a point is found less often
([Limits](#limits)). Every view of a point
with no term is compared as with the option off, except that the noise
floors, the bar and the minimum region are those of the whole reconstruction.

A reconstruction that stores no term has no figures
(`calibration.view_direction_term` is `null`): its calibration found too few
points to read the figures from or no dependence on the direction, it is not
calibrated, or edits have dropped the last term. The option then changes
nothing. The step derives no figures of its own.

**The fit of a view.** For view `j`, the level and `β` are fitted to the
gains `x_k` of the point's other views, by the least of

```
Σ_k ρ( (x_k − level − β·d_k)² / (η² + σ_k² + k s_k²/n_k) )  +  |β|² / τ²
```

- `k s_k²/n_k` is the noise of the gain, as the tile gains have it. `σ_k²` is
  the squared standard error of the exposure offset of the view's image,
  which the gain holds. `η²` is
  the variance a view's brightness has beside its point's level and term and
  beyond those two, and
  `τ²` the variance of each coefficient between the reconstruction's points.
  Both, and `k`, are the stored figures (below). The second term draws the
  coefficients toward zero, by the noise of the readings over the spread the
  coefficients have: a point with few views, or with views from nearly one
  direction, gets coefficients near zero. `τ²` is one value for the three
  coefficients, so the prediction does not depend on which way the patch's
  `u` axis points.
- `ρ` is Tukey's biweight at 4.685 standard deviations, past which a view has
  no weight. This cost has more than one minimum where a view differs from
  the rest, so the reweighting is run from the fit to every view, from the
  fits that leave out one view, for each view, and from the median level with
  `β = 0`.
- Each minimum found has a share of the likelihood, `exp(−cost / 2)` over
  their sum. The coefficients are the mean of the minima's by those shares,
  and the covariance `C` of their error is the mean of the minima's
  covariances, `(Σ_k w_k (d_k − d̄)(d_k − d̄)ᵀ + I/τ²)⁻¹` with `w_k` the
  weights the fit ended with, plus the covariance of the minima about their
  mean. With five views, one of them glare, leaving out the glare and leaving
  out another view can explain the five about equally well; the disagreement
  of the two then widens the expected error rather than being decided by a
  small difference of their costs.
- An outlier of a few times `η` among few views can lie close enough to the
  fit it has bent to keep weight in it. `C` therefore also holds `δ δᵀ`, with
  `δ` the largest change that leaving out one more view makes. For each view
  the fit was made from, each minimum is solved again without that view, at
  the weights it ended with for the others, and the changes of `β` are
  averaged by the shares; `δ` is the change that moves the prediction from
  the mean direction of those views to `d_j` the most. It is large where the
  prediction rests on one view and shrinks as the views that support it grow
  in number. It enters only the comparison of view `j`, not the reading of
  `η²` and `τ²` below.

This is the calibration's model of a view, with the same shrinkage. The
calibration solves the coefficients together with the image records, over
Huber weights and in three channels; here the records are held at their
stored values, a view's gain stands for its three channels, and the biweight
lets one view that differs lose all of its weight.

**The two variances** are read by the calibration, from the gains of its half
fits
([colour-model.md § The view-direction terms in the fit](colour-model.md#the-view-direction-terms-in-the-fit)),
each at the last value of the other until both settle:

- `η²` is the value at which the squared error of each view against the fit
  to its point's other views, over the variance expected of that error (`η²`,
  `σ_j²`, the noise of the view's gain and the variance of the prediction),
  has the median 0.455 of a χ² of one degree of freedom;
- `τ²` is the value at which `b² / (τ² + e²)` has that median, for the
  coefficients `b` of every point fitted with no shrinkage along the
  principal axes of its views' directions, with the variance `e²` of each
  one's error. Only the better determined half of them is read.

`η₀²` is read as `η²` is, with `β = 0`, and `φ = η²/η₀²` is the share of
the variance of a view's brightness that the term leaves. No point has a term
where fewer than twenty points have the six views the figures are read from,
where `τ²` comes out zero, or where `η²` is not below `η₀²`.

**The comparison.** Before the consensus of view `j` is taken, the light of
each other view `k` is multiplied by `2^(β·(d_j − d_k))`, which brings it to
the brightness the term predicts from `j`'s direction. Taking each view's
predicted term out of its own brightness gives the same difference; bringing
the others to `j` keeps the view's own values and slopes as they are. The
level plane is read against the median of the changed values, the two chroma
planes against the consensus as without the term. The level plane's expected
error is

```
f(m) · [ (floors) · J²  +  φ κ_c² · A_0  +  κ_x² · B_0 ]  +  S_0  +  (d_j − d̄)ᵀ C (d_j − d̄) · A_0
```

with `d̄` the mean direction of the views the consensus is taken over at the
texel. An error of `β` moves the view and the consensus by the same amount
where `d_j = d̄`, so the last term is zero there and grows with how far the
view's direction is from the others'. It is one error of the whole
difference, so `f(m)` does not multiply it.

**What the term explains is counted once.** `κ_c` is the spread of one
view's own brightness about its point's level, which holds what the term
explains, so
the level plane of a view with a term has the share `φ` of its variance
and not the whole. `η²` and `η₀²` are both read beside the record errors
`σ_k²`, so `φ κ_c²` holds none of a record's error, which `S_0` adds. Both are the
variance of one view, each error being set against the variance of its own
prediction, so `f(m)` adds the other views' noise to `φ κ_c²` once. The
chroma planes keep `κ_c` whole: they are read against
the consensus as it is. The noise floors need no change: the fit divides
each view's whole gain out, and the term is part of that gain. The bar and
the minimum region are read from the null views compared through their
terms, as the judged views are. The solved coefficients last for one run, and
the step writes no term.

The calibration's records leave the dependence on the direction to the terms,
so with the option off the views of a point that has one disagree by more
than they do under records fitted without terms.

**Measured** on 2026-12-24 on copies of the ground truths, each calibrated
with a term at its points of six views or more and at no other
([colour-model.md § The view-direction terms in the fit](colour-model.md#the-view-direction-terms-in-the-fit)
has the change to a term from four views), as bar; views flagged / kept whole /
retired; flagged texels:

| Ground truth | Option off | Option on |
|---|---|---|
| `seoul_bull_sculpture`, second | 61.79; 47 / 47 / 0; 1,845 | 61.79; 47 / 47 / 0; 1,840 |
| `seattle_backyard` | 10.13; 463 / 457 / 6; 22,592 | 11.60; 372 / 371 / 1; 13,240 |
| `kerry_park`, first | 97.27; 87 / 79 / 8; 9,799 | 102.58; 95 / 88 / 7; 9,924 |
| `dino_dog_toy` | 6.93; 1974 / 1527 / 447; 307,852 | 7.98; 1640 / 1276 / 364; 231,150 |

Comparing the views through the stored coefficients as they are, with the
view being judged among those they were fitted to, flags fewer: 1518 views
and 209,097 texels on `dino_dog_toy`, 371 and 13,085 on `seattle_backyard`,
94 and 9,844 on `kerry_park` and 46 and 1,828 on `seoul_bull_sculpture`, at
a bar within 0.2 of the one above. A view that differs pulls coefficients it
was fitted with toward itself, which makes its difference smaller.

`q` is not χ² distributed and the step does not assume it is: every bar is a
quantile of the reconstruction's own null, so the expected error only has
to rank texels correctly within a reconstruction.

## The region rule

1. **The null: near-identical pairs.** Two views of one point whose viewing
   directions are within `pair_max_angle_deg` and whose scales are within
   `pair_max_scale_ratio` see an occluder, a highlight or sheen alike, so
   those cancel in their difference, and what is left is what two
   photographs differ by when they show the same thing. Each view is paired
   with the view nearest it in direction among those within the scale
   ratio, a pair that is each other's nearest once, and the statistic is
   read for the first view of the pair exactly as for a view with one other
   view. A pair read on fewer than 100 of 576 texels is left out.
2. **The bar** on `q` is the `texel_quantile` quantile of `q` over the null
   views' read texels.
3. **The minimum region** is one texel more than the `view_quantile`
   quantile, over the null views, of the largest 4-connected region of
   texels over the bar: at 0.99, one null view in a hundred has a region
   that large.
4. **Flagged texels** of a view are those in 4-connected regions of at
   least the minimum region among its read texels with `q` over the bar.
   `q` is unsigned, so either direction is flagged.
5. **Order.** Views are flagged a few at a time, the strongest first (by the
   sum of `min(q, 50)` over the new region, with every view at least half as
   strong, and never more than a third of the point's views at once), and
   the consensus is rebuilt without the flagged texels before the rest are
   read. Then every view is read twice more against the consensus of the
   texels that are not flagged, and a view's flags are those of the last
   reading alone. With few views this keeps one view's difference from being
   charged to the others.
6. **Two-view points.** With two views nothing says which one differs.
   Every texel the rule flags in either view is flagged in the view that is
   not the point's reference view, and in that one alone, which leaves the
   stored bitmap whole. Where neither of the two judged views is the
   point's reference view, each keeps the flags the rule gives it.
7. **Fewer than `min_null_pairs` null views from pairs.** The bar and the
   minimum region are then the same quantiles over every view read against
   the consensus of all its point's other views. Those are higher, since
   that population holds what the step looks for, so the step flags less.
   The report's `null` says which was used.

The texel quantile 0.9973 is the masked-plane normal's
`AGREEMENT_QUANTILE`, and the view quantile 0.99 is a chosen value. A lower
texel quantile gives a lower bar and a larger minimum region and finds
whole-tile differences only; 0.9973 also finds small strong regions, which
is what a partial occluder is. The pair limits, 5° and 15%, are chosen
values.

Where a reconstruction has more than 50,000 judged views, the null is read
from an evenly thinned share of its points.

**The stored test.** A calibration of the colour model reads the noise
floors, the bar and the minimum region with this step's function at its
default options, from the reconstruction it calibrated, and stores them in
the model ([colour-model.md § The colour test of a
calibration](colour-model.md#the-colour-test-of-a-calibration)). Where the
reconstruction's model stores a test read at the settings the step runs at
(`texel_quantile`, `view_quantile`, `min_null_pairs`, the pair limits,
the sampler and whether views are compared through terms) and at its patch
resolution, the step judges by it and reads none: the report's bar, minimum region,
null, counts and floors are the stored ones, and `progress` receives no
`read noise floors` or `read null views`. Otherwise it reads the test as
above. `view_direction_term` of a stored test is `true` only where the option
was on and the reconstruction stored a term, and a run compares its views
through terms under the same two conditions. So where no point stores a term, a
test read with no term serves a run with the option on or off, and where an
edit has dropped the last term, a test read through terms serves neither. The
stored test is that of the reconstruction as it was calibrated;
the step's retirements do not change it, since the bar is a far quantile
over every point's views.

## What is written

**Keep or retire.** A view's **flagged share** is its flagged texels over
its read texels.

| Flagged share | Decision |
|---|---|
| 0 | `clean` |
| over 0, at most the limit of its point | `kept_whole`: it keeps its observation |
| over the limit of its point | `retired`: its observation is removed |

The limit is `max_flagged_share_surface` (0.33) for a view of a point with a
measured patch surface and `max_flagged_share_flat` (0.5) for a view of a
flat point. Both limits are chosen values. The flagged share has no gap to
read a limit from on any capture measured. 0.33 is the maintainer's choice
from views judged by eye. A flat point is an intermediate state on the way
to a surface, and its flat render disagrees for reasons a later surface
explains, so it is judged more leniently, at 0.5.

**A point left with fewer than two observations is dropped**, and the
points that lost an observation have their stored errors measured again
from the observations they keep.

**The step writes no visibility bit.** Every view it keeps, flagged or
not, judged or not, holds the bits it held before, on a measured point and
on a flat one. A point's visibility bits are its patch surface's mask, and
the masked-plane normal writes them. For a view of a calibrated image it
decides them by this step's test, where its reconstruction's colour model
stores it or it is given the photograph of every image a point observes: it
judges by the same noise floors, bar and minimum region as this step at its
default options, those the model stores or those it reads from the
reconstruction it runs on, renders the views of the surface it measured as this step renders
the views of a measured point, and clears a view's bit where the rule flags
the texel, in place of its cell-shift rule
([masked-plane-normal.md § The colour rule](../bench/masked-plane-normal.md#the-colour-rule)).
With one writer, a bit the masked-plane normal cleared is not set again by
this step, and a masked-plane normal run after this step does not undo what
it decided. The two tests find different texels: on a file of measured
surfaces the colour test flags 2% of the texels the cell-shift test had
cleared
([clear-inconsistent-colour-measurements.md § The cell-shift test's
bits](clear-inconsistent-colour-measurements.md#the-cell-shift-tests-bits)).

The two steps do not make the same decisions with the test. This step
judges every view of a point, its reference view included, retires a view
flagged over a limit and chooses another reference view for a point whose
reference is flagged, and it leaves a point held or ranged by a constraint
alone. The masked-plane normal retires nothing. Under its colour reading, a
setting that is off by default, a view it finds flagged over the same limit
it leaves out of its fit, with the bits the surface's geometry gives it, so
that this step finds the view as the geometry left it and decides whether
to retire it; with the reading off it clears such a view's flagged texels
as any other's. It leaves the bits of the stored
bitmap's reference view, and of the view its cells are cut from, to the
surface's geometry, and judges the views of a held or ranged point like any
other's, since clearing a bit removes no observation.

**The reference view.** Where a point's reference view has a flagged texel,
whatever its share, the step looks for a better reference: the
reference-view rule ([reference-view.md](../patch/reference-view.md),
`ReferenceViewOptions::default()`) chooses among the point's judged views
that keep their observation and have no flagged texel, rendered through the
stored surface and bits. Where every judged view left has a flagged texel,
the least flagged is the reference. Where every judged view was retired,
the rule chooses among the views that were not judged. The report's
`reference_changes` lists each such point with the outcome.

**Bitmaps and readings.** The stored bitmap, the colour and the observation
readings of each point whose reference changed are rendered and read
again, from its new reference view through its surface and its bits, by
the pass a commit of measured surfaces uses
([patch-surface.md § The stored bitmap](patch-surface.md#the-stored-bitmap)).
That pass needs every image's photograph. Where one is missing, the bitmap
column is dropped, the reference observations kept, and those points'
readings cleared to nothing measured, as dropping patch surfaces without
photographs does. `report.remade` says which happened.

**Running it again.** On a reconstruction where the first run retired no
view, a second run reads the same views, derives the same bars and makes
the same decisions, and changes nothing. Where the first run retired views,
the second reads a population without them: its consensus is of fewer
views, and where it reads its own bars (no test stored, or other settings)
those are lower too, so it flags, and can retire, more; where it judges by
the stored test the bars are the first run's
([clear-inconsistent-colour-measurements.md § A second
run](clear-inconsistent-colour-measurements.md#a-second-run)). The step is
meant to run once between two calibrations of the colour model.

The step does not record in the reconstruction that it ran. A file's
`applied_to.visibility_bits` flag is `false` in every format version that
exists
([image-photometric-model.md](../../drafts/image-photometric-model.md#stage-2-masking-and-judging-through-the-colour-model)).

## Implementation notes

- **Four passes over the points, each rendering again.** The images'
  trends and spreads of the tile gains are read before the noise floors are
  fitted, the noise floors before the null is read, and the bars before any
  view is judged, so each needs every point's tiles (the first, at most
  50,000 views' of them). The tiles are not held between passes: a judged
  view's tile, its slopes and its masks are about 9 KB, and holding them
  would cost that for every view of the reconstruction at once. Each pass
  renders a point, uses it and drops it, and the photograph reads go
  through the region pool. A reconstruction with fewer near-identical pairs
  than `min_null_pairs` is rendered a fifth time, for the null over all
  views.
- **The test has one implementation.** `ColourTest::read` fits the noise
  floors and reads the null, the bar and the minimum region; the step calls
  it, or takes the stored test (`ColourTest::stored_in`), and then judges
  every point; a calibration calls it to store the test
  (`read_colour_test_to_store`); and the masked-plane normal reaches it
  through `EditedReconstruction::base_colour_test`, which takes the stored
  test (`ColourTest::of_stored`) or reads it once for a base at
  `ClearInconsistentColourOptions::default()`, and then only from views
  that hold, at its camera's size, the photograph of every image a point
  observes. One view is
  read by one function for both, and the rule of a two-view point is part
  of the rule both call (`flag_views`), so the two cannot differ in the
  statistic, the position tolerance or the rule. The masked-plane normal's
  fit reads two crops of a plane with the same pieces: `ColourTest::crop`
  takes a crop into the common colour space as `read_view` takes a tile,
  and `ColourTest::pair` gives the expected variance of one against the
  other from the functions `compare` reads a view against one other view
  with (`expected_variance_at`, `noise_variance`, `blur_to`, `view_blur`,
  `to_planes`, `outside_range`).
- **The geometric rules have one implementation.** `surface_seen_texels`
  in
  [patch_surface/seen.rs](../../../crates/sfmtool-core/src/reconstruction/data/patch_surface/seen.rs)
  is what the masked-plane normal writes rules 1 and 2 with and what this
  step decides which texels of a view it reads with, so the two cannot
  disagree on a view's geometric coverage. The step places each texel at
  its centre on the frame's square raised by its decoded height, where the
  masked-plane normal places it at the unquantised height it then encodes;
  the two differ by the height code's rounding.
- **Medians and quantiles** are `sfmtool_core::numeric`'s: the consensus is
  `leave_one_out_medians`, and the bar and the minimum region are
  `quantile`, whose arithmetic is numpy's.

## Determinism and precision

The statistic is computed in `f32`: its inputs are 8-bit stored values, and
`q` is compared with a bar read from the same arithmetic. The noise-floor
fit accumulates its normal equations in `f64`, since they sum up to 500,000
rows of fourth powers of level differences. The view-direction term is
fitted in `f64`, since its centred sums subtract nearly equal numbers where
a point's views lie close together. Points are processed in
parallel and their results collected in point order, and the texel sample
of the fit is chosen by a hash, not by a thread's random state, so a run's
report and result are the same for every thread count.

## Limits

- **A surface that is not diffuse anywhere** has views that do not agree,
  and the step is right about them; retiring them can remove the only views
  of a surface. The limits bound it.
- **A photograph most of whose views are under one highlight** takes the
  highlight into its colour record, and its views read as consistent.
  The per-image flagged share in the report is the check.
- **The bar rises with bad observations.** A wrong or mislocalized view
  differs from its near-identical neighbour, and the null takes that as
  noise, so the step flags less. This is why it runs after the position
  bars.
- **One photograph can set the bar,** which is a far-tail quantile pooled
  over every pair's texels.
- **A highlight seen from several neighbouring directions** can look like a
  trend with the direction. With the view-direction term on, the term takes
  up part of it, and those views are flagged less.
- **A view that differs can move the terms of the point's other views.** On
  synthetic points of 4 to 14 views spread over a cone of 65° (coefficients
  drawn at a spread of 0.4 stops, views off by a leftover of 0.08), one view
  0.5 stops off moves the prediction of another view by more than the
  expected error of its comparison in 12% of the other views at six views, 9%
  at seven, 7% at eight, 3% at ten and 1% at fourteen, and in 4% at four views
  and 13% at five. At six views and more it moves it at worst by about
  4.5 expected errors. The other views are still flagged less often than with
  the option off, 0.9% against 2.3% at six views, because the expected error
  is wider where the views are few. It is wider for the view that differs
  too, which is flagged in 15% of the points of four views, 21% of those of
  five, 37% of those of six and 85% of those of ten. With two views 0.5
  stops off, the other views are flagged more often with the option on than
  off where a point has six to nine views: 3.4% against 2.3% at six and 1.8%
  against 1.6% at nine; points of four and five views were not measured with
  two. The step solves each term once, with the other views it goes on to flag
  still among them; removing those views and running the step again on the result removes their
  effect on the solves, and calibrating again removes their effect on the
  stored figures.
- **A view has a part in its own prediction where the views read different
  texels.** The prediction leaves the view's gain out, but the other views'
  gains are read against a median per texel that includes the view: on
  synthetic points whose views each read a random strip of the patch, a
  highlight of 1.3 stops moved its own view's prediction by a median of 0.05
  expected errors, by 0.4 at the 90th percentile and by 2.3 at worst.
- **A thin occluder** narrower than the minimum region is not found.
- **A view below half a photograph pixel per texel** is flagged more often
  than the rest: blur from the scale alone does not cover it.
