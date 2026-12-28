# The colour residual

A reconstruction's colour model predicts how bright each photograph shows a
piece of surface: how much brighter the photograph is than the others, how its
camera darkens toward the corners, and how the surface's own brightness changes
with the direction it is seen from. The colour residual says how far one view of
a point is from that prediction. It is a number of stops per colour channel,
positive where the view is brighter than predicted, with a statement of how
large a residual is to be expected of a view the model describes. A person reads
it to find out whether one photograph's view of a point is unlike the point's
other views, and by how much.

It is a reading and judges nothing. Clearing inconsistent colour
([clear-inconsistent-colour.md](clear-inconsistent-colour.md)) is the step that
decides whether a view is kept, by another quantity: it compares a view with
the point's *other* views, texel by texel, through a view-direction term solved
again without the view, and flags texels. The colour residual is one number per
channel for the whole tile, against the model as it was fitted, with the view
among those the point's level is taken over. There is one definition of it, and
every caller uses it.

## Rust API

The functions are in
[inconsistent_colour/colour_residual.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/colour_residual.rs),
public in `sfmtool_core::reconstruction::inconsistent_colour`, and bound as
`SfmrReconstruction.colour_residuals`
([python-bindings.md § Colour residuals](../../python-bindings.md#colour-residuals)).

```rust
pub fn colour_residuals(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    points: Option<&[u32]>,             // None: every point
    pool: &RegionPool,
    progress: &Progress<'_>,
) -> Result<Vec<ObservationColourResidual>, ColourResidualError>;

pub fn colour_residuals_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    points: Option<&[u32]>,
    pool: &RegionPool,
    progress: &Progress<'_>,
) -> Result<Vec<ObservationColourResidual>, ColourResidualError>;

pub fn can_read_colour_residuals(
    recon: &SfmrReconstruction,
    points: Option<&[u32]>,
) -> Result<(), ColourResidualError>;

pub struct ObservationColourResidual {
    pub observation: u32,
    pub point: u32,
    pub image: u32,
    pub residual: Result<ColourResidual, NoColourResidualReason>,
}

pub struct ColourResidual {
    pub stops_rgb: [f32; 3],            // r_jc
    pub level_stops: f32,
    pub chroma_stops: f32,
    pub level_uncertainty_stops: f32,
    pub chroma_uncertainty_stops: f32,
    pub read_texels: u32,
    pub view_count: u32,                // the views the level was taken over
}

pub enum NoColourResidualReason {
    ImageNotCalibrated, NoPhotograph, NoPatch, TooFewCalibratedViews, NoTexelRead,
}

impl ColourResidualReader {
    pub fn new(recon: &SfmrReconstruction) -> Result<Self, ColourResidualError>;
    pub fn resolution(&self) -> usize;
    pub fn read(
        &self,
        patch: &OrientedPatch,
        surface: Option<&PatchSurfaceHeights>,
        term: Option<[f32; 3]>,
        views: &[ColourResidualView<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<Vec<Result<ColourResidual, NoColourResidualReason>>, ColourResidualError>;
}

pub struct ColourResidualView<'a> {
    pub image: u32,
    pub view: Option<ProjectedImage<'a>>,
    pub keypoint: Option<[f64; 2]>,
    pub is_in: bool,
}
```

**Why it is shaped this way.**

- **Two functions read a reconstruction**, as clearing inconsistent colour has
  two: one reads the photographs through a photograph cache, only those of the
  calibrated images the points observe, and the other takes each image's view.
- **The points are named**, because the photographs of one point's views are
  far fewer than the reconstruction's. The entries are in the order the points
  are given, each point's in track order; with `None`, entry `i` is observation
  `i`, so a caller joins them to the observation columns by position.
- **One struct per observation, with a `Result` in it**, as
  `ObservationColourDecision` is one struct per observation of the colour test.
  Every figure of a residual exists or none does, and the type says so; the
  binding turns the list into columns.
- **`ColourResidualReader` reads one point from its parts**: the patch frame,
  the surface, the term and the views with their keypoints. A caller that edits
  a track has these and no reconstruction that holds them. The reader keeps
  what comes from the reconstruction as a whole, so such a caller makes it once
  and reads the track after every change. The two functions call it for each
  point, so both give the same number for the same views.
- **`is_in`** is for a track being edited, in which a view can be shown without
  being part of the track: the medians and the level are taken over the `in`
  views, and an `out` view is compared with those and changes none of them.
- **There is no options struct**: there is nothing to choose. The tiles are at
  the reconstruction's patch resolution and rendered with the sampler rule the
  calibration and the colour test default to.
- **`can_read_colour_residuals`** is the check both functions make before
  reading a photograph, for a caller that decodes the photographs itself.

```rust
let photographs = PhotographCache::new(Default::default());
let pool = RegionPool::for_kernel_call();
for o in colour_residuals(&recon, &photographs, Some(&[7]), &pool, &Progress::none())? {
    match o.residual {
        Ok(r) => println!(
            "image {}: {:+.2} ± {:.2} stops over {} views",
            o.image, r.level_stops, r.level_uncertainty_stops, r.view_count,
        ),
        Err(reason) => println!("image {}: {}", o.image, reason.name()),
    }
}
```

**Errors.** A colour model with no calibrated image (`NotCalibrated`), no inline
keypoints (`NoInlineKeypoints`), a point past the reconstruction's
(`PointOutOfRange`), a list of views that is not one per image (`ViewCount`), a
surface at another resolution than the reader's (`SurfaceResolution`), patch
frames that do not fit the points (`PatchFrames`), a cancelled call
(`Cancelled`), a photograph read that failed (`Photograph`) and an image's
record that cannot be applied (`Model`) are the variants of
`ColourResidualError`. A photograph that is not to hand is not an error: its
view has a reason in place of a residual.

## The definition

For one point, over its views `j` and per channel `c`:

```
x_jc = median over texels t of  log2( L_jc(t) / M_c(t) )
s_c  = median over views j of   ( x_jc − b · d_j )
r_jc = x_jc − b · d_j − s_c                               stops
```

- `L_jc(t)` is the view's light at texel `t` in the common colour space
  ([colour-model.md](colour-model.md)), read at the view's stored keypoint.
- `M_c(t)` is the median of that light over the point's `in` views that read
  the texel, view `j` among them where it is `in`.
- `b` is the point's stored view-direction term and `d_j` the unit direction
  from the patch to the camera, along the axes of the patch's frame, with the
  patch slid onto the view's keypoint
  ([colour-model.md § The view-direction terms](colour-model.md#the-view-direction-terms)).
  `b` is zero where the point has no term.
- `s_c` is the point's level, over its `in` views that read a texel. The file
  does not store it.

`r_jc` is what the view shows less what the stored model predicts for it. The
model is the one fitted on all the views, and the view is not taken out of the
median or the level: there is no leave-one-out and no other rule for a view far
from the rest. The residual is split as the calibration's leftover is:

- **level**, the mean of `r_jc` over the three channels;
- **chroma**, the root mean square over the channels of `r_jc` less the level.

**The texels** a view is compared on are those where all of these hold. They
are the same for the three channels.

- The view **reads** the texel as the colour test does
  ([clear-inconsistent-colour.md § What is judged](clear-inconsistent-colour.md#what-is-judged)):
  the tile carries data there, no pixel the sample is made from is clipped in
  this photograph, and, for a point with a measured surface, the surface's
  geometry lets the camera see the texel. The stored visibility bits are not
  read. At the edge of a photograph a texel whose sample falls outside is not
  read.
- Its light is above zero in every channel, since zero has no logarithm. The
  calibration and the colour test, which take no logarithm of a single channel's
  light, read a texel with a channel at zero.
- At least two `in` views read the texel. A texel only one view reads has no
  median to be compared with and is not used.

**A view has no residual** where, in the order they are looked for,

| Reason | |
|---|---|
| `no_patch` | its point stores no patch frame |
| `image_not_calibrated` | its image is not calibrated in the colour model |
| `no_photograph` | its image's photograph is not to hand, or is not the size its camera says |
| `too_few_calibrated_views` | its point has fewer than two `in` views in calibrated images with photographs |
| `no_texel_read` | no texel meets the conditions above |

A point at infinity has residuals and no term. So does a point held or ranged by
a constraint, with its term: the colour test does not judge such a point because
it must not lose observations, and nothing is removed here.

## The stated uncertainty

Beside each residual is the size expected of it:

```
level   √( η² + σ_t² + k s²/n )
chroma  √( κ_x² + σ_x² )
```

- `σ_t` and `σ_x` are the standard errors of the image's exposure offset and of
  its channel offsets, `0` where one is not known.
- `k s²/n` is the noise of the reading: `n` the texels, `s` the robust spread
  (1.4826 times the median absolute deviation) over them of the ratio of the
  view's light, summed over the channels, to the median of the `in` views', and
  `k` the calibration record's `gain_noise_factor`.
- `η` is what the terms leave of a view's gain, the record's `leftover_stops`;
  for a point with no term, `leftover_without_term_stops`.
- `κ_x` is the chromatic spread the colour test uses
  ([clear-inconsistent-colour.md § The statistic](clear-inconsistent-colour.md#the-statistic)):
  the record's chromatic view spread over `√(1 + ρ)`, `ρ` its chromatic record
  variance ratio. The division takes out the part that is the image records'
  own errors, which `σ_x` adds at the size this image's has. A record without
  the view spread gives its held-out leftover in its place.

Where no point of the reconstruction has a term, there is no `η` and no `k`.
The common view spread, over `√(1 + ρ)` with the common ratio, then stands in
place of the first and third terms: it was measured on the gains as they are
read, so it holds the noise of the readings.

**How to read it.**

- **At few views a residual is smaller than the same error gives at many.** The
  figures are read from views the fit did not see, and the residual is of a
  view the fit did see: a view pulls the level and the term of its own point
  toward itself. With two views, a view that is `e` stops too bright has a
  residual of `e / 2` and the other of `−e / 2`; with five, the whole of `e`,
  when the others agree. `view_count` is given beside the residual for this
  reason.
- **The level's uncertainty is approximate.** `η` and `k` were read from a
  view's light summed over the channels, which for a coloured patch is not
  exactly the mean of three channels' readings.
- **The chroma is a magnitude**, never negative, and is compared with its
  uncertainty as one.
- **The chroma takes in part of the views' differences in level.** The level is
  a median per channel. Where a point's views differ more in level than in
  chroma, the median in each channel lies at or near the same view, and that
  view's own chroma is then in the residual of every other. With errors of the
  stated size drawn for five views, the root mean square of the chroma over its
  uncertainty is 0.93 where the views do not differ in level, 1.09 where they
  differ 3.6 times as much in level as in chroma, and `√(8/5) = 1.26` in the
  limit.
- **The chroma's uncertainty has no term for the noise of the reading.** In a
  channel that holds next to no light, one step of the stored 8-bit value is a
  large part of a stop, and the chroma of such a patch can be far over its
  uncertainty where nothing is wrong with the view.

**On photographs**, the four ground truths of `test-data`, each calibrated with
its default options and every observation read (stops; the last two columns are
the residual over its uncertainty):

| | level, median / 90% | chroma, median / 90% | level uncertainty, median | chroma uncertainty, median | level over its own, median / 90% | chroma over its own, median / 90% |
|---|---|---|---|---|---|---|
| `seoul_bull_sculpture` `_v02`, 1220 views | 0.019 / 0.075 | 0.020 / 0.063 | 0.044 | 0.043 | 0.42 / 1.60 | 0.48 / 1.48 |
| `dino_dog_toy` `_v01`, 23432 views | 0.048 / 0.160 | 0.046 / 0.142 | 0.069 | 0.056 | 0.69 / 2.30 | 0.81 / 2.51 |
| `seattle_backyard` `_v01`, 2377 views | 0.024 / 0.086 | 0.023 / 0.076 | 0.024 | 0.036 | 1.01 / 3.20 | 0.63 / 2.10 |
| `kerry_park` `_v02`, 3602 views | 0.057 / 0.224 | 0.026 / 0.088 | 0.101 | 0.041 | 0.55 / 2.18 | 0.63 / 2.11 |

A normal error of the stated size has a median of 0.67 and a 90% quantile of
1.64 in the level's column, before a view's pull on its own point. The
uncertainty is a robust spread, so views with glare, an occluder or a poor
keypoint lie past it: 5% to 24% of the levels are over twice their uncertainty.

## Implementation notes

- **A view is read by the colour test's own code.** `read_view` renders the
  tile, leaves out clipped pixels and takes it into the common colour space,
  and `surface_seen_by` gives the texels a measured surface shows the camera.
  The gains are `read_light_gains`, the reading the noise-floor fit and the
  figures of the terms take of a tile, called once per channel and once for the
  light summed over the channels, which gives `s` and `n`. Its `member`
  argument is what makes a view `out`.
- **The direction is the one `read_view` gives**, which is
  `view_direction_in_patch_frame`'s: from the centre of the patch slid onto the
  keypoint, along the patch's axes. It is taken from the tile's own patch
  frame, so the keypoint is applied once per view.
- **A residual is `f32`.** A view's light comes from 8-bit samples and the
  stated uncertainty is a few hundredths of a stop or more, while an `f32`
  holds a value of a few stops to under a millionth of one. There is no sum
  over a population: every reduction is a median or a sum over three channels.
- **The points are read in parallel** and collected in order. No value depends
  on another point, so the result is the same on any number of threads. The
  phase `read colour residuals` counts points and checks for a cancel at each.

## Testing

[colour_residual/tests.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/colour_residual/tests.rs)
checks values worked out by hand on photographs of one grey each, where the
definition gives them exactly: a view a stop brighter among two, four and five
views, records whose channels differ, a term, an `out` view, clipped pixels, a
measured surface and a point at infinity. It checks each reason and each error,
that one thread and four give the same residuals, that views off by errors of the
stated size have residuals of about that size, and that at least 19 in 20 of
those of the calibrated demo scene are within their uncertainty. On
`seoul_bull_sculpture`'s photographs, read through a photograph cache, it
compares the residuals and their uncertainties with a second implementation of
the definition written in the test, which takes each view's tile from the same
`read_view`.
[test_colour_residuals_rust_bindings.py](../../../tests/rust_bindings/reconstruction/test_colour_residuals_rust_bindings.py)
checks the binding.

## Non-goals

- Judging a view. Nothing is flagged and no limit is set on a residual;
  clearing inconsistent colour decides what is retired.
- Storing the residuals. They are out of date after an edit of a keypoint, an
  observation or a normal, and are read again when asked for.
- Showing them. SfM Explorer shows those of one track, in Track View
  ([gui/track-view.md § The observation table](../../gui/track-view.md#the-observation-table));
  showing those of a whole reconstruction is proposed in
  [drafts/colour-model-view.md](../../drafts/colour-model-view.md).
