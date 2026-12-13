# The colour model and its calibration

The photographs of a reconstruction are taken at different exposures and
white balances, and through lenses that darken toward the corners, so the
same piece of surface has different pixel values in different photographs.
The colour model is a small set of numbers that describes those differences:
for each photograph how much brighter it is than the others, overall and in
each colour channel, and for each camera how its lens darkens with distance
from the image centre. Dividing a photograph's pixel values by what the
model says maps them into one colour space common to all the photographs, in
which a surface that looks the same from every direction has the same value
in every photograph that sees it. The calibration fits the model from the
reconstruction itself: it compares the views of each tracked point with one
another and finds the per-photograph and per-camera numbers that make them
agree.

This spec covers the model, the function that applies it, and the
calibration, all in `sfmtool-core`. Nothing reads the model: every score
and mask is computed on tiles as rendered, the `.sfmr` file does not store
the model, and no binding, command or viewer edit runs the calibration.
Those parts, and readings computed through the model, are proposed in
[drafts/image-photometric-model.md](../../drafts/image-photometric-model.md),
whose measurements chose the model's terms.

## Rust API

The model, its application and the calibration live in
[colour_model.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model.rs)
and
[colour_model/](../../../crates/sfmtool-core/src/reconstruction/colour_model),
as `sfmtool_core::reconstruction::colour_model`. Two functions a caller of
them needs are beside the tile render, in
[reference_view/tile.rs](../../../crates/sfmtool-core/src/patch/reference_view/tile.rs),
and the median the calibration reads most is in
[numeric.rs](../../../crates/sfmtool-core/src/numeric.rs). None of it is
bound in Python.

```rust
// sfmtool_core::reconstruction::colour_model

pub const CHANNEL_OFFSET_SUM_TOLERANCE: f32 = 1e-4;
pub const COVERED_RADIUS_QUANTILE: f64 = 0.99;

pub struct ImageColourRecord {
    pub exposure_offset: f32,      // Δt, stops
    pub channel_offsets: [f32; 3], // c_R, c_G, c_B, stops, summing to 0
    pub calibrated: bool,
}
impl ImageColourRecord {
    pub const IDENTITY: Self;
    pub fn log2_gains(&self) -> [f32; 3];
}

pub struct CameraVignetting {
    pub coefficients_rgb: [[f32; 3]; 3], // [channel][α_1, α_2, α_3]
    pub covered_radius: f32,             // R: the curve is held past it
}
impl CameraVignetting {
    pub fn log2_gains(&self, radius: f32) -> [f32; 3];
    pub fn is_zero(&self) -> bool;
}

pub enum ColourModelError {
    NonFinite { what: String },
    ChannelOffsetSum { image: usize, sum: f32 },
    ConnectedSets { sets: usize, images: usize },
    ImageOutOfRange { image: usize, images: usize },
    CameraOutOfRange { camera: usize, cameras: usize },
    CoveredRadius { camera: usize, radius: f32 },
    ImageSize { width: u32, height: u32 },
    SamplePositions { positions: usize, samples: usize },
    TileShape { shape: [usize; 3], valid: usize },
}

pub struct ColourModel { /* one record per image, one vignetting per camera */ }
impl ColourModel {
    pub fn identity(image_count: usize, camera_count: usize) -> Self;
    pub fn new(
        images: Vec<ImageColourRecord>,
        vignetting: Vec<CameraVignetting>,
    ) -> Result<Self, ColourModelError>;
    pub fn images(&self) -> &[ImageColourRecord];
    pub fn vignetting(&self) -> &[CameraVignetting];
    pub fn is_identity(&self) -> bool;
    pub fn recentre(&mut self, image_connected_sets: &[u32]) -> Result<(), ColourModelError>;
    pub fn recentring_residual(&self, image_connected_sets: &[u32]) -> Result<f32, ColourModelError>;
    pub fn photograph_record(
        &self,
        image: usize,
        camera: usize,
        width: u32,
        height: u32,
    ) -> Result<PhotographColourRecord, ColourModelError>;
}

/// One photograph's record: its image's offsets and its camera's vignetting.
pub struct PhotographColourRecord { /* … */ }
impl PhotographColourRecord {
    pub fn normalised_radius(&self, position: [f32; 2]) -> f32;
    pub fn log2_gains(&self, position: [f32; 2]) -> [f32; 3];
    pub fn correction_factors(&self, position: [f32; 2]) -> [f32; 3];
    pub fn to_common_linear(&self, stored_rgb: [u8; 3], position: [f32; 2]) -> [f32; 3];
}

pub fn srgb_decode(stored: u8) -> f32;
pub fn srgb_encode(linear: f32) -> f32;

pub struct CommonColourTile {
    pub linear_rgb: Array3<f32>, // (R, R, 3)
    pub valid: Vec<bool>,
}
impl CommonColourTile {
    pub fn encoded_rgb(&self) -> Array3<f32>;
}
pub fn tile_in_common_colour(
    tile: &ViewTile,
    positions: &[Option<[f32; 2]>],
    record: &PhotographColourRecord,
) -> Result<CommonColourTile, ColourModelError>;

pub struct ColourCalibrationOptions {
    pub min_observations: usize, // 3
    pub min_texels: usize,       // 20
    pub trim_share: f32,         // 0.8
    pub max_rounds: usize,       // 6
    pub tolerance_stops: f32,    // 0.003
    pub sampler: SamplerChoice,  // per view
}

pub enum ColourCalibrationState { NotCalibrated, Calibrated }
impl ColourCalibrationState {
    pub fn name(self) -> &'static str; // "not_calibrated" or "calibrated"
}

pub struct ColourCalibration {
    pub model: ColourModel,
    pub state: ColourCalibrationState,
    pub image_connected_sets: Vec<u32>,
    pub image_observation_counts: Vec<u32>,
    pub point_count: usize,
    pub observation_count: usize,
    pub common_texel_count: u64,
    pub clipped_texel_count: u64,
    pub held_out_leftover_stops_rgb: [f32; 3],
    pub held_out_leftover_common_stops: f32,
    pub held_out_leftover_chromatic_stops: f32,
    pub uncorrected_spread_stops_rgb: [f32; 3],
    pub image_record_standard_errors_stops_rgb: Vec<[f32; 3]>,
    pub rounds: usize,
    pub options: ColourCalibrationOptions,
}

pub enum ColourCalibrationError {
    Cancelled,
    Photograph(PhotographReadError),
    Options(String),
    NoInlineKeypoints,
    PatchFrames(String),
    ViewCount { views: usize, images: usize },
}

pub fn calibrate_colour_model(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError>;

pub fn calibrate_colour_model_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError>;

// sfmtool_core::patch::reference_view

pub fn view_tile_sample_positions(
    patch: &OrientedPatch,
    surface: Option<&PatchSurfaceHeights>,
    view: &ProjectedImage<'_>,
    keypoint: Option<[f64; 2]>,
    resolution: usize,
) -> Vec<Option<[f32; 2]>>;

pub fn source_clipped_samples(
    source: &TiledPhotograph,
    positions: &[Option<[f32; 2]>],
    jacobian: Option<[[f64; 2]; 2]>,
    progress: &Progress<'_>,
) -> Result<Vec<bool>, PhotographReadError>;

// sfmtool_core::numeric

pub fn leave_one_out_medians(values: &[f64], order: &mut Vec<usize>, out: &mut [f64]);
```

Why it is shaped this way:

- **`ColourModel` holds parameters only, with private fields.** Every value
  has finite parameters and channel offsets that sum to zero, because `new`
  refuses a caller's that do not and the calibration makes its own. What a
  calibration measured is in `ColourCalibration`, not in the model, so a
  model set by hand needs no invented report.
- **The calibration returns the model and its report in one value.** The
  held-out leftover is what a comparison through the model is judged
  against, so a caller cannot keep the model and lose it.
- **Too little data is a result, not an error.** A reconstruction with one
  image, or with fewer than two usable points, gets the identity model in state
  `NotCalibrated`; an image the data do not constrain keeps
  `ImageColourRecord::IDENTITY`. An error is for input the calibration
  cannot read (options out of range, a views slice of the wrong length, no
  inline keypoints, patch frame columns that disagree with the points), for
  a failed read of a photograph, and for a cancel.
- **Two entry points.** `calibrate_colour_model` reads the photographs
  through the photograph cache, as `render_patch_bitmap_column` does, and
  leaves out an image whose photograph cannot be read or is not the size its
  camera says. `calibrate_colour_model_at_views` takes the views, as
  `read_cloud_observations` does, for a caller that holds its photographs
  already. Both take the region pool the caller made for the call, as every
  whole-cloud render does.
- **A tile is not rendered in the common colour space.** `render_view_tile`
  and the renders built on it are unchanged and return the photograph's own
  values, so every existing reading computes what it did.
  `tile_in_common_colour` maps a rendered tile afterwards. It needs each
  sample's position on the photograph for the vignetting, which the render
  does not keep, so `view_tile_sample_positions` builds the same warp again
  and returns them.
- **`PhotographColourRecord` is made once per photograph** and then applied
  per sample with no index check and no size argument, which is what a loop
  over a tile's samples wants.
- **`srgb_encode` returns a real number on the stored scale and does not
  clamp.** A corrected value of a photograph darker than the common space
  can exceed white, and a difference of two encoded values has to keep its
  size there.

Example, calibrating a reconstruction and mapping one stored colour of its
first image into the common colour space:

```rust
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::colour_model::{
    calibrate_colour_model, ColourCalibrationOptions,
};
use sfmtool_core::SfmrReconstruction;

let recon = SfmrReconstruction::load("scene.sfmr".as_ref(), &Progress::none())?;
let photographs = PhotographCache::new(PhotographCacheOptions::default());
let calibration = calibrate_colour_model(
    &recon,
    &photographs,
    &RegionPool::for_kernel_call(),
    &ColourCalibrationOptions::default(),
    &Progress::none(),
)?;
// "calibrated", and the leftover per channel in stops.
println!("{} {:?}", calibration.state.name(), calibration.held_out_leftover_stops_rgb);

let image = &recon.image_set.images[0];
let camera = &recon.image_set.cameras[image.camera_index as usize];
let record = calibration.model.photograph_record(
    0,
    image.camera_index as usize,
    camera.width,
    camera.height,
)?;
// A mid-grey pixel at the photograph's top-left corner, in linear light in
// the common colour space.
let common = record.to_common_linear([128, 128, 128], [0.5, 0.5]);
```

## The model

A photograph's stored 8-bit value `S` in channel `ch` at position `x`, in
image `i` of camera `k`, is mapped to the common colour space in linear
light:

```
L        = decode(S / 255)
log2 g   = Δt_i + c_i,ch + log2 v_k,ch(r(x))
L_common = L / g
```

The parameters are in stops (base-2 logarithms of a gain) and say how much
brighter the photograph is than the common space.

| Term | Scope | Parameters | Meaning |
|---|---|---|---|
| Exposure | per image | `Δt_i` (`exposure_offset`) | The photograph's overall brightness: exposure time, aperture, gain and the camera's own tone processing together |
| Channel offsets | per image | `c_i,R`, `c_i,G`, `c_i,B` (`channel_offsets`), summing to 0 | The photograph's colour balance, as a gain per channel |
| Vignetting | per camera, per channel | `α_1`, `α_2`, `α_3` (`coefficients_rgb`) | `log2 v(r) = α_1 ρ² + α_2 ρ⁴ + α_3 ρ⁶` with `ρ = min(r, R)`: lens falloff that the camera's processing leaves in the photograph |
| Covered radius | per camera | `R` (`covered_radius`) | The largest radius the curve was fitted on data for. Past it the curve keeps its value at `R` |

- **The decode** is the sRGB decode of IEC 61966-2-1, per channel, with
  `v = S / 255`: `L = v / 12.92` where `v ≤ 0.04045`, and
  `L = ((v + 0.055) / 1.055)^2.4` above. `srgb_encode` is its inverse,
  scaled to `0 ..= 255`.
- **The radius** `r(x)` is the distance of `x` from the image centre,
  `(width / 2, height / 2)`, divided by the centre-to-corner distance, so it
  is `0` at the centre and `1` at a corner. Positions are in pixels with a
  pixel's centre at its index plus `0.5`.
- **`v(0) = 1`** by the curve's form, so vignetting holds no exposure. The
  hold changes nothing inside the covered radius and adds no constant term,
  so it leaves the gauge as it is.
- **The curve is held past the covered radius** because a polynomial fitted
  to observations says nothing beyond them. Left to run on, the curve
  `seattle_backyard` keeps would rise by 0.6 stops in green between
  `r = 0.8` and the corner while falling by as much in red, and the ones
  the two cameras of `kerry_park`'s second ground truth keep would reach
  two to four and a half stops of gain, in five of their six channels, at a
  corner that no observation is near. Held, they stay at their values at
  the covered radii: about −0.9 stops at 0.73 on `seattle_backyard`, and
  between −0.12 and +0.17 stops at 0.69 and 0.68 on `kerry_park`.
  `ColourModel::new` accepts a covered radius that is finite and not
  negative; a corner is at `1`, and a larger value holds nothing inside the
  photograph. A covered radius of `0` holds the curve at its centre value,
  `1`, so a camera with no data, and `CameraVignetting::default()`, have no
  vignetting whatever their coefficients; `is_zero` is true of both.
- **A photograph with fewer than three channels** is read as grey: its
  first channel is taken for R, G and B.

The model has a **gauge**: adding a constant to every `Δt_i`, or to every
image's offset in one channel, changes no comparison between photographs.
It is fixed by **recentring**, not by pinning one image. Over the calibrated
images of each connected set, the mean `Δt_i` is zero and the mean `c_i,ch`
is zero for each channel; within each image the `c_i,ch` sum to zero. A
**connected set** is a set of images joined, directly or through other
images, by points used in the fit. The exposure of one connected set
relative to another is unknown, and each is recentred on its own.
`ColourModel::recentre` applies this to any model, given each image's set,
and `recentring_residual` measures how far a model is from it.

## The calibration

### What is used

1. **Points.** Every point that has a patch frame and at least
   `min_observations` observations in images whose photograph is to hand.
2. **Tiles.** Each such observation is rendered at its stored keypoint, at
   the reconstruction's patch resolution, with `options.sampler`, through
   the point's measured surface with the observation's stored visibility
   bits where the point has one, and on the flat square otherwise
   (`render_observation_tile`).
3. **Texels.** Of a point's texels, those every one of its views sees
   (`common_texel_count` sums them over the points with enough views), less
   those that are clipped in any view (`clipped_texel_count` sums those). A
   point left with fewer than `min_texels` is not used.
4. **Clipping** is read on the photograph, not on the tile, since the
   sampler's blending moves a clipped value off the limit. A sample is
   clipped where any full-resolution pixel under its footprint is `0` or
   `255` in any colour channel, the pixel rule of the glossary's clipped
   share. The footprint is the axis-aligned box one grid pixel maps to about
   the sample's position, with half extents `(|J00| + |J01|) / 2` and
   `(|J10| + |J11|) / 2` for the tile's Jacobian `J` in image pixels per
   grid pixel, and never less than half a pixel, which makes it the two by
   two pixels a bilinear read takes (`source_clipped_samples`).

### The gain of a view

Per channel, with every view first divided by its gain under the model so
far: the gain `a` that maps the view's linear values `x` onto `t`, the
per-texel median of the point's other views, by least squares,
`a = Σ x·t / Σ x²`. It is fitted three times, the second and third over the
`trim_share` of texels with the smallest `|t − a·x|` of the fit before. The
measurement is `y = −log2 a`: how many stops brighter the view is than the
others.

This gain is a measurement the calibration takes from a tile. It is not
stored and no reading uses it.

### The fit

`y`, for every used view and channel, is fitted as

```
(n − 1) / n · y = s_p,ch + Δt_i + c_i,ch + α_k,ch · (mean r², mean r⁴, mean r⁶)
```

with `s_p,ch` one term per point and channel, the surface's own level, `n`
the number of the point's views that have a gain, and the radius powers
averaged over the view's used texels. The fit is
iteratively reweighted least squares with a Huber loss: three weighted
solves, each row's weight `1` where its residual is within `1.345` robust
standard deviations of the residuals and that bound over the residual's size
beyond. The robust standard deviation is `1.4826` times the median absolute
deviation from the median.

The fit runs in **rounds**. Each round reads every gain again through the
model so far, fits an increment, adds it and recentres. A fit stops after
the round that changes no exposure offset, channel offset or vignetting
value (at half the corner radius and at the corner) by `tolerance_stops` or
more, and after `max_rounds` at the latest. Rounds are needed because `y`
compares a view with the median of the others, not with the surface, and
because the median, the trim and the Huber weights each depend on the model
so far.

**The factor `(n − 1) / n`.** A view's `y` overstates its own offset. With
offsets `a_j` and the mean of the others in place of their median,
`y_j = a_j − (Σ a − a_j) / (n − 1) = n / (n − 1) · (a_j − ā)`, so `y`
scaled by `(n − 1) / n` is the view's offset from the point's mean exactly,
which is the model's form with `s_p,ch = −ā`. Without the factor each fit
overshoots, and a round leaves `−1 / (n − 1)` of what it started with: half,
for a point of three views. With the median the factor is exact for a point
of three views, where the median of the two others is their mean, and is a
step size otherwise: for a point of many views the median of the others
hardly moves with the view left out, `y_j` is close to the view's offset
from that median, and the scaled `y` leaves about `1 / n` of an offset for
the next round. On data the model fits exactly, the factor changes what a
round adds and not where the rounds end, since a model under which every
`y` is zero is a fixed point with and without it. On real data the rounds
end where the weighted sums of the scaled `y` are zero for every unknown,
and the factor weights a point's rows by `(n − 1) / n` in those sums, so
the two end points differ a little. On `seoul_bull_sculpture` the fit on
every point ends on its tolerance in three rounds with the factor, as each
of its half fits does. Without it the same fit takes five rounds and each
half fit with vignetting six, the cap; the held-out leftover differs by
under 0.002 stops.

### What is kept

The used points are split in two halves, by one bit of a hash of each
point's index, so the split is the same on every run and follows no pattern
in the order of the points. A model fitted on one half is read on the other:
the **held-out residuals** of a point are its views' `y` through that model,
less their median per channel. What is kept is decided from them, and a
floor on the data comes from each decision rather than from a fixed count;
a camera's covered radius is the one thing below taken from the views alone:

- **A camera's vignetting** is kept where the robust standard deviation of
  that camera's held-out residuals is lower with vignetting fitted for
  every camera than with none. A camera that does not keep it holds zero
  coefficients.
- **A camera's covered radius** is the `COVERED_RADIUS_QUANTILE` (0.99)
  quantile of the radii of its used views, a view's radius being the root
  mean square of its used texels' radii. It is taken from the views before
  any fit, so every fit holds the curve at the same radius, and it is set
  whether or not the camera keeps its vignetting. A quantile and not the
  largest radius, so that a stray view at a corner does not extend the
  curve to the corner: the outermost hundredth of a camera's views does not
  fix three coefficients per channel. Those views stay in the fit and are
  read with the curve held at the covered radius, in the gains and in the
  fit's regressors. A camera with no used view has a covered radius of `0`,
  as every camera of the identity model does, which is what a calibration
  that calibrates no image returns.
- **An image is calibrated** where the data determine its record, whether
  or not the record differs from the identity: a photograph that already
  matches the others is measured as well as one that does not, and its
  record near zero is kept as fitted. The test is on the record's
  **standard error**, per channel, since the record is one number per
  channel, `Δt_i + c_i,ch`:

  ```
  e_i,ch = max(s_i,ch, L_ch) / sqrt(n_i)
  ```

  with `n_i` the number of the image's used views that have a gain in every
  channel, `s_i,ch` the robust standard deviation of those views' held-out
  residuals in the channel, and `L_ch` the pooled held-out leftover of the
  channel over every image. The image is calibrated where `e_i,ch < L_ch` in all three
  channels, which is `n_i > (max(s_i,ch, L_ch) / L_ch)²`. The larger of the
  two spreads is taken so that a few views that happen to agree do not
  count as a tight measurement. One view never passes, two pass where they
  scatter no more than the pooled leftover, and an image whose views
  scatter `k` times the pooled leftover needs more than `k²` of them. An
  image with no used view is not calibrated. Where a channel's pooled
  leftover is exactly zero, an image of two or more views whose own spread
  is zero too passes. An image that fails holds the identity record and is
  not calibrated. `image_record_standard_errors_stops_rgb` reports `e_i,ch`
  for every image.

  The residuals and `L_ch` are those of half fits in which every observed
  image is fitted: a view's residual comes from the pair with vignetting
  where its camera keeps vignetting and from the pair without otherwise.

  The standard error is optimistic. It takes an image's views as
  independent measurements, and nearby patches of one photograph share part
  of the leftover, so `n_i` views hold fewer than `n_i` independent ones.
- **The calibration as a whole** is `Calibrated` where at least one image
  is.

The model returned is fitted on every used point with the terms kept. The
views of an image that is not calibrated stay in that fit as they are: they
are part of the medians the other views are compared with, and their own
rows carry an offset no term holds, which the Huber loss bounds.

### The held-out leftover

The **held-out leftover** is the robust standard deviation of the held-out
residuals, in stops, of the pair of half fits that hold the terms kept:

- `held_out_leftover_stops_rgb`: per channel;
- `held_out_leftover_common_stops`: of each view's mean over the three
  channels;
- `held_out_leftover_chromatic_stops`: of each channel's difference from
  that mean.

It is one set of figures per reconstruction. `uncorrected_spread_stops_rgb`
is the per-channel statistic of the same views with no model applied.

The figure is read on the two half fits whose residuals also decided which
cameras keep their vignetting, so for each camera it is the lower of two
readings and reads a little low. Scored instead on a split nested inside
that decision (each half's own points split again to decide, and the other
half read through the model that decision gives), the per-channel leftover
is higher by 0.004 to 0.005 stops on `seoul_bull_sculpture`, where the
nested halves keep no vignetting, by 0.002 to 0.009 on `kerry_park`'s
second ground truth, and by nothing on `dino_dog_toy` and
`seattle_backyard`. The per-image decision
does not select on the residuals' size in this way: it keeps the record of
every image the data determine.

Measured on `seoul_bull_sculpture`'s first ground truth (17 photographs, 259
points and 1,235 observations used) with the default options: the held-out
leftover is 0.086, 0.075 and 0.113 stops in R, G and B, 0.084 common and
0.048 chromatic, where the gains spread by 0.153, 0.139 and 0.176 stops
with no model. The exposure offsets run from −0.42 to +0.66 stops and no
channel offset is past 0.12. All seventeen images are calibrated, the
largest standard error being 0.023 stops, under a quarter of its channel's
leftover; the camera keeps its vignetting, with a covered radius of 0.83,
and 5,969 of the 148,985 texels every view of a point sees are left out as
clipped. Every image of `dino_dog_toy`'s and `seattle_backyard`'s ground
truths and of `kerry_park`'s second is calibrated too, with a largest
standard error of 0.060, 0.047 and 0.117 stops.

### Robustness before masks exist

The calibration has no colour-based mask. It uses what the reconstruction
states (the stored visibility bits of a measured point) and otherwise relies
on robustness at three levels: the median over a point's other views, the
trimmed fit within a tile, and the Huber loss over observations. A view
whose whole tile is another surface is an outlier in `y` whose weight the
loss bounds. View dependence that most of a photograph's tiles share is not
a minority, and the calibration counts it as that photograph's exposure or
channel offsets.

## Implementation notes

- **The three channels are solved separately.** No unknown is shared
  between channels once each image's unknown is `u_i,ch = Δt_i + c_i,ch`, so
  the fit is three systems of one unknown per image and three per camera.
  `Δt_i` is then the mean of the three `u_i,ch` and `c_i,ch` the rest, which
  is the sum-to-zero constraint.
- **The point terms are eliminated, and the system is never formed.** Under
  the weights, a point's term is the weighted mean of its rows' residuals,
  so the normal equations for the other unknowns are those of each row with
  its point's weighted mean row subtracted. They are solved by conjugate
  gradients with a diagonal preconditioner, applying the matrix as one pass
  over the rows. Memory grows with the image count, where the matrix would
  grow with its square.
- **The system is singular along the gauge**, and consistent, so the
  conjugate gradients converge to one of its solutions; which one does not
  matter, because every round ends by recentring. An image or camera with
  no row keeps a zero increment.
- **Vignetting is fitted in another basis**, `r²`, `r⁴ − r²` and
  `r⁶ − 1.5 r⁴ + 0.6 r²`, and converted back to the powers' coefficients.
  The powers are close to collinear over the radii a lens covers, and the
  basis is closer to orthogonal there, which the conjugate gradients need
  to converge in few iterations.
- **Within a tile the calibration takes vignetting at the tile's mean
  radius powers**, one factor per view and channel, not one per texel. A
  tile spans a small part of the radius, and a gain is one number per tile
  either way. A tile whose radius is past the covered radius takes the
  powers of the covered radius instead. `tile_in_common_colour` applies the
  curve at each sample's own position.
- **The median of a point's other views is read from one sort.** For each
  texel and channel the views' values are sorted once and every view's
  leave-one-out median taken from the sorted order
  (`numeric::leave_one_out_medians`), so a point of `n` views costs
  `n log n` per texel where a median per view would cost `n²`.
- **The tiles are kept as stored bytes** on the used texels, three per
  texel and view, and decoded through a 256-entry table each round, so the
  memory is a quarter of what linear `f32` tiles would take.
- **The sample positions are the render's.** `view_tile_sample_positions`
  and `render_view_tile_on_surface` build their warp with one function, and
  a test reads the photograph bilinearly at the returned positions and
  compares with the bilinear tile.
- **A cancel is checked where the time goes**: per point while rendering,
  per point while the gains are read, and at every iteration of every
  conjugate-gradient solve, of which one fit runs nine a round.
- **The fits are counted, seven in all**: two half fits without vignetting,
  two with it, two with the terms kept, and the fit on every point. The
  third pair is run only where the terms kept are not those of a pair
  already run; its count is reported either way, so the counts a collector
  sees are the same for every input.

## Determinism and precision

The parameters are `f32`, in stops. The held-out leftover they are judged
against is 0.06 stops or more in every channel of the four checked-in
datasets, and an `f32` near 1 resolves `1.2e-7`. Applying the model is `f32` arithmetic: its input is an
8-bit sample, and the decode, a power of two and a multiplication each round
by about `6e-8` of the value. Decoding each of the 256 stored values and
encoding it again gives the value back to within `0.01`, which a test
checks, so a tile mapped through the identity model and rounded is the tile.

The gain of a view is `f32` arithmetic: a ratio of two sums of one product
per texel. A sum's rounding is bounded by the term count times `6e-8` of its
value, `3.5e-5` for the 576 texels of a 24 × 24 tile, which is `5e-5` stops,
a sixtieth of the 0.003-stop tolerance. The medians and quantiles are `f64`
because
`sfmtool_core::numeric` takes `f64`. The least-squares solve is `f64`: its
sums run over every observation, the system is singular along the gauge, and
the vignetting columns are close to collinear.

The result does not depend on the thread count. Points are rendered and
their gains read in parallel, each point by one thread, and collected in
point order; the fit itself is sequential.

## Testing

[colour_model/tests.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/tests.rs)
holds:

- the model: the decode and encode, a record's factors at the centre and
  half way to the corner, a curve equal to its polynomial inside the
  covered radius and to its value there at every radius past it, in each
  channel and through a photograph's record at a corner, the errors for
  parameters that are not finite, a negative covered radius, offsets that
  do not sum to zero and indexes out of range, and recentring over two sets
  with an image that is not calibrated;
- a calibration whose views stop at 0.7 of the corner radius reporting the
  0.99 quantile of their radii as the covered radius, recovering the curve
  inside it and giving a corner sample the value at it;
- the calibration's own reading of a view, from its mean radius powers,
  giving the curve's value at the view's radius, inside the covered radius
  and past it;
- the calibration on synthetic tiles, which enter at the step after the
  render: recovery of a known model of twelve images and two cameras up to
  the gauge, with the held-out leftover near an injected gain error; two
  disconnected sets each recentred, with an image observed once, an image
  observed twelve times at scattered exposures and an image never observed
  left not calibrated, and each one's standard error; eight images whose
  true record is the identity all calibrated near zero; one view in five of
  three images replaced by another surface a stop brighter moving no record
  by a twentieth of a stop, where a fit with every Huber weight at 1 moves
  them by 0.14; a fit of three-view points ending in three rounds, where it
  takes ten without the factor `(n − 1) / n`; one fit recovering known
  offsets and returning cancelled from inside its solve; and the outcomes
  for no point, one image and one usable point;
- the calibration on the demo scene's photographs with a known record
  applied to their pixels: the record recovered, clipped samples left out
  and counted when one image is 2.6 stops over, the phases and counts in
  order, a cancel when the fit begins and before the render, and the errors
  for options out of range and a views slice of the wrong length;
- a tile through the identity model giving back every byte of the tile and
  the same self-similarity reading, and the sample positions reproducing
  the bilinear render;
- the calibration of a copy of `seoul_bull_sculpture`'s first ground truth
  in a temporary directory: calibrated, one connected set, recentred, and
  the held-out leftover in a stated range.

`source_clipped_samples` is tested in
[reference_view/tests.rs](../../../crates/sfmtool-core/src/patch/reference_view/tests.rs)
and `leave_one_out_medians` in
[numeric/tests.rs](../../../crates/sfmtool-core/src/numeric/tests.rs).

## Non-goals

- A response curve other than the sRGB decode, a chromaticity transform
  beyond three channel gains, desaturation, a vignetting centre other than
  the image centre, and a smooth gain field within a photograph. The model
  has none of them.
- Starting values from EXIF. Every fit starts at the identity.
- A rule on a vignetting curve's shape. A curve is kept where it lowers the
  held-out leftover and held past its covered radius; nothing requires it
  to fall with the radius.
- A leftover per photograph or per viewing angle. The calibration reports
  one set of figures per reconstruction.
- Changing any reading. No score, mask or search reads the model.
