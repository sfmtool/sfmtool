# The colour model and its calibration

The photographs of a reconstruction are taken at different exposures and
white balances, and through lenses that darken toward the corners, so the
same piece of surface has different pixel values in different photographs.
The colour model is a small set of numbers that describes those differences:
for each photograph how much brighter it is than the others, overall and in
each colour channel, and for each camera how its lens darkens with distance
from the image centre and how the curve it stores light through differs from
the sRGB curve in the bright half of its values, its **response**. Dividing a
photograph's pixel values by what the
model says maps them into one colour space common to all the photographs, in
which a surface that looks the same from every direction has the same value
in every photograph that sees it. The calibration fits the model from the
reconstruction itself: it compares the views of each tracked point with one
another and finds the per-photograph and per-camera numbers that make them
agree.

A reconstruction's images are not all calibrated at once: an image can be
added after a calibration. A second calibration fits only the images that
are not calibrated, each against the calibrated views of the points it
sees, and leaves every other number of the model as it is, so what was
computed through the other records before is still computed through the
records the model holds.

This spec covers the model, the function that applies it, the calibration,
the calibration of the images that are not calibrated, how a
reconstruction holds the model and carries it through the operations that
change its images, and the operations that calibrate, store and drop it,
all in `sfmtool-core`. A `.sfmr` file stores the model
in its `colour_model/` section
([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#11-colour-model-version-19)).
No score or mask is computed through the model: every one is computed on
tiles as rendered. Outside its calibrations the model is applied in one
place, a picture: Track View's *Colour Correction* box draws each row's
tile in the reference photograph's colours, through `tile_in_common_colour`
and then the reference photograph's record
([gui/track-view.md § "Colour Correction"](../../gui/track-view.md#colour-correction)).
A Python reconstruction runs the operations through its binding
([python-bindings.md](../../python-bindings.md#the-colour-model)), and
`sfm xform --calibrate-colour-model` and `--drop-colour-model` run them
from the command line
([cli/reconstruction/xform/calibrate-colour-model-command.md](../../cli/reconstruction/xform/calibrate-colour-model-command.md)).
The viewer runs them as edits of a reconstruction
([gui/edits/calibrate-colour-model.md](../../gui/edits/calibrate-colour-model.md),
[gui/edits/drop-colour-model.md](../../gui/edits/drop-colour-model.md)).
Readings computed through the model are proposed in
[drafts/image-photometric-model.md](../../drafts/image-photometric-model.md),
whose measurements chose the model's terms. Its section
[Images that are not calibrated](../../drafts/image-photometric-model.md#images-that-are-not-calibrated)
proposes how a reconstruction with some images calibrated and some not is
treated at each of its stages. The choices of the response term that are
still open to review, and what was not measured, are in
[drafts/colour-model-response-term.md](../../drafts/colour-model-response-term.md).

## Rust API

The model, its application and the calibration live in
[colour_model.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model.rs)
and
[colour_model/](../../../crates/sfmtool-core/src/reconstruction/colour_model),
as `sfmtool_core::reconstruction::colour_model`. Two functions a caller of
them needs are beside the tile render, in
[reference_view/tile.rs](../../../crates/sfmtool-core/src/patch/reference_view/tile.rs),
and the median the calibration reads most is in
[numeric.rs](../../../crates/sfmtool-core/src/numeric.rs). What a
reconstruction holds is
[colour_model/stored.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/stored.rs),
and the operations that change it are
[colour_model/operations.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/operations.rs).
The Python binding of the operations, the model's getter and
`clone_with_changes(colour_model=...)` are in
[sfmr_reconstruction.rs](../../../crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs)
and
[colour_model.rs](../../../crates/sfmtool-py/src/colour_model.rs)
([python-bindings.md § "The colour model"](../../python-bindings.md#the-colour-model)),
and `sfmtool.fileio`'s `read_sfmr` and `write_sfmr` carry the file's
section in their dict.

```rust
// sfmtool_core::reconstruction::colour_model

pub const CHANNEL_OFFSET_SUM_TOLERANCE: f32 = 1e-4; // the format's
pub const COVERED_RADIUS_QUANTILE: f64 = 0.99;
pub const RESPONSE_START_LEVEL: f32 = 128.0; // the format's
pub const COVERED_LEVEL_QUANTILE: f64 = 0.99;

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

pub struct CameraResponse {
    pub coefficient: f32,   // b: log2 w at 255, were the curve to run that far
    pub covered_level: f32, // M: the curve is held above it, in 0 ..= 255
    pub calibrated: bool,
}
impl CameraResponse {
    pub fn log2_gain(&self, brightest: f32) -> f32;
    pub fn is_zero(&self) -> bool;
    pub fn is_increasing(&self) -> bool;
    pub fn decode(&self, stored_rgb: [u8; 3]) -> [f32; 3];
    pub fn encode(&self, light_rgb: [f32; 3]) -> [f32; 3];
    pub fn curve(&self) -> ResponseCurve;
}

/// A response with the table its inverse is read from.
pub struct ResponseCurve { /* … */ }
impl ResponseCurve {
    pub fn response(&self) -> &CameraResponse;
    pub fn brightest_stored(&self, light: f32) -> f32;
    pub fn encode(&self, light_rgb: [f32; 3]) -> [f32; 3];
}

pub enum ColourModelError {
    NonFinite { what: String },
    ChannelOffsetSum { image: usize, sum: f32 },
    UncalibratedRecord { image: usize },
    Counts { model_images: usize, model_cameras: usize, images: usize, cameras: usize },
    Stored { why: String },
    ConnectedSets { sets: usize, images: usize },
    CountedImages { flags: usize, images: usize },
    ImageRepeated { image: usize },
    ImageOutOfRange { image: usize, images: usize },
    CameraOutOfRange { camera: usize, cameras: usize },
    CoveredRadius { camera: usize, radius: f32 },
    ResponseCount { responses: usize, cameras: usize },
    CoveredLevel { camera: usize, level: f32 },
    UncalibratedResponse { camera: usize },
    ResponseNotIncreasing { camera: usize },
    ImageSize { width: u32, height: u32 },
    SamplePositions { positions: usize, samples: usize },
    TileShape { shape: [usize; 3], valid: usize },
    CommonTileShape { shape: [usize; 3] },
}

pub struct ColourModel { /* one record per image, one vignetting and one response per camera */ }
impl ColourModel {
    pub fn identity(image_count: usize, camera_count: usize) -> Self;
    pub fn new(
        images: Vec<ImageColourRecord>,
        vignetting: Vec<CameraVignetting>,
        response: Vec<CameraResponse>,
    ) -> Result<Self, ColourModelError>;
    pub fn images(&self) -> &[ImageColourRecord];
    pub fn vignetting(&self) -> &[CameraVignetting];
    pub fn response(&self) -> &[CameraResponse];
    pub fn is_identity(&self) -> bool;
    pub fn recentre(&mut self, image_connected_sets: &[u32]) -> Result<(), ColourModelError>;
    pub fn recentring_residual(&self, image_connected_sets: &[u32]) -> Result<f32, ColourModelError>;
    pub fn recentring_residual_among(
        &self,
        image_connected_sets: &[u32],
        counted: &[bool],
    ) -> Result<f32, ColourModelError>;
    pub fn rearranged(
        &self,
        images: &[Option<usize>],
        cameras: &[Option<usize>],
    ) -> Result<Self, ColourModelError>;
    pub fn photograph_record(
        &self,
        image: usize,
        camera: usize,
        width: u32,
        height: u32,
    ) -> Result<PhotographColourRecord, ColourModelError>;
}

/// One photograph's record: its image's offsets and its camera's vignetting
/// and response.
pub struct PhotographColourRecord { /* … */ }
impl PhotographColourRecord {
    pub fn normalised_radius(&self, position: [f32; 2]) -> f32;
    pub fn response(&self) -> &CameraResponse;
    pub fn recorded_log2_gains(&self, position: [f32; 2]) -> [f32; 3];
    pub fn log2_gains(&self, position: [f32; 2], brightest: f32) -> [f32; 3];
    pub fn correction_factors(&self, position: [f32; 2], brightest: f32) -> [f32; 3];
    pub fn to_common_linear(&self, stored_rgb: [u8; 3], position: [f32; 2]) -> [f32; 3];
    pub fn from_common_linear(&self, common_rgb: [f32; 3], position: [f32; 2]) -> [f32; 3];
}

pub fn srgb_decode(stored: u8) -> f32;
pub fn srgb_encode(linear: f32) -> f32;

pub struct CommonColourTile {
    pub linear_rgb: Array3<f32>, // (R, R, 3)
    pub valid: Vec<bool>,
}
impl CommonColourTile {
    pub fn encoded_rgb(&self, response: &CameraResponse) -> Result<Array3<f32>, ColourModelError>;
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
    pub max_rounds: usize,       // 20
    pub tolerance_stops: f32,    // 0.003
    pub sampler: SamplerChoice,  // per view
}
impl ColourCalibrationOptions {
    pub fn validate(&self) -> Result<(), ColourCalibrationError>;
}

pub enum ColourCalibrationState { NotCalibrated, Calibrated }
impl ColourCalibrationState {
    pub fn name(self) -> &'static str; // "not_calibrated" or "calibrated"
}

pub enum UncalibratedResponseReason {
    NoData,
    NotConverged,
    NotIncreasing,
    NotDetermined { standard_error_stops: f32, held_out_leftover_stops: f32 },
    NotBetter { levels_without: f32, levels_with: f32 },
}
impl UncalibratedResponseReason {
    pub fn name(self) -> &'static str; // "no_data", "not_converged", "not_increasing", "not_determined", "not_better"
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
    pub held_out_leftover_levels_rgb: [f32; 3],
    pub uncorrected_spread_stops_rgb: [f32; 3],
    pub image_record_standard_errors_stops_rgb: Vec<[f32; 3]>,
    pub camera_response_standard_errors_stops: Vec<f32>,
    pub camera_response_reasons: Vec<Option<UncalibratedResponseReason>>,
    pub rounds: usize,
    pub converged: bool,
    pub options: ColourCalibrationOptions,
}

pub enum ColourCalibrationError {
    Cancelled,
    Photograph(PhotographReadError),
    Options(String),
    NoInlineKeypoints,
    PatchFrames(String),
    ViewCount { views: usize, images: usize },
    ModelSize { model_images: usize, model_cameras: usize, images: usize, cameras: usize },
    ConnectedSetCount { sets: usize, images: usize },
    HeldOutLeftover { channel: usize, value: f32 },
    NoSettledCalibration,
    Model(ColourModelError),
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

/// A model whose calibrated records are settled, with what the calibration
/// that settled them reported.
pub struct SettledColourCalibration<'a> {
    pub model: &'a ColourModel,
    pub image_connected_sets: &'a [u32],
    pub held_out_leftover_stops_rgb: [f32; 3],
}

pub enum ImageCalibrationOutcome { AlreadyCalibrated, NewlyCalibrated, NotCalibrated }
impl ImageCalibrationOutcome {
    pub fn name(self) -> &'static str; // "already_calibrated", "newly_calibrated", "not_calibrated"
}

pub enum UncalibratedImageReason {
    NoComparableView,
    StandardError { channel: usize, standard_error_stops: f32, held_out_leftover_stops: f32 },
}
impl UncalibratedImageReason {
    pub fn name(self) -> &'static str; // "no_comparable_view" or "standard_error"
}

pub struct UncalibratedImageCalibration {
    pub model: ColourModel,
    pub image_outcomes: Vec<ImageCalibrationOutcome>,
    pub not_calibrated_reasons: Vec<Option<UncalibratedImageReason>>,
    pub image_connected_sets: Vec<u32>,
    pub image_observation_counts: Vec<u32>,
    pub point_count: usize,
    pub observation_count: usize,
    pub common_texel_count: u64,
    pub clipped_texel_count: u64,
    pub image_record_standard_errors_stops_rgb: Vec<[f32; 3]>,
    pub held_out_leftover_stops_rgb: [f32; 3],
    pub options: ColourCalibrationOptions,
}

pub fn calibrate_uncalibrated_images(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    pool: &RegionPool,
    settled: &SettledColourCalibration<'_>,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<UncalibratedImageCalibration, ColourCalibrationError>;

pub fn calibrate_uncalibrated_images_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    settled: &SettledColourCalibration<'_>,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<UncalibratedImageCalibration, ColourCalibrationError>;

/// What a reconstruction holds and a `.sfmr` file stores: the model, the
/// standard error of each record and the last joint calibration's record.
pub struct StoredColourModel { /* … */ }
impl StoredColourModel {
    pub fn identity(image_count: usize, camera_count: usize) -> Self;
    pub fn new(
        model: ColourModel,
        image_record_standard_errors_stops_rgb: Vec<[f32; 3]>,
        calibration: Option<ColourCalibrationRecord>,
    ) -> Result<Self, ColourModelError>;
    pub fn from_calibration(calibration: &ColourCalibration) -> Result<Self, ColourModelError>;
    pub fn with_newly_calibrated_images(
        &self,
        calibration: &UncalibratedImageCalibration,
    ) -> Result<Self, ColourModelError>;
    pub fn is_identity(&self) -> bool;
    pub fn model(&self) -> &ColourModel;
    pub fn image_record_standard_errors_stops_rgb(&self) -> &[[f32; 3]];
    pub fn calibration(&self) -> Option<&ColourCalibrationRecord>;
    pub fn rearranged(
        &self,
        images: &[Option<usize>],
        cameras: &[Option<usize>],
    ) -> Result<Self, ColourModelError>;
    pub fn to_columns(&self) -> ColourModelColumns;
    pub fn from_columns(
        columns: &ColourModelColumns,
        image_count: usize,
        camera_count: usize,
    ) -> Result<Self, ColourModelError>;
}

// Re-exported from sfmtool_sfmr_format: the record as a file stores it.
pub struct ColourCalibrationRecord {
    pub image_connected_sets: Vec<u32>,
    pub point_count: u64,
    pub observation_count: u64,
    pub held_out_leftover_stops_rgb: [f32; 3],
    pub held_out_leftover_common_stops: f32,
    pub held_out_leftover_chromatic_stops: f32,
    pub held_out_leftover_levels_rgb: Option<[f32; 3]>, // None: not measured
    pub options: StoredColourCalibrationOptions,
}

// sfmtool_core::SfmrReconstruction and sfmtool_core::reconstruction::ImageSet

impl SfmrReconstruction {
    pub fn colour_model(&self) -> &StoredColourModel;
    pub fn with_colour_model(&self, model: StoredColourModel) -> Result<Self, ColourModelError>;
    pub fn calibrate_colour_model(
        &self,
        views: &[Option<ProjectedImage<'_>>],
        pool: &RegionPool,
        options: &ColourCalibrationOptions,
        progress: &Progress<'_>,
    ) -> Result<(Self, ColourCalibration), ColourCalibrationError>;
    pub fn calibrate_uncalibrated_images(
        &self,
        views: &[Option<ProjectedImage<'_>>],
        pool: &RegionPool,
        options: &ColourCalibrationOptions,
        progress: &Progress<'_>,
    ) -> Result<(Self, UncalibratedImageCalibration), ColourCalibrationError>;
    pub fn can_calibrate_uncalibrated_images(&self) -> Result<(), ColourCalibrationError>;
    pub fn drop_colour_model(&self) -> (Self, DroppedColourModel);
}

pub struct DroppedColourModel {
    pub calibrated_images: usize,
    pub cameras_with_vignetting: usize,
    pub cameras_with_response: usize,
}
impl ImageSet {
    pub fn colour_model(&self) -> &StoredColourModel;
    pub fn colour_model_in_step(&self) -> Cow<'_, StoredColourModel>;
    pub fn set_colour_model(&mut self, model: StoredColourModel) -> Result<(), ColourModelError>;
}

// sfmtool_core::patch::reference_view

pub fn view_tile_sample_positions(
    patch: &OrientedPatch,
    surface: Option<&PatchSurfaceHeights>,
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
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
pub fn quantile_of_counts(counts: &[u64], q: f64) -> f64;
```

Why it is shaped this way:

- **`ColourModel` holds parameters only, with private fields.** Every value
  has finite parameters, channel offsets that sum to zero, the identity
  record on every image that is not calibrated, one response per camera
  with a covered level in `0 ..= 255`, and a response on every camera that
  is strictly increasing and has a coefficient of zero where it is not
  calibrated, because `new` refuses a caller's that do not and the
  calibration makes its own. What a calibration measured is in
  `ColourCalibration`, not in the model, so a model set by hand needs no
  invented report.
- **An image has two states, and so has a camera's response, and `new`
  enforces them.** A record other than the identity on an image that is not
  calibrated is `ColourModelError::UncalibratedRecord`, and a coefficient
  other than zero on a response that is not calibrated is
  `UncalibratedResponse`, so no caller can hold a third state, a value that
  is there and not to be used, and nothing that reads a model has to decide
  what such a value means. A response fitted at zero and a response never
  fitted are two different statements, as they are for an image.
- **A response is per camera and beside the vignetting, not part of it.**
  `CameraResponse` holds its own covered level and state, since the
  calibration decides a response and a vignetting curve by different rules
  and keeps one without the other. The operations that carry a camera's
  vignetting carry its response with it
  ([Carrying a model to another set of images](#carrying-a-model-to-another-set-of-images)).
- **The response's inverse is a separate type.** `CameraResponse::decode`
  is a formula, but its inverse is read from a table of the light the camera
  stores at each of the 256 stored values. `ResponseCurve` is the response
  with that table, made once by `curve()` and then applied to every sample,
  as `PhotographColourRecord` is made once per photograph;
  `CameraResponse::encode` builds the table on every call and is for a
  caller with one colour.
- **`PhotographColourRecord::log2_gains` and `correction_factors` take the
  pixel's brightest stored value beside its position**, since the response
  depends on it. `recorded_log2_gains` is the part that does not:
  the image's offsets and the vignetting, by how many stops the light the
  camera recorded at a position is brighter than the common colour space.
  `to_common_linear` keeps its signature, since it holds the stored colour.
- **`from_common_linear` is the inverse of `to_common_linear`**, on the
  stored scale and not clamped: what the photograph stores at a position for
  a colour of the common colour space. Track View draws a tile in another
  photograph's colours with it, and the calibration's leftover in stored
  levels predicts a view's values through the same inverse
  (`ResponseCurve::encode`).
- **`StoredColourModel` is what a reconstruction holds, and is a separate
  type from the model.** A reconstruction keeps three things a file stores
  together: the model, the standard error of each record, and the record of
  the last joint calibration, whose held-out leftover is what an added
  image's record is judged against. Its fields are private and `new` checks
  them by the format's own rules, so a value that exists is one a save can
  write. `from_calibration` makes one from a joint calibration's result, so
  a caller that calibrates and stores copies no field by hand.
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
  and returns them. It is geometry alone and takes the view's camera and
  pose rather than its photograph, so the positions of a view whose
  photograph is not decoded can be asked for too, as Track View asks for the
  reference view's.
- **`PhotographColourRecord` is made once per photograph** and then applied
  per sample with no index check and no size argument, which is what a loop
  over a tile's samples wants.
- **`srgb_encode` returns a real number on the stored scale and does not
  clamp.** A corrected value of a photograph darker than the common space
  can exceed white, and a difference of two encoded values has to keep its
  size there. `ResponseCurve::encode`, `PhotographColourRecord::from_common_linear`
  and `CommonColourTile::encoded_rgb` do not clamp for the same reason.
- **`CommonColourTile::encoded_rgb` takes the response to encode through.**
  A tile in the common colour space holds light, and which stored values
  stand for that light depends on the camera: encoded with the response of
  the camera whose tile it is, a tile of a photograph whose record is the
  identity comes back as its stored values, and encoded with the sRGB encode
  its compressed highlights would come back expanded. It returns a
  `Result` because `linear_rgb` is a public field: a tile a caller built
  whose samples do not have three channels on their third axis is
  `ColourModelError::CommonTileShape`, where indexing the three channels
  would panic.
- **Calibrating the images that are not calibrated is its own pair of
  functions, not a mode of `calibrate_colour_model`.** It takes what the
  joint calibration does not, a model with its connected sets and held-out
  leftover (`SettledColourCalibration`), and it returns what the joint
  calibration has no place for, an outcome per image, while it measures no
  leftover, runs no rounds and makes no connected sets of its own. As an
  option of the joint functions, half of `ColourCalibration`'s fields
  would mean nothing for one mode and the per-image outcome nothing for
  the other. It shares `ColourCalibrationOptions`, of which it reads
  `min_observations`, `min_texels`, `trim_share` and `sampler`, and
  `ColourCalibrationError`, and it has the same two entry points for the
  same reason.
- **The leftover is an argument, not a default.** An added record is kept
  where its standard error is below the settled calibration's held-out
  leftover, so a caller that has no leftover cannot use these functions:
  a leftover that is not finite, which is what a calibration that
  calibrated nothing reports, or is negative, is
  `ColourCalibrationError::HeldOutLeftover`. No fallback figure is
  offered, because a made-up leftover would decide which records are kept.
  A caller without one calibrates jointly.
- **`rearranged` is one function for adding, dropping and reordering.** An
  operation that changes a reconstruction's images knows, for each image
  of its result, which image of its input it is, or that it is new, and
  that list is the argument. It moves records and changes none, so it
  needs no photographs and cannot fail on a valid list.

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
// And back: what the photograph stores there for that colour, within 0.01
// of 128 in each channel.
let stored = record.from_common_linear(common, [0.5, 0.5]);
```

Example, calibrating one image added to that reconstruction at the end of
its images, with the records of the others held:

```rust
use sfmtool_core::reconstruction::colour_model::{
    calibrate_uncalibrated_images, ImageCalibrationOutcome, SettledColourCalibration,
};

let with_one_more = SfmrReconstruction::load("scene-with-one-more.sfmr".as_ref(), &Progress::none())?;
// The model for the larger reconstruction: every image it had, then the new
// one at the identity, not calibrated; the cameras as they were.
let images: Vec<Option<usize>> = (0..recon.image_count()).map(Some).chain([None]).collect();
let cameras: Vec<Option<usize>> = (0..recon.camera_count()).map(Some).collect();
let model = calibration.model.rearranged(&images, &cameras)?;
let mut sets = calibration.image_connected_sets.clone();
sets.push(0); // Not read: the entry of an image that is not calibrated.
let added = calibrate_uncalibrated_images(
    &with_one_more,
    &photographs,
    &RegionPool::for_kernel_call(),
    &SettledColourCalibration {
        model: &model,
        image_connected_sets: &sets,
        held_out_leftover_stops_rgb: calibration.held_out_leftover_stops_rgb,
    },
    &ColourCalibrationOptions::default(),
    &Progress::none(),
)?;
if added.image_outcomes[recon.image_count()] == ImageCalibrationOutcome::NewlyCalibrated {
    // `added.model` holds the new image's record, and every other record
    // and curve of `model` bit for bit.
}
```

## The model

A photograph's stored 8-bit colour `(S_R, S_G, S_B)` at position `x`, in
image `i` of camera `k`, is mapped to the common colour space in linear
light, per channel `ch`:

```
L_ch        = decode(S_ch / 255)
m           = max(S_R, S_G, S_B)                    the pixel's brightest stored value
q           = max(min(m, M_k) − 128, 0) / 127
log2 w_k(m) = b_k · q²                              the response
log2 g_ch   = Δt_i + c_i,ch + log2 v_k,ch(r(x)) + log2 w_k(m)
L_common,ch = L_ch / g_ch
```

The parameters are in stops (base-2 logarithms of a gain) and say how much
brighter the photograph is than the common space.

| Term | Scope | Parameters | Meaning |
|---|---|---|---|
| Exposure | per image | `Δt_i` (`exposure_offset`) | The photograph's overall brightness: exposure time, aperture, gain and the camera's own tone processing together |
| Channel offsets | per image | `c_i,R`, `c_i,G`, `c_i,B` (`channel_offsets`), summing to 0 | The photograph's colour balance, as a gain per channel |
| Vignetting | per camera, per channel | `α_1`, `α_2`, `α_3` (`coefficients_rgb`) | `log2 v(r) = α_1 ρ² + α_2 ρ⁴ + α_3 ρ⁶` with `ρ = min(r, R)`: lens falloff that the camera's processing leaves in the photograph |
| Covered radius | per camera | `R` (`covered_radius`) | The largest radius the curve was fitted on data for. Past it the curve keeps its value at `R` |
| Response | per camera | `b_k` (`coefficient`) | `log2 w_k(m)`: how many stops brighter the sRGB decode of a pixel is than the light the camera recorded, as a function of the pixel's brightest stored value `m`, the same for its three channels. A camera that compresses its highlights, so that a bright pixel holds more light than the sRGB decode of its stored value says, has `b_k < 0` |
| Covered level | per camera | `M_k` (`covered_level`) | The largest brightest-channel value the response was fitted on data for, on the stored scale. Above it the response keeps its value at `M_k` |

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
  first channel is taken for R, G and B, so the brightest stored value `m`
  is that channel's value.

### The response

A camera does not store the light it records: it passes the light through a
tone curve and stores the result as 8-bit values. The decode assumes that
curve is the sRGB curve. The response says how a camera's curve differs from
it, one curve per camera, as a gain on the decoded light that depends on the
pixel. It is `CameraResponse`, with `log2_gain(m)` giving `log2 w_k(m)`.

- **Where it sits.** The response follows the sRGB decode and joins the
  other terms in `log2 g`. It does not replace the decode, which stays the
  per-channel sRGB function. Every term of `log2 g` then has one sign and one
  unit: stops by which the decoded photograph is brighter than the common
  colour space.
- **It reads the pixel's brightest channel and scales the three channels
  together.** `m` is the largest of the pixel's three stored values, and the
  three channels are divided by the same `w_k(m)`. So the response changes a
  pixel's brightness and not the ratios between its channels.
  `CameraResponse::decode` is the curve alone, with no image's record:
  `decode(S_ch / 255) / w_k(m)` per channel.
- **Its form.** `q` runs from `0` at stored value `128`
  (`RESPONSE_START_LEVEL`) to `1` at `255`, and `log2 w_k` is `b_k q²`: zero
  at and below `128`, and growing as the square of the distance above it.
  The start is a constant of the model, the same for every camera, not a
  parameter. The curve and its first derivative are continuous at `128`.
- **The identity.** `b_k = 0` gives `w_k = 1` at every `m`, and so does a
  covered level at or below `128`, whatever `b_k` is; `is_zero` is true of
  both, and a model whose responses are all zero applies the formula without
  the term, bit for bit (`log2_gains` adds nothing for such a response). The
  default response, which every camera of `ColourModel::identity` holds, has
  a coefficient of `0`, a covered level of `0` and is not calibrated.
- **It is strictly increasing.** `Λ_k(m) = decode(m / 255) / w_k(m)`, the
  light camera `k` stores as `m` in a pixel's brightest channel, must be
  strictly increasing in `m`, or two stored values would stand for one light
  and the curve would have no inverse. `is_increasing` (the format's
  `colour_response_is_increasing`) is true exactly when `b_k` and `M_k` are
  finite, a positive `b_k` is under the bound below, and the `f32` value of
  `Λ_k` at each whole stored value `0 ..= 255`, and at the covered level
  where it lies between two, is finite and greater than the one before it.
  That makes `Λ_k`, as a function of a real stored value, strictly
  increasing over the whole scale `0 ..= 255`, between whole values as well
  as at them, and makes the table the inverse below is read from rise. The
  bound comes from the slope:
  `Λ_k` is the decode, which increases, up to 128 and past `M_k` the decode
  times a constant, and on `[128, M_k]` its slope in stops is
  `d/dm log2 decode(m) − 2 b_k (m − 128) / 127²`, with
  `d/dm log2 decode(m) = 2.4 / ((m + 0.055 · 255) ln 2)`. For `b_k ≤ 0` that
  is positive, so any `b_k ≤ 0` that keeps the light finite passes. For
  `b_k > 0` the first term falls as `m` rises and the second rises, so the
  slope is least at `m = M_k`, and the curve is strictly increasing exactly
  when `b_k < 127² · 2.4 / (2 (M_k − 128)(M_k + 14.025) ln 2)`, with `M_k`
  taken as at most 255: `0.817` at a covered level of `255`, growing
  without limit as the covered level falls toward `128`. Below the bound the
  table rises as well wherever the covered level is whole or at least half
  a level above the whole value under it, as a calibration's covered levels
  are; it is checked all the same, so that no rounding passes a table that
  does not rise. `ColourModel::new` refuses a response that fails the rule
  (`ResponseNotIncreasing`), the format's reader refuses a file that holds
  one, and the calibration never fits one ([The fit](#the-fit)).
- **At and below stored value 128 the model is the sRGB decode.** The
  shadows are where 8-bit values say least about a curve: one stored level
  is a twentieth of a stop at 48, a tenth at 20 and a whole stop at 1.
- **Above the covered level the curve keeps its value at `M_k`**, as a
  vignetting curve keeps its value past its covered radius, and for the same
  reason: a curve fitted to observations says nothing beyond them. Held, the
  decode above `M_k` has the sRGB curve's slope again, at the gain
  `1 / w_k(M_k)`. Running the quadratic on to 255 would extrapolate the
  steepest part of the curve into the range with the least data; holding the
  value understates the light of the brightest pixels by a bounded amount
  and never invents a large gain.
- **The covered level** is the `COVERED_LEVEL_QUANTILE` (0.99) quantile of
  the brightest stored values of the camera's used texels, over its used
  views, read on the tiles before any fit
  ([What is kept](#what-is-kept)). It is `0` for a camera with no used view.
  On the four checked-in datasets it is 236 on `dino_dog_toy`, 208 on
  `seoul_bull_sculpture`, 215 on `seattle_backyard`, and 228 and 211 on the
  two cameras of `kerry_park`'s second ground truth.

**The inverse**, from a colour of the common colour space to what photograph
`i` stores for it, is `PhotographColourRecord::from_common_linear`:

```
E_ch  = L_common,ch · 2^(Δt_i + c_i,ch + log2 v_k,ch(r(x)))   the light the camera recorded
E_max = max(E_R, E_G, E_B)
m     = the stored value with Λ_k(m) = E_max                  ResponseCurve::brightest_stored
S_ch  = 255 · encode(E_ch · w_k(m))                           not clamped
```

`ResponseCurve::encode` is the last three lines, the inverse of
`CameraResponse::decode`. It finds `m` from `E_max` in three ranges:

- at or below `Λ_k(128)`, `m` is the sRGB encode of `E_max`, since the curve
  is the decode there;
- at or above `Λ_k(M_k)` (`M_k` taken as at least 128), `m` is the sRGB
  encode of `E_max · w_k(M_k)`, the held curve, which runs on past 255 and is
  not clamped: a colour can ask a photograph for more light than it stores
  as 255;
- between the two, `m` is read from a table of `Λ_k` at the whole stored
  values from 128 to the covered level, with the covered level itself as the
  last entry where it is not a whole number, by linear interpolation between
  the two entries around `E_max`. A whole stored value is an entry of the
  table, so a stored colour decoded and encoded again comes back within
  `0.01` of each value whatever the coefficient. Between two whole stored
  values the level read this way differs from the curve's own inverse by an
  amount that grows with the size of the coefficient: at most `0.004` of a
  level for `dino_dog_toy`'s response and `0.007` for `kerry_park`'s two,
  under `0.01` for a coefficient down to about `−6`, `0.03` at `−20` and
  `0.05` for a positive coefficient of `0.8` at a covered level of 255.

A response that is zero encodes each channel with `srgb_encode`, exactly.
The table is built from `colour_response_light` of the format crate, the
same function the format's increasing rule reads, so the model and the file
agree on `Λ_k` to the bit.

### The gauge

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

Recentring is a property of a joint calibration's result, not of every
model. [Calibrating the images that are not calibrated](#calibrating-the-images-that-are-not-calibrated)
adds records without recentring, and `rearranged` drops images without
recentring, because recentring moves every calibrated record of a set and
everything computed through those records would then be computed through
other ones. After images are calibrated on their own, the means are zero
over the images the last joint calibration calibrated, and not over every
calibrated image. After images are dropped, the means over those that
remain are not zero either, since the dropped records were counted in
them. What stays true of every model is that each image's channel offsets
sum to zero, and that an image that is not calibrated holds the identity
record, which is what `ColourModel::new` checks; it does not check
the means, and never did, since a model set by hand need not be recentred.
The model records for an image only whether it is calibrated, not how, so
it cannot tell which images to count:

- `recentring_residual` counts every calibrated image. It is zero, to
  rounding, straight after a joint calibration, and is as large as the
  added records happen to make it after images were calibrated on their
  own.
- `recentring_residual_among` counts the calibrated images its `counted`
  argument marks, and reads the sum of the channel offsets of every
  calibrated image. With `counted` the images the last joint calibration
  calibrated, which the caller has from `image_outcomes`, it is zero to
  rounding however many images were calibrated since, as long as none of
  those it counts was dropped.

No comparison between photographs depends on the means being zero: the
common colour space is whatever frame the calibrated records share, and an
added record is in that frame.

**The response has a gauge of two numbers, and its form fixes both.** The
data determine the curve's shape and not:

1. **a constant**: adding `a` to `log2 w_k(m)` at every `m` and subtracting
   it from the exposure offset of every image of camera `k` changes nothing;
2. **the size of a stop**: for any `γ > 0`, replacing `log2 w_k(m)` by
   `γ · log2 w_k(m) − (γ − 1) · log2 decode(m / 255)` for every camera of a
   connected set makes every pixel's brightest channel `Λ(m)^γ` where it was
   `Λ(m)`, with the other two channels keeping their ratios to it, so with
   every exposure offset multiplied by `γ` every comparison between views is
   as it was. (The freedom is exact for the exposure offsets and for
   vignetting equal in the three channels; a channel offset changes which
   light the brightest channel holds, which leaves a little information on
   `γ` where colour balance moves between photographs. Nothing uses it.)

`log2 w_k(m) = 0` at and below stored value 128 fixes both: a constant other
than zero, or a `γ` other than 1, moves the curve below 128. In words, a
camera's curve is the sRGB curve at and below stored value 128, and a stop
has the size the sRGB decode gives it there. It is a constraint per camera,
needs no step of the fit, and is checked on a stored curve alone. Fixing
each camera's curve to sRGB below 128 also says that two cameras' mid-range
slopes are equal, where the data of points seen through both would
determine their ratio.

**What it means for comparing files.** A stop is defined by the decode.
Where a camera's response is calibrated, the fit reads compressed
highlights as the light they hold, where the sRGB decode reads them as
small differences, so its exposure offsets are larger than
the same photographs' offsets under the sRGB decode: on `dino_dog_toy` they
run from −0.99 to +1.34 stops with the response and from −0.58 to +1.18
without, and against the photographs' EXIF exposure, `log2(time × ISO)`,
which the fit does not read, their slope is 1.09 ± 0.07 with it and
0.79 ± 0.05 without. The held-out leftover in stops is not comparable
either: a stored level in the highlights is more stops than it was, so it
rises on `dino_dog_toy` while the model predicts the photographs better
([The held-out leftover](#the-held-out-leftover)). Within one model every
figure in stops is in that model's decode, so the rules that judge a record
by the leftover are unaffected. The held-out leftover in stored levels is
comparable across models, and is the figure the response is decided by.

### Carrying a model to another set of images

`ColourModel::rearranged(images, cameras)` gives the model of a
reconstruction whose images and cameras were added, removed or reordered.
Image `j` of the result is image `images[j]` of the model, with its record
and its state, or a new image where `images[j]` is `None`: at the identity,
not calibrated. Camera `k` of the result is camera `cameras[k]`, with its
vignetting and its response, or a camera with no curve (zero coefficients,
covered radius `0`) and the identity response (a coefficient of `0`, a
covered level of `0`, not calibrated) where it is `None`. An image or camera
that neither list names is dropped. A camera's response travels with its
vignetting: a calibrated image's correction is its record, its camera's
vignetting and its camera's response together, so a camera has all of its
curves or none.

- No record carried over changes, and nothing is recentred.
- An index past the model is `ImageOutOfRange` or `CameraOutOfRange`, and
  one image named for two places is `ImageRepeated`: one photograph has
  one record. One camera may be named for several cameras of the result,
  each of which then holds its curve and its response, since a camera
  described twice is one lens.
- The connected sets and the leftover are not part of the model, so a
  caller that keeps them rearranges its own list of sets the same way.

`StoredColourModel::rearranged` is the same for what a reconstruction
holds, and is what the operations call
([below](#the-colour-model-of-a-reconstruction)).

## The colour model of a reconstruction

An `SfmrReconstruction` holds a `StoredColourModel` in its image set, read
with `colour_model()`. It is three things kept together:

- **the model**, a `ColourModel`;
- **the standard error of each image's record**, per channel, in stops, as
  the calibration that fitted the record reported it
  ([What is kept](#what-is-kept)): `NaN` where it is not known, and for an
  image that is not calibrated;
- **the calibration record**, a `ColourCalibrationRecord`: the connected
  set of each image, and the point count, observation count, held-out
  leftover in stops and in stored levels, and options of the last joint
  calibration. It is present exactly when some image is calibrated. Its
  leftover in stored levels is `None` where the calibration that fitted the
  records did not measure it, which is what a version 19 file's record reads
  as.

A reconstruction that was never calibrated holds
`StoredColourModel::identity`, as does one loaded from a `.sfmr` file older
than version 19, which stores no colour model. A version 19 file stores the
model without the response, and loads with every camera's response the
identity: a coefficient of `0`, a covered level of `0`, not calibrated. No
value of such a file changes meaning, since its records were fitted through
the sRGB decode, which the identity response is. `load` reads the model from
the file's `colour_model/` section and `save` writes it there, bit for bit,
at version 20; the model is part of `content_xxh128`
([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#11-colour-model-version-19)).
`StoredColourModel::is_identity` is true where no image is calibrated, no
camera has a vignetting curve or a covered radius, and every camera's
response is the default one.

**Storing a calibration.** `StoredColourModel::from_calibration` takes a
joint calibration's result and `SfmrReconstruction::with_colour_model`
returns the reconstruction with the model replaced:

```rust
let calibration = calibrate_colour_model(&recon, &photographs, &pool, &options, &progress)?;
let calibrated = recon.with_colour_model(StoredColourModel::from_calibration(&calibration)?)?;
calibrated.save("scene-calibrated.sfmr".as_ref(), &Progress::none())?;
```

- `from_calibration` keeps the standard error of each calibrated image and
  stores none for an image the calibration left not calibrated, which
  holds no fitted record, and stores the calibration's held-out leftover in
  stored levels in the record beside the leftover in stops. A calibration
  that calibrated no image is stored as the identity model with no record:
  its leftover is not a number, and a file states a leftover only beside
  records it was measured with.
- `with_colour_model` refuses a model that does not hold one record per
  image and one curve per camera (`ColourModelError::Counts`). The value
  it returns is no longer the file the reconstruction was read from, so it
  carries no content hash until it is saved
  (`SfmrReconstruction::clone_for_edit`).
- `StoredColourModel::new` takes the three parts from a caller and checks
  them by the format's rules (`ColourModelError::Stored`, with the rule in
  its message).
- `to_columns` gives the model in the one spelling a file stores: a `-0`
  the model holds is written `+0`, and a `NaN` standard error as the one
  `NaN` bit pattern, so two models that compare equal are the same file
  content.

**What the calibration record says after an edit.** The counts, the
leftover and the options are those of the last joint calibration as it
ran. An operation that adds, removes or reorders images does not change
them: they are a record of that run, so the counts can exceed what the
reconstruction now holds, and the leftover is the figure the kept records
were judged against, which
[calibrating an added image](#calibrating-the-images-that-are-not-calibrated)
needs. The connected sets are per image and move with the images. An added
image gets a set of its own, numbered past every set in use, since its
exposure relative to every other image is unknown. When no calibrated
image is left, the record is dropped: the reconstruction then holds no
record that calibration fitted. The cameras keep their curves and their
responses.

### Calibrating, storing and dropping the model

Three methods of `SfmrReconstruction` change what a reconstruction holds,
each returning a new reconstruction and leaving the input as it is, as the
other operations that replace a whole part of a reconstruction do
(`to_patch_surfaces`, `drop_patch_surfaces`). They are on the
reconstruction rather than in the edit layer because, like those, they
replace a part of the value as a whole, and the edit layer holds edits of
points; the viewer runs `to_patch_surfaces` and `drop_patch_surfaces`, and
these three, as bulk edits on a worker and commits each result as one
version. The binding, `sfm xform` and the viewer call these and nothing
else.

```rust
let views: Vec<Option<ProjectedImage<'_>>> = /* one per image */;
let (calibrated, report) =
    recon.calibrate_colour_model(&views, &pool, &ColourCalibrationOptions::default(), &progress)?;
println!("{} rounds, leftover {:?} stops", report.rounds, report.held_out_leftover_stops_rgb);

// Later, with images added or reset to not calibrated:
let (added, outcomes) =
    later.calibrate_uncalibrated_images(&views, &pool, &ColourCalibrationOptions::default(), &progress)?;

let (plain, dropped) = added.drop_colour_model();
println!("{} images were calibrated", dropped.calibrated_images);
```

- **`calibrate_colour_model`** runs `calibrate_colour_model_at_views` and
  stores its result with `StoredColourModel::from_calibration`, which
  replaces whatever model the reconstruction held. It returns the
  `ColourCalibration` beside the reconstruction as the report of what was
  done: the images calibrated, the held-out leftover per channel with its
  common and chromatic parts and in stored levels, the rounds of the fit on
  every point and whether that fit met its tolerance (`converged`), each
  camera's curve and covered radius and its response and covered level in
  its model, why each camera's response that is not calibrated was left so
  (`camera_response_reasons`, [What is kept](#what-is-kept)) with the
  standard error of each fitted response, and the counts.
- **`calibrate_uncalibrated_images`** takes its settled calibration from
  the model the reconstruction holds: the model, the calibration record's
  connected sets and its held-out leftover. It runs
  `calibrate_uncalibrated_images_at_views` and stores the result with
  `StoredColourModel::with_newly_calibrated_images`, and returns the
  `UncalibratedImageCalibration` as its report. A model with no calibrated
  image holds no calibration record, so there is no leftover to judge a
  record by and no settled record to fit against: that is
  `ColourCalibrationError::NoSettledCalibration`, returned before anything
  is read, whose message says to calibrate jointly first. A model with a
  camera's curve or response and no calibrated image is refused the same
  way. The
  check is `can_calibrate_uncalibrated_images`, which a caller that reads
  photographs for the operation makes first, and the operation makes it
  itself. Its report gives, for each image it left not calibrated, why
  (`not_calibrated_reasons`,
  [Which records are kept](#which-records-are-kept)).
- **`drop_colour_model`** gives the reconstruction the identity model of
  its images and cameras. A reconstruction that holds the identity model
  already is returned as it is, with its content hash, since nothing
  changes; otherwise the value returned carries none until it is saved.
  Beside it is a `DroppedColourModel`: how many images the model held as
  calibrated, how many cameras had a curve, one whose
  `CameraVignetting::is_zero` is false, and how many had a response, one
  whose `CameraResponse::calibrated` is true.
- **The views** are one per image, `None` for an image whose photograph is
  not to hand, as `calibrate_colour_model_at_views` takes them, so a caller
  reads the photographs once, through its own cache, and refuses a missing
  one as it chooses: `sfm xform` and the viewer refuse it, and the calibration leaves the
  image out. Each operation takes the `&Progress` it passes down, and the
  calibrations' phases and counts are those of the functions they run.
- **What is stored round-trips.** The stored model goes through
  `to_columns` on a save, so a save and a load give back every value of the
  section bit for bit.

`StoredColourModel::with_newly_calibrated_images` is the stored form of a
calibration of the images that were not calibrated, made from the stored
model that calibration was settled on:

- the model is the calibration's: every calibrated record, every curve and
  every response of the stored model bit for bit, with each newly
  calibrated record added;
- the standard error of a newly calibrated image is the one the
  calibration reported, that of an image calibrated already is the stored
  model's, and an image left not calibrated has none;
- the calibration record keeps the counts, the held-out leftover and the
  options of the last joint calibration, which every calibrated record of
  the result was judged against, and takes the connected sets the
  calibration gives, which place each newly calibrated image in the set it
  was fitted against
  ([formats/sfmr-file-format.md § "Colour model"](../../formats/sfmr-file-format.md#11-colour-model-version-19));
- it refuses a calibration of another image or camera count
  (`ColourModelError::Counts`), connected sets that are not one per image
  (`ColourModelError::ConnectedSets`), outcomes or standard errors that are
  not, and a result the format would refuse, such as a newly calibrated
  record beside a stored model with no calibration record
  (`ColourModelError::Stored`). A result that cannot be stored reaches the
  operation's caller as `ColourCalibrationError::Model`.

### The operations

Every operation gives its result a colour model in step with the result's
images and cameras. `ImageSet::images` and `ImageSet::cameras` are public
fields, and a caller that replaces one in place leaves the model at the
old counts. `ImageSet::colour_model_in_step` says what such a model stands
for, and a save and every operation below read the model through it:

- an **identity model** of other counts stands for the identity model of
  the lists as they are, since an identity model says only that nothing
  was fitted;
- a model with a calibrated image or a camera's curve is returned as held,
  and `save` refuses it, since it checks the model against the image and
  camera counts. So no operation can write a record against the wrong
  image.

The format crate's writer and `from_sfmr_data` apply the same rule to the
columns they are handed, so a dict that `read_sfmr` returned still writes
after its cameras or images were replaced, while it holds an identity
model.

The rule of each operation:

| Operation | Rule |
|---|---|
| `load` of a version 20 file | The model the file stores |
| `load` of a version 19 file | The model the file stores, with every camera's response the identity (a coefficient of `0`, a covered level of `0`, not calibrated) and the calibration record's leftover in stored levels not measured (`None`) |
| `load` of a version 16, 17 or 18 file | The identity model, no image calibrated |
| A reconstruction built from columns that carry no model (`from_sfmr_data` with `colour_model: None`): the COLMAP import and every solve that goes through it, the output of `sfm undistort`, the demo reconstruction and the demo scene | The identity model. An undistorted image is a new picture: its pixels are not where the record's vignetting radius places them, so the source's records are not carried |
| A similarity of the scene (`apply_se3_transform`: `sfm align`, `sfm xform --align-to`, rotate, scale, translate) | Carried as it is |
| A change to points, tracks or patches only: `filter_points_by_mask`, the point subsets, pruning, triangulation and retriangulation, embedding patches, normals, patch surfaces, observation readings, measurements, `add_image_to_tracks`, a point edit materialised by `EditedReconstruction::materialize` | Carried as it is: the photographs are the same |
| A change of pose: bundle adjustment, `move_camera`, the resection of an unposed image | Carried as it is |
| A change to a camera's lens model in place: `switch_camera_model`, `drop_image_adjustments`, a bundle adjustment that refines intrinsics | Carried as it is: the camera is the same lens and its photographs the same pictures |
| `subset_by_image_indices`: removing images, an image filter, and `sort_images_by_name`, which reorders through it | `rearranged`: each kept image keeps its record, its standard error and its connected set in its new place, each camera keeps its curve and its response, no record changes and nothing is recentred |
| `add_images` | `rearranged`: every image and camera kept as it is, and each added image not calibrated, with no standard error and a connected set of its own. A fitted model that is not in step with the images and cameras, which only an edit of the lists in place leaves, is `AddImagesError::ColourModel`, returned before any photograph is read |
| The Python binding's `clone_with_changes` | An image is carried by name where the source holds an image of its name. A camera takes the curve and covered radius, and the response with its covered level and state, of a source camera where at least one image carried by name uses it, every such image used that one source camera, and the two have the same width and height, whatever the two indexes are; any other camera has no curve and the identity response. An image carried by name keeps its record where its camera took a curve, which is then the curve the record was fitted with; every other image is not calibrated. So a renumbering of the cameras moves each curve with its images, and a camera that takes the images of two source cameras has no curve and its images are not calibrated |
| `sfm merge`, which builds its result with `clone_with_changes` on its first reconstruction | By that rule: a camera of the first reconstruction that the merge leaves with its own images keeps its curve and its response, at whatever index the merge gives it, and its images keep their records; a camera the merge fuses from two of the first reconstruction's cameras has no curve and the identity response, and its images are not calibrated; the images the other reconstructions bring are not calibrated. Two models are not combined, and the command says so when another input holds a fitted model |
| Writing a COLMAP model, a web export or a `.sfmr-patch.json` | The model is not written: those formats have no place for it |

- **A merge does not combine two colour models.** Each input's records are
  in the frame its own calibration recentred, and the exposure of one
  frame relative to the other is not known. Relating them would take a
  fit. So the result keeps one frame, that of the reconstruction it is
  built on, and the other images are in the state of any added image:
  not calibrated, to be fitted against the settled records by
  `calibrate_uncalibrated_images` or with them by a joint calibration.
- **`clone_with_changes` keeps each calibrated image with the curve its
  record was fitted with, or resets it.** A calibrated image's correction
  is its own record and its camera's curve together, so a record is right
  only beside that curve. The binding is handed two camera lists and
  cannot tell from them which camera of the result is which camera of the
  source: an index says nothing, since a caller may renumber, drop or fuse
  cameras. The images carried by name say it. Where every carried image of
  a camera used one source camera, giving the camera that source camera's
  curve leaves the correction of each of those images exactly what the
  calibration fitted. Where they used two, no one curve does, so the
  camera has none and its images are not calibrated. A camera with no
  carried image has no curve either, since nothing says which lens it is.
  So no curve is left on a camera whose images were fitted with another,
  which keeping curves by index did when a merge fused two cameras ahead
  of a third. A camera's response is carried and reset with its
  vignetting, by the same rule, so here a camera's curve stands for both.
  A response does not depend on the camera's width and height, but the
  vignetting does, and a camera has all of its curves or none: an image's
  correction is its record, its camera's vignetting and its camera's
  response together.

  Three consequences of the rule a caller should know:

  - Some of a camera's images moved onto a new camera of the same size
    keep their records, and the new camera takes a copy of the old
    camera's curve, so two cameras then hold one curve. A curve is a
    function of the pixel's position in a picture of that size and reads
    no intrinsic parameter, so each image's correction is the one the
    calibration fitted. The copy records what those images were fitted
    with. It does not say the two cameras were calibrated as two lenses:
    a caller that separates them because the lens changed runs a joint
    calibration to fit each its own curve.
  - An image moved onto a camera that keeps images of its own leaves that
    camera with the images of two source cameras, so the camera has no
    curve and every image on it is not calibrated, not only the one that
    moved.
  - A source camera that has a curve and no image has no curve in the
    result, even in a call that changes nothing, since no image says
    which camera of the result it is. No image's correction changes.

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

Per channel, with every view first read through the model so far (each
texel decoded, divided by the response of the view's camera at the texel's
brightest stored value, and divided by the view's record and vignetting):
the gain `a` that maps the view's linear values `x` onto `t`, the
per-texel median of the point's other views, by least squares,
`a = Σ x·t / Σ x²`. It is fitted three times, the second and third over the
`trim_share` of texels with the smallest `|t − a·x|` of the fit before. The
measurement is `y = −log2 a`: how many stops brighter the view is than the
others. Within a fit, from its seventh round on, the gain is read over a set
of texels held from its sixth instead
([The fit](#the-fit)).

This gain is a measurement the calibration takes from a tile. It is not
stored and no reading uses it.

### The fit

`y`, for every used view and channel, is fitted as

```
(n − 1) / n · y = s_p,ch + Δt_i + c_i,ch + α_k,ch · (mean r², mean r⁴, mean r⁶) + δb_k · φ_ch
```

with `s_p,ch` one term per point and channel, the surface's own level, `n`
the number of the point's views that have a gain, the radius powers
averaged over the view's used texels, `δb_k` the increment of the
coefficient of camera `k`'s response, where the fit holds that camera's
response, and `φ_ch` the view's **response regressor**
([below](#the-response-regressor)). The fit is
iteratively reweighted least squares with a Huber loss: three weighted
solves, each row's weight `1` where its residual is within `1.345` robust
standard deviations of the residuals and that bound over the residual's size
beyond. The robust standard deviation is `1.4826` times the median absolute
deviation from the median, taken per channel.

**One system or three.** A fit that holds no camera's response solves the
three channels as three systems, which share no unknown once each image's
unknown is `u_i,ch = Δt_i + c_i,ch`
([Implementation notes](#implementation-notes)), and gives the same numbers
to the bit as a model without the term. A response coefficient is one
number for the three channels, so a fit that holds one solves the three
channels as one system: a block of unknowns per channel, one per image and
three per camera, and after the three blocks one coefficient per camera
whose response is fitted. Its rows are the fit's rows once per channel, the
point terms are still one per point and channel, and the Huber weights take
their scale per channel.

The fit runs in **rounds**. Each round reads every gain again through the
model so far, fits an increment, adds it and recentres. A fit stops after
the round that changes no exposure offset, channel offset, vignetting
value (at half the corner radius and at the corner) or response value (at
the camera's covered level, `log2 w_k(M_k)`) by `tolerance_stops` or more,
and after `max_rounds` at the latest. A fit that stops on its tolerance is
**converged**; one that reaches the cap without meeting it returns its last
round's model and is flagged as not converged. Rounds are needed because
`y` compares a view with the median of the others, not with the surface, and
because the median, the trim, the Huber weights and the response regressor
each depend on the model so far.

**The trim is held after six rounds.** In rounds 1 to `TRIM_FREE_ROUNDS`
(6) of a fit, each view's gain is the trimmed gain, its texels chosen afresh
each round. The read of round 6 also records, per point, view and channel,
which texels the gain's last pass was fitted on: those whose residual of the
pass before is within that pass's bound. From round 7 on, each gain is the
one least-squares gain `Σ x·t / Σ x²` over the recorded texels, with no
trimming; the medians, the regressors, the Huber fit and the recentring are
as before. So from round 7 the rounds iterate over a fixed set of texels.
The hold belongs to one fit and is not reopened; each fit, a refit started
from another fit's model included, counts its own rounds. A read that is not
a round, such as the held-out read of a half fit's residuals
([What is kept](#what-is-kept)), trims afresh.

- **Why hold it.** Which texels a trimmed gain keeps can change from one
  round to the next, and a fit whose kept sets flip between two choices
  changes some value by about the tolerance in every round and never stops.
  `kerry_park`'s second ground truth has such a fit: its second half fit with
  the responses, given 200 rounds without the hold, changes some value by
  0.0034 to 0.0037 stops in every one of them, just over the tolerance of
  0.003. With the hold its changes are 1.330, 1.604, 0.257, 0.0323, 0.0165,
  0.00605 and 0.00087 stops, and it ends on its tolerance in round 7.
- **Why six.** Every fit without a response on the four checked-in ground
  truths ends within six rounds, so the hold changes none of them, and
  every fit that ends within six rounds is the same to the bit with the hold
  as without it. A calibration that keeps no response therefore still equals
  the calibration that fits no response to the bit
  ([What is kept](#what-is-kept)), and `dino_dog_toy`'s, `seoul_bull_sculpture`'s
  and `seattle_backyard`'s ground truths give the same model, records and
  figures in stops as before the hold.
- **Why the cap is 20.** The slowest fit on the eight checked-in
  reconstructions with the hold is a half fit with the response of
  `seattle_backyard`'s ground truth, which ends on its tolerance in 13
  rounds. It is not a cycle: each round changes it by about 0.6 of the round
  before, and the hold does not shorten it (11 rounds without the hold, 13
  with). With the cap at 10 it ended on the cap; 20 leaves it room, and
  the same eight calibrations give the same results with a cap of 200.
- **A fit that ends on the cap** returns its last round's model all the
  same, as an answer that the rounds allowed did not settle. A camera with a
  response fitted in a fit of the response that did not converge keeps no
  response (`NotConverged`, [What is kept](#what-is-kept)), and the report's
  `converged` says whether the fit on every point converged; `sfm xform` and
  the viewer say so where it did not.

**A camera's response in the fit.** It starts at a coefficient of `0`, with
the camera's covered level, and takes an increment each round like every
other term. A round whose increment would leave the curve not strictly
increasing ends on the coefficient nearest the new one, between it and the
round's starting coefficient, whose curve is increasing, found by halving
that interval sixteen times. So every model a fit reads through, and the one
it returns, has an inverse. The fit records, per camera, whether its last
round ended so; the rule that keeps a response reads it
([What is kept](#what-is-kept)). A camera whose response the fit does not
hold keeps a coefficient of `0`.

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
of its half fits without a response does. Without it the same fit takes
five rounds and each half fit with vignetting at least six, the cap when
that was measured; the held-out leftover differs by under 0.002 stops.

**The rounds on the checked-in ground truths**, with the default options:

| Ground truth | Fit on every point | Half fits with the responses |
|---|---|---|
| `dino_dog_toy` | 6, with the response it keeps (3 with none) | 6 and 6 |
| `seoul_bull_sculpture` (first) | 3 | 6 and 3 |
| `seattle_backyard` | 6 | 13 and 6 |
| `kerry_park` (first) | 6, with the responses it keeps | 7 and 7 |
| `kerry_park` (second) | 3 | 7 and 7 |

Every fit of these calibrations converges, the fits that the standard error
of a response is read from included ([What is kept](#what-is-kept)). The
half fit of `seattle_backyard` that takes 13 rounds puts its coefficient at
−2.795; that response is not kept. The rounds are slowed through the
trimmed gain: before the hold, with a `trim_share` of 1, the same three fits
of `seattle_backyard` took 7, 4 and 7 rounds.

#### The response regressor

`φ` is what multiplies the increment of a camera's coefficient in the
fitted form: to first order, reading a view through a coefficient larger by
`δb` lowers its `y` by `δb · φ`. Per view and channel, over the point's used
texels `t`:

```
c_t,ch  = the median, over all n views of the point, of their values at t in the common colour space
ĉ_t,ch  = c_t,ch · 2^(Δt_i + c_i,ch + log2 v_k,ch)    the light the view's camera recorded for it, by the model so far
m̂_t     = the brightest stored value camera k stores for ĉ_t, held to 128 ..= M_k
q_t     = (m̂_t − 128) / 127
φ_ch    = Σ_t ĉ_t,ch² · q_t²  /  Σ_t ĉ_t,ch²
```

with the vignetting at the view's mean radius powers, as everywhere in the
calibration, and `m̂_t` the stored value of the inverse
([The response](#the-response)) at the brightest of the three `ĉ_t`, held
to the range the curve's own part covers. It is `0` where the weights sum to
zero.

- **Why a mean of `q²` weighted by the squared value.** The gain of a view
  is the least-squares `a = Σ x·t / Σ x²`. Dividing each texel's `x` by
  `2^(δ_t)` lowers `−log2 a` by the mean of `δ_t` weighted by `x²`, to
  first order. With `δ_t = δb · q_t²` that mean is `δb · φ`. The rounds make
  the first order enough, as they do for the factor `(n − 1) / n`.
- **Why from the median of all the point's views, the view itself among
  them, and not from the view's own values or from the other views.** A
  view's tile deviates from its point's other views by the leftover, for
  reasons no term holds. Write `d_j` for view `j`'s deviation, independent
  between views with variance `σ²`, and `d̄` for the point's mean
  deviation; the fitted quantity is `d_j − d̄`, and with the mean in place
  of the median:
  - a regressor from the view's **own** values rises with `d_j`, whose
    covariance with the fitted quantity is
    `Cov(d_j, d_j − d̄) = σ² − σ²/n = +σ² (1 − 1/n)`, times the regressor's
    sensitivity to brightness. The fit then reads "this view is brighter
    than predicted, and bright" as a curve of positive coefficient;
  - a regressor from the **other** views rises with their mean deviation
    `d̄_−j = (n d̄ − d_j) / (n − 1)`, whose covariance with the fitted
    quantity is `Cov(d̄_−j, d_j) − Cov(d̄_−j, d̄) = 0 − σ²/n = −σ²/n`:
    smaller by `n − 1`, and of the sign of a highlight shoulder;
  - a regressor from **all** the views rises with `d̄`, and
    `Cov(d̄, d_j − d̄) = σ²/n − σ²/n = 0`.

  The test of the regressor builds a point whose views are off by gains no
  term holds and checks that the regressor is the same number for each of
  its views, with zero covariance with their gains, where one from the
  views' own values has a positive covariance
  ([Testing](#testing)). On a point of few views the bias of the other two
  is large: `seoul_bull_sculpture`'s points have about five views each.
- **Why over every used texel, and not only those the trimmed gain kept.**
  Which texels a trimmed pass keeps depends on the view's own noise, so a
  regressor taken over them follows the view's own deviation, which is the
  bias the median of all the views avoids. Taken over the kept texels, the
  fit on `seattle_backyard` started with a coefficient of the wrong sign and
  its rounds did not settle.
- **A view past the covered level** enters as the curve applies: `m̂_t` is
  held at `M_k`, where `q` stops growing.

### What is kept

The used points are split in two halves, by one bit of a hash of each
point's index, so the split is the same on every run and follows no pattern
in the order of the points. A model fitted on one half is read on the other:
the **held-out residuals** of a point are its views' `y` through that model,
less their median per channel. What is kept is decided from them, and a
floor on the data comes from each decision rather than from a fixed count;
a camera's covered radius and covered level are the two things below taken
from the views alone. The decisions are made in this order: the vignetting,
from the pairs of half fits without a response; then the responses, from a
pair that adds them; then the images.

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
- **A camera's covered level** is the `COVERED_LEVEL_QUANTILE` (0.99)
  quantile of the brightest stored values of its used texels over its used
  views, a texel's brightest value being the largest of its three stored
  channels (`numeric::quantile_of_counts` of a histogram of the 256 values).
  Like the covered radius it is read before any fit, the same for every
  fit, set whether or not the camera's response is calibrated, and `0` for a
  camera with no used view; and for the same reason it is a quantile: the
  brightest hundredth of a camera's texels does not fix the steepest part of
  its curve, and the fit reads them with the curve held at this level.
- **A camera's response** is in one of two states, as an image is:
  **calibrated**, with the fitted coefficient, or **not calibrated**, with a
  coefficient of `0`. Like an image's record, a response is calibrated where
  the data determine it, whether or not it differs from the identity; like
  a camera's vignetting, it is kept where it describes held-out points
  better. The decision is read on two pairs of half fits, both with the
  vignetting as kept: one with no response, and the same with a response
  fitted for every camera that has data for one. Each half fits its own
  records, vignetting and responses, and the other half is read through all
  of them. A camera has **no data** for a response, and is not fitted in
  that pair, where it has no used view, where its covered level is not above
  128, or where one of the two halves of the points holds no texel of it
  above 128. Where some camera is fitted, the terms of that pair are also
  fitted on every point, and then
  `RESPONSE_JACKKNIFE_GROUPS` (8) times more, each time with the views of
  one group of photographs left out, for the standard error below. Of the
  cameras fitted, a camera's response is calibrated where all four of these
  hold, read in this order:

  1. **Converged.** Every fit of the response met its tolerance
     ([The fit](#the-fit)): the two half fits with the responses, the fit
     of those terms on every point, and each refit that leaves out a group
     holding a view of the camera. A coefficient from a fit that ended on
     its cap is where the rounds stopped, not where the data put it.
  2. **Increasing.** No such fit's last round had to stop short of a curve
     that is not strictly increasing ([The fit](#the-fit)).
  3. **Determined.** The curve's standard error at the covered level is
     below the held-out leftover in every channel:

     ```
     e_k = se(b_k) · q(M_k)²  <  min(L_R, L_G, L_B)
     ```

     with `L_ch` the held-out leftover in stops of the pair of half fits
     with the responses, `q(M_k) = (M_k − 128) / 127`, so that `e_k` is the
     standard error of `log2 w_k(M_k) = b_k q(M_k)²`, the value at which the
     one-coefficient curve is largest, and `se(b_k)` a **delete-a-group
     jackknife over groups of photographs**:
     - Each image is in one of eight groups, `splitmix64` of its index
       modulo 8, so the grouping is the same on every run and follows no
       pattern in the order of the images.
     - For each group `g` the terms are fitted again with every view of the
       group's images left out. A point keeps its other views, and a point
       left with fewer than two gives no row. A refit starts from the fit on
       every point (its records, vignetting and coefficients, recentred over
       the images the refit fits) rather than from the identity, and runs in
       rounds to its tolerance. A group that holds no used view at all is
       not refitted.
     - With `b_g` camera `k`'s coefficient in refit `g`, over the `G` groups
       that hold a used view of the camera, and `b̄` their mean,
       `se(b_k) = sqrt((G − 1) / G · Σ_g (b_g − b̄)²)`.
     - A camera whose used views are in fewer than
       `RESPONSE_JACKKNIFE_MIN_GROUPS` (3) groups has an infinite standard
       error, and so is not determined: one or two refits give at most one
       difference, too few to read a spread from.

     Photographs and not points are grouped because the errors of one
     photograph's views are correlated: its own exposure error, glare and
     focus enter every view of it. Leaving a whole photograph out lets that
     correlation show in the spread of the refits; leaving points out would
     keep every photograph in every refit and hide it. It is the reason the
     per-image standard error below is optimistic. The comparison is the
     per-image rule's: a term is kept where it is known more closely than
     the model leaves unexplained. No count of bright texels and no floor
     on the range of exposure enters: too few bright texels, or too small a
     range of exposure within points, show as refits that disagree.
  4. **Better.** The robust standard deviation of the camera's held-out
     residuals in stored levels
     ([The held-out leftover](#the-held-out-leftover)), its views and its
     three channels pooled, is lower with the responses than without.

  Rules 3 and 4 are both needed. Rule 4 alone keeps a curve that lowers the
  held-out figure by chance, which a curve with little data behind it can
  do. Rule 3 alone keeps a curve that every refit gets wrong alike. Rule 4
  is in stored levels and not in stops because a fit in stops can lower its
  residuals by making a stop smaller where the data are, as a curve of the
  wrong sign can.

  **The grouping decides a camera near the bar.** Eight groups is few, and
  on the checked-in datasets a few photographs carry most of the spread, so
  the jackknife's standard error itself varies by a factor of two to three
  with the grouping. Read under the default grouping and under three other
  hashes of the image index, `dino_dog_toy`'s ground truth gives 0.133,
  0.090, 0.100 and 0.043 stops against its bar of 0.138, and is kept under
  all four; `kerry_park`'s second ground truth gives 0.232, 0.416, 0.324 and
  0.217 for camera 0 and 0.198, 0.396, 0.277 and 0.149 for camera 1 against
  0.175, and its first 0.183, 0.479, 0.328 and 0.271 and 0.156, 0.422, 0.271
  and 0.176 against 0.184. So `kerry_park`'s two ground truths, which sit at
  the bar, get different verdicts under the default grouping for that
  reason: the first keeps both responses and the second neither. The other
  checked-in files are not determined under every grouping tried. How to
  take the grouping out of the figure is open
  ([drafts/colour-model-response-term.md](../../drafts/colour-model-response-term.md#the-jackknifes-dependence-on-the-grouping-near-the-bar)).

  A camera whose response is not calibrated holds a coefficient of `0` and
  its covered level, and `camera_response_reasons` says why
  (`UncalibratedResponseReason`), the first that holds of: `NoData`;
  `NotConverged`; `NotIncreasing`; `NotDetermined`, with `e_k` and the
  smallest channel leftover it was compared with; or `NotBetter`, with the
  camera's figures in stored levels without and with the responses. A
  figure that is `NaN` is not below its bar. The reason is `None` exactly
  where the response is calibrated. `camera_response_standard_errors_stops`
  gives `e_k` for every camera that was fitted, infinite for one in fewer
  than three groups, and `NaN` for one with `NoData`. A calibration that
  calibrates no image returns the identity model, so it keeps no response,
  and gives every camera `NoData` and a `NaN` standard error.

  The vignetting is not decided again under the responses: it is decided
  first, from the pairs without them, and the pair with the responses holds
  the vignetting as kept.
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
  image is fitted: a view's residual comes from the pair with the responses
  where its camera's response is calibrated, and otherwise from the pair
  with vignetting where its camera keeps vignetting and from the pair
  without otherwise.

  The standard error is optimistic. It takes an image's views as
  independent measurements, and nearby patches of one photograph share part
  of the leftover, so `n_i` views hold fewer than `n_i` independent ones.
  The response's standard error is read over whole photographs for this
  reason (rule 3 above).
- **The calibration as a whole** is `Calibrated` where at least one image
  is.

The model returned is fitted on every used point with the terms kept;
where those are the terms of the fit the standard errors started from, it
is that fit, not run again. The
views of an image that is not calibrated stay in that fit as they are: they
are part of the medians the other views are compared with, and their own
rows carry an offset no term holds, which the Huber loss bounds.

**A calibration that keeps no response is the calibration without the
term, bit for bit.** A fit that holds no response is solved as three
systems, exactly as a model without the term is fitted, and the pairs of
half fits without a response, the decisions they give and the pair with the
terms kept are those of a calibration that fits no response. So where no
camera's response is calibrated the calibration returns the same model, the
same figures in stops and in stored levels, the same standard errors and
the same rounds as a calibration that fits no response, which reads the
covered levels and the leftover in stored levels the same way. Where some
camera has data for one, it costs the pair of half fits with the
responses, the fit of those terms on every point and the eight refits,
with the time of the regressor in their rounds. A test checks this on
synthetic tiles and on `seoul_bull_sculpture`.

### The held-out leftover

The **held-out leftover** is the robust standard deviation of the held-out
residuals, in stops, of the pair of half fits that hold the terms kept:

- `held_out_leftover_stops_rgb`: per channel;
- `held_out_leftover_common_stops`: of each view's mean over the three
  channels;
- `held_out_leftover_chromatic_stops`: of each channel's difference from
  that mean.

It is one set of figures per reconstruction. `uncorrected_spread_stops_rgb`
is the per-channel statistic of the same views with no model applied. The
stops are those of the model's own decode, its cameras' responses included,
so the figure compares models with one decode only
([The gauge](#the-gauge)).

**The held-out leftover in stored levels**, `held_out_leftover_levels_rgb`,
is the same reading on the photographs' own scale, in steps of the stored
8-bit value, on the same views of the same pair of half fits. For a held-out
view of camera `k` and its point's used texels `t`:

```
ĉ_t,ch = (the median of the point's other views' values at t in the common colour space)
         · 2^(Δt_i + c_i,ch + log2 v_k,ch)        through the model of the other half
Ŝ_t,ch = ResponseCurve::encode of ĉ_t through camera k's response, per channel, not clamped
e_ch   = the mean over t of (S_t,ch − Ŝ_t,ch)     S_t,ch the view's stored value
```

with the vignetting at the view's mean radius powers. `e_ch` is what the
view stores less what the model predicts it stores from the point's other
views. The view's residual is `e_ch` less its median over the point's views
that have one, and the figure is the robust standard deviation of the
residuals per channel, over the views whose residual is finite in every
channel both in stops and in stored levels.

- **Why it is needed.** A leftover in stops depends on the decode, so it
  cannot compare a model with a response against one without: a stored
  level in the highlights is more stops where a shoulder is calibrated.
  Stored levels are the photographs' own scale and do not move with the
  model. The response is decided by it (rule 4 above).
- **It is a tile-mean figure:** the mean difference over a tile, not a
  per-texel spread, so it measures what the model leaves in a tile's level
  and colour and not noise or misregistration.
- **It shows the channels alike.** On `dino_dog_toy` with no response the
  leftover in stops is 0.106, 0.136 and 0.223 in R, G and B, and in stored
  levels 5.52, 5.45 and 6.16: blue's stops are twice red's because the
  scene's blue values are low, where a level is more stops.

The figure in stops is read on the two half fits whose residuals also
decided which cameras keep their vignetting, so for each camera it is the
lower of two readings and reads a little low. Scored instead on a split
nested inside that decision (each half's own points split again to decide,
and the other half read through the model that decision gives), the
per-channel leftover of a calibration that fits no response is higher by
0.004 to 0.005 stops on `seoul_bull_sculpture`, where the nested halves
keep no vignetting, by 0.002 to 0.009 on `kerry_park`'s second ground
truth, and by nothing on `dino_dog_toy` and `seattle_backyard`. The
response is decided on the same pair it is then scored on, and is subject
to the same effect. The per-image decision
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
clipped. The leftover in stored levels is 3.06, 2.52 and 3.15. The camera's
response is not calibrated, for the reason `NotDetermined`
(below), so the model and every figure in stops are those of a calibration
that fits no response, bit for bit. Every image of `seattle_backyard`'s
ground truth is calibrated too, with a largest standard error of 0.047
stops; its response is not calibrated either.

**The response on the four checked-in datasets**, with the default
options. `b` is the coefficient of the fit of the response terms on every
point, or of each half fit, `log2 w` at `M` that fit's value at the covered
level, `e_k` the jackknife's standard error, and the camera's leftover in
stored levels is rule 4's figure, its views and channels pooled:

| Ground truth (points, observations used) | Response | `b`, `M`, `log2 w` at `M` | `b` of the two half fits | `e_k` against the smallest leftover | Camera's leftover in stored levels, without → with | Leftover of the model returned, stops R / G / B; stored levels R / G / B |
|---|---|---|---|---|---|---|
| `dino_dog_toy` (1231, 23400) | calibrated | −1.765, 236, −1.277 | −1.699, −1.823 | 0.133 against 0.138 | 5.70 → 5.18 | 0.138 / 0.165 / 0.255; 4.65 / 4.98 / 6.01 (0.106 / 0.136 / 0.223; 5.52 / 5.45 / 6.16 without the response) |
| `seoul_bull_sculpture`, first (259, 1235) | not calibrated: `NotDetermined` | −0.450, 208, −0.179 | −0.391, −0.011 | 0.217 against 0.076 | 2.94 → 2.95 | 0.086 / 0.075 / 0.113; 3.06 / 2.52 / 3.15 |
| `seattle_backyard` (263, 2265) | not calibrated: `NotDetermined` | −1.420, 215, −0.666 | −2.795, −0.806 | 0.488 against 0.063 | 1.83 → 1.83 | 0.067 / 0.061 / 0.090; 2.05 / 1.98 / 1.48 |
| `kerry_park`, first (380, 3745), two cameras | both calibrated | camera 0: −4.528, 227, −2.751; camera 1: −5.646, 211, −2.412 | camera 0: −4.030, −4.869; camera 1: −5.014, −6.102 | 0.183 and 0.156 against 0.184 | 4.93 → 3.74; 5.38 → 4.70 | 0.187 / 0.184 / 0.205; 4.02 / 4.10 / 4.52 |
| `kerry_park`, second (376, 3580), two cameras | not calibrated: `NotDetermined`, both | camera 0: −4.427, 228, −2.745; camera 1: −5.583, 211, −2.385 | camera 0: −4.358, −4.449; camera 1: −5.640, −5.529 | 0.232 and 0.198 against 0.175 | 4.86 → 3.59; 5.25 → 4.47 | 0.136 / 0.132 / 0.150; 4.76 / 4.97 / 5.38 |

The model returned holds `b = 0` for every camera not calibrated; the
columns of `b` give the fits the rule read.

- On `dino_dog_toy`, where the photographs' exposures differ by more than
  two stops, the response lowers the leftover in stored levels in every
  channel, most in red, and raises the leftover in stops: a stored level in
  the highlights is more stops under the calibrated curve. Its exposure
  offsets move with it ([The gauge](#the-gauge)). Its standard error is
  just under the bar under the default grouping, and the response is kept
  under each of the four groupings tried (above).
- On `seoul_bull_sculpture` and `seattle_backyard` the refits put the
  curve's standard error at about three and eight times the smallest leftover:
  the data do not determine a curve.
- On `kerry_park` the two ground truths are of the same 48 photographs and
  give the same curves: coefficients within 0.11 of each other and values at
  the covered levels within 0.03 stops. Both sit at the bar, where the
  standard error moves by a factor of two to three with the grouping
  (above), and under the default grouping the first keeps both responses,
  with standard errors just under its bar, and the second neither, with
  standard errors a little over its own. Their bars are close, 0.184 and
  0.175; what differs is the standard errors, by less than the grouping
  alone moves them. A kept curve's value at its covered level is −2.8 and
  −2.4 stops: the sRGB decode of a pixel at that level is that many stops
  darker than the light the curve says the camera recorded. These are
  larger curves than `dino_dog_toy`'s, and whether they describe the cameras
  is to be judged by looking at the corrected tiles
  ([drafts/colour-model-response-term.md](../../drafts/colour-model-response-term.md)).
- The three solve files keep no response, each `NotDetermined`: the bar is
  a per-view leftover, which shrinks as the points get better, while the
  standard error is a per-photograph quantity, which does not. So
  `dino_dog_toy`'s solve file, whose coefficient (−1.699) and standard error
  (0.215) are of the size of its ground truth's, is refused against a bar of
  0.092 where the ground truth's is 0.138.

### Robustness before masks exist

The calibration has no colour-based mask. It uses what the reconstruction
states (the stored visibility bits of a measured point) and otherwise relies
on robustness at three levels: the median over a point's other views, the
trimmed fit within a tile, and the Huber loss over observations. A view
whose whole tile is another surface is an outlier in `y` whose weight the
loss bounds. View dependence that most of a photograph's tiles share is not
a minority, and the calibration counts it as that photograph's exposure or
channel offsets.

## Calibrating the images that are not calibrated

`calibrate_uncalibrated_images` and `calibrate_uncalibrated_images_at_views`
take a reconstruction and a `SettledColourCalibration`: a model in which
some images are calibrated and some are not, the connected set of each
calibrated image, and the held-out leftover of the calibration that
settled the model. They fit the record of each image that is not
calibrated and return the model with those records added.

### What is held

- **The record of every calibrated image, and every camera's vignetting
  with its covered radius and response with its covered level, are
  returned bit for bit.** The result's model is a copy of the one given
  with the newly fitted records written into it.
- **Every view is read through its camera's response as held**, the added
  views and the settled ones alike: each texel decoded and divided by the
  response at its brightest stored value before the gains are read. The
  settled records were fitted through those responses, and the added
  record is fitted in the same decode. The leftover an added record is
  judged against is the stored one, in the stops of that decode.
- **Nothing is recentred.** The added records are fitted into the frame
  the settled records are in. [The gauge](#the-gauge) says what that does
  to the recentring constraint.
- **A camera gets no curve and no response.** A camera that kept no
  vignetting, or whose covered radius is `0` as that of a camera all of
  whose images are new is, has no vignetting before and after, and a camera
  whose response is not calibrated has none after. Three coefficients per
  channel, or a response, need views across the radius or across
  exposures and a held-out test, which the joint calibration has; an image
  of such a camera is fitted with no falloff taken out and through the sRGB
  decode, so falloff the lens has is in its record as far as the image's
  views share it.

### Which views are used

For each image that is not calibrated, each of its observations of a point
that has a patch frame and **at least `min_observations − 1` observations
in calibrated images** whose photograph is to hand, and never fewer than
two, all of one connected set. That is as many views to compare with as a
view has in the joint calibration, where a point needs `min_observations`
views and each is compared with the others. Two are needed whatever the
option says, because the point's own term is read from its calibrated
views against one another ([below](#the-record-of-an-image)).

- **The reference is made of calibrated views only.** A view of another
  image that is not calibrated is no part of it: its colours can be stops
  off, and with it in the reference the record of one added image would
  depend on which others were added with it. A point seen only by images
  that are not calibrated is therefore not used, and an image all of whose
  points are such stays not calibrated.
- **Calibrated views of two connected sets** are in two frames whose
  exposures relative to one another are unknown, so a point that has them
  is not used.
- **Texels.** The observation is rendered as in the joint calibration, as
  are the point's calibrated views. The texels kept are those the
  observation and every one of those calibrated views see, less those
  clipped in any of them by the photograph rule. `common_texel_count` sums
  the first over the observations and `clipped_texel_count` the texels
  left out as clipped. An observation left with fewer than `min_texels` is
  not used. The texels are taken per observation, not per point, so a
  blown-out added image costs another added image no texel.
- **An image whose usable observations compare with more than one
  connected set** is fitted on those of the set that has the most of
  them, the lowest-numbered of several with as many, and
  `image_connected_sets` places it in that set.

`calibrate_uncalibrated_images` decodes only the photographs these rules
read: those of the images that are not calibrated, and of the calibrated
images that observe a point one of them observes.

### The record of an image

Per view and channel, the measurement is

```
z = y − s_p,ch        y = −log2 a
```

with `a` the trimmed gain of [The gain of a view](#the-gain-of-a-view),
which maps the view's linear values `x` onto `t`. Here `x` is the view
read through its camera's response and divided by its camera's vignetting
as held, at the tile's mean radius powers, and `t` is the per-texel median
of the point's calibrated views, each read through its camera's response
and divided by its record and its vignetting. `s_p,ch` is the point's own
term: the median, over the point's calibrated views, of the `y` of each
one against the other calibrated views, read as the joint calibration
reads a point of those views alone, on the texels the calibrated views
share, whether or not the added view sees them.

The image's record in a channel, `u_i,ch = Δt_i + c_i,ch`, is the **Huber
estimate of the location** of the `z` of its views that have one in every
channel: the weighted mean under the weights of
[the fit](#the-fit)'s loss, `1` within `1.345` robust standard deviations
and that bound over the distance beyond. Then `Δt_i` is the mean of the
three `u_i,ch` and `c_i,ch` the rest, which sum to zero.

**Why this is the estimator.** With the surface's value in the common
colour space `s`, a calibrated view divided by its record is `s` and so is
their median; the added view is `2^u · s` once its vignetting is taken
out, so the gain onto the reference is `2^−u` and `y = u`. That is exact
for tiles that differ by a gain alone. Real tiles also differ by noise and
by a little blur and misregistration, and a least-squares gain onto a
median of other views then reads low even where the record is right: the
median has less contrast than any one view, and the view's own noise is in
`Σ x²`, which the gain divides by. Every `y` of a point is off by about
the same amount `b_p`, so `y = u + b_p`. The joint fit's term per point
takes `b_p` with the point's mean offset. Here the point's calibrated
views measure it: their records are known, so the `y` of each against the
others is `b_p` and what the settled model leaves, and their median is
`s_p,ch`. Four things follow:

- **The point's term stays, and is not an unknown of the fit.** It is read
  from the calibrated views alone, which takes two of them. Without it the
  records of three images withheld from `seoul_bull_sculpture`'s
  calibration and added come out 0.047, 0.074 and 0.074 stops from their
  joint records, each brighter than the images around it; with it they are
  0.036, 0.008 and 0.037 ([below](#what-it-reports)). `b_p` for a view
  against the median of `R` views and for one of those against the median
  of the `R − 1` others is not the same amount exactly; the difference is
  not modelled. `s_p,ch` is also what the calibrated views read low by, not
  the added view: where the added image's views are registered or focused
  worse than the calibrated views of the same points, their `y` is off by
  more than `s_p,ch`, and the rest is in the image's record, which then
  reads the image brighter than it is. The joint fit puts the same excess
  in an image's record, since its term per point is shared by the point's
  views.
- **No factor.** In the joint calibration a view is compared with views
  whose records are unknowns of the same fit, so its `y` is its offset
  from a mean that holds its own unknown, `n / (n − 1) · (a_j − ā)`, which
  the factor `(n − 1) / n` undoes. Here the view being fitted is in no
  median: not in its own reference, and not in the calibrated views' `y`
  that give `s_p,ch`. Scaling `z` by `(n − 1) / n` would shrink every
  record toward zero by that factor.
- **No rounds.** A round reads the gains again through the model so far.
  Dividing the view by `2^û` multiplies `x` by a constant, which divides
  the least-squares gain by that constant and leaves every residual
  `|t − a·x|`, and so the trim, as it was: `y` read through `û` is `y − û`
  up to rounding, `s_p,ch` does not involve the view, and the location of
  the `z` moves by the same `û`. A second round would add zero.
  `max_rounds` and `tolerance_stops` are not read. The view is read
  through its camera's response with only its camera's vignetting taken
  out, since an image that is not calibrated holds the identity record.
- **The images are independent.** Each image's record depends only on
  its own views and on the settled model, so the images are fitted one by
  one, in any order, and the result for one does not depend on which
  others are not calibrated.

**The location estimate.** It starts at the median of the `z`, takes the
robust standard deviation once, about that median (never less than
`1e-6`), and reweights until a pass moves the estimate by under `1e-7`
stops, 50 passes at most. The joint fit takes three weighted solves from a
least-squares start and reads the scale again each time, because a system
of many unknowns has no median to start from. One unknown has, and from
the median a minority of far views has no part in the scale; with the
scale fixed the loss is one convex function and the reweighting descends
it.

### Which records are kept

An image is calibrated by [the joint calibration's rule](#what-is-kept),
with the leftover the caller gives in place of the pooled one:

```
e_i,ch = max(s_i,ch, L_ch) / sqrt(n_i)
```

with `n_i` the views the record was fitted on, `s_i,ch` the robust
standard deviation of those views' `z` about the record, and `L_ch` the
settled calibration's held-out leftover. The image is `NewlyCalibrated`
where `e_i,ch < L_ch` in all three channels, and also where a channel's
leftover is exactly zero and two or more views agree exactly. Otherwise it
keeps the identity record, `NotCalibrated`. An image that was calibrated
in the model given is `AlreadyCalibrated` and is not measured.
`not_calibrated_reasons` says why each `NotCalibrated` image was left so
(`UncalibratedImageReason`): `NoComparableView` where no view of it could
be compared with calibrated views, so no record was fitted, and
`StandardError` where a record was fitted and `e_i,ch` is not below
`L_ch` in some channel, with the channel where it is furthest above it
(as the ratio `e_i,ch / L_ch`, a channel whose leftover is 0 counting as
furthest, the first of several as far) and the two figures there.
`image_record_standard_errors_stops_rgb` holds `e_i,ch` for each image
that was not calibrated, `INFINITY` where it has no usable view, and `NaN`
for an image that was calibrated already.

- `s_i,ch` is read on the views the record was fitted to, where the joint
  calibration reads held-out residuals. One number per channel is fitted
  to `n_i` values, so the in-sample spread reads low by about
  `sqrt((n_i − 1) / n_i)`, and the larger of it and `L_ch` is taken, as in
  the joint rule. A record's standard error does not include the errors
  of the settled records it was fitted against.
- **Calling again.** The images a call calibrates are references for the
  next call, so an image whose points only they see can be calibrated by
  calling again with the result. Its record then rests on records that
  were themselves fitted alone, and their errors add; a joint calibration
  fits all of them together.

### What it reports

`progress` receives a phase `render tiles` that counts the points passed,
and a phase `fit colour records` that counts the images fitted, of those
that were not calibrated; `calibrate_uncalibrated_images` reports
`decode photographs` first. A cancel is checked per point while rendering
and while the gains are read, and per image.

Too little data is a result here too: a model with no calibrated image
calibrates nothing and returns every image `NotCalibrated`. The errors are
those of the joint calibration, and three of its own for a
`SettledColourCalibration` that does not fit: `ModelSize` where the model
does not hold one record per image and one vignetting per camera of the
reconstruction, `ConnectedSetCount` where the sets are not one per image,
and `HeldOutLeftover`.

Measured with the default options, on images withheld from a joint
calibration (their photographs not given), which leaves them not
calibrated, and then calibrated by this function. Each record is compared
with the one a joint calibration of every image gives the same image, with
both in one frame: the two calibrations' frames differ by a constant per
channel, taken as the mean difference of the records both calibrated
jointly. The figure is the largest of the three channels' differences,
and the images are named by index, from 0. The joint calibrations of the
table fitted no response.

| Dataset | Withheld | Views fitted on | Stops from the joint record | The other images' records between the two joint calibrations |
|---|---|---|---|---|
| `seoul_bull_sculpture`, first ground truth | images 2, 9, 14 of 17 | 100, 56, 73 | 0.036, 0.008, 0.037 | up to 0.041 |
| `dino_dog_toy` ground truth | images 5, 30, 60, 80 of 85 | 479, 324, 164, 121 | 0.004, 0.004, 0.010, 0.011 | up to 0.013 |

The added records differ from their joint records by about as much as the
records of the images that were never withheld move when the three or
four are left out of the joint calibration. On `seoul_bull_sculpture` that
is most of the difference: leaving out three of seventeen moves the
records of images 0 to 8 by about −0.025 stops and those of images 10 to
16 by about +0.03, and each added record follows the images around it.
The standard errors of the seven records are 0.006 to 0.025 stops. On
`dino_dog_toy` the calibration of the four takes 0.35 s after the
photographs are decoded, where a joint calibration of the 85 that fits no
response takes 2.8 s, and the joint calibration, which keeps the response,
about four times that.

## Implementation notes

- **Without a response the three channels are solved separately.** No
  unknown is shared between channels once each image's unknown is
  `u_i,ch = Δt_i + c_i,ch`, so a fit that holds no response is three
  systems of one unknown per image and three per camera. A fit that holds a
  response is one system of the three channels' blocks and one coefficient
  per fitted camera, whose rows are the fit's rows once per channel
  ([The fit](#the-fit)); the same conjugate gradients solve it. In both,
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
- **The response is applied from tables made once per model.** At the
  start of each reading of the gains, each camera whose response is not
  zero gets a table of `1 / w(m)` for the 256 brightest stored values and
  its `ResponseCurve`; a texel's decoded value is multiplied by its
  camera's entry at the texel's brightest value. A camera whose response is
  zero has no table, and its texels are decoded exactly as a model without
  the term decodes them, which is part of what keeps a calibration that
  keeps no response bit for bit.
- **The covered level is a quantile of a histogram.** The brightest stored
  values of every used texel number in the tens of millions on the larger
  datasets, and they are whole numbers from 0 to 255, so the calibration
  counts them per camera and takes the quantile of the counts
  (`numeric::quantile_of_counts`), which gives the number
  `quantile_in_place` gives for the values written out, to the bit, with
  no array of them.
- **What the response costs.** In a round of a fit that holds a response,
  each texel of each view takes one more multiplication to decode, each
  point the median of all its views per texel and channel (read from the
  sort the leave-one-out medians already make), and each view one inverse
  per texel for its regressor; the held-out reads of the half fits take
  one inverse per texel and view for the leftover in stored levels, and the
  read of the spread with no model, whose figure in stored levels nothing
  uses, takes none. The calibration runs the pair of half fits with the
  responses, the fit of those terms on every point and the eight refits of
  the jackknife, and a fit with a response takes more rounds
  ([The fit](#the-fit)); a refit starts from the fit on every point and
  takes two to seven rounds on the checked-in datasets. The whole
  calibration of `dino_dog_toy`'s ground truth takes 14.0 s, where one that
  fits no response takes 3.8 s; that of `kerry_park`'s second ground truth
  takes 5.0 s, against 0.59 s. Before the jackknife, with one pair of half
  fits deciding, they took 7.8 s and 2.1 s.
- **The sample positions are the render's.** `view_tile_sample_positions`
  and `render_view_tile_on_surface` build their warp with one function, and
  a test reads the photograph bilinearly at the returned positions and
  compares with the bilinear tile.
- **A cancel is checked where the time goes**: per point while rendering,
  per point while the gains are read, and at every iteration of every
  conjugate-gradient solve, of which one fit runs nine a round, or three
  where it holds a response.
- **The fits are counted, twenty in all**, in this order: two half fits
  without vignetting; two with it; two with the vignetting kept, where
  neither pair before holds it; two with a response fitted for every camera
  that has data for one; the fit of those terms on every point; the eight
  refits that each leave out a group of photographs; two with the terms
  kept; and the fit on every point. The pair with the vignetting kept is
  run only where some camera has data for a response and the cameras differ
  in keeping vignetting; the pair with the responses, the fit of its terms
  on every point and the refits only where some camera has data for one,
  and a refit only where its group holds a used view; the pair with the
  terms kept only where the terms kept are not those of a pair already run;
  and the fit on every point is the fit of the responses' terms on every
  point, not run again, where the terms kept are those. Every fit's count is
  reported whether or not it runs, so the counts a collector sees are the
  same for every input: the phase `fit colour model` counts fits of
  twenty.

## Determinism and precision

The parameters are `f32`, in stops. The held-out leftover they are judged
against is 0.06 stops or more in every channel of the four checked-in
datasets, and an `f32` near 1 resolves `1.2e-7`. Applying the model is `f32` arithmetic: its input is an
8-bit sample, and the decode, a power of two and a multiplication each round
by about `6e-8` of the value. Decoding each of the 256 stored values and
encoding it again gives the value back to within `0.01`, which a test
checks, so a tile mapped through the identity model and rounded is the tile.
The same holds through a calibrated response: the inverse reads a table of
`f32` lights at the whole stored values and interpolates linearly between
two of them, which on the four responses the tests check, among them one
of `−4.4` stops at 255 and one positive, is within `0.01` of a level of the
curve's own inverse ([The response](#the-response) gives the size for
larger coefficients), and every stored colour decoded and encoded comes back
within `0.01`. A response's coefficient and covered level are `f32`; the
coefficient is judged against the same leftover as the records, and the
covered level is a quantile of whole stored values, which is whole or
between two whole values. A response's standard error is taken in `f64`
from the refits' `f32` coefficients, and the grouping of the photographs is
a hash of each image's index, so it does not depend on the order in which
anything runs.

The gain of a view is `f32` arithmetic: a ratio of two sums of one product
per texel. A sum's rounding is bounded by the term count times `6e-8` of its
value, `3.5e-5` for the 576 texels of a 24 × 24 tile, which is `5e-5` stops,
a sixtieth of the 0.003-stop tolerance. The response regressor and the
mean difference in stored levels are `f32` sums over the same texels, with
the same bound. The medians and quantiles are `f64`
because
`sfmtool_core::numeric` takes `f64`; the covered level's quantile is taken
from integer counts, exactly. The least-squares solve is `f64`: its
sums run over every observation, the system is singular along the gauge, and
the vignetting columns are close to collinear.

The result does not depend on the thread count. Points are rendered and
their gains read in parallel, each point by one thread, and collected in
point order; the fit itself is sequential.

The calibration of images that are not calibrated has the same properties.
Its gains are the same `f32` arithmetic. An image's record is a weighted
mean of at most a few thousand values of under a few stops, taken in `f64`
because the median it starts from and the robust standard deviation are
`sfmtool_core::numeric`'s, and stored as `f32`. The images are fitted one
after another in image order.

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
  the held-out leftover in a stated range;
- `rearranged` adding an image in the middle and at the end and a camera,
  dropping and reordering, naming one camera twice, and its errors;
- the calibration of images that are not calibrated, on synthetic tiles:
  eight of twelve images calibrated jointly and the other four added,
  their records within 0.03 stops of the truth in the settled frame, the
  eight records and both cameras' vignetting the same to the bit, the
  camera all of whose images are new still with no curve, the recentring
  residual zero among the eight and not over the twelve, one added
  image's record the same to the bit with another's views taken away, and
  a second call changing nothing; an added image with one view, one with
  twelve scattered views, one with none and two whose points have one
  calibrated view each left not calibrated while another succeeds, with
  each one's standard error, and two calibrated views required of a point
  whatever the options ask; an added image whose views compare with two
  connected sets fitted in the frame of the one with more of them, and in
  the lowest-numbered where two have as many, and a point with calibrated
  views of both sets not used; one view in five of
  three added images replaced by another surface a stop brighter leaving
  each record within 0.05 stops, where the mean of the same measurements
  is more than 0.15 off; the Huber location of close values, of values
  with one far off and of values that agree exactly; the errors for
  connected sets of the wrong length and a leftover that is not finite or
  is negative; and `ColourModel::new` refusing a record other than the
  identity on an image that is not calibrated;
- the same on the demo scene's photographs with a known record applied:
  image 0 withheld from a joint calibration and then added, its record
  recovered at 0.35 stops and at 2.6 stops over, where its clipped samples
  are left out and counted; the phases and counts in order, a cancel when
  the fit begins and before the render; and the errors for a model of
  another size, options out of range and a views slice of the wrong
  length;
- on a copy of `seoul_bull_sculpture`: three images withheld from a joint
  calibration and added through the photograph cache, each within 0.05
  stops of its record from a joint calibration of all seventeen, which is
  the test that fails without the point's own term.

[colour_model/tests/response.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/tests/response.rs)
holds the response, from the curve to the calibration that decides it:

- **The curve**: `log2_gain` zero at stored values 0, 60 and 128, a quarter
  of the coefficient half way from 128 to 255, its square at the covered
  level and its value there at every level past it, up to 400; `decode`
  giving the three channels of a pixel the gain of its brightest one, so
  their ratios are the sRGB decode's, and a pixel with no value above 128
  exactly what the sRGB decode says; and `is_zero` true of a coefficient of
  zero and of a covered level of 128, false of a shoulder.
- **The inverse**, through four responses (shoulders of −1.77 at 236, −4.4
  at 228 and −0.6 at 207.5, and +0.5 at 255): each increasing; every grey
  and every colour whose channels differ, decoded and encoded, back within
  `0.01`; `brightest_stored` never falling as the light rises through 128,
  the covered level and 255; the level read between two whole stored values
  within `0.01` of the level whose light it is, in steps of a tenth from 128
  to the covered level; the encode past 255 following the held curve and
  not clamped; and inputs that are not finite, negative or zero giving an
  answer rather than a panic. It establishes that the interpolated table
  inverts the curve to the precision a stored byte needs.
- **The identity**: three spellings of a zero response (the default, a
  covered level with a coefficient of zero, and a calibrated zero) applying
  exactly as a model without the term, to the bit, in `log2_gains`,
  `to_common_linear`, `from_common_linear` and `encoded_rgb`, at three
  positions and four colours; and `ColourModel::identity` holding the
  default response on every camera.
- **A tile with a zero record** through a shoulder of −2.4 stops at 221,
  every one of 256 stored colours, coming back byte for byte from
  `tile_in_common_colour` and `encoded_rgb` with the camera's response, and
  sample by sample through `to_common_linear` and `from_common_linear`,
  where the sRGB encode would not: the decode and the encode cancel; and
  `encoded_rgb` refusing a tile of one, two or four channels with
  `CommonTileShape`.
- **The refusals** of `ColourModel::new`: a response count other than the
  camera count, a coefficient or covered level that is not finite, a
  covered level of −1 or 255.5, a coefficient on a response that is not
  calibrated, and coefficients of 0.9, 3 and −10³⁰ at 255 (not increasing);
  and the acceptance of 3 at a covered level of 100, 0.8 at 255 and −6 at
  255.
- **Carrying**: `rearranged` giving a new camera the default response and
  each named camera its own, one camera named twice holding it twice, and
  an index out of range refused; a photograph's record applying its
  camera's response on top of `recorded_log2_gains`; and a model with only
  a response not being the identity.
- **The calibration on synthetic tiles** whose photographs, at exposures
  spread over 1.5 stops, were stored through a shoulder of −1.5 stops at
  255: the response calibrated with no
  reason, the covered level the quantile of the texels, the curve at it
  within 0.05 stops of the truth's, a standard error under 0.03, the
  records the truth's to 0.05 stops, and the leftover in stored levels
  lower in every channel than that of the same tiles calibrated with no
  response; and the same photographs stored through the sRGB curve giving a
  curve within 0.02 stops of zero at its covered level whatever the rule
  decides.
- **No response where the data do not determine one**: photographs all at
  one exposure, where a curve changes every view of a point alike, left not
  calibrated with a coefficient of zero and a covered level set, for one of
  the reasons a fitted camera can have, `NotConverged` among them, with
  `NotDetermined`'s figures
  being the reported standard error and a bar of the size of the leftover;
  that calibration, which keeps no response, giving the model, every
  figure in stops and in stored levels, every standard error and the
  rounds of the calibration that fits no response, to the bit; dim
  photographs with no texel above 128 given `NoData` and a `NaN` standard
  error; and each reason's name.
- **The regressor**: a point of five views at one exposure, each off by a
  gain no term holds, whose regressor from the median of all the views is
  one number for every view, with zero covariance with their gains, where
  a regressor from each view's own values has a positive covariance with
  them. It is the test of the regressor's derivation
  ([The response regressor](#the-response-regressor)).
- **Images added later**: four images of a camera with a shoulder
  calibrated against the eight settled records, newly calibrated within
  0.03 stops of the truth with every settled record and the response bit
  for bit, and more than twice as far from it when the same views are read
  through the sRGB decode.
- **`seoul_bull_sculpture`**, a copy of its first ground truth: the response
  not calibrated, for a reason the test does not name, its covered level
  208, the fit on every point converged, and the model, the figures in
  stops and the rounds those of the calibration that fits no response, to
  the bit, with the leftover in stops within 0.002 of 0.086, 0.075 and
  0.113 and in stored levels within 0.05 of 3.06, 2.52 and 3.15. The reason
  is not pinned because on real photographs the figures each condition
  compares can sit near their bars; each reason is tested on its own below,
  with a wide margin.
- **The keep rule** (`response_reason`) on evidence that passes every
  condition widely (a standard error a tenth of its bar, a leftover in
  stored levels 30% lower with the response) giving no reason, each
  condition failed on its own (not converged, not increasing, a standard
  error ten times its bar, a leftover 30% higher) giving its reason with its
  figures, several failed together giving the first in the order
  `NotConverged`, `NotIncreasing`, `NotDetermined`, `NotBetter`, an infinite
  or `NaN` standard error not determined and a `NaN` leftover not better.
- **The hold of the trimmed texels**: synthetic tiles of six texels a point,
  each moved by up to six levels, whose fit with the trimmed texels chosen
  afresh every round does not meet its tolerance in 60 rounds, so the
  response is `NotConverged`, and with the hold after six rounds converges,
  with no camera `NotConverged` and the report `converged`.
- **A fit that ends on its cap**: a shoulder whose calibration converges
  with the default cap, calibrated with `max_rounds` 2: the response
  `NotConverged` and not calibrated, and the fit on every point ending on
  its two rounds with `converged` false.
- **Too few groups of photographs**: twenty-four images, those of camera 1
  being the ones in two of the eight groups, so that camera's standard
  error is infinite and its response `NotDetermined`, while camera 0, in
  the other six groups, has a finite standard error.
- **A curve that cannot be increasing**: dim photographs stored through the
  sRGB curve, with every value above 128 stretched to `128 + 4 (m − 128)`,
  storing more light in the highlights than any strictly increasing curve
  of the form allows: every fit ends on the last increasing coefficient,
  the response is `NotIncreasing` and the model holds the identity
  response.

[colour_model/tests/stored.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/tests/stored.rs)
holds the stored model and the reconstruction's handling of it:

- `StoredColourModel::new` refusing a standard error on an image that is
  not calibrated, a missing row, calibrated images with no record,
  connected sets of another length and a record with no calibrated image;
- `from_calibration` keeping a calibration's figures and options and the
  standard errors of the calibrated images only, and storing a calibration
  that calibrated nothing as the identity model;
- `rearranged` moving each record with its standard error and its
  connected set, giving each added image a set of its own, keeping the
  counts, leftover and options, and dropping the record when no calibrated
  image is left; and the columns of a stored model giving it back;
- a reconstruction with a calibrated model saved and read again with every
  value the same to the bit, its content hash differing from that of the
  same reconstruction with the identity model, and a model of another size
  refused;
- removing and reordering images, sorting images by name, a similarity, a
  point filter and a materialised point edit each carrying the model by
  its rule;
- a checked-in ground truth, read in place, loading with the identity
  model.

[colour_model/tests/operations.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/tests/operations.rs)
holds the operations on a reconstruction, on the demo scene's photographs
with a known record applied: a joint calibration of a reconstruction that
held another model stored as `from_calibration` makes it, with nothing of
the model held, the points untouched and the input unchanged, and saved and
read again bit for bit; an image reset to not calibrated calibrated again,
judged against the stored leftover, within 0.03 stops of its joint record, with
every other record, standard error and curve bit for bit, the record's
counts, leftover and options kept and its connected sets the
calibration's, saved and read again bit for bit, and the same image with
its photograph withheld left not calibrated, with the reason
`NoComparableView`, and the model unchanged; the same image judged against
a leftover far below what its views scatter left not calibrated with the
reason `StandardError` naming the channel furthest above the leftover and
the two figures, and the channel whose leftover is 0 where one is;
`can_calibrate_uncalibrated_images` refusing what the operation refuses and
passing a calibrated model;
`with_newly_calibrated_images` refusing a result of another size and one
beside a model with no calibration record; `NoSettledCalibration` for the
identity model and for a model with only a camera's curve; options out of
range and a cancel; and the drop giving the identity model, and giving back
a reconstruction that holds it already with its content hash, with the
calibrated images, the cameras with a curve and the cameras with a
response counted. The binding
is tested in
[test_colour_model_rust_bindings.py](../../../tests/rust_bindings/reconstruction/test_colour_model_rust_bindings.py)
and the `sfm xform` steps in
[tests/xform/test_colour_model.py](../../../tests/xform/test_colour_model.py).

[add_images/tests.rs](../../../crates/sfmtool-core/src/reconstruction/add_images/tests.rs)
checks that an added image is not calibrated, in a connected set of its
own, with every other record and the leftover kept, and that a fitted
model out of step with the cameras refuses the call. A bundle adjustment,
`move_camera`, `switch_camera_model` and `drop_image_adjustments` each have
a test in their own module that a fitted model comes out bit for bit.
The file's rules, the section's hash and the reading of older versions are
tested in the format crate
([tests/colour_model.rs](../../../crates/sfmtool-sfmr-format/src/tests/colour_model.rs)),
and the binding's rules in
[tests/test_colour_model_sfmr.py](../../../tests/test_colour_model_sfmr.py).

`source_clipped_samples` is tested in
[reference_view/tests.rs](../../../crates/sfmtool-core/src/patch/reference_view/tests.rs)
and `leave_one_out_medians` and `quantile_of_counts` in
[numeric/tests.rs](../../../crates/sfmtool-core/src/numeric/tests.rs), the
second giving, to the bit, what `quantile_in_place` gives for the values
written out, at nine quantiles of a population with uneven and zero counts,
and `NaN` for no count.

## Non-goals

- A response per photograph, or one that varies across a photograph. The
  response is one curve for every photograph of a camera. A camera that
  chooses its tone curve per photograph is fitted an average curve, and the
  rule that keeps a response refuses it only where the average does not
  describe held-out points better.
- A response per channel. The response acts on the three channels together
  by the brightest one; the brightest channel's own clipping near 255 is
  left to the hold above the covered level.
- A toe, or any departure from the sRGB decode below stored value 128 other
  than a gain.
- A chromaticity transform beyond three channel gains, desaturation, a
  vignetting centre other than the image centre, and a smooth gain field
  within a photograph. The model has none of them.
- Modelling glare, sheen or any colour that changes with the viewpoint.
  Such views are removed or masked, as
  [drafts/image-photometric-model.md](../../drafts/image-photometric-model.md)
  proposes, not modelled.
- EXIF, as a starting value, a prior or a check in the fit. Every fit
  starts at the identity; a dataset's EXIF exposures are a check made
  outside it.
- A rule on a vignetting curve's shape. A curve is kept where it lowers the
  held-out leftover and held past its covered radius; nothing requires it
  to fall with the radius.
- A leftover per photograph or per viewing angle. The calibration reports
  one set of figures per reconstruction.
- Changing any reading. No score, mask or search reads the model.
- Fitting or refitting a camera's vignetting or response from added
  images, and moving any settled record when images are added. A joint
  calibration does both.
- Relating the colour models of two reconstructions. A merge keeps the
  records of the reconstruction it is built on and leaves the images of the
  others not calibrated.
