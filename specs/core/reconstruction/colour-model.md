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
Outside its calibrations the model is applied in four places, and every other
score and mask is computed on tiles as rendered. Clearing inconsistent colour
judges views through it, and the masked-plane normal takes that step's colour
test ([clear-inconsistent-colour.md](clear-inconsistent-colour.md)). The colour
residual gives, for one view, what it shows less what the model predicts for it
([colour-residual.md](colour-residual.md)). The other two are pictures. Track
View's *Colour Correction* box draws each row's
tile in the reference photograph's colours, through `tile_in_common_colour`
and then the reference photograph's record
([gui/track-view.md § "Colour Correction"](../../gui/track-view.md#colour-correction)).
The 3D view's *Colour Correction* box, in its HUD, draws each patch that is
the render of one calibrated photograph in the common colour space as its own
camera would store it, through `to_common_linear` at the reference
observation's keypoint and `ResponseCurve::encode` of the same camera's
response
([gui/patch-rendering.md § "Colour Correction"](../../gui/patch-rendering.md#colour-correction)).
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
A reconstruction also holds, per point, the coefficients of how its patch's
brightness varies with the direction it is seen from
([The view-direction terms](#the-view-direction-terms)). The joint calibration
fits them in one system with the records
([The view-direction terms in the fit](#the-view-direction-terms-in-the-fit));
[drafts/view-direction-term-stored.md](../../drafts/view-direction-term-stored.md)
proposes the other readers of them, and a loop that leaves out the views they
do not describe.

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
pub const RESPONSE_MIN_Z: f32 = 3.0;
pub const VIGNETTING_MAX_P: f32 = 0.05;

pub struct ImageColourRecord {
    pub exposure_offset: f32,      // Δt, stops
    pub channel_offsets: [f32; 3], // c_R, c_G, c_B, stops, summing to 0
    pub calibrated: bool,
}
impl ImageColourRecord {
    pub const IDENTITY: Self;
    pub fn log2_gains(&self) -> [f32; 3];
}

/// The standard errors of one image's record: of its exposure offset, and
/// of each of its channel offsets (the same for the three).
pub struct ImageRecordStandardErrors {
    pub exposure_offset_stops: f32, // σ_t
    pub channel_offset_stops: f32,  // σ_x
}
impl ImageRecordStandardErrors {
    pub const NAN: Self;      // not known
    pub const INFINITY: Self; // no view determines the record
    pub fn to_array(self) -> [f32; 2]; // [σ_t, σ_x]
}

/// The part of a record a standard error is read for.
pub enum ImageRecordPart { ExposureOffset, ChannelOffsets }
impl ImageRecordPart {
    pub fn name(self) -> &'static str; // "exposure_offset" or "channel_offsets"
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

#[derive(Params)] // specs/params.md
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
    NotBetter { levels_without: f32, levels_with: f32 },
    NotDetermined { z: f32, min_z: f32, coefficient_standard_error: f32 },
}
impl UncalibratedResponseReason {
    pub fn name(self) -> &'static str; // "no_data", "not_converged", "not_increasing", "not_better", "not_determined"
}

pub enum VignettingNotKeptReason {
    NoData,
    NotConverged,
    NotDetermined { f: f32, p: f32, max_p: f32, standard_errors_stops_rgb: [f32; 3] },
}
impl VignettingNotKeptReason {
    pub fn name(self) -> &'static str; // "no_data", "not_converged", "not_determined"
}

// This and the enums it holds derive Values (specs/params.md); `model` and
// `point_view_direction_terms` are `skip`.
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
    pub held_out_view_spread_common_stops: f32,
    pub held_out_view_spread_chromatic_stops: f32,
    pub held_out_record_variance_ratio_common: f32,
    pub held_out_record_variance_ratio_chromatic: f32,
    pub view_direction_term: Option<ViewDirectionTermFigures>, // None: no point has a term
    pub point_view_direction_terms: Vec<Option<[f32; 3]>>, // per point, up to the last one used
    pub uncorrected_spread_stops_rgb: [f32; 3],
    pub image_record_standard_errors: Vec<ImageRecordStandardErrors>,
    pub camera_vignetting_log2_gains_at_covered_radii_rgb: Vec<[f32; 3]>,
    pub camera_vignetting_standard_errors_stops_rgb: Vec<[f32; 3]>,
    pub camera_vignetting_f_values: Vec<f32>,
    pub camera_vignetting_p_values: Vec<f32>,
    pub camera_vignetting_reasons: Vec<Option<VignettingNotKeptReason>>,
    pub camera_response_coefficient_standard_errors: Vec<f32>,
    pub camera_response_z_values: Vec<f32>,
    pub camera_response_reasons: Vec<Option<UncalibratedResponseReason>>,
    pub keep_passes: usize,
    pub judged_fit_returned: bool,
    pub rounds: usize,
    pub converged: bool,
    pub options: ColourCalibrationOptions,
}

pub enum ColourCalibrationError {
    Cancelled,
    Photograph(PhotographReadError),
    Options { name: &'static str, why: String },
    NoInlineKeypoints,
    PatchFrames(String),
    NoPatchFrames,                                          // these three only from the
    NoPosedImage,                                           // two preconditions functions
    ImageOutOfRange { point: u32, image: u32, image_count: usize },
    ViewCount { views: usize, images: usize },
    LeftOutViewCount { flags: usize, observations: usize },
    ModelSize { model_images: usize, model_cameras: usize, images: usize, cameras: usize },
    ConnectedSetCount { sets: usize, images: usize },
    HeldOutLeftover { part: ImageRecordPart, value: f32 },
    HeldOutRecordVarianceRatio { value: f32 },
    NoSettledCalibration,
    EveryImageCalibrated { image_count: usize },            // only from calibrate_uncalibrated_images_preconditions
    Model(ColourModelError),
}

pub fn calibrate_colour_model(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    left_out_views: Option<&[bool]>,      // one flag per observation
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError>;

pub fn calibrate_colour_model_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    left_out_views: Option<&[bool]>,      // one flag per observation
    pool: &RegionPool,
    options: &ColourCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError>;

/// A model whose calibrated records are settled, with what the calibration
/// that settled them reported.
pub struct SettledColourCalibration<'a> {
    pub model: &'a ColourModel,
    pub image_connected_sets: &'a [u32],
    pub held_out_leftover_common_stops: f32,
    pub held_out_leftover_chromatic_stops: f32,
    pub held_out_record_variance_ratios: [f32; 2], // common, chromatic; 0: not measured
    pub view_direction_terms: Option<SettledViewDirectionTerms<'a>>,
}

/// The view-direction terms fitted beside the settled records.
pub struct SettledViewDirectionTerms<'a> {
    pub coefficients: &'a [Option<[f32; 3]>], // per point, in stops
    pub leftover_share: f32, // φ
}
impl<'a> SettledViewDirectionTerms<'a> {
    pub fn new(coefficients: &'a [Option<[f32; 3]>], figures: &ViewDirectionTermFigures) -> Self;
}

pub enum ImageCalibrationOutcome { AlreadyCalibrated, NewlyCalibrated, NotCalibrated }
impl ImageCalibrationOutcome {
    pub fn name(self) -> &'static str; // "already_calibrated", "newly_calibrated", "not_calibrated"
}

pub enum UncalibratedImageReason {
    NoComparableView,
    StandardError { part: ImageRecordPart, standard_error_stops: f32, held_out_leftover_stops: f32 },
}
impl UncalibratedImageReason {
    pub fn name(self) -> &'static str; // "no_comparable_view" or "standard_error"
}

// Derives Params. The defaults, and what `validate` refuses, are ColourCalibrationOptions'.
pub struct UncalibratedImageCalibrationOptions {
    pub min_observations: usize, // one more than the calibrated views a point needs
    pub min_texels: usize,
    pub trim_share: f32,
    pub sampler: SamplerChoice,
}
impl UncalibratedImageCalibrationOptions {
    pub fn validate(&self) -> Result<(), ColourCalibrationError>;
}

// This and the enums it holds derive Values; `model` is `skip`.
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
    pub image_record_standard_errors: Vec<ImageRecordStandardErrors>,
    pub held_out_leftover_common_stops: f32,
    pub held_out_leftover_chromatic_stops: f32,
    pub options: UncalibratedImageCalibrationOptions,
}

pub fn calibrate_uncalibrated_images(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    pool: &RegionPool,
    settled: &SettledColourCalibration<'_>,
    options: &UncalibratedImageCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<UncalibratedImageCalibration, ColourCalibrationError>;

pub fn calibrate_uncalibrated_images_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    settled: &SettledColourCalibration<'_>,
    options: &UncalibratedImageCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<UncalibratedImageCalibration, ColourCalibrationError>;

/// What a reconstruction holds and a `.sfmr` file stores: the model, the
/// standard error of each record and the last joint calibration's record.
pub struct StoredColourModel { /* … */ }
impl StoredColourModel {
    pub fn identity(image_count: usize, camera_count: usize) -> Self;
    pub fn new(
        model: ColourModel,
        image_record_standard_errors: Vec<ImageRecordStandardErrors>,
        calibration: Option<ColourCalibrationRecord>,
    ) -> Result<Self, ColourModelError>;
    pub fn from_calibration(calibration: &ColourCalibration) -> Result<Self, ColourModelError>;
    pub fn with_newly_calibrated_images(
        &self,
        calibration: &UncalibratedImageCalibration,
    ) -> Result<Self, ColourModelError>;
    pub fn is_identity(&self) -> bool;
    pub fn model(&self) -> &ColourModel;
    pub fn image_record_standard_errors(&self) -> &[ImageRecordStandardErrors];
    pub fn calibration(&self) -> Option<&ColourCalibrationRecord>;
    pub fn with_view_direction_figures(
        &self,
        figures: Option<ViewDirectionTermFigures>,
    ) -> Result<Self, ColourModelError>;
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
    pub held_out_view_spread_common_stops: Option<f32>, // None: not measured
    pub held_out_view_spread_chromatic_stops: Option<f32>, // None: not measured
    pub held_out_record_variance_ratio_common: Option<f32>, // None: not measured
    pub held_out_record_variance_ratio_chromatic: Option<f32>, // None: not measured
    pub options: StoredColourCalibrationOptions,
    pub colour_test: Option<StoredColourTest>, // None: read none
    pub view_direction_term: Option<ViewDirectionTermFigures>, // None: no point has a term
}

// sfmtool_core::SfmrReconstruction and sfmtool_core::reconstruction::ImageSet

// What a caller that offers the joint calibration as an edit refuses before it reads
// a photograph. The value is judged with its pending point edits.
pub fn calibrate_colour_model_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), ColourCalibrationError>;

// The same for the calibration of the images that are not calibrated: what the one above
// refuses, then a model with no calibrated image, then one with no other.
pub fn calibrate_uncalibrated_images_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), ColourCalibrationError>;

impl SfmrReconstruction {
    pub fn colour_model(&self) -> &StoredColourModel;
    pub fn with_colour_model(&self, model: StoredColourModel) -> Result<Self, ColourModelError>;
    pub fn calibrate_colour_model(
        &self,
        views: &[Option<ProjectedImage<'_>>],
        left_out_views: Option<&[bool]>,
        pool: &RegionPool,
        options: &ColourCalibrationOptions,
        progress: &Progress<'_>,
    ) -> Result<(Self, ColourCalibration), ColourCalibrationError>;
    pub fn calibrate_uncalibrated_images(
        &self,
        views: &[Option<ProjectedImage<'_>>],
        pool: &RegionPool,
        options: &UncalibratedImageCalibrationOptions,
        progress: &Progress<'_>,
    ) -> Result<(Self, UncalibratedImageCalibration), ColourCalibrationError>;
    pub fn can_calibrate_uncalibrated_images(&self) -> Result<(), ColourCalibrationError>;
    pub fn drop_colour_model(&self) -> (Self, DroppedColourModel);
    pub fn set_colour_model(&mut self, model: StoredColourModel) -> Result<(), ColourModelError>;
    pub fn colour_model_columns(&self) -> ColourModelColumns;
    pub fn stores_same_colour_model(&self, other: &Self) -> bool;
    pub fn view_direction_figures(&self) -> Option<&ViewDirectionTermFigures>;
    pub fn set_view_direction_terms(
        &mut self,
        columns: &ViewDirectionTermColumns,
    ) -> Result<(), ColourModelError>;
}
impl PointSet {
    // field: pub view_direction_terms: Option<Vec<Option<[f32; 3]>>>
    pub fn view_direction_term(&self, p: usize) -> Option<[f32; 3]>;
    pub fn has_view_direction_terms(&self) -> bool;
    pub fn carry_view_direction_terms(
        &mut self,
        old: &PointSet,
        point_rows: &[Option<usize>],
        edit: PatchFrameEdit,
    );
    pub fn view_direction_term_columns(&self) -> ViewDirectionTermColumns;
}
pub fn carry_view_direction_term(
    term: Option<[f32; 3]>,
    old: &StoredPatchFrame,
    new: &StoredPatchFrame,
    edit: PatchFrameEdit,
) -> Option<[f32; 3]>;

pub struct DroppedColourModel {
    pub calibrated_images: usize,
    pub cameras_with_vignetting: usize,
    pub cameras_with_response: usize,
}
impl ImageSet {
    pub fn colour_model(&self) -> &StoredColourModel;
    pub fn colour_model_in_step(&self) -> Cow<'_, StoredColourModel>;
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

pub fn leave_one_out_medians<T: Float>(values: &[T], order: &mut Vec<usize>, out: &mut [T]);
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
- **The calibration returns the model and its report in one value.** An
  added image's record is judged against the held-out leftover and a
  comparison through the model against the view spread, so a caller cannot
  keep the model and lose them.
- **Too little data is a result, not an error.** A reconstruction with one
  image, or with fewer than two usable points, gets the identity model in state
  `NotCalibrated`; an image the data do not constrain keeps
  `ImageColourRecord::IDENTITY`. An error is for input the calibration
  cannot read (options out of range, a views slice or left-out views of the
  wrong length, no inline keypoints, patch frame columns that disagree with
  the points), for
  a failed read of a photograph, and for a cancel.
- **Two entry points.** `calibrate_colour_model` reads the photographs
  through the photograph cache, as `render_patch_bitmap_column` does, and
  leaves out an image whose photograph cannot be read or is not the size its
  camera says. `calibrate_colour_model_at_views` takes the views, as
  `read_cloud_observations` does, for a caller that holds its photographs
  already. Both take the region pool the caller made for the call, as every
  whole-cloud render does.
- **The left-out views are an argument, not an option.** `left_out_views`
  holds one flag per observation, in the order of the reconstruction's
  tracks, and an observation it marks is a **left-out view**: one the
  calibration does not render, so that it takes no part in the records, the
  vignetting, the responses, the view-direction terms or their figures, nor in
  the per-texel medians the gains are read against, the held-out figures and
  the counts. The result is the one the reconstruction without those
  observations gives, to the bit: they count toward no `min_observations`, and
  a point left with fewer views than a view-direction term needs has none.
  `None` and flags that are all `false` leave nothing out. It is an argument
  because its length is that of the reconstruction, while the options are
  settings that can be stored and given to another one. Flags of another
  length are `ColourCalibrationError::LeftOutViewCount`. The file does not
  record which views were left out.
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
  the other. Its options, `UncalibratedImageCalibrationOptions`, are the joint
  calibration's `min_observations`, `min_texels`, `trim_share` and `sampler`, with their
  defaults and ranges, and not its `max_rounds` and `tolerance_stops`, so no caller can
  set what nothing reads. It shares
  `ColourCalibrationError`, and it has the same two entry points for the
  same reason.
- **The leftover is an argument, not a default.** An added record is kept
  where its standard errors are below the settled calibration's held-out
  leftover, its exposure offset's below the part common to the channels
  and its channel offsets' below the chromatic part, so a caller that has
  no leftover cannot use these functions:
  a leftover that is not finite, which is what a calibration that
  calibrated nothing reports, or is negative, is
  `ColourCalibrationError::HeldOutLeftover`. No fallback figure is
  offered, because a made-up leftover would decide which records are kept.
  The record variance ratio only scales the standard errors reported, so a
  caller whose calibration did not measure it gives `0`; one that is not
  finite or is negative is
  `ColourCalibrationError::HeldOutRecordVarianceRatio`.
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
    None, // No view left out.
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
    UncalibratedImageCalibrationOptions,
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
        held_out_leftover_common_stops: calibration.held_out_leftover_common_stops,
        held_out_leftover_chromatic_stops: calibration.held_out_leftover_chromatic_stops,
        held_out_record_variance_ratios: [
            calibration.held_out_record_variance_ratio_common,
            calibration.held_out_record_variance_ratio_chromatic,
        ],
        view_direction_terms: calibration.view_direction_term.as_ref().map(|figures| {
            SettledViewDirectionTerms::new(&calibration.point_view_direction_terms, figures)
        }),
    },
    &UncalibratedImageCalibrationOptions::default(),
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
  the two cameras of `kerry_park`'s second ground truth keep, beside their
  responses, would reach 1.6 to 10.5 stops of gain, in all six of their
  channels, at a corner that no observation is near. Held, they stay at
  their values at the covered radii: about −0.9 stops at 0.73 on
  `seattle_backyard`, and between +0.06 and +0.25 stops at 0.69 and 0.68 on
  `kerry_park` (measured on 2026-12-15).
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
  On the ground truths of the four checked-in datasets it is 236 on
  `dino_dog_toy`, 207 on `seoul_bull_sculpture`, 205 on `seattle_backyard`,
  and 227 and 210 on the two cameras of `kerry_park`'s second ground truth
  (measured on 2026-12-22).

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
   every exposure offset multiplied by `γ` every comparison the calibration
   makes between views is as it was. The colour test of clearing
   inconsistent colour is not: it weighs a difference of level against
   differences of chroma, and `γ` scales the first and not the second, so a
   different `γ` flags different texels. (The freedom is exact for the exposure offsets and for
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
- **the standard errors of each image's record**, of its exposure offset
  and of each of its channel offsets, in stops, as the calibration that
  fitted the record reported them
  ([The standard errors of a record](#the-standard-errors-of-a-record)): `NaN`
  where they are not known, and for an image that is not calibrated;
- **the calibration record**, a `ColourCalibrationRecord`: the connected
  set of each image, and the point count, observation count, held-out
  leftover in stops and in stored levels, the spread of one view's own
  error
  ([The spread of one view's own error](#the-spread-of-one-views-own-error)),
  the ratios of the variance the half fits' records add to the common and to
  the chromatic part of both
  ([The records' part of the leftover](#the-records-part-of-the-leftover)),
  the figures the view-direction terms were fitted under
  ([The view-direction terms](#the-view-direction-terms)),
  and options of the last joint
  calibration, and the colour test that calibration read through the model
  ([The colour test of a calibration](#the-colour-test-of-a-calibration)).
  It is present exactly when some image is calibrated. Its leftover in
  stored levels is `None` where the calibration that fitted the records did
  not measure it, which is what a version 19 file's record reads as, and its
  colour test is `None` where the calibration read none, which is what a
  version 19 or 20 file's record reads as, as the spread and the ratios are
  there.

A reconstruction that was never calibrated holds
`StoredColourModel::identity`, as does one loaded from a `.sfmr` file older
than version 19, which stores no colour model. A version 19 file stores the
model without the response, and loads with every camera's response the
identity: a coefficient of `0`, a covered level of `0`, not calibrated. No
value of such a file changes meaning, since its records were fitted through
the sRGB decode, which the identity response is. A version 20 file stores
no colour test, and loads with none. `load` reads the model from
the file's `colour_model/` section and `save` writes it there, bit for bit,
at version 23; the model is part of `content_xxh128`
([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#11-colour-model-version-19)).
`StoredColourModel::is_identity` is true where no image is calibrated, no
camera has a vignetting curve or a covered radius, and every camera's
response is the default one.

**Storing a calibration.** `StoredColourModel::from_calibration` takes a
joint calibration's result and `SfmrReconstruction::with_colour_model`
returns the reconstruction with the model replaced:

```rust
let calibration = calibrate_colour_model(&recon, &photographs, None, &pool, &options, &progress)?;
let calibrated = recon.with_colour_model(StoredColourModel::from_calibration(&calibration)?)?;
calibrated.save("scene-calibrated.sfmr".as_ref(), &Progress::none())?;
```

- `from_calibration` keeps the standard errors of each calibrated image and
  stores none for an image the calibration left not calibrated, which
  holds no fitted record, and stores the calibration's held-out leftover in
  stored levels in the record beside the leftover in stops. A calibration
  that calibrated no image is stored as the identity model with no record:
  its leftover is not a number, and a file states a leftover only beside
  records it was measured with.
- `with_colour_model`, and `set_colour_model`, which does the same in place,
  refuse a model that does not hold one record per
  image and one curve per camera (`ColourModelError::Counts`). The value
  `with_colour_model` returns is no longer the file the reconstruction was read from, so it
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

### The view-direction terms

A point's **view-direction term** is three coefficients `b`, in stops, along
the unit vectors of its patch frame's `u` and `v` and along its outward
normal: its patch is `b · d` stops brighter from the unit direction `d` than
the light the term leaves
([formats/sfmr-file-format.md § The view-direction term](../../formats/sfmr-file-format.md#the-view-direction-term)
defines it for a reader of the file).
`calibrate_colour_model` fits the stored terms
([The view-direction terms in the fit](#the-view-direction-terms-in-the-fit)),
and a caller can state its own.
`calibrate_uncalibrated_images` reads them
([The record of an image](#the-record-of-an-image)). Clearing inconsistent
colour, with its option `view_direction_term` on as by default, reads which points have one
and the figures they were fitted under, and solves each point's coefficients
again without the view it judges
([clear-inconsistent-colour.md § The view-direction term](clear-inconsistent-colour.md#the-view-direction-term)).
Two of the functions below describe a term to a person, and the
[track table](../analysis/track-table.md#the-columns) has a column for each; a
third gives what the 3D view draws a patch from another direction by
([gui/patch-rendering.md § View Direction](../../gui/patch-rendering.md#view-direction)).
The rest serve Track View, which draws a point's term as a picture and its tiles
through it
([gui/track-view.md § View Direction](../../gui/track-view.md#view-direction)).
The colour residual takes a point's term off each of its views
([colour-residual.md § The definition](colour-residual.md#the-definition)).
No other operation reads the terms.

The file holds the terms in the colour model's section. In memory they are
in two places:

- **The coefficients are in `PointSet::view_direction_terms`**, beside the
  other per-point columns, `None` for a point whose term is not fitted. A
  `StoredColourModel` is held by the image set and has one entry per image
  and per camera, and every operation on points carries it as it is, so a
  per-point column there would fall out of step with the points. They are
  held as `f32`, so that successive turns of a frame do not add up the
  `float16` rounding, which a save applies once.
- **The figures they were fitted under** (`ViewDirectionTermFigures`) are in
  the calibration record, since they are the whole reconstruction's.
  `view_direction_figures` gives them only where some point has a term, and
  `colour_model_columns`, which a save writes, states them only there: an
  edit that drops the last term leaves them in the record held.

`stores_same_colour_model` says whether two reconstructions hold the same model
and terms as a file stores them: the columns of `colour_model_columns`, and the
coefficients rounded to `float16`. A fresh fit and the same fit read back from a
file differ in the `f32` coefficients they hold, and store the same.

`set_view_direction_terms` replaces the terms and checks the format's rules:
no term on a point at infinity or on one whose frame gives no normal, finite
coefficients as `float16`, and figures in the calibration record where any
point is fitted.

```rust
let model = calibrated.colour_model().with_view_direction_figures(Some(figures))?;
let mut out = calibrated.with_colour_model(model)?;
out.set_view_direction_terms(&columns)?;
```

**The size and the range of a term** are the two numbers a point's term is
described by:

```rust
pub fn view_direction_term_size_stops(coefficients: [f32; 3]) -> f32;

/// `d_j` along the patch's `u`, `v` and normal.
pub fn view_direction_in_patch_frame(
    image_set: &ImageSet, camera: &CameraIntrinsics, patch: &OrientedPatch,
    image: usize, keypoint: Option<[f64; 2]>,
) -> Option<[f64; 3]>;
/// `b · d`.
pub fn view_direction_term_stops(coefficients: [f32; 3], direction: [f64; 3]) -> f64;

pub struct ViewDirectionTermValue { pub stops: f64, pub image_calibrated: bool }
/// One entry per observation of the point, in their stored order.
pub fn view_direction_term_values(
    image_set: &ImageSet, intrinsics: &[Cow<CameraIntrinsics>], view: &PointView,
) -> Option<Vec<Option<ViewDirectionTermValue>>>;
pub fn view_direction_term_range_stops(
    values: &[Option<ViewDirectionTermValue>],
) -> Option<f32>;
pub fn view_direction_term_mean_stops(
    values: &[Option<ViewDirectionTermValue>],
) -> Option<f64>;

pub struct ViewDirectionTermBounds {
    pub reference_stops: f32, pub lowest_stops: f32, pub highest_stops: f32,
}
pub fn view_direction_term_bounds(
    values: &[Option<ViewDirectionTermValue>], reference_observation: i32,
) -> Option<ViewDirectionTermBounds>;
```

```rust
let intrinsics = image_set.all_image_intrinsics();   // once, for many points
let range = view_direction_term_values(image_set, &intrinsics, &view)
    .and_then(|values| view_direction_term_range_stops(&values));
```

- **The size** is the length of the coefficients, `√(b_u² + b_v² + b_n²)`. It
  is the largest value `b · d` takes over all directions and does not depend on
  which way the patch's `u` points. Two directions differ by at most twice the
  size.
- **The range over the views** is the largest less the smallest `b · d_j` over
  the point's views `j`. A term can be large along a direction no photograph
  was taken from, and the range says how much of it the photographs show.
- **The mean over the views** is that of `b · d_j` over the views the range is
  taken over, `None` where there is none.
- **The bounds** are what drawing the patch as seen from another direction
  needs: the value at the reference observation, whose brightness the stored
  bitmap holds, and the smallest and largest value over the views the range is
  taken over and the reference observation, which counts whether or not its
  image is calibrated. So the reference is never outside the other two. There
  are none for a reference of `-1` or one whose image has no pose, and none
  where a bound is not finite. A point of a `PointSet` on its own, which is
  what an upload holds, is read through `PointSet::point_view`.

`view_direction_term_values` gives the `b · d_j`, from which the range is
taken. `d_j` is the direction a calibration fits the term by
([The view-direction terms in the fit](#the-view-direction-terms-in-the-fit)), from one
function, `direction_to_camera`: from the centre of the patch slid onto the
observation's stored keypoint to the camera centre. An observation with no
keypoint is read at the patch centre. `view_direction_in_patch_frame` gives it
for a patch and a keypoint that are not a stored point's, as an edited track's
are, with no term needed, and `view_direction_term_values` calls it.

- **A view of an image that is not calibrated** has a value, since its
  direction is known, with `image_calibrated` false, and the range leaves it
  out: a calibration fits no term to such a view, so it is no evidence of the
  term. The range of a point none of whose images is calibrated is `None`, and
  that of a point with one calibrated view is 0.
- **An image with no pose** gives no direction, so its observation's entry is
  `None`, and so is that of an image the set does not hold.
- **A point with no term, one at infinity and one with no patch frame** have no
  values: the function returns `None`. A term fitted at zero has a value of 0
  in every view.

`PointSet::can_have_view_direction_term` says whether a calibration can fit a
point a term, given enough views: the point is finite, its frame gives a normal
and no constraint holds or ranges it (`PointView::is_held_or_ranged`, which a
caller asks to say that a constraint is the reason). The calibration chooses
its points by it, and the Colour Model panel uses it to count the points that
have none for want of views
([gui/colour-model-panel.md](../../gui/colour-model-panel.md#points)).

**What an edit does to a term.** `carry_view_direction_term` is the one rule,
given the point's patch frame before and after the edit and the kind of edit
(`PatchFrameEdit`, [patch-surface.md](patch-surface.md#interface)).
`PointSet::carry_patch_surface` applies it to every point, whether or not
the value holds a patch surface, so an edit that calls that needs no call of
its own, and `EditedReconstruction::replace_point` applies it to the point
it replaces:

| Change | The term |
|---|---|
| The frame turns, its half-extents keeping their lengths | Turned with it: with `R` the matrix of the unit `u`, the unit `v` and the normal, `b′ = R′⁻¹ R b`, which is `R′ᵀ R b` for perpendicular axes |
| `apply_se3_transform` with a positive scale | Kept: the directions turn with the frame |
| `apply_se3_transform` with a negative scale | The coefficient along the normal changes sign: the directions are negated and the normal is not |
| A half-extent changes length | Not fitted: the patch covers another piece of surface. A relative change under `10⁻⁵` is the rounding of its components |
| A half-extent changes length in an edit that keeps each patch's angular size (`PatchFrameEdit::MovedAtAngularSize`: `bundle_adjust`, `move_camera`, `retriangulate_points`, `refit_points`) | Kept, and turned with the frame |
| The centre moves, the frame staying (`resect_images` among others) | Kept |
| An observation is added or removed, a patch surface or its texels change | Kept: the term describes the patch |
| The point becomes a point at infinity or the reverse, or its frame no longer gives a normal | Not fitted |
| A turned coefficient is 65,520 or more in magnitude, which `float16` rounds to infinity | Not fitted: the file could not hold it, so a value the rule leaves can always be saved |
| A new point (`add_point`), a merged point (`sfm merge`), or a bench commit whose track absorbs other points | Not fitted |
| Points removed, reordered or subset | Each moves with its point |

A move of the centre keeps the term whatever its direction, a move along the
surface among them. Whether a long move along the surface should drop it, and
how long, is a question of
[drafts/view-direction-term-stored.md](../../drafts/view-direction-term-stored.md#when-a-centre-moves-along-the-surface).
A bench commit is compared by its frames alone, so one whose fit moved the
point and scaled its patch with the distance drops the term.

**With the model.** A term belongs to the records it was fitted with, so
`set_colour_model`, and through it `with_colour_model`,
`calibrate_colour_model` and `drop_colour_model`, keeps the terms only where
the new model holds the figures the old one held:
`calibrate_uncalibrated_images` and `with_colour_test` keep them.
`calibrate_colour_model` then replaces the terms of every point by those it
fitted, a point it gave none being not fitted.
`subset_by_image_indices` drops them when it leaves no calibrated image, with
the calibration record.

### Calibrating, storing and dropping the model

Three methods of `SfmrReconstruction` change what a reconstruction holds,
each returning a new reconstruction and leaving the input as it is, as the
other operations that replace a whole part of a reconstruction do
(`to_patch_surfaces`, `drop_patch_surfaces`). They are on the
reconstruction rather than in the edit layer because, like those, they
replace a part of the value as a whole, and the edit layer holds edits of
points; the viewer runs `to_patch_surfaces` and `drop_patch_surfaces`, and
these three, as bulk edits on a worker and commits each result as one
version, all but
`calibrate_uncalibrated_images` through the ops
of the same subjects ([../../ops.md](../../ops.md#the-ops)). The binding,
`sfm xform` and the viewer call these and nothing else.

```rust
let views: Vec<Option<ProjectedImage<'_>>> = /* one per image */;
let (calibrated, report) =
    recon.calibrate_colour_model(&views, None, &pool, &ColourCalibrationOptions::default(), &progress)?;
println!("{} rounds, leftover {:?} stops", report.rounds, report.held_out_leftover_stops_rgb);

// Later, with images added or reset to not calibrated:
let (added, outcomes) =
    later.calibrate_uncalibrated_images(&views, &pool, &UncalibratedImageCalibrationOptions::default(), &progress)?;

let (plain, dropped) = added.drop_colour_model();
println!("{} images were calibrated", dropped.calibrated_images);
```

- **`calibrate_colour_model`** runs `calibrate_colour_model_at_views` and
  stores its result with `StoredColourModel::from_calibration`, which
  replaces whatever model the reconstruction held, then reads the colour
  test through that model from the same views, with the same views left out,
  and stores it in the calibration record
  ([The colour test of a calibration](#the-colour-test-of-a-calibration)). It returns the
  `ColourCalibration` beside the reconstruction as the report of what was
  done: the images calibrated, the held-out leftover per channel with its
  common and chromatic parts and in stored levels, the view-direction terms
  with their figures, which it stores with `set_view_direction_terms`, the
  rounds of the fit on
  every point and whether that fit met its tolerance (`converged`), each
  camera's curve and covered radius and its response and covered level in
  its model, why each camera that keeps no vignetting keeps none
  (`camera_vignetting_reasons`, [What is kept](#what-is-kept)) with the
  figures its curve was judged by, why each camera's response that is not
  calibrated was left so (`camera_response_reasons`) with the standard
  error of each fitted response, how many passes judged them
  (`keep_passes`), and the counts. The report's
  `Values` ([../../params.md](../../params.md)) are the values of the op
  `calibrate_colour_model`, as its options are the op's params, so every surface names
  them alike. In them an entry per image or per camera carries its index, and a figure
  that is `NaN` in the struct because nothing was there to measure is `null`; an infinite
  standard error stays infinite. The calibration itself takes a reconstruction with no
  patch frame or no posed image, and calibrates no image of it; the op refuses one with
  `calibrate_colour_model_preconditions`.
- **`calibrate_uncalibrated_images`** takes its settled calibration from
  the model the reconstruction holds: the model, the calibration record's
  connected sets, its held-out leftover and the ratios of the records' part
  of it, and the points' view-direction terms. It runs
  `calibrate_uncalibrated_images_at_views` and stores the result with
  `StoredColourModel::with_newly_calibrated_images`, and returns the
  `UncalibratedImageCalibration` as its report. Where it calibrated an
  image it reads the colour test again through the model with the new
  records and stores it in place of the one the record held; where it
  calibrated none, the model and its test are the ones given. A model with no calibrated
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
  [Which records are kept](#which-records-are-kept)). The report's `Values` and the
  options are those of the op `calibrate_uncalibrated_images`, as the joint calibration's
  are of its op. The operation takes a model whose every image is calibrated, and gives it
  back; the op refuses it, with `calibrate_uncalibrated_images_preconditions`.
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
  calibrations' phases and counts are those of the functions they run, in
  the first seven eighths of it, then, where the test is read, the phases
  `read noise floors` and `read null views` of reading it, in the last
  eighth: on `dino_dog_toy`'s ground truth the joint calibration takes 9.4 s
  and reading the test 2.2 s.
- **What is stored round-trips.** The stored model goes through
  `to_columns` on a save, so a save and a load give back every value of the
  section bit for bit.

`StoredColourModel::with_newly_calibrated_images` is the stored form of a
calibration of the images that were not calibrated, made from the stored
model that calibration was settled on:

- the model is the calibration's: every calibrated record, every curve and
  every response of the stored model bit for bit, with each newly
  calibrated record added;
- the standard errors of a newly calibrated image are the ones the
  calibration reported, those of an image calibrated already are the
  stored model's, and an image left not calibrated has none;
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

### The colour test of a calibration

Clearing inconsistent colour judges a view against three figures read from
the whole reconstruction through its colour model: the noise floors of the
expected error, the bar on `q` and the minimum region
([clear-inconsistent-colour.md](clear-inconsistent-colour.md)), together the
**colour test**. The masked-plane normal decides a calibrated image's
visibility bits with the same test
([../bench/masked-plane-normal.md § The colour rule](../bench/masked-plane-normal.md#the-colour-rule)).
Reading it renders every view of every point three or four times, and needs
the photograph of every image a point observes, which a caller that decodes
only one track's images does not have. So a calibration reads it once, from
the photographs it already holds, and the colour model stores it in its
calibration record (`ColourCalibrationRecord::colour_test`, a
`StoredColourTest`;
[formats/sfmr-file-format.md § The colour test](../../formats/sfmr-file-format.md#the-colour-test)).

```rust
let (calibrated, _) = recon.calibrate_colour_model(&views, None, &pool, &options, &progress)?;
let test = calibrated.colour_model().colour_test(); // Some(&StoredColourTest)
// Clearing inconsistent colour at its defaults judges by it, with no test read:
let (cleared, report) = clear_inconsistent_colour_at_views(
    &calibrated, &views, None, &pool, &ClearInconsistentColourOptions::default(), &progress,
)?;
assert_eq!(report.bar, test.unwrap().bar.unwrap_or(f32::INFINITY));
```

- **What is read.** The test clearing inconsistent colour reads at
  `ClearInconsistentColourOptions::default()`, from the reconstruction
  holding the model just fitted, with the views and the left-out views the
  calibration was given:
  the same function on the same inputs, so the stored figures are those a
  run of the step over the calibrated reconstruction with the same
  photographs and left-out views reads, to the bit. It holds the settings it
  was read at (among them whether the views were compared through the points' view-direction
  terms) and
  the patch resolution of its tiles, its null source and counts, and
  whether its floors were fitted.
- **When none is read.** Where some calibrated image has no view, a test
  read from the others would not be the one every calibrated image's
  photograph gives, so the record stores none (`colour_test` `None`); and a
  reconstruction the step cannot run on (no inline keypoints) gets none.
  `StoredColourModel::colour_test` reads it and
  `StoredColourModel::with_colour_test` replaces it.
- **Who reads it.** Clearing inconsistent colour, and the masked-plane
  normal through `EditedReconstruction::base_colour_test`, judge by the
  stored test where it was read at the settings they judge at and at the
  reconstruction's patch resolution, and read their own otherwise: a
  reconstruction that stores none (a file older than `.sfmr` version 21, a
  calibration that read none), a call at other settings, or a patch
  resolution changed since. Where the model stores none, each reads the test
  as it did before the model stored one.
- **What makes it stale, and what does not.** The test is read through the
  model's records and curves, so a calibration that changes them reads it
  again: `calibrate_colour_model` always, and
  `calibrate_uncalibrated_images` where it calibrated an image. An edit of
  observations or points (a point removed, an observation retired by
  clearing inconsistent colour, a normal or a patch surface measured) keeps
  it, with the rest of the model: the bar is a far quantile over the views
  of every point, which a few changed points do not move, as the
  masked-plane normal already took it from the unedited base for that
  reason. So a second run of clearing inconsistent colour at the defaults
  judges by the same bar as the first, where reading the test again would
  read it from a population without the views the first retired. The
  operations that rearrange images and cameras keep it as they keep the
  leftover. A caller that hands a model of its own to `clone_with_changes`
  states the test with it.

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
| `load` of a version 21 or 22 file | The model the file stores, and the points' view-direction terms |
| `load` of a version 20 file | The model the file stores, with no colour test in the calibration record and no point with a view-direction term |
| `load` of a version 19 file | The model the file stores, with every camera's response the identity (a coefficient of `0`, a covered level of `0`, not calibrated) and the calibration record's leftover in stored levels not measured (`None`) and no colour test |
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

The tables and figures of this section, but for those of
[The view-direction terms in the fit](#the-view-direction-terms-in-the-fit),
were measured by a calibration that fits no view-direction term, as this one
does where no point has one. What the terms change of the leftovers, the
records, the rounds and the time is measured in that section.

### What is used

1. **Points.** Every point that has a patch frame and at least
   `min_observations` observations in images whose photograph is to hand. An
   observation that is left out is not counted here or read below.
2. **Tiles.** Each such observation is rendered at its stored keypoint, at
   the reconstruction's patch resolution, with `options.sampler`, through
   the point's measured surface with the observation's stored visibility
   bits where the point has one, and on the flat square otherwise
   (`render_observation_tile`).
3. **Texels.** Each view has its **own texels** at a point, which are the
   texels the calibration reads of it. A view **sees** a texel where its
   tile carries data there and the sample has a position on the photograph:
   for a measured point, where the observation's visibility bit is set. A
   texel is a view's own where the view sees it, at least
   `min_observations` of the point's views see it, and the photograph is
   clipped under the sample in none of the views that see it. A view left
   with fewer than `min_texels` texels of its own is not used at the point.
   The views that see each texel are then counted again without it, which
   can take a texel from the views that are left, and this repeats until no
   view is taken out. A point left with fewer than `min_observations` views
   is not used. `common_texel_count` sums, over the points with enough
   views, the texels at least `min_observations` of the point's views see,
   each texel once, and `clipped_texel_count` those of them that are
   clipped in a view that sees them.

   - **A texel one view does not see stays in the views that see it.**
     What a view says about its photograph is in the texels it sees,
     compared with the point's other views that see the same texels.
     Whether a view sees a texel is stated per observation, so a texel that
     an occluder hides in one view is still the same surface in the others.
     A rule that keeps only the texels every view of a point sees drops
     such a texel from all of them. Measured on 2026-12-16 on a copy of
     `dino_dog_toy`'s ground truth in which every point has a measured flat
     surface and a 12 × 12 block of its 24 × 24 texels is cleared in one
     view, 1.3% of the visibility bits: that rule reads 25.1% fewer texels
     than with no bit cleared (7,089,482 for 9,468,325, a texel counted
     once for each view it is read in), uses 3 points and 30 observations
     fewer, and fits records 0.0025 stops rms from those it fits with no
     bit cleared. With each view read on its own texels the calibration
     reads 1.4% fewer (9,358,029 for 9,490,008), uses every point and 3
     observations fewer, and fits records 0.0007 stops rms from those with
     no bit cleared. On `seoul_bull_sculpture`'s second ground truth, whose
     points have between four and five views on average, with an 8 × 8
     block cleared (2.3% of the bits), the first rule reads 11.2% fewer
     texels (579,808 for 652,654) and moves the records by 0.0035 stops
     rms, and the calibration 3.8% fewer (628,624 for 653,228) and
     0.0014.
   - **Why `min_observations` views for a texel.** A texel that fewer
     views see would be compared across fewer views than a point may have:
     with the default of 3, a texel two views see would be read as a point
     of two views is, which the option rules out. So at a point of exactly
     `min_observations` views, a texel one of them does not see is read in
     none of them. That is why `seoul_bull_sculpture` above loses 3.8% for
     2.3% cleared; with two views enough for a texel it loses 2.3% and its
     records are 0.0012 stops rms from those with no bit cleared, for
     0.0014.
   - **Clipping is taken per texel, not per view.** By the argument of the
     first bullet a clipped sample speaks against its own view only, and
     the other views could keep the texel. Measured on 2026-12-16, when a
     pixel at `0` was clipped too, that
     keeps much more: on `dino_dog_toy`'s ground truth the calibration
     would read 12.95 million texels, a texel counted once for each view,
     where it reads 9.49 million. The texels it adds are those that some
     view of the point stores at `0` or `255`, which the other views store
     near the top of their own range, and they change what the responses
     are fitted on. On `kerry_park`'s first ground truth the covered levels
     rise from 227 and 211 to 246 and 245, the curves' values there go from
     −2.76 and −2.46 stops to −3.93 and −4.15, `z` falls from 15.6 and 15.8
     to 10.0 and 11.1, the records move by 0.06 stops rms, and the held-out
     leftover rises from 0.183, 0.183 and 0.210 stops to 0.189, 0.189 and
     0.219, and from 3.88, 4.10 and 4.65 stored levels to 4.08, 4.35 and
     4.80; its second ground truth goes the same way, `z` from 11.8 and
     12.1 to 8.2 and 8.7. On `seattle_backyard`'s ground truth it goes the
     other way: 275 points are used for 263, and the leftover falls from
     2.04, 1.98 and 1.48 stored levels to 1.79, 1.80 and 1.45. On
     `dino_dog_toy`'s ground truth `z` rises from 9.60 to 10.05 and the
     leftover in red from 0.138 to 0.141 stops. Whether texels that near
     the top of the range are good data for a response of one coefficient
     has not been judged, so a clipped texel stays out of every view
     ([drafts/colour-model-response-term.md](../../drafts/colour-model-response-term.md#choices-that-can-still-be-overruled)).
   - **On the nine checked-in reconstructions a view lacks a texel only at
     the edge of its photograph**: none of them holds a patch surface, so
     no visibility bit is cleared, and each view's own texels add 0.04% to
     1.1% to the texels read. Against the rule that keeps the texels every
     view sees, measured on 2026-12-16, each calibration uses the same
     points and observations, its records differ by 0.0002 to 0.0014 stops
     rms and by 0.006 at most, every camera keeps its vignetting under
     both and every response is calibrated or not under both. Two figures
     move by more than the records do. `seattle_backyard`'s ground truth,
     whose camera's leftover in stored levels is lower with the response
     by 0.006 of a level under that rule, so that it is refused there for
     `z`, is higher by 0.011 here and is refused by condition 2
     ([What is kept](#what-is-kept)). And the `p` of the vignetting of
     camera 0 of `kerry_park`'s first ground truth is 0.016 for 0.044,
     with 1,138 texels more in 1.85 million and a curve that differs by
     0.0003 stops: its `F` is read from a covariance of three values over
     eight refits, which a small change of the data moves. Neither comes
     from the fits' tolerance: with the tolerance a hundredth of the
     default each rule gives its own reading again, a `p` of 0.015 and of
     0.043, and a response refused by condition 2 and refused for `z`. The
     demo scene's views all see every texel of their points, and its
     calibration is the same to the bit.
   - **Which measurements in this spec are of the calibration as
     described here**: those dated 2026-12-17; and of those dated
     2026-12-16, the ones in this section, in
     [The response regressor](#the-response-regressor), in the table of
     rounds of [The fit](#the-fit), in the table of the vignetting of
     [What is kept](#what-is-kept), in
     [The held-out leftover](#the-held-out-leftover) the figures of
     `seoul_bull_sculpture`'s first ground truth, the response table but
     for its ranges of `z`, and the leftovers under it, and in
     [Implementation notes](#implementation-notes) the comparison to the
     bit. The others were made with every view read on the texels all the
     views of its point see, and their figures differ from this
     calibration's by what the comparison above shows. Every measurement
     dated before 2026-12-22 was also made with a pixel at `0` in any
     channel clipped, as one at `255` is; the tables and figures dated
     2026-12-22 are of the rule below, and
     [clear-inconsistent-colour-measurements.md](clear-inconsistent-colour-measurements.md#a-pixel-at-0-read)
     compares the two rules.
4. **Clipping** is read on the photograph, not on the tile, since the
   sampler's blending moves a clipped value off the limit. A sample is
   clipped where any full-resolution pixel under its footprint is
   `255` in any colour channel, the pixel rule of the glossary's clipped
   share. The footprint is the axis-aligned box one grid pixel maps to about
   the sample's position, with half extents `(|J00| + |J01|) / 2` and
   `(|J10| + |J11|) / 2` for the tile's Jacobian `J` in image pixels per
   grid pixel, and never less than half a pixel, which makes it the two by
   two pixels a bilinear read takes (`source_clipped_samples`).

   A stored `255` may stand for any larger value, so it says nothing of how
   bright the surface is. A stored `0` is read as it is, since there is
   no negative amount of light for it to stand for. In a dark pixel it is
   about as close to the true value as a stored `1` or `2` is. In a strongly
   coloured pixel, such as a saturated green whose blue is `0`, it can stand
   for a value below `0` after the camera's colour conversion, by an amount
   the photograph does not say; the pixel's other channels still hold their
   values, and leaving the pixel out loses them. The colour test and the
   colour residual read such a pixel too
   ([colour-residual.md § The definition](colour-residual.md#the-definition)
   says what a zero gives where a logarithm is taken). What a pixel at `0`
   changes is measured in
   [clear-inconsistent-colour-measurements.md](clear-inconsistent-colour-measurements.md#a-pixel-at-0-read).

### The gain of a view

Per channel, with every view first read through the model so far (each
texel decoded, divided by the response of the view's camera at the texel's
brightest stored value, and divided by the view's record and vignetting):
the gain `a` that maps the view's linear values `x` onto `t` over the
view's own texels, `t` being the per-texel median of the point's other
views that have the texel as their own, by least squares,
`a = Σ x·t / Σ x²`. It is fitted three times, the second and third over the
`trim_share` of those texels with the smallest `|t − a·x|` of the fit
before. A texel is read in a view only where another view has it too. Every
own texel is such a texel in a fit on the views the render kept, since
`min_observations` is at least 2; in a refit that leaves a group of
photographs out ([What is kept](#what-is-kept)) a texel can be left with
one view, and is then read in none. A view with no texel to read has no
gain. The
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

to which a calibration with view-direction terms adds `b_p · d`, equal in the
three channels
([The view-direction terms in the fit](#the-view-direction-terms-in-the-fit)).
Here `s_p,ch` is one term per point and channel, the surface's own level, `n`
the number of the point's views that have a gain, the radius powers
averaged over the view's own texels, `δb_k` the increment of the
coefficient of camera `k`'s response, where the fit holds that camera's
response, and `φ_ch` the view's **response regressor**
([below](#the-response-regressor)). The fit is
iteratively reweighted least squares with a Huber loss: three weighted
solves, each row's weight `1` where its residual is within `1.345` robust
standard deviations of the residuals and that bound over the residual's size
beyond. The robust standard deviation is `1.4826` times the median absolute
deviation from the median, taken per channel.

**One system or three.** A fit that holds no camera's response and no
view-direction term solves the
three channels as three systems, which share no unknown once each image's
unknown is `u_i,ch = Δt_i + c_i,ch`
([Implementation notes](#implementation-notes)), and gives the same numbers
to the bit as a model without the term. A response coefficient is one
number for the three channels, as a point's view-direction coefficients are,
so a fit that holds either solves the three
channels as one system: a block of unknowns per channel, one per image and
three per camera, and after the three blocks one coefficient per camera
whose response is fitted. Its rows are the fit's rows once per channel, the
point terms are still one per point and channel, and the Huber weights take
their scale per channel.

The fit runs in **rounds**. Each round reads every gain again through the
model so far, fits an increment, adds it and recentres. A fit stops after
the round that changes no exposure offset, channel offset, vignetting
value (at half the corner radius and at the corner) or response value (at
the camera's covered level, `log2 w_k(M_k)`), and nothing a view-direction
term says of a view against the mean of its point's, by `tolerance_stops` or
more,
and after `max_rounds` at the latest. A fit that stops on its tolerance is
**converged**; one that reaches the cap without meeting it returns its last
round's model and is flagged as not converged. A fit that holds a response
and starts from the identity does not stop on its first round, whatever
that round changes: through the identity model every view of a point by
one camera has the same response regressor
([below](#the-response-regressor)), so the first round cannot move that
camera's coefficient, and a first round that changes nothing by the
tolerance says nothing of the response. Rounds are needed because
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
  as without it. A calibration in which no response is a candidate
  therefore still equals the calibration that fits no response to the bit
  ([What is kept](#what-is-kept)), and `dino_dog_toy`'s, `seoul_bull_sculpture`'s
  and `seattle_backyard`'s ground truths give the same model, records and
  figures in stops as before the hold.
- **What a held fit ends on.** From round 7 the round is a continuous
  function of the model (the medians, the Huber weights and the regressors
  still follow it; the choice of texels, the one step that jumps, does
  not), and the fit ends where a round over the texels of round 6 adds
  nothing. Those texels were chosen through the model of round 6, so a fit
  still moving then ends a little short of where trimming afresh would
  take it. Measured on 2026-12-15 on the fits that run past six rounds and
  converge both ways: `seattle_backyard`'s solve file's fit on every point
  ends at a coefficient of −4.133 with the hold and −4.186 without, 0.03
  stops at its covered level and a fourteenth of its standard error;
  the slow half fit of its ground truth at −2.795 against −2.845; and
  `kerry_park`'s first ground truth's half fits within 0.002 of each
  other.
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
  `converged` says whether the fit on every point that gave the model
  converged; `sfm xform` and the viewer say so where it did not. The fits
  that decide a response are the half fits with the responses, the fit of
  the candidate terms on every point and the refits; the last two decide a
  camera's vignetting as well, which is not kept where one of them did not
  converge. Where the model returned is a
  fit run after them, because the terms kept are not those of the last
  pass's fit (an image is not calibrated, or the second pass dropped a
  term), and that fit holds a response and does not
  converge, every response kept is refused with `NotConverged` and the
  model is fitted again with no response
  ([What is kept](#what-is-kept)), so a response is never kept on a fit
  that did not converge. A fit with no response that ends on the cap is
  returned as it is, with `converged` false.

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

**The factor where the views of a point have different texels** is the
same `(n − 1) / n`, with `n` the number of the point's views that have a
gain. It is then right on average over the point's views and not for each
one. At a texel `t` that `n_t` views have, view `j` is compared with the
mean of the `n_t − 1` others, so to first order in the offsets

```
y_j = a_j − Σ_u c_ju · a_u        over the other views u,   Σ_u c_ju = 1
```

with `c_ju` the sum, over the texels of view `j` that view `u` has too, of
the texel's weight in the gain over `n_t − 1`. Whatever the texels, a view's
`y` moves one for one with its own offset and by minus one in all with the
others'. The fit reads `κ · y_j = s_p + a_j`. Give one view an offset `a_j`
and the others none: then `y_j = a_j` and `y_u = −c_uj · a_j`, the point's
term takes the mean of the scaled rows, and the fit puts view `j` at

```
κ · a_j · (n − 1 + C_j) / n        C_j = Σ_u c_uj
```

from the point's mean, where it is `a_j · (n − 1) / n`. `C_j` is how much
the other views' targets lean on view `j`. So with `κ = (n − 1) / n` a round
takes `(n − 1 + C_j) / n` of the offset.

- **Where every view has the same texels** each `c` is `1 / (n − 1)`,
  `C_j = 1`, and the round takes all of it: the case above.
- **Whatever the texels, the `C_j` of a point's views sum to `n`**, because
  each view's `c_ju` sum to 1. So the share a round takes averages 100%
  over the point's views: a view the others lean on more than evenly is
  overshot, one they lean on less falls short, and the next round takes
  what is left. For three views of which the third has half the texels,
  which a point can have where two views are enough for a texel
  (`min_observations` of 2, or a refit that leaves a group out), `C` is
  `5/4`, `5/4` and `1/2`, and a round takes 108% of an offset of the first
  or the second view and 83% of one of the third.
- **No factor per view does better for every set of offsets.** The form
  holds exactly only where `κ_j + κ_u · c_uj = 1` for every pair of views,
  `n (n − 1)` conditions on `n` numbers. A factor from each view's own
  texels was set aside: dividing a view's `y` by the mean of
  `n_t / (n_t − 1)` over its texels makes the scaled `y` the view's offset
  from a mean of the views it was compared with, texel by texel, but every
  round then falls short wherever a texel has fewer views than the point:
  95% and 81% in the example, and 75% for nine views that share their
  texels in three disjoint groups of three, where `(n − 1) / n` takes 100%
  of each view's. In the test of six-view points of which three views have
  a sixteenth of the texels, the fit ends in three rounds with
  `(n − 1) / n` and in five with no factor.
- **How far a round can overshoot.** A texel has `min_observations` views
  or more, so with the default of 3 no `c` is over `1/2`, `C_j` is at most
  `(n − 1) / 2` and a round takes at most `1.5 · (n − 1) / n` of an offset,
  which would need every other view to be compared with view `j` and one
  more on all its texels. In a refit that leaves a group of photographs
  out a texel can be left with two views
  ([What is kept](#what-is-kept)), and the bound there is `2 (n − 1) / n`.

**The rounds on the checked-in ground truths**, with the default options:

| Ground truth | Fit on every point | Half fits with the responses |
|---|---|---|
| `dino_dog_toy` | 6, with the response it keeps (3 with none) | 6 and 6 |
| `seoul_bull_sculpture` (first) | 3 | 6 and 3 |
| `seattle_backyard` | 4 | 13 and 7 |
| `kerry_park` (first) | 7, with the responses it keeps | 7 and 7 |
| `kerry_park` (second) | 6, with the responses it keeps | 7 and 7 |

Every fit of these calibrations converges, the fit of the candidate terms
on every point and its refits included
([What is kept](#what-is-kept)). On `seattle_backyard` and on
`seoul_bull_sculpture` the response is refused before the passes, which
hold none. The
half fit of `seattle_backyard` that takes 13 rounds puts its coefficient at
−2.773; that response is not kept. The rounds are slowed through the
trimmed gain: before the hold, with a `trim_share` of 1, the same three fits
of `seattle_backyard` took 7, 4 and 7 rounds.

#### The response regressor

`φ` is what multiplies the increment of a camera's coefficient in the
fitted form: to first order, reading a view through a coefficient larger by
`δb` lowers its `y` by `δb · φ`. Per view and channel, over the texels `t`
of the point that two or more of its views have, whether or not the view
has them itself:

```
c_t,ch  = the median, over the views of the point that have t, of their values at t in the common colour space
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
- **Why over every such texel, and not only those the trimmed gain kept.**
  Which texels a trimmed pass keeps depends on the view's own noise, so a
  regressor taken over them follows the view's own deviation, which is the
  bias the median of all the views avoids. Taken over the kept texels, the
  fit on `seattle_backyard` started with a coefficient of the wrong sign and
  its rounds did not settle.
- **Why over the texels of every view, and not only the view's own.** A
  view's `y` is its own level less that of the views it is compared with,
  so a larger coefficient moves it by the view's `φ` less the mean `φ` of
  those views, both taken over the texels the view is read on. The fit
  reads that difference from the rows: the point's term takes the mean of
  its views' `δb · φ`, and what is left to a view is `δb` times its `φ`
  less the point's mean `φ`. With one set of texels for every view of the
  point, two views of one camera with equal records have equal regressors
  and the difference is zero, as the true change is. With each view's
  regressor over its own texels, a view that lacks a bright part of the
  tile has a smaller `φ` than the others of its point, and the fit reads
  the difference as evidence on the coefficient, though that view's `y`
  changes by nothing of the kind: it is compared on its own texels only.
  The regressor over every texel is the first-order change where every
  view has every texel, and elsewhere it differs from it by what the
  texels a view lacks would add, which the rounds take up as they take up
  the higher orders. Measured on 2026-12-16 on the nine checked-in
  reconstructions, where the views differ only at the edges of the
  photographs and each view's own texels add 1.1% at most to the texels
  read:
  with the regressor over each
  view's own texels the pair of half fits with the responses takes 10 and
  9 rounds on `seoul_bull_sculpture`'s first ground truth, 8 and 8 on its
  second and on its solve file and 7 and 7 on `dino_dog_toy`'s ground
  truth, where with the regressor over every texel they take 6 and 3, 5
  and 5, 6 and 6, and 6 and 6, which are the rounds of the calibration
  that keeps only the texels every view sees. The two give every camera
  the same verdict, each `z` within 0.4 of the other's
  (`seattle_backyard`'s solve file, 6.2 for 5.8; 0.1 on the others) and
  each channel's held-out leftover within 0.001 stops.
- **A view past the covered level** enters as the curve applies: `m̂_t` is
  held at `M_k`, where `q` stops growing.

### The view-direction terms in the fit

A patch does not look equally bright from every side, and an image sees each
patch from one direction. A calibration that knows nothing of the direction
puts part of that variation into the records: an image that sees most of its
patches from their darker side is given a lower exposure offset. The joint
calibration therefore fits each point's **view-direction coefficients** `b_p`
together with the records and the curves, as unknowns of one system. The code
is in
[colour_model/fit.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/fit.rs)
and
[colour_model/direction_prior.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/direction_prior.rs).

**The system.** With `d` the unit direction from the patch centre to the
view's camera, along the patch's unit `u`, unit `v` and outward normal, the
fit of a round is the one of [The fit](#the-fit) with `b_p · d` added to every
channel, and its cost is

```
Σ over rows and channels of  w · residual²   +   3 λ · Σ_p |b_p|²
```

under the Huber weights `w`. The three channels share `b_p`, so they are one
system. A point's three levels `s_p,ch` and its `b_p` are eliminated from it,
which leaves the images, the cameras' curves and the responses as the unknowns
the conjugate gradients solve for. A round fits the whole `b_p` and not an
increment of it: where the gains were read with a term divided out, what that
term says of the view is added back to its row.

**The shrinkage** is `λ = T / τ²`, the variance of one view's gain about its
point's level and term over the variance of a coefficient between points, with
`T = η² + k s²/n` at the median view. It is the least-cost form of a normal
prior on the coefficients: zero mean, one variance `τ²` for all three. Being
one number for the three axes, it does not depend on which way the patch's `u`
axis points. There is one term `λ|b_p|²` per channel because each channel's
sum of squares is one reading of the same `b_p`, whose common error the three
channels share.

**Which points have a term.** A point has one where it has a patch frame that
gives a normal, is not at infinity, is not held or given a range by a
constraint, and has at least four used views (`MIN_TERM_VIEWS`) of images the
fit holds, not all from one direction. It is the rule of the term that
clearing inconsistent colour fits, read on the calibration's own views. Only
these points' terms are divided out of the gains, counted, and stored. A
rerun of the fit that leaves a group of photographs out
([What is kept](#what-is-kept)) keeps the choice made on all of them.

A point of four views has four gains for its level and its three
coefficients, and nothing left over to check them by. The shrinkage settles
what the views do not determine: it adds `λ` to each diagonal element of the
coefficients' system, which therefore has one solution whatever the
directions are, and a component the views say little of stays near zero. The
count of views asked for is stored with the terms, as `min_views`.

**The other points' coefficients are eliminated too, and then not kept.** A
point of two or three views has too few to say what its coefficients are, but
its patch looks different from each side as much as any other's. Fitted with a
level alone, its views would be taken to err by the noise of a reading,
0.02 stops on `seattle_backyard`, where a coefficient has a spread of a stop
between points, and these points would outweigh the ones that have
terms. Eliminating `b_p` under the prior gives the views of the point the
covariance they have, `T I + τ² D Dᵀ` with `D` their directions, so
that what they say along the directions counts for little. It leaves the
chromatic part alone, which a lower weight for the point would not. Nothing is
reported for such a point: it is not fitted in the file, its coefficients are
zero, and it is in no figure.
In a simulation in which the points of fewer than six views had no term, with
the views and directions of the four ground truths, the
measured `τ` and `η` below, records and coefficients drawn at random and the
fit's Huber weights, the exposure offsets came out this far off, as a standard
deviation in stops over the images (the range of four draws, measured on
2026-12-24):

| Views and directions of | These coefficients eliminated | A level alone fitted to these points |
|---|---|---|
| `seoul_bull_sculpture`, second | 0.005 to 0.026 | 0.011 to 0.035 |
| `seattle_backyard` | 0.008 to 0.012 | 0.009 to 0.050 |
| `kerry_park`, first | 0.014 to 0.015 | 0.013 to 0.014 |
| `dino_dog_toy` | 0.007 to 0.012 | 0.008 to 0.021 |

The views of a
point at infinity share one direction, so its coefficients change nothing.

**The figures** `η`, `η₀`, `τ` and `k` are read by `DirectionTermModel::fit`,
as [clear-inconsistent-colour.md § The view-direction term](clear-inconsistent-colour.md#the-view-direction-term)
defines them, on the points that have a term and at least six used views with
a gain (`MIN_FIGURE_VIEWS`). It reads each view's gain as that step does:
the median over its texels of the base-2 logarithm of its light over the
per-texel median light of its point's views. The gains are held-out ones: a
point's views are read through the records of the half fit that did not see the
point, with no term divided out. A record's error is part of such a gain, and
its variance in that half fit is taken out of `η²`. The coefficients
themselves are fitted to the gains the records are fitted to
([The gain of a view](#the-gain-of-a-view)), since they are unknowns of the
same rows.

The figures ask for more views than a term does because of how they are read.
`η` comes from the error of each view against the fit to the point's other
views, and `τ` from coefficients fitted with no shrinkage. With six views a
fit has five gains for its four unknowns; with four or five it has no gain to
spare, and its errors would say more of the prior than of the photographs.
The points of four and five views have terms under figures they had no part
in. The median view of `T` is that of the points the figures are read from.

**The figures and the fit agree.** The figures depend on the records, and the
records on `λ`. The calibration first runs the pair of half fits with no term
and reads the figures from it. It then fits the pair again under the `λ` they
give, each half fit from its last model, and reads them again, until the next
change of `λ` would be at most 2% (`SHRINKAGE_TOLERANCE`), eight times at most
(`SHRINKAGE_ROUNDS`). The figures are medians over the views, and can jump
between two values where `λ` passes one; so each time a step goes back on the
one before, the steps from then on are half as long in `log λ`, and they close
in on the value where the figures jump. The pair with the responses, the fits on every point and the
refits of the passes run under that `λ`, and it is settled again, from where it
is, on the pair that holds the terms kept. Every step is a function of the
photographs and the options, so two runs give the same bits.

**Where no point has a term.** Where the first pair's figures give none (fewer
than twenty points have the views they are read from, `τ²` comes out zero, or
`η²` is not below `η₀²`), no fit holds a term and the calibration is, to the
bit, the one that knows no direction. `view_direction_term` is then `None`, as
it is where no image is calibrated.

**What the data do not determine.** Move one vector `a` from every point's
coefficients to the images, adding to each image's exposure offset what
`a · d` comes to in it. Where every patch in an image is seen from one
direction in its own frame, as on one flat wall far from the camera, every
view is predicted as before. The prior decides there: the cost is least where
the coefficients sum to zero, so the shared part is in the records. With
`λ > 0` the system then has no freedom but the records' own gauge, one
constant per channel and connected set, and
[recentring](#the-gauge) fixes that as it does without terms. In a scene whose
patches face many ways most of the freedom goes, and the data say how much of
the shared part is the patches'.

**Outliers.** The Huber weights are the only thing that bounds a view, as for
the records. A highlight on one view of six bends its point's coefficients.

**Measured** with the default options on copies of the ground truths on
2026-12-23, with a term at the points of six views or more and at no other.
`η`, `η₀` and `τ` are in stops, and the exposure offsets' changes
are against the calibration that fits no term:

| Ground truth | Points with a term, of those used | `η` | `η₀` | `τ` | `k` | Exposure offsets move, median / largest |
|---|---|---|---|---|---|---|
| `seoul_bull_sculpture`, second | 73 of 253 | 0.041 | 0.066 | 0.189 | 1.42 | 0.037 / 0.081 |
| `seattle_backyard` | 180 of 275 | 0.022 | 0.062 | 0.992 | 1.84 | 0.055 / 0.123 |
| `kerry_park`, first | 233 of 380 | 0.094 | 0.138 | 0.264 | 1.81 | 0.034 / 0.287 |
| `dino_dog_toy` | 1020 of 1231 | 0.069 | 0.162 | 0.403 | 1.76 | 0.099 / 0.326 |

Without terms → with them, the leftovers and spreads in stops, `ρ` as common /
chromatic, the rounds of the fit on every point, and the seconds of rendering
and calibrating with the photographs decoded (the better of two runs):

| Ground truth | `κ_c` | `κ_x` | View spread, common | View spread, chromatic | `ρ` | Rounds | Seconds |
|---|---|---|---|---|---|---|---|
| `seoul_bull_sculpture`, second | 0.080 → 0.086 | 0.050 → 0.049 | 0.072 → 0.081 | 0.044 → 0.043 | 0.038 → 0.013 / 0.038 | 3 → 4 | 1.0 → 2.3 |
| `seattle_backyard` | 0.064 → 0.084 | 0.040 → 0.040 | 0.060 → 0.079 | 0.037 → 0.037 | 0.026 → 0.003 / 0.026 | 3 → 7 | 1.9 → 6.8 |
| `kerry_park`, first | 0.191 → 0.170 | 0.051 → 0.049 | 0.180 → 0.163 | 0.045 → 0.045 | 0.029 → 0.012 / 0.029 | 7 → 8 | 7.1 → 12.4 |
| `dino_dog_toy` | 0.180 → 0.182 | 0.059 → 0.059 | 0.174 → 0.175 | 0.057 → 0.057 | 0.008 → 0.002 / 0.008 | 6 → 7 | 22 → 56 |

- **The records are closer to the exposures.** On `dino_dog_toy`, the one of
  the four whose photographs hold their exposure, the exposure offsets less
  `log2(time × ISO)`, which the fit does not read, have a standard deviation
  of 0.229 stops with the terms and 0.307 without, and a slope against it of
  0.98 and 1.10.
- **A weak vignetting is no longer told from none.** Both ground truths of
  `seoul_bull_sculpture` keep their camera's curve without the terms, at a `p`
  of 0.032 and 0.016, and not with them, at 0.142 and 0.133. The cameras of the
  other three keep theirs either way, and the same cameras' responses are
  calibrated.
- **A consumer that compares views through the records alone sees more
  disagreement at the points with a term**, until it reads the terms: the
  records no longer hold the part of the dependence they held. Clearing
  inconsistent colour with `view_direction_term` off, and with it on, which
  is its default and reads the terms, gives (bar; views flagged /
  kept whole / retired):

| Ground truth | No term fitted | Terms fitted, option off | Terms fitted, option on |
|---|---|---|---|
| `seoul_bull_sculpture`, second | 61.66; 47 / 47 / 0 | 61.79; 47 / 47 / 0 | 61.79; 47 / 47 / 0 |
| `seattle_backyard` | 11.25; 330 / 330 / 0 | 10.13; 463 / 457 / 6 | 11.60; 372 / 371 / 1 |
| `kerry_park`, first | 96.56; 96 / 89 / 7 | 97.27; 87 / 79 / 8 | 102.58; 95 / 88 / 7 |
| `dino_dog_toy` | 6.95; 1810 / 1414 / 396 | 6.93; 1974 / 1527 / 447 | 7.98; 1640 / 1276 / 364 |

  On `seattle_backyard` the flagged texels with the option off go from 12,117 to
  22,592, and of the views that become flagged 134 of 147 are of points with a
  term.

**Measured with a term from four views,** on copies of the ground truths on
2026-12-25, against a term from six views on the same day. The figures `η`
and `τ` are in stops. The views flagged are those of clearing inconsistent
colour at its defaults, with the terms, on the file calibrated the same way:
all of them, and those at points of four and of five views.

| Ground truth | Points with a term | `η` | `τ` | Bar | Views flagged | At four views | At five |
|---|---|---|---|---|---|---|---|
| `seoul_bull_sculpture`, second | 73 → 177 of 253 | 0.041 → 0.041 | 0.189 → 0.189 | 61.79 → 62.21 | 47 → 46 | 11 → 10 | 10 → 10 |
| `seattle_backyard` | 180 → 243 of 275 | 0.022 → 0.022 | 0.992 → 0.983 | 11.60 → 11.89 | 372 → 367 | 6 → 5 | 13 → 14 |
| `kerry_park`, first | 233 → 310 of 380 | 0.094 → 0.094 | 0.264 → 0.253 | 102.58 → 103.18 | 95 → 94 | 3 → 3 | 5 → 4 |
| `kerry_park`, second | 237 → 316 of 376 | 0.098 → 0.099 | 0.249 → 0.243 | 110.97 → 110.95 | 116 → 98 | 4 → 3 | 5 → 5 |
| `dino_dog_toy` | 1020 → 1186 of 1231 | 0.069 → 0.068 | 0.403 → 0.402 | 7.98 → 8.01 | 1640 → 1641 | 21 → 26 | 30 → 27 |

On `kerry_park`'s second ground truth the minimum region goes from 32 texels to
38, and fewer of its views are flagged at almost the same bar.

### What is kept

The used points are split in two halves, by one bit of a hash of each
point's index, so the split is the same on every run and follows no pattern
in the order of the points. A model fitted on one half is read on the other:
the **held-out residuals** of a point are its views' `y` through that model,
less their median per channel. What is kept is decided from them, and a
floor on the data comes from each decision rather than from a fixed count;
a camera's covered radius and covered level are the two things below taken
from the views alone. The decisions are made in this order: each camera's
response is proposed, from two pairs of half fits that both hold every
camera's vignetting; then every camera's vignetting and the responses
proposed are judged together, from a fit on every point and fits that each
leave out a group of photographs, in one pass or two; then the images.

- **A camera's vignetting** is kept where the data tell its curve from no
  vignetting, judged in a model that holds the responses beside it. Every
  camera with a used view is a candidate, and a camera that does not keep
  its vignetting holds zero coefficients. The **candidate terms** are the
  vignetting of every candidate camera and the response of every camera
  that passed the response's conditions 1 and 2 (below). They are fitted on
  every point, and then once more for each of the `JACKKNIFE_GROUPS` (8)
  groups of photographs, with the group's views left out: the delete-a-group
  jackknife that the response's condition 3 describes, read for both terms
  from the same fits. A camera of eight photographs or fewer has each of
  them in a group of its own. Camera `k`'s curve is read from them at its
  covered radius `R_k`, as one value per channel:

  ```
  v_k = (log2 v_k,R(R_k), log2 v_k,G(R_k), log2 v_k,B(R_k))    in the fit on every point
  v_g = the same in refit g, over the G groups that hold a used view of camera k, and v̄ their mean
  S   = (G − 1) / G · Σ_g (v_g − v̄)(v_g − v̄)ᵀ                  the jackknife covariance of v_k
  T²  = v_kᵀ S⁻¹ v_k
  F_k = (G − 3) / (3 (G − 1)) · T²
  p_k = P(F(3, G − 3) ≥ F_k)
  ```

  The vignetting is kept where the fit on every point and each of the
  camera's refits met its tolerance and `p_k < VIGNETTING_MAX_P` (0.05).
  Failing, the reason (`camera_vignetting_reasons`,
  `VignettingNotKeptReason`) is `NotConverged` or `NotDetermined`, in that
  order, the second with `F_k`, `p_k`, the bar and the standard errors; a
  camera with no used view has `NoData`. The reason is `None` exactly where
  the camera keeps its vignetting. The report gives, for every camera with
  a used view, `v_k` (`camera_vignetting_log2_gains_at_covered_radii_rgb`),
  the square roots of the diagonal of `S`
  (`camera_vignetting_standard_errors_stops_rgb`), `F_k`
  (`camera_vignetting_f_values`) and `p_k` (`camera_vignetting_p_values`),
  each from the last pass that judged the camera (below), and `NaN` for a
  camera with no used view and for every camera of a calibration that
  calibrates no image. None of these figures is stored in a `.sfmr` file,
  which states only each camera's coefficients and covered radius.

  - **Why a test on the curve, and not on the held-out leftover.** A curve
    that explains a variance `s²` of residuals whose spread is `σ` lowers
    the spread by about `s² / (2σ)`, which is second order in the curve, so
    how much the held-out leftover falls is a weak reading of a curve.
    Measured on 2026-12-15: the green value of camera 0 of `kerry_park`'s
    second ground truth is six standard errors from zero, and the fall of
    that camera's held-out leftover, with the half fits run again for each
    group left out, was 1.3 to 1.6 of its own jackknife standard error. A
    rule that keeps a curve wherever the leftover is
    lower with it, by any amount, decides by chance on photographs with no
    vignetting: on the demo scene the curve raises the held-out leftover in
    each of the three channels and lowers the figure pooled over them by
    0.02%, and the bytes of another JPEG decoder change which way that
    goes. The leftover's comparison is also between fits with no response,
    so it judges a curve that is not the one the model returns where a
    camera keeps a response: on camera 1 of `kerry_park` the curve fitted
    without the response is −0.12, +0.03 and +0.05 stops at the covered
    radius, and the curve fitted with it +0.07, +0.21 and +0.26.
  - **Why the value at the covered radius, one per channel.** The covered
    radius is the largest radius the fit reads the curve at and the radius
    it is held from, so the value there is the size of the falloff over the
    camera's views. Three numbers, because the refits number eight at most:
    the covariance of the curve's nine coefficients would have rank seven
    at most and no inverse.
  - **Why the three channels together.** A curve can differ between the
    channels in sign: `dino_dog_toy`'s ground truth fits +0.19, +0.08 and
    −0.08 stops, whose mean over the channels is a fifth of its red value.
    A test of the mean would not see such a curve. Three tests of one
    channel each would need a bar that allows for three tries, and would
    ignore that the channels' errors move together.
  - **Why `F(3, G − 3)`.** If `v_k` is normal about the true values with
    covariance `Σ`, and `S` estimates `Σ` with `n` degrees of freedom
    independently of `v_k`, then with no vignetting
    `T² · (n − 2) / (3n)` has the `F` distribution with 3 and `n − 2`
    degrees of freedom (Hotelling's `T²` for three values). The covariance
    of `G` independent draws has `n = G − 1`, which gives the scaling and
    the degrees of freedom above. With eight groups a curve is kept where
    `F_k` is at least 5.41, which is `T²` of 22.7.
  - **Why the factor `(G − 1) / G`, and what it needs of the groups.** Take
    a value that is the mean `x̄` of one normal reading `x_g` from each of
    `G` photographs, the readings independent and of one distribution. The
    refit without photograph `g` gives
    `v_g = (G x̄ − x_g) / (G − 1)`, so `v_g − v̄ = −(x_g − x̄) / (G − 1)`
    and `S = Σ_g (x_g − x̄)(x_g − x̄)ᵀ / (G (G − 1))`: the sample covariance
    of the photographs over `G`, which is the usual estimate of the
    covariance of their mean, has `G − 1` degrees of freedom and is
    independent of the mean. So for a mean, with a group per photograph,
    `F_k` has the `F(3, G − 3)` distribution exactly for every `G` of 4 or
    more, and the response's `b_k / se(b_k)` has Student's distribution
    with `G − 1` degrees of freedom. The same holds of groups of equal size,
    with `x_g` a group's mean. Where group `g` holds `m_g` of `N`
    photographs,
    `v_g − x̄ = −m_g (x_g − x̄) / (N − m_g)`: a larger group moves its refit
    further, and the distribution holds only roughly. A fitted curve is not
    a mean, and its photographs do not determine it equally, so there it is
    an approximation too, measured below.
  - **Why a small camera is not hashed.** A hash puts few photographs in
    fewer groups than there are photographs, of unequal sizes: images 0 to 5
    are in five of the eight and images 0 to 7 in six, two groups holding
    two. That loses degrees of freedom which a refit per photograph has, and
    can put a camera under the four groups below: images 0, 1, 7, 16 and 21
    are in two. Measured on 2026-12-21 on synthetic tiles, 400 captures for
    each count of photographs, 120 points of up to four views, each
    photograph with a falloff of its own whose standard deviation is about
    0.11 stops at the corner in each channel, so that the curve of the
    capture is noise shared by a whole photograph's views: with no falloff
    common to the photographs a curve is kept in 4.0% to 6.0% of the
    captures of 4, 5, 6, 7 and 8 photographs, about the 5% the bar states.
    That rate is of independent photographs at that setting's noise per view,
    and it depends on the noise: at 0.02 stops per view it is 6.5%, 7.0%,
    7.0% and 9.3% for 4, 5, 6 and 8 photographs, and 10.3% for 12, which are
    hashed.
    With a common falloff of −0.4 stops it is kept in 26%, 70%, 96%, 99% and
    99.8% of them, where the hash keeps it in 26%, 70%, 79%, 97% and 97%. On
    subsets of the checked-in ground truths (30 of six photographs of
    `seattle_backyard`, whose curve is large) a curve is kept in 21 where
    the hash keeps 11, every one nearer the curve of the whole file than
    zero is. On subsets of five, six and eight photographs of
    `seoul_bull_sculpture`, `dino_dog_toy` and `kerry_park`, whose curves
    are small, a group per photograph keeps 37 of 315 and the hash 32, and
    some of the curves each keeps (21 and 15) are farther from the whole
    file's than zero is: few photographs do not determine a small curve, and
    `p` does not say that the one kept is the lens's.
  - **`p` is a nominal figure.** The refits are not independent draws,
    eight groups leave five degrees of freedom, and the jackknife varies
    the photographs but not the points: `dino_dog_toy`'s ground truth and
    solve file, of the same photographs, give values 3 to 5 standard errors
    apart in each channel (the table below). `p` orders the cameras by how
    well their views determine a curve; it is not the probability that the
    lens has no falloff. A determined curve is also not shown to be the
    lens's: `dino_dog_toy`'s solve file keeps a curve of −0.62 stops in
    blue and 0.00 in red.
  - **Consecutive photographs share errors.** The jackknife takes the
    photographs' errors as independent. Consecutive photographs of one part
    of a scene share errors, which no refit shows, so the standard errors are
    then too small, for a camera of any size. Measured on 2026-12-22 on
    subsets of the four checked-in ground truths, testing each subset's curve
    against the whole file's with the subset's own covariance, where a
    correct test rejects 5%: for 5, 6 and 8 photographs it rejects about 10%
    of 506 subsets drawn at random and about 17% of 510 consecutive runs, and
    for 12 photographs, which are hashed, about 14% and 26% of 170 each. Part
    of the difference in the runs can be a real difference between the views
    rather than an error too small.
  - **A camera in few groups.** A camera whose used views are in fewer than
    `VIGNETTING_JACKKNIFE_MIN_GROUPS` (4) groups has infinite standard
    errors, `F_k = 0` and `p_k = 1`, and is `NotDetermined`: three refits
    or fewer give a covariance of rank two at most. Four groups leave one
    degree of freedom, and a curve is then kept only at `F_k` of 216 or
    more; five leave two, and the bar is 19.2; six, 9.28; seven, 6.59. So a
    camera of four or five photographs keeps only a curve that is large
    against its spread, and one of three or fewer keeps none. With two
    degrees of freedom `F_k` also moves by a factor of two or more with
    small changes of the photographs (the demo scene, below).
  - **A covariance with no inverse.** `S` is inverted through its
    eigenvalues, each held to at least `1e-12` of the largest, so a
    direction the refits do not vary along counts as varying a millionth
    as much as the direction they vary along most. Where the refits do not
    vary at all, `F_k` is `0` for a curve whose three values are zero and
    infinite otherwise, as `z` is for a standard error of zero.
  - **A value that is not finite.** Where a value of `v_k`, of a refit's
    `v_g` or of `S` is `NaN` or infinite, `F_k` is `NaN` and `p_k` is `1`,
    and the vignetting is `NotDetermined`: a figure that is not a number
    passes no condition.
  - **The bar is a chosen value.** 0.05 is the conventional level of a
    test. It is not read from the checked-in files, which show no gap to
    put a bar in (the table below): four of their eleven cameras are
    within a factor of two under it, and the demo scene, whose photographs
    have no vignetting, is a factor of 1.6 over it.

  **The vignetting on the nine checked-in reconstructions and the demo
  scene**, each calibrated with the default options, measured on
  2026-12-22 but for the demo scene, which is of 2026-12-16. Every camera's views are in all eight groups, and the demo
  scene's five photographs in five. The values are `v_k` with its standard
  errors, in stops, in R, G and B:

  | File, camera | `v_k` ± standard error | `F_k` | `p_k` | Vignetting |
  |---|---|---|---|---|
  | `seoul_bull_sculpture`, first ground truth | −0.146 ± 0.074, −0.103 ± 0.055, −0.226 ± 0.061 | 6.80 | 0.032 | kept |
  | `seoul_bull_sculpture`, second ground truth | −0.203 ± 0.077, −0.135 ± 0.048, −0.275 ± 0.079 | 10.91 | 0.012 | kept |
  | `seoul_bull_sculpture`, solve file | −0.331 ± 0.058, −0.250 ± 0.061, −0.379 ± 0.087 | 13.76 | 0.0075 | kept, in the second pass |
  | `seattle_backyard`, ground truth | −0.972 ± 0.042, −0.838 ± 0.037, −1.017 ± 0.040 | 227.6 | under 0.0001 | kept |
  | `seattle_backyard`, solve file | −0.793 ± 0.059, −0.639 ± 0.074, −0.824 ± 0.058 | 131.1 | under 0.0001 | kept |
  | `kerry_park`, first ground truth, camera 0 | +0.047 ± 0.048, +0.140 ± 0.036, +0.166 ± 0.041 | 6.13 | 0.040 | kept |
  | the same, camera 1 | +0.081 ± 0.043, +0.198 ± 0.052, +0.251 ± 0.054 | 8.26 | 0.022 | kept |
  | `kerry_park`, second ground truth, camera 0 | +0.062 ± 0.040, +0.161 ± 0.028, +0.164 ± 0.043 | 68.1 | 0.0002 | kept |
  | the same, camera 1 | +0.066 ± 0.041, +0.202 ± 0.045, +0.243 ± 0.054 | 7.39 | 0.028 | kept |
  | `dino_dog_toy`, ground truth | +0.195 ± 0.060, +0.078 ± 0.051, −0.074 ± 0.098 | 6.35 | 0.037 | kept |
  | `dino_dog_toy`, solve file | −0.002 ± 0.023, −0.218 ± 0.022, −0.627 ± 0.066 | 42.7 | 0.0005 | kept |
  | the demo scene | +0.013 ± 0.008, +0.012 ± 0.005, −0.026 ± 0.009 | 11.94 | 0.078 | `NotDetermined` |

  - Every real camera keeps its vignetting. Four are within a factor of
    two of the bar: `seoul_bull_sculpture`'s first ground truth,
    `dino_dog_toy`'s ground truth, camera 0 of `kerry_park`'s first ground
    truth and camera 1 of its second. A `p` this near the bar is not
    settled by the data: that of camera 0 of `kerry_park`'s first ground
    truth is 0.040 here and was 0.016 with every pixel at `0` left out,
    and 0.044 with 0.06% fewer texels read than that
    ([What is used](#what-is-used)).
  - `kerry_park`'s two cameras get the same verdict on its two ground
    truths, which are of the same 48 photographs, and their curves there
    agree within a standard error. Its cameras' curves are also alike, as
    two lenses of one rig may be expected to be; fitted with no response
    they are not (camera 1's red value is then −0.12).
  - A curve that is kept need not lower the held-out leftover. Camera 1 of
    `kerry_park`'s first ground truth keeps a curve that the comparison of
    leftovers refused. Measured on 2026-12-16 against the calibration that
    holds no curve for that camera, the file's held-out leftover is lower
    in red and green and higher in blue: 0.183, 0.182 and 0.210 stops for
    0.187, 0.184 and 0.205, and 3.88, 4.11 and 4.66 stored levels for
    4.02, 4.10 and 4.52.
  - The demo scene's photographs need no correction, and its curve is not
    kept. With five groups its `F` is read with two degrees of freedom and
    is not stable. With −1, 0 or +1 added to a random fiftieth of the
    stored values of its photographs, five times over, `F` ran from 10.0
    to 14.8 and `p` from 0.064 to 0.093; with the same added to a random
    half of them, `F` ran from 6.0 to 29.1 and the curve was kept in two of
    the five. So on such a scene
    the verdict can differ between two decoders of the same JPEG files,
    though not on a margin of a hundredth of a percent as the comparison
    of leftovers did.
- **A camera's covered radius** is the `COVERED_RADIUS_QUANTILE` (0.99)
  quantile of the radii of its used views, a view's radius being the root
  mean square of its own texels' radii. It is taken from the views before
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
  quantile of the brightest stored values of its used views' own texels, a
  texel's brightest value being the largest of its three stored channels
  (`numeric::quantile_of_counts` of a histogram of the 256 values).
  Like the covered radius it is read before any fit, the same for every
  fit, set whether or not the camera's response is calibrated, and `0` for a
  camera with no used view; and for the same reason it is a quantile: the
  brightest hundredth of a camera's texels does not fix the steepest part of
  its curve, and the fit reads them with the curve held at this level.
- **A camera's response** is in one of two states, as an image is:
  **calibrated**, with the fitted coefficient, or **not calibrated**, with a
  coefficient of `0`. Like an image's record, a response is calibrated where
  the data determine it, whether or not it differs from the identity; unlike
  a camera's vignetting, it must also describe held-out points better
  (condition 2). A response is proposed on two pairs of half fits, both with the
  vignetting of every camera that has a used view: one with no response,
  and the same with a response fitted for every camera that has data for
  one. Each half fits its own
  records, vignetting and responses, and the other half is read through all
  of them. A camera has **no data** for a response, and is not fitted in
  that pair, where it has no used view, where its covered level is not above
  128, or where one of the two halves of the points holds no texel of it
  above 128. Of the cameras fitted, a camera's response is calibrated
  where all three of these hold, tested in this order. A camera that
  passes the first two is a candidate, and its response is among the
  candidate terms the third is read on:

  1. **Converged and increasing.** Both half fits with the responses met
     their tolerance ([The fit](#the-fit)), and neither one's last round had
     to stop short of a curve that is not strictly increasing. A coefficient
     from a fit that ended on its cap is where the rounds stopped, not where
     the data put it. Failing, the reason is `NotConverged` or
     `NotIncreasing`, in that order.
  2. **Better held out.** The camera's held-out leftover in stored levels
     ([The held-out leftover](#the-held-out-leftover)) is lower with the
     responses than without them. The figure is pooled over the channels:
     the robust standard deviation of the residuals in stored levels of the
     camera's held-out views, the three channels' residuals taken together
     as one population, over the views whose residual is finite in every
     channel in stored levels and in stops. Without the responses it is read
     on the pair of half fits with every camera's vignetting and no
     response, with them on the pair with the responses. Two equal figures are not
     lower, so a tie is refused, and so is a `NaN` on either side. Failing,
     the reason is `NotBetter`, with the figure without and the figure
     with.
  3. **Distinguishable from the sRGB curve.** The candidate terms (the
     vignetting bullet above) are fitted on every point, and then
     once more for each of the `JACKKNIFE_GROUPS` (8) groups of photographs,
     with the group's views left out: a **delete-a-group jackknife over
     groups of photographs**. These fits must meet their tolerance and stay
     increasing as the half fits must (`NotConverged`, `NotIncreasing`),
     counting the fit on every point and each refit that leaves out a group
     holding a view of the camera. Then, with `b_k` the coefficient of the
     fit on every point,

     ```
     z_k = |b_k| / se(b_k)  ≥  RESPONSE_MIN_Z (3)
     ```

     and `z_k = 0` where `b_k = 0`. `z_k` is `NaN`, which is under the
     threshold, where `b_k` is not finite or `se(b_k)` is `NaN`, as it is
     where a refit's coefficient is not finite. Failing, the reason is
     `NotDetermined`, with `z_k`, the threshold and `se(b_k)`.
     - Each image is in one of eight groups. A camera's **photographs**
       here are its images with a used view: an image that is not posed, or
       whose observations are all left out ([What is used](#what-is-used)),
       is in no count of them. A camera with eight photographs or fewer has
       each of them in a group of its own, which is a
       **delete-one-photograph jackknife**. A photograph of a camera with
       more is in the group `splitmix64` of its index modulo 8, which
       follows no pattern in the order of the images. Both are the same on
       every run.
     - The photographs of the cameras with eight or fewer take the groups
       in turn, camera by camera and each camera's in the order of the
       images, going on from one camera to the next. So the eight groups
       serve every camera, there are never more than eight refits, and a
       refit leaves out as few photographs of those cameras as it can: with
       cameras of three and five photographs, one. A refit can leave out a
       photograph of several cameras at once, as a hashed group does.
     - For each group `g` the terms are fitted again with every view of the
       group's images left out. A point keeps its other views, each with
       its own texels, and a point left with fewer than two gives no row.
       A texel left with one view is read in none
       ([The gain of a view](#the-gain-of-a-view)). A refit starts from the
       fit on
       every point (its records, vignetting and coefficients, recentred over
       the images the refit fits) rather than from the identity, and runs in
       rounds to its tolerance. A group that holds no used view at all is
       not refitted.
     - With `b_g` camera `k`'s coefficient in refit `g`, over the `G` groups
       that hold a used view of the camera, and `b̄` their mean,
       `se(b_k) = sqrt((G − 1) / G · Σ_g (b_g − b̄)²)`, in the coefficient's
       unit, stops at stored value 255. `G` is the camera's own count, of
       groups that hold a photograph of it: a refit that leaves out only
       other cameras' photographs is not in its sum, its minimum or its
       degrees of freedom.
     - A camera whose used views are in fewer than
       `RESPONSE_JACKKNIFE_MIN_GROUPS` (3) groups has an infinite standard
       error, and so `z_k = 0`: one or two refits give at most one
       difference, too few to read a spread from.
     - The threshold on `z_k` does not depend on `G`. By Student's
       distribution with `G − 1` degrees of freedom, a coefficient whose
       true value is zero reaches it with a probability of 2.0% for eight
       groups, 3.0% for six, 4.0% for five, 5.8% for four and 9.5% for
       three. Condition 2 refuses some of those first.

     These are the fits the vignetting is judged on, so they run whether or
     not a camera passed conditions 1 and 2; where none did they hold no
     response.

  Condition 2 is the check that the response does not make held-out
  prediction worse; whether the data determine a curve is condition 3's to
  decide. It is in stored levels and not in stops because a fit in stops
  can lower its residuals by making a stop smaller where the data are, as a
  curve of the wrong sign can. It is pooled over the three channels because
  a channel's own figure moves with the split of the points by as much as
  the response changes it on the smaller files, so a count of the channels
  that are lower let chance decide; the pooled figure is lower with the
  response in every split on every file that keeps one (the limits below).
  Condition 3 asks whether the curve differs from the sRGB curve by more
  than the photographs' own scatter: whole
  photographs and not points are left out because the errors of one
  photograph's views are correlated (its own exposure error, glare and
  focus enter every view of it), and leaving a whole photograph out lets
  that correlation show in the spread of the refits, where leaving points
  out would keep every photograph in every refit and hide it. It is the
  reason the per-image standard error below is optimistic. No count of
  bright texels and no floor on the range of exposure enters: too few bright
  texels, or too small a range of exposure within points, show as refits
  that disagree. Both conditions are needed: condition 2 alone keeps a curve
  that lowers the held-out figure by chance, which a curve with little data
  behind it can do, and condition 3 alone keeps a curve that every refit
  gets wrong alike.

  **Why `z ≥ 3`, and why not a comparison with the leftover.** The
  threshold 3 is a significance level, the usual one for an estimate read
  against its own standard error, and not a value tuned to the checked-in
  files. The measurement supports it: with a refit per photograph (a delete-one-photograph
  jackknife, run as a measurement on 2026-12-15 and not by the
  calibration, which groups the photographs of these cameras by the hash),
  every camera of the eight checked-in reconstructions has a `z` at or below
  1.81 or at or above 5.48, so no verdict there turns on the threshold's
  value between the two. The test it replaced compared the standard error of
  the curve at the covered level with the smallest channel's held-out
  leftover in stops. The leftover is a per-view scatter, which shrinks as
  the points get better, and the standard error a per-photograph one, which
  does not, so the verdict moved with the quality of the points (it refused
  `dino_dog_toy`'s solve file and kept its ground truth, whose curves and
  standard errors are alike) and with the grouping (`kerry_park`'s two
  ground truths, which sat at that bar, got different verdicts under the
  default grouping). Under `z ≥ 3`, seven of the eight files get the same
  verdict under each of seven groupings (the default and six other hashes of
  the image index); the eighth, `seoul_bull_sculpture`'s solve file, has a
  `z` of 1.5 to 3.3 across them (the table below).

  A camera whose response is not calibrated holds a coefficient of `0` and
  its covered level, and `camera_response_reasons` says why
  (`UncalibratedResponseReason`), the first that holds of: `NoData`; then,
  from the half fits, `NotConverged`, `NotIncreasing` or `NotBetter`; then,
  from the jackknife, `NotConverged`, `NotIncreasing` or `NotDetermined`;
  and `NotConverged` for a response the rule kept where the model's own fit
  with it does not converge (below). A figure that is `NaN` passes no
  condition. The reason is `None` exactly
  where the response is calibrated.
  `camera_response_coefficient_standard_errors` gives `se(b_k)` and
  `camera_response_z_values` gives `z_k` for every camera that reached
  condition 3, the standard error infinite and `z` zero for one in fewer
  than three groups; both are `NaN` for every other camera (one with
  `NoData`, one refused by conditions 1 or 2), whose response was in no
  fit on every point or refit. A calibration that calibrates no image returns the identity
  model, so it keeps no response, and gives every camera `NoData` and `NaN`
  for both. None of these figures is stored in a `.sfmr` file: the file
  states only each camera's coefficient, covered level and whether its
  response is calibrated.

- **Each term is judged with the other in the model, in one pass or
  two.** A **pass** is the fit of the candidate terms on every point with
  its refits, and what is read from them: `p_k` for each candidate
  vignetting and `z_k` for each candidate response. A term that fails is
  dropped. `keep_passes` says how many passes ran:

  1. **The first pass** holds every candidate term. Where it drops no
     term, or drops every one, it is the only pass.
  2. **The second pass** runs where the first dropped a term and kept
     another: the terms kept are fitted on every point and with each group
     left out again, without the term dropped, and judged again. So a
     vignetting that was judged beside a response that is then refused is
     judged again without that response, and a response beside a
     vignetting that is refused is judged again without that vignetting.
     The response's conditions 1 and 2 are not read again: they proposed
     the response, with every camera's vignetting in the model, and the
     second pass confirms or drops it.
  3. **There is no third pass.** A term that fails the second pass is
     dropped as well, with that pass's figures as its reason, and the
     terms that passed it are kept as they were judged there, with the
     term then dropped still in the model they were judged in. The model
     returned is then fitted without it, and `judged_fit_returned` is
     `false`.

  A vignetting whose fits did not converge in the first pass, where that
  pass also drops a response, is not dropped for it: a fit that held a
  response and did not converge says nothing of the vignetting without
  that response, so the vignetting stays a candidate and the second pass
  judges it.

  - **Why the response is proposed with the vignetting in the model.** A
    response fitted without a camera's vignetting takes up part of it
    where bright views lie at large radii. On `seattle_backyard`'s solve
    file the response lowers the camera's held-out leftover in stored
    levels in every one of six splits of the points with the vignetting in
    the model, and in one or two of six without it; on its ground truth
    the coefficient fitted without the vignetting is twice the one fitted
    with it (−2.13 against −1.07, measured on fixed texels).
  - **Why the vignetting is judged with the response in the model.** A
    vignetting fitted without a camera's response takes up part of that:
    on camera 1 of `kerry_park`, whose bright texels lie toward the edge,
    the curve moves by 4 to 5 standard errors when the response is added.
    The curve the model returns is the one fitted with the response, so
    that is the curve to judge.
  - **What the passes cost.** The first pass is nine fits. The second is
    nine more, and runs on the files whose response reaches condition 3
    and fails it: `seoul_bull_sculpture`'s solve file, of the nine.
    Measured on 2026-12-16
    against the rule this one replaced, which ran the fit on every point
    and the refits only for a response and compared two more half fits
    for the vignetting, a calibration from decoded photographs takes 0.51 s
    where it took 0.35 s on `seoul_bull_sculpture`'s second ground truth
    (13 fits for 7) and 0.65 s for 0.50 s on the demo scene (13 for 7),
    which had no such fits before; and 4.48 s for 4.68 s on `kerry_park`'s
    second ground truth and 12.99 s for 14.07 s on `dino_dog_toy`'s ground
    truth (13 fits for 15 each), which had.
  - **`judged_fit_returned`** says whether the vignetting and the
    responses kept were judged in the fit that gave the model: `true` where
    the model returned is the fit on every point of the last pass, or
    holds no vignetting and no response. It is `false` where the model is
    fitted after the last pass with other terms: the second pass dropped a
    term, an image is not calibrated (the passes fit every observed image),
    or the model's fit with the responses kept did not converge (below).
    It is `true` on the nine checked-in reconstructions and the demo
    scene.
- **An image is calibrated** where the data determine its record, whether
  or not the record differs from the identity: a photograph that already
  matches the others is measured as well as one that does not, and its
  record near zero is kept as fitted. The test is on the held-out residuals
  of the image's views, for each of the two parts the record holds, its
  exposure offset `Δt_i` and its channel offsets `c_i,ch`: the image is
  calibrated where

  ```
  max(s_t,i, κ_c) / sqrt(n_i) < κ_c   and   max(s_x,i, κ_x) / sqrt(n_i) < κ_x
  ```

  with `n_i` the number of the image's used views that have a gain in every
  channel, of points another view of which has one too, `s_t,i` the robust
  standard deviation of those views' held-out residuals' means over the
  three channels, `s_x,i` that of each residual's difference from its mean,
  and `κ_c` and `κ_x` the pooled held-out leftover over every image, common
  and chromatic
  ([The held-out leftover](#the-held-out-leftover)): the image's own spread
  is split as the leftover is. That is `n_i > (max(s, κ) / κ)²` for each
  part, a comparison of the image's views with everyone's in which both
  sides hold the noise of the other views and of the half fits' records. The
  larger of the two spreads is taken so that a few views that happen to agree
  do not count as a tight measurement. One view never passes, two pass where
  they scatter no more than the pooled leftover, and an image whose views
  scatter `k` times the pooled leftover needs more than `k²` of them. An
  image with no such view is not calibrated. A view that is the only one of
  its point with a gain in every channel is not counted: the fit has a term
  for the point, which takes all of what one view measures, so the view says
  nothing of its image's record. Where a part of the pooled leftover is
  exactly zero, an image of two or more views whose own spread in that part
  is zero too passes it. An image that fails holds the identity record and is
  not calibrated.

  The residuals and `κ_c` and `κ_x` are those of the pair of half fits that holds
  the vignetting and the responses kept and fits every observed image: one
  of the two pairs the responses were proposed on, where the terms kept are
  its terms, and otherwise a pair run for them.

- **The standard errors of an image's record**, which
  `image_record_standard_errors` reports for every image, say how far the
  record is off, and are not what the image is judged by
  ([The standard errors of a record](#the-standard-errors-of-a-record)).
- **The calibration as a whole** is `Calibrated` where at least one image
  is.

The model returned is fitted on every used point with the terms kept;
where those are the terms of the last pass's fit on every point (that pass
dropped no term, and every observed image is calibrated), it is that fit,
not run again. The
views of an image that is not calibrated stay in that fit as they are: they
are part of the medians the other views are compared with, and their own
rows carry an offset no term holds, which the Huber loss bounds.

**A kept response also needs the model's own fit to converge.** Where the
model's fit is run after the passes (an image is not calibrated, or the
second pass dropped a term), holds a response and does not meet its
tolerance, every response kept is refused with `NotConverged`, and the
images, the held-out leftover and the model are settled again with no
response: the pair of half fits with the vignetting kept, no response and
every observed image, on whose residuals the images are decided; the pair
with the images kept, where an image is not calibrated; and the fit on
every point with those terms. It is at most five fits more, and they are
counted for progress whether or not they run. The vignetting kept is not
judged again without those responses, so `judged_fit_returned` is `false`
where a camera keeps one. The standard errors and `z` already read are
reported as they are. Where the model's fit is the last pass's fit on
every point, it has converged: a camera keeps a term only where that fit
did. The guard runs once:
the fit with no response that replaces a fit that did not converge is
returned whether or not it converges, as every calibration that keeps no
response is, with `converged` saying which.

**A calibration in which no response is a candidate is the calibration
without the term, bit for bit.** A fit that holds no response is solved as
three systems, exactly as a model without the term is fitted. Where no
camera passes the response's conditions 1 and 2, every fit after the pair
with the responses holds none, so the passes, what they keep, the pairs of
half fits and the fit on every point are those of a calibration that fits
no response, and the calibration returns the same model, the same figures
in stops and in stored levels, the same standard errors, the same rounds
and the same `converged`. It costs the pair of half fits with the
responses more, with the time of the regressor in their rounds. Where a
response is a candidate and is then dropped, the vignetting was first
judged beside it, and the two calibrations are the same wherever they keep
the same cameras' vignetting, since the fits that then settle the model
hold the same terms; they can differ where a camera's `p` is on one side
of the bar with the response in the model and on the other without it,
which no checked-in file shows. Tests check the equality on synthetic
tiles, among them a calibration whose jackknife fits are held to one round
and one whose model's fit with a kept response is, and on
`seoul_bull_sculpture`.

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

The residuals are read through the half fits' records and curves alone. A half
fit has no term for a point it did not see, and none is divided out of the
point's gains, so where points have view-direction terms the common part holds
the whole of what they say, and a reader that compares a view through its term
takes the share `φ = η²/η₀²` of its variance. The records of a fit without
terms hold part of the dependence, so its common part holds less of it. The
chromatic part holds nothing of the terms, which are equal in the three
channels.

**The held-out leftover in stored levels**, `held_out_leftover_levels_rgb`,
is the same reading on the photographs' own scale, in steps of the stored
8-bit value, on the same views of the same pair of half fits. For a held-out
view of camera `k` and its own texels `t`:

```
ĉ_t,ch = (the median of the values at t, in the common colour space, of the point's other views that have t)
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
  model. The response is decided by it (condition 2 above).
- **It is a tile-mean figure:** the mean difference over a tile, not a
  per-texel spread, so it measures what the model leaves in a tile's level
  and colour and not noise or misregistration.
- **It shows the channels alike.** On `dino_dog_toy`'s ground truth, whose
  camera keeps its response, the leftover in stops is 0.138, 0.166 and
  0.255 in R, G and B, and in stored levels 4.65, 4.97 and 5.99: blue's
  stops are nearly twice red's because the scene's blue values are low,
  where a level is more stops.

A response is proposed on the same pair of half fits its leftover is then
scored on (condition 2 keeps the lower of two readings), so the figure
reads a little low for a camera that keeps one. The vignetting is not
chosen on the held-out residuals, and the per-image decision does not
select on their size either: it keeps the record of every image the data
determine.

Measured on `seoul_bull_sculpture`'s first ground truth (17 photographs, 259
points and 1,235 observations used) with the default options: the held-out
leftover is 0.087, 0.076 and 0.116 stops in R, G and B, 0.085 common and
0.048 chromatic, where the gains spread by 0.156, 0.136 and 0.175 stops
with no model. The exposure offsets run from −0.42 to +0.66 stops and no
channel offset is past 0.12. All seventeen images are calibrated, the
largest standard errors being 0.016 stops for an exposure offset and 0.009
for the channel offsets, each under a fifth of its part of the leftover;
the camera keeps its vignetting, at a `p` of 0.032, with a
covered radius of 0.83, and 1,474 of the 149,062 texels that three or more
views of a point see are left out as clipped (measured on 2026-12-22). The
leftover in stored levels is 2.99, 2.52 and 3.17. The camera's
response is not calibrated, for the reason `NotBetter` (below), so the
model and every figure in stops are those of a calibration that fits no
response, bit for bit. Every image of `seattle_backyard`'s
ground truth is calibrated too, with largest standard errors of 0.023
stops for an exposure offset and 0.016 for the channel offsets; its
response is not calibrated either.

**The response on the eight checked-in reconstructions**, the four ground
truths and the three solve files beside them, each calibrated on a copy with
the default options, measured on 2026-12-22. `b` is the coefficient of the
fit of the response terms on every point and `log2 w(M)` its value at the
covered level `M`. `z` is under the default grouping, then its range under
the default and six other hashes of the image index, then `z` with a refit
per photograph; the last two are measurements, not what the calibration
runs, and were made on 2026-12-15 with every view read on the texels all
the views of its point see ([What is used](#what-is-used)). The camera's
leftover in stored levels is condition 2's, pooled over its three channels.
The calibration reports it only for a camera that condition refuses, so the
others' are the figures of 2026-12-16 (‡):

| File (points, observations used) | Response | `b`, `M`, `log2 w(M)` | `z`: default (seven groupings; per photograph) | Camera's leftover in stored levels, pooled, without → with |
|---|---|---|---|---|
| `dino_dog_toy`, ground truth (1231, 23400) | calibrated | −1.788, 236, −1.293 | 9.65 (9.46–18.95; 12.55) | 5.701 → 5.181 ‡ |
| `dino_dog_toy`, solve file (5950, 28596) | calibrated | −1.717, 238, −1.288 | 6.01 (5.38–11.39; 6.98) | 3.534 → 3.441 ‡ |
| `seoul_bull_sculpture`, first ground truth (259, 1235) | `NotBetter` | −0.450, 208, −0.179 \* | 0.82 (0.63–2.37; 0.73) \* | 2.920 → 2.933 |
| `seoul_bull_sculpture`, solve file (404, 1386) | `NotDetermined` | −0.682, 217, −0.335 | 2.38 (1.53–3.33; 1.81) | 2.353 → 2.332 ‡ |
| `seattle_backyard`, ground truth (275, 2365) | `NotBetter` | −1.420, 215, −0.666 \* | 1.37 (1.09–1.48; 1.32) \* | 1.625 → 1.631 |
| `seattle_backyard`, solve file (931, 3901) | calibrated | −4.477, 217, −2.199 | 7.47 (3.85–7.88; 5.48) | 1.588 → 1.555 ‡ |
| `kerry_park`, first ground truth (380, 3745), camera 0 | calibrated | −4.456, 227, −2.708 | 17.15 (8.85–15.02; 18.67) † | 4.860 → 3.725 ‡ |
| the same, camera 1 | calibrated | −5.741, 209, −2.336 | 17.15 (9.30–15.49; 14.94) † | 5.347 → 4.760 ‡ |
| `kerry_park`, second ground truth (376, 3580), camera 0 | calibrated | −4.488, 227, −2.727 | 13.21 (9.80–13.30; 20.05) | 4.858 → 3.583 ‡ |
| the same, camera 1 | calibrated | −5.692, 210, −2.373 | 13.35 (9.03–12.28; 14.80) | 5.247 → 4.467 ‡ |

\* Refused by condition 2, so the calibration fits its response on every
point in no pass: these figures are from the measurements of 2026-12-15,
which did, and for `seattle_backyard`'s ground truth `b` and the default
`z` are those of its calibration on the texels every view sees, which
passed condition 2 there.

† The seven groupings and the refit per photograph were measured with
camera 1's vignetting out of the model, where the default grouping gave 15.02
and 15.49.

The model returned holds `b = 0` for every camera not calibrated. Every fit
of these calibrations meets its tolerance. The held-out leftover of the
model returned is, in stops R / G / B and in stored levels R / G / B,
0.138 / 0.166 / 0.255 and 4.65 / 4.97 / 5.99 on `dino_dog_toy`'s ground
truth (0.106 / 0.136 / 0.223 and 5.52 / 5.45 / 6.16 without the response,
measured on 2026-12-15),
0.180 / 0.180 / 0.206 and 3.64 / 3.96 / 4.49 on `kerry_park`'s second
ground truth, and 0.183 / 0.180 / 0.214 and 3.92 / 4.19 / 4.63 on its
first.

- On `dino_dog_toy`, where the photographs' exposures differ by more than
  two stops, the response lowers the leftover in stored levels in every
  channel, most in red, and raises the leftover in stops: a stored level in
  the highlights is more stops under the calibrated curve. Its exposure
  offsets move with it ([The gauge](#the-gauge)). Its solve file fits the
  same curve, −1.29 stops at its covered level as at the ground truth's,
  and both are kept, at `z` of 6.0 and 9.7.
- On `kerry_park` the two ground truths are of the same 48 photographs and
  give the same curves, coefficients within 0.05 of each other and values
  at the covered levels within 0.04 stops, and both keep both, at `z` of 13
  to 17. A kept curve's value at its covered level is −2.7 stops for camera
  0 and −2.3 and −2.4 for camera 1:
  the sRGB decode of a pixel at that level is that many stops darker than
  the light the curve says the camera recorded. These are larger curves
  than `dino_dog_toy`'s, and whether they describe the cameras is to be
  judged by looking at the corrected tiles
  ([drafts/colour-model-response-term.md](../../drafts/colour-model-response-term.md)).
- `seoul_bull_sculpture`'s ground truth is higher with the response, by
  0.013 of a stored level, and is refused there. Its solve file is lower,
  by 0.02 (measured on 2026-12-16), and is refused for `z`: 2.38 under the default grouping, and
  from 1.5 to 3.3 under the seven of the measurement, the one camera of
  the eight files whose verdict the grouping decides.
- `seattle_backyard`'s ground truth is higher with the response, by 0.006
  of a stored level, and is refused there. With every view read on the
  texels all the views of its point see it was lower by 0.006 and was
  refused for `z`, 1.37: its verdict is the same and the condition that
  gives it is not settled by the data
  ([What is used](#what-is-used)). Its solve file keeps a curve of −2.2
  stops at 217, at a `z` of 7.5, lower by 0.03 (measured on 2026-12-16).

#### The spread of one view's own error

A view's gain is read against the median of its point's other views, so the
held-out leftover holds the noise of those views beside the view's own.
`held_out_view_spread_common_stops` and `held_out_view_spread_chromatic_stops`
are the spread of one view's own error, read from the same views of the same
pair of half fits.

Per channel, let `e_1 … e_n` be the errors of a point's `n` views,
independent and of variance `T`, and `b` the point's own term, which every
view shares (the median of several views has less contrast than any of them,
so a gain against it is not zero where the model is exact). The gain of view
`j` through the model is

```
y_j = e_j − median of the other e_k + b
```

The view and the others are independent, so the variance of `y_j − b` is
`f(n − 1) · T`, with `f(m) = 1 + v(m)` and `v(m)` the variance of the median
of `m` independent normal values over one's (`numeric::median_variance`),
for every `n` from 2 up.

- **The point's term is the mean of the middle gains**, two for an even `n`
  and three for an odd one. For an odd `n` with middle errors `L ≤ M ≤ U`,
  leaving out a view below `M` leaves the median `(M + U)/2`, one above it
  `(L + M)/2` and `M` itself `(L + U)/2`. So the three middle gains are
  `L − (M + U)/2`, `M − (L + U)/2` and `U − (L + M)/2` plus `b`, whose mean
  is `b`. For an even `n` with middle errors `L ≤ U`, the median without a
  view of the lower half is `U` and without one of the upper half `L`, so the
  two middle gains are `L − U` and `U − L` plus `b`. The gains keep the order
  of the errors, so the middle gains are those of the middle errors.
- **Each residual is divided by `√f(n − 1)`** of its own point, so every one
  has the variance `T`, and points of different view counts are pooled as
  equals. The spread is the robust standard deviation of the residuals,
  split into the part common to the channels and the chromatic part as the
  leftover is. A view with a gain and no other view with one is left out.

**Why not a factor on the leftover.** The leftover centres a point's gains on
their median. For an even `n` that is `b`, and the leftover's variance is
`f(n − 1) · T`. For an odd `n` it is the middle view's gain, so the middle
view's residual is zero and every other one grows by half the gap between
the middle errors: the variance is over `f(n − 1) · T`, while the robust
spread is under it, since a share `1/n` of the values are zero. On 200,000
simulated points of normal errors, one channel, the squared robust spread
over `T` is (measured on 2026-12-23):

| `n` | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 14 | 3, 4, 5 and 8 pooled |
|---|---|---|---|---|---|---|---|---|---|
| `f(n − 1)` | 2.00 | 1.50 | 1.45 | 1.30 | 1.29 | 1.21 | 1.21 | 1.12 | |
| Leftover | 2.00 | 0.49 | 1.44 | 1.00 | 1.29 | 1.12 | 1.21 | 1.12 | 1.13 |
| View spread | 1.00 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

The leftover's factor also depends on how alike the three channels' errors
are, since the middle view need not be the same in each, so no factor of the
view counts alone corrects it. Centred on `b`, every residual is the
difference `f` describes.

A reader that compares a view with the median of `m` others multiplies the
view spread's square by `f(m)`, for any `m`; the leftover's square would hold
the other views' noise twice. The colour test is such a reader
([clear-inconsistent-colour.md § The statistic](clear-inconsistent-colour.md#the-statistic)).
The leftover is what the model leaves of the gains as they are read. It is
the figure the reports give, and the images are judged against it.

On the ground truths the spreads are, common / chromatic, in stops, with
what the colour test uses, the view spread over `√(1 + ρ)`, last (measured on
2026-12-23):

| Ground truth | Leftover | View spread | Used by the colour test |
|---|---|---|---|
| `seoul_bull_sculpture`, first | 0.085 / 0.047 | 0.081 / 0.041 | 0.079 / 0.041 |
| `seoul_bull_sculpture`, second | 0.080 / 0.050 | 0.072 / 0.044 | 0.071 / 0.043 |
| `seattle_backyard` | 0.064 / 0.040 | 0.060 / 0.037 | 0.059 / 0.036 |
| `kerry_park`, first | 0.191 / 0.051 | 0.180 / 0.045 | 0.178 / 0.045 |
| `dino_dog_toy` | 0.180 / 0.059 | 0.174 / 0.057 | 0.173 / 0.056 |

Three limits. The medians are taken per channel, so where the three
channels' errors are much alike the chromatic part of a median's error is
larger than `v(m)` times one view's. On 300,000 simulated points of normal
errors per view count, from 2 to 20 views, the chromatic variance reads at
most 7% high with a correlation of 0.5 between the channels and at most 23%
with 0.9, and the common variance at most 4% low (measured on 2026-12-23).
The colour test's consensus is a median per channel too, so its differences
hold the same excess. The medians are also taken per texel, over the views
that have the texel, and `n` counts the views that have a gain, so a point
whose views have different texels is read against fewer than `n − 1` views at
some of them. And the spread is still read through half fits, so it holds
the errors of their records, as the next section says.

#### The standard errors of a record

`image_record_standard_errors` gives, per image, the standard error `σ_t` of
its exposure offset and `σ_x` of each of its channel offsets:

```
σ_t,i = max(τ_t,i, τ_c) / sqrt(w_i)        w_i = Σ over the image's views of (1 − 1/n)
σ_x,i = max(τ_x,i, τ_x) / sqrt(w_i)
```

`n` is the number of views of the view's point that have a gain in every
channel. A view counted for its image weighs a half or more, since `n` is two
or more, so a calibrated image, which has two such views at least, has finite
standard errors. `τ_c` and `τ_x` are the spreads of one view's own error,
common and chromatic, over every view, and `τ_t,i` and `τ_x,i` the same over
the views counted for the image, each residual of
[the section above](#the-spread-of-one-views-own-error) first divided by the
root of one plus the variance its half fit's record of its image adds
([below](#the-records-part-of-the-leftover)). The residuals are those of the
pair of half fits the images are decided on. An image with no view counted has
infinite standard errors.

**Why the weight.** The record of each channel, `u = Δt_i + c_i,ch`, and the
point's own term `s_p,ch` are fitted together. A view tells the record of its
image only by its difference from the mean of its point's `n` views. That
difference moves by `1 − 1/n` for a unit of `u`, and for errors of variance
`T` it has the variance `(1 − 1/n) T`, so the view adds `(1 − 1/n) / T` to
what is known of `u`, and the record's error has the variance `T / w_i`. It
is `T / n_i` only for points of many views; a record fitted on points of two
views has twice that variance. This is the noise of the point's other views, counted
where the record holds it: `1 / (1 − 1/n)`, which is `f(n − 1)`, the factor of
that noise in the leftover, for two and three views and less for more, since
the fit's term per point takes out part of the noise of the median.

This leaves out how the records' errors go together. They sum to about zero
over a connected set, since the set is recentred, and where the images' views
are spread evenly over the points of `v` images the difference of two records
has the variance `(1 − 1/v)` times the sum of their two. Where images share
points only along a chain, the difference of two records far apart on it is
off by more than the two say: a record's standard error is its error against
the images it shares points with, which are those a view of it is compared
with.

**The two parts.** The error of the record in the three channels has the
covariance of one view's error over `w_i`. The exposure offset is the mean of
the three and the channel offsets each one's difference from it, so their
errors are those of the mean and of the differences, and the covariance is
`σ_t,i² 11ᵀ + (3/2) σ_x,i² (I − 11ᵀ/3)`: an exposure error moves the three
channels together, and the channel offsets' errors sum to zero, each with the
variance `σ_x,i²`. That covariance takes the exposure offset's error as
uncorrelated with the channel offsets' errors, and those errors as spread
alike over the three channels; two numbers per image hold no more.

**With view-direction terms** the exposure offset's standard error is that of
the fit that holds them, and the channel offsets' stays `σ_x,i`, since the
terms are equal in the three channels:

```
σ_t,i = max(q_i, 1) · sqrt(Σ a_v T_v) / Σ a_v        over the image's views v
a_v   = 1 − 1/n − h_v        h_v = (d_v − d̄)ᵀ (Σ_k (d_k − d̄)(d_k − d̄)ᵀ + λ I)⁻¹ (d_v − d̄)
T_v   = η² + k s_v²/n_v
```

with `d̄` the mean of the directions of the point's `n` views and `h_v` how much
of the view its point's coefficients take. A view of a point with
a term says less of its image than `1 − 1/n`, and errs by less than it would
about a level alone. `h_v` is taken at every point, as the fit eliminates the
coefficients of every point. `q_i` is the robust standard deviation of the
errors of the image's views, each against the fit of its point's level and term
to the other views and over the standard deviation expected of it; it is
floored at one for the reason the pooled spread is a floor below.

**What was measured.** Synthetic tiles of twelve images that need no record,
every view off by 0.1 stops per channel, on points of `n` views, 200
calibrations of 12 and of 40 views of each image and 40 of 120 (on
2026-12-23). The error is that of the difference of two records, which does
not turn on the recentring. The three right columns give its square, common /
chromatic, over the sum of the two records' `T / n_i`, of their `T / w_i` and
of their squared standard errors:

| Views of a point | Views of an image | Over `T / n_i` | Over `T / w_i` | Over `σ²` |
|---|---|---|---|---|
| 2 | 12 | 2.09 / 2.08 | 1.04 / 1.04 | 0.77 / 0.80 |
| 2 | 40 | 1.98 / 1.96 | 0.99 / 0.98 | 0.85 / 0.87 |
| 2 | 120 | 1.99 / 2.15 | 0.99 / 1.07 | 0.94 / 1.02 |
| 3 | 12 | 1.46 / 1.48 | 0.97 / 0.99 | 0.73 / 0.76 |
| 3 | 40 | 1.47 / 1.46 | 0.98 / 0.97 | 0.85 / 0.87 |
| 3 | 120 | 1.59 / 1.42 | 1.06 / 0.95 | 0.98 / 0.89 |
| 8 | 12 | 1.09 / 1.11 | 0.95 / 0.97 | 0.70 / 0.78 |
| 8 | 40 | 1.10 / 1.09 | 0.96 / 0.95 | 0.83 / 0.87 |
| 8 | 120 | 1.11 / 1.02 | 0.97 / 0.89 | 0.90 / 0.84 |

What keeps the last column under 1 is the larger of the two spreads. A robust
spread read from few views scatters, and the larger of it and the pooled one
is over the truth on average, even where every image scatters alike: its
square is 1.23 / 1.19 times the truth for 12 views and 1.14 / 1.10 for 40
(100,000 draws of normal errors each).
The pooled spread is a floor because a few views that happen to agree do not
show that the image's views scatter less than everyone's.

**They are optimistic on photographs.** They take an image's views as
independent measurements, and nearby patches of one photograph share part
of the leftover, so `n_i` views hold fewer than `n_i` independent ones.
The response's standard error is read over whole photographs for this
reason ([condition 3](#what-is-kept)).

#### The records' part of the leftover

A held-out residual is read through a half fit, whose image records are
estimates, so it holds their errors beside the view's own. With `e` a view's
own error, of variance `T`, and `d_i` the error of the half fit's record of
its image `i`, the view's gain through the model is off by `e − d_i`, and

```
Var(d_i)     = T / w_i           w_i the weight of the image's views in the half the fit was made on
Var(e − d_i) = T · (1 + 1/w_i)
κ²           = T · (1 + ρ)       ρ the mean of 1/w_i over the held-out views
```

with the weight of [the section above](#the-standard-errors-of-a-record), a
view of a point of `n` views counting `1 − 1/n`.

The views a residual is read against are off in the same way, so the ratio
holds for the residual too. The leftover is a robust standard deviation over
residuals whose variances differ, and its square is that of their mean
variance to first order in `1/w_i`. `ρ` is
counted over the views with a residual whose image has a record in the half
fit they are read through. A half holds about half of an image's views, so
`ρ` is a little over twice the calibrated images over the observations used.
An image whose views scatter more than the
others' has the same ratio, its record's error being that much larger too.

**One ratio per part.** `held_out_record_variance_ratio_chromatic` is that
`ρ`. Where no point has a view-direction term the errors of the common and of
the chromatic part fall by the same weight, and
`held_out_record_variance_ratio_common` is the same number. With terms the two
are different quantities. The exposure offset has the error of a fit that holds
the terms, `V_i = Σ a T / (Σ a)²` over the image's views in the half
([above](#the-standard-errors-of-a-record)), while `κ_c²` holds what the terms
say, so

```
ρ_common = V̄ / (S² − V̄)        S the common view spread, V̄ the mean of V_i over the held-out views
```

On the ground truths with terms it is an eighth to two fifths of the chromatic
ratio.
One ratio for both would take that many times too much out of the common part,
or leave the records' part in the chromatic one. Each reader takes the ratio of
the part it reads: the colour test divides the square of each spread by one plus
its own, and so does [the calibration of the images that are not
calibrated](#the-record-of-an-image) with the two leftovers.

`κ²` is the square of the leftover or of the view spread: the records' errors
are the same share of both. A reader that counts an image's record error as
a term of its own divides the square of the one it uses by `1 + ρ`, so that
the records are not counted twice: the colour test does, with the view
spread
([clear-inconsistent-colour.md § The statistic](clear-inconsistent-colour.md#the-statistic)).
The leftover itself is reported whole, and the images are judged against it
whole ([What is kept](#what-is-kept)).

`ρ` is a mean over the images, and dividing by `1 + ρ` takes the records'
part out of the pooled leftover, not out of each residual by its own
image's count. That is enough for a reader that uses `κ²` as one figure for
every image, as the colour test does: the test's allowance for a poorly
determined image is in that image's own standard errors.

This was measured on synthetic tiles of twelve images whose points have
eight views each, every view off by 0.1 stops per channel, over 400
calibrations of 18 points and 400 of 60. The "error" rows are the squared
difference of a view of a point no fit saw from the median of its seven
others, over what it is with the true records; the "expected" rows are the
expected variance `f(7) κ² + S_p` for it, common part / chromatic part, over
the same with records fitted to 600 points, `κ²` being the leftover's square
(measured on 2026-12-23). Every point has eight views, so the view spread's
square is close to one factor times the leftover's in every column:

| | 18 points | 60 points |
|---|---|---|
| `ρ` | 0.21 | 0.059 |
| `κ²`, over that of 600 points | 1.22 / 1.23 | 1.05 / 1.06 |
| `κ² / (1 + ρ)`, over the same | 1.01 / 1.03 | 1.00 / 1.01 |
| Error | 1.10 / 1.11 | 1.03 / 1.03 |
| Expected, with `κ²` | 1.32 / 1.33 | 1.08 / 1.08 |
| Expected, with `κ² / (1 + ρ)` | 1.12 / 1.13 | 1.02 / 1.03 |

The expected error stays a little above the error at 18 points, since an
image's spread is never taken below the pooled one
([The standard errors of a record](#the-standard-errors-of-a-record)). On the
first ground truths `ρ` is 0.036 on `seoul_bull_sculpture`, 0.026 on
`seattle_backyard`, 0.029 on `kerry_park` and 0.008 on `dino_dog_toy`.

### The limits of the response, as measured

These were measured on 2026-12-15 on the eight checked-in reconstructions,
on the tiles a calibration read that day, with a pixel at `0` clipped. They are limits of the term as it is, not
conditions the calibration checks.

**The model-free reading.** For a pair of photographs of one camera that see
a common point, the pair's exposure difference `d` is the mean, over the
point's texels that both store with a brightest value from 16 to 127, of how
many stops brighter the brighter photograph is under the sRGB decode; pairs
with `d` of 0.2 stops or more are read. Over the texels whose brightest
stored value in the brighter photograph is in a band, 128–159, 160–191 or
192–223, the same difference divided by `d` says how much of the exposure
difference the photographs keep at that brightness: 1 for a camera whose
curve is the sRGB curve, less for a shoulder. Each figure is the median over
the pairs. It reads no model, so it can be set against what a fitted curve
predicts for the same pairs. Read the same way with `d` from the texels at
16 to 63, the bands 64–95 and 96–127 test the sRGB curve below 128, where
the model takes it as exact.

| File | 128–159 | 160–191 | 192–223 | 64–95, 96–127 against 16–63 |
|---|---|---|---|---|
| `dino_dog_toy`, ground truth | 1.04 | 1.04 | 1.06 | 0.84, 0.71 |
| `dino_dog_toy`, solve file | 1.00 | 0.91 | 0.77 | 0.80, 0.64 |
| `seoul_bull_sculpture`, first ground truth | 0.89 | 0.82 | 0.78 | 0.95, 0.86 |
| `seoul_bull_sculpture`, solve file | 1.13 | 0.85 | 0.80 | 0.90, 0.99 |
| `seattle_backyard`, ground truth | 0.66 | 0.46 | 0.30 | 1.04, 1.02 |
| `seattle_backyard`, solve file | 0.95 | 0.72 | 0.55 | 0.85, 0.98 |
| `kerry_park`, first ground truth, cameras 0 and 1 | 0.79, 0.79 | 0.58, 0.68 | 0.45, 0.51 | 1.20, 1.10; 1.16, 0.93 |
| `kerry_park`, second ground truth, cameras 0 and 1 | 0.80, 0.79 | 0.58, 0.68 | 0.43, 0.48 | 1.14, 1.05; 1.12, 0.89 |

- **Every checked-in dataset shows a shoulder.** `seattle_backyard`'s is
  large: its ground truth's pairs keep 0.66, 0.46 and 0.30 of their
  exposure difference in the three bands. The curve fitted on its solve
  file (`b` −4.13) predicts 0.86, 0.48 and 0.30 there, nearer that reading
  above 160 than the curve its ground truth fits (`b` −1.42, not kept),
  which predicts 0.95, 0.76 and 0.60; the solve file's own pairs read
  0.95, 0.72 and 0.55. `seoul_bull_sculpture`'s is mild, about 0.8 between
  stored 160 and 224. `kerry_park`'s two ground truths read alike.
- **The form `b · q²` from 128 is too stiff at the onset.** It cannot
  compress much just above 128 without compressing more further up:
  `kerry_park`'s second ground truth reads 0.80, 0.58 and 0.43 for camera 0
  where its kept curve predicts 0.87, 0.49 and 0.31, less at the onset and
  more above it, and `seattle_backyard`'s ground truth reads 0.66 at 128 to
  159 where neither file's curve predicts less than 0.85.
- **`dino_dog_toy`'s photographs differ from the sRGB curve below 128**:
  against 16 to 63, they keep 0.84 and 0.71 of an exposure difference at 64
  to 95 and 96 to 127, and above 128 they read as the range below does
  (1.04 to 1.06). The gauge takes the sRGB decode at and below 128 as
  exact ([The gauge](#the-gauge)): a difference there cannot enter the
  curve, and a fit reads it as a smaller stop, which shrinks the exposure
  offsets of the camera's photographs as the gauge's second freedom does
  with a `γ` under 1. That is what the slope of `dino_dog_toy`'s exposure offsets
  against EXIF exposure shows without the term, 0.79; with it the slope is
  1.09, the curve above 128 setting part of the size of a stop. Neither is
  1, and the form has no term that would make it so.
- **A ground truth and a solve file of the same photographs can get
  different verdicts.** `seattle_backyard`'s solve file keeps its response
  and its ground truth does not, and `seoul_bull_sculpture`'s two are
  refused by different conditions. Their points differ, and with them the
  half fits: `seattle_backyard`'s ground truth's two half fits give −2.79
  and −0.81, its solve file's −4.10 and −4.05. Which difference between
  the points causes it is not established: by the reading above, the
  ground truths' pairs span as much exposure as the solve files' (a median
  `d` of 0.37 and 0.35 stops on `seattle_backyard`'s and
  `seoul_bull_sculpture`'s ground truths, 0.31 and 0.32 on their solve
  files).
- **Condition 2 is read on one split of the points, and on the files that
  keep no response its sign moves with the split.** With the points split
  in halves by six other hashes of the point index, as well as the default
  (a measurement, not what the calibration runs), the camera's pooled
  leftover is lower with the response in all seven splits on every file
  that keeps one: by 9% to 10% on `dino_dog_toy`'s ground truth, by 2% to
  3% on its solve file, by 11% to 29% on `kerry_park`'s cameras and by 0.1%
  to 3.1% on `seattle_backyard`'s solve file. On the three files that keep
  none it is within −1.6% to +2.9% of the figure without, of both signs,
  and none of them keeps a response in any split: where condition 2
  passes, `z`, which does not depend on the split, refuses it. A channel's
  own figure moves more: on `seattle_backyard`'s solve file a channel's
  leftover with the response less the one without is, as mean and standard
  deviation over the seven splits, −0.08 ± 0.02 stored levels in green,
  +0.02 ± 0.04 in red and −0.004 ± 0.02 in blue, which is why the condition
  does not count channels.
- **Grouping by image index splits a rig's simultaneous frames.** (A
  camera of eight photographs or fewer is not grouped by a hash, and its
  frames can fall in one group with another camera's or not.) On
  `kerry_park` the left and right photographs taken at one moment are two
  images whose indexes hash to their own groups, so a refit leaves one out
  and keeps the other. Where the two share an error (one exposure decision,
  one moment's light) the spread of the refits understates it, and `z` is
  optimistic.
- **Eight groups give a standard error that moves with the grouping, and
  one photograph can dominate it.** Over the seven groupings the standard
  error of a coefficient varies about twofold (0.093 to 0.187 on
  `dino_dog_toy`'s ground truth, 0.52 to 1.07 on `seattle_backyard`'s solve
  file). On `seattle_backyard`'s ground truth, leaving out
  `seattle_backyard_26.jpg` alone moves the coefficient by +0.97, where no
  other photograph moves it by more than 0.25; under the default grouping
  its group's refit moves it by +0.97 and no other group's by more than
  0.41.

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
  are the point's calibrated views. The calibrated views have their own
  texels among themselves by the joint calibration's rule
  ([What is used](#what-is-used)), with the number of calibrated views a
  point needs in place of `min_observations`: a texel is a calibrated
  view's own where the view sees it, that many calibrated views see it and
  none that sees it clips it; a calibrated view left with fewer than
  `min_texels` is taken out and the texels counted again; and a point left
  with fewer calibrated views than it needs is not used. The observation is
  read on the texels it sees and does not clip of those that enough
  calibrated views have, each against the median of the calibrated views
  that have it. So a texel that one calibrated view does not see is still
  compared, where enough others see it. `common_texel_count` sums, over the
  observations, the texels the observation sees that enough calibrated
  views see, and `clipped_texel_count` those of them that are clipped in
  the observation or in a calibrated view that sees them. An observation
  left with fewer than `min_texels` is not used. The texels are taken per
  observation, not per point, so a blown-out added image costs another
  added image no texel.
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
of the point's calibrated views that have the texel, each read through its
camera's response and divided by its record and its vignetting. `s_p,ch` is
the point's own term: the median, over the point's calibrated views, of the
`y` of each one against the other calibrated views, read as the joint
calibration reads a point of those views alone, each on its own texels
among them, whether or not the added view sees them.

Where the point has a stored view-direction term, what the term says of each
view, `b_p · d` for the view's direction, is divided out of the added view and
of every calibrated one before the gains are read. The settled records were
fitted beside those terms, so a record fitted without them would hold the
dependence the others leave to the points. The term is held as it is, and so
are the figures.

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
  calibration and added come out 0.058, 0.074 and 0.070 stops from their
  joint records, each brighter than the images around it; with it they are
  0.028, 0.008 and 0.026 ([below](#what-it-reports)). `b_p` for a view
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
with the leftover the caller gives in place of the pooled one. The figures
judged are

```
e_t,i = max(s_t,i, κ_c) / sqrt(n_i)
e_x,i = max(s_x,i, κ_x) / sqrt(n_i)
```

with `n_i` the views the record was fitted on, `s_t,i` and `s_x,i` the
robust standard deviations of the means over the three channels of those
views' `z` less the record and of each channel's difference from that
mean, and `κ_c` and `κ_x` the settled calibration's held-out leftover,
common and chromatic. The image is `NewlyCalibrated` where `e_t,i < κ_c`
and `e_x,i < κ_x`, and also where a part's leftover is exactly zero and
two or more views agree exactly in it. Otherwise it keeps the identity
record, `NotCalibrated`. An image that was calibrated in the model given
is `AlreadyCalibrated` and is not measured. `not_calibrated_reasons` says
why each `NotCalibrated` image was left so (`UncalibratedImageReason`):
`NoComparableView` where no view of it could be compared with calibrated
views, so no record was fitted, and `StandardError` where a record was
fitted and one of the two is not below its leftover, with the part
where it is furthest above it (as the ratio of the two, a part whose
leftover is 0 counting as furthest, the exposure offset of two as far)
and the two figures there. `image_record_standard_errors` holds the
standard errors `σ_t,i` and `σ_x,i`, the same two with `κ_c √(φ̄ / (1 +
ρ_common))` and `κ_x / √(1 + ρ_chromatic)` in place of `κ_c` and `κ_x` under
the `max`, `φ̄` being the mean over the image's views of the share `φ = η²/η₀²`
for a view of a point with a view-direction term and of `1` for any other, for each image that was not calibrated,
`INFINITY` where it has no usable view, and `NaN` for an image that was
calibrated already.

- The spread of the `z` is what the record is the mean of, whole: a `z` holds
  the noise of the calibrated views it is compared with, and so does the
  record, and it is read through settled records, not half fits. So nothing
  is taken out of the spread, and `n_i` is the number of the views. The
  leftover that stands for it does hold the errors of half fits' records, and
  `1 + ρ` takes them out, `ρ` being the settled calibration's
  `held_out_record_variance_ratio_common` or `_chromatic`. The common leftover
  holds what the view-direction terms say as well, which is divided out of the
  views, and `φ̄` takes that out. The image is judged against the leftover whole
  on both sides, `e_t,i` and `κ_c` alike. On synthetic images added to twelve
  settled ones, on points of 3 to 8 views, a record's squared error was 0.88 to
  1.07 times its squared standard error with 12 views and 0.94 to 1.07 times
  with 40 (1,500 images each, measured on 2026-12-23).
- `s_t,i` and `s_x,i` are read on the views the record was fitted to,
  where the joint calibration reads held-out residuals. One number per
  channel is fitted to `n_i` values, so the in-sample spread reads low by
  about `sqrt((n_i − 1) / n_i)`, and the larger of it and the leftover is
  taken, as in the joint rule. A record's standard error does not include the errors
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
those of the joint calibration, and five of its own for a
`SettledColourCalibration` that does not fit: `ModelSize` where the model
does not hold one record per image and one vignetting per camera of the
reconstruction, `ConnectedSetCount` where the sets are not one per image,
`HeldOutLeftover`, `HeldOutRecordVarianceRatio`, and `ViewDirectionTerms` where
a coefficient is not finite or the share is not from 0 to 1.

Measured with the default options, on images withheld from a joint
calibration (their photographs not given), which leaves them not
calibrated, and then calibrated by this function. Each record is compared
with the one a joint calibration of every image gives the same image, with
both in one frame: the two calibrations' frames differ by a constant per
channel, taken as the mean difference of the records both calibrated
jointly. The figure is the largest of the three channels' differences,
and the images are named by index, from 0. The joint calibrations keep
`dino_dog_toy`'s response and refuse `seoul_bull_sculpture`'s, both with
the images withheld and without. `seoul_bull_sculpture`'s camera keeps its
vignetting in the joint calibration of all seventeen and not in the one
with three withheld (`NotDetermined`, at a `p` of 0.096); both of
`dino_dog_toy`'s keep it. These figures and the table's were measured on
2026-12-16, with a pixel at `0` clipped.

| Dataset | Withheld | Views fitted on | Stops from the joint record | The other images' records between the two joint calibrations |
|---|---|---|---|---|
| `seoul_bull_sculpture`, first ground truth | images 2, 9, 14 of 17 | 100, 56, 73 | 0.025, 0.004, 0.028 | up to 0.048 |
| `dino_dog_toy` ground truth | images 5, 30, 60, 80 of 85 | 479, 324, 164, 121 | 0.002, 0.004, 0.015, 0.010 | up to 0.013 |

The added records differ from their joint records by about as much as the
records of the images that were never withheld move when the three or
four are left out of the joint calibration. On `seoul_bull_sculpture` that
is most of the difference: leaving out three of seventeen moves the
records of images 0 to 8 by about −0.025 stops and those of images 10 to
16 by about +0.03, and each added record follows the images around it.
The standard errors of the seven records are 0.010 to 0.021 stops for the
exposure offsets and 0.003 to 0.008 for the channel offsets (measured on
2026-12-23, with the withheld photographs all black). On
`dino_dog_toy` the calibration of the four takes 0.56 s after the
photographs are decoded, where the joint calibration of the 85, which keeps
the response, takes 14.2 s, and one that fits no response 7.1 s, since it
too runs the fit on every point and the refits that judge the vignetting
(each the best of three runs, measured on 2026-12-16). [What is
kept](#what-is-kept) gives 12.99 s and [Implementation
notes](#implementation-notes) 13.5 s for the same joint calibration,
measured at other times: the time of a calibration varies by a tenth or
more between sets of runs.

## Implementation notes

- **Without a response or view-direction terms the three channels are solved
  separately.** No
  unknown is shared between channels once each image's unknown is
  `u_i,ch = Δt_i + c_i,ch`, so a fit that holds neither is three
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
  grow with its square. A point's view-direction coefficients are eliminated
  in the same pass, after its levels: the three numbers are one 3 × 3 solve
  under the weights, whose inverse is made once per set of weights, so 3,693
  coefficients on `dino_dog_toy` add no unknown to the conjugate gradients.
- **Under a fit with terms a view of an image not fitted has no row**, since
  its record would stay at the identity and its point's coefficients would take
  the difference.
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
- **The tiles are kept as stored bytes** on the point's texels, those that
  are some view's own, three per texel and view, and decoded through a
  256-entry table each round, so the memory is a quarter of what linear
  `f32` tiles would take. Where a point's views do not all have every one
  of those texels the point carries one flag per view and texel, and what a
  view stores on a texel that is not its own is not read. A point whose
  views all have every texel carries no flags.
- **One reading serves a point with flags and a point without.** With
  flags, the views that have a texel are gathered before the sort that
  gives the medians, and a view's values and targets are gathered onto the
  texels it is read on before its gain is fitted; the arithmetic and its
  order are otherwise those of a point without flags.
  So a point with every flag set reads the same to the bit as a point with
  none, which a test checks, and a reconstruction whose views all see every
  texel of their points is calibrated to the same bits as under a rule
  that keeps the texels every view sees. Measured on 2026-12-16: given the
  texels that rule keeps, the calibration returns the model of the
  calibration that kept them, to the bit, on the nine checked-in
  reconstructions and the demo scene, and the same report but for
  `common_texel_count` and `clipped_texel_count`, which count the texels
  enough views see and not those every view sees; on the demo scene those
  two are the same as well.
- **A view's own texels are decided once, at the render.** No fit changes
  them. A refit that leaves a group of photographs out reads each view
  left on its own texels that another view left has too.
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
  responses where some camera has data for one. The fit of the candidate
  terms on every point and the refits of the jackknife, one per group that
  holds a used view and so eight at most, run in every calibration that has
  a used view, whether or not a response is a candidate, since they judge
  every camera's vignetting as well ([What is kept](#what-is-kept)); a fit
  with a response takes more rounds ([The fit](#the-fit)), and a refit
  starts from the fit on every point and takes two to seven rounds on the
  checked-in datasets. With the photographs decoded beforehand, rendering
  the tiles and calibrating takes 13.5 s on `dino_dog_toy`'s ground truth
  and 4.8 s on `kerry_park`'s second, whose passes hold the responses, and
  1.3 s on `seattle_backyard`'s ground truth and 0.53 s on
  `seoul_bull_sculpture`'s first, whose responses are refused by condition
  2, so that only the pair of half fits holds one; each runs 13 fits (each
  the best of three runs, measured on 2026-12-17; three such sets of runs
  gave 13.5 to 13.8 s, 4.8 to 4.9 s, 1.26 to 1.32 s and 0.53 to 0.55 s).
- **What a view's own texels cost.** In the same sets of runs the
  calibration that read every view on the texels all the views of its
  point see took 12.9 to 13.0 s on `dino_dog_toy`'s ground truth, 5% less,
  and 4.8 to 4.9 s on `kerry_park`'s second and 0.51 to 0.55 s on
  `seoul_bull_sculpture`'s first, the same within the runs; on
  `seattle_backyard`'s ground truth it took 3.0 to 3.3 s, in the 22 fits
  of a response that reaches the passes and is dropped there. The 5% on
  `dino_dog_toy` is in the fits, the render taking 1.0 s in both; where in
  them it goes was not found. A copy of `dino_dog_toy`'s ground truth with
  a 12 × 12 block cleared in one view of every point, so that every point
  carries flags, takes 14.4 s where the copy with nothing cleared takes
  13.9 s.
- **The sample positions are the render's.** `view_tile_sample_positions`
  and `render_view_tile_on_surface` build their warp with one function, and
  a test reads the photograph bilinearly at the returned positions and
  compares with the bilinear tile.
- **A cancel is checked where the time goes**: per point while rendering,
  per point while the gains are read, and at every iteration of every
  conjugate-gradient solve, of which one fit runs nine a round, or three
  where it holds a response or view-direction terms.
- **The fits are counted, thirty-two in all** (`FIT_COUNT`), in this
  order: two half fits with every camera's vignetting; two that add a
  response for every camera that has data for one; for each of the two
  passes, the fit of the candidate terms on every point and the eight
  refits that each leave out a group of photographs; two half fits with
  the terms kept and every observed image; two with the terms kept and the
  images kept; the fit on every point; and those last five again with no
  response, which replace them where that fit holds a response and does
  not converge. The pair with the responses is run only where some camera
  has data for one; the second pass only where the first dropped a term
  and kept another, and a refit only where its group holds a used view;
  the pair with every observed image only where the terms kept are not
  those of one of the first two pairs; the pair with the images kept only
  where an image is not calibrated; the fit on every point is the last
  pass's, not run again, where that pass dropped no term and every
  observed image is calibrated; and the last five only where the fit on
  every point holds a response and does not converge. Every fit's count is
  reported whether or not it runs, so the last count a collector sees is
  the same for every input: the phase `fit colour model` counts fits of
  thirty-two. The fits that settle the shrinkage of the view-direction terms
  are part of the pair they settle and are not counted there: the phase
  `settle direction terms`, inside `fit colour model`, counts the repeats of
  the pair, from one, each time a pair is settled. The number of fits is
  reported once, so it rises strictly. With no view-direction term, on
  the checked-in reconstructions 13 fits run where a response is kept
  (`dino_dog_toy`, `kerry_park`, `seattle_backyard`'s solve file) and
  where none is proposed (the ground truths of `seoul_bull_sculpture` and
  `seattle_backyard`), and 22 where a response is proposed and then
  dropped (`seoul_bull_sculpture`'s solve file).

## Determinism and precision

The parameters are `f32`, in stops. The held-out leftover they are judged
against is 0.06 stops or more in every channel of the four checked-in
datasets, and 0.04 stops or more in each of its common and chromatic parts,
which the images are judged against, and an `f32` near 1
resolves `1.2e-7`. Applying the model is `f32` arithmetic: its input is an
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
coefficient is judged by its own standard error, of 0.18 or more on every
camera of the checked-in reconstructions that reaches it, and the covered
level is a quantile of whole stored values, which is whole or between two
whole values. A response's standard error is taken in `f64` from the
refits' `f32` coefficients, `z` is the `f32` quotient of the coefficient
and it, and the grouping of the photographs is read from the images'
indexes, their cameras and which of them have a used view, so none of it
depends on the order in which anything runs.

The gain of a view is `f32` arithmetic: a ratio of two sums of one product
per texel. A sum's rounding is bounded by the term count times `6e-8` of its
value, `3.5e-5` for the 576 texels of a 24 × 24 tile, which is `5e-5` stops,
a sixtieth of the 0.003-stop tolerance. The response regressor and the
mean difference in stored levels are `f32` sums over the same texels, with
the same bound. A median or quantile of `f32` values, such as the per-texel
targets and consensus, a point's own term, the trim bound and the covered
radius, is taken in `f32` by `sfmtool_core::numeric`'s generic functions: a
median selects its values and rounds once, in the even-count mean of the two
middle ones, and a quantile interpolates once between two of them. The
covered level's quantile is taken by `quantile_of_counts` from the counts of
the whole stored values, in `f64`: both order statistics are whole numbers,
held exactly, the interpolation between them rounds once, and the level is
then stored as `f32`. The least-squares solve is `f64`: its
sums run over every observation, the system is singular along the gauge, and
the vignetting columns are close to collinear.

The result does not depend on the thread count. Points are rendered and
their gains read in parallel, each point by one thread, and collected in
point order; the fit itself is sequential.

The calibration of images that are not calibrated has the same properties.
Its gains are the same `f32` arithmetic. An image's record is a weighted
mean of at most a few thousand values of under a few stops, taken in `f64`
by the same Huber location and robust standard deviation the fit applies to
its `f64` residuals, and stored as `f32`. The images are fitted one
after another in image order.

The view-direction coefficients are solved for in `f64` with the records and
held as `f32`, which a save rounds to `float16`.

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
  and counted when one image is 2.6 stops over, a texel over a pixel with
  one channel at `0` used and one over a channel at `255` not, the phases and counts in
  order, a cancel when the fit begins and before the render, and the errors
  for options out of range and a views slice of the wrong length;
- a tile through the identity model giving back every byte of the tile and
  the same self-similarity reading, and the sample positions reproducing
  the bilinear render;
- the calibration of a copy of `seoul_bull_sculpture`'s first ground truth
  in a temporary directory: calibrated, one connected set, recentred, and
  the held-out leftover in a stated range;
- the view spread: `own_errors` giving each view's error less the median of
  the others over `√f(n − 1)` for points of 2, 3, 4, 5, 8 and 14 views with a
  term common to the views, and nothing for a gain with no other beside it;
  and a calibration of synthetic tiles whose view spread over `√(1 + ρ)` is
  the error injected per view, within 12% of its variance, on points of 2, 3,
  4, 5 and 8 views and of all of them together, where the leftover is over
  it by 15% or more;
- the standard errors of a record: over synthetic calibrations of twelve
  images with 12 and with 40 views each, on points of 3 and of 8 views, the
  squared error of the difference of two records within 15% of the sum of
  their squared standard errors, once what the larger of the two spreads
  adds is taken out;
- an image each of whose views is the only one of its point with a gain in
  every channel left not calibrated, alone and with one view that is not, and
  the calibration of the other images stored;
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
  the test that fails without the point's own term. The records of the other
  fourteen are within 0.07 stops between the two joint calibrations: 0.038 at
  most as the photographs are, and up to 0.062 with every byte of them moved
  by one level at random.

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
  within 0.7 stops of their mean, were stored through a shoulder of −1.5
  stops at 255: the response calibrated with no reason, the covered level
  the quantile of the texels, the curve at it within 0.05 stops of the
  truth's, `z` above five times the threshold (it is 32) and equal to the
  coefficient over its reported standard error, the records the truth's to
  0.05 stops, and the leftover in stored levels lower in every channel than
  that of the same tiles calibrated with no response; and the same
  photographs stored through the sRGB curve giving a curve within 0.02
  stops of zero at its covered level whatever the rule decides.
- **No response where the data do not determine one**: photographs all at
  one exposure, where a curve changes every view of a point alike, left not
  calibrated with a coefficient of zero and a covered level set, for one of
  the reasons a fitted camera can have, `NotConverged` among them, with
  `NotDetermined`'s figures being the reported `z` and standard error and
  `z` under the threshold, and `NotBetter`'s figure with the response not
  lower than its figure without, with no standard error or `z` read; that
  calibration, which keeps no response, giving the model, every figure in
  stops and in stored levels, every standard error, the rounds and
  `converged` of the calibration that fits no response, to the bit; dim
  photographs with no texel above 128 given `NoData` and a `NaN` standard
  error and `z`; and each reason's name.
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
  207, the fit on every point converged, and the model, the figures in
  stops and the rounds those of the calibration that fits no response, to
  the bit, with the leftover in stops within 0.008 of 0.089 in red and
  0.1175 in blue and within 0.006 of 0.0785 in green, and in stored levels
  within 0.15 of 3.15, 2.59 and 3.17. The leftovers depend on the decoder of
  the photographs and on the last bits of the arithmetic: the last steps of
  `λ` are close to the 2% that ends them, so a small change decides how many
  are taken. Over calibrations with a share of the photographs' bytes, from a
  thousandth to all, moved by one level at random (on Windows, 2026-12-25),
  they were 0.086 to 0.092, 0.076 to 0.081 and 0.114 to 0.121 stops and 3.10
  to 3.21, 2.53 to 2.65 and 3.10 to 3.24 levels; each bound is about twice as
  wide as the farthest of these is from its middle, or more. A calibration
  that reads each half through its own fit is outside green's, at 0.070 stops.
  The reason is not pinned because on real photographs the figures each
  condition compares can sit near their bars: 58 of 80 such calibrations gave
  `NotBetter`, by which the pooled leftover in stored levels is not lower with
  the response, and 22 `NotDetermined`, at a `z` of about 0.2. Each reason is
  tested on its own below, with a wide margin.
- **The keep rule** in its two parts. On the half fits
  (`response_reason_on_half_fits`): a pooled leftover in stored levels 30%
  lower with the response passing; 30% higher not better, with the two
  figures; a tie, and a `NaN` with the response or without it, not better,
  each with its two figures to the bit; several conditions failed together
  giving the first of `NotConverged`, `NotIncreasing`, `NotBetter`. On the
  jackknife (`response_reason_on_jackknife`): `z` of 10 kept and of 1 not
  determined with `z`, the threshold 3 and the standard
  error; `z` exactly 3 and an infinite one kept and a `NaN` one not; the
  first of `NotConverged`, `NotIncreasing`, `NotDetermined`. And
  `response_z`: the coefficient over its standard error in absolute value,
  `0` for a zero coefficient whatever the standard error, `0` for an
  infinite standard error and infinite for a zero one, and `NaN`, read as
  `NotDetermined`, for a coefficient that is not finite or a standard error
  that is `NaN`.
- **A response refused on its half fits is in no pass**: one camera's
  photographs with half of the points stored through a shoulder of 3 stops
  at 255 and the other half through the sRGB curve, so that each half
  fit's curve is wrong for the other half and the camera's pooled leftover
  in stored levels is about a tenth higher with the response: `NotBetter`,
  no standard error or `z` read, the vignetting kept in one pass, and the
  two pairs of half fits, the fit on every point and one refit per group
  holding an image run in all, counted by the calibration's own count of
  the fits it runs; and the same photographs all through the shoulder,
  both terms kept in one pass of the same number of fits, the model being
  that pass's fit on every point, not run again. The same calibration with
  the passes' fits held to one round
  (`CalibrationTestOptions::jackknife_max_rounds`, a test option) passes
  the half fits and is refused by the first pass as `NotConverged`, its
  standard error and `z` read; the vignetting is not dropped with it but
  judged in a second pass with no response, whose fits are held to one
  round too, so it is `NotConverged` as well; and the model and figures are
  those of the calibration that fits no response under the same cap, which
  takes one pass, to the bit. No constructed case makes a refit end on a
  curve that is not increasing; the order of the jackknife's reasons is
  tested on `response_reason_on_jackknife` above.
- **The hold of the trimmed texels**: synthetic tiles of six texels a point,
  each moved by up to six levels, whose fit with the trimmed texels chosen
  afresh every round does not meet its tolerance in 60 rounds, so the
  response is `NotConverged`, and with the hold after six rounds converges,
  with no camera `NotConverged` and the report `converged`.
- **A fit that ends on its cap**: a shoulder whose calibration converges
  with the default cap, calibrated with `max_rounds` 2: the response
  `NotConverged` and not calibrated, and the fit on every point ending on
  its two rounds with `converged` false.
- **Too few photographs**: twenty-five images stored through a
  shoulder of 3 stops at 255, two of them of camera 1, so that camera, which
  passes the half fits, has an
  infinite standard error, a `z` of 0 and its response `NotDetermined`,
  while camera 0, of the other twenty-three, has a finite standard error and
  keeps its response. One image has a single view and is not calibrated,
  so the model is fitted after the two passes, with the images kept, and
  `judged_fit_returned` is false: 27 fits in all. **A model's fit with a
  kept response that does not converge** is that fit held to one round
  (`CalibrationTestOptions::final_max_rounds`, a test option): camera 0's
  response `NotConverged`, camera 1 keeping its reason, the `z` already read
  reported as without the cap, five fits more than without it, which is
  every one of the thirty-two a calibration counts, camera 0's vignetting
  still kept, and the model and every figure in stops and in stored
  levels, the standard errors, the rounds and `converged` those of the
  calibration that fits no response, to the bit.
- **A curve that cannot be increasing**: dim photographs stored through the
  sRGB curve, with every value above 128 stretched to `128 + 4 (m − 128)`,
  storing more light in the highlights than any strictly increasing curve
  of the form allows: every fit ends on the last increasing coefficient,
  the response is `NotIncreasing` and the model holds the identity
  response.

[colour_model/tests/direction_terms.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/tests/direction_terms.rs)
holds the tests of
[the view-direction terms in the fit](#the-view-direction-terms-in-the-fit), on
synthetic tiles of 16 images with known records, coefficients and errors but
where it says otherwise:

- **Recovery** at 6, 8 and 14 views a point: `η` and `τ` within 15% and 10% of
  those the tiles were made with, the squared error of the coefficients within
  a quarter of what the errors and the prior leave, `T (Σ off offᵀ + λ I)⁻¹`,
  and the exposure offsets within 0.01 stops and within half of what their
  stated standard errors expect. The common `ρ` over the chromatic one is
  within a quarter of `(η/η₀)²` over the share of the views' errors that a
  level and the coefficients leave of what a level alone leaves.
- **What the data do not determine**: every patch in an image seen from the
  image's one direction and every patch brighter from the same side. The
  records take the shared part, the coefficients have a mean of zero, and the
  records are recentred as without terms. The same on the linear system alone:
  its coefficients sum to zero to within a millionth of the largest.
- **Which points have a term**: a point of 3 views, one that can have
  none and one seen from one direction have none and are not counted, although
  they look as different from each side as the others, and the exposure offsets
  are within 0.01 stops, and more than 1.5 times as far off with a level alone
  fitted to the points of 3 views. The repeats that settle the shrinkage are counted
  from one, inside their phase. On the demo scene's photographs, a point
  held by a constraint, one given a range and one at infinity can have no term
  and every other point can, and the point at infinity alone has one direction
  in all its views.
- **A term from four views**: with a third of the points each of 3, 4 and 8
  views, every point of 4 and of 8 has a term and none of 3 has. The squared
  error of the coefficients at 4 views is within a factor of 1.6 of what the
  errors and the prior leave, and under 0.7 of the coefficients' own square,
  which is the error of having no term.
- **The shrinkage without the points of few views**: a hundred points of 8
  views, and the same beside two hundred of 4 and 5 whose gains have twenty
  times the noise, give the same figures and the same `λ`.
- **No term**: with nineteen points of 8 views, and three times as many of 4,
  which could have a term but do not count toward the figures, the calibration
  is, to the bit, that of the same tiles with no direction.
- **The reconstruction's terms**, on a copy of `seoul_bull_sculpture` with the
  points of six views or more and every other one of four or five, one image
  withheld and one with a single view, which is not calibrated: the points
  hold the reported terms, as many as the figures count, and none where fewer than four
  of a point's observations are by calibrated images, a second run gives the
  same content hash, and the image added on its own is calibrated with every
  term and figure as it was.
- **An added image**: on the demo scene, image 0 calibrated against the same
  records with one term at every point and without. Its exposure offset moves by
  what the terms say of its views against the others', to within a tenth. On
  synthetic tiles of points with a term and points without, with a `ρ` for
  each part and a share of a quarter, the standard errors of both parts of its
  record are those worked out from them, to a ten-thousandth.

[colour_model/tests/keep_rule.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/tests/keep_rule.rs)
holds the rule that keeps a camera's vignetting, and the passes:

- **The `F` distribution's upper tail** (`f_upper_tail`): the tabulated 5%
  points with 3 and 1 to 5 degrees of freedom and the 1% point with 3 and
  5, to `2e-5`; the closed form with 1 and 1; `1` at zero, at a negative
  value and at `NaN`, `0` at infinity, and falling between.
- **The statistic** (`curve_significance`): six refits at plus and minus
  one along each channel, whose jackknife covariance is `5/3` on the
  diagonal, giving standard errors of `√(5/3)` and, for the values
  `(1, 2, 2)`, `F` of 1.08, a hundred times that for values ten times as
  large, and a large `F` for values of opposite signs whose mean over the
  channels is zero; `F` of `0` and `p` of `1` for values of zero; an
  infinite `F` and `p` of `0` where the refits do not vary; and refits
  that vary along one channel only, a value along it read against that
  spread and a value along another giving a finite `F` above `1e9`; and a
  `NaN` or an infinite value in a refit or in the fit on every point, and
  refits whose covariance overflows, giving `F` of `NaN` and `p` of `1`,
  which the rule reads as `NotDetermined`.
- **The reasons in order** (`vignetting_reason`): `p` at the bar, at `1`
  and `NaN` not determined, with its figures to the bit, and just under
  the bar and at `0` kept; a fit that did not converge the reason before
  any `p`; and each reason's name.
- **Noise and a real curve**: twelve dim photographs of one camera with no
  vignetting, whose fitted curve is within four standard errors and 0.03
  stops of zero and is `NotDetermined` with `p` more than four times the
  bar, the model holding no curve, in one pass; and the same photographs
  through a falloff of 0.4 stops at the corner, kept with `p` under a
  tenth of the bar and `F` above 50, the value judged within 0.03 stops of
  the truth's and equal, to the bit, to the returned model's curve at the
  covered radius, with `judged_fit_returned` true, the fit on every point
  not run again.
- **The groups of the photographs** (`jackknife_groups`): one camera of one
  to eight photographs in as many groups, where the hash of the indexes
  puts six in five and eight in six; nine and twenty-four in the groups
  their indexes hash to; a camera of twelve images of which eight have a
  used view, those eight in eight groups; and cameras of three, five and
  ten photographs, the first two in eight groups between them and the third
  hashed.
- **A small camera beside a larger one**: camera 1 took five of twenty-four
  photographs, whose indexes hash to two groups. Both cameras keep their
  vignetting and their response, in one pass of eight refits, and each
  camera's `p` is the upper tail of its `F` with its own count of refits,
  2 degrees of freedom for camera 1 and 4 for camera 0, whose nineteen
  photographs are in seven groups.
- **The standard errors of a small camera**: six photographs of one camera,
  whose standard errors are within 2%, and `F` within 20%, of those worked
  out from six calibrations of the tiles without one photograph, each run on
  its own.
- **The second pass**: the two cameras of the response's test of too few
  photographs, with every image seen often. Camera 1's vignetting is
  `NotDetermined` with infinite standard errors, `F` of `0` and `p` of `1`,
  the curve judged for it reported all the same; camera 0 keeps both terms,
  `keep_passes` is 2, the model returned is the second pass's fit on every
  point, whose curve at the covered radius is the value reported, to the
  bit; and 24 fits run.
- **No data**: a camera that took no image given `NoData`, `NaN` figures
  and a covered radius of `0`; and a calibration that calibrates no image
  giving every camera `NoData` and `NaN`.
- **A fit of a response does not end on its first round**: with a
  tolerance no round fails to meet and a cap of one round, the response is
  `NotConverged` while the fits with no response converge in their one
  round; with a cap of two it is not `NotConverged`.
- **A vignetting whose first pass did not converge beside a dropped
  response**: the same photographs and tolerance with the passes' fits
  held to one round, so that the first pass's fit on every point, which
  holds the response, is not converged. The response is `NotConverged`,
  the vignetting is not dropped with it and is kept by the second pass,
  with `p` under a tenth of the bar and `keep_passes` 2, the model is that
  pass's fit on every point, to the bit, and the value judged is the one
  the calibration that fits no response judges under the same cap, in its
  one pass.
- **The demo scene** as it is, with five photographs, a group each: the
  vignetting kept exactly where the reported `p` is under the bar, `p` the
  upper tail of the reported `F` with 3 and 2 degrees of freedom, the
  reason carrying the reported figures, and the model's curve the value
  judged, to the bit, where it is kept and zero where it is not. The
  verdict itself is not asserted: it is not stable under small changes of
  the photographs ([What is kept](#what-is-kept)).

[colour_model/tests/own_texels.rs](../../../crates/sfmtool-core/src/reconstruction/colour_model/tests/own_texels.rs)
holds the tests of the texels each view is read on
([What is used](#what-is-used)):

- **Which texels are a view's own**, on flags written out: a texel kept
  for the views that have it where three views have it, or two with two
  needed, and for none where one has it; a view with too few texels taken
  out and the texels counted again, which costs the other views nothing in
  one case and takes every view out in another; and no view and views of
  no texel giving nothing.
- **Reading a point**: a point with every flag set reads as one with no
  flags, to the bit, gains, regressors, levels and trimmed texels, and
  again held to those texels; a view with half the texels has the gain and
  the levels it has at the point of those texels alone, to the bit, the
  other views' gains are those computed in the test from the stored bytes
  with the medians over the views that have each texel, and every view's
  regressor is one number that is not the regressor of the half; what a
  view stores on a texel that is not its own changes no figure; texels
  that one view alone has give every view the reading of the point without
  them, to the bit; a view with no texel has no gain and no levels, and
  the other two read as the point of those two; and two views that share
  no texel have no gain.
- **A calibration of tiles with glare**: three of ten images store 26 of
  their 64 texels a stop brighter. Read with no flags the records are over
  a tenth of a stop from those of the clean tiles; with the glare flagged
  in the views that have it they are within 0.01 stops, as they are with
  it flagged in every view of those points, and the flags cost exactly
  the texels flagged where flagging every view costs those texels in all
  six views of each point. Other bytes on the flagged texels give the same
  calibration, report and all, and tiles with every flag set give that of
  tiles with none.
- **The factor**: points of six views of which three have a sixteenth of
  the texels, with no noise; the fit ends within three rounds and within
  0.01 stops of the truth.
- **A point with views left out**, as a refit leaves them out, keeps each
  other view's flags, and carries none where the views left have every
  texel.
- **The render**, on the demo scene: where every view sees every texel
  (one image is 2.6 stops over, which clips over 10,000 texels) the tiles
  and the counts are those of the rule that keeps the texels every view
  sees, computed in the test, every byte and every radius power; with an
  8 × 8 block of visibility bits cleared in one view of every point, the
  block is not that view's own and is every other view's at a point of
  four views or more, whose other views' bytes and radius powers are as
  with nothing cleared, and at a point of three views it is read in none;
  `common_texel_count` falls by 64 for each point of three views; an
  observation with every bit cleared is not used, nor is a point it leaves
  with two views; the calibration of the cleared copy uses the
  observations of the flat one and moves no record by 0.005 stops; and
  with one image 2.6 stops over and every bit of its observations cleared,
  the tiles and the counts are those rendered with no photograph of that
  image, since a view clips a texel only where it sees it.
- **The images that are not calibrated**: on synthetic tiles, glare in the
  reference views of two images moves the added image's record by over
  0.015 stops with no flags and by under 0.005 with the glare flagged, and
  other bytes on the flagged texels give the same result; on the demo
  scene, with the block cleared in every observation of one calibrated
  image, the added image keeps all 247 of its observations,
  `common_texel_count` falls by 64 for each of the 96 whose point has
  exactly two calibrated views with that image one of them, and its record
  moves by under 0.005 stops.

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
calibration's, saved and read again bit for bit, its record more than 0.05
stops away where the reconstruction holds a view-direction term at every
point, and the same image with its photograph withheld left not calibrated,
with the reason `NoComparableView`, and the model unchanged; the same image judged against
a leftover far below what its views scatter left not calibrated with the
reason `StandardError` naming the channel furthest above the leftover and
the two figures, and the channel whose leftover is 0 where one is;
`can_calibrate_uncalibrated_images` refusing what the operation refuses and
passing a calibrated model; `calibrate_uncalibrated_images_preconditions` refusing a
reconstruction with no inline keypoints, a model with no calibrated image and one with no
other, which the operation takes and gives back; the options sharing the joint
calibration's defaults and refusals;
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
- A rule on a vignetting curve's shape. A curve is kept where the data tell
  it from no vignetting and held past its covered radius; nothing requires
  it to fall with the radius.
- A leftover per photograph or per viewing angle. The calibration reports
  one set of figures per reconstruction.
- Changing any reading. Calibrating changes no stored score, reading or
  visibility bit.
- Fitting or refitting a camera's vignetting or response from added
  images, and moving any settled record when images are added. A joint
  calibration does both.
- Relating the colour models of two reconstructions. A merge keeps the
  records of the reconstruction it is built on and leaves the images of the
  others not calibrated.
