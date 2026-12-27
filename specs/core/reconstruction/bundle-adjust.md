# Bundle-adjusting a reconstruction

A reconstruction is a set of camera poses and a set of 3D points, and the only
evidence for either is where the points landed in the photographs. Bundle
adjustment is the joint refinement that takes all of that evidence at once: it
moves every pose and every point together until the pixels they predict sit as
close as they can to the pixels that were actually measured. This spec describes
the function that runs one over a whole reconstruction value: what it gathers,
what it refuses, what it writes back, and where it puts a point that the answer
does not fit.

It is not the solver. The solver is the adjustment in passes of
[`../geometry/bundle-adjustment.md § The passes`](../geometry/bundle-adjustment.md#the-passes),
which takes poses, points and observations as plain arrays over a list of
cameras, runs the plain solve, and decides between its solves which
observations and points take part and which images are stuck. What this
adds is the layer between those arrays and a reconstruction: which
images are posed, which cameras they were taken through, which observations
carry a pixel, what each point's stored constraint means, and how the answer goes back into a value whose patch frames,
colours and tracks have to come out the other side still describing the same
scene.

The function is pure. It takes the reconstruction value and its options, and
returns a new value plus a report; the input is left exactly as it was whether
the adjustment succeeds or is refused.

Related specs:
[`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md) (the
passes, the plain solve, the point constraints and the points at infinity),
[`edited-reconstruction.md`](edited-reconstruction.md) (the value, and the row
map a caller follows an index through),
[`../bench/editable-track.md`](../bench/editable-track.md) (the bench fit, which
rescales a patch frame the same way when a track crosses between a place and a
bearing), and
[`../../gui/edits/bundle-adjust.md`](../../gui/edits/bundle-adjust.md) (the
viewer's edit over it).

## Rust API

The function lives in
[bundle_adjust.rs](../../../crates/sfmtool-core/src/reconstruction/bundle_adjust.rs),
re-exported as `sfmtool_core::{bundle_adjust, BundleAdjustOptions,
BundleAdjustReport, BundleAdjustPasses, CameraAdjustment, BundleAdjustError}`
and bound as
`EditedReconstruction.bundle_adjust`. `focal_is_releasable` and
`distortion_is_releasable` are bound as functions of the same names in
`sfmtool.reconstruction`
([bundle_adjust.rs](../../../crates/sfmtool-py/src/reconstruction/bundle_adjust.rs)).
`CameraRelease`, `ImagePriorOptions`, `ImagePriorWidths` and `ImagePrior` are
the kernel's types,
[`../../../crates/sfmtool-core/src/geometry/bundle_adjust.rs`](../../../crates/sfmtool-core/src/geometry/bundle_adjust.rs),
re-exported from this module.

```rust
pub fn bundle_adjust(
    recon: &SfmrReconstruction,
    options: &BundleAdjustOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, BundleAdjustReport), BundleAdjustError>;

pub struct BundleAdjustOptions {
    /// One per camera of the image set, or empty for every camera held.
    pub releases: Vec<CameraRelease>,
    /// The passes' settings, their iteration budget and degenerate floor
    /// among them.
    pub passes: AdjustmentPassesOptions,
    /// Default `FreePointPolicy::CROSS`; `FreePointPolicy::NO_CROSS` opts out.
    pub free_points: FreePointPolicy,
    /// The widths of the prior on a per-image release; derived by default.
    pub image_prior: ImagePriorOptions,
    /// One per camera of the image set, or empty: the scanlines a camera that
    /// releases its rates is solved on. `None` is the stored setting, or
    /// `Unknown` where the camera has none.
    pub rolling_shutter_scanlines: Vec<Option<RollingShutterScanlinesChoice>>,
    /// How the trailing solve of a race under `Unknown` is stopped early.
    pub scanlines_early_stop: ScanlinesEarlyStopOptions,
    /// The kernel's trend regularization of a released spline, by default
    /// `SplineTrendOptions::default()`; `None` turns it off.
    pub bspline_trend: Option<SplineTrendOptions>,
}

/// The early stop of a scanlines race. The default is on, 100, 3.
pub struct ScanlinesEarlyStopOptions {
    pub enabled: bool,      // off: both solves run to the end, one after the other
    pub gap_threshold: f64, // the gap D the trailing solve must trail by
    pub count: usize,       // consecutive pairs the rule must hold for
}

impl BundleAdjustOptions {
    /// The defaults with `release` for each of `camera_count` cameras.
    pub fn uniform(camera_count: usize, release: CameraRelease) -> Self;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollingShutterScanlinesChoice {
    Rows,
    Columns,
    Unknown, // solve with each, keep the lower cost; never stored
}

impl RollingShutterScanlinesChoice {
    pub fn name(self) -> &'static str;                  // "ROWS", "COLUMNS", "UNKNOWN"
    pub fn parse(name: &str) -> Result<Self, String>;
    pub fn setting(self) -> Option<RollingShutterScanlines>; // None for Unknown
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CameraRelease {
    pub focal: bool,
    pub distortion: bool,      // k1, or the radial spline
    pub principal_point: bool, // (cx, cy), on any model that has one
    pub image_focal: bool,           // each image's focal scale; moves the focal too
    pub image_principal_point: bool, // each image's offset; moves the principal point too
    pub image_radial_bspline: bool,  // each image's radial correction; SFMTOOL_PINHOLE
    pub image_rolling_shutter: bool, // each image's rolling-shutter rates; SFMTOOL_PINHOLE
}

impl CameraRelease {
    pub const HELD: CameraRelease;                 // nothing
    pub const FOCAL: CameraRelease;                // the focal alone
    pub const FOCAL_AND_DISTORTION: CameraRelease; // the focal and the distortion
    pub const ALL: CameraRelease;                  // all seven
}

pub struct BundleAdjustReport {
    pub images: usize,
    pub points: usize,
    pub observations: usize,
    pub median_residual_before: f64,
    pub median_residual_after: f64,
    pub cameras: Vec<CameraAdjustment>, // one per camera in the solve
    /// The kernel's storage decision; `None` under `FreePointPolicy::NO_CROSS`.
    pub free_point_decision: Option<FreePointDecision>,
    /// Each round of the solve written back (`BundleAdjustment::rounds`): its
    /// kept observations, its noise level, its start and end cost, its end.
    pub rounds: Vec<RoundReport>,
    /// What the passes did and decided.
    pub passes: BundleAdjustPasses,
}

/// In the reconstruction's indexes: image set indexes, the input's point
/// indexes and its track rows.
pub struct BundleAdjustPasses {
    pub sigma_px: Option<f64>,     // median_noise at the state written back
    pub end: PassesEnd,            // Settled or PassLimit
    pub consensus_start: Option<ConsensusStart>, // its observations as track rows; None where it did not run
    pub passes: Vec<PassReport>,   // each pass's, its lists re-indexed
    pub inclusion: Inclusion,      // over the solve's arrays
    pub images: Vec<usize>,        // inclusion.images[k] is image images[k]
    pub observations: Vec<usize>,  // inclusion.observations[o] is track row observations[o]
    pub set_aside: Vec<usize>,     // track rows still set aside as mismatches
    pub points_set_aside: Vec<usize>, // points the answer does not fit, all kept
    pub stuck: Vec<usize>,         // images
    pub unconstrained: Vec<usize>, // images
    pub set_aside_poses: Vec<SetAsidePoseReport>, // image an image set index
}

pub struct CameraAdjustment {
    pub camera: usize,        // its index among the reconstruction's cameras
    pub images: usize,        // posed images taken through it in the solve
    pub focal_before: f64,
    pub focal_after: f64,
    pub focal_released: bool,      // shared or per image: what its release asked for
    pub distortion_released: bool,
    pub principal_point_released: bool, // shared or per image
    pub image_focal_released: bool,
    pub image_principal_point_released: bool,
    pub image_radial_bspline_released: bool,
    pub image_rolling_shutter_released: bool,
    pub rolling_shutter_scanlines: Option<RollingShutterScanlines>, // the rates' setting; None unless released
    pub scanlines_race: Option<ScanlinesRace>, // under Unknown
    pub principal_point_before: [f64; 2], // [cx, cy], px
    pub principal_point_after: [f64; 2],  // the before unless released
    pub outermost_observed: Option<KeypointReach>, // under the solved camera
    pub image_adjustments: Option<ImageAdjustmentSpread>, // with a per-image release
}

/// The two solves that chose one camera's scanlines.
pub struct ScanlinesRace {
    pub rows_cost: f64,      // in units of sigma_px²: final, or at the stop
    pub columns_cost: f64,
    pub observations: usize, // both final rounds kept, or both rounds at the stop
    pub sigma_px: f64,       // the pooled σ_n, or at the stop √σ̄²
    pub stopped_early: bool, // stop is Some
    pub stop: Option<ScanlinesStop>, // None: both solves ran to the end
}

/// Where the early stop stopped the trailing solve.
pub struct ScanlinesStop {
    pub stopped: RollingShutterScanlines, // the setting not chosen
    pub round: usize,       // counted from 1, as the solve runs its rounds
    pub iteration: usize,   // within the round, counted from 1
    pub gap: f64,           // D there, in units of sigma_px²
    pub winner_cost: f64,   // the winner's at the end, over its own final round
}

/// How a camera's images' adjustments ended, over its posed images.
pub struct ImageAdjustmentSpread {
    pub images: usize,
    pub focal_mean: f64,                 // of ln(1 + s), read as fractions;
    pub focal_std: f64,                  // the mean zero after the re-centring
    pub principal_point_mean: [f64; 2],  // px
    pub principal_point_std: [f64; 2],   // px
    pub radial_bspline_mean: [f64; 2],   // [e_0, e_1], in units of ρ
    pub radial_bspline_std: [f64; 2],
    pub rolling_shutter_mean: [f64; 3],  // [ωx, ωy, ωz], rad per short side
    pub rolling_shutter_std: [f64; 3],
    pub prior: ImagePriorWidths,         // the final round's; NaN where not released
    pub prior_derived: bool,
    pub spread: ImagePriorWidths,        // the last derivation's, before the clamp
    pub near_prior: Vec<NearPrior>,      // beyond two widths from the mean
    pub at_bound: Vec<ImageAtBound>,     // what ended at a bound, images as the reconstruction's
}

pub struct NearPrior {
    pub image: usize,                       // its index in the reconstruction
    pub parameter: ImageAdjustmentParameter, // Focal, PrincipalPoint, RadialBspline or RollingShutter
    pub widths: f64,                        // |t − t̄|/σ_t, t = ln(1 + s), ‖a − ā‖/σ_pp, ‖e − ē‖/σ_e or ‖ω − ω̄‖/σ_ω
}

pub enum BundleAdjustError {
    NoKeypoints,
    ReleaseCount { releases: usize, cameras: usize },
    ScanlinesCount { choices: usize, cameras: usize },
    FocalNotReleasable { camera: usize, camera_model: &'static str },
    PrincipalPointNotReleasable { camera: usize, camera_model: &'static str },
    ImageFocalNotReleasable { camera: usize, camera_model: &'static str },
    ImageRadialBsplineNotReleasable { camera: usize, camera_model: &'static str },
    ImageRollingShutterNotReleasable { camera: usize, camera_model: &'static str },
    DistortionWithoutFocal { camera: usize },
    DistortionNotReleasable { camera: usize, camera_model: &'static str },
    ImagePrior(BaInputError),                             // a bound of options.image_prior
    NoPosedImages,
    NoObservations,
    Passes(AdjustmentPassesError),                        // a setting of options.passes
    Constraints(PointConstraintsError),
    Cancelled,
    Degenerate { observations: usize, min_obs: usize },
}

/// Whether the kernel's analytic focal column is exact for this camera.
pub fn focal_is_releasable(camera: &CameraIntrinsics) -> bool;

/// Whether this camera has lens distortion the adjustment can release.
pub fn distortion_is_releasable(camera: &CameraIntrinsics) -> bool;

/// Whether each image's radial correction, or its rolling-shutter rates, can
/// be released on this camera.
pub fn image_radial_bspline_is_releasable(camera: &CameraIntrinsics) -> bool;
pub fn image_rolling_shutter_is_releasable(camera: &CameraIntrinsics) -> bool;
```

### Why it is shaped this way

**A value in, a value out.** The adjustment is a function from one
reconstruction to the next, which is what lets a caller keep both and undo by
pointing at the one it had ([`edited-reconstruction.md`](edited-reconstruction.md)).
There is no `&mut` on the input, so a refusal cannot leave a half-adjusted
reconstruction behind, and the caller decides whether the answer replaces
anything.

**One options struct, and a small one.** The passes take two dozen
arguments because they are an array function with every switch exposed. A
caller here is adjusting a reconstruction, and the only decision that is
genuinely theirs is which lenses move; everything else is the adjustment the
rest of the toolkit runs. So `releases` is the first field and the rest are
the passes' own measured defaults, stated rather than hidden so a caller that
does need to change a setting can.

**No schedule.** The adjustment is the passes, with no option for a trim
schedule of rounds, which every adjustment ran before them and which the
kernel no longer has
([../geometry/bundle-adjustment.md § The passes](../geometry/bundle-adjustment.md#the-passes)).
The passes' iteration budget and degenerate floor are `passes.max_iters` and
`passes.min_obs`, and the track test's minimum is `passes.tracks.min_track`,
so no setting sits beside the passes'.

**The report carries the passes' decisions in the reconstruction's
indexes.** `report.passes` says how the passes ended, the noise level at the
answer, each pass's report, and the lists a person editing a solve reads:
the observations still set aside, the points the answer does not fit
([The points that do not fit](#5-the-points-that-do-not-fit)), the stuck
and unconstrained images, and the poses the set-aside observations of each
fitting image agree on
([bundle-adjustment.md § The passes](../geometry/bundle-adjustment.md#the-passes)),
measured at the state the passes ended at; where a scanlines race solved
again after the passes, against the poses that race started from. The passes
number images and observations by the solve's own arrays, which leave out the
unposed images and their observations, so every list is mapped back to the
image set's indexes and the input's track rows, and the `Inclusion` they ended
with comes with the two maps (`images`, `observations`) that place its entries.

**The releases are per camera.** Each camera has its own model, and a model
decides what can be released at all, so the choice is made camera by camera: a
rig that mixes an `OPENCV_FISHEYE` camera with spline cameras releases the
spline cameras and holds the other. `releases` holds one `CameraRelease` per
camera of the image set, in camera index order, because the camera index is the name every
other surface gives a camera; an entry for a camera no posed image uses is
ignored, since that camera is not in the solve. An empty list holds every
camera, which is what `Default` gives, and any other length than the camera count is
refused (`ReleaseCount`) rather than read as a prefix, because a list one entry
short would otherwise hold the last camera without saying so.
`BundleAdjustOptions::uniform(n, release)` builds the case where every camera
is released alike, as `BaCameras::shared` builds the one-camera case of the
kernel's camera list.

**A camera with nothing released is held, and a solve with every camera held
still runs.** Holding a lens is a choice, not an error: the solve refines the
poses and the points against the lenses as they are, and the report's entries
say `focal_released: false`, `distortion_released: false` and
`principal_point_released: false`. That is also the
default, because a lens that moves is a different claim about the capture than
a pose that does, and the caller should be the one making it.

**A release a model cannot take is refused, naming the camera.** The kernel
holds a parameter its model is not exact for and releases the rest. That is
right for a kernel with a parity requirement and wrong for a caller who asked a
question: a report saying the focal was released when it was held would be
false. So each camera's release is checked against its own model, and the first
camera that fails refuses the call with its camera index and its model:
`FocalNotReleasable` for a focal release on a model the kernel's analytic focal
column is not exact for, and `DistortionNotReleasable` for a distortion release
on a model with no distortion the kernel can free.
[`focal_is_releasable`] and [`distortion_is_releasable`] are public and per
camera for the same reason, so a caller offering the releases as choices can
grey each choice on its own camera instead of taking it and refusing. The focal
answer depends on the model alone. The list of the five models
(`SIMPLE_PINHOLE`, `SIMPLE_FISHEYE`, `SIMPLE_RADIAL_FISHEYE`,
`SFMTOOL_FISHEYE`, `SFMTOOL_PINHOLE`) is written once, as the crate-private
`focal_is_releasable` in the kernel module
[`geometry/bundle_adjust.rs`](../../../crates/sfmtool-core/src/geometry/bundle_adjust.rs),
because it is a property of that kernel's analytic focal column, not of the
camera model: the kernel's focal gate reads it, and the public
`focal_is_releasable` here delegates to it, so the viewer and the Python
binding's `opt_f` check get the same answer.

**The distortion is released only with the focal, per camera.** The kernel has
two distortion releases, each exact on its own models: `opt_k1` frees `k1` on
`SIMPLE_RADIAL_FISHEYE`, and `opt_bspline` frees the spline on `SFMTOOL_FISHEYE`
and `SFMTOOL_PINHOLE`. No model carries both, so a caller here asks one
question per camera, whether its lens distortion moves, and
`CameraRelease::distortion` reaches both. Neither `k1` nor the spline can
change the scale at the centre of the image, which is the focal's job:
`θ·(1 + k1·θ²)` has slope one on the axis, and the spline's gauge pins its value
and slope there. A distortion released against a held focal could only bend the
periphery around a scale it cannot fix, so a camera whose release has the
distortion without the focal is refused (`DistortionWithoutFocal`, naming it).

**The principal point is released on any model that has one, and needs no
focal.** Every model but `EQUIRECTANGULAR` projects as `u = fx·x_d + cx` with a
distorted coordinate that does not read the principal point, so the kernel's
columns for it are exact everywhere, and it is not a scale, so it is not tied to
the focal: a `PINHOLE` or an `OPENCV_FISHEYE`, whose focal cannot be released,
releases its principal point all the same. An `EQUIRECTANGULAR` camera has no
principal point: it is always the full panorama of its image size, so a release
of one, shared or per image, is refused (`PrincipalPointNotReleasable`, naming
the camera), and `principal_point_is_releasable` answers it beforehand for a
caller that offers the choice. It carries no prior: it is one pair of numbers
fitted from every image of the camera, kept on the image by the kernel's step
guard. On a narrow field it is barely told apart from a turn of every image
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md) § "The
principal-point release"), so the report states how far it moved,
`principal_point_before` and `principal_point_after`, for a person to judge.

**Each image's radial correction and rolling-shutter rates are read, and
released per camera.** An image of an `SFMTOOL_PINHOLE` camera may carry both
([../camera/sfmtool-pinhole-kernels.md § Per-image
corrections](../camera/sfmtool-pinhole-kernels.md#per-image-corrections)). The
adjustment passes them to the kernel with each posed image's adjustment, and
each camera's scanlines setting in `BaCameras::rolling_shutter_scanlines`, so
every observation is read through them. A camera that does not release them
holds them, and its images keep the ones they came in with.
`image_radial_bspline` and `image_rolling_shutter` release them
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)
§ "The per-image corrections"): each image's correction and rates are held
toward the camera's mean by the prior, that mean is held, and the mean radial
correction moves into the camera's spline after every round. Unlike the focal
and the principal point, they hold no shared value of their kind, so neither
moves `focal_released` or `distortion_released`. They are refused on any model
but `SFMTOOL_PINHOLE`, and the radial correction also where the spline domain
end is not positive and finite or the spline has one coefficient
(`ImageRadialBsplineNotReleasable`, `ImageRollingShutterNotReleasable`, each
naming the camera); `image_radial_bspline_is_releasable` and
`image_rolling_shutter_is_releasable` answer per camera, as
`focal_is_releasable` does. The rates are solved on the scanlines
[The rolling-shutter scanlines](#the-rolling-shutter-scanlines) chooses, which
stops the trailing solve of a race early
([Stopping the trailing solve early](#stopping-the-trailing-solve-early)).

**Each image's focal and principal point are released per image, and the
camera's value moves to their mean.** `image_focal` and `image_principal_point`
solve each posed image's intrinsic adjustment, held toward the mean of the
camera's images by a prior whose widths the kernel derives from the solve
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)
§ "The per-image release"). The kernel holds the camera's shared value of the
same kind and re-centres after every round: the camera takes the images' mean
and each image keeps its difference, the focal's as its log focal scale
`ln(1 + s)`, so the camera's focal takes the geometric mean of its images'.
So the shared value moves with a per-image
release, a release of both is the per-image release alone, and the report says
the shared value was released (`focal_released`, `principal_point_released`)
beside the per-image flags. A per-image focal is refused on the models a shared
one is (`ImageFocalNotReleasable`), and stands for the focal a distortion
release needs, since the images' mean scale is the camera's central scale.

**The kernel is handed the choice, not re-told it.** The kernel's eight flags
are requests to every camera; `BaCameras::releases` narrows them per camera
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)). This
function passes every flag on and each camera's checked release in that list,
so the kernel frees exactly what the report says it did.

**The coefficient count and the domain are not the adjustment's.** How many
coefficients a spline has, and where its domain ends, choose how the lens curve
is parameterized; the solve refines the coefficients it is given and cannot
change either. Changing them is a refit of one camera, a switch of that camera
to its own spline model
([`switch-camera-model.md`](switch-camera-model.md)), after which an
adjustment with its distortion released brings the new coefficients to the
observations.

**A released spline is regularized the way the refit regularizes it.** The
kernel adds the refit's second-difference penalty
([`../camera/refit-camera-intrinsics.md`](../camera/refit-camera-intrinsics.md))
to the coefficients it releases, with the same `SMOOTHING` weight per data row,
so a coefficient near the domain end that few observations reach continues its
neighbours instead of following those few pixels, and one that no observation
reaches is placed by the penalty alone, as the straight-line continuation of
the supported coefficients before it
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)
§ "The solve"). The kernel's trend regularization runs at its default
(`BundleAdjustOptions::bspline_trend`,
[`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)
§ "The solve", "The trend regularization"): a coefficient with much less data
than a hundredth of the camera's best-supported one is placed on the trend the
supported coefficients fit, and a fisheye map is kept reaching the camera's
farthest observation. `None`, `sfm xform --bundle-adjust trend=off` and the
binding's `bspline_trend=None` turn it off. The viewer's Bundle Adjust dialog
and the MCP `bundle_adjust` tool run it at the default. The residuals this
function reports are the data's alone.

**A distortion at its step guard does not stop the poses and points.** When
a released `k1` or spline would fold under a step, the kernel solves that step
again with the camera's distortion held, so the focal, the poses and the
points still move
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)
§ "Step guards and the held-distortion retry"). A final round that settles
that way is not converged: `report.free_point_decision` carries
`converged: false`, the last of `report.rounds` ends
`RoundEnd::SettledAtGuard`, and the kernel's progress names the held camera. Whether
the report carries the held state per camera is an
[open question](#open-questions).

**The report carries each camera's outermost observation.** Measured under the
camera the solve returned, as a radius and an incidence angle, because that is
the camera whose domain the next adjustment would edit; each keypoint is
measured through its image's intrinsics, that camera with the image's
adjustment applied. Only the observations:
the adjustment reads nothing off disk, so the features detected in the images'
`.sift` files are for a caller to read with `outermost_keypoints`.

**The report is per camera.** Each camera in the solve has its own focal and
principal point, so the report carries one `CameraAdjustment` per camera rather
than one of each for the whole solve. Per-camera residual medians are not in it: the
overall medians are the ones a caller reports in one line, and a caller wanting
more runs the kernel.

**The report names three populations.** `images`, `points` and `observations`
are what went into the solve, which is not the whole reconstruction: an unposed
image is not in it, and neither is a point nothing posed observes.

**Nothing is removed, so there is no row map.** The value returned holds every
image, point and observation of the input at its own index, so an index in the
report names the same thing in both values, and a caller that wants the points
that did not fit gone passes `passes.points_set_aside` to a deletion of its
own.

**The errors are an enum.** Every variant is a property of the value or the
options that a caller could have checked, and two of them (`NoKeypoints`,
`NoPosedImages`) are exactly what a menu entry greys itself on. A
`Result<_, String>` would make that gate a string comparison.

### Example

```rust
use sfmtool_core::progress::Progress;
use sfmtool_core::{bundle_adjust, BundleAdjustOptions};

use sfmtool_core::reconstruction::bundle_adjust::CameraRelease;

// A two-camera rig: release camera 1's lens and hold camera 0's.
let options = BundleAdjustOptions {
    releases: vec![CameraRelease::HELD, CameraRelease::FOCAL_AND_DISTORTION],
    ..BundleAdjustOptions::default()
};
let (next, report) = bundle_adjust(&recon, &options, &Progress::none())?;
println!(
    "{} px -> {} px, {} points do not fit",
    report.median_residual_before,
    report.median_residual_after,
    report.passes.points_set_aside.len(),
);
for camera in &report.cameras {
    println!(
        "camera {}: focal {} -> {} over {} images",
        camera.camera, camera.focal_before, camera.focal_after, camera.images
    );
}
```

## What the call does

### 1. The refusals

In order, cheapest first, so a caller greying a menu entry gets the same answers
without solving anything:

- A setting of `options.passes` out of its range, the passes' own refusals
  (`Passes`, carrying the `AdjustmentPassesError`).
- Observations with no pixel behind them (`NoKeypoints`): a `sift_files` value
  without the inline keypoint column (one read from a version 16 file whose
  `.sift` files cannot be read) states no coordinate for
  a sighting, and the residual has nothing to be measured against. The other
  observation mode always carries one.
- No image with a finite pose (`NoPosedImages`).
- A release list whose length is neither zero nor the camera count
  (`ReleaseCount`), and the same of the scanlines list (`ScanlinesCount`).
- Then, for each camera the posed images use, in camera index order, the first
  of: a distortion release without the focal, shared or per image
  (`DistortionWithoutFocal`); a focal release on a model the kernel's focal
  column is not exact for (`FocalNotReleasable`); a per-image focal release on
  such a model (`ImageFocalNotReleasable`); a principal-point release, shared or
  per image, on an `EQUIRECTANGULAR` camera (`PrincipalPointNotReleasable`); and
  a distortion release on a camera that is neither a `SIMPLE_RADIAL_FISHEYE` nor
  a spline model whose spline is defined, at least two coefficients on a
  positive finite domain end (`DistortionNotReleasable`); a per-image radial
  correction on a camera that is not an `SFMTOOL_PINHOLE` whose spline domain
  end is positive and finite and whose spline is empty or has at least two
  coefficients (`ImageRadialBsplineNotReleasable`); and per-image
  rolling-shutter rates on a camera that is not an `SFMTOOL_PINHOLE`
  (`ImageRollingShutterNotReleasable`). Each names the camera by its camera
  index, and every one but the first its model.
- No observation of any point in a posed image (`NoObservations`).
- Constraint columns stating something the adjustment cannot honour
  (`Constraints`), by the rules of
  [`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md).

The last refusal is the solve's own, in step 5.

### 2. What goes into the solve

Every image with a finite pose, in image index order, and every observation whose image
is one of them. An unposed image is not a camera a residual can be written
against, so it sits the solve out and its observations do not enter; a point left
with no observation in the solve is not in the solve either, and comes back
exactly as it went in.

Which of those observations each solve runs over is the passes' decision,
made between solves in units of the noise the residuals measure: they start
from every observation in a posed image and every point in the solve
included and every posed image fitting, set aside the observations that do
not fit and the points whose tracks do not, re-admit those that fit again,
and class each image fitting, stuck or unconstrained, resecting a stuck one
([`../geometry/bundle-adjustment.md § The passes`](../geometry/bundle-adjustment.md#the-passes)).
A point no posed image observes starts excluded, so no step decides on it. Step 5
places a point the passes leave set aside, and one that comes back
non-finite or with every observation invalid.

The cameras of the solve are the image set's cameras the posed images use, in
camera index order, and each posed image's index into that list goes to the kernel as
its image-to-camera column. The posed images may use any number of cameras; each
keeps its own lens in the solve. A camera only unposed images use, or none, is
not in the solve and comes back exactly as it went in.

Every live point goes in at the coordinate it holds, with the representation it
holds: a `w = 0` row is a world-frame direction and enters the kernel's
`point_at_infinity` mask as the representation it starts in. Under the default
`free_points`, `FreePointPolicy::CROSS`, every free point is solved in inverse
depth and stored as the kernel's storage decision says at the end of each solve
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)
§ "Free points: inverse depth and the storage decision"), so a point can come
back in the other representation: a bearing whose rays carry a depth at the
noise the solve measures comes back a position, and a position whose rays do
not comes back a bearing. Deciding that during the solve rather than in a pass
after it is what lets the poses be fitted with no representation imposed on a
far point. `report.free_point_decision` says at what level the last solve
decided the points, whether its final round converged (rather than stopping
on its iteration budget or settling with a distortion held at its step
guard), and how many points crossed each way, `to_finite` and
`to_direction`. Those two counts are the whole
adjustment's, every pass's solve, the passes' re-triangulation and a race
included, read by comparing each point the value returns with the input,
rather than summed over the solves: a point that crosses in one pass and back
in a later one is counted in neither, as the value shows it unchanged, and a
crossing is never counted twice, and these are the counts the viewer's Action
Log prints. `unscored` is the last solve's.
Under `FreePointPolicy::NO_CROSS` the mask is honoured for the **whole** solve, and
re-deciding the representation is left to
[`../../cli/reconstruction/xform/find-points-at-infinity.md`](../../cli/reconstruction/xform/find-points-at-infinity.md)
and `--classify-points-at-infinity`. Ranged and held points keep their
representation either way.

A point's constraint is the one its constraint columns state, converted through
`PointConstraints::from_arrays`, which is the same bridge the Python binding's
own constraint arguments go through. A reference image is re-indexed onto the
solve's image list first, and a point whose reference is not in it comes back
free rather than carrying a distance from a camera the solve does not hold, which
is the rule
[`../../formats/sfmr-file-format.md`](../../formats/sfmr-file-format.md) states
for a consumer that drops an image.

### 3. The runs

The **first** run measures: the kernel's `residual_norms_at` reads the
residuals at the state it is handed, as a solve reads them at its start with
nothing released, and moves nothing: the "before" median is then measured by
the same projection the "after" one is, through the same camera model, rather
than by a second spelling of the reprojection in this module. It reads the value as it holds it, so the "before" median describes the
input value. The rest are the adjustment: the passes, whose last solve is the
answer, and after them, where a camera's scanlines are unknown, the races of
[The rolling-shutter scanlines](#the-rolling-shutter-scanlines), whose last
winner is the answer.

Both medians are taken over the finite residuals of every observation in the
solve's arrays, those the passes set aside and those of the points of step 5
included, so they describe the whole of the evidence, whatever the passes
decided about it.

### The rolling-shutter scanlines

A camera that releases its images' rates (`image_rolling_shutter`) needs to
know whether its sensor reads rows or columns, and the rates are solved on one
setting. `BundleAdjustOptions::rolling_shutter_scanlines` chooses it per camera,
as `RollingShutterScanlinesChoice::Rows`, `Columns` or `Unknown`. Where the
caller does not choose (an empty list or a `None` entry), it is the camera's
stored `rolling_shutter_scanlines`, used as stored, or `Unknown` where the
camera has none: an absent setting means the scanlines are not known, and no
setting is assumed. A camera that does not release its rates ignores its entry,
and its images' held rates are read on its stored setting. `Unknown` is a value
of the option only: the setting the rates were solved on is written into the
camera.

`Rows` or `Columns` runs one solve on that setting. A camera whose rates are
solved on another setting than the one they were stored on starts its images'
rates at zero, because a rate read on rows means something else on columns.

`Unknown` runs two solves, one with each setting, and keeps the one with the
lower cost, stopping the trailing one once it cannot plausibly catch up
([Stopping the trailing solve early](#stopping-the-trailing-solve-early)).
Under the passes the passes run first, with the rates of every camera whose
scanlines are unknown held at zero, where the setting has no effect, and each
of the race's two solves is then one plain solve over the passes' final
inclusion, at the noise level the last pass's decisions read and at the loss
scale and guard the next pass would run: the solve of one more pass, run once
per setting, without that pass's resection and re-triangulation. Both solves
start from one state and run over one set, and their guard, read at that
state, sets aside the same observations, so the rounds the early stop pairs
always keep the same count and the rule judges every pair, and the final
costs compare over the same observations. Each solve running the passes
instead would decide a different inclusion for each setting, with resections
between solves, so the two could not be paired round by round, and the race
would compare two adjustments of two different sets. The passes decide with
the rates held; the race does not re-admit an observation that only the rates
would have fitted, which is
[open](#open-questions). The answer's state is the last race's winner, and
the report's `passes` the passes' decisions, its `sigma_px` measured at that
winner's residuals over the passes' final inclusion. A
continuous weight between the two readout positions is not
solved for instead, because the wrong choice is a local minimum: released from
columns, a weight between the two stayed there on the dino capture
([`../geometry/bundle-adjustment-measurements.md`](../geometry/bundle-adjustment-measurements.md#cross-validation-with-a-scratch-solver)
§ "A continuous readout blend").
The two are one **race**. Where both solves run to the end, the cost compared
is the robust cost the kernel's
damping ladder compares (the data, the per-image prior with its mean holds,
and the spline penalty), in units of `σ_n²`, read from each solve's
`BundleAdjustment::final_round`
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)
§ "The per-image corrections"). Each solve's final round trims from its own
state, so the data are summed over the observations both final rounds kept,
each at its own final state, and both costs are divided by one noise level:
the gated RMS of both solves' residuals of finite points there, measured as the
kernel measures a round's noise, never under the keypoint resolution. A tie
between the two computed costs goes to rows; that breaks an exact tie and is
not a setting assumed in place of the race. A solve that exits degenerate costs `+∞`, and a race in which both
do is the call's `Degenerate` refusal.

Several `Unknown` cameras are raced one at a time, in camera index order. While
one camera's race runs, the cameras already raced use the setting their race
chose, and those not yet raced have their rates held at zero, where the setting
has no effect, so no setting is assumed for them; a camera given `Rows` or
`Columns` releases its rates at that setting in every race. The first race
starts from the state the passes ended at. Each later race starts from the state the
previous winner reached, its poses, points, cameras and image adjustments, so
the earlier races' work is carried forward; starting near convergence also
makes the later races cheaper than the first, though by how much is not
measured. Both solves of a race start from
that same state, with the raced camera's rates at zero, and the last race's
winner is the answer. `k` such cameras cost `2k` solves; the cases with more
than one camera are rare enough not to justify a search over all `2ᵏ`
combinations. Whether a decided camera's choice would change once the later
cameras' rates are released is not tested
([open question](#open-questions)).

#### Stopping the trailing solve early

`BundleAdjustOptions::scanlines_early_stop`, a `ScanlinesEarlyStopOptions`,
is on by default with a threshold `T` of 100 and a count `K` of 3, the values
[bundle-adjust-measurements.md](bundle-adjust-measurements.md#stopping-the-trailing-solve-of-a-scanlines-race)
recommends. It is a field of the options so that a caller measuring the race
can turn it off and record both solves to the end, as the `scanlines_race`
example does; the viewer and the Python binding run the default. The rule is
`EarlyStopRule` and the two threads are `race`, in
[race.rs](../../../crates/sfmtool-core/src/reconstruction/bundle_adjust/race.rs).

The two solves of a race run on two threads, each through its own `Progress`
(a `Progress::tapped` copy of the race's, with its own cancel flag), in
lockstep per LM iteration: after each of its iterations a solve waits in its
progress sink until the other has finished the same iteration or the round,
and at the first value of each round after the first, its kept count after
its trim, until the other has finished the round before, so neither runs an
iteration of round `r + 1` before both have finished round `r`. The rule reads what the kernel reports
([../geometry/bundle-adjustment.md](../geometry/bundle-adjustment.md)): each
round's kept count (`KEPT_VALUE`), its noise level at its start
(`NOISE_VALUE`) and the cost its damping ladder compares before its first
iteration and after each (`COST_VALUE`). After each pair of iterations it reads
the gap `D = (C_trailing − C_leading)/σ̄²`, `σ̄²` the mean of the two solves'
round-start noise levels squared; a solve that has finished the round keeps
its last cost. The trailing solve is stopped, through its cancel flag, when for
`K` consecutive pairs with the same solve trailing both `D > T` and `D`
exceeds the **budget term**: the mean of the trailing solve's last three
decreases within the round (fewer early in a round) times the iterations it has
left, those left in the round plus the iteration budget for each later
round of the solve as the kernel runs it: the plain solve's one round, or two
where the prior is derived, at `passes.max_iters`. The pair at a round's start is skipped, neither counting nor breaking
a run; no pair holds while the two rounds kept different counts of
observations, nor once the trailing solve has finished its last round and has
no iteration left to save. These are the definitions
[`scripts/scanlines_race_early_stop.py`](../../../scripts/scanlines_race_early_stop.py)
replays, and the race's tests reproduce the replay's stops on the
measurement's synthetic scenes at the tests' size. The leading solve then
runs to the end alone; if the rule never fires, the final costs decide as
above. The budget term assumes that the trailing solve falls at its recent
rate through every later round too, so the rule holds off while a long first
round is still falling; a tighter budget term is proposed in
[../../drafts/bundle-adjustment-scaling.md](../../drafts/bundle-adjustment-scaling.md#1-stop-the-trailing-scanlines-solve-sooner).

The rule is a function of the reported values alone, read pair by pair in
order, so where it fires never depends on the threads' timing. A solve that
is not stopped computes what it would compute alone: being held in its
progress sink and having a cancel flag that nobody sets change nothing in its
arithmetic, so the winner's answer is, to the bit, the one two full solves
give, and a race the rule never stops is two full solves to the bit. The
stopped solve returns the state it reached, which is discarded. Should the
winner go on to exit degenerate, the stopped solve runs again to the end alone
and the final costs decide, as two full solves would have. Several `Unknown`
cameras each run their race under the rule, in the order and from the states
above. With `enabled` off, the two solves run one after the other, each to its
end.

`progress` gives the solve phase one share per race. Under the early stop both
solves report over that share, each in a phase named `solve with rows` or
`solve with columns`; the columns solve's events are held until the rows solve
has closed its phase, so that a collector that tracks one open phase per depth
reads each solve's phase whole, rows first. A held event keeps copies of its
phase name, unit and value name (`Held` in race.rs), since an event's names are
borrowed only for the sink call
([gui/operation-progress.md § "The parameter"](../../gui/operation-progress.md#the-parameter)). A stopped solve's phase ends at the
round it was stopped in and carries the note `stopped at round 2, iteration 4`.
The solve phase says each race's two costs and the setting kept, and for a
stopped race which solve was stopped, where, the gap and the winner's final
cost. A cancellation of the caller's `progress` stops both solves, and the call
returns `Cancelled`, writing nothing back; with the early stop off it stops the
solve that is running and the other does not start.

The report's camera entry states the setting the rates were solved on
(`rolling_shutter_scanlines`) and, under `Unknown`, the race
(`scanlines_race`). Where both solves ran to the end, `stop` is `None`,
`stopped_early` is `false`, and the costs, the observations and `sigma_px` are
the final comparison's above. Where the rule fired, `stopped_early` is `true`
and `stop` says which solve was stopped, at which round and iteration, and the
gap `D` there; the two costs are each solve's cost at that pair, over the
observations both rounds kept (`observations`, the same count for both), in
units of `σ̄²` (`sigma_px` is `√σ̄²`), so they compare with each other and their
difference is the gap; and `stop.winner_cost` is the winner's cost at the end
of its solve, measured as the final comparison measures a race with one
solve, over the observations its final round kept and in units of the `σ_n²` of
its own residuals there, which compares with neither cost at the stop.

The figures below were measured before the passes, with each race solve a
run of the kernel. Under the passes, on the tests' synthetic scenes the rule
stops the solve on the other setting at the first pair of the derived prior's
second run (round 2, iteration 1), where under the default schedule it stopped
it at round 2, iteration 6 and 3; the first run, from the passes' settled
state with the rates at zero, still falls too fast for the budget term to let
the gap decide.

On the maintainer's `dino_dog_toy_ground_truth_candidate_v012.sfmr` (one
`SFMTOOL_PINHOLE` camera with no stored setting, 85 images, 24931
observations), releasing the focal, the spline, each image's focal and
principal point and both corrections over one `(inf, 1000)` round with the
crossing off, the race chose rows at a cost of 49350 against 52349 for columns
over all 24931 observations at a pooled `σ_n` of 0.146 px, and the training
RMS per component went from 0.2500 px to 0.1443 px, the kernel's figure for
rows, in 28 s for both solves and the measuring run, with both solves run to
the end
([bundle-adjust-measurements.md § The first race on the dino
candidate](bundle-adjust-measurements.md#the-first-race-on-the-dino-candidate)).
Under the default schedule with the crossing on and the same
releases, the early stop stopped columns at round 1, iteration 12, at a gap of
953 units over 24918 observations, and rows ran on to the end; the call took
25.5 s against 38.7 s for two full solves, and the rows solve's cost after
each iteration and the final median residual were the full solves' to the bit.
On the seoul bull switched to `SFMTOOL_PINHOLE`, a near tie of 7.4 units, the
rule did not fire, both trajectories and the final costs were the full solves'
to the bit, and the call took 0.7 s against 1.1 s, the two solves running side
by side.

### 4. Writing the answer back

- **Poses.** Each posed image takes the rotation and translation the solve
  ended with.
- **The cameras.** Each camera in the solve is replaced by the camera the
  kernel returned for it: itself at its solved focal where its release has the
  focal, with its solved `k1` or spline where its release has the distortion,
  at its solved principal point where its release has the principal point, and
  itself unchanged where it was held. Nothing else about any lens moves: every
  other model's distortion stays where it is.
- **Intrinsic adjustments.** Each posed image's adjustment goes to the kernel as
  `BaCameras::image_adjustments`, so every observation, both runs' residuals and
  the stored errors are read through the image's intrinsics, its camera with its
  adjustment applied
  ([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)
  § "Held image adjustments"). A camera without a per-image release holds them,
  and each of its images keeps the adjustment it came in with; a value whose
  adjustments are all zero and that releases nothing per image passes none, and
  the solve is the one without them bit for bit. A camera with a per-image
  release writes back each posed image's solved adjustment of the released
  kinds; each of its unposed images takes the shift its camera's shared value
  took, `a −= (cx_after − cx_before)/m` per axis and
  `1 + s ← (1 + s)·f_before/f_after`, so that its intrinsics are the ones it
  had (the focal's is the shift the kernel's re-centring gave every image of
  the camera, `ln(1 + s) −= ln(f_after/f_before)`, the logs of the geometric
  means it moved the focal by), and `e −= Δ` for the radial correction, with
  `Δ` the mean correction the kernel moved into the spline over the solves the
  answer descends from (`BundleAdjustment::moved_radial_bspline`), so that its
  spline `c + K·e` is the one it had where the shared spline is held. An
  unposed image's rates are kept, or set to zero where the camera's setting
  changed, since they were read on the old one. The camera's
  `per_image_adjustments` gains the released parameters, so a solved zero is
  recorded as solved, and, where the rates were released, its
  `rolling_shutter_scanlines` becomes the setting they were solved on.
- **Positions and representations.** Each point in the solve takes its solved
  coordinate, and `w` follows the kernel's returned representation.
- **The stored error.** Each point's error column becomes the RMS of that
  point's own finite residuals at the final state. The column describes how well
  the point is reconciled with its observations, and after a solve that moved
  everything the stored value would otherwise describe a geometry the value no
  longer holds. A point of step 5 has the RMS of its residuals at the place it
  is put, so its error shows how badly it fits. A point none of whose
  observations projects stores `0`, as the format states
  ([`../../formats/sfmr-file-format.md`](../../formats/sfmr-file-format.md));
  `passes.points_set_aside` lists it.
- **Patch frames.** See "The frame follows the depth" below.
- **Everything else per point** -- the bitmap, the normal, the colour, the
  constraint, the track and every keypoint in it -- is the point's own and is
  kept. The adjustment moves geometry; it does not re-fit appearance and it moves
  no observation.

The derived indexes are rebuilt, so the observation offsets, the feature maps and
the infinity-point count describe the value that comes back.

The report's `rounds` are the rounds of the solve whose state is written back,
each a `RoundReport` holding the figures its round reports live
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)
§ "Rust API"): the observations its trim kept, the noise level its per-image
prior is weighed at (`None` without a per-image release), the cost its damping
ladder compared before its first iteration and at its end, in px², and how it
ended. That solve is the last scanlines race's winner where a race ran, the
last pass's solve otherwise, whose first round's `start_cost` and last
round's `cost` are then that pass's `PassReport::start_cost` and `cost`. A
round's costs are over its
own kept observations at its own loss scale, so the first round's start cost
and the last round's end cost compare only where the solve ran one round.

### 5. The points that do not fit

Every point comes back, with its whole track. A point in the solve is listed in
`report.passes.points_set_aside` when the passes leave it set aside
(`PointInclusion::Inconsistent`), when its coordinate came back non-finite, or
when every one of its observations is invalid at the final state. Removing such
a point is a decision for the caller, because a point that does not fit is not
always a wrong point: where the cameras are misplaced, the points that disagree
with them are the evidence of it. A person or a script reads the list and
selects or deletes the points as a step of its own.

The final solve left a listed point out, or solved it at a place its
observations do not fit and the decisions after the solve set it aside. The
cameras may have moved, so its input coordinate is no longer where it stood
relative to them. It is therefore placed in the frame of the adjusted cameras,
in this order:

1. **Moved with its cameras.** Each camera that observes the point carries it at
   the place it had in that camera's own frame, `X_i = q₁⁻¹·(q₀·X + t₀ − t₁)`
   for a position and `q₁⁻¹·q₀·d` for a direction, `(q₀, t₀)` the camera's pose
   before the adjustment and `(q₁, t₁)` after. The point takes the mean over
   the cameras classed fitting, or over every camera that observes it where none
   is; a direction is normalized. A point one camera observes keeps its place
   in that camera's frame, and so its residual where the lens is held.
2. **Re-triangulated from its own observations.** Where two or more of its
   observations are in images classed fitting, the point is placed from them at
   the final poses, the ones set aside as mismatches included, by the rule the
   passes re-triangulate a set-aside point by
   ([`../geometry/bundle-adjustment.md § The passes`](../geometry/bundle-adjustment.md#the-passes)),
   without that rule's bound on how large a residual may count. The point keeps
   the representation it has where the crossing is off. The new place replaces the
   first unless its squared residual over those observations is higher.
3. **Along its first ray.** Where neither gives a finite coordinate, which needs
   an input coordinate that is not finite, the point becomes the direction of its
   first observation's ray, or, for a point ranged at a finite distance, that
   direction at its distance.

So a coordinate written is finite. Its stored error is measured there, and is
large where the point fits badly.

A held or ranged point is never set aside by the track test, and its position
or distance is the caller's, so the adjustment keeps it: held exactly where it
was, ranged at its distance, while its observations that do not fit are set
aside one by one as mismatches. It is listed only where none of its
observations has a valid residual, and it is not moved for that. A ranged point at a
finite distance with every observation set aside takes no part in the final
solve, which moves its reference cameras without it; it is then rebuilt from the final poses as the kernel reads a ranged point at the
start of a round, its row snapped onto the sphere of its distance about its
reference origin, `X = O + r·(X − O)/‖X − O‖`, so it comes back at its
distance. A ranged point at infinity is a direction, which the poses do not
move. An observation the passes set aside stays in its track and counts in
the stored error and the medians.

Every residual coming back infinite is the kernel's
**degenerate exit**: fewer than `passes.min_obs` observations were left to
solve over, and the state passed through untouched. Nothing was solved, so it
is the call's refusal (`Degenerate`), and no value comes back. Passes that end
`Degenerate`, a solve's degenerate exit or no residual to measure the noise
over, are refused the same way.

### The frame follows the depth

A point's patch frame is two half-vectors: world-space extents on a finite point,
and angular extents tangent to the direction sphere on a bearing. The distance
that converts between them is the **placement distance**, the distance from the
camera-cloud centroid, which is where
`SfmrReconstruction::materialize_points_at_infinity` places a bearing and what a
bench fit multiplies by and divides by when a track crosses
([`../bench/editable-track.md`](../bench/editable-track.md)). Here it is
`ImageSet::placement_scale`, measured from the same reference so the
conversions cancel exactly.

An adjustment moves points in depth without changing what they look like, so a
frame left alone would change the patch's apparent size in every view that sees
it. Each point's frame is therefore multiplied by the ratio of its placement
distances, after over before, measured against the poses each state holds. A
point that stayed where it was scales by one; a point that halved its distance
from the centroid halves its frame; a degenerate distance (a point at the
centroid itself, which subtends no angle) leaves the frame alone rather than
destroying it.

The centroid is the mean of the posed images' camera centres. An unposed image
(a non-finite rotation or translation, the rule `SfmrImage::is_posed` states
for every reader of a stored pose) has no centre, so it is left out rather
than turning every distance into `NaN`, and an image set with no posed image measures
from the origin. It is taken once per image set, not once per point:
`ImageSet::camera_centroid` gives it and `ImageSet::placement_scale_from`
measures a position from it, so a write-back over every point costs one pass
over the images. `placement_scale` is the same two steps for a caller with one
point to measure. The ratio itself is one public function,
[`patch_frame_factor`](../../../crates/sfmtool-core/src/reconstruction/bundle_adjust.rs),
shared by every edit that moves a point (this write-back, the camera move's and
the retriangulation's) and by a caller that draws a point between two positions
and wants the size the edit will write:

```rust
pub fn patch_frame_factor(
    centroid: &Point3<f64>,      // of the image set the point now stands in
    before: Option<f64>,         // its placement distance, None for a bearing
    after: Option<&Point3<f64>>, // its new position, None for a bearing
) -> Option<f32>;                // None: leave the frame as it is
```

`None` is a degenerate distance on either side or a ratio of exactly one.

## Implementation notes

**The "before" residuals come from the kernel, not from a second projection.**
`residual_norms_at` reads them through the projection the kernel's solve reads
its residuals through, each camera as the solve hands it on with nothing
released, the direction rows normalized and a ranged point's representation
taken from its distance. That projection is model-aware in ways a
re-implementation here would have to copy exactly -- the ray-path in-front
measure, the invalid-observation sentinel, the direction rows projecting
through rotation alone -- and a copy would drift.

**A point not in the solve is not one that does not fit.** Step 5 reads a
point's residuals, and a point no posed image observes has none. It is left as
it is and not listed.

**The placement changes no other point's numbers.** It runs after the solves,
over the state they returned, and the residuals measured again after it are
taken for the placed points alone, so the poses, the cameras and every point
that fits are those of the solve to the bit.

**The frame rescale reads two different image sets.** The "before" distance is
measured against the input's poses and the "after" against the output's, because
the centroid itself moves when the cameras do. Measuring both against one image set
would leave the frame carrying the gauge drift of the solve.

**The race blocks threads.** Each solve of a race waits in its progress sink
for the other, and the calling thread, which runs the rows solve, then waits
for the columns solve's thread, while the solves' parallel work runs on the
rayon pool. Called from the only worker of a
one-thread rayon pool, the race would deadlock: that worker would wait on
solves whose work waits on it. No caller does: the viewer runs the adjustment
on a `std` thread and the Python binding on the calling thread with the
interpreter released. Each solve also sees the caller's cancel flag only
through its tap, which passes it on at the solve's next event.

**A stop is judged only while the trailer has work left.** The rule does not
count a pair at which the trailing solve has finished its last round, so every
stop is judged while that solve still waits in its sink for the pair, and the
stopped solve's note and `stopped_early` are set before its thread can end.
Counting such pairs would record a stop that saves nothing, at a moment that
depends on which thread reads it. For the same reason no pair is judged once
the caller's cancellation has reached the race, since each solve's trace then
ends wherever the cancellation found it, and a cancelled race notes no stop on
either phase.

## Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `releases` | empty: every camera held | One `CameraRelease` per camera of the image set: `focal` releases that camera's focal, `distortion` its `k1` or spline and needs `focal` or `image_focal`, `principal_point` its principal point on any model but `EQUIRECTANGULAR`, `image_focal` each image's focal scale where `focal` is accepted, `image_principal_point` each image's principal-point offset where `principal_point` is accepted, and `image_radial_bspline` and `image_rolling_shutter` each image's radial correction and rolling-shutter rates on `SFMTOOL_PINHOLE`. |
| `passes` | `AdjustmentPassesOptions::default()`: loss scales 40, 16, 8 σ, guard 20 σ, 60 iterations, `min_obs` 12, at most 8 passes, settled at 0.003 and a σ fall of 0.1, and the steps' defaults | The passes' settings ([`../geometry/bundle-adjustment.md § The passes`](../geometry/bundle-adjustment.md#the-passes)): `max_iters` is each solve's LM iteration budget, `min_obs` the observations below which a solve exits degenerate, and `tracks.min_track` the track test's minimum. |
| `free_points` | `FreePointPolicy::CROSS` | Whether free points cross between a position and a direction by the storage decision; `NO_CROSS` honours the value's representation. |
| `image_prior` | `ImagePriorOptions::default()`: loose 0.1, 0.1, 0.01, 0.01, floor 0.001, 0.001, 1e-4, 1e-4, derived; bounds 0.1, 0.05, 0.05, 0.1 | The widths of the prior on a per-image release, the focal's of the log focal scale `ln(1 + s)`, read as a fraction, the principal point's in the short-side unit, the radial correction's in units of `ρ` and the rates' in radians per short side: the first round's and the cap, the floor, and `fixed` widths that replace the derivation; and `bound`, how far each component may be from its camera's shared value, in the same units ([`../geometry/bundle-adjustment.md § The bounds on the per-image adjustments`](../geometry/bundle-adjustment.md#the-bounds-on-the-per-image-adjustments)). |
| `rolling_shutter_scanlines` | empty: each camera's stored setting, or `Unknown` | One `Option<RollingShutterScanlinesChoice>` per camera of the image set: the scanlines a camera that releases its rates is solved on ([The rolling-shutter scanlines](#the-rolling-shutter-scanlines)). |
| `bspline_trend` | `Some(SplineTrendOptions::default())` | The kernel's `BaCameras::bspline_trend`: the trend regularization of every released spline; `None` turns it off. |

The defaults after `releases` are the passes' and the kernel's own
([`../geometry/bundle-adjustment.md`](../geometry/bundle-adjustment.md)), stated
here so a caller sees what it is getting.

## Python bindings

`EditedReconstruction.bundle_adjust(*, opt_f=False, opt_distortion=False,
opt_pp=False, opt_image_f=False, opt_image_pp=False,
opt_image_radial_bspline=False, opt_image_rolling_shutter=False,
image_prior=None, releases=None, passes=None, max_iters=60, min_obs=12,
free_points_cross=True, bspline_trend=0.01)` returns `(EditedReconstruction,
report)`, running the passes. `passes` is a dict of `bundle_adjust_in_passes`'
settings other than the solve's budget and floor (`loss_scale_sigmas`,
`guard_sigmas`, `noise`, `classes`, `resection`, `mismatch`,
`set_aside_floor_fraction`, `tracks`, `max_passes`, `settled_fraction`, `settled_sigma_fall`, `consensus_start`, `set_aside_poses`),
read as that binding reads them; an unknown key is a `ValueError`.
`max_iters` and `min_obs` are each solve's, and the track test's minimum is
`passes={"tracks": {"min_track": n}}`. `free_points_cross=False` is
`FreePointPolicy::NO_CROSS`; `bspline_trend` is the trend's support weight
`κ`, as `bundle_adjust_solve` takes it, and `None` turns it off. A weight that is
not positive and finite is refused (`BundleAdjustError::SplineTrendWeight`). `opt_f`,
`opt_distortion`, `opt_pp`, `opt_image_f`, `opt_image_pp`,
`opt_image_radial_bspline` and `opt_image_rolling_shutter` are the release
given to every camera of the image set, each camera's rates solved on its
default scanlines. `releases`, when given, replaces them: a
list with one dict per camera in the image set, in camera index order, each
`{"focal": bool, "distortion": bool, "principal_point": bool, "image_focal":
bool, "image_principal_point": bool, "image_radial_bspline": bool,
"image_rolling_shutter": bool, "rolling_shutter_scanlines": str}`, a missing
flag meaning `False` and a missing or `None` `rolling_shutter_scanlines` the
camera's default; `"ROWS"`, `"COLUMNS"` and `"UNKNOWN"` are the
`RollingShutterScanlinesChoice` values. An unknown key is a `ValueError` naming
the eight keys an entry takes, and a flag that is not a bool, or a scanlines
value that is not one of the three names or `None`, is one too. `image_prior`
is `ImagePriorOptions` as a dict of `loose`, `floor`, `fixed` and `bound`, each
a dict of `focal`, `principal_point`, `radial_bspline` and `rolling_shutter`
(`fixed` also `None`), a missing key at its default; an unknown key, a width
that is not positive and finite, or a bound that is not positive (infinity is no
bound), is a `ValueError`. It materialises the version's value when its
overlay is not empty, runs the function over it, and wraps the answer as a new
base with an empty overlay, so the Python surface is the viewer's edit exactly.
The report is the fields above as a dict, `cameras` a list with one dict per
camera in the solve carrying the `CameraAdjustment` fields
(`principal_point_before` and `principal_point_after` each a `(cx, cy)` pair,
`outermost_observed` a dict of `radius_px`, `theta_deg`, `image` and `xy`, or
`None`, `rolling_shutter_scanlines` `"ROWS"`, `"COLUMNS"` or `None`,
`scanlines_race` a dict of `rows_cost`, `columns_cost`, `observations`,
`sigma_px`, `stopped_early` and `stop` (`None`, or a dict of `stopped`,
`"ROWS"` or `"COLUMNS"`, `round`, `iteration`, `gap` and `winner_cost`), or
`None`, and `image_adjustments` the
`ImageAdjustmentSpread` as a dict, `None` without a per-image release: its
pairs as `(x, y)`, its radial correction's as `(e_0, e_1)` and its rates' as
`(wx, wy, wz)`, `prior` and `spread` as dicts of `focal`, `principal_point`,
`radial_bspline` and `rolling_shutter`, and `near_prior` a list of dicts of
`image`, `parameter` (`"focal"`, `"principal_point"`, `"radial_bspline"` or
`"rolling_shutter"`) and `widths`, and `at_bound` a list of dicts of `image`,
`parameter`, `component` and `side` (`"upper"` or `"lower"`)),
`free_point_decision`
the dict `bundle_adjust_solve` reports (`sigma_px`, `observation_count`,
`outlier_count`, `decided`, `converged`, `to_finite`, `to_direction`,
`unscored`) or
`None` with the crossing off, `rounds` a list of dicts as `bundle_adjust_solve`
reports them (`end`, one of `"converged"`, `"settled_at_guard"` or
`"stopped"`, `kept_observations`, `sigma_px` or `None`, `start_cost` and
`cost`), `passes` a dict of `sigma_px`, `end` (`"settled"` or `"pass_limit"`),
`passes` (one dict per pass as `bundle_adjust_in_passes` reports it, its lists
in the reconstruction's indexes), `inclusion` (an `Inclusion`), and `images`,
`observations`, `set_aside`, `points_set_aside`, `stuck` and `unconstrained`
as `int64` arrays, and `set_aside_poses` (one dict per image as
`bundle_adjust_in_passes` reports it, `image` an image set index), their
indexes the same in the materialised value and in the one returned, and every refusal is a `ValueError` carrying the sentence
the error writes.

```python
adjusted, report = value.bundle_adjust(opt_f=True)
# A two-camera rig: camera 0 held, camera 1's focal and spline released.
adjusted, report = value.bundle_adjust(
    releases=[{}, {"focal": True, "distortion": True}]
)
print(report["median_residual_before"], "->", report["median_residual_after"])
for camera in report["cameras"]:
    print(camera["camera"], camera["focal_before"], "->", camera["focal_after"])
```

`focal_is_releasable(camera)` and `distortion_is_releasable(camera)` in
`sfmtool.reconstruction` take a `CameraIntrinsics` and return the core
functions' answers, so a caller can build `releases` without asking for a
release the call would refuse. They are module functions beside the
adjustment rather than properties of `CameraIntrinsics`, because what the
adjustment can release is a fact about the adjustment, not about the camera.

```python
from sfmtool.reconstruction import distortion_is_releasable, focal_is_releasable

releases = [
    {"focal": focal_is_releasable(c), "distortion": distortion_is_releasable(c)}
    for c in recon.cameras
]
```

## Testing

`crates/sfmtool-core/src/reconstruction/bundle_adjust/tests.rs` builds cameras on
a shallow arc looking at a cloud of points, with every observation at the exact
projection, so a perturbed copy of it has a known place to converge to; the
fixture needs no pixels, because the adjustment reads none. What it pins:

- The poses and the points converging, with three points held at the truth to
  pin the gauge the solve is otherwise free in, and the residual median coming
  down; the report's one round, the last pass's solve's, holding that pass's
  start cost, end cost and kept count, with no noise level.
- The input value untouched.
- A released focal found from 6 % off, reported, and written into the camera.
- The same with every image carrying its own intrinsic adjustment and its
  keypoints made through it: the solve holds the adjustments, its residual
  median ends under `10⁻³` px and every adjustment comes back as it went in,
  while the same pixels with the adjustments dropped end with a median over
  0.05 px.
- A value whose images are taken through two cameras adjusted rather than
  refused, each image read through its own lens: the poses converge, and each
  camera's report entry counts its images and holds its focal.
- A released spline moving toward a planted one with the focal, and a released
  `k1` on a `SIMPLE_RADIAL_FISHEYE` doing the same, each with the residual median
  falling by an order of magnitude and the report marking the camera's
  distortion released; a spline camera, a `k1` camera and a pinhole in one solve,
  the first two releasing their distortion and the third its focal alone; a
  spline camera released beside a pinhole held, which comes back unchanged.
- A rig of an `OPENCV_FISHEYE` camera and a spline camera, the first held and
  coming back unchanged while the spline moves, and a focal release on the
  `OPENCV_FISHEYE` refused naming it.
- Each per-camera refusal naming its camera in a one-line sentence: a distortion
  release without the focal, a distortion release on a `SIMPLE_PINHOLE`, a focal
  release on a `PINHOLE`.
- Every camera held, by an empty list and by an explicit one, giving the same
  solve bit for bit, the residual median falling and no lens moving.
- A release list one camera short and one camera long, refused.
- Each camera's outermost observation one of its own images', its radius
  measured from its principal point.
- The focal released on two cameras finding each its own planted focal and
  moving nothing else about either lens.
- A released principal point, planted 9 px off, moving more than halfway back,
  written into the camera, reported before and after, and nothing else about
  the lens moving; a held one reported unchanged and coming back exactly; two
  cameras, one releasing its principal point alone and one with its focal,
  each moving back along its own planted axis to within 3 px.
- The per-image release, on the fixture with every image's keypoints made
  through its own adjustment and handed in with none, image 5 unposed with an
  adjustment of its own: each posed image written back with a solved
  adjustment, the five averaging zero to `10⁻¹⁴` (the focal in `ln(1 + s)`), the camera's
  `per_image_adjustments` marking both parameters, the unposed image's
  intrinsics unchanged to `10⁻¹²` while its camera moved, the residual median
  halved, and the report's flags, spread (its standard deviation in pixels the
  adjustments' own, and the focal's that of `ln(1 + s)`), prior and derivation; under fixed widths a fifth of the
  adjustments, the images beyond two widths each at its own distance from the
  mean and the unposed image not among them, and none under wide ones; the
  principal point released per image alone keeping the focal, every focal
  scale and the focal flag, and reporting no focal width; a per-image focal on
  an `OPENCV_FISHEYE` refused naming it; a distortion beside a per-image focal
  accepted; and a solve with no per-image release reporting no spread and
  marking no camera.
- The per-image corrections
  ([corrections.rs](../../../crates/sfmtool-core/src/reconstruction/bundle_adjust/tests/corrections.rs)),
  on a scene of 12 `SFMTOOL_PINHOLE` images from a general motion, each image's
  keypoints made through its own planted radial correction and rates with
  0.1 px of noise: with the rates planted on rows and on columns and no stored
  setting, the fallback to `Unknown` racing both and choosing the planted
  scanlines at the lower cost, writing them into the camera, marking both
  names, recovering the rates and naming the comparison on `progress`; a
  choice of `Rows` run as one solve on rows whatever the camera stores, a
  stored `Columns` used with no choice, and an explicit `Unknown` racing beside
  a stored setting; two `Unknown` cameras raced in camera index order, each
  choosing its planted scanlines; an unposed image's spline
  unchanged to `10⁻¹²` while the mean correction moved into the camera's, and
  the report's means, standard deviations and widths of both corrections; an
  unposed image's rates kept when its camera's stored `Columns` is solved on
  and set to zero when the rates are solved on `Rows` instead;
  under narrow fixed widths, `near_prior` naming both corrections at their own
  distances; the refusals on a `SIMPLE_PINHOLE`, an `SFMTOOL_FISHEYE` and an
  `SFMTOOL_PINHOLE` whose domain end is zero or infinite, and of a scanlines
  list one camera short; a scanlines choice on a camera that releases no rates
  changing no bit of the answer; and a cancellation stopping both solves of a
  race, and with the early stop off ending the call before the second solve
  opens.
- The early stop (`tests/corrections.rs`): on the planted scenes the rule
  stops the solve on the other scanlines at round 2, iteration 1, the costs
  at the stop differing by the gap and the stopped phase's note saying where;
  the stopped race's answer equal to the bit to two full solves', the
  winner's setting the same as theirs; a race
  the rule never stops (an infinite threshold) on a scene it stops by
  default, equal to two full solves to the bit, report included, with the
  columns solve's phase reported after the rows solve's; repeated runs of a
  stopped race giving the same answer and stop to the bit; two `Unknown`
  cameras raced in order, equal to the bit to two full solves per race; a
  cancellation during the passes refusing the call before either
  race solve starts. In `race.rs`, the rule on scripted trajectories: the count, the
  threshold, the budget term with its later rounds, a change of trailing
  solve restarting the count, a round's start skipped, no stop under
  different kept counts, a finished solve keeping its last cost, the gap's
  units, the rate's window, and the same stop whichever solve reports first.
- A camera no posed image uses (one nothing references, one only an unposed
  image uses) coming back untouched, left out of the report, and its entry in
  the release list ignored even where its model could not take it.
- A point at infinity coming back a unit direction, and the infinity count with
  it, with the crossing off; and by default the same bearing, whose rays carry
  plenty of parallax, coming back finite where its truth sits among the other
  points, with the decision converged and reporting one point to finite.
- The progress messages: the size of the problem and the line saying how the
  passes ended beside the stages, the two medians under the stages that
  measured them, the second below the first; one `pass` phase per pass under
  the solve, each with its round; the bar reaching the end of the passes'
  share when they settle before their limit.
- The passes: a sighting pushed 30 px off set aside as a mismatch, listed by
  its track row in the report and in its pass's list, kept in its track, and
  its point placed within `10⁻⁴` of the truth, where one pass with the
  sighting kept leaves it more than 0.1 off; a setting of the passes
  out of range refused before anything runs; a first solve under its floor
  refused as `Degenerate`; with the crossing off and the
  mismatch and track tests off, a bearing whose rays have a depth kept a
  bearing; a held point moved off its rays kept exactly where it went in,
  not set aside, its sightings set aside; a ranged point
  whose other sightings are scattered kept at its distance, not set aside,
  its scattered sightings set aside; a ranged point whose every
  sighting, its reference image's included, is set aside rebuilt at its
  distance from the moved reference camera; a bearing crossed to finite by
  the first pass counted in the report's `to_finite`, though the last solve
  crossed nothing; and on two raced cameras the same bearing counted by the
  passes.
- A held point coming back at exactly the coordinate it went in at, with its
  constraint.
- The points that do not fit (`tests/kept_points.rs`), each listed and each
  value holding every point and track row it went in with: a point whose every
  sighting is scattered, its stored error the RMS of its sightings at the place
  stored and no worse than at its input coordinate, with the crossing on and
  off, the poses those of the adjustment without it; a point and a bearing with one sighting, below the
  track test's `min_track`, keeping their place in the frame of the camera that
  sees them; a bearing that has a depth, set aside with the crossing off, kept a
  bearing; a point with one sighting and no finite coordinate becoming the
  direction of its ray, or, ranged, standing on its ray at its distance; and a held point behind every camera listed, not moved,
  and storing an error of 0.
- Two groups of cameras joined only by a few established points close to one
  line, one group turned 8° about it, and new points in front of the line seen
  by both, their errors a median of 9 px and to one side per group: with the passes at
  their defaults the new points are set aside, re-triangulated to under half
  their errors at the start, and the group stays misplaced, with one solve over every observation the group turns back to within a
  quarter of the turn, and no point is lost either way.
- A patch frame scaling by the same ratio its placement distance did.
- Every refusal, by its own variant.

Bindings (`tests/rust_bindings/reconstruction/test_edited_reconstruction_rust_bindings.py`): the
call's shape over a real reconstruction -- the poses moving, the residual median
not getting worse, the report's populations and its per-camera entries, the value
that came back being a new base with no overlay, and the object it came from
untouched -- the no-keypoints refusal, a released principal point reported
and written back, a principal point released on an `OPENCV_FISHEYE`, the
per-image focal refused on the fixture's `SIMPLE_RADIAL` and released on a
`SFMTOOL_PINHOLE` switch of it, with both per-image releases written back
averaging zero and reported, the per-image principal point released alone
under a fixed prior, a malformed `image_prior` refused, a bound that is not
positive refused and an infinite one accepted, a stored offset outside its
bound brought to it and `at_bound` naming the images and sides, the unknown-key
refusal naming the eight keys, both corrections refused on the fixture's
`SIMPLE_RADIAL` and released on its `SFMTOOL_PINHOLE` switch with the
scanlines raced, written back and reported, a `"COLUMNS"` choice run as one
solve under a fixed corrections prior and then used as stored, an explicit
`"UNKNOWN"` racing again, and a misspelt or mistyped scanlines value refused.

## Non-goals

- Releasing the distortion of the multi-coefficient models (`RADIAL`,
  `OPENCV`, `OPENCV_FISHEYE`, …). The kernel has no release exact for them; switch
  the camera to a spline model first
  ([`switch-camera-model.md`](switch-camera-model.md)).
- Finding new points at infinity. The storage decision re-decides the
  representation of the points the value holds; appending bearings for tracks
  the value does not hold is
  [`../../cli/reconstruction/xform/find-points-at-infinity.md`](../../cli/reconstruction/xform/find-points-at-infinity.md).
- Adjusting a rig as a rig. Every image keeps its own free pose, whichever
  camera took it.
- Adding, removing or moving observations, or removing points. The adjustment
  reads the tracks it is given, and reports which points and observations do not
  fit for a caller to select or delete.
- Running in the background. The function is synchronous, and a caller that
  needs a responsive window runs it where a stall is acceptable.

## Open questions

- **The race after the passes.** The passes decide with the rates of a camera
  whose scanlines are unknown held at zero, and the race's plain solves
  re-admit nothing, so an observation that only the rates would fit stays set
  aside. Whether to run the decision steps once more after the race, or the
  passes again from the winner's state, is not measured.

- **The CLI's shared principal point.** `sfm xform --bundle-adjust` takes the
  per-image releases and the scanlines choice
  ([xform-command.md § Per-image releases](../../cli/reconstruction/xform/xform-command.md#per-image-releases))
  but has no key for the shared principal point. Whether it gains one is open.
- **Several `Unknown` cameras.** Each race is decided with the later cameras'
  rates held at zero, which their poses absorb in part. Whether releasing them
  could change an earlier choice, and whether a second pass over the cameras is
  worth its cost, is untested: every measured capture has one camera.
- **A second near tie for the early stop.** The evidence that a race's early
  lead can reverse, which is why the threshold is 100 rather than 25, is one
  near tie, the seoul bull's 7.4 units
  ([bundle-adjust-measurements.md](bundle-adjust-measurements.md#what-the-rule-would-do)).
  A second capture whose rows and columns solves end close would be worth
  replaying.
- **Reporting the guard per camera.** When the final round settles with a
  camera's distortion held at its step guard, the kernel's progress line names
  the camera, and `report.free_point_decision.converged` is `false`. Whether
  `BundleAdjustment` and this function's report also carry a per-camera flag,
  so the viewer's report can say "the spline of camera 0 ended at its
  monotonicity limit", is open.
- **An end-to-end fixture of a weakly supported spline tail.** The
  `dino_dog_toy` reconstruction behind the kernel's tail measurements
  ([`../geometry/bundle-adjustment-measurements.md`](../geometry/bundle-adjustment-measurements.md#a-weakly-supported-spline-tail))
  is not checked in, and the kernel's regression test of the case is
  synthetic. Whether to check in a 739 KB minimal `.sfmr` of it, for an
  end-to-end test at this level or through the Python binding, is a
  maintainer decision.
