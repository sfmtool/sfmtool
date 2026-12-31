// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bundle adjustment for images taken through one or more cameras.
//!
//! Jointly refines world-to-camera poses, world points, and optionally each
//! camera's focal length, radial coefficient or spline, and principal point by
//! minimizing soft-L1 pixel reprojection error over the observations a caller
//! includes ([`bundle_adjust_solve`]); the steps in its `inclusion` module
//! decide between solves which observations those are. It is the multi-view
//! generalization of [`crate::geometry::pose_refine`]. The design is in
//! `specs/core/geometry/bundle-adjustment.md`.
//!
//! Canonical camera frame throughout (the camera looks along `−Z`; a point in
//! front has `z < 0`). Each Levenberg–Marquardt step is taken over a local
//! `SO(3) × ℝ³` perturbation per image, `ℝ³` per point, and the optional
//! per-camera lens parameters (the two scalars or the radial spline
//! coefficients, and the principal point), with analytic Jacobians; points are eliminated by a Schur
//! complement and the dense reduced camera system is solved by a blocked
//! Cholesky factorization (`reduced_system`).

use std::borrow::Cow;

use nalgebra::{
    DMatrix, DVector, Matrix2, Matrix3, Point3, SMatrix, SVector, UnitQuaternion, Vector2, Vector3,
    Vector6,
};
use rayon::prelude::*;

use crate::analysis::reprojection_noise::{
    camera_keypoint_resolution_px, gated_reprojection_noise, ObservationResidual,
    ReprojectionNoise, OUTLIER_GATE,
};
use crate::camera::distortion::bspline::{
    basis_at, bspline_is_monotone, delta_and_deriv as bspline_delta_and_deriv,
    radial_bspline_insertion, smoothing_weight, BSPLINE_SUPPORT, MIN_BSPLINE_COEFFS,
};
use crate::camera::intrinsics::{
    ImageIntrinsicsList, IntrinsicAdjustment, RollingShutterScanlines, SplineRadial,
};
use crate::camera::CameraModel;
use crate::geometry::damping::{
    centre_spread_sq, damp_point, length_floor, PointSlots, UNITLESS_FLOOR,
};
use crate::geometry::pose_refine::{project_with_jac, refine_absolute_pose, step_pose};
use crate::geometry::rotation::least_rotation_between;
use crate::numeric::median_in_place;
use crate::progress::{Cancelled, Progress};
use crate::progress_info;
use crate::reconstruction::triangulation::points::{
    tangent_basis, triangulate_points_through_cameras, FewObservations, ObservationSet,
    PointDistance, PointRules,
};
use crate::reconstruction::triangulation::{
    bearing_score, fit_point_and_bearing, is_finite, observed_ray, PointBearingFitOptions,
    DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD,
};
use crate::CameraIntrinsics;

mod inclusion;
pub(crate) use inclusion::retriangulate_points_at;
pub use inclusion::{
    bundle_adjust_in_passes, bundle_adjust_solve, classify_images, decide_mismatches,
    decide_tracks, median_noise, resect_stuck_images, AdjustmentPasses, AdjustmentPassesError,
    AdjustmentPassesOptions, BundleSolveOptions, ConsensusStart, ImageClass, ImageClassOptions,
    ImageClassification, Inclusion, InclusionInputError, MedianNoise, MedianNoiseOptions,
    MismatchOptions, MismatchReport, ObservationInclusion, PassReport, PassesEnd, PointInclusion,
    SetAsidePoseReport, StuckResection, StuckResectionEnd, StuckResectionOptions, TrackOptions,
    TrackReport, CONSENSUS_START_MAX_ROUNDS, CONSENSUS_START_QUANTILE,
    DEFAULT_PASS_LOSS_SCALE_SIGMAS,
};
mod image_subset;
pub use image_subset::{
    bundle_adjust_image_subset, choose_spread_image_subset, ImageSubset, ImageSubsetAdjustment,
    ImageSubsetAdjustmentEnd, ImageSubsetAdjustmentError, ImageSubsetAdjustmentOptions,
    ImageSubsetPoint, SpreadImageSubset, SpreadImageSubsetError,
};
mod image_subset_consensus;
pub use image_subset_consensus::{
    bundle_adjust_image_subset_consensus, ConsensusFlag, ConsensusImage, ImageSubsetConsensus,
    ImageSubsetConsensusEnd, ImageSubsetConsensusError, ImageSubsetConsensusOptions,
    ImageSubsetConsensusRun, DEFAULT_FLAG_SPREAD_SIGMAS,
};
mod pose_refinement;
pub use pose_refinement::{
    refine_image_poses, ImagePoseRefinement, ImagePoseRefinementEnd, ImagePoseRefinementError,
    ImagePoseRefinementOptions,
};
mod reduced_system;
use reduced_system::{
    camera_normal_equations, eliminate_points, image_points, solve_reduced, PointElimination,
};

/// A point behind the camera / outside the model domain contributes this pixel
/// residual per component — large enough to be left out, finite so the robust
/// cost stays well-posed (matches `reprojection_residuals` / `pose_refine`).
pub(crate) const INVALID_RESIDUAL: f64 = 1e6;

/// The relative change of a round's cost under which a step counts as having
/// changed nothing: two such steps in a row end the round, as accepted steps
/// or as rejected full ones.
const TINY_COST_CHANGE: f64 = 1e-8;

/// The in-front floor for a finite observation, as a fraction of the
/// round's scene scale ([`in_front_floor`]). A point whose in-front measure is
/// at or under it sits on its camera's centre, where the projection is
/// singular; nothing a camera can image in focus is a millionth of the scene's
/// median depth away from it.
const IN_FRONT_FLOOR_FRACTION: f64 = 1e-6;

/// The name of the [`Progress::value`] each round of a solve reports once
/// before its first LM iteration and once at the end of each: the cost its damping
/// ladder compares at the state the round holds, the robust data cost over the
/// round's kept observations at its loss scale, the per-image prior with its
/// mean holds and the released splines' penalty, in px². It never rises within
/// a round, and it stays where it was after an iteration whose ladder found no
/// downhill step. Divided by the round's [`NOISE_VALUE`] squared it is in units
/// of `σ_n²`, the units [`FinalRound::prior`] is in and two solves are compared
/// in; two solves' costs compare directly only within one round and over the
/// same kept observations ([`KEPT_VALUE`]).
pub const COST_VALUE: &str = "cost";

/// The name of the [`Progress::value`] each round of a solve reports before
/// its first cost: how many observations it kept to solve over.
pub const KEPT_VALUE: &str = "kept observations";

/// The name of the [`Progress::value`] each round of a solve with a per-image
/// release reports before its first cost: the noise level `σ_n` the
/// round weighs its prior at, px, the gated RMS of its kept residuals at the
/// state it starts from.
pub const NOISE_VALUE: &str = "noise";

/// The name of the [`Progress::value`] an LM iteration of a round reports,
/// before its cost, when a step it tried crossed a bound of an image's
/// adjustment ([`ImagePriorOptions::bound`]): how many more times it factored
/// the reduced system for that, over its whole damping ladder. An iteration
/// that reports none factored it only as often as one without bounds.
pub const BOUND_SOLVES_VALUE: &str = "solves added by bounds";

/// How many rounds [`bundle_adjust_solve`] runs: one, or two where its
/// per-image prior is derived (`derived_prior`: some camera releases a
/// per-image parameter and the widths are not fixed), which runs the round a
/// second time under widths derived from the first.
pub(crate) fn rounds_run(derived_prior: bool) -> usize {
    if derived_prior {
        2
    } else {
        1
    }
}

/// Default widening multiplier on a solve's loss scale for protected
/// observations (see [`bundle_adjust_solve`]'s `protected`).
pub const DEFAULT_PROTECTED_LOSS_SCALE: f64 = 3.0;

/// What the solve owns of a point, orthogonal to the representation the point
/// currently carries.
///
/// See "Point constraints" in `specs/core/geometry/bundle-adjustment.md`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PointConstraint {
    /// The solve owns the point: its position moves, and under
    /// [`FreePointPolicy::cross`] it is solved in inverse depth and its
    /// representation is decided from its rays at the end of the solve.
    #[default]
    Free,
    /// The caller owns the point's distance from a reference and the solve owns
    /// its direction: the point is `X = O + r·d` with `d` its only parameter.
    Ranged,
    /// The caller owns the point: its coordinate is fixed for the whole solve,
    /// its observations still form residuals and camera blocks, and it has no
    /// parameters.
    Held,
}

/// Where a ranged point's distance is measured from.
///
/// A reference is a function of the camera poses, never a fixed world point: a
/// distance measured from a coordinate the cameras are free to move away from
/// constrains nothing about the cameras, because the adjustment's gauge is
/// free. Both forms resolve to a world position through
/// `C_k = −R_kᵀ · t_k` at whatever poses the round holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DistanceReference {
    /// One image's camera centre: "the landmark is `r` from where this
    /// photograph was taken".
    Image(u32),
    /// The mean of several images' camera centres, `O = (1/|K|)·Σ C_k`: a
    /// capture station whose frames sit close together and none of which is the
    /// survey point on its own.
    ImageMean(Vec<u32>),
}

impl DistanceReference {
    /// The image indices whose camera centres are averaged, in the caller's
    /// order.
    pub fn images(&self) -> &[u32] {
        match self {
            Self::Image(k) => std::slice::from_ref(k),
            Self::ImageMean(ks) => ks,
        }
    }
}

/// The constraint on every point, and what the ranged ones are held at.
///
/// The three arrays are parallel to the adjustment's `points`. `distance` and
/// `reference` are read only where `constraint` is [`PointConstraint::Ranged`]:
/// `distance` carries the distance (`+∞` for a direction, which needs no
/// reference) and `reference` the pose-relative origin it is measured from.
///
/// [`PointConstraints::all_free`] plus the two setters is the intended way to
/// build one, so a caller states only the points it owns.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointConstraints {
    /// One constraint per point.
    pub constraint: Vec<PointConstraint>,
    /// One distance per point; read where the constraint is ranged, `NaN`
    /// elsewhere.
    pub distance: Vec<f64>,
    /// One reference per point; read where the constraint is ranged at a finite
    /// distance, `None` elsewhere.
    pub reference: Vec<Option<DistanceReference>>,
}

impl PointConstraints {
    /// `n_pt` free points: the state a caller starts from and edits.
    pub fn all_free(n_pt: usize) -> Self {
        Self {
            constraint: vec![PointConstraint::Free; n_pt],
            distance: vec![f64::NAN; n_pt],
            reference: vec![None; n_pt],
        }
    }

    /// Hold point `p` at whatever coordinate the caller hands the adjustment.
    pub fn hold(&mut self, p: usize) {
        self.constraint[p] = PointConstraint::Held;
        self.distance[p] = f64::NAN;
        self.reference[p] = None;
    }

    /// Range point `p` at `distance` from `reference`, the solve keeping only
    /// its direction. `f64::INFINITY` is a direction and takes no reference.
    pub fn constrain_distance(
        &mut self,
        p: usize,
        distance: f64,
        reference: Option<DistanceReference>,
    ) {
        self.constraint[p] = PointConstraint::Ranged;
        self.distance[p] = distance;
        self.reference[p] = reference;
    }

    /// The constraint set three parallel per-point arrays state, or `None` when
    /// they state nothing beyond "every point free" -- which is the off position
    /// the kernel's parity requirement is stated against, and is why this is not
    /// simply always a set.
    ///
    /// `held` marks the points the caller owns outright, `distance` carries a
    /// ranged point's distance (`NaN` where the point is not ranged), and
    /// `reference` where a finite distance is measured from. The arrays are the
    /// shape a caller reading columns off a file or arrays out of a numpy world
    /// already has, and the checks below are the ones neither of them should be
    /// writing twice: the two constraints are exclusive on one point, a distance
    /// is strictly positive or `+inf`, a finite one names a reference, and a
    /// reference names at least one image, each of which exists.
    ///
    /// The messages name the arrays -- `distance[p]`, `distance_from[p]` -- so a
    /// caller that took them from a keyword argument can hand the sentence
    /// straight to its user.
    pub fn from_arrays(
        held: Option<&[bool]>,
        distance: Option<&[f64]>,
        reference: &[Option<DistanceReference>],
        n_pt: usize,
        n_img: usize,
    ) -> Result<Option<Self>, PointConstraintsError> {
        let mut constraints = PointConstraints::all_free(n_pt);
        let mut any = false;
        for p in 0..n_pt {
            let is_held = held.is_some_and(|h| h[p]);
            let r = distance.map_or(f64::NAN, |d| d[p]);
            let is_ranged = !r.is_nan();
            if is_held && is_ranged {
                return Err(PointConstraintsError::HeldAndRanged(p));
            }
            if is_held {
                constraints.hold(p);
                any = true;
                continue;
            }
            if !is_ranged {
                continue;
            }
            if r <= 0.0 {
                return Err(PointConstraintsError::NotADistance {
                    point: p,
                    distance: r,
                });
            }
            let origin = if r.is_finite() {
                let origin = reference.get(p).cloned().flatten().ok_or(
                    PointConstraintsError::NoReference {
                        point: p,
                        distance: r,
                    },
                )?;
                if origin.images().is_empty() {
                    return Err(PointConstraintsError::EmptyReference { point: p });
                }
                for &k in origin.images() {
                    if k as usize >= n_img {
                        return Err(PointConstraintsError::ReferenceOutOfRange {
                            point: p,
                            image: k,
                            image_count: n_img,
                        });
                    }
                }
                Some(origin)
            } else {
                // A direction is measured from nothing, so an origin given here
                // is read as the caller stating a reference the geometry never
                // needs.
                None
            };
            constraints.constrain_distance(p, r, origin);
            any = true;
        }
        Ok(any.then_some(constraints))
    }
}

/// Why per-point arrays state no constraint set.
///
/// Every variant is a statement the arrays make that the adjustment cannot
/// honour, rather than a failure of the solve: the caller is building the
/// constraints, and what it hears back is which point it got wrong.
#[derive(Debug, Clone, PartialEq)]
pub enum PointConstraintsError {
    /// One point is both held and ranged.
    HeldAndRanged(usize),
    /// A ranged point's distance is not one: zero, negative, or `-inf`.
    NotADistance {
        /// The point.
        point: usize,
        /// The distance stated for it.
        distance: f64,
    },
    /// A ranged point's finite distance names no reference to measure from.
    NoReference {
        /// The point.
        point: usize,
        /// The distance stated for it.
        distance: f64,
    },
    /// A ranged point's reference is an [`DistanceReference::ImageMean`] of no
    /// image, so there is no camera centre to measure from.
    EmptyReference {
        /// The point.
        point: usize,
    },
    /// A reference names an image past the solve's `n_img` images.
    ReferenceOutOfRange {
        /// The point.
        point: usize,
        /// The image named.
        image: u32,
        /// How many images there are.
        image_count: usize,
    },
}

impl std::fmt::Display for PointConstraintsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PointConstraintsError::HeldAndRanged(p) => write!(
                f,
                "point {p} is both held and ranged; a held point owns its whole \
                 coordinate, so there is no direction left for a distance to constrain"
            ),
            PointConstraintsError::NotADistance { point, distance } => write!(
                f,
                "distance[{point}] = {distance} is not a distance; a ranged point needs a \
                 strictly positive one, +inf for a direction, or NaN to be left free"
            ),
            PointConstraintsError::NoReference { point, distance } => write!(
                f,
                "distance[{point}] = {distance} is finite and needs a distance_from: a \
                 distance is measured from a camera centre, not from the world frame"
            ),
            PointConstraintsError::EmptyReference { point } => write!(
                f,
                "distance_from[{point}] names no image; a distance is measured from the \
                 mean of at least one camera centre"
            ),
            PointConstraintsError::ReferenceOutOfRange {
                point,
                image,
                image_count,
            } => write!(
                f,
                "distance_from[{point}] names image {image}, past the {image_count} images"
            ),
        }
    }
}

impl std::error::Error for PointConstraintsError {}

/// Why [`bundle_adjust_solve`] refused its input.
///
/// The solve checks every length, index and camera it reads before it moves
/// anything, so a caller's mistake is this error and the state it was handed
/// is left as it was.
#[derive(Debug, Clone, PartialEq)]
pub enum BaInputError {
    /// [`BaCameras::cameras`] is empty.
    NoCamera,
    /// An array's length differs from that of `reference`, the array or count
    /// it must match. Both are named as the parameter or field they are:
    /// `quats`, `points`, `obs_img`, `cameras`, and so on.
    Length {
        /// The array whose length is wrong.
        array: &'static str,
        /// Its length.
        len: usize,
        /// What it must match.
        reference: &'static str,
        /// The length it must have.
        expected: usize,
    },
    /// An image's entry of [`BaCameras::image_camera`] is past the cameras.
    CameraIndexOutOfRange {
        /// The image.
        image: usize,
        /// The camera index it names.
        camera: u32,
        /// How many cameras there are.
        num_cameras: usize,
    },
    /// An observation names an image past the poses.
    ObservationImageOutOfRange {
        /// The observation's index.
        observation: usize,
        /// The image it names.
        image: u32,
        /// How many images there are.
        num_images: usize,
    },
    /// An observation names a point past the points.
    ObservationPointOutOfRange {
        /// The observation's index.
        observation: usize,
        /// The point it names.
        point: u32,
        /// How many points there are.
        num_points: usize,
    },
    /// A camera whose own rolling shutter the projection cannot apply
    /// (`CameraIntrinsics::check_rolling_shutter`), with the reason.
    Camera {
        /// The camera's index.
        camera: usize,
        /// Why it was refused.
        reason: String,
    },
    /// An image adjustment its camera cannot take
    /// (`CameraIntrinsics::check_adjustment`), with the reason.
    ImageAdjustment {
        /// The image.
        image: usize,
        /// Why it was refused.
        reason: String,
    },
    /// A camera releases its images' rolling-shutter rates with no entry in
    /// [`BaCameras::rolling_shutter_scanlines`] to read them on.
    RollingShutterWithoutScanlines {
        /// The camera's index.
        camera: usize,
    },
    /// A point constraint the solve cannot honour; the variants are those
    /// [`PointConstraints::from_arrays`] returns.
    PointConstraint(PointConstraintsError),
    /// [`BaCameras::bspline_trend`]'s support weight is not positive and
    /// finite.
    SplineTrendWeight {
        /// The weight given.
        support_weight: f64,
    },
    /// A setting of [`bundle_adjust_solve`] that must be positive and finite
    /// is not: `sigma_px`, [`BundleSolveOptions::loss_scale_sigmas`], or the
    /// loss scale their product makes.
    SolveSetting {
        /// The setting, named as its parameter or field is, or `"loss scale"`
        /// for the product.
        setting: &'static str,
        /// The value given, or the product.
        value: f64,
    },
    /// [`BundleSolveOptions::guard_sigmas`] is not positive: zero, negative or
    /// `NaN`. `f64::INFINITY` is no guard.
    GuardSigmas {
        /// The value given.
        guard_sigmas: f64,
    },
    /// An entry of [`ImagePriorOptions::bound`] is not positive: zero, negative
    /// or `NaN`. `f64::INFINITY` is no bound.
    ImageBound {
        /// The adjustment the entry bounds.
        parameter: ImageAdjustmentParameter,
        /// The value given.
        bound: f64,
    },
}

impl std::fmt::Display for BaInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoCamera => write!(f, "the cameras list holds no camera"),
            Self::Length {
                array,
                len,
                reference,
                expected,
            } => write!(
                f,
                "{array} has {len} entries but {reference} has {expected}"
            ),
            Self::CameraIndexOutOfRange {
                image,
                camera,
                num_cameras,
            } => write!(
                f,
                "image_camera[{image}] names camera {camera}, past the {num_cameras} cameras"
            ),
            Self::ObservationImageOutOfRange {
                observation,
                image,
                num_images,
            } => write!(
                f,
                "obs_img[{observation}] names image {image}, past the {num_images} images"
            ),
            Self::ObservationPointOutOfRange {
                observation,
                point,
                num_points,
            } => write!(
                f,
                "obs_pt[{observation}] names point {point}, past the {num_points} points"
            ),
            Self::Camera { camera, reason } => write!(f, "camera {camera}: {reason}"),
            Self::ImageAdjustment { image, reason } => write!(f, "image {image}: {reason}"),
            Self::RollingShutterWithoutScanlines { camera } => write!(
                f,
                "camera {camera} releases its images' rolling-shutter rates without a \
                 rolling_shutter_scanlines setting to read them on"
            ),
            Self::PointConstraint(e) => e.fmt(f),
            Self::SplineTrendWeight { support_weight } => write!(
                f,
                "the spline trend's support weight {support_weight} is not positive and finite"
            ),
            Self::SolveSetting { setting, value } => {
                write!(f, "{setting} is {value}, not positive and finite")
            }
            Self::GuardSigmas { guard_sigmas } => write!(
                f,
                "guard_sigmas is {guard_sigmas}, not positive (infinity is no guard)"
            ),
            Self::ImageBound { parameter, bound } => write!(
                f,
                "the bound on each image's {} is {bound}, not positive (infinity is no bound)",
                parameter.name()
            ),
        }
    }
}

impl std::error::Error for BaInputError {}

impl From<PointConstraintsError> for BaInputError {
    fn from(e: PointConstraintsError) -> Self {
        Self::PointConstraint(e)
    }
}

/// `Err` unless `len` is `expected`.
fn check_length(
    array: &'static str,
    len: usize,
    reference: &'static str,
    expected: usize,
) -> Result<(), BaInputError> {
    if len == expected {
        Ok(())
    } else {
        Err(BaInputError::Length {
            array,
            len,
            reference,
            expected,
        })
    }
}

/// That every observation names one of `n_img` images and `n_pt` points.
fn check_observation_indexes(
    obs_img: &[u32],
    n_img: usize,
    obs_pt: &[u32],
    n_pt: usize,
) -> Result<(), BaInputError> {
    if let Some((observation, &image)) = obs_img
        .iter()
        .enumerate()
        .find(|(_, &i)| i as usize >= n_img)
    {
        return Err(BaInputError::ObservationImageOutOfRange {
            observation,
            image,
            num_images: n_img,
        });
    }
    if let Some((observation, &point)) =
        obs_pt.iter().enumerate().find(|(_, &p)| p as usize >= n_pt)
    {
        return Err(BaInputError::ObservationPointOutOfRange {
            observation,
            point,
            num_points: n_pt,
        });
    }
    Ok(())
}

/// How a free point's representation is decided.
///
/// [`FreePointPolicy::default`] crosses: every caller in the crate passes it,
/// so free points are solved in inverse depth and decided at the end of each
/// solve unless a caller opts out. [`FreePointPolicy::NO_CROSS`] is the opt-out,
/// the crossing off: the caller's `point_at_infinity` mask is honoured for the
/// whole solve, so every free point keeps the representation it is handed in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreePointPolicy {
    /// Solve every free point in inverse depth about a fixed anchor, so that it
    /// can move between near and infinity within a round, and decide at the end
    /// of the solve whether it is stored as a position or as a direction, on the
    /// point-or-bearing test at the noise level the final round's residuals
    /// measure. See "Free points: inverse depth and the storage decision" in
    /// `specs/core/geometry/bundle-adjustment.md`.
    pub cross: bool,
}

impl FreePointPolicy {
    /// Free points are solved in inverse depth and stored as the storage
    /// decision says: the default.
    pub const CROSS: FreePointPolicy = FreePointPolicy { cross: true };
    /// Free points keep the representation the caller handed in, for the
    /// whole solve: the opt-out, `cross: false`.
    pub const NO_CROSS: FreePointPolicy = FreePointPolicy { cross: false };
}

impl Default for FreePointPolicy {
    fn default() -> Self {
        Self::CROSS
    }
}

/// The end-of-solve storage decision under [`FreePointPolicy::cross`]: the
/// noise level the free points were decided at and what the decision changed
/// against the caller's input representation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreePointDecision {
    /// The noise level the free points are decided at: the RMS per-axis
    /// residual, in pixels, over the final round's kept observations of finite
    /// points at the state the solve ended at, outliers gated out as
    /// [`crate::analysis::reprojection_noise::OUTLIER_GATE`] does, and never
    /// under the cameras' keypoint resolution. `None` where the final round
    /// kept no observation of a finite point.
    pub sigma_px: Option<f64>,
    /// How many observations `sigma_px` is measured over.
    pub observation_count: usize,
    /// How many were left out as outliers.
    pub outlier_count: usize,
    /// Whether the test was read. It is unless there is no level to read it at
    /// or the solve was cancelled, and each free point is then stored as the
    /// solve left it: a position where its inverse depth is positive and a
    /// direction where it is zero.
    pub decided: bool,
    /// Whether the final round met its convergence test, rather than stopping
    /// on its iteration budget or settling with a camera's distortion held at
    /// its step guard (a `k1` at the fold of the imaged field, a spline at its
    /// monotonicity limit) while the full step was one the guard forbids. The
    /// decision is read either way; a round that stopped short measures a level
    /// that still carries pose error, which errs toward a direction, and this
    /// says so.
    pub converged: bool,
    /// Free points the caller handed in as directions that are stored finite.
    pub to_finite: usize,
    /// Free points the caller handed in as positions that are stored as
    /// directions.
    pub to_direction: usize,
    /// Free points with an estimate that the test could not score, because
    /// the final round kept fewer than two usable observations of them (the
    /// caller, the guard or the in-front floor left out the rest). Each is
    /// stored in the representation the caller handed it in -- as the solve
    /// left it where that is the same, and as handed in otherwise -- and is
    /// counted in neither `to_finite` nor `to_direction`. Zero where the test
    /// was not read.
    pub unscored: usize,
}

/// The cameras of a solve, and which of them took each image.
///
/// The camera list and the image-to-camera column only mean something
/// together, so they travel as one argument and are checked in one place: an
/// empty camera list, an `image_camera` whose length is not the image count,
/// or an index past the list is a caller error, which [`bundle_adjust_solve`]
/// returns as a [`BaInputError`] like its other shape checks.
///
/// `image_camera` is a [`Cow`] so that [`BaCameras::shared`] can own the
/// all-zero column it builds, while a caller with a column of its own lends it
/// (`image_camera: column.as_slice().into()`).
#[derive(Clone, Debug)]
pub struct BaCameras<'a> {
    /// One entry per camera; each carries its own model, parameters and
    /// initial focal.
    pub cameras: &'a [CameraIntrinsics],
    /// One entry per image: the index into `cameras` of the camera that took
    /// it.
    pub image_camera: Cow<'a, [u32]>,
    /// What each camera may release, one entry per camera, or `None` for every
    /// camera taking the solve's release flags as they are.
    ///
    /// An entry narrows the flags for its camera: the focal is released under
    /// `opt_f && focal`, `k1` under `opt_k1 && distortion`, the spline under
    /// `opt_bspline && distortion` and the principal point under
    /// `opt_pp && principal_point`, each still only where the camera's model
    /// admits it. So a caller that decides the releases camera by camera passes
    /// every flag on and states the choice here. A length other than the camera
    /// count is a caller error, checked with the others.
    pub releases: Option<&'a [CameraRelease]>,
    /// Each image's intrinsic adjustment, one per image, or `None` for every
    /// image read through its camera exactly.
    ///
    /// Every observation is projected, differentiated and tested for the solve
    /// through its camera with its image's adjustment applied, while a released
    /// focal, distortion or principal point is still the camera's shared one,
    /// the adjustment applied on top of it. The solve holds the adjustments
    /// unless the image's camera releases them per image (`opt_image_f`,
    /// `opt_image_pp`, `opt_image_radial_bspline`,
    /// `opt_image_rolling_shutter`), and returns them in
    /// [`BundleAdjustment::image_adjustments`]. A length other than the image
    /// count is a caller error, checked with the others. All-zero adjustments
    /// with no per-image release are the same solve as `None`, to the bit.
    pub image_adjustments: Option<Cow<'a, [IntrinsicAdjustment]>>,
    /// Each camera's rolling-shutter scanlines setting, one per camera, or
    /// `None` for no camera with one: what an image's rolling-shutter rates in
    /// [`Self::image_adjustments`] are read on. A camera whose images carry
    /// non-zero rates, or that releases them per image, needs its setting
    /// here. A length other than the camera
    /// count is a caller error, checked with the others. So is an image
    /// adjustment its camera cannot take (`CameraIntrinsics::check_adjustment`),
    /// and a camera whose own rolling shutter it could not apply.
    pub rolling_shutter_scanlines: Option<&'a [Option<RollingShutterScanlines>]>,
    /// How a released spline is regularized toward a global trend
    /// ([`SplineTrendOptions::default`] is what [`BaCameras::shared`] and the
    /// reconstruction-level adjustment set), or `None` for the
    /// second-difference penalty alone. Applies to every camera whose spline
    /// the solve releases. A support weight that is not positive and finite is
    /// a caller error, checked with the others.
    pub bspline_trend: Option<SplineTrendOptions>,
}

/// The trend regularization of a released radial spline: how a coefficient
/// that the data barely reach is placed.
///
/// The correction is read as a global trend `a·τ² + b·τ³` (`τ = d/d_max`)
/// plus a residual spline. Both trend terms keep the gauge
/// `δ(0) = δ'(0) = 0`, and the clamped cubic basis represents them exactly,
/// so the trend lives in the coefficient space the camera already stores and
/// nothing new is stored. At each round's first linearization the trend is
/// fitted to the coefficients by least squares weighed by each coefficient's
/// data diagonal `dᵢ`, so the well-supported coefficients decide it, and each
/// coefficient's departure from it is pulled toward zero with the weight
///
/// ```text
/// wᵢ = t / (1 + dᵢ/t)³,   t = κ · d_ref
/// ```
///
/// where `d_ref` is the camera's largest data diagonal. A coefficient with
/// much less data than `t` is placed by the trend; one with ten times `t` is
/// pulled with a weight under `10⁻⁴` of its own data's, so a well-supported
/// spline comes back as it would without the option. The second-difference
/// rows apply to the residual rather than to the coefficients, so they do not
/// bend the trend.
///
/// Under this option the spline step guard also asks an `SFMTOOL_FISHEYE`
/// map to reach, by `θ = π`, 5% past the camera's farthest observation from
/// its principal point (capped at the farthest image corner), or to reach no
/// less far than the current map does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplineTrendOptions {
    /// `κ`: the share of the camera's largest data diagonal below which a
    /// coefficient is placed by the trend. Positive and finite.
    pub support_weight: f64,
    /// Whether the trend carries the cubic term `b·τ³` as well as `a·τ²`.
    pub cubic: bool,
}

impl Default for SplineTrendOptions {
    /// `κ = 10⁻²` with the cubic term.
    fn default() -> Self {
        Self {
            support_weight: 1e-2,
            cubic: true,
        }
    }
}

/// What the solve may move of one camera's lens, besides the poses and points
/// every solve moves.
///
/// The per-camera half of a release decision: [`BaCameras::releases`] holds one
/// per camera, and the reconstruction-level adjustment takes its list in this
/// type too. A camera with none of the seven is held, which is also `Default`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CameraRelease {
    /// Release the focal length.
    pub focal: bool,
    /// Release the lens distortion: `k1` on `SIMPLE_RADIAL_FISHEYE`, the radial
    /// spline on `SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE`.
    pub distortion: bool,
    /// Release the principal point, `(cx, cy)`, on any model that has one.
    pub principal_point: bool,
    /// Release each image's focal scale, the `focal` of its
    /// [`IntrinsicAdjustment`], on the models the focal itself is released on.
    /// The camera's shared focal is held during the solve and takes the images'
    /// mean after every round, so this moves the shared focal as well, and with
    /// [`Self::focal`] it is the same release.
    pub image_focal: bool,
    /// Release each image's principal-point offset, on any model that has a
    /// principal point. The camera's
    /// shared principal point is held during the solve and takes the images'
    /// mean after every round, so this moves the shared principal point as
    /// well, and with [`Self::principal_point`] it is the same release.
    pub image_principal_point: bool,
    /// Release each image's radial correction, the `radial_bspline` of its
    /// [`IntrinsicAdjustment`], on an `SFMTOOL_PINHOLE` camera whose spline
    /// domain end is positive and finite. The mean of the camera's images'
    /// corrections is held through each round, and moved into the camera's
    /// spline after it.
    pub image_radial_bspline: bool,
    /// Release each image's rolling-shutter rates, the `rolling_shutter` of
    /// its [`IntrinsicAdjustment`], on an `SFMTOOL_PINHOLE` camera, read on
    /// the camera's entry of [`BaCameras::rolling_shutter_scanlines`], which
    /// it must have. The mean of the camera's images' rates is held at its
    /// value when the solve starts.
    pub image_rolling_shutter: bool,
}

impl CameraRelease {
    /// Nothing released: the camera is held.
    pub const HELD: CameraRelease = CameraRelease {
        focal: false,
        distortion: false,
        principal_point: false,
        image_focal: false,
        image_principal_point: false,
        image_radial_bspline: false,
        image_rolling_shutter: false,
    };
    /// The focal alone.
    pub const FOCAL: CameraRelease = CameraRelease {
        focal: true,
        ..Self::HELD
    };
    /// The focal and the lens distortion.
    pub const FOCAL_AND_DISTORTION: CameraRelease = CameraRelease {
        focal: true,
        distortion: true,
        ..Self::HELD
    };
    /// Everything a camera can release: what a camera takes when
    /// [`BaCameras::releases`] is `None`, so that the solve's flags apply to it
    /// as they are.
    pub const ALL: CameraRelease = CameraRelease {
        focal: true,
        distortion: true,
        principal_point: true,
        image_focal: true,
        image_principal_point: true,
        image_radial_bspline: true,
        image_rolling_shutter: true,
    };
}

/// The widths of one camera's prior on its images' intrinsic adjustments: how
/// far, as a Gaussian's standard deviation, each image's adjustment is expected
/// to lie from the mean of the camera's images.
///
/// `focal` is the width of the log focal scale `t = ln(1 + s)`, which reads as
/// a fraction of the focal for small values, as the scale `s` does, since
/// `t ≈ s`; `principal_point` is the principal-point offset's, in the
/// short-side unit `min(width, height)` and the same on both axes;
/// `radial_bspline` is the radial correction's, in units of the normalized
/// radius `ρ` and the same for both coefficients; `rolling_shutter` is the
/// rolling-shutter rates', in radians per short side of readout and the same
/// for all three. The four units differ, so the widths cannot be compared as
/// numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImagePriorWidths {
    /// The width of the log focal scale `ln(1 + s)`, read as a fraction.
    pub focal: f64,
    /// The principal-point offset's width, in the short-side unit.
    pub principal_point: f64,
    /// The radial correction's width, in units of `ρ`.
    pub radial_bspline: f64,
    /// The rolling-shutter rates' width, in radians per short side of readout.
    pub rolling_shutter: f64,
}

impl ImagePriorWidths {
    /// Every width `NaN`: what a camera reports for the parameters it does
    /// not release per image.
    pub const NAN: ImagePriorWidths = ImagePriorWidths {
        focal: f64::NAN,
        principal_point: f64::NAN,
        radial_bspline: f64::NAN,
        rolling_shutter: f64::NAN,
    };

    /// Every entry infinite: as [`ImagePriorOptions::bound`], no bound.
    pub const INFINITE: ImagePriorWidths = ImagePriorWidths {
        focal: f64::INFINITY,
        principal_point: f64::INFINITY,
        radial_bspline: f64::INFINITY,
        rolling_shutter: f64::INFINITY,
    };

    /// The entry of one kind of adjustment.
    pub fn of(&self, parameter: ImageAdjustmentParameter) -> f64 {
        match parameter {
            ImageAdjustmentParameter::Focal => self.focal,
            ImageAdjustmentParameter::PrincipalPoint => self.principal_point,
            ImageAdjustmentParameter::RadialBspline => self.radial_bspline,
            ImageAdjustmentParameter::RollingShutter => self.rolling_shutter,
        }
    }
}

/// One of the parameters an intrinsic adjustment holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageAdjustmentParameter {
    /// The focal scale.
    Focal,
    /// The principal-point offset.
    PrincipalPoint,
    /// The radial correction.
    RadialBspline,
    /// The rolling-shutter rates.
    RollingShutter,
}

impl ImageAdjustmentParameter {
    /// Every parameter, in the order a camera's `per_image_adjustments` lists
    /// them.
    pub const ALL: [ImageAdjustmentParameter; 4] = [
        ImageAdjustmentParameter::Focal,
        ImageAdjustmentParameter::PrincipalPoint,
        ImageAdjustmentParameter::RadialBspline,
        ImageAdjustmentParameter::RollingShutter,
    ];

    /// The parameter [`Self::name`] calls `name`, or `None` for any other
    /// word.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }

    /// The parameter's name on every surface: `"focal"`,
    /// `"principal_point"`, `"radial_bspline"` or `"rolling_shutter"`, the
    /// words a camera's `per_image_adjustments` list.
    pub fn name(self) -> &'static str {
        match self {
            ImageAdjustmentParameter::Focal => "focal",
            ImageAdjustmentParameter::PrincipalPoint => "principal_point",
            ImageAdjustmentParameter::RadialBspline => "radial_bspline",
            ImageAdjustmentParameter::RollingShutter => "rolling_shutter",
        }
    }
}

/// One component of an image's intrinsic adjustment that a solve ended at its
/// bound ([`ImagePriorOptions::bound`]). The observations ask for more than a
/// lens moves between two photographs, which more often says the image's pose
/// is wrong than that its lens moved that far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageAtBound {
    /// The image.
    pub image: usize,
    /// Which of its adjustments.
    pub parameter: ImageAdjustmentParameter,
    /// Which component of that adjustment: 0 for the focal scale, 0 or 1 for
    /// the principal point's `x` or `y` and for the radial correction's `e_0`
    /// or `e_1`, and 0, 1 or 2 for the rolling-shutter rates' `ωx`, `ωy` or
    /// `ωz`.
    pub component: usize,
    /// Whether it ended at the upper end of its interval, `+bound`, rather than
    /// at the lower, `−bound`.
    pub upper: bool,
}

/// How the widths of the prior on a per-image release are chosen, and how far
/// an image's adjustment may move.
///
/// By default each camera's widths are derived from the solve itself: the first
/// round runs under `loose`, and before every later round each width becomes
/// the robust spread of the camera's images' deviations from their mean, with
/// the prior's pull undone and the measurement noise subtracted, clamped to
/// `[floor, loose]`. `fixed` sets every camera's widths for every round and
/// derives nothing. `bound` is a limit rather than a width: no released
/// adjustment leaves its interval, whatever the observations ask for. See "The
/// per-image release" and "The bounds on the per-image adjustments" in
/// `specs/core/geometry/bundle-adjustment.md`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImagePriorOptions {
    /// The widths of the first round, and the most a derived width may be.
    pub loose: ImagePriorWidths,
    /// The least a derived width may be.
    pub floor: ImagePriorWidths,
    /// When set, every camera's prior has these widths in every round, used as
    /// they are, and nothing is derived.
    pub fixed: Option<ImagePriorWidths>,
    /// How far each component of a released adjustment may be from its camera's
    /// shared value at the start of a round, on either side: the log focal
    /// scale, each axis of the principal-point offset, each coefficient of the
    /// radial correction and each rolling-shutter rate, in the widths' units.
    /// Positive; `f64::INFINITY` is no bound. An adjustment outside its interval
    /// at the start of a round is moved to the nearer end, and its image's pose
    /// with it so that its points project where they did as nearly as they can.
    /// One the solve holds is not read against it.
    pub bound: ImagePriorWidths,
}

impl Default for ImagePriorOptions {
    fn default() -> Self {
        Self {
            loose: ImagePriorWidths {
                focal: 0.1,
                principal_point: 0.1,
                radial_bspline: 0.01,
                rolling_shutter: 0.01,
            },
            floor: ImagePriorWidths {
                focal: 0.001,
                principal_point: 0.001,
                radial_bspline: 1e-4,
                rolling_shutter: 1e-4,
            },
            fixed: None,
            bound: ImagePriorWidths {
                focal: 0.1,
                principal_point: 0.05,
                radial_bspline: 0.05,
                rolling_shutter: 0.1,
            },
        }
    }
}

impl ImagePriorOptions {
    /// `Err` where an entry of [`Self::bound`] is not positive.
    pub(crate) fn check(&self) -> Result<(), BaInputError> {
        for parameter in ImageAdjustmentParameter::ALL {
            let bound = self.bound.of(parameter);
            if bound.is_nan() || bound <= 0.0 {
                return Err(BaInputError::ImageBound { parameter, bound });
            }
        }
        Ok(())
    }

    /// [`Self::bound`] per component, in the order of [`IMG_PARAMS`].
    fn component_bounds(&self) -> [f64; IMG_PARAMS] {
        std::array::from_fn(|k| self.bound.of(param_kind(k).0))
    }
}

/// The prior one camera's per-image release ran under, as the solve reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImagePrior {
    /// The widths the final round ran under. `NaN` for a parameter the camera
    /// does not release per image.
    pub widths: ImagePriorWidths,
    /// Whether the widths were derived from the solve, rather than set by
    /// [`ImagePriorOptions::fixed`].
    pub derived: bool,
    /// The last derivation's spread before it was clamped to the floor and the
    /// loose width, so a reader sees which decided the width. `NaN` for a
    /// parameter not released per image, for one whose derivation had fewer
    /// than two images with a positive weight, and for both when nothing was
    /// derived.
    pub spread: ImagePriorWidths,
}

impl<'a> BaCameras<'a> {
    /// Every one of `n_img` images taken by one camera: the single-camera
    /// case.
    pub fn shared(camera: &'a CameraIntrinsics, n_img: usize) -> BaCameras<'a> {
        BaCameras {
            cameras: std::slice::from_ref(camera),
            image_camera: Cow::Owned(vec![0; n_img]),
            releases: None,
            image_adjustments: None,
            rolling_shutter_scanlines: None,
            bspline_trend: Some(SplineTrendOptions::default()),
        }
    }

    /// Image `image`'s intrinsics as the solve reads it: its camera with its
    /// entry of [`Self::image_adjustments`] applied on its camera's entry of
    /// [`Self::rolling_shutter_scanlines`], borrowed where the adjustment is
    /// zero. The cameras are checked first ([`Self::check`]), so the camera
    /// index is in range and the adjustment is one its camera can take.
    pub(crate) fn image_intrinsics(&self, image: usize) -> Cow<'_, CameraIntrinsics> {
        let c = self.image_camera[image] as usize;
        let camera = &self.cameras[c];
        match &self.image_adjustments {
            Some(adjustments) if !adjustments[image].is_zero() => {
                let scanlines = self.rolling_shutter_scanlines.and_then(|s| s[c]);
                Cow::Owned(camera.with_adjustment(&adjustments[image], scanlines))
            }
            _ => Cow::Borrowed(camera),
        }
    }

    /// `Err` on a camera list or column that does not describe `n_img` images,
    /// on a camera whose rolling shutter the projection cannot apply, on an
    /// image adjustment its camera cannot take, and on a camera that releases
    /// its images' rolling-shutter rates under `opt_image_rolling_shutter`
    /// with no scanlines setting to read them on, and on a trend support
    /// weight that is not positive and finite.
    fn check(&self, n_img: usize, opt_image_rolling_shutter: bool) -> Result<(), BaInputError> {
        if self.cameras.is_empty() {
            return Err(BaInputError::NoCamera);
        }
        if let Some(trend) = self.bspline_trend {
            if !(trend.support_weight.is_finite() && trend.support_weight > 0.0) {
                return Err(BaInputError::SplineTrendWeight {
                    support_weight: trend.support_weight,
                });
            }
        }
        let n_cam = self.cameras.len();
        check_length("image_camera", self.image_camera.len(), "quats", n_img)?;
        if let Some((image, &camera)) = self
            .image_camera
            .iter()
            .enumerate()
            .find(|(_, &j)| j as usize >= n_cam)
        {
            return Err(BaInputError::CameraIndexOutOfRange {
                image,
                camera,
                num_cameras: n_cam,
            });
        }
        if let Some(releases) = self.releases {
            check_length("releases", releases.len(), "cameras", n_cam)?;
        }
        if let Some(adjustments) = &self.image_adjustments {
            check_length("image_adjustments", adjustments.len(), "quats", n_img)?;
        }
        if let Some(scanlines) = self.rolling_shutter_scanlines {
            check_length(
                "rolling_shutter_scanlines",
                scanlines.len(),
                "cameras",
                n_cam,
            )?;
        }
        // An adjustment its camera cannot take is a caller error too, caught
        // here with the reason rather than deep in a round's projection.
        for (c, camera) in self.cameras.iter().enumerate() {
            camera
                .check_rolling_shutter()
                .map_err(|reason| BaInputError::Camera { camera: c, reason })?;
        }
        if let Some(adjustments) = &self.image_adjustments {
            for (i, (a, &j)) in adjustments.iter().zip(self.image_camera.iter()).enumerate() {
                let scanlines = self.rolling_shutter_scanlines.and_then(|s| s[j as usize]);
                self.cameras[j as usize]
                    .check_adjustment(a, scanlines)
                    .map_err(|reason| BaInputError::ImageAdjustment { image: i, reason })?;
            }
        }
        // The release `Lens::new` makes of the rates, decided the same way.
        for (j, camera) in self.cameras.iter().enumerate() {
            let release = self.releases.map_or(CameraRelease::ALL, |r| r[j]);
            let scanlines = self.rolling_shutter_scanlines.and_then(|s| s[j]);
            if opt_image_rolling_shutter
                && release.image_rolling_shutter
                && image_rolling_shutter_is_releasable(&camera.model)
                && scanlines.is_none()
            {
                return Err(BaInputError::RollingShutterWithoutScanlines { camera: j });
            }
        }
        Ok(())
    }
}

/// Result of [`bundle_adjust_solve`]. Poses and points are refined in place; this
/// carries what has no in-place home.
#[derive(Clone, Debug)]
pub struct BundleAdjustment {
    /// The cameras after the solve, one per input camera and in its order: each
    /// the input camera with its released parameters replaced by the solved
    /// ones (the focal under `opt_f`, `k1` under `opt_k1`, the spline under
    /// `opt_bspline`, where its model admits the release, and the principal
    /// point under `opt_pp`), and equal to the input camera otherwise.
    pub cameras: Vec<CameraIntrinsics>,
    /// Unweighted reprojection residual norm of every supplied observation at
    /// the final state; `+∞` where the point is non-finite, behind the
    /// camera, or outside the model domain. All-`∞` signals the degenerate
    /// exit (fewer than `min_obs` observations, finite and direction alike,
    /// were left to solve over).
    pub residual_norms: Vec<f64>,
    /// The representation each point ended with, one entry per point: `true`
    /// where the returned row is a world-frame direction and `false` where it
    /// is a position. A free point's entry is the caller's input mask unless
    /// [`FreePointPolicy::cross`] solved it in inverse depth, a held point's is
    /// its input value, and a ranged point's is whether its distance is
    /// infinite.
    pub point_at_infinity: Vec<bool>,
    /// The end-of-solve storage decision under [`FreePointPolicy::cross`];
    /// `None` with the crossing off, and when the solve exited degenerate.
    pub free_point_decision: Option<FreePointDecision>,
    /// Every image's intrinsic adjustment after the solve, one per image: the
    /// solved adjustment, re-centred on its camera's mean, for an image of a
    /// camera with a per-image release, and the input's otherwise (zero where
    /// [`BaCameras::image_adjustments`] is `None`).
    pub image_adjustments: Vec<IntrinsicAdjustment>,
    /// One entry per camera: the prior its per-image release ran under, or
    /// `None` for a camera with no per-image release.
    pub image_priors: Vec<Option<ImagePrior>>,
    /// The components of the released adjustments that ended at their bounds,
    /// to within a thousandth of the bound, in image order and the order of the
    /// parameters: over the images with an observation in `obs_img`, given to
    /// the solve or not. Read at the end of the last round that solved the
    /// image, before that round's re-centring, which leaves such an adjustment
    /// as far from its bound as the camera's mean moved. An image no round
    /// solved is read as the solve started it, moved into its interval.
    pub images_at_bound: Vec<ImageAtBound>,
    /// One entry per camera: the radial correction `[e_0, e_1]` the solve
    /// moved from its images into its spline, summed over the rounds. Zero for
    /// a camera that releases no radial correction per image, or whose spline
    /// is empty. An image of the camera that was not in the solve keeps its
    /// spline by taking this off its own correction.
    pub moved_radial_bspline: Vec<[f64; 2]>,
    /// What the final round ended with, for comparing two solves of one
    /// problem; `None` when no round ran or the solve exited degenerate.
    pub final_round: Option<FinalRound>,
    /// What each round that ran its solve kept and measured, its cost and how
    /// it ended, in order: one round, or two where the per-image prior is
    /// derived, so a degenerate exit or a cancellation between the two leaves
    /// one. A round that settled at a step guard is told
    /// apart here from one that ran out of iterations.
    pub rounds: Vec<RoundReport>,
}

/// The final round of a solve as the cost its damping ladder compares: the
/// observations it kept, their residuals at the state the solve returned, the
/// round's loss scale, and the cost of its prior and its spline penalty. The
/// reconstruction-level adjustment reads it to compare the solves with rows and
/// with columns over the observations both kept.
#[derive(Clone, Debug, PartialEq)]
pub struct FinalRound {
    /// The observations the round solved over, as indexes into the
    /// observation arrays, in increasing order.
    pub kept: Vec<usize>,
    /// Each kept observation's residual `(u − u_obs, v − v_obs)` in pixels at
    /// the state the solve returned, `None` where it does not project.
    pub residuals: Vec<Option<[f64; 2]>>,
    /// The round's loss scale, px.
    pub loss_scale: f64,
    /// The per-image prior's cost at the state the round ended at, the mean
    /// holds' with it, in units of the noise level `σ_n²` it was weighed at:
    /// `Σ (x − x̄)²/σ² + Σ (x̄ − x̄₀)²/σ_h²`. Zero without a per-image release.
    pub prior: f64,
    /// The released splines' second-difference penalty at the state the round
    /// ended at, before the round moved its mean radial correction into the
    /// spline, px².
    pub spline_penalty: f64,
}

/// Soft-L1 robust cost of a squared-residual-over-scale² argument:
/// `ρ(z) = 2·(√(1 + z) − 1)`, applied per residual COMPONENT (matching
/// scipy's element-wise `loss="soft_l1"` that this kernel replaces).
#[inline]
pub(crate) fn rho(z: f64) -> f64 {
    2.0 * ((1.0 + z).sqrt() - 1.0)
}

/// Second-order (Triggs-style) robust scaling of one residual component,
/// exactly scipy's `scale_for_robust_loss_function`: with `z = (r/s)²`,
/// scale the Jacobian row by `√(ρ' + 2·ρ''·z)` and the residual by
/// `ρ'/√(ρ' + 2·ρ''·z)`. For soft-L1 the curvature term collapses to
/// `ρ' + 2ρ''z = (1 + z)^(−3/2)`, so the row scale is `(1 + z)^(−¾)` and the
/// residual scale `(1 + z)^(+¼)`; the resulting `Jᵀr` equals the true robust
/// gradient `ρ'·Jᵀr` while `JᵀJ` carries the corrected curvature.
#[inline]
fn robust_scales(z: f64) -> (f64, f64) {
    let js = (1.0 + z).powf(-0.75);
    let rs = (1.0 + z).powf(0.25);
    (js, rs)
}

/// Linearization of one observation: weighted residual, the weighted
/// camera-side (2×`CAM_COLS`) and point-side (2×3) Jacobian blocks, and the
/// reduced-camera-system column index of each camera-block column.
struct ObsBlocks<const CAM_COLS: usize> {
    res: Vector2<f64>,
    cam_j: SMatrix<f64, 2, CAM_COLS>,
    pt_j: SMatrix<f64, 2, 3>,
    /// Reduced-system column of each `cam_j` column, per observation:
    /// `[f, k1, (active spline coefficients,) cx, cy, δθ×3, δt×3]`, the lens
    /// columns in the block of the camera that took the observation's image. A
    /// spline
    /// slot that carries no coefficient (an active basis function of the
    /// gauge-anchored pair, full index < 2, or any spline slot of a camera
    /// whose spline is not released) points at that camera's [`K1_SLOT`]. Its
    /// column is exactly zero, so it adds exact zeros there whether or not that
    /// slot is released.
    idx: [usize; CAM_COLS],
    /// The reference-camera columns of a ranged point's observation: the
    /// reduced-system column and its `∂(u, v)/∂parameter`, one entry per DOF of
    /// every reference camera the round is solving. Empty for every observation
    /// of a free or held point, and for a ranged point whose reference cameras
    /// no kept observation touches. A column here may share its reduced-system
    /// slot with one of [`Self::idx`] -- the observing camera can be its own
    /// reference -- and the two then simply add.
    ref_cols: Vec<(usize, Vector2<f64>)>,
}

/// Width of one observation's camera-side Jacobian block in the base
/// instantiation: its camera's two lens scalars (`f`, `k1`) plus the image's
/// six pose DOFs. Both scalar slots are always present — pinned in the
/// reduced system when unreleased — so the indexing is uniform.
const BASE_CAM_COLS: usize = 2 + 6;

/// Width when any camera's spline is released: the two scalar slots, the
/// [`BSPLINE_SUPPORT`] basis functions active at the observation's incidence
/// angle (cubic local support — the only nonzero columns of `∂(u, v)/∂c` for
/// that observation), and the six pose DOFs.
const BSPLINE_CAM_COLS: usize = 2 + BSPLINE_SUPPORT + 6;

/// [`BASE_CAM_COLS`] with the principal point's two columns (`cx`, `cy`)
/// before the pose DOFs: the width when any camera releases its principal
/// point and none its spline.
const BASE_PP_CAM_COLS: usize = BASE_CAM_COLS + 2;

/// [`BSPLINE_CAM_COLS`] with the principal point's two columns before the pose
/// DOFs: the width when some camera releases its spline and some its principal
/// point.
const BSPLINE_PP_CAM_COLS: usize = BSPLINE_CAM_COLS + 2;

/// An image's pose columns: `δθ×3`, `δt×3`.
const POSE_COLS: usize = 6;

/// An image's intrinsic-adjustment columns, after its pose: the log focal scale
/// `t = ln(1 + s)`, then the principal-point offset `a_x`, `a_y`, each in the
/// image's own block of the reduced system.
const IMG_ADJ_COLS: usize = 3;

/// The log focal scale's slot, relative to the start of an image's block in the
/// reduced system; `a_x` and `a_y` follow it.
const IMG_S_SLOT: usize = POSE_COLS;

/// An image's correction columns, after its three adjustment columns, in the
/// instantiations that carry them: the radial correction `e_0`, `e_1`, then the
/// rolling-shutter rates `ωx`, `ωy`, `ωz`.
const IMG_CORR_COLS: usize = 5;

/// The radial correction's first slot, relative to the start of an image's
/// block in the reduced system; `e_1` follows it.
const IMG_E_SLOT: usize = IMG_S_SLOT + IMG_ADJ_COLS;

/// The rolling-shutter rates' first slot, relative to the start of an image's
/// block in the reduced system; `ωy` and `ωz` follow it.
const IMG_RS_SLOT: usize = IMG_E_SLOT + 2;

/// How many of an image's slots a per-image release can move, after its pose:
/// the log focal scale, `a_x`, `a_y`, `e_0`, `e_1`, `ωx`, `ωy`, `ωz`. The
/// per-image prior, its widths' derivation and the solve's report index them
/// in this order, `k = 0..IMG_PARAMS`, at slot `IMG_S_SLOT + k`.
const IMG_PARAMS: usize = IMG_ADJ_COLS + IMG_CORR_COLS;

/// One image's inverse data-only block over its adjustment slots, in the order
/// of [`IMG_PARAMS`].
type ImageParamsMatrix = SMatrix<f64, IMG_PARAMS, IMG_PARAMS>;

/// The width of the stiff prior that holds the mean of each camera's radial
/// corrections and rolling-shutter rates, per component, at its value at the
/// start of the round: `σ_n²·(x̄ − x̄₀)²/MEAN_HOLD_WIDTH²` in the units of the
/// data's `Σ r²`, in each field's own unit. See "The mean hold" in
/// `specs/core/geometry/bundle-adjustment.md` for why this value.
const MEAN_HOLD_WIDTH: f64 = 1e-6;

/// The largest distance from the identity the rolling-shutter step may have at
/// an image's corners for a candidate step to be accepted
/// (`CameraIntrinsics::rolling_shutter_contraction`): far from any measured
/// value, about `10⁻³`, and well inside the unprojection's fixed-point
/// iteration, which converges while it is under one.
const ROLLING_SHUTTER_CONTRACTION_LIMIT: f64 = 0.5;

/// [`BASE_PP_CAM_COLS`] with the image's three adjustment columns after the
/// pose: the width when some camera releases a per-image parameter and none its
/// spline. A per-image release always carries the shared principal point's
/// columns as well, so that the per-image widths are two instantiations rather
/// than four.
const BASE_IMG_CAM_COLS: usize = BASE_PP_CAM_COLS + IMG_ADJ_COLS;

/// [`BSPLINE_PP_CAM_COLS`] with the image's three adjustment columns after the
/// pose: the width when some camera releases a per-image parameter and some its
/// spline.
const BSPLINE_IMG_CAM_COLS: usize = BSPLINE_PP_CAM_COLS + IMG_ADJ_COLS;

/// [`BASE_IMG_CAM_COLS`] with the image's five correction columns after its
/// adjustment columns: the width when some camera releases a radial correction
/// or rolling-shutter rates per image and none its spline. The image's block in
/// the reduced system is then fourteen wide.
const BASE_CORR_CAM_COLS: usize = BASE_IMG_CAM_COLS + IMG_CORR_COLS;

/// [`BSPLINE_IMG_CAM_COLS`] with the image's five correction columns: the width
/// when some camera releases a per-image correction and some its spline.
const BSPLINE_CORR_CAM_COLS: usize = BSPLINE_IMG_CAM_COLS + IMG_CORR_COLS;

// The eight widths name eight instantiations, and `carries_pp_cols`,
// `carries_image_cols` and `carries_correction_cols` tell them apart by width
// alone.
const _: () = assert!(
    BASE_CORR_CAM_COLS != BASE_CAM_COLS
        && BASE_CORR_CAM_COLS != BSPLINE_CAM_COLS
        && BASE_CORR_CAM_COLS != BASE_PP_CAM_COLS
        && BASE_CORR_CAM_COLS != BSPLINE_PP_CAM_COLS
        && BASE_CORR_CAM_COLS != BASE_IMG_CAM_COLS
        && BASE_CORR_CAM_COLS != BSPLINE_IMG_CAM_COLS
        && BSPLINE_CORR_CAM_COLS != BASE_CAM_COLS
        && BSPLINE_CORR_CAM_COLS != BSPLINE_CAM_COLS
        && BSPLINE_CORR_CAM_COLS != BASE_PP_CAM_COLS
        && BSPLINE_CORR_CAM_COLS != BSPLINE_PP_CAM_COLS
        && BSPLINE_CORR_CAM_COLS != BASE_IMG_CAM_COLS
        && BSPLINE_CORR_CAM_COLS != BSPLINE_IMG_CAM_COLS
        && BSPLINE_CORR_CAM_COLS != BASE_CORR_CAM_COLS
);
const _: () = assert!(
    BASE_CAM_COLS != BASE_PP_CAM_COLS
        && BASE_CAM_COLS != BSPLINE_CAM_COLS
        && BASE_PP_CAM_COLS != BSPLINE_CAM_COLS
        && BSPLINE_CAM_COLS != BSPLINE_PP_CAM_COLS
        && BASE_IMG_CAM_COLS != BASE_CAM_COLS
        && BASE_IMG_CAM_COLS != BSPLINE_CAM_COLS
        && BASE_IMG_CAM_COLS != BASE_PP_CAM_COLS
        && BASE_IMG_CAM_COLS != BSPLINE_PP_CAM_COLS
        && BSPLINE_IMG_CAM_COLS != BASE_CAM_COLS
        && BSPLINE_IMG_CAM_COLS != BSPLINE_CAM_COLS
        && BSPLINE_IMG_CAM_COLS != BASE_PP_CAM_COLS
        && BSPLINE_IMG_CAM_COLS != BSPLINE_PP_CAM_COLS
        && BSPLINE_IMG_CAM_COLS != BASE_IMG_CAM_COLS
);

/// Whether an observation block `cam_cols` wide carries each image's three
/// adjustment columns. Only the solves that release a per-image parameter pay
/// for them, as only those that release a principal point pay for its two.
#[inline]
const fn carries_image_cols(cam_cols: usize) -> bool {
    cam_cols == BASE_IMG_CAM_COLS
        || cam_cols == BSPLINE_IMG_CAM_COLS
        || carries_correction_cols(cam_cols)
}

/// Whether an observation block `cam_cols` wide carries each image's five
/// correction columns, after its three adjustment columns. Only the solves that
/// release a radial correction or rolling-shutter rates per image pay for them.
#[inline]
const fn carries_correction_cols(cam_cols: usize) -> bool {
    cam_cols == BASE_CORR_CAM_COLS || cam_cols == BSPLINE_CORR_CAM_COLS
}

/// Whether an observation block `cam_cols` wide carries the principal point's
/// two columns. Only the solves that release a principal point, shared or per
/// image, pay for them: a wider block costs every observation pair of every
/// point in the Schur elimination, which grows with the square of the width.
#[inline]
const fn carries_pp_cols(cam_cols: usize) -> bool {
    cam_cols == BASE_PP_CAM_COLS || cam_cols == BSPLINE_PP_CAM_COLS || carries_image_cols(cam_cols)
}

/// The width of an image's block in the reduced system for observation blocks
/// `cam_cols` wide: its six pose slots, its three adjustment slots in the
/// instantiations that carry them, and its five correction slots in those that
/// carry them.
#[inline]
const fn image_block_cols(cam_cols: usize) -> usize {
    if carries_correction_cols(cam_cols) {
        POSE_COLS + IMG_PARAMS
    } else if carries_image_cols(cam_cols) {
        POSE_COLS + IMG_ADJ_COLS
    } else {
        POSE_COLS
    }
}

/// A camera's focal slot, relative to the start of its lens block.
const F_SLOT: usize = 0;
/// A camera's radial-coefficient slot, relative to the start of its lens block.
const K1_SLOT: usize = 1;
/// A camera's first spline-coefficient slot, relative to the start of its lens
/// block (coefficient `i` lives at `BSPLINE_SLOT0 + i`; the principal point's
/// two slots follow the whole coefficient vector, at [`pp_slot`]).
const BSPLINE_SLOT0: usize = 2;

/// A camera's `cx` slot, relative to the start of its lens block, for a block
/// carrying `n_coeffs` spline coefficient slots (zero where its spline is not
/// released); `cy` is the slot after it, and the next camera's block, or the
/// pose blocks after the last camera, follow `cy`. After the spline rather
/// than before it, so that [`F_SLOT`], [`K1_SLOT`] and [`BSPLINE_SLOT0`] keep
/// the values they had before the principal point had slots.
#[inline]
const fn pp_slot(n_coeffs: usize) -> usize {
    BSPLINE_SLOT0 + n_coeffs
}

/// Width of a camera's lens block in the reduced system: `f`, `k1`, its
/// `n_coeffs` spline coefficient slots, `cx` and `cy`.
#[inline]
const fn lens_block_width(n_coeffs: usize) -> usize {
    pp_slot(n_coeffs) + 2
}

/// Whether a candidate log focal scale `t = ln(1 + s)` is one a lens can have:
/// finite, with the image's focal `f·(1 + s)` finite and above `1e-6`, the
/// counterpart of the shared focal's guard. The focal is read through the
/// stored scale `s = exp(t) − 1`, as the projection reads it, so `1 + s > 0`
/// follows.
fn image_focal_step_admissible(f: f64, t: f64) -> bool {
    let f_image = f * (1.0 + t.exp_m1());
    t.is_finite() && f_image.is_finite() && f_image > 1e-6
}

/// The log focal scale `t = ln(1 + s)` of a stored focal scale `s`, the
/// parameter the per-image focal release solves, holds and re-centres.
#[inline]
fn log_focal_scale(s: f64) -> f64 {
    s.ln_1p()
}

/// Whether a candidate principal point is one a lens can have: finite, and on
/// the sensor (`cx` in `[0, width]`, `cy` in `[0, height]`). The guard on a
/// principal-point step, the counterpart of the focal's `f > 0`: no physical
/// lens has its optical axis off the sensor, and a solve that tries to put it
/// there is following a degenerate direction rather than the data.
fn pp_step_admissible(cx: f64, cy: f64, width: u32, height: u32) -> bool {
    cx.is_finite()
        && cy.is_finite()
        && (0.0..=f64::from(width)).contains(&cx)
        && (0.0..=f64::from(height)).contains(&cy)
}

/// `∂(u, v)/∂k1` at a camera-frame point, for the one model `opt_k1` admits.
///
/// `SIMPLE_RADIAL_FISHEYE` projects a ray through `x_d = θ_d·ûx` with
/// `θ_d = θ·(1 + k1·θ²)`, so `∂x_d/∂k1 = θ³·ûx` and the pixel column is
/// `f·θ³·(ûx, ûy)` — exact at every incidence angle, the periphery past 90°
/// included, since `θ` comes from the ray rather than from a pixel radius.
/// `(ûx, ûy)` is the unit image direction in the OPTICAL frame
/// (`S = diag(1, −1, −1)` off canonical), which is where the `v` axis picks
/// up its sign.
///
/// On the optical axis the column is exactly zero: `θ³·û → 0` as `θ → 0`
/// whatever the (undefined) direction is.
///
/// A direction (point at infinity) takes this column unchanged — it projects
/// through the very same map, at `R·d` instead of `R·X + t`.
#[inline]
fn k1_column(f: f64, p_cam: Vector3<f64>) -> (f64, f64) {
    // Canonical → optical frame: (rx, ry, rz) = S·p_cam.
    let (rx, ry, rz) = (p_cam.x, -p_cam.y, -p_cam.z);
    let rho = rx.hypot(ry);
    if rho == 0.0 {
        return (0.0, 0.0);
    }
    let theta = rho.atan2(rz);
    // f·θ³·û with û = (rx, ry)/ρ.
    let s = f * theta * theta * theta / rho;
    (s * rx, s * ry)
}

/// Whether `θ_d = θ·(1 + k1·θ²)` is strictly increasing over the field the
/// solve actually images — the plausibility guard on a `k1` step, the
/// counterpart of the focal's `f > 0`.
///
/// `dθ_d/dθ = 1 + 3·k1·θ²` is positive everywhere for `k1 ≥ 0`. For `k1 < 0`
/// it vanishes at `θ_fold = 1/√(−3·k1)`, past which the map folds back: two
/// incidence angles share a pixel radius, `pixel_to_ray` picks the wrong
/// branch, and the projection stops being invertible. Since
/// `k1·θ_fold² = −1/3`, the outermost pixel radius still on the rising branch
/// is `f·θ_d(θ_fold) = (2/3)·f·θ_fold`, so the step is admissible exactly
/// when the field's outer edge sits inside that — or when the fold is past
/// `θ = π` and therefore past every physical ray.
///
/// `field_r` is the largest observed pixel radius from the principal point,
/// measured over the kept observations: the model's imaged field as the data
/// reports it, not a fixed constant.
fn k1_step_admissible(f: f64, k1: f64, field_r: f64) -> bool {
    if !k1.is_finite() {
        return false;
    }
    if k1 >= 0.0 {
        return true;
    }
    let theta_fold = 1.0 / (-3.0 * k1).sqrt();
    if theta_fold >= std::f64::consts::PI {
        return true;
    }
    (2.0 / 3.0) * f * theta_fold > field_r
}

/// The active `∂(u, v)/∂cᵢ` columns at a camera-frame point, for the two
/// models `opt_bspline` admits.
///
/// Both project a ray through `x_d = d_d·ûx` with `d_d = d + Σ cᵢ·Bᵢ(d)` over
/// the model's radial coordinate `d` (`radial`): the incidence angle `θ` for
/// `SFMTOOL_FISHEYE`, the normalized image-plane radius `ρ = ρ_xy/rz` for
/// `SFMTOOL_PINHOLE`. So `∂x_d/∂cᵢ = Bᵢ(d)·ûx` and the pixel column is
/// `f·Bᵢ(d)·(ûx, ûy)` — exact everywhere in the field, since `d` comes from
/// the ray rather than from a pixel radius (the same property as
/// [`k1_column`], with `Bᵢ(d)` in place of `θ³`), the fisheye's periphery past
/// 90° included. Past `d_max` the correction continues along its end tangent,
/// `δ(d) = δ(d_max) + δ'(d_max)·(d − d_max)`, so the exact coefficient
/// derivative there is `Bᵢ(d_max) + B'ᵢ(d_max)·(d − d_max)`; the clamped
/// `basis_at` returns both terms, and the column carries that tail exactly
/// rather than approximating it by the endpoint basis alone.
/// `(ûx, ûy)` is the unit image direction in the OPTICAL frame
/// (`S = diag(1, −1, −1)` off canonical), like the `k1` column.
///
/// Returns the full-basis index of the first active function and its
/// [`BSPLINE_SUPPORT`] columns in basis order; entries whose full index is
/// below 2 are the gauge-anchored pair — no coefficient, and the caller must
/// not scatter them. On the optical axis every column is exactly zero (the
/// coefficient-bearing basis functions all vanish at `d = 0` by the
/// center-anchored gauge, whatever the undefined `û` is).
///
/// A direction (point at infinity) takes these columns unchanged — it
/// projects through the very same map, at `R·d` instead of `R·X + t`.
fn bspline_columns(
    f: f64,
    n_coeffs: usize,
    d_max: f64,
    radial: SplineRadial,
    p_cam: Vector3<f64>,
) -> (usize, [[f64; 2]; BSPLINE_SUPPORT]) {
    // Canonical → optical frame: (rx, ry, rz) = S·p_cam.
    let (rx, ry, rz) = (p_cam.x, -p_cam.y, -p_cam.z);
    let rho = rx.hypot(ry);
    if rho == 0.0 {
        return (0, [[0.0; 2]; BSPLINE_SUPPORT]);
    }
    // The caller only reaches this for an observation the model projected, so
    // the pinhole quotient is taken on a strictly positive `rz`.
    let d = match radial {
        SplineRadial::IncidenceAngle => rho.atan2(rz),
        SplineRadial::ImagePlaneRadius => rho / rz,
    };
    let (first, values, derivs) = basis_at(n_coeffs, d_max, d);
    // Zero inside the domain; the tail's lever arm past it. `basis_at` clamped,
    // so `values`/`derivs` are the endpoint basis and its slope there.
    let over = (d - d_max).max(0.0);
    let (ux, uy) = (rx / rho, ry / rho);
    let mut cols = [[0.0; 2]; BSPLINE_SUPPORT];
    for ((col, &b), &bp) in cols.iter_mut().zip(&values).zip(&derivs) {
        // f·(Bᵢ(d) + B'ᵢ(d)·over)·û.
        let s = f * (b + bp * over);
        *col = [s * ux, s * uy];
    }
    (first, cols)
}

/// Whether candidate coefficients keep `d_d = d + δ(d)` strictly increasing
/// over the spline's whole domain `[0, d_max]` and its linear continuation past
/// it — the plausibility guard on a spline step, the counterpart of
/// [`k1_step_admissible`]. The check is
/// arithmetic on the coefficients and the domain end, so it reads the same for
/// either radial coordinate.
///
/// The whole domain rather than just the imaged field, because monotonicity
/// is the model's construction invariant: it is what gives the Newton solve
/// behind `pixel_to_ray` a guaranteed bracket, and the accepted spline is
/// persisted into a camera whose inverse must stay well-defined everywhere.
/// Beyond `d_max` the map continues with the constant slope `1 + δ'(d_max)`,
/// which `bspline_is_monotone` decides along with the domain. Past the data the
/// coefficients move as the spline penalty continues them, and a continuation
/// that would fold there is a step this guard holds.
fn bspline_step_admissible(bspline: &[f64], d_max: f64) -> bool {
    bspline.iter().all(|c| c.is_finite()) && bspline_is_monotone(bspline, d_max, d_max)
}

/// The pixel radius an `SFMTOOL_FISHEYE` camera of focal `f` and spline
/// `bspline` on `[0, d_max]` maps the antipode `θ = π` to: `f·(π + δ(π))`, the
/// farthest any ray reaches from the principal point.
fn spline_reach(f: f64, bspline: &[f64], d_max: f64) -> f64 {
    f * (std::f64::consts::PI + bspline_delta_and_deriv(bspline, d_max, std::f64::consts::PI).0)
}

/// The reach half of the spline step guard under [`SplineTrendOptions`]: a
/// candidate `SFMTOOL_FISHEYE` map of focal `f` and spline `bspline` is
/// admissible when its reach ([`spline_reach`]) is at least `target`, the
/// round's [`reach_target`], or at least `current`, the reach of the map the
/// step starts from, so a map that does not yet reach the target may still
/// move as long as it does not retreat.
fn reach_admissible(f: f64, bspline: &[f64], d_max: f64, target: f64, current: f64) -> bool {
    let reach = spline_reach(f, bspline, d_max);
    reach >= target || reach >= current
}

/// The distance in pixels from the principal point `pp` to `camera`'s
/// farthest image corner.
fn corner_radius(camera: &CameraIntrinsics, pp: [f64; 2]) -> f64 {
    let (w, h) = (f64::from(camera.width), f64::from(camera.height));
    let dx = pp[0].max(w - pp[0]);
    let dy = pp[1].max(h - pp[1]);
    dx.hypot(dy)
}

/// How far past its farthest observation a camera's map is asked to reach:
/// a fraction of that observation's radius.
const REACH_MARGIN: f64 = 0.05;

/// The pixel radius each camera's map is asked to reach by `θ = π` in a
/// round: its farthest supplied observation's distance from the principal
/// point, widened by [`REACH_MARGIN`] and capped at the farthest image corner.
/// Zero for a camera with no observation.
fn reach_target(
    lenses: &[Lens<'_>],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    image_camera: &[u32],
) -> Vec<f64> {
    let mut farthest = vec![0.0f64; lenses.len()];
    for (p, &i) in uv.iter().zip(obs_img) {
        let j = image_camera[i as usize] as usize;
        let pp = lenses[j].pp;
        let r = (p[0] - pp[0]).hypot(p[1] - pp[1]);
        if r.is_finite() {
            farthest[j] = farthest[j].max(r);
        }
    }
    farthest
        .iter()
        .zip(lenses)
        .map(|(&r, lens)| (r * (1.0 + REACH_MARGIN)).min(corner_radius(lens.base, lens.pp)))
        .collect()
}

/// The spline an image with radial correction `e` reads at its camera's
/// coefficients `c`: `c + K·e`, as `CameraIntrinsics::with_adjustment` builds
/// it. `c` has at least two coefficients (the spline release requires it).
fn image_spline(c: &[f64], e: [f64; 2]) -> Vec<f64> {
    radial_bspline_insertion(c.len())
        .iter()
        .zip(c)
        .map(|(k, c)| c + k[0] * e[0] + k[1] * e[1])
        .collect()
}

/// The residual norm of every supplied observation at the state handed in,
/// read as [`bundle_adjust_solve`] reads the residuals at the start of a solve
/// with nothing released: each through the camera of its own image with that
/// image's adjustment applied, a direction row normalized, and a ranged
/// point's representation taken from its distance. `+∞` where the point is not
/// finite or the observation does not project. Moves nothing.
///
/// The reconstruction-level adjustment measures its "before" residuals with
/// it, so they come from the same projection its "after" ones do.
///
/// # Errors
///
/// The [`BaInputError`] [`bundle_adjust_solve`] returns for the same arrays.
#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_norms_at(
    cameras: &BaCameras<'_>,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    constraints: Option<&PointConstraints>,
) -> Result<Vec<f64>, BaInputError> {
    let (_, is_dir) = check_inputs(
        cameras,
        quats.len(),
        trans.len(),
        points.len(),
        uv,
        obs_img,
        obs_pt,
        point_at_infinity,
        constraints,
        None,
        false,
    )?;
    // The state as a solve's first round reads it: its direction rows
    // normalized, and each camera as a lens with nothing released hands it on.
    let points: Vec<[f64; 3]> = points
        .iter()
        .zip(&is_dir)
        .map(|(&row, &dir)| if dir { normalized_dir(row) } else { row })
        .collect();
    let scanlines = cameras.rolling_shutter_scanlines.unwrap_or_default();
    let cams: Vec<CameraIntrinsics> = cameras
        .cameras
        .iter()
        .enumerate()
        .map(|(j, c)| {
            Lens::new(
                c,
                scanlines.get(j).copied().flatten(),
                false,
                false,
                false,
                false,
                false,
                false,
                false,
                false,
            )
            .camera()
        })
        .collect();
    // With nothing released, all-zero adjustments are none at all.
    let adjustments: Vec<IntrinsicAdjustment> = match cameras.image_adjustments.as_deref() {
        Some(a) if a.iter().any(|a| !a.is_zero()) => a.to_vec(),
        _ => Vec::new(),
    };
    let intrinsics = ImageIntrinsicsList::new(
        &cams,
        cameras.image_camera.as_ref(),
        &adjustments,
        scanlines,
    );
    let (norms, _) = residual_norms_depths(
        &intrinsics.intrinsics,
        &intrinsics.image_entry,
        quats,
        trans,
        &points,
        &is_dir,
        uv,
        obs_img,
        obs_pt,
    );
    Ok(norms
        .into_iter()
        .map(|r| {
            if r >= INVALID_RESIDUAL {
                f64::INFINITY
            } else {
                r
            }
        })
        .collect())
}

/// The checks [`bundle_adjust_solve`] and [`residual_norms_at`] make on what
/// they share, before anything moves: every length and index, the cameras and the
/// constraints. Returns the constraints as a round reads them and the
/// representation each point starts the solve in: the caller's mask, with a
/// ranged point's taken from its distance.
#[allow(clippy::too_many_arguments)]
fn check_inputs(
    cameras: &BaCameras<'_>,
    n_img: usize,
    n_trans: usize,
    n_pt: usize,
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    constraints: Option<&PointConstraints>,
    protected: Option<&[bool]>,
    opt_image_rolling_shutter: bool,
) -> Result<(Constraints, Vec<bool>), BaInputError> {
    let n_obs = obs_img.len();
    cameras.check(n_img, opt_image_rolling_shutter)?;
    check_length("trans", n_trans, "quats", n_img)?;
    check_length("obs_pt", obs_pt.len(), "obs_img", n_obs)?;
    check_length("uv", uv.len(), "obs_img", n_obs)?;
    if let Some(mask) = protected {
        check_length("protected", mask.len(), "obs_img", n_obs)?;
    }
    if let Some(mask) = point_at_infinity {
        check_length("point_at_infinity", mask.len(), "points", n_pt)?;
    }
    check_observation_indexes(obs_img, n_img, obs_pt, n_pt)?;
    let cons = Constraints::resolve(constraints, n_pt, n_img)?;
    // No mask is an all-`false` mask. A round reduces exactly to a
    // finite-only solve when nothing is marked: every direction-specific
    // branch in it is guarded by the per-point flag.
    let no_directions: Vec<bool>;
    let is_dir: &[bool] = match point_at_infinity {
        Some(mask) => mask,
        None => {
            no_directions = vec![false; n_pt];
            &no_directions
        }
    };
    // A ranged point's representation is its distance's: finite where the
    // distance is, a direction at `r = ∞`, whatever the caller's mask says.
    let mut is_dir_state: Vec<bool> = is_dir.to_vec();
    for (p, dir) in is_dir_state.iter_mut().enumerate() {
        if cons.constraint[p] == PointConstraint::Ranged {
            *dir = !cons.distance[p].is_finite();
        }
    }
    Ok((cons, is_dir_state))
}

// ── Points at infinity ──────────────────────────────────────────────────────
//
// The solve below handles per-point direction masks
// (`specs/core/geometry/bundle-adjustment.md`, "Points at infinity"). A marked row of
// `points` is a world-frame direction `d` projecting as
// `uv_pred = ray_to_pixel(R·d)` — no translation dependence — parameterized
// by a 2-DOF tangent-plane perturbation `d ← normalize(d + B(d)·δ)`. With no
// row marked, every direction branch is skipped and what remains is the
// finite-only solve.

/// The caller's [`PointConstraints`] as a round reads them: one entry
/// per point, validated once at the entry point, with a ranged point's
/// reference flattened to the image indices whose centres are averaged.
struct Constraints {
    constraint: Vec<PointConstraint>,
    /// A ranged point's distance from its reference; `NaN` for every other
    /// point.
    distance: Vec<f64>,
    /// A ranged point's reference images, deduplicated in the caller's order.
    /// Empty for every other point and at `r = ∞`, which needs no reference.
    refs: Vec<Vec<usize>>,
    any_ranged: bool,
    any_held: bool,
}

impl Constraints {
    /// Every point free: what an absent [`PointConstraints`] means, and the
    /// state every branch below is inert under.
    fn all_free(n_pt: usize) -> Self {
        Self {
            constraint: vec![PointConstraint::Free; n_pt],
            distance: vec![f64::NAN; n_pt],
            refs: vec![Vec::new(); n_pt],
            any_ranged: false,
            any_held: false,
        }
    }

    /// Validate the caller's constraints against the state arrays and flatten
    /// them. A ranged point needs a strictly positive distance, and a finite
    /// one needs a reference naming images the adjustment holds.
    fn resolve(
        constraints: Option<&PointConstraints>,
        n_pt: usize,
        n_img: usize,
    ) -> Result<Self, BaInputError> {
        let Some(c) = constraints else {
            return Ok(Self::all_free(n_pt));
        };
        check_length("constraints.constraint", c.constraint.len(), "points", n_pt)?;
        let mut out = Self::all_free(n_pt);
        for p in 0..n_pt {
            out.constraint[p] = c.constraint[p];
            match c.constraint[p] {
                PointConstraint::Free => {}
                PointConstraint::Held => out.any_held = true,
                PointConstraint::Ranged => {
                    out.any_ranged = true;
                    check_length("constraints.distance", c.distance.len(), "points", n_pt)?;
                    let r = c.distance[p];
                    if r.is_nan() || r <= 0.0 {
                        return Err(PointConstraintsError::NotADistance {
                            point: p,
                            distance: r,
                        }
                        .into());
                    }
                    out.distance[p] = r;
                    if !r.is_finite() {
                        continue;
                    }
                    check_length("constraints.reference", c.reference.len(), "points", n_pt)?;
                    let reference =
                        c.reference[p]
                            .as_ref()
                            .ok_or(PointConstraintsError::NoReference {
                                point: p,
                                distance: r,
                            })?;
                    let mut images: Vec<usize> = Vec::new();
                    for &k in reference.images() {
                        if k as usize >= n_img {
                            return Err(PointConstraintsError::ReferenceOutOfRange {
                                point: p,
                                image: k,
                                image_count: n_img,
                            }
                            .into());
                        }
                        if !images.contains(&(k as usize)) {
                            images.push(k as usize);
                        }
                    }
                    if images.is_empty() {
                        return Err(PointConstraintsError::EmptyReference { point: p }.into());
                    }
                    out.refs[p] = images;
                }
            }
        }
        Ok(out)
    }

    /// Whether point `p` is held, so that it owns no parameters.
    #[inline]
    fn held(&self, p: usize) -> bool {
        self.any_held && self.constraint[p] == PointConstraint::Held
    }

    /// A ranged point's distance where it is finite: the scale on its tangent
    /// Jacobian block, and the radius its position is rebuilt at.
    #[inline]
    fn finite_distance(&self, p: usize) -> Option<f64> {
        (self.any_ranged
            && self.constraint[p] == PointConstraint::Ranged
            && self.distance[p].is_finite())
        .then(|| self.distance[p])
    }
}

/// A ranged point's reference as one round's solve reads it: the reference
/// cameras the round can move, the constant part of the sum from the ones it
/// cannot, and `1/|K|`.
struct DistanceOrigin {
    /// Compact image indices of the reference cameras the round is solving.
    live: Vec<usize>,
    /// `Σ C_k` over reference cameras no kept observation touches, which the
    /// round holds fixed.
    fixed_sum: Vector3<f64>,
    /// `1/|K|` over the whole reference set, live and fixed alike.
    inv_k: f64,
    /// The distance the direction is carried at.
    distance: f64,
}

/// One image's centre `C = −Rᵀ·t`.
#[inline]
fn camera_centre(q: &UnitQuaternion<f64>, t: &Vector3<f64>) -> Vector3<f64> {
    -(q.inverse() * t)
}

/// `[v]ₓ`, the cross-product matrix.
#[inline]
fn skew(v: Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

/// Normalize a direction row. Zero-norm and non-finite rows come back `NaN`
/// (a `NaN` direction behaves like a `NaN` finite point: invalid until
/// re-estimated).
fn normalized_dir(p: [f64; 3]) -> [f64; 3] {
    let n = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    if n > 0.0 && n.is_finite() {
        [p[0] / n, p[1] / n, p[2] / n]
    } else {
        [f64::NAN; 3]
    }
}

/// Mixed-path residual norms and in-front measures, each observation through
/// the camera of its own image (`cams[image_camera[i]]`). Invalid observations
/// report `INVALID_RESIDUAL` and a non-positive in-front measure.
///
/// **Model-aware in-front measure.** `−z_cam` is the perspective family's
/// notion of "in front": its projection is only defined for `z_cam < 0`, so
/// the sign of `−z` *is* the domain test. A ray-path model (fisheye /
/// equirectangular) images directions all the way out to `θ = π`, where
/// `−z_cam ≤ 0` for every observation past 90° off-axis — a real, in-domain
/// observation of a >180° capture. For those models the in-front measure is
/// the range `‖p_cam‖` instead, which keeps the floor doing the only job it
/// can still do there (reject a point sitting on the camera centre, where the
/// direction is undefined) and leaves the domain test to `ray_to_pixel`.
///
/// Finite observations are checked against the scene-scale floor of
/// [`in_front_floor`] by the caller.
/// A direction observation reports the same measure at `R·d` and is checked
/// against zero: for the perspective family that is `(R·d)_z < 0`, and for a
/// ray-path model, whose range of a unit direction is one, it passes and the
/// direction is in front exactly when `ray_to_pixel(R·d)` is defined, which the
/// residual already reports.
#[allow(clippy::too_many_arguments)]
fn residual_norms_depths(
    cams: &[CameraIntrinsics],
    image_camera: &[u32],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    is_dir: &[bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
) -> (Vec<f64>, Vec<f64>) {
    let n_obs = obs_img.len();
    let mut norms = vec![INVALID_RESIDUAL; n_obs];
    let mut depths = vec![f64::NEG_INFINITY; n_obs];
    let ray_path: Vec<bool> = cams.iter().map(|c| c.model.needs_ray_path()).collect();
    for k in 0..n_obs {
        let pi = obs_pt[k] as usize;
        let p = points[pi];
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            continue;
        }
        let i = obs_img[k] as usize;
        let j = image_camera[i] as usize;
        let rot = quats[i] * Vector3::new(p[0], p[1], p[2]);
        let c = if is_dir[pi] { rot } else { rot + trans[i] };
        depths[k] = if ray_path[j] { c.norm() } else { -c.z };
        if let Some((u, v)) = cams[j].ray_to_pixel([c.x, c.y, c.z]) {
            norms[k] = (u - uv[k][0]).hypot(v - uv[k][1]);
        }
    }
    (norms, depths)
}

/// The residual `(u − u_obs, v − v_obs)` of each observation in `kept` at the
/// given state, `None` where its point is not finite or it does not project:
/// [`residual_norms_depths`]'s projection, as components.
#[allow(clippy::too_many_arguments)]
fn kept_residuals(
    cams: &[CameraIntrinsics],
    image_camera: &[u32],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    is_dir: &[bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    kept: &[usize],
) -> Vec<Option<[f64; 2]>> {
    kept.iter()
        .map(|&k| {
            let pi = obs_pt[k] as usize;
            let p = points[pi];
            if !p.iter().all(|c| c.is_finite()) {
                return None;
            }
            let i = obs_img[k] as usize;
            let rot = quats[i] * Vector3::new(p[0], p[1], p[2]);
            let c = if is_dir[pi] { rot } else { rot + trans[i] };
            let (u, v) = cams[image_camera[i] as usize].ray_to_pixel([c.x, c.y, c.z])?;
            Some([u - uv[k][0], v - uv[k][1]])
        })
        .collect()
}

/// The in-front floor for finite observations at one round's state:
/// [`IN_FRONT_FLOOR_FRACTION`] of the scene scale, the median in-front measure
/// over the observations of finite points that are in front at all. Zero when
/// no such observation exists, which leaves the sign test.
///
/// The floor is a length, as the measure is, and it is a fraction of a length
/// the scene states, so scaling the world scales the floor with it and a
/// round keeps exactly the observations it kept before. The median depends
/// only on the values, not on the order the observations come in.
fn in_front_floor(depths: &[f64], is_dir: &[bool], obs_pt: &[u32]) -> f64 {
    let mut front: Vec<f64> = depths
        .iter()
        .zip(obs_pt)
        .filter(|&(&d, &p)| !is_dir[p as usize] && d > 0.0 && d.is_finite())
        .map(|(&d, _)| d)
        .collect();
    if front.is_empty() {
        return 0.0;
    }
    IN_FRONT_FLOOR_FRACTION * median_in_place(&mut front)
}

/// Re-estimation: rebuild every point at the given geometry through the shared
/// retriangulation operation ([`crate::reconstruction::triangulation`]) with
/// the adjustment's settings. The passes re-triangulate their set-aside points
/// with it between solves. `specs/core/geometry/bundle-adjustment.md` § "The
/// passes" and § "The parametrisation" ("Re-estimation between solves") are
/// the design, and `specs/core/reconstruction/triangulation-rules.md` §
/// "Callers and their settings" lists the operation's settings for this
/// caller.
///
/// A track with fewer than two usable observations, and a point with none,
/// becomes `NaN`; what happens to it then is the caller's choice.
/// `cross_trim` is `None` with the crossing off, where every free point keeps
/// the representation it came in with, and otherwise the bound a free point's
/// change of representation is costed at, which the choice among its three
/// starting states reads; `min_track` is the count of observations under that
/// bound such a change needs.
#[allow(clippy::too_many_arguments)]
fn reestimate_points(
    cams: &[CameraIntrinsics],
    image_camera: &[u32],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &mut [[f64; 3]],
    is_dir: &mut [bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    cons: &Constraints,
    cross_trim: Option<f64>,
    min_track: usize,
) {
    let free_from_rays = cross_trim.is_some();
    let mut quats_wxyz = Vec::with_capacity(quats.len() * 4);
    for q in quats {
        quats_wxyz.extend_from_slice(&[q.w, q.i, q.j, q.k]);
    }
    let mut translations = Vec::with_capacity(trans.len() * 3);
    for t in trans {
        translations.extend_from_slice(&[t.x, t.y, t.z]);
    }
    // A ranged point's origin is a function of the poses, read here at the
    // round's own geometry.
    let distances: Option<Vec<PointDistance>> = cons.any_ranged.then(|| {
        (0..points.len())
            .map(|p| {
                if cons.constraint[p] != PointConstraint::Ranged {
                    return PointDistance::NONE;
                }
                let mut o = Vector3::zeros();
                for &k in &cons.refs[p] {
                    o += camera_centre(&quats[k], &trans[k]);
                }
                let n = cons.refs[p].len().max(1) as f64;
                PointDistance {
                    distance: cons.distance[p],
                    origin: [o.x / n, o.y / n, o.z / n],
                }
            })
            .collect()
    });
    // The operation over every track, the free points marked as `free` says
    // where it is given, and every point otherwise as the round's mask has it.
    let estimate = |is_dir: &[bool], free: Option<bool>| {
        let marks: Vec<bool> = (0..points.len())
            .map(|p| match free {
                Some(m) if cons.constraint[p] == PointConstraint::Free => m,
                _ => is_dir[p],
            })
            .collect();
        triangulate_points_through_cameras(
            cams,
            image_camera,
            ObservationSet {
                uv: uv.as_flattened(),
                obs_image: obs_img,
                obs_point: obs_pt,
                quats_wxyz: &quats_wxyz,
                translations: &translations,
                n_tracks: points.len(),
            },
            Some(&marks),
            PointRules {
                distance: distances.as_deref(),
                cheirality: free_from_rays,
                few: FewObservations::Absent,
                ..Default::default()
            },
        )
        .xyzw
    };
    let Some(trim_px) = cross_trim else {
        let est = estimate(is_dir, None);
        for (p, (row, e)) in points.iter_mut().zip(&est).enumerate() {
            // A held point owns its coordinate; the estimate for it is discarded.
            if cons.held(p) {
                continue;
            }
            *row = [e[0], e[1], e[2]];
        }
        return;
    };
    // Under the crossing: every free point's midpoint (its mean ray where the
    // midpoint lies behind an observing camera) and its mean ray.
    let mid = estimate(is_dir, Some(false));
    let ray = estimate(is_dir, Some(true));
    let mid_rows: Vec<[f64; 3]> = mid.iter().map(|e| [e[0], e[1], e[2]]).collect();
    let mid_dirs: Vec<bool> = mid.iter().map(|e| e[3] == 0.0).collect();
    let ray_rows: Vec<[f64; 3]> = ray.iter().map(|e| [e[0], e[1], e[2]]).collect();
    let ray_dirs = vec![true; points.len()];
    // A candidate state's cost per point, the squared residual of each of its
    // observations capped at the bound, and how many of them reproject under
    // it.
    let capped_cost = |rows: &[[f64; 3]], dirs: &[bool]| {
        let (norms, _) = residual_norms_depths(
            cams,
            image_camera,
            quats,
            trans,
            rows,
            dirs,
            uv,
            obs_img,
            obs_pt,
        );
        let mut cost = vec![0.0; rows.len()];
        let mut under = vec![0usize; rows.len()];
        for (k, &r) in norms.iter().enumerate() {
            let p = obs_pt[k] as usize;
            cost[p] += r.min(trim_px).powi(2);
            under[p] += usize::from(r < trim_px);
        }
        (cost, under)
    };
    let (cost_now, _) = capped_cost(points, is_dir);
    let (cost_mid, under_mid) = capped_cost(&mid_rows, &mid_dirs);
    let (cost_ray, under_ray) = capped_cost(&ray_rows, &ray_dirs);
    for p in 0..points.len() {
        // A held point owns its coordinate; the estimate for it is discarded.
        if cons.held(p) {
            continue;
        }
        // A ranged point is carried by the distance rule, and a free point
        // with fewer than two usable observations has no estimate.
        if cons.constraint[p] != PointConstraint::Free || !mid[p][3].is_finite() {
            points[p] = mid_rows[p];
            continue;
        }
        // A state with no estimate (`NaN`) is replaced by the midpoint, as any
        // track's is; otherwise a state in the other representation must keep
        // enough of the track under the bound for the next solve to keep it.
        let now_finite = points[p].iter().all(|v| v.is_finite());
        let admissible =
            |dir: bool, under: usize| !now_finite || dir == is_dir[p] || under >= min_track;
        let was_dir = is_dir[p];
        let mut best = cost_now[p];
        if !now_finite || (cost_mid[p] < best && admissible(mid_dirs[p], under_mid[p])) {
            best = cost_mid[p];
            points[p] = mid_rows[p];
            is_dir[p] = mid_dirs[p];
        }
        if ray[p][3].is_finite()
            && cost_ray[p] < best
            && (!now_finite || was_dir || under_ray[p] >= min_track)
        {
            points[p] = ray_rows[p];
            is_dir[p] = true;
        }
    }
}

/// The noise level the storage decision reads: the gated RMS per-axis residual
/// over `kept` observations of finite points at the state the arrays hold, the
/// estimator of [`crate::analysis::reprojection_noise`] (each camera's
/// residuals gated at [`OUTLIER_GATE`] robust spreads, no degrees-of-freedom
/// correction), never under the cameras' keypoint resolution.
///
/// `kept` is the final round's solve set and the state the one that solve
/// settled on, so the level measures the residuals the adjustment has just
/// minimised rather than its loss scale. A direction's residuals
/// are left out, as the stored measure leaves out points at infinity: they are
/// the bearing's, which is the model under question. An observation the camera
/// model cannot image at that state carries no residual and is left out too.
///
/// Each residual is read through its image's intrinsics, `intrinsics`, and gated
/// with the other residuals of its image's camera, `cams[image_camera[i]]`,
/// whose keypoint resolutions are the floor.
#[allow(clippy::too_many_arguments)]
fn round_noise(
    cams: &[CameraIntrinsics],
    image_camera: &[u32],
    intrinsics: &ImageIntrinsicsList<'_>,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    is_dir: &[bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    kept: &[usize],
) -> ReprojectionNoise {
    let residuals: Vec<ObservationResidual> = kept
        .par_iter()
        .filter_map(|&k| {
            let p = obs_pt[k] as usize;
            if is_dir[p] {
                return None;
            }
            let x = points[p];
            if !(x[0].is_finite() && x[1].is_finite() && x[2].is_finite()) {
                return None;
            }
            let i = obs_img[k] as usize;
            let camera = image_camera[i] as usize;
            let c = quats[i] * Vector3::new(x[0], x[1], x[2]) + trans[i];
            let (u, v) = intrinsics.of(i).ray_to_pixel([c.x, c.y, c.z])?;
            let residual = [u - uv[k][0], v - uv[k][1]];
            (residual[0].is_finite() && residual[1].is_finite())
                .then_some(ObservationResidual { camera, residual })
        })
        .collect();
    let mut noise = gated_reprojection_noise(&residuals, cams.len(), OUTLIER_GATE);
    let resolution = cams
        .iter()
        .map(camera_keypoint_resolution_px)
        .fold(f64::from(f32::EPSILON), f64::max);
    noise.sigma_px = noise.sigma_px.map(|s| s.max(resolution));
    noise
}

/// Robust cost over the kept observations at a candidate state. `points` are
/// world positions by compact index -- a ranged point's already resolved
/// through its reference and distance; `cp_dir` flags direction points; `s2s`
/// is the per-kept-observation squared loss scale (uniform except where a
/// protected observation widens it). `cams` are the cameras at the candidate
/// state, an adjusted image's own entry among them, and `obs_cam` the entry
/// each kept observation is read through. A point with an
/// anchor in `inverse` is the direction `points[c]` and the inverse depth
/// `inv_depth[c]` about that anchor (see [`inverse_depth_ray`]).
#[allow(clippy::too_many_arguments)]
fn robust_cost(
    cams: &[CameraIntrinsics],
    obs_cam: &[usize],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[Vector3<f64>],
    cp_dir: &[bool],
    inverse: &[Option<Vector3<f64>>],
    inv_depth: &[f64],
    uv: &[[f64; 2]],
    kept: &[usize],
    obs_ci: &[usize],
    obs_cp: &[usize],
    s2s: &[f64],
) -> f64 {
    // Each observation's term is computed in parallel, and the terms are
    // summed in a single pass in observation order: the sum is the one a
    // serial loop gives, bit for bit, since floating-point addition is not
    // associative and a sum of per-thread partial sums would not be.
    let terms: Vec<f64> = kept
        .par_iter()
        .enumerate()
        .map(|(kk, &k)| {
            let s2 = s2s[kk];
            let cp = obs_cp[kk];
            let p = points[cp];
            // A non-finite point (possible only for protected observations,
            // which the trim never excludes) is penalized like an
            // out-of-domain projection.
            if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
                return s2 * rho(INVALID_RESIDUAL * INVALID_RESIDUAL / s2);
            }
            let ci = obs_ci[kk];
            let c = if let Some(a) = inverse.get(cp).copied().flatten() {
                inverse_depth_ray(&quats[ci], &trans[ci], &p, inv_depth[cp], &a)
            } else {
                let rot = quats[ci] * p;
                if cp_dir[cp] {
                    rot
                } else {
                    rot + trans[ci]
                }
            };
            match cams[obs_cam[kk]].ray_to_pixel([c.x, c.y, c.z]) {
                Some((u, v)) => {
                    let dx = u - uv[k][0];
                    let dy = v - uv[k][1];
                    s2 * (rho(dx * dx / s2) + rho(dy * dy / s2))
                }
                None => s2 * rho(INVALID_RESIDUAL * INVALID_RESIDUAL / s2),
            }
        })
        .collect();
    terms.into_iter().sum()
}

/// The camera-frame ray of a point held in inverse depth `ρ` about the anchor
/// `a` with unit direction `u`, seen from the image at `(q, t)`:
/// `p̃ = R·(u + ρ·a) + ρ·t`.
///
/// `p̃` is `ρ·(R·X + t)` for the point `X = a + u/ρ`, a positive multiple of the
/// camera-frame point, so it projects to the same pixel and sits on the same
/// side of the camera; at `ρ = 0` it is `R·u`, the direction's own ray. Every
/// projection the solve makes is homogeneous of degree zero in the ray, so it
/// reads `p̃` directly and never forms the point, which is what keeps a far
/// point well conditioned.
#[inline]
fn inverse_depth_ray(
    q: &UnitQuaternion<f64>,
    t: &Vector3<f64>,
    u: &Vector3<f64>,
    inv_depth: f64,
    anchor: &Vector3<f64>,
) -> Vector3<f64> {
    q * (u + anchor * inv_depth) + t * inv_depth
}

/// The world point every camera of a solve turns about: the mean of the finite
/// points `x`, one term per observation, each weighted by the inverse square of
/// its distance from the observing camera.
///
/// `obs` holds the image and the point of each observation, and `is_direction`
/// says which points are at infinity; those are left out. The weight is how
/// strongly the observation reads a displacement of its point, up to the focal.
/// It keeps a point far beyond the scene from moving the mean: at distance `r`
/// it adds `r/r²`. A point next to a camera can take the mean over, which puts
/// it beside that camera, still within the scene.
///
/// The mean of the camera centres where no observation is of a finite point.
fn scene_middle(
    q: &[UnitQuaternion<f64>],
    t: &[Vector3<f64>],
    x: &[Vector3<f64>],
    is_direction: impl Fn(usize) -> bool,
    obs: impl Iterator<Item = (usize, usize)>,
) -> Vector3<f64> {
    let Some(first) = q.first().map(|q| camera_centre(q, &t[0])) else {
        return Vector3::zeros();
    };
    // Taken from the first camera, so that a scene far from its origin loses no
    // digits of its extent.
    let (mut sum, mut total) = (Vector3::zeros(), 0.0);
    for (ci, cp) in obs {
        if is_direction(cp) {
            continue;
        }
        let w = 1.0 / (q[ci] * x[cp] + t[ci]).norm_squared();
        if w.is_finite() {
            sum += w * (x[cp] - first);
            total += w;
        }
    }
    let middle = first + sum / total;
    if middle.iter().all(|e| e.is_finite()) {
        return middle;
    }
    let offsets = q.iter().zip(t).map(|(q, t)| camera_centre(q, t) - first);
    first + offsets.sum::<Vector3<f64>>() / q.len() as f64
}

/// One Levenberg–Marquardt step of a camera that turns about the point `pivot`
/// of its own frame: `R ← exp(δθ)·R`, `t ← exp(δθ)·(t − pivot) + pivot + δt`,
/// with `δθ` in the first three slots of `delta` and `δt` in the last three.
///
/// A camera-frame point `p` moves to `exp(δθ)·(p − pivot) + pivot + δt`, so its
/// rotation block is `−[p − pivot]ₓ`. A zero pivot is the camera's centre.
fn step_pose_about(
    pivot: &Vector3<f64>,
    q: &UnitQuaternion<f64>,
    t: &Vector3<f64>,
    delta: &Vector6<f64>,
) -> (UnitQuaternion<f64>, Vector3<f64>) {
    let (q, t) = step_pose(q, &(t - pivot), delta);
    (q, t + pivot)
}

/// Everything one linearization of the solve reads that does not vary from
/// observation to observation: every camera at the current lens state, the
/// current poses and points, and the per-point flags that say what each point's
/// block looks like.
///
/// It exists so the per-observation blocks are built by a function a test can
/// call, which is how the reference-camera columns of a ranged point are
/// checked against a difference of the residual they claim to differentiate.
struct LinState<'a> {
    /// One entry per camera, that camera at the current state and its lens
    /// block, then one per compact image with an intrinsic adjustment.
    lenses: &'a [LinLens<'a>],
    /// The entry of `lenses` each compact image is read through: its
    /// camera's, or its own where it has an adjustment.
    ci_cam: &'a [usize],
    /// Compact poses.
    q: &'a [UnitQuaternion<f64>],
    t: &'a [Vector3<f64>],
    /// The point each compact image's rotation step turns it about, in the
    /// camera's frame.
    pivots: &'a [Vector3<f64>],
    /// Compact world positions -- a ranged point's already resolved through its
    /// reference and distance.
    xp: &'a [Vector3<f64>],
    /// Tangent bases of the points parameterized on the sphere.
    bases: &'a [(Vector3<f64>, Vector3<f64>)],
    cp_dir: &'a [bool],
    cp_held: &'a [bool],
    cp_origin: &'a [Option<DistanceOrigin>],
    /// The anchor of each point solved in inverse depth, whose `xp` entry is
    /// then its unit direction from the anchor; empty, or `None` per point,
    /// where no point is.
    cp_inverse: &'a [Option<Vector3<f64>>],
    /// The inverse depth of each point solved in inverse depth, parallel to
    /// `cp_inverse`.
    inv_depth: &'a [f64],
    /// Every supplied observation's pixel, indexed by the caller's own index.
    uv: &'a [[f64; 2]],
    /// Width of the reduced system's lens head: every camera's block.
    n_shared: usize,
    /// Width of each image's block: its six pose slots, and its three
    /// adjustment slots in a solve that releases a per-image parameter.
    img_cols: usize,
}

/// One camera as a linearization reads it: the camera at the current state,
/// which of its parameters are released, and where its lens block starts in
/// the reduced system.
///
/// An image with an intrinsic adjustment is read through an entry of its own:
/// `cam`, `cx`, `cy` and `f_image` are the image's, with the adjustment
/// applied, while `f`, the releases and `slot0` are its camera's, so its lens
/// columns land in the shared camera's block.
struct LinLens<'a> {
    cam: &'a CameraIntrinsics,
    /// Whether the model carries an analytic pixel Jacobian.
    analytic: bool,
    /// The principal point the observation is projected about: the camera's,
    /// moved by the image's adjustment.
    cx: f64,
    cy: f64,
    /// The camera's shared focal, the parameter the focal slot holds.
    f: f64,
    /// The focal the observation is projected with, `f·(1 + s)` under the
    /// image's focal scale `s`, and `f` itself without one.
    f_image: f64,
    /// The camera's short side `min(width, height)`, the unit of the
    /// principal-point offset.
    m: f64,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    /// Whether the image's focal scale is released, and its principal-point
    /// offset. Read only in the instantiations that carry their columns.
    opt_image_f: bool,
    opt_image_pp: bool,
    /// Whether the image's radial correction is released, and its
    /// rolling-shutter rates. Read only in the instantiations that carry their
    /// columns.
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
    /// The camera's rolling-shutter scanlines setting, which a released rate's
    /// column reads the readout position on.
    scanlines: Option<RollingShutterScanlines>,
    /// The camera's spline domain end `ρ_max`, the domain of the image's
    /// radial correction; read only where that correction is released.
    rho_max: f64,
    n_coeffs: usize,
    d_max: f64,
    radial: SplineRadial,
    /// The reduced-system slot of this camera's focal; its `k1`, spline and
    /// principal-point slots follow.
    slot0: usize,
}

impl LinState<'_> {
    /// First pose slot of compact image `ci` in the reduced camera system.
    #[inline]
    fn img_slot(&self, ci: usize) -> usize {
        self.n_shared + self.img_cols * ci
    }
}

/// Linearize one observation: its weighted residual and the camera-side,
/// point-side and reference-camera blocks that differentiate it.
///
/// `k` is the observation's index in the caller's arrays, `ci` and `cp` its
/// compact image and point, and `s2` the squared loss scale it is weighted at.
fn observation_blocks<const CAM_COLS: usize>(
    st: &LinState<'_>,
    k: usize,
    ci: usize,
    cp: usize,
    s2: f64,
) -> ObsBlocks<CAM_COLS> {
    // First pose column within an observation's camera block, and, in the
    // instantiations that carry them, the principal point's two columns just
    // before it and the image's three adjustment columns just after the pose.
    let pose_c = CAM_COLS - image_block_cols(CAM_COLS);
    let pp_cols = carries_pp_cols(CAM_COLS);
    let pp_c = pose_c - 2;
    let adj_c = pose_c + IMG_S_SLOT;
    let e_c = pose_c + IMG_E_SLOT;
    let rs_c = pose_c + IMG_RS_SLOT;
    let lens = &st.lenses[st.ci_cam[ci]];
    let (q, t, xp, uv, cam) = (st.q, st.t, st.xp, st.uv, lens.cam);
    let (f, f_image) = (lens.f, lens.f_image);
    let dir = st.cp_dir[cp];
    let inverse = st.cp_inverse.get(cp).copied().flatten();
    let p_cam = match inverse {
        Some(a) => inverse_depth_ray(&q[ci], &t[ci], &xp[cp], st.inv_depth[cp], &a),
        None => {
            let rot_pt = q[ci] * xp[cp];
            if dir {
                rot_pt
            } else {
                rot_pt + t[ci]
            }
        }
    };
    let mut res = Vector2::new(INVALID_RESIDUAL, 0.0);
    let mut cam_j = SMatrix::<f64, 2, CAM_COLS>::zeros();
    let mut pt_j = SMatrix::<f64, 2, 3>::zeros();
    let mut ref_cols: Vec<(usize, Vector2<f64>)> = Vec::new();
    // Column indices: `[f, k1, (spline), cx, cy, δθ×3, δt×3, (s, a_x, a_y,
    // (e_0, e_1, ωx, ωy, ωz))]`, the lens
    // columns in the block of this observation's camera. Spline slots start at
    // that camera's K1_SLOT dummy and are pointed at their coefficient's slot
    // below, where the observation actually carries one.
    let mut idx = [lens.slot0 + K1_SLOT; CAM_COLS];
    idx[F_SLOT] = lens.slot0 + F_SLOT;
    if pp_cols {
        let pp0 = lens.slot0 + pp_slot(lens.n_coeffs);
        idx[pp_c] = pp0;
        idx[pp_c + 1] = pp0 + 1;
    }
    let o = st.img_slot(ci);
    for (j, slot) in idx[pose_c..].iter_mut().enumerate() {
        *slot = o + j;
    }
    // A non-finite point (protected observations only — the trim
    // never excludes them) keeps the penalized residual and zero
    // Jacobian rows: penalized, never steering.
    let proj = if xp[cp].x.is_finite() && xp[cp].y.is_finite() && xp[cp].z.is_finite() {
        project_with_jac(cam, p_cam, lens.analytic)
    } else {
        None
    };
    if let Some(((u, v), jp)) = proj {
        res = Vector2::new(u - uv[k][0], v - uv[k][1]);
        let jp = SMatrix::<f64, 2, 3>::from_rows(&[
            SMatrix::<f64, 1, 3>::from_row_slice(&jp[0]),
            SMatrix::<f64, 1, 3>::from_row_slice(&jp[1]),
        ]);
        // An image's rolling shutter, held: its readout position `t`, its
        // image-plane velocity `ṗ` and the readout gradient `∇t`, all in the
        // kernels' optical frame. The step `x_r = x_d + t·ṗ` reads `t` off the
        // pixel, which is proportional to the image's focal, so the focal
        // columns gain `t·ṗ`, and a distortion column `∂x_d` becomes
        // `(I + ṗ·∇tᵀ)·∂x_d`. `None` for every image without rates, whose
        // columns are the ones below as they are.
        let motion = cam.rolling_shutter_motion([p_cam.x, p_cam.y, p_cam.z]);
        if lens.opt_f {
            // ∂(u, v)/∂f. Exact for every model the `opt_f` gate
            // admits: the focal is a pure multiplier of an
            // `f`-independent distorted coordinate, so the
            // derivative is that coordinate. Under an image's focal
            // scale the image's focal is `f·(1 + s)`, so the column of
            // the shared `f` is `(1 + s)·x_d = (u − cx_i)/f`, read about
            // the image's own principal point.
            cam_j[(0, F_SLOT)] = (u - lens.cx) / f;
            cam_j[(1, F_SLOT)] = (v - lens.cy) / f;
            if let Some((t, [px, py], _)) = motion {
                // `∂(u, v)/∂f_i = x_r + t·ṗ`, read through `f_i = f·(1 + s)`.
                let k = f_image / f * t;
                cam_j[(0, F_SLOT)] += k * px;
                cam_j[(1, F_SLOT)] += k * py;
            }
        }
        if lens.opt_k1 {
            // ∂(u, v)/∂k1 = f_i·θ³·û at the image's focal — direction
            // rows included, they project through the same map.
            let (du, dv) = k1_column(f_image, p_cam);
            cam_j[(0, K1_SLOT)] = du;
            cam_j[(1, K1_SLOT)] = dv;
        }
        if lens.opt_bspline {
            // ∂(u, v)/∂cᵢ = f_i·Bᵢ(θ)·û at the image's focal, for the
            // ≤ 4 active basis functions — direction rows included, they
            // project through the same map. Gauge-anchored functions
            // (full index < 2) carry no coefficient: their slot
            // keeps the pinned K1_SLOT dummy and their column
            // stays exactly zero.
            let (first, cols) =
                bspline_columns(f_image, lens.n_coeffs, lens.d_max, lens.radial, p_cam);
            for (j, col) in cols.iter().enumerate() {
                let full = first + j;
                if full < 2 {
                    continue;
                }
                idx[2 + j] = lens.slot0 + BSPLINE_SLOT0 + (full - 2);
                let mut col = *col;
                if let Some((_, [px, py], [gx, gy])) = motion {
                    // `(I + ṗ·∇tᵀ)` on the column `f_i·∂x_d/∂cᵢ`.
                    let g = (gx * col[0] + gy * col[1]) / f_image;
                    col[0] += f_image * px * g;
                    col[1] += f_image * py * g;
                }
                cam_j[(0, 2 + j)] = col[0];
                cam_j[(1, 2 + j)] = col[1];
            }
        }
        if pp_cols && lens.opt_pp {
            // ∂(u, v)/∂(cx, cy) = I on every model released here: each projects as
            // `u = fx·x_d + cx`, `v = fy·y_d + cy` with `(x_d, y_d)` read off
            // the ray alone -- direction rows included. An image's offset
            // `a·m` is added to the shared `(cx, cy)`, so its column is the
            // same identity.
            cam_j[(0, pp_c)] = 1.0;
            cam_j[(1, pp_c + 1)] = 1.0;
        }
        if carries_image_cols(CAM_COLS) {
            if lens.opt_image_f {
                // ∂(u, v)/∂t for the image's log focal scale
                // `t = ln(1 + s)`: the image's focal is `f·exp(t)` (both
                // focals on a two-focal model), a pure multiplier of the
                // distorted coordinate, so the column is
                // `f·exp(t)·x_d = u − cx_i`, read about the image's own
                // principal point.
                cam_j[(0, adj_c)] = u - lens.cx;
                cam_j[(1, adj_c)] = v - lens.cy;
                if let Some((t, [px, py], _)) = motion {
                    // `f_i·∂(u, v)/∂f_i = (u − cx_i, v − cy_i) + f_i·t·ṗ`.
                    cam_j[(0, adj_c)] += f_image * t * px;
                    cam_j[(1, adj_c)] += f_image * t * py;
                }
            }
            if lens.opt_image_pp {
                // ∂(u, v)/∂(a_x, a_y) = m·I: the offset is in the short-side
                // unit, added to the principal point as `a·m`.
                cam_j[(0, adj_c + 1)] = lens.m;
                cam_j[(1, adj_c + 2)] = lens.m;
            }
        }
        if carries_correction_cols(CAM_COLS) {
            if lens.opt_image_radial_bspline {
                // ∂(u, v)/∂e_j = f_i·(I + ṗ·∇tᵀ)·(B_j(ρ) + B_j'(ρ_max)·(ρ − ρ_max)₊)·û
                // with the two-coefficient basis on the camera's domain: the
                // correction adds `e_0·B0 + e_1·B1` to the image's `δ`, read
                // as the shared spline's columns read theirs, and the readout
                // position moves with the distorted point, which is the
                // `(I + ṗ·∇tᵀ)` of the spline column above. Its two functions
                // are the full basis's last two, the ones that carry a
                // coefficient.
                let (first, cols) = bspline_columns(
                    f_image,
                    MIN_BSPLINE_COEFFS,
                    lens.rho_max,
                    SplineRadial::ImagePlaneRadius,
                    p_cam,
                );
                for (j, col) in cols.iter().enumerate() {
                    let full = first + j;
                    if full < 2 {
                        continue;
                    }
                    let mut col = *col;
                    if let Some((_, [px, py], [gx, gy])) = motion {
                        let g = (gx * col[0] + gy * col[1]) / f_image;
                        col[0] += f_image * px * g;
                        col[1] += f_image * py * g;
                    }
                    cam_j[(0, e_c + full - 2)] = col[0];
                    cam_j[(1, e_c + full - 2)] = col[1];
                }
            }
            if lens.opt_image_rolling_shutter {
                // ∂(u, v)/∂ω = f_i·t·∂ṗ/∂ω: the step `x_r = x_d + t·ṗ` is
                // linear in the rates, and `t` reads the distorted point,
                // which they do not move. Read on the camera's scanlines
                // whatever the image's rates, zero ones included.
                let scanlines = lens
                    .scanlines
                    .expect("a camera that releases its rates has a scanlines setting");
                if let Some(cols) =
                    cam.rolling_shutter_rate_columns(scanlines, [p_cam.x, p_cam.y, p_cam.z])
                {
                    for k in 0..3 {
                        cam_j[(0, rs_c + k)] = f_image * cols[0][k];
                        cam_j[(1, rs_c + k)] = f_image * cols[1][k];
                    }
                }
            }
        }
        // Rotation block, of a step that turns the camera about its pivot x
        // (`step_pose_about`): ∂p_cam/∂δθ = −[p_cam − x]ₓ (finite), −[p̃ − ρ·x]ₓ
        // (inverse depth) or −[R·d]ₓ (direction, which no translation moves).
        let arm = match inverse {
            Some(_) => p_cam - st.pivots[ci] * st.inv_depth[cp],
            None if dir => p_cam,
            None => p_cam - st.pivots[ci],
        };
        cam_j
            .fixed_view_mut::<2, 3>(0, pose_c)
            .copy_from(&(jp * skew(-arm)));
        let r_mat: Matrix3<f64> = q[ci].to_rotation_matrix().into_inner();
        if let Some(a) = inverse {
            // A free point in inverse depth, p̃ = R·(u + ρ·a) + ρ·t.
            // Translation block: ρ·J, which vanishes at ρ = 0 as a
            // direction's does. Point block: the two tangent columns of `u`,
            // J·R·B(u), and the inverse depth's, J·(R·a + t), the anchor seen
            // from this camera.
            let rho = st.inv_depth[cp];
            cam_j
                .fixed_view_mut::<2, 3>(0, pose_c + 3)
                .copy_from(&(jp * rho));
            let (b1, b2) = st.bases[cp];
            pt_j.set_column(0, &(jp * (r_mat * b1)));
            pt_j.set_column(1, &(jp * (r_mat * b2)));
            pt_j.set_column(2, &(jp * (r_mat * a + t[ci])));
        } else if dir {
            // Translation block: zero (a direction observes no
            // translation). Point block: 2-DOF tangent-plane
            // parameters, ∂p_cam/∂δ = R·B(d) (columns b1, b2;
            // the third slot stays exactly zero). A held direction
            // owns no parameters, so it takes no point block.
            if !st.cp_held[cp] {
                let (b1, b2) = st.bases[cp];
                let col0 = jp * (r_mat * b1);
                let col1 = jp * (r_mat * b2);
                pt_j.set_column(0, &col0);
                pt_j.set_column(1, &col1);
            }
        } else if let Some(origin) = &st.cp_origin[cp] {
            // A ranged point at a finite distance. Translation
            // block: identity, as for any finite point.
            cam_j.fixed_view_mut::<2, 3>(0, pose_c + 3).copy_from(&jp);
            // Point block: r·J_X·B(d), the direction's tangent
            // columns scaled by the distance the caller holds.
            let (b1, b2) = st.bases[cp];
            let col0 = jp * (r_mat * b1) * origin.distance;
            let col1 = jp * (r_mat * b2) * origin.distance;
            pt_j.set_column(0, &col0);
            pt_j.set_column(1, &col1);
            // Reference cameras: X moves with O, so every
            // observation of the point also lands
            // J_X·∂C_k/∂pose_k / |K| in each reference camera's own
            // block, with ∂C/∂δt = −Rᵀ and ∂C/∂δθ = −Rᵀ·[x]ₓ for a
            // camera that turns about the point x of its own frame.
            let jx = jp * r_mat;
            for &c in &origin.live {
                let rct = q[c].to_rotation_matrix().into_inner().transpose();
                let b_trans = jx * (-rct * origin.inv_k);
                let b_omega = b_trans * skew(st.pivots[c]);
                let o = st.img_slot(c);
                for j in 0..3 {
                    ref_cols.push((o + j, Vector2::new(b_omega[(0, j)], b_omega[(1, j)])));
                }
                for j in 0..3 {
                    ref_cols.push((o + 3 + j, Vector2::new(b_trans[(0, j)], b_trans[(1, j)])));
                }
            }
        } else {
            // Translation block: identity.
            cam_j.fixed_view_mut::<2, 3>(0, pose_c + 3).copy_from(&jp);
            // Point block: ∂p_cam/∂X = R. A held point owns no
            // parameters and takes none.
            if !st.cp_held[cp] {
                pt_j.copy_from(&(jp * r_mat));
            }
        }
    }
    for row in 0..2 {
        let z = res[row] * res[row] / s2;
        let (js, rs) = robust_scales(z);
        res[row] *= rs;
        for col in 0..CAM_COLS {
            cam_j[(row, col)] *= js;
        }
        for col in 0..3 {
            pt_j[(row, col)] *= js;
        }
        for (_, col) in ref_cols.iter_mut() {
            col[row] *= js;
        }
    }
    ObsBlocks {
        res,
        cam_j,
        pt_j,
        idx,
        ref_cols,
    }
}

/// Whether this kernel can release the focal of a camera of this model: true
/// for `SIMPLE_PINHOLE`, `SIMPLE_FISHEYE`, `SIMPLE_RADIAL_FISHEYE`,
/// `SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE`, false for every other model.
///
/// This is a property of this implementation's focal column, not of the
/// camera. The analytic `∂(u, v)/∂f = (u − cx)/f` is exact only when the
/// projection is `u = f·x_d + cx` with one focal and a distorted coordinate
/// `x_d` that does not itself read `f`. The five models have that form:
/// `x_d = rx/(−rz)` for `SIMPLE_PINHOLE`, `x_d = θ·ûx` with
/// `θ = atan2(ρ, rz)` for `SIMPLE_FISHEYE`, `x_d = θ·(1 + k1·θ²)·ûx`
/// with the same ray-derived `θ` for `SIMPLE_RADIAL_FISHEYE`, and, for the two
/// spline models, a dimensionless radial spline on the ray's own radial
/// coordinate (`x_d = (θ + δ(θ))·ûx` for `SFMTOOL_FISHEYE`,
/// `x_d = (ρ + δ(ρ))·ûx` with `ρ = ρ_xy/rz` for `SFMTOOL_PINHOLE`). Every
/// other model either has a second focal `fy`, which this kernel has no slot
/// for, or applies its coefficients to a normalized coordinate that depends on
/// `f` (the multi-coefficient fisheye family recovers `θ` from `r/f`).
///
/// This is the one list of those models. The focal gate in [`Lens::new`]
/// reads it, and so does the public per-camera
/// `reconstruction::bundle_adjust::focal_is_releasable`, which the viewer and
/// the Python binding ask.
pub(crate) fn focal_is_releasable(model: &CameraModel) -> bool {
    // Exhaustive on purpose, with no `_` arm: a new model has to be
    // classified here before it will build.
    match model {
        CameraModel::SimplePinhole { .. }
        | CameraModel::SimpleFisheye { .. }
        | CameraModel::SimpleRadialFisheye { .. }
        | CameraModel::SfmtoolFisheye { .. }
        | CameraModel::SfmtoolPinhole { .. } => true,
        CameraModel::Pinhole { .. }
        | CameraModel::SimpleRadial { .. }
        | CameraModel::Radial { .. }
        | CameraModel::OpenCV { .. }
        | CameraModel::OpenCVFisheye { .. }
        | CameraModel::Fisheye { .. }
        | CameraModel::RadialFisheye { .. }
        | CameraModel::ThinPrismFisheye { .. }
        | CameraModel::RadTanThinPrismFisheye { .. }
        | CameraModel::FullOpenCV { .. }
        | CameraModel::Equirectangular => false,
    }
}

/// Whether the principal point, shared or each image's, can be released on a
/// camera of this model: every one but `EQUIRECTANGULAR`, which has no
/// principal point to move. Read like [`focal_is_releasable`].
pub(crate) fn principal_point_is_releasable(model: &CameraModel) -> bool {
    !model.is_equirectangular()
}

/// Whether each image's radial correction can be released on a camera of this
/// model: an `SFMTOOL_PINHOLE` whose spline domain end is positive and finite
/// and whose spline the two-coefficient basis inserts into (empty, or at least
/// two coefficients). The gate in [`Lens::new`] reads it, and so does the
/// public per-camera
/// `reconstruction::bundle_adjust::image_radial_bspline_is_releasable`.
pub(crate) fn image_radial_bspline_is_releasable(model: &CameraModel) -> bool {
    matches!(model, CameraModel::SfmtoolPinhole { .. })
        && model.radial_spline().is_some_and(|(bspline, d_max, _)| {
            bspline.len() != 1 && d_max.is_finite() && d_max > 0.0
        })
}

/// Whether each image's rolling-shutter rates can be released on a camera of
/// this model: an `SFMTOOL_PINHOLE`, the one model whose image plane the
/// rolling-shutter step is defined on. Read like
/// [`image_radial_bspline_is_releasable`].
pub(crate) fn image_rolling_shutter_is_releasable(model: &CameraModel) -> bool {
    matches!(model, CameraModel::SfmtoolPinhole { .. })
}

/// One camera's state across a solve's rounds: the camera the caller handed in,
/// the releases its model admits, and the current values of the parameters
/// those releases move.
#[derive(Clone, Debug)]
struct Lens<'a> {
    /// The input camera. A fixed spline, and every parameter no release
    /// touches, ride along inside it.
    base: &'a CameraIntrinsics,
    /// The camera's rolling-shutter scanlines setting, which its images'
    /// rates are read on.
    scanlines: Option<RollingShutterScanlines>,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    /// Whether each image's focal scale, and its principal-point offset, is
    /// released. Each holds the shared value of its kind in the solve: a
    /// camera with `opt_image_f` has `opt_f` off, and one with `opt_image_pp`
    /// has `opt_pp` off, the shared value moving only when the images'
    /// adjustments are re-centred after a round.
    opt_image_f: bool,
    opt_image_pp: bool,
    /// Whether each image's radial correction, and its rolling-shutter rates,
    /// is released. Neither holds a shared value: the mean of the images' is
    /// held in the solve instead, and the mean radial correction is moved
    /// into the camera's spline after each round.
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
    /// The focal, the model's first where it carries two.
    f: f64,
    /// The radial coefficient; `0.0` for a model without one.
    k1: f64,
    /// The spline coefficients; empty for a model without a spline.
    bspline: Vec<f64>,
    /// The principal point, `(cx, cy)`.
    pp: [f64; 2],
    /// The trend regularization of the released spline, where the solve
    /// asks for it and this camera releases its spline.
    trend: Option<SplineTrendOptions>,
    /// The pixel radius the round asks an `SFMTOOL_FISHEYE` spline under
    /// [`Self::trend`] to reach by `θ = π` ([`reach_target`]); set before
    /// each round.
    reach_px: f64,
}

impl<'a> Lens<'a> {
    /// `base` with the releases its own model admits. Each request is decided
    /// on this camera alone, and a model a release is not exact for keeps that
    /// parameter fixed, whatever the other cameras of the solve do. The
    /// principal point is released, shared or per image, on every model that
    /// has one ([`principal_point_is_releasable`]). A per-image release holds
    /// the shared value of its kind.
    #[allow(clippy::too_many_arguments)]
    fn new(
        base: &'a CameraIntrinsics,
        scanlines: Option<RollingShutterScanlines>,
        opt_f: bool,
        opt_k1: bool,
        opt_bspline: bool,
        opt_pp: bool,
        opt_image_f: bool,
        opt_image_pp: bool,
        opt_image_radial_bspline: bool,
        opt_image_rolling_shutter: bool,
    ) -> Self {
        // Which model each release is exact on, and why, is in
        // `specs/core/geometry/bundle-adjustment.md` § "The solve" (the focal,
        // the `k1` release, the spline release), § "The per-image release" and
        // § "The per-image corrections". A model a release is not exact for
        // keeps the parameter fixed here; the binding rejects the request first.
        let opt_image_f = opt_image_f && focal_is_releasable(&base.model);
        let opt_f = opt_f && focal_is_releasable(&base.model) && !opt_image_f;
        let opt_image_pp = opt_image_pp && principal_point_is_releasable(&base.model);
        let opt_pp = opt_pp && principal_point_is_releasable(&base.model) && !opt_image_pp;
        let opt_k1 = opt_k1 && matches!(base.model, CameraModel::SimpleRadialFisheye { .. });
        let opt_bspline = opt_bspline
            && base
                .model
                .radial_spline()
                .is_some_and(|(bspline, d_max, _)| {
                    bspline.len() >= MIN_BSPLINE_COEFFS && d_max.is_finite() && d_max > 0.0
                });
        let opt_image_rolling_shutter =
            opt_image_rolling_shutter && image_rolling_shutter_is_releasable(&base.model);
        let opt_image_radial_bspline =
            opt_image_radial_bspline && image_radial_bspline_is_releasable(&base.model);
        let k1 = match base.model {
            CameraModel::SimpleRadialFisheye {
                radial_distortion_k1,
                ..
            } => radial_distortion_k1,
            _ => 0.0,
        };
        let bspline = base
            .model
            .radial_spline()
            .map(|(bspline, _, _)| bspline.to_vec())
            .unwrap_or_default();
        let (cx, cy) = base.principal_point();
        Self {
            base,
            scanlines,
            opt_f,
            opt_k1,
            opt_bspline,
            opt_pp,
            opt_image_f,
            opt_image_pp,
            opt_image_radial_bspline,
            opt_image_rolling_shutter,
            f: base.focal_lengths().0,
            k1,
            bspline,
            pp: [cx, cy],
            trend: None,
            reach_px: 0.0,
        }
    }

    /// Whether any per-image parameter of this camera is released.
    fn releases_image(&self) -> bool {
        self.opt_image_f || self.opt_image_pp || self.releases_correction()
    }

    /// Whether this camera releases a radial correction or rolling-shutter
    /// rates per image.
    fn releases_correction(&self) -> bool {
        self.opt_image_radial_bspline || self.opt_image_rolling_shutter
    }

    /// Which of an image's [`IMG_PARAMS`] adjustment parameters this camera
    /// releases: the log focal scale, `a_x`, `a_y`, `e_0`, `e_1`, `ωx`, `ωy`,
    /// `ωz`.
    fn image_releases(&self) -> [bool; IMG_PARAMS] {
        let (f, pp) = (self.opt_image_f, self.opt_image_pp);
        let (e, rs) = (
            self.opt_image_radial_bspline,
            self.opt_image_rolling_shutter,
        );
        [f, pp, pp, e, e, rs, rs, rs]
    }

    /// The camera at the current state.
    fn camera(&self) -> CameraIntrinsics {
        self.at(self.f, self.k1, &self.bspline, self.pp)
    }

    /// The camera at a candidate state. Off the spline release this is
    /// exactly the scalar builder, and a fixed spline rides along inside
    /// `base` untouched; off the principal-point releases, shared and per
    /// image, the principal point rides along inside `base` the same way. A
    /// per-image principal-point release moves the shared one when the images'
    /// offsets are re-centred, so it is written here, and a per-image radial
    /// correction moves the shared spline when the images' mean correction is
    /// moved into it, so the spline is written then too.
    fn at(&self, f: f64, k1: f64, bspline: &[f64], pp: [f64; 2]) -> CameraIntrinsics {
        let camera = if self.opt_bspline || self.opt_image_radial_bspline {
            self.base.with_focal_bspline(f, bspline)
        } else {
            self.base.with_focal_k1(f, k1)
        };
        if self.opt_pp || self.opt_image_pp {
            camera.with_principal_point(pp[0], pp[1])
        } else {
            camera
        }
    }
}

/// The second-difference penalty on one camera's released spline for one
/// round: `E = w · f_ref² · Σᵢ (c_{i−1} − 2cᵢ + c_{i+1})²` over every interior
/// coefficient `i` (`1 ≤ i ≤ N − 2`, so no row reaches the two gauge-anchored
/// coefficients), with `w = SMOOTHING · rows_data / N` read through
/// [`smoothing_weight`], the camera refit's weight. Each row is a residual
/// `√w · f_ref · (c_{i−1} − 2cᵢ + c_{i+1})` in pixels, so the penalty enters the
/// normal equations as `PᵀP` and `PᵀP·c`, at the same scale as the data rows'
/// `JᵀJ` and `Jᵀr` under a cost of `Σ r²`.
///
/// Every interior row enters whether or not data reach its coefficients: a
/// coefficient the solve moves without data support is placed by its rows
/// alone, as the smoothest continuation of its supported neighbours.
///
/// `f_ref` is the camera's focal at the start of the round, so the penalty is
/// exactly quadratic in the coefficients and has no focal column, and the cost
/// the damping ladder compares is one function for the whole round.
struct SplinePenalty {
    /// The camera whose spline this is.
    cam: usize,
    /// The slot of the spline's first coefficient in the reduced system.
    slot: usize,
    /// The spline's coefficient count `N`.
    n_coeffs: usize,
    /// `w · f_ref²`, the squared weight of each row.
    scale: f64,
    /// Under [`SplineTrendOptions`], the penalty's whole quadratic form `Q`
    /// over the coefficients (`N × N`), built by [`Self::set_trend`]: the cost
    /// is `cᵀQc`, in place of the second-difference rows on `c`. Set at the
    /// round's first linearization, where the data diagonal it reads is
    /// known.
    trend: Option<DMatrix<f64>>,
}

impl SplinePenalty {
    /// The penalty of camera `cam`'s released spline of `n_coeffs`
    /// coefficients starting at reduced-system slot `slot`, for a round with
    /// `n_obs` kept observations of that camera and focal `f_ref` at its start.
    /// `None` when the spline has no interior coefficient (`n_coeffs < 3`).
    fn for_round(
        cam: usize,
        slot: usize,
        n_coeffs: usize,
        f_ref: f64,
        n_obs: usize,
    ) -> Option<Self> {
        if n_coeffs < 3 {
            return None;
        }
        Some(Self {
            cam,
            slot,
            n_coeffs,
            scale: smoothing_weight(2 * n_obs, n_coeffs) * f_ref * f_ref,
            trend: None,
        })
    }

    /// The interior coefficients `i`, each with its row `(i − 1, i, i + 1)`.
    fn rows(&self) -> std::ops::Range<usize> {
        1..self.n_coeffs - 1
    }

    /// The penalty at coefficients `c`.
    fn cost(&self, c: &[f64]) -> f64 {
        if let Some(q) = &self.trend {
            let c = DVector::from_column_slice(c);
            return c.dot(&(q * &c));
        }
        self.scale
            * self
                .rows()
                .map(|i| (c[i - 1] - 2.0 * c[i] + c[i + 1]).powi(2))
                .sum::<f64>()
    }

    /// Replaces the penalty with the trend regularization of `opts`, read off
    /// the spline's data diagonal `data_diag` (one entry per coefficient, from
    /// the data alone) at the round's first linearization.
    ///
    /// The trend `T·t` is the weighted least-squares fit of the trend basis
    /// `T` (the coefficients of `τ²` and `τ³`) to the coefficients, each
    /// weighed by its data diagonal `dᵢ`: `t = L·c` with
    /// `L = (TᵀDT)⁻¹TᵀD`, so the well-supported coefficients decide it. The
    /// residual is `r = P·c` with `P = I − T·L`, and the penalty is
    /// `rᵀ(W + s·ΔᵀΔ)r = cᵀQc`, `Q = Pᵀ(W + s·ΔᵀΔ)P`, with `W` the diagonal
    /// of [`trend_weight`] and `s·ΔᵀΔ` the second-difference rows at
    /// [`Self::scale`]. With no supported coefficient, or too few to fit the
    /// trend to, the second-difference penalty is left as it is.
    fn set_trend(&mut self, data_diag: &[f64], opts: SplineTrendOptions) {
        let n = self.n_coeffs;
        let d: Vec<f64> = data_diag.iter().map(|&d| d.max(0.0)).collect();
        let d_ref = d.iter().copied().fold(0.0, f64::max);
        if !(d_ref > 0.0 && d_ref.is_finite()) {
            return;
        }
        // `radial_bspline_insertion`'s columns are `3τ²(1 − τ)` and `τ³`, which
        // span `τ²` and `τ³`; `τ² = col₀/3 + col₁`.
        let k = radial_bspline_insertion(n);
        let trend = if opts.cubic {
            DMatrix::from_fn(n, 2, |i, a| k[i][a])
        } else {
            DMatrix::from_fn(n, 1, |i, _| k[i][0] / 3.0 + k[i][1])
        };
        let dw = DMatrix::from_diagonal(&DVector::from_column_slice(&d));
        let Some(fit) = (trend.transpose() * &dw * &trend).try_inverse() else {
            return;
        };
        let projection = DMatrix::<f64>::identity(n, n) - &trend * (fit * trend.transpose() * &dw);
        let t = opts.support_weight * d_ref;
        let mut a = DMatrix::from_diagonal(&DVector::from_iterator(
            n,
            d.iter().map(|&di| trend_weight(di, t)),
        ));
        for i in self.rows() {
            let mut row = DVector::<f64>::zeros(n);
            row[i - 1] = 1.0;
            row[i] = -2.0;
            row[i + 1] = 1.0;
            a.ger(self.scale, &row, &row, 1.0);
        }
        let q = projection.transpose() * a * projection;
        if !q.iter().all(|v| v.is_finite()) {
            return;
        }
        // Symmetrize against rounding.
        self.trend = Some((&q + q.transpose()) * 0.5);
    }

    /// Adds the penalty's `PᵀP` to `h` and `PᵀP·c` to `g`, at coefficients `c`.
    fn accumulate(&self, c: &[f64], h: &mut DMatrix<f64>, g: &mut DVector<f64>) {
        if let Some(q) = &self.trend {
            let n = self.n_coeffs;
            let cv = DVector::from_column_slice(c);
            let qc = q * cv;
            for a in 0..n {
                g[self.slot + a] += qc[a];
                for b in 0..n {
                    h[(self.slot + a, self.slot + b)] += q[(a, b)];
                }
            }
            return;
        }
        const STENCIL: [f64; 3] = [1.0, -2.0, 1.0];
        for i in self.rows() {
            let r = c[i - 1] - 2.0 * c[i] + c[i + 1];
            for (a, sa) in STENCIL.iter().enumerate() {
                let ia = self.slot + i - 1 + a;
                g[ia] += self.scale * sa * r;
                for (b, sb) in STENCIL.iter().enumerate() {
                    h[(ia, self.slot + i - 1 + b)] += self.scale * sa * sb;
                }
            }
        }
    }
}

/// Whether a released spline's coefficients move in a linearization whose
/// data diagonal over them is `data_diag`: when at least two are supported (a
/// positive data diagonal, from the data alone). Two supported coefficients
/// are the fewest that anchor the linear continuation the penalty extends past
/// them, so the penalty then places every unsupported coefficient. With fewer,
/// it would place them relative to at most one value the data hold, so the
/// spline is held for that linearization.
fn spline_anchored(data_diag: &[f64]) -> bool {
    data_diag.iter().filter(|&&d| d > 0.0).count() >= 2
}

/// The pull toward the trend on a coefficient with data diagonal `d`, for the
/// threshold `t = κ·d_ref`: `t/(1 + d/t)³`. A coefficient with much less data
/// than `t` is pulled with weight `t` and placed by the trend; at `d = t` the
/// weight is `t/8`, and past it the weight falls as `t⁴/d³`, so its share of
/// the coefficient's curvature, `w/d`, falls as `(t/d)⁴`.
fn trend_weight(d: f64, t: f64) -> f64 {
    t / (1.0 + d / t).powi(3)
}

/// How one round's Levenberg–Marquardt solve ended, as
/// [`RoundReport::end`] reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundEnd {
    /// Two accepted full steps in a row each improved the cost by less than
    /// `1e-8` relative, or a damping ladder, run until its full steps changed
    /// nothing or it reached the largest damping, found no downhill step and
    /// none of its rungs had to hold a distortion.
    Converged,
    /// The poses and points settled with a camera's distortion held at its
    /// step guard: two accepted held steps in a row each improved the cost by
    /// less than `1e-8` relative, or no rung of a ladder in which some rung
    /// held a distortion found a downhill step. Not converged: the full step
    /// is one the guard forbids, and after two accepted held steps a shorter
    /// one, which the round does not try, can still lower the cost.
    SettledAtGuard,
    /// The iteration budget ran out, or the solve was cancelled.
    Stopped,
}

/// One round of a solve, as [`BundleAdjustment::rounds`] reports it: the
/// figures the round reports live through its [`Progress`] values, kept for a
/// caller that reads the result rather than the run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundReport {
    /// How the round's Levenberg–Marquardt solve ended.
    pub end: RoundEnd,
    /// The observations the round kept and solved over
    /// ([`KEPT_VALUE`]).
    pub kept_observations: usize,
    /// The noise level the round weighed its per-image prior at, px
    /// ([`NOISE_VALUE`]): the gated RMS of its kept residuals at the state it
    /// started from, or its loss scale where those measure no level. `None`
    /// where no camera of the solve releases a per-image parameter, so the
    /// round weighs no prior.
    pub sigma_px: Option<f64>,
    /// The cost the round's damping ladder compared before its first
    /// iteration, px² ([`COST_VALUE`]: the robust data cost over the kept
    /// observations at the round's loss scale, the per-image prior with its
    /// mean holds, and the released splines' penalty).
    pub start_cost: f64,
    /// The same cost at the state the round ended at: the cost of the last
    /// step it accepted, which is the last value it reported as
    /// [`COST_VALUE`], so a cancelled iteration does not change it. It is never
    /// above `start_cost` but where a trend-regularized spline is released,
    /// whose penalty the first iteration restates after `start_cost` is read;
    /// a first iteration cancelled after that restatement leaves the restated
    /// cost here, which the round did not report as [`COST_VALUE`]. Two
    /// rounds' costs are not comparable: each is over its own kept
    /// observations at its own loss scale.
    pub cost: f64,
}

/// A candidate step's lens state, as the step guards read it.
enum LensStep {
    /// Every camera's candidate passes its guards: the candidate focals, `k1`s,
    /// splines (`None` for a camera whose spline does not move) and principal
    /// points.
    Admissible(Vec<f64>, Vec<f64>, Vec<Option<Vec<f64>>>, Vec<[f64; 2]>),
    /// The cameras, not yet held, whose finite distortion step fails its
    /// guard. Every focal and principal point passed.
    Inadmissible(Vec<usize>),
    /// A focal that is not finite and above `1e-6`, a principal point that is
    /// not finite or lies off the image, a distortion step that is not finite,
    /// or a held `k1` that the candidate focal folds: the whole step is
    /// rejected.
    Rejected,
}

/// What one round's solve reads for the per-image release.
struct ImageRound<'a> {
    /// Each camera's prior widths for the round.
    widths: &'a [ImagePriorWidths],
    /// The noise level `σ_n` the prior is weighed at, px: the prior's weight on
    /// a deviation `d` of width `σ` is `σ_n²·d²/σ²`, in the units of the data's
    /// `Σ r²`.
    sigma_n: f64,
    /// How far each component of an image's adjustment may be from zero, in the
    /// order of [`IMG_PARAMS`]; infinite for no bound.
    bounds: [f64; IMG_PARAMS],
}

/// What one round's solve hands back besides how it ended: its costs, and what
/// the per-image release reads.
#[derive(Debug, Default)]
struct ImageRoundResult {
    /// The cost the ladder compared before the first iteration
    /// ([`RoundReport::start_cost`]).
    start_cost: f64,
    /// The cost of the last step the ladder accepted ([`RoundReport::cost`]).
    cost: f64,
    /// The images the round solved, by image index: the posed images with a
    /// kept observation, in index order.
    images: Vec<usize>,
    /// Per image of `images`, the inverse of its data-only block of the
    /// reduced system at the round's last linearisation (the points eliminated,
    /// no prior, no damping), over the adjustment slots its camera releases, in
    /// the order of [`IMG_PARAMS`], and zero in a slot its camera does not
    /// release or that ended at its bound. Multiplied by `σ_n²` it is the
    /// adjustments' covariance with every other image and the shared camera
    /// held. `None` where the block is not positive definite, or the camera
    /// releases nothing per image.
    inv_info: Vec<Option<ImageParamsMatrix>>,
    /// The prior's and the mean holds' cost at the state the round ended at,
    /// in the units of the data's `Σ r²` (weighed at the round's `σ_n²`).
    prior_cost: f64,
    /// The released splines' penalty at the state the round ended at, px².
    spline_penalty: f64,
    /// Whether the round wrote its state back: `false` only where a
    /// cancellation stopped it before it accepted a step, which leaves the
    /// poses, the points and the adjustments as the round was handed them.
    moved: bool,
}

/// Component `k` of an adjustment in the order of an image's adjustment slots
/// ([`IMG_PARAMS`]): the log focal scale `ln(1 + s)`, `a_x`, `a_y`, the radial
/// correction `e_0`, `e_1`, and the rolling-shutter rates `ωx`, `ωy`, `ωz`.
#[inline]
fn adj_component(a: &IntrinsicAdjustment, k: usize) -> f64 {
    match k {
        0 => log_focal_scale(a.focal),
        1 => a.principal_point[0],
        2 => a.principal_point[1],
        3 | 4 => a.radial_bspline[k - 3],
        _ => a.rolling_shutter[k - 5],
    }
}

/// Sets component `k` of an adjustment ([`adj_component`]) to `x`, storing the
/// focal scale `s = exp(x) − 1` of a log focal scale.
fn set_adj_component(a: &mut IntrinsicAdjustment, k: usize, x: f64) {
    match k {
        0 => a.focal = x.exp_m1(),
        1 | 2 => a.principal_point[k - 1] = x,
        3 | 4 => a.radial_bspline[k - 3] = x,
        _ => a.rolling_shutter[k - 5] = x,
    }
}

/// The adjustment component `k` of [`IMG_PARAMS`] belongs to, and which of that
/// adjustment's components it is.
fn param_kind(k: usize) -> (ImageAdjustmentParameter, usize) {
    match k {
        0 => (ImageAdjustmentParameter::Focal, 0),
        1 | 2 => (ImageAdjustmentParameter::PrincipalPoint, k - 1),
        3 | 4 => (ImageAdjustmentParameter::RadialBspline, k - 3),
        _ => (ImageAdjustmentParameter::RollingShutter, k - 5),
    }
}

/// How close to its bound, as a fraction of it, an adjustment counts as at it:
/// far over the rounding of the focal scale's trip through its logarithm, and
/// far under any step that matters.
const AT_BOUND_TOLERANCE: f64 = 1e-9;

/// Whether an adjustment component `x` is at its bound `±bound`: `Some(true)`
/// at the upper end, `Some(false)` at the lower, `None` inside. A value past
/// an end is at it.
fn at_bound(x: f64, bound: f64) -> Option<bool> {
    (x.abs() >= bound * (1.0 - AT_BOUND_TOLERANCE)).then_some(x > 0.0)
}

/// Moves each component of `a` that `released` marks and that lies outside its
/// interval `±bounds[k]` to the nearer end. A component inside keeps its bits.
///
/// Returns whether any component moved.
fn project_into_bounds(
    a: &mut IntrinsicAdjustment,
    released: [bool; IMG_PARAMS],
    bounds: &[f64; IMG_PARAMS],
) -> bool {
    let mut moved = false;
    for k in (0..IMG_PARAMS).filter(|&k| released[k]) {
        let x = adj_component(a, k);
        // One at its bound to rounding is left as it is, so that a value read
        // through the logarithm does not change on every reading.
        if x.abs() > bounds[k] * (1.0 + AT_BOUND_TOLERANCE) {
            set_adj_component(a, k, bounds[k].copysign(x));
            moved = true;
        }
    }
    moved
}

/// The pose, near `pose`, at which an image read through `to` projects its
/// points most nearly where it projects them at `pose` read through `from`:
/// what an image takes when its adjustment is moved into its interval, so that
/// the move does not displace its observations.
///
/// `points` are the image's points, each with whether it is a direction. First
/// the rotation alone is changed, by the least rotation that takes the mean ray
/// of the projections under `to` onto the mean ray `to` reads at their old
/// pixels, which is nearly all of what a principal point moves. Then, where at
/// least six finite points are read, the whole pose is refined onto the old
/// pixels by least squares, which a focal's change needs. The pose returned is
/// the one of the three, `pose` itself included, that displaces the projections
/// least. It reads no observed pixel, so a wrong observation has no say in it.
fn pose_keeping_projections(
    from: &CameraIntrinsics,
    to: &CameraIntrinsics,
    points: &[(Vector3<f64>, bool)],
    pose: (UnitQuaternion<f64>, Vector3<f64>),
) -> (UnitQuaternion<f64>, Vector3<f64>) {
    let camera_point = |&(x, dir): &(Vector3<f64>, bool), (q, t): &(UnitQuaternion<f64>, _)| {
        let rot = q * x;
        if dir {
            rot
        } else {
            rot + t
        }
    };
    // The points that project at the start, with their pixels there.
    let rows: Vec<_> = points
        .iter()
        .filter_map(|p| {
            let c = camera_point(p, &pose);
            if !(from.model.needs_ray_path() || c.z < 0.0) {
                return None;
            }
            let (u, v) = from.ray_to_pixel([c.x, c.y, c.z])?;
            (u.is_finite() && v.is_finite()).then_some((p, [u, v]))
        })
        .collect();
    let displacement = |pose: &(UnitQuaternion<f64>, Vector3<f64>)| -> f64 {
        rows.iter()
            .map(|(p, uv)| {
                let c = camera_point(p, pose);
                to.ray_to_pixel([c.x, c.y, c.z])
                    .map_or(INVALID_RESIDUAL.powi(2), |(u, v)| {
                        (u - uv[0]).powi(2) + (v - uv[1]).powi(2)
                    })
            })
            .sum()
    };
    let mut now = Vector3::zeros();
    let mut then = Vector3::zeros();
    for (p, uv) in &rows {
        let Some(ray) = to.pixel_to_ray(uv[0], uv[1]).map(Vector3::from) else {
            continue;
        };
        let c = camera_point(p, &pose);
        if ray.iter().chain(c.iter()).all(|v| v.is_finite()) && c.norm() > 0.0 {
            now += c.normalize();
            then += ray.normalize();
        }
    }
    let (Some(now), Some(then)) = (now.try_normalize(1e-9), then.try_normalize(1e-9)) else {
        return pose;
    };
    let turn = least_rotation_between(&now, &then, &Vector3::y());
    let turn = UnitQuaternion::from_matrix(&turn);
    let turned = (turn * pose.0, turn * pose.1);
    let mut candidates = vec![pose, turned];
    let (uv, xyz): (Vec<[f64; 2]>, Vec<[f64; 3]>) = rows
        .iter()
        .filter(|(p, _)| !p.1)
        .map(|(p, uv)| (*uv, [p.0.x, p.0.y, p.0.z]))
        .unzip();
    if uv.len() >= 6 {
        let refined =
            refine_absolute_pose(to, &uv, &xyz, &turned.0, &turned.1, 0, 1.0, f64::INFINITY);
        candidates.push((refined.rotation, refined.translation));
    }
    candidates
        .into_iter()
        .map(|p| (displacement(&p), p))
        .filter(|(d, _)| d.is_finite())
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(pose, |(_, p)| p)
}

/// How far one free slot of the reduced system may step: an image's
/// adjustment component inside its interval, from its value now to each end.
#[derive(Clone, Copy, Debug)]
struct StepLimit {
    /// The slot.
    slot: usize,
    /// The step to the lower end, not positive but for rounding.
    lo: f64,
    /// The step to the upper end, not negative but for rounding.
    hi: f64,
}

/// Solves the damped reduced system `S·δ = −g` with each step of `limits` kept
/// within its limits, by an active set: where the solution takes a slot past
/// a limit, the slot's step is fixed at the limit, its column times that step
/// moves to the right-hand side, the slot is pinned, and the system is solved
/// again, until no other slot crosses. The slots that remain therefore take the
/// step of the system with those held at their bounds, rather than one computed
/// as though they could move further.
///
/// Each solve fixes at least one more slot, so there are at most as many as
/// limits plus one. A slot fixed here is not let go again within the call: the
/// next iteration's gradient decides that. `s`, whose lower triangle alone is
/// read, and `g` are left with the fixed slots pinned. Where no slot
/// crosses, the solution is [`solve_reduced`]'s to the bit.
///
/// Returns the step and how many solves were added to the first; `Ok(None)`
/// where a system is singular, and [`Cancelled`] when `progress` was cancelled.
fn solve_reduced_in_bounds(
    s: &mut DMatrix<f64>,
    g: &mut DVector<f64>,
    limits: &[StepLimit],
    progress: &Progress<'_>,
) -> Result<Option<(DVector<f64>, usize)>, Cancelled> {
    let mut free: Vec<StepLimit> = limits.to_vec();
    let mut fixed: Vec<(usize, f64)> = Vec::new();
    let mut added = 0;
    loop {
        let Some(mut delta) = solve_reduced(s, g, progress)? else {
            return Ok(None);
        };
        let before = fixed.len();
        free.retain(|l| {
            let step = delta[l.slot];
            let limit = if step > l.hi {
                l.hi
            } else if step < l.lo {
                l.lo
            } else {
                return true;
            };
            fixed.push((l.slot, limit));
            false
        });
        if fixed.len() == before {
            for &(slot, step) in &fixed {
                delta[slot] = step;
            }
            return Ok(Some((delta, added)));
        }
        for &(slot, step) in &fixed[before..] {
            fix_slot_step(s, g, slot, step);
        }
        added += 1;
    }
}

/// The radial-correction and rolling-shutter slots `k` of an image's
/// [`IMG_PARAMS`] parameters that `released` marks.
fn released_corrections(released: [bool; IMG_PARAMS]) -> impl Iterator<Item = usize> {
    (IMG_ADJ_COLS..IMG_PARAMS).filter(move |&k| released[k])
}

/// The weight `σ_n²/σ²` of each of an image's [`IMG_PARAMS`] parameters under
/// a camera's prior widths `w` (`[focal, principal point, radial correction,
/// rolling shutter]` as weights, one per kind).
#[inline]
fn param_weight(weights: &[f64; 4], k: usize) -> f64 {
    match k {
        0 => weights[0],
        1 | 2 => weights[1],
        3 | 4 => weights[2],
        _ => weights[3],
    }
}

/// The mean holds' cost on the compact adjustments `adj`: per camera and per
/// radial-correction and rolling-shutter component it releases, `w_h·(x̄ − x̄₀)²`
/// over its images `cam_imgs[j]`, with `x̄₀` the mean the round started from,
/// `hold_start[j][k]`, and `w_h = σ_n²/MEAN_HOLD_WIDTH²`.
fn mean_hold_cost(
    lenses: &[Lens<'_>],
    cam_imgs: &[Vec<usize>],
    hold_start: &[[f64; IMG_PARAMS]],
    w_hold: f64,
    adj: &[IntrinsicAdjustment],
) -> f64 {
    let mut cost = 0.0;
    for (j, imgs) in cam_imgs.iter().enumerate() {
        if imgs.is_empty() {
            continue;
        }
        let n = imgs.len() as f64;
        let released = lenses[j].image_releases();
        for k in released_corrections(released) {
            let mean = imgs.iter().map(|&c| adj_component(&adj[c], k)).sum::<f64>() / n;
            cost += w_hold * (mean - hold_start[j][k]).powi(2);
        }
    }
    cost
}

/// The prior's cost on the compact adjustments `adj`: per camera with a
/// per-image release, `w·Σ (x_i − x̄)²` over its images `cam_imgs[j]` for each
/// released parameter (the focal as its log scale, [`adj_component`]), with
/// `w = σ_n²/σ²`.
fn image_prior_cost(
    lenses: &[Lens<'_>],
    cam_imgs: &[Vec<usize>],
    weights: &[[f64; 4]],
    adj: &[IntrinsicAdjustment],
) -> f64 {
    let mut cost = 0.0;
    for (j, imgs) in cam_imgs.iter().enumerate() {
        if imgs.len() < 2 {
            continue;
        }
        let n = imgs.len() as f64;
        let [w_f, w_pp, ..] = weights[j];
        if lenses[j].opt_image_f {
            let mean = imgs.iter().map(|&c| adj_component(&adj[c], 0)).sum::<f64>() / n;
            cost += w_f
                * imgs
                    .iter()
                    .map(|&c| (adj_component(&adj[c], 0) - mean).powi(2))
                    .sum::<f64>();
        }
        if lenses[j].opt_image_pp {
            for axis in 0..2 {
                let mean = imgs
                    .iter()
                    .map(|&c| adj[c].principal_point[axis])
                    .sum::<f64>()
                    / n;
                cost += w_pp
                    * imgs
                        .iter()
                        .map(|&c| (adj[c].principal_point[axis] - mean).powi(2))
                        .sum::<f64>();
            }
        }
        let released = lenses[j].image_releases();
        for k in released_corrections(released) {
            let w = param_weight(&weights[j], k);
            let mean = imgs.iter().map(|&c| adj_component(&adj[c], k)).sum::<f64>() / n;
            cost += w * imgs
                .iter()
                .map(|&c| (adj_component(&adj[c], k) - mean).powi(2))
                .sum::<f64>();
        }
    }
    cost
}

/// The cameras a round's observations are read through at the shared cameras
/// `cams`: `cams` themselves, then entry `cams.len() + r` as camera
/// `view_camera[cams.len() + r]` with `view_adjustment[r]` applied, its
/// rolling-shutter rates read on that camera's entry of `scanlines`. Borrowed
/// when no entry is adjusted, so a solve with no adjustment reads the cameras
/// it always did.
fn entries_at<'c>(
    cams: &'c [CameraIntrinsics],
    scanlines: &[Option<RollingShutterScanlines>],
    view_camera: &[usize],
    view_adjustment: &[IntrinsicAdjustment],
) -> Cow<'c, [CameraIntrinsics]> {
    if view_adjustment.is_empty() {
        return Cow::Borrowed(cams);
    }
    let mut out = cams.to_vec();
    out.extend(
        view_adjustment
            .iter()
            .zip(&view_camera[cams.len()..])
            .map(|(a, &j)| cams[j].with_adjustment(a, scanlines[j])),
    );
    Cow::Owned(out)
}

/// Pins `slot` of a reduced system: an identity row and column and a zero
/// gradient entry, so the slot solves to zero and holds its value.
fn pin_slot(s: &mut DMatrix<f64>, g: &mut DVector<f64>, slot: usize) {
    s.row_mut(slot).fill(0.0);
    s.column_mut(slot).fill(0.0);
    s[(slot, slot)] = 1.0;
    g[slot] = 0.0;
}

/// Fixes the step of `slot` at `step` in a reduced system `S·δ = −g` of which
/// the lower triangle is valid: its column times the step moves to the
/// right-hand side, and the slot is pinned. The system then solves for the
/// other slots' steps given that one; its own solution at `slot` is zero, and
/// the caller writes `step` there.
fn fix_slot_step(s: &mut DMatrix<f64>, g: &mut DVector<f64>, slot: usize, step: f64) {
    for r in 0..g.len() {
        let entry = if r >= slot {
            s[(r, slot)]
        } else {
            s[(slot, r)]
        };
        g[r] += entry * step;
    }
    pin_slot(s, g, slot);
}

/// The summed penalty of `penalties` with each camera's coefficients read
/// through `spline_of`.
fn penalty_cost<'a>(penalties: &[SplinePenalty], spline_of: impl Fn(usize) -> &'a [f64]) -> f64 {
    penalties.iter().map(|p| p.cost(spline_of(p.cam))).sum()
}

/// One robust sparse LM solve over the kept observations with mixed finite
/// and direction points. Direction points use 2-DOF tangent-plane parameters
/// stored in the first two slots of the uniform 3-wide point block (the third
/// slot carries exact zeros and is pinned at the Schur inversion); images
/// whose kept observations carry no translation Jacobian have their
/// translation slots pinned in the reduced system, which leaves their centres
/// where they are for the round.
///
/// `cons` carries the point constraints. A ranged point at a finite distance takes
/// the same 2-DOF tangent parameters as a direction -- its state here IS that
/// direction, its position `O(pose) + r·d` resolved wherever a position is
/// wanted -- with its Jacobian block scaled by the distance and its reference
/// cameras' own blocks accumulated alongside the observing camera's. A held
/// point takes no point block, no Schur block and no update, so it comes back
/// exactly as it went in.
///
/// `anchors`, under [`FreePointPolicy::cross`], holds one anchor per point,
/// and every free point in the solve with a finite anchor is solved in inverse
/// depth about it: a unit direction `u` in its tangent plane and `ρ ≥ 0`, three
/// slots like a finite point's, with the point at `a + u/ρ`. A step that would
/// take `ρ` below zero stops it at zero, and a point already at zero whose
/// gradient asks for a negative `ρ` has its `ρ` slot pinned for that
/// iteration, so it steps in `u` alone. The point is handed in and back in the
/// arrays' own representation: a position where `ρ > 0` and the direction `u`
/// where `ρ = 0`, which is what `is_dir` is updated to say. An image's
/// translation is pinned for an iteration in which none of its kept
/// observations carries a translation column, which an inverse-depth point at
/// `ρ = 0` does not.
///
/// A released spline is regularized by a [`SplinePenalty`] over all its
/// interior coefficients, fixed for the round. Its rows are added to the camera
/// block after the data and before the damping, and its value to the cost the
/// damping ladder compares. A coefficient no kept observation supports, here
/// or at the round's first linearization, is placed by those rows; one that
/// loses its support within the round keeps its value until the next. The
/// support test reads the data alone, and a spline with fewer than two
/// supported coefficients in a linearization is held there
/// ([`spline_anchored`]).
///
/// A candidate step whose only fault is a camera's distortion (a `k1` that
/// folds the imaged field, or a spline that breaks monotonicity) is solved
/// again at the same damping with that camera's distortion slots pinned, so
/// the focal, the principal point, the poses and the points still move. Only a
/// step that fails with the distortion held, whose focal or distortion is not
/// finite, or whose principal point is not finite or lies off the image, is
/// rejected whole and re-damped.
///
/// Each component of a released image adjustment stays within
/// [`ImageRound::bounds`] of zero, by an active set. In each iteration a
/// component at its bound whose gradient points out of the interval is pinned
/// as a slot its camera does not release is, and a step that would take
/// another across its bound is solved again with that one fixed at it
/// ([`solve_reduced_in_bounds`]), so one image at its bound neither rejects nor
/// shortens the others' steps. The adjustments are handed in within their
/// bounds.
///
/// Returns how the round ended: [`RoundEnd::Converged`],
/// [`RoundEnd::SettledAtGuard`] (said on `progress`, naming the held
/// cameras), or [`RoundEnd::Stopped`] on `max_iters` or a cancellation.
///
/// The reduced system opens with one lens block per camera,
/// `[f_j, k1_j, (c_j,0..c_j,N_j−1), cx_j, cy_j | …]`, then the poses. `lenses`
/// carries each camera's state in and its solved state out. A camera none of
/// whose images has a kept observation in this round has its whole block pinned
/// and comes back exactly as it went in.
///
/// `CAM_COLS` selects the per-observation camera-block width:
/// [`BASE_CAM_COLS`] for every solve in which no camera releases a spline or a
/// principal point (the original layout, byte for byte), [`BSPLINE_CAM_COLS`]
/// when a spline is released — a camera whose spline is released then carries
/// one slot per coefficient in its block (`4 + N_j`, still dynamic) while each
/// observation's block stays compile-time sized at the spline's local support —
/// and [`BASE_PP_CAM_COLS`] or [`BSPLINE_PP_CAM_COLS`] when, besides, a
/// principal point is. The lens block holds its `cx` and `cy` slots whatever
/// the width; an instantiation without their columns leaves them pinned.
///
/// `progress` counts the iterations, names the stages inside one of them at the
/// detail level, reports the cost the ladder compares as [`COST_VALUE`] once
/// before the first iteration and once at the end of each, and is polled at the
/// top of each iteration and of each damping-ladder rung, every
/// [`reduced_system::CANCEL_POLL_POINTS`] points inside the Schur elimination,
/// and before each panel of the reduced system's factorization
/// ([`solve_reduced`]). Each of those is a point where this
/// solve holds a consistent state, since a candidate step is only ever written
/// once it has improved the cost. A cancellation inside an iteration ends it
/// with no step taken and no cost reported, and the round as
/// [`RoundEnd::Stopped`], never as a ladder that found no downhill step. A
/// stopped solve scatters back what the last accepted step left, which is what
/// it would have returned had the budget run out there; one stopped before it
/// accepted a step writes nothing back, so the state it was handed comes back
/// bit for bit.
///
/// The linearization, the normal equations ([`camera_normal_equations`]),
/// the Schur elimination ([`eliminate_points`]), the factorization, the
/// back-substitution and the cost run in parallel, and each gives the same
/// result whatever the thread count, so the solve does too.
#[allow(clippy::too_many_arguments)]
fn solve_lm<const CAM_COLS: usize>(
    lenses: &mut [Lens<'_>],
    image_camera: &[u32],
    adjustments: &mut [IntrinsicAdjustment],
    image_round: Option<&ImageRound<'_>>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    is_dir: &mut [bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    kept: &[usize],
    cons: &Constraints,
    anchors: Option<&[Vector3<f64>]>,
    loss_scale: f64,
    max_iters: usize,
    protected: Option<&[bool]>,
    protected_loss_scale: f64,
    progress: &Progress<'_>,
) -> (RoundEnd, ImageRoundResult) {
    // The spline instantiation is selected by width; the solve requests
    // it exactly when some camera releases a well-formed spline.
    debug_assert!(
        CAM_COLS == BSPLINE_CAM_COLS
            || CAM_COLS == BSPLINE_PP_CAM_COLS
            || CAM_COLS == BSPLINE_IMG_CAM_COLS
            || CAM_COLS == BSPLINE_CORR_CAM_COLS
            || lenses.iter().all(|l| !l.opt_bspline),
        "a released spline needs the spline instantiation"
    );
    debug_assert!(
        carries_pp_cols(CAM_COLS) || lenses.iter().all(|l| !l.opt_pp),
        "a released principal point needs an instantiation with its columns"
    );
    debug_assert!(
        lenses.iter().all(|l| !(l.opt_bspline && l.opt_k1)),
        "opt_k1 and opt_bspline live on different models"
    );
    // The per-image columns, and the slots each image's block carries for
    // them, only in the instantiations a per-image release selects.
    let image_cols = carries_image_cols(CAM_COLS);
    let img_cols = image_block_cols(CAM_COLS);
    let pose_c = CAM_COLS - img_cols;
    debug_assert!(
        image_cols || lenses.iter().all(|l| !l.releases_image()),
        "a per-image release needs an instantiation with its columns"
    );
    debug_assert!(
        carries_correction_cols(CAM_COLS) || lenses.iter().all(|l| !l.releases_correction()),
        "a per-image correction needs an instantiation with its columns"
    );
    debug_assert!(
        !image_cols || (image_round.is_some() && !adjustments.is_empty()),
        "a per-image release needs its prior and every image's adjustment"
    );
    let n_cam = lenses.len();
    // Each camera's scanlines setting, which its images' rolling-shutter rates
    // are read on.
    let scanlines: Vec<Option<RollingShutterScanlines>> =
        lenses.iter().map(|l| l.scanlines).collect();
    // Each camera's spline shape where its spline is released, and where its
    // lens block starts in the reduced system.
    let shapes: Vec<(usize, f64, SplineRadial)> = lenses
        .iter()
        .map(|l| match l.base.model.radial_spline() {
            Some((_, d_max, radial)) if l.opt_bspline => (l.bspline.len(), d_max, radial),
            _ => (0, 0.0, SplineRadial::IncidenceAngle),
        })
        .collect();
    let mut slot0 = Vec::with_capacity(n_cam);
    let mut n_shared = 0usize;
    for &(n_coeffs, _, _) in &shapes {
        slot0.push(n_shared);
        n_shared += lens_block_width(n_coeffs);
    }
    // Compact the images and points the kept observations touch.
    let mut img_ids: Vec<usize> = kept.iter().map(|&k| obs_img[k] as usize).collect();
    img_ids.sort_unstable();
    img_ids.dedup();
    let mut pt_ids: Vec<usize> = kept.iter().map(|&k| obs_pt[k] as usize).collect();
    pt_ids.sort_unstable();
    pt_ids.dedup();
    let n_im = img_ids.len();
    let n_pt = pt_ids.len();
    let ci_of: std::collections::HashMap<usize, usize> =
        img_ids.iter().enumerate().map(|(c, &i)| (i, c)).collect();
    let cp_of: std::collections::HashMap<usize, usize> =
        pt_ids.iter().enumerate().map(|(c, &p)| (p, c)).collect();
    let obs_ci: Vec<usize> = kept
        .iter()
        .map(|&k| ci_of[&(obs_img[k] as usize)])
        .collect();
    let obs_cp: Vec<usize> = kept.iter().map(|&k| cp_of[&(obs_pt[k] as usize)]).collect();
    // The camera of each compact image and of each kept observation, and which
    // cameras this round's observations reach at all.
    let ci_cam: Vec<usize> = img_ids.iter().map(|&i| image_camera[i] as usize).collect();
    let obs_cam: Vec<usize> = obs_ci.iter().map(|&ci| ci_cam[ci]).collect();
    let mut live = vec![false; n_cam];
    for &j in &obs_cam {
        live[j] = true;
    }
    // The entry each compact image is read through: its camera's, or, for an
    // image with an intrinsic adjustment, an entry of its own after the
    // cameras'. `view_camera` is the camera each entry belongs to, and
    // `view_adjustment` the adjustment of each entry past the cameras. With no
    // adjustment every image reads its camera's entry, as before adjustments
    // existed. An image of a camera that releases a per-image parameter has an
    // entry of its own whatever its adjustment, since the round moves it.
    let image_released: Vec<bool> = ci_cam.iter().map(|&j| lenses[j].releases_image()).collect();
    // The compact images' adjustments, which a per-image release moves; zero
    // where the caller handed none.
    let mut adj: Vec<IntrinsicAdjustment> = if adjustments.is_empty() {
        vec![IntrinsicAdjustment::default(); img_ids.len()]
    } else {
        img_ids.iter().map(|&i| adjustments[i]).collect()
    };
    let mut ci_view: Vec<usize> = ci_cam.clone();
    let mut view_camera: Vec<usize> = (0..n_cam).collect();
    // The compact image of each entry past the cameras.
    let mut view_image: Vec<usize> = Vec::new();
    if !adjustments.is_empty() {
        for (ci, a) in adj.iter().enumerate() {
            if a.is_zero() && !image_released[ci] {
                continue;
            }
            ci_view[ci] = view_camera.len();
            view_camera.push(ci_cam[ci]);
            view_image.push(ci);
        }
    }
    let views_of = |adj: &[IntrinsicAdjustment]| -> Vec<IntrinsicAdjustment> {
        view_image.iter().map(|&ci| adj[ci]).collect()
    };
    let mut view_adjustment: Vec<IntrinsicAdjustment> = views_of(&adj);
    let obs_view: Vec<usize> = obs_ci.iter().map(|&ci| ci_view[ci]).collect();
    // Each camera's images in the round, the set its prior's mean is over.
    let mut cam_imgs: Vec<Vec<usize>> = vec![Vec::new(); n_cam];
    if image_cols {
        for (ci, &j) in ci_cam.iter().enumerate() {
            if lenses[j].releases_image() {
                cam_imgs[j].push(ci);
            }
        }
    }
    // The prior's weights `σ_n²/σ²` per camera, `[focal, principal point,
    // radial correction, rolling shutter]`.
    let prior_weights: Vec<[f64; 4]> = match image_round {
        Some(r) if image_cols => r
            .widths
            .iter()
            .map(|w| {
                let s2 = r.sigma_n * r.sigma_n;
                [
                    s2 / (w.focal * w.focal),
                    s2 / (w.principal_point * w.principal_point),
                    s2 / (w.radial_bspline * w.radial_bspline),
                    s2 / (w.rolling_shutter * w.rolling_shutter),
                ]
            })
            .collect(),
        _ => vec![[0.0; 4]; n_cam],
    };
    // The mean holds: each camera's mean radial correction and mean rates over
    // its images in the round, per component, held at the value the round
    // starts from by a stiff prior of weight `σ_n²/MEAN_HOLD_WIDTH²`.
    let correction_cols = carries_correction_cols(CAM_COLS);
    let w_hold = match image_round {
        Some(r) if correction_cols => r.sigma_n * r.sigma_n / (MEAN_HOLD_WIDTH * MEAN_HOLD_WIDTH),
        _ => 0.0,
    };
    let bounds = image_round.map_or([f64::INFINITY; IMG_PARAMS], |r| r.bounds);
    let hold_start: Vec<[f64; IMG_PARAMS]> = cam_imgs
        .iter()
        .map(|imgs| {
            let mut mean = [0.0; IMG_PARAMS];
            if correction_cols && !imgs.is_empty() {
                let n = imgs.len() as f64;
                for (k, m) in mean.iter_mut().enumerate() {
                    *m = imgs.iter().map(|&c| adj_component(&adj[c], k)).sum::<f64>() / n;
                }
            }
            mean
        })
        .collect();
    let prior_cost = |adj: &[IntrinsicAdjustment]| -> f64 {
        if correction_cols {
            image_prior_cost(lenses, &cam_imgs, &prior_weights, adj)
                + mean_hold_cost(lenses, &cam_imgs, &hold_start, w_hold, adj)
        } else if image_cols {
            image_prior_cost(lenses, &cam_imgs, &prior_weights, adj)
        } else {
            0.0
        }
    };
    // Free points solved in inverse depth: the anchor of each, `None` for every
    // other point. A free point whose position sits exactly on its anchor has
    // no direction from it, and stays a position for the round.
    let cp_inverse: Vec<Option<Vector3<f64>>> = match anchors {
        None => Vec::new(),
        Some(anchors) => pt_ids
            .iter()
            .map(|&p| {
                if cons.constraint[p] != PointConstraint::Free {
                    return None;
                }
                let a = anchors[p];
                if !(a.x.is_finite() && a.y.is_finite() && a.z.is_finite()) {
                    return None;
                }
                let x = Vector3::new(points[p][0], points[p][1], points[p][2]);
                let usable = if is_dir[p] {
                    x.norm() > 0.0
                } else {
                    let n = (x - a).norm();
                    n > 0.0 && n.is_finite()
                };
                usable.then_some(a)
            })
            .collect(),
    };
    let has_inverse = cp_inverse.iter().any(Option::is_some);
    let is_inverse = |c: usize| has_inverse && cp_inverse[c].is_some();
    // A point in inverse depth is never a direction here: its `ρ` says whether
    // it is at infinity.
    let cp_dir: Vec<bool> = pt_ids
        .iter()
        .enumerate()
        .map(|(c, &p)| is_dir[p] && !is_inverse(c))
        .collect();
    // A held point owns no parameters: no point block, no Schur block, no
    // update.
    let cp_held: Vec<bool> = pt_ids.iter().map(|&p| cons.held(p)).collect();
    // A ranged point at a finite distance is parameterized like a direction --
    // two tangent DOFs -- with its Jacobian block scaled by that distance, so
    // the two families share the tangent basis, the 2×2 Schur block and the
    // normalizing update.
    let cp_distance: Vec<Option<f64>> = pt_ids.iter().map(|&p| cons.finite_distance(p)).collect();
    let cp_tangent: Vec<bool> = (0..n_pt)
        .map(|c| cp_dir[c] || cp_distance[c].is_some())
        .collect();

    // Translation observability: an image none of whose kept observations
    // carries a translation column gets its translation pinned (a direction's
    // translation Jacobian is identically zero, and so is that of a point in
    // inverse depth at `ρ = 0`, so the block would otherwise be pure zero
    // curvature in the reduced system). Without points in inverse depth this
    // is the same every iteration, and pinned for the whole round.
    let translation_support = |inv_depth: &[f64]| {
        let mut support = vec![false; n_im];
        for (kk, &ci) in obs_ci.iter().enumerate() {
            let cp = obs_cp[kk];
            let carries = if is_inverse(cp) {
                inv_depth[cp] > 0.0
            } else {
                !cp_dir[cp]
            };
            if carries {
                support[ci] = true;
            }
        }
        support
    };

    // Per-point observation lists (compact indices into `kept`).
    let mut pt_obs: Vec<Vec<usize>> = vec![Vec::new(); n_pt];
    for (kk, &cp) in obs_cp.iter().enumerate() {
        pt_obs[cp].push(kk);
    }
    // Each compact image's points, in increasing order, once each: the points
    // whose elimination writes that image's columns of the reduced system.
    let img_pts = image_points(&pt_obs, &obs_ci, n_im);
    // Each compact image's observations, in increasing order: those whose
    // normal equations write that image's columns.
    let mut img_obs: Vec<Vec<usize>> = vec![Vec::new(); n_im];
    for (kk, &ci) in obs_ci.iter().enumerate() {
        img_obs[ci].push(kk);
    }

    // Working state (compact copies). Direction rows arrive unit-normalized
    // (input normalization / re-estimation) and every accepted step
    // re-normalizes them.
    let mut fs: Vec<f64> = lenses.iter().map(|l| l.f).collect();
    let mut k1s: Vec<f64> = lenses.iter().map(|l| l.k1).collect();
    let mut bsplines: Vec<Vec<f64>> = lenses.iter().map(|l| l.bspline.clone()).collect();
    let mut pps: Vec<[f64; 2]> = lenses.iter().map(|l| l.pp).collect();
    let mut q: Vec<UnitQuaternion<f64>> = img_ids.iter().map(|&i| quats[i]).collect();
    let mut t: Vec<Vector3<f64>> = img_ids.iter().map(|&i| trans[i]).collect();
    let mut x: Vec<Vector3<f64>> = pt_ids
        .iter()
        .map(|&p| Vector3::new(points[p][0], points[p][1], points[p][2]))
        .collect();
    // The world point every camera turns about, fixed for the solve.
    let middle = scene_middle(
        &q,
        &t,
        &x,
        |cp| is_dir[pt_ids[cp]],
        obs_ci.iter().copied().zip(obs_cp.iter().copied()),
    );

    // Ranged points: their reference set, split into the images this round
    // solves and the ones it does not (a reference no kept observation touches
    // cannot move, so its centre folds into a constant). Their state is the
    // direction `d`, so the incoming position is read as one -- a caller whose
    // position does not sit at exactly `r` from the reference is snapped onto
    // the sphere the distance names.
    let cp_origin: Vec<Option<DistanceOrigin>> = pt_ids
        .iter()
        .enumerate()
        .map(|(c, &p)| {
            let distance = cp_distance[c]?;
            let mut live = Vec::new();
            let mut fixed_sum = Vector3::zeros();
            for &k in &cons.refs[p] {
                match ci_of.get(&k) {
                    Some(&ci) => live.push(ci),
                    None => fixed_sum += camera_centre(&quats[k], &trans[k]),
                }
            }
            Some(DistanceOrigin {
                live,
                fixed_sum,
                inv_k: 1.0 / cons.refs[p].len() as f64,
                distance,
            })
        })
        .collect();
    let has_ranged = cp_origin.iter().any(Option::is_some);
    // The reference origin at a candidate state.
    let origin_of = |o: &DistanceOrigin, q: &[UnitQuaternion<f64>], t: &[Vector3<f64>]| {
        let mut s = o.fixed_sum;
        for &c in &o.live {
            s += camera_centre(&q[c], &t[c]);
        }
        s * o.inv_k
    };
    // The world positions a state stands for: the state itself, except that a
    // ranged point holds its direction and sits at `O(pose) + r·d`.
    let positions = |x: &[Vector3<f64>], q: &[UnitQuaternion<f64>], t: &[Vector3<f64>]| {
        let mut out = x.to_vec();
        for (c, o) in cp_origin.iter().enumerate() {
            if let Some(o) = o {
                out[c] = origin_of(o, q, t) + o.distance * x[c];
            }
        }
        out
    };
    for (c, o) in cp_origin.iter().enumerate() {
        if let Some(o) = o {
            x[c] = (x[c] - origin_of(o, &q, &t)).normalize();
        }
    }
    // A point in inverse depth holds its unit direction from the anchor in `x`
    // and its inverse depth here: a position `X` is `u = (X − a)/‖X − a‖`,
    // `ρ = 1/‖X − a‖`, and a direction `d` is `u = d`, `ρ = 0`.
    let mut inv_depth: Vec<f64> = if has_inverse {
        vec![0.0; n_pt]
    } else {
        Vec::new()
    };
    if has_inverse {
        for (c, a) in cp_inverse.iter().enumerate() {
            let Some(a) = a else { continue };
            if is_dir[pt_ids[c]] {
                x[c] = x[c].normalize();
            } else {
                let w = x[c] - a;
                let n = w.norm();
                x[c] = w / n;
                inv_depth[c] = 1.0 / n;
            }
        }
    }
    // The scene length an inverse depth is damped by, of every image in the
    // solve, one whose translation is pinned included, and fixed at the centres
    // the solve starts from.
    let spread_sq = if has_inverse {
        let centres: Vec<Vector3<f64>> =
            q.iter().zip(&t).map(|(q, t)| camera_centre(q, t)).collect();
        centre_spread_sq(&centres)
    } else {
        0.0
    };
    // Reduced camera system: every camera's lens block, then 6 per image, or 9
    // in a solve that releases a per-image parameter. A block's two scalar
    // slots and two principal-point slots are always present (pinned when
    // unreleased) to keep the indexing uniform, its coefficient slots only
    // under its own spline release, and an image's three adjustment slots
    // likewise whenever the instantiation carries them.
    let d = n_shared + img_cols * n_im;
    // First pose slot of compact image `ci` in the reduced camera system.
    let img_slot = |ci: usize| n_shared + img_cols * ci;
    // Each camera's imaged field, as its kept observations report it: the
    // largest pixel radius from its principal point at the start of the round.
    // The `k1` step guard asks whether that camera's distorted map stays
    // monotone out to here. An adjusted image's radius is measured from its own
    // principal point and divided by its focal scale `1 + s`, so that it is
    // compared with the fold radius of the shared focal: the image folds at
    // `(1 + s)` times the shared radius.
    let mut field_r = vec![0.0f64; n_cam];
    for (kk, &k) in kept.iter().enumerate() {
        let j = obs_cam[kk];
        let [cx, cy] = lenses[j].pp;
        let v = obs_view[kk];
        let r = if v < n_cam {
            (uv[k][0] - cx).hypot(uv[k][1] - cy)
        } else {
            let a = view_adjustment[v - n_cam];
            let m = f64::from(lenses[j].base.width.min(lenses[j].base.height));
            let (cx, cy) = (cx + a.principal_point[0] * m, cy + a.principal_point[1] * m);
            (uv[k][0] - cx).hypot(uv[k][1] - cy) / (1.0 + a.focal)
        };
        field_r[j] = f64::max(field_r[j], r);
    }
    // Per-kept-observation squared loss scale: the round's scale everywhere,
    // widened by `protected_loss_scale` for protected observations.
    let s2 = loss_scale * loss_scale;
    let s2s: Vec<f64> = kept
        .iter()
        .map(|&k| match protected {
            Some(m) if m[k] => {
                let s = loss_scale * protected_loss_scale;
                s * s
            }
            _ => s2,
        })
        .collect();
    // The robust cost at a candidate state, read through the positions above.
    let cost_at = |cams: &[CameraIntrinsics],
                   view_adjustment: &[IntrinsicAdjustment],
                   q: &[UnitQuaternion<f64>],
                   t: &[Vector3<f64>],
                   x: &[Vector3<f64>],
                   inv_depth: &[f64]| {
        let owned;
        let xp: &[Vector3<f64>] = if has_ranged {
            owned = positions(x, q, t);
            &owned
        } else {
            x
        };
        robust_cost(
            &entries_at(cams, &scanlines, &view_camera, view_adjustment),
            &obs_view,
            q,
            t,
            xp,
            &cp_dir,
            &cp_inverse,
            inv_depth,
            uv,
            kept,
            &obs_ci,
            &obs_cp,
            &s2s,
        )
    };
    let mut lambda = 1e-3;
    // Runs of accepted steps that each improved the cost by less than `1e-8`
    // relative: full steps, and steps retried with a distortion held.
    let mut tiny_full = 0usize;
    let mut tiny_held = 0usize;
    let mut ending: Option<RoundEnd> = None;
    // Whether the ladder has accepted a step this round.
    let mut accepted_any = false;
    // The cameras whose distortion the latest retry held.
    let mut guard_cams: Vec<usize> = Vec::new();
    let releases_distortion =
        (0..n_cam).any(|j| live[j] && (lenses[j].opt_k1 || lenses[j].opt_bspline));
    let mut cams: Vec<CameraIntrinsics> = lenses.iter().map(Lens::camera).collect();
    // The spline penalties, fixed for the round, and the cost the ladder
    // compares: the data's plus theirs.
    let mut penalties: Vec<SplinePenalty> = (0..n_cam)
        .filter(|&j| live[j] && lenses[j].opt_bspline)
        .filter_map(|j| {
            let n_obs = obs_cam.iter().filter(|&&c| c == j).count();
            SplinePenalty::for_round(j, slot0[j] + BSPLINE_SLOT0, shapes[j].0, fs[j], n_obs)
        })
        .collect();
    let mut prev_cost = cost_at(&cams, &view_adjustment, &q, &t, &x, &inv_depth)
        + penalty_cost(&penalties, |j| &bsplines[j])
        + prior_cost(&adj);
    progress.value(COST_VALUE, prev_cost);
    let start_cost = prev_cost;
    // The latest linearisation's data-only block of each image's slots, the
    // points eliminated, for the derivation of the prior's widths, and which
    // images carried a translation column in it.
    let mut info: Vec<DMatrix<f64>> = Vec::new();
    let mut info_translation: Vec<bool> = Vec::new();
    let mut round_support: Vec<bool> = Vec::new();

    let analytic: Vec<bool> = cams
        .iter()
        .map(|c| c.model.supports_pixel_jacobian())
        .collect();
    for iter in 0..max_iters {
        // An iteration boundary is this solve's stopping point: every state
        // below is either the last accepted step's or a candidate nothing has
        // been written from.
        if progress.is_cancelled() {
            break;
        }
        progress.count(iter as u64, Some(max_iters as u64), "iteration");
        let linearise = progress.detail_phase("linearise");
        // Which images carry a translation column this iteration, and the point
        // each one turns about, in its own frame: the scene's middle, or its
        // own centre where its translation is pinned.
        let img_has_finite = translation_support(&inv_depth);
        let any_centre_held = img_has_finite.iter().any(|&h| !h);
        let pivots: Vec<Vector3<f64>> = (0..n_im)
            .map(|c| {
                if img_has_finite[c] {
                    q[c] * middle + t[c]
                } else {
                    Vector3::zeros()
                }
            })
            .collect();
        // ── Linearize at the current state ───────────────────────────────
        // Tangent bases B(d) = [b1 | b2] for the direction points, rebuilt at
        // each linearization.
        let bases: Vec<(Vector3<f64>, Vector3<f64>)> = x
            .iter()
            .zip(&cp_tangent)
            .enumerate()
            .map(|(c, (xd, &dir))| {
                if dir || is_inverse(c) {
                    tangent_basis(xd)
                } else {
                    (Vector3::zeros(), Vector3::zeros())
                }
            })
            .collect();
        // A ranged point's state is a direction; its position is where the
        // reference and the distance put it at this linearization.
        let owned_positions;
        let xp: &[Vector3<f64>] = if has_ranged {
            owned_positions = positions(&x, &q, &t);
            &owned_positions
        } else {
            &x
        };
        let blocks: Vec<ObsBlocks<CAM_COLS>> = {
            let entries = entries_at(&cams, &scanlines, &view_camera, &view_adjustment);
            let lin: Vec<LinLens<'_>> = (0..entries.len())
                .map(|v| {
                    let j = view_camera[v];
                    let (cx, cy) = entries[v].principal_point();
                    let s = if v < n_cam {
                        0.0
                    } else {
                        view_adjustment[v - n_cam].focal
                    };
                    let f_image = if v < n_cam { fs[j] } else { fs[j] * (1.0 + s) };
                    LinLens {
                        cam: &entries[v],
                        analytic: analytic[j],
                        cx,
                        cy,
                        f: fs[j],
                        f_image,
                        m: f64::from(lenses[j].base.width.min(lenses[j].base.height)),
                        opt_f: lenses[j].opt_f,
                        opt_k1: lenses[j].opt_k1,
                        opt_bspline: lenses[j].opt_bspline,
                        opt_pp: lenses[j].opt_pp,
                        opt_image_f: lenses[j].opt_image_f,
                        opt_image_pp: lenses[j].opt_image_pp,
                        opt_image_radial_bspline: lenses[j].opt_image_radial_bspline,
                        opt_image_rolling_shutter: lenses[j].opt_image_rolling_shutter,
                        scanlines: lenses[j].scanlines,
                        rho_max: lenses[j]
                            .base
                            .model
                            .radial_spline()
                            .map_or(0.0, |(_, d_max, _)| d_max),
                        n_coeffs: shapes[j].0,
                        d_max: shapes[j].1,
                        radial: shapes[j].2,
                        slot0: slot0[j],
                    }
                })
                .collect();
            let st = LinState {
                lenses: &lin,
                ci_cam: &ci_view,
                q: &q,
                t: &t,
                pivots: &pivots,
                xp,
                bases: &bases,
                cp_dir: &cp_dir,
                cp_held: &cp_held,
                cp_origin: &cp_origin,
                cp_inverse: &cp_inverse,
                inv_depth: &inv_depth,
                uv,
                n_shared,
                img_cols,
            };
            // Each observation's blocks depend on that observation alone, so
            // they are built in parallel and collected in observation order.
            kept.par_iter()
                .enumerate()
                .map(|(kk, &k)| observation_blocks(&st, k, obs_ci[kk], obs_cp[kk], s2s[kk]))
                .collect()
        };
        drop(linearise);

        // ── Accumulate the normal-equation blocks ────────────────────────
        let equations = progress.detail_phase("normal equations");
        let (mut h_cc, mut g_c) = camera_normal_equations(&blocks, &img_obs, n_shared, d);
        // Each point's block and gradient, summed over its observations in
        // observation order.
        let (mut v_pp, mut g_p): (Vec<Matrix3<f64>>, Vec<Vector3<f64>>) = pt_obs
            .par_iter()
            .map(|obs| {
                let mut v = Matrix3::zeros();
                let mut g = Vector3::zeros();
                for &a in obs {
                    let b = &blocks[a];
                    v += b.pt_j.transpose() * b.pt_j;
                    g += b.pt_j.transpose() * b.res;
                }
                (v, g)
            })
            .unzip();
        let mut w_cp: Vec<SMatrix<f64, CAM_COLS, 3>> = blocks
            .par_iter()
            .map(|b| b.cam_j.transpose() * b.pt_j)
            .collect();
        // The reference columns' own rows of `W`, parallel to `w_cp`; empty
        // unless a ranged point is in the solve.
        let w_ref: Vec<Vec<(usize, Vector3<f64>)>> = if has_ranged {
            blocks
                .par_iter()
                .map(|b| {
                    b.ref_cols
                        .iter()
                        .map(|&(ij, cj)| (ij, b.pt_j.transpose() * cj))
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        // The lens slots' curvature from the data alone: a spline coefficient
        // is supported in this linearization when it is positive, whatever the
        // penalty adds below.
        let data_diag: Vec<f64> = (0..n_shared).map(|slot| h_cc[(slot, slot)]).collect();
        // Which coefficients the round started with support for. One that
        // loses its support within the round keeps the value the round's data
        // gave it, rather than being placed by the penalty alone in the middle
        // of a step that moved its observations out of its span.
        if iter == 0 {
            round_support = data_diag.iter().map(|&d| d > 0.0).collect();
            // A trend-regularized spline's penalty reads the data diagonal, so
            // it is set here, once for the round, and the cost the ladder
            // compares is restated with it.
            for p in penalties.iter_mut() {
                if let Some(opts) = lenses[p.cam].trend {
                    let before = p.cost(&bsplines[p.cam]);
                    p.set_trend(&data_diag[p.slot..p.slot + p.n_coeffs], opts);
                    prev_cost += p.cost(&bsplines[p.cam]) - before;
                }
            }
        }
        for p in &penalties {
            p.accumulate(&bsplines[p.cam], &mut h_cc, &mut g_c);
        }
        // A point in inverse depth at the bound `ρ = 0` whose gradient asks for
        // a negative `ρ` keeps it at zero this iteration: its `ρ` column is
        // dropped, so it is eliminated as a direction is, over its two tangent
        // slots, and the camera step is not solved as though it could move
        // through infinity. A solve whose camera centres coincide holds no
        // baseline to read a depth from, only the rounding of the centres, and
        // every `ρ` in it keeps its value the same way.
        let mut cp_bound = vec![false; if has_inverse { n_pt } else { 0 }];
        if has_inverse {
            for (c, bound) in cp_bound.iter_mut().enumerate() {
                let at_bound = inv_depth[c] == 0.0 && g_p[c][2] >= 0.0;
                if !(is_inverse(c) && (spread_sq == 0.0 || at_bound)) {
                    continue;
                }
                *bound = true;
                for r in 0..3 {
                    v_pp[c][(r, 2)] = 0.0;
                    v_pp[c][(2, r)] = 0.0;
                }
                g_p[c][2] = 0.0;
                for &a in &pt_obs[c] {
                    w_cp[a].column_mut(2).fill(0.0);
                }
            }
        }

        if image_cols {
            // Each released image's own block of the reduced system from the
            // data alone, the points eliminated undamped: what the derivation
            // of the prior's widths reads its variances from. The coupling a
            // ranged point's reference columns add to an image's pose is left
            // out, being a share of another image's observation.
            let info_inputs = ImageInfoInputs {
                h_cc: &h_cc,
                image_slot0: n_shared,
                image_released: &image_released,
                pt_obs: &pt_obs,
                cp_held: &cp_held,
                v_pp: &v_pp,
                cp_tangent: &cp_tangent,
                cp_bound: &cp_bound,
                obs_ci: &obs_ci,
                pose_c,
            };
            info = if correction_cols {
                image_info_blocks::<CAM_COLS, { POSE_COLS + IMG_PARAMS }>(&info_inputs, &w_cp)
            } else {
                image_info_blocks::<CAM_COLS, { POSE_COLS + IMG_ADJ_COLS }>(&info_inputs, &w_cp)
            };
            info_translation = img_has_finite.clone();
            // The prior on each camera's images: `w·(I − 𝟏𝟏ᵀ/n)` over the
            // camera's images in the round, per released parameter, and
            // `w·(x_i − x̄)` in each image's gradient entry. Added exactly: the
            // reduced system is dense, so the coupling between a camera's
            // images costs nothing the factorization does not already pay.
            for (j, imgs) in cam_imgs.iter().enumerate() {
                if imgs.len() < 2 {
                    continue;
                }
                let n = imgs.len() as f64;
                let [w_f, w_pp, ..] = prior_weights[j];
                let mut kinds: Vec<(usize, f64)> = Vec::new();
                if lenses[j].opt_image_f {
                    kinds.push((0, w_f));
                }
                if lenses[j].opt_image_pp {
                    kinds.extend([(1, w_pp), (2, w_pp)]);
                }
                let released = lenses[j].image_releases();
                for k in released_corrections(released) {
                    kinds.push((k, param_weight(&prior_weights[j], k)));
                }
                for &(k, w) in &kinds {
                    let mean = imgs.iter().map(|&c| adj_component(&adj[c], k)).sum::<f64>() / n;
                    for &ca in imgs {
                        let ia = img_slot(ca) + IMG_S_SLOT + k;
                        g_c[ia] += w * (adj_component(&adj[ca], k) - mean);
                        for &cb in imgs {
                            let ib = img_slot(cb) + IMG_S_SLOT + k;
                            let delta = if ca == cb { 1.0 } else { 0.0 };
                            h_cc[(ia, ib)] += w * (delta - 1.0 / n);
                        }
                    }
                }
            }
        }

        // The mean holds' normal equations, `(w_h/n²)·𝟏𝟏ᵀ` over each held
        // component's slots and `(w_h/n)·(x̄ − x̄₀)` in each gradient entry,
        // added to the damped system rather than to `h_cc`, so that their
        // stiffness does not damp the images' own steps.
        let mut holds: Vec<(Vec<usize>, f64, f64)> = Vec::new();
        if correction_cols {
            for (j, imgs) in cam_imgs.iter().enumerate() {
                if imgs.is_empty() {
                    continue;
                }
                let n = imgs.len() as f64;
                let released = lenses[j].image_releases();
                for k in released_corrections(released) {
                    let mean = imgs.iter().map(|&c| adj_component(&adj[c], k)).sum::<f64>() / n;
                    let slots = imgs.iter().map(|&c| img_slot(c) + IMG_S_SLOT + k).collect();
                    holds.push((
                        slots,
                        w_hold / (n * n),
                        w_hold * (mean - hold_start[j][k]) / n,
                    ));
                }
            }
        }

        // The released adjustments against their bounds: one at a bound whose
        // gradient, the data's, the prior's and the holds' together, asks for
        // more is pinned for the iteration, and every other one may step as
        // far as its bound. One whose gradient points inward is free again, so
        // an image leaves its bound as soon as its observations let it.
        let mut bound_pins: Vec<usize> = Vec::new();
        let mut step_limits: Vec<StepLimit> = Vec::new();
        if image_cols && bounds.iter().any(|b| b.is_finite()) {
            let mut g_full = g_c.clone();
            for (slots, _, g) in &holds {
                for &a in slots {
                    g_full[a] += g;
                }
            }
            for (c, &j) in ci_cam.iter().enumerate() {
                let released = lenses[j].image_releases();
                for k in (0..img_cols - POSE_COLS).filter(|&k| released[k]) {
                    if !bounds[k].is_finite() {
                        continue;
                    }
                    let slot = img_slot(c) + IMG_S_SLOT + k;
                    let x = adj_component(&adj[c], k);
                    // The step descends, so it goes against the gradient.
                    let outward = match at_bound(x, bounds[k]) {
                        Some(true) => g_full[slot] < 0.0,
                        Some(false) => g_full[slot] > 0.0,
                        None => false,
                    };
                    if outward {
                        bound_pins.push(slot);
                    } else {
                        step_limits.push(StepLimit {
                            slot,
                            lo: -bounds[k] - x,
                            hi: bounds[k] - x,
                        });
                    }
                }
            }
        }
        // The least each camera slot's damping is scaled by: fixed for a slot
        // that carries no scene length, and a fraction of the image's own
        // translation block for a translation slot.
        let mut camera_floors = vec![UNITLESS_FLOOR; d];
        for c in 0..n_im {
            let o = img_slot(c) + 3;
            let diag = [0, 1, 2].map(|k| h_cc[(o + k, o + k)]);
            camera_floors[o..o + 3].fill(length_floor(diag));
        }
        // The factorizations the bounds add to this iteration.
        let mut bound_solves = 0usize;

        drop(equations);

        // ── Damping ladder: re-damp and re-solve from this linearization ──
        let ladder = progress.detail_phase("damping ladder");
        let mut improved = false;
        // Whether a rung of this ladder retried its step with a distortion held.
        let mut ladder_held = false;
        // Whether a cancellation ended this ladder: the iteration then ends
        // as a stopped one, with no step taken, rather than as a ladder that
        // found no downhill step.
        let mut cancelled = false;
        // Rejected full steps in a row that each left the cost where it was,
        // to `TINY_COST_CHANGE` relative.
        let mut tiny_rungs = 0usize;
        loop {
            // A rung is where most of an iteration's time goes, and a ladder
            // can run tens of them, so each is a stopping point: nothing has
            // been written from a rung that has not accepted its step.
            if progress.is_cancelled() {
                cancelled = true;
                break;
            }
            // Every rejection raises `λ` fourfold and moves to the next rung,
            // so the cap read here ends the ladder after any of them. No count
            // of rungs does: `λ` falls by half with each accepted step, so a
            // long run of them leaves it many rungs below the damping at which
            // the next step holds.
            if lambda > 1e12 {
                break;
            }
            let mut s = h_cc.clone();
            for dd in 0..d {
                s[(dd, dd)] += lambda * h_cc[(dd, dd)].max(camera_floors[dd]);
            }
            let mut g_red = g_c.clone();
            for (slots, h, g) in &holds {
                for &a in slots {
                    g_red[a] += g;
                    for &b in slots {
                        s[(a, b)] += h;
                    }
                }
            }
            // Schur-eliminate the points. A direction's block is 2×2 in the
            // first two slots (its third row/column carry exact zeros); the
            // third diagonal is pinned to 1 so the uniform 3×3 inversion
            // stays regular while contributing an exactly-zero update.
            let mut v_inv: Vec<Matrix3<f64>> = Vec::with_capacity(n_pt);
            // The damped tangent blocks of the points in inverse depth, for the
            // step in `u` alone that replaces one taking `ρ` through zero.
            let mut v_tangent: Vec<Matrix2<f64>> = if has_inverse {
                Vec::with_capacity(n_pt)
            } else {
                Vec::new()
            };
            let mut singular = false;
            for (p, v) in v_pp.iter().enumerate() {
                // A held point has no point block at all; the identity keeps
                // the uniform indexing while its zero gradient and zero `W`
                // make every contribution exactly zero.
                if cp_held[p] {
                    v_inv.push(Matrix3::identity());
                    if has_inverse {
                        v_tangent.push(Matrix2::identity());
                    }
                    continue;
                }
                let slots = if cp_tangent[p] || (has_inverse && cp_bound[p]) {
                    PointSlots::Direction
                } else if is_inverse(p) {
                    PointSlots::InverseDepth { spread_sq }
                } else {
                    PointSlots::Position
                };
                let vd = damp_point(v, slots, lambda);
                if has_inverse {
                    v_tangent.push(vd.fixed_view::<2, 2>(0, 0).into_owned());
                }
                match vd.try_inverse() {
                    Some(inv) => v_inv.push(inv),
                    None => {
                        singular = true;
                        break;
                    }
                }
            }
            if singular {
                lambda *= 4.0;
                continue;
            }
            let elimination = PointElimination {
                pt_obs: &pt_obs,
                img_pts: &img_pts,
                cp_held: &cp_held,
                v_inv: &v_inv,
                g_p: &g_p,
                w_cp: &w_cp,
                w_ref: &w_ref,
                blocks: &blocks,
                obs_ci: &obs_ci,
                n_shared,
            };
            if eliminate_points(&elimination, &mut s, &mut g_red, progress).is_err() {
                cancelled = true;
                break;
            }
            // Pin every lens slot that is not released (its column is already
            // exactly zero; this keeps the reduced system regular), and every
            // slot of a camera no kept observation reaches, whose columns are
            // zero whatever it releases. A coefficient of a released spline
            // that no kept observation supports (its data diagonal exactly
            // zero, every contribution being a square) is placed by its
            // penalty rows, which tie it to its supported neighbours, when it
            // had no support at the round's first linearization either; one
            // that has lost its support within the round is pinned at its
            // value until the next round. A spline with fewer than two
            // supported coefficients, which the rows cannot anchor, has every
            // coefficient slot pinned. A pinned slot holds its value exactly.
            for (j, lens) in lenses.iter().enumerate() {
                let n_coeffs = shapes[j].0;
                let c0 = slot0[j] + BSPLINE_SLOT0;
                let spline_free = n_coeffs > 0 && spline_anchored(&data_diag[c0..c0 + n_coeffs]);
                for local in 0..lens_block_width(n_coeffs) {
                    let slot = slot0[j] + local;
                    let released = live[j]
                        && match local {
                            F_SLOT => lens.opt_f,
                            K1_SLOT => lens.opt_k1,
                            l if l >= pp_slot(n_coeffs) => lens.opt_pp,
                            _ => spline_free && (data_diag[slot] > 0.0 || !round_support[slot]),
                        };
                    if !released {
                        pin_slot(&mut s, &mut g_red, slot);
                    }
                }
            }
            if any_centre_held {
                // Pin the translation slots of all-direction images: their
                // centres stay where they are, and they still turn about them.
                for (c, &has_finite) in img_has_finite.iter().enumerate() {
                    if has_finite {
                        continue;
                    }
                    for r in 0..3 {
                        pin_slot(&mut s, &mut g_red, img_slot(c) + 3 + r);
                    }
                }
            }
            if image_cols {
                // Pin each image's adjustment slots, and correction slots, its
                // camera does not release.
                for (c, &j) in ci_cam.iter().enumerate() {
                    let o = img_slot(c) + IMG_S_SLOT;
                    let released = lenses[j].image_releases();
                    for (k, &on) in released.iter().enumerate().take(img_cols - POSE_COLS) {
                        if !on {
                            pin_slot(&mut s, &mut g_red, o + k);
                        }
                    }
                }
                for &slot in &bound_pins {
                    pin_slot(&mut s, &mut g_red, slot);
                }
            }

            // The reduced system before its factorization, kept for a retry
            // with a camera's distortion held; only a solve that releases a
            // distortion can need one.
            let reduced = releases_distortion.then(|| (s.clone(), g_red.clone()));
            // The factorization polls for a cancel before each of its panels.
            let Ok(solved) = solve_reduced_in_bounds(&mut s, &mut g_red, &step_limits, progress)
            else {
                cancelled = true;
                break;
            };
            let Some((mut delta, added)) = solved else {
                lambda *= 4.0;
                continue;
            };
            bound_solves += added;

            // Candidate lens state, camera by camera, each step checked against
            // that camera's own model and field. A camera no kept observation
            // reaches is not stepped at all, and a camera in `held` keeps its
            // distortion.
            let lens_step = |delta: &DVector<f64>, held: &[bool]| {
                let mut f_cand = fs.clone();
                let mut k1_cand = k1s.clone();
                let mut bspline_cand: Vec<Option<Vec<f64>>> = vec![None; n_cam];
                let mut pp_cand = pps.clone();
                let mut inadmissible = Vec::new();
                for (j, lens) in lenses.iter().enumerate() {
                    if !live[j] {
                        continue;
                    }
                    let o = slot0[j];
                    if lens.opt_f {
                        f_cand[j] = fs[j] + delta[o + F_SLOT];
                        if !(f_cand[j].is_finite() && f_cand[j] > 1e-6) {
                            return LensStep::Rejected;
                        }
                    }
                    // The principal point's guard: finite and on the sensor.
                    if lens.opt_pp {
                        let p = o + pp_slot(shapes[j].0);
                        pp_cand[j] = [pps[j][0] + delta[p], pps[j][1] + delta[p + 1]];
                        let [cx, cy] = pp_cand[j];
                        if !pp_step_admissible(cx, cy, lens.base.width, lens.base.height) {
                            return LensStep::Rejected;
                        }
                    }
                    // The `k1` release's plausibility guard: a step that
                    // folds the distorted map inside the imaged field marks
                    // the camera for a retry with its `k1` held. A held `k1` is
                    // checked again, since the guard reads the candidate focal.
                    if lens.opt_k1 {
                        if held[j] {
                            if !k1_step_admissible(f_cand[j], k1s[j], field_r[j]) {
                                return LensStep::Rejected;
                            }
                        } else {
                            k1_cand[j] = k1s[j] + delta[o + K1_SLOT];
                            if !k1_cand[j].is_finite() {
                                return LensStep::Rejected;
                            }
                            if !k1_step_admissible(f_cand[j], k1_cand[j], field_r[j]) {
                                inadmissible.push(j);
                            }
                        }
                    }
                    // The spline release's plausibility guard: a step that folds
                    // the spline map anywhere on its domain marks the camera the
                    // same way. A held spline is the current, admissible one.
                    if lens.opt_bspline && !held[j] {
                        let mut pc = bsplines[j].clone();
                        for (i, c) in pc.iter_mut().enumerate() {
                            let dv = delta[o + BSPLINE_SLOT0 + i];
                            // Pinned slots (an unanchored spline, or a
                            // coefficient that lost its support within the
                            // round) solve to exactly zero;
                            // skip the add so a `−0.0` coefficient keeps its
                            // sign.
                            if dv != 0.0 {
                                *c += dv;
                            }
                        }
                        if !pc.iter().all(|c| c.is_finite()) {
                            return LensStep::Rejected;
                        }
                        // Each image with a radial correction reads its own
                        // spline `c + K·e`, which has to stay monotone too.
                        let images_admissible = view_adjustment
                            .iter()
                            .zip(&view_camera[n_cam..])
                            .filter(|&(a, &vj)| vj == j && a.radial_bspline != [0.0, 0.0])
                            .all(|(a, _)| {
                                bspline_step_admissible(
                                    &image_spline(&pc, a.radial_bspline),
                                    shapes[j].1,
                                )
                            });
                        // Under the trend option a fisheye map also has to
                        // reach the round's reach target by `θ = π`, or
                        // reach no less far than the current map does.
                        let reaches = lens.trend.is_none()
                            || shapes[j].2 != SplineRadial::IncidenceAngle
                            || reach_admissible(
                                f_cand[j],
                                &pc,
                                shapes[j].1,
                                lens.reach_px,
                                spline_reach(fs[j], &bsplines[j], shapes[j].1),
                            );
                        if bspline_step_admissible(&pc, shapes[j].1) && images_admissible && reaches
                        {
                            bspline_cand[j] = Some(pc);
                        } else {
                            inadmissible.push(j);
                        }
                    }
                }
                if inadmissible.is_empty() {
                    LensStep::Admissible(f_cand, k1_cand, bspline_cand, pp_cand)
                } else {
                    LensStep::Inadmissible(inadmissible)
                }
            };
            // A step whose only fault is a camera's distortion is solved again
            // at the same damping with that distortion held, so the focal, the
            // poses and the points still move. Pinning a slot after the Schur
            // elimination removes that variable from the damped system, so the
            // back-substitution below is the exact solution with it held. The
            // held set only grows, so this ends within `n_cam` solves.
            let mut held = vec![false; n_cam];
            let step = loop {
                match lens_step(&delta, &held) {
                    LensStep::Inadmissible(marked) => {
                        let Some((s0, g0)) = &reduced else {
                            break LensStep::Rejected;
                        };
                        ladder_held = true;
                        for j in marked {
                            held[j] = true;
                        }
                        guard_cams = (0..n_cam).filter(|&j| held[j]).collect();
                        let (mut s_held, mut g_held) = (s0.clone(), g0.clone());
                        for j in (0..n_cam).filter(|&j| held[j]) {
                            if lenses[j].opt_k1 {
                                pin_slot(&mut s_held, &mut g_held, slot0[j] + K1_SLOT);
                            }
                            for i in 0..shapes[j].0 {
                                pin_slot(&mut s_held, &mut g_held, slot0[j] + BSPLINE_SLOT0 + i);
                            }
                        }
                        match solve_reduced_in_bounds(
                            &mut s_held,
                            &mut g_held,
                            &step_limits,
                            progress,
                        ) {
                            Ok(Some((dh, added))) => {
                                delta = dh;
                                bound_solves += added;
                            }
                            Ok(None) => break LensStep::Rejected,
                            Err(Cancelled) => {
                                cancelled = true;
                                break LensStep::Rejected;
                            }
                        }
                    }
                    other => break other,
                }
            };
            if cancelled {
                break;
            }
            let LensStep::Admissible(f_cand, k1_cand, bspline_cand, pp_cand) = step else {
                lambda *= 4.0;
                continue;
            };
            // Each image's candidate adjustment, and its guards: an image's
            // log focal scale stays finite and keeps its focal finite and
            // positive, and an image's principal point, where its camera
            // releases one and the image's is not the shared one, stays on the
            // image. A failure rejects the whole step. The step is in the log
            // focal scale `t`, and the stored scale is `s = exp(t) − 1`.
            // A step that ends at a bound ends exactly at it: the sum of the
            // value and the step to the bound can be a rounding past it.
            let within = |x: f64, k: usize| {
                if x > bounds[k] {
                    bounds[k]
                } else if x < -bounds[k] {
                    -bounds[k]
                } else {
                    x
                }
            };
            let mut adj_cand = adj.clone();
            let mut image_ok = true;
            for (c, &j) in ci_cam.iter().enumerate() {
                let lens = &lenses[j];
                if image_cols {
                    let o = img_slot(c) + IMG_S_SLOT;
                    if lens.opt_image_f {
                        let t = within(log_focal_scale(adj_cand[c].focal) + delta[o], 0);
                        if !image_focal_step_admissible(f_cand[j], t) {
                            image_ok = false;
                            break;
                        }
                        adj_cand[c].focal = t.exp_m1();
                    }
                    if lens.opt_image_pp {
                        for (i, a) in adj_cand[c].principal_point.iter_mut().enumerate() {
                            *a = within(*a + delta[o + 1 + i], 1 + i);
                        }
                    }
                    // A radial correction stays finite, and the spline the
                    // image reads, `c + K·e` at its camera's candidate spline,
                    // stays monotone on the camera's domain.
                    if lens.opt_image_radial_bspline {
                        let o = img_slot(c) + IMG_E_SLOT;
                        for (i, e) in adj_cand[c].radial_bspline.iter_mut().enumerate() {
                            *e = within(*e + delta[o + i], 3 + i);
                        }
                        let e = adj_cand[c].radial_bspline;
                        let c_cand = bspline_cand[j].as_deref().unwrap_or(&bsplines[j]);
                        let spline = if c_cand.is_empty() {
                            e.to_vec()
                        } else {
                            image_spline(c_cand, e)
                        };
                        let d_max = lens
                            .base
                            .model
                            .radial_spline()
                            .map_or(0.0, |(_, d_max, _)| d_max);
                        if !bspline_step_admissible(&spline, d_max) {
                            image_ok = false;
                            break;
                        }
                    }
                    // Rolling-shutter rates stay finite; how far their step is
                    // from the identity is checked on the candidate camera
                    // below.
                    if lens.opt_image_rolling_shutter {
                        let o = img_slot(c) + IMG_RS_SLOT;
                        for (i, w) in adj_cand[c].rolling_shutter.iter_mut().enumerate() {
                            *w = within(*w + delta[o + i], 5 + i);
                        }
                        if !adj_cand[c].rolling_shutter.iter().all(|w| w.is_finite()) {
                            image_ok = false;
                            break;
                        }
                    }
                }
                if (lens.opt_pp || lens.opt_image_pp)
                    && (lens.opt_image_pp || !adj_cand[c].is_zero())
                {
                    let m = f64::from(lens.base.width.min(lens.base.height));
                    let [ax, ay] = adj_cand[c].principal_point;
                    let [cx, cy] = pp_cand[j];
                    if !pp_step_admissible(
                        cx + ax * m,
                        cy + ay * m,
                        lens.base.width,
                        lens.base.height,
                    ) {
                        image_ok = false;
                        break;
                    }
                }
            }
            if !image_ok {
                lambda *= 4.0;
                continue;
            }
            let view_adjustment_cand = if image_cols {
                views_of(&adj_cand)
            } else {
                view_adjustment.clone()
            };
            let held_step = held.contains(&true);
            let mut q_cand = q.clone();
            let mut t_cand = t.clone();
            for c in 0..n_im {
                let o = img_slot(c);
                // An image whose translation slots are pinned steps by a zero
                // `δt` about its own centre, so it keeps that centre.
                let step = delta.fixed_rows::<POSE_COLS>(o).into_owned();
                (q_cand[c], t_cand[c]) = step_pose_about(&pivots[c], &q[c], &t[c], &step);
            }
            // Each point's step reads only its own observations, so the points
            // are stepped in parallel and collected in point order.
            let stepped: Vec<(Vector3<f64>, f64)> = pt_obs
                .par_iter()
                .enumerate()
                .map(|(p, obs)| {
                    let rho_now = if has_inverse { inv_depth[p] } else { 0.0 };
                    // A held point does not move.
                    if cp_held[p] {
                        return (x[p], rho_now);
                    }
                    // δp = −V⁻¹(g_p + Wᵀ δc), the Wᵀδc gathered over the
                    // point's observations' camera blocks.
                    let mut wt_dc = Vector3::zeros();
                    for &a in obs {
                        let ia = &blocks[a].idx;
                        let mut dc = SMatrix::<f64, CAM_COLS, 1>::zeros();
                        for (r, &ir) in ia.iter().enumerate() {
                            dc[r] = delta[ir];
                        }
                        wt_dc += w_cp[a].transpose() * dc;
                        if has_ranged {
                            for &(ir, ra) in &w_ref[a] {
                                wt_dc += ra * delta[ir];
                            }
                        }
                    }
                    let rhs = g_p[p] + wt_dc;
                    let mut dxp = v_inv[p] * rhs;
                    if is_inverse(p) {
                        // u ← normalize(u + B(u)·δ), ρ ← ρ + δρ, with ρ held
                        // at its bound: a step past zero from above stops at
                        // zero, and one past zero from zero itself is replaced
                        // by the step in `u` alone, as the point fit of the
                        // test does.
                        let mut rho = inv_depth[p] - dxp[2];
                        if rho < 0.0 {
                            if inv_depth[p] == 0.0 {
                                if let Some(inv) = v_tangent[p].try_inverse() {
                                    let du = inv * Vector2::new(rhs[0], rhs[1]);
                                    dxp = Vector3::new(du[0], du[1], 0.0);
                                }
                            }
                            rho = 0.0;
                        }
                        let (b1, b2) = bases[p];
                        ((x[p] - (b1 * dxp[0] + b2 * dxp[1])).normalize(), rho)
                    } else if cp_tangent[p] {
                        // d ← normalize(d + B(d)·δ), the 2-DOF tangent update.
                        let (b1, b2) = bases[p];
                        ((x[p] - (b1 * dxp[0] + b2 * dxp[1])).normalize(), rho_now)
                    } else {
                        (x[p] - dxp, rho_now)
                    }
                })
                .collect();
            let x_cand: Vec<Vector3<f64>> = stepped.iter().map(|&(xp, _)| xp).collect();
            let inv_depth_cand: Vec<f64> = if has_inverse {
                stepped.iter().map(|&(_, rho)| rho).collect()
            } else {
                Vec::new()
            };

            let cams_cand: Vec<CameraIntrinsics> = (0..n_cam)
                .map(|j| {
                    if !live[j] {
                        return cams[j].clone();
                    }
                    let bs = bspline_cand[j].as_deref().unwrap_or(&bsplines[j]);
                    lenses[j].at(f_cand[j], k1_cand[j], bs, pp_cand[j])
                })
                .collect();
            // Each image whose rates are released keeps its rolling-shutter
            // step close enough to the identity at its corners for the
            // unprojection's fixed-point iteration to converge with margin.
            if correction_cols
                && !ci_cam.iter().enumerate().all(|(c, &j)| {
                    !lenses[j].opt_image_rolling_shutter
                        || cams_cand[j]
                            .with_adjustment(&adj_cand[c], scanlines[j])
                            .rolling_shutter_contraction()
                            <= ROLLING_SHUTTER_CONTRACTION_LIMIT
                })
            {
                lambda *= 4.0;
                continue;
            }
            let new_cost = cost_at(
                &cams_cand,
                &view_adjustment_cand,
                &q_cand,
                &t_cand,
                &x_cand,
                &inv_depth_cand,
            ) + penalty_cost(&penalties, |j| {
                bspline_cand[j].as_deref().unwrap_or(&bsplines[j])
            }) + prior_cost(&adj_cand);
            if new_cost < prev_cost {
                let rel = (prev_cost - new_cost) / prev_cost.max(1e-300);
                fs = f_cand;
                k1s = k1_cand;
                pps = pp_cand;
                for (j, pc) in bspline_cand.into_iter().enumerate() {
                    if let Some(pc) = pc {
                        bsplines[j] = pc;
                    }
                }
                q = q_cand;
                t = t_cand;
                x = x_cand;
                inv_depth = inv_depth_cand;
                cams = cams_cand;
                adj = adj_cand;
                view_adjustment = view_adjustment_cand;
                prev_cost = new_cost;
                lambda = (lambda * 0.5).max(1e-12);
                improved = true;
                accepted_any = true;
                // Converged only after tiny improvements twice in a row: a
                // single small step is how a traverse of a nearly-flat
                // valley STARTS (the focal release walks −20% through one),
                // so one is not proof of convergence. Full and held steps
                // count separately, and a step of one kind ends the other's
                // run: two tiny full steps converge, two tiny held steps
                // settle against the guard.
                let (run, other) = if held_step {
                    (&mut tiny_held, &mut tiny_full)
                } else {
                    (&mut tiny_full, &mut tiny_held)
                };
                *other = 0;
                *run = if rel < TINY_COST_CHANGE { *run + 1 } else { 0 };
                if tiny_full >= 2 {
                    ending = Some(RoundEnd::Converged);
                } else if tiny_held >= 2 {
                    ending = Some(RoundEnd::SettledAtGuard);
                }
                break;
            }
            // Two rejected full steps in a row that leave the cost where it was
            // are what the optimum gives, where a step changes the cost by its
            // rounding alone, and more damping gives no more. A held step ends
            // the run, as it does among accepted steps: once the poses and
            // points have settled for the held distortion it leaves the cost
            // level whatever the damping, while a full step shortened by more
            // damping can pass the guard and lower the cost.
            let tiny = new_cost - prev_cost <= TINY_COST_CHANGE * prev_cost;
            tiny_rungs = if tiny && !held_step {
                tiny_rungs + 1
            } else {
                0
            };
            if tiny_rungs >= 2 {
                break;
            }
            lambda *= 4.0;
        }
        drop(ladder);
        // A cancelled ladder took no step, so the state is the last accepted
        // step's, and the round ends stopped: the iteration did not finish,
        // so it reports no cost and is not read as a ladder that found no
        // downhill step.
        if cancelled {
            break;
        }
        if bound_solves > 0 {
            progress.value(BOUND_SOLVES_VALUE, bound_solves as f64);
        }
        progress.value(COST_VALUE, prev_cost);
        // No rung found a downhill step. Where a rung had to hold a distortion,
        // the step that would lower the cost is the one the guard forbids.
        if !improved {
            ending = Some(if ladder_held {
                RoundEnd::SettledAtGuard
            } else {
                RoundEnd::Converged
            });
        }
        if ending.is_some() {
            break;
        }
    }
    let ending = ending.unwrap_or(RoundEnd::Stopped);
    if ending == RoundEnd::SettledAtGuard {
        let held: Vec<String> = guard_cams
            .iter()
            .map(|&j| {
                if lenses[j].opt_bspline {
                    let (_, slope) =
                        bspline_delta_and_deriv(&bsplines[j], shapes[j].1, shapes[j].1);
                    format!("camera {j} (spline end slope {:.3})", 1.0 + slope)
                } else {
                    format!("camera {j} (k1 {:.4})", k1s[j])
                }
            })
            .collect();
        progress_info!(
            progress,
            "the round settled with a distortion held at its step guard: {}",
            held.join(", ")
        );
    }

    // Scatter the compact state back. A ranged point comes back as the
    // position its distance and its reference put it at, re-read at the poses
    // the round settled on; a held point is not written at all. A point in
    // inverse depth comes back as a position where `ρ > 0` and as its direction
    // where `ρ = 0` (or where `a + u/ρ` overflows).
    //
    // A round a cancellation stopped before it accepted a step writes nothing
    // back: its state is the one it was handed, and the trip through the
    // round's own representation (an inverse depth about an anchor, a range
    // along a reference ray) need not return the same bits.
    let write_back = accepted_any || !progress.is_cancelled();
    let owned_final;
    let xf: &[Vector3<f64>] = if has_ranged {
        owned_final = positions(&x, &q, &t);
        &owned_final
    } else {
        &x
    };
    let written_images = if write_back { img_ids.as_slice() } else { &[] };
    for (c, &i) in written_images.iter().enumerate() {
        quats[i] = q[c];
        trans[i] = t[c];
    }
    let written_points = if write_back { pt_ids.as_slice() } else { &[] };
    for (c, &p) in written_points.iter().enumerate() {
        if cp_held[c] {
            continue;
        }
        if is_inverse(c) {
            let a = cp_inverse[c].expect("an anchor");
            let rho = inv_depth[c];
            debug_assert!(rho >= 0.0, "an inverse depth below its bound: {rho}");
            let x = a + xf[c] / rho;
            if rho > 0.0 && x.iter().all(|v| v.is_finite()) {
                points[p] = [x.x, x.y, x.z];
                is_dir[p] = false;
            } else {
                points[p] = [xf[c].x, xf[c].y, xf[c].z];
                is_dir[p] = true;
            }
            continue;
        }
        points[p] = [xf[c].x, xf[c].y, xf[c].z];
    }
    // The cost the ladder last accepted, less its data: what a comparison of
    // two solves adds to the data it measures itself.
    let final_prior = prior_cost(&adj);
    let final_penalty = penalty_cost(&penalties, |j| &bsplines[j]);
    for (j, lens) in lenses.iter_mut().enumerate() {
        lens.f = fs[j];
        lens.k1 = k1s[j];
        lens.bspline = std::mem::take(&mut bsplines[j]);
        lens.pp = pps[j];
    }
    let mut image_result = ImageRoundResult {
        start_cost,
        cost: prev_cost,
        prior_cost: final_prior,
        spline_penalty: final_penalty,
        moved: write_back,
        ..ImageRoundResult::default()
    };
    if image_cols {
        for (ci, &i) in img_ids.iter().enumerate() {
            adjustments[i] = adj[ci];
        }
        image_result.images = img_ids.clone();
        image_result.inv_info = (0..n_im)
            .map(|ci| {
                let lens = &lenses[ci_cam[ci]];
                if info.is_empty() || !lens.releases_image() {
                    return None;
                }
                // A component the round ended at its bound did not move with the
                // data there, so it is held in the image's block and gives the
                // other components' variances with it held.
                let released = lens.image_releases();
                let free = std::array::from_fn(|k| {
                    released[k] && at_bound(adj_component(&adj[ci], k), bounds[k]).is_none()
                });
                image_adjustment_inv_info(&info[ci], info_translation[ci], free)
            })
            .collect();
    }
    (ending, image_result)
}

/// What [`image_info_blocks`] reads of one linearisation.
struct ImageInfoInputs<'a> {
    /// The reduced system's data-only blocks, before the prior and the damping.
    h_cc: &'a DMatrix<f64>,
    /// The first image's first slot in the reduced system.
    image_slot0: usize,
    /// Per compact image, whether its camera releases a per-image parameter.
    image_released: &'a [bool],
    /// Per compact point, its observations' indices into the round's blocks.
    pt_obs: &'a [Vec<usize>],
    cp_held: &'a [bool],
    v_pp: &'a [Matrix3<f64>],
    cp_tangent: &'a [bool],
    /// Per compact point in inverse depth, whether its `ρ` is held this
    /// iteration, at its bound or for want of a baseline; empty where no point
    /// is in inverse depth.
    cp_bound: &'a [bool],
    obs_ci: &'a [usize],
    /// The first pose column of an observation's camera block.
    pose_c: usize,
}

/// Each released image's own `N`-wide block of the reduced system from the
/// data alone, its points eliminated undamped, and a zero block for every other
/// image: what the derivation of the prior's widths reads its variances from.
/// `N` is the image block's width, its pose and every adjustment slot the
/// instantiation carries. The coupling a ranged point's reference columns add
/// to an image's pose is left out, being a share of another image's
/// observation.
fn image_info_blocks<const CAM_COLS: usize, const N: usize>(
    inputs: &ImageInfoInputs<'_>,
    w_cp: &[SMatrix<f64, CAM_COLS, 3>],
) -> Vec<DMatrix<f64>> {
    let mut info = vec![SMatrix::<f64, N, N>::zeros(); inputs.image_released.len()];
    for (ci, block) in info.iter_mut().enumerate() {
        if inputs.image_released[ci] {
            let o = inputs.image_slot0 + N * ci;
            *block = inputs.h_cc.fixed_view::<N, N>(o, o).into_owned();
        }
    }
    for (p, obs) in inputs.pt_obs.iter().enumerate() {
        if inputs.cp_held[p] {
            continue;
        }
        let mut vd = inputs.v_pp[p];
        if inputs.cp_tangent[p] || inputs.cp_bound.get(p).copied().unwrap_or(false) {
            vd[(2, 2)] = 1.0;
        }
        let Some(v_inv) = vd.try_inverse() else {
            continue;
        };
        for &a in obs {
            let ci = inputs.obs_ci[a];
            if !inputs.image_released[ci] {
                continue;
            }
            let wa = w_cp[a].fixed_rows::<N>(inputs.pose_c).into_owned();
            for &b in obs.iter().filter(|&&b| inputs.obs_ci[b] == ci) {
                let wb = w_cp[b].fixed_rows::<N>(inputs.pose_c).into_owned();
                info[ci] -= wa * v_inv * wb.transpose();
            }
        }
    }
    info.iter()
        .map(|m| DMatrix::from_column_slice(N, N, m.as_slice()))
        .collect()
}

/// The inverse of one image's data-only block `h` (its pose and adjustment
/// slots) over the slots that move, read back on the adjustment slots: the
/// three rotation slots, the translation where `translation` says the image
/// carries one, and the adjustment slots `released` marks, in the order of
/// [`IMG_PARAMS`]. Inverting the whole block counts each adjustment's coupling
/// with the same image's pose against it. The result is in the order of
/// [`IMG_PARAMS`], zero in a slot not released. `None` where that block is not
/// positive definite.
fn image_adjustment_inv_info(
    h: &DMatrix<f64>,
    translation: bool,
    released: [bool; IMG_PARAMS],
) -> Option<ImageParamsMatrix> {
    let mut slots: Vec<usize> = (0..3).collect();
    if translation {
        slots.extend(3..6);
    }
    let first_adj = slots.len();
    slots.extend(
        (0..IMG_PARAMS)
            .filter(|&k| released[k])
            .map(|k| IMG_S_SLOT + k),
    );
    let n = slots.len();
    let sub = DMatrix::from_fn(n, n, |r, c| h[(slots[r], slots[c])]);
    let inv = sub.cholesky()?.inverse();
    let mut out = ImageParamsMatrix::zeros();
    for (r, &sr) in slots.iter().enumerate().skip(first_adj) {
        for (c, &sc) in slots.iter().enumerate().skip(first_adj) {
            out[(sr - IMG_S_SLOT, sc - IMG_S_SLOT)] = inv[(r, c)];
        }
    }
    Some(out)
}

/// The anchor of every free point solved in inverse depth: the centroid of the
/// camera centres of the images observing it, one term per observation, at the
/// poses given. `NaN` for a point that is not free or has no observation.
///
/// `counted` marks the observations that count: those the solve is given less
/// those its guard sets aside, so an observation the caller or the guard left
/// out does not move the anchor of a point it observes.
///
/// It is the default anchor of the test's own point fit
/// ([`fit_point_and_bearing`]), which reads the observations the final round
/// solved over, so the solve and the fit read `ρ` about the same place wherever
/// those are the observations that count.
fn free_point_anchors(
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    obs_img: &[u32],
    obs_pt: &[u32],
    counted: &[bool],
    cons: &Constraints,
    n_pt: usize,
) -> Vec<Vector3<f64>> {
    let centres: Vec<Vector3<f64>> = quats
        .iter()
        .zip(trans)
        .map(|(q, t)| camera_centre(q, t))
        .collect();
    let mut sum = vec![Vector3::zeros(); n_pt];
    let mut count = vec![0usize; n_pt];
    for (k, (&i, &p)) in obs_img.iter().zip(obs_pt).enumerate() {
        if !counted[k] {
            continue;
        }
        let p = p as usize;
        sum[p] += centres[i as usize];
        count[p] += 1;
    }
    (0..n_pt)
        .map(|p| {
            if cons.constraint[p] == PointConstraint::Free && count[p] > 0 {
                sum[p] / count[p] as f64
            } else {
                Vector3::repeat(f64::NAN)
            }
        })
        .collect()
}

/// The storage decision: each free point with an estimate, scored at the poses
/// and cameras the solve ended at and at the noise level `sigma_px`, over the
/// observations of its track in `kept` (the final round's solve set), is stored
/// as a position where [`is_finite`] says its rays ask for a depth and as a
/// direction where they do not. Returns, per point, whether it has an estimate
/// but fewer than two usable kept observations and so is not scored. Such a
/// point is stored as the solve left it where that is in the representation
/// the caller handed in (`input_points`, `input_is_dir`), and otherwise as the
/// caller handed it in, so that a point the test never read is never stored in
/// a representation it did not choose. A point with no estimate is not read:
/// the solve re-estimates no point, so it is handed back as it came in.
///
/// - Only kept observations are read, so an observation the caller, the guard
///   or the in-front floor left out changes neither the verdict nor the stored
///   bearing, and a track the guard starved is not stored from rays the solve
///   did not fit.
/// - A finite verdict on a point the solve left at a position keeps that
///   position, and on one it left at `ρ = 0` places it at the test's own point
///   fit ([`fit_point_and_bearing`]), where that point lies in front of every
///   observing camera; otherwise the direction stands.
/// - A bearing verdict stores the bearing the test fits, where that bearing
///   lies in front of every observing camera, whether the solve left the point
///   at a position or at `ρ = 0`, so the stored bearing does not depend on
///   which side of the bound the solve's own fit happened to end. A bearing
///   behind a camera describes no sighting there, and what the solve left
///   stands.
#[allow(clippy::too_many_arguments)]
fn decide_free_points(
    cams: &[CameraIntrinsics],
    image_camera: &[u32],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &mut [[f64; 3]],
    is_dir: &mut [bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    kept: &[usize],
    cons: &Constraints,
    sigma_px: f64,
    input_points: &[[f64; 3]],
    input_is_dir: &[bool],
) -> Vec<bool> {
    let n_pt = points.len();
    let mut track: Vec<Vec<usize>> = vec![Vec::new(); n_pt];
    for &k in kept {
        track[obs_pt[k] as usize].push(k);
    }
    let centres: Vec<Point3<f64>> = quats
        .iter()
        .zip(trans)
        .map(|(q, t)| Point3::from(camera_centre(q, t)))
        .collect();
    let fit_options = PointBearingFitOptions::default();
    // Per point: the representation to store (the row and whether it is a
    // direction), where it changes, and whether the point has an estimate but
    // too few kept rays to score.
    type Stored = Option<([f64; 3], bool)>;
    let decided: Vec<(Stored, bool)> = (0..n_pt)
        .into_par_iter()
        .map(|p| {
            if cons.constraint[p] != PointConstraint::Free {
                return (None, false);
            }
            let row = points[p];
            if !row.iter().all(|v| v.is_finite()) {
                return (None, false);
            }
            let (mut dirs, mut cs, mut weights) = (Vec::new(), Vec::new(), Vec::new());
            for &k in &track[p] {
                let i = obs_img[k] as usize;
                let cam = &cams[image_camera[i] as usize];
                if let Some(r) = observed_ray(cam, &quats[i], uv[k], sigma_px) {
                    dirs.push(r.dir);
                    cs.push(centres[i]);
                    weights.push(r.weight);
                }
            }
            let Some(score) = bearing_score(&dirs, &cs, &weights)
                .expect("a direction, a centre and a weight pushed together per ray")
            else {
                return (None, true);
            };
            let finite = is_finite(&score, DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD);
            let stored = match (finite, is_dir[p]) {
                (true, true) => {
                    fit_point_and_bearing(&dirs, &cs, &weights, None, None, &fit_options)
                        .expect(
                            "a direction, a centre and a weight per ray, and the default options",
                        )
                        .and_then(|fit| fit.point.filter(|_| fit.in_front_of_all_cameras))
                        .map(|x| ([x.x, x.y, x.z], false))
                }
                (false, _) if score.bearing_in_front_of_all_cameras => {
                    let b = score.bearing;
                    Some(([b.x, b.y, b.z], true))
                }
                _ => None,
            };
            (stored, false)
        })
        .collect();
    let mut unscored = vec![false; n_pt];
    for (p, (d, not_scored)) in decided.into_iter().enumerate() {
        if let Some((row, dir)) = d {
            points[p] = row;
            is_dir[p] = dir;
        }
        let handed_in = input_points[p];
        if not_scored && is_dir[p] != input_is_dir[p] {
            points[p] = handed_in;
            is_dir[p] = input_is_dir[p];
        }
        unscored[p] = not_scored;
    }
    unscored
}

/// The rounds of [`bundle_adjust_solve`]: direction-aware residuals, the
/// guard and the validity tests, and the `min_obs` floor over what is left,
/// then one robust LM solve per round. With an all-`false` `is_dir` every
/// direction branch is skipped and this is the finite-only solve.
///
/// The first round keeps the observations `given` marks that pass the guard,
/// `guard_px` (capped at the invalid residual), and the validity tests; the
/// second round a derived prior adds ([`rounds_run`]) runs over the first's
/// set less what is no longer valid, without the guard. Nothing is
/// re-triangulated. `guard_spared` marks the observations the guard does not
/// test: they still pass only the validity tests.
#[allow(clippy::too_many_arguments)]
fn solve_rounds(
    cameras: &[CameraIntrinsics],
    image_camera: &[u32],
    adjustments: Option<&[IntrinsicAdjustment]>,
    scanlines: &[Option<RollingShutterScanlines>],
    releases: Option<&[CameraRelease]>,
    bspline_trend: Option<SplineTrendOptions>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    is_dir: &mut [bool],
    cons: &Constraints,
    free_points: FreePointPolicy,
    protected: Option<&[bool]>,
    protected_loss_scale: f64,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    opt_image_f: bool,
    opt_image_pp: bool,
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
    image_prior: &ImagePriorOptions,
    given: &[bool],
    guard_spared: Option<&[bool]>,
    guard_px: f64,
    loss_scale: f64,
    max_iters: usize,
    min_obs: usize,
    progress: &Progress<'_>,
) -> BundleAdjustment {
    let n_obs = obs_img.len();
    // The set a round chooses from: the given one for the first round, and
    // the round before's kept set after it.
    let mut given_set: Vec<bool> = given.to_vec();
    let is_prot = |k: usize| protected.is_some_and(|m| m[k]);
    let is_spared = |k: usize| guard_spared.is_some_and(|m| m[k]);

    // Direction rows are world-frame directions: normalized on input (and
    // kept normalized throughout, so they return normalized too). The rows
    // the normalization changed are kept as given, for a solve cancelled
    // before any round moved its state to hand back: normalizing a row
    // already of unit length can still change its last bits.
    let mut given_dirs: Vec<(usize, [f64; 3])> = Vec::new();
    for (p, row) in points.iter_mut().enumerate() {
        if is_dir[p] {
            let unit = normalized_dir(*row);
            if unit.map(f64::to_bits) != row.map(f64::to_bits) {
                given_dirs.push((p, *row));
                *row = unit;
            }
        }
    }

    // Each camera's releases: the flags, narrowed by the camera's own entry
    // where the caller gave one, then decided on its own model.
    let mut lenses: Vec<Lens<'_>> = cameras
        .iter()
        .enumerate()
        .map(|(j, c)| {
            let r = releases.map_or(CameraRelease::ALL, |r| r[j]);
            let mut lens = Lens::new(
                c,
                scanlines.get(j).copied().flatten(),
                opt_f && r.focal,
                opt_k1 && r.distortion,
                opt_bspline && r.distortion,
                opt_pp && r.principal_point,
                opt_image_f && r.image_focal,
                opt_image_pp && r.image_principal_point,
                opt_image_radial_bspline && r.image_radial_bspline,
                opt_image_rolling_shutter && r.image_rolling_shutter,
            );
            lens.trend = bspline_trend.filter(|_| lens.opt_bspline);
            lens
        })
        .collect();
    // `BaCameras::check` refused a camera that releases its rates with no
    // scanlines setting, so every lens that releases them has one.
    debug_assert!(lenses
        .iter()
        .all(|lens| !lens.opt_image_rolling_shutter || lens.scanlines.is_some()));
    let spline_cols = lenses.iter().any(|l| l.opt_bspline);
    let pp_cols = lenses.iter().any(|l| l.opt_pp);
    let image_cols = lenses.iter().any(Lens::releases_image);
    let correction_cols = lenses.iter().any(Lens::releases_correction);
    let n_img = quats.len();
    // The adjustments the solve reads, and under a per-image release moves:
    // every image's, zero where the caller gave none. Without a per-image
    // release, all-zero adjustments are none at all, so the solve reads every
    // camera as it is.
    let mut adj_state: Vec<IntrinsicAdjustment> = match adjustments {
        _ if image_cols => adjustments.map_or_else(
            || vec![IntrinsicAdjustment::default(); n_img],
            <[_]>::to_vec,
        ),
        Some(a) if a.iter().any(|a| !a.is_zero()) => a.to_vec(),
        _ => Vec::new(),
    };
    // The per-image prior's widths, per camera: the loose ones for the first
    // round and derived before each later one, or the fixed ones throughout.
    let derive = image_cols && image_prior.fixed.is_none();
    let mut widths: Vec<ImagePriorWidths> =
        vec![image_prior.fixed.unwrap_or(image_prior.loose); cameras.len()];
    let mut spreads: Vec<ImagePriorWidths> = vec![ImagePriorWidths::NAN; cameras.len()];
    let mut round_widths: Vec<ImagePriorWidths> = widths.clone();
    // The bounds of the released adjustments, and the images they are read on:
    // those with an observation. The others are never in a solve, and keep
    // their intrinsics.
    let bounds = image_prior.component_bounds();
    let mut observed = vec![false; n_img];
    for &i in obs_img {
        observed[i as usize] = true;
    }
    let mut images_at_bound: Vec<ImageAtBound> = Vec::new();
    // Under a derived prior the round runs a second time under widths derived
    // from the first, so that every derived prior is derived at least once.
    let n_rounds = rounds_run(derive);
    let guard = if guard_px < INVALID_RESIDUAL {
        format!(", guard {guard_px} px")
    } else {
        String::new()
    };
    progress_info!(
        progress,
        "solve over {} given observations, loss scale {loss_scale} px{guard}",
        given_set.iter().filter(|&&g| g).count(),
    );
    // The caller's representation, which the storage decision reports its
    // changes against and restores to a point it cannot score.
    let (input_points, input_is_dir): (Vec<[f64; 3]>, Vec<bool>) = if free_points.cross {
        (points.to_vec(), is_dir.to_vec())
    } else {
        (Vec::new(), Vec::new())
    };
    // The solve set of the last round, whose residuals the storage decision
    // measures, and how that round ended.
    let mut prev_kept: Vec<usize> = Vec::new();
    let mut last_end = RoundEnd::Stopped;
    let mut round_reports: Vec<RoundReport> = Vec::with_capacity(n_rounds);
    // The last round's loss scale and the cost of its prior (in units of its
    // `σ_n²`) and its spline penalty, and the radial correction each camera's
    // re-centring has moved into its spline.
    let mut last_costs: Option<(f64, f64, f64)> = None;
    let mut moved_radial: Vec<[f64; 2]> = vec![[0.0; 2]; cameras.len()];
    // Whether a round has written its state back, which every round does but
    // one a cancellation stopped before it accepted a step.
    let mut moved = false;
    for (rnd, p_round) in progress.split_evenly(n_rounds).enumerate() {
        // Between rounds the poses and the points hold what the last round
        // settled on, which is a whole answer to hand back.
        if progress.is_cancelled() {
            break;
        }
        let round = p_round.phase("round");
        // The round's bound on the residual, never above the invalid
        // residual, so an observation whose projection fails is left out
        // even with no guard. The guard is read at the start only.
        let trim_px = if rnd > 0 {
            INVALID_RESIDUAL
        } else {
            guard_px.min(INVALID_RESIDUAL)
        };
        // Each released adjustment starts the round inside its interval: a
        // stored one outside it, or one the last round left at its bound and
        // the re-centring moved past it, goes to the nearer end. A round that
        // does not solve hands back the adjustments and the poses it was given.
        let adj_given = adj_state.clone();
        let mut projected: Vec<usize> = Vec::new();
        if image_cols {
            for (i, a) in adj_state
                .iter_mut()
                .enumerate()
                .filter(|&(i, _)| observed[i])
            {
                let released = lenses[image_camera[i] as usize].image_releases();
                if project_into_bounds(a, released, &bounds) {
                    projected.push(i);
                }
            }
        }
        let cams_now: Vec<CameraIntrinsics> = lenses.iter().map(Lens::camera).collect();
        // An image whose adjustment moved takes the pose at which its points
        // project where they did. At the pose it had, the move would displace
        // all of its observations alike, by tens to thousands of pixels on a
        // large photograph: the guard would drop the image, and without a guard
        // the solve would start where no step of its ladder lowers the cost.
        let mut poses_given: Vec<(usize, UnitQuaternion<f64>, Vector3<f64>)> = Vec::new();
        for &i in &projected {
            let j = image_camera[i] as usize;
            let of_image = |k: &usize| {
                obs_img[*k] as usize == i
                    && points[obs_pt[*k] as usize].iter().all(|c| c.is_finite())
            };
            // The observations the solve is given, or every one of an image it
            // is given none of.
            let mut seen: Vec<usize> = (0..n_obs)
                .filter(|&k| given_set[k])
                .filter(of_image)
                .collect();
            if seen.is_empty() {
                seen = (0..n_obs).filter(of_image).collect();
            }
            let rows: Vec<(Vector3<f64>, bool)> = seen
                .into_iter()
                .map(|k| {
                    let p = obs_pt[k] as usize;
                    (Vector3::from(points[p]), is_dir[p])
                })
                .collect();
            let camera = |a: &IntrinsicAdjustment| {
                cams_now[j].with_adjustment(a, scanlines.get(j).copied().flatten())
            };
            poses_given.push((i, quats[i], trans[i]));
            (quats[i], trans[i]) = pose_keeping_projections(
                &camera(&adj_given[i]),
                &camera(&adj_state[i]),
                &rows,
                (quats[i], trans[i]),
            );
        }
        let restore_poses = |quats: &mut [UnitQuaternion<f64>], trans: &mut [Vector3<f64>]| {
            for &(i, q, t) in &poses_given {
                quats[i] = q;
                trans[i] = t;
            }
        };
        // The reach the trend regularization asks of each fisheye map.
        if lenses.iter().any(|l| l.trend.is_some()) {
            let reach = reach_target(&lenses, uv, obs_img, image_camera);
            for (lens, r) in lenses.iter_mut().zip(reach) {
                lens.reach_px = r;
            }
        }
        // Every image's intrinsics at the round's cameras: what the round's
        // tests measure with.
        let intrinsics_now =
            ImageIntrinsicsList::new(&cams_now, image_camera, &adj_state, scanlines);
        let (norms, depths) = residual_norms_depths(
            &intrinsics_now.intrinsics,
            &intrinsics_now.image_entry,
            quats,
            trans,
            points,
            is_dir,
            uv,
            obs_img,
            obs_pt,
        );
        // Under the crossing every free point is solved in inverse depth about
        // the centroid of its observing cameras at the poses the round starts
        // from, fixed for the round. Only the observations the round chooses
        // from count, less those its guard sets aside: a valid residual at or
        // over the round's bound. An observation with no valid residual
        // counts. A spared observation is held to the invalid residual alone,
        // not the guard.
        let trim_of = |k: usize| {
            if is_spared(k) {
                INVALID_RESIDUAL
            } else {
                trim_px
            }
        };
        let counted: Vec<bool> = (0..n_obs)
            .map(|k| {
                given_set[k]
                    && (is_prot(k) || norms[k] < trim_of(k) || norms[k] >= INVALID_RESIDUAL)
            })
            .collect();
        let anchors: Option<Vec<Vector3<f64>>> = free_points.cross.then(|| {
            free_point_anchors(quats, trans, obs_img, obs_pt, &counted, cons, points.len())
        });
        // In-front: the model-aware measure from `residual_norms_depths`
        // (canonical depth for the perspective family, range for a ray-path
        // model) over the scene-scale floor for finite observations, and over
        // zero for directions, the floor's limit at zero inverse depth.
        // A protected observation bypasses the guard and these tests.
        let finite_floor = in_front_floor(&depths, is_dir, obs_pt);
        let keep: Vec<bool> = (0..n_obs)
            .map(|k| {
                let floor = if is_dir[obs_pt[k] as usize] {
                    0.0
                } else {
                    finite_floor
                };
                given_set[k] && (is_prot(k) || (norms[k] < trim_of(k) && depths[k] > floor))
            })
            .collect();
        let kept: Vec<usize> = (0..n_obs).filter(|&k| keep[k]).collect();
        given_set.clone_from(&keep);
        // The degenerate floor counts every kept observation, finite and
        // direction alike: the floor asks whether the round retained enough
        // evidence to solve on, and a direction vouches for the rotations and
        // the camera model exactly as a finite observation does. Translation
        // observability is handled separately — an image whose survivors are
        // all directions keeps its camera centre for the round.
        if kept.len() < min_obs {
            // Degenerate (e.g. a wildly wrong focal): state passes through.
            restore_poses(quats, trans);
            return BundleAdjustment {
                cameras: lenses.iter().map(Lens::camera).collect(),
                residual_norms: vec![f64::INFINITY; n_obs],
                point_at_infinity: is_dir.to_vec(),
                free_point_decision: None,
                image_adjustments: returned_adjustments(&adj_given, adjustments, n_img),
                image_priors: image_priors_of(&lenses, &round_widths, derive, &spreads),
                images_at_bound,
                moved_radial_bspline: moved_radial,
                final_round: None,
                rounds: round_reports,
            };
        }
        let anchors_now = anchors.as_deref();
        // The per-image prior's noise level: the round's reprojection noise at
        // the state it starts from, over its kept observations, or the round's
        // loss scale where that measures nothing.
        let sigma_n = if image_cols {
            round_noise(
                &cams_now,
                image_camera,
                &intrinsics_now,
                quats,
                trans,
                points,
                is_dir,
                uv,
                obs_img,
                obs_pt,
                &kept,
            )
            .sigma_px
            .unwrap_or(loss_scale)
        } else {
            0.0
        };
        round.value(KEPT_VALUE, kept.len() as f64);
        if image_cols {
            round.value(NOISE_VALUE, sigma_n);
        }
        round_widths.clone_from(&widths);
        let image_round = ImageRound {
            widths: &round_widths,
            sigma_n,
            bounds,
        };
        // One round at the observation-block width the releases need.
        macro_rules! round_at {
            ($cols:expr) => {
                solve_lm::<{ $cols }>(
                    &mut lenses,
                    image_camera,
                    &mut adj_state,
                    image_cols.then_some(&image_round),
                    quats,
                    trans,
                    points,
                    is_dir,
                    uv,
                    obs_img,
                    obs_pt,
                    &kept,
                    cons,
                    anchors_now,
                    loss_scale,
                    max_iters,
                    protected,
                    protected_loss_scale,
                    &round,
                )
            };
        }
        let (end, image_result) = match (spline_cols, pp_cols, image_cols, correction_cols) {
            (false, false, false, _) => round_at!(BASE_CAM_COLS),
            (true, false, false, _) => round_at!(BSPLINE_CAM_COLS),
            (false, true, false, _) => round_at!(BASE_PP_CAM_COLS),
            (true, true, false, _) => round_at!(BSPLINE_PP_CAM_COLS),
            (false, _, true, false) => round_at!(BASE_IMG_CAM_COLS),
            (true, _, true, false) => round_at!(BSPLINE_IMG_CAM_COLS),
            (false, _, true, true) => round_at!(BASE_CORR_CAM_COLS),
            (true, _, true, true) => round_at!(BSPLINE_CORR_CAM_COLS),
        };
        last_end = end;
        round_reports.push(RoundReport {
            end,
            kept_observations: kept.len(),
            sigma_px: image_cols.then_some(sigma_n),
            start_cost: image_result.start_cost,
            cost: image_result.cost,
        });
        moved |= image_result.moved;
        if !image_result.moved {
            adj_state = adj_given;
            restore_poses(quats, trans);
        } else if image_cols {
            let now = images_at_bounds(&lenses, image_camera, &adj_state, &observed, &bounds);
            images_at_bound = carry_images_at_bound(images_at_bound, now, &image_result.images);
        }
        // A round that moved nothing has no adjustments to derive widths from
        // or re-centre: re-centring moves the images' mean adjustment into the
        // camera, and each focal scale through its logarithm and back, which
        // need not return the same bits even at a zero mean.
        if image_cols && image_result.moved {
            // Before the second round, each camera's widths are derived from
            // the first; then the camera takes its
            // images' mean adjustment, and each image keeps its difference.
            if derive && rnd + 1 < n_rounds {
                // The noise the solved adjustments carry: the level of the
                // round's kept residuals at the state it settled on, rather
                // than the level it started from, which the prior's weight
                // was stated at and which still holds the start's error.
                let cams_end: Vec<CameraIntrinsics> = lenses.iter().map(Lens::camera).collect();
                let intrinsics_end =
                    ImageIntrinsicsList::new(&cams_end, image_camera, &adj_state, scanlines);
                let sigma_end = round_noise(
                    &cams_end,
                    image_camera,
                    &intrinsics_end,
                    quats,
                    trans,
                    points,
                    is_dir,
                    uv,
                    obs_img,
                    obs_pt,
                    &kept,
                )
                .sigma_px
                .unwrap_or(sigma_n);
                for (j, lens) in lenses.iter().enumerate() {
                    if !lens.releases_image() {
                        continue;
                    }
                    let samples: Vec<(IntrinsicAdjustment, Option<ImageParamsMatrix>)> =
                        image_result
                            .images
                            .iter()
                            .zip(&image_result.inv_info)
                            .filter(|(&i, _)| image_camera[i] as usize == j)
                            .map(|(&i, &inv)| (adj_state[i], inv))
                            .collect();
                    let (next, spread) = derive_image_prior_widths(
                        &samples,
                        lens.image_releases(),
                        round_widths[j],
                        sigma_n,
                        sigma_end,
                        image_prior,
                    );
                    widths[j] = next;
                    spreads[j] = spread;
                }
            }
            let moved = recentre_adjustments(
                &mut lenses,
                image_camera,
                &mut adj_state,
                &image_result.images,
            );
            for (total, m) in moved_radial.iter_mut().zip(moved) {
                total[0] += m[0];
                total[1] += m[1];
            }
        }
        let prior = if sigma_n > 0.0 {
            image_result.prior_cost / (sigma_n * sigma_n)
        } else {
            0.0
        };
        last_costs = Some((loss_scale, prior, image_result.spline_penalty));
        prev_kept = kept;
        drop(round);
        progress.count(rnd as u64 + 1, Some(n_rounds as u64), "round");
    }
    // A solve cancelled before any round moved its state hands back the state
    // it was given, its direction rows as the caller wrote them.
    if !moved && progress.is_cancelled() {
        for (p, row) in given_dirs {
            points[p] = row;
        }
    }

    let cams_final: Vec<CameraIntrinsics> = lenses.iter().map(Lens::camera).collect();
    let intrinsics_final =
        ImageIntrinsicsList::new(&cams_final, image_camera, &adj_state, scanlines);
    // The storage decision: every free point is scored at the state the solve
    // ended at and the noise level its final round measures, over the
    // observations that round kept, and stored as the test says. A final round
    // that stopped on its iteration budget or settled with a distortion held
    // at its step guard is decided too, at the level it measures, and the
    // decision says it did not converge.
    let free_point_decision = free_points.cross.then(|| {
        let noise = round_noise(
            &cams_final,
            image_camera,
            &intrinsics_final,
            quats,
            trans,
            points,
            is_dir,
            uv,
            obs_img,
            obs_pt,
            &prev_kept,
        );
        // A cancelled solve hands back the state it reached, and is not
        // decided on.
        let sigma = noise.sigma_px.filter(|_| !progress.is_cancelled());
        let unscored_points = sigma.map_or_else(Vec::new, |s| {
            decide_free_points(
                &intrinsics_final.intrinsics,
                &intrinsics_final.image_entry,
                quats,
                trans,
                points,
                is_dir,
                uv,
                obs_img,
                obs_pt,
                &prev_kept,
                cons,
                s,
                &input_points,
                &input_is_dir,
            )
        });
        let unscored = unscored_points.iter().filter(|&&u| u).count();
        // A point not scored is not counted as changed, whatever row it keeps.
        let (mut to_finite, mut to_direction) = (0, 0);
        for p in 0..points.len() {
            if cons.constraint[p] != PointConstraint::Free
                || unscored_points.get(p).copied().unwrap_or(false)
            {
                continue;
            }
            match (input_is_dir[p], is_dir[p]) {
                (true, false) => to_finite += 1,
                (false, true) => to_direction += 1,
                _ => {}
            }
        }
        // The decision in one line.
        let unconverged = match last_end {
            RoundEnd::Converged => "",
            RoundEnd::SettledAtGuard => {
                "; the final round settled with a distortion held at its step guard"
            }
            RoundEnd::Stopped => "; the final round stopped on its iteration budget",
        };
        let unscored_clause = if unscored > 0 {
            format!(", {unscored} not scored: too few kept observations")
        } else {
            String::new()
        };
        match sigma {
            Some(s) => progress_info!(
                progress,
                "free points decided at noise {s:.3} px: {to_finite} to finite, \
                 {to_direction} to directions{unscored_clause}{unconverged}"
            ),
            None if !progress.is_cancelled() => progress_info!(
                progress,
                "free points not decided: the final round kept no observation of a \
                 finite point"
            ),
            None => {}
        }
        FreePointDecision {
            sigma_px: noise.sigma_px,
            decided: sigma.is_some(),
            observation_count: noise.observation_count,
            outlier_count: noise.outlier_count,
            converged: last_end == RoundEnd::Converged,
            to_finite,
            to_direction,
            unscored,
        }
    });
    let (norms, _depths) = residual_norms_depths(
        &intrinsics_final.intrinsics,
        &intrinsics_final.image_entry,
        quats,
        trans,
        points,
        is_dir,
        uv,
        obs_img,
        obs_pt,
    );
    let residual_norms = norms
        .iter()
        .map(|&r| {
            if r >= INVALID_RESIDUAL {
                f64::INFINITY
            } else {
                r
            }
        })
        .collect();
    let final_round = last_costs.map(|(loss_scale, prior, spline_penalty)| FinalRound {
        residuals: kept_residuals(
            &intrinsics_final.intrinsics,
            &intrinsics_final.image_entry,
            quats,
            trans,
            points,
            is_dir,
            uv,
            obs_img,
            obs_pt,
            &prev_kept,
        ),
        kept: prev_kept,
        loss_scale,
        prior,
        spline_penalty,
    });
    BundleAdjustment {
        cameras: cams_final,
        residual_norms,
        point_at_infinity: is_dir.to_vec(),
        free_point_decision,
        image_adjustments: returned_adjustments(&adj_state, adjustments, n_img),
        image_priors: image_priors_of(&lenses, &round_widths, derive, &spreads),
        images_at_bound,
        moved_radial_bspline: moved_radial,
        final_round,
        rounds: round_reports,
    }
}

/// The adjustments a solve returns: the state it moved under a per-image
/// release, and the caller's otherwise, zero where the caller gave none.
fn returned_adjustments(
    state: &[IntrinsicAdjustment],
    input: Option<&[IntrinsicAdjustment]>,
    n_img: usize,
) -> Vec<IntrinsicAdjustment> {
    if state.len() == n_img {
        return state.to_vec();
    }
    input.map_or_else(
        || vec![IntrinsicAdjustment::default(); n_img],
        <[_]>::to_vec,
    )
}

/// How close to its bound an adjustment is reported as at it, as a fraction of
/// the bound: far under what a bound means, and wide enough that a held mean's
/// drift or a last short step off the bound does not hide the image.
const REPORTED_AT_BOUND_TOLERANCE: f64 = 1e-3;

/// The components of the adjustments `adj` that are at their bounds, over the
/// parameters each camera releases per image and the images `observed` marks.
fn images_at_bounds(
    lenses: &[Lens<'_>],
    image_camera: &[u32],
    adj: &[IntrinsicAdjustment],
    observed: &[bool],
    bounds: &[f64; IMG_PARAMS],
) -> Vec<ImageAtBound> {
    let mut out = Vec::new();
    for (image, a) in adj.iter().enumerate().filter(|&(i, _)| observed[i]) {
        let released = lenses[image_camera[image] as usize].image_releases();
        for k in (0..IMG_PARAMS).filter(|&k| released[k]) {
            let x = adj_component(a, k);
            if x.abs() >= bounds[k] * (1.0 - REPORTED_AT_BOUND_TOLERANCE) {
                let (parameter, component) = param_kind(k);
                out.push(ImageAtBound {
                    image,
                    parameter,
                    component,
                    upper: x > 0.0,
                });
            }
        }
    }
    out
}

/// The report after a round: the components `now` at their bounds, and those
/// `before` it that belong to images the round did not solve. The re-centring
/// after the round that brought such an image to its bound moves it off the
/// bound by the camera's mean, however little, and no later round takes it back.
fn carry_images_at_bound(
    before: Vec<ImageAtBound>,
    now: Vec<ImageAtBound>,
    solved: &[usize],
) -> Vec<ImageAtBound> {
    let mut out = now;
    for a in before {
        if !solved.contains(&a.image) && !out.contains(&a) {
            out.push(a);
        }
    }
    let column =
        |a: &ImageAtBound| (0..IMG_PARAMS).find(|&k| param_kind(k) == (a.parameter, a.component));
    out.sort_by_key(|a| (a.image, column(a)));
    out
}

/// Each camera's [`ImagePrior`] for the result: the widths its last round ran
/// under and the last derivation's spread, `NaN` for a parameter it does not
/// release per image, and `None` for a camera with no per-image release.
fn image_priors_of(
    lenses: &[Lens<'_>],
    widths: &[ImagePriorWidths],
    derived: bool,
    spreads: &[ImagePriorWidths],
) -> Vec<Option<ImagePrior>> {
    lenses
        .iter()
        .enumerate()
        .map(|(j, lens)| {
            lens.releases_image().then(|| {
                let or_nan = |on: bool, w: f64| if on { w } else { f64::NAN };
                let keep = |w: ImagePriorWidths| ImagePriorWidths {
                    focal: or_nan(lens.opt_image_f, w.focal),
                    principal_point: or_nan(lens.opt_image_pp, w.principal_point),
                    radial_bspline: or_nan(lens.opt_image_radial_bspline, w.radial_bspline),
                    rolling_shutter: or_nan(lens.opt_image_rolling_shutter, w.rolling_shutter),
                };
                ImagePrior {
                    widths: keep(widths[j]),
                    derived,
                    spread: keep(spreads[j]),
                }
            })
        })
        .collect()
}

/// After a round: each camera with a per-image release takes the mean of its
/// released adjustments over its images the round solved, `solved`, and every
/// image of the camera keeps its difference from that mean, so that every
/// image's intrinsics are unchanged and the mean adjustment over `solved` is
/// zero. The principal point moves by the mean offset, `cx += mean(a_x)·m`;
/// the focal takes the mean `t̄` of the log focal scales `t = ln(1 + s)`,
/// `f ← f·exp(t̄)` and `t −= t̄`, which multiplies the focal by the geometric
/// mean of `1 + s` and divides each `1 + s` by it. Applied to every image of
/// the camera, the ones the round did not solve included.
///
/// A camera that releases a radial correction per image moves the mean
/// correction `ē`, which the round held, into its spline, `c ← c + K·ē` and
/// `e_i −= ē`, which changes no image's spline `c + K·e_i` beyond rounding; a
/// camera whose spline is empty keeps `ē` in its images. The mean rates are
/// left where the round held them, having no shared value to move into.
///
/// Returns, per camera, the mean radial correction moved into its spline, zero
/// where none was.
fn recentre_adjustments(
    lenses: &mut [Lens<'_>],
    image_camera: &[u32],
    adj: &mut [IntrinsicAdjustment],
    solved: &[usize],
) -> Vec<[f64; 2]> {
    let mut moved = vec![[0.0; 2]; lenses.len()];
    for (j, lens) in lenses.iter_mut().enumerate() {
        if !lens.releases_image() {
            continue;
        }
        let of_camera: Vec<usize> = solved
            .iter()
            .copied()
            .filter(|&i| image_camera[i] as usize == j)
            .collect();
        if of_camera.is_empty() {
            continue;
        }
        let n = of_camera.len() as f64;
        let images: Vec<usize> = (0..adj.len())
            .filter(|&i| image_camera[i] as usize == j)
            .collect();
        if lens.opt_image_pp {
            let m = f64::from(lens.base.width.min(lens.base.height));
            let mut mean = [0.0; 2];
            for &i in &of_camera {
                mean[0] += adj[i].principal_point[0];
                mean[1] += adj[i].principal_point[1];
            }
            mean = [mean[0] / n, mean[1] / n];
            lens.pp = [lens.pp[0] + mean[0] * m, lens.pp[1] + mean[1] * m];
            for &i in &images {
                adj[i].principal_point[0] -= mean[0];
                adj[i].principal_point[1] -= mean[1];
            }
        }
        if lens.opt_image_f {
            let mean = of_camera
                .iter()
                .map(|&i| log_focal_scale(adj[i].focal))
                .sum::<f64>()
                / n;
            lens.f *= mean.exp();
            for &i in &images {
                adj[i].focal = (log_focal_scale(adj[i].focal) - mean).exp_m1();
            }
        }
        if lens.opt_image_radial_bspline && !lens.bspline.is_empty() {
            let mut mean = [0.0; 2];
            for &i in &of_camera {
                mean[0] += adj[i].radial_bspline[0];
                mean[1] += adj[i].radial_bspline[1];
            }
            mean = [mean[0] / n, mean[1] / n];
            lens.bspline = image_spline(&lens.bspline, mean);
            for &i in &images {
                adj[i].radial_bspline[0] -= mean[0];
                adj[i].radial_bspline[1] -= mean[1];
            }
            moved[j] = mean;
        }
    }
    moved
}

/// The weighted median of `(value, weight)` samples: the smallest value at
/// which the cumulative weight, in increasing order of value, reaches half the
/// total. `NaN` for no sample of positive weight.
fn weighted_median(samples: &mut [(f64, f64)]) -> f64 {
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = samples.iter().map(|s| s.1).sum();
    if total.is_nan() || total <= 0.0 {
        return f64::NAN;
    }
    let mut cumulative = 0.0;
    for &(value, weight) in samples.iter() {
        cumulative += weight;
        if cumulative >= 0.5 * total {
            return value;
        }
    }
    samples.last().map_or(f64::NAN, |s| s.0)
}

/// The spread `s` of de-shrunk deviations `(d̂, v)` over `slots` of `dev`,
/// each sample of variance `s² + v`: `s² = max(0, m² − median_w v)` with
/// `m = 1.4826·median_w |d̂ − c|`, `c` each slot's weighted median of `d̂`,
/// and every median weighted by `1/(s² + v)`.
///
/// The weight is each sample's precision as a sample of the spread, so an
/// image whose own noise swamps the spread counts little and images whose
/// noise is well under it count alike. Since it reads `s`, it is iterated from
/// the round's width, the current estimate, with `s` never under `floor` in
/// the weight. The centre is each slot's weighted median rather than the mean
/// the deviations are taken from, so an image that moves the mean by its share,
/// which moves every deviation alike, does not widen the spread.
fn robust_spread(dev: &[Vec<(f64, f64)>], slots: &[usize], start: f64, floor: f64) -> f64 {
    let mut s = start;
    for _ in 0..8 {
        let weight_of = |v: f64| {
            let w = s.max(floor);
            1.0 / (w * w + v)
        };
        let mut distances: Vec<(f64, f64)> = Vec::new();
        let mut variances: Vec<(f64, f64)> = Vec::new();
        for &k in slots {
            let mut signed: Vec<(f64, f64)> =
                dev[k].iter().map(|&(d, v)| (d, weight_of(v))).collect();
            let centre = weighted_median(&mut signed);
            for &(d, v) in &dev[k] {
                distances.push(((d - centre).abs(), weight_of(v)));
                variances.push((v, weight_of(v)));
            }
        }
        let m = 1.4826 * weighted_median(&mut distances);
        let next = (m * m - weighted_median(&mut variances)).max(0.0).sqrt();
        let settled = (next - s).abs() <= 1e-6 * s.max(floor);
        s = next;
        if settled {
            break;
        }
    }
    s
}

/// Derive one camera's prior widths for the next round from the round just
/// finished: per released parameter, the robust spread of the images'
/// deviations from their mean, with the round's prior pull undone and the
/// measurement noise subtracted, clamped to `[floor, loose]`. The focal's
/// parameter is the log focal scale `ln(1 + s)` ([`adj_component`]), the one
/// the round solved and its prior held.
///
/// `samples` holds each image of the camera the round solved: its adjustment,
/// and the inverse `H_i⁻¹` of its data-only block over the adjustment slots
/// ([`ImageRoundResult::inv_info`]); `released` says which of the
/// [`IMG_PARAMS`] parameters the camera releases. The deviation `d_i` from the mean is
/// de-shrunk as `d̂_i = (I + H_i⁻¹·W)·d_i`, with `W = σ_prior²·P⁻¹` the
/// round's prior curvature (`P` its prior variances, `σ_prior` the level its
/// weight was stated at), every released parameter together: exactly the
/// pull the round's prior had on the image's own block. The adjustment's
/// variance, its covariance `V_i = σ_noise²·H_i⁻¹` with every other image held,
/// is read at `σ_noise`, the level of the round's solved residuals. The spread is
/// [`robust_spread`]'s; the principal point pools its two axes as two samples
/// per image, the radial correction its two coefficients and the rates their
/// three components. An image with a component of a parameter at its bound
/// ([`ImagePriorOptions::bound`]) gives no sample of that parameter,
/// since the bound set the deviation and not the data. A parameter with fewer
/// than two images of usable variance keeps the loose width and reports a
/// `NaN` spread. Returns the next widths and the spreads.
fn derive_image_prior_widths(
    samples: &[(IntrinsicAdjustment, Option<ImageParamsMatrix>)],
    released: [bool; IMG_PARAMS],
    round: ImagePriorWidths,
    sigma_prior: f64,
    sigma_noise: f64,
    options: &ImagePriorOptions,
) -> (ImagePriorWidths, ImagePriorWidths) {
    let mut next = options.loose;
    let mut spread = ImagePriorWidths::NAN;
    if samples.is_empty() {
        return (next, spread);
    }
    // The four kinds of parameter, each with its slots in the order of
    // `IMG_PARAMS` and its field of the widths.
    const KINDS: [&[usize]; 4] = [&[0], &[1, 2], &[3, 4], &[5, 6, 7]];
    let get = |mut w: ImagePriorWidths, kind: usize| *width_of_kind(&mut w, kind);
    let kind_of = |k: usize| KINDS.iter().position(|slots| slots.contains(&k)).unwrap();
    let n = samples.len() as f64;
    let mut mean = [0.0; IMG_PARAMS];
    for (a, _) in samples {
        for (k, m) in mean.iter_mut().enumerate() {
            *m += adj_component(a, k);
        }
    }
    for m in mean.iter_mut() {
        *m /= n;
    }
    let prior_curvature = SVector::<f64, IMG_PARAMS>::from_fn(|k, _| {
        if released[k] {
            let w = get(round, kind_of(k));
            sigma_prior * sigma_prior / (w * w)
        } else {
            0.0
        }
    });
    // Per slot (in the order of `IMG_PARAMS`): the de-shrunk deviation `d̂` of
    // each image with a usable variance, and that variance `v`; and per
    // parameter kind how many images have one.
    let mut dev: [Vec<(f64, f64)>; IMG_PARAMS] = Default::default();
    let mut weighted_images = [0usize; 4];
    let bounds = options.component_bounds();
    for (a, inv) in samples {
        let Some(inv) = inv else { continue };
        let v_mat = inv * (sigma_noise * sigma_noise);
        let d = SVector::<f64, IMG_PARAMS>::from_fn(|k, _| {
            if released[k] {
                adj_component(a, k) - mean[k]
            } else {
                0.0
            }
        });
        let d_hat = d + inv * prior_curvature.component_mul(&d);
        let mut bounded = [false; 4];
        for k in (0..IMG_PARAMS).filter(|&k| released[k]) {
            bounded[kind_of(k)] |= at_bound(adj_component(a, k), bounds[k]).is_some();
        }
        let mut counted = [false; 4];
        for k in 0..IMG_PARAMS {
            if !released[k] || bounded[kind_of(k)] {
                continue;
            }
            let v = v_mat[(k, k)];
            if !(v.is_finite() && v > 0.0) {
                continue;
            }
            dev[k].push((d_hat[k], v));
            counted[kind_of(k)] = true;
        }
        for kind in 0..4 {
            weighted_images[kind] += usize::from(counted[kind]);
        }
    }
    for (kind, slots) in KINDS.iter().enumerate() {
        if !released[slots[0]] || weighted_images[kind] < 2 {
            continue;
        }
        let floor = get(options.floor, kind);
        let s = robust_spread(&dev, slots, get(round, kind), floor);
        *width_of_kind(&mut spread, kind) = s;
        *width_of_kind(&mut next, kind) = s.max(floor).min(get(options.loose, kind));
    }
    (next, spread)
}

/// The width of one kind of per-image parameter, the kinds in the order of
/// [`IMG_PARAMS`]: the focal, the principal point, the radial correction and
/// the rolling-shutter rates.
fn width_of_kind(w: &mut ImagePriorWidths, kind: usize) -> &mut f64 {
    match kind {
        0 => &mut w.focal,
        1 => &mut w.principal_point,
        2 => &mut w.radial_bspline,
        _ => &mut w.rolling_shutter,
    }
}

#[cfg(test)]
mod tests;
