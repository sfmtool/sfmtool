// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pose-only refinement of many images against fixed points: each image's
//! pose refined from the pose it has, through its own intrinsics with its
//! rolling shutter, under the bundle adjuster's soft-L1 loss at a scale in
//! units of the noise level σ, each image an independent six-parameter problem
//! run in parallel with the others. The design is
//! `specs/core/geometry/image-pose-refinement.md`.
//!
//! The projection, its Jacobian and the loss are the bundle adjuster's: the
//! camera's `ray_to_pixel_with_jacobian` (a central difference for models
//! without one, through `project_with_jac`), the pose block
//! `compose_pose_jacobian`, and the per-component soft-L1 `rho` with its
//! second-order scaling `robust_scales`.

use std::sync::atomic::{AtomicUsize, Ordering};

use nalgebra::{Matrix6, UnitQuaternion, Vector3, Vector6};
use rayon::prelude::*;

use super::{
    check_inputs, normalized_dir, rho, robust_scales, BaCameras, BaInputError,
    DEFAULT_PASS_LOSS_SCALE_SIGMAS, INVALID_RESIDUAL,
};
use crate::geometry::pose_refine::{compose_pose_jacobian, project_with_jac};
use crate::geometry::pose_residual::{in_front, observed_ray};
use crate::progress::Progress;
use crate::CameraIntrinsics;

/// The most rungs of one iteration's damping ladder, as in `refine_absolute_pose`.
const LADDER_RUNGS: usize = 12;

/// The settings of [`refine_image_poses`]. Every bound is in units of the
/// noise level σ the call is given, so one setting means the same on every
/// capture, at every image size.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePoseRefinementOptions {
    /// The loss scales, in units of σ, of the solves run one after another
    /// from the start pose, each from where the one before it ended, so that
    /// a start far from the minimum is first pulled by every observation with
    /// a bounded weight and then fitted to the ones that agree. The last
    /// entry is the scale of every solve after the set-aside test and of the
    /// reported costs. The passes' schedule,
    /// [`DEFAULT_PASS_LOSS_SCALE_SIGMAS`] (40, 16, 8), by default. At least
    /// one entry, each positive and finite.
    pub loss_scale_sigmas: Vec<f64>,
    /// After the schedule, an observation in the solve whose residual norm is
    /// over `set_aside_sigmas · σ` is set aside and the last scale's solve is
    /// run again without it. 5 by default, the mismatch test's bound.
    /// Positive; `+∞` sets nothing aside.
    pub set_aside_sigmas: f64,
    /// A set-aside observation whose residual norm is under
    /// `readmit_sigmas · σ` at a later test is taken back into the solve. 4
    /// by default, the mismatch test's. Positive and at most
    /// `set_aside_sigmas`.
    pub readmit_sigmas: f64,
    /// The most times the set-aside test and the solve after it are run. 3
    /// by default; 0 runs the schedule alone.
    pub max_set_aside_rounds: usize,
    /// An observation within `inlier_sigmas · σ` agrees with the pose: the
    /// inlier counts of the report, and the stuck test, count them. 5 by
    /// default, the image classes' inlier test. Positive; `+∞` counts every
    /// valid residual as within.
    pub inlier_sigmas: f64,
    /// A refinement that converged is reported stuck where under this share
    /// of the image's observations is within `inlier_sigmas · σ` at its
    /// pose, and fitting otherwise: the image classes' stuck test, at their
    /// default, 0.5. In `[0, 1]`.
    pub stuck_fraction: f64,
    /// The Levenberg–Marquardt iteration budget of each solve. 50 by default.
    /// At least 1.
    pub max_iters: usize,
    /// An image with fewer observations of finite points than this is not
    /// refined. 6 by default, the image classes' `min_observations`: twice
    /// the three observations that fix a pose exactly. An observation of a
    /// point at infinity constrains the rotation alone, so it is not counted.
    /// At least 3.
    pub min_observations: usize,
}

impl Default for ImagePoseRefinementOptions {
    fn default() -> Self {
        Self {
            loss_scale_sigmas: DEFAULT_PASS_LOSS_SCALE_SIGMAS.to_vec(),
            set_aside_sigmas: 5.0,
            readmit_sigmas: 4.0,
            max_set_aside_rounds: 3,
            inlier_sigmas: 5.0,
            stuck_fraction: 0.5,
            max_iters: 50,
            min_observations: 6,
        }
    }
}

impl ImagePoseRefinementOptions {
    /// The refusals of the settings, as [`refine_image_poses`] documents them.
    pub(super) fn check(&self) -> Result<(), ImagePoseRefinementError> {
        let setting = |setting, value, requirement| ImagePoseRefinementError::Setting {
            setting,
            value,
            requirement,
        };
        if self.loss_scale_sigmas.is_empty() {
            return Err(setting(
                "loss_scale_sigmas",
                0.0,
                "at least one entry (the value is the entry count)",
            ));
        }
        if let Some(&v) = self
            .loss_scale_sigmas
            .iter()
            .find(|v| !(v.is_finite() && **v > 0.0))
        {
            return Err(setting(
                "loss_scale_sigmas",
                v,
                "every entry positive and finite",
            ));
        }
        if self.set_aside_sigmas.is_nan() || self.set_aside_sigmas <= 0.0 {
            return Err(setting(
                "set_aside_sigmas",
                self.set_aside_sigmas,
                "positive (+inf sets nothing aside)",
            ));
        }
        if !(self.readmit_sigmas > 0.0 && self.readmit_sigmas <= self.set_aside_sigmas) {
            return Err(setting(
                "readmit_sigmas",
                self.readmit_sigmas,
                "positive and at most set_aside_sigmas",
            ));
        }
        if self.inlier_sigmas.is_nan() || self.inlier_sigmas <= 0.0 {
            return Err(setting(
                "inlier_sigmas",
                self.inlier_sigmas,
                "positive (+inf counts every valid residual)",
            ));
        }
        if !(0.0..=1.0).contains(&self.stuck_fraction) {
            return Err(setting("stuck_fraction", self.stuck_fraction, "in [0, 1]"));
        }
        if self.max_iters == 0 {
            return Err(setting("max_iters", 0.0, "at least 1"));
        }
        if self.min_observations < 3 {
            return Err(setting(
                "min_observations",
                self.min_observations as f64,
                "at least 3",
            ));
        }
        Ok(())
    }
}

/// How the refinement of one image ended. The words for a converged image,
/// and for one with too few observations, are the image classes'
/// ([`super::ImageClass`]), each at the same test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImagePoseRefinementEnd {
    /// The last solve converged, and at least `stuck_fraction` of the
    /// image's observations are within `inlier_sigmas · σ` at the pose.
    Fitting,
    /// The last solve converged, but under `stuck_fraction` of the image's
    /// observations are within `inlier_sigmas · σ` at the pose: a pose the
    /// data do not support, such as the nearest minimum to a start too far
    /// off for a local refinement. The pose is written; a caller resects the
    /// image from no pose instead.
    Stuck,
    /// The last solve ran out of its iteration budget before its cost
    /// stopped falling. The pose it reached is written.
    NotConverged,
    /// Not refined: the image has fewer than `min_observations` observations
    /// of finite points. Its pose is left as it was.
    Unconstrained,
    /// Not refined, or stopped part way: the call was cancelled. Its pose is
    /// left as it was.
    Cancelled,
}

/// What [`refine_image_poses`] did with one image.
#[derive(Clone, Debug, PartialEq)]
pub struct ImagePoseRefinement {
    /// The image's index.
    pub image: usize,
    /// How its refinement ended.
    pub end: ImagePoseRefinementEnd,
    /// The Levenberg–Marquardt iterations of every solve, each one
    /// linearization of the image's observations in the solve.
    pub iterations: usize,
    /// The cost evaluations of every solve's damping ladders, each over the
    /// image's observations in the solve.
    pub evaluations: usize,
    /// The observations the call reads: the image's observations of placed
    /// points (a finite row) whose pixel is finite.
    pub observations: usize,
    /// Of `observations`, those of finite points, which `min_observations`
    /// is compared with.
    pub observations_of_finite_points: usize,
    /// Of `observations`, those in the last solve.
    pub used: usize,
    /// Of the observations the last set-aside test kept, those whose residual
    /// norm at the pose is over the last loss scale: where the soft-L1 loss
    /// is nearer to linear than to quadratic, so each pulls on the pose with
    /// a bounded weight.
    pub down_weighted: usize,
    /// Of `observations`, those not in the last solve: set aside by the last
    /// set-aside test, or with no valid residual at the start of that solve.
    pub set_aside: usize,
    /// Of `observations`, those within `inlier_sigmas · σ` at the start pose.
    pub inliers_before: usize,
    /// Of `observations`, those within `inlier_sigmas · σ` at the pose the
    /// image ends at, which is its start where it was not refined.
    pub inliers_after: usize,
    /// The soft-L1 cost, px², at the last loss scale over every one of
    /// `observations` at the start pose, an observation with no valid
    /// residual at the bundle adjuster's penalty.
    pub start_cost: f64,
    /// The same cost at the pose the image ends at.
    pub cost: f64,
}

impl ImagePoseRefinement {
    /// Whether the last solve converged: [`ImagePoseRefinementEnd::Fitting`]
    /// or [`ImagePoseRefinementEnd::Stuck`].
    pub fn converged(&self) -> bool {
        matches!(
            self.end,
            ImagePoseRefinementEnd::Fitting | ImagePoseRefinementEnd::Stuck
        )
    }

    /// Whether the image fits its observations at the pose it reached:
    /// [`ImagePoseRefinementEnd::Fitting`].
    pub fn fits(&self) -> bool {
        self.end == ImagePoseRefinementEnd::Fitting
    }
}

/// The refusals of [`refine_image_poses`]. Nothing is written on an error.
#[derive(Clone, Debug, PartialEq)]
pub enum ImagePoseRefinementError {
    /// An array length, an observation's index or a camera the bundle
    /// adjuster refuses, as [`super::bundle_adjust_solve`] reports it.
    Input(BaInputError),
    /// An entry of `images` names an image past the poses.
    ImageOutOfRange {
        /// The entry's position in `images`.
        entry: usize,
        /// The image it names.
        image: u32,
        /// How many images there are.
        num_images: usize,
    },
    /// `images` names an image twice.
    ImageRepeated {
        /// The image.
        image: u32,
    },
    /// An image to refine has a start pose with a component that is not
    /// finite: there is no pose to refine from.
    StartPose {
        /// The image.
        image: u32,
    },
    /// `sigma_px`, or a loss scale it makes, is not positive and finite, or
    /// the loss scale's square is not finite.
    Sigma {
        /// The value given, or the scale.
        value: f64,
    },
    /// A setting of [`ImagePoseRefinementOptions`] outside its range.
    Setting {
        /// The setting, named as its field is.
        setting: &'static str,
        /// The value given.
        value: f64,
        /// What it must be.
        requirement: &'static str,
    },
}

impl std::fmt::Display for ImagePoseRefinementError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(e) => e.fmt(f),
            Self::ImageOutOfRange {
                entry,
                image,
                num_images,
            } => write!(
                f,
                "images[{entry}] names image {image}, past the {num_images} images"
            ),
            Self::ImageRepeated { image } => write!(f, "images names image {image} twice"),
            Self::StartPose { image } => write!(
                f,
                "image {image} has a start pose with a component that is not finite"
            ),
            Self::Sigma { value } => write!(
                f,
                "sigma_px, or a loss scale it makes, is {value}, not positive and finite"
            ),
            Self::Setting {
                setting,
                value,
                requirement,
            } => write!(f, "{setting} is {value}, not {requirement}"),
        }
    }
}

impl std::error::Error for ImagePoseRefinementError {}

impl From<BaInputError> for ImagePoseRefinementError {
    fn from(e: BaInputError) -> Self {
        Self::Input(e)
    }
}

/// Refines the poses of the images `images` names against the points, which
/// do not move, each image from the pose it has, independently of every other
/// image and in parallel with them.
///
/// **What it reads.** Of each image, every observation whose point is placed
/// (its row of `points` finite) and whose pixel is finite: an observation of a
/// finite point constrains the whole pose, and one of a point at infinity
/// (`point_at_infinity`, a direction, normalized as the solve normalizes it)
/// the rotation alone. An image with fewer than `options.min_observations`
/// observations of finite points is not refined and is reported
/// [`ImagePoseRefinementEnd::Unconstrained`]; the rest of the batch runs
/// as it would without it.
///
/// **The intrinsics.** Each image is read through its camera,
/// `cameras.cameras[cameras.image_camera[i]]`, with its entry of
/// `cameras.image_adjustments` applied on its camera's entry of
/// `cameras.rolling_shutter_scanlines`, as the bundle adjuster reads it, so a
/// per-image focal, principal point, radial correction and rolling shutter are
/// all applied, and held. `cameras.releases` and `cameras.bspline_trend` are
/// not read: nothing but the poses moves.
///
/// **The solves.** Each image's six pose parameters are solved by
/// Levenberg–Marquardt over a local `SO(3) × ℝ³` step, with the bundle
/// adjuster's projection and Jacobian and its per-component soft-L1 loss,
/// first at each scale of `options.loss_scale_sigmas` times `sigma_px` in
/// turn, each from where the one before ended. Then, up to
/// `options.max_set_aside_rounds` times, an observation in the solve whose
/// residual norm is over `options.set_aside_sigmas · σ` is set aside, one set
/// aside under `options.readmit_sigmas · σ` is taken back, and the last
/// scale's solve is run again, until the test changes nothing. A test that
/// would leave fewer than `options.min_observations` observations of finite
/// points in the solve changes nothing. A solve leaves out an observation
/// that has no valid residual at its start: a point not in front of the
/// camera by the rule of `pose_residual`, or outside the lens's domain. A
/// solve ends converged when two accepted steps in a row each lower the cost
/// by less than `1e-8` of it, or no rung of a damping ladder lowers it, and
/// not converged when it runs out of `options.max_iters` iterations.
///
/// **The noise level.** `sigma_px` is the caller's: the per-axis σ of the
/// residuals the points were placed at, such as the capture's σ that
/// [`super::median_noise`] measures after the solve that placed them. The
/// refined images' own residuals at their start poses are not read for it,
/// since they measure how far each start is off rather than the noise.
///
/// **The end.** The last solve's end decides the image's: not converged, or
/// converged and then fitting where at least `options.stuck_fraction` of the
/// image's observations are within `options.inlier_sigmas · σ` at its pose,
/// and stuck otherwise. A refined image's pose is written whatever its end,
/// so that a caller reads the report rather than finding the start returned;
/// one not refined, or cancelled, keeps the pose it had. The report has one
/// entry per entry of `images`, in that order.
///
/// **Order and threads.** Each image's solves read nothing another image
/// writes, and sum in observation order, so the result does not depend on
/// the thread count or the order of `images`.
///
/// `progress` carries one phase, "Refine image poses", with a count of the
/// images done. A cancel is read before each image and before each
/// iteration: an image whose refinement was stopped, and every image not
/// begun, keeps its pose and is reported [`ImagePoseRefinementEnd::Cancelled`].
///
/// # Errors
///
/// [`ImagePoseRefinementError::Input`] for what [`super::bundle_adjust_solve`]
/// refuses of the same arrays (a length, an observation's image or point
/// index, the cameras); [`ImagePoseRefinementError::ImageOutOfRange`] and
/// [`ImagePoseRefinementError::ImageRepeated`] for `images`;
/// [`ImagePoseRefinementError::StartPose`] for an image to refine whose start
/// pose is not finite; [`ImagePoseRefinementError::Sigma`] for a `sigma_px`,
/// or a product of it and a loss scale, that is not positive and finite or
/// whose square is not finite; and
/// [`ImagePoseRefinementError::Setting`] for settings outside their ranges.
/// Nothing is written on an error.
#[allow(clippy::too_many_arguments)]
pub fn refine_image_poses(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    images: &[u32],
    sigma_px: f64,
    options: &ImagePoseRefinementOptions,
    progress: &Progress<'_>,
) -> Result<Vec<ImagePoseRefinement>, ImagePoseRefinementError> {
    refine_image_poses_judged_at(
        cameras,
        quats,
        trans,
        points,
        point_at_infinity,
        uv,
        obs_img,
        obs_pt,
        images,
        sigma_px,
        sigma_px,
        options,
        progress,
    )
}

/// [`refine_image_poses`] with the noise level the refined poses are judged at
/// given apart from the one they are refined at: `sigma_px` sets the loss
/// scales and the set-aside bounds, and `placement_sigma_px` the bound
/// `options.inlier_sigmas · placement_sigma_px` of the report's inlier counts
/// and of the placement test, fitting or stuck. The poses do not depend on
/// `placement_sigma_px`. A caller whose σ understates the noise, as an image
/// subset's does, states the noise it expects here. An error as
/// [`refine_image_poses`] returns it; a `placement_sigma_px` that is not
/// positive and finite is [`ImagePoseRefinementError::Sigma`] too.
#[allow(clippy::too_many_arguments)]
pub(super) fn refine_image_poses_judged_at(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    images: &[u32],
    sigma_px: f64,
    placement_sigma_px: f64,
    options: &ImagePoseRefinementOptions,
    progress: &Progress<'_>,
) -> Result<Vec<ImagePoseRefinement>, ImagePoseRefinementError> {
    let n_img = quats.len();
    let (_, is_dir) = check_inputs(
        cameras,
        n_img,
        trans.len(),
        points.len(),
        uv,
        obs_img,
        obs_pt,
        point_at_infinity,
        None,
        None,
        false,
    )?;
    options.check()?;
    for value in [sigma_px, placement_sigma_px] {
        if !(value.is_finite() && value > 0.0) {
            return Err(ImagePoseRefinementError::Sigma { value });
        }
    }
    if let Some(s) = options
        .loss_scale_sigmas
        .iter()
        .map(|k| k * sigma_px)
        .find(|s| !((s * s).is_finite() && *s > 0.0))
    {
        return Err(ImagePoseRefinementError::Sigma { value: s });
    }
    let mut slot = vec![usize::MAX; n_img];
    for (entry, &image) in images.iter().enumerate() {
        let i = image as usize;
        if i >= n_img {
            return Err(ImagePoseRefinementError::ImageOutOfRange {
                entry,
                image,
                num_images: n_img,
            });
        }
        if slot[i] != usize::MAX {
            return Err(ImagePoseRefinementError::ImageRepeated { image });
        }
        let q = quats[i].coords;
        let t = trans[i];
        if !(q.iter().all(|c| c.is_finite()) && t.iter().all(|c| c.is_finite())) {
            return Err(ImagePoseRefinementError::StartPose { image });
        }
        slot[i] = entry;
    }

    // Each image's observations the call reads, in observation order, with
    // its point as the solve reads it: a direction normalized.
    let rows_of: Vec<Vec<Row>> = {
        let mut rows: Vec<Vec<Row>> = vec![Vec::new(); images.len()];
        for (o, (&i, &p)) in obs_img.iter().zip(obs_pt).enumerate() {
            let s = slot[i as usize];
            if s == usize::MAX {
                continue;
            }
            let p = p as usize;
            let dir = is_dir[p];
            let x = if dir {
                normalized_dir(points[p])
            } else {
                points[p]
            };
            if x.iter().all(|c| c.is_finite()) && uv[o].iter().all(|c| c.is_finite()) {
                rows[s].push(Row {
                    x: Vector3::new(x[0], x[1], x[2]),
                    dir,
                    uv: uv[o],
                });
            }
        }
        rows
    };

    let phase = progress.phase("Refine image poses");
    let total = images.len() as u64;
    let done = AtomicUsize::new(0);
    let quats_in: &[UnitQuaternion<f64>] = quats;
    let trans_in: &[Vector3<f64>] = trans;
    let results: Vec<(ImagePoseRefinement, Option<Pose>)> = images
        .par_iter()
        .zip(rows_of.par_iter())
        .map(|(&image, rows)| {
            let i = image as usize;
            let camera = cameras.image_intrinsics(i);
            let out = refine_one(
                &camera,
                i,
                rows,
                (quats_in[i], trans_in[i]),
                (sigma_px, placement_sigma_px),
                options,
                &|| phase.is_cancelled(),
            );
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            phase.count(d as u64, Some(total), "image");
            out
        })
        .collect();
    drop(phase);

    let mut report = Vec::with_capacity(results.len());
    for (entry, pose) in results {
        if let Some((q, t)) = pose {
            quats[entry.image] = q;
            trans[entry.image] = t;
        }
        report.push(entry);
    }
    Ok(report)
}

/// A world-to-camera pose: a rotation and a translation.
type Pose = (UnitQuaternion<f64>, Vector3<f64>);

/// One observation as the refinement reads it.
#[derive(Clone, Debug)]
struct Row {
    /// The point, or the unit direction where `dir`.
    x: Vector3<f64>,
    /// Whether the point is at infinity.
    dir: bool,
    /// The observed pixel.
    uv: [f64; 2],
}

/// One image's observations with their rays and the camera they are read
/// through: what every solve of the image evaluates.
struct ImageProblem<'a> {
    camera: &'a CameraIntrinsics,
    analytic: bool,
    rows: &'a [Row],
    /// Each row's ray, `pixel_to_ray(uv)`, for the in-front rule.
    rays: Vec<Option<Vector3<f64>>>,
}

impl ImageProblem<'_> {
    /// The camera-frame point of row `k` at the pose, and its rotated point
    /// `R·x`.
    fn camera_point(&self, k: usize, (q, t): &Pose) -> (Vector3<f64>, Vector3<f64>) {
        let row = &self.rows[k];
        let rot = q * row.x;
        (rot, if row.dir { rot } else { rot + t })
    }

    /// Row `k`'s residual `(u − u_obs, v − v_obs)` at the pose, `None` where
    /// it has none: its point not in front by the rule of `pose_residual`,
    /// or outside the lens's domain.
    fn residual(&self, k: usize, pose: &Pose) -> Option<[f64; 2]> {
        let (_, c) = self.camera_point(k, pose);
        if !(c.iter().all(|v| v.is_finite()) && in_front(self.camera, self.rays[k].as_ref(), &c)) {
            return None;
        }
        let (u, v) = self.camera.ray_to_pixel([c.x, c.y, c.z])?;
        let uv = self.rows[k].uv;
        Some([u - uv[0], v - uv[1]])
    }

    /// Row `k`'s residual norm at the pose, `+∞` where it has none.
    fn residual_norm(&self, k: usize, pose: &Pose) -> f64 {
        self.residual(k, pose)
            .map_or(f64::INFINITY, |[du, dv]| du.hypot(dv))
    }

    /// The soft-L1 cost at the squared scale `s2` over the rows `rows`, as
    /// the bundle adjuster sums it: each component's `s2·ρ(r²/s2)`, and one
    /// penalty term for a row with no residual. Summed in row order.
    fn cost(&self, rows: impl Iterator<Item = usize>, pose: &Pose, s2: f64) -> f64 {
        rows.map(|k| match self.residual(k, pose) {
            Some([du, dv]) => s2 * (rho(du * du / s2) + rho(dv * dv / s2)),
            None => s2 * rho(INVALID_RESIDUAL * INVALID_RESIDUAL / s2),
        })
        .sum()
    }
}

/// How one solve ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SolveEnd {
    Converged,
    NotConverged,
    Cancelled,
}

/// The work one image's solves did, for its report.
#[derive(Default)]
struct Work {
    iterations: usize,
    evaluations: usize,
}

/// One Levenberg–Marquardt solve of the pose over the rows `used` at the
/// squared loss scale `s2`, from `pose`. Rows that have no residual at the
/// start are left out. Returns the pose reached, never of a higher cost than
/// the start over the rows solved, how the solve ended and the count of rows
/// it solved over.
fn solve(
    problem: &ImageProblem<'_>,
    used: &[usize],
    mut pose: Pose,
    s2: f64,
    max_iters: usize,
    work: &mut Work,
    cancelled: &dyn Fn() -> bool,
) -> (Pose, SolveEnd, usize) {
    let rows: Vec<usize> = used
        .iter()
        .copied()
        .filter(|&k| problem.residual(k, &pose).is_some())
        .collect();
    let mut prev = problem.cost(rows.iter().copied(), &pose, s2);
    work.evaluations += 1;
    let mut lambda = 1e-3;
    let mut tiny = 0usize;
    for _ in 0..max_iters {
        if cancelled() {
            return (pose, SolveEnd::Cancelled, rows.len());
        }
        work.iterations += 1;
        // The normal equations of the robust problem, with the bundle
        // adjuster's second-order scaling of each component's row.
        let mut jtj = Matrix6::<f64>::zeros();
        let mut jtr = Vector6::<f64>::zeros();
        for &k in &rows {
            let (rot, c) = problem.camera_point(k, &pose);
            let projected = if c.iter().all(|v| v.is_finite())
                && in_front(problem.camera, problem.rays[k].as_ref(), &c)
            {
                project_with_jac(problem.camera, c, problem.analytic)
            } else {
                None
            };
            // No longer seen: the penalty residual with a zero row, so it is
            // costed but does not steer the step.
            let (res, jp) = match projected {
                Some(((u, v), jp)) => {
                    let uv = problem.rows[k].uv;
                    ([u - uv[0], v - uv[1]], jp)
                }
                None => ([INVALID_RESIDUAL, 0.0], [[0.0; 3]; 2]),
            };
            let mut ji = compose_pose_jacobian(&jp, &rot);
            if problem.rows[k].dir {
                // A direction does not move with the translation.
                for row in &mut ji {
                    row[3..].fill(0.0);
                }
            }
            for a in 0..2 {
                let (js, rs) = robust_scales(res[a] * res[a] / s2);
                let r = res[a] * rs;
                for col in 0..6 {
                    let jc = ji[a][col] * js;
                    jtr[col] += jc * r;
                    for col2 in col..6 {
                        jtj[(col, col2)] += jc * ji[a][col2] * js;
                    }
                }
            }
        }
        for col in 0..6 {
            for col2 in 0..col {
                jtj[(col, col2)] = jtj[(col2, col)];
            }
        }

        let mut improved = false;
        for _ in 0..LADDER_RUNGS {
            if cancelled() {
                return (pose, SolveEnd::Cancelled, rows.len());
            }
            let mut damped = jtj;
            for d in 0..6 {
                damped[(d, d)] += lambda * jtj[(d, d)].max(1e-12);
            }
            let Some(delta) = damped.cholesky().map(|ch| ch.solve(&(-jtr))) else {
                lambda *= 4.0;
                continue;
            };
            let step_r =
                UnitQuaternion::from_scaled_axis(Vector3::new(delta[0], delta[1], delta[2]));
            let cand = (
                step_r * pose.0,
                pose.1 + Vector3::new(delta[3], delta[4], delta[5]),
            );
            let cost = problem.cost(rows.iter().copied(), &cand, s2);
            work.evaluations += 1;
            if cost < prev {
                let rel = (prev - cost) / prev.max(1e-300);
                pose = cand;
                prev = cost;
                lambda = (lambda * 0.5).max(1e-12);
                improved = true;
                tiny = if rel < 1e-8 { tiny + 1 } else { 0 };
                break;
            }
            lambda *= 4.0;
            if lambda > 1e12 {
                break;
            }
        }
        if !improved || tiny >= 2 {
            return (pose, SolveEnd::Converged, rows.len());
        }
    }
    (pose, SolveEnd::NotConverged, rows.len())
}

/// The refinement of one image from its start pose: the schedule, then the
/// set-aside rounds, at the first of the two noise levels, and the inlier
/// counts and the placement test at the second. Returns the report and the
/// pose to write, `None` where the image keeps its start.
fn refine_one(
    camera: &CameraIntrinsics,
    image: usize,
    rows: &[Row],
    start: Pose,
    (sigma_px, placement_sigma_px): (f64, f64),
    options: &ImagePoseRefinementOptions,
    cancelled: &dyn Fn() -> bool,
) -> (ImagePoseRefinement, Option<Pose>) {
    let problem = ImageProblem {
        camera,
        analytic: camera.model.supports_pixel_jacobian(),
        rows,
        rays: rows.iter().map(|r| observed_ray(camera, &r.uv)).collect(),
    };
    let n = rows.len();
    let finite = |ks: &[usize]| ks.iter().filter(|&&k| !rows[k].dir).count();
    let last_scale = options.loss_scale_sigmas[options.loss_scale_sigmas.len() - 1] * sigma_px;
    let s2_last = last_scale * last_scale;
    let inlier_bound = options.inlier_sigmas * placement_sigma_px;
    // A row with no residual (a norm of `+∞`) is never within, even at an
    // unbounded `inlier_sigmas`.
    let within = |r: f64| r.is_finite() && r <= inlier_bound;
    let inliers = |pose: &Pose| {
        (0..n)
            .filter(|&k| within(problem.residual_norm(k, pose)))
            .count()
    };
    let all: Vec<usize> = (0..n).collect();
    let start_cost = problem.cost(0..n, &start, s2_last);
    let inliers_before = inliers(&start);
    let mut entry = ImagePoseRefinement {
        image,
        end: ImagePoseRefinementEnd::Unconstrained,
        iterations: 0,
        evaluations: 0,
        observations: n,
        observations_of_finite_points: finite(&all),
        used: 0,
        down_weighted: 0,
        set_aside: 0,
        inliers_before,
        inliers_after: inliers_before,
        start_cost,
        cost: start_cost,
    };
    if cancelled() {
        entry.end = ImagePoseRefinementEnd::Cancelled;
        return (entry, None);
    }
    if entry.observations_of_finite_points < options.min_observations {
        return (entry, None);
    }

    let mut work = Work::default();
    let mut pose = start;
    let mut end = SolveEnd::Converged;
    let mut used = 0;
    for &k in &options.loss_scale_sigmas {
        let s = k * sigma_px;
        (pose, end, used) = solve(
            &problem,
            &all,
            pose,
            s * s,
            options.max_iters,
            &mut work,
            cancelled,
        );
        if end == SolveEnd::Cancelled {
            entry.end = ImagePoseRefinementEnd::Cancelled;
            return (entry, None);
        }
    }

    // The set-aside rounds at the last scale.
    let set_aside_bound = options.set_aside_sigmas * sigma_px;
    let readmit_bound = options.readmit_sigmas * sigma_px;
    let mut in_solve = vec![true; n];
    for _ in 0..options.max_set_aside_rounds {
        let next: Vec<bool> = (0..n)
            .map(|k| {
                let r = problem.residual_norm(k, &pose);
                if in_solve[k] {
                    r <= set_aside_bound
                } else {
                    r < readmit_bound
                }
            })
            .collect();
        let kept: Vec<usize> = (0..n).filter(|&k| next[k]).collect();
        if next == in_solve || finite(&kept) < options.min_observations {
            break;
        }
        in_solve = next;
        (pose, end, used) = solve(
            &problem,
            &kept,
            pose,
            s2_last,
            options.max_iters,
            &mut work,
            cancelled,
        );
        if end == SolveEnd::Cancelled {
            entry.end = ImagePoseRefinementEnd::Cancelled;
            return (entry, None);
        }
    }

    let norms: Vec<f64> = (0..n).map(|k| problem.residual_norm(k, &pose)).collect();
    entry.iterations = work.iterations;
    entry.evaluations = work.evaluations;
    entry.used = used;
    entry.down_weighted = (0..n)
        .filter(|&k| in_solve[k] && norms[k].is_finite() && norms[k] > last_scale)
        .count();
    entry.set_aside = n - used;
    entry.inliers_after = norms.iter().filter(|&&r| within(r)).count();
    entry.cost = problem.cost(0..n, &pose, s2_last);
    entry.end = match end {
        SolveEnd::NotConverged => ImagePoseRefinementEnd::NotConverged,
        _ if (entry.inliers_after as f64) >= options.stuck_fraction * n as f64 => {
            ImagePoseRefinementEnd::Fitting
        }
        _ => ImagePoseRefinementEnd::Stuck,
    };
    (entry, Some(pose))
}

#[cfg(test)]
mod tests;
