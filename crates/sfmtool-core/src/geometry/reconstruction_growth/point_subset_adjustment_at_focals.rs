// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The adjustment step at several focal lengths
//! ([`bundle_adjust_point_subset_at_focals`]): take poses solved under one
//! camera, and for each of several cameras that differ from it in focal
//! length, scale the translations to that focal, triangulate every point
//! again, and run the adjustment step ([`bundle_adjust_point_subset`]) from
//! there. See `specs/core/geometry/reconstruction-growth.md` § "The
//! adjustment step at several focals".
//!
//! The observations and poses are in the form the growth steps read (the
//! [module](super::steps) beside this one states it). The function takes no
//! points, because it estimates every point again, and it changes none of its
//! arguments: each focal's poses and points are returned.

use nalgebra::{UnitQuaternion, Vector3};
use rayon::prelude::*;

use super::point_subset_adjustment::{
    bundle_adjust_point_subset, check_length, check_options, select_rows, PointSubsetAdjustment,
    PointSubsetAdjustmentError, PointSubsetAdjustmentOptions,
};
use crate::geometry::bundle_adjust::BaInputError;
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::point_subset::{PointOrder, PointSubsetError, PointSubsetOptions};
use crate::reconstruction::triangulation::{
    triangulate_points_from_observations, ObservationSet, PointRules,
};
use crate::CameraIntrinsics;

/// The most points [`bundle_adjust_point_subset_at_focals`] takes: 2²⁷, the
/// bound [`MAX_COUNTED_IMAGES`](super::MAX_COUNTED_IMAGES) puts on the other
/// count in the growth steps that is the caller's number rather than the
/// length of an array. The function refuses a larger `point_count` rather
/// than ask for the memory of that many rows for each focal.
pub const MAX_ADJUSTED_POINTS: usize = 1 << 27;

/// How far a camera's two focal ratios, `fx / fx_ref` and `fy / fy_ref`, may
/// differ, as a fraction of the first, and still be one translation scale.
/// It is the rounding of a caller that multiplied both focals by one factor,
/// with room to spare; a camera with one focal has one ratio.
const FOCAL_RATIO_TOLERANCE: f64 = 1e-9;

/// One focal's result from [`bundle_adjust_point_subset_at_focals`]: the
/// poses and points the adjustment at that focal ended with, and its score.
#[derive(Clone, Debug)]
pub struct PointSubsetAdjustmentAtFocal {
    /// The number every translation was multiplied by before the points were
    /// triangulated: this camera's focal over the reference camera's.
    pub translation_scale: f64,
    /// One world-to-camera rotation per image, adjusted for the images the
    /// adjustment was given observations of and the input rotation,
    /// normalised, for every other.
    pub quaternions: Vec<UnitQuaternion<f64>>,
    /// One world-to-camera translation per image, adjusted for the images the
    /// adjustment was given observations of and the input translation times
    /// [`Self::translation_scale`] for every other.
    pub translations: Vec<Vector3<f64>>,
    /// One row per point, as [`bundle_adjust_point_subset`] leaves the rows
    /// triangulated at this focal: adjusted, as triangulated, or unplaced.
    /// [`PointSubsetAdjustment::point_at_infinity`] marks the rows that are
    /// unit directions.
    pub points: Vec<[f64; 3]>,
    /// The adjustment's own result: the camera, the residual norms, the
    /// inlier count, denominator and fraction.
    pub adjustment: PointSubsetAdjustment,
}

/// Why [`bundle_adjust_point_subset_at_focals`] returned no result: input it
/// refused, or a cancellation.
#[derive(Debug)]
pub enum PointSubsetAdjustmentAtFocalsError {
    /// `point_count` is above [`MAX_ADJUSTED_POINTS`].
    PointCountTooLarge {
        /// The count given.
        point_count: usize,
    },
    /// The focal of `cameras[camera]` over the reference camera's is not a
    /// positive finite number, so it scales no translation.
    FocalRatio {
        /// The index into `cameras`.
        camera: usize,
        /// That camera's focal (its `fx`).
        focal: f64,
        /// The reference camera's focal (its `fx`).
        reference_focal: f64,
    },
    /// `cameras[camera]` has two focals whose ratios to the reference
    /// camera's differ, so no one number scales the translations.
    FocalRatiosDiffer {
        /// The index into `cameras`.
        camera: usize,
        /// `fx` over the reference camera's `fx`.
        ratio_x: f64,
        /// `fy` over the reference camera's `fy`.
        ratio_y: f64,
    },
    /// What the adjustment step refuses, or its cancellation: an array of the
    /// wrong length, options it does not run, a selection argument, a camera
    /// whose rolling shutter the projection cannot apply, or a cancelled
    /// `Progress`. The camera index of the last is the index into `cameras`.
    Adjustment(PointSubsetAdjustmentError),
}

impl std::fmt::Display for PointSubsetAdjustmentAtFocalsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PointCountTooLarge { point_count } => write!(
                f,
                "there are {point_count} points, more than the {MAX_ADJUSTED_POINTS} the \
                 adjustment at several focals takes"
            ),
            Self::FocalRatio {
                camera,
                focal,
                reference_focal,
            } => write!(
                f,
                "cameras[{camera}] has focal {focal} and the reference camera has focal \
                 {reference_focal}; their ratio must be a positive finite number"
            ),
            Self::FocalRatiosDiffer {
                camera,
                ratio_x,
                ratio_y,
            } => write!(
                f,
                "cameras[{camera}] has {ratio_x} times the reference camera's fx and \
                 {ratio_y} times its fy; the two must be one ratio to scale the translations by"
            ),
            Self::Adjustment(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for PointSubsetAdjustmentAtFocalsError {}

impl From<PointSubsetAdjustmentError> for PointSubsetAdjustmentAtFocalsError {
    fn from(e: PointSubsetAdjustmentError) -> Self {
        Self::Adjustment(e)
    }
}

impl From<Cancelled> for PointSubsetAdjustmentAtFocalsError {
    fn from(_: Cancelled) -> Self {
        Self::Adjustment(PointSubsetAdjustmentError::Cancelled)
    }
}

/// The number a translation solved under `reference_camera` is multiplied by
/// to pose the same images under `camera`: the ratio of the two focals.
///
/// For a fixed set of observed pixels, a camera with `s` times the focal sees
/// through a field `1 / s` as wide, so the scene that explains the pixels is
/// `s` times as deep for its width. Multiplying every translation by `s`
/// moves each camera to `s` times its distance from the world origin along
/// the same direction, which is that change of depth to first order, and
/// leaves the rotations as they are.
fn translation_scale(
    index: usize,
    camera: &CameraIntrinsics,
    reference_camera: &CameraIntrinsics,
) -> Result<f64, PointSubsetAdjustmentAtFocalsError> {
    let (fx, fy) = camera.focal_lengths();
    let (reference_fx, reference_fy) = reference_camera.focal_lengths();
    // The ratio is formed first and each translation multiplied by it, so a
    // caller that computes `translation * (f / f_reference)` gets these bits.
    let ratio_x = fx / reference_fx;
    let ratio_y = fy / reference_fy;
    if !(ratio_x.is_finite() && ratio_x > 0.0) {
        return Err(PointSubsetAdjustmentAtFocalsError::FocalRatio {
            camera: index,
            focal: fx,
            reference_focal: reference_fx,
        });
    }
    if ratio_y.is_nan() || (ratio_y - ratio_x).abs() > FOCAL_RATIO_TOLERANCE * ratio_x {
        return Err(PointSubsetAdjustmentAtFocalsError::FocalRatiosDiffer {
            camera: index,
            ratio_x,
            ratio_y,
        });
    }
    Ok(ratio_x)
}

/// The observations in posed images, in the caller's row order, and the
/// rotations, flattened as the triangulation takes them. They are the same
/// for every focal.
struct PosedObservations {
    point_indexes: Vec<u32>,
    image_indexes: Vec<u32>,
    /// Two values per observation.
    uv: Vec<f64>,
    /// Four values per image, WXYZ, each rotation as the caller gave it.
    quaternions_wxyz: Vec<f64>,
}

/// One focal: scale the translations, triangulate every point, adjust.
#[allow(clippy::too_many_arguments)]
fn adjust_at_focal(
    camera: &CameraIntrinsics,
    scale: f64,
    point_indexes: &[u32],
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    posed: &PosedObservations,
    quaternions: &[UnitQuaternion<f64>],
    translations: &[Vector3<f64>],
    point_count: usize,
    order: &PointOrder,
    subset: &PointSubsetOptions,
    options: &PointSubsetAdjustmentOptions<'_>,
    progress: &Progress<'_>,
) -> Result<PointSubsetAdjustmentAtFocal, PointSubsetAdjustmentError> {
    progress.check_cancel()?;
    let mut translations: Vec<Vector3<f64>> = translations.iter().map(|t| t * scale).collect();
    let flat_translations: Vec<f64> = translations.iter().flat_map(|t| [t.x, t.y, t.z]).collect();
    // Every rule off: each point with two or more rays is the least-squares
    // point of them, and every other point is absent, which is unplaced.
    let triangulated = triangulate_points_from_observations(
        camera,
        ObservationSet {
            uv: &posed.uv,
            obs_image: &posed.image_indexes,
            obs_point: &posed.point_indexes,
            quats_wxyz: &posed.quaternions_wxyz,
            translations: &flat_translations,
            n_tracks: point_count,
        },
        None,
        PointRules::default(),
    );
    let mut points: Vec<[f64; 3]> = triangulated
        .xyzw
        .iter()
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    drop(triangulated);
    let mut quaternions: Vec<UnitQuaternion<f64>> = quaternions
        .iter()
        .map(|q| UnitQuaternion::from_quaternion(q.into_inner()))
        .collect();
    let adjustment = bundle_adjust_point_subset(
        camera,
        point_indexes,
        image_indexes,
        uv,
        None,
        &mut quaternions,
        &mut translations,
        &mut points,
        None,
        order,
        subset,
        options,
        progress,
    )?;
    Ok(PointSubsetAdjustmentAtFocal {
        translation_scale: scale,
        quaternions,
        translations,
        points,
        adjustment,
    })
}

/// Run the adjustment step from the same poses at each of several focal
/// lengths, and return each focal's adjusted poses, points and score.
///
/// `quaternions` and `translations` are one world-to-camera pose per image,
/// solved under `reference_camera`. `cameras` holds the camera at each focal
/// to evaluate; the function reads the focal of each and of the reference
/// camera, and builds no camera of its own. For each camera, independently of
/// the others:
///
/// 1. Every translation is multiplied by the camera's focal over the
///    reference camera's ([`PointSubsetAdjustmentAtFocal::translation_scale`]),
///    and the rotations are kept. That is the pose of the same images under
///    the camera to first order: for fixed pixels, depth grows in proportion
///    to the focal.
/// 2. Every point is triangulated from its observations in the posed images
///    through the camera: [`triangulate_points_from_observations`] with every
///    rule off, over those observations in row order. A point with fewer than
///    two such observations is unplaced.
/// 3. [`bundle_adjust_point_subset`] runs on those poses and points, with
///    every observation a candidate, in `order` under `subset` and `options`.
///
/// The posed images are the ones `subset.images` marks, and every image when
/// it is `None`: the images whose observations triangulate are the images the
/// adjustment adjusts. The observations are the parallel arrays
/// `point_indexes` (nondecreasing), `image_indexes` and `uv`, and
/// `point_count` is how many points they index.
///
/// The function takes no points and no flags of points at infinity. Each
/// point is estimated again at each focal, as a position, and a point the
/// caller holds as a direction is triangulated like any other. A point ends
/// as a direction where the adjustment's storage decision
/// ([`PointSubsetAdjustmentOptions::free_points`]) stores it as one, and
/// [`PointSubsetAdjustment::point_at_infinity`] marks it.
///
/// The triangulation reads each rotation as it is given, and the adjustment
/// starts from it normalised (`q / |q|`). Those are what the bindings
/// `triangulate_points` and `bundle_adjust_point_subset` do with a rotation,
/// so a result here is, bit for bit, the result of those two bindings called
/// one after the other on the same arrays.
///
/// The results are in the order of `cameras`. The cameras are evaluated in
/// parallel, and each result is the one the camera gives when it is evaluated
/// alone: it does not depend on the other cameras or on the number of
/// threads. The inlier denominator is the same for every camera, since it
/// reads no point, no pose and no camera, so the inlier fractions of the
/// results compare.
///
/// `progress` reports two phases, `Select reference observations` and
/// `Adjust at each focal`, the second with a count of the focals finished,
/// and is how the call is asked to stop. The adjustments run in parallel, so
/// their own phases are not reported.
///
/// # Example
///
/// The inlier fraction at each of five focals around the one the poses were
/// solved at:
///
/// ```no_run
/// use nalgebra::{UnitQuaternion, Vector3};
/// use sfmtool_core::geometry::{
///     bundle_adjust_point_subset_at_focals, PointSubsetAdjustmentOptions,
/// };
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::reconstruction::point_subset::{PointOrder, PointSubsetOptions};
/// use sfmtool_core::CameraIntrinsics;
/// # #[allow(clippy::too_many_arguments)]
/// # fn run(
/// #     camera_at: impl Fn(f64) -> CameraIntrinsics,
/// #     solved_focal: f64,
/// #     point_indexes: &[u32],
/// #     image_indexes: &[u32],
/// #     uv: &[[f64; 2]],
/// #     quaternions: &[UnitQuaternion<f64>],
/// #     translations: &[Vector3<f64>],
/// #     point_count: usize,
/// #     rank: Vec<f64>,
/// #     posed: Vec<bool>,
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let focals: Vec<f64> = [0.8, 0.9, 1.0, 1.1, 1.2]
///     .iter()
///     .map(|ratio| ratio * solved_focal)
///     .collect();
/// let cameras: Vec<CameraIntrinsics> = focals.iter().map(|&f| camera_at(f)).collect();
/// let at_focals = bundle_adjust_point_subset_at_focals(
///     &cameras,
///     &camera_at(solved_focal),
///     point_indexes,
///     image_indexes,
///     uv,
///     quaternions,
///     translations,
///     point_count,
///     &PointOrder::Rank(rank),
///     &PointSubsetOptions {
///         max_points: Some(3000),
///         max_observations_per_image: Some(250),
///         min_observations_per_image: 0,
///         images: Some(posed),
///         ..PointSubsetOptions::default()
///     },
///     &PointSubsetAdjustmentOptions {
///         max_iters: 25,
///         inlier_px: 2.0,
///         ..PointSubsetAdjustmentOptions::default()
///     },
///     &Progress::none(),
/// )?;
/// for (focal, at_focal) in focals.iter().zip(&at_focals) {
///     println!("focal {focal}: {:.3}", at_focal.adjustment.inlier_fraction);
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// A [`PointSubsetAdjustmentAtFocalsError`] when `point_count` is above
/// [`MAX_ADJUSTED_POINTS`], when a camera's focal over the reference camera's
/// is not a positive finite number or its two focals give two ratios, and,
/// as [`PointSubsetAdjustmentAtFocalsError::Adjustment`], everything
/// [`bundle_adjust_point_subset`] refuses: `image_indexes` or `uv` of another
/// length than `point_indexes`, `translations` of another length than
/// `quaternions`, options it does not run on one of the cameras, a selection
/// argument (an index not below its count, point indexes that decrease, a
/// rank or image flags of the wrong length, a cap of zero, the spread order),
/// or a camera with a rolling shutter the projection cannot apply
/// ([`CameraIntrinsics::check_rolling_shutter`]), named by its index into
/// `cameras`. Every refusal is returned before any focal is evaluated. When
/// several cameras are refused, the error is that of the first in `cameras`.
/// `Adjustment(Cancelled)` when `progress` was cancelled.
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_point_subset_at_focals(
    cameras: &[CameraIntrinsics],
    reference_camera: &CameraIntrinsics,
    point_indexes: &[u32],
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    quaternions: &[UnitQuaternion<f64>],
    translations: &[Vector3<f64>],
    point_count: usize,
    order: &PointOrder,
    subset: &PointSubsetOptions,
    options: &PointSubsetAdjustmentOptions<'_>,
    progress: &Progress<'_>,
) -> Result<Vec<PointSubsetAdjustmentAtFocal>, PointSubsetAdjustmentAtFocalsError> {
    let n_obs = point_indexes.len();
    let n_img = quaternions.len();
    check_length("image_indexes", image_indexes.len(), "point_indexes", n_obs)?;
    check_length("uv", uv.len(), "point_indexes", n_obs)?;
    check_length("translations", translations.len(), "quaternions", n_img)?;
    if point_count > MAX_ADJUSTED_POINTS {
        return Err(PointSubsetAdjustmentAtFocalsError::PointCountTooLarge { point_count });
    }
    let mut scales = Vec::with_capacity(cameras.len());
    for (index, camera) in cameras.iter().enumerate() {
        scales.push(translation_scale(index, camera, reference_camera)?);
        // The triangulation projects through the camera before the kernel
        // would refuse it, and a projection panics on a rolling shutter it
        // cannot apply, so the kernel's check is made here.
        camera.check_rolling_shutter().map_err(|reason| {
            PointSubsetAdjustmentError::Adjustment(BaInputError::Camera {
                camera: index,
                reason,
            })
        })?;
        check_options(camera, options)?;
    }
    progress.check_cancel()?;

    let [select_progress, adjust_progress] = progress.split([0.02, 0.98]);
    // The reference selection of the adjustment step, run here for what it
    // checks: every observation's indexes, the order of the point indexes,
    // the rank, the image flags and the caps. The triangulation below reads
    // the arrays by those indexes and checks none of them.
    {
        let phase = select_progress.phase("Select reference observations");
        let rows: Vec<usize> = (0..n_obs).collect();
        let reference = PointSubsetOptions {
            min_track_length: 1,
            ..subset.clone()
        };
        select_rows(
            &rows,
            point_indexes,
            image_indexes,
            point_count,
            n_img,
            order,
            &reference,
            &phase,
        )?;
    }
    // The adjustment's own selection applies `min_track_length`, which the
    // reference selection replaced, so it is checked here.
    if subset.min_track_length == 0 {
        return Err(
            PointSubsetAdjustmentError::Selection(PointSubsetError::ZeroMinTrackLength).into(),
        );
    }

    let is_posed = |image: u32| match &subset.images {
        Some(images) => images[image as usize],
        None => true,
    };
    let posed_rows: Vec<usize> = (0..n_obs).filter(|&k| is_posed(image_indexes[k])).collect();
    let posed = PosedObservations {
        point_indexes: posed_rows.iter().map(|&k| point_indexes[k]).collect(),
        image_indexes: posed_rows.iter().map(|&k| image_indexes[k]).collect(),
        uv: posed_rows.iter().flat_map(|&k| uv[k]).collect(),
        quaternions_wxyz: quaternions
            .iter()
            .flat_map(|q| [q.w, q.i, q.j, q.k])
            .collect(),
    };

    let phase = adjust_progress.phase("Adjust at each focal");
    // Each focal's adjustment is given the cancellation and no sink: the
    // phases of adjustments that run at the same time would be reported over
    // one another.
    let item_progress = phase.silenced();
    // The count is made on the pool's threads, so it goes through the counter
    // that reports counts in increasing order.
    let phase_progress: Progress<'_> = *phase;
    let counter = PatchCounter::new(cameras.len(), "focals", &phase_progress);
    let results: Vec<Result<PointSubsetAdjustmentAtFocal, PointSubsetAdjustmentError>> = cameras
        .par_iter()
        .zip(scales.par_iter())
        .map(|(camera, &scale)| {
            let result = adjust_at_focal(
                camera,
                scale,
                point_indexes,
                image_indexes,
                uv,
                &posed,
                quaternions,
                translations,
                point_count,
                order,
                subset,
                options,
                &item_progress,
            );
            counter.finished();
            result
        })
        .collect();
    drop(phase);
    let mut at_focals = Vec::with_capacity(results.len());
    for result in results {
        at_focals.push(result?);
    }
    progress.check_cancel()?;
    Ok(at_focals)
}

#[cfg(test)]
mod tests;
