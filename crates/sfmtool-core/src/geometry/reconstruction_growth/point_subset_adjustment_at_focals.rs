// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The adjustment step at several focal lengths
//! ([`bundle_adjust_point_subset_at_focals`]): take poses solved under one
//! camera, and for each of several cameras that differ from it in focal
//! length, scale the translations to that focal, triangulate every point
//! again, and run the adjustment step ([`bundle_adjust_point_subset`]) from
//! there. See `specs/core/geometry/point-subset-adjustment.md` § "The
//! adjustment step at several focals".
//!
//! The observations and poses are in the form the growth steps read (the
//! [module](super::steps) beside this one states it). The function takes no
//! points, because it estimates every point again, and it changes none of its
//! arguments: each focal's poses and points are returned.

use nalgebra::{UnitQuaternion, Vector3};
use rayon::prelude::*;

use super::point_subset_adjustment::{
    bundle_adjust_point_subset, check_length, check_options, count_inliers, select_rows,
    PointSubsetAdjustment, PointSubsetAdjustmentError, PointSubsetAdjustmentOptions,
};
use crate::geometry::bundle_adjust::BaInputError;
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::point_subset::{PointOrder, PointSubsetError, PointSubsetOptions};
use crate::reconstruction::triangulation::{
    triangulate_points_from_observations, ObservationSet, PointRules,
};
use crate::CameraIntrinsics;

/// The most points [`bundle_adjust_point_subset_at_focals`] takes: 2²¹
/// (2,097,152), the count at which evaluating one camera takes about 1 GiB.
///
/// `point_count` is the caller's number rather than the length of an array,
/// and the memory an evaluation takes grows with it, not with the
/// observations: the triangulation, the selection and the adjustment each
/// hold arrays with one entry per point, whether or not an observation names
/// the point. Measured through the binding as the process's peak committed
/// memory, on 1220 observations with `point_count` padded to 2²¹ and 2²²,
/// that is about 500 bytes per point for each camera evaluated at once.
///
/// The cap bounds what one camera's evaluation asks for to about that 1 GiB,
/// and [`MAX_ADJUSTED_POINTS_ACROSS_CAMERAS`] bounds the cameras' total. It
/// does not make an allocation failure impossible: the function returns
/// [`PointSubsetAdjustmentAtFocalsError::OutOfMemory`] for the per-point rows
/// it allocates itself, and the triangulation, the selection and the
/// adjustment allocate theirs without a check, so on a machine without the
/// memory a count under the cap can still abort the process.
pub const MAX_ADJUSTED_POINTS: usize = 1 << 21;

/// The largest product of `point_count` and the number of cameras
/// [`bundle_adjust_point_subset_at_focals`] takes: 2²³ (8,388,608), four
/// cameras at [`MAX_ADJUSTED_POINTS`].
///
/// The cameras are evaluated in parallel and every camera's result is held
/// until the call returns, so the call's peak memory is one camera's (about
/// 500 bytes per point) times the cameras evaluated at once, plus the
/// results. Bounding the product bounds that total to about 4 GiB whatever
/// the number of threads, and does not depend on the data: 3.3 GiB was
/// measured for four cameras at 2²¹ points. Below the bound a call takes as
/// many cameras as the product allows: 76 at 110,000 points, 2796 at 3000.
/// Like the cap on the points, it bounds the request and does not make an
/// allocation failure impossible.
pub const MAX_ADJUSTED_POINTS_ACROSS_CAMERAS: usize = 1 << 23;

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
/// refused, rows it could not allocate, or a cancellation.
#[derive(Debug)]
pub enum PointSubsetAdjustmentAtFocalsError {
    /// `point_count` is above [`MAX_ADJUSTED_POINTS`].
    PointCountTooLarge {
        /// The count given.
        point_count: usize,
    },
    /// `point_count` times the number of cameras is above
    /// [`MAX_ADJUSTED_POINTS_ACROSS_CAMERAS`].
    PointsAcrossCamerasTooLarge {
        /// The count given.
        point_count: usize,
        /// The number of cameras given.
        camera_count: usize,
    },
    /// The rows of `point_count` points could not be allocated for a camera.
    OutOfMemory {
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
            Self::PointsAcrossCamerasTooLarge {
                point_count,
                camera_count,
            } => write!(
                f,
                "there are {point_count} points and {camera_count} cameras, and the adjustment \
                 at several focals takes at most {MAX_ADJUSTED_POINTS_ACROSS_CAMERAS} points \
                 times cameras"
            ),
            Self::OutOfMemory { point_count } => {
                write!(f, "could not allocate the rows of {point_count} points")
            }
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
) -> Result<PointSubsetAdjustmentAtFocal, PointSubsetAdjustmentAtFocalsError> {
    progress.check_cancel()?;
    // The one per-point array this function allocates itself, asked for
    // before the triangulation so that a refusal costs nothing else.
    let mut points: Vec<[f64; 3]> = Vec::new();
    points
        .try_reserve_exact(point_count)
        .map_err(|_| PointSubsetAdjustmentAtFocalsError::OutOfMemory { point_count })?;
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
    points.extend(triangulated.xyzw.iter().map(|p| [p[0], p[1], p[2]]));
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
///    every observation a candidate, in `order` under `subset` and `options`,
///    and under the passes its inliers are counted again at the bound the
///    cameras share (below).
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
/// Memory grows with `point_count`, the caller's number, and not with the
/// observations: evaluating one camera takes about 500 bytes per point, the
/// cameras are evaluated in parallel, and every result is held until the call
/// returns. [`MAX_ADJUSTED_POINTS`] bounds one camera's evaluation to about
/// 1 GiB and [`MAX_ADJUSTED_POINTS_ACROSS_CAMERAS`] the call to about 4 GiB.
/// The two bound what the call asks for; they do not make an allocation
/// failure impossible on a machine with less memory, where only the rows
/// this function allocates itself are refused as an error.
///
/// The results are in the order of `cameras`. The cameras are evaluated in
/// parallel, and each result is the one the camera gives when it is evaluated
/// alone, but for its inlier count under the passes: it does not depend on
/// the other cameras or on the number of threads. The inlier denominator is
/// the same for every camera, since it reads no point, no pose and no camera.
/// Under the passes every camera's inliers are counted at one bound, the
/// passes' inlier test (`passes.classes.inlier_sigmas`) times the smallest
/// noise level any camera's adjustment ended at
/// ([`PointSubsetPasses::sigma_px`](super::PointSubsetPasses::sigma_px)),
/// since a focal that fits worse measures a larger noise level and
/// would be counted under a looser bound of its own. The count, the fraction
/// and [`PointSubsetAdjustment::inlier_bound_px`] are then those of the
/// cameras evaluated together, and every other number is the camera's own.
/// Under an explicit schedule each count is under `inlier_px`, as
/// [`bundle_adjust_point_subset`] makes it. Either way the inlier fractions
/// of the results compare.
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
///     bundle_adjust_point_subset_at_focals, AdjustmentPassesOptions,
///     PointSubsetAdjustmentOptions,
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
///         passes: AdjustmentPassesOptions {
///             max_iters: 25,
///             ..AdjustmentPassesOptions::default()
///         },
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
/// [`MAX_ADJUSTED_POINTS`], when `point_count` times the number of cameras is
/// above [`MAX_ADJUSTED_POINTS_ACROSS_CAMERAS`], when a camera's focal over the
/// reference camera's is not a positive finite number or its two focals give
/// two ratios, and,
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
/// [`PointSubsetAdjustmentAtFocalsError::OutOfMemory`] when the allocator
/// refuses a camera's `point_count` rows of points; when it refuses several
/// cameras', the error is that of the first in `cameras`.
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
    // The cameras are evaluated at once and every result is held, so the
    // memory the call asks for grows with the product.
    if point_count.saturating_mul(cameras.len()) > MAX_ADJUSTED_POINTS_ACROSS_CAMERAS {
        return Err(
            PointSubsetAdjustmentAtFocalsError::PointsAcrossCamerasTooLarge {
                point_count,
                camera_count: cameras.len(),
            },
        );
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
    let results: Vec<Result<PointSubsetAdjustmentAtFocal, PointSubsetAdjustmentAtFocalsError>> =
        cameras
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
    // Under the passes every focal is counted at one bound: the inlier test
    // at the smallest noise level any focal's adjustment ended at, the one
    // that fits the observations best. Each focal's own noise level grows
    // with its misfit, so a count at its own bound would score a wrong focal
    // under a looser bound and the fractions would not compare.
    if options.schedule.is_none() {
        let sigma = at_focals
            .iter()
            .filter_map(|r| r.adjustment.passes.as_ref().and_then(|p| p.sigma_px))
            .reduce(f64::min);
        let bound = sigma.map(|s| options.passes.classes.inlier_sigmas * s);
        for r in &mut at_focals {
            count_inliers(&mut r.adjustment, bound);
        }
    }
    Ok(at_focals)
}

#[cfg(test)]
mod tests;
