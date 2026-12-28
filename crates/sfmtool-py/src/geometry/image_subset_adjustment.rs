// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bindings for the adjustment of an image subset, `bundle_adjust_image_subset`,
//! and the spread choice of one, `choose_spread_image_subset`
//! (`specs/core/geometry/image-subset-adjustment.md`).

use nalgebra::Vector3;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::geometry::{
    bundle_adjust_image_subset as core_bundle_adjust_image_subset,
    choose_spread_image_subset as core_choose_spread_image_subset, AdjustmentPassesOptions,
    FreePointPolicy, ImageClass, ImagePoseRefinementOptions, ImageSubset, ImageSubsetAdjustment,
    ImageSubsetAdjustmentEnd, ImageSubsetAdjustmentOptions, ImageSubsetPoint,
    SpreadImageSubsetError,
};
use sfmtool_core::progress::Cancelled;

use crate::geometry::bundle_adjust::{read_cameras, read_mask, read_scene, SceneArgs};
use crate::geometry::bundle_adjust_in_passes::{
    consensus_start_to_py, pass_to_py, passes_end_name, passes_options_from_py,
};
use crate::geometry::bundle_adjust_inclusion::{indexes_to_py, PyInclusion};
use crate::geometry::image_pose_refinement::report_to_py;
use crate::geometry::reconstruction_growth::{read_rows, rows_to_py, unit_quaternions};
use crate::geometry::PyCameraIntrinsics;
use crate::helpers::value_err;
use crate::progress::{cancelled_err, run, PyProgress, Watch};

/// The name a call ended under.
fn end_name(end: ImageSubsetAdjustmentEnd) -> &'static str {
    match end {
        ImageSubsetAdjustmentEnd::Placed => "placed",
        ImageSubsetAdjustmentEnd::Degenerate => "degenerate",
        ImageSubsetAdjustmentEnd::Cancelled => "cancelled",
    }
}

/// The name of an image class, as `IMAGE_CLASS_NAMES` spells it.
fn class_name(class: ImageClass) -> &'static str {
    match class {
        ImageClass::Fitting => "fitting",
        ImageClass::Stuck => "stuck",
        ImageClass::Unconstrained => "unconstrained",
    }
}

/// The refinement's settings from a dict of `refine_image_poses`' keyword
/// arguments: a missing key at its default, an unknown key or a value of the
/// wrong type a `ValueError`.
pub(crate) fn refinement_options_from_py(
    dict: Option<&Bound<'_, PyDict>>,
) -> PyResult<ImagePoseRefinementOptions> {
    let mut o = ImagePoseRefinementOptions::default();
    let Some(dict) = dict else {
        return Ok(o);
    };
    for (key, value) in dict.iter() {
        let key: String = key.extract()?;
        let set = |o: &mut ImagePoseRefinementOptions| -> PyResult<bool> {
            match key.as_str() {
                "loss_scale_sigmas" => o.loss_scale_sigmas = value.extract()?,
                "set_aside_sigmas" => o.set_aside_sigmas = value.extract()?,
                "readmit_sigmas" => o.readmit_sigmas = value.extract()?,
                "max_set_aside_rounds" => o.max_set_aside_rounds = value.extract()?,
                "inlier_sigmas" => o.inlier_sigmas = value.extract()?,
                "stuck_fraction" => o.stuck_fraction = value.extract()?,
                "max_iters" => o.max_iters = value.extract()?,
                "min_observations" => o.min_observations = value.extract()?,
                _ => return Ok(false),
            }
            Ok(true)
        };
        let known =
            set(&mut o).map_err(|e| PyValueError::new_err(format!("refinement['{key}']: {e}")))?;
        if !known {
            return Err(PyValueError::new_err(format!(
                "refinement has no key '{key}'; its keys are 'loss_scale_sigmas', \
                 'set_aside_sigmas', 'readmit_sigmas', 'max_set_aside_rounds', \
                 'inlier_sigmas', 'stuck_fraction', 'max_iters' and 'min_observations'"
            )));
        }
    }
    Ok(o)
}

/// Adjust a subset of the images alone, then place every other image and
/// point against it in one pass
/// (``specs/core/geometry/image-subset-adjustment.md``).
///
/// The subset is ``subset_size`` images chosen at random from ``seed``, or,
/// with ``image_frame``, that many rig frames, each frame's images taken
/// together; or ``spread_subset_size`` of them that together see every part
/// of the scene from several directions and are linked by the points they
/// share, as ``choose_spread_image_subset`` chooses them from these arrays; or
/// the images ``subset`` names. It is
/// adjusted by the passes (``bundle_adjust_in_passes``) over the observations
/// among its images of the points two or more of them observe, every
/// intrinsic held. Every other
/// image is then refined (``refine_image_poses``) against the points that
/// adjustment placed, held, at the noise level it ended at, and judged
/// fitting or stuck at that level corrected for the subset's short tracks.
/// An image that does not end fitting is carried instead: it gets the pose it
/// was given, moved as the subset's adjustment moved the subset's images
/// nearest it. It is refined again from there, and is given the pose either
/// refinement reached instead where more of its observations agree with it and
/// it is no further from the carried one than the run's fitting images show a
/// pose may be. Every other point is then triangulated from its observations in the posed
/// images: the subset's images the adjustment classed fitting and the other
/// images whose refinement, the first or the second, ended fitting.
///
/// Args:
///     cameras, image_camera, quaternions_wxyz, translations, points, uv,
///         obs_image, obs_point: As ``bundle_adjust_solve``.
///     subset_size: How many images, or rig frames with ``image_frame``, to
///         choose at random; at or over the count there is, every one.
///         Exactly one of ``subset_size``, ``spread_subset_size`` and
///         ``subset`` is given.
///     spread_subset_size: How many images, or rig frames, to choose by the
///         spread choice; at or over the count there is, every one.
///     seed: The seed of the random choice (default 0). The spread choice
///         does not read it.
///     subset: (n,) uint32 indexes of the images to adjust together, each
///         once. ``image_frame`` is not read for the choice.
///     image_frame: Optional (n_img,) uint32 rig frame index of each image.
///         A frame's images that are carried are moved together.
///     point_at_infinity, image_adjustments,
///         image_radial_bspline_adjustments, image_rolling_shutter_rates,
///         rolling_shutter_scanlines: As ``bundle_adjust_solve``.
///     free_points_cross: Whether a free point may cross between a position
///         and a direction, in the subset's solves and the triangulation
///         (default True).
///     max_iters, min_obs: Each of the subset's solves' iteration budget and
///         degenerate exit (defaults 60 and 12).
///     passes: Optional dict of the subset's passes' settings, keyed as
///         ``bundle_adjust_in_passes``' keyword arguments (other than
///         ``max_iters`` and ``min_obs``).
///     refinement: Optional dict of the other images' refinement settings,
///         keyed as ``refine_image_poses``' keyword arguments.
///     progress: A ``sfmtool.progress.Progress`` that receives the phases
///         ``adjust the image subset``, ``place the other images`` and
///         ``triangulate the other points``, after ``choose the image
///         subset`` with ``spread_subset_size``. Cancelling it stops the call.
///         The GIL is released while it runs.
///
/// Returns:
///     A dict of ``quaternions_wxyz`` (n_img, 4), ``translations``
///     (n_img, 3), ``points`` (n_pt, 3) and ``point_at_infinity`` (n_pt,),
///     the state the call returned; ``subset`` (int64), the images adjusted
///     together, ascending, ``weakly_linked`` (int64), the images or rig
///     frames the spread choice took though they share too few points with
///     those before them, ``None`` for another choice, and
///     ``subset_classes``, each image's class at the end of the subset's
///     adjustment; ``subset_observations`` (int64), the
///     observations that adjustment was given, which the indexes of
///     ``passes`` are positions in; ``passes``, a dict of ``end``,
///     ``passes`` (one dict per pass, as ``bundle_adjust_in_passes``
///     reports them), ``consensus_start`` and ``inclusion``; ``sigma_px``,
///     the noise level the subset ended at; ``placement_sigma_px``, that
///     level corrected for the subset's short tracks, whose points take up
///     part of the noise, never under ``sigma_px``; ``refined``, one dict per
///     image outside the subset, as ``refine_image_poses`` reports them, with
///     the inlier counts and the end, fitting or stuck, read at
///     ``placement_sigma_px``; ``carried`` (int64), the images outside the
///     subset, ascending, whose pose is carried or was refined from the
///     carried one, empty where no image of the subset ended fitting to carry
///     them by, and the images not fitting then have the pose given;
///     ``refined_from_carried`` (int64), those of ``carried`` whose pose was
///     refined from the carried one, and whose entry in ``refined`` is of that
///     refinement, where the entry of the others is of the first one, whose
///     pose is not returned;
///     ``adjusted``, ``triangulated`` and ``kept`` (int64), the points the
///     subset's adjustment placed, those triangulated after it, and those
///     placed by neither, which keep their rows; ``residual_norms`` (n_obs,),
///     every observation's at the end, ``inf`` where it has none;
///     ``inliers``, those within the refinement's ``inlier_sigmas`` times
///     ``sigma_px``; and ``end``, ``"placed"`` or ``"degenerate"``. No
///     argument is changed.
///
/// Raises:
///     ValueError: For an array not as long as what it is parallel to, an
///         index out of range, cameras ``bundle_adjust_solve`` would refuse,
///         none or more than one of ``subset_size``, ``spread_subset_size``
///         and ``subset``, an image named twice in ``subset``, a subset of
///         fewer than two images, a pose that is not finite, and a setting
///         outside its range.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran, which
///     stops it.
///     InterruptedError: When ``progress`` was cancelled.
// A Python docstring, not Rust prose: rustdoc would parse the indented
// continuation lines of ``Args:`` as Rust code blocks.
#[allow(rustdoc::invalid_rust_codeblocks)]
#[pyfunction]
#[pyo3(signature = (
    cameras,
    image_camera,
    quaternions_wxyz,
    translations,
    points,
    uv,
    obs_image,
    obs_point,
    *,
    subset_size = None,
    spread_subset_size = None,
    seed = 0,
    subset = None,
    image_frame = None,
    point_at_infinity = None,
    image_adjustments = None,
    image_radial_bspline_adjustments = None,
    image_rolling_shutter_rates = None,
    rolling_shutter_scanlines = None,
    free_points_cross = FreePointPolicy::default().cross,
    max_iters = AdjustmentPassesOptions::default().max_iters,
    min_obs = AdjustmentPassesOptions::default().min_obs,
    passes = None,
    refinement = None,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_image_subset<'py>(
    py: Python<'py>,
    cameras: Vec<PyRef<'py, PyCameraIntrinsics>>,
    image_camera: PyReadonlyArray1<'py, u32>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    uv: PyReadonlyArray2<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    subset_size: Option<usize>,
    spread_subset_size: Option<usize>,
    seed: u64,
    subset: Option<PyReadonlyArray1<'py, u32>>,
    image_frame: Option<PyReadonlyArray1<'py, u32>>,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    image_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_radial_bspline_adjustments: Option<PyReadonlyArray2<'py, f64>>,
    image_rolling_shutter_rates: Option<PyReadonlyArray2<'py, f64>>,
    rolling_shutter_scanlines: Option<Vec<Option<String>>>,
    free_points_cross: bool,
    max_iters: usize,
    min_obs: usize,
    passes: Option<Bound<'py, PyDict>>,
    refinement: Option<Bound<'py, PyDict>>,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let SceneArgs {
        mut quats,
        mut trans,
        points: mut pts,
        uv: uv_rows,
        obs_image: oi,
        obs_point: op,
    } = read_scene(
        &quaternions_wxyz,
        &translations,
        &points,
        &uv,
        &obs_image,
        &obs_point,
    )?;
    let cams = read_cameras(
        &cameras,
        &image_camera,
        image_adjustments.as_ref(),
        image_radial_bspline_adjustments.as_ref(),
        image_rolling_shutter_rates.as_ref(),
        rolling_shutter_scanlines.as_deref(),
        quats.len(),
        None,
    )?;
    let at_infinity = read_mask(
        point_at_infinity.as_ref(),
        "point_at_infinity",
        "n_pt",
        pts.len(),
    )?;
    let choice = match (subset_size, spread_subset_size, &subset) {
        (Some(size), None, None) => ImageSubset::Random { size, seed },
        (None, Some(size), None) => ImageSubset::Spread { size },
        (None, None, Some(images)) => ImageSubset::Images(to_contiguous!(images).into_owned()),
        _ => {
            return Err(PyValueError::new_err(
                "give exactly one of subset_size, spread_subset_size and subset",
            ))
        }
    };
    let frames: Option<Vec<u32>> = image_frame.as_ref().map(|f| to_contiguous!(f).into_owned());
    let options = ImageSubsetAdjustmentOptions {
        passes: passes_options_from_py(passes.as_ref(), max_iters, min_obs)?,
        refinement: refinement_options_from_py(refinement.as_ref())?,
        free_points: FreePointPolicy {
            cross: free_points_cross,
        },
    };

    let (out, cancelled) = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let out = core_bundle_adjust_image_subset(
            &cams.ba_cameras(None),
            &mut quats,
            &mut trans,
            &mut pts,
            &uv_rows,
            &oi,
            &op,
            at_infinity.as_deref(),
            frames.as_deref(),
            &choice,
            &options,
            progress,
        );
        (out, progress.is_cancelled())
    })?;
    let out = out.map_err(value_err)?;
    if cancelled || out.end == ImageSubsetAdjustmentEnd::Cancelled {
        return Err(cancelled_err(Cancelled));
    }
    let q_rows: Vec<[f64; 4]> = quats.iter().map(|q| [q.w, q.i, q.j, q.k]).collect();
    let t_rows: Vec<[f64; 3]> = trans.iter().map(|t| [t.x, t.y, t.z]).collect();
    let d = PyDict::new(py);
    d.set_item("quaternions_wxyz", rows_to_py(py, &q_rows)?)?;
    d.set_item("translations", rows_to_py(py, &t_rows)?)?;
    d.set_item("points", rows_to_py(py, &pts)?)?;
    d.set_item(
        "point_at_infinity",
        PyArray1::from_slice(py, &out.point_at_infinity),
    )?;
    report_into(py, &d, &out)?;
    Ok(d)
}

/// The report of one run, every key of the binding's result but the state:
/// `subset` to `end`. The consensus binding gives each of its runs the same
/// keys.
pub(crate) fn report_into<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    out: &ImageSubsetAdjustment,
) -> PyResult<()> {
    d.set_item("subset", indexes_to_py(py, &out.subset))?;
    d.set_item(
        "weakly_linked",
        out.weakly_linked.as_ref().map(|w| units_to_py(py, w)),
    )?;
    d.set_item(
        "subset_classes",
        out.subset_classes
            .iter()
            .map(|&c| class_name(c))
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "subset_observations",
        indexes_to_py(py, &out.subset_observations),
    )?;
    let passes_out = match &out.passes {
        Some(p) => {
            let pd = PyDict::new(py);
            pd.set_item("end", passes_end_name(p.end))?;
            let list = PyList::empty(py);
            for pass in &p.passes {
                list.append(pass_to_py(py, pass)?)?;
            }
            pd.set_item("passes", list)?;
            pd.set_item(
                "consensus_start",
                p.consensus_start
                    .as_ref()
                    .map(|c| consensus_start_to_py(py, c))
                    .transpose()?,
            )?;
            pd.set_item(
                "inclusion",
                PyInclusion {
                    inner: p.inclusion.clone(),
                },
            )?;
            Some(pd)
        }
        None => None,
    };
    d.set_item("passes", passes_out)?;
    d.set_item("sigma_px", out.sigma_px)?;
    d.set_item("placement_sigma_px", out.placement_sigma_px)?;
    d.set_item("refined", report_to_py(py, &out.refined)?)?;
    d.set_item("carried", indexes_to_py(py, &out.carried))?;
    d.set_item(
        "refined_from_carried",
        indexes_to_py(py, &out.refined_from_carried),
    )?;
    let of = |kind: ImageSubsetPoint| -> Vec<usize> {
        (0..out.points.len())
            .filter(|&p| out.points[p] == kind)
            .collect()
    };
    d.set_item(
        "adjusted",
        indexes_to_py(py, &of(ImageSubsetPoint::Adjusted)),
    )?;
    d.set_item(
        "triangulated",
        indexes_to_py(py, &of(ImageSubsetPoint::Triangulated)),
    )?;
    d.set_item("kept", indexes_to_py(py, &of(ImageSubsetPoint::Kept)))?;
    d.set_item(
        "residual_norms",
        PyArray1::from_slice(py, &out.residual_norms),
    )?;
    d.set_item("inliers", out.inliers)?;
    d.set_item("end", end_name(out.end))?;
    Ok(())
}

/// Unit indexes, images or rig frames, as an int64 array.
fn units_to_py<'py>(py: Python<'py>, units: &[u32]) -> Bound<'py, PyArray1<i64>> {
    let units: Vec<usize> = units.iter().map(|&u| u as usize).collect();
    indexes_to_py(py, &units)
}

/// Choose images, or rig frames, that together see every part of the scene
/// from several directions and are linked by the points they share, from the
/// poses, points and observations alone
/// (``specs/core/geometry/image-subset-adjustment.md``).
///
/// It is the choice ``bundle_adjust_image_subset`` makes with
/// ``spread_subset_size``, for a caller that wants the units in the order they
/// were chosen. A smaller ``size`` chooses the front of what a larger one does.
///
/// Args:
///     quaternions_wxyz: (n_img, 4) float64 world-to-camera rotations.
///     translations: (n_img, 3) float64 world-to-camera translations.
///     points: (n_pt, 3) float64 positions, or directions where
///         ``point_at_infinity`` marks them.
///     obs_image, obs_point: (n_obs,) uint32 image and point of each
///         observation.
///     size: How many images, or rig frames with ``image_frame``, to choose;
///         at or over the count there is, every one.
///     image_frame: Optional (n_img,) uint32 rig frame index of each image.
///     point_at_infinity: Optional (n_pt,) bool.
///     progress: A ``sfmtool.progress.Progress`` that receives the count of
///         units chosen. Cancelling it stops the call. The GIL is released
///         while it runs.
///
/// Returns:
///     A dict of ``units`` (int64), the images or rig frames in the order they
///     were chosen; ``weakly_linked`` (int64), those of them taken though they
///     share too few points with those before them, no unit left sharing
///     enough; and ``images`` (int64), the images of ``units``, ascending.
///
/// Raises:
///     ValueError: For an array of the wrong shape or not as long as what it is
///         parallel to, an index out of range, and a pose that is not finite.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran, which
///     stops it.
///     InterruptedError: When ``progress`` was cancelled.
// A Python docstring, not Rust prose: rustdoc would parse the indented
// continuation lines of ``Args:`` as Rust code blocks.
#[allow(rustdoc::invalid_rust_codeblocks)]
#[pyfunction]
#[pyo3(signature = (
    quaternions_wxyz,
    translations,
    points,
    obs_image,
    obs_point,
    *,
    size,
    image_frame = None,
    point_at_infinity = None,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn choose_spread_image_subset<'py>(
    py: Python<'py>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    size: usize,
    image_frame: Option<PyReadonlyArray1<'py, u32>>,
    point_at_infinity: Option<PyReadonlyArray1<'py, bool>>,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let quats = unit_quaternions(&read_rows::<4>(&quaternions_wxyz, "quaternions_wxyz")?);
    let trans: Vec<Vector3<f64>> = read_rows::<3>(&translations, "translations")?
        .into_iter()
        .map(Vector3::from)
        .collect();
    let pts = read_rows::<3>(&points, "points")?;
    let oi = to_contiguous!(obs_image).into_owned();
    let op = to_contiguous!(obs_point).into_owned();
    let frames: Option<Vec<u32>> = image_frame.as_ref().map(|f| to_contiguous!(f).into_owned());
    let at_infinity: Option<Vec<bool>> = point_at_infinity
        .as_ref()
        .map(|a| to_contiguous!(a).into_owned());
    let out = run(py, progress.as_deref(), Watch::Polled, |progress| {
        core_choose_spread_image_subset(
            &quats,
            &trans,
            &pts,
            &oi,
            &op,
            at_infinity.as_deref(),
            frames.as_deref(),
            size,
            progress,
        )
    })?
    .map_err(|e| match e {
        SpreadImageSubsetError::Cancelled => cancelled_err(Cancelled),
        e => value_err(e),
    })?;
    let d = PyDict::new(py);
    d.set_item("units", units_to_py(py, &out.units))?;
    d.set_item("weakly_linked", units_to_py(py, &out.weakly_linked))?;
    d.set_item("images", indexes_to_py(py, &out.images))?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(choose_spread_image_subset, m)?)?;
    m.add_function(pyo3::wrap_pyfunction!(bundle_adjust_image_subset, m)?)?;
    Ok(())
}
