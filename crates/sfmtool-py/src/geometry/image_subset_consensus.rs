// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for the consensus of several image subset adjustments,
//! `bundle_adjust_image_subset_consensus`
//! (`specs/core/geometry/image-subset-consensus.md`).

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::geometry::{
    bundle_adjust_image_subset_consensus as core_consensus, AdjustmentPassesOptions, ConsensusFlag,
    FreePointPolicy, ImageSubsetAdjustmentOptions, ImageSubsetConsensusEnd,
    ImageSubsetConsensusOptions, ImageSubsetPoint, DEFAULT_FLAG_SPREAD_SIGMAS,
};
use sfmtool_core::progress::Cancelled;

use crate::geometry::bundle_adjust::{read_cameras, read_mask, read_scene, SceneArgs};
use crate::geometry::bundle_adjust_in_passes::passes_options_from_py;
use crate::geometry::bundle_adjust_inclusion::indexes_to_py;
use crate::geometry::image_subset_adjustment::{refinement_options_from_py, report_into};
use crate::geometry::reconstruction_growth::rows_to_py;
use crate::geometry::se3_transform::PySe3Transform;
use crate::geometry::PyCameraIntrinsics;
use crate::helpers::value_err;
use crate::progress::{cancelled_err, run, PyProgress, Watch};

/// The name of a flag, or `None` for an image the runs agree on.
fn flag_name(flag: Option<ConsensusFlag>) -> Option<&'static str> {
    flag.map(|f| match f {
        ConsensusFlag::Unplaced => "unplaced",
        ConsensusFlag::TooFewRuns => "too_few_runs",
        ConsensusFlag::Spread => "spread",
    })
}

/// The name a call ended under.
fn end_name(end: ImageSubsetConsensusEnd) -> &'static str {
    match end {
        ImageSubsetConsensusEnd::Placed => "placed",
        ImageSubsetConsensusEnd::NoRun => "no_run",
        ImageSubsetConsensusEnd::Cancelled => "cancelled",
    }
}

/// Run ``bundle_adjust_image_subset`` from the same start for each of several
/// seeds, take each image's consensus pose over the runs, flag the images
/// they disagree on, and triangulate every point once from the images a
/// majority of them placed (``specs/core/geometry/image-subset-consensus.md``).
///
/// Each other run is brought into the frame of the run that placed the most
/// images by a similarity fitted from the images both placed. An image's
/// consensus pose is the per-axis median of the centres and the
/// per-component median of the rotations of the runs that placed it; its
/// spread is the median over those runs of how far each moves its
/// observations from where the consensus pose puts them, in pixels. An image
/// no run placed is flagged ``"unplaced"`` and keeps its pose; one placed by
/// fewer than two runs, or no more than half, ``"too_few_runs"``; one whose
/// spread is over ``flag_spread_sigmas`` times the runs' σ ``"spread"``.
///
/// Args:
///     cameras, image_camera, quaternions_wxyz, translations, points, uv,
///         obs_image, obs_point: As ``bundle_adjust_solve``.
///     subset_size: How many images, or rig frames with ``image_frame``,
///         each run chooses at random.
///     seeds: The seeds, one run each (default ``[0, 1, 2]``); at least two,
///         each once.
///     flag_spread_sigmas: The flag's bound in units of the runs' σ
///         (default 30); positive, ``inf`` flags no spread.
///     image_frame, point_at_infinity, image_adjustments,
///         image_radial_bspline_adjustments, image_rolling_shutter_rates,
///         rolling_shutter_scanlines, free_points_cross, max_iters, min_obs,
///         passes, refinement: As ``bundle_adjust_image_subset``, for every
///         run.
///     progress: A ``sfmtool.progress.Progress`` that receives a phase
///         ``run one seed's image subset adjustment`` per run, with the
///         run's own inside, and ``triangulate from the consensus poses``.
///         Cancelling it stops the call. The GIL is released while it runs.
///
/// Returns:
///     A dict of ``quaternions_wxyz`` (n_img, 4), ``translations`` (n_img,
///     3), ``points`` (n_pt, 3) and ``point_at_infinity`` (n_pt,), the
///     state returned (as given where ``end`` is not ``"placed"``);
///     ``runs``, one dict per seed in order, of ``seed``,
///     ``quaternions_wxyz`` and ``translations`` (its poses in its own
///     frame), ``to_consensus`` (the ``Se3Transform`` onto the consensus
///     frame, or None where it was not aligned) and the keys
///     ``bundle_adjust_image_subset`` reports from ``subset`` to ``end``;
///     ``reference_run``, the index in ``runs`` of the run whose frame the
///     consensus is in, or None; ``sigma_px``, the runs' σ; per image
///     ``image_runs`` (int64), the aligned runs that placed it,
///     ``spread_px`` (float64, NaN where fewer than two did) and ``flags``,
///     None or ``"unplaced"``, ``"too_few_runs"`` or ``"spread"``;
///     ``triangulated`` and ``kept`` (int64), the points; ``residual_norms``
///     (n_obs,), empty where ``end`` is ``"no_run"``, and ``inliers`` at
///     the state returned; and ``end``,
///     ``"placed"`` or ``"no_run"``. No argument is changed.
///
/// Raises:
///     ValueError: For what ``bundle_adjust_image_subset`` refuses, fewer
///         than two seeds, a seed given twice, and a ``flag_spread_sigmas``
///         that is not positive.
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
    subset_size,
    seeds = None,
    flag_spread_sigmas = DEFAULT_FLAG_SPREAD_SIGMAS,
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
pub fn bundle_adjust_image_subset_consensus<'py>(
    py: Python<'py>,
    cameras: Vec<PyRef<'py, PyCameraIntrinsics>>,
    image_camera: PyReadonlyArray1<'py, u32>,
    quaternions_wxyz: PyReadonlyArray2<'py, f64>,
    translations: PyReadonlyArray2<'py, f64>,
    points: PyReadonlyArray2<'py, f64>,
    uv: PyReadonlyArray2<'py, f64>,
    obs_image: PyReadonlyArray1<'py, u32>,
    obs_point: PyReadonlyArray1<'py, u32>,
    subset_size: usize,
    seeds: Option<Vec<u64>>,
    flag_spread_sigmas: f64,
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
    let frames: Option<Vec<u32>> = image_frame.as_ref().map(|f| to_contiguous!(f).into_owned());
    let mut options = ImageSubsetConsensusOptions {
        run: ImageSubsetAdjustmentOptions {
            passes: passes_options_from_py(passes.as_ref(), max_iters, min_obs)?,
            refinement: refinement_options_from_py(refinement.as_ref())?,
            free_points: FreePointPolicy {
                cross: free_points_cross,
            },
        },
        flag_spread_sigmas,
        ..Default::default()
    };
    if let Some(seeds) = seeds {
        options.seeds = seeds;
    }

    let (out, cancelled) = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let out = core_consensus(
            &cams.ba_cameras(None),
            &mut quats,
            &mut trans,
            &mut pts,
            &uv_rows,
            &oi,
            &op,
            at_infinity.as_deref(),
            frames.as_deref(),
            subset_size,
            &options,
            progress,
        );
        (out, progress.is_cancelled())
    })?;
    let out = out.map_err(value_err)?;
    if cancelled || out.end == ImageSubsetConsensusEnd::Cancelled {
        return Err(cancelled_err(Cancelled));
    }
    let pose_rows = |q: &[nalgebra::UnitQuaternion<f64>]| -> Vec<[f64; 4]> {
        q.iter().map(|q| [q.w, q.i, q.j, q.k]).collect()
    };
    let trans_rows = |t: &[nalgebra::Vector3<f64>]| -> Vec<[f64; 3]> {
        t.iter().map(|t| [t.x, t.y, t.z]).collect()
    };
    let d = PyDict::new(py);
    d.set_item("quaternions_wxyz", rows_to_py(py, &pose_rows(&quats))?)?;
    d.set_item("translations", rows_to_py(py, &trans_rows(&trans))?)?;
    d.set_item("points", rows_to_py(py, &pts)?)?;
    d.set_item(
        "point_at_infinity",
        PyArray1::from_slice(py, &out.point_at_infinity),
    )?;
    let runs = PyList::empty(py);
    for r in &out.runs {
        let rd = PyDict::new(py);
        rd.set_item("seed", r.seed)?;
        rd.set_item("quaternions_wxyz", rows_to_py(py, &pose_rows(&r.quats))?)?;
        rd.set_item("translations", rows_to_py(py, &trans_rows(&r.trans))?)?;
        rd.set_item(
            "to_consensus",
            r.to_consensus.clone().map(|inner| PySe3Transform { inner }),
        )?;
        report_into(py, &rd, &r.adjustment)?;
        runs.append(rd)?;
    }
    d.set_item("runs", runs)?;
    d.set_item("reference_run", out.reference_run)?;
    d.set_item("sigma_px", out.sigma_px)?;
    let image_runs: Vec<i64> = out.images.iter().map(|i| i.runs as i64).collect();
    d.set_item("image_runs", PyArray1::from_vec(py, image_runs))?;
    let spread: Vec<f64> = out
        .images
        .iter()
        .map(|i| i.spread_px.unwrap_or(f64::NAN))
        .collect();
    d.set_item("spread_px", PyArray1::from_vec(py, spread))?;
    let flags: Vec<Option<&str>> = out.images.iter().map(|i| flag_name(i.flag)).collect();
    d.set_item("flags", flags)?;
    let of = |kind: ImageSubsetPoint| -> Vec<usize> {
        (0..out.points.len())
            .filter(|&p| out.points[p] == kind)
            .collect()
    };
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
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(pyo3::wrap_pyfunction!(
        bundle_adjust_image_subset_consensus,
        m
    )?)?;
    Ok(())
}
