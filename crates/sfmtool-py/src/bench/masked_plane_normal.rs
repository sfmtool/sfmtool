// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for the masked-plane normal (`masked_plane_normal`), and
//! the dict forms of its report and of the per-cell state it leaves.

use std::sync::Arc;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::bench::{
    masked_plane_normal as core_masked_plane_normal, MaskedPlaneCellClass, MaskedPlaneFit,
    MaskedPlaneNormalOptions, MaskedPlaneReading, MaskedPlaneShares, MaskedPlaneSkipReason,
    MaskedPlaneStart, MaskedPlaneState, MaskedPlaneSurface, MaskedPlaneWarmStart,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_params::{ParamField, ParamPath, Params};

use super::normal::{normal_report_dict, sequence_dict};
use super::{fit_options, views_of, PyEditableTrack};
use crate::helpers::{kernel_err, py_to_json, serde_to_py, value_err};
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};
use crate::reconstruction::edited::PyEditedReconstruction;

/// The start `word` names.
fn parse_start(word: &str) -> PyResult<MaskedPlaneStart> {
    match word {
        "grown_plane" => Ok(MaskedPlaneStart::GrownPlaneFirst),
        "given" => Ok(MaskedPlaneStart::Given),
        other => Err(PyValueError::new_err(format!(
            "unknown start: {other:?} (expected grown_plane|given)"
        ))),
    }
}

/// The word for a start.
fn start_name(start: MaskedPlaneStart) -> &'static str {
    match start {
        MaskedPlaneStart::GrownPlaneFirst => "grown_plane",
        MaskedPlaneStart::Given => "given",
    }
}

/// The dict form of the class shares over one square.
fn shares_dict<'py>(py: Python<'py>, s: &MaskedPlaneShares) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("member", s.member)?;
    d.set_item("off", s.off)?;
    d.set_item("no_height", s.no_height)?;
    d.set_item("unknown", s.unknown)?;
    d.set_item("mask", s.mask)?;
    Ok(d)
}

/// The dict form of a per-cell state, the form `warm_start` takes back.
fn state_dict<'py>(py: Python<'py>, s: &MaskedPlaneState) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("reading", serde_to_py(py, &s.reading.to_value())?)?;
    d.set_item("half_extent", s.half_extent)?;
    d.set_item("spacing", s.spacing)?;
    d.set_item("side", s.side)?;
    d.set_item("cells_per_side", s.cells_per_side)?;
    let classes: Vec<&str> = s.classes.iter().map(|c| c.name()).collect();
    d.set_item("classes", PyList::new(py, classes)?)?;
    d.set_item("heights", PyArray1::from_vec(py, s.heights.clone()))?;
    d.set_item("selected", PyArray1::from_vec(py, s.selected.clone()))?;
    Ok(d)
}

/// The state a `warm_start` dict describes, as [`state_dict`] writes it.
fn parse_state(d: &Bound<'_, PyDict>) -> PyResult<MaskedPlaneState> {
    let get = |key: &str| -> PyResult<Bound<'_, PyAny>> {
        d.get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("warm_start has no {key:?}")))
    };
    let classes: Vec<String> = get("classes")?.extract()?;
    let classes = classes
        .iter()
        .map(|w| {
            MaskedPlaneCellClass::from_name(w)
                .ok_or_else(|| PyValueError::new_err(format!("unknown cell class: {w:?}")))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let selected: Vec<bool> = match get("selected")?.extract::<PyReadonlyArray1<'_, bool>>() {
        Ok(a) => a.as_array().to_vec(),
        Err(_) => get("selected")?.extract()?,
    };
    let heights: Vec<f64> = match d.get_item("heights")? {
        Some(h) => match h.extract::<PyReadonlyArray1<'_, f64>>() {
            Ok(a) => a.as_array().to_vec(),
            Err(_) => h.extract()?,
        },
        None => vec![f64::NAN; classes.len()],
    };
    let reading = py_to_json(&get("reading")?, "warm_start.reading")?;
    let reading = MaskedPlaneReading::from_field_value(
        &reading,
        &ParamPath::root().key("warm_start").key("reading"),
    )
    .map_err(value_err)?;
    Ok(MaskedPlaneState {
        reading,
        half_extent: get("half_extent")?.extract()?,
        spacing: get("spacing")?.extract()?,
        side: get("side")?.extract()?,
        cells_per_side: get("cells_per_side")?.extract()?,
        classes,
        heights,
        selected,
    })
}

/// The dict form of the masked-plane normal's report.
pub(super) fn fit_dict<'py>(py: Python<'py>, fit: &MaskedPlaneFit) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", "masked_plane")?;
    d.set_item("start", start_name(fit.start))?;
    let grown = match &fit.grown_plane {
        Some(sequence) => Some(sequence_dict(py, sequence)?),
        None => None,
    };
    d.set_item("grown_plane", grown)?;
    d.set_item(
        "grown_plane_skipped",
        fit.grown_plane_skipped.map(|reason| match reason {
            MaskedPlaneSkipReason::PerCellState => "per_cell_state",
            MaskedPlaneSkipReason::MeasuredSurface => "measured_surface",
        }),
    )?;
    d.set_item(
        "start_normal",
        PyArray1::from_vec(py, fit.start_normal.to_vec()),
    )?;
    d.set_item("reference", fit.reference)?;
    d.set_item("views", fit.views.clone())?;
    d.set_item("side", fit.side)?;
    d.set_item("spacing", fit.spacing)?;
    d.set_item("cells_per_side", fit.cells_per_side)?;
    d.set_item("outcome", fit.outcome.name())?;
    d.set_item("converged", fit.outcome.converged())?;
    d.set_item("rounds", fit.rounds)?;
    d.set_item("steps_deg", fit.steps_deg.clone())?;
    d.set_item("normal", PyArray1::from_vec(py, fit.normal.to_vec()))?;
    d.set_item("masked_turn_deg", fit.masked_turn_deg)?;
    d.set_item("sigma_weak_deg", fit.sigma_weak_deg)?;
    d.set_item("sigma_strong_deg", fit.sigma_strong_deg)?;
    d.set_item("chi2_per_dof", fit.chi2_per_dof)?;
    d.set_item("noise_scale", fit.noise_scale)?;
    d.set_item("fit_views", fit.fit_views)?;
    d.set_item("member_cells", fit.member_cells)?;
    d.set_item(
        "patch",
        fit.patch.as_ref().map(|s| shares_dict(py, s)).transpose()?,
    )?;
    d.set_item(
        "read",
        fit.read.as_ref().map(|s| shares_dict(py, s)).transpose()?,
    )?;
    d.set_item("renders", fit.renders)?;
    d.set_item("samples", fit.samples)?;
    let (warm, why) = match &fit.warm_start {
        MaskedPlaneWarmStart::NotGiven => ("not_given", None),
        MaskedPlaneWarmStart::Used => ("used", None),
        MaskedPlaneWarmStart::Ignored(reason) => ("ignored", Some(*reason)),
    };
    d.set_item("warm_start", warm)?;
    d.set_item("warm_start_reason", why)?;
    let state = match &fit.state {
        Some(s) => Some(state_dict(py, s)?),
        None => None,
    };
    d.set_item("state", state)?;
    d.set_item("surface", fit.surface.map(|s| s.name()))?;
    d.set_item(
        "included_texels",
        match fit.surface {
            Some(MaskedPlaneSurface::Measured { included_texels }) => Some(included_texels),
            _ => None,
        },
    )?;
    d.set_item("colour_test", fit.colour_test.map(|c| c.name()))?;
    d.set_item("read_by_colour", fit.read_by_colour)?;
    d.set_item("left_out", fit.left_out.clone())?;
    d.set_item("over_colour_limit", fit.over_colour_limit.clone())?;
    Ok(d)
}

/// Turn a track-stage `track`'s patch to the plane fitted to the cells of a
/// square three patch widths across that lie on it: by default after Grown
/// Plane Normal (``start="grown_plane"``), or from the given normal alone
/// (``start="given"``).
///
/// The Grown Plane stage is :func:`grown_plane_normal` at its defaults; the
/// masked fit starts from the normal it leaves the patch at. Each round of
/// the masked fit renders up to ``max_views`` (default 8) ``in`` views on the current
/// plane over a square of ``read_half_extents`` (default 3) half-extents a
/// side-half, at about one photograph pixel of the finest view per sample
/// within ``min_read_samples`` to ``max_read_samples`` (48 to 144) a side,
/// 144 being twice the patch resolution of 24 over the read square, and cuts
/// it into cells of ``cell_side`` samples (8) half a cell apart.
/// Each cell's shift in each view is searched for within ``cell_reach`` (4)
/// samples beyond the view's own offset, kept where its ZNCC reaches
/// ``min_view_zncc`` (0.5), with its information from the reference's
/// texture along the directions the texture locks. One height per cell is
/// fitted across the views along their parallax; a cell is ``"member"``,
/// ``"off"`` (more than ``height_sigmas``, 3, σ and ``off_parallax_px``, 1,
/// px off the plane), ``"no_height"`` (χ² per degree of freedom over
/// ``max_chi2``, 4), ``"unknown"`` (σ over ``max_height_sigma``, 0.5,
/// half-extents) or ``"unseen"``, each class kept until a bar is cleared by
/// ``hysteresis_sigmas`` (1). The mask is the member cells connected to the
/// centre and the unknown cells they enclose; the tilt is fitted to its
/// member cells with an offset per view (cells' information divided by
/// ``overlap``, 4, Huber's constant ``huber``, 2, ``fit_iterations``, 5).
/// Each round steps ``damping`` (0.6) of the fitted tilt, at most
/// ``max_step_deg`` (8); a step that lowers the fitted cells' ZNCC at the
/// plane by more than ``read_back_drop`` (0.01) is halved up to
/// ``max_step_halvings`` (3) times, then the plane before it is kept. The
/// fit ends when a round's fitted tilt is under ``converged_deg`` (0.15), at
/// a reversal under ``reversal_sigmas`` (2) of its σ, or after
/// ``max_rounds`` (25).
///
/// ``warm_start`` is a ``state`` dict a call on the same patch returned (its
/// classes continue the hysteresis and its ``selected`` cells are the first
/// round's), or ``None``. A state the step can use also skips the Grown Plane
/// stage under ``start="grown_plane"``: it belongs to the placement it was
/// left at, which is a masked fit's answer, so pass it only for the track the
/// call that returned it gave back. A state whose cells were read with other
/// settings (its ``reading``) is not used, and ``warm_start_reason`` says so.
/// The stage is skipped too, with no state,
/// on a track that carries a measured patch surface stated in its own frame
/// (the patch's normal, its centre within the patch's own square), whatever
/// produced the surface: the masked fit continues from that frame, so a
/// committed hand turn is kept rather than searched away. Settings outside what the step takes are
/// refused before the photographs are decoded. ``images`` and the last four
/// keywords are :func:`fit`'s, and set the reading the step ends with.
///
/// Returns ``(EditableTrack, report)``, the report described under
/// :func:`grown_plane_normal`. Here ``estimate`` has ``kind``
/// ``"masked_plane"`` and carries ``start``, ``grown_plane`` (the Grown
/// Plane stage's estimate dict, as :func:`grown_plane_normal` reports it, or
/// ``None``), ``grown_plane_skipped`` (why the stage was skipped,
/// ``"per_cell_state"`` or ``"measured_surface"``, or ``None`` where it was
/// not), ``start_normal`` (where the masked fit started), ``reference``
/// and ``views`` (observations), ``side``, ``spacing`` (``None`` where no
/// view saw the plane) and ``cells_per_side``, ``outcome`` (``"converged"``,
/// ``"converged_reversal"``, ``"converged_read_back"``, ``"max_rounds"``,
/// ``"too_few_cells"`` or ``"no_reference"``), ``converged``, ``rounds``,
/// ``steps_deg``, ``normal``, ``masked_turn_deg``, ``sigma_weak_deg`` and
/// ``sigma_strong_deg``, ``chi2_per_dof`` and ``noise_scale`` (each ``None``
/// with no fit), ``fit_views``, ``member_cells``,
/// ``patch`` and ``read`` (the shares of ``member``, ``off``,
/// ``no_height``, ``unknown`` and ``mask`` over the patch's square and the
/// read square, each ``None`` where the reference sees no cell of it, as
/// with no fit), ``renders`` and ``samples``, ``warm_start`` (``"not_given"``,
/// ``"used"`` or ``"ignored"``) with ``warm_start_reason``, and ``state``
/// (``reading``, the settings its cells were read with, ``half_extent``,
/// ``spacing``, ``side``, ``cells_per_side``, ``classes``
/// as words, ``heights`` in half-extents and ``selected``, row-major), or
/// ``None``, ``surface``, ``included_texels``, ``colour_test``,
/// ``read_by_colour``, ``left_out`` and ``over_colour_limit``.
///
/// ``colour_reading=True`` reads a point through the reconstruction's colour
/// model where the colour test judges every view the step reads of it: the
/// views are compared as they are, and a view the test flags over the limit
/// of clearing inconsistent colour is left out of the fit. It is off by
/// default, when every point is read by ZNCC and the colour test decides
/// only the visibility bits of the views of calibrated images.
/// ``read_by_colour`` is ``True`` where the masked fit read the views by
/// colour, and ``False`` where it read them by ZNCC, as it always does with
/// ``colour_reading=False``. ``over_colour_limit`` lists the observations
/// whose views the colour test flags over the limit on the measured surface
/// and that were not left out, and ``left_out`` those left out of the fit
/// for that reason: their visibility bits are the geometry's. Both are
/// empty with ``colour_reading=False``.
///
/// In a reconstruction that holds patch surfaces the step also measures the
/// patch's surface, as :func:`refine_normals` does for each point it turns
/// with ``normal="masked_plane_normal"``: the patch is turned to the surface's normal
/// at its centre where the surface's slope there is significant, and the
/// returned track carries the surface (:attr:`EditableTrack.patch_surface`),
/// which a :func:`commit` writes. ``surface`` is ``"measured"``, with
/// ``included_texels`` its included texels, or why none was measured
/// (``"no_cell_reading"``, ``"no_centre_texel"``, ``"no_included_texel"`` or
/// ``"too_few_cells"``), when the track's surface is unmeasured. In a
/// reconstruction that holds none, ``surface`` and ``included_texels`` are
/// ``None`` and no surface is measured.
///
/// ``colour_test`` says how the measured surface's visibility bits were
/// decided, and is ``None`` where no surface was measured. ``"applied"``: the
/// reconstruction's colour test decided the bits of each view of a calibrated
/// image, in place of the view's cell shift; the first call over ``edited``
/// reads the test from every point's views and ``edited``'s base keeps it.
/// ``"not_available"``: no colour test can be read from the reconstruction
/// (its colour model calibrates no image, it has no inline keypoints, or its
/// patch frames or colour records cannot be read), so every view's bits are
/// by its cell shift. The core has a third answer, ``"photographs_missing"``,
/// for views that lack the photograph of an image some point observes; it
/// does not occur here, since an entry of ``images`` that is not the size
/// its camera says is refused before the step runs.
///
/// ``progress``, a :class:`sfmtool.progress.Progress`, receives the step's
/// phases, as :func:`grown_plane_normal`'s does; the result is the same
/// either way. Cancelling it stops the step. The step runs with the GIL
/// released, and Ctrl+C, or an exception ``on_event`` raises, stops it at the
/// next event reported from the calling thread and is raised from it.
///
/// Raises ``ValueError`` with the reason when the step is refused, and
/// ``InterruptedError`` when ``progress`` was cancelled.
#[pyfunction]
#[pyo3(signature = (
    track,
    edited,
    images,
    *,
    start = "grown_plane",
    warm_start = None,
    colour_reading = false,
    max_views = None,
    max_view_angle_deg = None,
    read_half_extents = None,
    min_read_samples = None,
    max_read_samples = None,
    cell_side = None,
    cell_reach = None,
    min_view_zncc = None,
    shift_floor_samples = None,
    min_cell_coverage = None,
    height_sigmas = None,
    max_chi2 = None,
    max_height_sigma = None,
    off_parallax_px = None,
    hysteresis_sigmas = None,
    overlap = None,
    huber = None,
    fit_iterations = None,
    max_rounds = None,
    damping = None,
    max_step_deg = None,
    converged_deg = None,
    reversal_sigmas = None,
    read_back_drop = None,
    max_step_halvings = None,
    max_seed_offset_px = None,
    max_cache_bytes = None,
    sigma_px = None,
    depth_likelihood_ratio_threshold = None,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
fn masked_plane_normal(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    images: &Bound<'_, PyAny>,
    start: &str,
    warm_start: Option<&Bound<'_, PyDict>>,
    colour_reading: bool,
    max_views: Option<usize>,
    max_view_angle_deg: Option<f64>,
    read_half_extents: Option<f64>,
    min_read_samples: Option<u32>,
    max_read_samples: Option<u32>,
    cell_side: Option<u32>,
    cell_reach: Option<u32>,
    min_view_zncc: Option<f64>,
    shift_floor_samples: Option<f64>,
    min_cell_coverage: Option<f64>,
    height_sigmas: Option<f64>,
    max_chi2: Option<f64>,
    max_height_sigma: Option<f64>,
    off_parallax_px: Option<f64>,
    hysteresis_sigmas: Option<f64>,
    overlap: Option<f64>,
    huber: Option<f64>,
    fit_iterations: Option<u32>,
    max_rounds: Option<u32>,
    damping: Option<f64>,
    max_step_deg: Option<f64>,
    converged_deg: Option<f64>,
    reversal_sigmas: Option<f64>,
    read_back_drop: Option<f64>,
    max_step_halvings: Option<u32>,
    max_seed_offset_px: Option<f64>,
    max_cache_bytes: Option<usize>,
    sigma_px: Option<f64>,
    depth_likelihood_ratio_threshold: Option<f64>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let d = MaskedPlaneNormalOptions::default();
    let options = MaskedPlaneNormalOptions {
        start: parse_start(start)?,
        warm_start: warm_start.map(parse_state).transpose()?,
        colour_reading,
        max_views: max_views.unwrap_or(d.max_views),
        max_view_angle_deg: max_view_angle_deg.unwrap_or(d.max_view_angle_deg),
        read_half_extents: read_half_extents.unwrap_or(d.read_half_extents),
        min_read_samples: min_read_samples.unwrap_or(d.min_read_samples),
        max_read_samples: max_read_samples.unwrap_or(d.max_read_samples),
        cell_side: cell_side.unwrap_or(d.cell_side),
        cell_reach: cell_reach.unwrap_or(d.cell_reach),
        min_view_zncc: min_view_zncc.unwrap_or(d.min_view_zncc),
        shift_floor_samples: shift_floor_samples.unwrap_or(d.shift_floor_samples),
        min_cell_coverage: min_cell_coverage.unwrap_or(d.min_cell_coverage),
        height_sigmas: height_sigmas.unwrap_or(d.height_sigmas),
        max_chi2: max_chi2.unwrap_or(d.max_chi2),
        max_height_sigma: max_height_sigma.unwrap_or(d.max_height_sigma),
        off_parallax_px: off_parallax_px.unwrap_or(d.off_parallax_px),
        hysteresis_sigmas: hysteresis_sigmas.unwrap_or(d.hysteresis_sigmas),
        overlap: overlap.unwrap_or(d.overlap),
        huber: huber.unwrap_or(d.huber),
        fit_iterations: fit_iterations.unwrap_or(d.fit_iterations),
        max_rounds: max_rounds.unwrap_or(d.max_rounds),
        damping: damping.unwrap_or(d.damping),
        max_step_deg: max_step_deg.unwrap_or(d.max_step_deg),
        converged_deg: converged_deg.unwrap_or(d.converged_deg),
        reversal_sigmas: reversal_sigmas.unwrap_or(d.reversal_sigmas),
        read_back_drop: read_back_drop.unwrap_or(d.read_back_drop),
        max_step_halvings: max_step_halvings.unwrap_or(d.max_step_halvings),
        fit: fit_options(
            max_seed_offset_px,
            max_cache_bytes,
            sigma_px,
            depth_likelihood_ratio_threshold,
        ),
        grown_plane: d.grown_plane,
        always_grown_plane: d.always_grown_plane,
    };
    // Refuse the settings before the photographs are decoded.
    options.check().map_err(value_err)?;
    let posed = PosedViews::from_reconstruction(&edited.inner.base);
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    let (track, edited) = (&track.inner, &edited.inner);
    // The step reports its phases from the calling thread.
    let (next, report) = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_masked_plane_normal(
            track,
            edited,
            &views,
            &RegionPool::for_kernel_call(),
            &options,
            progress,
        )
    })?
    .map_err(kernel_err)?;
    let d = normal_report_dict(py, &report)?;
    Ok((
        PyEditableTrack {
            inner: Arc::new(next),
        },
        d.unbind(),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(masked_plane_normal, m)?)?;
    Ok(())
}
