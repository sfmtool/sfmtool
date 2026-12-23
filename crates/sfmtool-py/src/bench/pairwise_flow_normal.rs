// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for the pairwise-flow normal (`pairwise_flow_normal`), and
//! the dict form of its report's rounds.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::bench::{
    pairwise_flow_normal as core_pairwise_flow_normal, PairwiseFlowCrop, PairwiseFlowFit,
    PairwiseFlowNormalOptions, PairwiseFlowOutcome, PairwiseFlowPair, PairwiseFlowRadius,
    PairwiseFlowRound, PairwiseFlowRounds,
};
use sfmtool_core::camera::sampler::RegionPool;

use super::normal::{maybe_vector, normal_report_dict};
use super::{views_of, PyEditableTrack};
use crate::helpers::kernel_err;
use crate::helpers::value_err;
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};
use crate::reconstruction::edited::PyEditedReconstruction;

/// The word for how a round of the pairwise-flow normal, or the step, ended.
fn outcome_name(outcome: PairwiseFlowOutcome) -> &'static str {
    match outcome {
        PairwiseFlowOutcome::Turned => "turned",
        PairwiseFlowOutcome::SinglePair => "single_pair",
        PairwiseFlowOutcome::Undetermined => "undetermined",
        PairwiseFlowOutcome::Unstable => "unstable",
    }
}

/// The dict form of one observation's crop in a round, `kind` naming which.
fn crop_dict<'py>(py: Python<'py>, crop: &PairwiseFlowCrop) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match crop {
        &PairwiseFlowCrop::Rendered {
            image,
            angle_deg,
            samples_per_pixel,
            coverage,
        } => {
            d.set_item("kind", "rendered")?;
            d.set_item("image", image)?;
            d.set_item("angle_deg", angle_deg)?;
            d.set_item("samples_per_pixel", samples_per_pixel)?;
            d.set_item("coverage", coverage)?;
        }
        &PairwiseFlowCrop::TooOblique { image, angle_deg } => {
            d.set_item("kind", "too_oblique")?;
            d.set_item("image", image)?;
            d.set_item("angle_deg", angle_deg)?;
        }
        PairwiseFlowCrop::NotAttempted => d.set_item("kind", "not_attempted")?,
    }
    Ok(d)
}

/// The dict form of one pair's plane at one radius.
fn fit_dict<'py>(py: Python<'py>, fit: &PairwiseFlowFit) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("normal", maybe_vector(py, Some(fit.normal)))?;
    d.set_item("sigma_deg", fit.sigma_deg)?;
    d.set_item("sigma_texture_deg", fit.sigma_texture_deg)?;
    d.set_item("sigma_residual_deg", fit.sigma_residual_deg)?;
    d.set_item("offset", maybe_vector(py, Some(fit.offset)))?;
    d.set_item("rms_residual", fit.rms_residual)?;
    d.set_item("residual_variance", fit.residual_variance)?;
    d.set_item("determined", fit.determined)?;
    d.set_item("combined", fit.combined)?;
    Ok(d)
}

/// The dict form of one pair of rendered crops in a round.
fn pair_dict<'py>(py: Python<'py>, pair: &PairwiseFlowPair) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("observations", pair.observations.to_vec())?;
    d.set_item("images", pair.images.to_vec())?;
    d.set_item("angle_deg", pair.angle_deg)?;
    d.set_item("level", pair.level)?;
    d.set_item("half_width", pair.half_width)?;
    let fits = PyList::empty(py);
    for fit in &pair.fits {
        match fit {
            Some(fit) => fits.append(fit_dict(py, fit)?)?,
            None => fits.append(py.None())?,
        }
    }
    d.set_item("fits", fits)?;
    Ok(d)
}

/// The dict form of the pairs combined at one radius.
fn radius_dict<'py>(py: Python<'py>, row: &PairwiseFlowRadius) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("radius", row.radius)?;
    d.set_item("normal", maybe_vector(py, row.normal))?;
    d.set_item("sigma_deg", row.sigma_deg)?;
    d.set_item("mean_chi2", row.mean_chi2)?;
    d.set_item("pairs_fitted", row.pairs_fitted)?;
    d.set_item("pairs_determined", row.pairs_determined)?;
    d.set_item("pairs_combined", row.pairs_combined)?;
    Ok(d)
}

/// The dict form of one round.
fn round_dict<'py>(py: Python<'py>, round: &PairwiseFlowRound) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("plane_normal", maybe_vector(py, Some(round.plane_normal)))?;
    d.set_item("sample_spacing", round.sample_spacing)?;
    d.set_item("samples_per_patch", round.samples_per_patch)?;
    d.set_item("crop_half_width", round.crop_half_width)?;
    let crops = PyList::empty(py);
    for crop in &round.crops {
        crops.append(crop_dict(py, crop)?)?;
    }
    d.set_item("crops", crops)?;
    let pairs = PyList::empty(py);
    for pair in &round.pairs {
        pairs.append(pair_dict(py, pair)?)?;
    }
    d.set_item("pairs", pairs)?;
    let radii = PyList::empty(py);
    for row in &round.radii {
        radii.append(radius_dict(py, row)?)?;
    }
    d.set_item("radii", radii)?;
    d.set_item("outcome", outcome_name(round.outcome))?;
    d.set_item("chosen_radius", round.chosen_radius)?;
    d.set_item("normal", maybe_vector(py, round.normal))?;
    d.set_item("sigma_deg", round.sigma_deg)?;
    d.set_item("from_mean_view_deg", round.from_mean_view_deg)?;
    d.set_item("next_plane", maybe_vector(py, round.next_plane))?;
    Ok(d)
}

/// The dict form of what the pairwise-flow normal did: how it ended, the
/// radius, normal, σ and turn of the answer it turned the patch to, and every
/// round.
pub(super) fn rounds_dict<'py>(
    py: Python<'py>,
    rounds: &PairwiseFlowRounds,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", "pairwise_flow")?;
    d.set_item("outcome", outcome_name(rounds.outcome))?;
    d.set_item("chosen_radius", rounds.chosen_radius)?;
    d.set_item("normal", maybe_vector(py, rounds.normal))?;
    d.set_item("sigma_deg", rounds.sigma_deg)?;
    d.set_item("turn_deg", rounds.turn_deg)?;
    let list = PyList::empty(py);
    for round in &rounds.rounds {
        list.append(round_dict(py, round)?)?;
    }
    d.set_item("rounds", list)?;
    Ok(d)
}

/// Turn a track-stage `track`'s patch to the plane on which dense optical
/// flow between pairs of its observations agrees, at the largest support where
/// it agrees: the pairwise-flow normal.
///
/// In each round every ``in`` observation's photograph is rendered onto one
/// plane through the patch's centre, on one grid all the views share; a view
/// more than 80 degrees from the plane's normal is left out. For every pair of
/// rendered crops, or ten of them chosen by a shuffle with a fixed seed, the
/// DIS flow from one crop to the other is computed at the pyramid level of the
/// pair's coarser view, and the plane through the point with a free 2D offset
/// is fitted to that flow over a disc at each of ten radii, 0.5 to 12 patch
/// half-extents. At each radius the pairs whose σ is at most 10 degrees are
/// combined, and the round's answer is the combined normal at the largest
/// radius with at least two such pairs whose mean χ² is at most 2. The step
/// runs three rounds, the first on the track's normal and each later one on
/// the round before's answer, or its combination at radius 1 where it had
/// none; a point with exactly two observations runs one round, read at radius
/// 1. An answer more than 80 degrees from the mean viewing direction is no
/// answer. ``specs/core/bench/pairwise-flow-normal.md`` § "Constants" gives
/// every value the step reads with.
///
/// Only the outcomes ``"turned"`` and ``"single_pair"`` turn the patch; under
/// ``"undetermined"`` and ``"unstable"`` the track is read back at the normal
/// it was given. The centre does not move and no keypoint is written.
/// ``images`` are :func:`fit`'s. ``resolution`` (default 24, 2 to 1024) is the
/// patch resolution of the reading the step ends with where the reconstruction
/// stores no patch bitmaps; one that stores them is read at theirs.
///
/// Returns ``(EditableTrack, report)``, the report described under
/// :func:`grown_plane_normal`. Here ``estimate`` has ``kind``
/// ``"pairwise_flow"`` and carries ``outcome`` (the last round's:
/// ``"turned"``, ``"single_pair"``, ``"undetermined"`` or ``"unstable"``),
/// ``chosen_radius``, ``normal`` (facing as the given normal faces),
/// ``sigma_deg`` and ``turn_deg`` (each ``None`` where the patch was not
/// turned) and ``rounds``, one dict per round in the order run, with
/// ``plane_normal`` (the plane the crops were rendered on, facing the views),
/// ``sample_spacing`` (scene units per grid sample) and ``samples_per_patch``
/// (both ``None`` where no view saw the plane), ``crop_half_width`` (grid
/// samples), ``crops``, ``pairs``, ``radii``, ``outcome`` (that round's,
/// on that round alone), ``chosen_radius``, ``normal`` (the round's answer,
/// facing the views, or ``None``), ``sigma_deg``, ``from_mean_view_deg`` and
/// ``next_plane`` (``None`` where no round follows).
///
/// ``crops`` has one dict per observation, ``kind`` naming what the round
/// made of it: ``"rendered"`` with ``image``, ``angle_deg`` (between the
/// view's line of sight and the plane's normal), ``samples_per_pixel`` and
/// ``coverage``; ``"too_oblique"`` with ``image`` and ``angle_deg``; or
/// ``"not_attempted"``. ``pairs`` has one dict per pair read, in observation
/// order: ``observations``, ``images``, ``angle_deg`` (between the two
/// views, ``None`` where either crop has no centre), ``level`` (the pyramid level read), ``half_width`` (of the square
/// read, samples at that level) and ``fits``, one per radius, ``None`` where
/// the pair has no fit there, else a dict with ``normal``, ``sigma_deg``
/// (the larger of ``sigma_texture_deg`` and ``sigma_residual_deg``),
/// ``sigma_texture_deg``, ``sigma_residual_deg``, ``offset`` (``(2,)``, grid
/// samples), ``rms_residual``, ``residual_variance``, ``determined`` and
/// ``combined``. ``radii`` has one dict per radius: ``radius``, ``normal``
/// (``None`` with no determined pair), ``sigma_deg`` and ``mean_chi2``
/// (``None`` where there is none), ``pairs_fitted``, ``pairs_determined`` and
/// ``pairs_combined``. Vectors are float64 arrays.
///
/// ``progress``, a :class:`sfmtool.progress.Progress`, receives the step's
/// phases, ``pairwise flow normal`` at the top, and its detail phases when
/// detail is on, as :func:`grown_plane_normal`'s does; the result is the
/// same either way. Cancelling it stops the step. The step runs with the GIL
/// released, and Ctrl+C, or an exception ``on_event`` raises, stops it at the
/// next event reported from the calling thread and is raised from it.
///
/// Raises ``ValueError`` with the reason when the step is refused, including a
/// setting it does not take, and ``InterruptedError`` when ``progress`` was
/// cancelled.
#[pyfunction]
#[pyo3(signature = (
    track,
    edited,
    images,
    *,
    resolution = None,
    progress = None,
))]
fn pairwise_flow_normal(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    images: &Bound<'_, PyAny>,
    resolution: Option<u32>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let options = PairwiseFlowNormalOptions {
        resolution: resolution.unwrap_or(PairwiseFlowNormalOptions::default().resolution),
    };
    // Refuse the settings before the photographs are decoded.
    options.check().map_err(value_err)?;
    let posed = PosedViews::from_reconstruction(&edited.inner.base);
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    let (track, edited) = (&track.inner, &edited.inner);
    // The step reports its phases from the calling thread.
    let (next, report) = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_pairwise_flow_normal(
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

/// Register the pairwise-flow normal on the `sfmtool.bench` submodule.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pairwise_flow_normal, m)?)?;
    Ok(())
}
