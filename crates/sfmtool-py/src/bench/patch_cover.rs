// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for building a patch cover: a new reconstruction whose
//! points are a few patches, each as large as the photographs agree on one
//! surface, that together cover what they can of the photographs.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::bench::{
    build_patch_cover as core_build_patch_cover, PatchCoverOptions, PatchCoverReport, StartOutcome,
};
use sfmtool_core::camera::sampler::RegionPool;

use super::views_of;
use crate::helpers::kernel_err;
use crate::helpers::value_err;
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};
use crate::PySfmrReconstruction;

/// Build a **patch cover** of `recon`: a new reconstruction with the same
/// cameras and images, whose points are a few patches, each as large as the
/// photographs agree on one surface, that together cover what they can of the
/// photographs. None of `recon`'s points is in it, and `recon` itself is not
/// changed.
///
/// A patch starts from a finite point of `recon` that has a patch and that two
/// or more posed images observe, the start that would cover most first. Its
/// square is doubled in size while the photographs kept back agree with the
/// surface :func:`masked_plane_normal` measures from the others, and the
/// texels of the largest one on which they agree are the patch. It becomes a
/// point, with a measured patch surface, a bitmap, and a keypoint and
/// visibility bits in each photograph that observes it, when enough of it is
/// kept, enough photographs show it, and enough of what it covers is not
/// covered yet.
///
/// A keyword left ``None`` takes the Rust default. ``min_texel_px`` (1.5) is
/// the fewest photograph pixels a texel is wide, which sets the smallest patch:
/// 24 texels, 36 pixels. ``max_measuring_views`` (12) is the most photographs
/// one size is measured from. ``min_zncc`` (0.6) is the score over which two
/// photographs agree. ``min_kept_share`` (0.39) is the share of its square a
/// patch must keep, ``min_observations`` (3) the observations it needs, and
/// ``min_new_share`` (0.3) the share of what it covers that must be new.
/// ``recentre`` (``True``) moves each patch at the end to where its own
/// keypoints triangulate. The run stops when ``stop_starts`` (40) measured
/// starts in a row together cover less than ``stop_share`` (0.005) of the
/// photographs, or when no start is left.
///
/// ``images`` is one decoded image per image of `recon`, or a prebuilt
/// :class:`ImagePyramidSet`, as :func:`fit` takes them. ``progress``, a
/// :class:`sfmtool.progress.Progress`, receives the phases ``read starts``,
/// ``measure patches``, with a count of the ``points`` that are decided, and
/// ``render patches``, and an info message with the run's totals; cancelling
/// it stops the run. The starts are measured in parallel with the GIL
/// released, while the calling thread takes the GIL every 50 ms to run
/// Python's signal handlers and deliver the events. The answer is the same for
/// any number of threads.
///
/// Returns ``(SfmrReconstruction, report)``. The report carries
/// ``points_at_infinity`` and ``unusable_points`` (no start: the latter have
/// no patch or fewer than two posed images), ``candidates`` (the points a patch
/// could start from), ``patches``, ``measured_starts``, ``cover_share`` (the
/// share of the posed photographs' area the patches cover), ``stop``
/// (``"no_start_left"`` or ``"little_added"``), ``outcomes`` (a dict of how many
/// starts ended in each way) and ``starts``, a list with one dict per start in
/// the order they were taken. Each start has ``source_point`` (`recon`'s point
/// it started from), ``outcome``, ``sizes``, ``kept_share`` (of the largest
/// square that passed, ``None`` where none did) and ``new_cover_share`` (the
/// share of all the photographs it newly covers). ``outcome`` is ``"kept"``,
/// ``"covered"`` (not measured: its square is covered already),
/// ``"nothing_measured"`` (no size passed), ``"little_kept"``,
/// ``"few_observations"`` or ``"little_new"``; a kept start adds ``point``, its
/// patch's index in the reconstruction returned, and one with few observations
/// adds ``observations``. Each of ``sizes`` has ``half_extent``, in world
/// units, ``side_px``, the square's side in its reference photograph, and
/// ``outcome``: ``"passed"``, ``"few_photographs"``, ``"nothing_measured"`` or
/// ``"photographs_disagree"``.
///
/// Raises ``ValueError`` with the reason when the run as a whole is refused: a
/// ``sift_files`` reconstruction, one with no patch frames or no posed image,
/// or a keyword outside what the run takes. Raises the exception a signal
/// handler or ``on_event`` raised while the run went, or ``InterruptedError``
/// where ``progress`` was cancelled.
#[pyfunction]
#[pyo3(signature = (
    recon,
    images,
    *,
    min_texel_px = None,
    max_measuring_views = None,
    min_zncc = None,
    min_kept_share = None,
    min_observations = None,
    min_new_share = None,
    recentre = None,
    stop_share = None,
    stop_starts = None,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
fn build_patch_cover(
    py: Python<'_>,
    recon: &PySfmrReconstruction,
    images: &Bound<'_, PyAny>,
    min_texel_px: Option<f64>,
    max_measuring_views: Option<usize>,
    min_zncc: Option<f64>,
    min_kept_share: Option<f64>,
    min_observations: Option<usize>,
    min_new_share: Option<f64>,
    recentre: Option<bool>,
    stop_share: Option<f64>,
    stop_starts: Option<usize>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(PySfmrReconstruction, Py<PyDict>)> {
    let d = PatchCoverOptions::default();
    let options = PatchCoverOptions {
        min_texel_px: min_texel_px.unwrap_or(d.min_texel_px),
        max_measuring_views: max_measuring_views.unwrap_or(d.max_measuring_views),
        min_zncc: min_zncc.unwrap_or(d.min_zncc),
        min_kept_share: min_kept_share.unwrap_or(d.min_kept_share),
        min_observations: min_observations.unwrap_or(d.min_observations),
        min_new_share: min_new_share.unwrap_or(d.min_new_share),
        recentre: recentre.unwrap_or(d.recentre),
        stop_share: stop_share.unwrap_or(d.stop_share),
        stop_starts: stop_starts.unwrap_or(d.stop_starts),
    };
    // Refuse the settings before the photographs are decoded.
    options.check().map_err(value_err)?;
    let posed = PosedViews::from_reconstruction(recon.inner());
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    // The starts are measured on the rayon pool, whose workers cannot run
    // Python's signal handlers, so the run goes on a thread of its own while
    // the calling thread runs them every 50 ms.
    let recon = recon.inner();
    let result = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let pool = RegionPool::for_kernel_call();
        core_build_patch_cover(recon, &views, &pool, &options, progress)
    })?;
    let (cover, report) = result.map_err(kernel_err)?;
    let d = report_dict(py, &report)?;
    Ok((PySfmrReconstruction::new(cover), d.unbind()))
}

/// The dict form of a run's report.
fn report_dict<'py>(py: Python<'py>, report: &PatchCoverReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("points_at_infinity", report.points_at_infinity)?;
    d.set_item("unusable_points", report.unusable_points)?;
    d.set_item("candidates", report.candidates)?;
    d.set_item("patches", report.kept().count())?;
    d.set_item("measured_starts", report.measured())?;
    d.set_item("cover_share", report.cover_share)?;
    d.set_item("stop", report.stop.name())?;
    let outcomes = PyDict::new(py);
    for name in StartOutcome::NAMES {
        outcomes.set_item(name, report.count(name))?;
    }
    d.set_item("outcomes", outcomes)?;
    let starts = PyList::empty(py);
    for start in &report.starts {
        let s = PyDict::new(py);
        s.set_item("source_point", start.source_point)?;
        s.set_item("outcome", start.outcome.name())?;
        match start.outcome {
            StartOutcome::Kept { point } => s.set_item("point", point)?,
            StartOutcome::FewObservations { observations } => {
                s.set_item("observations", observations)?;
            }
            _ => {}
        }
        s.set_item("kept_share", start.kept_share)?;
        s.set_item("new_cover_share", start.new_cover_share)?;
        let sizes = PyList::empty(py);
        for size in &start.sizes {
            let z = PyDict::new(py);
            z.set_item("half_extent", size.half_extent)?;
            z.set_item("side_px", size.side_px)?;
            z.set_item("outcome", size.outcome.name())?;
            sizes.append(z)?;
        }
        s.set_item("sizes", sizes)?;
        starts.append(s)?;
    }
    d.set_item("starts", starts)?;
    Ok(d)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_patch_cover, m)?)?;
    Ok(())
}
