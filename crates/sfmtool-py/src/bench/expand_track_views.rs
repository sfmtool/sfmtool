// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for expanding the views of every track of a
//! reconstruction: the op Expand All Track Views of `sfmtool-ops`, run on a
//! reconstruction and written back as one new value; and what `sfm xform
//! --expand-track-views` reads the op's settings and prints its help from.

use std::sync::Arc;

use pyo3::prelude::*;

use sfmtool_core::bench::{ExpandTrackViewsError, ExpandTrackViewsOptions};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::EditedReconstruction;
use sfmtool_ops::{
    AllPhotographs, ExpandAllTrackViews, Op, OpError, Photographs, ReconstructionInput,
    ReconstructionOutput,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{ParamPath, Params, Values};

use super::views_of;
use crate::helpers::{kernel_err, py_to_json, serde_to_py, value_err};
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};
use crate::PySfmrReconstruction;

/// The op's refusal or failure as Python raises it: a setting's refusal
/// without [`OpError`]'s "bad params:", and the run's own error, a cancel
/// included, as [`kernel_err`] raises a kernel's.
fn op_err(e: OpError) -> PyErr {
    match e {
        OpError::Params(e) => value_err(e),
        OpError::ExpandTrackViews(e) => kernel_err(e),
        OpError::Cancelled => kernel_err(ExpandTrackViewsError::Cancelled),
        e => value_err(e),
    }
}

/// The op's params `value` holds, checked by their schema and then together
/// by the op. A refusal names the setting by its path under `at`, where the
/// caller wrote the params.
fn checked_params(value: &Value, at: &ParamPath) -> Result<ExpandTrackViewsOptions, OpError> {
    let params = ExpandTrackViewsOptions::from_value(value).map_err(|e| e.under(at))?;
    ExpandAllTrackViews::check_params(&params).map_err(|e| match e {
        OpError::NoViewSource { path } => OpError::NoViewSource {
            path: at.join(&path),
        },
        e => e,
    })?;
    Ok(params)
}

/// Add to each point's track of `recon` an observation in every image that
/// sees the point's patch and that the track's thresholds take in, and give
/// back a new reconstruction that holds them. This runs the op Expand All
/// Track Views (``EXPAND_TRACK_VIEWS_OP``).
///
/// For each point this does what :func:`search_geometry`, :func:`evaluate`
/// and :func:`commit` do to a track put on the bench from that point with
/// every observation ``in`` and pinned: the search asks the reconstruction's
/// geometry which other images see the patch from its front and show what
/// the track's own views show, and adds each as a candidate observation at
/// the patch centre's projection; the evaluation scores each candidate
/// against the point's stored bitmap and takes in the ones that clear the
/// track's thresholds, which are the ones every track put on the bench
/// starts with. No observation a point has is removed or moved, and no
/// point, patch or camera moves. No index moves: the value returned has the
/// input's points at the input's indexes. `recon` itself is not changed. A
/// caller holding an :class:`~sfmtool.reconstruction.EditedReconstruction`
/// folds it first with its ``materialize``.
///
/// ``params`` is the op's params, a dict with one group of settings per
/// source of views: ``{"geometry": {"enabled": True, "min_relative_zncc":
/// 0.7}}``. A setting or a group left out, or ``params`` left out, is the
/// default. ``geometry`` is the one source: ``enabled``, on by default,
/// switches it, and ``min_relative_zncc``, 0.7 by default, is the fraction
/// of a track's own self-agreement that an image's ZNCC to the track's
/// reference appearance has to reach for the geometry to admit it, in ``0``
/// to ``1``. :func:`expand_track_views_help` gives every setting with its
/// type, default and range.
///
/// A point at infinity is searched like any other. A point with no
/// observation or no patch frame, one a step refused, and one whose
/// evaluation turned out an observation it already had are skipped and keep
/// every column they had. An added observation's keypoint is the patch
/// centre's projection, and the point is not triangulated again;
/// :func:`refit_points` afterwards localizes the added keypoints and solves
/// the points with them.
///
/// ``images`` is one decoded image per image of `recon`, or a prebuilt
/// :class:`ImagePyramidSet`, as :func:`fit` takes them. A point's search
/// renders its patch in every image that could see it, so a run reads far
/// more of the photographs than :func:`refit_points` does. ``progress``, a
/// :class:`sfmtool.progress.Progress`, receives the phases ``expand track
/// views`` and ``write back`` and a count of ``points`` in the first;
/// cancelling it stops the run. The points are expanded in parallel with the
/// GIL released, while the calling thread takes the GIL every 50 ms to run
/// Python's signal handlers and deliver the events; a handler that raises
/// (``KeyboardInterrupt`` for Ctrl+C), or an ``on_event`` that raises, stops
/// the run, and its exception is raised.
///
/// Returns ``(SfmrReconstruction, report)``. The report is the op's values:
/// the totals ``searched`` (points the sources were asked about),
/// ``expanded`` (points that gained an observation), ``candidates``
/// (candidate observations, over every point) and ``added`` (observations
/// added, over every point); ``skipped``, a dict of the points skipped by
/// why (``no_observations``, ``no_patch_frame``, ``search_refused``,
/// ``evaluation_refused``, ``observation_turned_out``, ``no_bitmap`` and
/// ``commit_refused``); and ``points``, a list with one dict per point in
/// index order. Each has ``index`` and ``outcome``, a dict whose ``kind`` is
/// ``"searched"``, with ``candidates``, ``added`` and ``added_images`` (the
/// images of the added observations, ascending), or ``"skipped"``, with
/// ``why``, a dict whose ``kind`` is one of the names ``skipped`` counts and
/// which, for a step's refusal, carries the step's sentence.
///
/// Raises ``ValueError`` naming the setting by its path
/// (``params.geometry.min_relative_zncc``) for a key the op does not have, a
/// value of the wrong type or out of its range, and every source switched
/// off (``params.geometry.enabled``); ``ValueError`` with the reason when the run as a
/// whole is refused: a ``sift_files`` reconstruction, one with no patch
/// frames or no posed image; and ``TypeError`` for a value in ``params``
/// that has no JSON form. Raises the exception a signal handler or
/// ``on_event`` raised while the run went, or ``InterruptedError`` where
/// ``progress`` was cancelled.
#[pyfunction]
#[pyo3(signature = (recon, images, *, params = None, progress = None))]
fn expand_track_views(
    py: Python<'_>,
    recon: &PySfmrReconstruction,
    images: &Bound<'_, PyAny>,
    params: Option<&Bound<'_, PyAny>>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(PySfmrReconstruction, Py<PyAny>)> {
    let params = match params {
        None => json!({}),
        Some(params) => py_to_json(params, "params")?,
    };
    // Refuse the settings before the photographs are decoded.
    let params = checked_params(&params, &ParamPath::root().key("params")).map_err(op_err)?;
    let posed = PosedViews::from_reconstruction(recon.inner());
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    let input = Arc::new(EditedReconstruction::new(Arc::new(recon.inner().clone())));
    let inputs = ReconstructionInput {
        reconstruction: Arc::clone(&input),
    };
    // The points are expanded on the rayon pool, whose workers cannot run
    // Python's signal handlers, so the run goes on a thread of its own while
    // the calling thread runs them every 50 ms.
    let result = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let pool = RegionPool::for_kernel_call();
        let photographs = AllPhotographs(Photographs {
            images: &views,
            pool: &pool,
        });
        ExpandAllTrackViews::run(inputs, &params, photographs, progress)
    })?;
    let (output, report) = result.map_err(op_err)?;
    // Neither value has pending edits, so its base is the answer. The input's
    // copy is the answer of a run that changed nothing.
    let next = match output {
        ReconstructionOutput::Unchanged { .. } => input,
        ReconstructionOutput::Next { reconstruction, .. } => reconstruction,
    };
    let next = Arc::unwrap_or_clone(Arc::unwrap_or_clone(next).base);
    let report = serde_to_py(py, &report.to_value())?;
    Ok((PySfmrReconstruction::new(next), report))
}

/// Read the settings of :func:`expand_track_views` from the text form an
/// ``sfm xform`` option takes, ``[KEY=VALUE][,KEY=VALUE]...``, and return the
/// ``params`` argument it says, with every setting: the ones the text gives
/// and the defaults of the others.
///
/// ``KEY`` is a setting's name, with a dot after its group
/// (``geometry.min_relative_zncc=0.5``). ``specs/params.md`` § "The text
/// form" says what a value may be. The empty string is the defaults.
///
/// Raises ``ValueError`` naming the setting for an unknown key (with the
/// keys at its level), a value of the wrong type or out of its range, a key
/// given twice, and every source switched off.
#[pyfunction]
fn parse_expand_track_views_text(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    let value = ExpandTrackViewsOptions::schema()
        .parse_text(text)
        .map_err(value_err)?;
    let params = checked_params(&value, &ParamPath::root()).map_err(op_err)?;
    serde_to_py(py, &params.to_value())
}

/// What :func:`expand_track_views` does and its settings, as text for a
/// person: the op's id and title, what it does, then one entry per setting,
/// ``KEY=DEFAULT``, with what the setting takes, its unit, its range and what
/// it is. The keys are the ones :func:`parse_expand_track_views_text` reads.
#[pyfunction]
fn expand_track_views_help() -> String {
    let meta = ExpandAllTrackViews::meta();
    format!(
        "{}: {}\n{}\n\n{}",
        ExpandAllTrackViews::ID,
        meta.title,
        meta.doc,
        ExpandTrackViewsOptions::schema().describe_text()
    )
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(expand_track_views, m)?)?;
    m.add_function(wrap_pyfunction!(parse_expand_track_views_text, m)?)?;
    m.add_function(wrap_pyfunction!(expand_track_views_help, m)?)?;
    m.add("EXPAND_TRACK_VIEWS_OP", ExpandAllTrackViews::ID)?;
    Ok(())
}
