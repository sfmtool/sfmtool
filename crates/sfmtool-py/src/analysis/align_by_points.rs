// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Binding for aligning a reconstruction to one or more others by points
//! (``sfmtool.analysis.align_by_points``; see
//! ``specs/core/analysis/reconstruction-alignment.md``, "Correspondences by
//! points").

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::analysis::alignment::{align_by_points as core_align_by_points, CarriedTracks};
use sfmtool_core::progress::Cancelled;

use crate::geometry::se3_transform::PySe3Transform;
use crate::progress::{cancelled_err, run, PyProgress, Watch};
use crate::PySfmrReconstruction;

/// One `(target, pairs)` row of the binding's `targets`.
type TargetRow<'py> = (PyRef<'py, PySfmrReconstruction>, Vec<(u32, u32)>);

/// One direction's counts as a dict of [`CarriedTracks`]' fields.
fn carried_dict<'py>(py: Python<'py>, c: &CarriedTracks) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("tracks", c.tracks)?;
    d.set_item("triangulated", c.triangulated)?;
    d.set_item("kept", c.kept)?;
    d.set_item("median_residual_px", c.median_residual_px)?;
    d.set_item("one_image_tracks", c.one_image_tracks)?;
    d.set_item("one_image_resolved", c.one_image_resolved)?;
    d.set_item(
        "one_image_without_patch_frames",
        c.one_image_without_patch_frames,
    )?;
    Ok(d)
}

/// Fit the similarity taking ``source`` onto the frame its targets share, by
/// cross-triangulation.
///
/// For each target, each of the source's tracks seen in two or more of the
/// images it shares with the target is triangulated through the target's
/// cameras, and each of the target's tracks through the source's; a track
/// seen in only one shared image is placed on the other reconstruction's
/// patch squares or surfaces there, as a measurement endpoint is. The
/// correspondences of every target are fitted together by a robust,
/// uncertainty-weighted similarity with a symmetric scale, so with one target
/// the fit of the target onto the source is the inverse of this one.
///
/// Args:
///     source: The reconstruction to align.
///     targets: ``(target, pairs)`` rows, every target in the same frame;
///         ``pairs`` is the target's ``(source image, target image)`` index
///         pairs, as ``pair_images`` returns them.
///     estimate_scale: Fit a similarity (True) or a rigid transform (False).
///     progress: An optional ``sfmtool.progress.Progress``.
///
/// Returns:
///     A dict: ``transform`` (an ``Se3Transform``, source to the targets'
///     frame); ``correspondences``, ``inliers`` and ``inlier_share``;
///     ``rms``, the inliers' RMS residual in the targets' units, each
///     residual weighted by its correspondence's precision as the fit weights
///     it; ``normalised_rms``, the RMS of the inliers' residuals divided by
///     their expected spread at one pixel of noise per ray, what the fit
///     minimises (about 1 or less for a consistent pair); ``warnings``,
///     a list of sentences, each a sign that the reconstructions differ by more
///     than a similarity; and ``targets``, one dict per target with
///     ``correspondences``, ``pairs_used``, ``pairs_of_different_size``,
///     ``residual_ratio``, ``triangulated_share`` (each ``None`` where
///     undefined), ``none_reason`` (why a target gave no correspondence,
///     ``None`` otherwise), and ``source_tracks`` and ``target_tracks``, dicts
///     of what each side's tracks gave: ``tracks``, ``triangulated``, ``kept``,
///     ``median_residual_px``, ``one_image_tracks``, ``one_image_resolved`` and
///     ``one_image_without_patch_frames``.
///
/// Raises:
///     ValueError: no target gave a correspondence, the correspondences are
///         too few or lie on one line, a pair names an image that does not
///         exist, or a reconstruction's keypoints cannot be read.
///     InterruptedError: the progress was cancelled.
#[pyfunction]
#[pyo3(signature = (source, targets, estimate_scale=true, progress=None))]
fn align_by_points<'py>(
    py: Python<'py>,
    source: PyRef<'py, PySfmrReconstruction>,
    targets: Vec<TargetRow<'py>>,
    estimate_scale: bool,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Bound<'py, PyDict>> {
    let source_inner = source.inner();
    let rows: Vec<(&sfmtool_core::SfmrReconstruction, &[(u32, u32)])> = targets
        .iter()
        .map(|(t, pairs)| (t.inner(), pairs.as_slice()))
        .collect();
    let result = run(py, progress.as_deref(), Watch::Polled, |p| {
        let fit = core_align_by_points(source_inner, &rows, estimate_scale, p);
        match fit {
            Err(_) if p.is_cancelled() => Err(None),
            Err(reason) => Err(Some(reason)),
            Ok(fit) => Ok(fit),
        }
    })?;
    let fit = match result {
        Ok(fit) => fit,
        Err(None) => return Err(cancelled_err(Cancelled)),
        Err(Some(reason)) => return Err(PyValueError::new_err(reason)),
    };

    let out = PyDict::new(py);
    out.set_item(
        "transform",
        Py::new(
            py,
            PySe3Transform {
                inner: fit.transform,
            },
        )?,
    )?;
    out.set_item("correspondences", fit.correspondences)?;
    out.set_item("inliers", fit.inliers)?;
    out.set_item("inlier_share", fit.report.inlier_share)?;
    out.set_item("rms", fit.rms)?;
    out.set_item("normalised_rms", fit.report.normalised_rms)?;
    let warnings: Vec<String> = fit.report.warnings.iter().map(|w| w.to_string()).collect();
    out.set_item("warnings", warnings)?;
    let per_target = PyList::empty(py);
    for t in &fit.report.targets {
        let d = PyDict::new(py);
        d.set_item("correspondences", t.correspondences)?;
        d.set_item("pairs_used", t.pairs_used)?;
        d.set_item("pairs_of_different_size", t.pairs_of_different_size)?;
        d.set_item("residual_ratio", t.residual_ratio)?;
        d.set_item("triangulated_share", t.triangulated_share)?;
        d.set_item(
            "none_reason",
            (t.correspondences == 0).then(|| t.none_reason()),
        )?;
        d.set_item("source_tracks", carried_dict(py, &t.source_tracks)?)?;
        d.set_item("target_tracks", carried_dict(py, &t.target_tracks)?)?;
        per_target.append(d)?;
    }
    out.set_item("targets", per_target)?;
    Ok(out)
}

// ── Registration ──────────────────────────────────────────────────────────

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(align_by_points, m)?)?;
    Ok(())
}
