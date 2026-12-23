// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for Track View's *Grown Plane Normal*
//! (`grown_plane_normal`), and the report every normal step's binding gives.
//!
//! The binding takes a track-stage track and gives back the turned track and a
//! report, as every other step does, and refuses with the core's sentence.

use std::sync::Arc;

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use sfmtool_core::bench::{
    grown_plane_normal as core_grown_plane_normal, GrownPlaneAttempt, GrownPlaneGridRound,
    GrownPlaneNormalOptions, GrownPlaneOutcome, GrownPlanePair, GrownPlanePick, GrownPlaneRefusal,
    GrownPlaneSequence, GrownPlaneTiltStart, GrownPlaneTryOutcome, GrownPlaneView, NormalEstimate,
    NormalReport,
};
use sfmtool_core::camera::sampler::RegionPool;

use super::{evaluate_report_dict, fit_options, tilt_report_dict, views_of, PyEditableTrack};
use crate::helpers::kernel_err;
use crate::helpers::value_err;
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};
use crate::reconstruction::edited::PyEditedReconstruction;

/// The word for how the grown-plane step ended.
fn grown_outcome_name(outcome: GrownPlaneOutcome) -> &'static str {
    match outcome {
        GrownPlaneOutcome::Turned => "turned",
        GrownPlaneOutcome::NoneJoined => "none_joined",
        GrownPlaneOutcome::WeakTurn => "weak_turn",
    }
}

/// The word for which plane a grown-plane growth started from.
fn tilt_start_name(from: GrownPlaneTiltStart) -> &'static str {
    match from {
        GrownPlaneTiltStart::Starting => "starting",
        GrownPlaneTiltStart::Combined => "combined",
    }
}

/// The word for why a grown-plane growth did not join.
fn refusal_name(refusal: GrownPlaneRefusal) -> &'static str {
    match refusal {
        GrownPlaneRefusal::UnderFloor => "under_floor",
        GrownPlaneRefusal::TooFar => "too_far",
        GrownPlaneRefusal::HeldUnderFloor => "held_under_floor",
        GrownPlaneRefusal::ViewLeftOut => "view_left_out",
        GrownPlaneRefusal::StoppedEarly => "stopped_early",
        GrownPlaneRefusal::NoKeypoint => "no_keypoint",
    }
}

/// The word for what became of one try of a view.
fn try_outcome_name(outcome: GrownPlaneTryOutcome) -> &'static str {
    match outcome {
        GrownPlaneTryOutcome::Matched => "matched",
        GrownPlaneTryOutcome::LeftOut => "left_out",
    }
}

/// A fixed-length vector as a float64 array, `None` staying `None`.
pub(super) fn maybe_vector<'py, const N: usize>(
    py: Python<'py>,
    value: Option<[f64; N]>,
) -> Option<Bound<'py, PyArray1<f64>>> {
    value.map(|v| PyArray1::from_vec(py, v.to_vec()))
}

/// The dict form of one growth of one view, or of a pick and its partner
/// grown jointly.
fn attempt_dict<'py>(py: Python<'py>, attempt: &GrownPlaneAttempt) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("tilt_start", tilt_start_name(attempt.tilt_start))?;
    d.set_item("stage_zncc", attempt.stage_zncc.clone())?;
    d.set_item("shift", PyArray1::from_vec(py, attempt.shift.to_vec()))?;
    d.set_item("normal", PyArray1::from_vec(py, attempt.normal.to_vec()))?;
    d.set_item("grid_zncc", attempt.grid_zncc)?;
    d.set_item("sigma_deg", attempt.sigma_deg)?;
    d.set_item("refusal", attempt.refusal.map(refusal_name))?;
    d.set_item(
        "stage_turn_deg",
        PyArray1::from_vec(py, attempt.stage_turn_deg.clone()),
    )?;
    d.set_item("grid_rounds", grid_rounds_list(py, &attempt.grid_rounds)?)?;
    d.set_item("partner_shift", maybe_vector(py, attempt.partner_shift))?;
    d.set_item("view_zncc", maybe_vector(py, attempt.view_zncc))?;
    d.set_item("view_distance", maybe_vector(py, attempt.view_distance))?;
    Ok(d)
}

/// The list form of a growth's or a pair's whole-grid rounds, one dict per
/// round with `cap_deg`, `turn_deg` and `zncc`.
fn grid_rounds_list<'py>(
    py: Python<'py>,
    rounds: &[GrownPlaneGridRound],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for round in rounds {
        let d = PyDict::new(py);
        d.set_item("cap_deg", round.cap_deg)?;
        d.set_item("turn_deg", round.turn_deg)?;
        d.set_item("zncc", round.zncc)?;
        list.append(d)?;
    }
    Ok(list)
}

/// The dict form of what the grown-plane step made of one observation,
/// `kind` naming which.
fn grown_view_dict<'py>(py: Python<'py>, view: &GrownPlaneView) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match view {
        GrownPlaneView::Reference => d.set_item("kind", "reference")?,
        GrownPlaneView::Joined {
            shift,
            grid_zncc,
            distance,
            held_zncc,
        } => {
            d.set_item("kind", "joined")?;
            d.set_item("shift", PyArray1::from_vec(py, shift.to_vec()))?;
            d.set_item("grid_zncc", *grid_zncc)?;
            d.set_item("distance", *distance)?;
            d.set_item("held_zncc", *held_zncc)?;
        }
        GrownPlaneView::ShiftOnly { shift, grid_zncc } => {
            d.set_item("kind", "shift_only")?;
            d.set_item("shift", PyArray1::from_vec(py, shift.to_vec()))?;
            d.set_item("grid_zncc", *grid_zncc)?;
        }
        GrownPlaneView::LeftOut {
            reason,
            distance,
            held_zncc,
        } => {
            d.set_item("kind", "left_out")?;
            d.set_item("reason", refusal_name(*reason))?;
            d.set_item("distance", *distance)?;
            d.set_item("held_zncc", *held_zncc)?;
        }
        GrownPlaneView::NotAttempted => d.set_item("kind", "not_attempted")?,
    }
    Ok(d)
}

/// The dict form of one pair of views matched against each other.
fn pair_dict<'py>(py: Python<'py>, pair: &GrownPlanePair) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("observations", pair.observations.to_vec())?;
    d.set_item("images", pair.images.to_vec())?;
    d.set_item("angle_deg", pair.angle_deg)?;
    d.set_item("normal", PyArray1::from_vec(py, pair.normal.to_vec()))?;
    d.set_item(
        "relative_shift",
        PyArray1::from_vec(py, pair.relative_shift.to_vec()),
    )?;
    d.set_item("zncc", pair.zncc)?;
    d.set_item("sigma_deg", pair.sigma_deg)?;
    d.set_item("distance", pair.distance)?;
    d.set_item("kept", pair.refusal.is_none())?;
    d.set_item("refusal", pair.refusal.map(refusal_name))?;
    d.set_item("grid_rounds", grid_rounds_list(py, &pair.grid_rounds)?)?;
    Ok(d)
}

/// The dict form of one pick of the selection.
fn pick_dict<'py>(py: Python<'py>, pick: &GrownPlanePick) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("observation", pick.observation)?;
    d.set_item("image", pick.image)?;
    d.set_item("angle_deg", pick.angle_deg)?;
    d.set_item(
        "offset_direction",
        PyArray1::from_vec(py, pick.offset_direction.to_vec()),
    )?;
    d.set_item("scale_px", pick.scale_px)?;
    d.set_item("predicted_weak", pick.predicted_weak)?;
    d.set_item("matched", pick.matched)?;
    d.set_item("rung", pick.rung)?;
    d.set_item("partner", pick.partner)?;
    d.set_item("sigma_after_deg", pick.sigma_after_deg)?;
    Ok(d)
}

/// The dict form of the grown-plane step's sequence of views.
pub(super) fn sequence_dict<'py>(
    py: Python<'py>,
    sequence: &GrownPlaneSequence,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", "grown_plane")?;
    d.set_item("reference", sequence.reference)?;
    d.set_item("working_resolution", sequence.working_resolution)?;
    d.set_item("window_half_widths", sequence.window_half_widths.clone())?;
    let views = PyList::empty(py);
    for view in &sequence.views {
        views.append(grown_view_dict(py, view)?)?;
    }
    d.set_item("views", views)?;
    let trace = PyList::empty(py);
    for entry in &sequence.trace {
        let t = PyDict::new(py);
        t.set_item("observation", entry.observation)?;
        t.set_item("image", entry.image)?;
        t.set_item("angle_deg", entry.angle_deg)?;
        let partner = match &entry.partner {
            Some(p) => {
                let q = PyDict::new(py);
                q.set_item("observation", p.observation)?;
                q.set_item("image", p.image)?;
                q.set_item("angle_deg", p.angle_deg)?;
                Some(q)
            }
            None => None,
        };
        t.set_item("partner", partner)?;
        let attempts = PyList::empty(py);
        for attempt in &entry.attempts {
            attempts.append(attempt_dict(py, attempt)?)?;
        }
        t.set_item("attempts", attempts)?;
        t.set_item("outcome", try_outcome_name(entry.outcome))?;
        t.set_item("combined_normal", maybe_vector(py, entry.combined_normal))?;
        t.set_item("combined_sigma_deg", entry.combined_sigma_deg)?;
        trace.append(t)?;
    }
    d.set_item("trace", trace)?;
    let picks = PyList::empty(py);
    for pick in &sequence.picks {
        picks.append(pick_dict(py, pick)?)?;
    }
    d.set_item("picks", picks)?;
    let pairs = PyList::empty(py);
    for pair in &sequence.pairs {
        pairs.append(pair_dict(py, pair)?)?;
    }
    d.set_item("pairs", pairs)?;
    d.set_item("outcome", grown_outcome_name(sequence.outcome))?;
    d.set_item("normal", maybe_vector(py, sequence.normal))?;
    d.set_item("turn_deg", sequence.turn_deg)?;
    d.set_item("turn_sigma_ratio", sequence.turn_sigma_ratio())?;
    d.set_item("agreement", sequence.agreement())?;
    let precision = match &sequence.precision {
        Some(p) => {
            let q = PyDict::new(py);
            q.set_item("sigma_weak_deg", p.sigma_weak_deg)?;
            q.set_item("sigma_strong_deg", p.sigma_strong_deg)?;
            q.set_item("discounted_sigma_weak_deg", p.discounted_sigma_weak_deg)?;
            q.set_item("discounted_sigma_strong_deg", p.discounted_sigma_strong_deg)?;
            q.set_item("low_confidence", p.low_confidence)?;
            Some(q)
        }
        None => None,
    };
    d.set_item("precision", precision)?;
    d.set_item("turned", sequence.turned())?;
    d.set_item("joined", sequence.joined())?;
    d.set_item("left_out", sequence.left_out())?;
    d.set_item("shift_only", sequence.shift_only())?;
    d.set_item("matched", sequence.matched())?;
    d.set_item("pairs_kept", sequence.pairs_kept())?;
    Ok(d)
}

/// The dict form of where a normal came from, `kind` naming which estimate.
fn estimate_dict<'py>(py: Python<'py>, estimate: &NormalEstimate) -> PyResult<Bound<'py, PyDict>> {
    let d = match estimate {
        NormalEstimate::GrownPlane(sequence) => sequence_dict(py, sequence)?,
        NormalEstimate::PairwiseFlow(rounds) => {
            super::pairwise_flow_normal::rounds_dict(py, rounds)?
        }
        NormalEstimate::MaskedPlane(fit) => super::masked_plane_normal::fit_dict(py, fit)?,
    };
    Ok(d)
}

/// The dict form of one normal step's report.
pub(super) fn normal_report_dict<'py>(
    py: Python<'py>,
    report: &NormalReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let n = report.tilt.normal;
    d.set_item("normal", PyArray1::from_vec(py, vec![n.x, n.y, n.z]))?;
    d.set_item("estimate", estimate_dict(py, &report.estimate)?)?;
    d.set_item("tilt", tilt_report_dict(py, &report.tilt)?)?;
    d.set_item("evaluate", evaluate_report_dict(py, &report.evaluate)?)?;
    d.set_item("surface_discarded", report.surface_discarded)?;
    d.set_item("text", report.to_string())?;
    Ok(d)
}

/// Turn a track-stage `track`'s patch to the one plane its ``in`` views agree
/// on, fitted directly to the photographs.
///
/// The step grows a selection of views against the reference view, fitting a
/// tilt of the patch's plane and an image shift to the photographs on growing
/// windows, combines their planes and those of the widest pairs of views by a
/// robust information-weighted mean, and turns the patch about its centre to
/// the result. It trusts the keypoints it is given: a view whose keypoint is
/// off by more than the growth recovers is left out, so a caller whose
/// keypoints may be off runs :func:`fit` first. It moves no keypoint and not
/// the centre; a caller who wants the keypoints relocalized against the
/// turned patch runs :func:`fit` afterwards. When no view joined, or the turn
/// is a large one on weak evidence, the track is given back as it was, read
/// again. See ``specs/core/bench/grown-plane-normal.md`` for the algorithm,
/// and its § "Parameters" for each setting in full.
///
/// Args:
///     track: The track-stage track whose patch is turned.
///     edited: The reconstruction the track belongs to.
///     images: The photographs, as :func:`fit` takes them.
///     resolution: The patch resolution ``R`` the step works at where the
///         reconstruction stores no patch bitmaps (default 24, 2 to 1024); one
///         that stores them is worked at theirs.
///     working_resolution: The side of the working grid in samples, at most
///         512. ``None`` (the default) follows the reference view's
///         footprint of the patch, about one sample per photograph pixel,
///         clamped to ``R`` to ``2R``.
///     spot_window: The side of the first window, centred on the working
///         grid's centre, in samples (default 7, 1 to 512).
///     window_fractions: The later windows' half-widths as fractions of the
///         grid's side (default ``[1/8, 1/5, 1/3, 1/2]``, ``1/2`` covering
///         the whole grid).
///     zncc_tolerance: The ZNCC difference noise can produce, which turns
///         information into a covariance (default 0.01).
///     max_agreement_distance: The largest Mahalanobis distance of an
///         estimate's plane from the combined plane (default 3.0).
///     min_held_zncc: The robust grid score a growth, a view at the combined
///         plane, a pair and a shift-only view at the final plane need
///         (default 0.5).
///     low_confidence_sigma_deg: The weakest-direction ``σ``, each pair's
///         information halved, above which the plane is reported as low
///         confidence (default 3.67).
///     weak_turn_deg: The smallest turn from the starting normal, degrees,
///         that can be a large turn on weak evidence (default 70.0).
///     min_turn_sigma_ratio: The ratio to the weakest-direction ``σ`` that a
///         turn of at least ``weak_turn_deg`` needs to be made (default 3.0).
///     max_pairs: The most pairs of kept views matched against each other
///         (default 3).
///     target_sigma_deg: The selection stops once the combined weakest ``σ``
///         is at most this, degrees (default 2.75).
///     max_selected_views: The selection stops once this many views have
///         reached ``min_held_zncc``, a joint growth counting two (default 6).
///     first_rung_deg: The first pick is the view nearest this angle from the
///         reference, degrees (default 15.0), within the range the next two
///         set.
///     first_rung_min_deg: The narrowest angle of the first rung (default
///         10.0).
///     first_rung_max_deg: The widest angle of the first rung (default 20.0).
///     rung_ratio: Each later rung aims at this times the widest angle kept
///         (default 1.6).
///     min_coverage: The share of a ZNCC's samples that must land on the
///         photograph (default 0.6).
///     max_iterations: The most Levenberg-Marquardt iterations per stage
///         (default 20).
///     initial_damping: The damping each fit starts from (default 1e-3).
///     min_improvement: A stage stops once a kept step raises its score by
///         less (default 1e-6).
///     turned_support: Lay the working grid again on the square turned to the
///         plane reached, at every fitted window stage and whole-grid round
///         (default ``True``); ``False`` lays one grid on the starting
///         square, with no cap and one whole-grid round, and reads none of
///         the next three.
///     stage_turn_cap_deg: The most a window stage, and the first whole-grid
///         round, may turn the plane, degrees (default 12.0, above 0 and
///         under 90, or infinite for no cap).
///     min_stage_turn_cap_deg: The whole-grid rounds, whose cap halves when
///         a round turns back against the one before, stop once the cap
///         would fall under this, degrees, or after a round that turned less
///         than half of it (default 0.5, at most ``stage_turn_cap_deg``).
///     max_grid_rounds: The most whole-grid rounds (default 16).
///     max_seed_offset_px: :func:`fit`'s, for the reading the step ends with.
///     max_cache_bytes: :func:`fit`'s, for the reading the step ends with.
///     sigma_px: :func:`fit`'s, for the reading the step ends with.
///     depth_likelihood_ratio_threshold: :func:`fit`'s, for the reading the
///         step ends with.
///     progress: A :class:`sfmtool.progress.Progress` for the step's phases
///         and to cancel it, as the paragraph below says.
///
/// Every default is the Rust step's, and a setting outside what the step
/// takes is refused before the photographs are decoded.
///
/// Returns ``(EditableTrack, report)``. Every normal step's report carries
/// ``normal`` (the one the patch now shows), ``estimate`` (a dict whose
/// ``kind`` names where the normal came from), ``tilt`` (the turn, as
/// :func:`tilt_patch` reports it), ``evaluate`` (the reading the step ended
/// with, as :func:`evaluate` reports it), ``surface_discarded`` (the track
/// carried a measured patch surface and the step, which measures none, left
/// the patch its flat square, the surface unmeasured; always ``False`` for
/// :func:`masked_plane_normal`) and ``text`` (the sentence the viewer
/// shows). Here ``estimate`` has ``kind`` ``"grown_plane"``
/// and carries ``reference`` (the reference observation, or
/// ``None`` when none was found and nothing was tried),
/// ``working_resolution`` (``0`` with no reference), ``window_half_widths``
/// (the stages' windows, grid px), ``outcome`` (``"turned"``,
/// ``"none_joined"`` when no view joined, or ``"weak_turn"`` when the plane
/// found was a large turn on weak evidence and the start was kept),
/// ``normal`` (the final plane's outward normal, reported under
/// ``"weak_turn"`` too, or ``None`` when no view joined), ``turn_deg`` (the
/// turn from the start to that plane, the report's ``tilt`` degrees it gives
/// or would have given, or ``None``), ``turn_sigma_ratio`` (``turn_deg``
/// over ``sigma_weak_deg``, 0 where that is not finite, or ``None``),
/// ``agreement`` (the mean ``grid_zncc`` at the final plane of the views
/// ``"joined"`` and ``"shift_only"``, a view with no score left out; ``None``
/// when none has a score), ``precision`` (``None`` when no
/// view joined, else ``sigma_weak_deg`` and ``sigma_strong_deg`` from every
/// kept estimate's information summed, ``discounted_sigma_weak_deg`` and
/// ``discounted_sigma_strong_deg`` with each kept pair's halved, and
/// ``low_confidence``), ``turned``, ``joined``, ``left_out``, ``shift_only``,
/// ``matched`` (views grown against the reference), ``pairs_kept``,
/// ``views``, ``trace``, ``picks`` and ``pairs``.
///
/// ``views`` has one dict per observation, ``kind`` naming what the step made
/// of it: ``"reference"``;
/// ``"joined"`` with ``distance`` and ``held_zncc`` (its
/// plane's distance from the final plane and its score there), ``shift``
/// (``(2,)``, image px, moved to the final plane) and
/// ``grid_zncc`` at the final plane; ``"shift_only"`` with ``shift`` and
/// ``grid_zncc`` at the final plane;
/// ``"left_out"`` with ``reason`` (``"under_floor"``, ``"stopped_early"``,
/// ``"too_far"``, ``"held_under_floor"`` or ``"no_keypoint"``), ``distance``
/// and ``held_zncc``; or
/// ``"not_attempted"``. ``trace`` has one dict per try in the order made:
/// ``observation``, ``image``, ``angle_deg`` (from the reference, seen from
/// the patch centre), ``partner`` (for a joint growth, a dict with the
/// partner's ``observation``, ``image`` and ``angle_deg``; ``None`` for a view
/// grown alone), ``outcome`` (``"matched"`` or ``"left_out"``),
/// ``combined_normal`` (the plane of the views picked so far, this one among
/// them, or ``None`` for a try that left the view out),
/// ``combined_sigma_deg`` (``None`` then) and ``attempts``, each
/// with ``stage_zncc`` (a list, one score per stage, ``None`` where a stage
/// read none,
/// ending at the window stage a growth stopped early at, the whole-grid
/// stage's the last round's), ``shift``,
/// ``normal`` (the growth's own plane), ``grid_zncc`` and ``sigma_deg`` (its
/// own weakest ``σ``), both ``None`` for a growth that stopped early;
/// ``grid_zncc`` is read on the grid laid at the growth's plane with
/// ``turned_support``, and can differ slightly from the last ``stage_zncc``,
/// ``refusal`` (``None`` when it was taken, else ``"under_floor"`` or
/// ``"stopped_early"``, or ``"too_far"`` for a joint growth one of whose
/// views' own planes is too far from the plane kept before it),
/// ``tilt_start`` (``"starting"`` or ``"combined"``, the plane its windows started from), ``stage_turn_deg``
/// (a float64 array, the degrees each fitted window stage turned the plane,
/// as far as the growth ran) and ``grid_rounds`` (a list with one dict per
/// whole-grid round, with ``cap_deg``, the cap it was fitted under, infinite
/// with no cap, ``turn_deg`` and ``zncc``; empty for a growth that stopped
/// early, one round without ``turned_support``), ``partner_shift`` (``(2,)``,
/// a joint growth's partner's shift, ``shift`` being the pick's; ``None``
/// for a view grown alone) and ``view_zncc`` (``(2,)``, each view's own
/// robust score at a joint growth's plane where its mean reached the floor,
/// else ``None``) and ``view_distance`` (``(2,)``, each view's own plane's
/// distance from the plane kept before a joint growth both of whose views
/// reached the floor, where one was kept, else ``None``); a joint growth's
/// scores are the means of its two views', and it is refused
/// ``"too_far"`` when either distance is over ``max_agreement_distance``.
/// ``picks`` has one dict per pick of
/// the selection: ``observation``, ``image``,
/// ``angle_deg``, ``offset_direction`` (``(2,)``, in the starting patch frame),
/// ``scale_px`` (``None`` where the anchor does not project),
/// ``predicted_weak`` (the smallest eigenvalue of the
/// information predicted with it added, ``None`` for a pick made by angle
/// alone, in the first rung), ``matched``, ``rung`` (the rung it was picked
/// for, from 0), ``partner`` (the observation of the other view of its joint
/// growth, or ``None``) and ``sigma_after_deg`` (``None`` when it was not
/// matched). A joint growth's two views are both in ``picks``.
/// ``pairs`` has one dict per pair: ``observations``, ``images``,
/// ``angle_deg`` (between the two views), ``normal``, ``relative_shift``,
/// ``zncc``, ``sigma_deg``, ``distance``, ``kept``, ``refusal`` (a
/// ``reason`` word or ``"view_left_out"``) and ``grid_rounds``, as an
/// attempt's.
///
/// ``progress``, a :class:`sfmtool.progress.Progress`, receives the step's
/// phases, ``grown plane normal`` at the top, and the detail phases inside
/// it when detail is on (``Progress(detailed=True)``), which
/// ``progress.collected().phases()`` reads after the call; the result is the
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
    working_resolution = None,
    spot_window = None,
    window_fractions = None,
    zncc_tolerance = None,
    max_agreement_distance = None,
    min_held_zncc = None,
    low_confidence_sigma_deg = None,
    weak_turn_deg = None,
    min_turn_sigma_ratio = None,
    max_pairs = None,
    target_sigma_deg = None,
    max_selected_views = None,
    first_rung_deg = None,
    first_rung_min_deg = None,
    first_rung_max_deg = None,
    rung_ratio = None,
    min_coverage = None,
    max_iterations = None,
    initial_damping = None,
    min_improvement = None,
    turned_support = None,
    stage_turn_cap_deg = None,
    min_stage_turn_cap_deg = None,
    max_grid_rounds = None,
    max_seed_offset_px = None,
    max_cache_bytes = None,
    sigma_px = None,
    depth_likelihood_ratio_threshold = None,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
fn grown_plane_normal(
    py: Python<'_>,
    track: &PyEditableTrack,
    edited: &PyEditedReconstruction,
    images: &Bound<'_, PyAny>,
    resolution: Option<u32>,
    working_resolution: Option<u32>,
    spot_window: Option<u32>,
    window_fractions: Option<Vec<f64>>,
    zncc_tolerance: Option<f64>,
    max_agreement_distance: Option<f64>,
    min_held_zncc: Option<f64>,
    low_confidence_sigma_deg: Option<f64>,
    weak_turn_deg: Option<f64>,
    min_turn_sigma_ratio: Option<f64>,
    max_pairs: Option<usize>,
    target_sigma_deg: Option<f64>,
    max_selected_views: Option<usize>,
    first_rung_deg: Option<f64>,
    first_rung_min_deg: Option<f64>,
    first_rung_max_deg: Option<f64>,
    rung_ratio: Option<f64>,
    min_coverage: Option<f64>,
    max_iterations: Option<u32>,
    initial_damping: Option<f64>,
    min_improvement: Option<f64>,
    turned_support: Option<bool>,
    stage_turn_cap_deg: Option<f64>,
    min_stage_turn_cap_deg: Option<f64>,
    max_grid_rounds: Option<u32>,
    max_seed_offset_px: Option<f64>,
    max_cache_bytes: Option<usize>,
    sigma_px: Option<f64>,
    depth_likelihood_ratio_threshold: Option<f64>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(PyEditableTrack, Py<PyDict>)> {
    let options = GrownPlaneKeywords {
        resolution,
        working_resolution,
        spot_window,
        window_fractions,
        zncc_tolerance,
        max_agreement_distance,
        min_held_zncc,
        low_confidence_sigma_deg,
        weak_turn_deg,
        min_turn_sigma_ratio,
        max_pairs,
        target_sigma_deg,
        max_selected_views,
        first_rung_deg,
        first_rung_min_deg,
        first_rung_max_deg,
        rung_ratio,
        min_coverage,
        max_iterations,
        initial_damping,
        min_improvement,
        turned_support,
        stage_turn_cap_deg,
        min_stage_turn_cap_deg,
        max_grid_rounds,
        max_seed_offset_px,
        max_cache_bytes,
        sigma_px,
        depth_likelihood_ratio_threshold,
    }
    .options();
    // Refuse the settings before the photographs are decoded.
    options.check().map_err(value_err)?;
    let posed = PosedViews::from_reconstruction(&edited.inner.base);
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    let (track, edited) = (&track.inner, &edited.inner);
    // The step reports its phases from the calling thread.
    let (next, report) = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_grown_plane_normal(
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

/// The grown plane normal's keyword arguments, each `None` where the caller
/// left it out, as [`grown_plane_normal`] takes them.
pub(super) struct GrownPlaneKeywords {
    pub(super) resolution: Option<u32>,
    pub(super) working_resolution: Option<u32>,
    pub(super) spot_window: Option<u32>,
    pub(super) window_fractions: Option<Vec<f64>>,
    pub(super) zncc_tolerance: Option<f64>,
    pub(super) max_agreement_distance: Option<f64>,
    pub(super) min_held_zncc: Option<f64>,
    pub(super) low_confidence_sigma_deg: Option<f64>,
    pub(super) weak_turn_deg: Option<f64>,
    pub(super) min_turn_sigma_ratio: Option<f64>,
    pub(super) max_pairs: Option<usize>,
    pub(super) target_sigma_deg: Option<f64>,
    pub(super) max_selected_views: Option<usize>,
    pub(super) first_rung_deg: Option<f64>,
    pub(super) first_rung_min_deg: Option<f64>,
    pub(super) first_rung_max_deg: Option<f64>,
    pub(super) rung_ratio: Option<f64>,
    pub(super) min_coverage: Option<f64>,
    pub(super) max_iterations: Option<u32>,
    pub(super) initial_damping: Option<f64>,
    pub(super) min_improvement: Option<f64>,
    pub(super) turned_support: Option<bool>,
    pub(super) stage_turn_cap_deg: Option<f64>,
    pub(super) min_stage_turn_cap_deg: Option<f64>,
    pub(super) max_grid_rounds: Option<u32>,
    pub(super) max_seed_offset_px: Option<f64>,
    pub(super) max_cache_bytes: Option<usize>,
    pub(super) sigma_px: Option<f64>,
    pub(super) depth_likelihood_ratio_threshold: Option<f64>,
}

impl GrownPlaneKeywords {
    /// The step's options: each keyword given, and the Rust default for each
    /// one left out.
    pub(super) fn options(self) -> GrownPlaneNormalOptions {
        let defaults = GrownPlaneNormalOptions::default();
        GrownPlaneNormalOptions {
            working_resolution: self.working_resolution,
            spot_window: self.spot_window.unwrap_or(defaults.spot_window),
            window_fractions: self
                .window_fractions
                .unwrap_or_else(|| defaults.window_fractions.clone()),
            zncc_tolerance: self.zncc_tolerance.unwrap_or(defaults.zncc_tolerance),
            max_agreement_distance: self
                .max_agreement_distance
                .unwrap_or(defaults.max_agreement_distance),
            min_held_zncc: self.min_held_zncc.unwrap_or(defaults.min_held_zncc),
            low_confidence_sigma_deg: self
                .low_confidence_sigma_deg
                .unwrap_or(defaults.low_confidence_sigma_deg),
            weak_turn_deg: self.weak_turn_deg.unwrap_or(defaults.weak_turn_deg),
            min_turn_sigma_ratio: self
                .min_turn_sigma_ratio
                .unwrap_or(defaults.min_turn_sigma_ratio),
            max_pairs: self.max_pairs.unwrap_or(defaults.max_pairs),
            target_sigma_deg: self.target_sigma_deg.unwrap_or(defaults.target_sigma_deg),
            max_selected_views: self
                .max_selected_views
                .unwrap_or(defaults.max_selected_views),
            first_rung_deg: self.first_rung_deg.unwrap_or(defaults.first_rung_deg),
            first_rung_min_deg: self
                .first_rung_min_deg
                .unwrap_or(defaults.first_rung_min_deg),
            first_rung_max_deg: self
                .first_rung_max_deg
                .unwrap_or(defaults.first_rung_max_deg),
            rung_ratio: self.rung_ratio.unwrap_or(defaults.rung_ratio),
            min_coverage: self.min_coverage.unwrap_or(defaults.min_coverage),
            max_iterations: self.max_iterations.unwrap_or(defaults.max_iterations),
            initial_damping: self.initial_damping.unwrap_or(defaults.initial_damping),
            min_improvement: self.min_improvement.unwrap_or(defaults.min_improvement),
            turned_support: self.turned_support.unwrap_or(defaults.turned_support),
            stage_turn_cap_deg: self
                .stage_turn_cap_deg
                .unwrap_or(defaults.stage_turn_cap_deg),
            min_stage_turn_cap_deg: self
                .min_stage_turn_cap_deg
                .unwrap_or(defaults.min_stage_turn_cap_deg),
            max_grid_rounds: self.max_grid_rounds.unwrap_or(defaults.max_grid_rounds),
            fit: {
                let fit = fit_options(
                    self.max_seed_offset_px,
                    self.max_cache_bytes,
                    self.sigma_px,
                    self.depth_likelihood_ratio_threshold,
                );
                match self.resolution {
                    Some(resolution) => fit.at_resolution(resolution),
                    None => fit,
                }
            },
        }
    }
}

/// Register the grown plane normal on the `sfmtool.bench` submodule.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grown_plane_normal, m)?)?;
    Ok(())
}
