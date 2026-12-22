// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for refining the normal of every finite point of a
//! reconstruction, or of a list of points: one of the normal ops of
//! `sfmtool-ops` and *Commit* of each point, written back as one new value;
//! and what `sfm xform --refine-normals` reads the op's settings and prints
//! its help from.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use sfmtool_core::bench::{
    refine_normals_by, MaskedPlaneSurface, NormalError, NormalLeftUnchanged, NormalTurned,
    RefineNormalsOutcome, RefineNormalsReport, TrackNormal,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_ops::{check_normal_for_run, registry, OpError, TrackNormalFamily};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{OpChoice, OpFamily, ParamField, ParamPath, ParamsError, ValueField};

use super::views_of;
use crate::helpers::{kernel_err, py_to_json, serde_to_py, value_err};
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};
use crate::PySfmrReconstruction;

/// The normal step `value` chooses, `{"op": id, "params": {...}}`, with its
/// settings checked by their schema and then together by the step itself, for a
/// run over many points. An
/// error names the choice's own keys under `at` and a setting under
/// `params_at`.
fn configured_step(
    value: &Value,
    at: &ParamPath,
    params_at: &ParamPath,
) -> Result<(OpChoice<TrackNormalFamily>, Box<dyn TrackNormal>), OpError> {
    let choice = OpChoice::<TrackNormalFamily>::from_field_value(value, at)?;
    let member = registry::track_normal_member(choice.op())
        .expect("an op choice names a member of its family");
    let step = member
        .build(choice.given())
        .map_err(|e| e.under(params_at))?;
    check_normal_for_run(&*step).map_err(|e| match e {
        OpError::Params(e) => OpError::Params(e.under(params_at)),
        e => e,
    })?;
    Ok((choice, step))
}

/// The refusal of a step's settings, without [`OpError`]'s "bad params:".
fn refusal(e: OpError) -> PyErr {
    match e {
        OpError::Params(e) => value_err(e),
        e => value_err(e),
    }
}

/// Turn the patch of every finite point of `recon`, or of every finite point
/// of ``point_indexes``, to the normal the step ``normal`` finds, the
/// masked-plane normal by default, and give back a new reconstruction that
/// holds the answers.
///
/// ``normal`` names the step by its op id, ``"grown_plane_normal"``, or with
/// its settings as ``{"op": "grown_plane_normal", "params": {"weak_turn_deg":
/// 20.0, "fit": {"localize": {"resolution": 32}}}}``. ``NORMAL_OPS`` lists the
/// ids, one per step function of this module: ``masked_plane_normal``,
/// ``grown_plane_normal``, ``pairwise_flow_normal``, ``grid_plane_normal`` and
/// ``finite_difference_normal``. A setting left out, or ``params`` left out,
/// is the step's default, and ``None`` (the default) is
/// ``"masked_plane_normal"``. ``normal_op_help()`` says what each op is good
/// for, and ``normal_op_help(op)`` gives an op's settings, with their types,
/// defaults, units and ranges.
///
/// For each point this does what the step's function (:func:`masked_plane_normal`
/// or another) and :func:`commit` do to a track put on the
/// bench from that point with every observation ``in`` and pinned: the
/// step finds a normal from the photographs the point is seen in, the patch
/// is turned about its centre to face along it, its bitmap is rendered again
/// and each observation's readings are taken again. The point's centre does
/// not move and no keypoint moves. No index moves: the value returned has the
/// input's points at the input's indexes, and each track keeps its images.
/// `recon` itself is not changed. A caller holding an
/// :class:`~sfmtool.reconstruction.EditedReconstruction` folds it first with
/// its ``materialize``.
///
/// In a reconstruction that holds patch surfaces (``patch_surface_status`` is
/// not ``None``), ``"masked_plane_normal"`` also measures the patch surface of each
/// point it turns: the point is turned to the normal of that surface at its
/// centre where the surface's slope there is significant against its noise,
/// and otherwise keeps the masked-plane normal with that slope taken out of
/// the surface, and holds it as a measured patch surface (``patch_surface_status``
/// 1, with its ``patch_height_codes_y_x`` and its observations'
/// ``patch_visibility_y_x_bits``), its bitmap and readings following the
/// surface, or is left unmeasured with the default rows where it measured
/// none. In one that holds none, it measures none and adds none. The other
/// steps measure none, so a measured point they answer for, turned or with
/// its normal left unchanged, is written unmeasured with the default rows,
/// its patch the flat square of its frame, and its bitmap and readings are
/// rendered and read again on that square; an unmeasured point stays
/// unmeasured.
///
/// A point at infinity is skipped. Held and ranged points are refined and keep
/// their constraint. A point the step leaves unchanged or refuses, or renders
/// no bitmap for in a value that stores one per point, but for a measured
/// surface discarded as above, keeps every column it
/// had. ``point_indexes`` lists the points to refine (``None``, the default,
/// refines every finite point); a point not listed keeps every column it had,
/// and a point listed twice is refined once.
///
/// ``images`` is one decoded image per image of `recon`, or a prebuilt
/// :class:`ImagePyramidSet`, as :func:`fit` takes them.
/// ``masked_plane_normal`` runs each point with no per-cell state. Its
/// setting ``colour_reading``, off by default, reads a point by colour where
/// the reconstruction's colour test judges every view the masked-plane normal
/// reads of it, and leaves out of its fit a view the test flags over the
/// limit (:func:`masked_plane_normal`). The pairwise-flow normal costs seconds
/// of one thread per point, the masked-plane normal a few tenths of a
/// second, against tens of milliseconds for the grown plane. ``progress``, a
/// :class:`sfmtool.progress.Progress`, receives the phases ``refine normals``
/// and ``write back``, a count of ``points`` in the first that climbs, never
/// backwards, toward the number of points asked for (those listed, each
/// counted once, or every point, those at infinity included), and an info
/// message with the run's totals; cancelling it stops the run. The points are
/// refined in parallel with the GIL released, while the calling thread takes
/// the GIL every 50 ms to run Python's signal handlers and deliver the events;
/// a handler that raises (``KeyboardInterrupt`` for Ctrl+C), or an
/// ``on_event`` that raises, stops the run, and its exception is raised.
///
/// ``colour_test`` says how the visibility bits of the surfaces the run
/// measured were decided: ``"applied"`` where the reconstruction's colour
/// test decided the bits of each view of a calibrated image,
/// ``"not_available"`` where no colour test can be read from the
/// reconstruction (its colour model calibrates no image, it has no inline
/// keypoints, or its patch frames or colour records cannot be read) and every
/// view's bits are by its cell shift, and ``None`` for a run that measures no
/// surface (another step, or a reconstruction that holds no patch surface).
///
/// Returns ``(SfmrReconstruction, report)``. The report carries
/// ``colour_test`` and the counts
/// ``read`` (every point but those at infinity and those not asked for),
/// ``turned``, ``unchanged`` (turned points whose record agreed with the
/// stored one, so they were not rewritten), ``low_confidence`` (points the
/// grown plane turned whose plane was found with low confidence),
/// ``single_pair`` (points the pairwise-flow normal turned on its one pair),
/// ``none_joined`` and ``weak_turn`` (points whose normal the grown plane left
/// unchanged, because no view joined or because the turn was a large one on
/// weak evidence), ``undetermined`` and ``unstable`` (points whose normal the
/// pairwise-flow normal left unchanged), ``grown_plane_only`` (points the
/// masked-plane normal turned whose masked fit took no step, so the answer
/// is its Grown Plane stage's), ``no_masked_fit`` (points whose normal the
/// masked-plane normal left unchanged: its Grown Plane stage turned nothing
/// and its masked fit stopped before its first step), ``measured_surfaces``
/// (points the masked-plane normal turned and gave a measured patch surface;
/// ``0`` in a reconstruction that holds no patch surface),
/// ``discarded_surfaces`` (measured points another step than the masked-plane
/// normal answered for, turned or left unchanged, and wrote unmeasured, on
/// the flat square of their frame), ``kept`` (points the
/// step refused or rendered no bitmap for), ``at_infinity`` and
/// ``not_asked``;
/// ``median_turn_deg`` (over the turned points; ``None`` where none was
/// turned); ``mean_agreement`` (over the points the grown plane turned with
/// an agreement; ``None`` where there are none); and ``points``, a list with
/// one dict per point in index order. Each has ``index`` and ``outcome``:
/// ``"turned"``, ``"none_joined"``, ``"weak_turn"``, ``"undetermined"``,
/// ``"unstable"``, ``"no_masked_fit"``, ``"not_refined"``, ``"no_bitmap"``, ``"at_infinity"`` or
/// ``"not_asked"``, and ``surface_discarded`` (whether the run discarded the
/// point's measured patch surface). A turned point adds ``turn_deg`` and
/// ``unchanged``, and
/// from the grown plane ``joined`` (the views that joined the plane),
/// ``low_confidence`` and ``agreement`` (the mean ``grid_zncc`` at the plane
/// of the views that joined it or had their shift fitted at it, ``None`` when
/// none has a score), from the pairwise-flow normal ``single_pair``,
/// ``chosen_radius`` (patch half-extents) and ``sigma_deg``, from the
/// grid-plane normal ``iterations``, ``score_after`` and
/// ``normal_precision_deg``, from the finite-difference normal ``both_axes``
/// (whether the pieces gave a line along each axis) and ``off_plane``, or from
/// the masked-plane normal ``grown_plane_turned``, ``masked_outcome`` (the
/// masked fit's ``outcome``, as :func:`masked_plane_normal` names it),
/// ``masked_rounds`` (the masked fit's rounds that stepped; with none the
/// answer is the Grown Plane stage's, while a fit that stepped and then
/// stopped with too few cells or no reference keeps where it stepped to),
/// ``member_cells``, ``sigma_deg`` (along the weakest direction),
/// ``read_by_colour`` (whether the masked fit read the point by colour, which
/// it does only with ``colour_reading=True``) and
/// ``surface``, in a reconstruction that holds patch surfaces, what it
/// measured of the patch surface: ``"measured"``, with ``included_texels``
/// beside it, or why it measured none, ``"no_cell_reading"`` (the masked fit
/// gave no cells to read), ``"no_centre_texel"``, ``"no_included_texel"`` or
/// ``"too_few_cells"`` (the masked fit ended with too few member cells). A
/// ``"weak_turn"`` point adds ``turn_deg`` and ``agreement``, the turn not
/// made and the agreement at the plane not turned to. A point the step
/// refused adds ``error``, the refusal's name (``"too_few_observations"``,
/// ...), and ``reason``, its sentence.
///
/// Raises ``ValueError`` with the reason when the run as a whole is refused: a
/// ``sift_files`` reconstruction, one with no patch frames or no posed image,
/// a ``normal`` that names no step or sets a setting the step does not have or
/// does not take, named by its path (``normal.params.fit.localize.resolution``),
/// or an index in ``point_indexes`` past the last point, and ``TypeError`` for
/// a value in ``normal`` that has no JSON form. Raises the exception a signal
/// handler or ``on_event`` raised while the run went, or ``InterruptedError``
/// where ``progress`` was cancelled.
#[pyfunction]
#[pyo3(signature = (recon, images, *, point_indexes = None, normal = None, progress = None))]
fn refine_normals(
    py: Python<'_>,
    recon: &PySfmrReconstruction,
    images: &Bound<'_, PyAny>,
    point_indexes: Option<Vec<u32>>,
    normal: Option<&Bound<'_, PyAny>>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(PySfmrReconstruction, Py<PyDict>)> {
    let normal = match normal {
        None => OpChoice::<TrackNormalFamily>::default().to_field_value(),
        Some(id) if id.is_instance_of::<PyString>() => json!({ "op": id.extract::<String>()? }),
        Some(choice) => py_to_json(choice, "normal")?,
    };
    // Refuse the settings before the photographs are decoded.
    let at = ParamPath::root().key("normal");
    let (_, step) = configured_step(&normal, &at, &at.key("params")).map_err(refusal)?;
    let posed = PosedViews::from_reconstruction(recon.inner());
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    // The points are refined on the rayon pool, whose workers cannot run
    // Python's signal handlers, so the run goes on a thread of its own while
    // the calling thread runs them every 50 ms.
    let recon = recon.inner();
    let result = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let pool = RegionPool::for_kernel_call();
        refine_normals_by(
            recon,
            &views,
            &pool,
            &*step,
            point_indexes.as_deref(),
            progress,
        )
    })?;
    let (next, report) = result.map_err(kernel_err)?;
    let d = report_dict(py, &report)?;
    Ok((PySfmrReconstruction::new(next), d.unbind()))
}

/// The dict form of a refinement's report: the counts, and one dict per point.
fn report_dict<'py>(py: Python<'py>, report: &RefineNormalsReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("read", report.read())?;
    d.set_item("turned", report.turned())?;
    d.set_item("unchanged", report.unchanged())?;
    d.set_item("low_confidence", report.low_confidence())?;
    d.set_item("single_pair", report.single_pair())?;
    d.set_item("none_joined", report.none_joined())?;
    d.set_item("weak_turn", report.weak_turn())?;
    d.set_item("undetermined", report.undetermined())?;
    d.set_item("unstable", report.unstable())?;
    d.set_item("grown_plane_only", report.grown_plane_only())?;
    d.set_item("no_masked_fit", report.no_masked_fit())?;
    d.set_item("measured_surfaces", report.measured_surfaces())?;
    d.set_item("discarded_surfaces", report.discarded_surfaces())?;
    d.set_item("kept", report.kept())?;
    d.set_item("at_infinity", report.at_infinity())?;
    d.set_item("not_asked", report.not_asked())?;
    d.set_item("median_turn_deg", report.median_turn_deg())?;
    d.set_item("mean_agreement", report.mean_agreement())?;
    let points = PyList::empty(py);
    for point in &report.points {
        let p = PyDict::new(py);
        p.set_item("index", point.index)?;
        p.set_item("surface_discarded", point.surface_discarded)?;
        match &point.outcome {
            RefineNormalsOutcome::Turned {
                turn_deg,
                unchanged,
                by,
            } => {
                p.set_item("outcome", "turned")?;
                p.set_item("turn_deg", turn_deg)?;
                p.set_item("unchanged", unchanged)?;
                match by {
                    NormalTurned::GrownPlane {
                        joined,
                        low_confidence,
                        agreement,
                    } => {
                        p.set_item("joined", joined)?;
                        p.set_item("low_confidence", low_confidence)?;
                        p.set_item("agreement", agreement)?;
                    }
                    NormalTurned::PairwiseFlow {
                        single_pair,
                        chosen_radius,
                        sigma_deg,
                    } => {
                        p.set_item("single_pair", single_pair)?;
                        p.set_item("chosen_radius", chosen_radius)?;
                        p.set_item("sigma_deg", sigma_deg)?;
                    }
                    NormalTurned::MaskedPlane {
                        grown_plane_turned,
                        outcome,
                        masked_rounds,
                        member_cells,
                        sigma_deg,
                        surface,
                        read_by_colour,
                    } => {
                        p.set_item("grown_plane_turned", grown_plane_turned)?;
                        p.set_item("masked_outcome", outcome.name())?;
                        p.set_item("masked_rounds", masked_rounds)?;
                        p.set_item("member_cells", member_cells)?;
                        p.set_item("sigma_deg", sigma_deg)?;
                        p.set_item("read_by_colour", read_by_colour)?;
                        if let Some(surface) = surface {
                            p.set_item("surface", surface.name())?;
                        }
                        if let Some(MaskedPlaneSurface::Measured { included_texels }) = surface {
                            p.set_item("included_texels", included_texels)?;
                        }
                    }
                    NormalTurned::GridPlane {
                        iterations,
                        score_after,
                        normal_precision_deg,
                    } => {
                        p.set_item("iterations", iterations)?;
                        p.set_item("score_after", score_after)?;
                        p.set_item("normal_precision_deg", normal_precision_deg)?;
                    }
                    NormalTurned::FiniteDifference {
                        both_axes,
                        off_plane,
                    } => {
                        p.set_item("both_axes", both_axes)?;
                        p.set_item("off_plane", off_plane)?;
                    }
                }
            }
            RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoneJoined) => {
                p.set_item("outcome", "none_joined")?
            }
            RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::WeakTurn {
                turn_deg,
                agreement,
            }) => {
                p.set_item("outcome", "weak_turn")?;
                p.set_item("turn_deg", turn_deg)?;
                p.set_item("agreement", agreement)?;
            }
            RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::Undetermined) => {
                p.set_item("outcome", "undetermined")?
            }
            RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::Unstable) => {
                p.set_item("outcome", "unstable")?
            }
            RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoMaskedFit) => {
                p.set_item("outcome", "no_masked_fit")?
            }
            RefineNormalsOutcome::NotRefined(e) => {
                p.set_item("outcome", "not_refined")?;
                p.set_item("error", normal_error_name(e))?;
                p.set_item("reason", e.to_string())?;
            }
            RefineNormalsOutcome::NoBitmap => p.set_item("outcome", "no_bitmap")?,
            RefineNormalsOutcome::AtInfinity => p.set_item("outcome", "at_infinity")?,
            RefineNormalsOutcome::NotAsked => p.set_item("outcome", "not_asked")?,
        }
        points.append(p)?;
    }
    d.set_item("points", points)?;
    d.set_item("colour_test", report.colour_test.map(|c| c.name()))?;
    Ok(d)
}

/// The name a refused point's report gives its [`NormalError`], so a script
/// can count the refusals of one kind.
fn normal_error_name(e: &NormalError) -> &'static str {
    match e {
        NormalError::ClusterStage => "cluster_stage",
        NormalError::NoPatchFrame => "no_patch_frame",
        NormalError::AtInfinity => "at_infinity",
        NormalError::TooFewObservations(_) => "too_few_observations",
        NormalError::BadPieces(_) => "bad_pieces",
        NormalError::BadOverlap(_) => "bad_overlap",
        NormalError::BadFiniteDifferenceOption(_) => "bad_finite_difference_option",
        NormalError::TooFewPieces { .. } => "too_few_pieces",
        NormalError::TooFewGridPieces { .. } => "too_few_grid_pieces",
        NormalError::BadGridPlaneOption(_) => "bad_grid_plane_option",
        NormalError::NotReadInARun { .. } => "not_read_in_a_run",
        NormalError::BadGrownPlaneOption(_) => "bad_grown_plane_option",
        NormalError::BadPairwiseFlowOption(_) => "bad_pairwise_flow_option",
        NormalError::BadMaskedPlaneOption(_) => "bad_masked_plane_option",
        NormalError::Flow(_) => "flow",
        NormalError::Tilt(_) => "tilt",
        NormalError::Evaluate(_) => "evaluate",
        NormalError::Photograph(_) => "photograph",
        NormalError::Cancelled => "cancelled",
    }
}

/// Read one normal op and its settings from the text form an ``sfm xform``
/// option takes, ``[OP][,KEY=VALUE]...``, and return the ``normal`` argument
/// of :func:`refine_normals` it says, ``{"op": id, "params": {...}}`` with
/// the settings the text gives; the op's defaults are taken for the others.
///
/// ``OP`` is an id of ``NORMAL_OPS``, or left out for the masked-plane normal,
/// which the empty string names too. ``KEY`` is a setting's name, with dots
/// for a nested one (``fit.localize.resolution=32``). ``specs/params.md`` §
/// "The text form" says what a value may be.
///
/// Raises ``ValueError`` naming the setting for an unknown op (with the ops
/// there are), an unknown key (with the keys at its level), a value of the
/// wrong type or out of its range, and settings the step refuses together.
#[pyfunction]
fn parse_normal_text(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    let value = TrackNormalFamily::choice_type()
        .parse_text(text)
        .map_err(value_err)?;
    let (choice, _) =
        configured_step(&value, &ParamPath::root(), &ParamPath::root()).map_err(refusal)?;
    serde_to_py(py, &json!({ "op": choice.op(), "params": choice.given() }))
}

/// What the normal ops are good for, or one op's settings, as text for a
/// person.
///
/// With no ``op``, one paragraph per op of ``NORMAL_OPS``: its id and what it
/// is best at, when it does poorly and what it costs, so that one can be
/// chosen. With ``op``, that op's title, what it does and what it is good
/// for, then one entry per setting, ``KEY=DEFAULT``, with what the setting
/// takes, its unit, its range and what it is. The keys are the ones
/// :func:`parse_normal_text` reads.
///
/// Raises ``ValueError`` listing the ops where ``op`` is none of
/// ``NORMAL_OPS``.
#[pyfunction]
#[pyo3(signature = (op=None))]
fn normal_op_help(op: Option<&str>) -> PyResult<String> {
    let Some(op) = op else {
        let mut paragraphs = Vec::new();
        for (i, id) in normal_ops().into_iter().enumerate() {
            if let Some(member) = registry::track_normal_member(id) {
                let default = if i == 0 { " (the default)" } else { "" };
                paragraphs.push(format!("{id}{default}: {}", member.op.meta().good_for));
            }
        }
        return Ok(paragraphs.join("\n\n"));
    };
    let member = registry::track_normal_member(op).ok_or_else(|| {
        // The op choice's own refusal, which lists the ops.
        let refused: Result<OpChoice<TrackNormalFamily>, ParamsError> =
            OpChoice::from_field_value(&json!({ "op": op }), &ParamPath::root());
        match refused {
            Err(e) => value_err(e),
            Ok(_) => value_err(format!("unknown op {op:?}")),
        }
    })?;
    let meta = member.op.meta();
    Ok(format!(
        "{}: {}\n{}\n\nGood for: {}\n\n{}",
        member.op.id(),
        meta.title,
        meta.doc,
        meta.good_for,
        member.op.params_schema().describe_text()
    ))
}

/// Every op id [`refine_normals`] takes, the default first.
fn normal_ops() -> Vec<&'static str> {
    let default = TrackNormalFamily::choice_type().default;
    std::iter::once(default)
        .chain(
            registry::TRACK_NORMAL
                .iter()
                .map(|member| member.op.id())
                .filter(|id| *id != default),
        )
        .collect()
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(refine_normals, m)?)?;
    m.add_function(wrap_pyfunction!(parse_normal_text, m)?)?;
    m.add_function(wrap_pyfunction!(normal_op_help, m)?)?;
    m.add("NORMAL_OPS", PyTuple::new(m.py(), normal_ops())?)?;
    Ok(())
}
