// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for refining the normal of every finite point of a
//! reconstruction, or of a list of points: the bench's *Masked Plane Normal*,
//! or the grown-plane or pairwise-flow normal, and *Commit* of each point,
//! written back as one new value.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use sfmtool_core::bench::{
    refine_normals as core_refine_normals, MaskedPlaneNormalOptions, MaskedPlaneSurface,
    NormalError, NormalLeftUnchanged, NormalTurned, RefineNormalsOptions, RefineNormalsOutcome,
    RefineNormalsReport, RefineNormalsStep,
};
use sfmtool_core::camera::sampler::RegionPool;

use super::normal::GrownPlaneKeywords;
use super::pairwise_flow_normal::PairwiseFlowKeywords;
use super::views_of;
use crate::helpers::kernel_err;
use crate::helpers::value_err;
use crate::patches::views::{resolve_pyramids, PosedViews};
use crate::progress::{run, PyProgress, Watch};
use crate::PySfmrReconstruction;

/// The `method` that runs the masked-plane normal, the default.
const MASKED_PLANE: &str = "masked_plane";
/// The `method` that runs the grown-plane normal.
const GROWN_PLANE: &str = "grown_plane";
/// The `method` that runs the pairwise-flow normal.
const PAIRWISE_FLOW: &str = "pairwise_flow";
/// Every `method` [`refine_normals`] takes, the default first, exported as
/// ``REFINE_NORMALS_METHODS`` so a caller can refuse another before it
/// loads anything.
const METHODS: [&str; 3] = [MASKED_PLANE, GROWN_PLANE, PAIRWISE_FLOW];

/// Turn the patch of every finite point of `recon`, or of every finite point
/// of ``point_indexes``, to its masked-plane normal, or to its grown-plane
/// normal with ``method="grown_plane"`` or its pairwise-flow normal with
/// ``method="pairwise_flow"``, and give back a new reconstruction that holds
/// the answers.
///
/// For each point this does what :func:`masked_plane_normal` (or
/// :func:`grown_plane_normal` or :func:`pairwise_flow_normal`) and
/// :func:`commit` do to a track put on the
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
/// not ``None``), ``"masked_plane"`` also measures the patch surface of each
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
/// :class:`ImagePyramidSet`, as :func:`fit` takes them. ``method`` names the
/// step: ``"masked_plane"`` (the default), ``"grown_plane"`` or
/// ``"pairwise_flow"``, the names ``REFINE_NORMALS_METHODS`` lists. The other
/// keywords are :func:`grown_plane_normal`'s and :func:`pairwise_flow_normal`'s,
/// with their defaults; ``max_pairs``, ``resolution`` and :func:`fit`'s four
/// are shared and set the chosen step's, and a keyword only the other step
/// takes is refused. ``"masked_plane"`` takes :func:`grown_plane_normal`'s
/// keywords for its Grown Plane stage (:func:`fit`'s four set both stages'
/// readings) and runs its masked fit at its defaults, each point with no
/// per-cell state, but for ``colour_reading``, its one keyword of its own:
/// ``True`` reads a point by colour where the reconstruction's colour test
/// judges every view the masked-plane normal reads of it, and leaves out of
/// its fit a view the test flags over the limit (:func:`masked_plane_normal`);
/// ``None`` (the default) leaves it ``False``, when every point is read by
/// ZNCC. The other steps refuse it. The pairwise-flow normal costs seconds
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
/// surface (another method, or a reconstruction that holds no patch surface).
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
/// ``discarded_surfaces`` (measured points the grown-plane or pairwise-flow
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
/// ``chosen_radius`` (patch half-extents) and ``sigma_deg``, or from the
/// masked-plane normal ``grown_plane_turned``, ``masked_outcome`` (the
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
/// an unknown ``method``, a keyword the chosen step does not take, a setting
/// the step does not take, or an index in ``point_indexes`` past the last
/// point. Raises the exception a signal handler or ``on_event`` raised while
/// the run went, or ``InterruptedError`` where ``progress`` was cancelled.
#[pyfunction]
#[pyo3(signature = (
    recon,
    images,
    *,
    point_indexes = None,
    method = None,
    colour_reading = None,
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
    rounds = None,
    max_view_angle_deg = None,
    max_normal_from_mean_view_deg = None,
    fallback_radius = None,
    min_samples_per_patch = None,
    max_samples_per_patch = None,
    crop_half_extents = None,
    min_crop_half_width_px = None,
    max_crop_samples = None,
    radii = None,
    max_grid_tilt_deg = None,
    grid_tilt_step_deg = None,
    grid_azimuth_step_deg = None,
    tukey_c = None,
    correlation_length_px = None,
    noise_false_alarm = None,
    flow_floor_px = None,
    max_sigma_deg = None,
    agreement_sigmas = None,
    agreement_margin_deg = None,
    max_mean_chi2 = None,
    single_pair_radius = None,
    flow_patch_size = None,
    flow_patch_stride = None,
    flow_grad_descent_iterations = None,
    flow_finest_scale = None,
    flow_coarsest_scale = None,
    flow_variational_refinement = None,
    flow_variational_jacobi_iterations = None,
    flow_variational_outer_iterations_base = None,
    flow_variational_alpha = None,
    flow_variational_gamma = None,
    flow_variational_delta = None,
    flow_normalize_patches = None,
    max_seed_offset_px = None,
    max_cache_bytes = None,
    sigma_px = None,
    depth_likelihood_ratio_threshold = None,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
fn refine_normals(
    py: Python<'_>,
    recon: &PySfmrReconstruction,
    images: &Bound<'_, PyAny>,
    point_indexes: Option<Vec<u32>>,
    method: Option<&str>,
    colour_reading: Option<bool>,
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
    rounds: Option<u32>,
    max_view_angle_deg: Option<f64>,
    max_normal_from_mean_view_deg: Option<f64>,
    fallback_radius: Option<f64>,
    min_samples_per_patch: Option<u32>,
    max_samples_per_patch: Option<u32>,
    crop_half_extents: Option<f64>,
    min_crop_half_width_px: Option<f64>,
    max_crop_samples: Option<u32>,
    radii: Option<Vec<f64>>,
    max_grid_tilt_deg: Option<f64>,
    grid_tilt_step_deg: Option<f64>,
    grid_azimuth_step_deg: Option<f64>,
    tukey_c: Option<f64>,
    correlation_length_px: Option<f64>,
    noise_false_alarm: Option<f64>,
    flow_floor_px: Option<f64>,
    max_sigma_deg: Option<f64>,
    agreement_sigmas: Option<f64>,
    agreement_margin_deg: Option<f64>,
    max_mean_chi2: Option<f64>,
    single_pair_radius: Option<f64>,
    flow_patch_size: Option<u32>,
    flow_patch_stride: Option<u32>,
    flow_grad_descent_iterations: Option<u32>,
    flow_finest_scale: Option<u32>,
    flow_coarsest_scale: Option<u32>,
    flow_variational_refinement: Option<bool>,
    flow_variational_jacobi_iterations: Option<u32>,
    flow_variational_outer_iterations_base: Option<u32>,
    flow_variational_alpha: Option<f32>,
    flow_variational_gamma: Option<f32>,
    flow_variational_delta: Option<f32>,
    flow_normalize_patches: Option<bool>,
    max_seed_offset_px: Option<f64>,
    max_cache_bytes: Option<usize>,
    sigma_px: Option<f64>,
    depth_likelihood_ratio_threshold: Option<f64>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(PySfmrReconstruction, Py<PyDict>)> {
    let grown_plane = GrownPlaneKeywords {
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
    };
    let pairwise_flow = PairwiseFlowKeywords {
        rounds,
        max_view_angle_deg,
        max_normal_from_mean_view_deg,
        fallback_radius,
        min_samples_per_patch,
        max_samples_per_patch,
        crop_half_extents,
        min_crop_half_width_px,
        max_crop_samples,
        radii,
        max_grid_tilt_deg,
        grid_tilt_step_deg,
        grid_azimuth_step_deg,
        tukey_c,
        correlation_length_px,
        noise_false_alarm,
        flow_floor_px,
        max_sigma_deg,
        agreement_sigmas,
        agreement_margin_deg,
        max_mean_chi2,
        single_pair_radius,
        flow_patch_size,
        flow_patch_stride,
        flow_grad_descent_iterations,
        flow_finest_scale,
        flow_coarsest_scale,
        flow_variational_refinement,
        flow_variational_jacobi_iterations,
        flow_variational_outer_iterations_base,
        flow_variational_alpha,
        flow_variational_gamma,
        flow_variational_delta,
        flow_normalize_patches,
        max_pairs,
        resolution,
        max_seed_offset_px,
        max_cache_bytes,
        sigma_px,
        depth_likelihood_ratio_threshold,
    };
    let other = |name: &str, step: &str, method: &str| {
        PyValueError::new_err(format!(
            "{name} is a keyword of the {step} normal, and method is {method:?}"
        ))
    };
    // The masked-plane normal's own keyword.
    let masked_own = colour_reading.map(|_| "colour_reading");
    let step = match method.unwrap_or(MASKED_PLANE) {
        GROWN_PLANE => {
            if let Some(name) = pairwise_flow.first_own_given() {
                return Err(other(name, "pairwise flow", GROWN_PLANE));
            }
            if let Some(name) = masked_own {
                return Err(other(name, "masked plane", GROWN_PLANE));
            }
            RefineNormalsStep::GrownPlane(grown_plane.options())
        }
        PAIRWISE_FLOW => {
            if let Some(name) = grown_plane.first_own_given() {
                return Err(other(name, "grown plane", PAIRWISE_FLOW));
            }
            if let Some(name) = masked_own {
                return Err(other(name, "masked plane", PAIRWISE_FLOW));
            }
            RefineNormalsStep::PairwiseFlow(pairwise_flow.options())
        }
        MASKED_PLANE => {
            if let Some(name) = pairwise_flow.first_own_given() {
                return Err(other(name, "pairwise flow", MASKED_PLANE));
            }
            let grown_plane = grown_plane.options();
            let d = MaskedPlaneNormalOptions::default();
            RefineNormalsStep::MaskedPlane(Box::new(MaskedPlaneNormalOptions {
                fit: grown_plane.fit.clone(),
                grown_plane,
                colour_reading: colour_reading.unwrap_or(d.colour_reading),
                ..d
            }))
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown method: {other:?} (expected {})",
                METHODS.join("|")
            )))
        }
    };
    // Refuse the settings before the photographs are decoded.
    step.check().map_err(value_err)?;
    let options = RefineNormalsOptions {
        step,
        point_indexes,
    };
    let posed = PosedViews::from_reconstruction(recon.inner());
    let pyramids = resolve_pyramids(&posed, images)?;
    let views = views_of(&posed, &pyramids);
    // The points are refined on the rayon pool, whose workers cannot run
    // Python's signal handlers, so the run goes on a thread of its own while
    // the calling thread runs them every 50 ms.
    let recon = recon.inner();
    let result = run(py, progress.as_deref(), Watch::Polled, |progress| {
        let pool = RegionPool::for_kernel_call();
        core_refine_normals(recon, &views, &pool, &options, progress)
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
                    // The binding's methods name none of these two steps,
                    // so no run it makes reports them; written for an
                    // exhaustive match.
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
        NormalError::TooFewPieces { .. } => "too_few_pieces",
        NormalError::TooFewGridPieces { .. } => "too_few_grid_pieces",
        NormalError::BadGridPlaneOption(_) => "bad_grid_plane_option",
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

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(refine_normals, m)?)?;
    m.add("REFINE_NORMALS_METHODS", PyTuple::new(m.py(), METHODS)?)?;
    Ok(())
}
