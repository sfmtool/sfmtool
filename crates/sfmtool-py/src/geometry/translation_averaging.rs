// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for camera centres from pairwise baselines: the centre
//! solve, the reading the directions alone carry, the relative lengths the
//! two-view depths state and the orientation bit cheirality settles.

use numpy::PyUntypedArrayMethods;
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyInterruptedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::helpers::value_err;
use crate::progress::{run, PyProgress, Watch};
use sfmtool_core::geometry::translation_averaging::{
    average_translations as core_average, direction_reading as core_direction_reading,
    orientation_reading as core_orientation_reading, relative_lengths as core_relative_lengths,
    AveragingCensus, DepthRows, OrientationRays, TranslationAveragingError, TranslationGraph,
    CG_STEPS, CG_TOL, IRLS_ROUNDS, LENGTH_IRLS_ROUNDS, MIN_TIED_ROWS,
};

/// The Python exception for a call that returned no result:
/// `InterruptedError` for a cancellation, `ValueError` for refused input.
fn averaging_err(e: TranslationAveragingError) -> PyErr {
    match e {
        TranslationAveragingError::Cancelled => PyInterruptedError::new_err(e.to_string()),
        _ => value_err(e),
    }
}

/// The `(m, 2)` edge array as two index vectors. An index no `u32` holds is
/// refused here, since the core takes `u32`s; the core checks the rest against
/// `n_frames`.
fn edge_indices(
    edges: &PyReadonlyArray2<'_, i64>,
    n_frames: usize,
) -> PyResult<(Vec<u32>, Vec<u32>)> {
    if edges.shape()[1] != 2 {
        return Err(PyValueError::new_err("edges must have shape (n_edge, 2)"));
    }
    let view = edges.as_array();
    let index = |e: usize, column: usize| {
        let v = view[[e, column]];
        u32::try_from(v).map_err(|_| {
            PyValueError::new_err(format!(
                "edge index {v} at row {e} is outside n_frames = {n_frames}"
            ))
        })
    };
    let m = view.shape()[0];
    let mut ii = Vec::with_capacity(m);
    let mut jj = Vec::with_capacity(m);
    for e in 0..m {
        ii.push(index(e, 0)?);
        jj.push(index(e, 1)?);
    }
    Ok((ii, jj))
}

/// An `(n, 3)` array's components in row order; `shape` is what the message
/// calls its shape.
fn triples(name: &str, shape: &str, values: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<f64>> {
    if values.shape()[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape {shape}"
        )));
    }
    Ok(values.as_array().iter().copied().collect())
}

/// A one-dimensional float array's entries.
fn floats(values: &PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    values.as_array().iter().copied().collect()
}

/// The census as the dict Python reads.
fn census_dict<'py>(py: Python<'py>, c: &AveragingCensus) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("lam_max", c.lam_max)?;
    dict.set_item("lam1_rel", c.lam1_rel)?;
    dict.set_item("lam2_rel", c.lam2_rel)?;
    dict.set_item("gap", c.gap)?;
    dict.set_item("n_null", c.n_null)?;
    dict.set_item("n_loose", c.n_loose)?;
    dict.set_item("loose_frames", &c.loose_frames)?;
    dict.set_item("n_free", c.n_free)?;
    dict.set_item("read_off_null", c.read_off_null)?;
    dict.set_item("n_lengths", c.n_lengths)?;
    dict.set_item("solved", c.solved)?;
    Ok(dict)
}

/// Camera centres from pairwise baselines, by weighted linear averaging.
///
/// Minimizes ``sum_ij w_ij || P_ij (c_j - c_i) ||^2 + a_ij (d_ij . (c_j - c_i)
/// - s L_ij)^2`` under the scale gauge ``sum_ij w_ij d_ij . (c_j - c_i) =
/// sum_ij w_ij`` and the shift gauge ``sum_j c_j = 0``, with the scale ``s``
/// that turns the relative lengths into distances eliminated in closed form.
///
/// One part of the graph is solved, from its own edges alone, and the other
/// frames are loose: ``loose_frames`` in the census lists them. The part is the
/// largest set of frames that stay connected when any one of them is taken
/// away; sets that share a frame count as one where each states a length. Edges
/// with no direction weight do not connect frames. It has at least three
/// frames, or both of a graph of two. Both gauges run over the part.
///
/// The part is solved where its directions and lengths leave nothing free but
/// shift and scale. Otherwise ``solved`` is False, also where they do fix some
/// of its frames: where one frame can slide between two others, where a straight
/// path states only some of its lengths, where directions that agree exactly
/// meet others that contradict each other, or where two frames are so close
/// together that little noise turns the edge between them.
///
/// Noise in the directions hides a motion that needs them to agree, such as the
/// free spacing of a straight path, and such a graph comes back with ``solved``
/// True and wrong centres. ``lam2_rel`` far above what the noise contributes is
/// good evidence against that: above ``10 * n * sigma**2`` for ``n`` solved
/// frames and directions off by about ``sigma`` radians. A lower value says
/// nothing either way, and neither does a high one where some directions are off
/// by much more than ``sigma``.
///
/// ``rounds`` rounds of reweighting follow the solve, each charging every edge's
/// direction residual and length slip against the median of that half over the
/// part. Reweighting never raises a weight above the one passed in. The scale
/// gauge is taken with the weights of the last round.
///
/// Only the ratios of ``weights`` and ``length_weights`` to each other matter:
/// multiplying all of them by one factor multiplies ``lam_max`` by it and
/// changes nothing else but the rounding.
///
/// Each round decomposes a dense matrix of three rows per frame, so the time
/// grows with the cube of the frame count: seconds for a few hundred frames, and
/// minutes for a thousand.
///
/// Args:
///     edges: (n_edge, 2) int64 frame indices, ``i`` then ``j``.
///     directions: (n_edge, 3) float64 unit direction from ``c_i`` to ``c_j``.
///     weights: (n_edge,) float64 direction weights, each finite and not
///         negative.
///     lengths: (n_edge,) float64 relative baseline lengths on one common
///         scale, NaN where the edge states none. One with a positive length
///         weight must not be negative or infinite. None is no length anywhere.
///     length_weights: (n_edge,) float64 length weights; an entry that is NaN,
///         or at or below zero, states no length. None is no length anywhere.
///     n_frames: How many frames the edge indices address, at most 4096.
///     rounds: Reweighting rounds, at least one.
///     progress: A ``sfmtool.progress.Progress`` that receives the count of
///         finished rounds in the unit ``rounds``. Cancelling it stops the call
///         before the next round. The GIL is released while it runs.
///
/// Returns:
///     ``(centres, lambda, residual, census)``: ``centres`` (n_frames, 3)
///     float64 at the gauge scale with the mean of the solved ones at the
///     origin, ``lambda`` (n_edge,) the projected baseline length of each edge
///     (negative where the constellation placed it backwards), ``residual``
///     (n_edge,) the part of each baseline the direction says should not be
///     there, and ``census`` a dict of ``lam_max``, ``lam1_rel``, ``lam2_rel``,
///     ``gap``, ``n_null``, ``n_loose``, ``loose_frames``, ``n_free``,
///     ``read_off_null``, ``n_lengths`` and ``solved``. The eigenvalues are
///     those of the part. ``loose_frames`` is the ascending list of the frames
///     not solved and ``n_loose`` its length; their centres, and the ``lambda``
///     and ``residual`` of the edges to them, are NaN. Where ``solved`` is
///     False the three arrays are empty and every frame is loose.
///
/// Raises:
///     ValueError: If an array's shape or length does not match ``edges``, an
///         edge names a frame outside ``n_frames`` or joins a frame to itself,
///         a direction is not unit, a direction weight is negative or not
///         finite, a stated length is negative or infinite, ``n_frames`` or
///         ``rounds`` is out of its range, or the weights, lengths and length
///         weights are so large, so small or so far apart in size that the
///         arithmetic overflows or underflows.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran, which
///     stops it before the next round.
///     InterruptedError: when ``progress`` was cancelled.
#[pyfunction]
#[pyo3(signature = (edges, directions, weights, lengths=None, length_weights=None, *, n_frames, rounds=IRLS_ROUNDS, progress=None))]
#[allow(clippy::too_many_arguments)]
pub fn average_translations<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    directions: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    lengths: Option<PyReadonlyArray1<'py, f64>>,
    length_weights: Option<PyReadonlyArray1<'py, f64>>,
    n_frames: usize,
    rounds: usize,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Py<PyAny>> {
    let (ii, jj) = edge_indices(&edges, n_frames)?;
    let d = triples("directions", "(n_edge, 3)", &directions)?;
    let w = floats(&weights);
    let ell = lengths.as_ref().map(floats);
    let aa = length_weights.as_ref().map(floats);

    let out = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_average(
            TranslationGraph {
                edge_i: &ii,
                edge_j: &jj,
                directions: &d,
                weights: &w,
                lengths: ell.as_deref(),
                length_weights: aa.as_deref(),
                n_frames,
            },
            rounds,
            progress,
        )
    })?
    .map_err(averaging_err)?;

    let flat: Vec<f64> = out.centres.iter().flatten().copied().collect();
    let centres = PyArray1::from_vec(py, flat)
        .reshape([out.centres.len(), 3])
        .map_err(value_err)?;
    let census = census_dict(py, &out.census)?;
    Ok((
        centres,
        PyArray1::from_vec(py, out.lambda),
        PyArray1::from_vec(py, out.residual),
        census,
    )
        .into_pyobject(py)?
        .into_any()
        .unbind())
}

/// What the DIRECTIONS alone determine, before any length is read in.
///
/// The same form :func:`average_translations` builds, at the weights the edges
/// came with and with the length half empty, decomposed once and not
/// reweighted. It states what the graph's geometry determines on its own,
/// which is a property of the capture rather than of a solve. ``loose_frames``
/// lists the frames the average would not solve without lengths. That is every
/// frame of a colinear path only where its directions agree to round-off: noise
/// hides that its spacing is free.
///
/// Args:
///     edges: (n_edge, 2) int64 frame indices.
///     directions: (n_edge, 3) float64 unit directions.
///     weights: (n_edge,) float64 direction weights, each finite and not
///         negative.
///     n_frames: How many frames the edge indices address, at most 4096.
///     progress: A ``sfmtool.progress.Progress`` that receives the
///         decomposition as the phase ``decompose``. Cancelling it stops the
///         call before the decomposition, and not once that has started. The
///         GIL is released while it runs.
///
/// Returns:
///     The census dict alone, with ``n_lengths`` zero and ``solved`` False
///     (no solve was posed).
///
/// Raises:
///     ValueError: As :func:`average_translations`, apart from the lengths and
///         the rounds.
///     The exception a signal handler (``KeyboardInterrupt`` for Ctrl+C)
///     or ``progress``'s ``on_event`` raised while the call ran.
///     InterruptedError: when ``progress`` was cancelled.
#[pyfunction]
#[pyo3(signature = (edges, directions, weights, n_frames, *, progress=None))]
pub fn direction_reading<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    directions: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    n_frames: usize,
    progress: Option<PyRef<'py, PyProgress>>,
) -> PyResult<Py<PyAny>> {
    let (ii, jj) = edge_indices(&edges, n_frames)?;
    let d = triples("directions", "(n_edge, 3)", &directions)?;
    let w = floats(&weights);
    let read = run(py, progress.as_deref(), Watch::AtEvents, |progress| {
        core_direction_reading(
            TranslationGraph {
                edge_i: &ii,
                edge_j: &jj,
                directions: &d,
                weights: &w,
                lengths: None,
                length_weights: None,
                n_frames,
            },
            progress,
        )
    })?
    .map_err(averaging_err)?;
    Ok(census_dict(py, &read)?.into_any().unbind())
}

/// How many indices a `u32` holds.
const U32_COUNT: usize = 1 << 32;

/// One row index array. An index no `u32` holds is refused here, since the core
/// takes `u32`s; the core checks the edges and frames against their counts, of
/// which `n` is this array's, for the message.
fn row_indices(name: &str, values: &PyReadonlyArray1<'_, i64>, n: usize) -> PyResult<Vec<u32>> {
    values
        .as_array()
        .iter()
        .enumerate()
        .map(|(r, &v)| {
            u32::try_from(v).map_err(|_| {
                PyValueError::new_err(format!(
                    "{name}[{r}] = {v} is outside [0, {})",
                    n.min(U32_COUNT)
                ))
            })
        })
        .collect()
}

/// Relative baseline lengths, from the depths each pair's own solve implies.
///
/// The whole graph is one fit of ``log z(edge, frame, point) = D(frame, point)
/// - x(edge)``, with ``x`` the log baseline length and ``D`` the log world
/// depth. The ``D`` are eliminated rather than solved for, so the operator is
/// a pass over the rows and never a matrix, and the system is solved by
/// preconditioned conjugate gradient.
///
/// A row is TIED when another edge saw the same point from the same frame;
/// only tied rows relate one baseline to another. An edge with fewer than
/// ``min_tied`` tied rows states no length and comes back NaN, so a centre
/// solve constrains its direction only.
///
/// Args:
///     edge_of_row: (n_row,) int64 edge each depth came from.
///     frame_of_row: (n_row,) int64 frame each depth was read from, below
///         2**32.
///     point_of_row: (n_row,) int64 point each row saw, below 2**32.
///     depth_of_row: (n_row,) float64 depth, in units of its edge's baseline.
///         Must be positive: the caller supplies the rows already filtered.
///     n_edges: How many edges the rows index, at most 8386560 (every pair
///         of 4096 frames).
///     rounds: Rounds of the row reweighting.
///     min_tied: The fewest tied rows an edge needs to state a length.
///
/// Returns:
///     ``(lengths, scatter, n_tied)``: (n_edges,) float64 relative lengths
///     gauged to a median log length of zero (NaN where none is stated),
///     (n_edges,) float64 median absolute log residual of each edge's own rows
///     (NaN where the edge has none in the fit), and (n_edges,) int64 tied-row
///     counts.
///
/// Raises:
///     ValueError: If the arrays differ in length, an index is out of its
///         range, a depth is not finite and positive, ``n_edges`` is over its
///         limit, or the depths of an edge are so far in size from the others'
///         that no float64 holds its length.
#[pyfunction]
#[pyo3(signature = (edge_of_row, frame_of_row, point_of_row, depth_of_row, n_edges, rounds=LENGTH_IRLS_ROUNDS, min_tied=MIN_TIED_ROWS))]
#[allow(clippy::too_many_arguments)]
pub fn relative_lengths<'py>(
    py: Python<'py>,
    edge_of_row: PyReadonlyArray1<'py, i64>,
    frame_of_row: PyReadonlyArray1<'py, i64>,
    point_of_row: PyReadonlyArray1<'py, i64>,
    depth_of_row: PyReadonlyArray1<'py, f64>,
    n_edges: usize,
    rounds: usize,
    min_tied: usize,
) -> PyResult<Py<PyAny>> {
    let ee = row_indices("edge_of_row", &edge_of_row, n_edges)?;
    let ff = row_indices("frame_of_row", &frame_of_row, U32_COUNT)?;
    let pp = row_indices("point_of_row", &point_of_row, U32_COUNT)?;
    let zz = floats(&depth_of_row);

    let out = py
        .detach(|| {
            core_relative_lengths(
                DepthRows {
                    edge_of_row: &ee,
                    frame_of_row: &ff,
                    point_of_row: &pp,
                    depth_of_row: &zz,
                    n_edges,
                },
                rounds,
                min_tied,
            )
        })
        .map_err(averaging_err)?;
    Ok((
        PyArray1::from_vec(py, out.lengths),
        PyArray1::from_vec(py, out.scatter),
        PyArray1::from_vec(py, out.n_tied),
    )
        .into_pyobject(py)?
        .into_any()
        .unbind())
}

/// The one bit the pairwise directions cannot state.
///
/// Pairwise directions determine the constellation only up to the point
/// reflection ``c -> -c``, because the form the averaging builds is quadratic
/// in the centres and does not contain them. For every point with two or more
/// rays the point is solved at the given centres by the least-squares midpoint
/// over its rays and each ray's depth is read; the reading is the
/// parallax-weighted vote ``sum_points theta_widest * (n_front - n_behind)``,
/// so a point inside ``angular_bound`` (a bearing whose depth sign is a coin
/// toss) contributes nothing beyond its own small angle. ``angw < 0`` says the
/// constellation should be reflected. The reading is exactly antisymmetric
/// under ``c -> -c``.
///
/// Args:
///     centres: (n_frame, 3) float64 camera centres.
///     rays_world: (n_ray, 3) float64 unit world rays.
///     point_of_ray: (n_ray,) int64 point each ray saw, below 2**32.
///     frame_of_ray: (n_ray,) int64 frame each ray was seen from.
///     angular_bound: The angle, in radians, below which a point's cheirality
///         statement is a coin toss.
///
/// Returns:
///     A dict with ``angw``, ``obs_front``, ``obs_total``, ``obs_frac``,
///     ``angw_per_obs``, ``margin_frac`` and the point census ``pts``,
///     ``thin`` and ``behind``.
///
/// Raises:
///     ValueError: If an array's shape or length does not match the others, a
///         ray names a frame with no centre, ``angular_bound`` is NaN, or, for
///         a point two or more rays see, a ray is not unit or the centre it is
///         seen from is not finite.
#[pyfunction]
#[pyo3(signature = (centres, rays_world, point_of_ray, frame_of_ray, angular_bound))]
pub fn orientation_reading<'py>(
    py: Python<'py>,
    centres: PyReadonlyArray2<'py, f64>,
    rays_world: PyReadonlyArray2<'py, f64>,
    point_of_ray: PyReadonlyArray1<'py, i64>,
    frame_of_ray: PyReadonlyArray1<'py, i64>,
    angular_bound: f64,
) -> PyResult<Py<PyAny>> {
    let cs = triples("centres", "(n_frame, 3)", &centres)?;
    let rw = triples("rays_world", "(n_ray, 3)", &rays_world)?;
    let pof = row_indices("point_of_ray", &point_of_ray, U32_COUNT)?;
    let fof = row_indices("frame_of_ray", &frame_of_ray, centres.shape()[0])?;

    let out = py
        .detach(|| {
            core_orientation_reading(
                OrientationRays {
                    centres: &cs,
                    rays_world: &rw,
                    point_of_ray: &pof,
                    frame_of_ray: &fof,
                },
                angular_bound,
            )
        })
        .map_err(averaging_err)?;
    let dict = PyDict::new(py);
    dict.set_item("angw", out.angw)?;
    dict.set_item("obs_front", out.obs_front)?;
    dict.set_item("obs_total", out.obs_total)?;
    dict.set_item("obs_frac", out.obs_frac)?;
    dict.set_item("angw_per_obs", out.angw_per_obs)?;
    dict.set_item("margin_frac", out.margin_frac)?;
    dict.set_item("pts", out.points)?;
    dict.set_item("thin", out.thin)?;
    dict.set_item("behind", out.behind)?;
    Ok(dict.into_any().unbind())
}

// ── Registration ──────────────────────────────────────────────────────────

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(average_translations, m)?)?;
    m.add_function(wrap_pyfunction!(direction_reading, m)?)?;
    m.add_function(wrap_pyfunction!(relative_lengths, m)?)?;
    m.add_function(wrap_pyfunction!(orientation_reading, m)?)?;
    m.add("TRANSLATION_IRLS_ROUNDS", IRLS_ROUNDS)?;
    m.add("LENGTH_IRLS_ROUNDS", LENGTH_IRLS_ROUNDS)?;
    m.add("LENGTH_CG_STEPS", CG_STEPS)?;
    m.add("LENGTH_CG_TOL", CG_TOL)?;
    m.add("LENGTH_MIN_TIED_ROWS", MIN_TIED_ROWS)?;
    Ok(())
}
