// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for candidate track spawning.

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::cloud::PyPatchCloud;
use super::views::{resolve_pyramids, resolve_scene};
use crate::helpers::{kernel_err, value_err};
use crate::progress::{run, PyProgress, Watch};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::patch::spawn::{
    check_spawn_requests, spawn_candidate_tracks as core_spawn, SpawnParams,
};

/// Localize a new candidate track at an in-plane offset from each parent patch.
///
/// Each request places a synthetic patch — the parent's frame translated to
/// ``X_p + du * hu_p + dv * hv_p``, so the offsets speak the parent's own scale
/// and stay in its plane — finds it photometrically in the given views, and
/// triangulates what was found, exactly the way a real track is localized and
/// with the same acceptance gates. Callers choose the offsets and assemble the
/// survivors; this turns ``(parent, offset)`` requests into vetted
/// ``(position, views, keypoints)`` results, batch.
///
/// A candidate that fails a gate is reported with the stage that killed it
/// rather than dropped, so a caller can budget and diagnose on the counts.
///
/// Args:
///     views: The scene the parents live in — a :class:`CameraViews` or an
///         :class:`SfmrReconstruction` (only its cameras and poses are read;
///         the per-candidate patch views are always explicit).
///     images: An :class:`ImagePyramidSet` built from that scene, or one source
///         image (HxWxC uint8 numpy array) per view. The images of one
///         candidate's ``patch_views`` must have one channel count, since the
///         localizer and the refinement compare its views; otherwise the call
///         raises ``ValueError``.
///     cloud: The :class:`PatchCloud` holding the parents.
///     parents: Per candidate, shape ``(n,)`` uint32 — an index into ``cloud``'s
///         patches. May repeat.
///     offsets_uv: Per candidate, shape ``(n, 2)`` float64 ``(du, dv)`` in units
///         of the parent's half-extent vectors.
///     patch_views: Per candidate, a sequence of image indexes to search in
///         (typically the parent's views). An empty entry is allowed — that
///         candidate simply dies at ``too_few_views``.
///     resolution: The R×R sampling grid every stage scores on.
///     search: Localizer search half-width, in patch-grid px.
///     max_shift_px: Localizer shift gate, in source-image px.
///     refine_subpixel: Run the sub-pixel refinement against the reference the
///         localizer aligned the views to; ``False`` skips
///         refinement and triangulates the discrete keypoints.
///     min_views: Surviving-view floor.
///     max_reproj_rms_px: Acceptance gate on the RMS reprojection error of the
///         triangulated position against the refined keypoints.
///     progress: A ``sfmtool.progress.Progress`` whose cancellation stops the
///         call with ``InterruptedError``; nothing is reported through it. The
///         work runs with the GIL released on a thread of its own, so Ctrl+C
///         stops it within about 50 ms, raising the signal handler's
///         exception (``KeyboardInterrupt``), with or without a ``progress``.
///
/// Returns:
///     A dict of per-candidate arrays plus the surviving observations in CSR
///     layout: ``status`` ``(n,)`` uint8 (0 ``spawned``, 1 ``too_few_views``,
///     2 ``bad_triangulation``, 3 ``high_reproj``), ``positions`` ``(n, 3)``
///     float64 (NaN rows for non-``spawned``), ``requested_centers``
///     ``(n, 3)`` float64 (always filled), ``reproj_rms_px`` ``(n,)`` float64,
///     ``n_views`` ``(n,)`` uint32, ``obs_offsets`` ``(n + 1,)`` uint32,
///     ``obs_view_indexes`` ``(n_obs,)`` uint32 and ``obs_keypoints_xy``
///     ``(n_obs, 2)`` float64. Observations are reported for every candidate
///     that reached triangulation, ascending by view index.
///
/// See ``specs/core/patch/candidate-track-spawning.md``.
#[pyfunction]
#[pyo3(signature = (
    views,
    images,
    cloud,
    parents,
    offsets_uv,
    patch_views,
    *,
    resolution = 24,
    search = 6.0,
    max_shift_px = 8.0,
    refine_subpixel = true,
    min_views = 3,
    max_reproj_rms_px = 2.0,
    progress = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn spawn_candidate_tracks(
    py: Python<'_>,
    views: &Bound<'_, PyAny>,
    images: &Bound<'_, PyAny>,
    cloud: &PyPatchCloud,
    parents: PyReadonlyArray1<u32>,
    offsets_uv: PyReadonlyArray2<f64>,
    patch_views: Vec<Vec<u32>>,
    resolution: u32,
    search: f64,
    max_shift_px: f64,
    refine_subpixel: bool,
    min_views: u32,
    max_reproj_rms_px: f64,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<Py<PyAny>> {
    let n = parents.shape()[0];
    if offsets_uv.shape()[1] != 2 {
        return Err(PyValueError::new_err("offsets_uv must have shape (n, 2)"));
    }

    let parent_data = to_contiguous!(parents);
    let (posed, _recon) = resolve_scene(views)?;

    let offsets: Vec<[f64; 2]> = to_contiguous!(offsets_uv)
        .chunks_exact(2)
        .map(|c| [c[0], c[1]])
        .collect();
    let params = SpawnParams {
        resolution,
        search,
        max_shift_px,
        refine_subpixel,
        min_views,
        max_reproj_rms_px,
    };

    // Refuse a malformed batch before building the pyramids; core checks it
    // again.
    check_spawn_requests(
        posed.len(),
        &cloud.inner,
        &parent_data,
        &offsets,
        &patch_views,
    )
    .map_err(value_err)?;
    let pyramid_set = resolve_pyramids(&posed, images)?;
    let pyramids = pyramid_set.as_slice();
    let projected: Vec<ProjectedImage<'_>> = (0..posed.len())
        .map(|i| ProjectedImage {
            camera: &posed.cameras[i],
            cam_from_world: &posed.poses[i],
            source: &pyramids[i],
        })
        .collect();

    let out = run(py, progress.as_deref(), Watch::Polled, |progress| {
        core_spawn(
            &projected,
            &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
            &cloud.inner,
            &parent_data,
            &offsets,
            &patch_views,
            &params,
            progress,
        )
    })?
    .map_err(kernel_err)?;

    // Flat + reshape so an empty batch still yields clean `(0, 3)` / `(0, 2)`.
    let n_obs = out.obs_view_indexes.len();
    let positions: Vec<f64> = out.positions.iter().flatten().copied().collect();
    let centers: Vec<f64> = out.requested_centers.iter().flatten().copied().collect();
    let keypoints: Vec<f64> = out.obs_keypoints_xy.iter().flatten().copied().collect();

    let dict = PyDict::new(py);
    dict.set_item("status", PyArray1::from_vec(py, out.status))?;
    dict.set_item(
        "positions",
        PyArray1::from_vec(py, positions).reshape([n, 3])?,
    )?;
    dict.set_item(
        "requested_centers",
        PyArray1::from_vec(py, centers).reshape([n, 3])?,
    )?;
    dict.set_item("reproj_rms_px", PyArray1::from_vec(py, out.reproj_rms_px))?;
    dict.set_item("n_views", PyArray1::from_vec(py, out.n_views))?;
    dict.set_item("obs_offsets", PyArray1::from_vec(py, out.obs_offsets))?;
    dict.set_item(
        "obs_view_indexes",
        PyArray1::from_vec(py, out.obs_view_indexes),
    )?;
    dict.set_item(
        "obs_keypoints_xy",
        PyArray1::from_vec(py, keypoints).reshape([n_obs, 2])?,
    )?;
    Ok(dict.into_any().unbind())
}
