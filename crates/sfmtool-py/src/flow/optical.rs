// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python bindings for optical flow computation.

use numpy::{IntoPyArray, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use std::sync::OnceLock;

use sfmtool_core::features::optical_flow;

use crate::helpers::{kernel_err, u32_size, value_err};
use crate::progress::{run, PyProgress, Watch};
use crate::sift::image_readings::PyImageToGray;

/// The grey the optical flow and the patch matchers read: BT.601 luma
/// rounded to 8 bits, ``ImageToGray("0.299*R + 0.587*G + 0.114*B",
/// quantize_bits=8)``.
///
/// The flow functions take an (H, W) uint8 grey image; this conversion,
/// applied with ``sfmtool.sift.gray_from_rgb`` and scaled by 255, makes it
/// from an RGB photograph, the same grey Find nearby tracks reads.
///
/// Returns:
///     ImageToGray.
#[pyfunction]
pub fn matcher_image_to_gray() -> PyImageToGray {
    PyImageToGray {
        inner: optical_flow::matcher_image_to_gray(),
    }
}

/// Lazily initialized GPU context, shared across all calls.
/// Returns `None` if no GPU is available.
static GPU_CONTEXT: OnceLock<Option<optical_flow::gpu::GpuFlowContext>> = OnceLock::new();

fn get_gpu_context() -> Option<&'static optical_flow::gpu::GpuFlowContext> {
    GPU_CONTEXT
        .get_or_init(optical_flow::gpu::GpuFlowContext::new)
        .as_ref()
}

/// Resolve the `use_gpu` parameter: None=auto (use if available), true=require, false=skip.
fn resolve_gpu(
    use_gpu: Option<bool>,
) -> PyResult<Option<&'static optical_flow::gpu::GpuFlowContext>> {
    match use_gpu {
        Some(false) => Ok(None),
        Some(true) => {
            let ctx = get_gpu_context();
            if ctx.is_none() {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "use_gpu=True but no GPU is available",
                ));
            }
            Ok(ctx)
        }
        None => Ok(get_gpu_context()),
    }
}

/// The `(H, W)` array of the argument `name` as the grey image the flow reads.
fn gray_image(name: &str, image: &PyReadonlyArray2<'_, u8>) -> PyResult<optical_flow::GrayImage> {
    let (width, height) = u32_size(name, image.shape()[1], image.shape()[0])?;
    let data = to_contiguous!(image);
    optical_flow::GrayImage::from_u8(width, height, &data).map_err(value_err)
}

/// The most pixels of an image whose flow runs on the calling thread.
const CALLING_THREAD_PIXELS: u64 = 512 * 512;

/// How the flow of an image of `image`'s size watches for signals.
///
/// The flow of a small image takes from a fraction of a millisecond to a few
/// tens of them, less than the 50 ms between two polls, so it runs on the
/// calling thread, where it answers a signal at each level it counts and pays
/// for no thread. A larger one can go hundreds of milliseconds between two
/// levels, so it is polled.
fn flow_watch(image: &optical_flow::GrayImage) -> Watch {
    if u64::from(image.width()) * u64::from(image.height()) <= CALLING_THREAD_PIXELS {
        Watch::AtEvents
    } else {
        Watch::Polled
    }
}

/// The `(width, height)` of the flow field whose components are the arguments
/// `names`. The core takes one size for both, so two components of different
/// shapes and one length are told apart only here.
fn flow_size(
    names: [&str; 2],
    flow_u: &PyReadonlyArray2<'_, f32>,
    flow_v: &PyReadonlyArray2<'_, f32>,
) -> PyResult<(u32, u32)> {
    let (u, v) = (flow_u.shape(), flow_v.shape());
    if u != v {
        return Err(value_err(format!(
            "{} and {} must have the same shape, got {u:?} and {v:?}",
            names[0], names[1]
        )));
    }
    u32_size(names[0], u[1], u[0])
}

/// Returns True if a GPU is available for optical flow computation.
#[pyfunction]
pub fn gpu_available() -> bool {
    get_gpu_context().is_some()
}

/// Compute dense optical flow between two grayscale images.
///
/// Args:
///     img_a: (H, W) uint8 numpy array (grayscale)
///     img_b: (H, W) uint8 numpy array, the same shape as img_a
///     preset: "default" (default), "fast", or "high_quality"
///     use_gpu: None (default, auto-detect), True (require GPU), or False (force CPU)
///     patch_size, patch_stride, grad_descent_iterations, finest_scale,
///     coarsest_scale, variational_refinement, variational_jacobi_iterations,
///     variational_outer_iterations_base, variational_alpha, variational_gamma,
///     variational_delta, normalize_patches, gpu_min_pixels: keyword-only
///         overrides of the preset's DIS parameters; None keeps the preset's
///         value. "Python Bindings" in specs/core/features/optical-flow.md
///         gives each one's meaning and range.
///     progress: A ``sfmtool.progress.Progress`` that receives, after each
///         pyramid level, the count of ``pixels`` solved over all the levels.
///         Cancelling it stops the call with ``InterruptedError``. The call
///         runs with the GIL released, and Ctrl+C stops it, raising the
///         signal handler's exception (``KeyboardInterrupt``), with or
///         without a ``progress``: within about 0.1 s, or, for an image of
///         at most 512 x 512 pixels, at the end of a pyramid level. Levels
///         already submitted to the GPU finish first.
///
/// Returns:
///     Tuple of two (H, W) numpy arrays of float32: (flow_u, flow_v)
///     where flow_u is horizontal displacement and flow_v is vertical displacement.
///     Stack with `np.stack((flow_u, flow_v), axis=-1)` to get (H, W, 2) if needed.
///
/// Raises:
///     TypeError: If an image is not a 2-D uint8 array.
///     ValueError: If the two images differ in shape, H or W is 0, the preset
///         is unknown, or a parameter is out of its range for the images.
///     OverflowError: If an integer parameter is negative.
///     RuntimeError: If use_gpu is True and no GPU is available.
///     InterruptedError: If progress is cancelled.
#[pyfunction]
#[pyo3(signature = (img_a, img_b, preset=None, use_gpu=None, *, patch_size=None, patch_stride=None, grad_descent_iterations=None, finest_scale=None, coarsest_scale=None, variational_refinement=None, variational_jacobi_iterations=None, variational_outer_iterations_base=None, variational_alpha=None, variational_gamma=None, variational_delta=None, normalize_patches=None, gpu_min_pixels=None, progress=None))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn compute_optical_flow(
    py: Python<'_>,
    img_a: PyReadonlyArray2<'_, u8>,
    img_b: PyReadonlyArray2<'_, u8>,
    preset: Option<&str>,
    use_gpu: Option<bool>,
    patch_size: Option<u32>,
    patch_stride: Option<u32>,
    grad_descent_iterations: Option<u32>,
    finest_scale: Option<u32>,
    coarsest_scale: Option<u32>,
    variational_refinement: Option<bool>,
    variational_jacobi_iterations: Option<u32>,
    variational_outer_iterations_base: Option<u32>,
    variational_alpha: Option<f32>,
    variational_gamma: Option<f32>,
    variational_delta: Option<f32>,
    normalize_patches: Option<bool>,
    gpu_min_pixels: Option<u32>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(Py<numpy::PyArray2<f32>>, Py<numpy::PyArray2<f32>>)> {
    let params = flow_params(
        preset,
        FlowParamOverrides {
            patch_size,
            patch_stride,
            grad_descent_iterations,
            finest_scale,
            coarsest_scale,
            variational_refinement,
            variational_jacobi_iterations,
            variational_outer_iterations_base,
            variational_alpha,
            variational_gamma,
            variational_delta,
            normalize_patches,
            gpu_min_pixels,
        },
    )?;
    let gpu = resolve_gpu(use_gpu)?;

    let gray_a = gray_image("img_a", &img_a)?;
    let gray_b = gray_image("img_b", &img_b)?;

    let flow = run(py, progress.as_deref(), flow_watch(&gray_a), |progress| {
        optical_flow::compute_optical_flow(&gray_a, &gray_b, &params, gpu, progress)
    })?
    .map_err(kernel_err)?;

    let shape = (flow.height() as usize, flow.width() as usize);
    let arr_u = ndarray::Array2::from_shape_vec(shape, flow.u_slice().to_vec())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let arr_v = ndarray::Array2::from_shape_vec(shape, flow.v_slice().to_vec())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    Ok((arr_u.into_pyarray(py).into(), arr_v.into_pyarray(py).into()))
}

/// Compute dense optical flow with an initial flow estimate.
///
/// The initial flow is downsampled into the coarsest pyramid level, and the solver
/// refines from there. Useful when a chained or approximate flow is available.
///
/// Args:
///     img_a: (H, W) uint8 numpy array (grayscale)
///     img_b: (H, W) uint8 numpy array, the same shape as img_a
///     initial_flow_u: (H, W) float32 initial horizontal flow estimate
///     initial_flow_v: (H, W) float32 initial vertical flow estimate
///     preset: "default" (default), "fast", or "high_quality"
///     use_gpu: None (default, auto-detect), True (require GPU), or False (force CPU)
///     patch_size, patch_stride, grad_descent_iterations, finest_scale,
///     coarsest_scale, variational_refinement, variational_jacobi_iterations,
///     variational_outer_iterations_base, variational_alpha, variational_gamma,
///     variational_delta, normalize_patches, gpu_min_pixels: keyword-only
///         overrides of the preset's DIS parameters; None keeps the preset's
///         value. "Python Bindings" in specs/core/features/optical-flow.md
///         gives each one's meaning and range.
///     progress: A ``sfmtool.progress.Progress`` that receives, after each
///         pyramid level, the count of ``pixels`` solved over all the levels.
///         Cancelling it stops the call with ``InterruptedError``. The call
///         runs with the GIL released, and Ctrl+C stops it, raising the
///         signal handler's exception (``KeyboardInterrupt``), with or
///         without a ``progress``: within about 0.1 s, or, for an image of
///         at most 512 x 512 pixels, at the end of a pyramid level. Levels
///         already submitted to the GPU finish first.
///
/// Returns:
///     Tuple of two (H, W) numpy arrays of float32: (flow_u, flow_v)
///     The initial flow's values are not checked: a NaN or infinite one can
///     make the result NaN.
///
/// Raises:
///     TypeError: If an image is not a 2-D uint8 array.
///     ValueError: If the images or the initial flow arrays differ in shape, H
///         or W is 0, the preset is unknown, or a parameter is out of its
///         range for the images.
///     OverflowError: If an integer parameter is negative.
///     RuntimeError: If use_gpu is True and no GPU is available.
///     InterruptedError: If progress is cancelled.
#[pyfunction]
#[pyo3(signature = (img_a, img_b, initial_flow_u, initial_flow_v, preset=None, use_gpu=None, *, patch_size=None, patch_stride=None, grad_descent_iterations=None, finest_scale=None, coarsest_scale=None, variational_refinement=None, variational_jacobi_iterations=None, variational_outer_iterations_base=None, variational_alpha=None, variational_gamma=None, variational_delta=None, normalize_patches=None, gpu_min_pixels=None, progress=None))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn compute_optical_flow_with_init(
    py: Python<'_>,
    img_a: PyReadonlyArray2<'_, u8>,
    img_b: PyReadonlyArray2<'_, u8>,
    initial_flow_u: PyReadonlyArray2<'_, f32>,
    initial_flow_v: PyReadonlyArray2<'_, f32>,
    preset: Option<&str>,
    use_gpu: Option<bool>,
    patch_size: Option<u32>,
    patch_stride: Option<u32>,
    grad_descent_iterations: Option<u32>,
    finest_scale: Option<u32>,
    coarsest_scale: Option<u32>,
    variational_refinement: Option<bool>,
    variational_jacobi_iterations: Option<u32>,
    variational_outer_iterations_base: Option<u32>,
    variational_alpha: Option<f32>,
    variational_gamma: Option<f32>,
    variational_delta: Option<f32>,
    normalize_patches: Option<bool>,
    gpu_min_pixels: Option<u32>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<(Py<numpy::PyArray2<f32>>, Py<numpy::PyArray2<f32>>)> {
    let params = flow_params(
        preset,
        FlowParamOverrides {
            patch_size,
            patch_stride,
            grad_descent_iterations,
            finest_scale,
            coarsest_scale,
            variational_refinement,
            variational_jacobi_iterations,
            variational_outer_iterations_base,
            variational_alpha,
            variational_gamma,
            variational_delta,
            normalize_patches,
            gpu_min_pixels,
        },
    )?;
    let gpu = resolve_gpu(use_gpu)?;

    let gray_a = gray_image("img_a", &img_a)?;
    let gray_b = gray_image("img_b", &img_b)?;
    let (init_w, init_h) = flow_size(
        ["initial_flow_u", "initial_flow_v"],
        &initial_flow_u,
        &initial_flow_v,
    )?;
    let init_u: Vec<f32> = to_contiguous!(initial_flow_u).into_owned();
    let init_v: Vec<f32> = to_contiguous!(initial_flow_v).into_owned();
    let init_flow =
        optical_flow::FlowField::from_split(init_w, init_h, init_u, init_v).map_err(value_err)?;

    let flow = run(py, progress.as_deref(), flow_watch(&gray_a), |progress| {
        optical_flow::compute_optical_flow_with_init(
            &gray_a, &gray_b, &params, &init_flow, gpu, progress,
        )
    })?
    .map_err(kernel_err)?;

    let shape = (flow.height() as usize, flow.width() as usize);
    let arr_u = ndarray::Array2::from_shape_vec(shape, flow.u_slice().to_vec())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let arr_v = ndarray::Array2::from_shape_vec(shape, flow.v_slice().to_vec())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    Ok((arr_u.into_pyarray(py).into(), arr_v.into_pyarray(py).into()))
}

/// Compose two flow fields: result(x) = flow_ab(x) + flow_bc(x + flow_ab(x)).
///
/// The composed field maps points from image A to image C via B.
/// flow_bc is sampled at the advected position using bilinear interpolation.
///
/// Args:
///     flow_ab_u: (H, W) float32 horizontal flow A→B
///     flow_ab_v: (H, W) float32 vertical flow A→B
///     flow_bc_u: (H, W) float32 horizontal flow B→C
///     flow_bc_v: (H, W) float32 vertical flow B→C
///
/// Returns:
///     Tuple of two (H, W) float32 arrays: (flow_ac_u, flow_ac_v). A NaN or
///     infinite flow A→B gives NaN at that pixel.
///
/// Raises:
///     ValueError: If the four arrays differ in shape, or H or W is 0.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn compose_flow(
    py: Python<'_>,
    flow_ab_u: PyReadonlyArray2<'_, f32>,
    flow_ab_v: PyReadonlyArray2<'_, f32>,
    flow_bc_u: PyReadonlyArray2<'_, f32>,
    flow_bc_v: PyReadonlyArray2<'_, f32>,
) -> PyResult<(Py<numpy::PyArray2<f32>>, Py<numpy::PyArray2<f32>>)> {
    let (ab_w, ab_h) = flow_size(["flow_ab_u", "flow_ab_v"], &flow_ab_u, &flow_ab_v)?;
    let (bc_w, bc_h) = flow_size(["flow_bc_u", "flow_bc_v"], &flow_bc_u, &flow_bc_v)?;

    // Borrow flow data directly from numpy arrays (zero-copy)
    let ab_u = to_contiguous!(flow_ab_u);
    let ab_v = to_contiguous!(flow_ab_v);
    let bc_u = to_contiguous!(flow_bc_u);
    let bc_v = to_contiguous!(flow_bc_v);

    let ref_ab =
        optical_flow::FlowFieldRef::from_slices(ab_w, ab_h, &ab_u, &ab_v).map_err(value_err)?;
    let ref_bc =
        optical_flow::FlowFieldRef::from_slices(bc_w, bc_h, &bc_u, &bc_v).map_err(value_err)?;

    let result = py
        .detach(|| optical_flow::compose_flow_ref(&ref_ab, &ref_bc))
        .map_err(value_err)?;

    let shape = (result.height() as usize, result.width() as usize);
    let arr_u = ndarray::Array2::from_shape_vec(shape, result.u_slice().to_vec())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let arr_v = ndarray::Array2::from_shape_vec(shape, result.v_slice().to_vec())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    Ok((arr_u.into_pyarray(py).into(), arr_v.into_pyarray(py).into()))
}

/// Advect 2D points through a flow field using bilinear interpolation.
///
/// Args:
///     points: (N, 2) numpy array of (x, y) float32
///     flow_u: (H, W) numpy array of float32 (horizontal displacements)
///     flow_v: (H, W) numpy array of float32 (vertical displacements)
///
/// Returns:
///     (N, 2) numpy array of advected (x, y) float32; N may be 0. A point
///     outside the field moves by the flow of the nearest edge pixel, and one
///     with a NaN or infinite coordinate comes out NaN.
///
/// Raises:
///     ValueError: If points is not (N, 2), flow_u and flow_v differ in
///         shape, or H or W is 0.
#[pyfunction]
pub fn advect_points(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f32>,
    flow_u: PyReadonlyArray2<'_, f32>,
    flow_v: PyReadonlyArray2<'_, f32>,
) -> PyResult<Py<numpy::PyArray2<f32>>> {
    let (w, h) = flow_size(["flow_u", "flow_v"], &flow_u, &flow_v)?;

    let points_shape = points.shape();
    if points_shape.len() != 2 || points_shape[1] != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "points must have shape (N, 2)",
        ));
    }

    // Borrow flow data directly from numpy arrays (zero-copy)
    let u_slice = to_contiguous!(flow_u);
    let v_slice = to_contiguous!(flow_v);
    let flow_ref =
        optical_flow::FlowFieldRef::from_slices(w, h, &u_slice, &v_slice).map_err(value_err)?;

    // Borrow points directly from numpy (zero-copy); reinterpret as (f32, f32) pairs
    let n = points_shape[0];
    let points_slice = to_contiguous!(points);
    // Safety: (f32, f32) has the same layout as [f32; 2] with no padding
    let point_pairs: &[(f32, f32)] =
        unsafe { std::slice::from_raw_parts(points_slice.as_ptr().cast(), n) };

    let advected = py.detach(|| flow_ref.advect_points(point_pairs));

    let mut result = Vec::with_capacity(n * 2);
    for (x, y) in advected {
        result.push(x);
        result.push(y);
    }

    let array = ndarray::Array2::from_shape_vec((n, 2), result)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    Ok(array.into_pyarray(py).into())
}

/// Compute dense optical flow with per-stage timing breakdown.
///
/// Takes the arguments of ``compute_optical_flow`` and raises its errors.
///
/// Returns a dict with timing info for each pipeline stage:
///   - pyramid_build: time to build Gaussian pyramids (seconds)
///   - dis_total: total DIS inverse search + densification time (seconds)
///   - variational_total: total variational refinement time (seconds)
///   - upsample_total: total flow upsampling time (seconds)
///   - total: total wall-clock time (seconds)
///   - levels_processed: number of pyramid levels processed
///   - per_level: list of (scale, width, height, dis_time, var_time) tuples
///   - flow_u, flow_v: the computed flow arrays
#[pyfunction]
#[pyo3(signature = (img_a, img_b, preset=None, use_gpu=None, *, patch_size=None, patch_stride=None, grad_descent_iterations=None, finest_scale=None, coarsest_scale=None, variational_refinement=None, variational_jacobi_iterations=None, variational_outer_iterations_base=None, variational_alpha=None, variational_gamma=None, variational_delta=None, normalize_patches=None, gpu_min_pixels=None, progress=None))]
#[allow(clippy::too_many_arguments)]
pub fn compute_optical_flow_timed(
    py: Python<'_>,
    img_a: PyReadonlyArray2<'_, u8>,
    img_b: PyReadonlyArray2<'_, u8>,
    preset: Option<&str>,
    use_gpu: Option<bool>,
    patch_size: Option<u32>,
    patch_stride: Option<u32>,
    grad_descent_iterations: Option<u32>,
    finest_scale: Option<u32>,
    coarsest_scale: Option<u32>,
    variational_refinement: Option<bool>,
    variational_jacobi_iterations: Option<u32>,
    variational_outer_iterations_base: Option<u32>,
    variational_alpha: Option<f32>,
    variational_gamma: Option<f32>,
    variational_delta: Option<f32>,
    normalize_patches: Option<bool>,
    gpu_min_pixels: Option<u32>,
    progress: Option<PyRef<'_, PyProgress>>,
) -> PyResult<Py<PyAny>> {
    let params = flow_params(
        preset,
        FlowParamOverrides {
            patch_size,
            patch_stride,
            grad_descent_iterations,
            finest_scale,
            coarsest_scale,
            variational_refinement,
            variational_jacobi_iterations,
            variational_outer_iterations_base,
            variational_alpha,
            variational_gamma,
            variational_delta,
            normalize_patches,
            gpu_min_pixels,
        },
    )?;
    let gpu = resolve_gpu(use_gpu)?;

    let gray_a = gray_image("img_a", &img_a)?;
    let gray_b = gray_image("img_b", &img_b)?;

    let (flow, timing) = run(py, progress.as_deref(), flow_watch(&gray_a), |progress| {
        optical_flow::compute_optical_flow_timed(&gray_a, &gray_b, &params, gpu, progress)
    })?
    .map_err(kernel_err)?;

    let shape = (flow.height() as usize, flow.width() as usize);
    let arr_u = ndarray::Array2::from_shape_vec(shape, flow.u_slice().to_vec())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
    let arr_v = ndarray::Array2::from_shape_vec(shape, flow.v_slice().to_vec())
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;

    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("pyramid_build", timing.pyramid_build)?;
    dict.set_item("dis_total", timing.dis_total)?;
    dict.set_item("variational_total", timing.variational_total)?;
    dict.set_item("upsample_total", timing.upsample_total)?;
    dict.set_item("total", timing.total)?;
    dict.set_item("levels_processed", timing.levels_processed)?;

    let per_level: Vec<(u32, u32, u32, f64, f64)> = timing.per_level;
    dict.set_item("per_level", per_level)?;

    dict.set_item("flow_u", arr_u.into_pyarray(py))?;
    dict.set_item("flow_v", arr_v.into_pyarray(py))?;

    Ok(dict.into())
}

/// The keyword-only overrides of a `DisFlowParams`' fields that the flow
/// functions take, each named as the field it sets; `None` keeps the value it is
/// applied to. The core checks the values that result.
struct FlowParamOverrides {
    patch_size: Option<u32>,
    patch_stride: Option<u32>,
    grad_descent_iterations: Option<u32>,
    finest_scale: Option<u32>,
    coarsest_scale: Option<u32>,
    variational_refinement: Option<bool>,
    variational_jacobi_iterations: Option<u32>,
    variational_outer_iterations_base: Option<u32>,
    variational_alpha: Option<f32>,
    variational_gamma: Option<f32>,
    variational_delta: Option<f32>,
    normalize_patches: Option<bool>,
    gpu_min_pixels: Option<u32>,
}

impl FlowParamOverrides {
    /// `params` with each override that is given in place of its field.
    fn apply(self, mut params: optical_flow::DisFlowParams) -> optical_flow::DisFlowParams {
        let FlowParamOverrides {
            patch_size,
            patch_stride,
            grad_descent_iterations,
            finest_scale,
            coarsest_scale,
            variational_refinement,
            variational_jacobi_iterations,
            variational_outer_iterations_base,
            variational_alpha,
            variational_gamma,
            variational_delta,
            normalize_patches,
            gpu_min_pixels,
        } = self;
        params.patch_size = patch_size.unwrap_or(params.patch_size);
        params.patch_stride = patch_stride.unwrap_or(params.patch_stride);
        params.grad_descent_iterations =
            grad_descent_iterations.unwrap_or(params.grad_descent_iterations);
        params.finest_scale = finest_scale.or(params.finest_scale);
        params.coarsest_scale = coarsest_scale.or(params.coarsest_scale);
        params.variational_refinement =
            variational_refinement.unwrap_or(params.variational_refinement);
        params.variational_jacobi_iterations =
            variational_jacobi_iterations.unwrap_or(params.variational_jacobi_iterations);
        params.variational_outer_iterations_base =
            variational_outer_iterations_base.unwrap_or(params.variational_outer_iterations_base);
        params.variational_alpha = variational_alpha.unwrap_or(params.variational_alpha);
        params.variational_gamma = variational_gamma.unwrap_or(params.variational_gamma);
        params.variational_delta = variational_delta.unwrap_or(params.variational_delta);
        params.normalize_patches = normalize_patches.unwrap_or(params.normalize_patches);
        params.gpu_min_pixels = gpu_min_pixels.unwrap_or(params.gpu_min_pixels);
        params
    }
}

/// The preset's `DisFlowParams` with `overrides` applied.
fn flow_params(
    preset: Option<&str>,
    overrides: FlowParamOverrides,
) -> PyResult<optical_flow::DisFlowParams> {
    let params = match preset.unwrap_or("default") {
        "fast" => optical_flow::DisFlowParams::fast(),
        "default" => optical_flow::DisFlowParams::default_quality(),
        "high_quality" => optical_flow::DisFlowParams::high_quality(),
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unknown preset '{}'. Use 'fast', 'default', or 'high_quality'.",
                other
            )))
        }
    };
    Ok(overrides.apply(params))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_available, m)?)?;
    m.add_function(wrap_pyfunction!(matcher_image_to_gray, m)?)?;
    m.add_function(wrap_pyfunction!(compute_optical_flow, m)?)?;
    m.add_function(wrap_pyfunction!(compute_optical_flow_timed, m)?)?;
    m.add_function(wrap_pyfunction!(compute_optical_flow_with_init, m)?)?;
    m.add_function(wrap_pyfunction!(compose_flow, m)?)?;
    m.add_function(wrap_pyfunction!(advect_points, m)?)?;
    Ok(())
}
