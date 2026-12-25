// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python wrapper for [`sfmtool_core::spherical::per_tile_source_stack::PerSphericalTileSourceStack`].

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::spherical::per_tile_source_stack::{BuildParams, PerSphericalTileSourceStack};

use crate::flow::warp::extract_image_u8;
use crate::geometry::camera_intrinsics::PyCameraIntrinsics;
use crate::geometry::rot_quaternion::PyRotQuaternion;
use crate::helpers::{kernel_err, value_err};
use crate::progress::{run, PyProgress, Watch};
use crate::spherical::tile_rig::PySphericalTileRig;

/// Internal storage: dispatches between u8, f16, and f32 underlying stacks.
pub(crate) enum Inner {
    U8(PerSphericalTileSourceStack<u8>),
    F16(PerSphericalTileSourceStack<half::f16>),
    F32(PerSphericalTileSourceStack<f32>),
}

/// Per-spherical-tile source patch stack: for each tile of a
/// [`sfmtool_core::spherical::tile_rig::SphericalTileRig`], holds the ordered
/// list of contributing source images and their per-source pyramids of warped
/// patches in the tile's local pinhole frame. See ``specs/core/spherical/per-spherical-tile-source-stack.md``.
///
/// Pixel storage is selected at build time via ``dtype``:
///
/// - ``"uint8"`` (default) — compact, what NCC / GPU-byte-texture consumers
///   want. Rejected by :meth:`primary_consensus_atlas` and
///   :func:`refine_photometric_ransac` because Step 1's gamma exponentiation
///   needs a floating-point representation.
/// - ``"float16"`` — half-precision; 2× memory cut over ``"float32"`` with
///   ~3 decimal digits of precision (plenty for u8-range source values).
///   Accepted everywhere ``"float32"`` is.
/// - ``"float32"`` — autodiff-ready, exact box-filter arithmetic.
///
/// All three preserve the source's 0-255 range (so a u8 value `v` reads back
/// as the storage type's representation of `v`, not `v / 255.0`).
#[pyclass(name = "PerSphericalTileSourceStack", module = "sfmtool.spherical")]
pub struct PyPerSphericalTileSourceStack {
    pub(crate) inner: Inner,
}

#[pymethods]
impl PyPerSphericalTileSourceStack {
    /// Build a rotation-only stack for ``rig`` and ``sources``.
    ///
    /// ``rig.patch_size`` must already be a power of two — call
    /// ``rig.set_patch_size(rig.patch_size`` next-power-of-two ``)`` first if
    /// not.
    ///
    /// Args:
    ///     rig: The :class:`SphericalTileRig`.
    ///     sources: Iterable of ``(CameraIntrinsics, RotQuaternion,
    ///         numpy.ndarray)`` tuples. Each rotation is the source camera's
    ///         ``R_src_from_world``. Each image is ``HxW`` (gray) or
    ///         ``HxWxC`` (RGB / RGBA) ``uint8``; all sources must share a
    ///         channel count.
    ///     max_in_flight_sources: Reserved for future parallel-source
    ///         chunking. Currently a no-op.
    ///     dtype: Pixel storage type — ``"uint8"`` (default), ``"float16"``,
    ///         or ``"float32"``. All three preserve 0–255 range. ``"float16"``
    ///         halves memory vs ``"float32"`` while still being accepted by
    ///         :meth:`primary_consensus_atlas` and the photometric RANSAC.
    ///     progress: A ``sfmtool.progress.Progress`` the call reports through:
    ///         the count of ``sources`` warped, after each source. Cancelling it
    ///         stops the call with ``InterruptedError``. The work runs with the
    ///         GIL released on a thread of its own, so Ctrl+C stops it within
    ///         about 50 ms, raising the signal handler's exception
    ///         (``KeyboardInterrupt``), with or without a ``progress``.
    ///
    /// Returns:
    ///     A populated :class:`PerSphericalTileSourceStack`.
    #[staticmethod]
    #[pyo3(signature = (rig, sources, max_in_flight_sources = None, dtype = "uint8", progress = None))]
    fn build_rotation_only(
        py: Python<'_>,
        rig: &PySphericalTileRig,
        sources: &Bound<'_, PyAny>,
        max_in_flight_sources: Option<usize>,
        dtype: &str,
        progress: Option<PyRef<'_, PyProgress>>,
    ) -> PyResult<Self> {
        let parsed = parse_sources(sources)?;
        let params = BuildParams {
            max_in_flight_sources,
        };
        let inner = match dtype {
            "uint8" | "u8" => {
                let stack = run(py, progress.as_deref(), Watch::Polled, |progress| {
                    PerSphericalTileSourceStack::<u8>::build_rotation_only(
                        &rig.inner, &parsed, &params, progress,
                    )
                })?
                .map_err(kernel_err)?;
                Inner::U8(stack)
            }
            "float16" | "f16" | "half" => {
                let stack = run(py, progress.as_deref(), Watch::Polled, |progress| {
                    PerSphericalTileSourceStack::<half::f16>::build_rotation_only(
                        &rig.inner, &parsed, &params, progress,
                    )
                })?
                .map_err(kernel_err)?;
                Inner::F16(stack)
            }
            "float32" | "f32" => {
                let stack = run(py, progress.as_deref(), Watch::Polled, |progress| {
                    PerSphericalTileSourceStack::<f32>::build_rotation_only(
                        &rig.inner, &parsed, &params, progress,
                    )
                })?
                .map_err(kernel_err)?;
                Inner::F32(stack)
            }
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "dtype must be 'uint8', 'float16', or 'float32', got {other:?}"
                )));
            }
        };
        Ok(Self { inner })
    }

    /// Pixel storage dtype — ``"uint8"``, ``"float16"``, or ``"float32"``.
    #[getter]
    fn dtype(&self) -> &'static str {
        match &self.inner {
            Inner::U8(_) => "uint8",
            Inner::F16(_) => "float16",
            Inner::F32(_) => "float32",
        }
    }

    /// Number of tiles (mirrors the rig's tile count).
    #[getter]
    fn n_tiles(&self) -> usize {
        match &self.inner {
            Inner::U8(s) => s.n_tiles(),
            Inner::F16(s) => s.n_tiles(),
            Inner::F32(s) => s.n_tiles(),
        }
    }

    fn __len__(&self) -> usize {
        self.n_tiles()
    }

    /// Side length of level 0 across every tile (= ``rig.patch_size`` at
    /// build time). Always a power of two.
    #[getter]
    fn base_patch_size(&self) -> u32 {
        match &self.inner {
            Inner::U8(s) => s.base_patch_size(),
            Inner::F16(s) => s.base_patch_size(),
            Inner::F32(s) => s.base_patch_size(),
        }
    }

    /// Number of pyramid levels (= ``log2(base_patch_size) + 1``).
    #[getter]
    fn pyramid_levels(&self) -> u32 {
        match &self.inner {
            Inner::U8(s) => s.pyramid_levels(),
            Inner::F16(s) => s.pyramid_levels(),
            Inner::F32(s) => s.pyramid_levels(),
        }
    }

    /// Channel count (uniform across all tiles, sources, and levels).
    #[getter]
    fn channels(&self) -> u32 {
        match &self.inner {
            Inner::U8(s) => s.channels(),
            Inner::F16(s) => s.channels(),
            Inner::F32(s) => s.channels(),
        }
    }

    /// Total CSR row count summed across all tiles.
    #[getter]
    fn total_contrib_rows(&self) -> usize {
        match &self.inner {
            Inner::U8(s) => s.total_contrib_rows(),
            Inner::F16(s) => s.total_contrib_rows(),
            Inner::F32(s) => s.total_contrib_rows(),
        }
    }

    /// Number of contributing sources for tile ``tile_idx``.
    fn n_contributors(&self, tile_idx: usize) -> PyResult<usize> {
        self.check_tile_idx(tile_idx)?;
        Ok(match &self.inner {
            Inner::U8(s) => s.n_contributors(tile_idx),
            Inner::F16(s) => s.n_contributors(tile_idx),
            Inner::F32(s) => s.n_contributors(tile_idx),
        })
    }

    /// Source-list indices for tile ``tile_idx`` (sorted ascending), as a
    /// 1-D ``uint32`` numpy array.
    fn src_indices_for_tile<'py>(&self, py: Python<'py>, tile_idx: usize) -> PyResult<Py<PyAny>> {
        self.check_tile_idx(tile_idx)?;
        let data: Vec<u32> = match &self.inner {
            Inner::U8(s) => s.src_indices_for_tile(tile_idx).to_vec(),
            Inner::F16(s) => s.src_indices_for_tile(tile_idx).to_vec(),
            Inner::F32(s) => s.src_indices_for_tile(tile_idx).to_vec(),
        };
        Ok(PyArray1::from_vec(py, data).into_any().unbind())
    }

    /// Side length (pixels per side) of pyramid level ``level`` (same for
    /// every tile).
    fn level_size(&self, level: usize) -> PyResult<u32> {
        self.check_level_idx(level)?;
        Ok(match &self.inner {
            Inner::U8(s) => s.level(level).size,
            Inner::F16(s) => s.level(level).size,
            Inner::F32(s) => s.level(level).size,
        })
    }

    /// Tile ``tile_idx``'s patches at pyramid ``level``, as a
    /// ``(n_contributors, size, size, channels)`` numpy array (rank 3 if
    /// ``channels == 1``). Dtype matches the stack's :attr:`dtype`.
    fn patches_for_tile<'py>(
        &self,
        py: Python<'py>,
        tile_idx: usize,
        level: usize,
    ) -> PyResult<Py<PyAny>> {
        self.check_tile_idx(tile_idx)?;
        self.check_level_idx(level)?;
        let (s, c) = self.size_and_channels(level);
        match &self.inner {
            Inner::U8(stack) => {
                let n = stack.n_contributors(tile_idx);
                let data = stack.patches_for_tile(tile_idx, level).to_vec();
                reshape_patch_array(py, data, n, s, c)
            }
            Inner::F16(stack) => {
                let n = stack.n_contributors(tile_idx);
                let data = stack.patches_for_tile(tile_idx, level).to_vec();
                reshape_patch_array(py, data, n, s, c)
            }
            Inner::F32(stack) => {
                let n = stack.n_contributors(tile_idx);
                let data = stack.patches_for_tile(tile_idx, level).to_vec();
                reshape_patch_array(py, data, n, s, c)
            }
        }
    }

    /// Tile ``tile_idx``'s valid masks at pyramid ``level``, as a
    /// ``(n_contributors, size, size)`` ``bool`` numpy array.
    fn valid_for_tile<'py>(
        &self,
        py: Python<'py>,
        tile_idx: usize,
        level: usize,
    ) -> PyResult<Py<PyAny>> {
        self.check_tile_idx(tile_idx)?;
        self.check_level_idx(level)?;
        let (s, _c) = self.size_and_channels(level);
        let data: Vec<u8> = match &self.inner {
            Inner::U8(stack) => stack.valid_for_tile(tile_idx, level).to_vec(),
            Inner::F16(stack) => stack.valid_for_tile(tile_idx, level).to_vec(),
            Inner::F32(stack) => stack.valid_for_tile(tile_idx, level).to_vec(),
        };
        let n = data.len() / (s * s).max(1);
        valid_array_to_bool(py, data, n, s)
    }

    /// Whole-level patches buffer at ``level``, as a
    /// ``(total_contrib_rows, size, size, channels)`` numpy array. Dtype
    /// matches the stack's :attr:`dtype`.
    fn level_patches<'py>(&self, py: Python<'py>, level: usize) -> PyResult<Py<PyAny>> {
        self.check_level_idx(level)?;
        let (s, c) = self.size_and_channels(level);
        match &self.inner {
            Inner::U8(stack) => {
                let n = stack.total_contrib_rows();
                let data = stack.level_patches(level).to_vec();
                reshape_patch_array(py, data, n, s, c)
            }
            Inner::F16(stack) => {
                let n = stack.total_contrib_rows();
                let data = stack.level_patches(level).to_vec();
                reshape_patch_array(py, data, n, s, c)
            }
            Inner::F32(stack) => {
                let n = stack.total_contrib_rows();
                let data = stack.level_patches(level).to_vec();
                reshape_patch_array(py, data, n, s, c)
            }
        }
    }

    /// Whole-level valid buffer at ``level``, as a
    /// ``(total_contrib_rows, size, size)`` ``bool`` numpy array.
    fn level_valid<'py>(&self, py: Python<'py>, level: usize) -> PyResult<Py<PyAny>> {
        self.check_level_idx(level)?;
        let (s, _c) = self.size_and_channels(level);
        let data: Vec<u8> = match &self.inner {
            Inner::U8(stack) => stack.level_valid(level).to_vec(),
            Inner::F16(stack) => stack.level_valid(level).to_vec(),
            Inner::F32(stack) => stack.level_valid(level).to_vec(),
        };
        let n = data.len() / (s * s).max(1);
        valid_array_to_bool(py, data, n, s)
    }

    /// CSR offsets, length ``n_tiles + 1``. Tile ``t``'s rows are
    /// ``tile_offsets[t]:tile_offsets[t + 1]``. ``uint32``.
    fn tile_offsets<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        let data: Vec<u32> = match &self.inner {
            Inner::U8(s) => s.tile_offsets().to_vec(),
            Inner::F16(s) => s.tile_offsets().to_vec(),
            Inner::F32(s) => s.tile_offsets().to_vec(),
        };
        PyArray1::from_vec(py, data).into_any().unbind()
    }

    /// Per-row tile index, length ``total_contrib_rows``. ``uint32``.
    fn tile_id<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        let data: Vec<u32> = match &self.inner {
            Inner::U8(s) => s.tile_id().to_vec(),
            Inner::F16(s) => s.tile_id().to_vec(),
            Inner::F32(s) => s.tile_id().to_vec(),
        };
        PyArray1::from_vec(py, data).into_any().unbind()
    }

    /// Per-row source index, length ``total_contrib_rows``. ``uint32``.
    fn src_id<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        let data: Vec<u32> = match &self.inner {
            Inner::U8(s) => s.src_id().to_vec(),
            Inner::F16(s) => s.src_id().to_vec(),
            Inner::F32(s) => s.src_id().to_vec(),
        };
        PyArray1::from_vec(py, data).into_any().unbind()
    }

    /// Build a per-tile consensus atlas from a photometric-RANSAC primary
    /// mask.
    ///
    /// For each tile, the rows whose ``primary_mask`` entry is ``True`` are
    /// reduced to a single patch by per-pixel, per-channel median; pixels
    /// whose ``valid`` flag is zero are excluded. Tiles with empty primary
    /// clusters and pixels whose contributors are all invalid are filled
    /// with ``NaN``. Trailing atlas slots (where ``n_tiles`` doesn't fill
    /// the ``atlas_cols × atlas_rows`` grid) are also ``NaN``.
    ///
    /// Operates on level 0 (full base patch resolution).
    ///
    /// Args:
    ///     rig: The :class:`SphericalTileRig` the stack was built from.
    ///         Tile count and patch size must match the stack.
    ///     primary_mask: 1-D ``bool`` array of length
    ///         ``total_contrib_rows`` (e.g. from
    ///         :class:`RansacPhotometricOutput.primary_mask`).
    ///
    /// Returns:
    ///     ``(atlas_h, atlas_w, channels)`` ``float32`` array (or
    ///     ``(atlas_h, atlas_w)`` when ``channels == 1``) suitable for
    ///     passing to :meth:`SphericalTileRig.resample_atlas`.
    ///
    /// Raises:
    ///     ValueError: If the stack is uint8-backed, or any input length
    ///         doesn't match the stack/rig.
    fn primary_consensus_atlas<'py>(
        &self,
        py: Python<'py>,
        rig: &PySphericalTileRig,
        primary_mask: PyReadonlyArray1<'_, bool>,
    ) -> PyResult<Py<PyAny>> {
        let mask_vec: Vec<bool> = to_contiguous!(primary_mask).into_owned();
        let (atlas, channels) = match &self.inner {
            Inner::F16(stack) => {
                let atlas = py
                    .detach(|| stack.primary_consensus_atlas(&rig.inner, &mask_vec))
                    .map_err(value_err)?;
                (atlas, stack.channels() as usize)
            }
            Inner::F32(stack) => {
                let atlas = py
                    .detach(|| stack.primary_consensus_atlas(&rig.inner, &mask_vec))
                    .map_err(value_err)?;
                (atlas, stack.channels() as usize)
            }
            Inner::U8(_) => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "primary_consensus_atlas requires a float16- or float32-backed stack; \
                     rebuild via PerSphericalTileSourceStack.build_rotation_only(\
                     ..., dtype=\"float16\" | \"float32\")",
                ));
            }
        };
        let (atlas_w, atlas_h) = rig.inner.atlas_size();
        let arr = if channels == 1 {
            PyArray1::from_vec(py, atlas)
                .reshape([atlas_h as usize, atlas_w as usize])?
                .into_any()
                .unbind()
        } else {
            PyArray1::from_vec(py, atlas)
                .reshape([atlas_h as usize, atlas_w as usize, channels])?
                .into_any()
                .unbind()
        };
        Ok(arr)
    }
}

impl PyPerSphericalTileSourceStack {
    fn check_tile_idx(&self, tile_idx: usize) -> PyResult<()> {
        let n = self.n_tiles();
        if tile_idx >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "tile_idx {tile_idx} out of range (n_tiles = {n})"
            )));
        }
        Ok(())
    }

    fn check_level_idx(&self, level: usize) -> PyResult<()> {
        let pl = self.pyramid_levels() as usize;
        if level >= pl {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "level {level} out of range (pyramid_levels = {pl})"
            )));
        }
        Ok(())
    }

    fn size_and_channels(&self, level: usize) -> (usize, usize) {
        match &self.inner {
            Inner::U8(s) => (s.level(level).size as usize, s.channels() as usize),
            Inner::F16(s) => (s.level(level).size as usize, s.channels() as usize),
            Inner::F32(s) => (s.level(level).size as usize, s.channels() as usize),
        }
    }
}

/// Reshape a flat patch buffer to ``(n, size, size, channels)``, dropping
/// the channel axis when ``channels == 1``.
fn reshape_patch_array<'py, T: numpy::Element>(
    py: Python<'py>,
    data: Vec<T>,
    n: usize,
    size: usize,
    channels: usize,
) -> PyResult<Py<PyAny>> {
    let arr = if channels == 1 {
        PyArray1::from_vec(py, data)
            .reshape([n, size, size])?
            .into_any()
            .unbind()
    } else {
        PyArray1::from_vec(py, data)
            .reshape([n, size, size, channels])?
            .into_any()
            .unbind()
    };
    Ok(arr)
}

/// Reshape a flat ``{0, 1}`` u8 buffer to ``(n, size, size)`` and view as
/// ``bool``.
fn valid_array_to_bool<'py>(
    py: Python<'py>,
    data: Vec<u8>,
    n: usize,
    size: usize,
) -> PyResult<Py<PyAny>> {
    let arr_u8: Bound<'py, numpy::PyArray3<u8>> =
        PyArray1::from_vec(py, data).reshape([n, size, size])?;
    let np = py.import("numpy")?;
    let bool_dtype = np.getattr("bool_")?;
    let arr_bool = arr_u8.into_any().call_method1("view", (bool_dtype,))?;
    Ok(arr_bool.unbind())
}

/// Parse a Python iterable of ``(CameraIntrinsics, RotQuaternion,
/// numpy.ndarray)`` tuples into the Rust slice the builder expects.
pub(crate) fn parse_sources(
    obj: &Bound<'_, PyAny>,
) -> PyResult<
    Vec<(
        sfmtool_core::CameraIntrinsics,
        sfmtool_core::RotQuaternion,
        ImageU8,
    )>,
> {
    let mut out = Vec::new();
    for (i, item) in obj.try_iter()?.enumerate() {
        let item = item?;
        let tup: Bound<'_, PyTuple> = item.cast_into::<PyTuple>().map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "each source must be a (CameraIntrinsics, RotQuaternion, ndarray) tuple",
            )
        })?;
        if tup.len() != 3 {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "each source tuple must have exactly 3 elements",
            ));
        }
        let cam: PyRef<'_, PyCameraIntrinsics> = tup.get_item(0)?.extract()?;
        let rot: PyRef<'_, PyRotQuaternion> = tup.get_item(1)?.extract()?;
        let img = extract_image_u8(&format!("the image of source {i}"), &tup.get_item(2)?)?;
        out.push((cam.inner.clone(), rot.inner.clone(), img));
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPerSphericalTileSourceStack>()?;
    Ok(())
}
