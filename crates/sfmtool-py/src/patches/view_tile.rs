// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `OrientedPatch.render_view_tile`: one view's `R×R` tile of a patch, flat
//! or through a measured patch's surface, with the per-view readings the
//! reference-view rule takes on it.

use numpy::{IntoPyArray, PyArray2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use sfmtool_core::camera::{Gamma, TiledPhotograph};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::patch::stored_bitmap::render_observation_tile;
use sfmtool_core::progress::Progress;

use super::args::parse_sampler;
use super::bitmap_surface::PyBitmapSurface;
use super::oriented_patch::PyOrientedPatch;
use super::views::{check_image_matches_camera, PyImagePyramidSet};
use crate::flow::warp::extract_image_u8;
use crate::geometry::rigid_transform::PyRigidTransform;
use crate::PyCameraIntrinsics;

/// The largest tile side `render_view_tile` renders.
///
/// The tile, its validity mask and the warp map behind them all grow with
/// `R²`, and a stored patch bitmap is a few tens of samples on a side, so a
/// side past this is a mistake in the call rather than a tile anyone reads.
pub(super) const MAX_VIEW_TILE_RESOLUTION: usize = 1024;

#[pymethods]
impl PyOrientedPatch {
    /// Render this patch's ``R×R`` tile in one view, as the bench renders each
    /// observation's tile and as every stored patch bitmap is rendered, and
    /// read the per-view measurements the reference-view rule takes on it.
    ///
    /// The patch is re-anchored on ``keypoint`` first, when one is given, so
    /// its centre projects onto it; the tile is rendered with the sampler the
    /// sampler rule picks from that patch frame's Jacobian at ``resolution``
    /// (``sampler="per_view"``), or with the one sampler named. A sample the
    /// warp cannot place on the photograph is black and marked invalid.
    ///
    /// With ``surface``, the tile is the observation's tile through a measured
    /// patch's surface, as a measured point's stored bitmap and observation
    /// readings are rendered: each sample is the photograph where its place on
    /// the surface projects, the sampler is picked from that mapping's
    /// Jacobian, and a sample at an excluded texel or at one the surface's
    /// visibility bits mark unseen is black and invalid, as one off the
    /// photograph is. ``coverage`` is then the share of valid samples among
    /// those at included texels. ``None`` renders the flat tile, the tile of
    /// an unmeasured patch, byte for byte.
    ///
    /// Args:
    ///     camera: The view's intrinsics.
    ///     cam_from_world: The view's pose.
    ///     image: The view's photograph, an ``HxW`` or ``HxWxC`` uint8 array
    ///         matching the camera's size, or an :class:`ImagePyramidSet`
    ///         with ``image_index`` naming the view in it.
    ///     image_index: The view's index in ``image`` when that is an
    ///         :class:`ImagePyramidSet`; given with a plain array, it is
    ///         refused.
    ///     keypoint: The observation's pixel ``(x, y)`` to anchor on, finite,
    ///         or ``None`` to render the patch where it is.
    ///     resolution: ``R``, the tile's side, from 2 to 1024.
    ///     sampler: ``"per_view"`` (default), ``"bilinear_mip"``,
    ///         ``"bilinear"`` or ``"anisotropic"``.
    ///     surface: The :class:`BitmapSurface` the tile follows, from
    ///         :meth:`BitmapSurface.of_observation` or
    ///         :meth:`BitmapSurface.of_new_observation`, or ``None`` (the
    ///         default) for the flat tile. A render at another resolution than
    ///         the surface's ``R`` reads the surface at each sample's patch
    ///         coordinates.
    ///
    /// Returns:
    ///     A dict: ``samples`` the ``(R, R, C)`` uint8 tile (``C`` the
    ///     photograph's channels); ``valid`` the ``(R, R)`` bool array of the
    ///     samples that carry image data; ``sampler`` the sampler's name;
    ///     ``coverage`` the share of valid samples (with ``surface``, of the
    ///     samples at included texels); ``clipped_share`` the share
    ///     of the photograph's pixels inside the tile's outline that are
    ///     255 in any colour channel (``None`` when no sample lands on the
    ///     photograph); ``viewing_angle_deg`` and ``tilt_direction_deg``, the
    ///     angle between the patch's normal and the direction to the camera
    ///     and the direction in the patch's plane, from ``u`` towards ``v``,
    ///     the ray from the camera leans along (``None`` for a view within
    ///     0.1 degrees of facing the patch); ``jacobian`` the ``(2, 2)`` image
    ///     px per grid px at the tile's centre, or ``None``; and ``patch_frame``
    ///     the :class:`OrientedPatch` the tile was rendered through.
    ///
    /// Raises:
    ///     ValueError: ``resolution`` is outside 2 to 1024, ``keypoint`` is
    ///         not finite, ``image_index`` is missing for an
    ///         :class:`ImagePyramidSet` or given for a plain array, or the
    ///         photograph's size does not match the camera's.
    ///     IndexError: ``image_index`` is past the set's images.
    ///     RuntimeError: a read of the photograph failed, which a photograph
    ///         in memory never does.
    // This is a Python docstring (rendered by `help()`), not Rust prose: its
    // indented `Args:` / `Returns:` continuation paragraphs read as Markdown
    // indented code blocks, which rustdoc then tries to parse as Rust.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        camera,
        cam_from_world,
        image,
        *,
        image_index=None,
        keypoint=None,
        resolution=24,
        sampler="per_view",
        surface=None,
    ))]
    fn render_view_tile<'py>(
        &self,
        py: Python<'py>,
        camera: &PyCameraIntrinsics,
        cam_from_world: &PyRigidTransform,
        image: &Bound<'py, PyAny>,
        image_index: Option<usize>,
        keypoint: Option<[f64; 2]>,
        resolution: usize,
        sampler: &str,
        surface: Option<PyRef<'py, PyBitmapSurface>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if !(2..=MAX_VIEW_TILE_RESOLUTION).contains(&resolution) {
            return Err(PyValueError::new_err(format!(
                "resolution must be in 2..={MAX_VIEW_TILE_RESOLUTION}, got {resolution}"
            )));
        }
        if let Some(k) = keypoint {
            if !k.iter().all(|c| c.is_finite()) {
                return Err(PyValueError::new_err(format!(
                    "keypoint must be finite, got ({}, {})",
                    k[0], k[1]
                )));
            }
        }
        let choice = parse_sampler(sampler)?;
        let built: TiledPhotograph;
        let shared;
        let source: &TiledPhotograph = if let Ok(set) = image.cast::<PyImagePyramidSet>() {
            let index = image_index.ok_or_else(|| {
                PyValueError::new_err("an ImagePyramidSet needs image_index to name the view")
            })?;
            shared = std::sync::Arc::clone(&set.get().pyramids);
            shared.get(index).ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "image_index {index} is past the set's {} images",
                    shared.len()
                ))
            })?
        } else {
            // A plain array is the one photograph; an index into it would be
            // ignored, which hides a caller that meant to pass a set.
            if let Some(index) = image_index {
                return Err(PyValueError::new_err(format!(
                    "image_index {index} names a view of an ImagePyramidSet, but image is a \
                     single photograph; pass the set, or leave image_index out"
                )));
            }
            let image = extract_image_u8("image", image)?;
            built = py.detach(|| TiledPhotograph::from_image(image, Gamma::SRGB));
            &built
        };
        let (width, height) = source.layout().level_size(0);
        check_image_matches_camera(&camera.inner, 0, width, height)?;
        let view = ProjectedImage {
            camera: &camera.inner,
            cam_from_world: &cam_from_world.inner,
            source,
        };
        let surface = surface.as_ref().map(|s| &s.inner);
        let tile = py
            .detach(|| {
                let pool = sfmtool_core::camera::sampler::RegionPool::for_kernel_call();
                let mut regions =
                    sfmtool_core::camera::sampler::ViewRegions::new(view.source, &pool);
                render_observation_tile(
                    &self.inner,
                    surface,
                    &view,
                    &mut regions,
                    keypoint,
                    resolution,
                    choice,
                    &Progress::none(),
                )
            })
            .map_err(crate::helpers::kernel_err)?;
        let d = PyDict::new(py);
        let valid = numpy::ndarray::Array2::from_shape_vec((resolution, resolution), tile.valid)
            .expect("one flag per sample");
        d.set_item("samples", tile.samples.into_pyarray(py))?;
        d.set_item("valid", valid.into_pyarray(py))?;
        d.set_item("sampler", tile.sampler.name())?;
        d.set_item("coverage", tile.coverage)?;
        d.set_item("clipped_share", tile.clipped_share)?;
        d.set_item("viewing_angle_deg", tile.viewing_angle.map(|a| a.angle_deg))?;
        d.set_item(
            "tilt_direction_deg",
            tile.viewing_angle.and_then(|a| a.tilt_direction_deg),
        )?;
        let jacobian: Option<Bound<'py, PyArray2<f64>>> = tile.jacobian.map(|j| {
            numpy::ndarray::Array2::from_shape_fn((2, 2), |(r, c)| j[r][c]).into_pyarray(py)
        });
        d.set_item("jacobian", jacobian)?;
        d.set_item(
            "patch_frame",
            Py::new(
                py,
                PyOrientedPatch {
                    inner: tile.patch_frame,
                },
            )?,
        )?;
        Ok(d)
    }
}
