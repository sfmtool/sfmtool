// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `PatchCloud.render_bitmaps`: render every patch's stored bitmap, its
//! reference observation's tile, at its stored frame and keypoints, moving
//! nothing.

use numpy::{IntoPyArray, PyArray1, PyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sfmtool_core::patch::keypoint_subpixel::KeypointSubpixelParams;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::patch::observation_reading::read_cloud_observations;
use sfmtool_core::patch::stored_bitmap::{
    check_cloud_render, render_patch_cloud_bitmaps, UnreferencedPoints,
};

use super::args::parse_sampler;
use super::cloud::PyPatchCloud;
use super::views::{resolve_patch_reconstruction, resolve_pyramids};
use crate::helpers::value_err;
use crate::progress::{run, PyProgress, Watch};

/// The bitmap column and the reference observation of each point.
type BitmapsAndReferences<'py> = (Bound<'py, PyArray4<u8>>, Bound<'py, PyArray1<i32>>);

#[pymethods]
impl PyPatchCloud {
    /// Render the stored RGBA bitmap of every patch at the patch's stored frame
    /// and each observation's stored keypoint, **moving nothing**.
    ///
    /// Each point's bitmap is the ``R×R`` tile of its reference observation,
    /// rendered at that observation's stored keypoint, with alpha 255 on the
    /// samples on the photograph and 0 elsewhere. Where ``recon`` stores a
    /// reference observation for the point
    /// (:attr:`SfmrReconstruction.reference_observations` ``>= 0``), that is
    /// the observation rendered, and it is returned unchanged, so a
    /// reconstruction whose bitmaps were dropped renders the same bitmaps
    /// again. Where it stores ``-1``, the reference-view rule picks the
    /// observation among the point's whole track; where the rule finds no
    /// eligible view, the point gets a zero row and ``-1``. For
    /// a point at ``-1``, a bitmap here equals what :meth:`refine_keypoints`
    /// renders for a patch whose keypoints it did not move and whose every
    /// view passes the refiner's projection gate, since the refiner runs the
    /// rule over the views that pass it.
    /// ``recon`` must carry inline keypoints, as an
    /// ``embedded_patches`` reconstruction does.
    ///
    /// Args:
    ///     recon: The reconstruction the cloud was built from, carrying inline
    ///         keypoints.
    ///     images: One source image (HxWxC uint8 numpy array) per
    ///         reconstruction image, or an :class:`ImagePyramidSet`. Unless
    ///         ``referenced_only``, the images of a point at ``-1`` must have
    ///         one channel count, since the rule compares the point's views;
    ///         otherwise the call raises ``ValueError``.
    ///     resolution: The R×R grid of each bitmap. ``None`` (the default) is
    ///         the patch surface's resolution where ``recon`` holds a patch
    ///         surface, so the bitmaps share its texel grid and
    ///         ``clone_with_changes(patch_bitmaps=...)`` keeps it, and 24
    ///         otherwise.
    ///     sampler: ``"per_view"`` (default: the sampler rule picks
    ///         ``"anisotropic"`` or ``"bilinear_mip"`` for each view from its
    ///         zoom), or one sampler for every view, ``"bilinear_mip"``,
    ///         ``"bilinear"`` or ``"anisotropic"``, as :meth:`refine_keypoints` takes it.
    ///     referenced_only: If true, render only the points with a stored
    ///         reference observation, and give every point at ``-1`` a zero
    ///         row and ``-1`` without running the rule: for a caller that has
    ///         bitmaps for those points already, such as a refinement that
    ///         rendered every point's bitmap by the rule and replaces the
    ///         points that carry a reference with that reference's render.
    ///     progress: A ``sfmtool.progress.Progress`` the call reports through:
    ///         the count of ``patches`` done, about every hundredth of the
    ///         way. Cancelling it stops the call with ``InterruptedError``. The
    ///         work runs with the GIL released on a thread of its own, so
    ///         Ctrl+C stops it within about 50 ms, raising the signal
    ///         handler's exception (``KeyboardInterrupt``), with or without a
    ///         ``progress``.
    ///
    /// Returns:
    ///     ``(bitmaps, reference_observations)``: the ``(P, R, R, 4)`` uint8
    ///     bitmap column for the reconstruction's ``P`` points, and the
    ///     ``(P,)`` int32 index of each point's reference observation within
    ///     its own track, ``-1`` for none, as
    ///     ``clone_with_changes(patch_bitmaps=..., reference_observations=...)``
    ///     takes them. A point with a stored reference whose photograph is
    ///     missing gets a zero row and keeps its reference. A point with no
    ///     patch (a zero patch frame) gets a zero row and keeps the reference
    ///     it stores. A point at ``-1`` with fewer than two observations or no
    ///     eligible view, or any point at ``-1`` with ``referenced_only``, gets
    ///     a zero row and ``-1``.
    // This is a Python docstring (rendered by `help()`), not Rust prose: its
    // indented `Args:` / `Returns:` continuation paragraphs read as Markdown
    // indented code blocks, which rustdoc then tries to parse as Rust.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (
        recon, images, *, resolution=None, sampler="per_view", referenced_only=false, progress=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render_bitmaps<'py>(
        &self,
        py: Python<'py>,
        recon: &Bound<'py, PyAny>,
        images: &Bound<'py, PyAny>,
        resolution: Option<u32>,
        sampler: &str,
        referenced_only: bool,
        progress: Option<PyRef<'_, PyProgress>>,
    ) -> PyResult<BitmapsAndReferences<'py>> {
        if let Some(resolution) = resolution.filter(|&r| r < 2) {
            return Err(PyValueError::new_err(format!(
                "resolution must be >= 2, got {resolution}"
            )));
        }
        let (posed, recon_guard) =
            resolve_patch_reconstruction(recon, &self.inner, "render_bitmaps")?;
        let recon = recon_guard.inner();
        let resolution = resolution.unwrap_or_else(|| recon.point_set.default_bitmap_resolution());
        let params = KeypointSubpixelParams {
            resolution,
            sampler: parse_sampler(sampler)?,
            ..Default::default()
        };
        // Refuse a reconstruction without inline keypoints before building the
        // pyramids; core checks it again.
        check_cloud_render(&self.inner, recon, posed.len()).map_err(value_err)?;
        let pyramid_set = resolve_pyramids(&posed, images)?;
        let pyramids = pyramid_set.as_slice();
        let views: Vec<Option<ProjectedImage<'_>>> = (0..posed.len())
            .map(|i| {
                Some(ProjectedImage {
                    camera: &posed.cameras[i],
                    cam_from_world: &posed.poses[i],
                    source: &pyramids[i],
                })
            })
            .collect();
        let column = run(py, progress.as_deref(), Watch::Polled, |progress| {
            render_patch_cloud_bitmaps(
                &self.inner,
                recon,
                &views,
                &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
                &params,
                if referenced_only {
                    UnreferencedPoints::Skip
                } else {
                    UnreferencedPoints::Pick
                },
                progress,
            )
        })?
        .map_err(crate::helpers::kernel_err)?;
        Ok((
            column.bitmaps.into_pyarray(py),
            PyArray1::from_vec(py, column.reference_observations),
        ))
    }

    /// Read every observation of every patch on its own ``R×R`` render, at the
    /// patch's stored frame and each observation's stored keypoint, **moving
    /// nothing**: the rows a writer that renders the observations stores as
    /// :attr:`SfmrReconstruction.observation_readings`.
    ///
    /// Each tile is rendered as the stored bitmap is, through the patch
    /// re-anchored on the keypoint with the sampler ``sampler`` picks, and
    /// read for its ZNCC self-similarity ellipse, its viewing angle, tilt
    /// direction and zoom, and its plain and blur-matched scores against the
    /// point's stored bitmap in ``recon`` (``1`` for the point's reference
    /// observation, ``NaN`` where the point has no stored bitmap). Where
    /// ``recon`` holds a patch surface, a measured point's tile follows its
    /// surface and carries data only at the included texels the observation's
    /// visibility bits mark seen. A row is
    /// not measured (``NaN``) where its tile has no data. A point with no patch
    /// in the cloud keeps the rows ``recon`` stores for it where those stand
    /// under the same options (``resolution``, ``sampler``), and is not
    /// measured otherwise. Run it on the reconstruction whose bitmaps and
    /// references are final, after ``clone_with_changes(patch_bitmaps=...,
    /// reference_observations=...)``.
    ///
    /// Args:
    ///     recon: The reconstruction the cloud was built from, carrying inline
    ///         keypoints, and the bitmaps the scores read.
    ///     images: One source image per reconstruction image, or an
    ///         :class:`ImagePyramidSet`.
    ///     resolution: The R×R grid, the bitmaps' resolution.
    ///     sampler: ``"per_view"`` (default) or one sampler for every view.
    ///     progress: A ``sfmtool.progress.Progress`` the call reports through:
    ///         the count of ``patches`` done, about every hundredth of the
    ///         way. Cancelling it stops the call with ``InterruptedError``. The
    ///         work runs with the GIL released on a thread of its own, so
    ///         Ctrl+C stops it within about 50 ms, raising the signal
    ///         handler's exception (``KeyboardInterrupt``), with or without a
    ///         ``progress``.
    ///
    /// Returns:
    ///     The readings dict ``clone_with_changes(observation_readings=...)``
    ///     takes, one row per observation of ``recon``, with the options the
    ///     rows were read under.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (recon, images, *, resolution=24, sampler="per_view", progress=None))]
    fn read_observations<'py>(
        &self,
        py: Python<'py>,
        recon: &Bound<'py, PyAny>,
        images: &Bound<'py, PyAny>,
        resolution: u32,
        sampler: &str,
        progress: Option<PyRef<'_, PyProgress>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        if resolution < 3 {
            return Err(PyValueError::new_err(format!(
                "resolution must be >= 3, got {resolution}"
            )));
        }
        let (posed, recon_guard) =
            resolve_patch_reconstruction(recon, &self.inner, "read_observations")?;
        let recon = recon_guard.inner();
        let sampler = parse_sampler(sampler)?;
        // Refuse a reconstruction without inline keypoints before building the
        // pyramids; core checks it again.
        check_cloud_render(&self.inner, recon, posed.len()).map_err(value_err)?;
        let pyramid_set = resolve_pyramids(&posed, images)?;
        let pyramids = pyramid_set.as_slice();
        let views: Vec<Option<ProjectedImage<'_>>> = (0..posed.len())
            .map(|i| {
                Some(ProjectedImage {
                    camera: &posed.cameras[i],
                    cam_from_world: &posed.poses[i],
                    source: &pyramids[i],
                })
            })
            .collect();
        let readings = run(py, progress.as_deref(), Watch::Polled, |progress| {
            read_cloud_observations(
                &self.inner,
                recon,
                &views,
                &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
                resolution as usize,
                sampler,
                progress,
            )
        })?
        .map_err(crate::helpers::kernel_err)?;
        crate::readings::readings_to_py(py, &readings)
    }
}
