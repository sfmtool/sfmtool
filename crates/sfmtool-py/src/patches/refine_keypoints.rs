// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `PatchCloud.refine_keypoints`: sub-pixel LK/ECC keypoint refinement.

use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use sfmtool_core::patch::keypoint_subpixel::KeypointSubpixelParams;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::patch::track_views_from_reconstruction;

use super::args::{parse_patch_window, parse_sampler, reference_positions};
use super::cloud::PyPatchCloud;
use super::views::{resolve_patch_scene, resolve_pyramids};
use crate::ProgressCounter;

#[pymethods]
impl PyPatchCloud {
    /// Refine, per patch, the per-view 2D keypoints to **sub-pixel** by a local
    /// continuous photometric solve: forward-additive ECC (Enhanced Correlation
    /// Coefficient) Gauss–Newton of each view against the point's **reference
    /// render**, the reference observation's tile at its own starting keypoint,
    /// in one pass. The reference's keypoint is returned unmoved. It does no grid
    /// search, changes no view membership, and is **never worse than the seed**
    /// (a step is accepted only if it raises the ECC score and stays in frame).
    /// Points at infinity (``w == 0``) are refined like finite ones, not
    /// skipped. The seed must already be close (≲ 1 px) — putting it in the
    /// basin is the caller's job (e.g. :meth:`localize_keypoints`). Where
    /// ``recon`` holds a patch surface at ``resolution`` and a point's patch is
    /// measured, each of its observations is rendered through that surface as
    /// the observation sees it and scored only over the texels both it and
    /// the reference observation see; every other point is refined on the
    /// flat square. See ``specs/core/patch/keypoint-subpixel-refinement.md``.
    ///
    /// Args:
    ///     recon: The reconstruction the cloud was built from (cameras, poses, and
    ///         the per-point track view lists via ``point_indexes``), **or** a
    ///         :class:`CameraViews` — which carries no tracks, so ``patch_views``
    ///         becomes required (and, having no inline keypoints, so does
    ///         ``patch_keypoints``).
    ///     images: One source image (HxWxC uint8 numpy array) per reconstruction
    ///         image, parallel to ``recon`` (index = image index), **or** an
    ///         :class:`ImagePyramidSet` prebuilt from those images (decode the
    ///         pyramids once, share them across kernel calls).
    ///     patch_views: Optional mapping ``point_index -> [image_index, ...]`` giving the
    ///         patch views to refine per point. Points absent fall back to their track;
    ///         ``None`` (default) uses the track for every point.
    ///     resolution: The R×R patch grid the template and the ECC are scored on,
    ///         and of the bitmaps ``render_bitmaps`` renders. ``None`` (the
    ///         default) is the patch surface's resolution where ``recon`` is a
    ///         reconstruction that holds a patch surface, so the bitmaps share
    ///         its texel grid, and 24 otherwise.
    ///     window: ``"gaussian_disk"`` (default), ``"gaussian"``, or ``"uniform"``.
    ///     window_sigma: Window sigma for the gaussian windows.
    ///     sampler: ``"per_view"`` (default: the sampler rule picks
    ///         ``"anisotropic"`` or ``"bilinear_mip"`` for each view from its
    ///         zoom), or one sampler for every view, ``"bilinear_mip"``,
    ///         ``"bilinear"`` or ``"anisotropic"`` (value and gradient are rendered with the same
    ///         sampler).
    ///     max_gn_steps: Max forward-additive Gauss–Newton steps per view.
    ///     convergence_px: Stop a view's solve once an accepted step is below this
    ///         many patch-grid px.
    ///     max_offset_px: Max total per-view drift from the seed, in patch-grid px.
    ///     min_grazing_cos: The grazing pre-filter of the reference resolution,
    ///         shared with :meth:`localize_keypoints`: with no reference given,
    ///         the reference-view rule never picks a view whose ray is this
    ///         near-parallel to the patch plane. A given reference is used as
    ///         given. It moves no view in or out of the refinement. Pass the
    ///         value the localizer ran with so both resolve the same reference.
    ///     point_indexes: If given, refine only the patches with these source point
    ///         indexes; ``None`` (default) refines every patch.
    ///     patch_keypoints: Optional explicit per-view seed overrides:
    ///         ``point_index -> [[x, y], ...]`` in **source-image** pixels,
    ///         parallel to that point's entry in ``patch_views`` (one ``[x, y]``
    ///         per view, in order). When ``patch_views`` is also given, each
    ///         point's ``patch_keypoints`` length must match its
    ///         ``patch_views`` length. These seeds **override** the recon-default
    ///         seeds for those points and let the refiner align to keypoints
    ///         produced by an upstream localizer (e.g.
    ///         :meth:`localize_keypoints`) rather than the per-observation
    ///         seeds the recon already carries.
    ///
    ///         For a point absent from this map (or for the whole map when
    ///         ``patch_keypoints=None``, the default), seeds come from the
    ///         **recon**: each view's seed is the per-observation inline keypoint
    ///         stored on the embedded_patches recon for that ``(point_index,
    ///         image_index)``, and views with no inline observation seed at their
    ///         own projection ``project_i(X_p)``.
    ///
    ///         **Refinement requires starting keypoints.** Calling
    ///         ``refine_keypoints`` on a ``sift_files`` reconstruction without
    ///         supplying ``patch_keypoints`` raises ``ValueError`` — the
    ///         projection alone isn't a "real" keypoint for the purposes of a
    ///         local refiner. Either run ``sfm xform --to-embedded-patches``
    ///         first or pass explicit ``patch_keypoints`` covering every
    ///         point to refine.
    ///     render_bitmaps: If true, also render each point's stored bitmap at
    ///         the **final** refined keypoints and return it per point (see
    ///         ``bitmap`` below): the ``R×R`` tile of the reference observation
    ///         the views were aligned to, at its keypoint, or ``None`` where
    ///         there is none. Points at infinity take the same
    ///         render path (they are refined, not skipped). Off by default.
    ///     reference_images: Optional mapping ``point_index -> image_index`` naming
    ///         each point's reference observation, the view whose render is the
    ///         template and whose keypoint is not moved. A point absent from the
    ///         map, mapped to ``None`` or ``-1``, or whose image is not in its view
    ///         set, has the reference-view rule pick one from the renders at the
    ///         starting keypoints, as :meth:`localize_keypoints` does.
    ///         A point index the cloud does not have, or an image index that is
    ///         neither ``-1`` nor one of the scene's images, raises ``ValueError``. Pass the
    ///         ``reference_image`` that :meth:`localize_keypoints` reported so
    ///         both align to the same reference.
    ///     progress: Optional :class:`ProgressCounter`, bumped once per patch.
    ///
    /// Returns:
    ///     A list of per-point dicts ``{point_index, views (uint32[K]),
    ///     keypoints (float64[K, 2]), offsets_px (float64[K]),
    ///     zncc (float64[K]), reference_image}`` over the views, in **input
    ///     order** (the patch views are unchanged; a guard-failed view keeps its
    ///     seed). ``zncc`` is the final ECC score (channel-averaged windowed
    ///     ZNCC) against the template, under the key :meth:`localize_keypoints`
    ///     uses: ``1.0`` for the reference observation, NaN for a view that
    ///     could not be scored. ``reference_image`` is the image index of the
    ///     reference observation the views were aligned to, whether or not
    ///     ``render_bitmaps`` is set, or ``None`` where there is none: fewer
    ///     than two views survive, the reference-view rule finds no eligible
    ///     view, or the reference's core could not be rendered at its keypoint
    ///     (then no view moves). When
    ///     ``render_bitmaps`` is true each dict also carries ``bitmap``: the
    ///     ``(R, R, 4)`` uint8 RGBA stored bitmap, the reference's tile, or
    ///     ``None`` wherever ``reference_image`` is, the uniform culled-point
    ///     signal, finite and infinity alike.
    // This is a Python docstring (rendered by `help()`), not Rust prose: its
    // indented `Args:` / `Returns:` continuation paragraphs read as Markdown
    // indented code blocks, which rustdoc then tries to parse as Rust.
    #[allow(rustdoc::invalid_rust_codeblocks)]
    #[pyo3(signature = (
        recon, images, *, patch_views=None, resolution=None, window="gaussian_disk",
        window_sigma=0.6, sampler="per_view", max_gn_steps=10,
        convergence_px=0.01, max_offset_px=2.0, min_grazing_cos=0.1, point_indexes=None,
        patch_keypoints=None, render_bitmaps=false, reference_images=None,
        progress=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn refine_keypoints<'py>(
        &self,
        py: Python<'py>,
        recon: &Bound<'py, PyAny>,
        images: &Bound<'py, PyAny>,
        patch_views: Option<std::collections::HashMap<u32, Vec<u32>>>,
        resolution: Option<u32>,
        window: &str,
        window_sigma: f64,
        sampler: &str,
        max_gn_steps: u32,
        convergence_px: f64,
        max_offset_px: f64,
        min_grazing_cos: f64,
        point_indexes: Option<Vec<u32>>,
        patch_keypoints: Option<std::collections::HashMap<u32, Vec<[f64; 2]>>>,
        render_bitmaps: bool,
        reference_images: Option<std::collections::HashMap<i64, Option<i64>>>,
        progress: Option<ProgressCounter>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let (posed, recon_guard, n_images) = resolve_patch_scene(
            recon,
            &self.inner,
            patch_views.is_some(),
            "patch_views",
            "per-patch views",
        )?;
        let recon_opt = recon_guard.as_ref().map(|r| r.inner());
        // `refine_keypoints` is a *local* refiner: it needs a starting keypoint in
        // the basin of the true optimum, and the projection alone isn't a "real"
        // keypoint for that purpose. Require either an embedded_patches recon (which
        // carries inline per-observation keypoints) or explicit ``patch_keypoints``
        // from the caller. A CameraViews carries no keypoints, so it always requires
        // ``patch_keypoints``. Fail fast before any pyramid decode.
        if patch_keypoints.is_none() && recon_opt.is_none_or(|r| r.keypoints_xy().is_none()) {
            return Err(PyValueError::new_err(
                "refine_keypoints requires starting keypoints — either an \
                 embedded_patches reconstruction (which carries inline \
                 per-observation keypoints; run `sfm xform --to-embedded-patches` \
                 first) or explicit `patch_keypoints` covering every point \
                 to refine. This scene has no inline keypoints and no \
                 `patch_keypoints` were provided.",
            ));
        }

        let window = parse_patch_window(window, window_sigma)?;
        let sampler = parse_sampler(sampler)?;
        // Unnamed: the patch surface's resolution where the reconstruction
        // holds one, else the default; a set of camera views holds none.
        let resolution = resolution.unwrap_or_else(|| {
            recon_opt.map_or(KeypointSubpixelParams::default().resolution, |r| {
                r.point_set.default_bitmap_resolution()
            })
        });
        let params = KeypointSubpixelParams {
            resolution,
            window,
            sampler,
            max_gn_steps,
            convergence_px,
            max_offset_px,
            min_grazing_cos,
            render_bitmaps,
            ..Default::default()
        };

        let pyramid_set = resolve_pyramids(&posed, images)?;
        let pyramids = pyramid_set.as_slice();
        let views: Vec<ProjectedImage<'_>> = (0..posed.len())
            .map(|i| ProjectedImage {
                camera: &posed.cameras[i],
                cam_from_world: &posed.poses[i],
                source: &pyramids[i],
            })
            .collect();

        let mut sets = match recon_opt {
            Some(recon) => track_views_from_reconstruction(recon, &self.inner),
            None => vec![Vec::new(); self.inner.len()],
        };
        if let Some(map) = &patch_views {
            for vs in map.values() {
                if let Some(&bad) = vs.iter().find(|&&i| i >= n_images) {
                    return Err(PyValueError::new_err(format!(
                        "patch_views contains image index {bad} out of range for this \
                         scene's {n_images} views"
                    )));
                }
            }
            for (set, &pid) in sets.iter_mut().zip(&self.inner.point_indexes) {
                if let Some(vs) = map.get(&pid) {
                    *set = vs.clone();
                }
            }
        }
        let selected_mask: Option<std::collections::HashSet<u32>> =
            point_indexes.map(|ids| ids.into_iter().collect());
        if let Some(keep) = &selected_mask {
            for (set, &pid) in sets.iter_mut().zip(&self.inner.point_indexes) {
                if !keep.contains(&pid) {
                    set.clear();
                }
            }
        }

        let references = reference_positions(
            reference_images.as_ref(),
            &self.inner.point_indexes,
            &sets,
            n_images,
        )?;

        // Per-view seeds in source-image px, one per view in the (final) view
        // set, in order. Sourced in priority:
        //   1. Explicit `patch_keypoints[pid]` from the caller — wraps every
        //      slot in `Some(...)`, overriding any recon-default for that point.
        //   2. Otherwise, when the recon has inline per-observation keypoints
        //      (an embedded_patches recon), each view's slot is `Some(stored)`
        //      where the track has an observation for that (pid, image_index),
        //      and `None` (= project for that view) where it doesn't.
        //   3. Otherwise (a sift-files recon, no inline keypoints), the whole
        //      seed slice is `None` (= project every view).
        //
        // The caller's explicit overrides are validated up front; recon-default
        // seeds are built lazily in the per-patch loop.
        if let Some(seed_map) = &patch_keypoints {
            // Build a point_index -> array-position map once so every per-pid
            // lookup below is O(1); the seed map may cover every patch, in
            // which case the previous per-pid linear scan was O(N²).
            let pid_to_idx: std::collections::HashMap<u32, usize> = self
                .inner
                .point_indexes
                .iter()
                .enumerate()
                .map(|(i, &p)| (p, i))
                .collect();
            for (pid, seeds) in seed_map {
                let Some(&idx) = pid_to_idx.get(pid) else {
                    return Err(PyValueError::new_err(format!(
                        "patch_keypoints[{pid}] is not a point in this patch cloud",
                    )));
                };
                if let Some(keep) = &selected_mask {
                    if !keep.contains(pid) {
                        return Err(PyValueError::new_err(format!(
                            "patch_keypoints[{pid}] is excluded by point_indexes; \
                             drop the entry or include {pid} in point_indexes",
                        )));
                    }
                }
                let set_len = sets[idx].len();
                if seeds.len() != set_len {
                    return Err(PyValueError::new_err(format!(
                        "patch_keypoints[{pid}] has {} seeds but the point has {} patch views",
                        seeds.len(),
                        set_len,
                    )));
                }
            }
        }

        // Build the (point_index, image_index) -> stored keypoint lookup once
        // for embedded_patches recons; sift-files recons return None and the
        // per-patch loop just falls through to the projection-seed path.
        // Duplicate observations of the same (point, image) all hash to the
        // same slot (last write wins, harmless).
        let stored_kp_map: Option<std::collections::HashMap<(u32, u32), [f64; 2]>> = recon_opt
            .and_then(|recon| {
                recon.keypoints_xy().map(|keypoints_xy| {
                    let mut m =
                        std::collections::HashMap::with_capacity(recon.point_set.tracks.len());
                    for (j, obs) in recon.point_set.tracks.iter().enumerate() {
                        m.insert(
                            (obs.point_index, obs.image_index),
                            [keypoints_xy[[j, 0]] as f64, keypoints_xy[[j, 1]] as f64],
                        );
                    }
                    m
                })
            });

        // The track row of each (point_index, image_index), where the
        // reconstruction holds a patch surface: the row whose visibility bits
        // say which texels that observation sees.
        let track_rows: Option<std::collections::HashMap<(u32, u32), usize>> = recon_opt
            .filter(|recon| recon.point_set.patch_surface().is_some())
            .map(|recon| {
                recon
                    .point_set
                    .tracks
                    .iter()
                    .enumerate()
                    .map(|(j, obs)| ((obs.point_index, obs.image_index), j))
                    .collect()
            });

        // This binding inlines its own per-patch loop (for lazy per-point seed
        // construction) rather than calling `refine_patch_cloud_keypoints`, so it
        // brackets the shared remap-sampler counters itself; under
        // `SFMTOOL_PROFILE` this reports the stage's value + GN-gradient render
        // taps instead of leaving them unaccounted.
        sfmtool_core::patch::keypoint_subpixel::prof::reset();
        let subpixel_wall = std::time::Instant::now();
        let progress_handle = progress.as_ref().map(|p| p.handle());
        // One region pool for the call, which every patch's reads draw on.
        let pool = sfmtool_core::camera::sampler::RegionPool::for_kernel_call();
        let results = py.detach(|| {
            use sfmtool_core::patch::keypoint_subpixel::refine_patch_keypoints_reporting;
            use sfmtool_core::patch::stored_bitmap::BitmapSurface;
            use sfmtool_core::progress::Progress;
            self.inner
                .patches
                .par_iter()
                .enumerate()
                .map(|(i, patch)| {
                    let pid = self.inner.point_indexes[i];
                    let set = &sets[i];
                    let per_view_seeds: Option<Vec<Option<[f64; 2]>>> = if let Some(user_seeds) =
                        patch_keypoints.as_ref().and_then(|m| m.get(&pid))
                    {
                        Some(user_seeds.iter().map(|&kp| Some(kp)).collect())
                    } else {
                        stored_kp_map
                            .as_ref()
                            .map(|m| set.iter().map(|&img| m.get(&(pid, img)).copied()).collect())
                    };
                    // Each view's renders follow the point's measured surface as
                    // that observation sees it, where the reconstruction holds
                    // one at the refinement's resolution; a view the point has
                    // no observation in renders the flat square.
                    let surfaces: Vec<Option<BitmapSurface>> = match (recon_opt, &track_rows) {
                        (Some(recon), Some(rows)) => set
                            .iter()
                            .map(|&img| {
                                rows.get(&(pid, img)).and_then(|&row| {
                                    BitmapSurface::of_point(
                                        &recon.point_set,
                                        pid as usize,
                                        row,
                                        resolution as usize,
                                    )
                                })
                            })
                            .collect(),
                        _ => Vec::new(),
                    };
                    let out = refine_patch_keypoints_reporting(
                        patch,
                        &views,
                        &pool,
                        set,
                        per_view_seeds.as_deref(),
                        references.as_ref().and_then(|r| r[i]),
                        |k| surfaces.get(k).and_then(Option::as_ref),
                        &params,
                        &Progress::none(),
                    );
                    // Bump the shared work counter per patch for a Python progress poller.
                    if let Some(c) = &progress_handle {
                        c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    out
                })
                .collect::<Result<Vec<_>, _>>()
        });
        // The first read of a photograph that failed, in cloud order.
        let results = results.map_err(crate::helpers::kernel_err)?;
        sfmtool_core::patch::keypoint_subpixel::prof::report(
            self.inner.patches.len(),
            subpixel_wall.elapsed().as_secs_f64(),
        );

        let mut out = Vec::new();
        for (res, &pid) in results.iter().zip(&self.inner.point_indexes) {
            if let Some(keep) = &selected_mask {
                if !keep.contains(&pid) {
                    continue;
                }
            }
            let flat: Vec<f64> = res.keypoints.iter().flat_map(|k| [k[0], k[1]]).collect();
            let kpts = ndarray::Array2::from_shape_vec((res.keypoints.len(), 2), flat)
                .expect("keypoints shape matches");
            let d = PyDict::new(py);
            d.set_item("point_index", pid)?;
            d.set_item("views", res.views.clone().into_pyarray(py))?;
            d.set_item("keypoints", kpts.into_pyarray(py))?;
            d.set_item("offsets_px", res.offsets_px.clone().into_pyarray(py))?;
            d.set_item("zncc", res.scores.clone().into_pyarray(py))?;
            d.set_item("reference_image", res.reference.map(|r| res.views[r]))?;
            if render_bitmaps {
                // `bitmap` is the point's stored bitmap at the final keypoints,
                // the reference observation's tile; `None` marks a point with
                // fewer than two views (the culled-point signal `embed-patches`
                // drops on).
                match &res.representative {
                    Some(rep) => {
                        let r = resolution.max(2) as usize;
                        let arr = ndarray::Array3::from_shape_vec((r, r, 4), rep.clone())
                            .expect("representative is R*R*4");
                        d.set_item("bitmap", arr.into_pyarray(py))?;
                    }
                    None => d.set_item("bitmap", py.None())?,
                }
            }
            out.push(d);
        }
        Ok(out)
    }
}
