// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Upload-path tests against a headless `wgpu` device.
//!
//! These exercise the CPU-side work each upload does — instance/edge counts,
//! atlas page-grid arithmetic, GPU-limit clamping, and the "skip rather than
//! draw something misleading" guards.
//!
//! The device comes from wgpu's `noop` backend: wgpu-core still runs its full
//! validation (limits, texture extents, copy sizes, pipeline and shader
//! checks) while wgpu-hal stubs the driver calls. That matters here — a
//! miscomputed atlas extent, or a `write_texture` whose data length disagrees
//! with its extent, is a validation error, so these tests fail on bad
//! arithmetic rather than silently accepting it.

use std::sync::Arc;

use std::collections::HashMap;

use ndarray::{Array2, Array4};
use sfmtool_core::camera::{CameraIntrinsics, CameraModel};
use sfmtool_core::reconstruction::ObservationSource;
use sfmtool_core::{RotQuaternion, Se3Transform, SfmrReconstruction};

use super::super::gpu_types::{
    OverlayInstance, BG_PINHOLE_SUBDIVISIONS, DISTORTION_SUBDIVISIONS, FISHEYE_SUBDIVISIONS,
    THUMBNAIL_SIZE,
};
use super::super::picking::{PickTarget, PICK_TAG_FRUSTUM, PICK_TAG_NONE, PICK_TAG_POINT};
use super::super::recon::{NodeDisplay, ReconResources};
use super::super::uniforms::recon_uniforms;
use super::super::SceneRenderer;
use super::bg_image::{background_level, level_uv_scale};
use super::track_rays::{track_ray_instances, TRACK_RAY_COLOR, TRACK_RAY_HALF_WIDTH};
use super::Uploaded;
use crate::scene::{ImageRef, NodeTint, PointRef, ReconId, TINT_PALETTE};
use crate::state::CachedSiftFeatures;
use crate::state::{
    display_layout, display_level, photograph_path, DisplayLayout, DisplayLevel,
    PhotographRequests, PhotographSource,
};
use sfmtool_core::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions, PyramidLayout};

// ── Fixtures ────────────────────────────────────────────────────────────

/// The reconstruction identity every fixture here shares. Cache keys and the
/// refs handed to the renderer have to agree on one, and a chosen id makes that
/// visible at the call site.
const RECON: ReconId = ReconId::from_raw(0);

/// The uploads take a `Progress` so their detail stages have somewhere to go.
/// Most of these tests are about what reaches the GPU rather than about what is
/// reported, so they pass a silent one; the stages themselves are the subject of
/// the "detail stages" section at the end of this file.
const SILENT: sfmtool_core::progress::Progress<'static> = sfmtool_core::progress::Progress::none();

/// A second reconstruction, for the tests that load two at once.
const OTHER: ReconId = ReconId::from_raw(1);

/// The node transform an unaligned node carries: what most of these tests want,
/// since they are about upload arithmetic rather than about where a node sits.
fn identity() -> Se3Transform {
    Se3Transform::identity()
}

/// The resource bundle `RECON`'s uploads land in.
fn bundle(r: &SceneRenderer) -> &ReconResources {
    bundle_of(r, RECON)
}

fn bundle_of(r: &SceneRenderer, id: ReconId) -> &ReconResources {
    r.recons.get(&id).expect("a bundle for this reconstruction")
}

/// How many patch surfels `RECON`'s bundle would draw.
fn patch_count(r: &SceneRenderer) -> u32 {
    bundle(r).patch.as_ref().map_or(0, |p| p.count)
}

/// The reconstruction's `n`-th point.
fn point(n: usize) -> PointRef {
    PointRef::new(RECON, n)
}

/// The reconstruction's `n`-th image.
fn image(n: usize) -> ImageRef {
    ImageRef::new(RECON, n)
}

/// A `wgpu::Device` on the noop backend, with `limits` as the *device* limits.
/// The noop adapter reports maximally permissive limits, so any request is
/// granted — which is what lets a test drive the clamping paths.
fn device_with_limits(limits: wgpu::Limits) -> (wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("noop adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .expect("noop device")
}

fn device() -> (wgpu::Device, wgpu::Queue) {
    device_with_limits(wgpu::Limits::default())
}

/// `SfmrReconstruction::demo` gives 8 pinhole images, `n` finite points and two
/// observations per point; [`demo`] adds a 128×128 thumbnail column.
const DEMO_IMAGES: u32 = 8;

/// The demo reconstruction carrying a thumbnail column, as a file with
/// thumbnails does. The demo itself carries none: it has no photographs.
fn demo(points: usize) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(points);
    let n = recon.image_set.images.len();
    recon.image_set.thumbnails_y_x_rgb = Some(Arc::new(Array4::from_shape_fn(
        (n, 128, 128, 3),
        |(i, y, x, c)| ((i * 29 + y + x + c) % 256) as u8,
    )));
    recon
}

/// [`demo`] without its inline keypoints, whose track rays are cast through the
/// SIFT cache's features.
fn demo_without_keypoints(points: usize) -> SfmrReconstruction {
    crate::test_support::without_inline_keypoints(demo(points))
}

/// A reconstruction wrapped as a version with no edits, for the reads that go
/// through the overlay accessor.
fn edited_of(recon: &SfmrReconstruction) -> sfmtool_core::EditedReconstruction {
    sfmtool_core::EditedReconstruction::new(std::sync::Arc::new(recon.clone()))
}

/// Replace the single camera so every image resolves to `model`.
fn with_camera_model(mut recon: SfmrReconstruction, model: CameraModel) -> SfmrReconstruction {
    recon.image_set.cameras = vec![CameraIntrinsics {
        model,
        width: 1920,
        height: 1080,
        rolling_shutter: None,
    }];
    recon
}

fn fisheye() -> CameraModel {
    CameraModel::OpenCVFisheye {
        focal_length_x: 800.0,
        focal_length_y: 800.0,
        principal_point_x: 960.0,
        principal_point_y: 540.0,
        radial_distortion_k1: 0.01,
        radial_distortion_k2: 0.0,
        radial_distortion_k3: 0.0,
        radial_distortion_k4: 0.0,
    }
}

fn radial_distorted() -> CameraModel {
    CameraModel::SimpleRadial {
        focal_length: 1000.0,
        principal_point_x: 960.0,
        principal_point_y: 540.0,
        radial_distortion_k1: 0.1,
    }
}

/// Attach patch frames + bitmaps. `present[i]` false leaves point `i`'s `u`
/// row all-zero, which is one way the upload detects "no patch here". Every
/// bitmap row is filled, since an all-zero bitmap row is the other
/// (`zero_bitmap_rows` makes some).
///
/// `bitmap_rows` defaults to `present.len()`; passing fewer exercises the
/// short-array bound in the row scan. `bitmap_cols` defaults to `resolution`;
/// passing something else produces non-square tiles.
fn with_patches(
    mut recon: SfmrReconstruction,
    resolution: usize,
    present: &[bool],
    bitmap_rows: Option<usize>,
    bitmap_cols: Option<usize>,
) -> SfmrReconstruction {
    let n = present.len();
    let mut u = Array2::<f32>::zeros((n, 3));
    let mut v = Array2::<f32>::zeros((n, 3));
    for (i, &is_present) in present.iter().enumerate() {
        if is_present {
            u[[i, 0]] = 0.1;
            v[[i, 1]] = 0.1;
        }
    }
    let rows = bitmap_rows.unwrap_or(n);
    let cols = bitmap_cols.unwrap_or(resolution);
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(Array4::<u8>::from_elem(
        (rows, resolution, cols, 4),
        200,
    )));
    recon
}

/// Zero the bitmap rows of `points`, which is how a point with no stored
/// patch is written whatever its frame says.
fn zero_bitmap_rows(mut recon: SfmrReconstruction, points: &[usize]) -> SfmrReconstruction {
    let column = recon
        .point_set
        .patch_bitmaps_y_x_rgba
        .as_ref()
        .expect("a bitmap column");
    let mut bitmaps = (**column).clone();
    for &p in points {
        bitmaps.index_axis_mut(ndarray::Axis(0), p).fill(0);
    }
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(bitmaps));
    recon
}

/// Swap the observation source to embedded keypoints, so track rays read
/// inline keypoints instead of the SIFT cache.
fn with_embedded_keypoints(mut recon: SfmrReconstruction) -> SfmrReconstruction {
    let obs_count = recon.point_set.tracks.len();
    recon.point_set.keypoints_xy = Some(Array2::<f32>::from_elem((obs_count, 2), 100.0));
    recon.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; recon.image_set.images.len()],
    };
    recon
}

/// A SIFT cache covering `images` images, each holding `features` entries.
fn sift_cache(images: usize, features: usize) -> HashMap<ImageRef, CachedSiftFeatures> {
    (0..images)
        .map(|i| {
            (
                image(i),
                CachedSiftFeatures {
                    positions_xy: vec![[500.0, 300.0]; features],
                    affine_shapes: vec![[[1.0, 0.0], [0.0, 1.0]]; features],
                    read_count: features,
                    other_extraction: None,
                },
            )
        })
        .collect()
}

// ── points ──────────────────────────────────────────────────────────────

#[test]
fn upload_points_counts_instances_and_derives_scene_scale() {
    let (device, _queue) = device();
    let recon = demo(64);
    let mut r = SceneRenderer::new();

    r.upload_points(&device, RECON, &recon, &SILENT);

    let b = bundle(&r);
    assert_eq!(b.point_count, 64);
    assert!(b.point_instance_buffer.is_some());
    // Demo points sit on a unit sphere offset to z+1, so both the splat size
    // and the bounding sphere must come out positive and finite.
    assert!(b.auto_point_size > 0.0 && b.auto_point_size.is_finite());
    let (_, radius) = r.scene_bounds();
    assert!(radius > 0.0 && radius.is_finite());
    let nn = b
        .camera_nn_scale
        .expect("8 demo cameras give a nearest-neighbour scale");
    assert!(nn > 0.0 && nn.is_finite());
}

#[test]
fn upload_points_handles_an_empty_cloud() {
    let (device, _queue) = device();
    let mut recon = demo(8);
    recon.point_set.points.clear();
    let mut r = SceneRenderer::new();

    r.upload_points(&device, RECON, &recon, &SILENT);

    assert_eq!(bundle(&r).point_count, 0);
}

// ── frustums ────────────────────────────────────────────────────────────

#[test]
fn upload_frustums_emits_eight_edges_per_pinhole_camera() {
    let (device, _queue) = device();
    let recon = demo(16);
    let mut r = SceneRenderer::new();

    r.upload_frustums(&device, RECON, &recon, 1.0, 1.0);

    let b = bundle(&r);
    // 4 apex→corner side edges + 4 base edges around the far face.
    assert_eq!(b.frustum_edge_count, DEMO_IMAGES * 8);
    assert_eq!(b.frustum_image_count, DEMO_IMAGES);
    assert!(b.frustum_color_buffer.is_some());
    // No thumbnail atlas yet, so no image quads are built.
    assert_eq!(b.image_quad_count, 0);
    assert_eq!(b.distorted_quad_index_count, 0);
}

#[test]
fn upload_frustums_builds_pinhole_image_quads_once_thumbnails_exist() {
    let (device, queue) = device();
    let recon = demo(16);
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT);
    r.upload_frustums(&device, RECON, &recon, 1.0, 1.0);

    let b = bundle(&r);
    assert_eq!(b.image_quad_count, DEMO_IMAGES);
    assert!(b.image_quad_instance_buffer.is_some());
    // Pinhole cameras take the flat-quad path, not the tessellated one.
    assert_eq!(b.distorted_quad_index_count, 0);
    assert!(b.distorted_quad_vertex_buffer.is_none());
}

#[test]
fn upload_frustums_tessellates_fisheye_cameras() {
    let (device, queue) = device();
    let recon = with_camera_model(demo(16), fisheye());
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT);
    r.upload_frustums(&device, RECON, &recon, 1.0, 1.0);

    // n×n grid: 4 side edges + 4 boundary walks of (n-1) segments each.
    let n = FISHEYE_SUBDIVISIONS + 1;
    let b = bundle(&r);
    assert_eq!(b.frustum_edge_count, DEMO_IMAGES * (4 + 4 * (n - 1)) as u32);
    // Two triangles per grid cell, six indices per cell.
    assert_eq!(
        b.distorted_quad_index_count,
        DEMO_IMAGES * ((n - 1) * (n - 1) * 6) as u32
    );
    // Fisheye takes the tessellated path exclusively.
    assert_eq!(b.image_quad_count, 0);
}

#[test]
fn upload_frustums_tessellates_distorted_cameras() {
    let (device, queue) = device();
    let recon = with_camera_model(demo(16), radial_distorted());
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT);
    r.upload_frustums(&device, RECON, &recon, 1.0, 1.0);

    let n = DISTORTION_SUBDIVISIONS + 1;
    let b = bundle(&r);
    assert_eq!(b.frustum_edge_count, DEMO_IMAGES * (4 + 4 * (n - 1)) as u32);
    assert_eq!(
        b.distorted_quad_index_count,
        DEMO_IMAGES * ((n - 1) * (n - 1) * 6) as u32
    );
    // A distorted camera must take the tessellated path exclusively, exactly
    // like fisheye — `has_distortion()` and `is_fisheye()` are separate
    // predicates, so a regression could send it down the pinhole quad path.
    assert_eq!(b.image_quad_count, 0);
}

/// A full panorama has no distortion and is no fisheye, and is drawn on the
/// tessellated sphere as one is, not as a pinhole's flat quad.
#[test]
fn upload_frustums_draws_a_panorama_on_the_sphere() {
    let (device, queue) = device();
    let recon = with_camera_model(demo(16), CameraModel::Equirectangular);
    let mut r = SceneRenderer::new();
    r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT);
    r.upload_frustums(&device, RECON, &recon, 1.0, 1.0);
    let b = bundle(&r);
    assert_eq!(
        b.distorted_quad_index_count,
        DEMO_IMAGES * (FISHEYE_SUBDIVISIONS * FISHEYE_SUBDIVISIONS * 6) as u32
    );
    assert_eq!(b.image_quad_count, 0);
}

#[test]
fn upload_frustums_replaces_quad_buffers_when_the_camera_model_changes() {
    let (device, queue) = device();
    let fisheye_recon = with_camera_model(demo(16), fisheye());
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &fisheye_recon, None, &SILENT);
    r.upload_frustums(&device, RECON, &fisheye_recon, 1.0, 1.0);
    assert!(bundle(&r).distorted_quad_index_count > 0);

    // Re-uploading a pinhole reconstruction must drop the stale distorted
    // buffers rather than leave them to be drawn against a new index count.
    let pinhole_recon = demo(16);
    r.upload_frustums(&device, RECON, &pinhole_recon, 1.0, 1.0);

    let b = bundle(&r);
    assert_eq!(b.distorted_quad_index_count, 0);
    assert!(b.distorted_quad_vertex_buffer.is_none());
    assert!(b.distorted_quad_index_buffer.is_none());
    assert_eq!(b.image_quad_count, DEMO_IMAGES);
}

#[test]
fn update_frustum_colors_is_a_no_op_before_any_upload() {
    let (_device, queue) = device();
    let r = SceneRenderer::new();
    // No bundle at all, let alone a color buffer — must return quietly rather
    // than panic.
    r.update_frustum_colors(&queue, RECON, 8, Some(0), Some(1), &[2, 3], &[4]);
}

#[test]
fn update_frustum_colors_ignores_a_reconstruction_that_is_not_loaded() {
    let (device, queue) = device();
    let recon = demo(16);
    let mut r = SceneRenderer::new();
    r.upload_frustums(&device, RECON, &recon, 1.0, 1.0);

    // Colors are written into the *owning* node's buffer; an id with no bundle
    // must not fall through to whichever one happens to be loaded.
    r.update_frustum_colors(&queue, OTHER, 8, Some(0), None, &[], &[]);
}

#[test]
fn update_frustum_colors_tolerates_out_of_range_indices() {
    let (device, queue) = device();
    let recon = demo(16);
    let mut r = SceneRenderer::new();
    r.upload_frustums(&device, RECON, &recon, 1.0, 1.0);

    // Every index is past the end; each is individually bounds-checked, so
    // this must not panic or write out of range.
    r.update_frustum_colors(&queue, RECON, 8, Some(99), Some(99), &[99, 100], &[101]);
}

// ── thumbnails ──────────────────────────────────────────────────────────

#[test]
fn upload_thumbnails_packs_a_square_ish_atlas_grid() {
    let (device, queue) = device();
    let recon = demo(16);
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT);

    // cols = ceil(sqrt(8)) = 3, then rows = ceil(8/3) = 3.
    let b = bundle(&r);
    assert_eq!(b.atlas_cols, 3);
    assert_eq!(b.atlas_rows, 3);
    assert!(b.thumbnail_texture.is_some());
    assert!(b.thumbnail_view.is_some());
    assert!(b.image_quad_uniform_buffer.is_some());
    // A page holds cols × (max_texture_dim / THUMBNAIL_SIZE) cells.
    let cells_per_axis = wgpu::Limits::default().max_texture_dimension_2d / THUMBNAIL_SIZE;
    assert_eq!(b.images_per_page, 3 * cells_per_axis);
}

#[test]
fn upload_thumbnails_clamps_to_the_gpu_texture_limits() {
    // 256px textures hold a 2×2 grid of 128px thumbnails, and only one array
    // layer is available — so at most 4 of the 8 demo images fit.
    let (device, queue) = device_with_limits(wgpu::Limits {
        max_texture_dimension_2d: 256,
        max_texture_array_layers: 1,
        ..wgpu::Limits::default()
    });
    let recon = demo(16);
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT);

    let b = bundle(&r);
    assert_eq!(b.atlas_cols, 2);
    assert_eq!(b.atlas_rows, 2);
    assert_eq!(b.images_per_page, 4);
    // The texture itself must stay inside the limits: wgpu-core would reject
    // the descriptor otherwise, so reaching here at all is the assertion.
    assert!(b.thumbnail_texture.is_some());
}

#[test]
fn upload_thumbnails_spills_onto_extra_atlas_pages() {
    // 512px textures hold a 4×4 grid, so 25 images need two array layers.
    let (device, queue) = device_with_limits(wgpu::Limits {
        max_texture_dimension_2d: 512,
        ..wgpu::Limits::default()
    });
    let mut recon = demo(16);
    let images = 25;
    let template = recon.image_set.images[0].clone();
    recon.image_set.images = vec![template; images];
    recon.image_set.thumbnails_y_x_rgb = Some(Arc::new(Array4::zeros((images, 128, 128, 3))));
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT);

    // sqrt would ask for 5 columns, but a page is only 4 cells wide — the
    // texture-dimension budget is what caps the grid in practice. The
    // MAX_ATLAS_COLS cap (128) is looser than this on any real GPU: it binds
    // only above ~16k images *and* a >16384px texture limit, so it is left
    // untested rather than forced with an ~800MB thumbnail array.
    let b = bundle(&r);
    assert_eq!(b.atlas_cols, 4);
    assert_eq!(b.atlas_rows, 4);
    assert_eq!(b.images_per_page, 16);
    // 25 images over 16 per page = 2 pages, and all 25 still fit.
    assert!(b.thumbnail_texture.is_some());
}

#[test]
fn upload_thumbnails_skips_an_imageless_reconstruction() {
    let (device, queue) = device();
    let mut recon = demo(8);
    recon.image_set.images.clear();
    recon.image_set.thumbnails_y_x_rgb = Some(Arc::new(Array4::zeros((0, 128, 128, 3))));
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT);

    // Nothing to pack, so not even a bundle is created for it.
    assert!(r
        .recons
        .get(&RECON)
        .is_none_or(|b| b.thumbnail_texture.is_none()));
}

// ── patches ─────────────────────────────────────────────────────────────

#[test]
fn upload_patches_counts_only_points_carrying_a_patch() {
    let (device, queue) = device();
    let present = [true, false, true, true, false, true, true];
    let recon = with_patches(demo(present.len()), 16, &present, None, None);
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    let b = bundle(&r);
    assert_eq!(patch_count(&r), 5);
    let patch = b.patch.as_ref().expect("patch resources");
    // cols = ceil(sqrt(5)) = 3, rows = ceil(5/3) = 2, at 16px per tile.
    assert_eq!(patch.atlas_cols, 3);
    assert_eq!(patch.atlas_rows, 2);
    assert_eq!(
        (patch.atlas_texture.width(), patch.atlas_texture.height()),
        (3 * 16, 2 * 16),
    );
}

#[test]
fn upload_patches_uploads_nothing_without_patch_arrays() {
    let (device, queue) = device();
    let recon = demo(8); // demo carries no patch frames
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    let b = bundle(&r);
    assert_eq!(patch_count(&r), 0);
    assert!(b.patch.is_none());
}

#[test]
fn upload_patches_skips_frames_without_bitmaps() {
    let (device, queue) = device();
    let mut recon = with_patches(demo(4), 16, &[true; 4], None, None);
    recon.point_set.patch_bitmaps_y_x_rgba = None; // frames present, bitmaps absent
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    // v1 renders textured patches only.
    assert_eq!(patch_count(&r), 0);
}

#[test]
fn upload_patches_rejects_non_square_bitmaps() {
    let (device, queue) = device();
    // 16 rows × 17 columns — an in-memory reconstruction is not shape-verified.
    let recon = with_patches(demo(4), 16, &[true; 4], None, Some(17));
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    let b = bundle(&r);
    assert_eq!(patch_count(&r), 0);
    assert!(b.patch.is_none());
}

#[test]
fn upload_patches_rejects_zero_resolution_bitmaps() {
    let (device, queue) = device();
    let recon = with_patches(demo(4), 0, &[true; 4], None, Some(0));
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    assert_eq!(patch_count(&r), 0);
}

#[test]
fn upload_patches_rejects_bitmaps_larger_than_the_texture_limit() {
    let (device, queue) = device_with_limits(wgpu::Limits {
        max_texture_dimension_2d: 256,
        ..wgpu::Limits::default()
    });
    let recon = with_patches(demo(2), 512, &[true; 2], None, None);
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    // Skipped rather than passed to wgpu, which would be a validation error.
    assert_eq!(patch_count(&r), 0);
}

#[test]
fn upload_patches_bounds_the_row_scan_by_the_shortest_array() {
    let (device, queue) = device();
    // 6 points and 6 frame rows, but only 2 bitmap rows.
    let recon = with_patches(demo(6), 16, &[true; 6], Some(2), None);
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    assert_eq!(patch_count(&r), 2);
}

#[test]
fn upload_patches_clears_stale_patches_when_reloading_without_them() {
    let (device, queue) = device();
    let with = with_patches(demo(4), 16, &[true; 4], None, None);
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &with, &SILENT);
    assert_eq!(patch_count(&r), 4);

    r.upload_patches(&device, &queue, RECON, &demo(4), &SILENT);

    let b = bundle(&r);
    assert_eq!(patch_count(&r), 0);
    // The whole patch half of the bundle goes, atlas and bind group with it.
    assert!(b.patch.is_none());
}

// ── resource bundles + pick bases ───────────────────────────────────────
//
// Two reconstructions at once is something the UI cannot do until phase 3 —
// which is exactly why the renderer has to be tested with two here.

/// Upload one node's points and frustums, the two counts pick bases are cut
/// from.
fn upload_node(r: &mut SceneRenderer, device: &wgpu::Device, id: ReconId, points: usize) {
    let recon = demo(points);
    r.upload_points(device, id, &recon, &SILENT);
    r.upload_frustums(device, id, &recon, 1.0, 1.0);
}

#[test]
fn two_nodes_upload_into_two_independent_bundles() {
    let (device, queue) = device();
    let mut r = SceneRenderer::new();

    let first = demo(12);
    let second = with_camera_model(demo(30), fisheye());
    r.upload_points(&device, RECON, &first, &SILENT);
    r.upload_thumbnails(&device, &queue, RECON, &first, None, &SILENT);
    r.upload_frustums(&device, RECON, &first, 1.0, 1.0);
    r.upload_points(&device, OTHER, &second, &SILENT);
    r.upload_thumbnails(&device, &queue, OTHER, &second, None, &SILENT);
    r.upload_frustums(&device, OTHER, &second, 1.0, 1.0);

    assert_eq!(r.recons.len(), 2);
    assert_eq!(bundle_of(&r, RECON).point_count, 12);
    assert_eq!(bundle_of(&r, OTHER).point_count, 30);
    // Each node keeps its own geometry: the pinhole node took the flat-quad
    // path while the fisheye node tessellated, and neither overwrote the other.
    assert_eq!(bundle_of(&r, RECON).image_quad_count, DEMO_IMAGES);
    assert_eq!(bundle_of(&r, RECON).distorted_quad_index_count, 0);
    assert_eq!(bundle_of(&r, OTHER).image_quad_count, 0);
    assert!(bundle_of(&r, OTHER).distorted_quad_index_count > 0);
}

#[test]
fn releasing_a_node_drops_only_its_bundle() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 12);
    upload_node(&mut r, &device, OTHER, 30);

    r.retain_nodes(|id| id != RECON);

    assert_eq!(r.recons.len(), 1);
    assert!(!r.recons.contains_key(&RECON));
    assert_eq!(bundle_of(&r, OTHER).point_count, 30);
    // The survivor slides down to the bottom of both index spaces.
    assert_eq!(bundle_of(&r, OTHER).point_pick_base, 0);
    assert_eq!(bundle_of(&r, OTHER).image_pick_base, 0);
}

#[test]
fn retain_nodes_releases_everything_that_left_the_scene() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 12);
    upload_node(&mut r, &device, OTHER, 30);

    r.retain_nodes(|id| id == OTHER);

    assert_eq!(r.recons.len(), 1);
    assert!(r.recons.contains_key(&OTHER));
}

#[test]
fn pick_bases_are_contiguous_and_non_overlapping() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 12);
    upload_node(&mut r, &device, OTHER, 30);

    let first = bundle_of(&r, RECON);
    let second = bundle_of(&r, OTHER);
    // Bases are handed out in ReconId order, and each range starts exactly
    // where the previous one ended — no gaps, no overlap.
    assert_eq!(first.point_pick_base, 0);
    assert_eq!(second.point_pick_base, first.point_count);
    assert_eq!(first.image_pick_base, 0);
    assert_eq!(second.image_pick_base, first.frustum_image_count);
    // The two index spaces are cut independently: 12 points but only 8 images
    // in the first node, so the second node's bases differ.
    assert_eq!(second.point_pick_base, 12);
    assert_eq!(second.image_pick_base, DEMO_IMAGES);
}

#[test]
fn a_pick_id_decodes_back_to_the_node_that_drew_it() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 12);
    upload_node(&mut r, &device, OTHER, 30);

    // Walk both ends of every range, which is where an off-by-one in the base
    // arithmetic would show up.
    for (id, points) in [(RECON, 12u32), (OTHER, 30u32)] {
        let b = bundle_of(&r, id);
        for local in [0, points - 1] {
            let pick_id = PICK_TAG_POINT | (b.point_pick_base + local);
            assert_eq!(
                r.decode_pick(pick_id),
                Some(PickTarget::Point(PointRef::new(id, local as usize))),
            );
        }
        for local in [0, DEMO_IMAGES - 1] {
            let pick_id = PICK_TAG_FRUSTUM | (b.image_pick_base + local);
            assert_eq!(
                r.decode_pick(pick_id),
                Some(PickTarget::Image(ImageRef::new(id, local as usize))),
            );
        }
    }

    // One past the last node's range belongs to nobody.
    let past_the_end = bundle_of(&r, OTHER).point_pick_base + 30;
    assert_eq!(r.decode_pick(PICK_TAG_POINT | past_the_end), None);
}

#[test]
fn a_non_interactive_node_writes_a_zero_pickable_flag_and_nothing_else_changes() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 12);
    upload_node(&mut r, &device, OTHER, 30);

    // The reference node: display-only, but still visible and still uploaded.
    r.set_node_display(
        RECON,
        NodeDisplay {
            interactive: false,
            ..NodeDisplay::default()
        },
    );

    let quiet = recon_uniforms(bundle_of(&r, RECON), 1.0, true);
    let live = recon_uniforms(bundle_of(&r, OTHER), 1.0, true);
    assert_eq!(
        quiet.pickable, 0,
        "the interaction cursor did not reach the GPU"
    );
    assert_eq!(
        live.pickable, 1,
        "the other node stopped being pickable too"
    );
    // Everything else about the node is untouched: it still draws, at its own
    // splat size, out of its own slice of the pick space.
    assert_eq!(quiet.point_size, bundle_of(&r, RECON).auto_point_size);
    assert_eq!(quiet.point_pick_base, bundle_of(&r, RECON).point_pick_base);
    assert_eq!(quiet.image_pick_base, bundle_of(&r, RECON).image_pick_base);

    // What its shaders write with `pickable == 0` is the background value, and
    // that decodes to nothing — so a readback over the node produces neither
    // hover nor selection, while the interactive node still resolves.
    assert_eq!(r.decode_pick(PICK_TAG_NONE), None);
    let live_id = PICK_TAG_POINT | bundle_of(&r, OTHER).point_pick_base;
    assert_eq!(
        r.decode_pick(live_id),
        Some(PickTarget::Point(PointRef::new(OTHER, 0))),
    );
}

#[test]
fn the_infinity_toggle_is_the_and_of_the_global_switch_and_the_node_switch() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 12);

    for (global, node, expected) in [
        (true, true, 1.0),
        (true, false, 0.0),
        (false, true, 0.0),
        (false, false, 0.0),
    ] {
        r.set_node_display(
            RECON,
            NodeDisplay {
                show_points_at_infinity: node,
                ..NodeDisplay::default()
            },
        );
        let uniforms = recon_uniforms(bundle(&r), 1.0, global);
        assert_eq!(
            uniforms.show_infinity, expected,
            "global={global}, node={node}"
        );
    }
}

#[test]
fn pick_bases_stay_consistent_under_add_and_remove_churn() {
    let (device, _queue) = device();
    let third = ReconId::from_raw(2);
    let mut r = SceneRenderer::new();

    upload_node(&mut r, &device, RECON, 12);
    upload_node(&mut r, &device, OTHER, 30);
    upload_node(&mut r, &device, third, 7);
    // Drop the middle node, then bring another one back — the churn that would
    // strand a stale base if reassignment were incremental.
    r.retain_nodes(|id| id != OTHER);
    upload_node(&mut r, &device, OTHER, 5);
    r.retain_nodes(|id| id != third);

    // Whatever the history, the invariant holds: bases in ReconId order,
    // contiguous from zero, each range exactly as long as its node's count.
    let mut ids: Vec<ReconId> = r.recons.keys().copied().collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![RECON, OTHER]);
    let (mut point_base, mut image_base) = (0, 0);
    for id in ids {
        let b = bundle_of(&r, id);
        assert_eq!(b.point_pick_base, point_base, "point base of {id:?}");
        assert_eq!(b.image_pick_base, image_base, "image base of {id:?}");
        point_base += b.point_count;
        image_base += b.frustum_image_count;
    }

    // And decode still lands in the right node afterwards.
    assert_eq!(
        r.decode_pick(PICK_TAG_POINT | 12),
        Some(PickTarget::Point(PointRef::new(OTHER, 0))),
    );
    assert_eq!(
        r.decode_pick(PICK_TAG_FRUSTUM | DEMO_IMAGES),
        Some(PickTarget::Image(ImageRef::new(OTHER, 0))),
    );
}

#[test]
fn the_length_scale_seed_is_the_smallest_across_loaded_nodes() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    assert_eq!(r.length_scale_seed(), None);

    upload_node(&mut r, &device, RECON, 12);
    let single = r.length_scale_seed().expect("one node seeds a scale");
    upload_node(&mut r, &device, OTHER, 4000);

    // A denser cloud has a smaller nearest-neighbour spacing, so adding it can
    // only lower the seed — and the union must never exceed either node's own.
    let both = r.length_scale_seed().expect("two nodes still seed a scale");
    assert!(
        both <= single,
        "{both} should not exceed the single-node {single}"
    );
}

// ── tint ────────────────────────────────────────────────────────────────

#[test]
fn a_nodes_tint_reaches_its_uniform_block_and_no_one_elses() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 12);
    upload_node(&mut r, &device, OTHER, 12);

    // An untinted node writes the "original colors" convention: a == 0, which
    // makes the shaders' `mix(color, tint.rgb, tint.a)` the identity.
    assert_eq!(recon_uniforms(bundle(&r), 1.0, true).tint_color, [0.0; 4]);

    let color = &TINT_PALETTE[4]; // Blue
    r.set_node_display(
        RECON,
        NodeDisplay {
            tint: NodeTint::Tint(color),
            ..NodeDisplay::default()
        },
    );

    let tinted = recon_uniforms(bundle_of(&r, RECON), 1.0, true).tint_color;
    assert_eq!(
        tinted,
        [
            egui::ecolor::linear_f32_from_gamma_u8(color.rgb[0]),
            egui::ecolor::linear_f32_from_gamma_u8(color.rgb[1]),
            egui::ecolor::linear_f32_from_gamma_u8(color.rgb[2]),
            crate::scene::TINT_STRENGTH,
        ],
    );
    assert_eq!(
        recon_uniforms(bundle_of(&r, OTHER), 1.0, true).tint_color,
        [0.0; 4],
        "tinting one node tinted the other's uniform block",
    );
}

/// `frustum.wgsl` decides what to tint from the alpha in the per-image color
/// buffer: below full alpha is the node's own frustum color and takes the tint,
/// full alpha is a highlight and keeps the color it was chosen for. That is a
/// contract with this CPU-side writer, so assert it here.
#[test]
fn every_frustum_highlight_color_is_written_at_the_full_alpha_the_tint_exempts() {
    use super::frustums::{frustum_colors, FRUSTUM_ALPHA_DEFAULT, FRUSTUM_ALPHA_HIGHLIGHT};

    let alpha = |packed: u32| packed >> 24;
    let colors = frustum_colors(8, Some(1), Some(5), &[2, 3], &[4, 6]);

    // Plain frustums: tintable.
    for &index in &[0usize, 7] {
        assert_eq!(alpha(colors[index]), FRUSTUM_ALPHA_DEFAULT);
        assert!(alpha(colors[index]) < FRUSTUM_ALPHA_HIGHLIGHT);
    }
    // The selected image, the selected point's track, and the selected
    // camera's siblings: highlights, and so exempt from the tint.
    for &index in &[1usize, 2, 3, 4, 6] {
        assert_eq!(
            alpha(colors[index]),
            FRUSTUM_ALPHA_HIGHLIGHT,
            "image {index} is a highlight but would be tinted",
        );
    }
    // The camera being viewed through is discarded outright.
    assert_eq!(colors[5], 0);
}

/// The three highlights are **ranked, not mixed**: selected image beats track
/// membership beats sharing the selected camera's intrinsics. An image is very
/// often all three at once — the photo you are looking at is in its own track
/// and shares its own lens — so what it is drawn as has to be decided rather
/// than blended.
#[test]
fn a_frustum_that_is_all_three_highlights_at_once_is_drawn_as_the_strongest() {
    use super::frustums::frustum_colors;

    // Image 0 is selected, in the track and a sibling; image 1 is both a track
    // camera and a sibling; image 2 is only a sibling.
    let all = frustum_colors(4, Some(0), None, &[0, 1], &[0, 1, 2]);
    let selected_only = frustum_colors(4, Some(0), None, &[], &[]);
    let track_only = frustum_colors(4, None, None, &[1], &[]);
    let sibling_only = frustum_colors(4, None, None, &[], &[2]);

    assert_eq!(all[0], selected_only[0], "selection lost to a weaker rank");
    assert_eq!(all[1], track_only[1], "the track lost to a weaker rank");
    assert_eq!(all[2], sibling_only[2], "the sibling color was not applied");
    // And the three are actually distinguishable, which is the point of
    // ranking them.
    assert_ne!(all[0], all[1]);
    assert_ne!(all[1], all[2]);
    assert_ne!(all[0], all[2]);
    // A frustum in none of them keeps the node's own color.
    assert_eq!(all[3], selected_only[3]);
}

// ── effective visibility (eye AND solo) ─────────────────────────────────

/// The draw filter and the bounds union read one flag, which `app.rs` composes
/// from the node's eye and the scene's solo. Hiding a node here is what soloing
/// its neighbour does.
#[test]
fn a_hidden_node_drops_out_of_every_pass_and_out_of_the_bounds() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 256);
    upload_node(&mut r, &device, OTHER, 256);
    // Move the second node well away, so a bounds union that still included it
    // could not possibly match the first node's alone.
    r.set_node_transform(OTHER, similarity(1.0));

    assert_eq!(r.drawn(|b| b.display.show_points).count(), 2);
    assert_eq!(r.drawn(|b| b.display.show_camera_images).count(), 2);
    let both = r.scene_bounds();

    r.set_node_display(
        OTHER,
        NodeDisplay {
            visible: false,
            ..NodeDisplay::default()
        },
    );

    assert_eq!(
        r.drawn(|b| b.display.show_points).count(),
        1,
        "a node that is not visible was still drawn"
    );
    assert_eq!(r.drawn(|b| b.display.show_camera_images).count(), 1);
    let solo_bounds = r.scene_bounds();
    let expected = bundle_of(&r, RECON)
        .world_bounds()
        .expect("uploaded bounds");
    assert!(
        (solo_bounds.0 - expected.0).norm() < 1e-9 && (solo_bounds.1 - expected.1).abs() < 1e-9,
        "the bounds still enclose the hidden node: {solo_bounds:?} vs {expected:?}",
    );
    assert!(solo_bounds.1 < both.1);

    // A node's own group eye still narrows what is drawn on top of that.
    r.set_node_display(
        RECON,
        NodeDisplay {
            show_points: false,
            ..NodeDisplay::default()
        },
    );
    assert_eq!(r.drawn(|b| b.display.show_points).count(), 0);
    assert_eq!(r.drawn(|b| b.display.show_camera_images).count(), 1);
}

/// With everything hidden the union falls back to all loaded nodes rather than
/// collapsing to a unit sphere at the origin — switching the last eye off, or
/// soloing a node and then hiding it, must not fling the camera.
#[test]
fn the_all_hidden_fallback_still_frames_the_loaded_nodes() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 256);
    let visible = r.scene_bounds();

    r.set_node_display(
        RECON,
        NodeDisplay {
            visible: false,
            ..NodeDisplay::default()
        },
    );

    assert_eq!(r.drawn(|b| b.display.show_points).count(), 0);
    let hidden = r.scene_bounds();
    assert!((hidden.0 - visible.0).norm() < 1e-9 && (hidden.1 - visible.1).abs() < 1e-9);
}

// ── node transforms ─────────────────────────────────────────────────────

/// A similarity with all three parts non-trivial, mirroring `align/tests.rs`.
fn similarity(scale: f64) -> Se3Transform {
    Se3Transform::new(
        RotQuaternion::from_axis_angle(nalgebra::Vector3::new(0.0, 0.0, 1.0), 0.5).unwrap(),
        nalgebra::Vector3::new(4.0, -2.5, 1.25),
        scale,
    )
}

#[test]
fn the_node_transform_reaches_the_gpu_as_the_model_matrix() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 12);
    upload_node(&mut r, &device, OTHER, 12);

    // The identity is what an unaligned node draws with, and is also the
    // baseline the aligned node below has to differ from.
    let before = recon_uniforms(bundle_of(&r, RECON), 1.0, true).model;
    assert_eq!(
        before,
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    );

    let t = similarity(2.0);
    r.set_node_transform(RECON, t.clone());
    let model = recon_uniforms(bundle_of(&r, RECON), 1.0, true).model;

    // Read the matrix back the way a vertex shader would — columns times the
    // point's components, plus the translation column — and check it against
    // the transform it was built from.
    let probe = nalgebra::Point3::new(0.7, -1.3, 2.1);
    let expected = t.apply_to_point(&probe);
    let mapped: Vec<f32> = (0..3)
        .map(|row| {
            model[0][row] * probe.x as f32
                + model[1][row] * probe.y as f32
                + model[2][row] * probe.z as f32
                + model[3][row]
        })
        .collect();
    for (got, want) in mapped.iter().zip([expected.x, expected.y, expected.z]) {
        assert!(
            (*got as f64 - want).abs() < 1e-5,
            "model matrix maps {probe:?} to {mapped:?}, not {expected:?}",
        );
    }
    // The last row stays affine, so `w` survives untouched and a direction fed
    // in with `w = 0` comes out rotated with the translation dropped.
    assert_eq!(
        [model[0][3], model[1][3], model[2][3], model[3][3]],
        [0.0, 0.0, 0.0, 1.0]
    );

    // And only the node it was set on moved.
    assert_eq!(
        recon_uniforms(bundle_of(&r, OTHER), 1.0, true).model,
        before
    );
}

#[test]
fn an_aligned_nodes_background_image_stays_in_front_of_the_camera() {
    use super::super::distorted_mesh::generate_bg_distorted_mesh;
    use super::super::uniforms::bg_image_uniforms;

    let recon = SfmrReconstruction::demo(64);
    let image = &recon.image_set.images[3];
    let camera = &recon.image_set.cameras[image.camera_index as usize];

    // A half-turn: the alignment between two solves that disagree about which
    // way the scene faces, and the one that makes a background image left in
    // the node's own frame end up directly behind the viewer.
    let t = Se3Transform::new(
        RotQuaternion::from_axis_angle(nalgebra::Vector3::new(0.0, 0.0, 1.0), std::f64::consts::PI)
            .unwrap(),
        nalgebra::Vector3::new(4.0, -2.5, 1.25),
        2.0,
    );

    // The viewport pose `enter_camera_view` builds for this image on this node.
    let (rotation, centre) = crate::viewer_3d::transformed_pose(image, &t);
    let mut viewport = crate::viewer_3d::ViewportCamera::default();
    viewport.camera.position = centre;
    viewport.camera.orientation = rotation;

    let uniforms = bg_image_uniforms(&viewport, 16.0 / 9.0, &t);
    let r = image.camera_to_world_rotation_flat();
    let (vertices, _) = generate_bg_distorted_mesh(camera, &r, BG_PINHOLE_SUBDIVISIONS);

    // `clip.w` is `-z_view` under the reversed-Z projection, so it is positive
    // exactly when a vertex is in front of the camera.
    let clip_w = |uniforms: &super::super::gpu_types::BgImageUniforms, d: [f32; 3]| {
        let world: Vec<f32> = (0..4)
            .map(|row| {
                uniforms.model[0][row] * d[0]
                    + uniforms.model[1][row] * d[1]
                    + uniforms.model[2][row] * d[2]
            })
            .collect();
        (0..4)
            .map(|i| uniforms.view_proj[i][3] * world[i])
            .sum::<f32>()
    };

    for v in &vertices {
        assert!(
            clip_w(&uniforms, v.position) > 0.0,
            "background vertex {:?} is behind the camera it is viewed through",
            v.position,
        );
    }

    // And it is the node transform that puts it there: the same rays without it
    // — the mesh drawn in the node's own frame — face the other way entirely.
    let unmodelled = super::super::gpu_types::BgImageUniforms {
        model: bg_image_uniforms(&viewport, 16.0 / 9.0, &Se3Transform::identity()).model,
        ..uniforms
    };
    for v in &vertices {
        assert!(
            clip_w(&unmodelled, v.position) < 0.0,
            "the fixture is meant to be a half-turn away from the camera",
        );
    }
}

#[test]
fn a_scaled_node_scales_its_splat_size_with_it() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 64);
    let native = recon_uniforms(bundle(&r), 1.0, true).point_size;

    r.set_node_transform(RECON, similarity(3.0));

    // The splat is billboarded in world space *after* the model matrix, so it
    // has to be scaled here or a magnified node would draw pinprick points.
    let scaled = recon_uniforms(bundle(&r), 1.0, true).point_size;
    assert!(
        (scaled - native * 3.0).abs() < 1e-6 * native.max(1.0),
        "{scaled} should be 3x the node-native {native}",
    );
    // The global HUD multiplier still multiplies on top of it.
    assert!(
        (recon_uniforms(bundle(&r), 2.0, true).point_size - scaled * 2.0).abs()
            < 1e-6 * native.max(1.0),
    );
}

#[test]
fn the_scene_bounds_follow_a_transformed_node() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 256);
    let (centre, radius) = r.scene_bounds();

    let t = similarity(2.0);
    r.set_node_transform(RECON, t.clone());

    let (moved_centre, moved_radius) = r.scene_bounds();
    let expected_centre = t.apply_to_point(&centre);
    assert!(
        (moved_centre - expected_centre).norm() < 1e-9,
        "bounds centre {moved_centre:?} should be the transformed {expected_centre:?}",
    );
    assert!((moved_radius - radius * 2.0).abs() < 1e-9);
}

#[test]
fn the_length_scale_seed_scales_with_the_node_transform() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 256);
    let native = r.length_scale_seed().expect("one node seeds a scale");

    r.set_node_transform(RECON, similarity(4.0));

    // `length_scale` is a world-space length; the node's own nearest-neighbour
    // spacings are not, so a scaled node has to re-seed it. This is what
    // dissolves the shared-frustum-size compromise once two nodes are aligned.
    let scaled = r.length_scale_seed().expect("still seeds a scale");
    assert!(
        (scaled - native * 4.0).abs() < 1e-4 * native,
        "{scaled} should be 4x the node-native {native}",
    );
}

#[test]
fn resetting_a_node_transform_puts_its_bounds_back() {
    let (device, _queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 256);
    let before = r.scene_bounds();

    r.set_node_transform(RECON, similarity(2.0));
    r.set_node_transform(RECON, Se3Transform::identity());

    let after = r.scene_bounds();
    assert!((after.0 - before.0).norm() < 1e-9);
    assert!((after.1 - before.1).abs() < 1e-9);
}

// ── track rays ──────────────────────────────────────────────────────────

/// `p` as a homogeneous point, for comparing against an instance's ends.
fn homogeneous(p: nalgebra::Point3<f64>, w: f32) -> [f32; 4] {
    [p.x as f32, p.y as f32, p.z as f32, w]
}

/// Whether two homogeneous ends agree to within `tolerance` in every
/// component.
fn near(a: [f32; 4], b: [f32; 4], tolerance: f32) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance)
}

/// The place an instance's end names, ignoring its `w`.
fn place(end: [f32; 4]) -> nalgebra::Point3<f64> {
    nalgebra::Point3::new(end[0] as f64, end[1] as f64, end[2] as f64)
}

#[test]
fn track_rays_are_built_through_the_owning_nodes_transform() {
    let recon = demo_without_keypoints(4);
    let cache = sift_cache(recon.image_set.images.len(), 8);
    let t = similarity(2.0);

    let native = track_ray_instances(&edited_of(&recon), point(0), &cache, &identity());
    let moved = track_ray_instances(&edited_of(&recon), point(0), &cache, &t);

    // The store has no per-recon `model` matrix, so the transform has to be
    // applied on the CPU or the rays would stay behind when the node they
    // belong to moves. A finite point's rays run between two places, and each
    // goes through the whole similarity.
    assert_eq!(native.len(), 2);
    assert_eq!(native.len(), moved.len());
    for (a, b) in native.iter().zip(moved.iter()) {
        for (raw, mapped) in [(a.a, b.a), (a.b, b.b)] {
            assert_eq!((raw[3], mapped[3]), (1.0, 1.0), "both ends are places");
            let expected = t.apply_to_point(&place(raw));
            assert!(
                near(mapped, homogeneous(expected, 1.0), 1e-4),
                "end {mapped:?} should be {expected:?}"
            );
        }
    }
}

/// A ray to a finite point runs from the observing camera's centre to the
/// nearest point on the observation ray to the 3D point, so the gap between
/// its end and the point is the reprojection error.
#[test]
fn a_finite_point_s_rays_end_at_the_nearest_point_to_it() {
    let recon = demo_without_keypoints(4);
    let cache = sift_cache(recon.image_set.images.len(), 8);
    let edited = edited_of(&recon);
    let rays = track_ray_instances(&edited, point(0), &cache, &identity());

    let view = edited.point(0).expect("point 0");
    let target = view.point().position;
    let observations = view.observations();
    assert_eq!(rays.len(), 2);
    assert_eq!(observations.len(), 2);
    for (ray, obs) in rays.iter().zip(observations.iter()) {
        let centre = recon.image_set.images[obs.image_index as usize].camera_center();
        assert!(near(ray.a, homogeneous(centre, 1.0), 1e-5), "{ray:?}");
        assert_eq!(ray.b[3], 1.0, "a finite point's ray ends at a place");
        let end = place(ray.b);
        let along = end - centre;
        assert!(along.norm() > 1e-3, "the ray has length");
        // The nearest point: the gap to the 3D point is square to the ray.
        let gap = target - end;
        assert!(
            gap.dot(&along.normalize()).abs() < 1e-4 * gap.norm().max(1.0),
            "the end {end:?} is not the nearest point to {target:?}"
        );
    }
}

/// A point at infinity's rays end at the observation direction, `w = 0`,
/// turned by the node's rotation alone: the similarity's scale and translation
/// do not move a direction. Nothing stops them at a length.
#[test]
fn a_point_at_infinity_s_rays_end_at_a_direction_turned_by_the_rotation_only() {
    let mut recon = demo_without_keypoints(4);
    recon.point_set.points[0].w = 0.0;
    assert!(recon.point_set.points[0].is_at_infinity());
    let cache = sift_cache(recon.image_set.images.len(), 8);
    let t = similarity(3.0);

    let native = track_ray_instances(&edited_of(&recon), point(0), &cache, &identity());
    let moved = track_ray_instances(&edited_of(&recon), point(0), &cache, &t);

    assert_eq!(native.len(), 2);
    for (raw, mapped) in native.iter().zip(&moved) {
        assert_eq!(raw.a[3], 1.0, "the camera's end is a place");
        assert_eq!(
            (raw.b[3], mapped.b[3]),
            (0.0, 0.0),
            "the far end is a direction"
        );
        let d = place(raw.b).coords;
        assert!(
            (d.norm() - 1.0).abs() < 1e-5,
            "a unit direction, not a length: {d:?}"
        );
        let turned = t.rotation.rotate_vector(&d);
        assert!(
            near(mapped.b, homogeneous(turned.into(), 0.0), 1e-5),
            "{:?} should be {turned:?}, the direction turned and neither scaled nor moved",
            mapped.b
        );
        // The camera's end is still a place, through the whole similarity.
        let centre = t.apply_to_point(&place(raw.a));
        assert!(near(mapped.a, homogeneous(centre, 1.0), 1e-4));
    }
}

/// The direction a ray to a point at infinity ends at projects where that
/// point's own splat is drawn, through a node transform with all three parts:
/// the overlay shader's `to_clip` of the direction against the point shader's
/// `view_proj * (model * vec4(direction, 0))`, with the point at infinity
/// stored in the direction its first observation sees it in. Both pin the
/// direction's depth at `INF_DEPTH`.
#[test]
fn a_ray_to_a_point_at_infinity_ends_on_the_point_s_splat() {
    use super::super::bench_track::{bench_track_uniforms, OverlayView};
    use super::super::uniforms::model_matrix;

    let mut recon = demo_without_keypoints(4);
    let cache = sift_cache(recon.image_set.images.len(), 8);
    recon.point_set.points[0].w = 0.0;
    let seen = track_ray_instances(&edited_of(&recon), point(0), &cache, &identity())[0].b;
    recon.point_set.points[0].position = place(seen);
    let t = similarity(3.0);
    let ray = track_ray_instances(&edited_of(&recon), point(0), &cache, &t)[0];

    // A camera somewhere else, looking near the direction the node turns the
    // point to, so the splat lands on screen but not at its centre.
    let d = t.rotation.rotate_vector(&place(seen).coords);
    let position = nalgebra::Point3::new(7.0, -3.0, 2.0);
    let off = d.cross(&nalgebra::Vector3::z()).normalize() * 0.2;
    let camera = crate::viewer_3d::ViewportCamera {
        camera: sfmtool_core::Camera::look_at(position, position + d + off, nalgebra::Vector3::z()),
        ..Default::default()
    };
    let uniforms = bench_track_uniforms(&camera, (800, 600), 1.0, OverlayView::default());
    let mat = |m: [[f32; 4]; 4]| nalgebra::Matrix4::from_fn(|r, c| m[c][r] as f64);
    let vec = |v: [f32; 4]| nalgebra::Vector4::from_fn(|r, _| v[r] as f64);

    // bench_track.wgsl: `to_clip(to_view(b, false))`.
    let ray_clip = mat(uniforms.proj) * (mat(uniforms.view) * vec(ray.b));
    // points.wgsl: the splat's centre.
    let stored = homogeneous(recon.point_set.points[0].position, 0.0);
    let splat_clip = mat(uniforms.view_proj) * (mat(model_matrix(&t)) * vec(stored));
    assert!(ray_clip.w > 0.0 && splat_clip.w > 0.0, "both in front");
    let ray_ndc = ray_clip.xy() / ray_clip.w;
    let splat_ndc = splat_clip.xy() / splat_clip.w;
    assert!(
        splat_ndc.norm() > 0.05 && splat_ndc.norm() < 1.0,
        "on screen, off centre: {splat_ndc:?}"
    );
    assert!(
        (ray_ndc - splat_ndc).norm() < 1e-4,
        "the ray ends at {ray_ndc:?} and the splat is at {splat_ndc:?}"
    );

    // Both shaders pin a direction at INF_DEPTH.
    let bench = include_str!("../../shaders/bench_track.wgsl");
    let points = include_str!("../../shaders/points.wgsl");
    assert!(bench
        .lines()
        .any(|l| l.trim() == "return vec4<f32>(clip.xy, INF_DEPTH * clip.w, clip.w);"));
    assert!(points.lines().any(|l| l.trim()
        == "out.clip_pos = vec4<f32>(ndc_xy * clip_c.w, INF_DEPTH * clip_c.w, clip_c.w);"));
}

/// Every ray is a segment in the rays' orange and width, held at
/// `BEHIND_OPACITY` behind the scene and not pulled toward the eye, for a
/// finite point and for a point at infinity alike.
#[test]
fn track_rays_are_held_unpulled_segments_in_the_rays_orange() {
    let mut recon = demo_without_keypoints(4);
    recon.point_set.points[1].w = 0.0;
    let cache = sift_cache(recon.image_set.images.len(), 8);
    for p in [0, 1] {
        let rays = track_ray_instances(&edited_of(&recon), point(p), &cache, &identity());
        assert_eq!(rays.len(), 2);
        for ray in rays {
            assert_eq!(ray.kind, OverlayInstance::SEGMENT);
            assert_eq!(ray.flags, OverlayInstance::HOLD, "held, and not pulled");
            assert_eq!(ray.color.to_le_bytes(), TRACK_RAY_COLOR);
            assert_eq!(ray.half_width, TRACK_RAY_HALF_WIDTH);
            assert_eq!((ray.radius, ray.inset), (0.0, [0.0, 0.0]));
        }
    }
}

#[test]
fn upload_track_rays_writes_one_ray_per_cached_observation_into_the_store() {
    use super::super::overlay_ribbons::{OverlayTarget, ProducerId};
    let (device, queue) = device();
    let recon = demo_without_keypoints(4);
    // Point 3, not 0: demo sets feature_indexes[i] = i, so a non-zero point
    // makes the obs_start + k -> feature_indexes -> cache lookup chain
    // load-bearing rather than always resolving index 0.
    let cache = sift_cache(recon.image_set.images.len(), 8);
    let mut r = SceneRenderer::new();

    r.upload_track_rays(
        &device,
        &queue,
        &edited_of(&recon),
        point(3),
        &cache,
        &identity(),
    );

    // Demo gives every point two observations.
    assert_eq!(r.track_ray_count(), 2);
    assert_eq!(
        r.track_rays(),
        track_ray_instances(&edited_of(&recon), point(3), &cache, &identity())
    );
    let drawn: Vec<_> = r
        .overlay_ribbons
        .draws(OverlayTarget::Scene)
        .map(|(producer, range)| (producer, range.len()))
        .collect();
    assert_eq!(
        drawn,
        [(ProducerId::TrackRays, 2)],
        "drawn on the scene target"
    );
}

#[test]
fn upload_track_rays_skips_observations_with_no_cached_features() {
    let (device, queue) = device();
    let recon = demo_without_keypoints(4);
    let mut r = SceneRenderer::new();

    // Empty cache — a missing `.sift` companion must draw no ray at all
    // rather than a misleading one.
    r.upload_track_rays(
        &device,
        &queue,
        &edited_of(&recon),
        point(0),
        &HashMap::new(),
        &identity(),
    );

    assert_eq!(r.track_ray_count(), 0);
}

#[test]
fn upload_track_rays_skips_feature_indexes_past_a_truncated_cache() {
    let (device, queue) = device();
    let recon = demo_without_keypoints(4);
    // Cache present but holding zero features, so every lookup misses.
    let cache = sift_cache(recon.image_set.images.len(), 0);
    let mut r = SceneRenderer::new();

    r.upload_track_rays(
        &device,
        &queue,
        &edited_of(&recon),
        point(0),
        &cache,
        &identity(),
    );

    assert_eq!(r.track_ray_count(), 0);
}

#[test]
fn upload_track_rays_reads_inline_keypoints_without_a_sift_cache() {
    let (device, queue) = device();
    let recon = with_embedded_keypoints(demo(4));
    let mut r = SceneRenderer::new();

    r.upload_track_rays(
        &device,
        &queue,
        &edited_of(&recon),
        point(0),
        &HashMap::new(),
        &identity(),
    );

    // Embedded-patch reconstructions carry keypoints inline, so no cache is
    // consulted and the rays still build.
    assert_eq!(r.track_ray_count(), 2);
}

/// A `sift_files` reconstruction that carries its keypoints draws its rays
/// through them, whether the `.sift` files gave nothing or the cache holds
/// features at other pixels.
#[test]
fn track_rays_read_a_sift_files_reconstructions_inline_keypoints_first() {
    let mut recon = demo(4);
    let observations = recon.point_set.tracks.len();
    recon.point_set.keypoints_xy = Some(Array2::from_elem((observations, 2), 100.0));
    assert!(recon.feature_indexes().is_some(), "a sift_files value");
    let rays = |recon: &SfmrReconstruction, cache: &HashMap<_, _>| {
        endpoints(&track_ray_instances(
            &edited_of(recon),
            point(3),
            cache,
            &identity(),
        ))
    };
    let elsewhere = sift_cache(recon.image_set.images.len(), 8);
    let expected = rays(&with_embedded_keypoints(demo(4)), &HashMap::new());
    assert_eq!(expected.len(), 2);

    assert_eq!(rays(&recon, &HashMap::new()), expected);
    assert_eq!(rays(&recon, &elsewhere), expected);
    // The cache alone draws them somewhere else.
    let keypointless = crate::test_support::without_inline_keypoints(recon);
    assert_ne!(rays(&keypointless, &elsewhere), expected);
}

/// The ends of one build, in a shape that compares.
fn endpoints(rays: &[OverlayInstance]) -> Vec<[[f32; 4]; 2]> {
    rays.iter().map(|ray| [ray.a, ray.b]).collect()
}

/// The rays are geometry and not just a gate: a version that moves the selected
/// point puts every endpoint somewhere else, and an undo puts them back.
///
/// Driven through a real edit rather than by editing a value in place, because
/// the question is about the two things the frame holds together -- the point
/// and the version it is read out of.
#[test]
fn track_rays_follow_the_version_under_the_selection() {
    let (mut state, id) = crate::state::edits::tests::adjustable_state();
    let selected = PointRef::new(id, 0);
    let built = |state: &crate::state::AppState| {
        let node = state.node(id).expect("the node is loaded");
        endpoints(&track_ray_instances(
            node.edited(),
            selected,
            &state.sift_cache,
            &identity(),
        ))
    };

    let before = built(&state);
    assert!(!before.is_empty(), "the fixture draws rays at all");

    state
        .start_bundle_adjust(id, &sfmtool_core::BundleAdjustOptions::default(), true)
        .expect("the fixture is well posed");
    state.finish_background_tasks();
    let after = built(&state);
    assert_ne!(
        before, after,
        "the adjustment moved the point and the rays stayed where they were",
    );

    state.undo(id).expect("there is an adjustment to undo");
    assert_eq!(
        built(&state),
        before,
        "the undo left the rays on the version it stepped off",
    );
}

/// The same question across a commit, which renumbers the point as well as
/// moving it: the rays are built for the index the commit wrote, and the value
/// they come out of is the one it pushed.
#[test]
fn track_rays_follow_a_committed_track_to_its_new_index() {
    let (mut state, id) = crate::bench::tests::state();
    let label = crate::bench::tests::put_on_bench(&mut state, id);
    let origin = PointRef::new(id, 2);
    state.select_point(origin);
    let built = |state: &crate::state::AppState, point: PointRef| {
        let node = state.node(id).expect("the node is loaded");
        endpoints(&track_ray_instances(
            node.edited(),
            point,
            &state.sift_cache,
            &identity(),
        ))
    };
    let before = built(&state, origin);
    assert!(!before.is_empty(), "the fixture draws rays at all");

    let written = state.commit_bench_track(id, &label).expect("a track stage");

    let point = state.selected_point.expect("the commit selected its point");
    assert_eq!(point.point, written.point, "the selection is the commit's");
    assert!(
        built(&state, point)
            .iter()
            .all(|ray| ray[0][0].is_finite() && ray[1][0].is_finite()),
        "the written point draws rays of its own",
    );
    assert!(
        built(&state, origin).is_empty(),
        "the replaced index still draws rays, and they are what would be left \
         on screen",
    );
}

#[test]
fn clear_track_rays_empties_their_region_and_keeps_its_room() {
    use super::super::overlay_ribbons::{OverlayTarget, ProducerId};
    let (device, queue) = device();
    let recon = demo_without_keypoints(4);
    let cache = sift_cache(recon.image_set.images.len(), 8);
    let mut r = SceneRenderer::new();
    r.upload_track_rays(
        &device,
        &queue,
        &edited_of(&recon),
        point(0),
        &cache,
        &identity(),
    );
    assert_eq!(r.track_ray_count(), 2);

    r.clear_track_rays(&device, &queue);

    assert_eq!(r.track_ray_count(), 0);
    let region = r.overlay_ribbons.region(ProducerId::TrackRays);
    assert_eq!(region.map(|(_, _, capacity)| capacity), Some(64));
    assert_eq!(r.overlay_ribbons.drawn_count(OverlayTarget::Scene), 0);
}

// ── background image ────────────────────────────────────────────────────

/// Name of the background image written into the fixture directory.
const BG_NAME: &str = "bg.png";

/// Write an 8x4 PNG into a temporary directory of the test's own and point
/// the reconstruction's first image at it. The returned `TempDir` cleans up on
/// drop, including when a test panics.
fn recon_with_real_bg_image(tag: &str) -> (SfmrReconstruction, tempfile::TempDir) {
    let dir = tempfile::Builder::new()
        .prefix(&format!("sfm-explorer-upload-tests-{tag}-"))
        .tempdir()
        .expect("create temp dir");
    image::RgbImage::new(8, 4)
        .save(dir.path().join(BG_NAME))
        .expect("write test png");

    let mut recon = demo(4);
    recon.workspace_dir = dir.path().to_path_buf();
    recon.image_set.images[0].name = BG_NAME.to_string();
    (recon, dir)
}

/// The photograph cache's pyramid of a `width` x `height` RGB photograph: the
/// depth `PhotographCache` builds, so the levels are the ones the background
/// chooses among in the viewer.
fn pyramid_of(width: u32, height: u32) -> Arc<ImageU8Pyramid> {
    let data = (0..width * height * 3).map(|i| (i % 251) as u8).collect();
    Arc::new(
        ImageU8Pyramid::from_image(
            ImageU8::new(width, height, 3, data).unwrap(),
            ImageU8Pyramid::full_levels(width, height),
            Gamma::SRGB,
        )
        .unwrap(),
    )
}

/// The sizes of the levels `pyramid_of` would build, without the pixels, for
/// photographs too large to allocate in a test.
fn level_sizes_of(width: u32, height: u32) -> Vec<(u32, u32)> {
    let mut sizes = vec![(width, height)];
    while sizes.len() < ImageU8Pyramid::full_levels(width, height) {
        let (w, h) = *sizes.last().unwrap();
        sizes.push((w / 2, h / 2));
    }
    sizes
}

/// A renderer whose viewport is `width` x `height` physical pixels.
fn renderer_at(width: u32, height: u32) -> SceneRenderer {
    let mut r = SceneRenderer::new();
    r.current_size = (width, height);
    r
}

/// What the background's two closures answer on one frame.
enum Answer<'a> {
    /// The photograph is held: its layout, and any level whole.
    Held(&'a Arc<ImageU8Pyramid>),
    /// Its layout is being read.
    Loading,
    /// Its layout is known and the level is being read.
    LevelLoading(&'a Arc<ImageU8Pyramid>),
    /// Its layout cannot be read.
    Unreadable,
    /// Its layout is known and its level cannot be read.
    LevelUnreadable(&'a Arc<ImageU8Pyramid>),
    /// A frame that must not ask for the photograph.
    NotAsked,
}

/// The layout the cache gives `pyramid`'s photograph.
fn layout_of(pyramid: &ImageU8Pyramid) -> Arc<PyramidLayout> {
    let [width, height] = pyramid.level_full_size(0);
    let layout = PyramidLayout::for_size(width, height, None, 512).unwrap();
    assert_eq!(layout.levels(), pyramid.num_levels());
    Arc::new(layout)
}

/// One frame of the background of `image`, its closures answering `answer`.
fn bg_frame(
    r: &mut SceneRenderer,
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    recon: &SfmrReconstruction,
    image: ImageRef,
    answer: Answer<'_>,
) {
    let layout = || match &answer {
        Answer::Held(pyramid)
        | Answer::LevelLoading(pyramid)
        | Answer::LevelUnreadable(pyramid) => DisplayLayout::Known(layout_of(pyramid)),
        Answer::Loading => DisplayLayout::Loading,
        Answer::Unreadable => DisplayLayout::Unreadable,
        Answer::NotAsked => panic!("the background asked for the photograph again"),
    };
    let level = |_: &Arc<PyramidLayout>, l: usize| match &answer {
        Answer::Held(pyramid) => {
            let level = pyramid.level(l);
            DisplayLevel::Ready(Arc::new(
                ImageU8::new(
                    level.width(),
                    level.height(),
                    level.channels(),
                    level.data().to_vec(),
                )
                .unwrap(),
            ))
        }
        Answer::LevelLoading(_) => DisplayLevel::Loading,
        Answer::LevelUnreadable(_) => DisplayLevel::Unreadable,
        _ => panic!("a level asked for without a layout"),
    };
    r.upload_bg_image(device, queue, recon, image, layout, level);
}

fn bg_texture_size(r: &SceneRenderer) -> Option<(u32, u32)> {
    r.bg_image_texture.as_ref().map(|t| (t.width(), t.height()))
}

fn bg_loaded_image(r: &SceneRenderer) -> Option<ImageRef> {
    r.bg_image_loaded.as_ref().map(|loaded| loaded.image)
}

#[test]
fn the_background_level_covers_the_viewport_within_the_texture_limit() {
    // The 200-megapixel photograph: 16320, 8160, 4080, 2040, 1020 … px long.
    let phone = level_sizes_of(16320, 12240);
    assert_eq!(phone[2], (4080, 3060));
    assert_eq!(background_level(&phone, 3840, 8192), Some(2));
    assert_eq!(background_level(&phone, 1920, 8192), Some(3));
    // A level exactly as long as the viewport covers it; one pixel more does
    // not.
    assert_eq!(background_level(&phone, 4080, 8192), Some(2));
    assert_eq!(background_level(&phone, 4081, 8192), Some(1));
    // A viewport longer than the photograph: the finest level that fits the
    // limit, level 1 under 8192 and level 0 under 16384.
    assert_eq!(background_level(&phone, 20000, 8192), Some(1));
    assert_eq!(background_level(&phone, 20000, 16384), Some(0));
    // The limit forcing a coarser level than the viewport asks for: 2000 px
    // would cover 1920, but only 1000 px fits a limit of 1024.
    let photo = level_sizes_of(4000, 3000);
    assert_eq!(background_level(&photo, 1920, 8192), Some(1));
    assert_eq!(background_level(&photo, 1920, 1024), Some(2));
    // The test data's 270 x 480: shorter than the viewport, so level 0.
    assert_eq!(
        background_level(&level_sizes_of(270, 480), 1920, 8192),
        Some(0)
    );
    // A tiny viewport gets the coarsest level.
    let seoul = level_sizes_of(270, 480);
    assert_eq!(background_level(&seoul, 1, 8192), Some(seoul.len() - 1));
    // A pyramid with no level inside the limit draws nothing.
    assert_eq!(background_level(&level_sizes_of(9000, 1), 1920, 8192), None);
}

#[test]
fn the_texture_coordinates_scale_by_the_pixels_a_level_covers() {
    // 67 x 33 halves to 33 x 16 and 16 x 8: level 2 covers 64 x 32 of the
    // photograph's pixels, so a coordinate across the photograph stretches by
    // 67 / 64 and 33 / 32 to land on the texel that covers it.
    let pyramid = pyramid_of(67, 33);
    let size_of = |l: usize| (pyramid.level(l).width(), pyramid.level(l).height());
    assert_eq!(size_of(2), (16, 8));
    assert_eq!(level_uv_scale((67, 33), size_of(0), 0), [1.0, 1.0]);
    assert_eq!(
        level_uv_scale((67, 33), size_of(1), 1),
        [67.0 / 66.0, 33.0 / 32.0]
    );
    assert_eq!(
        level_uv_scale((67, 33), size_of(2), 2),
        [67.0 / 64.0, 33.0 / 32.0]
    );
    // Even sizes cover the photograph exactly.
    assert_eq!(level_uv_scale((64, 32), (16, 8), 2), [1.0, 1.0]);

    // The mesh carries the scale: each texture coordinate is the unscaled
    // one times it, so the photograph's far corner lands past the level's.
    let recon = demo(4);
    let scale = [67.0 / 64.0, 33.0 / 32.0];
    let (whole, _) = super::bg_image::bg_image_mesh(&recon, 0, [1.0, 1.0]);
    let (scaled, _) = super::bg_image::bg_image_mesh(&recon, 0, scale);
    assert!(whole.iter().any(|v| v.uv == [1.0, 1.0]));
    for (w, s) in whole.iter().zip(&scaled) {
        assert_eq!(s.uv, [w.uv[0] * scale[0], w.uv[1] * scale[1]]);
    }
}

#[test]
fn the_background_draws_the_level_its_viewport_needs_and_chooses_again_on_a_resize() {
    let (device, queue) = device();
    let recon = demo(4);
    let pyramid = pyramid_of(67, 33);

    // A viewport 40 px long needs level 0, the only level at least 40 long.
    let mut r = renderer_at(40, 30);
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(0),
        Answer::Held(&pyramid),
    );
    assert_eq!(bg_texture_size(&r), Some((67, 33)));
    assert_eq!(r.bg_image_mesh_key.as_ref().unwrap().uv_scale, [1.0, 1.0]);

    // 20 px long: level 1, 33 x 16, with its texture coordinates scaled.
    r.current_size = (20, 10);
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(0),
        Answer::Held(&pyramid),
    );
    assert_eq!(bg_texture_size(&r), Some((33, 16)));
    assert_eq!(
        r.bg_image_mesh_key.as_ref().unwrap().uv_scale,
        [67.0 / 66.0, 33.0 / 32.0]
    );

    // A resize that keeps the level asks for nothing and keeps the texture.
    r.current_size = (30, 10);
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(0),
        Answer::NotAsked,
    );
    assert_eq!(bg_texture_size(&r), Some((33, 16)));
    assert_eq!(bg_loaded_image(&r), Some(image(0)));
}

#[test]
fn a_photograph_wider_than_the_texture_limit_never_makes_a_texture_over_it() {
    // The device's default limit is 8192. A viewport wider than the
    // photograph would ask for level 0, 8200 px; the limit holds it to level
    // 1. Creating a texture over the limit is a wgpu validation error, which
    // panics on this device.
    let (device, queue) = device();
    let limit = device.limits().max_texture_dimension_2d;
    assert_eq!(limit, 8192);
    let recon = demo(4);
    let mut r = renderer_at(16000, 9000);
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(0),
        Answer::Held(&pyramid_of(8200, 6)),
    );
    assert_eq!(bg_texture_size(&r), Some((4100, 3)));
    assert_eq!(r.bg_image_loaded.as_ref().unwrap().level, 1);
}

/// A cache of `budget_bytes`.
fn bg_cache(budget_bytes: u64) -> Arc<PhotographCache> {
    Arc::new(PhotographCache::new(PhotographCacheOptions {
        budget_bytes,
        ..Default::default()
    }))
}

/// One frame of the background of image `index` of `recon` as the app draws
/// it, through `display_layout` and `display_level`.
fn bg_frame_from_cache(
    r: &mut SceneRenderer,
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    recon: &SfmrReconstruction,
    index: usize,
    (cache, requests): (&Arc<PhotographCache>, &PhotographRequests),
) {
    let path = photograph_path(recon, index).unwrap();
    let source = PhotographSource {
        cache,
        requests,
        path: &path,
    };
    let ctx = egui::Context::default();
    r.upload_bg_image(
        device,
        queue,
        recon,
        image(index),
        || display_layout(source, &ctx),
        |layout, level| display_level(source, layout, level, &ctx),
    );
}

/// The photograph is read off the calling thread, its header and then its
/// level, each asked for once however many frames look while it runs, with a
/// budget and with a cache that keeps nothing, and it is drawn once it lands.
#[test]
fn a_photograph_is_read_off_the_calling_thread_and_drawn_once_it_lands() {
    for budget in [1 << 30, 0] {
        let (device, queue) = device();
        let (recon, dir) = recon_with_real_bg_image("load");
        let cache = bg_cache(budget);
        let (requests, queue_of_tasks) = PhotographRequests::queued();
        let mut r = renderer_at(64, 64);
        let gpu = (&device, &queue);
        for _ in 0..2 {
            bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));
        }
        assert_eq!(queue_of_tasks.len(), 1, "one header read");
        assert_eq!(queue_of_tasks.run_off_this_thread(), 1);
        for _ in 0..2 {
            bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));
            assert!(r.bg_image_texture.is_none(), "drawn before it landed");
        }
        assert_eq!(queue_of_tasks.len(), 1, "one level read");
        assert_eq!(cache.stats().decodes, 0, "nothing decoded on this thread");
        assert_eq!(queue_of_tasks.run_off_this_thread(), 1);
        assert_eq!(cache.stats().decodes, 1);
        bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));

        assert_eq!(bg_texture_size(&r), Some((8, 4)), "budget {budget}");
        assert_eq!(bg_loaded_image(&r), Some(image(0)));
        assert_eq!(
            requests.kept_levels().len(),
            1,
            "the level is kept after it is handed over"
        );
        // Pinhole cameras get the coarsest background mesh: two triangles.
        let n = BG_PINHOLE_SUBDIVISIONS + 1;
        assert_eq!(
            r.bg_image_distorted_index_count,
            ((n - 1) * (n - 1) * 6) as u32
        );
        assert!(r.bg_image_distorted_vertex_buffer.is_some());
        // Held, so later frames ask for nothing.
        bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));
        assert_eq!(queue_of_tasks.len(), 0);
        drop(dir);
    }
}

/// A photograph 1 px wide or high whose longer side covers the viewport more
/// than twice over is drawn from level 0, its only level, and decoded once
/// however many frames are drawn, with a cache budget and with one of 0.
#[test]
fn a_background_one_pixel_wide_or_high_is_drawn_and_decoded_once() {
    for (size, budget) in [
        ((1, 5), 1 << 30),
        ((1, 5), 0),
        ((5, 1), 1 << 30),
        ((5, 1), 0),
    ] {
        let (device, queue) = device();
        let (recon, dir) = recon_with_real_bg_image("narrow");
        image::RgbImage::new(size.0, size.1)
            .save(dir.path().join(BG_NAME))
            .unwrap();
        let cache = bg_cache(budget);
        let (requests, tasks) = PhotographRequests::queued();
        let mut r = renderer_at(2, 2);
        for _ in 0..6 {
            bg_frame_from_cache(&mut r, (&device, &queue), &recon, 0, (&cache, &requests));
            tasks.run_off_this_thread();
        }
        assert_eq!(bg_texture_size(&r), Some(size), "budget {budget}");
        assert_eq!(cache.stats().decodes, 1, "{size:?}, budget {budget}");
        assert_eq!(tasks.len(), 0, "{size:?}, budget {budget}");
    }
}

/// While *Build mipmaps* makes an out-of-core photograph's mipmap, held once
/// the build has published the coarsest level, the background draws that
/// level: level 4 of the 1600 x 200 photograph read with tiles of 128 px,
/// 100 x 12, with its texture coordinates scaled for it, copied into a
/// texture once however many frames ask, with no task started. Before it is
/// published nothing is drawn; once the run has ended the photograph's own
/// level is asked for, the coarsest level kept while it loads. With a budget
/// smaller than the photograph and with one of 0.
#[test]
fn a_photograph_whose_mipmap_is_being_made_draws_its_coarsest_level_as_the_background() {
    use crate::state::build_mipmaps::tests::{
        cache_for, out_of_core_workspace, run_held_once_published,
    };
    for budget in [20_000, 0] {
        let (device, queue) = device();
        let (dir, _) = out_of_core_workspace(1);
        let mut recon = demo(4);
        recon.workspace_dir = dir.path().to_path_buf();
        recon.image_set.images[0].name = "0.png".to_string();
        let cache = cache_for(budget, 1);
        let (requests, tasks) = PhotographRequests::queued();
        let mut r = renderer_at(256, 256);
        let gpu = (&device, &queue);
        bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));
        assert_eq!(tasks.run_off_this_thread(), 1, "{budget}: the header read");
        bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));
        assert!(
            r.bg_image_texture.is_none(),
            "{budget}: drawn before published"
        );

        let run = run_held_once_published(&cache, &requests);
        run.wait_published();
        bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));
        assert_eq!(bg_texture_size(&r), Some((100, 12)), "{budget}");
        assert_eq!(r.bg_image_loaded.as_ref().map(|l| l.level), Some(4));
        assert_eq!(
            r.bg_image_mesh_key.as_ref().map(|key| key.uv_scale),
            Some(level_uv_scale((1600, 200), (100, 12), 4)),
            "{budget}"
        );
        let texture = r.bg_image_texture.clone();
        for frame in 0..2 {
            bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));
            assert!(
                r.bg_image_texture == texture,
                "{budget}, {frame}: copied again"
            );
            assert_eq!(tasks.len(), 0, "{budget}, {frame}: a task started");
        }

        run.finish();
        // A 256 px viewport needs level 2, 400 x 50, read by one task.
        bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));
        assert_eq!(bg_texture_size(&r), Some((100, 12)), "{budget}: kept");
        assert_eq!(tasks.run_off_this_thread(), 1, "{budget}: the level read");
        bg_frame_from_cache(&mut r, gpu, &recon, 0, (&cache, &requests));
        assert_eq!(bg_texture_size(&r), Some((400, 50)), "{budget}");
    }
}

#[test]
fn an_unreadable_photograph_is_read_once_and_draws_nothing() {
    let (device, queue) = device();
    // demo's workspace_dir is empty and its image names don't exist on disk.
    let recon = demo(4);
    let cache = bg_cache(0);
    let (requests, queue_of_tasks) = PhotographRequests::queued();
    let mut r = renderer_at(64, 64);
    let mut tasks = 0;
    for _ in 0..5 {
        bg_frame_from_cache(&mut r, (&device, &queue), &recon, 0, (&cache, &requests));
        tasks += queue_of_tasks.run_off_this_thread();
    }

    assert_eq!(tasks, 1, "the header was not read exactly once");
    assert_eq!(cache.stats().misses, 0, "nothing decoded");
    assert!(r.bg_image_texture.is_none());
    assert_eq!(r.bg_image_loaded, None);
}

/// While another image's photograph loads, the one the texture holds is
/// cleared rather than drawn through a camera it was not taken from, and the
/// new one is drawn once it lands; while another level of the same image
/// loads after a resize, the level held stays drawn.
#[test]
fn a_photograph_loading_for_another_image_clears_the_one_held() {
    let (device, queue) = device();
    let recon = demo(4);
    let mut r = renderer_at(64, 64);
    let first = pyramid_of(8, 4);
    let next = pyramid_of(6, 2);
    for answer in [Answer::Loading, Answer::LevelLoading(&next)] {
        bg_frame(
            &mut r,
            (&device, &queue),
            &recon,
            image(0),
            Answer::Held(&first),
        );
        assert_eq!(bg_loaded_image(&r), Some(image(0)));
        bg_frame(&mut r, (&device, &queue), &recon, image(1), answer);
        assert_eq!(bg_loaded_image(&r), None);
        assert!(r.bg_image_texture.is_none());
        assert_eq!(r.bg_image_mesh_key, None);
    }

    // It lands: image 1's photograph on image 1's mesh.
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(1),
        Answer::Held(&next),
    );
    assert_eq!(bg_loaded_image(&r), Some(image(1)));
    assert_eq!(bg_texture_size(&r), Some((6, 2)));
    assert_eq!(r.bg_image_mesh_key.as_ref().unwrap().image, image(1));

    // A resize to a viewport that needs level 1 of image 1, which is loading:
    // level 0 stays drawn.
    assert_eq!(background_level(&level_sizes_of(6, 2), 3, 8192), Some(1));
    r.current_size = (3, 3);
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(1),
        Answer::LevelLoading(&next),
    );
    assert_eq!(bg_loaded_image(&r), Some(image(1)));
    assert_eq!(bg_texture_size(&r), Some((6, 2)));
    r.current_size = (64, 64);

    // An image of another node that is loading clears it too.
    for answer in [Answer::Loading, Answer::LevelLoading(&next)] {
        bg_frame(
            &mut r,
            (&device, &queue),
            &recon,
            image(1),
            Answer::Held(&next),
        );
        assert!(r.bg_image_texture.is_some());
        bg_frame(
            &mut r,
            (&device, &queue),
            &recon,
            ImageRef::new(OTHER, 0),
            answer,
        );
        assert!(r.bg_image_texture.is_none());
        assert_eq!(r.bg_image_mesh_key, None);
    }

    // An unreadable one clears it too, its layout or its level.
    let unreadable = pyramid_of(4, 4);
    for answer in [Answer::Unreadable, Answer::LevelUnreadable(&unreadable)] {
        bg_frame(
            &mut r,
            (&device, &queue),
            &recon,
            image(0),
            Answer::Held(&pyramid_of(8, 4)),
        );
        assert!(r.bg_image_texture.is_some());
        bg_frame(&mut r, (&device, &queue), &recon, image(2), answer);
        assert!(r.bg_image_texture.is_none());
        assert_eq!(r.bg_image_loaded, None);
    }
}

#[test]
fn a_change_of_the_image_s_intrinsics_or_pose_rebuilds_the_mesh_and_keeps_the_photograph() {
    // The photograph depends on the image, the mesh on its intrinsics and its
    // pose too. A version that gives the image an intrinsic adjustment, gives
    // its camera another focal, or turns it, rebuilds the mesh from what the
    // image now has, and the photograph is not asked for again.
    let (device, queue) = device();
    let mut recon = demo(4);
    let mut r = renderer_at(64, 64);
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(0),
        Answer::Held(&pyramid_of(8, 4)),
    );
    let key = |r: &SceneRenderer| r.bg_image_mesh_key.clone().expect("a mesh");
    assert_eq!(key(&r).intrinsics, recon.image_set.cameras[0]);

    recon.image_set.images[0].intrinsic_adjustment = sfmtool_core::IntrinsicAdjustment {
        focal: 0.02,
        principal_point: [0.01, -0.01],
        radial_bspline: [0.0; 2],
        rolling_shutter: [0.0; 3],
    };
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(0),
        Answer::NotAsked,
    );
    let adjusted = recon.image_set.image_intrinsics(0).into_owned();
    assert_ne!(adjusted, recon.image_set.cameras[0]);
    assert_eq!(key(&r).intrinsics, adjusted);

    let camera = &mut recon.image_set.cameras[0];
    *camera = camera.with_adjustment(
        &sfmtool_core::IntrinsicAdjustment {
            focal: 0.1,
            principal_point: [0.0, 0.0],
            radial_bspline: [0.0; 2],
            rolling_shutter: [0.0; 3],
        },
        None,
    );
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(0),
        Answer::NotAsked,
    );
    assert_eq!(
        key(&r).intrinsics,
        recon.image_set.image_intrinsics(0).into_owned()
    );

    let turn = nalgebra::UnitQuaternion::from_euler_angles(0.0, 0.1, 0.0);
    recon.image_set.images[0].quaternion_wxyz = turn * recon.image_set.images[0].quaternion_wxyz;
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(0),
        Answer::NotAsked,
    );
    assert_eq!(
        key(&r).rotation,
        recon.image_set.images[0].camera_to_world_rotation_flat()
    );
    assert_eq!(bg_texture_size(&r), Some((8, 4)));
}

#[test]
fn upload_bg_image_ignores_an_out_of_range_index() {
    let (device, queue) = device();
    let recon = demo(4);
    let mut r = renderer_at(64, 64);

    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(999),
        Answer::NotAsked,
    );

    assert!(r.bg_image_texture.is_none());
    assert_eq!(r.bg_image_loaded, None);
}

#[test]
fn clear_bg_image_resets_every_background_field() {
    let (device, queue) = device();
    let recon = demo(4);
    let mut r = renderer_at(64, 64);
    bg_frame(
        &mut r,
        (&device, &queue),
        &recon,
        image(0),
        Answer::Held(&pyramid_of(8, 4)),
    );
    assert!(r.bg_image_texture.is_some());

    r.clear_bg_image();

    assert!(r.bg_image_texture.is_none());
    assert!(r.bg_image_bind_group.is_none());
    assert_eq!(r.bg_image_loaded, None);
    assert_eq!(r.bg_image_mesh_key, None);
    assert!(r.bg_image_distorted_vertex_buffer.is_none());
    assert!(r.bg_image_distorted_index_buffer.is_none());
    assert_eq!(r.bg_image_distorted_index_count, 0);
}

// ── Base identity and the deleted mask ──────────────────────────────────
//
// What the frame's upload phase does, in the same order `app.rs` does it: ask
// whether the node's base changed, upload the three per-node resources only if
// it did, then bring the deleted mask in line with the version's overlay.

/// One frame of the upload phase for `id`. Returns whether a base upload ran.
fn sync(
    renderer: &mut SceneRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    id: ReconId,
    edited: &sfmtool_core::EditedReconstruction,
) -> bool {
    let base = Arc::clone(&edited.base);
    let uploaded = renderer.base_changed(id, &base);
    if uploaded {
        renderer.upload_points(device, id, &base, &SILENT);
        renderer.upload_thumbnails(device, queue, id, &base, None, &SILENT);
        renderer.upload_patches(device, queue, id, &base, &SILENT);
        renderer.set_uploaded_base(id, base);
    }
    if renderer.additions_changed(id, edited) {
        renderer.upload_additions(device, queue, id, edited);
    }
    renderer.update_point_mask(queue, id, &edited.deleted_points, super::PointMarks::none());
    uploaded
}

#[test]
fn a_point_edit_uploads_no_base_buffer_and_moves_only_the_mask() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(with_patches(demo(40), 8, &[true; 40], None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));

    assert!(sync(&mut renderer, &device, &queue, RECON, &loaded));
    let points = bundle(&renderer).point_count;
    let patches = patch_count(&renderer);
    assert!(
        !sync(&mut renderer, &device, &queue, RECON, &loaded),
        "an unchanged base uploaded again"
    );

    let mut edited = loaded.clone();
    edited.delete_point(3).expect("a live point");
    assert!(
        !sync(&mut renderer, &device, &queue, RECON, &edited),
        "a point edit re-uploaded the base"
    );
    assert_eq!(renderer.masked_deleted_count(RECON), 1);
    // The base's buffers are untouched: the instance count is what the base
    // holds, and the shader is what drops the deleted splat.
    assert_eq!(bundle(&renderer).point_count, points);
    assert_eq!(patch_count(&renderer), patches);

    // Undoing back to the loaded value clears the mask and still uploads
    // nothing, because the base on the GPU is the version's base.
    assert!(!sync(&mut renderer, &device, &queue, RECON, &loaded));
    assert_eq!(renderer.masked_deleted_count(RECON), 0);
}

#[test]
fn a_bulk_edit_hands_the_renderer_a_new_base_and_re_uploads() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let recon = demo(40);
    let images = recon.image_count();
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::new(recon));
    assert!(sync(&mut renderer, &device, &queue, RECON, &loaded));
    let before = bundle(&renderer).point_count;

    let keep: Vec<u32> = (1..images as u32).collect();
    let subset = loaded
        .base
        .subset_by_image_indices(&keep, true)
        .expect("an image subset");
    let bulk = sfmtool_core::EditedReconstruction::new(Arc::new(subset));

    assert!(
        sync(&mut renderer, &device, &queue, RECON, &bulk),
        "a new base did not re-upload"
    );
    assert!(bundle(&renderer).point_count <= before);
    assert_eq!(renderer.masked_deleted_count(RECON), 0);
    assert!(
        !sync(&mut renderer, &device, &queue, RECON, &bulk),
        "the new base uploaded twice"
    );
}

// ── The overlay's additions ─────────────────────────────────────────────
//
// The other half of change detection by identity: a point the overlay adds has
// no instance in the base's buffers, so it gets its own, and its patch gets its
// own small atlas. See `specs/gui/document-model.md`.

/// The record of base point `index`, with its position nudged so the addition
/// is distinguishable from what it replaces.
fn moved_record(
    edited: &sfmtool_core::EditedReconstruction,
    index: u32,
) -> sfmtool_core::PointRecord {
    let mut record = edited.point(index).expect("a live point").to_record();
    record.point.position.x += 1.0;
    record
}

/// The additions half of a node's bundle.
fn additions(renderer: &SceneRenderer) -> Option<&super::super::recon::AdditionResources> {
    bundle(renderer).additions.as_ref()
}

#[test]
fn an_addition_uploads_its_own_buffers_and_not_the_base() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(with_patches(demo(40), 8, &[true; 40], None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));

    assert!(sync(&mut renderer, &device, &queue, RECON, &loaded));
    let points = bundle(&renderer).point_count;
    let patches = patch_count(&renderer);
    assert!(additions(&renderer).is_none(), "a fresh overlay has none");

    let mut edited = loaded.clone();
    let record = moved_record(&edited, 3);
    let moved = edited.replace_point(3, record).expect("a live point");
    assert_eq!(moved, 40, "the addition takes the next index");

    assert!(
        !sync(&mut renderer, &device, &queue, RECON, &edited),
        "an addition re-uploaded the base"
    );
    // The base's buffers keep their identity and their instance count; the
    // addition is a second, one-instance buffer beside them.
    assert_eq!(bundle(&renderer).point_count, points);
    assert_eq!(patch_count(&renderer), patches);
    let additions = additions(&renderer).expect("the addition uploaded");
    assert_eq!(additions.point_count, 1);
    // The replaced base instance is masked, so the point is drawn once.
    assert_eq!(renderer.masked_deleted_count(RECON), 1);
}

#[test]
fn an_addition_that_carries_a_bitmap_gets_a_slot_in_its_own_atlas() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(with_patches(demo(40), 8, &[true; 40], None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    assert!(sync(&mut renderer, &device, &queue, RECON, &loaded));

    let mut edited = loaded.clone();
    let record = moved_record(&edited, 3);
    let moved = edited.replace_point(3, record).expect("a live point");
    sync(&mut renderer, &device, &queue, RECON, &edited);

    let patch = additions(&renderer)
        .expect("the addition uploaded")
        .patch
        .as_ref()
        .expect("the addition carries a bitmap");
    assert_eq!(patch.count, 1);
    // Keyed on the *edited* index, like the base's map, which is what lets one
    // mask write find either.
    assert_eq!(patch.slot_of_point.get(&moved), Some(&0));
    assert!(
        !patch.slot_of_point.contains_key(&3),
        "the additions' atlas is its own, not an extension of the base's"
    );
}

/// The frame writes a uniform block per atlas the pass draws, and the
/// additions' atlas is one of them.
///
/// This is the bug it is here for. Each `PatchResources` carries its own grid
/// in its own uniform block, and the frame's write covered only the base's, so
/// the additions' block stayed as `wgpu` left it: zeros. A zero `view_proj`
/// takes every corner of every surfel in that atlas to `vec4(0, 0, 0, 0)`, so a
/// point committed from the bench drew its dot and no patch at all -- an atlas
/// built, filled, bound and drawn, one buffer write short of being visible.
///
/// Both sides now read `ReconResources::patch_atlases`, so what is asserted
/// here is that list: the two atlases are two entries with two uniform buffers,
/// and neither can be covered by writing the other's.
#[test]
fn the_additions_atlas_is_one_of_the_atlases_the_frame_writes_uniforms_for() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(with_patches(demo(40), 8, &[true; 40], None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    assert!(sync(&mut renderer, &device, &queue, RECON, &loaded));
    assert_eq!(
        bundle(&renderer).patch_atlases().count(),
        1,
        "a node with no additions draws its base's atlas alone"
    );

    let mut edited = loaded.clone();
    let record = moved_record(&edited, 3);
    edited.replace_point(3, record).expect("a live point");
    sync(&mut renderer, &device, &queue, RECON, &edited);

    // Read through the draw loop's own filter, so the list asserted on is the
    // one the patch pass walks rather than a second reading of the bundle.
    let atlases: Vec<_> = renderer
        .drawn(ReconResources::draws_surfels)
        .flat_map(|bundle| bundle.patch_atlases())
        .collect();
    assert_eq!(atlases.len(), 2, "the additions' atlas is not in the list");
    assert_eq!(atlases[1].count, 1, "the addition's own surfel");
    assert!(
        atlases[0].uniform_buffer != atlases[1].uniform_buffer,
        "the two atlases share a uniform block, and one write would serve both",
    );

    // The write itself, over the list, as the frame makes it: a block whose
    // grid disagrees with the atlas it describes samples the wrong cell, and
    // one never written at all draws nothing.
    renderer.update_uniforms(
        &queue,
        &crate::viewer_3d::ViewportCamera::default(),
        0.0,
        2.0,
        true,
        1.0,
        [0.0; 3],
        0.0,
        1.0,
        0.0,
        None,
        None,
        None,
        0.0,
        1.0,
        0.1,
        false,
        1.0,
        false,
    );
}

#[test]
fn the_pick_range_covers_the_additions() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(demo(40));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    sync(&mut renderer, &device, &queue, RECON, &loaded);

    let mut edited = loaded.clone();
    let record = moved_record(&edited, 3);
    let moved = edited.replace_point(3, record).expect("a live point");
    sync(&mut renderer, &device, &queue, RECON, &edited);

    // The base's instances and the additions occupy one contiguous range, so an
    // addition's global id is `point_pick_base + edited index` exactly as a
    // base point's is, and the readback resolves it back to the same ref.
    let global = renderer
        .global_point_index_for_test(point(moved as usize))
        .expect("an addition is pickable");
    assert_eq!(global, bundle(&renderer).point_pick_base + moved);
    assert_eq!(
        renderer.resolve_pick_for_test(global),
        Some(point(moved as usize)),
    );
}

/// An addition's dot and its surfel write the **same** pick id, and it decodes
/// to the addition.
///
/// The two pipelines reach that id by different routes, and nothing in either
/// one mentions the other:
///
/// - the dot takes its number from the uniform block, whose pick base the frame
///   shifts past the base's instances, plus the `instance_index` of a draw that
///   starts at zero;
/// - the surfel takes the node's **unshifted** block -- the atlas's bind group
///   binds that one -- plus a number baked into the instance at upload, which
///   `build_patch_resources` offsets by the base's point count.
///
/// So they agree only while `index_offset` equals the base instance count, and
/// a drift would leave the dot pickable and the patch naming a different point
/// or nothing at all. `slot_of_point` is keyed on exactly the number baked into
/// each instance, which is what makes the baked half readable from the CPU.
#[test]
fn an_additions_dot_and_its_surfel_write_the_same_pick_id() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(with_patches(demo(40), 8, &[true; 40], None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    sync(&mut renderer, &device, &queue, RECON, &loaded);

    // Two, because the user's case is two commits and the second addition is
    // the one whose row is not zero.
    let mut edited = loaded.clone();
    let first = edited
        .replace_point(3, moved_record(&edited, 3))
        .expect("a live point");
    let second = edited
        .replace_point(7, moved_record(&edited, 7))
        .expect("a live point");
    sync(&mut renderer, &device, &queue, RECON, &edited);

    let bundle = bundle(&renderer);
    let additions = bundle.additions.as_ref().expect("the additions uploaded");
    let patch = additions.patch.as_ref().expect("they carry bitmaps");
    assert_eq!(patch.count, 2, "one surfel per addition");

    for (row, added) in [first, second].into_iter().enumerate() {
        // The dot: the additions' own block, shifted, plus the draw's row.
        let dot = bundle.point_pick_base + bundle.point_count + row as u32;
        // The surfel: the node's own block, unshifted, plus the baked index.
        let baked = patch
            .slot_of_point
            .iter()
            .find(|(_, &slot)| slot == row as u32)
            .map(|(&index, _)| index)
            .expect("a slot per addition");
        let surfel = bundle.point_pick_base + baked;
        assert_eq!(dot, surfel, "the dot and the surfel name different points");

        // And that one id is the addition, both ways round.
        assert_eq!(
            renderer.global_point_index_for_test(point(added as usize)),
            Some(surfel),
        );
        assert_eq!(
            renderer.resolve_pick_for_test(surfel),
            Some(point(added as usize)),
        );
    }
}

/// A rebuilt atlas starts from the version's deleted set, because the frame's
/// mask write is a difference and has nothing to say on the frame that rebuilds
/// it.
///
/// This is the bug it is here for. The additions' buffers are rebuilt whenever
/// the addition *set* moves, and an edit that creates a point moves it without
/// moving the deleted set: the mask write then finds no changed index, and an
/// atlas built all-alive goes on drawing the surfel of an addition an earlier
/// edit replaced. It is visible, it sits at the position that point used to
/// have, and clicking it does nothing -- the click path drops a ref the version
/// has deleted.
#[test]
fn a_rebuilt_addition_atlas_starts_from_the_deleted_set() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(with_patches(demo(40), 8, &[true; 40], None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    sync(&mut renderer, &device, &queue, RECON, &loaded);

    // An addition, then an edit that replaces *it*: the first keeps its row so
    // the indexes after it do not move, and the version deletes it.
    let mut edited = loaded.clone();
    let first = edited
        .replace_point(3, moved_record(&edited, 3))
        .expect("a live point");
    sync(&mut renderer, &device, &queue, RECON, &edited);
    let second = edited
        .replace_point(first, moved_record(&edited, first))
        .expect("a live addition");
    sync(&mut renderer, &device, &queue, RECON, &edited);
    assert!(
        edited.is_deleted(first),
        "the replacement deleted the first"
    );

    // Now an edit that grows the addition set without touching the deleted
    // set, which is what a commit that creates a point does. The buffers are
    // rebuilt, and the mask write that follows has nothing to correct them
    // with.
    let created = edited
        .add_point(moved_record(&edited, 0))
        .expect("a valid record");
    sync(&mut renderer, &device, &queue, RECON, &edited);
    let written = renderer.update_point_mask(
        &queue,
        RECON,
        &edited.deleted_points,
        super::PointMarks::none(),
    );
    assert_eq!(
        written, 0,
        "the deleted set moved, so the mask write could have papered over it",
    );

    let patch = additions(&renderer)
        .expect("the additions uploaded")
        .patch
        .as_ref()
        .expect("they carry bitmaps");
    assert_eq!(
        patch.count, 3,
        "one slot per addition, deleted ones included"
    );

    // What reached the GPU: the replaced addition's slot is dead, the other two
    // alive. Before the fix the whole buffer was born alive and the mask write
    // above had nothing to correct it with, so the first addition's surfel came
    // back on screen -- visible, at the position that point used to have, and
    // answering no pick.
    let slot = |index: u32| *patch.slot_of_point.get(&index).expect("a slot");
    assert_eq!(
        patch.built_liveness[slot(first) as usize],
        super::overlay::MASK_DELETED,
        "the replaced addition's surfel was born alive",
    );
    assert_eq!(
        patch.built_liveness[slot(second) as usize],
        super::overlay::MASK_ALIVE,
    );
    assert_eq!(
        patch.built_liveness[slot(created) as usize],
        super::overlay::MASK_ALIVE,
    );
}

/// The rule that buffer is built from, over the two indexes that matter: a slot
/// whose point the version deleted is born dead, and every other slot alive.
#[test]
fn patch_liveness_marks_the_slots_of_deleted_points() {
    let instance = |point_index: u32| super::super::gpu_types::PatchInstance {
        center: [0.0; 3],
        w: 1.0,
        u_halfvec: [0.1, 0.0, 0.0],
        height_min: 0.0,
        v_halfvec: [0.0, 0.1, 0.0],
        atlas_layer: 0,
        point_index,
        height_max: 0.0,
        measured: 0,
        _pad0: 0,
        view_direction_term: [0.0; 4],
        view_direction_bounds: [0.0; 2],
    };
    let instances = [instance(40), instance(41), instance(42)];
    let deleted: std::collections::HashSet<u32> = [3, 40].into_iter().collect();

    assert_eq!(
        super::patches::patch_liveness(&instances, &deleted, super::PointMarks::none()),
        vec![
            super::overlay::MASK_DELETED,
            super::overlay::MASK_ALIVE,
            super::overlay::MASK_ALIVE,
        ],
    );
    // The highlight survives a rebuild too: it is a viewport statement the
    // frame's write would likewise have nothing to say about.
    let lit: std::collections::HashSet<u32> = [40, 41].into_iter().collect();
    let marks = super::PointMarks {
        highlighted: &lit,
        ..super::PointMarks::none()
    };
    assert_eq!(
        super::patches::patch_liveness(&instances, &deleted, marks),
        vec![
            super::overlay::MASK_DELETED,
            super::overlay::MASK_HIGHLIGHTED,
            super::overlay::MASK_ALIVE,
        ],
        "deleted wins over highlighted, as it does in the mask write",
    );
    // So do the eraser brush's marks.
    let painted: std::collections::HashSet<u32> = [41].into_iter().collect();
    let under_brush: std::collections::HashSet<u32> = [42].into_iter().collect();
    let marks = super::PointMarks {
        painted: &painted,
        under_brush: &under_brush,
        ..super::PointMarks::none()
    };
    assert_eq!(
        super::patches::patch_liveness(&instances, &deleted, marks),
        vec![
            super::overlay::MASK_DELETED,
            super::overlay::MASK_PAINTED,
            super::overlay::MASK_UNDER_BRUSH,
        ],
    );
    // An empty atlas still needs a bindable buffer.
    assert_eq!(
        super::patches::patch_liveness(&[], &deleted, super::PointMarks::none()),
        vec![super::overlay::MASK_ALIVE],
    );
}

#[test]
fn undoing_an_addition_drops_its_buffers_without_touching_the_base() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(demo(40));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    sync(&mut renderer, &device, &queue, RECON, &loaded);

    let mut edited = loaded.clone();
    let record = moved_record(&edited, 3);
    edited.replace_point(3, record).expect("a live point");
    sync(&mut renderer, &device, &queue, RECON, &edited);
    assert!(additions(&renderer).is_some());

    // Back to the loaded value: the base is the same allocation, so nothing of
    // it is re-uploaded, and the additions simply go.
    assert!(
        !sync(&mut renderer, &device, &queue, RECON, &loaded),
        "an undo re-uploaded the base"
    );
    assert!(additions(&renderer).is_none());
    assert_eq!(renderer.masked_deleted_count(RECON), 0);
}

#[test]
fn a_new_base_clears_the_additions() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let recon = demo(40);
    let images = recon.image_count();
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::new(recon));
    sync(&mut renderer, &device, &queue, RECON, &loaded);

    let mut edited = loaded.clone();
    let record = moved_record(&edited, 3);
    edited.replace_point(3, record).expect("a live point");
    sync(&mut renderer, &device, &queue, RECON, &edited);
    assert!(additions(&renderer).is_some());

    // A bulk edit's output is a new base with an empty overlay; the additions'
    // indexes were relative to the old base's point count, so they cannot
    // survive it.
    let keep: Vec<u32> = (1..images as u32).collect();
    let subset = edited
        .materialize()
        .0
        .subset_by_image_indices(&keep, true)
        .expect("an image subset");
    let bulk = sfmtool_core::EditedReconstruction::new(Arc::new(subset));
    assert!(sync(&mut renderer, &device, &queue, RECON, &bulk));
    assert!(additions(&renderer).is_none());
}

#[test]
fn a_created_point_at_infinity_uploads_as_an_addition_of_its_own() {
    // A created point is an addition the base has no row for at all -- not a
    // modification of one -- so nothing of the base is masked, and it draws as
    // the bearing it is.
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(with_patches(demo(40), 8, &[true; 40], None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    assert!(sync(&mut renderer, &device, &queue, RECON, &loaded));
    let points = bundle(&renderer).point_count;

    let mut edited = loaded.clone();
    let mut record = edited.point(0).expect("a live point").to_record();
    record.point.position = nalgebra::Point3::new(0.0, 0.0, 1.0);
    record.point.w = 0.0;
    record.observations.truncate(1);
    if let Some(bitmap) = record.patch_bitmap.as_ref() {
        record.patch_bitmap = Some(bitmap.clone());
    }
    let created = edited.add_point(record).expect("a valid record");
    assert_eq!(created, 40, "an addition takes the next index");

    assert!(
        !sync(&mut renderer, &device, &queue, RECON, &edited),
        "an addition re-uploaded the base"
    );
    assert_eq!(bundle(&renderer).point_count, points);
    let additions = additions(&renderer).expect("the addition uploaded");
    assert_eq!(additions.point_count, 1);
    assert_eq!(
        renderer.masked_deleted_count(RECON),
        0,
        "a created point replaces no base instance"
    );
    let patch = additions.patch.as_ref().expect("it carries a bitmap");
    assert_eq!(patch.slot_of_point.get(&created), Some(&0));
}

// ── an edit keeps the atlases its pixels did not change ──────────────────

/// A bulk edit's output: the same node, with its points moved.
///
/// What every whole-value edit the viewer has does to a patched node -- resect
/// in place, bundle adjust, move camera all rewrite poses, positions and patch
/// frames. None of them touches a texel, and the bitmap column comes through as
/// the same `Arc`, which is what the atlas is keyed on.
fn with_points_moved(mut recon: SfmrReconstruction) -> SfmrReconstruction {
    for p in &mut recon.point_set.points {
        p.position.x += 0.25;
    }
    if let Some(u) = recon.point_set.patch_u_halfvec_xyz.as_mut() {
        *u *= 1.5;
    }
    recon
}

#[test]
fn a_new_base_keeps_the_patch_atlas_when_the_tiles_are_the_same() {
    let (device, queue) = device();
    let before = with_patches(demo(8), 4, &[true; 8], None, None);
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &before, &SILENT);
    let atlas = bundle(&r)
        .patch
        .as_ref()
        .expect("the fixture carries patches")
        .atlas_texture
        .clone();
    let instances = bundle(&r).patch.as_ref().unwrap().instance_buffer.clone();

    let after = with_points_moved(before.clone());
    assert!(
        Arc::ptr_eq(
            after.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap(),
            before.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap(),
        ),
        "the premise: a bulk edit carries the bitmap column through by pointer",
    );
    r.upload_patches(&device, &queue, RECON, &after, &SILENT);

    let patch = bundle(&r).patch.as_ref().expect("patches survive the edit");
    assert_eq!(
        patch.atlas_texture, atlas,
        "the same tiles were re-uploaded into a new atlas",
    );
    assert_ne!(
        patch.instance_buffer, instances,
        "the instances moved, so they must have been rewritten",
    );
    assert_eq!(patch.count, 8);
}

#[test]
fn a_new_base_rebuilds_the_patch_atlas_when_the_tiles_are_not() {
    let (device, queue) = device();
    let before = with_patches(demo(8), 4, &[true; 8], None, None);
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &before, &SILENT);
    let atlas = bundle(&r).patch.as_ref().unwrap().atlas_texture.clone();

    // A different bitmap column: what an edit that re-embedded the patches
    // would hand over, and the atlas has to be built again for it.
    let after = with_patches(demo(8), 4, &[true; 8], None, None);
    r.upload_patches(&device, &queue, RECON, &after, &SILENT);

    assert_ne!(
        bundle(&r).patch.as_ref().unwrap().atlas_texture,
        atlas,
        "new tiles must not be drawn from the old atlas",
    );
}

#[test]
fn a_new_base_rebuilds_the_patch_atlas_when_the_packing_moves() {
    let (device, queue) = device();
    let mut present = [true; 8];
    let before = with_patches(demo(8), 4, &present, None, None);
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &before, &SILENT);
    let atlas = bundle(&r).patch.as_ref().unwrap().atlas_texture.clone();

    // The same tiles, but one point no longer carries a patch: every patch
    // after it packs one slot earlier, so the atlas addresses the wrong tiles.
    present[2] = false;
    let mut after = before.clone();
    let mut u = Array2::<f32>::zeros((8, 3));
    for (i, &is_present) in present.iter().enumerate() {
        if is_present {
            u[[i, 0]] = 0.1;
        }
    }
    after.point_set.patch_u_halfvec_xyz = Some(u);
    r.upload_patches(&device, &queue, RECON, &after, &SILENT);

    let patch = bundle(&r).patch.as_ref().unwrap();
    assert_ne!(
        patch.atlas_texture, atlas,
        "the packing moved under the atlas"
    );
    assert_eq!(patch.count, 7);
}

#[test]
fn a_new_base_keeps_the_thumbnail_atlas_when_the_images_are_the_same() {
    let (device, queue) = device();
    let before = demo(8);
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &before, None, &SILENT);
    let atlas = bundle(&r)
        .thumbnail_texture
        .clone()
        .expect("the demo carries thumbnails");

    let after = with_points_moved(before.clone());
    r.upload_thumbnails(&device, &queue, RECON, &after, None, &SILENT);

    assert_eq!(
        bundle(&r).thumbnail_texture.clone().unwrap(),
        atlas,
        "an edit that left the image set alone rebuilt its atlas",
    );
}

#[test]
fn a_new_base_rebuilds_the_thumbnail_atlas_when_the_image_set_moves() {
    let (device, queue) = device();
    let before = demo(8);
    let mut r = SceneRenderer::new();

    r.upload_thumbnails(&device, &queue, RECON, &before, None, &SILENT);
    let atlas = bundle(&r).thumbnail_texture.clone().unwrap();

    // What `delete_image` hands over: a shorter image set with its own thumbnails.
    let mut after = demo(8);
    after.image_set.images.pop();
    let kept = after
        .image_set
        .thumbnails_y_x_rgb
        .as_ref()
        .unwrap()
        .slice(ndarray::s![..7, .., .., ..])
        .to_owned();
    after.image_set.thumbnails_y_x_rgb = Some(Arc::new(kept));
    r.upload_thumbnails(&device, &queue, RECON, &after, None, &SILENT);

    assert_ne!(
        bundle(&r).thumbnail_texture.clone().unwrap(),
        atlas,
        "an image set of 7 images must not be drawn from an atlas of 8",
    );
}

#[test]
fn a_node_has_arrived_once_its_first_base_is_uploaded() {
    let (device, _queue) = device();
    let recon = demo(8);
    let mut r = SceneRenderer::new();
    let base = Arc::new(recon.clone());

    assert!(
        !r.has_uploaded_base(RECON),
        "a node the renderer has never seen has not arrived yet"
    );
    r.upload_points(&device, RECON, &recon, &SILENT);
    r.set_uploaded_base(RECON, Arc::clone(&base));
    assert!(r.has_uploaded_base(RECON));

    // The distinction the scene scale rides on: a bulk edit hands the node a
    // base the renderer has not seen, and the node has still already arrived.
    let edited = Arc::new(with_points_moved(recon));
    assert!(r.base_changed(RECON, &edited), "a new base is a new upload");
    assert!(
        r.has_uploaded_base(RECON),
        "but not a new node, so the view keeps the scale it was given"
    );
}

// -- what an upload says it did ------------------------------------------
//
// The frame's phase note is the only thing that tells an upload which kept
// what the GPU already held from one that rewrote it in under a millisecond,
// since both read `<1 ms`. These are the answers it is built from.

#[test]
fn upload_points_reports_the_instances_it_wrote() {
    let (device, _queue) = device();
    let recon = demo(12);
    let mut r = SceneRenderer::new();

    assert_eq!(
        r.upload_points(&device, RECON, &recon, &SILENT),
        Uploaded::Built(12),
    );
}

#[test]
fn upload_thumbnails_reports_the_atlas_it_kept() {
    let (device, queue) = device();
    let recon = demo(8);
    let mut r = SceneRenderer::new();

    assert_eq!(
        r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT),
        Uploaded::Built(DEMO_IMAGES as usize),
    );
    assert_eq!(
        r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT),
        Uploaded::Reused,
        "the second call paid a texture allocation and said nothing about it",
    );
}

#[test]
fn upload_patches_reports_the_tiles_it_packed_and_the_atlas_it_kept() {
    let (device, queue) = device();
    let present = [true, false, true, true, false, true, true];
    let before = with_patches(demo(present.len()), 16, &present, None, None);
    let mut r = SceneRenderer::new();

    assert_eq!(
        r.upload_patches(&device, &queue, RECON, &before, &SILENT),
        Uploaded::Built(5),
    );
    // A bulk edit moves the surfels over the same tiles: the expensive half of
    // the upload is kept, which is what `reused` beside the time means.
    let after = with_points_moved(before);
    assert_eq!(
        r.upload_patches(&device, &queue, RECON, &after, &SILENT),
        Uploaded::Reused,
    );
}

#[test]
fn update_point_mask_reports_the_entries_it_wrote() {
    let (device, queue) = device();
    let recon = demo(8);
    let mut r = SceneRenderer::new();
    r.upload_points(&device, RECON, &recon, &SILENT);

    let deleted: std::collections::HashSet<u32> = [1, 4].into_iter().collect();
    let none = super::PointMarks::none();
    assert_eq!(r.update_point_mask(&queue, RECON, &deleted, none), 2);
    assert_eq!(
        r.update_point_mask(&queue, RECON, &deleted, none),
        0,
        "the mask already said this, and a frame that wrote nothing opens no phase",
    );
}

/// The eraser brush's two words over the life of a stroke: the points under
/// the circle take `4` and go back to `1` when it moves off them, the painted
/// points take `3`, go back to `1` on a cancel, and to `0` once the deletion
/// is the version's. Read from the sets the writes were diffed against, since
/// the `noop` backend keeps no buffer contents.
#[test]
fn the_brush_marks_are_written_and_reset() {
    use super::overlay::{MASK_ALIVE, MASK_DELETED, MASK_PAINTED, MASK_UNDER_BRUSH};
    use std::collections::HashSet;
    let (device, queue) = device();
    let recon = demo(8);
    let mut r = SceneRenderer::new();
    r.upload_points(&device, RECON, &recon, &SILENT);
    let empty = HashSet::new();
    let set = |indexes: &[u32]| -> HashSet<u32> { indexes.iter().copied().collect() };
    let words = |r: &SceneRenderer| -> Vec<u32> {
        (0..8).map(|i| r.masked_word(RECON, i).unwrap()).collect()
    };
    let (a, d) = (MASK_ALIVE, MASK_DELETED);
    let (p, u) = (MASK_PAINTED, MASK_UNDER_BRUSH);

    // The circle over 2 and 3, then moved to 3 and 5.
    let under = set(&[2, 3]);
    let marks = |painted, under_brush| super::PointMarks {
        painted,
        under_brush,
        ..super::PointMarks::none()
    };
    assert_eq!(
        r.update_point_mask(&queue, RECON, &empty, marks(&empty, &under)),
        2
    );
    assert_eq!(words(&r), [a, a, u, u, a, a, a, a]);
    let under = set(&[3, 5]);
    assert_eq!(
        r.update_point_mask(&queue, RECON, &empty, marks(&empty, &under)),
        2
    );
    assert_eq!(words(&r), [a, a, a, u, a, u, a, a]);

    // A press paints them, and a cancel puts them back.
    let painted = set(&[3, 5]);
    r.update_point_mask(&queue, RECON, &empty, marks(&painted, &empty));
    assert_eq!(words(&r), [a, a, a, p, a, p, a, a]);
    r.update_point_mask(&queue, RECON, &empty, marks(&empty, &empty));
    assert_eq!(words(&r), [a; 8]);

    // A stroke that commits: the painted points become the deleted ones.
    r.update_point_mask(&queue, RECON, &empty, marks(&painted, &empty));
    r.update_point_mask(&queue, RECON, &painted, marks(&empty, &empty));
    assert_eq!(words(&r), [a, a, a, d, a, d, a, a]);
}

/// Which word wins when a point is in more than one set.
#[test]
fn mask_word_ranks_deleted_then_painted_then_under_the_brush_then_highlighted() {
    use super::overlay::MASK_UNDER_BRUSH;
    use super::overlay::{mask_word, MASK_DELETED, MASK_HIGHLIGHTED, MASK_PAINTED};
    let all: std::collections::HashSet<u32> = [0, 1, 2, 3].into_iter().collect();
    let from_1: std::collections::HashSet<u32> = [1, 2, 3].into_iter().collect();
    let from_2: std::collections::HashSet<u32> = [2, 3].into_iter().collect();
    let only_0: std::collections::HashSet<u32> = [0].into_iter().collect();
    let marks = super::PointMarks {
        highlighted: &all,
        under_brush: &from_1,
        painted: &from_2,
        ..super::PointMarks::none()
    };
    let words: Vec<u32> = (0..4).map(|i| mask_word(i, &only_0, marks)).collect();
    // 0 is deleted; 1 is under the brush and highlighted; 2 and 3 are painted.
    assert_eq!(
        words,
        [MASK_DELETED, MASK_UNDER_BRUSH, MASK_PAINTED, MASK_PAINTED]
    );
    let words: Vec<u32> = (0..4)
        .map(|i| {
            mask_word(
                i,
                &std::collections::HashSet::new(),
                super::PointMarks {
                    highlighted: &all,
                    ..super::PointMarks::none()
                },
            )
        })
        .collect();
    assert_eq!(words, [MASK_HIGHLIGHTED; 4]);
}

/// The mask write's entries become one `write_buffer` per run of consecutive
/// positions.
#[test]
fn mask_entries_are_written_as_contiguous_runs() {
    use super::overlay::contiguous_runs;
    assert_eq!(
        contiguous_runs(&[(1, 10), (2, 20), (3, 30), (7, 70), (9, 90), (10, 100)]),
        vec![(1, vec![10, 20, 30]), (7, vec![70]), (9, vec![90, 100])],
    );
    assert_eq!(contiguous_runs(&[(0, 5)]), vec![(0, vec![5])]);
    assert!(contiguous_runs(&[]).is_empty());
}

// ── The Track Table's filter of the 3D view ─────────────────────────────
//
// The filter rides in the mask word as `MASK_REJECTED`, its mode in the
// node's uniforms. See `specs/gui/point-cloud-rendering.md` § "Per-Point
// Data" and `crate::filter_3d`.

/// Marks that carry the kept set `kept`, dimming or hiding what it leaves
/// out.
fn filtered(kept: &Arc<crate::filter_3d::KeptPoints>, hides: bool) -> super::PointMarks<'_> {
    super::PointMarks {
        kept: Some(kept),
        filter_hides: hides,
        ..super::PointMarks::none()
    }
}

/// Every live point outside the kept set takes the bit over its own word, a
/// deleted one never does, and the set is written once: the same `Arc` again
/// writes nothing, a switch to Hide writes nothing and changes the uniform,
/// a new set rewrites every word, and dropping the filter clears every bit.
#[test]
fn the_filter_bit_marks_the_live_points_the_kept_set_leaves_out() {
    use super::super::gpu_types::{FILTER_DIM, FILTER_HIDE};
    use super::overlay::{MASK_ALIVE, MASK_DELETED, MASK_PAINTED, MASK_REJECTED};
    use crate::filter_3d::KeptPoints;
    use std::collections::HashSet;
    let (device, queue) = device();
    let recon = demo(8);
    let mut r = SceneRenderer::new();
    r.upload_points(&device, RECON, &recon, &SILENT);
    let deleted: HashSet<u32> = [1].into_iter().collect();
    let painted: HashSet<u32> = [3].into_iter().collect();
    let words = |r: &SceneRenderer| -> Vec<u32> {
        (0..8).map(|i| r.masked_word(RECON, i).unwrap()).collect()
    };
    let (a, d, x) = (MASK_ALIVE, MASK_DELETED, MASK_ALIVE | MASK_REJECTED);

    let kept = Arc::new(KeptPoints::from_points(&[5, 0, 2]));
    let marks = super::PointMarks {
        painted: &painted,
        ..filtered(&kept, false)
    };
    assert_eq!(r.update_point_mask(&queue, RECON, &deleted, marks), 8);
    assert_eq!(
        words(&r),
        [a, d, a, MASK_PAINTED | MASK_REJECTED, x, a, x, x],
        "a rejected point keeps the brush's word under the bit"
    );
    assert!(bundle(&r).draws_dimmed());
    assert_eq!(
        recon_uniforms(bundle(&r), 1.0, true).filter_mode,
        FILTER_DIM
    );
    assert_eq!(
        r.update_point_mask(&queue, RECON, &deleted, marks),
        0,
        "the same set again writes nothing"
    );

    let hides = super::PointMarks {
        painted: &painted,
        ..filtered(&kept, true)
    };
    assert_eq!(
        r.update_point_mask(&queue, RECON, &deleted, hides),
        0,
        "dim or hide is a uniform, not a word"
    );
    assert!(!bundle(&r).draws_dimmed());
    assert_eq!(
        recon_uniforms(bundle(&r), 1.0, true).filter_mode,
        FILTER_HIDE
    );

    let other = Arc::new(KeptPoints::from_points(&[5, 0, 2]));
    assert_eq!(
        r.update_point_mask(&queue, RECON, &deleted, filtered(&other, true)),
        8,
        "a set built again is written again, though its bits are the same"
    );

    assert_eq!(
        r.update_point_mask(&queue, RECON, &deleted, super::PointMarks::none()),
        8
    );
    assert_eq!(words(&r), [a, d, a, a, a, a, a, a]);
    assert!(bundle(&r).masked_kept.is_none());
    assert!(!bundle(&r).draws_dimmed());
}

/// The filter is on the node the Track Table shows; another node's mask and
/// uniforms are left as they were.
#[test]
fn the_filter_leaves_other_nodes_alone() {
    use super::overlay::{MASK_ALIVE, MASK_REJECTED};
    use crate::filter_3d::KeptPoints;
    use std::collections::HashSet;
    let (device, queue) = device();
    let mut r = SceneRenderer::new();
    upload_node(&mut r, &device, RECON, 6);
    upload_node(&mut r, &device, OTHER, 6);
    let empty = HashSet::new();
    let kept = Arc::new(KeptPoints::from_points(&[0]));
    r.update_point_mask(&queue, RECON, &empty, filtered(&kept, false));
    assert_eq!(
        r.update_point_mask(&queue, OTHER, &empty, super::PointMarks::none()),
        0
    );
    assert_eq!(r.masked_word(RECON, 1), Some(MASK_ALIVE | MASK_REJECTED));
    for i in 0..6 {
        assert_eq!(r.masked_word(OTHER, i), Some(MASK_ALIVE));
    }
    assert!(bundle_of(&r, RECON).draws_dimmed());
    assert!(!bundle_of(&r, OTHER).draws_dimmed());
}

/// A point at infinity takes the bit as a finite point does: it is drawn from
/// the same instance buffer by the same vertex shader, which reads the bit
/// before it branches on the kind.
#[test]
fn the_filter_bit_marks_a_point_at_infinity() {
    use super::overlay::{MASK_ALIVE, MASK_REJECTED};
    use crate::filter_3d::KeptPoints;
    let (device, queue) = device();
    let mut recon = demo(4);
    let point = &mut recon.point_set.points[2];
    point.position = nalgebra::Point3::from(point.position.coords.normalize());
    point.w = 0.0;
    let mut r = SceneRenderer::new();
    r.upload_points(&device, RECON, &recon, &SILENT);
    let empty = std::collections::HashSet::new();
    let kept = Arc::new(KeptPoints::from_points(&[0, 1, 3]));
    r.update_point_mask(&queue, RECON, &empty, filtered(&kept, true));
    assert_eq!(r.masked_word(RECON, 2), Some(MASK_ALIVE | MASK_REJECTED));
    let kept = Arc::new(KeptPoints::from_points(&[2]));
    r.update_point_mask(&queue, RECON, &empty, filtered(&kept, true));
    assert_eq!(r.masked_word(RECON, 2), Some(MASK_ALIVE));
    assert_eq!(r.masked_word(RECON, 0), Some(MASK_ALIVE | MASK_REJECTED));
}

/// A new base starts its words afresh, so the filter still on is written over
/// every point by the next mask update; and the overlay's additions start
/// with the bit where the kept set leaves them out.
#[test]
fn a_new_base_and_new_additions_take_the_filter_bit() {
    use super::overlay::{MASK_ALIVE, MASK_HAS_SURFEL, MASK_REJECTED};
    use crate::filter_3d::KeptPoints;
    let (device, queue) = device();
    let mut r = SceneRenderer::new();
    let base = Arc::new(with_patches(demo(10), 8, &[true; 10], None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    sync(&mut r, &device, &queue, RECON, &loaded);
    let kept = Arc::new(KeptPoints::from_points(&[0, 1, 2, 3, 4]));
    let empty = std::collections::HashSet::new();
    assert_eq!(
        r.update_point_mask(&queue, RECON, &empty, filtered(&kept, false)),
        10
    );

    // Point 3 replaced: the addition, index 10, is not in the kept set, and
    // its fresh buffer starts with the bit rather than waiting for a write.
    let mut edited = loaded.clone();
    let record = moved_record(&edited, 3);
    assert_eq!(edited.replace_point(3, record).expect("a live point"), 10);
    // The addition carries its patch, so its point word has the surfel bit
    // beside the filter's.
    r.upload_additions(&device, &queue, RECON, &edited);
    assert_eq!(
        r.masked_word(RECON, 10),
        Some(MASK_ALIVE | MASK_REJECTED | MASK_HAS_SURFEL)
    );
    let kept_with_addition = Arc::new(KeptPoints::from_points(&[0, 1, 2, 4, 10]));
    assert_eq!(
        r.update_point_mask(
            &queue,
            RECON,
            &edited.deleted_points,
            filtered(&kept_with_addition, false)
        ),
        11,
        "every base row and the addition's"
    );
    assert_eq!(r.masked_word(RECON, 10), Some(MASK_ALIVE | MASK_HAS_SURFEL));

    // A new base clears the record of what was written.
    let fresh = demo(10);
    r.upload_points(&device, RECON, &fresh, &SILENT);
    assert!(bundle(&r).masked_kept.is_none());
    assert_eq!(
        r.update_point_mask(&queue, RECON, &empty, filtered(&kept, false)),
        10
    );
}

// ── detail stages ─────────────────────────────────────────────

/// The phase names one upload reported into a fresh collector, in order.
///
/// Names rather than times: what a stage cost is the machine's answer and
/// changes every run, while which stages exist is the code's and is what these
/// tests are about.
fn stages(detail: bool, upload: impl FnOnce(&sfmtool_core::progress::Progress<'_>)) -> Vec<String> {
    let collector = crate::progress::Collector::new(detail);
    upload(&collector.progress());
    collector
        .take()
        .into_iter()
        .filter_map(|row| match row {
            crate::progress::Detail::Phase { name, .. } => Some(name.to_string()),
            crate::progress::Detail::Message { .. } => None,
        })
        .collect()
}

/// What the point upload divides into. The three statistics are the reason this
/// exists: they are a KD-tree and a query per subsampled point, they touch no
/// GPU at all, and under one row named `points` they read as upload cost.
///
/// `pipelines` is here because this renderer is fresh and this is the call that
/// reaches `ensure_pipelines` first, which is the whole point of it being a
/// stage rather than part of the row above.
#[test]
fn the_point_upload_names_its_stages_with_detail_on() {
    let (device, _queue) = device();
    let recon = demo(64);
    let mut r = SceneRenderer::new();

    let rows = stages(true, |progress| {
        r.upload_points(&device, RECON, &recon, progress);
    });

    assert_eq!(
        rows,
        [
            "instances",
            "buffers",
            "point spacing",
            "camera spacing",
            "bounds",
            "pipelines",
            "pick bases",
        ],
    );
}

/// The shaders are compiled once and land on whichever upload gets there
/// first, so the stage says `compiled once per session` and does not come back.
/// A reader who did not know that would read a tenth of a second as the cost of
/// the upload it appeared under.
#[test]
fn the_pipeline_build_is_named_once_wherever_it_lands() {
    let (device, queue) = device();
    let recon = demo(8);
    let mut r = SceneRenderer::new();

    let first = stages(true, |progress| {
        r.upload_points(&device, RECON, &recon, progress);
    });
    let second = stages(true, |progress| {
        r.upload_thumbnails(&device, &queue, RECON, &recon, None, progress);
    });

    assert!(
        first.contains(&"pipelines".to_string()),
        "the first upload built them silently: {first:?}",
    );
    assert!(
        !second.contains(&"pipelines".to_string()),
        "the second upload charged for them again: {second:?}",
    );
}

/// The same call with the checkbox off reports nothing at all, which is what
/// makes it affordable to leave these call sites in the frame path.
#[test]
fn the_point_upload_names_no_stages_with_detail_off() {
    let (device, _queue) = device();
    let recon = demo(64);
    let mut r = SceneRenderer::new();

    let rows = stages(false, |progress| {
        r.upload_points(&device, RECON, &recon, progress);
    });

    assert!(rows.is_empty(), "detail was off and yet: {rows:?}");
}

/// What the patch upload divides into: finding the patches, allocating the
/// atlas, filling it, and the instances that address it.
#[test]
fn the_patch_upload_names_its_stages_with_detail_on() {
    let (device, queue) = device();
    let present = [true, false, true, true];
    let recon = with_patches(demo(present.len()), 16, &present, None, None);
    let mut r = SceneRenderer::new();

    let rows = stages(true, |progress| {
        r.upload_patches(&device, &queue, RECON, &recon, progress);
    });

    assert_eq!(
        rows,
        [
            "pipelines",
            "repack",
            "scan",
            "atlas",
            "tiles",
            "heights",
            "instances",
            "buffers",
        ],
    );
}

/// An upload that kept the atlas says so in one stage rather than in silence:
/// `repack` alone is the shape of a reuse, and the absence of `tiles` is what
/// tells a reader the expensive half did not run.
#[test]
fn a_reused_patch_atlas_names_only_the_repack() {
    let (device, queue) = device();
    let present = [true, false, true, true];
    let before = with_patches(demo(present.len()), 16, &present, None, None);
    let mut r = SceneRenderer::new();
    r.upload_patches(&device, &queue, RECON, &before, &SILENT);

    let after = with_points_moved(before);
    let rows = stages(true, |progress| {
        assert_eq!(
            r.upload_patches(&device, &queue, RECON, &after, progress),
            Uploaded::Reused,
        );
    });

    assert_eq!(rows, ["repack"]);
}

/// The thumbnail atlas divides the same way the patch atlas does, and the
/// second call reports nothing because it wrote nothing.
#[test]
fn the_thumbnail_upload_names_its_stages_with_detail_on() {
    let (device, queue) = device();
    let recon = demo(8);
    let mut r = SceneRenderer::new();

    let rows = stages(true, |progress| {
        r.upload_thumbnails(&device, &queue, RECON, &recon, None, progress);
    });
    assert_eq!(rows, ["pipelines", "atlas", "tiles"]);

    let again = stages(true, |progress| {
        assert_eq!(
            r.upload_thumbnails(&device, &queue, RECON, &recon, None, progress),
            Uploaded::Reused,
        );
    });
    assert!(again.is_empty(), "the reuse reported: {again:?}");
}

/// A stage says what it worked over, since a time without a quantity cannot be
/// read as fast or slow. The counts are the upload's own, not invented for the
/// row.
#[test]
fn the_stages_that_carry_a_count_say_what_they_counted() {
    let (device, queue) = device();
    let present = [true, false, true, true];
    let recon = with_patches(demo(present.len()), 16, &present, None, None);
    let mut r = SceneRenderer::new();

    let collector = crate::progress::Collector::new(true);
    r.upload_points(&device, RECON, &recon, &collector.progress());
    r.upload_patches(&device, &queue, RECON, &recon, &collector.progress());
    let notes: HashMap<String, Option<String>> = collector
        .take()
        .into_iter()
        .filter_map(|row| match row {
            crate::progress::Detail::Phase { name, note, .. } => Some((name.to_string(), note)),
            crate::progress::Detail::Message { .. } => None,
        })
        .collect();

    assert_eq!(notes["point spacing"].as_deref(), Some("4 points"));
    assert_eq!(
        notes["camera spacing"].as_deref(),
        Some(format!("{DEMO_IMAGES} cameras").as_str()),
    );
    assert_eq!(notes["scan"].as_deref(), Some("3 of 4 points"));
    // Three tiles over two columns is two bands, so two calls where there
    // used to be three. The note carries the band count because that is the
    // number this upload is priced by.
    assert_eq!(
        notes["tiles"].as_deref(),
        Some("3 at 16\u{d7}16 px in 2 bands"),
    );
}

#[test]
fn upload_thumbnails_builds_no_atlas_without_any_column() {
    // No display column and no column of the value's own: the frustums draw
    // their outlines and no image quads.
    let (device, queue) = device();
    let recon = SfmrReconstruction::demo(16);
    let mut r = SceneRenderer::new();

    assert_eq!(
        r.upload_thumbnails(&device, &queue, RECON, &recon, None, &SILENT),
        Uploaded::Built(0)
    );
    r.upload_frustums(&device, RECON, &recon, 1.0, 1.0);

    let b = bundle(&r);
    assert!(b.thumbnail_texture.is_none());
    assert_eq!(b.image_quad_count, 0);
    assert!(b.frustum_edge_count > 0, "the outlines are still drawn");
}

#[test]
fn a_built_column_fills_the_atlas_and_keeps_it() {
    use crate::display_thumbnails::tests::workspace_with_photographs;
    use crate::display_thumbnails::DisplayThumbnails;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let recon = workspace_with_photographs(&dir, &[]);
    let display = DisplayThumbnails::build(
        &recon,
        &sfmtool_core::camera::PhotographCache::new(Default::default()),
        &SILENT,
    )
    .expect("nothing cancels it")
    .0
    .expect("photographs");
    let (device, queue) = device();
    let mut r = SceneRenderer::new();

    // Every row is built when the node arrives, so the first upload writes
    // every cell.
    assert_eq!(
        r.upload_thumbnails(&device, &queue, RECON, &recon, Some(&display), &SILENT),
        Uploaded::Built(DEMO_IMAGES as usize)
    );
    // The same column and image list keep the atlas.
    assert_eq!(
        r.upload_thumbnails(&device, &queue, RECON, &recon, Some(&display), &SILENT),
        Uploaded::Reused
    );
}

/// Rows filled in after the open, once their photographs' mipmaps are made:
/// the atlas keeps its texture and writes only the cells of the rows filled
/// since it was last written, and says the node's column changed only until
/// then. A column of another build is written whole into a new texture.
#[test]
fn rows_filled_in_after_the_open_write_only_their_cells() {
    use crate::display_thumbnails::tests::{column_awaiting, flat_row};

    let mut recon = SfmrReconstruction::demo(16);
    recon.workspace_dir = std::path::PathBuf::from("ws");
    let path = |i: usize| recon.workspace_dir.join(&recon.image_set.images[i].name);
    let built = column_awaiting(&recon, &[1, 4, 6]);
    let (device, queue) = device();
    let mut r = SceneRenderer::new();
    assert!(r.thumbnails_changed(RECON, Some(&built)));
    assert_eq!(
        r.upload_thumbnails(&device, &queue, RECON, &recon, Some(&built), &SILENT),
        Uploaded::Built(DEMO_IMAGES as usize)
    );
    let texture = bundle(&r).thumbnail_texture.clone().expect("an atlas");
    assert!(!r.thumbnails_changed(RECON, Some(&built)));

    let once = Arc::new(built.with_rows(&[(path(4), flat_row([1, 2, 3]))]).unwrap());
    assert!(r.thumbnails_changed(RECON, Some(&once)));
    assert_eq!(
        r.upload_thumbnails(&device, &queue, RECON, &recon, Some(&once), &SILENT),
        Uploaded::Built(1)
    );
    assert!(bundle(&r).thumbnail_texture.as_ref() == Some(&texture));
    assert!(!r.thumbnails_changed(RECON, Some(&once)));

    let twice = Arc::new(
        once.with_rows(&[
            (path(1), flat_row([4, 5, 6])),
            (path(6), flat_row([7, 8, 9])),
        ])
        .unwrap(),
    );
    assert_eq!(
        r.upload_thumbnails(&device, &queue, RECON, &recon, Some(&twice), &SILENT),
        Uploaded::Built(2)
    );
    assert!(bundle(&r).thumbnail_texture.as_ref() == Some(&texture));

    let other = column_awaiting(&recon, &[]);
    assert_eq!(
        r.upload_thumbnails(&device, &queue, RECON, &recon, Some(&other), &SILENT),
        Uploaded::Built(DEMO_IMAGES as usize)
    );
    assert!(bundle(&r).thumbnail_texture.as_ref() != Some(&texture));
}

// ── The camera model proposal's preview ─────────────────────────────────
//
// A target per row of each point buffer and per slot of each surfel buffer,
// written once per answer, and the blend in the node's uniforms. See
// `upload/preview.rs`.

/// Preview targets for a node of `base` base rows and `added` addition rows,
/// moving base row 5 and addition row 0 and colouring base row 7.
fn preview_targets(
    generation: u64,
    base: usize,
    added: usize,
) -> Arc<crate::camera_model_proposal::preview::PreviewTargets> {
    use crate::camera_model_proposal::preview::{FLAG_LOSES, FLAG_MOVES, FLAG_STILL};
    let still = [0.0, 0.0, 0.0, FLAG_STILL];
    let mut targets = crate::camera_model_proposal::preview::PreviewTargets {
        generation,
        base: vec![still; base],
        base_size: vec![1.0; base],
        additions: vec![still; added],
        additions_size: vec![1.0; added],
        touched: Vec::new(),
    };
    targets.base[5] = [1.0, 2.0, 3.0, FLAG_MOVES];
    targets.base_size[5] = 0.5;
    targets.base[7] = [0.0, 0.0, 0.0, FLAG_LOSES];
    if added > 0 {
        targets.additions[0] = [4.0, 5.0, 6.0, FLAG_MOVES];
        targets.additions_size[0] = 2.0;
    }
    Arc::new(targets)
}

fn draw(
    targets: &Arc<crate::camera_model_proposal::preview::PreviewTargets>,
    s: f32,
) -> crate::camera_model_proposal::PreviewDraw {
    crate::camera_model_proposal::PreviewDraw {
        recon: RECON,
        targets: Arc::clone(targets),
        s,
    }
}

/// The preview buffers are created at the point buffers' row counts, with
/// `COPY_DST`, the surfel rows written by slot through `slot_of_point`, a row
/// that does not move carrying flag 0; the blend reaches the base's and the
/// additions' `ReconUniforms`; and they are dropped when the preview ends.
#[test]
fn the_preview_buffers_follow_the_point_buffers_and_carry_the_blend() {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    let base = Arc::new(with_patches(demo(40), 8, &[true; 40], None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    let mut edited = loaded.clone();
    let record = moved_record(&edited, 3);
    edited.replace_point(3, record).expect("a live point");
    sync(&mut renderer, &device, &queue, RECON, &edited);

    let targets = preview_targets(1, 40, 1);
    renderer.set_preview(&device, Some(&draw(&targets, 0.25)));
    let preview = bundle(&renderer).preview.as_ref().expect("a preview");
    assert_eq!(preview.generation, 1);
    assert_eq!(preview.points.size(), 40 * 16);
    assert!(preview
        .points
        .usage()
        .contains(wgpu::BufferUsages::COPY_DST));
    assert_eq!(preview.additions.as_ref().map(|b| b.size()), Some(16));
    let patch = bundle(&renderer).patch.as_ref().expect("surfels");
    let slot = |point: u32| patch.slot_of_point[&point] as usize;
    assert_eq!(preview.built_patches.len(), patch.count as usize);
    assert_eq!(preview.built_patches[slot(5)].target, [1.0, 2.0, 3.0, 1.0]);
    assert_eq!(preview.built_patches[slot(5)].size_factor, 0.5);
    assert_eq!(preview.built_patches[slot(7)].target[3], 2.0);
    assert_eq!(preview.built_patches[slot(0)].target[3], 0.0);
    assert_eq!(preview.built_patches[slot(0)].size_factor, 1.0);
    assert!(preview.patches.is_some() && preview.addition_patches.is_some());

    // The blend, in both bundles' uniforms; a frame of motion keeps the
    // buffers it has.
    let uniforms = recon_uniforms(bundle(&renderer), 1.0, true);
    assert_eq!(uniforms.preview_s, 0.25);
    renderer.set_preview(&device, Some(&draw(&targets, 0.75)));
    assert_eq!(recon_uniforms(bundle(&renderer), 1.0, true).preview_s, 0.75);
    assert_eq!(bundle(&renderer).preview.as_ref().unwrap().generation, 1);
    // A preview on another node, or none, drops this one's; another node's
    // bundle never had one.
    renderer.set_preview(&device, None);
    assert!(bundle(&renderer).preview.is_none());
    assert_eq!(recon_uniforms(bundle(&renderer), 1.0, true).preview_s, 0.0);

    // Rows laid out for another buffer are not drawn.
    renderer.set_preview(&device, Some(&draw(&preview_targets(2, 39, 1), 1.0)));
    assert!(bundle(&renderer).preview.is_none(), "rows that do not fit");

    // A new base drops the preview, as it drops the additions.
    renderer.set_preview(&device, Some(&draw(&targets, 1.0)));
    assert!(bundle(&renderer).preview.is_some());
    renderer.upload_points(&device, RECON, &demo(40), &SILENT);
    assert!(bundle(&renderer).preview.is_none());
}

/// An addition's surfel row is found through the additions' slot map, keyed
/// by the version's index past the base's rows.
#[test]
fn an_additions_surfel_row_is_found_past_the_base_rows() {
    let targets = preview_targets(1, 40, 1);
    let slots: std::collections::HashMap<u32, u32> = [(40, 0)].into_iter().collect();
    let rows = super::preview::surfel_preview_rows(&slots, 1, &targets);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].target, [4.0, 5.0, 6.0, 1.0]);
    assert_eq!(rows[0].size_factor, 2.0);
}

// ── per-image intrinsics ────────────────────────────────────────────────

/// The image the adjustment tests give a non-zero intrinsic adjustment. Demo
/// point 3 is observed by images 3 and 4, so its rays pass through it.
const ADJUSTED: usize = 3;

/// A frustum geometry as bytes, so two builds compare exactly.
fn frustum_bytes(geometry: &super::frustums::FrustumGeometry) -> [Vec<u8>; 4] {
    [
        bytemuck::cast_slice::<_, u8>(&geometry.edges).to_vec(),
        bytemuck::cast_slice::<_, u8>(&geometry.pinhole_quads).to_vec(),
        bytemuck::cast_slice::<_, u8>(&geometry.distorted_vertices).to_vec(),
        bytemuck::cast_slice::<_, u8>(&geometry.distorted_indices).to_vec(),
    ]
}

/// The three ways image [`ADJUSTED`] can be read: through the shared camera,
/// with the test adjustment on top of it, and on a camera entry of its own
/// holding the adjusted intrinsics.
fn adjusted_triple(
    recon: SfmrReconstruction,
) -> (SfmrReconstruction, SfmrReconstruction, SfmrReconstruction) {
    use crate::test_support::{image_on_own_camera, with_adjustment, ADJUSTMENT};
    let adjusted = with_adjustment(recon.clone(), ADJUSTED, ADJUSTMENT);
    let own = image_on_own_camera(&adjusted, ADJUSTED);
    (recon, adjusted, own)
}

/// An image with an intrinsic adjustment draws its frustum through its own
/// intrinsics: exactly the frustum of the same image on a camera entry that
/// holds those intrinsics, and not the shared camera's, for the flat pinhole
/// quad and the tessellated distorted and fisheye grids alike.
#[test]
fn a_frustum_is_built_through_its_image_s_own_intrinsics() {
    for recon in [
        demo(16),
        with_camera_model(demo(16), radial_distorted()),
        with_camera_model(demo(16), fisheye()),
    ] {
        let (shared, adjusted, own) = adjusted_triple(recon);
        let geometry = |recon: &SfmrReconstruction| {
            frustum_bytes(&super::frustums::frustum_geometry(recon, 1.0, true))
        };
        assert_eq!(geometry(&adjusted), geometry(&own));
        assert_ne!(geometry(&adjusted), geometry(&shared));
    }
}

/// The background photograph's mesh is laid along the rays of the image's own
/// intrinsics.
#[test]
fn the_background_mesh_is_built_through_its_image_s_own_intrinsics() {
    for recon in [demo(16), with_camera_model(demo(16), fisheye())] {
        let (shared, adjusted, own) = adjusted_triple(recon);
        let mesh = |recon: &SfmrReconstruction| {
            let (vertices, indices) = super::bg_image::bg_image_mesh(recon, ADJUSTED, [1.0, 1.0]);
            (bytemuck::cast_slice::<_, u8>(&vertices).to_vec(), indices)
        };
        assert_eq!(mesh(&adjusted), mesh(&own));
        assert_ne!(mesh(&adjusted), mesh(&shared));
    }
}

/// A track ray leaves its image through the image's own intrinsics, so the
/// ray from the adjusted image moves and the other image's does not.
#[test]
fn track_rays_leave_through_their_image_s_own_intrinsics() {
    let (shared, adjusted, own) = adjusted_triple(demo_without_keypoints(4));
    let cache = sift_cache(shared.image_set.images.len(), 8);
    let rays = |recon: &SfmrReconstruction| {
        let edges = track_ray_instances(&edited_of(recon), point(3), &cache, &identity());
        assert_eq!(edges.len(), 2, "point 3 is observed by images 3 and 4");
        edges.iter().map(|e| [e.a, e.b]).collect::<Vec<_>>()
    };
    let (shared, adjusted, own) = (rays(&shared), rays(&adjusted), rays(&own));
    assert_eq!(adjusted, own);
    // The demo's two observations are in image order: image 3, then image 4.
    assert_ne!(
        adjusted[0], shared[0],
        "the adjusted image's ray did not move"
    );
    assert_eq!(adjusted[1], shared[1], "the other image's ray moved");
}

/// With every adjustment zero, a camera that lists both parameters as varying
/// per image draws exactly what it drew before adjustments existed: the
/// frustums, the background mesh and the track rays are the same bytes.
#[test]
fn zero_adjustments_draw_exactly_the_shared_camera() {
    use crate::test_support::with_adjustment;
    for recon in [
        demo_without_keypoints(4),
        with_camera_model(demo_without_keypoints(4), fisheye()),
    ] {
        let listed = with_adjustment(recon.clone(), ADJUSTED, Default::default());
        assert!(listed.image_set.camera_per_image_adjustments(0).any());
        assert_eq!(
            frustum_bytes(&super::frustums::frustum_geometry(&listed, 1.0, true)),
            frustum_bytes(&super::frustums::frustum_geometry(&recon, 1.0, true)),
        );
        let (a, b) = (
            super::bg_image::bg_image_mesh(&listed, ADJUSTED, [1.0, 1.0]),
            super::bg_image::bg_image_mesh(&recon, ADJUSTED, [1.0, 1.0]),
        );
        assert_eq!(
            (bytemuck::cast_slice::<_, u8>(&a.0), a.1),
            (bytemuck::cast_slice::<_, u8>(&b.0), b.1)
        );
        let cache = sift_cache(recon.image_set.images.len(), 8);
        let rays = |recon: &SfmrReconstruction| {
            let edges = track_ray_instances(&edited_of(recon), point(3), &cache, &identity());
            bytemuck::cast_slice::<_, u8>(&edges).to_vec()
        };
        assert_eq!(rays(&listed), rays(&recon));
    }
}

// ── per-image lens corrections ──────────────────────────────────────────

/// The three ways image [`ADJUSTED`] of an `SFMTOOL_PINHOLE` reconstruction
/// can be read: through the shared camera, with the test lens corrections on
/// top of it, its rates read on `scanlines`, and on a camera entry of its own
/// holding the corrected intrinsics.
fn corrected_triple(
    recon: SfmrReconstruction,
    scanlines: sfmtool_core::camera::RollingShutterScanlines,
) -> (SfmrReconstruction, SfmrReconstruction, SfmrReconstruction) {
    use crate::test_support::{
        as_sfmtool_pinhole, image_on_own_camera, with_lens_corrections, LENS_CORRECTIONS,
    };
    let shared = as_sfmtool_pinhole(recon);
    let corrected = with_lens_corrections(shared.clone(), ADJUSTED, LENS_CORRECTIONS, scanlines);
    let own = image_on_own_camera(&corrected, ADJUSTED);
    (shared, corrected, own)
}

/// Both scanlines settings.
const SCANLINES: [sfmtool_core::camera::RollingShutterScanlines; 2] = [
    sfmtool_core::camera::RollingShutterScanlines::Rows,
    sfmtool_core::camera::RollingShutterScanlines::Columns,
];

/// An image with a radial correction and rolling-shutter rates draws its
/// frustum and image quad through them: exactly the frustum of the same image
/// on a camera entry that holds the corrected intrinsics, and not the shared
/// camera's, with rows and with columns.
#[test]
fn a_frustum_is_built_through_its_image_s_lens_corrections() {
    for scanlines in SCANLINES {
        let (shared, corrected, own) = corrected_triple(demo(16), scanlines);
        let geometry = |recon: &SfmrReconstruction| {
            frustum_bytes(&super::frustums::frustum_geometry(recon, 1.0, true))
        };
        assert_eq!(geometry(&corrected), geometry(&own));
        assert_ne!(geometry(&corrected), geometry(&shared));
    }
}

/// Rolling-shutter rates alone, on a lens that does not distort, still draw
/// the image's frustum as a tessellated grid: a flat quad between the four
/// corner rays would leave out how the readout bends the frame's edges.
#[test]
fn rates_alone_tessellate_the_image_s_frustum() {
    use crate::test_support::{as_sfmtool_pinhole, with_lens_corrections, LENS_CORRECTIONS};
    let shared = as_sfmtool_pinhole(demo(16));
    let rates = sfmtool_core::IntrinsicAdjustment {
        rolling_shutter: LENS_CORRECTIONS.rolling_shutter,
        ..Default::default()
    };
    let corrected = with_lens_corrections(
        shared.clone(),
        ADJUSTED,
        rates,
        sfmtool_core::camera::RollingShutterScanlines::Rows,
    );
    let images = shared.image_set.images.len();
    let flat = super::frustums::frustum_geometry(&shared, 1.0, true);
    assert_eq!(flat.pinhole_quads.len(), images);
    assert!(flat.distorted_vertices.is_empty());

    let geometry = super::frustums::frustum_geometry(&corrected, 1.0, true);
    assert_eq!(geometry.pinhole_quads.len(), images - 1);
    assert!(geometry
        .pinhole_quads
        .iter()
        .all(|q| q.frustum_index != ADJUSTED as u32));
    let n = DISTORTION_SUBDIVISIONS + 1;
    assert_eq!(geometry.distorted_vertices.len(), n * n);
    assert!(geometry
        .distorted_vertices
        .iter()
        .all(|v| v.frustum_index == ADJUSTED as u32));
}

/// An image with no pose, as one Add Images appends after the posed ones,
/// draws no frustum and no image quad, and every other image draws its own
/// eight edges and quad.
#[test]
fn an_unposed_image_draws_no_frustum() {
    let mut recon = demo(16);
    let mut unposed = recon.image_set.images[0].clone();
    unposed.name = "image_new.jpg".to_string();
    unposed.translation_xyz = nalgebra::Vector3::from_element(f64::NAN);
    recon.image_set.images.push(unposed);
    recon.metadata.image_count = recon.image_set.images.len() as u32;
    recon.rebuild_derived_fields();
    let last = recon.image_set.images.len() as u32 - 1;

    let geometry = super::frustums::frustum_geometry(&recon, 1.0, true);
    assert_eq!(geometry.edges.len(), 8 * last as usize);
    assert_eq!(geometry.pinhole_quads.len(), last as usize);
    assert!(geometry.edges.iter().all(|e| e.frustum_index != last
        && e.endpoint_a
            .iter()
            .chain(&e.endpoint_b)
            .all(|c| c.is_finite())));
    assert!(geometry
        .pinhole_quads
        .iter()
        .all(|q| q.frustum_index != last));
}

/// The background photograph's mesh is laid along the rays of the image's
/// corrected intrinsics, tessellated as a distorted lens's is.
#[test]
fn the_background_mesh_is_built_through_its_image_s_lens_corrections() {
    for scanlines in SCANLINES {
        let (shared, corrected, own) = corrected_triple(demo(16), scanlines);
        let mesh = |recon: &SfmrReconstruction| {
            let (vertices, indices) = super::bg_image::bg_image_mesh(recon, ADJUSTED, [1.0, 1.0]);
            (bytemuck::cast_slice::<_, u8>(&vertices).to_vec(), indices)
        };
        assert_eq!(mesh(&corrected), mesh(&own));
        let (corrected, shared) = (mesh(&corrected), mesh(&shared));
        assert_ne!(corrected, shared);
        assert!(
            corrected.1.len() > shared.1.len(),
            "the corrected image's mesh is not tessellated as a distorted lens's"
        );
    }
}

/// A track ray leaves its image through the image's corrected intrinsics, so
/// the ray from the corrected image moves and the other image's does not.
#[test]
fn track_rays_leave_through_their_image_s_lens_corrections() {
    for scanlines in SCANLINES {
        let (shared, corrected, own) = corrected_triple(demo_without_keypoints(4), scanlines);
        let cache = sift_cache(shared.image_set.images.len(), 8);
        let rays = |recon: &SfmrReconstruction| {
            let edges = track_ray_instances(&edited_of(recon), point(3), &cache, &identity());
            assert_eq!(edges.len(), 2, "point 3 is observed by images 3 and 4");
            edges.iter().map(|e| [e.a, e.b]).collect::<Vec<_>>()
        };
        let (shared, corrected, own) = (rays(&shared), rays(&corrected), rays(&own));
        assert_eq!(corrected, own);
        assert_ne!(
            corrected[0], shared[0],
            "the corrected image's ray did not move"
        );
        assert_eq!(corrected[1], shared[1], "the other image's ray moved");
    }
}

/// With every correction zero, a camera that lists the radial correction and
/// the rolling shutter as varying per image, with a scanlines setting, draws
/// exactly what it drew without them: the frustums, the background mesh and
/// the track rays are the same bytes.
#[test]
fn zero_lens_corrections_draw_exactly_the_shared_camera() {
    use crate::test_support::{as_sfmtool_pinhole, with_lens_corrections};
    for scanlines in SCANLINES {
        let recon = as_sfmtool_pinhole(demo_without_keypoints(4));
        let listed = with_lens_corrections(recon.clone(), ADJUSTED, Default::default(), scanlines);
        let varies = listed.image_set.camera_per_image_adjustments(0);
        assert!(varies.radial_bspline && varies.rolling_shutter);
        assert_eq!(
            frustum_bytes(&super::frustums::frustum_geometry(&listed, 1.0, true)),
            frustum_bytes(&super::frustums::frustum_geometry(&recon, 1.0, true)),
        );
        let (a, b) = (
            super::bg_image::bg_image_mesh(&listed, ADJUSTED, [1.0, 1.0]),
            super::bg_image::bg_image_mesh(&recon, ADJUSTED, [1.0, 1.0]),
        );
        assert_eq!(
            (bytemuck::cast_slice::<_, u8>(&a.0), a.1),
            (bytemuck::cast_slice::<_, u8>(&b.0), b.1)
        );
        let cache = sift_cache(recon.image_set.images.len(), 8);
        let rays = |recon: &SfmrReconstruction| {
            let edges = track_ray_instances(&edited_of(recon), point(3), &cache, &identity());
            bytemuck::cast_slice::<_, u8>(&edges).to_vec()
        };
        assert_eq!(rays(&listed), rays(&recon));
    }
}

// ── Point style ─────────────────────────────────────────────────────────
//
// A node in the Patches style draws each point that has a surfel as that
// surfel and every other point as a dot. The point shader leaves a dot out
// where the word in the point buffer carries `MASK_HAS_SURFEL` and the node's
// uniforms say `points_as_patches`; these tests hold the two halves the CPU
// writes. See `specs/gui/scene-graph.md` § "Point style".

/// Whether each base point's word, as last written, carries the surfel bit.
fn surfel_bits(renderer: &SceneRenderer) -> Vec<bool> {
    bundle(renderer)
        .written_point_words
        .iter()
        .map(|word| word & super::MASK_HAS_SURFEL != 0)
        .collect()
}

/// Exactly the points the atlas packed a surfel for carry the bit, whatever
/// else their word says, and the node's uniforms and the patch pass follow
/// `points_as_patches`.
#[test]
fn the_points_with_a_surfel_are_marked_for_the_point_pass_to_leave_out() {
    use super::overlay::{MASK_ALIVE, MASK_DELETED, MASK_HIGHLIGHTED};
    use super::MASK_HAS_SURFEL;

    let (device, queue) = device();
    let mut r = SceneRenderer::new();
    let present = [true, false, true, true, false, true];
    let base = Arc::new(with_patches(demo(present.len()), 8, &present, None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    sync(&mut r, &device, &queue, RECON, &loaded);
    assert_eq!(surfel_bits(&r), present, "a fresh upload");
    for (index, &word) in bundle(&r).written_point_words.iter().enumerate() {
        assert_eq!(word & !MASK_HAS_SURFEL, MASK_ALIVE, "point {index}");
    }

    // The patch pass draws the node, and its uniforms tell the point pass to
    // leave the marked dots out, only while `points_as_patches` is on.
    for (points_as_patches, show_points, drawn) in [
        (true, true, true),
        (false, true, false),
        (true, false, false),
    ] {
        r.set_node_display(
            RECON,
            NodeDisplay {
                points_as_patches,
                show_points,
                ..NodeDisplay::default()
            },
        );
        assert_eq!(
            recon_uniforms(bundle(&r), 1.0, true).points_as_patches,
            u32::from(points_as_patches),
        );
        assert_eq!(
            r.drawn(ReconResources::draws_surfels).count(),
            usize::from(drawn),
            "points_as_patches={points_as_patches}, show_points={show_points}"
        );
    }

    // A mark written over a point keeps its bit, and a deleted point's word is
    // the deleted word alone.
    let mut edited = loaded.clone();
    edited.delete_point(0).expect("a live point");
    let highlighted: std::collections::HashSet<u32> = [2, 4].into();
    let marks = super::PointMarks {
        highlighted: &highlighted,
        ..super::PointMarks::none()
    };
    r.update_point_mask(&queue, RECON, &edited.deleted_points, marks);
    let words = &bundle(&r).written_point_words;
    assert_eq!(words[0], MASK_DELETED);
    assert_eq!(words[2], MASK_HIGHLIGHTED | MASK_HAS_SURFEL);
    assert_eq!(words[4], MASK_HIGHLIGHTED);

    // A bulk edit that keeps the atlas still marks the new point buffer.
    let moved = with_points_moved((*base).clone());
    r.upload_points(&device, RECON, &moved, &SILENT);
    assert_eq!(
        surfel_bits(&r),
        [false; 6],
        "the point upload knows no surfel"
    );
    assert_eq!(
        r.upload_patches(&device, &queue, RECON, &moved, &SILENT),
        Uploaded::Reused,
    );
    assert_eq!(surfel_bits(&r), present, "after a kept atlas");

    // A point the overlay adds with a patch is marked in the additions' own
    // buffer, by the additions' own atlas.
    let mut edited = sfmtool_core::EditedReconstruction::new(Arc::new(moved));
    let record = moved_record(&edited, 3);
    edited.replace_point(3, record).expect("a live point");
    r.upload_additions(&device, &queue, RECON, &edited);
    let written = &additions(&r).expect("an addition").written_point_words;
    assert_eq!(
        written,
        &[MASK_ALIVE | MASK_HAS_SURFEL],
        "the addition's word"
    );
}

/// The hidden-outline pass is recorded only in a frame with an outlined surfel
/// to draw: the selected or hovered point's, or a called-out point's, on a node
/// that draws its surfels. A highlighted point without a surfel is a dot, and a
/// node in the Dots style, with its Points eye off or hidden draws no surfel
/// to outline.
#[test]
fn the_hidden_outline_pass_waits_for_a_drawn_surfel_to_be_highlighted() {
    let (device, queue) = device();
    let mut r = SceneRenderer::new();
    let present = [true, false, true];
    let base = Arc::new(with_patches(demo(present.len()), 8, &present, None, None));
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::clone(&base));
    sync(&mut r, &device, &queue, RECON, &loaded);

    assert!(!r.has_outlined_surfel(None, None), "nothing is highlighted");
    assert!(
        r.has_outlined_surfel(Some(point(0)), None),
        "the selected surfel"
    );
    assert!(
        r.has_outlined_surfel(None, Some(point(2))),
        "the hovered surfel"
    );
    assert!(
        !r.has_outlined_surfel(Some(point(1)), Some(point(1))),
        "a point without a surfel"
    );

    let called_out = |r: &mut SceneRenderer, points: &[u32]| {
        let highlighted: std::collections::HashSet<u32> = points.iter().copied().collect();
        let marks = super::PointMarks {
            highlighted: &highlighted,
            ..super::PointMarks::none()
        };
        r.update_point_mask(&queue, RECON, &loaded.deleted_points, marks);
    };
    called_out(&mut r, &[1]);
    assert!(!r.has_outlined_surfel(None, None), "a called-out dot");
    called_out(&mut r, &[1, 2]);
    assert!(r.has_outlined_surfel(None, None), "a called-out surfel");

    for (what, display) in [
        (
            "the Dots style",
            NodeDisplay {
                points_as_patches: false,
                ..NodeDisplay::default()
            },
        ),
        (
            "the Points eye off",
            NodeDisplay {
                show_points: false,
                ..NodeDisplay::default()
            },
        ),
        (
            "the node hidden",
            NodeDisplay {
                visible: false,
                ..NodeDisplay::default()
            },
        ),
    ] {
        r.set_node_display(RECON, display);
        assert!(
            !r.has_outlined_surfel(Some(point(0)), Some(point(2))),
            "{what}"
        );
    }

    // The frame's uniform write records the answer for the pass.
    r.set_node_display(RECON, NodeDisplay::default());
    called_out(&mut r, &[]);
    for (selected, recorded) in [(Some(point(0)), true), (None, false)] {
        r.update_uniforms(
            &queue,
            &crate::viewer_3d::ViewportCamera::default(),
            0.0,
            2.0,
            true,
            1.0,
            [0.0; 3],
            0.0,
            1.0,
            0.0,
            selected,
            None,
            None,
            0.0,
            1.0,
            0.0,
            false,
            1.0,
            false,
        );
        assert_eq!(r.outlined_surfel, recorded, "selected {selected:?}");
    }
}

/// A node with nothing for the patch pass to draw marks no point, so the
/// Patches style draws every point as a dot: no patch data at all, frames with
/// no bitmaps, and patch data an edit has since removed.
#[test]
fn a_node_with_no_patch_data_marks_no_point_for_a_surfel() {
    let (device, queue) = device();
    let mut r = SceneRenderer::new();
    let mut frames_only = with_patches(demo(6), 8, &[true; 6], None, None);
    frames_only.point_set.patch_bitmaps_y_x_rgba = None;
    let with_data = with_patches(demo(6), 8, &[true; 6], None, None);
    for (name, recon, expected) in [
        ("no patch data", demo(6), [false; 6]),
        ("patch data", with_data, [true; 6]),
        ("frames without bitmaps", frames_only, [false; 6]),
        ("patch data removed", demo(6), [false; 6]),
    ] {
        let loaded = sfmtool_core::EditedReconstruction::new(Arc::new(recon));
        sync(&mut r, &device, &queue, RECON, &loaded);
        assert_eq!(surfel_bits(&r), expected, "{name}");
    }
}

/// The mirror's composition: a node in the Patches style draws its points as
/// surfels only above zero patch opacity, and the Dots style never does.
#[test]
fn the_patches_style_draws_dots_at_zero_patch_opacity() {
    use crate::scene::{PointStyle, SceneNode};

    let mut node = SceneNode::demo(with_patches(demo(6), 8, &[true; 6], None, None));
    assert_eq!(node.point_style, PointStyle::Patches);
    for (style, opacity, expected) in [
        (PointStyle::Patches, 1.0, true),
        (PointStyle::Patches, 0.25, true),
        (PointStyle::Patches, 0.0, false),
        (PointStyle::Dots, 1.0, false),
    ] {
        node.point_style = style;
        assert_eq!(
            NodeDisplay::of(&node, None, opacity).points_as_patches,
            expected,
            "{style:?} at opacity {opacity}"
        );
    }
}

/// A point whose bitmap row is all zero stores no patch even with a frame, so
/// the atlas packs no surfel for it, which would be a black square, and its
/// dot stays.
#[test]
fn a_point_with_an_all_zero_bitmap_row_keeps_its_dot() {
    let (device, queue) = device();
    let mut r = SceneRenderer::new();
    let recon = zero_bitmap_rows(with_patches(demo(6), 8, &[true; 6], None, None), &[1, 4]);
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::new(recon));
    sync(&mut r, &device, &queue, RECON, &loaded);
    assert_eq!(
        patch_count(&r),
        4,
        "a surfel packed for a point with no patch"
    );
    assert_eq!(surfel_bits(&r), [true, false, true, true, false, true]);
}

/// A point has a patch frame when its `u` is nonzero, whatever its `v`
/// (`sfmtool_core::reconstruction::patch_frame_is_stored`, the rule `sfm
/// web-export` follows too): a zero `u` with a nonzero `v` packs no surfel, and
/// a nonzero `u` with a zero `v` packs one.
#[test]
fn a_point_has_a_patch_frame_when_its_u_is_nonzero() {
    let (device, queue) = device();
    let mut r = SceneRenderer::new();
    let mut recon = with_patches(demo(6), 8, &[true; 6], None, None);
    let u = recon.point_set.patch_u_halfvec_xyz.as_mut().unwrap();
    u.row_mut(1).fill(0.0);
    let v = recon.point_set.patch_v_halfvec_xyz.as_mut().unwrap();
    v.row_mut(4).fill(0.0);
    let u = recon.point_set.patch_u_halfvec_xyz.as_ref().unwrap();
    let rule: Vec<bool> = u
        .outer_iter()
        .map(|row| sfmtool_core::reconstruction::patch_frame_is_stored([row[0], row[1], row[2]]))
        .collect();
    let loaded = sfmtool_core::EditedReconstruction::new(Arc::new(recon));
    sync(&mut r, &device, &queue, RECON, &loaded);
    assert_eq!(surfel_bits(&r), [true, false, true, true, true, true]);
    assert_eq!(surfel_bits(&r), rule, "the packing follows the shared rule");
}

// ── measured patch surfaces ─────────────────────────────────────────────

/// Give `recon`'s points a patch surface at resolution `r`: point `i` takes
/// `statuses[i]` and the height codes `codes(i)`, row-major.
fn with_patch_surface(
    mut recon: SfmrReconstruction,
    r: usize,
    statuses: &[sfmtool_core::PatchSurfaceStatus],
    codes: impl Fn(usize) -> Vec<i8>,
) -> SfmrReconstruction {
    let n = statuses.len();
    let mut heights = ndarray::Array3::<i8>::zeros((n, r, r));
    for i in 0..n {
        let row = codes(i);
        assert_eq!(row.len(), r * r);
        for (k, &c) in row.iter().enumerate() {
            heights[[i, k / r, k % r]] = c;
        }
    }
    let observations = recon.point_set.tracks.len();
    recon.point_set.patch_surface = Some(Arc::new(sfmtool_core::PatchSurfaceColumns {
        resolution: r,
        height_codes_y_x: heights,
        visibility_y_x_bits: Array2::<u8>::from_elem((observations, (r * r).div_ceil(8)), 0xff),
        status: ndarray::Array1::from_iter(statuses.iter().map(|&s| s as u8)),
    }));
    recon
}

/// A 4 x 4 ramp of codes with one texel excluded: codes from -20 to 40 in
/// steps of 4, the excluded texel at index 5.
fn ramp_codes() -> Vec<i8> {
    (0..16)
        .map(|k| if k == 5 { -128 } else { (k as i8) * 4 - 20 })
        .collect()
}

/// A measured patch is marched with its codes and the range of its included
/// heights; a texel whose bitmap carries no colour is excluded from both; an
/// unmeasured patch, and a measured one at infinity, are drawn flat.
#[test]
fn only_a_finite_measured_patch_is_marched_with_its_height_range() {
    use sfmtool_core::PatchSurfaceStatus::{Measured, Unmeasured};
    let recon = with_patches(demo(4), 4, &[true; 4], None, None);
    let mut recon = with_patch_surface(
        recon,
        4,
        &[Measured, Unmeasured, Measured, Measured],
        |_| ramp_codes(),
    );
    // The highest texel of point 2 (index 15, code 40) has no colour.
    let mut bitmaps = (**recon.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap()).clone();
    bitmaps[[2, 3, 3, 3]] = 0;
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(bitmaps));
    recon.point_set.points[3].w = 0.0;
    let bitmaps = recon.point_set.patch_bitmaps_y_x_rgba.clone().unwrap();
    let marched = |i| super::patches::marched_surface(&recon.point_set, i, &bitmaps);
    let height = |code: i8| sfmtool_sfmr_format::decode_patch_height(code).unwrap();

    let first = marched(0).expect("a measured patch is marched");
    assert_eq!(first.codes, ramp_codes());
    assert_eq!(first.height_range, (height(-20), height(40)));

    assert_eq!(marched(1), None, "an unmeasured patch is drawn flat");
    assert_eq!(marched(3), None, "a patch at infinity is drawn flat");

    let third = marched(2).expect("a measured patch is marched");
    assert_eq!(third.codes[15], -128, "a texel with no colour is excluded");
    assert_eq!(third.codes[..15], ramp_codes()[..15]);
    assert_eq!(third.height_range, (height(-20), height(36)));
}

/// A patch surface at another resolution than the bitmaps draws every patch
/// flat rather than reading past a row.
#[test]
fn a_patch_surface_at_another_resolution_is_drawn_flat() {
    use sfmtool_core::PatchSurfaceStatus::Measured;
    let recon = with_patches(demo(2), 4, &[true; 2], None, None);
    let recon = with_patch_surface(recon, 2, &[Measured, Measured], |_| vec![0; 4]);
    let bitmaps = recon.point_set.patch_bitmaps_y_x_rgba.clone().unwrap();
    assert_eq!(
        super::patches::marched_surface(&recon.point_set, 0, &bitmaps),
        None
    );
}

/// A measured patch whose every texel is excluded is still marched, with a
/// range the march never hits: it draws no texel, as the format says.
#[test]
fn a_measured_patch_with_no_included_texel_draws_nothing() {
    use sfmtool_core::PatchSurfaceStatus::Measured;
    let recon = with_patches(demo(1), 4, &[true], None, None);
    let recon = with_patch_surface(recon, 4, &[Measured], |_| vec![-128; 16]);
    let bitmaps = recon.point_set.patch_bitmaps_y_x_rgba.clone().unwrap();
    let surface =
        super::patches::marched_surface(&recon.point_set, 0, &bitmaps).expect("still marched");
    assert!(surface.codes.iter().all(|&c| c == -128));
    assert_eq!(surface.height_range, (0.0, 0.0));
}

/// The height atlas is the grid of the colour atlas in one signed byte per
/// texel when a patch is marched, and a single texel when none is.
#[test]
fn the_height_atlas_shares_the_colour_atlas_grid() {
    use sfmtool_core::PatchSurfaceStatus::{Measured, Unmeasured};
    let (device, queue) = device();
    let present = [true, true, false, true, true];
    let flat = with_patches(demo(present.len()), 16, &present, None, None);
    let measured = with_patch_surface(
        flat.clone(),
        16,
        &[Measured, Unmeasured, Measured, Measured, Unmeasured],
        |i| vec![(i as i8) * 10; 256],
    );
    let mut r = SceneRenderer::new();

    r.upload_patches(&device, &queue, RECON, &measured, &SILENT);
    let patch = bundle(&r).patch.as_ref().expect("patches");
    let height = &patch.height_texture;
    assert_eq!(height.format(), wgpu::TextureFormat::R8Sint);
    assert_eq!(
        (
            height.width(),
            height.height(),
            height.depth_or_array_layers()
        ),
        (
            patch.atlas_texture.width(),
            patch.atlas_texture.height(),
            patch.atlas_texture.depth_or_array_layers(),
        ),
    );

    r.upload_patches(&device, &queue, RECON, &flat, &SILENT);
    let height = &bundle(&r).patch.as_ref().expect("patches").height_texture;
    assert_eq!((height.width(), height.height()), (1, 1));
}

/// The atlases are kept only while the patch surface column is the same, by
/// pointer, as the bitmaps are: a new surface rebuilds them.
#[test]
fn a_new_base_rebuilds_the_patch_atlas_when_the_patch_surface_changes() {
    use sfmtool_core::PatchSurfaceStatus::Measured;
    let (device, queue) = device();
    let before = with_patch_surface(
        with_patches(demo(4), 4, &[true; 4], None, None),
        4,
        &[Measured; 4],
        |_| ramp_codes(),
    );
    let mut r = SceneRenderer::new();
    r.upload_patches(&device, &queue, RECON, &before, &SILENT);
    let atlas = bundle(&r).patch.as_ref().unwrap().atlas_texture.clone();

    // The same surface column, points moved: the atlases are kept.
    let moved = with_points_moved(before.clone());
    assert_eq!(
        r.upload_patches(&device, &queue, RECON, &moved, &SILENT),
        Uploaded::Reused
    );
    assert_eq!(bundle(&r).patch.as_ref().unwrap().atlas_texture, atlas);

    // A new surface column over the same bitmaps: rebuilt.
    let resurfaced = with_patch_surface(moved, 4, &[Measured; 4], |_| vec![0; 16]);
    assert_eq!(
        r.upload_patches(&device, &queue, RECON, &resurfaced, &SILENT),
        Uploaded::Built(4)
    );
    assert_ne!(bundle(&r).patch.as_ref().unwrap().atlas_texture, atlas);
}

/// Squares draws every patch as its square and Patches marches the measured
/// ones: the style of the node reaches the shaders as `patch_surfaces`, and
/// both draw patches where Dots draws none.
#[test]
fn the_patches_style_alone_marches_the_measured_surfaces() {
    use crate::scene::PointStyle;
    let recon = with_patches(demo(2), 4, &[true; 2], None, None);
    let mut node = crate::scene::SceneNode::from_path(std::path::Path::new("/a.sfmr"), recon);
    for (style, as_patches, surfaces) in [
        (PointStyle::Dots, false, false),
        (PointStyle::Squares, true, false),
        (PointStyle::Patches, true, true),
    ] {
        node.point_style = style;
        let display = NodeDisplay::of(&node, None, 1.0);
        assert_eq!(display.points_as_patches, as_patches, "{style:?}");
        assert_eq!(display.patch_surfaces, surfaces, "{style:?}");
    }
}

// ── the patch atlas in the common colour space ─────────────────────────

mod patch_colour;
mod patch_view_direction;
