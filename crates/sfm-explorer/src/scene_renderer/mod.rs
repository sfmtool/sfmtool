// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! GPU scene renderer.
//!
//! Manages offscreen rendering of the 3D scene to a texture that is
//! displayed inside the egui UI. The scene geometry (points, frustums, image
//! quads, patch surfels) is drawn into color, linear depth, pick ID and
//! hardware depth targets; an Eye-Dome Lighting pass shades that onto the
//! output texture; and the target indicator, the track rays and the bench
//! figure are drawn over it. `specs/gui/architecture.md` § "Pass Order" lists
//! every pass in the order it is recorded, with what each reads and writes.
//!
//! ## Per-reconstruction resources
//!
//! Everything belonging to one loaded reconstruction lives in a
//! [`ReconResources`] bundle keyed by [`ReconId`]; the fields on
//! [`SceneRenderer`] itself are the shared singletons. Each scene pass loops
//! over the bundles, binding that node's bind group (which carries its
//! [`ReconUniforms`] slice: model matrix, point size, pick bases) before the
//! existing instanced draw. See `specs/gui/scene-graph.md`.

mod bench_track;
#[cfg(feature = "mcp")]
mod capture;
mod compass;
mod distorted_mesh;
mod gpu_types;
mod overlay_ribbons;
mod pick_region;
mod picking;
mod pipelines;
mod readback;
mod recon;
mod render;
mod sizing;
mod uniforms;
mod upload;

use std::collections::HashMap;

use nalgebra::Point3;
use sfmtool_core::progress::Progress;
use sfmtool_core::{progress_note, Se3Transform};

use crate::scene::{ImageRef, PointRef, ReconId};
use gpu_types::*;
use picking::PickTables;
use recon::ReconResources;
pub(crate) use upload::marched_codes;
use upload::{BgMeshKey, LoadedBgLevel};

// Re-export public constants so external modules can use `crate::scene_renderer::*`.
/// What the overlay pieces are drawn with that their instances do not hold,
/// which the 3D view sets each frame.
pub(crate) use bench_track::OverlayView;
#[cfg(test)]
pub(crate) use gpu_types::pack_rgba8;
/// One piece of an overlay figure, which a producer builds.
pub(crate) use gpu_types::OverlayInstance;
pub(crate) use gpu_types::{
    DEFAULT_FRUSTUM_SIZE_MULTIPLIER, DEFAULT_LENGTH_SCALE_MULTIPLIER,
    DEFAULT_TARGET_FOG_MULTIPLIER, DEFAULT_TARGET_SIZE_MULTIPLIER,
};
pub(crate) use pick_region::{points_in_capsule, PickRegion, PixelRect};
pub(crate) use picking::PickTarget;
pub(crate) use recon::NodeDisplay;
/// The viewport's marks on a node's points, which [`SceneRenderer::update_point_mask`] draws.
pub(crate) use upload::PointMarks;
/// What an upload did, which is what the frame's phase note beside it says.
pub(crate) use upload::Uploaded;

// ── SceneRenderer ───────────────────────────────────────────────────────

/// Manages GPU rendering of the 3D scene to an offscreen texture.
///
/// The final EDL-shaded texture is registered with egui for display as a
/// background image in the 3D viewport panel.
pub(crate) struct SceneRenderer {
    // ── Pass 1 render targets (recreated on resize) ──
    splat_color_view: Option<wgpu::TextureView>,
    linear_depth_view: Option<wgpu::TextureView>,
    hw_depth_view: Option<wgpu::TextureView>,
    pick_texture: Option<wgpu::Texture>,
    pick_texture_view: Option<wgpu::TextureView>,

    // ── Pass 2 render targets (recreated on resize) ──
    edl_output_view: Option<wgpu::TextureView>,
    /// The texture behind [`SceneRenderer::edl_output_view`], kept so it can be
    /// copied out of. A view can be rendered into and sampled; only the texture
    /// can be a `copy_texture_to_buffer` source, which is what `capture` needs.
    #[cfg(feature = "mcp")]
    edl_output_texture: Option<wgpu::Texture>,
    /// The measurements' layer: a texture of its own, the panel's size, that
    /// the measurements' pass clears and draws into every frame and egui
    /// paints over the scene texture (`measurement_layer_descriptor`).
    measurement_layer_view: Option<wgpu::TextureView>,
    /// The layer as egui paints it.
    measurement_texture_id: Option<egui::TextureId>,

    // ── egui integration ──
    egui_texture_id: Option<egui::TextureId>,
    current_size: (u32, u32),

    // ── Pass 1 pipeline resources (created once) ──
    point_pipeline: Option<wgpu::RenderPipeline>,
    /// The point pipeline's variant for the node a camera model proposal's
    /// preview is on, which reads its preview buffer.
    point_preview_pipeline: Option<wgpu::RenderPipeline>,
    quad_vertex_buffer: Option<wgpu::Buffer>,
    /// The point and patch passes' quad, twice over, with the draw each
    /// corner is of (`gpu_types::SPLAT_CORNERS`).
    splat_corner_buffer: Option<wgpu::Buffer>,
    point_uniform_buffer: Option<wgpu::Buffer>,
    point_bind_group_layout: Option<wgpu::BindGroupLayout>,

    // ── Pass 2 pipeline resources ──
    edl_pipeline: Option<wgpu::RenderPipeline>,
    edl_bind_group_layout: Option<wgpu::BindGroupLayout>,
    edl_uniform_buffer: Option<wgpu::Buffer>,
    edl_sampler: Option<wgpu::Sampler>,
    edl_bind_group: Option<wgpu::BindGroup>, // recreated on resize

    // ── Target indicator pipeline resources ──
    target_edge_pipeline: Option<wgpu::RenderPipeline>,
    target_edge_buffer: Option<wgpu::Buffer>,
    target_edge_count: u32,
    target_star_pipeline: Option<wgpu::RenderPipeline>,
    target_star_buffer: Option<wgpu::Buffer>,
    target_star_vertex_count: u32,
    target_uniform_buffer: Option<wgpu::Buffer>,
    target_bind_group_layout: Option<wgpu::BindGroupLayout>,
    target_bind_group: Option<wgpu::BindGroup>, // recreated on resize

    // ── The focused item (post-EDL, depth-aware) ──
    bench_track_edge_pipeline: Option<wgpu::RenderPipeline>,
    measurement_pipeline: Option<wgpu::RenderPipeline>,
    bench_track_disc_pipeline: Option<wgpu::RenderPipeline>,
    bench_track_disc_buffer: Option<wgpu::Buffer>,
    bench_track_disc_count: u32,
    bench_track_uniform_buffer: Option<wgpu::Buffer>,
    bench_track_bind_group_layout: Option<wgpu::BindGroupLayout>,
    bench_track_bind_group: Option<wgpu::BindGroup>, // recreated on resize
    /// The figure's own `4h`, kept from the upload so the frame's uniform write
    /// does not have to be handed the track again.
    bench_track_fog_distance: f32,
    /// The figure the figure's region of the store and the disc buffer were
    /// last written from, `None` when they hold nothing: the key an upload of
    /// the same figure again writes nothing on.
    bench_figure_written: Option<crate::viewer_3d::bench_track::Figure>,
    /// The instances of the figure's edges and of the drawn measurements'
    /// marks and lines, a region of one buffer each
    /// ([`SceneRenderer::upload_bench_track`],
    /// [`SceneRenderer::upload_measurements`]).
    overlay_ribbons: overlay_ribbons::OverlayRibbons,

    // ── Frustum rendering ──
    frustum_pipeline: Option<wgpu::RenderPipeline>,
    frustum_uniform_buffer: Option<wgpu::Buffer>,
    frustum_bind_group_layout: Option<wgpu::BindGroupLayout>,

    // ── Image quad rendering (pinhole: instanced, distorted: indexed) ──
    image_quad_pipeline: Option<wgpu::RenderPipeline>,
    image_quad_bind_group_layout: Option<wgpu::BindGroupLayout>,
    distorted_quad_pipeline: Option<wgpu::RenderPipeline>,
    image_quad_sampler: Option<wgpu::Sampler>,

    // ── Patch (surfel) rendering ──
    patch_pipeline: Option<wgpu::RenderPipeline>,
    /// The patch pipeline's variant for the node a camera model proposal's
    /// preview is on.
    patch_preview_pipeline: Option<wgpu::RenderPipeline>,
    /// The measured patch surfaces of a node in the Patches style, marched
    /// inside a box per patch, and the variant for the node a camera model
    /// proposal's preview is on.
    patch_surface_pipeline: Option<wgpu::RenderPipeline>,
    patch_surface_preview_pipeline: Option<wgpu::RenderPipeline>,
    /// The patch surface pipelines' slot 0, the boxes' vertices.
    box_corner_buffer: Option<wgpu::Buffer>,
    /// The hidden part of each highlighted surfel's outline, after the EDL
    /// pass, and its variant for the node a proposal's preview is on.
    patch_hidden_outline_pipeline: Option<wgpu::RenderPipeline>,
    patch_hidden_outline_preview_pipeline: Option<wgpu::RenderPipeline>,
    /// Whether a surfel the patch pass draws is outlined this frame, its point
    /// selected, hovered or called out: set by the frame's uniform write from
    /// [`SceneRenderer::has_outlined_surfel`], and what the hidden-outline pass
    /// is recorded on.
    outlined_surfel: bool,
    patch_bind_group_layout: Option<wgpu::BindGroupLayout>,

    // ── Background image (camera view mode) ──
    bg_image_distorted_pipeline: Option<wgpu::RenderPipeline>,
    bg_image_distorted_vertex_buffer: Option<wgpu::Buffer>,
    bg_image_distorted_index_buffer: Option<wgpu::Buffer>,
    bg_image_distorted_index_count: u32,
    bg_image_uniform_buffer: Option<wgpu::Buffer>,
    bg_image_bind_group_layout: Option<wgpu::BindGroupLayout>,
    bg_image_bind_group: Option<wgpu::BindGroup>,
    bg_image_sampler: Option<wgpu::Sampler>,
    /// The background texture: one pyramid level of one photograph.
    bg_image_texture: Option<wgpu::Texture>,
    /// Which image's photograph, at which level, is in `bg_image_texture`. The
    /// image is a ref rather than an index: keyed by index alone, a file
    /// replacement kept showing the old background for the same position in
    /// the new reconstruction.
    bg_image_loaded: Option<LoadedBgLevel>,
    /// What the background mesh in `bg_image_distorted_vertex_buffer` was
    /// built from: the image, its intrinsics, its camera-to-world rotation and
    /// the texture coordinates' scale for the level held. The photograph
    /// depends on the image alone, the mesh on all four, so a version that
    /// changes an image's intrinsics (its camera or its intrinsic adjustment)
    /// or its pose rebuilds the mesh and keeps the texture.
    bg_image_mesh_key: Option<BgMeshKey>,

    /// Whether the patch atlases are written in the common colour space: the
    /// HUD's *Colour Correction* box, mirrored here by the frame before its
    /// uploads (`AppState::patch_colour_correction`). Each atlas keeps what it
    /// was written through and is rewritten when that is not what this asks
    /// for ([`SceneRenderer::follow_patch_colour`]).
    pub(crate) patch_colour_correction: bool,

    // ── Per-reconstruction resources ──
    /// One bundle per loaded node. Uploads write into a bundle; a node leaving
    /// the scene drops one.
    recons: HashMap<ReconId, ReconResources>,
    /// The bundle keys in `ReconId` (= load) order, so draws and pick-base
    /// assignment are deterministic.
    recon_order: Vec<ReconId>,
    /// Sorted `(base, ReconId)` tables that decode a pick id back to a ref.
    pick_tables: PickTables,

    // ── GPU readback (5x5 region, shared by hover + click) ──
    /// The linear depth texture (kept for copy operations).
    linear_depth_texture: Option<wgpu::Texture>,
    /// Staging buffer for 5x5 depth region readback.
    depth_staging: Option<wgpu::Buffer>,
    /// Staging buffer for 5x5 pick ID region readback.
    pick_staging: Option<wgpu::Buffer>,
    /// The pixel a readback copy enqueued this frame and not yet read was
    /// centred on, or `None` with none enqueued.
    readback_pixel: Option<[u32; 2]>,
    /// Most recently read-back hover depth.
    hover_depth: Option<f32>,
    /// Most recently read-back hover pick, already decoded to a typed ref.
    hover_pick: Option<PickTarget>,

    // ── GPU readback (a requested rectangle of the pick buffer) ──
    /// Staging buffer for a region read, grown to the largest region asked
    /// for. See `pick_region.rs`.
    region_staging: Option<wgpu::Buffer>,
    /// The rectangle a region copy was enqueued for this frame, as requested
    /// and as cut to the texture, until it is read.
    region_pending: Option<(PixelRect, PixelRect)>,
}

impl SceneRenderer {
    pub(crate) fn new() -> Self {
        Self {
            splat_color_view: None,
            linear_depth_view: None,
            hw_depth_view: None,
            pick_texture: None,
            pick_texture_view: None,
            edl_output_view: None,
            #[cfg(feature = "mcp")]
            edl_output_texture: None,
            measurement_layer_view: None,
            measurement_texture_id: None,
            egui_texture_id: None,
            current_size: (0, 0),
            point_pipeline: None,
            point_preview_pipeline: None,
            quad_vertex_buffer: None,
            splat_corner_buffer: None,
            point_uniform_buffer: None,
            point_bind_group_layout: None,
            edl_pipeline: None,
            edl_bind_group_layout: None,
            edl_uniform_buffer: None,
            edl_sampler: None,
            edl_bind_group: None,
            target_edge_pipeline: None,
            target_edge_buffer: None,
            target_edge_count: 0,
            target_star_pipeline: None,
            target_star_buffer: None,
            target_star_vertex_count: 0,
            target_uniform_buffer: None,
            target_bind_group_layout: None,
            target_bind_group: None,
            bench_track_edge_pipeline: None,
            measurement_pipeline: None,
            bench_track_disc_pipeline: None,
            bench_track_disc_buffer: None,
            bench_track_disc_count: 0,
            bench_track_uniform_buffer: None,
            bench_track_bind_group_layout: None,
            bench_track_bind_group: None,
            bench_track_fog_distance: 0.0,
            bench_figure_written: None,
            overlay_ribbons: Default::default(),
            frustum_pipeline: None,
            frustum_uniform_buffer: None,
            frustum_bind_group_layout: None,
            image_quad_pipeline: None,
            image_quad_bind_group_layout: None,
            distorted_quad_pipeline: None,
            image_quad_sampler: None,
            patch_pipeline: None,
            patch_preview_pipeline: None,
            patch_surface_pipeline: None,
            patch_surface_preview_pipeline: None,
            box_corner_buffer: None,
            patch_hidden_outline_pipeline: None,
            patch_hidden_outline_preview_pipeline: None,
            outlined_surfel: false,
            patch_bind_group_layout: None,
            bg_image_distorted_pipeline: None,
            bg_image_distorted_vertex_buffer: None,
            bg_image_distorted_index_buffer: None,
            bg_image_distorted_index_count: 0,
            bg_image_uniform_buffer: None,
            bg_image_bind_group_layout: None,
            bg_image_bind_group: None,
            bg_image_sampler: None,
            bg_image_texture: None,
            bg_image_loaded: None,
            bg_image_mesh_key: None,
            patch_colour_correction: false,
            recons: HashMap::new(),
            recon_order: Vec::new(),
            pick_tables: PickTables::default(),
            linear_depth_texture: None,
            depth_staging: None,
            pick_staging: None,
            readback_pixel: None,
            hover_depth: None,
            hover_pick: None,
            region_staging: None,
            region_pending: None,
        }
    }

    /// Returns the egui texture ID for the rendered scene, if available.
    pub(crate) fn texture_id(&self) -> Option<egui::TextureId> {
        self.egui_texture_id
    }

    /// The egui texture ID of the measurements' layer, which the 3D view
    /// paints over the scene texture, if it has been created.
    pub(crate) fn measurement_texture_id(&self) -> Option<egui::TextureId> {
        self.measurement_texture_id
    }

    /// The `length_scale` the loaded reconstructions suggest: the smallest
    /// per-node seed (splat scale, capped by that node's inter-camera
    /// distance). `None` when nothing has been uploaded yet.
    ///
    /// One global value for the whole scene is a known compromise of the
    /// multi-reconstruction design — two nodes at wildly different scales share
    /// one frustum size until they are aligned.
    pub(crate) fn length_scale_seed(&self) -> Option<f32> {
        self.recons
            .values()
            .map(|r| r.length_scale_seed())
            .min_by(f32::total_cmp)
    }

    /// The largest auto point size across loaded nodes, for the one global
    /// consumer that cannot be per-recon: the EDL pass, which shades the whole
    /// frame in one fullscreen draw.
    fn max_auto_point_size(&self) -> f32 {
        self.recons
            .values()
            .map(|r| r.auto_point_size)
            .max_by(f32::total_cmp)
            .unwrap_or(FALLBACK_POINT_SIZE)
    }

    /// Bounding sphere (centre, radius) of the whole scene: the union of the
    /// *visible* nodes' bounds. Drives the adaptive clip planes.
    ///
    /// Hidden nodes drop out so switching a reference reconstruction off also
    /// stops it dragging the clip planes and the grid scale around.
    pub(crate) fn scene_bounds(&self) -> (Point3<f64>, f64) {
        self.visible_bounds()
            .unwrap_or_else(|| self.any_bounds().unwrap_or((Point3::origin(), 1.0)))
    }

    /// The union of the visible nodes' bounds, or `None` when nothing visible
    /// has uploaded its points yet. Each node contributes its bounds *through
    /// its transform*, so an aligned node frames where it is drawn.
    fn visible_bounds(&self) -> Option<(Point3<f64>, f64)> {
        self.recons
            .values()
            .filter(|r| r.display.visible)
            .filter_map(|r| r.world_bounds())
            .reduce(union_sphere)
    }

    /// The union over every loaded node, visible or not — the fallback that
    /// keeps the camera somewhere sensible when every node is hidden.
    fn any_bounds(&self) -> Option<(Point3<f64>, f64)> {
        self.recons
            .values()
            .filter_map(|r| r.world_bounds())
            .reduce(union_sphere)
    }

    /// The bundles one scene pass draws, in load order: the nodes that are
    /// visible at all, whose own group eye for that layer is on.
    ///
    /// A layer's effective visibility is the AND of three switches — the global
    /// HUD toggle (checked by the caller, since it gates the whole pass), the
    /// node's effective whole-node visibility (its master eye composed with the
    /// scene's solo, mirrored into `display.visible`), and the node's own group
    /// eye, which is what `layer` picks out. Shared by every pass in
    /// `render.rs`, and the same `display.visible` the bounds union reads.
    fn drawn(&self, layer: fn(&ReconResources) -> bool) -> impl Iterator<Item = &ReconResources> {
        self.recon_order
            .iter()
            .filter_map(|id| self.recons.get(id))
            .filter(move |b| b.display.visible && layer(b))
    }

    /// Mirror a node's Scene-panel display state onto its GPU bundle.
    ///
    /// A no-op for a node with no bundle yet: the bundle is created by its
    /// first upload and starts from [`NodeDisplay::default`], and the next
    /// frame's sync lands before it is ever drawn.
    pub(crate) fn set_node_display(&mut self, id: ReconId, display: NodeDisplay) {
        if let Some(bundle) = self.recons.get_mut(&id) {
            bundle.display = display;
        }
    }

    /// Mirror a node's similarity transform onto its GPU bundle.
    ///
    /// From here it reaches the shaders as the per-recon `model` matrix (and
    /// scales the node's splat size), the union scene bounds, and the
    /// `length_scale` seed. Same no-op-before-upload rule as
    /// [`SceneRenderer::set_node_display`].
    /// Returns whether the transform it stored differs from the one the bundle
    /// already held. That answer is the viewer's transform change detection:
    /// the derived world-space state (the global `length_scale`, the frustum
    /// geometry, the CPU-space track rays) is rebuilt exactly when a node's
    /// transform moved, compared rather than announced through a counter.
    pub(crate) fn set_node_transform(&mut self, id: ReconId, transform: Se3Transform) -> bool {
        let Some(bundle) = self.recons.get_mut(&id) else {
            return false;
        };
        let changed = !same_transform(&bundle.transform, &transform);
        bundle.transform = transform;
        changed
    }

    /// Decode a pick id read back from the GPU into the entity it addresses.
    pub(crate) fn decode_pick(&self, pick_id: u32) -> Option<PickTarget> {
        self.pick_tables.resolve(pick_id)
    }

    /// The global point index a ref maps to, for the shader's `u32` compare.
    fn global_point_index(&self, point: PointRef) -> Option<u32> {
        let bundle = self.recons.get(&point.recon)?;
        let local = point.point;
        // An edited index below the base's instance count names a base
        // instance and one at or above it names an addition; the two ranges are
        // contiguous, so the arithmetic is the same for both.
        let span = bundle.point_count.saturating_add(bundle.addition_count());
        (local < span).then(|| bundle.point_pick_base + local)
    }

    /// Whether a surfel the patch pass draws is outlined: the surfel of the
    /// selected or the hovered point, or of a point the viewport calls out, on
    /// a node that draws its surfels (`ReconResources::draws_surfels`, visible
    /// and not soloed out). The hidden-outline pass draws nothing otherwise, so
    /// it is left out of the frame rather than run over every surfel to
    /// collapse them all.
    ///
    /// It errs toward drawing: a surfel the shader then drops, a deleted
    /// point's or one the Track Table's filter hides, costs one pass that draws
    /// nothing.
    pub(super) fn has_outlined_surfel(
        &self,
        selected: Option<PointRef>,
        hovered: Option<PointRef>,
    ) -> bool {
        let carries_surfel = |bundle: &ReconResources, point: u32| {
            bundle
                .patch_atlases()
                .any(|patch| patch.slot_of_point.contains_key(&point))
        };
        let highlighted = [selected, hovered].into_iter().flatten().any(|p| {
            self.recons
                .get(&p.recon)
                .filter(|b| b.display.visible && b.draws_surfels())
                .is_some_and(|b| carries_surfel(b, p.point))
        });
        highlighted
            || self.drawn(ReconResources::draws_surfels).any(|b| {
                b.masked_highlighted
                    .iter()
                    .any(|&point| carries_surfel(b, point))
            })
    }

    /// [`Self::global_point_index`], for the upload tests, which assert on the
    /// pick space a node's instances occupy rather than on a rendered frame.
    #[cfg(test)]
    pub(crate) fn global_point_index_for_test(&self, point: PointRef) -> Option<u32> {
        self.global_point_index(point)
    }

    /// What the pick readback would resolve `pick_id` to, for the same tests.
    #[cfg(test)]
    pub(crate) fn resolve_pick_for_test(&self, pick_id: u32) -> Option<PointRef> {
        match self.pick_tables.resolve(pick_id | picking::PICK_TAG_POINT) {
            Some(PickTarget::Point(point)) => Some(point),
            _ => None,
        }
    }

    /// The global image index a ref maps to, for the shader's `u32` compare.
    fn global_image_index(&self, image: ImageRef) -> Option<u32> {
        let bundle = self.recons.get(&image.recon)?;
        let local = image.image;
        (local < bundle.frustum_image_count).then(|| bundle.image_pick_base + local)
    }

    /// Ensure a bundle exists for `id`, creating an empty one if not.
    ///
    /// Also creates the pipelines, since a bundle's point bind group needs the
    /// point pipeline's layout and uniform buffer. Returns nothing on purpose:
    /// callers reach for the bundle with a direct `self.recons` field borrow so
    /// they can hold the shared layouts and samplers at the same time.
    fn ensure_recon(&mut self, device: &wgpu::Device, id: ReconId, progress: &Progress<'_>) {
        self.ensure_pipelines(device, progress);
        if !self.recons.contains_key(&id) {
            let bundle = ReconResources::new(
                device,
                self.point_bind_group_layout.as_ref().unwrap(),
                self.point_uniform_buffer.as_ref().unwrap(),
            );
            self.recons.insert(id, bundle);
            self.assign_pick_bases();
        }
    }

    /// Drop the bundles of every node that has left the scene.
    ///
    /// The single release path: closing one node and replacing the whole scene
    /// are the same operation seen from the renderer, and both have to reassign
    /// pick bases afterwards.
    pub(crate) fn retain_nodes(&mut self, alive: impl Fn(ReconId) -> bool) {
        let before = self.recons.len();
        self.recons.retain(|id, _| alive(*id));
        if self.recons.len() != before {
            self.assign_pick_bases();
        }
    }

    /// (Re)assign every node's contiguous slice of the two global pick index
    /// spaces, and rebuild the decode tables.
    ///
    /// Called whenever a node is added or removed, or its entity counts change.
    /// The bases live in each bundle and travel to the GPU in that node's
    /// uniform block, which `update_uniforms` rewrites every frame — so a
    /// reassignment costs nothing beyond this walk: **no instance buffer is
    /// ever rewritten for a base change.**
    fn assign_pick_bases(&mut self) {
        self.recon_order = {
            let mut ids: Vec<ReconId> = self.recons.keys().copied().collect();
            ids.sort_unstable();
            ids
        };

        self.pick_tables.clear();
        let (mut point_base, mut image_base) = (0u32, 0u32);
        for id in &self.recon_order {
            let bundle = self.recons.get_mut(id).expect("id came from the map");
            bundle.point_pick_base = point_base;
            bundle.image_pick_base = image_base;
            // The range covers the base's instances *and* the overlay's
            // additions, laid out in that order, which is what makes an
            // addition's global id `point_pick_base + edited index` exactly as a
            // base point's is.
            let point_span = bundle.point_count.saturating_add(bundle.addition_count());
            self.pick_tables.push(
                *id,
                point_base,
                point_span,
                image_base,
                bundle.frustum_image_count,
            );
            point_base = point_base.saturating_add(point_span);
            image_base = image_base.saturating_add(bundle.frustum_image_count);
        }

        if point_base > picking::PICK_INDEX_CAPACITY || image_base > picking::PICK_INDEX_CAPACITY {
            log::warn!(
                "loaded reconstructions exceed the {} entity pick capacity \
                 ({point_base} points, {image_base} images); picking will be wrong \
                 for the overflowing nodes",
                picking::PICK_INDEX_CAPACITY,
            );
        }
    }

    /// Ensure all render pipelines exist. Called once on first use.
    ///
    /// Once per session, and on whichever call gets there first, which is why
    /// it reports: compiling every shader in the viewer is not the cost of the
    /// upload that happened to trigger it, and a stage saying so is the
    /// difference between a slow row explained and a slow row blamed.
    fn ensure_pipelines(&mut self, device: &wgpu::Device, progress: &Progress<'_>) {
        if self.point_pipeline.is_some() {
            return;
        }
        let mut _phase = progress.detail_phase("pipelines");
        progress_note!(_phase, "compiled once per session");

        // ── Pass 1: Point splat pipeline ──
        let pt = pipelines::points::create(device);
        self.point_pipeline = Some(pt.pipeline);
        self.point_preview_pipeline = Some(pt.preview_pipeline);
        self.quad_vertex_buffer = Some(pt.quad_vertex_buffer);
        self.splat_corner_buffer = Some(pt.splat_corner_buffer);
        self.point_uniform_buffer = Some(pt.uniform_buffer);
        self.point_bind_group_layout = Some(pt.bind_group_layout);

        // ── Pass 2: EDL post-process pipeline ──
        let edl = pipelines::edl::create(device);
        self.edl_pipeline = Some(edl.pipeline);
        self.edl_bind_group_layout = Some(edl.bind_group_layout);
        self.edl_uniform_buffer = Some(edl.uniform_buffer);
        self.edl_sampler = Some(edl.sampler);

        // ── Target indicator pipeline ──
        let tgt = pipelines::target::create(device);
        self.target_edge_pipeline = Some(tgt.edge_pipeline);
        self.target_edge_buffer = Some(tgt.edge_buffer);
        self.target_edge_count = tgt.edge_count;
        self.target_star_pipeline = Some(tgt.star_pipeline);
        self.target_star_buffer = Some(tgt.star_buffer);
        self.target_star_vertex_count = tgt.star_vertex_count;
        self.target_uniform_buffer = Some(tgt.uniform_buffer);
        self.target_bind_group_layout = Some(tgt.bind_group_layout);

        // ── Bench track pipelines (post-EDL, depth-aware) ──
        let bt = pipelines::bench_track::create(device);
        self.bench_track_edge_pipeline = Some(bt.edge_pipeline);
        self.measurement_pipeline = Some(bt.measurement_pipeline);
        self.bench_track_disc_pipeline = Some(bt.disc_pipeline);
        self.bench_track_uniform_buffer = Some(bt.uniform_buffer);
        self.bench_track_bind_group_layout = Some(bt.bind_group_layout);

        // ── Frustum wireframe pipeline ──
        let fr = pipelines::frustum::create(device);
        self.frustum_pipeline = Some(fr.pipeline);
        self.frustum_uniform_buffer = Some(fr.uniform_buffer);
        self.frustum_bind_group_layout = Some(fr.bind_group_layout);

        // ── Image quad pipeline ──
        let iq = pipelines::image_quad::create(device);
        self.image_quad_pipeline = Some(iq.pipeline);
        self.image_quad_bind_group_layout = Some(iq.bind_group_layout);

        // ── Patch surfel pipeline ──
        let pa = pipelines::patch::create(device);
        self.patch_pipeline = Some(pa.pipeline);
        self.patch_preview_pipeline = Some(pa.preview_pipeline);
        self.patch_surface_pipeline = Some(pa.surface_pipeline);
        self.patch_surface_preview_pipeline = Some(pa.surface_preview_pipeline);
        self.box_corner_buffer = Some(pa.box_corner_buffer);
        self.patch_hidden_outline_pipeline = Some(pa.hidden_outline_pipeline);
        self.patch_hidden_outline_preview_pipeline = Some(pa.hidden_outline_preview_pipeline);
        self.patch_bind_group_layout = Some(pa.bind_group_layout);

        // The thumbnail sampler is shared: every node's thumbnail atlas is
        // sampled the same way, so only the textures are per-recon. The patch
        // atlas has none; its shader loads the texels it blends.
        self.image_quad_sampler = Some(device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("thumbnail sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        }));

        // ── Distorted image quad pipeline ──
        self.distorted_quad_pipeline = Some(pipelines::distorted_quad::create(
            device,
            self.image_quad_bind_group_layout.as_ref().unwrap(),
        ));

        // ── Background image pipeline (camera view mode) ──
        let bg = pipelines::bg_image::create(device);
        self.bg_image_bind_group_layout = Some(bg.bind_group_layout);
        self.bg_image_uniform_buffer = Some(bg.uniform_buffer);
        self.bg_image_sampler = Some(bg.sampler);
        self.bg_image_distorted_pipeline = Some(pipelines::bg_distorted::create(
            device,
            self.bg_image_bind_group_layout.as_ref().unwrap(),
        ));
    }
}

/// Whether two similarity transforms are the same one.
///
/// Compared exactly rather than with a tolerance, for the same reason
/// [`crate::scene::SceneNode::has_transform`] is: the only two ways a node's
/// transform is set are `Align to…`, which never lands on a bit-identical
/// repeat by accident, and `Reset Transform`, which assigns the identity
/// itself.
fn same_transform(a: &Se3Transform, b: &Se3Transform) -> bool {
    a.scale == b.scale && a.translation == b.translation && a.rotation == b.rotation
}

/// The smallest sphere containing both inputs.
fn union_sphere(a: (Point3<f64>, f64), b: (Point3<f64>, f64)) -> (Point3<f64>, f64) {
    let offset = b.0 - a.0;
    let distance = offset.norm();
    if distance + b.1 <= a.1 {
        return a; // b is inside a
    }
    if distance + a.1 <= b.1 {
        return b; // a is inside b
    }
    // Neither contains the other, so `distance > 0` and the new centre sits on
    // the segment joining them.
    let radius = (distance + a.1 + b.1) / 2.0;
    let t = (radius - a.1) / distance;
    (a.0 + offset * t, radius)
}

impl Default for SceneRenderer {
    fn default() -> Self {
        Self::new()
    }
}
