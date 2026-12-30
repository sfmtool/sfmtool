// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Patch surfel instance buffer + bitmap atlas upload.

use std::borrow::Cow;
use std::sync::Arc;

use super::super::gpu_types::{PatchInstance, PatchUniforms};
use super::super::recon::PatchResources;
use super::super::SceneRenderer;
use super::atlas::{write_band, Band};
use super::patch_colour::PatchColouring;
use super::patch_view_direction::{instance_terms, InstanceTerm};
use super::Uploaded;
use crate::scene::ReconId;
use sfmtool_core::progress::Progress;
use sfmtool_core::{progress_note, SfmrReconstruction};
use wgpu::util::DeviceExt;

impl SceneRenderer {
    /// Upload embedded patch surfels into a GPU instance buffer + texture atlas.
    ///
    /// Walks the per-point patch frame arrays, skipping points without a patch
    /// (all-zero `u` row), and packs each point's `(R, R, 4)` RGBA bitmap into a
    /// 2D texture array atlas with page-grid packing (mirroring the thumbnail
    /// atlas), so the patch count can exceed the GPU array-layer limit.
    ///
    /// v1 renders textured patches only: a reconstruction that carries patch
    /// frames but no bitmaps uploads nothing (flat-shaded fallback is deferred).
    ///
    /// [`Uploaded::Reused`] when the atlas survived and only the instances were
    /// rewritten, which is the expensive half kept and what the frame's phase
    /// note says as `reused`; otherwise the tiles it packed.
    ///
    /// Either way it ends by marking, in the base's point buffer, the points
    /// the atlas holds a surfel for (`MASK_HAS_SURFEL`), which the point upload
    /// before it could not know.
    ///
    /// `progress` is the frame's `patch atlas` phase, and the stages under it
    /// are [`Progress::detail_phase`]s. This is the upload that costs the most
    /// on a node carrying embedded patches, and the one row cannot say whether
    /// that went on finding the patches, allocating the atlas, or filling it a
    /// tile at a time, which are three answers with three different remedies.
    pub(crate) fn upload_patches(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: ReconId,
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Uploaded {
        // The bind group below needs the patch pipeline's layout and the
        // node's bundle, neither of which may exist yet.
        self.ensure_recon(device, id, progress);
        // The atlas is the expensive half of this upload by a wide margin: one
        // texture allocation and one `write_texture` per patch, which is tens of
        // thousands of them on a real embedded-patches node. The instances are a
        // single buffer write. A bulk edit moves poses, positions and patch
        // frames and does not touch a single texel, so when the tiles and the
        // packing are the same the atlas is kept and only the instances are
        // rewritten -- which is what makes stepping through a node's history
        // cost the edit rather than the node.
        {
            let _phase = progress.detail_phase("repack");
            if self.repack_patches(device, id, recon) {
                // The same tiles in the same slots, but the colour model, or
                // which photograph and keypoint a tile is corrected through,
                // may have moved with the base.
                self.recolour_patches(queue, id, recon, &recon.point_set, AtlasOf::Base);
                self.mark_points_with_surfels(queue, id);
                return Uploaded::Reused;
            }
        }
        // Reset so reloading a reconstruction without patches clears the old ones.
        self.recons.get_mut(&id).expect("just ensured").patch = None;
        // A new base carries no overlay, so every patch of it starts alive; the
        // point upload that preceded this cleared the mask the frame compares
        // against, so the version's own deleted set is written over the top on
        // this very frame.
        let patch = self.build_patch_resources(
            device,
            queue,
            id,
            recon,
            &recon.point_set,
            0,
            &std::collections::HashSet::new(),
            super::overlay::PointMarks::none(),
            progress,
        );
        let packed = patch.as_ref().map_or(0, |patch| patch.count as usize);
        self.recons.get_mut(&id).expect("just ensured").patch = patch;
        self.mark_points_with_surfels(queue, id);
        Uploaded::Built(packed)
    }

    /// Rewrite the base's patch instances over the atlas the node already holds,
    /// when that atlas is still the right one. `false` when it is not, and the
    /// caller must rebuild.
    ///
    /// Reusable means the tiles are the same pixels and heights (the bitmap
    /// and patch surface columns, by pointer) and the same points pack into
    /// the same slots -- both of which
    /// hold across every edit the viewer has, and neither of which is assumed:
    /// a `false` here is a correct full rebuild, not a failure.
    fn repack_patches(
        &mut self,
        device: &wgpu::Device,
        id: ReconId,
        recon: &SfmrReconstruction,
    ) -> bool {
        let point_set = &recon.point_set;
        let Some(bundle) = self.recons.get_mut(&id) else {
            return false;
        };
        let Some(patch) = bundle.patch.as_mut() else {
            return false;
        };
        let (Some(u_halfvecs), Some(v_halfvecs)) = (
            &point_set.patch_u_halfvec_xyz,
            &point_set.patch_v_halfvec_xyz,
        ) else {
            return false;
        };
        let Some(bitmaps) = point_set.patch_bitmaps_y_x_rgba.as_ref() else {
            return false;
        };
        if !Arc::ptr_eq(bitmaps, &patch.uploaded_bitmaps) {
            return false;
        }
        // The height atlas is the other half of the tiles: the same patch
        // surface column, by pointer, or none on either side.
        let same_surface = match (&point_set.patch_surface, &patch.uploaded_surface) {
            (Some(now), Some(then)) => Arc::ptr_eq(now, then),
            (None, None) => true,
            _ => false,
        };
        if !same_surface {
            return false;
        }
        let packed = packed_points(point_set, u_halfvecs, v_halfvecs, bitmaps);
        // The slot a tile sits in is its position in this list, so an atlas
        // built from a different list addresses different tiles.
        if packed != patch.packed_points {
            return false;
        }

        let terms = instance_terms(recon, point_set, &packed);
        let instances: Vec<PatchInstance> = packed
            .iter()
            .enumerate()
            .map(|(slot, &point)| {
                let surface = marched_surface(point_set, point as usize, bitmaps);
                patch_instance(
                    point_set,
                    (u_halfvecs, v_halfvecs),
                    point,
                    slot as u32,
                    point,
                    surface.as_ref(),
                    terms[slot],
                )
            })
            .collect();
        #[cfg(test)]
        {
            patch.built_instances = instances.clone();
        }
        patch.instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("patch instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });
        // A new base carries no overlay, so every patch starts alive; the frame's
        // mask write puts the version's deleted set back over the top.
        let alive = vec![1u32; instances.len().max(1)];
        patch.alive_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("patch liveness"),
            contents: bytemuck::cast_slice(&alive),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        true
    }

    /// The surfel instances and bitmap atlas for one point set, with each
    /// instance's `point_index` offset by `index_offset`.
    ///
    /// Shared by the base's upload and the overlay's additions, which differ
    /// only in which point set they read and where its indexes start. The
    /// additions get their own `PatchResources`, and so their own atlas: the
    /// base's atlas is what a run of point edits shares, and appending to it
    /// would mean rebuilding it.
    ///
    /// The additions pass [`Progress::none`]: their atlas holds the handful of
    /// points one edit added, and a breakdown of a fraction of a millisecond is
    /// noise under an entry whose subject is the edit.
    ///
    /// `deleted` and `marks` are the sets the liveness buffer is built
    /// from, in the index space the instances carry -- base indexes for the
    /// base, edited indexes for the additions. They are parameters rather than
    /// an assumption because the two callers answer them differently: a new
    /// base arrives with an empty overlay and every patch of it starts alive,
    /// while the additions are rebuilt *under* a standing overlay that may
    /// already have deleted one of them.
    ///
    /// `recon` is the reconstruction whose images the point set's
    /// observations name, the node's base for either caller, whose colour
    /// model the tiles are written through while
    /// [`SceneRenderer::patch_colour_correction`] is set
    /// ([`super::patch_colour`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_patch_resources(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: ReconId,
        recon: &SfmrReconstruction,
        point_set: &sfmtool_core::PointSet,
        index_offset: u32,
        deleted: &std::collections::HashSet<u32>,
        marks: super::overlay::PointMarks<'_>,
        progress: &Progress<'_>,
    ) -> Option<PatchResources> {
        let (Some(u_halfvecs), Some(v_halfvecs)) = (
            &point_set.patch_u_halfvec_xyz,
            &point_set.patch_v_halfvec_xyz,
        ) else {
            return None;
        };
        let bitmaps = point_set.patch_bitmaps_y_x_rgba.as_ref()?;
        // Tiles must be square and fit the GPU's 2D texture limit; on-disk files
        // are shape-verified, but an in-memory recon (e.g. built in Python) may
        // not be, so guard rather than trip a wgpu validation error.
        let resolution = bitmaps.shape()[1] as u32;
        let tile_cols = bitmaps.shape()[2] as u32;
        if resolution == 0 {
            return None;
        }
        if tile_cols != resolution {
            log::warn!("patch bitmaps are non-square ({resolution}×{tile_cols}); skipping patches");
            return None;
        }
        let max_texture_dim = device.limits().max_texture_dimension_2d;
        let max_array_layers = device.limits().max_texture_array_layers;
        if resolution > max_texture_dim {
            log::warn!(
                "patch bitmap resolution {resolution} exceeds the GPU texture limit \
                 {max_texture_dim}; skipping patches",
            );
            return None;
        }

        let point_indices = {
            let mut phase = progress.detail_phase("scan");
            let found = packed_points(point_set, u_halfvecs, v_halfvecs, bitmaps);
            progress_note!(
                phase,
                "{} of {} points",
                found.len(),
                point_set.points.len()
            );
            found
        };
        let patch_count = point_indices.len() as u32;
        if patch_count == 0 {
            return None;
        }

        // Atlas grid dimensions: each layer ("page") holds a cols×rows grid of
        // patch tiles, respecting GPU texture size limits.
        let max_cells_per_axis = (max_texture_dim / resolution).max(1);
        let cols = ((patch_count as f32).sqrt().ceil() as u32).clamp(1, max_cells_per_axis);
        let rows_per_page = max_cells_per_axis;
        let patches_per_page = cols * rows_per_page;
        let num_pages = patch_count.div_ceil(patches_per_page).min(max_array_layers);
        let max_patches = patches_per_page * num_pages;
        let patch_count_clamped = patch_count.min(max_patches);
        if patch_count_clamped < patch_count {
            log::warn!(
                "GPU limits can only fit {patch_count_clamped} of {patch_count} patches \
                 in {num_pages} atlas pages; extra patches will not be displayed",
            );
        }
        // Shrink the last page's row count so the texture isn't larger than needed
        let total_rows = patch_count_clamped.div_ceil(cols);
        let actual_rows_per_page = total_rows.min(rows_per_page);
        let atlas_width = cols * resolution;
        let atlas_height = actual_rows_per_page * resolution;

        let atlas_phase = progress.detail_phase("atlas");
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("patch atlas"),
            size: wgpu::Extent3d {
                width: atlas_width,
                height: atlas_height,
                depth_or_array_layers: num_pages,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        drop(atlas_phase);

        let mut tiles_phase = progress.detail_phase("tiles");
        let packed = &point_indices[..patch_count_clamped as usize];
        let colouring = super::patch_colour::wanted_model(recon, self.patch_colour_correction)
            .map(|model| PatchColouring::new(model, recon, point_set, packed));
        #[cfg_attr(not(test), allow(unused_variables))]
        let written = write_colour_tiles(
            queue,
            &texture,
            ColourGrid {
                resolution,
                cols,
                patches_per_page,
            },
            bitmaps,
            packed,
            colouring.as_ref(),
        );
        let coloured_through = colouring.as_ref().map(PatchColouring::coloured_through);
        progress_note!(
            tiles_phase,
            "{patch_count_clamped} at {resolution}×{resolution} px in {} bands",
            patch_count_clamped.div_ceil(cols),
        );
        drop(tiles_phase);

        // The height atlas: the same grid as the colour atlas, one height code
        // per texel, holding the rows the march reads for each measured
        // patch and zeros for every other cell, which nothing reads.
        let mut heights_phase = progress.detail_phase("heights");
        let surfaces: Vec<Option<MarchedSurface>> = point_indices
            .iter()
            .take(patch_count_clamped as usize)
            .map(|&point| marched_surface(point_set, point as usize, bitmaps))
            .collect();
        let height_texture = height_atlas(
            device,
            queue,
            &surfaces,
            AtlasGrid {
                resolution,
                cols,
                patches_per_page,
                width: atlas_width,
                height: atlas_height,
                pages: num_pages,
            },
        );
        progress_note!(
            heights_phase,
            "{} marched",
            surfaces.iter().filter(|s| s.is_some()).count()
        );
        drop(heights_phase);

        let instances_phase = progress.detail_phase("instances");
        let terms = instance_terms(recon, point_set, packed);
        let instances: Vec<PatchInstance> = point_indices
            .iter()
            .enumerate()
            .take(patch_count_clamped as usize)
            .map(|(slot, &point)| {
                patch_instance(
                    point_set,
                    (u_halfvecs, v_halfvecs),
                    point,
                    slot as u32,
                    index_offset + point,
                    surfaces[slot].as_ref(),
                    terms[slot],
                )
            })
            .collect();
        drop(instances_phase);

        let buffers_phase = progress.detail_phase("buffers");
        let instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("patch instances"),
            contents: bytemuck::cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // The compaction above is what makes this map necessary: a patch's slot
        // is not its point index, so clearing a deleted point's surfel needs
        // the slot it was packed into.
        let slot_of_point: std::collections::HashMap<u32, u32> = instances
            .iter()
            .enumerate()
            .map(|(slot, instance)| (instance.point_index, slot as u32))
            .collect();
        let alive = patch_liveness(&instances, deleted, marks);
        let alive_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("patch liveness"),
            contents: bytemuck::cast_slice(&alive),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });

        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let height_view = height_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        // Per-recon uniform buffer: `PatchUniforms` carries this atlas's grid.
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("patch uniforms"),
            size: std::mem::size_of::<PatchUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let layout = self.patch_bind_group_layout.as_ref()?;
        let bundle = self
            .recons
            .get_mut(&id)
            .expect("the caller ensured the bundle");
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("patch bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&height_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bundle.uniform_buffer.as_entire_binding(),
                },
            ],
        });
        drop(buffers_phase);

        let resources = PatchResources {
            instance_buffer,
            alive_buffer,
            slot_of_point,
            uploaded_bitmaps: Arc::clone(bitmaps),
            uploaded_surface: point_set.patch_surface.clone(),
            // The clamped list, so a node whose patches did not all fit is
            // compared against what the atlas actually holds.
            packed_points: point_indices
                .into_iter()
                .take(patch_count_clamped as usize)
                .collect(),
            atlas_texture: texture,
            height_texture,
            uniform_buffer,
            bind_group,
            count: patch_count_clamped,
            atlas_cols: cols,
            atlas_rows: actual_rows_per_page,
            patches_per_page,
            coloured_through,
            #[cfg(test)]
            built_instances: instances,
            #[cfg(test)]
            built_liveness: alive,
            #[cfg(test)]
            written_tiles: written.tiles,
        };

        let atlas_bytes = atlas_width as u64 * atlas_height as u64 * 4 * num_pages as u64;
        log::info!(
            "Uploaded {} patches ({}×{} px) as {}×{} × {} page(s) atlas ({:.1} MiB)",
            patch_count_clamped,
            resolution,
            resolution,
            atlas_width,
            atlas_height,
            num_pages,
            atlas_bytes as f64 / (1024.0 * 1024.0),
        );
        Some(resources)
    }

    /// Rewrite `id`'s patch atlases where they were not written through the
    /// colour model the HUD's *Colour Correction* box asks for: the base's
    /// and the additions', each compared on its own
    /// ([`super::patch_colour::model_is_current`]).
    ///
    /// Called by the frame on every node after its uploads and before
    /// anything is drawn, so a tick of the box, a calibration, a drop of the
    /// model, an undo or a redo is drawn on the frame it lands, with no frame
    /// of the old colours. A new base or addition set has been written
    /// through the current model by its own upload already, so this compares
    /// one model with another and writes nothing. The comparison is of the
    /// model's values, one record per image and one curve and one response
    /// per camera, as Track View's mapped tiles keep theirs.
    ///
    /// [`Uploaded::Built`] with the tiles written, or [`Uploaded::Reused`]
    /// where both atlases were current.
    pub(crate) fn follow_patch_colour(
        &mut self,
        queue: &wgpu::Queue,
        id: ReconId,
        edited: &sfmtool_core::EditedReconstruction,
        progress: &Progress<'_>,
    ) -> Uploaded {
        let recon: &SfmrReconstruction = &edited.base;
        let wanted = super::patch_colour::wanted_model(recon, self.patch_colour_correction);
        let Some(bundle) = self.recons.get(&id) else {
            return Uploaded::Reused;
        };
        let stale = |patch: Option<&PatchResources>| {
            patch.is_some_and(|patch| {
                !super::patch_colour::model_is_current(patch.coloured_through.as_ref(), wanted)
            })
        };
        let base_stale = stale(bundle.patch.as_ref());
        let additions_stale = stale(
            bundle
                .additions
                .as_ref()
                .and_then(|additions| additions.patch.as_ref()),
        );
        if !base_stale && !additions_stale {
            return Uploaded::Reused;
        }
        let _phase = progress.detail_phase("recolour");
        let mut written = 0;
        if base_stale {
            written += self.recolour_patches(queue, id, recon, &recon.point_set, AtlasOf::Base);
        }
        if additions_stale {
            written += self.recolour_patches(queue, id, recon, &edited.added, AtlasOf::Additions);
        }
        Uploaded::Built(written)
    }

    /// Write `id`'s `which` atlas again in place, from `point_set`'s stored
    /// bitmaps, through the colour model the box asks for, unless it already
    /// holds exactly that: the same model and the same source for every
    /// slot. Its texture, grid, instances and liveness are kept, since the
    /// same points sit in the same slots. The tiles written, `0` where none.
    fn recolour_patches(
        &mut self,
        queue: &wgpu::Queue,
        id: ReconId,
        recon: &SfmrReconstruction,
        point_set: &sfmtool_core::PointSet,
        which: AtlasOf,
    ) -> usize {
        let wanted = super::patch_colour::wanted_model(recon, self.patch_colour_correction);
        let Some(bundle) = self.recons.get_mut(&id) else {
            return 0;
        };
        let patch = match which {
            AtlasOf::Base => bundle.patch.as_mut(),
            AtlasOf::Additions => bundle
                .additions
                .as_mut()
                .and_then(|additions| additions.patch.as_mut()),
        };
        let Some(patch) = patch else {
            return 0;
        };
        let bitmaps = Arc::clone(&patch.uploaded_bitmaps);
        let colouring =
            wanted.map(|model| PatchColouring::new(model, recon, point_set, &patch.packed_points));
        let current = match &colouring {
            Some(colouring) => colouring.is_written(patch.coloured_through.as_ref()),
            None => patch.coloured_through.is_none(),
        };
        if current {
            return 0;
        }
        #[cfg_attr(not(test), allow(unused_variables))]
        let written = write_colour_tiles(
            queue,
            &patch.atlas_texture,
            ColourGrid {
                resolution: bitmaps.shape()[1] as u32,
                cols: patch.atlas_cols,
                patches_per_page: patch.patches_per_page,
            },
            &bitmaps,
            &patch.packed_points,
            colouring.as_ref(),
        );
        patch.coloured_through = colouring.as_ref().map(PatchColouring::coloured_through);
        #[cfg(test)]
        {
            patch.written_tiles = written.tiles;
        }
        patch.packed_points.len()
    }
}

/// Which of a node's two patch atlases: the base's, or the overlay's
/// additions'.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AtlasOf {
    Base,
    Additions,
}

/// The colour atlas's grid as the tile writer reads it.
#[derive(Debug, Clone, Copy)]
struct ColourGrid {
    resolution: u32,
    cols: u32,
    patches_per_page: u32,
}

/// The tiles one write of an atlas placed, slot by slot, as the bytes that
/// went to the GPU: what a headless test cannot read back from the texture.
/// Empty outside tests.
#[derive(Debug, Default)]
struct WrittenTiles {
    #[cfg(test)]
    tiles: Vec<Vec<u8>>,
}

/// Fill the colour atlas `texture`, laid out on `grid`, with the tiles of
/// the points in `packed`, slot by slot: each point's bitmap row of
/// `bitmaps`, through `colouring` where there is one
/// ([`PatchColouring::tile`]) and as stored where there is none.
///
/// One row of cells at a time, each row uploaded in a single call. The
/// bitmaps are tile-major and the atlas is grid-major, so somebody has to
/// scatter one into the other: a `write_texture` per tile asks the driver
/// to, and pays a call per tile, which on tens of thousands of patches is
/// the upload. See [`super::atlas`]. The tiles of one row are corrected in
/// parallel before they are placed.
fn write_colour_tiles(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    grid: ColourGrid,
    bitmaps: &ndarray::Array4<u8>,
    packed: &[u32],
    colouring: Option<&PatchColouring<'_>>,
) -> WrittenTiles {
    #[cfg_attr(not(test), allow(unused_mut))]
    let mut written = WrittenTiles::default();
    let mut band = Band::new(texture.width(), grid.resolution);
    let cols = grid.cols as usize;
    for (row, slots) in packed.chunks(cols).enumerate() {
        let first = row * cols;
        let stored: Vec<(usize, &[u8])> = slots
            .iter()
            .enumerate()
            .map(|(k, &point)| {
                let tile = bitmaps.index_axis(ndarray::Axis(0), point as usize);
                (first + k, tile.to_slice().expect("a contiguous tile"))
            })
            .collect();
        let tiles: Vec<Cow<'_, [u8]>> = match colouring {
            Some(colouring) => colouring.tiles(&stored),
            None => stored
                .iter()
                .map(|&(_, tile)| Cow::Borrowed(tile))
                .collect(),
        };
        for (col, tile) in tiles.iter().enumerate() {
            band.place_rgba(col as u32, tile);
        }
        band.blank_from(tiles.len() as u32);
        // A page holds whole rows of cells, so a page boundary is always a
        // band boundary too.
        let idx_in_page = first as u32 % grid.patches_per_page;
        write_band(
            queue,
            texture,
            &band,
            first as u32 / grid.patches_per_page,
            idx_in_page / grid.cols,
            grid.resolution,
        );
        #[cfg(test)]
        written
            .tiles
            .extend(tiles.into_iter().map(|tile| tile.into_owned()));
    }
    written
}

/// The liveness buffer one atlas starts from: `MASK_DELETED` for a slot whose
/// point the version has deleted, the word of the viewport's mark for a marked
/// one, `MASK_ALIVE` for the rest.
///
/// **A rebuilt atlas cannot rely on the frame's mask write to put the deleted
/// set back over the top of it.** That write is a *difference*: it walks the
/// indexes that entered or left the set since the last frame, and a rebuild
/// triggered by something else -- an addition set that grew because an edit
/// created a point, which moves no index into the set -- leaves it with nothing
/// to say. A buffer built all-alive then keeps a deleted point's surfel on
/// screen until something unrelated moves the set, and that surfel answers no
/// pick, because the click path drops a ref the version has deleted. So the
/// liveness is a function of the set here rather than a correction applied
/// afterwards.
///
/// The base's caller passes an empty set, which is not an exception to that: a
/// new base arrives with an empty overlay, and the point upload that precedes
/// it clears the mask the frame compares against.
pub(super) fn patch_liveness(
    instances: &[PatchInstance],
    deleted: &std::collections::HashSet<u32>,
    marks: super::overlay::PointMarks<'_>,
) -> Vec<u32> {
    if instances.is_empty() {
        // At least one entry, so an empty atlas still has a bindable buffer.
        return vec![super::overlay::MASK_ALIVE];
    }
    instances
        .iter()
        .map(|instance| super::overlay::mask_word(instance.point_index, deleted, marks))
        .collect()
}

/// The points that carry a patch, ascending: a point with no patch is an
/// all-zero `u` row (`sfmtool_core::reconstruction::patch_frame_is_stored`) or
/// an all-zero bitmap row
/// (`sfmtool_core::reconstruction::patch_bitmap_is_stored`), and packing the
/// latter would draw a black square where the point's dot belongs.
///
/// The atlas and the instance buffer are both compacted over this list, so a
/// patch's slot is its position here and not its point index. The scan is
/// bounded by every parallel array's length, so a short frame or bitmap array
/// cannot index out of range.
///
/// Shared by the build and the repack because it *is* the packing: the repack is
/// only sound if it produces the same list the atlas was written from, and two
/// copies of this filter could drift apart without either one looking wrong.
fn packed_points(
    point_set: &sfmtool_core::PointSet,
    u_halfvecs: &ndarray::Array2<f32>,
    v_halfvecs: &ndarray::Array2<f32>,
    bitmaps: &ndarray::Array4<u8>,
) -> Vec<u32> {
    let n_rows = point_set
        .points
        .len()
        .min(bitmaps.shape()[0])
        .min(u_halfvecs.nrows())
        .min(v_halfvecs.nrows());
    (0..n_rows)
        .filter(|&i| {
            sfmtool_core::reconstruction::patch_frame_is_stored([
                u_halfvecs[[i, 0]],
                u_halfvecs[[i, 1]],
                u_halfvecs[[i, 2]],
            ]) && sfmtool_core::reconstruction::patch_bitmap_is_stored(
                bitmaps.index_axis(ndarray::Axis(0), i),
            )
        })
        .map(|i| i as u32)
        .collect()
}

/// What the march reads for one measured patch: its height codes, row-major,
/// with every texel the march does not read as the surface stored as excluded,
/// and the lowest and highest height among the rest.
///
/// A texel is read as the surface where its code is included and its bitmap
/// texel carries colour: a texel whose alpha is `0` has no colour to draw
/// (`specs/formats/sfmr-file-format.md` §
/// "`points3d/patch_bitmaps_y_x_rgba`"), so the march passes through it as it
/// passes through an excluded texel. Folding that into the codes here costs
/// the shader no second atlas read per cell.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct MarchedSurface {
    /// `R * R` height codes, `-128` where the march finds no surface.
    pub(super) codes: Vec<i8>,
    /// The lowest and highest height of the other texels in half-extents, or
    /// `(0, 0)` where there are none, which the march then never hits.
    pub(super) height_range: (f32, f32),
}

/// The surface the march reads for point `point`, or `None` for a patch drawn
/// as its flat square under every style.
///
/// A patch is marched when its point is finite and its patch surface is
/// measured at the bitmaps' resolution. A point at infinity is drawn flat: its
/// measured codes are only `0` and excluded, and its bitmap's alpha already
/// leaves the excluded texels out of the square. An unmeasured patch is the
/// flat square by definition. The format requires the patch surface's
/// resolution to equal the bitmaps' wherever a file stores both; an in-memory
/// reconstruction that breaks that is drawn flat rather than read past a row.
pub(super) fn marched_surface(
    point_set: &sfmtool_core::PointSet,
    point: usize,
    bitmaps: &ndarray::Array4<u8>,
) -> Option<MarchedSurface> {
    let surface = point_set.patch_surface.as_ref()?;
    let r = bitmaps.shape()[1];
    if point >= surface.height_codes_y_x.shape()[0] || point >= bitmaps.shape()[0] {
        return None;
    }
    let codes = marched_codes(
        surface.height_codes_y_x.index_axis(ndarray::Axis(0), point),
        surface.status_of(point),
        point_set.points.get(point)?.w,
        bitmaps.index_axis(ndarray::Axis(0), point),
    )?;
    let heights = sfmtool_core::reconstruction::PatchSurfaceHeights::from_codes(&codes, r)?;
    let (low, high) = (0..r * r)
        .filter_map(|i| heights.texel_height(i))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
            (l.min(x), h.max(x))
        });
    let height_range = if low <= high {
        (low as f32, high as f32)
    } else {
        (0.0, 0.0)
    };
    Some(MarchedSurface {
        codes,
        height_range,
    })
}

/// The height codes the march reads for one point, from its stored height
/// row, its status, its `w` and its `(R, R, 4)` bitmap, or `None` for a patch
/// drawn as its flat square under every style ([`marched_surface`]'s rule):
/// the stored codes with every texel whose alpha is `0` excluded. What the 3D
/// view reads a pointer onto a drawn surface with
/// (`crate::annotations::distance::texel_under_ray`), so it meets the surface the
/// Patches style draws.
pub(crate) fn marched_codes(
    heights: ndarray::ArrayView2<'_, i8>,
    status: Option<sfmtool_core::PatchSurfaceStatus>,
    w: f64,
    bitmap: ndarray::ArrayView3<'_, u8>,
) -> Option<Vec<i8>> {
    if heights.dim() != (bitmap.shape()[0], bitmap.shape()[1])
        || bitmap.shape()[2] < 4
        || w == 0.0
        || status != Some(sfmtool_core::PatchSurfaceStatus::Measured)
    {
        return None;
    }
    let alphas = bitmap.slice(ndarray::s![.., .., 3]);
    Some(
        heights
            .iter()
            .zip(alphas.iter().copied())
            .map(|(&code, alpha)| {
                if alpha == 0 {
                    PATCH_HEIGHT_EXCLUDED
                } else {
                    code
                }
            })
            .collect(),
    )
}

/// The code of an excluded texel (`PATCH_HEIGHT_EXCLUDED` in the format
/// crate), which the shader tests for as `-128`.
const PATCH_HEIGHT_EXCLUDED: i8 = -128;

/// One surfel's instance: its point's frame, its atlas slot and pick index,
/// its view-direction term, and, for a marched patch, its height range.
fn patch_instance(
    point_set: &sfmtool_core::PointSet,
    (u_halfvecs, v_halfvecs): (&ndarray::Array2<f32>, &ndarray::Array2<f32>),
    point: u32,
    slot: u32,
    point_index: u32,
    surface: Option<&MarchedSurface>,
    term: InstanceTerm,
) -> PatchInstance {
    let i = point as usize;
    let p = &point_set.points[i];
    let (height_min, height_max) = surface.map_or((0.0, 0.0), |s| s.height_range);
    PatchInstance {
        center: [
            p.position.x as f32,
            p.position.y as f32,
            p.position.z as f32,
        ],
        w: p.w as f32,
        u_halfvec: [u_halfvecs[[i, 0]], u_halfvecs[[i, 1]], u_halfvecs[[i, 2]]],
        height_min,
        v_halfvec: [v_halfvecs[[i, 0]], v_halfvecs[[i, 1]], v_halfvecs[[i, 2]]],
        atlas_layer: slot,
        point_index,
        height_max,
        measured: u32::from(surface.is_some()),
        _pad0: 0,
        view_direction_term: term.coefficients_and_reference,
        view_direction_bounds: term.bounds,
    }
}

/// The colour atlas's grid, which the height atlas shares cell for cell.
#[derive(Debug, Clone, Copy)]
struct AtlasGrid {
    resolution: u32,
    cols: u32,
    patches_per_page: u32,
    width: u32,
    height: u32,
    pages: u32,
}

/// The height atlas: an `R8Sint` texture array on the colour atlas's grid,
/// filled a band at a time as the colour atlas is, with each marched patch's
/// codes in its slot's cell. With no marched patch it is one texel, since the
/// bind group needs a texture and nothing reads it.
fn height_atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    surfaces: &[Option<MarchedSurface>],
    grid: AtlasGrid,
) -> wgpu::Texture {
    let any = surfaces.iter().any(Option::is_some);
    let (width, height, pages) = if any {
        (grid.width, grid.height, grid.pages)
    } else {
        (1, 1, 1)
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("patch height atlas"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: pages,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Sint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    if !any {
        return texture;
    }
    let mut band = Band::single_byte(grid.width, grid.resolution);
    let blank = vec![0u8; (grid.resolution * grid.resolution) as usize];
    for (slot, surface) in surfaces.iter().enumerate() {
        let idx_in_page = slot as u32 % grid.patches_per_page;
        let col = idx_in_page % grid.cols;
        match surface {
            Some(surface) => band.place_single_byte(col, bytemuck::cast_slice(&surface.codes)),
            None => band.place_single_byte(col, &blank),
        }
        if col + 1 == grid.cols || slot + 1 == surfaces.len() {
            band.blank_from(col + 1);
            write_band(
                queue,
                &texture,
                &band,
                slot as u32 / grid.patches_per_page,
                idx_in_page / grid.cols,
                grid.resolution,
            );
        }
    }
    texture
}
