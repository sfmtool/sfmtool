// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The photograph as Image Detail draws it: photograph tiles of the pyramid
//! level that matches the zoom, never one texture of the whole photograph.
//!
//! A photograph tile is a 512 x 512 block of one level of the photograph's
//! pyramid with a one-pixel border of its neighbours' pixels, uploaded as one
//! egui texture of at most 514 x 514. No texture is ever larger than that, so
//! a photograph of any size fits the GPU device's 8192 px texture limit. The
//! tiles come from the photograph cache through [`display_tiles`], which
//! hands over the tiles the cache holds and decodes the photograph on the
//! rayon pool when it holds none; the panel asks only for the tiles it
//! uploads on the frame, and draws an uploaded tile from its texture without
//! asking again. See `specs/gui/multi-panel-image-browser.md` § "Image
//! Detail".
//!
//! Three rules shape what a frame draws:
//!
//! - **The level.** [`level_for_scale`]: the level whose pixels are about one
//!   physical screen pixel each at the current zoom.
//! - **The tiles.** Those of that level whose core meets the panel's visible
//!   part of the image ([`Layout::tiles_in`]). Each is drawn over the level-0
//!   pixels its core covers, with texture coordinates inset by the border
//!   texel, so linear filtering blends across a tile edge from the neighbour's
//!   own pixels and no seam shows.
//! - **The fallback.** A tile that is not uploaded yet is drawn from the
//!   nearest coarser level whose tiles over its area all are. At most
//!   [`MAX_UPLOADS_PER_FRAME`] tiles are uploaded in one frame, the overview
//!   level's first ([`Layout::overview_level`]), so a large jump draws coarse
//!   pixels at once and sharpens over the next frames, which the panel
//!   repaints for. At most [`MAX_TILE_TEXTURES`] textures are kept, the least
//!   recently drawn evicted first.

use std::collections::HashMap;
use std::sync::Arc;

use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::{CoarsestLevel, PhotographTile, PyramidLayout, TileKey};

use super::view::ViewGeometry;
use crate::scene::{ImageRef, ReconId};
use crate::state::{
    display_layout, display_tiles, prefetch_tiles, DisplayLayout, DisplayTile, PhotographSource,
};

#[cfg(test)]
mod tests;

/// The most tile textures the panel keeps: about 270 MB of GPU memory at
/// 514 x 514 RGBA each.
pub(super) const MAX_TILE_TEXTURES: usize = 256;

/// The most tile textures one frame uploads, about 17 MB, so a jump to a new
/// place spreads its uploads over a few frames instead of stalling one.
pub(super) const MAX_UPLOADS_PER_FRAME: usize = 16;

/// The pyramid level drawn at `screen_px_per_source_px` physical screen
/// pixels per level-0 pixel: `round(log2(1 / s))`, clamped to the
/// photograph's `num_levels`.
///
/// A drawn texel then covers between 0.71 and 1.41 screen pixels wherever the
/// pyramid is deep enough, and at `s ≥ 0.71` the level is 0, full resolution.
/// A scale that is not a positive number draws level 0 (`NaN`) or the
/// coarsest level (zero).
pub(super) fn level_for_scale(screen_px_per_source_px: f32, num_levels: usize) -> usize {
    let coarsest = num_levels.saturating_sub(1);
    let level = (1.0 / screen_px_per_source_px).log2().round();
    if level.is_nan() || level <= 0.0 {
        0
    } else if level >= coarsest as f32 {
        coarsest
    } else {
        level as usize
    }
}

/// The size of each level of one photograph's pyramid and the side of its
/// tiles, which is all the arithmetic of where its tiles go needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    /// `[width, height]` of each level, level 0 first.
    sizes: Vec<[u32; 2]>,
    /// The side of a tile's core, in pixels of its level: 512 from the
    /// viewer's photograph cache.
    tile_size: u32,
}

impl Layout {
    /// The layout of a photograph the cache describes with `layout`.
    pub(super) fn of(layout: &PyramidLayout) -> Self {
        Self {
            sizes: (0..layout.levels())
                .map(|level| {
                    let (w, h) = layout.level_size(level);
                    [w, h]
                })
                .collect(),
            tile_size: layout.tile_size(),
        }
    }

    /// The photograph's size: level 0's, in its own pixels.
    pub(super) fn size(&self) -> [u32; 2] {
        self.sizes[0]
    }

    /// How many levels the pyramid has.
    pub(super) fn num_levels(&self) -> usize {
        self.sizes.len()
    }

    /// The level the panel uploads first, so every later frame has something
    /// to fall back on: the finest level that is one tile, or the coarsest
    /// level when none is.
    pub(super) fn overview_level(&self) -> usize {
        self.sizes
            .iter()
            .position(|&[w, h]| w <= self.tile_size && h <= self.tile_size)
            .unwrap_or(self.sizes.len() - 1)
    }

    /// The tile's core, `[x0, y0, x1, y1]` in level-0 pixels: column `col`
    /// covers level-0 pixels `col·512·2^l` to `(col+1)·512·2^l`, clipped to
    /// the level's own width times `2^l`, and the same for rows.
    ///
    /// A level's width times `2^l` can fall short of level 0's width by less
    /// than one of its texels (each halving drops an odd last column), so the
    /// right and bottom edges of a coarse level end up to that much early.
    pub(super) fn core_rect(&self, level: usize, col: u32, row: u32) -> [f32; 4] {
        let [w, h] = self.sizes[level];
        let factor = (1u64 << level) as f32;
        let x0 = col * self.tile_size;
        let y0 = row * self.tile_size;
        let x1 = (x0 + self.tile_size).min(w);
        let y1 = (y0 + self.tile_size).min(h);
        [
            x0 as f32 * factor,
            y0 as f32 * factor,
            x1 as f32 * factor,
            y1 as f32 * factor,
        ]
    }

    /// The `(col, row)` of every tile of `level` whose core meets `rect`,
    /// `[x0, y0, x1, y1]` in level-0 pixels, row by row. A core that only
    /// touches the rectangle's edge does not meet it.
    pub(super) fn tiles_in(&self, level: usize, rect: [f32; 4]) -> Vec<(u32, u32)> {
        let [w, h] = self.sizes[level];
        let factor = (1u64 << level) as f32;
        let x0 = (rect[0] / factor).max(0.0);
        let y0 = (rect[1] / factor).max(0.0);
        let x1 = (rect[2] / factor).min(w as f32);
        let y1 = (rect[3] / factor).min(h as f32);
        if x1 <= x0 || y1 <= y0 {
            return Vec::new();
        }
        let tile = self.tile_size as f32;
        let (c0, c1) = ((x0 / tile).floor() as u32, (x1 / tile).ceil() as u32);
        let (r0, r1) = ((y0 / tile).floor() as u32, (y1 / tile).ceil() as u32);
        (r0..r1)
            .flat_map(|row| (c0..c1).map(move |col| (col, row)))
            .collect()
    }

    /// The tiles a frame drawing `level` over `visible` (level-0 pixels)
    /// uploads, in order, at most `cap`: the overview level's first when it is
    /// coarser than `level`, then `level`'s, each left out when `uploaded`
    /// says it already is.
    fn to_upload(
        &self,
        level: usize,
        visible: [f32; 4],
        cap: usize,
        uploaded: impl Fn(usize, (u32, u32)) -> bool,
    ) -> Vec<(usize, (u32, u32))> {
        let overview = self.overview_level();
        let levels: &[usize] = if overview > level {
            &[overview, level]
        } else {
            &[level]
        };
        levels
            .iter()
            .flat_map(|&l| self.tiles_in(l, visible).into_iter().map(move |t| (l, t)))
            .filter(|&(l, tile)| !uploaded(l, tile))
            .take(cap)
            .collect()
    }

    /// The level a frame drawing `level` over `visible` uploads first, the
    /// overview's or `level` when that is coarser, and its tiles there: what
    /// has to be uploaded before the frame draws the photograph at all.
    fn first_upload(&self, level: usize, visible: [f32; 4]) -> (usize, Vec<(u32, u32)>) {
        let first = self.overview_level().max(level);
        (first, self.tiles_in(first, visible))
    }
}

/// The cache's key for tile `(col, row)` of `level`. A pyramid has at most 17
/// levels, so the level fits.
fn cache_key(level: usize, (col, row): (u32, u32)) -> TileKey {
    TileKey {
        level: level as u8,
        col,
        row,
    }
}

/// `pixels`, a photograph tile with its border, as the texture it is
/// uploaded as.
fn texture_image(pixels: &ImageU8) -> egui::ColorImage {
    let channels = (pixels.channels() as usize).max(1);
    let colours = pixels
        .data()
        .chunks_exact(channels)
        .map(|p| match channels {
            1 => egui::Color32::from_gray(p[0]),
            2 => egui::Color32::from_rgba_unmultiplied(p[0], p[0], p[0], p[1]),
            3 => egui::Color32::from_rgb(p[0], p[1], p[2]),
            _ => egui::Color32::from_rgba_unmultiplied(p[0], p[1], p[2], p[3]),
        })
        .collect();
    egui::ColorImage::new([pixels.width() as usize, pixels.height() as usize], colours)
}

/// One photograph tile, by the image it is of, its level, column and row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct PhotographTileKey {
    pub(super) image: ImageRef,
    pub(super) level: usize,
    pub(super) col: u32,
    pub(super) row: u32,
}

/// What one frame drew of the photograph: the level, and how many of that
/// level's visible tiles were not uploaded yet, so it drew them from a coarser
/// level or not at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
pub(crate) struct DrawnTiles {
    pub(crate) level: usize,
    pub(crate) tiles_pending: usize,
}

/// An uploaded tile.
struct Resident {
    texture: egui::TextureHandle,
    /// Its core's top-left pixel, in pixels of its level.
    origin: [u32; 2],
    /// The frame that last drew it, for the least-recently-drawn eviction.
    last_drawn: u64,
}

/// The tile textures the panel holds, and the layout of the photograph it
/// shows.
pub(super) struct PhotographTiles {
    /// The layout of the image last drawn, as the cache answered it and as the
    /// panel's arithmetic reads it, kept so that its uploaded tiles can still
    /// be drawn on a frame the cache does not know it.
    layout: Option<(ImageRef, Arc<PyramidLayout>, Layout)>,
    /// Every uploaded tile, of any image, at most [`MAX_TILE_TEXTURES`].
    resident: HashMap<PhotographTileKey, Resident>,
    /// Counts [`Self::draw`] calls, the clock the eviction reads.
    frame: u64,
    /// Tiles [`Self::fetch`] uploaded on this frame before [`Self::draw`],
    /// which uploads only as many more as keep the frame within
    /// [`MAX_UPLOADS_PER_FRAME`].
    uploaded_early: usize,
}

impl PhotographTiles {
    pub(super) fn new() -> Self {
        Self {
            layout: None,
            resident: HashMap::new(),
            frame: 0,
            uploaded_early: 0,
        }
    }

    /// The image whose layout is kept, the one drawn last, with that layout.
    pub(super) fn shown(&self) -> Option<(ImageRef, &Layout)> {
        self.layout
            .as_ref()
            .map(|(image, _, layout)| (*image, layout))
    }

    /// Whether any tile of `image` is uploaded.
    pub(super) fn has_resident(&self, image: ImageRef) -> bool {
        self.resident.keys().any(|key| key.image == image)
    }

    /// The layout of `image`: `known` when the cache knows it, otherwise the
    /// one kept from the last frame that drew `image`, or `None` when there
    /// is neither.
    ///
    /// A known layout that differs from the kept layout of the same image
    /// (the file was replaced by one of another size) drops that image's
    /// tiles, which were cut from the old pixels. The cache answers the same
    /// `Arc` for a layout it keeps, so a frame that changes nothing compares
    /// two pointers and builds nothing.
    pub(super) fn layout(
        &mut self,
        image: ImageRef,
        known: Option<&Arc<PyramidLayout>>,
    ) -> Option<&Layout> {
        if let Some(known) = known {
            let kept = self
                .layout
                .as_ref()
                .filter(|(kept, ..)| *kept == image)
                .map(|(_, layout, _)| Arc::clone(layout));
            match kept {
                Some(kept) if Arc::ptr_eq(&kept, known) => {}
                Some(kept) if *kept == **known => {
                    if let Some((_, layout, _)) = &mut self.layout {
                        *layout = Arc::clone(known);
                    }
                }
                changed => {
                    if changed.is_some() {
                        self.resident.retain(|key, _| key.image != image);
                    }
                    self.layout = Some((image, Arc::clone(known), Layout::of(known)));
                }
            }
        }
        self.layout
            .as_ref()
            .filter(|(kept, ..)| *kept == image)
            .map(|(.., layout)| layout)
    }

    /// Take `coarsest`, the coarsest level a build of `image`'s mipmap has
    /// published, as what the panel draws of `image` while the build runs:
    /// its layout kept as `image`'s, the one the finished mipmap is read
    /// under, and its tiles uploaded, one of level `K` and of each level
    /// below it, unless they are already. [`Self::draw`] then draws them as it
    /// draws any uploaded tile, level `K`'s standing in for every finer level
    /// over the level-0 pixels it covers. They are the tiles the cache
    /// answers once the mipmap is made, so they stay drawn after it.
    pub(super) fn show_coarsest(
        &mut self,
        ctx: &egui::Context,
        image: ImageRef,
        coarsest: &CoarsestLevel,
    ) {
        self.layout(image, Some(&coarsest.layout));
        for tile in &coarsest.tiles {
            let key = PhotographTileKey {
                image,
                level: usize::from(tile.key.level),
                col: tile.key.col,
                row: tile.key.row,
            };
            if !self.resident.contains_key(&key) {
                self.upload(ctx, key, tile);
            }
        }
    }

    /// Draw `image` into `image_rect`, clipped by `painter`, from the tiles of
    /// the level [`level_for_scale`] picks at `scale` panel points per level-0
    /// pixel and `pixels_per_point`, asking `source` for the tiles that are
    /// not uploaded yet, at most [`MAX_UPLOADS_PER_FRAME`] of them, and
    /// uploading the ones it hands over.
    ///
    /// Needs a layout from [`Self::layout`] for `image` this frame, and draws
    /// nothing and answers `None` without one. Asks for a repaint when it
    /// uploaded as many tiles as a frame may and visible tiles are still to
    /// be uploaded; a tile still being decoded repaints when its decode ends.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &mut self,
        ctx: &egui::Context,
        painter: &egui::Painter,
        image: ImageRef,
        source: Option<PhotographSource<'_>>,
        image_rect: egui::Rect,
        scale: f32,
        pixels_per_point: f32,
    ) -> Option<DrawnTiles> {
        self.frame += 1;
        let layout = self
            .layout
            .as_ref()
            .filter(|(kept, ..)| *kept == image)
            .map(|(.., layout)| layout.clone())?;
        let visible = painter.clip_rect().intersect(image_rect);
        if !visible.is_positive() || scale.is_nan() || scale <= 0.0 {
            return None;
        }
        let level = level_for_scale(scale * pixels_per_point, layout.num_levels());
        let to_source = |p: egui::Pos2| (p - image_rect.min) / scale;
        let (min, max) = (to_source(visible.min), to_source(visible.max));
        let visible = [min.x, min.y, max.x, max.y];
        let key = |level: usize, (col, row): (u32, u32)| PhotographTileKey {
            image,
            level,
            col,
            row,
        };

        let early = std::mem::take(&mut self.uploaded_early);
        let mut uploads = early;
        if let Some(source) = source {
            let cap = MAX_UPLOADS_PER_FRAME.saturating_sub(early);
            let wanted = layout.to_upload(level, visible, cap, |l, tile| {
                self.resident.contains_key(&key(l, tile))
            });
            if !wanted.is_empty() {
                let keys: Vec<TileKey> = wanted.iter().map(|&(l, t)| cache_key(l, t)).collect();
                for (&(l, t), answer) in wanted.iter().zip(display_tiles(source, &keys, ctx)) {
                    if let DisplayTile::Ready(tile) = answer {
                        self.upload(ctx, key(l, t), &tile);
                        uploads += 1;
                    }
                }
            }
        }

        let mut pending = 0;
        for tile in layout.tiles_in(level, visible) {
            let key = key(level, tile);
            let core = layout.core_rect(level, tile.0, tile.1);
            if self.resident.contains_key(&key) {
                self.paint(painter, key, core, image_rect, scale);
            } else {
                pending += 1;
                self.paint_fallback(painter, &layout, key, core, image_rect, scale);
            }
        }
        if pending > 0 && uploads == MAX_UPLOADS_PER_FRAME {
            ctx.request_repaint();
        }
        Some(DrawnTiles {
            level,
            tiles_pending: pending,
        })
    }

    /// Ask `source` ahead of time for the tiles of `image` that a frame
    /// showing it in place of the image `view` shows would upload: the view
    /// carried over to `image` as the panel carries it on an image switch,
    /// at `pixels_per_point`. Starts a read of the layout when the cache does
    /// not know it, and asks for the tiles on a later frame; asks for none
    /// already uploaded.
    pub(super) fn prefetch(
        &self,
        ctx: &egui::Context,
        view: &ViewGeometry,
        image: ImageRef,
        source: PhotographSource<'_>,
    ) {
        let DisplayLayout::Known(known) = display_layout(source, ctx) else {
            return;
        };
        let layout = Layout::of(&known);
        let [w, h] = layout.size();
        let next = view.carried_to(image, [w as f32, h as f32]);
        let Some(level) = Self::level_of(ctx, &next, &layout) else {
            return;
        };
        let keys: Vec<TileKey> = layout
            .to_upload(
                level,
                next.visible_rect(),
                MAX_UPLOADS_PER_FRAME,
                |l, tile| self.is_resident(image, l, tile),
            )
            .into_iter()
            .map(|(l, t)| cache_key(l, t))
            .collect();
        if !keys.is_empty() {
            prefetch_tiles(source, &keys, ctx);
        }
    }

    /// Upload the tiles of `image`, of layout `known`, that a frame drawing it
    /// in `view` uploads first, asking `source` for them as [`Self::draw`]
    /// does, and answer whether the level it uploads first is all uploaded
    /// now, so a frame can draw the photograph rather than hold the image it
    /// showed before. Counts what it uploads against the frame's
    /// [`MAX_UPLOADS_PER_FRAME`].
    pub(super) fn fetch(
        &mut self,
        ctx: &egui::Context,
        view: &ViewGeometry,
        image: ImageRef,
        known: &PyramidLayout,
        source: PhotographSource<'_>,
    ) -> bool {
        self.uploaded_early = 0;
        let layout = Layout::of(known);
        let Some(level) = Self::level_of(ctx, view, &layout) else {
            return false;
        };
        let visible = view.visible_rect();
        let (first, tiles) = layout.first_upload(level, visible);
        let landed = |tiles_of: &Self| {
            !tiles.is_empty() && tiles.iter().all(|&t| tiles_of.is_resident(image, first, t))
        };
        if landed(self) {
            return true;
        }
        let wanted = layout.to_upload(level, visible, MAX_UPLOADS_PER_FRAME, |l, tile| {
            self.is_resident(image, l, tile)
        });
        let keys: Vec<TileKey> = wanted.iter().map(|&(l, t)| cache_key(l, t)).collect();
        for (&(l, (col, row)), answer) in wanted.iter().zip(display_tiles(source, &keys, ctx)) {
            if let DisplayTile::Ready(tile) = answer {
                let key = PhotographTileKey {
                    image,
                    level: l,
                    col,
                    row,
                };
                self.upload(ctx, key, &tile);
                self.uploaded_early += 1;
            }
        }
        landed(self)
    }

    /// The level a frame drawing `view` draws `layout` at, or `None` for a
    /// view whose scale is not a positive number.
    fn level_of(ctx: &egui::Context, view: &ViewGeometry, layout: &Layout) -> Option<usize> {
        let scale = view.scale();
        (scale > 0.0).then(|| level_for_scale(scale * ctx.pixels_per_point(), layout.num_levels()))
    }

    /// Whether tile `(col, row)` of `level` of `image` is uploaded.
    fn is_resident(&self, image: ImageRef, level: usize, (col, row): (u32, u32)) -> bool {
        self.resident.contains_key(&PhotographTileKey {
            image,
            level,
            col,
            row,
        })
    }

    /// Upload `tile` as `key`'s texture, evicting the least recently drawn
    /// tile first when the panel holds its limit.
    fn upload(&mut self, ctx: &egui::Context, key: PhotographTileKey, tile: &PhotographTile) {
        while self.resident.len() >= MAX_TILE_TEXTURES {
            let Some(oldest) = self
                .resident
                .iter()
                .min_by_key(|(_, resident)| resident.last_drawn)
                .map(|(key, _)| *key)
            else {
                break;
            };
            self.resident.remove(&oldest);
        }
        let texture = ctx.load_texture(
            format!(
                "detail_tile_{}_{}_{}_{}",
                key.image.index(),
                key.level,
                key.col,
                key.row
            ),
            texture_image(&tile.pixels),
            egui::TextureOptions::LINEAR,
        );
        self.resident.insert(
            key,
            Resident {
                texture,
                origin: tile.origin,
                last_drawn: self.frame,
            },
        );
    }

    /// Paint the part `area` (level-0 pixels, inside the tile's core) of the
    /// resident tile `key`.
    fn paint(
        &mut self,
        painter: &egui::Painter,
        key: PhotographTileKey,
        area: [f32; 4],
        image_rect: egui::Rect,
        scale: f32,
    ) {
        let Some(resident) = self.resident.get_mut(&key) else {
            return;
        };
        resident.last_drawn = self.frame;
        let [tw, th] = resident.texture.resolution();
        let factor = (1u64 << key.level) as f32;
        let (tile_x0, tile_y0) = (resident.origin[0] as f32, resident.origin[1] as f32);
        // Level-0 pixels to texture coordinates: into the level's pixels, then
        // into the tile's, then past the one-texel border.
        let uv = |x: f32, y: f32| {
            egui::pos2(
                (1.0 + x / factor - tile_x0) / tw as f32,
                (1.0 + y / factor - tile_y0) / th as f32,
            )
        };
        let screen = |x: f32, y: f32| image_rect.min + egui::vec2(x, y) * scale;
        painter.image(
            resident.texture.id(),
            egui::Rect::from_min_max(screen(area[0], area[1]), screen(area[2], area[3])),
            egui::Rect::from_min_max(uv(area[0], area[1]), uv(area[2], area[3])),
            egui::Color32::WHITE,
        );
    }

    /// Paint the core `core` of the missing tile `missing` from the nearest
    /// coarser level whose tiles over it are all resident, each clipped to
    /// the core. Paints nothing when no coarser level has the whole area.
    fn paint_fallback(
        &mut self,
        painter: &egui::Painter,
        layout: &Layout,
        missing: PhotographTileKey,
        core: [f32; 4],
        image_rect: egui::Rect,
        scale: f32,
    ) {
        for level in missing.level + 1..layout.num_levels() {
            let keys: Vec<PhotographTileKey> = layout
                .tiles_in(level, core)
                .into_iter()
                .map(|(col, row)| PhotographTileKey {
                    image: missing.image,
                    level,
                    col,
                    row,
                })
                .collect();
            if keys.is_empty() || !keys.iter().all(|key| self.resident.contains_key(key)) {
                continue;
            }
            for key in keys {
                let tile = layout.core_rect(level, key.col, key.row);
                let area = [
                    tile[0].max(core[0]),
                    tile[1].max(core[1]),
                    tile[2].min(core[2]),
                    tile[3].min(core[3]),
                ];
                self.paint(painter, key, area, image_rect, scale);
            }
            return;
        }
    }

    /// Drop the tiles and the layout of a reconstruction that has left the
    /// scene.
    pub(super) fn forget_recon(&mut self, id: ReconId) {
        self.resident.retain(|key, _| key.image.recon != id);
        if self
            .layout
            .as_ref()
            .is_some_and(|(image, ..)| image.recon == id)
        {
            self.layout = None;
        }
    }

    /// Drop every tile and the layout.
    pub(super) fn clear(&mut self) {
        self.resident.clear();
        self.layout = None;
    }

    /// The tiles uploaded now, with their textures, in no order.
    #[cfg(test)]
    pub(super) fn resident(&self) -> Vec<(PhotographTileKey, egui::TextureId)> {
        self.resident
            .iter()
            .map(|(key, resident)| (*key, resident.texture.id()))
            .collect()
    }

    /// Drop one uploaded tile, as an eviction would.
    #[cfg(test)]
    fn evict(&mut self, key: PhotographTileKey) {
        self.resident.remove(&key);
    }
}
