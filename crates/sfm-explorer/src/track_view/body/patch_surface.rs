// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pictures of a track's patch surface: its height field, drawn in the
//! header beside the track's own patch, and each observation's visibility
//! bits, drawn over that observation's tile.
//!
//! What is drawn is the surface a commit writes: the track's rows carried into
//! its patch frame as it now stands (`TrackPayload::patch_surface_in_frame`),
//! on a node that holds patch surfaces at the rows' resolution, the same rows
//! `get_bench_track`'s `stage_data.patch_surface` reports ([`shown_surface`]).
//! Both pictures are built at a whole multiple of the surface's `R` texels a
//! side ([`picture_scale`]), so a texel is a block of pixels and the hatch
//! that marks an excluded texel runs across the blocks.

use sfmtool_core::bench::{EditableTrack, Stage, TrackPatchSurface};
use sfmtool_core::reconstruction::PatchSurfaceHeights;
use sfmtool_core::{PatchSurfaceStatus, SfmrReconstruction};

/// The size, in pixels, both pictures are built at least as large as: a whole
/// number of pixels per texel at or over the header slot's 64 points, so the
/// hatch has room to show.
const PICTURE_MIN_PIXELS: usize = 64;

/// The hatch's period along each axis, in picture pixels, and how many pixels
/// of each period are drawn.
const HATCH_PERIOD: usize = 6;
const HATCH_DRAWN: usize = 2;

/// The grey a hatch stripe of the height field is drawn in.
const HATCH_GREY: u8 = 128;

/// The tint over a texel of a tile that the view does not see: cyan at about
/// half opacity. Cyan stands out over photographs, which are mostly warm,
/// green or grey, and over the black where a tile runs off its photograph,
/// and no other mark in Track View is cyan: the patch outlines are magenta
/// (`crate::bench::IN_COLOR`) and purple-grey, the projection ring amber, the
/// bars green and red, and the height ramp's blue is dark.
pub(super) const UNSEEN_TINT: egui::Color32 =
    egui::Color32::from_rgba_unmultiplied_const(0, 220, 255, 130);

/// How dark a hatch stripe over an excluded texel of a tile is drawn, as the
/// alpha of black.
pub(super) const EXCLUDED_STRIPE_ALPHA: u8 = 220;

/// The surface Track View draws for `track`: its rows read in its patch frame
/// as a commit stores it, where `recon` holds patch surfaces at the rows'
/// resolution. `None` at the cluster stage, for a track that carries no
/// surface or has no position or patch, and on a node that holds none at that
/// resolution, where a commit writes none.
pub(super) fn shown_surface(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
) -> Option<TrackPatchSurface> {
    let Stage::Track(payload) = &track.stage else {
        return None;
    };
    let node_resolution = recon.point_set.patch_surface()?.resolution;
    payload
        .patch_surface_in_frame()
        .filter(|rows| rows.resolution == node_resolution && rows.resolution > 0)
}

/// Pixels per texel for a surface of `resolution` texels a side: the least
/// whole number that makes the picture [`PICTURE_MIN_PIXELS`] or more across.
pub(super) fn picture_scale(resolution: usize) -> usize {
    PICTURE_MIN_PIXELS.div_ceil(resolution.max(1)).max(1)
}

/// Whether picture pixel `(x, y)` lies on a stripe of the hatch: diagonal
/// stripes running down to the left, [`HATCH_DRAWN`] pixels wide in every
/// [`HATCH_PERIOD`].
pub(super) fn on_hatch(x: usize, y: usize) -> bool {
    (x + y) % HATCH_PERIOD < HATCH_DRAWN
}

/// The heights of `rows` in half-extents, one per texel in texel order, `None`
/// for an excluded texel.
fn heights(rows: &TrackPatchSurface) -> Vec<Option<f32>> {
    let field = PatchSurfaceHeights::from_codes(&rows.height_codes_y_x, rows.resolution);
    (0..rows.height_codes_y_x.len())
        .map(|i| {
            field
                .as_ref()
                .and_then(|field| field.texel_height(i))
                .map(|h| h as f32)
        })
        .collect()
}

/// The largest height magnitude of `rows`' included texels, in half-extents:
/// the scale the height picture's ramp ends at. `0` where every included
/// texel is at height 0, or none is included.
pub(super) fn max_abs_height(rows: &TrackPatchSurface) -> f32 {
    heights(rows)
        .into_iter()
        .flatten()
        .fold(0.0, |most, h| most.max(h.abs()))
}

/// The height field of a measured surface as a picture, with the scale its
/// ramp runs to: each included texel coloured by its height on
/// [`crate::colormap::DIVERGING_COLORMAP`], from `-scale` (blue) through `0`
/// (pale grey) to `+scale` (red), and each excluded texel hatched in grey on a
/// transparent ground, so the panel shows between the stripes. A surface
/// whose included texels are all at height 0 draws them all at the ramp's
/// middle.
pub(super) fn height_image(rows: &TrackPatchSurface) -> (egui::ColorImage, f32) {
    let r = rows.resolution;
    let k = picture_scale(r);
    let n = r * k;
    let heights = heights(rows);
    let scale = max_abs_height(rows);
    let mut pixels = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            let texel = (y / k) * r + x / k;
            pixels.push(match heights.get(texel).copied().flatten() {
                Some(h) => {
                    crate::colormap::ramp(h, -scale, scale, &crate::colormap::DIVERGING_COLORMAP)
                }
                None if on_hatch(x, y) => egui::Color32::from_gray(HATCH_GREY),
                None => egui::Color32::TRANSPARENT,
            });
        }
    }
    (egui::ColorImage::new([n, n], pixels), scale)
}

/// The visibility bits of `image` as a picture drawn over that observation's
/// tile: transparent over a texel the image sees, [`UNSEEN_TINT`] over an
/// included texel it does not, and black stripes at
/// [`EXCLUDED_STRIPE_ALPHA`] over an excluded texel, the hatch the height
/// field marks one with. An image the rows hold no bits for takes their
/// default row (`TrackPatchSurface::visibility_row`).
pub(super) fn visibility_image(rows: &TrackPatchSurface, image: u32) -> egui::ColorImage {
    let r = rows.resolution;
    let k = picture_scale(r);
    let n = r * k;
    let seen = rows.visible_texels(image);
    let included = heights(rows);
    let mut pixels = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            let texel = (y / k) * r + x / k;
            pixels.push(if included.get(texel).copied().flatten().is_none() {
                if on_hatch(x, y) {
                    egui::Color32::from_black_alpha(EXCLUDED_STRIPE_ALPHA)
                } else {
                    egui::Color32::TRANSPARENT
                }
            } else if seen.get(texel).copied().unwrap_or(false) {
                egui::Color32::TRANSPARENT
            } else {
                UNSEEN_TINT
            });
        }
    }
    egui::ColorImage::new([n, n], pixels)
}

/// How many of `rows`' included texels `image` does not see.
pub(super) fn unseen_texels(rows: &TrackPatchSurface, image: u32) -> usize {
    heights(rows)
        .into_iter()
        .zip(rows.visible_texels(image))
        .filter(|&(height, seen)| height.is_some() && !seen)
        .count()
}

/// Whether `rows` state a measured surface.
pub(super) fn is_measured(rows: &TrackPatchSurface) -> bool {
    rows.status == PatchSurfaceStatus::Measured
}

/// The surface as the header draws it, uploaded: the rows, and for a measured
/// surface its height picture and the scale its ramp ends at.
pub(super) struct DrawnSurface {
    pub(super) rows: TrackPatchSurface,
    pub(super) heights: Option<(egui::TextureHandle, f32)>,
}

impl DrawnSurface {
    /// Upload `rows`' height picture where they are measured.
    pub(super) fn new(ctx: &egui::Context, rows: TrackPatchSurface) -> Self {
        let heights = is_measured(&rows).then(|| {
            let (image, scale) = height_image(&rows);
            (
                ctx.load_texture(
                    "track_view_patch_heights",
                    image,
                    egui::TextureOptions::NEAREST,
                ),
                scale,
            )
        });
        Self { rows, heights }
    }
}

/// The hover text of the header's height field.
pub(super) fn heights_hover(rows: &TrackPatchSurface, scale: f32) -> String {
    let r = rows.resolution;
    format!(
        "The patch surface: the height of each of the patch's {r} × {r} texels along its \
         normal, read in the patch as it now stands, the surface Commit writes. Blue is \
         below the flat patch square and red above it, scaled to the largest height, \
         ±{scale:.2} half-extents (a half-extent is half the patch's side). Hatched texels \
         are not part of the patch. {} of {} texels are part of it.",
        rows.included_texels(),
        r * r,
    )
}

/// The hover text of the header's height slot for an unmeasured surface.
pub(super) const UNMEASURED_HOVER: &str = "The patch surface is unmeasured: the patch is the \
     flat square of its frame, and every view counts as seeing all of it. Masked Plane \
     Normal measures it.";

/// The *Visibility* box's label.
pub(super) const VISIBILITY_LABEL: &str = "Visibility";

/// The *Visibility* box's hover text.
pub(super) const VISIBILITY_HOVER: &str =
    "Draw each view's visibility bits over its tile: a texel \
     the view does not see of the patch surface is tinted cyan, and a texel that is not part of \
     the patch is hatched";
