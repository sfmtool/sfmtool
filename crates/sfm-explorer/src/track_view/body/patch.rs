// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The two pictures the body draws of a patch: a row's tile, warped out of
//! one photograph, and the track's own stored bitmap.
//!
//! [`patch_color_image`] warps a photograph through a surfel's patch frame,
//! re-anchored on the observation's keypoint first ([`render_patch_frame`]), and
//! [`patch_frame_color_image`] is its body for a patch frame already where it
//! should be, which the tile's hover view renders a wider patch frame through.
//! Both warp through a measured patch surface where they are given one.
//! The tile and its hover view are rendered with the sampler the bench's
//! evaluation renders the same view with: its sampler choice
//! (`crate::bench::sampler_choice`, the sampler rule by default) applied to the
//! view's Jacobian at `R` ([`PatchJacobian::sampler`]), so a view the rule
//! moves is drawn with the anisotropic sampler and every other view with one
//! bilinear sample per texel from the mip level the warp's compression picks at
//! that texel. [`PatchJacobian`] holds the Jacobian at the tile's centre of the
//! warp from the patch grid at the reconstruction's patch resolution `R` -- not
//! the tile's display resolution -- which the table's *Zoom* column prints the
//! zoom of.
//! [`track_patch_image`] picks the picture of a track's own patch for its
//! stage, for the header and the recent items strip alike; at the track stage
//! that is the patch bitmap as [`crate::patch_pictures::stored_patch_image`]
//! draws it, the picture the Track Table's *Patch* column draws too.

use sfmtool_core::bench::{EditableTrack, Stage};
use sfmtool_core::camera::sampler::{
    minor_axis_loss, render_source_tile, RegionPool, Sampler, ViewRegions,
};
use sfmtool_core::camera::warp_map::singular_values_2x2;
use sfmtool_core::camera::{CameraIntrinsics, PhotographReadError, TiledPhotograph, WarpMap};
use sfmtool_core::geometry::RigidTransform;
use sfmtool_core::patch::cloud::OrientedPatch;
use sfmtool_core::patch::stored_bitmap::BitmapSurface;
use sfmtool_core::progress::Progress;

/// Render resolution of a row's patch tile, in texels a side. The tile is
/// rendered crisp at this resolution and drawn scaled to the row's tile cell.
///
/// For display only: no reading, zoom, sort key or reported number depends
/// on it. Those are in patch-grid px at the reconstruction's patch resolution
/// (`crate::bench::patch_resolution`), or in photograph px or scene units.
pub(crate) const PATCH_RES: u32 = 64;

/// One observation's patch tile, as an RGBA picture: `src` warped through
/// `patch_frame` re-anchored on `keypoint` ([`render_patch_frame`]) at
/// [`PATCH_RES`] texels a side with `sampler`, so the tile shows the surface as
/// *this* sighting sees it rather than as the point's residual leaves it.
/// Through `surface` where the row has one, as [`patch_frame_color_image`]
/// says.
///
/// The warp itself, with no `egui::Context` in it, so what a tile shows is
/// testable without a texture manager -- which is what lets a headless test
/// assert that two ways of naming the same place produce the same tile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn patch_color_image(
    patch_frame: &OrientedPatch,
    surface: Option<&BitmapSurface>,
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
    keypoint: Option<[f64; 2]>,
    src: &TiledPhotograph,
    pool: &RegionPool,
    sampler: Sampler,
) -> Result<egui::ColorImage, PhotographReadError> {
    let anchored = render_patch_frame(patch_frame, camera, cam_from_world, keypoint);
    patch_frame_color_image(
        &anchored,
        surface,
        camera,
        cam_from_world,
        src,
        pool,
        PATCH_RES,
        sampler,
    )
}

/// `patch_frame` warped out of `src` at `resolution` texels a side, as an RGBA
/// image: the body of [`patch_color_image`] for a patch frame that is already
/// where it should be.
///
/// Separate so that a wider patch frame can be rendered at the same sampling as
/// the tile -- a patch frame `k` times as wide at `k` times the resolution --
/// which is what the tile shows in its hover view.
///
/// With a `surface`, the observation's view of a measured patch surface
/// (`RenderSurface::of_image`), each texel is the photograph where its place
/// on the surface projects (`WarpMap::from_patch_surface`, which reads the
/// surface's height between texel centres at a resolution other than its
/// `R`), and a texel the view does not show of the surface, an excluded texel
/// or one whose visibility bit is `0` (`BitmapSurface::shows_sample`), has no
/// colour: it is transparent, as a stored bitmap's alpha-0 texel is drawn.
/// These are the samples core's `render_observation_tile` leaves without image
/// data. Without one the tile is the flat square's, `WarpMap::from_patch`'s,
/// opaque throughout.
///
/// Under [`Sampler::BilinearMip`] each texel is one bilinear sample from the
/// pyramid level the warp's local compression picks, `round(log2(s_major))`
/// for the larger singular value `s_major` of the warp's Jacobian at that
/// texel, so the level is chosen texel by texel. Where a texel shrinks the
/// photograph by more than about 1.4 times (`s_major` of `sqrt(2)` or more), it
/// reads a level averaged down towards its own sampling rather than aliasing
/// the full-resolution pixels. Where no texel does, every texel reads level 0
/// and the picture is exactly plain bilinear. Under [`Sampler::Anisotropic`]
/// the level follows the smaller singular value and several samples are
/// averaged along the more compressed direction, so the less compressed one
/// keeps its detail.
///
/// The photograph is read through `pool` by `render_source_tile`, which
/// assembles the view-region pyramid of the warp's taps and renders it as
/// `render_tile` renders the whole pyramid, or reads the taps through the
/// photograph's tiles when the pool cannot hold the regions; either way the
/// tile is the whole pyramid's, bit for bit, and the regions go back to the
/// pool when it is rendered.
#[allow(clippy::too_many_arguments)]
pub(crate) fn patch_frame_color_image(
    patch_frame: &OrientedPatch,
    surface: Option<&BitmapSurface>,
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
    src: &TiledPhotograph,
    pool: &RegionPool,
    resolution: u32,
    sampler: Sampler,
) -> Result<egui::ColorImage, PhotographReadError> {
    let mut map = WarpMap::from_patch_surface(
        patch_frame,
        surface.map(|surface| &surface.heights),
        camera,
        cam_from_world,
        resolution,
    );
    let tile = render_source_tile(
        &mut ViewRegions::new(src, pool),
        &mut map,
        sampler,
        &Progress::none(),
    )?;
    // Expand 3-channel RGB (same channel count as the cached source) to RGBA.
    let (w, h) = (tile.width() as usize, tile.height() as usize);
    let mut rgba = Vec::with_capacity(w * h * 4);
    for (k, px) in tile.data().as_chunks::<3>().0.iter().enumerate() {
        if surface.is_some_and(|surface| !surface.shows_sample(k, w)) {
            rgba.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
    }
    Ok(egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba))
}

/// The ratio of a patch Jacobian's smaller singular value to its larger at or
/// under which the patch has no zoom: the patch is seen edge on. A real
/// oblique view stays many orders of magnitude above it (a patch at 89.9° to
/// the line of sight reads about 2e-3), while an edge-on patch's finite
/// difference leaves a rounding residue near 1e-14 of the larger value, which
/// would otherwise print as a zoom of 10¹³.
const EDGE_ON_RATIO: f64 = 1e-9;

/// The 2x2 Jacobian, at the centre of a row's tile, of the warp from the
/// patch grid to the photograph, in photograph pixels per patch-grid px:
/// `[[dx/dcol, dx/drow], [dy/dcol, dy/drow]]`, the layout
/// `WarpMap::get_jacobian` uses. Core's `patch_grid_jacobian` reads it at the
/// reconstruction's patch resolution `R` ([`super::tile::patch_jacobian`]),
/// the grid the bench's shift and self-similarity radius are stated in, never
/// at the display tile's [`PATCH_RES`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PatchJacobian(pub(crate) [[f64; 2]; 2]);

impl PatchJacobian {
    /// How much the patch magnifies the photograph, in patch-grid px at `R`
    /// per photograph pixel: the least, along the direction the warp stretches most, then the
    /// most, `[1 / s_major, 1 / s_minor]` for the singular values
    /// (`singular_values_2x2`). Over 1 the patch grid is finer than the
    /// photograph's pixels there and under 1 it is coarser. `None` where either is not finite or the
    /// smaller is at most [`EDGE_ON_RATIO`] of the larger, as for a patch seen
    /// edge on, whose finite difference leaves a rounding residue across the
    /// collapsed axis rather than an exact zero.
    pub(crate) fn zoom_range(&self) -> Option<[f64; 2]> {
        let [major, minor] = singular_values_2x2(self.0);
        (major.is_finite() && major > 0.0 && minor > major * EDGE_ON_RATIO)
            .then(|| [1.0 / major, 1.0 / minor])
    }

    /// The geometric mean of [`Self::zoom_range`], which is `1 / sqrt(|det J|)`
    /// and what the *Zoom* column orders the rows by. `None` where
    /// [`Self::zoom_range`] is.
    pub(crate) fn mean_zoom(&self) -> Option<f64> {
        self.zoom_range().map(|[low, high]| (low * high).sqrt())
    }

    /// The sampler the view's tile is rendered with: the bench evaluation's
    /// sampler choice (`crate::bench::sampler_choice`) applied to this
    /// Jacobian, the choice the bench makes for the same view.
    pub(crate) fn sampler(&self) -> Sampler {
        crate::bench::sampler_choice().for_jacobian(Some(self.0))
    }

    /// How many times coarser `bilinear_mip` would read the view's less
    /// compressed axis than that axis needs, the `L` the sampler rule compares
    /// with its threshold ([`minor_axis_loss`]).
    pub(crate) fn minor_axis_loss(&self) -> f64 {
        minor_axis_loss(singular_values_2x2(self.0))
    }
}

/// The sampler a tile with no Jacobian is rendered with, as the bench's
/// kernels render such a view.
pub(crate) const FALLBACK_SAMPLER: Sampler = Sampler::BilinearMip;

/// The patch frame one observation's tile is rendered through: the point's patch
/// re-anchored so its centre projects onto `keypoint`, or the stored geometric
/// patch frame when the observation has no keypoint to anchor on or the
/// keypoint's ray cannot meet the patch (parallel to its plane, behind the
/// camera under any lens model, or pointing away from a direction patch).
pub(super) fn render_patch_frame(
    patch_frame: &OrientedPatch,
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
    keypoint: Option<[f64; 2]>,
) -> OrientedPatch {
    patch_frame.seen_at_keypoint(camera, cam_from_world, keypoint)
}

/// What a track's bitmap is, for the header's patch slot to say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BitmapKind {
    /// The track's patch, the one a commit writes.
    Patch,
    /// The track's patch, kept only until the next render replaces it
    /// (`EditableTrack::bitmap_pending`): no row is scored against it.
    Pending,
    /// A bitmap for judging only (`TrackPayload::bitmap_for_judging`): not
    /// the track's patch, and never committed.
    Judging,
}

impl BitmapKind {
    /// What `track`'s bitmap is; [`Self::Patch`] at the cluster stage.
    pub(super) fn of(track: &EditableTrack) -> Self {
        if track.track().is_some_and(|p| p.bitmap_for_judging) {
            Self::Judging
        } else if track.bitmap_pending() {
            Self::Pending
        } else {
            Self::Patch
        }
    }
}

/// The picture of a track's own patch: the patch bitmap at the track
/// stage ([`crate::patch_pictures::stored_patch_image`]), the template at
/// the cluster stage, `None` where there is neither. A bitmap for judging
/// (`TrackPayload::bitmap_for_judging`) is drawn at a third of its
/// brightness, so it does not pass for the track's patch.
///
/// What the header's patch slot draws, and what the recent items strip draws
/// in each chip, so an item looks the same in both places.
pub(crate) fn track_patch_image(track: &EditableTrack) -> Option<egui::ColorImage> {
    match &track.stage {
        Stage::Track(payload) => {
            let mut image =
                crate::patch_pictures::stored_patch_image(payload.bitmap.as_ref()?.view())?;
            if payload.bitmap_for_judging {
                for pixel in image.pixels_mut() {
                    let [r, g, b, a] = pixel.to_array();
                    *pixel = egui::Color32::from_rgba_unmultiplied(r / 3, g / 3, b / 3, a);
                }
            }
            Some(image)
        }
        Stage::Cluster(payload) => {
            let samples = &payload.template.as_ref()?.samples;
            let shape = samples.shape();
            let grid: Vec<f32> = samples.iter().copied().collect();
            Some(super::tile::color_image(&grid, shape[0], shape[2]))
        }
    }
}
