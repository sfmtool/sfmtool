// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The stored patch bitmap: the render of the point's reference view, and how
//! each of the point's observations scores against it.
//!
//! `specs/core/patch/reference-view.md` § "The stored bitmap" and
//! `specs/core/patch/blur-matched-zncc.md` § "Scores against the stored
//! bitmap" are the design.
//!
//! **The bitmap.** [`render_patch_bitmap`] renders every view's `R×R` tile at
//! its keypoint, through the point's surface where it is measured
//! ([`render_observation_tile`]), runs the reference-view rule over the tiles
//! ([`read_track`]), and stores the picked view's tile as it is: its colour,
//! with alpha `255` on the samples that carry image data and `0` on the rest
//! ([`bitmap_from_tile`]). The bitmap is then exactly the tile the
//! rule read, through the patch re-anchored on the reference observation's
//! keypoint, at the reconstruction's patch resolution, with the sampler the
//! sampler rule picks for that view. Only the tiles are read: no coarser grid,
//! and no pixels of the photograph outside them.
//!
//! Where the rule picks no view, which happens only where no view is eligible
//! (none renders a tile with enough of its samples on the photograph and sees
//! the patch from in front), the point gets no bitmap.
//!
//! **The scores.** [`BitmapScorer`] scores observations' tiles against the
//! bitmap, plain and blur-matched. Only the bitmap is ever blurred: where its
//! self-similarity semi-major axis is shorter than the observation's
//! semi-minor axis, by at least [`DEFAULT_MIN_ELLIPSE_RATIO`], it is blurred
//! to that semi-minor axis, at most
//! [`MAX_MATCHED_LENGTH`](crate::patch::pair_sharpness::MAX_MATCHED_LENGTH)
//! ([`bitmap_blur`]). An observation sharper than the bitmap, or one that
//! does not pass that test, is read plain. The bitmap's blur assessment
//! ([`assess_blur`]) is read at most once, when the first observation needs
//! it. The reference observation's own score is `1` and is not computed
//! ([`score_against_bitmap`]). Alignment never reads these scores' blur: it
//! runs against the bitmap as rendered.

use std::borrow::BorrowMut;

use rayon::prelude::*;

use crate::camera::sampler::{RegionPool, SamplerChoice, ViewRegions};
use crate::camera::PhotographReadError;
use crate::patch::blur_matched::{
    assess_blur, blur_to_length_into, read_tile_ellipse, semi_axes, windowed_zncc, BlurAssessment,
    BlurScratch, TilePlanes,
};
use crate::patch::cloud::{OrientedPatch, PatchCloud};
use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
use crate::patch::normal_refine::{
    grid_bounds, middle_span, window_weights, PatchWindow, ProjectedImage, Support, TileRender,
};
use crate::patch::pair_sharpness::{bitmap_blur, DEFAULT_MIN_ELLIPSE_RATIO};
use crate::patch::reference_view::{
    read_track, render_view_tile_on_surface, tile_semi_axes, ReferenceViewOptions, TileSemiAxes,
    TrackReading, ViewTile,
};
use crate::patch::{check_patch_views, PatchInputError, PatchKernelError};
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::bulk_point_order::BulkPointOrder;
use crate::reconstruction::{PatchSurfaceHeights, PointSet, PointView};
use sfmtool_sfmr_format::{unpack_visibility_bits, PatchSurfaceStatus};

#[cfg(test)]
mod surface_tests;
#[cfg(test)]
mod tests;

/// A point's stored patch bitmap and the view it is the render of.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchBitmap {
    /// The `R·R·4` RGBA texture, row-major.
    pub rgba: Vec<u8>,
    /// The view whose render the bitmap is, as an index into the views it
    /// was rendered from: the reference-view rule's pick.
    pub reference: usize,
}

/// The RGBA bitmap of a view's tile: its colour as rendered, a grey tile's
/// value in all three colour channels, and alpha `255` on the samples that
/// carry image data and `0` on the rest. `R·R·4`, row-major.
///
/// Alpha is the stored bitmap's per-pixel confidence: a sample of the
/// reference view's tile either holds the photograph or does not, and the
/// renderer and the readers of a stored bitmap take a sample whose alpha is 0
/// as carrying no data.
pub fn bitmap_from_tile(tile: &ViewTile) -> Vec<u8> {
    let r = tile.resolution();
    let channels = tile.channels();
    let mut rgba = vec![0u8; r * r * 4];
    for row in 0..r {
        for col in 0..r {
            let k = row * r + col;
            let out = &mut rgba[k * 4..k * 4 + 4];
            for (c, value) in out.iter_mut().take(3).enumerate() {
                *value = tile.samples[[row, col, if channels >= 3 { c } else { 0 }]];
            }
            out[3] = if tile.valid[k] { u8::MAX } else { 0 };
        }
    }
    rgba
}

/// What one observation's render of a measured patch follows: the patch's
/// height field and, per texel, whether that observation sees it.
///
/// In a reconstruction that holds a patch surface, a measured point's stored
/// bitmap is the colour of its surface as the reference observation shows it
/// ([`render_bitmap_on_surface`]), and each of its observations' readings is
/// taken on that observation's tile through the surface
/// ([`render_observation_tile`]): the photograph where each texel's place on
/// the surface projects, with no image data at an excluded texel and at an
/// included texel the observation's visibility bit marks unseen.
#[derive(Debug, Clone, PartialEq)]
pub struct BitmapSurface {
    /// The patch's height field.
    pub heights: PatchSurfaceHeights,
    /// Per texel of the height field's `R × R` grid, row-major: the
    /// observation's visibility bit, whether its photograph shows the patch's
    /// surface there.
    pub visible: Vec<bool>,
}

impl BitmapSurface {
    /// The surface point `p`'s bitmap rendered from observation `observation`
    /// (an index into `point_set`'s tracks) at `resolution` follows
    /// ([`Self::of_observation`]), or `None` where the point is not measured,
    /// as there, or `point_set` holds the surface at another resolution than
    /// `resolution`.
    ///
    /// A bitmap at another resolution is flat because a writer that stores
    /// bitmaps at another resolution than the surface's leaves every patch
    /// unmeasured at it
    /// ([`PointSet::make_patch_surface_unmeasured_at_bitmap_resolution`]),
    /// and an unmeasured patch's bitmap is the flat render.
    pub fn of_point(
        point_set: &PointSet,
        p: usize,
        observation: usize,
        resolution: usize,
    ) -> Option<Self> {
        if point_set.patch_surface()?.resolution != resolution {
            return None;
        }
        Self::of_observation(point_set, p, observation)
    }

    /// [`Self::of_point`] for the point `view` shows of an edited
    /// reconstruction, `observation` an index into its own track
    /// ([`PointView::observations`]): the surface the bitmap rendered from
    /// that observation at `resolution` follows, or `None` where the point is
    /// not measured at `resolution` or `observation` is past the track.
    pub fn of_point_view(
        view: &PointView<'_>,
        observation: usize,
        resolution: usize,
    ) -> Option<Self> {
        if observation >= view.observations().len() {
            return None;
        }
        let (point_set, p) = view.point_set_row();
        let row = point_set.observation_offsets[p] + observation;
        Self::of_point(point_set, p, row, resolution)
    }

    /// The surface observation `observation` (an index into `point_set`'s
    /// tracks) of point `p` sees: the point's height row and the
    /// observation's visibility bits. `None` where the point is not measured:
    /// `point_set` holds no patch surface, the point is unmeasured, or its row
    /// is not one of the surface's. A measured point whose field is flat
    /// (every texel included at height `0`) and whose observation sees every
    /// texel still has its surface: its render through it places every sample
    /// as the flat render does, and is a render through the surface, whose
    /// scores read the surface's weights ([`PatchWindow::for_render`]). A render at another
    /// resolution than the surface's reads it as [`render_observation_tile`]
    /// says.
    pub fn of_observation(point_set: &PointSet, p: usize, observation: usize) -> Option<Self> {
        let heights = Self::measured_heights(point_set, p)?;
        let columns = point_set.patch_surface()?;
        if observation >= columns.visibility_y_x_bits.nrows() {
            return None;
        }
        let r = columns.resolution;
        let bits: Vec<u8> = columns.visibility_y_x_bits.row(observation).to_vec();
        let visible = unpack_visibility_bits(&bits, r * r);
        Some(Self { heights, visible })
    }

    /// The surface a new observation of point `p` sees, one with no
    /// visibility information of its own: the point's height row, with the
    /// default visibility row, every included texel seen
    /// ([`PointSet`]'s rule for an observation an edit adds). `None` where
    /// the point is not measured, as [`Self::of_observation`] says.
    pub fn of_new_observation(point_set: &PointSet, p: usize) -> Option<Self> {
        let heights = Self::measured_heights(point_set, p)?;
        let visible = (0..heights.resolution() * heights.resolution())
            .map(|k| heights.texel_height(k).is_some())
            .collect();
        Some(Self { heights, visible })
    }

    /// Whether sample `k` (row-major) of an `r × r` render through this
    /// surface shows the patch's surface as the observation sees it: the
    /// texel under the sample is included and its visibility bit is `1`. The
    /// texel under it is texel `k` where `r` is the surface's `R`, and
    /// elsewhere the texel nearest the sample's patch coordinates
    /// ([`PatchSurfaceHeights::nearest`]), the texel whose bit
    /// [`render_observation_tile`] reads and whose exclusion
    /// [`WarpMap::from_patch_surface`](crate::camera::WarpMap::from_patch_surface)
    /// leaves the sample off the surface for. `false` where `r` is `0` or `k`
    /// is past the render's last sample.
    pub fn shows_sample(&self, k: usize, r: usize) -> bool {
        self.included_texel_under(k, r)
            .is_some_and(|i| self.visible.get(i).copied().unwrap_or(false))
    }

    /// Whether sample `k` (row-major) of an `r × r` render through this
    /// surface lies on the patch's surface: the texel under it, as
    /// [`Self::shows_sample`] finds it, is included, whatever the
    /// observation's visibility bit there. `false` where `r` is `0` or `k` is
    /// past the render's last sample.
    pub fn includes_sample(&self, k: usize, r: usize) -> bool {
        self.included_texel_under(k, r).is_some()
    }

    /// The texel under sample `k` of an `r × r` render, where it is included.
    fn included_texel_under(&self, k: usize, r: usize) -> Option<usize> {
        if k >= r.saturating_mul(r) {
            return None;
        }
        let texel = if self.heights.resolution() == r {
            Some(k)
        } else {
            let step = 2.0 / r as f64;
            let s = ((k % r) as f64 + 0.5) * step - 1.0;
            let t = 1.0 - ((k / r) as f64 + 0.5) * step;
            self.heights.nearest(s, t)
        };
        texel.filter(|&i| self.heights.texel_height(i).is_some())
    }

    /// Point `p`'s decoded height row, where `point_set` holds a patch
    /// surface and the point is measured.
    fn measured_heights(point_set: &PointSet, p: usize) -> Option<PatchSurfaceHeights> {
        let columns = point_set.patch_surface()?;
        if columns.status_of(p) != Some(PatchSurfaceStatus::Measured)
            || p >= columns.height_codes_y_x.shape()[0]
        {
            return None;
        }
        let codes: Vec<i8> = columns
            .height_codes_y_x
            .slice(ndarray::s![p, .., ..])
            .iter()
            .copied()
            .collect();
        PatchSurfaceHeights::from_codes(&codes, columns.resolution)
    }
}

/// One observation's tile of `patch` from `view` at `keypoint`: the view's
/// tile through `surface`'s heights ([`render_view_tile_on_surface`]), with
/// every sample `surface` marks unseen carrying no image data, as a sample off
/// the photograph does: black in its colour channels and not
/// [`ViewTile::valid`].
///
/// So the tile's valid samples are the samples on the photograph at texels
/// that are included and seen: the samples an observation's readings are
/// taken over. Its coverage is their share of the samples at included texels,
/// since the patch is its included texels: an excluded texel counts against
/// no view, while one the view does not see, or sees off its photograph,
/// counts against it; a surface with no included sample covers nothing. Its
/// Jacobian and sampler are those of the displaced mapping. `None` renders
/// exactly
/// [`render_view_tile`](crate::patch::reference_view::render_view_tile)'s
/// tile, the tile of an unmeasured patch, whose coverage is over every sample.
/// A render at another resolution than the surface's takes, at each sample,
/// the bit of the texel nearest it.
///
/// # Errors
///
/// The [`PhotographReadError`] of a read of the view's photograph that failed.
#[allow(clippy::too_many_arguments)]
pub fn render_observation_tile(
    patch: &OrientedPatch,
    surface: Option<&BitmapSurface>,
    view: &ProjectedImage<'_>,
    regions: &mut ViewRegions<'_>,
    keypoint: Option<[f64; 2]>,
    resolution: usize,
    sampler: SamplerChoice,
    progress: &Progress<'_>,
) -> Result<ViewTile, PhotographReadError> {
    let mut tile = render_view_tile_on_surface(
        patch,
        surface.map(|surface| &surface.heights),
        view,
        regions,
        keypoint,
        resolution,
        sampler,
        progress,
    )?;
    if let Some(surface) = surface {
        let r = tile.resolution();
        let channels = tile.channels();
        for k in 0..r * r {
            if surface.shows_sample(k, r) {
                continue;
            }
            tile.valid[k] = false;
            // The colour channels go black, as off the photograph; the alpha
            // channel of a two- or four-channel tile stays opaque.
            let colour = if channels == 2 { 1 } else { channels.min(3) };
            for c in 0..colour {
                tile.samples[[k / r, k % r, c]] = 0;
            }
        }
        let included = (0..r * r)
            .filter(|&k| surface.includes_sample(k, r))
            .count();
        let valid = tile.valid.iter().filter(|&&v| v).count();
        tile.coverage = if included == 0 {
            0.0
        } else {
            valid as f64 / included as f64
        };
    }
    Ok(tile)
}

/// The stored bitmap of `patch` from `view` at `keypoint`: the view's tile
/// through `surface` ([`render_observation_tile`]) as [`bitmap_from_tile`]
/// stores a tile, so every texel `surface` marks unseen by the view is
/// `[0, 0, 0, 0]`, as a sample off the photograph is.
///
/// `None` renders the flat tile, exactly
/// [`render_view_tile`](crate::patch::reference_view::render_view_tile)
/// followed by [`bitmap_from_tile`], which is the bitmap of an unmeasured patch. At an
/// excluded texel the tile carries no image data, so its alpha is `0`. A
/// render at another resolution than the surface's takes, at each sample, the
/// bit of the texel nearest it.
///
/// # Errors
///
/// The [`PhotographReadError`] of a read of the view's photograph that failed.
#[allow(clippy::too_many_arguments)]
pub fn render_bitmap_on_surface(
    patch: &OrientedPatch,
    surface: Option<&BitmapSurface>,
    view: &ProjectedImage<'_>,
    regions: &mut ViewRegions<'_>,
    keypoint: Option<[f64; 2]>,
    resolution: usize,
    sampler: SamplerChoice,
    progress: &Progress<'_>,
) -> Result<Vec<u8>, PhotographReadError> {
    let tile = render_observation_tile(
        patch, surface, view, regions, keypoint, resolution, sampler, progress,
    )?;
    Ok(bitmap_from_tile(&tile))
}

/// The reference-view rule over one point's views, with the tiles it read
/// ([`render_reference`]).
#[derive(Debug, Clone)]
pub struct ReferenceRender {
    /// Per view: its `R×R` tile at its keypoint, through its surface where
    /// it has one.
    pub tiles: Vec<ViewTile>,
    /// Per view: its tile's self-similarity semi-axes, whole and per cell,
    /// in grid px.
    pub semi_axes: Vec<Option<TileSemiAxes>>,
    /// What the rule read and picked.
    pub reading: TrackReading,
}

/// Render each view in `patch_views` of `patch` at its keypoint and run the
/// reference-view rule over the tiles.
///
/// Each entry of `patch_views` is an image of `views` with what reads its
/// photograph (a [`ViewRegions`] or a mutable reference to one), and
/// `keypoints` is parallel to it, in source-image px; a view with no keypoint
/// is rendered through the patch itself rather than re-anchored.
/// `surface(k)` is the surface the tile of view `k` of `patch_views` follows
/// where the point's patch is measured ([`BitmapSurface`]), `None` for a
/// view whose tile is the flat render; `|_| None` renders every view flat.
/// The tiles are rendered at `resolution` with the sampler `sampler` picks for
/// each view, through its surface ([`render_observation_tile`], which for no
/// surface is
/// [`render_view_tile`](crate::patch::reference_view::render_view_tile)'s
/// tile), each tile's self-similarity read
/// ([`tile_semi_axes`]), and the rule's readings taken across them
/// ([`read_track`]) through the same regions and surfaces, so member
/// coherence's renders for the rule's pair ZNCCs reuse what the tiles read
/// and follow the same surface. The rule so picks among the tiles a measured
/// point's bitmap can be, and its pick's tile is that bitmap. Each render,
/// both the tiles here and the ones member coherence makes, is timed in the detail
/// phase of `progress` named for its sampler (`render bilinear_mip`,
/// `render anisotropic`, ...). The rule runs with `options`.
///
/// # Errors
///
/// [`PatchKernelError::Photograph`] with the error of a read of a view's
/// photograph that failed, and, before reading anything,
/// [`PatchKernelError::Input`] when an image of `patch_views` is past `views`,
/// `keypoints` is not parallel to `patch_views`, or the photographs of the
/// images of `patch_views` differ in channel count, as a grey and a colour
/// photograph do ([`PatchInputError::ChannelCounts`]), since the rule compares
/// the views' tiles with each other.
#[allow(clippy::too_many_arguments)]
pub fn render_reference<'r, 's>(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    patch_views: &mut [(u32, impl BorrowMut<ViewRegions<'r>>)],
    keypoints: &[Option<[f64; 2]>],
    surface: impl Fn(usize) -> Option<&'s BitmapSurface>,
    resolution: u32,
    sampler: SamplerChoice,
    options: &ReferenceViewOptions,
    progress: &Progress<'_>,
) -> Result<ReferenceRender, PatchKernelError> {
    PatchInputError::check_views(patch_views.iter().map(|(v, _)| *v), views.len(), || {
        "patch_views".to_string()
    })?;
    PatchInputError::check_length(
        keypoints.len(),
        patch_views.len(),
        || "keypoints".to_string(),
        || "patch_views".to_string(),
    )?;
    let images: Vec<u32> = patch_views.iter().map(|(v, _)| *v).collect();
    PatchInputError::check_channels(views, &images, || "patch_views".to_string())?;
    let resolution = resolution.max(2) as usize;
    let mut tiles: Vec<ViewTile> = Vec::with_capacity(patch_views.len());
    for (k, ((v, view_regions), &kp)) in patch_views.iter_mut().zip(keypoints).enumerate() {
        progress.check_cancel().map_err(PhotographReadError::from)?;
        tiles.push(render_observation_tile(
            patch,
            surface(k),
            &views[*v as usize],
            view_regions.borrow_mut(),
            kp,
            resolution,
            sampler,
            progress,
        )?);
    }
    // A large tile's render and its self-similarity each take a fraction of a
    // second, so a cancel is looked for at each.
    let mut semi_axes: Vec<Option<TileSemiAxes>> = Vec::with_capacity(tiles.len());
    for tile in &tiles {
        progress.check_cancel().map_err(PhotographReadError::from)?;
        semi_axes.push(tile_semi_axes(tile));
    }
    let refs: Vec<&ViewTile> = tiles.iter().collect();
    let reading = read_track(
        patch,
        views,
        patch_views,
        keypoints,
        &refs,
        &semi_axes,
        &surface,
        sampler,
        options,
        progress,
    )?;
    Ok(ReferenceRender {
        tiles,
        semi_axes,
        reading,
    })
}

/// Render `patch`'s stored bitmap from the views in `patch_views` at `keypoints`: the
/// tile of the view the reference-view rule picks ([`render_reference`],
/// [`bitmap_from_tile`]). `None` with fewer than two views, or where the rule
/// picks none because no view is eligible. `surface(k)` is the surface the
/// tile of view `k` of `patch_views` follows, `None` for a flat tile: each
/// view's tile, and so the bitmap, follows its surface, and the rule picks
/// among those tiles.
///
/// Of `params`, `resolution` and `sampler` shape the tiles and
/// `reference_view` is the rule's options. The views' photographs are read
/// through `pool`, the region pool the caller made for this call, with one
/// [`ViewRegions`] per view. Moves nothing.
///
/// ```no_run
/// # use sfmtool_core::camera::sampler::RegionPool;
/// # use sfmtool_core::patch::cloud::OrientedPatch;
/// # use sfmtool_core::patch::keypoint_subpixel::KeypointSubpixelParams;
/// # use sfmtool_core::patch::normal_refine::ProjectedImage;
/// # use sfmtool_core::patch::stored_bitmap::render_patch_bitmap;
/// # use sfmtool_core::progress::Progress;
/// # fn run(patch: &OrientedPatch, views: &[ProjectedImage<'_>])
/// # -> Result<(), Box<dyn std::error::Error>> {
/// let keypoints = [[812.4, 377.9], [640.2, 301.5], [702.0, 355.1]];
/// let params = KeypointSubpixelParams { resolution: 24, ..Default::default() };
/// let pool = RegionPool::for_kernel_call();
/// if let Some(bitmap) = render_patch_bitmap(
///     patch,
///     views,
///     &pool,
///     &[0, 1, 2],
///     &keypoints,
///     |_| None,
///     &params,
///     &Progress::none(),
/// )? {
///     println!("{} bytes, reference view {}", bitmap.rgba.len(), bitmap.reference);
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`PatchKernelError::Photograph`] with the error of a read of a view's
/// photograph that failed, and, before reading anything,
/// [`PatchKernelError::Input`] when an image of `patch_views` is past `views`,
/// `keypoints` is not parallel to `patch_views`, whatever the count of views,
/// or, with two views or more, the photographs of the images of `patch_views`
/// differ in channel count ([`render_reference`]).
#[allow(clippy::too_many_arguments)]
pub fn render_patch_bitmap<'s>(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    patch_views: &[u32],
    keypoints: &[[f64; 2]],
    surface: impl Fn(usize) -> Option<&'s BitmapSurface>,
    params: &KeypointSubpixelParams,
    progress: &Progress<'_>,
) -> Result<Option<PatchBitmap>, PatchKernelError> {
    check_patch_views(
        views.len(),
        patch_views,
        Some(keypoints.len()),
        "patch_views",
        "keypoints",
        None,
    )?;
    if patch_views.len() < 2 {
        return Ok(None);
    }
    let anchors: Vec<Option<[f64; 2]>> = keypoints.iter().map(|&kp| Some(kp)).collect();
    let mut read_views: Vec<(u32, ViewRegions<'_>)> = patch_views
        .iter()
        .map(|&v| (v, ViewRegions::new(views[v as usize].source, pool)))
        .collect();
    let render = render_reference(
        patch,
        views,
        &mut read_views,
        &anchors,
        surface,
        params.resolution,
        params.sampler,
        &params.reference_view,
        progress,
    )?;
    Ok(render.reading.choice.reference.map(|r| PatchBitmap {
        rgba: bitmap_from_tile(&render.tiles[r]),
        reference: r,
    }))
}

/// The stored bitmap column of a reconstruction's points and the reference
/// observation of each ([`render_patch_cloud_bitmaps`]).
#[derive(Debug, Clone)]
pub struct PatchBitmapColumn {
    /// `(P, R, R, 4)`, one row per point of the reconstruction; a zero row
    /// for a point with no bitmap.
    pub bitmaps: ndarray::Array4<u8>,
    /// Per point, the index of its reference observation within its own
    /// track, `-1` where it has none: the column `tracks/reference_observations`
    /// holds.
    pub reference_observations: Vec<i32>,
}

/// Why [`render_patch_cloud_bitmaps`] or
/// [`read_cloud_observations`](crate::patch::observation_reading::read_cloud_observations)
/// rendered nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CloudRenderError {
    /// The caller asked the render to stop, and it did.
    Cancelled,
    /// A photograph could not be read.
    Photograph(PhotographReadError),
    /// The reconstruction carries no inline keypoints (its observations are
    /// `.sift` feature indexes), so there is no keypoint to render at.
    NoInlineKeypoints,
    /// The cloud has `patches` patches but `point_indexes` point indexes, so
    /// not every patch says which point it is.
    PointIndexes {
        patches: usize,
        point_indexes: usize,
    },
    /// A patch's point index `point_index` is past the reconstruction's
    /// `points`.
    PointOutOfRange { point_index: u32, points: usize },
    /// `views` has `views` entries where the reconstruction has `images`
    /// images.
    ViewCount { views: usize, images: usize },
    /// Point `point_index` has no stored reference observation, so the
    /// reference-view rule picks one among its views, and the views to hand
    /// include image `image`, whose photograph has `channels` channels, and
    /// image `first_image`, its first, whose photograph has `first_channels`:
    /// the rule compares the views' renders with each other, which needs one
    /// channel count.
    ChannelCounts {
        point_index: u32,
        image: u32,
        channels: u32,
        first_image: u32,
        first_channels: u32,
    },
}

impl std::fmt::Display for CloudRenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CloudRenderError::Cancelled => {
                f.write_str("the render was asked to stop before it finished")
            }
            CloudRenderError::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            CloudRenderError::NoInlineKeypoints => f.write_str(
                "the reconstruction has no inline keypoints to render at: its observations \
                 are .sift feature indexes (an embedded_patches reconstruction stores the \
                 keypoints; `sfm xform --to-embedded-patches` makes one)",
            ),
            CloudRenderError::PointIndexes {
                patches,
                point_indexes,
            } => write!(
                f,
                "the patch cloud has {patches} patches but {point_indexes} point indexes, \
                 so not every patch names its point"
            ),
            CloudRenderError::PointOutOfRange {
                point_index,
                points,
            } => write!(
                f,
                "a patch names point {point_index}, out of range for the reconstruction's \
                 {points} points (was the cloud built from a different reconstruction?)"
            ),
            CloudRenderError::ViewCount { views, images } => write!(
                f,
                "{views} views were given for a reconstruction of {images} images; there \
                 must be one per image"
            ),
            CloudRenderError::ChannelCounts {
                point_index,
                image,
                channels,
                first_image,
                first_channels,
            } => write!(
                f,
                "point {point_index} has no reference observation, and its views include \
                 image {image}, whose photograph has {channels} channels, and image \
                 {first_image}, whose photograph has {first_channels}; the reference-view \
                 rule picks among views of one channel count"
            ),
        }
    }
}

impl std::error::Error for CloudRenderError {}

impl From<Cancelled> for CloudRenderError {
    fn from(_: Cancelled) -> Self {
        CloudRenderError::Cancelled
    }
}

/// A cancelled read is the render's own [`CloudRenderError::Cancelled`].
impl From<PhotographReadError> for CloudRenderError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => CloudRenderError::Cancelled,
            e => CloudRenderError::Photograph(e),
        }
    }
}

/// Check the inputs of a whole-cloud render of `views` images against
/// `recon`, and return its inline keypoints. [`render_patch_cloud_bitmaps`]
/// and
/// [`read_cloud_observations`](crate::patch::observation_reading::read_cloud_observations)
/// run this themselves; a caller with costly work to do before either, such
/// as building the image pyramids, can run it first.
///
/// # Errors
///
/// Every [`CloudRenderError`] but [`CloudRenderError::Cancelled`],
/// [`CloudRenderError::Photograph`] and [`CloudRenderError::ChannelCounts`],
/// as those two renders return them; the last needs the views themselves.
pub fn check_cloud_render<'r>(
    cloud: &PatchCloud,
    recon: &'r crate::SfmrReconstruction,
    views: usize,
) -> Result<&'r ndarray::Array2<f32>, CloudRenderError> {
    let keypoints = recon
        .keypoints_xy()
        .ok_or(CloudRenderError::NoInlineKeypoints)?;
    if cloud.point_indexes.len() != cloud.patches.len() {
        return Err(CloudRenderError::PointIndexes {
            patches: cloud.patches.len(),
            point_indexes: cloud.point_indexes.len(),
        });
    }
    let points = recon.point_count();
    if let Some(&point_index) = cloud.point_indexes.iter().find(|&&p| p as usize >= points) {
        return Err(CloudRenderError::PointOutOfRange {
            point_index,
            points,
        });
    }
    if views != recon.image_count() {
        return Err(CloudRenderError::ViewCount {
            views,
            images: recon.image_count(),
        });
    }
    Ok(keypoints)
}

/// What [`render_patch_cloud_bitmaps`] does for a point whose stored
/// reference observation is `-1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnreferencedPoints {
    /// Run the reference-view rule and render its pick, reporting the pick
    /// (a zero row and `-1` where it picks none): what `--add-patch-bitmaps`
    /// and the viewer's display render do.
    Pick,
    /// Render nothing: a zero row and `-1`. For a caller that has bitmaps for
    /// those points already and re-renders only the points with a reference.
    Skip,
}

/// One point's rendered bitmap and the index of its reference observation
/// within its track, `-1` for none.
type RenderedRow = (Vec<u8>, i32);

/// Render the bitmap of every patch of `cloud`, parallel across patches
/// (rayon), each from its point's track in `recon` at the stored
/// per-observation keypoints, from the reference observation `recon` stores
/// for the point where it has one. The patches are taken in the bulk
/// kernels' point order (`BulkPointOrder`: by reference image, then by the
/// reference keypoint's row and column), and each row is written at its
/// point's index, so the order changes no byte.
///
/// A point whose stored reference observation
/// ([`PointSet::reference_observations`](crate::PointSet::reference_observations))
/// is `≥ 0` gets that observation's tile at its keypoint
/// ([`render_bitmap_on_surface`], through the point's surface where it is
/// measured) and keeps the reference: the
/// column says which observation the bitmap is rendered from, so a
/// reconstruction whose bitmaps were dropped renders the same bitmaps again.
/// Where that observation's photograph is not to hand, the point gets a zero
/// row and still keeps its reference, rather than a render of some other
/// observation. Only a point at `-1` runs the reference-view rule
/// ([`render_patch_bitmap`]) and gets the rule's pick, and only with
/// [`UnreferencedPoints::Pick`]; with [`UnreferencedPoints::Skip`] it gets a
/// zero row and `-1`.
///
/// `views` holds one entry per image of `recon`. A `None` entry is an image
/// whose photograph is not to hand, and it is left out of every patch's view
/// set rather than failing the call. Each point's reference is reported as
/// the index of that observation within the point's track, so the column is
/// what `tracks/reference_observations` holds. A point with no patch in
/// `cloud` (a zero patch frame) gets a zero row and keeps the reference `recon`
/// stores for it, since the observation is still in its track; a point at `-1`
/// left with no bitmap, because it has fewer than two views to hand or the rule
/// finds no eligible view, gets a zero row and `-1`. The photographs are read
/// through `pool`, the region pool the caller made for this call, with one
/// [`ViewRegions`] per view of the patch being rendered. `progress` receives a
/// `patches` count about every hundredth of the way through, the counts never
/// decreasing whichever worker reaches a step first, and is polled for
/// cancellation before each patch.
///
/// # Errors
///
/// [`CloudRenderError::Cancelled`] when `progress` was cancelled before every
/// patch was rendered, and [`CloudRenderError::Photograph`] when a read of a
/// photograph failed. Before rendering anything, the other
/// [`CloudRenderError`]s when `recon` carries no inline keypoints, a patch of
/// `cloud` has no point index or one out of range for `recon`, `views` does
/// not hold one entry per image of `recon`, or, with
/// [`UnreferencedPoints::Pick`], the photographs to hand of a point at `-1`
/// differ in channel count, as a grey and a colour photograph do
/// ([`CloudRenderError::ChannelCounts`]), since the rule compares them.
#[allow(clippy::too_many_arguments)]
pub fn render_patch_cloud_bitmaps(
    cloud: &PatchCloud,
    recon: &crate::SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    params: &KeypointSubpixelParams,
    unreferenced: UnreferencedPoints,
    progress: &Progress<'_>,
) -> Result<PatchBitmapColumn, CloudRenderError> {
    let order = BulkPointOrder::of_points(&recon.point_set, &cloud.point_indexes);
    render_patch_cloud_bitmaps_in(
        cloud,
        recon,
        views,
        pool,
        params,
        unreferenced,
        &order,
        progress,
    )
}

/// [`render_patch_cloud_bitmaps`] taking the patches in `order`, positions
/// within `cloud`'s patches; a test passes the order of the patches' indexes,
/// which is the order the render took before it took the bulk kernels'.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_patch_cloud_bitmaps_in(
    cloud: &PatchCloud,
    recon: &crate::SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    params: &KeypointSubpixelParams,
    unreferenced: UnreferencedPoints,
    order: &BulkPointOrder,
    progress: &Progress<'_>,
) -> Result<PatchBitmapColumn, CloudRenderError> {
    let keypoints_xy = check_cloud_render(cloud, recon, views.len())?;
    let resolution = params.resolution.max(2) as usize;
    let point_count = recon.point_count();
    let offsets = &recon.point_set.observation_offsets;
    let tracks = &recon.point_set.tracks;
    let stored_references = recon.point_set.reference_observations.as_deref();
    // The views that are to hand, packed, and where each image's view went.
    let mut present: Vec<ProjectedImage<'_>> = Vec::with_capacity(views.len());
    let mut slot: Vec<Option<u32>> = Vec::with_capacity(views.len());
    for view in views {
        slot.push(view.as_ref().map(|view| {
            present.push(*view);
            (present.len() - 1) as u32
        }));
    }
    // The stored reference of point `p`, where it names one of the point's
    // observations.
    let stored_of = |p: usize| {
        stored_references
            .and_then(|references| references.get(p))
            .and_then(|&r| usize::try_from(r).ok())
            .filter(|&r| r < offsets[p + 1] - offsets[p])
    };
    // The rule compares a point's views with each other, so a point it runs
    // on must have views of one channel count.
    if unreferenced == UnreferencedPoints::Pick {
        let channels = |image: u32| views[image as usize].as_ref().map(|v| v.source.channels());
        for &point_index in &cloud.point_indexes {
            let p = point_index as usize;
            if stored_of(p).is_some() {
                continue;
            }
            let mut seen = (offsets[p]..offsets[p + 1])
                .map(|j| tracks[j].image_index)
                .filter_map(|image| Some((image, channels(image)?)));
            let Some((first_image, first_channels)) = seen.next() else {
                continue;
            };
            if let Some((image, channels)) = seen.find(|&(_, c)| c != first_channels) {
                return Err(CloudRenderError::ChannelCounts {
                    point_index,
                    image,
                    channels,
                    first_image,
                    first_channels,
                });
            }
        }
    }
    let counter = super::PatchCounter::new(cloud.patches.len(), "patches", progress);
    let rendered: Vec<Result<(usize, Option<RenderedRow>), PhotographReadError>> = order
        .positions()
        .par_iter()
        .map(|&i| {
            let patch = cloud.patch(i);
            let p = cloud.point_indexes[i] as usize;
            if progress.is_cancelled() {
                return Ok((p, None));
            }
            let mut patch_views: Vec<u32> = Vec::new();
            let mut keypoints: Vec<[f64; 2]> = Vec::new();
            // The position within the point's track of each view in the set.
            let mut within: Vec<usize> = Vec::new();
            for (k, j) in (offsets[p]..offsets[p + 1]).enumerate() {
                let Some(view) = slot[tracks[j].image_index as usize] else {
                    continue;
                };
                patch_views.push(view);
                keypoints.push([
                    f64::from(keypoints_xy[[j, 0]]),
                    f64::from(keypoints_xy[[j, 1]]),
                ]);
                within.push(k);
            }
            let stored = stored_of(p);
            // The surface the bitmap rendered from the view at position `i`
            // of the set follows, where the point's patch is measured.
            let surface = |i: usize| {
                BitmapSurface::of_point(&recon.point_set, p, offsets[p] + within[i], resolution)
            };
            // That view's bitmap, through the surface.
            let render = |i: usize, surface: Option<&BitmapSurface>| {
                let view = &present[patch_views[i] as usize];
                render_bitmap_on_surface(
                    patch,
                    surface,
                    view,
                    &mut ViewRegions::new(view.source, pool),
                    Some(keypoints[i]),
                    resolution,
                    params.sampler,
                    progress,
                )
            };
            let bitmap = match stored {
                // Its tile, where its photograph is to hand; otherwise no
                // bitmap (an empty row), and the reference stands.
                Some(r) => Some(match within.iter().position(|&k| k == r) {
                    Some(i) => (render(i, surface(i).as_ref())?, r as i32),
                    None => (Vec::new(), r as i32),
                }),
                None if unreferenced == UnreferencedPoints::Skip => None,
                // The rule reads each view's tile through the surface it
                // follows, so a measured patch's bitmap is its pick's tile
                // through the surface, as for a stored reference.
                None => {
                    let surfaces: Vec<Option<BitmapSurface>> =
                        (0..patch_views.len()).map(surface).collect();
                    render_patch_bitmap(
                        patch,
                        &present,
                        pool,
                        &patch_views,
                        &keypoints,
                        |k| surfaces[k].as_ref(),
                        params,
                        progress,
                    )
                    .map_err(|e| {
                        e.expect_photograph(
                            "each view is an image of `present` with its keypoint beside it, \
                             and the point's views were checked for one channel count",
                        )
                    })?
                    .map(|b| (b.rgba, within[b.reference] as i32))
                }
            };
            counter.finished();
            Ok((p, bitmap))
        })
        .collect();
    progress.check_cancel()?;
    // Back in the cloud's order, so the error is the first patch's that
    // failed, as in a loop over the patches by index.
    let rendered = order
        .restore(rendered)
        .into_iter()
        .collect::<Result<Vec<_>, PhotographReadError>>()?;
    let mut bitmaps = ndarray::Array4::<u8>::zeros((point_count, resolution, resolution, 4));
    // A point the cloud has no patch for keeps the reference it stores.
    let mut reference_observations = match stored_references {
        Some(stored) if stored.len() == point_count => stored.to_vec(),
        _ => vec![-1i32; point_count],
    };
    let row_len = resolution * resolution * 4;
    let flat = bitmaps
        .as_slice_mut()
        .expect("a freshly allocated array is contiguous");
    for (p, bitmap) in rendered {
        if let Some((rgba, reference)) = bitmap {
            if !rgba.is_empty() {
                flat[p * row_len..(p + 1) * row_len].copy_from_slice(&rgba);
            }
            reference_observations[p] = reference;
        }
    }
    Ok(PatchBitmapColumn {
        bitmaps,
        reference_observations,
    })
}

/// The colour planes of an `R·R·4` RGBA bitmap, its samples whose alpha is
/// above 0 flagged as carrying data: what [`BitmapScorer`] reads a stored
/// bitmap as.
///
/// # Errors
///
/// [`PatchInputError::BitmapSize`] when `rgba` does not hold `R·R·4` values
/// for `R` = `resolution`.
pub fn bitmap_planes(rgba: &[u8], resolution: usize) -> Result<TilePlanes, PatchInputError> {
    let texels = resolution.checked_mul(resolution);
    if texels.and_then(|n| n.checked_mul(4)) != Some(rgba.len()) {
        return Err(PatchInputError::BitmapSize {
            argument: "rgba".to_string(),
            len: rgba.len(),
            resolution,
        });
    }
    let data: Vec<bool> = (0..resolution * resolution)
        .map(|p| texel_has_colour(rgba, p))
        .collect();
    Ok(TilePlanes::from_interleaved(rgba, resolution, 4, &data))
}

/// Whether texel `p` (row-major) of an `R×R` RGBA bitmap carries colour: its
/// alpha is above `0`. A texel whose alpha is `0` carries no colour, whatever
/// its colour bytes hold (`specs/formats/sfmr-file-format.md`, the bitmaps'
/// entry), so no reader of a stored bitmap reads them. Its callers pass a
/// texel of a bitmap they have checked is `R×R×4`.
pub(in crate::patch) fn texel_has_colour(rgba: &[u8], p: usize) -> bool {
    rgba[p * 4 + 3] > 0
}

/// Whether every texel of `support` carries colour in the `R×R` RGBA bitmap
/// `rgba` ([`texel_has_colour`]). A kernel that reads a bitmap over the
/// whole window where this holds, and over its texels with colour where it
/// does not, reads the same samples either way.
pub(in crate::patch) fn colours_whole_support(rgba: &[u8], support: &Support) -> bool {
    support.pixels.iter().all(|&p| texel_has_colour(rgba, p))
}

/// The colour planes of a stored bitmap as a track holds it, `(R, R,
/// channels)`: one channel grey, two grey and alpha, three RGB, four RGB and
/// alpha, a sample whose alpha is `0` carrying no data. `None` for a bitmap
/// that is not square or has no channels.
///
/// What the bench scores every row against ([`BitmapScorer`]), and what a
/// display of the bitmap as blurred for a row blurs, so the picture is the
/// tile the score read.
pub fn stored_bitmap_planes(bitmap: ndarray::ArrayView3<'_, u8>) -> Option<TilePlanes> {
    let [rows, cols, channels] = [bitmap.shape()[0], bitmap.shape()[1], bitmap.shape()[2]];
    if rows != cols || rows == 0 || channels == 0 {
        return None;
    }
    let samples: Vec<u8> = bitmap.iter().copied().collect();
    let data: Vec<bool> = if channels == 2 || channels == 4 {
        samples
            .chunks_exact(channels)
            .map(|p| p[channels - 1] > 0)
            .collect()
    } else {
        vec![true; rows * cols]
    };
    Some(TilePlanes::from_interleaved(
        &samples, rows, channels, &data,
    ))
}

/// One observation's scores against the point's stored bitmap
/// ([`BitmapScorer::score`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BitmapScore {
    /// The **plain score**: the windowed ZNCC of the observation's tile with
    /// the bitmap as stored, over the samples with data in both
    /// ([`windowed_zncc`]); `NaN` where it cannot be read.
    pub plain_zncc: f64,
    /// The **middle score**: [`Self::plain_zncc`] read over only the middle
    /// square of the tile (the rows and columns `R/4 .. R - R/4`), with the
    /// same window weights; `NaN` where it cannot be read.
    pub plain_zncc_middle: f64,
    /// The **score grid**: the ZNCC of the observation's tile with the bitmap
    /// as stored over each cell of a three-by-three split of the tile (rows
    /// and columns cut at `R/3` and `R - R/3`), every sample with data in both
    /// weighted equally, `grid[row][col]` from the top-left cell; `NaN` in a
    /// cell that cannot be read.
    pub plain_zncc_grid: [[f64; 3]; 3],
    /// The **blur-matched score**: [`Self::plain_zncc`] after the bitmap is
    /// blurred to the observation's sharpness, where [`bitmap_blur`] says to
    /// blur it; equal to [`Self::plain_zncc`] where the pair is read plain.
    pub blur_matched_zncc: f64,
    /// [`Self::plain_zncc_middle`] against the same blurred bitmap as
    /// [`Self::blur_matched_zncc`]; equal to the plain middle score where the
    /// pair is read plain.
    pub blur_matched_zncc_middle: f64,
    /// [`Self::plain_zncc_grid`] against the same blurred bitmap as
    /// [`Self::blur_matched_zncc`]; equal to the plain grid where the pair is
    /// read plain.
    pub blur_matched_zncc_grid: [[f64; 3]; 3],
    /// The width of the round blur the bitmap was blurred by, in grid px; `0`
    /// where the pair was read plain.
    pub blur_sigma: f64,
    /// Whether the observation's tile is sharper than the bitmap along every
    /// direction: its self-similarity semi-major axis is shorter than the
    /// bitmap's semi-minor axis. Such a pair is read plain, neither tile
    /// blurred; the observation is a candidate to replace the reference.
    pub sharper_than_bitmap: bool,
}

/// Scores observations against one stored bitmap, plain and blur-matched,
/// blurring only the bitmap.
///
/// It holds the bitmap's planes, its self-similarity ellipse read once, and
/// its blur assessment, read at most once, when the first observation needs
/// the bitmap blurred. Every score reads its width off that one assessment.
pub struct BitmapScorer<'a> {
    bitmap: &'a TilePlanes,
    ellipse: Option<[[f64; 2]; 2]>,
    /// `None` until read; then the assessment, or `None` where it could not
    /// be read.
    assessment: Option<Option<BlurAssessment>>,
    weights: Vec<f64>,
    /// The render the weights are for: [`Self::score_tile`] checks each tile
    /// against it.
    render: TileRender,
    /// `weights` with every sample outside the middle square at `0`.
    middle_weights: Vec<f64>,
    /// Per cell of the three-by-three split, `1` on the cell's samples and `0`
    /// elsewhere.
    cell_weights: [[Vec<f64>; 3]; 3],
    scratch: BlurScratch,
    blurred: TilePlanes,
}

impl<'a> BitmapScorer<'a> {
    /// A scorer for `bitmap` ([`bitmap_planes`]), the pairs read over
    /// `window`, for renders on the flat square. The bitmap's self-similarity
    /// ellipse is read here ([`read_tile_ellipse`]).
    pub fn new(bitmap: &'a TilePlanes, window: PatchWindow) -> Self {
        Self::for_render(bitmap, window, TileRender::FlatSquare)
    }

    /// [`Self::new`] for a bitmap and tiles rendered as `render`, the pairs
    /// read with `window.for_render(render)`'s weights
    /// ([`PatchWindow::for_render`]): `render` is through the surface only
    /// where the bitmap and every tile scored are.
    pub fn for_render(bitmap: &'a TilePlanes, window: PatchWindow, render: TileRender) -> Self {
        let ellipse = read_tile_ellipse(&bitmap.values, bitmap.channels, bitmap.side, &bitmap.data);
        let side = bitmap.side;
        let weights = window_weights(window.for_render(render), side as u32);
        let middle = middle_span(side as u32);
        let middle_weights = weights
            .iter()
            .enumerate()
            .map(|(k, &w)| {
                if middle.contains(&(k / side)) && middle.contains(&(k % side)) {
                    w
                } else {
                    0.0
                }
            })
            .collect();
        let bounds = grid_bounds(side as u32);
        let cell_weights = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                (0..side * side)
                    .map(|k| {
                        let inside = (bounds[i]..bounds[i + 1]).contains(&(k / side))
                            && (bounds[j]..bounds[j + 1]).contains(&(k % side));
                        f64::from(u8::from(inside))
                    })
                    .collect()
            })
        });
        Self {
            bitmap,
            ellipse,
            assessment: None,
            weights,
            render,
            middle_weights,
            cell_weights,
            scratch: BlurScratch::default(),
            blurred: TilePlanes::default(),
        }
    }

    /// The bitmap's self-similarity semi-axes `[major, minor]`, in grid px,
    /// where its ellipse could be read.
    pub fn bitmap_semi_axes(&self) -> Option<[f64; 2]> {
        self.ellipse.as_ref().map(semi_axes)
    }

    /// The bitmap's blur assessment, where one has been read.
    pub fn assessment(&self) -> Option<&BlurAssessment> {
        self.assessment.as_ref().and_then(Option::as_ref)
    }

    /// [`Self::score`] of `tile`'s planes, which first checks, in a debug
    /// build, that the scorer's weights may read the tile: a tile on the flat
    /// square is never scored with the weights of renders through the surface.
    ///
    /// # Errors
    ///
    /// [`PatchInputError::TileSide`] when `tile` is not the bitmap's side.
    pub fn score_tile(
        &mut self,
        tile: &ViewTile,
        ellipse: Option<[[f64; 2]; 2]>,
    ) -> Result<BitmapScore, PatchInputError> {
        self.render.debug_assert_weights(tile.render);
        let planes = tile.planes();
        self.check_side(&planes, || "tile".to_string())?;
        Ok(self.score_checked(&planes, ellipse))
    }

    /// Score `observation`'s tile against the bitmap: the whole tile, its
    /// middle square and its nine cells, plain and blur-matched. `ellipse` is the
    /// observation tile's self-similarity ellipse matrix in grid px²; `None`
    /// reads it here ([`read_tile_ellipse`]).
    ///
    /// The pair is blur-matched where [`bitmap_blur`] finds the bitmap sharper
    /// than the observation along every direction by at least
    /// [`DEFAULT_MIN_ELLIPSE_RATIO`]: the bitmap is blurred by the width its
    /// assessment gives to reach the observation's semi-minor axis, at most
    /// 2 grid px, and correlated with the observation's tile as rendered.
    /// The middle and the nine cells are read against the same blurred
    /// bitmap. Otherwise every blur-matched reading is the plain one.
    ///
    /// # Errors
    ///
    /// [`PatchInputError::TileSide`] when the observation's tile is not the
    /// bitmap's side.
    pub fn score(
        &mut self,
        observation: &TilePlanes,
        ellipse: Option<[[f64; 2]; 2]>,
    ) -> Result<BitmapScore, PatchInputError> {
        self.check_side(observation, || "observation".to_string())?;
        Ok(self.score_checked(observation, ellipse))
    }

    /// [`PatchInputError::TileSide`], naming the tile `argument()`, where
    /// `observation` is not the bitmap's side.
    fn check_side(
        &self,
        observation: &TilePlanes,
        argument: impl FnOnce() -> String,
    ) -> Result<(), PatchInputError> {
        if observation.side == self.bitmap.side {
            Ok(())
        } else {
            Err(PatchInputError::TileSide {
                argument: argument(),
                side: observation.side,
                bitmap_side: self.bitmap.side,
            })
        }
    }

    /// [`Self::score`] of a tile [`Self::check_side`] passed.
    fn score_checked(
        &mut self,
        observation: &TilePlanes,
        ellipse: Option<[[f64; 2]; 2]>,
    ) -> BitmapScore {
        let plain_zncc = windowed_zncc(self.bitmap, observation, &self.weights);
        let ellipse = ellipse.or_else(|| {
            read_tile_ellipse(
                &observation.values,
                observation.channels,
                observation.side,
                &observation.data,
            )
        });
        let sharper_than_bitmap = match (self.bitmap_semi_axes(), ellipse.as_ref()) {
            (Some([_, bitmap_minor]), Some(e)) => semi_axes(e)[0] < bitmap_minor,
            _ => false,
        };
        let plain_zncc_middle = windowed_zncc(self.bitmap, observation, &self.middle_weights);
        let plain_zncc_grid = self.read_grid(self.bitmap, observation);
        let plain = BitmapScore {
            plain_zncc,
            plain_zncc_middle,
            plain_zncc_grid,
            blur_matched_zncc: plain_zncc,
            blur_matched_zncc_middle: plain_zncc_middle,
            blur_matched_zncc_grid: plain_zncc_grid,
            blur_sigma: 0.0,
            sharper_than_bitmap,
        };
        let (Some(bitmap_ellipse), Some(e)) = (self.ellipse, ellipse) else {
            return plain;
        };
        let Some(blur) = bitmap_blur(&bitmap_ellipse, &e, DEFAULT_MIN_ELLIPSE_RATIO) else {
            return plain;
        };
        if self.assessment.is_none() {
            let bitmap = self.bitmap;
            let read = |values: &[f32]| {
                read_tile_ellipse(values, bitmap.channels, bitmap.side, &bitmap.data)
            };
            self.assessment = Some(assess_blur(
                bitmap,
                &bitmap_ellipse,
                read,
                &mut self.scratch,
            ));
        }
        let Some(assessment) = self.assessment.as_ref().and_then(Option::as_ref) else {
            return plain;
        };
        let Some(sigma) = blur_to_length_into(
            self.bitmap,
            assessment,
            blur.target,
            &mut self.blurred,
            &mut self.scratch,
        ) else {
            return plain;
        };
        if sigma <= 0.0 {
            return plain;
        }
        let blurred = &self.blurred;
        BitmapScore {
            blur_matched_zncc: windowed_zncc(blurred, observation, &self.weights),
            blur_matched_zncc_middle: windowed_zncc(blurred, observation, &self.middle_weights),
            blur_matched_zncc_grid: self.read_grid(blurred, observation),
            blur_sigma: sigma,
            ..plain
        }
    }

    /// The ZNCC of `observation` with `bitmap` over each cell of the
    /// three-by-three split.
    fn read_grid(&self, bitmap: &TilePlanes, observation: &TilePlanes) -> [[f64; 3]; 3] {
        self.cell_weights.each_ref().map(|row| {
            row.each_ref()
                .map(|w| windowed_zncc(bitmap, observation, w))
        })
    }
}

/// Score each of `observations` against `bitmap` ([`BitmapScorer`]), over
/// `window`, `ellipses[v]` observation `v`'s self-similarity ellipse matrix
/// (`None` reads it). The observation `reference` names, whose render the
/// bitmap is, gets `None`: its score is `1` and is not computed.
///
/// ```
/// use sfmtool_core::patch::blur_matched::TilePlanes;
/// use sfmtool_core::patch::normal_refine::PatchWindow;
/// use sfmtool_core::patch::stored_bitmap::score_against_bitmap;
///
/// let side = 24;
/// let tile = |seed: usize| TilePlanes {
///     values: (0..side * side)
///         .map(|k| (((k + seed) * 7919) % 251) as f32)
///         .collect(),
///     data: vec![true; side * side],
///     side,
///     channels: 1,
/// };
/// let (bitmap, other) = (tile(0), tile(0));
/// let scores = score_against_bitmap(
///     &bitmap,
///     &[&bitmap, &other],
///     &[None, None],
///     Some(0),
///     PatchWindow::GaussianDisk { sigma: 0.6 },
/// )
/// .unwrap();
/// assert!(scores[0].is_none());
/// assert!((scores[1].unwrap().plain_zncc - 1.0).abs() < 1e-9);
/// ```
///
/// # Errors
///
/// Before scoring anything, [`PatchInputError::Length`] when `ellipses` is not
/// parallel to `observations`, and [`PatchInputError::TileSide`] when a tile
/// is not the bitmap's side.
pub fn score_against_bitmap(
    bitmap: &TilePlanes,
    observations: &[&TilePlanes],
    ellipses: &[Option<[[f64; 2]; 2]>],
    reference: Option<usize>,
    window: PatchWindow,
) -> Result<Vec<Option<BitmapScore>>, PatchInputError> {
    PatchInputError::check_length(
        ellipses.len(),
        observations.len(),
        || "ellipses".to_string(),
        || "observations".to_string(),
    )?;
    let mut scorer = BitmapScorer::new(bitmap, window);
    for (v, observation) in observations.iter().enumerate() {
        scorer.check_side(observation, || format!("observations[{v}]"))?;
    }
    Ok(observations
        .iter()
        .zip(ellipses)
        .enumerate()
        .map(|(v, (observation, ellipse))| {
            (Some(v) != reference).then(|| scorer.score_checked(observation, *ellipse))
        })
        .collect())
}
