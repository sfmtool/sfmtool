// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The per-observation tile the table draws: what one sighting of the track
//! actually looks like.
//!
//! The tile is the column the numbers beside it are about. A ZNCC of 0.42 is a
//! number; the tile that produced it is the thing a person can judge, and the
//! whole reason the bench exists is that a person judges.
//!
//! Which picture it is follows the stage, because the two stages register
//! different things:
//!
//! - At the **track stage** it is the patch re-rendered from this
//!   observation's own view, re-anchored where the observation sits -- through
//!   [`super::patch::patch_color_image`], the one warp the body draws every
//!   track-stage tile with, whichever mode it is in. Where the track's tiles
//!   follow a measured patch surface (`RenderSurface`, the bench's own rule),
//!   the warp follows the surface and the texels the view does not show of it
//!   have no colour, so the tile is the one the row's readings were taken on
//! - At the **cluster stage** there is no surface, so it is the observation's
//!   own grid: the `R x R` samples the refinement kernel reads at that place
//!   and its shape, through the kernel's own sampler
//!   (`sfmtool_core::patch::cluster_refine::sample_member_grid`, read through
//!   `sample_source_member_grid`), which is what makes the picture the thing
//!   the ZNCC beside it was computed over rather than a second opinion about
//!   it.
//!
//! Either picture reads only the region of the photograph its samples take,
//! through the panel's region pool, and draws the pixels the whole pyramid
//! gives.
//!
//! **Where the observation sits is [`crate::bench::observation_site`]'s**, at
//! either stage: the keypoint a reading wrote, else the refined cluster
//! position, else the seed the step that proposed it left. A candidate a
//! descriptor search has just added has only that seed, and the tile is the
//! whole of what says whether the search found the right surface -- so it is
//! cut around the seed rather than left blank, or, at the track stage, cut
//! around wherever the bare projection of the point happens to land.
//!
//! **Hovering a tile shows it in context** ([`context()`]): the same picture
//! over [`CONTEXT_FACTOR`] times the patch's width, at the tile's own sampling,
//! so the tile is the middle of it texel for texel. Around a tile that follows
//! a patch surface the picture is the patch's plane continued, since the
//! surface covers only the patch's square. With it come the places the hover
//! view draws over the picture: the patch's box, the keypoint, and, at the
//! track stage, where the track's point projects, which is the other end of
//! the row's reprojection error.
//!
//! **The *Zoom* column reads the patch's warp without drawing it**
//! ([`patch_jacobian`]): the Jacobian at the centre of the same warp, from the
//! same patch re-anchored on the same place, camera and pose, read by core's
//! `patch_grid_jacobian` with no photograph in it, on the patch grid at the
//! reconstruction's patch resolution `R` ([`crate::bench::patch_resolution`])
//! rather than at the tile's display resolution. So the column and
//! `get_bench_track` give the same numbers whether or not the photograph has
//! been decoded, and whether or not the tile's middle is on it, in the grid
//! px the shift and the self-similarity radius are stated in.
//!
//! The tile and its hover view are rendered at display resolutions
//! ([`super::patch::PATCH_RES`], and [`CONTEXT_FACTOR`] times it), which only
//! decide how many texels are drawn: no number in a cell, a caption or a
//! report is read from them. **Which sampler draws them** is decided at `R`,
//! not at the display resolution ([`tile_sampler`]): the sampler rule applied
//! to the same Jacobian the *Zoom* column reads, so a view is drawn with the
//! sampler the bench's kernels render it with.
//!
//! **With *Colour Correction* ticked a track-stage row of a calibrated image
//! is drawn in the reference photograph's colours** ([`corrected_image`],
//! [`corrected_context`]): the same picture, each texel mapped into the common
//! colour space through the row's photograph's colour record by core's
//! `tile_in_common_colour` at the photograph position the texel was read at
//! (`view_tile_sample_positions` of the same warp), which applies the
//! response of the row's camera, then taken out of it through the reference
//! photograph's colour record where the reference view reads the same texel
//! ([`ReferenceColour`]) by core's `PhotographColourRecord::from_common_linear`,
//! which encodes it through the response of the reference photograph's
//! camera, and rounded and clamped to `0 ..= 255`. With *View Direction*
//! ticked too, the light between the two steps is multiplied by what the
//! track's view-direction term says of the row's direction and the
//! reference's ([`Correction::light_gain`]). No reading is taken on it.

use std::borrow::Cow;

use nalgebra::Vector3;
use sfmtool_core::bench::{EditableTrack, RenderSurface, Stage};
use sfmtool_core::camera::sampler::{RegionPool, Sampler, ViewRegions};
use sfmtool_core::camera::warp_map::patch_surface_grid_jacobian;
use sfmtool_core::camera::{CameraIntrinsics, PhotographReadError, TiledPhotograph};
use sfmtool_core::geometry::RigidTransform;
use sfmtool_core::patch::cloud::{OrientedPatch, SurfaceSide};
use sfmtool_core::patch::cluster_refine::{sample_source_member_grid, ClusterRefineParams};
use sfmtool_core::patch::normal_refine::TileRender;
use sfmtool_core::patch::reference_view::{view_tile_sample_positions, ViewTile};
use sfmtool_core::patch::stored_bitmap::BitmapSurface;
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::colour_model::{tile_in_common_colour, PhotographColourRecord};
use sfmtool_core::reconstruction::PatchSurfaceHeights;
use sfmtool_core::SfmrReconstruction;

use super::patch::PatchJacobian;
use crate::patch_pictures::marks::{
    paint_marks, projection_bullet, ProjectionOf, CONTEXT_FACTOR, CONTEXT_HOVER_SIDE,
};

/// The tile for one observation, uploaded, or `None` when [`image()`] had
/// nothing to render.
#[allow(clippy::too_many_arguments)]
pub(super) fn render(
    ctx: &egui::Context,
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
    src: &TiledPhotograph,
    pool: &RegionPool,
    name: String,
) -> Result<Option<egui::TextureHandle>, PhotographReadError> {
    let tile = image(recon, track, observation, surface, src, pool)?;
    Ok(tile.map(|tile| ctx.load_texture(name, tile, egui::TextureOptions::NEAREST)))
}

/// The surface `track`'s track-stage tiles follow in `recon`: the bench's own
/// rule (`RenderSurface::of_track`) at `recon`'s patch resolution `R`
/// ([`crate::bench::patch_resolution`]), the resolution the evaluation renders
/// and reads the rows at, so a row's tile follows the surface exactly where
/// its readings do. `None` where every tile is the flat square's: a track
/// that carries no measured surface, or a node that holds no patch surfaces
/// at `R`. Built once per track and passed to [`image()`] and [`context()`].
pub(crate) fn render_surface(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
) -> Option<RenderSurface> {
    RenderSurface::of_track(track, recon, crate::bench::patch_resolution(recon) as usize)
}

/// What one row's tile follows: `surface`'s view from the row's image
/// (`RenderSurface::of_image`), or `None` where the track carries no measured
/// surface and the tile is the flat square's.
fn row_surface(
    surface: Option<&RenderSurface>,
    track: &EditableTrack,
    observation: usize,
) -> Option<BitmapSurface> {
    let image = track.observations.get(observation)?.image;
    Some(surface?.of_image(image))
}

/// The Jacobian at the centre of one observation's track-stage tile, in
/// photograph pixels per patch-grid px, without the photograph: core's
/// `patch_surface_grid_jacobian` of the patch re-anchored where the
/// observation sits ([`super::patch::render_patch_frame`]), the patch frame
/// [`image()`] renders the tile through, through the row's view of `surface`
/// ([`render_surface`]) where the tile follows it, on a grid of `recon`'s
/// patch resolution `R` ([`crate::bench::patch_resolution`]). Through no
/// surface it is `patch_grid_jacobian`'s, the flat square's. So it is the
/// Jacobian of the map the tile is rendered through, and the one the bench's
/// evaluation reads the row's zoom from. What the *Zoom* cell prints the zoom
/// of and the *Zoom* column orders by, and what `get_bench_track` reports for
/// the row as `patch_jacobian`. The tile's display resolution
/// [`super::patch::PATCH_RES`] does not enter it.
///
/// Geometry alone: a tile whose middle is off the photograph still has one.
/// `None` in each case where there is no warp: a row at the cluster stage,
/// whose tile is the refinement kernel's grid rather than a warp; a
/// track-stage track with no patch yet; an observation with nothing saying
/// where it sits; and a patch whose centre does not project, behind the
/// camera or outside the camera model's domain.
pub(crate) fn patch_jacobian(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
) -> Option<PatchJacobian> {
    let (patch_frame, camera, pose, keypoint) = track_tile_geometry(recon, track, observation)?;
    let anchored = super::patch::render_patch_frame(patch_frame, &camera, &pose, Some(keypoint));
    let resolution = crate::bench::patch_resolution(recon) as usize;
    let row_surface = row_surface(surface, track, observation);
    patch_surface_grid_jacobian(
        &anchored,
        row_surface.as_ref().map(|surface| &surface.heights),
        &camera,
        &pose,
        resolution,
    )
    .map(PatchJacobian)
}

/// The sampler one observation's track-stage tile is rendered with: the
/// sampler rule applied to [`patch_jacobian`] through `surface`, the choice
/// the bench's kernels make for the same view rendered through the same
/// surface, or [`super::patch::FALLBACK_SAMPLER`] where there is no Jacobian.
/// The hover view's flat picture around the tile chooses through no surface,
/// as it is rendered on the flat plane.
pub(crate) fn tile_sampler(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
) -> Sampler {
    patch_jacobian(recon, track, observation, surface)
        .map_or(super::patch::FALLBACK_SAMPLER, |jacobian| {
            jacobian.sampler()
        })
}

/// What a track-stage row's tile is warped through: the track's patch, the
/// observation's image intrinsics (its camera with its intrinsic adjustment
/// applied) and pose, and where the observation sits. `None` at the cluster
/// stage and wherever one of them is missing.
fn track_tile_geometry<'a>(
    recon: &'a SfmrReconstruction,
    track: &'a EditableTrack,
    observation: usize,
) -> Option<(
    &'a OrientedPatch,
    Cow<'a, CameraIntrinsics>,
    RigidTransform,
    [f64; 2],
)> {
    let Stage::Track(payload) = &track.stage else {
        return None;
    };
    let row = track.observations.get(observation)?;
    let site = crate::bench::observation_site(row)?;
    let patch_frame = payload.patch_frame.as_ref()?;
    let image = recon.image_set.images.get(row.image as usize)?;
    let camera = crate::scene::image_intrinsics(&recon.image_set, row.image as usize)?;
    Some((
        patch_frame,
        camera,
        crate::scene::cam_from_world(image),
        site.pixel,
    ))
}

/// The picture one row draws, or `None` when there is nothing to render: no
/// patch yet at the track stage, nothing saying where the observation sits, or
/// a degenerate shape at the cluster stage.
///
/// At the track stage the tile follows `surface` ([`render_surface`]) where
/// the row's view of it is not the flat render, as the bench's evaluation
/// renders the row ([`super::patch::patch_frame_color_image`]).
///
/// Pure, so a headless test can ask what a row shows rather than only whether
/// it showed something. `src` is the observation's own photograph, the
/// photograph made of the photograph cache's tiles, whose level 0 is the
/// photograph and whose lower levels are what the cluster sampler
/// mip-selects over. The tile reads only the regions its samples take,
/// reserved from `pool` (the panel's) and given back once it is drawn, or
/// through the photograph's tiles when the pool cannot hold them, with the
/// whole pyramid's values either way. An error is a read of the photograph
/// that failed.
pub(super) fn image(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
    src: &TiledPhotograph,
    pool: &RegionPool,
) -> Result<Option<egui::ColorImage>, PhotographReadError> {
    let Some(site) = track
        .observations
        .get(observation)
        .and_then(crate::bench::observation_site)
    else {
        return Ok(None);
    };
    match &track.stage {
        Stage::Track(_) => {
            let Some((patch_frame, camera, pose, keypoint)) =
                track_tile_geometry(recon, track, observation)
            else {
                return Ok(None);
            };
            super::patch::patch_color_image(
                patch_frame,
                row_surface(surface, track, observation).as_ref(),
                &camera,
                &pose,
                Some(keypoint),
                src,
                pool,
                tile_sampler(recon, track, observation, surface),
            )
            .map(Some)
        }
        Stage::Cluster(payload) => {
            // The cluster's own radius, always: it is what every one of its
            // shapes is written against, so the tile is the square the person
            // asked for before an evaluation and the square the ZNCC was
            // measured over after one. The grid is the template's when one has
            // been cut, and the kernel's default -- what the next evaluation
            // will use -- before that.
            let mut params = ClusterRefineParams {
                radius: payload.radius,
                ..ClusterRefineParams::default()
            };
            if let Some(template) = payload.template.as_ref() {
                params.resolution = template.samples.shape()[0] as u32;
            }
            let Some(shape) = site.shape else {
                return Ok(None);
            };
            let grid = sample_source_member_grid(
                &mut ViewRegions::new(src, pool),
                site.pixel,
                shape,
                &params,
                &Progress::none(),
            )?;
            let resolution = params.resolution.max(2) as usize;
            Ok(grid.map(|grid| {
                let channels = grid.len() / (resolution * resolution);
                color_image(&grid, resolution, channels)
            }))
        }
    }
}

/// The colour record of an image's photograph, `None` where the image is not
/// calibrated, and whether any image is: the rule the 3D view's *Colour
/// Correction* box reads as well.
pub(super) use crate::patch_pictures::colour::{any_image_calibrated, colour_record};

/// The reference photograph a track's rows are drawn in the colours of with
/// *Colour Correction* in effect: the photograph of the track's reference
/// observation, the row its stored bitmap is rendered from
/// ([`crate::bench::reference_in_use`]), with its colour record and the
/// geometry its view reads a tile through. Made by [`reference_colour`].
pub(super) struct ReferenceColour<'a> {
    /// The reference's row.
    pub(super) observation: usize,
    /// The colour record of the reference photograph.
    record: PhotographColourRecord,
    /// The track's patch frame, which every row's tile is rendered through.
    patch_frame: &'a OrientedPatch,
    /// The reference image's intrinsics and pose.
    camera: Cow<'a, CameraIntrinsics>,
    pose: RigidTransform,
    /// Where the reference observation sits, which its tile is anchored on.
    keypoint: [f64; 2],
    /// The reference photograph's width and height, in pixels.
    size: [f32; 2],
}

/// Why a track has no reference photograph to draw its rows in the colours
/// of ([`reference_colour`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NoReferenceColour {
    /// The track has no reference observation: it is at the cluster stage,
    /// has no bitmap, or its bitmap is the render of no row (a mean of the
    /// views an older file stores, or a bitmap for judging).
    NoReference,
    /// The reference observation's image is not calibrated in the colour
    /// model, so it has no colour record.
    NotCalibrated,
}

/// The reference photograph `track`'s rows are drawn in the colours of
/// ([`ReferenceColour`]), or why there is none.
pub(super) fn reference_colour<'a>(
    recon: &'a SfmrReconstruction,
    track: &'a EditableTrack,
) -> Result<ReferenceColour<'a>, NoReferenceColour> {
    let observation =
        crate::bench::reference_in_use(track).ok_or(NoReferenceColour::NoReference)?;
    let (patch_frame, camera, pose, keypoint) =
        track_tile_geometry(recon, track, observation).ok_or(NoReferenceColour::NoReference)?;
    let image = track.observations[observation].image;
    let record = colour_record(recon, image).ok_or(NoReferenceColour::NotCalibrated)?;
    let image_camera =
        &recon.image_set.cameras[recon.image_set.images[image as usize].camera_index as usize];
    Ok(ReferenceColour {
        observation,
        record,
        patch_frame,
        camera,
        pose,
        keypoint,
        size: [image_camera.width as f32, image_camera.height as f32],
    })
}

impl ReferenceColour<'_> {
    /// The colour record of the reference photograph, which a row's texels
    /// are taken out of the common colour space through.
    pub(super) fn record(&self) -> &PhotographColourRecord {
        &self.record
    }

    /// Per texel of a picture `resolution` texels a side of `patch_frame`
    /// through `heights`, row-major, the position on the reference photograph
    /// the texel is taken out of the common colour space at
    /// ([`in_reference_colour`]): where the reference view reads that texel,
    /// the position `view_tile_sample_positions` gives for the same patch
    /// frame, surface and resolution in the reference view, anchored on the
    /// reference's keypoint, so the texel of the reference's own picture with
    /// the same index. A texel the reference view cannot place, as one it
    /// does not see of a measured patch surface, or that it reads off its
    /// photograph, takes the reference's keypoint instead.
    fn positions(
        &self,
        patch_frame: &OrientedPatch,
        heights: Option<&PatchSurfaceHeights>,
        resolution: usize,
    ) -> Vec<[f32; 2]> {
        let keypoint = [self.keypoint[0] as f32, self.keypoint[1] as f32];
        let [w, h] = self.size;
        view_tile_sample_positions(
            patch_frame,
            heights,
            &self.camera,
            &self.pose,
            Some(self.keypoint),
            resolution,
        )
        .into_iter()
        .map(|position| {
            position
                .filter(|&[x, y]| (0.0..=w).contains(&x) && (0.0..=h).contains(&y))
                .unwrap_or(keypoint)
        })
        .collect()
    }
}

/// What a track-stage row of a calibrated image is drawn through with
/// *Colour Correction* in effect: the colour record of the row's own
/// photograph ([`colour_record`]), the reference photograph, and what the
/// light is multiplied by in between.
pub(super) struct Correction<'a> {
    pub(super) record: PhotographColourRecord,
    pub(super) reference: ReferenceColour<'a>,
    /// With *View Direction* in effect, what the track's view-direction term
    /// multiplies the row's light in the common colour space by
    /// (`super::term_picture::TermView::tile_gain`); `None` without it.
    pub(super) light_gain: Option<f32>,
}

/// The picture [`image()`] draws for one track-stage row, in the reference
/// photograph's colours through `correction`: each texel mapped by
/// [`in_reference_colour`] at the photograph position the row's warp read it
/// at and the one the reference view reads it at. `None` where [`image()`]
/// renders nothing, and at the cluster stage, whose tile is the refinement
/// kernel's grid rather than a warp of the patch, so has no such positions.
pub(super) fn corrected_image(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
    src: &TiledPhotograph,
    pool: &RegionPool,
    correction: &Correction<'_>,
) -> Result<Option<egui::ColorImage>, PhotographReadError> {
    let Some((patch_frame, camera, pose, keypoint)) =
        track_tile_geometry(recon, track, observation)
    else {
        return Ok(None);
    };
    let Some(picture) = image(recon, track, observation, surface, src, pool)? else {
        return Ok(None);
    };
    let resolution = super::patch::PATCH_RES as usize;
    let row_surface = row_surface(surface, track, observation);
    let positions = view_tile_sample_positions(
        patch_frame,
        row_surface.as_ref().map(|surface| &surface.heights),
        &camera,
        &pose,
        Some(keypoint),
        resolution,
    );
    let reference = &correction.reference;
    let reference_surface = self::row_surface(surface, track, reference.observation);
    let reference_positions = reference.positions(
        reference.patch_frame,
        reference_surface.as_ref().map(|surface| &surface.heights),
        resolution,
    );
    Ok(Some(in_reference_colour(
        &picture,
        &positions,
        &correction.record,
        reference.record(),
        correction.light_gain,
        &reference_positions,
        patch_frame,
    )))
}

/// `picture`, a square render of one photograph whose texel `k`, row-major,
/// was read at photograph position `positions[k]`, in the reference
/// photograph's colours: mapped into the common colour space through
/// `record`, the colour record of that photograph, by core's
/// `tile_in_common_colour`, which decodes it through the response of that
/// photograph's camera, multiplied there, in linear light, by `light_gain`
/// where there is one ([`Correction::light_gain`]), then taken out of that
/// space through `reference`, the reference photograph's colour record, at
/// `reference_positions[k]`
/// ([`ReferenceColour::positions`]) by
/// [`PhotographColourRecord::from_common_linear`], which encodes it through
/// the response of the reference photograph's camera, and rounded and
/// clamped to `0 ..= 255`. With every response the identity the second step
/// is `srgb_encode` of each channel times the reference's gain there.
///
/// A texel without colour (alpha `0`, a texel the view does not show of a
/// patch surface) or with no position stays as it was, as does a texel off
/// the photograph, which is black and maps to black. `patch_frame` is the
/// frame the picture was rendered through, for the `ViewTile` the core
/// function takes, which reads only the tile's samples and the flags saying
/// which carry data.
pub(super) fn in_reference_colour(
    picture: &egui::ColorImage,
    positions: &[Option<[f32; 2]>],
    record: &PhotographColourRecord,
    reference: &PhotographColourRecord,
    light_gain: Option<f32>,
    reference_positions: &[[f32; 2]],
    patch_frame: &OrientedPatch,
) -> egui::ColorImage {
    let [w, h] = picture.resolution();
    let mut samples = ndarray::Array3::<u8>::zeros((h, w, 3));
    let mut valid = Vec::with_capacity(w * h);
    for (k, pixel) in picture.pixels().iter().enumerate() {
        let [r, g, b, a] = pixel.to_array();
        samples[[k / w, k % w, 0]] = r;
        samples[[k / w, k % w, 1]] = g;
        samples[[k / w, k % w, 2]] = b;
        valid.push(a != 0);
    }
    let coverage = valid.iter().filter(|&&v| v).count() as f64 / valid.len().max(1) as f64;
    let tile = ViewTile {
        samples,
        valid,
        patch_frame: patch_frame.clone(),
        jacobian: None,
        sampler: super::patch::FALLBACK_SAMPLER,
        coverage,
        clipped_share: None,
        viewing_angle: None,
        render: TileRender::FlatSquare,
    };
    let common = tile_in_common_colour(&tile, positions, record)
        .expect("a square three-channel tile with one position per texel");
    let gain = light_gain.unwrap_or(1.0);
    let pixels = (picture.pixels().iter().enumerate())
        .map(|(k, &pixel)| {
            if !common.valid[k] {
                return pixel;
            }
            let (row, col) = (k / w, k % w);
            let linear = [0, 1, 2].map(|c| gain * common.linear_rgb[[row, col, c]]);
            let stored = reference.from_common_linear(linear, reference_positions[k]);
            let [r, g, b] = stored.map(|v| v.round().clamp(0.0, 255.0) as u8);
            egui::Color32::from_rgb(r, g, b)
        })
        .collect();
    egui::ColorImage::new([w, h], pixels)
}

/// A tile in context: the picture the hover view draws, and the places it
/// marks on it, each in the picture's own texels, `(0, 0)` its top-left corner
/// and `(side, side)` its bottom-right.
#[derive(Debug, Clone)]
pub(super) struct TileContext {
    /// The picture: the tile's own patch frame widened [`CONTEXT_FACTOR`] times,
    /// at the tile's sampling.
    pub(super) image: egui::ColorImage,
    /// The texels the row's tile covers, which is the patch.
    pub(super) patch_box: egui::Rect,
    /// Where the observation sits: the patch's centre, which is the
    /// picture's. `None` only at the track stage, where the keypoint's ray
    /// does not meet the patch's plane in front of the camera and the tile falls
    /// back to the patch as it stands.
    pub(super) keypoint: Option<egui::Pos2>,
    /// Where the track's point projects, read onto the patch's plane as the
    /// picture shows it. It can lie outside the picture. `None` at the cluster
    /// stage, which has no point, and where the point does not project or its
    /// ray misses the plane.
    pub(super) projection: Option<egui::Pos2>,
    /// How far, in the photograph's own pixels, the observation sits from that
    /// projection: the row's reprojection error, or before the track is
    /// triangulated its distance to the patch centre's projection. `None`
    /// where there is nothing to project.
    pub(super) projection_px: Option<f64>,
    /// What was projected, or `None` at the cluster stage, which projects
    /// nothing.
    pub(super) projection_of: Option<ProjectionOf>,
    /// Whether the patch's box shows the row's tile through a measured patch
    /// surface, with the patch's plane continued around it.
    pub(super) on_surface: bool,
}

/// The hover view of one observation's tile, or `None` wherever [`image()`]
/// would render no tile.
///
/// At the track stage the patch frame the tile is rendered through, re-anchored
/// where the observation sits, is widened by [`CONTEXT_FACTOR`] about its
/// centre and rendered at that many times the tile's resolution. At the cluster
/// stage the member grid is sampled over that many times the cluster's radius
/// at that many times its resolution. Either way a texel of the picture is a
/// texel of the tile, and the tile is the middle of the picture.
///
/// Where the row's tile follows a measured patch surface ([`image()`]), the
/// picture is the widened patch frame's plane, the flat render, with the tile
/// itself in its middle: the surface's heights cover only the patch's square,
/// so outside it the picture continues the plane the surface is stated
/// against, and the tile is still the middle of the picture texel for texel.
/// The box marks where the one meets the other.
///
/// What is projected is what the row's *Proj. err* column measures to: the
/// track's triangulated point, or before there is one the patch's own centre.
/// The projected pixel is read onto the widened patch frame's own plane, the
/// plane the picture is rendered on, through
/// `OrientedPatch::keypoint_plane_offset`, so the marker sits on the part of the
/// photograph the picture shows at that pixel. Inside the box of a tile that
/// follows a surface, a pixel is read onto the surface instead
/// ([`surface_place`]), so the dot and the ring sit where the tile shows that
/// pixel.
pub(super) fn context(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
    src: &TiledPhotograph,
    pool: &RegionPool,
) -> Result<Option<TileContext>, PhotographReadError> {
    context_through(recon, track, observation, surface, src, pool, None)
}

/// The hover view [`context()`] draws for one track-stage row, in the
/// reference photograph's colours through `correction`, as
/// [`corrected_image`] draws the tile: the picture around the tile mapped at
/// the positions of its own warp and the positions the reference view reads
/// the same widened patch frame at, and the tile in its middle mapped at its
/// own, so the middle is [`corrected_image`]'s tile texel for texel. `None`
/// where [`context()`] is, and at the cluster stage, as for
/// [`corrected_image`].
pub(super) fn corrected_context(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
    src: &TiledPhotograph,
    pool: &RegionPool,
    correction: &Correction<'_>,
) -> Result<Option<TileContext>, PhotographReadError> {
    if !matches!(track.stage, Stage::Track(_)) {
        return Ok(None);
    }
    context_through(
        recon,
        track,
        observation,
        surface,
        src,
        pool,
        Some(correction),
    )
}

/// [`context()`], with every picture in it drawn in the reference
/// photograph's colours where there is a `correction`
/// ([`corrected_context`]).
fn context_through(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
    src: &TiledPhotograph,
    pool: &RegionPool,
    correction: Option<&Correction<'_>>,
) -> Result<Option<TileContext>, PhotographReadError> {
    let Some(row) = track.observations.get(observation) else {
        return Ok(None);
    };
    let Some(site) = crate::bench::observation_site(row) else {
        return Ok(None);
    };
    let img_idx = row.image as usize;
    let k = CONTEXT_FACTOR;
    match &track.stage {
        Stage::Track(payload) => {
            let (Some(patch_frame), Some(image), Some(camera)) = (
                payload.patch_frame.as_ref(),
                recon.image_set.images.get(img_idx),
                crate::scene::image_intrinsics(&recon.image_set, img_idx),
            ) else {
                return Ok(None);
            };
            let camera: &CameraIntrinsics = &camera;
            let pose = crate::scene::cam_from_world(image);
            let ContextFrames {
                anchored,
                tile: tile_patch_frame,
                wide,
            } = ContextFrames::of(patch_frame, camera, &pose, site.pixel);
            let tile_side = super::patch::PATCH_RES;
            let side = tile_side * k;
            let sampler = tile_sampler(recon, track, observation, None);
            let mut picture = super::patch::patch_frame_color_image(
                &wide, None, camera, &pose, src, pool, side, sampler,
            )?;
            if let Some(correction) = correction {
                // `wide` is already where it is drawn, so no keypoint slides
                // it. The reference view reads the track's patch frame widened
                // alike, anchored on the reference's keypoint: anchoring moves
                // only the centre, so it and widening commute.
                let positions =
                    view_tile_sample_positions(&wide, None, camera, &pose, None, side as usize);
                let reference = &correction.reference;
                let mut reference_wide = reference.patch_frame.clone();
                reference_wide.half_extent = reference_wide.half_extent.map(|h| h * f64::from(k));
                let reference_positions = reference.positions(&reference_wide, None, side as usize);
                picture = in_reference_colour(
                    &picture,
                    &positions,
                    &correction.record,
                    reference.record(),
                    correction.light_gain,
                    &reference_positions,
                    &wide,
                );
            }
            let row_surface = row_surface(surface, track, observation);
            if let Some(row_surface) = &row_surface {
                let mut tile = super::patch::patch_frame_color_image(
                    &tile_patch_frame,
                    Some(row_surface),
                    camera,
                    &pose,
                    src,
                    pool,
                    tile_side,
                    tile_sampler(recon, track, observation, surface),
                )?;
                if let Some(correction) = correction {
                    let positions = view_tile_sample_positions(
                        &tile_patch_frame,
                        Some(&row_surface.heights),
                        camera,
                        &pose,
                        None,
                        tile_side as usize,
                    );
                    let reference = &correction.reference;
                    let reference_surface =
                        self::row_surface(surface, track, reference.observation);
                    let reference_positions = reference.positions(
                        reference.patch_frame,
                        reference_surface.as_ref().map(|surface| &surface.heights),
                        tile_side as usize,
                    );
                    tile = in_reference_colour(
                        &tile,
                        &positions,
                        &correction.record,
                        reference.record(),
                        correction.light_gain,
                        &reference_positions,
                        &tile_patch_frame,
                    );
                }
                paste_middle(&mut picture, &tile);
            }
            let heights = row_surface.as_ref().map(|surface| &surface.heights);
            let side = side as f32;
            // The pixel of the photograph at `pixel`, as a place in the
            // picture, in its texels.
            let to_picture = |pixel: [f64; 2]| {
                let [x, y] =
                    place_in_context(&wide, &tile_patch_frame, heights, camera, &pose, pixel)?;
                Some(egui::pos2(x * side, y * side))
            };
            let keypoint = match (anchored, heights) {
                (true, None) => Some(egui::pos2(side / 2.0, side / 2.0)),
                _ => to_picture(site.pixel),
            };
            let target = payload.position.unwrap_or(patch_frame.center);
            let projected = camera.project_homogeneous(&pose, target.coords, patch_frame.w);
            Ok(Some(TileContext {
                image: picture,
                patch_box: middle_box(side),
                keypoint,
                projection: projected.and_then(to_picture),
                projection_px: projected
                    .map(|p| camera.pixel_offset(site.pixel, p))
                    .map(|[dx, dy]| dx.hypot(dy))
                    .filter(|d| d.is_finite()),
                projection_of: Some(match payload.position {
                    Some(_) => ProjectionOf::Point,
                    None => ProjectionOf::PatchCentre,
                }),
                on_surface: row_surface.is_some(),
            }))
        }
        Stage::Cluster(payload) => {
            // The tile's own parameters with the radius and the resolution
            // both widened, which keeps the step between samples, and the mip
            // level it selects, the tile's.
            let mut params = ClusterRefineParams {
                radius: payload.radius,
                ..ClusterRefineParams::default()
            };
            if let Some(template) = payload.template.as_ref() {
                params.resolution = template.samples.shape()[0] as u32;
            }
            params.resolution = params.resolution.max(2) * k;
            params.radius *= f64::from(k);
            let Some(shape) = site.shape else {
                return Ok(None);
            };
            let Some(grid) = sample_source_member_grid(
                &mut ViewRegions::new(src, pool),
                site.pixel,
                shape,
                &params,
                &Progress::none(),
            )?
            else {
                return Ok(None);
            };
            let resolution = params.resolution as usize;
            let channels = grid.len() / (resolution * resolution);
            let side = resolution as f32;
            Ok(Some(TileContext {
                image: color_image(&grid, resolution, channels),
                patch_box: middle_box(side),
                keypoint: Some(egui::pos2(side / 2.0, side / 2.0)),
                projection: None,
                projection_px: None,
                projection_of: None,
                on_surface: false,
            }))
        }
    }
}

/// The patch frames a track-stage row's hover view is rendered through.
struct ContextFrames {
    /// Whether the row's keypoint slid the patch onto it; `false` where the
    /// keypoint's ray gives no slid patch and the tile is the patch as it
    /// stands.
    anchored: bool,
    /// The frame the row's tile is rendered through
    /// (`super::patch::render_patch_frame`).
    tile: OrientedPatch,
    /// That frame widened [`CONTEXT_FACTOR`] times about its centre: the
    /// frame the hover view's picture is rendered through.
    wide: OrientedPatch,
}

impl ContextFrames {
    /// The frames of a row of the track whose patch is `patch_frame`, seen
    /// by `camera` at `pose` with its observation at `keypoint`.
    fn of(
        patch_frame: &OrientedPatch,
        camera: &CameraIntrinsics,
        pose: &RigidTransform,
        keypoint: [f64; 2],
    ) -> Self {
        let anchored = patch_frame.anchored_at_keypoint(camera, pose, keypoint);
        let tile = anchored.clone().unwrap_or_else(|| patch_frame.clone());
        let mut wide = tile.clone();
        wide.half_extent = wide.half_extent.map(|h| h * f64::from(CONTEXT_FACTOR));
        Self {
            anchored: anchored.is_some(),
            tile,
            wide,
        }
    }
}

/// Where photograph pixel `pixel` shows in a track-stage row's hover view,
/// as a share of the picture's side from its top-left corner, `x` to the
/// right and `y` downward: the pixel's ray met with the plane of `wide`, the
/// widened patch frame the picture is rendered on, read on the patch frame's
/// axes; inside the box of a tile that follows a surface (`heights`, laid on
/// `tile_patch_frame`), met with the surface instead ([`surface_place`]). The
/// place can lie outside the picture, under `0` or over `1`. `None` where
/// the ray does not meet the plane in front of the camera.
fn place_in_context(
    wide: &OrientedPatch,
    tile_patch_frame: &OrientedPatch,
    heights: Option<&PatchSurfaceHeights>,
    camera: &CameraIntrinsics,
    pose: &RigidTransform,
    pixel: [f64; 2],
) -> Option<[f32; 2]> {
    let offset = wide.keypoint_plane_offset(camera, pose, pixel)?;
    // `s` along `u` to the right and `t` along `v` upward, each `-1 ..= 1`
    // across the picture.
    let mut s = offset.dot(&wide.u_axis) / wide.half_extent[0];
    let mut t = offset.dot(&wide.v_axis) / wide.half_extent[1];
    if let Some((on_s, on_t)) =
        heights.and_then(|heights| surface_place(tile_patch_frame, heights, camera, pose, pixel))
    {
        let k = f64::from(CONTEXT_FACTOR);
        s = on_s / k;
        t = on_t / k;
    }
    let at = [((s + 1.0) * 0.5) as f32, ((1.0 - t) * 0.5) as f32];
    (at[0].is_finite() && at[1].is_finite()).then_some(at)
}

/// Where each of `pixels`, places in the photograph of one track-stage row,
/// shows in that row's hover view ([`context()`]), as a share of the
/// picture's side from its top-left corner: the place the picture shows that
/// pixel of the photograph at, where the patch's plane or, inside the box of
/// a tile that follows `surface`, the surface is what the photograph shows
/// there. The row's tile is the middle [`CONTEXT_FACTOR`]th of the picture,
/// so the same places serve the tile. An entry is `None` where the pixel is
/// not finite or its ray does not meet the plane. `None` at the cluster
/// stage and wherever [`context()`] has no picture. Geometry alone: it reads
/// no photograph.
pub(super) fn context_places(
    recon: &SfmrReconstruction,
    track: &EditableTrack,
    observation: usize,
    surface: Option<&RenderSurface>,
    pixels: impl Iterator<Item = [f64; 2]>,
) -> Option<Vec<Option<[f32; 2]>>> {
    let (patch_frame, camera, pose, keypoint) = track_tile_geometry(recon, track, observation)?;
    let frames = ContextFrames::of(patch_frame, &camera, &pose, keypoint);
    let row_surface = row_surface(surface, track, observation);
    let heights = row_surface.as_ref().map(|surface| &surface.heights);
    Some(
        pixels
            .map(|pixel| {
                pixel.iter().all(|c| c.is_finite()).then_some(())?;
                place_in_context(&frames.wide, &frames.tile, heights, &camera, &pose, pixel)
            })
            .collect(),
    )
}

/// Where photograph pixel `pixel` shows on `heights` laid on `patch_frame`,
/// in `patch_frame`'s patch coordinates `(s, t)` (`s` along `u`, `t` along
/// `v`, each `-1 ..= 1` across the square): where the pixel's ray first meets
/// the surface from above, by core's `OrientedPatch::meet_surface`, the march
/// the Patches point style draws the surface with and a measurement endpoint
/// reads a pixel onto it with. `None` where the ray meets no included part of
/// the surface from above, and for a point at infinity, whose surface has no
/// height; the caller then keeps the place on the plane.
pub(super) fn surface_place(
    patch_frame: &OrientedPatch,
    heights: &PatchSurfaceHeights,
    camera: &CameraIntrinsics,
    pose: &RigidTransform,
    pixel: [f64; 2],
) -> Option<(f64, f64)> {
    let ray = camera.pixel_to_ray(pixel[0], pixel[1])?;
    let direction = pose.to_rotation_matrix().transpose() * Vector3::from(ray);
    let met = patch_frame.meet_surface(
        heights,
        &pose.inverse_translation_origin(),
        &direction,
        SurfaceSide::Above,
    )?;
    Some((met.patch_coords[0], met.patch_coords[1]))
}

/// Write `tile` over the middle of `picture`, whose side is
/// [`CONTEXT_FACTOR`] times the tile's: the texels the tile covers in its
/// hover view.
fn paste_middle(picture: &mut egui::ColorImage, tile: &egui::ColorImage) {
    let [w, h] = tile.resolution();
    // The tile's side is the picture's over CONTEXT_FACTOR, which is odd, so
    // the tile starts one tile's width in from each side for every whole
    // tile on either side of it.
    let x0 = w * (CONTEXT_FACTOR as usize / 2);
    let y0 = h * (CONTEXT_FACTOR as usize / 2);
    for y in 0..h {
        let row = (y0 + y) * picture.resolution()[0] + x0;
        picture.pixels_mut()[row..row + w].copy_from_slice(&tile.pixels()[y * w..(y + 1) * w]);
    }
}

/// The middle [`CONTEXT_FACTOR`]th of a picture `side` texels across: where the
/// patch is in its hover view.
fn middle_box(side: f32) -> egui::Rect {
    let width = side / CONTEXT_FACTOR as f32;
    egui::Rect::from_center_size(egui::pos2(side / 2.0, side / 2.0), egui::vec2(width, width))
}

/// The sampler's interleaved `R x R x C` samples as an RGBA image.
///
/// The samples are the source's own 0..255 range in `f32`, so they are rounded
/// and clamped rather than rescaled: a tile is a picture of the photograph, and
/// stretching its levels would make two tiles of one surface look different.
/// One channel is repeated across RGB, which is what a grey photograph is.
pub(super) fn color_image(grid: &[f32], resolution: usize, channels: usize) -> egui::ColorImage {
    let mut rgba = Vec::with_capacity(resolution * resolution * 4);
    for texel in grid.chunks_exact(channels.max(1)) {
        let level = |c: usize| texel.get(c).copied().unwrap_or(texel[0]).clamp(0.0, 255.0) as u8;
        match channels {
            0 => rgba.extend_from_slice(&[0, 0, 0, 255]),
            1 => {
                let grey = level(0);
                rgba.extend_from_slice(&[grey, grey, grey, 255]);
            }
            _ => rgba.extend_from_slice(&[level(0), level(1), level(2), 255]),
        }
    }
    egui::ColorImage::from_rgba_unmultiplied([resolution, resolution], &rgba)
}

/// A [`TileContext`] uploaded: what the table keeps per row once the hover
/// view has been asked for, and draws from on every frame it is shown.
pub(super) struct DrawnContext {
    texture: egui::TextureHandle,
    /// The picture's side in texels, which the places below are in.
    side: f32,
    patch_box: egui::Rect,
    keypoint: Option<egui::Pos2>,
    projection: Option<egui::Pos2>,
    caption: String,
}

impl DrawnContext {
    /// Upload `context` under `name`.
    ///
    /// Filtered linearly rather than nearest, unlike the tile: the picture is
    /// drawn at a scale that is not a whole number of screen points per texel,
    /// where nearest filtering would draw some texels wider than others.
    pub(super) fn new(ctx: &egui::Context, context: TileContext, name: String) -> Self {
        let caption = context_caption(&context);
        let side = context.image.resolution()[0] as f32;
        Self {
            texture: ctx.load_texture(name, context.image, egui::TextureOptions::LINEAR),
            side,
            patch_box: context.patch_box,
            keypoint: context.keypoint,
            projection: context.projection,
            caption,
        }
    }

    /// The uploaded picture's texture.
    #[cfg(test)]
    pub(super) fn texture_id(&self) -> egui::TextureId {
        self.texture.id()
    }

    /// Draw the hover view: the picture at [`CONTEXT_HOVER_SIDE`], the
    /// masked-plane cells of the row where `cells` gives them, the patch's
    /// box, the keypoint, the projection and the dashed line between them,
    /// then the caption.
    ///
    /// Each mark is a light stroke over a wider dark one, so it reads over a
    /// bright photograph and a dark one alike. The marks are clipped to the
    /// picture, so a projection outside it shows as the line running off the
    /// edge towards it.
    pub(super) fn show(
        &self,
        ui: &mut egui::Ui,
        cells: Option<&super::masked_plane_cells::RowMarks>,
    ) {
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(CONTEXT_HOVER_SIDE, CONTEXT_HOVER_SIDE),
            egui::Sense::hover(),
        );
        let painter = ui.painter_at(rect);
        painter.image(
            self.texture.id(),
            rect,
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
        if let Some(cells) = cells {
            cells.paint(&painter, rect);
        }
        let scale = CONTEXT_HOVER_SIDE / self.side.max(1.0);
        let to_screen = |at: egui::Pos2| rect.min + at.to_vec2() * scale;
        let halo = egui::Stroke::new(3.0, egui::Color32::from_black_alpha(170));
        let light = egui::Stroke::new(1.5, egui::Color32::from_gray(240));

        let patch =
            egui::Rect::from_min_max(to_screen(self.patch_box.min), to_screen(self.patch_box.max));
        for stroke in [halo, light] {
            painter.rect_stroke(patch, 0.0, stroke, egui::StrokeKind::Middle);
        }
        paint_marks(
            &painter,
            self.keypoint.map(to_screen),
            self.projection.map(to_screen),
        );
        ui.set_max_width(CONTEXT_HOVER_SIDE);
        ui.label(&self.caption);
    }
}

/// The bullets under a tile's hover view: what the picture is, and what each
/// mark on it is.
pub(super) fn context_caption(context: &TileContext) -> String {
    let side = context.image.resolution()[0] as f32;
    let view = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(side, side));
    let surface = if context.on_surface {
        "\u{2022} In the box: the patch surface as this view sees it, without colour where \
         the view does not see it; around it, the patch's plane\n"
    } else {
        ""
    };
    format!(
        "\u{2022} Box: the patch, in {CONTEXT_FACTOR}x its width of the photograph\n\
         {surface}\
         \u{2022} Dot: where the observation sits\n\
         {}",
        projection_bullet(
            context.projection_of,
            context.projection.map(|at| !view.contains(at)),
            context.projection_px,
        )
    )
}
