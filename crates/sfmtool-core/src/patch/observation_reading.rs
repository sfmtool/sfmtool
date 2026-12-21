// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Each observation's readings on its own `R×R` render, as the `.sfmr` file
//! stores them ([`ObservationReading`]): the render's ZNCC self-similarity
//! ellipse, its viewing angle, tilt direction and zoom, and its plain and
//! blur-matched scores against the point's stored bitmap.
//!
//! [`observation_reading`] builds a row from readings a caller already took on
//! the render, as the bench commit does from its evaluation;
//! [`read_view_tile`] takes them on a rendered tile; and
//! [`read_cloud_observations`] renders and reads every observation of a
//! reconstruction, for a writer that has the photographs. See
//! `specs/formats/sfmr-file-format.md` § "Observation readings".

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::camera::sampler::{RegionPool, SamplerChoice, ViewRegions};
use crate::camera::warp_map::singular_values_2x2;
use crate::camera::PhotographReadError;
use crate::patch::cloud::PatchCloud;
use crate::patch::member_coherence::MemberCoherenceParams;
use crate::patch::normal_refine::{ProjectedImage, TileRender};
use crate::patch::reference_view::ViewTile;
use crate::patch::self_similarity::{
    zncc_self_similarity_radius, PatchTile, SelfSimilarityEllipse, SelfSimilarityParams,
};
use crate::patch::stored_bitmap::{
    check_cloud_render, render_observation_tile, stored_bitmap_planes, BitmapScorer, BitmapSurface,
    CloudRenderError,
};
use crate::patch::PatchInputError;
use crate::progress::Progress;
use crate::reconstruction::{
    observation_reading_options, ObservationReading, ObservationReadingOptions,
    ObservationReadings, SfmrReconstruction,
};

#[cfg(test)]
mod tests;

/// The angle of an axis, in radians, brought into `[0, π)`; `NaN` stays
/// `NaN`.
fn axis_angle(radians: f64) -> f64 {
    let a = radians.rem_euclid(PI);
    // `rem_euclid` can round a value just under 0 up to π.
    if a >= PI {
        0.0
    } else {
        a
    }
}

/// A grid-frame ellipse angle (from the grid's `x` towards its row-down `y`)
/// as an angle from the patch's `u` axis towards its `v` axis, and back: the
/// grid's `x` runs along `+u` and its `y` along `−v`, so the one is the other
/// reflected, in `[0, π)`.
pub fn grid_angle_to_patch_angle(angle: f64) -> f64 {
    axis_angle(-angle)
}

/// The zoom `[least, most]` of a render whose Jacobian, image px per grid px,
/// is `jacobian`: `[1/σ_major, 1/σ_minor]`, grid px per photograph px.
pub fn zoom_of_jacobian(jacobian: [[f64; 2]; 2]) -> [f64; 2] {
    let [major, minor] = singular_values_2x2(jacobian);
    [1.0 / major, 1.0 / minor]
}

/// The row of readings a caller already took on one observation's render.
///
/// `ellipse` is the render's whole-tile self-similarity ellipse in grid px
/// (`None`, or `NaN` axes, for a render not read, which makes the whole row
/// [`ObservationReading::NOT_MEASURED`]); `viewing_angle_deg` and
/// `tilt_direction_deg` are the render's viewing angle and tilt direction
/// ([`ViewingAngle`](crate::patch::normal_refine::ViewingAngle)); `zoom` is
/// `[least, most]`; `scores` the plain and blur-matched scores against the
/// stored bitmap, `None` where they were not read.
pub fn observation_reading(
    ellipse: Option<&SelfSimilarityEllipse>,
    viewing_angle_deg: Option<f64>,
    tilt_direction_deg: Option<f64>,
    zoom: Option<[f64; 2]>,
    scores: Option<(f64, f64)>,
) -> ObservationReading {
    let Some(ellipse) = ellipse.filter(|e| e.axes.iter().all(|a| !a.is_nan())) else {
        return ObservationReading::NOT_MEASURED;
    };
    let f = |v: Option<f64>| v.map_or(f32::NAN, |v| v as f32);
    let (plain, blur_matched) = scores.unzip();
    ObservationReading {
        ellipse_axes: ellipse.axes.map(|a| a as f32),
        ellipse_axes_is_at_least: ellipse.axes_is_at_least,
        ellipse_major_angle: grid_angle_to_patch_angle(ellipse.major_angle) as f32,
        cos_view_angle: f(viewing_angle_deg.map(|a| a.to_radians().cos())),
        tilt_angle: f(tilt_direction_deg.map(|a| axis_angle(a.to_radians()))),
        zoom: zoom.map_or([f32::NAN; 2], |z| z.map(|v| v as f32)),
        plain_bitmap_zncc: f(plain),
        blur_matched_bitmap_zncc: f(blur_matched),
    }
}

/// The ellipse a stored row records, back in the grid frame
/// (`x` column-right, `y` row-down), with its matrix rebuilt from the axes and
/// the angle: what a reader that shows the row as a reading uses. `None` for a
/// row with nothing measured.
pub fn stored_ellipse(row: &ObservationReading) -> Option<SelfSimilarityEllipse> {
    if !row.is_measured() {
        return None;
    }
    let axes = row.ellipse_axes.map(f64::from);
    let angle = f64::from(row.ellipse_major_angle);
    let grid_angle = if angle.is_nan() {
        f64::NAN
    } else {
        grid_angle_to_patch_angle(angle)
    };
    Some(SelfSimilarityEllipse::from_axes(
        axes,
        row.ellipse_axes_is_at_least,
        grid_angle,
    ))
}

/// The whole-tile self-similarity reading of `tile` with the default
/// parameters, the reading the bench takes of a row's tile.
pub fn view_tile_ellipse(tile: &ViewTile) -> SelfSimilarityEllipse {
    let planes = tile.planes();
    let side = planes.side;
    zncc_self_similarity_radius(
        &PatchTile {
            values: &planes.values,
            channels: planes.channels.min(3),
            width: side,
            height: side,
        },
        Some(&planes.data),
        [0, 0, side, side],
        &SelfSimilarityParams::default(),
    )
    .expect("a tile's planes are well formed, and the template is the whole tile")
    .ellipse
}

/// Read one observation's rendered tile: its self-similarity ellipse, and its
/// scores against the stored bitmap `scorer` holds, `(1, 1)` where `is_reference`
/// says the bitmap is this tile's render, and `NaN` without a scorer.
///
/// # Errors
///
/// [`PatchInputError::TileSide`] when `tile` is not the side of the bitmap
/// `scorer` holds.
pub fn read_view_tile(
    tile: &ViewTile,
    scorer: Option<&mut BitmapScorer<'_>>,
    is_reference: bool,
) -> Result<ObservationReading, PatchInputError> {
    let ellipse = view_tile_ellipse(tile);
    let measured = ellipse.axes.iter().all(|a| !a.is_nan());
    let scores = match scorer {
        _ if !measured => None,
        Some(_) if is_reference => Some((1.0, 1.0)),
        Some(scorer) => {
            let score = scorer.score_tile(tile, Some(ellipse.matrix))?;
            Some((score.plain_zncc, score.blur_matched_zncc))
        }
        None => None,
    };
    Ok(observation_reading(
        Some(&ellipse),
        tile.viewing_angle.map(|a| a.angle_deg),
        tile.viewing_angle.and_then(|a| a.tilt_direction_deg),
        tile.jacobian.map(zoom_of_jacobian),
        scores,
    ))
}

/// Render and read every observation of every patch of `cloud` at its stored
/// keypoint, parallel across patches (rayon), scoring each against its
/// point's stored bitmap in `recon`.
///
/// Returns one row per observation of `recon`, parallel to its tracks, under
/// the options of these renders ([`observation_reading_options`] of
/// `sampler`, `resolution` and member coherence's window). An observation this
/// call does not read, because its point has no patch in `cloud` or its
/// photograph is not to hand (`views[image]` is `None`), keeps the row `recon`
/// stores for it where `recon`'s readings stand under the same options, and is
/// not measured otherwise ([`ObservationReadings::merge_read`]). A read row is
/// not measured where its tile has no data. The scores are `NaN` where the point has no stored bitmap
/// at `resolution` (a zero row, or no bitmap column), and `1` for the point's
/// reference observation ([`PointSet::reference_observations`](crate::PointSet::reference_observations)),
/// whose render the bitmap is. Each tile is rendered as the stored bitmap is,
/// through the patch re-anchored on the keypoint at `resolution` with the
/// sampler `sampler` picks ([`render_view_tile`](crate::patch::reference_view::render_view_tile)),
/// and scored by [`BitmapScorer`] over member coherence's window, as the bench
/// scores a row. The weights follow the render
/// ([`PatchWindow::for_render`](crate::patch::normal_refine::PatchWindow::for_render)):
/// a measured point's tiles and stored bitmap are renders through its surface,
/// so its scores weight every sample with data equally. Where `recon` holds a patch surface and the point is
/// measured, the tile follows the surface and carries data only at the
/// included texels the observation's visibility bits mark seen
/// ([`BitmapSurface::of_observation`], [`render_observation_tile`]), so every
/// reading is taken over those texels on the photograph, and its scores over
/// those that also carry colour in the stored bitmap; an unmeasured point's
/// tile is the flat one.
/// The photographs are read through `pool`, the region pool the caller made
/// for this call, one [`ViewRegions`] for each tile.
/// `progress` receives a `patches` count about every hundredth of the way through,
/// the counts never decreasing whichever worker reaches a step first.
///
/// # Errors
///
/// [`CloudRenderError::Cancelled`] when `progress` was cancelled before every
/// patch was read, and [`CloudRenderError::Photograph`] when a read of a
/// photograph failed. Before reading anything, the other [`CloudRenderError`]s
/// when `recon` carries no inline keypoints, a patch of `cloud` has no point
/// index or one out of range for `recon`, or `views` does not hold one entry
/// per image of `recon`.
#[allow(clippy::too_many_arguments)]
pub fn read_cloud_observations(
    cloud: &PatchCloud,
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    resolution: usize,
    sampler: SamplerChoice,
    progress: &Progress<'_>,
) -> Result<ObservationReadings, CloudRenderError> {
    let keypoints = check_cloud_render(cloud, recon, views.len())?;
    let set = &recon.point_set;
    let offsets = &set.observation_offsets;
    let bitmaps = set.patch_bitmaps_y_x_rgba.as_deref();
    let references = set.reference_observations.as_deref();
    let window = MemberCoherenceParams::default().window;
    let counter = super::PatchCounter::new(cloud.patches.len(), "patches", progress);
    type Rows = Vec<Option<ObservationReading>>;
    let read: Vec<Result<(usize, Rows), PhotographReadError>> = cloud
        .patches
        .par_iter()
        .zip(cloud.point_indexes.par_iter())
        .filter_map(|(patch, &pid)| {
            if progress.is_cancelled() {
                return None;
            }
            let p = pid as usize;
            let planes = bitmaps
                .filter(|b| b.shape()[1] == resolution)
                .and_then(|b| stored_bitmap_planes(b.index_axis(ndarray::Axis(0), p)));
            // The window follows the render: a measured point's stored
            // bitmap and each of its observations' tiles are rendered
            // through its surface (`BitmapSurface::of_observation`), and an
            // unmeasured point's on the flat square.
            let render = TileRender::through(set.patch_surface_is_measured(p));
            let mut scorer = planes
                .as_ref()
                .map(|planes| BitmapScorer::for_render(planes, window, render));
            let reference = references
                .and_then(|r| r.get(p))
                .and_then(|&r| usize::try_from(r).ok());
            let rows: Result<Rows, PhotographReadError> = (offsets[p]..offsets[p + 1])
                .enumerate()
                .map(|(k, j)| {
                    let Some(view) = &views[set.tracks[j].image_index as usize] else {
                        return Ok(None);
                    };
                    let keypoint = [f64::from(keypoints[[j, 0]]), f64::from(keypoints[[j, 1]])];
                    // A measured point's observation is read on its tile
                    // through the surface, over the texels it sees.
                    let surface = BitmapSurface::of_observation(set, p, j);
                    let tile = render_observation_tile(
                        patch,
                        surface.as_ref(),
                        view,
                        &mut ViewRegions::new(view.source, pool),
                        Some(keypoint),
                        resolution,
                        sampler,
                        progress,
                    )?;
                    Ok(Some(
                        read_view_tile(&tile, scorer.as_mut(), reference == Some(k)).expect(
                            "the tile is rendered at `resolution`, the side of the bitmaps \
                             the scorer is made from",
                        ),
                    ))
                })
                .collect();
            counter.finished();
            Some(rows.map(|rows| (p, rows)))
        })
        .collect();
    progress.check_cancel()?;
    let mut out: Vec<Option<ObservationReading>> = vec![None; set.tracks.len()];
    for read in read {
        let (p, rows) = read?;
        out[offsets[p]..offsets[p + 1]].copy_from_slice(&rows);
    }
    Ok(ObservationReadings::merge_read(
        set.observation_readings.as_ref(),
        out,
        observation_reading_options(sampler, resolution, window),
    ))
}

/// The sampler choice readings taken under `options` were rendered with.
pub(crate) fn sampler_of_options(options: &ObservationReadingOptions) -> SamplerChoice {
    use crate::camera::sampler::Sampler;
    use sfmtool_sfmr_format::ReadingSampler;
    match options.sampler {
        ReadingSampler::PerView => SamplerChoice::PerView {
            anisotropic_threshold: options
                .anisotropic_threshold
                .unwrap_or(crate::camera::sampler::DEFAULT_ANISOTROPIC_THRESHOLD),
        },
        ReadingSampler::Bilinear => SamplerChoice::Fixed(Sampler::Bilinear),
        ReadingSampler::BilinearMip => SamplerChoice::Fixed(Sampler::BilinearMip),
        ReadingSampler::Anisotropic => SamplerChoice::Fixed(Sampler::Anisotropic),
    }
}

/// Render again, through its patch surface, the stored bitmap and the
/// observation readings of each measured point of `points` in `recon`: what a
/// bench run writes for those points once the carry rule has left them
/// measured in their new frames. The bench's evaluation already reads
/// through the surface in the new frame, so the bitmap comes out the same,
/// and the readings are read as every writer with the photographs reads
/// them.
///
/// A point is rendered from the reference observation `recon` stores for it
/// ([`render_patch_cloud_bitmaps`](crate::patch::stored_bitmap::render_patch_cloud_bitmaps)),
/// at the bitmap column's resolution, and its row of the column, and the
/// point's colour, the centre texel of that bitmap where it carries colour
/// (alpha above `0`), are replaced, the colour kept where that texel
/// carries none; a point with no stored reference keeps its row. Then each of its observations is read on
/// its tile through the surface ([`read_cloud_observations`]) and its row of
/// the readings column replaced. Both use the sampler the readings column
/// records, or `sampler` where `recon` has no readings, and the readings are
/// read under the column's own options, so no column mixes options. An
/// unmeasured point, a point not in `points`, and a value with no patch
/// surface, no inline keypoints or no patch frame are left as they are, byte
/// for byte. `views` holds one view per image of `recon`, or more.
///
/// # Errors
///
/// [`PhotographReadError::Cancelled`] where `progress` was cancelled, and the
/// error of a read of a photograph that failed.
pub(crate) fn follow_measured_surfaces(
    recon: &mut SfmrReconstruction,
    points: &[usize],
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    sampler: SamplerChoice,
    progress: &Progress<'_>,
) -> Result<(), PhotographReadError> {
    use sfmtool_sfmr_format::PatchSurfaceStatus;

    let Some(columns) = recon.point_set.patch_surface() else {
        return Ok(());
    };
    let measured: Vec<u32> = points
        .iter()
        .filter(|&&p| columns.status_of(p) == Some(PatchSurfaceStatus::Measured))
        .map(|&p| p as u32)
        .collect();
    render_and_read_again(recon, measured, views, pool, sampler, progress).map(|_| ())
}

/// Render again the stored bitmap, and read again the observation readings,
/// of each point of `points` in `recon`, through the patch surface the point
/// holds where it is measured and through the flat square otherwise: the body
/// of [`follow_measured_surfaces`], and what `drop_patch_surfaces` runs on
/// the points it left unmeasured, once their surfaces are gone.
///
/// The rows written, the colour, the sampler and the options are those
/// [`follow_measured_surfaces`] describes. `Ok(true)` where the points were
/// rendered and read; `Ok(false)`, with `recon` left as it was, where
/// `points` is empty or `recon` has no inline keypoints, no patch frame, or
/// fewer views than images, so nothing could be rendered.
///
/// # Errors
///
/// [`PhotographReadError::Cancelled`] where `progress` was cancelled, and the
/// error of a read of a photograph that failed.
pub(crate) fn render_and_read_again(
    recon: &mut SfmrReconstruction,
    mut points: Vec<u32>,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    sampler: SamplerChoice,
    progress: &Progress<'_>,
) -> Result<bool, PhotographReadError> {
    use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
    use crate::patch::stored_bitmap::{render_patch_cloud_bitmaps, UnreferencedPoints};

    points.sort_unstable();
    points.dedup();
    points.retain(|&p| (p as usize) < recon.point_count());
    let measured = points;
    let image_count = recon.image_count();
    if measured.is_empty() || recon.keypoints_xy().is_none() || views.len() < image_count {
        return Ok(false);
    }
    let Ok(Some(frames)) = PatchCloud::from_stored_patch_frames(recon) else {
        return Ok(false);
    };
    let cloud = PatchCloud {
        patches: measured
            .iter()
            .map(|&p| frames.patch(p as usize).clone())
            .collect(),
        point_indexes: measured.clone(),
    };
    let views: Vec<Option<ProjectedImage<'_>>> =
        views[..image_count].iter().copied().map(Some).collect();
    let reading_options = recon
        .point_set
        .observation_readings
        .as_ref()
        .map(|r| r.options);
    let sampler = reading_options.as_ref().map_or(sampler, sampler_of_options);
    // The checks above are those of `check_cloud_render`, and the render
    // skips the points with no reference, the only ones whose views' channel
    // counts it checks, so the only errors left are a cancel and a
    // photograph that could not be read.
    let photograph = |e: CloudRenderError| match e {
        CloudRenderError::Cancelled => PhotographReadError::Cancelled,
        CloudRenderError::Photograph(e) => e,
        e => unreachable!("the inputs were checked before the render: {e}"),
    };

    // ---- The bitmaps ----
    let bitmap_resolution = recon
        .point_set
        .patch_bitmaps_y_x_rgba
        .as_deref()
        .filter(|b| b.shape()[3] == 4)
        .map(|b| b.shape()[1]);
    if let Some(resolution) = bitmap_resolution {
        let params = KeypointSubpixelParams {
            resolution: resolution as u32,
            sampler,
            ..Default::default()
        };
        let rendered = render_patch_cloud_bitmaps(
            &cloud,
            recon,
            &views,
            pool,
            &params,
            UnreferencedPoints::Skip,
            progress,
        )
        .map_err(photograph)?;
        let set = &mut recon.point_set;
        let offsets = &set.observation_offsets;
        let has_reference = |p: usize| {
            set.reference_observations
                .as_deref()
                .and_then(|r| r.get(p))
                .and_then(|&r| usize::try_from(r).ok())
                .is_some_and(|r| r < offsets[p + 1] - offsets[p])
        };
        let written: Vec<usize> = measured
            .iter()
            .map(|&p| p as usize)
            .filter(|&p| has_reference(p))
            .collect();
        if !written.is_empty() {
            let column = set
                .patch_bitmaps_y_x_rgba
                .as_mut()
                .expect("the column was read above");
            let column = std::sync::Arc::make_mut(column);
            let centre = resolution / 2;
            for &p in &written {
                let row = rendered.bitmaps.index_axis(ndarray::Axis(0), p);
                column.index_axis_mut(ndarray::Axis(0), p).assign(&row);
                // The colour is the centre texel's, as a commit reads it,
                // where that texel carries colour; where the reference does
                // not see it, or it is excluded, the bitmap holds no colour
                // there and the point keeps the colour it had.
                if row[[centre, centre, 3]] > 0 {
                    for c in 0..3 {
                        set.points[p].color[c] = row[[centre, centre, c]];
                    }
                }
            }
        }
    }

    // ---- The readings, against the bitmaps written above ----
    if let Some(options) = reading_options {
        let read = read_cloud_observations(
            &cloud,
            recon,
            &views,
            pool,
            options.resolution as usize,
            sampler,
            progress,
        )
        .map_err(photograph)?;
        if read.options == options {
            let set = &mut recon.point_set;
            let readings = set
                .observation_readings
                .as_mut()
                .expect("the column was read above");
            for &p in &measured {
                let range =
                    set.observation_offsets[p as usize]..set.observation_offsets[p as usize + 1];
                readings.rows[range.clone()].copy_from_slice(&read.rows[range]);
            }
        }
    }
    Ok(true)
}
