// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour residual: per view of a point and per channel, what the view
//! shows less what the stored colour model predicts for it, in stops.
//!
//! `specs/core/reconstruction/colour-residual.md` is the design.
//! [`ColourResidualReader::read`] reads the residuals of one point's views,
//! given the patch frame and the views themselves, and [`colour_residuals`]
//! those of a reconstruction's points as it stores them. A view is read as
//! clearing inconsistent colour reads one (`read_view`), and its brightness
//! against its point's median as that step reads a tile's gain
//! (`read_light_gains`), once per channel.
//!
//! The residuals are `f32`: a view's light comes from 8-bit samples and a
//! residual's stated uncertainty is a few hundredths of a stop or more, while
//! an `f32` holds a value of a few stops to under a millionth of one.

use rayon::prelude::*;

use super::statistic::{ErrorModel, RecordVariance};
use super::tile_gain::{read_light_gains, tile_half, GainReading};
use super::{
    calibrated_records, read_view, record_variances, stored_resolution, surface_seen_by, ViewRead,
    ViewReadError,
};
use crate::camera::sampler::{RegionPool, SamplerChoice};
use crate::camera::{PhotographCache, PhotographReadError};
use crate::numeric::median;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::stored_bitmap::BitmapSurface;
use crate::patch::{PatchCloud, PatchCounter};
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::colour_model::{
    read_photographs, ColourModelError, PhotographColourRecord,
};
use crate::reconstruction::data::{view_direction_term_stops, PatchSurfaceHeights};
use crate::reconstruction::SfmrReconstruction;

/// What one view shows less what the stored colour model predicts for it, in
/// stops: positive where the view is brighter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColourResidual {
    /// The residual of each channel, R, G and B.
    pub stops_rgb: [f32; 3],
    /// The mean of the three channels' residuals.
    pub level_stops: f32,
    /// The root mean square, over the channels, of a channel's residual less
    /// `level_stops`.
    pub chroma_stops: f32,
    /// The size expected of `level_stops`: the root of the squared leftover
    /// of the view-direction terms, the squared standard error of the image's
    /// exposure offset and the noise of the reading.
    pub level_uncertainty_stops: f32,
    /// The size expected of `chroma_stops`: the root of the squared chromatic
    /// view spread and the squared standard error of the image's channel
    /// offsets.
    pub chroma_uncertainty_stops: f32,
    /// The texels the view was compared on: those where it and at least
    /// two `in` views read light, summed over the channels, above zero. A
    /// channel that holds no light at some of them is compared on the rest.
    pub read_texels: u32,
    /// The views the point's level was taken over: its `in` views with a
    /// reading, this one among them where it is `in`; where the channels'
    /// levels were taken over different numbers of views, the smallest. At
    /// few views a residual is smaller than the same error gives at many,
    /// since each view is part of what it is compared with.
    pub view_count: u32,
}

/// Why a view has no colour residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NoColourResidualReason {
    /// The view's image is not calibrated in the colour model.
    ImageNotCalibrated,
    /// The view's image has no photograph to hand, or one that is not the
    /// size its camera says.
    NoPhotograph,
    /// The view's point stores no patch frame to render it through.
    NoPatch,
    /// The view's point has fewer than two `in` views in calibrated images
    /// with photographs, so there is nothing to compare the view with.
    TooFewCalibratedViews,
    /// In at least one channel, no texel of the view was compared: its tile
    /// carries no data that is not clipped, it holds no light in the channel,
    /// or fewer than two `in` views hold light in it at each texel where the
    /// view does.
    NoTexelRead,
}

impl NoColourResidualReason {
    /// Every reason.
    pub const ALL: [Self; 5] = [
        Self::ImageNotCalibrated,
        Self::NoPhotograph,
        Self::NoPatch,
        Self::TooFewCalibratedViews,
        Self::NoTexelRead,
    ];

    /// The reason's name, in snake case.
    pub fn name(self) -> &'static str {
        match self {
            Self::ImageNotCalibrated => "image_not_calibrated",
            Self::NoPhotograph => "no_photograph",
            Self::NoPatch => "no_patch",
            Self::TooFewCalibratedViews => "too_few_calibrated_views",
            Self::NoTexelRead => "no_texel_read",
        }
    }
}

/// One observation of a reconstruction with its colour residual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservationColourResidual {
    /// The observation's row of the reconstruction's tracks.
    pub observation: u32,
    /// The observation's point.
    pub point: u32,
    /// The observation's image.
    pub image: u32,
    /// The residual, or why there is none.
    pub residual: Result<ColourResidual, NoColourResidualReason>,
}

/// Why the colour residuals could not be read.
#[derive(Debug)]
pub enum ColourResidualError {
    /// The reconstruction's colour model has no calibrated image.
    NotCalibrated,
    /// The reconstruction has no inline keypoints to render its views at.
    NoInlineKeypoints,
    /// A point asked for is past the reconstruction's points.
    PointOutOfRange {
        /// The point asked for.
        point: u32,
        /// The reconstruction's points.
        points: usize,
    },
    /// `views` does not hold one entry per image.
    ViewCount {
        /// The entries given.
        views: usize,
        /// The reconstruction's images.
        images: usize,
    },
    /// The patch's surface is not at the resolution the tiles are read at.
    SurfaceResolution {
        /// The surface's texels a side.
        surface: usize,
        /// The tiles' texels a side.
        tiles: usize,
    },
    /// The reconstruction's patch frames could not be read.
    PatchFrames(String),
    /// `progress` was cancelled.
    Cancelled,
    /// A read of a photograph failed.
    Photograph(PhotographReadError),
    /// The colour model could not be applied to a view.
    Model(ColourModelError),
}

impl std::fmt::Display for ColourResidualError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "colour residuals: ")?;
        match self {
            Self::NotCalibrated => write!(
                f,
                "the colour model has no calibrated image; calibrate the colour model first"
            ),
            Self::NoInlineKeypoints => write!(f, "the reconstruction has no inline keypoints"),
            Self::PointOutOfRange { point, points } => write!(
                f,
                "point {point} was asked for but the reconstruction has {points} points"
            ),
            Self::ViewCount { views, images } => {
                write!(f, "{views} views were given for {images} images")
            }
            Self::SurfaceResolution { surface, tiles } => write!(
                f,
                "the patch surface has {surface} texels a side but the tiles are read at {tiles}"
            ),
            Self::PatchFrames(e) => write!(f, "{e}"),
            Self::Cancelled => write!(f, "cancelled"),
            Self::Photograph(e) => write!(f, "{e}"),
            Self::Model(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for ColourResidualError {}

impl From<Cancelled> for ColourResidualError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<ViewReadError> for ColourResidualError {
    fn from(e: ViewReadError) -> Self {
        match e {
            ViewReadError::Photograph(PhotographReadError::Cancelled) => Self::Cancelled,
            ViewReadError::Photograph(e) => Self::Photograph(e),
            ViewReadError::Model(e) => Self::Model(e),
        }
    }
}

/// One view of a point for [`ColourResidualReader::read`].
#[derive(Clone, Copy)]
pub struct ColourResidualView<'a> {
    /// The view's image, its index in the reconstruction the reader was made
    /// from.
    pub image: u32,
    /// The image's camera, pose and photograph, or `None` where the
    /// photograph is not to hand.
    pub view: Option<ProjectedImage<'a>>,
    /// Where the photograph shows the patch centre, source-image px; `None`
    /// to read the view where the patch centre projects.
    pub keypoint: Option<[f64; 2]>,
    /// Whether the view is one of the point's: the medians and the level are
    /// taken over the `in` views, and a view that is not is compared with
    /// those and changes none of them.
    pub is_in: bool,
}

/// What the colour residuals of a reconstruction's points are read with: its
/// images' colour records and their standard errors, and the calibration's
/// figures of what the model leaves. It holds no photograph and does not
/// borrow the reconstruction, so a caller can make it once and read an edited
/// track with it again and again.
#[derive(Debug, Clone)]
pub struct ColourResidualReader {
    /// Per image, its colour record where it is calibrated.
    records: Vec<Option<PhotographColourRecord>>,
    /// Per image, the width and height its camera says it has.
    image_sizes: Vec<(u32, u32)>,
    /// Per image, the squared standard errors of its record.
    record_variances: Vec<RecordVariance>,
    /// The squared size of what the model leaves of a view's level, for a
    /// point with no view-direction term and for one with a term.
    level_leftover2: [f32; 2],
    /// The variance of a reading over its texels' squared spread over their
    /// count: `k`, or `0` where the calibration fitted no terms, whose
    /// leftover holds the readings' noise.
    noise_factor: f32,
    /// The squared size of what the model leaves of a view's chroma.
    chroma_leftover2: f32,
    /// Texels a side of the tiles.
    resolution: usize,
}

impl ColourResidualReader {
    /// The reader of `recon`'s colour model, its tiles at `recon`'s patch
    /// resolution.
    ///
    /// # Errors
    ///
    /// [`ColourResidualError::NotCalibrated`] where the colour model has no
    /// calibrated image, and [`ColourResidualError::Model`] where an image's
    /// colour record cannot be taken.
    pub fn new(recon: &SfmrReconstruction) -> Result<Self, ColourResidualError> {
        let records = calibrated_records(recon).map_err(ColourResidualError::Model)?;
        if records.iter().all(Option::is_none) {
            return Err(ColourResidualError::NotCalibrated);
        }
        let spreads = ErrorModel::with_floors([[0.0; 2]; 3], recon.colour_model().calibration());
        let (level_leftover, noise_factor) = match recon.view_direction_figures() {
            Some(figures) => (
                [figures.leftover_without_term_stops, figures.leftover_stops],
                figures.gain_noise_factor,
            ),
            None => ([spreads.common_stops; 2], 0.0),
        };
        Ok(Self {
            records,
            image_sizes: (recon.image_set.all_image_intrinsics().iter())
                .map(|camera| (camera.width, camera.height))
                .collect(),
            record_variances: record_variances(recon),
            level_leftover2: level_leftover.map(|s| s * s),
            noise_factor,
            chroma_leftover2: spreads.chromatic_stops * spreads.chromatic_stops,
            resolution: stored_resolution(recon),
        })
    }

    /// Texels a side of the tiles the reader reads: the resolution a surface
    /// given to [`Self::read`] has.
    pub fn resolution(&self) -> usize {
        self.resolution
    }

    /// The colour residuals of `views`, the views of one point with the patch
    /// `patch`: one entry per view, in order.
    ///
    /// `surface` is the point's measured height field, or `None` for a point
    /// read on the flat square of its frame. `term` is its view-direction
    /// term in `patch`'s frame, or `None` where it has none; a patch at
    /// infinity has none, and a term given for one is not used.
    ///
    /// The medians and the level are taken over the `in` views
    /// ([`ColourResidualView::is_in`]), and every other view is compared with
    /// those.
    ///
    /// ```no_run
    /// use sfmtool_core::camera::sampler::RegionPool;
    /// use sfmtool_core::patch::cloud::OrientedPatch;
    /// use sfmtool_core::progress::Progress;
    /// use sfmtool_core::reconstruction::inconsistent_colour::{
    ///     ColourResidualReader, ColourResidualView,
    /// };
    /// use sfmtool_core::SfmrReconstruction;
    ///
    /// # fn run(
    /// #     recon: &SfmrReconstruction, patch: &OrientedPatch, term: Option<[f32; 3]>,
    /// #     views: &[ColourResidualView<'_>],
    /// # ) -> Result<(), Box<dyn std::error::Error>> {
    /// let reader = ColourResidualReader::new(recon)?;
    /// let pool = RegionPool::for_kernel_call();
    /// for residual in reader.read(patch, None, term, views, &pool, &Progress::none())? {
    ///     match residual {
    ///         Ok(r) => println!(
    ///             "{:+.2} ± {:.2} level, {:.2} ± {:.2} chroma",
    ///             r.level_stops, r.level_uncertainty_stops,
    ///             r.chroma_stops, r.chroma_uncertainty_stops,
    ///         ),
    ///         Err(reason) => println!("- ({})", reason.name()),
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// [`ColourResidualError::SurfaceResolution`] for a surface not at
    /// [`Self::resolution`], [`ColourResidualError::Cancelled`] for a
    /// cancelled call, which is looked for before each view is read,
    /// [`ColourResidualError::Photograph`] for a photograph read that failed,
    /// and [`ColourResidualError::Model`] where a view cannot be taken into
    /// the common colour space.
    pub fn read(
        &self,
        patch: &OrientedPatch,
        surface: Option<&PatchSurfaceHeights>,
        term: Option<[f32; 3]>,
        views: &[ColourResidualView<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<Vec<Result<ColourResidual, NoColourResidualReason>>, ColourResidualError> {
        let r = self.resolution;
        if let Some(surface) = surface.filter(|surface| surface.resolution() != r) {
            return Err(ColourResidualError::SurfaceResolution {
                surface: surface.resolution(),
                tiles: r,
            });
        }
        let term = term.filter(|_| patch.w != 0.0);
        let mut residuals = vec![Err(NoColourResidualReason::NoTexelRead); views.len()];

        // ---- The views to read ----
        let mut readable: Vec<(usize, ProjectedImage<'_>, &PhotographColourRecord)> = Vec::new();
        for (k, view) in views.iter().enumerate() {
            let record = (self.records.get(view.image as usize)).and_then(Option::as_ref);
            // A record's vignetting is laid out for its camera's size.
            let photograph = (view.view).filter(|photograph| {
                let size = self.image_sizes.get(view.image as usize).copied();
                let camera = (photograph.camera.width, photograph.camera.height);
                size == Some(camera) && size == Some(photograph.source.layout().level_size(0))
            });
            match (record, photograph) {
                (None, _) => residuals[k] = Err(NoColourResidualReason::ImageNotCalibrated),
                (_, None) => residuals[k] = Err(NoColourResidualReason::NoPhotograph),
                (Some(record), Some(photograph)) => readable.push((k, photograph, record)),
            }
        }
        if readable.iter().filter(|&&(k, ..)| views[k].is_in).count() < 2 {
            for (k, ..) in readable {
                residuals[k] = Err(NoColourResidualReason::TooFewCalibratedViews);
            }
            return Ok(residuals);
        }

        // ---- Per view, its light and what the term says of its direction ----
        let how = ViewRead {
            resolution: r,
            sampler: SamplerChoice::default(),
            pool,
        };
        // Per readable view and texel, the light of each channel; `None`
        // where the view does not read the texel.
        let mut lights: Vec<Vec<Option<[f32; 3]>>> = Vec::with_capacity(readable.len());
        let mut predicted: Vec<f32> = Vec::with_capacity(readable.len());
        for &(k, photograph, record) in &readable {
            progress.check_cancel()?;
            let surface = surface.map(|s| surface_seen_by(patch, s.clone(), &photograph));
            let view = read_view(
                patch,
                surface.as_ref(),
                k,
                &photograph,
                views[k].keypoint,
                record,
                RecordVariance::default(),
                &how,
                progress,
            )?;
            lights.push(
                (view.read.iter().zip(&view.encoded))
                    .map(|(&read, encoded)| {
                        read.then(|| encoded.map(sfmtool_sfmr_format::colour_srgb_decode))
                    })
                    .collect(),
            );
            predicted.push(term.map_or(0.0, |term| {
                view_direction_term_stops(term, view.direction_in_patch.map(f64::from)) as f32
            }));
        }

        // ---- x_jc, and the reading the noise is stated from ----
        // Zero light has no logarithm: `read_light_gains` leaves out a texel
        // where the light it is given is zero, so a channel at zero is left
        // out of that channel's reading alone.
        let is_in = |j: usize| views[readable[j].0].is_in;
        let gains = |light: &dyn Fn([f32; 3]) -> f32| -> Vec<Option<GainReading>> {
            read_light_gains(
                readable.len(),
                r * r,
                is_in,
                |j, t| lights[j][t].map(light),
                |t| tile_half(t, r),
            )
        };
        let channels = [0, 1, 2].map(|c| gains(&move |light: [f32; 3]| light[c]));
        let summed = gains(&|light: [f32; 3]| light.iter().sum());

        // ---- s_c, and the residuals ----
        // A channel's level is over the `in` views with a reading in that
        // channel, whatever they have in the others. Where any view has a
        // reading, at least two `in` views have one.
        let above = |c: usize, j: usize| channels[c][j].map(|x| x.gain - predicted[j]);
        let of_in = [0, 1, 2].map(|c| -> Vec<f32> {
            (0..readable.len())
                .filter(|&j| is_in(j))
                .filter_map(|j| above(c, j))
                .collect()
        });
        let level = [0, 1, 2].map(|c| median(&of_in[c]));
        let view_count = of_in[0].len().min(of_in[1].len()).min(of_in[2].len());
        for (j, &(k, ..)) in readable.iter().enumerate() {
            let ([Some(red), Some(green), Some(blue)], Some(reading)) =
                ([0, 1, 2].map(|c| above(c, j)), &summed[j])
            else {
                continue;
            };
            let above = [red, green, blue];
            let stops_rgb = [0, 1, 2].map(|c| above[c] - level[c]);
            let level_stops = stops_rgb.iter().sum::<f32>() / 3.0;
            let chroma2 = (stops_rgb.iter())
                .map(|r| (r - level_stops) * (r - level_stops))
                .sum::<f32>()
                / 3.0;
            let record = self.record_variances[views[k].image as usize];
            residuals[k] = Ok(ColourResidual {
                stops_rgb,
                level_stops,
                chroma_stops: chroma2.sqrt(),
                level_uncertainty_stops: (self.level_leftover2[usize::from(term.is_some())]
                    + record.exposure
                    + reading.noise2(self.noise_factor))
                .sqrt(),
                chroma_uncertainty_stops: (self.chroma_leftover2 + record.channel).sqrt(),
                read_texels: reading.texels as u32,
                view_count: view_count as u32,
            });
        }
        Ok(residuals)
    }
}

/// The colour residual of every observation of `points`, or of every point of
/// `recon` with `None`, from its photographs read through `photographs`: only
/// those of the calibrated images the points observe are read. The entries
/// are in the order of `points`, each point's in track order, so with `None`
/// entry `i` is observation `i` of `recon`.
///
/// Every point is read as `recon` stores it, with all its views `in`:
/// its keypoints, its patch frame, its measured surface where it has one and
/// its view-direction term where it has one
/// ([`ColourResidualReader::read`]). A point held or ranged by a constraint
/// has residuals as any other does. `progress` receives the phases
/// `decode photographs` and `read colour residuals`, the second counting
/// points. The result does not depend on the thread count.
///
/// ```no_run
/// use sfmtool_core::camera::sampler::RegionPool;
/// use sfmtool_core::camera::PhotographCache;
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::reconstruction::inconsistent_colour::colour_residuals;
/// use sfmtool_core::SfmrReconstruction;
///
/// # fn run(recon: &SfmrReconstruction) -> Result<(), Box<dyn std::error::Error>> {
/// let photographs = PhotographCache::new(Default::default());
/// let pool = RegionPool::for_kernel_call();
/// // The views of point 7.
/// for o in colour_residuals(recon, &photographs, Some(&[7]), &pool, &Progress::none())? {
///     match o.residual {
///         Ok(r) => println!("image {}: {:+.3} stops", o.image, r.level_stops),
///         Err(reason) => println!("image {}: {}", o.image, reason.name()),
///     }
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// As [`colour_residuals_at_views`].
pub fn colour_residuals(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    points: Option<&[u32]>,
    pool: &RegionPool,
    progress: &Progress<'_>,
) -> Result<Vec<ObservationColourResidual>, ColourResidualError> {
    can_read_colour_residuals(recon, points)?;
    let set = &recon.point_set;
    let model = recon.colour_model().model();
    let mut wanted = vec![points.is_none(); recon.image_count()];
    for &point in points.unwrap_or_default() {
        for row in
            set.observation_offsets[point as usize]..set.observation_offsets[point as usize + 1]
        {
            wanted[set.tracks[row].image_index as usize] = true;
        }
    }
    for (wanted, record) in wanted.iter_mut().zip(model.images()) {
        *wanted &= record.calibrated;
    }
    let [decode, rest] = progress.split([1.0, 1.0]);
    let read = read_photographs(recon, photographs, Some(&wanted), &decode)?;
    colour_residuals_at_views(recon, &read.available_views(), points, pool, &rest)
}

/// [`colour_residuals`] with each image's view given: its intrinsics, its
/// pose and its photograph, or `None` for an image whose photograph is not to
/// hand.
///
/// # Errors
///
/// [`ColourResidualError::ViewCount`] where `views` does not hold one entry
/// per image, the error of [`can_read_colour_residuals`],
/// [`ColourResidualError::PatchFrames`] where the stored patch frames cannot
/// be read, and the errors of [`ColourResidualReader::read`].
pub fn colour_residuals_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    points: Option<&[u32]>,
    pool: &RegionPool,
    progress: &Progress<'_>,
) -> Result<Vec<ObservationColourResidual>, ColourResidualError> {
    can_read_colour_residuals(recon, points)?;
    if views.len() != recon.image_count() {
        return Err(ColourResidualError::ViewCount {
            views: views.len(),
            images: recon.image_count(),
        });
    }
    let Some(keypoints) = recon.keypoints_xy() else {
        return Err(ColourResidualError::NoInlineKeypoints);
    };
    let reader = ColourResidualReader::new(recon)?;
    let set = &recon.point_set;
    let mut patches: Vec<Option<OrientedPatch>> = vec![None; recon.point_count()];
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .map_err(|e| ColourResidualError::PatchFrames(e.to_string()))?;
    if let Some(cloud) = cloud {
        for (patch, p) in cloud.patches.into_iter().zip(cloud.point_indexes) {
            patches[p as usize] = Some(patch);
        }
    }

    let phase = progress.phase("read colour residuals");
    let read_point = |p: usize| -> Result<Vec<ObservationColourResidual>, ColourResidualError> {
        let rows = set.observation_offsets[p]..set.observation_offsets[p + 1];
        let residuals = match &patches[p] {
            None => vec![Err(NoColourResidualReason::NoPatch); rows.len()],
            Some(patch) => {
                let of_point: Vec<ColourResidualView<'_>> = (rows.clone())
                    .map(|row| {
                        let image = set.tracks[row].image_index;
                        ColourResidualView {
                            image,
                            view: views[image as usize],
                            keypoint: Some([0, 1].map(|axis| f64::from(keypoints[[row, axis]]))),
                            is_in: true,
                        }
                    })
                    .collect();
                let surface = BitmapSurface::of_new_observation(set, p);
                reader.read(
                    patch,
                    surface.as_ref().map(|surface| &surface.heights),
                    set.view_direction_term(p),
                    &of_point,
                    pool,
                    &phase,
                )?
            }
        };
        Ok((rows.zip(residuals))
            .map(|(row, residual)| ObservationColourResidual {
                observation: row as u32,
                point: p as u32,
                image: set.tracks[row].image_index,
                residual,
            })
            .collect())
    };
    let wanted: Vec<usize> = match points {
        Some(points) => points.iter().map(|&p| p as usize).collect(),
        None => (0..recon.point_count()).collect(),
    };
    let counter = PatchCounter::new(wanted.len(), "points", &phase);
    let read: Vec<Result<_, ColourResidualError>> = (wanted.into_par_iter())
        .filter_map(|p| {
            if phase.is_cancelled() {
                return None;
            }
            let result = read_point(p);
            counter.finished();
            Some(result)
        })
        .collect();
    phase.check_cancel()?;
    let read: Vec<Vec<_>> = read.into_iter().collect::<Result<_, _>>()?;
    Ok(read.into_iter().flatten().collect())
}

/// `Ok` where the colour residuals of `points`, or of every point with
/// `None`, can be read from `recon`, and otherwise the error
/// [`colour_residuals_at_views`] returns before it renders a view:
/// [`ColourResidualError::NotCalibrated`] where the colour model has no
/// calibrated image, [`ColourResidualError::NoInlineKeypoints`] where the
/// reconstruction has no inline keypoints, and
/// [`ColourResidualError::PointOutOfRange`] for a point past its points. That
/// function makes this check itself; a caller that reads photographs for it
/// can make it first.
pub fn can_read_colour_residuals(
    recon: &SfmrReconstruction,
    points: Option<&[u32]>,
) -> Result<(), ColourResidualError> {
    let model = recon.colour_model().model();
    if !model.images().iter().any(|record| record.calibrated) {
        return Err(ColourResidualError::NotCalibrated);
    }
    if recon.keypoints_xy().is_none() {
        return Err(ColourResidualError::NoInlineKeypoints);
    }
    let count = recon.point_count();
    match (points.unwrap_or_default().iter()).find(|&&point| point as usize >= count) {
        Some(&point) => Err(ColourResidualError::PointOutOfRange {
            point,
            points: count,
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests;
