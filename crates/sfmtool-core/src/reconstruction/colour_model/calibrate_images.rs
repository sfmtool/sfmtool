// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Calibrating the images a colour model holds as not calibrated against
//! its calibrated images, whose records and whose cameras' vignetting stay
//! as they are: each view of such an image is compared with the calibrated
//! views of its point, and the image's record is the robust location of
//! those gains.

use nalgebra::Vector3;
use rayon::prelude::*;
use sfmtool_params::{Params, Values};
use sfmtool_sfmr_format::ViewDirectionTermFigures;

use crate::camera::sampler::{RegionPool, SamplerChoice};
use crate::camera::{PhotographCache, PhotographReadError};
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::{PatchCloud, PatchCounter};
use crate::progress::Progress;
use crate::{progress_note, SfmrReconstruction};

use super::calibrate::{
    per_image, per_image_errors, point_tiles, read_photographs, record_refusal,
    record_standard_errors, render_view, seen_and_clipped, RenderedView,
};
use super::fit::huber_location;
use super::gains::{
    own_texels, read_gains_against_references, GainScratch, ReferencedPoint, ResponseTables,
    UncalibratedView,
};
use super::{
    ColourCalibrationError, ColourCalibrationOptions, ColourModel, ImageColourRecord,
    ImageRecordPart, ImageRecordStandardErrors,
};

/// A colour model whose calibrated records are settled, with what the
/// calibration that settled them reported: the input of
/// [`calibrate_uncalibrated_images`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SettledColourCalibration<'a> {
    /// The model: one record per image of the reconstruction and one
    /// vignetting per camera. Its calibrated records and every camera's
    /// vignetting are held as they are.
    pub model: &'a ColourModel,
    /// Per image, its connected set, as
    /// [`ColourCalibration::image_connected_sets`](super::ColourCalibration::image_connected_sets)
    /// numbers them. Only the entries of calibrated images are read; an
    /// image added since the calibration can hold any number.
    pub image_connected_sets: &'a [u32],
    /// The part of the held-out leftover of the calibration that settled the
    /// model common to the channels, in stops
    /// ([`ColourCalibration::held_out_leftover_common_stops`](super::ColourCalibration::held_out_leftover_common_stops)):
    /// what the standard error of a newly fitted exposure offset is judged
    /// against. Finite and not negative.
    pub held_out_leftover_common_stops: f32,
    /// Its chromatic part, in stops
    /// ([`ColourCalibration::held_out_leftover_chromatic_stops`](super::ColourCalibration::held_out_leftover_chromatic_stops)):
    /// what the standard error of newly fitted channel offsets is judged
    /// against. Finite and not negative.
    pub held_out_leftover_chromatic_stops: f32,
    /// The part of the common and of the chromatic leftover the errors of its
    /// half fits' records are
    /// ([`ColourCalibration::held_out_record_variance_ratio_common`](super::ColourCalibration::held_out_record_variance_ratio_common)),
    /// which is taken out of them where they stand for the spread of an
    /// image's views. Finite and not negative; `0` where it was not
    /// measured, which takes nothing out.
    pub held_out_record_variance_ratios: [f32; 2],
    /// The view-direction terms fitted beside the model's records, `None`
    /// where no point has one.
    pub view_direction_terms: Option<SettledViewDirectionTerms<'a>>,
}

/// The view-direction terms of a settled calibration
/// ([`SettledColourCalibration::view_direction_terms`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SettledViewDirectionTerms<'a> {
    /// Per point of the reconstruction, its coefficients along its patch
    /// frame's unit `u`, unit `v` and outward normal, in stops, and `None`
    /// for a point with no term. A point past the end has none.
    pub coefficients: &'a [Option<[f32; 3]>],
    /// The share of the variance of a view's gain about its point's level
    /// that is left once its term is known: the square of
    /// `leftover_stops / leftover_without_term_stops` of the figures
    /// ([`ViewDirectionTermFigures`]). From 0 to 1.
    pub leftover_share: f32,
}

impl<'a> SettledViewDirectionTerms<'a> {
    /// The terms `coefficients` with the share `figures` give.
    pub fn new(coefficients: &'a [Option<[f32; 3]>], figures: &ViewDirectionTermFigures) -> Self {
        let share = (figures.leftover_stops / figures.leftover_without_term_stops).powi(2);
        Self {
            coefficients,
            leftover_share: if share.is_finite() {
                share.clamp(0.0, 1.0)
            } else {
                1.0
            },
        }
    }
}

/// The settings of [`calibrate_uncalibrated_images`]: those of the joint
/// calibration ([`ColourCalibrationOptions`]) but its rounds and their
/// tolerance, since an image's record is fitted in no rounds. Each has the
/// joint calibration's default and range.
#[derive(Debug, Clone, Copy, PartialEq, Params)]
pub struct UncalibratedImageCalibrationOptions {
    /// One more than the calibrated views that a point needs for a view of it to
    /// be compared with them, as many as a point needs in the joint calibration.
    /// A view is never compared with fewer than two. It also sets how many of
    /// the calibrated views must see a texel for the texel to be read, one fewer
    /// than this and never fewer than two.
    #[param(range = 2..)]
    pub min_observations: usize,
    /// The fewest texels a view needs at a point, those it sees that enough of
    /// the point's calibrated views see and neither it nor they clip. A view
    /// with fewer is not used at that point.
    #[param(range = 1..)]
    pub min_texels: usize,
    /// The share of a view's texels at a point, those with the smallest
    /// residuals, that its gain is fitted on. It has to be above 0.
    #[param(range = 0.0..=1.0)]
    pub trim_share: f32,
    /// The sampler each view's tile is rendered with.
    pub sampler: SamplerChoice,
}

impl Default for UncalibratedImageCalibrationOptions {
    fn default() -> Self {
        let ColourCalibrationOptions {
            min_observations,
            min_texels,
            trim_share,
            sampler,
            ..
        } = ColourCalibrationOptions::default();
        Self {
            min_observations,
            min_texels,
            trim_share,
            sampler,
        }
    }
}

impl UncalibratedImageCalibrationOptions {
    /// Check that every option is in its range, as
    /// [`ColourCalibrationOptions::validate`] checks the same options of the
    /// joint calibration. The calibration checks its options this way before it
    /// reads anything.
    pub fn validate(&self) -> Result<(), ColourCalibrationError> {
        let Self {
            min_observations,
            min_texels,
            trim_share,
            sampler,
        } = *self;
        ColourCalibrationOptions {
            min_observations,
            min_texels,
            trim_share,
            sampler,
            ..Default::default()
        }
        .validate()
    }
}

/// What [`calibrate_uncalibrated_images`] did with one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Values)]
pub enum ImageCalibrationOutcome {
    /// The image was calibrated in the model given: its record was not
    /// read as an unknown and is unchanged.
    AlreadyCalibrated,
    /// The image was not calibrated, and its record was fitted and kept.
    NewlyCalibrated,
    /// The image was not calibrated and the data do not determine its
    /// record: it keeps the identity record and stays not calibrated.
    NotCalibrated,
}

impl ImageCalibrationOutcome {
    /// The outcome's name in a report: `already_calibrated`,
    /// `newly_calibrated` or `not_calibrated`.
    pub fn name(self) -> &'static str {
        match self {
            Self::AlreadyCalibrated => "already_calibrated",
            Self::NewlyCalibrated => "newly_calibrated",
            Self::NotCalibrated => "not_calibrated",
        }
    }
}

/// Why [`calibrate_uncalibrated_images`] left an image not calibrated.
#[derive(Debug, Clone, Copy, PartialEq, Values)]
pub enum UncalibratedImageReason {
    /// No view of the image could be compared with calibrated views: none
    /// of its observations is of a point with enough calibrated views of
    /// one connected set, with their photographs to hand, and enough
    /// texels the view and enough of them see unclipped. No record was
    /// fitted.
    NoComparableView,
    /// A record was fitted, and the standard error of its exposure offset
    /// is not below the held-out leftover common to the channels, or that
    /// of its channel offsets not below the chromatic leftover. `part` is
    /// the one furthest above its leftover, as a ratio of the two, one whose
    /// leftover is 0 counting as furthest; with two as far, the exposure
    /// offset. `standard_error_stops` and `held_out_leftover_stops` are the
    /// two figures of that part. The leftover is read whole on both sides:
    /// the standard error judged is never less than it over the square root
    /// of the number of views, where the one reported
    /// ([`UncalibratedImageCalibration::image_record_standard_errors`])
    /// leaves the errors of the half fits' records out of it.
    StandardError {
        /// The part furthest above its leftover.
        part: ImageRecordPart,
        /// The standard error it was judged by.
        #[value(unit = "stops")]
        standard_error_stops: f32,
        /// The leftover it was judged against.
        #[value(unit = "stops")]
        held_out_leftover_stops: f32,
    },
}

impl UncalibratedImageReason {
    /// The reason's name in a report: `no_comparable_view` or
    /// `standard_error`.
    pub fn name(self) -> &'static str {
        match self {
            Self::NoComparableView => "no_comparable_view",
            Self::StandardError { .. } => "standard_error",
        }
    }
}

/// A colour model with the records of some of its images newly fitted, and
/// what the fit measured: the result of [`calibrate_uncalibrated_images`].
///
/// Its [`Values`] are what the calibration measured. The model is not among them,
/// since the reconstruction that
/// [`SfmrReconstruction::calibrate_uncalibrated_images`] returns holds it. The
/// standard errors that are `NaN` here, those of an image that was calibrated
/// already, are `null` among the values.
#[derive(Debug, Clone, PartialEq, Values)]
pub struct UncalibratedImageCalibration {
    /// The model given, with the record of every
    /// [`ImageCalibrationOutcome::NewlyCalibrated`] image set and marked
    /// calibrated. Every other record and every camera's vignetting is the
    /// model's, bit for bit. It is not recentred.
    #[value(skip)]
    pub model: ColourModel,
    /// Per image, what was done with it.
    #[value(with = per_image)]
    pub image_outcomes: Vec<ImageCalibrationOutcome>,
    /// Per image, why it was left not calibrated: `Some` exactly for an
    /// image whose outcome is [`ImageCalibrationOutcome::NotCalibrated`].
    #[value(with = per_image)]
    pub not_calibrated_reasons: Vec<Option<UncalibratedImageReason>>,
    /// Per image, its connected set: the sets given, with each newly
    /// calibrated image in the set of the calibrated images it was fitted
    /// against. The entry of an image that stays not calibrated is the one
    /// given.
    #[value(with = per_image)]
    pub image_connected_sets: Vec<u32>,
    /// Per image that was not calibrated, how many of its views its record
    /// was fitted on; `0` for an image that was calibrated already.
    #[value(with = per_image)]
    pub image_observation_counts: Vec<u32>,
    /// The points with a view a record was fitted on.
    pub point_count: usize,
    /// The views the records were fitted on: the sum of
    /// [`Self::image_observation_counts`].
    pub observation_count: usize,
    /// Over the views of images that were not calibrated, at points with
    /// enough calibrated views in one connected set: the texels the view
    /// sees that as many of the point's calibrated views see as a point
    /// needs calibrated views.
    pub common_texel_count: u64,
    /// Of those, the texels left out because the photograph is clipped
    /// under the sample in the view or in a calibrated view of the point
    /// that sees the texel.
    pub clipped_texel_count: u64,
    /// Per image, the standard errors of the record fitted, in stops, of its
    /// exposure offset and of its channel offsets: `max(s, L) / sqrt(n)`,
    /// with `n` the views the record was fitted on, `s` the robust standard
    /// deviation of what those views measure the record as less the record,
    /// of its mean over the three channels for the exposure offset and of
    /// each channel's difference from that mean for the channel offsets,
    /// and `L` the part of the held-out leftover given for each, over the
    /// square root of one plus the record variance ratio given. An image is
    /// newly calibrated where both, with the leftover whole in place of `L`,
    /// are below that leftover. [`ImageRecordStandardErrors::INFINITY`] for an
    /// image that was not calibrated and has no such view, and
    /// [`ImageRecordStandardErrors::NAN`] for an image that was calibrated
    /// already, whose record this call did not measure.
    #[value(with = per_image_errors)]
    pub image_record_standard_errors: Vec<ImageRecordStandardErrors>,
    /// The held-out leftover common to the channels given, which the
    /// exposure offsets' standard errors were judged against.
    #[value(unit = "stops")]
    pub held_out_leftover_common_stops: f32,
    /// The chromatic held-out leftover given, which the channel offsets'
    /// standard errors were judged against.
    #[value(unit = "stops")]
    pub held_out_leftover_chromatic_stops: f32,
    /// The options the calibration ran with.
    pub options: UncalibratedImageCalibrationOptions,
}

/// Calibrate the images `settled.model` holds as not calibrated against its
/// calibrated images, reading `recon`'s photographs through `photographs`.
///
/// Each image's photograph is `recon`'s workspace directory joined with the
/// image's name, read in a phase `decode photographs`
/// ([`PhotographCache::get_many`]). Only the photographs the fit reads are
/// decoded: those of the images that are not calibrated, and of the
/// calibrated images that observe a point one of them observes. A
/// photograph that cannot be read, or is not the size its camera says, is
/// left out. The rest is [`calibrate_uncalibrated_images_at_views`], which
/// this calls with the views it read; see there for what is fitted and
/// reported. `pool` is the region pool the caller made for this call.
///
/// ```no_run
/// use sfmtool_core::camera::sampler::RegionPool;
/// use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::reconstruction::colour_model::{
///     calibrate_colour_model, calibrate_uncalibrated_images, ColourCalibrationOptions,
///     SettledColourCalibration, SettledViewDirectionTerms, UncalibratedImageCalibrationOptions,
/// };
/// use sfmtool_core::SfmrReconstruction;
///
/// # fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let photographs = PhotographCache::new(PhotographCacheOptions::default());
/// let before = SfmrReconstruction::load("scene.sfmr".as_ref(), &Progress::none())?;
/// let joint = calibrate_colour_model(
///     &before,
///     &photographs,
///     None,
///     &RegionPool::for_kernel_call(),
///     &ColourCalibrationOptions::default(),
///     &Progress::none(),
/// )?;
///
/// // The same reconstruction with one image added at the end.
/// let after = SfmrReconstruction::load("scene-with-one-more.sfmr".as_ref(), &Progress::none())?;
/// let images: Vec<Option<usize>> = (0..before.image_count()).map(Some).chain([None]).collect();
/// let cameras: Vec<Option<usize>> = (0..before.camera_count()).map(Some).collect();
/// let model = joint.model.rearranged(&images, &cameras)?;
/// let mut sets = joint.image_connected_sets.clone();
/// sets.push(0); // Not read: the added image is not calibrated.
/// let added = calibrate_uncalibrated_images(
///     &after,
///     &photographs,
///     &RegionPool::for_kernel_call(),
///     &SettledColourCalibration {
///         model: &model,
///         image_connected_sets: &sets,
///         held_out_leftover_common_stops: joint.held_out_leftover_common_stops,
///         held_out_leftover_chromatic_stops: joint.held_out_leftover_chromatic_stops,
///         held_out_record_variance_ratios: [
///             joint.held_out_record_variance_ratio_common,
///             joint.held_out_record_variance_ratio_chromatic,
///         ],
///         view_direction_terms: (joint.view_direction_term.as_ref())
///             .map(|f| SettledViewDirectionTerms::new(&joint.point_view_direction_terms, f)),
///     },
///     &UncalibratedImageCalibrationOptions::default(),
///     &Progress::none(),
/// )?;
/// println!("{}", added.image_outcomes[before.image_count()].name());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// As [`calibrate_uncalibrated_images_at_views`].
pub fn calibrate_uncalibrated_images(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    pool: &RegionPool,
    settled: &SettledColourCalibration<'_>,
    options: &UncalibratedImageCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<UncalibratedImageCalibration, ColourCalibrationError> {
    options.validate()?;
    validate_settled(recon, settled)?;
    let [decode, rest] = progress.split([1.0, 5.0]);
    // The images the fit reads: every image that observes a point an image
    // that is not calibrated observes.
    let records = settled.model.images();
    let set = &recon.point_set;
    let mut wanted = vec![false; records.len()];
    for p in 0..recon.point_count() {
        let observations = &set.tracks[set.observation_offsets[p]..set.observation_offsets[p + 1]];
        if (observations.iter()).any(|o| !records[o.image_index as usize].calibrated) {
            for observation in observations {
                wanted[observation.image_index as usize] = true;
            }
        }
    }
    let read = read_photographs(recon, photographs, Some(&wanted), &decode)?;
    calibrate_uncalibrated_images_at_views(
        recon,
        &read.available_views(),
        pool,
        settled,
        options,
        &rest,
    )
}

/// Calibrate the images `settled.model` holds as not calibrated against its
/// calibrated images, given each image's view: its intrinsics, its pose and
/// its photograph, or `None` for an image whose photograph is not to hand.
///
/// **What is held.** The record of every calibrated image and every
/// camera's vignetting, with its covered radius, are returned bit for bit.
/// Nothing is recentred, so everything computed through those records
/// stays valid; the recentring constraint then holds over the images that
/// were calibrated before, and not over those this call adds
/// ([`ColourModel::recentring_residual_among`]). A camera gets no curve
/// here: one with no kept vignetting or a covered radius of zero, as a
/// camera all of whose images are new has, keeps that, and only
/// [`calibrate_colour_model`](super::calibrate_colour_model) fits a curve.
///
/// **What is used.** For an image that is not calibrated, each of its
/// observations of a point that has a patch frame and at least
/// [`min_observations`](UncalibratedImageCalibrationOptions::min_observations)` − 1`
/// observations in calibrated images with a view, and never fewer than
/// two, all of one connected set: as many views to compare with as a view
/// has in the joint calibration. A point seen only by images that are not
/// calibrated is not used, and neither is a view of another image that is
/// not calibrated: its colours can be stops off. The calibrated views have
/// their own texels among themselves as the views of a point have in the
/// joint calibration, a texel being read where as many of them see it as
/// the point needs calibrated views, and none that sees it clips it. Of
/// those texels the observation is read on the ones it sees and does not
/// clip, each against the calibrated views that have it; an observation
/// left with fewer than
/// [`min_texels`](UncalibratedImageCalibrationOptions::min_texels) is not used. Where
/// an image's usable observations compare with calibrated views of more
/// than one connected set, those of the set with the most are used.
///
/// **What is fitted.** Per view and channel, `y`: `−log2` of the trimmed
/// gain that maps the view's linear tile, divided by its camera's
/// vignetting as held, onto the per-texel median of the point's calibrated
/// views that have the texel, each divided by its record and vignetting.
/// From it the point's own term is taken: the median of the same `y` of
/// each calibrated view against the other calibrated views, which is what a
/// gain read against a median of views is off by at this point when the
/// record is right. The
/// difference is the image's `Δt + c_ch` as one view measures it. It is
/// fitted with no factor, since the view is in no median it is compared
/// with, and reading it again through the fitted record would give the
/// same record, so there are no rounds. The image's record in a channel is the Huber estimate of the
/// location of those differences, over the views with one in every
/// channel. Each image is fitted on its own: its record does not depend on
/// which other images are not calibrated.
///
/// **What is kept.** An image is calibrated by the rule of the joint
/// calibration: where the standard error of its exposure offset, read with
/// the leftover whole, is below `settled.held_out_leftover_common_stops` and
/// that of its channel offsets below
/// `settled.held_out_leftover_chromatic_stops`. An
/// image that fails keeps the identity record and stays not calibrated. Calling again
/// with the result compares the images still not calibrated with those
/// this call calibrated as well.
///
/// `progress` receives a phase `render tiles` that counts the points
/// passed and a phase `fit colour records` that counts the images fitted,
/// of those not calibrated, each count never decreasing. The photographs
/// are read through `pool`, the region pool the caller made for this call.
///
/// # Errors
///
/// [`ColourCalibrationError::Options`] for an option out of its range;
/// [`ColourCalibrationError::ModelSize`] for a model that does not hold one
/// record per image and one vignetting per camera of `recon`,
/// [`ColourCalibrationError::ConnectedSetCount`] for connected sets that do
/// not hold one entry per image and
/// [`ColourCalibrationError::HeldOutLeftover`] for a leftover that is not
/// finite or is negative, which a calibration that calibrated no image
/// reports, and [`ColourCalibrationError::HeldOutRecordVarianceRatio`] for
/// such a ratio; [`ColourCalibrationError::NoInlineKeypoints`],
/// [`ColourCalibrationError::PatchFrames`] and
/// [`ColourCalibrationError::ViewCount`] for a reconstruction or views the
/// calibration cannot read; [`ColourCalibrationError::Cancelled`] when
/// `progress` was cancelled; and [`ColourCalibrationError::Photograph`]
/// when a read of a photograph failed.
pub fn calibrate_uncalibrated_images_at_views(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    settled: &SettledColourCalibration<'_>,
    options: &UncalibratedImageCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<UncalibratedImageCalibration, ColourCalibrationError> {
    options.validate()?;
    validate_settled(recon, settled)?;
    let image_count = recon.image_count();
    if views.len() != image_count {
        return Err(ColourCalibrationError::ViewCount {
            views: views.len(),
            images: image_count,
        });
    }
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .map_err(|e| ColourCalibrationError::PatchFrames(e.to_string()))?;
    let [render, fit] = progress.split([3.0, 1.0]);
    let rendered = match &cloud {
        Some(cloud) if !cloud.patches.is_empty() => {
            if recon.keypoints_xy().is_none() {
                return Err(ColourCalibrationError::NoInlineKeypoints);
            }
            let mut phase = render.phase("render tiles");
            let rendered = render_points(cloud, recon, views, pool, settled, options, &phase)?;
            progress_note!(
                phase,
                "{} of {} points used",
                rendered.points.len(),
                cloud.patches.len()
            );
            rendered
        }
        _ => Referenced::default(),
    };
    let mut phase = fit.phase("fit colour records");
    let calibration = calibrate_images_from_tiles(&rendered, settled, options, &phase)?;
    let count = |outcome| {
        (calibration.image_outcomes.iter())
            .filter(|&&o| o == outcome)
            .count()
    };
    progress_note!(
        phase,
        "{} newly calibrated, {} left not calibrated",
        count(ImageCalibrationOutcome::NewlyCalibrated),
        count(ImageCalibrationOutcome::NotCalibrated)
    );
    Ok(calibration)
}

/// `Ok` where `settled` fits `recon` and its leftover can be judged against.
fn validate_settled(
    recon: &SfmrReconstruction,
    settled: &SettledColourCalibration<'_>,
) -> Result<(), ColourCalibrationError> {
    let (images, cameras) = (recon.image_count(), recon.camera_count());
    let model = settled.model;
    if model.images().len() != images || model.vignetting().len() != cameras {
        return Err(ColourCalibrationError::ModelSize {
            model_images: model.images().len(),
            model_cameras: model.vignetting().len(),
            images,
            cameras,
        });
    }
    validate_settled_sizes(settled)
}

/// `Ok` where `settled`'s connected sets hold one entry per image of its
/// model and its leftover is finite and not negative.
fn validate_settled_sizes(
    settled: &SettledColourCalibration<'_>,
) -> Result<(), ColourCalibrationError> {
    let images = settled.model.images().len();
    if settled.image_connected_sets.len() != images {
        return Err(ColourCalibrationError::ConnectedSetCount {
            sets: settled.image_connected_sets.len(),
            images,
        });
    }
    for (part, value) in [
        (
            ImageRecordPart::ExposureOffset,
            settled.held_out_leftover_common_stops,
        ),
        (
            ImageRecordPart::ChannelOffsets,
            settled.held_out_leftover_chromatic_stops,
        ),
    ] {
        if !(value.is_finite() && value >= 0.0) {
            return Err(ColourCalibrationError::HeldOutLeftover { part, value });
        }
    }
    for value in settled.held_out_record_variance_ratios {
        if !(value.is_finite() && value >= 0.0) {
            return Err(ColourCalibrationError::HeldOutRecordVarianceRatio { value });
        }
    }
    if let Some(terms) = settled.view_direction_terms {
        let finite = |b: &[f32; 3]| b.iter().all(|b| b.is_finite());
        if !(0.0..=1.0).contains(&terms.leftover_share)
            || !terms.coefficients.iter().flatten().all(finite)
        {
            return Err(ColourCalibrationError::ViewDirectionTerms);
        }
    }
    Ok(())
}

/// The tiles the calibration of uncalibrated images reads, with the counts
/// taken while rendering.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Referenced {
    /// The usable points, in point order.
    pub points: Vec<ReferencedPoint>,
    pub common_texel_count: u64,
    pub clipped_texel_count: u64,
}

/// The fewest calibrated views a point is compared with whatever the
/// options say: the point's own term is read from its calibrated views
/// against one another, which takes two.
pub(super) const MIN_REFERENCES: usize = 2;

/// Which of a point's views are compared with which: `images` holds the
/// image of each of the point's views. Returns the places in `images` of
/// the calibrated views, those of the views that are not calibrated, and
/// the connected set of the calibrated views' images; `None` where the
/// point has no view that is not calibrated, fewer than `min_references`
/// calibrated views, or calibrated views of more than one connected set,
/// whose exposures relative to one another are unknown. `min_references`
/// is never taken as less than [`MIN_REFERENCES`].
pub(super) fn split_views(
    images: &[u32],
    records: &[ImageColourRecord],
    sets: &[u32],
    min_references: usize,
) -> Option<(Vec<usize>, Vec<usize>, u32)> {
    let (references, uncalibrated): (Vec<usize>, Vec<usize>) =
        (0..images.len()).partition(|&k| records[images[k] as usize].calibrated);
    if uncalibrated.is_empty() || references.len() < min_references.max(MIN_REFERENCES) {
        return None;
    }
    let set = sets[images[references[0]] as usize];
    (references.iter())
        .all(|&k| sets[images[k] as usize] == set)
        .then_some((references, uncalibrated, set))
}

/// One point's render: its tiles where it is usable, and its texel counts.
struct RenderedPoint {
    tiles: Option<ReferencedPoint>,
    common: u64,
    clipped: u64,
}

/// Render every point of `cloud` that an image that is not calibrated
/// observes with enough calibrated views, in parallel across points.
fn render_points(
    cloud: &PatchCloud,
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    settled: &SettledColourCalibration<'_>,
    options: &UncalibratedImageCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<Referenced, ColourCalibrationError> {
    let counter = PatchCounter::new(cloud.patches.len(), "points", progress);
    let points = recon.point_count();
    let rendered: Vec<Result<RenderedPoint, PhotographReadError>> = cloud
        .patches
        .par_iter()
        .zip(cloud.point_indexes.par_iter())
        .filter_map(|(patch, &point)| {
            if progress.is_cancelled() {
                return None;
            }
            let rendered = if (point as usize) < points {
                render_point(patch, point, recon, views, pool, settled, options, progress)
            } else {
                Ok(RenderedPoint {
                    tiles: None,
                    common: 0,
                    clipped: 0,
                })
            };
            counter.finished();
            Some(rendered)
        })
        .collect();
    progress.check_cancel()?;
    let mut out = Referenced::default();
    for point in rendered {
        let point = point?;
        out.common_texel_count += point.common;
        out.clipped_texel_count += point.clipped;
        out.points.extend(point.tiles);
    }
    Ok(out)
}

/// Render the calibrated views of point `point` and its views by images
/// that are not calibrated, and keep for each of the calibrated views its
/// own texels among them ([`own_texels`]) and for each of the others the
/// texels it sees and does not clip of those.
#[allow(clippy::too_many_arguments)]
fn render_point(
    patch: &crate::patch::cloud::OrientedPatch,
    point: u32,
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    pool: &RegionPool,
    settled: &SettledColourCalibration<'_>,
    options: &UncalibratedImageCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<RenderedPoint, PhotographReadError> {
    let mut out = RenderedPoint {
        tiles: None,
        common: 0,
        clipped: 0,
    };
    let set = &recon.point_set;
    let Some(keypoints) = recon.keypoints_xy() else {
        return Ok(out);
    };
    let p = point as usize;
    // The observations in images with a view, and their images.
    let observations: Vec<usize> = (set.observation_offsets[p]..set.observation_offsets[p + 1])
        .filter(|&j| views[set.tracks[j].image_index as usize].is_some())
        .collect();
    let images: Vec<u32> = (observations.iter())
        .map(|&j| set.tracks[j].image_index)
        .collect();
    let Some((references, uncalibrated, connected_set)) = split_views(
        &images,
        settled.model.images(),
        settled.image_connected_sets,
        options.min_observations - 1,
    ) else {
        return Ok(out);
    };
    let render = |k: usize| -> Result<RenderedView, PhotographReadError> {
        let j = observations[k];
        let view = views[images[k] as usize]
            .as_ref()
            .expect("an observation kept has a view");
        render_view(
            patch,
            p,
            j,
            view,
            recon,
            keypoints,
            pool,
            options.sampler,
            progress,
        )
    };
    let resolution = set.default_bitmap_resolution() as usize;
    let samples = resolution * resolution;
    let mut reference_views = Vec::with_capacity(references.len());
    for &k in &references {
        reference_views.push(render(k)?);
    }
    let uncalibrated_views = (uncalibrated.iter())
        .map(|&k| render(k))
        .collect::<Result<Vec<_>, _>>()?;
    // A texel is compared where at least as many calibrated views see it as
    // a point needs calibrated views.
    let min_views = (options.min_observations - 1).max(MIN_REFERENCES);
    let (having, clipped) = seen_and_clipped(&reference_views);
    for view in &uncalibrated_views {
        for k in (0..samples).filter(|&k| view.seen[k] && having[k] >= min_views) {
            out.common += 1;
            out.clipped += u64::from(clipped[k] || view.clipped[k]);
        }
    }
    let mut own: Vec<Vec<bool>> = (reference_views.iter())
        .map(|view| view.unclipped(&clipped))
        .collect();
    // The texels the reference is read on, and each sample's place in them.
    let texels = own_texels(&mut own, min_views, options.min_texels);
    let kept_references: Vec<usize> = (0..reference_views.len())
        .filter(|&v| own[v].iter().any(|&own| own))
        .collect();
    if kept_references.len() < min_views {
        return Ok(out);
    }
    let mut place = vec![u32::MAX; samples];
    for (at, &s) in texels.iter().enumerate() {
        place[s] = at as u32;
    }
    let coefficients = (settled.view_direction_terms)
        .and_then(|terms| terms.coefficients.get(p).copied().flatten())
        .map(|b| Vector3::from(b.map(f64::from)));
    let said = |view: &RenderedView| {
        let of = views[view.image as usize].as_ref();
        let direction = of.map(|of| view.direction_in_patch(patch, of));
        coefficients
            .zip(direction)
            .map_or(0.0, |(b, d)| b.dot(&d) as f32)
    };
    let mut direction_stops: Vec<f32> = (kept_references.iter())
        .map(|&v| said(&reference_views[v]))
        .collect();
    let mut kept = Vec::new();
    for view in &uncalibrated_views {
        let own: Vec<usize> = (texels.iter().copied())
            .filter(|&s| view.seen[s] && !view.clipped[s])
            .collect();
        if own.len() < options.min_texels {
            continue;
        }
        direction_stops.push(said(view));
        kept.push(UncalibratedView {
            texels: own.iter().map(|&s| place[s]).collect(),
            view: view.on_texels(&texels, &own, recon),
        });
    }
    if !kept.is_empty() {
        out.tiles = Some(ReferencedPoint {
            reference: point_tiles(
                point,
                &reference_views,
                &own,
                &kept_references,
                &texels,
                recon,
            ),
            direction_stops: coefficients.map(|_| direction_stops),
            set: connected_set,
            views: kept,
        });
    }
    Ok(out)
}

/// The calibration of uncalibrated images from rendered tiles on: the
/// gains, each image's record and the report.
pub(super) fn calibrate_images_from_tiles(
    rendered: &Referenced,
    settled: &SettledColourCalibration<'_>,
    options: &UncalibratedImageCalibrationOptions,
    progress: &Progress<'_>,
) -> Result<UncalibratedImageCalibration, ColourCalibrationError> {
    validate_settled_sizes(settled)?;
    let records = settled.model.images();
    let image_count = records.len();
    let floors = [
        settled.held_out_leftover_common_stops,
        settled.held_out_leftover_chromatic_stops,
    ];
    let mut calibration = UncalibratedImageCalibration {
        model: settled.model.clone(),
        image_outcomes: (records.iter())
            .map(|record| {
                if record.calibrated {
                    ImageCalibrationOutcome::AlreadyCalibrated
                } else {
                    ImageCalibrationOutcome::NotCalibrated
                }
            })
            .collect(),
        not_calibrated_reasons: (records.iter())
            .map(|record| (!record.calibrated).then_some(UncalibratedImageReason::NoComparableView))
            .collect(),
        image_connected_sets: settled.image_connected_sets.to_vec(),
        image_observation_counts: vec![0; image_count],
        point_count: 0,
        observation_count: 0,
        common_texel_count: rendered.common_texel_count,
        clipped_texel_count: rendered.clipped_texel_count,
        image_record_standard_errors: (records.iter())
            .map(|record| {
                if record.calibrated {
                    ImageRecordStandardErrors::NAN
                } else {
                    ImageRecordStandardErrors::INFINITY
                }
            })
            .collect(),
        held_out_leftover_common_stops: floors[0],
        held_out_leftover_chromatic_stops: floors[1],
        options: *options,
    };

    // What every view of an image that is not calibrated measures its
    // record as, in parallel across points and collected in point order.
    // Every view, added and settled, is read through its camera's response
    // as the model holds it.
    let tables = ResponseTables::of(settled.model);
    let gains: Vec<Vec<[f32; 3]>> = rendered
        .points
        .par_iter()
        .map_init(GainScratch::default, |scratch, point| {
            if progress.is_cancelled() {
                return Vec::new();
            }
            read_gains_against_references(
                point,
                settled.model,
                &tables,
                options.trim_share,
                scratch,
            )
        })
        .collect();
    progress.check_cancel()?;

    // Per image: the connected set, the point's place and the measurement
    // of each of its views that has one in every channel.
    let mut of_image: Vec<Vec<ComparedView>> = vec![Vec::new(); image_count];
    let leftover_share = (settled.view_direction_terms).map_or(1.0, |terms| terms.leftover_share);
    for (at, (point, gains)) in rendered.points.iter().zip(&gains).enumerate() {
        for (view, y) in point.views.iter().zip(gains) {
            if y.iter().all(|y| y.is_finite()) {
                of_image[view.view.image as usize].push(ComparedView {
                    set: point.set,
                    point: at,
                    log2_gains: *y,
                    leftover_share: match point.direction_stops {
                        Some(_) => leftover_share,
                        None => 1.0,
                    },
                });
            }
        }
    }
    let uncalibrated = records.iter().filter(|record| !record.calibrated).count() as u64;
    let mut point_used = vec![false; rendered.points.len()];
    let mut fitted = 0;
    for (image, views) in of_image.iter().enumerate() {
        if records[image].calibrated {
            continue;
        }
        progress.check_cancel()?;
        if let Some(fit) = fit_image(views, floors, settled.held_out_record_variance_ratios) {
            calibration.image_observation_counts[image] = fit.views.len() as u32;
            calibration.observation_count += fit.views.len();
            for &at in &fit.views {
                point_used[at] = true;
            }
            calibration.image_record_standard_errors[image] = fit.standard_errors;
            match fit.refusal {
                None => {
                    calibration.model.images[image] = fit.record;
                    calibration.image_outcomes[image] = ImageCalibrationOutcome::NewlyCalibrated;
                    calibration.image_connected_sets[image] = fit.set;
                    calibration.not_calibrated_reasons[image] = None;
                }
                Some(reason) => calibration.not_calibrated_reasons[image] = Some(reason),
            }
        }
        fitted += 1;
        progress.count(fitted, Some(uncalibrated), "images");
    }
    calibration.point_count = point_used.iter().filter(|&&used| used).count();
    Ok(calibration)
}

/// What one view of an image that is not calibrated measures of its record.
#[derive(Clone, Copy)]
struct ComparedView {
    /// The connected set the images of its point's calibrated views are in.
    set: u32,
    /// The place of its point.
    point: usize,
    /// The record it measures ([`read_gains_against_references`]).
    log2_gains: [f32; 3],
    /// The share of the variance of the common part of the leftover that its
    /// point's view-direction term leaves, 1 for a point with none.
    leftover_share: f32,
}

/// One image's record as its views determine it.
struct ImageFit {
    record: ImageColourRecord,
    /// The connected set the record is in the frame of.
    set: u32,
    /// The places of the points whose views the record was fitted on.
    views: Vec<usize>,
    standard_errors: ImageRecordStandardErrors,
    /// `None` where the standard error of each part of the record, read with
    /// the leftover whole, is below its leftover, and otherwise why the record
    /// is not kept.
    refusal: Option<UncalibratedImageReason>,
}

/// Fit one image's record to `views`: the
/// Huber location per channel of the views of the connected set that holds
/// the most of them, the lowest-numbered of several that hold as many, with
/// its standard errors ([`record_standard_errors`]), judged against
/// `floors`, the common and the chromatic leftover. `None` for an image
/// with no view.
///
/// What a view measures the record as holds the errors of the calibrated
/// views it is compared with, and so does the record, so the spread of the
/// views is that of the errors the record is the mean of, and no factor is
/// taken out of it or out of their number. The leftover that stands for it
/// where the views happen to agree holds the errors of the half fits'
/// records as well, `ratios` of the rest, and that part is taken out. The
/// common part of the leftover holds what the view-direction terms say, and
/// a view of a point with a term has it divided out, so the leftover that
/// stands for the views is the root of the mean over them of the share of its
/// square each has left. What the record is judged by is the leftover whole,
/// since the leftover it is compared with is.
///
/// The views were read through the record the image has, which is the
/// identity: a [`ColourModel`] holds no other record on an image that is
/// not calibrated. So what is fitted is the record.
fn fit_image(views: &[ComparedView], floors: [f32; 2], ratios: [f32; 2]) -> Option<ImageFit> {
    let mut counts: std::collections::BTreeMap<u32, usize> = Default::default();
    for view in views {
        *counts.entry(view.set).or_default() += 1;
    }
    // The first of the largest: `max_by_key` returns the last, so the sets
    // are passed from the highest number down.
    let (&set, &n) = counts.iter().rev().max_by_key(|entry| *entry.1)?;
    let of_set = || views.iter().filter(move |view| view.set == set);
    let log2_gains = [0, 1, 2].map(|c| {
        let y: Vec<f64> = of_set().map(|view| f64::from(view.log2_gains[c])).collect();
        huber_location(&y)
    });
    let residuals: Vec<[f64; 3]> = of_set()
        .map(|view| [0, 1, 2].map(|c| f64::from(view.log2_gains[c]) - log2_gains[c]))
        .collect();
    let mut without_records = [0, 1].map(|k| floors[k] / (1.0 + ratios[k]).sqrt());
    let share = of_set().map(|view| view.leftover_share).sum::<f32>() / n as f32;
    without_records[0] *= share.sqrt();
    let standard_errors = record_standard_errors(&residuals, without_records, n as f64);
    let judged = record_standard_errors(&residuals, floors, n as f64);
    let refusal = record_refusal(judged, floors, n).map(|part| {
        let k = usize::from(part == ImageRecordPart::ChannelOffsets);
        UncalibratedImageReason::StandardError {
            part,
            standard_error_stops: judged.to_array()[k],
            held_out_leftover_stops: floors[k],
        }
    });
    let exposure = (log2_gains[0] + log2_gains[1] + log2_gains[2]) / 3.0;
    Some(ImageFit {
        record: ImageColourRecord {
            exposure_offset: exposure as f32,
            channel_offsets: log2_gains.map(|u| (u - exposure) as f32),
            calibrated: true,
        },
        set,
        views: of_set().map(|view| view.point).collect(),
        standard_errors,
        refusal,
    })
}
