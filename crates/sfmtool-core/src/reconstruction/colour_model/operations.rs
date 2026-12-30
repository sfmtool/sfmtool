// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The operations that change a reconstruction's colour model: a joint
//! calibration stored in it, the images it holds as not calibrated
//! calibrated against its settled records, and the model dropped. Each
//! returns a new reconstruction and leaves the input as it is, as the other
//! whole-value operations do
//! ([`SfmrReconstruction::drop_patch_surfaces`] among them), so the CLI and
//! the viewer call one implementation.

use sfmtool_sfmr_format::{ViewDirectionStatus, ViewDirectionTermColumns};

use crate::camera::sampler::RegionPool;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::inconsistent_colour::{
    read_colour_test_to_store, ClearInconsistentColourError,
};
use crate::{EditedReconstruction, SfmrReconstruction};

use super::{
    calibrate_colour_model_at_views, calibrate_uncalibrated_images_at_views, ColourCalibration,
    ColourCalibrationError, ColourCalibrationOptions, ColourModelError, ImageCalibrationOutcome,
    SettledColourCalibration, SettledViewDirectionTerms, StoredColourModel,
    UncalibratedImageCalibration, UncalibratedImageCalibrationOptions,
};

/// The shares of a calibration's progress that the calibration and the
/// reading of the colour test take, in proportion to their time on
/// `dino_dog_toy`'s ground truth: 8.2 s and 1.2 s.
const CALIBRATION_AND_TEST_SHARES: [f32; 2] = [7.0, 1.0];

/// What [`SfmrReconstruction::drop_colour_model`] dropped: what the model
/// held before the drop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DroppedColourModel {
    /// The images that were calibrated.
    pub calibrated_images: usize,
    /// The cameras that had a vignetting curve: coefficients that are not
    /// all 0 and a covered radius past the centre
    /// ([`CameraVignetting::is_zero`](super::CameraVignetting::is_zero) is
    /// false).
    pub cameras_with_vignetting: usize,
    /// The cameras whose response was calibrated
    /// ([`CameraResponse::calibrated`](super::CameraResponse::calibrated)).
    pub cameras_with_response: usize,
}

/// `Ok` where a joint calibration
/// ([`SfmrReconstruction::calibrate_colour_model`]) of `edited`, its pending
/// point edits included, has a patch, a keypoint and a pose to render views
/// with, and otherwise the error that says what is missing. It reads no
/// photograph, so a caller asks it before it decodes any. The settings have a
/// check of their own ([`ColourCalibrationOptions::validate`]).
///
/// The calibration itself takes a reconstruction with no patch frame or no
/// posed image: it finds no usable point, which is a result with no image
/// calibrated and the identity model. A caller that offers the calibration as an
/// edit refuses those with this function.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::reconstruction::colour_model::calibrate_colour_model_preconditions;
/// # fn run(edited: &sfmtool_core::EditedReconstruction) -> Result<(), Box<dyn std::error::Error>> {
/// calibrate_colour_model_preconditions(edited)?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`ColourCalibrationError::NoInlineKeypoints`],
/// [`ColourCalibrationError::NoPatchFrames`],
/// [`ColourCalibrationError::NoPosedImage`], or
/// [`ColourCalibrationError::ImageOutOfRange`] with the point named by its index
/// in `edited`.
pub fn calibrate_colour_model_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), ColourCalibrationError> {
    if !edited.has_keypoints() {
        return Err(ColourCalibrationError::NoInlineKeypoints);
    }
    if !edited.has_patch_frames() {
        return Err(ColourCalibrationError::NoPatchFrames);
    }
    if edited.posed_lens_count() == 0 {
        return Err(ColourCalibrationError::NoPosedImage);
    }
    // The value's builders refuse such a row; this holds for a caller that wrote
    // the public `point_set.tracks` field itself.
    let image_count = edited.base.image_count();
    for point in edited.live_indexes() {
        let observations = edited.point(point).into_iter();
        let lost = observations
            .flat_map(|p| p.observations())
            .find(|o| o.image_index as usize >= image_count);
        if let Some(lost) = lost {
            return Err(ColourCalibrationError::ImageOutOfRange {
                point,
                image: lost.image_index,
                image_count,
            });
        }
    }
    Ok(())
}

/// `Ok` where a calibration of the images of `edited` that are not calibrated
/// ([`SfmrReconstruction::calibrate_uncalibrated_images`]) has what a joint
/// calibration needs ([`calibrate_colour_model_preconditions`]), calibrated images
/// to compare with, and an image to calibrate, and otherwise the error that says
/// what is missing. It reads no photograph, so a caller asks it before it decodes
/// any. The settings have a check of their own
/// ([`UncalibratedImageCalibrationOptions::validate`]).
///
/// The calibration itself takes a reconstruction whose every image is calibrated,
/// and gives the model it holds. A caller that offers the calibration as an edit
/// refuses that with this function, since there is nothing to calibrate.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::reconstruction::colour_model::calibrate_uncalibrated_images_preconditions;
/// # fn run(edited: &sfmtool_core::EditedReconstruction) -> Result<(), Box<dyn std::error::Error>> {
/// calibrate_uncalibrated_images_preconditions(edited)?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// As [`calibrate_colour_model_preconditions`], then
/// [`ColourCalibrationError::NoSettledCalibration`] for a colour model with no
/// calibrated image and [`ColourCalibrationError::EveryImageCalibrated`] for one
/// with no other.
pub fn calibrate_uncalibrated_images_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), ColourCalibrationError> {
    calibrate_colour_model_preconditions(edited)?;
    edited.base.can_calibrate_uncalibrated_images()?;
    let model = edited.base.image_set.colour_model_in_step();
    let images = model.model().images();
    if images.iter().all(|record| record.calibrated) {
        return Err(ColourCalibrationError::EveryImageCalibrated {
            image_count: images.len(),
        });
    }
    Ok(())
}

impl SfmrReconstruction {
    /// Calibrate this reconstruction's colour model jointly, every image's
    /// record and every camera's vignetting together, and return the
    /// reconstruction holding the result with the calibration that produced
    /// it (the input is unchanged).
    ///
    /// The calibration is [`calibrate_colour_model_at_views`] with `views`,
    /// one per image, `None` for an image whose photograph is not to hand,
    /// and `left_out_views`, one flag per observation, `None` to leave no view
    /// out; see there for what is fitted and what `progress` receives. The
    /// colour test stored is read with the same views left out, as
    /// [`clear_inconsistent_colour_at_views`](crate::reconstruction::inconsistent_colour::clear_inconsistent_colour_at_views)
    /// reads it. Which views were left out is not stored. The model held is
    /// replaced by [`StoredColourModel::from_calibration`] of its result: the
    /// model, the standard error of each calibrated image's record, and the
    /// calibration record with the connected sets, counts, held-out leftover
    /// in stops and in stored levels, and options of this calibration. Too little data is a result, not an
    /// error: a calibration that calibrated no image is stored as the
    /// identity model. The points' view-direction terms are replaced by those
    /// fitted beside the records, a point with none left not fitted, and their
    /// figures are in the calibration record. The returned value is no longer
    /// the file this one was read from, so it carries no content hash until it
    /// is saved.
    ///
    /// The [`ColourCalibration`] returned beside it is the report of what
    /// was done: the images calibrated, the held-out leftover per channel
    /// with its common and chromatic parts and in stored levels, the rounds,
    /// each camera's curve and covered radius and its response and covered
    /// level in its model, why each camera's response that is not
    /// calibrated was left so, and the counts.
    ///
    /// # Errors
    ///
    /// As [`calibrate_colour_model_at_views`], and
    /// [`ColourCalibrationError::Model`] where its result cannot be stored,
    /// which a result of that function never is.
    pub fn calibrate_colour_model(
        &self,
        views: &[Option<ProjectedImage<'_>>],
        left_out_views: Option<&[bool]>,
        pool: &RegionPool,
        options: &ColourCalibrationOptions,
        progress: &Progress<'_>,
    ) -> Result<(Self, ColourCalibration), ColourCalibrationError> {
        let [p_calibrate, p_test] = progress.split(CALIBRATION_AND_TEST_SHARES);
        let calibration = calibrate_colour_model_at_views(
            self,
            views,
            left_out_views,
            pool,
            options,
            &p_calibrate,
        )?;
        let stored = StoredColourModel::from_calibration(&calibration)
            .map_err(ColourCalibrationError::Model)?;
        let mut out = self
            .with_colour_model(stored)
            .map_err(ColourCalibrationError::Model)?;
        let mut terms = ViewDirectionTermColumns::not_fitted(self.point_count());
        for (p, term) in calibration.point_view_direction_terms.iter().enumerate() {
            if let Some(term) = term {
                terms.status[p] = ViewDirectionStatus::Fitted.code();
                for (axis, &b) in term.iter().enumerate() {
                    terms.coefficients[[p, axis]] = b;
                }
            }
        }
        out.set_view_direction_terms(&terms)
            .map_err(ColourCalibrationError::Model)?;
        let out = out.with_colour_test_read(views, left_out_views, pool, &p_test)?;
        Ok((out, calibration))
    }

    /// This reconstruction with the colour test read through its colour
    /// model, with `left_out_views` left out, stored in the model's
    /// calibration record ([`read_colour_test_to_store`]), or with no test
    /// stored where none is read. A model with no calibration record holds no
    /// test.
    fn with_colour_test_read(
        self,
        views: &[Option<ProjectedImage<'_>>],
        left_out_views: Option<&[bool]>,
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<Self, ColourCalibrationError> {
        if self.colour_model().calibration().is_none() {
            return Ok(self);
        }
        let test = read_colour_test_to_store(&self, views, left_out_views, pool, progress)
            .map_err(|e| match e {
                ClearInconsistentColourError::Cancelled => ColourCalibrationError::Cancelled,
                ClearInconsistentColourError::Photograph(e) => {
                    ColourCalibrationError::Photograph(e)
                }
                ClearInconsistentColourError::Model(e) => ColourCalibrationError::Model(e),
                ClearInconsistentColourError::NoInlineKeypoints => {
                    ColourCalibrationError::NoInlineKeypoints
                }
                ClearInconsistentColourError::PatchFrames(why) => {
                    ColourCalibrationError::PatchFrames(why)
                }
                ClearInconsistentColourError::ViewCount { views, images } => {
                    ColourCalibrationError::ViewCount { views, images }
                }
                ClearInconsistentColourError::LeftOutViewCount {
                    flags,
                    observations,
                } => ColourCalibrationError::LeftOutViewCount {
                    flags,
                    observations,
                },
                // None is returned: the test is read at its default settings,
                // the model calibrates an image, and nothing is assembled.
                e @ (ClearInconsistentColourError::Options(_)
                | ClearInconsistentColourError::NotCalibrated
                | ClearInconsistentColourError::Reconstruction(_)) => {
                    ColourCalibrationError::Model(ColourModelError::Stored { why: e.to_string() })
                }
            })?;
        let stored = self
            .colour_model()
            .with_colour_test(test)
            .map_err(ColourCalibrationError::Model)?;
        self.with_colour_model(stored)
            .map_err(ColourCalibrationError::Model)
    }

    /// Calibrate the images this reconstruction's colour model holds as not
    /// calibrated against its settled records, and return the reconstruction
    /// holding the result with the calibration that produced it (the input
    /// is unchanged).
    ///
    /// The settled calibration is the stored model's: its model, the
    /// connected sets of its calibration record and that record's held-out
    /// leftover, with the points' view-direction terms, which stay as they are.
    /// The calibration is
    /// [`calibrate_uncalibrated_images_at_views`] with `views`, one per
    /// image, `None` for an image whose photograph is not to hand; see there
    /// for what is fitted and what `progress` receives. Every record that
    /// was calibrated and every camera's vignetting and response stay bit
    /// for bit, and nothing is recentred. The model held is replaced by
    /// [`StoredColourModel::with_newly_calibrated_images`]: each newly
    /// calibrated image with its record and the standard error the
    /// calibration reported, and the calibration record still that of the
    /// last joint calibration, its counts, leftover and options unchanged,
    /// with the connected sets this calibration gives. Where no image was
    /// newly calibrated the model held is the one given, and the value
    /// returned still carries no content hash.
    ///
    /// The [`UncalibratedImageCalibration`] returned beside it is the report
    /// of what was done: each image's outcome, the standard errors of the
    /// records fitted, why each image left not calibrated was left so, the
    /// leftover the records were judged against and the counts.
    ///
    /// # Errors
    ///
    /// [`ColourCalibrationError::NoSettledCalibration`] where the colour
    /// model has no calibrated image, and so no calibration record with a
    /// held-out leftover to settle against; a joint calibration
    /// ([`Self::calibrate_colour_model`]) gives it one. Otherwise as
    /// [`calibrate_uncalibrated_images_at_views`], which includes
    /// [`ColourCalibrationError::ModelSize`] for a fitted model out of step
    /// with the images and cameras, and [`ColourCalibrationError::Model`]
    /// where the result cannot be stored.
    pub fn calibrate_uncalibrated_images(
        &self,
        views: &[Option<ProjectedImage<'_>>],
        pool: &RegionPool,
        options: &UncalibratedImageCalibrationOptions,
        progress: &Progress<'_>,
    ) -> Result<(Self, UncalibratedImageCalibration), ColourCalibrationError> {
        self.can_calibrate_uncalibrated_images()?;
        let stored = self.image_set.colour_model_in_step();
        let record = stored
            .calibration()
            .expect("can_calibrate_uncalibrated_images found a calibration record");
        let settled = SettledColourCalibration {
            model: stored.model(),
            image_connected_sets: &record.image_connected_sets,
            held_out_leftover_common_stops: record.held_out_leftover_common_stops,
            held_out_leftover_chromatic_stops: record.held_out_leftover_chromatic_stops,
            held_out_record_variance_ratios: [
                record.held_out_record_variance_ratio_common.unwrap_or(0.0),
                record
                    .held_out_record_variance_ratio_chromatic
                    .unwrap_or(0.0),
            ],
            view_direction_terms: (self.point_set.view_direction_terms.as_deref())
                .zip(record.view_direction_term.as_ref())
                .map(|(terms, figures)| SettledViewDirectionTerms::new(terms, figures)),
        };
        let [p_calibrate, p_test] = progress.split(CALIBRATION_AND_TEST_SHARES);
        let calibration = calibrate_uncalibrated_images_at_views(
            self,
            views,
            pool,
            &settled,
            options,
            &p_calibrate,
        )?;
        let next = stored
            .with_newly_calibrated_images(&calibration)
            .map_err(ColourCalibrationError::Model)?;
        let out = self
            .with_colour_model(next)
            .map_err(ColourCalibrationError::Model)?;
        // A newly calibrated image's views are judged by the test, and read
        // in it: the test is read again. Where none was, the model and its
        // test are the ones given.
        let newly_calibrated = calibration
            .image_outcomes
            .contains(&ImageCalibrationOutcome::NewlyCalibrated);
        let out = if newly_calibrated {
            out.with_colour_test_read(views, None, pool, &p_test)?
        } else {
            out
        };
        Ok((out, calibration))
    }

    /// `Ok` where [`Self::calibrate_uncalibrated_images`] can run on this
    /// reconstruction's colour model, and otherwise the error it returns
    /// before it reads anything: [`ColourCalibrationError::NoSettledCalibration`]
    /// where the model has no calibrated image. The operation makes this
    /// check itself; a caller that reads photographs for it can make it
    /// first.
    pub fn can_calibrate_uncalibrated_images(&self) -> Result<(), ColourCalibrationError> {
        match self.image_set.colour_model_in_step().calibration() {
            Some(_) => Ok(()),
            None => Err(ColourCalibrationError::NoSettledCalibration),
        }
    }

    /// This reconstruction with its colour model dropped: the identity
    /// model, every image not calibrated, every camera with no curve and the
    /// identity response, and no calibration record, as a new value with no
    /// content hash (the input is unchanged), and what the dropped model
    /// held. The points' view-direction terms go with the model they were
    /// fitted with. A reconstruction that
    /// holds the identity model already is returned as it is, content hash
    /// included, since nothing changes.
    pub fn drop_colour_model(&self) -> (Self, DroppedColourModel) {
        let held = self.image_set.colour_model_in_step();
        let dropped = DroppedColourModel {
            calibrated_images: (held.model().images().iter())
                .filter(|record| record.calibrated)
                .count(),
            cameras_with_vignetting: (held.model().vignetting().iter())
                .filter(|curve| !curve.is_zero())
                .count(),
            cameras_with_response: (held.model().response().iter())
                .filter(|response| response.calibrated)
                .count(),
        };
        if held.is_identity() {
            return (self.clone(), dropped);
        }
        let identity = StoredColourModel::identity(self.image_count(), self.camera_count());
        let mut out = self.clone_for_edit();
        out.set_colour_model(identity)
            .expect("the identity model of the set's own counts fits it");
        (out, dropped)
    }
}
