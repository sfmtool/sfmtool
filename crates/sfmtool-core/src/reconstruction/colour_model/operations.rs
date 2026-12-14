// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The operations that change a reconstruction's colour model: a joint
//! calibration stored in it, the images it holds as not calibrated
//! calibrated against its settled records, and the model dropped. Each
//! returns a new reconstruction and leaves the input as it is, as the other
//! whole-value operations do
//! ([`SfmrReconstruction::drop_patch_surfaces`] among them), so the CLI and
//! the viewer call one implementation.

use crate::camera::sampler::RegionPool;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::SfmrReconstruction;

use super::{
    calibrate_colour_model_at_views, calibrate_uncalibrated_images_at_views, ColourCalibration,
    ColourCalibrationError, ColourCalibrationOptions, SettledColourCalibration, StoredColourModel,
    UncalibratedImageCalibration,
};

impl SfmrReconstruction {
    /// Calibrate this reconstruction's colour model jointly, every image's
    /// record and every camera's vignetting together, and return the
    /// reconstruction holding the result with the calibration that produced
    /// it (the input is unchanged).
    ///
    /// The calibration is [`calibrate_colour_model_at_views`] with `views`,
    /// one per image, `None` for an image whose photograph is not to hand;
    /// see there for what is fitted and what `progress` receives. The model
    /// held is replaced by
    /// [`StoredColourModel::from_calibration`] of its result: the model,
    /// the standard error of each calibrated image's record, and the
    /// calibration record with the connected sets, counts, held-out leftover
    /// and options of this calibration. Too little data is a result, not an
    /// error: a calibration that calibrated no image is stored as the
    /// identity model. The returned value is no longer the file this one was
    /// read from, so it carries no content hash until it is saved.
    ///
    /// The [`ColourCalibration`] returned beside it is the report of what
    /// was done: the images calibrated, the held-out leftover per channel
    /// with its common and chromatic parts, the rounds, each camera's curve
    /// and covered radius in its model, and the counts.
    ///
    /// # Errors
    ///
    /// As [`calibrate_colour_model_at_views`], and
    /// [`ColourCalibrationError::Model`] where its result cannot be stored,
    /// which a result of that function never is.
    pub fn calibrate_colour_model(
        &self,
        views: &[Option<ProjectedImage<'_>>],
        pool: &RegionPool,
        options: &ColourCalibrationOptions,
        progress: &Progress<'_>,
    ) -> Result<(Self, ColourCalibration), ColourCalibrationError> {
        let calibration = calibrate_colour_model_at_views(self, views, pool, options, progress)?;
        let stored = StoredColourModel::from_calibration(&calibration)
            .map_err(ColourCalibrationError::Model)?;
        let out = self
            .with_colour_model(stored)
            .map_err(ColourCalibrationError::Model)?;
        Ok((out, calibration))
    }

    /// Calibrate the images this reconstruction's colour model holds as not
    /// calibrated against its settled records, and return the reconstruction
    /// holding the result with the calibration that produced it (the input
    /// is unchanged).
    ///
    /// The settled calibration is the stored model's: its model, the
    /// connected sets of its calibration record and that record's held-out
    /// leftover. The calibration is
    /// [`calibrate_uncalibrated_images_at_views`] with `views`, one per
    /// image, `None` for an image whose photograph is not to hand; see there
    /// for what is fitted and what `progress` receives. Every record that
    /// was calibrated and every camera's vignetting stay bit for bit, and
    /// nothing is recentred. The model held is replaced by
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
    /// records fitted, the leftover they were judged against and the counts.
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
        options: &ColourCalibrationOptions,
        progress: &Progress<'_>,
    ) -> Result<(Self, UncalibratedImageCalibration), ColourCalibrationError> {
        let stored = self.image_set.colour_model_in_step();
        let Some(record) = stored.calibration() else {
            return Err(ColourCalibrationError::NoSettledCalibration);
        };
        let settled = SettledColourCalibration {
            model: stored.model(),
            image_connected_sets: &record.image_connected_sets,
            held_out_leftover_stops_rgb: record.held_out_leftover_stops_rgb,
        };
        let calibration =
            calibrate_uncalibrated_images_at_views(self, views, pool, &settled, options, progress)?;
        let next = stored
            .with_newly_calibrated_images(&calibration)
            .map_err(ColourCalibrationError::Model)?;
        let out = self
            .with_colour_model(next)
            .map_err(ColourCalibrationError::Model)?;
        Ok((out, calibration))
    }

    /// This reconstruction with its colour model dropped: the identity
    /// model, every image not calibrated, every camera with no curve and no
    /// calibration record, as a new value with no content hash (the input is
    /// unchanged). A reconstruction that holds the identity model already is
    /// returned as it is, content hash included, since nothing changes.
    pub fn drop_colour_model(&self) -> Self {
        if self.image_set.colour_model_in_step().is_identity() {
            return self.clone();
        }
        let identity = StoredColourModel::identity(self.image_count(), self.camera_count());
        let mut out = self.clone_for_edit();
        out.image_set
            .set_colour_model(identity)
            .expect("the identity model of the set's own counts fits it");
        out
    }
}
