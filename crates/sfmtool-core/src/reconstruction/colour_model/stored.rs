// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour model as a reconstruction holds it and a `.sfmr` file stores
//! it: the model, the standard error of each image's record, and what the
//! last joint calibration measured.

use ndarray::{Array1, Array2, Array3};
use sfmtool_sfmr_format::{
    validate_colour_model, ColourCalibrationRecord, ColourImageStatus, ColourModelColumns,
    ColourResponseStatus, ReadingSampler, StoredColourCalibrationOptions, StoredColourTest,
    ViewDirectionTermFigures,
};

use crate::camera::sampler::{Sampler, SamplerChoice};

use super::{
    CameraResponse, CameraVignetting, ColourCalibration, ColourCalibrationOptions,
    ColourCalibrationState, ColourModel, ColourModelError, ImageCalibrationOutcome,
    ImageColourRecord, ImageRecordStandardErrors, UncalibratedImageCalibration,
};

/// The colour model a reconstruction holds: the [`ColourModel`], per image
/// the standard error of its record, and the record of the last joint
/// calibration.
///
/// The fields are private so that every value is one a `.sfmr` file can
/// store: [`Self::new`] checks a caller's parts against the rules of the
/// format's `colour_model/` section, and every other constructor makes
/// parts that keep them. Those rules, beyond the model's own:
///
/// - an image that is not calibrated has no standard errors (both `NaN`),
///   and a calibrated image has two, of its exposure offset and of its
///   channel offsets, that are finite and not negative, or both `NaN` where
///   they are not known;
/// - the calibration record is present exactly when some image is
///   calibrated, with one connected set per image.
#[derive(Debug, Clone)]
pub struct StoredColourModel {
    model: ColourModel,
    image_record_standard_errors: Vec<ImageRecordStandardErrors>,
    calibration: Option<ColourCalibrationRecord>,
}

impl PartialEq for StoredColourModel {
    /// Two standard errors that are both `NaN` are equal: both say the
    /// error is not known.
    fn eq(&self, other: &Self) -> bool {
        let same = |a: &ImageRecordStandardErrors, b: &ImageRecordStandardErrors| {
            (a.to_array().iter())
                .zip(&b.to_array())
                .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
        };
        self.model == other.model
            && self.calibration == other.calibration
            && self.image_record_standard_errors.len() == other.image_record_standard_errors.len()
            && self
                .image_record_standard_errors
                .iter()
                .zip(&other.image_record_standard_errors)
                .all(|(a, b)| same(a, b))
    }
}

impl StoredColourModel {
    /// The identity model with no image calibrated, no camera's response
    /// calibrated and no calibration: what a reconstruction holds before
    /// any calibration, and what a `.sfmr` file older than version 19 reads
    /// as.
    pub fn identity(image_count: usize, camera_count: usize) -> Self {
        Self {
            model: ColourModel::identity(image_count, camera_count),
            image_record_standard_errors: vec![ImageRecordStandardErrors::NAN; image_count],
            calibration: None,
        }
    }

    /// A stored model of a caller's parts: `model`, the standard errors of
    /// each image's record in stops (`NaN` where they are not known, and for
    /// every image that is not calibrated), and the record
    /// of the joint calibration that fitted the calibrated records, `None`
    /// exactly when no image is calibrated.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::Stored`] where the parts break a rule of the
    /// stored colour model
    /// ([`validate_colour_model`]),
    /// with the rule in its message.
    pub fn new(
        model: ColourModel,
        image_record_standard_errors: Vec<ImageRecordStandardErrors>,
        calibration: Option<ColourCalibrationRecord>,
    ) -> Result<Self, ColourModelError> {
        let stored = Self {
            model,
            image_record_standard_errors,
            calibration,
        };
        validate_colour_model(
            &stored.to_columns(),
            stored.model.images().len(),
            stored.model.vignetting().len(),
        )
        .map_err(|why| ColourModelError::Stored { why })?;
        Ok(stored)
    }

    /// What a reconstruction stores of a joint calibration's result: its
    /// model, the standard error of each calibrated image's record, and its
    /// connected sets, counts, held-out leftover in stops and in stored
    /// levels, and options. A calibration
    /// that calibrated no image is stored as the identity model with no
    /// calibration record.
    ///
    /// The standard error of an image the calibration left not calibrated
    /// is not stored: that image holds no fitted record.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], for a calibration whose figures a file cannot
    /// store; one [`calibrate_colour_model`](super::calibrate_colour_model)
    /// returned has none.
    pub fn from_calibration(calibration: &ColourCalibration) -> Result<Self, ColourModelError> {
        let images = calibration.model.images();
        if calibration.state == ColourCalibrationState::NotCalibrated
            || images.iter().all(|record| !record.calibrated)
        {
            return Ok(Self::identity(
                images.len(),
                calibration.model.vignetting().len(),
            ));
        }
        let errors = images
            .iter()
            .enumerate()
            .map(|(image, record)| {
                calibration
                    .image_record_standard_errors
                    .get(image)
                    .copied()
                    .filter(|_| record.calibrated)
                    .unwrap_or(ImageRecordStandardErrors::NAN)
            })
            .collect();
        Self::new(
            calibration.model.clone(),
            errors,
            Some(ColourCalibrationRecord {
                image_connected_sets: calibration.image_connected_sets.clone(),
                point_count: calibration.point_count as u64,
                observation_count: calibration.observation_count as u64,
                held_out_leftover_stops_rgb: calibration.held_out_leftover_stops_rgb,
                held_out_leftover_common_stops: calibration.held_out_leftover_common_stops,
                held_out_leftover_chromatic_stops: calibration.held_out_leftover_chromatic_stops,
                held_out_leftover_levels_rgb: Some(calibration.held_out_leftover_levels_rgb),
                held_out_view_spread_common_stops: finite(
                    calibration.held_out_view_spread_common_stops,
                ),
                held_out_view_spread_chromatic_stops: finite(
                    calibration.held_out_view_spread_chromatic_stops,
                ),
                held_out_record_variance_ratio_common: Some(
                    calibration.held_out_record_variance_ratio_common,
                ),
                held_out_record_variance_ratio_chromatic: Some(
                    calibration.held_out_record_variance_ratio_chromatic,
                ),
                options: stored_options(&calibration.options),
                colour_test: None,
                view_direction_term: calibration.view_direction_term,
            }),
        )
    }

    /// This stored model with the records that
    /// [`calibrate_uncalibrated_images`](super::calibrate_uncalibrated_images)
    /// fitted against it added: what a reconstruction holds after the images
    /// that were not calibrated were calibrated on their own.
    ///
    /// `calibration` is the result of a calibration whose settled model was
    /// this one's ([`SfmrReconstruction::calibrate_uncalibrated_images`](crate::SfmrReconstruction::calibrate_uncalibrated_images)
    /// makes that call). The result holds `calibration.model`; per image the
    /// standard error the calibration reported for a newly calibrated image,
    /// this model's for an image that was calibrated already, and none for
    /// an image left not calibrated. The calibration record keeps the counts,
    /// the held-out leftover and the options of the last joint calibration
    /// and takes the connected sets `calibration` gives, which place each
    /// newly calibrated image in the set it was fitted against
    /// (`specs/formats/sfmr-file-format.md` § "Colour model").
    ///
    /// # Errors
    ///
    /// [`ColourModelError::Counts`] where `calibration` is not of this
    /// model's image and camera counts, [`ColourModelError::ConnectedSets`]
    /// where its connected sets are not one per image, and
    /// [`ColourModelError::Stored`] where its outcomes or standard errors
    /// are not one per image or the result breaks a rule of the stored
    /// colour model, as a newly calibrated image does when this model holds
    /// no calibration record.
    pub fn with_newly_calibrated_images(
        &self,
        calibration: &UncalibratedImageCalibration,
    ) -> Result<Self, ColourModelError> {
        let images = self.model.images().len();
        let cameras = self.model.vignetting().len();
        let model = &calibration.model;
        if model.images().len() != images || model.vignetting().len() != cameras {
            return Err(ColourModelError::Counts {
                model_images: model.images().len(),
                model_cameras: model.vignetting().len(),
                images,
                cameras,
            });
        }
        let sets = calibration.image_connected_sets.len();
        if sets != images {
            return Err(ColourModelError::ConnectedSets { sets, images });
        }
        let (outcomes, standard_errors) = (
            calibration.image_outcomes.len(),
            calibration.image_record_standard_errors.len(),
        );
        if outcomes != images || standard_errors != images {
            return Err(ColourModelError::Stored {
                why: format!(
                    "the calibration gives {outcomes} outcomes and {standard_errors} standard \
                     errors for a colour model of {images} images"
                ),
            });
        }
        let errors = (calibration.image_outcomes.iter())
            .enumerate()
            .map(|(image, outcome)| match outcome {
                ImageCalibrationOutcome::NewlyCalibrated => {
                    calibration.image_record_standard_errors[image]
                }
                ImageCalibrationOutcome::AlreadyCalibrated => {
                    self.image_record_standard_errors[image]
                }
                ImageCalibrationOutcome::NotCalibrated => ImageRecordStandardErrors::NAN,
            })
            .collect();
        let record = self
            .calibration
            .as_ref()
            .map(|record| ColourCalibrationRecord {
                image_connected_sets: calibration.image_connected_sets.clone(),
                ..record.clone()
            });
        Self::new(model.clone(), errors, record)
    }

    /// Whether this is an identity model: no image calibrated and no camera
    /// with a curve, a covered radius, a calibrated response or a covered
    /// level. Identity models of different image and camera counts say the
    /// same thing, that nothing was fitted.
    pub fn is_identity(&self) -> bool {
        self.model.images.iter().all(|record| !record.calibrated)
            && self
                .model
                .vignetting
                .iter()
                .all(|v| *v == CameraVignetting::default())
            && self
                .model
                .response
                .iter()
                .all(|r| *r == CameraResponse::default())
    }

    /// The model: one record per image, and one vignetting and one response
    /// per camera.
    pub fn model(&self) -> &ColourModel {
        &self.model
    }

    /// Per image, the standard errors of the image's record in stops, of its
    /// exposure offset and of its channel offsets, as the calibration that
    /// fitted it reported: `NaN` where they are not known, and for an image
    /// that is not calibrated.
    pub fn image_record_standard_errors(&self) -> &[ImageRecordStandardErrors] {
        &self.image_record_standard_errors
    }

    /// What the last joint calibration measured, or `None` where no image
    /// is calibrated. Its counts, leftover and options are those of that
    /// calibration as it ran, whatever images were added, removed or
    /// calibrated on their own since.
    pub fn calibration(&self) -> Option<&ColourCalibrationRecord> {
        self.calibration.as_ref()
    }

    /// The colour test the last calibration read from the reconstruction
    /// through this model, where it read one: the noise floors, the bar and
    /// the minimum region that clearing inconsistent colour and the
    /// masked-plane normal judge a view by. `None` where the model holds no
    /// calibration record, or the record holds no test.
    pub fn colour_test(&self) -> Option<&StoredColourTest> {
        self.calibration.as_ref()?.colour_test.as_ref()
    }

    /// This model with the colour test `test` in its calibration record, in
    /// place of the one it held. A model with no calibration record holds
    /// no test, and is returned as it is.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::Stored`] where `test` breaks a rule of the stored
    /// colour test ([`validate_colour_model`]).
    pub fn with_colour_test(
        &self,
        test: Option<StoredColourTest>,
    ) -> Result<Self, ColourModelError> {
        let Some(record) = &self.calibration else {
            return Ok(self.clone());
        };
        Self::new(
            self.model.clone(),
            self.image_record_standard_errors.clone(),
            Some(ColourCalibrationRecord {
                colour_test: test,
                ..record.clone()
            }),
        )
    }

    /// This model with `figures`, those the points' view-direction terms were
    /// fitted under, in its calibration record in place of the ones it held.
    /// A model with no calibration record holds none, and is returned as it
    /// is.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::Stored`] where a figure is out of its range
    /// ([`ViewDirectionTermFigures`]).
    pub fn with_view_direction_figures(
        &self,
        figures: Option<ViewDirectionTermFigures>,
    ) -> Result<Self, ColourModelError> {
        let Some(record) = &self.calibration else {
            return Ok(self.clone());
        };
        Self::new(
            self.model.clone(),
            self.image_record_standard_errors.clone(),
            Some(ColourCalibrationRecord {
                view_direction_term: figures,
                ..record.clone()
            }),
        )
    }

    /// The stored model of a reconstruction whose images and cameras were
    /// added, removed or reordered: [`ColourModel::rearranged`] for the
    /// model, with the standard errors and the connected sets moved the
    /// same way.
    ///
    /// Image `j` of the result is image `images[j]` of this model, with its
    /// record, standard error and connected set, or a new image where
    /// `images[j]` is `None`: not calibrated, with no standard error, and
    /// in a connected set of its own, numbered past every set in use, since
    /// its exposure relative to every other image is unknown. Camera `k` of
    /// the result is camera `cameras[k]`, with its curve and its response,
    /// or a camera with no curve and the identity response.
    ///
    /// The calibration record's counts, held-out leftover and options are
    /// kept as they are: they describe the last joint calibration as it
    /// ran, and the leftover is what the kept records were judged against.
    /// Where no calibrated image is left the record is dropped, since the
    /// result holds no record that calibration fitted.
    ///
    /// # Errors
    ///
    /// As [`ColourModel::rearranged`].
    pub fn rearranged(
        &self,
        images: &[Option<usize>],
        cameras: &[Option<usize>],
    ) -> Result<Self, ColourModelError> {
        let model = self.model.rearranged(images, cameras)?;
        let errors = images
            .iter()
            .map(|source| {
                source.map_or(ImageRecordStandardErrors::NAN, |image| {
                    self.image_record_standard_errors[image]
                })
            })
            .collect();
        let calibration = self.calibration.as_ref().map(|record| {
            let mut next = record
                .image_connected_sets
                .iter()
                .max()
                .map_or(0, |&highest| highest.saturating_add(1));
            let image_connected_sets = images
                .iter()
                .map(|source| match source {
                    Some(image) => record.image_connected_sets[*image],
                    None => {
                        let set = next;
                        next = next.saturating_add(1);
                        set
                    }
                })
                .collect();
            ColourCalibrationRecord {
                image_connected_sets,
                ..record.clone()
            }
        });
        Ok(Self {
            model,
            image_record_standard_errors: errors,
            calibration,
        }
        .without_a_record_no_image_holds())
    }

    /// This model with its calibration record dropped where no image is
    /// calibrated.
    fn without_a_record_no_image_holds(mut self) -> Self {
        if self.model.images.iter().all(|record| !record.calibrated) {
            self.calibration = None;
        }
        self
    }

    /// The columns and calibration record of the `.sfmr` file's
    /// `colour_model/` section that hold this model, each value in the one
    /// spelling a file stores
    /// ([`ColourModelColumns::canonicalize`]): a `-0` this model holds is
    /// written `+0`, and a `NaN` standard error as the one `NaN`.
    pub fn to_columns(&self) -> ColourModelColumns {
        let images = self.model.images();
        let vignetting = self.model.vignetting();
        let response = self.model.response();
        let n = images.len();
        let mut columns = ColourModelColumns {
            image_exposure_offsets: Array1::from_iter(images.iter().map(|r| r.exposure_offset)),
            image_channel_offsets_rgb: Array2::from_shape_fn((n, 3), |(i, k)| {
                images[i].channel_offsets[k]
            }),
            image_status: Array1::from_iter(images.iter().map(|r| {
                if r.calibrated {
                    ColourImageStatus::Calibrated.code()
                } else {
                    ColourImageStatus::NotCalibrated.code()
                }
            })),
            image_exposure_offset_standard_errors: Array1::from_iter(
                (self.image_record_standard_errors.iter()).map(|e| e.exposure_offset_stops),
            ),
            image_channel_offset_standard_errors: Array1::from_iter(
                (self.image_record_standard_errors.iter()).map(|e| e.channel_offset_stops),
            ),
            camera_vignetting_rgb_r2_r4_r6: Array3::from_shape_fn(
                (vignetting.len(), 3, 3),
                |(c, ch, k)| vignetting[c].coefficients_rgb[ch][k],
            ),
            camera_vignetting_covered_radii: Array1::from_iter(
                vignetting.iter().map(|v| v.covered_radius),
            ),
            camera_response_q2: Array1::from_iter(response.iter().map(|r| r.coefficient)),
            camera_response_covered_levels: Array1::from_iter(
                response.iter().map(|r| r.covered_level),
            ),
            camera_response_status: Array1::from_iter(response.iter().map(|r| {
                if r.calibrated {
                    ColourResponseStatus::Calibrated.code()
                } else {
                    ColourResponseStatus::NotCalibrated.code()
                }
            })),
            calibration: self.calibration.clone(),
        };
        columns.canonicalize();
        columns
    }

    /// The stored model `columns` hold, for a reconstruction of
    /// `image_count` images and `camera_count` cameras.
    ///
    /// # Errors
    ///
    /// [`ColourModelError::Stored`] where the columns break a rule of the
    /// section
    /// ([`validate_colour_model`]),
    /// which includes columns of another image or camera count.
    pub fn from_columns(
        columns: &ColourModelColumns,
        image_count: usize,
        camera_count: usize,
    ) -> Result<Self, ColourModelError> {
        validate_colour_model(columns, image_count, camera_count)
            .map_err(|why| ColourModelError::Stored { why })?;
        let images = (0..image_count)
            .map(|i| ImageColourRecord {
                exposure_offset: columns.image_exposure_offsets[i],
                channel_offsets: [0, 1, 2].map(|k| columns.image_channel_offsets_rgb[[i, k]]),
                calibrated: columns.image_status[i] == ColourImageStatus::Calibrated.code(),
            })
            .collect();
        let vignetting = (0..camera_count)
            .map(|c| CameraVignetting {
                coefficients_rgb: [0, 1, 2].map(|ch| {
                    [0, 1, 2].map(|k| columns.camera_vignetting_rgb_r2_r4_r6[[c, ch, k]])
                }),
                covered_radius: columns.camera_vignetting_covered_radii[c],
            })
            .collect();
        let response = (0..camera_count)
            .map(|c| CameraResponse {
                coefficient: columns.camera_response_q2[c],
                covered_level: columns.camera_response_covered_levels[c],
                calibrated: columns.camera_response_status[c]
                    == ColourResponseStatus::Calibrated.code(),
            })
            .collect();
        Ok(Self {
            model: ColourModel::new(images, vignetting, response)?,
            image_record_standard_errors: (0..image_count)
                .map(|i| ImageRecordStandardErrors {
                    exposure_offset_stops: columns.image_exposure_offset_standard_errors[i],
                    channel_offset_stops: columns.image_channel_offset_standard_errors[i],
                })
                .collect(),
            calibration: columns.calibration.clone(),
        })
    }
}

/// `value` as a record holds it: `None` where it is not a number, which is
/// where the calibration could not measure it.
fn finite(value: f32) -> Option<f32> {
    value.is_finite().then_some(value)
}

/// The options of a calibration as a file records them.
fn stored_options(options: &ColourCalibrationOptions) -> StoredColourCalibrationOptions {
    StoredColourCalibrationOptions {
        min_observations: u32::try_from(options.min_observations).unwrap_or(u32::MAX),
        min_texels: u32::try_from(options.min_texels).unwrap_or(u32::MAX),
        trim_share: options.trim_share,
        max_rounds: u32::try_from(options.max_rounds).unwrap_or(u32::MAX),
        tolerance_stops: options.tolerance_stops,
        sampler: reading_sampler(options.sampler),
        anisotropic_threshold: options.sampler.anisotropic_threshold(),
    }
}

/// The sampler `choice` as a file records it, beside its threshold
/// ([`SamplerChoice::anisotropic_threshold`]).
pub(crate) fn reading_sampler(choice: SamplerChoice) -> ReadingSampler {
    match choice {
        SamplerChoice::PerView { .. } => ReadingSampler::PerView,
        SamplerChoice::Fixed(Sampler::Bilinear) => ReadingSampler::Bilinear,
        SamplerChoice::Fixed(Sampler::BilinearMip) => ReadingSampler::BilinearMip,
        SamplerChoice::Fixed(Sampler::Anisotropic) => ReadingSampler::Anisotropic,
    }
}

#[cfg(test)]
impl StoredColourModel {
    /// A stored model of `images` images and `cameras` cameras with a
    /// distinct value in every place, for tests: every image calibrated but
    /// image 1, image 2 with a standard error that is not known, the images
    /// in two connected sets, every camera with a curve and a calibrated
    /// response, and a calibration record.
    pub(crate) fn for_tests(images: usize, cameras: usize) -> Self {
        let records = (0..images)
            .map(|i| {
                if i == 1 {
                    return ImageColourRecord::IDENTITY;
                }
                let step = i as f32 / 64.0;
                ImageColourRecord {
                    exposure_offset: 0.25 - step,
                    // `+ 0.0` so that image 0 holds `+0`, the spelling a file
                    // stores, and a round trip gives back the same bits.
                    channel_offsets: [step, -0.5 * step + 0.0, -0.5 * step + 0.0],
                    calibrated: true,
                }
            })
            .collect();
        let vignetting = (0..cameras)
            .map(|c| CameraVignetting {
                coefficients_rgb: [0, 1, 2]
                    .map(|ch| [0, 1, 2].map(|k| -0.125 * (c + ch + 1) as f32 + 0.03125 * k as f32)),
                covered_radius: 0.75 + c as f32 / 16.0,
            })
            .collect();
        let response = (0..cameras)
            .map(|c| CameraResponse {
                coefficient: -0.5 - 0.125 * c as f32,
                covered_level: 200.0 + c as f32,
                calibrated: true,
            })
            .collect();
        let errors = (0..images)
            .map(|i| match i {
                1 | 2 => ImageRecordStandardErrors::NAN,
                _ => ImageRecordStandardErrors {
                    exposure_offset_stops: 0.01 + i as f32 / 1024.0,
                    channel_offset_stops: 0.02 + i as f32 / 1024.0,
                },
            })
            .collect();
        Self::new(
            ColourModel::new(records, vignetting, response).unwrap(),
            errors,
            Some(ColourCalibrationRecord {
                image_connected_sets: (0..images as u32).map(|i| i % 2).collect(),
                point_count: 259,
                observation_count: 1235,
                held_out_leftover_stops_rgb: [0.086, 0.075, 0.113],
                held_out_leftover_common_stops: 0.084,
                held_out_leftover_chromatic_stops: 0.048,
                held_out_leftover_levels_rgb: Some([3.05, 2.52, 3.15]),
                held_out_view_spread_common_stops: Some(0.076),
                held_out_view_spread_chromatic_stops: Some(0.043),
                held_out_record_variance_ratio_common: Some(0.0275),
                held_out_record_variance_ratio_chromatic: Some(0.0275),
                options: stored_options(&ColourCalibrationOptions::default()),
                colour_test: None,
                view_direction_term: None,
            }),
        )
        .unwrap()
    }
}

/// `recon` with [`StoredColourModel::for_tests`] for its images and cameras:
/// a fitted model for a test of an edit to carry.
#[cfg(test)]
pub(crate) fn with_test_colour_model(
    recon: &crate::SfmrReconstruction,
) -> crate::SfmrReconstruction {
    recon
        .with_colour_model(StoredColourModel::for_tests(
            recon.image_count(),
            recon.camera_count(),
        ))
        .unwrap()
}

/// Assert that `after` holds the colour model of `before` bit for bit: every
/// value of every column of the file's section, and the calibration record.
#[cfg(test)]
pub(crate) fn assert_colour_model_carried(
    before: &crate::SfmrReconstruction,
    after: &crate::SfmrReconstruction,
) {
    let (was, is) = (
        before.colour_model().to_columns(),
        after.colour_model().to_columns(),
    );
    assert!(!was.is_identity(), "the test's model is a fitted one");
    let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let floats = |c: &ColourModelColumns| {
        bits(
            c.image_exposure_offsets
                .iter()
                .chain(&c.image_channel_offsets_rgb)
                .chain(&c.image_exposure_offset_standard_errors)
                .chain(&c.image_channel_offset_standard_errors)
                .chain(&c.camera_vignetting_rgb_r2_r4_r6)
                .chain(&c.camera_vignetting_covered_radii)
                .chain(&c.camera_response_q2)
                .chain(&c.camera_response_covered_levels)
                .copied()
                .collect(),
        )
    };
    assert_eq!(floats(&is), floats(&was));
    assert_eq!(is.image_status, was.image_status);
    assert_eq!(is.camera_response_status, was.camera_response_status);
    assert_eq!(is.calibration, was.calibration);
}
