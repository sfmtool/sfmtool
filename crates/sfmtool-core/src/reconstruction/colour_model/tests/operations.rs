// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The operations on a reconstruction's colour model, on the demo scene's
//! photographs with a known record applied: a joint calibration stored, the
//! images not calibrated calibrated against the stored model, the model
//! dropped, and each result saved and read again.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};

use sfmtool_params::Params;

use super::super::{
    assert_colour_model_carried, calibrate_uncalibrated_images_preconditions,
    with_test_colour_model, ColourCalibration, ColourCalibrationError, ColourCalibrationOptions,
    ColourCalibrationState, ColourModel, ColourModelError, DroppedColourModel,
    ImageCalibrationOutcome, ImageColourRecord, ImageRecordPart, ImageRecordStandardErrors,
    StoredColourModel, UncalibratedImageCalibrationOptions, UncalibratedImageReason,
};
use super::{
    coarse_demo, demo_recon, mild_photographs, plain_photographs, with_points, without_response,
};
use crate::camera::sampler::test_pool;
use crate::progress::Progress;
use crate::reconstruction::data::test_support::{test_figures, with_test_view_direction_terms};
use crate::reconstruction::inconsistent_colour::{ClearInconsistentColourOptions, ColourTest};
use crate::{EditedReconstruction, SfmrReconstruction};
use sfmtool_sfmr_format::{ViewDirectionStatus, ViewDirectionTermColumns};

/// `recon` saved under a temporary directory and read again. The demo has
/// no workspace to resolve, so the file is read as columns.
fn saved_and_read(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recon.sfmr");
    recon.save(&path, &Progress::none()).unwrap();
    SfmrReconstruction::from_sfmr_data(sfmtool_sfmr_format::read_sfmr(&path).unwrap()).unwrap()
}

/// `recon`, which is calibrated, with [`test_figures`] in its record.
fn with_figures(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let model = recon.colour_model();
    let model = model.with_view_direction_figures(Some(test_figures()));
    recon.with_colour_model(model.unwrap()).unwrap()
}

/// The bits of every record and curve of a model's images and cameras.
fn record_bits(model: &ColourModel, images: std::ops::Range<usize>) -> Vec<u32> {
    model.images()[images]
        .iter()
        .flat_map(|r| [r.exposure_offset].into_iter().chain(r.channel_offsets))
        .chain(model.vignetting().iter().flat_map(|v| {
            v.coefficients_rgb
                .into_iter()
                .flatten()
                .chain([v.covered_radius])
        }))
        .map(f32::to_bits)
        .collect()
}

/// `recon`, whose model is calibrated, with image 0 reset to not calibrated
/// and every other part of the stored model as it was.
fn with_image_0_not_calibrated(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let stored = recon.colour_model();
    let mut records = stored.model().images().to_vec();
    records[0] = ImageColourRecord::IDENTITY;
    let mut errors = stored.image_record_standard_errors().to_vec();
    errors[0] = ImageRecordStandardErrors::NAN;
    let model = without_response(records, stored.model().vignetting().to_vec()).unwrap();
    let reset = StoredColourModel::new(model, errors, stored.calibration().cloned()).unwrap();
    recon.with_colour_model(reset).unwrap()
}

/// A joint calibration stored in a reconstruction, with its input.
struct StoredCalibration {
    input: SfmrReconstruction,
    /// The colour model of `input`, copied before it was calibrated.
    held: StoredColourModel,
    calibrated: SfmrReconstruction,
    calibration: ColourCalibration,
}

/// The demo scene with coarse tiles on [`mild_photographs`], calibrated by the
/// operation at the default options, once. The input holds a model already,
/// with an image that is not calibrated, a curve and a calibration record that
/// are not this calibration's. So do the points' view-direction terms, which
/// go with that model.
fn stored_calibration() -> &'static StoredCalibration {
    static STORED: OnceLock<StoredCalibration> = OnceLock::new();
    STORED.get_or_init(|| {
        let input = with_test_view_direction_terms(coarse_demo());
        let held = input.colour_model().clone();
        let (calibrated, calibration) = input
            .calibrate_colour_model(
                &mild_photographs().views(),
                None,
                test_pool(),
                &ColourCalibrationOptions::default(),
                &Progress::none(),
            )
            .unwrap();
        StoredCalibration {
            input,
            held,
            calibrated,
            calibration,
        }
    })
}

#[test]
fn a_joint_calibration_is_stored_in_the_reconstruction_and_saved_bit_for_bit() {
    let StoredCalibration {
        input: recon,
        held,
        calibrated,
        calibration,
    } = stored_calibration();
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    assert!(calibration.model.images().iter().all(|r| r.calibrated));
    // The reconstruction holds what the calibration returned and nothing of
    // the model it held, with the colour test read through that model from
    // the same photographs at the default settings of clearing inconsistent
    // colour; and the input is as it was.
    let defaults = ClearInconsistentColourOptions::default();
    let read = ColourTest::of_reconstruction(
        calibrated,
        &mild_photographs().views(),
        None,
        test_pool(),
        &defaults,
        &Progress::none(),
    )
    .unwrap();
    let test = read.to_stored(&defaults);
    assert!(test.bar.is_some());
    assert_eq!(
        calibrated.colour_model(),
        &StoredColourModel::from_calibration(calibration)
            .unwrap()
            .with_colour_test(Some(test))
            .unwrap()
    );
    assert_eq!(ColourTest::of_stored(calibrated, &defaults), Some(read));
    assert_ne!(
        calibrated.colour_model().model().vignetting(),
        held.model().vignetting()
    );
    let record = calibrated.colour_model().calibration().unwrap();
    assert_eq!(record.point_count, calibration.point_count as u64);
    assert_eq!(
        record.held_out_leftover_stops_rgb,
        calibration.held_out_leftover_stops_rgb
    );
    assert_eq!(
        record.image_connected_sets,
        calibration.image_connected_sets
    );
    assert_eq!(recon.colour_model(), held);
    assert_eq!(calibrated.view_direction_figures(), None);
    assert_eq!(calibrated.point_set.view_direction_terms, None);
    assert!(calibrated.content_hash.content_xxh128.is_empty());
    // Every point, image and camera is the input's.
    assert_eq!(
        calibrated.content_xxh128().unwrap().points3d_xxh128,
        recon.content_xxh128().unwrap().points3d_xxh128
    );
    assert_colour_model_carried(calibrated, &saved_and_read(calibrated));
}

#[test]
fn calibrating_the_images_not_calibrated_stores_their_records_and_keeps_the_rest_bit_for_bit() {
    use ImageCalibrationOutcome::{AlreadyCalibrated, NewlyCalibrated, NotCalibrated};
    let views = mild_photographs().views();
    let options = UncalibratedImageCalibrationOptions::default();
    // The calibration of the whole scene, on a third of its points: image 0
    // is calibrated eight times below, each time on its views of them.
    let calibrated = with_points(&stored_calibration().calibrated, |p| p % 3 == 0);
    let mut calibrated = with_figures(&calibrated);
    let mut terms = ViewDirectionTermColumns::not_fitted(calibrated.point_count());
    terms.status[4] = ViewDirectionStatus::Fitted.code();
    terms.coefficients[[4, 1]] = 0.25;
    calibrated.set_view_direction_terms(&terms).unwrap();
    let before = calibrated.colour_model();
    let reset = with_image_0_not_calibrated(&calibrated);

    let (added, report) = reset
        .calibrate_uncalibrated_images(&views, test_pool(), &options, &Progress::none())
        .unwrap();
    assert_eq!(
        report.image_outcomes,
        [
            NewlyCalibrated,
            AlreadyCalibrated,
            AlreadyCalibrated,
            AlreadyCalibrated,
            AlreadyCalibrated
        ]
    );
    assert_eq!(report.not_calibrated_reasons, [None; 5]);
    // The records were judged against the leftover the reconstruction held.
    let record = before.calibration().unwrap();
    assert_eq!(
        [
            report.held_out_leftover_common_stops,
            report.held_out_leftover_chromatic_stops
        ],
        [
            record.held_out_leftover_common_stops,
            record.held_out_leftover_chromatic_stops
        ]
    );
    let stored = added.colour_model();
    assert_eq!(stored.model(), &report.model);
    assert!(stored.model().images()[0].calibrated);
    // Image 0 is back within a few hundredths of a stop of its joint record.
    let (joint, alone) = (before.model().images()[0], stored.model().images()[0]);
    for c in 0..3 {
        let difference = (joint.log2_gains()[c] - alone.log2_gains()[c]).abs();
        assert!(difference < 0.03, "image 0 moved by {difference} stops");
    }
    // Every other record, every curve and every other standard error are
    // the joint calibration's bit for bit.
    assert_eq!(
        record_bits(stored.model(), 1..5),
        record_bits(before.model(), 1..5)
    );
    let error_bits = |m: &StoredColourModel| -> Vec<[u32; 2]> {
        m.image_record_standard_errors()
            .iter()
            .map(|e| e.to_array().map(f32::to_bits))
            .collect()
    };
    assert_eq!(error_bits(stored)[1..], error_bits(before)[1..]);
    assert_eq!(
        stored.image_record_standard_errors()[0],
        report.image_record_standard_errors[0]
    );
    // The record still describes the joint calibration, with the connected
    // sets this calibration gave.
    let (was, is) = (before.calibration().unwrap(), stored.calibration().unwrap());
    assert_eq!(is.image_connected_sets, report.image_connected_sets);
    assert_eq!(
        (is.point_count, is.observation_count, is.options),
        (was.point_count, was.observation_count, was.options)
    );
    assert_eq!(
        is.held_out_leftover_stops_rgb,
        was.held_out_leftover_stops_rgb
    );
    assert_eq!(
        (
            is.held_out_leftover_common_stops,
            is.held_out_leftover_chromatic_stops
        ),
        (
            was.held_out_leftover_common_stops,
            was.held_out_leftover_chromatic_stops
        )
    );
    let read = saved_and_read(&added);
    assert_colour_model_carried(&added, &read);
    // The records the terms were fitted with are still there, so are they.
    for value in [&added, &read] {
        assert_eq!(value.point_set.view_direction_term_columns(), terms);
        assert_eq!(value.view_direction_figures(), Some(&test_figures()));
    }
    // The colour test is read again, through the model with the new record,
    // in place of the one the joint calibration stored.
    let defaults = ClearInconsistentColourOptions::default();
    let read_again = ColourTest::of_reconstruction(
        &added,
        &views,
        None,
        test_pool(),
        &defaults,
        &Progress::none(),
    )
    .unwrap()
    .to_stored(&defaults);
    assert_eq!(is.colour_test, Some(read_again));
    assert_ne!(is.colour_test, was.colour_test);
    // Where a calibrated image has no photograph, no test is read, and none
    // is stored.
    let mut without_image_3 = views.clone();
    without_image_3[3] = None;
    let (lacking, report_lacking) = reset
        .calibrate_uncalibrated_images(&without_image_3, test_pool(), &options, &Progress::none())
        .unwrap();
    assert_eq!(report_lacking.image_outcomes[0], NewlyCalibrated);
    assert!(lacking.colour_model().calibration().is_some());
    assert_eq!(lacking.colour_model().colour_test(), None);
    // The terms the reconstruction holds are divided out of what the image
    // is compared by: a term at every point moves its record. With a
    // photograph withheld no colour test is read for it.
    let mut every_point = reset.clone_for_edit();
    let mut terms = ViewDirectionTermColumns::not_fitted(reset.point_count());
    terms.status.fill(ViewDirectionStatus::Fitted.code());
    for mut row in terms.coefficients.rows_mut() {
        row.assign(&ndarray::arr1(&[0.125, -0.0625, 0.25]));
    }
    every_point.set_view_direction_terms(&terms).unwrap();
    let (_, with_terms) = every_point
        .calibrate_uncalibrated_images(&without_image_3, test_pool(), &options, &Progress::none())
        .unwrap();
    let moved = with_terms.model.images()[0].exposure_offset
        - report_lacking.model.images()[0].exposure_offset;
    assert!(moved.abs() > 0.05, "the terms move the record by {moved}");

    // The result is stored only against a model of its own size, and a
    // newly calibrated record only beside a calibration record.
    assert!(matches!(
        StoredColourModel::identity(4, 1).with_newly_calibrated_images(&report),
        Err(ColourModelError::Counts {
            model_images: 5,
            images: 4,
            ..
        })
    ));
    assert!(matches!(
        StoredColourModel::identity(5, 1).with_newly_calibrated_images(&report),
        Err(ColourModelError::Stored { .. })
    ));

    // Without image 0's photograph its record cannot be fitted: it stays not
    // calibrated, with no standard error, and the model is the one given.
    let mut without = views.clone();
    without[0] = None;
    let (kept, report) = reset
        .calibrate_uncalibrated_images(&without, test_pool(), &options, &Progress::none())
        .unwrap();
    assert_eq!(report.image_outcomes[0], NotCalibrated);
    assert_eq!(
        report.not_calibrated_reasons,
        [
            Some(UncalibratedImageReason::NoComparableView),
            None,
            None,
            None,
            None
        ]
    );
    assert_eq!(kept.colour_model(), reset.colour_model());
    assert!(kept.colour_model().image_record_standard_errors()[0]
        .to_array()
        .iter()
        .all(|e| e.is_nan()));

    // Judged against a leftover far below what the views scatter, the
    // fitted record is not kept, and the reason names the part whose
    // standard error is furthest above its leftover, with the two figures;
    // a part whose leftover is 0 is the furthest above.
    use ImageRecordPart::{ChannelOffsets, ExposureOffset};
    for (leftover, expected_part) in [
        ([1e-4, 2e-4], None),
        ([1e-4, 0.0], Some(ChannelOffsets)),
        ([0.0, 1e-4], Some(ExposureOffset)),
    ] {
        let stored = reset.colour_model();
        let mut record = stored.calibration().unwrap().clone();
        [
            record.held_out_leftover_common_stops,
            record.held_out_leftover_chromatic_stops,
        ] = leftover;
        let strict = reset
            .with_colour_model(
                StoredColourModel::new(
                    stored.model().clone(),
                    stored.image_record_standard_errors().to_vec(),
                    Some(record),
                )
                .unwrap(),
            )
            .unwrap();
        let (_, report) = strict
            .calibrate_uncalibrated_images(&views, test_pool(), &options, &Progress::none())
            .unwrap();
        assert_eq!(report.image_outcomes[0], NotCalibrated);
        let errors = report.image_record_standard_errors[0].to_array();
        let above = |k: usize| {
            if leftover[k] > 0.0 {
                errors[k] / leftover[k]
            } else {
                f32::INFINITY
            }
        };
        let furthest = usize::from(above(1) > above(0));
        let part = [ExposureOffset, ChannelOffsets][furthest];
        if let Some(expected) = expected_part {
            assert_eq!(part, expected);
        }
        assert_eq!(
            report.not_calibrated_reasons[0],
            Some(UncalibratedImageReason::StandardError {
                part,
                standard_error_stops: errors[furthest],
                held_out_leftover_stops: leftover[furthest],
            })
        );
        assert!(errors[furthest] >= leftover[furthest]);
        assert_eq!(
            report.not_calibrated_reasons[0].unwrap().name(),
            "standard_error"
        );
    }
}

#[test]
fn images_cannot_be_calibrated_on_their_own_without_a_joint_calibration() {
    let recon = demo_recon();
    assert_eq!(
        recon.can_calibrate_uncalibrated_images(),
        Err(ColourCalibrationError::NoSettledCalibration)
    );
    let views = mild_photographs().views();
    let refused = recon.calibrate_uncalibrated_images(
        &views,
        test_pool(),
        &UncalibratedImageCalibrationOptions::default(),
        &Progress::none(),
    );
    assert_eq!(
        refused.err(),
        Some(ColourCalibrationError::NoSettledCalibration)
    );
    // A camera's curve with no calibrated image is no joint calibration
    // either.
    let model = recon.colour_model();
    let mut vignetting = model.model().vignetting().to_vec();
    vignetting[0].coefficients_rgb = [[-0.25, 0.0, 0.0]; 3];
    vignetting[0].covered_radius = 0.8;
    let curve_only = recon
        .with_colour_model(
            StoredColourModel::new(
                without_response(model.model().images().to_vec(), vignetting).unwrap(),
                model.image_record_standard_errors().to_vec(),
                None,
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(
        curve_only
            .calibrate_uncalibrated_images(
                &views,
                test_pool(),
                &UncalibratedImageCalibrationOptions::default(),
                &Progress::none(),
            )
            .err(),
        Some(ColourCalibrationError::NoSettledCalibration)
    );
    assert_eq!(
        curve_only.can_calibrate_uncalibrated_images(),
        Err(ColourCalibrationError::NoSettledCalibration)
    );
    assert_eq!(
        with_test_colour_model(recon).can_calibrate_uncalibrated_images(),
        Ok(())
    );
    // Options out of range and a cancel are the calibration's own errors.
    let bad = ColourCalibrationOptions {
        min_texels: 0,
        ..Default::default()
    };
    assert!(matches!(
        recon.calibrate_colour_model(&views, None, test_pool(), &bad, &Progress::none()),
        Err(ColourCalibrationError::Options { .. })
    ));
    let flag = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&flag);
    assert!(matches!(
        recon.calibrate_colour_model(
            &views,
            None,
            test_pool(),
            &ColourCalibrationOptions::default(),
            &cancelled
        ),
        Err(ColourCalibrationError::Cancelled)
    ));
}

#[test]
fn dropping_the_colour_model_leaves_the_identity_model() {
    let recon = demo_recon();
    let calibrated = recon
        .with_colour_model(StoredColourModel::for_tests(
            recon.image_count(),
            recon.camera_count(),
        ))
        .unwrap();
    // The test model calibrates every image but image 1 and gives the camera
    // a curve.
    let (dropped, what) = calibrated.drop_colour_model();
    assert_eq!(
        what,
        DroppedColourModel {
            calibrated_images: recon.image_count() - 1,
            cameras_with_vignetting: 1,
            cameras_with_response: 1,
        }
    );
    assert_eq!(
        dropped.colour_model(),
        &StoredColourModel::identity(recon.image_count(), recon.camera_count())
    );
    assert!(dropped.colour_model().calibration().is_none());
    assert!(dropped.content_hash.content_xxh128.is_empty());
    // The calibrated input is unchanged, and a reconstruction with the
    // identity model already is returned as it is.
    assert!(!calibrated.colour_model().is_identity());
    let loaded = saved_and_read(recon);
    let (again, what) = loaded.drop_colour_model();
    assert_eq!(
        what,
        DroppedColourModel {
            calibrated_images: 0,
            cameras_with_vignetting: 0,
            cameras_with_response: 0,
        }
    );
    assert!(!again.content_hash.content_xxh128.is_empty());
    assert_eq!(
        again.content_hash.content_xxh128,
        loaded.content_hash.content_xxh128
    );
}

/// The images not calibrated are calibrated where some image is calibrated and
/// some is not, a point at infinity among the points, after what a joint
/// calibration needs is there.
#[test]
fn the_images_not_calibrated_need_calibrated_ones_and_one_that_is_not() {
    let mut recon = demo_recon().clone();
    let far = &mut recon.point_set.points[5];
    far.position = far.position.coords.normalize().into();
    far.w = 0.0;
    let refusal = |recon: &SfmrReconstruction| {
        calibrate_uncalibrated_images_preconditions(&EditedReconstruction::new(Arc::new(
            recon.clone(),
        )))
    };
    assert_eq!(
        refusal(&recon),
        Err(ColourCalibrationError::NoSettledCalibration)
    );
    // The test model calibrates every image but image 1.
    let (images, cameras) = (recon.image_count(), recon.camera_count());
    let model = StoredColourModel::for_tests(images, cameras);
    let mut recon = recon.with_colour_model(model.clone()).unwrap();
    assert_eq!(refusal(&recon), Ok(()));

    let mut records = model.model().images().to_vec();
    records[1].calibrated = true;
    let mut errors = model.image_record_standard_errors().to_vec();
    errors[1] = errors[0];
    let every = ColourModel::new(
        records,
        model.model().vignetting().to_vec(),
        model.model().response().to_vec(),
    );
    let every = StoredColourModel::new(every.unwrap(), errors, model.calibration().cloned());
    let every = recon.with_colour_model(every.unwrap()).unwrap();
    let refused = refusal(&every).unwrap_err();
    assert_eq!(
        refused,
        ColourCalibrationError::EveryImageCalibrated {
            image_count: images
        }
    );
    assert_eq!(
        refused.to_string(),
        format!("every one of the reconstruction's {images} images is calibrated already")
    );
    assert_eq!(
        ColourCalibrationError::EveryImageCalibrated { image_count: 1 }.to_string(),
        "the reconstruction's one image is calibrated already"
    );
    // The calibration itself takes it, and gives the model it holds.
    let options = UncalibratedImageCalibrationOptions::default();
    let views = plain_photographs().views();
    let (same, report) = every
        .calibrate_uncalibrated_images(&views, test_pool(), &options, &Progress::none())
        .unwrap();
    assert_eq!(same.colour_model(), every.colour_model());
    assert!(report.not_calibrated_reasons.iter().all(Option::is_none));

    // What the joint calibration needs is asked first.
    recon.point_set.keypoints_xy = None;
    assert_eq!(
        refusal(&recon),
        Err(ColourCalibrationError::NoInlineKeypoints)
    );
}

/// The options that both calibrations have share their defaults and what is
/// refused of them.
#[test]
fn the_options_are_the_joint_calibration_s_but_the_rounds() {
    let options = UncalibratedImageCalibrationOptions::default();
    let mut joint = ColourCalibrationOptions::default().to_value();
    let shared = joint.as_object_mut().unwrap();
    assert!(shared.remove("max_rounds").is_some());
    assert!(shared.remove("tolerance_stops").is_some());
    assert_eq!(options.to_value(), joint);
    assert_eq!(options.validate(), Ok(()));
    for (name, bad) in [
        (
            "min_observations",
            UncalibratedImageCalibrationOptions {
                min_observations: 1,
                ..options
            },
        ),
        (
            "min_texels",
            UncalibratedImageCalibrationOptions {
                min_texels: 0,
                ..options
            },
        ),
        (
            "trim_share",
            UncalibratedImageCalibrationOptions {
                trim_share: 0.0,
                ..options
            },
        ),
    ] {
        let refused = bad.validate();
        assert!(
            matches!(&refused, Err(ColourCalibrationError::Options { name: n, .. }) if *n == name),
            "{name}: {refused:?}"
        );
    }
}
