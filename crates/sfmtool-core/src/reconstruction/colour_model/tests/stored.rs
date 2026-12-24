// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The stored colour model: its rules, carrying it to another set of
//! images, and how a reconstruction loads, saves and carries it through the
//! operations that change its images.

use std::sync::Arc;

use sfmtool_sfmr_format::{ReadingSampler, SFMR_FORMAT_VERSION};

use crate::progress::Progress;
use crate::reconstruction::sort_images::sort_images_by_name;
use crate::{EditedReconstruction, SfmrReconstruction};

use super::super::{
    CameraVignetting, ColourCalibration, ColourCalibrationOptions, ColourCalibrationState,
    ColourModel, ColourModelError, ImageColourRecord, ImageRecordStandardErrors, StoredColourModel,
    UncalibratedResponseReason,
};
use super::without_response;

/// The bits of every standard error, so that two `NaN`s compare.
fn error_bits(model: &StoredColourModel) -> Vec<[u32; 2]> {
    model
        .image_record_standard_errors()
        .iter()
        .map(|e| e.to_array().map(f32::to_bits))
        .collect()
}

/// The demo reconstruction with a calibrated colour model: eight images,
/// one camera.
fn calibrated_demo() -> SfmrReconstruction {
    let demo = SfmrReconstruction::demo(40);
    let model = StoredColourModel::for_tests(demo.image_count(), demo.camera_count());
    demo.with_colour_model(model).unwrap()
}

#[test]
fn the_stored_model_refuses_parts_a_file_cannot_hold() {
    let good = StoredColourModel::for_tests(4, 2);
    let model = good.model().clone();
    let errors = good.image_record_standard_errors().to_vec();
    let record = good.calibration().cloned();
    let refused = |errors: Vec<ImageRecordStandardErrors>, record| match StoredColourModel::new(
        model.clone(),
        errors,
        record,
    ) {
        Err(ColourModelError::Stored { why }) => why,
        other => panic!("expected a refusal, got {other:?}"),
    };
    // A standard error on the image that is not calibrated.
    let mut with_error = errors.clone();
    with_error[1] = ImageRecordStandardErrors {
        exposure_offset_stops: 0.01,
        channel_offset_stops: 0.01,
    };
    assert!(refused(with_error, record.clone()).contains("image 1 is not calibrated"));
    // A standard error known for one part only.
    let mut half = errors.clone();
    half[0].channel_offset_stops = f32::NAN;
    assert!(refused(half, record.clone()).contains("image 0's standard errors are"));
    // One row too few.
    assert!(refused(errors[..3].to_vec(), record.clone()).contains("has shape [3], not [4]"));
    // Calibrated images with no calibration record.
    assert!(refused(errors.clone(), None).contains("but 3 images are calibrated"));
    // Connected sets of another length.
    let mut short = record.clone().unwrap();
    short.image_connected_sets.pop();
    assert!(refused(errors.clone(), Some(short)).contains("image_connected_sets has 3 entries"));
    // A record on a model with no calibrated image.
    assert!(matches!(
        StoredColourModel::new(
            ColourModel::identity(2, 1),
            vec![ImageRecordStandardErrors::NAN; 2],
            record
        ),
        Err(ColourModelError::Stored { why }) if why.contains("but no image is calibrated")
    ));

    // The identity model holds no error and no record.
    let identity = StoredColourModel::identity(3, 2);
    assert!(identity.model().is_identity());
    assert!(identity.calibration().is_none());
    assert!(identity
        .image_record_standard_errors()
        .iter()
        .flat_map(|e| e.to_array())
        .all(|e| e.is_nan()));
}

#[test]
fn a_calibration_is_stored_with_its_figures_and_a_not_calibrated_one_as_the_identity() {
    let records = vec![
        ImageColourRecord {
            exposure_offset: 0.5,
            channel_offsets: [0.125, -0.125, 0.0],
            calibrated: true,
        },
        ImageColourRecord::IDENTITY,
        ImageColourRecord {
            exposure_offset: -0.5,
            channel_offsets: [0.0; 3],
            calibrated: true,
        },
    ];
    let vignetting = vec![CameraVignetting {
        coefficients_rgb: [[-0.5, 0.25, 0.0]; 3],
        covered_radius: 0.8,
    }];
    let calibration = ColourCalibration {
        view_direction_term: None,
        point_view_direction_terms: Vec::new(),
        model: without_response(records, vignetting).unwrap(),
        state: ColourCalibrationState::Calibrated,
        image_connected_sets: vec![0, 1, 0],
        image_observation_counts: vec![40, 1, 35],
        point_count: 30,
        observation_count: 76,
        common_texel_count: 9000,
        clipped_texel_count: 12,
        held_out_leftover_stops_rgb: [0.09, 0.08, 0.11],
        held_out_leftover_common_stops: 0.085,
        held_out_leftover_chromatic_stops: 0.05,
        held_out_leftover_levels_rgb: [3.1, 2.6, 3.2],
        held_out_view_spread_common_stops: 0.07,
        held_out_view_spread_chromatic_stops: 0.04,
        held_out_record_variance_ratio_common: 0.08,
        held_out_record_variance_ratio_chromatic: 0.07,
        uncorrected_spread_stops_rgb: [0.2; 3],
        // The image left not calibrated has a standard error the test on
        // it failed; the stored model keeps none for it.
        image_record_standard_errors: [[0.014, 0.012], [0.2, 0.1], [0.016, 0.013]]
            .map(|[t, c]| ImageRecordStandardErrors {
                exposure_offset_stops: t,
                channel_offset_stops: c,
            })
            .to_vec(),
        camera_vignetting_log2_gains_at_covered_radii_rgb: vec![[-0.22; 3]],
        camera_vignetting_standard_errors_stops_rgb: vec![[0.03; 3]],
        camera_vignetting_f_values: vec![20.0],
        camera_vignetting_p_values: vec![0.003],
        camera_vignetting_reasons: vec![None],
        camera_response_coefficient_standard_errors: vec![f32::NAN],
        camera_response_z_values: vec![f32::NAN],
        camera_response_reasons: vec![Some(UncalibratedResponseReason::NoData)],
        keep_passes: 1,
        judged_fit_returned: true,
        rounds: 4,
        converged: true,
        options: ColourCalibrationOptions::default(),
    };
    let stored = StoredColourModel::from_calibration(&calibration).unwrap();
    assert_eq!(stored.model(), &calibration.model);
    let errors = stored.image_record_standard_errors();
    assert_eq!(
        (errors[0].to_array(), errors[2].to_array()),
        ([0.014, 0.012], [0.016, 0.013])
    );
    assert!(errors[1].to_array().iter().all(|e| e.is_nan()));
    let record = stored.calibration().unwrap();
    assert_eq!(record.image_connected_sets, vec![0, 1, 0]);
    assert_eq!((record.point_count, record.observation_count), (30, 76));
    assert_eq!(record.held_out_leftover_stops_rgb, [0.09, 0.08, 0.11]);
    assert_eq!(record.held_out_leftover_common_stops, 0.085);
    assert_eq!(record.held_out_leftover_chromatic_stops, 0.05);
    assert_eq!(record.held_out_view_spread_common_stops, Some(0.07));
    assert_eq!(record.held_out_view_spread_chromatic_stops, Some(0.04));
    assert_eq!(record.held_out_record_variance_ratio_common, Some(0.08));
    assert_eq!(record.held_out_record_variance_ratio_chromatic, Some(0.07));
    // The options as a file records them: the default sampler is the
    // sampler rule, with its threshold.
    let options = ColourCalibrationOptions::default();
    assert_eq!(record.options.max_rounds, 20);
    assert_eq!(
        record.options.min_observations as usize,
        options.min_observations
    );
    assert_eq!(record.options.min_texels as usize, options.min_texels);
    assert_eq!(record.options.trim_share, options.trim_share);
    assert_eq!(record.options.tolerance_stops, options.tolerance_stops);
    assert_eq!(record.options.sampler, ReadingSampler::PerView);
    assert_eq!(
        record.options.anisotropic_threshold,
        options.sampler.anisotropic_threshold()
    );

    // A calibration that calibrated nothing reports a leftover that is not
    // a number, and is stored as the identity model with no record.
    let nothing = ColourCalibration {
        model: ColourModel::identity(3, 1),
        state: ColourCalibrationState::NotCalibrated,
        held_out_leftover_stops_rgb: [f32::NAN; 3],
        held_out_leftover_common_stops: f32::NAN,
        held_out_leftover_chromatic_stops: f32::NAN,
        image_record_standard_errors: vec![ImageRecordStandardErrors::INFINITY; 3],
        ..calibration
    };
    assert_eq!(
        StoredColourModel::from_calibration(&nothing).unwrap(),
        StoredColourModel::identity(3, 1)
    );
}

#[test]
fn a_rearranged_stored_model_moves_each_record_with_its_error_and_its_set() {
    let stored = StoredColourModel::for_tests(5, 2);
    let record = stored.calibration().unwrap().clone();
    assert_eq!(record.image_connected_sets, vec![0, 1, 0, 1, 0]);

    // Image 3 first, a new image, image 0, image 4; image 1 and 2 dropped.
    // The cameras swap and a third is added.
    let moved = stored
        .rearranged(
            &[Some(3), None, Some(0), Some(4)],
            &[Some(1), Some(0), None],
        )
        .unwrap();
    let images = moved.model().images();
    assert_eq!(images[0], stored.model().images()[3]);
    assert_eq!(images[1], ImageColourRecord::IDENTITY);
    assert_eq!(images[2], stored.model().images()[0]);
    assert_eq!(images[3], stored.model().images()[4]);
    let (was, is) = (error_bits(&stored), error_bits(&moved));
    assert_eq!((is[0], is[2], is[3]), (was[3], was[0], was[4]));
    assert!(moved.image_record_standard_errors()[1]
        .to_array()
        .iter()
        .all(|e| e.is_nan()));
    assert_eq!(
        moved.model().vignetting(),
        [
            stored.model().vignetting()[1],
            stored.model().vignetting()[0],
            CameraVignetting::default()
        ]
    );
    // The added image is in a set of its own, past every set in use, and
    // the figures of the last joint calibration are kept as they were.
    let carried = moved.calibration().unwrap();
    assert_eq!(carried.image_connected_sets, vec![1, 2, 0, 0]);
    assert_eq!(
        (carried.point_count, carried.observation_count),
        (record.point_count, record.observation_count)
    );
    assert_eq!(
        carried.held_out_leftover_stops_rgb,
        record.held_out_leftover_stops_rgb
    );
    assert_eq!(carried.options, record.options);

    // Two added images get two sets.
    let two = stored
        .rearranged(&[None, Some(0), None], &[Some(0), Some(1)])
        .unwrap();
    assert_eq!(
        two.calibration().unwrap().image_connected_sets,
        vec![2, 0, 3]
    );

    // With no calibrated image left, no record is left: only the image
    // that is not calibrated and a new one. The cameras keep their curves.
    let none = stored
        .rearranged(&[Some(1), None], &[Some(0), Some(1)])
        .unwrap();
    assert!(none.calibration().is_none());
    assert!(none.model().images().iter().all(|r| !r.calibrated));
    assert_eq!(none.model().vignetting(), stored.model().vignetting());

    // The errors are the model's.
    assert_eq!(
        stored.rearranged(&[Some(0), Some(0)], &[]),
        Err(ColourModelError::ImageRepeated { image: 0 })
    );
    assert_eq!(
        stored.rearranged(&[Some(5)], &[]),
        Err(ColourModelError::ImageOutOfRange {
            image: 5,
            images: 5
        })
    );
}

#[test]
fn the_columns_of_a_stored_model_give_it_back() {
    let stored = StoredColourModel::for_tests(6, 2);
    let columns = stored.to_columns();
    let back = StoredColourModel::from_columns(&columns, 6, 2).unwrap();
    assert_eq!(back, stored);
    assert_eq!(error_bits(&back), error_bits(&stored));
    // Columns of another image count are refused.
    assert!(matches!(
        StoredColourModel::from_columns(&columns, 5, 2),
        Err(ColourModelError::Stored { why }) if why.contains("not [5] for 5 images")
    ));
}

#[test]
fn a_reconstruction_saves_and_loads_its_colour_model_bit_for_bit() {
    let recon = calibrated_demo();
    // Replacing the model makes a value that is no longer its file.
    assert!(recon.content_hash.content_xxh128.is_empty());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("calibrated.sfmr");
    recon.save(&path, &Progress::none()).unwrap();
    // The demo has no workspace to resolve, so the file is read as columns.
    let read = |path: &std::path::Path| {
        SfmrReconstruction::from_sfmr_data(sfmtool_sfmr_format::read_sfmr(path).unwrap()).unwrap()
    };
    let loaded = read(&path);
    assert_eq!(loaded.metadata.version, SFMR_FORMAT_VERSION);
    assert_eq!(loaded.colour_model(), recon.colour_model());
    assert_eq!(
        error_bits(loaded.colour_model()),
        error_bits(recon.colour_model())
    );
    let bits = |m: &StoredColourModel| -> Vec<u32> {
        m.model()
            .images()
            .iter()
            .flat_map(|r| {
                [r.exposure_offset]
                    .into_iter()
                    .chain(r.channel_offsets)
                    .map(f32::to_bits)
            })
            .chain(m.model().vignetting().iter().flat_map(|v| {
                v.coefficients_rgb
                    .iter()
                    .flatten()
                    .copied()
                    .chain([v.covered_radius])
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            }))
            .collect()
    };
    assert_eq!(bits(loaded.colour_model()), bits(recon.colour_model()));
    // The model is part of what the reconstruction is: the same value with
    // the identity model has another content hash.
    let plain = SfmrReconstruction::demo(40);
    assert_ne!(
        recon.content_xxh128().unwrap().content_xxh128,
        plain.content_xxh128().unwrap().content_xxh128
    );
    assert_eq!(
        loaded.content_hash.content_xxh128,
        recon.content_xxh128().unwrap().content_xxh128
    );

    // A model of another size is refused, and the value keeps its own.
    assert_eq!(
        plain
            .with_colour_model(StoredColourModel::identity(7, 1))
            .err(),
        Some(ColourModelError::Counts {
            model_images: 7,
            model_cameras: 1,
            images: 8,
            cameras: 1
        })
    );
    assert!(plain.colour_model().model().is_identity());
}

#[test]
fn a_fitted_model_out_of_step_with_the_images_is_not_replaced_and_a_write_refuses_it() {
    // `ImageSet::images` is a public field: a caller that adds an image in
    // place leaves the model at the old count.
    let add_in_place = |recon: &mut SfmrReconstruction| {
        let mut image = recon.image_set.images[0].clone();
        image.name = "added_in_place.jpg".to_string();
        recon.image_set.images.push(image);
    };
    // An identity model of the old count stands for the identity model of
    // the lists as they are.
    let mut plain = SfmrReconstruction::demo(40);
    add_in_place(&mut plain);
    assert_eq!(plain.colour_model(), &StoredColourModel::identity(8, 1));
    assert_eq!(
        *plain.image_set.colour_model_in_step(),
        StoredColourModel::identity(9, 1)
    );
    // A fitted model of the old count does not: its rows belong to the
    // images it was fitted for. It is handed on as held, and the check a
    // write runs on it refuses it for the lists as they are.
    let mut fitted = calibrated_demo();
    let held = fitted.colour_model().clone();
    add_in_place(&mut fitted);
    let in_step = fitted.image_set.colour_model_in_step();
    assert_eq!(*in_step, held);
    let refusal =
        sfmtool_sfmr_format::validate_colour_model(&in_step.to_columns(), 9, 1).unwrap_err();
    assert!(
        refusal.contains("colour_model/image_exposure_offsets has shape [8], not [9]"),
        "{refusal}"
    );
    // One fitted value is enough: a camera's curve with no image calibrated.
    let curve_only = held.rearranged(&[None; 8], &[Some(0)]).unwrap();
    assert!(curve_only.calibration().is_none() && !curve_only.is_identity());
    let mut curved = SfmrReconstruction::demo(40)
        .with_colour_model(curve_only.clone())
        .unwrap();
    add_in_place(&mut curved);
    assert_eq!(*curved.image_set.colour_model_in_step(), curve_only);
}

#[test]
fn removing_and_reordering_images_carries_each_colour_record() {
    let recon = calibrated_demo();
    let stored = recon.colour_model().clone();
    // Images 6, 0 and 3, in that order: five removed, three reordered.
    let subset = recon.subset_by_image_indices(&[6, 0, 3], true).unwrap();
    let expected = stored
        .rearranged(&[Some(6), Some(0), Some(3)], &[Some(0)])
        .unwrap();
    assert_eq!(subset.colour_model(), &expected);
    assert_eq!(
        subset.colour_model().model().images(),
        [6, 0, 3].map(|i| stored.model().images()[i])
    );
    assert_eq!(
        error_bits(subset.colour_model()),
        [6, 0, 3].map(|i| error_bits(&stored)[i])
    );
    assert_eq!(
        subset
            .colour_model()
            .calibration()
            .unwrap()
            .image_connected_sets,
        vec![0, 0, 1]
    );
    assert_eq!(
        subset.colour_model().model().vignetting(),
        stored.model().vignetting()
    );
    // It saves: the model is in step with the three images.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("subset.sfmr");
    subset.save(&path, &Progress::none()).unwrap();
    assert_eq!(
        SfmrReconstruction::from_sfmr_data(sfmtool_sfmr_format::read_sfmr(&path).unwrap())
            .unwrap()
            .colour_model(),
        &expected
    );

    // Only the image that is not calibrated kept: no calibration record.
    let lone = recon.subset_by_image_indices(&[1], false).unwrap();
    assert!(lone.colour_model().calibration().is_none());
}

#[test]
fn sorting_images_by_name_carries_each_colour_record() {
    let recon = calibrated_demo();
    // The demo's images reversed, then sorted back into name order.
    let reversed = recon
        .subset_by_image_indices(&[7, 6, 5, 4, 3, 2, 1, 0], false)
        .unwrap();
    assert_eq!(
        reversed.colour_model().model().images()[0],
        recon.colour_model().model().images()[7]
    );
    let sorted = sort_images_by_name(&reversed).unwrap();
    assert_eq!(sorted.moved(), 8);
    assert_eq!(sorted.reconstruction.colour_model(), recon.colour_model());
}

#[test]
fn edits_that_keep_the_images_keep_the_colour_model() {
    let recon = calibrated_demo();
    let stored = recon.colour_model();
    // A similarity of the scene.
    let mut transform =
        crate::Se3Transform::from_axis_angle(nalgebra::Vector3::z_axis().into_inner(), 0.3)
            .unwrap();
    transform.translation = nalgebra::Vector3::new(1.0, -2.0, 0.5);
    transform.scale = 1.5;
    assert_eq!(recon.apply_se3_transform(&transform).colour_model(), stored);
    super::super::assert_colour_model_carried(&recon, &recon.apply_se3_transform(&transform));
    // A point filter.
    let mask: Vec<bool> = (0..recon.point_count()).map(|p| p % 2 == 0).collect();
    assert_eq!(recon.filter_points_by_mask(&mask).colour_model(), stored);
    // A point edit, materialised.
    let mut edited = EditedReconstruction::new(Arc::new(recon.clone()));
    edited.delete_point(3).unwrap();
    assert_eq!(edited.materialize().0.colour_model(), stored);
}

#[test]
fn a_file_without_the_section_loads_with_the_identity_model() {
    // The checked-in ground truth is older than version 19 and holds no
    // colour model; it is read where it is and not written.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr",
    );
    let recon = SfmrReconstruction::load(&path, &Progress::none()).unwrap();
    assert!(recon.metadata.version < SFMR_FORMAT_VERSION);
    assert_eq!(
        recon.colour_model(),
        &StoredColourModel::identity(recon.image_count(), recon.camera_count())
    );
}
