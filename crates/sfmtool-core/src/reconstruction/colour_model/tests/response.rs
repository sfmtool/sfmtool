// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests of the camera response: the curve and its inverse, the model that
//! holds it, and the calibration that fits it and decides whether to keep
//! it.

use super::super::calibrate::{
    calibrate_at_views, calibrate_from_tiles, calibrate_from_tiles_with, hashed_group,
    in_first_half, response_reason_on_half_fits, response_reason_on_jackknife, response_z,
    CalibrationTestOptions, HalfFitEvidence, JackknifeEvidence, ReadViews, Rendered, ResponseTerm,
    TrimHold,
};
use super::super::gains::{read_point, GainScratch, GainTexels, PointReads, ResponseTables};
use super::super::*;
use super::{
    bits, calibrate_tiles, calibrate_uncalibrated_tiles, converged, demo_observation, demo_recon,
    random_model, seoul_bull_copy, synthetic_tiles_of_brightness, vignetting, Photographs,
    Synthetic,
};
use crate::camera::sampler::{test_pool, test_regions, SamplerChoice};
use crate::camera::{PhotographCache, PhotographCacheOptions};
use crate::patch::reference_view::render_view_tile;
use crate::patch::reference_view::ViewTile;
use crate::patch::PatchCloud;
use crate::progress::Progress;
use crate::reconstruction::data::default_demo_scene;

/// A camera whose highlights are compressed by `coefficient` stops at 255,
/// fitted up to `covered_level`.
pub(super) fn shoulder(coefficient: f32, covered_level: f32) -> CameraResponse {
    CameraResponse {
        coefficient,
        covered_level,
        calibrated: true,
    }
}

/// `model` with the response of each camera replaced.
pub(super) fn with_response(model: &ColourModel, response: Vec<CameraResponse>) -> ColourModel {
    ColourModel::new(
        model.images().to_vec(),
        model.vignetting().to_vec(),
        response,
    )
    .unwrap()
}

#[test]
fn a_response_is_zero_to_128_a_square_above_it_and_held_past_its_covered_level() {
    let response = shoulder(-1.6, 230.0);
    assert_eq!(RESPONSE_START_LEVEL, 128.0);
    for level in [0.0, 60.0, 128.0] {
        assert_eq!(response.log2_gain(level), 0.0);
    }
    // Half way from 128 to 255 the square is a quarter.
    assert!((response.log2_gain(191.5) - -0.4).abs() < 1e-6);
    let at_cover = -1.6 * (102.0_f32 / 127.0).powi(2);
    assert!((response.log2_gain(230.0) - at_cover).abs() < 1e-6);
    for level in [231.0, 255.0, 400.0] {
        assert_eq!(response.log2_gain(level), response.log2_gain(230.0));
    }
    // The three channels of a pixel take the gain of its brightest one: the
    // ratios between them are the sRGB decode's.
    let decoded = response.decode([40, 200, 90]);
    let factor = (-response.log2_gain(200.0)).exp2();
    for (got, stored) in decoded.iter().zip([40, 200, 90]) {
        assert_eq!(*got, srgb_decode(stored) * factor);
    }
    // A shoulder holds more light than the sRGB decode says, and a pixel
    // with no value above 128 holds exactly what it says.
    assert!(decoded[1] > srgb_decode(200));
    assert_eq!(
        response.decode([128, 7, 100]),
        [128, 7, 100].map(srgb_decode)
    );

    // What is zero: a coefficient of zero, or a covered level that leaves
    // the curve no range.
    assert!(CameraResponse::default().is_zero());
    assert!(shoulder(0.0, 240.0).is_zero());
    assert!(shoulder(-1.0, 128.0).is_zero());
    assert!(!response.is_zero());
}

#[test]
fn encoding_inverts_decoding_through_a_shoulder_and_the_curve_is_increasing() {
    for response in [
        shoulder(-1.77, 236.0),
        shoulder(-4.4, 228.0),
        shoulder(-0.6, 207.5),
        shoulder(0.5, 255.0),
    ] {
        assert!(response.is_increasing(), "{response:?}");
        let curve = response.curve();
        // Every grey comes back, and so does a colour whose channels differ.
        for stored in 0..=255u8 {
            for colour in [[stored; 3], [stored, stored / 2, stored / 3]] {
                let back = curve.encode(response.decode(colour));
                for c in 0..3 {
                    assert!(
                        (back[c] - f32::from(colour[c])).abs() < 0.01,
                        "{response:?}: {colour:?} came back {back:?}"
                    );
                }
            }
        }
        // The brightest stored value rises with the light, through the
        // start level, the covered level and 255.
        let mut before = f32::NEG_INFINITY;
        let top = response.decode([255; 3])[0];
        for step in 0..=4000 {
            let level = curve.brightest_stored(1.5 * top * step as f32 / 4000.0);
            assert!(level >= before, "{response:?} at step {step}");
            before = level;
        }
        // Between two stored values the level read from the table is within
        // a hundredth of a level of the curve's own inverse: the light of a
        // level between two whole ones comes back as that level.
        for tenth in 1281..(10.0 * response.covered_level) as u32 {
            let level = tenth as f32 / 10.0;
            let light = sfmtool_sfmr_format::colour_response_light(
                response.coefficient,
                response.covered_level,
                level,
            );
            assert!(
                (curve.brightest_stored(light) - level).abs() < 0.01,
                "{response:?} at {level}"
            );
        }
        // Past 255 the curve is held and the encode runs on, not clamped.
        let over = curve.encode([2.0 * top; 3]);
        assert!(over[0] > 255.0 && over[0].is_finite(), "{over:?}");
        let held = response.log2_gain(response.covered_level).exp2();
        assert!((over[0] - srgb_encode(2.0 * top * held)).abs() < 1e-3);
    }
    // No input makes the encode fail.
    let curve = shoulder(-1.0, 200.0).curve();
    for light in [f32::NAN, f32::INFINITY, -1.0, 0.0] {
        let _ = curve.encode([light, 0.2, 0.1]);
        let _ = curve.brightest_stored(light);
    }
}

#[test]
fn a_model_whose_responses_are_the_identity_applies_as_a_model_without_the_term() {
    let records = vec![
        ImageColourRecord {
            exposure_offset: 0.7,
            channel_offsets: [0.2, -0.05, -0.15],
            calibrated: true,
        },
        ImageColourRecord::IDENTITY,
    ];
    let curve = vignetting(-0.6, 0.2);
    // Three spellings of the identity response: the default, a covered
    // level with a coefficient of zero, and a calibrated zero.
    for response in [
        CameraResponse::default(),
        CameraResponse {
            covered_level: 236.0,
            ..Default::default()
        },
        shoulder(0.0, 236.0),
    ] {
        let model = ColourModel::new(records.clone(), vec![curve], vec![response]).unwrap();
        for image in 0..2 {
            let record = model.photograph_record(image, 0, 640, 480).unwrap();
            for position in [[320.0, 240.0], [12.5, 400.5], [640.0, 0.0]] {
                // The expression a model without the term applies.
                let gains = record.recorded_log2_gains(position);
                let factors = gains.map(|g| (-g).exp2());
                for stored in [[0, 0, 0], [7, 100, 250], [255, 254, 129], [200, 200, 200]] {
                    let brightest = f32::from(stored[0].max(stored[1]).max(stored[2]));
                    assert_eq!(
                        record.log2_gains(position, brightest).map(f32::to_bits),
                        gains.map(f32::to_bits)
                    );
                    let common = record.to_common_linear(stored, position);
                    let expected = [0, 1, 2].map(|c| srgb_decode(stored[c]) * factors[c]);
                    assert_eq!(common.map(f32::to_bits), expected.map(f32::to_bits));
                    // And back: the sRGB encode of the value times the gain.
                    let back = record.from_common_linear(common, position);
                    let expected = [0, 1, 2].map(|c| srgb_encode(common[c] * gains[c].exp2()));
                    assert_eq!(back.map(f32::to_bits), expected.map(f32::to_bits));
                }
            }
        }
        let tile = CommonColourTile {
            linear_rgb: ndarray::Array3::from_shape_fn((2, 2, 3), |(r, c, k)| {
                0.05 + 0.3 * (r + 2 * c) as f32 + 0.01 * k as f32
            }),
            valid: vec![true; 4],
        };
        assert_eq!(
            tile.encoded_rgb(&response).unwrap(),
            tile.linear_rgb.mapv(srgb_encode)
        );
    }
    assert!(ColourModel::identity(2, 3)
        .response()
        .iter()
        .all(|r| *r == CameraResponse::default()));
}

#[test]
fn a_tile_with_a_zero_record_comes_back_byte_for_byte_through_its_camera_s_response() {
    // Every stored colour of a small tile, through a strong shoulder with
    // an identity record: the decode and the encode cancel.
    let response = shoulder(-2.4, 221.0);
    let model = ColourModel::new(
        vec![ImageColourRecord {
            calibrated: true,
            ..ImageColourRecord::IDENTITY
        }],
        vec![CameraVignetting::default()],
        vec![response],
    )
    .unwrap();
    let record = model.photograph_record(0, 0, 64, 64).unwrap();
    let samples = ndarray::Array3::from_shape_fn((16, 16, 3), |(r, c, k)| {
        let level = (r * 16 + c) as u8;
        match k {
            0 => level,
            1 => level.wrapping_mul(7).wrapping_add(31),
            _ => 255 - level,
        }
    });
    // A tile of the demo scene for the fields a tile carries, with the
    // samples replaced.
    let recon = demo_recon();
    let scene = default_demo_scene();
    let photographs = Photographs::new(recon, scene.tiled_photographs());
    let views = photographs.views();
    let view = views[2].as_ref().unwrap();
    let (point, keypoint) = demo_observation(2);
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .unwrap();
    let rendered = render_view_tile(
        &cloud.patches[point],
        view,
        &mut test_regions(view.source),
        Some(keypoint),
        16,
        SamplerChoice::per_view(),
        &Progress::none(),
    )
    .unwrap();
    let tile = ViewTile {
        samples: samples.clone(),
        valid: vec![true; 256],
        ..rendered
    };
    let positions: Vec<Option<[f32; 2]>> = (0..256)
        .map(|k| Some([(k % 16) as f32 * 4.0 + 0.5, (k / 16) as f32 * 4.0 + 0.5]))
        .collect();
    let common = tile_in_common_colour(&tile, &positions, &record).unwrap();
    // The values in the common colour space are not the sRGB decode's: the
    // response was applied.
    assert!(common.linear_rgb[[15, 15, 0]] > srgb_decode(255));
    let back = common
        .encoded_rgb(&response)
        .unwrap()
        .mapv(|v| v.round().clamp(0.0, 255.0) as u8);
    assert_eq!(back, samples);
    // Sample by sample through the record gives the same bytes.
    for (k, position) in positions.iter().enumerate() {
        let (r, c) = (k / 16, k % 16);
        let stored = [0, 1, 2].map(|ch| samples[[r, c, ch]]);
        let position = position.unwrap();
        let again = record.from_common_linear(record.to_common_linear(stored, position), position);
        assert_eq!(again.map(|v| v.round() as u8), stored);
    }
    // Encoded with the sRGB encode instead, the bright samples are not the
    // tile's.
    let plain = common
        .encoded_rgb(&CameraResponse::default())
        .unwrap()
        .mapv(|v| v.round().clamp(0.0, 255.0) as u8);
    assert_ne!(plain, samples);
    // A tile a caller built with other than three channels is refused, not
    // read past its end.
    for channels in [1, 2, 4] {
        let tile = CommonColourTile {
            linear_rgb: ndarray::Array3::from_elem((4, 4, channels), 0.5),
            valid: vec![true; 16],
        };
        assert_eq!(
            tile.encoded_rgb(&response),
            Err(ColourModelError::CommonTileShape {
                shape: [4, 4, channels]
            })
        );
    }
}

#[test]
fn a_response_that_is_not_valid_is_refused() {
    let model = |response: Vec<CameraResponse>| {
        ColourModel::new(vec![], vec![CameraVignetting::default(); 2], response)
    };
    let fine = CameraResponse::default();
    assert_eq!(
        model(vec![fine]),
        Err(ColourModelError::ResponseCount {
            responses: 1,
            cameras: 2
        })
    );
    for (coefficient, covered_level) in
        [(f32::NAN, 200.0), (f32::INFINITY, 200.0), (-1.0, f32::NAN)]
    {
        assert!(matches!(
            model(vec![fine, shoulder(coefficient, covered_level)]),
            Err(ColourModelError::NonFinite { .. })
        ));
    }
    for level in [-1.0, 255.5] {
        assert_eq!(
            model(vec![fine, shoulder(-1.0, level)]),
            Err(ColourModelError::CoveredLevel { camera: 1, level })
        );
    }
    assert_eq!(
        model(vec![
            CameraResponse {
                coefficient: -0.5,
                covered_level: 200.0,
                calibrated: false
            },
            fine
        ]),
        Err(ColourModelError::UncalibratedResponse { camera: 0 })
    );
    // A positive coefficient past the slope of the decode makes two stored
    // values one light; so does one so negative that the light overflows.
    for coefficient in [0.9, 3.0, -1e30] {
        assert!(!shoulder(coefficient, 255.0).is_increasing());
        assert_eq!(
            model(vec![fine, shoulder(coefficient, 255.0)]),
            Err(ColourModelError::ResponseNotIncreasing { camera: 1 })
        );
    }
    // The same coefficient with a covered level that leaves it no range is
    // the identity, and passes.
    assert!(model(vec![fine, shoulder(3.0, 100.0)]).is_ok());
    assert!(model(vec![fine, shoulder(0.8, 255.0)]).is_ok());
    assert!(model(vec![fine, shoulder(-6.0, 255.0)]).is_ok());
}

#[test]
fn a_model_carries_each_camera_s_response_with_its_vignetting() {
    let base = random_model(3, 0.5, 0.1, vec![vignetting(-0.4, 0.1); 2], 5);
    let responses = vec![shoulder(-1.2, 230.0), shoulder(-0.4, 210.0)];
    let model = with_response(&base, responses.clone());
    assert!(!model.is_identity());
    // A new camera first, camera 1 twice and camera 0 dropped.
    let moved = model
        .rearranged(&[Some(2), None], &[None, Some(1), Some(1)])
        .unwrap();
    assert_eq!(
        moved.response(),
        [CameraResponse::default(), responses[1], responses[1]]
    );
    assert_eq!(moved.vignetting()[1], model.vignetting()[1]);
    assert_eq!(
        model.rearranged(&[], &[Some(2)]),
        Err(ColourModelError::CameraOutOfRange {
            camera: 2,
            cameras: 2
        })
    );
    // A photograph's record applies its camera's response.
    let record = model.photograph_record(0, 1, 100, 100).unwrap();
    assert_eq!(record.response(), &responses[1]);
    let gains = record.log2_gains([50.0, 50.0], 250.0);
    let recorded = record.recorded_log2_gains([50.0, 50.0]);
    for c in 0..3 {
        assert_eq!(gains[c], recorded[c] + responses[1].log2_gain(250.0));
    }
    // A model with only a response is not the identity.
    let only = with_response(&ColourModel::identity(1, 2), responses);
    assert!(!only.is_identity());
}

/// Twelve images of one camera at exposures within `exposure` stops, bright
/// enough that a third of the texels are above the level a response starts
/// at.
pub(super) fn one_camera(points: usize, noise_stops: f64, seed: u64) -> Synthetic {
    Synthetic {
        image_sets: vec![(0..12).collect()],
        image_cameras: vec![0; 12],
        points,
        views: 5,
        noise_stops,
        wrong_surface_share: 0.0,
        max_radius: 0.9,
        seed,
    }
}

#[test]
fn the_calibration_recovers_a_known_response_and_finds_none_where_none_was_applied() {
    // Exposures within 0.7 stops of the mean: what puts each texel at
    // several places on the curve.
    let base = random_model(12, 0.7, 0.1, vec![vignetting(-0.4, -0.1)], 41);
    let spec = one_camera(500, 0.02, 77);

    // A shoulder of 1.5 stops at 255.
    let truth = with_response(&base, vec![shoulder(-1.5, 255.0)]);
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 2.5);
    let calibration = calibrate_tiles(&rendered, &spec.image_cameras, 1, &converged());
    let response = calibration.model.response()[0];
    assert!(
        response.calibrated,
        "{:?}",
        calibration.camera_response_reasons
    );
    assert_eq!(calibration.camera_response_reasons, vec![None]);
    // The covered level is the 0.99 quantile of the texels' brightest
    // values, and the curve at it is the truth's to a twentieth of a stop.
    assert!(
        (190.0..254.0).contains(&response.covered_level),
        "{response:?}"
    );
    let level = response.covered_level;
    let (got, want) = (
        response.log2_gain(level),
        truth.response()[0].log2_gain(level),
    );
    assert!(want < -0.3, "the test's curve is {want} stops at {level}");
    assert!((got - want).abs() < 0.05, "{got} against {want}");
    // The coefficient is far more than three standard errors from zero: 32.
    let z = calibration.camera_response_z_values[0];
    assert!(z > 5.0 * RESPONSE_MIN_Z, "z {z}");
    let standard_error = calibration.camera_response_coefficient_standard_errors[0];
    assert_eq!(z, response.coefficient.abs() / standard_error);
    // The records are the truth's up to the gauge, in the stops of the
    // truth's decode.
    assert!(super::record_difference(&truth, &calibration.model) < 0.05);
    for level in calibration.held_out_leftover_levels_rgb {
        assert!(level.is_finite() && level > 0.0 && level < 3.0, "{level}");
    }
    // Without the term the same tiles are fitted worse, in stored levels.
    let without = calibrate_from_tiles(
        &rendered,
        &spec.image_cameras,
        1,
        &converged(),
        ResponseTerm::Left,
        &Progress::none(),
    )
    .unwrap();
    assert!(without.model.response()[0].is_zero());
    for c in 0..3 {
        assert!(
            calibration.held_out_leftover_levels_rgb[c] < without.held_out_leftover_levels_rgb[c],
            "{:?} against {:?}",
            calibration.held_out_leftover_levels_rgb,
            without.held_out_leftover_levels_rgb
        );
    }

    // The same photographs through the sRGB curve: whatever the rule
    // decides, the curve it returns is the sRGB decode to a fiftieth of a
    // stop.
    let rendered = synthetic_tiles_of_brightness(&base, &spec, 2.5);
    let calibration = calibrate_tiles(&rendered, &spec.image_cameras, 1, &converged());
    let response = calibration.model.response()[0];
    let at_cover = response.log2_gain(response.covered_level);
    assert!(at_cover.abs() < 0.02, "{response:?}");
    assert_eq!(
        response.calibrated,
        calibration.camera_response_reasons[0].is_none()
    );
}

/// The bits of a calibration's model, its figures in stops and in stored
/// levels, its images' standard errors, its rounds and whether its fit on
/// every point converged: what a calibration that keeps no response shares
/// with the calibration without the term.
fn model_and_figures(c: &ColourCalibration) -> Vec<u32> {
    let mut values = bits(&c.model, 0..c.model.images().len());
    values.extend(
        (c.held_out_leftover_stops_rgb.into_iter())
            .chain([
                c.held_out_leftover_common_stops,
                c.held_out_leftover_chromatic_stops,
            ])
            .chain(c.held_out_leftover_levels_rgb)
            .chain(c.uncorrected_spread_stops_rgb)
            .chain(
                c.image_record_standard_errors
                    .iter()
                    .flat_map(|e| e.to_array()),
            )
            .map(f32::to_bits),
    );
    values.extend([c.rounds as u32, u32::from(c.converged)]);
    values
}

#[test]
fn a_camera_with_no_range_of_exposure_or_no_bright_texel_gets_no_response() {
    // Every photograph at one exposure: a curve changes every view of a
    // point alike, so nothing tells a shoulder from a darker surface.
    let flat = random_model(12, 0.0, 0.0, vec![CameraVignetting::default()], 3);
    let truth = with_response(&flat, vec![shoulder(-1.5, 255.0)]);
    let spec = one_camera(300, 0.05, 9);
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 2.5);
    let options = ColourCalibrationOptions::default();
    let calibration = calibrate_tiles(&rendered, &spec.image_cameras, 1, &options);
    let response = calibration.model.response()[0];
    assert!(
        !response.calibrated && response.coefficient == 0.0,
        "{response:?}"
    );
    // The covered level is set all the same, as a covered radius is.
    assert!(response.covered_level > RESPONSE_START_LEVEL);
    // With no data for the coefficient, its fits may drift without
    // settling as well as disagree.
    let reason = calibration.camera_response_reasons[0].unwrap();
    assert!(
        matches!(
            reason,
            UncalibratedResponseReason::NotConverged
                | UncalibratedResponseReason::NotDetermined { .. }
                | UncalibratedResponseReason::NotBetter { .. }
                | UncalibratedResponseReason::NotIncreasing
        ),
        "{reason:?}"
    );
    // The reason carries the figures it was decided on, and the report
    // gives the same ones.
    match reason {
        UncalibratedResponseReason::NotDetermined {
            z,
            min_z,
            coefficient_standard_error,
        } => {
            assert!(z < min_z && min_z == RESPONSE_MIN_Z, "{reason:?}");
            assert_eq!(z, calibration.camera_response_z_values[0]);
            assert_eq!(
                coefficient_standard_error,
                calibration.camera_response_coefficient_standard_errors[0]
            );
        }
        UncalibratedResponseReason::NotBetter {
            levels_without,
            levels_with,
        } => {
            assert_ne!(
                levels_with.partial_cmp(&levels_without),
                Some(std::cmp::Ordering::Less),
                "{reason:?}"
            );
            // Refused before the jackknife: no standard error was read.
            assert!(calibration.camera_response_coefficient_standard_errors[0].is_nan());
            assert!(calibration.camera_response_z_values[0].is_nan());
        }
        _ => {}
    }

    // A calibration that keeps no response is the calibration without the
    // term, to the bit: the model and every figure in stops.
    let without = calibrate_from_tiles(
        &rendered,
        &spec.image_cameras,
        1,
        &options,
        ResponseTerm::Left,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(model_and_figures(&calibration), model_and_figures(&without));
    assert_eq!(
        calibration.image_connected_sets,
        without.image_connected_sets
    );
    assert_eq!(
        without.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NoData)]
    );

    // Dim photographs: no texel is above the level a response starts at.
    let dim = random_model(12, 0.3, 0.05, vec![CameraVignetting::default()], 4);
    let rendered = synthetic_tiles_of_brightness(&dim, &spec, 0.5);
    let calibration = calibrate_tiles(&rendered, &spec.image_cameras, 1, &options);
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    assert_eq!(
        calibration.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NoData)]
    );
    assert!(calibration.camera_response_coefficient_standard_errors[0].is_nan());
    assert!(calibration.camera_response_z_values[0].is_nan());
    assert!(calibration.model.response()[0].covered_level <= RESPONSE_START_LEVEL);
    for (reason, name) in [
        (UncalibratedResponseReason::NoData, "no_data"),
        (UncalibratedResponseReason::NotConverged, "not_converged"),
        (UncalibratedResponseReason::NotIncreasing, "not_increasing"),
        (
            UncalibratedResponseReason::NotBetter {
                levels_without: 2.9,
                levels_with: 3.0,
            },
            "not_better",
        ),
        (
            UncalibratedResponseReason::NotDetermined {
                z: 1.5,
                min_z: 3.0,
                coefficient_standard_error: 0.3,
            },
            "not_determined",
        ),
    ] {
        assert_eq!(reason.name(), name);
    }
}

#[test]
fn the_response_regressor_does_not_follow_a_view_s_own_deviation() {
    // One point seen five times by one camera at one exposure, each view
    // off by a gain no term holds. A regressor taken from each view's own
    // stored values is larger for the brighter views, so it is correlated
    // with what the fit explains; the calibration's, taken from the median
    // of all the views, is the same number for every view.
    let model = ColourModel::identity(5, 1);
    let spec = Synthetic {
        image_sets: vec![(0..5).collect()],
        image_cameras: vec![0; 5],
        points: 1,
        views: 5,
        noise_stops: 0.15,
        wrong_surface_share: 0.0,
        max_radius: 0.0,
        seed: 123,
    };
    let rendered = synthetic_tiles_of_brightness(&model, &spec, 2.5);
    // The response being fitted starts at a coefficient of zero.
    let fitted = with_response(
        &model,
        vec![CameraResponse {
            coefficient: 0.0,
            covered_level: 250.0,
            calibrated: true,
        }],
    );
    let point = &rendered.points[0];
    let reading = read_point(
        point,
        &fitted,
        &ResponseTables::of(&fitted),
        None,
        GainTexels::Trimmed(0.8),
        PointReads {
            regressors: true,
            levels: false,
            kept: false,
        },
        &mut GainScratch::default(),
    );
    let covariance = |regressors: &[f32]| -> f32 {
        let n = regressors.len() as f32;
        let mean_y = reading.gains.iter().map(|y| y[0]).sum::<f32>() / n;
        let mean_r = regressors.iter().sum::<f32>() / n;
        (reading.gains.iter().zip(regressors))
            .map(|(y, r)| (y[0] - mean_y) * (r - mean_r))
            .sum::<f32>()
            / n
    };
    let own: Vec<f32> = (point.views.iter())
        .map(|view| {
            let (mut weighted, mut weights) = (0.0, 0.0);
            for texel in view.rgb.as_chunks::<3>().0 {
                let brightest = f32::from(texel[0].max(texel[1]).max(texel[2]));
                let q = (brightest.min(250.0) - 128.0).max(0.0) / 127.0;
                let weight = srgb_decode(texel[0]).powi(2);
                weighted += weight * q * q;
                weights += weight;
            }
            weighted / weights
        })
        .collect();
    let consensus: Vec<f32> = reading.regressors.iter().map(|r| r[0]).collect();
    assert!(consensus[0] > 0.05, "{consensus:?}");
    assert!(
        consensus.iter().all(|r| *r == consensus[0]),
        "{consensus:?}"
    );
    assert_eq!(covariance(&consensus), 0.0);
    // The views' gains differ by a tenth of a stop or so, and the
    // own-values regressor rises with them.
    assert!(covariance(&own) > 1e-3, "{}", covariance(&own));
}

#[test]
fn images_added_later_are_read_through_the_responses_which_stay_as_they_are() {
    // Twelve images of one camera with a shoulder. The model holds the
    // truth's records of the first eight, its vignetting and its response;
    // the other four are then calibrated against them.
    let base = random_model(12, 0.6, 0.1, vec![vignetting(-0.4, -0.1)], 23);
    let truth = with_response(&base, vec![shoulder(-1.5, 255.0)]);
    let spec = one_camera(600, 0.02, 31);
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 2.5);
    let records = |response: CameraResponse| {
        let mut records = truth.images().to_vec();
        records[8..].fill(ImageColourRecord::IDENTITY);
        ColourModel::new(records, truth.vignetting().to_vec(), vec![response]).unwrap()
    };
    let calibrate = |model: &ColourModel| {
        calibrate_uncalibrated_tiles(
            &rendered,
            &SettledColourCalibration {
                model,
                image_connected_sets: &[0; 12],
                held_out_leftover_common_stops: 0.05,
                held_out_leftover_chromatic_stops: 0.05,
                held_out_record_variance_ratios: [0.0; 2],
                view_direction_terms: None,
            },
        )
    };
    let model = records(truth.response()[0]);
    let added = calibrate(&model);
    // Nothing settled moves, the response included.
    assert_eq!(bits(&added.model, 0..8), bits(&model, 0..8));
    assert_eq!(added.model.response(), model.response());
    let worst = |fitted: &ColourModel| {
        (8..12)
            .map(|image| super::record_error(fitted, image, truth.images()[image].log2_gains()))
            .fold(0.0_f32, f32::max)
    };
    for image in 8..12 {
        assert_eq!(
            added.image_outcomes[image],
            ImageCalibrationOutcome::NewlyCalibrated
        );
    }
    assert!(worst(&added.model) < 0.03, "{}", worst(&added.model));
    // Read through the sRGB decode instead, the added records are further
    // from the truth: the settled views and the added ones are then read
    // through a curve their photographs were not stored with.
    let without = calibrate(&records(CameraResponse::default()));
    assert!(
        worst(&without.model) > 2.0 * worst(&added.model),
        "{} against {}",
        worst(&without.model),
        worst(&added.model)
    );
}

#[test]
fn seoul_bull_keeps_no_response_and_is_calibrated_as_without_the_term() {
    let (_dir, recon) = seoul_bull_copy();
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let read = ReadViews::read(&recon, &cache, None, &Progress::none()).unwrap();
    let views = read.views();
    let options = ColourCalibrationOptions::default();
    let run = |term| {
        calibrate_at_views(
            &recon,
            &views,
            None,
            test_pool(),
            &options,
            term,
            &Progress::none(),
        )
        .unwrap()
    };
    let (with, without) = (run(ResponseTerm::Fitted), run(ResponseTerm::Left));
    // The camera keeps no response. Which condition it fails is not pinned
    // here: on these photographs the figures each condition compares are
    // close to their bars, and each reason is tested on a constructed case
    // with a wide margin.
    let response = with.model.response()[0];
    assert!(!response.calibrated && response.coefficient == 0.0);
    assert!(with.camera_response_reasons[0].is_some());
    assert_eq!(response.covered_level, 207.0);
    assert!(with.converged);
    // The model and the figures in stops are those of the calibration with
    // no response term, to the bit.
    assert_eq!(bits(&with.model, 0..17), bits(&without.model, 0..17));
    let stops = |c: &ColourCalibration| {
        (c.held_out_leftover_stops_rgb.into_iter())
            .chain([
                c.held_out_leftover_common_stops,
                c.held_out_leftover_chromatic_stops,
            ])
            .chain(
                c.image_record_standard_errors
                    .iter()
                    .flat_map(|e| e.to_array()),
            )
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    assert_eq!(stops(&with), stops(&without));
    assert_eq!(with.rounds, without.rounds);
    // The leftovers are measured figures of real photographs, and they move
    // with the last bits of the arithmetic, which differ between platforms:
    // the shrinkage of the view-direction terms is settled in steps that end
    // at a step of 2% or less, and near the end the steps are about 2%, so the
    // last bits decide how many are taken. Red moves the most: 0.0882 stops
    // on Windows and 0.0905 on macOS on arm64, and 0.0882 to 0.0900 on Windows
    // with the gains changed in their last bit and a few bytes of the tiles by
    // one level. Green was then 0.0780 to 0.0789 and blue 0.1162 to 0.1179,
    // and the levels 3.08 to 3.11, 2.55 to 2.56 and 3.13 to 3.16. The levels
    // on macOS are 3.165, 2.577 and 3.142, so the red level's range covers
    // 3.08 to 3.165.
    for (got, (want, within)) in (with.held_out_leftover_stops_rgb.iter()).zip([
        (0.089, 0.003),
        (0.079, 0.002),
        (0.117, 0.002),
    ]) {
        assert!(
            (got - want).abs() < within,
            "{:?}",
            with.held_out_leftover_stops_rgb
        );
    }
    for (got, (want, within)) in
        (with.held_out_leftover_levels_rgb.iter()).zip([(3.125, 0.07), (2.56, 0.05), (3.15, 0.05)])
    {
        assert!(
            (got - want).abs() < within,
            "{:?}",
            with.held_out_leftover_levels_rgb
        );
    }
    assert_eq!(
        with.held_out_leftover_levels_rgb,
        without.held_out_leftover_levels_rgb
    );
}

#[test]
fn the_keep_rule_takes_its_reasons_in_order_each_on_a_wide_margin() {
    // The half fits of a response that passes widely: converged, increasing,
    // and a pooled leftover in stored levels 30% lower with it.
    let halves = HalfFitEvidence {
        converged: true,
        increasing: true,
        levels_without: 5.0,
        levels_with: 3.5,
    };
    assert_eq!(response_reason_on_half_fits(&halves), None);
    // 30% higher with it: not better, with the two figures.
    let higher = HalfFitEvidence {
        levels_with: 6.5,
        ..halves
    };
    assert_eq!(
        response_reason_on_half_fits(&higher),
        Some(UncalibratedResponseReason::NotBetter {
            levels_without: 5.0,
            levels_with: 6.5,
        })
    );
    // Two equal figures are not lower, and neither is a `NaN` on either
    // side.
    for (without, with) in [(5.0, 5.0), (5.0, f32::NAN), (f32::NAN, 3.5)] {
        let reason = response_reason_on_half_fits(&HalfFitEvidence {
            levels_without: without,
            levels_with: with,
            ..halves
        });
        let Some(UncalibratedResponseReason::NotBetter {
            levels_without,
            levels_with,
        }) = reason
        else {
            panic!("{without} against {with}: {reason:?}");
        };
        assert_eq!(
            (levels_without.to_bits(), levels_with.to_bits()),
            (without.to_bits(), with.to_bits())
        );
    }
    // The first that fails is the reason: not converged, not increasing, not
    // better.
    let all = HalfFitEvidence {
        converged: false,
        increasing: false,
        ..higher
    };
    assert_eq!(
        response_reason_on_half_fits(&all),
        Some(UncalibratedResponseReason::NotConverged)
    );
    assert_eq!(
        response_reason_on_half_fits(&HalfFitEvidence {
            converged: true,
            ..all
        }),
        Some(UncalibratedResponseReason::NotIncreasing)
    );

    // The jackknife of a response that passes widely: `z` of 10.
    let jackknife = JackknifeEvidence {
        converged: true,
        increasing: true,
        coefficient_standard_error: 0.15,
        z: 10.0,
    };
    assert_eq!(response_reason_on_jackknife(&jackknife), None);
    // `z` of 1, a third of the threshold: not determined, with its figures.
    let one_error = JackknifeEvidence {
        z: 1.0,
        ..jackknife
    };
    assert_eq!(
        response_reason_on_jackknife(&one_error),
        Some(UncalibratedResponseReason::NotDetermined {
            z: 1.0,
            min_z: RESPONSE_MIN_Z,
            coefficient_standard_error: 0.15,
        })
    );
    assert_eq!(RESPONSE_MIN_Z, 3.0);
    // `z` exactly at the threshold passes; a `NaN` does not; an infinite one
    // does.
    for (z, kept) in [
        (RESPONSE_MIN_Z, true),
        (f32::NAN, false),
        (f32::INFINITY, true),
    ] {
        assert_eq!(
            response_reason_on_jackknife(&JackknifeEvidence { z, ..jackknife }).is_none(),
            kept,
            "z {z}"
        );
    }
    let all = JackknifeEvidence {
        converged: false,
        increasing: false,
        ..one_error
    };
    assert_eq!(
        response_reason_on_jackknife(&all),
        Some(UncalibratedResponseReason::NotConverged)
    );
    assert_eq!(
        response_reason_on_jackknife(&JackknifeEvidence {
            converged: true,
            ..all
        }),
        Some(UncalibratedResponseReason::NotIncreasing)
    );

    // `z`: the coefficient over its standard error, in absolute value; `0`
    // for a zero coefficient, whatever the standard error; `0` for an
    // infinite standard error and infinite for a zero one.
    assert_eq!(response_z(-1.5, 0.25), 6.0);
    assert_eq!(response_z(0.5, 0.25), 2.0);
    assert_eq!(response_z(0.0, 0.0), 0.0);
    assert_eq!(response_z(0.0, f32::INFINITY), 0.0);
    assert_eq!(response_z(-1.0, f32::INFINITY), 0.0);
    assert_eq!(response_z(-1.0, 0.0), f32::INFINITY);
    // A coefficient that is not finite, or a standard error that is `NaN`,
    // as a refit with a `NaN` coefficient gives, is no `z`: it passes no bar.
    for (coefficient, standard_error) in [
        (f32::INFINITY, 0.25),
        (f32::NEG_INFINITY, 0.25),
        (f32::NAN, 0.25),
        (-1.5, f32::NAN),
        (0.0, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
    ] {
        let z = response_z(coefficient, standard_error);
        assert!(z.is_nan(), "{coefficient} over {standard_error}: {z}");
        let reason = response_reason_on_jackknife(&JackknifeEvidence { z, ..jackknife });
        assert!(
            matches!(
                reason,
                Some(UncalibratedResponseReason::NotDetermined { .. })
            ),
            "{reason:?}"
        );
    }
}

/// [`synthetic_tiles_of_brightness`] of `spec` with the points of the first
/// half of the held-out split ([`in_first_half`]) stored through
/// `first`'s colours and the other points through `second`'s.
fn halves_stored_through(first: &ColourModel, second: &ColourModel, spec: &Synthetic) -> Rendered {
    let a = synthetic_tiles_of_brightness(first, spec, 2.5);
    let b = synthetic_tiles_of_brightness(second, spec, 2.5);
    let points = (a.points.into_iter())
        .zip(b.points)
        .map(|(a, b)| {
            assert_eq!(a.point, b.point);
            if in_first_half(a.point) {
                a
            } else {
                b
            }
        })
        .collect();
    Rendered { points, ..a }
}

#[test]
fn a_response_refused_on_its_half_fits_runs_no_fit_of_the_jackknife() {
    // Twelve images of one camera, one half of the points stored through a
    // strong shoulder and the other through the sRGB curve: each half fit's
    // curve is wrong for the half it is read on, and the response raises the
    // camera's leftover in stored levels.
    let base = random_model(12, 0.7, 0.1, vec![vignetting(-0.4, -0.1)], 41);
    let shouldered = with_response(&base, vec![shoulder(-3.0, 255.0)]);
    let spec = one_camera(400, 0.02, 77);
    let rendered = halves_stored_through(&shouldered, &base, &spec);
    let run = |rendered: &Rendered, test: CalibrationTestOptions| {
        let fits = std::sync::atomic::AtomicUsize::new(0);
        let calibration = calibrate_from_tiles_with(
            rendered,
            &spec.image_cameras,
            1,
            &converged(),
            ResponseTerm::Fitted,
            test,
            &fits,
            &Progress::none(),
        )
        .unwrap();
        (calibration, fits.into_inner())
    };
    let (refused, fits) = run(&rendered, CalibrationTestOptions::default());
    let Some(UncalibratedResponseReason::NotBetter {
        levels_without,
        levels_with,
    }) = refused.camera_response_reasons[0]
    else {
        panic!("{:?}", refused.camera_response_reasons);
    };
    // Higher with the response, by about a tenth.
    assert!(
        levels_with > 1.05 * levels_without,
        "{levels_with} against {levels_without}"
    );
    // No standard error of the response was read. The fits run are the
    // pairs with the vignetting and with the responses, and the fit on
    // every point with a refit for each group of photographs holding an
    // image, which judge the vignetting with no response in the model; the
    // vignetting is kept, so that fit on every point is the model.
    assert!(refused.camera_response_coefficient_standard_errors[0].is_nan());
    assert!(refused.camera_response_z_values[0].is_nan());
    let mut groups: Vec<usize> = (0..12).map(hashed_group).collect();
    groups.sort_unstable();
    groups.dedup();
    assert!(groups.len() >= 4, "{groups:?}");
    assert_eq!(fits, 2 + 2 + 1 + groups.len());
    assert_eq!(refused.camera_vignetting_reasons, vec![None]);
    assert_eq!(refused.keep_passes, 1);

    // The same twelve images with every point stored through the shoulder:
    // the response passes its half fits and is judged in the same fit on
    // every point and refits as the vignetting. Both are kept, and the model
    // returned is that fit on every point, not run again.
    let rendered = synthetic_tiles_of_brightness(&shouldered, &spec, 2.5);
    let (kept, fits) = run(&rendered, CalibrationTestOptions::default());
    assert_eq!(kept.camera_response_reasons, vec![None]);
    assert_eq!(kept.camera_vignetting_reasons, vec![None]);
    assert_eq!(fits, 2 + 2 + 1 + groups.len());
    assert!(kept.camera_response_z_values[0] > 5.0 * RESPONSE_MIN_Z);
    assert_eq!(kept.keep_passes, 1);

    // The same calibration with the fit on every point and the refits
    // capped at one round, which none of them meets its tolerance in: the
    // response passes its half fits as before and is refused by the
    // jackknife as not converged, its standard error and `z` read all the
    // same. A fit that held a response and did not converge says nothing of
    // the vignetting without it, so the vignetting is judged in a second
    // pass, with no response, whose fits are capped too: it is refused as
    // not converged as well. That second pass is the one pass of the
    // calibration without the term under the same cap, and the two
    // calibrations are the same to the bit: the pair of half fits and the
    // fit on every point with neither term.
    let capped_test = CalibrationTestOptions {
        jackknife_max_rounds: Some(1),
        ..Default::default()
    };
    let (capped, fits) = run(&rendered, capped_test);
    assert_eq!(
        capped.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NotConverged)]
    );
    assert_eq!(
        capped.camera_vignetting_reasons,
        vec![Some(VignettingNotKeptReason::NotConverged)]
    );
    assert!(capped.camera_response_coefficient_standard_errors[0].is_finite());
    assert!(capped.camera_response_z_values[0].is_finite());
    assert_eq!(capped.keep_passes, 2);
    assert_eq!(fits, 2 + 2 + 2 * (1 + groups.len()) + 2 + 1);
    let without = calibrate_from_tiles_with(
        &rendered,
        &spec.image_cameras,
        1,
        &converged(),
        ResponseTerm::Left,
        capped_test,
        &std::sync::atomic::AtomicUsize::new(0),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(without.keep_passes, 1);
    assert_eq!(
        without.camera_vignetting_reasons,
        capped.camera_vignetting_reasons
    );
    assert_eq!(model_and_figures(&capped), model_and_figures(&without));
}

/// [`synthetic_tiles_of_brightness`] of [`one_camera`]'s twelve images with
/// each point cut to its first `texels` texels and every stored value moved
/// by a uniform error of up to `noise` levels: few texels, each noisy, so
/// the texels a trimmed gain keeps change from one round to the next.
fn few_noisy_texels(
    truth: &ColourModel,
    spec: &Synthetic,
    texels: usize,
    noise: f64,
    seed: u64,
) -> Rendered {
    let mut rendered = synthetic_tiles_of_brightness(truth, spec, 2.5);
    let mut state = seed;
    for point in &mut rendered.points {
        point.texels = texels;
        for view in &mut point.views {
            view.rgb.truncate(3 * texels);
            for value in &mut view.rgb {
                let error = noise * (2.0 * super::uniform(&mut state) - 1.0);
                *value = (f64::from(*value) + error).round().clamp(1.0, 254.0) as u8;
            }
        }
    }
    rendered
}

#[test]
fn holding_each_gain_s_trimmed_texels_ends_a_fit_that_otherwise_does_not_settle() {
    // Six texels a point, each up to six levels off: with every gain trimmed
    // afresh each round, a fit of the response changes some value by the
    // tolerance or more in every one of 60 rounds.
    let base = random_model(12, 0.7, 0.1, vec![vignetting(-0.4, -0.1)], 41);
    let truth = with_response(&base, vec![shoulder(-2.5, 255.0)]);
    let spec = one_camera(300, 0.1, 5);
    let rendered = few_noisy_texels(&truth, &spec, 6, 6.0, 104);
    let options = ColourCalibrationOptions {
        max_rounds: 60,
        ..Default::default()
    };
    let run = |hold| {
        calibrate_from_tiles_with(
            &rendered,
            &spec.image_cameras,
            1,
            &options,
            ResponseTerm::Fitted,
            CalibrationTestOptions {
                hold,
                ..Default::default()
            },
            &std::sync::atomic::AtomicUsize::new(0),
            &Progress::none(),
        )
        .unwrap()
    };
    let free = run(TrimHold::Never);
    assert_eq!(
        free.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NotConverged)]
    );
    // Held after six rounds, every fit ends on its tolerance.
    let held = run(TrimHold::AfterFreeRounds);
    assert!(
        !matches!(
            held.camera_response_reasons[0],
            Some(UncalibratedResponseReason::NotConverged)
        ),
        "{:?}",
        held.camera_response_reasons
    );
    assert!(held.converged);
}

#[test]
fn a_fit_that_ends_on_its_cap_is_not_converged_and_keeps_no_response() {
    // A shoulder whose fits converge in a few rounds, fitted in two: the
    // response moves from 0 toward about −1.5 and is still moving by tenths
    // of a stop a round.
    let base = random_model(12, 0.7, 0.1, vec![vignetting(-0.4, -0.1)], 41);
    let truth = with_response(&base, vec![shoulder(-1.5, 255.0)]);
    let spec = one_camera(200, 0.02, 77);
    let rendered = synthetic_tiles_of_brightness(&truth, &spec, 2.5);
    let calibration = calibrate_tiles(&rendered, &spec.image_cameras, 1, &converged());
    assert!(
        !matches!(
            calibration.camera_response_reasons[0],
            Some(UncalibratedResponseReason::NotConverged)
        ),
        "{:?}",
        calibration.camera_response_reasons
    );
    assert!(calibration.converged);
    let options = ColourCalibrationOptions {
        max_rounds: 2,
        ..Default::default()
    };
    let capped = calibrate_tiles(&rendered, &spec.image_cameras, 1, &options);
    assert_eq!(
        capped.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NotConverged)]
    );
    assert!(!capped.model.response()[0].calibrated);
    // The fit on every point, with no response, ends on the cap too.
    assert_eq!(capped.state, ColourCalibrationState::Calibrated);
    assert_eq!(capped.rounds, 2);
    assert!(!capped.converged);
}

#[test]
fn a_camera_of_two_photographs_has_no_standard_error_and_a_model_fit_not_converging_keeps_none() {
    // Twenty-five images of one scene; camera 1 took two of them, so its
    // coefficient is read over two refits, each without one of them, where a
    // standard error needs three. The standard error of its response is
    // infinite, its `z` 0, and it is not determined.
    // A shoulder of 3 stops at 255 puts camera 1 past the half fits'
    // conditions, its pooled leftover in stored levels lower with the
    // response. The last image is seen once, so it is not calibrated, and
    // the model is fitted after the fits that judge the terms.
    let image_cameras: Vec<u32> = (0..25).map(|image| u32::from(image < 2)).collect();
    let base = random_model(25, 0.7, 0.1, vec![vignetting(-0.4, -0.1); 2], 13);
    let truth = with_response(&base, vec![shoulder(-3.0, 255.0); 2]);
    let spec = Synthetic {
        image_sets: vec![(0..24).collect()],
        image_cameras: image_cameras.clone(),
        points: 140,
        views: 6,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        max_radius: 0.9,
        seed: 17,
    };
    let mut rendered = synthetic_tiles_of_brightness(&truth, &spec, 2.5);
    // One view by camera 0 becomes the one view of image 24.
    let view = (rendered.points.iter_mut())
        .flat_map(|point| &mut point.views)
        .find(|view| view.camera == 0)
        .unwrap();
    view.image = 24;
    let run = |term, test| {
        let fits = std::sync::atomic::AtomicUsize::new(0);
        let calibration = calibrate_from_tiles_with(
            &rendered,
            &image_cameras,
            2,
            &converged(),
            term,
            test,
            &fits,
            &Progress::none(),
        )
        .unwrap();
        (calibration, fits.into_inner())
    };
    let (calibration, kept_fits) = run(ResponseTerm::Fitted, CalibrationTestOptions::default());
    assert_eq!(
        calibration.camera_response_coefficient_standard_errors[1],
        f32::INFINITY
    );
    assert_eq!(calibration.camera_response_z_values[1], 0.0);
    let refused_1 = Some(UncalibratedResponseReason::NotDetermined {
        z: 0.0,
        min_z: RESPONSE_MIN_Z,
        coefficient_standard_error: f32::INFINITY,
    });
    assert_eq!(calibration.camera_response_reasons[1], refused_1);
    // Camera 0's twenty-three photographs are in more groups: its standard
    // error is read, and its response is kept.
    assert!(
        calibration.camera_response_coefficient_standard_errors[0].is_finite(),
        "{:?}",
        calibration.camera_response_coefficient_standard_errors
    );
    assert_eq!(calibration.camera_response_reasons[0], None);
    assert!(calibration.model.response()[0].calibrated);
    // Image 24 is not calibrated, so the model is not the fit the terms
    // were judged in, which fits every observed image: it is fitted after
    // it, with the images kept.
    let calibrated: Vec<bool> = (calibration.model.images().iter())
        .map(|record| record.calibrated)
        .collect();
    assert!(!calibrated[24]);
    assert!(calibrated[..24].iter().all(|&c| c), "{calibrated:?}");
    assert!(!calibration.judged_fit_returned);
    // The two pairs of half fits, two passes of a fit on every point and
    // eight refits, the pairs with the terms kept, with every observed
    // image and with the images kept, and the fit on every point.
    assert_eq!(calibration.keep_passes, 2);
    assert_eq!(kept_fits, 2 + 2 + 2 * (1 + 8) + 2 + 2 + 1);

    // Capped at one round, the fit on every point with camera 0's response
    // does not meet its tolerance: camera 0's response is refused as not
    // converged, camera 1 keeps its reason, and the images, the leftover
    // and the model are settled again with no response, five fits more.
    // That is every fit a calibration counts. The vignetting kept is camera
    // 0's, as in the calibration without the term, so the two calibrations
    // are the same to the bit, the fit converged.
    let (capped, capped_fits) = run(
        ResponseTerm::Fitted,
        CalibrationTestOptions {
            final_max_rounds: Some(1),
            ..Default::default()
        },
    );
    assert_eq!(
        capped.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NotConverged), refused_1]
    );
    assert!(capped.model.response().iter().all(|r| !r.calibrated));
    // The `z` the jackknife read stays reported.
    assert_eq!(
        (capped.camera_response_z_values.iter())
            .map(|z| z.to_bits())
            .collect::<Vec<_>>(),
        (calibration.camera_response_z_values.iter())
            .map(|z| z.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(capped_fits, kept_fits + 5);
    assert_eq!(capped_fits, 32);
    // The vignetting it keeps was judged with the response in the model.
    assert!(!capped.model.vignetting()[0].is_zero());
    assert!(!capped.judged_fit_returned);
    let (without, _) = run(ResponseTerm::Left, CalibrationTestOptions::default());
    assert!(capped.converged);
    assert_eq!(
        without.camera_vignetting_reasons,
        capped.camera_vignetting_reasons
    );
    assert_eq!(model_and_figures(&capped), model_and_figures(&without));
}

#[test]
fn highlights_stored_brighter_than_an_increasing_curve_allows_are_not_increasing() {
    // Photographs stored through the sRGB curve, dim enough that few values
    // pass 159, then every value above 128 stretched to 128 + 4 (m − 128):
    // the highlights store more than any strictly increasing response of
    // the form allows. A value of 150 is stored as 216, 1.17 stops more
    // light under the sRGB decode, which is a coefficient of about 2.4,
    // where the largest increasing one is 1.38 at a covered level of 216 and
    // less above it. Each fit of the response ends on the last increasing
    // coefficient.
    let base = random_model(12, 0.7, 0.1, vec![vignetting(-0.4, -0.1)], 41);
    let spec = one_camera(300, 0.02, 21);
    let mut rendered = synthetic_tiles_of_brightness(&base, &spec, 0.75);
    for value in rendered
        .points
        .iter_mut()
        .flat_map(|p| &mut p.views)
        .flat_map(|v| &mut v.rgb)
    {
        if *value > 128 {
            *value = (128.0 + 4.0 * (f64::from(*value) - 128.0)).min(254.0) as u8;
        }
    }
    let calibration = calibrate_tiles(&rendered, &spec.image_cameras, 1, &converged());
    assert_eq!(
        calibration.camera_response_reasons,
        vec![Some(UncalibratedResponseReason::NotIncreasing)]
    );
    assert!(calibration.model.response()[0].is_zero());
}
