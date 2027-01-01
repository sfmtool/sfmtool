// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The `colour_model/` section: its round trip, its hash and its place in
//! the content hash, every rule [`validate_colour_model`] and the metadata
//! parser check, how a file older than version 19 reads and how a file of
//! version 19, which holds no camera response, reads.

use ndarray::{Array1, Array2, Array3};

use super::{decompressed_entries, make_test_data, relabel_version, rewrite_entries};
use crate::colour_model::COLOUR_MODEL_APPLY_V19;
use crate::*;

/// A calibrated model for [`make_test_data`]'s three images and one camera,
/// with a distinct value in every field: images 0 and 2 calibrated, image 2
/// with a standard error that is not known, image 1 not calibrated, and the
/// camera's response calibrated to a covered level between two stored
/// values.
pub(super) fn calibrated_model() -> ColourModelColumns {
    ColourModelColumns {
        image_exposure_offsets: Array1::from_vec(vec![0.375, 0.0, -0.21]),
        image_channel_offsets_rgb: Array2::from_shape_vec(
            (3, 3),
            vec![0.03, -0.01, -0.02, 0.0, 0.0, 0.0, -0.125, 0.25, -0.125],
        )
        .unwrap(),
        image_status: Array1::from_vec(vec![1, 0, 1]),
        image_exposure_offset_standard_errors: Array1::from_vec(vec![0.011, f32::NAN, f32::NAN]),
        image_channel_offset_standard_errors: Array1::from_vec(vec![0.012, f32::NAN, f32::NAN]),
        camera_vignetting_rgb_r2_r4_r6: Array3::from_shape_fn((1, 3, 3), |(_, ch, k)| {
            -0.1 * (ch as f32 + 1.0) + 0.01 * k as f32
        }),
        camera_vignetting_covered_radii: Array1::from_vec(vec![0.83]),
        camera_response_q2: Array1::from_vec(vec![-1.25]),
        camera_response_covered_levels: Array1::from_vec(vec![236.5]),
        camera_response_status: Array1::from_vec(vec![1]),
        calibration: Some(ColourCalibrationRecord {
            image_connected_sets: vec![0, 4, 0],
            point_count: 259,
            observation_count: 1235,
            held_out_leftover_stops_rgb: [0.086, 0.075, 0.113],
            held_out_leftover_levels_rgb: Some([5.52, 5.45, 6.16]),
            held_out_leftover_common_stops: 0.084,
            held_out_leftover_chromatic_stops: 0.048,
            held_out_view_spread_common_stops: Some(0.076),
            held_out_view_spread_chromatic_stops: Some(0.043),
            held_out_record_variance_ratio_common: Some(0.0275),
            held_out_record_variance_ratio_chromatic: Some(0.0125),
            options: StoredColourCalibrationOptions {
                min_observations: 3,
                min_texels: 20,
                trim_share: 0.8,
                max_rounds: 10,
                tolerance_stops: 0.003,
                sampler: ReadingSampler::PerView,
                anisotropic_threshold: Some(0.1),
            },
            colour_test: Some(stored_colour_test()),
            view_direction_term: None,
        }),
    }
}

/// A colour test with a distinct value in every field, for
/// [`calibrated_model`]'s calibration record.
fn stored_colour_test() -> StoredColourTest {
    StoredColourTest {
        resolution: 24,
        noise_floor_variances_levels2: [[1.21, 0.37], [0.29, 0.0], [0.33, 0.051]],
        noise_floors_fitted: true,
        bar: Some(31.7),
        min_region_texels: 7,
        null_source: ColourTestNullSource::NearIdenticalPairs,
        null_pair_count: 4519,
        null_view_count: 4402,
        options: StoredColourTestOptions {
            texel_quantile: 0.9973,
            view_quantile: 0.99,
            min_null_pairs: 100,
            pair_max_angle_deg: 5.0,
            pair_max_scale_ratio: 1.15,
            sampler: ReadingSampler::PerView,
            anisotropic_threshold: Some(1.5),
            view_direction_term: false,
        },
    }
}

/// Write [`make_test_data`] with `model` to `name` under `dir`.
fn written(
    dir: &std::path::Path,
    name: &str,
    model: Option<ColourModelColumns>,
) -> std::path::PathBuf {
    let path = dir.join(name);
    let mut data = make_test_data();
    data.colour_model = model;
    write_sfmr(&path, &mut data).unwrap();
    path
}

/// The decompressed `colour_model/metadata.json` of `path`.
pub(super) fn stored_metadata(path: &std::path::Path) -> serde_json::Value {
    let raw = decompressed_entries(path)
        .into_iter()
        .find(|(name, _)| name == "colour_model/metadata.json.zst")
        .unwrap()
        .1;
    serde_json::from_slice(&raw).unwrap()
}

/// The message `read_sfmr` refuses `path` with.
pub(super) fn read_error(path: &std::path::Path) -> String {
    match read_sfmr(path) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("the reader accepted {}", path.display()),
    }
}

#[test]
fn a_calibrated_model_round_trips_bit_for_bit_and_verifies() {
    let tmp = tempfile::tempdir().unwrap();
    let model = calibrated_model();
    let path = written(tmp.path(), "calibrated.sfmr", Some(model.clone()));
    let loaded = read_sfmr(&path).unwrap();
    let read = loaded.colour_model.unwrap();
    assert_eq!(read, model);
    // Equality treats two NaNs as equal, so the float columns are compared
    // by their bits too.
    let bits = |a: &Array2<f32>| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let bits1 = |a: &Array1<f32>| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits1(&read.image_exposure_offset_standard_errors),
        bits1(&model.image_exposure_offset_standard_errors)
    );
    assert_eq!(
        bits1(&read.image_channel_offset_standard_errors),
        bits1(&model.image_channel_offset_standard_errors)
    );
    assert_eq!(
        bits(&read.image_channel_offsets_rgb),
        bits(&model.image_channel_offsets_rgb)
    );
    let bits1 = |a: &Array1<f32>| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits1(&read.camera_response_q2),
        bits1(&model.camera_response_q2)
    );
    assert_eq!(
        bits1(&read.camera_response_covered_levels),
        bits1(&model.camera_response_covered_levels)
    );
    assert_eq!(read.camera_response_status, Array1::from_vec(vec![1u8]));
    let levels = read
        .calibration
        .as_ref()
        .unwrap()
        .held_out_leftover_levels_rgb;
    assert_eq!(
        levels.map(|l| l.map(f32::to_bits)),
        Some([5.52f32, 5.45, 6.16].map(f32::to_bits))
    );
    // The colour test, its floats by their bits.
    let test = read.calibration.as_ref().unwrap().colour_test.unwrap();
    assert_eq!(test, stored_colour_test());
    assert_eq!(
        test.noise_floor_variances_levels2
            .map(|p| p.map(f32::to_bits)),
        stored_colour_test()
            .noise_floor_variances_levels2
            .map(|p| p.map(f32::to_bits))
    );
    assert_eq!(test.bar.map(f32::to_bits), Some(31.7f32.to_bits()));
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
    assert_eq!(loaded.metadata.version, SFMR_FORMAT_VERSION);

    // The metadata states the calibration, the legend and the flags.
    let meta = stored_metadata(&path);
    assert_eq!(meta["calibration"]["state"], "calibrated");
    assert_eq!(meta["calibration"]["point_count"], 259);
    assert_eq!(
        meta["calibration"]["image_connected_sets"],
        serde_json::json!([0, 4, 0])
    );
    assert_eq!(meta["calibration"]["options"]["sampler"], "per_view");
    assert_eq!(meta["calibration"]["options"]["max_rounds"], 10);
    assert_eq!(
        meta["image_status_names"],
        serde_json::json!(["not_calibrated", "calibrated"])
    );
    assert_eq!(
        meta["applied_to"],
        serde_json::json!({
            "patch_bitmaps": false, "observation_readings": false,
            "visibility_bits": false, "keypoints": false,
        })
    );
    assert_eq!(meta["model"]["decode"], COLOUR_MODEL_DECODE);
    assert_eq!(
        meta["model"]["stages"][2]["definition"],
        COLOUR_MODEL_VIGNETTING
    );
    assert_eq!(meta["model"]["apply"], COLOUR_MODEL_APPLY);
    assert_eq!(meta["model"]["stages"][3]["name"], "response");
    assert_eq!(meta["model"]["stages"][3]["scope"], "camera");
    assert_eq!(
        meta["model"]["stages"][3]["definition"],
        COLOUR_MODEL_RESPONSE
    );
    assert_eq!(meta["model"]["stages"].as_array().unwrap().len(), 4);
    assert_eq!(
        meta["camera_response_status_names"],
        serde_json::json!(["not_calibrated", "calibrated"])
    );
    assert_eq!(meta.as_object().unwrap().len(), 8);
    let stored_levels: Vec<f32> = meta["calibration"]["held_out_leftover_levels_rgb"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(stored_levels, vec![5.52, 5.45, 6.16]);
    assert_eq!(meta["calibration"].as_object().unwrap().len(), 15);
    let stored_test = &meta["calibration"]["colour_test"];
    assert_eq!(stored_test.as_object().unwrap().len(), 9);
    assert_eq!(stored_test["resolution"], 24);
    assert_eq!(stored_test["min_region_texels"], 7);
    assert_eq!(stored_test["null_source"], "near_identical_pairs");
    assert_eq!(stored_test["noise_floors_fitted"], true);
    assert_eq!(stored_test["options"]["texel_quantile"], 0.9973);
    assert_eq!(stored_test["options"]["min_null_pairs"], 100);
    assert_eq!(stored_test["options"]["sampler"], "per_view");
    assert_eq!(stored_test["options"].as_object().unwrap().len(), 8);

    // A test with no bar is stored with `null` in its place, and a
    // calibration record with no test with `null` for the test.
    for test in [
        Some(StoredColourTest {
            bar: None,
            min_region_texels: 24 * 24 + 1,
            null_source: ColourTestNullSource::AllViews,
            null_view_count: 0,
            noise_floors_fitted: false,
            noise_floor_variances_levels2: [[1.0, 0.0]; 3],
            ..stored_colour_test()
        }),
        None,
    ] {
        let mut model = calibrated_model();
        model.calibration.as_mut().unwrap().colour_test = test;
        let path = written(tmp.path(), "test_variant.sfmr", Some(model.clone()));
        let stored = &stored_metadata(&path)["calibration"]["colour_test"];
        match test {
            Some(_) => assert_eq!(stored["bar"], serde_json::Value::Null),
            None => assert_eq!(*stored, serde_json::Value::Null),
        }
        assert_eq!(read_sfmr(&path).unwrap().colour_model, Some(model));
        assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
    }

    // A calibration that did not measure the leftover in stored levels is
    // stored with `null` in its place and reads back as not measured.
    let mut unmeasured = calibrated_model();
    unmeasured
        .calibration
        .as_mut()
        .unwrap()
        .held_out_leftover_levels_rgb = None;
    let null_path = written(tmp.path(), "null.sfmr", Some(unmeasured.clone()));
    assert_eq!(
        stored_metadata(&null_path)["calibration"]["held_out_leftover_levels_rgb"],
        serde_json::Value::Null
    );
    assert_eq!(
        read_sfmr(&null_path).unwrap().colour_model,
        Some(unmeasured)
    );
    assert_eq!(verify_sfmr(&null_path).unwrap(), (true, vec![]));

    // A second write of what was read stores the same hashes.
    let mut again = read_sfmr(&path).unwrap();
    let second = tmp.path().join("again.sfmr");
    write_sfmr(&second, &mut again).unwrap();
    let hash = |p: &std::path::Path| read_sfmr_content_hash(p).unwrap();
    assert_eq!(hash(&second).content_xxh128, hash(&path).content_xxh128);
    assert_eq!(
        hash(&second).colour_model_xxh128,
        hash(&path).colour_model_xxh128
    );
}

#[test]
fn a_value_without_a_model_is_written_with_the_identity_model() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("plain.sfmr");
    let mut data = make_test_data();
    assert!(data.colour_model.is_none());
    write_sfmr(&path, &mut data).unwrap();
    // The value holds after the write what a reader of the file gets.
    let identity = ColourModelColumns::identity(3, 1);
    assert_eq!(data.colour_model.as_ref(), Some(&identity));
    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.colour_model, Some(identity.clone()));
    assert!((identity.image_exposure_offset_standard_errors.iter())
        .chain(&identity.image_channel_offset_standard_errors)
        .all(|e| e.is_nan()));
    assert_eq!(
        stored_metadata(&path)["calibration"],
        serde_json::json!({ "state": "not_calibrated" })
    );
    // An explicit identity model is the same file content, and so is an
    // identity model of other counts, which a value whose images or cameras
    // were replaced after a read holds: it is written for the file's counts.
    for model in [identity.clone(), ColourModelColumns::identity(7, 2)] {
        let explicit = tmp.path().join("explicit.sfmr");
        let mut data = make_test_data();
        data.colour_model = Some(model);
        write_sfmr(&explicit, &mut data).unwrap();
        assert_eq!(data.colour_model.as_ref(), Some(&identity));
        assert_eq!(
            read_sfmr_content_hash(&explicit).unwrap().content_xxh128,
            read_sfmr_content_hash(&path).unwrap().content_xxh128
        );
    }
    assert!(identity.is_identity());
    assert!(!calibrated_model().is_identity());
    // One fitted value, a camera's covered radius, and the model of other
    // counts is refused rather than replaced.
    let mut curve = ColourModelColumns::identity(7, 2);
    curve.camera_vignetting_covered_radii[1] = 0.5;
    assert!(!curve.is_identity());
    let mut data = make_test_data();
    data.colour_model = Some(curve);
    assert!(matches!(
        write_sfmr(&tmp.path().join("refused.sfmr"), &mut data),
        Err(SfmrError::InvalidFormat(m)) if m.contains("has shape [7], not [3]")
    ));
}

#[test]
fn every_colour_model_value_reaches_the_section_and_content_hash() {
    let tmp = tempfile::tempdir().unwrap();
    let base = written(tmp.path(), "base.sfmr", Some(calibrated_model()));
    let base_hash = read_sfmr_content_hash(&base).unwrap();
    type Change = fn(&mut ColourModelColumns);
    let changes: [(&str, Change); 28] = [
        ("exposure", |m| m.image_exposure_offsets[0] = 0.5),
        ("channel offsets", |m| {
            m.image_channel_offsets_rgb[[2, 0]] = -0.25;
            m.image_channel_offsets_rgb[[2, 1]] = 0.375;
        }),
        ("exposure standard error", |m| {
            m.image_exposure_offset_standard_errors[0] = 0.5
        }),
        ("channel standard error", |m| {
            m.image_channel_offset_standard_errors[0] = 0.5
        }),
        ("status", |m| {
            m.image_status[2] = 0;
            m.image_exposure_offsets[2] = 0.0;
            for k in 0..3 {
                m.image_channel_offsets_rgb[[2, k]] = 0.0;
            }
        }),
        ("vignetting", |m| {
            m.camera_vignetting_rgb_r2_r4_r6[[0, 2, 1]] = 0.5
        }),
        ("covered radius", |m| {
            m.camera_vignetting_covered_radii[0] = 0.9
        }),
        ("response coefficient", |m| m.camera_response_q2[0] = -1.5),
        ("covered level", |m| {
            m.camera_response_covered_levels[0] = 230.0
        }),
        ("response status", |m| {
            // A fitted coefficient of 0 against the same coefficient not
            // calibrated is checked below; here the status goes with it.
            m.camera_response_status[0] = 0;
            m.camera_response_q2[0] = 0.0;
        }),
        ("leftover in stored levels", |m| {
            m.calibration.as_mut().unwrap().held_out_leftover_levels_rgb = Some([5.52, 5.5, 6.16])
        }),
        ("leftover in stored levels not measured", |m| {
            m.calibration.as_mut().unwrap().held_out_leftover_levels_rgb = None
        }),
        ("common view spread", |m| {
            m.calibration
                .as_mut()
                .unwrap()
                .held_out_view_spread_common_stops = Some(0.077)
        }),
        ("chromatic view spread", |m| {
            m.calibration
                .as_mut()
                .unwrap()
                .held_out_view_spread_chromatic_stops = Some(0.044)
        }),
        ("common view spread not measured", |m| {
            m.calibration
                .as_mut()
                .unwrap()
                .held_out_view_spread_common_stops = None
        }),
        ("record variance ratio", |m| {
            m.calibration
                .as_mut()
                .unwrap()
                .held_out_record_variance_ratio_common = Some(0.028)
        }),
        ("chromatic record variance ratio", |m| {
            m.calibration
                .as_mut()
                .unwrap()
                .held_out_record_variance_ratio_chromatic = Some(0.013)
        }),
        ("record variance ratio not measured", |m| {
            m.calibration
                .as_mut()
                .unwrap()
                .held_out_record_variance_ratio_common = None
        }),
        ("connected sets", |m| {
            m.calibration.as_mut().unwrap().image_connected_sets[2] = 1
        }),
        ("point count", |m| {
            m.calibration.as_mut().unwrap().point_count = 260
        }),
        ("observation count", |m| {
            m.calibration.as_mut().unwrap().observation_count = 1236
        }),
        ("leftover", |m| {
            m.calibration.as_mut().unwrap().held_out_leftover_stops_rgb[1] = 0.076
        }),
        ("common leftover", |m| {
            m.calibration
                .as_mut()
                .unwrap()
                .held_out_leftover_common_stops = 0.085
        }),
        ("chromatic leftover", |m| {
            m.calibration
                .as_mut()
                .unwrap()
                .held_out_leftover_chromatic_stops = 0.049
        }),
        ("min_observations", |m| {
            m.calibration.as_mut().unwrap().options.min_observations = 4
        }),
        ("trim_share", |m| {
            m.calibration.as_mut().unwrap().options.trim_share = 0.75
        }),
        ("sampler", |m| {
            let options = &mut m.calibration.as_mut().unwrap().options;
            options.sampler = ReadingSampler::Bilinear;
            options.anisotropic_threshold = None;
        }),
        ("tolerance", |m| {
            m.calibration.as_mut().unwrap().options.tolerance_stops = 0.004
        }),
    ];
    for (what, change) in changes {
        let mut model = calibrated_model();
        change(&mut model);
        let path = written(tmp.path(), "changed.sfmr", Some(model));
        let hash = read_sfmr_content_hash(&path).unwrap();
        assert_ne!(
            hash.colour_model_xxh128, base_hash.colour_model_xxh128,
            "{what} must change colour_model_xxh128"
        );
        assert_ne!(
            hash.content_xxh128, base_hash.content_xxh128,
            "{what} must change content_xxh128"
        );
        // Nothing else is hashed differently.
        assert_eq!(hash.images_xxh128, base_hash.images_xxh128, "{what}");
        assert_eq!(hash.cameras_xxh128, base_hash.cameras_xxh128, "{what}");
        assert_eq!(hash.metadata_xxh128, base_hash.metadata_xxh128, "{what}");
    }

    // The status alone: a coefficient of 0 that was fitted and one that was
    // not are different files.
    let mut fitted_zero = calibrated_model();
    fitted_zero.camera_response_q2[0] = 0.0;
    let mut unfitted_zero = fitted_zero.clone();
    unfitted_zero.camera_response_status[0] = 0;
    let fitted = written(tmp.path(), "fitted_zero.sfmr", Some(fitted_zero));
    let fitted_hash = read_sfmr_content_hash(&fitted).unwrap();
    let unfitted = written(tmp.path(), "unfitted_zero.sfmr", Some(unfitted_zero));
    let unfitted_hash = read_sfmr_content_hash(&unfitted).unwrap();
    assert_ne!(
        fitted_hash.colour_model_xxh128,
        unfitted_hash.colour_model_xxh128
    );
    assert_ne!(fitted_hash.content_xxh128, unfitted_hash.content_xxh128);
}

#[test]
fn a_corrupted_colour_model_entry_fails_its_section_hash() {
    let tmp = tempfile::tempdir().unwrap();
    let good = written(tmp.path(), "good.sfmr", Some(calibrated_model()));
    let bad = tmp.path().join("bad.sfmr");
    // One exposure offset changed in place, to another valid value.
    rewrite_entries(&good, &bad, |name, raw| {
        (name == "colour_model/image_exposure_offsets.3.float32.zst").then(|| {
            let mut raw = raw.to_vec();
            raw[..4].copy_from_slice(&0.5f32.to_le_bytes());
            raw
        })
    });
    let (ok, errors) = verify_sfmr(&bad).unwrap();
    assert!(!ok);
    assert!(
        errors
            .iter()
            .any(|e| e.starts_with("Colour model hash mismatch")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.starts_with("Overall content hash mismatch")),
        "{errors:?}"
    );
}

#[test]
fn the_writer_refuses_a_model_the_format_does_not_allow() {
    type Change = fn(&mut ColourModelColumns);
    let cases: [(&str, Change, &str); 41] = [
        (
            "exposure shape",
            |m| m.image_exposure_offsets = Array1::zeros(4),
            "colour_model/image_exposure_offsets has shape [4], not [3] for 3 images and 1 cameras",
        ),
        (
            "channel shape",
            |m| m.image_channel_offsets_rgb = Array2::zeros((3, 2)),
            "colour_model/image_channel_offsets_rgb has shape [3, 2], not [3, 3]",
        ),
        (
            "status shape",
            |m| m.image_status = Array1::zeros(2),
            "colour_model/image_status has shape [2], not [3]",
        ),
        (
            "exposure errors shape",
            |m| m.image_exposure_offset_standard_errors = Array1::zeros(2),
            "colour_model/image_exposure_offset_standard_errors has shape [2], not [3]",
        ),
        (
            "channel errors shape",
            |m| m.image_channel_offset_standard_errors = Array1::zeros(4),
            "colour_model/image_channel_offset_standard_errors has shape [4], not [3]",
        ),
        (
            "vignetting shape",
            |m| m.camera_vignetting_rgb_r2_r4_r6 = Array3::zeros((2, 3, 3)),
            "colour_model/camera_vignetting_rgb_r2_r4_r6 has shape [2, 3, 3], not [1, 3, 3]",
        ),
        (
            "radii shape",
            |m| m.camera_vignetting_covered_radii = Array1::zeros(0),
            "colour_model/camera_vignetting_covered_radii has shape [0], not [1]",
        ),
        (
            "response coefficient shape",
            |m| m.camera_response_q2 = Array1::zeros(2),
            "colour_model/camera_response_q2 has shape [2], not [1]",
        ),
        (
            "covered level shape",
            |m| m.camera_response_covered_levels = Array1::zeros(0),
            "colour_model/camera_response_covered_levels has shape [0], not [1]",
        ),
        (
            "response status shape",
            |m| m.camera_response_status = Array1::zeros(3),
            "colour_model/camera_response_status has shape [3], not [1]",
        ),
        (
            "exposure not finite",
            |m| m.image_exposure_offsets[0] = f32::INFINITY,
            "colour_model/image_exposure_offsets row 0 is not finite: inf",
        ),
        (
            "channel offset not finite",
            |m| m.image_channel_offsets_rgb[[2, 1]] = f32::NAN,
            "colour_model/image_channel_offsets_rgb row 2 is not finite",
        ),
        (
            "channel offsets not summing to zero",
            |m| m.image_channel_offsets_rgb[[0, 0]] = 0.031,
            "colour_model/image_channel_offsets_rgb row 0 sums to",
        ),
        (
            "status code",
            |m| m.image_status[0] = 2,
            "colour_model/image_status row 0 is 2, past the 2 names its legend gives",
        ),
        (
            "a record on an image that is not calibrated",
            |m| m.image_exposure_offsets[1] = 0.25,
            "image 1 is not calibrated and its record is exposure offset 0.25",
        ),
        (
            "a standard error on an image that is not calibrated",
            |m| m.image_channel_offset_standard_errors[1] = 0.01,
            "image 1 is not calibrated and its standard errors are [NaN, 0.01] (exposure \
             offset, channel offsets)",
        ),
        (
            "a standard error known for the exposure offset only",
            |m| m.image_channel_offset_standard_errors[0] = f32::NAN,
            "image 0's standard errors are [0.011, NaN] (exposure offset, channel offsets)",
        ),
        (
            "a negative standard error",
            |m| m.image_exposure_offset_standard_errors[0] = -0.01,
            "image 0's standard errors are [-0.01, 0.012] (exposure offset, channel offsets)",
        ),
        (
            "vignetting not finite",
            |m| m.camera_vignetting_rgb_r2_r4_r6[[0, 1, 2]] = f32::NAN,
            "colour_model/camera_vignetting_rgb_r2_r4_r6 camera 0 is not finite",
        ),
        (
            "a negative covered radius",
            |m| m.camera_vignetting_covered_radii[0] = -0.5,
            "colour_model/camera_vignetting_covered_radii row 0 is -0.5",
        ),
        (
            "a response coefficient that is not finite",
            |m| m.camera_response_q2[0] = f32::NEG_INFINITY,
            "colour_model/camera_response_q2 row 0 is not finite: -inf",
        ),
        (
            "a covered level above 255",
            |m| m.camera_response_covered_levels[0] = 255.5,
            "colour_model/camera_response_covered_levels row 0 is 255.5; a covered level is \
             finite and from 0 to 255",
        ),
        (
            "a negative covered level",
            |m| m.camera_response_covered_levels[0] = -1.0,
            "colour_model/camera_response_covered_levels row 0 is -1;",
        ),
        (
            "a covered level that is not finite",
            |m| m.camera_response_covered_levels[0] = f32::NAN,
            "colour_model/camera_response_covered_levels row 0 is NaN;",
        ),
        (
            "a response status past the legend",
            |m| m.camera_response_status[0] = 2,
            "colour_model/camera_response_status row 0 is 2, past the 2 names its legend gives",
        ),
        (
            "a coefficient on a response that is not calibrated",
            |m| m.camera_response_status[0] = 0,
            "camera 0's response is not calibrated and its coefficient is -1.25; a response \
             that is not calibrated has a coefficient of 0",
        ),
        (
            "a response that is not increasing",
            |m| m.camera_response_q2[0] = 2.0,
            "camera 0's response, coefficient 2 to the covered level 236.5, is not strictly \
             increasing",
        ),
        (
            "a negative leftover in stored levels",
            |m| {
                m.calibration.as_mut().unwrap().held_out_leftover_levels_rgb =
                    Some([5.52, -0.5, 6.16])
            },
            "calibration.held_out_leftover_levels_rgb[1] is -0.5; a held-out leftover is a \
             finite number of stored levels",
        ),
        (
            "a leftover in stored levels that is not finite",
            |m| {
                m.calibration.as_mut().unwrap().held_out_leftover_levels_rgb =
                    Some([5.52, 5.45, f32::INFINITY])
            },
            "calibration.held_out_leftover_levels_rgb[2] is inf",
        ),
        (
            "a leftover in stored levels that is NaN",
            |m| {
                m.calibration.as_mut().unwrap().held_out_leftover_levels_rgb =
                    Some([f32::NAN, 5.45, 6.16])
            },
            "calibration.held_out_leftover_levels_rgb[0] is NaN",
        ),
        (
            "a negative view spread",
            |m| {
                m.calibration
                    .as_mut()
                    .unwrap()
                    .held_out_view_spread_common_stops = Some(-0.5)
            },
            "calibration.held_out_view_spread_common_stops is -0.5; it is a finite number",
        ),
        (
            "a view spread that is NaN",
            |m| {
                m.calibration
                    .as_mut()
                    .unwrap()
                    .held_out_view_spread_chromatic_stops = Some(f32::NAN)
            },
            "calibration.held_out_view_spread_chromatic_stops is NaN",
        ),
        (
            "a negative record variance ratio",
            |m| {
                m.calibration
                    .as_mut()
                    .unwrap()
                    .held_out_record_variance_ratio_common = Some(-0.5)
            },
            "calibration.held_out_record_variance_ratio_common is -0.5; it is a finite number",
        ),
        (
            "a record variance ratio that is NaN",
            |m| {
                m.calibration
                    .as_mut()
                    .unwrap()
                    .held_out_record_variance_ratio_common = Some(f32::NAN)
            },
            "calibration.held_out_record_variance_ratio_common is NaN",
        ),
        (
            "a chromatic record variance ratio that is negative",
            |m| {
                m.calibration
                    .as_mut()
                    .unwrap()
                    .held_out_record_variance_ratio_chromatic = Some(-0.5)
            },
            "calibration.held_out_record_variance_ratio_chromatic is -0.5",
        ),
        (
            "no calibration with calibrated images",
            |m| m.calibration = None,
            "calibration.state is \"not_calibrated\", but 2 images are calibrated",
        ),
        (
            "connected sets of another length",
            |m| m.calibration.as_mut().unwrap().image_connected_sets = vec![0, 0],
            "calibration.image_connected_sets has 2 entries, not one for each of the 3 images",
        ),
        (
            "a leftover that is not finite",
            |m| m.calibration.as_mut().unwrap().held_out_leftover_stops_rgb[2] = f32::NAN,
            "calibration.held_out_leftover_stops_rgb[2] is NaN",
        ),
        (
            "a negative common leftover",
            |m| {
                m.calibration
                    .as_mut()
                    .unwrap()
                    .held_out_leftover_common_stops = -1.0
            },
            "calibration.held_out_leftover_common_stops is -1",
        ),
        (
            "an option out of range",
            |m| m.calibration.as_mut().unwrap().options.trim_share = 1.5,
            "calibration.options.trim_share is 1.5",
        ),
        (
            "a threshold with a fixed sampler",
            |m| m.calibration.as_mut().unwrap().options.sampler = ReadingSampler::Anisotropic,
            "calibration.options.anisotropic_threshold is 0.1 with the sampler Anisotropic",
        ),
    ];
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("refused.sfmr");
    for (what, change, expected) in cases {
        let mut data = make_test_data();
        let mut model = calibrated_model();
        change(&mut model);
        data.colour_model = Some(model);
        match write_sfmr(&path, &mut data) {
            Err(SfmrError::InvalidFormat(message)) => {
                assert!(message.contains(expected), "{what}: {message}")
            }
            other => panic!("{what}: expected InvalidFormat, got {other:?}"),
        }
        assert!(!path.exists(), "{what}: a refused write left a file");
    }

    // A calibration record with no calibrated image, and the other options.
    let mut model = ColourModelColumns::identity(3, 1);
    model.calibration = calibrated_model().calibration;
    let message = validate_colour_model(&model, 3, 1).unwrap_err();
    assert!(
        message.contains("state is \"calibrated\", but no image is calibrated"),
        "{message}"
    );
    type OptionChange = fn(&mut StoredColourCalibrationOptions);
    let options: [(OptionChange, &str); 5] = [
        (|o| o.min_observations = 1, "min_observations is 1"),
        (|o| o.min_texels = 0, "min_texels is 0"),
        (|o| o.max_rounds = 0, "max_rounds is 0"),
        (|o| o.tolerance_stops = f32::NAN, "tolerance_stops is NaN"),
        (
            |o| o.anisotropic_threshold = None,
            "anisotropic_threshold is None; with the sampler \"per_view\"",
        ),
    ];
    for (change, expected) in options {
        let mut model = calibrated_model();
        change(&mut model.calibration.as_mut().unwrap().options);
        let message = validate_colour_model(&model, 3, 1).unwrap_err();
        assert!(message.contains(expected), "{message}");
    }
    assert_eq!(validate_colour_model(&calibrated_model(), 3, 1), Ok(()));

    // The edges of the response rules are allowed: a covered level of 0 and
    // of 255, a fitted coefficient of 0, and a positive coefficient small
    // enough to keep the curve increasing.
    type ResponseEdit = fn(&mut ColourModelColumns);
    let allowed: [ResponseEdit; 4] = [
        |m| m.camera_response_covered_levels[0] = 0.0,
        |m| m.camera_response_covered_levels[0] = 255.0,
        |m| m.camera_response_q2[0] = 0.0,
        |m| m.camera_response_q2[0] = 0.5,
    ];
    for edit in allowed {
        let mut model = calibrated_model();
        edit(&mut model);
        assert_eq!(validate_colour_model(&model, 3, 1), Ok(()));
    }
}

#[test]
fn a_response_is_increasing_exactly_below_the_bound_of_its_slope_at_the_covered_level() {
    use std::f64::consts::LN_2;
    // The light of a stored value as a real number, in `f64`, apart from
    // the code under test.
    let light = |b: f64, cover: f64, m: f64| {
        let decode = ((m / 255.0 + 0.055) / 1.055).powf(2.4);
        let q = (m.min(cover) - 128.0).max(0.0) / 127.0;
        decode * (-b * q * q).exp2()
    };
    // The coefficient at which the curve's slope at the covered level is 0.
    let bound = |cover: f64| {
        127.0_f64.powi(2) * 2.4 / (2.0 * (cover - 128.0) * (cover + 0.055 * 255.0) * LN_2)
    };
    assert!((bound(255.0) - 0.8173).abs() < 1e-4, "{}", bound(255.0));
    for cover in [255.0, 236.5, 180.0] {
        let (under, over) = (
            (bound(cover) * 0.9999) as f32,
            (bound(cover) * 1.001) as f32,
        );
        assert!(
            colour_response_is_increasing(under, cover as f32),
            "{cover}"
        );
        assert!(
            !colour_response_is_increasing(over, cover as f32),
            "{cover}"
        );
        // Just over the bound the curve falls just below the covered level.
        let (over, under64) = (f64::from(over), f64::from(under));
        assert!(light(over, cover, cover - 0.05) > light(over, cover, cover));
        assert!(light(under64, cover, cover - 0.05) < light(under64, cover, cover));
        // Just under it the `f32` light of every whole stored value, and of
        // the covered level, rises from each to the next: the table an
        // inverse is read from is increasing too.
        let mut levels: Vec<f32> = (0..=255).map(|m| m as f32).collect();
        levels.push(cover as f32);
        levels.sort_by(f32::total_cmp);
        levels.dedup();
        let lights: Vec<f32> = (levels.iter())
            .map(|&m| colour_response_light(under, cover as f32, m))
            .collect();
        assert!(lights.windows(2).all(|w| w[1] > w[0]), "{cover}");
    }
    // At a covered level of 255, a coefficient just over the bound rises
    // from 254 to 255, so a check of the whole stored values alone passes
    // it, though the curve dips between them.
    let over = (bound(255.0) * 1.001) as f32;
    assert!(colour_response_light(over, 255.0, 254.0) < colour_response_light(over, 255.0, 255.0));
    // Below the bound at 180, a coefficient past the one at 255.
    assert!(colour_response_is_increasing(2.5, 180.0));
    assert!(!colour_response_is_increasing(2.5, 255.0));
    // A coefficient of 0 or below passes while the light stays finite, and
    // any finite one passes where the covered level leaves the curve no
    // range.
    assert!(colour_response_is_increasing(-20.0, 255.0));
    assert!(!colour_response_is_increasing(-200.0, 255.0));
    assert!(colour_response_is_increasing(50.0, 128.0));
    for (coefficient, cover) in [(f32::NAN, 200.0), (f32::INFINITY, 200.0), (0.1, f32::NAN)] {
        assert!(!colour_response_is_increasing(coefficient, cover));
    }
}

/// Copy `src` to `dst` with `colour_model/metadata.json` edited by `edit`.
pub(super) fn with_metadata_edit(
    src: &std::path::Path,
    dst: &std::path::Path,
    edit: impl Fn(&mut serde_json::Value),
) {
    rewrite_entries(src, dst, |name, raw| {
        (name == "colour_model/metadata.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            edit(&mut json);
            serde_json::to_vec(&json).unwrap()
        })
    });
}

#[test]
fn the_reader_and_verifier_refuse_metadata_the_format_does_not_state() {
    let tmp = tempfile::tempdir().unwrap();
    let good = written(tmp.path(), "good.sfmr", Some(calibrated_model()));
    type Edit = fn(&mut serde_json::Value);
    let cases: [(Edit, &str); 30] = [
        (
            |m| m["extra"] = 1.into(),
            "colour_model/metadata.json has the key extra, which the format does not define",
        ),
        (
            |m| {
                m.as_object_mut().unwrap().remove("applied_to");
            },
            "colour_model/metadata.json has no applied_to",
        ),
        (
            |m| m["image_count"] = 4.into(),
            "colour_model/metadata.json's image_count is 4, and the file's top-level metadata \
             gives 3",
        ),
        (
            |m| m["camera_count"] = 2.into(),
            "colour_model/metadata.json's camera_count is 2",
        ),
        (
            |m| m["model"]["decode"] = "L = S".into(),
            "model.decode is \"L = S\", and the format states",
        ),
        (
            |m| m["model"]["stages"][2]["name"] = "falloff".into(),
            "model.stages[2].name is \"falloff\", and the format states \"vignetting\"",
        ),
        (
            |m| m["model"]["response"] = "gamma".into(),
            "model has the key response, which the format does not define",
        ),
        (
            |m| {
                m["model"]["stages"].as_array_mut().unwrap().pop();
            },
            "colour_model/metadata.json's model is not the model format version 23 defines",
        ),
        (
            |m| m["model"]["stages"][3]["definition"] = "log2_response = b*q^3".into(),
            "model.stages[3].definition is \"log2_response = b*q^3\"",
        ),
        (
            |m| m["model"]["apply"] = COLOUR_MODEL_APPLY_V19.into(),
            "model.apply is",
        ),
        (
            |m| {
                m.as_object_mut()
                    .unwrap()
                    .remove("camera_response_status_names");
            },
            "colour_model/metadata.json has no camera_response_status_names",
        ),
        (
            |m| m["camera_response_status_names"] = serde_json::json!(["not_calibrated", "fitted"]),
            "camera_response_status_names[1] is \"fitted\", not one of [\"not_calibrated\", \
             \"calibrated\"]",
        ),
        (
            |m| {
                m["camera_response_status_names"] =
                    serde_json::json!(["not_calibrated", "not_calibrated"])
            },
            "camera_response_status_names[1] repeats \"not_calibrated\"",
        ),
        (
            |m| m["camera_response_status_names"] = serde_json::json!([]),
            "camera_response_status_names is empty, so it names no status at all",
        ),
        (
            |m| m["camera_response_status_names"] = "calibrated".into(),
            "camera_response_status_names is \"calibrated\", not a list of names",
        ),
        (
            |m| m["calibration"]["held_out_leftover_levels_rgb"] = serde_json::json!([5.5, 5.4]),
            "calibration.held_out_leftover_levels_rgb is [5.5,5.4], not three numbers, or null \
             where the leftover was not measured",
        ),
        (
            |m| m["calibration"]["held_out_leftover_levels_rgb"] = "5.5".into(),
            "calibration.held_out_leftover_levels_rgb is \"5.5\", not three numbers",
        ),
        (
            |m| {
                m["calibration"]
                    .as_object_mut()
                    .unwrap()
                    .remove("held_out_leftover_levels_rgb");
            },
            "calibration has no held_out_leftover_levels_rgb",
        ),
        (
            |m| m["calibration"]["held_out_view_spread_common_stops"] = "0.1".into(),
            "calibration.held_out_view_spread_common_stops is \"0.1\", not a number, or null \
             where it was not measured",
        ),
        (
            |m| {
                m["calibration"]
                    .as_object_mut()
                    .unwrap()
                    .remove("held_out_view_spread_common_stops");
            },
            "calibration has no held_out_view_spread_common_stops; calibrate the \
             reconstruction again from a copy without the colour model",
        ),
        (
            |m| {
                m["calibration"]
                    .as_object_mut()
                    .unwrap()
                    .remove("held_out_view_spread_chromatic_stops");
            },
            "calibration has no held_out_view_spread_chromatic_stops; calibrate the \
             reconstruction again from a copy without the colour model",
        ),
        (
            |m| m["calibration"]["held_out_record_variance_ratio_common"] = "0.1".into(),
            "calibration.held_out_record_variance_ratio_common is \"0.1\", not a number, or null \
             where it was not measured",
        ),
        // As a development build wrote it, with one key for the two ratios.
        (
            |m| {
                let calibration = m["calibration"].as_object_mut().unwrap();
                calibration.remove("held_out_record_variance_ratio_common");
                calibration.remove("held_out_record_variance_ratio_chromatic");
                calibration.insert("held_out_record_variance_ratio".into(), 0.02.into());
            },
            "calibration has no held_out_record_variance_ratio_common; calibrate the reconstruction \
             again from a copy without the colour model",
        ),
        (
            |m| m["applied_to"]["visibility_bits"] = true.into(),
            "applied_to is {",
        ),
        (
            |m| m["image_status_names"] = serde_json::json!(["not_calibrated", "by_hand"]),
            "image_status_names[1] is \"by_hand\", not one of [\"not_calibrated\", \
             \"calibrated\"]",
        ),
        (
            |m| m["image_status_names"] = serde_json::json!(["calibrated", "calibrated"]),
            "image_status_names[1] repeats \"calibrated\"",
        ),
        (
            |m| m["calibration"]["state"] = "by_hand".into(),
            "calibration.state is \"by_hand\"",
        ),
        (
            |m| m["calibration"]["rounds"] = 3.into(),
            "calibration has the key rounds, which the format does not define",
        ),
        (
            |m| {
                m["calibration"]["options"]
                    .as_object_mut()
                    .unwrap()
                    .remove("min_texels");
            },
            "calibration.options has no min_texels",
        ),
        (
            |m| m["calibration"] = serde_json::json!({ "state": "not_calibrated" }),
            "state is \"not_calibrated\", but 2 images are calibrated",
        ),
    ];
    for (edit, expected) in cases {
        let bad = tmp.path().join("bad.sfmr");
        with_metadata_edit(&good, &bad, edit);
        let message = read_error(&bad);
        assert!(message.contains(expected), "{message}");
        let (ok, errors) = verify_sfmr(&bad).unwrap();
        assert!(!ok);
        assert!(errors.iter().any(|e| e.contains(expected)), "{errors:?}");
    }

    // A legend in another order is read through: the codes are resolved
    // onto the canonical numbering.
    let swapped = tmp.path().join("swapped.sfmr");
    rewrite_entries(&good, &swapped, |name, raw| match name {
        "colour_model/metadata.json.zst" => {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["image_status_names"] = serde_json::json!(["calibrated", "not_calibrated"]);
            Some(serde_json::to_vec(&json).unwrap())
        }
        "colour_model/image_status.3.uint8.zst" => Some(raw.iter().map(|&c| 1 - c).collect()),
        _ => None,
    });
    assert_eq!(
        read_sfmr(&swapped).unwrap().colour_model,
        Some(calibrated_model())
    );
    // So is a response legend in another order, and a legend of one name.
    let swapped = tmp.path().join("swapped_response.sfmr");
    rewrite_entries(&good, &swapped, |name, raw| match name {
        "colour_model/metadata.json.zst" => {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["camera_response_status_names"] =
                serde_json::json!(["calibrated", "not_calibrated"]);
            Some(serde_json::to_vec(&json).unwrap())
        }
        "colour_model/camera_response_status.1.uint8.zst" => {
            Some(raw.iter().map(|&c| 1 - c).collect())
        }
        _ => None,
    });
    assert_eq!(
        read_sfmr(&swapped).unwrap().colour_model,
        Some(calibrated_model())
    );
    assert!(verify_sfmr(&swapped)
        .unwrap()
        .1
        .iter()
        .all(|e| !e.contains("camera_response_status")));
    let single = tmp.path().join("single_response.sfmr");
    rewrite_entries(&good, &single, |name, raw| match name {
        "colour_model/metadata.json.zst" => {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["camera_response_status_names"] = serde_json::json!(["calibrated"]);
            Some(serde_json::to_vec(&json).unwrap())
        }
        "colour_model/camera_response_status.1.uint8.zst" => Some(vec![0]),
        _ => None,
    });
    assert_eq!(
        read_sfmr(&single).unwrap().colour_model,
        Some(calibrated_model())
    );
    // A stored code past the legend is refused.
    let past = tmp.path().join("past.sfmr");
    rewrite_entries(&good, &past, |name, _| {
        (name == "colour_model/image_status.3.uint8.zst").then(|| vec![1, 0, 2])
    });
    assert!(read_error(&past)
        .contains("colour_model/image_status row 2 is 2, past the 2 names its legend gives"));
    let past = tmp.path().join("past_response.sfmr");
    rewrite_entries(&good, &past, |name, _| {
        (name == "colour_model/camera_response_status.1.uint8.zst").then(|| vec![2])
    });
    let expected =
        "colour_model/camera_response_status row 0 is 2, past the 2 names its legend gives";
    assert!(
        read_error(&past).contains(expected),
        "{}",
        read_error(&past)
    );
    let (ok, errors) = verify_sfmr(&past).unwrap();
    assert!(
        !ok && errors.iter().any(|e| e.contains(expected)),
        "{errors:?}"
    );
}

#[test]
fn a_version_18_file_reads_as_the_identity_model_and_saves_as_the_current_version() {
    let tmp = tempfile::tempdir().unwrap();
    let current = written(tmp.path(), "current.sfmr", None);
    for version in [16u32, 17, 18] {
        // The layout a writer of `version` wrote for this value: no
        // `colour_model/` section and no `colour_model_xxh128`.
        let old = tmp.path().join(format!("v{version}.sfmr"));
        if version < PATCH_SURFACE_FORMAT_VERSION {
            super::rewrite_as_version_before_patch_surface(&current, &old, version);
        } else {
            let mut entries = super::without_colour_model(decompressed_entries(&current));
            for (name, raw) in &mut entries {
                if name == "metadata.json.zst" {
                    let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                    json["version"] = version.into();
                    *raw = serde_json::to_vec(&json).unwrap();
                }
            }
            super::write_restamped(&entries, &old);
        }
        assert!(decompressed_entries(&old)
            .iter()
            .all(|(name, _)| !name.starts_with("colour_model/")));
        assert_eq!(
            verify_sfmr(&old).unwrap(),
            (true, vec![]),
            "version {version}"
        );
        assert!(read_sfmr_content_hash(&old)
            .unwrap()
            .colour_model_xxh128
            .is_none());

        let mut loaded = read_sfmr(&old).unwrap();
        assert_eq!(loaded.metadata.version, version);
        assert_eq!(
            loaded.colour_model,
            Some(ColourModelColumns::identity(3, 1)),
            "version {version}"
        );
        let saved = tmp.path().join(format!("from_v{version}.sfmr"));
        write_sfmr(&saved, &mut loaded).unwrap();
        assert_eq!(
            read_sfmr_metadata(&saved).unwrap().version,
            SFMR_FORMAT_VERSION
        );
        assert_eq!(
            stored_metadata(&saved)["calibration"],
            serde_json::json!({ "state": "not_calibrated" })
        );
        assert!(read_sfmr_content_hash(&saved)
            .unwrap()
            .colour_model_xxh128
            .is_some());
        assert_eq!(verify_sfmr(&saved).unwrap(), (true, vec![]));
    }
}

/// `raw` JSON with `f` applied.
fn edit_json(raw: &[u8], f: &dyn Fn(&mut serde_json::Value)) -> Vec<u8> {
    let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
    f(&mut json);
    serde_json::to_vec(&json).unwrap()
}

/// The keys of a calibration, `null` where not measured, that version 21
/// added beside `colour_test`.
const NOT_MEASURED_BEFORE_21: [&str; 4] = [
    "held_out_view_spread_common_stops",
    "held_out_view_spread_chromatic_stops",
    "held_out_record_variance_ratio_common",
    "held_out_record_variance_ratio_chromatic",
];

/// `entries` of a file of the current version, edited into what a writer of
/// version 20 wrote for the same model: `metadata.json` at version 20, and
/// the calibration of `colour_model/metadata.json`, where it has one,
/// without `colour_test`, `view_direction_term` and the keys of
/// [`NOT_MEASURED_BEFORE_21`], and no view-direction entries or legend.
pub(super) fn as_version_20(entries: Vec<(String, Vec<u8>)>) -> Vec<(String, Vec<u8>)> {
    super::without_patch_parents(entries)
        .into_iter()
        .filter(|(name, _)| !name.starts_with("colour_model/point_view_direction_"))
        .map(|(name, raw)| {
            let raw = match name.as_str() {
                "metadata.json.zst" => edit_json(&raw, &|m| m["version"] = 20.into()),
                "colour_model/metadata.json.zst" => edit_json(&raw, &|m| {
                    let legend = "point_view_direction_status_names";
                    assert!(m.as_object_mut().unwrap().remove(legend).is_some());
                    let calibration = m["calibration"].as_object_mut();
                    if let Some(calibration) =
                        calibration.filter(|c| c["state"] != "not_calibrated")
                    {
                        assert!(calibration.remove("colour_test").is_some());
                        assert!(calibration.remove("view_direction_term").is_some());
                        for key in NOT_MEASURED_BEFORE_21 {
                            assert!(calibration.remove(key).is_some());
                        }
                    }
                }),
                _ => raw,
            };
            (name, raw)
        })
        .collect()
}

/// `entries` of a file of the current version, edited into what a writer of
/// version 19 wrote for the same records: [`as_version_20`], then no
/// response entries, `metadata.json` at version 19, and
/// `colour_model/metadata.json` with the version 19 `model` text, without
/// the `camera_response_status_names` legend and without the calibration's
/// `held_out_leftover_levels_rgb`.
pub(super) fn as_version_19(entries: Vec<(String, Vec<u8>)>) -> Vec<(String, Vec<u8>)> {
    let edit = edit_json;
    as_version_20(entries)
        .into_iter()
        .filter(|(name, _)| !name.starts_with("colour_model/camera_response_"))
        .map(|(name, raw)| {
            let raw = match name.as_str() {
                "metadata.json.zst" => edit(&raw, &|m| m["version"] = 19.into()),
                "colour_model/metadata.json.zst" => edit(&raw, &|m| {
                    let object = m.as_object_mut().unwrap();
                    assert!(object.remove("camera_response_status_names").is_some());
                    object.insert(
                        "model".into(),
                        crate::colour_model::colour_model_definition(19),
                    );
                    if let Some(calibration) = object["calibration"].as_object_mut() {
                        calibration.remove("held_out_leftover_levels_rgb");
                    }
                }),
                _ => raw,
            };
            (name, raw)
        })
        .collect()
}

#[test]
fn a_version_19_file_reads_with_the_identity_response_and_saves_as_the_current_version() {
    let tmp = tempfile::tempdir().unwrap();
    let current = written(tmp.path(), "current.sfmr", Some(calibrated_model()));
    let v19 = tmp.path().join("v19.sfmr");
    let v19_entries = as_version_19(decompressed_entries(&current));
    super::write_restamped(&v19_entries, &v19);
    assert_eq!(
        v19_entries
            .iter()
            .filter(|(name, _)| name.starts_with("colour_model/"))
            .count(),
        8
    );
    assert_eq!(verify_sfmr(&v19).unwrap(), (true, vec![]));

    // The records, curves and calibration as stored, every camera with the
    // identity response, and the leftover in stored levels not measured.
    let mut loaded = read_sfmr(&v19).unwrap();
    assert_eq!(loaded.metadata.version, 19);
    let mut expected = calibrated_model().with_identity_response();
    let record = expected.calibration.as_mut().unwrap();
    record.held_out_leftover_levels_rgb = None;
    record.colour_test = None;
    record.held_out_view_spread_common_stops = None;
    record.held_out_view_spread_chromatic_stops = None;
    record.held_out_record_variance_ratio_common = None;
    record.held_out_record_variance_ratio_chromatic = None;
    let model = loaded.colour_model.clone().unwrap();
    assert_eq!(model, expected);
    assert_eq!(model.camera_response_q2.to_vec(), vec![0.0]);
    assert_eq!(model.camera_response_covered_levels.to_vec(), vec![0.0]);
    assert_eq!(
        model.camera_response_status.to_vec(),
        vec![ColourResponseStatus::NotCalibrated.code()]
    );
    assert_ne!(model, calibrated_model());

    // Saved again, it is a file of the current version with all thirteen
    // entries.
    let saved = tmp.path().join("from_v19.sfmr");
    write_sfmr(&saved, &mut loaded).unwrap();
    assert_eq!(
        read_sfmr_metadata(&saved).unwrap().version,
        SFMR_FORMAT_VERSION
    );
    assert_eq!(
        decompressed_entries(&saved)
            .iter()
            .filter(|(name, _)| name.starts_with("colour_model/"))
            .count(),
        13
    );
    let meta = stored_metadata(&saved);
    assert_eq!(
        meta["calibration"]["held_out_leftover_levels_rgb"],
        serde_json::Value::Null
    );
    assert_eq!(
        meta["model"],
        crate::colour_model::colour_model_definition(SFMR_FORMAT_VERSION)
    );
    assert_eq!(read_sfmr(&saved).unwrap().colour_model, Some(expected));
    assert_eq!(verify_sfmr(&saved).unwrap(), (true, vec![]));

    // A version 19 file states the version 19 metadata exactly: the version
    // 20 model text, the response legend and the leftover in stored levels
    // are each refused in it.
    type Edit = fn(&mut serde_json::Value);
    let cases: [(Edit, &str); 3] = [
        (
            |m| m["model"] = crate::colour_model::colour_model_definition(20),
            "colour_model/metadata.json's model is not the model format version 19 defines",
        ),
        (
            |m| {
                m["camera_response_status_names"] =
                    serde_json::json!(["not_calibrated", "calibrated"])
            },
            "colour_model/metadata.json has the key camera_response_status_names, which the \
             format does not define",
        ),
        (
            |m| {
                m["calibration"]["held_out_leftover_levels_rgb"] =
                    serde_json::json!([5.52, 5.45, 6.16])
            },
            "calibration has the key held_out_leftover_levels_rgb, which the format does not \
             define",
        ),
    ];
    for (edit, expected) in cases {
        let bad = tmp.path().join("bad_v19.sfmr");
        let entries: Vec<(String, Vec<u8>)> = v19_entries
            .iter()
            .cloned()
            .map(|(name, raw)| {
                if name != "colour_model/metadata.json.zst" {
                    return (name, raw);
                }
                let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
                edit(&mut json);
                (name, serde_json::to_vec(&json).unwrap())
            })
            .collect();
        super::write_restamped(&entries, &bad);
        let message = read_error(&bad);
        assert!(message.contains(expected), "{message}");
        let (ok, errors) = verify_sfmr(&bad).unwrap();
        assert!(
            !ok && errors.iter().any(|e| e.contains(expected)),
            "{errors:?}"
        );
    }
}

#[test]
fn the_response_entries_go_with_version_20() {
    let tmp = tempfile::tempdir().unwrap();
    let current = written(tmp.path(), "current.sfmr", Some(calibrated_model()));
    let entries = decompressed_entries(&current);
    let v19_entries = as_version_19(entries.clone());
    let response_entries = [
        "colour_model/camera_response_covered_levels.1.float32.zst",
        "colour_model/camera_response_q2.1.float32.zst",
        "colour_model/camera_response_status.1.uint8.zst",
    ];
    for entry in response_entries {
        // A version 19 file carrying one of the three, with every hash
        // restamped so that the entry alone is what is wrong.
        let carrying = tmp.path().join("v19_carrying.sfmr");
        let mut with_one = v19_entries.clone();
        with_one.push(
            entries
                .iter()
                .find(|(name, _)| name == entry)
                .unwrap()
                .clone(),
        );
        super::write_restamped(&with_one, &carrying);
        let expected = "version 19 .sfmr file must not carry colour_model/camera_response_ \
                        entries (introduced in version 20)";
        for (reader, error) in super::every_reader_error(&carrying) {
            let error = error.unwrap_or_else(|| panic!("{entry}: {reader} read it"));
            assert!(
                error.to_string().contains(expected),
                "{entry}: {reader}: {error}"
            );
        }
        let (ok, errors) = verify_sfmr(&carrying).unwrap();
        assert!(
            !ok && errors.iter().any(|e| e.contains(expected)),
            "{entry}: {errors:?}"
        );

        // A version 20 file without it.
        let missing = tmp.path().join("v20_missing.sfmr");
        let without: Vec<(String, Vec<u8>)> = entries
            .iter()
            .filter(|(name, _)| name != entry)
            .cloned()
            .collect();
        super::write_restamped(&without, &missing);
        // The reader and the verifier each name the entry and the version
        // that requires it.
        let expected =
            format!("the file has no {entry}, which every file of version 20 or later carries");
        let message = read_error(&missing);
        assert!(message.contains(&expected), "{entry}: {message}");
        let (ok, errors) = verify_sfmr(&missing).unwrap();
        assert!(
            !ok && errors.iter().any(|e| e.contains(&expected)),
            "{entry}: {errors:?}"
        );
    }
}

#[test]
fn the_section_and_its_hash_key_go_with_version_19() {
    let tmp = tempfile::tempdir().unwrap();
    let current = written(tmp.path(), "current.sfmr", Some(calibrated_model()));

    // An older version carrying the section: the current layout relabelled.
    let relabel_keeping_all = |version: u32, dst: &std::path::Path| {
        rewrite_entries(&current, dst, |name, raw| {
            (name == "metadata.json.zst").then(|| {
                let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                json["version"] = version.into();
                serde_json::to_vec(&json).unwrap()
            })
        })
    };
    let carrying = tmp.path().join("v18_with_section.sfmr");
    relabel_keeping_all(18, &carrying);
    let expected = "version 18 .sfmr file must not carry colour_model/ entries (introduced in \
                    version 19)";
    for (reader, error) in super::every_reader_error(&carrying) {
        let error = error.unwrap_or_else(|| panic!("{reader} read it"));
        assert!(error.to_string().contains(expected), "{reader}: {error}");
    }
    let (ok, errors) = verify_sfmr(&carrying).unwrap();
    assert!(
        !ok && errors.iter().any(|e| e.contains(expected)),
        "{errors:?}"
    );

    // An older version carrying the hash key alone.
    let key_only = tmp.path().join("v18_with_key.sfmr");
    relabel_version(&current, &key_only, 18);
    let with_key = tmp.path().join("v18_with_key_2.sfmr");
    rewrite_entries(&key_only, &with_key, |name, raw| {
        (name == "content_hash.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["colour_model_xxh128"] = "0".repeat(32).into();
            serde_json::to_vec(&json).unwrap()
        })
    });
    let expected = "version 18 .sfmr file must not carry colour_model_xxh128";
    assert!(read_error(&with_key).contains(expected));
    assert!(read_sfmr_content_hash(&with_key)
        .unwrap_err()
        .to_string()
        .contains(expected));
    let (ok, errors) = verify_sfmr(&with_key).unwrap();
    assert!(
        !ok && errors.iter().any(|e| e.contains(expected)),
        "{errors:?}"
    );

    // A version 19 file without the hash key.
    let no_key = tmp.path().join("v19_without_key.sfmr");
    rewrite_entries(&current, &no_key, |name, raw| {
        (name == "content_hash.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json.as_object_mut().unwrap().remove("colour_model_xxh128");
            serde_json::to_vec(&json).unwrap()
        })
    });
    let expected = "content_hash.json.zst has no colour_model_xxh128";
    assert!(read_error(&no_key).contains(expected));
    assert!(read_sfmr_content_hash(&no_key)
        .unwrap_err()
        .to_string()
        .contains(expected));
    let (ok, errors) = verify_sfmr(&no_key).unwrap();
    assert!(
        !ok && errors.iter().any(|e| e.contains(expected)),
        "{errors:?}"
    );

    // A version 19 file without the section: the entries of a version 18
    // file under the current version.
    let no_section = tmp.path().join("v19_without_section.sfmr");
    relabel_version(&current, &key_only, 18);
    rewrite_entries(&key_only, &no_section, |name, raw| match name {
        "metadata.json.zst" => {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["version"] = 19.into();
            Some(serde_json::to_vec(&json).unwrap())
        }
        "content_hash.json.zst" => {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["colour_model_xxh128"] = "0".repeat(32).into();
            Some(serde_json::to_vec(&json).unwrap())
        }
        _ => None,
    });
    let expected = "the file has no colour_model/";
    assert!(read_error(&no_section).contains(expected));
    let (ok, errors) = verify_sfmr(&no_section).unwrap();
    assert!(
        !ok && errors.iter().any(|e| e.contains(expected)),
        "{errors:?}"
    );

    // A file without one of the section's eight version 19 entries: the
    // reader and the verifier each name the entry and the version that
    // requires it.
    let all_entries = decompressed_entries(&current);
    let model_entries: Vec<&String> = all_entries
        .iter()
        .map(|(name, _)| name)
        .filter(|name| {
            name.starts_with("colour_model/")
                && !name.starts_with("colour_model/camera_response_")
                && !name.starts_with("colour_model/point_view_direction_")
        })
        .collect();
    assert_eq!(model_entries.len(), 8, "{model_entries:?}");
    for entry in model_entries {
        let missing = tmp.path().join("v20_missing_v19_entry.sfmr");
        let without: Vec<(String, Vec<u8>)> = all_entries
            .iter()
            .filter(|(name, _)| name != entry)
            .cloned()
            .collect();
        super::write_restamped(&without, &missing);
        let expected =
            format!("the file has no {entry}, which every file of version 19 or later carries");
        let message = read_error(&missing);
        assert!(message.contains(&expected), "{entry}: {message}");
        let (ok, errors) = verify_sfmr(&missing).unwrap();
        assert!(
            !ok && errors.iter().any(|e| e.contains(&expected)),
            "{entry}: {errors:?}"
        );
    }

    // A second entry of one of the section's stems is refused by name.
    let second = tmp.path().join("second.sfmr");
    {
        use std::io::Write;
        let mut archive = zip::ZipArchive::new(std::fs::File::open(&current).unwrap()).unwrap();
        let mut out = zip::ZipWriter::new(std::fs::File::create(&second).unwrap());
        for i in 0..archive.len() {
            out.raw_copy_file(archive.by_index_raw(i).unwrap()).unwrap();
        }
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        out.start_file("colour_model/image_status.4.uint8.zst", options)
            .unwrap();
        out.write_all(b"x").unwrap();
        out.finish().unwrap();
    }
    let expected = "colour_model/image_status.4.uint8.zst is present, and the metadata gives \
                    colour_model/image_status.3.uint8.zst as the one entry of its stem";
    assert!(read_error(&second).contains(expected));
}

#[test]
fn each_value_has_one_spelling_whatever_bits_the_writer_is_handed() {
    let tmp = tempfile::tempdir().unwrap();
    let canonical = written(tmp.path(), "canonical.sfmr", Some(calibrated_model()));
    let canonical_hash = read_sfmr_content_hash(&canonical).unwrap();

    // The same model spelled another way: `-0` where it holds `0`, on the
    // image that is not calibrated, on a calibrated one and on the camera,
    // and three other `NaN` bit patterns in the standard errors, on the
    // image that is not calibrated and on the calibrated one with none.
    let mut other = calibrated_model();
    other.image_exposure_offsets[1] = -0.0;
    other.image_channel_offsets_rgb[[1, 0]] = -0.0;
    other.image_channel_offsets_rgb[[1, 2]] = -0.0;
    assert_eq!(other.image_channel_offsets_rgb[[0, 1]], -0.01);
    other.camera_vignetting_rgb_r2_r4_r6[[0, 0, 0]] += 0.0;
    let payloads = [0x7FC0_0001u32, 0xFFC0_0000, 0x7FA0_0000];
    for bits in payloads {
        assert!(f32::from_bits(bits).is_nan());
    }
    other.image_exposure_offset_standard_errors[1] = f32::from_bits(payloads[0]);
    other.image_channel_offset_standard_errors[1] = f32::from_bits(payloads[1]);
    other.image_exposure_offset_standard_errors[2] = f32::from_bits(payloads[2]);
    other.image_channel_offset_standard_errors[2] = f32::from_bits(payloads[0]);
    assert_eq!(other, calibrated_model());
    assert_eq!(validate_colour_model(&calibrated_model(), 3, 1), Ok(()));
    let refusal = validate_colour_model(&other, 3, 1).unwrap_err();
    assert!(
        refusal.contains("colour_model/image_exposure_offsets holds -0 or a NaN of another"),
        "{refusal}"
    );

    let path = tmp.path().join("other.sfmr");
    let mut data = make_test_data();
    data.colour_model = Some(other.clone());
    write_sfmr(&path, &mut data).unwrap();
    let hash = read_sfmr_content_hash(&path).unwrap();
    assert_eq!(hash.colour_model_xxh128, canonical_hash.colour_model_xxh128);
    assert_eq!(hash.content_xxh128, canonical_hash.content_xxh128);
    // The value holds the spelling the file stores.
    let bits = |m: &ColourModelColumns| -> Vec<u32> {
        m.image_exposure_offsets
            .iter()
            .chain(&m.image_channel_offsets_rgb)
            .chain(&m.image_exposure_offset_standard_errors)
            .chain(&m.image_channel_offset_standard_errors)
            .map(|v| v.to_bits())
            .collect()
    };
    assert_eq!(
        bits(data.colour_model.as_ref().unwrap()),
        bits(&calibrated_model())
    );
    assert_eq!(
        bits(read_sfmr(&path).unwrap().colour_model.as_ref().unwrap()),
        bits(&calibrated_model())
    );
    // The `NaN` the file stores is the format's bit pattern, by its bits.
    let stored = read_sfmr(&path).unwrap().colour_model.unwrap();
    for image in [1, 2] {
        assert_eq!(
            stored.image_exposure_offset_standard_errors[image].to_bits(),
            0x7FC0_0000
        );
        assert_eq!(
            stored.image_channel_offset_standard_errors[image].to_bits(),
            0x7FC0_0000
        );
    }

    // A `-0` leftover or tolerance is written `+0` too.
    let mut zero = calibrated_model();
    let record = zero.calibration.as_mut().unwrap();
    record.held_out_leftover_chromatic_stops = 0.0;
    record.options.tolerance_stops = 0.0;
    let plus = written(tmp.path(), "plus.sfmr", Some(zero.clone()));
    let record = zero.calibration.as_mut().unwrap();
    record.held_out_leftover_chromatic_stops = -0.0;
    record.options.tolerance_stops = -0.0;
    let minus = written(tmp.path(), "minus.sfmr", Some(zero));
    assert_eq!(
        read_sfmr_content_hash(&minus).unwrap().content_xxh128,
        read_sfmr_content_hash(&plus).unwrap().content_xxh128
    );

    // So is a `-0` response coefficient, covered level, leftover in stored
    // levels or record variance ratio, which `validate_colour_model` refuses as given.
    let mut zero = calibrated_model();
    zero.camera_response_q2[0] = 0.0;
    zero.camera_response_covered_levels[0] = 0.0;
    zero.calibration
        .as_mut()
        .unwrap()
        .held_out_leftover_levels_rgb = Some([0.0, 5.45, 6.16]);
    zero.calibration
        .as_mut()
        .unwrap()
        .held_out_record_variance_ratio_common = Some(0.0);
    let zero_plus = written(tmp.path(), "zero_plus.sfmr", Some(zero.clone()));
    type Negate = fn(&mut ColourModelColumns);
    let negations: [(Negate, &str); 4] = [
        (
            |m| m.camera_response_q2[0] = -0.0,
            "colour_model/camera_response_q2 holds -0 or a NaN of another bit pattern than \
             0x7FC00000 at value 0",
        ),
        (
            |m| m.camera_response_covered_levels[0] = -0.0,
            "colour_model/camera_response_covered_levels holds -0 or a NaN of another bit \
             pattern than 0x7FC00000 at value 0",
        ),
        (
            |m| {
                m.calibration.as_mut().unwrap().held_out_leftover_levels_rgb =
                    Some([-0.0, 5.45, 6.16])
            },
            "calibration.held_out_leftover_levels_rgb[0] is -0; a held-out leftover is a \
             finite number of stored levels, 0 or more, with 0 stored as +0",
        ),
        (
            |m| {
                m.calibration
                    .as_mut()
                    .unwrap()
                    .held_out_record_variance_ratio_common = Some(-0.0)
            },
            "calibration.held_out_record_variance_ratio_common is -0; it is a finite number, 0 or \
             more, with 0 stored as +0",
        ),
    ];
    for (negate, expected) in negations {
        let mut minus = zero.clone();
        negate(&mut minus);
        let refusal = validate_colour_model(&minus, 3, 1).unwrap_err();
        assert!(refusal.contains(expected), "{refusal}");
        let path = written(tmp.path(), "zero_minus.sfmr", Some(minus));
        assert_eq!(
            read_sfmr_content_hash(&path).unwrap().content_xxh128,
            read_sfmr_content_hash(&zero_plus).unwrap().content_xxh128,
            "{expected}"
        );
    }

    // A file that stores another spelling is refused by the reader and
    // reported by the verifier: `-0` in an exposure offset, and another
    // `NaN` in a standard error.
    let cases: [(&str, usize, u32, &str); 4] = [
        (
            "colour_model/image_exposure_offsets.3.float32.zst",
            4,
            (-0.0f32).to_bits(),
            "colour_model/image_exposure_offsets holds -0 or a NaN of another bit pattern than \
             0x7FC00000 at value 1",
        ),
        (
            "colour_model/image_channel_offset_standard_errors.3.float32.zst",
            4,
            0x7FC0_0001,
            "colour_model/image_channel_offset_standard_errors holds -0 or a NaN of another bit \
             pattern than 0x7FC00000 at value 1",
        ),
        (
            "colour_model/camera_response_q2.1.float32.zst",
            0,
            0x7FC0_0001,
            "colour_model/camera_response_q2 holds -0 or a NaN of another bit pattern than \
             0x7FC00000 at value 0",
        ),
        (
            "colour_model/camera_response_covered_levels.1.float32.zst",
            0,
            (-0.0f32).to_bits(),
            "colour_model/camera_response_covered_levels holds -0 or a NaN of another bit \
             pattern than 0x7FC00000 at value 0",
        ),
    ];
    for (entry, at, value, expected) in cases {
        let bad = tmp.path().join("bad.sfmr");
        rewrite_entries(&canonical, &bad, |name, raw| {
            (name == entry).then(|| {
                let mut raw = raw.to_vec();
                raw[at..at + 4].copy_from_slice(&value.to_le_bytes());
                raw
            })
        });
        assert!(read_error(&bad).contains(expected), "{}", read_error(&bad));
        let (ok, errors) = verify_sfmr(&bad).unwrap();
        assert!(
            !ok && errors.iter().any(|e| e.contains(expected)),
            "{errors:?}"
        );
    }
}

#[test]
fn only_columns_of_some_image_and_camera_count_are_an_identity_model() {
    // Zeros in a column of another trailing shape are not an identity model
    // of any counts, so the writer does not replace them: it refuses them.
    let mut wide = ColourModelColumns::identity(8, 1);
    wide.image_channel_offsets_rgb = Array2::zeros((8, 7));
    assert!(!wide.is_identity());
    let mut uneven = ColourModelColumns::identity(8, 1);
    uneven.image_status = Array1::zeros(5);
    assert!(!uneven.is_identity());
    let mut curves = ColourModelColumns::identity(8, 1);
    curves.camera_vignetting_rgb_r2_r4_r6 = Array3::zeros((1, 3, 2));
    assert!(!curves.is_identity());
    assert!(ColourModelColumns::identity(8, 2).is_identity());
    // A camera with any part of a response, or a response column of another
    // length, is not the identity model either.
    type Edit = fn(&mut ColourModelColumns);
    let responses: [Edit; 5] = [
        |m| m.camera_response_q2[1] = -0.5,
        |m| m.camera_response_covered_levels[1] = 200.0,
        |m| m.camera_response_status[1] = ColourResponseStatus::Calibrated.code(),
        |m| m.camera_response_q2 = Array1::zeros(3),
        |m| m.camera_response_status = Array1::zeros(1),
    ];
    for edit in responses {
        let mut model = ColourModelColumns::identity(8, 2);
        edit(&mut model);
        assert!(!model.is_identity(), "{model:?}");
    }
    // `with_identity_response` gives back the identity response for the
    // cameras of the curves, whatever the response columns held.
    let mut fitted = ColourModelColumns::identity(8, 2);
    fitted.camera_response_q2 = Array1::from_vec(vec![-1.0, -2.0, -3.0]);
    fitted.camera_response_status = Array1::from_vec(vec![1]);
    assert_eq!(
        fitted.with_identity_response(),
        ColourModelColumns::identity(8, 2)
    );

    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("refused.sfmr");
    for (model, expected) in [
        (
            wide,
            "colour_model/image_exposure_offsets has shape [8], not [3]",
        ),
        (
            uneven,
            "colour_model/image_exposure_offsets has shape [8], not [3]",
        ),
        (
            curves,
            "colour_model/image_exposure_offsets has shape [8], not [3]",
        ),
    ] {
        let mut data = make_test_data();
        data.colour_model = Some(model);
        match write_sfmr(&path, &mut data) {
            Err(SfmrError::InvalidFormat(message)) => {
                assert!(message.contains(expected), "{message}")
            }
            other => panic!("expected InvalidFormat, got {other:?}"),
        }
        assert!(!path.exists());
    }
}

#[test]
fn a_version_20_file_reads_with_no_colour_test_and_saves_as_the_current_version() {
    let tmp = tempfile::tempdir().unwrap();
    let current = written(tmp.path(), "current.sfmr", Some(calibrated_model()));
    let v20 = tmp.path().join("v20.sfmr");
    let v20_entries = as_version_20(decompressed_entries(&current));
    super::write_restamped(&v20_entries, &v20);
    assert_eq!(verify_sfmr(&v20).unwrap(), (true, vec![]));

    // Everything as stored, no colour test, and the figures version 21 adds
    // not measured.
    let mut loaded = read_sfmr(&v20).unwrap();
    assert_eq!(loaded.metadata.version, 20);
    let mut expected = calibrated_model();
    let record = expected.calibration.as_mut().unwrap();
    record.colour_test = None;
    record.held_out_view_spread_common_stops = None;
    record.held_out_view_spread_chromatic_stops = None;
    record.held_out_record_variance_ratio_common = None;
    record.held_out_record_variance_ratio_chromatic = None;
    assert_eq!(loaded.colour_model, Some(expected.clone()));

    // Saved again, it is a file of the current version whose calibration
    // states each as `null`.
    let saved = tmp.path().join("from_v20.sfmr");
    write_sfmr(&saved, &mut loaded).unwrap();
    assert_eq!(
        read_sfmr_metadata(&saved).unwrap().version,
        SFMR_FORMAT_VERSION
    );
    let calibration = &stored_metadata(&saved)["calibration"];
    for key in ["colour_test"].into_iter().chain(NOT_MEASURED_BEFORE_21) {
        assert_eq!(calibration.get(key), Some(&serde_json::Value::Null));
    }
    assert_eq!(read_sfmr(&saved).unwrap().colour_model, Some(expected));
    assert_eq!(verify_sfmr(&saved).unwrap(), (true, vec![]));

    // A version 20 file carrying one of the keys, null or not, is refused by the
    // reader and the verifier; a version 21 file without them is too.
    let [common, _, ratio, _] = NOT_MEASURED_BEFORE_21;
    let carrying: [(&str, &str, serde_json::Value, u32); 5] = [
        ("carrying", "colour_test", 1.into(), 20),
        ("carrying_null", "colour_test", serde_json::Value::Null, 20),
        ("carrying_spread", common, serde_json::Value::Null, 20),
        ("carrying_ratio", ratio, serde_json::Value::Null, 20),
        ("lacking", "colour_test", serde_json::Value::Null, 21),
    ];
    for (name, key, value, version) in carrying {
        let path = tmp.path().join(format!("{name}.sfmr"));
        let base = if version == 20 {
            v20_entries.clone()
        } else {
            decompressed_entries(&current)
        };
        let entries: Vec<(String, Vec<u8>)> = base
            .into_iter()
            .map(|(entry, raw)| {
                let raw = match entry.as_str() {
                    "colour_model/metadata.json.zst" => edit_json(&raw, &|m| {
                        let calibration = m["calibration"].as_object_mut().unwrap();
                        if version == 20 {
                            calibration.insert(key.into(), value.clone());
                        } else {
                            calibration.remove(key);
                        }
                    }),
                    _ => raw,
                };
                (entry, raw)
            })
            .collect();
        super::write_restamped(&entries, &path);
        let expected = if version == 20 {
            format!("calibration has the key {key}, which the format does not define")
        } else {
            format!("calibration has no {key}")
        };
        let message = read_error(&path);
        assert!(message.contains(&expected), "{name}: {message}");
        let (ok, errors) = verify_sfmr(&path).unwrap();
        assert!(
            !ok && errors.iter().any(|e| e.contains(&expected)),
            "{name}: {errors:?}"
        );
    }
}

#[test]
fn the_writer_reader_and_verifier_refuse_a_colour_test_the_format_does_not_allow() {
    type Change = fn(&mut StoredColourTest);
    let cases: [(Change, &str); 14] = [
        (|t| t.resolution = 1, "colour_test.resolution is 1"),
        (
            |t| t.noise_floor_variances_levels2[1][0] = -0.5,
            "colour_test.noise_floor_variances_levels2[1][0] is -0.5",
        ),
        (
            |t| t.noise_floor_variances_levels2[2][1] = f32::INFINITY,
            "colour_test.noise_floor_variances_levels2[2][1] is inf",
        ),
        (
            |t| t.noise_floors_fitted = false,
            "with noise_floors_fitted false; floors that were not fitted are 1 and 0",
        ),
        (|t| t.bar = Some(f32::NAN), "colour_test.bar is NaN"),
        (|t| t.bar = Some(-1.0), "colour_test.bar is -1"),
        (
            |t| t.bar = None,
            "colour_test.min_region_texels is 7 with no bar; with no bar it is 577",
        ),
        (
            |t| t.min_region_texels = 0,
            "colour_test.min_region_texels is 0",
        ),
        (
            |t| t.min_region_texels = 578,
            "colour_test.min_region_texels is 578; it is from 1 to 577",
        ),
        (
            |t| t.options.min_null_pairs = 5000,
            "colour_test.null_view_count is 4402 from near-identical pairs, fewer than",
        ),
        (
            |t| t.options.texel_quantile = 1.0,
            "colour_test.options.texel_quantile is 1",
        ),
        (
            |t| t.options.pair_max_angle_deg = 0.0,
            "colour_test.options.pair_max_angle_deg is 0",
        ),
        (
            |t| t.options.pair_max_scale_ratio = 0.5,
            "colour_test.options.pair_max_scale_ratio is 0.5",
        ),
        (
            |t| t.options.anisotropic_threshold = None,
            "colour_test.options.anisotropic_threshold is None; with the sampler \"per_view\"",
        ),
    ];
    let tmp = tempfile::tempdir().unwrap();
    let good = written(tmp.path(), "good.sfmr", Some(calibrated_model()));
    let good_entries = decompressed_entries(&good);
    for (change, expected) in cases {
        let mut model = calibrated_model();
        change(
            model
                .calibration
                .as_mut()
                .unwrap()
                .colour_test
                .as_mut()
                .unwrap(),
        );
        let test = model.calibration.as_ref().unwrap().colour_test.unwrap();

        // The writer refuses it and leaves no file.
        let path = tmp.path().join("refused.sfmr");
        let mut data = make_test_data();
        data.colour_model = Some(model);
        match write_sfmr(&path, &mut data) {
            Err(SfmrError::InvalidFormat(message)) => {
                assert!(message.contains(expected), "{message}")
            }
            other => panic!("{expected}: expected InvalidFormat, got {other:?}"),
        }
        assert!(!path.exists(), "{expected}: a refused write left a file");

        // A file that stores it, its hashes restamped, is refused by the
        // reader and the verifier. JSON holds no number that is not finite.
        let finite = test
            .noise_floor_variances_levels2
            .iter()
            .flatten()
            .all(|f| f.is_finite())
            && test.bar.is_none_or(f32::is_finite);
        if !finite {
            continue;
        }
        let stored = tmp.path().join("stored.sfmr");
        let entries: Vec<(String, Vec<u8>)> = good_entries
            .iter()
            .cloned()
            .map(|(entry, raw)| {
                if entry != "colour_model/metadata.json.zst" {
                    return (entry, raw);
                }
                let value = crate::colour_model::colour_test_json(&test);
                (
                    entry,
                    edit_json(&raw, &move |m| {
                        m["calibration"]["colour_test"] = value.clone();
                    }),
                )
            })
            .collect();
        super::write_restamped(&entries, &stored);
        let message = read_error(&stored);
        assert!(message.contains(expected), "{message}");
        let (ok, errors) = verify_sfmr(&stored).unwrap();
        assert!(
            !ok && errors.iter().any(|e| e.contains(expected)),
            "{expected}: {errors:?}"
        );
    }

    // A key the format does not define, a null source it does not name, and
    // a floor of -0, which the writer stores as +0.
    type JsonEdit = fn(&mut serde_json::Value);
    let edits: [(JsonEdit, &str); 3] = [
        (
            |t| t["noise_floor_variances_levels2"][0][1] = serde_json::json!(-0.0),
            "colour_test.noise_floor_variances_levels2[0][1] is -0",
        ),
        (
            |t| t["threshold"] = 3.into(),
            "colour_test has the key threshold, which the format does not define",
        ),
        (
            |t| t["null_source"] = "some_views".into(),
            "colour_test.null_source is \"some_views\", not one of",
        ),
    ];
    for (edit, expected) in edits {
        let path = tmp.path().join("edited.sfmr");
        let entries: Vec<(String, Vec<u8>)> = good_entries
            .iter()
            .cloned()
            .map(|(entry, raw)| {
                if entry != "colour_model/metadata.json.zst" {
                    return (entry, raw);
                }
                (
                    entry,
                    edit_json(&raw, &|m| edit(&mut m["calibration"]["colour_test"])),
                )
            })
            .collect();
        super::write_restamped(&entries, &path);
        let message = read_error(&path);
        assert!(message.contains(expected), "{message}");
    }

    // The edges are allowed: a bar of 0, and no bar with the null read from
    // every view, no null view, the floors not fitted and the largest
    // minimum region.
    let mut model = calibrated_model();
    model.calibration.as_mut().unwrap().colour_test = Some(StoredColourTest {
        bar: Some(0.0),
        ..stored_colour_test()
    });
    assert_eq!(validate_colour_model(&model, 3, 1), Ok(()));
    model.calibration.as_mut().unwrap().colour_test = Some(StoredColourTest {
        bar: None,
        min_region_texels: 577,
        null_source: ColourTestNullSource::AllViews,
        null_view_count: 0,
        noise_floors_fitted: false,
        noise_floor_variances_levels2: [[1.0, 0.0]; 3],
        ..stored_colour_test()
    });
    assert_eq!(validate_colour_model(&model, 3, 1), Ok(()));
}
