// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The `colour_model/` section: its round trip, its hash and its place in
//! the content hash, every rule [`validate_colour_model`] and the metadata
//! parser check, and how a file older than version 19 reads.

use ndarray::{Array1, Array2, Array3};

use super::{decompressed_entries, make_test_data, relabel_version, rewrite_entries};
use crate::*;

/// A calibrated model for [`make_test_data`]'s three images and one camera,
/// with a distinct value in every field: images 0 and 2 calibrated, image 2
/// with a standard error that is not known, image 1 not calibrated.
fn calibrated_model() -> ColourModelColumns {
    ColourModelColumns {
        image_exposure_offsets: Array1::from_vec(vec![0.375, 0.0, -0.21]),
        image_channel_offsets_rgb: Array2::from_shape_vec(
            (3, 3),
            vec![0.03, -0.01, -0.02, 0.0, 0.0, 0.0, -0.125, 0.25, -0.125],
        )
        .unwrap(),
        image_status: Array1::from_vec(vec![1, 0, 1]),
        image_record_standard_errors_rgb: Array2::from_shape_vec(
            (3, 3),
            vec![
                0.011,
                0.012,
                0.013,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
                f32::NAN,
            ],
        )
        .unwrap(),
        camera_vignetting_rgb_r2_r4_r6: Array3::from_shape_fn((1, 3, 3), |(_, ch, k)| {
            -0.1 * (ch as f32 + 1.0) + 0.01 * k as f32
        }),
        camera_vignetting_covered_radii: Array1::from_vec(vec![0.83]),
        calibration: Some(ColourCalibrationRecord {
            image_connected_sets: vec![0, 4, 0],
            point_count: 259,
            observation_count: 1235,
            held_out_leftover_stops_rgb: [0.086, 0.075, 0.113],
            held_out_leftover_common_stops: 0.084,
            held_out_leftover_chromatic_stops: 0.048,
            options: StoredColourCalibrationOptions {
                min_observations: 3,
                min_texels: 20,
                trim_share: 0.8,
                max_rounds: 10,
                tolerance_stops: 0.003,
                sampler: ReadingSampler::PerView,
                anisotropic_threshold: Some(0.1),
            },
        }),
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
fn stored_metadata(path: &std::path::Path) -> serde_json::Value {
    let raw = decompressed_entries(path)
        .into_iter()
        .find(|(name, _)| name == "colour_model/metadata.json.zst")
        .unwrap()
        .1;
    serde_json::from_slice(&raw).unwrap()
}

/// The message `read_sfmr` refuses `path` with.
fn read_error(path: &std::path::Path) -> String {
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
    assert_eq!(
        bits(&read.image_record_standard_errors_rgb),
        bits(&model.image_record_standard_errors_rgb)
    );
    assert_eq!(
        bits(&read.image_channel_offsets_rgb),
        bits(&model.image_channel_offsets_rgb)
    );
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
    assert_eq!(loaded.metadata.version, 19);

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
    assert!(identity
        .image_record_standard_errors_rgb
        .iter()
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
    let changes: [(&str, Change); 16] = [
        ("exposure", |m| m.image_exposure_offsets[0] = 0.5),
        ("channel offsets", |m| {
            m.image_channel_offsets_rgb[[2, 0]] = -0.25;
            m.image_channel_offsets_rgb[[2, 1]] = 0.375;
        }),
        ("standard error", |m| {
            m.image_record_standard_errors_rgb[[0, 1]] = 0.5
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
    let cases: [(&str, Change, &str); 22] = [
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
            "errors shape",
            |m| m.image_record_standard_errors_rgb = Array2::zeros((2, 3)),
            "colour_model/image_record_standard_errors_rgb has shape [2, 3], not [3, 3]",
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
            |m| m.image_record_standard_errors_rgb[[1, 0]] = 0.01,
            "colour_model/image_record_standard_errors_rgb row 1 is [0.01, NaN, NaN] on an image \
             that is not calibrated",
        ),
        (
            "a standard error known in one channel only",
            |m| m.image_record_standard_errors_rgb[[0, 2]] = f32::NAN,
            "colour_model/image_record_standard_errors_rgb row 0 is [0.011, 0.012, NaN]",
        ),
        (
            "a negative standard error",
            |m| m.image_record_standard_errors_rgb[[0, 0]] = -0.01,
            "colour_model/image_record_standard_errors_rgb row 0 is [-0.01, 0.012, 0.013]",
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
}

/// Copy `src` to `dst` with `colour_model/metadata.json` edited by `edit`.
fn with_metadata_edit(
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
    let cases: [(Edit, &str); 14] = [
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
    // A stored code past the legend is refused.
    let past = tmp.path().join("past.sfmr");
    rewrite_entries(&good, &past, |name, _| {
        (name == "colour_model/image_status.3.uint8.zst").then(|| vec![1, 0, 2])
    });
    assert!(read_error(&past)
        .contains("colour_model/image_status row 2 is 2, past the 2 names its legend gives"));
}

#[test]
fn a_version_18_file_reads_as_the_identity_model_and_saves_as_version_19() {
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
        assert_eq!(read_sfmr_metadata(&saved).unwrap().version, 19);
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
    for (k, bits) in payloads.into_iter().enumerate() {
        other.image_record_standard_errors_rgb[[1, k]] = f32::from_bits(bits);
        other.image_record_standard_errors_rgb[[2, k]] = f32::from_bits(bits);
        assert!(f32::from_bits(bits).is_nan());
    }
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
            .chain(&m.image_record_standard_errors_rgb)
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
    for k in 0..3 {
        for image in [1, 2] {
            assert_eq!(
                stored.image_record_standard_errors_rgb[[image, k]].to_bits(),
                0x7FC0_0000
            );
        }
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

    // A file that stores another spelling is refused by the reader and
    // reported by the verifier: `-0` in an exposure offset, and another
    // `NaN` in a standard error.
    let cases: [(&str, usize, u32, &str); 2] = [
        (
            "colour_model/image_exposure_offsets.3.float32.zst",
            4,
            (-0.0f32).to_bits(),
            "colour_model/image_exposure_offsets holds -0 or a NaN of another bit pattern than \
             0x7FC00000 at value 1",
        ),
        (
            "colour_model/image_record_standard_errors_rgb.3.3.float32.zst",
            12,
            0x7FC0_0001,
            "colour_model/image_record_standard_errors_rgb holds -0 or a NaN of another bit \
             pattern than 0x7FC00000 at value 3",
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
