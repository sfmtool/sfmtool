// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The two camera models that the versions before 21 store another way: the
//! one named `SIMPLE_FISHEYE` from version 21 and `EQUIDISTANT_FISHEYE` before
//! it, and `EQUIRECTANGULAR`, which has no parameters from version 21 and four
//! before it. Also `FISHEYE`, which is new in version 21 and reads as stored in
//! an older file.

use super::*;

/// The fixture with one distortion-free equidistant fisheye camera, stored
/// under the name `model`, and a calibrated colour model, which versions 19
/// and 20 store differently from this one.
fn data_with_model(model: &str) -> SfmrData {
    let mut data = make_test_data();
    data.colour_model = Some(colour_model::calibrated_model());
    let camera = &mut data.cameras[0];
    camera.model = model.into();
    camera.parameters = [
        ("focal_length".to_string(), 130.12345678901234),
        ("principal_point_x".to_string(), 321.5),
        ("principal_point_y".to_string(), 239.1),
    ]
    .into_iter()
    .collect();
    data
}

/// The fixture with one full 2000×1000 panorama, and a calibrated colour
/// model, as [`data_with_model`].
fn panorama_data() -> SfmrData {
    let mut data = data_with_model("EQUIRECTANGULAR");
    let camera = &mut data.cameras[0];
    (camera.width, camera.height) = (2000, 1000);
    camera.parameters.clear();
    data
}

/// The four parameters a version before 21 gives a panorama.
fn four_parameters(values: [f64; 4]) -> serde_json::Value {
    serde_json::json!({
        "focal_length_x": values[0],
        "focal_length_y": values[1],
        "principal_point_x": values[2],
        "principal_point_y": values[3],
    })
}

/// Those of the full 2000×1000 panorama, computed as the sfmtool 0.4.1
/// panorama code computes them.
fn full_panorama_parameters() -> serde_json::Value {
    use std::f64::consts::PI;
    four_parameters([2000.0 / (2.0 * PI), 1000.0 / PI, 1000.0, 500.0])
}

/// `entries` with every camera of `cameras/metadata.json` named `model`.
fn with_model_name(entries: Vec<(String, Vec<u8>)>, model: &str) -> Vec<(String, Vec<u8>)> {
    with_camera_key(entries, "model", &model.into())
}

/// `entries` with `key` of every camera of `cameras/metadata.json` set to
/// `value`.
fn with_camera_key(
    entries: Vec<(String, Vec<u8>)>,
    key: &str,
    value: &serde_json::Value,
) -> Vec<(String, Vec<u8>)> {
    entries
        .into_iter()
        .map(|(name, raw)| {
            if name != "cameras/metadata.json.zst" {
                return (name, raw);
            }
            let mut cameras: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            for camera in cameras.as_array_mut().unwrap() {
                camera[key] = value.clone();
            }
            (name, serde_json::to_vec(&cameras).unwrap())
        })
        .collect()
}

/// `entries` of a file this build wrote, edited into what a writer of
/// `version`, 16 to 20, wrote for the same records.
fn as_older_version(entries: Vec<(String, Vec<u8>)>, version: u32) -> Vec<(String, Vec<u8>)> {
    match version {
        20 => colour_model::as_version_20(entries),
        19 => colour_model::as_version_19(entries),
        18 => without_colour_model(entries)
            .into_iter()
            .map(|(name, raw)| {
                if name != "metadata.json.zst" {
                    return (name, raw);
                }
                let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
                json["version"] = version.into();
                (name, serde_json::to_vec(&json).unwrap())
            })
            .collect(),
        _ => as_version_before_patch_surface(entries, version),
    }
}

/// A file of each older version reads its camera named `EQUIDISTANT_FISHEYE`
/// as a `SIMPLE_FISHEYE` one with its size and parameters as stored, verifies
/// over the bytes it stores, and is written back under the current name.
#[test]
fn an_older_file_reads_its_equidistant_camera_under_the_current_name() {
    let tmp = tempfile::tempdir().unwrap();
    let current = tmp.path().join("current.sfmr");
    write_sfmr(&current, &mut data_with_model("SIMPLE_FISHEYE")).unwrap();
    let expected = read_sfmr(&current).unwrap().cameras.remove(0);

    for version in SFMR_OLDEST_READ_VERSION..COLMAP_CAMERA_MODELS_FORMAT_VERSION {
        let old = tmp.path().join(format!("v{version}.sfmr"));
        write_restamped(
            &with_model_name(
                as_older_version(decompressed_entries(&current), version),
                "EQUIDISTANT_FISHEYE",
            ),
            &old,
        );
        assert_eq!(
            verify_sfmr(&old).unwrap(),
            (true, vec![]),
            "version {version}"
        );
        let mut read = read_sfmr(&old).unwrap();
        assert_eq!(read.metadata.version, version);
        let camera = &read.cameras[0];
        assert_eq!(camera.model, "SIMPLE_FISHEYE", "version {version}");
        assert_eq!(
            (camera.width, camera.height),
            (expected.width, expected.height)
        );
        assert_eq!(camera.parameters, expected.parameters);

        let again = tmp.path().join(format!("v{version}_again.sfmr"));
        write_sfmr(&again, &mut read).unwrap();
        let (_, stored) = decompressed_entries(&again)
            .into_iter()
            .find(|(name, _)| name == "cameras/metadata.json.zst")
            .unwrap();
        let stored: serde_json::Value = serde_json::from_slice(&stored).unwrap();
        assert_eq!(stored[0]["model"], "SIMPLE_FISHEYE", "version {version}");
        assert_eq!(verify_sfmr(&again).unwrap(), (true, vec![]));
    }
}

/// A camera of the model `FISHEYE`, new in the current version, reads as stored
/// from a file of any version, and is written back unchanged.
#[test]
fn a_fisheye_camera_reads_as_stored_from_a_file_of_any_version() {
    let tmp = tempfile::tempdir().unwrap();
    let mut data = data_with_model("FISHEYE");
    data.cameras[0].parameters = [
        ("focal_length_x".to_string(), 130.12345678901234),
        ("focal_length_y".to_string(), 129.7),
        ("principal_point_x".to_string(), 321.5),
        ("principal_point_y".to_string(), 239.1),
    ]
    .into_iter()
    .collect();
    let stored = |data: SfmrData| {
        let camera = &data.cameras[0];
        (camera.model.clone(), camera.parameters.clone())
    };
    let expected = ("FISHEYE".to_string(), data.cameras[0].parameters.clone());
    let current = tmp.path().join("current.sfmr");
    write_sfmr(&current, &mut data).unwrap();
    assert_eq!(stored(read_sfmr(&current).unwrap()), expected);

    for version in SFMR_OLDEST_READ_VERSION..COLMAP_CAMERA_MODELS_FORMAT_VERSION {
        let old = tmp.path().join(format!("v{version}.sfmr"));
        write_restamped(
            &as_older_version(decompressed_entries(&current), version),
            &old,
        );
        assert_eq!(
            verify_sfmr(&old).unwrap(),
            (true, vec![]),
            "version {version}"
        );
        let mut read = read_sfmr(&old).unwrap();
        assert_eq!(read.metadata.version, version);
        let again = tmp.path().join(format!("v{version}_again.sfmr"));
        write_sfmr(&again, &mut read).unwrap();
        assert_eq!(stored(read), expected, "version {version}");
        assert_eq!(stored(read_sfmr(&again).unwrap()), expected);
    }
}

/// The name only older versions use is refused in a current file, by the
/// reader, the verifier and the writer, which writes nothing.
#[test]
fn a_current_file_with_the_older_camera_name_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let refusal = "camera 0 has the model EQUIDISTANT_FISHEYE, a name only older format versions \
                   use; this version names the same model SIMPLE_FISHEYE";
    let current = tmp.path().join("current.sfmr");
    write_sfmr(&current, &mut data_with_model("SIMPLE_FISHEYE")).unwrap();
    let wrong = tmp.path().join("wrong.sfmr");
    write_restamped(
        &with_model_name(decompressed_entries(&current), "EQUIDISTANT_FISHEYE"),
        &wrong,
    );
    match read_sfmr(&wrong).map_err(|e| problem_in(e, &wrong)) {
        Err(SfmrError::InvalidFormat(message)) => assert_eq!(message, refusal),
        other => panic!("{:?}", other.map(|data| data.metadata.version)),
    }
    assert_eq!(
        verify_sfmr(&wrong).unwrap(),
        (false, vec![refusal.to_string()])
    );
    let unwritten = tmp.path().join("unwritten.sfmr");
    match write_sfmr(&unwritten, &mut data_with_model("EQUIDISTANT_FISHEYE")) {
        Err(SfmrError::InvalidFormat(message)) => assert_eq!(message, refusal),
        other => panic!("{other:?}"),
    }
    assert!(!unwritten.exists());
}

/// A file of each older version reads its full panorama as an
/// `EQUIRECTANGULAR` camera with no parameters, verifies over the bytes it
/// stores, and is written back with an empty parameter map.
#[test]
fn an_older_file_reads_its_full_panorama_without_its_four_parameters() {
    let tmp = tempfile::tempdir().unwrap();
    let current = tmp.path().join("current.sfmr");
    write_sfmr(&current, &mut panorama_data()).unwrap();

    for version in SFMR_OLDEST_READ_VERSION..COLMAP_CAMERA_MODELS_FORMAT_VERSION {
        let old = tmp.path().join(format!("v{version}.sfmr"));
        write_restamped(
            &with_camera_key(
                as_older_version(decompressed_entries(&current), version),
                "parameters",
                &full_panorama_parameters(),
            ),
            &old,
        );
        assert_eq!(
            verify_sfmr(&old).unwrap(),
            (true, vec![]),
            "version {version}"
        );
        let mut read = read_sfmr(&old).unwrap();
        assert_eq!(read.metadata.version, version);
        let camera = &read.cameras[0];
        assert_eq!(camera.model, "EQUIRECTANGULAR", "version {version}");
        assert_eq!((camera.width, camera.height), (2000, 1000));
        assert!(camera.parameters.is_empty(), "version {version}");

        let again = tmp.path().join(format!("v{version}_again.sfmr"));
        write_sfmr(&again, &mut read).unwrap();
        let (_, stored) = decompressed_entries(&again)
            .into_iter()
            .find(|(name, _)| name == "cameras/metadata.json.zst")
            .unwrap();
        let stored: serde_json::Value = serde_json::from_slice(&stored).unwrap();
        assert_eq!(stored[0]["model"], "EQUIRECTANGULAR", "version {version}");
        assert_eq!(stored[0]["parameters"], serde_json::json!({}));
        assert_eq!(verify_sfmr(&again).unwrap(), (true, vec![]));
    }
}

/// A partial panorama of each older version has no current form, so the reader
/// refuses the file and the verifier reports it, both naming the camera.
#[test]
fn an_older_file_with_a_partial_panorama_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let current = tmp.path().join("current.sfmr");
    write_sfmr(&current, &mut panorama_data()).unwrap();
    let refusal = "camera 0 is a partial EQUIRECTANGULAR panorama (focal lengths 500, 500 and \
                   principal point 1000, 500 on a 2000x1000 image), and partial panoramas are \
                   no longer supported";
    for version in SFMR_OLDEST_READ_VERSION..COLMAP_CAMERA_MODELS_FORMAT_VERSION {
        let old = tmp.path().join(format!("v{version}.sfmr"));
        write_restamped(
            &with_camera_key(
                as_older_version(decompressed_entries(&current), version),
                "parameters",
                &four_parameters([500.0, 500.0, 1000.0, 500.0]),
            ),
            &old,
        );
        match read_sfmr(&old).map_err(|e| problem_in(e, &old)) {
            Err(SfmrError::InvalidFormat(message)) => {
                assert!(message.starts_with(refusal), "version {version}: {message}")
            }
            other => panic!("{:?}", other.map(|data| data.metadata.version)),
        }
        let (valid, errors) = verify_sfmr(&old).unwrap();
        assert!(!valid);
        assert_eq!(errors.len(), 1, "version {version}: {errors:?}");
        assert!(errors[0].starts_with(refusal), "{errors:?}");
    }
}

/// A parameter on a current file's panorama is refused by the reader, the
/// verifier and the writer, which writes nothing, even where the four older
/// values describe the full panorama.
#[test]
fn a_current_file_with_a_panorama_that_has_parameters_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let refusal = "camera 0 is EQUIRECTANGULAR and has the parameter focal_length_x; the model \
                   has no parameters in this format version, since it is always the full 360° × \
                   180° panorama of its image size";
    let current = tmp.path().join("current.sfmr");
    write_sfmr(&current, &mut panorama_data()).unwrap();
    let wrong = tmp.path().join("wrong.sfmr");
    write_restamped(
        &with_camera_key(
            decompressed_entries(&current),
            "parameters",
            &full_panorama_parameters(),
        ),
        &wrong,
    );
    match read_sfmr(&wrong).map_err(|e| problem_in(e, &wrong)) {
        Err(SfmrError::InvalidFormat(message)) => assert_eq!(message, refusal),
        other => panic!("{:?}", other.map(|data| data.metadata.version)),
    }
    assert_eq!(
        verify_sfmr(&wrong).unwrap(),
        (false, vec![refusal.to_string()])
    );
    let mut data = panorama_data();
    data.cameras[0].parameters = serde_json::from_value(full_panorama_parameters()).unwrap();
    let unwritten = tmp.path().join("unwritten.sfmr");
    match write_sfmr(&unwritten, &mut data) {
        Err(SfmrError::InvalidFormat(message)) => assert_eq!(message, refusal),
        other => panic!("{other:?}"),
    }
    assert!(!unwritten.exists());
}

/// A panorama has no focal length and no principal point for its images to
/// adjust, so listing either is refused, whether the file is an older one or a
/// current one, by the reader, the verifier and the writer.
#[test]
fn a_panorama_that_lists_a_per_image_focal_or_principal_point_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    for name in ["focal", "principal_point"] {
        let refusal = format!(
            "camera 0: per_image_adjustments lists {name:?} on an EQUIRECTANGULAR camera, which \
             has no focal length or principal point to adjust"
        );
        // A camera of another model that lists it, with the column of zeros
        // that goes with it.
        let mut data = data_with_model("SIMPLE_FISHEYE");
        data.cameras[0].per_image_adjustments = vec![name.to_string()];
        let images = data.camera_indexes.len();
        if name == "focal" {
            data.focal_adjustments = Some(Array1::zeros(images));
        } else {
            data.principal_point_adjustments_xy = Some(Array2::zeros((images, 2)));
        }
        let good = tmp.path().join("good.sfmr");
        write_sfmr(&good, &mut data).unwrap();
        let panorama = |entries| with_model_name(entries, "EQUIRECTANGULAR");
        let current = with_camera_key(
            panorama(decompressed_entries(&good)),
            "parameters",
            &serde_json::json!({}),
        );
        let (w, h) = (
            f64::from(data.cameras[0].width),
            f64::from(data.cameras[0].height),
        );
        use std::f64::consts::{PI, TAU};
        let older = with_camera_key(
            as_older_version(
                panorama(decompressed_entries(&good)),
                SFMR_OLDEST_READ_VERSION,
            ),
            "parameters",
            &four_parameters([w / TAU, h / PI, w / 2.0, h / 2.0]),
        );
        for entries in [older, current] {
            let path = tmp.path().join("panorama.sfmr");
            write_restamped(&entries, &path);
            match read_sfmr(&path).map_err(|e| problem_in(e, &path)) {
                Err(SfmrError::InvalidFormat(message)) => assert_eq!(message, refusal),
                other => panic!("{:?}", other.map(|data| data.metadata.version)),
            }
            assert_eq!(verify_sfmr(&path).unwrap(), (false, vec![refusal.clone()]));
        }
        data.cameras[0].model = "EQUIRECTANGULAR".into();
        data.cameras[0].parameters.clear();
        let unwritten = tmp.path().join("unwritten.sfmr");
        match write_sfmr(&unwritten, &mut data) {
            Err(SfmrError::InvalidFormat(message)) => assert_eq!(message, refusal),
            other => panic!("{other:?}"),
        }
        assert!(!unwritten.exists());
    }
}

/// A camera whose model, parameter names or parameter values break the rule of
/// "4. Cameras" is refused by the reader, the verifier and the writer, which
/// writes nothing, all with one message, in a file of the oldest version read
/// as in a current one.
#[test]
fn a_camera_that_is_not_its_models_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let current = tmp.path().join("current.sfmr");
    write_sfmr(&current, &mut data_with_model("SIMPLE_PINHOLE")).unwrap();
    let parameters = |f: f64| serde_json::json!({"focal_length": f, "principal_point_x": -20.0, "principal_point_y": 9e3});
    let mut missing = parameters(500.0);
    missing.as_object_mut().unwrap().remove("principal_point_y");
    let mut foreign = parameters(500.0);
    foreign["radial_distortion_k1"] = 0.1.into();
    for (model, parameters, refusal) in [
        ("SIMPLE_PINHOLE", parameters(500.0), None),
        (
            "SIMPLE_PINHOLE",
            missing,
            Some("missing parameter 'principal_point_y' for camera model 'SIMPLE_PINHOLE'"),
        ),
        (
            "SIMPLE_PINHOLE",
            foreign,
            Some("unknown parameter 'radial_distortion_k1' for camera model 'SIMPLE_PINHOLE'"),
        ),
        (
            "SIMPLE_PINHOLE",
            parameters(-97.0),
            Some(
                "invalid parameter 'focal_length' for camera model 'SIMPLE_PINHOLE': -97 is not \
                 positive and finite",
            ),
        ),
        (
            "NO_SUCH_MODEL",
            parameters(500.0),
            Some("unknown camera model: NO_SUCH_MODEL"),
        ),
    ] {
        let refusal = refusal.map(|r| format!("camera 0: {r}"));
        for version in [SFMR_OLDEST_READ_VERSION, SFMR_FORMAT_VERSION] {
            let mut entries = decompressed_entries(&current);
            if version != SFMR_FORMAT_VERSION {
                entries = as_older_version(entries, version);
            }
            let path = tmp.path().join("edited.sfmr");
            write_restamped(
                &with_camera_key(with_model_name(entries, model), "parameters", &parameters),
                &path,
            );
            let read = match read_sfmr(&path).map_err(|e| problem_in(e, &path)) {
                Ok(_) => None,
                Err(SfmrError::InvalidFormat(message)) => Some(message),
                Err(other) => panic!("{other}"),
            };
            assert_eq!(read, refusal, "version {version}");
            assert_eq!(
                verify_sfmr(&path).unwrap(),
                (refusal.is_none(), refusal.clone().into_iter().collect()),
                "version {version}"
            );
        }
        let mut data = data_with_model(model);
        data.cameras[0].parameters = serde_json::from_value(parameters).unwrap();
        let path = tmp.path().join("written.sfmr");
        let written = match write_sfmr(&path, &mut data) {
            Ok(_) => None,
            Err(SfmrError::InvalidFormat(message)) => Some(message),
            Err(other) => panic!("{other}"),
        };
        assert_eq!(written, refusal);
        assert_eq!(path.exists(), refusal.is_none());
        let _ = std::fs::remove_file(&path);
    }
}

/// JSON has no NaN, so a camera that holds one used to be written as a file
/// that did not read. The writer refuses it.
#[test]
fn a_parameter_that_is_not_finite_is_not_written() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("nan.sfmr");
    let mut data = data_with_model("SIMPLE_PINHOLE");
    data.cameras[0]
        .parameters
        .insert("principal_point_x".to_string(), f64::NAN);
    assert_eq!(
        write_sfmr(&path, &mut data).unwrap_err().to_string(),
        "Invalid format: camera 0: invalid parameter 'principal_point_x' for camera model \
         'SIMPLE_PINHOLE': NaN is not finite"
    );
    assert!(!path.exists());
}
