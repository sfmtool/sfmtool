// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The camera model named `SIMPLE_FISHEYE` from version 21 and
//! `EQUIDISTANT_FISHEYE` in the versions before it.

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

/// `entries` with every camera of `cameras/metadata.json` named `model`.
fn with_model_name(entries: Vec<(String, Vec<u8>)>, model: &str) -> Vec<(String, Vec<u8>)> {
    entries
        .into_iter()
        .map(|(name, raw)| {
            if name != "cameras/metadata.json.zst" {
                return (name, raw);
            }
            let mut cameras: serde_json::Value = serde_json::from_slice(&raw).unwrap();
            for camera in cameras.as_array_mut().unwrap() {
                camera["model"] = model.into();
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

    for version in SFMR_OLDEST_READ_VERSION..SIMPLE_FISHEYE_FORMAT_VERSION {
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
    match read_sfmr(&wrong) {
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
