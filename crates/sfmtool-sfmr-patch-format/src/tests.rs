// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The round trip of a file, its layout, and each refusal of the reader and
//! the writer.

use ndarray::{Array2, Array3};
use sfmtool_sfmr_format::{PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED};

use super::*;

const R: usize = 4;

/// An edit of a file's JSON and a fragment of the refusal it must bring.
type Case = (Box<dyn FnOnce(&mut serde_json::Value)>, &'static str);

/// A measured patch at `R = 4` seen by three photographs: texel `(0, 3)`
/// excluded, one texel unseen by the second photograph, a bitmap, and texel
/// pixels with one texel off its photograph.
fn sample() -> SfmrPatchData {
    let mut heights = Array2::<i8>::zeros((R, R));
    heights[[0, 3]] = PATCH_HEIGHT_EXCLUDED;
    heights[[1, 1]] = 17;
    heights[[2, 0]] = -40;
    let observations = (0..3)
        .map(|k| {
            let mut visible = heights.mapv(|c| c != PATCH_HEIGHT_EXCLUDED);
            if k == 1 {
                visible[[3, 3]] = false;
            }
            let mut pixels = Array3::<f32>::from_shape_fn((R, R, 2), |(y, x, c)| {
                [100.0 + 2.5 * x as f32, 50.0 + 2.25 * y as f32][c] + k as f32 * 0.25
            });
            pixels[[0, 3, 0]] = f32::NAN;
            pixels[[0, 3, 1]] = f32::NAN;
            SfmrPatchObservation {
                image_name: format!("images/frame_{k:03}.jpg"),
                keypoint_xy: [105.25 + k as f32, 54.5],
                camera_center_xyz: [k as f64, -2.0, 0.1 + 0.3 * k as f64],
                patch_visibility_y_x: Some(visible),
                texel_pixels_y_x_xy: pixels,
            }
        })
        .collect();
    SfmrPatchData {
        source: SfmrPatchSource {
            content_xxh128: Some("0123456789abcdef0123456789abcdef".to_string()),
            point_index: 193,
            world_space_unit: Some("m".to_string()),
        },
        position_xyzw: [0.1, 0.2, 0.30000000000000004, 1.0],
        color_rgb: [200, 100, 7],
        rms_reprojection_error_px: 0.4375,
        normal_confidence: Some(200),
        patch_u_halfvec_xyz: [0.1, 0.0, 0.0],
        patch_v_halfvec_xyz: [0.0, 0.1, 0.001],
        resolution: R,
        patch_surface: Some(SfmrPatchSurface {
            status: PatchSurfaceStatus::Measured,
            height_codes_y_x: heights,
        }),
        patch_bitmap_y_x_rgba: Some(Array3::from_shape_fn((R, R, 4), |(y, x, c)| {
            if (y, x) == (0, 3) {
                0
            } else {
                (y * 50 + x * 13 + c * 61) as u8
            }
        })),
        reference_observation: Some(2),
        observations,
    }
}

/// The text of `data` with `edit` applied to its JSON value.
fn edited_text(data: &SfmrPatchData, edit: impl FnOnce(&mut serde_json::Value)) -> String {
    let mut value: serde_json::Value =
        serde_json::from_str(&sfmr_patch_to_string(data).unwrap()).unwrap();
    edit(&mut value);
    serde_json::to_string(&value).unwrap()
}

/// The message of a parse that must fail as invalid.
fn invalid(text: &str) -> String {
    match parse_sfmr_patch(text) {
        Err(SfmrPatchError::InvalidFormat(message)) => message,
        other => panic!("expected InvalidFormat, got {other:?}"),
    }
}

#[test]
fn a_written_file_reads_back_as_written() {
    let data = sample();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p193.sfmr-patch.json");
    write_sfmr_patch(&path, &data).unwrap();
    let back = read_sfmr_patch(&path).unwrap();
    // The texel pixels are written to 0.01 px and every one of the sample's
    // is a multiple of it, so the whole value comes back.
    assert_eq!(back.observations[0].texel_pixels_y_x_xy[[1, 2, 0]], 105.0);
    let nan_free = |d: &SfmrPatchData| {
        let mut d = d.clone();
        for o in &mut d.observations {
            o.texel_pixels_y_x_xy
                .mapv_inplace(|v| if v.is_nan() { -1.0 } else { v });
        }
        d
    };
    assert_eq!(nan_free(&back), nan_free(&data));
    assert!(back.observations[1].texel_pixels_y_x_xy[[0, 3, 0]].is_nan());
    assert_eq!(verify_sfmr_patch(&path).unwrap(), (true, vec![]));
    let metadata = read_sfmr_patch_metadata(&path).unwrap();
    assert_eq!(metadata.resolution, R);
    assert_eq!(metadata.source.point_index, 193);
    assert_eq!(
        metadata.patch_surface_status,
        Some(PatchSurfaceStatus::Measured)
    );
    assert!(metadata.has_patch_bitmap);
    assert_eq!(metadata.image_names[2], "images/frame_002.jpg");
}

#[test]
fn the_text_puts_each_grid_row_on_its_own_line() {
    let text = sfmr_patch_to_string(&sample()).unwrap();
    // The bitmap row 0: texels 0..3 then the excluded texel's zeros.
    assert!(
        text.contains("\"003d7ab70d4a87c41a5794d100000000\""),
        "{text}"
    );
    // The second photograph's visibility: the excluded texel and its unseen
    // texel are 0.
    assert!(text.contains("\"1110\""));
    assert!(text.contains("\"1110\",\n        \"1111\",\n        \"1111\",\n        \"1110\""));
    assert!(text.contains("[[100.0, 50.0], [102.5, 50.0], [105.0, 50.0], null]"));
    assert!(text.contains("\"height_codes_y_x\": [\n      [0, 0, 0, -128],"));
    assert!(
        text.contains("\"normal_xyz\": [0.0, -0.0099995, 0.99995]"),
        "{text}"
    );
    // One key or grid row per line: no line is the whole file.
    assert!(text.lines().count() > 40);
}

#[test]
fn texel_pixels_are_written_to_a_hundredth_of_a_pixel() {
    let mut data = sample();
    data.observations[0].texel_pixels_y_x_xy[[0, 0, 0]] = 123.456_79;
    let back = parse_sfmr_patch(&sfmr_patch_to_string(&data).unwrap()).unwrap();
    assert_eq!(back.observations[0].texel_pixels_y_x_xy[[0, 0, 0]], 123.46);
}

#[test]
fn a_patch_without_a_surface_or_bitmap_round_trips() {
    let mut data = sample();
    data.patch_surface = None;
    data.patch_bitmap_y_x_rgba = None;
    data.reference_observation = None;
    data.normal_confidence = None;
    data.source.content_xxh128 = None;
    data.source.world_space_unit = None;
    for o in &mut data.observations {
        o.patch_visibility_y_x = None;
    }
    let text = sfmr_patch_to_string(&data).unwrap();
    assert!(text.contains("\"patch_surface\": null"));
    assert!(text.contains("\"normal_confidence\": null"));
    let back = parse_sfmr_patch(&text).unwrap();
    assert_eq!(back.patch_surface, None);
    assert_eq!(back.patch_bitmap_y_x_rgba, None);
    assert_eq!(back.source, data.source);
}

#[test]
fn a_point_at_infinity_round_trips_and_holds_no_height() {
    let mut data = sample();
    data.position_xyzw = [0.0, 0.6, 0.8, 0.0];
    // A direction's surface holds only 0 and excluded codes.
    assert!(data.validate().unwrap_err().contains("at infinity"));
    let heights = &mut data.patch_surface.as_mut().unwrap().height_codes_y_x;
    heights.mapv_inplace(|c| if c == PATCH_HEIGHT_EXCLUDED { c } else { 0 });
    // A direction's normal is zero, so its confidence is 0 or null.
    assert!(data
        .validate()
        .unwrap_err()
        .contains("normal_confidence is 200 for a point at infinity"));
    data.normal_confidence = Some(0);
    let text = sfmr_patch_to_string(&data).unwrap();
    let back = parse_sfmr_patch(&text).unwrap();
    assert_eq!(back.position_xyzw, [0.0, 0.6, 0.8, 0.0]);
    assert_eq!(back.normal_confidence, Some(0));
    let confident = edited_text(&data, |v| v["point"]["normal_confidence"] = 200.into());
    assert!(invalid(&confident).contains("for a point at infinity"));
    data.normal_confidence = None;
    assert!(data.validate().is_ok());
    data.position_xyzw = [0.0; 4];
    assert!(data.validate().unwrap_err().contains("zero direction"));
}

#[test]
fn another_format_or_version_is_refused() {
    let data = sample();
    for version in [0, 2, u64::from(u32::MAX), 1 << 32] {
        let text = edited_text(&data, |v| v["version"] = version.into());
        assert_eq!(
            invalid(&text),
            format!(
                "unsupported .sfmr-patch.json format version {version} (this build reads version 1)"
            )
        );
    }
    let text = edited_text(&data, |v| v["format"] = "sfmr".into());
    assert!(invalid(&text).contains("not \"sfmr-patch\""));
    let text = edited_text(&data, |v| {
        v.as_object_mut().unwrap().remove("version");
    });
    assert!(invalid(&text).contains("no version"));
}

#[test]
fn text_of_the_wrong_shape_is_a_json_error() {
    let data = sample();
    for text in [
        "not json".to_string(),
        edited_text(&data, |v| {
            v.as_object_mut().unwrap().remove("observations");
        }),
        edited_text(&data, |v| v["point"]["colour"] = 3.into()),
        edited_text(&data, |v| {
            v["point"]["color_rgb"] = serde_json::json!([1, 2, 300])
        }),
        edited_text(&data, |v| {
            v["patch_surface"]["height_codes_y_x"][0][0] = 200.into()
        }),
    ] {
        assert!(
            matches!(parse_sfmr_patch(&text), Err(SfmrPatchError::Json(_))),
            "{text}"
        );
    }
}

#[test]
fn grids_of_the_wrong_size_are_refused() {
    let data = sample();
    let cases: Vec<Case> = vec![
        (
            Box::new(|v| v["resolution"] = 5.into()),
            "height_codes_y_x has 4 rows, not 5",
        ),
        (
            Box::new(|v| {
                v["patch_surface"]["height_codes_y_x"][2]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }),
            "row 2 has 3 entries",
        ),
        (
            Box::new(|v| v["patch_bitmap_y_x_rgba"][1] = "00".into()),
            "row 1 has 2 characters",
        ),
        (
            Box::new(|v| v["patch_bitmap_y_x_rgba"][1] = "zz".repeat(16).into()),
            "not two hex digits",
        ),
        (
            Box::new(|v| v["observations"][1]["patch_visibility_y_x"][0] = "11x1".into()),
            "each 0 or 1",
        ),
        (
            Box::new(|v| {
                v["observations"][0]["texel_pixels_y_x_xy"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            }),
            "texel_pixels_y_x_xy has 3 rows",
        ),
        (
            Box::new(|v| v["patch_surface"]["status"] = "guessed".into()),
            "patch_surface.status is \"guessed\"",
        ),
    ];
    for (edit, expected) in cases {
        let message = invalid(&edited_text(&data, edit));
        assert!(message.contains(expected), "{message}");
    }
}

#[test]
fn a_file_that_breaks_a_rule_is_refused() {
    let data = sample();
    let cases: Vec<Case> = vec![
        (
            Box::new(|v| {
                v["observations"].as_array_mut().unwrap().truncate(1);
                v["reference_observation"] = 0.into();
            }),
            "1 observations, and a point needs at least 2",
        ),
        (
            Box::new(|v| v["reference_observation"] = 3.into()),
            "reference_observation is 3",
        ),
        (
            Box::new(|v| v["point"]["position_xyzw"][3] = 0.5.into()),
            "w = 0.5",
        ),
        (
            Box::new(|v| v["patch_frame"]["u_halfvec_xyz"] = serde_json::json!([0, 0, 0])),
            "holds no patch",
        ),
        (
            Box::new(|v| v["patch_frame"]["u_halfvec_xyz"] = serde_json::json!([0.2, 0, 0])),
            "half_extent",
        ),
        (
            Box::new(|v| v["patch_frame"]["normal_xyz"] = serde_json::json!([0, 0, 1])),
            "normal_xyz",
        ),
        (
            Box::new(|v| v["observations"][0]["image_name"] = "../outside.jpg".into()),
            "not a path relative to the workspace",
        ),
        (
            Box::new(|v| v["source"]["content_xxh128"] = "ABC".into()),
            "32 lowercase hex digits",
        ),
        (
            Box::new(|v| v["source"]["world_space_unit"] = "furlong".into()),
            "world_space_unit \"furlong\"",
        ),
        (
            // A bit set at the excluded texel.
            Box::new(|v| v["observations"][0]["patch_visibility_y_x"][0] = "1111".into()),
            "patch_surface:",
        ),
        (
            Box::new(|v| {
                v["observations"][2]["patch_visibility_y_x"] = serde_json::Value::Null;
            }),
            "observation 2 holds no patch_visibility_y_x",
        ),
        (
            Box::new(|v| v["patch_surface"] = serde_json::Value::Null),
            "observation 0 holds patch_visibility_y_x, and the file holds no patch_surface",
        ),
        (
            // An unmeasured patch stores the default rows, every code 0.
            Box::new(|v| v["patch_surface"]["status"] = "unmeasured".into()),
            "unmeasured",
        ),
    ];
    for (edit, expected) in cases {
        let message = invalid(&edited_text(&data, edit));
        assert!(
            message.contains(expected),
            "expected {expected:?} in {message}"
        );
    }
}

#[test]
fn the_writer_refuses_invalid_data_and_writes_nothing() {
    let mut data = sample();
    data.observations[1].keypoint_xy = [f32::NAN, 1.0];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.sfmr-patch.json");
    match write_sfmr_patch(&path, &data) {
        Err(SfmrPatchError::InvalidFormat(message)) => {
            assert!(message.contains("observation 1's keypoint_xy"), "{message}")
        }
        other => panic!("expected InvalidFormat, got {other:?}"),
    }
    assert!(!path.exists());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    // Rules a JSON text cannot break, since it holds a texel pixel as two
    // numbers or null, and a number out of range is a JSON error.
    let mut data = sample();
    data.observations[0].texel_pixels_y_x_xy[[1, 1, 0]] = f32::NAN;
    assert!(data
        .validate()
        .unwrap_err()
        .contains("two finite numbers or none"));
    data.observations[0].texel_pixels_y_x_xy[[1, 1, 0]] = f32::INFINITY;
    assert!(data
        .validate()
        .unwrap_err()
        .contains("two finite numbers or none"));
}

#[test]
fn verify_reports_a_broken_file_and_errors_on_a_missing_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.sfmr-patch.json");
    std::fs::write(&path, edited_text(&sample(), |v| v["version"] = 9.into())).unwrap();
    let (ok, errors) = verify_sfmr_patch(&path).unwrap();
    assert!(!ok);
    assert!(errors[0].contains("version 9"), "{errors:?}");
    std::fs::write(&path, "{").unwrap();
    assert!(!verify_sfmr_patch(&path).unwrap().0);
    let missing = dir.path().join("missing.sfmr-patch.json");
    assert!(matches!(
        verify_sfmr_patch(&missing),
        Err(SfmrPatchError::IoPath { .. })
    ));
    assert!(matches!(
        read_sfmr_patch(&missing),
        Err(SfmrPatchError::IoPath { .. })
    ));
}

#[test]
fn an_error_about_a_file_names_it_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("damaged.sfmr-patch.json");
    let named = path.display().to_string();
    let errors_of_readers = || {
        [
            read_sfmr_patch(&path).unwrap_err(),
            read_sfmr_patch_metadata(&path).unwrap_err(),
        ]
    };

    // What is wrong with the text is the `source` of an error with the path,
    // and is what the text alone gives, which names no file.
    let rule = edited_text(&sample(), |v| v["reference_observation"] = 99.into());
    for text in ["{bad", "{}", rule.as_str()] {
        std::fs::write(&path, text).unwrap();
        let alone = parse_sfmr_patch(text).unwrap_err().to_string();
        assert!(!alone.contains(&named), "{alone}");
        for error in errors_of_readers() {
            assert_eq!(
                error.to_string(),
                format!("Failed to read '{named}': {alone}")
            );
            assert!(
                matches!(&error, SfmrPatchError::InFile { path: p, .. } if *p == path),
                "{error:?}"
            );
        }
        // The verifier's reasons are about the path the caller gave.
        assert_eq!(verify_sfmr_patch(&path).unwrap(), (false, vec![alone]));
    }

    // Bytes that are not UTF-8 cannot be read as a text at all, and a file
    // that is not there cannot be opened.
    std::fs::write(&path, [0xff, 0xfe]).unwrap();
    let not_text = errors_of_readers();
    let not_text = not_text
        .into_iter()
        .chain([verify_sfmr_patch(&path).unwrap_err()])
        .map(|e| (e, "Failed to read file", std::io::ErrorKind::InvalidData))
        .collect::<Vec<_>>();
    std::fs::remove_file(&path).unwrap();
    let missing = errors_of_readers()
        .into_iter()
        .chain([verify_sfmr_patch(&path).unwrap_err()])
        .map(|e| (e, "Failed to open file", std::io::ErrorKind::NotFound));
    // A write into a directory that does not exist.
    let nowhere = path.join("p.sfmr-patch.json");
    let unwritten = (
        write_sfmr_patch(&nowhere, &sample()).unwrap_err(),
        "Failed to write file",
        std::io::ErrorKind::NotFound,
    );
    for (error, says, expected) in not_text.into_iter().chain(missing).chain([unwritten]) {
        let message = error.to_string();
        assert_eq!(message.matches(&named).count(), 1, "{message}");
        assert!(
            matches!(&error, SfmrPatchError::IoPath { operation, source, .. }
                if *operation == says && source.kind() == expected),
            "{error:?}"
        );
    }
}

#[test]
fn a_resolution_past_the_bound_is_refused_before_any_grid_is_sized() {
    // A few megabytes of text that names a grid of 10¹² texels: a million
    // empty bitmap rows beside a resolution of a million. Refused, rather
    // than allocated.
    let data = sample();
    let text = edited_text(&data, |v| {
        v["resolution"] = 1_000_000.into();
        v["patch_surface"] = serde_json::Value::Null;
        v["patch_bitmap_y_x_rgba"] = serde_json::Value::Array(vec!["".into(); 1_000_000]);
        for o in v["observations"].as_array_mut().unwrap() {
            o["patch_visibility_y_x"] = serde_json::Value::Null;
        }
    });
    assert!(text.len() > 2_000_000);
    assert!(invalid(&text).contains("resolution is 1000000, not an integer from 1 to 1024"));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("huge.sfmr-patch.json");
    std::fs::write(&path, &text).unwrap();
    let (ok, errors) = verify_sfmr_patch(&path).unwrap();
    assert!(
        !ok && errors[0].contains("resolution is 1000000"),
        "{errors:?}"
    );
    // Within the bound, a bitmap whose rows are the wrong length is refused
    // before the bitmap is made.
    let text = edited_text(&data, |v| v["resolution"] = 1024.into());
    assert!(invalid(&text).contains("has 4 rows, not 1024"));
    let mut big = data.clone();
    big.resolution = 0;
    assert!(big.validate().unwrap_err().contains("resolution is 0"));
}

#[test]
fn an_excluded_texel_lands_on_no_pixel() {
    let mut data = sample();
    data.observations[2].texel_pixels_y_x_xy[[0, 3, 0]] = 1.0;
    data.observations[2].texel_pixels_y_x_xy[[0, 3, 1]] = 2.0;
    assert!(data
        .validate()
        .unwrap_err()
        .contains("the texel is excluded"));
    let text = edited_text(&sample(), |v| {
        v["observations"][0]["texel_pixels_y_x_xy"][0][3] = serde_json::json!([1.0, 2.0]);
    });
    assert!(invalid(&text).contains("(0, 3)"));
}
