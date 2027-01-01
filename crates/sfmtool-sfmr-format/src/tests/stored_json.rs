// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The guard on the bytes a write stores: every entry of the checked-in
//! `.sfmr` files written again byte for byte, and the JSON entries of a fixed
//! value with what the writer has always written for it. JSON is written with
//! the keys of every map sorted, so neither may change with the order a map
//! holds its keys in (`serde_json`'s `preserve_order`), or with any other
//! change to how JSON is spelled.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::{content_hash_json, decompressed_entries, restamped_content_hash};
use crate::*;

/// The checked-in `.sfmr` files, in path order.
fn test_data_sfmr_files() -> Vec<PathBuf> {
    let images = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test-data/images");
    let mut files = Vec::new();
    for dataset in std::fs::read_dir(&images).unwrap() {
        for entry in std::fs::read_dir(dataset.unwrap().path()).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "sfmr") {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// `text` with `from` replaced by `to`, where `from` occurs exactly once.
fn replace_once(text: &str, from: &str, to: &str, what: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "{what}: {text}");
    text.replacen(from, to, 1)
}

/// Replace the text of the entry `name` by what `f` makes of it.
fn edit(entries: &mut BTreeMap<String, Vec<u8>>, name: &str, f: impl Fn(&str) -> String) {
    let text = String::from_utf8(entries[name].clone()).unwrap();
    entries.insert(name.to_string(), f(&text).into_bytes());
}

/// `entries` of a file this build wrote, edited as text into what a writer
/// of `version` wrote for the same value: the version in `metadata.json`,
/// without the patch parents, which no version before 23 holds, which is all
/// version 22 differs by, and, for a version before 19, without the
/// `colour_model/` section, which those versions do not define,
/// the distances under `measurements/distance/` with their number named
/// `distance_measurement_count`, and, for a file without a patch surface,
/// without the two patch surface keys of `points3d/metadata.json`, which
/// versions 16 and 17 do not define. Edited as text rather than parsed and
/// written again, so that the edit itself spells nothing.
fn as_written_at(entries: &mut BTreeMap<String, Vec<u8>>, version: u32) {
    if version == SFMR_FORMAT_VERSION {
        return;
    }
    entries.retain(|name, _| !name.starts_with("points3d/patch_parent_point_indexes."));
    edit(entries, "metadata.json.zst", |text| {
        let current = format!("{{\"version\":{SFMR_FORMAT_VERSION},");
        replace_once(
            text,
            &current,
            &format!("{{\"version\":{version},"),
            "version",
        )
    });
    if version == 22 {
        return;
    }
    assert!(version < COLOUR_MODEL_FORMAT_VERSION, "version {version}");
    entries.retain(|name, _| !name.starts_with("colour_model/"));
    if entries.contains_key("annotations/distance/metadata.json.zst") {
        for name in [
            "metadata.json.zst",
            "annotations/distance/metadata.json.zst",
        ] {
            edit(entries, name, |text| {
                replace_once(
                    text,
                    "\"annotation_distance_count\":",
                    "\"distance_measurement_count\":",
                    name,
                )
            });
        }
        *entries = std::mem::take(entries)
            .into_iter()
            .map(|(name, raw)| {
                let name = name.replace("annotations/distance/", "measurements/distance/");
                (name, raw)
            })
            .collect();
    }
    if version >= PATCH_SURFACE_FORMAT_VERSION {
        return;
    }
    edit(entries, "points3d/metadata.json.zst", |text| {
        let text = replace_once(
            text,
            "\"has_patch_surface\":false,",
            "",
            "has_patch_surface",
        );
        replace_once(
            &text,
            "\"patch_surface_resolution\":null,",
            "",
            "resolution",
        )
    });
}

#[test]
fn every_checked_in_file_is_written_again_with_the_same_bytes() {
    let files = test_data_sfmr_files();
    assert!(files.len() >= 9, "found only {files:?}");
    let dir = tempfile::tempdir().unwrap();
    // Which of the JSON objects a format stores the files hold between them,
    // so that a file set that stopped holding one shows here.
    let mut held = BTreeMap::<&str, bool>::new();
    for path in &files {
        let stored: BTreeMap<String, Vec<u8>> = decompressed_entries(path).into_iter().collect();
        let mut data = read_sfmr(path).unwrap();
        let out = dir.path().join(path.file_name().unwrap());
        write_sfmr(&out, &mut data).unwrap();
        let mut written: BTreeMap<String, Vec<u8>> =
            decompressed_entries(&out).into_iter().collect();

        // A checked-in file older than this build's version differs from the
        // write only where the version does.
        let metadata: serde_json::Value =
            serde_json::from_slice(&stored["metadata.json.zst"]).unwrap();
        as_written_at(&mut written, metadata["version"].as_u64().unwrap() as u32);
        let hashes = restamped_content_hash(&written.clone().into_iter().collect::<Vec<_>>());
        written.insert(
            "content_hash.json.zst".to_string(),
            content_hash_json(&hashes),
        );

        assert_eq!(
            stored.keys().collect::<Vec<_>>(),
            written.keys().collect::<Vec<_>>(),
            "{}",
            path.display()
        );
        for (name, bytes) in &stored {
            // The moment of writing, which no hash covers.
            if name == "written.json.zst" {
                continue;
            }
            assert!(
                written[name] == *bytes,
                "{} {name}:\nstored:  {}\nwritten: {}",
                path.display(),
                String::from_utf8_lossy(bytes),
                String::from_utf8_lossy(&written[name]),
            );
        }

        let text = |name: &str| String::from_utf8_lossy(&stored[name]).into_owned();
        for (what, entry, key) in [
            (
                "feature_options",
                "metadata.json.zst",
                "\"feature_options\":{\"",
            ),
            ("tool_options", "metadata.json.zst", "\"tool_options\":{\""),
            (
                "camera parameters",
                "cameras/metadata.json.zst",
                "\"parameters\":{\"",
            ),
            (
                "image_to_gray",
                "images/metadata.json.zst",
                "\"image_to_gray\":{\"",
            ),
            (
                "observation_reading_options",
                "tracks/metadata.json.zst",
                "\"observation_reading_options\":{\"",
            ),
            ("rigs", "rigs/metadata.json.zst", "\"sensor_count\""),
            ("frames", "frames/metadata.json.zst", "\"frame_count\""),
            (
                "distances of an older file",
                "measurements/distance/metadata.json.zst",
                "\"distance_measurement_count\"",
            ),
        ] {
            *held.entry(what).or_default() |=
                stored.contains_key(entry) && text(entry).contains(key);
        }
    }
    let missing: Vec<_> = held.iter().filter(|(_, h)| !**h).map(|(w, _)| w).collect();
    assert!(missing.is_empty(), "no checked-in file holds {missing:?}");
}

/// A JSON object with its keys handed over in the order given, as a map that
/// keeps insertion order holds them.
fn object(entries: &[(&str, serde_json::Value)]) -> serde_json::Value {
    serde_json::Value::Object(
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
    )
}

/// The entries of the fixed value the test leaves out: the moment of writing,
/// and the depth statistics, which hold the floating-point results of the
/// write's own projections, and the hashes over them. None of them holds a
/// map.
const UNGUARDED: &[&str] = &[
    "written.json.zst",
    "derived/depth_statistics.json.zst",
    "content_hash.json.zst",
];

/// The JSON entries a write of the fixed value below stores, as this writer
/// has always written them (the bytes of a build without `preserve_order`,
/// before every map was sorted on write). Together with the checked-in files
/// above they hold every JSON entry a `sift_files` and an `embedded_patches`
/// file can have.
const FIXED_VALUE_JSON: &[(&str, &str)] = &[
    (
        "metadata.json.zst",
        r#"{"version":23,"operation":"sfm_solve","tool":"colmap","tool_version":"3.10","tool_options":{"nested":{"alpha":null,"zeta":[{"a":2,"b":1}]}},"workspace":{"absolute_path":"/tmp/workspace","relative_path":"..","contents":{"feature_tool":"colmap","feature_type":"sift","feature_options":{"domain_size_pooling":false,"image_to_gray":{"formula":"G","quantize_bits":8},"peak_ratio":0.8},"feature_prefix_dir":""}},"image_count":3,"point_count":5,"infinity_point_count":0,"observation_count":8,"camera_count":1,"feature_source":"sift_files"}"#,
    ),
    (
        "cameras/metadata.json.zst",
        r#"[{"model":"PINHOLE","width":1920,"height":1080,"parameters":{"focal_length_x":1000.0,"focal_length_y":1000.0,"principal_point_x":960.0,"principal_point_y":540.0}}]"#,
    ),
    (
        "images/metadata.json.zst",
        r#"{"has_thumbnails":true,"image_count":3,"image_to_gray":{"formula":"G","quantize_bits":8},"thumbnail_size":128}"#,
    ),
    (
        "images/names.json.zst",
        r#"["frame_001.jpg","frame_002.jpg","frame_003.jpg"]"#,
    ),
    (
        "points3d/metadata.json.zst",
        r#"{"has_normal_confidence":false,"has_normals":true,"has_patch_bitmaps":true,"has_patch_surface":true,"has_point_constraints":false,"has_uv_frames":true,"patch_bitmap_resolution":4,"patch_height_coding":{"excluded":"a texel holding excluded_code is not part of the patch and has no height","excluded_code":-128,"formula":"height = code * (32 + abs(code)) / 20193 as a real number, for each code from -127 to 127","unit":"patch half-extents sqrt(|cross(u, v)|), measured from the flat patch square along the patch normal normalize(cross(u, v)), where u and v are the point's rows of patch_u_halfvec_xyz and patch_v_halfvec_xyz"},"patch_surface_resolution":4,"patch_surface_status_names":["unmeasured","measured"],"point_count":5}"#,
    ),
    (
        "tracks/metadata.json.zst",
        r#"{"has_feature_indexes":true,"has_keypoints_xy":true,"has_observation_confidence":false,"observation_count":8,"patch_visibility_coding":{"bit_index":"bit i of an observation's row is texel (y, x) of its point's patch, i = y * patch_surface_resolution + x","bit_order":"bit i is bit (i mod 8) of byte floor(i / 8) of the row, bit 0 the least significant","meaning":"1 where the observation's photograph shows the patch's surface at the texel, 0 elsewhere and at every excluded texel","padding":"the bits of the last byte of a row after the last texel are 0"}}"#,
    ),
    (
        "colour_model/metadata.json.zst",
        r#"{"applied_to":{"keypoints":false,"observation_readings":false,"patch_bitmaps":false,"visibility_bits":false},"calibration":{"state":"not_calibrated"},"camera_count":1,"camera_response_status_names":["not_calibrated","calibrated"],"image_count":3,"image_status_names":["not_calibrated","calibrated"],"model":{"apply":"L_common = L / 2^(exposure_offset + channel_offset + log2_vignetting + log2_response), per channel, with the exposure_offset and channel_offset of the pixel's image, the log2_vignetting of that image's camera at the pixel and the log2_response of that camera at the pixel's three stored values","clipped":"a calibration leaves out of its fit every sample with a photograph pixel of 255 in any channel under the sample's footprint","decode":"L = v / 12.92 where v <= 0.04045, else ((v + 0.055) / 1.055)^2.4, with v = S / 255 and S the stored 8-bit value, per channel","recentring":"a joint calibration leaves the mean exposure_offset 0 and the mean channel_offset 0 per channel over the calibrated images of each connected set; a later change that calibrates, adds or removes images changes no other record, so the means over the calibrated images of a file need not be 0","stages":[{"definition":"exposure_offset: stops by which the image is brighter than the common colour space","name":"exposure","scope":"image"},{"definition":"channel_offset per R, G, B, in stops, summing to 0 over the three channels","name":"channel_offsets","scope":"image"},{"definition":"log2_vignetting = a1*p^2 + a2*p^4 + a3*p^6 per channel, p = min(r, covered_radius), r the distance of the pixel position from the image centre (width / 2, height / 2) divided by the centre-to-corner distance, the centre of the pixel at column x and row y at (x + 0.5, y + 0.5), covered_radius per camera","name":"vignetting","scope":"camera"},{"definition":"log2_response = b*q^2, the same for R, G and B, q = max(min(m, covered_level) - 128, 0) / 127, m the largest of the pixel's three stored 8-bit values, covered_level per camera","name":"response","scope":"camera"}]},"point_view_direction_status_names":["not_fitted","fitted"]}"#,
    ),
];

#[test]
fn a_fixed_value_is_written_with_the_json_it_always_was() {
    let mut data = super::patch_surface::surfaced_test_data();
    let gray = object(&[("quantize_bits", 8.into()), ("formula", "G".into())]);
    data.metadata.workspace.contents.feature_options = object(&[
        ("peak_ratio", 0.8.into()),
        ("image_to_gray", gray.clone()),
        ("domain_size_pooling", false.into()),
    ]);
    data.metadata.tool_options.insert(
        "nested".to_string(),
        object(&[
            (
                "zeta",
                serde_json::json!([object(&[("b", 1.into()), ("a", 2.into())])]),
            ),
            ("alpha", serde_json::Value::Null),
        ]),
    );
    data.image_readings.as_mut().unwrap().image_to_gray = gray;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed.sfmr");
    write_sfmr(&path, &mut data).unwrap();

    let written: Vec<(String, String)> = decompressed_entries(&path)
        .into_iter()
        .filter(|(name, _)| name.ends_with(".json.zst") && !UNGUARDED.contains(&name.as_str()))
        .map(|(name, raw)| (name, String::from_utf8(raw).unwrap()))
        .collect();
    let expected: Vec<(String, String)> = FIXED_VALUE_JSON
        .iter()
        .map(|(name, text)| (name.to_string(), text.to_string()))
        .collect();
    assert_eq!(written, expected);
}
