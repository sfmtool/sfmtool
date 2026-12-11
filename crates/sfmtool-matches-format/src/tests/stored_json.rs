// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The guard on the JSON a write stores: the JSON entries of two fixed values,
//! which between them hold every JSON entry a `.matches` file can have, are
//! what this writer has always written for them (the bytes of a build without
//! `serde_json`'s `preserve_order`, before every map was sorted on write). No
//! `.matches` file is checked in to write again.

use super::cells::make_cell_test_data;
use super::{make_test_data_with_tvg, write_to_temp};
use crate::*;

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

/// `data` with maps whose keys are not handed over sorted: the feature
/// options, an option holding a nested object, and the options of the
/// clusters and cluster patches, which `json!` builds.
fn with_unsorted_options(mut data: MatchesData) -> MatchesData {
    data.metadata.workspace.contents.feature_options = object(&[
        ("peak_ratio", 0.8.into()),
        (
            "image_to_gray",
            object(&[("quantize_bits", 8.into()), ("formula", "G".into())]),
        ),
        ("domain_size_pooling", false.into()),
    ]);
    data.metadata.matching_options.insert(
        "nested".to_string(),
        object(&[("zeta", serde_json::json!([1, 2])), ("alpha", true.into())]),
    );
    data
}

/// The JSON entries of the written file, in archive order.
fn json_entries(data: &MatchesData) -> Vec<(String, String)> {
    use std::io::Read;
    let (_dir, path) = write_to_temp("stored_json", data);
    let mut archive = zip::ZipArchive::new(std::fs::File::open(&path).unwrap()).unwrap();
    let mut entries = Vec::new();
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).unwrap();
        let name = entry.name().unwrap().to_string();
        if name.ends_with(".json.zst") {
            let mut compressed = Vec::new();
            entry.read_to_end(&mut compressed).unwrap();
            let raw = zstd::stream::decode_all(&compressed[..]).unwrap();
            entries.push((name, String::from_utf8(raw).unwrap()));
        }
    }
    entries
}

fn assert_written(data: MatchesData, expected: &[(&str, &str)]) {
    let written = json_entries(&with_unsorted_options(data));
    let expected: Vec<(String, String)> = expected
        .iter()
        .map(|(name, text)| (name.to_string(), text.to_string()))
        .collect();
    assert_eq!(written, expected);
}

#[test]
fn a_file_with_pairs_and_two_view_geometries_is_written_with_the_json_it_always_was() {
    assert_written(
        make_test_data_with_tvg(),
        &[
            (
                "metadata.json.zst",
                r#"{"version":10,"matching_method":"sequential","matching_tool":"colmap","matching_tool_version":"4.02","matching_options":{"nested":{"alpha":true,"zeta":[1,2]},"overlap":10},"workspace":{"absolute_path":"/tmp/workspace","relative_path":"..","contents":{"feature_tool":"colmap","feature_type":"sift","feature_options":{"domain_size_pooling":false,"image_to_gray":{"formula":"G","quantize_bits":8},"peak_ratio":0.8},"feature_prefix_dir":"features/sift-colmap-abc123"}},"timestamp":"2026-03-29T10:00:00Z","image_count":3,"image_pair_count":2,"match_count":5,"has_two_view_geometries":true,"has_clusters":false,"has_cluster_patches":false}"#,
            ),
            ("images/metadata.json.zst", r#"{"image_count":3}"#),
            (
                "images/names.json.zst",
                r#"["frames/frame_000.jpg","frames/frame_001.jpg","frames/frame_002.jpg"]"#,
            ),
            (
                "image_pairs/metadata.json.zst",
                r#"{"image_pair_count":2,"match_count":5}"#,
            ),
            (
                "two_view_geometries/config_types.json.zst",
                r#"["calibrated","degenerate"]"#,
            ),
            (
                "two_view_geometries/metadata.json.zst",
                r#"{"image_pair_count":2,"inlier_count":3,"verification_tool":"colmap","verification_options":{"max_error":4.0,"min_num_inliers":15}}"#,
            ),
            (
                "content_hash.json.zst",
                r#"{"metadata_xxh128":"3a022758661a11691d559700cc9c21ce","images_xxh128":"7f2a4f91ebb7d32513ee48b04dfc6332","image_pairs_xxh128":"37108d1bc5644676053c4be2d2cc4626","two_view_geometries_xxh128":"5746bf46281dafdb5c70f3cf173b09df","content_xxh128":"ff17292d9f3692d58258f84c5c0a253c"}"#,
            ),
        ],
    );
}

#[test]
fn a_file_with_clusters_and_cluster_patches_with_cells_is_written_with_the_json_it_always_was() {
    assert_written(
        make_cell_test_data(),
        &[
            (
                "metadata.json.zst",
                r#"{"version":10,"matching_method":"sequential","matching_tool":"colmap","matching_tool_version":"4.02","matching_options":{"nested":{"alpha":true,"zeta":[1,2]},"overlap":10},"workspace":{"absolute_path":"/tmp/workspace","relative_path":"..","contents":{"feature_tool":"colmap","feature_type":"sift","feature_options":{"domain_size_pooling":false,"image_to_gray":{"formula":"G","quantize_bits":8},"peak_ratio":0.8},"feature_prefix_dir":"features/sift-colmap-abc123"}},"timestamp":"2026-03-29T10:00:00Z","image_count":3,"cluster_count":2,"cluster_member_count":5,"has_two_view_geometries":false,"has_clusters":true,"has_cluster_patches":true}"#,
            ),
            ("images/metadata.json.zst", r#"{"image_count":3}"#),
            (
                "images/names.json.zst",
                r#"["frames/frame_000.jpg","frames/frame_001.jpg","frames/frame_002.jpg"]"#,
            ),
            (
                "clusters/metadata.json.zst",
                r#"{"cluster_count":2,"matcher_options":{"alpha":1.2,"d":8,"min_size":2,"preset":"default"},"member_count":5}"#,
            ),
            (
                "cluster_patches/metadata.json.zst",
                r#"{"cluster_count":2,"member_cell_status_names":["fitted","refused_curvature","refused_zncc","not_attempted","refused_bound","refused_outlier"],"member_count":5,"member_status_names":["reference","kept","rejected_low_zncc","rejected_shift","duplicate_image","not_evaluated","rejected_unlocalizable","rejected_unlocalizable_refined","rejected_unlocalizable_cells"],"refine_options":{"max_shift_scales":2.0,"min_zncc":0.85,"patch_size":12.0,"resolution":15}}"#,
            ),
            (
                "content_hash.json.zst",
                r#"{"metadata_xxh128":"5a4c110c29c9e6fd1c59a1999c7e04c0","images_xxh128":"7f2a4f91ebb7d32513ee48b04dfc6332","clusters_xxh128":"98c79ed2a8a5e79c0bedea54a7d0c73a","cluster_patches_xxh128":"0d173e9fd0b840da52230df05c928535","content_xxh128":"94c237bcc7f5165b69abfb06fe9480f9"}"#,
            ),
        ],
    );
}
