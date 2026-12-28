// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `tracks/keypoints_xy`: required in a `sift_files` file from version 17,
//! absent only from a version 16 one written without it, and always carried
//! by an `embedded_patches` file, whose flag may not say otherwise.

use std::path::Path;

use sfmtool_archive_io::format_hash;

use super::problem_in;
use super::{
    as_version_before_patch_surface, decompressed_entries, make_test_data, read_json_entry_of,
    section_digest, write_restamped,
};
use crate::*;

/// Copy the `sift_files` file `src` to `dst` as a file of `version`, 16 or
/// 17, written without `tracks/keypoints_xy`: the entry left out,
/// `has_keypoints_xy` set to `has_keypoints_xy`, the patch surface keys those
/// versions do not define left out, and every hash recomputed, so that the
/// reader and the verifier judge the file by its structure alone.
fn without_keypoints(src: &Path, dst: &Path, version: u32, has_keypoints_xy: bool) {
    let entries = decompressed_entries(src);
    let stored: ContentHash = serde_json::from_slice(
        &entries
            .iter()
            .find(|(n, _)| n == "content_hash.json.zst")
            .unwrap()
            .1,
    )
    .unwrap();
    // The digest helper reproduces the stored hash of the untouched file.
    assert_eq!(
        section_digest(&entries, "tracks/").map(format_hash),
        Some(stored.tracks_xxh128),
        "section_digest does not follow the format's rule"
    );

    let mut edited: Vec<(String, Vec<u8>)> = Vec::new();
    for (name, raw) in as_version_before_patch_surface(entries, version) {
        if name.starts_with("tracks/keypoints_xy.") {
            continue;
        }
        let raw = match name.as_str() {
            "tracks/metadata.json.zst" => {
                let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
                json["has_keypoints_xy"] = serde_json::json!(has_keypoints_xy);
                serde_json::to_vec(&json).unwrap()
            }
            _ => raw,
        };
        edited.push((name, raw));
    }
    write_restamped(&edited, dst);
}

#[test]
fn the_writer_refuses_a_sift_files_value_without_keypoints() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("refused.sfmr");
    let mut data = make_test_data();
    data.keypoints_xy = None;

    let err = write_sfmr(&path, &mut data).unwrap_err();
    match &err {
        SfmrError::InvalidFormat(m) => assert!(
            m.contains("tracks/keypoints_xy") && m.contains("sift_files"),
            "{m}"
        ),
        other => panic!("expected InvalidFormat, got {other:?}"),
    }
    assert!(!path.exists(), "a refused write left a file behind");

    // The value still has a content hash, without the column, and it differs
    // from the hash of the same value with the column.
    let options = WriteOptions::default();
    let bare = content_hash_of(&mut data, &options).unwrap();
    let with = content_hash_of(&mut make_test_data(), &options).unwrap();
    assert_ne!(bare.tracks_xxh128, with.tracks_xxh128);
}

#[test]
fn a_version_17_sift_files_file_without_keypoints_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let src = dir.join("src.sfmr");
    write_sfmr(&src, &mut make_test_data()).unwrap();

    // The flag says the column is absent, and it is.
    let unflagged = dir.join("unflagged.sfmr");
    without_keypoints(&src, &unflagged, 17, false);
    assert_eq!(
        read_json_entry_of(&unflagged, "tracks/metadata.json.zst")["has_keypoints_xy"],
        serde_json::json!(false)
    );
    let expected = "a version 17 sift_files file must carry tracks/keypoints_xy";
    match read_sfmr(&unflagged)
        .map_err(|e| problem_in(e, &unflagged))
        .err()
    {
        Some(SfmrError::InvalidFormat(m)) => assert!(m.contains(expected), "{m}"),
        other => panic!("expected InvalidFormat, got {other:?}"),
    }
    let (valid, errors) = verify_sfmr(&unflagged).unwrap();
    assert!(!valid);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains(expected), "{errors:?}");

    // The flag says the column is there, and the entry is missing.
    let missing = dir.join("missing.sfmr");
    without_keypoints(&src, &missing, 17, true);
    assert!(read_sfmr(&missing).is_err());
    assert!(!matches!(verify_sfmr(&missing), Ok((true, _))));
}

#[test]
fn a_version_16_sift_files_file_without_keypoints_reads_and_verifies() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let src = dir.join("src.sfmr");
    write_sfmr(&src, &mut make_test_data()).unwrap();
    let v16 = dir.join("v16.sfmr");
    without_keypoints(&src, &v16, 16, false);

    let mut loaded = read_sfmr(&v16).unwrap();
    assert_eq!(loaded.metadata.version, 16);
    assert_eq!(loaded.metadata.feature_source, FEATURE_SOURCE_SIFT_FILES);
    assert!(loaded.feature_indexes.is_some());
    assert!(loaded.keypoints_xy.is_none());
    assert_eq!(verify_sfmr(&v16).unwrap(), (true, vec![]));

    // It is not written back at the current version until the column is
    // supplied.
    let out = dir.join("current.sfmr");
    assert!(matches!(
        write_sfmr(&out, &mut loaded),
        Err(SfmrError::InvalidFormat(_))
    ));
    assert!(!out.exists());
    loaded.keypoints_xy = make_test_data().keypoints_xy;
    write_sfmr(&out, &mut loaded).unwrap();
    let rewritten = read_sfmr(&out).unwrap();
    assert_eq!(rewritten.metadata.version, SFMR_FORMAT_VERSION);
    assert_eq!(rewritten.keypoints_xy, make_test_data().keypoints_xy);
}

#[test]
fn an_embedded_patches_file_whose_flag_says_no_keypoints_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let src = dir.join("src.sfmr");
    write_sfmr(&src, &mut super::make_embedded_test_data()).unwrap();

    // The column is the mode's observation coordinate, so the flag cannot be
    // `false` in any version: the reader refuses what the verifier reports.
    for version in [16, SFMR_FORMAT_VERSION] {
        let mut entries = decompressed_entries(&src);
        if version < PATCH_SURFACE_FORMAT_VERSION {
            entries = as_version_before_patch_surface(entries, version);
        }
        for (name, raw) in entries.iter_mut() {
            if name == "tracks/metadata.json.zst" {
                let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                json["has_keypoints_xy"] = serde_json::json!(false);
                *raw = serde_json::to_vec(&json).unwrap();
            }
        }
        let flagged = dir.join(format!("v{version}.sfmr"));
        write_restamped(&entries, &flagged);

        let expected = "has_keypoints_xy=false contradicts feature_source \"embedded_patches\"";
        match read_sfmr(&flagged)
            .map_err(|e| problem_in(e, &flagged))
            .err()
        {
            Some(SfmrError::InvalidFormat(m)) => assert!(m.contains(expected), "v{version}: {m}"),
            other => panic!("v{version}: expected InvalidFormat, got {other:?}"),
        }
        let (valid, errors) = verify_sfmr(&flagged).unwrap();
        assert!(!valid, "v{version}");
        assert_eq!(errors.len(), 1, "v{version}: {errors:?}");
        assert!(errors[0].contains(expected), "v{version}: {errors:?}");
    }
}
