// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rule that each entry the format defines appears at most once, under
//! the name the metadata gives it.

use super::make_test_data;
use super::problem_in;
use crate::*;

/// Copy `src` to `dst` entry for entry, then add an entry `name` holding
/// `stored` as its stored bytes, which are not zstd unless the caller made
/// them so. The added entry leaves the content hash record as it was.
fn copy_with_extra_entry(src: &std::path::Path, dst: &std::path::Path, name: &str, stored: &[u8]) {
    use std::io::Write;
    let mut archive = zip::ZipArchive::new(std::fs::File::open(src).unwrap()).unwrap();
    let mut out = zip::ZipWriter::new(std::fs::File::create(dst).unwrap());
    for i in 0..archive.len() {
        out.raw_copy_file(archive.by_index_raw(i).unwrap()).unwrap();
    }
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    out.start_file(name, options).unwrap();
    out.write_all(stored).unwrap();
    out.finish().unwrap();
}

#[test]
fn a_second_entry_of_a_defined_stem_is_refused_and_reported() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let good = dir.join("good.sfmr");
    let mut data = make_test_data();
    data.observation_confidence = Some(ndarray::Array1::from_elem(8, 200u8));
    write_sfmr(&good, &mut data).unwrap();
    read_sfmr(&good).unwrap();
    assert_eq!(verify_sfmr(&good).unwrap(), (true, vec![]));

    // Each added beside the entry the metadata gives, which stays as written.
    let cases = [
        // Another count, beside a column its flag says the file holds.
        (
            "tracks/observation_confidence.999.uint8.zst",
            "tracks/observation_confidence.8.uint8.zst",
        ),
        // Another dtype.
        (
            "points3d/colors_rgb.5.3.uint16.zst",
            "points3d/colors_rgb.5.3.uint8.zst",
        ),
        // The full normals of a file without the patch frame.
        (
            "points3d/normals_xyz.6.3.float32.zst",
            "points3d/normals_xyz.5.3.float32.zst",
        ),
        // A count that a section's own metadata gives.
        (
            "derived/observed_depth_histogram_counts.3.64.uint32.zst",
            "derived/observed_depth_histogram_counts.3.128.uint32.zst",
        ),
        // A second entry of a stem whose name carries no count.
        ("images/names.old.json.zst", "images/names.json.zst"),
    ];
    // The message is the same whatever the entry holds, zstd or not, since
    // only the names are compared and the added entry is never decompressed.
    let zstd_payload = zstd::bulk::compress(&[0u8; 20], 3).unwrap();
    for stored in [&zstd_payload[..], b"not a zstd frame"] {
        for (name, expected) in cases {
            let bad = dir.join("bad.sfmr");
            copy_with_extra_entry(&good, &bad, name, stored);
            let message = format!(
                "{name} is present, and the metadata gives {expected} as the one entry of its \
                 stem (a file holds each entry the format defines at most once, under the name \
                 its metadata gives)"
            );
            match read_sfmr(&bad).map_err(|e| problem_in(e, &bad)) {
                Err(SfmrError::InvalidFormat(found)) => assert_eq!(found, message),
                Err(other) => panic!("{name}: expected InvalidFormat, got {other:?}"),
                Ok(_) => panic!("{name}: the reader accepted it"),
            }
            assert_eq!(verify_sfmr(&bad).unwrap(), (false, vec![message]), "{name}");
        }
    }
}

/// Copy `src` to `dst` with the entry `from` renamed `to`, holding `stored`
/// as its stored bytes where given, and its own otherwise.
fn copy_renaming(
    src: &std::path::Path,
    dst: &std::path::Path,
    from: &str,
    to: &str,
    stored: Option<&[u8]>,
) {
    use std::io::Write;
    let mut archive = zip::ZipArchive::new(std::fs::File::open(src).unwrap()).unwrap();
    let mut out = zip::ZipWriter::new(std::fs::File::create(dst).unwrap());
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let mut found = false;
    for i in 0..archive.len() {
        let entry = archive.by_index_raw(i).unwrap();
        if entry.name().unwrap() != from {
            out.raw_copy_file(entry).unwrap();
            continue;
        }
        found = true;
        match stored {
            Some(bytes) => {
                drop(entry);
                out.start_file(to, options).unwrap();
                out.write_all(bytes).unwrap();
            }
            None => out.raw_copy_file_rename(entry, to).unwrap(),
        }
    }
    assert!(found, "{from} is not in {}", src.display());
    out.finish().unwrap();
}

#[test]
fn the_only_entry_of_a_defined_stem_under_another_name_is_refused_and_reported() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let good = dir.join("good.sfmr");
    write_sfmr(&good, &mut make_test_data()).unwrap();
    read_sfmr(&good).unwrap();
    assert_eq!(verify_sfmr(&good).unwrap(), (true, vec![]));

    // Each renamed, so that no entry has the name the metadata gives.
    let cases = [
        // Another count.
        (
            "points3d/colors_rgb.5.3.uint8.zst",
            "points3d/colors_rgb.6.3.uint8.zst",
        ),
        // Another dtype.
        (
            "tracks/point_indexes.8.uint32.zst",
            "tracks/point_indexes.8.int32.zst",
        ),
    ];
    // Named by the rule rather than reported as the expected entry missing,
    // whether the renamed entry holds its own zstd bytes or bytes that are
    // not zstd.
    for stored in [None, Some(&b"not a zstd frame"[..])] {
        for (expected, name) in cases {
            let bad = dir.join("bad.sfmr");
            copy_renaming(&good, &bad, expected, name, stored);
            let message = format!(
                "{name} is present, and the metadata gives {expected} as the one entry of its \
                 stem (a file holds each entry the format defines at most once, under the name \
                 its metadata gives)"
            );
            match read_sfmr(&bad).map_err(|e| problem_in(e, &bad)) {
                Err(SfmrError::InvalidFormat(found)) => assert_eq!(found, message),
                Err(other) => panic!("{name}: expected InvalidFormat, got {other:?}"),
                Ok(_) => panic!("{name}: the reader accepted it"),
            }
            assert_eq!(verify_sfmr(&bad).unwrap(), (false, vec![message]), "{name}");
        }
    }
}
