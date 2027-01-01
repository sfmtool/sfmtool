// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The distances of a file of version 17 to 21, which stores them in a
//! section of their own, `measurements/`: such a file reads, verifies against
//! its own hashes and rules, and gives the distances it gave; and no version
//! holds any part of the other layout.

use std::io::Write;
use std::path::Path;

use sfmtool_archive_io::{format_hash, read_zst_entry};

use super::super::colour_model::{as_version_19, as_version_20};
use super::super::{
    archive_names, decompressed_entries, every_reader_error, make_test_data, read_json_entry_of,
    relabel_version, rewrite_as_version_before_patch_surface, rewrite_entries, section_digest,
    with_distances_in_measurements, write_restamped,
};
use super::distance::sample_distances;
use super::{assert_read_and_verify_refuse, sample_edges};
use crate::*;

/// Write `data` to `path` as a writer of `version`, 17 to 21, wrote it: the
/// distances in `measurements/`, and none of the entries and keys that later
/// versions brought.
fn write_as_version(path: &Path, data: &mut SfmrData, version: u32) {
    let dir = tempfile::tempdir().unwrap();
    let current = dir.path().join("current.sfmr");
    write_sfmr(&current, data).unwrap();
    if version < PATCH_SURFACE_FORMAT_VERSION {
        rewrite_as_version_before_patch_surface(&current, path, version);
        return;
    }
    let entries = decompressed_entries(&current);
    let entries = match version {
        19 => as_version_19(entries),
        20 => as_version_20(entries),
        _ => {
            let relabelled = dir.path().join("relabelled.sfmr");
            relabel_version(&current, &relabelled, version.into());
            decompressed_entries(&relabelled)
        }
    };
    write_restamped(&with_distances_in_measurements(entries), path);
}

/// The data of the fixture with five distances, and two edges where `version`
/// has edges.
fn data_of_version(version: u32) -> SfmrData {
    let mut data = make_test_data();
    data.annotations.distance = Some(sample_distances(5));
    if version >= ANNOTATIONS_FORMAT_VERSION {
        data.annotations.edge = Some(sample_edges());
    }
    data
}

/// Every version that keeps the distances in `measurements/`.
const VERSIONS: std::ops::Range<u32> =
    MEASUREMENTS_FORMAT_VERSION..ANNOTATION_DISTANCE_FORMAT_VERSION;

#[test]
fn a_file_of_each_older_version_reads_verifies_and_saves_with_the_same_distances() {
    let tmp = tempfile::tempdir().unwrap();
    let old = tmp.path().join("old.sfmr");
    let saved = tmp.path().join("saved.sfmr");
    let direct = tmp.path().join("direct.sfmr");
    assert_eq!(VERSIONS, 17..22);
    for version in VERSIONS {
        let expected = data_of_version(version).annotations;
        write_as_version(&old, &mut data_of_version(version), version);
        let names = archive_names(&old);
        let under = |prefix: &str| names.iter().filter(|n| n.starts_with(prefix)).count();
        assert_eq!(under("measurements/distance/"), 6, "version {version}");
        assert_eq!(under("annotations/distance/"), 0, "version {version}");
        let metadata = read_json_entry_of(&old, "metadata.json.zst");
        assert_eq!(metadata["version"], version);
        assert_eq!(metadata["distance_measurement_count"], 5);
        assert!(metadata.get("annotation_distance_count").is_none());
        let hashes = read_json_entry_of(&old, "content_hash.json.zst");
        assert!(hashes.get("measurements_xxh128").is_some());
        assert_eq!(
            hashes.get("annotations_xxh128").is_some(),
            version >= ANNOTATIONS_FORMAT_VERSION
        );

        for (reader, error) in every_reader_error(&old) {
            assert!(error.is_none(), "version {version}: {reader}: {error:?}");
        }
        assert_eq!(
            read_sfmr_metadata(&old).unwrap().annotation_distance_count,
            Some(5)
        );
        assert_eq!(verify_sfmr(&old).unwrap(), (true, vec![]), "{version}");
        let mut loaded = read_sfmr(&old).unwrap();
        assert_eq!(loaded.metadata.version, version);
        assert_eq!(loaded.metadata.annotation_distance_count, Some(5));
        assert_eq!(loaded.annotations, expected, "version {version}");

        // Saved, the file is what a write of the same annotations gives.
        let old_hash = loaded.content_hash.content_xxh128.clone();
        write_sfmr(&saved, &mut loaded).unwrap();
        write_sfmr(&direct, &mut data_of_version(version)).unwrap();
        let section = |path: &Path| -> Vec<(String, Vec<u8>)> {
            decompressed_entries(path)
                .into_iter()
                .filter(|(n, _)| n.starts_with("annotations/") || n.starts_with("measurements/"))
                .collect()
        };
        assert_eq!(section(&saved), section(&direct), "version {version}");
        let distances = section(&saved)
            .iter()
            .filter(|(n, _)| n.starts_with("annotations/distance/"))
            .count();
        assert_eq!(distances, 6);
        assert_eq!(
            read_sfmr_metadata(&saved).unwrap().version,
            SFMR_FORMAT_VERSION
        );
        assert_eq!(verify_sfmr(&saved).unwrap(), (true, vec![]));
        assert_ne!(
            read_sfmr_content_hash(&saved).unwrap().content_xxh128,
            old_hash
        );
        assert_eq!(read_sfmr(&saved).unwrap().annotations, expected);
    }
}

/// The checked-in file with distances is a version 17 file, and stays one: it
/// gives its three tape-measured distances, and saves in the current layout.
#[test]
fn the_checked_in_file_with_measurements_reads_and_saves_its_distances() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/images/seattle_backyard/seattle_backyard_ground_truth_v01.sfmr");
    assert!(archive_names(&path)
        .iter()
        .any(|name| name.starts_with("measurements/distance/")));
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
    let mut loaded = read_sfmr(&path).unwrap();
    assert!(loaded.metadata.version < ANNOTATION_DISTANCE_FORMAT_VERSION);
    let annotations = loaded.annotations.clone();
    let distance = annotations.distance.as_ref().unwrap();
    assert_eq!(distance.distances.to_vec(), [25.0, 11.75, 16.5]);
    assert_eq!(distance.units.to_vec(), [LENGTH_UNIT_IN; 3]);
    assert_eq!(
        distance.labels,
        ["arc width", "arc height", "knot distance"]
    );
    assert_eq!(distance.image_indexes.iter().collect::<Vec<_>>(), [&18; 6]);

    let saved = tempfile::tempdir().unwrap();
    let saved = saved.path().join("saved.sfmr");
    write_sfmr(&saved, &mut loaded).unwrap();
    assert_eq!(verify_sfmr(&saved).unwrap(), (true, vec![]));
    assert_eq!(read_sfmr(&saved).unwrap().annotations, annotations);
    assert!(archive_names(&saved)
        .iter()
        .all(|name| !name.starts_with("measurements/")));
}

/// The one section hash covers both kinds: the distances' entries and then the
/// edges', and a change to either changes it.
#[test]
fn one_hash_covers_both_kinds_of_annotation() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("both.sfmr");
    write_sfmr(&path, &mut data_of_version(SFMR_FORMAT_VERSION)).unwrap();
    let entries = decompressed_entries(&path);
    let both = read_sfmr_content_hash(&path).unwrap().annotations_xxh128;
    assert_eq!(
        both,
        section_digest(&entries, "annotations/").map(format_hash)
    );
    for kind in ["annotations/distance/", "annotations/edge/"] {
        assert_ne!(both, section_digest(&entries, kind).map(format_hash));
        // A changed label of the kind, its stored hashes left as they are.
        let bad = tmp.path().join("bad.sfmr");
        let labels = format!("{kind}labels.json.zst");
        rewrite_entries(&path, &bad, |name, raw| {
            (name == labels).then(|| {
                let mut json: Vec<String> = serde_json::from_slice(raw).unwrap();
                json[0].push('!');
                serde_json::to_vec(&json).unwrap()
            })
        });
        let (valid, errors) = verify_sfmr(&bad).unwrap();
        assert!(!valid);
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert!(
            errors[0].starts_with("Annotations hash mismatch"),
            "{errors:?}"
        );
        assert!(
            errors[1].starts_with("Overall content hash mismatch"),
            "{errors:?}"
        );
    }
}

/// The verifier checks a version 21 file's distances against the hash and the
/// names that file has.
#[test]
fn an_older_file_is_checked_by_its_own_hash_and_named_by_its_own_entries() {
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    let bad = tmp.path().join("bad.sfmr");
    write_as_version(&good, &mut data_of_version(21), 21);

    let change_label = |name: &str, raw: &[u8]| {
        (name == "measurements/distance/labels.json.zst").then(|| {
            let mut json: Vec<String> = serde_json::from_slice(raw).unwrap();
            json[0].push('!');
            serde_json::to_vec(&json).unwrap()
        })
    };
    rewrite_entries(&good, &bad, change_label);
    let (_, errors) = verify_sfmr(&bad).unwrap();
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors[0].starts_with("Measurements hash mismatch"),
        "{errors:?}"
    );

    type Edit = fn(&str, &[u8]) -> Option<Vec<u8>>;
    fn json(raw: &[u8], f: impl Fn(&mut serde_json::Value)) -> Vec<u8> {
        let mut json = serde_json::from_slice(raw).unwrap();
        f(&mut json);
        serde_json::to_vec(&json).unwrap()
    }
    let cases: [(&str, Edit, &str); 7] = [
        (
            "a distance of zero",
            |name, raw| {
                (name == "measurements/distance/distances.5.float32.zst").then(|| {
                    let mut out = raw.to_vec();
                    out[0..4].copy_from_slice(&0.0f32.to_le_bytes());
                    out
                })
            },
            "measurements/distance/distances row 0 is 0",
        ),
        (
            "an empty label",
            |name, raw| {
                (name == "measurements/distance/labels.json.zst")
                    .then(|| json(raw, |j| j[2] = "".into()))
            },
            "measurements/distance/labels row 2 is \"\"",
        ),
        (
            "a unit legend that names no unit",
            |name, raw| {
                (name == "measurements/distance/metadata.json.zst")
                    .then(|| json(raw, |j| j["unit_names"] = "mm".into()))
            },
            "measurements/distance/metadata.json's unit_names",
        ),
        (
            "a unit code past the legend",
            |name, _| {
                (name == "measurements/distance/units.5.uint8.zst").then(|| vec![9, 0, 0, 0, 0])
            },
            "measurements/distance/units row 0 is 9",
        ),
        (
            "the kind's own count under the current name",
            |name, raw| {
                (name == "measurements/distance/metadata.json.zst").then(|| {
                    json(raw, |j| {
                        let map = j.as_object_mut().unwrap();
                        let count = map.remove("distance_measurement_count").unwrap();
                        map.insert("annotation_distance_count".into(), count);
                    })
                })
            },
            "measurements/distance/metadata.json.zst has no u32 distance_measurement_count",
        ),
        (
            "a top-level count that disagrees",
            |name, raw| {
                (name == "metadata.json.zst")
                    .then(|| json(raw, |j| j["distance_measurement_count"] = 7.into()))
            },
            "distance_measurement_count (5) doesn't match top-level metadata \
             distance_measurement_count (7)",
        ),
        (
            "a top-level count of zero",
            |name, raw| {
                (name == "metadata.json.zst")
                    .then(|| json(raw, |j| j["distance_measurement_count"] = 0.into()))
            },
            "metadata.json.zst distance_measurement_count must be >= 1 when present",
        ),
    ];
    for (what, edit, message) in cases {
        let entries: Vec<(String, Vec<u8>)> = decompressed_entries(&good)
            .into_iter()
            .map(|(name, raw)| {
                let raw = edit(&name, &raw).unwrap_or(raw);
                (name, raw)
            })
            .collect();
        write_restamped(&entries, &bad);
        assert_read_and_verify_refuse(&bad, what, message);
    }

    // The section and its hash are present together or not at all.
    let edit_hashes = |src: &Path, edit: fn(&mut serde_json::Map<String, serde_json::Value>)| {
        rewrite_entries(src, &bad, |name, raw| {
            (name == "content_hash.json.zst")
                .then(|| json(raw, |j| edit(j.as_object_mut().unwrap())))
        });
        let error = read_sfmr_content_hash(&bad).unwrap_err().to_string();
        assert!(
            error.contains(
                "carries measurements_xxh128 exactly when metadata.json.zst carries a \
                 measurement count (distance_measurement_count)"
            ),
            "{error}"
        );
    };
    edit_hashes(&good, |hashes| {
        hashes.remove("measurements_xxh128");
    });
    assert_read_and_verify_refuse(
        &bad,
        "the section without its hash",
        "the measurements/ section is present, but content_hash.json.zst has no \
         measurements_xxh128",
    );
    let mut edges_alone = data_of_version(21);
    edges_alone.annotations.distance = None;
    let without = tmp.path().join("without.sfmr");
    write_as_version(&without, &mut edges_alone, 21);
    edit_hashes(&without, |hashes| {
        hashes.insert("measurements_xxh128".into(), "0".repeat(32).into());
    });
    assert_read_and_verify_refuse(
        &bad,
        "the hash without the section",
        "sets measurements_xxh128, but the file has no measurements/ section",
    );
}

/// Each part of one layout (the top-level count, the entries, the hash key)
/// is refused, alone, in a file of the other layout's versions.
#[test]
fn neither_layout_is_accepted_in_a_version_of_the_other() {
    let tmp = tempfile::tempdir().unwrap();
    let plain = tmp.path().join("plain.sfmr");
    let bad = tmp.path().join("bad.sfmr");
    let set = |entry: &'static str, key: &'static str, value: serde_json::Value| {
        rewrite_entries(&plain, &bad, |name, raw| {
            (name == entry).then(|| {
                let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                json[key] = value.clone();
                serde_json::to_vec(&json).unwrap()
            })
        });
    };
    let refused_by_every_reader = |what: &str, message: &str| {
        for (reader, error) in every_reader_error(&bad) {
            let error = error.map(|e| e.to_string()).unwrap_or_default();
            assert!(error.contains(message), "{what}: {reader} gave {error:?}");
        }
        assert_read_and_verify_refuse(&bad, what, message);
    };

    // The old layout in the current version.
    write_sfmr(&plain, &mut make_test_data()).unwrap();
    set("metadata.json.zst", "distance_measurement_count", 5.into());
    refused_by_every_reader(
        "the old count",
        "version 23 .sfmr file must not carry distance_measurement_count (version 22 names it \
         annotation_distance_count)",
    );
    for entry in [
        "measurements/distance/labels.json.zst",
        "measurements/other.json.zst",
    ] {
        rebuild_archive(
            &plain,
            &bad,
            |n, raw| Some((n.into(), raw)),
            &[(entry, b"[]")],
        );
        refused_by_every_reader(
            "an old entry",
            "version 23 .sfmr file must not carry measurements/ entries (version 22 stores \
             distances under annotations/distance/)",
        );
    }
    let zeros: serde_json::Value = "0".repeat(32).into();
    set("content_hash.json.zst", "measurements_xxh128", zeros);
    let message = "version 23 .sfmr file must not carry measurements_xxh128 (from version 22 on, \
                   annotations_xxh128 covers the distances)";
    assert_read_and_verify_refuse(&bad, "the old hash", message);
    let error = read_sfmr_content_hash(&bad).unwrap_err().to_string();
    assert!(error.contains(message), "{error}");

    // The whole old layout, relabelled as the current version.
    let old = tmp.path().join("old.sfmr");
    write_as_version(&old, &mut data_of_version(21), 21);
    relabel_version(&old, &bad, SFMR_FORMAT_VERSION.into());
    refused_by_every_reader(
        "the old layout",
        "must not carry distance_measurement_count",
    );

    // The current layout in each older version.
    for version in VERSIONS {
        write_as_version(&plain, &mut make_test_data(), version);
        set("metadata.json.zst", "annotation_distance_count", 5.into());
        refused_by_every_reader(
            "the new count",
            &format!(
                "version {version} .sfmr file must not carry annotation_distance_count \
                 (introduced in version 22)"
            ),
        );
        let entry = "annotations/distance/labels.json.zst";
        rebuild_archive(
            &plain,
            &bad,
            |n, raw| Some((n.into(), raw)),
            &[(entry, b"[]")],
        );
        let (prefix, since) = if version < ANNOTATIONS_FORMAT_VERSION {
            ("annotations/", 21)
        } else {
            ("annotations/distance/", 22)
        };
        refused_by_every_reader(
            "a new entry",
            &format!(
                "version {version} .sfmr file must not carry {prefix} entries (introduced in \
                 version {since})"
            ),
        );
    }
}

/// A version 21 file of a value with no annotation and the current one differ
/// in the version `metadata.json` states and in the hashes that follow from
/// it, and in nothing else.
#[test]
fn a_file_without_annotations_changes_only_its_version() {
    let tmp = tempfile::tempdir().unwrap();
    let old = tmp.path().join("old.sfmr");
    let saved = tmp.path().join("saved.sfmr");
    write_as_version(&old, &mut make_test_data(), 21);
    write_sfmr(&saved, &mut read_sfmr(&old).unwrap()).unwrap();
    let (before, after) = (decompressed_entries(&old), decompressed_entries(&saved));
    assert_eq!(before.len(), after.len());
    let mut differing = Vec::new();
    for ((name, a), (other, b)) in before.iter().zip(&after) {
        assert_eq!(name, other);
        if a == b || name == "written.json.zst" {
            continue;
        }
        let (a, b): (serde_json::Value, serde_json::Value) = (
            serde_json::from_slice(a).unwrap(),
            serde_json::from_slice(b).unwrap(),
        );
        let keys = |v: &serde_json::Value| -> Vec<String> {
            v.as_object().unwrap().keys().cloned().collect()
        };
        assert_eq!(keys(&a), keys(&b), "{name}");
        for key in keys(&a) {
            if a[&key] != b[&key] {
                differing.push(format!("{name}: {key}"));
            }
        }
    }
    assert_eq!(
        differing,
        [
            "metadata.json.zst: version",
            "content_hash.json.zst: metadata_xxh128",
            "content_hash.json.zst: content_xxh128",
        ]
    );
}

#[test]
fn version_16_reads_and_verifies_without_distances_and_refuses_them() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();

    // A valid version 16 file (no measurements) reads, verifies, and rewrites
    // at the current version.
    let current_plain = dir.join("current_plain.sfmr");
    let v16_plain = dir.join("v16_plain.sfmr");
    write_sfmr(&current_plain, &mut make_test_data()).unwrap();
    rewrite_as_version_before_patch_surface(&current_plain, &v16_plain, 16);

    assert_eq!(read_sfmr_metadata(&v16_plain).unwrap().version, 16);
    assert_eq!(read_sfmr_image_names(&v16_plain).unwrap().0.version, 16);
    assert!(read_sfmr_content_hash(&v16_plain).is_ok());
    let mut loaded = read_sfmr(&v16_plain).unwrap();
    assert_eq!(loaded.metadata.version, 16);
    assert!(loaded.metadata.annotation_distance_count.is_none());
    assert!(loaded.annotations.is_empty());
    assert_eq!(verify_sfmr(&v16_plain).unwrap(), (true, vec![]));

    // Writing what was read produces the current version.
    let upgraded = dir.join("upgraded.sfmr");
    write_sfmr(&upgraded, &mut loaded).unwrap();
    assert_eq!(
        read_sfmr_metadata(&upgraded).unwrap().version,
        SFMR_FORMAT_VERSION
    );
    assert_eq!(verify_sfmr(&upgraded).unwrap(), (true, vec![]));

    // 1. A version 16 file carrying distances, stored as versions 17 to 21
    //    store them, is refused by every reader and by verify_sfmr.
    let with_distances = dir.join("with_distances.sfmr");
    let mut data = make_test_data();
    data.annotations.distance = Some(sample_distances(2));
    write_sfmr(&with_distances, &mut data).unwrap();

    let v16_with_all = dir.join("v16_with_all.sfmr");
    relabel_version(&with_distances, &v16_with_all, 16);
    assert!(read_sfmr(&v16_with_all)
        .err()
        .unwrap()
        .to_string()
        .contains("must not carry distance_measurement_count"));
    assert!(read_sfmr_metadata(&v16_with_all).is_err());
    assert!(read_sfmr_image_names(&v16_with_all).is_err());
    assert!(read_sfmr_content_hash(&v16_with_all).is_err());
    let (valid, errors) = verify_sfmr(&v16_with_all).unwrap();
    assert!(
        !valid
            && errors
                .iter()
                .any(|e| e.contains("must not carry distance_measurement_count")),
        "{errors:?}"
    );

    // 2. A version 16 file carrying measurements_xxh128 alone is refused.
    let v16_with_hash = dir.join("v16_with_hash.sfmr");
    rewrite_entries(&v16_plain, &v16_with_hash, |name, raw| {
        (name == "content_hash.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            json["measurements_xxh128"] = serde_json::json!("0".repeat(32));
            serde_json::to_vec(&json).unwrap()
        })
    });
    assert!(read_sfmr(&v16_with_hash)
        .err()
        .unwrap()
        .to_string()
        .contains("must not carry measurements_xxh128"));
    assert!(read_sfmr_content_hash(&v16_with_hash).is_err());
    let (valid, errors) = verify_sfmr(&v16_with_hash).unwrap();
    assert!(
        !valid
            && errors
                .iter()
                .any(|e| e.contains("must not carry measurements_xxh128")),
        "{errors:?}"
    );

    // 3. A version 16 file carrying a measurements/ entry without distance_measurement_count or
    //    measurements_xxh128 is refused by every reader and by verify_sfmr.
    let v16_with_entry = dir.join("v16_with_entry.sfmr");
    {
        let mut archive = zip::ZipArchive::new(std::fs::File::open(&v16_plain).unwrap()).unwrap();
        let mut out = zip::ZipWriter::new(std::fs::File::create(&v16_with_entry).unwrap());
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        for i in 0..archive.len() {
            let entry = archive.by_index_raw(i).unwrap();
            out.raw_copy_file(entry).unwrap();
        }
        out.start_file("measurements/distance/metadata.json.zst", stored)
            .unwrap();
        out.write_all(
            &zstd::bulk::compress(br#"{"distance_measurement_count":1,"unit_names":["m"]}"#, 3)
                .unwrap(),
        )
        .unwrap();
        out.finish().unwrap();
    }
    assert!(read_sfmr(&v16_with_entry)
        .err()
        .unwrap()
        .to_string()
        .contains("must not carry measurements/ entries"));
    assert!(read_sfmr_metadata(&v16_with_entry).is_err());
    assert!(read_sfmr_image_names(&v16_with_entry).is_err());
    assert!(read_sfmr_content_hash(&v16_with_entry).is_err());
    let (valid, errors) = verify_sfmr(&v16_with_entry).unwrap();
    assert!(
        !valid
            && errors
                .iter()
                .any(|e| e.contains("must not carry measurements/ entries")),
        "{errors:?}"
    );
}

/// Copy `src` to `dst` with each entry passed through `edit`, which returns the
/// entry's new name and decompressed bytes, or `None` to drop it; then add
/// `extra` entries.
fn rebuild_archive(
    src: &Path,
    dst: &Path,
    edit: impl Fn(&str, Vec<u8>) -> Option<(String, Vec<u8>)>,
    extra: &[(&str, &[u8])],
) {
    let mut archive = zip::ZipArchive::new(std::fs::File::open(src).unwrap()).unwrap();
    let names: Vec<String> = archive.file_names().map(|n| n.unwrap().into()).collect();
    let mut out = zip::ZipWriter::new(std::fs::File::create(dst).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let mut add = |name: &str, bytes: &[u8]| {
        out.start_file(name, stored).unwrap();
        out.write_all(&zstd::bulk::compress(bytes, 3).unwrap())
            .unwrap();
    };
    for name in &names {
        let raw = read_zst_entry(&mut archive, name).unwrap();
        if let Some((new_name, bytes)) = edit(name, raw) {
            add(&new_name, &bytes);
        }
    }
    for (name, bytes) in extra {
        add(name, bytes);
    }
    out.finish().unwrap();
}

/// The distance kind lives under `measurements/distance/`. A file in the
/// first version 17 layout, which kept the same entries directly under
/// `measurements/` with a top-level `measurement_count`, holds no entry or key
/// this layout defines, so a reader treats them as unknown and finds no kind
/// of measurement; its `measurements_xxh128` then names a section the file
/// does not have, and every reader that checks it and the verifier refuse it.
#[test]
fn the_flat_measurements_layout_is_not_read_as_distances() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let mut data = make_test_data();
    data.annotations.distance = Some(sample_distances(3));
    write_as_version(&good, &mut data, 21);
    let names = archive_names(&good);
    let under_measurements: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|n| n.starts_with("measurements/"))
        .collect();
    assert_eq!(under_measurements.len(), 6, "{under_measurements:?}");
    assert!(
        under_measurements
            .iter()
            .all(|n| n.starts_with("measurements/distance/")),
        "{under_measurements:?}"
    );

    // Move the six entries up a level and rename the counts, as the first
    // layout spelled them, keeping every hash consistent with that layout.
    let rename_count = |raw: Vec<u8>| {
        let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        let map = json.as_object_mut().unwrap();
        let count = map.remove("distance_measurement_count").unwrap();
        map.insert("measurement_count".into(), count);
        serde_json::to_vec(&json).unwrap()
    };
    let flat_raw = dir.join("flat_raw.sfmr");
    rebuild_archive(
        &good,
        &flat_raw,
        |name, raw| match name.strip_prefix("measurements/distance/") {
            Some("metadata.json.zst") => {
                Some(("measurements/metadata.json.zst".into(), rename_count(raw)))
            }
            Some(rest) => Some((format!("measurements/{rest}"), raw)),
            None if name == "metadata.json.zst" => Some((name.into(), rename_count(raw))),
            None => Some((name.into(), raw)),
        },
        &[],
    );
    let flat = dir.join("flat.sfmr");
    write_restamped(&decompressed_entries(&flat_raw), &flat);
    assert!(archive_names(&flat)
        .iter()
        .all(|n| !n.starts_with("measurements/distance/")));
    assert!(read_sfmr_content_hash(&flat)
        .unwrap_err()
        .to_string()
        .contains("this file has one without the other"));

    // The old top-level count is a key this layout does not define.
    let metadata = read_sfmr_metadata(&flat).unwrap();
    assert_eq!(metadata.annotation_distance_count, None);
    let err = read_sfmr(&flat).err().unwrap().to_string();
    assert!(
        err.contains("sets measurements_xxh128, but the file has no measurements/ section"),
        "{err}"
    );
    let (valid, errors) = verify_sfmr(&flat).unwrap();
    assert!(!valid);
    // The refusal, and the whole-file digest that no longer folds in the
    // section; every section hash the old layout stated still matches.
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors[0].contains("sets measurements_xxh128, but the file has no measurements/"),
        "{errors:?}"
    );
    assert!(
        errors[1].starts_with("Overall content hash mismatch"),
        "{errors:?}"
    );
}

/// An entry under `measurements/` that no kind defines, such as a flat
/// `measurements/metadata.json.zst` or one in a kind directory this version
/// does not define, is an unknown entry in a version 21 file, which reads as
/// if it were absent, outside every hash, and a version 16 file carrying it is
/// still refused.
#[test]
fn unknown_entries_under_measurements_are_ignored() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let good = dir.join("good.sfmr");
    let mut data = make_test_data();
    data.annotations.distance = Some(sample_distances(3));
    write_as_version(&good, &mut data, 21);
    let expected = read_sfmr(&good).unwrap();

    let extra: [(&str, &[u8]); 2] = [
        (
            "measurements/metadata.json.zst",
            br#"{"measurement_count":1,"unit_names":["m"]}"#,
        ),
        ("measurements/gps/metadata.json.zst", br#"{"gps_count":1}"#),
    ];
    let with_unknown = dir.join("with_unknown.sfmr");
    rebuild_archive(&good, &with_unknown, |n, raw| Some((n.into(), raw)), &extra);
    let loaded = read_sfmr(&with_unknown).unwrap();
    assert_eq!(loaded.annotations, expected.annotations);
    // The verifier recomputes every hash from the archive, so a pass says no
    // hash covers the unknown entries.
    let (valid, errors) = verify_sfmr(&with_unknown).unwrap();
    assert!(valid, "{errors:?}");

    // Alone, without the distance kind, they make no measurements/ section.
    let plain = dir.join("plain.sfmr");
    write_as_version(&plain, &mut make_test_data(), 21);
    let plain_with_unknown = dir.join("plain_with_unknown.sfmr");
    rebuild_archive(
        &plain,
        &plain_with_unknown,
        |n, raw| Some((n.into(), raw)),
        &extra,
    );
    assert!(read_sfmr(&plain_with_unknown)
        .unwrap()
        .annotations
        .is_empty());
    let (valid, errors) = verify_sfmr(&plain_with_unknown).unwrap();
    assert!(valid, "{errors:?}");

    // A version 16 file carrying any measurements/ entry is refused.
    let v16 = dir.join("v16.sfmr");
    relabel_version(&plain_with_unknown, &v16, 16);
    let err = read_sfmr(&v16).err().unwrap().to_string();
    assert!(
        err.contains("must not carry measurements/ entries"),
        "{err}"
    );
}
