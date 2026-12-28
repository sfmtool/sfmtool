// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rules the reader and the verifier share beyond the content checks: the
//! section metadata counts, the image name count and the config type names,
//! and the stray-entry rule.

use super::*;

/// Write `data`, apply `mutate` to its decompressed entries, and rebuild the
/// archive at `name` in a new temporary directory with its hashes recomputed,
/// so the mutation is the only thing wrong with it.
fn rebuilt(
    name: &str,
    data: &MatchesData,
    mutate: impl FnOnce(&mut Vec<(String, Vec<u8>)>),
) -> (tempfile::TempDir, std::path::PathBuf) {
    let tmp = temp_dir_named(name);
    let src = tmp.path().join("valid.matches");
    let dst = tmp.path().join("invalid.matches");
    write_matches(&src, data, 3).unwrap();
    let mut entries = load_archive_entries(&src);
    mutate(&mut entries);
    rebuild_matches_archive(&entries, &dst);
    (tmp, dst)
}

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

/// `read_matches` refuses `path` with exactly `expected`, and `verify_matches`
/// reports it as the file's one error.
fn assert_refused_and_reported(path: &std::path::Path, expected: &str) {
    match read_matches(path).map_err(|e| problem_in(e, path)) {
        Err(MatchesError::InvalidFormat(found)) => assert_eq!(found, expected),
        other => panic!("{expected}: expected InvalidFormat, got {other:?}"),
    }
    assert_eq!(
        verify_matches(path).unwrap(),
        (false, vec![expected.to_string()]),
        "{expected}"
    );
}

fn mutate_json(
    entries: &mut [(String, Vec<u8>)],
    name: &str,
    f: impl FnOnce(&mut serde_json::Value),
) {
    mutate_entry(entries, name, |bytes| {
        let mut json: serde_json::Value = serde_json::from_slice(bytes).unwrap();
        f(&mut json);
        *bytes = serde_json::to_vec(&json).unwrap();
    });
}

#[test]
fn a_section_count_unlike_the_top_level_is_refused_and_reported() {
    // 3 images, 2 pairs, 5 matches.
    type Mutation = fn(&mut Vec<(String, Vec<u8>)>);
    let cases: [(&str, Mutation, &str); 4] = [
        (
            "images_count",
            |e| {
                mutate_json(e, "images/metadata.json.zst", |j| {
                    j["image_count"] = 4.into()
                })
            },
            "images/metadata.json.zst image_count doesn't match top-level metadata",
        ),
        (
            "names_count",
            |e| {
                mutate_json(e, "images/names.json.zst", |j| {
                    j.as_array_mut().unwrap().push("frames/extra.jpg".into())
                })
            },
            "image names count 4 != image_count 3",
        ),
        (
            "pair_count",
            |e| {
                mutate_json(e, "image_pairs/metadata.json.zst", |j| {
                    j["image_pair_count"] = 3.into()
                })
            },
            "image_pairs/metadata.json.zst image_pair_count doesn't match top-level metadata",
        ),
        (
            "match_count",
            |e| {
                mutate_json(e, "image_pairs/metadata.json.zst", |j| {
                    j["match_count"] = 6.into()
                })
            },
            "image_pairs/metadata.json.zst match_count doesn't match top-level metadata",
        ),
    ];
    for (name, mutate, expected) in cases {
        let (_tmp, path) = rebuilt(
            &format!("matches_test_section_counts_{name}"),
            &make_test_data(),
            mutate,
        );
        assert_refused_and_reported(&path, expected);
    }
}

#[test]
fn a_config_type_the_format_does_not_define_is_refused_and_reported() {
    let (_tmp, path) = rebuilt(
        "matches_test_config_type_name",
        &make_test_data_with_tvg(),
        |e| {
            mutate_json(e, "two_view_geometries/config_types.json.zst", |j| {
                j[1] = "nearly_calibrated".into()
            })
        },
    );
    assert_refused_and_reported(
        &path,
        "config_types[1] = \"nearly_calibrated\" is not a two-view geometry config type",
    );
}

#[test]
fn an_entry_of_a_section_the_metadata_rules_out_is_refused_and_reported() {
    let tmp = temp_dir_named("matches_test_stray_entries");
    let dir = tmp.path();
    let pairwise = dir.join("pairwise.matches");
    write_matches(&pairwise, &make_test_data(), 3).unwrap();
    let clusters = dir.join("clusters.matches");
    write_matches(&clusters, &make_cluster_test_data(), 3).unwrap();
    for valid in [&pairwise, &clusters] {
        read_matches(valid).unwrap();
        assert_eq!(verify_matches(valid).unwrap(), (true, vec![]));
    }

    let image_pairs_because = "the file stores clusters (metadata.json sets has_clusters)";
    let clusters_because = "the file stores image pairs (metadata.json does not set has_clusters)";
    let cases: [(&std::path::Path, &str, &str); 6] = [
        (
            &pairwise,
            "clusters/member_images.5.uint32.zst",
            clusters_because,
        ),
        (
            &pairwise,
            "cluster_patches/member_status.5.uint8.zst",
            "metadata.json does not set has_cluster_patches",
        ),
        (
            &pairwise,
            "two_view_geometries/inlier_counts.2.uint32.zst",
            "metadata.json does not set has_two_view_geometries",
        ),
        // The stem is what ties an entry, whatever count its name carries.
        (
            &pairwise,
            "two_view_geometries/inlier_counts.7.uint32.zst",
            "metadata.json does not set has_two_view_geometries",
        ),
        (
            &clusters,
            "image_pairs/match_counts.2.uint32.zst",
            image_pairs_because,
        ),
        (
            &clusters,
            "cluster_patches/member_cell_status.5.3.3.uint8.zst",
            "metadata.json does not set has_cluster_patches",
        ),
    ];
    // The message is the same whatever the entry holds, zstd or not.
    let zstd_payload = zstd::bulk::compress(&[0u8; 20], 3).unwrap();
    for stored in [&zstd_payload[..], b"not a zstd frame"] {
        for (base, name, because) in cases {
            let bad = dir.join("bad.matches");
            copy_with_extra_entry(base, &bad, name, stored);
            assert_refused_and_reported(&bad, &format!("{name} is present, and {because}"));
        }
    }

    // A per-cell column in a cluster_patches/ section whose metadata carries
    // no cell legend, the other tie the rule names.
    let patches = dir.join("patches.matches");
    write_matches(&patches, &make_cluster_patch_test_data(), 3).unwrap();
    read_matches(&patches).unwrap();
    assert_eq!(verify_matches(&patches).unwrap(), (true, vec![]));
    let name = "cluster_patches/member_cell_status.5.3.3.uint8.zst";
    for stored in [&zstd_payload[..], b"not a zstd frame"] {
        let bad = dir.join("bad.matches");
        copy_with_extra_entry(&patches, &bad, name, stored);
        assert_refused_and_reported(
            &bad,
            &format!(
                "{name} is present but cluster_patches/metadata.json carries no \
                 member_cell_status_names to read the per-cell columns through"
            ),
        );
    }
}

#[test]
fn a_second_entry_of_a_defined_stem_is_refused_and_reported() {
    let tmp = temp_dir_named("matches_test_second_entries");
    let dir = tmp.path();
    let pairwise = dir.join("pairwise.matches");
    write_matches(&pairwise, &make_test_data(), 3).unwrap();
    let tvg = dir.join("tvg.matches");
    write_matches(&tvg, &make_test_data_with_tvg(), 3).unwrap();
    let clusters = dir.join("clusters.matches");
    write_matches(&clusters, &make_cluster_test_data(), 3).unwrap();
    let cells = dir.join("cells.matches");
    write_matches(&cells, &super::cells::make_cell_test_data(), 3).unwrap();
    for valid in [&pairwise, &tvg, &clusters, &cells] {
        read_matches(valid).unwrap();
        assert_eq!(verify_matches(valid).unwrap(), (true, vec![]));
    }

    // Each added beside the entry the metadata gives, which stays as written.
    let cases: [(&std::path::Path, &str, &str); 6] = [
        // Another count.
        (
            &clusters,
            "clusters/member_images.9.uint32.zst",
            "clusters/member_images.5.uint32.zst",
        ),
        // Another count, of the column whose count only its section's
        // metadata gives.
        (
            &tvg,
            "two_view_geometries/inlier_feature_indexes.7.2.uint32.zst",
            "two_view_geometries/inlier_feature_indexes.3.2.uint32.zst",
        ),
        // Another dtype.
        (
            &pairwise,
            "image_pairs/match_counts.2.uint16.zst",
            "image_pairs/match_counts.2.uint32.zst",
        ),
        // Another shape.
        (
            &pairwise,
            "images/image_dims.3.3.uint32.zst",
            "images/image_dims.3.2.uint32.zst",
        ),
        // A second entry of a stem whose name carries no count.
        (
            &pairwise,
            "images/names.old.json.zst",
            "images/names.json.zst",
        ),
        // A per-cell column, tied to the cell legend.
        (
            &cells,
            "cluster_patches/member_cell_status.9.3.3.uint8.zst",
            "cluster_patches/member_cell_status.5.3.3.uint8.zst",
        ),
    ];
    // The message is the same whatever the entry holds, zstd or not, since
    // only the names are compared, before any entry is decompressed.
    let zstd_payload = zstd::bulk::compress(&[0u8; 20], 3).unwrap();
    for stored in [&zstd_payload[..], b"not a zstd frame"] {
        for (base, name, expected) in cases {
            let bad = dir.join("bad.matches");
            copy_with_extra_entry(base, &bad, name, stored);
            assert_refused_and_reported(
                &bad,
                &format!(
                    "{name} is present, and the metadata gives {expected} as the one entry of \
                     its stem (a file holds each entry the format defines at most once, under \
                     the name its metadata gives)"
                ),
            );
        }
    }
}

#[test]
fn the_only_entry_of_a_defined_stem_under_another_name_is_refused_and_reported() {
    let tmp = temp_dir_named("matches_test_lone_misnamed_entries");
    let dir = tmp.path();
    let pairwise = dir.join("pairwise.matches");
    write_matches(&pairwise, &make_test_data(), 3).unwrap();
    let clusters = dir.join("clusters.matches");
    write_matches(&clusters, &make_cluster_test_data(), 3).unwrap();

    // Each renamed, so that no entry has the name the metadata gives.
    let cases: [(&std::path::Path, &str, &str); 2] = [
        // Another count.
        (
            &clusters,
            "clusters/member_images.5.uint32.zst",
            "clusters/member_images.6.uint32.zst",
        ),
        // Another dtype.
        (
            &pairwise,
            "image_pairs/match_counts.2.uint32.zst",
            "image_pairs/match_counts.2.uint16.zst",
        ),
    ];
    // The renamed entry holds its own zstd bytes, or bytes that are not zstd.
    for not_zstd in [false, true] {
        for (base, expected, name) in cases {
            let bad = dir.join("bad.matches");
            {
                use std::io::Write;
                let mut archive = zip::ZipArchive::new(std::fs::File::open(base).unwrap()).unwrap();
                let mut out = zip::ZipWriter::new(std::fs::File::create(&bad).unwrap());
                let options = zip::write::SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Stored);
                for i in 0..archive.len() {
                    let entry = archive.by_index_raw(i).unwrap();
                    if entry.name().unwrap() != expected {
                        out.raw_copy_file(entry).unwrap();
                    } else if not_zstd {
                        drop(entry);
                        out.start_file(name, options).unwrap();
                        out.write_all(b"not a zstd frame").unwrap();
                    } else {
                        out.raw_copy_file_rename(entry, name).unwrap();
                    }
                }
                out.finish().unwrap();
            }
            assert_refused_and_reported(
                &bad,
                &format!(
                    "{name} is present, and the metadata gives {expected} as the one entry of \
                     its stem (a file holds each entry the format defines at most once, under \
                     the name its metadata gives)"
                ),
            );
        }
    }
}

#[test]
fn an_unknown_entry_is_read_as_absent_and_not_hashed() {
    let tmp = temp_dir_named("matches_test_unknown_entries");
    let dir = tmp.path();
    let pairwise = dir.join("pairwise.matches");
    write_matches(&pairwise, &make_test_data(), 3).unwrap();
    let cells = dir.join("cells.matches");
    write_matches(&cells, &super::cells::make_cell_test_data(), 3).unwrap();

    let zstd_payload = zstd::bulk::compress(&[0u8; 20], 3).unwrap();
    let cases: [(&std::path::Path, &str, &[u8]); 4] = [
        // Under the prefix of a section the file does not hold.
        (&pairwise, "clusters/notes.json.zst", &zstd_payload),
        // Not zstd, so reading it would fail.
        (&pairwise, "notes/readme.txt", b"not a zstd frame"),
        (&pairwise, "images/notes.json.zst", b"not a zstd frame"),
        // Beside the per-cell columns, whose verifier hashes every column
        // entry it finds.
        (
            &cells,
            "cluster_patches/member_cell_notes.5.uint8.zst",
            &zstd_payload,
        ),
    ];
    for (base, name, stored) in cases {
        let with_unknown = dir.join("unknown.matches");
        copy_with_extra_entry(base, &with_unknown, name, stored);
        read_matches(&with_unknown).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            verify_matches(&with_unknown).unwrap(),
            (true, vec![]),
            "{name}"
        );
    }
}
