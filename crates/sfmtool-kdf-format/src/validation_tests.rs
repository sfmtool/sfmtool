// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Negative-format tests use a hash-aware archive mutator. Without refreshing
//! the section directory, every structural mutation stops at the preceding
//! integrity check and never exercises the validator named by the test.

use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};

use sfmtool_archive_io::{format_hash, parse_hash};
use sfmtool_progress::Progress;
use xxhash_rust::xxh3::{xxh3_128, Xxh3};
use zip::write::SimpleFileOptions;

use crate::tests::problem_in;
use crate::*;

type StoredEntries = Vec<(String, Vec<u8>)>;

fn tiny_u8<'a>(vectors: &'a [u8], trees: usize) -> KdfForestData<'a, u8> {
    KdfForestData {
        vectors,
        feature_count: 3,
        dimension: 2,
        trees: (0..trees)
            .map(|_| KdfTree {
                nodes: vec![
                    KdfNode::Internal {
                        split_dimension: 0,
                        split: 1,
                        left: 1,
                        right: 2,
                    },
                    KdfNode::Leaf { start: 0, len: 2 },
                    KdfNode::Leaf { start: 2, len: 1 },
                ],
                feature_ids: vec![0, 1, 2],
            })
            .collect(),
        provenance: None,
        descriptor_order: None,
    }
}

fn tiny_f32<'a>(vectors: &'a [f32]) -> KdfForestData<'a, f32> {
    KdfForestData {
        vectors,
        feature_count: 3,
        dimension: 2,
        trees: vec![KdfTree {
            nodes: vec![
                KdfNode::Internal {
                    split_dimension: 0,
                    split: 1.0,
                    left: 1,
                    right: 2,
                },
                KdfNode::Leaf { start: 0, len: 2 },
                KdfNode::Leaf { start: 2, len: 1 },
            ],
            feature_ids: vec![0, 1, 2],
        }],
        provenance: None,
        descriptor_order: None,
    }
}

fn roomy() -> KdfOpenOptions {
    KdfOpenOptions {
        cache_bytes: 4096,
        max_in_flight_bytes: 4096,
        max_chunk_bytes: 4096,
        max_metadata_bytes: 1 << 20,
        ..Default::default()
    }
}

fn write_tiny_u8(dir: &Path, name: &str, trees: usize) -> PathBuf {
    let path = dir.join(name);
    let vectors = [0, 0, 1, 1, 9, 9];
    let options = KdfWriteOptions {
        target_descriptor_block_bytes: 2,
        ..Default::default()
    };
    write_kdf(
        &path,
        &tiny_u8(&vectors, trees),
        None,
        &options,
        &Progress::none(),
    )
    .unwrap();
    path
}

#[test]
fn tiny_u8_content_hash_is_stable() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tiny_u8(dir.path(), "stable.kdf", 1);
    let mut archive = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
    let raw = sfmtool_archive_io::read_zst_entry(&mut archive, "content_hash.json.zst").unwrap();
    let hash: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    // Frozen from the version 4 writer. The whole-file digest depends on
    // packing, node layout and JSON serialization, so a change to any of those
    // lands here first.
    assert_eq!(hash["content_xxh128"], "a3ee89b651a7893abcac397c0825f720");
    // One digest a section, whatever the corpus: nothing in this object is a
    // list, so its size does not grow with the number of blocks or chunks.
    let object = hash.as_object().unwrap();
    assert!(
        object.values().all(serde_json::Value::is_string),
        "the integrity directory holds a digest per section, not a list: {object:?}"
    );
}

fn read_stored(path: &Path) -> StoredEntries {
    let mut archive = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
    (0..archive.len())
        .map(|i| {
            let mut entry = archive.by_index(i).unwrap();
            let mut stored = Vec::new();
            entry.read_to_end(&mut stored).unwrap();
            (entry.name().unwrap().into_owned(), stored)
        })
        .collect()
}

fn write_stored(path: &Path, entries: &StoredEntries) {
    let mut archive = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    for (name, stored) in entries {
        archive
            .start_file(
                name,
                SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Stored)
                    .large_file(true),
            )
            .unwrap();
        archive.write_all(stored).unwrap();
    }
    archive.finish().unwrap();
}

fn stored<'a>(entries: &'a StoredEntries, name: &str) -> &'a [u8] {
    &entries
        .iter()
        .find(|(candidate, _)| candidate == name)
        .unwrap_or_else(|| panic!("missing test entry {name}"))
        .1
}

fn stored_mut<'a>(entries: &'a mut StoredEntries, name: &str) -> &'a mut Vec<u8> {
    &mut entries
        .iter_mut()
        .find(|(candidate, _)| candidate == name)
        .unwrap_or_else(|| panic!("missing test entry {name}"))
        .1
}

fn entry_starting_with(entries: &StoredEntries, prefix: &str) -> String {
    entries
        .iter()
        .find(|(name, _)| name.starts_with(prefix))
        .unwrap_or_else(|| panic!("missing test entry starting with {prefix}"))
        .0
        .clone()
}

fn decode_entry(entries: &StoredEntries, name: &str) -> Vec<u8> {
    zstd::decode_all(Cursor::new(stored(entries, name))).unwrap()
}

fn replace_decoded(entries: &mut StoredEntries, name: &str, decoded: &[u8]) {
    *stored_mut(entries, name) = zstd::encode_all(Cursor::new(decoded), 3).unwrap();
}

fn hash_pair(first: &[u8], second: &[u8]) -> u128 {
    let mut hash = Xxh3::new();
    hash.update(first);
    hash.update(second);
    hash.digest128()
}

/// The format's one folding rule: sixteen big-endian bytes per item, in order.
fn fold(items: &[u128]) -> u128 {
    let mut composition = Vec::with_capacity(items.len() * 16);
    for value in items {
        composition.extend_from_slice(&value.to_be_bytes());
    }
    xxh3_128(&composition)
}

/// The name of every entry under `prefix`, in ascending block or chunk index.
fn indexed_entries(entries: &StoredEntries, prefix: &str, suffix: &str) -> Vec<String> {
    let mut out = Vec::new();
    while let Some((name, _)) = entries
        .iter()
        .find(|(name, _)| name.starts_with(&format!("{prefix}{}/{suffix}", out.len())))
    {
        out.push(name.clone());
    }
    out
}

/// Every block frame of one container entry, sliced by its offsets array.
fn container_frames(entries: &StoredEntries, container: &str, offsets: &str) -> Vec<Vec<u8>> {
    let container = entry_starting_with(entries, container);
    let offsets_name = entry_starting_with(entries, offsets);
    let offsets_raw = decode_entry(entries, &offsets_name);
    let offsets: &[u64] = bytemuck::cast_slice(&offsets_raw);
    let corpus = stored(entries, &container);
    offsets
        .windows(2)
        .map(|pair| corpus[pair[0] as usize..pair[1] as usize].to_vec())
        .collect()
}

/// Fold a blocked container's raw block bytes into its one section digest.
fn container_digest(entries: &StoredEntries, container: &str, offsets: &str) -> u128 {
    let digests: Vec<u128> = container_frames(entries, container, offsets)
        .iter()
        .map(|frame| xxh3_128(&zstd::decode_all(Cursor::new(frame)).unwrap()))
        .collect();
    fold(&digests)
}

/// Recompute every section digest from the current decoded payloads.
///
/// The helper intentionally mirrors the format's composition order rather than
/// calling writer internals: a regression in either side then cannot make a
/// malformed fixture self-consistent by sharing the same implementation.
fn refresh_hashes(entries: &mut StoredEntries) {
    let metadata_raw = decode_entry(entries, "metadata.json.zst");
    let hash_raw = decode_entry(entries, "content_hash.json.zst");
    let mut hashes: ContentHash = serde_json::from_slice(&hash_raw).unwrap();

    hashes.metadata_xxh128 = format_hash(xxh3_128(&metadata_raw));

    if hashes.images_xxh128.is_some() {
        let feature_hashes = entry_starting_with(entries, "images/feature_tool_hashes.");
        let sift_hashes = entry_starting_with(entries, "images/sift_content_hashes.");
        let mut hash = Xxh3::new();
        hash.update(&decode_entry(entries, &feature_hashes));
        hash.update(&decode_entry(entries, "images/metadata.json.zst"));
        hash.update(&decode_entry(entries, "images/names.json.zst"));
        hash.update(&decode_entry(entries, &sift_hashes));
        hashes.images_xxh128 = Some(format_hash(hash.digest128()));
    }

    if hashes.origins_xxh128.is_some() {
        let images = indexed_entries(entries, "origins/", "image_indexes.");
        let features = indexed_entries(entries, "origins/", "image_feature_indexes.");
        let digests: Vec<u128> = images
            .iter()
            .zip(&features)
            .map(|(a, f)| hash_pair(&decode_entry(entries, a), &decode_entry(entries, f)))
            .collect();
        hashes.origins_xxh128 = Some(format_hash(fold(&digests)));
    }

    let name = entry_starting_with(entries, "features/storage_rows.");
    hashes.storage_rows_xxh128 = format_hash(xxh3_128(&decode_entry(entries, &name)));

    hashes.descriptors_xxh128 = format_hash(container_digest(
        entries,
        "features/corpus.",
        "features/block_offsets.",
    ));

    if hashes.geometry_xxh128.is_some() {
        hashes.geometry_xxh128 = Some(format_hash(container_digest(
            entries,
            "features/geometry.",
            "features/geometry_block_offsets.",
        )));
    }

    let mut chunk_digests = Vec::new();
    for tree in 0.. {
        let chunks = indexed_entries(entries, &format!("trees/{tree}/chunks/"), "chunk.");
        if chunks.is_empty()
            && !entries
                .iter()
                .any(|(n, _)| n.starts_with(&format!("trees/{tree}/")))
        {
            break;
        }
        for name in chunks {
            chunk_digests.push(xxh3_128(&decode_entry(entries, &name)));
        }
    }
    hashes.trees_xxh128 = format_hash(fold(&chunk_digests));

    let sections: Vec<u128> = [Some(&hashes.metadata_xxh128), hashes.images_xxh128.as_ref()]
        .into_iter()
        .chain([
            hashes.origins_xxh128.as_ref(),
            Some(&hashes.storage_rows_xxh128),
            Some(&hashes.descriptors_xxh128),
            hashes.geometry_xxh128.as_ref(),
            Some(&hashes.trees_xxh128),
        ])
        .flatten()
        .map(|value| parse_hash(value).unwrap())
        .collect();
    hashes.content_xxh128 = format_hash(fold(&sections));
    replace_decoded(
        entries,
        "content_hash.json.zst",
        &serde_json::to_vec(&hashes).unwrap(),
    );
}

fn mutate_rehashed(good: &Path, bad: &Path, entry_prefix: &str, mutate: impl FnOnce(&mut Vec<u8>)) {
    let mut entries = read_stored(good);
    let name = entry_starting_with(&entries, entry_prefix);
    let mut raw = decode_entry(&entries, &name);
    mutate(&mut raw);
    replace_decoded(&mut entries, &name, &raw);
    refresh_hashes(&mut entries);
    write_stored(bad, &entries);
}

fn mutate_frame_rehashed(
    good: &Path,
    bad: &Path,
    container_prefix: &str,
    offsets_prefix: &str,
    block: usize,
    mutate: impl FnOnce(&mut Vec<u8>),
) {
    restore_frame_rehashed(
        good,
        bad,
        container_prefix,
        offsets_prefix,
        block,
        |frame| {
            let mut raw = zstd::decode_all(Cursor::new(frame)).unwrap();
            mutate(&mut raw);
            zstd::encode_all(Cursor::new(raw), 3).unwrap()
        },
    );
}

/// Replace the stored bytes of one block of a `.frames` corpus with what
/// `restore` makes of them, rewriting the offsets to match and every digest.
fn restore_frame_rehashed(
    good: &Path,
    bad: &Path,
    container_prefix: &str,
    offsets_prefix: &str,
    block: usize,
    restore: impl FnOnce(&[u8]) -> Vec<u8>,
) {
    let mut entries = read_stored(good);
    let container_name = entry_starting_with(&entries, container_prefix);
    let offsets_name = entry_starting_with(&entries, offsets_prefix);
    let offsets_raw = decode_entry(&entries, &offsets_name);
    let mut offsets: Vec<u64> = bytemuck::cast_slice(&offsets_raw).to_vec();
    let corpus = stored(&entries, &container_name);
    let mut frames: Vec<Vec<u8>> = offsets
        .windows(2)
        .map(|pair| corpus[pair[0] as usize..pair[1] as usize].to_vec())
        .collect();
    frames[block] = restore(&frames[block]);
    let mut rebuilt = Vec::new();
    offsets.clear();
    offsets.push(0);
    for frame in frames {
        rebuilt.extend_from_slice(&frame);
        offsets.push(rebuilt.len() as u64);
    }
    *stored_mut(&mut entries, &container_name) = rebuilt;
    replace_decoded(
        &mut entries,
        &offsets_name,
        bytemuck::cast_slice(offsets.as_slice()),
    );
    refresh_hashes(&mut entries);
    write_stored(bad, &entries);
}

fn set_u32(raw: &mut [u8], index: usize, value: u32) {
    raw[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
}

/// What an error about a file says is wrong with it, checking that it is one
/// that names the file.
fn unwrap_named(error: KdfError) -> KdfError {
    match error {
        KdfError::InFile { source, .. } => *source,
        other => panic!("{other:?} names no file"),
    }
}

/// Assert that `error`, one about a file, names it and is an `InvalidFormat`
/// holding `message`.
fn assert_invalid(error: KdfError, message: &str) {
    assert_invalid_data(unwrap_named(error), message);
}

/// Assert that `error`, one the writer gives of data in memory, is an
/// `InvalidFormat` holding `message`.
fn assert_invalid_data(error: KdfError, message: &str) {
    match error {
        KdfError::InvalidFormat(actual) => assert!(
            actual.contains(message),
            "expected {message:?}, got {actual:?}"
        ),
        other => panic!("expected InvalidFormat containing {message:?}, got {other:?}"),
    }
}

fn open_error(path: &Path) -> KdfError {
    open_error_with(path, roomy())
}

/// An error a caller finds in a tree chunk it visits is about the file and
/// names it; one about the caller's own query does not.
#[test]
fn an_error_found_in_a_visited_tree_chunk_names_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tiny_u8(dir.path(), "good.kdf", 1);
    let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
    let visit = |error: KdfError| {
        file.with_tree_chunk::<()>(0, 0, |_| Err(error))
            .unwrap_err()
    };
    let found = visit(KdfError::InvalidFormat("a wrong child".into())).to_string();
    assert_eq!(
        found.matches(path.to_str().unwrap()).count(),
        1,
        "{found:?}"
    );
    assert!(found.contains("a wrong child"), "{found:?}");
    assert!(matches!(
        visit(KdfError::InvalidQuery("k".into())),
        KdfError::InvalidQuery(_)
    ));
}

#[test]
fn malformed_node_references_and_leaf_shapes_reach_their_validators() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    // Three nodes. Columns are stored column-major as ten rows of length three.
    let cases = [
        ("child-chunk", 3 * 3, 7, "child chunk out of range"),
        ("child-node", 4 * 3, 7, "child node/logical ID out of range"),
        (
            "logical-mismatch",
            5 * 3,
            2,
            "child logical ID does not match addressed node",
        ),
        (
            "noncontiguous-leaf",
            9 * 3 + 1,
            1,
            "leaf starts are not contiguous",
        ),
        ("leaf-past-end", 9 * 3 + 2, 4, "invalid leaf range"),
        (
            "reserved-leaf-field",
            2 * 3 + 1,
            1,
            "unused leaf fields are nonzero",
        ),
        ("unknown-kind", 1, 9, "unknown node kind"),
        (
            "child-logical",
            5 * 3,
            7,
            "child node/logical ID out of range",
        ),
        ("split-dimension", 2 * 3, 2, "invalid internal split"),
        (
            "internal-leaf-start",
            9 * 3,
            1,
            "unused internal leaf_start is nonzero",
        ),
        ("empty-leaf", 9 * 3 + 2, 0, "invalid leaf range"),
        // The three one-byte splits, then the first byte of feature ID 0.
        (
            "leaf-split",
            10 * 3,
            0x0101,
            "unused leaf fields are nonzero",
        ),
    ];
    for (name, index, value, expected) in cases {
        let bad = dir.path().join(format!("{name}.kdf"));
        mutate_rehashed(&good, &bad, "trees/0/chunks/0/chunk.", |raw| {
            set_u32(raw, index, value);
        });
        assert_invalid(
            verify_kdf_counts::<u8>(&bad, roomy(), &Progress::none()).unwrap_err(),
            expected,
        );
    }

    // Both leaves made internal nodes that point at the root: no leaf is left
    // to own the chunk's three feature IDs.
    let bad = dir.path().join("no-leaves.kdf");
    mutate_rehashed(&good, &bad, "trees/0/chunks/0/chunk.", |raw| {
        for index in [1, 2, 9 * 3 + 2] {
            set_u32(raw, index, 0);
        }
    });
    assert_invalid(
        verify_kdf_counts::<u8>(&bad, roomy(), &Progress::none()).unwrap_err(),
        "chunk feature rows are not fully owned by leaves",
    );
}

#[test]
fn cycles_and_shared_children_are_rejected_by_full_verification() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);

    let cycle = dir.path().join("cycle.kdf");
    mutate_rehashed(&good, &cycle, "trees/0/chunks/0/chunk.", |raw| {
        // Root's left child points back to the root with a consistent logical ID.
        set_u32(raw, 3 * 3, 0);
        set_u32(raw, 4 * 3, 0);
        set_u32(raw, 5 * 3, 0);
    });
    assert_invalid(
        verify_kdf_counts::<u8>(&cycle, roomy(), &Progress::none()).unwrap_err(),
        "revisits logical node 0",
    );

    let shared = dir.path().join("shared-child.kdf");
    mutate_rehashed(&good, &shared, "trees/0/chunks/0/chunk.", |raw| {
        // Both root branches point at leaf 1.
        set_u32(raw, 6 * 3, 0);
        set_u32(raw, 7 * 3, 1);
        set_u32(raw, 8 * 3, 1);
    });
    assert_invalid(
        verify_kdf_counts::<u8>(&shared, roomy(), &Progress::none()).unwrap_err(),
        "revisits logical node 1",
    );
}

#[test]
fn bad_feature_permutations_and_split_constraints_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);

    let duplicate = dir.path().join("duplicate-id.kdf");
    mutate_rehashed(&good, &duplicate, "trees/0/chunks/0/chunk.", |raw| {
        // Topology is 10 * 3 u32 plus three u8 splits; IDs follow it.
        set_u32(raw, 31, 0);
    });
    assert_invalid(
        verify_kdf_counts::<u8>(&duplicate, roomy(), &Progress::none()).unwrap_err(),
        "repeats feature ID 0",
    );

    let out_of_range = dir.path().join("out-of-range-id.kdf");
    mutate_rehashed(&good, &out_of_range, "trees/0/chunks/0/chunk.", |raw| {
        set_u32(raw, 31, 9)
    });
    // Decoding the chunk refuses it, before the verifier looks at the ID.
    let file = KdfFile::<u8>::open(&out_of_range, roomy()).unwrap();
    assert_eq!(
        problem_in(file.decoded_chunk(0, 0).unwrap_err(), &out_of_range).to_string(),
        "invalid KDF format: feature ID out of range"
    );
    assert_invalid(
        verify_kdf_counts::<u8>(&out_of_range, roomy(), &Progress::none()).unwrap_err(),
        "feature ID out of range",
    );

    let wrong_side = dir.path().join("wrong-side.kdf");
    mutate_frame_rehashed(
        &good,
        &wrong_side,
        "features/corpus.",
        "features/block_offsets.",
        0,
        |raw| raw[0] = 9,
    );
    assert_invalid(
        verify_kdf_counts::<u8>(&wrong_side, roomy(), &Progress::none()).unwrap_err(),
        "violates a split constraint",
    );
}

#[test]
fn the_storage_row_map_must_be_a_permutation() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    let bad = dir.path().join("duplicate-storage-row.kdf");
    mutate_rehashed(&good, &bad, "features/storage_rows.", |raw| {
        set_u32(raw, 1, 0);
    });
    assert_invalid(open_error(&bad), "storage row map contains a duplicate row");
}

#[test]
fn descriptors_are_stored_once_regardless_of_tree_count() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 2);
    let entries = read_stored(&good);
    assert_eq!(
        entries
            .iter()
            .filter(|(name, _)| name.starts_with("features/corpus."))
            .count(),
        1
    );
    assert!(!entries.iter().any(|(name, _)| name.contains("/vectors.")));
}

#[test]
fn nonfinite_f32_splits_and_vectors_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good.kdf");
    let vectors = [0.0, 0.0, 1.0, 1.0, 9.0, 9.0];
    write_kdf(
        &good,
        &tiny_f32(&vectors),
        None,
        &KdfWriteOptions {
            target_descriptor_block_bytes: 8,
            ..Default::default()
        },
        &Progress::none(),
    )
    .unwrap();

    let split = dir.path().join("nan-split.kdf");
    mutate_rehashed(&good, &split, "trees/0/chunks/0/chunk.", |raw| {
        let offset = NODE_COLUMNS * 3 * 4;
        raw[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    });
    assert_invalid(
        verify_kdf_counts::<f32>(&split, roomy(), &Progress::none()).unwrap_err(),
        "invalid internal split",
    );

    let vector = dir.path().join("nan-vector.kdf");
    mutate_frame_rehashed(
        &good,
        &vector,
        "features/corpus.",
        "features/block_offsets.",
        0,
        |raw| raw[..4].copy_from_slice(&f32::NAN.to_le_bytes()),
    );
    assert_invalid(
        verify_kdf_counts::<f32>(&vector, roomy(), &Progress::none()).unwrap_err(),
        "descriptor block contains non-finite vector",
    );
}

#[test]
fn metadata_version_scalar_and_declared_shape_are_checked() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);

    for old_or_future in [0, 1, 2, 5, u64::from(u32::MAX), 1 << 32] {
        let version = dir.path().join(format!("version-{old_or_future}.kdf"));
        mutate_rehashed(&good, &version, "metadata.json.zst", |raw| {
            let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
            value["version"] = old_or_future.into();
            *raw = serde_json::to_vec(&value).unwrap();
        });
        // A version this build does not read is refused with the remedy in the
        // message, because rebuilding is the only way past it: no release
        // wrote an older one, and there is no translation to a newer one.
        let message = format!(
            "this is a version {old_or_future} index and this build reads versions 3 to 4; rebuild the index"
        );
        assert_invalid(open_error(&version), &message);
        assert_invalid(read_kdf_version(&version).unwrap_err(), &message);
        assert_invalid(read_kdf_workspace(&version).unwrap_err(), &message);
        assert_invalid(kdf_summary(&version, 1 << 20).unwrap_err(), &message);
        assert_invalid(
            upgrade_kdf(&version, &Progress::none()).unwrap_err(),
            &message,
        );
    }

    let scalar = dir.path().join("scalar.kdf");
    mutate_rehashed(&good, &scalar, "metadata.json.zst", |raw| {
        let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
        value["scalar_type"] = "float32".into();
        value["chunk_layout"][1]["dtype"] = "float32".into();
        *raw = serde_json::to_vec(&value).unwrap();
    });
    assert!(matches!(
        unwrap_named(open_error(&scalar)),
        KdfError::ScalarType { .. }
    ));

    let shape = dir.path().join("declared-shape.kdf");
    mutate_rehashed(&good, &shape, "metadata.json.zst", |raw| {
        let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
        value["trees"][0]["chunks"][0]["decoded_bytes"] = 999.into();
        *raw = serde_json::to_vec(&value).unwrap();
    });
    assert_invalid(
        open_error(&shape),
        "declared chunk bytes disagree with its shape",
    );
}

/// `metadata.json` of the file at `path`, as JSON.
fn metadata_json(path: &Path) -> serde_json::Value {
    serde_json::from_slice(&decode_entry(&read_stored(path), "metadata.json.zst")).unwrap()
}

/// Write at `older` the version 3 file of the version 4 file at `current`:
/// the same entries, with no `chunk_layout` and the version 3, and the
/// digests that cover the metadata recomputed.
fn as_version_3(current: &Path, older: &Path) {
    mutate_rehashed(current, older, "metadata.json.zst", |raw| {
        let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
        value.as_object_mut().unwrap().remove("chunk_layout");
        value["version"] = 3.into();
        *raw = serde_json::to_vec(&value).unwrap();
    });
}

/// The writer writes the legend the format fixes, naming the scalar type as
/// the splits' element type.
#[test]
fn the_writer_writes_the_chunk_layout_legend() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_tiny_u8(dir.path(), "legend.kdf", 1);
    let metadata = metadata_json(&path);
    assert_eq!(metadata["version"], 4);
    assert_eq!(
        metadata["chunk_layout"],
        serde_json::json!([
            {
                "name": "nodes",
                "dtype": "uint32",
                "shape": [10, "M"],
                "columns": [
                    "kind",
                    "logical_node_id",
                    "split_dimension",
                    "left_chunk",
                    "left_node",
                    "left_logical_node_id",
                    "right_chunk",
                    "right_node",
                    "right_logical_node_id",
                    "leaf_start",
                ],
            },
            {"name": "splits", "dtype": "uint8", "shape": ["M"]},
            {"name": "feature_ids", "dtype": "uint32", "shape": ["P"]},
        ])
    );

    let float = dir.path().join("legend-f32.kdf");
    write_kdf(
        &float,
        &tiny_f32(&[0.0, 0.0, 1.0, 1.0, 9.0, 9.0]),
        None,
        &KdfWriteOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(metadata_json(&float)["chunk_layout"][1]["dtype"], "float32");
    assert_eq!(read_kdf_version(&float).unwrap(), KDF_FORMAT_VERSION);
}

/// A version 4 file whose legend is missing or says anything but the fixed
/// layout is refused, wherever the metadata is read.
#[test]
fn a_version_4_file_without_the_fixed_chunk_layout_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    let missing = "a version 4 index must have a chunk_layout";
    let differs = "chunk_layout does not describe the layout of a uint8 chunk entry";
    type Edit = fn(&mut serde_json::Value);
    let cases: [(&str, Edit, &str); 9] = [
        (
            "missing",
            |m| {
                m.as_object_mut().unwrap().remove("chunk_layout");
            },
            missing,
        ),
        (
            "null",
            |m| m["chunk_layout"] = serde_json::Value::Null,
            missing,
        ),
        (
            "array-name",
            |m| m["chunk_layout"][2]["name"] = "ids".into(),
            differs,
        ),
        (
            "nodes-dtype",
            |m| m["chunk_layout"][0]["dtype"] = "uint16".into(),
            differs,
        ),
        (
            "splits-dtype",
            |m| m["chunk_layout"][1]["dtype"] = "float32".into(),
            differs,
        ),
        (
            "shape",
            |m| m["chunk_layout"][0]["shape"] = serde_json::json!(["M", 10]),
            differs,
        ),
        (
            "column",
            |m| m["chunk_layout"][0]["columns"][9] = "leaf_end".into(),
            differs,
        ),
        (
            "order",
            |m| m["chunk_layout"].as_array_mut().unwrap().swap(1, 2),
            differs,
        ),
        (
            "extra-array",
            |m| {
                m["chunk_layout"]
                    .as_array_mut()
                    .unwrap()
                    .push(serde_json::json!({"name": "pad", "dtype": "uint8", "shape": [0]}))
            },
            differs,
        ),
    ];
    for (label, edit, message) in cases {
        let bad = dir.path().join(format!("legend-{label}.kdf"));
        mutate_rehashed(&good, &bad, "metadata.json.zst", |raw| {
            let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
            edit(&mut value);
            *raw = serde_json::to_vec(&value).unwrap();
        });
        assert_invalid(open_error(&bad), message);
        assert_invalid(read_kdf_version(&bad).unwrap_err(), message);
        assert_invalid(read_kdf_workspace(&bad).unwrap_err(), message);
        assert_invalid(
            verify_kdf_counts::<u8>(&bad, roomy(), &Progress::none()).unwrap_err(),
            message,
        );
    }
}

/// A version 3 file reads, verifies and answers as the version 4 file it was
/// made from, and its upgrade is that file's metadata and integrity
/// directory with every other entry's stored bytes unchanged.
#[test]
fn a_version_3_file_reads_and_upgrades_to_what_the_writer_writes() {
    let dir = tempfile::tempdir().unwrap();
    let generic = write_tiny_u8(dir.path(), "generic.kdf", 2);
    let sourced = write_sourced(dir.path());
    let not_rewritten = |entries: &StoredEntries| {
        let mut kept: StoredEntries = entries
            .iter()
            .filter(|(name, _)| name != "metadata.json.zst" && name != "content_hash.json.zst")
            .cloned()
            .collect();
        kept.sort();
        kept
    };
    for current in [generic, sourced] {
        let older = current.with_extension("v3.kdf");
        as_version_3(&current, &older);
        assert!(metadata_json(&older).get("chunk_layout").is_none());
        assert_eq!(metadata_json(&older)["version"], 3);
        assert_eq!(read_kdf_version(&older).unwrap(), 3);
        assert_eq!(
            read_kdf_workspace(&older).unwrap(),
            read_kdf_workspace(&current).unwrap()
        );
        verify_kdf_counts::<u8>(&older, roomy(), &Progress::none()).unwrap();
        let (old_file, new_file) = (
            KdfFile::<u8>::open(&older, roomy()).unwrap(),
            KdfFile::<u8>::open(&current, roomy()).unwrap(),
        );
        assert_ne!(old_file.content_xxh128(), new_file.content_xxh128());
        for tree in 0..new_file.tree_count() {
            for chunk in 0..new_file.chunk_count(tree).unwrap() {
                assert_eq!(
                    format!("{:?}", old_file.decoded_chunk(tree as u32, chunk as u32)),
                    format!("{:?}", new_file.decoded_chunk(tree as u32, chunk as u32)),
                );
            }
        }
        for feature in 0..3 {
            assert_eq!(
                old_file.vector(feature).unwrap(),
                new_file.vector(feature).unwrap()
            );
        }
        drop((old_file, new_file));

        let before = read_stored(&older);
        upgrade_kdf(&older, &Progress::none()).unwrap();
        assert_eq!(read_kdf_version(&older).unwrap(), KDF_FORMAT_VERSION);
        verify_kdf_counts::<u8>(&older, roomy(), &Progress::none()).unwrap();
        let (upgraded, written) = (read_stored(&older), read_stored(&current));
        for name in ["metadata.json.zst", "content_hash.json.zst"] {
            assert_eq!(
                decode_entry(&upgraded, name),
                decode_entry(&written, name),
                "{name}"
            );
        }
        assert_eq!(not_rewritten(&upgraded), not_rewritten(&before));

        // A current file is left byte for byte as it is.
        let bytes = std::fs::read(&older).unwrap();
        upgrade_kdf(&older, &Progress::none()).unwrap();
        assert_eq!(std::fs::read(&older).unwrap(), bytes);
    }
}

/// An upgrade asked to stop leaves the version 3 file as it was, and nothing
/// beside it.
#[test]
fn a_cancelled_upgrade_leaves_the_file_as_it_was() {
    let dir = tempfile::tempdir().unwrap();
    let current = write_tiny_u8(dir.path(), "current.kdf", 1);
    let older = dir.path().join("older.kdf");
    as_version_3(&current, &older);
    let bytes = std::fs::read(&older).unwrap();
    let stop = std::sync::atomic::AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&stop);
    assert!(matches!(
        upgrade_kdf(&older, &progress),
        Err(KdfError::Cancelled(_))
    ));
    assert_eq!(std::fs::read(&older).unwrap(), bytes);
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names.len(), 2, "{names:?}");
}

#[test]
fn missing_unexpected_and_duplicate_entries_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);

    let mut missing_entries = read_stored(&good);
    missing_entries.retain(|(name, _)| !name.starts_with("features/corpus."));
    let missing = dir.path().join("missing.kdf");
    write_stored(&missing, &missing_entries);
    assert_invalid(
        open_error(&missing),
        "archive entry set mismatch: the metadata implies 6 entries and the archive has 5; \
         \"features/corpus.3.2.uint8.frames\" is missing",
    );

    let mut unexpected_entries = read_stored(&good);
    unexpected_entries.push((
        "trees/0/chunks/0/vectors.3.2.uint8.zst".into(),
        zstd::encode_all(Cursor::new([0u8; 12]), 3).unwrap(),
    ));
    let unexpected = dir.path().join("unexpected-layout-entry.kdf");
    write_stored(&unexpected, &unexpected_entries);
    assert_invalid(
        open_error(&unexpected),
        "archive entry set mismatch: the metadata implies 6 entries and the archive has 7; \
         \"trees/0/chunks/0/vectors.3.2.uint8.zst\" is unexpected",
    );

    let mut duplicate_entries = read_stored(&good);
    let metadata = duplicate_entries
        .iter()
        .find(|(name, _)| name == "metadata.json.zst")
        .unwrap()
        .1
        .clone();
    // zip refuses to write duplicate names itself. Write an equal-length
    // placeholder, then rename both its local and central-directory records in
    // the finished bytes, as a malformed producer could.
    const PLACEHOLDER: &[u8] = b"duplicat.json.zst";
    const DUPLICATE: &[u8] = b"metadata.json.zst";
    assert_eq!(PLACEHOLDER.len(), DUPLICATE.len());
    duplicate_entries.push((String::from_utf8(PLACEHOLDER.to_vec()).unwrap(), metadata));
    let duplicate = dir.path().join("duplicate.kdf");
    write_stored(&duplicate, &duplicate_entries);
    let mut bytes = std::fs::read(&duplicate).unwrap();
    let mut replacements = 0;
    for offset in 0..=bytes.len() - PLACEHOLDER.len() {
        if &bytes[offset..offset + PLACEHOLDER.len()] == PLACEHOLDER {
            bytes[offset..offset + DUPLICATE.len()].copy_from_slice(DUPLICATE);
            replacements += 1;
        }
    }
    assert_eq!(
        replacements, 2,
        "local and central ZIP names must be replaced"
    );
    std::fs::write(&duplicate, bytes).unwrap();
    assert_invalid(open_error(&duplicate), "duplicate ZIP entry");
}

/// Assert that `error` is the `Io` error of kind `InvalidData` a frame that
/// does not decode gives, naming `what`.
fn assert_undecodable(error: KdfError, what: &str) {
    match error {
        KdfError::IoPath { source: e, .. } => {
            assert_eq!(e.kind(), std::io::ErrorKind::InvalidData, "{e}");
            let expected = format!("zstd decode failed for {what}");
            assert!(
                e.to_string().contains(&expected),
                "expected {expected:?}, got {e}"
            );
        }
        other => panic!("expected an undecodable-frame Io error for {what}, got {other:?}"),
    }
}

/// Memory running out while a frame is decoded is not reported as a damaged
/// frame.
#[test]
fn memory_running_out_in_a_decode_keeps_its_kind() {
    let error = crate::read::frame_decode_error("a.zst", std::io::ErrorKind::OutOfMemory.into());
    assert!(
        matches!(&error, KdfError::Io(e) if e.kind() == std::io::ErrorKind::OutOfMemory
            && e.to_string() == "zstd decode failed for a.zst: out of memory"),
        "unexpected: {error:?}"
    );
}

/// A truncated frame is a damaged one whatever the limit. The one-call decoder
/// cannot size it, so it reserves the whole limit first. No allocation can be
/// `usize::MAX` bytes, so that is refused on every platform without asking the
/// system for memory.
#[test]
fn a_truncated_frame_is_damaged_under_a_limit_too_large_to_reserve() {
    let frame = sfmtool_archive_io::zstd_compress(b"{}", 3).unwrap();
    let decode = |stored| crate::read::decode_json_entry("a.zst", stored, usize::MAX);
    assert_eq!(decode(&frame).unwrap(), b"{}");

    let error = decode(&frame[..frame.len() - 1]).unwrap_err();
    assert!(
        matches!(&error, KdfError::Io(e) if e.kind() == std::io::ErrorKind::InvalidData
            && e.to_string().starts_with("zstd decode failed for a.zst: ")),
        "unexpected: {error:?}"
    );
}

/// A frame that does not decode is a file the verifier cannot read, whether
/// it is a single-frame `.zst` entry or one block of a `.frames` corpus: both
/// are an `Io` error, which `verify_kdf` returns as an error rather than as a
/// verdict, as every format's verifier treats an entry that does not decode.
#[test]
fn an_undecodable_frame_is_an_io_error_for_either_kind_of_entry() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);

    // A tree chunk is a single-frame entry: cut short, it no longer decodes.
    let mut entries = read_stored(&good);
    let chunk = entry_starting_with(&entries, "trees/0/chunks/0/chunk.");
    stored_mut(&mut entries, &chunk).truncate(5);
    let truncated = dir.path().join("truncated-chunk.kdf");
    write_stored(&truncated, &entries);
    assert_undecodable(
        verify_kdf_counts::<u8>(&truncated, roomy(), &Progress::none()).unwrap_err(),
        &chunk,
    );
    assert_undecodable(
        verify_kdf(&truncated, &Progress::none()).unwrap_err(),
        &chunk,
    );

    // The descriptor corpus is one entry of frames back to back. Overwriting
    // the first frame's magic number leaves every offset in place and the
    // ZIP record whole, so the only fault is a frame that does not decode.
    let mut entries = read_stored(&good);
    let corpus = entry_starting_with(&entries, "features/corpus.");
    stored_mut(&mut entries, &corpus)[..4].copy_from_slice(&[0; 4]);
    let damaged = dir.path().join("damaged-corpus-frame.kdf");
    write_stored(&damaged, &entries);
    assert_undecodable(
        verify_kdf_counts::<u8>(&damaged, roomy(), &Progress::none()).unwrap_err(),
        "descriptor block 0",
    );
    assert_undecodable(
        verify_kdf(&damaged, &Progress::none()).unwrap_err(),
        "descriptor block 0",
    );
}

/// A `.zst` entry is one zstd frame. `metadata.json.zst` stored as two frames
/// decodes to the same bytes, so every digest still holds, and the reader, the
/// verifier and the summary each refuse it for its frames.
#[test]
fn a_zst_entry_of_two_frames_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    let mut entries = read_stored(&good);
    let metadata = decode_entry(&entries, "metadata.json.zst");
    let (head, tail) = metadata.split_at(metadata.len() / 2);
    *stored_mut(&mut entries, "metadata.json.zst") = [
        zstd::encode_all(Cursor::new(head), 3).unwrap(),
        zstd::encode_all(Cursor::new(tail), 3).unwrap(),
    ]
    .concat();
    assert_eq!(decode_entry(&entries, "metadata.json.zst"), metadata);
    let two_frames = dir.path().join("two-frames.kdf");
    write_stored(&two_frames, &entries);

    let message = "metadata.json.zst is not one zstd frame";
    assert_invalid(open_error(&two_frames), message);
    let (valid, errors) = verify_kdf(&two_frames, &Progress::none()).unwrap();
    assert!(!valid);
    assert!(
        errors.len() == 1 && errors[0].contains(message),
        "{errors:?}"
    );
    assert_invalid(kdf_summary(&two_frames, 1 << 20).unwrap_err(), message);
}

/// A block of a `.frames` corpus is one zstd frame. The first descriptor
/// block stored as two frames, or as its frame followed by a skippable frame,
/// decodes to the same bytes, so every digest still holds once the offsets
/// are rewritten; opening reads no block, and reading the block, the full
/// verification and the verifier each refuse it, naming the block.
#[test]
fn a_corpus_block_that_is_not_exactly_one_frame_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    // A skippable frame: its magic number, a 4-byte length, then that many bytes.
    let skippable = [
        &0x184D_2A50_u32.to_le_bytes()[..],
        &3_u32.to_le_bytes(),
        &[1, 2, 3],
    ]
    .concat();
    type Restore = Box<dyn Fn(&[u8]) -> Vec<u8>>;
    let cases: [(&str, Restore); 2] = [
        (
            "two-frames",
            Box::new(|frame| {
                let raw = zstd::decode_all(Cursor::new(frame)).unwrap();
                let (head, tail) = raw.split_at(raw.len() / 2);
                [
                    zstd::encode_all(Cursor::new(head), 3).unwrap(),
                    zstd::encode_all(Cursor::new(tail), 3).unwrap(),
                ]
                .concat()
            }),
        ),
        (
            "skippable-after",
            Box::new(move |frame| [frame, &skippable].concat()),
        ),
    ];
    let expected = KdfFile::<u8>::open(&good, roomy())
        .unwrap()
        .descriptor_block_vectors(0)
        .unwrap();
    for (case, restore) in cases {
        let bad = dir.path().join(format!("{case}.kdf"));
        restore_frame_rehashed(
            &good,
            &bad,
            "features/corpus.",
            "features/block_offsets.",
            0,
            restore,
        );
        let entries = read_stored(&bad);
        let block = &container_frames(&entries, "features/corpus.", "features/block_offsets.")[0];
        assert_eq!(
            zstd::decode_all(Cursor::new(block)).unwrap(),
            expected,
            "{case} decodes"
        );

        let message = "descriptor block 0 is not one zstd frame";
        let file = KdfFile::<u8>::open(&bad, roomy()).unwrap();
        assert_invalid(file.descriptor_block_vectors(0).unwrap_err(), message);
        assert_invalid(
            verify_kdf_counts::<u8>(&bad, roomy(), &Progress::none()).unwrap_err(),
            message,
        );
        let (valid, errors) = verify_kdf(&bad, &Progress::none()).unwrap();
        assert!(!valid, "{case}");
        assert!(
            errors.len() == 1 && errors[0].contains(message),
            "{case}: {errors:?}"
        );
    }
}

/// A version this build does not read is refused for its version before any
/// other field is parsed, so a newer version that gives a required field
/// another type is refused with the version message, not a JSON error, by
/// every entry point that reads the metadata.
#[test]
fn a_newer_version_that_retypes_a_required_field_is_refused_for_its_version() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    let newer = dir.path().join("newer.kdf");
    mutate_rehashed(&good, &newer, "metadata.json.zst", |raw| {
        let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
        value["version"] = 5.into();
        value["feature_count"] = "many".into();
        value["trees"] = serde_json::json!({"0": []});
        *raw = serde_json::to_vec(&value).unwrap();
    });
    let message =
        "this is a version 5 index and this build reads versions 3 to 4; rebuild the index";
    assert_invalid(open_error(&newer), message);
    assert_invalid(read_kdf_version(&newer).unwrap_err(), message);
    assert_invalid(read_kdf_workspace(&newer).unwrap_err(), message);
    assert_invalid(kdf_summary(&newer, 1 << 20).unwrap_err(), message);
    assert_invalid(upgrade_kdf(&newer, &Progress::none()).unwrap_err(), message);
    assert_invalid(
        verify_kdf_counts::<u8>(&newer, roomy(), &Progress::none()).unwrap_err(),
        message,
    );
    assert_eq!(
        verify_kdf(&newer, &Progress::none()).unwrap(),
        (false, vec![format!("invalid KDF format: {message}")])
    );

    // The same fields at a version this build reads are a JSON error, so the
    // refusal above is the version check's and not the typed parse's.
    let retyped = dir.path().join("retyped.kdf");
    mutate_rehashed(&good, &retyped, "metadata.json.zst", |raw| {
        let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
        value["feature_count"] = "many".into();
        *raw = serde_json::to_vec(&value).unwrap();
    });
    assert!(matches!(
        unwrap_named(open_error(&retyped)),
        KdfError::Json(_)
    ));
}

/// `target_chunk_bytes` is a positive integer: a reader refuses 0, though it
/// is advisory and nothing a reader does depends on its value.
#[test]
fn a_target_chunk_size_of_zero_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    let zero = dir.path().join("zero-target.kdf");
    mutate_rehashed(&good, &zero, "metadata.json.zst", |raw| {
        let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
        value["target_chunk_bytes"] = 0.into();
        *raw = serde_json::to_vec(&value).unwrap();
    });
    let message = "target_chunk_bytes must be positive";
    assert_invalid(open_error(&zero), message);
    assert_invalid(read_kdf_version(&zero).unwrap_err(), message);
    assert_eq!(
        verify_kdf(&zero, &Progress::none()).unwrap(),
        (false, vec![format!("invalid KDF format: {message}")])
    );
}

fn sources() -> KdfSiftSources {
    KdfSiftSources {
        workspace: KdfWorkspaceMetadata {
            absolute_path: "unused".into(),
            relative_path: ".".into(),
            contents: KdfWorkspaceContents {
                feature_tool: "sfmtool".into(),
                feature_type: "sift-sfmtool".into(),
                feature_options: serde_json::json!({}),
                feature_prefix_dir: "features/sift".into(),
            },
        },
        image_names: vec!["bull.jpg".into(), "other.jpg".into()],
        feature_tool_hashes: vec![[1; 16], [2; 16]],
        sift_content_hashes: vec![[3; 16], [4; 16]],
        origins: vec![
            FeatureOrigin {
                image_index: 0,
                image_feature_index: 0,
            },
            FeatureOrigin {
                image_index: 0,
                image_feature_index: 1,
            },
            FeatureOrigin {
                image_index: 1,
                image_feature_index: 0,
            },
        ],
        geometry: vec![
            [[1.0, 2.0], [1.0, 0.0], [0.0, 1.0]],
            [[3.0, 4.0], [2.0, 0.0], [0.0, 2.0]],
            [[5.0, 6.0], [3.0, 0.0], [0.0, 3.0]],
        ],
    }
}

fn write_sourced(dir: &Path) -> PathBuf {
    let path = dir.join("sourced.kdf");
    let mut vectors = vec![0u8; 3 * 128];
    vectors[128] = 1;
    vectors[256] = 9;
    let mut data = tiny_u8(&[0, 0, 1, 1, 9, 9], 1);
    data.vectors = &vectors;
    data.dimension = 128;
    write_kdf(
        &path,
        &data,
        Some(&sources()),
        &KdfWriteOptions {
            origin_block_rows: 3,
            target_descriptor_block_bytes: 128,
            ..Default::default()
        },
        &Progress::none(),
    )
    .unwrap();
    path
}

#[test]
fn invalid_and_duplicate_origins_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_sourced(dir.path());

    let invalid = dir.path().join("invalid-image.kdf");
    mutate_rehashed(&good, &invalid, "origins/0/image_indexes.", |raw| {
        set_u32(raw, 0, 7);
    });
    assert_invalid(
        verify_kdf_counts::<u8>(&invalid, roomy(), &Progress::none()).unwrap_err(),
        "origin image index out of range",
    );

    // A search reads the ranges of every image first, so a damaged block fails
    // it whichever image it is for, every time, with the error of the block.
    let file = KdfFile::<u8>::open(&invalid, roomy()).unwrap();
    for image in [0, 1, 1] {
        assert_eq!(
            file.image_feature_span(image, &Progress::none())
                .unwrap_err()
                .to_string(),
            file.resolve_origins(&[0]).unwrap_err().to_string(),
        );
    }

    let duplicate = dir.path().join("duplicate-origin.kdf");
    mutate_rehashed(
        &good,
        &duplicate,
        "origins/0/image_feature_indexes.",
        |raw| set_u32(raw, 1, 0),
    );
    assert_invalid(
        verify_kdf_counts::<u8>(&duplicate, roomy(), &Progress::none()).unwrap_err(),
        "invalid or duplicate feature origin",
    );
}

#[test]
fn nonfinite_and_missing_sift_geometry_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_sourced(dir.path());

    let nonfinite = dir.path().join("nonfinite-geometry.kdf");
    mutate_frame_rehashed(
        &good,
        &nonfinite,
        "features/geometry.",
        "features/geometry_block_offsets.",
        0,
        |raw| raw[..4].copy_from_slice(&f32::NAN.to_le_bytes()),
    );
    let file = KdfFile::<u8>::open(&nonfinite, roomy()).unwrap();
    assert_eq!(file.io_stats().read_calls, 0);
    assert_invalid(
        file.feature_geometry(0).unwrap_err(),
        "geometry block contains non-finite value",
    );
    assert_invalid(
        verify_kdf_counts::<u8>(&nonfinite, roomy(), &Progress::none()).unwrap_err(),
        "geometry block contains non-finite value",
    );

    let mut entries = read_stored(&good);
    entries.retain(|(name, _)| !name.starts_with("features/geometry."));
    let missing = dir.path().join("missing-geometry.kdf");
    write_stored(&missing, &entries);
    assert_invalid(open_error(&missing), "archive entry set mismatch");

    let wrong_width = dir.path().join("wrong-sift-width.kdf");
    mutate_rehashed(&good, &wrong_width, "metadata.json.zst", |raw| {
        let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
        value["dimension"] = 127.into();
        *raw = serde_json::to_vec(&value).unwrap();
    });
    assert_invalid(
        open_error(&wrong_width),
        "SIFT references require unchanged 128-D uint8 descriptors",
    );
}

/// A tree index equal to the tree count and one far past it.
#[test]
fn a_tree_index_past_the_forest_is_none() {
    let dir = tempfile::tempdir().unwrap();
    let file = KdfFile::<u8>::open(&write_tiny_u8(dir.path(), "two.kdf", 2), roomy()).unwrap();
    assert_eq!(file.tree_count(), 2);
    assert!(file.root(1).is_some());
    assert_eq!(file.chunk_count(1), Some(1));
    assert_eq!(file.tree_node_count(1), Some(3));
    for tree in [2, usize::MAX] {
        assert_eq!(file.root(tree), None);
        assert_eq!(file.chunk_count(tree), None);
        assert_eq!(file.tree_node_count(tree), None);
    }
}

#[test]
fn unvisited_chunks_stay_unread_and_warm_chunks_cost_no_io() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chunked.kdf");
    let vectors = [0, 0, 1, 1, 9, 9];
    write_kdf(
        &path,
        &tiny_u8(&vectors, 1),
        None,
        &KdfWriteOptions {
            target_chunk_bytes: 90,
            target_descriptor_block_bytes: 2,
            ..Default::default()
        },
        &Progress::none(),
    )
    .unwrap();
    let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
    assert!(file.metadata().trees[0].chunks.len() > 1);
    assert_eq!(file.io_stats().read_calls, 0);

    let root = file.root(0).unwrap();
    file.node(0, root).unwrap();
    let cold = file.io_stats();
    assert!(cold.read_calls > 0);
    let total: u64 = file.metadata().trees[0]
        .chunks
        .iter()
        .map(|chunk| chunk.decoded_bytes)
        .sum();
    assert!(cold.decoded_bytes < total, "an unvisited chunk was decoded");

    file.node(0, root).unwrap();
    let warm = file.io_stats();
    assert_eq!(warm.read_calls, cold.read_calls);
    assert_eq!(warm.decoded_bytes, cold.decoded_bytes);
    assert!(warm.cache_hits > cold.cache_hits);
}

/// One of each form the image-name rule refuses.
const REFUSED_IMAGE_NAMES: &[&str] = &[
    "",
    "../x.jpg",
    "a/../b.jpg",
    "./a/b.jpg",
    "a/./b.jpg",
    "a//b.jpg",
    "a/b/",
    "a\\b.jpg",
    "/abs/x.jpg",
    "//server/share/x.jpg",
    "C:/x.jpg",
    "C:x.jpg",
    "a\0b.jpg",
];

/// Write `sources` beside the descriptors `write_sourced` uses.
fn write_with_sources(path: &Path, sources: &KdfSiftSources) -> Result<(), KdfError> {
    let mut vectors = vec![0u8; 3 * 128];
    vectors[128] = 1;
    vectors[256] = 9;
    let mut data = tiny_u8(&[0, 0, 1, 1, 9, 9], 1);
    data.vectors = &vectors;
    data.dimension = 128;
    write_kdf(
        path,
        &data,
        Some(sources),
        &KdfWriteOptions::default(),
        &Progress::none(),
    )
}

#[test]
fn write_refuses_each_image_name_form_and_keeps_accepted_names() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("names.kdf");
    for &name in REFUSED_IMAGE_NAMES {
        let mut bad = sources();
        bad.image_names[1] = name.to_string();
        let error = write_with_sources(&path, &bad).unwrap_err();
        assert_invalid_data(error, &format!("image name 1 {name:?}"));
        assert!(!path.exists(), "{name:?} left a file behind");
    }
    let mut duplicate = sources();
    duplicate.image_names[1] = duplicate.image_names[0].clone();
    assert_invalid_data(
        write_with_sources(&path, &duplicate).unwrap_err(),
        "image name 1 \"bull.jpg\" repeats image name 0",
    );

    let mut accepted = sources();
    accepted.image_names = vec![
        "photos of the park/Fotos/Straße/写真 ü.jpg".into(),
        "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/frame_0001.jpg".into(),
    ];
    write_with_sources(&path, &accepted).unwrap();
    let file = KdfFile::<u8>::open(&path, roomy()).unwrap();
    assert_eq!(file.image_table().unwrap().names, accepted.image_names);
}

/// Every way of opening the file at `path` refuses it with `expected`, and the
/// verifier reports `expected` as the file's one error.
fn assert_refused_at_open_and_by_verify(path: &Path, expected: &str) {
    assert_invalid(open_error(path), expected);
    assert_invalid(crate::read_kdf_version(path).unwrap_err(), expected);
    assert_invalid(
        verify_kdf_counts::<u8>(path, roomy(), &Progress::none()).unwrap_err(),
        expected,
    );
    let (valid, errors) = crate::verify_kdf(path, &Progress::none()).unwrap();
    assert!(!valid);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains(expected), "{errors:?}");
}

#[test]
fn open_and_verify_refuse_each_image_name_form() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_sourced(dir.path());
    let bad = dir.path().join("bad-name.kdf");
    for &name in REFUSED_IMAGE_NAMES {
        mutate_rehashed(&good, &bad, "images/names.json.zst", |raw| {
            *raw = serde_json::to_vec(&["bull.jpg", name]).unwrap();
        });
        assert_refused_at_open_and_by_verify(&bad, &format!("image name 1 {name:?}"));
    }
}

/// An image appears in a file once. The digests of the crafted file are
/// refreshed, so the repeat is the only thing wrong with it.
#[test]
fn open_and_verify_refuse_a_repeated_image_name() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_sourced(dir.path());
    let bad = dir.path().join("repeat.kdf");
    mutate_rehashed(&good, &bad, "images/names.json.zst", |raw| {
        *raw = serde_json::to_vec(&["bull.jpg", "bull.jpg"]).unwrap();
    });
    assert_refused_at_open_and_by_verify(&bad, "image name 1 \"bull.jpg\" repeats image name 0");
}

/// The images section is hashed when the file is opened, so a table whose
/// digest was not refreshed is refused there.
#[test]
fn open_refuses_an_image_table_that_does_not_match_its_digest() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_sourced(dir.path());
    let bad = dir.path().join("stale-digest.kdf");
    let mut entries = read_stored(&good);
    let names = serde_json::to_vec(&["bull.jpg", "renamed.jpg"]).unwrap();
    replace_decoded(&mut entries, "images/names.json.zst", &names);
    write_stored(&bad, &entries);
    let error = unwrap_named(open_error(&bad));
    assert!(
        matches!(&error, KdfError::Integrity(m) if m.contains("images section hash mismatch")),
        "{error}"
    );
}

/// Change `metadata.json` of the file at `good` as `edit` says and write the
/// result at `bad`, with every digest refreshed.
fn edit_metadata(good: &Path, bad: &Path, edit: impl FnOnce(&mut serde_json::Value)) {
    mutate_rehashed(good, bad, "metadata.json.zst", |raw| {
        let mut value: serde_json::Value = serde_json::from_slice(raw).unwrap();
        edit(&mut value);
        *raw = serde_json::to_vec(&value).unwrap();
    });
}

/// The metadata of a small file can declare any number of origin blocks, two
/// entries each, so the reader counts the entries it implies rather than
/// building their names. 60,000 one-row blocks are few enough for a reader
/// that does build them to finish, and its message then lacks the counts.
#[test]
fn a_declared_count_of_origin_blocks_is_compared_with_the_archive() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_sourced(dir.path());
    let bad = dir.path().join("many-origin-blocks.kdf");
    edit_metadata(&good, &bad, |value| {
        value["feature_count"] = 60_000.into();
        value["origin_block_rows"] = 1.into();
        let chunk = &mut value["trees"][0]["chunks"][0];
        chunk["feature_count"] = 60_000.into();
        chunk["decoded_bytes"] = (41 * 3 + 4 * 60_000).into();
    });
    let error = KdfFile::<u8>::open(&bad, KdfOpenOptions::default())
        .err()
        .expect("the archive lacks the declared origin blocks");
    assert_invalid(
        error,
        "archive entry set mismatch: the metadata implies 120012 entries and the archive has 14; \
         \"features/storage_rows.60000.uint32.zst\" is missing",
    );
}

/// `origin_block_rows` and `workspace` are present exactly when the file has
/// SIFT sources, each on its own.
#[test]
fn each_source_field_is_present_exactly_with_sift_sources() {
    let dir = tempfile::tempdir().unwrap();
    let generic = write_tiny_u8(dir.path(), "generic.kdf", 1);
    let sourced = write_sourced(dir.path());
    let donor = metadata_json(&sourced);
    let bad = dir.path().join("bad.kdf");
    for field in ["origin_block_rows", "workspace"] {
        edit_metadata(&generic, &bad, |value| value[field] = donor[field].clone());
        assert_refused_at_open_and_by_verify(
            &bad,
            "invalid SIFT source metadata: origin_block_rows and workspace must both be absent \
             when feature_source is \"none\"",
        );
        edit_metadata(&sourced, &bad, |value| {
            value.as_object_mut().unwrap().remove(field).unwrap();
        });
        assert_refused_at_open_and_by_verify(
            &bad,
            "invalid SIFT source metadata: origin_block_rows and workspace must both be present \
             when feature_source is \"sift_files\"",
        );
    }
    edit_metadata(&sourced, &bad, |value| {
        value["origin_block_rows"] = 0.into()
    });
    assert_refused_at_open_and_by_verify(&bad, "origin_block_rows must be positive");
}

/// The three digests of the source sections are absent from a generic file,
/// each on its own.
#[test]
fn a_generic_file_with_one_source_digest_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    let bad = dir.path().join("bad.kdf");
    for field in ["images_xxh128", "origins_xxh128", "geometry_xxh128"] {
        let mut entries = read_stored(&good);
        let raw = decode_entry(&entries, "content_hash.json.zst");
        let mut value: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        value[field] = "0".repeat(32).into();
        let mut hashes: ContentHash = serde_json::from_value(value).unwrap();
        hashes.content_xxh128 = format_hash(crate::read::compose_content_hash(&hashes).unwrap());
        let raw = serde_json::to_vec(&hashes).unwrap();
        replace_decoded(&mut entries, "content_hash.json.zst", &raw);
        write_stored(&bad, &entries);
        assert_refused_at_open_and_by_verify(&bad, "source hash fields mismatch feature source");
    }
}

/// A tree over three features holds three feature IDs and at most five nodes.
/// The chunk's entry is renamed to match what the metadata declares, so its
/// counts are the only thing wrong with the file that opening it looks at.
#[test]
fn chunk_counts_that_cannot_be_a_tree_over_the_features_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    let path = dir.path().join("declared.kdf");
    let declare = |nodes: u64, features: u64| {
        edit_metadata(&good, &path, |value| {
            value["trees"][0]["chunks"][0] = serde_json::json!({
                "node_count": nodes,
                "feature_count": features,
                "decoded_bytes": 41 * nodes + 4 * features,
            });
        });
        let mut entries = read_stored(&path);
        let name = entry_starting_with(&entries, "trees/0/chunks/0/chunk.");
        let entry = entries.iter_mut().find(|(n, _)| *n == name).unwrap();
        entry.0 = format!("trees/0/chunks/0/chunk.{nodes}.{features}.uint8.zst");
        write_stored(&path, &entries);
    };
    declare(5, 3);
    assert!(KdfFile::<u8>::open(&path, roomy()).is_ok());
    for (nodes, features) in [(6, 3), (3, 2), (3, 4)] {
        declare(nodes, features);
        assert_refused_at_open_and_by_verify(
            &path,
            &format!(
                "the chunks of tree 0 declare {features} feature IDs and {nodes} nodes, which \
                 cannot be a tree over 3 features"
            ),
        );
    }
}

/// The verifier checks a vector against the splits above its own leaf: all of
/// them, and none from a subtree it has already left.
#[test]
fn split_constraints_follow_the_path_to_each_leaf() {
    let dir = tempfile::tempdir().unwrap();
    let leaf = |start| KdfNode::Leaf { start, len: 1 };
    let split = |split_dimension, left, right| KdfNode::Internal {
        split_dimension,
        split: 5,
        left,
        right,
    };
    let vectors = [0u8, 0, 0, 9, 9, 0];
    let mut data = tiny_u8(&vectors, 1);
    data.trees[0].nodes = vec![split(0, 1, 4), split(1, 2, 3), leaf(0), leaf(1), leaf(2)];
    let good = dir.path().join("good.kdf");
    let options = KdfWriteOptions {
        target_descriptor_block_bytes: 2,
        ..Default::default()
    };
    write_kdf(&good, &data, None, &options, &Progress::none()).unwrap();
    let verified = verify_kdf_counts::<u8>(&good, roomy(), &Progress::none()).unwrap();
    assert_eq!(verified.features, 3);

    // Feature 1 is two levels down; move it across the root's split only.
    let bad = dir.path().join("bad.kdf");
    mutate_frame_rehashed(
        &good,
        &bad,
        "features/corpus.",
        "features/block_offsets.",
        1,
        |raw| raw[0] = 9,
    );
    assert_invalid(
        verify_kdf_counts::<u8>(&bad, roomy(), &Progress::none()).unwrap_err(),
        "tree 0 violates a split constraint",
    );
}

/// Entry names declare the sizes the summary adds up, and can declare any.
#[test]
fn declared_sizes_that_overflow_are_refused_by_the_summary() {
    let dir = tempfile::tempdir().unwrap();
    let mut entries = read_stored(&write_tiny_u8(dir.path(), "good.kdf", 1));
    entries.push((format!("other.{}.uint8.zst", u64::MAX), Vec::new()));
    let bad = dir.path().join("bad.kdf");
    write_stored(&bad, &entries);
    assert_invalid(
        kdf_summary(&bad, 1 << 20).unwrap_err(),
        "the entries' declared sizes overflow",
    );
}

/// The error of opening the file at `path` under `options`, as its message,
/// whose first words name the kind of the error.
fn open_message(path: &Path, options: KdfOpenOptions) -> String {
    problem_in(open_error_with(path, options), path).to_string()
}

/// The error of opening `path` with `options`.
fn open_error_with(path: &Path, options: KdfOpenOptions) -> KdfError {
    match KdfFile::<u8>::open(path, options) {
        Ok(_) => panic!("malformed KDF unexpectedly opened: {}", path.display()),
        Err(error) => error,
    }
}

/// Set element `index` of the `uint64` offsets entry named by `prefix` to what
/// `value` makes of the array.
fn set_offset(
    entries: &mut StoredEntries,
    prefix: &str,
    index: usize,
    value: impl Fn(&[u64]) -> u64,
) {
    let name = entry_starting_with(entries, prefix);
    let raw = decode_entry(entries, &name);
    let mut offsets: Vec<u64> = bytemuck::pod_read_unaligned::<[u64; 4]>(&raw).to_vec();
    offsets[index] = value(&offsets);
    replace_decoded(entries, &name, bytemuck::cast_slice(&offsets));
}

/// Opening checks the digests, the lengths and the frame offsets of what it
/// reads. A digest is refreshed only in the row whose check comes after it.
#[test]
fn open_refuses_entries_that_break_a_digest_a_length_or_an_offset_rule() {
    let dir = tempfile::tempdir().unwrap();
    let generic = write_tiny_u8(dir.path(), "generic.kdf", 1);
    let sourced = write_sourced(dir.path());
    let bad = dir.path().join("bad.kdf");
    let corpus_bytes = stored(&read_stored(&generic), "features/corpus.3.2.uint8.frames").len();
    let geometry_bytes = stored(
        &read_stored(&sourced),
        "features/geometry.3.3.2.float32.frames",
    )
    .len();
    const ROWS: &str = "features/storage_rows.3.uint32.zst";
    const BLOCKS: &str = "features/block_offsets.";
    const GEOMETRY: &str = "features/geometry_block_offsets.";
    fn set_rows(entries: &mut StoredEntries, rows: &[u32]) {
        replace_decoded(entries, ROWS, bytemuck::cast_slice(rows));
    }
    type Edit = fn(&mut StoredEntries);
    let cases: [(&Path, Edit, String); 14] = [
        (
            &generic,
            |e| {
                let raw = decode_entry(e, "metadata.json.zst");
                let mut value: serde_json::Value = serde_json::from_slice(&raw).unwrap();
                value["target_chunk_bytes"] = 1.into();
                let raw = serde_json::to_vec(&value).unwrap();
                replace_decoded(e, "metadata.json.zst", &raw);
            },
            "integrity mismatch: metadata hash mismatch".into(),
        ),
        (
            &generic,
            |e| set_rows(e, &[1, 0, 2]),
            "integrity mismatch: storage-row hash mismatch".into(),
        ),
        (
            &generic,
            |e| set_rows(e, &[0, 1]),
            format!("shape mismatch: {ROWS} decodes to 8 bytes, expected 12"),
        ),
        (
            &generic,
            |e| set_rows(e, &[0, 1, 2, 3]),
            format!("shape mismatch: {ROWS} decodes to more than the expected 12 bytes"),
        ),
        (
            &generic,
            |e| {
                set_rows(e, &[0, 1, 3]);
                refresh_hashes(e);
            },
            "invalid KDF format: storage row map contains out-of-range row".into(),
        ),
        (
            &sourced,
            |e| {
                let names = serde_json::to_vec(&["bull.jpg"]).unwrap();
                replace_decoded(e, "images/names.json.zst", &names);
            },
            "shape mismatch: image names count mismatch".into(),
        ),
        (
            &generic,
            |e| set_offset(e, BLOCKS, 0, |_| 1),
            "invalid KDF format: descriptor block offsets do not start at zero".into(),
        ),
        (
            &generic,
            |e| set_offset(e, BLOCKS, 1, |o| o[2] + 1),
            "invalid KDF format: descriptor block offsets are not monotonic".into(),
        ),
        (
            &generic,
            |e| set_offset(e, BLOCKS, 3, |o| o[3] - 1),
            format!(
                "invalid KDF format: descriptor block offsets end at {} but \
                 features/corpus.3.2.uint8.frames stores {corpus_bytes} bytes",
                corpus_bytes - 1
            ),
        ),
        (
            &generic,
            |e| set_offset(e, BLOCKS, 3, |o| o[3] + 1),
            format!(
                "invalid KDF format: descriptor block offsets end at {} but \
                 features/corpus.3.2.uint8.frames stores {corpus_bytes} bytes",
                corpus_bytes + 1
            ),
        ),
        (
            &sourced,
            |e| set_offset(e, GEOMETRY, 0, |_| 1),
            "invalid KDF format: geometry block offsets do not start at zero".into(),
        ),
        (
            &sourced,
            |e| set_offset(e, GEOMETRY, 1, |o| o[2] + 1),
            "invalid KDF format: geometry block offsets are not monotonic".into(),
        ),
        (
            &sourced,
            |e| set_offset(e, GEOMETRY, 3, |o| o[3] - 1),
            format!(
                "invalid KDF format: geometry block offsets end at {} but \
                 features/geometry.3.3.2.float32.frames stores {geometry_bytes} bytes",
                geometry_bytes - 1
            ),
        ),
        (
            &generic,
            |e| e.retain(|(name, _)| name != "metadata.json.zst"),
            "invalid KDF format: missing entry metadata.json.zst".into(),
        ),
    ];
    for (good, edit, expected) in cases {
        let mut entries = read_stored(good);
        edit(&mut entries);
        write_stored(&bad, &entries);
        assert_eq!(open_message(&bad, roomy()), expected);
        // Each is a verdict on the file for the verifier, not an error.
        assert_eq!(
            verify_kdf(&bad, &Progress::none()).unwrap(),
            (false, vec![expected])
        );
    }
}

/// A `.kdf` holds stored entries only, no directory and no two entries of one
/// name.
#[test]
fn open_refuses_a_zip_layout_the_container_does_not_allow() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    let bad = dir.path().join("bad.kdf");
    let entries = read_stored(&good);
    // Write `entries` with the options `options_of` gives for each name, then
    // whatever `finish` adds.
    let write = |options_of: &dyn Fn(&str) -> SimpleFileOptions,
                 finish: &dyn Fn(&mut zip::ZipWriter<std::fs::File>)| {
        let mut archive = zip::ZipWriter::new(std::fs::File::create(&bad).unwrap());
        for (name, stored) in &entries {
            archive.start_file(name, options_of(name)).unwrap();
            archive.write_all(stored).unwrap();
        }
        finish(&mut archive);
        archive.finish().unwrap();
    };
    let store = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let deflate = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);

    write(&|_| store, &|archive| {
        archive.add_directory("trees", store).unwrap();
    });
    assert_eq!(
        open_message(&bad, roomy()),
        "invalid KDF format: directory ZIP entry is forbidden: trees/"
    );

    let corpus = entry_starting_with(&entries, "features/corpus.");
    write(
        &|name| if name == corpus { deflate } else { store },
        &|_| {},
    );
    assert_eq!(
        open_message(&bad, roomy()),
        format!("invalid KDF format: ZIP entry is not STORE: {corpus}")
    );

    // Two names of different bytes that read as one: `é` as UTF-8, and byte
    // 0x82, which is not UTF-8 and so is read as code page 437.
    write(&|_| store, &|archive| {
        archive.start_file("\u{e9}.zst", store).unwrap();
        archive.start_file("~.zst", store).unwrap();
    });
    let mut bytes = std::fs::read(&bad).unwrap();
    for at in 0..bytes.len() {
        if bytes[at..].starts_with(b"~.zst") {
            bytes[at] = 0x82;
        }
    }
    std::fs::write(&bad, bytes).unwrap();
    assert_eq!(
        open_message(&bad, roomy()),
        "invalid KDF format: duplicate ZIP entry: \u{e9}.zst"
    );
}

/// What opening reads as metadata shares one budget, `max_metadata_bytes`:
/// the ZIP directory, `metadata.json.zst`, the digests and
/// `images/metadata.json.zst`, each refused when it is larger than what the
/// ones before it leave.
#[test]
fn open_refuses_what_exceeds_a_byte_limit() {
    let dir = tempfile::tempdir().unwrap();
    let generic = write_tiny_u8(dir.path(), "generic.kdf", 1);
    let entries = read_stored(&generic);
    let decoded = |name: &str| decode_entry(&entries, name).len();
    let directory: usize = entries.iter().map(|(name, _)| name.len() + 64).sum();
    let metadata = decoded("metadata.json.zst");
    let hashes = decoded("content_hash.json.zst");

    let sourced = write_sourced(dir.path());
    let sourced_entries = read_stored(&sourced);
    let sourced_budget = sourced_entries
        .iter()
        .map(|(name, _)| name.len() + 64)
        .sum::<usize>()
        + decode_entry(&sourced_entries, "metadata.json.zst").len()
        + decode_entry(&sourced_entries, "content_hash.json.zst").len();

    // Names enough for the table to outgrow a limit the rest fits in.
    let many = dir.path().join("many-images.kdf");
    let mut many_sources = sources();
    many_sources.image_names = (0..200).map(|i| format!("{i:03}.jpg")).collect();
    many_sources.feature_tool_hashes = vec![[1; 16]; 200];
    many_sources.sift_content_hashes = vec![[2; 16]; 200];
    write_with_sources(&many, &many_sources).unwrap();

    let metadata_limit = |max_metadata_bytes| KdfOpenOptions {
        max_metadata_bytes,
        ..roomy()
    };
    let compressed_limit = |max_compressed_bytes| KdfOpenOptions {
        max_compressed_bytes,
        ..roomy()
    };
    let cases = [
        (
            &generic,
            metadata_limit(directory - 1),
            "ZIP directory exceeds max_metadata_bytes".to_string(),
        ),
        (
            &generic,
            metadata_limit(directory + metadata - 1),
            format!(
                "metadata.json.zst decodes to more than its limit of {} bytes",
                metadata - 1
            ),
        ),
        (
            &generic,
            metadata_limit(directory + metadata + hashes - 1),
            format!(
                "content_hash.json.zst decodes to more than its limit of {} bytes",
                hashes - 1
            ),
        ),
        (
            &sourced,
            metadata_limit(sourced_budget + 1),
            "compressed entry images/metadata.json.zst exceeds its resource limit".into(),
        ),
        (
            &many,
            metadata_limit(5000),
            "decoded image table exceeds max_metadata_bytes".into(),
        ),
        (
            &generic,
            compressed_limit(16),
            "compressed entry metadata.json.zst exceeds its resource limit".into(),
        ),
    ];
    for (path, options, expected) in cases {
        assert_eq!(
            open_message(path, options),
            format!("resource limit exceeded: {expected}")
        );
    }
    // One byte more than the row that leaves the digests a byte short.
    let exact = metadata_limit(directory + metadata + hashes);
    assert!(KdfFile::<u8>::open(&generic, exact).is_ok());
}

/// Every rule on the metadata's fields that no other test covers, one row each,
/// with every digest refreshed.
#[test]
fn metadata_that_breaks_a_rule_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let generic = write_tiny_u8(dir.path(), "generic.kdf", 1);
    let bad = dir.path().join("bad.kdf");
    type Edit = fn(&mut serde_json::Value);
    const LEGEND: &str = "invalid dimension, tree count, or node legend";
    const ROOT: &str = "nonempty tree root must be chunk 0 node 0";
    const EMPTY: &str = "empty forest contains tree data";
    let cases: [(Edit, &str); 13] = [
        (
            |m| m["format"] = "kdt".into(),
            "unsupported format or metric",
        ),
        (
            |m| m["metric"] = "l1".into(),
            "unsupported format or metric",
        ),
        (|m| m["dimension"] = 0.into(), LEGEND),
        (|m| m["trees"] = serde_json::json!([]), LEGEND),
        (
            |m| m["node_kinds"] = serde_json::json!(["leaf", "internal"]),
            LEGEND,
        ),
        (
            |m| m["feature_source"] = "orb_files".into(),
            "unsupported feature source",
        ),
        (
            |m| m["descriptor_block_rows"] = 0.into(),
            "descriptor_block_rows must be positive",
        ),
        (
            |m| {
                m["feature_count"] = 0.into();
                m["trees"][0]["chunks"] = serde_json::json!([]);
            },
            EMPTY,
        ),
        (
            |m| {
                m["feature_count"] = 0.into();
                m["trees"][0]["root"] = serde_json::Value::Null;
            },
            EMPTY,
        ),
        (|m| m["trees"][0]["root"] = serde_json::json!([0, 1]), ROOT),
        (|m| m["trees"][0]["root"] = serde_json::Value::Null, ROOT),
        (|m| m["trees"][0]["chunks"] = serde_json::json!([]), ROOT),
        (
            |m| {
                m["trees"][0]["chunks"][0]["node_count"] = 0.into();
                m["trees"][0]["chunks"][0]["decoded_bytes"] = 12.into();
            },
            "empty chunk",
        ),
    ];
    for (edit, expected) in cases {
        edit_metadata(&generic, &bad, edit);
        let expected = format!("invalid KDF format: {expected}");
        assert_eq!(open_message(&bad, roomy()), expected);
        assert_eq!(
            verify_kdf(&bad, &Progress::none()).unwrap(),
            (false, vec![expected])
        );
    }

    // A `float32` corpus of the right width cannot have SIFT sources either.
    let float = dir.path().join("f32.kdf");
    write_kdf(
        &float,
        &tiny_f32(&[0.0, 0.0, 1.0, 1.0, 9.0, 9.0]),
        None,
        &KdfWriteOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    edit_metadata(&float, &bad, |m| {
        m["feature_source"] = "sift_files".into();
        m["dimension"] = 128.into();
    });
    assert_eq!(
        verify_kdf(&bad, &Progress::none()).unwrap(),
        (
            false,
            vec![
                "invalid KDF format: SIFT references require unchanged 128-D uint8 descriptors"
                    .to_string()
            ]
        )
    );

    // A scalar type the format does not define is refused by whatever picks the
    // type from the file.
    edit_metadata(&generic, &bad, |m| {
        m["scalar_type"] = "int8".into();
        m["chunk_layout"][1]["dtype"] = "int8".into();
    });
    let unsupported = "invalid KDF format: unsupported scalar type \"int8\"";
    assert_eq!(
        problem_in(read_kdf_version(&bad).unwrap_err(), &bad).to_string(),
        unsupported
    );
    assert_eq!(
        verify_kdf(&bad, &Progress::none()).unwrap(),
        (false, vec![unsupported.to_string()])
    );

    // A missing version is left to the typed parse.
    edit_metadata(&generic, &bad, |m| {
        m.as_object_mut().unwrap().remove("version").unwrap();
    });
    let error = unwrap_named(open_error(&bad));
    assert!(
        matches!(&error, KdfError::Json(e) if e.to_string().contains("missing field `version`")),
        "{error:?}"
    );
}

/// The digests are 32 lowercase hexadecimal digits each.
#[test]
fn a_digest_that_is_not_one_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut entries = read_stored(&write_tiny_u8(dir.path(), "good.kdf", 1));
    let bad = dir.path().join("bad.kdf");
    let raw = decode_entry(&entries, "content_hash.json.zst");
    let recorded: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    for field in ["trees_xxh128", "content_xxh128"] {
        let mut value = recorded.clone();
        value[field] = "abc".into();
        let raw = serde_json::to_vec(&value).unwrap();
        replace_decoded(&mut entries, "content_hash.json.zst", &raw);
        write_stored(&bad, &entries);
        assert_invalid(open_error(&bad), "hash is ");
    }
}

/// The limits an open checks against what the metadata declares, and the ones
/// it checks before it touches the file, which here does not exist.
#[test]
fn open_refuses_declared_sizes_over_the_limits() {
    let dir = tempfile::tempdir().unwrap();
    // One chunk of 135 decoded bytes, and one descriptor block of 384.
    let path = dir.path().join("sourced.kdf");
    write_with_sources(&path, &sources()).unwrap();
    assert!(KdfFile::<u8>::open(&path, roomy()).is_ok());
    type Limit = fn(&mut KdfOpenOptions);
    let cases: [(Limit, &str); 5] = [
        (
            |o| o.max_chunk_bytes = 134,
            "declared chunk 135 exceeds max_chunk_bytes",
        ),
        (
            |o| o.max_chunk_bytes = 383,
            "declared cache item 384 exceeds max_chunk_bytes",
        ),
        (
            |o| o.cache_bytes = 383,
            "largest declared item 384 does not fit cache/in-flight limits",
        ),
        (
            |o| o.max_in_flight_bytes = 383,
            "largest declared item 384 does not fit cache/in-flight limits",
        ),
        (
            |o| o.max_address_map_bytes = 14,
            "storage row map and validation scratch require more than 14 bytes",
        ),
    ];
    for (limit, expected) in cases {
        let mut options = roomy();
        limit(&mut options);
        assert_eq!(
            open_message(&path, options),
            format!("resource limit exceeded: {expected}")
        );
    }

    let missing = dir.path().join("missing.kdf");
    let zeroed: [Limit; 5] = [
        |o| o.cache_bytes = 0,
        |o| o.max_in_flight_bytes = 0,
        |o| o.max_compressed_bytes = 0,
        |o| o.max_metadata_bytes = 0,
        |o| o.max_chunk_bytes = 0,
    ];
    for zero in zeroed {
        let mut options = roomy();
        zero(&mut options);
        assert_eq!(
            open_error_with(&missing, options).to_string(),
            "resource limit exceeded: all byte limits must be positive"
        );
    }
}

/// A feature ID, a block or a node address the file does not have is the
/// caller's error, `InvalidQuery`, from every accessor that takes one.
#[test]
fn an_argument_past_the_file_is_an_invalid_query() {
    let dir = tempfile::tempdir().unwrap();
    // Three features in three one-row blocks; one tree of one chunk.
    let file = KdfFile::<u8>::open(&write_sourced(dir.path()), roomy()).unwrap();
    let root = file.root(0).unwrap();
    let at = |chunk, local| NodeAddress {
        chunk,
        local,
        logical: local,
    };
    assert!(file.descriptor_block_vectors(2).is_ok());
    assert!(file.feature_geometry_block(2).is_ok());
    assert!(file.resolve_origins(&[2]).is_ok());
    assert!(file.leaf(0, at(0, 2)).is_ok());

    const ID: &str = "feature ID out of range";
    const CHUNK: &str = "tree chunk address out of range";
    let cases = [
        (file.vector(3).err(), ID),
        (file.vector_into(3, &mut Vec::new()).err(), ID),
        (file.with_vectors(&[0, 3], |_, _| ()).err(), ID),
        (file.feature_geometry(3).err(), ID),
        (file.resolve_feature_geometry(&[0, 3]).err(), ID),
        (
            file.resolve_origins(&[0, 3]).err(),
            "feature ID 3 is out of range",
        ),
        (
            file.descriptor_block_vectors(3).err(),
            "descriptor block out of range",
        ),
        (
            file.descriptor_block_vectors(u32::MAX).err(),
            "descriptor block out of range",
        ),
        (
            file.feature_geometry_block(3).err(),
            "geometry block out of range",
        ),
        (file.decoded_chunk(1, 0).err(), CHUNK),
        (file.decoded_chunk(0, 1).err(), CHUNK),
        (file.node(0, at(1, 0)).err(), CHUNK),
        (
            file.node(0, at(0, 3)).err(),
            "node local index out of range",
        ),
        (
            file.leaf(0, at(0, 3)).err(),
            "leaf local index out of range",
        ),
        (file.leaf(0, root).err(), "address is not a leaf"),
    ];
    for (row, (error, expected)) in cases.into_iter().enumerate() {
        let error = error.unwrap_or_else(|| panic!("row {row} was answered"));
        assert_eq!(
            error.to_string(),
            format!("invalid query: {expected}"),
            "row {row}"
        );
    }
}

/// A block is refused when it is read, not at open: for a decoded length other
/// than its rows', for a stored length over `max_compressed_bytes`, and a leaf
/// for more features than `max_leaf_features`.
#[test]
fn a_lazy_read_refuses_a_block_of_the_wrong_length_and_what_exceeds_a_limit() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_tiny_u8(dir.path(), "good.kdf", 1);
    let bad = dir.path().join("bad.kdf");
    for (length, expected) in [
        (1, "decodes to 1 bytes, expected 2"),
        (3, "decodes to more than the expected 2 bytes"),
    ] {
        mutate_frame_rehashed(
            &good,
            &bad,
            "features/corpus.",
            "features/block_offsets.",
            1,
            |raw| raw.resize(length, 1),
        );
        let expected = format!("shape mismatch: descriptor block 1 {expected}");
        let file = KdfFile::<u8>::open(&bad, roomy()).unwrap();
        assert_eq!(
            unwrap_named(file.vector(1).unwrap_err()).to_string(),
            expected
        );
        assert_eq!(
            verify_kdf(&bad, &Progress::none()).unwrap(),
            (false, vec![expected])
        );
    }

    let file = KdfFile::<u8>::open(
        &good,
        KdfOpenOptions {
            max_leaf_features: 1,
            ..roomy()
        },
    )
    .unwrap();
    let DecodedNode::Internal { left, right, .. } = file.node(0, file.root(0).unwrap()).unwrap()
    else {
        panic!("the root is a split")
    };
    assert_eq!(file.leaf(0, right).unwrap().feature_ids, [2]);
    assert_eq!(
        problem_in(file.leaf(0, left).unwrap_err(), &good).to_string(),
        "resource limit exceeded: leaf has 2 features; max_leaf_features=1"
    );

    // One block of 6,000 bytes that do not compress, over a limit that every
    // entry read at open is within.
    let wide = dir.path().join("wide.kdf");
    let mut state = 1u32;
    let vectors: Vec<u8> = (0..3 * 2000)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    let mut data = tiny_u8(&vectors, 1);
    data.dimension = 2000;
    let options = KdfWriteOptions {
        target_descriptor_block_bytes: 6000,
        ..Default::default()
    };
    write_kdf(&wide, &data, None, &options, &Progress::none()).unwrap();
    let frame = stored(&read_stored(&wide), "features/corpus.3.2000.uint8.frames").len();
    let open = |max_compressed_bytes| {
        let options = KdfOpenOptions {
            max_compressed_bytes,
            ..Default::default()
        };
        KdfFile::<u8>::open(&wide, options).unwrap()
    };
    assert_eq!(open(frame).vector(0).unwrap(), vectors[..2000]);
    assert_eq!(
        problem_in(open(frame - 1).vector(0).unwrap_err(), &wide).to_string(),
        format!(
            "resource limit exceeded: descriptor block 0 frame is {frame} bytes, over the limit"
        )
    );
}

/// Bytes that decode, and describe a well-formed forest, but are not the ones
/// the section's digest was taken of: opening and reading accept them, and the
/// verifier refuses the file, naming the section.
#[test]
fn a_section_that_does_not_match_its_digest_is_a_verdict_naming_it() {
    let dir = tempfile::tempdir().unwrap();
    let good = write_sourced(dir.path());
    let recorded = stored(&read_stored(&good), "content_hash.json.zst").to_vec();
    let bad = dir.path().join("bad.kdf");
    let set_first_float = |raw: &mut Vec<u8>| raw[..4].copy_from_slice(&7f32.to_le_bytes());
    let edits: [(&str, &dyn Fn()); 4] = [
        ("origins", &|| {
            mutate_rehashed(&good, &bad, "origins/0/image_feature_indexes.", |raw| {
                set_u32(raw, 0, 5)
            })
        }),
        ("descriptors", &|| {
            mutate_frame_rehashed(
                &good,
                &bad,
                "features/corpus.",
                "features/block_offsets.",
                2,
                |raw| raw[127] = 1,
            )
        }),
        ("geometry", &|| {
            mutate_frame_rehashed(
                &good,
                &bad,
                "features/geometry.",
                "features/geometry_block_offsets.",
                0,
                set_first_float,
            )
        }),
        ("trees", &|| {
            mutate_rehashed(&good, &bad, "trees/0/chunks/0/chunk.", |raw| {
                // The root's split, from 1 to 2.
                raw[10 * 3 * 4] = 2
            })
        }),
    ];
    for (section, edit) in edits {
        edit();
        // With its digests refreshed the file is valid, so the digest is the
        // only thing wrong once the recorded digests are put back.
        assert_eq!(
            verify_kdf(&bad, &Progress::none()).unwrap(),
            (true, Vec::new()),
            "{section}"
        );
        let mut entries = read_stored(&bad);
        *stored_mut(&mut entries, "content_hash.json.zst") = recorded.clone();
        write_stored(&bad, &entries);
        assert!(KdfFile::<u8>::open(&bad, roomy()).is_ok(), "{section}");
        assert_eq!(
            verify_kdf(&bad, &Progress::none()).unwrap(),
            (
                false,
                vec![format!("integrity mismatch: {section} hash mismatch")]
            )
        );
    }
}
