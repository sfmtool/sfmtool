// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! How source verification finds the workspace a `.kdf` records.

use std::path::{Path, PathBuf};

use super::resolve_workspace;
use sfmtool_progress::Progress;

use crate::{KdfError, KdfWorkspaceContents, KdfWorkspaceMetadata};

/// The workspace record of a `.kdf`, with the two paths given.
fn recorded(relative_path: &str, absolute_path: &Path) -> KdfWorkspaceMetadata {
    KdfWorkspaceMetadata {
        absolute_path: absolute_path.to_string_lossy().into_owned(),
        relative_path: relative_path.into(),
        contents: KdfWorkspaceContents {
            feature_tool: "test".into(),
            feature_type: "sift".into(),
            feature_options: serde_json::json!({}),
            feature_prefix_dir: "features/sift".into(),
        },
    }
}

/// `root/index/x.kdf` beside a directory `root/plain` that has no marker and a
/// workspace `root/ws` that has one. The `.kdf` itself need not exist: the
/// lookup reads only the path.
fn layout() -> (tempfile::TempDir, PathBuf, PathBuf, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let plain = dir.path().join("plain");
    let workspace = dir.path().join("ws");
    std::fs::create_dir_all(&plain).unwrap();
    std::fs::create_dir_all(dir.path().join("index")).unwrap();
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::write(workspace.join(".sfm-workspace.json"), "{}").unwrap();
    let kdf = dir.path().join("index").join("x.kdf");
    (dir, kdf, plain, workspace)
}

fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap()
}

/// A recorded relative directory that exists but holds no marker is not the
/// workspace: the lookup goes on to the absolute path, which does.
#[test]
fn a_relative_directory_without_the_marker_is_skipped() {
    let (_dir, kdf, plain, workspace) = layout();
    assert!(plain.is_dir());

    let found = resolve_workspace(&kdf, &recorded("../plain", &workspace)).unwrap();

    assert_eq!(canonical(&found), canonical(&workspace));
}

/// A recorded relative directory that holds the marker is the workspace, ahead
/// of an absolute path that names another directory.
#[test]
fn a_relative_directory_with_the_marker_resolves() {
    let (_dir, kdf, plain, workspace) = layout();

    let found = resolve_workspace(&kdf, &recorded("../ws", &plain)).unwrap();

    assert_eq!(canonical(&found), canonical(&workspace));
}

/// With neither recorded directory holding the marker and none above the
/// `.kdf`, there is no workspace, and the error names the `.kdf`'s directory.
#[test]
fn directories_without_the_marker_resolve_to_no_workspace() {
    let (_dir, kdf, plain, _) = layout();

    let error = resolve_workspace(&kdf, &recorded("../plain", &plain)).unwrap_err();

    assert!(
        matches!(&error, KdfError::MissingSource(dir) if dir == kdf.parent().unwrap()),
        "{error}"
    );
}

/// A three-feature, two-dimensional forest of one tree, of scalar type `S`.
fn tiny<S: crate::KdfScalar>(vectors: &[S], split: S) -> crate::KdfForestData<'_, S> {
    crate::KdfForestData {
        vectors,
        feature_count: 3,
        dimension: 2,
        trees: vec![crate::KdfTree {
            nodes: vec![
                crate::KdfNode::Internal {
                    split_dimension: 0,
                    split,
                    left: 1,
                    right: 2,
                },
                crate::KdfNode::Leaf { start: 0, len: 2 },
                crate::KdfNode::Leaf { start: 2, len: 1 },
            ],
            feature_ids: vec![0, 1, 2],
        }],
        provenance: None,
        descriptor_order: None,
    }
}

fn write_tiny<S: crate::KdfScalar>(path: &Path, vectors: &[S], split: S) {
    let options = crate::KdfWriteOptions {
        target_descriptor_block_bytes: 2,
        ..Default::default()
    };
    crate::write_kdf(
        path,
        &tiny(vectors, split),
        None,
        &options,
        &sfmtool_progress::Progress::none(),
    )
    .unwrap();
}

/// `verify_kdf` reads the scalar type from the file, so a `uint8` and a
/// `float32` file both verify without the caller naming one.
#[test]
fn verify_kdf_passes_a_file_of_either_scalar_type() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = dir.path().join("u8.kdf");
    let floats = dir.path().join("f32.kdf");
    write_tiny::<u8>(&bytes, &[0, 0, 1, 1, 9, 9], 1);
    write_tiny::<f32>(&floats, &[0.0, 0.0, 1.0, 1.0, 9.0, 9.0], 1.0);

    assert_eq!(
        super::verify_kdf(&bytes, &Progress::none()).unwrap(),
        (true, Vec::new())
    );
    assert_eq!(
        super::verify_kdf(&floats, &Progress::none()).unwrap(),
        (true, Vec::new())
    );
}

/// A file whose bytes no longer match its digests is a verdict,
/// `(false, [reason])`, as it is for every format's verifier, not an error.
/// The descriptors' recorded digest is replaced, so every entry still decodes
/// and only a digest check can find the damage (open finds it, since the
/// recorded digests no longer compose into the whole-file digest).
#[test]
fn verify_kdf_reports_a_damaged_file() {
    use std::io::{Read, Write};
    use zip::write::SimpleFileOptions;

    let dir = tempfile::tempdir().unwrap();
    let good = dir.path().join("good.kdf");
    let damaged = dir.path().join("damaged.kdf");
    write_tiny::<u8>(&good, &[0, 0, 1, 1, 9, 9], 1);
    let mut input = zip::ZipArchive::new(std::fs::File::open(&good).unwrap()).unwrap();
    let mut output = zip::ZipWriter::new(std::fs::File::create(&damaged).unwrap());
    for i in 0..input.len() {
        let mut entry = input.by_index(i).unwrap();
        let name = entry.name().unwrap().into_owned();
        let mut raw = Vec::new();
        entry.read_to_end(&mut raw).unwrap();
        if name == "content_hash.json.zst" {
            let mut hashes: serde_json::Value =
                serde_json::from_slice(&zstd::decode_all(raw.as_slice()).unwrap()).unwrap();
            hashes["descriptors_xxh128"] = "0".repeat(32).into();
            raw = zstd::encode_all(serde_json::to_vec(&hashes).unwrap().as_slice(), 3).unwrap();
        }
        output
            .start_file(
                name,
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored),
            )
            .unwrap();
        output.write_all(&raw).unwrap();
    }
    output.finish().unwrap();

    let (valid, errors) = super::verify_kdf(&damaged, &Progress::none()).unwrap();
    assert!(!valid);
    assert_eq!(
        errors,
        ["integrity mismatch: whole-file digest composition mismatch"]
    );
}

/// A file that is not a ZIP archive cannot be checked at all, so it is an
/// error rather than a verdict, as it is for the other formats' verifiers.
#[test]
fn verify_kdf_is_an_error_for_a_file_that_is_not_an_archive() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("not.kdf");
    std::fs::write(&path, b"not a zip archive").unwrap();

    assert!(matches!(
        super::verify_kdf(&path, &Progress::none()).map_err(|e| crate::tests::problem_in(e, &path)),
        Err(KdfError::Zip(_))
    ));
}

/// A cancelled `.sift` read inside source verification is a cancel of the
/// verification, not a damaged source, so a caller can tell the two apart.
#[test]
fn a_cancelled_sift_read_is_a_cancelled_verification() {
    let cancelled = KdfError::from(sfmtool_sift_format::SiftError::Cancelled(
        sfmtool_progress::Cancelled,
    ));
    assert!(matches!(cancelled, KdfError::Cancelled(_)), "{cancelled:?}");
    let damaged = KdfError::from(sfmtool_sift_format::SiftError::InvalidFormat("bad".into()));
    assert!(matches!(damaged, KdfError::InvalidFormat(_)), "{damaged:?}");
}

/// `verify_kdf` counts the blocks whose digests it checks, as `block`, and
/// then the trees it walks, as `tree`, each up to its total in increasing
/// order. The tiny forest has one tree in one chunk and three one-row
/// descriptor blocks.
#[test]
fn verify_kdf_counts_its_blocks_and_then_its_trees() {
    use std::sync::Mutex;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("u8.kdf");
    write_tiny::<u8>(&path, &[0, 0, 1, 1, 9, 9], 1);
    let counts = Mutex::new(Vec::new());
    let sink = |event: sfmtool_progress::Event<'_>| {
        if let sfmtool_progress::Event::Count { done, total, unit } = event {
            counts.lock().unwrap().push((unit.to_string(), done, total));
        }
    };

    assert_eq!(
        super::verify_kdf(&path, &Progress::to(&sink)).unwrap(),
        (true, Vec::new())
    );

    let expected: Vec<_> = (0..=4)
        .map(|done| ("block".to_string(), done, Some(4)))
        .chain((0..=1).map(|done| ("tree".to_string(), done, Some(1))))
        .collect();
    assert_eq!(*counts.lock().unwrap(), expected);
}

/// A cancelled verification is an error, `KdfError::Cancelled`, not a verdict
/// on the file, from either verifier.
#[test]
fn a_cancelled_verification_is_an_error() {
    use std::sync::atomic::AtomicBool;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("u8.kdf");
    write_tiny::<u8>(&path, &[0, 0, 1, 1, 9, 9], 1);
    let flag = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&flag);

    let verdict = super::verify_kdf(&path, &cancelled);
    assert!(
        matches!(verdict, Err(KdfError::Cancelled(_))),
        "{verdict:?}"
    );
    let counts =
        super::verify_kdf_counts::<u8>(&path, crate::KdfOpenOptions::default(), &cancelled);
    assert!(
        matches!(counts, Err(KdfError::Cancelled(_))),
        "{:?}",
        counts.err()
    );

    // The digest check is what stops: the walk of the trees never starts.
    let units = std::sync::Mutex::new(Vec::new());
    let record = |event: sfmtool_progress::Event<'_>| {
        if let sfmtool_progress::Event::Count { unit, .. } = event {
            units.lock().unwrap().push(unit.to_string());
        }
    };
    let verdict = super::verify_kdf(&path, &Progress::to(&record).cancelled_by(&flag));
    assert!(
        matches!(verdict, Err(KdfError::Cancelled(_))),
        "{verdict:?}"
    );
    assert_eq!(*units.lock().unwrap(), ["block"]);

    // A cancel once every digest has passed stops the walk of the trees.
    let late = AtomicBool::new(false);
    let cancel_at_the_trees = |event: sfmtool_progress::Event<'_>| {
        if let sfmtool_progress::Event::Count { unit: "tree", .. } = event {
            late.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    };
    let verdict = super::verify_kdf(
        &path,
        &Progress::to(&cancel_at_the_trees).cancelled_by(&late),
    );
    assert!(
        matches!(verdict, Err(KdfError::Cancelled(_))),
        "{verdict:?}"
    );
}
