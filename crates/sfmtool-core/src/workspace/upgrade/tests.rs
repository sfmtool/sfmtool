// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::{Array1, Array2};
use sfmtool_archive_io::{WorkspaceContents, WorkspaceMetadata};
use sfmtool_matches_format::{MatchesContentHash, MatchesData, MatchesMetadata, PairsData};

use super::*;
use crate::progress::Event;

/// How many images the `.matches` files name.
const IMAGES: usize = 3;
/// The size every image the `.matches` files name records.
const IMAGE_DIMS: [u32; 2] = [270, 480];

fn image_name(i: usize) -> String {
    format!("image_{i:02}.jpg")
}

/// The version 2 record the fixture's files hold.
fn record() -> WorkspaceContents {
    let feature_options = serde_json::json!({"image_to_gray": {"formula": "G"}});
    WorkspaceContents {
        feature_prefix_dir: crate::workspace::feature_prefix_dir(
            "sfmtool",
            "sift-sfmtool",
            &feature_options,
        ),
        feature_tool: "sfmtool".into(),
        feature_type: "sift-sfmtool".into(),
        feature_options,
    }
}

/// A workspace in a temporary directory.
struct Fixture {
    dir: tempfile::TempDir,
    root: PathBuf,
}

impl Fixture {
    fn path(&self, relative: &str) -> PathBuf {
        self.root.join(relative)
    }
}

fn write_workspace_file(dir: &Path, version: u32) {
    let record = record();
    let config = serde_json::json!({
        "version": version,
        "feature_tool": record.feature_tool,
        "feature_type": record.feature_type,
        "feature_options": record.feature_options,
        "feature_prefix_dir": record.feature_prefix_dir,
    });
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join(WORKSPACE_FILE_NAME),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();
}

/// A pairwise `.matches` file of the [`IMAGES`] images, recording the
/// fixture's record and image sizes.
fn pairwise_matches() -> MatchesData {
    MatchesData {
        metadata: MatchesMetadata {
            version: sfmtool_matches_format::MATCHES_FORMAT_VERSION,
            matching_method: "exhaustive".into(),
            matching_tool: "sfmtool".into(),
            matching_tool_version: "0".into(),
            matching_options: BTreeMap::new(),
            workspace: WorkspaceMetadata {
                absolute_path: String::new(),
                relative_path: "..".into(),
                contents: record(),
            },
            timestamp: "2026-11-16T00:00:00Z".into(),
            image_count: IMAGES as u32,
            image_pair_count: Some(2),
            match_count: Some(3),
            cluster_count: None,
            cluster_member_count: None,
            has_two_view_geometries: false,
            has_clusters: false,
            has_cluster_patches: false,
        },
        content_hash: MatchesContentHash {
            metadata_xxh128: String::new(),
            images_xxh128: String::new(),
            image_pairs_xxh128: None,
            clusters_xxh128: None,
            cluster_patches_xxh128: None,
            two_view_geometries_xxh128: None,
            content_xxh128: String::new(),
        },
        image_names: (0..IMAGES)
            .map(|i| format!("images/{}", image_name(i)))
            .collect(),
        feature_tool_hashes: vec![[1; 16]; IMAGES],
        sift_content_hashes: vec![[2; 16]; IMAGES],
        feature_counts: Array1::from_elem(IMAGES, 8),
        image_dims: Array2::from_shape_fn((IMAGES, 2), |(_, j)| IMAGE_DIMS[j]),
        image_pairs: Some(PairsData {
            image_index_pairs: Array2::from_shape_vec((2, 2), vec![0, 1, 1, 2]).unwrap(),
            match_counts: Array1::from_vec(vec![2, 1]),
            match_feature_indexes: Array2::from_shape_vec((3, 2), vec![0, 1, 2, 3, 4, 5]).unwrap(),
            match_descriptor_distances: Array1::from_vec(vec![10.0, 20.0, 30.0]),
        }),
        clusters: None,
        cluster_patches: None,
        two_view_geometries: None,
    }
}

/// Rewrite the archive at `path` in place: each entry through `edit`, which
/// is given its name and uncompressed bytes and returns the name and bytes to
/// write, or `None` to drop it. None of the `.sfmr`, `.matches` and `.camrig`
/// readers checks the content hashes, so an older writer's file is produced
/// this way.
fn rewrite_archive(path: &Path, edit: impl Fn(&str, Vec<u8>) -> Option<(String, Vec<u8>)>) {
    let bytes = std::fs::read(path).unwrap();
    let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
    let names: Vec<String> = archive
        .file_names()
        .map(|s| s.unwrap().into_owned())
        .collect();
    let mut out = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for name in names {
        let mut raw = Vec::new();
        archive
            .by_name(&name)
            .unwrap()
            .read_to_end(&mut raw)
            .unwrap();
        let Some((name, bytes)) = edit(&name, zstd::stream::decode_all(&raw[..]).unwrap()) else {
            continue;
        };
        out.start_file(name, stored).unwrap();
        out.write_all(&zstd::bulk::compress(&bytes, 3).unwrap())
            .unwrap();
    }
    out.finish().unwrap();
}

/// An entry edit that sets `metadata.json`'s version to `version` and drops
/// the entries `drop` names. In a `.sfmr` file it also leaves out the
/// `points3d/metadata.json` keys of the patch surface, which no version
/// before 18 defines, and the `colour_model/` section with its hash key,
/// which no version before 19 defines, so the file is the one an older
/// writer wrote.
fn relabel(
    version: u32,
    drop: impl Fn(&str) -> bool,
) -> impl Fn(&str, Vec<u8>) -> Option<(String, Vec<u8>)> {
    move |name, bytes| {
        if drop(name) || name.starts_with("colour_model/") {
            return None;
        }
        if name == "content_hash.json.zst" {
            let mut json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            if let Some(keys) = json.as_object_mut() {
                keys.remove("colour_model_xxh128");
            }
            return Some((name.to_string(), serde_json::to_vec(&json).unwrap()));
        }
        if name == "points3d/metadata.json.zst" {
            let mut json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            let keys = json.as_object_mut().unwrap();
            keys.remove("has_patch_surface");
            keys.remove("patch_surface_resolution");
            return Some((name.to_string(), serde_json::to_vec(&json).unwrap()));
        }
        if name != "metadata.json.zst" {
            return Some((name.to_string(), bytes));
        }
        let mut json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        json["version"] = version.into();
        Some((name.to_string(), serde_json::to_vec(&json).unwrap()))
    }
}

/// An entry edit that makes a current-version `.sfmr` of the demo reconstruction,
/// which has no observation readings and no patch frames, the version 15
/// file of the same values: the version 15, and its one `float16` column,
/// the sharpness, widened to the `float32` column version 15 stores.
fn as_version_15(name: &str, bytes: Vec<u8>) -> Option<(String, Vec<u8>)> {
    if name == "metadata.json.zst" {
        return relabel(15, |_| false)(name, bytes);
    }
    if !name.contains(".float16.") {
        return Some((name.to_string(), bytes));
    }
    let widened: Vec<u8> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|h| half::f16::from_le_bytes(*h).to_f32().to_le_bytes())
        .collect();
    Some((name.replace(".float16.", ".float32."), widened))
}

/// Write a `.kdf` index of three 2-D vectors in one tree at `path`.
fn write_index(path: &Path) {
    use sfmtool_kdf_format::*;
    let data = KdfForestData {
        vectors: &[0u8, 0, 1, 1, 9, 9],
        feature_count: 3,
        dimension: 2,
        trees: vec![KdfTree {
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
        }],
        provenance: None,
        descriptor_order: None,
    };
    write_kdf(
        path,
        &data,
        None,
        &KdfWriteOptions::default(),
        &Progress::none(),
    )
    .unwrap();
}

/// Rewrite the current `.kdf` index at `path` as the version 3 file of the
/// same index: `metadata.json` with no `chunk_layout` and the version 3, and
/// the two digests that cover it recomputed, as the `.kdf` reader checks
/// them at open.
pub(crate) fn as_kdf_version_3(path: &Path) {
    let mut archive = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
    let metadata = sfmtool_archive_io::read_zst_entry(&mut archive, "metadata.json.zst").unwrap();
    drop(archive);
    let mut json: serde_json::Value = serde_json::from_slice(&metadata).unwrap();
    json.as_object_mut().unwrap().remove("chunk_layout");
    json["version"] = 3.into();
    let metadata = serde_json::to_vec(&json).unwrap();
    let metadata_digest = xxhash_rust::xxh3::xxh3_128(&metadata);
    rewrite_archive(path, |name, bytes| match name {
        "metadata.json.zst" => Some((name.to_string(), metadata.clone())),
        "content_hash.json.zst" => {
            let mut hashes: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            hashes["metadata_xxh128"] = sfmtool_archive_io::format_hash(metadata_digest).into();
            // The whole-file digest folds the section digests in the order
            // the format fixes, those an index of no `.sift` files does not
            // have left out.
            let mut sections = sfmtool_archive_io::SectionDigests::new();
            for field in [
                "metadata_xxh128",
                "images_xxh128",
                "origins_xxh128",
                "storage_rows_xxh128",
                "descriptors_xxh128",
                "geometry_xxh128",
                "trees_xxh128",
            ] {
                if let Some(digest) = hashes[field].as_str() {
                    sections.push(sfmtool_archive_io::parse_hash(digest).unwrap());
                }
            }
            hashes["content_xxh128"] = sfmtool_archive_io::format_hash(sections.finish()).into();
            Some((name.to_string(), serde_json::to_vec(&hashes).unwrap()))
        }
        _ => Some((name.to_string(), bytes)),
    });
}

fn write_rig(path: &Path) {
    use sfmtool_camrig_format::*;
    let mut parameters = BTreeMap::new();
    for (key, value) in [
        ("focal_length_x", 300.0),
        ("focal_length_y", 300.0),
        ("principal_point_x", 135.0),
        ("principal_point_y", 240.0),
    ] {
        parameters.insert(key.to_string(), value);
    }
    let data = CamRigData {
        metadata: CamRigMetadata {
            version: CAMRIG_FORMAT_VERSION,
            name: "pair".into(),
            sensor_count: 2,
            camera_count: 1,
            rig_type: "stereo_pair".into(),
            rig_attributes: serde_json::json!({}),
        },
        content_hash: CamRigContentHash::default(),
        cameras: vec![CamRigCamera {
            model: "PINHOLE".into(),
            width: 270,
            height: 480,
            parameters,
        }],
        sensor_image_patterns: vec!["left/%04d.jpg".into(), "right/%04d.jpg".into()],
        camera_indexes: vec![0, 0],
        quaternions_wxyz: Array2::from_shape_vec(
            (2, 4),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        )
        .unwrap(),
        translations_xyz: Array2::from_shape_vec((2, 3), vec![0.0, 0.0, 0.0, 0.25, 0.5, 0.75])
            .unwrap(),
    };
    write_camrig(path, &data, 3).unwrap();
}

/// The demo reconstruction, recording the fixture's workspace one directory
/// up from `sfmr/`.
fn reconstruction() -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(12);
    recon.metadata.workspace = WorkspaceMetadata {
        absolute_path: String::new(),
        relative_path: "..".into(),
        contents: record(),
    };
    recon
}

/// The fixture: a version 2 workspace with a current `.sfmr`, `.matches`,
/// `.camrig` and `.kdf`, and a version 15 `.sfmr`, a version 9 `.matches` and
/// a version 1 `.camrig`, which the readers no longer read.
fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("ws");
    let fixture = Fixture { dir, root };
    write_workspace_file(&fixture.root, 2);

    for name in ["current", "old"] {
        reconstruction()
            .save(
                &fixture.path(&format!("sfmr/{name}.sfmr")),
                &Progress::none(),
            )
            .unwrap();
    }
    rewrite_archive(&fixture.path("sfmr/old.sfmr"), as_version_15);

    std::fs::create_dir_all(fixture.path("matches")).unwrap();
    for name in ["current", "old"] {
        let path = fixture.path(&format!("matches/{name}.matches"));
        sfmtool_matches_format::write_matches(&path, &pairwise_matches(), 3).unwrap();
    }
    rewrite_archive(&fixture.path("matches/old.matches"), relabel(9, |_| false));

    write_rig(&fixture.path("old.camrig"));
    rewrite_archive(&fixture.path("old.camrig"), relabel(1, |_| false));
    write_rig(&fixture.path("current.camrig"));
    write_index(&fixture.path("current.kdf"));
    fixture
}

#[derive(PartialEq, Eq)]
struct Bytes(Vec<u8>);

impl std::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} bytes", self.0.len())
    }
}

/// Every file under `dir`, by path, with its bytes.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Bytes> {
    let mut files = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                files.insert(path.clone(), Bytes(std::fs::read(&path).unwrap()));
            }
        }
    }
    files
}

fn run_on(path: &Path, dry_run: bool) -> Result<UpgradeWorkspaceReport, UpgradeWorkspaceError> {
    upgrade_workspace(
        path,
        &UpgradeWorkspaceOptions { dry_run },
        &Progress::none(),
    )
}

fn run(fixture: &Fixture, dry_run: bool) -> UpgradeWorkspaceReport {
    run_on(&fixture.root, dry_run).unwrap()
}

/// Each file of the fixture and the outcome a run gives it.
fn expected_outcomes(fixture: &Fixture) -> Vec<(PathBuf, UpgradeFileKind, &'static str)> {
    use UpgradeFileKind::*;
    vec![
        (fixture.path("sfmr/current.sfmr"), Sfmr, "already_current"),
        (fixture.path("sfmr/old.sfmr"), Sfmr, "not_converted"),
        (
            fixture.path("matches/current.matches"),
            Matches,
            "already_current",
        ),
        (
            fixture.path("matches/old.matches"),
            Matches,
            "not_converted",
        ),
        (fixture.path("current.camrig"), Camrig, "already_current"),
        (fixture.path("old.camrig"), Camrig, "not_converted"),
        (fixture.path("current.kdf"), Kdf, "already_current"),
    ]
}

fn outcomes(report: &UpgradeWorkspaceReport) -> Vec<(PathBuf, UpgradeFileKind, &'static str)> {
    report
        .files
        .iter()
        .map(|f| {
            let outcome = match f.outcome {
                UpgradeOutcome::Converted => "converted",
                UpgradeOutcome::AlreadyCurrent => "already_current",
                UpgradeOutcome::NotConverted(_) => "not_converted",
                UpgradeOutcome::Failed(_) => "failed",
            };
            (f.path.clone(), f.kind, outcome)
        })
        .collect()
}

fn reason_of(report: &UpgradeWorkspaceReport, path: &Path) -> String {
    match &report
        .files
        .iter()
        .find(|f| f.path == path)
        .unwrap()
        .outcome
    {
        UpgradeOutcome::NotConverted(reason) | UpgradeOutcome::Failed(reason) => reason.clone(),
        other => panic!("{other:?}"),
    }
}

/// Each file is reported with what the run did to it. Every file in this
/// fixture is either already at the current version or below the oldest version
/// its reader accepts, so the run rewrites none: a refused file is left as it
/// is, with the reader's message.
#[test]
fn each_file_is_reported_and_one_the_reader_refuses_is_left_as_it_is() {
    let fixture = fixture();
    let before = snapshot(&fixture.root);
    let report = run(&fixture, false);
    assert_eq!(outcomes(&report), expected_outcomes(&fixture));
    assert_eq!(report.workspace_dir, fixture.root);
    assert_eq!(report.workspaces, vec![fixture.root.clone()]);
    assert!(report.nothing_to_do());
    // No `.sfmr` was rewritten, so no point ID changed.
    assert!(report.notes.is_empty(), "{:?}", report.notes);
    // A `.sfmr`, `.matches` or `.camrig` file below the oldest version read is
    // left as it is, with the reader's message, which names the release that
    // upgrades it.
    let old_sfmr = reason_of(&report, &fixture.path("sfmr/old.sfmr"));
    assert!(
        old_sfmr.starts_with("the current reader refuses it, so it is left as it is: "),
        "{old_sfmr}"
    );
    assert!(
        old_sfmr.contains(
            "is a version 15 .sfmr file, and this sfmtool reads .sfmr files of version 16 or \
             later. sfmtool 0.4.1 is the last release that reads version 15: install it, run \
             `sfm ws upgrade` on the workspace, then use the file with this release."
        ),
        "{old_sfmr}"
    );
    let old_matches = reason_of(&report, &fixture.path("matches/old.matches"));
    assert_eq!(
        old_matches,
        format!(
            "the current reader refuses it, so it is left as it is: {} is a version 9 \
             .matches file, and this sfmtool reads .matches files of version 10 or later. \
             sfmtool 0.4.1 is the last release that reads version 9: install it, run \
             `sfm ws upgrade` on the workspace, then use the file with this release.",
            fixture.path("matches").join("old.matches").display()
        )
    );
    let old_camrig = reason_of(&report, &fixture.path("old.camrig"));
    assert_eq!(
        old_camrig,
        format!(
            "the current reader refuses it, so it is left as it is: {} is a version 1 \
             .camrig file, and this sfmtool reads .camrig files of version 2 or later. \
             sfmtool 0.4.1 is the last release that reads version 1: install it, run \
             `sfm ws upgrade` on the workspace, then use the file with this release.",
            fixture.path("old.camrig").display()
        )
    );

    // Every file is byte for byte what it was.
    let after = snapshot(&fixture.root);
    assert_eq!(after, before);

    // A second run has nothing to do and changes nothing.
    let again = run(&fixture, false);
    assert!(again.nothing_to_do());
    assert!(again.notes.is_empty());
    assert_eq!(snapshot(&fixture.root), after);
}

#[test]
fn a_dry_run_reports_what_a_run_would_do_and_writes_nothing() {
    let fixture = fixture();
    let before = snapshot(&fixture.root);
    let report = run(&fixture, true);
    assert!(report.dry_run);
    assert_eq!(outcomes(&report), expected_outcomes(&fixture));
    assert!(report.notes.is_empty(), "{:?}", report.notes);
    assert_eq!(snapshot(&fixture.root), before);
}

#[test]
fn a_version_1_workspace_is_refused_before_anything_is_read() {
    let fixture = fixture();
    write_workspace_file(&fixture.root, 1);
    let before = snapshot(&fixture.root);
    let file = fixture.root.join(WORKSPACE_FILE_NAME);
    for dry_run in [true, false] {
        let error = run_on(&fixture.path("sfmr"), dry_run).unwrap_err();
        assert!(
            matches!(&error, UpgradeWorkspaceError::Version1Workspace { path } if *path == file),
            "{error}"
        );
        assert_eq!(
            error.to_string(),
            format!(
                "the workspace file {} is version 1, and this sfmtool upgrades a version 2 \
                 workspace. sfmtool 0.4.1 is the last release that reads the older .sift, \
                 .sfmr, .matches and .camrig versions a version 1 workspace holds: install it, \
                 run `sfm ws upgrade` on the workspace, then use the workspace with this \
                 release.",
                file.display()
            )
        );
    }
    assert_eq!(snapshot(&fixture.root), before);
}

#[test]
fn a_nested_version_1_workspace_is_refused_before_anything_is_written() {
    let fixture = fixture();
    let nested = fixture.path("nested");
    write_workspace_file(&nested, 1);
    let before = snapshot(&fixture.root);
    let error = run_on(&fixture.root, false).unwrap_err();
    let file = nested.join(WORKSPACE_FILE_NAME);
    assert!(
        matches!(&error, UpgradeWorkspaceError::Version1Workspace { path } if *path == file),
        "{error}"
    );
    assert_eq!(snapshot(&fixture.root), before);
}

#[test]
fn a_nested_workspace_s_files_are_read_with_the_root_s() {
    let fixture = fixture();
    let nested = fixture.path("nested");
    write_workspace_file(&nested, 2);
    std::fs::rename(fixture.path("old.camrig"), nested.join("old.camrig")).unwrap();
    let report = run(&fixture, false);
    assert_eq!(
        report.workspaces,
        vec![fixture.root.clone(), nested.clone()]
    );
    let row = report
        .files
        .iter()
        .find(|f| f.path == nested.join("old.camrig"))
        .unwrap();
    assert!(
        matches!(&row.outcome, UpgradeOutcome::NotConverted(reason)
            if reason.contains("is a version 1 .camrig file")),
        "{:?}",
        row.outcome
    );

    // Run in the nested workspace, the tree is that workspace alone.
    let report = run_on(&nested, true).unwrap();
    assert_eq!(report.workspace_dir, nested);
    assert_eq!(report.workspaces, vec![nested.clone()]);
    assert!(report.files.iter().all(|f| f.path.starts_with(&nested)));
}

#[test]
fn each_error_says_what_stopped_the_run() {
    let dir = tempfile::tempdir().unwrap();
    let error = run_on(dir.path(), true).unwrap_err();
    assert!(
        matches!(error, UpgradeWorkspaceError::NoWorkspace { .. }),
        "{error}"
    );
    assert!(error
        .to_string()
        .contains("no workspace file .sfm-workspace.json"));

    let fixture = fixture();
    let file = fixture.root.join(WORKSPACE_FILE_NAME);
    for (text, problem) in [
        ("{", "is not valid JSON"),
        ("{}", "has no integer 'version'"),
        (r#"{"version": 3}"#, "is version 3, and this build upgrades"),
    ] {
        std::fs::write(&file, text).unwrap();
        let error = run_on(&fixture.root, true).unwrap_err();
        assert!(
            matches!(error, UpgradeWorkspaceError::WorkspaceFile { .. }),
            "{error}"
        );
        assert!(error.to_string().contains(problem), "{error}");
    }
}

/// Replace the image names of the archive at `path` with `edit` of them,
/// which no writer does for a name its format refuses, leaving the content
/// hashes as they were.
fn edit_image_names(path: &Path, edit: impl Fn(&mut Vec<String>)) {
    rewrite_archive(path, |name, bytes| {
        if name != "images/names.json.zst" {
            return Some((name.to_string(), bytes));
        }
        let mut names: Vec<String> = serde_json::from_slice(&bytes).unwrap();
        edit(&mut names);
        Some((name.to_string(), serde_json::to_vec(&names).unwrap()))
    });
}

/// A file at the current version that its reader refuses, a `.sfmr` or
/// `.matches` that holds an image name twice or one that breaks the image name
/// rule, or a `.camrig` with a NaN rotation, is reported as refused with the
/// reader's reason, not as already current, and is left as it is. For a `.kdf`
/// index, the format crate's tests check that `read_kdf_version`, which the
/// plan calls, refuses such a file.
#[test]
fn a_current_file_the_reader_refuses_is_not_called_current() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("ws");
    let fixture = Fixture { dir, root };
    write_workspace_file(&fixture.root, 2);
    let sfmr = |path: &Path| {
        reconstruction().save(path, &Progress::none()).unwrap();
    };
    let matches = |path: &Path| {
        sfmtool_matches_format::write_matches(path, &pairwise_matches(), 3).unwrap();
    };
    let repeat = |names: &mut Vec<String>| names[1] = names[0].clone();
    let climb = |names: &mut Vec<String>| names[1] = "../b.jpg".into();
    std::fs::create_dir_all(fixture.path("sfmr")).unwrap();
    std::fs::create_dir_all(fixture.path("matches")).unwrap();
    for name in ["sfmr/repeat.sfmr", "sfmr/climb.sfmr"] {
        sfmr(&fixture.path(name));
    }
    for name in ["matches/repeat.matches", "matches/climb.matches"] {
        matches(&fixture.path(name));
    }
    edit_image_names(&fixture.path("sfmr/repeat.sfmr"), repeat);
    edit_image_names(&fixture.path("sfmr/climb.sfmr"), climb);
    edit_image_names(&fixture.path("matches/repeat.matches"), repeat);
    edit_image_names(&fixture.path("matches/climb.matches"), climb);
    write_rig(&fixture.path("nan.camrig"));
    rewrite_archive(&fixture.path("nan.camrig"), |name, mut bytes| {
        if name.starts_with("sensors/quaternions_wxyz.") {
            bytes[..8].copy_from_slice(&f64::NAN.to_le_bytes());
        }
        Some((name.to_string(), bytes))
    });

    let before = snapshot(&fixture.root);
    for dry_run in [true, false] {
        let report = run(&fixture, dry_run);
        assert_eq!(report.files.len(), 5);
        for file in &report.files {
            let reason = reason_of(&report, &file.path);
            assert!(
                matches!(file.outcome, UpgradeOutcome::NotConverted(_))
                    && reason
                        .starts_with("the current reader refuses it, so it is left as it is: "),
                "{file:?}"
            );
            let refusal = match file.path.file_stem().unwrap().to_str().unwrap() {
                "repeat" => "repeats image name 0",
                "climb" => "is not a path relative to the workspace directory",
                _ => "sensor 0 quaternion is not finite",
            };
            assert!(reason.contains(refusal), "{file:?}");
        }
        assert!(report.nothing_to_do());
    }
    assert_eq!(snapshot(&fixture.root), before);
}

#[test]
fn a_file_the_reader_cannot_parse_is_left_and_named() {
    let fixture = fixture();
    let broken = fixture.path("sfmr/broken.sfmr");
    std::fs::write(&broken, b"not a zip").unwrap();
    let report = run(&fixture, false);
    assert!(reason_of(&report, &broken).contains("the current reader refuses it"));
    assert_eq!(std::fs::read(&broken).unwrap(), b"not a zip");
}

/// Make `link` a link to the directory `target`: a junction on Windows, which
/// needs no privilege, and a symbolic link elsewhere.
fn link_directory(target: &Path, link: &Path) {
    #[cfg(windows)]
    {
        let output = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
    }
    #[cfg(not(windows))]
    std::os::unix::fs::symlink(target, link).unwrap();
}

#[test]
fn a_linked_directory_is_listed_and_not_entered() {
    let fixture = fixture();
    let outside = fixture.dir.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    write_rig(&outside.join("rig.camrig"));
    let link = fixture.path("linked");
    link_directory(&outside, &link);
    let before = snapshot(&outside);
    let report = run(&fixture, false);
    assert_eq!(report.linked_directories, vec![link.clone()]);
    assert!(report.files.iter().all(|f| !f.path.starts_with(&link)));
    assert_eq!(snapshot(&outside), before);
    // A junction is removed as a directory, which leaves its target.
    #[cfg(windows)]
    std::fs::remove_dir(&link).unwrap();
}

#[test]
fn a_run_stopped_part_way_finishes_when_run_again() {
    let fixture = fixture();
    let before = snapshot(&fixture.root);
    let flag = AtomicBool::new(false);
    // Stop once the first file of the rewrite is counted.
    let sink = |event: Event<'_>| {
        if matches!(
            event,
            Event::Count {
                done: 1,
                unit: "file",
                ..
            }
        ) {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let progress = Progress::to(&sink).cancelled_by(&flag);
    let error = upgrade_workspace(
        &fixture.root,
        &UpgradeWorkspaceOptions::default(),
        &progress,
    )
    .unwrap_err();
    assert!(matches!(error, UpgradeWorkspaceError::Cancelled), "{error}");
    assert_eq!(snapshot(&fixture.root), before);

    // Run again, it goes through every file.
    let report = run(&fixture, false);
    assert_eq!(outcomes(&report), expected_outcomes(&fixture));
}

#[test]
fn a_version_16_sfmr_is_upgraded_to_the_current_version() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("ws");
    let fixture = Fixture { dir, root };
    write_workspace_file(&fixture.root, 2);

    let v16 = fixture.path("sfmr/v16.sfmr");
    reconstruction().save(&v16, &Progress::none()).unwrap();
    rewrite_archive(&v16, relabel(16, |_| false));
    assert_eq!(
        sfmtool_sfmr_format::read_sfmr_metadata(&v16)
            .unwrap()
            .version,
        16
    );

    let before = snapshot(&fixture.root);
    let dry = run(&fixture, true);
    assert_eq!(
        outcomes(&dry),
        vec![(v16.clone(), UpgradeFileKind::Sfmr, "converted")]
    );
    assert!(dry.notes.iter().any(|n| n.contains("content_xxh128")));
    assert_eq!(snapshot(&fixture.root), before);

    let report = run(&fixture, false);
    assert_eq!(
        outcomes(&report),
        vec![(v16.clone(), UpgradeFileKind::Sfmr, "converted")]
    );
    assert!(report.notes.iter().any(|n| n.contains("content_xxh128")));
    assert_eq!(
        sfmtool_sfmr_format::read_sfmr_metadata(&v16)
            .unwrap()
            .version,
        sfmtool_sfmr_format::SFMR_FORMAT_VERSION
    );
    assert_eq!(
        sfmtool_sfmr_format::verify_sfmr(&v16).unwrap(),
        (true, vec![])
    );

    let again = run(&fixture, false);
    assert!(again.nothing_to_do(), "{again:?}");
}

/// A version 16 `.sfmr` and a version 2 `.camrig` whose camera has the name
/// those versions use for the distortion-free equidistant fisheye model are
/// both rewritten at the current version with that camera named
/// `SIMPLE_FISHEYE`.
#[test]
fn files_with_the_former_fisheye_name_are_upgraded_to_the_current_name() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("ws");
    let fixture = Fixture { dir, root };
    write_workspace_file(&fixture.root, 2);

    let (sfmr, rig) = (fixture.path("sfmr/v16.sfmr"), fixture.path("v2.camrig"));
    reconstruction().save(&sfmr, &Progress::none()).unwrap();
    write_rig(&rig);
    for (path, version) in [(&sfmr, 16), (&rig, 2)] {
        rewrite_archive(path, relabel(version, |_| false));
        rewrite_archive(path, |name, bytes| {
            if name != "cameras/metadata.json.zst" {
                return Some((name.to_string(), bytes));
            }
            let mut cameras: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            for camera in cameras.as_array_mut().unwrap() {
                camera["model"] = "EQUIDISTANT_FISHEYE".into();
                camera["parameters"] = serde_json::json!({
                    "focal_length": 130.25,
                    "principal_point_x": 135.5,
                    "principal_point_y": 240.5,
                });
            }
            Some((name.to_string(), serde_json::to_vec(&cameras).unwrap()))
        });
    }

    let report = run(&fixture, false);
    assert_eq!(
        outcomes(&report),
        vec![
            (sfmr.clone(), UpgradeFileKind::Sfmr, "converted"),
            (rig.clone(), UpgradeFileKind::Camrig, "converted"),
        ]
    );
    for path in [&sfmr, &rig] {
        let mut archive = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
        let stored =
            sfmtool_archive_io::read_zst_entry(&mut archive, "cameras/metadata.json.zst").unwrap();
        let cameras: serde_json::Value = serde_json::from_slice(&stored).unwrap();
        assert_eq!(cameras[0]["model"], "SIMPLE_FISHEYE");
        assert_eq!(cameras[0]["parameters"]["focal_length"], 130.25);
    }
    assert_eq!(
        sfmtool_camrig_format::read_camrig_metadata(&rig)
            .unwrap()
            .0
            .version,
        sfmtool_camrig_format::CAMRIG_FORMAT_VERSION
    );
    assert_eq!(
        sfmtool_camrig_format::verify_camrig(&rig).unwrap(),
        (true, vec![])
    );
    assert!(run(&fixture, false).nothing_to_do());
}

/// Older files whose `EQUIRECTANGULAR` camera holds the four values that
/// describe the full sphere are rewritten with that camera's parameters empty.
/// One that covers part of the sphere has no conversion, so its file is
/// reported failed, naming the camera, and left as it was.
#[test]
fn older_panoramas_are_upgraded_only_when_they_are_the_full_sphere() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("ws");
    let fixture = Fixture { dir, root };
    write_workspace_file(&fixture.root, 2);

    let full = (fixture.path("sfmr/full.sfmr"), fixture.path("full.camrig"));
    let partial = (
        fixture.path("sfmr/partial.sfmr"),
        fixture.path("partial.camrig"),
    );
    for ((sfmr, rig), across) in [(&full, 1.0), (&partial, 0.5)] {
        reconstruction().save(sfmr, &Progress::none()).unwrap();
        write_rig(rig);
        for (path, version) in [(sfmr, 16), (rig, 2)] {
            rewrite_archive(path, relabel(version, |_| false));
            rewrite_archive(path, |name, bytes| {
                if name != "cameras/metadata.json.zst" {
                    return Some((name.to_string(), bytes));
                }
                let mut cameras: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                for camera in cameras.as_array_mut().unwrap() {
                    let w = camera["width"].as_f64().unwrap();
                    let h = camera["height"].as_f64().unwrap();
                    camera["model"] = "EQUIRECTANGULAR".into();
                    camera["parameters"] = serde_json::json!({
                        "focal_length_x": w / (2.0 * std::f64::consts::PI * across),
                        "focal_length_y": h / std::f64::consts::PI,
                        "principal_point_x": w / 2.0,
                        "principal_point_y": h / 2.0,
                    });
                }
                Some((name.to_string(), serde_json::to_vec(&cameras).unwrap()))
            });
        }
    }

    let before: Vec<Vec<u8>> = [&partial.0, &partial.1]
        .map(|p| std::fs::read(p).unwrap())
        .into();
    let report = run(&fixture, false);
    let mut got = outcomes(&report);
    got.sort_by(|a, b| a.0.cmp(&b.0));
    let mut want = vec![
        (full.0.clone(), UpgradeFileKind::Sfmr, "converted"),
        (full.1.clone(), UpgradeFileKind::Camrig, "converted"),
        (partial.0.clone(), UpgradeFileKind::Sfmr, "not_converted"),
        (partial.1.clone(), UpgradeFileKind::Camrig, "not_converted"),
    ];
    want.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(got, want);
    for (path, before) in [&partial.0, &partial.1].into_iter().zip(before) {
        let reason = reason_of(&report, path);
        assert!(reason.contains("camera 0"), "{reason}");
        assert!(
            reason.contains("partial panoramas are no longer supported"),
            "{reason}"
        );
        assert_eq!(std::fs::read(path).unwrap(), before);
    }
    for path in [&full.0, &full.1] {
        let mut archive = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
        let stored =
            sfmtool_archive_io::read_zst_entry(&mut archive, "cameras/metadata.json.zst").unwrap();
        let cameras: serde_json::Value = serde_json::from_slice(&stored).unwrap();
        assert_eq!(cameras[0]["model"], "EQUIRECTANGULAR");
        assert_eq!(cameras[0]["parameters"], serde_json::json!({}));
    }
}

/// A version 16 `sift_files` file written without `tracks/keypoints_xy`, with
/// no `.sift` files to build the column from, fails, and a dry run reports it
/// failed with the reason the run gives, writing nothing either way.
#[test]
fn a_version_16_sfmr_without_keypoints_or_sift_files_fails_in_a_dry_run_as_in_a_run() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("ws");
    let fixture = Fixture { dir, root };
    write_workspace_file(&fixture.root, 2);

    let v16 = fixture.path("sfmr/v16.sfmr");
    reconstruction().save(&v16, &Progress::none()).unwrap();
    crate::reconstruction::data::rewrite_as_version_16_without_keypoints(&v16);
    let before = snapshot(&fixture.root);

    let dry = run(&fixture, true);
    let report = run(&fixture, false);
    let failed = vec![(v16.clone(), UpgradeFileKind::Sfmr, "failed")];
    assert_eq!(outcomes(&dry), failed);
    assert_eq!(outcomes(&report), failed);
    let reason = reason_of(&report, &v16);
    assert!(
        reason.starts_with("it could not be written: ")
            && reason.contains("tracks/keypoints_xy")
            && reason.contains(".sift: no such file")
            && reason.contains("Restore the .sift files"),
        "{reason}"
    );
    assert_eq!(reason_of(&dry, &v16), reason);
    assert_eq!(snapshot(&fixture.root), before);
}

#[test]
fn a_version_3_kdf_is_upgraded_to_the_current_version() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("ws");
    let fixture = Fixture { dir, root };
    write_workspace_file(&fixture.root, 2);

    let current = fixture.path("current.kdf");
    write_index(&current);
    let v3 = fixture.path("index/v3.kdf");
    std::fs::create_dir_all(v3.parent().unwrap()).unwrap();
    std::fs::copy(&current, &v3).unwrap();
    as_kdf_version_3(&v3);
    assert_eq!(sfmtool_kdf_format::read_kdf_version(&v3).unwrap(), 3);
    let options = sfmtool_kdf_format::KdfOpenOptions::default();
    sfmtool_kdf_format::verify_kdf_counts::<u8>(&v3, options.clone(), &Progress::none()).unwrap();

    // The same file among the SIFT indexes and among the cluster patches, of this
    // workspace and of one nested in it: a file there is named by the version it
    // was written in, so it is neither listed nor rewritten.
    let nested = fixture.path("nested");
    write_workspace_file(&nested, 2);
    let directories = [
        crate::bench::SIFT_INDEX_DIR_NAME,
        crate::bench::CLUSTER_PATCHES_DIR_NAME,
    ];
    let named: Vec<PathBuf> = [&fixture.root, &nested]
        .into_iter()
        .flat_map(|root| directories.map(|name| root.join(name)))
        .map(|directory| {
            std::fs::create_dir(&directory).unwrap();
            let index = directory.join(format!("{}.kdf", "0".repeat(32)));
            std::fs::copy(&v3, &index).unwrap();
            index
        })
        .collect();

    let expected = vec![
        (current.clone(), UpgradeFileKind::Kdf, "already_current"),
        (v3.clone(), UpgradeFileKind::Kdf, "converted"),
    ];
    let before = snapshot(&fixture.root);
    let dry = run(&fixture, true);
    assert_eq!(outcomes(&dry), expected);
    assert_eq!(snapshot(&fixture.root), before);

    let report = run(&fixture, false);
    assert_eq!(outcomes(&report), expected);
    // Rewriting an index changes no point ID, so there is no note.
    assert!(report.notes.is_empty(), "{:?}", report.notes);
    assert_eq!(
        sfmtool_kdf_format::read_kdf_version(&v3).unwrap(),
        sfmtool_kdf_format::KDF_FORMAT_VERSION
    );
    sfmtool_kdf_format::verify_kdf_counts::<u8>(&v3, options.clone(), &Progress::none()).unwrap();
    // The upgraded index is the index the writer writes.
    let (upgraded, written) = (
        sfmtool_kdf_format::KdfFile::<u8>::open(&v3, options.clone()).unwrap(),
        sfmtool_kdf_format::KdfFile::<u8>::open(&current, options).unwrap(),
    );
    assert_eq!(upgraded.content_xxh128(), written.content_xxh128());
    drop((upgraded, written));
    for index in named {
        assert_eq!(sfmtool_kdf_format::read_kdf_version(&index).unwrap(), 3);
    }

    let again = run(&fixture, false);
    assert!(again.nothing_to_do(), "{again:?}");
}
