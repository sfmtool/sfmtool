// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `clean_workspace` on a workspace with another nested in it, each with saved
//! reconstructions and small `.sift` files. A run opens no entry, so an entry
//! here is a few bytes under the name that a request looks for.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

use super::*;
use crate::bench::sift_index::tests::write_sift;
use crate::progress::Event;
use crate::SfmrReconstruction;

/// How many images of a reconstruction have a `.sift` file.
const WITH_SIFT: usize = 3;

struct Fixture {
    _dir: tempfile::TempDir,
    /// The directory that holds the workspace and what is outside it.
    outer: PathBuf,
    root: PathBuf,
}

impl Fixture {
    fn path(&self, relative: &str) -> PathBuf {
        self.root.join(relative)
    }

    fn write(&self, relative: &str) -> PathBuf {
        let path = self.path(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"a few bytes").unwrap();
        path
    }

    /// The loaded `.sfmr` file at `file`, saved with the images `<images>/…` of
    /// the workspace that `workspace` leads to from the file's directory.
    fn save(&self, file: &str, workspace: &str, images: &str) -> SfmrReconstruction {
        let mut recon = SfmrReconstruction::demo(12);
        recon.metadata.workspace.absolute_path = String::new();
        recon.metadata.workspace.relative_path = workspace.into();
        recon.metadata.workspace.contents.feature_prefix_dir = "features/sift-test".into();
        for (i, image) in recon.image_set.images.iter_mut().enumerate() {
            // Not in the image name order: `frame_10` is before `frame_9`.
            image.name = format!("{images}/frame_{}.jpg", 10 - i);
        }
        recon.save(&self.path(file), &Progress::none()).unwrap();
        let recon = SfmrReconstruction::load(&self.path(file), &Progress::none()).unwrap();
        for image in 0..WITH_SIFT {
            write_sift(&recon, image, 1, image as u8);
        }
        recon
    }

    /// The `.sift` file of `recon`'s image `index`, in the workspace at the root and
    /// in the spelling a report gives, which starts with the path the run was given.
    /// `recon` itself has the workspace's resolved path, which differs where the
    /// temporary directory is reached through a link or a short name.
    fn sift(&self, recon: &SfmrReconstruction, index: usize) -> PathBuf {
        let prefix = &recon.metadata.workspace.contents.feature_prefix_dir;
        sift_path(&self.root, prefix, &recon.image_set.images[index].name)
    }
}

fn write_workspace_file(dir: &Path, json: &str) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join(WORKSPACE_FILE_NAME), json).unwrap();
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let outer: PathBuf = dir.path().components().collect();
    let root = outer.join("ws");
    write_workspace_file(&root, r#"{"version": 2}"#);
    write_workspace_file(&root.join("nested"), r#"{"version": 2}"#);
    Fixture {
        _dir: dir,
        outer,
        root,
    }
}

/// Where a request for `recon` looks for its index and its cluster patches, in
/// the workspace at `dir`.
fn entry_paths(recon: &SfmrReconstruction, dir: &Path) -> [PathBuf; 2] {
    let index = SiftIndexKey::of(recon, &Progress::none()).unwrap().unwrap();
    let options = read_mipmap_options(dir).unwrap();
    let patches = ClusterPatchesKey::of(index, Some(&options));
    [index.index_path(dir), patches.file_path(dir)]
}

/// Write the entries of `recon` in the workspace at `dir`.
fn write_entries(recon: &SfmrReconstruction, dir: &Path) -> [PathBuf; 2] {
    let paths = entry_paths(recon, dir);
    for path in &paths {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"an entry").unwrap();
    }
    paths
}

fn set_age(path: &Path, age: Duration) {
    let file = std::fs::File::options().write(true).open(path).unwrap();
    file.set_modified(SystemTime::now() - age).unwrap();
}

/// Every file under `dir`, by path, with its bytes, links not entered.
fn snapshot(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut files = BTreeMap::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let entry = entry.unwrap();
            let file_type = entry.file_type().unwrap();
            if file_type.is_dir() {
                stack.push(entry.path());
            } else if file_type.is_file() {
                files.insert(entry.path(), std::fs::read(entry.path()).unwrap());
            }
        }
    }
    files
}

fn run(path: &Path, dry_run: bool) -> Result<CleanWorkspaceReport, CleanWorkspaceError> {
    let options = CleanWorkspaceOptions { dry_run };
    clean_workspace(path, &options, &Progress::none())
}

fn clean(fixture: &Fixture) -> CleanWorkspaceReport {
    run(&fixture.root, false).unwrap()
}

fn deleted(report: &CleanWorkspaceReport) -> BTreeSet<PathBuf> {
    let files = report.files.iter();
    files
        .filter(|f| matches!(f.outcome, CleanOutcome::Deleted(_)))
        .map(|f| f.path.clone())
        .collect()
}

fn kept(report: &CleanWorkspaceReport) -> BTreeSet<PathBuf> {
    let files = report.files.iter();
    files
        .filter(|f| f.outcome == CleanOutcome::Kept)
        .map(|f| f.path.clone())
        .collect()
}

fn paths(problems: &[FileProblem]) -> Vec<PathBuf> {
    problems.iter().map(|p| p.path.clone()).collect()
}

/// The paths of `problems`, whose reasons do not name the file again.
fn paths_named_once(problems: &[FileProblem]) -> Vec<PathBuf> {
    for problem in problems {
        let name = problem.path.file_name().unwrap().to_str().unwrap();
        assert!(!problem.reason.contains(name), "{problem:?}");
    }
    paths(problems)
}

/// Write the archive at `path` again with `key` of its JSON entry `entry` set to
/// `value`.
fn set_json_key(path: &Path, entry: &str, key: &str, value: serde_json::Value) {
    use std::io::{Cursor, Read, Write};

    let mut archive = zip::ZipArchive::new(Cursor::new(std::fs::read(path).unwrap())).unwrap();
    let mut out = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
    let stored =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for i in 0..archive.len() {
        let mut file = archive.by_index(i).unwrap();
        let name = file.name().unwrap().to_string();
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).unwrap();
        if name == entry {
            let mut json: serde_json::Value =
                serde_json::from_slice(&zstd::decode_all(&bytes[..]).unwrap()).unwrap();
            json[key] = value.clone();
            bytes = zstd::encode_all(&serde_json::to_vec(&json).unwrap()[..], 3).unwrap();
        }
        out.start_file(&name, stored).unwrap();
        out.write_all(&bytes).unwrap();
    }
    out.finish().unwrap();
}

fn set<const N: usize>(paths: [PathBuf; N]) -> BTreeSet<PathBuf> {
    paths.into()
}

/// The entries of the two workspaces' reconstructions stay, and those that no
/// `.sfmr` file of theirs uses go, with old temporary files and orphan mip level
/// files. A dry run says the same and deletes nothing, and a run changes no
/// other file.
#[test]
fn what_no_sfmr_file_uses_is_deleted_and_nothing_else_is() {
    let fixture = fixture();
    let nested = fixture.path("nested");
    let first = fixture.save("sfmr/first.sfmr", "..", "a");
    let edited = fixture.save("sfmr/edited.sfmr", "..", "a");
    // Saved in the outer workspace, and of the nested one.
    let inner = fixture.save("sfmr/inner.sfmr", "../nested", "b");
    let [index, patches] = write_entries(&first, &fixture.root);
    assert_eq!(
        entry_paths(&edited, &fixture.root),
        [index.clone(), patches.clone()]
    );
    let [inner_index, inner_patches] = write_entries(&inner, &nested);

    // The nested workspace's entries in the outer one are nobody's there.
    let [elsewhere_index, elsewhere_patches] = write_entries(&inner, &fixture.root);
    // An index of an older format version, of the same images.
    let names = first.image_set.images[..WITH_SIFT].iter().enumerate();
    let images = names.map(|(i, image)| {
        let hash = read_sift_content_hash(&first.sift_path_for_image(i).unwrap()).unwrap();
        (image.name.as_str(), hash)
    });
    let of_version = |version| {
        SiftIndexKey::of_images("features/sift-test", images.clone().collect(), version)
            .index_path(&fixture.root)
    };
    assert_eq!(of_version(KDF_FORMAT_VERSION), index);
    let older = of_version(KDF_FORMAT_VERSION - 1);
    std::fs::write(&older, b"an entry").unwrap();
    // Files a killed build left, and one a build may still be writing.
    let stamp = "0000abcd0000000112345678";
    let left = [
        PathBuf::from(format!("{}.tmp{stamp}", index.display())),
        PathBuf::from(format!("{}.tmp{stamp}", inner_patches.display())),
        fixture.path(".sfm-cluster-patches/.CACHEDIR.TAG.123-4.tmp"),
    ];
    for path in &left {
        std::fs::write(path, b"part of one").unwrap();
        set_age(path, Duration::from_secs(61 * 60));
    }
    let [left_index, left_patches, left_tag] = left;
    let being_written = PathBuf::from(format!("{}.tmp{stamp}", patches.display()));
    std::fs::write(&being_written, b"part of one").unwrap();
    let orphan = fixture.write(".sfm-mipmaps/a/gone.jpg-mip1-q95-gsRGB.jpg");
    let inner_orphan = fixture.write("nested/.sfm-mipmaps/gone.jpg-mip1-q95-gsRGB.jpg");

    // Files that are not judged: names that are no entry's, the files of older
    // releases beside a `.sfmr`, and an entry's name in another directory.
    let key = "0123456789abcdef0123456789abcdef";
    for name in [
        ".sfm-sift-indexes/CACHEDIR.TAG".to_string(),
        ".sfm-sift-indexes/mine.kdf".to_string(),
        format!(".sfm-sift-indexes/{key}.matches"),
        format!(".sfm-sift-indexes/deeper/{key}.kdf"),
        format!(".sfm-cluster-patches/{key}.kdf"),
        format!("sfmr/{key}.kdf"),
        "sfmr/first-sift-index.kdf".to_string(),
        "sfmr/first-cluster-patches.matches".to_string(),
        ".sfm-mipmaps/a/notes.txt".to_string(),
    ] {
        let path = fixture.write(&name);
        set_age(&path, Duration::from_secs(61 * 60));
    }

    let before = snapshot(&fixture.outer);
    let planned = run(&fixture.path("sfmr"), true).unwrap();
    assert_eq!(snapshot(&fixture.outer), before);
    assert!(planned.dry_run);

    let report = clean(&fixture);
    let gone = set([
        elsewhere_index,
        elsewhere_patches,
        older,
        left_index,
        left_patches,
        left_tag,
        orphan,
        inner_orphan,
    ]);
    assert_eq!(deleted(&report), gone);
    let stay = set([index, patches, inner_index, inner_patches, being_written]);
    assert_eq!(kept(&report), stay);
    assert_eq!(planned.files, report.files);
    assert_eq!(report.workspace_dir, fixture.root);
    assert_eq!(report.workspaces, [fixture.root.clone(), nested]);
    assert_eq!((&report.failed, &report.refused), (&vec![], &vec![]));

    let mut expected = before;
    expected.retain(|path, _| !gone.contains(path));
    assert_eq!(snapshot(&fixture.outer), expected);

    let again = clean(&fixture);
    assert_eq!(deleted(&again), BTreeSet::new());
}

/// The key is that of the files as they are now: an entry goes when a `.sift`
/// file it was made from was extracted again, when an image gets its first one,
/// and when the workspace's `mipmap_options` change, which only the cluster
/// patches depend on.
#[test]
fn an_entry_goes_when_the_files_it_was_made_from_change() {
    let fixture = fixture();
    let recon = fixture.save("scene.sfmr", ".", "a");
    let before = write_entries(&recon, &fixture.root);
    assert_eq!(kept(&clean(&fixture)), set(before.clone()));

    write_sift(&recon, 1, 1, 99);
    assert_eq!(deleted(&clean(&fixture)), set(before));

    let before = write_entries(&recon, &fixture.root);
    write_sift(&recon, WITH_SIFT, 1, 7);
    assert_eq!(deleted(&clean(&fixture)), set(before));

    let [index, patches] = write_entries(&recon, &fixture.root);
    let options = r#"{"version": 2, "mipmap_options":
        {"jpeg_quality": 80, "full_resolution_jpeg_quality": 95}}"#;
    write_workspace_file(&fixture.root, options);
    let report = clean(&fixture);
    assert_eq!(deleted(&report), set([patches]));
    assert_eq!(kept(&report), set([index.clone()]));

    // With no `.sift` file there is no key, and with no `.sfmr` file no use.
    std::fs::remove_dir_all(fixture.path("a/features")).unwrap();
    assert_eq!(deleted(&clean(&fixture)), set([index.clone()]));
    std::fs::remove_file(fixture.path("scene.sfmr")).unwrap();
    std::fs::write(&index, b"an entry").unwrap();
    assert_eq!(deleted(&clean(&fixture)), set([index]));
}

/// Keeps a file from being read while it is held: opened with no sharing on
/// Windows, and with no permission elsewhere.
struct Unreadable {
    #[cfg(windows)]
    _held: std::fs::File,
    #[cfg(not(windows))]
    path: PathBuf,
}

impl Unreadable {
    /// `None` where this process reads the file all the same, as root does.
    fn new(path: &Path) -> Option<Self> {
        #[cfg(windows)]
        let held = {
            use std::os::windows::fs::OpenOptionsExt;
            let mut options = std::fs::OpenOptions::new();
            Self {
                _held: options.read(true).share_mode(0).open(path).unwrap(),
            }
        };
        #[cfg(not(windows))]
        let held = {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
            Self {
                path: path.to_path_buf(),
            }
        };
        std::fs::File::open(path).is_err().then_some(held)
    }
}

#[cfg(not(windows))]
impl Drop for Unreadable {
    fn drop(&mut self) {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o644));
    }
}

/// What a file that cannot be read may use is kept: every entry of the tree for
/// a `.sfmr` file, which could be of any workspace, and those of its workspace for
/// a `.sift` file. The mipmaps depend on neither.
#[test]
fn what_an_unreadable_file_may_use_is_kept_and_the_file_is_named() {
    let fixture = fixture();
    let nested = fixture.path("nested");
    let unused = fixture.save("unused.sfmr", ".", "b");
    let entries = write_entries(&unused, &fixture.root);
    let inner_entries = write_entries(&unused, &nested);
    std::fs::remove_file(fixture.path("unused.sfmr")).unwrap();
    let left = PathBuf::from(format!(
        "{}.tmp0000abcd0000000112345678",
        entries[0].display()
    ));
    std::fs::write(&left, b"part of one").unwrap();
    set_age(&left, Duration::from_secs(61 * 60));
    let recon = fixture.save("scene.sfmr", ".", "a");
    let mip_level = ".sfm-mipmaps/gone.jpg-mip1-q95-gsRGB.jpg";

    let locked = fixture.path("scene.sfmr");
    if let Some(held) = Unreadable::new(&locked) {
        let orphan = fixture.write(mip_level);
        let report = clean(&fixture);
        assert_eq!(deleted(&report), set([orphan]));
        assert_eq!(kept(&report).len(), 5, "{:?}", report.files);
        assert_eq!(paths_named_once(&report.failed), [locked]);
        assert_eq!(report.refused, []);
        drop(held);
    }

    let locked = fixture.sift(&recon, 1);
    if let Some(held) = Unreadable::new(&locked) {
        let orphan = fixture.write(mip_level);
        let report = clean(&fixture);
        let [index, patches] = inner_entries;
        assert_eq!(deleted(&report), set([orphan, index, patches]));
        assert_eq!(kept(&report).len(), 3, "{:?}", report.files);
        assert_eq!(paths_named_once(&report.failed), [locked]);
        drop(held);

        // Once it reads, what it does not use goes.
        let [index, patches] = entries;
        assert_eq!(deleted(&clean(&fixture)), set([index, patches, left]));
    }
}

/// A `.sfmr` file that the reader refuses uses nothing, and neither does a
/// reconstruction with a `.sift` file that it refuses. Both are named.
#[test]
fn a_file_the_reader_refuses_uses_no_entry_and_is_named() {
    let fixture = fixture();
    let recon = fixture.save("scene.sfmr", ".", "a");
    let other = fixture.save("other.sfmr", ".", "b");
    let [index, patches] = write_entries(&recon, &fixture.root);
    let used = write_entries(&other, &fixture.root);
    let broken_sift = fixture.sift(&recon, 0);
    std::fs::write(&broken_sift, b"not an archive").unwrap();
    // Whoever has only the error learns from it, once, which file it is of.
    let named = broken_sift.display().to_string();
    let error = read_sift_content_hash(&broken_sift).unwrap_err();
    assert_eq!(error.to_string().matches(&named).count(), 1, "{error}");
    let broken = fixture.write("broken.sfmr");

    let report = clean(&fixture);
    assert_eq!(deleted(&report), set([index, patches]));
    assert_eq!(kept(&report), set(used));
    assert_eq!(paths_named_once(&report.refused), [broken_sift, broken]);
    assert_eq!(report.failed, []);
}

/// A file of a version that is no longer read is refused, and its reason says so
/// without the path the report gives beside it.
#[test]
fn a_file_of_an_older_version_is_refused_and_named_once() {
    let fixture = fixture();
    let recon = fixture.save("scene.sfmr", ".", "a");
    let entries = write_entries(&recon, &fixture.root);
    let sift = fixture.sift(&recon, 0);
    set_json_key(&sift, "metadata.json.zst", "version", 1.into());
    let older = fixture.path("older.sfmr");
    std::fs::copy(fixture.path("scene.sfmr"), &older).unwrap();
    set_json_key(&older, "metadata.json.zst", "version", 15.into());

    let report = clean(&fixture);
    assert_eq!(deleted(&report), set(entries));
    assert_eq!(paths_named_once(&report.refused), [sift, older]);
    let says = [
        "it is a version 1 .sift file",
        "it is a version 15 .sfmr file",
    ];
    for (problem, says) in report.refused.iter().zip(says) {
        assert!(problem.reason.starts_with(says), "{problem:?}");
    }
    assert_eq!(report.failed, []);
}

/// A `.sift` file that opens and records no readable content hash is refused by
/// a request, whose error names it once, and by the run.
#[test]
fn a_content_hash_that_cannot_be_parsed_is_refused_and_the_file_named_once() {
    let fixture = fixture();
    let recon = fixture.save("scene.sfmr", ".", "a");
    let entries = write_entries(&recon, &fixture.root);
    let sift = fixture.sift(&recon, 0);
    let entry = "content_hash.json.zst";
    set_json_key(&sift, entry, "content_xxh128", "not a hash".into());

    let error = SiftIndexKey::of(&recon, &Progress::none()).unwrap_err();
    let error = error.to_string();
    let named = recon.sift_path_for_image(0).unwrap();
    let named = named.display().to_string();
    assert_eq!(error.matches(&named).count(), 1, "{error}");
    assert!(error.contains("content hash"), "{error}");

    let report = clean(&fixture);
    assert_eq!(deleted(&report), set(entries));
    assert_eq!(paths_named_once(&report.refused), [sift]);
    let reason = &report.refused[0].reason;
    assert!(reason.contains("content hash"), "{reason}");
}

/// A `.sift` file that the reader refuses is not one that is missing. The entries
/// made before image 0 had a file are in use while it has none, and not once it
/// has a damaged one, with which a request for them fails.
#[test]
fn a_refused_sift_file_is_not_taken_as_missing() {
    let fixture = fixture();
    let recon = fixture.save("scene.sfmr", ".", "a");
    let sift = fixture.sift(&recon, 0);
    std::fs::remove_file(&sift).unwrap();
    let without = write_entries(&recon, &fixture.root);
    assert_eq!(kept(&clean(&fixture)), set(without.clone()));

    std::fs::write(&sift, b"not an archive").unwrap();
    assert!(SiftIndexKey::of(&recon, &Progress::none()).is_err());
    let report = clean(&fixture);
    assert_eq!(deleted(&report), set(without));
    assert_eq!(paths(&report.refused), [sift]);
}

/// A reconstruction with a `.sift` file it was not built from cannot use its
/// feature indexes there, and a request still gives the key of the files on disk,
/// so the entries with that key are in use.
#[test]
fn a_sift_file_of_another_extraction_keeps_the_entries_a_request_finds() {
    let fixture = fixture();
    let mut recon = fixture.save("scene.sfmr", ".", "a");
    for image in WITH_SIFT..recon.image_set.images.len() {
        write_sift(&recon, image, 1, image as u8);
    }
    recon.record_sift_content_hashes();
    let file = fixture.path("scene.sfmr");
    recon.save(&file, &Progress::none()).unwrap();
    let recon = SfmrReconstruction::load(&file, &Progress::none()).unwrap();
    recon.checked_sift_path(1).unwrap();
    let before = write_entries(&recon, &fixture.root);

    write_sift(&recon, 1, 1, 99);
    let error = recon.checked_sift_path(1).unwrap_err().to_string();
    assert!(error.contains("its content hash differs"), "{error}");
    let after = write_entries(&recon, &fixture.root);
    let report = clean(&fixture);
    assert_eq!(kept(&report), set(after));
    assert_eq!(deleted(&report), set(before));
    assert_eq!((&report.failed, &report.refused), (&vec![], &vec![]));
}

/// Without valid `mipmap_options` the key of the cluster patches is not known,
/// so they are all kept. The key of an index does not depend on them.
#[test]
fn invalid_mipmap_options_keep_the_cluster_patches() {
    let fixture = fixture();
    let recon = fixture.save("scene.sfmr", ".", "a");
    let other = fixture.save("other.sfmr", ".", "b");
    let [index, patches] = write_entries(&recon, &fixture.root);
    let [other_index, other_patches] = write_entries(&other, &fixture.root);
    std::fs::remove_file(fixture.path("other.sfmr")).unwrap();
    write_workspace_file(&fixture.root, r#"{"version": 2, "mipmap_options": 3}"#);

    let report = clean(&fixture);
    assert_eq!(deleted(&report), set([other_index]));
    assert_eq!(kept(&report), set([index, patches, other_patches]));
    let file = fixture.path(WORKSPACE_FILE_NAME);
    // One reason is the run's and the other the mipmap prune's.
    assert_eq!(paths_named_once(&report.failed), [file.clone(), file]);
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

/// A cache directory that is a link is not entered, nor is a link with an
/// entry's name in one, and a directory with an entry's name stays.
#[test]
fn no_link_is_entered_and_no_directory_is_deleted() {
    let fixture = fixture();
    let name = "0123456789abcdef0123456789abcdef";
    let outside = fixture.outer.join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join(format!("{name}.kdf")), b"theirs").unwrap();
    let indexes = fixture.path(".sfm-sift-indexes");
    link_directory(&outside, &indexes);
    let patches = fixture.path(".sfm-cluster-patches");
    let directory = patches.join(format!("f{}.matches", &name[1..]));
    std::fs::create_dir_all(&directory).unwrap();
    let link = patches.join(format!("{name}.matches"));
    link_directory(&outside, &link);
    let unused = fixture.write(&format!(".sfm-cluster-patches/e{}.matches", &name[1..]));

    let report = clean(&fixture);
    assert_eq!(deleted(&report), set([unused]));
    assert_eq!(report.links, [link.clone(), indexes.clone()]);
    // What is behind a link is not even judged.
    assert_eq!(report.failed, []);
    assert!(link.is_dir() && directory.is_dir());
    assert_eq!(snapshot(&outside).len(), 1);
    // A junction is removed as a directory, which leaves its target.
    #[cfg(windows)]
    for link in [link, indexes] {
        std::fs::remove_dir(link).unwrap();
    }
}

#[test]
fn a_tree_that_cannot_be_cleaned_is_refused_before_anything_is_deleted() {
    let fixture = fixture();
    let unused = fixture.write(".sfm-sift-indexes/0123456789abcdef0123456789abcdef.kdf");
    let error = run(&fixture.outer, false).unwrap_err();
    assert!(
        matches!(&error, CleanWorkspaceError::NoWorkspace { path } if *path == fixture.outer),
        "{error}"
    );
    for (json, says) in [
        (
            r#"{"version": 1}"#,
            "is version 1, and this sfmtool cleans a version 2 workspace. sfmtool 0.4.1 is",
        ),
        (r#"{"version": 3}"#, "is version 3, and this build cleans"),
        ("{", "is not valid JSON"),
    ] {
        write_workspace_file(&fixture.path("nested"), json);
        let error = run(&fixture.root, false).unwrap_err().to_string();
        assert!(error.contains(says), "{error}");
        assert!(unused.is_file());
    }
}

/// A run stopped part way leaves whole files, and the next one does the rest.
#[test]
fn a_cancelled_run_keeps_what_it_has_not_reached() {
    let fixture = fixture();
    for digit in ["0", "1", "2"] {
        fixture.write(&format!(".sfm-sift-indexes/{}.kdf", digit.repeat(32)));
    }
    let flag = AtomicBool::new(false);
    let phases = std::sync::Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, .. } => phases.lock().unwrap().push(phase.to_string()),
        // Only the entries are three files.
        Event::Count {
            done: 1,
            total: Some(3),
            ..
        } => flag.store(true, Ordering::Relaxed),
        _ => {}
    };
    let progress = Progress::to(&sink).cancelled_by(&flag);
    let error =
        clean_workspace(&fixture.root, &CleanWorkspaceOptions::default(), &progress).unwrap_err();
    assert!(matches!(error, CleanWorkspaceError::Cancelled), "{error}");
    assert_eq!(
        *phases.lock().unwrap(),
        [
            "find files",
            "read reconstructions",
            "read .sift files",
            "delete unused files"
        ]
    );
    assert_eq!(deleted(&clean(&fixture)).len(), 2);
}
