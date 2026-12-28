// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Delete the files of a workspace's cache directories that nothing uses:
//! [`clean_workspace`], which `sfm ws clean` calls.
//!
//! Each set of images that a run asks for leaves a SIFT index and a
//! cluster-patches file, each named by a key ([`SiftIndexKey`],
//! [`ClusterPatchesKey`]), and nothing else removes one. An entry is in use when
//! it has the key of a `.sfmr` file in the tree, as the workspace's files are
//! now. The keys are computed from the `.sfmr` files' metadata and image names and
//! the `.sift` files' metadata, so no reconstruction is loaded and no entry is
//! opened. [`prune_mipmaps`] cleans the mipmap directory. See
//! `specs/cli/workspace/ws-clean-command.md`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::fmt;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use rayon::prelude::*;
use serde::Serialize;
use sfmtool_sfmr_format::SfmrError;
use sfmtool_sift_format::SiftError;

use super::tree::{find_root, is_file_system_error, read_workspace_version, walk, WalkError};
use super::{
    read_mipmap_options, WORKSPACE_FILE_NAME, WORKSPACE_LAST_RELEASE_READING_VERSION_1,
    WORKSPACE_VERSION,
};
use crate::bench::{
    read_sift_content_hash, ClusterPatchesKey, SiftIndexKey, CLUSTER_PATCHES_DIR_NAME,
    SIFT_INDEX_DIR_NAME,
};
use crate::camera::mipmap::{
    delete_cache_file, left_temporary, prune_mipmaps, real_dir, Linked, PruneMipmapsOptions,
};
use crate::features::kdforest::KDF_FORMAT_VERSION;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::data::sift_path;

/// How [`clean_workspace`] runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CleanWorkspaceOptions {
    /// Judge every file and delete none. The report then gives the outcome each
    /// file would have.
    pub dry_run: bool,
}

/// The kinds of file a cache directory of a workspace holds, one for each
/// directory. A temporary file has the kind of the directory it is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheFileKind {
    /// A SIFT index, in `.sfm-sift-indexes/`.
    SiftIndex,
    /// A cluster-patches file, in `.sfm-cluster-patches/`.
    ClusterPatches,
    /// A mip level file, in `.sfm-mipmaps/`.
    MipLevel,
}

/// What the run did to a file of a cache directory, or in a dry run what it
/// would do.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "outcome", content = "reason", rename_all = "snake_case")]
pub enum CleanOutcome {
    /// Deleted, for the reason given.
    Deleted(String),
    /// Left as it is: it is in use, or a file that could not be read may use it.
    Kept,
}

/// One file of a cache directory and its outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CleanedFile {
    /// The file.
    pub path: PathBuf,
    /// Its kind.
    pub kind: CacheFileKind,
    /// What was done to it.
    #[serde(flatten)]
    pub outcome: CleanOutcome,
}

/// A file or directory that the run could not use, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileProblem {
    /// The file or directory.
    pub path: PathBuf,
    /// What is wrong.
    pub reason: String,
}

/// What [`clean_workspace`] did, or in a dry run what it would do. Each list is
/// sorted by path, except that `files` is sorted by kind first.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CleanWorkspaceReport {
    /// The root of the tree: the workspace found from the path the run was
    /// given.
    pub workspace_dir: PathBuf,
    /// The workspaces of the tree, the root first, then each nested one
    /// sorted by path.
    pub workspaces: Vec<PathBuf>,
    /// Whether this was a dry run, which deleted nothing.
    pub dry_run: bool,
    /// The files of the cache directories: every one whose name is an entry's,
    /// a mip level file's or a temporary file's, without those in `failed`.
    pub files: Vec<CleanedFile>,
    /// The `.sfmr` files the reader refuses, which use no entry, since nothing
    /// can open them, and the `.sift` files it refuses, with which a
    /// reconstruction that has the image has no key.
    pub refused: Vec<FileProblem>,
    /// The files and directories that could not be read, judged or deleted. Where
    /// a `.sfmr` or a `.sift` file is one, no entry it may use is deleted.
    pub failed: Vec<FileProblem>,
    /// The symbolic links and junctions to directories the walk found, and the
    /// links in a cache directory. None is entered or deleted.
    pub links: Vec<PathBuf>,
}

/// Why [`clean_workspace`] stopped. Each is raised before any file is deleted,
/// except [`Cancelled`](Self::Cancelled): what was deleted before a
/// cancellation stays deleted.
#[derive(Debug)]
pub enum CleanWorkspaceError {
    /// No `.sfm-workspace.json` at or above the path.
    NoWorkspace {
        /// The path searched from.
        path: PathBuf,
    },
    /// A workspace file of the tree is version 1. Its features and
    /// reconstructions are of versions this build does not read.
    Version1Workspace {
        /// The workspace file.
        path: PathBuf,
    },
    /// A workspace file of the tree cannot be read or is of a version this
    /// build does not know.
    WorkspaceFile {
        /// The workspace file.
        path: PathBuf,
        /// What is wrong.
        problem: String,
    },
    /// A directory of the tree could not be listed, so a `.sfmr` file in it, and
    /// the entries it uses, could be missed.
    ListFolder {
        /// The directory.
        folder: PathBuf,
        /// What went wrong.
        problem: String,
    },
    /// The caller asked the run to stop.
    Cancelled,
}

impl fmt::Display for CleanWorkspaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoWorkspace { path } => write!(
                f,
                "no workspace file {WORKSPACE_FILE_NAME} was found in {} or any directory \
                 above it",
                path.display()
            ),
            Self::Version1Workspace { path } => write!(
                f,
                "the workspace file {} is version 1, and this sfmtool cleans a version 2 \
                 workspace. sfmtool {WORKSPACE_LAST_RELEASE_READING_VERSION_1} is the last \
                 release that upgrades a version 1 workspace: install it, run `sfm ws upgrade` \
                 on the workspace, then use the workspace with this release.",
                path.display()
            ),
            Self::WorkspaceFile { path, problem } => {
                write!(f, "the workspace file {} {problem}", path.display())
            }
            Self::ListFolder { folder, problem } => {
                write!(f, "failed to list {}: {problem}", folder.display())
            }
            Self::Cancelled => write!(
                f,
                "the run was cancelled; what it deleted before that stays deleted"
            ),
        }
    }
}

impl std::error::Error for CleanWorkspaceError {}

impl From<Cancelled> for CleanWorkspaceError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<WalkError> for CleanWorkspaceError {
    fn from(error: WalkError) -> Self {
        match error {
            WalkError::ListFolder { folder, problem } => Self::ListFolder { folder, problem },
            WalkError::Cancelled => Self::Cancelled,
        }
    }
}

/// Delete the files that nothing uses from the cache directories of the tree of
/// workspaces whose root is the workspace at or above `path`, and report every
/// file and what became of it.
///
/// The tree is that workspace and every workspace nested in it. In each:
///
/// - **`.sfm-sift-indexes/` and `.sfm-cluster-patches/`**: an entry that has the
///   key of no `.sfmr` file in the tree is deleted, and so is a temporary file
///   over an hour old
///   ([`TEMPORARY_FILE_MAX_AGE`](crate::camera::mipmap::TEMPORARY_FILE_MAX_AGE)).
///   The key is that of the workspace's files as they are now, so an entry of
///   another set of images, of an older format version or of a `.sift` file that
///   was extracted again is not in use.
/// - **`.sfm-mipmaps/`**: the orphans are deleted, by [`prune_mipmaps`].
///
/// Where the file system will not give up a `.sfmr` file, no index, no cluster
/// patches and no temporary file of them is deleted in the tree, since the file
/// could use any of them; where it will not give up a `.sift` file, none in that
/// file's workspace. The report names the file under `failed`.
///
/// Only regular files are deleted, and only those whose name is an entry's, a mip
/// level file's or a temporary file's. No link is entered and no directory is
/// deleted. An entry that is used only by a reconstruction that is not a `.sfmr`
/// file in the tree is deleted too, and the next run that asks for it builds it
/// again.
///
/// `progress` gets the phases `find files`, `read reconstructions`, `read .sift
/// files`, `delete unused files` and `prune mipmaps`, with counts, and is asked
/// between files whether to stop.
///
/// ```no_run
/// use sfmtool_core::workspace::{clean_workspace, CleanOutcome, CleanWorkspaceOptions};
/// use sfmtool_core::Progress;
///
/// let options = CleanWorkspaceOptions { dry_run: true };
/// let report = clean_workspace("my_workspace".as_ref(), &options, &Progress::none())?;
/// for file in &report.files {
///     if let CleanOutcome::Deleted(why) = &file.outcome {
///         println!("{}: {why}", file.path.display());
///     }
/// }
/// # Ok::<(), sfmtool_core::workspace::CleanWorkspaceError>(())
/// ```
///
/// # Errors
///
/// [`CleanWorkspaceError`], each named there. A file that cannot be read or
/// deleted is no error: it is in the report.
pub fn clean_workspace(
    path: &Path,
    options: &CleanWorkspaceOptions,
    progress: &Progress<'_>,
) -> Result<CleanWorkspaceReport, CleanWorkspaceError> {
    let root = find_root(path).ok_or_else(|| CleanWorkspaceError::NoWorkspace {
        path: path.to_path_buf(),
    })?;
    check_workspace_file(&root)?;
    let found = {
        let phase = progress.phase("find files");
        walk(&root, &phase)?
    };
    for dir in &found.nested_workspaces {
        check_workspace_file(dir)?;
    }

    let mut report = CleanWorkspaceReport {
        workspaces: std::iter::once(root.clone())
            .chain(found.nested_workspaces)
            .collect(),
        workspace_dir: root,
        dry_run: options.dry_run,
        files: Vec::new(),
        refused: Vec::new(),
        failed: Vec::new(),
        links: found.linked_directories,
    };
    let mut workspaces: Vec<Workspace> = report
        .workspaces
        .iter()
        .map(|dir| Workspace::new(dir))
        .collect();
    for workspace in &mut workspaces {
        for kind in [CacheFileKind::SiftIndex, CacheFileKind::ClusterPatches] {
            workspace.list_entries(kind, &mut report);
        }
    }
    if workspaces.iter().any(|w| !w.entries.is_empty()) {
        find_keys(&found.sfmr, &mut workspaces, &mut report, progress)?;
        let phase = progress.phase("delete unused files");
        delete_unused(&workspaces, &mut report, &phase)?;
    }

    let pruned = {
        let phase = progress.phase("prune mipmaps");
        let roots: Vec<&Path> = report.workspaces.iter().map(PathBuf::as_path).collect();
        let options = PruneMipmapsOptions {
            dry_run: options.dry_run,
            ..PruneMipmapsOptions::default()
        };
        prune_mipmaps(&roots, &options, &phase)?
    };
    let mip_level = |path, outcome| CleanedFile {
        path,
        kind: CacheFileKind::MipLevel,
        outcome,
    };
    let orphans = pruned.orphans.into_iter();
    (report.files).extend(orphans.map(|(path, why)| mip_level(path, CleanOutcome::Deleted(why))));
    let kept = pruned.kept.into_iter();
    (report.files).extend(kept.map(|path| mip_level(path, CleanOutcome::Kept)));
    let failed = pruned.failed.into_iter();
    (report.failed).extend(failed.map(|(path, reason)| FileProblem { path, reason }));
    report.links.extend(pruned.links);

    (report.files).sort_by(|a, b| (a.kind, &a.path).cmp(&(b.kind, &b.path)));
    report.refused.sort_by(|a, b| a.path.cmp(&b.path));
    report.failed.sort_by(|a, b| a.path.cmp(&b.path));
    report.links.sort();
    // A cache directory that is a link is met by the walk and by the look into it.
    report.links.dedup();
    Ok(report)
}

/// Refuse the workspace at `dir` when its file is not of [`WORKSPACE_VERSION`].
fn check_workspace_file(dir: &Path) -> Result<(), CleanWorkspaceError> {
    let path = dir.join(WORKSPACE_FILE_NAME);
    match read_workspace_version(&path) {
        Ok(1) => Err(CleanWorkspaceError::Version1Workspace { path }),
        Ok(v) if v == u64::from(WORKSPACE_VERSION) => Ok(()),
        Ok(v) => Err(CleanWorkspaceError::WorkspaceFile {
            path,
            problem: format!(
                "is version {v}, and this build cleans a version {WORKSPACE_VERSION} workspace"
            ),
        }),
        Err(problem) => Err(CleanWorkspaceError::WorkspaceFile { path, problem }),
    }
}

/// What the name of a file in one of the two directories says it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Named {
    /// `<key>.kdf` or `<key>.matches`, by the directory.
    Entry,
    /// A temporary file of a build: `<entry>.tmp<digits>`, which
    /// [`write_atomically`](sfmtool_archive_io::write_atomically) writes an entry
    /// through, or `.CACHEDIR.TAG.<process id>-<count>.tmp`.
    Temporary,
}

impl Named {
    /// `None` for a name that is neither, whose file is not touched.
    fn of(name: &str, kind: CacheFileKind) -> Option<Self> {
        if let Some(stamp) =
            (name.strip_prefix(".CACHEDIR.TAG.")).and_then(|rest| rest.strip_suffix(".tmp"))
        {
            let number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
            let (process, count) = stamp.split_once('-')?;
            return (number(process) && number(count)).then_some(Self::Temporary);
        }
        let hex = |s: &str| s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        let (key, rest) = name.split_once('.')?;
        if key.len() != 32 || !hex(key) {
            return None;
        }
        let extension = match kind {
            CacheFileKind::SiftIndex => "kdf",
            CacheFileKind::ClusterPatches => "matches",
            CacheFileKind::MipLevel => return None,
        };
        let rest = rest.strip_prefix(extension)?;
        if rest.is_empty() {
            return Some(Self::Entry);
        }
        // The process id, a counter and the nanoseconds, eight digits or more each.
        let stamp = rest.strip_prefix(".tmp")?;
        (stamp.len() >= 24 && hex(stamp)).then_some(Self::Temporary)
    }
}

/// A file of one of the two directories that the run judges.
struct Entry {
    path: PathBuf,
    kind: CacheFileKind,
    named: Named,
}

/// One workspace of the tree.
struct Workspace {
    dir: PathBuf,
    /// The entries and temporary files of its two directories.
    entries: Vec<Entry>,
    /// The paths of the entries in use.
    used: HashSet<PathBuf>,
    /// Whether nothing is deleted from its two directories, since a file that
    /// could not be read may use any entry.
    keep_all: bool,
    /// The same for its cluster patches alone.
    keep_cluster_patches: bool,
}

impl Workspace {
    fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            entries: Vec::new(),
            used: HashSet::new(),
            keep_all: false,
            keep_cluster_patches: false,
        }
    }

    fn cache_dir(&self, kind: CacheFileKind) -> PathBuf {
        self.dir.join(match kind {
            CacheFileKind::SiftIndex => SIFT_INDEX_DIR_NAME,
            CacheFileKind::ClusterPatches => CLUSTER_PATCHES_DIR_NAME,
            CacheFileKind::MipLevel => crate::camera::mipmap::MIPMAP_DIR_NAME,
        })
    }

    /// Add the files of the directory of `kind` that a run judges. It enters
    /// neither a link nor a directory in it.
    fn list_entries(&mut self, kind: CacheFileKind, report: &mut CleanWorkspaceReport) {
        let dir = self.cache_dir(kind);
        match real_dir(&dir) {
            Ok(true) => {}
            Ok(false) => return,
            Err(Linked) => return report.links.push(dir),
        }
        let listed: std::io::Result<Vec<_>> = std::fs::read_dir(&dir).and_then(|entries| {
            entries
                .map(|entry| entry.and_then(|e| Ok((e.path(), e.file_type()?))))
                .collect()
        });
        let listed = match listed {
            Ok(listed) => listed,
            Err(e) => {
                let reason = format!("it could not be listed: {e}");
                return report.failed.push(FileProblem { path: dir, reason });
            }
        };
        for (path, file_type) in listed {
            if file_type.is_symlink() {
                report.links.push(path);
            } else if file_type.is_file() {
                let name = path.file_name().and_then(OsStr::to_str);
                if let Some(named) = name.and_then(|name| Named::of(name, kind)) {
                    self.entries.push(Entry { path, kind, named });
                }
            }
        }
    }
}

/// What a `.sfmr` file says of the features it was made with.
struct Images {
    /// Which workspace of the tree the file is of.
    workspace: usize,
    feature_prefix_dir: String,
    names: Vec<String>,
}

/// What is at the path of a `.sift` file.
enum SiftFile {
    Missing,
    /// The file's content hash.
    Read(u128),
    /// The reader refuses the file.
    Refused(String),
    /// The file system will not give it up.
    Unreadable(std::io::Error),
}

/// Mark the entries of `workspaces` that have the key of one of the `.sfmr`
/// files `sfmr`, and what is kept because a file cannot be read.
fn find_keys(
    sfmr: &[PathBuf],
    workspaces: &mut [Workspace],
    report: &mut CleanWorkspaceReport,
    progress: &Progress<'_>,
) -> Result<(), Cancelled> {
    let read = {
        let phase = progress.phase("read reconstructions");
        each(sfmr, "file", &phase, |path| {
            let (metadata, names) = sfmtool_sfmr_format::read_sfmr_image_names(path)?;
            let workspace = sfmtool_sfmr_format::resolve_workspace_dir(path, &metadata)?;
            Ok((metadata, names, workspace))
        })?
    };
    // A `.sfmr` file spells its workspace as it was resolved, and the walk as it
    // was found, so they are compared as the directories they are on disk.
    let identity = |dir: &Path| std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let of_dir: HashMap<PathBuf, usize> = workspaces
        .iter()
        .enumerate()
        .map(|(i, workspace)| (identity(&workspace.dir), i))
        .collect();
    let mut reconstructions = Vec::new();
    for (path, read) in sfmr.iter().zip(read) {
        let read: Result<_, SfmrError> = read;
        match read {
            Ok((metadata, names, dir)) => {
                // One that records a workspace outside the tree uses no entry in it.
                let workspace = of_dir.get(&identity(&dir)).copied();
                if let Some(workspace) = workspace.filter(|w| !workspaces[*w].entries.is_empty()) {
                    reconstructions.push(Images {
                        workspace,
                        feature_prefix_dir: metadata.workspace.contents.feature_prefix_dir,
                        names,
                    });
                }
            }
            Err(e) if is_file_system_error(&e) => {
                // The report names the file, so the reason does not repeat it.
                let e = match e {
                    SfmrError::IoPath { source, .. } => SfmrError::Io(source),
                    e => e,
                };
                // Which workspace it records is not known, so none is cleaned.
                workspaces.iter_mut().for_each(|w| w.keep_all = true);
                report.failed.push(FileProblem {
                    path: path.clone(),
                    reason: format!(
                        "it cannot be read, so every SIFT index and cluster-patches file in \
                         the tree is kept: {e}"
                    ),
                });
            }
            Err(e) => report.refused.push(FileProblem {
                path: path.clone(),
                reason: e.to_string(),
            }),
        }
    }

    // Many reconstructions share their images, so each `.sift` file is read once.
    let sift_of = |images: &Images, name: &str| {
        let dir = &workspaces[images.workspace].dir;
        sift_path(dir, &images.feature_prefix_dir, name)
    };
    let paths: BTreeSet<(usize, PathBuf)> = reconstructions
        .iter()
        .flat_map(|images| {
            let names = images.names.iter();
            names.map(|name| (images.workspace, sift_of(images, name)))
        })
        .collect();
    let paths: Vec<(usize, PathBuf)> = paths.into_iter().collect();
    let read = {
        let phase = progress.phase("read .sift files");
        each(&paths, "file", &phase, |(_, path)| read_sift_file(path))?
    };
    let mut hashes: HashMap<&Path, Result<u128, ()>> = HashMap::new();
    let mut unreadable = Vec::new();
    for ((workspace, path), read) in paths.iter().zip(read) {
        let path_buf = path.clone();
        match read {
            SiftFile::Missing => {}
            SiftFile::Read(hash) => {
                hashes.insert(path, Ok(hash));
            }
            SiftFile::Refused(reason) => {
                hashes.insert(path, Err(()));
                report.refused.push(FileProblem {
                    path: path_buf,
                    reason,
                });
            }
            SiftFile::Unreadable(e) => {
                hashes.insert(path, Err(()));
                unreadable.push(*workspace);
                report.failed.push(FileProblem {
                    path: path_buf,
                    reason: format!(
                        "it cannot be read, so every SIFT index and cluster-patches file of \
                         its workspace is kept: {e}"
                    ),
                });
            }
        }
    }

    let mut keys: HashSet<(usize, SiftIndexKey)> = HashSet::new();
    for images in &reconstructions {
        progress.check_cancel()?;
        // The images that have a `.sift` file, as `SiftIndexKey::of` takes them,
        // or an error where one of the files gives no hash: the images have no key.
        let with_sift: Result<Vec<(&str, u128)>, ()> = images
            .names
            .iter()
            .filter_map(|name| {
                let hash = hashes.get(sift_of(images, name).as_path())?;
                Some(hash.map(|hash| (name.as_str(), hash)))
            })
            .collect();
        if let Some(with_sift) = with_sift.ok().filter(|images| !images.is_empty()) {
            let prefix = &images.feature_prefix_dir;
            let key = SiftIndexKey::of_images(prefix, with_sift, KDF_FORMAT_VERSION);
            keys.insert((images.workspace, key));
        }
    }
    for workspace in unreadable {
        workspaces[workspace].keep_all = true;
    }
    for (i, workspace) in workspaces.iter_mut().enumerate() {
        let indexes: Vec<SiftIndexKey> = (keys.iter())
            .filter_map(|(of, key)| (*of == i).then_some(*key))
            .collect();
        (workspace.used).extend(indexes.iter().map(|key| key.index_path(&workspace.dir)));
        let of_patches = |entry: &Entry| entry.kind == CacheFileKind::ClusterPatches;
        if !workspace.entries.iter().any(of_patches) {
            continue;
        }
        match read_mipmap_options(&workspace.dir) {
            Ok(options) => {
                workspace.used.extend(indexes.iter().map(|key| {
                    ClusterPatchesKey::of(*key, Some(&options)).file_path(&workspace.dir)
                }))
            }
            Err(e) => {
                workspace.keep_cluster_patches = true;
                report.failed.push(FileProblem {
                    path: workspace.dir.join(WORKSPACE_FILE_NAME),
                    reason: format!("every cluster-patches file of its workspace is kept: {e}"),
                });
            }
        }
    }
    Ok(())
}

/// What is at `path`, where an image's `.sift` file would be. A path that the
/// file system will not look at is not the same as one with no file.
fn read_sift_file(path: &Path) -> SiftFile {
    match std::fs::metadata(path) {
        Ok(metadata) if metadata.is_file() => {}
        Ok(_) => return SiftFile::Missing,
        Err(e) => {
            return match e.kind() {
                ErrorKind::NotFound | ErrorKind::NotADirectory | ErrorKind::InvalidFilename => {
                    SiftFile::Missing
                }
                _ => SiftFile::Unreadable(e),
            }
        }
    }
    // The report names the file, so the reason does not repeat it.
    let error = match read_sift_content_hash(path) {
        Ok(hash) => return SiftFile::Read(hash),
        Err(SiftError::InFile { source, .. }) => *source,
        Err(e) => e,
    };
    match error {
        SiftError::Io(e) | SiftError::IoPath { source: e, .. } if is_file_system_error(&e) => {
            SiftFile::Unreadable(e)
        }
        e if is_file_system_error(&e) => SiftFile::Unreadable(std::io::Error::other(e.to_string())),
        e => SiftFile::Refused(e.to_string()),
    }
}

/// `read` of each of `items`, in parallel and in their order. `progress` counts
/// them and stops the rest.
fn each<T: Sync, R: Send>(
    items: &[T],
    unit: &'static str,
    progress: &Progress<'_>,
    read: impl Fn(&T) -> R + Sync,
) -> Result<Vec<R>, Cancelled> {
    let done = Mutex::new(0u64);
    items
        .par_iter()
        .map(|item| {
            progress.check_cancel()?;
            let result = read(item);
            let mut done = done.lock().unwrap_or_else(PoisonError::into_inner);
            *done += 1;
            progress.count(*done, Some(items.len() as u64), unit);
            Ok(result)
        })
        .collect()
}

/// Delete the entries that are not in use and the temporary files that a killed
/// build left, or in a dry run only report them.
fn delete_unused(
    workspaces: &[Workspace],
    report: &mut CleanWorkspaceReport,
    progress: &Progress<'_>,
) -> Result<(), Cancelled> {
    let total = workspaces.iter().map(|w| w.entries.len() as u64).sum();
    let mut done = 0;
    for workspace in workspaces {
        for Entry { path, kind, named } in &workspace.entries {
            progress.check_cancel()?;
            let keep = workspace.keep_all
                || (workspace.keep_cluster_patches && *kind == CacheFileKind::ClusterPatches);
            let unused = match named {
                _ if keep => None,
                Named::Temporary => left_temporary(path),
                Named::Entry => (!workspace.used.contains(path))
                    .then(|| "no .sfmr file in the tree uses it".to_string()),
            };
            let deleted = match &unused {
                Some(_) if !report.dry_run => delete_cache_file(&workspace.cache_dir(*kind), path),
                _ => Ok(()),
            };
            match deleted {
                Ok(()) => report.files.push(CleanedFile {
                    path: path.clone(),
                    kind: *kind,
                    outcome: unused.map_or(CleanOutcome::Kept, CleanOutcome::Deleted),
                }),
                Err(e) => report.failed.push(FileProblem {
                    path: path.clone(),
                    reason: format!("it could not be deleted: {e}"),
                }),
            }
            done += 1;
            progress.count(done, Some(total), "file");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
