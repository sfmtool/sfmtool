// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The tree of a workspace: the workspace found from a path and every
//! workspace nested in it. [`upgrade_workspace`](super::upgrade_workspace) and
//! [`clean_workspace`](super::clean_workspace) work on one, and find its root
//! and its files here.

use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};

use super::{find_workspace_for_path, WORKSPACE_FILE_NAME};
use crate::bench::{CLUSTER_PATCHES_DIR_NAME, SIFT_INDEX_DIR_NAME};
use crate::progress::{Cancelled, Progress};

/// Why [`walk`] stopped.
#[derive(Debug)]
pub(super) enum WalkError {
    /// A directory of the tree could not be listed, so a file in it could be
    /// missed.
    ListFolder { folder: PathBuf, problem: String },
    /// The caller asked the walk to stop.
    Cancelled,
}

impl From<Cancelled> for WalkError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// `path` with its components joined again, so two spellings of one path
/// (`a/b` and `a\b` on Windows, a trailing separator) compare equal.
fn normalized(path: &Path) -> PathBuf {
    path.components().collect()
}

/// `path` with each `..` taking off the name before it, without touching
/// the file system.
fn lexically_resolved(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// The root of the tree that `path` is in, or `None` where no workspace is at
/// or above it.
pub(super) fn find_root(path: &Path) -> Option<PathBuf> {
    // The workspace is spelled with each `..` resolved, so the paths the
    // report gives read plainly. Where a `..` follows a symbolic link, the
    // path can name a different directory on disk than it does with each `..`
    // resolved by name; the workspace is then spelled by its real path, so
    // the run works on the workspace that was found.
    let identity = |dir: &Path| std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    find_workspace_for_path(path).map(|found| {
        let resolved = normalized(&lexically_resolved(&found));
        if identity(&resolved) == identity(&found) {
            resolved
        } else {
            identity(&found)
        }
    })
}

/// The `version` of the workspace file at `path`, or what is wrong with the
/// file, in words that follow its name.
pub(super) fn read_workspace_version(path: &Path) -> Result<u64, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let config: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("is not valid JSON: {e}"))?;
    config
        .get("version")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| "has no integer 'version'".into())
}

/// Whether an error from reading a file is the file system's (the file could
/// not be opened, read or was locked) rather than the reader refusing what
/// the file holds. An I/O error of kind `InvalidData` or `UnexpectedEof` is
/// the content's: the decompressor and a truncated archive report through
/// `std::io::Error` too.
pub(super) fn is_file_system_error(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(e) = current {
        if let Some(io) = e.downcast_ref::<std::io::Error>() {
            return !matches!(
                io.kind(),
                std::io::ErrorKind::InvalidData | std::io::ErrorKind::UnexpectedEof
            );
        }
        current = e.source();
    }
    false
}

/// The files and folders the walk found, before any is read, each list sorted.
#[derive(Default)]
pub(super) struct Walk {
    pub(super) sfmr: Vec<PathBuf>,
    pub(super) matches: Vec<PathBuf>,
    pub(super) camrig: Vec<PathBuf>,
    pub(super) kdf: Vec<PathBuf>,
    pub(super) nested_workspaces: Vec<PathBuf>,
    pub(super) linked_directories: Vec<PathBuf>,
}

/// Walk the tree at `root` for its `.sfmr`, `.matches`, `.camrig` and `.kdf`
/// files, nested workspaces included, which it lists. It does not enter a
/// symbolic link or junction to a directory, whose target may be outside the
/// tree, or lead back into it; it lists each. It does not enter a directory of
/// SIFT indexes or of cluster patches either: the name of a file there holds
/// the format version it was written in, so one the upgrade rewrote under its
/// name would not be found.
pub(super) fn walk(root: &Path, progress: &Progress<'_>) -> Result<Walk, WalkError> {
    let mut found = Walk::default();
    let mut stack = vec![root.to_path_buf()];
    let mut listed = 0u64;
    while let Some(dir) = stack.pop() {
        progress.check_cancel()?;
        let list_error = |e: std::io::Error| WalkError::ListFolder {
            folder: dir.clone(),
            problem: e.to_string(),
        };
        let mut entries = Vec::new();
        for entry in std::fs::read_dir(&dir).map_err(list_error)? {
            let entry = entry.map_err(list_error)?;
            // The entry's own type, not its target's: a symbolic link, or on
            // Windows a junction, is reported as a link.
            let file_type = entry.file_type().map_err(list_error)?;
            entries.push((entry.path(), file_type));
        }
        for (path, file_type) in entries {
            if file_type.is_symlink() {
                if path.is_dir() {
                    found.linked_directories.push(path);
                }
                continue;
            }
            if file_type.is_dir() {
                if [SIFT_INDEX_DIR_NAME, CLUSTER_PATCHES_DIR_NAME]
                    .iter()
                    .any(|cache| path.file_name() == Some(OsStr::new(cache)))
                {
                    continue;
                }
                if path.join(WORKSPACE_FILE_NAME).is_file() {
                    found.nested_workspaces.push(path.clone());
                }
                stack.push(path);
                continue;
            }
            match path.extension().and_then(|e| e.to_str()) {
                Some("sfmr") => found.sfmr.push(path),
                Some("matches") => found.matches.push(path),
                Some("camrig") => found.camrig.push(path),
                Some("kdf") => found.kdf.push(path),
                _ => {}
            }
        }
        listed += 1;
        progress.count(listed, None, "folder");
    }
    for list in [
        &mut found.sfmr,
        &mut found.matches,
        &mut found.camrig,
        &mut found.kdf,
        &mut found.nested_workspaces,
        &mut found.linked_directories,
    ] {
        list.sort();
    }
    Ok(found)
}
