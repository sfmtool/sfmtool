// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Phases 1 and 2 of the workspace upgrade: find the workspaces and files of
//! a tree, and decide what the run does to each file.
//!
//! Nothing here writes. A dry run is these two phases and the report they
//! give; a run goes on from the [`Plan`] to the rewrite in the parent module.

use std::path::{Path, PathBuf};

use rayon::prelude::*;

use super::{UpgradeFileKind, UpgradeOutcome, UpgradeWorkspaceError, WORKSPACE_FILE_NAME};
use crate::progress::Progress;
use crate::workspace::tree::{is_file_system_error, read_workspace_version, walk};
use crate::workspace::WORKSPACE_VERSION;

/// What a run does to one `.sfmr`, `.matches`, `.camrig` or `.kdf` file.
#[derive(Debug, Clone)]
pub(super) enum Action {
    /// Read it and write it back as the current version, at its own path.
    Rewrite,
    /// Leave it as it is, with this outcome.
    Leave(UpgradeOutcome),
}

/// One file the walk found, and what the run does to it.
#[derive(Debug, Clone)]
pub(super) struct FilePlan {
    pub(super) path: PathBuf,
    pub(super) kind: UpgradeFileKind,
    pub(super) action: Action,
}

/// What phases 1 and 2 found.
#[derive(Debug)]
pub(super) struct Plan {
    /// The workspaces of the tree, the root first, then the nested ones
    /// sorted by path.
    pub(super) workspaces: Vec<PathBuf>,
    /// Every `.sfmr`, then `.matches`, then `.camrig`, then `.kdf` file, each
    /// kind sorted by path.
    pub(super) files: Vec<FilePlan>,
    pub(super) linked_directories: Vec<PathBuf>,
}

/// The outcome of a file whose read failed with `error`: a file the file
/// system will not give up fails; one whose content the current reader
/// refuses is left as it is.
///
/// The report gives each file's path beside its reason and groups the files
/// that share one, so a reader's error that adds the path to another error is
/// given as that other error, its source.
pub(super) fn read_failure<E: std::error::Error + 'static>(error: E) -> UpgradeOutcome {
    let reason = error
        .source()
        .map_or_else(|| error.to_string(), ToString::to_string);
    if is_file_system_error(&error) {
        UpgradeOutcome::Failed(format!("it cannot be read: {reason}"))
    } else {
        UpgradeOutcome::NotConverted(format!(
            "the current reader refuses it, so it is left as it is: {reason}"
        ))
    }
}

/// The outcome of a `.sfmr` file the run's save refuses with `error`.
pub(super) fn write_failure(error: &sfmtool_sfmr_format::SfmrError) -> UpgradeOutcome {
    UpgradeOutcome::Failed(format!("it could not be written: {error}"))
}

/// Refuse a workspace file this build does not upgrade: one that cannot be
/// read or parsed, a version 1 file, which only sfmtool 0.4.1 and earlier
/// upgrade, and any version other than [`WORKSPACE_VERSION`].
pub(super) fn check_workspace_file(path: &Path) -> Result<(), UpgradeWorkspaceError> {
    let invalid = |problem: String| UpgradeWorkspaceError::WorkspaceFile {
        path: path.to_path_buf(),
        problem,
    };
    match read_workspace_version(path).map_err(invalid)? {
        1 => Err(UpgradeWorkspaceError::Version1Workspace {
            path: path.to_path_buf(),
        }),
        v if v == u64::from(WORKSPACE_VERSION) => Ok(()),
        v => Err(invalid(format!(
            "is version {v}, and this build upgrades the files of a version \
             {WORKSPACE_VERSION} workspace"
        ))),
    }
}

/// What the run does to the `.sfmr` file at `path`: rewrite it when it is
/// below the current version and loads as the run will load it.
///
/// The image names are read with the metadata, so a file at the current
/// version whose names the reader refuses is reported as refused, not as
/// current.
///
/// A version 16 `sift_files` file without `tracks/keypoints_xy` whose `.sift`
/// files the load could not fill the column from fails here, with the reason
/// the run's save gives, so a dry run reports what a run does.
fn plan_sfmr(path: &Path) -> Action {
    match sfmtool_sfmr_format::read_sfmr_image_names(path) {
        Err(e) => Action::Leave(read_failure(e)),
        Ok((metadata, _)) if metadata.version >= sfmtool_sfmr_format::SFMR_FORMAT_VERSION => {
            Action::Leave(UpgradeOutcome::AlreadyCurrent)
        }
        Ok(_) => match crate::SfmrReconstruction::load(path, &Progress::none()) {
            Ok(recon) if recon.keypoints_xy().is_some() => Action::Rewrite,
            Ok(recon) => match recon.keypoints_for_save(&Progress::none()) {
                Ok(_) => Action::Rewrite,
                Err(e) => Action::Leave(write_failure(&e)),
            },
            Err(e) => Action::Leave(read_failure(e)),
        },
    }
}

/// What the run does to the `.matches` file at `path`: rewrite it when it is
/// below the current version and the reader reads it whole. The image names
/// are read with the metadata, as [`plan_sfmr`] reads them.
fn plan_matches(path: &Path) -> Action {
    match sfmtool_matches_format::read_matches_image_names(path) {
        Err(e) => Action::Leave(read_failure(e)),
        Ok((metadata, _)) if metadata.version >= sfmtool_matches_format::MATCHES_FORMAT_VERSION => {
            Action::Leave(UpgradeOutcome::AlreadyCurrent)
        }
        Ok(_) => match sfmtool_matches_format::read_matches(path) {
            Ok(_) => Action::Rewrite,
            Err(e) => Action::Leave(read_failure(e)),
        },
    }
}

/// What the run does to the `.camrig` file at `path`: rewrite it when it is
/// below the current version. The file is small, so it is read whole at every
/// version, and one the reader refuses is never reported as current.
fn plan_camrig(path: &Path) -> Action {
    match sfmtool_camrig_format::read_camrig(path) {
        Err(e) => Action::Leave(read_failure(e)),
        Ok(rig) if rig.metadata.version >= sfmtool_camrig_format::CAMRIG_FORMAT_VERSION => {
            Action::Leave(UpgradeOutcome::AlreadyCurrent)
        }
        Ok(_) => Action::Rewrite,
    }
}

/// What the run does to the `.kdf` index at `path`: rewrite it when it is
/// below the current version. Reading its version checks the file as an open
/// does, which is what the rewrite reads.
fn plan_kdf(path: &Path) -> Action {
    match sfmtool_kdf_format::read_kdf_version(path) {
        Err(e) => Action::Leave(read_failure(e)),
        Ok(version) if version >= sfmtool_kdf_format::KDF_FORMAT_VERSION => {
            Action::Leave(UpgradeOutcome::AlreadyCurrent)
        }
        Ok(_) => Action::Rewrite,
    }
}

/// Phases 1 and 2 for the tree at `root`, whose own workspace file the caller
/// has checked: walk it, refuse a nested workspace file this build does not
/// upgrade, and read each file to decide what the run does to it. A file
/// below the current version is read whole, as the run will read it, so a
/// dry run tells a file the current reader refuses from one it rewrites.
pub(super) fn plan(root: &Path, progress: &Progress<'_>) -> Result<Plan, UpgradeWorkspaceError> {
    let found = {
        let phase = progress.phase("find files");
        walk(root, &phase)?
    };
    for dir in &found.nested_workspaces {
        check_workspace_file(&dir.join(WORKSPACE_FILE_NAME))?;
    }

    let phase = progress.phase("plan");
    let candidates: Vec<(UpgradeFileKind, &PathBuf)> = found
        .sfmr
        .iter()
        .map(|p| (UpgradeFileKind::Sfmr, p))
        .chain(found.matches.iter().map(|p| (UpgradeFileKind::Matches, p)))
        .chain(found.camrig.iter().map(|p| (UpgradeFileKind::Camrig, p)))
        .chain(found.kdf.iter().map(|p| (UpgradeFileKind::Kdf, p)))
        .collect();
    let files: Vec<FilePlan> = candidates
        .par_iter()
        .map(|(kind, path)| {
            let action = if phase.is_cancelled() {
                // Not looked at; the cancellation below stops the run.
                Action::Leave(UpgradeOutcome::AlreadyCurrent)
            } else {
                match kind {
                    UpgradeFileKind::Sfmr => plan_sfmr(path),
                    UpgradeFileKind::Matches => plan_matches(path),
                    UpgradeFileKind::Camrig => plan_camrig(path),
                    UpgradeFileKind::Kdf => plan_kdf(path),
                }
            };
            FilePlan {
                path: (*path).clone(),
                kind: *kind,
                action,
            }
        })
        .collect();
    phase.check_cancel()?;

    let mut workspaces = vec![root.to_path_buf()];
    workspaces.extend(found.nested_workspaces);
    Ok(Plan {
        workspaces,
        files,
        linked_directories: found.linked_directories,
    })
}
