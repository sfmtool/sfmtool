// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which files a search for photographs leaves to another workspace: those of
//! a workspace nested below the directory it searches.
//!
//! [`nested_workspace_of`], from `sfmtool-archive-io`, is the rule for a
//! directory, and [`nested_workspace_of_match`] the rule for a file that an
//! image pattern matches, where the directory searched is the one the pattern
//! names before its first wildcard. See `specs/workspace/workspace.md` §
//! "Nested workspaces".

use std::path::{Path, PathBuf};

pub use sfmtool_archive_io::nested_workspace_of;
use sfmtool_camrig_format::pattern_named_directories;

/// The nested workspace that keeps the image pattern `pattern`, resolved in the
/// directory `root`, from taking the file at `relative_path` below `root`,
/// which it matches; `None` when the pattern takes the file.
///
/// The directory searched is the one the pattern's leading segments without a
/// wildcard or a frame field name ([`pattern_named_directories`]). So
/// `**/*.jpg` takes no file of a workspace `ws` below `root`, since a wildcard
/// led into it, and `ws/images/*.jpg` takes them, since it names `ws`. The
/// result is spelled as an ancestor of `root` joined to `relative_path`.
///
/// Every file of one directory has the same answer, so a caller asks once per
/// directory.
///
/// # Example
///
/// ```
/// use sfmtool_core::workspace::nested_workspace_of_match;
/// let dir = tempfile::tempdir()?;
/// let ws = dir.path().join("ws");
/// std::fs::create_dir_all(ws.join("images"))?;
/// std::fs::write(ws.join(".sfm-workspace.json"), "{}")?;
/// let nested = |pattern| nested_workspace_of_match(dir.path(), pattern, "ws/images/a.jpg");
/// assert_eq!(nested("**/*.jpg"), Some(ws));
/// assert_eq!(nested("ws/images/*.jpg"), None);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn nested_workspace_of_match(
    root: &Path,
    pattern: &str,
    relative_path: &str,
) -> Option<PathBuf> {
    // `rsplit_once` leaves out the file's own name.
    let (directory, _) = relative_path.rsplit_once('/')?;
    let named = pattern_named_directories(pattern);
    let mut searched = root.to_path_buf();
    searched.extend(directory.split('/').take(named));
    nested_workspace_of(&root.join(directory), &searched)
}
