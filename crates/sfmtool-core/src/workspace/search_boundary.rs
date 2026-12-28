// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which files a search for photographs leaves out because of the directory
//! they are in: those of a workspace nested below the directory it searches,
//! and those of a directory marked with [`NOT_PHOTOGRAPHS_MARKER`], which a
//! command that fills a directory with pictures puts in it.
//!
//! Such a directory is a [`SearchBoundary`]. [`search_boundary_of`] is the rule
//! for a directory, and [`search_boundary_of_match`] the rule for a file that
//! an image pattern matches, where the directory searched is the one the
//! pattern names before its first wildcard. See
//! `specs/workspace/workspace.md` § "Directories a search leaves out".

use std::fmt;
use std::path::{Component, Path, PathBuf};

use sfmtool_archive_io::WORKSPACE_MARKER;
use sfmtool_camrig_format::pattern_named_directories;

/// The file that marks a directory whose images are not photographs. Only its
/// presence counts, not what it holds.
pub const NOT_PHOTOGRAPHS_MARKER: &str = ".sfm-not-photographs";

/// Why a search does not take the files of a directory below the one it
/// searches. `Display` gives the words a message puts after the directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchBoundaryKind {
    /// The directory holds [`NOT_PHOTOGRAPHS_MARKER`].
    NotPhotographs,
    /// The directory is the root of another workspace, which its files belong
    /// to.
    NestedWorkspace,
}

impl fmt::Display for SearchBoundaryKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotPhotographs => write!(f, "marked {NOT_PHOTOGRAPHS_MARKER}"),
            Self::NestedWorkspace => f.write_str("a nested workspace"),
        }
    }
}

/// A directory that a search leaves out with everything below it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchBoundary {
    /// The directory.
    pub directory: PathBuf,
    /// Why it is left out.
    pub kind: SearchBoundaryKind,
}

/// The boundary that keeps a search of the directory `searched` from taking the
/// files of the directory `dir`: the nearest directory at or above `dir` and
/// strictly below `searched` that is marked or a workspace root, or `None` when
/// there is none. A directory that is both counts as marked.
///
/// `searched` itself may be either, since a search takes the files of the
/// directory it is given.
///
/// `dir` is a path the search made by adding names to `searched`, so the two
/// are compared as written, apart from `.` components, with no link resolved;
/// a `dir` that does not start with `searched` gives `None`. The result is
/// spelled as an ancestor of `dir`. Each call reads the filesystem for each
/// directory between the two, so a caller asks once per directory, not once
/// per file.
///
/// # Example
///
/// ```
/// use sfmtool_core::workspace::{search_boundary_of, SearchBoundaryKind};
/// let dir = tempfile::tempdir()?;
/// let viz = dir.path().join("viz");
/// std::fs::create_dir_all(viz.join("walk1"))?;
/// std::fs::write(viz.join(".sfm-not-photographs"), "")?;
/// let boundary = search_boundary_of(&viz.join("walk1"), dir.path()).unwrap();
/// assert_eq!(boundary.directory, viz);
/// assert_eq!(boundary.kind, SearchBoundaryKind::NotPhotographs);
/// // A marked directory that is searched itself is no boundary.
/// assert_eq!(search_boundary_of(&viz.join("walk1"), &viz), None);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn search_boundary_of(dir: &Path, searched: &Path) -> Option<SearchBoundary> {
    let plain = |path: &Path| -> PathBuf {
        path.components()
            .filter(|c| !matches!(c, Component::CurDir))
            .collect()
    };
    let below = plain(dir);
    let depth = below
        .strip_prefix(plain(searched))
        .ok()?
        .components()
        .count();
    dir.ancestors().take(depth).find_map(|directory| {
        let kind = if directory.join(NOT_PHOTOGRAPHS_MARKER).exists() {
            SearchBoundaryKind::NotPhotographs
        } else if directory.join(WORKSPACE_MARKER).exists() {
            SearchBoundaryKind::NestedWorkspace
        } else {
            return None;
        };
        Some(SearchBoundary {
            directory: directory.to_path_buf(),
            kind,
        })
    })
}

/// The boundary that keeps the image pattern `pattern`, resolved in the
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
/// use sfmtool_core::workspace::search_boundary_of_match;
/// let dir = tempfile::tempdir()?;
/// let ws = dir.path().join("ws");
/// std::fs::create_dir_all(ws.join("images"))?;
/// std::fs::write(ws.join(".sfm-workspace.json"), "{}")?;
/// let boundary = |pattern| search_boundary_of_match(dir.path(), pattern, "ws/images/a.jpg");
/// assert_eq!(boundary("**/*.jpg").unwrap().directory, ws);
/// assert_eq!(boundary("ws/images/*.jpg"), None);
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn search_boundary_of_match(
    root: &Path,
    pattern: &str,
    relative_path: &str,
) -> Option<SearchBoundary> {
    // `rsplit_once` leaves out the file's own name.
    let (directory, _) = relative_path.rsplit_once('/')?;
    let named = pattern_named_directories(pattern);
    let mut searched = root.to_path_buf();
    searched.extend(directory.split('/').take(named));
    search_boundary_of(&root.join(directory), &searched)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sfmtool_archive_io::find_workspace_for_path;

    /// The nearest boundary strictly below the searched directory, whatever is
    /// at or above that directory; for a workspace, the one the upward search
    /// gives.
    #[test]
    fn a_boundary_is_strictly_below_the_searched_directory() {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().join("ws");
        let inner = ws.join("images").join("inner");
        let marked = inner.join("a").join("marked");
        std::fs::create_dir_all(marked.join("b")).unwrap();
        for root in [&ws, &inner, &marked] {
            std::fs::write(root.join(WORKSPACE_MARKER), "{}").unwrap();
        }
        // Marked and a workspace root counts as marked.
        std::fs::write(marked.join(NOT_PHOTOGRAPHS_MARKER), "").unwrap();

        for searched in [dir.path(), &ws, &ws.join("images")] {
            for (path, directory, kind) in [
                (&inner, &inner, SearchBoundaryKind::NestedWorkspace),
                (
                    &inner.join("a"),
                    &inner,
                    SearchBoundaryKind::NestedWorkspace,
                ),
                (
                    &marked.join("b"),
                    &marked,
                    SearchBoundaryKind::NotPhotographs,
                ),
            ] {
                let directory = directory.clone();
                assert_eq!(find_workspace_for_path(path).as_ref(), Some(&directory));
                let expected = SearchBoundary { directory, kind };
                assert_eq!(search_boundary_of(path, searched), Some(expected));
            }
        }
        assert_eq!(search_boundary_of(&ws.join("images"), &ws), None);
        // The searched directory's own marker does not count, nor one above it.
        assert_eq!(search_boundary_of(&ws, &ws), None);
        assert_eq!(search_boundary_of(&inner.join("a"), &inner), None);
        assert_eq!(search_boundary_of(&marked.join("b"), &marked), None);
        assert_eq!(
            search_boundary_of(&marked.join("b"), &marked.join("b")),
            None
        );
        // A `.` in either path is no difference; an unrelated directory is.
        let dotted = ws.join(".").join("images").join("inner");
        let found = search_boundary_of(&dotted, &ws.join(".")).unwrap();
        assert_eq!(found.directory, inner);
        assert_eq!(search_boundary_of(&inner, &dir.path().join("other")), None);
        assert_eq!(search_boundary_of(Path::new("x"), Path::new(".")), None);
    }
}
