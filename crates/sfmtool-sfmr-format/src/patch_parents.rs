// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The parent of each point's patch: the rules of
//! `points3d/patch_parent_point_indexes`.
//!
//! A file holds the column exactly where it has the patch frame. Each row is
//! the index of the point whose patch is the parent of this point's patch, or
//! [`NO_PATCH_PARENT`], and the links form a forest. The reader, the writer and
//! the verifier check one column through [`validate_patch_parents`]; which files
//! hold the entry is checked with the other entries tied to the patch frame in
//! [`crate::tied_entries`], and here for a file whose version or frame says
//! otherwise. See `specs/formats/sfmr-file-format.md` § "Points3D".

use sfmtool_archive_io::entry_stem;

use crate::entries;
use crate::types::PATCH_PARENTS_FORMAT_VERSION;

/// The value of a [`crate::SfmrData::patch_parent_point_indexes`] row for a
/// patch that has no parent, and for a point that has no patch.
pub const NO_PATCH_PARENT: u32 = u32::MAX;

/// Whether a point whose patch frame row is `u` has a patch: a point without
/// one stores a zero `u`.
///
/// This is the presence of a patch, not its shape: a frame whose `u × v`
/// gives no normal is still a patch
/// ([`crate::patch_frame_is_stored`] asks the other question).
pub fn point_has_patch(u: [f32; 3]) -> bool {
    u != [0.0; 3]
}

/// Check `points3d/patch_parent_point_indexes` against the points' patch frame
/// `u`, row-major, three values per point: one row per point, each
/// [`NO_PATCH_PARENT`] or the index of a point; a point with a parent has a
/// patch, and so has its parent; and following the parents from any point
/// reaches one with no parent. Returns a message naming the first row that
/// breaks a rule.
///
/// Linear in the point count, whatever the depth of the links.
///
/// ```
/// use sfmtool_sfmr_format::{validate_patch_parents, NO_PATCH_PARENT};
///
/// // Three patches: points 1 and 2 are parts of point 0's.
/// let u = [1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.2, 0.0, 0.0];
/// assert!(validate_patch_parents(&[NO_PATCH_PARENT, 0, 0], &u).is_ok());
/// assert!(validate_patch_parents(&[1, 0, NO_PATCH_PARENT], &u).is_err());
/// ```
pub fn validate_patch_parents(parents: &[u32], u: &[f32]) -> Result<(), String> {
    let point_count = u.len() / 3;
    if parents.len() != point_count || u.len() != 3 * point_count {
        return Err(format!(
            "patch_parent_point_indexes len {} != point_count {point_count}",
            parents.len()
        ));
    }
    let has_patch = |p: usize| point_has_patch([u[3 * p], u[3 * p + 1], u[3 * p + 2]]);
    for (p, &parent) in parents.iter().enumerate() {
        if parent == NO_PATCH_PARENT {
            continue;
        }
        // Formatted only for a row that breaks a rule.
        let row = || format!("points3d/patch_parent_point_indexes row {p} = {parent}");
        if parent as usize >= point_count {
            return Err(format!(
                "{} is neither {NO_PATCH_PARENT} nor the index of one of the {point_count} \
                 points",
                row()
            ));
        }
        if !has_patch(p) {
            return Err(format!(
                "{} gives a parent to a point that has no patch",
                row()
            ));
        }
        if !has_patch(parent as usize) {
            return Err(format!("{} names a point that has no patch", row()));
        }
    }
    // Every row names a point or nothing. `walk[p]` is the walk that first
    // reached `p`, `0` for none, so each point is stepped onto once, and a
    // walk that comes back to one of its own points has found a cycle.
    let mut walk = vec![0u64; point_count];
    for start in 0..point_count {
        let this = start as u64 + 1;
        let mut p = start;
        loop {
            if walk[p] == this {
                return Err(format!(
                    "points3d/patch_parent_point_indexes makes the patch of point {p} its own \
                     ancestor"
                ));
            }
            if walk[p] != 0 {
                break;
            }
            walk[p] = this;
            match parents[p] {
                NO_PATCH_PARENT => break,
                parent => p = parent as usize,
            }
        }
    }
    Ok(())
}

/// Why an archive of `version` holding the entries `names` is refused for the
/// parents column of a version that has none, or `None`.
pub(crate) fn parents_before_their_version<'a>(
    version: u32,
    names: impl IntoIterator<Item = &'a str>,
) -> Option<String> {
    if version >= PATCH_PARENTS_FORMAT_VERSION {
        return None;
    }
    let name = entries::points3d_patch_parent_point_indexes(0);
    let stem = entry_stem(&name);
    names
        .into_iter()
        .find(|n| entry_stem(n) == stem)
        .map(|found| {
            format!(
                "version {version} .sfmr file must not carry {found} (introduced in version \
                 {PATCH_PARENTS_FORMAT_VERSION})"
            )
        })
}

/// Why a file of `version` with the patch frame is refused when it does not
/// hold the entry `missing`.
pub(crate) fn missing_parents_entry(missing: &str) -> String {
    format!(
        "the file has no {missing}, which every file of version \
         {PATCH_PARENTS_FORMAT_VERSION} or later with the patch frame carries"
    )
}
