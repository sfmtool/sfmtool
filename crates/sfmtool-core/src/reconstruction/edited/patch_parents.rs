// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The parent of each patch through the edits of an overlay.
//!
//! A point edit costs the size of the records it touches, so it does not look
//! for the children of the point it deletes: a link keeps naming the deleted
//! index, and the materialisation moves every link at once by the rule whole
//! edits use ([`nearest_landings`]). What an edit keeps for it is which point
//! took a deleted one's place.

use std::collections::HashSet;

use sfmtool_sfmr_format::NO_PATCH_PARENT;

use super::{EditError, EditedReconstruction};
use crate::reconstruction::data::{has_links, nearest_landings};

impl EditedReconstruction {
    /// The index the row of point `index`, live or deleted, names as the
    /// parent of its patch. The parent may have been deleted since.
    fn stored_patch_parent(&self, index: u32) -> u32 {
        let base = self.base.point_count() as u32;
        let (set, row) = match index.checked_sub(base) {
            None => (&self.base.point_set, index),
            Some(added) => (&self.added, added),
        };
        let parents = set.patch_parent_point_indexes.as_deref();
        let parent = parents.and_then(|p| p.get(row as usize));
        parent.copied().unwrap_or(NO_PATCH_PARENT)
    }

    /// Where a link to the deleted point `index` passes on to: the point that
    /// took its place, or its own parent.
    fn patch_link_after(&self, index: u32) -> u32 {
        let successor = self.successors.get(&index).copied();
        successor.unwrap_or_else(|| self.stored_patch_parent(index))
    }

    /// Whether the point this version added at `index` has a patch.
    fn added_point_has_patch(&self, index: u32) -> bool {
        let row = index.checked_sub(self.base.point_count() as u32);
        row.is_some_and(|row| self.added.has_patch(row as usize))
    }

    /// Set the parent of the patch of the point this version added at `index`.
    fn set_patch_parent(&mut self, index: u32, parent: u32) {
        let row = index as usize - self.base.point_count();
        if let Some(parents) = &mut self.added.patch_parent_point_indexes {
            parents[row] = parent;
        }
    }

    /// Give the patch of `new`, a point just added in the place of `old`, the
    /// parent and the children of `old`'s. Nothing where `new` has no patch:
    /// it then has no parent, and the children of `old`'s patch go on to that
    /// patch's parent.
    pub(super) fn pass_patch_parent(&mut self, old: u32, new: u32) {
        if self.added_point_has_patch(new) {
            self.set_patch_parent(new, self.stored_patch_parent(old));
            self.successors.insert(old, new);
        }
    }

    /// Delete the live points `absorbed`, each joined into `joined`, a live
    /// point this version added: the patches inside theirs are then inside
    /// `joined`'s. The parent of `joined`'s patch becomes the nearest of its
    /// ancestors that is none of them and is inside none of them.
    ///
    /// # Errors
    ///
    /// [`EditError::NoSuchPoint`] where an index names no live point, where
    /// `joined` is a point of the base, or where `absorbed` holds `joined`,
    /// and nothing is changed.
    pub(crate) fn join_points(&mut self, joined: u32, absorbed: &[u32]) -> Result<(), EditError> {
        if self.point(joined).is_none() || (joined as usize) < self.base.point_count() {
            return Err(EditError::NoSuchPoint(joined));
        }
        if let Some(&bad) = (absorbed.iter()).find(|&&p| p == joined || self.point(p).is_none()) {
            return Err(EditError::NoSuchPoint(bad));
        }
        if self.added_point_has_patch(joined) {
            let joined_in: HashSet<u32> = absorbed.iter().copied().collect();
            // An ancestor inside an absorbed patch comes before that patch on
            // the way up, so the parent is what follows the last absorbed one.
            let mut parent = self.live_patch_ancestor(self.stored_patch_parent(joined));
            let mut ancestor = parent;
            while let Some(a) = ancestor {
                let above = self.live_patch_ancestor(self.stored_patch_parent(a));
                if joined_in.contains(&a) {
                    parent = above;
                }
                ancestor = above;
            }
            self.set_patch_parent(joined, parent.unwrap_or(NO_PATCH_PARENT));
            (self.successors).extend(absorbed.iter().map(|&p| (p, joined)));
        }
        self.delete_points(absorbed)
    }

    /// The live point a link to `index` leads to, or `None` where it leads to
    /// none.
    fn live_patch_ancestor(&self, mut index: u32) -> Option<u32> {
        while index != NO_PATCH_PARENT && self.deleted_points.contains(&index) {
            index = self.patch_link_after(index);
        }
        (index != NO_PATCH_PARENT).then_some(index)
    }

    /// The patch parents of the materialised points, whose rows of the base
    /// (`true`) or of the addition set are `point_rows`, where the base holds
    /// the column.
    pub(super) fn merge_patch_parents(&self, point_rows: &[(bool, usize)]) -> Option<Vec<u32>> {
        let base = self.base.point_set.patch_parent_point_indexes.as_deref()?;
        // Only the base brings links: an edit passes them on and makes none.
        if !has_links(base) {
            return Some(vec![NO_PATCH_PARENT; point_rows.len()]);
        }
        let base_count = self.base.point_count();
        let index = |&(is_base, row): &(bool, usize)| if is_base { row } else { base_count + row };
        let mut landing = vec![NO_PATCH_PARENT; self.index_bound() as usize];
        for (new, source) in point_rows.iter().enumerate() {
            let set = if source.0 {
                &self.base.point_set
            } else {
                &self.added
            };
            if set.has_patch(source.1) {
                landing[index(source)] = new as u32;
            }
        }
        let landings = nearest_landings(|i| self.patch_link_after(i as u32), &landing);
        let parent = |source| {
            let named = self.stored_patch_parent(index(source) as u32);
            landings.get(named as usize).copied()
        };
        Some(
            (point_rows.iter())
                .map(|source| parent(source).unwrap_or(NO_PATCH_PARENT))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests;
