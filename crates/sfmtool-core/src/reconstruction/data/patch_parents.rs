// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The parent of each point's patch ([`PointSet::patch_parent_point_indexes`])
//! through an edit: every edit that drops or reorders points, or takes the
//! patch of one away, moves the links by the one rule of
//! [`nearest_landings`].
//!
//! Nothing here makes a link, and no computation reads one. See
//! `specs/core/reconstruction/patch-parents.md`.

use sfmtool_sfmr_format::{point_has_patch, NO_PATCH_PARENT};

use super::PointSet;

/// Where a link to each node points after an edit: the node's own landing, or
/// the landing of the nearest node up its chain that has one, or
/// [`NO_PATCH_PARENT`] where none has.
///
/// `landing[i]` is the new index of node `i`'s patch, or [`NO_PATCH_PARENT`]
/// where the edit dropped the point or its patch. `next(i)` is the node a link
/// to such a node passes on to: its parent, or the point that took its place,
/// or [`NO_PATCH_PARENT`].
///
/// This is the one rule by which every edit gives a patch a new parent: a
/// child whose parent is gone goes to the nearest ancestor that is kept, and
/// is a top-level patch where none is. Each node is passed once, whatever the
/// depth of the links, and nothing recurses. A chain that names no node or
/// comes back to itself, which no valid value holds, ends there.
pub(crate) fn nearest_landings(next: impl Fn(usize) -> u32, landing: &[u32]) -> Vec<u32> {
    let mut resolved = landing.to_vec();
    let mut settled: Vec<bool> = landing.iter().map(|&l| l != NO_PATCH_PARENT).collect();
    let mut passed: Vec<usize> = Vec::new();
    for start in 0..landing.len() {
        let mut i = start;
        while !settled[i] {
            // A node on the walk counts as settled, at no landing, so a
            // cycle stops the walk.
            settled[i] = true;
            passed.push(i);
            match next(i) as usize {
                n if n < landing.len() => i = n,
                _ => break,
            }
        }
        let found = resolved[i];
        for i in passed.drain(..) {
            resolved[i] = found;
        }
    }
    resolved
}

/// Whether some row of `parents` names a parent.
pub(crate) fn has_links(parents: &[u32]) -> bool {
    parents.iter().any(|&p| p != NO_PATCH_PARENT)
}

impl PointSet {
    /// Whether point `p` has a patch: the set has the patch frame, and the
    /// point's `u` is not zero.
    pub(crate) fn has_patch(&self, p: usize) -> bool {
        let Some(u) = &self.patch_u_halfvec_xyz else {
            return false;
        };
        p < u.nrows() && point_has_patch([u[[p, 0]], u[[p, 1]], u[[p, 2]]])
    }

    /// Give this set, which an edit built from `old`, the patch parents the
    /// edit leaves. `point_rows[q]` is the point of `old` that new point `q`
    /// is, `None` for a new point, whose patch has no parent. Call it once the
    /// set's points and frames are final; [`Self::carry_patch_surface`] does,
    /// so an edit that calls that needs no call of its own.
    ///
    /// The set holds the column exactly where it has the patch frame. A patch
    /// whose parent was dropped, or lost its patch, goes to the nearest
    /// ancestor whose patch is kept, and has no parent where none is. A point
    /// whose own patch the edit took away has none either.
    ///
    /// Where no patch of `old` has a parent this reads `old`'s column once and
    /// fills this set's.
    pub fn carry_patch_parents(&mut self, old: &PointSet, point_rows: &[Option<usize>]) {
        if self.patch_u_halfvec_xyz.is_none() {
            self.patch_parent_point_indexes = None;
            return;
        }
        let n = self.points.len();
        let Some(parents) = (old.patch_parent_point_indexes.as_deref()).filter(|p| has_links(p))
        else {
            self.patch_parent_point_indexes = Some(vec![NO_PATCH_PARENT; n]);
            return;
        };
        let kept: Vec<Option<usize>> = (0..n)
            .map(|q| {
                let p = point_rows.get(q).copied().flatten()?;
                (p < parents.len() && self.has_patch(q)).then_some(p)
            })
            .collect();
        let mut landing = vec![NO_PATCH_PARENT; parents.len()];
        for (q, p) in kept.iter().enumerate() {
            if let Some(p) = *p {
                // A point selected twice takes its children to the first.
                if landing[p] == NO_PATCH_PARENT {
                    landing[p] = q as u32;
                }
            }
        }
        let landings = nearest_landings(|p| parents[p], &landing);
        let parent_of = |p: usize| landings.get(parents[p] as usize).copied();
        self.patch_parent_point_indexes = Some(
            kept.iter()
                .map(|p| p.and_then(parent_of).unwrap_or(NO_PATCH_PARENT))
                .collect(),
        );
    }

    /// Check the patch parents against the rules of the format
    /// ([`sfmtool_sfmr_format::validate_patch_parents`]) and this set's patch
    /// frame, which they require. `Ok` where the set holds none.
    pub fn validate_patch_parents(&self) -> Result<(), String> {
        let Some(parents) = &self.patch_parent_point_indexes else {
            return Ok(());
        };
        let Some(u) = &self.patch_u_halfvec_xyz else {
            return Err("patch_parent_point_indexes requires the patch frame".to_string());
        };
        let u = u.as_standard_layout();
        sfmtool_sfmr_format::validate_patch_parents(parents, u.as_slice().expect("standard layout"))
    }
}

#[cfg(test)]
mod tests;
