// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Two orders a consumer of a cluster file reads its clusters in, computed
//! from the file's content: the canonical member order, a permutation of the
//! members that does not depend on the order the file lists a cluster's
//! members in, and the admission rank, each cluster's place among the
//! clusters by member count.
//!
//! Both are in-memory readings of a [`MatchesData`]; neither changes what
//! the file stores or what any other accessor returns. They are specified in
//! `specs/core/features/cluster-selection.md` § "Orders".
//!
//! The indexes are `u32`, the width `cluster_starts` and
//! `reference_members` already store member and cluster indexes at, so no
//! index the file can hold is out of range.

use std::cmp::Ordering;

use ndarray::Array1;

use crate::types::*;
use sfmtool_archive_io::row_major_elements;

/// Check that `starts` is a CSR offset array over `member_count` members:
/// a leading 0, non-decreasing, ending at the member count. An empty
/// `starts` describes no clusters and passes only with no members.
fn check_cluster_starts(starts: &[u32], member_count: usize) -> Result<(), MatchesError> {
    let Some((&first, _)) = starts.split_first() else {
        if member_count == 0 {
            return Ok(());
        }
        return Err(MatchesError::InvalidFormat(format!(
            "cluster_starts is empty but the file has {member_count} members"
        )));
    };
    if first != 0 {
        return Err(MatchesError::InvalidFormat(format!(
            "cluster_starts[0] = {first} != 0"
        )));
    }
    for (c, run) in starts.windows(2).enumerate() {
        if run[1] < run[0] {
            return Err(MatchesError::InvalidFormat(format!(
                "cluster_starts not non-decreasing at cluster {c}: {} > {}",
                run[0], run[1]
            )));
        }
    }
    let last = starts[starts.len() - 1];
    if last as usize != member_count {
        return Err(MatchesError::InvalidFormat(format!(
            "cluster_starts final value {last} != member count {member_count}"
        )));
    }
    Ok(())
}

/// Order two position coordinates as a numpy sort orders floats: by value,
/// with `-0.0` equal to `0.0`, every `NaN` after every number, and two `NaN`s
/// equal.
fn compare_coordinate(a: f32, b: f32) -> Ordering {
    match a.partial_cmp(&b) {
        Some(order) => order,
        None => a.is_nan().cmp(&b.is_nan()),
    }
}

impl MatchesData {
    fn clusters_for_order(&self, what: &str) -> Result<&ClustersData, MatchesError> {
        self.clusters.as_ref().ok_or_else(|| {
            MatchesError::InvalidFormat(format!(
                "{what} requires the cluster backbone; this file stores image_pairs"
            ))
        })
    }

    /// `(M,)` the permutation that puts every cluster's members in the
    /// canonical member order: entry `k` is the index, in the file's member
    /// order, of the member that takes row `k`.
    ///
    /// Clusters keep their order and their member ranges, so
    /// `cluster_starts` describes the permuted rows too. Within a cluster
    /// the reference member comes first, then the others by image index,
    /// then by position `x`, then by position `y`; members equal on all of
    /// those keep the order the file lists them in. A cluster with no
    /// reference member (the `0xFFFFFFFF` sentinel, or a file with no
    /// `cluster_patches/` section) orders by image and position alone.
    ///
    /// The order depends only on the members' content, so two files that
    /// list the same members of a cluster in different orders give the same
    /// rows once each is read through its own permutation. A consumer whose
    /// result depends on row order (one that takes a cluster's first row as
    /// its reference, or sums rows up to a cap) applies this to every
    /// member-parallel array before reading it.
    ///
    /// The positions compare as `f32`, the width they are stored at; `-0.0`
    /// equals `0.0` and a `NaN` sorts after every number. A
    /// `reference_members` entry counts when it is a member index of the
    /// file, whichever cluster holds that member; a valid file names a
    /// member of the entry's own cluster.
    ///
    /// Errors on a pairwise file, on a cluster file with no member
    /// positions, and on arrays whose lengths or offsets disagree.
    pub fn canonical_member_order(&self) -> Result<Array1<u32>, MatchesError> {
        let clusters = self.clusters_for_order("canonical_member_order")?;
        let starts = row_major_elements(&clusters.cluster_starts);
        let member_images = row_major_elements(&clusters.member_images);
        let member_count = member_images.len();
        check_cluster_starts(&starts, member_count)?;
        let positions = clusters.member_positions.as_ref().ok_or_else(|| {
            MatchesError::InvalidFormat(
                "canonical_member_order requires member_positions; this file has none".into(),
            )
        })?;
        if positions.dim() != (member_count, 2) {
            return Err(MatchesError::ShapeMismatch(format!(
                "member_positions has shape {:?}, expected ({member_count}, 2)",
                positions.dim()
            )));
        }

        let mut is_reference = vec![false; member_count];
        if let Some(cp) = &self.cluster_patches {
            for &r in &cp.reference_members {
                if let Some(slot) = is_reference.get_mut(r as usize) {
                    *slot = true;
                }
            }
        }

        let mut order: Vec<u32> = (0..member_count as u32).collect();
        for run in starts.windows(2) {
            // A stable sort, so members equal on every key keep file order.
            order[run[0] as usize..run[1] as usize].sort_by(|&a, &b| {
                let (a, b) = (a as usize, b as usize);
                is_reference[b]
                    .cmp(&is_reference[a])
                    .then(member_images[a].cmp(&member_images[b]))
                    .then_with(|| compare_coordinate(positions[[a, 0]], positions[[b, 0]]))
                    .then_with(|| compare_coordinate(positions[[a, 1]], positions[[b, 1]]))
            });
        }
        Ok(Array1::from_vec(order))
    }

    /// `(C,)` each cluster's admission rank: its place, from 0, when the
    /// clusters are ordered by member count, largest first, with the lower
    /// cluster index first among clusters of equal count.
    ///
    /// The rank is the order a consumer with a budget admits clusters in: it
    /// keeps the clusters whose rank is below the budget. In a selection
    /// that keeps at most one member per image per cluster, which the
    /// default `reference` + `kept` selection of a cluster-patches file is,
    /// the member count is the number of images the cluster spans, so the
    /// widest-spanning clusters rank first. Where a cluster holds two
    /// members on one image the rank still reads the member count.
    ///
    /// Errors on a pairwise file and on offsets that are not a CSR array
    /// over the members.
    pub fn cluster_admission_rank(&self) -> Result<Array1<u32>, MatchesError> {
        let clusters = self.clusters_for_order("cluster_admission_rank")?;
        let starts = row_major_elements(&clusters.cluster_starts);
        check_cluster_starts(&starts, clusters.member_images.len())?;
        let sizes: Vec<u32> = starts.windows(2).map(|run| run[1] - run[0]).collect();
        let mut order: Vec<u32> = (0..sizes.len() as u32).collect();
        // Stable, so equal counts keep ascending cluster index.
        order.sort_by(|&a, &b| sizes[b as usize].cmp(&sizes[a as usize]));
        let mut rank = vec![0u32; sizes.len()];
        for (place, &c) in order.iter().enumerate() {
            rank[c as usize] = place as u32;
        }
        Ok(Array1::from_vec(rank))
    }
}
