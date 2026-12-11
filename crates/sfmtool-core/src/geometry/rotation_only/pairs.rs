// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The image pairs a rotation-edge builder tries: every covisible pair's
//! statistics in one pass over the observations ([`covisible_image_pairs`]),
//! and two rules that pick the pairs to try from them
//! ([`rotation_edge_candidates_by_displacement`],
//! [`rotation_edge_candidates_by_shared_clusters`]).
//!
//! A rule reads only the statistics, so a caller computes them once and can
//! run either rule, both, or its own choice of pairs on the same table. See
//! `specs/core/geometry/rotation-only-start.md` § "Candidate pairs".

use std::collections::HashMap;

use super::{check_cluster_observations, image_count_of, try_filled, RotationOnlyError};
use crate::progress::Progress;

/// How many observations [`covisible_image_pairs`] passes over between two
/// reports to its `Progress`, and two checks for cancellation, counted at the
/// first cluster boundary past each multiple.
pub const PAIR_TABLE_PROGRESS_CHUNK: usize = 1 << 16;

/// One covisible image pair and the numbers a rule picks pairs by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CovisibleImagePair {
    /// The first image.
    pub image_a: u32,
    /// The second image.
    pub image_b: u32,
    /// The clusters both images observe.
    pub shared_clusters: u32,
    /// The mean, over those clusters, of the pixel distance between the
    /// cluster's position in `image_a` and in `image_b`.
    pub mean_displacement_px: f64,
}

/// The pairs a rule picked, in the order a builder tries them, and the floors
/// the rule held them to.
#[derive(Clone, Debug, PartialEq)]
pub struct RotationEdgeCandidates {
    /// The picked pairs with their statistics, in the order to try them.
    pub pairs: Vec<CovisibleImagePair>,
    /// The fewest shared clusters a pair needed.
    pub min_shared_clusters: u32,
    /// The smallest mean displacement a pair needed, pixels; 0 for a rule
    /// with no displacement floor.
    pub min_mean_displacement_px: f64,
}

impl RotationEdgeCandidates {
    /// The picked pairs as `[image_a, image_b]`, in order: the input of the
    /// edge builders.
    pub fn image_pairs(&self) -> Vec<[u32; 2]> {
        self.pairs.iter().map(|p| [p.image_a, p.image_b]).collect()
    }
}

/// Settings of [`rotation_edge_candidates_by_displacement`], whose defaults are
/// the rule [`rotation_init`](crate::geometry::rotation_init()) uses.
#[derive(Clone, Debug)]
pub struct RotationEdgeCandidatesByDisplacementOptions {
    /// A pair needs at least this many shared clusters (default 25).
    pub min_shared_clusters: u32,
    /// A pair needs a mean displacement of at least this fraction of the
    /// image diagonal (default 0.05).
    pub min_displacement_fraction: f64,
    /// How many partners each image proposes (default 3).
    pub partners_per_image: usize,
}

impl Default for RotationEdgeCandidatesByDisplacementOptions {
    fn default() -> Self {
        Self {
            min_shared_clusters: 25,
            min_displacement_fraction: 0.05,
            partners_per_image: 3,
        }
    }
}

/// Settings of [`rotation_edge_candidates_by_shared_clusters`], whose defaults
/// are the rule of the seed prototype's rotation-only member.
#[derive(Clone, Debug)]
pub struct RotationEdgeCandidatesBySharedClustersOptions {
    /// The budget of pairs is at least this many (default 120).
    pub min_pairs: usize,
    /// … and at least this many per image (default 4).
    pub pairs_per_image: usize,
    /// The shared-cluster floor is never below this (default 8).
    pub min_shared_clusters_floor: u32,
    /// … and never above this (default 30).
    pub min_shared_clusters_ceiling: u32,
}

impl Default for RotationEdgeCandidatesBySharedClustersOptions {
    fn default() -> Self {
        Self {
            min_pairs: 120,
            pairs_per_image: 4,
            min_shared_clusters_floor: 8,
            min_shared_clusters_ceiling: 30,
        }
    }
}

/// A pair's running tally over the cluster runs.
#[derive(Clone, Copy, Default)]
struct PairAccum {
    count: u32,
    disp_sum: f64,
}

/// Per-image observation list (cluster id, pixel position), sorted by cluster
/// id.
pub(crate) type ImageClusters = Vec<Vec<(u32, [f64; 2])>>;

/// One pass over the cluster runs of checked observations: the covisible
/// pairs, ascending by `(image_a, image_b)` with `image_a < image_b`, and,
/// when `image_clusters` is given, each image's (cluster, position) list
/// pushed onto it. Each cluster keeps one position per image, its last
/// observation there.
fn build_pair_tables(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    mut image_clusters: Option<&mut ImageClusters>,
    progress: &Progress,
) -> Result<Vec<CovisibleImagePair>, RotationOnlyError> {
    let n_obs = cluster_indexes.len();
    let total = Some(n_obs as u64);
    let mut pair_accum: HashMap<(u32, u32), PairAccum> = HashMap::new();
    let mut next_report = 0usize;

    let mut run_start = 0usize;
    while run_start < n_obs {
        if run_start >= next_report {
            progress.check_cancel()?;
            progress.count(run_start as u64, total, "observation");
            next_report = run_start + PAIR_TABLE_PROGRESS_CHUNK;
        }
        let cid = cluster_indexes[run_start];
        let mut run_end = run_start + 1;
        while run_end < n_obs && cluster_indexes[run_end] == cid {
            run_end += 1;
        }

        let mut last_seen: HashMap<u32, [f64; 2]> = HashMap::new();
        for r in run_start..run_end {
            last_seen.insert(image_indexes[r], positions_xy[r]);
        }
        let mut members: Vec<(u32, [f64; 2])> = last_seen.into_iter().collect();
        members.sort_by_key(|m| m.0);
        if let Some(lists) = image_clusters.as_deref_mut() {
            for &(img, pos) in &members {
                lists[img as usize].push((cid, pos));
            }
        }

        for a in 0..members.len() {
            for b in (a + 1)..members.len() {
                let (ia, pa) = members[a];
                let (ib, pb) = members[b];
                let d = (pa[0] - pb[0]).hypot(pa[1] - pb[1]);
                let e = pair_accum.entry((ia, ib)).or_default();
                e.count += 1;
                e.disp_sum += d;
            }
        }

        run_start = run_end;
    }
    progress.count(n_obs as u64, total, "observation");

    let mut pairs: Vec<CovisibleImagePair> = Vec::new();
    pairs
        .try_reserve_exact(pair_accum.len())
        .map_err(|_| RotationOnlyError::OutOfMemory {
            what: "covisible pairs",
            count: pair_accum.len(),
        })?;
    pairs.extend(
        pair_accum
            .into_iter()
            .map(|((a, b), acc)| CovisibleImagePair {
                image_a: a,
                image_b: b,
                shared_clusters: acc.count,
                mean_displacement_px: acc.disp_sum / acc.count as f64,
            }),
    );
    pairs.sort_unstable_by_key(|p| (p.image_a, p.image_b));
    Ok(pairs)
}

/// [`covisible_image_pairs`], also returning each image's (cluster, position)
/// list built in the same pass, for
/// [`rotation_init`](crate::geometry::rotation_init()), which validates its
/// edges and grows over them.
pub(crate) fn covisible_image_pairs_and_clusters(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    progress: &Progress,
) -> Result<(Vec<CovisibleImagePair>, ImageClusters), RotationOnlyError> {
    let n_img = check_cluster_observations(cluster_indexes, image_indexes, positions_xy)?;
    let mut lists: ImageClusters = try_filled(n_img, Vec::new(), "per-image cluster lists")?;
    let pairs = build_pair_tables(
        cluster_indexes,
        image_indexes,
        positions_xy,
        Some(&mut lists),
        progress,
    )?;
    Ok((pairs, lists))
}

/// Every covisible image pair of the observations, with the number of
/// clusters the two images share and the mean pixel displacement of those
/// clusters between them: the table the rules
/// [`rotation_edge_candidates_by_displacement`] and
/// [`rotation_edge_candidates_by_shared_clusters`] pick from.
///
/// - `cluster_indexes`, `image_indexes`, `positions_xy`: per observation, its
///   cluster, its image and its pixel position. The clusters are
///   nondecreasing, so each cluster is one contiguous run; an image that
///   observes a cluster twice keeps its last observation.
///
/// Returns the pairs ascending by `(image_a, image_b)`, with
/// `image_a < image_b`. A cluster seen in `m` images adds to `m(m−1)/2`
/// pairs, so the work grows with the square of the track lengths: four
/// million observations in tracks of 20, or a million in tracks of 50, take
/// over a second.
/// `progress` gets a count of the observations passed over, in the unit
/// `observation`, and is checked for cancellation every
/// [`PAIR_TABLE_PROGRESS_CHUNK`] observations, at the cluster boundary past
/// each multiple.
///
/// # Errors
///
/// [`RotationOnlyError`] when the arrays differ in length, `cluster_indexes`
/// decreases, a position is not finite, an image index is at or above
/// [`MAX_ROTATION_IMAGES`](super::MAX_ROTATION_IMAGES), the pair table cannot
/// be allocated, or `progress` is cancelled.
pub fn covisible_image_pairs(
    cluster_indexes: &[u32],
    image_indexes: &[u32],
    positions_xy: &[[f64; 2]],
    progress: &Progress,
) -> Result<Vec<CovisibleImagePair>, RotationOnlyError> {
    check_cluster_observations(cluster_indexes, image_indexes, positions_xy)?;
    build_pair_tables(cluster_indexes, image_indexes, positions_xy, None, progress)
}

/// Check a caller's pair table: no pair joins an image to itself, no pair
/// repeats an earlier one in either order, every mean displacement is finite
/// and not negative. Returns the number of images the pairs name.
fn check_covisible_pairs(pairs: &[CovisibleImagePair]) -> Result<usize, RotationOnlyError> {
    for (index, p) in pairs.iter().enumerate() {
        if p.image_a == p.image_b {
            return Err(RotationOnlyError::SelfPair {
                array: "pairs",
                index,
            });
        }
        if !(p.mean_displacement_px.is_finite() && p.mean_displacement_px >= 0.0) {
            return Err(RotationOnlyError::Displacement {
                index,
                value: p.mean_displacement_px,
            });
        }
    }
    check_repeated_pairs("pairs", pairs.iter().map(|p| [p.image_a, p.image_b]))?;
    image_count_of(pairs.iter().flat_map(|p| [p.image_a, p.image_b]))
}

/// The first pair that repeats an earlier one, in either order, as
/// [`RotationOnlyError::RepeatedPair`].
pub(crate) fn check_repeated_pairs(
    array: &'static str,
    pairs: impl ExactSizeIterator<Item = [u32; 2]>,
) -> Result<(), RotationOnlyError> {
    let n = pairs.len();
    let mut keyed: Vec<([u32; 2], usize)> = Vec::new();
    keyed
        .try_reserve_exact(n)
        .map_err(|_| RotationOnlyError::OutOfMemory {
            what: "pair keys",
            count: n,
        })?;
    keyed.extend(
        pairs
            .enumerate()
            .map(|(index, [a, b])| ([a.min(b), a.max(b)], index)),
    );
    keyed.sort_unstable();
    let first_repeat = keyed
        .windows(2)
        .filter(|w| w[0].0 == w[1].0)
        .map(|w| w[1].1)
        .min();
    match first_repeat {
        Some(index) => Err(RotationOnlyError::RepeatedPair { array, index }),
        None => Ok(()),
    }
}

/// `rotation_init`'s rule for the pairs to try as rotation edges: each image
/// proposes its covisible partners of largest mean displacement, and a pair
/// proposed by either of its images is tried once.
///
/// A partner qualifies when the pair shares at least
/// `options.min_shared_clusters` clusters and its mean displacement is at
/// least `options.min_displacement_fraction × image_diagonal_px`. Each image
/// proposes its `options.partners_per_image` qualifying partners of largest
/// displacement, the lower partner index first among equal displacements.
/// The pairs come back in the order they are proposed: by proposing image
/// ascending, then by displacement descending, then by partner ascending,
/// each pair at its first proposal, with `image_a < image_b`. The cap is on
/// what an image proposes, so an image also appears in every pair a partner
/// proposes.
///
/// Large displacement is what conditions a homography's rotation: two images
/// turned further apart give a rotation that a pixel of noise moves less.
///
/// # Errors
///
/// [`RotationOnlyError`] when a pair joins an image to itself or repeats an
/// earlier one in either order, a mean displacement is not finite and not
/// negative, `image_diagonal_px` or `options.min_displacement_fraction` is
/// not finite or is negative, an image index is at or above
/// [`MAX_ROTATION_IMAGES`](super::MAX_ROTATION_IMAGES), or a table cannot be
/// allocated.
pub fn rotation_edge_candidates_by_displacement(
    pairs: &[CovisibleImagePair],
    image_diagonal_px: f64,
    options: &RotationEdgeCandidatesByDisplacementOptions,
) -> Result<RotationEdgeCandidates, RotationOnlyError> {
    let n_img = check_covisible_pairs(pairs)?;
    for (name, value) in [
        ("image_diagonal_px", image_diagonal_px),
        (
            "min_displacement_fraction",
            options.min_displacement_fraction,
        ),
    ] {
        if !(value.is_finite() && value >= 0.0) {
            return Err(RotationOnlyError::Setting {
                name,
                value: value.to_string(),
                requirement: "finite and not negative",
            });
        }
    }
    let min_disp = options.min_displacement_fraction * image_diagonal_px;
    let mut partners: Vec<Vec<(f64, u32, usize)>> =
        try_filled(n_img, Vec::new(), "per-image partner lists")?;
    for (k, p) in pairs.iter().enumerate() {
        if p.shared_clusters < options.min_shared_clusters {
            continue;
        }
        let d = p.mean_displacement_px;
        if d < min_disp {
            continue;
        }
        partners[p.image_a as usize].push((d, p.image_b, k));
        partners[p.image_b as usize].push((d, p.image_a, k));
    }

    // Displacement descending, then partner index ascending: a total order,
    // since an image's partners are distinct.
    let mut tried: Vec<bool> = try_filled(pairs.len(), false, "proposed pairs")?;
    let mut picked: Vec<CovisibleImagePair> = Vec::new();
    for plist in partners.iter_mut() {
        plist.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        for &(_d, _j, k) in plist.iter().take(options.partners_per_image) {
            if !tried[k] {
                tried[k] = true;
                let p = pairs[k];
                picked.push(CovisibleImagePair {
                    image_a: p.image_a.min(p.image_b),
                    image_b: p.image_a.max(p.image_b),
                    ..p
                });
            }
        }
    }
    Ok(RotationEdgeCandidates {
        pairs: picked,
        min_shared_clusters: options.min_shared_clusters,
        min_mean_displacement_px: min_disp,
    })
}

/// The seed prototype's rule for the pairs to try as rotation edges: the
/// pairs sharing the most clusters, at a shared-cluster floor read off the
/// data.
///
/// The budget is `max(options.min_pairs, options.pairs_per_image ×
/// image_count)` pairs. The floor is the shared-cluster count of the pair at
/// the budget's rank, ranked by shared clusters descending (0 when there are
/// fewer covisible pairs than the budget), clamped to
/// `[options.min_shared_clusters_floor, options.min_shared_clusters_ceiling]`
/// (the floor wins if the two cross). The pairs at or above the floor come
/// back by shared clusters descending, then by their lower image ascending,
/// then by their higher image ascending, at most the budget of them, each as
/// the table gave it.
///
/// Reading the floor off the data keeps the rule useful where the clusters
/// are few for the images, such as a coarse subset spread over hundreds of
/// images, where a fixed floor of 30 would leave no pair; the floor of 8
/// keeps a pair from being tried on too few clusters to measure a rotation.
/// `image_count` is the caller's count of the images the rule may pose: the
/// prototype passes its image table's length, or a group's image count.
///
/// # Errors
///
/// [`RotationOnlyError`] when a pair joins an image to itself or repeats an
/// earlier one in either order, a mean displacement is not finite and not
/// negative, an image index is at or above
/// [`MAX_ROTATION_IMAGES`](super::MAX_ROTATION_IMAGES), or a table cannot be
/// allocated.
pub fn rotation_edge_candidates_by_shared_clusters(
    pairs: &[CovisibleImagePair],
    image_count: usize,
    options: &RotationEdgeCandidatesBySharedClustersOptions,
) -> Result<RotationEdgeCandidates, RotationOnlyError> {
    check_covisible_pairs(pairs)?;
    let budget = options
        .min_pairs
        .max(options.pairs_per_image.saturating_mul(image_count));
    let mut order: Vec<usize> = Vec::new();
    order
        .try_reserve_exact(pairs.len())
        .map_err(|_| RotationOnlyError::OutOfMemory {
            what: "pair order",
            count: pairs.len(),
        })?;
    order.extend(0..pairs.len());
    let key = |k: usize| {
        let p = &pairs[k];
        (
            std::cmp::Reverse(p.shared_clusters),
            p.image_a.min(p.image_b),
            p.image_a.max(p.image_b),
        )
    };
    order.sort_unstable_by_key(|&k| key(k));
    let at_budget = match budget {
        0 => 0,
        b if b <= order.len() => pairs[order[b - 1]].shared_clusters,
        _ => 0,
    };
    let floor = options
        .min_shared_clusters_floor
        .max(options.min_shared_clusters_ceiling.min(at_budget));
    let picked = order
        .iter()
        .map(|&k| pairs[k])
        .take_while(|p| p.shared_clusters >= floor)
        .take(budget)
        .collect();
    Ok(RotationEdgeCandidates {
        pairs: picked,
        min_shared_clusters: floor,
        min_mean_displacement_px: 0.0,
    })
}

#[cfg(test)]
mod tests;
