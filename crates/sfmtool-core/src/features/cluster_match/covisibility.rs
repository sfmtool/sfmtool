// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Cluster covisibility: how many match clusters each pair of images shares.
//!
//! Built from the `clusters/` backbone of a `.matches` file (optionally
//! restricted by a per-member acceptance mask), the symmetric count matrix
//! answers pre-reconstruction grouping queries: greedy mutually-covisible
//! seed groups, candidate ranking by shared-cluster count, and raw-count
//! inspection. This is *cluster* covisibility, computed before any
//! reconstruction exists — distinct from the post-reconstruction
//! shared-3D-track covisibility in `crate::analysis::image_pair_graph`,
//! which requires poses and points.
//!
//! See `specs/core/features/cluster-covisibility.md` for the design and the seed-group
//! algorithm's determinism contract, `specs/core/features/covisibility-selection.md`
//! for the selection queries built on top (pair displacement, banded thinning,
//! reach), and `specs/core/geometry/pose-verification.md` for the sparse
//! displacement-neighborhood substrate ([`DisplacementNeighborhood`]).

use std::borrow::Cow;

use ndarray::Array2;
use sfmtool_matches_format::{ClusterMemberStatus, MatchesData};

use crate::geometry::focal_vote::contiguous;

/// Dense-backend image cap. Storage is a row-major `u32` matrix (`4·N²`
/// bytes), 64 MB at this bound; construction errors with
/// [`CovisibilityError::TooManyImages`] above it. See the spec's
/// "Complexity and bounds".
pub const MAX_DENSE_IMAGES: usize = 4096;

/// What building or querying a [`ClusterCovisibility`] or a
/// [`DisplacementNeighborhood`] refuses.
///
/// Not `Eq`: [`Self::NonFiniteTau`] holds the `f64` it refuses.
#[derive(Debug, Clone, PartialEq)]
pub enum CovisibilityError {
    /// [`ClusterCovisibility::from_matches`]: the file stores the pairwise
    /// backbone, so it holds no clusters to count.
    NoClusters,
    /// `num_images` exceeds [`MAX_DENSE_IMAGES`].
    TooManyImages { num_images: usize },
    /// [`DisplacementNeighborhood::from_arrays`]: `num_images` exceeds
    /// [`MAX_NEIGHBORHOOD_IMAGES`].
    TooManyNeighborhoodImages { num_images: usize },
    /// `cluster_starts` is not a valid CSR offset array over the members.
    BadClusterStarts { m: usize },
    /// `member_accepted` is not parallel to `member_images`.
    MaskNotParallel { members: usize, mask: usize },
    /// `positions_xy` is not parallel to `member_images`.
    PositionsNotParallel { members: usize, positions: usize },
    /// [`ClusterCovisibility::from_matches`]: the file's member positions
    /// have `width` columns rather than two.
    PositionsWidth { width: usize },
    /// An image index, of a cluster member, a pair or a query, is
    /// `num_images` or more.
    ImageIndexOutOfRange { index: u32, num_images: usize },
    /// [`ClusterCovisibility::next_seed_image_group`]: `excluded` does not
    /// hold one entry per image.
    ExcludedMaskLength { len: usize, num_images: usize },
    /// [`ClusterCovisibility::thin`]: `tau` is NaN or infinite.
    NonFiniteTau { tau: f64 },
    /// [`DisplacementNeighborhood::from_arrays`]: the pair arrays do not share
    /// one length (the vector column is `None` when it was not supplied).
    PairArraysNotParallel {
        i: usize,
        j: usize,
        shared: usize,
        mean_magnitude: usize,
        mean_vector: Option<usize>,
    },
    /// [`DisplacementNeighborhood::from_arrays`]: a diagonal (`i == j`) or
    /// repeated pair.
    BadPair { i: u32, j: u32 },
}

impl std::fmt::Display for CovisibilityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoClusters => write!(
                f,
                "this .matches file carries no clusters/ section: cluster covisibility \
                 needs the cluster backbone, not pairwise matches"
            ),
            Self::TooManyImages { num_images } => write!(
                f,
                "num_images ({num_images}) exceeds the dense covisibility bound \
                 ({MAX_DENSE_IMAGES}); the dense u32 matrix would need {} MB — a sparse \
                 backend is required beyond this",
                // `4·N²` bytes over `2^20`, in an order `u128` holds for every
                // `usize`.
                (*num_images as u128).pow(2) / (1024 * 1024 / 4),
            ),
            Self::TooManyNeighborhoodImages { num_images } => write!(
                f,
                "num_images ({num_images}) exceeds the bound on a displacement neighborhood \
                 ({MAX_NEIGHBORHOOD_IMAGES}), so an image index must be below \
                 {MAX_NEIGHBORHOOD_IMAGES}"
            ),
            Self::BadClusterStarts { m } => write!(
                f,
                "cluster_starts must be non-empty, non-decreasing, start at 0, and end at \
                 the member count M ({m})"
            ),
            Self::MaskNotParallel { members, mask } => write!(
                f,
                "member_accepted ({mask}) must be parallel to member_images ({members})"
            ),
            Self::PositionsNotParallel { members, positions } => write!(
                f,
                "positions_xy ({positions}) must be parallel to member_images ({members})"
            ),
            Self::PositionsWidth { width } => write!(
                f,
                "member positions must have 2 columns, x and y, and have {width}"
            ),
            Self::ImageIndexOutOfRange { index, num_images } => write!(
                f,
                "image index {index} is out of range for {num_images} images"
            ),
            Self::ExcludedMaskLength { len, num_images } => write!(
                f,
                "the excluded mask has {len} entries, and must have one for each of the \
                 {num_images} images"
            ),
            Self::NonFiniteTau { tau } => write!(f, "tau must be finite, got {tau}"),
            Self::PairArraysNotParallel {
                i,
                j,
                shared,
                mean_magnitude,
                mean_vector,
            } => write!(
                f,
                "pair arrays must share one length: i ({i}), j ({j}), shared ({shared}), \
                 mean_magnitude ({mean_magnitude}), mean_vector ({})",
                match mean_vector {
                    Some(n) => n.to_string(),
                    None => "absent".to_string(),
                }
            ),
            Self::BadPair { i, j } => write!(
                f,
                "pair ({i}, {j}) is diagonal or repeated — pairs must be distinct \
                 unordered image pairs"
            ),
        }
    }
}

impl std::error::Error for CovisibilityError {}

/// Tuning for [`ClusterCovisibility::seed_image_groups`].
#[derive(Clone, Debug)]
pub struct SeedImageGroupParams {
    /// Maximum images per group (default 5). The seed edge always
    /// contributes two images, so values below 2 behave as 2.
    pub group_size: usize,
    /// Minimum shared-cluster count: every within-group pair of a yielded
    /// group has covisibility ≥ this (default 8).
    pub min_shared: u32,
}

impl Default for SeedImageGroupParams {
    fn default() -> Self {
        Self {
            group_size: 5,
            min_shared: 8,
        }
    }
}

/// One greedy mutually-covisible seed group: its images, the edge it was
/// grown from, and the covisibility evidence for the group's internal pairs.
/// The spec's "Rust API" says what each field holds and "Seed-group
/// algorithm" why the seed pair is the group's maximum-shared pair.
///
/// Not `Eq`: the displacement fields hold floating-point means.
#[derive(Clone, Debug, PartialEq)]
pub struct SeedImageGroup {
    /// The group's image indexes, sorted ascending.
    pub images: Vec<u32>,
    /// The strongest-edge pair the group was grown from, `(i, j)` with
    /// `i < j`; no pair of [`Self::images`] shares more clusters.
    pub seed_pair: (u32, u32),
    /// That pair's shared-cluster count.
    pub seed_shared: u32,
    /// Shared-cluster count for every pair of [`Self::images`], in condensed
    /// upper-triangle order `(0,1), (0,2), …, (1,2), …`.
    pub pair_shared: Vec<u32>,
    /// Exhaustive mean keypoint displacement magnitude (pixels) per pair, in
    /// the order of [`Self::pair_shared`], from the
    /// [`DisplacementNeighborhood`]; `None` without positions.
    pub pair_displacement_magnitude: Option<Vec<f32>>,
    /// Exhaustive mean keypoint displacement vector (pixels) per pair, in the
    /// same order and from the same source, pointing from the lower-index
    /// image to the higher; `None` without positions.
    pub pair_displacement_vector: Option<Vec<[f32; 2]>>,
}

/// Deterministic 64-bit generator behind the sampled displacement pass.
///
/// The step is [`crate::numeric::splitmix64`], the crate's one; this adds
/// the seed state and the bounded draw, which uses Lemire's widening
/// multiply — the modulo bias is ~`bound / 2^64`, irrelevant at cluster
/// sizes.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        crate::numeric::splitmix64(&mut self.0)
    }

    /// Uniform draw in `[0, bound)`; `bound` must be nonzero.
    fn below(&mut self, bound: usize) -> usize {
        ((self.next_u64() as u128 * bound as u128) >> 64) as usize
    }
}

/// Symmetric per-image-pair shared-cluster counts (zero diagonal).
///
/// `W[i, j]` = number of clusters with an accepted member in image `i` and
/// an accepted member in image `j`; each cluster contributes at most 1 to
/// any pair, and clusters spanning fewer than 2 accepted images contribute
/// nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterCovisibility {
    num_images: usize,
    /// Row-major `(num_images, num_images)` counts.
    counts: Vec<u32>,
    /// Sampled displacement tables; `None` without construction positions.
    displacement: Option<DisplacementTables>,
    /// Sparse displacement neighborhood; `None` without construction
    /// positions.
    neighborhood: Option<DisplacementNeighborhood>,
}

impl ClusterCovisibility {
    /// Build the count matrix from CSR cluster arrays (the `clusters/`
    /// section layout: cluster `c` owns members
    /// `cluster_starts[c]..cluster_starts[c+1]`).
    ///
    /// `member_accepted` is parallel to `member_images`; `None` means every
    /// member counts. Each cluster's accepted-image list is deduplicated
    /// before counting, so a cluster votes at most once per pair even if the
    /// input holds several members in one image.
    ///
    /// Displacement queries stay unavailable; see
    /// [`Self::from_clusters_with_positions`].
    ///
    /// # Errors
    ///
    /// As [`Self::from_clusters_with_positions`] without positions.
    pub fn from_clusters(
        cluster_starts: &[u32],
        member_images: &[u32],
        member_accepted: Option<&[bool]>,
        num_images: usize,
    ) -> Result<Self, CovisibilityError> {
        Self::from_clusters_with_positions(
            cluster_starts,
            member_images,
            member_accepted,
            num_images,
            None,
            0,
        )
    }

    /// [`Self::from_clusters`] plus optional per-member observation positions
    /// (`positions_xy`, parallel to `member_images`, pixel units), which
    /// enable the displacement queries
    /// ([`Self::pair_displacement_magnitude`],
    /// [`Self::pair_displacement_counts`]) and the
    /// isolation-ordered thinning sweep (see [`Self::thin`]).
    ///
    /// Positions are `f32` pairs, the width a `.matches` backbone stores them
    /// at, so a file's own rows are the argument with nothing copied; every
    /// distance is computed in `f64`, each coordinate widened where it is
    /// read.
    ///
    /// One sampled displacement pass runs at construction: every cluster with
    /// two or more accepted members contributes one seeded uniformly-sampled
    /// distinct-member pair (`seed` drives the sampling; same-image pairs are
    /// skipped, not resampled), and the pair's Euclidean position distance
    /// accumulates into its image pair's mean. The shared-cluster counts are
    /// unchanged by `positions_xy`.
    ///
    /// # Errors
    ///
    /// [`CovisibilityError::TooManyImages`] when `num_images` is above
    /// [`MAX_DENSE_IMAGES`], [`CovisibilityError::BadClusterStarts`] when
    /// `cluster_starts` is not a CSR offset array over the members,
    /// [`CovisibilityError::MaskNotParallel`] or
    /// [`CovisibilityError::PositionsNotParallel`] when that array is not as
    /// long as `member_images`, and
    /// [`CovisibilityError::ImageIndexOutOfRange`] for a member image index
    /// of `num_images` or more. All are checked before the matrix is
    /// allocated.
    pub fn from_clusters_with_positions(
        cluster_starts: &[u32],
        member_images: &[u32],
        member_accepted: Option<&[bool]>,
        num_images: usize,
        positions_xy: Option<&[[f32; 2]]>,
        seed: u64,
    ) -> Result<Self, CovisibilityError> {
        if num_images > MAX_DENSE_IMAGES {
            return Err(CovisibilityError::TooManyImages { num_images });
        }
        let m = member_images.len();
        let csr_valid = !cluster_starts.is_empty()
            && cluster_starts[0] == 0
            && cluster_starts.windows(2).all(|w| w[0] <= w[1])
            && *cluster_starts.last().unwrap() as usize == m;
        if !csr_valid {
            return Err(CovisibilityError::BadClusterStarts { m });
        }
        if let Some(mask) = member_accepted {
            if mask.len() != m {
                return Err(CovisibilityError::MaskNotParallel {
                    members: m,
                    mask: mask.len(),
                });
            }
        }
        if let Some(pos) = positions_xy {
            if pos.len() != m {
                return Err(CovisibilityError::PositionsNotParallel {
                    members: m,
                    positions: pos.len(),
                });
            }
        }
        if let Some(&bad) = member_images.iter().find(|&&i| i as usize >= num_images) {
            return Err(CovisibilityError::ImageIndexOutOfRange {
                index: bad,
                num_images,
            });
        }

        if prof::enabled() {
            prof::reset();
        }
        let t_total = std::time::Instant::now();

        let mut counts = vec![0u32; num_images * num_images];
        let mut displacement = positions_xy.map(|_| DisplacementTables {
            mean: vec![0.0; num_images * num_images],
            count: vec![0u32; num_images * num_images],
        });
        let mut rng = SplitMix64::new(seed);
        let mut rows: Vec<usize> = Vec::new();
        let mut span: Vec<u32> = Vec::new();
        prof::CLUSTER_PASS.time(|| {
            for c in 0..cluster_starts.len() - 1 {
                let lo = cluster_starts[c] as usize;
                let hi = cluster_starts[c + 1] as usize;
                rows.clear();
                rows.extend((lo..hi).filter(|&k| member_accepted.is_none_or(|mask| mask[k])));
                span.clear();
                span.extend(rows.iter().map(|&k| member_images[k]));
                span.sort_unstable();
                span.dedup();
                for (a, &i) in span.iter().enumerate() {
                    for &j in &span[a + 1..] {
                        counts[i as usize * num_images + j as usize] += 1;
                        counts[j as usize * num_images + i as usize] += 1;
                    }
                }
                // One uniformly-sampled distinct-member pair per multi-member
                // cluster; a pair landing in one image is skipped, not resampled
                // (the mean displacement tables measure cross-image motion only).
                if let (Some(tables), Some(pos)) = (displacement.as_mut(), positions_xy) {
                    if rows.len() >= 2 {
                        let a = rng.below(rows.len());
                        let mut b = rng.below(rows.len() - 1);
                        if b >= a {
                            b += 1;
                        }
                        let (ra, rb) = (rows[a], rows[b]);
                        let (ia, ib) = (member_images[ra] as usize, member_images[rb] as usize);
                        if ia != ib {
                            let d = f64::hypot(
                                pos[ra][0] as f64 - pos[rb][0] as f64,
                                pos[ra][1] as f64 - pos[rb][1] as f64,
                            );
                            // Accumulate sums in `mean` (upper triangle); a final
                            // pass divides and mirrors.
                            let key = ia.min(ib) * num_images + ia.max(ib);
                            tables.mean[key] += d;
                            tables.count[key] += 1;
                        }
                    }
                }
            }
        });
        prof::MEAN_FOLD.time(|| {
            if let Some(tables) = displacement.as_mut() {
                for i in 0..num_images {
                    for j in (i + 1)..num_images {
                        let (up, lo) = (i * num_images + j, j * num_images + i);
                        let n = tables.count[up];
                        if n > 0 {
                            tables.mean[up] /= n as f64;
                            tables.mean[lo] = tables.mean[up];
                            tables.count[lo] = n;
                        }
                    }
                }
            }
        });

        // The sparse displacement neighborhood shares the positioned inputs;
        // a second linear pass keeps the sampled-table RNG stream untouched.
        let neighborhood = match positions_xy {
            Some(pos) => Some(DisplacementNeighborhood::from_clusters(
                cluster_starts,
                member_images,
                member_accepted,
                num_images,
                pos,
            )?),
            None => None,
        };

        if prof::enabled() {
            prof::TOTAL.record(t_total);
            prof::report(num_images, cluster_starts.len() - 1, m);
        }

        Ok(Self {
            num_images,
            counts,
            displacement,
            neighborhood,
        })
    }

    /// Build the count matrix from a parsed `.matches` file, with the
    /// acceptance policy its sections imply.
    ///
    /// The file states everything the matrix needs: the `clusters/` backbone
    /// supplies the CSR index, the member images and their positions, and the
    /// image table supplies `num_images`. A `cluster_patches/` section makes
    /// the acceptance mask status in {[`ClusterMemberStatus::Reference`],
    /// [`ClusterMemberStatus::Kept`]}; without one, every member counts. That
    /// policy lives here rather than in each caller, so a file answers the
    /// same counts wherever it is opened; any other mask is built by the
    /// caller and passed to [`Self::from_clusters_with_positions`].
    ///
    /// The member positions ride along, so the displacement queries and the
    /// isolation-ordered thinning sweep answer on a matrix built this way,
    /// with `seed` driving the sampling pass exactly as in
    /// [`Self::from_clusters_with_positions`]. Every cluster file
    /// `read_matches` opens carries positions; only a [`MatchesData`] built in
    /// memory without them leaves those queries unavailable.
    ///
    /// # Errors
    ///
    /// [`CovisibilityError::NoClusters`] when the file stores the pairwise
    /// backbone, [`CovisibilityError::PositionsWidth`] when its member
    /// positions do not have two columns, and what
    /// [`Self::from_clusters_with_positions`] refuses in its arrays.
    ///
    /// ```no_run
    /// use sfmtool_core::features::cluster_match::covisibility::ClusterCovisibility;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let matches = sfmtool_matches_format::read_matches("clusters.matches".as_ref())?;
    /// let covis = ClusterCovisibility::from_matches(&matches, 0)?;
    /// println!("{} images", covis.num_images());
    /// # Ok(())
    /// # }
    /// ```
    pub fn from_matches(matches: &MatchesData, seed: u64) -> Result<Self, CovisibilityError> {
        let clusters = matches
            .clusters
            .as_ref()
            .ok_or(CovisibilityError::NoClusters)?;
        let mask: Option<Vec<bool>> = matches.cluster_patches.as_ref().map(|cp| {
            cp.member_status
                .iter()
                .map(|&s| {
                    s == ClusterMemberStatus::Reference as u8
                        || s == ClusterMemberStatus::Kept as u8
                })
                .collect()
        });
        let positions = clusters
            .member_positions
            .as_ref()
            .map(position_pairs)
            .transpose()?;
        Self::from_clusters_with_positions(
            &contiguous(&clusters.cluster_starts),
            &contiguous(&clusters.member_images),
            mask.as_deref(),
            matches.image_names.len(),
            positions.as_deref(),
            seed,
        )
    }

    /// Number of images the matrix covers.
    pub fn num_images(&self) -> usize {
        self.num_images
    }

    /// Row-major `(num_images, num_images)` shared-cluster counts.
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }

    /// Shared-cluster count for the pair `(i, j)`: zero on the diagonal,
    /// `None` when either index is out of range.
    pub fn count(&self, i: u32, j: u32) -> Option<u32> {
        self.row(i)?.get(j as usize).copied()
    }

    /// Image `i`'s row of counts (length [`Self::num_images`]), or `None`
    /// when `i` is out of range.
    pub fn row(&self, i: u32) -> Option<&[u32]> {
        let (i, n) = (i as usize, self.num_images);
        (i < n).then(|| &self.counts[i * n..(i + 1) * n])
    }

    /// The error for `index` when it is not below [`Self::num_images`].
    fn out_of_range(&self, index: u32) -> CovisibilityError {
        CovisibilityError::ImageIndexOutOfRange {
            index,
            num_images: self.num_images,
        }
    }

    /// `candidates` reordered by descending covisibility with `image` (ties:
    /// ascending index); zero-covisibility candidates are dropped.
    ///
    /// # Errors
    ///
    /// [`CovisibilityError::ImageIndexOutOfRange`] when `image` or a
    /// candidate is out of range.
    pub fn rank_by_covisibility(
        &self,
        image: u32,
        candidates: &[u32],
    ) -> Result<Vec<u32>, CovisibilityError> {
        let row = self.row(image).ok_or_else(|| self.out_of_range(image))?;
        let mut ranked: Vec<u32> = Vec::new();
        for &c in candidates {
            match row.get(c as usize) {
                None => return Err(self.out_of_range(c)),
                Some(0) => {}
                Some(_) => ranked.push(c),
            }
        }
        ranked.sort_unstable_by(|&a, &b| row[b as usize].cmp(&row[a as usize]).then(a.cmp(&b)));
        Ok(ranked)
    }

    /// Row-major `(num_images, num_images)` mean *sampled* feature
    /// displacement magnitude per covisible pair (symmetric, `0` where no
    /// sample landed) — the seeded one-sample-per-cluster estimate, not the
    /// neighborhood's exhaustive mean. `None` when constructed without
    /// positions.
    pub fn pair_displacement_magnitude(&self) -> Option<&[f64]> {
        self.displacement.as_ref().map(|t| t.mean.as_slice())
    }

    /// Row-major `(num_images, num_images)` sample counts behind the sampled
    /// displacement tables -- the same sampled member pairs support every
    /// statistic derived from them, so the counts name none of them. `None`
    /// when constructed without positions.
    pub fn pair_displacement_counts(&self) -> Option<&[u32]> {
        self.displacement.as_ref().map(|t| t.count.as_slice())
    }

    /// The sparse displacement-neighborhood substrate (per realized pair:
    /// shared-cluster count + exhaustive mean keypoint displacement magnitude
    /// and vector, with the `nearest` / `farthest` / per-pair queries and
    /// array serialization). `None` when constructed without positions. See
    /// `specs/core/geometry/pose-verification.md`.
    pub fn displacement_neighborhood(&self) -> Option<&DisplacementNeighborhood> {
        self.neighborhood.as_ref()
    }

    /// Lazy iterator of greedy mutually-covisible groups of images (see the
    /// spec's "Seed-group algorithm" for the steps and guarantees). Each
    /// `next()` computes one [`SeedImageGroup`], so a consumer takes as many
    /// groups as it needs and the groups it does not take are never computed.
    pub fn seed_image_groups(&self, params: &SeedImageGroupParams) -> SeedImageGroups<'_> {
        SeedImageGroups {
            covis: self,
            excluded: vec![false; self.num_images],
            params: params.clone(),
        }
    }

    /// One step of the seed-group algorithm against an external exclusion
    /// mask: find the strongest non-excluded edge, greedily extend it, mark
    /// the yielded group excluded, and return it with its images sorted
    /// ascending alongside the founding edge and the group's internal-pair
    /// counts and displacements (see [`SeedImageGroup`]). `None` when the
    /// strongest remaining edge is below `min_shared` (or no edge remains).
    ///
    /// The borrowing [`SeedImageGroups`] iterator and external lazy iterators
    /// (e.g. the Python binding, which cannot hold a Rust borrow) run the
    /// same step.
    ///
    /// # Errors
    ///
    /// [`CovisibilityError::ExcludedMaskLength`] when `excluded` does not
    /// have [`Self::num_images`] entries.
    pub fn next_seed_image_group(
        &self,
        excluded: &mut [bool],
        params: &SeedImageGroupParams,
    ) -> Result<Option<SeedImageGroup>, CovisibilityError> {
        if excluded.len() != self.num_images {
            return Err(CovisibilityError::ExcludedMaskLength {
                len: excluded.len(),
                num_images: self.num_images,
            });
        }
        Ok(self.seed_image_group_step(excluded, params))
    }

    /// [`Self::next_seed_image_group`] on a mask known to have
    /// [`Self::num_images`] entries.
    fn seed_image_group_step(
        &self,
        excluded: &mut [bool],
        params: &SeedImageGroupParams,
    ) -> Option<SeedImageGroup> {
        let n = self.num_images;

        // 1. Strongest remaining edge; strict > with ascending (i, j)
        //    iteration keeps the lexicographically smallest tie.
        let mut best: Option<(u32, usize, usize)> = None;
        for i in 0..n {
            if excluded[i] {
                continue;
            }
            let row = &self.counts[i * n..(i + 1) * n];
            for j in (i + 1)..n {
                if !excluded[j] && best.is_none_or(|(w, _, _)| row[j] > w) {
                    best = Some((row[j], i, j));
                }
            }
        }
        let (w, i, j) = best?;
        if w < params.min_shared {
            return None;
        }
        let mut group: Vec<u32> = vec![i as u32, j as u32];

        // 2. Greedy extension maximizing the *minimum* shared count vs the
        //    group (mutual covisibility, not hub-and-spokes); strict > with
        //    ascending k keeps the smallest tie.
        while group.len() < params.group_size {
            let mut best_k: Option<(u32, usize)> = None;
            for (k, &k_excluded) in excluded.iter().enumerate() {
                if k_excluded || group.iter().any(|&g| g as usize == k) {
                    continue;
                }
                let min_w = group
                    .iter()
                    .map(|&g| self.counts[k * n + g as usize])
                    .min()
                    .expect("group is never empty");
                if best_k.is_none_or(|(w, _)| min_w > w) {
                    best_k = Some((min_w, k));
                }
            }
            match best_k {
                Some((min_w, k)) if min_w >= params.min_shared => group.push(k as u32),
                _ => break,
            }
        }

        // 3. Yield sorted ascending; exclude from all later consideration.
        //    The founding edge rides along: it is the group's maximum-shared
        //    pair (see `SeedImageGroup`) and the scan already knows it.
        group.sort_unstable();
        for &g in &group {
            excluded[g as usize] = true;
        }

        // 4. The group's internal pairs, condensed upper triangle: the same
        //    `a < b` enumeration fills both vectors, so they stay parallel.
        let n_pairs = group.len() * (group.len() - 1) / 2;
        let mut pair_shared = Vec::with_capacity(n_pairs);
        let mut pair_magnitude = self
            .neighborhood
            .as_ref()
            .map(|_| Vec::with_capacity(n_pairs));
        let mut pair_vector = self
            .neighborhood
            .as_ref()
            .map(|_| Vec::with_capacity(n_pairs));
        for (a, &ia) in group.iter().enumerate() {
            for &ib in &group[a + 1..] {
                pair_shared.push(self.counts[ia as usize * n + ib as usize]);
                if let (Some(mags), Some(vecs), Some(nb)) = (
                    pair_magnitude.as_mut(),
                    pair_vector.as_mut(),
                    &self.neighborhood,
                ) {
                    // An unrealized pair shares no accepted cluster, so its
                    // displacement has no keypoints to average: zero. The one
                    // narrowing to the reported `f32` width happens here.
                    // `group` is sorted, so `ia < ib` is the pair's own key
                    // and the vector's orientation needs no adjustment.
                    let (d, [dx, dy]) = nb.pair_means(ia, ib).unwrap_or((0.0, [0.0, 0.0]));
                    mags.push(d as f32);
                    vecs.push([dx as f32, dy as f32]);
                }
            }
        }

        Some(SeedImageGroup {
            images: group,
            seed_pair: (i as u32, j as u32),
            seed_shared: w,
            pair_shared,
            pair_displacement_magnitude: pair_magnitude,
            pair_displacement_vector: pair_vector,
        })
    }
}

/// An `(M, 2)` position array as the `f32` pairs the kernel takes: a
/// standard-layout array is borrowed as `M` consecutive pairs rather than
/// copied. `Err` when it does not have two columns.
fn position_pairs(positions: &Array2<f32>) -> Result<Cow<'_, [[f32; 2]]>, CovisibilityError> {
    let width = positions.ncols();
    if width != 2 {
        return Err(CovisibilityError::PositionsWidth { width });
    }
    Ok(match positions.as_slice() {
        Some(flat) => Cow::Borrowed(flat.as_chunks::<2>().0),
        None => Cow::Owned(positions.rows().into_iter().map(|r| [r[0], r[1]]).collect()),
    })
}

/// Lazy seed-group iterator. Borrows the matrix; the only state is the
/// excluded-image mask (no matrix copy). Each `next()` costs one strongest
/// remaining-edge scan plus the group-extension steps.
pub struct SeedImageGroups<'a> {
    covis: &'a ClusterCovisibility,
    excluded: Vec<bool>,
    params: SeedImageGroupParams,
}

impl Iterator for SeedImageGroups<'_> {
    type Item = SeedImageGroup;

    fn next(&mut self) -> Option<SeedImageGroup> {
        self.covis
            .seed_image_group_step(&mut self.excluded, &self.params)
    }
}

mod displacement;
mod prof;
mod selection;

use displacement::DisplacementTables;
pub use displacement::{DisplacementNeighborhood, MAX_NEIGHBORHOOD_IMAGES};

#[cfg(test)]
mod tests;
