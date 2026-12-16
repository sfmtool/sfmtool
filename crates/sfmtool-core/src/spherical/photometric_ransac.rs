// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Photometric refinement via per-tile RANSAC subset partition.
//!
//! See `specs/core/spherical/photometric-subsets-ransac.md` for the spec.
//!
//! Operates on a [`PerSphericalTileSourceStack<f32>`]. Returns a primary /
//! secondary cluster partition over the per-`(tile, source)` rows. Inputs:
//!
//! - The pyramid level matching `params.target_patch_size` is read from the
//!   stack (the algorithm errors if no level matches exactly).
//! - The central `params.scoring_patch_size × params.scoring_patch_size`
//!   sub-patch is linearised by `gamma`, has saturated pixels masked out, and
//!   is the unit the RANSAC kernel scores.
//!
//! For each tile, one RANSAC pass picks the primary cluster (largest
//! agreeing subset). A second RANSAC pass over each tile's primary-rejected
//! rows yields the secondary cluster.
//!
//! # Precision
//!
//! Every sum in the kernel is `f32`, as its terms are, which saves a
//! conversion per term and holds twice the lanes per vector instruction of an
//! `f64` sum. The terms are pixel values in u8 units (0-255), validities
//! (whole numbers, 0 or 1 in a stack) and patch-L1 scores bounded by 255. A
//! result is compared with the inlier threshold, a few u8 levels, so it needs
//! to hold well under a tenth of a level.
//!
//! - The per-row mean luminance and the patch-L1 score sum over one scoring
//!   patch, `ss × ss` pixels of `C` channels. They are summed in blocks, a
//!   partial per pixel row and then the partials, which bounds the relative
//!   rounding by about `(ss + ss·C) · 2^-24`: `10^-4` of a level at the
//!   default `ss = 2` and under `0.01` of a level at a 128-pixel scoring
//!   patch. The bound grows in proportion to `ss`, which no parameter caps
//!   (the largest level is the rig's patch size): under `0.04` of a level
//!   at 512 pixels. The validity sums add whole numbers, so they are exact.
//! - The consensus patch averages the `subset_size` rows of one hypothesis,
//!   a few terms. The mean inlier score averages at most the rows of one
//!   tile, one per source, and only breaks ties between hypotheses with the
//!   same inlier count; its `n · 2^-24` bound is `0.002` of a level at 100
//!   sources.
//!
//! The medians (the below-sampling fallback and the luminance MADs) widen to
//! `f64` only because [`median_in_place`], the crate's one median, takes
//! `f64`; an `f32` widens to `f64` exactly, so the widening rounds nothing.
//!
//! On the seoul_bull and kerry_park ground-truth stacks, 480 parameter
//! combinations (pyramid levels from 2 to 128 pixels, scoring patches up to
//! the full level, `gamma` 1 and 2.2, `subset_size` 2 and 3, thresholds 4 and
//! 8) gave the same masks and counts as `f64` accumulators, and luminance
//! MADs within `10^-4` of a level of theirs.

use std::collections::HashSet;

use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;

use crate::numeric::median_in_place;
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Progress};
use crate::spherical::per_tile_source_stack::{PatchPixel, PerSphericalTileSourceStack};

/// Tuning knobs; defaults match the spec's recommendations.
#[derive(Debug, Clone)]
pub struct RansacPhotometricParams {
    /// Residual threshold (u8 luminance units) separating inliers from
    /// outliers in the patch-L1 score.
    pub inlier_threshold: f32,
    /// Decoding gamma applied to each pixel (`linear = 255 * (p/255)^gamma`)
    /// before mean-luminance and patch-L1 reductions. Held fixed.
    pub gamma: f32,
    /// Side length of patches read from the pyramid; the algorithm picks the
    /// level whose patch side equals this exactly, otherwise errors.
    pub target_patch_size: u32,
    /// Side length of the centred sub-patch the scorer operates on.
    pub scoring_patch_size: u32,
    /// RANSAC minimal subset size `m`. Recommended default 2.
    pub subset_size: u32,
    /// Cap on candidate subsets per tile when `C(K, m) > max_subsets`.
    pub max_subsets_per_tile: u32,
    /// Tiles with fewer contributors than this are skipped.
    pub min_inliers: u32,
    /// Per-channel u8 cutoff above which a pixel is treated as saturated;
    /// pixels at or above this value have their working validity zeroed.
    pub saturation_threshold: u8,
    /// RNG seed for reproducible subset sampling.
    pub seed: u64,
    /// Added to the local tile index before deriving per-tile RNG state, in
    /// both the primary and secondary RANSAC passes. The monolithic path
    /// leaves this 0; the tile-batched path sets it to the batch's starting
    /// global tile index so the per-tile RNG streams match the monolithic
    /// run regardless of batch size.
    pub tile_index_base: usize,
}

impl Default for RansacPhotometricParams {
    fn default() -> Self {
        Self {
            inlier_threshold: 8.0,
            gamma: 1.0,
            target_patch_size: 4,
            scoring_patch_size: 2,
            subset_size: 2,
            max_subsets_per_tile: 64,
            min_inliers: 2,
            saturation_threshold: 254,
            seed: 0,
            tile_index_base: 0,
        }
    }
}

/// Output of [`refine_photometric_ransac`]; arrays match spec shapes.
#[derive(Debug, Clone)]
pub struct RansacPhotometricOutput {
    /// Per-row primary-cluster flag. Length `total_contrib_rows`.
    pub primary_mask: Vec<bool>,
    /// Per-row secondary-cluster flag (largest agreeing subset within the
    /// primary's complement). Length `total_contrib_rows`.
    pub secondary_mask: Vec<bool>,
    /// Per-tile primary cluster size (0 for skipped tiles).
    pub tile_primary_count: Vec<i32>,
    /// Per-tile secondary cluster size (0 where there's no runner-up).
    pub tile_secondary_count: Vec<i32>,
    /// Median Absolute Deviation of `row_lum` over each tile's primary
    /// cluster, NaN where `tile_primary_count < min_inliers`.
    pub tile_primary_lum_mad: Vec<f32>,
    /// Same MAD over each tile's secondary cluster; NaN where
    /// `tile_secondary_count < min_inliers`.
    pub tile_secondary_lum_mad: Vec<f32>,
}

/// Errors from [`refine_photometric_ransac`].
#[derive(Debug, Clone, PartialEq)]
pub enum RansacPhotometricError {
    /// The caller asked the refinement to stop, and it did.
    Cancelled,
    /// No pyramid level has patch side equal to `target_patch_size`. Caller
    /// must build a stack whose pyramid contains the requested level.
    NoMatchingLevel {
        target_patch_size: u32,
        available: Vec<u32>,
    },
    /// `scoring_patch_size` violates one of:
    /// `2 <= scoring <= target`, `scoring` even, or `(target - scoring)` even.
    InvalidScoringPatchSize { target: u32, scoring: u32 },
    /// `subset_size < 2`. Subset sampling only has meaning for `m >= 2`.
    SubsetSizeOutOfRange { subset_size: u32 },
    /// Catch-all for invalid params.
    InvalidParam(String),
}

impl std::fmt::Display for RansacPhotometricError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("the refinement was asked to stop before it finished"),
            Self::NoMatchingLevel {
                target_patch_size,
                available,
            } => write!(
                f,
                "no pyramid level has patch side equal to {target_patch_size}; \
                 available level sides: {available:?}"
            ),
            Self::InvalidScoringPatchSize { target, scoring } => write!(
                f,
                "scoring_patch_size {scoring} invalid for target_patch_size {target}: \
                 must be even, 2 <= scoring <= target, and (target - scoring) even"
            ),
            Self::SubsetSizeOutOfRange { subset_size } => {
                write!(f, "subset_size {subset_size} must be at least 2")
            }
            Self::InvalidParam(msg) => write!(f, "invalid parameter: {msg}"),
        }
    }
}

impl std::error::Error for RansacPhotometricError {}

impl From<Cancelled> for RansacPhotometricError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// Refine photometric agreement on `stack` per the spec.
///
/// Picks the pyramid level whose patch side equals
/// `params.target_patch_size` exactly; reads patches and valid masks from
/// that level; runs one per-tile primary RANSAC pass and one secondary
/// RANSAC pass over the primary-rejected rows.
///
/// Generic over the stack's storage type. For non-f32 storage (u8, f16) the
/// chosen pyramid level is converted to f32 once via [`PatchPixel::as_f32`]
/// before the prep loop. That intermediate buffer is sized only to the
/// chosen level (typically `target_patch_size = 4`), so it is small even at
/// large `total_contrib_rows`.
///
/// `progress` receives a `primary RANSAC` phase and then a `secondary RANSAC`
/// phase, each with a count of `tiles` done about every hundredth of the way
/// through, and is polled for cancellation every 4096 rows of the per-row
/// scoring patches and before each tile of the two passes.
///
/// # Errors
///
/// [`RansacPhotometricError::Cancelled`] when `progress` was cancelled before
/// every tile was refined; the other [`RansacPhotometricError`]s, before any
/// work, when `params` is invalid or names a level `stack` does not have.
pub fn refine_photometric_ransac<T: PatchPixel>(
    stack: &PerSphericalTileSourceStack<T>,
    params: &RansacPhotometricParams,
    progress: &Progress<'_>,
) -> Result<RansacPhotometricOutput, RansacPhotometricError> {
    validate_params(params)?;

    // ── Pick the pyramid level matching target_patch_size ────────────────
    let pyramid_levels = stack.pyramid_levels() as usize;
    let mut chosen_level: Option<usize> = None;
    let mut available = Vec::with_capacity(pyramid_levels);
    for l in 0..pyramid_levels {
        let s = stack.level(l).size;
        available.push(s);
        if s == params.target_patch_size {
            chosen_level = Some(l);
        }
    }
    let level = chosen_level.ok_or(RansacPhotometricError::NoMatchingLevel {
        target_patch_size: params.target_patch_size,
        available,
    })?;

    // ── Pull flat layout out of the stack ────────────────────────────────
    let s = stack.level(level).size as usize;
    let c = stack.channels() as usize;
    let r_total = stack.total_contrib_rows();
    let n_tiles = stack.n_tiles();
    let patches_raw = stack.level_patches(level); // [R * s * s * C], T
    let valid = stack.level_valid(level); // [R * s * s], strictly {0, 1}
    let tile_offsets = stack.tile_offsets();

    // Convert the chosen level's patches to f32 once. The buffer is sized to
    // the RANSAC target level (`target_patch_size = 4` by default), so it is
    // small even when level 0 would be huge.
    let patches_f32: Vec<f32> = patches_raw.iter().map(|p| p.as_f32()).collect();

    refine_flat(
        &patches_f32,
        valid,
        tile_offsets,
        s as u32,
        c as u32,
        n_tiles,
        r_total,
        params,
        progress,
    )
}

/// Lower-level entry point that runs the algorithm against pre-flattened
/// row-major buffers; used by the unit tests to construct exact inputs.
///
/// `patches` is `[R * s * s * C]` and `valid` is `[R * s * s]` where
/// `R = tile_offsets[n_tiles]`. `progress` is reported to and polled as by
/// [`refine_photometric_ransac`].
#[allow(clippy::too_many_arguments)]
pub fn refine_photometric_ransac_flat(
    patches: &[f32],
    valid: &[u8],
    tile_offsets: &[u32],
    target_patch_size: u32,
    channels: u32,
    n_tiles: usize,
    params: &RansacPhotometricParams,
    progress: &Progress<'_>,
) -> Result<RansacPhotometricOutput, RansacPhotometricError> {
    validate_params(params)?;
    if params.target_patch_size != target_patch_size {
        return Err(RansacPhotometricError::NoMatchingLevel {
            target_patch_size: params.target_patch_size,
            available: vec![target_patch_size],
        });
    }
    let r_total = if tile_offsets.is_empty() {
        0
    } else {
        tile_offsets[n_tiles] as usize
    };
    refine_flat(
        patches,
        valid,
        tile_offsets,
        target_patch_size,
        channels,
        n_tiles,
        r_total,
        params,
        progress,
    )
}

fn validate_params(params: &RansacPhotometricParams) -> Result<(), RansacPhotometricError> {
    if params.subset_size < 2 {
        return Err(RansacPhotometricError::SubsetSizeOutOfRange {
            subset_size: params.subset_size,
        });
    }
    let target = params.target_patch_size;
    let scoring = params.scoring_patch_size;
    if !target.is_power_of_two() || target < 2 {
        return Err(RansacPhotometricError::InvalidParam(format!(
            "target_patch_size {target} must be a power of two >= 2"
        )));
    }
    if scoring < 2
        || scoring > target
        || !scoring.is_multiple_of(2)
        || !(target - scoring).is_multiple_of(2)
    {
        return Err(RansacPhotometricError::InvalidScoringPatchSize { target, scoring });
    }
    if params.min_inliers < 1 {
        return Err(RansacPhotometricError::InvalidParam(
            "min_inliers must be >= 1".into(),
        ));
    }
    if params.gamma <= 0.0 || !params.gamma.is_finite() {
        return Err(RansacPhotometricError::InvalidParam(format!(
            "gamma must be a positive finite number; got {}",
            params.gamma
        )));
    }
    if params.inlier_threshold < 0.0 {
        return Err(RansacPhotometricError::InvalidParam(format!(
            "inlier_threshold must be >= 0; got {}",
            params.inlier_threshold
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn refine_flat(
    patches: &[f32],
    valid: &[u8],
    tile_offsets: &[u32],
    target_patch_size: u32,
    channels: u32,
    n_tiles: usize,
    r_total: usize,
    params: &RansacPhotometricParams,
    progress: &Progress<'_>,
) -> Result<RansacPhotometricOutput, RansacPhotometricError> {
    let s = target_patch_size as usize;
    let ss = params.scoring_patch_size as usize;
    let c = channels as usize;
    let half_diff = (s - ss) / 2;
    let pixel_count_ss = ss * ss;
    let row_patch_stride = pixel_count_ss * c;
    let row_valid_stride = pixel_count_ss;

    // Sanity-check buffer lengths.
    let expected_patches_len = r_total * s * s * c;
    let expected_valid_len = r_total * s * s;
    if patches.len() != expected_patches_len {
        return Err(RansacPhotometricError::InvalidParam(format!(
            "patches buffer length {} != expected R*s*s*C = {}",
            patches.len(),
            expected_patches_len
        )));
    }
    if valid.len() != expected_valid_len {
        return Err(RansacPhotometricError::InvalidParam(format!(
            "valid buffer length {} != expected R*s*s = {}",
            valid.len(),
            expected_valid_len
        )));
    }
    if tile_offsets.len() != n_tiles + 1 {
        return Err(RansacPhotometricError::InvalidParam(format!(
            "tile_offsets length {} != n_tiles + 1 = {}",
            tile_offsets.len(),
            n_tiles + 1
        )));
    }

    // ── Per-row scoring patch + mean luminance (once) ────────────────────
    let mut row_patch = vec![0.0f32; r_total * row_patch_stride];
    let mut centre_v = vec![0.0f32; r_total * row_valid_stride];
    let mut row_lum = vec![0.0f32; r_total];
    let sat_thresh = params.saturation_threshold as f32;
    let gamma = params.gamma;
    let gamma_is_one = (gamma - 1.0).abs() < 1e-6;

    #[allow(clippy::needless_range_loop)]
    for r in 0..r_total {
        if r.is_multiple_of(4096) {
            progress.check_cancel()?;
        }
        let p_in_base = r * s * s * c;
        let v_in_base = r * s * s;
        let p_out_base = r * row_patch_stride;
        let v_out_base = r * row_valid_stride;
        // Blocked sums (see the module docs § "Precision"): one partial per
        // pixel row of the scoring patch, then the partials.
        let mut sum = 0.0f32;
        let mut denom = 0.0f32;
        for vi in 0..ss {
            let mut row_sum = 0.0f32;
            let mut row_denom = 0.0f32;
            for ui in 0..ss {
                let v_in = vi + half_diff;
                let u_in = ui + half_diff;
                let v_value = valid[v_in_base + v_in * s + u_in] as f32;
                // Saturation: zero working validity iff any channel is at or
                // above the threshold.
                let mut max_chan = 0.0f32;
                for ch in 0..c {
                    let pix = patches[p_in_base + (v_in * s + u_in) * c + ch];
                    if pix > max_chan {
                        max_chan = pix;
                    }
                }
                let v_after = if max_chan >= sat_thresh { 0.0 } else { v_value };
                let v_out_idx = v_out_base + vi * ss + ui;
                centre_v[v_out_idx] = v_after;
                for ch in 0..c {
                    let raw = patches[p_in_base + (v_in * s + u_in) * c + ch];
                    let linearised = if gamma_is_one {
                        raw
                    } else {
                        255.0 * (raw / 255.0).powf(gamma)
                    };
                    row_patch[p_out_base + (vi * ss + ui) * c + ch] = linearised;
                    row_sum += linearised * v_after;
                }
                row_denom += v_after * c as f32;
            }
            sum += row_sum;
            denom += row_denom;
        }
        row_lum[r] = sum / denom.max(1.0);
    }

    let min_inliers = params.min_inliers as usize;

    // Primary cluster: one per-tile RANSAC pass.
    let primary_progress = progress.phase("primary RANSAC");
    let primary_mask = run_per_tile_ransac(
        &row_patch,
        &centre_v,
        tile_offsets,
        n_tiles,
        ss,
        c,
        params.inlier_threshold,
        params.subset_size as usize,
        params.max_subsets_per_tile as usize,
        min_inliers,
        params.seed,
        params.tile_index_base,
        r_total,
        &primary_progress,
    );
    drop(primary_progress);
    progress.check_cancel()?;

    // Secondary cluster: RANSAC over each tile's primary-rejected rows.
    let secondary_progress = progress.phase("secondary RANSAC");
    let secondary_mask = run_secondary_ransac(
        &row_patch,
        &centre_v,
        tile_offsets,
        &primary_mask,
        n_tiles,
        ss,
        c,
        params.inlier_threshold,
        params.subset_size as usize,
        params.max_subsets_per_tile as usize,
        min_inliers,
        params.seed,
        params.tile_index_base,
        r_total,
        &secondary_progress,
    );
    drop(secondary_progress);
    progress.check_cancel()?;

    // Per-tile counts and lum-MADs.
    let mut tile_primary_count = vec![0i32; n_tiles];
    let mut tile_secondary_count = vec![0i32; n_tiles];
    for t in 0..n_tiles {
        let a = tile_offsets[t] as usize;
        let b = tile_offsets[t + 1] as usize;
        for r in a..b {
            if primary_mask[r] {
                tile_primary_count[t] += 1;
            }
            if secondary_mask[r] {
                tile_secondary_count[t] += 1;
            }
        }
    }
    let tile_primary_lum_mad =
        compute_tile_lum_mad(&row_lum, tile_offsets, &primary_mask, n_tiles, min_inliers);
    let tile_secondary_lum_mad = compute_tile_lum_mad(
        &row_lum,
        tile_offsets,
        &secondary_mask,
        n_tiles,
        min_inliers,
    );

    Ok(RansacPhotometricOutput {
        primary_mask,
        secondary_mask,
        tile_primary_count,
        tile_secondary_count,
        tile_primary_lum_mad,
        tile_secondary_lum_mad,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_per_tile_ransac(
    row_patch_corrected: &[f32],
    centre_v: &[f32],
    tile_offsets: &[u32],
    n_tiles: usize,
    ss: usize,
    c: usize,
    threshold: f32,
    subset_size: usize,
    max_subsets: usize,
    min_inliers: usize,
    seed: u64,
    tile_index_base: usize,
    r_total: usize,
    progress: &Progress<'_>,
) -> Vec<bool> {
    let row_patch_stride = ss * ss * c;
    let row_valid_stride = ss * ss;
    let tile = |t: usize| {
        let a = tile_offsets[t] as usize;
        let b = tile_offsets[t + 1] as usize;
        let k = b - a;
        if k < min_inliers {
            return vec![false; k];
        }
        let row_patch = &row_patch_corrected[a * row_patch_stride..b * row_patch_stride];
        let valid_pp = &centre_v[a * row_valid_stride..b * row_valid_stride];
        let g = (tile_index_base + t) as u64;
        let mut rng = StdRng::seed_from_u64(seed.rotate_left(32) ^ g);
        ransac_cluster_for_tile(
            row_patch,
            valid_pp,
            k,
            ss,
            c,
            threshold,
            subset_size,
            max_subsets,
            &mut rng,
        )
    };
    let counter = PatchCounter::new(n_tiles, "tiles", progress);
    let per_tile: Vec<Vec<bool>> = (0..n_tiles)
        .into_par_iter()
        .map(|t| {
            // A cancelled pass leaves the tile's rows out; the caller checks
            // the flag after the pass and returns the cancel.
            if progress.is_cancelled() {
                return Vec::new();
            }
            let mask = tile(t);
            counter.finished();
            mask
        })
        .collect();
    let mut out = Vec::with_capacity(r_total);
    for v in per_tile {
        out.extend(v);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_secondary_ransac(
    row_patch_corrected: &[f32],
    centre_v: &[f32],
    tile_offsets: &[u32],
    primary_mask: &[bool],
    n_tiles: usize,
    ss: usize,
    c: usize,
    threshold: f32,
    subset_size: usize,
    max_subsets: usize,
    min_inliers: usize,
    seed: u64,
    tile_index_base: usize,
    r_total: usize,
    progress: &Progress<'_>,
) -> Vec<bool> {
    let row_patch_stride = ss * ss * c;
    let row_valid_stride = ss * ss;
    let tile = |t: usize| {
        let a = tile_offsets[t] as usize;
        let b = tile_offsets[t + 1] as usize;
        let mut rejected_local: Vec<usize> = Vec::with_capacity(b - a);
        for (i, r) in (a..b).enumerate() {
            if !primary_mask[r] {
                rejected_local.push(i);
            }
        }
        if rejected_local.len() < min_inliers {
            return Vec::new();
        }
        // Slice out the primary-rejected sub-stack.
        let mut sub_patches: Vec<f32> = Vec::with_capacity(rejected_local.len() * row_patch_stride);
        let mut sub_valid: Vec<f32> = Vec::with_capacity(rejected_local.len() * row_valid_stride);
        for &local_i in &rejected_local {
            let p_base = (a + local_i) * row_patch_stride;
            let v_base = (a + local_i) * row_valid_stride;
            sub_patches.extend_from_slice(&row_patch_corrected[p_base..p_base + row_patch_stride]);
            sub_valid.extend_from_slice(&centre_v[v_base..v_base + row_valid_stride]);
        }
        let g = (tile_index_base + t) as u64;
        let mut rng =
            StdRng::seed_from_u64(seed.rotate_left(32) ^ (g.wrapping_add(0xA5A5_A5A5_A5A5_A5A5)));
        let sub_mask = ransac_cluster_for_tile(
            &sub_patches,
            &sub_valid,
            rejected_local.len(),
            ss,
            c,
            threshold,
            subset_size,
            max_subsets,
            &mut rng,
        );
        let mut out = Vec::with_capacity(rejected_local.len());
        for (i, &m) in rejected_local.iter().zip(&sub_mask) {
            out.push((a + i, m));
        }
        out
    };
    let counter = PatchCounter::new(n_tiles, "tiles", progress);
    let per_tile: Vec<Vec<(usize, bool)>> = (0..n_tiles)
        .into_par_iter()
        .map(|t| {
            if progress.is_cancelled() {
                return Vec::new();
            }
            let rows = tile(t);
            counter.finished();
            rows
        })
        .collect();
    let mut secondary_mask = vec![false; r_total];
    for v in per_tile {
        for (r, m) in v {
            if m {
                secondary_mask[r] = true;
            }
        }
    }
    secondary_mask
}

#[allow(clippy::too_many_arguments)]
fn ransac_cluster_for_tile(
    row_patch: &[f32], // [k * ss * ss * c]
    valid_pp: &[f32],  // [k * ss * ss]
    k: usize,
    ss: usize,
    c: usize,
    threshold: f32,
    subset_size: usize,
    max_subsets: usize,
    rng: &mut StdRng,
) -> Vec<bool> {
    if k == 0 {
        return Vec::new();
    }
    let pixel_count = ss * ss;
    let row_patch_stride = pixel_count * c;

    // Below-sampling fallback: per-pixel-channel median + threshold.
    if k <= subset_size {
        let med = per_pixel_median(row_patch, k, ss, c);
        let mut out = vec![false; k];
        for i in 0..k {
            let score = patch_l1_score(
                &row_patch[i * row_patch_stride..(i + 1) * row_patch_stride],
                &valid_pp[i * pixel_count..(i + 1) * pixel_count],
                &med,
                ss,
                c,
            );
            out[i] = score <= threshold;
        }
        return out;
    }

    // Build the candidate subset list — exhaustive when feasible.
    let n_combos = comb(k, subset_size);
    let candidates: Vec<Vec<usize>> = if n_combos <= max_subsets {
        enumerate_combinations(k, subset_size)
    } else {
        sample_combinations(rng, k, subset_size, max_subsets)
    };

    let mut best_count: i64 = -1;
    let mut best_score = f32::INFINITY;
    let mut best_inliers: Option<Vec<bool>> = None;

    let mut hyp = vec![0.0f32; row_patch_stride];
    let mut scores = vec![0.0f32; k];
    let mut inliers = vec![false; k];

    for idx_set in candidates {
        consensus_patch(row_patch, valid_pp, &idx_set, ss, c, &mut hyp);
        for i in 0..k {
            scores[i] = patch_l1_score(
                &row_patch[i * row_patch_stride..(i + 1) * row_patch_stride],
                &valid_pp[i * pixel_count..(i + 1) * pixel_count],
                &hyp,
                ss,
                c,
            );
            inliers[i] = scores[i] <= threshold;
        }
        let n_in = inliers.iter().filter(|&&x| x).count() as i64;
        let mean_in_score = if n_in > 0 {
            let mut s_sum = 0.0f32;
            for i in 0..k {
                if inliers[i] {
                    s_sum += scores[i];
                }
            }
            s_sum / n_in as f32
        } else {
            f32::INFINITY
        };
        if n_in > best_count {
            best_count = n_in;
            best_score = mean_in_score;
            best_inliers = Some(inliers.clone());
        } else if n_in == best_count && n_in > 0 && mean_in_score < best_score {
            best_score = mean_in_score;
            best_inliers = Some(inliers.clone());
        }
    }
    best_inliers.unwrap_or_else(|| vec![false; k])
}

/// Per-pixel-channel median across `k` rows (no validity weighting; matches
/// the spec's median-fallback definition).
///
/// The median is [`median_in_place`], the crate's only one, over an `f64`
/// scratch reused across pixels — `k` is at most `subset_size` here, so the
/// widening costs a conversion per sample and buys the defined total order.
/// The rows are finite (a gain times a bounded pixel value), so the NaN rule
/// does not bind; what it replaces is the old
/// `partial_cmp().unwrap_or(Equal)`, which is not a total order and left the
/// result unspecified if one ever appeared.
fn per_pixel_median(row_patch: &[f32], k: usize, ss: usize, c: usize) -> Vec<f32> {
    let pixel_count = ss * ss * c;
    let mut out = vec![0.0f32; pixel_count];
    let mut buf: Vec<f64> = vec![0.0; k];
    for p in 0..pixel_count {
        for (i, b) in buf.iter_mut().enumerate() {
            *b = row_patch[i * pixel_count + p] as f64;
        }
        out[p] = median_in_place(&mut buf) as f32;
    }
    out
}

/// Validity-weighted per-pixel-per-channel mean over the indexed subset of
/// rows, written into `out`. Per-pixel `Σ_i row[i,p,c] * v[i,p] / max(Σ_i
/// v[i,p], 1e-3)`.
fn consensus_patch(
    row_patch: &[f32],
    valid_pp: &[f32],
    idx_set: &[usize],
    ss: usize,
    c: usize,
    out: &mut [f32],
) {
    let pixel_count = ss * ss;
    for p in 0..pixel_count {
        let mut denom = 0.0f32;
        for &i in idx_set {
            denom += valid_pp[i * pixel_count + p];
        }
        let denom = denom.max(1e-3);
        for ch in 0..c {
            let mut num = 0.0f32;
            for &i in idx_set {
                num += row_patch[i * pixel_count * c + p * c + ch] * valid_pp[i * pixel_count + p];
            }
            out[p * c + ch] = num / denom;
        }
    }
}

/// L1-mean residual of one row against `hyp`, validity-weighted.
///
/// Returns `f32::INFINITY` when the row's working validity is identically
/// zero — a fully-masked row carries no information, so it cannot
/// "agree" with any consensus hypothesis. Without this guard the spec's
/// `num / max(denom, 1.0)` formula returns 0 for such rows (because
/// `num` is also 0), which would make every fully-masked row a
/// gain-collapsing inlier in every tile.
fn patch_l1_score(row: &[f32], valid_row: &[f32], hyp: &[f32], ss: usize, c: usize) -> f32 {
    // Blocked sums (see the module docs § "Precision"): one partial per pixel
    // row of the scoring patch, then the partials.
    let mut num = 0.0f32;
    let mut denom = 0.0f32;
    for vi in 0..ss {
        let mut row_num = 0.0f32;
        let mut row_denom = 0.0f32;
        for p in vi * ss..(vi + 1) * ss {
            let v = valid_row[p];
            row_denom += v;
            let mut chan_sum = 0.0f32;
            for ch in 0..c {
                chan_sum += (row[p * c + ch] - hyp[p * c + ch]).abs();
            }
            row_num += chan_sum * v;
        }
        num += row_num;
        denom += row_denom;
    }
    if denom <= 0.0 {
        return f32::INFINITY;
    }
    num / (denom * c as f32)
}

fn enumerate_combinations(n: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut buf = Vec::with_capacity(k);
    fn rec(n: usize, k: usize, start: usize, buf: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if buf.len() == k {
            out.push(buf.clone());
            return;
        }
        let remaining = k - buf.len();
        let upper = n.saturating_sub(remaining);
        for i in start..=upper {
            buf.push(i);
            rec(n, k, i + 1, buf, out);
            buf.pop();
        }
    }
    rec(n, k, 0, &mut buf, &mut out);
    out
}

fn sample_combinations(rng: &mut StdRng, n: usize, k: usize, count: usize) -> Vec<Vec<usize>> {
    let mut seen: HashSet<Vec<usize>> = HashSet::with_capacity(count);
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(count);
    let max_attempts = count.saturating_mul(8).max(64);
    let mut attempts = 0usize;
    while out.len() < count && attempts < max_attempts {
        attempts += 1;
        let mut idx: Vec<usize> = rand::seq::index::sample(rng, n, k).into_vec();
        idx.sort_unstable();
        if seen.insert(idx.clone()) {
            out.push(idx);
        }
    }
    out
}

fn comb(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut result: u128 = 1;
    for i in 0..k {
        result = result * (n - i) as u128 / (i as u128 + 1);
    }
    if result > usize::MAX as u128 {
        usize::MAX
    } else {
        result as usize
    }
}

fn compute_tile_lum_mad(
    row_lum_corrected: &[f32],
    tile_offsets: &[u32],
    mask: &[bool],
    n_tiles: usize,
    min_inliers: usize,
) -> Vec<f32> {
    let mut out = vec![f32::NAN; n_tiles];
    for t in 0..n_tiles {
        let a = tile_offsets[t] as usize;
        let b = tile_offsets[t + 1] as usize;
        let mut vals: Vec<f32> = Vec::new();
        for r in a..b {
            if mask[r] {
                vals.push(row_lum_corrected[r]);
            }
        }
        if vals.len() >= min_inliers {
            out[t] = mad(&vals);
        }
    }
    out
}

/// Median absolute deviation of `values` from their median; `NaN` when empty.
///
/// Both medians are [`median_in_place`] over an `f64` scratch. The deviations
/// are taken in `f32`, as the values are.
fn mad(values: &[f32]) -> f32 {
    let mut scratch: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    let median = median_in_place(&mut scratch) as f32;
    for (s, &v) in scratch.iter_mut().zip(values) {
        *s = f64::from((v - median).abs());
    }
    median_in_place(&mut scratch) as f32
}

#[cfg(test)]
mod tests;
