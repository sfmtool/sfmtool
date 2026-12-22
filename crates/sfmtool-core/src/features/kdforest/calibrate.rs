// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Optional `max_leaf_checks` (L_max) precision calibration.
//!
//! Given a sample of queries with their *exact* nearest neighbors (one
//! brute-force pass on a subset), binary-search the smallest `max_leaf_checks`
//! whose measured precision — the fraction of sample queries whose exact NN is
//! the forest's top-1 result — meets a target. This is the narrow slice of the
//! paper's auto-tuning we support: `T`, `D`, and `leaf_size` stay fixed; only
//! the budget is fitted.
//!
//! Specified in `specs/core/features/randomized-kdtree-forest.md`.

use super::distance::ForestScalar;
use super::error::{check_finite, check_rows, KdForestError};
use super::KdForest;
use crate::progress::Progress;

impl<S: ForestScalar> KdForest<S> {
    /// Smallest `max_leaf_checks` reaching `target_precision` on the sample.
    ///
    /// `sample_queries` is a flat `n_queries * dim` array; `exact_nn[i]` is the
    /// true nearest-neighbor index of query `i` (e.g. from a brute-force pass).
    /// `target_precision` is in `[0, 1]`.
    ///
    /// Precision is monotone non-decreasing in the budget, so a binary search
    /// over `[1, n_points]` is valid. This holds despite the inadmissible search
    /// bound: raising only `max_leaf_checks` makes the BBF loop visit a *superset*
    /// of points in the *same* deterministic heap order, and the result set only
    /// improves — so a query's top-1 can never get worse. Returns `n_points` (an
    /// effectively exhaustive budget) if the target is never met.
    ///
    /// Each step of the search runs the whole sample through the forest, the
    /// first at the exhaustive budget, so a large sample over a large corpus is
    /// seconds of work. `progress` gets the count of `pass` steps run, out of
    /// the most the search can take (one plus the bits in `n_points`), and its
    /// cancel flag is read in front of every query.
    ///
    /// # Errors
    ///
    /// [`KdForestError::InvalidInput`] when `sample_queries` does not hold
    /// `exact_nn.len() * dim` values or holds a NaN or infinite coordinate,
    /// `target_precision` is outside `[0, 1]` or NaN, or an entry of `exact_nn`
    /// is not a point of the forest.
    ///
    /// [`KdForestError::Cancelled`] when the flag on `progress` is set.
    pub fn calibrate_max_leaf_checks(
        &self,
        sample_queries: &[S],
        exact_nn: &[u32],
        target_precision: f64,
        progress: &Progress<'_>,
    ) -> Result<usize, KdForestError> {
        let n_queries = exact_nn.len();
        check_rows("sample_queries", sample_queries.len(), n_queries, self.dim)?;
        check_finite("sample_queries", sample_queries)?;
        if !(0.0..=1.0).contains(&target_precision) {
            return Err(KdForestError::invalid(
                "target_precision",
                format!("must be in [0, 1], got {target_precision}"),
            ));
        }
        if let Some(i) = exact_nn.iter().position(|&nn| nn as usize >= self.n_points) {
            return Err(KdForestError::invalid(
                "exact_nn",
                format!(
                    "must hold point indices below {}, but entry {i} is {}",
                    self.n_points, exact_nn[i]
                ),
            ));
        }
        if n_queries == 0 {
            return Ok(1);
        }

        // The first pass, then at most one per halving of `[1, n_points]`.
        let most_passes = 1 + u64::from(usize::BITS - self.n_points.leading_zeros());
        let quiet = progress.silenced();
        let mut passes = 0u64;
        let mut measure = |budget: usize| -> Result<f64, KdForestError> {
            let found = self.search_batch(sample_queries, n_queries, 1, budget, None, &quiet)?;
            let hits = (0..n_queries).filter(|&i| found[i] == exact_nn[i]).count();
            passes += 1;
            progress.count(passes, Some(most_passes), "pass");
            Ok(hits as f64 / n_queries as f64)
        };

        // Binary search the smallest budget whose precision meets the target.
        let mut lo = 1usize;
        let mut hi = self.n_points;
        if measure(hi)? < target_precision {
            progress.set_fraction(1.0);
            return Ok(hi);
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if measure(mid)? >= target_precision {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        progress.set_fraction(1.0);
        Ok(lo)
    }
}
