// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The error the in-memory forest returns, and the input checks that raise it.
//!
//! The file-backed forest makes the same checks through the same functions,
//! and carries what they raise as [`KdfError::InvalidQuery`].

use super::distance::ForestScalar;
use super::{KdfError, MAX_NEIGHBORS};
use crate::progress::Cancelled;

/// Why a [`KdForest`](super::KdForest) was not built or gave no answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KdForestError {
    /// An argument, or a field of
    /// [`KdForestParams`](super::KdForestParams), that the call cannot use.
    /// `name` is the argument or field.
    InvalidInput { name: &'static str, reason: String },
    /// The cancel flag of the call's `progress` was set.
    Cancelled,
}

impl KdForestError {
    pub(super) fn invalid(name: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidInput {
            name,
            reason: reason.into(),
        }
    }
}

impl std::fmt::Display for KdForestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput { name, reason } => write!(f, "{name} {reason}"),
            Self::Cancelled => Cancelled.fmt(f),
        }
    }
}

impl std::error::Error for KdForestError {}

impl From<Cancelled> for KdForestError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl From<KdForestError> for KdfError {
    fn from(error: KdForestError) -> Self {
        match error {
            KdForestError::InvalidInput { .. } => Self::InvalidQuery(error.to_string()),
            KdForestError::Cancelled => Self::Cancelled(Cancelled),
        }
    }
}

/// Check that a flat row-major array of `len` values holds `rows` rows of
/// `dim` values.
pub(super) fn check_rows(
    name: &'static str,
    len: usize,
    rows: usize,
    dim: usize,
) -> Result<(), KdForestError> {
    if rows.checked_mul(dim) == Some(len) {
        return Ok(());
    }
    Err(KdForestError::invalid(
        name,
        format!("must hold {rows} rows of {dim} values, got {len} values"),
    ))
}

/// Check that every coordinate is finite. A `u8` array costs nothing.
pub(super) fn check_finite<S: ForestScalar>(
    name: &'static str,
    values: &[S],
) -> Result<(), KdForestError> {
    match S::first_non_finite(values) {
        None => Ok(()),
        Some(i) => Err(KdForestError::invalid(
            name,
            format!("must be finite, but value {i} is {}", values[i].to_f64()),
        )),
    }
}

/// Check that a distance cutoff is not negative and not NaN; infinity is no
/// cutoff.
pub(super) fn check_max_dist(max_dist: Option<f32>) -> Result<(), KdForestError> {
    match max_dist {
        Some(v) if v.is_nan() || v < 0.0 => Err(KdForestError::invalid(
            "max_dist",
            format!("must be at least 0 and not NaN, got {v}"),
        )),
        _ => Ok(()),
    }
}

/// The checks on one query.
pub(super) fn check_query<S: ForestScalar>(
    query: &[S],
    dim: usize,
    max_dist: Option<f32>,
) -> Result<(), KdForestError> {
    check_rows("query", query.len(), 1, dim)?;
    check_finite("query", query)?;
    check_max_dist(max_dist)
}

/// The checks on a batch of queries, made once in front of the searches.
pub(super) fn check_queries<S: ForestScalar>(
    queries: &[S],
    n_queries: usize,
    dim: usize,
    max_dist: Option<f32>,
) -> Result<(), KdForestError> {
    check_rows("queries", queries.len(), n_queries, dim)?;
    check_finite("queries", queries)?;
    check_max_dist(max_dist)
}

/// Check that `order` is a permutation of `0..n_queries`.
pub(super) fn check_order(order: &[u32], n_queries: usize) -> Result<(), KdForestError> {
    let refuse = |what: String| {
        Err(KdForestError::invalid(
            "order",
            format!("must be a permutation of 0..{n_queries}, but {what}"),
        ))
    };
    if order.len() != n_queries {
        return refuse(format!("has {} entries", order.len()));
    }
    let mut seen = vec![false; n_queries];
    for (at, &row) in order.iter().enumerate() {
        match seen.get_mut(row as usize) {
            None => return refuse(format!("entry {at} is {row}")),
            Some(seen) if *seen => return refuse(format!("entry {at} repeats {row}")),
            Some(seen) => *seen = true,
        }
    }
    Ok(())
}

/// The `n_queries * k` index and squared-distance tables a batch fills, all
/// padding, or an error naming `k` when it is more than [`MAX_NEIGHBORS`] or
/// the tables cannot be allocated.
pub(super) fn padded_tables(
    n_queries: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<f32>), KdForestError> {
    if k > MAX_NEIGHBORS {
        return Err(KdForestError::invalid(
            "k",
            format!("must be at most {MAX_NEIGHBORS}, got {k}"),
        ));
    }
    let too_large = || {
        KdForestError::invalid(
            "k",
            format!("is too large: {n_queries} rows of {k} neighbours cannot be allocated"),
        )
    };
    let len = n_queries.checked_mul(k).ok_or_else(too_large)?;
    let mut indices = Vec::new();
    let mut distances = Vec::new();
    indices.try_reserve_exact(len).map_err(|_| too_large())?;
    distances.try_reserve_exact(len).map_err(|_| too_large())?;
    indices.resize(len, u32::MAX);
    distances.resize(len, f32::INFINITY);
    Ok((indices, distances))
}
