// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! How an op that loads its own photographs reads them from the workspace's
//! cache, and the phases such a run reports beside its kernel's.

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::workspace::cache::ReadViews;
use sfmtool_core::SfmrReconstruction;
use sfmtool_progress::{progress_note, Progress};

use crate::context::OpContext;
use crate::error::OpError;

/// The views of `recon` with the photographs of `images`, from the cache of
/// `ctx`, under the phase `decode images`. The phase counts the `images`, and its
/// note says how many photographs were read from disk and how many the cache
/// already had, and how full the cache is afterwards.
///
/// It decodes in parallel, so it is not for a call from inside a parallel loop.
///
/// # Errors
///
/// [`OpError::Cancelled`], or [`OpError::WorkspaceCache`] for a photograph that
/// cannot be read or is not its camera's size, and for a cache that does not
/// serve `recon`. The phase then has no note.
pub(crate) fn read_views(
    ctx: &OpContext<'_>,
    recon: &SfmrReconstruction,
    images: &[usize],
    progress: &Progress<'_>,
) -> Result<ReadViews, OpError> {
    let mut phase = progress.phase("decode images");
    let read = ctx.cache.read_views(recon, images, &phase)?;
    let occupancy = ctx.cache.stats().photographs.occupancy();
    progress_note!(phase, "{}, {occupancy}", read.tally());
    Ok(read)
}

/// The phase `read regions` after a kernel call, whose note says how the
/// call's reads reached their pixels.
pub(crate) fn note_region_reads(pool: &RegionPool, progress: &Progress<'_>) {
    let mut phase = progress.phase("read regions");
    progress_note!(phase, "{}", pool.stats());
}
