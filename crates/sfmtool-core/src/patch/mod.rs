// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Patch clouds: point-patch storage and normal refinement, and the patch
//! normal a refined cluster's cell displacements give once poses exist.

pub mod blur_matched;
pub(crate) mod cell_plane_fit;
pub mod cell_plane_normals;
pub(crate) mod cell_registration;
pub mod cloud;
pub mod cluster_refine;
pub mod display_bitmaps;
pub mod keypoint_localize;
pub mod keypoint_subpixel;
pub mod member_coherence;
pub mod normal_refine;
pub mod observation_reading;
pub mod pair_sharpness;
pub mod reference_view;
pub mod self_similarity;
pub mod spawn;
pub mod stored_bitmap;
pub mod surface_render;
pub mod texel_agreement;
mod track_views;
pub mod view_selection;

#[cfg(test)]
mod batch_cancel_tests;
#[cfg(test)]
mod region_read_tests;
#[cfg(test)]
mod relief_scene;
#[cfg(test)]
mod sampler_rule_tests;

pub use cloud::{HalfvecArraysError, PatchCloud, PatchCloudError};
pub use track_views::{track_keypoints_from_reconstruction, track_views_from_reconstruction};

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::progress::Progress;

/// How a parallel batch reports the items it has finished: a count of `unit`
/// to `progress` about every hundredth of the way through, and at the last
/// item. The counts reported never decrease, whichever thread reaches a step
/// first, so a collector that keeps the latest count reads the batch's
/// progress.
pub(crate) struct PatchCounter<'a, 'p> {
    total: usize,
    step: usize,
    unit: &'static str,
    finished: AtomicUsize,
    /// The last count reported to `progress`, held while reporting so two
    /// threads' reports cannot arrive out of order.
    reported: Mutex<usize>,
    progress: &'a Progress<'p>,
}

impl<'a, 'p> PatchCounter<'a, 'p> {
    /// A counter for a batch of `total` items, reported in `unit`: `patches`
    /// for a batch over a patch cloud.
    pub(crate) fn new(total: usize, unit: &'static str, progress: &'a Progress<'p>) -> Self {
        Self {
            total,
            step: (total / 100).max(1),
            unit,
            finished: AtomicUsize::new(0),
            reported: Mutex::new(0),
            progress,
        }
    }

    /// One more item is finished.
    pub(crate) fn finished(&self) {
        let n = self.finished.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(self.step) || n == self.total {
            // A thread that reached a step after another thread reached a
            // later one reports nothing.
            let mut reported = self.reported.lock().unwrap_or_else(|e| e.into_inner());
            if n > *reported {
                *reported = n;
                self.progress
                    .count(n as u64, Some(self.total as u64), self.unit);
            }
        }
    }
}
