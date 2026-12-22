// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! How much memory a normal step holds for one point, and how many points a
//! run over many points may therefore work on at once.
//!
//! The limits of the settings hold for one point. A run over every point of a
//! reconstruction works on many at once, so it asks the step what one point
//! costs ([`TrackNormal::working_memory`](super::TrackNormal::working_memory))
//! and works on no more points at once than its budget holds. The number of
//! points at once changes the run's time and not its answer.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use rayon::prelude::*;

use super::super::evaluate::EvaluateOptions;
use super::super::fit::FitOptions;
use super::super::track::Thresholds;
use crate::patch::keypoint_localize::{view_cache_bytes, KeypointLocalizeParams};

/// The bytes one point's step may hold, and the least a run's budget is.
///
/// It is fixed rather than read from the machine, so that whether a run is
/// refused depends on its settings and its reconstruction alone.
pub const MAX_POINT_WORKING_BYTES: u64 = 4 << 30;

/// The bytes of a run's budget per thread of the rayon pool, where that is
/// more than [`MAX_POINT_WORKING_BYTES`]: well above what a point holds at
/// any step's default settings, so those runs work on a point per thread on
/// a machine with any number of threads.
const BUDGET_BYTES_PER_THREAD: u64 = 128 << 20;

/// An upper bound on the memory a normal step holds at given settings, beyond
/// the photographs and the regions its pool bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingMemory {
    /// The bytes held for each point a run is working on.
    pub per_point: u64,
    /// The bytes held for each thread that works on a part of a point, for a
    /// step that works on parts of one point in parallel: the pairwise flow's
    /// pairs.
    pub per_thread: u64,
    /// The key of the setting most of the bytes follow, `working_resolution`,
    /// or `patch_bitmap_resolution` where that is the resolution of the
    /// value's stored patch bitmaps, which no setting changes.
    pub setting: String,
}

impl WorkingMemory {
    /// The memory of a point that holds `parts` together, each with the
    /// setting it follows, and `per_thread` for each thread.
    pub(super) fn of(parts: &[(u64, &'static str)], per_thread: u64) -> Self {
        let largest = parts.iter().max_by_key(|(bytes, _)| *bytes);
        WorkingMemory {
            per_point: (parts.iter()).fold(0, |sum, (bytes, _)| bytes.saturating_add(sum)),
            per_thread,
            setting: largest.map_or_else(String::new, |(_, setting)| (*setting).to_owned()),
        }
    }

    /// The bytes one point holds on one thread.
    pub fn one_point(&self) -> u64 {
        self.per_point.saturating_add(self.per_thread)
    }

    /// Whether one point is within [`MAX_POINT_WORKING_BYTES`]. A run over
    /// many points refuses one that is not.
    pub fn fits(&self) -> bool {
        self.one_point() <= MAX_POINT_WORKING_BYTES
    }

    /// How many points a run on `threads` threads works on at once: a point
    /// per thread where the budget holds that many, fewer where it does not,
    /// and at least one.
    pub fn points_at_once(&self, threads: usize) -> usize {
        let threads = threads.max(1);
        let left = budget(threads).saturating_sub(self.per_thread.saturating_mul(threads as u64));
        usize::try_from(left / self.per_point.max(1))
            .unwrap_or(usize::MAX)
            .clamp(1, threads)
    }
}

/// The bytes a run on `threads` threads may hold for its points together.
fn budget(threads: usize) -> u64 {
    MAX_POINT_WORKING_BYTES.max(BUDGET_BYTES_PER_THREAD.saturating_mul(threads as u64))
}

/// `side²`, as bytes at `bytes` a sample.
pub(super) fn grid_bytes(side: u32, bytes: u64) -> u64 {
    let side = u64::from(side);
    side.saturating_mul(side).saturating_mul(bytes)
}

/// What a step's working memory follows beside its settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkingSizes {
    /// The side of the value's patch bitmaps, samples
    /// ([`stored_patch_resolution`](super::super::evaluate::stored_patch_resolution)),
    /// which takes the place of the fit's own resolutions; `None` where it
    /// stores none.
    pub stored_resolution: Option<u32>,
    /// The channels of the photographs, at most.
    pub channels: usize,
    /// The observations of a point, at most.
    pub views: usize,
}

/// The bytes a fit holds, which is also what each step ends with: the search
/// window of one view at a time and the render of the bitmap, and every
/// view's own tile; with the setting they follow.
pub(super) fn fit_bytes(fit: &FitOptions, sizes: WorkingSizes) -> (u64, &'static str) {
    let WorkingSizes {
        stored_resolution: stored,
        channels,
        views,
    } = sizes;
    let tile = |resolution: u32, search: f64| {
        let params = KeypointLocalizeParams {
            resolution: stored.unwrap_or(resolution),
            search,
            ..KeypointLocalizeParams::default()
        };
        view_cache_bytes(&params, channels) as u64
    };
    let EvaluateOptions {
        localize,
        max_seed_offset_px,
        max_cache_bytes,
        ..
    } = &fit.evaluate;
    // The reading searches the bar plus the furthest seed's own offset.
    let reach = Thresholds::default().max_shift_px.max(0.0) + max_seed_offset_px;
    let reading = tile(localize.resolution, reach).min(*max_cache_bytes as u64);
    let render = tile(fit.refine.resolution, fit.refine.max_offset_px);
    // Twice each: the search's shift scores and the refinement's gradients
    // are about as large again as the tiles they are read from.
    let (widest, setting) = match stored {
        Some(stored) => (stored, "patch_bitmap_resolution"),
        None => [
            (fit.localize.resolution, "fit.localize.resolution"),
            (localize.resolution, "fit.evaluate.localize.resolution"),
            (fit.refine.resolution, "fit.refine.resolution"),
        ]
        .into_iter()
        .max()
        .expect("three resolutions"),
    };
    let tiles = grid_bytes(widest, 16 + 16 * channels as u64).saturating_mul(views as u64);
    let bytes = (reading.saturating_add(render))
        .saturating_mul(2)
        .saturating_add(tiles);
    (bytes, setting)
}

/// `f` of each of `items`, in `items`' order, for at most `at_once` of them at
/// a time; `None` where `f` gave `None` for one, after which no new item is
/// started.
///
/// With `at_once` the pool's thread count this is a plain parallel map. With
/// fewer it starts that many tasks, each taking the next item until none is
/// left. No task waits for another, so a thread that enters one from inside
/// an item's own parallel loop cannot block, and no more items than tasks are
/// ever started.
pub(in crate::bench) fn map_at_most<I: Sync, T: Send>(
    at_once: usize,
    items: &[I],
    f: impl Fn(&I) -> Option<T> + Sync,
) -> Option<Vec<T>> {
    if at_once >= rayon::current_num_threads() {
        return items.par_iter().map(&f).collect();
    }
    let next = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let parts: Vec<Vec<(usize, T)>> = (0..at_once.max(1))
        .into_par_iter()
        .with_max_len(1)
        .map(|_| {
            let mut done = Vec::new();
            while !stopped.load(Ordering::Relaxed) {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(k) else {
                    break;
                };
                match f(item) {
                    Some(answer) => done.push((k, answer)),
                    None => stopped.store(true, Ordering::Relaxed),
                }
            }
            done
        })
        .collect();
    if stopped.into_inner() {
        return None;
    }
    let mut done: Vec<(usize, T)> = parts.into_iter().flatten().collect();
    done.sort_unstable_by_key(|(k, _)| *k);
    Some(done.into_iter().map(|(_, answer)| answer).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(per_point: u64, per_thread: u64) -> WorkingMemory {
        WorkingMemory {
            per_point,
            per_thread,
            setting: String::new(),
        }
    }

    #[test]
    fn a_run_works_on_no_more_points_than_its_budget_holds() {
        const GIB: u64 = 1 << 30;
        // Small points: one per thread, on any number of threads.
        for threads in [1, 8, 32, 256] {
            assert_eq!(memory(1 << 20, 0).points_at_once(threads), threads);
        }
        // Large ones: what the budget holds, and always one.
        assert_eq!(memory(GIB, 0).points_at_once(32), 4);
        assert_eq!(memory(GIB, 0).points_at_once(2), 2);
        assert_eq!(memory(3 * GIB, 0).points_at_once(32), 1);
        assert_eq!(memory(u64::MAX, 0).points_at_once(32), 1);
        // The bytes per thread come out of the budget first.
        assert_eq!(memory(GIB, 64 << 20).points_at_once(32), 2);
        assert_eq!(memory(GIB, u64::MAX).points_at_once(32), 1);
        assert!(memory(4 * GIB, 0).fits());
        assert!(!memory(4 * GIB, 1).fits());
        assert!(!memory(u64::MAX, u64::MAX).fits());
    }

    /// Each item runs a parallel loop of its own, whose waiting threads could
    /// start further items.
    #[test]
    fn a_map_starts_at_most_that_many_items_and_keeps_their_order() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .expect("a pool of eight threads");
        let items: Vec<usize> = (0..200).collect();
        for at_once in [1, 3] {
            let (running, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let answers = pool.install(|| {
                map_at_most(at_once, &items, |&k| {
                    let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                    most.fetch_max(now, Ordering::SeqCst);
                    let sum: usize = (0..64usize)
                        .into_par_iter()
                        .map(|i| {
                            std::thread::yield_now();
                            i * k
                        })
                        .sum();
                    running.fetch_sub(1, Ordering::SeqCst);
                    Some(sum)
                })
            });
            let expected: Vec<usize> = items.iter().map(|k| k * 2016).collect();
            assert_eq!(answers, Some(expected), "{at_once}");
            assert!(most.into_inner() <= at_once, "{at_once}");
        }
    }

    #[test]
    fn a_map_stops_starting_items_once_one_has_no_answer() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("a pool of four threads");
        let items: Vec<usize> = (0..1000).collect();
        let started = AtomicUsize::new(0);
        let answers = pool.install(|| {
            map_at_most(1, &items, |&k| {
                started.fetch_add(1, Ordering::Relaxed);
                (k != 5).then_some(k)
            })
        });
        assert_eq!(answers, None);
        assert_eq!(started.into_inner(), 6);
    }
}
