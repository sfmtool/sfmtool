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
use super::under;
use crate::patch::keypoint_localize::{view_cache_bytes, KeypointLocalizeParams};

/// The bytes one point's step may hold, and the least a run's budget is.
///
/// It is fixed rather than read from the machine, so that whether a run is
/// refused depends on its settings and its reconstruction alone.
pub const MAX_POINT_WORKING_BYTES: u64 = 4 << 30;

/// The bytes of a run's budget per thread of the rayon pool, where that is
/// more than [`MAX_POINT_WORKING_BYTES`]: above what a point of a few dozen
/// observations holds at any step's default settings, so such a run works on a
/// point per thread on a machine with any number of threads.
const BUDGET_BYTES_PER_THREAD: u64 = 128 << 20;

/// An upper bound on the memory a normal step holds at given settings, beyond
/// the photographs and the regions its pool bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingMemory {
    /// The bytes held for each point a run is working on.
    pub per_point: u64,
    /// The bytes held for each part of a point that a thread is working on,
    /// for a step that works on parts of one point in parallel: the pairwise
    /// flow's pairs and the masked plane's views.
    pub per_part: u64,
    /// The most parts of one point worked on at a time.
    pub parts: usize,
    /// What most of the bytes follow.
    pub cause: WorkingCause,
}

/// What most of a step's [`WorkingMemory`] follows, for a refusal to name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkingCause {
    /// The setting of this key, `working_resolution`.
    Setting(String),
    /// The resolution of the value's stored patch bitmaps, which take the
    /// place of the fit's own resolutions.
    StoredBitmaps {
        /// Their side, samples.
        resolution: u32,
        /// The key of a setting that is not given and sets a size of its own
        /// in place of the one the bitmaps give; `None` where there is none.
        instead: Option<String>,
    },
}

impl WorkingCause {
    pub(super) fn setting(key: &str) -> Self {
        WorkingCause::Setting(key.to_owned())
    }

    /// This cause for the step whose settings are nested at `prefix`.
    pub(super) fn under(self, prefix: &str) -> Self {
        match self {
            WorkingCause::Setting(key) => WorkingCause::Setting(under(prefix, &key)),
            WorkingCause::StoredBitmaps {
                resolution,
                instead,
            } => WorkingCause::StoredBitmaps {
                resolution,
                instead: instead.map(|key| under(prefix, &key)),
            },
        }
    }
}

impl WorkingMemory {
    /// The memory of a point that holds `first` and `rest` together, each with
    /// what it follows, and `per_part` for each part being worked on, of
    /// `parts` at most.
    pub(super) fn of(
        first: (u64, WorkingCause),
        rest: impl IntoIterator<Item = (u64, WorkingCause)>,
        (parts, per_part): (usize, u64),
    ) -> Self {
        let (mut per_point, mut largest) = (first.0, first);
        for part in rest {
            per_point = per_point.saturating_add(part.0);
            if part.0 > largest.0 {
                largest = part;
            }
        }
        WorkingMemory {
            per_point,
            per_part,
            parts,
            cause: largest.1,
        }
    }

    /// The bytes one point holds with every part it can have in progress, up
    /// to the 32 that the least budget has threads for. On more threads than
    /// that the budget grows with them, by no less than a part's bytes.
    pub fn one_point(&self) -> u64 {
        let threads = MAX_POINT_WORKING_BYTES / BUDGET_BYTES_PER_THREAD;
        let parts = threads.min(self.parts as u64);
        self.per_point
            .saturating_add(self.per_part.saturating_mul(parts))
    }

    /// The bytes `points` points hold together on `threads` threads: no more
    /// parts are in progress than there are threads, or than the points have.
    pub fn held(&self, points: usize, threads: usize) -> u64 {
        let parts = threads.min(points.saturating_mul(self.parts)) as u64;
        self.per_point
            .saturating_mul(points as u64)
            .saturating_add(self.per_part.saturating_mul(parts))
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
        let budget = budget(threads);
        (1..=threads)
            .rev()
            .find(|&points| self.held(points, threads) <= budget)
            .unwrap_or(1)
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
    /// The texels a side of the value's patch surfaces; `None` where it holds
    /// none, and a step measures none.
    pub surface_resolution: Option<u32>,
    /// The channels of the photographs, at most.
    pub channels: usize,
    /// The observations of a point, at most.
    pub views: usize,
}

/// The bytes a fit holds, which is also what each step ends with: the search
/// window of one view at a time and the render of the bitmap, and every
/// view's own tile; with the setting they follow.
pub(super) fn fit_bytes(fit: &FitOptions, sizes: WorkingSizes) -> (u64, WorkingCause) {
    let WorkingSizes {
        stored_resolution: stored,
        channels,
        views,
        surface_resolution: _,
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
    let (widest, cause) = match stored {
        Some(resolution) => (
            resolution,
            WorkingCause::StoredBitmaps {
                resolution,
                instead: None,
            },
        ),
        None => [
            (fit.localize.resolution, "fit.localize.resolution"),
            (localize.resolution, "fit.evaluate.localize.resolution"),
            (fit.refine.resolution, "fit.refine.resolution"),
        ]
        .into_iter()
        .max()
        .map(|(resolution, key)| (resolution, WorkingCause::setting(key)))
        .expect("three resolutions"),
    };
    let tiles = grid_bytes(widest, 16 + 16 * channels as u64).saturating_mul(views as u64);
    let bytes = (reading.saturating_add(render))
        .saturating_mul(2)
        .saturating_add(tiles);
    (bytes, cause)
}

/// `f` of each of `items`, in `items`' order, for at most `at_once` of them at
/// a time; `None` where `f` gave `None` for one, after which no new item is
/// started.
///
/// It starts that many tasks, each taking the next item until none is left.
/// No task waits for another, so a thread that enters one from inside an
/// item's own parallel loop cannot block, and no more items than tasks are in
/// progress at a time. That is so whatever the pool's thread count: in a plain
/// parallel map over the items, a thread that waits in one item's own parallel
/// loop starts another item, so more items than threads are in progress.
pub(in crate::bench) fn map_at_most<I: Sync, T: Send>(
    at_once: usize,
    items: &[I],
    f: impl Fn(&I) -> Option<T> + Sync,
) -> Option<Vec<T>> {
    let next = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let parts: Vec<Vec<(usize, T)>> = (0..at_once.clamp(1, items.len().max(1)))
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

    fn memory(per_point: u64, (parts, per_part): (usize, u64)) -> WorkingMemory {
        WorkingMemory {
            per_point,
            per_part,
            parts,
            cause: WorkingCause::Setting(String::new()),
        }
    }

    #[test]
    fn a_run_works_on_no_more_points_than_its_budget_holds() {
        const GIB: u64 = 1 << 30;
        const NONE: (usize, u64) = (0, 0);
        // Small points: one per thread, on any number of threads.
        for threads in [1, 8, 32, 256] {
            assert_eq!(memory(1 << 20, NONE).points_at_once(threads), threads);
        }
        // Large ones: what the budget holds, and always one.
        assert_eq!(memory(GIB, NONE).points_at_once(32), 4);
        assert_eq!(memory(GIB, NONE).points_at_once(2), 2);
        assert_eq!(memory(3 * GIB, NONE).points_at_once(32), 1);
        assert_eq!(memory(u64::MAX, NONE).points_at_once(32), 1);
        // A part is counted for each thread, or for each part the points have
        // where that is fewer.
        assert_eq!(memory(GIB, (100, 64 << 20)).points_at_once(32), 2);
        assert_eq!(memory(GIB, (1, 64 << 20)).points_at_once(32), 3);
        assert_eq!(memory(GIB, (1, u64::MAX)).points_at_once(32), 1);
        assert!(memory(4 * GIB, NONE).fits());
        assert!(!memory(4 * GIB, (1, 1)).fits());
        assert!(!memory(u64::MAX, (2, u64::MAX)).fits());
        // Whatever fits is within the budget on any number of threads, where a
        // part holds no more than a thread adds to the budget.
        for memory in [memory(GIB, (200, 96 << 20)), memory(0, (2000, 128 << 20))] {
            assert!(memory.fits());
            for threads in [1, 8, 32, 33, 64, 256] {
                let held = memory.held(memory.points_at_once(threads), threads);
                assert!(held <= budget(threads), "{memory:?} on {threads}: {held}");
            }
        }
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
        // Under, at and over the pool's thread count.
        for at_once in [1, 3, 8, 20] {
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
