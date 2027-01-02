// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The order the starts are taken in, and which are measured together.

use std::collections::BinaryHeap;

use crate::patch::cloud::OrientedPatch;
use crate::progress::{Cancelled, Progress};

use super::raster::{Cover, Painting, CELL_PX};
use super::starts::{Candidates, Photo};
use super::{square, CoverStart, PatchCoverOptions, StartOutcome};

/// The starts measured at the same time. It is part of the answer, since a
/// start is chosen before the patches of the others in its batch are known, so
/// it does not follow the number of threads.
const BATCH: usize = 16;
/// How close to the next start's gain a start's has to be for it to be taken:
/// the order of two nearly equal starts does not matter.
const NEARLY: f64 = 0.98;
/// The photographs a start's gain is read in; more rank the starts alike.
const RANKING_PHOTOGRAPHS: usize = 10;
/// The starts a batch looks past because the squares already chosen for it
/// would take most of what they cover.
const MAX_PASSED_OVER: usize = 4 * BATCH;

/// The candidates still to be started from, the one that would cover most
/// first.
pub(super) struct Queue {
    /// Each candidate with the most raster cells it can still gain; the
    /// lower index first of two alike.
    heap: BinaryHeap<(u64, std::cmp::Reverse<usize>)>,
    live: Vec<bool>,
    left: usize,
    /// Per candidate, its own square at the size its patch is likely to reach.
    guess: Vec<OrientedPatch>,
    /// And about the half-extent it is first measured at.
    first_half: Vec<f64>,
    /// Per candidate, the images its gain is read in, and how many each
    /// stands for.
    ranking: Vec<(Vec<u32>, usize)>,
    points: Vec<u32>,
}

impl Queue {
    pub(super) fn of(
        candidates: &Candidates,
        photos: &[Photo<'_>],
        options: &PatchCoverOptions,
    ) -> Self {
        let images = candidates.neighbourhood_images();
        let guessed = candidates.guessed_halves(photos);
        let count = candidates.all.len();
        let mut heap = BinaryHeap::with_capacity(count);
        for (k, c) in candidates.all.iter().enumerate() {
            // More than the square can cover: its side in cells, squared, with
            // half as much again for photographs nearer than the median one.
            let side = guessed[k] / c.pixel_half / f64::from(CELL_PX);
            let most = (images[k].len() as f64 * side * side * 1.5).ceil();
            heap.push((most as u64, std::cmp::Reverse(k)));
        }
        Self {
            heap,
            live: vec![true; count],
            left: count,
            guess: (candidates.all.iter().zip(&guessed))
                .map(|(c, &half)| square(c.position, c.u_axis, c.normal, half))
                .collect(),
            first_half: (candidates.all.iter())
                .map(|c| c.half.max(options.least_half(c)))
                .collect(),
            ranking: images
                .into_iter()
                .map(|images| {
                    let step = images.len().div_ceil(RANKING_PHOTOGRAPHS).max(1);
                    (images.into_iter().step_by(step).collect(), step)
                })
                .collect(),
            points: candidates.all.iter().map(|c| c.point).collect(),
        }
    }

    /// How many candidates are not decided yet.
    pub(super) fn left(&self) -> usize {
        self.left
    }

    /// Candidate `k` is decided.
    pub(super) fn settle(&mut self, k: usize) {
        self.left -= usize::from(self.live[k]);
        self.live[k] = false;
    }

    /// The flat square of candidate `k` at `half` in each of its ranking
    /// photographs.
    fn paintings(&self, k: usize, half: f64, cover: &Cover, photos: &[Photo<'_>]) -> Vec<Painting> {
        let mut patch = self.guess[k].clone();
        patch.half_extent = [half; 2];
        let (images, _) = &self.ranking[k];
        images
            .iter()
            .filter_map(|&i| cover.paint(&photos[i as usize], i, &patch, [0.0; 2], None))
            .collect()
    }

    /// The next starts to measure together, [`BATCH`] or fewer, and in
    /// `starts` the ones passed on the way that are covered.
    ///
    /// A candidate's gain only falls as patches are added, so the one on top
    /// of the heap is the best once its gain, read again, is still above the
    /// next one's. A candidate whose square the ones already in the batch
    /// would mostly cover waits for a later batch, when it is known whether
    /// they do.
    ///
    /// # Errors
    ///
    /// [`Cancelled`] where `progress` was: a batch can look at every candidate
    /// left.
    pub(super) fn next_batch(
        &mut self,
        cover: &mut Cover,
        photos: &[Photo<'_>],
        options: &PatchCoverOptions,
        starts: &mut Vec<CoverStart>,
        progress: &Progress<'_>,
    ) -> Result<Vec<usize>, Cancelled> {
        let mut batch = Vec::with_capacity(BATCH);
        let mut waiting = Vec::new();
        while batch.len() < BATCH && waiting.len() < MAX_PASSED_OVER {
            progress.check_cancel()?;
            let Some((_, std::cmp::Reverse(k))) = self.heap.pop() else {
                break;
            };
            if !self.live[k] {
                continue;
            }
            let step = self.ranking[k].1;
            let mut paintings = self.paintings(k, self.guess[k].half_extent[0], cover, photos);
            if paintings.iter().all(|p| p.1.is_empty()) {
                // A guessed square so small that it holds no cell's centre
                // covers what its first size does.
                paintings = self.paintings(k, self.first_half[k], cover, photos);
            }
            let uncovered: usize = paintings.iter().map(|p| cover.uncovered(p)).sum();
            let gain = (uncovered * step) as u64;
            let next = self.heap.peek().map_or(0, |(gain, _)| *gain);
            if gain > 0 && (gain as f64) < NEARLY * next as f64 {
                self.heap.push((gain, std::cmp::Reverse(k)));
                continue;
            }
            // Whether the square is covered is asked of its first size, the
            // least it will cover.
            let first = self.paintings(k, self.first_half[k], cover, photos);
            let all: usize = first.iter().map(|p| p.1.len()).sum();
            let new: usize = first.iter().map(|p| cover.uncovered(p)).sum();
            let needed = options.min_new_share * all as f64;
            if new == 0 || (new as f64) < needed {
                self.settle(k);
                starts.push(CoverStart {
                    source_point: self.points[k],
                    sizes: Vec::new(),
                    kept_share: None,
                    new_cover_share: 0.0,
                    outcome: if all == 0 {
                        // No photograph has the square on it.
                        StartOutcome::NothingMeasured
                    } else {
                        StartOutcome::Covered
                    },
                });
                continue;
            }
            let free = |of: &[Painting]| of.iter().map(|p| cover.unclaimed(p)).sum::<usize>();
            if 2 * free(&paintings) < uncovered || (free(&first) as f64) < needed {
                waiting.push((gain, std::cmp::Reverse(k)));
                continue;
            }
            for painting in &paintings {
                cover.claim(painting);
            }
            self.settle(k);
            batch.push(k);
        }
        cover.release();
        self.heap.extend(waiting);
        Ok(batch)
    }
}
