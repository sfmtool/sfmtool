// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which frames of a graph a translation averaging solves, chosen from the
//! graph alone.
//!
//! See `specs/core/geometry/translation-averaging.md` § "Which frames are
//! solved" for why.

/// The largest set of frames whose scale one solve can settle, ascending: a
/// biconnected block, or, where blocks that share a frame each state a length,
/// all of those together. `neighbours` holds for each frame the frames it has
/// an edge to, and whether that edge states a length.
///
/// Of two sets of one size it is the one that comes first in lexicographic
/// order. `None` where no set has three frames, or both frames of a graph of
/// two.
pub(super) fn part_to_solve(neighbours: &[Vec<(usize, bool)>]) -> Option<Vec<usize>> {
    let n = neighbours.len();
    let mut parts = Vec::new();
    // Frames whose blocks state lengths, joined block by block.
    let mut joined: Vec<usize> = (0..n).collect();
    let mut within = vec![usize::MAX; n];
    for (b, mut block) in blocks(neighbours).into_iter().enumerate() {
        for &f in &block {
            within[f] = b;
        }
        let mut edges = block.iter().flat_map(|&f| &neighbours[f]);
        if edges.any(|&(to, stated)| stated && within[to] == b) {
            let first = root(&mut joined, block[0]);
            for &f in &block[1..] {
                let other = root(&mut joined, f);
                joined[other] = first;
            }
        } else {
            block.sort_unstable();
            parts.push(block);
        }
    }
    let mut of_root = vec![Vec::new(); n];
    for f in 0..n {
        of_root[root(&mut joined, f)].push(f);
    }
    parts.append(&mut of_root);
    parts.retain(|part| part.len() >= n.clamp(2, 3));
    parts
        .into_iter()
        .min_by(|p, q| q.len().cmp(&p.len()).then_with(|| p.cmp(q)))
}

/// The biconnected blocks of a graph: the largest sets of frames that stay
/// connected when any one frame is taken away, a single edge included. Two
/// blocks share at most one frame.
fn blocks(neighbours: &[Vec<(usize, bool)>]) -> Vec<Vec<usize>> {
    const UNSEEN: usize = usize::MAX;
    let mut out = Vec::new();
    // The order the frames are found in, and the earliest frame that each one or
    // those found through it have an edge to.
    let mut order = vec![UNSEEN; neighbours.len()];
    let mut earliest = vec![UNSEEN; neighbours.len()];
    let mut count = 0;
    for start in 0..neighbours.len() {
        if order[start] != UNSEEN {
            continue;
        }
        // The path from `start`, with how many neighbours of each frame are
        // done, and the frames found that are in no block yet.
        let mut path = vec![(start, 0)];
        let mut open = vec![start];
        while let Some((f, done)) = path.last_mut() {
            let f = *f;
            if *done == 0 && order[f] == UNSEEN {
                (order[f], earliest[f]) = (count, count);
                count += 1;
            }
            if let Some(&(to, _)) = neighbours[f].get(*done) {
                *done += 1;
                if order[to] == UNSEEN {
                    path.push((to, 0));
                    open.push(to);
                } else {
                    earliest[f] = earliest[f].min(order[to]);
                }
                continue;
            }
            path.pop();
            if let Some(&(from, _)) = path.last() {
                earliest[from] = earliest[from].min(earliest[f]);
                if earliest[f] >= order[from] {
                    let at = open.iter().rposition(|&g| g == f).unwrap_or(0);
                    let mut block = open.split_off(at);
                    block.push(from);
                    out.push(block);
                }
            }
        }
    }
    out
}

/// The root of `x` in a union-find forest.
fn root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}
