// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for translation averaging, relative lengths and the orientation bit.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::part::part_to_solve;
use super::*;
use crate::progress::Event;

/// Eight frames in a general (non-colinear) constellation.
const TRUE_CENTRES: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.1, -0.2],
    [2.1, 0.0, 0.3],
    [3.0, -0.4, 0.1],
    [3.8, 0.5, -0.5],
    [4.9, 0.2, 0.6],
    [5.7, -0.3, 0.0],
    [6.6, 0.1, 0.4],
];

/// Six frames on one straight line, evenly spaced: every baseline of it
/// carries the same direction, which is what a camera walking a line produces.
fn colinear() -> Vec<[f64; 3]> {
    (0..6).map(|f| [0.4 * f as f64, 0.0, 0.0]).collect()
}

fn all_pairs(n: usize) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            out.push((i as u32, j as u32));
        }
    }
    out
}

/// The exact unit directions of `pairs` over `centres`, flattened.
fn edges(centres: &[[f64; 3]], pairs: &[(u32, u32)]) -> (Vec<u32>, Vec<u32>, Vec<f64>, Vec<f64>) {
    let mut ii = Vec::new();
    let mut jj = Vec::new();
    let mut dirs = Vec::new();
    let mut w = Vec::new();
    for &(i, j) in pairs {
        let a = centres[i as usize];
        let b = centres[j as usize];
        let v = Vector3::new(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize();
        ii.push(i);
        jj.push(j);
        dirs.extend_from_slice(&[v.x, v.y, v.z]);
        w.push(10.0);
    }
    (ii, jj, dirs, w)
}

/// The true relative lengths of `pairs`, gauged to a median of one.
fn lengths_of(centres: &[[f64; 3]], pairs: &[(u32, u32)]) -> Vec<f64> {
    let mut out: Vec<f64> = pairs
        .iter()
        .map(|&(i, j)| {
            let a = centres[i as usize];
            let b = centres[j as usize];
            ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt()
        })
        .collect();
    let med = median(&out);
    for v in out.iter_mut() {
        *v /= med;
    }
    out
}

/// The constellation modulo scale and shift: unit pairwise vectors.
fn shape(centres: &[[f64; 3]]) -> Vec<Vector3<f64>> {
    let n = centres.len();
    let mut out = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let (a, b) = (centres[i], centres[j]);
            out.push(Vector3::new(b[0] - a[0], b[1] - a[1], b[2] - a[2]).normalize());
        }
    }
    out
}

fn shape_error(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    shape(a)
        .iter()
        .zip(shape(b))
        .map(|(p, q)| (p - q).abs().max())
        .fold(0.0f64, f64::max)
}

/// The consecutive gaps of a chain of centres, over their own largest.
fn spacing(centres: &[[f64; 3]]) -> Vec<f64> {
    let gaps: Vec<f64> = (1..centres.len())
        .map(|k| {
            let (a, b) = (centres[k - 1], centres[k]);
            ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt()
        })
        .collect();
    let biggest = gaps.iter().fold(0.0f64, |m, &v| m.max(v));
    gaps.iter().map(|g| g / biggest).collect()
}

#[test]
fn the_constellation_is_the_forms_own_null_space() {
    let pairs = all_pairs(TRUE_CENTRES.len());
    let (ii, jj, d, w) = edges(&TRUE_CENTRES, &pairs);
    let out = average_translations(
        TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: &d,
            weights: &w,
            lengths: None,
            length_weights: None,
            n_frames: TRUE_CENTRES.len(),
        },
        IRLS_ROUNDS,
        &Progress::none(),
    )
    .unwrap();
    assert!(out.census.solved);
    assert!(out.census.read_off_null);
    assert_eq!(out.census.n_null, 1);
    assert_eq!(out.census.n_free, 0);
    assert!(shape_error(&out.centres, &TRUE_CENTRES) < 1e-9);
    // Every edge points forward along its own measured direction.
    assert!(out.lambda.iter().all(|&v| v > 0.0));
    assert!(out.residual.iter().all(|&v| v < 1e-9));
}

#[test]
fn a_colinear_path_leaves_one_null_direction_per_free_spacing() {
    let centres = colinear();
    let pairs = all_pairs(centres.len());
    let (ii, jj, d, w) = edges(&centres, &pairs);
    let graph = TranslationGraph {
        edge_i: &ii,
        edge_j: &jj,
        directions: &d,
        weights: &w,
        lengths: None,
        length_weights: None,
        n_frames: centres.len(),
    };
    let bare = average_translations(graph, IRLS_ROUNDS, &Progress::none()).unwrap();
    // Six frames on a line have five gaps, one of which the scale gauge fixes.
    assert_eq!(bare.census.n_free, centres.len() - 2);
    assert_eq!(bare.census.n_lengths, 0);
    assert!(!bare.census.read_off_null);
    // No three frames are fixed, so there are no centres to give.
    assert!(!bare.census.solved);
    assert!(bare.centres.is_empty());
    assert_eq!(bare.census.loose_frames, [0, 1, 2, 3, 4, 5]);

    // The pairs' own lengths close every one of those freedoms.
    let ell = lengths_of(&centres, &pairs);
    let with = average_translations(
        TranslationGraph {
            lengths: Some(&ell),
            length_weights: Some(&w),
            ..graph
        },
        IRLS_ROUNDS,
        &Progress::none(),
    )
    .unwrap();
    assert!(with.census.solved);
    assert_eq!(with.census.n_free, 0);
    assert_eq!(with.census.n_lengths, pairs.len());
    assert!(spacing(&with.centres)
        .iter()
        .all(|g| (g - 1.0).abs() < 1e-6));
}

#[test]
fn the_directions_own_reading_is_what_the_capture_determines() {
    let centres = colinear();
    let pairs = all_pairs(centres.len());
    let (ii, jj, d, w) = edges(&centres, &pairs);
    let ell = lengths_of(&centres, &pairs);
    let graph = TranslationGraph {
        edge_i: &ii,
        edge_j: &jj,
        directions: &d,
        weights: &w,
        lengths: Some(&ell),
        length_weights: Some(&w),
        n_frames: centres.len(),
    };
    // The reading ignores the lengths the graph carries, which is what makes
    // it a property of the capture rather than of a solve.
    let alone = direction_reading(graph, &Progress::none()).unwrap();
    let with = average_translations(graph, IRLS_ROUNDS, &Progress::none())
        .unwrap()
        .census;
    assert_eq!(alone.n_free, centres.len() - 2);
    assert_eq!(with.n_free, 0);
    assert!(alone.lam2_rel < with.lam2_rel);
    assert_eq!(alone.n_lengths, 0);
}

#[test]
fn a_frame_on_one_lengthless_edge_is_loose() {
    // Frame 8 hangs off frame 0 by a single edge and states no length for it,
    // so nothing says how far along that edge it sits.
    let mut centres: Vec<[f64; 3]> = TRUE_CENTRES.to_vec();
    centres.push([
        TRUE_CENTRES[0][0],
        TRUE_CENTRES[0][1] + 2.0,
        TRUE_CENTRES[0][2],
    ]);
    let mut pairs = all_pairs(TRUE_CENTRES.len());
    pairs.push((0, 8));
    let (ii, jj, d, w) = edges(&centres, &pairs);
    let mut ell = lengths_of(&centres, &pairs);
    let last = ell.len() - 1;
    ell[last] = f64::NAN;
    let out = average_translations(
        TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: &d,
            weights: &w,
            lengths: Some(&ell),
            length_weights: Some(&w),
            n_frames: centres.len(),
        },
        IRLS_ROUNDS,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.census.loose_frames, [8]);
    assert!(out.census.read_off_null);
    assert_eq!(out.census.n_lengths, pairs.len() - 1);
    // The eight frames the graph does determine are still where they belong.
    assert!(shape_error(&out.centres[..8], &TRUE_CENTRES) < 1e-9);
}

/// The averaging of a graph whose edges all weigh the same and state no length.
fn average(centres: &[[f64; 3]], pairs: &[(u32, u32)], tilt: f64) -> TranslationAveraging {
    let (ii, jj, mut d, w) = edges(centres, pairs);
    tilt_directions(&mut d, tilt);
    average_translations(
        TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: &d,
            weights: &w,
            lengths: None,
            length_weights: None,
            n_frames: centres.len(),
        },
        IRLS_ROUNDS,
        &Progress::none(),
    )
    .unwrap()
}

/// Turn each direction by up to about `tilt` radians, each its own way.
fn tilt_directions(directions: &mut [f64], tilt: f64) {
    for (e, d) in directions.chunks_mut(3).enumerate() {
        let e = e as f64;
        let by = Vector3::new(
            (3.1 * e).sin(),
            (5.3 * e + 1.0).sin(),
            (7.7 * e + 2.0).sin(),
        );
        let turned = (Vector3::from_row_slice(d) + tilt * by).normalize();
        d.copy_from_slice(turned.as_slice());
    }
}

#[test]
fn a_frame_far_from_the_others_is_not_loose() {
    for n in [3, 4, 5, 8] {
        let mut centres = TRUE_CENTRES[..n].to_vec();
        centres[1] = [30.0, 80.0, -50.0];
        let mean: Vec<f64> = (0..3)
            .map(|c| centres.iter().map(|p| p[c]).sum::<f64>() / n as f64)
            .collect();
        let spread: Vec<f64> = centres
            .iter()
            .map(|p| (0..3).map(|c| (p[c] - mean[c]).powi(2)).sum())
            .collect();
        assert!(spread[1] > 0.5 * spread.iter().sum::<f64>());

        let out = average(&centres, &all_pairs(n), 0.0);
        assert!(out.census.solved && out.census.read_off_null);
        assert_eq!((out.census.n_loose, out.census.n_free), (0, 0));
        assert!(shape_error(&out.centres, &centres) < 1e-8);
    }
}

#[test]
fn two_frames_lie_along_their_one_direction() {
    for other in &TRUE_CENTRES[1..] {
        let centres = [TRUE_CENTRES[0], *other];
        let out = average(&centres, &[(0, 1)], 0.0);
        assert!(out.census.solved && out.census.read_off_null);
        assert_eq!((out.census.n_loose, out.census.n_free), (0, 0));
        assert!(out.lambda[0] > 0.0);
        assert!(shape_error(&out.centres, &centres) < 1e-12);
    }
}

/// Assert that a solve gives exactly what the first frames give alone.
fn assert_same_as_alone(out: &TranslationAveraging, alone: &TranslationAveraging) {
    assert!(out.census.solved);
    let n = alone.centres.len();
    assert_eq!(out.centres[..n], alone.centres[..]);
    assert!(out.centres[n..].iter().flatten().all(|v| v.is_nan()));
    let loose: Vec<u32> = (n as u32..out.centres.len() as u32).collect();
    assert_eq!(out.census.loose_frames, loose);
    assert_eq!(out.census.n_loose, loose.len());
    assert_eq!(out.lambda[..alone.lambda.len()], alone.lambda[..]);
}

#[test]
fn loose_frames_do_not_move_the_constellation() {
    // Forty frames hang off the eight by one edge each, more edges than the
    // eight have between them, and one frame has no edge.
    let mut centres = TRUE_CENTRES.to_vec();
    let core = all_pairs(centres.len());
    let mut pairs = core.clone();
    for k in 0..40u32 {
        let from = TRUE_CENTRES[k as usize % 8];
        let t = k as f64;
        centres.push([from[0] + t.sin(), from[1] + t.cos(), from[2] + 1.0]);
        pairs.push((k % 8, 8 + k));
    }
    centres.push([0.0; 3]);
    for tilt in [0.0, 0.01] {
        let alone = average(&TRUE_CENTRES, &core, tilt);
        let out = average(&centres, &pairs, tilt);
        assert_same_as_alone(&out, &alone);
        assert_eq!(out.census.read_off_null, tilt == 0.0);
        let hanging = core.len()..;
        assert!(out.lambda[hanging.clone()].iter().all(|v| v.is_nan()));
        assert!(out.residual[hanging].iter().all(|v| v.is_nan()));
        let allowed = if tilt == 0.0 { 1e-9 } else { 0.1 };
        assert!(shape_error(&out.centres[..8], &TRUE_CENTRES) < allowed);
    }
}

#[test]
fn a_pair_of_frames_that_slides_as_one_is_loose() {
    // The edge between the pair states its length and the edge to the pair does
    // not, so neither frame can move with every other held still.
    let mut centres = TRUE_CENTRES.to_vec();
    centres.push([1.0, 2.0, 0.5]);
    centres.push([2.0, 2.5, 1.5]);
    let mut pairs = all_pairs(8);
    pairs.extend([(1, 8), (8, 9)]);
    let (ii, jj, d, w) = edges(&centres, &pairs);
    let mut ell = lengths_of(&centres, &pairs);
    ell[28] = f64::NAN;
    for tilt in [0.0, 0.01] {
        let mut d = d.clone();
        tilt_directions(&mut d, tilt);
        let out = average_translations(
            TranslationGraph {
                edge_i: &ii,
                edge_j: &jj,
                directions: &d,
                weights: &w,
                lengths: Some(&ell),
                length_weights: Some(&w),
                n_frames: 10,
            },
            IRLS_ROUNDS,
            &Progress::none(),
        )
        .unwrap();
        assert!(out.census.solved);
        assert_eq!(out.census.loose_frames, [8, 9]);
        let allowed = if tilt == 0.0 { 1e-9 } else { 0.1 };
        assert!(shape_error(&out.centres[..8], &TRUE_CENTRES) < allowed);
    }
}

#[test]
fn of_two_parts_joined_by_one_edge_the_larger_is_the_constellation() {
    // Frames 0 to 2 and 3 to 7, each part every pair of its own.
    let mut pairs = all_pairs(3);
    pairs.extend((3..8).flat_map(|i| (i + 1..8).map(move |j| (i, j))));
    pairs.push((2, 3));
    for tilt in [0.0, 1e-3] {
        let out = average(&TRUE_CENTRES, &pairs, tilt);
        assert!(out.census.solved);
        assert_eq!(out.census.loose_frames, [0, 1, 2]);
        let allowed = if tilt == 0.0 { 1e-9 } else { 0.1 };
        assert!(shape_error(&out.centres[3..], &TRUE_CENTRES[3..]) < allowed);
    }
}

#[test]
fn a_graph_that_fixes_no_three_frames_solves_nothing() {
    // A chain: each edge is as long as it likes.
    let out = average(&TRUE_CENTRES[..4], &[(0, 1), (1, 2), (2, 3)], 0.0);
    assert!(!out.census.solved);
    assert_eq!(out.census.loose_frames, [0, 1, 2, 3]);
    assert!(out.centres.is_empty() && out.lambda.is_empty() && out.residual.is_empty());
}

/// Assert that a graph is not solved and that every frame is listed as loose,
/// by the average and by the reading of the directions.
fn assert_unsolved(graph: TranslationGraph<'_>) {
    let out = average_translations(graph, IRLS_ROUNDS, &Progress::none()).unwrap();
    assert!(!out.census.solved);
    assert!(out.centres.is_empty() && out.lambda.is_empty() && out.residual.is_empty());
    let all: Vec<u32> = (0..graph.n_frames as u32).collect();
    assert_eq!(out.census.loose_frames, all);
    assert_eq!(out.census.n_loose, graph.n_frames);
    assert_eq!(
        direction_reading(graph, &Progress::none())
            .unwrap()
            .loose_frames,
        all
    );
}

/// Round every direction to `f32`.
fn round_to_single(directions: &mut [f64]) {
    for d in directions.chunks_mut(3) {
        let single = Vector3::new(d[0] as f32, d[1] as f32, d[2] as f32);
        d.copy_from_slice(single.cast::<f64>().normalize().as_slice());
    }
}

#[test]
fn frames_whose_directions_contradict_each_other_are_not_put_at_one_place() {
    // The directions between frames 0, 1 and 2 disagree. Frames 1, 3, 4 and 5
    // agree exactly, and frame 0 has an edge to 3, so all six are one block. The
    // one null vector of the form is the scale of the four, and has 0, 1 and 2
    // at one place.
    let centres = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.3, 1.2, 0.1],
        [4.0, 0.0, 0.0],
        [3.0, 2.0, 1.0],
        [5.0, 1.0, -2.0],
    ];
    let pairs = [
        (0, 1),
        (0, 2),
        (1, 2),
        (0, 3),
        (1, 3),
        (1, 4),
        (1, 5),
        (3, 4),
        (3, 5),
        (4, 5),
    ];
    let (ii, jj, mut d, w) = edges(&centres, &pairs);
    let turned = (Vector3::new(d[3], d[4], d[5]) + Vector3::new(0.0, 0.0, 0.01)).normalize();
    d[3..6].copy_from_slice(turned.as_slice());
    let mut single = d.clone();
    round_to_single(&mut single);
    // The last weights differ from the first only by a factor.
    let light = vec![1e-110; w.len()];
    for (d, w) in [(&d, &w), (&single, &w), (&d, &light)] {
        let graph = TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: d,
            weights: w,
            lengths: None,
            length_weights: None,
            n_frames: 6,
        };
        // It is the null vector that is refused, not a second freedom.
        assert_eq!(
            direction_reading(graph, &Progress::none()).unwrap().n_null,
            1
        );
        assert_unsolved(graph);
    }
}

/// The centres and edges of a camera that turns along an arc of `n` frames, each
/// joined to the next three.
fn arc(n: u32) -> (Vec<[f64; 3]>, Vec<(u32, u32)>) {
    let centre = |k| {
        let t = f64::from(k) / f64::from(n - 1);
        [(4.0 * t).cos(), (4.0 * t).sin(), 0.2 * (9.0 * t).sin()]
    };
    let next = |i| (i + 1..n.min(i + 4)).map(move |j| (i, j));
    (
        (0..n).map(centre).collect(),
        (0..n).flat_map(next).collect(),
    )
}

#[test]
fn a_long_path_with_little_noise_is_solved() {
    // The noise of all the edges together would hide the length of any one.
    for (n, tilt) in [(50, 1e-5), (80, 3e-6), (80, 1e-5)] {
        let (centres, pairs) = arc(n);
        let out = average(&centres, &pairs, tilt);
        assert!(out.census.solved, "{n} frames, {tilt}");
        assert!(out.census.read_off_null);
        assert!(out.census.loose_frames.is_empty());
        assert!(shape_error(&out.centres, &centres) < 1e-3);
    }
}

#[test]
fn a_long_path_with_two_close_frames_is_solved() {
    // The edge between the close frames is short against the noise, which turns
    // it further from its direction than the other edges.
    let (mut centres, pairs) = arc(50);
    centres[25] = between(centres[24], centres[25], 0.005);
    let out = average(&centres, &pairs, 3e-6);
    assert!(out.census.solved && out.census.read_off_null);
    assert!(out.census.loose_frames.is_empty());
    assert!(shape_error(&out.centres, &centres) < 1e-3);
}

#[test]
fn an_edge_of_no_weight_to_speak_of_does_not_refuse_a_long_path() {
    // The last edge's direction is wrong. The edge is far longer than the null
    // vector is inexact.
    let (centres, mut pairs) = arc(50);
    pairs.push((0, 49));
    let (ii, jj, mut d, mut w) = edges(&centres, &pairs);
    let last = d.len() - 3;
    d[last..].copy_from_slice(&[0.0, 0.0, 1.0]);
    *w.last_mut().unwrap() = 1e-13;
    let graph = TranslationGraph {
        edge_i: &ii,
        edge_j: &jj,
        directions: &d,
        weights: &w,
        lengths: None,
        length_weights: None,
        n_frames: 50,
    };
    let out = average_translations(graph, IRLS_ROUNDS, &Progress::none()).unwrap();
    assert!(out.census.solved && out.census.read_off_null);
    assert!(shape_error(&out.centres, &centres) < 1e-4);
}

#[test]
fn a_null_vector_with_an_edge_of_no_length_is_refused() {
    let part = Part {
        n_frames: 3,
        frames: vec![0, 1, 2],
        edges: vec![0, 1],
        ends: vec![(0, 1), (1, 2)],
        d: vec![Vector3::x(); 2],
        unit: 1.0,
        w: vec![1.0; 2],
        a: vec![0.0; 2],
        lengths: vec![0.0; 2],
    };
    let resolves = |x: [f64; 3]| part.resolves(&x.map(|x| Vector3::x() * x), &part.w, 1.0);
    assert!(resolves([0.0, 1.0, 2.0]));
    assert!(!resolves([0.0, 1.0, 1.0]));
    assert!(!resolves([0.0; 3]));
    assert!(!resolves([0.0, 1.0, f64::NAN]));
}

/// The point at `t` of the way from `a` to `b`.
fn between(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [0, 1, 2].map(|c| a[c] + t * (b[c] - a[c]))
}

#[test]
fn a_part_in_which_a_frame_slides_is_not_solved() {
    // Two complete parts and three lines between them, each with a frame on it
    // that slides. The eight frames are fixed, but the slides are in the same
    // block as they are.
    let mut centres = TRUE_CENTRES.to_vec();
    let mut pairs = all_pairs(4);
    pairs.extend(all_pairs(4).iter().map(|&(i, j)| (i + 4, j + 4)));
    for k in 0..3u32 {
        let (a, b) = (k, k + 4);
        centres.push(between(centres[a as usize], centres[b as usize], 0.4));
        pairs.extend([(a, 8 + k), (8 + k, b)]);
    }
    let (ii, jj, d, w) = edges(&centres, &pairs);
    let graph = TranslationGraph {
        edge_i: &ii,
        edge_j: &jj,
        directions: &d,
        weights: &w,
        lengths: None,
        length_weights: None,
        n_frames: 11,
    };
    assert_unsolved(graph);
    assert_eq!(
        direction_reading(graph, &Progress::none()).unwrap().n_free,
        3
    );
}

#[test]
fn one_frame_that_slides_leaves_its_part_unsolved() {
    // A triangle with a frame on one side, which leaves one motion free beside
    // the scale.
    let [a, b, c] = [TRUE_CENTRES[0], TRUE_CENTRES[1], TRUE_CENTRES[2]];
    let centres = [a, b, c, between(a, b, 0.4)];
    let (ii, jj, d, w) = edges(&centres, &[(0, 3), (3, 1), (1, 2), (2, 0)]);
    let graph = TranslationGraph {
        edge_i: &ii,
        edge_j: &jj,
        directions: &d,
        weights: &w,
        lengths: None,
        length_weights: None,
        n_frames: 4,
    };
    assert_unsolved(graph);
    assert_eq!(
        direction_reading(graph, &Progress::none()).unwrap().n_null,
        2
    );
}

#[test]
fn an_edge_with_a_length_and_no_direction_weight_connects_no_frame() {
    let core = all_pairs(7);
    let mut pairs = core.clone();
    pairs.extend([(0, 7), (1, 7)]);
    let (ii, jj, d, mut w) = edges(&TRUE_CENTRES, &pairs);
    w[core.len()..].fill(0.0);
    let ell = lengths_of(&TRUE_CENTRES, &pairs);
    let ones = vec![1.0; pairs.len()];
    let solve = |m: usize, n_frames| {
        average_translations(
            TranslationGraph {
                edge_i: &ii[..m],
                edge_j: &jj[..m],
                directions: &d[..3 * m],
                weights: &w[..m],
                lengths: Some(&ell[..m]),
                length_weights: Some(&ones[..m]),
                n_frames,
            },
            IRLS_ROUNDS,
            &Progress::none(),
        )
        .unwrap()
    };
    assert_same_as_alone(&solve(pairs.len(), 8), &solve(core.len(), 7));
}

#[test]
fn a_colinear_path_with_some_lengths_is_not_solved() {
    // The lengths fix frames 0 to 2, and leave the other spacings free.
    let centres = colinear();
    let pairs = all_pairs(centres.len());
    let (ii, jj, d, w) = edges(&centres, &pairs);
    let mut ell = lengths_of(&centres, &pairs);
    for (length, &(_, j)) in ell.iter_mut().zip(&pairs) {
        if j > 2 {
            *length = f64::NAN;
        }
    }
    assert_unsolved(TranslationGraph {
        edge_i: &ii,
        edge_j: &jj,
        directions: &d,
        weights: &w,
        lengths: Some(&ell),
        length_weights: Some(&w),
        n_frames: centres.len(),
    });
}

#[test]
fn a_wrong_length_is_reweighted_out_of_the_solve() {
    let centres = colinear();
    let pairs = all_pairs(centres.len());
    let (ii, jj, d, w) = edges(&centres, &pairs);
    let mut ell = lengths_of(&centres, &pairs);
    ell[0] *= 1.5;
    let error = |rounds| {
        let graph = TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: &d,
            weights: &w,
            lengths: Some(&ell),
            length_weights: Some(&w),
            n_frames: centres.len(),
        };
        // How far each frame is from its place, the path being one long.
        let x = average_translations(graph, rounds, &Progress::none())
            .unwrap()
            .centres;
        let at = |k: usize| (x[k][0] - x[0][0]) / (x[5][0] - x[0][0]);
        (0..6).fold(0.0, |worst: f64, k| {
            worst.max((at(k) - k as f64 / 5.0).abs())
        })
    };
    assert!(error(1) > 0.01);
    assert!(error(IRLS_ROUNDS) < 0.2 * error(1));
}

#[test]
fn directions_from_single_precision_give_the_centres() {
    let pairs = all_pairs(8);
    let (ii, jj, mut d, w) = edges(&TRUE_CENTRES, &pairs);
    round_to_single(&mut d);
    let out = average_translations(
        TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: &d,
            weights: &w,
            lengths: None,
            length_weights: None,
            n_frames: 8,
        },
        IRLS_ROUNDS,
        &Progress::none(),
    )
    .unwrap();
    assert!(out.census.solved);
    assert!(shape_error(&out.centres, &TRUE_CENTRES) < 1e-5);
}

#[test]
fn two_noisy_parts_that_share_a_frame_are_not_solved_together() {
    // Nothing states how the scale of one part compares with the other's, which
    // noise hides from the null space of the two together.
    let core = all_pairs(5);
    let mut pairs = core.clone();
    pairs.extend(all_pairs(4).iter().map(|&(i, j)| (i + 4, j + 4)));
    let alone = average(&TRUE_CENTRES[..5], &core, 0.01);
    assert_same_as_alone(&average(&TRUE_CENTRES, &pairs, 0.01), &alone);
}

#[test]
fn the_lengths_of_a_loose_part_do_not_move_the_constellation() {
    // Two parts that both state lengths, joined by an edge that states none, so
    // that nothing says how far apart they are. The second part's are three
    // times too long.
    let core = all_pairs(5);
    let mut pairs = core.clone();
    pairs.extend([(5, 6), (5, 7), (6, 7), (4, 5)]);
    let (ii, jj, mut d, w) = edges(&TRUE_CENTRES, &pairs);
    tilt_directions(&mut d, 0.01);
    let mut ell = lengths_of(&TRUE_CENTRES, &pairs);
    for (e, v) in ell.iter_mut().enumerate() {
        *v *= if e < core.len() {
            1.0 + 0.1 * (e as f64).sin()
        } else {
            3.0
        };
    }
    ell[13] = f64::NAN;
    let solve = |m: usize, n_frames| {
        average_translations(
            TranslationGraph {
                edge_i: &ii[..m],
                edge_j: &jj[..m],
                directions: &d[..3 * m],
                weights: &w[..m],
                lengths: Some(&ell[..m]),
                length_weights: Some(&w[..m]),
                n_frames,
            },
            IRLS_ROUNDS,
            &Progress::none(),
        )
        .unwrap()
    };
    assert_same_as_alone(&solve(14, 8), &solve(core.len(), 5));
}

/// The part chosen of a graph of `n` frames, from its edges and whether each
/// states a length.
fn part_of(n: usize, edges: &[(usize, usize, bool)]) -> Option<Vec<usize>> {
    let mut neighbours = vec![Vec::new(); n];
    for &(i, j, stated) in edges {
        neighbours[i].push((j, stated));
        neighbours[j].push((i, stated));
    }
    part_to_solve(&neighbours)
}

/// The edges of a ring through `frames`.
fn ring(frames: &[usize], stated: bool) -> Vec<(usize, usize, bool)> {
    let next = frames.iter().cycle().skip(1);
    frames
        .iter()
        .zip(next)
        .map(|(&i, &j)| (i, j, stated))
        .collect()
}

#[test]
fn the_part_is_the_largest_block_or_the_blocks_that_state_lengths() {
    let join = |parts: &[Vec<(usize, usize, bool)>]| parts.concat();
    // Rings of three and four frames that share frame 2.
    for (first, second, part) in [
        (false, false, vec![2, 3, 4, 5]),
        (true, false, vec![2, 3, 4, 5]),
        (false, true, vec![2, 3, 4, 5]),
        (true, true, vec![0, 1, 2, 3, 4, 5]),
    ] {
        let edges = join(&[ring(&[0, 1, 2], first), ring(&[2, 3, 4, 5], second)]);
        assert_eq!(part_of(6, &edges), Some(part));
    }
    // One stated edge of a block ties the block's scale to that of the others.
    let mut edges = join(&[ring(&[0, 1, 2], false), ring(&[2, 3, 4, 5], true)]);
    edges[0].2 = true;
    assert_eq!(part_of(6, &edges), Some(vec![0, 1, 2, 3, 4, 5]));
    // An edge between two rings joins them where all three state a length.
    for (stated, part) in [(true, (0..7).collect()), (false, vec![3, 4, 5, 6])] {
        let bridge = vec![(0, 3, stated)];
        let edges = join(&[ring(&[0, 1, 2], true), ring(&[3, 4, 5, 6], true), bridge]);
        assert_eq!(part_of(7, &edges), Some(part));
    }
    // Two rings of one size: the one with the lowest frame, whatever the order
    // of the edges.
    let two = [ring(&[4, 1, 5], false), ring(&[3, 2, 0], false)];
    assert_eq!(part_of(6, &join(&two)), Some(vec![0, 2, 3]));
    assert_eq!(
        part_of(6, &join(&[two[1].clone(), two[0].clone()])),
        Some(vec![0, 2, 3])
    );
    // Two frames count only where there are no others.
    assert_eq!(part_of(2, &[(1, 0, false)]), Some(vec![0, 1]));
    assert_eq!(part_of(3, &[(1, 0, false), (0, 1, false)]), None);
    assert_eq!(part_of(3, &[(0, 1, false), (1, 2, false)]), None);
    assert_eq!(part_of(2, &[]), None);
    assert_eq!(part_of(0, &[]), None);
}

#[test]
fn noise_hides_that_the_spacing_of_a_path_is_free() {
    let tilt = 1e-3;
    let path = average(&colinear(), &all_pairs(6), tilt).census;
    assert!(path.solved && path.loose_frames.is_empty());
    // The second eigenvalue of a graph whose directions fix it is far above
    // what noise contributes.
    let general = average(&TRUE_CENTRES, &all_pairs(8), tilt).census;
    assert!(general.lam2_rel > 10.0 * 8.0 * tilt * tilt);
    assert!(path.lam2_rel < 10.0 * 6.0 * tilt * tilt);
}

#[test]
fn the_directions_own_reading_names_the_same_loose_frames() {
    let mut centres = TRUE_CENTRES.to_vec();
    centres.push([0.0, 2.0, 0.0]);
    let mut pairs = all_pairs(8);
    pairs.push((0, 8));
    let (ii, jj, d, w) = edges(&centres, &pairs);
    let graph = TranslationGraph {
        edge_i: &ii,
        edge_j: &jj,
        directions: &d,
        weights: &w,
        lengths: None,
        length_weights: None,
        n_frames: 9,
    };
    let alone = direction_reading(graph, &Progress::none()).unwrap();
    assert_eq!(alone.loose_frames, [8]);
    let solve = average_translations(graph, 1, &Progress::none())
        .unwrap()
        .census;
    assert_eq!(
        alone,
        AveragingCensus {
            solved: false,
            ..solve
        }
    );
}

#[test]
fn a_contradicted_edge_is_reweighted_out_of_the_solve() {
    let pairs = all_pairs(TRUE_CENTRES.len());
    let (ii, jj, mut d, w) = edges(&TRUE_CENTRES, &pairs);
    // One edge reversed and tilted perpendicular to the truth, at the same
    // base weight as every other edge.
    let bad = pairs
        .iter()
        .position(|&p| p == (2, 5))
        .expect("edge (2, 5)");
    let good = Vector3::new(d[3 * bad], d[3 * bad + 1], d[3 * bad + 2]);
    let tilted = (-good + Vector3::new(0.0, 0.9, 0.0)).normalize();
    d[3 * bad] = tilted.x;
    d[3 * bad + 1] = tilted.y;
    d[3 * bad + 2] = tilted.z;
    let out = average_translations(
        TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: &d,
            weights: &w,
            lengths: None,
            length_weights: None,
            n_frames: TRUE_CENTRES.len(),
        },
        IRLS_ROUNDS,
        &Progress::none(),
    )
    .unwrap();
    // The contradicted edge is the one the graph disagrees with most, and the
    // rest of the constellation survives it.
    let worst = out
        .residual
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("a non-empty graph")
        .0;
    assert_eq!(worst, bad);
    assert!(shape_error(&out.centres, &TRUE_CENTRES) < 5e-2);
}

#[test]
fn a_graph_stating_no_baseline_solves_nothing() {
    let ii = [0u32, 1];
    let jj = [1u32, 2];
    let d = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let w = [0.0, 0.0];
    let out = average_translations(
        TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: &d,
            weights: &w,
            lengths: None,
            length_weights: None,
            n_frames: 3,
        },
        IRLS_ROUNDS,
        &Progress::none(),
    )
    .unwrap();
    assert!(!out.census.solved);
    assert!(out.centres.is_empty());
    assert_eq!(out.census.loose_frames, [0, 1, 2]);

    // Nor does a direction with no weight and a length.
    let graph = TranslationGraph {
        edge_i: &[0],
        edge_j: &[1],
        directions: &[1.0, 0.0, 0.0],
        weights: &[0.0],
        lengths: Some(&[1.0]),
        length_weights: Some(&[1.0]),
        n_frames: 2,
    };
    assert_unsolved(graph);
}

#[test]
fn two_runs_of_the_averaging_are_bit_identical() {
    let pairs = all_pairs(TRUE_CENTRES.len());
    let (ii, jj, d, w) = edges(&TRUE_CENTRES, &pairs);
    let graph = TranslationGraph {
        edge_i: &ii,
        edge_j: &jj,
        directions: &d,
        weights: &w,
        lengths: None,
        length_weights: None,
        n_frames: TRUE_CENTRES.len(),
    };
    let a = average_translations(graph, IRLS_ROUNDS, &Progress::none()).unwrap();
    let b = average_translations(graph, IRLS_ROUNDS, &Progress::none()).unwrap();
    assert_eq!(a, b);
}

// ── Relative lengths ──────────────────────────────────────────────────────

/// Four frames on a line at deliberately UNEVEN spacing, so the lengths carry
/// something the directions cannot: every baseline of them points the same way.
const SPACED: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.5, 0.0, 0.0],
    [4.0, 0.0, 0.0],
];

fn cloud() -> Vec<[f64; 3]> {
    (0..40)
        .map(|k| {
            let t = k as f64 / 39.0;
            [-6.0 + 12.0 * t, -4.0 + 8.0 * t, -(9.0 + 21.0 * t)]
        })
        .collect()
}

/// The depth rows of every pair, read the way an edge reads them: with `c_i`
/// at the origin and `c_j` at `+d`, so both depths are in units of the pair's
/// own baseline. `point_shift` moves edge zero's points out of everyone else's
/// numbering, which is how a lone edge is built.
fn depth_rows(centres: &[[f64; 3]], point_shift: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<f64>) {
    let pts = cloud();
    let pairs = all_pairs(centres.len());
    let (mut ee, mut ff, mut pp, mut zz) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (e, &(i, j)) in pairs.iter().enumerate() {
        let ci = Vector3::from_row_slice(&centres[i as usize]);
        let cj = Vector3::from_row_slice(&centres[j as usize]);
        let base = (cj - ci).norm();
        let shift = if e == 0 { point_shift } else { 0 };
        for (c, p) in pts.iter().enumerate() {
            let p = Vector3::from_row_slice(p);
            // Both rays meet exactly, so each depth is the true range over the
            // pair's own baseline.
            ee.push(e as u32);
            ff.push(i);
            pp.push(c as u32 + shift);
            zz.push((p - ci).norm() / base);
            ee.push(e as u32);
            ff.push(j);
            pp.push(c as u32 + shift);
            zz.push((p - cj).norm() / base);
        }
    }
    (ee, ff, pp, zz)
}

#[test]
fn the_depths_state_the_ratio_of_the_baselines() {
    let (ee, ff, pp, zz) = depth_rows(&SPACED, 0);
    let pairs = all_pairs(SPACED.len());
    let out = relative_lengths(
        DepthRows {
            edge_of_row: &ee,
            frame_of_row: &ff,
            point_of_row: &pp,
            depth_of_row: &zz,
            n_edges: pairs.len(),
        },
        LENGTH_IRLS_ROUNDS,
        MIN_TIED_ROWS,
    )
    .unwrap();
    let truth = lengths_of(&SPACED, &pairs);
    assert!(out.lengths.iter().all(|v| v.is_finite()));
    let med = median(&out.lengths);
    for (got, want) in out.lengths.iter().zip(&truth) {
        assert!((got / med - want).abs() < 1e-9, "{got} vs {want}");
    }
    // The fit explains its own rows, so the scatter it leaves is nothing.
    assert!(out.scatter.iter().all(|&v| v < 1e-9));
    assert!(out.n_tied.iter().all(|&v| v > 0));
}

#[test]
fn an_edge_that_shares_no_point_states_no_length() {
    // One edge is given points nobody else saw, so nothing ties its depths to
    // another baseline: a length for it would be invented rather than read.
    let (ee, ff, pp, zz) = depth_rows(&SPACED, 10_000);
    let pairs = all_pairs(SPACED.len());
    let out = relative_lengths(
        DepthRows {
            edge_of_row: &ee,
            frame_of_row: &ff,
            point_of_row: &pp,
            depth_of_row: &zz,
            n_edges: pairs.len(),
        },
        LENGTH_IRLS_ROUNDS,
        MIN_TIED_ROWS,
    )
    .unwrap();
    assert!(out.lengths[0].is_nan());
    assert_eq!(out.n_tied[0], 0);
    assert!(out.lengths[1..].iter().all(|v| v.is_finite()));
}

#[test]
fn a_graph_with_no_tied_row_states_nothing() {
    let ee = [0u32, 0, 0, 1, 1, 1];
    let ff = [0u32, 0, 0, 1, 1, 1];
    let pp = [0u32, 1, 2, 3, 4, 5];
    let zz = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let out = relative_lengths(
        DepthRows {
            edge_of_row: &ee,
            frame_of_row: &ff,
            point_of_row: &pp,
            depth_of_row: &zz,
            n_edges: 2,
        },
        LENGTH_IRLS_ROUNDS,
        MIN_TIED_ROWS,
    )
    .unwrap();
    assert!(out.lengths.iter().all(|v| v.is_nan()));
    assert!(out.scatter.iter().all(|v| v.is_nan()));
    assert_eq!(out.n_tied, vec![0, 0]);
}

#[test]
fn a_wild_depth_moves_nothing() {
    let (ee, ff, pp, mut zz) = depth_rows(&SPACED, 0);
    let pairs = all_pairs(SPACED.len());
    let clean = relative_lengths(
        DepthRows {
            edge_of_row: &ee,
            frame_of_row: &ff,
            point_of_row: &pp,
            depth_of_row: &zz,
            n_edges: pairs.len(),
        },
        LENGTH_IRLS_ROUNDS,
        MIN_TIED_ROWS,
    )
    .unwrap();
    let of_two: Vec<usize> = (0..ee.len()).filter(|&r| ee[r] == 2).collect();
    for &r in &of_two[..of_two.len() / 6] {
        zz[r] *= 1000.0;
    }
    let dirty = relative_lengths(
        DepthRows {
            edge_of_row: &ee,
            frame_of_row: &ff,
            point_of_row: &pp,
            depth_of_row: &zz,
            n_edges: pairs.len(),
        },
        LENGTH_IRLS_ROUNDS,
        MIN_TIED_ROWS,
    )
    .unwrap();
    for (a, b) in dirty.lengths.iter().zip(&clean.lengths) {
        assert!((a - b).abs() < 1e-3 * b.abs(), "{a} vs {b}");
    }
    // The edge that carries the wild rows is the one whose scatter shows it.
    let worst = dirty
        .scatter
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("a non-empty graph")
        .0;
    assert_eq!(worst, 2);
}

// ── Orientation ───────────────────────────────────────────────────────────

/// Frames along a short arc, points in front of every one of them.
fn constellation() -> (Vec<f64>, Vec<f64>, Vec<u32>, Vec<u32>) {
    let n_frames = 5u32;
    let centres: Vec<f64> = (0..n_frames)
        .flat_map(|f| [0.6 * f as f64, 0.0, 0.0])
        .collect();
    let pts: Vec<[f64; 3]> = (0..9)
        .map(|k| {
            let t = k as f64 / 8.0;
            [-2.0 + 4.0 * t, -1.0 + 2.0 * t, -6.0]
        })
        .collect();
    let (mut rays, mut pof, mut fof) = (Vec::new(), Vec::new(), Vec::new());
    for f in 0..n_frames {
        let c = Vector3::new(0.6 * f as f64, 0.0, 0.0);
        for (k, p) in pts.iter().enumerate() {
            let u = (Vector3::from_row_slice(p) - c).normalize();
            rays.extend_from_slice(&[u.x, u.y, u.z]);
            pof.push(k as u32);
            fof.push(f);
        }
    }
    (centres, rays, pof, fof)
}

#[test]
fn the_right_way_up_reads_positive() {
    let (centres, rays, pof, fof) = constellation();
    let got = orientation_reading(
        OrientationRays {
            centres: &centres,
            rays_world: &rays,
            point_of_ray: &pof,
            frame_of_ray: &fof,
        },
        0.5f64.to_radians(),
    )
    .unwrap();
    assert!(got.angw > 0.0);
    assert_eq!(got.obs_frac, 1.0);
    assert_eq!(got.margin_frac, 1.0);
    assert_eq!(got.points, 9);
    assert_eq!(got.behind, 0);
    assert_eq!(got.thin, 0);
}

#[test]
fn reflecting_the_centres_negates_the_reading_exactly() {
    let (centres, rays, pof, fof) = constellation();
    let flipped: Vec<f64> = centres.iter().map(|v| -v).collect();
    let bound = 0.5f64.to_radians();
    let up = orientation_reading(
        OrientationRays {
            centres: &centres,
            rays_world: &rays,
            point_of_ray: &pof,
            frame_of_ray: &fof,
        },
        bound,
    )
    .unwrap();
    let down = orientation_reading(
        OrientationRays {
            centres: &flipped,
            rays_world: &rays,
            point_of_ray: &pof,
            frame_of_ray: &fof,
        },
        bound,
    )
    .unwrap();
    assert_eq!(down.angw, -up.angw);
    assert_eq!(down.obs_front, up.obs_total - up.obs_front);
    assert_eq!(down.margin_frac, up.margin_frac);
}

// ── What is refused ───────────────────────────────────────────────────────

/// Two edges over three frames, which every refusal below spoils one part of.
const TWO_EDGES: TranslationGraph<'static> = TranslationGraph {
    edge_i: &[0, 1],
    edge_j: &[1, 2],
    directions: &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    weights: &[1.0, 1.0],
    lengths: Some(&[1.0, 1.0]),
    length_weights: Some(&[1.0, 1.0]),
    n_frames: 3,
};

#[test]
fn a_graph_that_does_not_fit_together_is_refused() {
    assert!(average_translations(TWO_EDGES, 1, &Progress::none()).is_ok());
    assert!(direction_reading(TWO_EDGES, &Progress::none()).is_ok());
    let cases = [
        (
            TranslationGraph {
                edge_j: &[1],
                ..TWO_EDGES
            },
            "edge_j must have one entry per edge, got 1 for 2 edges",
        ),
        (
            TranslationGraph {
                directions: &[1.0, 0.0, 0.0, 0.0, 1.0],
                ..TWO_EDGES
            },
            "directions must hold three components per edge, got 5 values for 2 edges",
        ),
        (
            TranslationGraph {
                weights: &[1.0; 3],
                ..TWO_EDGES
            },
            "weights must have one entry per edge, got 3 for 2 edges",
        ),
        (
            TranslationGraph {
                edge_j: &[1, 3],
                ..TWO_EDGES
            },
            "edge index 3 at row 1 is outside n_frames = 3",
        ),
        (
            TranslationGraph {
                edge_i: &[0, 2],
                ..TWO_EDGES
            },
            "edge row 1 joins frame 2 to itself",
        ),
        (
            TranslationGraph {
                directions: &[1.0, 0.0, 0.0, 0.0, 2.0, 0.0],
                ..TWO_EDGES
            },
            "direction row 1 has norm 2, which is not unit",
        ),
        (
            TranslationGraph {
                directions: &[f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0],
                ..TWO_EDGES
            },
            "direction row 0 has norm NaN, which is not unit",
        ),
        (
            TranslationGraph {
                weights: &[1.0, f64::NAN],
                ..TWO_EDGES
            },
            "weights[1] = NaN is negative or not finite",
        ),
        (
            TranslationGraph {
                weights: &[f64::INFINITY, 1.0],
                ..TWO_EDGES
            },
            "weights[0] = inf is negative or not finite",
        ),
        (
            TranslationGraph {
                weights: &[1.0, -0.5],
                ..TWO_EDGES
            },
            "weights[1] = -0.5 is negative or not finite",
        ),
        (
            TranslationGraph {
                edge_i: &[0, 0],
                edge_j: &[1, 1],
                weights: &[f64::MAX, f64::MAX],
                lengths: None,
                n_frames: 2,
                ..TWO_EDGES
            },
            "the weights, lengths or length_weights are too large: the form built from them \
             overflows",
        ),
    ];
    for (graph, message) in cases {
        let error = average_translations(graph, 1, &Progress::none()).unwrap_err();
        assert_eq!(error.to_string(), message);
        let error = direction_reading(graph, &Progress::none()).unwrap_err();
        assert_eq!(error.to_string(), message);
    }
}

/// Checked before the form is built: without the limit, a solve of this many
/// frames would run for hours rather than fail.
#[test]
fn more_frames_than_the_bound_are_refused() {
    let graph = TranslationGraph {
        n_frames: MAX_AVERAGING_FRAMES + 1,
        ..TWO_EDGES
    };
    assert_eq!(
        graph.unpack().unwrap_err().to_string(),
        "n_frames = 4097 exceeds the 4096 frames the dense solve takes"
    );
}

#[test]
fn lengths_that_do_not_fit_the_edges_are_refused_by_the_solve_alone() {
    let cases = [
        (
            TranslationGraph {
                lengths: Some(&[1.0]),
                ..TWO_EDGES
            },
            "lengths must have one entry per edge, got 1 for 2 edges",
        ),
        (
            TranslationGraph {
                length_weights: Some(&[1.0; 3]),
                ..TWO_EDGES
            },
            "length_weights must have one entry per edge, got 3 for 2 edges",
        ),
        (
            TranslationGraph {
                lengths: Some(&[1e200, 1.0]),
                ..TWO_EDGES
            },
            "the weights, lengths or length_weights are too large: the form built from them \
             overflows",
        ),
        // `a L^2` overflows and `(a L)^2` does not, so the form itself is finite.
        (
            TranslationGraph {
                lengths: Some(&[1e160, 1e160]),
                length_weights: Some(&[1e-10, 1e-10]),
                ..TWO_EDGES
            },
            "the weights, lengths or length_weights are too large: the form built from them \
             overflows",
        ),
        (
            TranslationGraph {
                lengths: Some(&[1e-170, 1e-170]),
                ..TWO_EDGES
            },
            "the lengths or length_weights are too small: the products that eliminate the \
             scale of the lengths underflow",
        ),
        // `(a L)^2` underflows and `a L^2` does not.
        (
            TranslationGraph {
                lengths: Some(&[1e20, 1e20]),
                length_weights: Some(&[1e-200, 1e-200]),
                ..TWO_EDGES
            },
            "the lengths or length_weights are too small: the products that eliminate the \
             scale of the lengths underflow",
        ),
        // The length weights over the largest weight underflow to zero, which
        // is not the same as stating no length.
        (
            TranslationGraph {
                weights: &[1e200, 1e200],
                lengths: Some(&[1.0, 1.0]),
                length_weights: Some(&[1e-130, 1e-130]),
                ..TWO_EDGES
            },
            "the lengths or length_weights are too small: the products that eliminate the \
             scale of the lengths underflow",
        ),
    ];
    for (graph, message) in cases {
        let error = average_translations(graph, 1, &Progress::none()).unwrap_err();
        assert_eq!(error.to_string(), message);
        // The direction reading ignores the lengths.
        assert!(direction_reading(graph, &Progress::none()).is_ok());
    }
    assert_eq!(
        average_translations(TWO_EDGES, 0, &Progress::none()),
        Err(TranslationAveragingError::NoRounds)
    );
}

#[test]
fn a_graph_whose_decomposition_is_not_finite_is_refused() {
    // Every entry of the form is finite, and its eigenvalues are NaN.
    let direction = [
        -0.6341728218585901,
        0.7046374468562167,
        -0.31829373305779257,
    ];
    let graph = TranslationGraph {
        edge_i: &[0, 1, 2, 3],
        edge_j: &[1, 2, 3, 4],
        directions: &direction.repeat(4),
        weights: &[1.0, 1e-100, 1e-100, 1e-100],
        lengths: Some(&[6.801001477850509e35, 1.0, 1.0, 1.0]),
        length_weights: Some(&[6.0912350028708e56, 1e-100, 1e-100, 1e-100]),
        n_frames: 5,
    };
    assert_eq!(
        average_translations(graph, 3, &Progress::none()),
        Err(TranslationAveragingError::SolveNotFinite)
    );
}

#[test]
fn centres_that_are_not_finite_are_refused() {
    // The two heavy edges state opposite directions and cancel in the scale
    // gauge, which leaves it to the light one: the centres are about 1e156
    // apart, so its residual, whose square overflows, is infinite.
    let graph = |weights| TranslationGraph {
        edge_i: &[0, 0, 0],
        edge_j: &[1, 1, 1],
        directions: &[1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.6, 0.8, 0.0],
        weights,
        lengths: None,
        length_weights: None,
        n_frames: 2,
    };
    assert!(
        average_translations(graph(&[1e100, 1e100, 1.0]), 1, &Progress::none())
            .unwrap()
            .census
            .solved
    );
    assert_eq!(
        average_translations(graph(&[1e100, 1e100, 1e-56]), 1, &Progress::none()),
        Err(TranslationAveragingError::SolveNotFinite)
    );
    // The square of what the light edge leaves in the gauge is zero, which does
    // not make this a graph that states no baseline.
    assert_eq!(
        average_translations(graph(&[1e100, 1e100, 1e-70]), 1, &Progress::none()),
        Err(TranslationAveragingError::SolveNotFinite)
    );
}

/// Weights of `scale` on every edge of an exact graph, with a length on every
/// edge or on none.
fn at_weights_of(
    scale: f64,
    with_lengths: bool,
) -> Result<TranslationAveraging, TranslationAveragingError> {
    let pairs = all_pairs(TRUE_CENTRES.len());
    let (ii, jj, d, _) = edges(&TRUE_CENTRES, &pairs);
    let lengths = lengths_of(&TRUE_CENTRES, &pairs);
    let weights = vec![scale; ii.len()];
    average_translations(
        TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: &d,
            weights: &weights,
            lengths: with_lengths.then_some(&lengths),
            length_weights: with_lengths.then_some(&weights),
            n_frames: TRUE_CENTRES.len(),
        },
        IRLS_ROUNDS,
        &Progress::none(),
    )
}

#[test]
fn only_the_ratios_of_the_weights_matter() {
    for with_lengths in [false, true] {
        let one = at_weights_of(1.0, with_lengths).unwrap();
        // A power of two changes no bit but the eigenvalue's size.
        for scale in [2f64.powi(-1000), 2f64.powi(1000)] {
            let out = at_weights_of(scale, with_lengths).unwrap();
            assert_eq!(out.census.lam_max, one.census.lam_max * scale);
            assert_eq!(out.centres, one.centres);
            assert_eq!(out.lambda, one.lambda);
            assert_eq!(out.residual, one.residual);
        }
        // The first is below the smallest normal number.
        for scale in [1e-320, 1e-165, 1e160, 1e300] {
            let out = at_weights_of(scale, with_lengths).unwrap();
            assert!(out.census.solved, "{scale}");
            assert!(shape_error(&out.centres, &TRUE_CENTRES) < 1e-9, "{scale}");
        }
        // The eigenvalue is several times the weights, so no `f64` holds it.
        assert_eq!(
            at_weights_of(1e308, with_lengths),
            Err(TranslationAveragingError::FormOverflow)
        );
    }
}

/// The weighted mean baseline is taken with the weights of the last round on
/// both sides, which are those that the round before it leaves.
#[test]
fn the_weighted_mean_baseline_of_the_last_round_is_one() {
    let out = average(&[[0.0; 3], [1.0, 2.0, 3.0]], &[(0, 1)], 0.0);
    assert!((out.lambda[0] - 1.0).abs() < 1e-12);

    let (ii, jj, mut d, w) = edges(&TRUE_CENTRES, &all_pairs(TRUE_CENTRES.len()));
    tilt_directions(&mut d, 0.01);
    let run = |rounds| {
        let graph = TranslationGraph {
            edge_i: &ii,
            edge_j: &jj,
            directions: &d,
            weights: &w,
            lengths: None,
            length_weights: None,
            n_frames: TRUE_CENTRES.len(),
        };
        average_translations(graph, rounds, &Progress::none()).unwrap()
    };
    let (before, last) = (run(IRLS_ROUNDS - 1), run(IRLS_ROUNDS));
    let floor = median(&before.residual);
    let weights = before.residual.iter().map(|r| 10.0 / (1.0 + r / floor));
    let (mut sum, mut projected) = (0.0, 0.0);
    for (w, lambda) in weights.zip(&last.lambda) {
        sum += w;
        projected += w * lambda;
    }
    assert!((projected / sum - 1.0).abs() < 1e-9, "{}", projected / sum);
}

#[test]
fn a_stated_length_that_is_no_distance_is_refused() {
    for (length, message) in [
        (-0.5, "lengths[1] = -0.5 is negative or infinite"),
        (f64::INFINITY, "lengths[1] = inf is negative or infinite"),
    ] {
        let lengths = [1.0, length];
        let stated = TranslationGraph {
            lengths: Some(&lengths),
            ..TWO_EDGES
        };
        let error = average_translations(stated, 1, &Progress::none()).unwrap_err();
        assert_eq!(error.to_string(), message);
        assert!(direction_reading(stated, &Progress::none()).is_ok());
        // A length of no weight is not read.
        let unread = TranslationGraph {
            length_weights: Some(&[1.0, 0.0]),
            ..stated
        };
        let census = average_translations(unread, 1, &Progress::none())
            .unwrap()
            .census;
        assert_eq!(census.n_lengths, 1);
    }
}

#[test]
fn the_rounds_are_counted_and_a_cancel_stops_before_the_next() {
    let (ii, jj, d, w) = edges(&TRUE_CENTRES, &all_pairs(TRUE_CENTRES.len()));
    let graph = TranslationGraph {
        edge_i: &ii,
        edge_j: &jj,
        directions: &d,
        weights: &w,
        lengths: None,
        length_weights: None,
        n_frames: TRUE_CENTRES.len(),
    };
    // Cancelled when `stop_at` rounds are counted.
    let run = |stop_at: u64| {
        let flag = AtomicBool::new(false);
        let counts = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Count { done, total, unit } = event {
                assert_eq!((total, unit), (Some(3), "rounds"));
                counts.lock().unwrap().push(done);
                flag.store(done == stop_at, Ordering::Relaxed);
            }
        };
        let out = average_translations(graph, 3, &Progress::to(&sink).cancelled_by(&flag));
        (
            out.map(|out| out.census.solved),
            counts.into_inner().unwrap(),
        )
    };
    assert_eq!(run(u64::MAX), (Ok(true), vec![0, 1, 2, 3]));
    let cancelled = Err(TranslationAveragingError::Cancelled);
    assert_eq!(run(0), (cancelled.clone(), vec![0]));
    assert_eq!(run(2), (cancelled, vec![0, 1, 2]));

    let flag = AtomicBool::new(true);
    assert_eq!(
        direction_reading(graph, &Progress::none().cancelled_by(&flag)),
        Err(TranslationAveragingError::Cancelled)
    );
    let phases = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, .. } = event {
            phases.lock().unwrap().push(phase.to_string());
        }
    };
    direction_reading(graph, &Progress::to(&sink)).unwrap();
    assert_eq!(phases.into_inner().unwrap(), ["decompose"]);
}

#[test]
fn zero_weights_and_lengths_are_not_out_of_range() {
    // The zero weight leaves the second edge its length alone, which does not
    // say where frame 2 is.
    let graph = TranslationGraph {
        weights: &[1.0, 0.0],
        ..TWO_EDGES
    };
    assert_eq!(
        average_translations(graph, 1, &Progress::none())
            .unwrap()
            .census
            .n_lengths,
        2
    );
    // Lengths of zero leave nothing to eliminate, which is no underflow, and
    // NaN length weights state no length.
    for (lengths, length_weights, n_lengths) in [
        (&[0.0, 0.0], &[1.0, 1.0], 2),
        (&[1.0, 1.0], &[f64::NAN, f64::NAN], 0),
    ] {
        let graph = TranslationGraph {
            lengths: Some(lengths),
            length_weights: Some(length_weights),
            ..TWO_EDGES
        };
        let census = average_translations(graph, 1, &Progress::none())
            .unwrap()
            .census;
        assert_eq!(census.n_lengths, n_lengths);
    }
}

#[test]
fn a_graph_of_no_frames_states_nothing() {
    let graph = TranslationGraph {
        edge_i: &[],
        edge_j: &[],
        directions: &[],
        weights: &[],
        lengths: None,
        length_weights: None,
        n_frames: 0,
    };
    let out = average_translations(graph, IRLS_ROUNDS, &Progress::none()).unwrap();
    assert!(out.centres.is_empty());
    for census in [
        out.census,
        direction_reading(graph, &Progress::none()).unwrap(),
    ] {
        assert!(!census.solved);
        assert_eq!((census.lam_max, census.n_null), (0.0, 0));
        assert!(census.lam1_rel.is_nan());
    }
}

/// Two edges, each seeing the same three points from frame zero.
const TIED_ROWS: DepthRows<'static> = DepthRows {
    edge_of_row: &[0, 0, 0, 1, 1, 1],
    frame_of_row: &[0; 6],
    point_of_row: &[0, 1, 2, 0, 1, 2],
    depth_of_row: &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0],
    n_edges: 2,
};

#[test]
fn depth_rows_that_do_not_fit_together_are_refused() {
    assert!(relative_lengths(TIED_ROWS, 1, MIN_TIED_ROWS).is_ok());
    let cases = [
        (
            DepthRows {
                frame_of_row: &[0; 5],
                ..TIED_ROWS
            },
            "frame_of_row must have one entry per row, got 5 for 6 rows",
        ),
        (
            DepthRows {
                point_of_row: &[0; 7],
                ..TIED_ROWS
            },
            "point_of_row must have one entry per row, got 7 for 6 rows",
        ),
        (
            DepthRows {
                depth_of_row: &[],
                ..TIED_ROWS
            },
            "depth_of_row must have one entry per row, got 0 for 6 rows",
        ),
        (
            DepthRows {
                n_edges: 1,
                ..TIED_ROWS
            },
            "edge_of_row[3] = 1 is outside [0, 1)",
        ),
        (
            DepthRows {
                depth_of_row: &[1.0, 2.0, 3.0, 2.0, 0.0, 6.0],
                ..TIED_ROWS
            },
            "depth_of_row[4] = 0 is not finite and positive",
        ),
        (
            DepthRows {
                depth_of_row: &[1.0, 2.0, f64::INFINITY, 2.0, 4.0, 6.0],
                ..TIED_ROWS
            },
            "depth_of_row[2] = inf is not finite and positive",
        ),
        (
            DepthRows {
                n_edges: MAX_LENGTH_EDGES + 1,
                ..TIED_ROWS
            },
            "n_edges = 8386561 exceeds 8386560, every pair of 4096 frames",
        ),
    ];
    for (rows, message) in cases {
        let error = relative_lengths(rows, 1, MIN_TIED_ROWS).unwrap_err();
        assert_eq!(error.to_string(), message);
    }
}

#[test]
fn a_length_that_no_f64_holds_is_refused() {
    // Each edge's depths are the ratio of the two apart, and each length is the
    // square root of that from their median.
    let lengths = |near: f64, far: f64| {
        let rows = DepthRows {
            depth_of_row: &[near, near, near, far, far, far],
            ..TIED_ROWS
        };
        relative_lengths(rows, LENGTH_IRLS_ROUNDS, MIN_TIED_ROWS)
    };
    let out = lengths(1e-150, 1e150).unwrap().lengths;
    assert!(out.iter().all(|l| l.is_finite() && *l > 0.0), "{out:?}");
    assert_eq!(
        lengths(1e-310, 1.7e308).unwrap_err().to_string(),
        "the depths of edge 0 are too far in size from those of the other edges: its \
         relative length is not a finite positive number"
    );
}

#[test]
fn a_floor_above_every_count_leaves_no_length() {
    // Past `i64::MAX` the floor is still a floor: no edge reaches it.
    let out = relative_lengths(TIED_ROWS, 1, usize::MAX).unwrap();
    assert!(out.lengths.iter().all(|v| v.is_nan()));
    assert_eq!(out.n_tied, [3, 3]);
}

/// Two frames that see one point, and a third that alone sees another.
const THREE_RAYS: OrientationRays<'static> = OrientationRays {
    centres: &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
    rays_world: &[0.6, 0.0, -0.8, -0.6, 0.0, -0.8, 0.0, 0.0, -1.0],
    point_of_ray: &[0, 0, 1],
    frame_of_ray: &[0, 1, 2],
};

#[test]
fn rays_that_do_not_fit_together_are_refused() {
    let reading = orientation_reading(THREE_RAYS, 0.01).unwrap();
    assert_eq!((reading.points, reading.obs_total), (1, 2));
    let cases = [
        (
            OrientationRays {
                frame_of_ray: &[0, 1],
                ..THREE_RAYS
            },
            "frame_of_ray must have one entry per ray, got 2 for 3 rays",
        ),
        (
            OrientationRays {
                rays_world: &[0.0; 10],
                ..THREE_RAYS
            },
            "rays_world must hold three components per ray, got 10 values for 3 rays",
        ),
        (
            OrientationRays {
                centres: &[0.0; 8],
                ..THREE_RAYS
            },
            "centres must hold three components per frame, got 8 values",
        ),
        (
            OrientationRays {
                frame_of_ray: &[0, 1, 3],
                ..THREE_RAYS
            },
            "frame_of_ray[2] = 3 is outside [0, 3)",
        ),
        (
            OrientationRays {
                rays_world: &[0.6, 0.0, -0.8, f64::NAN, 0.0, -0.8, 0.0, 0.0, -1.0],
                ..THREE_RAYS
            },
            "rays_world row 1 has norm NaN, which is not unit",
        ),
        (
            OrientationRays {
                rays_world: &[1.2, 0.0, -1.6, -0.6, 0.0, -0.8, 0.0, 0.0, -1.0],
                ..THREE_RAYS
            },
            "rays_world row 0 has norm 2, which is not unit",
        ),
        (
            OrientationRays {
                centres: &[0.0, 0.0, 0.0, 1.0, f64::INFINITY, 0.0, 2.0, 0.0, 0.0],
                ..THREE_RAYS
            },
            "centres row 1, which ray 1 is seen from, has a coordinate that is not finite",
        ),
    ];
    for (rays, message) in cases {
        let error = orientation_reading(rays, 0.01).unwrap_err();
        assert_eq!(error.to_string(), message);
    }
    assert_eq!(
        orientation_reading(THREE_RAYS, f64::NAN),
        Err(TranslationAveragingError::AngularBound)
    );
}

#[test]
fn a_ray_and_a_centre_no_reading_uses_are_not_checked() {
    // The third frame's one ray is its point's only one, so the point is not
    // solved and neither the ray nor the frame's centre is read.
    let unplaced = OrientationRays {
        centres: &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, f64::NAN, f64::NAN, f64::NAN],
        rays_world: &[0.6, 0.0, -0.8, -0.6, 0.0, -0.8, f64::NAN, 0.0, 0.0],
        ..THREE_RAYS
    };
    assert_eq!(
        orientation_reading(unplaced, 0.01),
        orientation_reading(THREE_RAYS, 0.01)
    );
}
