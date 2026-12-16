// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::AtomicBool;

use nalgebra::{Rotation3, Unit};

use super::test_scenes::{
    aligned_rotation_errors, far_field_scene, rx, ry, test_cam, Lcg, Scene, F0, H, W,
};
use super::*;
use crate::camera::CameraModel;

fn scene() -> Scene {
    far_field_scene(10, 130, 160, 0.2, &mut Lcg(11))
}

/// `rotation_init`'s candidate pairs of a scene.
fn candidates_of(scene: &Scene) -> Vec<[u32; 2]> {
    let covisible =
        covisible_image_pairs(&scene.cluster, &scene.image, &scene.pos, &Progress::none()).unwrap();
    let diagonal = (W as f64).hypot(H as f64);
    rotation_edge_candidates_by_displacement(&covisible, diagonal, &Default::default())
        .unwrap()
        .image_pairs()
}

fn edges_of(scene: &Scene) -> HomographyRotationEdges {
    homography_rotation_edges(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &candidates_of(scene),
        W,
        H,
        F0,
        &HomographyRotationEdgesOptions::default(),
        &Progress::none(),
    )
    .expect("the scene's arrays are consistent")
}

fn angle_deg(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    rotation_angle(&(a * b.transpose())).to_degrees()
}

// ── Rotation edges ───────────────────────────────────────────────────────────

/// The edge builders' per-image lists keep an image's last observation of a
/// cluster it observes twice, as the pair table does, even with another
/// image's observation between the two.
#[test]
fn image_clusters_keep_the_last_observation_of_a_repeat() {
    let lists = image_clusters_of(
        &[0, 0, 0, 1],
        &[0, 1, 0, 1],
        &[[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
        2,
    )
    .unwrap();
    assert_eq!(
        lists,
        vec![
            vec![(0, [3.0, 3.0])],
            vec![(0, [2.0, 2.0]), (1, [4.0, 4.0])]
        ]
    );
}

/// Each edge's rotation is the pair's true relative rotation, and its far
/// field is the far cloud.
#[test]
fn homography_edges_recover_pair_rotations_and_far_field() {
    let scene = scene();
    let out = edges_of(&scene);
    assert!(out.edges.len() >= 9, "{} edges", out.edges.len());
    assert_eq!(out.edges.len(), out.correspondences.len());
    let (mut far_far, mut far_total, mut near_near, mut near_total) = (0, 0, 0, 0);
    for (e, c) in out.edges.iter().zip(&out.correspondences) {
        assert!(e.image_a < e.image_b);
        let (pa, pb) = (
            &scene.poses[e.image_a as usize],
            &scene.poses[e.image_b as usize],
        );
        let err = angle_deg(&e.rotation, &(pb.r * pa.r.transpose()));
        assert!(
            err < 0.3,
            "edge {}-{} off by {err} deg",
            e.image_a,
            e.image_b
        );
        let n = c.cluster_indexes.len();
        assert_eq!(
            (c.positions_a.len(), c.positions_b.len(), c.far_field.len()),
            (n, n, n)
        );
        assert!(c.cluster_indexes.windows(2).all(|w| w[0] < w[1]));
        for (&cid, &far) in c.cluster_indexes.iter().zip(&c.far_field) {
            let is_far_cloud = cid >= scene.far_cid_start;
            if far {
                far_total += 1;
                far_far += is_far_cloud as usize;
            } else {
                near_total += 1;
                near_near += !is_far_cloud as usize;
            }
        }
    }
    assert!(
        far_far * 10 >= far_total * 9,
        "far field {far_far}/{far_total}"
    );
    assert!(
        near_near * 10 >= near_total * 9,
        "near field {near_near}/{near_total}"
    );
}

#[test]
fn homography_edges_are_deterministic_and_report_progress() {
    let scene = scene();
    let a = edges_of(&scene);
    let counts = std::sync::Mutex::new(Vec::new());
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Count { done, total, .. } = event {
            counts.lock().unwrap().push((done, total));
        }
    };
    let pairs = candidates_of(&scene);
    let b = homography_rotation_edges(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &pairs,
        W,
        H,
        F0,
        &HomographyRotationEdgesOptions::default(),
        &Progress::to(&sink),
    )
    .unwrap();
    assert_eq!(a, b);
    let total = Some(pairs.len() as u64);
    let want: Vec<(u64, Option<u64>)> = (0..=pairs.len() as u64).map(|d| (d, total)).collect();
    assert_eq!(counts.into_inner().unwrap(), want);
}

/// An edge keeps the order its pair gave: tried as `[b, a]`, the edge runs
/// from `b` to `a`, with the rotation that order means.
#[test]
fn homography_edges_keep_each_pairs_order() {
    let scene = scene();
    let reversed: Vec<[u32; 2]> = candidates_of(&scene).iter().map(|&[a, b]| [b, a]).collect();
    let out = homography_rotation_edges(
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &reversed,
        W,
        H,
        F0,
        &HomographyRotationEdgesOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert!(out.edges.len() >= 9, "{} edges", out.edges.len());
    for e in &out.edges {
        assert!(e.image_a > e.image_b);
        let (pa, pb) = (
            &scene.poses[e.image_a as usize],
            &scene.poses[e.image_b as usize],
        );
        let err = angle_deg(&e.rotation, &(pb.r * pa.r.transpose()));
        assert!(
            err < 0.3,
            "edge {}-{} off by {err} deg",
            e.image_a,
            e.image_b
        );
    }
}

#[test]
fn homography_edges_stop_when_cancelled() {
    let scene = scene();
    let flag = AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&flag);
    assert_eq!(
        homography_rotation_edges(
            &scene.cluster,
            &scene.image,
            &scene.pos,
            &candidates_of(&scene),
            W,
            H,
            F0,
            &HomographyRotationEdgesOptions::default(),
            &progress,
        ),
        Err(RotationOnlyError::Cancelled)
    );
}

#[test]
fn homography_edges_refuse_bad_input() {
    let opts = HomographyRotationEdgesOptions::default();
    let none = Progress::none();
    let pairs_call = |c: &[u32], i: &[u32], p: &[[f64; 2]], pairs: &[[u32; 2]], f0: f64| {
        homography_rotation_edges(c, i, p, pairs, W, H, f0, &opts, &none)
    };
    let call = |c: &[u32], i: &[u32], p: &[[f64; 2]], f0: f64| pairs_call(c, i, p, &[], f0);
    assert!(matches!(
        call(&[0, 0], &[0], &[[0.0; 2]; 2], F0),
        Err(RotationOnlyError::Length {
            array: "image_indexes",
            ..
        })
    ));
    assert!(matches!(
        call(&[0, 0], &[0, 1], &[[0.0; 2]; 1], F0),
        Err(RotationOnlyError::Length {
            array: "positions_xy",
            ..
        })
    ));
    assert_eq!(
        call(&[0, 2, 1], &[0, 1, 2], &[[0.0; 2]; 3], F0),
        Err(RotationOnlyError::ClusterIndexesDecrease { index: 2 })
    );
    assert_eq!(
        call(&[0, 0], &[0, 1], &[[0.0, 0.0], [f64::NAN, 0.0]], F0),
        Err(RotationOnlyError::NonFinitePosition { index: 1 })
    );
    assert!(matches!(
        call(&[0, 0], &[0, 1], &[[0.0; 2]; 2], 0.0),
        Err(RotationOnlyError::Focal { .. })
    ));
    assert!(matches!(
        call(&[0, 0], &[0, 1], &[[0.0; 2]; 2], f64::INFINITY),
        Err(RotationOnlyError::Focal { .. })
    ));
    assert_eq!(
        call(&[0, 0], &[0, u32::MAX], &[[0.0; 2]; 2], F0),
        Err(RotationOnlyError::ImageIndexTooLarge { image: u32::MAX })
    );
    let (c, i, p) = ([0, 0, 1, 1], [0, 1, 1, 2], [[0.0; 2]; 4]);
    assert_eq!(
        pairs_call(&c, &i, &p, &[[0, 1], [3, 1]], F0),
        Err(RotationOnlyError::PairImage {
            index: 1,
            image: 3,
            image_count: 3
        })
    );
    assert_eq!(
        pairs_call(&c, &i, &p, &[[2, 2]], F0),
        Err(RotationOnlyError::SelfPair {
            array: "image_pairs",
            index: 0
        })
    );
    assert_eq!(
        pairs_call(&c, &i, &p, &[[0, 1], [1, 2], [1, 0]], F0),
        Err(RotationOnlyError::RepeatedPair {
            array: "image_pairs",
            index: 2
        })
    );
    // Empty input is not an error: it has no edges.
    assert_eq!(
        call(&[], &[], &[], F0).unwrap().edges,
        Vec::<RotationEdge>::new()
    );
}

// ── Rotation averaging ───────────────────────────────────────────────────────

/// The homography edges of the scene, averaged, give every image's rotation
/// to sub-degree, in one connected component.
#[test]
fn averaged_homography_edges_recover_rotations() {
    let scene = scene();
    let edges = edges_of(&scene);
    let avg = average_rotations(&edges.edges, None, &Progress::none()).unwrap();
    assert_eq!(avg.image_indexes, (0..10).collect::<Vec<u32>>());
    assert!(avg.sweeps >= 1 && avg.sweeps <= MAX_AVERAGING_SWEEPS);
    let gt: Vec<Matrix3<f64>> = scene.poses.iter().map(|p| p.r).collect();
    let errs = aligned_rotation_errors(&gt, &avg.rotations);
    assert!(errs.iter().all(|&e| e < 0.5), "errors (deg) {errs:?}");
}

/// A long chain with redundant skip edges and per-edge rotation noise: tree
/// propagation accumulates drift toward the leaves, which the chordal-mean
/// sweeps absorb through the redundant edges.
#[test]
fn averaging_beats_tree_only_on_noisy_chain() {
    let n = 30usize;
    let mut rng = Lcg(77);
    let gt: Vec<Matrix3<f64>> = (0..n)
        .map(|i| rx(0.03 * (i as f64 * 1.3).sin()) * ry(0.06 * i as f64))
        .collect();
    let noise_rad = 0.8f64.to_radians();
    let mut edges: Vec<RotationEdge> = Vec::new();
    for step in [1usize, 2, 3] {
        for a in 0..n - step {
            let b = a + step;
            let axis = Vector3::new(rng.gaussian(), rng.gaussian(), rng.gaussian()).normalize();
            let perturb =
                Rotation3::from_axis_angle(&Unit::new_normalize(axis), noise_rad).into_inner();
            edges.push(RotationEdge {
                image_a: a as u32,
                image_b: b as u32,
                rotation: perturb * gt[b] * gt[a].transpose(),
            });
        }
    }
    let nbrs = neighbor_lists(&edges, n);
    let comp = largest_component(&nbrs);
    assert_eq!(comp.len(), n);

    let (_, tree) = propagate_tree(&edges, &vec![1.0; edges.len()], &nbrs, &comp);
    let tree_rots: Vec<Matrix3<f64>> = (0..n).map(|i| tree[i].unwrap()).collect();
    let tree_errs = aligned_rotation_errors(&gt, &tree_rots);
    let tree_max = tree_errs.iter().cloned().fold(0.0, f64::max);

    let avg = average_rotations(&edges, None, &Progress::none()).unwrap();
    assert_eq!(avg.image_indexes.len(), n);
    let avg_errs = aligned_rotation_errors(&gt, &avg.rotations);
    let avg_max = avg_errs.iter().cloned().fold(0.0, f64::max);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    assert!(
        avg_max < 0.6 * tree_max,
        "averaging (max {avg_max:.4} deg) should clearly beat tree-only \
         (max {tree_max:.4} deg)"
    );
    assert!(mean(&avg_errs) < 0.6 * mean(&tree_errs));
}

/// Noise-free edges over two components with sparse, large image indexes:
/// the larger component comes back, in its own indexes, rooted at its
/// highest-degree image, with every relative rotation exact.
#[test]
fn average_rotations_keeps_the_largest_component_in_its_own_indexes() {
    let big = [7u32, 1_000_000, 3_000_000_000, 40];
    let small = [5u32, 6];
    let truth = |img: u32| rx(1e-9 * img as f64) * ry(1e-9 * img as f64 + 0.1);
    let edge = |a: u32, b: u32| RotationEdge {
        image_a: a,
        image_b: b,
        rotation: truth(b) * truth(a).transpose(),
    };
    // 40 joins three of the big component's images; the other edges point
    // either way.
    let edges = vec![
        edge(small[0], small[1]),
        edge(big[3], big[0]),
        edge(big[1], big[3]),
        edge(big[3], big[2]),
        edge(big[0], big[1]),
    ];
    let avg = average_rotations(&edges, None, &Progress::none()).unwrap();
    let mut want = big.to_vec();
    want.sort_unstable();
    assert_eq!(avg.image_indexes, want);
    assert_eq!(avg.root, Some(40));
    for (i, &a) in avg.image_indexes.iter().enumerate() {
        for (j, &b) in avg.image_indexes.iter().enumerate() {
            let got = avg.rotations[j] * avg.rotations[i].transpose();
            let err = angle_deg(&got, &(truth(b) * truth(a).transpose()));
            assert!(err < 1e-6, "{a}->{b} off by {err} deg");
        }
    }
}

#[test]
fn average_rotations_refuses_bad_edges_and_accepts_none() {
    let r = ry(0.2);
    let edge = |a: u32, b: u32, rotation: Matrix3<f64>| RotationEdge {
        image_a: a,
        image_b: b,
        rotation,
    };
    assert_eq!(
        average_rotations(&[edge(0, 1, r), edge(2, 2, r)], None, &Progress::none()),
        Err(RotationOnlyError::SelfEdge { edge: 1 })
    );
    assert_eq!(
        average_rotations(&[edge(0, 1, r * 1.01)], None, &Progress::none()),
        Err(RotationOnlyError::NotARotation {
            array: "edges",
            index: 0
        })
    );
    // A reflection is orthonormal but not a rotation.
    assert!(average_rotations(&[edge(0, 1, -r)], None, &Progress::none()).is_err());
    let mut nan = r;
    nan[(0, 0)] = f64::NAN;
    assert!(average_rotations(&[edge(0, 1, nan)], None, &Progress::none()).is_err());
    let empty = average_rotations(&[], None, &Progress::none()).unwrap();
    assert!(empty.image_indexes.is_empty() && empty.rotations.is_empty());
    assert_eq!((empty.root, empty.sweeps), (None, 0));
}

/// Four images where the edge 0–2 is wrong by 20° and light. Image 0 has the
/// largest summed weight and the most edges, so it roots both trees.
fn weighted_graph() -> (Vec<Matrix3<f64>>, Vec<RotationEdge>, Vec<f64>) {
    let gt: Vec<Matrix3<f64>> = (0..4).map(|i| ry(0.1 * i as f64)).collect();
    let edge = |a: usize, b: usize, wrong: f64| RotationEdge {
        image_a: a as u32,
        image_b: b as u32,
        rotation: rx(wrong.to_radians()) * gt[b] * gt[a].transpose(),
    };
    let edges = vec![
        edge(0, 1, 0.0),
        edge(1, 2, 0.0),
        edge(0, 2, 20.0),
        edge(0, 3, 0.0),
    ];
    (gt, edges, vec![5.0, 5.0, 1.0, 5.0])
}

/// With weights the tree reaches image 2 through the heavy edges; with equal
/// weights it is the breadth-first tree, which takes the light wrong edge.
#[test]
fn the_weighted_tree_prefers_the_heaviest_edges() {
    let (gt, edges, weights) = weighted_graph();
    let nbrs = neighbor_lists(&edges, 4);
    let comp = largest_component(&nbrs);
    let rel = |rot: &[Option<Matrix3<f64>>]| rot[2].unwrap() * rot[0].unwrap().transpose();
    let want = gt[2] * gt[0].transpose();
    let (root, heavy) = propagate_tree(&edges, &weights, &nbrs, &comp);
    assert_eq!(root, 0);
    assert!(angle_deg(&rel(&heavy), &want) < 1e-9);
    let (root, plain) = propagate_tree(&edges, &[1.0; 4], &nbrs, &comp);
    assert_eq!(root, 0);
    assert!((angle_deg(&rel(&plain), &want) - 20.0).abs() < 1e-6);
}

/// With equal weights the tree is breadth-first, the order `rotation_init`'s
/// bit identity rests on: on the square 0–1, 0–2, 1–3, 2–3 rooted at 0,
/// image 3 is reached from 1, the first of 0's neighbours placed, and not
/// through the wrong edge 2–3 that a depth-first order would take.
#[test]
fn the_unweighted_tree_is_breadth_first() {
    let gt: Vec<Matrix3<f64>> = (0..4).map(|i| ry(0.1 * i as f64)).collect();
    let edge = |a: usize, b: usize, wrong: f64| RotationEdge {
        image_a: a as u32,
        image_b: b as u32,
        rotation: rx(wrong.to_radians()) * gt[b] * gt[a].transpose(),
    };
    let edges = vec![
        edge(0, 1, 0.0),
        edge(0, 2, 0.0),
        edge(1, 3, 0.0),
        edge(2, 3, 20.0),
    ];
    let nbrs = neighbor_lists(&edges, 4);
    let comp = largest_component(&nbrs);
    let (root, rot) = propagate_tree(&edges, &[1.0; 4], &nbrs, &comp);
    assert_eq!(root, 0);
    let rel = rot[3].unwrap() * rot[0].unwrap().transpose();
    assert!(angle_deg(&rel, &(gt[3] * gt[0].transpose())) < 1e-9);
}

/// The weights scale each edge's term of the chordal mean, so the light wrong
/// edge pulls image 2 less than it does unweighted.
#[test]
fn weights_scale_the_chordal_mean() {
    let (gt, edges, weights) = weighted_graph();
    let err2 = |w: Option<&[f64]>| {
        let avg = average_rotations(&edges, w, &Progress::none()).unwrap();
        assert_eq!(avg.image_indexes, vec![0, 1, 2, 3]);
        aligned_rotation_errors(&gt, &avg.rotations)[2]
    };
    let (heavy, plain) = (err2(Some(&weights)), err2(None));
    assert!(heavy < 4.0, "weighted error {heavy} deg");
    assert!(
        heavy < 0.5 * plain,
        "weighted {heavy} vs unweighted {plain} deg"
    );
}

/// Equal weights other than 1 build the same tree from the same root, so the
/// rotations match the unweighted ones to rounding, after as many sweeps.
#[test]
fn equal_weights_match_no_weights() {
    let scene = scene();
    let edges = edges_of(&scene);
    let plain = average_rotations(&edges.edges, None, &Progress::none()).unwrap();
    let sevens = vec![7.0; edges.edges.len()];
    let equal = average_rotations(&edges.edges, Some(&sevens), &Progress::none()).unwrap();
    assert_eq!(plain.image_indexes, equal.image_indexes);
    assert_eq!(plain.root, equal.root);
    assert_eq!(plain.sweeps, equal.sweeps);
    for (a, b) in plain.rotations.iter().zip(&equal.rotations) {
        let d = (a - b).amax();
        assert!(d < 1e-12, "entries differ by {d}");
    }
}

#[test]
fn average_rotations_refuses_bad_weights() {
    let (_, edges, _) = weighted_graph();
    assert!(matches!(
        average_rotations(&edges, Some(&[1.0; 3]), &Progress::none()),
        Err(RotationOnlyError::Length {
            array: "weights",
            len: 3,
            expected: 4,
            ..
        })
    ));
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            average_rotations(&edges, Some(&[1.0, 1.0, bad, 1.0]), &Progress::none()),
            Err(RotationOnlyError::Weight { index: 2, .. })
        ));
    }
}

// ── The rotation-only fit ────────────────────────────────────────────────────

/// At the scene's true rotations, the far cloud's observations are explained
/// and the near cloud's are refused; the far bearings point at the far
/// points; observations of an image left unposed take no part.
#[test]
fn rotation_only_fit_explains_the_far_field_and_refuses_the_near() {
    let scene = scene();
    let cam = test_cam();
    let unposed = 9u32;
    let posed: Vec<u32> = (0..10).filter(|&i| i != unposed).collect();
    let rotations: Vec<Matrix3<f64>> = posed.iter().map(|&i| scene.poses[i as usize].r).collect();
    let fit = fit_rotation_only(
        std::slice::from_ref(&cam),
        &[0; 10],
        &posed,
        &rotations,
        &scene.cluster,
        &scene.image,
        &scene.pos,
        2.0,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(fit.bearings.len(), scene.world.len());
    let (mut far_kept, mut far_total, mut near_refused, mut near_total) = (0, 0, 0, 0);
    for k in 0..scene.cluster.len() {
        if scene.image[k] == unposed {
            assert!(fit.residuals_px[k].is_nan() && !fit.refused[k]);
            continue;
        }
        assert_eq!(fit.refused[k], fit.residuals_px[k] >= 2.0);
        if scene.cluster[k] >= scene.far_cid_start {
            far_total += 1;
            far_kept += !fit.refused[k] as usize;
        } else {
            near_total += 1;
            near_refused += fit.refused[k] as usize;
        }
    }
    assert!(
        far_kept * 100 >= far_total * 95,
        "far kept {far_kept}/{far_total}"
    );
    assert!(
        near_refused * 10 >= near_total * 8,
        "near refused {near_refused}/{near_total}"
    );
    // The far bearings are the far points' directions from the cameras'
    // centroid, to within the noise and the parallax left at that range.
    let centroid = scene.poses.iter().map(|p| p.c).sum::<Vector3<f64>>() / 10.0;
    for cid in scene.far_cid_start as usize..scene.world.len() {
        let b = Vector3::from(fit.bearings[cid]);
        assert!((b.norm() - 1.0).abs() < 1e-12);
        let want = (scene.world[cid] - centroid).normalize();
        assert!(b.angle(&want).to_degrees() < 0.05, "cluster {cid}");
    }
}

/// The bearing is the mean of the rays, so reordering the observations moves
/// it by rounding only; the residual is measured from it, so no observation
/// fits by construction.
#[test]
fn rotation_only_fit_does_not_depend_on_observation_order() {
    let scene = scene();
    let cam = test_cam();
    let posed: Vec<u32> = (0..10).collect();
    let rotations: Vec<Matrix3<f64>> = scene.poses.iter().map(|p| p.r).collect();
    let fit_of = |c: &[u32], i: &[u32], p: &[[f64; 2]]| {
        fit_rotation_only(
            std::slice::from_ref(&cam),
            &[0; 10],
            &posed,
            &rotations,
            c,
            i,
            p,
            2.0,
            &Progress::none(),
        )
        .unwrap()
    };
    let a = fit_of(&scene.cluster, &scene.image, &scene.pos);
    let rev = |v: &[u32]| v.iter().rev().copied().collect::<Vec<_>>();
    let pos_rev: Vec<[f64; 2]> = scene.pos.iter().rev().copied().collect();
    let b = fit_of(&rev(&scene.cluster), &rev(&scene.image), &pos_rev);
    for (x, y) in a.bearings.iter().zip(&b.bearings) {
        assert!(Vector3::from(*x).angle(&Vector3::from(*y)) < 1e-12);
    }
}

/// A cluster seen twice has its bearing halfway between the two rays, so
/// both observations miss it by about half their separation, and both are
/// refused or neither is.
#[test]
fn rotation_only_fit_puts_a_two_view_bearing_between_its_rays() {
    let cam = test_cam();
    let (cx, cy) = (W as f64 / 2.0, H as f64 / 2.0);
    let fit_at = |max_error_px: f64| {
        fit_rotation_only(
            std::slice::from_ref(&cam),
            &[0, 0],
            &[0, 1],
            &[Matrix3::identity(), Matrix3::identity()],
            &[0, 0],
            &[0, 1],
            &[[cx - 10.0, cy], [cx + 10.0, cy]],
            max_error_px,
            &Progress::none(),
        )
        .unwrap()
    };
    let tight = fit_at(9.0);
    let b = Vector3::from(tight.bearings[0]);
    assert!(b.angle(&Vector3::new(0.0, 0.0, -1.0)) < 1e-12, "{b:?}");
    for &r in &tight.residuals_px {
        assert!((r - 10.0).abs() < 1e-9, "{r}");
    }
    assert_eq!(tight.refused, vec![true, true]);
    assert_eq!(fit_at(11.0).refused, vec![false, false]);
}

/// A bearing behind a perspective camera has no projection there: that
/// observation is refused at an infinite residual, while a fisheye that sees
/// past 90° projects the same direction. A cluster whose rays cancel has no
/// bearing.
#[test]
fn rotation_only_fit_refuses_what_a_camera_cannot_see() {
    let pinhole = test_cam();
    let fisheye = CameraIntrinsics {
        model: CameraModel::EquidistantFisheye {
            focal_length: 300.0,
            principal_point_x: W as f64 / 2.0,
            principal_point_y: H as f64 / 2.0,
        },
        width: W,
        height: H,
        rolling_shutter: None,
    };
    let centre = [W as f64 / 2.0, H as f64 / 2.0];
    // Images 0 and 1 look along the world's -Z; image 2 is turned 180° about
    // Y and image 3 (a fisheye) 100°. Cluster 0 is seen at the centre of
    // images 0, 1 and 2, and of image 3 at the pixel of a ray 100° off axis.
    let back = ry(std::f64::consts::PI);
    let side = ry(100f64.to_radians());
    let world_dir = Vector3::new(0.0, 0.0, -1.0);
    let in_side = side * world_dir;
    let (u3, v3) = fisheye
        .ray_to_pixel([in_side.x, in_side.y, in_side.z])
        .unwrap();
    // Cluster 1 is seen at the centre of images 0 and 2 only: its rays are
    // opposite and cancel.
    let fit = fit_rotation_only(
        &[pinhole, fisheye],
        &[0, 0, 0, 1],
        &[0, 1, 2, 3],
        &[Matrix3::identity(), Matrix3::identity(), back, side],
        &[0, 0, 0, 0, 1, 1],
        &[0, 1, 2, 3, 0, 2],
        &[centre, centre, centre, [u3, v3], centre, centre],
        2.0,
        &Progress::none(),
    )
    .unwrap();
    let b0 = Vector3::from(fit.bearings[0]);
    assert!(b0.angle(&world_dir) < 1e-9, "{b0:?}");
    assert!(fit.residuals_px[0] < 1e-6 && !fit.refused[0]);
    assert!(fit.residuals_px[2] == f64::INFINITY && fit.refused[2]);
    assert!(fit.residuals_px[3] < 1e-6 && !fit.refused[3]);
    assert!(fit.bearings[1][0].is_nan());
    assert!(fit.residuals_px[4] == f64::INFINITY && fit.refused[4]);
}

/// A fisheye refuses a bearing on the far side of the observation's ray,
/// which its projection maps onto the principal point, where the observation
/// is.
#[test]
fn rotation_only_fit_refuses_a_bearing_behind_a_fisheye_observation() {
    let fisheye = CameraIntrinsics {
        model: CameraModel::EquidistantFisheye {
            focal_length: 300.0,
            principal_point_x: W as f64 / 2.0,
            principal_point_y: H as f64 / 2.0,
        },
        width: W,
        height: H,
        rolling_shutter: None,
    };
    let centre = [W as f64 / 2.0, H as f64 / 2.0];
    // Images 0 and 1 look along the world's -Z and image 2 is turned 180°
    // about Y; all three see cluster 0 at their centre. Its bearing is -Z,
    // the mean of two rays along -Z and one along +Z, which image 2 holds
    // on the far side of its observation's ray. The turn is exact, so the
    // bearing lands on image 2's axis.
    let back = Matrix3::from_diagonal(&Vector3::new(-1.0, 1.0, -1.0));
    let world_dir = Vector3::new(0.0, 0.0, -1.0);
    let in_back = back * world_dir;
    assert_eq!(
        fisheye.ray_to_pixel([in_back.x, in_back.y, in_back.z]),
        Some((centre[0], centre[1]))
    );
    let fit = fit_rotation_only(
        std::slice::from_ref(&fisheye),
        &[0, 0, 0],
        &[0, 1, 2],
        &[Matrix3::identity(), Matrix3::identity(), back],
        &[0, 0, 0],
        &[0, 1, 2],
        &[centre, centre, centre],
        2.0,
        &Progress::none(),
    )
    .unwrap();
    assert!(Vector3::from(fit.bearings[0]).angle(&world_dir) < 1e-9);
    assert!(fit.residuals_px[0] < 1e-6 && !fit.refused[0]);
    assert!(fit.residuals_px[2] == f64::INFINITY && fit.refused[2]);
}

#[test]
fn rotation_only_fit_refuses_bad_input() {
    let cam = test_cam();
    let cams = std::slice::from_ref(&cam);
    let id = Matrix3::identity();
    let p = [[500.0, 500.0]];
    let none = Progress::none();
    assert!(matches!(
        fit_rotation_only(cams, &[0, 1], &[0], &[id], &[0], &[0], &p, 2.0, &none),
        Err(RotationOnlyError::CameraIndex { image: 1, .. })
    ));
    assert!(matches!(
        fit_rotation_only(cams, &[0], &[0], &[], &[0], &[0], &p, 2.0, &none),
        Err(RotationOnlyError::Length {
            array: "rotations",
            ..
        })
    ));
    assert!(matches!(
        fit_rotation_only(cams, &[0], &[0], &[id], &[0, 0], &[0], &p, 2.0, &none),
        Err(RotationOnlyError::Length {
            array: "image_indexes",
            ..
        })
    ));
    assert!(matches!(
        fit_rotation_only(cams, &[0], &[0], &[id], &[0], &[1], &p, 2.0, &none),
        Err(RotationOnlyError::ImageIndex {
            array: "image_indexes",
            ..
        })
    ));
    assert!(matches!(
        fit_rotation_only(cams, &[0], &[3], &[id], &[0], &[0], &p, 2.0, &none),
        Err(RotationOnlyError::ImageIndex {
            array: "posed_images",
            ..
        })
    ));
    assert_eq!(
        fit_rotation_only(
            cams,
            &[0, 0],
            &[1, 1],
            &[id, id],
            &[0],
            &[0],
            &p,
            2.0,
            &none
        ),
        Err(RotationOnlyError::DuplicatePosedImage { image: 1 })
    );
    assert!(matches!(
        fit_rotation_only(cams, &[0], &[0], &[id * 2.0], &[0], &[0], &p, 2.0, &none),
        Err(RotationOnlyError::NotARotation {
            array: "rotations",
            ..
        })
    ));
    for bad in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            fit_rotation_only(cams, &[0], &[0], &[id], &[0], &[0], &p, bad, &none),
            Err(RotationOnlyError::MaxError { .. })
        ));
    }
    assert_eq!(
        fit_rotation_only(
            cams,
            &[0],
            &[0],
            &[id],
            &[0],
            &[0],
            &[[f64::NAN, 1.0]],
            2.0,
            &none
        ),
        Err(RotationOnlyError::NonFinitePosition { index: 0 })
    );
    assert_eq!(
        fit_rotation_only(cams, &[0], &[0], &[id], &[u32::MAX], &[0], &p, 2.0, &none),
        Err(RotationOnlyError::ClusterIndexTooLarge { cluster: u32::MAX })
    );
    let mut shutter = cam.clone();
    shutter.rolling_shutter = Some(crate::camera::intrinsics::RollingShutter {
        scanlines: crate::camera::intrinsics::RollingShutterScanlines::Rows,
        rates: [f64::NAN, 0.0, 0.0],
    });
    assert!(matches!(
        fit_rotation_only(
            std::slice::from_ref(&shutter),
            &[0],
            &[0],
            &[id],
            &[0],
            &[0],
            &p,
            2.0,
            &none
        ),
        Err(RotationOnlyError::Camera { camera: 0, .. })
    ));
}

/// A cancelled `Progress` stops the fit; one that is not counts every
/// observation of both passes.
#[test]
fn rotation_only_fit_reports_progress_and_stops_when_cancelled() {
    let scene = scene();
    let cam = test_cam();
    let posed: Vec<u32> = (0..10).collect();
    let rotations: Vec<Matrix3<f64>> = scene.poses.iter().map(|p| p.r).collect();
    let fit = |progress: &Progress| {
        fit_rotation_only(
            std::slice::from_ref(&cam),
            &[0; 10],
            &posed,
            &rotations,
            &scene.cluster,
            &scene.image,
            &scene.pos,
            2.0,
            progress,
        )
    };
    let flag = AtomicBool::new(true);
    assert_eq!(
        fit(&Progress::none().cancelled_by(&flag)),
        Err(RotationOnlyError::Cancelled)
    );
    let counts = std::sync::Mutex::new(Vec::new());
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Count { done, total, .. } = event {
            counts.lock().unwrap().push((done, total));
        }
    };
    assert!(fit(&Progress::to(&sink)).is_ok());
    let total = 2 * scene.cluster.len() as u64;
    assert_eq!(
        counts.into_inner().unwrap().last(),
        Some(&(total, Some(total)))
    );
}

/// A cancelled `Progress` stops the averaging; one that is not counts the
/// sweeps run, ending at the count the result reports.
#[test]
fn average_rotations_reports_sweeps_and_stops_when_cancelled() {
    let (_, edges, weights) = weighted_graph();
    let flag = AtomicBool::new(true);
    assert_eq!(
        average_rotations(
            &edges,
            Some(&weights),
            &Progress::none().cancelled_by(&flag)
        ),
        Err(RotationOnlyError::Cancelled)
    );
    let counts = std::sync::Mutex::new(Vec::new());
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Count { done, total, .. } = event {
            counts.lock().unwrap().push((done, total));
        }
    };
    let avg = average_rotations(&edges, Some(&weights), &Progress::to(&sink)).unwrap();
    let counts = counts.into_inner().unwrap();
    let total = Some(MAX_AVERAGING_SWEEPS as u64);
    assert_eq!(counts.first(), Some(&(0, total)));
    assert_eq!(counts.last(), Some(&(avg.sweeps as u64, total)));
}
