// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `select_clusters` and `cluster_worst_consistency` on a [`MatchesData`]
//! built in memory whose arrays disagree with one another.
//!
//! `MatchesData` has public fields, so a caller can hand these functions a
//! value that neither the reader nor the writer has checked. Each case here
//! is a valid value with one array changed, and the functions must return an
//! error that names the array.

use super::cells::make_cell_test_data;
use super::*;

type Mutation = fn(&mut MatchesData);

fn clusters(data: &mut MatchesData) -> &mut ClustersData {
    data.clusters.as_mut().unwrap()
}

fn patches(data: &mut MatchesData) -> &mut ClusterPatchData {
    data.cluster_patches.as_mut().unwrap()
}

/// One changed array per case, with the text its error must contain. The
/// source is [`make_select_test_data`]: 5 images, 4 clusters, 12 members.
const CASES: &[(&str, Mutation, &str)] = &[
    (
        "empty cluster_starts",
        |d| clusters(d).cluster_starts = Array1::from_vec(vec![]),
        "cluster_starts len 0 != cluster_count + 1 (1)",
    ),
    (
        "cluster_starts past the members",
        |d| clusters(d).cluster_starts[4] = 20,
        "cluster_starts final value 20 != member count 12",
    ),
    (
        "cluster_starts not starting at 0",
        |d| clusters(d).cluster_starts[0] = 2,
        "cluster_starts[0] = 2 != 0",
    ),
    (
        "cluster_starts decreasing",
        |d| clusters(d).cluster_starts[2] = 3,
        "cluster_starts not non-decreasing at cluster 1: 4 > 3",
    ),
    (
        "short member_features",
        |d| clusters(d).member_features = Array1::from_vec(vec![7, 8, 9]),
        "member_features len 3 != cluster_member_count 12",
    ),
    (
        "short member_positions",
        |d| clusters(d).member_positions = Some(Array2::zeros((3, 2))),
        "member_positions shape [3, 2] != [12, 2]",
    ),
    (
        "short member_affine_shapes",
        |d| clusters(d).member_affine_shapes = Some(Array3::zeros((3, 2, 2))),
        "member_affine_shapes shape [3, 2, 2] != [12, 2, 2]",
    ),
    (
        "member image past the image table",
        |d| clusters(d).member_images[1] = 9,
        "member_images[1] = 9 >= image_count 5",
    ),
    (
        "short reference_members",
        |d| patches(d).reference_members = Array1::from_vec(vec![0]),
        "reference_members len 1 != cluster_count 4",
    ),
    (
        "short member_status",
        |d| patches(d).member_status = Array1::from_vec(vec![0, 1]),
        "member_status len 2 != cluster_member_count 12",
    ),
    (
        "short member_zncc",
        |d| patches(d).member_zncc = Array1::zeros(2),
        "member_zncc len 2 != cluster_member_count 12",
    ),
    (
        "short member_shift_px",
        |d| patches(d).member_shift_px = Array1::zeros(2),
        "member_shift_px len 2 != cluster_member_count 12",
    ),
    (
        "short member_consistency_residual",
        |d| patches(d).member_consistency_residual = Array1::zeros(2),
        "member_consistency_residual len 2 != cluster_member_count 12",
    ),
    (
        "short image_dims",
        |d| d.image_dims = Array2::ones((1, 2)),
        "image_dims shape [1, 2] != [5, 2]",
    ),
    (
        "short feature_counts",
        |d| d.feature_counts = Array1::from_vec(vec![100, 150]),
        "feature_counts len 2 != image_count 5",
    ),
];

#[test]
fn test_select_clusters_rejects_inconsistent_arrays() {
    for (name, mutate, expected) in CASES {
        let mut data = make_select_test_data();
        mutate(&mut data);
        // An image restriction, so that the member images index the map.
        let err = data
            .select_clusters(&ClusterSelect {
                restrict_images: Some(vec!["frames/img0.jpg".into(), "frames/img1.jpg".into()]),
                ..ClusterSelect::default()
            })
            .expect_err(name);
        assert!(err.to_string().contains(expected), "{name}: {err}");
    }
}

#[test]
fn test_select_clusters_rejects_short_member_cells() {
    // 5 members; cell columns for 1 of them.
    let mut data = make_cell_test_data();
    patches(&mut data).member_cells = Some(MemberCellData::not_attempted(1));
    let err = data
        .select_clusters(&ClusterSelect::default())
        .expect_err("short member_cells");
    assert!(
        err.to_string()
            .contains("member_cell_shift_px shape [1, 3, 3, 2] != [5, 3, 3, 2]"),
        "{err}"
    );
}

#[test]
fn test_cluster_worst_consistency_rejects_inconsistent_arrays() {
    for (name, mutate, expected) in CASES {
        let mut data = make_select_test_data();
        mutate(&mut data);
        let err = data.cluster_worst_consistency().expect_err(name);
        assert!(err.to_string().contains(expected), "{name}: {err}");
    }
}

#[test]
fn test_select_clusters_without_member_geometry() {
    // A value built in memory may leave the members' geometry out; the
    // selection then carries none.
    let mut data = make_select_test_data();
    clusters(&mut data).member_positions = None;
    clusters(&mut data).member_affine_shapes = None;
    let selected = data.select_clusters(&ClusterSelect::default()).unwrap();
    let out = selected.clusters.as_ref().unwrap();
    assert_eq!(out.cluster_starts, Array1::from_vec(vec![0, 3, 5, 8]));
    assert!(out.member_positions.is_none());
    assert!(out.member_affine_shapes.is_none());
    assert_eq!(data.cluster_worst_consistency().unwrap().unwrap().len(), 4);
}
