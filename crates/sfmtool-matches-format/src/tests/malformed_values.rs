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
    (
        "cluster of one member",
        |d| clusters(d).cluster_starts[2] = 5,
        "cluster 1 has 1 members; every cluster must have >= 2",
    ),
    (
        "member feature past its image's features",
        |d| clusters(d).member_features[0] = 100,
        "member_features[0] = 100 >= feature_counts[0] = 100",
    ),
    (
        "NaN member position",
        |d| clusters(d).member_positions.as_mut().unwrap()[[3, 1]] = f32::NAN,
        "member_positions[3] contains NaN",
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

#[test]
fn test_selection_output_passes_the_array_checks() {
    // A selection is itself a source: callers select from a selection and
    // read its per-cluster worst consistency. Every selection of a valid
    // value, with any options, must pass the checks both functions make.
    use ClusterMemberStatus::*;
    let names = |ids: &[usize]| -> Option<Vec<String>> {
        Some(ids.iter().map(|i| format!("frames/img{i}.jpg")).collect())
    };
    let image_sets = [
        None,
        names(&[]),
        names(&[1]),
        names(&[1, 2]),
        names(&[0, 1, 2]),
        names(&[4]),
        names(&[3, 4, 0]),
    ];
    let status_sets: [Vec<ClusterMemberStatus>; 4] = [
        vec![Reference, Kept],
        vec![Kept],
        vec![],
        vec![
            Reference,
            Kept,
            RejectedLowZncc,
            RejectedShift,
            DuplicateImage,
            NotEvaluated,
        ],
    ];
    let mut options = Vec::new();
    for images in &image_sets {
        for statuses in &status_sets {
            for min_span in [2, 3] {
                options.push(ClusterSelect {
                    min_span,
                    restrict_images: images.clone(),
                    restrict_cluster_ids: None,
                    accepted_statuses: statuses.clone(),
                });
            }
        }
    }
    let mut bare = make_select_test_data();
    bare.cluster_patches = None;
    bare.metadata.has_cluster_patches = false;
    let mut chained = 0;
    for source in [make_select_test_data(), make_cell_test_data(), bare] {
        for first in &options {
            // The first selection keeps only names the source has.
            let Ok(selection) = source.select_clusters(first) else {
                continue;
            };
            selection.cluster_worst_consistency().unwrap();
            let cluster_count = selection.clusters.as_ref().unwrap().cluster_starts.len() - 1;
            for statuses in &status_sets {
                for keep_first_image in [false, true] {
                    for ids in [None, Some((0..cluster_count as u32).step_by(2).collect())] {
                        let second = ClusterSelect {
                            min_span: 2,
                            restrict_images: keep_first_image
                                .then(|| selection.image_names.iter().take(2).cloned().collect()),
                            restrict_cluster_ids: ids,
                            accepted_statuses: statuses.clone(),
                        };
                        let again = selection.select_clusters(&second).unwrap();
                        again.cluster_worst_consistency().unwrap();
                        again.select_clusters(&ClusterSelect::default()).unwrap();
                        chained += 1;
                    }
                }
            }
        }
    }
    assert!(chained > 1000, "{chained}");
}
