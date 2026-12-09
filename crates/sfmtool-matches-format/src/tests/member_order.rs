// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The canonical member order and the member-count rank.

use super::*;

/// A cluster file of `starts.len() - 1` clusters whose members are the rows
/// of `members`, each `(image, x, y)`, with the given reference members. The
/// feature index of member `k` is `k`, so a test can name a member by it.
fn order_data(starts: &[u32], members: &[(u32, f32, f32)], references: &[u32]) -> MatchesData {
    let m = members.len();
    let mut data = make_select_test_data();
    data.clusters = Some(ClustersData {
        cluster_starts: Array1::from_vec(starts.to_vec()),
        member_images: members.iter().map(|&(image, _, _)| image).collect(),
        member_features: (0..m as u32).collect(),
        member_positions: Some(
            Array2::from_shape_vec(
                (m, 2),
                members.iter().flat_map(|&(_, x, y)| [x, y]).collect(),
            )
            .unwrap(),
        ),
        member_affine_shapes: None,
        matcher_options: serde_json::json!({}),
    });
    let cp = data.cluster_patches.as_mut().unwrap();
    cp.reference_members = Array1::from_vec(references.to_vec());
    cp.member_status = Array1::zeros(m);
    cp.member_zncc = Array1::zeros(m);
    cp.member_shift_px = Array1::zeros(m);
    cp.member_consistency_residual = Array1::zeros(m);
    data
}

fn order_of(data: &MatchesData) -> Vec<u32> {
    data.canonical_member_order().unwrap().to_vec()
}

#[test]
fn canonical_order_puts_the_reference_first_then_image_then_x_then_y() {
    // One cluster. Member 3 is the reference although its image index is the
    // highest; members 1 and 4 share image 1 and differ in x; members 0 and 2
    // share image 2 and x and differ in y.
    let data = order_data(
        &[0, 5],
        &[
            (2, 5.0, 9.0),
            (1, 8.0, 0.0),
            (2, 5.0, 3.0),
            (7, 0.0, 0.0),
            (1, 6.0, 4.0),
        ],
        &[3],
    );
    assert_eq!(order_of(&data), vec![3, 4, 1, 2, 0]);
}

#[test]
fn canonical_order_keeps_clusters_in_place_and_handles_absent_references() {
    // Cluster 0 (members 0..3) has no reference; cluster 1 (members 3..5)
    // names member 4. Each cluster's rows stay inside its own range.
    let data = order_data(
        &[0, 3, 5],
        &[
            (4, 0.0, 0.0),
            (0, 0.0, 0.0),
            (2, 0.0, 0.0),
            (0, 0.0, 0.0),
            (9, 0.0, 0.0),
        ],
        &[CLUSTER_REFERENCE_UNREFINABLE, 4],
    );
    assert_eq!(order_of(&data), vec![1, 2, 0, 4, 3]);

    // Without a cluster_patches/ section no cluster has a reference.
    let mut bare = order_data(
        &[0, 3, 5],
        &[
            (4, 0.0, 0.0),
            (0, 0.0, 0.0),
            (2, 0.0, 0.0),
            (0, 0.0, 0.0),
            (9, 0.0, 0.0),
        ],
        &[CLUSTER_REFERENCE_UNREFINABLE, 4],
    );
    bare.cluster_patches = None;
    assert_eq!(order_of(&bare), vec![1, 2, 0, 3, 4]);
}

#[test]
fn canonical_order_is_stable_and_compares_floats_as_numpy_does() {
    // All on image 0 with no reference, so position decides.
    //  - members 0 and 3 are equal on every key (-0.0 equals 0.0): file order;
    //  - member 2 has a NaN x: after every number;
    //  - members 1 and 4 share x = 0.0 with members 0 and 3 only in sign of
    //    zero, and order among them by y, where member 4's NaN y is last.
    let data = order_data(
        &[0, 6],
        &[
            (0, 0.0, 1.0),
            (0, -0.0, 0.5),
            (0, f32::NAN, 0.0),
            (0, -0.0, 1.0),
            (0, 0.0, f32::NAN),
            (0, -1.0, 7.0),
        ],
        &[CLUSTER_REFERENCE_UNREFINABLE],
    );
    assert_eq!(order_of(&data), vec![5, 1, 0, 3, 4, 2]);

    // Two NaN x values tie, so y decides between them.
    let nans = order_data(
        &[0, 3],
        &[
            (0, f32::NAN, 2.0),
            (0, f32::NAN, 1.0),
            (0, f32::INFINITY, 0.0),
        ],
        &[CLUSTER_REFERENCE_UNREFINABLE],
    );
    assert_eq!(order_of(&nans), vec![2, 1, 0]);
}

#[test]
fn canonical_order_gives_the_same_rows_for_any_file_member_order() {
    // The same two clusters listed in two member orders: `shuffle[k]` is the
    // member of `a` that `b` lists at row k.
    let members = [
        (3, 1.5, 2.5),
        (0, 4.0, 4.0),
        (1, 9.0, 1.0),
        (1, 2.0, 8.0),
        (2, 0.5, 0.5),
        (0, 7.0, 7.0),
        (5, 3.0, 3.0),
    ];
    let a = order_data(&[0, 4, 7], &members, &[2, 6]);
    let shuffle = [3usize, 2, 0, 1, 6, 4, 5];
    let shuffled: Vec<_> = shuffle.iter().map(|&k| members[k]).collect();
    let mut b = order_data(&[0, 4, 7], &shuffled, &[1, 4]);
    // Carry each member's identity with it.
    b.clusters.as_mut().unwrap().member_features = shuffle.iter().map(|&k| k as u32).collect();

    let rows = |data: &MatchesData| -> Vec<u32> {
        let features = &data.clusters.as_ref().unwrap().member_features;
        order_of(data)
            .iter()
            .map(|&k| features[k as usize])
            .collect()
    };
    assert_ne!(order_of(&a), order_of(&b));
    assert_eq!(rows(&a), rows(&b));
    assert_eq!(rows(&a), vec![2, 1, 3, 0, 6, 5, 4]);
}

#[test]
fn canonical_order_counts_a_reference_index_wherever_it_points() {
    // Cluster 0's entry names member 3, a member of cluster 1, and cluster
    // 1's entry is past the member count. Member 3 is first in cluster 1 and
    // cluster 0 has no reference.
    let data = order_data(
        &[0, 2, 4],
        &[(1, 0.0, 0.0), (0, 0.0, 0.0), (0, 0.0, 0.0), (1, 0.0, 0.0)],
        &[3, 4],
    );
    assert_eq!(order_of(&data), vec![1, 0, 3, 2]);
}

#[test]
fn canonical_order_of_small_and_empty_inputs() {
    let empty = order_data(&[0], &[], &[]);
    assert_eq!(order_of(&empty), Vec::<u32>::new());
    assert_eq!(
        empty.cluster_member_count_rank().unwrap().to_vec(),
        Vec::<u32>::new()
    );

    // A one-member cluster and an empty one, which no written file holds but
    // an in-memory one can.
    let data = order_data(
        &[0, 1, 1, 3],
        &[(5, 0.0, 0.0), (2, 0.0, 0.0), (1, 0.0, 0.0)],
        &[0, CLUSTER_REFERENCE_UNREFINABLE, 1],
    );
    assert_eq!(order_of(&data), vec![0, 1, 2]);
    assert_eq!(
        data.cluster_member_count_rank().unwrap().to_vec(),
        vec![1, 2, 0]
    );
}

#[test]
fn member_count_rank_orders_by_member_count_then_cluster_index() {
    // Member counts 2, 4, 2, 3, 4.
    let members = vec![(0, 0.0, 0.0); 15];
    let data = order_data(
        &[0, 2, 6, 8, 11, 15],
        &members,
        &[CLUSTER_REFERENCE_UNREFINABLE; 5],
    );
    assert_eq!(
        data.cluster_member_count_rank().unwrap().to_vec(),
        vec![3, 0, 4, 2, 1]
    );
    // The fixture's counts are 4, 2, 3, 3.
    assert_eq!(
        make_select_test_data()
            .cluster_member_count_rank()
            .unwrap()
            .to_vec(),
        vec![0, 3, 1, 2]
    );
}

#[test]
fn orders_refuse_malformed_input() {
    let good = || {
        order_data(
            &[0, 2, 4],
            &[(0, 0.0, 0.0), (1, 0.0, 0.0), (0, 0.0, 0.0), (1, 0.0, 0.0)],
            &[0, 2],
        )
    };
    let expect = |data: &MatchesData, order_message: &str, rank_message: Option<&str>| {
        let err = data.canonical_member_order().unwrap_err().to_string();
        assert!(err.contains(order_message), "{err}");
        match rank_message {
            Some(message) => {
                let err = data.cluster_member_count_rank().unwrap_err().to_string();
                assert!(err.contains(message), "{err}");
            }
            None => assert_eq!(data.cluster_member_count_rank().unwrap().len(), 2),
        }
    };

    let pairwise = make_test_data();
    expect(
        &pairwise,
        "canonical_member_order requires the cluster backbone",
        Some("cluster_member_count_rank requires the cluster backbone"),
    );

    let with_starts = |starts: Vec<u32>| {
        let mut data = good();
        data.clusters.as_mut().unwrap().cluster_starts = Array1::from_vec(starts);
        data
    };
    let message = "cluster_starts[0] = 1 != 0";
    expect(&with_starts(vec![1, 2, 4]), message, Some(message));
    let message = "cluster_starts not non-decreasing at cluster 1: 3 > 2";
    expect(&with_starts(vec![0, 3, 2, 4]), message, Some(message));
    let message = "cluster_starts final value 9 != member count 4";
    expect(&with_starts(vec![0, 2, 9]), message, Some(message));
    let message = "cluster_starts is empty but the file has 4 members";
    expect(&with_starts(vec![]), message, Some(message));

    // The rank reads no positions, so only the order refuses these.
    let mut no_positions = good();
    no_positions.clusters.as_mut().unwrap().member_positions = None;
    expect(&no_positions, "requires member_positions", None);
    let mut short = good();
    short.clusters.as_mut().unwrap().member_positions = Some(Array2::zeros((3, 2)));
    expect(
        &short,
        "member_positions has shape (3, 2), expected (4, 2)",
        None,
    );
}
