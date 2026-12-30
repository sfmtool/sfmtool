// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use sfmtool_sfmr_format::EdgeVertex;

/// Merged image `i` is image `i` of the first input and image `i - 1` of the
/// second, whose image 0 is merged image 1.
const SHIFTED: [&[(usize, u32)]; 4] = [&[(0, 0)], &[(0, 1), (1, 0)], &[(0, 2), (1, 1)], &[(1, 2)]];

/// A vertex in `image` at pixel `(x, x + 0.5)`, with the tangent along `x`
/// and a surface on its left.
fn vertex(image: u32, x: f32) -> EdgeVertex {
    EdgeVertex {
        image,
        xy: [x, x + 0.5],
        tangent_xy: [1.0, 0.0],
        surface_left: true,
        surface_right: false,
    }
}

fn edge(vertices: &[EdgeVertex], label: &str) -> EdgeAnnotationRow {
    EdgeAnnotationRow {
        vertices: vertices.to_vec(),
        label: label.to_string(),
    }
}

/// Merge a first and a second input holding `first` and `second`, on
/// [`SHIFTED`].
fn merge(first: &[EdgeAnnotationRow], second: &[EdgeAnnotationRow]) -> MergedEdgeAnnotations {
    let with = |rows: &[EdgeAnnotationRow]| {
        let mut recon = SfmrReconstruction::demo(2);
        if !rows.is_empty() {
            recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(rows));
        }
        recon
    };
    let mapping: Vec<_> = SHIFTED.iter().map(|m| m.to_vec()).collect();
    merge_edge_annotations(&[&with(first), &with(second)], &mapping).unwrap()
}

fn rows(merged: &MergedEdgeAnnotations) -> Vec<EdgeAnnotationRow> {
    let edge = merged.edge.as_ref();
    edge.map_or(Vec::new(), EdgeAnnotationsData::rows)
}

/// What a merge left out: `(repeated, dropped_vertices, dropped_edges)`.
fn left_out(merged: &MergedEdgeAnnotations) -> (usize, usize, usize) {
    (
        merged.repeated,
        merged.dropped_vertices,
        merged.dropped_edges,
    )
}

#[test]
fn a_later_inputs_edge_follows_its_images_vertex_by_vertex() {
    let a = edge(&[vertex(0, 1.0), vertex(2, 2.0)], "a");
    let tilted = EdgeVertex {
        tangent_xy: [0.6, 0.8],
        surface_right: true,
        ..vertex(2, 4.0)
    };
    let b = edge(&[vertex(0, 3.0), tilted, vertex(1, 5.0)], "b");
    let merged = merge(std::slice::from_ref(&a), &[b]);
    let moved = edge(
        &[
            vertex(1, 3.0),
            EdgeVertex { image: 3, ..tilted },
            vertex(2, 5.0),
        ],
        "b",
    );
    assert_eq!(rows(&merged), [a, moved]);
    assert_eq!(left_out(&merged), (0, 0, 0));
}

#[test]
fn no_edges_merge_into_none() {
    assert_eq!(merge(&[], &[]), MergedEdgeAnnotations::default());
}

#[test]
fn an_edge_an_earlier_input_holds_is_left_out_and_the_earlier_label_kept() {
    let a = edge(&[vertex(1, 1.0), vertex(2, 2.0)], "a");
    // The same two vertices in the second input's image indexes.
    let same = edge(&[vertex(0, 1.0), vertex(1, 2.0)], "another label");
    let merged = merge(std::slice::from_ref(&a), &[same]);
    assert_eq!(rows(&merged), [a]);
    assert_eq!(left_out(&merged), (1, 0, 0));
}

#[test]
fn an_edge_that_differs_in_any_part_of_a_vertex_or_in_their_order_is_added() {
    let a = edge(&[vertex(1, 1.0), vertex(2, 2.0)], "a");
    let first = vertex(0, 1.0);
    let second = vertex(1, 2.0);
    let others = [
        edge(&[second, first], "opposite order"),
        edge(&[first, vertex(1, 2.25)], "another pixel"),
        edge(&[first, vertex(2, 2.0)], "another image"),
        edge(
            &[
                first,
                EdgeVertex {
                    tangent_xy: [0.0, 1.0],
                    ..second
                },
            ],
            "another tangent",
        ),
        edge(
            &[
                first,
                EdgeVertex {
                    surface_right: true,
                    ..second
                },
            ],
            "another flag",
        ),
        edge(&[first, second, vertex(2, 6.0)], "a further vertex"),
    ];
    let merged = merge(std::slice::from_ref(&a), &others);
    let labels: Vec<String> = rows(&merged).into_iter().map(|r| r.label).collect();
    assert_eq!(
        labels,
        [
            "a",
            "opposite order",
            "another pixel",
            "another image",
            "another tangent",
            "another flag",
            "a further vertex",
        ]
    );
    assert_eq!(left_out(&merged), (0, 0, 0));
}

#[test]
fn an_edge_that_differs_in_either_side_flag_is_added() {
    let both = |image, x| EdgeVertex {
        surface_right: true,
        ..vertex(image, x)
    };
    let a = edge(&[both(1, 1.0), both(2, 2.0)], "a");
    let no_left = EdgeVertex {
        surface_left: false,
        ..both(1, 2.0)
    };
    let others = [
        edge(&[both(0, 1.0), no_left], "no surface on the left"),
        edge(&[both(0, 1.0), vertex(1, 2.0)], "no surface on the right"),
    ];
    let merged = merge(std::slice::from_ref(&a), &others);
    let labels: Vec<String> = rows(&merged).into_iter().map(|r| r.label).collect();
    assert_eq!(
        labels,
        ["a", "no surface on the left", "no surface on the right"]
    );
    assert_eq!(left_out(&merged), (0, 0, 0));
}

#[test]
fn edges_of_one_input_are_not_compared_with_each_other() {
    let twice = [
        edge(&[vertex(0, 1.0), vertex(1, 2.0)], "first time"),
        edge(&[vertex(0, 1.0), vertex(1, 2.0)], "second time"),
    ];
    let merged = merge(&twice, &[]);
    assert_eq!(rows(&merged), twice);
    assert_eq!(left_out(&merged), (0, 0, 0));
    // The same two edges in the second input's images repeat both.
    let again = [
        edge(&[vertex(1, 1.0), vertex(2, 2.0)], "first time"),
        edge(&[vertex(1, 1.0), vertex(2, 2.0)], "second time"),
    ];
    let merged = merge(&again, &twice);
    assert_eq!(rows(&merged), again);
    assert_eq!(left_out(&merged), (2, 0, 0));
}

#[test]
fn a_vertex_in_an_image_the_mapping_leaves_out_is_dropped_and_counted() {
    // Image 5 is in no entry of the mapping. The first edge keeps two of its
    // three vertices, the second is left one and goes, and the third has none
    // in a mapped image.
    let merged = merge(
        &[],
        &[
            edge(&[vertex(0, 1.0), vertex(5, 2.0), vertex(1, 3.0)], "kept"),
            edge(&[vertex(5, 4.0), vertex(2, 5.0)], "left one vertex"),
            edge(&[vertex(5, 6.0), vertex(5, 7.0)], "left none"),
        ],
    );
    assert_eq!(
        rows(&merged),
        [edge(&[vertex(1, 1.0), vertex(2, 3.0)], "kept")]
    );
    assert_eq!(left_out(&merged), (0, 4, 2));
}

#[test]
fn an_edge_is_compared_as_it_is_after_its_vertices_are_dropped() {
    let a = edge(&[vertex(1, 1.0), vertex(2, 3.0)], "a");
    let b = edge(&[vertex(0, 1.0), vertex(5, 2.0), vertex(1, 3.0)], "b");
    let merged = merge(std::slice::from_ref(&a), &[b]);
    assert_eq!(rows(&merged), [a]);
    assert_eq!(left_out(&merged), (1, 1, 0));
}

#[test]
fn no_edge_left_merges_into_none() {
    let merged = merge(&[], &[edge(&[vertex(5, 1.0), vertex(5, 2.0)], "gone")]);
    assert!(merged.edge.is_none());
    assert_eq!(left_out(&merged), (0, 2, 1));
}

#[test]
fn columns_that_disagree_in_length_do_not_panic() {
    // A value built by hand: the counts name five vertices and the columns
    // hold two, with one label for two edges.
    let mut columns =
        EdgeAnnotationsData::from_rows(&[edge(&[vertex(0, 1.0), vertex(1, 2.0)], "a")]);
    columns.vertex_counts = ndarray::arr1(&[3, 2]);
    let mut recon = SfmrReconstruction::demo(2);
    recon.image_set.annotations.edge = Some(columns);
    let mapping = [vec![(0, 0)], vec![(0, 1)]];
    let merged = merge_edge_annotations(&[&recon], &mapping).unwrap();
    assert_eq!(
        rows(&merged),
        [edge(&[vertex(0, 1.0), vertex(1, 2.0)], "a")]
    );
    assert_eq!(left_out(&merged), (0, 0, 1));
}

#[test]
fn an_image_mapping_out_of_range_is_an_error() {
    let recon = SfmrReconstruction::demo(2);
    assert_eq!(
        merge_edge_annotations(&[&recon], &[vec![(3, 0)]]),
        Err(MergePointsAndTracksError::ReconstructionIndexOutOfRange {
            argument: "image_mapping",
            recon_idx: 3,
            num_reconstructions: 1,
        })
    );
    assert_eq!(
        merge_edge_annotations(&[&recon], &[vec![(0, 99)]]),
        Err(MergePointsAndTracksError::ImageIndexOutOfRange {
            recon_idx: 0,
            image_idx: 99,
            num_images: recon.image_set.images.len(),
        })
    );
}
