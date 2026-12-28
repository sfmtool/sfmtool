// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for `ImageSet::annotations`: the stored edges through a save and a
//! load, the content hash, a transform, an image subset, a point filter and
//! an overlay's materialized value.

use crate::geometry::{RotQuaternion, Se3Transform};
use crate::progress::Progress;
use crate::reconstruction::EditedReconstruction;
use crate::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex, SfmrReconstruction};

fn vertex(image: u32, xy: [f32; 2], tangent_xy: [f32; 2], sides: [bool; 2]) -> EdgeVertex {
    EdgeVertex {
        image,
        xy,
        tangent_xy,
        surface_left: sides[0],
        surface_right: sides[1],
    }
}

/// Three edges for a demo reconstruction of eight or more `1920x1080` images:
/// one through images 0, 3, 5 and 3 again, one in images 2 and 7, and one
/// with both its vertices in image 6.
fn sample_edges() -> EdgeAnnotationsData {
    EdgeAnnotationsData::from_rows(&[
        EdgeAnnotationRow {
            vertices: vec![
                vertex(0, [10.5, 20.25], [1.0, 0.0], [true, false]),
                vertex(3, [100.0, 200.5], [0.6, 0.8], [false, true]),
                vertex(5, [300.0, 400.0], [0.0, -1.0], [true, true]),
                vertex(3, [150.0, 250.0], [-0.8, 0.6], [true, false]),
            ],
            label: "roof ridge".into(),
        },
        EdgeAnnotationRow {
            vertices: vec![
                vertex(2, [50.0, 60.0], [0.0, 1.0], [false, true]),
                vertex(7, [70.0, 80.0], [-1.0, 0.0], [true, true]),
            ],
            label: "door — frame".into(),
        },
        EdgeAnnotationRow {
            vertices: vec![
                vertex(6, [5.0, 6.0], [1.0, 0.0], [true, false]),
                vertex(6, [7.0, 8.0], [1.0, 0.0], [true, false]),
            ],
            label: "sill".into(),
        },
    ])
}

fn demo_with_edges(points: usize) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(points);
    recon.image_set.annotations.edge = Some(sample_edges());
    recon
}

/// Save `recon` into a new workspace and read it back, the saved file
/// verified on the way.
fn saved_and_loaded(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".sfm-workspace.json"), "{}").unwrap();
    let path = dir.path().join("edges.sfmr");
    let mut recon = recon.clone();
    recon.workspace_dir = dir.path().to_path_buf();
    recon.save(&path, &Progress::none()).unwrap();
    let (valid, errors) = sfmtool_sfmr_format::verify_sfmr(&path).unwrap();
    assert!(valid, "{errors:?}");
    SfmrReconstruction::load(&path, &Progress::none()).unwrap()
}

#[test]
fn edges_round_trip_through_sfmr_data_and_disk() {
    let plain = SfmrReconstruction::demo(12);
    assert_eq!(plain.annotation_edge_count(), 0);
    assert_eq!(plain.edge_vertex_count(), 0);
    assert!(plain.annotations().is_empty());

    let recon = demo_with_edges(12);
    let edges = sample_edges();
    assert_eq!(recon.annotation_edge_count(), 3);
    assert_eq!(recon.edge_vertex_count(), 8);

    let data = recon.to_sfmr_data();
    assert_eq!(data.metadata.annotation_edge_count, Some(3));
    assert_eq!(data.annotations.edge.as_ref(), Some(&edges));
    let rebuilt = SfmrReconstruction::from_sfmr_data(data).unwrap();
    assert_eq!(rebuilt.annotations().edge.as_ref(), Some(&edges));
    assert_eq!(rebuilt.metadata.annotation_edge_count, Some(3));

    let loaded = saved_and_loaded(&recon);
    assert_eq!(loaded.annotations().edge.as_ref(), Some(&edges));
    assert_eq!(loaded.annotation_edge_count(), 3);
    assert_eq!(loaded.edge_vertex_count(), 8);
    assert_eq!(loaded.metadata.annotation_edge_count, Some(3));
    assert!(loaded.content_hash.annotations_xxh128.is_some());

    // A reconstruction without edges saves without the section's keys.
    let loaded = saved_and_loaded(&plain);
    assert!(loaded.annotations().is_empty());
    assert_eq!(loaded.metadata.annotation_edge_count, None);
    assert!(loaded.content_hash.annotations_xxh128.is_none());
}

#[test]
fn from_sfmr_data_refuses_edges_the_format_refuses() {
    let base = SfmrReconstruction::demo(8);
    let refusal = |change: fn(&mut EdgeAnnotationsData)| {
        let mut data = base.to_sfmr_data();
        let mut edges = sample_edges();
        change(&mut edges);
        data.annotations.edge = Some(edges);
        SfmrReconstruction::from_sfmr_data(data)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default()
    };
    assert_eq!(refusal(|_| {}), "");
    let error = refusal(|e| e.image_indexes[1] = 8);
    assert!(
        error.contains("is in image 8, which is out of range for 8 images"),
        "{error}"
    );
    let error = refusal(|e| e.vertices_xy[[0, 0]] = 1920.0);
    assert!(error.contains("is outside image bounds"), "{error}");
    let error = refusal(|e| e.vertex_tangents_xy[[0, 0]] = 2.0);
    assert!(error.contains("a tangent is a unit vector"), "{error}");
    let error = refusal(|e| e.vertex_sides_left_right[[0, 0]] = 0);
    assert!(error.contains("has neither side flag set"), "{error}");
}

#[test]
fn the_content_hash_covers_the_edges() {
    let base = SfmrReconstruction::demo(10);
    let none = base.content_xxh128().unwrap();
    assert!(none.annotations_xxh128.is_none());

    let with = demo_with_edges(10);
    let with_hash = with.content_xxh128().unwrap();
    assert!(with_hash.annotations_xxh128.is_some());
    assert_ne!(with_hash.content_xxh128, none.content_xxh128);

    let mut changed = with.clone();
    changed
        .image_set
        .annotations
        .edge
        .as_mut()
        .unwrap()
        .vertex_sides_left_right[[0, 1]] = 1;
    let changed_hash = changed.content_xxh128().unwrap();
    assert_ne!(
        changed_hash.annotations_xxh128,
        with_hash.annotations_xxh128
    );
    assert_ne!(changed_hash.content_xxh128, with_hash.content_xxh128);
}

#[test]
fn a_transform_leaves_the_edges_as_they_are() {
    let recon = demo_with_edges(10);
    let xform = Se3Transform::new(
        RotQuaternion::from_axis_angle(nalgebra::Vector3::z(), 0.7).unwrap(),
        nalgebra::Vector3::new(10.0, -5.0, 2.5),
        3.25,
    );
    let moved = recon.apply_se3_transform(&xform);
    assert_eq!(moved.annotations().edge, Some(sample_edges()));
    assert_eq!(
        saved_and_loaded(&moved).annotations().edge,
        Some(sample_edges())
    );
}

#[test]
fn an_image_subset_renumbers_the_vertices_and_drops_those_of_dropped_images() {
    let recon = demo_with_edges(12);

    // Keep images [5, 3, 0, 6], reordered:
    // - edge 0 keeps all four vertices, in images [2, 1, 0, 1];
    // - edge 1 loses both vertices (images 2 and 7) and is dropped;
    // - edge 2 keeps both, in image 3.
    let subset = recon.subset_by_image_indices(&[5, 3, 0, 6], true).unwrap();
    assert_eq!(subset.annotation_edge_count(), 2);
    assert_eq!(subset.edge_vertex_count(), 6);
    assert_eq!(subset.metadata.annotation_edge_count, Some(2));
    let rows = subset.annotations().edge.as_ref().unwrap().rows();
    let want = sample_edges().rows();
    assert_eq!(rows[0].label, "roof ridge");
    assert_eq!(rows[1].label, "sill");
    let images = |row: &EdgeAnnotationRow| row.vertices.iter().map(|v| v.image).collect::<Vec<_>>();
    assert_eq!(images(&rows[0]), [2, 1, 0, 1]);
    assert_eq!(images(&rows[1]), [3, 3]);
    // Everything but the image index is carried as it was.
    for (got, want) in [(&rows[0], &want[0]), (&rows[1], &want[2])] {
        for (g, w) in got.vertices.iter().zip(&want.vertices) {
            assert_eq!(
                (g.xy, g.tangent_xy, g.surface_left, g.surface_right),
                (w.xy, w.tangent_xy, w.surface_left, w.surface_right)
            );
        }
    }
    // The subset saves as a file the verifier accepts, and reads back equal.
    assert_eq!(
        saved_and_loaded(&subset).annotations(),
        subset.annotations()
    );

    // Dropping image 5 drops edge 0's vertex there, and its neighbours, both
    // in image 3, become neighbours; edge 1 is left one vertex and goes.
    let subset = recon
        .subset_by_image_indices(&[0, 1, 2, 3, 4, 6], true)
        .unwrap();
    assert_eq!(subset.annotation_edge_count(), 2);
    assert_eq!(subset.edge_vertex_count(), 5);
    let rows = subset.annotations().edge.as_ref().unwrap().rows();
    assert_eq!(images(&rows[0]), [0, 3, 3]);
    assert_eq!(rows[0].vertices[2].xy, [150.0, 250.0]);
    assert_eq!(images(&rows[1]), [5, 5]);
    assert_eq!(
        saved_and_loaded(&subset).annotations(),
        subset.annotations()
    );

    // No edge keeps two vertices: no edges, and no count in the metadata.
    let subset = recon.subset_by_image_indices(&[0, 2, 4], true).unwrap();
    assert!(subset.annotations().is_empty());
    assert_eq!(subset.edge_vertex_count(), 0);
    assert_eq!(subset.metadata.annotation_edge_count, None);
    assert!(saved_and_loaded(&subset).annotations().is_empty());
}

#[test]
fn a_point_filter_and_a_materialized_overlay_keep_the_edges() {
    let recon = demo_with_edges(10);

    let mut mask = vec![true; recon.point_count()];
    mask[0] = false;
    let filtered = recon.filter_points_by_mask(&mask);
    assert_eq!(filtered.annotations().edge, Some(sample_edges()));

    let mut edited = EditedReconstruction::new(std::sync::Arc::new(recon));
    edited.delete_point(0).unwrap();
    let (materialized, _) = edited.materialize();
    assert_eq!(materialized.annotations().edge, Some(sample_edges()));
    assert_eq!(materialized.metadata.annotation_edge_count, Some(3));
    assert_eq!(
        saved_and_loaded(&materialized).annotations().edge,
        Some(sample_edges())
    );
}

/// An image subset of a value built by hand whose edge columns disagree in
/// length reads the vertices that are there and does not panic.
#[test]
fn a_subset_of_edge_columns_of_different_lengths_does_not_panic() {
    let mut recon = demo_with_edges(8);
    let edges = recon.image_set.annotations.edge.as_mut().unwrap();
    edges.image_indexes = ndarray::Array1::from_vec(vec![0, 3, 5]);
    edges.labels.truncate(1);
    let subset = recon.subset_by_image_indices(&[0, 3, 5], true).unwrap();
    let rows = subset.annotations().edge.as_ref().unwrap().rows();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].vertices.len(), 3);
}
