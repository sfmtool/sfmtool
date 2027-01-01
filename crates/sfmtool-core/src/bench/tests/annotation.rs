// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The editable annotation: putting a stored edge on the bench, starting one,
//! each step and its refusals, the offered tangent, what deleting an image
//! and reordering the images do to it, its commit and the direct delete.

use std::sync::Arc;

use sfmtool_sfmr_format::{validate_annotations, SfmrCamera};

use super::super::*;
use super::refused_labels;
use crate::reconstruction::edited::EditedReconstruction;
use crate::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex, SfmrReconstruction};

const LEFT: EdgeSides = EdgeSides {
    left: true,
    right: false,
};
const RIGHT: EdgeSides = EdgeSides {
    left: false,
    right: true,
};

fn stored_vertex(image: u32, xy: [f32; 2], tangent_xy: [f32; 2], sides: EdgeSides) -> EdgeVertex {
    EdgeVertex {
        image,
        xy,
        tangent_xy,
        surface_left: sides.left,
        surface_right: sides.right,
    }
}

/// The rows [`annotated`] stores: `rim`, three vertices in images 0, 0 and
/// 3, and `fold`, two vertices in image 5.
fn stored_rows() -> Vec<EdgeAnnotationRow> {
    vec![
        EdgeAnnotationRow {
            vertices: vec![
                stored_vertex(0, [100.5, 200.25], [1.0, 0.0], LEFT),
                stored_vertex(0, [300.0, 200.25], [0.6, 0.8], LEFT),
                stored_vertex(3, [40.0, 50.0], [0.0, -1.0], EdgeSides::BOTH),
            ],
            label: "rim".into(),
        },
        EdgeAnnotationRow {
            vertices: vec![
                stored_vertex(5, [500.0, 600.0], [0.0, 1.0], RIGHT),
                stored_vertex(5, [500.0, 800.0], [0.0, 1.0], RIGHT),
            ],
            label: "fold".into(),
        },
    ]
}

/// The demo reconstruction (eight images, one 1920 x 1080 camera) with the
/// two edges of [`stored_rows`].
fn annotated() -> EditedReconstruction {
    let mut recon = SfmrReconstruction::demo(10);
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&stored_rows()));
    EditedReconstruction::new(Arc::new(recon))
}

/// The demo reconstruction with no annotations.
fn bare() -> EditedReconstruction {
    EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(10)))
}

fn vertices(item: &EditableAnnotation) -> &[EditableEdgeVertex] {
    &item.as_edge().expect("an edge").vertices
}

fn stored_edges(value: &EditedReconstruction) -> Vec<EdgeAnnotationRow> {
    value
        .annotations()
        .edge
        .as_ref()
        .map_or(vec![], |e| e.rows())
}

/// Whether the annotations `value` holds pass the check every writer of the
/// file shares.
fn valid(value: &EditedReconstruction) -> Result<(), String> {
    let images = &value.base.image_set;
    let camera_indexes: Vec<u32> = images.images.iter().map(|i| i.camera_index).collect();
    let cameras: Vec<SfmrCamera> = images.cameras.iter().map(SfmrCamera::from).collect();
    validate_annotations(value.annotations(), &camera_indexes, &cameras)
}

/// `rim` on a bench, as an item.
fn rim(value: &EditedReconstruction) -> EditableAnnotation {
    EditableAnnotation::from_stored(value, AnnotationKind::Edge, 0, 0).unwrap()
}

#[test]
fn a_stored_edge_goes_on_as_its_row_says() {
    let value = annotated();
    let (bench, label) = put_annotation(&Bench::new(), &value, AnnotationKind::Edge, 0, 7).unwrap();
    assert_eq!(label, "edge #0");
    let item = bench.annotation(&label).expect("put on");
    assert_eq!(bench.get(&label).unwrap().kind(), ItemKind::Annotation);
    assert_eq!(ItemKind::Annotation.to_string(), "annotation");
    assert!(bench.track(&label).is_none());
    assert!(bench.measurement(&label).is_none());
    assert_eq!(
        item.origin,
        Some(AnnotationOrigin {
            version: 7,
            kind: AnnotationKind::Edge,
            index: 0,
        })
    );
    assert_eq!(item.label, "rim");
    assert_eq!(item.kind(), AnnotationKind::Edge);
    assert_eq!(item.vertex_count(), 3);
    assert_eq!(
        vertices(item)[1],
        EditableEdgeVertex {
            image: 0,
            pixel: [300.0, 200.25],
            tangent: [0.6, 0.8],
            sides: LEFT,
        }
    );
    assert_eq!(vertices(item)[2].image, 3);
    assert_eq!(vertices(item)[2].sides, EdgeSides::BOTH);
    // A second put of the same row takes the collision suffix.
    let (bench, again) = put_annotation(&bench, &value, AnnotationKind::Edge, 0, 7).unwrap();
    assert_eq!(again, "edge #0 (2)");
    assert_eq!(bench.len(), 2);
    let reseated = item.with_origin(9, 1);
    assert_eq!(reseated.origin.unwrap().version, 9);
    assert_eq!(reseated.origin.unwrap().index, 1);
    assert_eq!(vertices(&reseated), vertices(item));
}

#[test]
fn a_row_that_is_not_there_is_refused_with_the_count() {
    let missing =
        put_annotation(&Bench::new(), &annotated(), AnnotationKind::Edge, 2, 0).unwrap_err();
    assert_eq!(missing.count, 2);
    assert_eq!(
        missing.to_string(),
        "there is no edge #2: the reconstruction has 2 edge annotations, edge #0 to #1"
    );
    let none = put_annotation(&Bench::new(), &bare(), AnnotationKind::Edge, 0, 0).unwrap_err();
    assert_eq!(
        none.to_string(),
        "there is no edge #0: the reconstruction has no edge annotations"
    );
    let (one, _) = delete_annotation(&annotated(), AnnotationKind::Edge, 0).unwrap();
    let past = EditableAnnotation::from_stored(&one, AnnotationKind::Edge, 1, 0).unwrap_err();
    assert_eq!(
        past.to_string(),
        "there is no edge #1: the reconstruction has 1 edge annotation, edge #0"
    );
}

#[test]
fn the_kind_has_its_names() {
    assert_eq!(AnnotationKind::Edge.name(), "edge");
    assert_eq!(AnnotationKind::Edge.title(), "Edge");
    assert_eq!(AnnotationKind::Edge.to_string(), "edge");
    assert_eq!(
        AnnotationKind::from_name("edge"),
        Some(AnnotationKind::Edge)
    );
    assert_eq!(AnnotationKind::from_name("corner"), None);
    assert_eq!(annotation_title(AnnotationKind::Edge, 4), "edge #4");
    assert_eq!(AnnotationKind::Edge.count(annotated().annotations()), 2);
    assert_eq!(AnnotationKind::Edge.count(bare().annotations()), 0);
}

#[test]
fn an_edge_starts_from_one_vertex_with_its_tangent_and_sides() {
    let value = annotated();
    let (bench, label) =
        start_edge(&Bench::new(), &value, 1, [141.6, 198.2], [-3.0, 4.0], RIGHT).unwrap();
    let stem = image_stem(&value, 1);
    assert_eq!(label, format!("edge from {stem}@142,198"));
    let item = bench.annotation(&label).unwrap();
    assert_eq!(item.origin, None);
    assert_eq!(item.label, "edge 1");
    assert_eq!(
        vertices(item),
        [EditableEdgeVertex {
            image: 1,
            pixel: [141.6, 198.2],
            tangent: [-0.6, 0.8],
            sides: RIGHT,
        }]
    );
    // The next default label skips the one the item on the bench holds.
    assert_eq!(default_edge_label(&bench, &value), "edge 2");
    let (bench, second) = start_edge(&bench, &value, 1, [142.4, 197.6], [1.0, 0.0], LEFT).unwrap();
    assert_eq!(second, format!("edge from {stem}@142,198 (2)"));
    assert_eq!(bench.annotation(&second).unwrap().label, "edge 2");
}

#[test]
fn the_default_label_skips_the_labels_stored_edges_hold() {
    let mut rows = stored_rows();
    rows[0].label = "edge 1".into();
    rows[1].label = "edge 3".into();
    let mut recon = SfmrReconstruction::demo(10);
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&rows));
    let value = EditedReconstruction::new(Arc::new(recon));
    assert_eq!(default_edge_label(&Bench::new(), &value), "edge 2");
    // A measurement on the bench labelled `edge 2` is no annotation, so it
    // does not take the label.
    let (bench, measurement) = start_measurement(
        &Bench::new(),
        &value,
        MeasurementEndpoint {
            image: 0,
            pixel: [1.0, 1.0],
        },
    )
    .unwrap();
    let labelled = set_measurement_label(bench.measurement(&measurement).unwrap(), "edge 2");
    let bench = bench
        .replace(
            &measurement,
            BenchItem::Measurement(Arc::new(labelled.unwrap())),
        )
        .unwrap();
    assert_eq!(bench.measurement(&measurement).unwrap().label, "edge 2");
    assert_eq!(default_edge_label(&bench, &value), "edge 2");
}

#[test]
fn a_start_refuses_a_vertex_that_is_not_one() {
    let value = bare();
    let start = |image, pixel, tangent, sides| {
        start_edge(&Bench::new(), &value, image, pixel, tangent, sides)
            .unwrap_err()
            .to_string()
    };
    assert_eq!(
        start(8, [1.0, 1.0], [1.0, 0.0], LEFT),
        "vertex 0 is in image 8, past the reconstruction's 8 images"
    );
    assert_eq!(
        start(2, [1920.0, 3.0], [1.0, 0.0], LEFT),
        "vertex 0's pixel (1920, 3) is outside image 2, which is [0, 1920) x [0, 1080)"
    );
    assert_eq!(
        start(2, [f64::NAN, 3.0], [1.0, 0.0], LEFT),
        "vertex 0's pixel (NaN, 3) is outside image 2, which is [0, 1920) x [0, 1080)"
    );
    assert_eq!(
        start(2, [5.0, 3.0], [0.0, 0.0], LEFT),
        "vertex 0's tangent (0, 0) is not a direction: it must be finite and not zero"
    );
    assert_eq!(
        start(2, [5.0, 3.0], [f64::INFINITY, 1.0], LEFT),
        "vertex 0's tangent (inf, 1) is not a direction: it must be finite and not zero"
    );
    assert_eq!(
        start(2, [5.0, 3.0], [1.0, f64::NAN], LEFT),
        "vertex 0's tangent (1, NaN) is not a direction: it must be finite and not zero"
    );
    let neither = EdgeSides {
        left: false,
        right: false,
    };
    assert_eq!(
        start(2, [5.0, 3.0], [1.0, 0.0], neither),
        "vertex 0 has neither side flag set: a vertex states a surface to the left of the \
         edge, to the right, or both"
    );
}

#[test]
fn a_vertex_is_added_at_the_end_or_between_two_and_takes_the_flags_before_it() {
    let value = annotated();
    let item = rim(&value);
    // At the end, in another image than the vertex before it, with no flags
    // given: it takes that vertex's.
    let ended = add_edge_vertex(&value, &item, 3, 6, [10.0, 20.0], [0.0, 2.0], None).unwrap();
    assert_eq!(ended.vertex_count(), 4);
    assert_eq!(
        vertices(&ended)[3],
        EditableEdgeVertex {
            image: 6,
            pixel: [10.0, 20.0],
            tangent: [0.0, 1.0],
            sides: EdgeSides::BOTH,
        }
    );
    assert_eq!(vertices(&ended)[..3], vertices(&item)[..]);
    // Between vertices 0 and 1, with flags given.
    let between =
        add_edge_vertex(&value, &item, 1, 0, [200.0, 200.0], [5.0, 0.0], Some(RIGHT)).unwrap();
    assert_eq!(vertices(&between)[1].pixel, [200.0, 200.0]);
    assert_eq!(vertices(&between)[1].sides, RIGHT);
    assert_eq!(vertices(&between)[0], vertices(&item)[0]);
    assert_eq!(vertices(&between)[2..], vertices(&item)[1..]);
    // Between, with none given: those of vertex 0.
    let carried = add_edge_vertex(&value, &item, 1, 0, [200.0, 200.0], [5.0, 0.0], None).unwrap();
    assert_eq!(vertices(&carried)[1].sides, LEFT);
    // The label and the origin are left alone.
    assert_eq!((&ended.label, ended.origin), (&item.label, item.origin));

    let refused = |index, image, pixel, tangent, sides| {
        add_edge_vertex(&value, &item, index, image, pixel, tangent, sides)
            .unwrap_err()
            .to_string()
    };
    let place = "a vertex is added between two vertices or at the end, at an index from 1 to 3, \
                 so not at index";
    assert_eq!(
        refused(0, 0, [1.0, 1.0], [1.0, 0.0], None),
        format!("{place} 0")
    );
    assert_eq!(
        refused(4, 0, [1.0, 1.0], [1.0, 0.0], None),
        format!("{place} 4")
    );
    assert_eq!(
        refused(3, 9, [1.0, 1.0], [1.0, 0.0], None),
        "vertex 3 is in image 9, past the reconstruction's 8 images"
    );
    assert_eq!(
        refused(2, 0, [-0.5, 1.0], [1.0, 0.0], None),
        "vertex 2's pixel (-0.5, 1) is outside image 0, which is [0, 1920) x [0, 1080)"
    );
    assert_eq!(
        refused(2, 0, [1.0, 1.0], [0.0, -0.0], None),
        "vertex 2's tangent (0, -0) is not a direction: it must be finite and not zero"
    );
    let neither = EdgeSides {
        left: false,
        right: false,
    };
    assert!(refused(2, 0, [1.0, 1.0], [1.0, 0.0], Some(neither))
        .starts_with("vertex 2 has neither side flag set"));
}

#[test]
fn a_vertex_moves_within_its_image_or_to_another_with_its_tangent() {
    let value = annotated();
    let item = rim(&value);
    // Within its image: the tangent and the flags stay.
    let moved = set_edge_vertex(&value, &item, 1, 0, [310.5, 190.0], None).unwrap();
    assert_eq!(
        vertices(&moved)[1],
        EditableEdgeVertex {
            pixel: [310.5, 190.0],
            ..vertices(&item)[1]
        }
    );
    assert_eq!(vertices(&moved)[0], vertices(&item)[0]);
    assert_eq!(vertices(&moved)[2], vertices(&item)[2]);
    // Within its image with a tangent: both are set.
    let turned = set_edge_vertex(&value, &item, 1, 0, [310.5, 190.0], Some([0.0, -7.0])).unwrap();
    assert_eq!(vertices(&turned)[1].tangent, [0.0, -1.0]);
    // To another image: the flags are kept and the tangent is the one given.
    let switched = set_edge_vertex(&value, &item, 1, 4, [20.0, 30.0], Some([4.0, 3.0])).unwrap();
    assert_eq!(
        vertices(&switched)[1],
        EditableEdgeVertex {
            image: 4,
            pixel: [20.0, 30.0],
            tangent: [0.8, 0.6],
            sides: LEFT,
        }
    );
    let refused = |vertex, image, pixel, tangent| {
        set_edge_vertex(&value, &item, vertex, image, pixel, tangent)
            .unwrap_err()
            .to_string()
    };
    assert_eq!(
        refused(1, 4, [20.0, 30.0], None),
        "vertex 1 moves from image 0 to image 4, and its tangent is a direction in image 0: \
         give its tangent in image 4"
    );
    assert_eq!(
        refused(3, 0, [20.0, 30.0], None),
        "the edge has 3 vertices, 0 to 2, so there is no vertex 3"
    );
    assert_eq!(
        refused(1, 8, [20.0, 30.0], Some([1.0, 0.0])),
        "vertex 1 is in image 8, past the reconstruction's 8 images"
    );
    assert_eq!(
        refused(1, 0, [20.0, 1080.0], None),
        "vertex 1's pixel (20, 1080) is outside image 0, which is [0, 1920) x [0, 1080)"
    );
    assert_eq!(
        refused(1, 0, [20.0, 30.0], Some([0.0, 0.0])),
        "vertex 1's tangent (0, 0) is not a direction: it must be finite and not zero"
    );
}

/// Put in another image, a vertex keeps its pixel and its flags, and its tangent
/// is the edge's direction there where the vertex reads a surface; where it reads
/// none it keeps the numbers it has.
#[test]
fn a_vertex_put_in_another_image_keeps_its_pixel() {
    let value = annotated();
    let item = rim(&value);
    // The demo reconstruction has no patches, so no vertex has a position.
    let put = set_edge_vertex_image(&value, &item, 1, 4).unwrap();
    let expected = EditableEdgeVertex {
        image: 4,
        ..vertices(&item)[1]
    };
    assert_eq!(vertices(&put)[1], expected);
    assert_eq!(vertices(&put)[0], vertices(&item)[0]);
    assert_eq!(set_edge_vertex_image(&value, &item, 1, 0).unwrap(), item);
    let refused = |vertex, image| {
        let refused = set_edge_vertex_image(&value, &item, vertex, image);
        refused.unwrap_err().to_string()
    };
    assert_eq!(
        refused(1, 8),
        "vertex 1 is in image 8, past the reconstruction's 8 images"
    );
    assert!(refused(3, 0).ends_with("so there is no vertex 3"));
}

#[test]
fn a_tangent_is_held_normalised_whatever_its_length() {
    let item = rim(&annotated());
    let unit_length = |t: [f32; 2]| f64::from(t[0]).hypot(f64::from(t[1]));
    for given in [
        [3.0, -4.0],
        [1e300, 1e300],
        [f64::MAX, f64::MAX],
        [5e-324, 0.0],
        [-1e-200, 1e-200],
    ] {
        let set = set_edge_vertex_tangent(&item, 2, given).unwrap();
        let held = vertices(&set)[2].tangent;
        assert!(
            (unit_length(held) - 1.0).abs() < 1e-6,
            "{given:?} is held as {held:?}"
        );
        // It points the way it was given.
        assert_eq!(held[0].signum(), given[0].signum() as f32);
        assert_eq!(vertices(&set)[2].pixel, vertices(&item)[2].pixel);
        assert_eq!(vertices(&set)[2].sides, vertices(&item)[2].sides);
        assert_eq!(vertices(&set)[..2], vertices(&item)[..2]);
    }
    assert_eq!(
        vertices(&set_edge_vertex_tangent(&item, 0, [3.0, -4.0]).unwrap())[0].tangent,
        [0.6, -0.8]
    );
    // A tangent that points against the order of the vertices is kept.
    let against = set_edge_vertex_tangent(&item, 0, [-1.0, 0.0]).unwrap();
    assert_eq!(vertices(&against)[0].tangent, [-1.0, 0.0]);
    assert_eq!(
        set_edge_vertex_tangent(&item, 0, [f64::NAN, 0.0])
            .unwrap_err()
            .to_string(),
        "vertex 0's tangent (NaN, 0) is not a direction: it must be finite and not zero"
    );
    assert_eq!(
        set_edge_vertex_tangent(&item, 5, [1.0, 0.0]).unwrap_err(),
        EdgeStepRefusal::NoSuchVertex {
            vertex: 5,
            vertex_count: 3
        }
    );
}

#[test]
fn the_sides_are_set_together_and_never_both_cleared() {
    let item = rim(&annotated());
    let neither = EdgeSides {
        left: false,
        right: false,
    };
    let one = set_edge_vertex_sides(&item, 0, RIGHT).unwrap();
    assert_eq!(vertices(&one)[0].sides, RIGHT);
    assert_eq!(vertices(&one)[0].tangent, vertices(&item)[0].tangent);
    assert_eq!(vertices(&one)[1..], vertices(&item)[1..]);
    assert_eq!(
        set_edge_vertex_sides(&item, 1, neither).unwrap_err(),
        EdgeStepRefusal::Vertex(AnnotationCommitRefusal::NoSide { vertex: 1 })
    );
    assert_eq!(
        set_edge_vertex_sides(&item, 3, RIGHT).unwrap_err(),
        EdgeStepRefusal::NoSuchVertex {
            vertex: 3,
            vertex_count: 3
        }
    );
    let all = set_edge_sides(&item, RIGHT).unwrap();
    assert!(vertices(&all).iter().all(|v| v.sides == RIGHT));
    for (after, before) in vertices(&all).iter().zip(vertices(&item)) {
        assert_eq!(
            (after.image, after.pixel, after.tangent),
            (before.image, before.pixel, before.tangent)
        );
    }
    assert!(matches!(
        set_edge_sides(&item, neither),
        Err(EdgeStepRefusal::Vertex(
            AnnotationCommitRefusal::NoSide { .. }
        ))
    ));
    assert!(EdgeSides::BOTH.any() && LEFT.any() && !neither.any());
}

#[test]
fn reversing_an_edge_negates_the_tangents_and_exchanges_the_sides() {
    let item = rim(&annotated());
    let reversed = reverse_edge(&item);
    assert_eq!(
        vertices(&reversed),
        [
            EditableEdgeVertex {
                image: 3,
                pixel: [40.0, 50.0],
                tangent: [-0.0, 1.0],
                sides: EdgeSides::BOTH,
            },
            EditableEdgeVertex {
                image: 0,
                pixel: [300.0, 200.25],
                tangent: [-0.6, -0.8],
                sides: RIGHT,
            },
            EditableEdgeVertex {
                image: 0,
                pixel: [100.5, 200.25],
                tangent: [-1.0, -0.0],
                sides: RIGHT,
            },
        ]
    );
    assert_eq!(
        (&reversed.label, reversed.origin),
        (&item.label, item.origin)
    );
    assert_eq!(reverse_edge(&reversed), item);
    // The flagged side is the same side of the edge in the photograph: the
    // left of the tangent before is the right of the negated one.
    let side = |v: &EditableEdgeVertex| {
        let [tx, ty] = v.tangent;
        // A driver's right of `(tx, ty)` is `(-ty, tx)`.
        let right = [-ty, tx];
        if v.sides.right {
            right
        } else {
            [-right[0], -right[1]]
        }
    };
    assert_eq!(side(&vertices(&item)[1]), side(&vertices(&reversed)[1]));
}

#[test]
fn a_vertex_is_removed_but_never_the_only_one() {
    let value = annotated();
    let item = rim(&value);
    let shorter = remove_edge_vertex(&item, 1).unwrap();
    assert_eq!(vertices(&shorter), [vertices(&item)[0], vertices(&item)[2]]);
    let one = remove_edge_vertex(&shorter, 0).unwrap();
    assert_eq!(vertices(&one), [vertices(&item)[2]]);
    let only = remove_edge_vertex(&one, 0).unwrap_err();
    assert_eq!(only, EdgeStepRefusal::OnlyVertex);
    assert_eq!(
        only.to_string(),
        "this is the edge's only vertex, and an edge on the bench keeps at least one"
    );
    assert_eq!(
        remove_edge_vertex(&one, 1).unwrap_err().to_string(),
        "the edge has 1 vertex, vertex 0, so there is no vertex 1"
    );
    // An item made by hand with no vertices is refused in words of its own.
    let empty = EditableAnnotation {
        body: EditableAnnotationBody::Edge(EditableEdge { vertices: vec![] }),
        ..item.clone()
    };
    assert_eq!(
        remove_edge_vertex(&empty, 0).unwrap_err().to_string(),
        "the edge has no vertices, so there is no vertex 0"
    );
    assert_eq!(
        add_edge_vertex(&value, &empty, 0, 0, [1.0, 1.0], [1.0, 0.0], Some(LEFT))
            .unwrap_err()
            .to_string(),
        "a vertex is added after another one, and the edge has no vertices"
    );
}

#[test]
fn a_label_is_kept_as_given_unless_the_file_does_not_store_it() {
    let item = rim(&annotated());
    for label in [" table rim ", "façade 正面 🏠", &"é".repeat(512)] {
        let renamed = set_annotation_label(&item, label).unwrap();
        assert_eq!(renamed.label, label);
        assert_eq!(renamed.body, item.body);
        assert_eq!(renamed.origin, item.origin);
    }
    for (label, error, sentence) in refused_labels() {
        let refused = set_annotation_label(&item, &label).unwrap_err();
        assert_eq!(refused, error);
        assert_eq!(refused.to_string(), sentence);
    }
}

/// An edge of `pixels` in image 0, each vertex with the tangent `+x`.
fn polyline(pixels: &[(u32, [f64; 2])]) -> EditableAnnotation {
    EditableAnnotation {
        origin: None,
        label: "line".into(),
        body: EditableAnnotationBody::Edge(EditableEdge {
            vertices: pixels
                .iter()
                .map(|&(image, pixel)| EditableEdgeVertex {
                    image,
                    pixel,
                    tangent: [1.0, 0.0],
                    sides: EdgeSides::BOTH,
                })
                .collect(),
        }),
    }
}

fn offered(item: &EditableAnnotation, vertex: usize) -> ([f32; 2], EdgeTangentSource) {
    match offer_edge_vertex_tangent(item, vertex).unwrap() {
        EdgeTangentOffer::Tangent { tangent, from } => (tangent, from),
        other => panic!("no tangent offered: {other:?}"),
    }
}

#[test]
fn a_tangent_is_offered_from_the_neighbours_in_the_vertex_s_image() {
    // A right angle: along +x, then along +y (down the picture).
    let item = polyline(&[(0, [10.0, 10.0]), (0, [50.0, 10.0]), (0, [50.0, 90.0])]);
    assert_eq!(
        offered(&item, 0),
        ([1.0, 0.0], EdgeTangentSource::NextVertex)
    );
    assert_eq!(
        offered(&item, 2),
        ([0.0, 1.0], EdgeTangentSource::PreviousVertex)
    );
    // The bisector halves the turn, whatever the two lengths are.
    let (bisector, from) = offered(&item, 1);
    assert_eq!(from, EdgeTangentSource::Bisector);
    let half = std::f32::consts::FRAC_1_SQRT_2;
    assert!((bisector[0] - half).abs() < 1e-6 && (bisector[1] - half).abs() < 1e-6);
    assert_eq!(
        offer_edge_vertex_tangent(&item, 1).unwrap().tangent(),
        Some(bisector)
    );
    assert_eq!(offer_edge_vertex_tangent(&item, 1).unwrap().reason(), None);
    // The item's stored tangents play no part in an offer: the same pixels
    // with other tangents are offered the same.
    let mut turned = item.clone();
    let EditableAnnotationBody::Edge(edge) = &mut turned.body;
    for vertex in &mut edge.vertices {
        vertex.tangent = [0.0, -1.0];
    }
    for vertex in 0..3 {
        assert_eq!(
            offer_edge_vertex_tangent(&turned, vertex),
            offer_edge_vertex_tangent(&item, vertex)
        );
    }
    assert_eq!(EdgeTangentSource::Bisector.name(), "bisector");
    assert_eq!(EdgeTangentSource::NextVertex.name(), "next_vertex");
    assert_eq!(EdgeTangentSource::PreviousVertex.name(), "previous_vertex");
}

#[test]
fn an_offer_reads_no_neighbour_in_another_image_and_passes_over_one_at_the_same_pixel() {
    // Vertex 1's neighbour before is in another image, so only the one after
    // gives a direction, though its pixel there is to the left.
    let item = polyline(&[(3, [0.0, 10.0]), (0, [50.0, 10.0]), (0, [50.0, 90.0])]);
    assert_eq!(
        offered(&item, 1),
        ([0.0, 1.0], EdgeTangentSource::NextVertex)
    );
    // Vertex 0 has no neighbour in its image at all.
    let none = offer_edge_vertex_tangent(&item, 0).unwrap();
    assert_eq!(none, EdgeTangentOffer::NoNeighbourInImage);
    assert_eq!(none.tangent(), None);
    assert_eq!(
        none.reason().unwrap(),
        "no neighbouring vertex is in this vertex's image at another pixel, so nothing gives a \
         direction there"
    );
    // A vertex of another image between two of this one ends the search: the
    // vertex past it is no neighbour.
    let split = polyline(&[(0, [10.0, 10.0]), (3, [20.0, 20.0]), (0, [50.0, 10.0])]);
    assert_eq!(
        offer_edge_vertex_tangent(&split, 0).unwrap(),
        EdgeTangentOffer::NoNeighbourInImage
    );
    // A neighbour at the vertex's own pixel, as the file holds it, is passed
    // over, and the next one in the image gives the direction.
    let doubled = polyline(&[
        (0, [10.0, 10.0]),
        (0, [10.0 + 1e-9, 10.0]),
        (0, [10.0, 70.0]),
    ]);
    assert_eq!(
        offered(&doubled, 0),
        ([0.0, 1.0], EdgeTangentSource::NextVertex)
    );
    assert_eq!(
        offered(&doubled, 2),
        ([0.0, 1.0], EdgeTangentSource::PreviousVertex)
    );
    // An edge of one vertex, and one whose vertices are all at one pixel.
    let alone = polyline(&[(0, [10.0, 10.0])]);
    assert_eq!(
        offer_edge_vertex_tangent(&alone, 0).unwrap(),
        EdgeTangentOffer::NoNeighbourInImage
    );
    let stacked = polyline(&[(0, [10.0, 10.0]), (0, [10.0, 10.0])]);
    assert_eq!(
        offer_edge_vertex_tangent(&stacked, 1).unwrap(),
        EdgeTangentOffer::NoNeighbourInImage
    );
    assert_eq!(
        offer_edge_vertex_tangent(&alone, 1).unwrap_err(),
        EdgeStepRefusal::NoSuchVertex {
            vertex: 1,
            vertex_count: 1
        }
    );
}

#[test]
fn no_bisector_is_offered_where_the_edge_doubles_back() {
    // Out along +x and straight back: a turn of 180 degrees.
    let back = polyline(&[(0, [10.0, 10.0]), (0, [50.0, 10.0]), (0, [20.0, 10.0])]);
    let offer = offer_edge_vertex_tangent(&back, 1).unwrap();
    assert_eq!(offer, EdgeTangentOffer::DoublesBack { turn_deg: 180.0 });
    assert_eq!(offer.tangent(), None);
    assert_eq!(
        offer.reason().unwrap(),
        "the edge doubles back at this vertex, turning by 180 degrees, more than 150, so the \
         bisector of its two segments is not stable"
    );
    // The ends of that edge still take their one segment.
    assert_eq!(
        offered(&back, 2),
        ([-1.0, 0.0], EdgeTangentSource::PreviousVertex)
    );
    // A turn of 135 degrees is offered its bisector, and one of 153 is not.
    let turn = |degrees: f64| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        polyline(&[
            (0, [100.0, 500.0]),
            (0, [200.0, 500.0]),
            (0, [200.0 + 100.0 * cos, 500.0 + 100.0 * sin]),
        ])
    };
    let (tangent, from) = offered(&turn(135.0), 1);
    assert_eq!(from, EdgeTangentSource::Bisector);
    let expected = (
        67.5f64.to_radians().cos() as f32,
        67.5f64.to_radians().sin() as f32,
    );
    assert!((tangent[0] - expected.0).abs() < 1e-5 && (tangent[1] - expected.1).abs() < 1e-5);
    match offer_edge_vertex_tangent(&turn(153.0), 1).unwrap() {
        EdgeTangentOffer::DoublesBack { turn_deg } => assert!((turn_deg - 153.0).abs() < 1e-3),
        other => panic!("a bisector was offered at a turn of 153 degrees: {other:?}"),
    }
    assert_eq!(EDGE_DOUBLE_BACK_TURN_DEG, 150.0);
}

#[test]
fn deleting_an_image_removes_its_vertices_and_moves_later_ones_down() {
    let value = annotated();
    let item = rim(&value);
    // Image 0 holds vertices 0 and 1; vertex 2 is in image 3.
    // Nothing here has a patch, so no vertex has another image to go to.
    let delete = |image| {
        let deletion = item.delete_image(&value, image)?;
        assert_eq!(deletion.vertices_moved, 0);
        let removed = deletion.vertices_removed();
        Some((deletion.annotation, removed, deletion.places))
    };
    let (after, removed, places) = delete(0).unwrap();
    assert_eq!(removed, 2);
    assert_eq!(places, [None, None, Some(0)]);
    assert_eq!(
        vertices(&after),
        [EditableEdgeVertex {
            image: 2,
            ..vertices(&item)[2]
        }]
    );
    assert_eq!(after.origin, item.origin);
    // An image between the two: nothing removed, the later vertex moves.
    let (after, removed, places) = delete(2).unwrap();
    assert_eq!(places, [Some(0), Some(1), Some(2)]);
    assert_eq!(removed, 0);
    assert_eq!(vertices(&after)[..2], vertices(&item)[..2]);
    assert_eq!(vertices(&after)[2].image, 2);
    assert_eq!(vertices(&after)[2].tangent, vertices(&item)[2].tangent);
    // An image past every vertex: the caller keeps the item it has.
    assert!(delete(4).is_none());
    // The image of the last vertex: the two before it stay as neighbours.
    let (after, removed, _) = delete(3).unwrap();
    assert_eq!(removed, 1);
    assert_eq!(vertices(&after), &vertices(&item)[..2]);
}

#[test]
fn the_bench_follows_an_image_delete_and_discards_an_edge_left_with_no_vertex() {
    let value = annotated();
    let (bench, rim_label) =
        put_annotation(&Bench::new(), &value, AnnotationKind::Edge, 0, 0).unwrap();
    let (bench, fold_label) = put_annotation(&bench, &value, AnnotationKind::Edge, 1, 0).unwrap();
    let (rim_id, fold_id) = (
        bench.id(&rim_label).unwrap(),
        bench.id(&fold_label).unwrap(),
    );

    // Image 5 holds both vertices of `fold` and none of `rim`.
    let (after, report) = bench.delete_image(&value, 5);
    assert_eq!(report.discarded, std::slice::from_ref(&fold_label));
    assert_eq!(report.vertices_dropped, 2);
    assert!(report.moved_annotations.is_empty());
    assert!(report.changed());
    assert_eq!(after.len(), 1);
    assert!(Arc::ptr_eq(
        after.annotation(&rim_label).unwrap(),
        bench.annotation(&rim_label).unwrap()
    ));

    // Image 3 holds one vertex of `rim`; `fold` moves down from 5 to 4.
    let (after, report) = bench.delete_image(&value, 3);
    assert_eq!(report.vertices_dropped, 1);
    let moved: Vec<ItemId> = report.moved_annotations.iter().map(|m| m.0).collect();
    assert_eq!(moved, [rim_id, fold_id]);
    assert_eq!(report.vertices_moved, 0);
    assert_eq!(
        report.vertex_map(rim_id),
        Some(&[Some(0), Some(1), None][..])
    );
    assert!(report.discarded.is_empty());
    // The moved annotations alone make the report one of a change.
    assert!(report.changed());
    assert_eq!(report.endpoints_cleared, 0);
    assert_eq!(after.annotation(&rim_label).unwrap().vertex_count(), 2);
    assert!(vertices(after.annotation(&fold_label).unwrap())
        .iter()
        .all(|v| v.image == 4));
    assert_eq!(after.id(&rim_label), Some(rim_id));

    // Image 0 holds two of `rim`'s three vertices: left with one, it stays.
    let (after, report) = bench.delete_image(&value, 0);
    assert!(report.discarded.is_empty());
    assert_eq!(report.vertices_dropped, 2);
    assert_eq!(after.annotation(&rim_label).unwrap().vertex_count(), 1);
    assert_eq!(after.len(), 2);

    // An image past every vertex changes nothing.
    let (after, report) = bench.delete_image(&value, 7);
    assert!(!report.changed());
    assert_eq!(after, bench);
}

#[test]
fn a_reorder_of_the_images_gives_each_vertex_its_image_s_new_index() {
    let value = annotated();
    let item = rim(&value);
    // Images 0 and 3 change places.
    let swapped = item.renumber_images(&[3, 1, 2, 0, 4, 5, 6, 7]).unwrap();
    let images: Vec<u32> = vertices(&swapped).iter().map(|v| v.image).collect();
    assert_eq!(images, [3, 3, 0]);
    for (after, before) in vertices(&swapped).iter().zip(vertices(&item)) {
        assert_eq!(
            (after.pixel, after.tangent, after.sides),
            (before.pixel, before.tangent, before.sides)
        );
    }
    assert_eq!(swapped.origin, item.origin);
    // A reorder that moves none of its images: the caller keeps the item.
    assert!(item.renumber_images(&[0, 2, 1, 3, 4, 6, 5, 7]).is_none());
    // An image past the map keeps its index.
    assert!(item.renumber_images(&[0]).is_none());

    let (bench, label) = put_annotation(&Bench::new(), &value, AnnotationKind::Edge, 0, 0).unwrap();
    let id = bench.id(&label).unwrap();
    let (after, changed) = bench.renumber_images(&[3, 1, 2, 0, 4, 5, 6, 7]);
    assert!(changed);
    assert_eq!(**after.annotation(&label).unwrap(), swapped);
    assert_eq!(after.id(&label), Some(id));
    let (same, changed) = bench.renumber_images(&[0, 2, 1, 3, 4, 6, 5, 7]);
    assert!(!changed);
    assert!(Arc::ptr_eq(
        same.annotation(&label).unwrap(),
        bench.annotation(&label).unwrap()
    ));
}

#[test]
fn a_commit_of_the_row_as_it_stands_writes_nothing() {
    let value = annotated();
    let item = rim(&value);
    let commit = commit_annotation(&value, &item, Some(0)).unwrap();
    assert!(!commit.wrote);
    assert!(commit.replaced);
    assert_eq!(commit.index, 0);
    assert_eq!(commit.value, value);
    assert!(!commit.value.has_edits());
    assert_eq!(
        commit.label("dino"),
        "Committed edge #0 in dino: no effect, the row already holds it"
    );
    // Against the other row it is a change.
    assert!(commit_annotation(&value, &item, Some(1)).unwrap().wrote);
}

#[test]
fn a_commit_replaces_its_row_and_leaves_the_others() {
    let value = annotated();
    let item = set_edge_vertex(&value, &rim(&value), 2, 3, [41.25, 50.0], None).unwrap();
    let item = set_annotation_label(&item, "table rim").unwrap();
    let commit = commit_annotation(&value, &item, Some(0)).unwrap();
    assert!(commit.wrote && commit.replaced);
    assert_eq!(commit.index, 0);
    assert_eq!(commit.kind, AnnotationKind::Edge);
    assert_eq!(commit.label("dino"), "Committed edge #0 in dino");
    let rows = stored_edges(&commit.value);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].label, "table rim");
    assert_eq!(rows[0].vertices[2].xy, [41.25, 50.0]);
    assert_eq!(rows[0].vertices[..2], stored_rows()[0].vertices[..2]);
    assert_eq!(rows[1], stored_rows()[1]);
    assert_eq!(valid(&commit.value), Ok(()));
    // The new value shares the base of the one committed into and holds
    // annotations of its own.
    assert!(Arc::ptr_eq(&commit.value.base, &value.base));
    assert!(commit.value.has_edits());
    assert_ne!(commit.value, value);
    // The item put back from the row it wrote commits to no effect.
    let again = EditableAnnotation::from_stored(&commit.value, AnnotationKind::Edge, 0, 1).unwrap();
    assert!(
        !commit_annotation(&commit.value, &again, Some(0))
            .unwrap()
            .wrote
    );
}

#[test]
fn a_commit_with_no_row_appends_one_and_materializes() {
    // The first edge of a reconstruction that has none, made step by step.
    let value = bare();
    let (bench, label) =
        start_edge(&Bench::new(), &value, 2, [100.0, 100.0], [1.0, 0.0], LEFT).unwrap();
    let item = bench.annotation(&label).unwrap();
    let item = add_edge_vertex(&value, item, 1, 2, [180.0, 100.0], [1.0, 1.0], None).unwrap();
    let item = add_edge_vertex(&value, &item, 2, 6, [30.0, 40.0], [0.0, 1.0], None).unwrap();
    let commit = commit_annotation(&value, &item, None).unwrap();
    assert!(commit.wrote && !commit.replaced);
    assert_eq!(commit.index, 0);
    assert_eq!(commit.label("bull"), "Added edge #0 in bull");
    assert_eq!(valid(&commit.value), Ok(()));
    let rows = stored_edges(&commit.value);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].label, "edge 1");
    let half = std::f32::consts::FRAC_1_SQRT_2;
    assert_eq!(
        rows[0].vertices,
        [
            stored_vertex(2, [100.0, 100.0], [1.0, 0.0], LEFT),
            stored_vertex(2, [180.0, 100.0], [half, half], LEFT),
            stored_vertex(6, [30.0, 40.0], [0.0, 1.0], LEFT),
        ]
    );
    // A second append goes after it.
    let second = commit_annotation(&commit.value, &item, None).unwrap();
    assert_eq!(second.index, 1);
    assert_eq!(stored_edges(&second.value).len(), 2);

    // Materializing writes the value's own annotations and their count, and
    // leaves the number of points as it was.
    let (plain, _) = second.value.materialize();
    assert_eq!(plain.image_set.annotations, *second.value.annotations());
    assert_eq!(plain.metadata.annotation_edge_count, Some(2));
    assert_eq!(plain.point_count(), value.base.point_count());
}

#[test]
fn a_commit_or_delete_of_one_kind_of_annotation_keeps_the_other() {
    let value = annotated();
    let (bench, label) = start_measurement(
        &Bench::new(),
        &value,
        MeasurementEndpoint {
            image: 0,
            pixel: [5.0, 6.0],
        },
    )
    .unwrap();
    let measured = commit_measurement(&value, bench.measurement(&label).unwrap(), None)
        .unwrap()
        .value;
    assert_eq!(stored_edges(&measured), stored_rows());
    let item = set_annotation_label(&rim(&measured), "table rim").unwrap();
    let both = commit_annotation(&measured, &item, Some(0)).unwrap().value;
    let distances = measured.annotations().distance.clone();
    assert_eq!(both.annotations().distance, distances);
    assert_eq!(both.annotations().annotation_distance_count(), 1);
    assert_eq!(stored_edges(&both)[0].label, "table rim");

    let (no_distance, _) = delete_measurement(&both, MeasurementKind::Distance, 0).unwrap();
    assert_eq!(no_distance.annotations().distance, None);
    assert_eq!(stored_edges(&no_distance), stored_edges(&both));
    let (one_edge, _) = delete_annotation(&both, AnnotationKind::Edge, 0).unwrap();
    assert_eq!(stored_edges(&one_edge), stored_rows()[1..]);
    assert_eq!(one_edge.annotations().distance, distances);
    let (no_edge, _) = delete_annotation(&one_edge, AnnotationKind::Edge, 0).unwrap();
    assert_eq!(no_edge.annotations().edge, None);
    assert_eq!(no_edge.annotations().distance, distances);
}

#[test]
fn each_commit_refusal_is_the_preconditions_refusal() {
    let value = annotated();
    let item = rim(&value);
    let with = |change: &dyn Fn(&mut EditableAnnotation)| {
        let mut changed = item.clone();
        change(&mut changed);
        changed
    };
    fn edge(item: &mut EditableAnnotation) -> &mut Vec<EditableEdgeVertex> {
        let EditableAnnotationBody::Edge(edge) = &mut item.body;
        &mut edge.vertices
    }
    let cases: Vec<(EditableAnnotation, Option<u32>, &str)> = vec![
        (
            with(&|i| i.label = " ".into()),
            Some(0),
            "a label must not be empty or only white space",
        ),
        (
            with(&|i| i.label = "é".repeat(513)),
            Some(0),
            "a label has at most 512 characters, and this one has 513",
        ),
        (
            with(&|i| i.label = "rim\0".into()),
            Some(0),
            "a label must not hold a control character, and this one holds U+0000 at index 3, \
             counting characters from 0",
        ),
        (
            with(&|i| edge(i).truncate(1)),
            Some(0),
            "a stored edge has at least 2 vertices, and this one has 1",
        ),
        (
            with(&|i| edge(i).clear()),
            None,
            "a stored edge has at least 2 vertices, and this one has 0",
        ),
        (
            with(&|i| edge(i)[2].image = 8),
            Some(0),
            "vertex 2 is in image 8, past the reconstruction's 8 images",
        ),
        (
            with(&|i| edge(i)[1].pixel = [1919.99999, 5.0]),
            Some(0),
            // The `float32` the file would hold is 1920.
            "vertex 1's pixel (1919.99999, 5) is outside image 0, which is [0, 1920) x [0, 1080)",
        ),
        (
            with(&|i| edge(i)[0].tangent = [0.5, 0.5]),
            Some(0),
            "vertex 0's tangent (0.5, 0.5) is not a unit vector: its length must be finite and \
             differ from 1 by at most 0.00001",
        ),
        (
            with(&|i| edge(i)[0].tangent = [f32::NAN, 1.0]),
            Some(0),
            "vertex 0's tangent (NaN, 1) is not a unit vector: its length must be finite and \
             differ from 1 by at most 0.00001",
        ),
        (
            with(&|i| {
                edge(i)[1].sides = EdgeSides {
                    left: false,
                    right: false,
                }
            }),
            Some(0),
            "vertex 1 has neither side flag set: a vertex states a surface to the left of the \
             edge, to the right, or both",
        ),
        (
            item.clone(),
            Some(2),
            "there is no edge #2: the reconstruction has 2 edge annotations, edge #0 to #1",
        ),
    ];
    for (changed, row, sentence) in cases {
        let refused = commit_annotation(&value, &changed, row).unwrap_err();
        assert_eq!(refused.to_string(), sentence);
        // Compared as sentences: one refusal carries a `NaN`, which is not
        // equal to itself.
        assert_eq!(
            commit_annotation_preconditions(&value, &changed, row).map_err(|e| e.to_string()),
            Err(sentence.to_string())
        );
    }
    assert_eq!(
        commit_annotation_preconditions(&value, &item, Some(0)),
        Ok(())
    );
    assert_eq!(commit_annotation_preconditions(&value, &item, None), Ok(()));
    // A tangent against the order of the vertices and two neighbours at one
    // pixel are committed.
    let odd = with(&|i| {
        edge(i)[0].tangent = [-1.0, 0.0];
        edge(i)[1].pixel = edge(i)[0].pixel;
    });
    let commit = commit_annotation(&value, &odd, Some(0)).unwrap();
    assert!(commit.wrote);
    assert_eq!(valid(&commit.value), Ok(()));
    // So is an edge that doubles back, which the offer reports.
    let back = polyline(&[(0, [10.0, 10.0]), (0, [50.0, 10.0]), (0, [20.0, 10.0])]);
    assert!(matches!(
        offer_edge_vertex_tangent(&back, 1),
        Ok(EdgeTangentOffer::DoublesBack { .. })
    ));
    assert_eq!(commit_annotation_preconditions(&value, &back, None), Ok(()));
    let commit = commit_annotation(&value, &back, None).unwrap();
    assert!(commit.wrote);
    assert_eq!(commit.index, 2);
    assert_eq!(valid(&commit.value), Ok(()));
}

#[test]
fn a_commit_into_annotations_the_format_refuses_is_refused_in_its_words() {
    // A stored edge of one vertex, which only a value built by hand holds.
    let mut rows = stored_rows();
    rows[1].vertices.truncate(1);
    let mut recon = SfmrReconstruction::demo(10);
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&rows));
    let value = EditedReconstruction::new(Arc::new(recon));
    let item = set_annotation_label(&rim(&value), "table rim").unwrap();
    let refused = commit_annotation(&value, &item, Some(0)).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "the annotations would not be valid: annotations/edge/vertex_counts row 1 is 1, and an \
         edge has at least 2 vertices"
    );
    assert!(matches!(refused, AnnotationCommitRefusal::Invalid(_)));
    assert_eq!(
        commit_annotation_preconditions(&value, &item, Some(0)),
        Err(refused)
    );
    // Replacing the row at fault with a valid edge is taken.
    let commit = commit_annotation(&value, &item, Some(1)).unwrap();
    assert_eq!(valid(&commit.value), Ok(()));
}

#[test]
fn a_direct_delete_removes_the_row_and_reports_where_the_others_went() {
    let value = annotated();
    let (after, map) = delete_annotation(&value, AnnotationKind::Edge, 0).unwrap();
    assert_eq!(map, [None, Some(0)]);
    assert_eq!(stored_edges(&after), [stored_rows()[1].clone()]);
    assert_eq!(valid(&after), Ok(()));
    assert!(Arc::ptr_eq(&after.base, &value.base));
    let (after, map) = delete_annotation(&value, AnnotationKind::Edge, 1).unwrap();
    assert_eq!(map, [Some(0), None]);
    assert_eq!(stored_edges(&after), [stored_rows()[0].clone()]);
    // The last row leaves the kind absent, and the plain value holds no
    // count.
    let (none, map) = delete_annotation(&after, AnnotationKind::Edge, 0).unwrap();
    assert_eq!(map, [None]);
    assert!(none.annotations().is_empty());
    assert_eq!(none.materialize().0.metadata.annotation_edge_count, None);
    assert_eq!(
        delete_annotation(&none, AnnotationKind::Edge, 0)
            .unwrap_err()
            .to_string(),
        "there is no edge #0: the reconstruction has no edge annotations"
    );
    assert_eq!(
        delete_annotation(&value, AnnotationKind::Edge, 2).unwrap_err(),
        NoSuchAnnotation {
            kind: AnnotationKind::Edge,
            index: 2,
            count: 2
        }
    );
}
