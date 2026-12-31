// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A distance's endpoint in a dropped image, moved to another image by
//! `SfmrReconstruction::subset_by_image_indices`. The search is the one an
//! edge's vertex has, which `moved_vertex.rs` tests; here is what a distance
//! asks of it and what the subset does with the answer.

use super::moved_vertex::Rig;
use super::*;
use crate::reconstruction::DistanceSubsetReport;
use crate::{DistanceAnnotationRow, DistanceEndpoint, LengthUnit};

const P: [f64; 3] = [-0.8, 0.3, 0.0];
const Q: [f64; 3] = [0.9, 0.7, 0.2];

/// Points at [`P`] and [`Q`], each with a patch 0.4 wide, seen in these images.
fn two_points(p: &[usize], q: &[usize]) -> Vec<Pt> {
    [(P, p), (Q, q)]
        .map(|([x, y, z], images)| Pt {
            images: images.to_vec(),
            ..pt(x, y, z, 0.2)
        })
        .into()
}

/// The place `(dx, dy)` from `at`, both in the plane of its patch.
fn beside(at: [f64; 3], dx: f64, dy: f64) -> Vector3<f64> {
    Vector3::from(at) + Vector3::new(dx, dy, 0.0)
}

fn end(rig: &Rig, image: usize, place: Vector3<f64>) -> Option<DistanceEndpoint> {
    Some(DistanceEndpoint {
        image: image as u32,
        xy: rig.pixel(image, place, 1.0).map(|c| c as f32),
    })
}

fn row(
    label: &str,
    a: Option<DistanceEndpoint>,
    b: Option<DistanceEndpoint>,
) -> DistanceAnnotationRow {
    DistanceAnnotationRow {
        endpoints: [a, b],
        distance: Some(label.len() as f32 + 0.25),
        unit: LengthUnit::Inch,
        label: label.into(),
    }
}

/// What the subset that keeps `keep` holds of `rows`, its report and the text of
/// that.
fn subset(
    rig: &Rig,
    rows: &[DistanceAnnotationRow],
    keep: &[u32],
) -> (
    Vec<DistanceAnnotationRow>,
    DistanceSubsetReport,
    Option<String>,
) {
    let mut recon = rig.recon.clone();
    recon.image_set.annotations.distance = Some(DistanceAnnotationsData::from_rows(rows));
    let (subset, report) = recon
        .subset_by_image_indices_with_report(keep, true)
        .unwrap();
    let distances = subset.annotations().distance.as_ref();
    let text = report.distances.text(&recon);
    let kept = distances.map_or_else(Vec::new, DistanceAnnotationsData::rows);
    (kept, report.distances, text)
}

/// `found` is at the pixel `place` has in image `was`, whose index is now `image`.
fn assert_end(
    rig: &Rig,
    found: Option<DistanceEndpoint>,
    was: usize,
    image: u32,
    place: Vector3<f64>,
) {
    let (found, expected) = (found.unwrap(), end(rig, was, place).unwrap());
    assert_eq!(found.image, image);
    for c in 0..2 {
        assert_close(found.xy[c].into(), expected.xy[c].into(), 1e-3, "pixel");
    }
}

/// One end moves and the other stays at its pixel, or both move, each to the image
/// that sees it. Nothing else of the two distances changes, nor their order.
#[test]
fn one_end_or_both_move_to_where_the_place_is_seen() {
    let rig = Rig::level(&two_points(&[0, 1], &[0, 2]), [-0.3, 0.2, 0.5]);
    let (p, q) = (beside(P, 0.05, -0.1), beside(Q, -0.12, 0.03));
    let rows = [
        row("one", end(&rig, 2, q), end(&rig, 0, p)),
        row("both", end(&rig, 0, p), end(&rig, 0, q)),
    ];
    let (kept, report, text) = subset(&rig, &rows, &[2, 1]);
    assert_eq!(kept.len(), 2);
    for (kept, row) in kept.iter().zip(&rows) {
        assert_eq!(
            (kept.distance, kept.unit, &kept.label),
            (row.distance, row.unit, &row.label)
        );
    }
    let still = rows[0].endpoints[0].unwrap();
    assert_eq!(
        kept[0].endpoints[0],
        Some(DistanceEndpoint { image: 0, ..still })
    );
    assert_end(&rig, kept[0].endpoints[1], 1, 1, p);
    assert_end(&rig, kept[1].endpoints[0], 1, 1, p);
    assert_end(&rig, kept[1].endpoints[1], 2, 0, q);
    let expected = DistanceSubsetReport {
        endpoints_moved: 3,
        distances_dropped: 0,
        rows: vec![Some(0), Some(1)],
    };
    assert_eq!(report, expected);
    let text = text.unwrap();
    assert_eq!(text, "distances: 3 endpoints moved to other images");
}

/// A distance goes whole with an endpoint that no kept image sees or that reads no
/// position, though the other could move, which is then not counted as moved. An
/// endpoint not placed drops nothing.
#[test]
fn a_distance_with_an_end_that_has_nowhere_to_go_is_dropped() {
    let rig = Rig::level(&two_points(&[0, 1], &[0]), [-0.3, 0.2, 0.5]);
    let (p, q) = (beside(P, 0.05, -0.1), beside(Q, 0.0, 0.0));
    // Four widths off the patch, none reaches it.
    let nowhere = end(&rig, 0, beside(P, 0.0, -1.6));
    let rows = [
        row("unseen", end(&rig, 0, p), end(&rig, 0, q)),
        row("absent", None, end(&rig, 0, p)),
        row("unread", nowhere, end(&rig, 0, p)),
        row("neither", None, None),
        row("absent and unseen", end(&rig, 0, q), None),
    ];
    let (kept, report, text) = subset(&rig, &rows, &[1, 2]);
    let labels: Vec<&str> = kept.iter().map(|row| row.label.as_str()).collect();
    assert_eq!(labels, ["absent", "neither"]);
    assert_eq!(kept[0].endpoints[0], None);
    assert_end(&rig, kept[0].endpoints[1], 1, 0, p);
    assert_eq!(kept[1].endpoints, [None, None]);
    let expected = DistanceSubsetReport {
        endpoints_moved: 1,
        distances_dropped: 3,
        rows: vec![None, Some(0), None, Some(1), None],
    };
    assert_eq!(report, expected);
    assert_eq!(
        text.unwrap(),
        "distances: 1 endpoint moved to another image, 3 of 5 distances dropped"
    );

    let (kept, _, text) = subset(&rig, &rows[..1], &[1, 2]);
    assert!(kept.is_empty());
    assert_eq!(text.unwrap(), "distances: 1 of 1 distance dropped");
    // No image dropped, and no placed endpoint in the one dropped.
    assert_eq!(subset(&rig, &rows, &[2, 1, 0]).2, None);
    assert_eq!(subset(&rig, &rows[2..4], &[0, 1]).2, None);
}

/// With several images dropped at once an endpoint goes to a kept one, though a
/// dropped one is nearer face-on.
#[test]
fn endpoints_in_several_dropped_images_go_to_a_kept_one() {
    let rig = Rig::level(&two_points(&[0, 1, 2], &[0, 1, 2]), [-0.3, 0.0, 0.5]);
    let (p, q) = (beside(P, 0.05, -0.1), beside(Q, -0.12, 0.03));
    let rows = [row("across", end(&rig, 0, p), end(&rig, 1, q))];
    let (kept, report, _) = subset(&rig, &rows, &[2]);
    assert_end(&rig, kept[0].endpoints[0], 2, 0, p);
    assert_end(&rig, kept[0].endpoints[1], 2, 0, q);
    assert_eq!(report.endpoints_moved, 2);
    // With image 1 kept, that is the one.
    let (kept, _, _) = subset(&rig, &rows, &[1, 2]);
    assert_end(&rig, kept[0].endpoints[0], 1, 0, p);
}

/// The endpoint may be read from another point's patch in the new image, where
/// that is within a hundredth of a patch's width of the place it was, and not
/// where it is farther.
#[test]
fn an_endpoint_reads_another_point_only_at_the_same_place() {
    // The patches are 0.4 wide: 0.005 and 0.03 of a width behind the first.
    for (by, taken) in [(0.002, true), (0.012, false)] {
        let mut points = two_points(&[0, 1], &[2]);
        let place = beside(P, 0.1, 0.0);
        points.push(Pt {
            images: vec![1, 2],
            ..pt(place.x, place.y, P[2] - by, 0.2)
        });
        let rig = Rig::level(&points, [-0.3, 0.2, 0.5]);
        let value = edited(rig.recon.clone());
        let [before, there] = [0, 1].map(|i| (i as u32, rig.pixel(i, place, 1.0)));
        let read = |(image, pixel)| resolve(&value, image, pixel).unwrap().chosen().point;
        assert_eq!([before, there].map(read), [0, 2], "test setup");
        let options = MeasurementEndpointOptions::default();
        let kept = [false, true, true];
        let moved = move_measurement_endpoints(&value, &[before], &kept, &options)[0];
        assert_eq!(moved.map(|m| m.0), taken.then_some(1), "behind by {by}");
    }
}

/// An endpoint a square holds, which a reader that extends none reads, goes to a
/// view where one holds it before a view with a smaller angle where the pixel's
/// rounding puts it past the border; and to that one where there is no other.
#[test]
fn an_endpoint_read_without_extension_stays_so() {
    let rounded = |xy: [f64; 2]| xy.map(|c| f64::from(c as f32));
    // A place on the border whose rounded pixel is past it in image 1 alone: which
    // way each image rounds changes with where the point is.
    let (value, before) = (0..400)
        .find_map(|n| {
            let [x, y, z] = [P[0] + 0.001 * f64::from(n), P[1], P[2]];
            let point = Pt {
                images: vec![0, 1, 2],
                ..pt(x, y, z, 0.2)
            };
            let rig = Rig::level(&[point], [-0.3, 0.1, 0.5]);
            let before = rounded(rig.pixel(0, beside([x, y, z], 0.2, 0.05), 1.0));
            let value = edited(rig.recon);
            let read = resolve_within(&value, 0, before, 0.0).ok()?;
            let coords = read.chosen().patch_coords;
            let held = |k: u32| {
                let there = rounded(texel_pixel(&value, 0, k as usize, coords)?);
                Some(resolve_within(&value, k, there, 0.0).is_ok())
            };
            (held(1) == Some(false) && held(2) == Some(true)).then_some((value, (0, before)))
        })
        .expect("a place that rounds so");
    let held = |(image, pixel)| resolve_within(&value, image, pixel, 0.0).ok();
    let options = MeasurementEndpointOptions::default();
    let to = |kept: [bool; 3]| {
        move_measurement_endpoints(&value, &[before], &kept, &options)[0].map(|m| (m.0, held(m)))
    };
    let (image, read) = to([false, true, true]).unwrap();
    assert_eq!(image, 2);
    assert!(read.is_some());
    let (image, read) = to([false, true, false]).unwrap();
    assert_eq!(image, 1);
    assert!(read.is_none(), "test setup");
}
