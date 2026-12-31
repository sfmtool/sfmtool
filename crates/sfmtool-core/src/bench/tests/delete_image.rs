// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What deleting an image from the reconstruction does to the bench: the
//! observations in it are dropped, those in later images move down by one, and
//! a track left with none is discarded; and what putting the images in
//! another order does: every observation follows its image, in place.

use std::sync::Arc;

use ndarray::Array3;

use super::super::*;
use crate::reconstruction::edited::EditedReconstruction;
use crate::SfmrReconstruction;

/// A reconstruction of eight images for the bench to be beside.
fn demo() -> EditedReconstruction {
    EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(10)))
}

const SHAPE: [[f64; 2]; 2] = [[1.0, 0.0], [0.0, 1.0]];

/// A cluster with one observation in each of `images`, the reference on
/// `reference` and a template cut.
fn cluster(images: &[u32], reference: usize) -> EditableTrack {
    let mut track = EditableTrack::empty_cluster();
    for (i, &image) in images.iter().enumerate() {
        let mut observation =
            Observation::seeded(image, Provenance::Pixel, [10.0 + i as f64, 20.0], SHAPE);
        observation.verdict = Verdict::In;
        track.observations.push(observation);
    }
    if let Stage::Cluster(payload) = &mut track.stage {
        payload.reference = reference;
        payload.template = Some(ClusterTemplate {
            samples: Array3::zeros((4, 4, 1)),
        });
    }
    track
}

fn put(bench: &Bench, label: &str, track: EditableTrack) -> Bench {
    bench.put(label, BenchItem::Track(Arc::new(track))).0
}

fn images(track: &EditableTrack) -> Vec<u32> {
    track.observations.iter().map(|o| o.image).collect()
}

#[test]
fn observations_in_later_images_move_down_and_the_deleted_image_is_dropped() {
    let track = cluster(&[0, 2, 3, 5], 2);
    let (next, map) = track.delete_image(2).expect("the track observes image 2");
    assert_eq!(images(&next), vec![0, 2, 4]);
    assert_eq!(map, vec![Some(0), None, Some(1), Some(2)]);
    // Each kept observation is the same sighting, at the same pixel.
    assert_eq!(next.observations[1].site(), track.observations[2].site());
    assert_eq!(next.observations[2].site(), track.observations[3].site());
    // The reference follows its observation, and its template is still its own.
    let payload = next.cluster().expect("a cluster");
    assert_eq!(payload.reference, 1);
    assert!(payload.template.is_some());
}

#[test]
fn a_track_that_observes_no_image_at_or_past_the_deleted_one_is_unchanged() {
    let track = cluster(&[0, 1], 0);
    assert!(track.delete_image(2).is_none());
}

#[test]
fn a_dropped_reference_is_reseated_and_its_template_dropped() {
    let track = cluster(&[1, 3, 4], 1);
    let (next, _) = track.delete_image(3).expect("the track observes image 3");
    let payload = next.cluster().expect("a cluster");
    assert_eq!(payload.reference, 0);
    assert!(payload.template.is_none());
}

#[test]
fn the_bench_discards_a_track_left_with_no_observations_and_shares_the_rest() {
    let bench = Bench::new();
    let bench = put(&bench, "before", cluster(&[0, 1], 0));
    let bench = put(&bench, "across", cluster(&[1, 2, 4], 0));
    let bench = put(&bench, "only", cluster(&[2, 2], 0));
    let bench = put(&bench, "empty", EditableTrack::empty_cluster());

    let (next, report) = bench.delete_image(&demo(), 2);

    assert_eq!(
        next.labels().collect::<Vec<_>>(),
        vec!["before", "across", "empty"]
    );
    assert_eq!(report.discarded, vec!["only".to_string()]);
    assert_eq!(report.dropped, 3);
    assert!(report.changed());
    // The untouched tracks are the same values, and every item keeps its ID.
    for label in ["before", "empty"] {
        assert!(Arc::ptr_eq(
            bench.track(label).unwrap(),
            next.track(label).unwrap()
        ));
        assert_eq!(bench.id(label), next.id(label));
    }
    let across = bench.id("across").unwrap();
    assert_eq!(next.id("across"), Some(across));
    assert_eq!(images(next.track("across").unwrap()), vec![1, 3]);
    assert_eq!(
        report.observation_map(across),
        Some(&[Some(0), None, Some(1)][..])
    );
    assert_eq!(report.observation_map(bench.id("before").unwrap()), None);
}

#[test]
fn deleting_an_image_no_track_reaches_changes_nothing() {
    let bench = put(&Bench::new(), "before", cluster(&[0, 1], 0));
    let (next, report) = bench.delete_image(&demo(), 5);
    assert!(!report.changed());
    assert_eq!(report.dropped, 0);
    assert_eq!(next, bench);
}

// ── Dropping the out observations ───────────────────────────────────────
//
// The same reference bookkeeping as a delete, asked by verdict instead of by
// image, and with no image renumbered.

#[test]
fn dropping_the_out_observations_keeps_the_in_ones_and_their_images() {
    let mut track = cluster(&[0, 2, 3, 5], 2);
    track.observations[1].verdict = Verdict::Out;
    track.observations[3].verdict = Verdict::Out;
    track.observations[0].pinned = true;

    let (next, map) = track
        .drop_out_observations()
        .expect("two observations are out");

    assert_eq!(images(&next), vec![0, 3]);
    assert_eq!(map, vec![Some(0), None, Some(1), None]);
    assert!(next.observations.iter().all(|o| o.verdict == Verdict::In));
    // A kept row keeps its pin: unpinning is a step of its own.
    assert!(next.observations[0].pinned);
    let payload = next.cluster().expect("a cluster");
    assert_eq!(payload.reference, 1);
    assert!(payload.template.is_some());
}

#[test]
fn a_track_with_no_out_observation_has_nothing_to_drop() {
    assert!(cluster(&[0, 1, 2], 0).drop_out_observations().is_none());
}

#[test]
fn an_out_reference_is_reseated_and_its_template_dropped() {
    let mut track = cluster(&[1, 3, 4], 1);
    track.observations[1].verdict = Verdict::Out;
    let (next, _) = track.drop_out_observations().expect("one is out");
    let payload = next.cluster().expect("a cluster");
    assert_eq!(payload.reference, 0);
    assert!(payload.template.is_none());
}

// ── Putting the images in another order ─────────────────────────────────
//
// What `sort_images_by_name` does to the image set, read by the bench: every
// observation follows its photograph, and nothing else moves.

#[test]
fn renumbering_the_images_moves_each_observation_with_its_image_in_place() {
    let track = cluster(&[0, 2, 3, 5], 2);
    // Image `i` becomes image `new[i]`.
    let new = [5, 4, 3, 2, 1, 0];
    let next = track
        .renumber_images(&new)
        .expect("the track's images move");
    assert_eq!(images(&next), vec![5, 3, 2, 0]);
    // Each observation keeps its place and its pixel, so the reference, an
    // index into the list, still names the same sighting with its template.
    for (before, after) in track.observations.iter().zip(&next.observations) {
        assert_eq!(before.site(), after.site());
    }
    let payload = next.cluster().expect("a cluster");
    assert_eq!(payload.reference, 2);
    assert!(payload.template.is_some());
    // A reorder that leaves the track's images where they are changes nothing.
    assert!(track.renumber_images(&[0, 4, 2, 3, 1, 5]).is_none());
}

#[test]
fn renumbering_the_images_carries_a_track_s_surface_bits_in_image_order() {
    let mut track = cluster(&[0, 1, 2], 0);
    let frame = crate::reconstruction::StoredPatchFrame {
        position: [0.0, 0.0, 1.0],
        w: 1.0,
        u: [0.1, 0.0, 0.0],
        v: [0.0, 0.1, 0.0],
    };
    let surface = super::super::patch_surface::TrackPatchSurface::measured(
        frame,
        2,
        vec![0; 4],
        vec![(0, vec![0b0001]), (1, vec![0b0011]), (2, vec![0b0111])],
    );
    track.stage = Stage::Track(TrackPayload {
        patch_surface: Some(Box::new(surface)),
        ..TrackPayload::default()
    });
    let next = track.renumber_images(&[2, 0, 1]).expect("the images move");
    let bits = &next
        .track()
        .and_then(|p| p.patch_surface.as_deref())
        .expect("a surface")
        .visibility_y_x_bits;
    assert_eq!(
        bits,
        &vec![(0, vec![0b0011]), (1, vec![0b0111]), (2, vec![0b0001])]
    );
    assert_eq!(images(&next), vec![2, 0, 1]);
}

#[test]
fn renumbering_the_images_shares_the_items_it_does_not_reach() {
    let bench = put(&Bench::new(), "low", cluster(&[0, 1], 0));
    let bench = put(&bench, "high", cluster(&[2, 3], 1));
    let (next, changed) = bench.renumber_images(&[0, 1, 3, 2]);
    assert!(changed);
    assert!(Arc::ptr_eq(
        bench.track("low").unwrap(),
        next.track("low").unwrap()
    ));
    assert_eq!(images(next.track("high").unwrap()), vec![3, 2]);
    assert_eq!(next.id("high"), bench.id("high"));

    let (same, changed) = bench.renumber_images(&[0, 1, 2, 3]);
    assert!(!changed);
    assert_eq!(same, bench);
}
