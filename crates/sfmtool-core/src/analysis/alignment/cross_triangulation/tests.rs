// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Cross-triangulation on the demo reconstruction and synthetic rays.

use nalgebra::{Point3, Vector3};

use super::*;
use crate::{RotQuaternion, Se3Transform};

fn moved(recon: &SfmrReconstruction) -> SfmrReconstruction {
    recon.apply_se3_transform(&Se3Transform::new(
        RotQuaternion::from_axis_angle(Vector3::new(0.3, -0.7, 0.6), 0.9).unwrap(),
        Vector3::new(4.0, -2.5, 1.25),
        2.0,
    ))
}

fn every_image(recon: &SfmrReconstruction) -> Vec<(u32, u32)> {
    (0..recon.image_set.images.len() as u32)
        .map(|i| (i, i))
        .collect()
}

fn build(
    a: &SfmrReconstruction,
    b: &SfmrReconstruction,
    pairs: &[(u32, u32)],
) -> CrossTriangulation {
    cross_triangulate(a, b, pairs, &Progress::none()).expect("correspondences")
}

#[test]
fn each_correspondence_pairs_a_point_with_its_own_place_in_the_other_frame() {
    let a = SfmrReconstruction::demo(64);
    let b = moved(&a);

    let c = build(&a, &b, &every_image(&a));

    assert!(!c.correspondences.is_empty());
    for x in &c.correspondences {
        let p = x.point as usize;
        // Whichever side the track is from, the two places are the same
        // point of the demo in the two frames, to within what the demo's
        // `f32` keypoints state.
        let (source_point, target_point) = (
            a.point_set.points[p].position,
            b.point_set.points[p].position,
        );
        assert!((x.places.source - source_point).norm() < 1e-4, "{x:?}");
        assert!((x.places.target - target_point).norm() < 2e-4, "{x:?}");
        // The target is twice the size of the source, and so is the
        // uncertainty of the same place in it.
        let ratio = x.places.target_sigma / x.places.source_sigma;
        assert!((ratio - 2.0).abs() < 1e-3, "σ ratio {ratio}");
    }
    for side in [&c.source_tracks, &c.target_tracks] {
        assert!(side.tracks > 0);
        assert_eq!(side.triangulated, side.tracks);
        assert_eq!(side.kept, side.tracks);
        assert_eq!(side.one_image_tracks, 0);
    }
    assert_eq!(c.triangulated_share(), Some(1.0));
    let ratio = c.residual_ratio().expect("a ratio");
    assert!(
        (0.5..2.0).contains(&ratio),
        "ratio {ratio} on an exact copy"
    );
}

#[test]
fn the_correspondences_are_the_same_set_whichever_side_is_the_source() {
    let a = SfmrReconstruction::demo(64);
    let b = moved(&a);

    let ab = build(&a, &b, &every_image(&a));
    let ba = build(&b, &a, &every_image(&a));

    let mut forward: Vec<WeightedCorrespondence> =
        ab.correspondences.iter().map(|c| c.places).collect();
    let mut backward: Vec<WeightedCorrespondence> = ba
        .correspondences
        .iter()
        .map(|c| c.places.swapped())
        .collect();
    let key = |c: &WeightedCorrespondence| {
        (
            c.source.x.to_bits(),
            c.source.y.to_bits(),
            c.target.x.to_bits(),
        )
    };
    forward.sort_by_key(key);
    backward.sort_by_key(key);
    assert_eq!(forward, backward);
}

#[test]
fn a_pair_of_images_of_different_sizes_is_skipped() {
    let a = SfmrReconstruction::demo(64);
    let mut b = moved(&a);
    b.image_set.cameras[0].width *= 2;

    let c = build(&a, &b, &every_image(&a));

    assert_eq!(c.pairs_used, 0);
    assert_eq!(c.pairs_of_different_size, a.image_set.images.len());
    assert!(c.correspondences.is_empty());
}

#[test]
fn a_pair_naming_an_image_past_the_end_is_refused() {
    let a = SfmrReconstruction::demo(64);
    let err = cross_triangulate(&a, &a, &[(0, 0), (3, 99)], &Progress::none()).unwrap_err();
    assert_eq!(
        err,
        CrossTriangulationError::PairOutOfRange {
            pair: (3, 99),
            source_images: 8,
            target_images: 8,
        }
    );
    assert!(err.to_string().contains("past the end"), "{err}");
}

#[test]
fn a_cancelled_progress_stops_it() {
    use std::sync::atomic::AtomicBool;
    let a = SfmrReconstruction::demo(64);
    let flag = AtomicBool::new(true);
    let progress = Progress::none().cancelled_by(&flag);
    let err = cross_triangulate(&a, &a, &every_image(&a), &progress).unwrap_err();
    assert_eq!(err, CrossTriangulationError::Cancelled);
}

/// A cancel made as each phase opens stops the run in that phase: it returns
/// `Cancelled` and opens no later phase. The sink cancels on the thread that
/// reports the phase, before the phase's work runs, so the cancel reaches the
/// run however fast the run is.
#[test]
fn a_cancel_as_each_phase_opens_stops_it_in_that_phase() {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    let a = SfmrReconstruction::demo(64);
    let b = moved(&a);
    let phases = [
        "Triangulating each reconstruction's own tracks",
        "Cross-triangulating the tracks",
        "Placing tracks seen in one shared image",
    ];
    for at in phases {
        let flag = AtomicBool::new(false);
        let entered = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Enter { phase, .. } = event {
                entered.lock().unwrap().push(phase.to_string());
                if phase == at {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        };
        let progress = Progress::to(&sink).cancelled_by(&flag);
        let err = cross_triangulate(&a, &b, &every_image(&a), &progress).unwrap_err();
        assert_eq!(err, CrossTriangulationError::Cancelled, "cancelled at {at}");
        assert_eq!(
            entered.into_inner().unwrap().last().map(String::as_str),
            Some(at),
            "cancelled at {at}"
        );
    }
}

#[test]
fn a_track_seen_in_one_shared_image_is_counted_and_left_out_without_patch_frames() {
    let a = SfmrReconstruction::demo(64);
    let b = moved(&a);

    let c = build(&a, &b, &[(0, 0)]);

    assert_eq!(c.source_tracks.tracks, 0);
    assert!(c.source_tracks.one_image_tracks > 0);
    assert_eq!(c.source_tracks.one_image_resolved, 0);
    assert!(c.source_tracks.one_image_without_patch_frames);
    assert!(c.correspondences.is_empty());
}

/// A keypoint just past the square of the other reconstruction's patch places
/// no track, though the endpoint rule's default answers for that pixel; on the
/// square the same track is placed.
#[test]
fn a_keypoint_just_past_a_square_places_no_track() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr",
    );
    let bull = SfmrReconstruction::load(&path, &Progress::none()).expect("it loads");
    // The two halves of the images share image 8, `a`'s last and `b`'s first.
    let (first, last): (Vec<u32>, Vec<u32>) = ((0..=8).collect(), (8..=16).collect());
    let placed = |b: &SfmrReconstruction, a: &SfmrReconstruction| {
        build(b, a, &[(0, 8)]).source_tracks.one_image_resolved
    };
    // One point alone, one that is placed: seen in image 8 and three more.
    let (a, mut b) = (0..bull.point_set.points.len())
        .filter(|&p| {
            let seen = bull.point_set.observations_for_point(p).unwrap();
            let late = seen.iter().filter(|o| o.image_index >= 8).count();
            seen.iter().any(|o| o.image_index == 8) && late >= 4 && seen.len() >= late + 2
        })
        .find_map(|p| {
            let keep: Vec<bool> = (0..bull.point_set.points.len()).map(|q| q == p).collect();
            let alone = bull.filter_points_by_mask(&keep);
            let a = alone.subset_by_image_indices(&first, true).ok()?;
            let b = alone.subset_by_image_indices(&last, true).ok()?;
            (placed(&b, &a) == 1).then_some((a, b))
        })
        .expect("a point is placed at its own keypoint");

    let row = b.point_set.tracks.iter().position(|o| o.image_index == 0);
    let row = row.expect("the point is seen in the shared image");
    let onto = EditedReconstruction::new(Arc::new(a.clone()));
    let past = (0..1000).any(|_| {
        let keypoints = b.point_set.keypoints_xy.as_mut().unwrap();
        keypoints[[row, 0]] += 0.25;
        let pixel = [0, 1].map(|c| f64::from(keypoints[[row, c]]));
        let options = MeasurementEndpointOptions::default();
        resolve_measurement_endpoints(&onto, &[(8, pixel)], &options)[0]
            .as_ref()
            .is_ok_and(|found| found.chosen().is_extrapolated())
    });
    assert!(past, "no pixel along the row is extrapolated");
    assert_eq!(placed(&b, &a), 0);
}

/// The uncertainty of a point seen by two cameras a baseline `2` apart, at
/// distance `z` along their bisector, with a pixel angle `σθ`: its depth
/// direction is the least constrained, with information
/// `2 sin²α / (ρ² σθ²)`, `sin²α = 1 / (1 + z²)` and `ρ² = 1 + z²`, so its
/// 1-σ length is `(1 + z²) σθ / √2`.
#[test]
fn a_two_ray_track_has_the_depth_uncertainty_of_its_geometry() {
    let pixel_angle = 1e-3;
    for z in [2.0, 10.0, 50.0] {
        let point = Point3::new(0.0, 0.0, z);
        let rays: Vec<Ray> = [-1.0, 1.0]
            .iter()
            .map(|&x| {
                let centre = Point3::new(x, 0.0, 0.0);
                Ray {
                    direction: (point - centre).normalize(),
                    centre,
                    pixel_angle,
                }
            })
            .collect();

        let solved = solve(&rays);

        assert!((solved.point - point).norm() < 1e-9 * z);
        assert!(solved.in_front);
        assert!(solved.residual_px < 1e-6);
        let expected = (1.0 + z * z) * pixel_angle / 2f64.sqrt();
        assert!(
            (solved.sigma / expected - 1.0).abs() < 1e-9,
            "σ {} at z {z}, expected {expected}",
            solved.sigma
        );
    }
}
