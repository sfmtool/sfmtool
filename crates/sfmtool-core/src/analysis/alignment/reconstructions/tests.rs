// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Alignment round-trip tests.
//!
//! The fixture is the one the spec asks for: reconstruction B is reconstruction
//! A put through a **known** similarity, so a correct fit is the one that maps
//! B's coordinates back onto A's — and the assertion can be stated on points
//! rather than on the transform's components, which sidesteps the quaternion
//! sign ambiguity entirely.

use nalgebra::{Point3, Vector3};

use crate::reconstruction::ObservationSource;
use crate::{RotQuaternion, Se3Transform, SfmrReconstruction};

use super::*;

/// A similarity with all three parts non-trivial: a rotation about a slanted
/// axis, a translation, and a scale change. Anything that only happened to work
/// for one of the three fails here.
fn known_similarity() -> Se3Transform {
    Se3Transform::new(
        RotQuaternion::from_axis_angle(Vector3::new(0.3, -0.7, 0.6), 0.9).unwrap(),
        Vector3::new(4.0, -2.5, 1.25),
        2.0,
    )
}

/// `recon` put through `t`: points, patch frames and camera poses — the same
/// reconstruction seen from a different frame.
fn transformed(recon: &SfmrReconstruction, t: &Se3Transform) -> SfmrReconstruction {
    recon.apply_se3_transform(t)
}

/// Rename every image so the two reconstructions share nothing.
fn renamed(recon: &SfmrReconstruction, prefix: &str) -> SfmrReconstruction {
    let mut out = recon.clone();
    for (i, image) in out.image_set.images.iter_mut().enumerate() {
        image.name = format!("{prefix}_{i:03}.jpg");
    }
    out
}

/// Make `recon` an `embedded_patches` reconstruction: its inline keypoints
/// (a demo's are its points' projections) stay, its feature indexes go.
fn embedded(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let mut out = recon.clone();
    assert!(out.point_set.keypoints_xy.is_some());
    out.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; out.image_set.images.len()],
    };
    out
}

/// `recon` with its embedded image file hashes set to `first`, `first + 1`, …
/// in image order: one distinct photograph per image.
fn with_file_hashes(recon: &SfmrReconstruction, first: u8) -> SfmrReconstruction {
    let mut out = recon.clone();
    if let ObservationSource::EmbeddedPatches {
        image_file_hashes, ..
    } = &mut out.point_set.observations
    {
        for (i, hash) in image_file_hashes.iter_mut().enumerate() {
            *hash = [first.wrapping_add(i as u8); 16];
        }
    } else {
        panic!("give the file hashes to an embedded_patches reconstruction");
    }
    out
}

/// [`align_reconstructions`] with no progress reporting.
fn align(
    source: &SfmrReconstruction,
    target: &SfmrReconstruction,
    options: AlignOptions,
) -> Result<AlignFit, String> {
    align_reconstructions(source, target, options, &crate::progress::Progress::none())
}

fn options(source: AlignSource, estimate_scale: bool) -> AlignOptions {
    AlignOptions {
        source,
        estimate_scale,
    }
}

/// How many finite points of `recon` are seen in two or more images: the
/// tracks that cross-triangulate when every image is shared.
fn finite_tracks(recon: &SfmrReconstruction) -> usize {
    (0..recon.point_set.points.len())
        .filter(|&p| {
            let mut images: Vec<u32> = recon
                .point_set
                .observations_for_point(p)
                .unwrap()
                .iter()
                .map(|o| o.image_index)
                .collect();
            images.dedup();
            !recon.point_set.points[p].is_at_infinity() && images.len() >= 2
        })
        .count()
}

/// The largest distance between where `fit` and `truth` put `recon`'s camera
/// centres.
fn worst_camera_landing(
    recon: &SfmrReconstruction,
    fit: &Se3Transform,
    truth: &Se3Transform,
) -> f64 {
    recon
        .image_set
        .images
        .iter()
        .map(|image| {
            let c = image.camera_center();
            (fit.apply_to_point(&c) - truth.apply_to_point(&c)).norm()
        })
        .fold(0.0, f64::max)
}

/// Largest distance between `transform(source point)` and the target point it
/// should have landed on.
fn worst_point_error(
    source: &SfmrReconstruction,
    target: &SfmrReconstruction,
    transform: &Se3Transform,
) -> f64 {
    source
        .point_set
        .points
        .iter()
        .zip(target.point_set.points.iter())
        .map(|(s, t)| (transform.apply_to_point(&s.position) - t.position).norm())
        .fold(0.0, f64::max)
}

// ── Round trip ──────────────────────────────────────────────────────────

#[test]
fn aligning_by_cameras_recovers_a_known_similarity() {
    let a = SfmrReconstruction::demo(64);
    let t = known_similarity();
    let b = transformed(&a, &t);

    let fit = align(&b, &a, options(AlignSource::Cameras, true)).expect("a fit");

    // The fit maps B back onto A, so it is `t` inverted — asserted where it
    // matters, on where B's points land.
    assert!(
        worst_point_error(&b, &a, &fit.transform) < 1e-9,
        "worst point error {} after a camera-mode round trip",
        worst_point_error(&b, &a, &fit.transform),
    );
    assert!(
        (fit.transform.scale - 0.5).abs() < 1e-9,
        "scale {} should invert the fixture's 2.0",
        fit.transform.scale,
    );
    assert_eq!(fit.correspondences, a.image_set.images.len());
    assert!(fit.rms < 1e-9, "RMS {} over an exact fixture", fit.rms);
}

/// A camera fit is a fit of *centres*, so the cameras it lands have to end up
/// facing the way the target's do — the geometry a viewer draws as an image
/// plane in front of each camera rather than behind it.
#[test]
fn aligning_by_cameras_lands_the_cameras_facing_the_same_way() {
    let a = SfmrReconstruction::demo(64);
    let b = transformed(&a, &known_similarity());

    let fit = align(&b, &a, options(AlignSource::Cameras, true)).expect("a fit");

    let rotation = fit.transform.rotation.to_rotation_matrix();
    for (source, target) in b.image_set.images.iter().zip(a.image_set.images.iter()) {
        // Viewing direction: the camera-to-world rotation's third axis, put
        // through the fit's rotation (a direction ignores translation, and the
        // positive scale leaves it pointing where it did).
        let forward = |image: &crate::SfmrImage| {
            image
                .quaternion_wxyz
                .inverse()
                .transform_vector(&Vector3::new(0.0, 0.0, 1.0))
        };
        let landed = rotation * forward(source);
        assert!(
            landed.dot(&forward(target)) > 0.999,
            "camera {} lands facing {landed:?}, not the target's {:?}",
            source.name,
            forward(target),
        );
    }
}

#[test]
fn aligning_by_points_recovers_a_known_similarity() {
    let a = SfmrReconstruction::demo(64);
    let t = known_similarity();
    let b = transformed(&a, &t);

    let fit = align(&b, &a, options(AlignSource::Points, true)).expect("a fit");

    assert!(
        worst_point_error(&b, &a, &fit.transform) < 1e-9,
        "worst point error {} after a point-mode round trip",
        worst_point_error(&b, &a, &fit.transform),
    );
    // Every track of each side is triangulated through the other's cameras,
    // and on an exact fixture every one is an inlier, off only by what the
    // demo's `f32` keypoints state.
    let tracks = finite_tracks(&a);
    assert_eq!(fit.correspondences, 2 * tracks);
    assert_eq!(fit.inliers, fit.correspondences);
    assert!(fit.rms < 1e-4, "RMS {}", fit.rms);
    let report = fit.points.expect("a point fit reports its correspondences");
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    assert_eq!(report.targets[0].source_tracks.kept, tracks);
    assert_eq!(report.targets[0].target_tracks.kept, tracks);
}

/// A cancel made as the first phase opens stops a fit by points over two
/// targets in the first target's cross-triangulation: it returns the
/// cancelled reason and opens no phase of the second target. The sink
/// cancels on the thread that reports the phase, so the cancel reaches the
/// fit however fast the fit is.
#[test]
fn a_cancel_as_the_first_phase_opens_stops_a_fit_by_points() {
    use crate::progress::{Event, Progress};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let a = SfmrReconstruction::demo(64);
    let b = transformed(&a, &known_similarity());
    let pairs: Vec<(u32, u32)> = (0..a.image_set.images.len() as u32)
        .map(|i| (i, i))
        .collect();
    let flag = AtomicBool::new(false);
    let entered = AtomicUsize::new(0);
    let sink = |event: Event<'_>| {
        if let Event::Enter { .. } = event {
            entered.fetch_add(1, Ordering::Relaxed);
            flag.store(true, Ordering::Relaxed);
        }
    };
    let progress = Progress::to(&sink).cancelled_by(&flag);

    let err =
        align_by_points(&b, &[(&a, &pairs), (&a, &pairs)], true, &progress).expect_err("cancelled");

    assert_eq!(err, "the alignment was cancelled");
    assert_eq!(entered.load(Ordering::Relaxed), 1);
}

#[test]
fn an_embedded_patches_pair_aligns_by_points() {
    let a = embedded(&SfmrReconstruction::demo(64));
    let b = transformed(&a, &known_similarity());

    let fit = align(&b, &a, options(AlignSource::Points, true)).expect("a fit");

    assert_eq!(fit.correspondences, 2 * finite_tracks(&a));
    assert!(worst_point_error(&b, &a, &fit.transform) < 1e-9);
}

#[test]
fn a_sift_files_side_without_keypoints_says_what_is_missing() {
    // Feature indexes but no inline keypoints, and the `.sift` files do not
    // exist, so there is no pixel to make a ray from.
    let a = SfmrReconstruction::demo_without_keypoints(64);
    let b = embedded(&transformed(
        &SfmrReconstruction::demo(64),
        &known_similarity(),
    ));

    let err = align(&b, &a, options(AlignSource::Points, true)).expect_err("no .sift");
    assert!(
        err.contains("target reconstruction has no inline keypoints") && err.contains(".sift"),
        "{err}"
    );

    // The camera mode is unaffected: it never looks at observations.
    assert!(align(&b, &a, options(AlignSource::Cameras, true)).is_ok());
}

/// The ground truth checked in beside the Seoul bull photographs, version
/// `version`: an `embedded_patches` file with patch frames.
fn seoul_bull(version: u32) -> SfmrReconstruction {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v{version:02}.sfmr"
    ));
    SfmrReconstruction::load(&path, &crate::progress::Progress::none()).expect("it loads")
}

#[test]
fn the_seoul_bull_ground_truth_aligns_by_points_to_a_moved_copy_of_itself() {
    let a = seoul_bull(1);
    assert!(a.feature_indexes().is_none());
    let b = transformed(&a, &known_similarity());

    let fit = align(&b, &a, options(AlignSource::Points, true)).expect("a fit");

    // The tracks of a real reconstruction miss their rays by up to a pixel or
    // so, and a few by more than the residual gate.
    let report = fit.points.as_ref().expect("a point fit");
    let target = &report.targets[0];
    let kept = target.source_tracks.kept + target.target_tracks.kept;
    assert_eq!(fit.correspondences, kept);
    assert!(10 * kept >= 9 * 2 * finite_tracks(&a), "{target:?}");
    assert!(
        (fit.transform.scale - 0.5).abs() < 1e-9,
        "scale {}",
        fit.transform.scale
    );
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    // A stored point differs from its track triangulated again by the
    // midpoint by a fraction of its σ, the only residual an exact copy has.
    assert!(fit.rms < 2e-3, "weighted RMS {}", fit.rms);
    assert!(
        report.normalised_rms < 0.5,
        "normalised RMS {}",
        report.normalised_rms
    );
}

/// The two versions of the bull's ground truth differ by more than rounding,
/// so the fits of each onto the other are not trivially inverse.
#[test]
fn the_fit_of_b_onto_a_is_the_inverse_of_the_fit_of_a_onto_b() {
    let a = seoul_bull(1);
    let b = transformed(&seoul_bull(2), &known_similarity());

    let ab = align(&a, &b, options(AlignSource::Points, true)).expect("a fit");
    let ba = align(&b, &a, options(AlignSource::Points, true)).expect("a fit");

    assert!(ab.rms > 1e-4, "the two versions agree too closely to test");
    let identity = Se3Transform::identity();
    let round_trip = ab.transform.compose(&ba.transform);
    let worst = worst_camera_landing(&a, &round_trip, &identity);
    assert!(worst < 1e-9, "A→B then B→A moves a camera by {worst}");
    assert_eq!(ab.correspondences, ba.correspondences);
    assert_eq!(ab.inliers, ba.inliers);
}

#[test]
fn two_reconstructions_sharing_one_image_align_on_its_patch_squares() {
    let bull = seoul_bull(1);
    let first: Vec<u32> = (0..=8).collect();
    let last: Vec<u32> = (8..=16).collect();
    let a = bull
        .subset_by_image_indices(&first, true)
        .expect("a subset");
    let t = known_similarity();
    let b = transformed(
        &bull.subset_by_image_indices(&last, true).expect("a subset"),
        &t,
    );

    let fit = align(&b, &a, options(AlignSource::Points, true)).expect("a fit");

    assert_eq!(fit.images.pairs.len(), 1);
    let report = fit.points.as_ref().expect("a point fit");
    let target = &report.targets[0];
    // No track is seen in two shared images: every correspondence is a
    // track seen in the one shared image, placed on the other's squares.
    assert_eq!(target.source_tracks.kept + target.target_tracks.kept, 0);
    assert!(target.source_tracks.one_image_resolved >= 10, "{target:?}");
    assert!(target.target_tracks.one_image_resolved >= 10, "{target:?}");
    let truth = t.inverse().expect("a similarity has an inverse");
    let worst = worst_camera_landing(&b, &fit.transform, &truth);
    assert!(worst < 1e-6, "a camera lands {worst} from where it should");
}

#[test]
fn one_shared_image_without_patch_frames_has_no_correspondence_and_says_why() {
    let bull = seoul_bull(1);
    let first: Vec<u32> = (0..=8).collect();
    let last: Vec<u32> = (8..=16).collect();
    let strip = |mut r: SfmrReconstruction| {
        r.point_set.patch_u_halfvec_xyz = None;
        r.point_set.patch_v_halfvec_xyz = None;
        r
    };
    let a = strip(
        bull.subset_by_image_indices(&first, true)
            .expect("a subset"),
    );
    let b = strip(transformed(
        &bull.subset_by_image_indices(&last, true).expect("a subset"),
        &known_similarity(),
    ));

    let err = align(&b, &a, options(AlignSource::Points, true)).expect_err("no frames");
    assert!(
        err.contains("no point correspondences") && err.contains("patch frames"),
        "{err}"
    );
}

/// `recon` with a broken part, as a solve can have: the cameras of images
/// `0..part` and the points only they see moved together by a rotation of
/// 10° about the scene's centre, and the points seen both by them and by the
/// other images dropped, so that each part is consistent in itself and
/// nothing joins them.
fn with_a_broken_part(recon: &SfmrReconstruction, part: u32) -> SfmrReconstruction {
    let centre = recon
        .point_set
        .points
        .iter()
        .filter(|p| !p.is_at_infinity())
        .fold(Vector3::zeros(), |acc, p| acc + p.position.coords)
        / recon.point_set.points.len() as f64;
    let turn =
        RotQuaternion::from_axis_angle(Vector3::new(0.1, 1.0, 0.2), 10f64.to_radians()).unwrap();
    let rotated_centre = turn.rotate_vector(&centre);
    let moved = Se3Transform::new(turn, centre - rotated_centre, 1.0);

    let mut out = recon.clone();
    for image in out.image_set.images.iter_mut().take(part as usize) {
        let (rotation, translation) = moved.apply_to_camera_pose(
            &RotQuaternion::from_nalgebra(image.quaternion_wxyz),
            &image.translation_xyz,
        );
        image.quaternion_wxyz = *rotation.as_nalgebra();
        image.translation_xyz = translation;
    }
    let mut keep = vec![true; out.point_set.points.len()];
    for (p, keep) in keep.iter_mut().enumerate() {
        let images = out.point_set.observations_for_point(p).unwrap();
        let inside = images.iter().filter(|o| o.image_index < part).count();
        if inside == images.len() {
            let point = &mut out.point_set.points[p];
            point.position = moved.apply_to_point(&point.position);
        } else if inside > 0 {
            *keep = false;
        }
    }
    out.filter_points_by_mask(&keep)
}

#[test]
fn a_pair_with_a_broken_part_is_aligned_with_warnings() {
    let a = seoul_bull(1);
    let b = transformed(&with_a_broken_part(&a, 6), &known_similarity());

    let fit = align(&b, &a, options(AlignSource::Points, true)).expect("still a fit");

    // The broken part's points fit their own transform, not the rest's, and
    // are a fifth of the correspondences. Its tracks are short, so few of the
    // other reconstruction's tracks span the break, and the residual ratio
    // stays low; the next test holds each signal to its bar.
    let report = fit.points.expect("a point fit");
    assert!(
        matches!(report.warnings[..], [AlignWarning::InlierShare { share }] if share < 0.85),
        "{report:#?}"
    );
    // The same reconstruction without the break aligns with no warning
    // (`the_seoul_bull_ground_truth_aligns_by_points_to_a_moved_copy_of_itself`).
}

/// A target's report with the given signals.
fn signals(residual_ratio: Option<f64>, triangulated_share: Option<f64>) -> TargetCorrespondences {
    TargetCorrespondences {
        correspondences: 100,
        pairs_used: 10,
        pairs_of_different_size: 0,
        source_tracks: Default::default(),
        target_tracks: Default::default(),
        residual_ratio,
        triangulated_share,
    }
}

#[test]
fn each_signal_warns_past_its_bar_on_the_worst_target() {
    let healthy = signals(Some(1.9), Some(0.96));
    assert!(warnings(std::slice::from_ref(&healthy), 0.97).is_empty());

    let broken_rays = signals(Some(21.0), Some(0.97));
    assert_eq!(
        warnings(&[healthy.clone(), broken_rays], 0.97),
        vec![AlignWarning::ResidualRatio { ratio: 21.0 }]
    );
    let few_in_front = signals(Some(1.2), Some(0.76));
    assert_eq!(
        warnings(&[few_in_front, healthy.clone()], 0.97),
        vec![AlignWarning::TriangulatedShare { share: 0.76 }]
    );
    assert_eq!(
        warnings(&[healthy], 0.73),
        vec![AlignWarning::InlierShare { share: 0.73 }]
    );
    // A target with no track seen in two shared images has neither of the
    // first two signals.
    assert!(warnings(&[signals(None, None)], 1.0).is_empty());
}

#[test]
fn a_rigid_fit_leaves_the_scale_at_one() {
    let a = SfmrReconstruction::demo(64);
    // Rotation and translation only, so a rigid fit can still recover it
    // exactly — the point is that the *scale* is not fitted.
    let t = Se3Transform::new(
        RotQuaternion::from_axis_angle(Vector3::new(0.0, 0.0, 1.0), 0.4).unwrap(),
        Vector3::new(1.0, 2.0, -3.0),
        1.0,
    );
    let b = transformed(&a, &t);

    let fit = align(&b, &a, options(AlignSource::Cameras, false)).expect("a fit");

    assert_eq!(fit.transform.scale, 1.0);
    assert!(worst_point_error(&b, &a, &fit.transform) < 1e-9);
}

#[test]
fn a_rigid_fit_of_a_scaled_pair_does_not_absorb_the_scale() {
    let a = SfmrReconstruction::demo(64);
    let b = transformed(&a, &known_similarity());

    let fit = align(&b, &a, options(AlignSource::Cameras, false)).expect("a fit");

    // Refusing to fit scale is the whole point of the Rigid option: the result
    // is deliberately a poor fit of a scaled pair rather than a silent
    // similarity.
    assert_eq!(fit.transform.scale, 1.0);
    assert!(
        fit.rms > 1e-3,
        "a rigid fit of a 2x-scaled pair should not be tight (RMS {})",
        fit.rms,
    );
}

#[test]
fn the_infinity_points_are_left_out_of_a_point_fit() {
    let mut a = SfmrReconstruction::demo(64);
    // A bearing, not a location: kept in the cloud, dropped from the fit.
    a.point_set.points[0].w = 0.0;
    a.point_set.points[0].position = Point3::new(0.0, 0.0, 1.0);
    let b = transformed(&a, &known_similarity());

    let fit = align(&b, &a, options(AlignSource::Points, true)).expect("a fit");

    assert_eq!(
        fit.correspondences,
        2 * finite_tracks(&a),
        "the point at infinity was fed to the fit"
    );
    assert!(finite_tracks(&a) < finite_tracks(&SfmrReconstruction::demo(64)));
}

// ── Failures leave everything alone ─────────────────────────────────────

#[test]
fn two_reconstructions_with_no_shared_images_cannot_be_aligned() {
    let a = SfmrReconstruction::demo(64);
    let b = renamed(&transformed(&a, &known_similarity()), "other");

    for source in [AlignSource::Cameras, AlignSource::Points] {
        let err = align(&b, &a, options(source, true)).expect_err("no correspondences");
        assert!(
            err.contains("share no images"),
            "unhelpful reason for {source:?}: {err}"
        );
    }
}

#[test]
fn too_few_shared_cameras_is_reported_rather_than_fitted() {
    let mut a = SfmrReconstruction::demo(64);
    let b = transformed(&a, &known_similarity());
    // Leave two images sharing a name — one short of what pins a rotation down.
    for (i, image) in a.image_set.images.iter_mut().enumerate().skip(2) {
        image.name = format!("only_in_a_{i:03}.jpg");
    }

    let err = align(&b, &a, options(AlignSource::Cameras, true)).expect_err("too few");
    assert!(err.contains("only 2 shared image(s)"), "{err}");
}

#[test]
fn a_pair_sharing_images_whose_tracks_meet_nowhere_is_reported() {
    let a = SfmrReconstruction::demo(64);
    let mut b = transformed(&a, &known_similarity());
    // Every camera of B behind where it was, facing away: B's rays meet A's
    // tracks behind A's cameras, and A's rays B's behind B's.
    for image in b.image_set.images.iter_mut() {
        let flip =
            RotQuaternion::from_axis_angle(Vector3::new(0.0, 1.0, 0.0), std::f64::consts::PI)
                .unwrap();
        let centre = image.camera_center();
        image.quaternion_wxyz = flip.as_nalgebra() * image.quaternion_wxyz;
        image.translation_xyz = -(image.quaternion_wxyz * centre.coords);
    }

    let err = align(&b, &a, options(AlignSource::Points, true)).expect_err("no tracks");
    assert!(err.contains("no point correspondences"), "{err}");
}

// ── Shared images ───────────────────────────────────────────────────────

#[test]
fn a_repeated_image_name_pairs_once_on_either_side() {
    let a = SfmrReconstruction::demo(64);
    let mut b = a.clone();
    b.image_set.images[1].name = b.image_set.images[0].name.clone();

    // First occurrence wins on both sides, so the duplicate contributes one
    // pair, not two — and never a pair with the *second* index.
    let pairs = align(&b, &a, options(AlignSource::Cameras, true))
        .expect("a fit")
        .images
        .pairs;
    assert_eq!(pairs.iter().filter(|&&(s, _)| s == 0).count(), 1);
    assert!(!pairs.iter().any(|&(s, _)| s == 1));
    assert_eq!(pairs.len(), a.image_set.images.len() - 1);
}

#[test]
fn renamed_images_of_the_same_files_are_paired_by_their_hashes() {
    let a = with_file_hashes(&embedded(&SfmrReconstruction::demo(64)), 1);
    let b = renamed(&transformed(&a, &known_similarity()), "moved");
    let n = a.image_set.images.len();

    for source in [AlignSource::Cameras, AlignSource::Points] {
        let fit = align(&b, &a, options(source, true)).expect("a fit");
        assert_eq!(fit.images.by_file_hash, n, "{source:?}");
        assert_eq!(fit.images.by_name, 0, "{source:?}");
        let pairs: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, i)).collect();
        assert_eq!(fit.images.pairs, pairs, "{source:?}");
        assert!(
            worst_point_error(&b, &a, &fit.transform) < 1e-6,
            "{source:?} did not recover the similarity"
        );
    }
}

#[test]
fn same_named_images_of_different_files_pair_by_name() {
    // Every file differs, as for the same photographs at another resolution,
    // and every name matches: the images pair by name and the fit goes ahead.
    let a = with_file_hashes(&embedded(&SfmrReconstruction::demo(64)), 1);
    let b = with_file_hashes(&transformed(&a, &known_similarity()), 101);
    let n = a.image_set.images.len();
    let pairs: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, i)).collect();

    for source in [AlignSource::Cameras, AlignSource::Points] {
        let fit = align(&b, &a, options(source, true)).expect("a fit");
        assert_eq!(fit.images.by_file_hash, 0, "{source:?}");
        assert_eq!(fit.images.by_name, n, "{source:?}");
        assert_eq!(fit.images.pairs, pairs, "{source:?}");
        assert_eq!(fit.images.by_name_different_files, pairs, "{source:?}");
        assert!(
            worst_point_error(&b, &a, &fit.transform) < 1e-6,
            "{source:?} did not recover the similarity"
        );
    }
}

// ── What a point fit reports of its residuals ───────────────────────────

#[test]
fn the_residuals_are_summarised_weighted_and_normalised() {
    use crate::analysis::alignment::WeightedCorrespondence;
    // Under the identity: a near place 0.01 off with σ 0.01 a side, a far one
    // 3.0 off with σ 1.0 a side, and an outlier left out.
    let place = |x: f64, off: f64, sigma: f64| WeightedCorrespondence {
        source: Point3::new(x, 0.0, 0.0),
        target: Point3::new(x, off, 0.0),
        source_sigma: sigma,
        target_sigma: sigma,
    };
    let c = [
        place(1.0, 0.01, 0.01),
        place(50.0, 3.0, 1.0),
        place(2.0, 40.0, 0.01),
    ];
    let (weighted, normalised) =
        residual_summary(&c, &[true, true, false], &Se3Transform::identity());

    // Weights 1 / (2σ²): 5000 and 0.5.
    let expected_weighted = ((5000.0 * 1e-4 + 0.5 * 9.0) / 5000.5f64).sqrt();
    assert!((weighted - expected_weighted).abs() < 1e-12, "{weighted}");
    assert!(
        weighted < 0.04,
        "the far place sets the weighted RMS: {weighted}"
    );
    // Each residual over sqrt(2)σ: 0.7071 and 2.1213.
    let expected_normalised = ((0.5 + 4.5) / 2.0f64).sqrt();
    assert!(
        (normalised - expected_normalised).abs() < 1e-12,
        "{normalised}"
    );
}

/// The bull's two ground truths agree on the sculpture to about a centimetre
/// and on the far background by about a metre. The point fit's RMS reads the
/// former.
#[test]
fn the_rms_of_a_point_fit_reads_the_structure_that_sets_it() {
    let a = seoul_bull(1);
    let b = seoul_bull(2);

    let fit = align(&b, &a, options(AlignSource::Points, true)).expect("a fit");

    assert!(fit.rms < 0.05, "weighted RMS {}", fit.rms);
    let normalised = fit.points.expect("a point fit").normalised_rms;
    assert!(
        normalised > 0.0 && normalised < 3.0,
        "normalised RMS {normalised}"
    );
}
