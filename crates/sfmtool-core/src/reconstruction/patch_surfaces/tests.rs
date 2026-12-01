// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The conversion to patch surfaces and back: the rows it gives, the
//! resolution it picks, what it refuses, and a round trip.

use std::sync::Arc;

use ndarray::Array4;
use sfmtool_sfmr_format::{default_visibility_row, visibility_row_bytes, PatchSurfaceStatus};

use super::*;
use crate::progress::Progress;
use crate::reconstruction::data::test_support::with_test_patch_surface;
use crate::reconstruction::DroppedSurfaces;

fn pool() -> RegionPool {
    RegionPool::for_kernel_call()
}

/// The demo with patch frames and no patch surface: point 2 has no patch
/// (a zero `u`), point 4 is at infinity, and every other point has a finite
/// patch. Six points, two observations each.
fn framed() -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(6);
    with_test_patch_surface(&mut recon, 2);
    recon.point_set.patch_surface = None;
    let point = &mut recon.point_set.points[4];
    point.position = nalgebra::Point3::from(point.position.coords.normalize());
    point.w = 0.0;
    recon
}

/// Every point is unmeasured with the default rows at the default render
/// resolution: a point with a patch surface, finite or at infinity, every
/// code `0` and every bit `1`; the point with no patch, zero rows. The
/// input is unchanged, and the result saves to a file the verifier accepts.
#[test]
fn every_point_is_unmeasured_with_the_default_rows() {
    let recon = framed();
    let out = recon
        .to_patch_surfaces(&Progress::none())
        .expect("a framed reconstruction");
    assert!(recon.point_set.patch_surface().is_none());
    let surface = out.point_set.patch_surface().expect("a patch surface");
    let r = surface.resolution;
    assert_eq!(r, 24, "the render's default resolution without bitmaps");
    assert!(out.point_set.points[4].is_at_infinity());
    let bytes = visibility_row_bytes(r).unwrap();
    let full = default_visibility_row(&vec![0i8; r * r]);
    for p in 0..out.point_set.points.len() {
        assert_eq!(surface.status_of(p), Some(PatchSurfaceStatus::Unmeasured));
        assert!(surface
            .height_codes_y_x
            .index_axis(ndarray::Axis(0), p)
            .iter()
            .all(|&c| c == 0));
        let expected = if p == 2 { vec![0; bytes] } else { full.clone() };
        for k in out.point_set.observation_offsets[p]..out.point_set.observation_offsets[p + 1] {
            assert_eq!(
                surface.visibility_y_x_bits.row(k).to_vec(),
                expected,
                "point {p}"
            );
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("surfaces.sfmr");
    out.save(&path, &Progress::none()).expect("a valid value");
    let (valid, errors) = sfmtool_sfmr_format::verify_sfmr(&path).unwrap();
    assert!(valid, "{errors:?}");
    let read = sfmtool_sfmr_format::read_sfmr(&path).unwrap();
    assert_eq!(read.patch_surface.as_ref(), Some(surface));
}

/// With stored bitmaps the surface takes their resolution; bitmaps rendered
/// for display, which no save writes, do not count.
#[test]
fn the_resolution_is_the_stored_bitmaps() {
    let mut recon = framed();
    let n = recon.point_set.points.len();
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(Array4::zeros((n, 6, 6, 4))));
    let out = recon.to_patch_surfaces(&Progress::none()).unwrap();
    assert_eq!(out.point_set.patch_surface().unwrap().resolution, 6);
    out.point_set.validate_patch_surface().unwrap();

    recon.point_set.patch_bitmaps_for_display = true;
    let out = recon.to_patch_surfaces(&Progress::none()).unwrap();
    assert_eq!(out.point_set.patch_surface().unwrap().resolution, 24);
}

/// A reconstruction with no patch frames is refused with a sentence naming
/// the step that embeds patches, and one that already holds patch surfaces
/// is refused; dropping from one that holds none is refused too.
#[test]
fn the_conversions_refuse_what_they_cannot_change() {
    let message = |e: ReconstructionError| match e {
        ReconstructionError::Unsupported(why) => why,
        other => panic!("not a refusal: {other}"),
    };
    let unframed = SfmrReconstruction::demo(6);
    assert!(unframed.point_set.patch_u_halfvec_xyz.is_none());
    let why = message(
        unframed
            .to_patch_surfaces(&Progress::none())
            .err()
            .expect("refused"),
    );
    assert!(why.contains("no patch frames"), "{why}");
    assert!(why.contains("sfm xform --to-embedded-patches"), "{why}");

    let surfaces = framed().to_patch_surfaces(&Progress::none()).unwrap();
    let why = message(
        surfaces
            .to_patch_surfaces(&Progress::none())
            .err()
            .expect("refused"),
    );
    assert!(why.contains("already holds patch surfaces"), "{why}");

    let why = message(
        framed()
            .drop_patch_surfaces(None, &pool(), &Progress::none())
            .err()
            .expect("refused"),
    );
    assert!(why.contains("holds no patch surfaces"), "{why}");
}

/// Dropping a converted reconstruction gives back the original's columns, a
/// measured surface included: what is discarded is the surface alone.
#[test]
fn a_round_trip_gives_back_the_original() {
    let recon = framed();
    let (back, how) = recon
        .to_patch_surfaces(&Progress::none())
        .unwrap()
        .drop_patch_surfaces(None, &pool(), &Progress::none())
        .unwrap();
    assert_eq!(how, DroppedSurfaces::NothingElse);
    assert!(back.point_set.patch_surface().is_none());
    assert_eq!(back.point_set.points, recon.point_set.points);
    assert_eq!(back.point_set.tracks, recon.point_set.tracks);
    assert_eq!(
        back.point_set.patch_u_halfvec_xyz,
        recon.point_set.patch_u_halfvec_xyz
    );
    assert_eq!(
        back.point_set.patch_v_halfvec_xyz,
        recon.point_set.patch_v_halfvec_xyz
    );
    assert_eq!(
        back.point_set.reference_observations,
        recon.point_set.reference_observations
    );

    let mut measured = SfmrReconstruction::demo(6);
    with_test_patch_surface(&mut measured, 4);
    assert_eq!(
        measured.point_set.patch_surface().unwrap().status_of(0),
        Some(PatchSurfaceStatus::Measured)
    );
    let (dropped, how) = measured
        .drop_patch_surfaces(None, &pool(), &Progress::none())
        .unwrap();
    // The demo stores neither bitmaps nor readings, so there is nothing to make
    // again.
    assert_eq!(how, DroppedSurfaces::NothingElse);
    assert!(dropped.point_set.patch_surface().is_none());
    assert_eq!(dropped.point_set.points, measured.point_set.points);
    assert_eq!(
        dropped.point_set.patch_u_halfvec_xyz,
        measured.point_set.patch_u_halfvec_xyz
    );
}

/// A cancelled call builds nothing, for both: the conversion part way through
/// its count over the points, and the drop before it starts.
#[test]
fn both_conversions_stop_when_cancelled() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let recon = framed();
    let stop = AtomicBool::new(false);
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Count { .. } = event {
            stop.store(true, Ordering::Relaxed);
        }
    };
    let cancelled = recon
        .to_patch_surfaces(&Progress::to(&sink).cancelled_by(&stop))
        .err()
        .expect("cancelled part way");
    assert!(matches!(cancelled, ReconstructionError::Cancelled));
    assert!(stop.load(Ordering::Relaxed), "a count was reported first");

    let surfaces = recon.to_patch_surfaces(&Progress::none()).unwrap();
    let stopped = AtomicBool::new(true);
    let cancelled = surfaces
        .drop_patch_surfaces(None, &pool(), &Progress::none().cancelled_by(&stopped))
        .err()
        .expect("cancelled");
    assert!(matches!(cancelled, ReconstructionError::Cancelled));
}

/// Without photographs, the drop clears the readings of the measured points
/// only: every observation of an unmeasured point, and of the point with no
/// patch, keeps its row.
#[test]
fn the_drop_without_photographs_clears_only_the_measured_points_readings() {
    use crate::camera::sampler::{Sampler, SamplerChoice};
    use crate::patch::normal_refine::PatchWindow;
    use crate::reconstruction::{observation_reading_options, ObservationReadings};

    let mut recon = SfmrReconstruction::demo(6);
    // Points 0, 1, 3 and 4 measured; point 2 has no patch and point 5 is
    // unmeasured.
    with_test_patch_surface(&mut recon, 4);
    let options = observation_reading_options(
        SamplerChoice::Fixed(Sampler::Bilinear),
        24,
        PatchWindow::Uniform,
    );
    let count = recon.point_set.tracks.len();
    let mut readings = ObservationReadings::not_measured(count, options);
    for (j, row) in readings.rows.iter_mut().enumerate() {
        *row = ObservationReading {
            ellipse_axes: [1.0 + j as f32, 0.5],
            plain_bitmap_zncc: 0.5,
            ..ObservationReading::NOT_MEASURED
        };
    }
    recon.point_set.observation_readings = Some(readings.clone());
    let surface = recon.point_set.patch_surface().unwrap();
    let measured: Vec<bool> = (0..recon.point_set.points.len())
        .map(|p| surface.status_of(p) == Some(PatchSurfaceStatus::Measured))
        .collect();
    assert_eq!(measured, [true, true, false, true, true, false]);

    let (cleared, how) = recon
        .drop_patch_surfaces(None, &pool(), &Progress::none())
        .unwrap();
    assert_eq!(how, DroppedSurfaces::Cleared);
    let rows = &cleared
        .point_set
        .observation_readings
        .as_ref()
        .unwrap()
        .rows;
    for (j, track) in cleared.point_set.tracks.iter().enumerate() {
        let expected = if measured[track.point_index as usize] {
            ObservationReading::NOT_MEASURED
        } else {
            readings.rows[j]
        };
        assert_eq!(rows[j], expected, "observation {j}");
    }
}
