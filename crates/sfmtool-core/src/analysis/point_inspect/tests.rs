// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `inspect_point` on indexes and reconstructions it refuses, and on a point
//! at infinity.

use super::*;
use crate::analysis::reprojection_noise::tests::{
    as_sift_only, cancel_at_each_entry, noisy_demo, reported,
};
use sfmtool_sfmr_format::SfmrData;

/// The error of inspecting `index`.
fn refused(recon: &SfmrReconstruction, index: usize) -> InspectPointError {
    recon
        .inspect_point(index, 1.0, &Progress::none())
        .err()
        .unwrap_or_else(|| panic!("point {index} was inspected"))
}

#[test]
fn refuses_an_index_past_the_points() {
    for count in [0, 5] {
        let recon = SfmrReconstruction::demo(count);
        assert_eq!(recon.point_count(), count);
        for past in [count, usize::MAX] {
            let e = refused(&recon, past);
            assert!(
                matches!(
                    e,
                    InspectPointError::PointIndexOutOfRange { index, point_count }
                        if index == past && point_count == count
                ),
                "{e:?}"
            );
            assert_eq!(
                e.to_string(),
                format!("point index {past} is past the reconstruction's {count} points")
            );
        }
    }
    assert!(SfmrReconstruction::demo(5)
        .inspect_point(4, 1.0, &Progress::none())
        .is_ok());
}

/// A change to one column of a value.
type Edit = fn(&mut SfmrData);

/// `from_sfmr_data` builds each of these values, so a caller can hold one.
#[test]
fn refuses_a_reconstruction_whose_columns_disagree() {
    let demo = SfmrReconstruction::demo(5);
    let edits: [(&str, Edit); 4] = [
        ("observation_counts add up to", |d| {
            d.observation_counts[4] += 1
        }),
        // The sum is right, but point 0's last observation falls to point 1.
        (
            "of point 0, but observation_counts gives it to point 1",
            |d| {
                d.observation_counts[0] -= 1;
                d.observation_counts[1] += 1;
            },
        ),
        ("image 7 ", |d| d.camera_indexes[7] = 1),
        ("point index 5 out of range", |d| d.point_indexes[0] = 5),
    ];
    for (names, edit) in edits {
        let mut data = demo.to_sfmr_data();
        edit(&mut data);
        let recon = SfmrReconstruction::from_sfmr_data(data).unwrap();
        let e = refused(&recon, 4);
        assert!(matches!(e, InspectPointError::Inconsistent(_)), "{e:?}");
        assert!(e.to_string().contains(names), "{e}");
    }
}

/// A change to a reconstruction's public columns.
type ReconEdit = fn(&mut SfmrReconstruction);

/// The columns are public fields, so a caller can put them out of step.
#[test]
fn refuses_a_reconstruction_edited_out_of_step() {
    let edits: [(&str, ReconEdit); 3] = [
        ("image index 8 out of range", |r| {
            r.point_set.tracks[0].image_index = 8
        }),
        ("observation_counts has 4 entries for 5 points", |r| {
            r.point_set.points.push(r.point_set.points[0].clone())
        }),
        ("max_track_feature_index has 0 entries for 8 images", |r| {
            r.point_set.keypoints_xy = None;
            r.point_set.max_track_feature_index.clear();
        }),
    ];
    for (names, edit) in edits {
        let mut recon = SfmrReconstruction::demo(4);
        edit(&mut recon);
        let e = refused(&recon, 3);
        assert!(matches!(e, InspectPointError::Inconsistent(_)), "{e:?}");
        assert!(e.to_string().contains(names), "{e}");
    }
}

#[test]
fn inspects_a_point_at_infinity() {
    let mut recon = SfmrReconstruction::demo(20);
    let point = &mut recon.point_set.points[3];
    point.w = 0.0;
    point.position = Point3::from(point.position.coords.normalize());
    let direction = point.position;
    recon.rebuild_derived_fields();

    let report = recon.inspect_point(3, 1.0, &Progress::none()).unwrap();
    assert_eq!(report.w, 0.0);
    assert_eq!(report.position, direction);
    assert_eq!(
        report.observations.len(),
        recon.observations_for_point(3).unwrap().len()
    );
    assert!(report
        .observations
        .iter()
        .all(|o| o.incidence_deg.is_finite()));
    assert!(report.point_or_bearing.is_some());
}

/// An inspection reports the read of the point's own pixels and then the
/// stages of the test, gives what it gives unwatched, and a cancel in any of
/// them stops it with the crate's own error rather than a missing verdict.
#[test]
fn an_inspection_reports_and_is_cancelled_in_every_phase() {
    let recon = noisy_demo(20, [0.5, 0.5], 24);
    let dir = tempfile::tempdir().unwrap();
    let sift_only = as_sift_only(&recon, &dir);
    let (report, seen) = reported(None, |p| sift_only.inspect_point(3, 1.0, p));
    let verdict = report.unwrap().point_or_bearing.unwrap();
    let alone = recon.inspect_point(3, 1.0, &Progress::none()).unwrap();
    assert_eq!(verdict.score, alone.point_or_bearing.unwrap().score);
    let phases: Vec<&String> = seen
        .entries
        .iter()
        .filter(|e| e.starts_with("> "))
        .collect();
    assert_eq!(
        phases,
        [
            "> read the point's pixels",
            "> read pixels",
            "> residuals",
            "> score points",
            "> fit points"
        ]
    );
    // The point's own two images, and then every image for the noise.
    let images = recon.image_count();
    assert!(seen.entries.contains(&"2/2 images".to_string()));
    assert!(seen.entries.contains(&format!("{images}/{images} images")));
    seen.check_fraction();

    cancel_at_each_entry(
        "0/1 points",
        |p| sift_only.inspect_point(3, 1.0, p),
        |result, at| {
            assert!(
                matches!(
                    result,
                    Err(InspectPointError::Reconstruction(
                        ReconstructionError::Cancelled
                    ))
                ),
                "cancelled at {at}"
            )
        },
    );
}
