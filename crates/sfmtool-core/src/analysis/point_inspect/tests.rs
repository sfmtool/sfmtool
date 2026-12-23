// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `inspect_point` on indexes and reconstructions it refuses, and on a point
//! at infinity.

use super::*;
use sfmtool_sfmr_format::SfmrData;

/// The error of inspecting `index`.
fn refused(recon: &SfmrReconstruction, index: usize) -> InspectPointError {
    recon
        .inspect_point(index, 1.0)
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
    assert!(SfmrReconstruction::demo(5).inspect_point(4, 1.0).is_ok());
}

/// A change to one column of a value.
type Edit = fn(&mut SfmrData);

/// `from_sfmr_data` builds each of these values, so a caller can hold one.
#[test]
fn refuses_a_reconstruction_whose_columns_disagree() {
    let demo = SfmrReconstruction::demo(5);
    let edits: [(&str, Edit); 3] = [
        ("point 4's observations", |d| d.observation_counts[4] += 1),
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

#[test]
fn inspects_a_point_at_infinity() {
    let mut recon = SfmrReconstruction::demo(20);
    let point = &mut recon.point_set.points[3];
    point.w = 0.0;
    point.position = Point3::from(point.position.coords.normalize());
    let direction = point.position;
    recon.rebuild_derived_fields();

    let report = recon.inspect_point(3, 1.0).unwrap();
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
