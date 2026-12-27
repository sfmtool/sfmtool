// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use sfmtool_sfmr_format::LengthUnit::{self, Centimetre, Metre};

/// Merged image `i` is image `i` of the first input and image `i - 1` of the
/// second, whose image 0 is merged image 1.
const SHIFTED: [&[(usize, u32)]; 4] = [&[(0, 0)], &[(0, 1), (1, 0)], &[(0, 2), (1, 1)], &[(1, 2)]];

fn row(
    ends: [Option<(u32, f32)>; 2],
    distance: Option<f32>,
    unit: LengthUnit,
    label: &str,
) -> DistanceMeasurementRow {
    DistanceMeasurementRow {
        endpoints: ends.map(|end| {
            end.map(|(image, x)| DistanceMeasurementEndpoint {
                image,
                xy: [x, x + 0.5],
            })
        }),
        distance,
        unit,
        label: label.to_string(),
    }
}

/// Merge a first and a second input holding `first` and `second`, on
/// [`SHIFTED`].
fn merge(
    first: &[DistanceMeasurementRow],
    second: &[DistanceMeasurementRow],
) -> MergedMeasurements {
    let with = |rows: &[DistanceMeasurementRow]| {
        let mut recon = SfmrReconstruction::demo(2);
        if !rows.is_empty() {
            recon.image_set.measurements.distance = Some(DistanceMeasurementsData::from_rows(rows));
        }
        recon
    };
    let mapping: Vec<_> = SHIFTED.iter().map(|m| m.to_vec()).collect();
    merge_measurements(&[&with(first), &with(second)], &mapping).unwrap()
}

fn rows(merged: &MergedMeasurements) -> Vec<DistanceMeasurementRow> {
    let distance = merged.measurements.distance.as_ref();
    distance.map_or(Vec::new(), DistanceMeasurementsData::rows)
}

#[test]
fn a_later_inputs_measurement_follows_its_images() {
    let a = row([Some((0, 1.0)), Some((1, 2.0))], Some(1.0), Metre, "a");
    let b = row([Some((0, 3.0)), Some((2, 4.0))], Some(2.0), Centimetre, "b");
    let merged = merge(std::slice::from_ref(&a), &[b]);
    let moved = row([Some((1, 3.0)), Some((3, 4.0))], Some(2.0), Centimetre, "b");
    assert_eq!(rows(&merged), [a, moved]);
    assert_eq!((merged.repeated, merged.unmapped), (0, 0));
    assert!(merged.conflicts.is_empty());
}

#[test]
fn no_measurements_merge_into_none() {
    assert_eq!(merge(&[], &[]), MergedMeasurements::default());
}

#[test]
fn a_repeated_measurement_is_left_out_in_either_order_and_unit() {
    let a = row([Some((1, 1.0)), Some((2, 2.0))], Some(0.42), Metre, "a");
    // The same two pixels in the second input's image indexes.
    let ends = [Some((0, 1.0)), Some((1, 2.0))];
    let merged = merge(
        std::slice::from_ref(&a),
        &[
            row(ends, Some(0.42), Metre, "same"),
            row([ends[1], ends[0]], Some(42.0), Centimetre, "swapped"),
            row(ends, None, Metre, "no length"),
        ],
    );
    assert_eq!(rows(&merged), [a]);
    assert_eq!(merged.repeated, 3);
    assert!(merged.conflicts.is_empty());
}

#[test]
fn another_length_between_the_same_pixels_is_a_conflict() {
    let a = row([Some((1, 1.0)), Some((2, 2.0))], Some(0.42), Metre, "a");
    let b = row([Some((0, 1.0)), Some((1, 2.0))], Some(0.43), Metre, "b");
    let merged = merge(std::slice::from_ref(&a), &[b]);
    assert_eq!(rows(&merged), std::slice::from_ref(&a));
    assert_eq!(merged.repeated, 0);
    assert_eq!(
        merged.conflicts,
        [MeasurementConflict {
            recon_idx: 1,
            left_out: row([Some((1, 1.0)), Some((2, 2.0))], Some(0.43), Metre, "b"),
            kept_recon_idx: 0,
            kept: a,
        }]
    );
}

#[test]
fn a_row_with_no_length_takes_a_later_inputs() {
    let a = row([Some((1, 1.0)), Some((2, 2.0))], None, Metre, "a");
    let b = row(
        [Some((0, 1.0)), Some((1, 2.0))],
        Some(43.0),
        Centimetre,
        "b",
    );
    let merged = merge(&[a], &[b]);
    let filled = row(
        [Some((1, 1.0)), Some((2, 2.0))],
        Some(43.0),
        Centimetre,
        "a",
    );
    assert_eq!(rows(&merged), [filled]);
    assert_eq!(merged.repeated, 1);
}

#[test]
fn a_second_length_of_the_input_that_filled_a_row_is_kept() {
    let a = row([Some((1, 1.0)), Some((2, 2.0))], None, Metre, "a");
    let ends = [Some((0, 1.0)), Some((1, 2.0))];
    for second in [1.0, 1.1] {
        let merged = merge(
            std::slice::from_ref(&a),
            &[
                row(ends, Some(1.0), Metre, "first time"),
                row(ends, Some(second), Metre, "second time"),
            ],
        );
        let merged_ends = [Some((1, 1.0)), Some((2, 2.0))];
        assert_eq!(
            rows(&merged),
            [
                row(merged_ends, Some(1.0), Metre, "a"),
                row(merged_ends, Some(second), Metre, "second time"),
            ]
        );
        assert_eq!(merged.repeated, 1);
        assert!(merged.conflicts.is_empty());
    }
}

#[test]
fn a_row_with_an_absent_endpoint_repeats_only_an_equal_row() {
    let a = row([Some((1, 1.0)), None], Some(1.0), Metre, "a");
    let same = row([Some((0, 1.0)), None], Some(1.0), Metre, "a");
    let other = row([Some((0, 1.0)), None], Some(1.0), Metre, "other");
    let merged = merge(std::slice::from_ref(&a), &[same, other]);
    let kept = row([Some((1, 1.0)), None], Some(1.0), Metre, "other");
    assert_eq!(rows(&merged), [a, kept]);
    assert_eq!(merged.repeated, 1);
}

#[test]
fn rows_of_one_input_are_not_compared_with_each_other() {
    let ends = [Some((0, 1.0)), Some((1, 2.0))];
    let twice = [
        row(ends, Some(1.0), Metre, "first time"),
        row(ends, Some(1.1), Metre, "second time"),
    ];
    let merged = merge(&twice, &twice);
    assert_eq!(merged.repeated, 0);
    let merged_ends = [Some((1, 1.0)), Some((2, 2.0))];
    let moved = [
        row(merged_ends, Some(1.0), Metre, "first time"),
        row(merged_ends, Some(1.1), Metre, "second time"),
    ];
    assert_eq!(rows(&merged), [twice.clone(), moved].concat());
    // The same two rows in the first input's images repeat both.
    let merged = merge(&rows(&merged)[2..], &twice);
    assert_eq!((rows(&merged).len(), merged.repeated), (2, 2));
}

#[test]
fn a_row_on_an_image_the_mapping_leaves_out_is_counted() {
    let on_unmapped = row([Some((0, 1.0)), Some((5, 2.0))], Some(1.0), Metre, "b");
    let merged = merge(&[], &[on_unmapped]);
    assert_eq!(rows(&merged), []);
    assert_eq!(merged.unmapped, 1);
    assert!(merged.measurements.is_empty());
}

#[test]
fn an_image_mapping_out_of_range_is_an_error() {
    let recon = SfmrReconstruction::demo(2);
    assert_eq!(
        merge_measurements(&[&recon], &[vec![(3, 0)]]),
        Err(MergePointsAndTracksError::ReconstructionIndexOutOfRange {
            argument: "image_mapping",
            recon_idx: 3,
            num_reconstructions: 1,
        })
    );
}
