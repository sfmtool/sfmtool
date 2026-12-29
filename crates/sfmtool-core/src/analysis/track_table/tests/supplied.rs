// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The column of the colour residuals, which a caller supplies.

use super::*;
use crate::reconstruction::data::test_support::hand_placed_terms;

const RESIDUAL: TrackTableColumn = TrackTableColumn::MaxColourResidualLevelStops;

/// Four points, calibrated, with inline keypoints.
fn calibrated() -> SfmrReconstruction {
    let mut recon = hand_placed_terms();
    let rows = recon.point_set.tracks.len();
    recon.point_set.keypoints_xy = Some(ndarray::Array2::zeros((rows, 2)));
    recon
}

#[test]
fn a_supplied_column_is_skipped_by_compute_and_queried_once_it_is_supplied() {
    let recon = edited(calibrated());
    assert_eq!(RESIDUAL.cost(), ColumnCost::Supplied);
    assert!(RESIDUAL.is_available(&recon));
    let mut table = compute(&recon, &TrackTableColumn::ALL);
    assert!(!table.has(RESIDUAL), "compute reads no photograph");
    let largest_first = |table: &TrackTable, bounds| {
        let options = TrackTableQueryOptions {
            order_by: Some((RESIDUAL, SortOrder::Descending)),
            bounds,
            ..Default::default()
        };
        query_points(&recon, table, &options)
    };
    let error = largest_first(&table, vec![]).unwrap_err();
    assert_eq!(error, TrackTableQueryError::ColumnNotComputed(RESIDUAL));
    assert_eq!(
        error.to_string(),
        "the column max_colour_residual_level_stops was not supplied"
    );

    table
        .supply(RESIDUAL, vec![0.125, f32::NAN, 0.5, 0.25])
        .unwrap();
    assert_eq!(largest_first(&table, vec![]).unwrap(), [2, 3, 0, 1]);
    let bounds = vec![bound(RESIDUAL, None, Some(0.25))];
    assert_eq!(largest_first(&table, bounds).unwrap(), [3, 0]);
    // A second supply replaces the first.
    table.supply(RESIDUAL, vec![0.5, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(table.values(RESIDUAL).unwrap(), [0.5, 0.0, 0.0, 0.0]);
}

/// The values of another column and of another count of rows are refused, and
/// leave the table as it was.
#[test]
fn a_supply_of_another_column_or_row_count_is_refused() {
    let recon = edited(calibrated());
    let mut table = compute(&recon, &[TrackTableColumn::TrackLength]);
    let error = table.supply(TrackTableColumn::TrackLength, vec![9.0; 4]);
    assert_eq!(
        error.unwrap_err().to_string(),
        "the column track_length is computed from the reconstruction, not supplied"
    );
    let lengths = table.values(TrackTableColumn::TrackLength).unwrap();
    assert_eq!(lengths, [5.0, 1.0, 1.0, 1.0]);
    let error = table.supply(RESIDUAL, vec![0.0; 3]).unwrap_err();
    assert_eq!(
        error,
        TrackTableSupplyError::RowCount { rows: 4, values: 3 }
    );
    assert_eq!(error.to_string(), "the track table has 4 rows, not 3");
    assert!(!table.has(RESIDUAL));
}

#[test]
fn the_column_is_absent_where_no_residual_can_be_read() {
    let without_keypoints = hand_placed_terms();
    assert!(!RESIDUAL.is_available(&edited(without_keypoints)));
    let (not_calibrated, _) = calibrated().drop_colour_model();
    assert!(not_calibrated.keypoints_xy().is_some());
    assert!(!RESIDUAL.is_available(&edited(not_calibrated)));
}
