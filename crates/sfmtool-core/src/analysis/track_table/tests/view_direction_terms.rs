// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The size and the range of a point's view-direction term as columns.

use super::*;
use crate::reconstruction::data::test_support::hand_placed_terms;

const SIZE: TrackTableColumn = TrackTableColumn::ViewDirectionTermSizeStops;
const RANGE: TrackTableColumn = TrackTableColumn::ViewDirectionTermRangeStops;

/// Point 0's term is `[0.5, -0.25, 1]`, whose values from its three
/// calibrated views are `1`, `1.1` and `0.4`; point 1's is fitted at zero;
/// point 2 has none; and point 3's one view is not calibrated.
#[test]
fn a_term_gives_its_size_and_range_and_no_term_gives_no_value() {
    let recon = edited(hand_placed_terms());
    let table = compute(&recon, &[SIZE, RANGE]);
    let (size, range) = (table.values(SIZE).unwrap(), table.values(RANGE).unwrap());
    assert!((size[0] - 1.3125_f32.sqrt()).abs() < 1e-6, "{size:?}");
    assert!((range[0] - 0.7).abs() < 1e-6, "{range:?}");
    assert_eq!((size[1], range[1]), (0.0, 0.0));
    assert!(size[2].is_nan() && range[2].is_nan());
    assert!((size[3] - 0.1875_f32.sqrt()).abs() < 1e-6, "{size:?}");
    assert!(range[3].is_nan());

    // No value sorts last both ways, and a minimum of 0 drops it alone.
    let query = |order, bounds| {
        let options = TrackTableQueryOptions {
            order_by: Some((SIZE, order)),
            bounds,
            ..Default::default()
        };
        query_points(&recon, &table, &options).unwrap()
    };
    assert_eq!(query(SortOrder::Descending, vec![]), [0, 3, 1, 2]);
    assert_eq!(query(SortOrder::Ascending, vec![]), [1, 3, 0, 2]);
    let fitted = vec![bound(SIZE, Some(0.0), None)];
    assert_eq!(query(SortOrder::Descending, fitted), [0, 3, 1]);
}

#[test]
fn the_columns_are_absent_where_no_point_has_a_term() {
    let (recon, _) = hand_placed_terms().drop_colour_model();
    let recon = edited(recon);
    for column in [SIZE, RANGE] {
        assert!(!column.is_available(&recon));
        assert!(!compute(&recon, &[column]).has(column));
    }
}
