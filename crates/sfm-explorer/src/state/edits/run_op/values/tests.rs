// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which values of a run are per point is read off the schema, wherever they
//! are in it, and their records are found again by point.

use sfmtool_ops::PruneCoveredObservations;
use sfmtool_params::{PerPoint, Values};

use super::*;

#[derive(Values)]
struct Status {
    turned: bool,
}

#[derive(Values)]
struct Stage {
    offsets: PerPoint<f64>,
}

#[derive(Values)]
enum Fit {
    #[allow(dead_code)]
    Skipped,
    Ran {
        rounds: usize,
        residuals: PerPoint<f64>,
    },
}

/// A list of objects with an `index` that is not per point, beside values per
/// point at the top, in an option, in a list and in a variant.
#[derive(Values)]
struct Report {
    read: usize,
    images: Vec<u32>,
    points: PerPoint<Status>,
    stage: Option<Stage>,
    stages: Vec<Stage>,
    fit: Fit,
}

/// `entries` under the indexes beside them.
fn at<T>(entries: Vec<(u32, T)>) -> PerPoint<T> {
    let (indexes, entries): (Vec<u32>, Vec<T>) = entries.into_iter().unzip();
    PerPoint::of_every_point(entries).renumbered(|i| Some(indexes[i as usize]))
}

fn report() -> Report {
    let stage = |points: &[(u32, f64)]| Stage {
        offsets: at(points.to_vec()),
    };
    Report {
        read: 3,
        images: vec![7, 8],
        points: at(vec![
            (0, Status { turned: true }),
            (4, Status { turned: false }),
        ]),
        stage: Some(stage(&[(4, 0.5)])),
        stages: vec![stage(&[]), stage(&[(0, 1.5), (4, 2.5)])],
        fit: Fit::Ran {
            rounds: 2,
            residuals: at(vec![(2, 0.25)]),
        },
    }
}

fn run() -> OpRun {
    OpRun::of_schema(
        &PruneCoveredObservations,
        Report::schema(),
        report().to_value(),
    )
}

#[test]
fn each_value_per_point_is_replaced_by_its_count() {
    assert_eq!(
        run().summary(),
        &json!({
            "read": 3,
            "images": [7, 8],
            "points": { "count": 2 },
            "stage": { "offsets": { "count": 1 } },
            "stages": [{ "offsets": { "count": 0 } }, { "offsets": { "count": 2 } }],
            "fit": { "kind": "ran", "rounds": 2, "residuals": { "count": 1 } },
        })
    );
}

#[test]
fn a_point_s_records_are_given_by_the_path_of_the_value() {
    let of = |index| Value::Object(run().records_of(index).expect("held"));
    assert_eq!(
        of(4),
        json!({
            "points": { "turned": false },
            "stage.offsets": { "value": 0.5 },
            "stages[0].offsets": null,
            "stages[1].offsets": { "value": 2.5 },
            "fit.residuals": null,
        })
    );
    assert_eq!(of(2)["fit.residuals"], json!({ "value": 0.25 }));
    assert_eq!(of(2)["points"], Value::Null);
}

/// The budget counts the records, and a release drops them and keeps the
/// summary.
#[test]
fn a_released_run_keeps_its_summary_and_no_record() {
    let mut run = run();
    let summary = run.summary().clone();
    assert!(run.bytes() > 0);
    run.release();
    assert_eq!(run.bytes(), 0);
    assert_eq!(run.summary(), &summary);
    assert!(run.records_of(0).is_none());
}
