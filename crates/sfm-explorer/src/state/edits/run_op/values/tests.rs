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
struct Pair {
    points: [u32; 2],
    gap: f32,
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

/// A short list and a long one, beside values per point at the top, in an
/// option, in a list and in a variant.
#[derive(Values)]
struct Report {
    read: usize,
    images: Vec<u32>,
    #[value(advanced)]
    pairs: Vec<Pair>,
    points: PerPoint<Status>,
    stage: Option<Stage>,
    stages: Vec<Stage>,
    fit: Fit,
}

fn report() -> Report {
    let stage = |points: &[f64]| Stage {
        offsets: PerPoint::of_every_point(points.to_vec()),
    };
    Report {
        read: 3,
        images: vec![7, 8],
        pairs: vec![
            Pair {
                points: [0, 1],
                gap: 0.1,
            },
            Pair {
                points: [1, 4],
                gap: 2.5,
            },
        ],
        points: PerPoint::of_every_point(vec![Status { turned: true }, Status { turned: false }]),
        stage: Some(stage(&[0.75, 0.5])),
        stages: vec![stage(&[]), stage(&[1.5, 2.5])],
        fit: Fit::Ran {
            rounds: 2,
            residuals: PerPoint::of_every_point(vec![0.25]),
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
fn each_value_per_point_and_long_list_is_replaced_by_its_count() {
    assert_eq!(
        run().summary(),
        &json!({
            "read": 3,
            "images": [7, 8],
            "pairs": { "count": 2 },
            "points": { "count": 2 },
            "stage": { "offsets": { "count": 2 } },
            "stages": [{ "offsets": { "count": 0 } }, { "offsets": { "count": 2 } }],
            "fit": { "kind": "ran", "rounds": 2, "residuals": { "count": 1 } },
        })
    );
}

#[test]
fn a_point_s_records_are_given_by_the_path_of_the_value() {
    let of = |index| Value::Object(run().records_of(index).expect("held"));
    assert_eq!(
        of(1),
        json!({
            "points": { "turned": false },
            "stage.offsets": { "value": 0.5 },
            "stages[0].offsets": null,
            "stages[1].offsets": { "value": 2.5 },
            "fit.residuals": null,
        })
    );
    assert_eq!(of(0)["fit.residuals"], json!({ "value": 0.25 }));
    assert_eq!(of(0)["points"], json!({ "turned": true }));
    assert_eq!(of(2)["points"], Value::Null);
}

/// A long list is given by its path, and a short one is in the summary alone.
#[test]
fn a_long_list_is_given_by_its_path() {
    let run = run();
    let pairs = json!([{ "points": [0, 1], "gap": 0.1 }, { "points": [1, 4], "gap": 2.5 }]);
    assert_eq!(run.list("pairs").map(Value::Array), Some(pairs));
    assert_eq!(run.list("images"), None);
}

/// The budget counts the records, and a release drops them and keeps the
/// summary and the long lists.
#[test]
fn a_released_run_keeps_its_summary_and_no_record() {
    let mut run = run();
    let summary = run.summary().clone();
    assert!(run.bytes() > 0);
    run.release();
    assert_eq!(run.bytes(), 0);
    assert_eq!(run.summary(), &summary);
    assert_eq!(run.list("pairs").expect("kept").len(), 2);
    assert!(run.records_of(0).is_none());
}
