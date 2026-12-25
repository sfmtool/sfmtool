// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `#[derive(Values)]` on a report struct and the enums inside it, as a
//! crate outside the library derives it: the schema, which states no default
//! and no range, the JSON a value writes, `null` for a missing measurement,
//! a NaN kept as `"nan"`, a variant with one unnamed field, `with` and
//! `skip`, and `Schema::check_values` on what the derive writes and on
//! values that do not fit; and `PerPoint`, a value with one entry per point,
//! whose entries go by the points' indexes.

use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{
    FieldType, FloatWidth, Params, ParamsErrorKind, PerPoint, ValueField, Values,
};

/// A vector of a type that implements no `ValueField`, as `nalgebra`'s
/// vectors do not.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

fn vec3(v: &Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// A settings enum, which a report can hold.
#[derive(Debug, Clone, Copy, PartialEq, Default, Params)]
enum Layout {
    #[default]
    Cross,
    Grid,
}

/// How a search ended.
#[derive(Debug, Clone, Copy, PartialEq, Values)]
enum Outcome {
    /// It found a plane.
    Turned,
    /// It found too little.
    #[value(rename = "too_little")]
    Undetermined,
}

/// The rounds of a search.
#[derive(Debug, Clone, PartialEq, Values)]
struct Rounds {
    /// Rounds run.
    count: u32,
    /// The answer's spread, degrees; `None` with no answer.
    #[value(unit = "deg")]
    sigma: Option<f64>,
}

/// Where an answer came from.
#[derive(Debug, Clone, PartialEq, Values)]
enum Estimate {
    /// From pieces.
    Pieces {
        fitted: usize,
        #[value(quantity = "rms distance")]
        off_plane: Option<f64>,
    },
    /// From rounds, boxed as a report holds a large one.
    Rounds(Box<Rounds>),
    /// Refused, with why.
    Refused(&'static str),
    /// Not run.
    NotRun,
}

/// What one step did.
#[derive(Debug, Clone, PartialEq, Values)]
struct Report {
    estimate: Estimate,
    outcome: Outcome,
    layout: Layout,
    /// The turn, degrees.
    #[value(unit = "deg", label = "Turn")]
    turned_deg: f64,
    /// The normal reached.
    #[value(with = vec3)]
    normal: Vec3,
    /// Per-view scores; a view with none is `None`.
    view_scores: Vec<Option<f64>>,
    /// A cache a surface has no use for.
    #[value(skip)]
    scratch: Vec<u8>,
}

fn report() -> Report {
    Report {
        estimate: Estimate::Pieces {
            fitted: 4,
            off_plane: None,
        },
        outcome: Outcome::Undetermined,
        layout: Layout::Grid,
        turned_deg: f64::NAN,
        normal: Vec3 {
            x: 0.0,
            y: 0.6,
            z: 0.8,
        },
        view_scores: vec![Some(0.9), None],
        scratch: vec![1, 2, 3],
    }
}

#[test]
fn a_report_writes_its_values_with_null_for_what_it_did_not_measure() {
    let value = report().to_value();
    assert_eq!(
        value,
        json!({
            "estimate": { "kind": "pieces", "fitted": 4, "off_plane": null },
            "outcome": "too_little",
            "layout": "grid",
            "turned_deg": "nan",
            "normal": [0.0, 0.6, 0.8],
            "view_scores": [0.9, null],
        })
    );
    // The keys follow the declaration, `scratch` skipped.
    let keys: Vec<&String> = value.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        [
            "estimate",
            "outcome",
            "layout",
            "turned_deg",
            "normal",
            "view_scores"
        ]
    );
}

#[test]
fn a_variant_with_one_unnamed_field_takes_its_struct_s_fields_or_a_value() {
    let rounds = Estimate::Rounds(Box::new(Rounds {
        count: 3,
        sigma: Some(1.5),
    }));
    assert_eq!(
        rounds.to_field_value(),
        json!({ "kind": "rounds", "count": 3, "sigma": 1.5 })
    );
    assert_eq!(
        Estimate::Refused("too few views").to_field_value(),
        json!({ "kind": "refused", "value": "too few views" })
    );
    assert_eq!(
        Estimate::NotRun.to_field_value(),
        json!({ "kind": "not_run" })
    );

    let FieldType::TaggedVariant { variants } = Estimate::field_type() else {
        panic!("a values enum with data is a tagged variant");
    };
    let names: Vec<&str> = variants.iter().map(|v| v.name).collect();
    assert_eq!(names, ["pieces", "rounds", "refused", "not_run"]);
    let rounds_fields: Vec<&str> = variants[1].fields.fields.iter().map(|f| f.name).collect();
    assert_eq!(rounds_fields, ["count", "sigma"]);
    assert_eq!(variants[1].fields.fields[1].unit, Some("deg"));
    assert_eq!(variants[2].fields.fields[0].name, "value");
    assert_eq!(variants[2].fields.fields[0].field_type, FieldType::String);
}

#[test]
fn a_values_schema_states_no_default_and_no_range() {
    let schema = Report::schema();
    let names: Vec<&str> = schema.fields.iter().map(|f| f.name).collect();
    assert_eq!(
        names,
        [
            "estimate",
            "outcome",
            "layout",
            "turned_deg",
            "normal",
            "view_scores"
        ]
    );
    for field in &schema.fields {
        assert_eq!(field.default, Value::Null, "{}", field.name);
        assert_eq!(field.range, None, "{}", field.name);
        assert!(field.allow_non_finite, "{}", field.name);
    }
    let turned = schema.field("turned_deg").unwrap();
    assert_eq!(turned.label, "Turn");
    assert_eq!(turned.unit, Some("deg"));
    assert_eq!(turned.doc, "The turn, degrees.");
    // `with` takes the field type of what its function returns.
    assert_eq!(
        schema.field("normal").unwrap().field_type,
        FieldType::List(Box::new(FieldType::Float {
            width: FloatWidth::F64
        }))
    );
    assert_eq!(
        schema.field("view_scores").unwrap().field_type,
        FieldType::List(Box::new(FieldType::Optional(Box::new(FieldType::Float {
            width: FloatWidth::F64
        }))))
    );
    // A settings enum inside a report keeps its own field type.
    assert_eq!(
        schema.field("layout").unwrap().field_type,
        Layout::field_type()
    );
    assert_eq!(Outcome::Turned.to_field_value(), json!("turned"));
    let FieldType::Enum { variants } = Outcome::field_type() else {
        panic!("a unit values enum is an enum");
    };
    assert_eq!(variants[1].name, "too_little");
    assert_eq!(variants[0].doc, "It found a plane.");
}

#[test]
fn what_the_derive_writes_fits_its_schema() {
    let schema = Report::schema();
    schema.check_values(&report().to_value()).unwrap();
    let mut other = report();
    other.estimate = Estimate::Rounds(Box::new(Rounds {
        count: 2,
        sigma: None,
    }));
    other.turned_deg = f64::INFINITY;
    schema.check_values(&other.to_value()).unwrap();
    other.estimate = Estimate::Refused("no views");
    schema.check_values(&other.to_value()).unwrap();
}

#[test]
fn a_value_that_does_not_fit_its_schema_is_refused_by_path() {
    let schema = Report::schema();
    let with = |key: &str, item: Value| {
        let mut value = report().to_value();
        value[key] = item;
        value
    };

    let mut missing = report().to_value();
    missing.as_object_mut().unwrap().remove("outcome");
    let error = schema.check_values(&missing).unwrap_err();
    assert_eq!(error.path().to_string(), "outcome");
    assert_eq!(*error.kind(), ParamsErrorKind::MissingKey);
    assert_eq!(
        error.to_string(),
        "`outcome`: missing, and the schema says it is always written"
    );

    let error = schema
        .check_values(&with("turned_deg", Value::Null))
        .unwrap_err();
    assert_eq!(error.path().to_string(), "turned_deg");

    let error = schema
        .check_values(&with("outcome", json!("turned_twice")))
        .unwrap_err();
    assert!(matches!(
        error.kind(),
        ParamsErrorKind::UnknownVariant { .. }
    ));

    let error = schema
        .check_values(&with("estimate", json!({ "kind": "pieces", "fitted": 4 })))
        .unwrap_err();
    assert_eq!(error.path().to_string(), "estimate.off_plane");

    let error = schema
        .check_values(&with("view_scores", json!([0.5, "high"])))
        .unwrap_err();
    assert_eq!(error.path().to_string(), "view_scores[1]");

    let error = schema
        .check_values(&with("scratch", json!([1])))
        .unwrap_err();
    assert!(matches!(error.kind(), ParamsErrorKind::UnknownKey { .. }));
}

/// A settings struct with a field `kind`, by its wire name.
#[derive(Debug, Clone, PartialEq, Default, Params)]
struct Renamed {
    #[param(rename = "kind")]
    layout: u32,
}

/// A report struct with a field `kind`, which only a variant's unnamed field
/// may not be.
#[derive(Debug, Clone, PartialEq, Values)]
struct Kinded {
    kind: u32,
}

/// Structs whose Rust field `kind` is no wire name `kind`.
#[derive(Debug, Clone, PartialEq, Values)]
struct KindUnderAnotherName {
    #[value(rename = "sort")]
    kind: u32,
}
#[derive(Debug, Clone, PartialEq, Values)]
struct KindSkipped {
    #[value(skip)]
    #[allow(dead_code)]
    kind: u32,
    count: u32,
}

/// What the derive's const assertion on a variant's unnamed field reads. The
/// `compile_fail` example of the `Values` derive's docs shows it refusing one.
#[test]
fn a_struct_says_whether_it_would_overwrite_a_kind_tag() {
    fn has<T: ValueField>() -> bool {
        T::HAS_KIND_FIELD
    }
    assert!(has::<Kinded>());
    assert!(has::<Box<Kinded>>());
    assert!(has::<Renamed>());
    assert!(!has::<KindUnderAnotherName>());
    assert!(!has::<KindSkipped>());
    assert!(!has::<Rounds>());
    // An enum in a variant is written under `value`, so its own tag is safe.
    assert!(!has::<Estimate>());
}

/// What a step did to one point.
#[derive(Debug, Clone, PartialEq, Values)]
struct Moved {
    /// How far.
    #[value(unit = "px")]
    shift: Option<f64>,
}

/// A report with values per point beside one of the whole run.
#[derive(Debug, Clone, PartialEq, Default, Values)]
struct PerPointReport {
    moved: PerPoint<Moved>,
    turn_deg: PerPoint<f64>,
    count: usize,
}

fn per_point_report() -> PerPointReport {
    let shift = |shift| Moved { shift };
    PerPointReport {
        moved: PerPoint::of_every_point(vec![shift(Some(1.5)), shift(None)]),
        turn_deg: PerPoint::of_every_point(vec![f64::NAN, 3.0]),
        count: 2,
    }
}

#[test]
fn a_value_per_point_writes_each_entry_under_the_index_of_its_point() {
    let report = per_point_report();
    let value = report.to_value();
    assert_eq!(
        value,
        json!({
            "moved": [{ "index": 0, "shift": 1.5 }, { "index": 1, "shift": null }],
            "turn_deg": [{ "index": 0, "value": "nan" }, { "index": 1, "value": 3.0 }],
            "count": 2,
        })
    );
    let schema = PerPointReport::schema();
    schema.check_values(&value).unwrap();
    // The schema tells the values per point from the rest.
    let per_point: Vec<&str> = (schema.fields.iter())
        .filter(|f| matches!(f.field_type, FieldType::PerPoint(_)))
        .map(|f| f.name)
        .collect();
    assert_eq!(per_point, ["moved", "turn_deg"]);
    assert_eq!(
        schema.field("moved").unwrap().field_type,
        FieldType::PerPoint(Box::new(Moved::field_type()))
    );
    let entry = &schema.to_json_schema("")["properties"]["moved"]["items"]["properties"];
    assert_eq!(entry["index"]["type"], "integer");
    assert!(entry["shift"].is_object());
}

/// Renumbered, the entries go by the new indexes, in their order, and an entry
/// whose point has none is left out.
#[test]
fn a_value_per_point_follows_its_points_to_other_indexes() {
    let turns = PerPoint::of_every_point(vec!["a", "b", "c", "d"]);
    let to = [Some(2), Some(7), None, Some(5)];
    let turns = turns.renumbered(|index| to[index as usize]);
    let entries: Vec<(u32, &str)> = turns.iter().map(|(i, name)| (i, *name)).collect();
    assert_eq!(entries, [(2, "a"), (5, "d"), (7, "b")]);
    assert_eq!(turns.len(), 3);
    assert_eq!((turns.get(5), turns.get(3)), (Some(&"d"), None));
}

#[test]
fn a_value_per_point_that_does_not_fit_is_refused_by_path() {
    let schema = PerPointReport::schema();
    let refused = |moved: Value| {
        let mut value = per_point_report().to_value();
        value["moved"] = moved;
        schema.check_values(&value).unwrap_err()
    };
    let error = refused(json!([{ "shift": 1.0 }]));
    assert_eq!(error.path().to_string(), "moved[0].index");
    assert_eq!(*error.kind(), ParamsErrorKind::MissingKey);
    let error = refused(json!([{ "index": 3 }]));
    assert_eq!(error.path().to_string(), "moved[0].shift");
    // Two entries of one point, and entries out of order.
    for second in [4, 2] {
        let error = refused(json!([
            { "index": 4, "shift": 1.0 },
            { "index": second, "shift": 1.0 },
        ]));
        assert_eq!(error.path().to_string(), "moved[1].index");
    }
}
