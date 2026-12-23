// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The settings schemas of the three normal steps (`#[derive(Params)]`,
//! `specs/params.md`): each default fits its own fields and comes back from
//! JSON unchanged, each range agrees with the step's own `check`, and the
//! wire names are the names the Python binding takes. The schemas of the fit
//! and of the optical flow are held to the same.

use sfmtool_params::serde_json::{json, Map, Value};
use sfmtool_params::{
    FieldType, FloatWidth, Limit, ParamField, ParamPath, Params, Schema, ValueField,
};

use crate::bench::fit::FitOptions;
use crate::bench::normal::{
    GrownPlaneNormalOptions, MaskedPlaneNormalOptions, MaskedPlaneStart, PairwiseFlowNormalOptions,
};
use crate::camera::sampler::{Sampler, SamplerChoice};
use crate::features::optical_flow::DisFlowParams;

/// The schema's defaults fit their fields, its conditions name fields that
/// exist, and the default comes back from its own JSON unchanged.
fn assert_schema_round_trips<T: Params + PartialEq + std::fmt::Debug>(name: &str) {
    let schema = T::schema();
    schema
        .check_defaults()
        .unwrap_or_else(|e| panic!("{name}: a default breaks its field: {e}"));
    schema
        .check_conditions()
        .unwrap_or_else(|e| panic!("{name}: a condition is malformed: {e:?}"));
    let default = T::default();
    let value = default.to_value();
    assert_eq!(value, schema.default_value(), "{name}: schema defaults");
    let back = T::from_value(&value).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(back, default, "{name}: round trip through JSON");
}

#[test]
fn every_schema_round_trips_its_default() {
    assert_schema_round_trips::<GrownPlaneNormalOptions>("GrownPlaneNormalOptions");
    assert_schema_round_trips::<MaskedPlaneNormalOptions>("MaskedPlaneNormalOptions");
    assert_schema_round_trips::<PairwiseFlowNormalOptions>("PairwiseFlowNormalOptions");
    assert_schema_round_trips::<FitOptions>("FitOptions");
    assert_schema_round_trips::<DisFlowParams>("DisFlowParams");
}

/// The values at and just outside `range`'s limits for a number of field
/// type `item`, in the precision the field holds, each with whether it is
/// outside: an inclusive start and one below it, an inclusive end and one
/// above it, and an exclusive end with the one below it.
fn limit_values(item: &FieldType, range: &sfmtool_params::Range) -> Vec<(Value, bool)> {
    let mut out = Vec::new();
    match item {
        FieldType::Integer { min, max } => {
            let int = |limit: &Limit| match *limit {
                Limit::Integer(i) => i,
                Limit::Float(x) => panic!("a float limit {x} on an integer field"),
            };
            if let Some(start) = range.start.as_ref().map(int) {
                out.push((json!(start), false));
                if start > *min {
                    out.push((json!(start - 1), true));
                }
            }
            if let Some(end) = range.end.as_ref().map(int) {
                let (inside, outside) = if range.end_inclusive {
                    (end, end + 1)
                } else {
                    (end - 1, end)
                };
                out.push((json!(inside), false));
                if outside <= *max {
                    out.push((json!(outside), true));
                }
            }
        }
        FieldType::Float { width } => {
            let float = |limit: &Limit| match *limit {
                Limit::Integer(i) => i as f64,
                Limit::Float(x) => x,
            };
            let below = |x: f64| match width {
                FloatWidth::F32 => f64::from((x as f32).next_down()),
                _ => x.next_down(),
            };
            let above = |x: f64| match width {
                FloatWidth::F32 => f64::from((x as f32).next_up()),
                _ => x.next_up(),
            };
            if let Some(start) = range.start.as_ref().map(float) {
                out.push((json!(start), false));
                out.push((json!(below(start)), true));
            }
            if let Some(end) = range.end.as_ref().map(float) {
                if range.end_inclusive {
                    out.push((json!(end), false));
                    out.push((json!(above(end)), true));
                } else {
                    out.push((json!(below(end)), false));
                    out.push((json!(end), true));
                }
            }
        }
        other => panic!("a range on a field of type {other:?}"),
    }
    out
}

/// One value at or just outside a limit of a ranged field.
struct LimitCase {
    /// The field's path from the root.
    path: Vec<&'static str>,
    /// The field's value.
    value: Value,
    /// Whether the value is outside the range.
    outside: bool,
}

/// The limit cases of every field with a range in `schema`, at every depth.
fn limit_cases(schema: &Schema, prefix: &[&'static str]) -> Vec<LimitCase> {
    let mut out = Vec::new();
    for field in &schema.fields {
        let mut path = prefix.to_vec();
        path.push(field.name);
        if let FieldType::Struct(nested) = &field.field_type {
            out.extend(limit_cases(nested, &path));
            continue;
        }
        let Some(range) = &field.range else {
            continue;
        };
        let item = match &field.field_type {
            FieldType::Optional(item) => item.as_ref(),
            item => item,
        };
        for (value, outside) in limit_values(item, range) {
            out.push(LimitCase {
                path: path.clone(),
                value,
                outside,
            });
        }
    }
    out
}

/// `{ "a": { "b": value } }` for the path `["a", "b"]`.
fn nested(path: &[&str], value: Value) -> Value {
    path.iter().rev().fold(value, |inner, key| {
        let mut object = Map::new();
        object.insert((*key).to_owned(), inner);
        Value::Object(object)
    })
}

/// `check` and `Params::check` judge `T`'s default and the limits of every
/// range in its schema alike: both take the default and a value at each
/// limit, and both refuse a value just outside one.
fn assert_ranges_agree<T, E>(name: &str, check: impl Fn(&T) -> Result<(), E>)
where
    T: Params + std::fmt::Debug,
    E: std::fmt::Display,
{
    let default = T::default();
    check(&default).unwrap_or_else(|e| panic!("{name}: the step refuses its default: {e}"));
    Params::check(&default)
        .unwrap_or_else(|e| panic!("{name}: the schema refuses its default: {e}"));
    let cases = limit_cases(&T::schema(), &[]);
    assert!(!cases.is_empty(), "{name}: no ranged field");
    for LimitCase {
        path,
        value,
        outside,
    } in cases
    {
        let mut options = T::default();
        // Sets the value without checking it, as a Rust caller can.
        options
            .update_from_field_value(&nested(&path, value.clone()), &ParamPath::root())
            .unwrap_or_else(|e| panic!("{name}: {path:?} = {value}: {e}"));
        let dotted = path.join(".");
        let taken = (Params::check(&options).is_ok(), check(&options).is_ok());
        assert_eq!(
            taken,
            (!outside, !outside),
            "{name}: {dotted} = {value}, taken by the schema and by the step"
        );
    }
}

#[test]
fn each_range_agrees_with_the_steps_own_check() {
    assert_ranges_agree::<GrownPlaneNormalOptions, _>("GrownPlaneNormalOptions", |o| o.check());
    assert_ranges_agree::<MaskedPlaneNormalOptions, _>("MaskedPlaneNormalOptions", |o| o.check());
    assert_ranges_agree::<PairwiseFlowNormalOptions, _>("PairwiseFlowNormalOptions", |o| o.check());
    // The fit and the flow have no check of their own but their schemas'.
    assert_ranges_agree::<FitOptions, _>("FitOptions", Params::check);
    assert_ranges_agree::<DisFlowParams, _>("DisFlowParams", Params::check);
}

/// The settings keywords of `sfmtool._sfmtool.bench`'s normal steps, from
/// their `#[pyo3(signature = …)]`s in `crates/sfmtool-py/src/bench/`
/// (`normal.rs`, `pairwise_flow_normal.rs` and `masked_plane_normal.rs`),
/// without the arguments that are not settings (`track`, `edited`, `images`,
/// `progress`, and `masked_plane_normal`'s `warm_start`, which is per-track
/// state). A Rust test cannot read a pyo3 signature, so the lists are written
/// here.
#[test]
fn the_wire_names_are_the_python_bindings_keywords() {
    fn names<T: Params>() -> Vec<&'static str> {
        T::schema().fields.iter().map(|field| field.name).collect()
    }
    assert_eq!(names::<GrownPlaneNormalOptions>(), ["resolution"]);
    assert_eq!(names::<PairwiseFlowNormalOptions>(), ["resolution"]);
    assert_eq!(
        names::<MaskedPlaneNormalOptions>(),
        [
            "start",
            "read_half_extents",
            "cell_side",
            "colour_reading",
            "resolution"
        ]
    );
}

/// The variant names of the field at `path` of `schema`, an enum or a
/// tagged variant.
fn variant_names(schema: &Schema, path: &[&str]) -> Vec<&'static str> {
    let (last, groups) = path.split_last().expect("a path");
    let mut schema = schema;
    for group in groups {
        match &schema.field(group).expect("a group").field_type {
            FieldType::Struct(nested) => schema = nested,
            other => panic!("{group} is {other:?}"),
        }
    }
    match &schema.field(last).expect("a field").field_type {
        FieldType::Enum { variants } | FieldType::TaggedVariant { variants } => {
            variants.iter().map(|v| v.name).collect()
        }
        other => panic!("{last} is {other:?}"),
    }
}

#[test]
fn the_variant_names_are_the_words_the_bindings_take() {
    // `parse_start` in the Python binding, and `parse_patch_window` and
    // `localize_keypoints`' `search_strategy` for the localizer's.
    assert_eq!(
        variant_names(&MaskedPlaneNormalOptions::schema(), &["start"]),
        ["grown_plane", "given"]
    );
    let fit = FitOptions::schema();
    assert_eq!(
        variant_names(&fit, &["localize", "window"]),
        ["uniform", "gaussian", "gaussian_disk"]
    );
    assert_eq!(
        variant_names(&fit, &["localize", "search_strategy"]),
        ["exhaustive", "plus_descent"]
    );
    // The sampler's names are `SamplerChoice::name`'s, which the bindings
    // and the command line take.
    assert_eq!(
        variant_names(&fit, &["refine", "sampler"]),
        ["per_view", "bilinear", "bilinear_mip", "anisotropic"]
    );
    for choice in [
        SamplerChoice::per_view(),
        Sampler::Bilinear.into(),
        Sampler::BilinearMip.into(),
        Sampler::Anisotropic.into(),
    ] {
        let value = choice.to_field_value();
        assert_eq!(value["kind"], choice.name(), "{choice:?}");
        let back = SamplerChoice::from_field_value(&value, &ParamPath::root()).expect("read");
        assert_eq!(back, choice);
    }
    let start = MaskedPlaneStart::Given.to_field_value();
    assert_eq!(start, json!("given"));
}
