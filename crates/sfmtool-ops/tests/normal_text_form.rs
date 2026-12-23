// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The text form of the `track_normal` op choice, which `sfm xform
//! --refine-normals` takes, against the JSON form, over every setting of every
//! member. The cases come from the schemas, so a setting added to an op is
//! covered, and one of a field type with no case here fails the test.

use sfmtool_core::bench::{
    FiniteDifferenceOptions, GridPlaneNormalOptions, GrownPlaneNormalOptions,
    MaskedPlaneNormalOptions, PairwiseFlowNormalOptions, TrackNormal,
};
use sfmtool_ops::TrackNormalFamily;
use sfmtool_params::serde_json::{json, Map, Value};
use sfmtool_params::{
    Constraints, FieldType, OpChoice, OpChoiceType, OpFamily, ParamField, ParamPath, Schema,
};

/// One way to set a setting: the pairs of the text form, and the setting's
/// path from the params and its value in the JSON form.
struct Case {
    pairs: Vec<(String, String)>,
    path: Vec<String>,
    value: Value,
    /// Whether it sets a whole group that can be off, so that no text can set
    /// it together with a key under the group.
    whole_group: bool,
}

/// Spellings of a value of `field_type`, each with its JSON value.
fn spellings(field_type: &FieldType, constraints: &Constraints) -> Vec<(String, Value)> {
    let allowed = |x: f64| {
        constraints
            .range
            .is_none_or(|range| range.contains_float(x))
    };
    match field_type {
        FieldType::Bool => [("on", true), ("off", false), ("True", true), ("0", false)]
            .map(|(text, value)| (text.to_owned(), json!(value)))
            .to_vec(),
        FieldType::Integer { min, max } => (0..300)
            .filter(|i| (min..=max).contains(&i))
            .filter(|&i| constraints.range.is_none_or(|r| r.contains_integer(i)))
            .take(2)
            .map(|i| (i.to_string(), json!(i as i64)))
            .collect(),
        FieldType::Float { .. } => {
            let mut out: Vec<(String, Value)> = [0.25, 1.5, 45.0]
                .into_iter()
                .filter(|&x| allowed(x))
                .map(|x| (x.to_string(), json!(x)))
                .collect();
            if constraints.allow_non_finite {
                out.extend(["inf", "-inf", "nan"].map(|x| (x.to_owned(), json!(x))));
            }
            out
        }
        FieldType::Enum { variants } => variants
            .iter()
            .map(|v| (v.name.to_owned(), json!(v.name)))
            .collect(),
        FieldType::Optional(item) => {
            let mut out = spellings(item, constraints);
            out.push(("none".to_owned(), Value::Null));
            out
        }
        FieldType::List(item) => {
            let items = spellings(item, constraints);
            let items: Vec<Value> = items.into_iter().map(|(_, value)| value).collect();
            let list = Value::Array(items);
            vec![(list.to_string(), list), ("[]".to_owned(), json!([]))]
        }
        other => panic!("no spelling here for a {other:?}; add one"),
    }
}

/// The cases of every setting of `schema`, whose keys are under `prefix`.
fn cases(schema: &Schema, prefix: &[String], out: &mut Vec<Case>) {
    for field in &schema.fields {
        let mut path = prefix.to_vec();
        path.push(field.name.to_owned());
        let key = path.join(".");
        let item = match &field.field_type {
            FieldType::Optional(item) => item,
            other => other,
        };
        match item {
            FieldType::Struct(inner) => {
                cases(inner, &path, out);
                if matches!(field.field_type, FieldType::Optional(_)) {
                    for (text, value) in [("none", Value::Null), ("{}", json!({}))] {
                        out.push(Case {
                            pairs: vec![(key.clone(), text.to_owned())],
                            path: path.clone(),
                            value,
                            whole_group: true,
                        });
                    }
                }
            }
            FieldType::TaggedVariant { variants } => {
                for variant in variants {
                    if field.default["kind"] != variant.name {
                        out.push(Case {
                            pairs: vec![(key.clone(), variant.name.to_owned())],
                            path: path.clone(),
                            value: json!({ "kind": variant.name }),
                            whole_group: false,
                        });
                    }
                    for inner in &variant.fields.fields {
                        for (text, value) in spellings(&inner.field_type, &inner.constraints()) {
                            let mut object = Map::new();
                            object.insert("kind".to_owned(), json!(variant.name));
                            object.insert(inner.name.to_owned(), value);
                            out.push(Case {
                                pairs: vec![
                                    (format!("{key}.{}", inner.name), text),
                                    (key.clone(), variant.name.to_owned()),
                                ],
                                path: path.clone(),
                                value: Value::Object(object),
                                whole_group: false,
                            });
                        }
                    }
                }
            }
            _ => {
                for (text, value) in spellings(&field.field_type, &field.constraints()) {
                    out.push(Case {
                        pairs: vec![(key.clone(), text)],
                        path: path.clone(),
                        value,
                        whole_group: false,
                    });
                }
            }
        }
    }
}

/// Puts `value` at `path` in the nested objects of `params`.
fn put(params: &mut Value, path: &[String], value: Value) {
    let slot = path.iter().fold(params, |at, key| &mut at[key.as_str()]);
    *slot = value;
}

/// The value at `path` in `params`.
fn at<'v>(params: &'v Value, path: &[String]) -> &'v Value {
    path.iter().fold(params, |at, key| &at[key.as_str()])
}

fn choice_of(value: &Value) -> OpChoice<TrackNormalFamily> {
    OpChoice::from_field_value(value, &ParamPath::root()).unwrap_or_else(|e| panic!("{value}: {e}"))
}

/// Every setting of the member `id` in every spelling reads as the JSON form
/// of the same setting does, and none is ignored.
///
/// One text sets every setting at once, each to its next spelling, until each
/// has had all of its own, so a few parses cover them all. A group that is
/// turned off or given whole takes no key under it, so its cases are texts of
/// their own.
fn round_trip(family: &OpChoiceType, id: &str) {
    let member = family.member(id).expect("a member");
    let mut all = Vec::new();
    cases(&member.params, &[], &mut all);
    assert!(all.len() > 100, "{id} has {} cases", all.len());
    let (alone, together): (Vec<Case>, Vec<Case>) =
        all.into_iter().partition(|case| case.whole_group);
    let mut by_path = std::collections::BTreeMap::<Vec<String>, Vec<Case>>::new();
    for case in together {
        by_path.entry(case.path.clone()).or_default().push(case);
    }
    let rounds = by_path.values().map(Vec::len).max().unwrap_or(0);
    let mut texts: Vec<Vec<&Case>> = (0..rounds)
        .map(|round| {
            by_path
                .values()
                .filter_map(|cases| cases.get(round))
                .collect()
        })
        .collect();
    texts.extend(alone.iter().map(|case| vec![case]));

    let defaults = member.params.default_value();
    let mut unread: std::collections::BTreeSet<&Vec<String>> =
        texts.iter().flatten().map(|case| &case.path).collect();
    for cases in &texts {
        let mut text = id.to_owned();
        let mut params = json!({});
        for case in cases {
            for (key, value) in &case.pairs {
                text.push_str(&format!(",{key}={value}"));
            }
            put(&mut params, &case.path, case.value.clone());
        }
        let from_text = choice_of(
            &family
                .parse_text(&text)
                .unwrap_or_else(|e| panic!("{text}: {e}")),
        );
        let from_json = choice_of(&json!({ "op": id, "params": params }));
        for case in cases {
            let read = at(from_text.params(), &case.path);
            assert_eq!(
                read,
                at(from_json.params(), &case.path),
                "{id} {:?}",
                case.pairs
            );
            if read != at(&defaults, &case.path) {
                unread.remove(&case.path);
            }
        }
        assert_eq!(from_text, from_json, "{text}");
    }
    assert!(unread.is_empty(), "{id}: {unread:?} changed nothing");
}

#[test]
fn every_setting_of_every_member_reads_the_same_as_text_and_as_json() {
    let family = TrackNormalFamily::choice_type();
    for id in family.ids() {
        round_trip(&family, id);
    }
}

/// The configured op `text` writes.
fn built(text: &str) -> Box<dyn TrackNormal> {
    let value = TrackNormalFamily::choice_type()
        .parse_text(text)
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    TrackNormalFamily::build(&choice_of(&value)).expect("the params fit")
}

/// A member with nothing set is its step at the options struct's defaults,
/// and no text at all is the default member's.
#[test]
fn an_op_named_alone_runs_at_its_options_defaults() {
    let text = |options: &dyn TrackNormal| format!("{options:?}");
    for (id, options) in [
        ("", text(&MaskedPlaneNormalOptions::default())),
        (
            "masked_plane_normal",
            text(&MaskedPlaneNormalOptions::default()),
        ),
        (
            "grown_plane_normal",
            text(&GrownPlaneNormalOptions::default()),
        ),
        (
            "pairwise_flow_normal",
            text(&PairwiseFlowNormalOptions::default()),
        ),
        (
            "grid_plane_normal",
            text(&GridPlaneNormalOptions::default()),
        ),
        (
            "finite_difference_normal",
            text(&FiniteDifferenceOptions::default()),
        ),
    ] {
        assert_eq!(text(&*built(id)), options, "{id}");
    }
}

#[test]
fn a_nested_setting_reaches_the_configured_step() {
    let step = built("grown_plane_normal,weak_turn_deg=20,fit.localize.resolution=32");
    assert_eq!(step.fit().localize.resolution, 32);
    assert_eq!(step.fit().refine.resolution, 24);
    let expected = GrownPlaneNormalOptions {
        weak_turn_deg: 20.0,
        fit: step.fit().clone(),
        ..Default::default()
    };
    assert_eq!(format!("{step:?}"), format!("{expected:?}"));
    assert!(built("colour_reading=on").colour_reading());
    assert!(!built("").colour_reading());
}

/// The groups of settings under `schema`, each with the first key it holds
/// that is no group, and that key's default.
fn groups(schema: &Schema, prefix: &[String], out: &mut Vec<(Vec<String>, String, Value)>) {
    let defaults = schema.default_value();
    for field in &schema.fields {
        let FieldType::Struct(inner) = &field.field_type else {
            continue;
        };
        let path = [prefix, &[field.name.to_owned()]].concat();
        let plain = (inner.fields.iter())
            .find(|f| !matches!(f.field_type, FieldType::Struct(_)))
            .expect("every group has a setting of its own");
        let default = defaults[field.name][plain.name].clone();
        out.push((path.clone(), plain.name.to_owned(), default));
        groups(inner, &path, out);
    }
}

/// `value` under the keys of `path`, the outermost first.
fn under(path: &[String], value: Value) -> Value {
    (path.iter().rev()).fold(value, |inner, key| json!({ key: inner }))
}

/// A group written as JSON gives the settings it holds and no other: the
/// text and the same JSON given as `params` read alike, for each group of
/// each member written empty, with one setting at its default, and through
/// the group it is nested in.
#[test]
fn a_group_written_as_json_gives_only_what_it_holds() {
    let family = TrackNormalFamily::choice_type();
    let mut nested = 0;
    for id in family.ids() {
        let mut all = Vec::new();
        let schema = &family.member(id).expect("a member").params;
        groups(schema, &[], &mut all);
        assert!(!all.is_empty(), "{id}");
        for (path, key, default) in all {
            for held in [json!({}), json!({ key: default })] {
                for outer in 1..=path.len() {
                    let json = under(&path[outer..], held.clone());
                    let text = format!("{id},{}={json}", path[..outer].join("."));
                    let params = under(&path[..outer], json);
                    let from_text =
                        (family.parse_text(&text)).unwrap_or_else(|e| panic!("{text}: {e}"));
                    assert_eq!(from_text["params"], params, "{text}");
                    let from_json = choice_of(&json!({ "op": id, "params": params }));
                    let [a, b] = [choice_of(&from_text), from_json]
                        .map(|c| format!("{:?}", TrackNormalFamily::build(&c)));
                    assert_eq!(a, b, "{text}");
                    nested += usize::from(outer < path.len());
                }
            }
        }
    }
    assert!(nested > 0);
    // An empty group gives nothing, so it runs no stage and conflicts with
    // nothing; a setting in it does both.
    let stage = |text: &str| format!("{:?}", built(text)).contains("always_grown_plane: true");
    assert!(!stage("grown_plane={}"));
    assert!(!stage("start=given,grown_plane={}"));
    assert!(stage(r#"grown_plane={"spot_window":7}"#));
}

/// A step's old name is no op, and the refusal lists the ops.
#[test]
fn an_unknown_op_is_refused_with_the_members() {
    let family = TrackNormalFamily::choice_type();
    for old in [
        "masked_plane",
        "grown_plane",
        "pairwise_flow",
        "finite_difference",
    ] {
        let refused = family.parse_text(old).unwrap_err().to_string();
        assert!(
            refused.starts_with(&format!("`op`: unknown op {old:?}")),
            "{refused}"
        );
        for id in family.ids() {
            assert!(refused.contains(&format!("{id:?}")), "{refused}");
        }
    }
}
