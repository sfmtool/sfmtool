// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The text form of an op choice against its JSON form, over every setting of
//! a family's member whose settings are of every field type, nested two groups
//! deep. The cases come from the schema, so a setting added to it is covered,
//! and one of a field type with no case here fails the test.

use sfmtool_params::serde_json::{json, Map, Value};
use sfmtool_params::{
    Constraints, FieldType, OpChoice, OpChoiceMember, OpChoiceType, OpFamily, ParamField,
    ParamPath, Params, Schema,
};

/// How a tile is weighted.
#[derive(Debug, Clone, PartialEq, Params)]
enum Window {
    /// Every sample the same.
    Uniform,
    /// A Gaussian.
    #[param(good_for = "A sharp centre.")]
    Gaussian {
        /// Its sigma.
        #[param(default = 0.5, range = 0.0..)]
        sigma: f64,
        /// Whether it ends at the tile's circle.
        #[param(default = true)]
        round: bool,
    },
}

/// Where a step starts.
#[derive(Debug, Clone, Copy, PartialEq, Default, Params)]
enum Start {
    /// At the last answer.
    #[default]
    Last,
    /// Where it is told to.
    Given,
}

/// How a tile is read.
#[derive(Debug, Clone, PartialEq, Params)]
struct ReadOptions {
    /// Samples along one side.
    #[param(range = 2..=1024)]
    resolution: u32,
    /// The weights.
    window: Window,
}

impl Default for ReadOptions {
    fn default() -> Self {
        Self {
            resolution: 24,
            window: Window::Uniform,
        }
    }
}

/// How a step fits.
#[derive(Debug, Clone, PartialEq, Params)]
struct FitOptions {
    /// The noise, where it is given.
    #[param(range = 0.0..)]
    sigma_px: Option<f64>,
    /// How its tiles are read.
    read: ReadOptions,
    /// A second pass, off by default.
    again: Option<ReadOptions>,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            sigma_px: None,
            read: ReadOptions {
                resolution: 32,
                ..Default::default()
            },
            again: None,
        }
    }
}

/// A step's settings.
#[derive(Debug, Clone, PartialEq, Params)]
struct StepOptions {
    /// Where it starts.
    start: Start,
    /// How many rounds it runs.
    #[param(range = 1..=255)]
    rounds: u32,
    /// The angle it stops at, or none at infinity.
    #[param(allow_non_finite)]
    bar_deg: f64,
    /// Whether it reads by colour.
    colour: bool,
    /// The radii it tries.
    #[param(range = 0.0..)]
    radii: Vec<f64>,
    /// How it fits.
    fit: FitOptions,
}

impl Default for StepOptions {
    fn default() -> Self {
        Self {
            start: Start::Last,
            rounds: 3,
            bar_deg: 70.0,
            colour: false,
            radii: vec![1.0, 2.0],
            fit: FitOptions::default(),
        }
    }
}

/// A family of one op whose settings are [`StepOptions`].
#[derive(Debug, Clone)]
struct Steps;

impl OpFamily for Steps {
    fn choice_type() -> OpChoiceType {
        OpChoiceType {
            family: "steps",
            default: "step",
            members: vec![OpChoiceMember {
                id: "step",
                label: "Step",
                doc: "A step.",
                good_for: "Steps.",
                params: StepOptions::schema(),
            }],
        }
    }
}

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

fn choice_of(value: &Value) -> OpChoice<Steps> {
    OpChoice::from_field_value(value, &ParamPath::root()).unwrap_or_else(|e| panic!("{value}: {e}"))
}

/// Every setting of the member in every spelling reads as the JSON form
/// of the same setting does, and none is ignored.
///
/// One text sets every setting at once, each to its next spelling, until each
/// has had all of its own, so a few parses cover them all. A group that is
/// turned off or given whole takes no key under it, so its cases are texts of
/// their own.
#[test]
fn every_setting_reads_the_same_as_text_and_as_json() {
    let family = Steps::choice_type();
    let id = "step";
    let member = family.member(id).expect("a member");
    let mut all = Vec::new();
    cases(&member.params, &[], &mut all);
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
/// text and the same JSON given as `params` read alike, for each group
/// written empty, with one setting at its default, and through the group it
/// is nested in.
#[test]
fn a_group_written_as_json_gives_only_what_it_holds() {
    let family = Steps::choice_type();
    let id = "step";
    let mut all = Vec::new();
    let schema = &family.member(id).expect("a member").params;
    groups(schema, &[], &mut all);
    let paths: Vec<String> = all.iter().map(|(path, ..)| path.join(".")).collect();
    assert_eq!(paths, ["fit", "fit.read"]);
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
                assert_eq!(choice_of(&from_text), from_json, "{text}");
            }
        }
    }
}
