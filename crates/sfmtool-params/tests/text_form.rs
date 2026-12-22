// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The text form of a settings value: each field type's spelling, what is
//! refused and at which key, and the description that lists the settings; and
//! the shorter forms of a JSON Schema.

use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{
    brief_descriptions, share_repeated_schemas, without_descriptions, FieldType, OpChoice,
    OpChoiceMember, OpChoiceType, OpFamily, Params, ParamsErrorKind,
};

/// How a tile is weighted.
#[derive(Debug, Clone, PartialEq, Params)]
enum Window {
    /// Every sample the same.
    Uniform,
    /// A Gaussian.
    Gaussian {
        /// Its sigma. In samples.
        #[param(default = 0.5, range = 0.0..)]
        sigma: f64,
        #[param(default = true)]
        round: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Params)]
enum Acceptance {
    #[default]
    Zncc,
    None,
}

/// A part of the settings.
#[derive(Debug, Clone, PartialEq, Params)]
struct PartOptions {
    /// Side, see [`Self::weight`]. The default is 7.
    #[param(range = 1..=64, unit = "px")]
    side: u32,
    weight: f32,
    window: Window,
}

impl Default for PartOptions {
    fn default() -> Self {
        Self {
            side: 7,
            weight: 0.25,
            window: Window::Gaussian {
                sigma: 0.75,
                round: false,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Params)]
struct AllOptions {
    on: bool,
    name: String,
    acceptance: Acceptance,
    #[param(allow_non_finite)]
    bar: f64,
    count: Option<u32>,
    label: Option<String>,
    radii: Vec<f64>,
    part: PartOptions,
    extra: Option<PartOptions>,
    outer: Option<PartOptions>,
    parts: Vec<PartOptions>,
    maybe_window: Option<Window>,
    step: OpChoice<Steps>,
}

impl Default for AllOptions {
    fn default() -> Self {
        Self {
            on: true,
            name: "a".into(),
            acceptance: Acceptance::Zncc,
            bar: 1.0,
            count: Some(3),
            label: None,
            radii: vec![1.0],
            part: PartOptions::default(),
            extra: None,
            outer: Some(PartOptions {
                side: 9,
                ..Default::default()
            }),
            parts: vec![],
            maybe_window: None,
            step: OpChoice::default(),
        }
    }
}

/// A family of two members, the second the default.
#[derive(Debug, Clone)]
struct Steps;

impl OpFamily for Steps {
    fn choice_type() -> OpChoiceType {
        let member = |id| OpChoiceMember {
            id,
            label: id,
            doc: "A step.",
            params: PartOptions::schema(),
        };
        OpChoiceType {
            family: "steps",
            default: "flow",
            members: vec![member("grow"), member("flow")],
        }
    }
}

/// The settings `text` writes, read as the struct.
fn parsed(text: &str) -> AllOptions {
    let value = AllOptions::schema()
        .parse_text(text)
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    AllOptions::from_value(&value).unwrap_or_else(|e| panic!("{text}: {e}"))
}

/// What reading `text` is refused with.
fn refusal(text: &str) -> String {
    match AllOptions::schema().parse_text(text) {
        Ok(value) => panic!("{text} gave {value}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn each_field_type_is_read_in_its_own_spelling() {
    let d = AllOptions::default;
    let part = PartOptions::default;
    assert_eq!(parsed(""), d());
    assert_eq!(parsed(" , on = Off ,"), AllOptions { on: false, ..d() });
    for word in ["on", "true", "YES", "1"] {
        assert_eq!(parsed(&format!("on={word}")), d());
    }
    assert_eq!(
        parsed(r#"name="b, [c]",acceptance=none"#),
        AllOptions {
            name: "b, [c]".into(),
            acceptance: Acceptance::None,
            ..d()
        }
    );
    for (word, value) in [
        ("inf", f64::INFINITY),
        ("-inf", -f64::INFINITY),
        ("2e-1", 0.2),
    ] {
        assert_eq!(parsed(&format!("bar={word}")).bar, value);
    }
    assert!(parsed("bar=nan").bar.is_nan());
    assert_eq!(parsed("count=none").count, None);
    assert_eq!(parsed("count=2e1").count, Some(20));
    // `none` clears an optional string, and in quotes is one.
    assert_eq!(parsed("label=none").label, None);
    assert_eq!(parsed(r#"label="none""#).label, Some("none".into()));
    assert_eq!(parsed("radii=[0.5, 2],on=off").radii, [0.5, 2.0]);
    assert_eq!(parsed("radii=[]").radii, [0.0; 0]);
    assert_eq!(
        parsed(r#"parts=[{"side":3},{}]"#).parts,
        [PartOptions { side: 3, ..part() }, part()]
    );
    assert_eq!(parsed("part.weight=0.5,part.side=2").part.side, 2);
}

/// A tagged variant is named by its variant, and its fields by their keys,
/// in either order. A field written alone keeps the default's variant and its
/// other fields.
#[test]
fn a_variant_is_selected_and_its_fields_set_in_any_order() {
    let window = |text: &str| parsed(text).part.window;
    let gaussian = |sigma, round| Window::Gaussian { sigma, round };
    assert_eq!(window("part.window=uniform"), Window::Uniform);
    assert_eq!(window("part.window.sigma=2"), gaussian(2.0, false));
    for text in [
        "part.window=gaussian,part.window.round=on",
        "part.window.round=on,part.window=gaussian",
        "part.window.round=on,part.window.kind=gaussian",
    ] {
        assert_eq!(window(text), gaussian(0.75, true), "{text}");
    }
    assert_eq!(
        window(r#"part.window={"kind":"gaussian"}"#),
        gaussian(0.5, true)
    );
    assert_eq!(
        parsed("maybe_window.sigma=3,maybe_window=gaussian").maybe_window,
        Some(gaussian(3.0, true))
    );
    assert_eq!(
        refusal("part.window.sigma=2,part.window=uniform"),
        "`part.window.sigma`: unknown key; the keys here are `kind`"
    );
}

/// An optional group is turned off by `none` and on by a key inside it.
#[test]
fn an_optional_group_is_turned_off_and_on() {
    assert_eq!(parsed("outer=none").outer, None);
    assert_eq!(parsed("outer.weight=1").outer.unwrap().side, 9);
    assert_eq!(
        parsed("extra.side=2").extra,
        Some(PartOptions {
            side: 2,
            ..Default::default()
        })
    );
    assert_eq!(parsed("extra={}").extra, Some(PartOptions::default()));
    assert_eq!(
        refusal("outer.side=2,outer=none"),
        "`outer.side`: `outer` is set to none, so no key under it is taken"
    );
}

/// An op choice inside a settings value is named by its op, its params under
/// `params`; one that is the whole text puts the op in front.
#[test]
fn an_op_choice_takes_its_op_and_its_params() {
    let step = parsed("step.params.side=4,step=grow").step;
    assert_eq!((step.op(), &step.params()["side"]), ("grow", &json!(4)));
    assert_eq!(parsed("step.op=grow").step.op(), "grow");

    let choice = Steps::choice_type();
    let read = |text: &str| choice.parse_text(text);
    let defaults = PartOptions::default().to_value();
    assert_eq!(
        read("").unwrap(),
        json!({ "op": "flow", "params": defaults })
    );
    assert_eq!(read("grow").unwrap()["op"], "grow");
    let given = read("grow,window.sigma=1,side=3").unwrap();
    assert_eq!(given["op"], "grow");
    assert_eq!(given["params"]["window"]["sigma"], json!(1.0));
    let default_op = read("side=3").unwrap();
    assert_eq!(default_op["op"], "flow");
    assert_eq!(default_op["params"]["side"], json!(3));
    assert_eq!(
        read("walk,side=3").unwrap_err().to_string(),
        "`op`: unknown op \"walk\"; expected \"grow\" or \"flow\""
    );
    assert_eq!(
        read("grow,sides=3").unwrap_err().to_string(),
        "`sides`: unknown key; the keys here are `side`, `weight`, `window`"
    );
}

#[test]
fn what_does_not_fit_is_refused_at_its_key() {
    for (text, why) in [
        (
            "on=maybe",
            "`on`: expected on or off, got the string \"maybe\"",
        ),
        ("bar=wide", "`bar`: expected a number"),
        ("bar=1e999", "`bar`: expected a number"),
        ("part.weight=inf", "`part.weight`: inf is not finite"),
        ("count=2.5", "`count`: expected an integer"),
        ("count=-1", "`count`: -1 is outside the range"),
        ("count=99999999999999999999999", "`count`: "),
        (
            "part.side=65",
            "`part.side`: 65 is outside the range 1..=64",
        ),
        ("part.window.sigma=-1", "`part.window.sigma`: "),
        ("acceptance=some", "`acceptance`: unknown variant \"some\""),
        (
            "part.window=disk",
            "`part.window.kind`: unknown variant \"disk\"",
        ),
        ("part=3", "`part`: a group of settings"),
        (
            "part.sides=3",
            "`part.sides`: unknown key; the keys here are `side`",
        ),
        ("on.off=3", "`on.off`: "),
        ("radii=1", "`radii`: a list is written [A,B,…], got \"1\""),
        ("radii=[1", "`radii`: not valid JSON"),
        (
            "radii=[1]2",
            "`radii`: the value goes on after its JSON ends, at \"2\"",
        ),
        ("radii=[1,\"x\"]", "`radii[1]`: expected a number"),
        ("on=off,on=on", "`on`: given twice"),
        ("on", "`on`: no value; a setting is written KEY=VALUE"),
        ("on=", "`on`: no value; a setting is written KEY=VALUE"),
        ("=3", "``: not a key"),
        ("part..side=3", "`part..side`: not a key"),
        (
            "part={\"side\":3},part.side=4",
            "`part.side`: `part` is given a whole value, so no key under it is taken",
        ),
    ] {
        let got = refusal(text);
        assert!(got.starts_with(why), "{text}: {got}");
    }
    let e = AllOptions::schema().parse_text("on=on,on=on").unwrap_err();
    assert!(matches!(e.kind(), ParamsErrorKind::BadText { .. }));
}

/// Every setting is listed with its default in the text form, so the listed
/// pairs, a line per key, read back as the defaults.
#[test]
fn the_description_lists_every_setting_at_its_default() {
    let text = PartOptions::schema().describe_text();
    assert_eq!(
        text,
        "side=7  (integer, 1..=64, px)\n    Side, see `weight`. The default is 7.\n\
         weight=0.25  (number)\n\
         window=gaussian  (uniform|gaussian)\n\
         window.sigma=0.75  (number, 0.0..; with window=gaussian)\n    \
         Its sigma. In samples.\n\
         window.round=off  (on|off; with window=gaussian)\n"
    );
    let text = AllOptions::schema().describe_text();
    let pairs: Vec<&str> = text
        .lines()
        .filter(|line| !line.starts_with(' '))
        .filter_map(|line| line.split("  (").next())
        // A group that is off lists its keys at the defaults they would have.
        .filter(|pair| !pair.starts_with("extra.") && !pair.starts_with("maybe_window."))
        .collect();
    assert!(pairs.contains(&"outer.side=9"), "{text}");
    // `outer={}` stands for the group; its keys follow it.
    let pairs: Vec<&str> = pairs.into_iter().filter(|p| *p != "outer={}").collect();
    assert_eq!(parsed(&pairs.join(",")), AllOptions::default());
}

/// Replaces each `$ref` in `schema` by the definition it names.
fn resolved(schema: &Value, defs: &Value) -> Value {
    match schema {
        Value::Object(map) => {
            let mut out = sfmtool_params::serde_json::Map::new();
            for (key, value) in map {
                match (key.as_str(), value) {
                    ("$ref", Value::String(name)) => {
                        let name = name.strip_prefix("#/$defs/").expect("a definition");
                        let Value::Object(body) = resolved(&defs[name], defs) else {
                            panic!("{name} is not defined");
                        };
                        out.extend(body);
                    }
                    ("$defs", _) => {}
                    _ => {
                        out.insert(key.clone(), resolved(value, defs));
                    }
                }
            }
            Value::Object(out)
        }
        Value::Array(items) => items.iter().map(|item| resolved(item, defs)).collect(),
        other => other.clone(),
    }
}

/// Shared parts are written once and lose nothing: with each reference
/// replaced by its definition the schema is what it was.
#[test]
fn shared_schemas_say_what_the_whole_schema_says() {
    let whole = AllOptions::schema().to_json_schema();
    let shared = share_repeated_schemas(&whole);
    assert!(shared.to_string().len() < whole.to_string().len() * 2 / 3);
    let defs = shared["$defs"].as_object().expect("the parts are shared");
    // The op's `params` are the struct `part` holds, and `extra` and `outer`
    // the same optional group.
    let names: Vec<&String> = defs.keys().collect();
    assert_eq!(names, ["part", "window", "extra"]);
    assert_eq!(shared["properties"]["part"]["$ref"], "#/$defs/part");
    assert_eq!(resolved(&shared, &shared["$defs"]), whole);

    let small = json!({ "type": "object", "properties": { "a": { "type": "integer" } } });
    assert_eq!(share_repeated_schemas(&small), small);
    let choice = FieldType::OpChoice(Steps::choice_type()).to_json_schema();
    assert_eq!(choice["oneOf"][1]["properties"]["op"]["const"], "flow");
}

#[test]
fn descriptions_are_cut_to_a_sentence_or_left_out() {
    let whole = PartOptions::schema().to_json_schema();
    let brief = brief_descriptions(&whole);
    let side = &brief["properties"]["side"];
    assert_eq!(side["description"], "Side, see `weight`.");
    assert_eq!(side["maximum"], json!(64));
    let sigma = &brief["properties"]["window"]["oneOf"][1]["properties"]["sigma"];
    assert_eq!(sigma["description"], "Its sigma.");
    let bare = without_descriptions(&whole);
    assert!(!bare.to_string().contains("\"description\""));
    assert_eq!(without_descriptions(&brief), bare);
    // A setting that is called `description` is not one.
    let named = json!({ "properties": { "description": { "type": "string" } } });
    assert_eq!(without_descriptions(&named), named);
}
