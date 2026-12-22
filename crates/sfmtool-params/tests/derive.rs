// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `#[derive(Params)]` on structs, unit enums and tagged variants, used as a
//! crate outside `sfmtool-params` uses it.

use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{FieldType, Limit, Params, ParamsErrorKind, Range};

/// How a sample is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Params)]
enum Sampler {
    /// Bilinear between the four nearest pixels.
    Bilinear,
    /// The nearest pixel.
    Nearest,
    /// A Lanczos kernel.
    #[param(rename = "lanczos3")]
    Lanczos,
}

/// Where a search starts.
#[derive(Debug, Clone, PartialEq, Params)]
enum Start {
    /// At the point's own pixel.
    Here,
    /// At a fixed pixel.
    AtPixel {
        /// Column, px.
        #[param(range = 0.0.., unit = "px")]
        x: f64,
        y: f64,
        /// Not a setting.
        #[param(skip)]
        visits: u32,
    },
    /// On a ring around the point.
    Ring {
        #[param(range = 1..=16, default = 1)]
        count: u8,
        radii: Vec<f32>,
    },
}

/// How a point is localised.
#[derive(Debug, Clone, PartialEq, Params)]
struct LocalizeOptions {
    /// How each view is sampled.
    sampler: Sampler,
    /// Side of the window,
    /// grid px.
    #[param(range = 1..=2048, unit = "px")]
    window: u32,
}

impl Default for LocalizeOptions {
    fn default() -> Self {
        Self {
            sampler: Sampler::Bilinear,
            window: 7,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Params)]
struct FitOptions {
    localize: LocalizeOptions,
    #[param(rename = "max_turn", unit = "deg", quantity = "turn", range = 0.0..=90.0, advanced)]
    max_turn_deg: f64,
    #[param(allow_non_finite, range = 0.0..)]
    guard_sigmas: f64,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            // Differs from `LocalizeOptions::default()`, so a partial
            // `localize` object shows whose default it keeps.
            localize: LocalizeOptions {
                sampler: Sampler::Nearest,
                window: 9,
            },
            max_turn_deg: 30.0,
            guard_sigmas: f64::INFINITY,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Params)]
struct NormalOptions {
    fit: FitOptions,
    /// Weight of each point, from 0 to 1.
    #[param(range = 0..=1, log_scale)]
    weights: Vec<f64>,
    start: Option<Start>,
    starts: Vec<Start>,
    label: String,
    enabled: bool,
    seed: Option<u64>,
    #[param(skip)]
    cache: Vec<u8>,
}

impl Default for NormalOptions {
    fn default() -> Self {
        Self {
            fit: FitOptions::default(),
            weights: vec![0.5],
            start: None,
            starts: Vec::new(),
            label: "normal".to_owned(),
            enabled: true,
            seed: None,
            cache: vec![1, 2, 3],
        }
    }
}

fn full_value() -> NormalOptions {
    NormalOptions {
        fit: FitOptions {
            localize: LocalizeOptions {
                sampler: Sampler::Lanczos,
                window: 31,
            },
            max_turn_deg: 12.5,
            guard_sigmas: 3.0,
        },
        weights: vec![0.25, 1.0],
        start: Some(Start::AtPixel {
            x: 4.5,
            y: -2.0,
            visits: 0,
        }),
        starts: vec![
            Start::Here,
            Start::Ring {
                count: 6,
                radii: vec![1.5, 3.0],
            },
        ],
        label: "a".to_owned(),
        enabled: false,
        seed: Some(42),
        cache: vec![1, 2, 3],
    }
}

fn kind_of(value: Value) -> ParamsErrorKind {
    NormalOptions::from_value(&value)
        .unwrap_err()
        .kind()
        .clone()
}

fn error_of(value: Value) -> String {
    NormalOptions::from_value(&value).unwrap_err().to_string()
}

#[test]
fn a_value_round_trips_through_json() {
    let options = full_value();
    let value = options.to_value();
    assert_eq!(
        value,
        json!({
            "fit": {
                "localize": { "sampler": "lanczos3", "window": 31 },
                "max_turn": 12.5,
                "guard_sigmas": 3.0,
            },
            "weights": [0.25, 1.0],
            "start": { "kind": "at_pixel", "x": 4.5, "y": -2.0 },
            "starts": [{ "kind": "here" }, { "kind": "ring", "count": 6, "radii": [1.5, 3.0] }],
            "label": "a",
            "enabled": false,
            "seed": 42,
        })
    );
    assert_eq!(NormalOptions::from_value(&value), Ok(options));
    // The default, with its infinite guard written as a string.
    let default = NormalOptions::default();
    assert_eq!(default.to_value()["fit"]["guard_sigmas"], json!("inf"));
    assert_eq!(NormalOptions::from_value(&default.to_value()), Ok(default));
}

#[test]
fn a_missing_key_keeps_the_default() {
    let options = NormalOptions::from_value(&json!({ "label": "b" })).unwrap();
    assert_eq!(
        options,
        NormalOptions {
            label: "b".to_owned(),
            ..NormalOptions::default()
        }
    );
    // A partial nested object changes only the keys it names, and keeps the
    // enclosing struct's default for the rest rather than the nested type's.
    let options =
        NormalOptions::from_value(&json!({ "fit": { "localize": { "window": 5 } } })).unwrap();
    assert_eq!(options.fit.localize.window, 5);
    assert_eq!(options.fit.localize.sampler, Sampler::Nearest);
    assert_eq!(options.fit.max_turn_deg, 30.0);
}

#[test]
fn a_missing_variant_field_takes_its_default() {
    let options =
        NormalOptions::from_value(&json!({ "start": { "kind": "at_pixel", "x": 1.0 } })).unwrap();
    assert_eq!(
        options.start,
        Some(Start::AtPixel {
            x: 1.0,
            y: 0.0,
            visits: 0
        })
    );
    // The schema states that default.
    let FieldType::TaggedVariant { variants } = Start::field_type_of() else {
        panic!("expected a tagged variant");
    };
    let defaults: Vec<(&str, Value)> = variants[2]
        .fields
        .fields
        .iter()
        .map(|f| (f.name, f.default.clone()))
        .collect();
    // `count` takes its `default = 1`, `radii` its type's `Default`.
    assert_eq!(defaults, [("count", json!(1)), ("radii", json!([]))]);
    let options = NormalOptions::from_value(&json!({ "start": { "kind": "ring" } })).unwrap();
    assert_eq!(
        options.start,
        Some(Start::Ring {
            count: 1,
            radii: vec![]
        })
    );
}

#[test]
fn every_test_struct_s_defaults_fit_their_fields() {
    assert_eq!(NormalOptions::schema().check_defaults(), Ok(()));
    assert_eq!(FitOptions::schema().check_defaults(), Ok(()));
    assert_eq!(LocalizeOptions::schema().check_defaults(), Ok(()));
    assert_eq!(SmallOptions::schema().check_defaults(), Ok(()));
    assert_eq!(Inner::schema().check_defaults(), Ok(()));
    assert_eq!(Middle::schema().check_defaults(), Ok(()));
    assert_eq!(Outer::schema().check_defaults(), Ok(()));
}

#[test]
fn skipped_fields_are_not_settings() {
    let value = NormalOptions::default().to_value();
    assert!(value.get("cache").is_none());
    assert!(NormalOptions::schema().field("cache").is_none());
    assert_eq!(
        kind_of(json!({ "cache": [] })),
        ParamsErrorKind::UnknownKey {
            known: vec!["fit", "weights", "start", "starts", "label", "enabled", "seed"],
        }
    );
    // A skipped field of a variant is not written and takes its default.
    let start = Start::AtPixel {
        x: 1.0,
        y: 2.0,
        visits: 9,
    };
    let options = NormalOptions {
        start: Some(start),
        ..NormalOptions::default()
    };
    let back = NormalOptions::from_value(&options.to_value()).unwrap();
    assert_eq!(
        back.start,
        Some(Start::AtPixel {
            x: 1.0,
            y: 2.0,
            visits: 0
        })
    );
}

#[test]
fn errors_name_the_field_by_its_path() {
    assert_eq!(
        error_of(json!({ "fit": { "localize": { "sampler": "cubic" } } })),
        "`fit.localize.sampler`: unknown variant \"cubic\"; expected \"bilinear\", \"nearest\" or \"lanczos3\""
    );
    assert_eq!(
        error_of(json!({ "fit": { "localize": { "window": 0 } } })),
        "`fit.localize.window`: 0 is outside the range 1..=2048"
    );
    assert_eq!(
        error_of(json!({ "fit": { "max_turn_deg": 1.0 } })),
        "`fit.max_turn_deg`: unknown key; the keys here are `localize`, `max_turn`, `guard_sigmas`"
    );
    assert_eq!(
        error_of(json!({ "fit": { "max_turn": "far" } })),
        "`fit.max_turn`: expected a number, got the string \"far\""
    );
    assert_eq!(
        error_of(json!({ "fit": { "max_turn": "inf" } })),
        "`fit.max_turn`: inf is not finite, and this field takes only finite numbers"
    );
    assert_eq!(
        error_of(json!({ "weights": [0.5, 1.5] })),
        "`weights[1]`: 1.5 is outside the range 0.0..=1.0"
    );
    assert_eq!(
        error_of(json!({ "fit": { "localize": { "window": 1.5 } } })),
        "`fit.localize.window`: expected an integer, got the number 1.5"
    );
    assert_eq!(
        error_of(json!({ "seed": -1 })),
        "`seed`: -1 is outside the range 0..=18446744073709551615"
    );
    assert_eq!(
        error_of(json!({ "starts": [{ "kind": "here" }, { "count": 2 }] })),
        "`starts[1]`: missing \"kind\", which names the variant: \"here\", \"at_pixel\" or \"ring\""
    );
    assert_eq!(
        error_of(json!({ "start": { "kind": "spiral" } })),
        "`start.kind`: unknown variant \"spiral\"; expected \"here\", \"at_pixel\" or \"ring\""
    );
    assert_eq!(
        error_of(json!({ "start": { "kind": 3 } })),
        "`start.kind`: expected a string, one of \"here\", \"at_pixel\" or \"ring\", got the number 3"
    );
    assert_eq!(
        error_of(json!({ "start": { "kind": "at_pixel", "x": -1.0, "y": 0.0 } })),
        "`start.x`: -1.0 is outside the range 0.0.."
    );
    assert_eq!(
        error_of(json!({ "start": { "kind": "here", "x": 1.0 } })),
        "`start.x`: unknown key; the keys here are `kind`"
    );
    assert_eq!(
        error_of(json!({ "starts": [{ "kind": "ring", "count": 17, "radii": [] }] })),
        "`starts[0].count`: 17 is outside the range 1..=16"
    );
    assert_eq!(
        error_of(json!([])),
        "the settings value: expected an object, got a list"
    );
}

#[test]
fn check_validates_a_value_built_in_rust() {
    assert_eq!(full_value().check(), Ok(()));
    let mut options = full_value();
    options.fit.max_turn_deg = f64::NAN;
    let err = options.check().unwrap_err();
    assert_eq!(err.path().to_string(), "fit.max_turn");
    assert!(matches!(err.kind(), ParamsErrorKind::NotFinite { .. }));

    let mut options = full_value();
    options.starts.push(Start::Ring {
        count: 0,
        radii: vec![],
    });
    assert_eq!(
        options.check().unwrap_err().to_string(),
        "`starts[2].count`: 0 is outside the range 1..=16"
    );
}

#[test]
fn the_schema_carries_docs_attributes_and_defaults() {
    let schema = FitOptions::schema();
    let names: Vec<&str> = schema.fields.iter().map(|f| f.name).collect();
    assert_eq!(names, ["localize", "max_turn", "guard_sigmas"]);

    let max_turn = schema.field("max_turn").unwrap();
    assert_eq!(max_turn.unit, Some("deg"));
    assert_eq!(max_turn.quantity, Some("turn"));
    assert!(max_turn.advanced);
    assert!(!max_turn.log_scale);
    assert_eq!(max_turn.default, json!(30.0));
    assert_eq!(
        max_turn.range,
        Some(Range {
            start: Some(Limit::Float(0.0)),
            end: Some(Limit::Float(90.0)),
            end_inclusive: true,
        })
    );
    assert!(schema.field("guard_sigmas").unwrap().allow_non_finite);

    // The default of a nested struct is the enclosing struct's.
    let localize = schema.field("localize").unwrap();
    assert_eq!(
        localize.default,
        json!({ "sampler": "nearest", "window": 9 })
    );
    let FieldType::Struct(inner) = &localize.field_type else {
        panic!("expected a struct, got {:?}", localize.field_type);
    };
    let window = inner.field("window").unwrap();
    assert_eq!(window.doc, "Side of the window,\ngrid px.");
    assert_eq!(
        window.field_type,
        FieldType::Integer {
            min: 0,
            max: u32::MAX as i128
        }
    );
    // An integer literal on a float field gives a float limit.
    let weights = NormalOptions::schema();
    let weights = weights.field("weights").unwrap();
    assert!(weights.log_scale);
    assert_eq!(weights.doc, "Weight of each point, from 0 to 1.");
    assert_eq!(
        weights.range,
        Some(Range {
            start: Some(Limit::Float(0.0)),
            end: Some(Limit::Float(1.0)),
            end_inclusive: true,
        })
    );

    let FieldType::Enum { variants } = Sampler::field_type_of() else {
        panic!("expected an enum");
    };
    let named: Vec<(&str, &str)> = variants.iter().map(|v| (v.name, v.doc)).collect();
    assert_eq!(
        named,
        [
            ("bilinear", "Bilinear between the four nearest pixels."),
            ("nearest", "The nearest pixel."),
            ("lanczos3", "A Lanczos kernel."),
        ]
    );
}

/// The field type of `T`, named through the trait so the test reads as a
/// caller's code does.
trait FieldTypeOf {
    fn field_type_of() -> FieldType;
}

impl<T: sfmtool_params::ParamField> FieldTypeOf for T {
    fn field_type_of() -> FieldType {
        T::field_type()
    }
}

/// A small struct for the JSON Schema test.
#[derive(Debug, Clone, PartialEq, Params)]
struct SmallOptions {
    /// Side of the window, px.
    #[param(range = 1..=64)]
    window: u8,
    #[param(range = 0.0..1.0, allow_non_finite)]
    gate: f32,
    sampler: Sampler,
    radii: Option<Vec<f64>>,
    start: Start,
}

impl Default for SmallOptions {
    fn default() -> Self {
        Self {
            window: 7,
            gate: f32::NEG_INFINITY,
            sampler: Sampler::Bilinear,
            radii: None,
            start: Start::Here,
        }
    }
}

#[test]
fn the_json_schema_of_a_small_struct() {
    let expected = json!({
        "type": "object",
        "properties": {
            "window": {
                "type": "integer",
                "minimum": 1,
                "maximum": 64,
                "description": "Side of the window, px.",
                "default": 7,
            },
            "gate": {
                "oneOf": [
                    { "type": "number", "minimum": 0.0, "exclusiveMaximum": 1.0 },
                    { "type": "string", "enum": ["inf", "-inf", "nan"] },
                ],
                "default": "-inf",
            },
            "sampler": {
                "type": "string",
                "enum": ["bilinear", "nearest", "lanczos3"],
                "default": "bilinear",
            },
            "radii": {
                "oneOf": [
                    { "type": "array", "items": { "type": "number" } },
                    { "type": "null" },
                ],
                "default": null,
            },
            "start": {
                "oneOf": [
                    {
                        "type": "object",
                        "properties": { "kind": { "const": "here" } },
                        "additionalProperties": false,
                        "required": ["kind"],
                        "description": "At the point's own pixel.",
                    },
                    {
                        "type": "object",
                        "properties": {
                            "kind": { "const": "at_pixel" },
                            "x": {
                                "type": "number",
                                "minimum": 0.0,
                                "description": "Column, px.",
                                "default": 0.0,
                            },
                            "y": { "type": "number", "default": 0.0 },
                        },
                        "additionalProperties": false,
                        "required": ["kind"],
                        "description": "At a fixed pixel.",
                    },
                    {
                        "type": "object",
                        "properties": {
                            "kind": { "const": "ring" },
                            "count": { "type": "integer", "minimum": 1, "maximum": 16, "default": 1 },
                            "radii": { "type": "array", "items": { "type": "number" }, "default": [] },
                        },
                        "additionalProperties": false,
                        "required": ["kind"],
                        "description": "On a ring around the point.",
                    },
                ],
                "default": { "kind": "here" },
            },
        },
        "additionalProperties": false,
    });
    let schema = SmallOptions::schema().to_json_schema();
    assert_eq!(schema, expected);
    // Declaration order is kept, which `==` on objects does not check.
    let keys: Vec<&String> = schema["properties"].as_object().unwrap().keys().collect();
    assert_eq!(keys, ["window", "gate", "sampler", "radii", "start"]);
}

#[test]
fn the_full_json_lists_every_attribute() {
    let json = FitOptions::schema().to_json();
    assert_eq!(
        json[1],
        json!({
            "name": "max_turn",
            "label": "Max turn",
            "doc": "",
            "type": { "type": "float", "width": "f64" },
            "default": 30.0,
            "unit": "deg",
            "quantity": "turn",
            "range": { "start": 0.0, "end": 90.0, "end_inclusive": true },
            "allow_non_finite": false,
            "log_scale": false,
            "advanced": true,
        })
    );
    assert_eq!(json[0]["type"]["type"], json!("struct"));
    assert_eq!(
        json[0]["type"]["fields"][0]["type"]["variants"][2],
        json!({ "name": "lanczos3", "label": "Lanczos3", "doc": "A Lanczos kernel." })
    );
}

#[derive(Debug, Clone, PartialEq, Params)]
struct Inner {
    a: u32,
    b: u32,
}

impl Default for Inner {
    fn default() -> Self {
        Self { a: 1, b: 2 }
    }
}

#[derive(Debug, Clone, PartialEq, Params)]
struct Middle {
    inner: Inner,
    c: u32,
}

impl Default for Middle {
    fn default() -> Self {
        Self {
            inner: Inner { a: 5, b: 2 },
            c: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Params)]
struct Outer {
    middle: Middle,
    maybe: Option<Inner>,
    many: Vec<Inner>,
}

impl Default for Outer {
    fn default() -> Self {
        Self {
            middle: Middle {
                inner: Inner { a: 7, b: 8 },
                c: 9,
            },
            maybe: Some(Inner { a: 50, b: 60 }),
            many: vec![Inner { a: 70, b: 80 }],
        }
    }
}

/// The schema's nested field `path` (one name per level of `Struct`).
fn nested_field(schema: &sfmtool_params::Schema, path: &[&str]) -> sfmtool_params::Field {
    let mut field = schema.field(path[0]).unwrap().clone();
    for name in &path[1..] {
        let FieldType::Struct(inner) = &field.field_type else {
            panic!("expected a struct at {name}, got {:?}", field.field_type);
        };
        field = inner.field(name).unwrap().clone();
    }
    field
}

#[test]
fn a_nested_struct_s_defaults_are_the_enclosing_struct_s() {
    // One level: Middle's default `inner` has a = 5, Inner's own a = 1.
    let middle = Middle::from_value(&json!({ "inner": {} })).unwrap();
    assert_eq!(middle.inner.a, 5);
    let schema = Middle::schema();
    assert_eq!(nested_field(&schema, &["inner", "a"]).default, json!(5));
    let json_schema = schema.to_json_schema();
    assert_eq!(
        json_schema["properties"]["inner"]["properties"]["a"]["default"],
        json!(5)
    );

    // Two levels: Outer's default sets middle.inner to a = 7, b = 8.
    let outer = Outer::from_value(&json!({ "middle": { "inner": {} } })).unwrap();
    assert_eq!((outer.middle.inner.a, outer.middle.inner.b), (7, 8));
    let schema = Outer::schema();
    assert_eq!(nested_field(&schema, &["middle", "c"]).default, json!(9));
    assert_eq!(
        nested_field(&schema, &["middle", "inner", "a"]).default,
        json!(7)
    );
    assert_eq!(
        schema.to_json_schema()["properties"]["middle"]["properties"]["inner"]["properties"]["b"]
            ["default"],
        json!(8)
    );
}

#[test]
fn a_struct_under_an_option_or_a_list_keeps_its_own_defaults() {
    // `from_value` builds these from `Inner::default()`, a = 1, b = 2, not
    // from the enclosing default's 50 and 70.
    let outer = Outer::from_value(&json!({ "maybe": { "a": 4 }, "many": [{ "b": 6 }] })).unwrap();
    assert_eq!(outer.maybe, Some(Inner { a: 4, b: 2 }));
    assert_eq!(outer.many, vec![Inner { a: 1, b: 6 }]);

    let json_schema = Outer::schema().to_json_schema();
    let maybe = &json_schema["properties"]["maybe"];
    assert_eq!(maybe["default"], json!({ "a": 50, "b": 60 }));
    assert_eq!(maybe["oneOf"][0]["properties"]["b"]["default"], json!(2));
    let many = &json_schema["properties"]["many"];
    assert_eq!(many["default"], json!([{ "a": 70, "b": 80 }]));
    assert_eq!(many["items"]["properties"]["a"]["default"], json!(1));
}
