// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The sheet model on schemas built by hand, for what the derive never
//! writes: a condition naming a sibling that does not exist.

use serde_json::{json, Value};

use crate::{
    apply_edit, Edit, Field, FieldType, FloatWidth, Limit, ParamPath, Range, RowContent, Schema,
    Sheet, ShowIf, Variant,
};

fn field(name: &'static str, field_type: FieldType, default: Value) -> Field {
    Field {
        name,
        label: name,
        doc: "",
        field_type,
        default,
        unit: None,
        quantity: None,
        range: None,
        allow_non_finite: false,
        log_scale: false,
        advanced: false,
        show_if: None,
    }
}

fn variant(name: &'static str, fields: Vec<Field>) -> Variant {
    Variant {
        name,
        label: name,
        doc: "",
        good_for: "",
        fields: Schema { fields },
    }
}

#[test]
fn check_conditions_refuses_a_missing_sibling() {
    let mut shown = field("b", FieldType::Bool, json!(false));
    shown.show_if = Some(ShowIf {
        field: &["missing"],
        equals: None,
    });
    let schema = Schema {
        fields: vec![field("a", FieldType::Bool, json!(true)), shown],
    };
    let error = schema.check_conditions().unwrap_err();
    assert_eq!(error.path().to_string(), "b");
    assert_eq!(error.reason(), "`missing`: `missing` is not a field");
    // Naming the sibling that exists passes.
    let mut schema = schema;
    schema.fields[1].show_if = Some(ShowIf {
        field: &["a"],
        equals: None,
    });
    assert_eq!(schema.check_conditions(), Ok(()));
    // A condition on the field itself is refused too.
    schema.fields[1].show_if = Some(ShowIf {
        field: &["b"],
        equals: None,
    });
    assert_eq!(
        schema.check_conditions().unwrap_err().reason(),
        "the condition names the field it is on"
    );
}

#[test]
fn a_condition_inside_a_variant_reads_the_variant_s_fields() {
    let mut shown = field(
        "x",
        FieldType::Float {
            width: FloatWidth::F64,
        },
        json!(0.0),
    );
    shown.show_if = Some(ShowIf {
        field: &["on"],
        equals: None,
    });
    let tagged = FieldType::TaggedVariant {
        variants: vec![
            variant("off", vec![]),
            variant(
                "at",
                vec![field("on", FieldType::Bool, json!(false)), shown],
            ),
        ],
    };
    let schema = Schema {
        fields: vec![field(
            "start",
            tagged,
            json!({ "kind": "at", "on": false, "x": 0.0 }),
        )],
    };
    assert_eq!(schema.check_conditions(), Ok(()));
    let hidden = |value: Value| {
        let sheet = Sheet::build(&schema, &json!({ "start": value }));
        let RowContent::Variant { fields, .. } = &sheet.root.rows[0].content else {
            panic!("expected a variant row");
        };
        fields.rows[1].hidden
    };
    assert!(hidden(json!({ "kind": "at", "on": false, "x": 1.0 })));
    assert!(!hidden(json!({ "kind": "at", "on": true, "x": 1.0 })));
}

#[test]
fn each_field_type_has_a_default_value() {
    let enum_type = FieldType::Enum {
        variants: vec![variant("first", vec![]), variant("second", vec![])],
    };
    let cases = [
        (FieldType::Bool, json!(false)),
        (FieldType::Integer { min: 0, max: 255 }, json!(0)),
        (FieldType::Integer { min: 5, max: 9 }, json!(5)),
        (
            FieldType::Float {
                width: FloatWidth::F64,
            },
            json!(0.0),
        ),
        (FieldType::String, json!("")),
        (enum_type, json!("first")),
        (
            FieldType::Struct(Schema {
                fields: vec![field(
                    "a",
                    FieldType::Float {
                        width: FloatWidth::F64,
                    },
                    json!(2.5),
                )],
            }),
            json!({ "a": 2.5 }),
        ),
        (
            FieldType::Optional(Box::new(FieldType::Float {
                width: FloatWidth::F64,
            })),
            Value::Null,
        ),
        (
            FieldType::List(Box::new(FieldType::Float {
                width: FloatWidth::F64,
            })),
            json!([]),
        ),
        (
            FieldType::TaggedVariant {
                variants: vec![variant(
                    "at",
                    vec![field(
                        "x",
                        FieldType::Float {
                            width: FloatWidth::F64,
                        },
                        json!(1.0),
                    )],
                )],
            },
            json!({ "kind": "at", "x": 1.0 }),
        ),
        (FieldType::Enum { variants: vec![] }, Value::Null),
    ];
    for (field_type, expected) in cases {
        assert_eq!(field_type.default_value(), expected, "{field_type:?}");
    }
}

#[test]
fn an_edit_through_an_unset_optional_is_refused() {
    let inner = Schema {
        fields: vec![field(
            "a",
            FieldType::Float {
                width: FloatWidth::F64,
            },
            json!(0.0),
        )],
    };
    let schema = Schema {
        fields: vec![field(
            "maybe",
            FieldType::Optional(Box::new(FieldType::Struct(inner))),
            Value::Null,
        )],
    };
    let mut value = json!({ "maybe": null });
    let path = ParamPath::root().key("maybe").key("a");
    let error = apply_edit(&schema, &mut value, &path, Edit::Set(json!(1.0))).unwrap_err();
    assert_eq!(error.to_string(), "`maybe`: the optional value is not set");
    assert_eq!(value, json!({ "maybe": null }));
    // Once set, the path reaches through it.
    let maybe = ParamPath::root().key("maybe");
    apply_edit(&schema, &mut value, &maybe, Edit::SetPresent(true)).unwrap();
    apply_edit(&schema, &mut value, &path, Edit::Set(json!(1.0))).unwrap();
    assert_eq!(value, json!({ "maybe": { "a": 1.0 } }));
}

#[test]
fn a_new_value_for_a_range_its_type_cannot_hold_is_refused() {
    // The derive refuses these ranges at compile time; a schema built by
    // hand can still hold them, and the sheet refuses the new value.
    let mut on_f32 = field(
        "gain",
        FieldType::Optional(Box::new(FieldType::Float {
            width: FloatWidth::F32,
        })),
        Value::Null,
    );
    on_f32.range = Some(Range {
        start: Some(Limit::Float(1e39)),
        end: None,
        end_inclusive: false,
    });
    let mut on_u8 = field(
        "count",
        FieldType::List(Box::new(FieldType::Integer { min: 0, max: 255 })),
        json!([]),
    );
    on_u8.range = Some(Range {
        start: Some(Limit::Integer(300)),
        end: None,
        end_inclusive: false,
    });
    let schema = Schema {
        fields: vec![on_f32, on_u8],
    };
    let original = json!({ "gain": null, "count": [] });
    let refused = |at: &str, edit: Edit| {
        let mut value = original.clone();
        let error = apply_edit(&schema, &mut value, &ParamPath::root().key(at), edit).unwrap_err();
        assert_eq!(value, original);
        error.to_string()
    };
    assert_eq!(
        refused("gain", Edit::SetPresent(true)),
        "`gain`: the new value would not fit its field: `gain`: inf is not finite, and this \
         field takes only finite numbers"
    );
    assert_eq!(
        refused("count", Edit::AddElement),
        "`count`: the new value would not fit its field: `count`: 255 is outside the range 300.."
    );
}
