// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A schema as JSON: in full, and as the JSON Schema an MCP tool publishes.

use serde_json::{json, Map, Value};

use crate::schema::{
    Constraints, Field, FieldType, FloatWidth, Limit, OpChoiceMember, Range, Schema, Variant,
};

mod compact;

pub use compact::{brief_descriptions, share_repeated_schemas, without_descriptions};

/// The strings a non-finite float is written as.
const NON_FINITE: [&str; 3] = ["inf", "-inf", "nan"];

impl Schema {
    /// The schema in full as JSON: a list of fields, each with every
    /// attribute, for a surface that reads more than JSON Schema says, such
    /// as a unit or the advanced flag.
    pub fn to_json(&self) -> Value {
        Value::Array(self.fields.iter().map(Field::to_json).collect())
    }

    /// The JSON Schema (a subset of draft 2020-12) of a JSON object that
    /// [`Params::from_value`](crate::Params::from_value) takes: `type`,
    /// `properties`, `additionalProperties: false`, `description` from the
    /// doc comments, `default`, `enum`, `const`, `minimum`, `maximum`,
    /// `exclusiveMaximum`, `items` and `oneOf`. No property is required,
    /// since each has a default; a tagged variant's object requires only
    /// `kind`, and an op choice's, a `oneOf` of one object per member, only
    /// `op`. A nested struct states a `default` of its own only where it
    /// differs from the defaults its `properties` state.
    pub fn to_json_schema(&self) -> Value {
        Value::Object(object_schema(self))
    }
}

impl Field {
    /// The field in full as JSON, as [`Schema::to_json`] lists it.
    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        out.insert("name".into(), json!(self.name));
        out.insert("label".into(), json!(self.label));
        out.insert("doc".into(), json!(self.doc));
        out.insert("type".into(), self.field_type.to_json());
        out.insert("default".into(), self.default.clone());
        if let Some(unit) = self.unit {
            out.insert("unit".into(), json!(unit));
        }
        if let Some(quantity) = self.quantity {
            out.insert("quantity".into(), json!(quantity));
        }
        if let Some(range) = self.range {
            out.insert(
                "range".into(),
                json!({
                    "start": range.start.map(limit_value),
                    "end": range.end.map(limit_value),
                    "end_inclusive": range.end_inclusive,
                }),
            );
        }
        out.insert("allow_non_finite".into(), json!(self.allow_non_finite));
        out.insert("log_scale".into(), json!(self.log_scale));
        out.insert("advanced".into(), json!(self.advanced));
        if let Some(show_if) = self.show_if {
            out.insert(
                "show_if".into(),
                json!({ "field": show_if.field.join("."), "equals": show_if.equals }),
            );
        }
        Value::Object(out)
    }
}

impl FieldType {
    /// The JSON Schema of a value of this field type, as
    /// [`Schema::to_json_schema`] writes a property's, with no `description`
    /// or `default`.
    pub fn to_json_schema(&self) -> Value {
        Value::Object(type_schema(self, &Constraints::default()))
    }

    /// The field type as JSON: `{ "type": "integer", "min": 0, "max": 255 }`,
    /// `{ "type": "list", "item": … }` and so on.
    pub fn to_json(&self) -> Value {
        match self {
            FieldType::Bool => json!({ "type": "bool" }),
            FieldType::Integer { min, max } => json!({
                "type": "integer",
                "min": integer_value(*min),
                "max": integer_value(*max),
            }),
            FieldType::Float { width } => json!({
                "type": "float",
                "width": match width {
                    FloatWidth::F32 => "f32",
                    FloatWidth::F64 => "f64",
                },
            }),
            FieldType::String => json!({ "type": "string" }),
            FieldType::Enum { variants } => json!({
                "type": "enum",
                "variants": variants
                    .iter()
                    .map(|v| json!({ "name": v.name, "label": v.label, "doc": v.doc }))
                    .collect::<Vec<_>>(),
            }),
            FieldType::Struct(schema) => json!({ "type": "struct", "fields": schema.to_json() }),
            FieldType::Optional(item) => json!({ "type": "optional", "item": item.to_json() }),
            FieldType::List(item) => json!({ "type": "list", "item": item.to_json() }),
            FieldType::TaggedVariant { variants } => json!({
                "type": "tagged_variant",
                "variants": variants
                    .iter()
                    .map(|v| {
                        json!({
                            "name": v.name,
                            "label": v.label,
                            "doc": v.doc,
                            "fields": v.fields.to_json(),
                        })
                    })
                    .collect::<Vec<_>>(),
            }),
            FieldType::OpChoice(choice) => json!({
                "type": "op_choice",
                "family": choice.family,
                "default": choice.default,
                "members": choice
                    .members
                    .iter()
                    .map(|m| {
                        json!({
                            "id": m.id,
                            "label": m.label,
                            "doc": m.doc,
                            "fields": m.params.to_json(),
                        })
                    })
                    .collect::<Vec<_>>(),
            }),
        }
    }
}

/// An integer as a JSON number, exact where `i64` or `u64` holds it.
pub(crate) fn integer_value(i: i128) -> Value {
    if let Ok(i) = i64::try_from(i) {
        Value::from(i)
    } else if let Ok(u) = u64::try_from(i) {
        Value::from(u)
    } else {
        Value::from(i as f64)
    }
}

fn limit_value(limit: Limit) -> Value {
    match limit {
        Limit::Integer(i) => integer_value(i),
        // A non-finite limit is `null`, as `serde_json` writes it.
        Limit::Float(x) => Value::from(x),
    }
}

fn object_schema(schema: &Schema) -> Map<String, Value> {
    let mut properties = Map::new();
    for field in &schema.fields {
        properties.insert(field.name.to_owned(), Value::Object(field_schema(field)));
    }
    let mut out = Map::new();
    out.insert("type".into(), json!("object"));
    out.insert("properties".into(), Value::Object(properties));
    out.insert("additionalProperties".into(), json!(false));
    out
}

fn field_schema(field: &Field) -> Map<String, Value> {
    let mut out = type_schema(&field.field_type, &field.constraints());
    if !field.doc.is_empty() {
        out.insert("description".into(), json!(field.doc));
    }
    // A nested struct's properties state their own defaults, so the whole
    // object is stated only where the outer struct changes one of them.
    let stated_inside = matches!(&field.field_type, FieldType::Struct(schema)
        if schema.default_value() == field.default);
    if !stated_inside {
        out.insert("default".into(), field.default.clone());
    }
    out
}

/// The JSON Schema of a field type, with the field's range and finiteness
/// carried down to the numbers of a list or an optional value.
fn type_schema(field_type: &FieldType, constraints: &Constraints) -> Map<String, Value> {
    let mut out = Map::new();
    match field_type {
        FieldType::Bool => {
            out.insert("type".into(), json!("boolean"));
        }
        FieldType::Integer { min, max } => {
            out.insert("type".into(), json!("integer"));
            let (lo, hi) = integer_bounds(*min, *max, constraints.range);
            out.insert("minimum".into(), integer_value(lo));
            out.insert("maximum".into(), integer_value(hi));
        }
        FieldType::Float { .. } => {
            let mut number = Map::new();
            number.insert("type".into(), json!("number"));
            if let Some(range) = constraints.range {
                if let Some(start) = range.start {
                    number.insert("minimum".into(), limit_value(start));
                }
                if let Some(end) = range.end {
                    let key = if range.end_inclusive {
                        "maximum"
                    } else {
                        "exclusiveMaximum"
                    };
                    number.insert(key.into(), limit_value(end));
                }
            }
            if constraints.allow_non_finite {
                out.insert(
                    "oneOf".into(),
                    json!([number, { "type": "string", "enum": NON_FINITE }]),
                );
            } else {
                out = number;
            }
        }
        FieldType::String => {
            out.insert("type".into(), json!("string"));
        }
        FieldType::Enum { variants } => {
            out.insert("type".into(), json!("string"));
            let names: Vec<&str> = variants.iter().map(|v| v.name).collect();
            out.insert("enum".into(), json!(names));
        }
        FieldType::Struct(schema) => out = object_schema(schema),
        FieldType::Optional(item) => {
            out.insert(
                "oneOf".into(),
                json!([type_schema(item, constraints), { "type": "null" }]),
            );
        }
        FieldType::List(item) => {
            out.insert("type".into(), json!("array"));
            out.insert(
                "items".into(),
                Value::Object(type_schema(item, constraints)),
            );
        }
        FieldType::TaggedVariant { variants } => {
            let one_of: Vec<Value> = variants.iter().map(variant_schema).collect();
            out.insert("oneOf".into(), Value::Array(one_of));
        }
        FieldType::OpChoice(choice) => {
            let one_of: Vec<Value> = choice.members.iter().map(member_schema).collect();
            out.insert("oneOf".into(), Value::Array(one_of));
        }
    }
    out
}

/// One member of an op choice: an object of its `op`, a constant, and its
/// `params`, the member's own object schema. Only `op` is required, since
/// every param has a default.
fn member_schema(member: &OpChoiceMember) -> Value {
    let mut properties = Map::new();
    properties.insert("op".into(), json!({ "const": member.id }));
    properties.insert(
        "params".into(),
        Value::Object(object_schema(&member.params)),
    );
    let mut out = Map::new();
    out.insert("type".into(), json!("object"));
    out.insert("properties".into(), Value::Object(properties));
    out.insert("additionalProperties".into(), json!(false));
    out.insert("required".into(), json!(["op"]));
    if !member.doc.is_empty() {
        out.insert("description".into(), json!(member.doc));
    }
    Value::Object(out)
}

fn variant_schema(variant: &Variant) -> Value {
    let mut out = object_schema(&variant.fields);
    if let Some(Value::Object(properties)) = out.get_mut("properties") {
        let mut with_kind = Map::new();
        with_kind.insert("kind".into(), json!({ "const": variant.name }));
        with_kind.append(properties);
        *properties = with_kind;
    }
    // Every field of a variant has a default, so only `kind` is required.
    out.insert("required".into(), json!(["kind"]));
    if !variant.doc.is_empty() {
        out.insert("description".into(), json!(variant.doc));
    }
    Value::Object(out)
}

/// The inclusive integer bounds of a field: its Rust type's, narrowed by
/// its range.
pub(crate) fn integer_bounds(min: i128, max: i128, range: Option<Range>) -> (i128, i128) {
    let Some(range) = range else {
        return (min, max);
    };
    let lo = match range.start {
        None => min,
        Some(Limit::Integer(start)) => start.max(min),
        Some(Limit::Float(start)) => (start.ceil() as i128).max(min),
    };
    let hi = match (range.end, range.end_inclusive) {
        (None, _) => max,
        (Some(Limit::Integer(end)), true) => end.min(max),
        (Some(Limit::Integer(end)), false) => end.saturating_sub(1).min(max),
        (Some(Limit::Float(end)), true) => (end.floor() as i128).min(max),
        (Some(Limit::Float(end)), false) => ((end.ceil() as i128).saturating_sub(1)).min(max),
    };
    (lo, hi)
}
