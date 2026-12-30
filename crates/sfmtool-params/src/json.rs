// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A schema as JSON: in full, and as the JSON Schema an MCP tool publishes.

use serde_json::{json, Map, Value};

use crate::doc_text::plain_paragraph;
use crate::per_element::as_list;
use crate::schema::{
    Constraints, Field, FieldType, FloatWidth, Limit, OpChoiceType, Range, Schema, Variant,
};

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
    /// doc comments, `default`, `enum`, `minimum`, `maximum`,
    /// `exclusiveMaximum`, `items` and `oneOf`. No property is required,
    /// since each has a default; a tagged variant's object requires only
    /// `kind` and an op choice's only `op`. A nested struct states a
    /// `default` of its own only where it differs from the defaults its
    /// `properties` state.
    ///
    /// A choice between alternatives that have settings of their own lists
    /// the alternatives with what each is good for, and not their settings:
    /// their object is open, and `how` is the sentence that tells a reader
    /// how to get them ([`choice_settings`](crate::choice_settings) gives
    /// them).
    pub fn to_json_schema(&self, how: &str) -> Value {
        Value::Object(object_schema(self, how))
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
    pub fn to_json_schema(&self, how: &str) -> Value {
        Value::Object(type_schema(self, &Constraints::default(), how))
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
                    .map(|v| json!({ "name": v.name, "label": v.label, "doc": v.doc, "good_for": v.good_for }))
                    .collect::<Vec<_>>(),
            }),
            FieldType::Struct(schema) => json!({ "type": "struct", "fields": schema.to_json() }),
            FieldType::Optional(item) => json!({ "type": "optional", "item": item.to_json() }),
            FieldType::List(item) => json!({ "type": "list", "item": item.to_json() }),
            FieldType::PerElement { element, item } => json!({
                "type": "per_element",
                "element": element.name(),
                "item": item.to_json(),
            }),
            FieldType::TaggedVariant { variants } => json!({
                "type": "tagged_variant",
                "variants": variants
                    .iter()
                    .map(|v| {
                        json!({
                            "name": v.name,
                            "label": v.label,
                            "doc": v.doc,
                            "good_for": v.good_for,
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
                            "good_for": m.good_for,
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

fn object_schema(schema: &Schema, how: &str) -> Map<String, Value> {
    let mut properties = Map::new();
    for field in &schema.fields {
        properties.insert(
            field.name.to_owned(),
            Value::Object(field_schema(field, how)),
        );
    }
    let mut out = Map::new();
    out.insert("type".into(), json!("object"));
    out.insert("properties".into(), Value::Object(properties));
    out.insert("additionalProperties".into(), json!(false));
    out
}

pub(crate) fn field_schema(field: &Field, how: &str) -> Map<String, Value> {
    let mut out = type_schema(&field.field_type, &field.constraints(), how);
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
fn type_schema(field_type: &FieldType, constraints: &Constraints, how: &str) -> Map<String, Value> {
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
        FieldType::Struct(schema) => out = object_schema(schema, how),
        FieldType::Optional(item) => {
            out.insert(
                "oneOf".into(),
                json!([type_schema(item, constraints, how), { "type": "null" }]),
            );
        }
        FieldType::List(item) => {
            out.insert("type".into(), json!("array"));
            out.insert(
                "items".into(),
                Value::Object(type_schema(item, constraints, how)),
            );
        }
        FieldType::PerElement { element, item } => {
            out = type_schema(&as_list(*element, item), constraints, how);
        }
        FieldType::TaggedVariant { variants } => {
            out = variants_schema(variants, how);
        }
        FieldType::OpChoice(choice) => out = op_choice_schema(choice, how),
    }
    out
}

/// An op choice: an object of its `op`, the member ids with what each is good
/// for, and its `params`, open, since which it takes depends on `op`. Only
/// `op` is required, since every param has a default.
fn op_choice_schema(choice: &OpChoiceType, how: &str) -> Map<String, Value> {
    let alternatives: Vec<(&str, String)> = choice
        .members
        .iter()
        .map(|m| (m.id, m.good_for.to_owned()))
        .collect();
    let params = format!(
        "The settings of op. One left out, or params itself, takes the default of op. {how}"
    );
    let mut properties = Map::new();
    properties.insert("op".into(), names_schema(&alternatives, ""));
    properties.insert(
        "params".into(),
        json!({ "type": "object", "description": params.trim_end() }),
    );
    let mut out = Map::new();
    out.insert("type".into(), json!("object"));
    out.insert("properties".into(), Value::Object(properties));
    out.insert("additionalProperties".into(), json!(false));
    out.insert("required".into(), json!(["op"]));
    out
}

/// A tagged variant: an object of its `kind`, the variant names with what
/// each is good for, open where a variant has settings, which go beside
/// `kind`.
fn variants_schema(variants: &[Variant], how: &str) -> Map<String, Value> {
    let open = variants.iter().any(|v| !v.fields.fields.is_empty());
    let alternatives: Vec<(&str, String)> = variants.iter().map(|v| (v.name, purpose(v))).collect();
    let after = if open {
        format!("The settings of the kind go beside it, each with a default. {how}")
    } else {
        String::new()
    };
    let mut out = Map::new();
    out.insert("type".into(), json!("object"));
    out.insert(
        "properties".into(),
        json!({ "kind": names_schema(&alternatives, &after) }),
    );
    out.insert("additionalProperties".into(), json!(open));
    out.insert("required".into(), json!(["kind"]));
    out
}

/// What a variant is for: its "good for" text, or the first paragraph of its
/// doc comment where it has none.
pub(crate) fn purpose(variant: &Variant) -> String {
    if variant.good_for.is_empty() {
        plain_paragraph(variant.doc)
    } else {
        variant.good_for.to_owned()
    }
}

/// A string that is one of the names of `alternatives`, whose description
/// says what each is for and ends with `after`.
fn names_schema(alternatives: &[(&str, String)], after: &str) -> Value {
    let names: Vec<&str> = alternatives.iter().map(|(name, _)| *name).collect();
    let mut lines: Vec<String> = alternatives
        .iter()
        .map(|(name, purpose)| match purpose.as_str() {
            "" => (*name).to_owned(),
            purpose => format!("{name}: {purpose}"),
        })
        .collect();
    let after = after.trim();
    if !after.is_empty() {
        lines.push(after.to_owned());
    }
    json!({ "type": "string", "enum": names, "description": lines.join("\n") })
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
