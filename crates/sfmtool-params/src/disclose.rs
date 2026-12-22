// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The settings of one alternative of a choice, given on request.
//!
//! A schema that a caller loads whole lists a choice's alternatives and what
//! each is good for ([`Schema::to_json_schema`]); this module writes the
//! settings of the one alternative the caller asks about.

use serde_json::{json, Map, Value};

use crate::doc_text::plain_paragraph;
use crate::error::{ParamPath, ParamsError, ParamsErrorKind};
use crate::json::{field_schema, purpose};
use crate::schema::{Field, FieldType, OpChoiceMember, Schema, Variant};

/// The settings of one alternative of a choice, as JSON for a reader.
///
/// `settings` are a caller's settings that are choices, each with its name
/// and field type. `setting` is the dotted path of the choice, `normal`, or
/// `normal.params.fit.localize.window` for one nested in an alternative, and
/// `choice` the alternative's name, preceded for a nested one by the names
/// chosen on the way, joined with dots: `grown_plane_normal.gaussian`. A
/// path that goes on past the last choice names a group of the alternative's
/// settings, and the reply holds only those.
///
/// The reply is `{ "setting", "choice", "label", "description", "good_for",
/// "path", "settings" }`: `path` is where the settings go in the value and
/// `settings` one entry per setting, `{ "key", "type", … , "unit",
/// "description" }`, its `key` dotted below `path` and its type, range and
/// default as JSON Schema writes them. An entry that is itself a choice has
/// `alternatives`, each with its `name`, what it is `good_for`, and the
/// `setting` and `choice` that open it. The settings of a group that can be
/// off say so in `only_when`.
///
/// # Errors
///
/// A [`ParamsError`] at the part of `setting` that names nothing, listing the
/// names there are, or at the choice whose alternative is missing, unknown or
/// one too many.
pub fn choice_settings(
    settings: &[(&'static str, FieldType)],
    setting: &str,
    choice: &str,
) -> Result<Value, ParamsError> {
    let mut segments = setting.split('.');
    let mut chosen = choice.split('.').filter(|name| !name.is_empty());
    let first = segments.next().unwrap_or_default();
    let mut at = ParamPath::root().key(first);
    let Some((_, root)) = settings.iter().find(|(name, _)| *name == first) else {
        return Err(ParamsError::new(
            at,
            ParamsErrorKind::UnknownKey {
                known: settings.iter().map(|(name, _)| *name).collect(),
            },
        ));
    };
    let mut field_type = root;
    let mut default = root.default_value();
    let mut about = Map::new();
    loop {
        let schema: &Schema = match item_of(field_type) {
            FieldType::Struct(schema) => {
                if !default.is_object() {
                    default = schema.default_value();
                }
                schema
            }
            FieldType::TaggedVariant { variants } => {
                let variant = chosen_variant(variants, chosen.next(), &at)?;
                if default.get("kind").and_then(Value::as_str) != Some(variant.name) {
                    default = variant.default_value();
                }
                about = alternative(variant.label, variant.doc, &purpose(variant));
                &variant.fields
            }
            FieldType::OpChoice(family) => {
                let member = chosen_member(&family.members, chosen.next(), &at)?;
                default = member.params.default_value();
                about = alternative(member.label, member.doc, member.good_for);
                if let Some(next) = segments.next() {
                    if next != "params" {
                        return Err(ParamsError::new(
                            at.key(next),
                            ParamsErrorKind::UnknownKey {
                                known: vec!["params"],
                            },
                        ));
                    }
                }
                at = at.key("params");
                &member.params
            }
            _ => {
                return Err(ParamsError::new(
                    at,
                    ParamsErrorKind::BadText {
                        reason: "one setting, neither a choice nor a group of settings; the \
                                 reply that lists it says all there is of it"
                            .to_owned(),
                    },
                ))
            }
        };
        let Some(name) = segments.next() else {
            if let Some(extra) = chosen.next() {
                return Err(ParamsError::new(
                    at,
                    ParamsErrorKind::BadText {
                        reason: format!(
                            "the choice names {extra:?} past the last choice on the setting's path"
                        ),
                    },
                ));
            }
            let mut rows = Vec::new();
            let place = Place {
                at: &at,
                choice,
                only_when: None,
            };
            list_settings(schema, &default, "", &place, &mut rows);
            let mut out = Map::new();
            out.insert("setting".into(), json!(setting));
            out.insert("choice".into(), json!(choice));
            out.append(&mut about);
            out.insert("path".into(), json!(at.to_string()));
            out.insert("settings".into(), Value::Array(rows));
            return Ok(Value::Object(out));
        };
        let Some(field) = schema.field(name) else {
            return Err(ParamsError::new(
                at.key(name),
                ParamsErrorKind::UnknownKey {
                    known: schema.fields.iter().map(|field| field.name).collect(),
                },
            ));
        };
        at = at.key(name);
        default = default.get(name).unwrap_or(&field.default).clone();
        field_type = &field.field_type;
        about = Map::new();
        about.insert("label".into(), json!(field.label));
        about.insert("description".into(), json!(plain_paragraph(field.doc)));
    }
}

/// The field type of the value an optional value or a list holds, or the type
/// itself.
fn item_of(field_type: &FieldType) -> &FieldType {
    match field_type {
        FieldType::Optional(item) | FieldType::List(item) => item_of(item),
        other => other,
    }
}

fn chosen_variant<'a>(
    variants: &'a [Variant],
    name: Option<&str>,
    at: &ParamPath,
) -> Result<&'a Variant, ParamsError> {
    let valid = || variants.iter().map(|v| v.name).collect();
    let refused = |kind| ParamsError::new(at.key("kind"), kind);
    let Some(name) = name else {
        return Err(ParamsError::new(
            at.clone(),
            ParamsErrorKind::MissingKind { valid: valid() },
        ));
    };
    variants.iter().find(|v| v.name == name).ok_or_else(|| {
        refused(ParamsErrorKind::UnknownVariant {
            got: name.to_owned(),
            valid: valid(),
        })
    })
}

fn chosen_member<'a>(
    members: &'a [OpChoiceMember],
    name: Option<&str>,
    at: &ParamPath,
) -> Result<&'a OpChoiceMember, ParamsError> {
    let valid = || members.iter().map(|m| m.id).collect();
    let Some(name) = name else {
        return Err(ParamsError::new(
            at.clone(),
            ParamsErrorKind::MissingOp { valid: valid() },
        ));
    };
    members.iter().find(|m| m.id == name).ok_or_else(|| {
        ParamsError::new(
            at.key("op"),
            ParamsErrorKind::UnknownOp {
                got: name.to_owned(),
                valid: valid(),
            },
        )
    })
}

/// What the reply says of the alternative itself.
fn alternative(label: &str, doc: &str, good_for: &str) -> Map<String, Value> {
    let mut out = Map::new();
    out.insert("label".into(), json!(label));
    out.insert("description".into(), json!(plain_paragraph(doc)));
    out.insert("good_for".into(), json!(good_for));
    out
}

/// Where the settings being listed are.
struct Place<'a> {
    /// The path the keys are below.
    at: &'a ParamPath,
    /// The names chosen on the way there, joined with dots.
    choice: &'a str,
    /// The group that has to be on for them to count.
    only_when: Option<&'a str>,
}

/// One entry of `out` per setting of `schema`, those of a group under the
/// group's key and before the settings after it, with the defaults of
/// `defaults`.
fn list_settings(
    schema: &Schema,
    defaults: &Value,
    prefix: &str,
    place: &Place<'_>,
    out: &mut Vec<Value>,
) {
    for field in &schema.fields {
        let default = defaults.get(field.name).unwrap_or(&field.default);
        let key = format!("{prefix}{}", field.name);
        if let FieldType::Struct(group) = &field.field_type {
            list_settings(group, default, &format!("{key}."), place, out);
            continue;
        }
        out.push(setting(field, default, &key, place));
        // The settings of a group that can be off, at the values they have
        // when it is turned on.
        if let FieldType::Optional(item) = &field.field_type {
            if let FieldType::Struct(group) = &**item {
                let on = if default.is_object() {
                    default.clone()
                } else {
                    group.default_value()
                };
                let inner = Place {
                    only_when: Some(&key),
                    ..*place
                };
                list_settings(group, &on, &format!("{key}."), &inner, out);
            }
        }
    }
}

fn setting(field: &Field, default: &Value, key: &str, place: &Place<'_>) -> Value {
    let mut out = Map::new();
    out.insert("key".into(), json!(key));
    let listed = match item_of(&field.field_type) {
        FieldType::TaggedVariant { variants } => Some(
            variants
                .iter()
                .map(|v| (v.name, purpose(v)))
                .collect::<Vec<_>>(),
        ),
        FieldType::OpChoice(family) => Some(
            family
                .members
                .iter()
                .map(|m| (m.id, m.good_for.to_owned()))
                .collect(),
        ),
        _ => None,
    };
    let group = matches!(&field.field_type, FieldType::Optional(item)
        if matches!(**item, FieldType::Struct(_)));
    if let Some(listed) = listed {
        let nullable = matches!(field.field_type, FieldType::Optional(_));
        out.insert(
            "type".into(),
            match (&field.field_type, nullable) {
                (FieldType::List(_), _) => json!("array"),
                (_, true) => json!(["object", "null"]),
                _ => json!("object"),
            },
        );
        let path = format!("{}.{key}", place.at);
        let alternatives: Vec<Value> = listed
            .into_iter()
            .map(|(name, purpose)| {
                json!({
                    "name": name,
                    "good_for": purpose,
                    "setting": path,
                    "choice": format!("{}.{name}", place.choice),
                })
            })
            .collect();
        out.insert("alternatives".into(), Value::Array(alternatives));
    } else if group {
        // Its settings are the entries that follow.
        out.insert("type".into(), json!(["object", "null"]));
    } else {
        out.append(&mut field_schema(field, ""));
    }
    out.insert("default".into(), default.clone());
    if let Some(unit) = field.unit {
        out.insert("unit".into(), json!(unit));
    }
    if let Some(quantity) = field.quantity {
        out.insert("quantity".into(), json!(quantity));
    }
    out.insert("description".into(), json!(plain_paragraph(field.doc)));
    if let Some(group) = place.only_when {
        out.insert("only_when".into(), json!(format!("{group} is an object")));
    }
    Value::Object(out)
}
