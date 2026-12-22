// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The settings of one alternative of a choice, given on request.
//!
//! A schema that a caller loads whole lists a choice's alternatives and what
//! each is good for ([`Schema::to_json_schema`]); this module writes the
//! settings of the one alternative the caller asks about.

use serde_json::{json, Map, Value};

use crate::doc_text::{first_sentence, plain_paragraph};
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
/// "description" }`, its `key` below `path` and its type, range and default as
/// JSON Schema writes them.
///
/// The settings listed are the alternative's own. One that is itself a choice
/// has `alternatives`, each with its `name`, what it is `good_for`, and the
/// `setting` and `choice` that open it. A group of settings is an entry with
/// its name, the first sentence of what it is, and `group`: how many settings
/// it holds, in `setting_count`, and the `setting` and `choice` that open it.
/// A group that can be off also has `on_by_default`, and the reply that opens
/// it says in `only_when` that its settings count while it is an object.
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
    // The innermost group on the way that can be off.
    let mut off_group: Option<String> = None;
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
            let place = Place { at: &at, choice };
            let rows: Vec<Value> = (schema.fields.iter())
                .map(|field| {
                    let default = default.get(field.name).unwrap_or(&field.default);
                    entry(field, default, &place)
                })
                .collect();
            let mut out = Map::new();
            out.insert("setting".into(), json!(setting));
            out.insert("choice".into(), json!(choice));
            out.append(&mut about);
            out.insert("path".into(), json!(at.to_string()));
            if let Some(group) = off_group {
                out.insert("only_when".into(), json!(format!("{group} is an object")));
            }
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
        if let FieldType::Optional(item) = field_type {
            if matches!(**item, FieldType::Struct(_)) {
                off_group = Some(at.to_string());
            }
        }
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
}

impl Place<'_> {
    /// The arguments that open the setting `key` here.
    fn path(&self, key: &str) -> String {
        format!("{}.{key}", self.at)
    }
}

/// How many settings `schema` holds, those of its groups at every depth among
/// them. A choice is one setting, whatever its alternatives hold.
fn setting_count(schema: &Schema) -> usize {
    let held = |field: &Field| match item_of(&field.field_type) {
        FieldType::Struct(group) => setting_count(group),
        _ => 1,
    };
    schema.fields.iter().map(held).sum()
}

/// The entry of a group: its name, what it is, how many settings it holds and
/// what opens it.
fn group(field: &Field, held: &Schema, default: &Value, place: &Place<'_>) -> Value {
    let mut out = Map::new();
    out.insert("key".into(), json!(field.name));
    match &field.field_type {
        FieldType::Optional(_) => {
            out.insert("type".into(), json!(["object", "null"]));
            out.insert("on_by_default".into(), json!(default.is_object()));
        }
        FieldType::List(_) => {
            out.insert("type".into(), json!("array"));
        }
        _ => {
            out.insert("type".into(), json!("object"));
        }
    }
    out.insert(
        "description".into(),
        json!(first_sentence(&plain_paragraph(field.doc))),
    );
    out.insert(
        "group".into(),
        json!({
            "setting_count": setting_count(held),
            "setting": place.path(field.name),
            "choice": place.choice,
        }),
    );
    Value::Object(out)
}

/// The entry of `field`: the setting in full, the alternatives of a choice, or
/// a group by name.
fn entry(field: &Field, default: &Value, place: &Place<'_>) -> Value {
    let listed: Vec<(&str, String)> = match item_of(&field.field_type) {
        FieldType::Struct(held) => return group(field, held, default, place),
        FieldType::TaggedVariant { variants } => {
            variants.iter().map(|v| (v.name, purpose(v))).collect()
        }
        FieldType::OpChoice(family) => (family.members.iter())
            .map(|m| (m.id, m.good_for.to_owned()))
            .collect(),
        _ => Vec::new(),
    };
    let mut out = Map::new();
    out.insert("key".into(), json!(field.name));
    if listed.is_empty() {
        out.append(&mut field_schema(field, ""));
    } else {
        out.insert(
            "type".into(),
            match &field.field_type {
                FieldType::List(_) => json!("array"),
                FieldType::Optional(_) => json!(["object", "null"]),
                _ => json!("object"),
            },
        );
        let alternatives: Vec<Value> = listed
            .into_iter()
            .map(|(name, purpose)| {
                json!({
                    "name": name,
                    "good_for": purpose,
                    "setting": place.path(field.name),
                    "choice": format!("{}.{name}", place.choice),
                })
            })
            .collect();
        out.insert("alternatives".into(), Value::Array(alternatives));
    }
    out.insert("default".into(), default.clone());
    if let Some(unit) = field.unit {
        out.insert("unit".into(), json!(unit));
    }
    if let Some(quantity) = field.quantity {
        out.insert("quantity".into(), json!(quantity));
    }
    out.insert("description".into(), json!(plain_paragraph(field.doc)));
    Value::Object(out)
}
