// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `show_if` conditions: whether one holds for a value, and the check that
//! each names a field that exists and can hold its value.

use std::fmt;

use serde_json::{Map, Value};

use crate::error::ParamPath;
use crate::schema::{FieldType, Schema, ShowIf};

/// A `show_if` condition that names no field, or a field that cannot hold
/// the value it tests: a fault in the settings struct, not in a value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConditionError {
    path: ParamPath,
    reason: String,
}

impl ConditionError {
    /// The field whose condition is at fault, as wire names from the root;
    /// a list's or an optional value's item adds no step.
    pub fn path(&self) -> &ParamPath {
        &self.path
    }

    /// What is wrong, in words.
    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl fmt::Display for ConditionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}`: `show_if`: {}", self.path, self.reason)
    }
}

impl std::error::Error for ConditionError {}

impl Schema {
    /// Checks every `show_if` condition of the struct and of the structs and
    /// variants inside it: that the field it names exists, that the bool form
    /// names a bool, and that the `==` form names an enum or a tagged variant
    /// with a variant of that name, or a string. The derive checks at compile
    /// time that a condition is well formed and that its first name is a
    /// sibling field; the rest needs the nested schemas, so a test of each
    /// settings struct calls this.
    pub fn check_conditions(&self) -> Result<(), ConditionError> {
        check_schema(self, &ParamPath::root())
    }
}

fn check_schema(schema: &Schema, at: &ParamPath) -> Result<(), ConditionError> {
    for field in &schema.fields {
        let path = at.key(field.name);
        if let Some(show_if) = field.show_if {
            check_condition(schema, field.name, show_if).map_err(|reason| ConditionError {
                path: path.clone(),
                reason,
            })?;
        }
        check_type(&field.field_type, &path)?;
    }
    Ok(())
}

fn check_type(field_type: &FieldType, at: &ParamPath) -> Result<(), ConditionError> {
    match field_type {
        FieldType::Struct(schema) => check_schema(schema, at),
        FieldType::Optional(item) | FieldType::List(item) | FieldType::PerElement { item, .. } => {
            check_type(item, at)
        }
        FieldType::TaggedVariant { variants } => variants
            .iter()
            .try_for_each(|variant| check_schema(&variant.fields, at)),
        FieldType::OpChoice(choice) => choice
            .members
            .iter()
            .try_for_each(|member| check_schema(&member.params, &at.key("params"))),
        _ => Ok(()),
    }
}

/// Why `show_if` on the field `own` of `schema` is at fault, if it is.
fn check_condition(schema: &Schema, own: &str, show_if: ShowIf) -> Result<(), String> {
    let name = show_if.field.join(".");
    let Some((last, parents)) = show_if.field.split_last() else {
        return Err("the condition names no field".to_owned());
    };
    if parents.is_empty() && *last == own {
        return Err("the condition names the field it is on".to_owned());
    }
    let mut here = schema;
    for parent in parents {
        let Some(field) = here.field(parent) else {
            return Err(format!("`{name}`: `{parent}` is not a field"));
        };
        let FieldType::Struct(inner) = &field.field_type else {
            return Err(format!(
                "`{name}`: `{parent}` is not a struct, so it has no fields"
            ));
        };
        here = inner;
    }
    let Some(target) = here.field(last) else {
        return Err(format!("`{name}`: `{last}` is not a field"));
    };
    match (show_if.equals, &target.field_type) {
        (None, FieldType::Bool) | (Some(_), FieldType::String) => Ok(()),
        (None, _) => Err(format!(
            "`{name}` is not a bool, so the condition needs `== value`"
        )),
        (Some(value), FieldType::Enum { variants } | FieldType::TaggedVariant { variants }) => {
            if variants.iter().any(|v| v.name == value) {
                Ok(())
            } else {
                let names: Vec<&str> = variants.iter().map(|v| v.name).collect();
                Err(format!(
                    "`{name}` has no variant `{value}`; its variants are {}",
                    names.join(", ")
                ))
            }
        }
        (Some(value), FieldType::OpChoice(choice)) => {
            if choice.member(value).is_some() {
                Ok(())
            } else {
                Err(format!(
                    "`{name}` has no member `{value}`; its members are {}",
                    choice.ids().join(", ")
                ))
            }
        }
        (Some(_), _) => Err(format!(
            "`{name}` is not an enum, a tagged variant, an op choice or a string, so `==` \
             cannot test it"
        )),
    }
}

/// Whether `show_if` holds in `object`, the value of the struct `schema`
/// describes. A key the value lacks reads as its field's default. A condition
/// that names no field holds, so a row is never hidden by a fault that
/// [`Schema::check_conditions`] reports.
pub(super) fn holds(schema: &Schema, object: &Map<String, Value>, show_if: ShowIf) -> bool {
    let Some((last, parents)) = show_if.field.split_last() else {
        return true;
    };
    let mut here = schema;
    let mut value = object;
    for parent in parents {
        let Some(field) = here.field(parent) else {
            return true;
        };
        let FieldType::Struct(inner) = &field.field_type else {
            return true;
        };
        let Some(next) = value.get(*parent).unwrap_or(&field.default).as_object() else {
            return true;
        };
        here = inner;
        value = next;
    }
    let Some(field) = here.field(last) else {
        return true;
    };
    let read = value.get(*last).unwrap_or(&field.default);
    match show_if.equals {
        None => *read == Value::Bool(true),
        Some(expected) => {
            let name = read
                .as_str()
                .or_else(|| read.get("kind").and_then(Value::as_str))
                .or_else(|| read.get("op").and_then(Value::as_str));
            name == Some(expected)
        }
    }
}
