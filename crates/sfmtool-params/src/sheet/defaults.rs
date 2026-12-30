// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The check that every default a schema states fits its own field.

use crate::error::{ParamPath, ParamsError};
use crate::schema::{FieldType, Schema};

use super::edit::checked;

impl Schema {
    /// Checks every default the schema states against its own field: its
    /// type, range, finiteness and variant names, by the rules an edit is
    /// checked by. It covers the struct's fields, the fields of the structs
    /// inside it, the fields of each tagged variant's variants, and those of
    /// a list's or an optional value's struct or tagged variant, and the
    /// params of every member of an op choice. A default is
    /// written in Rust, as `impl Default` or `#[param(default = …)]`, so the
    /// compiler cannot see it break its field's `range`; a test of each
    /// settings struct calls this, as it calls
    /// [`check_conditions`](Self::check_conditions). The error's path names
    /// the field, a list's or an optional value's item adding no step.
    pub fn check_defaults(&self) -> Result<(), ParamsError> {
        check_schema(self, &ParamPath::root())
    }
}

fn check_schema(schema: &Schema, at: &ParamPath) -> Result<(), ParamsError> {
    for field in &schema.fields {
        let path = at.key(field.name);
        checked(
            &field.field_type,
            &field.constraints(),
            &field.default,
            None,
            false,
            &path,
        )?;
        check_type(&field.field_type, &path)?;
    }
    Ok(())
}

fn check_type(field_type: &FieldType, at: &ParamPath) -> Result<(), ParamsError> {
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
