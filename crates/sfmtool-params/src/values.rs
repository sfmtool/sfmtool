// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The check of a written value against a values schema.

use serde_json::Value;

use crate::error::{quoted_list, ParamPath, ParamsError, ParamsErrorKind};
use crate::field::{integer_of, wrong_type, ParamField};
use crate::per_element::as_list;
use crate::schema::{FieldType, Schema};
use crate::sheet::checked;

impl Schema {
    /// Checks `value`, as [`Values::to_value`](crate::Values::to_value)
    /// writes it, against this schema's form: every field of a struct and of
    /// a tagged variant's variant present and no other key, each value of its
    /// field type (a number where a number is, `null` only in an optional
    /// value, a known variant name), and a float, which a values schema lets
    /// be non-finite, a number or one of `"inf"`, `"-inf"` and `"nan"`, and
    /// the entries of a value per element in the order of their indexes, no
    /// index twice. No
    /// range is checked, since a measured value is never refused for leaving
    /// one. This is the check a reader of an operation's values makes, and a
    /// test of each values struct makes of what it writes.
    ///
    /// # Errors
    ///
    /// A [`ParamsError`] naming the first fault by its path.
    pub fn check_values(&self, value: &Value) -> Result<(), ParamsError> {
        check_struct(self, value, &ParamPath::root(), false)
    }
}

/// The fields of `schema` in `value`, every one present; with `variant`, a
/// tagged variant's, whose object also holds `kind`.
fn check_struct(
    schema: &Schema,
    value: &Value,
    path: &ParamPath,
    variant: bool,
) -> Result<(), ParamsError> {
    let Some(map) = value.as_object() else {
        return Err(wrong_type(path, "an object", value));
    };
    let known = || -> Vec<&'static str> {
        variant
            .then_some("kind")
            .into_iter()
            .chain(schema.fields.iter().map(|f| f.name))
            .collect()
    };
    if let Some(key) = map
        .keys()
        .find(|key| !(variant && *key == "kind") && schema.field(key).is_none())
    {
        return Err(ParamsError::new(
            path.key(key),
            ParamsErrorKind::UnknownKey { known: known() },
        ));
    }
    for field in &schema.fields {
        let at = path.key(field.name);
        let Some(item) = map.get(field.name) else {
            return Err(ParamsError::new(at, ParamsErrorKind::MissingKey));
        };
        check_value(&field.field_type, item, &at)?;
    }
    Ok(())
}

fn check_value(field_type: &FieldType, value: &Value, path: &ParamPath) -> Result<(), ParamsError> {
    match field_type {
        FieldType::Bool => {
            if !value.is_boolean() {
                return Err(wrong_type(path, "a boolean", value));
            }
        }
        FieldType::Integer { min, max } => {
            integer_of(value, path, *min, *max)?;
        }
        FieldType::Float { .. } => {
            f64::from_field_value(value, path)?;
        }
        FieldType::String => {
            if !value.is_string() {
                return Err(wrong_type(path, "a string", value));
            }
        }
        FieldType::Enum { variants } => {
            let names: Vec<&'static str> = variants.iter().map(|v| v.name).collect();
            let Some(name) = value.as_str() else {
                return Err(wrong_type(
                    path,
                    &format!("a string, one of {}", quoted_list(&names)),
                    value,
                ));
            };
            if !names.contains(&name) {
                return Err(ParamsError::new(
                    path.clone(),
                    ParamsErrorKind::UnknownVariant {
                        got: name.to_owned(),
                        valid: names,
                    },
                ));
            }
        }
        FieldType::Struct(schema) => check_struct(schema, value, path, false)?,
        FieldType::Optional(item) => {
            if !value.is_null() {
                check_value(item, value, path)?;
            }
        }
        FieldType::List(item) => {
            let Some(elements) = value.as_array() else {
                return Err(wrong_type(path, "a list", value));
            };
            for (i, element) in elements.iter().enumerate() {
                check_value(item, element, &path.index(i))?;
            }
        }
        FieldType::PerElement { element, item } => {
            check_value(&as_list(*element, item), value, path)?;
            // The list is checked, so each entry has an index.
            let entries = value.as_array().map(Vec::as_slice).unwrap_or_default();
            let indexes: Vec<Option<u64>> = entries.iter().map(|e| e["index"].as_u64()).collect();
            if let Some(k) = indexes.windows(2).position(|pair| pair[0] >= pair[1]) {
                return Err(wrong_type(
                    &path.index(k + 1).key("index"),
                    "an index above that of the entry before it",
                    &entries[k + 1]["index"],
                ));
            }
        }
        FieldType::TaggedVariant { variants } => {
            let i = crate::sheet::selected_variant(variants, value, path)?;
            check_struct(&variants[i].fields, value, path, true)?;
        }
        // An op choice holds params, which are settings: checked as a
        // settings value is.
        FieldType::OpChoice(_) => {
            checked(
                field_type,
                &crate::schema::Constraints::default(),
                value,
                None,
                false,
                path,
            )?;
        }
    }
    Ok(())
}
