// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A description of a settings struct that a program can read: each field's
//! wire name, doc comment, field type, default, unit, range and display
//! hints, with the struct's conversion to and from a JSON value and the
//! checks of its ranges.
//!
//! A settings struct is written once, in Rust, with its doc comments and its
//! `impl Default`. A surface that speaks JSON (an MCP tool, a pipeline file, a
//! Python dictionary) or shows the settings to a person needs the same facts
//! again: which keys there are, what each holds, what it defaults to and what
//! values it refuses. `#[derive(Params)]` reads them from the struct, so no
//! surface restates them. The crate depends on nothing from sfmtool, as
//! `sfmtool-progress` does not, so any crate of the workspace can use it.
//!
//! ```
//! use sfmtool_params::serde_json::json;
//! use sfmtool_params::Params;
//!
//! /// How a window is searched.
//! #[derive(Debug, Clone, PartialEq, Params)]
//! pub struct SearchOptions {
//!     /// Side of the window, px.
//!     #[param(range = 1..=2048, unit = "px")]
//!     pub window: u32,
//!     /// A reading under this score is refused.
//!     #[param(range = -1.0..=1.0, advanced)]
//!     pub min_score: f64,
//! }
//!
//! impl Default for SearchOptions {
//!     fn default() -> Self {
//!         Self { window: 7, min_score: 0.5 }
//!     }
//! }
//!
//! let value = json!({ "window": 9 });
//! let options = SearchOptions::from_value(&value).unwrap();
//! assert_eq!(options, SearchOptions { window: 9, min_score: 0.5 });
//!
//! let error = SearchOptions::from_value(&json!({ "window": 0 })).unwrap_err();
//! assert_eq!(error.to_string(), "`window`: 0 is outside the range 1..=2048");
//! ```
//!
//! The design, the field types and the attributes are in `specs/params.md`.

// The derive's expansion names this crate as `::sfmtool_params`, which this
// line makes resolve inside the crate as well, for its own tests.
extern crate self as sfmtool_params;

mod disclose;
mod doc_text;
mod error;
mod field;
mod json;
mod op_choice;
mod schema;
mod sheet;
#[cfg(test)]
mod tests;
mod text_form;
mod values;

pub use disclose::choice_settings;
pub use doc_text::{first_sentence, plain_text};
pub use error::{ParamPath, ParamsError, ParamsErrorKind, PathSegment};
pub use field::{FloatField, NumericField, ParamField, Params, ValueField, Values};
pub use op_choice::{OpChoice, OpFamily};
pub use schema::{
    Constraints, Field, FieldType, FloatWidth, Limit, OpChoiceMember, OpChoiceType, Range, Schema,
    ShowIf, Variant,
};
/// The JSON crate whose `Value` this crate converts to and from, so that a
/// caller and the derive's expansion name the same version of it.
pub use serde_json;
/// `#[derive(Params)]`: implements [`Params`] and [`ParamField`] for a struct
/// with named fields, and [`ParamField`] for an enum.
///
/// The struct must implement `Default`: a key missing from the JSON value
/// takes the field's value from `Self::default()`, and the schema's default
/// for each field is read from it. On an enum whose variants all carry no
/// data, the field type is [`FieldType::Enum`]; on an enum with a variant
/// that carries named fields, it is [`FieldType::TaggedVariant`], written as
/// `{ "kind": <variant>, …fields }`. Generic types, tuple structs and tuple
/// variants are refused at compile time.
///
/// A field takes `#[param(…)]` with any of `range = a..=b` (or `a..b`, `a..`,
/// `..b`, `..=b`), `unit = "…"`, `quantity = "…"`, `log_scale`, `advanced`,
/// `allow_non_finite`, `rename = "…"`, `label = "…"`, `show_if = "field"` or
/// `show_if = "field == value"`, and `skip`; a tagged variant's field also
/// takes `default = <expr>`, and a variant takes `rename` and `label`. A
/// tagged variant's field without `default` has a type that implements
/// `Default`, which gives the field its default. See `specs/params.md` § "Attributes".
pub use sfmtool_params_derive::Params;
/// `#[derive(Values)]`: implements [`Values`] and [`ValueField`] for a struct
/// with named fields, and [`ValueField`] for an enum, for a type a run
/// reports.
///
/// Unlike [`Params`] it needs no `Default` and writes no default: each
/// field's schema `default` is `null`, it has no range, and its floats may be
/// non-finite. An enum whose variants carry no data is an
/// [`FieldType::Enum`]; an enum with a variant that carries named fields or
/// one unnamed field is a [`FieldType::TaggedVariant`], a variant with one
/// unnamed field taking that field's struct fields as its own, or a single
/// field `value` where that field is not a struct. A struct there with a field
/// named `kind` does not compile, since the field would overwrite the
/// variant's `"kind"` tag:
///
/// ```compile_fail
/// #[derive(sfmtool_params::Values)]
/// struct Rounds {
///     kind: u32,
/// }
/// #[derive(sfmtool_params::Values)]
/// enum Estimate {
///     Rounds(Rounds),
/// }
/// ```
///
/// With the field under another name it does:
///
/// ```
/// #[derive(sfmtool_params::Values)]
/// struct Rounds {
///     #[value(rename = "round_kind")]
///     kind: u32,
/// }
/// #[derive(sfmtool_params::Values)]
/// enum Estimate {
///     Rounds(Rounds),
/// }
/// ```
///
/// A field takes `#[value(…)]` with any of `rename = "…"`, `label = "…"`,
/// `unit = "…"`, `quantity = "…"`, `advanced`, `skip` and `with = path`,
/// where `path` names a function from a reference to the field's Rust type
/// to a type that implements [`ValueField`], for a field whose Rust type does
/// not (an `nalgebra` vector written as `[f64; 3]`); a variant takes `rename`
/// and `label`. See `specs/params.md` § "Values".
pub use sfmtool_params_derive::Values;
pub use sheet::{apply_edit, Choice, ConditionError, Edit, Group, Row, RowContent, Sheet};

/// Helpers the derive's expansion calls. Not part of the interface.
#[doc(hidden)]
pub mod __private {
    use serde_json::{Map, Value};

    use crate::error::{describe, ParamPath, ParamsError, ParamsErrorKind};
    use crate::field::{FloatField, NumericField, ValueField};
    use crate::schema::{Field, FieldType, Limit, Schema};

    /// The field type of the value `with` gives: a value field's
    /// `#[value(with = path)]`, whose function names the type it writes.
    pub fn field_type_of_return<A: ?Sized, R: ValueField>(_: fn(&A) -> R) -> FieldType {
        R::field_type()
    }

    /// The fields of a values variant with one unnamed field: that field's
    /// struct fields, or a single field `value` where it is not a struct.
    pub fn newtype_fields<T: ValueField + ?Sized>() -> Schema {
        match T::field_type() {
            FieldType::Struct(schema) => schema,
            other => Schema {
                fields: vec![Field {
                    name: "value",
                    label: "Value",
                    doc: "",
                    field_type: other,
                    default: Value::Null,
                    unit: None,
                    quantity: None,
                    range: None,
                    allow_non_finite: true,
                    log_scale: false,
                    advanced: false,
                    show_if: None,
                }],
            },
        }
    }

    /// Writes into `map` the value of a values variant with one unnamed
    /// field: `kind`, then
    /// the field's own keys where it is a struct, as [`newtype_fields`]
    /// describes it, or else `value`.
    pub fn newtype_value<T: ValueField + ?Sized>(
        map: &mut Map<String, Value>,
        kind: &str,
        inner: &T,
    ) {
        map.insert("kind".to_owned(), Value::String(kind.to_owned()));
        match inner.to_field_value() {
            Value::Object(fields) if T::IS_STRUCT => map.extend(fields),
            other => {
                map.insert("value".to_owned(), other);
            }
        }
    }

    pub use serde_json::Map as JsonMap;
    pub use serde_json::Value as JsonValue;

    /// The object `value` holds, or the error that it is not one.
    pub fn object<'a>(
        value: &'a Value,
        path: &ParamPath,
    ) -> Result<&'a Map<String, Value>, ParamsError> {
        value.as_object().ok_or_else(|| {
            ParamsError::new(
                path.clone(),
                ParamsErrorKind::WrongType {
                    expected: "an object".to_owned(),
                    got: describe(value),
                },
            )
        })
    }

    /// The error for a key the schema does not know.
    pub fn unknown_key(path: &ParamPath, key: &str, known: &[&'static str]) -> ParamsError {
        ParamsError::new(
            path.key(key),
            ParamsErrorKind::UnknownKey {
                known: known.to_vec(),
            },
        )
    }

    /// Refuses the first key of `map` that `known` does not list.
    pub fn refuse_unknown_keys(
        map: &Map<String, Value>,
        path: &ParamPath,
        known: &[&'static str],
    ) -> Result<(), ParamsError> {
        match map.keys().find(|key| !known.contains(&key.as_str())) {
            Some(key) => Err(unknown_key(path, key, known)),
            None => Ok(()),
        }
    }

    /// The error for a variant name that is not one of `valid`.
    pub fn unknown_variant(path: &ParamPath, got: &str, valid: &[&'static str]) -> ParamsError {
        ParamsError::new(
            path.clone(),
            ParamsErrorKind::UnknownVariant {
                got: got.to_owned(),
                valid: valid.to_vec(),
            },
        )
    }

    /// The variant name a unit enum's value holds, which must be a string.
    pub fn unit_variant<'a>(
        value: &'a Value,
        path: &ParamPath,
        valid: &[&'static str],
    ) -> Result<&'a str, ParamsError> {
        value.as_str().ok_or_else(|| {
            ParamsError::new(
                path.clone(),
                ParamsErrorKind::WrongType {
                    expected: format!("a string, one of {}", crate::error::quoted_list(valid)),
                    got: describe(value),
                },
            )
        })
    }

    /// The `kind` of a tagged variant's object, which must be present and a
    /// string.
    pub fn kind<'a>(
        map: &'a Map<String, Value>,
        path: &ParamPath,
        valid: &[&'static str],
    ) -> Result<&'a str, ParamsError> {
        match map.get("kind") {
            None => Err(ParamsError::new(
                path.clone(),
                ParamsErrorKind::MissingKind {
                    valid: valid.to_vec(),
                },
            )),
            Some(value) => unit_variant(value, &path.key("kind"), valid),
        }
    }

    /// The default of a tagged variant's field: its Rust type's `Default`.
    pub fn variant_field_default<T: VariantField>() -> T {
        T::default()
    }

    /// A tagged variant's field type: one with a `Default`, which the field
    /// takes when a value leaves it out and when a property sheet switches
    /// to the variant.
    #[diagnostic::on_unimplemented(
        message = "`{Self}` has no `Default`, which a tagged variant's field needs: \
                   it is the field's default",
        note = "a unit enum gets one with `#[derive(Default)]` and `#[default]` on a variant"
    )]
    pub trait VariantField: Default {}

    impl<T: Default> VariantField for T {}

    /// A field that a bool-form `show_if = "field"` names.
    #[diagnostic::on_unimplemented(
        message = "`{Self}` is not a bool, so `show_if = \"field\"` cannot name it; \
                   use `show_if = \"field == value\"`"
    )]
    pub trait BoolField {}

    impl BoolField for bool {}

    /// Compiles only for a bool: the field a bool-form `show_if` names.
    pub fn require_bool<T: BoolField>() {}

    /// An integer range limit for a field of type `T`.
    pub fn int_limit<T: NumericField>(value: i128) -> Limit {
        T::limit_from_int(value)
    }

    /// A floating range limit, which only a floating field takes.
    pub fn float_limit<T: FloatField>(value: f64) -> Limit {
        Limit::Float(value)
    }

    /// Whether an integer `range` limit is a value of a field of type `T`:
    /// within an integer type's bounds, or a float type's finite values.
    pub const fn int_limit_fits<T: NumericField>(value: i128) -> bool {
        match T::INTEGER_BOUNDS {
            Some((min, max)) => min <= value && value <= max,
            None => float_limit_fits::<T>(value as f64),
        }
    }

    /// Whether a float `range` limit is within a field of type `T`'s finite
    /// values.
    pub const fn float_limit_fits<T: NumericField>(value: f64) -> bool {
        T::FINITE_BOUNDS.0 <= value && value <= T::FINITE_BOUNDS.1
    }

    /// Compiles only for a numeric field: `log_scale` needs one.
    pub fn require_numeric<T: NumericField>() {}

    /// Compiles only for a floating field: `allow_non_finite` needs one.
    pub fn require_float<T: FloatField>() {}
}
