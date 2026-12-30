// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The traits a field's Rust type and a settings struct implement, and the
//! implementations for the Rust types a field can have.

use serde_json::Value;

use crate::error::{describe, ParamPath, ParamsError, ParamsErrorKind};
use crate::schema::{Constraints, FieldType, FloatWidth, Limit, Range, Schema};

/// A Rust type that a schema can describe and write as JSON: the part of a
/// field that a settings field and a value field share.
///
/// Implemented here for `bool`, the integer types, `f32`, `f64`, `String`,
/// `&str`, `Option<T>`, `Vec<T>`, `Box<T>`, `[T; N]` and `PerElement<E, T>`, by
/// `#[derive(Params)]` for a settings struct or enum, and by
/// `#[derive(Values)]` for a type a run reports. A settings field's Rust type
/// also implements [`ParamField`], which reads and checks a value; a value
/// field's need not, since a value is only written.
pub trait ValueField {
    /// Whether [`field_type`](Self::field_type) is a
    /// [`FieldType::Struct`], which the derives set; read where a value is
    /// written without building its schema.
    #[doc(hidden)]
    const IS_STRUCT: bool = false;

    /// Whether this type is a struct with a field whose wire name is `kind`,
    /// which the derives set. The `Values` derive refuses such a struct as a
    /// variant's unnamed field, where that field would overwrite the
    /// variant's `"kind"` tag.
    #[doc(hidden)]
    const HAS_KIND_FIELD: bool = false;

    /// Whether this type is a struct with a field whose wire name is `index`,
    /// which the derives set. [`PerElement`](crate::PerElement) refuses such
    /// a struct as its entry, where that field would overwrite the index of the
    /// element.
    #[doc(hidden)]
    const HAS_INDEX_FIELD: bool = false;

    /// What the schema says a field of this type holds.
    fn field_type() -> FieldType;

    /// The value as JSON. A non-finite float is the string `"inf"`, `"-inf"`
    /// or `"nan"`, and a `None` is `null`.
    fn to_field_value(&self) -> Value;
}

/// A Rust type that can be the type of a settings field: it has a
/// [`FieldType`] and a JSON form ([`ValueField`]), reads itself from a JSON
/// value, and checks itself against a field's [`Constraints`].
///
/// Implemented here for `bool`, the integer types, `f32`, `f64`, `String`,
/// `Option<T>` and `Vec<T>`, for [`OpChoice`](crate::OpChoice), and by
/// `#[derive(Params)]` for a struct or an enum. The method names differ from
/// [`Params`]'s so that a struct, which implements both, has no two methods
/// of one name.
pub trait ParamField: ValueField + Sized {
    /// The field type of a field whose default is `defaults`. For a struct,
    /// its fields' defaults are read from `defaults`, since
    /// [`update_from_field_value`](Self::update_from_field_value) keeps them
    /// when a partial object leaves them out; every other type gives
    /// [`field_type`](ValueField::field_type), so a struct under an `Option`
    /// or a `Vec`, which is built from its own `Default`, keeps that type's
    /// defaults.
    fn field_type_from(defaults: &Self) -> FieldType {
        let _ = defaults;
        <Self as ValueField>::field_type()
    }

    /// The value a JSON value holds, at `path` in the whole value. This reads
    /// the value's form only: the type, the keys, an integer that fits the
    /// Rust type, a known variant. Ranges and finiteness are
    /// [`check_field`](Self::check_field)'s.
    fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError>;

    /// Sets `self` from a JSON value. A struct keeps each field the value has
    /// no key for, so a partial object changes only the fields it names;
    /// every other type is replaced whole.
    fn update_from_field_value(
        &mut self,
        value: &Value,
        path: &ParamPath,
    ) -> Result<(), ParamsError> {
        *self = Self::from_field_value(value, path)?;
        Ok(())
    }

    /// Checks the value against a field's range and finiteness, and the
    /// fields of a struct or variant against their own.
    fn check_field(&self, constraints: &Constraints, path: &ParamPath) -> Result<(), ParamsError>;
}

/// A settings struct: one that `#[derive(Params)]` describes.
///
/// The derive implements [`schema_from`](Self::schema_from); the other
/// methods are built on it and on [`ParamField`], which the derive also
/// implements. A settings struct implements `Default`, which gives each
/// field's default.
pub trait Params: ParamField + Default {
    /// The struct's fields, with their field types, defaults and attributes,
    /// the defaults those of `Self::default()`.
    fn schema() -> Schema {
        Self::schema_from(&Self::default())
    }

    /// The struct's fields, with each default read from `defaults`, and the
    /// defaults of a nested struct's fields from `defaults`' value of it, at
    /// every depth: the values [`from_value`](Self::from_value) gives a key
    /// that is missing when it starts from `defaults`.
    fn schema_from(defaults: &Self) -> Schema;

    /// The value as a JSON object, one key per field the schema lists.
    fn to_value(&self) -> Value {
        self.to_field_value()
    }

    /// The value a JSON object gives, checked. A key the object does not have
    /// takes the field's value from `Self::default()`; a key the schema does
    /// not know is refused.
    fn from_value(value: &Value) -> Result<Self, ParamsError> {
        let mut out = Self::default();
        out.update_from_field_value(value, &ParamPath::root())?;
        out.check()?;
        Ok(out)
    }

    /// Checks every range and every float's finiteness, for a value a Rust
    /// caller built directly.
    fn check(&self) -> Result<(), ParamsError> {
        self.check_field(&Constraints::default(), &ParamPath::root())
    }
}

/// A [`ParamField`] that is a number, or a list or optional value of
/// numbers: a field that takes `range` and `log_scale`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a number, so its field takes no `range` or `log_scale`"
)]
pub trait NumericField: ParamField {
    /// The smallest and largest finite values of the type, as `f64`: the
    /// bounds a float `range` limit must be within.
    const FINITE_BOUNDS: (f64, f64);

    /// An integer type's smallest and largest values, exactly; `None` for a
    /// float type, whose integer limits are read as floats.
    const INTEGER_BOUNDS: Option<(i128, i128)>;

    /// The range limit an integer literal in `range = …` gives a field of
    /// this type: an integer one for an integer field, a float one for a
    /// float field.
    fn limit_from_int(value: i128) -> Limit;
}

/// A [`NumericField`] that is a float: a field that takes a float limit in
/// its `range` and `allow_non_finite`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a float, so its field takes no float `range` limit or `allow_non_finite`"
)]
pub trait FloatField: NumericField {}

pub(crate) fn wrong_type(path: &ParamPath, expected: &str, value: &Value) -> ParamsError {
    ParamsError::new(
        path.clone(),
        ParamsErrorKind::WrongType {
            expected: expected.to_owned(),
            got: describe(value),
        },
    )
}

fn out_of_range(path: &ParamPath, value: String, range: Range) -> ParamsError {
    ParamsError::new(path.clone(), ParamsErrorKind::OutOfRange { value, range })
}

impl ValueField for bool {
    fn field_type() -> FieldType {
        FieldType::Bool
    }

    fn to_field_value(&self) -> Value {
        Value::Bool(*self)
    }
}

impl ParamField for bool {
    fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError> {
        value
            .as_bool()
            .ok_or_else(|| wrong_type(path, "a boolean", value))
    }

    fn check_field(&self, _: &Constraints, _: &ParamPath) -> Result<(), ParamsError> {
        Ok(())
    }
}

impl ValueField for String {
    fn field_type() -> FieldType {
        FieldType::String
    }

    fn to_field_value(&self) -> Value {
        Value::String(self.clone())
    }
}

impl ParamField for String {
    fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError> {
        value
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| wrong_type(path, "a string", value))
    }

    fn check_field(&self, _: &Constraints, _: &ParamPath) -> Result<(), ParamsError> {
        Ok(())
    }
}

/// The whole number a JSON number holds, if it is from `min` to `max`. A
/// float with no fraction counts, as JSON Schema's `integer` counts it.
pub(crate) fn integer_of(
    value: &Value,
    path: &ParamPath,
    min: i128,
    max: i128,
) -> Result<i128, ParamsError> {
    let Value::Number(n) = value else {
        return Err(wrong_type(path, "an integer", value));
    };
    let whole = if let Some(i) = n.as_i64() {
        Some(i128::from(i))
    } else if let Some(u) = n.as_u64() {
        Some(i128::from(u))
    } else {
        match n.as_f64() {
            // Below 2^127, the cast is exact for a float with no fraction.
            Some(x) if x.fract() == 0.0 && x.abs() < 1.0e38 => Some(x as i128),
            // A whole float beyond that is outside every integer type.
            Some(x) if x.fract() == 0.0 => None,
            _ => return Err(wrong_type(path, "an integer", value)),
        }
    };
    match whole {
        Some(i) if (min..=max).contains(&i) => Ok(i),
        _ => Err(out_of_range(
            path,
            n.to_string(),
            Range {
                start: Some(Limit::Integer(min)),
                end: Some(Limit::Integer(max)),
                end_inclusive: true,
            },
        )),
    }
}

macro_rules! integer_field {
    ($($t:ty),*) => {$(
        impl ValueField for $t {
            fn field_type() -> FieldType {
                FieldType::Integer {
                    min: <$t>::MIN as i128,
                    max: <$t>::MAX as i128,
                }
            }

            fn to_field_value(&self) -> Value {
                Value::from(*self)
            }
        }

        impl ParamField for $t {
            fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError> {
                let i = integer_of(value, path, <$t>::MIN as i128, <$t>::MAX as i128)?;
                // Exact: `integer_of` checked that `i` is in the type's range.
                Ok(i as $t)
            }

            fn check_field(&self, constraints: &Constraints, path: &ParamPath) -> Result<(), ParamsError> {
                match constraints.range {
                    Some(range) if !range.contains_integer(*self as i128) => {
                        Err(out_of_range(path, self.to_string(), range))
                    }
                    _ => Ok(()),
                }
            }
        }

        impl NumericField for $t {
            const FINITE_BOUNDS: (f64, f64) = (<$t>::MIN as f64, <$t>::MAX as f64);
            const INTEGER_BOUNDS: Option<(i128, i128)> = Some((<$t>::MIN as i128, <$t>::MAX as i128));

            fn limit_from_int(value: i128) -> Limit {
                Limit::Integer(value)
            }
        }
    )*};
}

integer_field!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

/// The float a JSON value holds: a number, or one of the strings `"inf"`,
/// `"-inf"` and `"nan"`.
fn float_of(value: &Value, path: &ParamPath) -> Result<f64, ParamsError> {
    match value {
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| wrong_type(path, "a number", value)),
        Value::String(s) => match s.as_str() {
            "inf" => Ok(f64::INFINITY),
            "-inf" => Ok(f64::NEG_INFINITY),
            "nan" => Ok(f64::NAN),
            _ => Err(wrong_type(path, "a number", value)),
        },
        _ => Err(wrong_type(path, "a number", value)),
    }
}

/// A float as JSON: a number, or a string for a non-finite one.
fn float_value(x: f64) -> Value {
    if x.is_nan() {
        Value::String("nan".to_owned())
    } else if x == f64::INFINITY {
        Value::String("inf".to_owned())
    } else if x == f64::NEG_INFINITY {
        Value::String("-inf".to_owned())
    } else {
        Value::from(x)
    }
}

fn check_float(x: f64, constraints: &Constraints, path: &ParamPath) -> Result<(), ParamsError> {
    if !x.is_finite() {
        return if constraints.allow_non_finite {
            Ok(())
        } else {
            Err(ParamsError::new(
                path.clone(),
                ParamsErrorKind::NotFinite { value: x },
            ))
        };
    }
    match constraints.range {
        Some(range) if !range.contains_float(x) => Err(out_of_range(path, format!("{x:?}"), range)),
        _ => Ok(()),
    }
}

impl ValueField for f64 {
    fn field_type() -> FieldType {
        FieldType::Float {
            width: FloatWidth::F64,
        }
    }

    fn to_field_value(&self) -> Value {
        float_value(*self)
    }
}

impl ParamField for f64 {
    fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError> {
        float_of(value, path)
    }

    fn check_field(&self, constraints: &Constraints, path: &ParamPath) -> Result<(), ParamsError> {
        check_float(*self, constraints, path)
    }
}

impl ValueField for f32 {
    fn field_type() -> FieldType {
        FieldType::Float {
            width: FloatWidth::F32,
        }
    }

    /// Through the shortest decimal that reads back as this `f32`, so `0.1`
    /// is written `0.1` rather than `0.10000000149011612`.
    fn to_field_value(&self) -> Value {
        if self.is_finite() {
            float_value(self.to_string().parse::<f64>().unwrap_or(f64::from(*self)))
        } else {
            float_value(f64::from(*self))
        }
    }
}

impl ParamField for f32 {
    fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError> {
        let x = float_of(value, path)?;
        let narrowed = x as f32;
        if x.is_finite() && !narrowed.is_finite() {
            return Err(out_of_range(
                path,
                format!("{x:?}"),
                Range {
                    start: Some(Limit::Float(f64::from(f32::MIN))),
                    end: Some(Limit::Float(f64::from(f32::MAX))),
                    end_inclusive: true,
                },
            ));
        }
        Ok(narrowed)
    }

    fn check_field(&self, constraints: &Constraints, path: &ParamPath) -> Result<(), ParamsError> {
        check_float(f64::from(*self), constraints, path)
    }
}

impl NumericField for f64 {
    const FINITE_BOUNDS: (f64, f64) = (f64::MIN, f64::MAX);
    const INTEGER_BOUNDS: Option<(i128, i128)> = None;

    fn limit_from_int(value: i128) -> Limit {
        Limit::Float(value as f64)
    }
}

impl NumericField for f32 {
    const FINITE_BOUNDS: (f64, f64) = (f32::MIN as f64, f32::MAX as f64);
    const INTEGER_BOUNDS: Option<(i128, i128)> = None;

    fn limit_from_int(value: i128) -> Limit {
        Limit::Float(value as f64)
    }
}

impl FloatField for f64 {}
impl FloatField for f32 {}

impl<T: ValueField> ValueField for Option<T> {
    fn field_type() -> FieldType {
        FieldType::Optional(Box::new(T::field_type()))
    }

    fn to_field_value(&self) -> Value {
        match self {
            Some(inner) => inner.to_field_value(),
            None => Value::Null,
        }
    }
}

impl<T: ParamField> ParamField for Option<T> {
    fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError> {
        match value {
            Value::Null => Ok(None),
            _ => T::from_field_value(value, path).map(Some),
        }
    }

    fn check_field(&self, constraints: &Constraints, path: &ParamPath) -> Result<(), ParamsError> {
        match self {
            Some(inner) => inner.check_field(constraints, path),
            None => Ok(()),
        }
    }
}

impl<T: ValueField> ValueField for Vec<T> {
    fn field_type() -> FieldType {
        FieldType::List(Box::new(T::field_type()))
    }

    fn to_field_value(&self) -> Value {
        Value::Array(self.iter().map(ValueField::to_field_value).collect())
    }
}

impl<T: ParamField> ParamField for Vec<T> {
    fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError> {
        let Value::Array(items) = value else {
            return Err(wrong_type(path, "a list", value));
        };
        items
            .iter()
            .enumerate()
            .map(|(i, item)| T::from_field_value(item, &path.index(i)))
            .collect()
    }

    fn check_field(&self, constraints: &Constraints, path: &ParamPath) -> Result<(), ParamsError> {
        self.iter()
            .enumerate()
            .try_for_each(|(i, item)| item.check_field(constraints, &path.index(i)))
    }
}

impl<T: NumericField> NumericField for Option<T> {
    const FINITE_BOUNDS: (f64, f64) = T::FINITE_BOUNDS;
    const INTEGER_BOUNDS: Option<(i128, i128)> = T::INTEGER_BOUNDS;

    fn limit_from_int(value: i128) -> Limit {
        T::limit_from_int(value)
    }
}

impl<T: NumericField> NumericField for Vec<T> {
    const FINITE_BOUNDS: (f64, f64) = T::FINITE_BOUNDS;
    const INTEGER_BOUNDS: Option<(i128, i128)> = T::INTEGER_BOUNDS;

    fn limit_from_int(value: i128) -> Limit {
        T::limit_from_int(value)
    }
}

impl<T: FloatField> FloatField for Option<T> {}
impl<T: FloatField> FloatField for Vec<T> {}

impl ValueField for &str {
    fn field_type() -> FieldType {
        FieldType::String
    }

    fn to_field_value(&self) -> Value {
        Value::String((*self).to_owned())
    }
}

impl<T: ValueField> ValueField for Box<T> {
    const IS_STRUCT: bool = T::IS_STRUCT;
    const HAS_KIND_FIELD: bool = T::HAS_KIND_FIELD;
    const HAS_INDEX_FIELD: bool = T::HAS_INDEX_FIELD;

    fn field_type() -> FieldType {
        T::field_type()
    }

    fn to_field_value(&self) -> Value {
        (**self).to_field_value()
    }
}

/// A fixed-size array is a list: the schema does not state its length.
impl<T: ValueField, const N: usize> ValueField for [T; N] {
    fn field_type() -> FieldType {
        FieldType::List(Box::new(T::field_type()))
    }

    fn to_field_value(&self) -> Value {
        Value::Array(self.iter().map(ValueField::to_field_value).collect())
    }
}

/// What a run reports: a struct that `#[derive(Values)]` describes, whose
/// fields are an operation's **values**.
///
/// A values struct is described in the schema language of a settings struct
/// and written by the same JSON writer, but it is never read back from JSON
/// and has no default, so it needs no `Default` and no [`ParamField`]. Its
/// schema states no default (each field's [`Field::default`](crate::Field)
/// is `null`) and no range, and every float in it may be non-finite: a
/// measured value is reported as it was measured, never refused for leaving a
/// range. A value a run can leave unmeasured is an `Option`, `null` on the
/// wire. [`Schema::check_values`](crate::Schema::check_values) checks a
/// written value against the schema's form.
pub trait Values: ValueField {
    /// The struct's fields, with their field types, units and docs.
    fn schema() -> Schema;

    /// The value as a JSON object, one key per field the schema lists.
    fn to_value(&self) -> Value {
        self.to_field_value()
    }
}
