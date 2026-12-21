// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The op choice field type: an op of a family together with that op's own
//! params, and the family that supplies the members.

use std::fmt;
use std::marker::PhantomData;

use serde_json::{Map, Value};

use crate::error::{ParamPath, ParamsError};
use crate::field::{ParamField, ValueField};
use crate::schema::{Constraints, FieldType, OpChoiceType};
use crate::sheet::checked;

/// An op family: a set of ops with one interface, from which an
/// [`OpChoice`] field picks one.
///
/// This crate depends on no op, so the family's members, with the schemas
/// of their params, are supplied by its implementation, which the registry
/// of ops provides. [`choice_type`](Self::choice_type) is called whenever a
/// schema of a field that names the family is built, and whenever such a
/// field's value is read or checked.
pub trait OpFamily: 'static {
    /// The family's members and the member a new value names.
    fn choice_type() -> OpChoiceType;
}

/// A param that picks an op of the family `F` and holds that op's own
/// params: `{ "op": <member id>, "params": {…} }` on the wire.
///
/// The params are kept as a JSON object, checked against the member's
/// schema and with every key present, since their Rust type is the member's
/// and this crate knows none; the registry of ops turns the value into the
/// configured op. A value names a member of `F` and its params fit that
/// member's schema, which [`OpChoice::new`] and reading the field from JSON
/// both check.
pub struct OpChoice<F> {
    op: String,
    params: Value,
    family: PhantomData<fn() -> F>,
}

impl<F: OpFamily> OpChoice<F> {
    /// The value that names the member `op` with `params`, an object whose
    /// missing keys take the member's defaults, checked against the member's
    /// schema: its types, ranges and variant names.
    ///
    /// # Errors
    ///
    /// A [`ParamsError`] naming the fault: an `op` that is not a member of
    /// `F` at `op`, a param that does not fit at its path under `params`.
    pub fn new(op: &str, params: Value) -> Result<Self, ParamsError> {
        let mut value = Map::new();
        value.insert("op".to_owned(), Value::String(op.to_owned()));
        value.insert("params".to_owned(), params);
        Self::from_field_value(&Value::Object(value), &ParamPath::root())
    }

    /// The id of the member the value names.
    pub fn op(&self) -> &str {
        &self.op
    }

    /// The member's params, a JSON object with a key per param.
    pub fn params(&self) -> &Value {
        &self.params
    }
}

/// The family's default member, at its params' defaults. A family whose
/// default names no member gives its first member, and a family with no
/// member a value naming none, which reading it back refuses.
impl<F: OpFamily> Default for OpChoice<F> {
    fn default() -> Self {
        let value = FieldType::OpChoice(F::choice_type()).default_value();
        Self {
            op: value
                .get("op")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            params: value.get("params").cloned().unwrap_or(Value::Null),
            family: PhantomData,
        }
    }
}

impl<F> Clone for OpChoice<F> {
    fn clone(&self) -> Self {
        Self {
            op: self.op.clone(),
            params: self.params.clone(),
            family: PhantomData,
        }
    }
}

impl<F> PartialEq for OpChoice<F> {
    fn eq(&self, other: &Self) -> bool {
        self.op == other.op && self.params == other.params
    }
}

impl<F> fmt::Debug for OpChoice<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpChoice")
            .field("op", &self.op)
            .field("params", &self.params)
            .finish()
    }
}

impl<F: OpFamily> ValueField for OpChoice<F> {
    fn field_type() -> FieldType {
        FieldType::OpChoice(F::choice_type())
    }

    fn to_field_value(&self) -> Value {
        let mut out = Map::new();
        out.insert("op".to_owned(), Value::String(self.op.clone()));
        out.insert("params".to_owned(), self.params.clone());
        Value::Object(out)
    }
}

/// Read whole, as a tagged variant is: a value replaces the field, and a
/// param its `params` leaves out takes the member's default. The params are
/// checked against the member's schema when read, ranges included, since
/// there is no Rust type to check them later.
impl<F: OpFamily> ParamField for OpChoice<F> {
    fn from_field_value(value: &Value, path: &ParamPath) -> Result<Self, ParamsError> {
        let field_type = <Self as ValueField>::field_type();
        let value = checked(&field_type, &Constraints::default(), value, None, path)?;
        Ok(Self {
            op: value
                .get("op")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            params: value.get("params").cloned().unwrap_or(Value::Null),
            family: PhantomData,
        })
    }

    fn check_field(&self, _: &Constraints, path: &ParamPath) -> Result<(), ParamsError> {
        let field_type = <Self as ValueField>::field_type();
        checked(
            &field_type,
            &Constraints::default(),
            &self.to_field_value(),
            None,
            path,
        )
        .map(|_| ())
    }
}
