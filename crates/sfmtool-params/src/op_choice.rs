// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The op choice field type: an op of a family together with that op's own
//! params, and the family that supplies the members.

use std::fmt;
use std::marker::PhantomData;

use serde_json::{Map, Value};

use crate::error::{ParamPath, ParamsError};
use crate::field::{ParamField, ValueField};
use crate::schema::{Constraints, FieldType, OpChoiceType, Schema};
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
/// schema, since their Rust type is the member's and this crate knows none;
/// the registry of ops turns the value into the configured op. The value on
/// the wire holds only the params it was given ([`given`](Self::given)), for
/// an op that does something else when a param is given than when it is left
/// at its default, so writing a value and reading it back keeps the two
/// apart; [`params`](Self::params) has every param. A value names a member of
/// `F` and its params fit that member's schema, which [`OpChoice::new`] and
/// reading the field from JSON both check.
pub struct OpChoice<F> {
    op: String,
    params: Value,
    given: Value,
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

    /// The choice of `value`, `{ "op", "params" }` as the check of the field
    /// gives it, or the family's default value: its params are the given
    /// ones, and fit the member's schema.
    fn of_checked(value: &Value) -> Self {
        let op = value.get("op").and_then(Value::as_str).unwrap_or_default();
        let given = value
            .get("params")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let params = match F::choice_type().member(op) {
            Some(member) => with_defaults(&member.params, &given),
            None => given.clone(),
        };
        Self {
            op: op.to_owned(),
            params,
            given,
            family: PhantomData,
        }
    }

    /// The id of the member the value names.
    pub fn op(&self) -> &str {
        &self.op
    }

    /// The member's params, a JSON object with a key per param.
    pub fn params(&self) -> &Value {
        &self.params
    }

    /// The member's params as the value gave them: an object with the keys
    /// it had, empty where `params` was left out. Reading it as the member's
    /// params gives [`Self::params`].
    pub fn given(&self) -> &Value {
        &self.given
    }
}

/// `given`, params that fit `schema`, with each param it lacks at its
/// default, at every level of nested structs.
fn with_defaults(schema: &Schema, given: &Value) -> Value {
    let mut out = Map::new();
    for field in &schema.fields {
        let value = match (given.get(field.name), &field.field_type) {
            (Some(given), FieldType::Struct(inner)) => {
                // A nested struct's defaults are the field's own.
                let mut inner = inner.clone();
                for nested in &mut inner.fields {
                    if let Some(default) = field.default.get(nested.name) {
                        nested.default = default.clone();
                    }
                }
                with_defaults(&inner, given)
            }
            (Some(given), _) => given.clone(),
            (None, _) => field.default.clone(),
        };
        out.insert(field.name.to_owned(), value);
    }
    Value::Object(out)
}

/// The family's default member, at its params' defaults. A family whose
/// default names no member gives its first member, and a family with no
/// member a value naming none, which reading it back refuses.
impl<F: OpFamily> Default for OpChoice<F> {
    fn default() -> Self {
        let value = FieldType::OpChoice(F::choice_type()).default_value();
        Self::of_checked(&value)
    }
}

impl<F> Clone for OpChoice<F> {
    fn clone(&self) -> Self {
        Self {
            op: self.op.clone(),
            params: self.params.clone(),
            given: self.given.clone(),
            family: PhantomData,
        }
    }
}

impl<F> PartialEq for OpChoice<F> {
    fn eq(&self, other: &Self) -> bool {
        self.op == other.op && self.params == other.params && self.given == other.given
    }
}

impl<F> fmt::Debug for OpChoice<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpChoice")
            .field("op", &self.op)
            .field("params", &self.params)
            .field("given", &self.given)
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
        out.insert("params".to_owned(), self.given.clone());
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
        let value = checked(
            &field_type,
            &Constraints::default(),
            value,
            None,
            false,
            path,
        )?;
        Ok(Self::of_checked(&value))
    }

    fn check_field(&self, _: &Constraints, path: &ParamPath) -> Result<(), ParamsError> {
        let field_type = <Self as ValueField>::field_type();
        checked(
            &field_type,
            &Constraints::default(),
            &self.to_field_value(),
            None,
            false,
            path,
        )
        .map(|_| ())
    }
}
