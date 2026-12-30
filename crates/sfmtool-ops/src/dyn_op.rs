// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The type-erased op, provided for every [`Op`].

use std::fmt;

use sfmtool_params::serde_json::Value;
use sfmtool_params::{Params, Schema, Values};
use sfmtool_progress::Progress;

use crate::context::OpContext;
use crate::error::OpError;
use crate::object::ObjectValue;
use crate::op::{Op, OpMeta};
use crate::output::OutputValue;
use crate::port::{Inputs, Outputs, Port};
use crate::reconstruction::refuse_pending_edits;
use crate::text::OpText;

/// What a [`DynOp`] run gives: its outputs, one per output port in order, its
/// values as JSON, as [`Values::to_value`] writes them, and what it did in
/// words.
#[derive(Debug, Clone)]
pub struct DynRun {
    /// One output per output port: for a port that replaces an input, the
    /// input's next version or that the input stands unchanged, and for a port
    /// of new objects, those objects.
    pub outputs: Vec<OutputValue>,
    /// The run's values.
    pub values: Value,
    /// [`Op::text`] of the run, or [`Op::unchanged_text`] of one that changed
    /// nothing.
    pub text: OpText,
}

/// An [`Op`] with its types erased, which the [registry](crate::registry)
/// holds and every surface calls: ports as [`ObjectValue`]s, params and
/// values as JSON. A wrong object, a wrong count of objects or a bad param is
/// an [`OpError`], never a panic.
pub trait DynOp: Send + Sync {
    /// [`Op::ID`].
    fn id(&self) -> &'static str;
    /// [`Op::meta`].
    fn meta(&self) -> OpMeta;
    /// The schema of the params.
    fn params_schema(&self) -> Schema;
    /// The schema of the values.
    fn values_schema(&self) -> Schema;
    /// The input ports, in the order [`DynOp::run`] takes their objects.
    fn inputs(&self) -> &'static [Port];
    /// The output ports, in the order [`DynRun::outputs`] holds them.
    fn outputs(&self) -> &'static [Port];
    /// [`Op::check_params`] on `params`, after reading them.
    ///
    /// # Errors
    ///
    /// [`OpError::Params`] naming the param's path, then the op's own
    /// refusal.
    fn check_params(&self, params: &Value) -> Result<(), OpError>;
    /// [`Op::check`] on `inputs` and `params`, after reading them.
    ///
    /// # Errors
    ///
    /// [`OpError::PortCount`] or [`OpError::WrongObjectType`] for the
    /// objects, [`OpError::Params`] naming the param's path for the params,
    /// then the op's own refusal.
    fn check(&self, inputs: &[ObjectValue], params: &Value) -> Result<(), OpError>;
    /// Reads `inputs` and `params`, checks them as [`DynOp::check`] does, and
    /// runs the op.
    ///
    /// # Errors
    ///
    /// As [`DynOp::check`], then [`OpError::Cancelled`] for a run that was
    /// asked to stop, and what the run fails on; and
    /// [`OpError::UnexpectedOutput`] for an op that breaks the rule of
    /// [`Op::run`] on pending edits.
    fn run(
        &self,
        inputs: &[ObjectValue],
        params: &Value,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<DynRun, OpError>;
}

/// An op's id.
impl fmt::Debug for dyn DynOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

/// Two ops are the same op when they have the same id.
impl PartialEq for dyn DynOp {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

/// Reads the typed inputs and params of `T`.
fn read<T: Op>(inputs: &[ObjectValue], params: &Value) -> Result<(T::Inputs, T::Params), OpError> {
    let inputs = T::Inputs::from_objects(inputs)?;
    let params = T::Params::from_value(params)?;
    Ok((inputs, params))
}

/// Whether every one of `outputs`, and there is one, replaces an input and
/// changed nothing in it.
fn changed_nothing(outputs: &[OutputValue]) -> bool {
    let unchanged = |output: &OutputValue| match output {
        OutputValue::Unchanged => true,
        OutputValue::Next { only_merged, .. } => *only_merged,
        OutputValue::New(_) => false,
    };
    !outputs.is_empty() && outputs.iter().all(unchanged)
}

impl<T: Op> DynOp for T {
    fn id(&self) -> &'static str {
        T::ID
    }

    fn meta(&self) -> OpMeta {
        T::meta()
    }

    fn params_schema(&self) -> Schema {
        <T::Params as Params>::schema()
    }

    fn values_schema(&self) -> Schema {
        <T::Values as Values>::schema()
    }

    fn inputs(&self) -> &'static [Port] {
        T::Inputs::PORTS
    }

    fn outputs(&self) -> &'static [Port] {
        T::Outputs::PORTS
    }

    fn check_params(&self, params: &Value) -> Result<(), OpError> {
        T::check_params(&T::Params::from_value(params)?)
    }

    fn check(&self, inputs: &[ObjectValue], params: &Value) -> Result<(), OpError> {
        let (inputs, params) = read::<T>(inputs, params)?;
        T::check(&inputs, &params)
    }

    fn run(
        &self,
        inputs: &[ObjectValue],
        params: &Value,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<DynRun, OpError> {
        let (typed, params) = read::<T>(inputs, params)?;
        T::check(&typed, &params)?;
        let (outputs, values) = T::run(typed, &params, ctx, progress)?;
        let outputs = outputs.into_values();
        refuse_pending_edits(self, inputs, &outputs)?;
        let text = if changed_nothing(&outputs) {
            T::unchanged_text(&params, &values)
        } else {
            T::text(&params, &values)
        };
        Ok(DynRun {
            text,
            outputs,
            values: values.to_value(),
        })
    }
}
