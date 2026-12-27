// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The type-erased op, provided for every [`Op`].

use std::fmt;

use sfmtool_params::serde_json::Value;
use sfmtool_params::{Params, Schema, Values};
use sfmtool_progress::Progress;

use crate::context::{OpContext, OpReads, Resources};
use crate::error::OpError;
use crate::object::{ObjectValue, OutputValue};
use crate::op::{Op, OpMeta};
use crate::port::{Inputs, Outputs, Port};
use crate::text::OpText;

/// What a [`DynOp`] run gives: its outputs, one per output port in order, its
/// values as JSON, as [`Values::to_value`] writes them, and what it did in
/// words.
#[derive(Debug, Clone)]
pub struct DynRun {
    /// One output per output port: the input's next version, or that the
    /// input stands unchanged.
    pub outputs: Vec<OutputValue>,
    /// The run's values.
    pub values: Value,
    /// [`Op::text`] of the run.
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
    /// What a run reads besides its ports at any settings: the op's
    /// declaration. An [`OpContext`] that holds all of it serves every run.
    fn reads(&self) -> OpReads;
    /// What a run at `params` reads besides its ports, which its
    /// [`OpContext`] has to hold: [`Op::run_reads`] on `params`, after
    /// reading and checking them, as [`Resources::narrow`] gives it. It
    /// names no resource that [`DynOp::reads`] does not.
    ///
    /// # Errors
    ///
    /// As [`DynOp::check_params`].
    fn run_reads(&self, params: &Value) -> Result<OpReads, OpError>;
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
    /// As [`DynOp::check`], then [`OpError::MissingResource`] where `ctx`
    /// lacks a resource that [`DynOp::run_reads`] names at `params`, then
    /// [`OpError::Cancelled`] for a run that was asked to stop, and what the
    /// run fails on.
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

    fn reads(&self) -> OpReads {
        <T::Resources<'static> as Resources<'static>>::READS
    }

    fn run_reads(&self, params: &Value) -> Result<OpReads, OpError> {
        let params = T::Params::from_value(params)?;
        T::check_params(&params)?;
        let reads = T::run_reads(&params);
        Ok(<T::Resources<'static> as Resources<'static>>::narrow(reads))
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
        let (inputs, params) = read::<T>(inputs, params)?;
        T::check(&inputs, &params)?;
        let resources = T::Resources::for_run(ctx, T::run_reads(&params))?;
        let (outputs, values) = T::run(inputs, &params, resources, ctx, progress)?;
        Ok(DynRun {
            text: T::text(&params, &values),
            outputs: outputs.into_values(),
            values: values.to_value(),
        })
    }
}
