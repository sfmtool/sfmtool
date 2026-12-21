// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The type-erased op, provided for every [`Op`].

use sfmtool_params::serde_json::Value;
use sfmtool_params::{Params, Schema, Values};
use sfmtool_progress::Progress;

use crate::error::OpError;
use crate::object::ObjectValue;
use crate::op::{Op, OpContext, OpMeta};
use crate::port::{Port, Ports};

/// What a [`DynOp`] run gives: its output objects, one per output port in
/// order, and its values as JSON, as [`Values::to_value`] writes them.
#[derive(Debug, Clone)]
pub struct DynRun {
    /// One object per output port.
    pub outputs: Vec<ObjectValue>,
    /// The run's values.
    pub values: Value,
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
    /// As [`DynOp::check`], then what the run fails on.
    fn run(
        &self,
        inputs: &[ObjectValue],
        params: &Value,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<DynRun, OpError>;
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
        let (outputs, values) = T::run(inputs, &params, ctx, progress)?;
        Ok(DynRun {
            outputs: outputs.into_objects(),
            values: values.to_value(),
        })
    }
}
