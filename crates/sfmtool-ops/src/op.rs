// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The `Op` trait: one op's id, metadata, params, ports and values.

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_params::serde_json::Value;
use sfmtool_params::{Params, ParamsError, Values};
use sfmtool_progress::Progress;

use crate::error::OpError;
use crate::port::Ports;

/// What a surface shows of an op.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpMeta {
    /// The op's title, as a menu, a button and the Action Log name it.
    pub title: &'static str,
    /// What the op does, in a sentence or two.
    pub doc: &'static str,
    /// What the op is best at, when it does poorly or leaves its input as it
    /// was, and what it costs beside the other members of its family, for a
    /// reader choosing between them. Empty for an op that is in no family,
    /// which is no alternative to another.
    pub good_for: &'static str,
}

/// What a run shares with other runs: the decoded photographs of the
/// reconstruction's images, one per image in its order, and the pool their
/// region reads reserve from.
#[derive(Clone, Copy)]
pub struct OpContext<'a> {
    /// One view per image of the reconstruction, in its order.
    pub images: &'a [ProjectedImage<'a>],
    /// The pool the run's region reads reserve from.
    pub pool: &'a RegionPool,
}

/// One op. Its associated types say what it takes and gives: settings
/// ([`Op::Params`]), the objects it reads ([`Op::Inputs`]) and writes
/// ([`Op::Outputs`]), and what its run measured ([`Op::Values`]).
///
/// Not object-safe; [`DynOp`](crate::DynOp), which every `Op` implements,
/// is the type-erased form a registry holds.
pub trait Op: Send + Sync + 'static {
    /// The op's id on the wire, in Python and on the command line.
    const ID: &'static str;
    /// Its settings.
    type Params: Params;
    /// The objects it reads.
    type Inputs: Ports;
    /// The objects it writes.
    type Outputs: Ports;
    /// What its run measured.
    type Values: Values;

    /// Its title and doc.
    fn meta() -> OpMeta;

    /// The settings of a JSON object, a key left out at its default. An op
    /// that does something else when a param is given than when it is left at
    /// its default overrides this, and reads which keys `value` has.
    ///
    /// # Errors
    ///
    /// The [`ParamsError`] naming the param that is refused.
    fn read_params(value: &Value) -> Result<Self::Params, ParamsError> {
        Self::Params::from_value(value)
    }

    /// A cheap refusal, which reads no photograph and no file: whether the
    /// op can run on `inputs` with `params`.
    ///
    /// # Errors
    ///
    /// The refusal, naming the setting or the input that is refused.
    fn check(inputs: &Self::Inputs, params: &Self::Params) -> Result<(), OpError>;

    /// Runs the op.
    ///
    /// # Errors
    ///
    /// What [`Op::check`] refuses, and what the run itself fails on or was
    /// cancelled by.
    fn run(
        inputs: Self::Inputs,
        params: &Self::Params,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Self::Outputs, Self::Values), OpError>;
}
