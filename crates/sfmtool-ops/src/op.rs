// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The `Op` trait: one op's id, metadata, params, ports, resources and values.

use sfmtool_params::{first_sentence, Params, Values};
use sfmtool_progress::Progress;

use crate::context::{OpContext, OpReads, Resources};
use crate::error::OpError;
use crate::port::{Inputs, Outputs};
use crate::text::OpText;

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

impl OpMeta {
    /// The first sentence of [`OpMeta::doc`]: what the op does, for a surface
    /// with room for one line.
    pub fn summary(&self) -> &'static str {
        first_sentence(self.doc)
    }
}

/// One op. Its associated types say what it takes and gives: settings
/// ([`Op::Params`]), the objects it reads ([`Op::Inputs`]) and writes
/// ([`Op::Outputs`]), what else its run reads ([`Op::Resources`]), and what
/// its run measured ([`Op::Values`]).
///
/// Not object-safe; [`DynOp`](crate::DynOp), which every `Op` implements,
/// is the type-erased form a registry holds.
pub trait Op: Send + Sync + 'static {
    /// The op's id on the wire, in Python and on the command line.
    const ID: &'static str;
    /// Its settings.
    type Params: Params;
    /// The objects it reads.
    type Inputs: Inputs;
    /// The objects it writes.
    type Outputs: Outputs;
    /// What its run measured.
    type Values: Values;
    /// What its run reads besides its ports.
    type Resources<'a>: Resources<'a>;

    /// Its title and doc.
    fn meta() -> OpMeta;

    /// Whether the op takes the settings `params`, whatever it runs on: the
    /// check for a caller that has no input yet, such as a command line.
    ///
    /// # Errors
    ///
    /// The refusal, naming the setting that is refused.
    fn check_params(params: &Self::Params) -> Result<(), OpError>;

    /// Whether the op can run on `inputs`, at settings
    /// [`Op::check_params`] takes. Callers ask [`Op::check`].
    ///
    /// # Errors
    ///
    /// The refusal, naming what the input lacks or the setting that does not
    /// fit it.
    fn check_inputs(inputs: &Self::Inputs, params: &Self::Params) -> Result<(), OpError>;

    /// Whether the op can run on `inputs` with `params`: [`Op::check_params`],
    /// then [`Op::check_inputs`]. It refuses all that the run refuses without
    /// reading a photograph or a file, at a cost of at most a pass over the
    /// input's observations. The answer depends on `inputs` and `params`
    /// alone, so a caller may keep it for as long as neither changes.
    ///
    /// # Errors
    ///
    /// The refusal of either.
    fn check(inputs: &Self::Inputs, params: &Self::Params) -> Result<(), OpError> {
        Self::check_params(params)?;
        Self::check_inputs(inputs, params)
    }

    /// What a run at `params` reads besides its ports, for `params` that
    /// [`Op::check_params`] takes: all that [`Op::Resources`] declares,
    /// unless the op overrides this to name fewer resources for settings
    /// whose run does without some. The answer chooses only among the
    /// resources that the type holds in an `Option`:
    /// [`Resources::narrow`] of it is what the run reads, and
    /// [`Resources::for_run`] takes that much from the context, so an answer
    /// can add nothing to the declaration. A caller that holds a
    /// [`DynOp`](crate::DynOp) asks [`DynOp::run_reads`](crate::DynOp::run_reads).
    fn run_reads(params: &Self::Params) -> OpReads {
        let _ = params;
        <Self::Resources<'static> as Resources<'static>>::READS
    }

    /// Runs the op on `inputs`, with the `resources` it declares and the
    /// caller's context `ctx`, which holds the workspace's cache.
    ///
    /// # Errors
    ///
    /// What [`Op::check`] refuses, [`OpError::Cancelled`] for a run that was
    /// asked to stop, and what the run itself fails on.
    fn run(
        inputs: Self::Inputs,
        params: &Self::Params,
        resources: Self::Resources<'_>,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Self::Outputs, Self::Values), OpError>;

    /// What a finished run at `params` did, in words, read off its `values`.
    fn text(params: &Self::Params, values: &Self::Values) -> OpText;
}
