// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The `Op` trait: one op's id, metadata, params, ports and values.

use sfmtool_params::{first_sentence, Params, Values};
use sfmtool_progress::Progress;

use crate::context::OpContext;
use crate::error::OpError;
use crate::port::{Inputs, Outputs};
use crate::text::OpText;

/// What a surface shows of an op, and what it has to know to run it beside
/// other work.
///
/// What a run writes is not here: the roles of the op's output
/// [ports](crate::Port) say it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpMeta {
    /// The op's title, as a menu and a button name it: "Refine All Normals".
    pub title: &'static str,
    /// The title in sentence case, "Refine all normals", which names a run of
    /// the op where runs are listed and in a sentence about one: in the viewer
    /// the Background Tasks panel, the refusals, the Action Log and the wire.
    pub task_name: &'static str,
    /// What the op does, in a sentence or two.
    pub doc: &'static str,
    /// What the op is best at, when it does poorly or leaves its input as it
    /// was, and what it costs beside the other members of its family, for a
    /// reader choosing between them. Empty for an op that is in no family,
    /// which is no alternative to another.
    pub good_for: &'static str,
    /// Whether a run stops when its [`Progress`] is cancelled.
    ///
    /// A declaration, since nothing can infer it: a run that never polls the
    /// flag cannot be told from one that has not reached a poll yet. A test of
    /// the viewer cancels a run of each op that says `true`.
    pub cancellable: bool,
    /// How long a run takes, for a surface that runs more than one at a time.
    pub cost: CostClass,
}

/// How long a run of an op takes, as the choice between the work it may wait
/// behind. Declared, and never estimated from the size of the input, so a run
/// of one op waits behind the same work whatever it runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CostClass {
    /// Long: the cost grows with the whole reconstruction, and the run uses
    /// every core.
    Slow,
    /// Short enough for a person to wait for.
    Fast,
    /// [`CostClass::Slow`] for a run that would first build the cluster patches
    /// of the reconstruction's images, or the features or the SIFT index they
    /// are made from, and [`CostClass::Fast`] for one that finds them in the
    /// workspace.
    SlowToBuildClusterPatches,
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
    type Inputs: Inputs;
    /// The objects it writes.
    type Outputs: Outputs;
    /// What its run measured.
    type Values: Values;

    /// Its title and doc, and the facts a surface runs it by.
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

    /// Runs the op on `inputs`, with the caller's context `ctx`, which holds
    /// the workspace's cache.
    ///
    /// The reconstruction a caller holds after a run that replaces it has no
    /// pending edits, whether or not the run changed anything: a run on an
    /// input with pending edits merges them and gives a next version, and only
    /// an input with none is answered as unchanged
    /// ([`Replaced`](crate::Replaced)). [`DynOp::run`](crate::DynOp::run)
    /// refuses the outputs of an op that breaks this.
    ///
    /// # Errors
    ///
    /// What [`Op::check`] refuses, [`OpError::Cancelled`] for a run that was
    /// asked to stop, and what the run itself fails on.
    fn run(
        inputs: Self::Inputs,
        params: &Self::Params,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Self::Outputs, Self::Values), OpError>;

    /// What a finished run at `params` did, in words, read off its `values`.
    fn text(params: &Self::Params, values: &Self::Values) -> OpText;

    /// [`Op::text`] of a run that changed nothing: one whose outputs that
    /// replace an input all say so
    /// ([`Replaced::changed_nothing`](crate::Replaced::changed_nothing)). Its
    /// label has to say that nothing changed, since a history lists the label
    /// alone, so it is the whole sentence. An op whose values do not show it, as
    /// the figures of a calibration do not, or whose sentence is too long for a
    /// label, writes a text of its own here. [`DynOp::run`](crate::DynOp::run) asks for
    /// this one by the outputs, so the text agrees with them.
    fn unchanged_text(params: &Self::Params, values: &Self::Values) -> OpText {
        Self::text(params, values).labelled_with_sentence()
    }
}
