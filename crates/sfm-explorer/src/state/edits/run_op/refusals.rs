// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The answers of [`DynOp::check`](sfmtool_ops::DynOp::check) for the
//! reconstruction a node shows, kept so that a menu or a dialog that is drawn
//! every frame checks once.
//!
//! See `specs/ops.md` § "The surfaces". A check may pass over every
//! observation, which takes milliseconds on a large reconstruction.

use std::sync::{Mutex, PoisonError};

use sfmtool_ops::OpError;

use super::{input_of, sentence_about, ConfiguredOp};
use crate::document::VersionSerial;
use crate::scene::SceneNode;

#[cfg(test)]
mod tests;

/// How many settings of one op have their answer kept. A frame can ask an op
/// at two: its menu entry asks at the defaults, and its open dialog at the
/// settings it shows. With one, the two would replace each other every frame.
const SETTINGS_KEPT_PER_OP: usize = 2;

/// The kept answers of one node, which holds them, so they go when it closes.
///
/// The answers are those of one document serial. A check reads the
/// reconstruction and the settings and nothing else, and no version's
/// reconstruction is written after it is made, pending point edits included:
/// each edit is a version with a serial of its own. Versions share a serial
/// only where they share the reconstruction.
#[derive(Default)]
pub(crate) struct OpRefusals(Mutex<Kept>);

#[derive(Default)]
struct Kept {
    /// The document serial the answers are of, `None` before the first.
    document: Option<VersionSerial>,
    /// Each op asked, with its settings, and the refusal, oldest first. The
    /// error is kept and not its sentence, which can hold the node's label.
    answers: Vec<(ConfiguredOp, Option<OpError>)>,
    /// How many times an op was checked.
    #[cfg(test)]
    checks: usize,
}

impl OpRefusals {
    /// Why the op's own check refuses the reconstruction `node` shows, as a
    /// sentence, or `None` when it takes it. `node` is the one that holds
    /// `self`.
    pub(super) fn ask(&self, node: &SceneNode, op: &ConfiguredOp) -> Option<String> {
        let document = Some(node.history.current_version().document_serial);
        let said = |refusal: &Option<OpError>| {
            let error = refusal.as_ref()?;
            Some(sentence_about(error, &node.label))
        };
        let mut kept = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.document != document {
            kept.answers.clear();
            kept.document = document;
        }
        if let Some((_, refusal)) = kept.answers.iter().find(|(asked, _)| asked == op) {
            return said(refusal);
        }
        #[cfg(test)]
        {
            kept.checks += 1;
        }
        let refusal = op.op.check(&[input_of(node)], &op.params).err();
        let of_op = |(asked, _): &(ConfiguredOp, Option<OpError>)| asked.op == op.op;
        if kept.answers.iter().filter(|kept| of_op(kept)).count() >= SETTINGS_KEPT_PER_OP {
            let oldest = kept.answers.iter().position(of_op);
            oldest.map(|at| kept.answers.remove(at));
        }
        let sentence = said(&refusal);
        kept.answers.push((op.clone(), refusal));
        sentence
    }
}
