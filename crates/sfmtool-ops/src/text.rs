// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a person reads of a finished run.

/// What a finished run did, in words: the label of the version it made, and
/// the outcome sentence. [`Op::text`](crate::Op::text) writes it from the
/// run's settings and values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpText {
    /// The label of the version the run made, which needs the name of what
    /// it ran on.
    pub label: VersionLabel,
    /// What the run did, starting in lower case and with no full stop, as it
    /// follows the label and a colon.
    pub outcome: String,
    /// The sentence that reports the run, where it is not the label, a colon
    /// and the outcome ([`Self::sentence`]).
    pub(crate) sentence: Option<VersionLabel>,
}

impl OpText {
    /// The sentence that reports the run on what is called `name`, with no
    /// full stop: the label, a colon and the outcome, unless the op writes a
    /// sentence of its own.
    pub fn sentence(&self, name: &str) -> String {
        match &self.sentence {
            Some(sentence) => sentence.with_name(name),
            None => format!("{}: {}", self.label.with_name(name), self.outcome),
        }
    }
}

impl OpText {
    /// This text with `clause` after its outcome, set off by a semicolon, and
    /// the same label.
    pub(crate) fn and_then(mut self, clause: &str) -> Self {
        let clause = format!("; {clause}");
        self.outcome.push_str(&clause);
        if let Some(sentence) = &mut self.sentence {
            sentence.after.push_str(&clause);
        }
        self
    }
}

/// The label of the version a run made, without the name of the node or
/// track it ran on, which only the surface knows. An op's own sentence
/// ([`OpText::sentence`]) is one too.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionLabel {
    before: String,
    after: String,
}

impl VersionLabel {
    /// The label that reads `before`, the name, then `after`, a space
    /// between each two that are not empty.
    pub(crate) fn around(before: impl Into<String>, after: impl Into<String>) -> Self {
        let after: String = after.into();
        Self {
            before: before.into() + " ",
            after: if after.is_empty() {
                after
            } else {
                format!(" {after}")
            },
        }
    }

    /// The text that reads `before`, the name, then `after`, with no space
    /// added.
    pub(crate) fn exactly(before: impl Into<String>, after: impl Into<String>) -> Self {
        Self {
            before: before.into(),
            after: after.into(),
        }
    }

    /// The label that reads `before`, then the name in parentheses.
    pub(crate) fn then_name_in_parentheses(before: impl std::fmt::Display) -> Self {
        Self {
            before: format!("{before} ("),
            after: ")".to_string(),
        }
    }

    /// The label with `name` in its place: "Refined the normals of bull with
    /// the grown-plane normal".
    pub fn with_name(&self, name: &str) -> String {
        format!("{}{name}{}", self.before, self.after)
    }
}

/// `n` of what `one` or `many` names: "1 point", "2 points".
pub(crate) fn counted(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// The non-zero `counts` with their words, "2 with no view joined, 1 with
/// no plane found".
pub(crate) fn reasons<W: std::fmt::Display>(
    counts: impl IntoIterator<Item = (usize, W)>,
) -> String {
    let parts: Vec<String> = counts
        .into_iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, words)| format!("{n} {words}"))
        .collect();
    parts.join(", ")
}
