// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A sheet as plain text, one line per row: the smallest renderer of the
//! model, which the tests read as expected output.

use std::fmt::Write;

use serde_json::Value;

use super::{Group, Row, RowContent, Sheet};

impl Sheet {
    /// The sheet as text, one line per row, indented two spaces a level:
    /// `Label: value unit`, a group's label on a line of its own above its
    /// rows, its advanced rows under an `Advanced` line, a set optional as
    /// its value and an unset one as `not set`, a tagged variant as its
    /// variant's name above its fields, a list as its length above its
    /// elements, an op choice as its member's id above its params. A row not
    /// at its default, or under an op choice one that is given
    /// ([`Row::is_changed`]), ends in ` [changed]`, a hidden row in
    /// ` [hidden]`, and a row with a problem in ` [! problem]`; the
    /// problems no row holds follow the rows, each on a line led by `! `.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        write_group(&mut out, &self.root, 0);
        for problem in &self.unplaced_problems {
            let _ = writeln!(out, "! {problem}");
        }
        out
    }
}

fn write_group(out: &mut String, group: &Group, depth: usize) {
    for row in &group.rows {
        write_row(out, row, row, depth);
    }
    if !group.advanced.is_empty() {
        line(out, depth, "Advanced");
        for row in &group.advanced {
            write_row(out, row, row, depth + 1);
        }
    }
}

fn line(out: &mut String, depth: usize, text: &str) {
    let _ = writeln!(out, "{:width$}{text}", "", width = 2 * depth);
}

/// Writes `shown`, under the label and the markers of `outer`: the same row,
/// or for a set optional the optional's row, which shows as its value.
fn write_row(out: &mut String, shown: &Row, outer: &Row, depth: usize) {
    let mut head = outer.label.clone();
    match &shown.content {
        RowContent::Group(_) => {}
        RowContent::Optional { inner: Some(inner) } => {
            return write_row(out, inner, outer, depth);
        }
        RowContent::Optional { inner: None } => head.push_str(": not set"),
        RowContent::List { elements } => {
            let _ = write!(head, ": {}", count(elements.len(), "element"));
        }
        RowContent::Variant {
            choices, selected, ..
        }
        | RowContent::OpChoice {
            choices, selected, ..
        } => match selected {
            Some(i) if *i < choices.len() => {
                let _ = write!(head, ": {}", choices[*i].name);
            }
            _ => head.push_str(": ?"),
        },
        content => {
            let _ = write!(head, ": {}", scalar(content, &shown.value));
            if let Some(unit) = shown.unit {
                let _ = write!(head, " {unit}");
            }
        }
    }
    if outer.is_changed() {
        head.push_str(" [changed]");
    }
    if outer.hidden {
        head.push_str(" [hidden]");
    }
    if let Some(problem) = shown.problem.as_ref().or(outer.problem.as_ref()) {
        let _ = write!(head, " [! {problem}]");
    }
    line(out, depth, &head);
    match &shown.content {
        RowContent::Group(group)
        | RowContent::Variant { fields: group, .. }
        | RowContent::OpChoice { params: group, .. } => write_group(out, group, depth + 1),
        RowContent::List { elements } => {
            for element in elements {
                write_row(out, element, element, depth + 1);
            }
        }
        _ => {}
    }
}

/// `1 element`, `2 elements`.
pub(super) fn count(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

/// A scalar as the sheet shows it: a string quoted, an enum's name and a
/// non-finite float without quotes, a number or bool as JSON writes it.
fn scalar(content: &RowContent, value: &Value) -> String {
    match (content, value) {
        (RowContent::String, _) => value.to_string(),
        (_, Value::String(s)) => s.clone(),
        _ => value.to_string(),
    }
}
