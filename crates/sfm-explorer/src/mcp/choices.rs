// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `get_choice_settings`: the settings of one alternative of a tool's setting
//! that is a choice, which that tool's own schema only lists
//! (`specs/params.md` § "Alternatives are listed, and their settings given on
//! request").

use serde_json::json;
use sfmtool_ops::TrackNormalFamily;
use sfmtool_params::{choice_settings, FieldType, OpFamily};

use super::{JsonReply, ToolError};

/// The tools that take a setting whose alternatives have settings of their
/// own.
pub(super) fn tools() -> [&'static str; 2] {
    ["fit_bench_track_normal", "refine_all_normals"]
}

/// The settings of the alternative `choice` of `setting`, a setting of
/// `tool`, or a refusal that lists the names there are.
pub(super) fn get_choice_settings(tool: &str, setting: &str, choice: &str) -> JsonReply {
    if !tools().contains(&tool) {
        return Err(ToolError::new(format!(
            "get_choice_settings finds no choice in the settings of {tool:?}. The tools that \
             take one: {}.",
            tools().join(", ")
        )));
    }
    // Both tools take the one choice, `normal`.
    let settings = [(
        "normal",
        FieldType::OpChoice(TrackNormalFamily::choice_type()),
    )];
    let mut reply = choice_settings(&settings, setting, choice)
        .map_err(|e| ToolError::new(format!("get_choice_settings refuses {e}")))?;
    reply["tool"] = json!(tool);
    Ok(reply)
}
