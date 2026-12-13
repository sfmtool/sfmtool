// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a caller outside the viewer can check about a tool call before it
//! sends one: the tool catalog as `tools/list` advertises it, and the parse
//! `tools/call` runs on the arguments.
//!
//! This is the crate's public MCP interface, and the only one. `sfm
//! explorer-call` reads it through the `sfmtool.explorer` binding module, so a
//! call it refuses before connecting is refused with the message the viewer
//! would send, from the same parser, and the command can tell whether the
//! viewer it reaches was built from the same catalog. Neither function touches
//! application state: what the parse cannot know (whether a label names a
//! loaded reconstruction, whether an index is in range) is decided only by the
//! running viewer.

use serde_json::{Map, Value};

use super::tools::{self, ToolKind};

/// One tool of the viewer's catalog.
#[derive(Debug, Clone)]
pub struct CatalogTool {
    /// The tool's name, which is what `tools/call` takes.
    pub name: &'static str,
    /// What the tool does to the viewer: `"read"`, `"write"`, `"save"` (writes
    /// a file), `"input"` (presses what a person could press), `"quit"` (ends
    /// the viewer) or `"close"` (unloads reconstructions).
    pub kind: &'static str,
    /// The heading the tool is listed under, such as `"Scene and selection"`
    /// or `"The bench"`. Every tool has one, and [`tool_catalog`] returns the
    /// tools grouped by it, the groups in the order they are listed.
    pub category: &'static str,
    /// The tool's entry in a `tools/list` reply, as this viewer serves it:
    /// `name`, `description`, `inputSchema` and `annotations`.
    pub advertised: Value,
    /// Calls of the tool written by hand, at least one, each with a caption
    /// saying what it does. They are not on the wire: `tools/list` has no
    /// field for them.
    pub examples: Vec<ToolExample>,
}

/// One example call of a tool, written beside the tool's schema in the
/// catalog.
///
/// Its arguments parse: a test runs every example through the parse
/// [`validate_tool_call`] runs, so an example that stops fitting its tool
/// fails the tests. The values are ones a reader could send to a viewer
/// showing the Getting Started solve of the `dino_dog_toy` photographs, but a
/// label, a point index or a pixel comes from that one solve.
#[derive(Debug, Clone)]
pub struct ToolExample {
    /// What the call does, in one short sentence, such as "Look through
    /// camera image 2, `images/dino_dog_toy_03.jpg`".
    pub caption: &'static str,
    /// The call's arguments, the JSON object `tools/call` takes.
    pub arguments: Map<String, Value>,
}

/// Every tool the viewer advertises, in the order `tools/list` reports them,
/// which is grouped by category.
pub fn tool_catalog() -> Vec<CatalogTool> {
    tools::catalog()
        .iter()
        .map(|spec| CatalogTool {
            name: spec.name,
            kind: match spec.kind {
                ToolKind::Read => "read",
                ToolKind::Write => "write",
                ToolKind::Save => "save",
                ToolKind::Input => "input",
                ToolKind::Quit => "quit",
                ToolKind::Close => "close",
            },
            category: spec.category.title(),
            advertised: serde_json::to_value(super::server::advertise(spec))
                .expect("an advertised tool serializes to JSON"),
            examples: spec.examples.clone(),
        })
        .collect()
}

/// Run the parse `tools/call` runs on `arguments` for the tool `name`, and
/// return the message the viewer would refuse the call with, if any.
///
/// `Ok(())` means the arguments fit the tool; the running viewer may still
/// refuse the call for what it finds in the scene. The message of an `Err` is
/// the one the viewer's endpoint sends as its JSON-RPC `invalid_params` error,
/// including for a tool name it does not know.
pub fn validate_tool_call(
    name: &str,
    arguments: Option<&Map<String, Value>>,
) -> Result<(), String> {
    tools::parse(name, arguments)
        .map(|_| ())
        .map_err(|error| error.0)
}
