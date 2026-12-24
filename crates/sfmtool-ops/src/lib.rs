// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! sfmtool's operations. An **op** is one primitive defined once: its id,
//! title and doc, its params (a settings struct deriving
//! [`Params`](sfmtool_params::Params)), the objects it reads and writes (its
//! ports), and the values it reports (a struct deriving
//! [`Values`](sfmtool_params::Values)). A typed Rust caller calls an [`Op`]
//! directly; every other caller goes through [`DynOp`], which takes the ports
//! as [`ObjectValue`]s and the params as JSON, and which the [`registry`]
//! lists for every op.
//!
//! The ops so far are the bench's three normal steps, members of the
//! [`TrackNormal`] family, Refine All Normals, whose params choose one of
//! them by an [`OpChoice`](sfmtool_params::OpChoice), Expand All Track
//! Views and Prune Covered Observations. The viewer's MCP tools,
//! the Python binding `sfmtool.bench.refine_normals` and `sfm xform
//! --refine-normals` run a member of the family with its params as JSON.
//! The viewer's `Expand All Track Views...`, its MCP tool
//! `expand_all_track_views`, the Python binding
//! `sfmtool.bench.expand_track_views` and `sfm xform --expand-track-views`
//! run Expand All Track Views. Prune Covered Observations is on every surface
//! through code that names no op: the Python binding `sfmtool.ops.run` and
//! `sfm xform --prune-covered-observations`, and the viewer's
//! `AppState::start_op` with its menu entries, settings dialog and MCP tool.
//!
//! What a run reads besides its ports is a resource, which the caller
//! prepares and passes in an [`OpContext`]: the decoded [`Photographs`], and
//! a workspace's [`SiftIndex`]. An op's type declares the resources it reads
//! ([`Op::Resources`], [`DynOp::reads`]), and [`DynOp::run_reads`] gives
//! those that a run at particular params reads. No op reads the SIFT index
//! yet, and no op's run reads less than its type declares.
//!
//! `specs/ops.md` describes the crate.
//!
//! # Example
//!
//! ```no_run
//! use sfmtool_ops::{registry, ObjectValue, OpContext};
//! use sfmtool_params::serde_json::json;
//! use sfmtool_progress::Progress;
//! # fn run(
//! #     track: sfmtool_core::bench::EditableTrack,
//! #     edited: sfmtool_core::EditedReconstruction,
//! #     ctx: &OpContext<'_>,
//! # ) -> Result<(), Box<dyn std::error::Error>> {
//! let op = registry::op("grown_plane_normal").expect("a registered op");
//! let run = op.run(
//!     &[ObjectValue::new(track), ObjectValue::new(edited)],
//!     &json!({ "resolution": 32 }),
//!     ctx,
//!     &Progress::none(),
//! )?;
//! println!("{}", run.values["estimate"]["kind"]);
//! # Ok(())
//! # }
//! ```

mod context;
mod dyn_op;
mod error;
mod expand;
mod normal;
mod object;
mod op;
mod port;
mod prune_covered;
mod reconstruction;
mod refine;
pub mod registry;
mod text;

pub use context::{
    AllPhotographs, ObservedPhotographs, OpContext, OpReads, PhotographScope, Photographs,
    Resource, Resources, SiftIndex, SiftIndexAbsent,
};
pub use dyn_op::{DynOp, DynRun};
pub use error::OpError;
pub use expand::ExpandAllTrackViews;
pub use normal::{
    GrownPlaneNormal, MaskedPlaneNormal, PairwiseFlowNormal, TrackInputs, TrackNormalFamily,
    TrackNormalMember, TrackOutputs,
};
pub use object::{Object, ObjectType, ObjectValue, OutputValue};
pub use op::{Op, OpMeta};
pub use port::{Inputs, Outputs, Port, PortRole};
pub use prune_covered::PruneCoveredObservations;
pub use reconstruction::{edits_one_reconstruction, ReconstructionInput, ReconstructionOutput};
pub use refine::{RefineAllNormals, RefineAllNormalsOptions};
/// The family of the normal steps, defined in core beside the steps, since
/// core's Refine All Normals loop calls it.
pub use sfmtool_core::bench::TrackNormal;
pub use text::{OpText, VersionLabel};
