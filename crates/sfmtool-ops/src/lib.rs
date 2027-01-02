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
//! The ops so far are the bench's two normal steps, members of the
//! [`TrackNormal`] family, Refine All Normals, whose params choose one of
//! them by an [`OpChoice`](sfmtool_params::OpChoice), Expand All Track
//! Views, Prune Covered Observations, Resect Image, Convert to Patch Surfaces,
//! Drop Patch Surfaces, Drop Colour Model, Fill Surface Gaps, Build Patch Cover,
//! Calibrate Colour Model and Calibrate Images Not Calibrated.
//! `sfmtool.ops.run` in Python takes each op that edits a reconstruction, all
//! but the normal steps, through code that names no op, and options of
//! `sfm xform` run three of those: Refine All Normals, Expand All Track Views
//! and Prune Covered Observations. In the viewer `AppState::start_op` takes
//! them, for the menu entries, the settings dialogs and the MCP tools, and the
//! normal steps, which turn one track, have code of their own.
//!
//! What a run reads besides its ports comes through an [`OpContext`], which holds
//! the workspace's cache ([`OpContext::cache`]). Each op's run receives it, and
//! every registered op that reads photographs, the SIFT index or the cluster
//! patches loads them from the cache as it starts.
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

mod build_patch_cover;
mod calibrate_colour_model;
mod calibrate_uncalibrated_images;
mod colour_model;
mod context;
mod dyn_op;
mod error;
mod expand;
mod fill_surface_gaps;
mod normal;
mod object;
mod op;
mod output;
mod patch_surfaces;
mod photographs;
mod port;
mod prune_covered;
mod reconstruction;
mod refine;
pub mod registry;
mod resect;
mod text;

pub use build_patch_cover::BuildPatchCover;
pub use calibrate_colour_model::CalibrateColourModel;
pub use calibrate_uncalibrated_images::CalibrateUncalibratedImages;
pub use colour_model::{DropColourModel, DropColourModelOptions, DropColourModelReport};
pub use context::{OpContext, PhotographScope};
pub use dyn_op::{DynOp, DynRun};
pub use error::OpError;
pub use expand::ExpandAllTrackViews;
pub use fill_surface_gaps::FillSurfaceGaps;
pub use normal::{
    GrownPlaneNormal, MaskedPlaneNormal, TrackInputs, TrackNormalFamily, TrackNormalMember,
    TrackOutputs,
};
pub use object::{Object, ObjectType, ObjectValue};
pub use op::{CostClass, Op, OpMeta};
pub use output::{IndexMaps, OutputValue, Replaced};
pub use patch_surfaces::{
    ConvertToPatchSurfaces, ConvertToPatchSurfacesOptions, ConvertToPatchSurfacesReport,
    DropPatchSurfaces, DropPatchSurfacesOptions, DropPatchSurfacesReport,
};
pub use port::{Inputs, Outputs, Port, PortRole};
pub use prune_covered::PruneCoveredObservations;
pub use reconstruction::{
    edits_one_reconstruction, replaced_reconstruction, ReconstructionInput, ReconstructionMaps,
};
pub use refine::{RefineAllNormals, RefineAllNormalsOptions};
pub use resect::{ResectImage, ResectOneImageOptions};
/// Why a workspace has no SIFT index or cluster patches to give, which the report
/// of [`ExpandAllTrackViews`] and the failure of [`ResectImage`] state, and
/// [`WorkspaceCache::sift_index`] answers.
///
/// [`WorkspaceCache::sift_index`]: sfmtool_core::workspace::cache::WorkspaceCache::sift_index
pub use sfmtool_core::bench::SiftIndexAbsent;
/// The family of the normal steps, defined in core beside the steps, since
/// core's Refine All Normals loop calls it.
pub use sfmtool_core::bench::TrackNormal;
pub use text::{OpText, VersionLabel};
