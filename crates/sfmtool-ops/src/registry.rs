// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Every op, and every op family with its members.
//!
//! A family's members are registered here by hand, beside the ops: whether a
//! type implements a family's trait cannot be asked at run time, and an op
//! that belongs to a family is listed both in [`OPS`] and in its family's
//! list.

use crate::build_patch_cover::BuildPatchCover;
use crate::calibrate_colour_model::CalibrateColourModel;
use crate::calibrate_uncalibrated_images::CalibrateUncalibratedImages;
use crate::colour_model::DropColourModel;
use crate::dyn_op::DynOp;
use crate::expand::ExpandAllTrackViews;
use crate::fill_surface_gaps::FillSurfaceGaps;
use crate::normal::{GrownPlaneNormal, MaskedPlaneNormal, TrackNormalMember};
use crate::patch_surfaces::{ConvertToPatchSurfaces, DropPatchSurfaces};
use crate::prune_covered::PruneCoveredObservations;
use crate::refine::RefineAllNormals;
use crate::resect::ResectImage;

/// Every op, in the order a surface lists them.
pub static OPS: &[&dyn DynOp] = &[
    &GrownPlaneNormal,
    &MaskedPlaneNormal,
    &RefineAllNormals,
    &ExpandAllTrackViews,
    &PruneCoveredObservations,
    &ResectImage,
    &ConvertToPatchSurfaces,
    &DropPatchSurfaces,
    &DropColourModel,
    &FillSurfaceGaps,
    &BuildPatchCover,
    &CalibrateColourModel,
    &CalibrateUncalibratedImages,
];

/// The members of the [`TrackNormal`](crate::TrackNormal) family, the
/// `track_normal` op choice, in the order a choice lists them.
pub static TRACK_NORMAL: &[TrackNormalMember] = &[
    TrackNormalMember::of(&GrownPlaneNormal),
    TrackNormalMember::of(&MaskedPlaneNormal),
];

/// The op `id` names.
pub fn op(id: &str) -> Option<&'static dyn DynOp> {
    OPS.iter().copied().find(|op| op.id() == id)
}

/// The member of the [`TrackNormal`](crate::TrackNormal) family `id` names.
pub fn track_normal_member(id: &str) -> Option<&'static TrackNormalMember> {
    TRACK_NORMAL.iter().find(|member| member.op.id() == id)
}
