// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Every op, and every op family with its members.
//!
//! A family's members are registered here by hand, beside the ops: whether a
//! type implements a family's trait cannot be asked at run time, and an op
//! that belongs to a family is listed both in [`OPS`] and in its family's
//! list.

use crate::dyn_op::DynOp;
use crate::normal::{
    FiniteDifferenceNormal, GridPlaneNormal, GrownPlaneNormal, MaskedPlaneNormal,
    PairwiseFlowNormal, TrackNormalMember,
};
use crate::refine::RefineAllNormals;

/// Every op, in the order a surface lists them.
pub static OPS: &[&dyn DynOp] = &[
    &GrownPlaneNormal,
    &PairwiseFlowNormal,
    &MaskedPlaneNormal,
    &GridPlaneNormal,
    &FiniteDifferenceNormal,
    &RefineAllNormals,
];

/// The members of the [`TrackNormal`](crate::TrackNormal) family, the
/// `track_normal` op choice, in the order a choice lists them.
pub static TRACK_NORMAL: &[TrackNormalMember] = &[
    TrackNormalMember::of(&GrownPlaneNormal),
    TrackNormalMember::of(&PairwiseFlowNormal),
    TrackNormalMember::of(&MaskedPlaneNormal),
    TrackNormalMember::of(&GridPlaneNormal),
    TrackNormalMember::of(&FiniteDifferenceNormal),
];

/// The op `id` names.
pub fn op(id: &str) -> Option<&'static dyn DynOp> {
    OPS.iter().copied().find(|op| op.id() == id)
}

/// The member of the [`TrackNormal`](crate::TrackNormal) family `id` names.
pub fn track_normal_member(id: &str) -> Option<&'static TrackNormalMember> {
    TRACK_NORMAL.iter().find(|member| member.op.id() == id)
}
