// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench's five normal steps as ops, and their family, [`TrackNormal`].
//!
//! Each op reads a track and the reconstruction it was put on the bench
//! from, writes the turned track as the next version of its input track, and
//! reports the step's [`NormalReport`]. Its params are the step's own
//! `*Options` struct, which is also the family's configured op.

use std::sync::Arc;

use sfmtool_core::bench::{
    finite_difference_normal, grid_plane_normal, grown_plane_normal, masked_plane_normal,
    normal_preconditions, pairwise_flow_normal, EditableTrack, FiniteDifferenceOptions,
    GridPlaneNormalOptions, GrownPlaneNormalOptions, MaskedPlaneNormalOptions, MaskedPlaneStart,
    NormalReport, PairwiseFlowNormalOptions, TrackNormal,
};
use sfmtool_core::EditedReconstruction;
use sfmtool_params::serde_json::Value;
use sfmtool_params::{
    OpChoice, OpChoiceMember, OpChoiceType, OpFamily, ParamPath, Params, ParamsError,
    ParamsErrorKind,
};
use sfmtool_progress::Progress;

use crate::dyn_op::DynOp;
use crate::error::OpError;
use crate::object::{ObjectType, ObjectValue};
use crate::op::{Op, OpContext, OpMeta};
use crate::port::{check_count, take, Port, PortRole, Ports};

/// The inputs of a normal step: the track, and the reconstruction it was put
/// on the bench from.
#[derive(Debug, Clone)]
pub struct TrackInputs {
    /// The track whose patch the step turns.
    pub track: Arc<EditableTrack>,
    /// The reconstruction the track was put on the bench from.
    pub reconstruction: Arc<EditedReconstruction>,
}

impl Ports for TrackInputs {
    const PORTS: &'static [Port] = &[
        Port {
            name: "track",
            object_type: ObjectType::Track,
            doc: "The track whose patch the step turns.",
            role: None,
        },
        Port {
            name: "reconstruction",
            object_type: ObjectType::Reconstruction,
            doc: "The reconstruction the track was put on the bench from.",
            role: None,
        },
    ];

    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError> {
        check_count(Self::PORTS, objects)?;
        Ok(Self {
            track: take(Self::PORTS, objects, 0)?,
            reconstruction: take(Self::PORTS, objects, 1)?,
        })
    }

    fn into_objects(self) -> Vec<ObjectValue> {
        vec![
            ObjectValue::from_arc(self.track),
            ObjectValue::from_arc(self.reconstruction),
        ]
    }
}

/// The output of a normal step: the turned track.
#[derive(Debug, Clone)]
pub struct TrackOutputs {
    /// The track at the step's normal, the next version of the input track.
    pub track: Arc<EditableTrack>,
}

impl Ports for TrackOutputs {
    const PORTS: &'static [Port] = &[Port {
        name: "track",
        object_type: ObjectType::Track,
        doc: "The track at the step's normal.",
        role: Some(PortRole::Replaces("track")),
    }];

    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError> {
        check_count(Self::PORTS, objects)?;
        Ok(Self {
            track: take(Self::PORTS, objects, 0)?,
        })
    }

    fn into_objects(self) -> Vec<ObjectValue> {
        vec![ObjectValue::from_arc(self.track)]
    }
}

/// Declares the op `$op` for a normal step: its id, title, doc,
/// "good for" text, options struct and the core function it calls.
macro_rules! normal_op {
    ($(#[$attr:meta])* $op:ident, $id:literal, $title:literal, $doc:literal, $good_for:literal, $options:ty, $step:path $(, $item:item)*) => {
        $(#[$attr])*
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $op;

        impl Op for $op {
            const ID: &'static str = $id;
            type Params = $options;
            type Inputs = TrackInputs;
            type Outputs = TrackOutputs;
            type Values = NormalReport;

            $($item)*

            fn meta() -> OpMeta {
                OpMeta {
                    title: $title,
                    doc: $doc,
                    good_for: $good_for,
                }
            }

            fn check(inputs: &TrackInputs, params: &$options) -> Result<(), OpError> {
                normal_preconditions(&inputs.track)?;
                TrackNormal::check(params)?;
                Ok(())
            }

            fn run(
                inputs: TrackInputs,
                params: &$options,
                ctx: &OpContext<'_>,
                progress: &Progress<'_>,
            ) -> Result<(TrackOutputs, NormalReport), OpError> {
                let (track, report) = $step(
                    &inputs.track,
                    &inputs.reconstruction,
                    ctx.images,
                    ctx.pool,
                    params,
                    progress,
                )?;
                Ok((
                    TrackOutputs {
                        track: Arc::new(track),
                    },
                    report,
                ))
            }
        }
    };
}

normal_op!(
    /// The bench's Grown Plane Normal, [`grown_plane_normal`].
    GrownPlaneNormal,
    "grown_plane_normal",
    "Grown Plane Normal",
    "Turn the track's patch to the one plane its views agree on, fitted directly to the photographs.",
    "Turning most patches at a low cost, also ones that start far from their surface, such \
     as a patch that faces its cameras after a solve, and ones seen by views far apart. It \
     takes the keypoints as right and does not search for better ones. It reads only the \
     patch itself, so its answer is less precise on a patch a few photograph pixels across, \
     and it can depend on the reference view and on the normal it starts from. It leaves \
     the normal as it was where no view joins the plane, or where the turn is large on weak \
     evidence. Cost: low, tens of milliseconds of one thread per point.",
    GrownPlaneNormalOptions,
    grown_plane_normal
);

normal_op!(
    /// The bench's Pairwise Flow Normal, [`pairwise_flow_normal`].
    PairwiseFlowNormal,
    "pairwise_flow_normal",
    "Pairwise Flow Normal",
    "Turn the track's patch to the plane on which dense optical flow between pairs of its observations agrees, at the largest support where it agrees.",
    "Working on one point, checking another op's answer, and finding out whether the \
     photographs determine the normal at all. It uses no reference view and chooses for \
     itself how much of the surface around the point to read, so it also suits a patch only \
     a few photograph pixels across. It leaves the normal as it was where the photographs \
     say too little about the tilt (undetermined) or its pairs of views disagree \
     (unstable). Cost: by far the highest, one to several seconds of one thread per point.",
    PairwiseFlowNormalOptions,
    pairwise_flow_normal
);

normal_op!(
    /// The bench's Masked Plane Normal, [`masked_plane_normal`]. Its
    /// `warm_start` is no param: through [`DynOp`] it is always `None`, and a
    /// typed caller that sets it gives the step its state.
    MaskedPlaneNormal,
    "masked_plane_normal",
    "Masked Plane Normal",
    "Turn the track's patch to the plane fitted to the part of a square three patch widths across that lies on it, after Grown Plane Normal.",
    "A precise normal over a whole reconstruction, and measuring patch surfaces, which no \
     other op does. It reads a square three times as wide as the patch, which holds more \
     texture and parallax than the patch, and leaves out the parts that are not on the \
     patch's plane, so it suits a patch beside an edge or in front of another surface. It \
     refines a start within about 10 degrees, which is why it runs Grown Plane Normal \
     first. It fits one plane and no curvature, and weakly textured background such as sky \
     can pass as part of the plane. It leaves the normal as it was only where Grown Plane \
     Normal turns nothing and its own fit stops before its first step. Cost: about four \
     times Grown Plane Normal and a tenth of Pairwise Flow Normal, a few tenths of a second \
     of one thread per point.",
    MaskedPlaneNormalOptions,
    masked_plane_normal,
    /// Runs the Grown Plane stage wherever `value` gives a param of
    /// `grown_plane`, whatever its value, since a skipped stage would ignore
    /// it. With `start` at `given`, which runs no such stage, such a param is
    /// refused.
    fn read_params(value: &Value) -> Result<MaskedPlaneNormalOptions, ParamsError> {
        let options = MaskedPlaneNormalOptions::from_value(value)?;
        let given = value
            .get("grown_plane")
            .and_then(Value::as_object)
            .is_some_and(|given| !given.is_empty());
        if given && options.start == MaskedPlaneStart::Given {
            return Err(ParamsError::new(
                ParamPath::root().key("grown_plane"),
                ParamsErrorKind::NotRead {
                    reason: "`start` is \"given\", so the Grown Plane stage does not run"
                        .to_owned(),
                },
            ));
        }
        Ok(MaskedPlaneNormalOptions {
            always_grown_plane: given,
            ..options
        })
    }
);

normal_op!(
    /// The bench's Grid Plane Normal, [`grid_plane_normal`].
    GridPlaneNormal,
    "grid_plane_normal",
    "Grid Plane Normal",
    "Turn the track's patch to the plane through its cells.",
    "Small corrections to a normal that is already nearly right. It measures the patch's \
     nine cells in each view, refuses a cell it cannot trust, and keeps a turn only where \
     the views agree no worse after it. It often leaves the normal as it was: started from \
     the mean viewing direction, it turned 3% and 7% of the points of two ground truths. \
     About half were left because the views agreed less after the turn, and 35% and 43% \
     because the cells fixed no tilt. Cost: the lowest, a few milliseconds per point.",
    GridPlaneNormalOptions,
    grid_plane_normal
);

normal_op!(
    /// The bench's Finite Difference Normal, [`finite_difference_normal`].
    FiniteDifferenceNormal,
    "finite_difference_normal",
    "Finite Difference Normal",
    "Turn the track's patch to the plane its pieces fit on.",
    "No case is recorded where it is the best choice. It fits pieces of the patch one at a \
     time and takes the normal from where they land, so every piece needs texture of its \
     own: a piece that is small, or over flat or repeating texture, lands at an arbitrary \
     depth, and no piece is weighed or rejected. It turns the patch whenever enough pieces \
     fit, even away from a normal that was right, and refuses the track where too few do. \
     With layout grid at 2 pieces a side, from a start far off, it came nearer the surface \
     than Grid Plane Normal and less near than Grown Plane Normal, at a cost between \
     theirs; the default layout, cross, was not in that measurement. Cost: one point fit \
     per piece.",
    FiniteDifferenceOptions,
    finite_difference_normal
);

/// A member of the [`TrackNormal`] family: its op, and how a member's params
/// become a configured op.
#[derive(Clone, Copy)]
pub struct TrackNormalMember {
    /// The member's op.
    pub op: &'static dyn DynOp,
    build: fn(&Value) -> Result<Box<dyn TrackNormal>, ParamsError>,
}

impl TrackNormalMember {
    /// The member of op `T`, whose params are its configured op.
    pub const fn of<T>(op: &'static T) -> Self
    where
        T: Op,
        T::Params: TrackNormal,
    {
        Self {
            op,
            build: build::<T>,
        }
    }

    /// The configured op of `params`, read as the member's params.
    ///
    /// # Errors
    ///
    /// The [`ParamsError`] naming the param that is refused.
    pub fn build(&self, params: &Value) -> Result<Box<dyn TrackNormal>, ParamsError> {
        (self.build)(params)
    }
}

impl std::fmt::Debug for TrackNormalMember {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrackNormalMember")
            .field("op", &self.op.id())
            .finish_non_exhaustive()
    }
}

fn build<T>(params: &Value) -> Result<Box<dyn TrackNormal>, ParamsError>
where
    T: Op,
    T::Params: TrackNormal,
{
    Ok(Box::new(T::read_params(params)?))
}

/// The family of the normal steps as an op choice: `track_normal`, whose
/// members the [registry](crate::registry::TRACK_NORMAL) lists and whose
/// default is the masked-plane normal, Refine All Normals' default step.
#[derive(Debug, Clone, Copy)]
pub struct TrackNormalFamily;

impl TrackNormalFamily {
    /// The configured op `choice` names, with its params.
    ///
    /// # Errors
    ///
    /// [`OpError::Params`] naming the op or param refused, with its path
    /// under the choice (`op`, `params.…`).
    pub fn build(choice: &OpChoice<Self>) -> Result<Box<dyn TrackNormal>, OpError> {
        // An `OpChoice` was checked against the family when it was read, so
        // these refusals are for a choice built before the family changed.
        let member = crate::registry::track_normal_member(choice.op()).ok_or_else(|| {
            OpError::Params(ParamsError::new(
                ParamPath::root().key("op"),
                ParamsErrorKind::UnknownOp {
                    got: choice.op().to_owned(),
                    valid: crate::registry::TRACK_NORMAL
                        .iter()
                        .map(|m| m.op.id())
                        .collect(),
                },
            ))
        })?;
        member
            .build(choice.given())
            .map_err(|e| OpError::Params(e.under(&ParamPath::root().key("params"))))
    }
}

impl OpFamily for TrackNormalFamily {
    fn choice_type() -> OpChoiceType {
        OpChoiceType {
            family: "track_normal",
            default: MaskedPlaneNormal::ID,
            members: crate::registry::TRACK_NORMAL
                .iter()
                .map(|member| {
                    let meta = member.op.meta();
                    OpChoiceMember {
                        id: member.op.id(),
                        label: meta.title,
                        doc: meta.doc,
                        good_for: meta.good_for,
                        params: member.op.params_schema(),
                    }
                })
                .collect(),
        }
    }
}
