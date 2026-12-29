// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench's two normal steps as ops, and their family, [`TrackNormal`].
//!
//! Each op reads a track and the reconstruction it was put on the bench
//! from, writes the turned track as the next version of its input track, and
//! reports the step's [`NormalReport`]. Its params are the step's own
//! `*Options` struct, which is also the family's configured op. It loads the
//! photographs of the images its track observes from the workspace's cache as
//! its run starts.

use std::sync::Arc;

use sfmtool_core::bench::{
    grown_plane_normal, masked_plane_normal, track_normal_preconditions, EditableTrack,
    GrownPlaneNormalOptions, MaskedPlaneNormalOptions, NormalError, NormalReport, TrackNormal,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::EditedReconstruction;
use sfmtool_params::serde_json::Value;
use sfmtool_params::{
    OpChoice, OpChoiceMember, OpChoiceType, OpFamily, ParamPath, Params, ParamsError,
    ParamsErrorKind,
};
use sfmtool_progress::Progress;

use crate::context::OpContext;
use crate::dyn_op::DynOp;
use crate::error::OpError;
use crate::object::{ObjectType, ObjectValue};
use crate::op::{CostClass, Op, OpMeta};
use crate::output::{OutputValue, Replaced};
use crate::photographs::{note_region_reads, read_views};
use crate::port::{check_count, take, Inputs, Outputs, Port, PortRole};
use crate::text::{OpText, VersionLabel};

/// The inputs of a normal step: the track, and the reconstruction it was put
/// on the bench from.
#[derive(Debug, Clone)]
pub struct TrackInputs {
    /// The track whose patch the step turns.
    pub track: Arc<EditableTrack>,
    /// The reconstruction the track was put on the bench from.
    pub reconstruction: Arc<EditedReconstruction>,
}

impl Inputs for TrackInputs {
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
}

/// The output of a normal step: the turned track.
#[derive(Debug, Clone)]
pub struct TrackOutputs {
    /// The track at the step's normal, the next version of the input track.
    pub track: Replaced<EditableTrack>,
}

impl TrackOutputs {
    /// The turned track that a run of `op` wrote, for a caller that takes a
    /// next track alone.
    ///
    /// # Errors
    ///
    /// [`OpError::UnexpectedOutput`] naming `op` and the port where the run
    /// says that its track is unchanged, which neither normal step does.
    pub fn into_next_track(self, op: &dyn DynOp) -> Result<Arc<EditableTrack>, OpError> {
        match self.track {
            Replaced::Next { object, .. } => Ok(object),
            Replaced::Unchanged => Err(OpError::UnexpectedOutput {
                op: op.id(),
                port: Self::PORTS[0].name,
                got: "\"unchanged\"".to_string(),
            }),
        }
    }
}

impl Outputs for TrackOutputs {
    const PORTS: &'static [Port] = &[Port {
        name: "track",
        object_type: ObjectType::Track,
        doc: "The track at the step's normal.",
        role: Some(PortRole::Replaces("track")),
    }];

    fn into_values(self) -> Vec<OutputValue> {
        vec![self.track.into()]
    }
}

/// The normal step titled `title` in a sentence, "grown-plane normal": the
/// title in lower case, the words before its last joined with hyphens.
pub(crate) fn noun(title: &str) -> String {
    let title = title.to_lowercase();
    match title.rsplit_once(' ') {
        Some((words, last)) => format!("{} {last}", words.replace(' ', "-")),
        None => title,
    }
}

/// The label of the version a normal step titled `title` made, "Grown-plane
/// normal of".
fn version_label(title: &str) -> VersionLabel {
    let mut noun = noun(title);
    if let Some(first) = noun.get_mut(..1) {
        first.make_ascii_uppercase();
    }
    VersionLabel::around(format!("{noun} of"), "")
}

/// How a normal step's progress is divided between reading the photographs and
/// the step, as weights for [`Progress::split`]. They are even, because either
/// can take longer: the read where every file is decoded, and the step where the
/// cache holds them.
const READ_AND_STEP: [f32; 2] = [1.0, 1.0];

/// Runs `step` on `inputs`, which the op's check has taken, with the photographs
/// of the images that the track observes, `in` or not. They are asked of the
/// cache with one request, before the step starts, so a photograph that cannot be
/// read fails the run with no work of the step done. Every other image is a
/// one-pixel placeholder.
fn load_and_run(
    inputs: &TrackInputs,
    ctx: &OpContext<'_>,
    progress: &Progress<'_>,
    step: impl FnOnce(
        &[ProjectedImage<'_>],
        &RegionPool,
        &Progress<'_>,
    ) -> Result<(EditableTrack, NormalReport), NormalError>,
) -> Result<(TrackOutputs, NormalReport), OpError> {
    progress.check_cancel()?;
    let [p_read, p_step] = progress.split(READ_AND_STEP);
    let images: Vec<usize> = (inputs.track.observations.iter())
        .map(|observation| observation.image as usize)
        .collect();
    let read = read_views(ctx, &inputs.reconstruction.base, &images, &p_read)?;
    progress.check_cancel()?;
    let pool = RegionPool::for_kernel_call();
    let turned = step(&read.views(), &pool, &p_step);
    note_region_reads(&pool, &p_step);
    let (track, report) = turned?;
    let track = Replaced::Next {
        object: Arc::new(track),
        maps: (),
        only_merged: false,
    };
    Ok((TrackOutputs { track }, report))
}

/// Declares the op `$op` for a normal step: its id, title, task name, doc,
/// "good for" text, options struct and the core function it calls.
///
/// Both steps can be cancelled and turn one track, so both are fast. The read
/// of the photographs polls the flag between them. Grown Plane Normal polls it in
/// front of every pick, every window stage of a view's growth and every
/// shift-only fit, and in the reading it ends with. Masked Plane Normal polls it
/// in its Grown Plane stage as that does, and between the rounds and views of
/// its masked fit.
macro_rules! normal_op {
    ($(#[$attr:meta])* $op:ident, $id:literal, $title:literal, $task_name:literal, $doc:literal, $good_for:literal, $options:ty, $step:path) => {
        $(#[$attr])*
        #[derive(Debug, Clone, Copy, Default)]
        pub struct $op;

        impl Op for $op {
            const ID: &'static str = $id;
            type Params = $options;
            type Inputs = TrackInputs;
            type Outputs = TrackOutputs;
            type Values = NormalReport;

            fn meta() -> OpMeta {
                OpMeta {
                    title: $title,
                    task_name: $task_name,
                    doc: $doc,
                    good_for: $good_for,
                    cancellable: true,
                    cost: CostClass::Fast,
                }
            }

            fn check_params(params: &$options) -> Result<(), OpError> {
                Ok(TrackNormal::check(params)?)
            }

            fn check_inputs(inputs: &TrackInputs, _params: &$options) -> Result<(), OpError> {
                Ok(track_normal_preconditions(
                    &inputs.track,
                    &inputs.reconstruction,
                )?)
            }

            fn run(
                inputs: TrackInputs,
                params: &$options,
                ctx: &OpContext<'_>,
                progress: &Progress<'_>,
            ) -> Result<(TrackOutputs, NormalReport), OpError> {
                // A typed caller can run without a check, and what the check
                // refuses is refused before a photograph is read.
                <Self as Op>::check(&inputs, params)?;
                load_and_run(&inputs, ctx, progress, |images, pool, progress| {
                    let TrackInputs {
                        track,
                        reconstruction,
                    } = &inputs;
                    $step(track, reconstruction, images, pool, params, progress)
                })
            }

            fn text(_params: &$options, report: &NormalReport) -> OpText {
                OpText {
                    label: version_label($title),
                    outcome: report.to_string(),
                    sentence: None,
                }
            }
        }
    };
}

normal_op!(
    /// The bench's Grown Plane Normal, [`grown_plane_normal`].
    GrownPlaneNormal,
    "grown_plane_normal",
    "Grown Plane Normal",
    "Grown plane normal",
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
    /// The bench's Masked Plane Normal, [`masked_plane_normal`]. Its
    /// `warm_start` is no param: through [`DynOp`] it is always `None`, and a
    /// typed caller that sets it gives the step its state. Its
    /// `report_cell_positions` is no param either, and through [`DynOp`]
    /// always `false`.
    MaskedPlaneNormal,
    "masked_plane_normal",
    "Masked Plane Normal",
    "Masked plane normal",
    "Turn the track's patch to the plane fitted to the part of a square three patch widths across that lies on it, after Grown Plane Normal.",
    "A precise normal over a whole reconstruction, and measuring patch surfaces, which no \
     other op does. It reads a square three times as wide as the patch, which holds more \
     texture and parallax than the patch, and leaves out the parts that are not on the \
     patch's plane, so it suits a patch beside an edge or in front of another surface. It \
     refines a start within about 10 degrees, which is why it runs Grown Plane Normal \
     first. It fits one plane and no curvature, and weakly textured background such as sky \
     can pass as part of the plane. It leaves the normal as it was only where Grown Plane \
     Normal turns nothing and its own fit stops before its first step. Cost: about four \
     times Grown Plane Normal, a few tenths of a second of one thread per point.",
    MaskedPlaneNormalOptions,
    masked_plane_normal
);

/// A run of a member's op, from its params as JSON to its typed values.
type RunMember = fn(
    &Value,
    TrackInputs,
    &OpContext<'_>,
    &Progress<'_>,
) -> Result<(TrackOutputs, NormalReport), OpError>;

/// A member of the [`TrackNormal`] family: its op, how a member's params
/// become a configured op, and its op's run with typed inputs and values.
#[derive(Clone, Copy)]
pub struct TrackNormalMember {
    /// The member's op.
    pub op: &'static dyn DynOp,
    build: fn(&Value) -> Result<Box<dyn TrackNormal>, ParamsError>,
    run: RunMember,
}

impl TrackNormalMember {
    /// The member of op `T`, whose params are its configured op.
    pub const fn of<T>(op: &'static T) -> Self
    where
        T: Op<Inputs = TrackInputs, Outputs = TrackOutputs, Values = NormalReport>,
        T::Params: TrackNormal,
    {
        Self {
            op,
            build: build::<T>,
            run: run::<T>,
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

    /// Runs the member's op as [`DynOp::run`] does, for a caller that needs the
    /// [`NormalReport`] itself: a [`DynRun`](crate::DynRun) holds it as JSON,
    /// without the per-cell state of a masked-plane fit.
    ///
    /// # Errors
    ///
    /// As [`DynOp::run`].
    pub fn run(
        &self,
        params: &Value,
        inputs: TrackInputs,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(TrackOutputs, NormalReport), OpError> {
        (self.run)(params, inputs, ctx, progress)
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
    Ok(Box::new(T::Params::from_value(params)?))
}

fn run<T>(
    params: &Value,
    inputs: TrackInputs,
    ctx: &OpContext<'_>,
    progress: &Progress<'_>,
) -> Result<(TrackOutputs, NormalReport), OpError>
where
    T: Op<Inputs = TrackInputs, Outputs = TrackOutputs, Values = NormalReport>,
{
    let params = T::Params::from_value(params)?;
    T::check(&inputs, &params)?;
    T::run(inputs, &params, ctx, progress)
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
