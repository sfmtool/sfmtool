// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expand All Track Views as an op: the bench's geometry search, evaluation
//! and commit, run on the track of each point of a reconstruction.

use std::sync::Arc;

use sfmtool_core::bench::{
    expand_track_views, ExpandTrackViewsError, ExpandTrackViewsOptions, ExpandTrackViewsReport,
};
use sfmtool_core::EditedReconstruction;
use sfmtool_params::ParamPath;
use sfmtool_progress::Progress;

use crate::error::OpError;
use crate::object::{ObjectType, ObjectValue};
use crate::op::{Op, OpContext, OpMeta};
use crate::port::{check_count, take, Port, PortRole, Ports};

/// The reconstruction Expand All Track Views reads.
#[derive(Debug, Clone)]
pub struct ExpandTrackViewsInputs {
    /// The reconstruction.
    pub reconstruction: Arc<EditedReconstruction>,
}

impl Ports for ExpandTrackViewsInputs {
    const PORTS: &'static [Port] = &[Port {
        name: "reconstruction",
        object_type: ObjectType::Reconstruction,
        doc: "The reconstruction whose tracks are expanded.",
        role: None,
    }];

    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError> {
        check_count(Self::PORTS, objects)?;
        Ok(Self {
            reconstruction: take(Self::PORTS, objects, 0)?,
        })
    }

    fn into_objects(self) -> Vec<ObjectValue> {
        vec![ObjectValue::from_arc(self.reconstruction)]
    }
}

/// The reconstruction Expand All Track Views writes.
#[derive(Debug, Clone)]
pub struct ExpandTrackViewsOutputs {
    /// The reconstruction with the added observations, the next version of
    /// the input.
    pub reconstruction: Arc<EditedReconstruction>,
}

impl Ports for ExpandTrackViewsOutputs {
    const PORTS: &'static [Port] = &[Port {
        name: "reconstruction",
        object_type: ObjectType::Reconstruction,
        doc: "The reconstruction with the added observations.",
        role: Some(PortRole::Replaces("reconstruction")),
    }];

    fn from_objects(objects: &[ObjectValue]) -> Result<Self, OpError> {
        check_count(Self::PORTS, objects)?;
        Ok(Self {
            reconstruction: take(Self::PORTS, objects, 0)?,
        })
    }

    fn into_objects(self) -> Vec<ObjectValue> {
        vec![ObjectValue::from_arc(self.reconstruction)]
    }
}

/// Expand All Track Views: [`expand_track_views()`] on every point of a
/// reconstruction.
///
/// A reconstruction with point edits not yet merged is materialised first,
/// and the output is a reconstruction with none. The report's
/// [`index`](sfmtool_core::bench::ExpandedTrack::index) is a point's index
/// in the output, which is its index in the input where the input has no
/// pending edits.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpandAllTrackViews;

impl ExpandAllTrackViews {
    /// The part of [`Op::check`] that reads the params alone, for a surface
    /// that refuses its settings before it has a reconstruction, as a command
    /// line does.
    ///
    /// # Errors
    ///
    /// [`OpError::NoViewSource`], naming `geometry.enabled`, where every
    /// source of views is off, and [`OpError::ExpandTrackViews`] for a bar
    /// that is not a number in `0 ..= 1`.
    pub fn check_params(params: &ExpandTrackViewsOptions) -> Result<(), OpError> {
        params.check().map_err(refusal)
    }
}

impl Op for ExpandAllTrackViews {
    const ID: &'static str = "expand_all_track_views";
    type Params = ExpandTrackViewsOptions;
    type Inputs = ExpandTrackViewsInputs;
    type Outputs = ExpandTrackViewsOutputs;
    type Values = ExpandTrackViewsReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Expand All Track Views",
            doc: "For each point, find the images that see its patch and that its track does \
                  not observe, and add an observation in each one that the track's thresholds \
                  take in. No observation a point has is removed or moved. The report's \
                  `index` numbers the output's points, which differ from the input's where the \
                  input has pending point edits.",
            good_for: "",
        }
    }

    fn check(
        _inputs: &ExpandTrackViewsInputs,
        params: &ExpandTrackViewsOptions,
    ) -> Result<(), OpError> {
        Self::check_params(params)
    }

    fn run(
        inputs: ExpandTrackViewsInputs,
        params: &ExpandTrackViewsOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(ExpandTrackViewsOutputs, ExpandTrackViewsReport), OpError> {
        Self::check_params(params)?;
        let edited = &inputs.reconstruction;
        let materialized;
        let recon = if edited.has_edits() {
            materialized = edited.materialize().0;
            &materialized
        } else {
            &*edited.base
        };
        let (next, report) =
            expand_track_views(recon, ctx.images, ctx.pool, params, progress).map_err(refusal)?;
        Ok((
            ExpandTrackViewsOutputs {
                reconstruction: Arc::new(EditedReconstruction::new(Arc::new(next))),
            },
            report,
        ))
    }
}

/// The run's refusal as an op error: with every source switched off, the
/// refusal names the switch.
fn refusal(e: ExpandTrackViewsError) -> OpError {
    match e {
        ExpandTrackViewsError::NoSource => OpError::NoViewSource {
            path: ParamPath::root().key("geometry").key("enabled"),
        },
        e => OpError::ExpandTrackViews(e),
    }
}
