// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a run says on each output port, type-erased, from an op of this test
//! with a port for each case, since no registered op makes a new object or
//! leaves a track unchanged; and the readers of a run's outputs, which refuse
//! what they do not take by the op and the port.

use sfmtool_core::bench::EditableTrack;
use sfmtool_core::workspace::cache::WorkspaceCache;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_params::serde_json::json;
use sfmtool_params::{Params, Values};
use sfmtool_progress::Progress;

use super::*;
use crate::reconstruction::refuse_pending_edits;
use crate::{
    registry, replaced_reconstruction, CostClass, DynOp, ObjectType, Op, OpContext, OpError,
    OpMeta, OpText, Outputs, Port, PortRole, ReconstructionMaps, TrackInputs, TrackOutputs,
    VersionLabel,
};

/// Moves the reconstruction's points by a map and copies its track, or leaves
/// both as they are.
struct CopyTrack;

#[derive(Debug, Clone, PartialEq, Default, Params)]
struct CopyTrackOptions {
    /// How many copies of the track to make. With none the reconstruction is
    /// unchanged.
    copies: usize,
}

#[derive(Debug, Clone, PartialEq, Values)]
struct CopyTrackReport {
    /// The copies made.
    copies: usize,
}

struct CopyTrackOutputs {
    track: Replaced<EditableTrack>,
    reconstruction: Replaced<EditedReconstruction>,
    copies: Vec<Arc<EditableTrack>>,
}

impl Outputs for CopyTrackOutputs {
    const PORTS: &'static [Port] = &[
        Port {
            name: "track",
            object_type: ObjectType::Track,
            doc: "The track.",
            role: Some(PortRole::Replaces("track")),
        },
        Port {
            name: "reconstruction",
            object_type: ObjectType::Reconstruction,
            doc: "The reconstruction.",
            role: Some(PortRole::Replaces("reconstruction")),
        },
        Port {
            name: "copies",
            object_type: ObjectType::Track,
            doc: "The copies.",
            role: Some(PortRole::New),
        },
    ];

    fn into_values(self) -> Vec<OutputValue> {
        let copies = self.copies.into_iter().map(ObjectValue::from_arc);
        vec![
            self.track.into(),
            self.reconstruction.into(),
            OutputValue::New(copies.collect()),
        ]
    }
}

/// The map of the points that [`CopyTrack`] states.
fn moved() -> PointMap {
    PointMap::Replaced(vec![(0, 9)])
}

impl Op for CopyTrack {
    const ID: &'static str = "copy_track";
    type Params = CopyTrackOptions;
    type Inputs = TrackInputs;
    type Outputs = CopyTrackOutputs;
    type Values = CopyTrackReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Copy Track",
            task_name: "Copy track",
            doc: "Copy the track.",
            good_for: "",
            cancellable: false,
            cost: CostClass::Fast,
        }
    }

    fn check_params(_params: &CopyTrackOptions) -> Result<(), OpError> {
        Ok(())
    }

    fn check_inputs(_inputs: &TrackInputs, _params: &CopyTrackOptions) -> Result<(), OpError> {
        Ok(())
    }

    fn run(
        inputs: TrackInputs,
        params: &CopyTrackOptions,
        _ctx: &OpContext<'_>,
        _progress: &Progress<'_>,
    ) -> Result<(CopyTrackOutputs, CopyTrackReport), OpError> {
        let copies = params.copies;
        let reconstruction = match copies {
            0 => Replaced::Unchanged,
            _ => Replaced::Next {
                object: inputs.reconstruction,
                maps: ReconstructionMaps { points: moved() },
                only_merged: false,
            },
        };
        let track = match copies {
            0 => Replaced::Unchanged,
            _ => Replaced::Next {
                object: Arc::clone(&inputs.track),
                maps: (),
                only_merged: false,
            },
        };
        let outputs = CopyTrackOutputs {
            track,
            reconstruction,
            copies: vec![inputs.track; copies],
        };
        Ok((outputs, CopyTrackReport { copies }))
    }

    fn text(_params: &CopyTrackOptions, report: &CopyTrackReport) -> OpText {
        OpText {
            label: VersionLabel::around("Copied", ""),
            outcome: format!("{} copies", report.copies),
            sentence: None,
        }
    }
}

fn track() -> Arc<EditableTrack> {
    Arc::new(EditableTrack::empty_cluster())
}

fn reconstruction() -> Arc<EditedReconstruction> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-data/images/seoul_bull_sculpture/",
        "seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr"
    );
    let recon = SfmrReconstruction::load(path.as_ref(), &Progress::none());
    let recon = recon.expect("the solve file loads");
    Arc::new(EditedReconstruction::new(Arc::new(recon)))
}

/// Each case reaches a caller of `DynOp` on its port, in the ports' order: the
/// object itself and not a copy, a reconstruction with the map of its points, a
/// track with none, and as many new objects as the run made.
#[test]
fn a_run_answers_each_output_port_in_its_own_case() {
    let (track, reconstruction) = (track(), reconstruction());
    let cache = WorkspaceCache::with_photographs(&reconstruction.base.workspace_dir, Vec::new());
    let run = |copies: usize| {
        let op: &dyn DynOp = &CopyTrack;
        let inputs = [
            ObjectValue::from_arc(Arc::clone(&track)),
            ObjectValue::from_arc(Arc::clone(&reconstruction)),
        ];
        let params = json!({ "copies": copies });
        op.run(&inputs, &params, &OpContext::new(&cache), &Progress::none())
            .expect("the op runs")
            .outputs
    };

    let changed = run(2);
    let [OutputValue::Next {
        object: next_track,
        maps: track_maps,
        ..
    }, OutputValue::Next { object, maps, .. }, OutputValue::New(copies)] = &changed[..]
    else {
        panic!("two next objects and the new ones, not {changed:?}");
    };
    assert!(Arc::ptr_eq(&next_track.get_arc().unwrap(), &track));
    assert_eq!(track_maps.points(), None);
    assert!(Arc::ptr_eq(&object.get_arc().unwrap(), &reconstruction));
    assert_eq!(maps.points(), Some(&moved()));
    assert_eq!(copies.len(), 2);
    for copy in copies {
        assert_eq!(copy.object_type(), ObjectType::Track);
        assert!(Arc::ptr_eq(&copy.get_arc().unwrap(), &track));
    }

    let unchanged = run(0);
    let [OutputValue::Unchanged, OutputValue::Unchanged, OutputValue::New(copies)] = &unchanged[..]
    else {
        panic!("two unchanged objects and no new one, not {unchanged:?}");
    };
    assert!(copies.is_empty());
}

/// An op that leaves its caller with a reconstruction that has pending edits is
/// refused through `DynOp`, whether it says that its input is unchanged or gives a
/// next version, and a reconstruction it only reads is none of its outputs.
#[test]
fn a_run_that_leaves_pending_edits_is_an_error() {
    let mut pending = EditedReconstruction::clone(&reconstruction());
    pending.delete_points(&[3]).unwrap();
    let pending = Arc::new(pending);
    let cache = WorkspaceCache::with_photographs(&pending.base.workspace_dir, Vec::new());
    let inputs = [
        ObjectValue::from_arc(track()),
        ObjectValue::from_arc(pending),
    ];
    for copies in [0, 1] {
        let op: &dyn DynOp = &CopyTrack;
        let params = json!({ "copies": copies });
        let run = op.run(&inputs, &params, &OpContext::new(&cache), &Progress::none());
        let expected = OpError::UnexpectedOutput {
            op: "copy_track",
            port: "reconstruction",
            got: "a reconstruction with pending edits".to_string(),
        };
        assert_eq!(run.map(|_| ()), Err(expected), "{copies} copies");
    }

    // A normal step reads the reconstruction and replaces its track.
    let op = registry::op("grown_plane_normal").unwrap();
    let track = OutputValue::Next {
        object: inputs[0].clone(),
        maps: IndexMaps::default(),
        only_merged: false,
    };
    assert_eq!(refuse_pending_edits(op, &inputs, &[track]), Ok(()));
}

/// A caller that edits one reconstruction gets the next one with its map, as the
/// one holder of it, or "unchanged", whose maps lead each index to itself.
#[test]
fn the_outputs_of_an_edit_are_read_as_the_reconstruction_it_replaced() {
    let op = registry::op("prune_covered_observations").unwrap();
    let object = reconstruction();
    let next = Replaced::Next {
        object: Arc::clone(&object),
        maps: ReconstructionMaps { points: moved() },
        only_merged: true,
    };
    let read = replaced_reconstruction(op, vec![next.into()]).unwrap();
    assert_eq!(read.maps().points, moved());
    assert!(read.changed_nothing());
    let Replaced::Next { object: read, .. } = read else {
        panic!("a next version, not {read:?}");
    };
    assert!(Arc::ptr_eq(&read, &object));
    // `object` and `read`: a surface takes the value out with no copy.
    assert_eq!(Arc::strong_count(&object), 2);

    let read = replaced_reconstruction(op, vec![OutputValue::Unchanged]).unwrap();
    assert!(matches!(read, Replaced::Unchanged));
    assert_eq!(read.maps().points.forward(7), Some(7));
}

/// Anything else is an error that names the op and the port, and no refusal of
/// the request.
#[test]
fn an_output_a_caller_does_not_take_is_an_error_that_names_the_op_and_the_port() {
    let prune = registry::op("prune_covered_observations").unwrap();
    let normal = registry::op("grown_plane_normal").unwrap();
    let edited = ObjectValue::from_arc(reconstruction());
    let next = |object: &ObjectValue, maps: IndexMaps| OutputValue::Next {
        object: object.clone(),
        maps,
        only_merged: false,
    };
    let bench_track = ObjectValue::from_arc(track());
    let points = || IndexMaps::of_points(moved());
    let new = OutputValue::New(vec![edited.clone()]);
    let two = vec![OutputValue::Unchanged, new.clone()];
    for (op, port, outputs, got) in [
        (prune, "reconstruction", vec![new], "1 new object(s)"),
        (prune, "reconstruction", vec![], "nothing"),
        (prune, "reconstruction", two, "more than one output"),
        (
            prune,
            "reconstruction",
            vec![next(&bench_track, IndexMaps::default())],
            "a next track",
        ),
        (
            prune,
            "reconstruction",
            vec![next(&edited, IndexMaps::default())],
            "a next reconstruction without the map of its points",
        ),
        // An op that writes a track, whose "unchanged" is about the track.
        (
            normal,
            "track",
            vec![OutputValue::Unchanged],
            "\"unchanged\"",
        ),
        (
            normal,
            "track",
            vec![next(&edited, points())],
            "a next reconstruction",
        ),
    ] {
        let error = replaced_reconstruction(op, outputs).expect_err(got);
        let expected = OpError::UnexpectedOutput {
            op: op.id(),
            port,
            got: got.to_string(),
        };
        assert_eq!(error, expected);
        let said = format!("the op {} gave {got} on its output port `{port}`", op.id());
        assert!(error.to_string().starts_with(&said), "{error}");
        assert!(!error.is_refusal());
    }
}

/// A caller that needs the turned track gets it, and an error for a normal step
/// that says its track is unchanged.
#[test]
fn an_unchanged_track_is_an_error_for_a_caller_of_a_normal_step() {
    let op = registry::op("masked_plane_normal").unwrap();
    let object = track();
    let next = Replaced::Next {
        object: Arc::clone(&object),
        maps: (),
        only_merged: false,
    };
    let turned = TrackOutputs { track: next }.into_next_track(op).unwrap();
    assert!(Arc::ptr_eq(&turned, &object));
    let track = Replaced::Unchanged;
    assert_eq!(
        TrackOutputs { track }.into_next_track(op),
        Err(OpError::UnexpectedOutput {
            op: "masked_plane_normal",
            port: "track",
            got: "\"unchanged\"".to_string(),
        })
    );
}
