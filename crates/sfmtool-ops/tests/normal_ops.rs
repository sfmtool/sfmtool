// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The normal ops and Refine All Normals on a real track: the seoul_bull
//! ground truth and its photographs, which are checked in. Each op through
//! `DynOp` gives what its core step gives called directly; Refine All
//! Normals through its op gives what `refine_normals` gives for each member
//! of the family; wrong objects and bad params are refused by port and by
//! path; and the values a run writes fit the op's values schema.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use sfmtool_core::bench::{
    create_track, evaluate, finite_difference_normal, grid_plane_normal, grown_plane_normal,
    masked_plane_normal, pairwise_flow_normal, refine_normals, refine_normals_by, Bench,
    CreateTrackOptions, EditableTrack, EvaluateOptions, FiniteDifferenceOptions,
    GridPlaneNormalOptions, GrownPlaneNormalOptions, MaskedPlaneNormalOptions, NormalError,
    NormalReport, PairwiseFlowNormalOptions, RefineNormalsOptions, RefineNormalsReport,
    RefineNormalsStep, TrackNormal,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::{EditedReconstruction, RigidTransform, SfmrReconstruction};
use sfmtool_ops::registry::{self, OPS, TRACK_NORMAL};
use sfmtool_ops::{
    DynOp, ObjectType, ObjectValue, OpContext, OpError, PortRole, RefineAllNormalsOptions,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{FieldType, ParamPath, Params, ParamsErrorKind, Values};
use sfmtool_progress::Progress;

/// The seoul_bull ground truth, its photographs and poses, and the first
/// point with at least eight observations on the bench, evaluated.
struct GroundTruth {
    recon: Arc<SfmrReconstruction>,
    sources: Vec<Arc<TiledPhotograph>>,
    poses: Vec<RigidTransform>,
    track: EditableTrack,
    edited: EditedReconstruction,
}

impl GroundTruth {
    fn get() -> &'static GroundTruth {
        static ONCE: OnceLock<GroundTruth> = OnceLock::new();
        ONCE.get_or_init(GroundTruth::load)
    }

    fn load() -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-data/images/seoul_bull_sculpture");
        let recon = SfmrReconstruction::load(
            &dir.join("seoul_bull_sculpture_ground_truth_v01.sfmr"),
            &Progress::none(),
        )
        .expect("the ground truth loads");
        let images = &recon.image_set.images;
        let paths: Vec<PathBuf> = images.iter().map(|i| dir.join(&i.name)).collect();
        let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
        let (found, _) = PhotographCache::new(PhotographCacheOptions {
            budget_bytes: 0,
            ..Default::default()
        })
        .get_many(&refs, &Progress::none())
        .expect("nothing cancels the decode");
        let sources: Vec<Arc<TiledPhotograph>> = found
            .into_iter()
            .map(|p| p.expect("every photograph is checked in"))
            .collect();
        let poses: Vec<RigidTransform> = images
            .iter()
            .map(|image| {
                let q = image.quaternion_wxyz;
                let t = image.translation_xyz;
                RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
            })
            .collect();
        let recon = Arc::new(recon);
        let edited = EditedReconstruction::new(Arc::clone(&recon));
        let offsets = &recon.point_set.observation_offsets;
        let point = (0..recon.point_count())
            .find(|&p| offsets[p + 1] - offsets[p] >= 8)
            .expect("the ground truth has a long track") as u32;
        let (bench, report) = create_track(
            &Bench::new(),
            &edited,
            point,
            &CreateTrackOptions::default(),
        )
        .expect("the point is live");
        let (track, _) = evaluate(
            bench.track(&report.label).expect("just put on"),
            &edited,
            &views_of(&recon, &poses, &sources),
            &RegionPool::for_kernel_call(),
            &EvaluateOptions::default(),
            &Progress::none(),
        )
        .expect("the track reads");
        Self {
            recon,
            sources,
            poses,
            track,
            edited,
        }
    }

    fn views(&self) -> Vec<ProjectedImage<'_>> {
        views_of(&self.recon, &self.poses, &self.sources)
    }

    /// The track and the reconstruction, as a normal op's inputs.
    fn track_inputs(&self) -> Vec<ObjectValue> {
        vec![
            ObjectValue::new(self.track.clone()),
            ObjectValue::new(self.edited.clone()),
        ]
    }

    /// The first `n` points with at least six observations.
    fn some_points(&self, n: usize) -> Vec<u32> {
        let offsets = &self.recon.point_set.observation_offsets;
        (0..self.recon.point_count())
            .filter(|&p| offsets[p + 1] - offsets[p] >= 6)
            .take(n)
            .map(|p| p as u32)
            .collect()
    }
}

/// One view per image of `recon`.
fn views_of<'a>(
    recon: &'a SfmrReconstruction,
    poses: &'a [RigidTransform],
    sources: &'a [Arc<TiledPhotograph>],
) -> Vec<ProjectedImage<'a>> {
    recon
        .image_set
        .images
        .iter()
        .zip(poses)
        .zip(sources)
        .map(|((image, cam_from_world), source)| ProjectedImage {
            camera: &recon.image_set.cameras[image.camera_index as usize],
            cam_from_world,
            source,
        })
        .collect()
}

#[test]
fn the_registry_lists_every_op_and_the_family_s_members() {
    let ids: Vec<&str> = OPS.iter().map(|op| op.id()).collect();
    assert_eq!(
        ids,
        [
            "grown_plane_normal",
            "pairwise_flow_normal",
            "masked_plane_normal",
            "grid_plane_normal",
            "finite_difference_normal",
            "refine_all_normals",
        ]
    );
    for id in &ids {
        assert_eq!(registry::op(id).map(|op| op.id()), Some(*id));
    }
    assert!(registry::op("guess").is_none());
    let members: Vec<&str> = TRACK_NORMAL.iter().map(|m| m.op.id()).collect();
    assert_eq!(members, ids[..5]);
    for op in OPS {
        op.params_schema().check_defaults().unwrap();
        op.params_schema().check_conditions().unwrap();
        assert!(!op.meta().title.is_empty() && op.meta().doc.ends_with('.'));
        for port in op.outputs() {
            let Some(PortRole::Replaces(input)) = port.role else {
                panic!("{}'s output replaces an input", op.id());
            };
            assert!(op.inputs().iter().any(|p| p.name == input));
        }
        assert!(op.inputs().iter().all(|port| port.role.is_none()));
    }
    let normal = registry::op("grown_plane_normal").unwrap();
    let types: Vec<ObjectType> = normal.inputs().iter().map(|p| p.object_type).collect();
    assert_eq!(types, [ObjectType::Track, ObjectType::Reconstruction]);
    assert_eq!(normal.outputs()[0].object_type, ObjectType::Track);
}

/// Runs op `id` through `DynOp` at `params` and the core step directly, and
/// checks that both give the same track and the same report, whose estimate
/// is of `kind`.
fn assert_op_is_the_step(
    id: &str,
    params: Value,
    kind: &str,
    direct: impl FnOnce(
        &EditableTrack,
        &EditedReconstruction,
        &[ProjectedImage<'_>],
        &RegionPool,
    ) -> Result<(EditableTrack, NormalReport), NormalError>,
) {
    let truth = GroundTruth::get();
    let views = truth.views();
    let pool = RegionPool::for_kernel_call();
    let ctx = OpContext {
        images: &views,
        pool: &pool,
    };
    let op = registry::op(id).unwrap();
    let run = op
        .run(&truth.track_inputs(), &params, &ctx, &Progress::none())
        .unwrap();
    let (track, report) = direct(&truth.track, &truth.edited, &views, &pool).unwrap();
    assert_eq!(run.outputs.len(), 1);
    let turned = run.outputs[0].get::<EditableTrack>().expect("a track");
    assert_eq!(*turned, track);
    assert_eq!(run.values, report.to_value());
    assert_eq!(run.values["estimate"]["kind"], kind);
    NormalReport::schema().check_values(&run.values).unwrap();
    assert_eq!(op.values_schema(), NormalReport::schema());
}

#[test]
fn grown_plane_normal_through_its_op_is_the_step() {
    assert_op_is_the_step(
        "grown_plane_normal",
        json!({}),
        "grown_plane",
        |t, e, v, p| {
            let options = GrownPlaneNormalOptions::default();
            grown_plane_normal(t, e, v, p, &options, &Progress::none())
        },
    );
}

/// The pairwise-flow normal at one round of two pairs, its cheapest
/// settings: its dense flow costs seconds at its defaults.
fn cheap_pairwise_flow() -> (Value, PairwiseFlowNormalOptions) {
    let options = PairwiseFlowNormalOptions {
        rounds: 1,
        max_pairs: 2,
        ..Default::default()
    };
    (json!({ "rounds": 1, "max_pairs": 2 }), options)
}

#[test]
fn pairwise_flow_normal_through_its_op_is_the_step() {
    let (params, options) = cheap_pairwise_flow();
    assert_op_is_the_step(
        "pairwise_flow_normal",
        params,
        "pairwise_flow",
        |t, e, v, p| pairwise_flow_normal(t, e, v, p, &options, &Progress::none()),
    );
}

#[test]
fn masked_plane_normal_through_its_op_is_the_step() {
    assert_op_is_the_step(
        "masked_plane_normal",
        json!({}),
        "masked_plane",
        |t, e, v, p| {
            let options = MaskedPlaneNormalOptions::default();
            masked_plane_normal(t, e, v, p, &options, &Progress::none())
        },
    );
}

#[test]
fn grid_plane_normal_through_its_op_is_the_step() {
    assert_op_is_the_step(
        "grid_plane_normal",
        json!({}),
        "grid_plane_cells",
        |t, e, v, p| {
            let options = GridPlaneNormalOptions::default();
            grid_plane_normal(t, e, v, p, &options, &Progress::none())
        },
    );
}

#[test]
fn finite_difference_normal_through_its_op_is_the_step() {
    // A param other than its default, so the JSON is read, not ignored.
    assert_op_is_the_step(
        "finite_difference_normal",
        json!({ "pieces": 4 }),
        "finite_difference",
        |t, e, v, p| {
            let options = FiniteDifferenceOptions {
                pieces: 4,
                ..Default::default()
            };
            finite_difference_normal(t, e, v, p, &options, &Progress::none())
        },
    );
}

#[test]
fn a_wrong_object_or_a_bad_param_is_refused_by_port_or_path() {
    let truth = GroundTruth::get();
    let op = registry::op("grown_plane_normal").unwrap();
    let mut swapped = truth.track_inputs();
    swapped.swap(0, 1);
    assert_eq!(
        op.check(&swapped, &json!({})),
        Err(OpError::WrongObjectType {
            port: "track",
            expected: ObjectType::Track,
            got: ObjectType::Reconstruction,
        })
    );
    assert_eq!(
        op.check(&truth.track_inputs()[..1], &json!({})),
        Err(OpError::PortCount {
            expected: 2,
            got: 1
        })
    );
    let params_error =
        |op: &dyn DynOp, inputs: &[ObjectValue], params: Value| match op.check(inputs, &params) {
            Err(OpError::Params(e)) => e,
            other => panic!("expected a params error, got {other:?}"),
        };
    let e = params_error(op, &truth.track_inputs(), json!({ "spot_window": "wide" }));
    assert_eq!(e.path().to_string(), "spot_window");
    assert!(matches!(e.kind(), ParamsErrorKind::WrongType { .. }));
    let e = params_error(op, &truth.track_inputs(), json!({ "spot_widow": 9 }));
    assert_eq!(e.path().to_string(), "spot_widow");
    // The op's own check runs after the params are read.
    assert!(op.check(&truth.track_inputs(), &json!({})).is_ok());

    let refine = registry::op("refine_all_normals").unwrap();
    let recon = [ObjectValue::new(truth.edited.clone())];
    assert_eq!(
        refine.check(&[ObjectValue::new(truth.track.clone())], &json!({})),
        Err(OpError::WrongObjectType {
            port: "reconstruction",
            expected: ObjectType::Reconstruction,
            got: ObjectType::Track,
        })
    );
    let e = params_error(refine, &recon, json!({ "normal": { "op": "guess" } }));
    assert_eq!(e.path().to_string(), "normal.op");
    let e = params_error(
        refine,
        &recon,
        json!({ "normal": { "op": "grown_plane_normal", "params": { "pieces": 4 } } }),
    );
    assert_eq!(e.path().to_string(), "normal.params.pieces");
    let e = params_error(refine, &recon, json!({ "point_indexes": [1, -2] }));
    assert_eq!(e.path().to_string(), "point_indexes[1]");
    assert!(refine.check(&recon, &json!({})).is_ok());
}

#[test]
fn refine_all_normals_params_choose_a_member_of_the_family() {
    let schema = RefineAllNormalsOptions::schema();
    let FieldType::OpChoice(choice) = &schema.field("normal").unwrap().field_type else {
        panic!("`normal` is an op choice");
    };
    assert_eq!(choice.family, "track_normal");
    assert_eq!(choice.default, "masked_plane_normal");
    let ids: Vec<&str> = TRACK_NORMAL.iter().map(|m| m.op.id()).collect();
    assert_eq!(choice.ids(), ids);
    for member in TRACK_NORMAL {
        assert_eq!(
            choice.member(member.op.id()).unwrap().params,
            member.op.params_schema()
        );
    }
    // The default is the existing path's default step at its defaults.
    let defaults = RefineAllNormalsOptions::default();
    assert_eq!(
        defaults.normal.params(),
        &MaskedPlaneNormalOptions::default().to_value()
    );
    assert_eq!(
        sfmtool_ops::TrackNormalFamily::build(&defaults.normal)
            .unwrap()
            .colour_reading(),
        MaskedPlaneNormalOptions::default().colour_reading
    );
    let json_schema = schema.to_json_schema("");
    assert_eq!(
        json_schema["properties"]["normal"]["properties"]["op"]["enum"],
        json!([
            "grown_plane_normal",
            "pairwise_flow_normal",
            "masked_plane_normal",
            "grid_plane_normal",
            "finite_difference_normal",
        ])
    );
}

/// Every alternative a caller can choose says what it is good for: each member
/// of a family, and each variant with settings, wherever it is in a params
/// schema. The derive refuses a variant with none; this also covers a schema
/// written by hand. The first sentence stands for the whole in a narrow place,
/// so there is one, and it is short.
#[test]
fn every_alternative_with_settings_says_what_it_is_good_for() {
    fn walk(field_type: &FieldType, at: &str, seen: &mut Vec<String>) {
        let mut say = |name: &str, text: &str| {
            assert!(
                !text.is_empty(),
                "{at}: {name} does not say what it is good for"
            );
            let first = text.split(". ").next().expect("a sentence");
            assert!(first.len() < 250, "{at}: {name}'s first sentence is long");
            seen.push(format!("{at}={name}"));
        };
        match field_type {
            FieldType::Struct(schema) => {
                for field in &schema.fields {
                    walk(&field.field_type, &format!("{at}.{}", field.name), seen);
                }
            }
            FieldType::Optional(item) | FieldType::List(item) => walk(item, at, seen),
            FieldType::TaggedVariant { variants } => {
                for v in variants.iter().filter(|v| !v.fields.fields.is_empty()) {
                    say(v.name, v.good_for);
                }
                for v in variants {
                    walk(&FieldType::Struct(v.fields.clone()), at, seen);
                }
            }
            FieldType::OpChoice(choice) => {
                for m in &choice.members {
                    say(m.id, m.good_for);
                }
                for m in &choice.members {
                    walk(
                        &FieldType::Struct(m.params.clone()),
                        &format!("{at}.{}", m.id),
                        seen,
                    );
                }
            }
            _ => {}
        }
    }
    let mut seen = Vec::new();
    for op in registry::OPS {
        walk(&FieldType::Struct(op.params_schema()), op.id(), &mut seen);
    }
    for expected in [
        "refine_all_normals.normal=grid_plane_normal",
        "grown_plane_normal.fit.localize.window=gaussian",
        "grown_plane_normal.fit.localize.sampler=per_view",
    ] {
        assert!(seen.iter().any(|s| s == expected), "{expected} in {seen:?}");
    }
}

/// Refines `points` of the ground truth with Refine All Normals' op at
/// `normal`, and returns the reconstruction, the report and the values.
fn refine_through_op(
    normal: Value,
    points: &[u32],
) -> (Arc<EditedReconstruction>, RefineNormalsReport, Value) {
    let truth = GroundTruth::get();
    let views = truth.views();
    let pool = RegionPool::for_kernel_call();
    let ctx = OpContext {
        images: &views,
        pool: &pool,
    };
    let params = json!({ "normal": normal, "point_indexes": points });
    let typed = RefineAllNormalsOptions::from_value(&params).unwrap();
    let (outputs, report) = <sfmtool_ops::RefineAllNormals as sfmtool_ops::Op>::run(
        sfmtool_ops::ReconstructionPorts {
            reconstruction: Arc::new(truth.edited.clone()),
        },
        &typed,
        &ctx,
        &Progress::none(),
    )
    .unwrap();
    let dynamic = registry::op("refine_all_normals")
        .unwrap()
        .run(
            &[ObjectValue::new(truth.edited.clone())],
            &params,
            &ctx,
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(dynamic.values, report.to_value());
    RefineNormalsReport::schema()
        .check_values(&dynamic.values)
        .unwrap();
    (outputs.reconstruction, report, dynamic.values)
}

/// Each point's normal and patch axes, as stored.
fn normals(recon: &SfmrReconstruction) -> Vec<[f32; 3]> {
    recon
        .point_set
        .points
        .iter()
        .map(|p| [p.normal.x, p.normal.y, p.normal.z])
        .collect()
}

fn assert_refined_alike(
    by_op: &EditedReconstruction,
    report: &RefineNormalsReport,
    (direct, direct_report): (SfmrReconstruction, RefineNormalsReport),
) {
    assert_eq!(*report, direct_report);
    assert_eq!(normals(&by_op.base), normals(&direct));
    assert_eq!(
        by_op.base.point_set.patch_u_halfvec_xyz,
        direct.point_set.patch_u_halfvec_xyz
    );
    assert_eq!(report.read(), 3);
}

/// Refine All Normals through the op, for each member that the existing
/// `RefineNormalsStep` names, is `refine_normals` with that step, the
/// member's params `params`.
fn assert_refine_matches_step(id: &str, params: Value, step: RefineNormalsStep) {
    let truth = GroundTruth::get();
    let points = truth.some_points(3);
    let (by_op, report, values) = refine_through_op(json!({ "op": id, "params": params }), &points);
    let direct = refine_normals(
        &truth.recon,
        &truth.views(),
        &RegionPool::for_kernel_call(),
        &RefineNormalsOptions {
            step,
            point_indexes: Some(points),
        },
        &Progress::none(),
    )
    .unwrap();
    assert_refined_alike(&by_op, &report, direct);
    assert!(report.turned() > 0, "{id} turned a point");
    assert_ne!(normals(&by_op.base), normals(&truth.recon));
    let measured_colour = report.colour_test.is_some();
    assert_eq!(values["colour_test"].is_null(), !measured_colour);
}

/// For a member `RefineNormalsStep` does not name, `refine_normals_by` with
/// its options, the member's params `params`. Returns the values, and the
/// value of a point the step turned.
fn assert_refine_matches_by(id: &str, params: Value, step: &dyn TrackNormal) -> (Value, Value) {
    let truth = GroundTruth::get();
    let points = truth.some_points(3);
    let (by_op, report, values) = refine_through_op(json!({ "op": id, "params": params }), &points);
    let direct = refine_normals_by(
        &truth.recon,
        &truth.views(),
        &RegionPool::for_kernel_call(),
        step,
        Some(&points),
        &Progress::none(),
    )
    .unwrap();
    assert_refined_alike(&by_op, &report, direct);
    let turned = values["points"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["outcome"]["kind"] == "turned")
        .unwrap_or_else(|| panic!("{id} turned no point"))
        .clone();
    (values, turned)
}

/// Grid-plane settings that turn points of the ground truth, which the
/// defaults leave unchanged: more renders, and a looser stop.
fn turning_grid_plane() -> (Value, GridPlaneNormalOptions) {
    let options = GridPlaneNormalOptions {
        max_iterations: 20,
        update_tolerance_px: 2.0,
        ..Default::default()
    };
    (
        json!({ "max_iterations": 20, "update_tolerance_px": 2.0 }),
        options,
    )
}

#[test]
fn refine_all_normals_by_grown_plane_is_refine_normals() {
    assert_refine_matches_step(
        "grown_plane_normal",
        json!({}),
        RefineNormalsStep::GrownPlane(GrownPlaneNormalOptions::default()),
    );
}

#[test]
fn refine_all_normals_by_pairwise_flow_is_refine_normals() {
    let (params, options) = cheap_pairwise_flow();
    assert_refine_matches_step(
        "pairwise_flow_normal",
        params,
        RefineNormalsStep::PairwiseFlow(options),
    );
}

#[test]
fn refine_all_normals_by_masked_plane_is_refine_normals() {
    assert_refine_matches_step(
        "masked_plane_normal",
        json!({}),
        RefineNormalsStep::MaskedPlane(Box::default()),
    );
}

#[test]
fn refine_all_normals_by_grid_plane_is_refine_normals_by() {
    let (params, options) = turning_grid_plane();
    let (values, turned) = assert_refine_matches_by("grid_plane_normal", params, &options);
    assert_eq!(turned["outcome"]["by"]["kind"], "grid_plane");
    // No step but the masked plane reads a colour test: null, not absent.
    assert_eq!(values["colour_test"], Value::Null);
}

#[test]
fn refine_all_normals_by_finite_difference_is_refine_normals_by() {
    let (values, turned) = assert_refine_matches_by(
        "finite_difference_normal",
        json!({}),
        &FiniteDifferenceOptions::default(),
    );
    let points = values["points"].as_array().unwrap();
    assert_eq!(points.len(), GroundTruth::get().recon.point_count());
    // A turned point says which step turned it; a cross layout measures no
    // off-plane distance, which is null.
    assert_eq!(turned["outcome"]["by"]["kind"], "finite_difference");
    assert_eq!(turned["outcome"]["by"]["off_plane"], Value::Null);
}

#[test]
fn the_report_schemas_hold_no_default_and_no_range() {
    for schema in [NormalReport::schema(), RefineNormalsReport::schema()] {
        assert!(!schema.fields.is_empty());
        for field in &schema.fields {
            assert_eq!(field.default, Value::Null, "{}", field.name);
            assert_eq!(field.range, None, "{}", field.name);
        }
        // Every name the derive writes is a valid wire name and every
        // `show_if` it could carry is consistent.
        schema.check_conditions().unwrap();
    }
    // An empty report writes every field, `colour_test` as null.
    let empty = RefineNormalsReport::default().to_value();
    assert_eq!(empty, json!({ "points": [], "colour_test": null }));
    RefineNormalsReport::schema().check_values(&empty).unwrap();
}

/// The ground truth with four pending point edits: points 0 and 4 deleted,
/// point 3 replaced by its own record, and the record of point 4 added.
/// Returns the index each of the last two took.
fn edited_with_pending_points() -> (EditedReconstruction, u32, u32) {
    let mut edited = GroundTruth::get().edited.clone();
    let record = |edited: &EditedReconstruction, i| edited.point(i).unwrap().to_record();
    let (third, fourth) = (record(&edited, 3), record(&edited, 4));
    edited.delete_points(&[0, 4]).unwrap();
    let replacement = edited.replace_point(3, third).unwrap();
    let added = edited.add_point(fourth).unwrap();
    (edited, replacement, added)
}

#[test]
fn refine_all_normals_takes_the_indexes_of_an_edited_input() {
    let truth = GroundTruth::get();
    let (edited, replacement, added) = edited_with_pending_points();
    let asked = [5, replacement, added];
    let views = truth.views();
    let pool = RegionPool::for_kernel_call();
    let run = registry::op("refine_all_normals")
        .unwrap()
        .run(
            &[ObjectValue::new(edited.clone())],
            &json!({
                "normal": { "op": "grid_plane_normal", "params": turning_grid_plane().0 },
                "point_indexes": asked,
            }),
            &OpContext {
                images: &views,
                pool: &pool,
            },
            &Progress::none(),
        )
        .unwrap();
    let output = run.outputs[0].get::<EditedReconstruction>().unwrap();
    assert!(!output.has_edits());

    // The report has one status per point of the output, at its index there.
    let points = run.values["points"].as_array().unwrap();
    assert_eq!(points.len(), output.point_count());
    for (i, point) in points.iter().enumerate() {
        assert_eq!(point["index"], json!(i));
    }
    // The points refined are the ones the input held at the asked indexes:
    // the base's points after its first are moved down, the replacement is in
    // its place and the addition is last.
    let position = |recon: &EditedReconstruction, i: u32| recon.point(i).unwrap().point().position;
    let refined: Vec<u32> = points
        .iter()
        .filter(|p| p["outcome"]["kind"] != "not_asked")
        .map(|p| p["index"].as_u64().unwrap() as u32)
        .collect();
    let refined_at: Vec<_> = refined.iter().map(|&i| position(output, i)).collect();
    let asked_at = [replacement, 5, added].map(|i| position(&edited, i));
    assert_eq!(refined_at, asked_at);
    // A turned point's status is at the row whose normal changed.
    let before = normals(&edited.materialize().0);
    let after = normals(&output.base);
    let changed: Vec<usize> = (0..after.len())
        .filter(|&i| before[i] != after[i])
        .collect();
    let turned: Vec<usize> = (0..points.len())
        .filter(|&i| points[i]["outcome"]["kind"] == "turned")
        .collect();
    assert!(!turned.is_empty());
    assert_eq!(changed, turned);
}

#[test]
fn refine_all_normals_refuses_an_index_that_names_no_point_of_the_input() {
    let truth = GroundTruth::get();
    let (edited, _, added) = edited_with_pending_points();
    let views = truth.views();
    let pool = RegionPool::for_kernel_call();
    let ctx = OpContext {
        images: &views,
        pool: &pool,
    };
    let op = registry::op("refine_all_normals").unwrap();
    // A deleted point, the index a replacement retired, and one past the
    // last index, which materialising would have made another point's or
    // refused; then one past the last of an input with no edits.
    let unedited = truth.edited.clone();
    let past_end = unedited.index_bound();
    for (input, bad) in [
        (&edited, 0),
        (&edited, 3),
        (&edited, added + 1),
        (&unedited, past_end),
    ] {
        let inputs = [ObjectValue::new(input.clone())];
        let params = json!({ "point_indexes": [5, bad] });
        let refusal = OpError::NoSuchPoint {
            path: ParamPath::root().key("point_indexes").index(1),
            port: "reconstruction",
            point: bad,
        };
        assert_eq!(op.check(&inputs, &params), Err(refusal.clone()));
        // The typed op, which a caller can run without a check first.
        let run = <sfmtool_ops::RefineAllNormals as sfmtool_ops::Op>::run(
            sfmtool_ops::ReconstructionPorts {
                reconstruction: Arc::new(input.clone()),
            },
            &RefineAllNormalsOptions::from_value(&params).unwrap(),
            &ctx,
            &Progress::none(),
        );
        assert_eq!(run.map(|_| ()), Err(refusal.clone()));
        assert_eq!(
            refusal.to_string(),
            format!("`point_indexes[1]`: the reconstruction on port `reconstruction` has no point {bad}")
        );
    }
    let live = json!({ "point_indexes": [5, added] });
    assert_eq!(op.check(&[ObjectValue::new(edited)], &live), Ok(()));
}
