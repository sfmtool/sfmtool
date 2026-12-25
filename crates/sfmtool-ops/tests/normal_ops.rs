// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The normal ops and Refine All Normals on a real track: the seoul_bull
//! ground truth and its photographs, which are checked in. Each op through
//! `DynOp` gives what its core step gives called directly; Refine All
//! Normals through its op gives what `refine_normals` gives for each member
//! of the family; wrong objects and bad params are refused by port and by
//! path; and the values a run writes fit the op's values schema.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};

use sfmtool_core::bench::{
    create_track, evaluate, grown_plane_normal, masked_plane_normal, pairwise_flow_normal,
    refine_normals, Bench, CreateTrackOptions, EditableTrack, EvaluateError, EvaluateOptions,
    FitOptions, GrownPlaneNormalOptions, MaskedPlaneNormalOptions, NormalError, NormalEstimate,
    NormalLeftUnchanged, NormalReport, NormalTurned, PairwiseFlowNormalOptions,
    PairwiseFlowOutcome, RefineNormalsOptions, RefineNormalsOutcome, RefineNormalsReport,
    RefineNormalsStep,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use sfmtool_core::features::optical_flow::DisFlowParams;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::{EditedReconstruction, RigidTransform, SfmrReconstruction};
use sfmtool_ops::registry::{self, OPS, TRACK_NORMAL};
use sfmtool_ops::{
    DynOp, GrownPlaneNormal, ObjectType, ObjectValue, ObservedPhotographs, Op, OpContext, OpError,
    OutputValue, PhotographScope, Photographs, PortRole, ReconstructionInput, ReconstructionOutput,
    RefineAllNormals, RefineAllNormalsOptions, Resource, TrackInputs,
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
    /// The second of [`SHORT_TRACKS`], evaluated too.
    short_track: EditableTrack,
    edited: EditedReconstruction,
}

/// Points of the ground truth seen by two, three and two images, whose patches
/// are small in the photographs, so that a step on them is cheap.
const SHORT_TRACKS: [u32; 3] = [99, 100, 167];

/// Such points for the pairwise flow, which costs most of what these tests do:
/// its time follows the pairs of views it reads and the area of their crops.
/// On these it ends in three ways, each far from its bar: turned by a single
/// pair, turned to the plane three pairs agree on, and left as given, its one
/// pair showing too little texture to fix a plane at any radius.
const FLOW_TRACKS: [u32; 3] = [99, 100, 271];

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
        let views = views_of(&recon, &poses, &sources);
        let [track, short_track] =
            [point, SHORT_TRACKS[1]].map(|point| evaluated(&edited, point, &views));
        drop(views);
        Self {
            recon,
            sources,
            poses,
            track,
            short_track,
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

/// Point `point` of `edited`, put on the bench and evaluated.
fn evaluated(
    edited: &EditedReconstruction,
    point: u32,
    views: &[ProjectedImage<'_>],
) -> EditableTrack {
    let (bench, report) =
        create_track(&Bench::new(), edited, point, &CreateTrackOptions::default())
            .expect("the point is live");
    let (track, _) = evaluate(
        bench.track(&report.label).expect("just put on"),
        edited,
        views,
        &RegionPool::for_kernel_call(),
        &EvaluateOptions::default(),
        &Progress::none(),
    )
    .expect("the track reads");
    track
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
            "refine_all_normals",
            "expand_all_track_views",
            "prune_covered_observations",
        ]
    );
    for id in &ids {
        assert_eq!(registry::op(id).map(|op| op.id()), Some(*id));
    }
    assert!(registry::op("guess").is_none());
    let members: Vec<&str> = TRACK_NORMAL.iter().map(|m| m.op.id()).collect();
    assert_eq!(members, ids[..3]);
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
        // The defaults run with no choice made.
        assert_eq!(op.check_params(&json!({})), Ok(()));
    }
    let scopes: Vec<_> = OPS.iter().map(|op| op.reads().photographs).collect();
    let observed = Some(PhotographScope::Observed);
    let all = Some(PhotographScope::All);
    assert_eq!(scopes, [observed, observed, observed, observed, all, None]);
    let normal = registry::op("grown_plane_normal").unwrap();
    let types: Vec<ObjectType> = normal.inputs().iter().map(|p| p.object_type).collect();
    assert_eq!(types, [ObjectType::Track, ObjectType::Reconstruction]);
    assert_eq!(normal.outputs()[0].object_type, ObjectType::Track);
}

/// Runs op `id` through `DynOp` on `track` at `params` and the core step
/// directly, and checks that both give the same track, its patch turned, and
/// the same report, whose estimate is of `kind`. Returns the report.
fn assert_op_is_the_step(
    id: &str,
    track: &EditableTrack,
    params: Value,
    kind: &str,
    direct: impl FnOnce(
        &EditableTrack,
        &EditedReconstruction,
        &[ProjectedImage<'_>],
        &RegionPool,
    ) -> Result<(EditableTrack, NormalReport), NormalError>,
) -> NormalReport {
    let truth = GroundTruth::get();
    let views = truth.views();
    let pool = RegionPool::for_kernel_call();
    let ctx = OpContext::new().with_photographs(Photographs {
        images: &views,
        pool: &pool,
    });
    let op = registry::op(id).unwrap();
    let inputs = [
        ObjectValue::new(track.clone()),
        ObjectValue::new(truth.edited.clone()),
    ];
    let run = op.run(&inputs, &params, &ctx, &Progress::none()).unwrap();
    let given = patch_normal(track);
    let (track, report) = direct(track, &truth.edited, &views, &pool).unwrap();
    assert_eq!(run.outputs.len(), 1);
    let OutputValue::Track(turned) = &run.outputs[0] else {
        panic!("a next track, not {:?}", run.outputs[0]);
    };
    assert_eq!(**turned, track);
    assert_ne!(patch_normal(&track), given);
    // The text: the op's title in the words of a sentence, and the report's.
    let label = run.text.label.with_name("a");
    let title = op.meta().title.to_lowercase();
    assert_eq!(
        label.replace('-', " ").to_lowercase(),
        format!("{title} of a")
    );
    assert!(label.starts_with(title[..1].to_uppercase().as_str()) && label.contains('-'));
    assert_eq!(run.text.outcome, report.to_string());
    assert_eq!(run.values, report.to_value());
    assert_eq!(run.values["estimate"]["kind"], kind);
    NormalReport::schema().check_values(&run.values).unwrap();
    assert_eq!(op.values_schema(), NormalReport::schema());
    report
}

/// The normal of `track`'s patch.
fn patch_normal(track: &EditableTrack) -> [f64; 3] {
    let patch = track.track().unwrap().patch_frame.as_ref().unwrap();
    patch.normal().into()
}

#[test]
fn grown_plane_normal_through_its_op_is_the_step() {
    assert_op_is_the_step(
        "grown_plane_normal",
        &GroundTruth::get().track,
        json!({}),
        "grown_plane",
        |t, e, v, p| {
            let options = GrownPlaneNormalOptions::default();
            grown_plane_normal(t, e, v, p, &options, &Progress::none())
        },
    );
}

#[test]
fn pairwise_flow_normal_through_its_op_is_the_step() {
    let report = assert_op_is_the_step(
        "pairwise_flow_normal",
        &GroundTruth::get().short_track,
        json!({}),
        "pairwise_flow",
        |t, e, v, p| {
            let options = PairwiseFlowNormalOptions::default();
            pairwise_flow_normal(t, e, v, p, &options, &Progress::none())
        },
    );
    // Three rounds of three pairs, which agree on the plane turned to.
    let NormalEstimate::PairwiseFlow(fit) = report.estimate else {
        panic!("a pairwise flow, not {:?}", report.estimate);
    };
    assert_eq!(fit.outcome, PairwiseFlowOutcome::Turned);
    let pairs: Vec<usize> = fit.rounds.iter().map(|r| r.pairs.len()).collect();
    assert_eq!(pairs, [3, 3, 3]);
}

#[test]
fn masked_plane_normal_through_its_op_is_the_step() {
    assert_op_is_the_step(
        "masked_plane_normal",
        &GroundTruth::get().track,
        json!({}),
        "masked_plane",
        |t, e, v, p| {
            let options = MaskedPlaneNormalOptions::default();
            masked_plane_normal(t, e, v, p, &options, &Progress::none())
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
    let e = params_error(op, &truth.track_inputs(), json!({ "resolution": "wide" }));
    assert_eq!(e.path().to_string(), "resolution");
    assert!(matches!(e.kind(), ParamsErrorKind::WrongType { .. }));
    let e = params_error(op, &truth.track_inputs(), json!({ "resolutoin": 9 }));
    assert_eq!(e.path().to_string(), "resolutoin");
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
        json!({ "normal": { "op": "grown_plane_normal", "params": { "rounds": 4 } } }),
    );
    assert_eq!(e.path().to_string(), "normal.params.rounds");
    let e = params_error(refine, &recon, json!({ "point_indexes": [1, -2] }));
    assert_eq!(e.path().to_string(), "point_indexes[1]");
    assert!(refine.check(&recon, &json!({})).is_ok());
}

/// A normal op refuses in its check, and in its run before it reads a
/// photograph, a track that names an image the reconstruction does not hold;
/// a run with no photographs is refused by name; and a cancel is
/// [`OpError::Cancelled`].
#[test]
fn a_normal_op_that_cannot_run_says_why() {
    let truth = GroundTruth::get();
    let views = truth.views();
    let pool = RegionPool::for_kernel_call();
    let photographs = Photographs {
        images: &views,
        pool: &pool,
    };
    let mut lost = truth.track.clone();
    lost.observations[1].image = 99;
    let refused = OpError::Normal(NormalError::Evaluate(EvaluateError::NoView { image: 99 }));
    let run = <GrownPlaneNormal as Op>::run(
        TrackInputs {
            track: Arc::new(lost.clone()),
            reconstruction: Arc::new(truth.edited.clone()),
        },
        &GrownPlaneNormalOptions::default(),
        ObservedPhotographs(photographs),
        &Progress::none(),
    );
    assert_eq!(run.map(|_| ()), Err(refused.clone()));
    let lost = [
        ObjectValue::new(lost),
        ObjectValue::new(truth.edited.clone()),
    ];
    let cancelled = AtomicBool::new(true);
    for member in TRACK_NORMAL {
        assert_eq!(member.op.check(&lost, &json!({})), Err(refused.clone()));
        let run = |ctx: OpContext<'_>, progress| {
            let inputs = truth.track_inputs();
            (member.op.run(&inputs, &json!({}), &ctx, &progress)).map(|_| ())
        };
        assert_eq!(
            run(OpContext::new(), Progress::none()),
            Err(OpError::MissingResource {
                resource: Resource::Photographs
            })
        );
        let ctx = OpContext::new().with_photographs(photographs);
        let progress = Progress::none().cancelled_by(&cancelled);
        assert_eq!(run(ctx, progress), Err(OpError::Cancelled));
    }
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
        ])
    );
}

/// Every alternative a caller can choose says what it is good for: each member
/// of a family, and each variant with settings, wherever it is in a params
/// schema or in the fit's. The derive refuses a variant with none; this also
/// covers a schema written by hand. The first sentence stands for the whole in a narrow place,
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
    walk(&FieldType::Struct(FitOptions::schema()), "fit", &mut seen);
    for expected in [
        "refine_all_normals.normal=pairwise_flow_normal",
        "fit.localize.window=gaussian",
        "fit.localize.sampler=per_view",
    ] {
        assert!(seen.iter().any(|s| s == expected), "{expected} in {seen:?}");
    }
}

/// The texts of `schema` a person reads, each with the path of what it is
/// about: a field's doc, a variant's and an op's, and what each is good for.
fn texts(schema: &sfmtool_params::Schema, at: &str, out: &mut Vec<(String, &'static str)>) {
    fn of_type(field_type: &FieldType, at: &str, out: &mut Vec<(String, &'static str)>) {
        match field_type {
            FieldType::Struct(schema) => texts(schema, at, out),
            FieldType::Optional(item) | FieldType::List(item) => of_type(item, at, out),
            FieldType::Enum { variants } => {
                for v in variants {
                    out.push((format!("{at}={}", v.name), v.doc));
                }
            }
            FieldType::TaggedVariant { variants } => {
                for v in variants {
                    let at = format!("{at}={}", v.name);
                    out.push((at.clone(), v.doc));
                    out.push((at.clone(), v.good_for));
                    texts(&v.fields, &at, out);
                }
            }
            FieldType::OpChoice(choice) => {
                for m in &choice.members {
                    let at = format!("{at}={}", m.id);
                    out.push((at.clone(), m.doc));
                    out.push((at.clone(), m.good_for));
                    texts(&m.params, &at, out);
                }
            }
            _ => {}
        }
    }
    for field in &schema.fields {
        let at = format!("{at}.{}", field.name);
        out.push((at.clone(), field.doc));
        of_type(&field.field_type, &at, out);
    }
}

/// The settings' texts are a form's tooltips and a command's help, so none
/// holds what only a Rust reader understands: a path (`::`), a rustdoc link,
/// or an `Option`'s `None` and `Some`, which a value's text never shows.
#[test]
fn no_settings_text_holds_rust_syntax() {
    let mut all = Vec::new();
    for op in registry::OPS {
        all.push((op.id().to_owned(), op.meta().doc));
        all.push((op.id().to_owned(), op.meta().good_for));
        texts(&op.params_schema(), op.id(), &mut all);
    }
    texts(&FitOptions::schema(), "fit", &mut all);
    texts(&DisFlowParams::schema(), "flow", &mut all);
    // A text of each kind of nesting is among them.
    for deep in [
        "refine_all_normals.normal=masked_plane_normal.start=given",
        "fit.localize.window=gaussian_disk.sigma",
    ] {
        assert!(all.iter().any(|(at, text)| at == deep && !text.is_empty()));
    }
    let bad: Vec<String> = all
        .iter()
        .filter(|(_, text)| {
            ["::", "[`", "](", "][", "None", "Some("]
                .iter()
                .any(|syntax| text.contains(syntax))
        })
        .map(|(at, text)| format!("{at}: {text}"))
        .collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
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
    let ctx = OpContext::new().with_photographs(Photographs {
        images: &views,
        pool: &pool,
    });
    let params = json!({ "normal": normal, "point_indexes": points });
    let typed = RefineAllNormalsOptions::from_value(&params).unwrap();
    let (output, report) = <RefineAllNormals as Op>::run(
        ReconstructionInput {
            reconstruction: Arc::new(truth.edited.clone()),
        },
        &typed,
        ObservedPhotographs(Photographs {
            images: &views,
            pool: &pool,
        }),
        &Progress::none(),
    )
    .unwrap();
    let ReconstructionOutput::Next { reconstruction, .. } = output else {
        panic!("a refinement that turned a normal writes a next version");
    };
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
    (reconstruction, report, dynamic.values)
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
    assert_eq!(report.read, 3);
}

/// Refine All Normals through the op on the three `points`, for each member
/// that the existing `RefineNormalsStep` names, is `refine_normals` with that
/// step, the member's params `params`. The values hold a row for each point of
/// the reconstruction, and a turned one says that a step of `kind` turned it.
/// Returns what the refinement did to each of `points`.
fn assert_refine_matches_step(
    id: &str,
    params: Value,
    kind: &str,
    step: RefineNormalsStep,
    points: Vec<u32>,
) -> Vec<RefineNormalsOutcome> {
    let truth = GroundTruth::get();
    let (by_op, report, values) = refine_through_op(json!({ "op": id, "params": params }), &points);
    let direct = refine_normals(
        &truth.recon,
        &truth.views(),
        &RegionPool::for_kernel_call(),
        &RefineNormalsOptions {
            step,
            point_indexes: Some(points.clone()),
        },
        &Progress::none(),
    )
    .unwrap();
    assert_refined_alike(&by_op, &report, direct);
    let rows = values["points"].as_array().unwrap();
    assert_eq!(rows.len(), truth.recon.point_count());
    let turned = (rows.iter())
        .find(|p| p["outcome"]["kind"] == "turned")
        .unwrap_or_else(|| panic!("{id} turned no point"));
    assert_eq!(turned["outcome"]["by"]["kind"], kind);
    assert_ne!(normals(&by_op.base), normals(&truth.recon));
    let measured_colour = report.colour_test.is_some();
    assert_eq!(values["colour_test"].is_null(), !measured_colour);
    (points.iter())
        .map(|&p| report.points.get(p).unwrap().outcome.clone())
        .collect()
}

#[test]
fn refine_all_normals_by_grown_plane_is_refine_normals() {
    assert_refine_matches_step(
        "grown_plane_normal",
        json!({}),
        "grown_plane",
        RefineNormalsStep::GrownPlane(GrownPlaneNormalOptions::default()),
        GroundTruth::get().some_points(3),
    );
}

#[test]
fn refine_all_normals_by_pairwise_flow_is_refine_normals() {
    let outcomes = assert_refine_matches_step(
        "pairwise_flow_normal",
        json!({}),
        "pairwise_flow",
        RefineNormalsStep::PairwiseFlow(PairwiseFlowNormalOptions::default()),
        FLOW_TRACKS.to_vec(),
    );
    let by_single_pair = |outcome: &RefineNormalsOutcome| match outcome {
        RefineNormalsOutcome::Turned {
            by: NormalTurned::PairwiseFlow { single_pair, .. },
            ..
        } => Some(*single_pair),
        _ => None,
    };
    assert_eq!(by_single_pair(&outcomes[0]), Some(true));
    assert_eq!(by_single_pair(&outcomes[1]), Some(false));
    assert_eq!(
        outcomes[2],
        RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::Undetermined)
    );
}

#[test]
fn refine_all_normals_by_masked_plane_is_refine_normals() {
    let outcomes = assert_refine_matches_step(
        "masked_plane_normal",
        json!({}),
        "masked_plane",
        RefineNormalsStep::MaskedPlane(Default::default()),
        SHORT_TRACKS.to_vec(),
    );
    // Both stages turned each point: the grown plane, then the masked fit.
    for outcome in outcomes {
        let RefineNormalsOutcome::Turned {
            by:
                NormalTurned::MaskedPlane {
                    grown_plane_turned,
                    masked_rounds,
                    ..
                },
            ..
        } = outcome
        else {
            panic!("a masked plane's turn, not {outcome:?}");
        };
        assert!(grown_plane_turned && masked_rounds > 0);
    }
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
    // An empty report writes every field: no point, every count 0 and the
    // figures of the turned points and `colour_test` null.
    let empty = RefineNormalsReport::default().to_value();
    let written = empty.as_object().unwrap();
    assert_eq!(written.len(), RefineNormalsReport::schema().fields.len());
    for (name, value) in written {
        let expected = match name.as_str() {
            "points" => json!([]),
            "median_turn_deg" | "mean_agreement" | "colour_test" => Value::Null,
            _ => json!(0),
        };
        assert_eq!(*value, expected, "{name}");
    }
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
                "normal": { "op": "grown_plane_normal" },
                "point_indexes": asked,
            }),
            &OpContext::new().with_photographs(Photographs {
                images: &views,
                pool: &pool,
            }),
            &Progress::none(),
        )
        .unwrap();
    let [OutputValue::Reconstruction(ReconstructionOutput::Next {
        reconstruction: output,
        map,
    })] = &run.outputs[..]
    else {
        panic!("one next reconstruction, not {:?}", run.outputs);
    };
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
    // The map leads from the asked indexes to the rows that were refined, and
    // from a deleted point nowhere.
    let mapped = [replacement, 5, added].map(|i| map.forward(i).expect("a live point"));
    assert_eq!(refined, mapped);
    assert_eq!(map.forward(0), None);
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

/// A run that turns no normal and writes no point leaves its input as it was
/// given, pending edits and all, and its report goes by the input's own
/// indexes: here the points asked for are ones at infinity, which it skips,
/// one of them behind a pending replacement.
#[test]
fn a_refinement_that_writes_no_point_leaves_its_input_unchanged() {
    let truth = GroundTruth::get();
    let far: Vec<u32> = (5..truth.recon.point_count() as u32)
        .filter(|&i| truth.recon.point_set.points[i as usize].is_at_infinity())
        .collect();
    let (mut edited, _, _) = edited_with_pending_points();
    let record = edited.point(far[0]).unwrap().to_record();
    let replacement = edited.replace_point(far[0], record).unwrap();
    let asked = [far[1], replacement];
    let views = truth.views();
    let pool = RegionPool::for_kernel_call();
    let run = registry::op("refine_all_normals")
        .unwrap()
        .run(
            &[ObjectValue::new(edited.clone())],
            &json!({ "normal": { "op": "grown_plane_normal" }, "point_indexes": asked }),
            &OpContext::new().with_photographs(Photographs {
                images: &views,
                pool: &pool,
            }),
            &Progress::none(),
        )
        .unwrap();
    let [OutputValue::Reconstruction(output @ ReconstructionOutput::Unchanged)] = &run.outputs[..]
    else {
        panic!("an unchanged reconstruction, not {:?}", run.outputs);
    };
    RefineNormalsReport::schema()
        .check_values(&run.values)
        .unwrap();
    // One entry per live point of the input, at its index there, also for
    // the points the run was not asked about.
    let points = run.values["points"].as_array().unwrap();
    let index = |p: &Value| p["index"].as_u64().unwrap() as u32;
    let indexes: Vec<u32> = points.iter().map(index).collect();
    assert_eq!(indexes, edited.live_indexes().collect::<Vec<_>>());
    assert!(indexes.iter().all(|&i| output.map().forward(i) == Some(i)));
    // Each status is with its own point: the two asked for and no other were
    // read as points at infinity.
    let skipped: Vec<u32> = (points.iter())
        .filter(|p| p["outcome"]["kind"] == "at_infinity")
        .map(index)
        .collect();
    assert_eq!(skipped, asked);
    assert_eq!(
        run.values["not_asked"],
        json!(edited.point_count() - asked.len())
    );
    assert_eq!(
        run.text.outcome,
        "0 of 0 finite points turned, 2 points at infinity skipped"
    );
}

/// A report says that a point was written where one turned away from its
/// stored record or lost its measured surface, and not where each that turned
/// came back to what it stored.
#[test]
fn a_refinement_changed_something_where_it_wrote_a_point() {
    let report = |turned, unchanged, discarded_surfaces| RefineNormalsReport {
        turned,
        unchanged,
        discarded_surfaces,
        ..Default::default()
    };
    assert!(report(2, 1, 0).changed());
    assert!(report(0, 0, 1).changed());
    assert!(!report(2, 2, 0).changed());
    assert!(!report(0, 0, 0).changed());
}

#[test]
fn refine_all_normals_refuses_an_index_that_names_no_point_of_the_input() {
    let truth = GroundTruth::get();
    let (edited, _, added) = edited_with_pending_points();
    let views = truth.views();
    let pool = RegionPool::for_kernel_call();
    let photographs = ObservedPhotographs(Photographs {
        images: &views,
        pool: &pool,
    });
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
        let run = <RefineAllNormals as Op>::run(
            ReconstructionInput {
                reconstruction: Arc::new(input.clone()),
            },
            &RefineAllNormalsOptions::from_value(&params).unwrap(),
            photographs,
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
