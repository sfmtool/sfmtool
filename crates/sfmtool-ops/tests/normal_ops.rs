// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The normal ops and Refine All Normals on a real track: the seoul_bull
//! ground truth and its photographs, which are checked in. Each op through
//! `DynOp` gives what its core step gives called directly; Refine All
//! Normals through its op gives what `refine_normals` gives for each member
//! of the family; wrong objects and bad params are refused by port and by
//! path; and the values a run writes fit the op's values schema.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use sfmtool_core::bench::{
    create_track, evaluate, grown_plane_normal, masked_plane_normal, refine_normals, Bench,
    CreateTrackOptions, EditableTrack, EvaluateError, EvaluateOptions, FitOptions,
    GrownPlaneNormalOptions, MaskedPlaneNormalOptions, NormalError, NormalReport, NormalTurned,
    RefineNormalsOptions, RefineNormalsOutcome, RefineNormalsReport, RefineNormalsStep, Verdict,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use sfmtool_core::features::optical_flow::DisFlowParams;
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheError, WorkspaceCacheOptions};
use sfmtool_core::{EditedReconstruction, RigidTransform, SfmrReconstruction};
use sfmtool_ops::registry::{self, OPS, TRACK_NORMAL};
use sfmtool_ops::{
    replaced_reconstruction, DynOp, GrownPlaneNormal, ObjectType, ObjectValue, Op, OpContext,
    OpError, OutputValue, PhotographScope, PortRole, ReconstructionInput, RefineAllNormals,
    RefineAllNormalsOptions, Replaced, TrackInputs, TrackNormalMember,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{FieldType, ParamPath, Params, ParamsErrorKind, Values};
use sfmtool_progress::{Event, Progress};

/// The seoul_bull ground truth, its photographs and poses, and the first
/// point with at least eight observations on the bench, evaluated, and its last
/// observation then `out`, whose photograph a normal step reads too.
struct GroundTruth {
    recon: Arc<SfmrReconstruction>,
    sources: Vec<Arc<TiledPhotograph>>,
    /// The cache of a run's context, given the same photographs.
    cache: WorkspaceCache,
    poses: Vec<RigidTransform>,
    track: EditableTrack,
    edited: EditedReconstruction,
}

/// Points of the ground truth seen by two, three and two images, whose patches
/// are small in the photographs, so that a step on them is cheap.
const SHORT_TRACKS: [u32; 3] = [99, 100, 167];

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
        let mut track = evaluated(&edited, point, &views);
        drop(views);
        let last = track.observations.last_mut().expect("eight observations");
        last.verdict = Verdict::Out;
        let given = sources.iter().map(|s| TiledPhotograph::clone(s)).collect();
        let cache = WorkspaceCache::with_photographs(&recon.workspace_dir, given);
        Self {
            recon,
            sources,
            cache,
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

    /// The images the track observes, ascending: those a normal step reads.
    fn track_images(&self) -> Vec<usize> {
        let mut images: Vec<usize> = (self.track.observations.iter())
            .map(|observation| observation.image as usize)
            .collect();
        images.sort_unstable();
        images.dedup();
        images
    }

    /// The track, and the reconstruction moved to a workspace in `dir` that
    /// holds the photographs of `images` and no other file; with a cache of that
    /// workspace, which has read nothing.
    fn in_workspace(&self, dir: &Path, images: &[usize]) -> (TrackInputs, WorkspaceCache) {
        let mut recon = SfmrReconstruction::clone(&self.recon);
        for &image in images {
            let name = &recon.image_set.images[image].name;
            let to = dir.join(name);
            std::fs::create_dir_all(to.parent().expect("under `dir`")).unwrap();
            std::fs::copy(recon.workspace_dir.join(name), to).unwrap();
        }
        recon.workspace_dir = dir.to_path_buf();
        let photographs = PhotographCache::new(PhotographCacheOptions::default());
        let options = WorkspaceCacheOptions::default();
        let cache = WorkspaceCache::new(dir, Arc::new(photographs), options);
        let inputs = TrackInputs {
            track: Arc::new(self.track.clone()),
            reconstruction: Arc::new(EditedReconstruction::new(Arc::new(recon))),
        };
        (inputs, cache)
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
            "masked_plane_normal",
            "refine_all_normals",
            "expand_all_track_views",
            "prune_covered_observations",
            "resect_image",
            "convert_to_patch_surfaces",
            "drop_patch_surfaces",
            "drop_colour_model",
            "fill_surface_gaps",
            "build_patch_cover",
            "calibrate_colour_model",
            "calibrate_uncalibrated_images",
        ]
    );
    for id in &ids {
        assert_eq!(registry::op(id).map(|op| op.id()), Some(*id));
    }
    assert!(registry::op("guess").is_none());
    let members: Vec<&str> = TRACK_NORMAL.iter().map(|m| m.op.id()).collect();
    assert_eq!(members, ids[..2]);
    for op in OPS {
        op.params_schema().check_defaults().unwrap();
        op.params_schema().check_conditions().unwrap();
        assert!(!op.meta().title.is_empty() && op.meta().doc.ends_with('.'));
        // The task name is the title in sentence case.
        let title = op.meta().title;
        assert_eq!(
            op.meta().task_name,
            format!("{}{}", &title[..1], title[1..].to_lowercase())
        );
        let mut replaced = Vec::new();
        for port in op.outputs() {
            let at = format!("{}'s output {}", op.id(), port.name);
            let of_its_name = op.inputs().iter().find(|p| p.name == port.name);
            match port.role {
                Some(PortRole::Replaces(input)) => {
                    let input = op.inputs().iter().find(|p| p.name == input);
                    let input = input.unwrap_or_else(|| panic!("{at} replaces no input"));
                    assert_eq!(port.object_type, input.object_type, "{at}");
                    // An output has an input's name only where it replaces it.
                    assert!(of_its_name.is_none_or(|p| p == input), "{at}");
                    replaced.push(input.name);
                }
                Some(PortRole::New) => assert_eq!(of_its_name, None, "{at}"),
                None => panic!("{at} has no role"),
            }
        }
        // At most one output replaces an input.
        let outputs = replaced.len();
        replaced.sort_unstable();
        replaced.dedup();
        assert_eq!(replaced.len(), outputs, "{}", op.id());
        assert!(op.inputs().iter().all(|port| port.role.is_none()));
        // The defaults run with no choice made.
        assert_eq!(op.check_params(&json!({})), Ok(()));
    }
    let normal = registry::op("grown_plane_normal").unwrap();
    let types: Vec<ObjectType> = normal.inputs().iter().map(|p| p.object_type).collect();
    assert_eq!(types, [ObjectType::Track, ObjectType::Reconstruction]);
    assert_eq!(normal.outputs()[0].object_type, ObjectType::Track);
}

/// The objects of `inputs`, one per port.
fn objects(inputs: &TrackInputs) -> [ObjectValue; 2] {
    [
        ObjectValue::from_arc(Arc::clone(&inputs.track)),
        ObjectValue::from_arc(Arc::clone(&inputs.reconstruction)),
    ]
}

/// The phases a run opened and the notes they closed with.
#[derive(Default)]
struct Phases {
    entered: Vec<String>,
    notes: Vec<(String, String)>,
}

/// Runs `run` with a `Progress` and gives its answer with the phases it
/// reported.
fn recorded<R>(run: impl FnOnce(&Progress<'_>) -> R) -> (R, Phases) {
    let phases = Mutex::new(Phases::default());
    let sink = |event: Event<'_>| {
        let mut phases = phases.lock().unwrap();
        match event {
            Event::Enter { phase, .. } => phases.entered.push(phase.to_owned()),
            Event::Leave {
                phase,
                note: Some(note),
                ..
            } => phases.notes.push((phase.to_owned(), note.to_owned())),
            _ => {}
        }
    };
    let answer = run(&Progress::to(&sink));
    (answer, phases.into_inner().unwrap())
}

/// Op `id` at its defaults gives, bit for bit, what its core step `direct` gives
/// on photographs decoded beforehand: the same track, its patch turned, and the
/// same report, whose estimate is of `kind`.
///
/// The op loads for itself, and does so twice here: from the files of a workspace
/// that holds the photographs of the track's images alone, through `DynOp`, each
/// decoded once; and from photographs the cache was given, through the family's
/// typed run.
fn assert_op_is_the_step(
    id: &str,
    kind: &str,
    direct: impl FnOnce(
        &EditableTrack,
        &EditedReconstruction,
        &[ProjectedImage<'_>],
        &RegionPool,
    ) -> Result<(EditableTrack, NormalReport), NormalError>,
) {
    let truth = GroundTruth::get();
    let member: &TrackNormalMember = registry::track_normal_member(id).unwrap();
    let op = member.op;
    let images = truth.track_images();
    assert!(images.len() < truth.recon.image_count());
    let dir = tempfile::TempDir::new().unwrap();
    let (inputs, cache) = truth.in_workspace(dir.path(), &images);
    let (run, phases) = recorded(|progress| {
        let ctx = OpContext::new(&cache);
        op.run(&objects(&inputs), &json!({}), &ctx, progress)
            .unwrap()
    });
    let read = cache.stats().photographs;
    assert_eq!(read.decodes, images.len() as u64);
    assert_eq!(read.photographs_decoded, images.len() as u64);
    // The load is the run's first phase, and its region reads the last.
    assert_eq!(phases.entered.first().unwrap(), "decode images");
    assert_eq!(phases.entered.last().unwrap(), "read regions");
    let (_, note) = &phases.notes[0];
    let found = format!(
        "{} read from disk, 0 reused from the cache, cache ",
        images.len()
    );
    assert!(note.starts_with(&found), "{note}");

    let given = patch_normal(&truth.track);
    let (track, report) = direct(
        &truth.track,
        &truth.edited,
        &truth.views(),
        &RegionPool::for_kernel_call(),
    )
    .unwrap();
    let inputs = TrackInputs {
        track: Arc::new(truth.track.clone()),
        reconstruction: Arc::new(truth.edited.clone()),
    };
    let ctx = OpContext::new(&truth.cache);
    let (typed, typed_report) = (member.run(&json!({}), inputs, &ctx, &Progress::none())).unwrap();
    let Replaced::Next { object, .. } = &typed.track else {
        panic!("a next track, not {:?}", typed.track);
    };
    assert_eq!(**object, track);
    // By their text, which gives every digit, since a view with no reading holds
    // a NaN.
    assert_eq!(format!("{typed_report:?}"), format!("{report:?}"));
    assert_eq!(run.outputs.len(), 1);
    let OutputValue::Next { object, maps, .. } = &run.outputs[0] else {
        panic!("a next track, not {:?}", run.outputs[0]);
    };
    assert_eq!(object.get::<EditableTrack>(), Some(&track));
    assert_eq!(maps.points(), None);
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
}

/// The normal of `track`'s patch.
fn patch_normal(track: &EditableTrack) -> [f64; 3] {
    let patch = track.track().unwrap().patch_frame.as_ref().unwrap();
    patch.normal().into()
}

#[test]
fn grown_plane_normal_through_its_op_is_the_step() {
    assert_op_is_the_step("grown_plane_normal", "grown_plane", |t, e, v, p| {
        let options = GrownPlaneNormalOptions::default();
        grown_plane_normal(t, e, v, p, &options, &Progress::none())
    });
}

#[test]
fn masked_plane_normal_through_its_op_is_the_step() {
    assert_op_is_the_step("masked_plane_normal", "masked_plane", |t, e, v, p| {
        let options = MaskedPlaneNormalOptions::default();
        masked_plane_normal(t, e, v, p, &options, &Progress::none())
    });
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
    for id in ["guess", "pairwise_flow_normal"] {
        let e = params_error(refine, &recon, json!({ "normal": { "op": id } }));
        assert_eq!(e.path().to_string(), "normal.op");
        assert!(matches!(e.kind(), ParamsErrorKind::UnknownOp { .. }), "{e}");
    }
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

/// The error of the workspace's cache that ends a run of `op` at its defaults on
/// `inputs` with `cache`: no refusal of the request, and raised by the load,
/// before the run enters another phase.
fn cache_failure(
    op: &dyn DynOp,
    inputs: &[ObjectValue],
    cache: &WorkspaceCache,
) -> WorkspaceCacheError {
    let (run, phases) = recorded(|progress| {
        op.run(inputs, &json!({}), &OpContext::new(cache), progress)
            .map(|_| ())
    });
    assert_eq!(phases.entered, ["decode images"]);
    let error = run.unwrap_err();
    assert!(!error.is_refusal(), "{error}");
    match error {
        OpError::WorkspaceCache(error) => error,
        other => panic!("an error of the cache, not {other:?}"),
    }
}

/// A run of `op` at its defaults is [`OpError::Cancelled`] where it is cancelled
/// before it starts and where it is cancelled as its load ends, which enters no
/// other phase.
fn assert_cancels_around_its_load(op: &dyn DynOp, inputs: &[ObjectValue], cache: &WorkspaceCache) {
    let cancelled = AtomicBool::new(true);
    let run = |progress: &Progress<'_>| {
        op.run(inputs, &json!({}), &OpContext::new(cache), progress)
            .map(|_| ())
    };
    let before = run(&Progress::none().cancelled_by(&cancelled));
    assert_eq!(before, Err(OpError::Cancelled));
    cancelled.store(false, Ordering::Relaxed);
    let entered = Mutex::new(Vec::new());
    let cancel = |event: Event<'_>| match event {
        Event::Enter { phase, .. } => entered.lock().unwrap().push(phase.to_owned()),
        Event::Leave { .. } => cancelled.store(true, Ordering::Relaxed),
        _ => {}
    };
    let during = run(&Progress::to(&cancel).cancelled_by(&cancelled));
    assert_eq!(during, Err(OpError::Cancelled));
    assert_eq!(entered.into_inner().unwrap(), ["decode images"]);
}

/// A normal op refuses in its check, and in its run before it asks for a
/// photograph, a track that names an image the reconstruction does not hold.
/// What the cache cannot answer fails the run, is no refusal of the request and
/// comes before the step starts: a photograph that is not there, named, with
/// nothing decoded; supplied photographs that are not one per image; and a cache
/// of another workspace. A cancel, before the run or while it loads, is
/// [`OpError::Cancelled`].
#[test]
fn a_normal_op_that_cannot_run_says_why() {
    let truth = GroundTruth::get();
    // A workspace without the photograph of the last image the track observes.
    let mut there = truth.track_images();
    let gone = there.pop().unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let (inputs, cache) = truth.in_workspace(dir.path(), &there);
    let mut lost = truth.track.clone();
    lost.observations[1].image = 99;
    let refused = OpError::Normal(NormalError::Evaluate(EvaluateError::NoView { image: 99 }));
    let run = <GrownPlaneNormal as Op>::run(
        TrackInputs {
            track: Arc::new(lost.clone()),
            reconstruction: Arc::clone(&inputs.reconstruction),
        },
        &GrownPlaneNormalOptions::default(),
        &OpContext::new(&cache),
        &Progress::none(),
    );
    assert_eq!(run.map(|_| ()), Err(refused.clone()));
    let lost = [
        ObjectValue::new(lost),
        ObjectValue::new(truth.edited.clone()),
    ];
    let image_count = truth.recon.image_count();
    let too_few = WorkspaceCache::with_photographs(dir.path(), Vec::new());
    for member in TRACK_NORMAL {
        assert_eq!(member.op.check(&lost, &json!({})), Err(refused.clone()));
        let failed = |cache: &WorkspaceCache| cache_failure(member.op, &objects(&inputs), cache);
        let missing = failed(&cache);
        let WorkspaceCacheError::Photograph { image, .. } = &missing else {
            panic!("a photograph that is not there, not {missing:?}");
        };
        assert_eq!(*image, truth.recon.image_set.images[gone].name);
        assert_eq!(cache.stats().photographs.misses, 0);
        assert_eq!(
            failed(&too_few),
            WorkspaceCacheError::SuppliedPhotographs {
                photographs: 0,
                images: image_count
            }
        );
        let elsewhere = failed(&truth.cache);
        assert!(
            matches!(elsewhere, WorkspaceCacheError::OtherWorkspace { .. }),
            "{elsewhere:?}"
        );

        assert_cancels_around_its_load(member.op, &truth.track_inputs(), &truth.cache);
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
        json!(["grown_plane_normal", "masked_plane_normal",])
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
        "refine_all_normals.normal=grown_plane_normal",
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
///
/// The op loads for itself, and does so twice here: from the files of a
/// workspace, through the typed op, each photograph decoded once whichever
/// points are asked for; and from photographs the cache was given, through
/// `DynOp`. Both runs give the same.
fn refine_through_op(
    normal: Value,
    points: &[u32],
) -> (Arc<EditedReconstruction>, RefineNormalsReport, Value) {
    let truth = GroundTruth::get();
    let params = json!({ "normal": normal, "point_indexes": points });
    let typed = RefineAllNormalsOptions::from_value(&params).unwrap();
    let images: Vec<usize> = (0..truth.recon.image_count()).collect();
    assert_eq!(PhotographScope::Observed.images(&truth.edited), images);
    let dir = tempfile::TempDir::new().unwrap();
    let (inputs, cache) = truth.in_workspace(dir.path(), &images);
    let ((output, report), phases) = recorded(|progress| {
        let reconstruction = inputs.reconstruction;
        let input = ReconstructionInput { reconstruction };
        <RefineAllNormals as Op>::run(input, &typed, &OpContext::new(&cache), progress).unwrap()
    });
    let Replaced::Next {
        object: reconstruction,
        ..
    } = output
    else {
        panic!("a refinement that turned a normal writes a next version");
    };
    let read = cache.stats().photographs;
    assert_eq!(read.decodes, images.len() as u64);
    assert_eq!(read.photographs_decoded, images.len() as u64);
    assert_eq!(
        phases.entered,
        [
            "decode images",
            "refine normals",
            "write back",
            "read regions"
        ]
    );
    let note = |phase: &str| {
        let mut notes = phases.notes.iter();
        let found = notes.find(|(noted, _)| noted == phase);
        found
            .unwrap_or_else(|| panic!("{phase} has a note"))
            .1
            .as_str()
    };
    let found = format!(
        "{} read from disk, 0 reused from the cache, cache ",
        images.len()
    );
    assert!(note("decode images").starts_with(&found), "{found}");
    // The pool the note is about is the one the kernel read through.
    let none_read = RegionPool::for_kernel_call().stats().to_string();
    assert_ne!(note("read regions"), none_read);

    let dynamic = registry::op("refine_all_normals")
        .unwrap()
        .run(
            &[ObjectValue::new(truth.edited.clone())],
            &params,
            &OpContext::new(&truth.cache),
            &Progress::none(),
        )
        .unwrap();
    assert_eq!(dynamic.values, report.to_value());
    let output = replaced_reconstruction(
        registry::op("refine_all_normals").unwrap(),
        dynamic.outputs.clone(),
    )
    .unwrap();
    let Replaced::Next { object: given, .. } = output else {
        panic!("a next reconstruction, not {output:?}");
    };
    assert_eq!(content(&given.base), content(&reconstruction.base));
    RefineNormalsReport::schema()
        .check_values(&dynamic.values)
        .unwrap();
    (reconstruction, report, dynamic.values)
}

/// The hash of all that a file of `recon` would hold of the reconstruction: its
/// cameras, images, points, observations and patches.
fn content(recon: &SfmrReconstruction) -> String {
    recon.content_xxh128().expect("it hashes").content_xxh128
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
    assert_eq!(content(&by_op.base), content(&direct));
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

/// The ground truth with every point deleted but the first of [`SHORT_TRACKS`],
/// the deletions pending, moved to a workspace in `dir` that holds the
/// photographs of `images`; with a cache of that workspace.
fn one_point_left(dir: &Path, images: &[usize]) -> (EditedReconstruction, WorkspaceCache) {
    let (inputs, cache) = GroundTruth::get().in_workspace(dir, images);
    let mut edited = EditedReconstruction::clone(&inputs.reconstruction);
    let kept = SHORT_TRACKS[0];
    let deleted: Vec<u32> = edited.live_indexes().filter(|&i| i != kept).collect();
    edited.delete_points(&deleted).unwrap();
    (edited, cache)
}

/// The images point `point` of the ground truth is observed in.
fn images_of(point: u32) -> Vec<usize> {
    let edited = &GroundTruth::get().edited;
    let point = edited.point(point).unwrap();
    let images = point.observations().iter();
    images.map(|o| o.image_index as usize).collect()
}

/// A run loads the photographs of the images that a point left in the input
/// observes and no other file, after which it merges the pending edits; and it
/// gives what `refine_normals` gives on the merged reconstruction with every
/// photograph decoded beforehand.
#[test]
fn refine_all_normals_loads_only_what_the_live_points_observe() {
    let truth = GroundTruth::get();
    let images = images_of(SHORT_TRACKS[0]);
    let dir = tempfile::TempDir::new().unwrap();
    let (edited, cache) = one_point_left(dir.path(), &images);
    let params = json!({ "normal": { "op": "grown_plane_normal" } });
    let (run, phases) = recorded(|progress| {
        let op = registry::op("refine_all_normals").unwrap();
        let inputs = [ObjectValue::new(edited.clone())];
        op.run(&inputs, &params, &OpContext::new(&cache), progress)
            .unwrap()
    });
    assert_eq!(cache.stats().photographs.decodes, images.len() as u64);
    assert_eq!(phases.entered[..2], ["decode images", "materialise"]);

    let (merged, _) = edited.materialize();
    let (direct, report) = refine_normals(
        &merged,
        &truth.views(),
        &RegionPool::for_kernel_call(),
        &RefineNormalsOptions {
            step: RefineNormalsStep::GrownPlane(GrownPlaneNormalOptions::default()),
            point_indexes: None,
        },
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(run.values, report.to_value());
    let output = replaced_reconstruction(
        registry::op("refine_all_normals").unwrap(),
        run.outputs.clone(),
    )
    .unwrap();
    let Replaced::Next {
        object: reconstruction,
        ..
    } = output
    else {
        panic!("a next reconstruction, not {output:?}");
    };
    assert_eq!(content(&reconstruction.base), content(&direct));
}

/// What the cache cannot answer fails the run before it merges the pending edits
/// or refines a point, and is no refusal of the request; and a cancel before the
/// run or as its load ends is [`OpError::Cancelled`].
#[test]
fn refine_all_normals_that_cannot_load_says_why() {
    let truth = GroundTruth::get();
    let op = registry::op("refine_all_normals").unwrap();
    let mut there = images_of(SHORT_TRACKS[0]);
    let gone = there.pop().unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let (edited, cache) = one_point_left(dir.path(), &there);
    let inputs = [ObjectValue::new(edited)];

    let missing = cache_failure(op, &inputs, &cache);
    let WorkspaceCacheError::Photograph { image, .. } = &missing else {
        panic!("a photograph that is not there, not {missing:?}");
    };
    assert_eq!(*image, truth.recon.image_set.images[gone].name);
    assert_eq!(cache.stats().photographs.misses, 0);
    let too_few = WorkspaceCache::with_photographs(dir.path(), Vec::new());
    assert_eq!(
        cache_failure(op, &inputs, &too_few),
        WorkspaceCacheError::SuppliedPhotographs {
            photographs: 0,
            images: truth.recon.image_count(),
        }
    );
    let elsewhere = cache_failure(op, &inputs, &truth.cache);
    assert!(
        matches!(elsewhere, WorkspaceCacheError::OtherWorkspace { .. }),
        "{elsewhere:?}"
    );

    let (edited, _, _) = edited_with_pending_points();
    assert_cancels_around_its_load(op, &[ObjectValue::new(edited)], &truth.cache);
}

#[test]
fn refine_all_normals_takes_the_indexes_of_an_edited_input() {
    let truth = GroundTruth::get();
    let (edited, replacement, added) = edited_with_pending_points();
    let asked = [5, replacement, added];
    let run = registry::op("refine_all_normals")
        .unwrap()
        .run(
            &[ObjectValue::new(edited.clone())],
            &json!({
                "normal": { "op": "grown_plane_normal" },
                "point_indexes": asked,
            }),
            &OpContext::new(&truth.cache),
            &Progress::none(),
        )
        .unwrap();
    let output = replaced_reconstruction(
        registry::op("refine_all_normals").unwrap(),
        run.outputs.clone(),
    )
    .unwrap();
    let Replaced::Next {
        object: output,
        maps,
        ..
    } = output
    else {
        panic!("a next reconstruction, not {output:?}");
    };
    let map = maps.points;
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
    let refined_at: Vec<_> = refined.iter().map(|&i| position(&output, i)).collect();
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

/// A run that turns no normal and writes no point gives its input with the
/// pending edits merged, and its report goes by the indexes there: here the points
/// asked for are ones at infinity, which it skips, one of them behind a pending
/// replacement.
#[test]
fn a_refinement_that_writes_no_point_gives_its_input_merged() {
    let truth = GroundTruth::get();
    let far: Vec<u32> = (5..truth.recon.point_count() as u32)
        .filter(|&i| truth.recon.point_set.points[i as usize].is_at_infinity())
        .collect();
    let (mut edited, _, _) = edited_with_pending_points();
    let record = edited.point(far[0]).unwrap().to_record();
    let replacement = edited.replace_point(far[0], record).unwrap();
    let asked = [far[1], replacement];
    let run = registry::op("refine_all_normals")
        .unwrap()
        .run(
            &[ObjectValue::new(edited.clone())],
            &json!({ "normal": { "op": "grown_plane_normal" }, "point_indexes": asked }),
            &OpContext::new(&truth.cache),
            &Progress::none(),
        )
        .unwrap();
    let output = replaced_reconstruction(
        registry::op("refine_all_normals").unwrap(),
        run.outputs.clone(),
    )
    .unwrap();
    assert!(output.changed_nothing());
    let Replaced::Next {
        object: next, maps, ..
    } = output
    else {
        panic!("the input merged, not {output:?}");
    };
    assert!(!next.has_edits());
    let content = |recon: &SfmrReconstruction| recon.content_xxh128().unwrap().content_xxh128;
    assert_eq!(content(&next.base), content(&edited.materialize().0));
    RefineNormalsReport::schema()
        .check_values(&run.values)
        .unwrap();
    // One entry per point of the merged input, at its index there, also for
    // the points the run was not asked about.
    let points = run.values["points"].as_array().unwrap();
    let index = |p: &Value| p["index"].as_u64().unwrap() as u32;
    let indexes: Vec<u32> = points.iter().map(index).collect();
    assert_eq!(indexes, (0..next.point_count() as u32).collect::<Vec<_>>());
    // Each status is with its own point: the two asked for and no other were
    // read as points at infinity.
    let skipped: Vec<u32> = (points.iter())
        .filter(|p| p["outcome"]["kind"] == "at_infinity")
        .map(index)
        .collect();
    let mut led = asked.map(|i| maps.points.forward(i).expect("a live point"));
    led.sort_unstable();
    assert_ne!(led.map(Some), [Some(asked[0]), Some(asked[1])]);
    assert_eq!(skipped, led);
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
        // The typed op, which a caller can run without a check first, refuses
        // it before it asks for a photograph.
        let (run, phases) = recorded(|progress| {
            <RefineAllNormals as Op>::run(
                ReconstructionInput {
                    reconstruction: Arc::new(input.clone()),
                },
                &RefineAllNormalsOptions::from_value(&params).unwrap(),
                &OpContext::new(&truth.cache),
                progress,
            )
        });
        assert_eq!(run.map(|_| ()), Err(refusal.clone()));
        assert!(phases.entered.is_empty(), "{:?}", phases.entered);
        assert_eq!(
            refusal.to_string(),
            format!("`point_indexes[1]`: the reconstruction on port `reconstruction` has no point {bad}")
        );
    }
    let live = json!({ "point_indexes": [5, added] });
    assert_eq!(op.check(&[ObjectValue::new(edited)], &live), Ok(()));
}
