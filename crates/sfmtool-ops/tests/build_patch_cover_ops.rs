// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Build Patch Cover on a textured plane with three small patches: the run is the
//! core step on the input merged, its map leads no point either way, a run that
//! keeps no patch leaves the input's points, the settings and the reconstructions
//! the op refuses, its values and its text.

use std::sync::{Arc, LazyLock};

use sfmtool_core::bench::{
    build_patch_cover, CoverStart, PatchCoverError, PatchCoverOptions, PatchCoverReport,
    PatchCoverStop, SizeOutcome, SizeTried, StartOutcome,
};
use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{Gamma, TiledPhotograph};
use sfmtool_core::workspace::cache::WorkspaceCache;
use sfmtool_core::{EditedReconstruction, ObservationSource, SfmrReconstruction};
use sfmtool_ops::{
    replaced_reconstruction, BuildPatchCover, DynOp, DynRun, ObjectValue, Op, OpContext, OpError,
    Replaced,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{Params, Values};
use sfmtool_progress::Progress;

#[path = "support/gap_scene.rs"]
mod gap_scene;
#[path = "support/pending_edits.rs"]
mod pending_edits;

const COVER: &dyn DynOp = &BuildPatchCover;

/// The point of [`SCENE`] that is at infinity.
const AT_INFINITY: u32 = 3;

/// The scene of [`gap_scene`], its patches without surfaces, with a point at
/// infinity after them.
static SCENE: LazyLock<Arc<SfmrReconstruction>> = LazyLock::new(|| {
    let mut recon = gap_scene::gap_recon(false);
    recon.point_set.patch_surface = None;
    let mut edited = EditedReconstruction::new(Arc::new(recon));
    let mut far = edited.point(0).expect("a live point").to_record();
    far.point.position = far.point.position.coords.normalize().into();
    far.point.w = 0.0;
    assert_eq!(edited.add_point(far), Ok(AT_INFINITY));
    Arc::new(edited.materialize().0)
});

static CACHE: LazyLock<WorkspaceCache> = LazyLock::new(|| {
    let photographs = gap_scene::photographs().iter().map(|pixels| {
        let image = ImageU8::new(gap_scene::SIZE, gap_scene::SIZE, 3, pixels.clone());
        TiledPhotograph::from_image(image.expect("a photograph"), Gamma::SRGB)
    });
    WorkspaceCache::with_photographs(&SCENE.workspace_dir, photographs.collect())
});

/// The input with and without pending edits, among them a deletion and an added
/// point.
fn inputs() -> [EditedReconstruction; 2] {
    [
        EditedReconstruction::new(Arc::clone(&SCENE)),
        pending_edits::with_pending_edits(&SCENE, AT_INFINITY),
    ]
}

fn run(edited: &EditedReconstruction, params: Value) -> DynRun {
    let inputs = [ObjectValue::new(edited.clone())];
    let context = OpContext::new(&CACHE);
    let run = COVER.run(&inputs, &params, &context, &Progress::none());
    let run = run.expect("the scene is taken");
    COVER.values_schema().check_values(&run.values).unwrap();
    run
}

/// Everything `recon` holds, as a hash.
fn hash(recon: &SfmrReconstruction) -> impl std::fmt::Debug + PartialEq {
    recon.content_xxh128().expect("hashes").content_xxh128
}

/// The next version is core's cover of the input merged, with its cameras and
/// images. No point of the input leads to a cover patch, and none leads back.
#[test]
fn a_run_replaces_every_point_with_core_s_cover() {
    for edited in inputs() {
        let ran = run(&edited, json!({}));
        let output = replaced_reconstruction(COVER, ran.outputs.clone()).unwrap();
        assert!(!output.changed_nothing());
        let Replaced::Next {
            object: next, maps, ..
        } = output
        else {
            panic!("a next reconstruction");
        };
        assert!(!next.has_edits());

        let (merged, _) = edited.materialize();
        let every: Vec<usize> = (0..merged.image_count()).collect();
        let read = CACHE
            .read_views(&merged, &every, &Progress::none())
            .unwrap();
        let (pool, options) = (RegionPool::for_kernel_call(), Default::default());
        let (direct, report) =
            build_patch_cover(&merged, &read.views(), &pool, &options, &Progress::none()).unwrap();
        assert_eq!(hash(&next.base), hash(&direct));
        assert_eq!(ran.values, report.to_value());

        let patches = next.point_count();
        assert!(patches > 0);
        assert_eq!(ran.values["patches"], json!(patches));
        assert_eq!(ran.values["points_at_infinity"], json!(1));
        assert_eq!(ran.values["candidates"], json!(3));
        assert_eq!(next.base.image_count(), merged.image_count());
        assert_eq!(next.base.image_set.cameras, merged.image_set.cameras);

        for i in 0..edited.index_bound() {
            assert_eq!(maps.points.forward(i), None, "point {i}");
        }
        for j in 0..patches as u32 {
            assert_eq!(maps.points.inverse(j), None, "patch {j}");
        }
    }
}

/// More observations than the scene has photographs keep no patch. The input is
/// then left as it is, its pending edits merged where it has some, and the text
/// says that its points stay and how the starts ended.
#[test]
fn a_run_that_keeps_no_patch_leaves_the_points() {
    let params = json!({ "min_observations": 9 });
    let [plain, pending] = inputs();
    let ran = run(&plain, params.clone());
    let output = replaced_reconstruction(COVER, ran.outputs).unwrap();
    assert!(matches!(output, Replaced::Unchanged), "{output:?}");
    assert_eq!(ran.values["patches"], json!(0));
    assert_eq!(ran.values["cover_share"], json!(0.0));
    let few = ran.values["outcomes"]["few_observations"].as_u64().unwrap();
    assert!(few > 0, "{}", ran.values);
    let said = ran.text.sentence("bull");
    let start = "Built no patch cover of bull: no patch was kept from ";
    assert!(said.starts_with(start), "{said}");
    for part in [
        format!("{few} with too few observations"),
        "so the 4 points stay".to_string(),
    ] {
        assert!(said.contains(&part), "{said}");
    }

    let merged = run(&pending, params);
    pending_edits::assert_merged(COVER, &pending, &merged, true);
}

/// A setting out of its range is refused by the schema, and one the range cannot
/// say by core's own check, which names the setting.
#[test]
fn the_settings_are_the_run_s() {
    let schema = COVER.params_schema();
    let shown: Vec<_> = (schema.fields.iter())
        .map(|f| (f.name, f.label, f.unit))
        .collect();
    assert_eq!(
        shown,
        [
            ("min_texel_px", "Min texel width", Some("px")),
            ("max_measuring_views", "Max measuring views", None),
            ("min_zncc", "Min ZNCC", None),
            ("min_kept_share", "Min kept share", None),
            ("min_observations", "Min observations", None),
            ("min_new_share", "Min new share", None),
            ("recentre", "Recentre", None),
            ("stop_share", "Stop share", None),
            ("stop_starts", "Stop starts", None),
        ]
    );
    let defaults = PatchCoverOptions::default().to_value();
    assert_eq!(schema.default_value(), defaults);

    for (name, bad) in [
        ("min_texel_px", json!(-0.1)),
        ("max_measuring_views", json!(1)),
        ("min_zncc", json!(1.1)),
        ("min_kept_share", json!(1.1)),
        ("min_observations", json!(1)),
        ("min_new_share", json!(-0.1)),
        ("stop_share", json!(1.1)),
        ("stop_starts", json!(0)),
    ] {
        let Err(OpError::Params(e)) = COVER.check_params(&json!({ name: bad })) else {
            panic!("{name} of {bad} is refused by the schema");
        };
        assert_eq!(e.path().to_string(), name);
    }
    for (name, bad) in [
        ("min_texel_px", json!(0.0)),
        ("min_zncc", json!(0.0)),
        ("min_zncc", json!(1.0)),
    ] {
        let error = COVER.check_params(&json!({ name: bad })).expect_err(name);
        assert!(
            matches!(
                error,
                OpError::PatchCover(PatchCoverError::BadOption { .. })
            ),
            "{name}: {error:?}"
        );
        assert_eq!(error.setting().expect("a setting").0.to_string(), name);
    }
}

/// A `sift_files` reconstruction is refused by the check, in words that say what
/// to do, whether or not its points have patch frames.
#[test]
fn a_sift_files_reconstruction_is_sent_to_the_conversion() {
    for frames in [true, false] {
        let mut recon = SfmrReconstruction::clone(&SCENE);
        let set = &mut recon.point_set;
        set.keypoints_xy = None;
        set.observations = ObservationSource::SiftFiles {
            feature_indexes: vec![0; set.tracks.len()],
            feature_tool_hashes: vec![[0; 16]; recon.image_set.images.len()],
            sift_content_hashes: vec![[0; 16]; recon.image_set.images.len()],
        };
        if !frames {
            set.patch_u_halfvec_xyz = None;
            set.patch_v_halfvec_xyz = None;
        }
        let input = ObjectValue::new(EditedReconstruction::new(Arc::new(recon)));
        let error = COVER.check(&[input], &json!({})).expect_err("refused");
        assert!(error.is_refusal());
        assert_eq!(
            error.to_string(),
            "a patch cover needs an embedded_patches reconstruction; this one's observations \
             are .sift features, so convert it to embedded patches first"
        );
    }
}

/// A start from point `source_point` that was measured, unless the patches before
/// it covered it, and ended as `outcome`.
fn start(source_point: u32, outcome: StartOutcome) -> CoverStart {
    let size = SizeTried {
        half_extent: 0.5,
        side_px: 72.0,
        outcome: SizeOutcome::Passed,
    };
    let measured = outcome != StartOutcome::Covered;
    CoverStart {
        source_point,
        sizes: vec![size; usize::from(measured)],
        kept_share: measured.then_some(0.5),
        new_cover_share: 0.0,
        outcome,
    }
}

/// A report whose starts ended in every way, of a run that stopped early.
fn mixed_report() -> PatchCoverReport {
    let starts = vec![
        start(3, StartOutcome::Kept { point: 0 }),
        start(5, StartOutcome::LittleNew),
        start(7, StartOutcome::Kept { point: 1 }),
        start(8, StartOutcome::Covered),
        start(9, StartOutcome::NothingMeasured),
        start(10, StartOutcome::NothingMeasured),
        start(11, StartOutcome::LittleKept),
        start(12, StartOutcome::FewObservations { observations: 2 }),
    ];
    PatchCoverReport {
        points_at_infinity: 1,
        unusable_points: 2,
        candidates: 20,
        ..PatchCoverReport::of_starts(starts, 0.4567, PatchCoverStop::LittleAdded)
    }
}

/// The text opens with the patches, what they cover and the points they replace,
/// and names every count that is not zero.
#[test]
fn the_text_opens_with_the_cover() {
    let text = |report: &PatchCoverReport| BuildPatchCover::text(&Default::default(), report);
    let mixed = text(&mixed_report());
    assert_eq!(
        mixed.sentence("bull"),
        "Built a patch cover of bull: 2 patches cover 45.7% of the photographs, in the place \
         of 23 points, from 8 starts (2 kept, 1 covered already, 2 with no surface measured, \
         1 with too little of the patch kept, 1 with too few observations, 1 with too little \
         newly covered), 3 points not started from (1 at infinity, 2 with no patch or fewer \
         than two posed images), stopped because the last starts added little"
    );
    assert_eq!(mixed.label.with_name("bull"), "Built a patch cover of bull");

    let one = PatchCoverReport {
        candidates: 1,
        ..PatchCoverReport::of_starts(
            vec![start(0, StartOutcome::Kept { point: 0 })],
            0.02,
            PatchCoverStop::NoStartLeft,
        )
    };
    assert_eq!(
        text(&one).outcome,
        "1 patch covers 2.0% of the photographs, in the place of 1 point, from 1 start (1 kept)"
    );
    let none = PatchCoverReport {
        points_at_infinity: 2,
        ..PatchCoverReport::of_starts(Vec::new(), 0.0, PatchCoverStop::NoStartLeft)
    };
    assert_eq!(
        text(&none).outcome,
        "no patch was kept from 0 starts, so the 2 points stay, 2 points not started from (2 \
         at infinity)"
    );
}

/// The values hold the counts of the starts beside the list of them, which a
/// surface gives on request, and name no point of the input.
#[test]
fn the_values_count_the_starts() {
    let values = mixed_report().to_value();
    let schema = COVER.values_schema();
    schema.check_values(&values).unwrap();
    assert_eq!(values["patches"], json!(2));
    assert_eq!(values["measured_starts"], json!(7));
    assert_eq!(
        values["outcomes"],
        json!({
            "kept": 2,
            "covered": 1,
            "nothing_measured": 2,
            "little_kept": 1,
            "few_observations": 1,
            "little_new": 1,
        })
    );
    assert_eq!(values["stop"], json!("little_added"));
    let advanced: Vec<&str> = (schema.fields.iter())
        .filter(|f| f.advanced)
        .map(|f| f.name)
        .collect();
    assert_eq!(advanced, ["starts"]);
    assert_eq!(
        values["starts"][7],
        json!({
            "sizes": [{ "half_extent": 0.5, "side_px": 72.0, "outcome": "passed" }],
            "kept_share": 0.5,
            "new_cover_share": 0.0,
            "outcome": { "kind": "few_observations", "observations": 2 },
        })
    );
}
