// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Fill Surface Gaps on a scene with one gap: the run is the core step on the
//! input merged, its map leads each point to itself and none to the fill-in, a
//! second run finds nothing to fill, the settings the op takes and refuses, and
//! its text.

use std::sync::{Arc, LazyLock};

use sfmtool_core::bench::{
    fill_surface_gaps, FillSurfaceGapsError, FillSurfaceGapsOptions, FillSurfaceGapsReport,
    MaskedPlaneColourTest,
};
use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{Gamma, TiledPhotograph};
use sfmtool_core::workspace::cache::WorkspaceCache;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_ops::{
    replaced_reconstruction, DynOp, DynRun, FillSurfaceGaps, ObjectValue, Op, OpContext, OpError,
    Replaced,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{Params, Values};
use sfmtool_progress::Progress;

#[path = "support/gap_report.rs"]
mod gap_report;
#[path = "support/gap_scene.rs"]
mod gap_scene;
#[path = "support/pending_edits.rs"]
mod pending_edits;

const FILL: &dyn DynOp = &FillSurfaceGaps;

/// The point of [`SCENE`] that is at infinity.
const AT_INFINITY: u32 = 3;

/// The scene of [`gap_scene`] with a point at infinity after its three patches,
/// of which points 1 and 2 are the neighbours of the gap.
static SCENE: LazyLock<Arc<SfmrReconstruction>> = LazyLock::new(|| {
    let mut edited = EditedReconstruction::new(Arc::new(gap_scene::gap_recon(true)));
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

fn run(edited: &EditedReconstruction) -> DynRun {
    let inputs = [ObjectValue::new(edited.clone())];
    let context = OpContext::new(&CACHE);
    let run = FILL.run(&inputs, &json!({}), &context, &Progress::none());
    let run = run.expect("the scene is taken");
    FILL.values_schema().check_values(&run.values).unwrap();
    run
}

/// What core gives for `recon` at the defaults.
fn by_core(recon: &SfmrReconstruction) -> (SfmrReconstruction, FillSurfaceGapsReport) {
    let every: Vec<usize> = (0..recon.image_count()).collect();
    let read = CACHE.read_views(recon, &every, &Progress::none()).unwrap();
    let (pool, options) = (RegionPool::for_kernel_call(), Default::default());
    fill_surface_gaps(recon, &read.views(), &pool, &options, &Progress::none()).unwrap()
}

/// Everything `recon` holds, as a hash.
fn hash(recon: &SfmrReconstruction) -> impl std::fmt::Debug + PartialEq {
    recon.content_xxh128().expect("hashes").content_xxh128
}

/// With and without pending edits, among them a deletion that moves every index
/// down, the run writes core's one fill-in after the points there were, one of
/// them at infinity, and the map leads every live point to itself.
#[test]
fn a_run_is_the_core_step_on_the_merged_reconstruction() {
    let plain = EditedReconstruction::new(Arc::clone(&SCENE));
    let pending = pending_edits::with_pending_edits(&SCENE, AT_INFINITY);
    for (edited, neighbours) in [(plain, [1, 2]), (pending, [0, 1])] {
        let ran = run(&edited);
        let output = replaced_reconstruction(FILL, ran.outputs.clone()).unwrap();
        assert!(!output.changed_nothing());
        let Replaced::Next {
            object: next, maps, ..
        } = output
        else {
            panic!("a next reconstruction");
        };
        assert!(!next.has_edits());
        let (merged, _) = edited.materialize();
        let (direct, report) = by_core(&merged);
        assert_eq!(hash(&next.base), hash(&direct));
        assert_eq!(ran.values, report.to_value());

        // The fill-in is the last point, and the values name it and its
        // neighbours as the next version does.
        let fill_in = merged.point_count() as u32;
        assert_eq!(next.point_count(), merged.point_count() + 1);
        assert_eq!(ran.values["accepted"], json!(1));
        assert_eq!(ran.values["points_at_infinity"], json!(1));
        let site = &ran.values["sites"][0];
        assert_eq!(site["neighbours"], json!(neighbours));
        assert_eq!(site["outcome"]["kind"], json!("accepted"));
        assert_eq!(site["outcome"]["point"], json!(fill_in));

        let map = maps.points;
        let mut reached = Vec::new();
        for i in 0..edited.index_bound() {
            let Some(before) = edited.point(i) else {
                assert_eq!(map.forward(i), None, "point {i} is deleted");
                continue;
            };
            let j = map.forward(i).expect("no point is dropped");
            let after = next.point(j).expect("a live point");
            let (before, after) = (before.point(), after.point());
            assert_eq!((before.position, before.w), (after.position, after.w));
            reached.push(j);
        }
        reached.sort_unstable();
        assert_eq!(reached, (0..fill_in).collect::<Vec<_>>());
        assert_eq!(map.inverse(fill_in), None, "no input point is the fill-in");
        let infinite = (0..next.point_count() as u32)
            .filter(|&j| next.point(j).unwrap().point().is_at_infinity());
        assert_eq!(infinite.count(), 1);
    }
}

/// Over the first run's reconstruction a second finds the gap covered and
/// changes nothing: an input with no pending edits is left unchanged, and one
/// with some comes back merged.
#[test]
fn a_run_with_no_gap_left_changes_nothing() {
    let first = run(&EditedReconstruction::new(Arc::clone(&SCENE)));
    let output = replaced_reconstruction(FILL, first.outputs).unwrap();
    let Replaced::Next { object: filled, .. } = output else {
        panic!("a next reconstruction");
    };
    let again = run(&filled);
    let output = replaced_reconstruction(FILL, again.outputs).unwrap();
    assert!(matches!(output, Replaced::Unchanged), "{output:?}");
    assert_eq!(again.values["refusals"]["covered"], json!(1));
    assert_eq!(again.values["sites"], json!([]));

    let pending = pending_edits::with_pending_edits(&filled.base, AT_INFINITY);
    let ran = run(&pending);
    pending_edits::assert_merged(FILL, &pending, &ran, true);
    assert_eq!(ran.values["accepted"], json!(0));
}

/// The op takes the run's own settings, and not those of the steps that measure
/// a fill-in. One out of its range is refused by the schema, and one the range
/// cannot say by core's own check.
#[test]
fn the_settings_are_the_run_s_own() {
    let schema = FILL.params_schema();
    let names: Vec<&str> = schema.fields.iter().map(|field| field.name).collect();
    assert_eq!(
        names,
        [
            "keypoint_sigma_px",
            "noise_bar_sigmas",
            "max_size_ratio",
            "min_separation",
            "max_separation",
            "min_shared_share",
            "max_slope_difference",
            "min_views",
            "min_included_share",
            "settled_half_extents",
            "max_fits",
        ]
    );
    let defaults = FillSurfaceGapsOptions::default().to_value();
    assert_eq!(schema.default_value(), defaults);

    for (name, bad) in [
        ("keypoint_sigma_px", json!(-0.1)),
        ("noise_bar_sigmas", json!(-1.0)),
        ("max_size_ratio", json!(0.9)),
        ("min_separation", json!(-0.1)),
        ("max_separation", json!(-0.1)),
        ("min_shared_share", json!(1.1)),
        ("max_slope_difference", json!(-0.1)),
        ("min_views", json!(1)),
        ("min_included_share", json!(1.1)),
        ("settled_half_extents", json!(-0.1)),
        ("max_fits", json!(0)),
    ] {
        let Err(OpError::Params(e)) = FILL.check_params(&json!({ name: bad })) else {
            panic!("{name} of {bad} is refused by the schema");
        };
        assert_eq!(e.path().to_string(), name);
    }
    for (name, params) in [
        ("keypoint_sigma_px", json!({ "keypoint_sigma_px": 0.0 })),
        ("noise_bar_sigmas", json!({ "noise_bar_sigmas": 0.0 })),
        ("min_separation", json!({ "min_separation": 0.0 })),
        ("max_separation", json!({ "max_separation": 1.0 })),
        ("min_shared_share", json!({ "min_shared_share": 0.0 })),
        (
            "settled_half_extents",
            json!({ "settled_half_extents": 0.0 }),
        ),
    ] {
        let error = FILL.check_params(&params).expect_err(name);
        let bad_option = |e: &OpError| {
            matches!(
                e,
                OpError::FillSurfaceGaps(FillSurfaceGapsError::BadOption { .. })
            )
        };
        assert!(bad_option(&error), "{name}: {error:?}");
        assert_eq!(error.setting().expect("a setting").0.to_string(), name);
    }
}

fn outcome(report: &FillSurfaceGapsReport) -> String {
    FillSurfaceGaps::text(&Default::default(), report).outcome
}

/// The sentence names every count that is not zero, the drops and the refusals by
/// reason in the report's order, and the three fill-ins that agree worst.
#[test]
fn the_text_counts_the_run_and_names_the_worst_fill_ins() {
    let mixed = gap_report::mixed_report(3.0);
    let text = FillSurfaceGaps::text(&Default::default(), &mixed);
    assert_eq!(
        text.sentence("bull"),
        "Filled the surface gaps of bull: 4 fill-ins written at 7 sites of 16 pairs, 1 of \
         them agreeing with both neighbours within 3 sigma, 3 sites dropped (2 not converged, \
         1 too few views), 9 pairs refused (5 too close, 3 depth edge, 1 crease), 2 points at \
         infinity skipped, 1 point with no measured patch surface, worst agreement: point 11 \
         at 4.3 sigma, point 13 at 2.0 sigma, point 10 at 1.0 sigma"
    );
    assert_eq!(
        text.label.with_name("bull"),
        "Filled the surface gaps of bull"
    );
    // The bar is the run's own.
    let strict = outcome(&gap_report::mixed_report(0.75));
    assert!(
        strict.contains("0 of them agreeing with both neighbours within 0.75 sigma"),
        "{strict}"
    );
    // A run whose colour test could not be read says so at the end.
    let missing = FillSurfaceGapsReport {
        colour_test: Some(MaskedPlaneColourTest::PhotographsMissing),
        ..mixed.clone()
    };
    assert_eq!(
        outcome(&missing),
        format!(
            "{}, visibility bits decided by cell shift, as the colour test was not read and \
             needs the photograph of every image a point observes",
            outcome(&mixed)
        )
    );
    assert_eq!(
        outcome(&FillSurfaceGapsReport::default()),
        "0 fill-ins written at 0 sites of 0 pairs"
    );
}

/// A site in the values holds its two neighbours and what became of its fill-in,
/// a dropped one by the reason's name and its sentence.
#[test]
fn the_values_hold_every_site() {
    let values = gap_report::mixed_report(3.0).to_value();
    FILL.values_schema().check_values(&values).unwrap();
    let kinds: Vec<&Value> = (values["sites"].as_array().unwrap().iter())
        .map(|site| &site["outcome"]["kind"])
        .collect();
    let (accepted, dropped) = (&json!("accepted"), &json!("dropped"));
    assert_eq!(
        kinds,
        [accepted, dropped, accepted, accepted, dropped, accepted, dropped]
    );
    assert_eq!(values["sites"][4]["neighbours"], json!([4, 5]));
    assert_eq!(
        values["sites"][4]["outcome"],
        json!({
            "kind": "dropped",
            "drop": "too_few_views",
            "reason": "2 observations are in, and 3 are needed",
        })
    );
    assert_eq!(
        values["sites"][2]["outcome"]["agreement"][0]["texels"],
        json!(100)
    );
}
