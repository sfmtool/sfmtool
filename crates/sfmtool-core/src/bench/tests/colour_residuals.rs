// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour residuals read for a track as it stands, on the calibrated demo
//! scene's five-view points: those of an unedited track are the stored
//! point's, and each edit the bench can make of a track reaches them. The
//! residual itself is tested in
//! `reconstruction/inconsistent_colour/colour_residual/tests.rs`.

use std::sync::Arc;

use crate::bench::steps::track_of_point;
use crate::bench::{
    evaluate, read_colour_residuals, set_stage, set_verdict, EditableTrack, EvaluateOptions,
    FitOptions, Origin, RenderSurface, Stage, StageKind, TrackPatchSurface, Verdict,
};
use crate::camera::sampler::test_pool;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::inconsistent_colour::tests::{
    calibrated_only, demo, demo_pixels, with_terms, Photographs, FIGURES,
};
use crate::reconstruction::inconsistent_colour::{
    colour_residuals_at_views, ColourResidual, ColourResidualError, NoColourResidualReason,
};
use crate::reconstruction::{EditedReconstruction, SfmrReconstruction};

/// The point the tests put on the bench; its views are in images 0 to 4.
const POINT: u32 = 0;

type Residuals = Vec<Option<Result<ColourResidual, NoColourResidualReason>>>;

/// A value of the demo's points with the scene's photographs.
struct Scene {
    recon: SfmrReconstruction,
    photographs: Photographs,
}

impl Scene {
    fn new(recon: SfmrReconstruction) -> Self {
        let photographs = Photographs::new(&recon, &demo_pixels());
        Self { recon, photographs }
    }

    fn views(&self) -> Vec<ProjectedImage<'_>> {
        self.photographs.views().into_iter().flatten().collect()
    }

    fn edited(&self) -> EditedReconstruction {
        EditedReconstruction::new(Arc::new(self.recon.clone()))
    }

    fn track(&self) -> EditableTrack {
        let origin = Origin {
            version: 1,
            point: POINT,
        };
        track_of_point(&self.edited(), POINT, Some(origin)).unwrap()
    }

    fn read(&self, track: &EditableTrack) -> EditableTrack {
        read_colour_residuals(
            track,
            &self.edited(),
            &self.views(),
            test_pool(),
            &Progress::none(),
        )
        .unwrap()
    }

    /// The residuals of `track`'s rows.
    fn residuals(&self, track: &EditableTrack) -> Residuals {
        residuals_of(&self.read(track))
    }

    /// The residuals of the views of the stored point, by core's function over
    /// a reconstruction.
    fn stored(&self) -> Residuals {
        colour_residuals_at_views(
            &self.recon,
            &self.photographs.views(),
            Some(&[POINT]),
            test_pool(),
            &Progress::none(),
        )
        .unwrap()
        .into_iter()
        .map(|o| Some(o.residual))
        .collect()
    }
}

fn residuals_of(track: &EditableTrack) -> Residuals {
    (track.observations.iter())
        .map(|o| o.track.as_ref().and_then(|m| m.colour_residual))
        .collect()
}

fn got(residual: &Option<Result<ColourResidual, NoColourResidualReason>>) -> ColourResidual {
    residual.expect("read").expect("a residual")
}

#[test]
fn an_unedited_track_has_the_residuals_of_its_point() {
    let scene = Scene::new(with_terms(demo(), FIGURES, [0.4, -0.3, 0.2], &[]));
    let track = scene.track();
    let read = scene.read(&track);
    let residuals = residuals_of(&read);
    assert_eq!(residuals.len(), 5);
    assert_eq!(residuals, scene.stored());
    assert!(residuals.iter().any(|r| got(r).level_stops.abs() > 1e-3));

    // Nothing else of the track changed, and an evaluation clears them.
    let mut cleared = read.clone();
    for row in &mut cleared.observations {
        row.track.as_mut().unwrap().colour_residual = None;
    }
    assert_eq!(cleared, track);
    let (evaluated, _) = evaluate(
        &read,
        &scene.edited(),
        &scene.views(),
        test_pool(),
        &EvaluateOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(residuals_of(&evaluated), [None; 5]);
}

#[test]
fn the_residuals_follow_the_tracks_verdicts_sites_frame_and_term() {
    let scene = Scene::new(with_terms(demo(), FIGURES, [0.4, -0.3, 0.2], &[]));
    let track = scene.track();
    let before = scene.residuals(&track);

    // A row that is out leaves the views the others are compared with, and is
    // compared with those itself.
    let (out, _) = set_verdict(&track, 1, Verdict::Out).unwrap();
    let after = scene.residuals(&out);
    for (o, residual) in after.iter().enumerate() {
        assert_eq!(got(residual).view_count, 4, "row {o}");
    }
    assert_ne!(after, before);

    // A row's keypoint moved, the patch turned about its normal, and the
    // point's term gone.
    let mut moved = track.clone();
    let site = &mut moved.observations[2].track.as_mut().unwrap().keypoint;
    let [x, y] = site.expect("a keypoint");
    *site = Some([x + 6.0, y]);
    assert_ne!(scene.residuals(&moved)[2], before[2]);
    let mut wider = track.clone();
    let Stage::Track(payload) = &mut wider.stage else {
        panic!("a track-stage track");
    };
    payload.patch_frame.as_mut().unwrap().half_extent[0] *= 1.5;
    assert_ne!(scene.residuals(&wider)[2], before[2]);
    let bare = Scene::new(demo().clone());
    assert_ne!(bare.residuals(&bare.track()), before);
}

#[test]
fn a_measured_patch_surface_is_read_along() {
    let scene = Scene::new(demo().to_patch_surfaces(&Progress::none()).unwrap());
    let track = scene.track();
    let flat = scene.residuals(&track);
    let resolution = scene.recon.point_set.patch_surface().unwrap().resolution;
    let mut raised = track.clone();
    let Stage::Track(payload) = &mut raised.stage else {
        panic!("a track-stage track");
    };
    let frame = payload.patch_surface.as_ref().expect("the rows").frame;
    // A ramp along `u` over the whole range of the codes.
    let codes = (0..resolution * resolution)
        .map(|k| ((k % resolution) as f64 / (resolution - 1) as f64 * 240.0 - 120.0) as i8)
        .collect();
    payload.patch_surface = Some(Box::new(TrackPatchSurface::measured(
        frame,
        resolution,
        codes,
        Vec::new(),
    )));
    assert!(RenderSurface::of_track(&raised, &scene.recon, resolution).is_some());
    assert_ne!(scene.residuals(&raised), flat);
}

#[test]
fn a_row_with_no_residual_says_why() {
    let reasons = |scene: &Scene, track: &EditableTrack| -> Vec<Option<NoColourResidualReason>> {
        (scene.residuals(track).iter())
            .map(|r| r.expect("read").err())
            .collect()
    };
    let not_calibrated = Some(NoColourResidualReason::ImageNotCalibrated);
    let one = Scene::new(calibrated_only(demo(), [true, false, true, true, true]));
    assert_eq!(
        reasons(&one, &one.track()),
        [None, not_calibrated, None, None, None]
    );
    // A colour model with no calibrated image, which the reader refuses.
    let none = Scene::new(calibrated_only(demo(), [false; 5]));
    assert_eq!(reasons(&none, &none.track()), [not_calibrated; 5]);

    let scene = Scene::new(demo().clone());
    let mut unframed = scene.track();
    let Stage::Track(payload) = &mut unframed.stage else {
        panic!("a track-stage track");
    };
    payload.patch_frame = None;
    assert_eq!(
        reasons(&scene, &unframed),
        [Some(NoColourResidualReason::NoPatch); 5]
    );
    // Fewer entries than images: the images past them have no photograph.
    let read = read_colour_residuals(
        &scene.track(),
        &scene.edited(),
        &scene.views()[..4],
        test_pool(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(
        residuals_of(&read)[4],
        Some(Err(NoColourResidualReason::NoPhotograph))
    );

    let (cluster, _) = set_stage(
        &scene.track(),
        &scene.edited(),
        &scene.views(),
        test_pool(),
        StageKind::Cluster,
        &FitOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(scene.read(&cluster), cluster);
}

#[test]
fn a_cancelled_read_says_so() {
    let scene = Scene::new(demo().clone());
    let cancel = std::sync::atomic::AtomicBool::new(true);
    let answer = read_colour_residuals(
        &scene.track(),
        &scene.edited(),
        &scene.views(),
        test_pool(),
        &Progress::none().cancelled_by(&cancel),
    );
    assert!(matches!(answer, Err(ColourResidualError::Cancelled)));
}
