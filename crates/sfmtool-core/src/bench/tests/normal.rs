// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What every normal step asks of a track before it reads a photograph.

use super::scene::{fixture_of, Scene, WORLD};
use super::*;

/// The patch's half-length.
const HALF: f64 = 0.4;

/// A version holding one point on the plane, seen by all three images, on a
/// patch facing the cameras.
fn three_view_edited(scene: &Scene) -> EditedReconstruction {
    let patch = OrientedPatch::from_center_normal(
        WORLD,
        Vector3::new(0.0, 0.0, -1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [HALF, HALF],
    );
    EditedReconstruction::new(Arc::new(fixture_of(scene, WORLD, 1.0, &[0, 1, 2], &patch)))
}

#[test]
fn the_normal_steps_refuse_what_the_track_alone_rules_out() {
    let scene = Scene::new();
    let edited = three_view_edited(&scene);
    let (bench, label) = bench_with_point(&edited, 0);
    let track = track_of(&bench, &label);
    assert_eq!(normal_preconditions(&track), Ok(()));

    let mut one_in = track.clone();
    for observation in &mut one_in.observations[1..] {
        observation.verdict = Verdict::Out;
    }
    assert_eq!(
        normal_preconditions(&one_in),
        Err(NormalError::TooFewObservations(1))
    );

    let cluster = EditableTrack::empty_cluster();
    assert_eq!(
        normal_preconditions(&cluster),
        Err(NormalError::ClusterStage)
    );
}
