// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn a_vote_is_used_only_with_a_consensus_whose_spread_is_at_most_the_bound() {
    assert_eq!(judge(None, 0.0), PilotOutcome::NoConsensus);
    assert_eq!(judge(Some(800.0), 0.0), PilotOutcome::Used);
    assert_eq!(judge(Some(800.0), MAX_POOL_SPREAD), PilotOutcome::Used);
    assert_eq!(
        judge(Some(800.0), MAX_POOL_SPREAD + 1e-9),
        PilotOutcome::WideSpread {
            max_pool_spread: MAX_POOL_SPREAD
        }
    );
}

#[test]
fn the_verdict_camera_is_a_pinhole_or_an_equidistant_fisheye_at_the_centre() {
    let pinhole = verdict_camera(Some(CameraModel::Pinhole), 700.0, 640, 480);
    assert_eq!(
        pinhole.model,
        LensModel::SimplePinhole {
            focal_length: 700.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        }
    );
    assert_eq!((pinhole.width, pinhole.height), (640, 480));
    // No verdict, with a focal, is the pinhole column's focal.
    assert_eq!(verdict_camera(None, 700.0, 640, 480), pinhole);
    let fisheye = verdict_camera(Some(CameraModel::EquidistantFisheye), 300.0, 480, 640);
    assert_eq!(
        fisheye.model,
        LensModel::EquidistantFisheye {
            focal_length: 300.0,
            principal_point_x: 240.0,
            principal_point_y: 320.0,
        }
    );
}

#[test]
fn the_outcome_serializes_with_its_bound() {
    let json = |outcome| serde_json::to_value(outcome).expect("serializes");
    assert_eq!(
        json(PilotOutcome::Used),
        serde_json::json!({"status": "used"})
    );
    assert_eq!(
        json(PilotOutcome::NoConsensus),
        serde_json::json!({"status": "no_consensus"})
    );
    assert_eq!(
        json(PilotOutcome::TooFewFrames { min_frames: 3 }),
        serde_json::json!({"status": "too_few_frames", "min_frames": 3})
    );
    assert_eq!(
        json(PilotOutcome::WideSpread {
            max_pool_spread: 0.35
        }),
        serde_json::json!({"status": "wide_spread", "max_pool_spread": 0.35})
    );
}

/// A vote on `frames` frames with outcome `outcome`, a pinhole verdict at
/// focal 1222.34 px and pool spread 0.1237 where the outcome has a
/// consensus, and `n_pool` pooled votes.
fn vote(frames: usize, outcome: PilotOutcome, n_pool: usize) -> PilotVote {
    let consensus = matches!(
        outcome,
        PilotOutcome::Used | PilotOutcome::WideSpread { .. }
    );
    PilotVote {
        frames: (0..frames).collect(),
        frames_read: frames,
        features: 0,
        clusters: 0,
        camera_model: consensus.then_some("Pinhole"),
        confirmed: None,
        focal_px: consensus.then_some(1222.34),
        pool_spread: consensus.then_some(0.1237),
        n_pool,
        n_epipolar: n_pool,
        n_rotation: 0,
        outcome,
        seconds: 0.5,
    }
}

#[test]
fn the_vote_message_names_the_sequence_and_says_what_the_vote_found() {
    let used = vote(30, PilotOutcome::Used, 40);
    assert_eq!(
        vote_message(&used, "frames/walk1_%04d.jpg"),
        "pilot vote on frames/walk1_%04d.jpg: pinhole camera, focal 1222.3 px, pool spread \
         0.124, from 30 frames; the local density term measures with it"
    );
    let wide = vote(
        30,
        PilotOutcome::WideSpread {
            max_pool_spread: MAX_POOL_SPREAD,
        },
        40,
    );
    assert_eq!(
        vote_message(&wide, "a_%03d.png"),
        "pilot vote on a_%03d.png: pinhole camera, focal 1222.3 px, pool spread 0.124, from \
         30 frames; the pool spread is above 0.35, so the local density term is off"
    );
    for (n_pool, votes) in [(1, "1 pooled vote"), (0, "0 pooled votes")] {
        assert_eq!(
            vote_message(&vote(8, PilotOutcome::NoConsensus, n_pool), "a_%03d.png"),
            format!(
                "pilot vote on a_%03d.png: no consensus from 8 frames ({votes}), so the local \
                 density term is off"
            )
        );
    }
    let few = vote(2, PilotOutcome::TooFewFrames { min_frames: 3 }, 0);
    assert_eq!(
        vote_message(&few, "a_%03d.png"),
        "pilot vote on a_%03d.png: the pilot walk chose 2 frames, and a vote needs at least \
         3, so the local density term is off"
    );
}

#[test]
fn the_vote_message_names_a_fisheye_verdict_and_whether_it_is_confirmed() {
    let fisheye = |confirmed| PilotVote {
        camera_model: Some("EquidistantFisheye"),
        confirmed: Some(confirmed),
        ..vote(30, PilotOutcome::Used, 40)
    };
    assert!(vote_message(&fisheye(true), "a")
        .starts_with("pilot vote on a: equidistant fisheye camera, focal 1222.3 px"));
    assert!(vote_message(&fisheye(false), "a")
        .starts_with("pilot vote on a: unconfirmed equidistant fisheye camera, focal 1222.3 px"));
}
