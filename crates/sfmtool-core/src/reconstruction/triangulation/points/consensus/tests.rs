// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The consensus fit on synthetic tracks whose truth and whose mismatches are
//! known: ten cameras on an arc around a box of points, each observation the
//! projection of its point, some of them moved to a pixel well away from it.

use nalgebra::{UnitQuaternion, Vector3};

use super::super::{
    triangulate_points_from_observations, triangulate_points_from_rays, ConsensusOptions,
    ConsensusOptionsError, FewObservations, ObservationSet, PointDistance, PointFit, PointRules,
    PointVerdict, RaySet, TriangulatedPoints,
};
use super::CONSENSUS_EXHAUSTIVE_OBSERVATIONS;
use crate::camera::{CameraIntrinsics, CameraModel};

/// The bound the tests read agreement at, in pixels.
const BOUND_PX: f64 = 3.0;

/// How far a mismatched observation is moved from its point's projection, at
/// least, in pixels: ten times the bound, so no mismatch agrees by chance.
const MISMATCH_PX: f64 = 30.0;

/// Deterministic pseudo-random in `[-1, 1]` from an index and a salt.
fn jitter(i: usize, salt: u64) -> f64 {
    let mut z = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ salt.wrapping_mul(0xA5A5_5A5A);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z % 20001) as f64 / 10000.0) - 1.0
}

fn camera() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 500.0,
            focal_length_y: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// `images` cameras on an arc of radius 6 around the origin, each looking at
/// it: world-to-camera rotations and their centres.
fn arc(images: usize) -> Vec<(UnitQuaternion<f64>, Vector3<f64>)> {
    (0..images)
        .map(|i| {
            let angle = 0.12 * (i as f64 - (images as f64 - 1.0) / 2.0);
            let centre = Vector3::new(6.0 * angle.sin(), 0.3 * jitter(i, 9), 6.0 * angle.cos());
            let rotation = UnitQuaternion::face_towards(&centre, &Vector3::y()).inverse();
            (rotation, centre)
        })
        .collect()
}

/// A place a track is the observations of: `w = 1` a position, `w = 0` a
/// direction.
#[derive(Clone, Copy)]
struct Truth {
    xyz: Vector3<f64>,
    w: f64,
}

/// One track to observe: its truth, the images that see it, which of those
/// observations are mismatched, and the per-axis noise on the rest.
struct Spec {
    truth: Truth,
    images: Vec<usize>,
    mismatched: Vec<usize>,
    noise_px: f64,
}

/// The observation arrays of `specs` through `views`, and, per observation,
/// whether it was mismatched.
struct Scene {
    uv: Vec<f64>,
    img: Vec<u32>,
    pt: Vec<u32>,
    q: Vec<f64>,
    t: Vec<f64>,
    mismatched: Vec<bool>,
    n_tracks: usize,
}

impl Scene {
    fn new(views: &[(UnitQuaternion<f64>, Vector3<f64>)], specs: &[Spec]) -> Self {
        let cam = camera();
        let mut s = Scene {
            uv: Vec::new(),
            img: Vec::new(),
            pt: Vec::new(),
            q: Vec::new(),
            t: Vec::new(),
            mismatched: Vec::new(),
            n_tracks: specs.len(),
        };
        for (r, c) in views {
            s.q.extend_from_slice(&[r.w, r.i, r.j, r.k]);
            let t = -(r * c);
            s.t.extend_from_slice(&[t.x, t.y, t.z]);
        }
        for (p, spec) in specs.iter().enumerate() {
            for &i in &spec.images {
                let (r, c) = views[i];
                let local = if spec.truth.w == 0.0 {
                    r * spec.truth.xyz
                } else {
                    r * (spec.truth.xyz - c)
                };
                let (mut u, mut v) = cam
                    .ray_to_pixel([local.x, local.y, local.z])
                    .expect("the truth projects");
                let salt = (p * 131 + i) as u64;
                let bad = spec.mismatched.contains(&i);
                if bad {
                    // A pixel at least `MISMATCH_PX` away, in a direction and
                    // at a distance that vary per observation.
                    let angle = std::f64::consts::PI * jitter(p, salt);
                    let dist = MISMATCH_PX * (1.0 + 2.0 * jitter(i, salt + 1).abs());
                    u += dist * angle.cos();
                    v += dist * angle.sin();
                } else {
                    u += spec.noise_px * jitter(p * 977 + i, 41);
                    v += spec.noise_px * jitter(p * 977 + i, 43);
                }
                s.uv.extend_from_slice(&[u, v]);
                s.img.push(i as u32);
                s.pt.push(p as u32);
                s.mismatched.push(bad);
            }
        }
        s
    }

    /// The same scene with every mismatched observation taken out, the rest
    /// in the order they had.
    fn without_mismatches(&self) -> Scene {
        let keep: Vec<usize> = (0..self.pt.len())
            .filter(|&k| !self.mismatched[k])
            .collect();
        Scene {
            uv: keep
                .iter()
                .flat_map(|&k| [self.uv[2 * k], self.uv[2 * k + 1]])
                .collect(),
            img: keep.iter().map(|&k| self.img[k]).collect(),
            pt: keep.iter().map(|&k| self.pt[k]).collect(),
            q: self.q.clone(),
            t: self.t.clone(),
            mismatched: vec![false; keep.len()],
            n_tracks: self.n_tracks,
        }
    }

    fn obs(&self) -> ObservationSet<'_> {
        ObservationSet {
            uv: &self.uv,
            obs_image: &self.img,
            obs_point: &self.pt,
            quats_wxyz: &self.q,
            translations: &self.t,
            n_tracks: self.n_tracks,
        }
    }

    fn solve(&self, marks: Option<&[bool]>, rules: PointRules<'_>) -> TriangulatedPoints {
        triangulate_points_from_observations(&camera(), self.obs(), marks, rules)
    }
}

fn consensus() -> PointFit {
    PointFit::Consensus(ConsensusOptions::new(BOUND_PX).expect("a usable bound"))
}

fn consensus_rules() -> PointRules<'static> {
    PointRules {
        fit: consensus(),
        ..Default::default()
    }
}

/// A point inside the box the arc looks at.
fn point(p: usize) -> Truth {
    Truth {
        xyz: Vector3::new(1.2 * jitter(p, 1), 0.8 * jitter(p, 2), 1.0 * jitter(p, 3)),
        w: 1.0,
    }
}

/// `count` images of `images` to mismatch for track `p`, chosen per track.
fn pick(p: usize, images: usize, count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..images).collect();
    order.sort_by(|&a, &b| {
        jitter(p * 31 + a, 77)
            .partial_cmp(&jitter(p * 31 + b, 77))
            .expect("finite")
    });
    let mut chosen = order[..count].to_vec();
    chosen.sort_unstable();
    chosen
}

fn distance(xyzw: [f64; 4], truth: Vector3<f64>) -> f64 {
    (Vector3::new(xyzw[0], xyzw[1], xyzw[2]) - truth).norm()
}

/// Ten observations per track, one to four of them mismatched: 10% to 40%.
fn contaminated(noise_px: f64) -> (Vec<Spec>, Scene) {
    let views = arc(10);
    let specs: Vec<Spec> = (0..40)
        .map(|p| Spec {
            truth: point(p),
            images: (0..10).collect(),
            mismatched: pick(p, 10, 1 + p % 4),
            noise_px,
        })
        .collect();
    let scene = Scene::new(&views, &specs);
    (specs, scene)
}

#[test]
fn the_consensus_fit_recovers_points_the_fit_over_every_observation_misses() {
    for noise_px in [0.0, 0.5] {
        let (specs, scene) = contaminated(noise_px);
        let every = scene.solve(None, PointRules::default());
        let agreed = scene.solve(None, consensus_rules());
        // What the fit over every observation gives once the mismatches are
        // taken out by hand: the answer the consensus fit has to find.
        let clean = scene
            .without_mismatches()
            .solve(None, PointRules::default());
        for (p, spec) in specs.iter().enumerate() {
            assert_eq!(agreed.verdicts[p], PointVerdict::Finite, "track {p}");
            assert_eq!(
                agreed.xyzw[p].map(f64::to_bits),
                clean.xyzw[p].map(f64::to_bits),
                "track {p} at {noise_px} px"
            );
            let near = distance(agreed.xyzw[p], spec.truth.xyz);
            let far = distance(every.xyzw[p], spec.truth.xyz);
            // Without noise the agreeing rays are exact, so the place is the
            // truth to rounding; with it, as near as the noise allows.
            if noise_px == 0.0 {
                assert!(near < 1e-9, "track {p}: {near}");
            }
            assert!(
                far > 10.0 * near.max(1e-3),
                "track {p}: {far} off over every observation, {near} on the consensus, \
                 at {noise_px} px"
            );
        }
    }
}

#[test]
fn the_disagreeing_flags_name_exactly_the_mismatched_observations() {
    for noise_px in [0.0, 0.5] {
        let (_, scene) = contaminated(noise_px);
        let agreed = scene.solve(None, consensus_rules());
        assert_eq!(agreed.disagreeing, scene.mismatched, "at {noise_px} px");
        assert_eq!(
            agreed.census.disagreeing_obs,
            scene.mismatched.iter().filter(|&&m| m).count()
        );
        assert!(agreed.pruned.iter().all(|&p| !p));
        // The fit over every observation names none.
        let every = scene.solve(None, PointRules::default());
        assert!(every.disagreeing.iter().all(|&d| !d));
        assert_eq!(every.census.disagreeing_obs, 0);
    }
}

#[test]
fn a_clean_track_gives_the_bits_the_fit_over_every_observation_gives() {
    let views = arc(10);
    let specs: Vec<Spec> = (0..20)
        .map(|p| Spec {
            truth: point(p),
            images: (0..10).filter(|i| (i + p) % 3 != 0).collect(),
            mismatched: Vec::new(),
            noise_px: 0.5,
        })
        .collect();
    let scene = Scene::new(&views, &specs);
    for rules in [
        PointRules::default(),
        PointRules {
            cheirality: true,
            prune_behind: true,
            floor_rad: Some(1e-3),
            bar_px: Some(1.0),
            ..Default::default()
        },
    ] {
        let every = scene.solve(None, rules);
        let agreed = scene.solve(
            None,
            PointRules {
                fit: consensus(),
                ..rules
            },
        );
        // Every observation agrees, so the solve reads the same rays in the
        // same order and gives the same bits, census and flags included.
        assert_eq!(agreed, every);
    }
}

#[test]
fn a_track_no_majority_agrees_on_is_absent_and_names_nothing() {
    let views = arc(10);
    let specs = vec![
        // Two of four: a tie is not a majority.
        Spec {
            truth: point(0),
            images: vec![0, 3, 6, 9],
            mismatched: vec![3, 9],
            noise_px: 0.0,
        },
        // One of two.
        Spec {
            truth: point(1),
            images: vec![2, 7],
            mismatched: vec![7],
            noise_px: 0.0,
        },
        // One of three.
        Spec {
            truth: point(2),
            images: vec![1, 4, 8],
            mismatched: vec![1, 8],
            noise_px: 0.0,
        },
        // Three of five: a majority, so placed.
        Spec {
            truth: point(3),
            images: vec![0, 2, 4, 6, 8],
            mismatched: vec![2, 6],
            noise_px: 0.0,
        },
    ];
    let scene = Scene::new(&views, &specs);
    for few in [FewObservations::Absent, FewObservations::Bearing] {
        let out = scene.solve(
            None,
            PointRules {
                few,
                ..consensus_rules()
            },
        );
        assert_eq!(
            out.verdicts,
            vec![
                PointVerdict::NoConsensus,
                PointVerdict::NoConsensus,
                PointVerdict::NoConsensus,
                PointVerdict::Finite
            ]
        );
        for p in 0..3 {
            assert!(out.xyzw[p].iter().all(|c| c.is_nan()), "{few:?}");
            assert!(!out.in_front[p]);
        }
        assert!(distance(out.xyzw[3], specs[3].truth.xyz) < 1e-9);
        assert_eq!(out.census.no_consensus, 3);
        assert_eq!(out.census.finite, 1);
        // Only the placed track names its mismatches; one with no consensus
        // has no place to disagree with.
        let named: Vec<usize> = (0..out.disagreeing.len())
            .filter(|&k| out.disagreeing[k])
            .collect();
        let placed: Vec<usize> = (0..scene.pt.len())
            .filter(|&k| scene.pt[k] == 3 && scene.mismatched[k])
            .collect();
        assert_eq!(named, placed);
        assert_eq!(out.census.disagreeing_obs, 2);
    }
    // The census of a lone track with no consensus names its verdict.
    let lone = Scene::new(&views, &specs[1..2]).solve(None, consensus_rules());
    assert_eq!(lone.census.sole_verdict(), Some(PointVerdict::NoConsensus));
}

#[test]
fn a_direction_is_searched_over_bearings() {
    let views = arc(10);
    let bearing = Vector3::new(0.1, -0.05, -1.0).normalize();
    // The arc's cameras look at the origin from +z, so a direction toward -z
    // is ahead of all of them.
    let far = Truth {
        xyz: bearing,
        w: 0.0,
    };
    let specs = vec![
        Spec {
            truth: far,
            images: (0..10).collect(),
            mismatched: vec![1, 4, 7],
            noise_px: 0.0,
        },
        Spec {
            truth: far,
            images: (0..10).collect(),
            mismatched: vec![0, 5],
            noise_px: 0.0,
        },
    ];
    let scene = Scene::new(&views, &specs);
    // Track 0 is marked a direction; track 1 is free, and the floor makes its
    // parallel rays a bearing.
    let marks = [true, false];
    let rules = PointRules {
        floor_rad: Some(1e-4),
        ..consensus_rules()
    };
    let out = scene.solve(Some(&marks), rules);
    assert_eq!(out.verdicts, vec![PointVerdict::Marked, PointVerdict::Thin]);
    for p in 0..2 {
        assert_eq!(out.xyzw[p][3], 0.0);
        assert!(distance(out.xyzw[p], bearing) < 1e-12, "track {p}");
    }
    assert_eq!(out.disagreeing, scene.mismatched);
    // Over every observation the mismatches turn the marked bearing and widen
    // the free track's rays past the floor, so it is placed somewhere.
    let every = scene.solve(
        Some(&marks),
        PointRules {
            fit: PointFit::AllObservations,
            ..rules
        },
    );
    assert!(distance(every.xyzw[0], bearing) > 1e-3);
    assert_ne!(every.verdicts[1], PointVerdict::Thin);
}

#[test]
fn a_ranged_track_keeps_its_distance_and_reads_the_agreeing_observations() {
    let views = arc(10);
    let truth = point(5);
    let origin = views[0].1;
    let r = (truth.xyz - origin).norm();
    let specs = vec![
        Spec {
            truth,
            images: (0..10).collect(),
            mismatched: vec![2, 3, 8],
            noise_px: 0.0,
        },
        // Ranged at infinity: a direction, searched over bearings.
        Spec {
            truth: Truth {
                xyz: Vector3::new(-0.1, 0.05, -1.0).normalize(),
                w: 0.0,
            },
            images: (0..10).collect(),
            mismatched: vec![6],
            noise_px: 0.0,
        },
    ];
    let scene = Scene::new(&views, &specs);
    let distances = [
        PointDistance {
            distance: r,
            origin: [origin.x, origin.y, origin.z],
        },
        PointDistance {
            distance: f64::INFINITY,
            origin: [f64::NAN; 3],
        },
    ];
    let rules = PointRules {
        distance: Some(&distances),
        ..consensus_rules()
    };
    let out = scene.solve(None, rules);
    assert_eq!(
        out.verdicts,
        vec![PointVerdict::Ranged, PointVerdict::Ranged]
    );
    let x = Vector3::new(out.xyzw[0][0], out.xyzw[0][1], out.xyzw[0][2]);
    assert!(((x - origin).norm() - r).abs() < 1e-9 * r);
    assert!(distance(out.xyzw[0], truth.xyz) < 1e-6);
    assert_eq!(out.xyzw[1][3], 0.0);
    assert!(distance(out.xyzw[1], specs[1].truth.xyz) < 1e-12);
    assert_eq!(out.disagreeing, scene.mismatched);
    let every = scene.solve(
        None,
        PointRules {
            fit: PointFit::AllObservations,
            ..rules
        },
    );
    assert!(distance(every.xyzw[0], truth.xyz) > 1e-3);
    assert!(distance(every.xyzw[1], specs[1].truth.xyz) > 1e-3);
}

#[test]
fn every_rule_reads_the_agreeing_observations() {
    // The bar reads the median residual: with four of ten mismatched, the
    // median over every observation is the solve's error, and over the six
    // that agree it is the noise.
    let views = arc(10);
    let specs: Vec<Spec> = (0..6)
        .map(|p| Spec {
            truth: point(p),
            images: (0..10).collect(),
            mismatched: pick(p, 10, 4),
            noise_px: 0.2,
        })
        .collect();
    let scene = Scene::new(&views, &specs);
    let bar = PointRules {
        bar_px: Some(1.0),
        cheirality: true,
        prune_behind: true,
        ..Default::default()
    };
    let every = scene.solve(None, bar);
    assert!(every.verdicts.iter().all(|&v| v == PointVerdict::OverBar));
    let agreed = scene.solve(
        None,
        PointRules {
            fit: consensus(),
            ..bar
        },
    );
    assert!(agreed.verdicts.iter().all(|&v| v == PointVerdict::Finite));
    assert_eq!(agreed.disagreeing, scene.mismatched);
}

/// Long tracks, sampled rather than tried pair by pair, and short ones.
fn mixed_lengths() -> (Vec<Spec>, Scene) {
    let views = arc(32);
    let specs: Vec<Spec> = (0..24)
        .map(|p| {
            let images: Vec<usize> = if p % 2 == 0 {
                (0..32).filter(|i| (i + p) % 11 != 0).collect()
            } else {
                (0..8).map(|i| (i * 4 + p) % 32).collect()
            };
            let n = images.len();
            let bad = (n * 3) / 10;
            let mismatched = pick(p, n, bad).into_iter().map(|k| images[k]).collect();
            Spec {
                truth: point(p),
                images,
                mismatched,
                noise_px: 0.3,
            }
        })
        .collect();
    let scene = Scene::new(&views, &specs);
    (specs, scene)
}

#[test]
fn long_tracks_are_sampled_and_still_recovered() {
    let (specs, scene) = mixed_lengths();
    assert!(specs
        .iter()
        .any(|s| s.images.len() > CONSENSUS_EXHAUSTIVE_OBSERVATIONS));
    let out = scene.solve(None, consensus_rules());
    for (p, spec) in specs.iter().enumerate() {
        assert_eq!(out.verdicts[p], PointVerdict::Finite, "track {p}");
        assert!(distance(out.xyzw[p], spec.truth.xyz) < 5e-3, "track {p}");
    }
    assert_eq!(out.disagreeing, scene.mismatched);
}

#[test]
fn the_answer_depends_on_neither_the_thread_count_nor_the_track_order() {
    let (specs, scene) = mixed_lengths();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool")
            .install(|| scene.solve(None, consensus_rules()))
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(one, four);
    // A long track solved alone, as the first track of its own call, gets the
    // bits it got as one of many: its samples are seeded by its own
    // observations, not by its slot.
    let views = arc(32);
    for p in [0usize, 2, 4] {
        let alone = Scene::new(
            &views,
            &[Spec {
                truth: specs[p].truth,
                images: specs[p].images.clone(),
                mismatched: specs[p].mismatched.clone(),
                noise_px: specs[p].noise_px,
            }],
        );
        // The noise is salted by the track's index, so the lone track is
        // given the pixels the shared one has.
        let mut alone = alone;
        let rows: Vec<usize> = (0..scene.pt.len())
            .filter(|&k| scene.pt[k] == p as u32)
            .collect();
        alone.uv = rows
            .iter()
            .flat_map(|&k| [scene.uv[2 * k], scene.uv[2 * k + 1]])
            .collect();
        let out = alone.solve(None, consensus_rules());
        assert_eq!(out.xyzw[0].map(f64::to_bits), one.xyzw[p].map(f64::to_bits));
        let flags: Vec<bool> = rows.iter().map(|&k| one.disagreeing[k]).collect();
        assert_eq!(out.disagreeing, flags);
    }
}

#[test]
fn a_bound_that_is_not_finite_and_positive_is_refused() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = ConsensusOptions::new(bad).expect_err("refused");
        assert!(matches!(err, ConsensusOptionsError::Bound(b) if b.to_bits() == bad.to_bits()));
        assert!(err
            .to_string()
            .starts_with("the consensus bound must be a finite, positive number of pixels, got"));
    }
    let options = ConsensusOptions::new(2.5).expect("usable").with_seed(7);
    assert_eq!(options.bound_px(), 2.5);
    assert_eq!(options.seed(), 7);
    assert_eq!(ConsensusOptions::new(2.5).expect("usable").seed(), 0);
}

#[test]
fn the_ray_form_reads_every_observation_whatever_the_fit_says() {
    let (_, scene) = contaminated(0.0);
    // The rays of the observation arrays, through the same camera and poses.
    let cam = camera();
    let mut dirs = Vec::new();
    let mut centres = Vec::new();
    let mut offsets = vec![0usize];
    for p in 0..scene.n_tracks {
        for k in (0..scene.pt.len()).filter(|&k| scene.pt[k] == p as u32) {
            let i = scene.img[k] as usize;
            let q = &scene.q[4 * i..4 * i + 4];
            let r =
                UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(q[0], q[1], q[2], q[3]));
            let d = cam
                .pixel_to_ray(scene.uv[2 * k], scene.uv[2 * k + 1])
                .expect("a ray");
            let w = r.inverse() * Vector3::new(d[0], d[1], d[2]);
            let t = Vector3::new(scene.t[3 * i], scene.t[3 * i + 1], scene.t[3 * i + 2]);
            let c = -(r.inverse() * t);
            dirs.extend_from_slice(&[w.x, w.y, w.z]);
            centres.extend_from_slice(&[c.x, c.y, c.z]);
        }
        offsets.push(dirs.len() / 3);
    }
    let rays = RaySet {
        dirs: &dirs,
        centres: &centres,
        offsets: &offsets,
    };
    let every = triangulate_points_from_rays(rays, None, PointRules::default());
    let agreed = triangulate_points_from_rays(rays, None, consensus_rules());
    assert_eq!(agreed, every);
    assert!(agreed.disagreeing.iter().all(|&d| !d));
}

#[test]
fn the_named_observations_are_those_the_fit_over_the_rest_does_not_explain() {
    // Noise of up to two pixels a side against a three-pixel bound, so a
    // clean observation can lie past the bound from a place drawn from two
    // noisy rays and inside it from the fit over every agreeing ray, or the
    // other way round: the flags have to be read at the fit, not at the draw.
    let views = arc(10);
    let specs: Vec<Spec> = (0..60)
        .map(|p| Spec {
            truth: point(p),
            images: (0..10).collect(),
            mismatched: pick(p, 10, 2),
            noise_px: 2.0,
        })
        .collect();
    let scene = Scene::new(&views, &specs);
    let out = scene.solve(None, consensus_rules());
    let cam = camera();
    let mut near_the_bound = 0;
    for p in 0..specs.len() {
        assert_eq!(out.verdicts[p], PointVerdict::Finite, "track {p}");
        let x = Vector3::new(out.xyzw[p][0], out.xyzw[p][1], out.xyzw[p][2]);
        for k in (0..scene.pt.len()).filter(|&k| scene.pt[k] == p as u32) {
            let (r, c) = views[scene.img[k] as usize];
            let local = r * (x - c);
            let (u, v) = cam
                .ray_to_pixel([local.x, local.y, local.z])
                .expect("projects");
            let residual = (u - scene.uv[2 * k]).hypot(v - scene.uv[2 * k + 1]);
            if (residual - BOUND_PX).abs() < 1.0 {
                near_the_bound += 1;
            }
            assert_eq!(
                out.disagreeing[k],
                residual > BOUND_PX,
                "track {p}, observation {k}: {residual} px"
            );
        }
    }
    // The input has to put observations near the bound for the test to read
    // anything there.
    assert!(near_the_bound >= 10, "{near_the_bound}");
}

#[test]
fn a_long_tracks_samples_are_seeded_by_its_own_observations() {
    let (_, scene) = mixed_lengths();
    let obs = scene.obs();
    let rows: Vec<usize> = (0..scene.pt.len()).filter(|&k| scene.pt[k] == 0).collect();
    let track = |slot: usize, rows: &[usize]| {
        let mut t = super::super::Track::open(slot, false, None);
        t.rows = rows.to_vec();
        t
    };
    let seed = |t: &super::super::Track, s: u64| super::track_seed(t, obs, s);
    // The same observations at another slot draw the same stream.
    assert_eq!(seed(&track(0, &rows), 0), seed(&track(17, &rows), 0));
    // Another seed, or one observation fewer, draws another.
    assert_ne!(seed(&track(0, &rows), 0), seed(&track(0, &rows), 1));
    assert_ne!(seed(&track(0, &rows), 0), seed(&track(0, &rows[1..]), 0));
}

#[test]
fn a_ranged_track_is_searched_at_the_callers_distance() {
    // The places a ranged track's consensus is searched over lie at the
    // caller's distance, so an observation agrees only with a place at that
    // distance. Ranged half as far again as its truth from camera 0, no place
    // at that distance explains a majority of its observations, though the
    // observations themselves agree on the truth; ranged a fifth of a percent
    // off, the clean observations still agree within the bound, and the
    // mismatched ones are named.
    let views = arc(10);
    let truth = point(5);
    let origin = views[0].1;
    let r = (truth.xyz - origin).norm();
    let specs = vec![Spec {
        truth,
        images: (0..10).collect(),
        mismatched: vec![2, 3, 8],
        noise_px: 0.0,
    }];
    let scene = Scene::new(&views, &specs);
    let solve_at = |distance: f64| {
        let distances = [PointDistance {
            distance,
            origin: [origin.x, origin.y, origin.z],
        }];
        scene.solve(
            None,
            PointRules {
                distance: Some(&distances),
                ..consensus_rules()
            },
        )
    };

    let wrong = solve_at(1.5 * r);
    assert_eq!(wrong.verdicts, vec![PointVerdict::NoConsensus]);
    assert!(wrong.xyzw[0].iter().all(|c| c.is_nan()));
    assert!(wrong.disagreeing.iter().all(|&d| !d));
    assert_eq!(wrong.census.disagreeing_obs, 0);

    let near = solve_at(1.002 * r);
    assert_eq!(near.verdicts, vec![PointVerdict::Ranged]);
    let x = Vector3::new(near.xyzw[0][0], near.xyzw[0][1], near.xyzw[0][2]);
    assert!(((x - origin).norm() - 1.002 * r).abs() < 1e-9 * r);
    assert_eq!(near.disagreeing, scene.mismatched);
}
