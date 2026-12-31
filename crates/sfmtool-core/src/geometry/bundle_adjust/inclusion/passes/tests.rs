// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The passes on small synthetic scenes whose poses and points are known: a
//! stuck image one solve leaves stuck is brought back, a gross outlier
//! image does not drag the rest, injected mismatches are set aside and kept
//! out, a misplaced point is re-triangulated and re-admitted, a converged
//! scene is left where it is, the passes do not settle before the last loss
//! scale or while σ falls, an image whose kept pose did not free it is not
//! resected again, the caller's exclusions and protected observations are
//! honoured, each way the passes end, cancellation, determinism and the
//! refusals; `consensus_start` holds the consensus start's own, and
//! `set_aside_floor` the set-aside floor's.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;
use crate::camera::CameraModel;
use crate::geometry::bundle_adjust::{StuckResectionEnd, DEFAULT_PROTECTED_LOSS_SCALE};
use crate::geometry::rotation_only::test_scenes::similarity_residuals;
use crate::progress::Event;

mod consensus_start;
mod set_aside_floor;
mod set_aside_poses;

/// Deterministic pseudo-random in [-1, 1] from an index.
fn jitter(i: usize, salt: u64) -> f64 {
    let mut z = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ salt;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z ^= z >> 27;
    ((z % 20001) as f64 / 10000.0) - 1.0
}

/// The per-axis noise on every pixel, uniform in `±NOISE_PX`: a per-axis σ
/// of about 0.17 px.
const NOISE_PX: f64 = 0.3;
const N_IMG: usize = 10;
const N_FINITE: usize = 150;
const N_DIRECTIONS: usize = 10;

fn simple_pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 500.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    }
}

/// Ten images on an arc about a cloud of 150 points, with 10 points at
/// infinity ahead of them, every point observed wherever it projects into the
/// image, with noise. `truth_*` hold the poses and points the pixels were
/// projected from; the state arrays start there.
#[derive(Clone)]
struct Scene {
    cam: CameraIntrinsics,
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    points: Vec<[f64; 3]>,
    at_infinity: Vec<bool>,
    uv: Vec<[f64; 2]>,
    obs_img: Vec<u32>,
    obs_pt: Vec<u32>,
    truth_quats: Vec<UnitQuaternion<f64>>,
    truth_trans: Vec<Vector3<f64>>,
    truth_points: Vec<[f64; 3]>,
}

impl Scene {
    fn new() -> Self {
        let cam = simple_pinhole();
        let mut quats = Vec::new();
        let mut trans = Vec::new();
        for i in 0..N_IMG {
            let ang = 0.12 * (i as f64 - (N_IMG as f64 - 1.0) / 2.0);
            let centre = Vector3::new(7.0 * ang.sin(), 0.4 * jitter(i, 1), 7.0 * ang.cos());
            let r = UnitQuaternion::face_towards(&centre, &Vector3::y()).inverse();
            quats.push(r);
            trans.push(-(r * centre));
        }
        let mut points = Vec::new();
        let mut at_infinity = Vec::new();
        for p in 0..N_FINITE {
            points.push([1.6 * jitter(p, 2), 1.2 * jitter(p, 3), 1.2 * jitter(p, 4)]);
            at_infinity.push(false);
        }
        for p in 0..N_DIRECTIONS {
            // Ahead of the cameras, which look along −z.
            let d = Vector3::new(0.3 * jitter(p, 5), 0.2 * jitter(p, 6), -1.0).normalize();
            points.push([d.x, d.y, d.z]);
            at_infinity.push(true);
        }
        let mut s = Scene {
            cam,
            quats: quats.clone(),
            trans: trans.clone(),
            points: points.clone(),
            at_infinity,
            uv: Vec::new(),
            obs_img: Vec::new(),
            obs_pt: Vec::new(),
            truth_quats: quats,
            truth_trans: trans,
            truth_points: points,
        };
        for p in 0..s.points.len() {
            for i in 0..N_IMG {
                let Some([u, v]) = s.project(i, p) else {
                    continue;
                };
                let o = s.uv.len();
                s.uv.push([u + NOISE_PX * jitter(o, 7), v + NOISE_PX * jitter(o, 8)]);
                s.obs_img.push(i as u32);
                s.obs_pt.push(p as u32);
            }
        }
        s
    }

    /// Point `p` through image `i` at the true pose, where it lands in the
    /// image in front of the camera.
    fn project(&self, i: usize, p: usize) -> Option<[f64; 2]> {
        let x = Vector3::from(self.truth_points[p]);
        let c = if self.at_infinity[p] {
            self.truth_quats[i] * x
        } else {
            self.truth_quats[i] * x + self.truth_trans[i]
        };
        if c.z >= -0.5 && !self.at_infinity[p] {
            return None;
        }
        let (u, v) = self.cam.ray_to_pixel([c.x, c.y, c.z])?;
        ((0.0..640.0).contains(&u) && (0.0..480.0).contains(&v)).then_some([u, v])
    }

    /// Every image but the first moved by up to 0.3° and 0.02 scene units,
    /// every finite point by up to 0.01.
    fn perturb(&mut self) {
        for i in 1..N_IMG {
            let d = Vector3::new(jitter(i, 11), jitter(i, 12), jitter(i, 13)) * 0.3f64.to_radians();
            self.quats[i] = UnitQuaternion::from_scaled_axis(d) * self.quats[i];
            self.trans[i] += Vector3::new(jitter(i, 14), jitter(i, 15), jitter(i, 16)) * 0.02;
        }
        for p in 0..N_FINITE {
            for c in 0..3 {
                self.points[p][c] += 0.01 * jitter(p, 20 + c as u64);
            }
        }
    }

    /// Image `i` moved 20° and about 1.4 scene units off its true pose.
    fn displace(&mut self, i: usize) {
        let turn = UnitQuaternion::from_scaled_axis(
            Vector3::new(0.6, -0.5, 0.62).normalize() * 20f64.to_radians(),
        );
        self.quats[i] = turn * self.quats[i];
        self.trans[i] += Vector3::new(1.0, -0.6, 0.8);
    }

    fn rows_of_image(&self, i: usize) -> Vec<usize> {
        (0..self.uv.len())
            .filter(|&o| self.obs_img[o] as usize == i)
            .collect()
    }

    fn everything(&self) -> Inclusion {
        Inclusion::everything(self.uv.len(), self.points.len(), N_IMG)
    }

    /// The largest angle, in degrees, between an image's rotation relative to
    /// image 0 and its true one, over the images in `images`: free of the
    /// gauge's rotation.
    fn rotation_error_deg(&self, images: impl Iterator<Item = usize>) -> f64 {
        images
            .map(|i| {
                let est = self.quats[i] * self.quats[0].inverse();
                let truth = self.truth_quats[i] * self.truth_quats[0].inverse();
                (est * truth.inverse()).angle().to_degrees()
            })
            .fold(0.0, f64::max)
    }
}

/// The passes on `s` from its state, with `inclusion`, `options`, a
/// `protected` mask and `progress`.
fn passes_with(
    s: &mut Scene,
    inclusion: Inclusion,
    protected: Option<&[bool]>,
    options: &AdjustmentPassesOptions,
    progress: &Progress<'_>,
) -> Result<AdjustmentPasses, AdjustmentPassesError> {
    let cam = s.cam.clone();
    bundle_adjust_in_passes(
        &BaCameras::shared(&cam, N_IMG),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(&s.at_infinity),
        None,
        FreePointPolicy::default(),
        protected,
        DEFAULT_PROTECTED_LOSS_SCALE,
        None,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        inclusion,
        options,
        progress,
    )
}

/// The passes at the default settings from every observation included, with
/// nothing protected.
fn passes(s: &mut Scene) -> AdjustmentPasses {
    let inclusion = s.everything();
    passes_with(
        s,
        inclusion,
        None,
        &AdjustmentPassesOptions::default(),
        &Progress::none(),
    )
    .unwrap()
}

/// The passes at the default settings but with the consensus start off,
/// from every observation included: what the decision steps do on their
/// own, which the consensus start would otherwise do before them.
fn passes_without_consensus_start(s: &mut Scene) -> AdjustmentPasses {
    let inclusion = s.everything();
    passes_with(
        s,
        inclusion,
        None,
        &AdjustmentPassesOptions {
            consensus_start: false,
            ..AdjustmentPassesOptions::default()
        },
        &Progress::none(),
    )
    .unwrap()
}

/// One plain solve over every observation of `s` from its state, at the
/// noise level `sigma_px` and with `options`.
fn one_solve(s: &mut Scene, sigma_px: f64, options: &BundleSolveOptions) {
    let cam = s.cam.clone();
    bundle_adjust_solve(
        &BaCameras::shared(&cam, N_IMG),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(&s.at_infinity),
        &vec![true; s.uv.len()],
        sigma_px,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        None,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        options,
        &Progress::none(),
    )
    .unwrap();
}

/// The largest angle, in degrees, between an image's rotation relative to
/// image 0 in `a` and in `b`: how far two solves of one scene are apart, free
/// of the gauge's rotation.
fn rotation_gap_deg(a: &Scene, b: &Scene) -> f64 {
    (0..N_IMG)
        .map(|i| {
            let ra = a.quats[i] * a.quats[0].inverse();
            let rb = b.quats[i] * b.quats[0].inverse();
            (ra * rb.inverse()).angle().to_degrees()
        })
        .fold(0.0, f64::max)
}

/// The scene solved by the passes from its true state: the answer its noisy
/// pixels give, which the other starts are compared with.
fn solved_from_truth() -> Scene {
    let mut s = Scene::new();
    passes(&mut s);
    s
}

/// `a` and `b` hold the same poses and finite points bit for bit, and the
/// same directions to within the rounding of normalizing a unit vector again,
/// which the solve does to every direction it is handed.
fn assert_same_up_to_direction_rounding(a: &Scene, b: &Scene) {
    for i in 0..N_IMG {
        assert_eq!(
            a.quats[i].coords.map(f64::to_bits),
            b.quats[i].coords.map(f64::to_bits)
        );
        assert_eq!(a.trans[i].map(f64::to_bits), b.trans[i].map(f64::to_bits));
    }
    for p in 0..a.points.len() {
        if a.at_infinity[p] {
            let gap = (Vector3::from(a.points[p]) - Vector3::from(b.points[p])).norm();
            assert!(gap < 1e-15, "{gap}");
        } else {
            assert_eq!(a.points[p].map(f64::to_bits), b.points[p].map(f64::to_bits));
        }
    }
}

fn bits(s: &Scene) -> Vec<u64> {
    let mut out = Vec::new();
    for (q, t) in s.quats.iter().zip(&s.trans) {
        out.extend(q.coords.iter().map(|c| c.to_bits()));
        out.extend(t.iter().map(|c| c.to_bits()));
    }
    for p in &s.points {
        out.extend(p.iter().map(|c| c.to_bits()));
    }
    out
}

/// An image 20° and 1.4 scene units off, which the first pass's solve on its
/// own (its loss scale and guard at the first pass's σ) leaves where it was,
/// since the guard sets aside every observation of it, is classed stuck by
/// the first pass, resected by the second and solved with the rest, and the
/// passes settle on the answer the scene gives from its true state.
#[test]
fn a_stuck_image_one_solve_leaves_stuck_is_brought_back() {
    let mut start = Scene::new();
    start.perturb();
    start.displace(4);

    let mut s = start.clone();
    let out = passes(&mut s);

    let mut once = start.clone();
    one_solve(
        &mut once,
        out.passes[0].solve_sigma_px,
        &BundleSolveOptions {
            guard_sigmas: AdjustmentPassesOptions::default().guard_sigmas,
            ..BundleSolveOptions::new(DEFAULT_PASS_LOSS_SCALE_SIGMAS[0])
        },
    );
    assert!(
        once.rotation_error_deg(4..5) > 19.0,
        "{}",
        once.rotation_error_deg(4..5)
    );

    assert_eq!(out.end, PassesEnd::Settled);
    assert_eq!(out.passes[0].stuck, [4]);
    assert!(out.passes[0].resected.is_empty());
    let resected = &out.passes[1].resected;
    assert_eq!(resected.len(), 1);
    assert_eq!(
        (resected[0].image, resected[0].end),
        (4, StuckResectionEnd::Kept)
    );
    assert!(out.passes[1].stuck.is_empty());
    assert_eq!(out.passes.len(), 3);
    assert!(out
        .inclusion
        .images
        .iter()
        .all(|&c| c == ImageClass::Fitting));
    // The answer is the one the scene gives from its true state.
    let truth = solved_from_truth();
    assert!(
        rotation_gap_deg(&s, &truth) < 0.005,
        "{}",
        rotation_gap_deg(&s, &truth)
    );
    assert!(s.rotation_error_deg(4..5) < 0.05);
}

/// One image whose every observation is a random pixel is stuck, and its
/// resection finds no pose; the guard keeps its observations out of every
/// solve after the first, so the other images end where the scene's other
/// observations put them. One solve over every observation lets the image
/// drag them by more than a third of a degree.
#[test]
fn a_gross_outlier_image_does_not_drag_the_rest() {
    let mut start = Scene::new();
    start.perturb();
    for o in start.rows_of_image(6) {
        start.uv[o] = [320.0 + 300.0 * jitter(o, 90), 240.0 + 230.0 * jitter(o, 91)];
    }
    let others = || (0..N_IMG).filter(|&i| i != 6);

    let mut s = start.clone();
    let out = passes(&mut s);
    assert_eq!(out.end, PassesEnd::Settled);
    let last = out.passes.last().unwrap();
    assert_eq!(last.stuck, [6]);
    assert!(out
        .passes
        .iter()
        .all(|p| p.resected.iter().all(|r| !r.kept())));
    assert!(out.passes[1..].iter().all(|p| p.resected.len() == 1));
    // The steps leave a stuck image's observations in; the guard keeps them
    // out of the solve.
    let rows = start.rows_of_image(6);
    assert!(rows
        .iter()
        .all(|&o| out.inclusion.observations[o] == ObservationInclusion::Included));
    let kept = &out
        .solve
        .as_ref()
        .unwrap()
        .final_round
        .as_ref()
        .unwrap()
        .kept;
    let solved = rows.iter().filter(|o| kept.contains(o)).count();
    assert!(solved * 10 < rows.len(), "{solved} of {}", rows.len());
    assert!(
        s.rotation_error_deg(others()) < 0.06,
        "{}",
        s.rotation_error_deg(others())
    );

    // One solve over everything, at the last pass's loss scale.
    let mut everything = start.clone();
    one_solve(
        &mut everything,
        last.solve_sigma_px,
        &BundleSolveOptions::new(8.0),
    );
    assert!(everything.rotation_error_deg(others()) > 0.3);
}

/// Twenty-five observations moved 12 px, one of them of a point at infinity,
/// are set aside by the first pass and stay out: the passes end with exactly
/// those set aside and every other observation included, on the answer the
/// passes give from the true state with those observations excluded. The
/// consensus start is off: this is the mismatch test.

#[test]
fn injected_mismatches_are_set_aside_and_kept_out() {
    let mut start = Scene::new();
    start.perturb();
    let direction_row = (0..start.uv.len())
        .find(|&o| start.at_infinity[start.obs_pt[o] as usize])
        .unwrap();
    let mut victims: Vec<usize> = (0..24).map(|j| 7 + 61 * j).collect();
    victims.push(direction_row);
    victims.sort_unstable();
    for (j, &o) in victims.iter().enumerate() {
        let a = 0.7 * j as f64;
        start.uv[o][0] += 12.0 * a.cos();
        start.uv[o][1] += 12.0 * a.sin();
    }
    let mut s = start.clone();
    let out = passes_without_consensus_start(&mut s);
    assert_eq!(out.end, PassesEnd::Settled);
    let set_aside: Vec<usize> = (0..s.uv.len())
        .filter(|&o| out.inclusion.observations[o] != ObservationInclusion::Included)
        .collect();
    assert_eq!(set_aside, victims);
    assert!(victims
        .iter()
        .all(|&o| out.inclusion.observations[o] == ObservationInclusion::Mismatch));
    assert!(out
        .inclusion
        .points
        .iter()
        .all(|&p| p == PointInclusion::Included));
    // Set aside by the first pass, and none re-admitted after.
    assert!(victims.iter().all(|o| out.passes[0].set_aside.contains(o)));
    assert!(out
        .passes
        .iter()
        .all(|p| p.readmitted.iter().all(|o| !victims.contains(o))));
    let mut clean = Scene::new();
    let mut without = clean.everything();
    for &o in &victims {
        without.observations[o] = ObservationInclusion::Excluded;
    }
    passes_with(
        &mut clean,
        without,
        None,
        &AdjustmentPassesOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    let gap = rotation_gap_deg(&s, &clean);
    assert!(gap < 0.001, "{gap}");
}

/// A point moved 2 scene units off at the start has every observation over
/// the guard: it is not solved, the first pass sets aside its observations
/// and the point, and the next pass re-triangulates it from them, re-admits
/// it, and the last solves it where its pixels put it, up to the similarity
/// that no observation reads. The consensus start, which would place it again
/// before the first solve, is off.
#[test]
fn a_misplaced_point_is_re_triangulated_and_re_admitted() {
    let victim = 10;
    let mut s = Scene::new();
    s.perturb();
    s.points[victim][0] += 2.0;
    let out = passes_without_consensus_start(&mut s);
    assert_eq!(out.end, PassesEnd::Settled);
    assert!(out.passes[0].points_set_aside.contains(&victim));
    let back = out
        .passes
        .iter()
        .position(|p| p.retriangulated.contains(&victim))
        .unwrap();
    assert!(out.passes[back].points_readmitted.contains(&victim));
    assert_eq!(out.inclusion.points[victim], PointInclusion::Included);
    assert!((0..s.uv.len())
        .filter(|&o| s.obs_pt[o] as usize == victim)
        .all(|o| out.inclusion.observations[o] == ObservationInclusion::Included));
    let finite = |s: &Scene| {
        s.points[..N_FINITE]
            .iter()
            .map(|&x| x.into())
            .collect::<Vec<_>>()
    };
    let (gaps, _) = similarity_residuals(&finite(&s), &finite(&solved_from_truth()));
    assert!(gaps[victim] < 1e-5, "{}", gaps[victim]);
}

/// The re-triangulation moves only the set-aside points, each from its
/// observations in fitting images, and leaves a point it cannot place where
/// it was.
#[test]
fn the_re_triangulation_moves_only_set_aside_points() {
    let s = Scene::new();
    let mut points = s.points.clone();
    for p in [3, 4, 5] {
        points[p][1] += 1.0;
    }
    let start = points.clone();
    let cams = [s.cam.clone()];
    let intrinsics = ImageIntrinsicsList::new(&cams, vec![0u32; N_IMG], &[], &[]);
    let retriangulate = |points: &mut Vec<[f64; 3]>, inclusion: &Inclusion| {
        let mut is_dir = s.at_infinity.clone();
        let moved = retriangulate_set_aside(
            &intrinsics,
            &s.quats,
            &s.trans,
            points,
            &mut is_dir,
            &s.uv,
            &s.obs_img,
            &s.obs_pt,
            &Constraints::all_free(start.len()),
            inclusion,
            &set_aside_points(inclusion),
            Some(1.0),
            2,
            &Progress::none(),
        );
        assert_eq!(is_dir, s.at_infinity);
        moved
    };
    // Points 3 and 5 set aside, 4 in the solve: 3 and 5 are placed, 4 is not
    // moved.
    let mut inclusion = s.everything();
    inclusion.points[3] = PointInclusion::Inconsistent;
    inclusion.points[5] = PointInclusion::Inconsistent;
    let moved = retriangulate(&mut points, &inclusion);
    assert_eq!(moved, [3, 5]);
    for p in [3, 5] {
        let gap = (Vector3::from(points[p]) - Vector3::from(s.truth_points[p])).norm();
        assert!(gap < 0.01, "{gap}");
    }
    for p in (0..points.len()).filter(|&p| p != 3 && p != 5) {
        assert_eq!(points[p].map(f64::to_bits), start[p].map(f64::to_bits));
    }

    // Every image but one that sees point 3 stuck: one observation in a
    // fitting image cannot place it, and it keeps its row.
    let mut points = start.clone();
    let mut inclusion = s.everything();
    inclusion.points[3] = PointInclusion::Inconsistent;
    let images_of_3: Vec<usize> = (0..s.uv.len())
        .filter(|&o| s.obs_pt[o] == 3)
        .map(|o| s.obs_img[o] as usize)
        .collect();
    assert!(images_of_3.len() >= 3);
    for &i in &images_of_3[1..] {
        inclusion.images[i] = ImageClass::Stuck;
    }
    assert!(retriangulate(&mut points, &inclusion).is_empty());
    assert_eq!(points[3].map(f64::to_bits), start[3].map(f64::to_bits));
}

/// From the true state the passes settle on the pass that reads the last of
/// the three loss scales, set nothing aside, and move no image by more than
/// the noise does: the first two passes change nothing, and only the loss
/// scales hold them open.
#[test]
fn a_converged_scene_is_left_where_it_is() {
    let mut s = Scene::new();
    let out = passes(&mut s);
    assert_eq!(out.end, PassesEnd::Settled);
    assert_eq!(out.passes.len(), DEFAULT_PASS_LOSS_SCALE_SIGMAS.len());
    for p in &out.passes {
        assert!(p.set_aside.is_empty() && p.points_set_aside.is_empty() && p.stuck.is_empty());
        assert_eq!(p.changed_fraction, 0.0);
        assert!(p.largest_rotation_deg < 0.03, "{}", p.largest_rotation_deg);
        // σ measures the pixels' noise, uniform in ±0.3 px: a per-axis 0.17
        // px.
        let sigma = p.sigma_px.unwrap();
        assert!((0.15..0.20).contains(&sigma), "{sigma}");
    }
    assert_eq!(out.inclusion, s.everything());
}

/// The passes settle no sooner than the pass that reads the last loss scale,
/// and not while σ falls by more than `settled_sigma_fall` over a solve. From
/// a perturbed start with one loss scale, the first solve brings σ down from
/// the perturbation's to the noise's: the passes hold open for a second pass,
/// over which σ stays, and settle there. Letting σ fall by any amount, they
/// settle after the first. The consensus start, which would bring σ
/// down before the first solve, is off.
#[test]
fn the_passes_do_not_settle_before_the_last_loss_scale_or_while_sigma_falls() {
    let mut start = Scene::new();
    start.perturb();
    let one_scale = AdjustmentPassesOptions {
        loss_scale_sigmas: vec![8.0],
        consensus_start: false,
        ..AdjustmentPassesOptions::default()
    };
    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        start.everything(),
        None,
        &one_scale,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.end, PassesEnd::Settled);
    assert_eq!(out.passes.len(), 2);
    let fall = |p: &PassReport| 1.0 - p.sigma_px.unwrap() / p.solve_sigma_px;
    assert!(fall(&out.passes[0]) > 0.5, "{}", fall(&out.passes[0]));
    assert_eq!(out.passes[0].changed_fraction, 0.0);
    assert!(out.passes[0].stuck.is_empty() && out.passes[0].resected.is_empty());
    assert!(fall(&out.passes[1]) <= one_scale.settled_sigma_fall);

    let any_fall = AdjustmentPassesOptions {
        settled_sigma_fall: 1.0,
        ..one_scale.clone()
    };
    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        start.everything(),
        None,
        &any_fall,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.end, PassesEnd::Settled);
    assert_eq!(out.passes.len(), 1);

    // With the default three loss scales and σ free to fall, the same start
    // still runs to the third pass, the first to read the last scale.
    let three_scales = AdjustmentPassesOptions {
        settled_sigma_fall: 1.0,
        consensus_start: false,
        ..AdjustmentPassesOptions::default()
    };
    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        start.everything(),
        None,
        &three_scales,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.end, PassesEnd::Settled);
    assert_eq!(out.passes.len(), 3);
    assert!(out.passes.iter().all(|p| p.changed_fraction == 0.0));
}

/// An image whose kept pose the next solve leaves stuck is not resected
/// again. Half of a displaced image's observations of finite points are
/// scattered, so its true pose leaves it stuck; with a `keep_fraction` of
/// 0.3 the resection keeps that pose, the solve that follows leaves it
/// stuck, and the later passes report it not resected again rather than
/// resecting it from the same points on every pass. The image ends at its
/// true pose, and the other images where the scene puts them.
#[test]
fn an_image_whose_kept_pose_did_not_free_it_is_not_resected_again() {
    let mut start = Scene::new();
    start.perturb();
    for o in start.rows_of_image(4) {
        let p = start.obs_pt[o] as usize;
        if p < N_FINITE && p.is_multiple_of(2) {
            start.uv[o] = [320.0 + 300.0 * jitter(o, 92), 240.0 + 230.0 * jitter(o, 93)];
        }
    }
    start.displace(4);
    let options = AdjustmentPassesOptions {
        resection: StuckResectionOptions {
            keep_fraction: 0.3,
            ..StuckResectionOptions::default()
        },
        ..AdjustmentPassesOptions::default()
    };
    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        start.everything(),
        None,
        &options,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.passes[0].stuck, [4]);
    let resected = &out.passes[1].resected;
    assert_eq!(resected.len(), 1);
    assert_eq!(
        (resected[0].image, resected[0].end),
        (4, StuckResectionEnd::Kept)
    );
    assert!(
        resected[0].share_after() < 0.6,
        "{}",
        resected[0].share_after()
    );
    assert!(out.passes[1].not_resected_again.is_empty());
    assert_eq!(out.passes[1].stuck, [4]);
    for p in &out.passes[2..] {
        assert!(p.resected.is_empty());
        assert_eq!(p.not_resected_again, [4]);
        assert_eq!(p.stuck, [4]);
    }
    assert_eq!(out.end, PassesEnd::Settled);
    assert!(
        s.rotation_error_deg(4..5) < 0.1,
        "{}",
        s.rotation_error_deg(4..5)
    );
    let others = (0..N_IMG).filter(|&i| i != 4);
    assert!(
        s.rotation_error_deg(others.clone()) < 0.06,
        "{}",
        s.rotation_error_deg(others)
    );
}

/// An observation and a point the caller excluded are never solved over,
/// tested or re-triangulated, and keep their entries; a protected
/// observation moved off its point is never set aside, where the same
/// observation unprotected is.
#[test]
fn caller_exclusions_and_protected_observations_are_honoured() {
    let mut start = Scene::new();
    start.perturb();
    let excluded_obs = 100;
    start.uv[excluded_obs][0] += 40.0;
    let excluded_point = 20;
    start.points[excluded_point] = [50.0, 50.0, 50.0];
    let shielded = 300;
    start.uv[shielded][1] += 10.0;
    let mut inclusion = start.everything();
    inclusion.observations[excluded_obs] = ObservationInclusion::Excluded;
    inclusion.points[excluded_point] = PointInclusion::Excluded;
    let mut protected = vec![false; start.uv.len()];
    protected[shielded] = true;

    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        inclusion.clone(),
        Some(&protected),
        &AdjustmentPassesOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(
        out.inclusion.observations[excluded_obs],
        ObservationInclusion::Excluded
    );
    assert_eq!(
        out.inclusion.points[excluded_point],
        PointInclusion::Excluded
    );
    assert_eq!(
        s.points[excluded_point].map(f64::to_bits),
        start.points[excluded_point].map(f64::to_bits)
    );
    let kept = &out
        .solve
        .as_ref()
        .unwrap()
        .final_round
        .as_ref()
        .unwrap()
        .kept;
    assert!(!kept.contains(&excluded_obs));
    assert!(kept.iter().all(|&o| s.obs_pt[o] as usize != excluded_point));
    assert_eq!(
        out.inclusion.observations[shielded],
        ObservationInclusion::Included
    );
    assert!(kept.contains(&shielded));
    assert!(out
        .inclusion
        .points
        .iter()
        .enumerate()
        .all(|(p, &e)| p == excluded_point || e == PointInclusion::Included));

    // Unprotected, the same observation is set aside.
    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        inclusion,
        None,
        &AdjustmentPassesOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(
        out.inclusion.observations[shielded],
        ObservationInclusion::Mismatch
    );
}

/// With one pass and every decision step off, the call is one plain solve
/// over the inclusion at the noise level of the start, bit for bit.
#[test]
fn one_pass_with_the_steps_off_is_one_plain_solve() {
    let mut start = Scene::new();
    start.perturb();
    let options = AdjustmentPassesOptions {
        max_passes: 1,
        guard_sigmas: f64::INFINITY,
        classes: ImageClassOptions {
            stuck_fraction: 0.0,
            ..ImageClassOptions::default()
        },
        mismatch: MismatchOptions {
            set_aside_sigmas: f64::INFINITY,
            ..MismatchOptions::default()
        },
        tracks: TrackOptions {
            min_track: 0,
            ..TrackOptions::default()
        },
        ..AdjustmentPassesOptions::default()
    };
    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        start.everything(),
        None,
        &options,
        &Progress::none(),
    )
    .unwrap();
    // One pass that read the first of the three loss scales does not settle.
    assert_eq!(out.end, PassesEnd::PassLimit);
    assert_eq!(out.passes.len(), 1);

    let mut one = start.clone();
    let cams = [one.cam.clone()];
    let residuals = residuals_at(
        &cams,
        &[0; N_IMG],
        None,
        &[],
        &one.quats,
        &one.trans,
        &one.points,
        &one.at_infinity,
        &one.uv,
        &one.obs_img,
        &one.obs_pt,
    );
    let sigma = median_noise(
        &residuals,
        &one.obs_img,
        &one.obs_pt,
        &one.everything(),
        camera_keypoint_resolution_px(&one.cam).max(f64::from(f32::EPSILON)),
        &MedianNoiseOptions::default(),
    )
    .unwrap()
    .sigma_px
    .unwrap();
    assert_eq!(out.passes[0].solve_sigma_px.to_bits(), sigma.to_bits());
    let solved = bundle_adjust_solve(
        &BaCameras::shared(&cams[0], N_IMG),
        &mut one.quats,
        &mut one.trans,
        &mut one.points,
        &one.uv,
        &one.obs_img,
        &one.obs_pt,
        Some(&one.at_infinity),
        &vec![true; one.uv.len()],
        sigma,
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        None,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &options.solve_options(0),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(bits(&s), bits(&one));
    let a = out.solve.unwrap().residual_norms;
    assert_eq!(
        a.iter().map(|r| r.to_bits()).collect::<Vec<_>>(),
        solved
            .residual_norms
            .iter()
            .map(|r| r.to_bits())
            .collect::<Vec<_>>()
    );
}

/// The ways the passes end besides settling: at the pass limit with
/// decisions still changing, at a solve's degenerate exit, and with no
/// residual at the start to measure the first solve's noise over. The first
/// case has the consensus start off, which would set the moved observations
/// aside before the one pass.
#[test]
fn the_passes_end_at_the_limit_and_when_degenerate() {
    let mut start = Scene::new();
    start.perturb();
    for o in [5, 300, 900] {
        start.uv[o][0] += 15.0;
    }
    let mut s = start.clone();
    let one = AdjustmentPassesOptions {
        max_passes: 1,
        consensus_start: false,
        ..AdjustmentPassesOptions::default()
    };
    let out = passes_with(&mut s, start.everything(), None, &one, &Progress::none()).unwrap();
    assert_eq!(out.end, PassesEnd::PassLimit);
    assert_eq!(out.passes.len(), 1);
    assert!(out.passes[0].changed_fraction > one.settled_fraction);

    // The solve's degenerate exit: the state as it was handed in.
    let mut s = start.clone();
    let degenerate = AdjustmentPassesOptions {
        min_obs: 1_000_000,
        consensus_start: false,
        ..AdjustmentPassesOptions::default()
    };
    let out = passes_with(
        &mut s,
        start.everything(),
        None,
        &degenerate,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.end, PassesEnd::Degenerate);
    assert_eq!(out.passes.len(), 1);
    assert!(out.passes[0].sigma_px.is_none());
    assert!(out
        .solve
        .unwrap()
        .residual_norms
        .iter()
        .all(|r| r.is_infinite()));
    assert_same_up_to_direction_rounding(&s, &start);
    assert_eq!(out.inclusion, start.everything());

    // No residual to measure: every point without a position.
    let mut s = start.clone();
    s.points.fill([f64::NAN; 3]);
    let out = passes(&mut s);
    assert_eq!(out.end, PassesEnd::Degenerate);
    assert!(out.solve.is_none() && out.passes.is_empty());
}

/// A cancel before the call moves nothing and runs no solve; a cancel as the
/// second pass begins returns the first pass's state, as a call limited to
/// one pass does, with the second pass reported stopped.
#[test]
fn a_cancel_returns_the_state_reached() {
    let mut start = Scene::new();
    start.perturb();
    for o in [5, 300, 900] {
        start.uv[o][0] += 15.0;
    }
    let options = AdjustmentPassesOptions::default();

    let flag = AtomicBool::new(true);
    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        start.everything(),
        None,
        &options,
        &Progress::none().cancelled_by(&flag),
    )
    .unwrap();
    assert_eq!(out.end, PassesEnd::Stopped);
    assert!(out.solve.is_none() && out.passes.is_empty());
    assert_eq!(bits(&s), bits(&start));

    let flag = AtomicBool::new(false);
    let entered = std::sync::atomic::AtomicUsize::new(0);
    let sink = |e: Event<'_>| {
        if let Event::Enter { phase: "pass", .. } = e {
            if entered.fetch_add(1, Ordering::Relaxed) == 1 {
                flag.store(true, Ordering::Relaxed);
            }
        }
    };
    let mut s = start.clone();
    let out = passes_with(
        &mut s,
        start.everything(),
        None,
        &options,
        &Progress::to(&sink).cancelled_by(&flag),
    )
    .unwrap();
    assert_eq!(out.end, PassesEnd::Stopped);
    assert_eq!(out.passes.len(), 2);
    assert!(out.passes[1].round_end.is_none() && out.passes[1].sigma_px.is_none());

    let mut limited = start.clone();
    let one = AdjustmentPassesOptions {
        max_passes: 1,
        ..options.clone()
    };
    let out_one = passes_with(
        &mut limited,
        start.everything(),
        None,
        &one,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(bits(&s), bits(&limited));
    assert_eq!(out.inclusion, out_one.inclusion);
}

/// The same input gives the same answer, bit for bit, whatever the thread
/// count, the resection's parallel RANSAC included.
#[test]
fn the_passes_are_deterministic() {
    let mut start = Scene::new();
    start.perturb();
    start.displace(4);
    start.uv[300][0] += 15.0;
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut s = start.clone();
        let out = pool.install(|| passes(&mut s));
        (bits(&s), out.passes, out.inclusion, out.end)
    };
    let one = run(1);
    assert!(one
        .1
        .iter()
        .any(|p| p.resected.iter().any(StuckResection::kept)));
    assert_eq!(one, run(3));
}

/// Each refusal comes before anything moves.
#[test]
fn the_passes_refuse_bad_input() {
    let mut start = Scene::new();
    start.perturb();
    let refuse = |inclusion: Inclusion, options: AdjustmentPassesOptions| {
        let mut s = start.clone();
        let err = passes_with(&mut s, inclusion, None, &options, &Progress::none()).unwrap_err();
        assert_eq!(bits(&s), bits(&start));
        assert!(!err.to_string().is_empty());
        err
    };
    let ok = AdjustmentPassesOptions::default;
    let n_obs = start.uv.len();

    let mut short = start.everything();
    short.observations.pop();
    assert_eq!(
        refuse(short, ok()),
        AdjustmentPassesError::Inclusion(InclusionInputError::Length {
            array: "inclusion.observations",
            len: n_obs - 1,
            reference: "obs_img",
            expected: n_obs,
        })
    );
    let mut images = start.everything();
    images.images.push(ImageClass::Fitting);
    assert!(matches!(
        refuse(images, ok()),
        AdjustmentPassesError::Inclusion(InclusionInputError::Length {
            array: "inclusion.images",
            ..
        })
    ));
    let mut points = start.everything();
    points.points.pop();
    assert!(matches!(
        refuse(points, ok()),
        AdjustmentPassesError::Inclusion(InclusionInputError::Length {
            array: "inclusion.points",
            ..
        })
    ));
    // A spared mask one short, refused before the consensus start moves a
    // point.
    let mut s = start.clone();
    let cam = s.cam.clone();
    let err = bundle_adjust_in_passes(
        &BaCameras::shared(&cam, N_IMG),
        &mut s.quats,
        &mut s.trans,
        &mut s.points,
        &s.uv,
        &s.obs_img,
        &s.obs_pt,
        Some(&s.at_infinity),
        None,
        FreePointPolicy::default(),
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        Some(&vec![true; n_obs - 1]),
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        start.everything(),
        &ok(),
        &Progress::none(),
    )
    .unwrap_err();
    assert_eq!(bits(&s), bits(&start));
    assert_eq!(
        err,
        AdjustmentPassesError::Solve(BaInputError::Length {
            array: "guard_spared",
            len: n_obs - 1,
            reference: "obs_img",
            expected: n_obs,
        })
    );

    let setting = |e: AdjustmentPassesError| match e {
        AdjustmentPassesError::Setting { setting, .. } => setting,
        AdjustmentPassesError::Inclusion(InclusionInputError::Setting { setting, .. }) => setting,
        AdjustmentPassesError::Solve(BaInputError::SolveSetting { setting, .. }) => setting,
        AdjustmentPassesError::Solve(BaInputError::GuardSigmas { .. }) => "guard_sigmas",
        other => panic!("{other:?}"),
    };
    let cases: Vec<(AdjustmentPassesOptions, &str)> = vec![
        (
            AdjustmentPassesOptions {
                loss_scale_sigmas: Vec::new(),
                ..ok()
            },
            "loss_scale_sigmas",
        ),
        (
            AdjustmentPassesOptions {
                loss_scale_sigmas: vec![40.0, f64::NAN],
                ..ok()
            },
            "loss_scale_sigmas",
        ),
        (
            AdjustmentPassesOptions {
                guard_sigmas: 0.0,
                ..ok()
            },
            "guard_sigmas",
        ),
        (
            AdjustmentPassesOptions {
                max_passes: 0,
                ..ok()
            },
            "max_passes",
        ),
        (
            AdjustmentPassesOptions {
                set_aside_floor_fraction: -0.1,
                ..ok()
            },
            "set_aside_floor_fraction",
        ),
        (
            AdjustmentPassesOptions {
                set_aside_floor_fraction: f64::NAN,
                ..ok()
            },
            "set_aside_floor_fraction",
        ),
        (
            AdjustmentPassesOptions {
                settled_fraction: 1.5,
                ..ok()
            },
            "settled_fraction",
        ),
        (
            AdjustmentPassesOptions {
                settled_sigma_fall: -0.5,
                ..ok()
            },
            "settled_sigma_fall",
        ),
        (
            AdjustmentPassesOptions {
                resection: StuckResectionOptions {
                    keep_fraction: 2.0,
                    ..StuckResectionOptions::default()
                },
                ..ok()
            },
            "keep_fraction",
        ),
        (
            AdjustmentPassesOptions {
                classes: ImageClassOptions {
                    stuck_fraction: 0.7,
                    ..ImageClassOptions::default()
                },
                ..ok()
            },
            "leave_stuck_fraction",
        ),
        (
            AdjustmentPassesOptions {
                resection: StuckResectionOptions {
                    inlier_sigmas: f64::NAN,
                    ..StuckResectionOptions::default()
                },
                ..ok()
            },
            "inlier_sigmas",
        ),
        (
            AdjustmentPassesOptions {
                mismatch: MismatchOptions {
                    readmit_sigmas: 6.0,
                    ..MismatchOptions::default()
                },
                ..ok()
            },
            "readmit_sigmas",
        ),
        (
            AdjustmentPassesOptions {
                tracks: TrackOptions {
                    inlier_sigmas: 0.0,
                    ..TrackOptions::default()
                },
                ..ok()
            },
            "inlier_sigmas",
        ),
    ];
    for (options, name) in cases {
        assert_eq!(setting(refuse(start.everything(), options)), name);
    }

    // The solve's own refusal: an observation naming an image past the poses.
    let mut bad = start.clone();
    bad.obs_img[3] = 99;
    let err =
        passes_with(&mut bad, start.everything(), None, &ok(), &Progress::none()).unwrap_err();
    assert!(matches!(
        err,
        AdjustmentPassesError::Solve(BaInputError::ObservationImageOutOfRange { .. })
    ));
}
