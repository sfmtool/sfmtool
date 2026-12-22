// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use nalgebra::{Matrix3, Rotation3};

use super::*;
use crate::camera::CameraModel;
use crate::geometry::bundle_adjust::DEFAULT_SCHEDULE;
use crate::progress::Event;

/// Two errors are the same: the error holds the selection's, which has no
/// `PartialEq`, so they are compared as their `Debug` text.
macro_rules! assert_err {
    ($got:expr, $want:expr $(, $($arg:tt)+)?) => {
        assert_eq!(format!("{:?}", $got), format!("{:?}", $want) $(, $($arg)+)?)
    };
}

const W: u32 = 800;
const H: u32 = 800;
const F0: f64 = 700.0;

/// A deterministic generator, so the scene is the same bits on every run.
struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        lo + (hi - lo) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
    }
}

fn pinhole(f: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: f,
            principal_point_x: W as f64 / 2.0,
            principal_point_y: H as f64 / 2.0,
        },
        width: W,
        height: H,
        rolling_shutter: None,
    }
}

/// Six cameras on an arc looking at the origin, 60 points near it that every
/// camera sees, and 6 directions every camera sees, observed with a little
/// noise; the state is the truth with each pose and point moved a little.
#[derive(Clone)]
struct Scene {
    point_indexes: Vec<u32>,
    image_indexes: Vec<u32>,
    uv: Vec<[f64; 2]>,
    quaternions: Vec<UnitQuaternion<f64>>,
    translations: Vec<Vector3<f64>>,
    points: Vec<[f64; 3]>,
    at_infinity: Vec<bool>,
}

const N_IMG: usize = 6;
const N_NEAR: usize = 60;
const N_FAR: usize = 6;
const N_PT: usize = N_NEAR + N_FAR;

fn scene() -> Scene {
    let mut rng = Lcg(5);
    let cam = pinhole(F0);
    let mut quaternions = Vec::new();
    let mut translations = Vec::new();
    for i in 0..N_IMG {
        let th = -0.5 + i as f64 * 0.2;
        let c = Vector3::new(10.0 * th.sin(), rng.uniform(-0.5, 0.5), 10.0 * th.cos());
        let z_cam = c.normalize();
        let x_cam = Vector3::y().cross(&z_cam).normalize();
        let y_cam = z_cam.cross(&x_cam);
        let r = Matrix3::from_rows(&[x_cam.transpose(), y_cam.transpose(), z_cam.transpose()]);
        let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
        quaternions.push(q);
        translations.push(-(q * c));
    }
    let mut points = Vec::new();
    let mut at_infinity = Vec::new();
    for _ in 0..N_NEAR {
        points.push([
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
        ]);
        at_infinity.push(false);
    }
    for _ in 0..N_FAR {
        // A direction the cameras look along, within their field of view.
        let d = Vector3::new(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), -1.0).normalize();
        points.push([d.x, d.y, d.z]);
        at_infinity.push(true);
    }
    let mut point_indexes = Vec::new();
    let mut image_indexes = Vec::new();
    let mut uv = Vec::new();
    for (p, x) in points.iter().enumerate() {
        for i in 0..N_IMG {
            let x = Vector3::new(x[0], x[1], x[2]);
            let c = if at_infinity[p] {
                quaternions[i] * x
            } else {
                quaternions[i] * x + translations[i]
            };
            let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z]).expect("in view");
            point_indexes.push(p as u32);
            image_indexes.push(i as u32);
            uv.push([u + rng.uniform(-0.2, 0.2), v + rng.uniform(-0.2, 0.2)]);
        }
    }
    // Move the state off the truth, so that an adjustment has work to do.
    for t in translations.iter_mut().skip(1) {
        *t += Vector3::new(
            rng.uniform(-0.02, 0.02),
            rng.uniform(-0.02, 0.02),
            rng.uniform(-0.02, 0.02),
        );
    }
    for row in points.iter_mut().take(N_NEAR) {
        for x in row.iter_mut() {
            *x += rng.uniform(-0.02, 0.02);
        }
    }
    Scene {
        point_indexes,
        image_indexes,
        uv,
        quaternions,
        translations,
        points,
        at_infinity,
    }
}

/// A rank that takes the points in a fixed order that is not their index
/// order.
fn rank() -> PointOrder {
    PointOrder::Rank((0..N_PT).map(|p| ((p * 37) % N_PT) as f64).collect())
}

/// Caps that bind on the scene: 40 of the 66 points, 30 observations an
/// image, in five of the six images.
fn caps() -> PointSubsetOptions {
    let mut images = vec![true; N_IMG];
    images[5] = false;
    PointSubsetOptions {
        max_points: Some(40),
        max_observations_per_image: Some(30),
        min_observations_per_image: 0,
        min_track_length: 2,
        images: Some(images),
    }
}

/// Options with the crossing off, so a point keeps the representation the
/// scene gives it: the adjustment in passes, the default.
fn options() -> PointSubsetAdjustmentOptions<'static> {
    PointSubsetAdjustmentOptions {
        free_points: FreePointPolicy::NO_CROSS,
        ..PointSubsetAdjustmentOptions::default()
    }
}

/// [`options`] under the kernel's default schedule and a 2 px inlier bound.
fn scheduled() -> PointSubsetAdjustmentOptions<'static> {
    PointSubsetAdjustmentOptions {
        schedule: Some(&DEFAULT_SCHEDULE),
        inlier_px: 2.0,
        ..options()
    }
}

fn adjust(
    s: &mut Scene,
    camera: &CameraIntrinsics,
    candidates: Option<&[bool]>,
    order: &PointOrder,
    subset: &PointSubsetOptions,
    options: &PointSubsetAdjustmentOptions<'_>,
) -> Result<PointSubsetAdjustment, PointSubsetAdjustmentError> {
    bundle_adjust_point_subset(
        camera,
        &s.point_indexes,
        &s.image_indexes,
        &s.uv,
        candidates,
        &mut s.quaternions,
        &mut s.translations,
        &mut s.points,
        Some(&s.at_infinity),
        order,
        subset,
        options,
        &Progress::none(),
    )
}

fn state_bits(s: &Scene) -> Vec<u64> {
    s.quaternions
        .iter()
        .flat_map(|q| q.coords.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        .chain(
            s.translations
                .iter()
                .flat_map(|t| t.iter().map(|x| x.to_bits()).collect::<Vec<_>>()),
        )
        .chain(s.points.iter().flat_map(|p| p.map(f64::to_bits)))
        .collect()
}

/// The selection of the observations `rows` marks, per observation, by a
/// direct call of the point subset.
fn reference_selection(
    s: &Scene,
    rows: &[bool],
    order: &PointOrder,
    subset: &PointSubsetOptions,
) -> Vec<bool> {
    let idx: Vec<usize> = (0..rows.len()).filter(|&k| rows[k]).collect();
    let points: Vec<u32> = idx.iter().map(|&k| s.point_indexes[k]).collect();
    let images: Vec<u32> = idx.iter().map(|&k| s.image_indexes[k]).collect();
    let selection = select_point_subset_of_tracks(
        &PointSubsetTracks {
            point_indexes: &points,
            image_indexes: &images,
            point_count: N_PT,
            image_count: N_IMG,
            positions_xyzw: None,
        },
        order,
        subset,
        &Progress::none(),
    )
    .unwrap();
    let mut keep = vec![false; rows.len()];
    for (&k, &kept) in idx.iter().zip(&selection.keep_observation) {
        keep[k] = kept;
    }
    keep
}

/// The scene with every fifth point unplaced, and the candidates: every
/// observation but every seventh.
fn scene_with_unplaced_points() -> (Scene, Vec<bool>) {
    let mut s = scene();
    for p in (0..N_PT).step_by(5) {
        s.points[p] = [f64::NAN; 3];
    }
    let candidates: Vec<bool> = (0..s.uv.len()).map(|k| k % 7 != 0).collect();
    (s, candidates)
}

/// The rows the adjustment is given: the point subset of the placed
/// candidates.
fn given_rows(
    s: &Scene,
    candidates: &[bool],
    order: &PointOrder,
    subset: &PointSubsetOptions,
) -> Vec<bool> {
    let placed: Vec<bool> = (0..s.uv.len())
        .map(|k| candidates[k] && s.points[s.point_indexes[k] as usize][0].is_finite())
        .collect();
    reference_selection(s, &placed, order, subset)
}

/// The denominator: the reference selection's count over the candidates.
fn denominator(
    s: &Scene,
    candidates: &[bool],
    order: &PointOrder,
    subset: &PointSubsetOptions,
) -> usize {
    reference_selection(
        s,
        candidates,
        order,
        &PointSubsetOptions {
            min_track_length: 1,
            ..subset.clone()
        },
    )
    .iter()
    .filter(|&&k| k)
    .count()
}

/// Under an explicit schedule the function gives what its parts give when
/// called one after the other: the point subset of the placed candidates,
/// the kernel on those observations, the inliers among the kernel's
/// residuals, and the reference selection's size.
#[test]
fn under_a_schedule_the_adjustment_is_the_selection_then_the_kernel() {
    let (mut s, candidates) = scene_with_unplaced_points();
    let n_obs = s.uv.len();
    let cam = pinhole(F0);
    let (order, subset, opts) = (rank(), caps(), scheduled());

    let mut expected = s.clone();
    let keep = given_rows(&s, &candidates, &order, &subset);
    let rows: Vec<usize> = (0..n_obs).filter(|&k| keep[k]).collect();
    let ba = bundle_adjust(
        &BaCameras::shared(&cam, N_IMG),
        &mut expected.quaternions,
        &mut expected.translations,
        &mut expected.points,
        &rows.iter().map(|&k| s.uv[k]).collect::<Vec<_>>(),
        &rows.iter().map(|&k| s.image_indexes[k]).collect::<Vec<_>>(),
        &rows.iter().map(|&k| s.point_indexes[k]).collect::<Vec<_>>(),
        Some(&s.at_infinity),
        None,
        opts.free_points,
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        None,
        &DEFAULT_SCHEDULE,
        opts.max_iters,
        opts.min_track,
        opts.min_obs,
        &Progress::none(),
    )
    .unwrap();
    let denominator = denominator(&s, &candidates, &order, &subset);

    let start = s.clone();
    let before = state_bits(&s);
    let out = adjust(&mut s, &cam, Some(&candidates), &order, &subset, &opts).unwrap();

    // The caps bound the selection, and it leaves out image 5, the unplaced
    // points and the observations that are not candidates.
    assert_eq!(out.observation_in_adjustment, keep);
    let kept = rows.len();
    assert!(kept > 60 && kept <= 5 * 30, "{kept}");
    assert!(rows.iter().all(|&k| s.image_indexes[k] != 5));
    // The adjustment moved the state, to the bits of the kernel's own.
    assert_ne!(state_bits(&s), before);
    assert_eq!(state_bits(&s), state_bits(&expected));
    assert_eq!(out.camera, cam);
    let mut norms = vec![f64::INFINITY; n_obs];
    for (&k, &norm) in rows.iter().zip(&ba.residual_norms) {
        norms[k] = norm;
    }
    assert_eq!(
        out.residual_norms
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        norms.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    let inliers = ba.residual_norms.iter().filter(|&&r| r < 2.0).count();
    // With 0.2 px of noise nearly every adjusted observation is an inlier.
    assert!(inliers > kept * 9 / 10 && inliers <= kept, "{inliers}");
    assert_eq!(out.inlier_count, inliers);
    // The reference selection counts unplaced points' observations and
    // single-observation tracks, so it is larger than the adjustment's.
    assert!(denominator > kept, "{denominator} against {kept}");
    assert_eq!(out.inlier_denominator, denominator);
    assert_eq!(
        out.inlier_fraction.to_bits(),
        (inliers as f64 / denominator as f64).to_bits()
    );
    assert!(out.free_point_decision.is_none());
    assert_eq!(out.inlier_bound_px, Some(2.0));
    assert!(out.passes.is_none());

    // The bound is strict and is the caller's: at the median residual norm,
    // the observation that has it is not an inlier and half the others are.
    let mut sorted = ba.residual_norms.clone();
    sorted.sort_by(f64::total_cmp);
    let bound = sorted[kept / 2];
    let below = sorted.iter().filter(|&&r| r < bound).count();
    assert!(below > kept / 3 && below < sorted.iter().filter(|&&r| r <= bound).count());
    let mut again = start;
    let at_median = PointSubsetAdjustmentOptions {
        inlier_px: bound,
        ..opts
    };
    let out = adjust(
        &mut again,
        &cam,
        Some(&candidates),
        &order,
        &subset,
        &at_median,
    )
    .unwrap();
    assert_eq!(out.inlier_count, below);
}

/// By default the function gives what its parts give when called one after
/// the other: the point subset of the placed candidates, the adjustment in
/// passes on those observations with every point they do not name excluded,
/// every point out of the solve at the end unplaced, and the inliers within
/// the passes' inlier test at the noise level the adjusted state measures.
#[test]
fn the_adjustment_is_the_selection_then_the_passes() {
    let (mut s, mut candidates) = scene_with_unplaced_points();
    let n_obs = s.uv.len();
    // Point 1's observations are not candidates, so the adjustment does not
    // name it although it is placed.
    for (candidate, &p) in candidates.iter_mut().zip(&s.point_indexes) {
        if p == 1 {
            *candidate = false;
        }
    }
    // A gross mismatch in an image that otherwise fits, for the passes to
    // set aside.
    let mismatch = (0..n_obs)
        .find(|&k| candidates[k] && s.point_indexes[k] == 3 && s.image_indexes[k] == 2)
        .unwrap();
    s.uv[mismatch][0] += 40.0;
    let cam = pinhole(F0);
    let (order, subset, opts) = (rank(), caps(), options());

    let keep = given_rows(&s, &candidates, &order, &subset);
    assert!(keep[mismatch]);
    let rows: Vec<usize> = (0..n_obs).filter(|&k| keep[k]).collect();
    let obs_img: Vec<u32> = rows.iter().map(|&k| s.image_indexes[k]).collect();
    let obs_pt: Vec<u32> = rows.iter().map(|&k| s.point_indexes[k]).collect();
    let mut inclusion = Inclusion::everything(rows.len(), N_PT, N_IMG);
    for p in 0..N_PT {
        if !obs_pt.contains(&(p as u32)) {
            inclusion.points[p] = PointInclusion::Excluded;
        }
    }
    let mut expected = s.clone();
    let run = bundle_adjust_in_passes(
        &BaCameras::shared(&cam, N_IMG),
        &mut expected.quaternions,
        &mut expected.translations,
        &mut expected.points,
        &rows.iter().map(|&k| s.uv[k]).collect::<Vec<_>>(),
        &obs_img,
        &obs_pt,
        Some(&s.at_infinity),
        None,
        opts.free_points,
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
        inclusion,
        &opts.passes,
        &Progress::none(),
    )
    .unwrap();
    let solve = run.solve.as_ref().unwrap();
    let mut norms = solve.residual_norms.clone();
    for p in 0..N_PT {
        if run.inclusion.points[p] != PointInclusion::Included {
            expected.points[p] = [f64::NAN; 3];
        }
    }
    for (norm, &p) in norms.iter_mut().zip(&obs_pt) {
        if run.inclusion.points[p as usize] != PointInclusion::Included {
            *norm = f64::INFINITY;
        }
    }
    let sigma = median_noise(
        &norms,
        &obs_img,
        &obs_pt,
        &run.inclusion,
        camera_keypoint_resolution_px(&cam),
        &opts.passes.noise,
    )
    .unwrap()
    .sigma_px
    .unwrap();
    let bound = 5.0 * sigma;
    let in_solve = run.inclusion.included_observations(&obs_pt).unwrap();
    let inliers = (0..rows.len())
        .filter(|&o| in_solve[o] && norms[o] < bound)
        .count();
    let denominator = denominator(&s, &candidates, &order, &subset);

    let before = state_bits(&s);
    let out = adjust(&mut s, &cam, Some(&candidates), &order, &subset, &opts).unwrap();

    assert_eq!(out.observation_in_adjustment, keep);
    assert_ne!(state_bits(&s), before);
    assert_eq!(state_bits(&s), state_bits(&expected));
    let mut want = vec![f64::INFINITY; n_obs];
    for (&k, &norm) in rows.iter().zip(&norms) {
        want[k] = norm;
    }
    assert_eq!(
        out.residual_norms
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        want.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(out.inlier_bound_px, Some(bound));
    assert_eq!(out.inlier_count, inliers);
    assert_eq!(out.inlier_denominator, denominator);
    // With 0.2 px of noise nearly every adjusted observation is an inlier.
    assert!(inliers > rows.len() * 9 / 10, "{inliers} of {}", rows.len());
    let passes = out.passes.as_ref().unwrap();
    assert_eq!(passes.sigma_px, Some(sigma));
    assert_eq!(passes.end, run.end);
    assert_eq!(passes.passes.len(), run.passes.len());
    // The mismatch is set aside, in the caller's rows, with its residual
    // norm, and is not an inlier.
    assert_eq!(passes.set_aside, [mismatch]);
    assert!(out.residual_norms[mismatch] > 20.0);
    // The consensus start sets it aside before the first solve.
    let start = passes.consensus_start.as_ref().unwrap();
    assert!(start.set_aside.contains(&mismatch), "{start:?}");
    // A point the observations do not name comes back unplaced: the unplaced
    // ones, the one whose observations are not candidates, and none other
    // that is placed.
    for p in 0..N_PT {
        let named = obs_pt.contains(&(p as u32));
        assert_eq!(s.points[p][0].is_finite(), named, "{p}");
        assert!(!out.point_at_infinity[p] || named, "{p}");
    }
    assert!(!s.points[1][0].is_finite());
    // Image 5 is given no observation, and is unconstrained.
    assert_eq!(passes.unconstrained, [5]);
    assert!(passes.stuck.is_empty());
}

/// The denominator reads no point and no pose: with other points unplaced the
/// adjustment is given other observations, and the denominator is the same.
#[test]
fn the_denominator_does_not_depend_on_which_points_are_placed() {
    let cam = pinhole(F0);
    let (order, subset, opts) = (rank(), caps(), options());
    let mut all = scene();
    let a = adjust(&mut all, &cam, None, &order, &subset, &opts).unwrap();
    // One point in four stays placed: 17 points, 85 observations in the five
    // images, under the caps.
    let mut fewer = scene();
    for p in (0..N_PT).filter(|p| p % 4 != 0) {
        fewer.points[p] = [f64::NAN; 3];
    }
    let b = adjust(&mut fewer, &cam, None, &order, &subset, &opts).unwrap();
    assert_ne!(a.observation_in_adjustment, b.observation_in_adjustment);
    assert!(b.inlier_count < a.inlier_count);
    assert_eq!(a.inlier_denominator, b.inlier_denominator);
    // Five images at the cap of 30.
    assert_eq!(a.inlier_denominator, 150);
    assert!(b.inlier_fraction < a.inlier_fraction);

    // Leaving candidates out lowers it: they are not part of the problem.
    let mut masked = scene();
    let candidates: Vec<bool> = (0..masked.uv.len()).map(|k| k < 120).collect();
    let c = adjust(&mut masked, &cam, Some(&candidates), &order, &subset, &opts).unwrap();
    assert_eq!(c.inlier_denominator, 100);
    assert!(c
        .observation_in_adjustment
        .iter()
        .zip(&candidates)
        .all(|(&given, &candidate)| candidate || !given));
}

/// A held camera comes back as it went in, and a released focal that starts
/// 5% off ends near the focal the observations were made at.
#[test]
fn a_held_focal_stays_and_a_released_focal_moves() {
    let start = pinhole(1.05 * F0);
    let (order, opts) = (rank(), options());
    let subset = PointSubsetOptions {
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };

    let mut held = scene();
    let out = adjust(&mut held, &start, None, &order, &subset, &opts).unwrap();
    assert_eq!(out.camera, start);

    let mut released = scene();
    let free = PointSubsetAdjustmentOptions {
        release: CameraRelease::FOCAL,
        ..opts
    };
    let out = adjust(&mut released, &start, None, &order, &subset, &free).unwrap();
    let f = out.camera.focal_lengths().0;
    assert!((f - F0).abs() < 0.01 * F0, "{f}");
    assert_eq!(out.inlier_count, out.inlier_denominator);
    assert_eq!(out.inlier_fraction, 1.0);
}

/// A direction stays a unit direction with its flag, a point the adjustment
/// was not given comes back unplaced with no flag, and with the crossing on
/// the result carries the storage decision.
#[test]
fn points_at_infinity_are_carried_through() {
    let cam = pinhole(F0);
    let (order, opts) = (rank(), options());
    let subset = PointSubsetOptions {
        min_observations_per_image: 0,
        ..PointSubsetOptions::default()
    };
    let mut s = scene();
    // The last direction's observations are not candidates.
    let candidates: Vec<bool> = s
        .point_indexes
        .iter()
        .map(|&p| p as usize != N_PT - 1)
        .collect();
    let truth = scene();
    let out = adjust(&mut s, &cam, Some(&candidates), &order, &subset, &opts).unwrap();
    for p in 0..N_PT {
        let row = Vector3::from(s.points[p]);
        if p == N_PT - 1 {
            assert!(!s.points[p][0].is_finite());
            assert!(!out.point_at_infinity[p]);
        } else if p >= N_NEAR {
            assert!(out.point_at_infinity[p]);
            assert!((row.norm() - 1.0).abs() < 1e-12, "{p}");
            // The adjustment moved it, and only a little.
            let angle = row.angle(&Vector3::from(truth.points[p]));
            assert!(angle > 0.0 && angle < 0.01, "{p}: {angle}");
        } else {
            assert!(!out.point_at_infinity[p]);
            assert!(row.norm().is_finite());
        }
    }
    // The directions' observations are adjusted and scored like the others.
    let far_inliers = (0..s.uv.len())
        .filter(|&k| s.point_indexes[k] as usize >= N_NEAR && out.residual_norms[k] < 2.0)
        .count();
    assert_eq!(far_inliers, (N_FAR - 1) * N_IMG);

    // Without the mask a direction's row is read as a position a unit from
    // the origin, which the observations do not fit.
    let mut unmarked = scene();
    let out = bundle_adjust_point_subset(
        &cam,
        &unmarked.point_indexes,
        &unmarked.image_indexes,
        &unmarked.uv,
        None,
        &mut unmarked.quaternions,
        &mut unmarked.translations,
        &mut unmarked.points,
        None,
        &order,
        &subset,
        &opts,
        &Progress::none(),
    )
    .unwrap();
    assert!(!out.point_at_infinity.iter().any(|&d| d));

    let mut crossed = scene();
    let cross = PointSubsetAdjustmentOptions {
        free_points: FreePointPolicy::CROSS,
        ..opts
    };
    let out = adjust(&mut crossed, &cam, None, &order, &subset, &cross).unwrap();
    assert!(out.free_point_decision.is_some_and(|d| d.decided));
    for p in 0..N_PT {
        let unit = (Vector3::from(crossed.points[p]).norm() - 1.0).abs() < 1e-12;
        assert!(!out.point_at_infinity[p] || unit, "{p}");
    }
}

/// Each refused input is its own error, and a refusal moves nothing.
#[test]
fn refused_input_is_an_error_and_moves_nothing() {
    use PointSubsetAdjustmentError as E;
    let cam = pinhole(F0);
    let (order, subset, opts) = (rank(), caps(), options());
    let base = scene();
    let n_obs = base.uv.len();
    let run = |edit: &dyn Fn(&mut Scene),
               camera: &CameraIntrinsics,
               candidates: Option<&[bool]>,
               order: &PointOrder,
               subset: &PointSubsetOptions,
               options: &PointSubsetAdjustmentOptions<'_>| {
        let mut s = base.clone();
        edit(&mut s);
        let before = state_bits(&s);
        let err = adjust(&mut s, camera, candidates, order, subset, options).unwrap_err();
        assert_eq!(state_bits(&s), before, "{err}");
        err
    };
    let plain = |edit: &dyn Fn(&mut Scene)| run(edit, &cam, None, &order, &subset, &opts);
    let with_options =
        |o: PointSubsetAdjustmentOptions<'_>| run(&|_| {}, &cam, None, &order, &subset, &o);
    let with_subset = |sub: PointSubsetOptions| run(&|_| {}, &cam, None, &order, &sub, &opts);
    let length = |array, len, reference, expected| E::Length {
        array,
        len,
        reference,
        expected,
    };

    assert_err!(
        plain(&|s| {
            s.image_indexes.pop();
        }),
        length("image_indexes", n_obs - 1, "point_indexes", n_obs)
    );
    assert_err!(
        plain(&|s| {
            s.uv.pop();
        }),
        length("uv", n_obs - 1, "point_indexes", n_obs)
    );
    assert_err!(
        run(&|_| {}, &cam, Some(&[true; 3]), &order, &subset, &opts),
        length("candidates", 3, "point_indexes", n_obs)
    );
    assert_err!(
        with_options(PointSubsetAdjustmentOptions {
            guard_spared: Some(&[true; 3]),
            ..opts.clone()
        }),
        length("guard_spared", 3, "point_indexes", n_obs)
    );
    assert_err!(
        plain(&|s| {
            s.translations.pop();
        }),
        length("translations", N_IMG - 1, "quaternions", N_IMG)
    );
    assert_err!(
        plain(&|s| {
            s.at_infinity.pop();
        }),
        length("point_at_infinity", N_PT - 1, "points", N_PT)
    );

    assert!(matches!(
        with_options(PointSubsetAdjustmentOptions {
            schedule: Some(&[]),
            ..opts.clone()
        }),
        E::Schedule(_)
    ));
    let nan_trim = [BaSchedule {
        trim_px: f64::NAN,
        loss_scale: 1.0,
    }];
    assert!(matches!(
        with_options(PointSubsetAdjustmentOptions {
            schedule: Some(&nan_trim),
            ..opts.clone()
        }),
        E::Schedule(_)
    ));
    let infinite_loss = [BaSchedule {
        trim_px: 4.0,
        loss_scale: f64::INFINITY,
    }];
    assert!(matches!(
        with_options(PointSubsetAdjustmentOptions {
            schedule: Some(&infinite_loss),
            ..opts.clone()
        }),
        E::Schedule(_)
    ));
    for inlier_px in [f64::NAN, 0.0, -1.0] {
        assert!(matches!(
            with_options(PointSubsetAdjustmentOptions {
                inlier_px,
                ..scheduled()
            }),
            E::InlierBound { .. }
        ));
    }
    // The passes' own settings, each refused before anything moves; the
    // schedule's inlier bound is not read under them.
    assert_err!(
        with_options(PointSubsetAdjustmentOptions {
            passes: AdjustmentPassesOptions {
                max_passes: 0,
                ..AdjustmentPassesOptions::default()
            },
            ..opts.clone()
        }),
        E::Passes(AdjustmentPassesError::Setting {
            setting: "max_passes",
            value: 0.0,
            requirement: "at least 1",
        })
    );
    assert!(matches!(
        with_options(PointSubsetAdjustmentOptions {
            passes: AdjustmentPassesOptions {
                loss_scale_sigmas: vec![f64::NAN],
                ..AdjustmentPassesOptions::default()
            },
            ..opts.clone()
        }),
        E::Passes(AdjustmentPassesError::Solve(_))
    ));
    let mut s = base.clone();
    assert!(adjust(
        &mut s,
        &cam,
        None,
        &order,
        &subset,
        &PointSubsetAdjustmentOptions {
            inlier_px: f64::NAN,
            ..opts.clone()
        }
    )
    .is_ok());

    // Releases: a per-image one, a focal the model's column is not exact
    // for, and a distortion the model does not have.
    assert_err!(
        with_options(PointSubsetAdjustmentOptions {
            release: CameraRelease {
                image_focal: true,
                ..CameraRelease::HELD
            },
            ..opts.clone()
        }),
        E::PerImageRelease
    );
    assert_err!(
        with_options(PointSubsetAdjustmentOptions {
            release: CameraRelease::FOCAL_AND_DISTORTION,
            ..opts.clone()
        }),
        E::DistortionNotReleasable {
            camera_model: "SIMPLE_PINHOLE"
        }
    );
    let two_focals = CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: F0,
            focal_length_y: F0,
            principal_point_x: W as f64 / 2.0,
            principal_point_y: H as f64 / 2.0,
        },
        ..cam.clone()
    };
    assert_err!(
        run(
            &|_| {},
            &two_focals,
            None,
            &order,
            &subset,
            &PointSubsetAdjustmentOptions {
                release: CameraRelease::FOCAL,
                ..opts.clone()
            }
        ),
        E::FocalNotReleasable {
            camera_model: "PINHOLE"
        }
    );

    // The selection's own refusals, with the caller's row numbers.
    assert_err!(
        plain(&|s| s.point_indexes[7] = N_PT as u32),
        E::Selection(PointSubsetError::IndexOutOfRange {
            array: "point_indexes",
            row: 7,
            index: N_PT as u32,
            count: N_PT,
        })
    );
    assert_err!(
        plain(&|s| s.image_indexes[9] = N_IMG as u32),
        E::Selection(PointSubsetError::IndexOutOfRange {
            array: "image_indexes",
            row: 9,
            index: N_IMG as u32,
            count: N_IMG,
        })
    );
    // Observation 20 is out of order, and with observations 0 to 9 left out
    // of the candidates it is still named 20.
    let candidates: Vec<bool> = (0..n_obs).map(|k| k >= 10).collect();
    assert_err!(
        run(
            &|s| s.point_indexes[20] = 0,
            &cam,
            Some(&candidates),
            &order,
            &subset,
            &opts
        ),
        E::Selection(PointSubsetError::TracksNotSorted { row: 20 })
    );
    // An index that is not a candidate's is not read.
    let mut s = base.clone();
    s.point_indexes[3] = u32::MAX;
    assert!(adjust(&mut s, &cam, Some(&candidates), &order, &subset, &opts).is_ok());

    assert_err!(
        run(
            &|_| {},
            &cam,
            None,
            &PointOrder::Rank(vec![0.0; 3]),
            &subset,
            &opts
        ),
        E::Selection(PointSubsetError::RankLength {
            expected: N_PT,
            got: 3
        })
    );
    let mut nan_rank = vec![0.0; N_PT];
    nan_rank[4] = f64::NAN;
    assert_err!(
        run(
            &|_| {},
            &cam,
            None,
            &PointOrder::Rank(nan_rank),
            &subset,
            &opts
        ),
        E::Selection(PointSubsetError::RankNotANumber { point: 4 })
    );
    assert_err!(
        run(
            &|_| {},
            &cam,
            None,
            &PointOrder::Spread { seed: 0 },
            &subset,
            &opts
        ),
        E::Selection(PointSubsetError::SpreadWithoutPositions)
    );
    assert_err!(
        with_subset(PointSubsetOptions {
            images: Some(vec![true; 2]),
            ..subset.clone()
        }),
        E::Selection(PointSubsetError::ImagesLength {
            expected: N_IMG,
            got: 2
        })
    );
    assert!(matches!(
        with_subset(PointSubsetOptions {
            max_points: Some(0),
            ..subset.clone()
        }),
        E::Selection(PointSubsetError::ZeroCap(_))
    ));
    assert!(matches!(
        with_subset(PointSubsetOptions {
            max_observations_per_image: Some(0),
            ..subset.clone()
        }),
        E::Selection(PointSubsetError::ZeroCap(_))
    ));
    assert_err!(
        with_subset(PointSubsetOptions {
            min_track_length: 0,
            ..subset.clone()
        }),
        E::Selection(PointSubsetError::ZeroMinTrackLength)
    );
    assert_err!(
        with_subset(PointSubsetOptions {
            min_observations_per_image: 31,
            ..subset.clone()
        }),
        E::Selection(PointSubsetError::MinimumAboveCap { min: 31, max: 30 })
    );

    // A camera the projection cannot apply is the kernel's refusal.
    let shutter = CameraIntrinsics {
        rolling_shutter: Some(crate::camera::RollingShutter {
            rates: [f64::NAN, 0.0, 0.0],
            scanlines: crate::camera::RollingShutterScanlines::Rows,
        }),
        ..cam.clone()
    };
    assert!(matches!(
        run(&|_| {}, &shutter, None, &order, &subset, &opts),
        E::Adjustment(BaInputError::Camera { camera: 0, .. })
    ));
}

/// The call reports its three phases in order with the selection's and the
/// passes' phases under them, and a cancelled `Progress` stops it: before
/// anything moves when it is cancelled already, and at the adjustment when it
/// is cancelled there.
#[test]
fn it_reports_its_phases_and_stops_when_cancelled() {
    let cam = pinhole(F0);
    let (order, subset, opts) = (rank(), caps(), options());
    let run = |s: &mut Scene, progress: &Progress<'_>| {
        bundle_adjust_point_subset(
            &cam,
            &s.point_indexes,
            &s.image_indexes,
            &s.uv,
            None,
            &mut s.quaternions,
            &mut s.translations,
            &mut s.points,
            Some(&s.at_infinity),
            &order,
            &subset,
            &opts,
            progress,
        )
    };

    let entered: Mutex<Vec<(String, usize)>> = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, depth, .. } = event {
            entered
                .lock()
                .unwrap()
                .push((phase.to_string(), depth as usize));
        }
    };
    let mut reported = scene();
    let out = run(&mut reported, &Progress::to(&sink)).unwrap();
    let mut silent = scene();
    let plain = run(&mut silent, &Progress::none()).unwrap();
    assert_eq!(state_bits(&reported), state_bits(&silent));
    assert_eq!(out.inlier_count, plain.inlier_count);
    let entered = entered.into_inner().unwrap();
    let top: Vec<&str> = entered
        .iter()
        .filter(|(_, depth)| *depth == 0)
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(
        top,
        [
            "Select reference observations",
            "Select observations",
            "Adjust poses and points"
        ]
    );
    // Each selection's three phases, the consensus start's, and one per pass.
    let passes = out.passes.as_ref().unwrap().passes.len();
    assert!(passes > 0);
    assert_eq!(
        entered.iter().filter(|(_, depth)| *depth == 1).count(),
        3 + 3 + 1 + passes
    );
    assert_eq!(
        entered
            .iter()
            .filter(|(name, depth)| *depth == 1 && name == "pass")
            .count(),
        passes
    );

    let flag = AtomicBool::new(true);
    let mut s = scene();
    let before = state_bits(&s);
    assert_err!(
        run(&mut s, &Progress::none().cancelled_by(&flag)).unwrap_err(),
        PointSubsetAdjustmentError::Cancelled
    );
    assert_eq!(state_bits(&s), before);

    for stop_at in ["Select observations", "Adjust poses and points"] {
        let flag = AtomicBool::new(false);
        let later = std::sync::atomic::AtomicUsize::new(0);
        let sink = |event: Event<'_>| {
            if let Event::Enter { phase, depth, .. } = event {
                if flag.load(Ordering::Relaxed) && depth == 0 {
                    later.fetch_add(1, Ordering::Relaxed);
                }
                if phase == stop_at {
                    flag.store(true, Ordering::Relaxed);
                }
            }
        };
        let mut s = scene();
        assert_err!(
            run(&mut s, &Progress::to(&sink).cancelled_by(&flag)).unwrap_err(),
            PointSubsetAdjustmentError::Cancelled,
            "{stop_at}"
        );
        assert_eq!(later.load(Ordering::Relaxed), 0, "{stop_at}");
    }
}
