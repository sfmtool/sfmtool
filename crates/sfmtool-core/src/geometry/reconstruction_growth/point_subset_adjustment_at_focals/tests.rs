// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use nalgebra::{Matrix3, Rotation3};

use super::*;
use crate::camera::CameraModel;
use crate::geometry::bundle_adjust::{
    AdjustmentPassesOptions, CameraRelease, FreePointPolicy, DEFAULT_SCHEDULE,
};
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
/// The focal the scene was imaged at and its poses are solved at.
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

/// A camera with two focals, `fx` and `fy`.
fn two_focal(fx: f64, fy: f64) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: fx,
            focal_length_y: fy,
            principal_point_x: W as f64 / 2.0,
            principal_point_y: H as f64 / 2.0,
        },
        width: W,
        height: H,
        rolling_shutter: None,
    }
}

const N_IMG: usize = 6;
/// Points near the origin, seen by every image.
const N_NEAR: usize = 60;
/// Points 10⁹ units away, seen by every image.
const N_FAR: usize = 6;
/// The index of a point seen by image 0 and image 5 only.
const LONE: usize = N_NEAR + N_FAR;
const N_PT: usize = LONE + 1;
/// The image the tests leave out of the posed images.
const UNPOSED: usize = 5;

/// Six cameras on an arc of radius 10 looking at the origin, imaged at `F0`
/// with a little noise, and their true poses. The near points span a fifth
/// of the camera distance in depth, which is what makes the focal observable.
struct Scene {
    point_indexes: Vec<u32>,
    image_indexes: Vec<u32>,
    uv: Vec<[f64; 2]>,
    quaternions: Vec<UnitQuaternion<f64>>,
    translations: Vec<Vector3<f64>>,
}

fn scene() -> Scene {
    scene_with_noise(0.2)
}

/// The scene with each observed pixel moved by up to `noise` pixels on each
/// axis.
fn scene_with_noise(noise: f64) -> Scene {
    let mut rng = Lcg(11);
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
    let mut world = Vec::new();
    for _ in 0..N_NEAR {
        world.push(Vector3::new(
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
            rng.uniform(-2.0, 2.0),
        ));
    }
    for _ in 0..N_FAR {
        let d = Vector3::new(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), -1.0).normalize();
        world.push(1.0e9 * d);
    }
    world.push(Vector3::new(0.5, -0.5, 0.5));
    let mut point_indexes = Vec::new();
    let mut image_indexes = Vec::new();
    let mut uv = Vec::new();
    for (p, x) in world.iter().enumerate() {
        for i in 0..N_IMG {
            if p == LONE && i != 0 && i != UNPOSED {
                continue;
            }
            let c = quaternions[i] * x + translations[i];
            let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z]).expect("in view");
            point_indexes.push(p as u32);
            image_indexes.push(i as u32);
            uv.push([
                u + rng.uniform(-noise, noise),
                v + rng.uniform(-noise, noise),
            ]);
        }
    }
    Scene {
        point_indexes,
        image_indexes,
        uv,
        quaternions,
        translations,
    }
}

fn posed() -> Vec<bool> {
    (0..N_IMG).map(|i| i != UNPOSED).collect()
}

/// A rank that takes the points in a fixed order that is not their index
/// order.
fn rank() -> PointOrder {
    PointOrder::Rank((0..N_PT).map(|p| ((p * 37) % N_PT) as f64).collect())
}

/// Caps that bind on the scene, over the posed images.
fn caps() -> PointSubsetOptions {
    PointSubsetOptions {
        max_points: Some(50),
        max_observations_per_image: Some(45),
        min_observations_per_image: 0,
        min_track_length: 2,
        images: Some(posed()),
    }
}

/// The crossing off and 25 iterations a solve: the adjustment in passes.
fn options() -> PointSubsetAdjustmentOptions<'static> {
    PointSubsetAdjustmentOptions {
        free_points: FreePointPolicy::NO_CROSS,
        passes: AdjustmentPassesOptions {
            max_iters: 25,
            ..AdjustmentPassesOptions::default()
        },
        ..PointSubsetAdjustmentOptions::default()
    }
}

/// The crossing off, the kernel's default schedule at 25 iterations a round,
/// and a 1 px inlier bound, five times the noise.
fn scheduled() -> PointSubsetAdjustmentOptions<'static> {
    PointSubsetAdjustmentOptions {
        free_points: FreePointPolicy::NO_CROSS,
        schedule: Some(&DEFAULT_SCHEDULE),
        max_iters: 25,
        inlier_px: 1.0,
        ..PointSubsetAdjustmentOptions::default()
    }
}

fn at_focals(
    s: &Scene,
    focals: &[f64],
    subset: &PointSubsetOptions,
    options: &PointSubsetAdjustmentOptions<'_>,
    progress: &Progress<'_>,
) -> Result<Vec<PointSubsetAdjustmentAtFocal>, PointSubsetAdjustmentAtFocalsError> {
    let cameras: Vec<CameraIntrinsics> = focals.iter().map(|&f| pinhole(f)).collect();
    bundle_adjust_point_subset_at_focals(
        &cameras,
        &pinhole(F0),
        &s.point_indexes,
        &s.image_indexes,
        &s.uv,
        &s.quaternions,
        &s.translations,
        N_PT,
        &rank(),
        subset,
        options,
        progress,
    )
}

/// Every number of a result that is the camera's own, as bits: all but the
/// inlier bound, count and fraction, which under the passes are counted at
/// the bound the cameras evaluated together share.
fn own_bits(r: &PointSubsetAdjustmentAtFocal) -> Vec<u64> {
    let mut bits = vec![r.translation_scale.to_bits()];
    bits.extend(
        r.quaternions
            .iter()
            .flat_map(|q| [q.w, q.i, q.j, q.k])
            .map(f64::to_bits),
    );
    bits.extend(
        r.translations
            .iter()
            .flat_map(|t| [t.x, t.y, t.z])
            .map(f64::to_bits),
    );
    bits.extend(r.points.iter().flatten().map(|x| x.to_bits()));
    bits.extend(r.adjustment.residual_norms.iter().map(|x| x.to_bits()));
    bits.extend(r.adjustment.point_at_infinity.iter().map(|&b| b as u64));
    bits.extend(
        r.adjustment
            .observation_in_adjustment
            .iter()
            .map(|&b| b as u64),
    );
    bits.push(r.adjustment.inlier_denominator as u64);
    bits.push(r.adjustment.camera.focal_lengths().0.to_bits());
    if let Some(passes) = &r.adjustment.passes {
        bits.push(passes.sigma_px.map_or(u64::MAX, f64::to_bits));
        bits.extend(passes.set_aside.iter().map(|&k| k as u64));
        bits.extend(passes.points_set_aside.iter().map(|&p| p as u64));
    }
    bits
}

/// Every number of a result, as bits.
fn result_bits(r: &PointSubsetAdjustmentAtFocal) -> Vec<u64> {
    let mut bits = own_bits(r);
    bits.push(r.adjustment.inlier_bound_px.map_or(u64::MAX, f64::to_bits));
    bits.push(r.adjustment.inlier_count as u64);
    bits.push(r.adjustment.inlier_fraction.to_bits());
    bits
}

/// Under the passes, the bound the cameras of `results` share: five times
/// the smallest noise level any of them ended at.
fn shared_bound(results: &[PointSubsetAdjustmentAtFocal]) -> f64 {
    let sigma = results
        .iter()
        .map(|r| r.adjustment.passes.as_ref().unwrap().sigma_px.unwrap())
        .reduce(f64::min)
        .unwrap();
    5.0 * sigma
}

/// A result is what its three parts give when called one after the other:
/// the translations times the focal ratio, the triangulation of every point
/// from the posed images with every rule off, and the adjustment step, its
/// inliers under the passes counted again at the bound the focals share.
#[test]
fn each_focal_is_the_scale_the_triangulation_and_the_adjustment() {
    let s = scene();
    let subset = caps();
    let focals = [560.0, F0, 875.0];
    for opts in [options(), scheduled()] {
        let got = at_focals(&s, &focals, &subset, &opts, &Progress::none()).unwrap();
        assert_eq!(got.len(), focals.len());
        let under_passes = opts.schedule.is_none();
        let bound = if under_passes {
            shared_bound(&got)
        } else {
            1.0
        };

        let posed = posed();
        let rows: Vec<usize> = (0..s.point_indexes.len())
            .filter(|&k| posed[s.image_indexes[k] as usize])
            .collect();
        let obs_point: Vec<u32> = rows.iter().map(|&k| s.point_indexes[k]).collect();
        let obs_image: Vec<u32> = rows.iter().map(|&k| s.image_indexes[k]).collect();
        let obs_uv: Vec<f64> = rows.iter().flat_map(|&k| s.uv[k]).collect();
        let quats_wxyz: Vec<f64> = s
            .quaternions
            .iter()
            .flat_map(|q| [q.w, q.i, q.j, q.k])
            .collect();
        for (&f, got) in focals.iter().zip(&got) {
            let cam = pinhole(f);
            let scale = f / F0;
            assert_eq!(got.translation_scale.to_bits(), scale.to_bits());
            let mut translations: Vec<Vector3<f64>> =
                s.translations.iter().map(|t| t * scale).collect();
            let flat: Vec<f64> = translations.iter().flat_map(|t| [t.x, t.y, t.z]).collect();
            let triangulated = triangulate_points_from_observations(
                &cam,
                ObservationSet {
                    uv: &obs_uv,
                    obs_image: &obs_image,
                    obs_point: &obs_point,
                    quats_wxyz: &quats_wxyz,
                    translations: &flat,
                    n_tracks: N_PT,
                },
                None,
                PointRules::default(),
            );
            let mut points: Vec<[f64; 3]> = triangulated
                .xyzw
                .iter()
                .map(|p| [p[0], p[1], p[2]])
                .collect();
            // The triangulation placed every point but the one seen by one
            // posed image.
            assert_eq!(
                points.iter().filter(|p| p[0].is_finite()).count(),
                N_PT - 1,
                "{f}"
            );
            let mut quaternions: Vec<UnitQuaternion<f64>> = s
                .quaternions
                .iter()
                .map(|q| UnitQuaternion::from_quaternion(q.into_inner()))
                .collect();
            let mut adjustment = bundle_adjust_point_subset(
                &cam,
                &s.point_indexes,
                &s.image_indexes,
                &s.uv,
                None,
                &mut quaternions,
                &mut translations,
                &mut points,
                None,
                &rank(),
                &subset,
                &opts,
                &Progress::none(),
            )
            .unwrap();
            if under_passes {
                count_inliers(&mut adjustment, Some(bound));
            }
            let want = PointSubsetAdjustmentAtFocal {
                translation_scale: scale,
                quaternions,
                translations,
                points,
                adjustment,
            };
            assert_eq!(result_bits(got), result_bits(&want), "{f}");
            assert_eq!(got.adjustment.inlier_bound_px, Some(bound), "{f}");

            // The adjustment did something, on fewer observations than the
            // posed images hold, and left the unposed image where the scale
            // put it.
            let given = got
                .adjustment
                .observation_in_adjustment
                .iter()
                .filter(|&&g| g)
                .count();
            assert!(0 < given && given < rows.len(), "{f}: {given}");
            assert_ne!(got.translations[1], s.translations[1] * scale, "{f}");
            assert_eq!(
                got.translations[UNPOSED],
                s.translations[UNPOSED] * scale,
                "{f}"
            );
            assert!(got.points[LONE][0].is_nan(), "{f}");
            assert!(!got.adjustment.point_at_infinity[LONE], "{f}");
        }
        // At the reference focal the translations start where they were
        // given.
        assert_eq!(got[1].translation_scale, 1.0);
        if under_passes {
            // The focals that fit worse measure a larger noise level, so the
            // bound they share is not theirs.
            let sigma = |r: &PointSubsetAdjustmentAtFocal| {
                r.adjustment.passes.as_ref().unwrap().sigma_px.unwrap()
            };
            assert_eq!(5.0 * sigma(&got[1]), bound);
            assert!(sigma(&got[0]) > 1.5 * sigma(&got[1]));
            assert!(sigma(&got[2]) > 1.5 * sigma(&got[1]));
        }
    }
}

/// A focal's result does not depend on which other focals it is evaluated
/// with, or on their order, but for its inlier count under the passes, which
/// is at the bound of the focals evaluated together.
#[test]
fn a_focal_evaluated_with_others_is_the_focal_evaluated_alone() {
    let s = scene();
    let subset = caps();
    let focals = [500.0, 630.0, F0, 770.0, 900.0];
    for opts in [options(), scheduled()] {
        let under_passes = opts.schedule.is_none();
        let together = at_focals(&s, &focals, &subset, &opts, &Progress::none()).unwrap();
        let mut distinct = std::collections::BTreeSet::new();
        for (&f, together) in focals.iter().zip(&together) {
            let alone = at_focals(&s, &[f], &subset, &opts, &Progress::none()).unwrap();
            assert_eq!(alone.len(), 1);
            assert_eq!(own_bits(together), own_bits(&alone[0]), "{f}");
            if under_passes {
                // Alone, a focal is counted at its own noise level.
                let own = alone[0].adjustment.passes.as_ref().unwrap().sigma_px;
                assert_eq!(
                    alone[0].adjustment.inlier_bound_px,
                    own.map(|s| 5.0 * s),
                    "{f}"
                );
                let mut recounted = alone[0].clone();
                count_inliers(
                    &mut recounted.adjustment,
                    together.adjustment.inlier_bound_px,
                );
                assert_eq!(result_bits(together), result_bits(&recounted), "{f}");
            } else {
                assert_eq!(result_bits(together), result_bits(&alone[0]), "{f}");
            }
            distinct.insert(result_bits(together));
        }
        // The five results differ, so the comparison is not of one result
        // with itself.
        assert_eq!(distinct.len(), focals.len());

        let reversed: Vec<f64> = focals.iter().rev().copied().collect();
        let backwards = at_focals(&s, &reversed, &subset, &opts, &Progress::none()).unwrap();
        for (a, b) in together.iter().zip(backwards.iter().rev()) {
            assert_eq!(result_bits(a), result_bits(b));
        }
    }
}

/// The poses fit the observations best at the focal the scene was imaged at,
/// and every focal is scored over the same denominator, under the passes at
/// the same bound.
#[test]
fn the_focal_the_scene_was_imaged_at_scores_best() {
    let s = scene();
    let focals = [500.0, 600.0, F0, 800.0, 900.0];
    // Under the passes the far points may cross to directions, the default:
    // held as positions 10⁹ units away, they do not fit within the noise
    // level of the focal the scene was imaged at, the passes set them aside,
    // and that focal loses their observations.
    let passes = PointSubsetAdjustmentOptions {
        free_points: FreePointPolicy::CROSS,
        ..options()
    };
    for opts in [passes, scheduled()] {
        let got = at_focals(&s, &focals, &caps(), &opts, &Progress::none()).unwrap();
        let fractions: Vec<f64> = got.iter().map(|r| r.adjustment.inlier_fraction).collect();
        let denominator = got[2].adjustment.inlier_denominator;
        assert!(denominator > 0);
        for (r, &f) in got.iter().zip(&focals) {
            assert_eq!(r.adjustment.inlier_denominator, denominator);
            assert_eq!(
                r.adjustment.inlier_bound_px,
                got[2].adjustment.inlier_bound_px
            );
            // The focal is held, so each result's camera is the one given.
            assert_eq!(r.adjustment.camera.focal_lengths().0, f);
        }
        assert!(fractions[2] > 0.9, "{fractions:?}");
        for k in [0, 1, 3, 4] {
            assert!(fractions[k] < fractions[2] - 0.03, "{k}: {fractions:?}");
        }
        // The fraction falls on each side as the focal moves away.
        assert!(fractions[0] < fractions[1], "{fractions:?}");
        assert!(fractions[4] < fractions[3], "{fractions:?}");
    }
}

/// The function takes no points at infinity; a point ends as a direction
/// where the adjustment's storage decision stores it as one.
#[test]
fn a_point_ends_as_a_direction_only_through_the_storage_decision() {
    // Observed exactly, so that the rays of a far point hold no depth.
    let s = scene_with_noise(0.0);
    let subset = PointSubsetOptions {
        max_points: None,
        max_observations_per_image: None,
        ..caps()
    };
    for opts in [options(), scheduled()] {
        let held = at_focals(&s, &[F0], &subset, &opts, &Progress::none()).unwrap();
        assert!(held[0].adjustment.point_at_infinity.iter().all(|&d| !d));
        assert!(held[0].adjustment.free_point_decision.is_none());
        // With the crossing off no far point is a direction. The kernel keeps
        // each as a position; the passes keep it as one or, where it does not
        // fit within the noise level of observations without noise, set it
        // aside, and it comes back unplaced.
        let set_aside = held[0]
            .adjustment
            .passes
            .as_ref()
            .map_or(&[][..], |p| &p.points_set_aside[..]);
        for p in N_NEAR..N_NEAR + N_FAR {
            let placed = held[0].points[p].iter().all(|x| x.is_finite());
            assert_eq!(placed, !set_aside.contains(&p), "{p}");
            assert!(
                placed || held[0].points[p].iter().all(|x| x.is_nan()),
                "{p}"
            );
        }
        assert!(set_aside.iter().all(|&p| p >= N_NEAR), "{set_aside:?}");

        let crossing = PointSubsetAdjustmentOptions {
            free_points: FreePointPolicy::CROSS,
            ..opts
        };
        let crossed = at_focals(&s, &[F0], &subset, &crossing, &Progress::none()).unwrap();
        let flags = &crossed[0].adjustment.point_at_infinity;

        assert!(crossed[0].adjustment.free_point_decision.is_some());
        assert_eq!(flags.len(), N_PT);
        for (p, &flag) in flags.iter().enumerate() {
            let row = Vector3::from(crossed[0].points[p]);
            if (N_NEAR..N_NEAR + N_FAR).contains(&p) {
                assert!(flag, "{p}");
                assert!((row.norm() - 1.0).abs() < 1e-12, "{p}: {row:?}");
            } else {
                assert!(!flag, "{p}");
            }
        }
    }
}

#[test]
fn a_camera_with_two_focals_is_scaled_by_their_one_ratio() {
    let s = scene();
    let run = |camera: CameraIntrinsics, reference: CameraIntrinsics| {
        bundle_adjust_point_subset_at_focals(
            &[reference.clone(), camera],
            &reference,
            &s.point_indexes,
            &s.image_indexes,
            &s.uv,
            &s.quaternions,
            &s.translations,
            N_PT,
            &rank(),
            &caps(),
            &options(),
            &Progress::none(),
        )
    };
    let got = run(two_focal(840.0, 852.0), two_focal(700.0, 710.0)).unwrap();
    assert_eq!(got[1].translation_scale, 840.0 / 700.0);
    assert_eq!(
        got[1].translations[UNPOSED],
        s.translations[UNPOSED] * (840.0 / 700.0)
    );

    assert_err!(
        run(two_focal(840.0, 710.0), two_focal(700.0, 710.0)).unwrap_err(),
        PointSubsetAdjustmentAtFocalsError::FocalRatiosDiffer {
            camera: 1,
            ratio_x: 840.0 / 700.0,
            ratio_y: 1.0,
        }
    );
    let nan = run(two_focal(840.0, f64::NAN), two_focal(700.0, 710.0)).unwrap_err();
    assert!(
        matches!(
            nan,
            PointSubsetAdjustmentAtFocalsError::FocalRatiosDiffer { camera: 1, .. }
        ),
        "{nan:?}"
    );
}

#[test]
fn refused_input_is_an_error() {
    let s = scene();
    let (subset, opts) = (caps(), options());
    let none = Progress::none();

    // No cameras is no results, and the arrays are still checked.
    assert!(at_focals(&s, &[], &subset, &opts, &none)
        .unwrap()
        .is_empty());

    for (focal, reference) in [
        (0.0, F0),
        (-700.0, F0),
        (f64::NAN, F0),
        (f64::INFINITY, F0),
        (700.0, 0.0),
        (700.0, f64::NAN),
        (700.0, -F0),
    ] {
        let err = bundle_adjust_point_subset_at_focals(
            &[pinhole(F0), pinhole(focal)],
            &pinhole(reference),
            &s.point_indexes,
            &s.image_indexes,
            &s.uv,
            &s.quaternions,
            &s.translations,
            N_PT,
            &rank(),
            &subset,
            &opts,
            &none,
        )
        .unwrap_err();
        // The first camera that is refused is named: with a reference focal
        // that is no focal, that is camera 0.
        let camera = if reference == F0 { 1 } else { 0 };
        assert_err!(
            err,
            PointSubsetAdjustmentAtFocalsError::FocalRatio {
                camera,
                focal: if camera == 1 { focal } else { F0 },
                reference_focal: reference,
            },
            "{focal} over {reference}"
        );
        assert!(err.to_string().contains(&format!("cameras[{camera}]")));
    }

    /// The arguments a refusal test changes one of.
    struct Args {
        point_indexes: Vec<u32>,
        image_indexes: Vec<u32>,
        uv: Vec<[f64; 2]>,
        translations: Vec<Vector3<f64>>,
        point_count: usize,
        order: PointOrder,
        subset: PointSubsetOptions,
        opts: PointSubsetAdjustmentOptions<'static>,
    }
    let refused = |edit: &dyn Fn(&mut Args), want: PointSubsetAdjustmentAtFocalsError| {
        let mut a = Args {
            point_indexes: s.point_indexes.clone(),
            image_indexes: s.image_indexes.clone(),
            uv: s.uv.clone(),
            translations: s.translations.clone(),
            point_count: N_PT,
            order: rank(),
            subset: caps(),
            opts: options(),
        };
        edit(&mut a);
        let got = bundle_adjust_point_subset_at_focals(
            &[pinhole(F0)],
            &pinhole(F0),
            &a.point_indexes,
            &a.image_indexes,
            &a.uv,
            &s.quaternions,
            &a.translations,
            a.point_count,
            &a.order,
            &a.subset,
            &a.opts,
            &none,
        );
        match got {
            Ok(_) => panic!("not refused: wanted {want:?}"),
            Err(e) => assert_err!(e, want),
        }
    };
    let n_obs = s.point_indexes.len();
    use PointSubsetAdjustmentError as E;
    refused(
        &|a| a.image_indexes.truncate(n_obs - 1),
        E::Length {
            array: "image_indexes",
            len: n_obs - 1,
            reference: "point_indexes",
            expected: n_obs,
        }
        .into(),
    );
    refused(
        &|a| a.uv.truncate(n_obs - 2),
        E::Length {
            array: "uv",
            len: n_obs - 2,
            reference: "point_indexes",
            expected: n_obs,
        }
        .into(),
    );
    refused(
        &|a| a.translations.truncate(N_IMG - 1),
        E::Length {
            array: "translations",
            len: N_IMG - 1,
            reference: "quaternions",
            expected: N_IMG,
        }
        .into(),
    );
    refused(
        &|a| a.point_count = MAX_ADJUSTED_POINTS + 1,
        PointSubsetAdjustmentAtFocalsError::PointCountTooLarge {
            point_count: MAX_ADJUSTED_POINTS + 1,
        },
    );

    // An index that is not below its count, in an observation of the unposed
    // image, which neither the triangulation nor the adjustment is given.
    let in_unposed = (0..n_obs)
        .find(|&k| s.image_indexes[k] as usize == UNPOSED)
        .unwrap();
    refused(
        &|a| a.image_indexes[in_unposed] = N_IMG as u32,
        E::Selection(PointSubsetError::IndexOutOfRange {
            array: "image_indexes",
            row: in_unposed,
            index: N_IMG as u32,
            count: N_IMG,
        })
        .into(),
    );
    // A point count below the largest point index.
    refused(
        &|a| {
            a.point_count = N_PT - 1;
            a.order = PointOrder::Random { seed: 0 };
        },
        E::Selection(PointSubsetError::IndexOutOfRange {
            array: "point_indexes",
            row: n_obs - 2,
            index: LONE as u32,
            count: N_PT - 1,
        })
        .into(),
    );
    refused(
        &|a| a.point_indexes.swap(0, n_obs - 1),
        E::Selection(PointSubsetError::TracksNotSorted { row: 1 }).into(),
    );
    refused(
        &|a| a.subset.images = Some(vec![true; N_IMG - 1]),
        E::Selection(PointSubsetError::ImagesLength {
            got: N_IMG - 1,
            expected: N_IMG,
        })
        .into(),
    );
    refused(
        &|a| a.subset.min_track_length = 0,
        E::Selection(PointSubsetError::ZeroMinTrackLength).into(),
    );
    refused(
        &|a| a.subset.max_points = Some(0),
        E::Selection(PointSubsetError::ZeroCap("the point cap")).into(),
    );
    refused(
        &|a| a.order = PointOrder::Spread { seed: 0 },
        E::Selection(PointSubsetError::SpreadWithoutPositions).into(),
    );
    refused(
        &|a| {
            a.opts.schedule = Some(&crate::geometry::bundle_adjust::DEFAULT_SCHEDULE);
            a.opts.inlier_px = 0.0;
        },
        E::InlierBound { inlier_px: 0.0 }.into(),
    );
    refused(
        &|a| {
            a.opts.release = CameraRelease {
                image_focal: true,
                ..CameraRelease::HELD
            }
        },
        E::PerImageRelease.into(),
    );
    // A camera whose rolling shutter the projection cannot apply is refused
    // by its index in `cameras`, before the triangulation projects through
    // it: rates on a model that takes none, and a rate that is not finite.
    for (rates, reason) in [
        (
            [0.01, 0.0, 0.0],
            "rolling-shutter rates apply only to an SFMTOOL_PINHOLE camera, not SIMPLE_PINHOLE",
        ),
        (
            [f64::NAN, 0.0, 0.0],
            "a rolling-shutter rate is not finite: NaN",
        ),
    ] {
        let shutter = CameraIntrinsics {
            rolling_shutter: Some(crate::camera::RollingShutter {
                rates,
                scanlines: crate::camera::RollingShutterScanlines::Rows,
            }),
            ..pinhole(F0)
        };
        let err = bundle_adjust_point_subset_at_focals(
            &[pinhole(F0), shutter],
            &pinhole(F0),
            &s.point_indexes,
            &s.image_indexes,
            &s.uv,
            &s.quaternions,
            &s.translations,
            N_PT,
            &rank(),
            &subset,
            &opts,
            &none,
        )
        .unwrap_err();
        assert_err!(
            err,
            PointSubsetAdjustmentAtFocalsError::Adjustment(E::Adjustment(
                crate::geometry::bundle_adjust::BaInputError::Camera {
                    camera: 1,
                    reason: reason.to_string(),
                }
            ))
        );
    }
    // The schedule's refusal carries the schedule check's own words.
    let empty = at_focals(
        &s,
        &[F0],
        &subset,
        &PointSubsetAdjustmentOptions {
            schedule: Some(&[]),
            ..options()
        },
        &none,
    )
    .unwrap_err();
    assert!(
        matches!(
            empty,
            PointSubsetAdjustmentAtFocalsError::Adjustment(E::Schedule(_))
        ),
        "{empty:?}"
    );
}

#[test]
fn it_reports_its_phases_and_a_count_and_stops_when_cancelled() {
    let s = scene();
    let (subset, opts) = (caps(), options());
    let focals = [600.0, F0, 800.0];

    let entered: Mutex<Vec<(String, usize)>> = Mutex::new(Vec::new());
    let counts: Mutex<Vec<(u64, Option<u64>, String)>> = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, depth, .. } => {
            entered
                .lock()
                .unwrap()
                .push((phase.to_string(), depth as usize));
        }
        Event::Count { done, total, unit } => {
            counts.lock().unwrap().push((done, total, unit.to_string()));
        }
        _ => {}
    };
    let reported = at_focals(&s, &focals, &subset, &opts, &Progress::to(&sink)).unwrap();
    let plain = at_focals(&s, &focals, &subset, &opts, &Progress::none()).unwrap();
    for (a, b) in reported.iter().zip(&plain) {
        assert_eq!(result_bits(a), result_bits(b));
    }
    let entered = entered.into_inner().unwrap();
    let top: Vec<&str> = entered
        .iter()
        .filter(|(_, depth)| *depth == 0)
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(
        top,
        ["Select reference observations", "Adjust at each focal"]
    );
    // The adjustments report nothing of their own: below the top are the
    // reference selection's phases only.
    let first_adjust = entered
        .iter()
        .position(|(name, _)| name == "Adjust at each focal")
        .unwrap();
    assert_eq!(first_adjust, entered.len() - 1);
    // The focals finished are counted in increasing order, up to all three.
    let focal_counts: Vec<u64> = counts
        .into_inner()
        .unwrap()
        .into_iter()
        .filter(|(_, total, unit)| *total == Some(3) && unit == "focals")
        .map(|(done, _, _)| done)
        .collect();
    assert!(
        focal_counts.windows(2).all(|w| w[0] < w[1]),
        "{focal_counts:?}"
    );
    assert_eq!(focal_counts.last(), Some(&3));

    let cancelled =
        PointSubsetAdjustmentAtFocalsError::Adjustment(PointSubsetAdjustmentError::Cancelled);
    let flag = AtomicBool::new(true);
    assert_err!(
        at_focals(
            &s,
            &focals,
            &subset,
            &opts,
            &Progress::none().cancelled_by(&flag)
        )
        .unwrap_err(),
        cancelled
    );

    // Cancelled as the focals start: no focal is counted as finished with a
    // result, and the call returns the cancellation.
    let flag = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, .. } = event {
            if phase == "Adjust at each focal" {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    };
    assert_err!(
        at_focals(
            &s,
            &focals,
            &subset,
            &opts,
            &Progress::to(&sink).cancelled_by(&flag)
        )
        .unwrap_err(),
        cancelled
    );
}

#[test]
fn a_point_count_or_a_product_above_its_bound_is_refused_before_any_allocation() {
    let s = scene();
    // Each call is refused by the check named, before the selection reads
    // the rank (whose length is another count's) and before any row is
    // allocated: the counts here are ones no test machine could hold.
    let run = |point_count: usize, camera_count: usize| {
        bundle_adjust_point_subset_at_focals(
            &vec![pinhole(F0); camera_count],
            &pinhole(F0),
            &s.point_indexes,
            &s.image_indexes,
            &s.uv,
            &s.quaternions,
            &s.translations,
            point_count,
            &rank(),
            &caps(),
            &options(),
            &Progress::none(),
        )
    };
    assert_eq!(MAX_ADJUSTED_POINTS, 1 << 21);
    assert_eq!(MAX_ADJUSTED_POINTS_ACROSS_CAMERAS, 1 << 23);
    for point_count in [MAX_ADJUSTED_POINTS + 1, 1 << 27, 1 << 40, usize::MAX] {
        // The count is refused whatever the number of cameras, none included.
        for camera_count in [0, 1, 5] {
            assert_err!(
                run(point_count, camera_count).unwrap_err(),
                PointSubsetAdjustmentAtFocalsError::PointCountTooLarge { point_count },
                "{point_count} points, {camera_count} cameras"
            );
        }
    }
    // A count at its cap is refused by the product from five cameras on, and
    // a smaller count from the first number of cameras that passes the bound.
    for (point_count, camera_count) in [
        (MAX_ADJUSTED_POINTS, 5),
        (MAX_ADJUSTED_POINTS, 4096),
        (MAX_ADJUSTED_POINTS / 2 + 1, 8),
        (MAX_ADJUSTED_POINTS_ACROSS_CAMERAS / 16 + 1, 16),
    ] {
        assert!(point_count * camera_count > MAX_ADJUSTED_POINTS_ACROSS_CAMERAS);
        assert_err!(
            run(point_count, camera_count).unwrap_err(),
            PointSubsetAdjustmentAtFocalsError::PointsAcrossCamerasTooLarge {
                point_count,
                camera_count,
            },
            "{point_count} points, {camera_count} cameras"
        );
    }
    // A product at the bound passes this check: the call is refused by the
    // selection instead, whose rank has one entry per point of the scene.
    for (point_count, camera_count) in [
        (MAX_ADJUSTED_POINTS, 4),
        (MAX_ADJUSTED_POINTS_ACROSS_CAMERAS / 16, 16),
    ] {
        assert_eq!(
            point_count * camera_count,
            MAX_ADJUSTED_POINTS_ACROSS_CAMERAS
        );
        let err = run(point_count, camera_count).unwrap_err();
        assert!(
            matches!(
                err,
                PointSubsetAdjustmentAtFocalsError::Adjustment(
                    PointSubsetAdjustmentError::Selection(_)
                )
            ),
            "{err:?}"
        );
    }

    assert_eq!(
        PointSubsetAdjustmentAtFocalsError::PointCountTooLarge {
            point_count: 1 << 27
        }
        .to_string(),
        "there are 134217728 points, more than the 2097152 the adjustment at several focals takes"
    );
    assert_eq!(
        PointSubsetAdjustmentAtFocalsError::PointsAcrossCamerasTooLarge {
            point_count: 2_097_152,
            camera_count: 5,
        }
        .to_string(),
        "there are 2097152 points and 5 cameras, and the adjustment at several focals takes at \
         most 8388608 points times cameras"
    );
    assert_eq!(
        PointSubsetAdjustmentAtFocalsError::OutOfMemory { point_count: 7 }.to_string(),
        "could not allocate the rows of 7 points"
    );
}
