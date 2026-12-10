// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::camera::{CameraModel, RollingShutter, RollingShutterScanlines};
use crate::geometry::reconstruction_growth::{
    build_covisibility, count_observations_of_finite_points, triangulate_unplaced_points,
};
use nalgebra::{Matrix3, Rotation3};
use std::sync::atomic::{AtomicBool, Ordering};

const W: f64 = 800.0;

fn test_cam() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 700.0,
            principal_point_x: 400.0,
            principal_point_y: 400.0,
        },
        width: 800,
        height: 800,
        rolling_shutter: None,
    }
}

/// Deterministic LCG, so the scene is the same on every platform.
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

/// Ten cameras on a circle of radius 10 looking at the origin and points on
/// a cylinder of radius about 4 around it, each seen by the cameras that face
/// it, with a quarter-pixel of noise. Images 0 and 1 are posed at their true
/// poses and the points they both see are triangulated.
#[derive(Clone)]
struct Scene {
    cam: CameraIntrinsics,
    point: Vec<u32>,
    image: Vec<u32>,
    uv: Vec<[f64; 2]>,
    true_quats: Vec<UnitQuaternion<f64>>,
    true_trans: Vec<Vector3<f64>>,
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    posed: Vec<bool>,
    points: Vec<[f64; 3]>,
}

const N_IMG: usize = 10;

fn scene() -> Scene {
    use std::f64::consts::TAU;
    let cam = test_cam();
    let mut rng = Lcg(5);
    let mut true_quats = Vec::new();
    let mut true_trans = Vec::new();
    let mut thetas = Vec::new();
    for i in 0..N_IMG {
        let th = TAU * i as f64 / N_IMG as f64;
        let c = Vector3::new(10.0 * th.sin(), rng.uniform(-0.3, 0.3), 10.0 * th.cos());
        let z = c.normalize();
        let x = Vector3::y().cross(&z).normalize();
        let y = z.cross(&x);
        let r = Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]);
        let q = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(r));
        true_trans.push(-(q * c));
        true_quats.push(q);
        thetas.push(th);
    }
    let (mut point, mut image, mut uv) = (Vec::new(), Vec::new(), Vec::new());
    let mut n_pts = 0u32;
    for _ in 0..260 {
        let phi = rng.uniform(0.0, TAU);
        let r = 4.0 + rng.uniform(-1.0, 1.0);
        let x = Vector3::new(r * phi.sin(), rng.uniform(-3.0, 3.0), r * phi.cos());
        let mut seen = Vec::new();
        for i in 0..N_IMG {
            if (thetas[i] - phi).cos() <= 0.3 {
                continue;
            }
            let pc = true_quats[i] * x + true_trans[i];
            let Some((u, v)) = cam.ray_to_pixel([pc.x, pc.y, pc.z]) else {
                continue;
            };
            if pc.z < 0.0 && (0.0..W).contains(&u) && (0.0..W).contains(&v) {
                seen.push((i as u32, [u + rng.uniform(-0.25, 0.25), v]));
            }
        }
        if seen.len() < 2 {
            continue;
        }
        for (i, p) in seen {
            point.push(n_pts);
            image.push(i);
            uv.push(p);
        }
        n_pts += 1;
    }
    let mut posed = vec![false; N_IMG];
    posed[0] = true;
    posed[1] = true;
    let mut quats = vec![UnitQuaternion::identity(); N_IMG];
    let mut trans = vec![Vector3::zeros(); N_IMG];
    quats[..2].copy_from_slice(&true_quats[..2]);
    trans[..2].copy_from_slice(&true_trans[..2]);
    let mut points = vec![[f64::NAN; 3]; n_pts as usize];
    triangulate_unplaced_points(
        &cam,
        &point,
        &image,
        &uv,
        &quats,
        &trans,
        &posed,
        &mut points,
        None,
    )
    .unwrap();
    Scene {
        cam,
        point,
        image,
        uv,
        true_quats,
        true_trans,
        quats,
        trans,
        posed,
        points,
    }
}

impl Scene {
    fn covisibility(&self) -> ClusterCovisibility {
        build_covisibility(&self.point, &self.image, N_IMG, self.points.len()).unwrap()
    }

    /// One call on a copy of the state, with `flags` as its at-infinity flags.
    fn run_with(
        &self,
        images: Option<&[bool]>,
        flags: Option<&mut [bool]>,
        accepted: &[f64],
        covisibility: Option<&ClusterCovisibility>,
        options: &MostCorrespondencesFirstOptions,
        progress: &Progress<'_>,
    ) -> (
        Result<MostCorrespondencesFirstResection, GrowthStepError>,
        State,
    ) {
        let mut st = State {
            quats: self.quats.clone(),
            trans: self.trans.clone(),
            posed: self.posed.clone(),
            points: self.points.clone(),
        };
        let out = resect_images_most_correspondences_first(
            &self.cam,
            &self.point,
            &self.image,
            &self.uv,
            images,
            &mut st.quats,
            &mut st.trans,
            &mut st.posed,
            &mut st.points,
            flags,
            accepted,
            covisibility,
            options,
            progress,
        );
        (out, st)
    }

    fn run(
        &self,
        options: &MostCorrespondencesFirstOptions,
    ) -> (MostCorrespondencesFirstResection, State) {
        let cv = self.covisibility();
        let (out, st) = self.run_with(None, None, &[], Some(&cv), options, &Progress::none());
        (out.unwrap(), st)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct State {
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    posed: Vec<bool>,
    points: Vec<[f64; 3]>,
}

fn bits(st: &State) -> Vec<u64> {
    st.quats
        .iter()
        .flat_map(|q| q.coords.iter().copied().collect::<Vec<_>>())
        .chain(
            st.trans
                .iter()
                .flat_map(|t| t.iter().copied().collect::<Vec<_>>()),
        )
        .chain(st.points.iter().flatten().copied())
        .map(f64::to_bits)
        .collect()
}

#[test]
fn images_are_resected_most_correspondences_first_and_land_on_their_true_poses() {
    let sc = scene();
    let (out, st) = sc.run(&MostCorrespondencesFirstOptions::default());
    // Every image is posed, near its true pose, and none was rejected.
    assert_eq!(out.resected.len(), N_IMG - 2);
    assert!(out.rejected.is_empty());
    assert!(!out.limit_reached);
    assert!(st.posed.iter().all(|&p| p));
    for i in 2..N_IMG {
        let centre = -(st.quats[i].inverse() * st.trans[i]);
        let truth = -(sc.true_quats[i].inverse() * sc.true_trans[i]);
        assert!(
            (centre - truth).norm() < 0.05,
            "image {i}: {centre} vs {truth}"
        );
    }
    assert!(out.inlier_fractions.iter().all(|&f| f > 0.9));

    // Each image was the candidate with the most correspondences (lowest
    // index among ties) when it was taken: replay the order, posing each
    // image in turn and triangulating as the call does.
    let mut replay = State {
        quats: sc.quats.clone(),
        trans: sc.trans.clone(),
        posed: sc.posed.clone(),
        points: sc.points.clone(),
    };
    for &image in &out.resected {
        let unposed: Vec<bool> = replay.posed.iter().map(|&p| !p).collect();
        let counts = count_observations_of_finite_points(
            &sc.point,
            &sc.image,
            &replay.points,
            None,
            Some(&unposed),
            N_IMG,
        )
        .unwrap();
        let best = *counts.iter().max().unwrap();
        let first_best = counts.iter().position(|&c| c == best).unwrap();
        assert_eq!(image as usize, first_best, "counts {counts:?}");
        let i = image as usize;
        replay.quats[i] = st.quats[i];
        replay.trans[i] = st.trans[i];
        replay.posed[i] = true;
        triangulate_unplaced_points(
            &sc.cam,
            &sc.point,
            &sc.image,
            &sc.uv,
            &replay.quats,
            &replay.trans,
            &replay.posed,
            &mut replay.points,
            None,
        )
        .unwrap();
    }
    // The replay's triangulations after each resection are the call's.
    assert_eq!(bits(&replay), bits(&st));
}

#[test]
fn a_tie_goes_to_the_lowest_index() {
    // Image 10 sees exactly what image 2 sees, so the two counts are equal
    // in every round; with only those two candidates, image 2 is taken first.
    let sc = scene();
    let (mut point, mut image, mut uv) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..sc.point.len() {
        point.push(sc.point[k]);
        image.push(sc.image[k]);
        uv.push(sc.uv[k]);
        if sc.image[k] == 2 {
            point.push(sc.point[k]);
            image.push(N_IMG as u32);
            uv.push(sc.uv[k]);
        }
    }
    let mut quats = sc.quats.clone();
    quats.push(UnitQuaternion::identity());
    let mut trans = sc.trans.clone();
    trans.push(Vector3::zeros());
    let mut posed = sc.posed.clone();
    posed.push(false);
    let mut points = sc.points.clone();
    let mut images = vec![false; N_IMG + 1];
    images[2] = true;
    images[N_IMG] = true;
    let out = resect_images_most_correspondences_first(
        &sc.cam,
        &point,
        &image,
        &uv,
        Some(&images),
        &mut quats,
        &mut trans,
        &mut posed,
        &mut points,
        None,
        &[],
        None,
        &MostCorrespondencesFirstOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.resected.first(), Some(&2), "{out:?}");
}

#[test]
fn calls_with_a_limit_of_one_equal_one_call_with_no_limit() {
    // What a caller that adjusts between calls depends on: the call carries
    // nothing but the arrays and the accepted fractions from one call to the
    // next, so one image at a time gives the bits of one call.
    let sc = scene();
    let cv = sc.covisibility();
    let (whole, whole_st) = sc.run(&MostCorrespondencesFirstOptions::default());
    let mut st = State {
        quats: sc.quats.clone(),
        trans: sc.trans.clone(),
        posed: sc.posed.clone(),
        points: sc.points.clone(),
    };
    let one = MostCorrespondencesFirstOptions {
        max_resected: Some(1),
        ..Default::default()
    };
    let (mut order, mut accepted): (Vec<u32>, Vec<f64>) = (Vec::new(), Vec::new());
    loop {
        let out = resect_images_most_correspondences_first(
            &sc.cam,
            &sc.point,
            &sc.image,
            &sc.uv,
            None,
            &mut st.quats,
            &mut st.trans,
            &mut st.posed,
            &mut st.points,
            None,
            &accepted,
            Some(&cv),
            &one,
            &Progress::none(),
        )
        .unwrap();
        assert!(out.resected.len() <= 1);
        assert_eq!(out.limit_reached, out.resected.len() == 1);
        order.extend(&out.resected);
        accepted.extend(&out.inlier_fractions);
        if !out.limit_reached {
            break;
        }
    }
    assert_eq!(order, whole.resected);
    assert_eq!(accepted, whole.inlier_fractions);
    assert_eq!(bits(&st), bits(&whole_st));
}

#[test]
fn the_call_stops_at_the_limit_and_under_the_floor() {
    let sc = scene();
    let unchanged = bits(&State {
        quats: sc.quats.clone(),
        trans: sc.trans.clone(),
        posed: sc.posed.clone(),
        points: sc.points.clone(),
    });
    let (out, st) = sc.run(&MostCorrespondencesFirstOptions {
        max_resected: Some(3),
        ..Default::default()
    });
    assert_eq!(out.resected.len(), 3);
    assert!(out.limit_reached);
    assert_eq!(st.posed.iter().filter(|&&p| p).count(), 5);

    let (out, st) = sc.run(&MostCorrespondencesFirstOptions {
        max_resected: Some(0),
        ..Default::default()
    });
    assert_eq!(
        out,
        MostCorrespondencesFirstResection {
            limit_reached: true,
            ..Default::default()
        }
    );
    assert_eq!(bits(&st), unchanged);

    // A floor above every image's count resects nothing and changes nothing.
    let (out, st) = sc.run(&MostCorrespondencesFirstOptions {
        min_correspondences: sc.point.len(),
        ..Default::default()
    });
    assert_eq!(out, MostCorrespondencesFirstResection::default());
    assert_eq!(bits(&st), unchanged);

    // A floor just above the best count of the starting state stops the
    // call there, though a lower floor resects.
    let unposed: Vec<bool> = sc.posed.iter().map(|&p| !p).collect();
    let counts = count_observations_of_finite_points(
        &sc.point,
        &sc.image,
        &sc.points,
        None,
        Some(&unposed),
        N_IMG,
    )
    .unwrap();
    let best = *counts.iter().max().unwrap();
    let (out, _) = sc.run(&MostCorrespondencesFirstOptions {
        min_correspondences: best + 1,
        ..Default::default()
    });
    assert!(out.resected.is_empty());
    let (out, _) = sc.run(&MostCorrespondencesFirstOptions {
        min_correspondences: best,
        ..Default::default()
    });
    assert!(!out.resected.is_empty());
}

#[test]
fn only_the_candidates_are_resected() {
    let sc = scene();
    let cv = sc.covisibility();
    // Images 2 to 9 except 5: image 5 is not a candidate and stays unposed;
    // image 0, posed, being marked changes nothing.
    let mut images = vec![true; N_IMG];
    images[5] = false;
    let (out, st) = sc.run_with(
        Some(&images),
        None,
        &[],
        Some(&cv),
        &MostCorrespondencesFirstOptions::default(),
        &Progress::none(),
    );
    let out = out.unwrap();
    assert!(!out.resected.contains(&5) && !out.rejected.contains(&5));
    assert!(!st.posed[5]);
    assert_eq!(out.resected.len(), N_IMG - 3);
    assert_eq!(st.quats[5], sc.quats[5]);
}

#[test]
fn the_gate_reads_the_callers_fractions_and_the_first_resection_is_ungated() {
    let sc = scene();
    let cv = sc.covisibility();
    // A gate of 2 puts the bar above any fraction once one is accepted.
    let gate = MostCorrespondencesFirstOptions {
        accept_gate: 2.0,
        ..Default::default()
    };
    // With no accepted fraction the first resection is ungated and kept, and
    // every later one is rejected, each tried once; the call stops when every
    // image it has not tried is under the floor.
    let (out, st) = sc.run_with(None, None, &[], Some(&cv), &gate, &Progress::none());
    let out = out.unwrap();
    assert_eq!(out.resected.len(), 1);
    assert!(!out.rejected.is_empty());
    let mut tried: Vec<u32> = out.resected.iter().chain(&out.rejected).copied().collect();
    tried.sort_unstable();
    tried.dedup();
    assert_eq!(tried.len(), out.resected.len() + out.rejected.len());
    assert_eq!(st.posed.iter().filter(|&&p| p).count(), 3);
    assert_eq!(
        untried_over_the_floor(&sc, &st, &tried),
        Vec::<usize>::new()
    );
    // A rejected image's pose is left as it was.
    for &i in &out.rejected {
        assert_eq!(st.quats[i as usize], sc.quats[i as usize]);
    }

    // With the caller's fractions the first resection is gated too: every
    // image over the floor at the start is tried, once, and rejected.
    let (out, st) = sc.run_with(None, None, &[0.9], Some(&cv), &gate, &Progress::none());
    let out = out.unwrap();
    assert!(out.resected.is_empty());
    let mut rejected = out.rejected.clone();
    rejected.sort_unstable();
    assert_eq!(rejected, over_the_floor(&sc));
    assert_eq!(st.posed, sc.posed);
    // A bar the caller's many low fractions hold down (the median stays 0.1
    // with this call's eight added) lets every image through.
    let low = [0.1; 20];
    let (out, _) = sc.run_with(None, None, &low, Some(&cv), &gate, &Progress::none());
    assert_eq!(out.unwrap().resected.len(), N_IMG - 2);
}

/// The unposed images with at least the default floor's 8 correspondences in
/// the scene's starting state.
fn over_the_floor(sc: &Scene) -> Vec<u32> {
    let unposed: Vec<bool> = sc.posed.iter().map(|&p| !p).collect();
    let counts = count_observations_of_finite_points(
        &sc.point,
        &sc.image,
        &sc.points,
        None,
        Some(&unposed),
        N_IMG,
    )
    .unwrap();
    (0..N_IMG as u32)
        .filter(|&i| counts[i as usize] >= 8)
        .collect()
}

/// The unposed images not in `tried` with at least 8 correspondences in
/// `st`: none, when a call stopped under the floor.
fn untried_over_the_floor(sc: &Scene, st: &State, tried: &[u32]) -> Vec<usize> {
    let counted: Vec<bool> = (0..N_IMG)
        .map(|i| !st.posed[i] && !tried.contains(&(i as u32)))
        .collect();
    let counts = count_observations_of_finite_points(
        &sc.point,
        &sc.image,
        &st.points,
        None,
        Some(&counted),
        N_IMG,
    )
    .unwrap();
    (0..N_IMG).filter(|&i| counts[i] >= 8).collect()
}

#[test]
fn each_resection_triangulates_the_points_it_gives_a_second_view() {
    let sc = scene();
    let (out, st) = sc.run(&MostCorrespondencesFirstOptions {
        max_resected: Some(1),
        ..Default::default()
    });
    let image = out.resected[0];
    // Points placed before the call keep their bits.
    for (before, after) in sc.points.iter().zip(&st.points) {
        if before[0].is_finite() {
            assert_eq!(before.map(f64::to_bits), after.map(f64::to_bits));
        }
    }
    // Every point two posed images see is placed, and some of them are
    // points the resected image gave their second view.
    let mut posed_views = vec![0usize; sc.points.len()];
    for (k, &i) in sc.image.iter().enumerate() {
        if st.posed[i as usize] {
            posed_views[sc.point[k] as usize] += 1;
        }
    }
    let mut new = 0;
    for (c, (before, after)) in sc.points.iter().zip(&st.points).enumerate() {
        assert_eq!(after[0].is_finite(), posed_views[c] >= 2, "point {c}");
        new += usize::from(!before[0].is_finite() && after[0].is_finite());
    }
    assert!(new > 0, "image {image} placed no point");
}

#[test]
fn directions_are_not_counted_or_gathered_and_are_left_as_they_are() {
    let sc = scene();
    let cv = sc.covisibility();
    // Every point image 2 sees is a direction (its row made a unit vector),
    // so image 2 has no correspondence and is never taken.
    let mut flags = vec![false; sc.points.len()];
    let mut sc2 = sc.clone();
    for (k, &i) in sc.image.iter().enumerate() {
        if i == 2 {
            let c = sc.point[k] as usize;
            flags[c] = true;
            sc2.points[c] = [0.0, 0.6, 0.8];
        }
    }
    let flags_before = flags.clone();
    let (out, st) = sc2.run_with(
        None,
        Some(&mut flags),
        &[],
        Some(&cv),
        &MostCorrespondencesFirstOptions::default(),
        &Progress::none(),
    );
    let out = out.unwrap();
    assert!(!out.resected.contains(&2) && !out.rejected.contains(&2));
    assert!(!st.posed[2]);
    assert!(!out.resected.is_empty());
    for c in 0..sc.points.len() {
        if flags_before[c] {
            assert!(flags[c], "point {c}");
            assert_eq!(st.points[c], [0.0, 0.6, 0.8]);
        }
    }
    // Without the flags the same rows are positions, and image 2 is tried.
    let (out, _) = sc2.run_with(
        None,
        None,
        &[],
        Some(&cv),
        &MostCorrespondencesFirstOptions::default(),
        &Progress::none(),
    );
    let out = out.unwrap();
    assert!(out.resected.contains(&2) || out.rejected.contains(&2));
}

#[test]
fn neighbour_poses_stand_in_when_ransac_gives_no_consensus() {
    let sc = scene();
    let cv = sc.covisibility();
    // A consensus floor no image reaches: every pose comes from refining an
    // initial pose.
    let no_ransac = |max_init_poses| MostCorrespondencesFirstOptions {
        max_init_poses,
        resect_pose: ResectPoseOptions {
            min_consensus: 100_000,
            ..Default::default()
        },
        ..Default::default()
    };
    let (out, _) = sc.run_with(None, None, &[], Some(&cv), &no_ransac(0), &Progress::none());
    let out = out.unwrap();
    assert!(out.resected.is_empty());
    let mut rejected = out.rejected.clone();
    rejected.sort_unstable();
    assert_eq!(rejected, over_the_floor(&sc));

    // From the poses of covisible neighbours, the first image taken (the one
    // next to the seed) refines to its true pose.
    let (out, st) = sc.run_with(None, None, &[], Some(&cv), &no_ransac(3), &Progress::none());
    let out = out.unwrap();
    assert!(!out.resected.is_empty());
    let i = out.resected[0] as usize;
    let centre = -(st.quats[i].inverse() * st.trans[i]);
    let truth = -(sc.true_quats[i].inverse() * sc.true_trans[i]);
    assert!(
        (centre - truth).norm() < 0.05,
        "image {i}: {centre} vs {truth}"
    );

    // Without covisibility the one initial pose is the lowest posed image's.
    assert_eq!(
        init_poses(None, 5, 3, &sc.posed, &sc.quats, &sc.trans),
        vec![(sc.quats[0], sc.trans[0])]
    );
    let ranked = init_poses(Some(&cv), 2, 3, &sc.posed, &sc.quats, &sc.trans);
    assert_eq!(
        ranked,
        vec![(sc.quats[1], sc.trans[1]), (sc.quats[0], sc.trans[0])]
    );
    assert!(init_poses(Some(&cv), 2, 0, &sc.posed, &sc.quats, &sc.trans).is_empty());
}

#[test]
fn progress_counts_the_posed_images_and_a_cancel_stops_the_call() {
    use crate::progress::Event;
    use std::sync::Mutex;
    let sc = scene();
    let cv = sc.covisibility();
    let options = MostCorrespondencesFirstOptions::default();

    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            counts.lock().unwrap().push((done, total, unit.to_string()));
        }
    };
    let (out, st) = sc.run_with(None, None, &[], Some(&cv), &options, &Progress::to(&sink));
    let (silent, silent_st) = sc.run(&options);
    assert_eq!(out.unwrap(), silent);
    assert_eq!(bits(&st), bits(&silent_st));
    let want: Vec<_> = (3..=N_IMG as u64)
        .map(|done| (done, Some(N_IMG as u64), "image".to_string()))
        .collect();
    assert_eq!(counts.into_inner().unwrap(), want);

    let flag = AtomicBool::new(true);
    let (out, st) = sc.run_with(
        None,
        None,
        &[],
        Some(&cv),
        &options,
        &Progress::none().cancelled_by(&flag),
    );
    assert_eq!(out.unwrap_err(), GrowthStepError::Cancelled);
    assert_eq!(st.posed, sc.posed);

    // Cancelled once the first image is posed: the call stops before the
    // next candidate, with that one image posed.
    let flag = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        if let Event::Count { .. } = event {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let (out, st) = sc.run_with(
        None,
        None,
        &[],
        Some(&cv),
        &options,
        &Progress::to(&sink).cancelled_by(&flag),
    );
    assert_eq!(out.unwrap_err(), GrowthStepError::Cancelled);
    assert_eq!(st.posed.iter().filter(|&&p| p).count(), 3);
}

#[test]
fn input_that_does_not_fit_is_refused() {
    let sc = scene();
    let cv = sc.covisibility();
    let n_obs = sc.point.len();
    let n_pts = sc.points.len();
    let options = MostCorrespondencesFirstOptions::default();
    let length = |array, len, reference, expected| GrowthStepError::Length {
        array,
        len,
        reference,
        expected,
    };
    // One call with every array as given but those `edit` changes.
    let refuse = |edit: &dyn Fn(&mut Call)| {
        let mut c = Call {
            cam: sc.cam.clone(),
            point: sc.point.clone(),
            image: sc.image.clone(),
            uv: sc.uv.clone(),
            images: None,
            quats: sc.quats.clone(),
            trans: sc.trans.clone(),
            posed: sc.posed.clone(),
            points: sc.points.clone(),
            flags: None,
            accepted: Vec::new(),
            options: options.clone(),
        };
        edit(&mut c);
        let before = c.points.clone();
        let image_count = c.quats.len();
        let err = resect_images_most_correspondences_first(
            &c.cam,
            &c.point,
            &c.image,
            &c.uv,
            c.images.as_deref(),
            &mut c.quats,
            &mut c.trans,
            &mut c.posed,
            &mut c.points,
            c.flags.as_deref_mut(),
            &c.accepted,
            Some(&cv).filter(|cv| cv.num_images() == image_count),
            &c.options,
            &Progress::none(),
        )
        .unwrap_err();
        // Nothing is computed before a refusal.
        assert_eq!(c.points.len(), before.len());
        assert!(c
            .points
            .iter()
            .zip(&before)
            .all(|(a, b)| a.map(f64::to_bits) == b.map(f64::to_bits)));
        err
    };
    assert_eq!(
        refuse(&|c| {
            c.image.pop();
        }),
        length("image_indexes", n_obs - 1, "point_indexes", n_obs)
    );
    assert_eq!(
        refuse(&|c| {
            c.uv.pop();
        }),
        length("uv", n_obs - 1, "point_indexes", n_obs)
    );
    assert_eq!(
        refuse(&|c| {
            c.trans.pop();
        }),
        length("translations", N_IMG - 1, "quaternions", N_IMG)
    );
    assert_eq!(
        refuse(&|c| {
            c.posed.pop();
        }),
        length("posed", N_IMG - 1, "quaternions", N_IMG)
    );
    assert_eq!(
        refuse(&|c| c.images = Some(vec![true; 3])),
        length("images", 3, "quaternions", N_IMG)
    );
    assert_eq!(
        refuse(&|c| c.flags = Some(vec![false; 2])),
        length("point_at_infinity", 2, "points", n_pts)
    );
    assert_eq!(
        refuse(&|c| {
            c.points.pop();
        }),
        GrowthStepError::PointIndex {
            index: sc
                .point
                .iter()
                .position(|&p| p as usize == n_pts - 1)
                .unwrap(),
            point: n_pts as u32 - 1,
            point_count: n_pts - 1,
        }
    );
    assert_eq!(
        refuse(&|c| c.image[4] = 40),
        GrowthStepError::ImageIndex {
            index: 4,
            image: 40,
            image_count: N_IMG,
        }
    );
    assert_eq!(
        refuse(&|c| c.point.swap(0, n_obs - 1)),
        GrowthStepError::PointIndexesDecrease { index: 1 }
    );
    assert!(matches!(
        refuse(&|c| {
            c.cam.rolling_shutter = Some(RollingShutter {
                scanlines: RollingShutterScanlines::Rows,
                rates: [1e-3, 0.0, 0.0],
            })
        }),
        GrowthStepError::Camera(_)
    ));
    // A covisibility of another number of images (here, the call's arrays
    // have one image more than it covers).
    let mut quats = sc.quats.clone();
    quats.push(UnitQuaternion::identity());
    let mut trans = sc.trans.clone();
    trans.push(Vector3::zeros());
    let mut posed = sc.posed.clone();
    posed.push(false);
    let mut points = sc.points.clone();
    assert_eq!(
        resect_images_most_correspondences_first(
            &sc.cam,
            &sc.point,
            &sc.image,
            &sc.uv,
            None,
            &mut quats,
            &mut trans,
            &mut posed,
            &mut points,
            None,
            &[],
            Some(&cv),
            &options,
            &Progress::none(),
        )
        .unwrap_err(),
        GrowthStepError::CovisibilityImageCount {
            covisibility_images: N_IMG,
            image_count: N_IMG + 1,
        }
    );
    assert_eq!(
        refuse(&|c| c.trans[1].y = f64::NAN),
        GrowthStepError::NonFinitePose { image: 1 }
    );
    // An unposed image's pose is not read, so it is not checked.
    let (out, _) = {
        let mut sc_nan = sc.clone();
        sc_nan.trans[7] = Vector3::from([f64::NAN; 3]);
        let r = sc_nan.run_with(None, None, &[], Some(&cv), &options, &Progress::none());
        (r.0.map(|o| o.resected.len()), ())
    };
    assert_eq!(out, Ok(N_IMG - 2));
    for value in [-0.1, f64::NAN, f64::INFINITY] {
        let err = refuse(&|c| c.options.accept_gate = value);
        assert!(
            matches!(err, GrowthStepError::AcceptGate { value: v } if v.to_bits() == value.to_bits()),
            "{err:?}"
        );
    }
    let err = refuse(&|c| c.accepted = vec![0.5, 1.5]);
    assert_eq!(
        err,
        GrowthStepError::AcceptedInlierFraction {
            index: 1,
            value: 1.5
        }
    );
    assert!(matches!(
        refuse(&|c| c.accepted = vec![f64::NAN]),
        GrowthStepError::AcceptedInlierFraction { index: 0, .. }
    ));
}

/// The arguments of one call, for a test to change one of them.
struct Call {
    cam: CameraIntrinsics,
    point: Vec<u32>,
    image: Vec<u32>,
    uv: Vec<[f64; 2]>,
    images: Option<Vec<bool>>,
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    posed: Vec<bool>,
    points: Vec<[f64; 3]>,
    flags: Option<Vec<bool>>,
    accepted: Vec<f64>,
    options: MostCorrespondencesFirstOptions,
}
