// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Synthetic captures shared by the tests of the rotation-only start and of
//! `rotation_init`.

use nalgebra::{Matrix3, Vector3};

use crate::camera::CameraModel;
use crate::geometry::rotation::{polar_rotation, rotation_angle};
use crate::CameraIntrinsics;

pub(crate) const W: u32 = 1000;
pub(crate) const H: u32 = 1000;
pub(crate) const F0: f64 = 800.0;

/// Deterministic LCG so fixtures need no `rand` and are bitwise-stable.
pub(crate) struct Lcg(pub(crate) u64);

impl Lcg {
    pub(crate) fn next_f64(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    pub(crate) fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    pub(crate) fn gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

pub(crate) fn ry(a: f64) -> Matrix3<f64> {
    let (s, c) = a.sin_cos();
    Matrix3::new(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)
}
pub(crate) fn rx(a: f64) -> Matrix3<f64> {
    let (s, c) = a.sin_cos();
    Matrix3::new(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
}

pub(crate) fn test_cam() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: F0,
            principal_point_x: W as f64 / 2.0,
            principal_point_y: H as f64 / 2.0,
        },
        width: W,
        height: H,
        rolling_shutter: None,
    }
}

/// A ground-truth camera in the canonical convention (looks along -Z):
/// world-to-camera rotation and camera center (`x_cam = R (X - C)`).
pub(crate) struct Pose {
    pub(crate) r: Matrix3<f64>,
    pub(crate) c: Vector3<f64>,
}

impl Pose {
    pub(crate) fn project(&self, cam: &CameraIntrinsics, x: Vector3<f64>) -> Option<[f64; 2]> {
        let pc = self.r * (x - self.c);
        if pc.z >= -1e-6 {
            return None;
        }
        let (u, v) = cam.ray_to_pixel([pc.x, pc.y, pc.z])?;
        if !(0.0..W as f64).contains(&u) || !(0.0..H as f64).contains(&v) {
            return None;
        }
        Some([u, v])
    }
}

/// Flat cluster-observation arrays plus scene bookkeeping.
pub(crate) struct Scene {
    pub(crate) cluster: Vec<u32>,
    pub(crate) image: Vec<u32>,
    pub(crate) pos: Vec<[f64; 2]>,
    pub(crate) poses: Vec<Pose>,
    /// World point per assigned cluster id.
    pub(crate) world: Vec<Vector3<f64>>,
    /// First cluster id belonging to the far cloud (near cids are below it).
    pub(crate) far_cid_start: u32,
}

/// Far-field-rich capture: cameras strung along +X panning across the scene,
/// a near cloud (strong parallax) and a distant cloud (parallax below the
/// homography gate). Every world point visible in >= 2 images becomes one
/// cluster observed in all of them.
pub(crate) fn far_field_scene(
    n_img: usize,
    n_near: usize,
    n_far: usize,
    noise: f64,
    rng: &mut Lcg,
) -> Scene {
    let cam = test_cam();
    let mid = (n_img - 1) as f64 / 2.0;
    let poses: Vec<Pose> = (0..n_img)
        .map(|i| {
            let pan = (i as f64 - mid) * 0.04;
            let tilt = rng.uniform(-0.01, 0.01);
            Pose {
                r: rx(tilt) * ry(pan),
                c: Vector3::new((i as f64 - mid) * 0.4, rng.uniform(-0.05, 0.05), 0.0),
            }
        })
        .collect();

    // Near cloud in front of the rig (canonical: in front is z < 0), then the
    // far cloud at ~5000 units — parallax over the full camera spread stays
    // under a pixel.
    let mut world_all: Vec<Vector3<f64>> = Vec::new();
    for _ in 0..n_near {
        world_all.push(Vector3::new(
            rng.uniform(-4.0, 4.0),
            rng.uniform(-4.0, 4.0),
            rng.uniform(-9.0, -4.0),
        ));
    }
    let far_world_start = world_all.len();
    for _ in 0..n_far {
        let dir = Vector3::new(rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4), -1.0).normalize();
        world_all.push(dir * rng.uniform(4000.0, 6000.0));
    }

    let mut scene = Scene {
        cluster: Vec::new(),
        image: Vec::new(),
        pos: Vec::new(),
        poses,
        world: Vec::new(),
        far_cid_start: 0,
    };
    let mut next_cid = 0u32;
    for (w_idx, &x) in world_all.iter().enumerate() {
        let members: Vec<(u32, [f64; 2])> = (0..n_img)
            .filter_map(|i| scene.poses[i].project(&cam, x).map(|p| (i as u32, p)))
            .collect();
        if members.len() < 2 {
            continue;
        }
        if w_idx == far_world_start {
            scene.far_cid_start = next_cid;
        }
        for (img, p) in members {
            scene.cluster.push(next_cid);
            scene.image.push(img);
            scene
                .pos
                .push([p[0] + noise * rng.gaussian(), p[1] + noise * rng.gaussian()]);
        }
        scene.world.push(x);
        next_cid += 1;
    }
    // The sentinel above sets far_cid_start unless the first far point was
    // dropped for visibility; fall back to counting near clusters.
    if scene.far_cid_start == 0 {
        scene.far_cid_start = scene.world.iter().take_while(|w| w.norm() < 100.0).count() as u32;
    }
    scene
}

/// Gauge-align estimated rotations to ground truth (`est ≈ gt · G`) and
/// return per-image angular errors in degrees.
pub(crate) fn aligned_rotation_errors(gt: &[Matrix3<f64>], est: &[Matrix3<f64>]) -> Vec<f64> {
    let mut sum = Matrix3::<f64>::zeros();
    for (g, e) in gt.iter().zip(est) {
        sum += g.transpose() * e;
    }
    let gauge = polar_rotation(&sum).unwrap();
    gt.iter()
        .zip(est)
        .map(|(g, e)| rotation_angle(&(e * (g * gauge).transpose())).to_degrees())
        .collect()
}

/// Similarity (s, R, t) mapping `xs` onto `ys` by least squares (Umeyama
/// without the scale-correction refinement — adequate for near-exact fits),
/// returning per-point residual norms and the spread of `ys`.
pub(crate) fn similarity_residuals(xs: &[Vector3<f64>], ys: &[Vector3<f64>]) -> (Vec<f64>, f64) {
    let n = xs.len() as f64;
    let cx = xs.iter().sum::<Vector3<f64>>() / n;
    let cy = ys.iter().sum::<Vector3<f64>>() / n;
    let mut cov = Matrix3::<f64>::zeros();
    let mut var_x = 0.0;
    for (x, y) in xs.iter().zip(ys) {
        cov += (y - cy) * (x - cx).transpose();
        var_x += (x - cx).norm_squared();
    }
    let r = polar_rotation(&cov).unwrap();
    let s = (r.transpose() * cov).trace() / var_x.max(1e-300);
    let res = xs
        .iter()
        .zip(ys)
        .map(|(x, y)| ((y - cy) - s * (r * (x - cx))).norm())
        .collect();
    let spread = (ys.iter().map(|y| (y - cy).norm_squared()).sum::<f64>() / n).sqrt();
    (res, spread)
}
