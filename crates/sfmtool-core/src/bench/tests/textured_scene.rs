// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Textured surfaces through one point, seen by pinholes that look at the
//! point from around it, which the tests of the masked-plane normal and of
//! the steps that use its surfaces are decided against.

use super::scene::{fixture_of, Scene, WORLD};
use super::*;
use crate::camera::CameraModel;

/// The photographs' side, pixels.
const SIDE: u32 = 160;
/// The cameras' focal length, pixels.
const FOCAL: f64 = 200.0;
/// How far each camera stands from the point.
pub(super) const DISTANCE: f64 = 4.0;
/// The patch half-extent: 12.5 px in a view facing the plane from
/// [`DISTANCE`].
const HALF: f64 = 0.25;

pub(super) fn camera() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: f64::from(SIDE) / 2.0,
            principal_point_y: f64::from(SIDE) / 2.0,
        },
        width: SIDE,
        height: SIDE,
        rolling_shutter: None,
    }
}

/// Two unit vectors perpendicular to the unit `n` and to each other.
pub(super) fn basis(n: Vector3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let hint = if n.x.abs() < 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let a = (hint - n * n.dot(&hint)).normalize();
    (a, n.cross(&a))
}

/// `n` turned by `deg` degrees toward the azimuth `azimuth_deg` about it.
pub(super) fn tilted(n: Vector3<f64>, deg: f64, azimuth_deg: f64) -> Vector3<f64> {
    let (a, b) = basis(n);
    let (t, p) = (deg.to_radians(), azimuth_deg.to_radians());
    (n * t.cos() + (a * p.cos() + b * p.sin()) * t.sin()).normalize()
}

pub(super) fn degrees(a: Vector3<f64>, b: Vector3<f64>) -> f64 {
    a.normalize()
        .cross(&b.normalize())
        .norm()
        .atan2(a.normalize().dot(&b.normalize()))
        .to_degrees()
}

/// Camera centres `distance` from the point, `from` degrees off `axis`
/// toward each of `azimuths`.
pub(super) fn centres(
    axis: Vector3<f64>,
    from: f64,
    azimuths: &[f64],
    distance: f64,
) -> Vec<[f64; 3]> {
    azimuths
        .iter()
        .map(|&p| {
            let c = WORLD.coords + tilted(axis, from, p) * distance;
            [c.x, c.y, c.z]
        })
        .collect()
}

/// A smooth texture of `contrast` grey levels standard deviation: 24
/// sinusoids with wavelengths of 3 to 12 px of a view facing it from
/// [`DISTANCE`], times `scale`.
pub(super) fn texture(a: f64, b: f64, contrast: f64, scale: f64) -> f64 {
    const WAVES: usize = 24;
    let pixel = DISTANCE / FOCAL * scale;
    let amplitude = contrast * (2.0 / WAVES as f64).sqrt();
    (0..WAVES)
        .map(|k| {
            let fraction = k as f64 / (WAVES - 1) as f64;
            let wavelength = pixel * (3.0 + 9.0 * fraction);
            // Directions and phases from the golden angle, so no two waves
            // run alike.
            let angle = k as f64 * 2.399_963;
            let phase = k as f64 * 1.7;
            let f = std::f64::consts::TAU / wavelength;
            amplitude * (f * (a * angle.cos() + b * angle.sin()) + phase).sin()
        })
        .sum()
}

/// White noise of `sd` grey levels, the same for the same ray.
pub(super) fn grain(c: [f64; 3], d: [f64; 3], sd: f64) -> f64 {
    let mut h = 0xC0FF_EE00_u64;
    for v in c.iter().chain(&d) {
        h = (h ^ v.to_bits()).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 31;
    }
    let u = (h >> 11) as f64 / (1u64 << 53) as f64;
    // A uniform draw of the same variance.
    sd * 3f64.sqrt() * (2.0 * u - 1.0)
}

/// The distance along the ray from `c` along unit `d` to the plane through
/// `WORLD` with unit normal `n`, where it meets it in front.
pub(super) fn meet(c: Vector3<f64>, d: Vector3<f64>, n: Vector3<f64>) -> Option<f64> {
    let along = n.dot(&d);
    let t = n.dot(&(WORLD.coords - c)) / along;
    (along.abs() > 1e-12 && t > 0.0).then_some(t)
}

/// A textured plane through `WORLD` with unit normal `n`.
pub(super) fn plane(
    n: Vector3<f64>,
    contrast: f64,
    noise: f64,
) -> impl Fn([f64; 3], [f64; 3]) -> f64 {
    let (e1, e2) = basis(n);
    move |c, d| {
        let (cv, dv) = (Vector3::from(c), Vector3::from(d));
        let value = match meet(cv, dv, n) {
            Some(t) => {
                let p = cv + dv * t - WORLD.coords;
                128.0 + texture(p.dot(&e1), p.dot(&e2), contrast, 1.0)
            }
            None => 128.0,
        };
        value + grain(c, d, noise)
    }
}

/// Every image of `scene` observing one point at `WORLD`, on a patch facing
/// `facing`.
pub(super) fn edited_of(scene: &Scene, facing: Vector3<f64>) -> EditedReconstruction {
    edited_with_half_extent(scene, facing, HALF)
}

/// [`edited_of`] with a patch of half-extent `half`.
pub(super) fn edited_with_half_extent(
    scene: &Scene,
    facing: Vector3<f64>,
    half: f64,
) -> EditedReconstruction {
    let (_, up) = basis(facing);
    let patch = OrientedPatch::from_center_normal(WORLD, facing, up, [half, half]);
    let observing: Vec<u32> = (0..scene.len() as u32).collect();
    EditedReconstruction::new(Arc::new(fixture_of(scene, WORLD, 1.0, &observing, &patch)))
}

/// The fixture's track with its normal set to `normal`.
pub(super) fn track_facing(edited: &EditedReconstruction, normal: Vector3<f64>) -> EditableTrack {
    let (bench, label) = bench_with_point(edited, 0);
    let track = track_of(&bench, &label);
    let (tilted, _) = tilt_patch(&track, edited, normal).expect("a finite track");
    assert!(degrees(patch_frame_of(&tilted).normal(), normal) < 1e-6);
    tilted
}

/// The plane's true normal, and four cameras 25° off it, 90° apart in
/// azimuth: pairs 35° and 50° apart.
pub(super) fn truth() -> Vector3<f64> {
    Vector3::new(0.2, -0.1, -1.0).normalize()
}

pub(super) fn four_views() -> Vec<[f64; 3]> {
    centres(truth(), 25.0, &[0.0, 90.0, 180.0, 270.0], DISTANCE)
}
