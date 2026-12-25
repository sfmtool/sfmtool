// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The crops' grid, the views' angles to it, and the renders.

use std::sync::Mutex;

use nalgebra::{Matrix3, Point3, Vector3};

use crate::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
use crate::camera::sampler::{RegionPool, ViewRegions};
use crate::camera::{CameraIntrinsics, CameraModel, TiledPhotograph, PHOTOGRAPH_TILE_SIZE};
use crate::geometry::{RigidTransform, RotQuaternion};
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;

use super::{render_crops, Crop, CropGrid};

/// The photographs' side, pixels.
const IMAGE_SIDE: u32 = 160;
/// The cameras' focal length, pixels.
const FOCAL: f64 = 200.0;
/// How far each camera stands from the point.
const DISTANCE: f64 = 4.0;
/// The patch half-extent of the grids.
const HALF_EXTENT: f64 = 0.25;
/// The grids' sample spacing: one pixel of a camera facing the plane.
const SPACING: f64 = DISTANCE / FOCAL;
/// The largest view angle the tests take, degrees.
const MAX_ANGLE_DEG: f64 = 80.0;

fn pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: f64::from(IMAGE_SIDE) / 2.0,
            principal_point_y: f64::from(IMAGE_SIDE) / 2.0,
        },
        width: IMAGE_SIDE,
        height: IMAGE_SIDE,
        rolling_shutter: None,
    }
}

/// The world-to-camera pose of a camera at `centre` looking at the origin,
/// in the camera frame the models use (`-z` forward, `+y` up).
fn looking_at_origin(centre: Vector3<f64>) -> RigidTransform {
    let back = centre.normalize();
    let up = (Vector3::y() - back * back.y).normalize();
    let right = up.cross(&back);
    let r = Matrix3::from_rows(&[right.transpose(), up.transpose(), back.transpose()]);
    RigidTransform {
        rotation: RotQuaternion::from_rotation_matrix(r),
        translation: -(r * centre),
    }
}

/// The photograph of `IMAGE_SIDE` pixels a side whose grey at each pixel is
/// `grey`'s.
fn photograph(grey: impl Fn(u32, u32) -> f64) -> TiledPhotograph {
    let data = (0..IMAGE_SIDE)
        .flat_map(|row| (0..IMAGE_SIDE).map(move |col| (col, row)))
        .map(|(col, row)| grey(col, row).round().clamp(0.0, 255.0) as u8)
        .collect();
    let image = ImageU8::new(IMAGE_SIDE, IMAGE_SIDE, 1, data).unwrap();
    TiledPhotograph::cut(
        &ImageU8Pyramid::build(&image, 4, Gamma::SRGB).unwrap(),
        PHOTOGRAPH_TILE_SIZE,
    )
}

/// The grid of the plane of `normal` through the origin, for a patch whose
/// axes are `axes`, with each view's angle to it.
fn grid_on(
    normal: Vector3<f64>,
    axes: [Vector3<f64>; 2],
    half_width: u32,
    views: &[ProjectedImage<'_>],
) -> (Option<CropGrid>, Vec<Option<f64>>) {
    CropGrid::new(
        Point3::origin(),
        normal,
        axes,
        HALF_EXTENT,
        SPACING,
        half_width,
        views,
        MAX_ANGLE_DEG,
    )
}

#[test]
fn views_too_oblique_or_at_the_point_are_left_out() {
    let camera = pinhole();
    let source = photograph(|_, _| 128.0);
    let at = |deg: f64| {
        let r = deg.to_radians();
        looking_at_origin(Vector3::new(r.sin(), 0.0, r.cos()) * DISTANCE)
    };
    // The last camera is centred on the point itself.
    let poses = [at(30.0), at(85.0), RigidTransform::identity()];
    let views: Vec<ProjectedImage<'_>> = poses
        .iter()
        .map(|pose| ProjectedImage {
            camera: &camera,
            cam_from_world: pose,
            source: &source,
        })
        .collect();
    let axes = [Vector3::x(), Vector3::y()];
    let (grid, angles) = grid_on(Vector3::z(), axes, 48, &views);
    assert_eq!(grid.unwrap().side(), 96);
    assert!((angles[0].unwrap() - 30.0).abs() < 1e-9, "{angles:?}");
    assert_eq!(angles[1..], [None, None]);
    // A grid of no samples is none.
    assert!(grid_on(Vector3::z(), axes, 0, &views).0.is_none());
}

/// The crops' first axis is the patch's `u` projected onto the plane; where
/// `u` is nearly the plane's normal, `v` is projected instead. The crop's
/// `u × v` is the plane's normal either way.
#[test]
fn the_crops_axes_come_from_the_patchs_axes() {
    let normal = Vector3::new(0.2, 0.0, 1.0).normalize();
    let axes_for = |u: Vector3<f64>, v: Vector3<f64>| {
        let plane = grid_on(normal, [u, v], 48, &[]).0.unwrap().plane;
        (plane.x_axis, -plane.y_axis)
    };
    let (u, v) = axes_for(Vector3::x(), Vector3::y());
    let projected = (Vector3::x() - normal * normal.x).normalize();
    assert!((u - projected).norm() < 1e-12);
    assert!((u.cross(&v) - normal).norm() < 1e-12);

    let (u, v) = axes_for(normal, Vector3::y());
    assert!((v - Vector3::y()).norm() < 1e-12, "{v:?}");
    assert!((u.cross(&v) - normal).norm() < 1e-12);
}

/// A smooth texture at plane coordinates `(a, b)`: sinusoids with wavelengths
/// of 3 to 12 pixels of a camera facing the plane, about mid-grey.
fn texture(a: f64, b: f64) -> f64 {
    let waves = 32;
    let sum: f64 = (0..waves)
        .map(|k| {
            let fraction = f64::from(k) / f64::from(waves - 1);
            let f = std::f64::consts::TAU / (SPACING * (3.0 + 9.0 * fraction));
            // Directions from the golden angle, so no two waves run alike.
            let angle = f64::from(k) * 2.399_963;
            (f * (a * angle.cos() + b * angle.sin()) + f64::from(k) * 1.7).sin()
        })
        .sum();
    128.0 + 30.0 * (2.0 / f64::from(waves)).sqrt() * sum
}

/// Two views 90° apart, rendered on the plane they photograph, show the same
/// texture at the same samples: the crops differ far less than one crop
/// differs from itself shifted by two samples.
#[test]
fn crops_on_the_photographed_plane_line_up() {
    let normal = Vector3::new(0.3, -0.2, 1.0).normalize();
    let e1 = (Vector3::x() - normal * normal.x).normalize();
    let e2 = normal.cross(&e1);
    let camera = pinhole();
    // Two cameras 45° off the normal on opposite sides.
    let captures: Vec<(RigidTransform, TiledPhotograph)> = [e1, -e1]
        .into_iter()
        .map(|side| {
            let centre = (normal + side).normalize() * DISTANCE;
            let pose = looking_at_origin(centre);
            let to_world = pose.to_rotation_matrix().transpose();
            let source = photograph(|col, row| {
                let ray = to_world
                    * Vector3::from(
                        camera
                            .pixel_to_ray(f64::from(col) + 0.5, f64::from(row) + 0.5)
                            .expect("a pinhole camera has a ray at every pixel"),
                    );
                let p = centre - ray * (normal.dot(&centre) / normal.dot(&ray));
                texture(p.dot(&e1), p.dot(&e2))
            });
            (pose, source)
        })
        .collect();
    let views: Vec<ProjectedImage<'_>> = captures
        .iter()
        .map(|(pose, source)| ProjectedImage {
            camera: &camera,
            cam_from_world: pose,
            source,
        })
        .collect();
    let (grid, angles) = grid_on(normal, [Vector3::x(), Vector3::y()], 48, &views);
    let grid = grid.unwrap();
    let pool = RegionPool::for_kernel_call();
    let regions: Vec<Mutex<ViewRegions<'_>>> = views
        .iter()
        .map(|v| Mutex::new(ViewRegions::new(v.source, &pool)))
        .collect();
    let crops: Vec<Crop> = render_crops(&grid, &views, &regions, &angles, false, &Progress::none())
        .unwrap()
        .into_iter()
        .map(Option::unwrap)
        .collect();
    let side = grid.side() as usize;
    for crop in &crops {
        let on = crop.valid.iter().filter(|&&v| v).count();
        assert!(on * 10 > 9 * side * side, "{on} of {side} squared");
        assert!((crop.angle_deg - 45.0).abs() < 1e-6);
        assert!(crop.stored.is_none());
    }
    let difference = |shift: usize| {
        let (a, b) = (crops[0].image.data(), crops[1].image.data());
        let (mut sum, mut count) = (0.0f64, 0usize);
        for r in 8..side - 8 {
            for c in 8..side - 8 - shift {
                let (i, j) = (r * side + c, r * side + c + shift);
                if crops[0].valid[i] && crops[1].valid[j] {
                    sum += f64::from((a[i] - b[j]).abs());
                    count += 1;
                }
            }
        }
        sum / count as f64 * 255.0
    };
    let aligned = difference(0);
    let shifted = difference(2);
    assert!(
        aligned < 0.25 * shifted,
        "aligned {aligned}, shifted {shifted}"
    );
}
