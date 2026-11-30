// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The stored bitmap through a patch surface ([`render_bitmap_on_surface`]),
//! on photographs of a textured surface whose shape is known.

use nalgebra::{Matrix3, Point3, Vector3};
use sfmtool_sfmr_format::{encode_patch_height, PATCH_HEIGHT_EXCLUDED};

use super::*;
use crate::camera::image::ImageU8;
use crate::camera::sampler::test_regions;
use crate::camera::{CameraIntrinsics, CameraModel, TiledPhotograph};
use crate::geometry::{RigidTransform, RotQuaternion};
use crate::reconstruction::data::value_noise;

const SIDE: u32 = 400;
const FOCAL: f64 = 500.0;
/// The patch's centre, on every surface below.
const CENTRE: [f64; 3] = [0.0, 0.0, 4.0];
/// The patch's half-extent.
const E: f64 = 0.4;
const R: usize = 16;

fn camera() -> CameraIntrinsics {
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

/// The pose of a camera at `centre` looking at the patch's centre (`-z`
/// forward, `+y` as close to world `-y` as the line of sight allows).
fn looking_at_patch(centre: [f64; 3]) -> RigidTransform {
    let centre = Vector3::from(centre);
    let forward = (Vector3::from(CENTRE) - centre).normalize();
    let hint = -Vector3::y();
    let up = (hint - forward * hint.dot(&forward)).normalize();
    let back = -forward;
    let right = up.cross(&back);
    let r = Matrix3::from_rows(&[right.transpose(), up.transpose(), back.transpose()]);
    RigidTransform {
        rotation: RotQuaternion::from_rotation_matrix(r),
        translation: -(r * centre),
    }
}

/// The patch, its normal `−z` toward the cameras, `u` along `+x` and `v`
/// along `−y`, so the place over `(s, t)` at height `h` is
/// `(s·E, −t·E, 4 − h·E)`.
fn patch() -> OrientedPatch {
    OrientedPatch::new(Point3::from(CENTRE), Vector3::x(), -Vector3::y(), [E, E])
}

/// The grey level of the surface's texture at world `(x, y)`: two octaves of
/// value noise, four and two texels across, so the sampler's footprint of
/// about a texel blurs it little and a shift of a texel changes it.
fn texture(x: f64, y: f64) -> f64 {
    128.0 + 80.0 * value_noise(x, y, 0.2, 3) + 30.0 * value_noise(x, y, 0.1, 4)
}

/// A known surface `z = depth(x, y)` and the heights that state it in the
/// patch's frame.
struct Scene {
    depth: fn(f64, f64) -> f64,
}

impl Scene {
    /// The surface's height over `(s, t)`, in half-extents along `−z`.
    fn height(&self, s: f64, t: f64) -> f64 {
        (CENTRE[2] - (self.depth)(s * E, -t * E)) / E
    }

    /// The `R × R` height codes of the surface, `excluded` texels left out.
    fn codes(&self, excluded: impl Fn(usize) -> bool) -> Vec<i8> {
        (0..R * R)
            .map(|i| {
                let s = (2 * (i % R) + 1) as f64 / R as f64 - 1.0;
                let t = 1.0 - (2 * (i / R) + 1) as f64 / R as f64;
                if excluded(i) {
                    PATCH_HEIGHT_EXCLUDED
                } else {
                    encode_patch_height(self.height(s, t)).unwrap()
                }
            })
            .collect()
    }

    /// The photograph from `pose`: each pixel the mean of a 3 x 3 grid of
    /// rays, each the texture where it meets the surface.
    fn photograph(&self, pose: &RigidTransform) -> TiledPhotograph {
        let camera = camera();
        let rot_t = pose.to_rotation_matrix().transpose();
        let centre = -(rot_t * pose.translation);
        let mut data = Vec::with_capacity((SIDE * SIDE) as usize);
        for py in 0..SIDE {
            for px in 0..SIDE {
                let mut sum = 0.0;
                for k in 0..9 {
                    let u = f64::from(px) + (f64::from(k % 3) + 0.5) / 3.0;
                    let v = f64::from(py) + (f64::from(k / 3) + 0.5) / 3.0;
                    let d = rot_t * Vector3::from(camera.pixel_to_ray(u, v));
                    // Newton on z(λ) = depth(x(λ), y(λ)) from the plane z = 4.
                    let mut lambda = (CENTRE[2] - centre.z) / d.z;
                    for _ in 0..30 {
                        let p = centre + d * lambda;
                        let g = p.z - (self.depth)(p.x, p.y);
                        let step = 1e-6;
                        let q = centre + d * (lambda + step);
                        let dg = (q.z - (self.depth)(q.x, q.y) - g) / step;
                        lambda -= g / dg;
                    }
                    let p = centre + d * lambda;
                    sum += texture(p.x, p.y);
                }
                data.push((sum / 9.0).round().clamp(0.0, 255.0) as u8);
            }
        }
        TiledPhotograph::from_image(ImageU8::new(SIDE, SIDE, 1, data))
    }
}

/// The texture at each texel's place on the surface: what a bitmap that
/// follows the surface holds.
fn truth() -> Vec<f64> {
    (0..R * R)
        .map(|i| {
            let s = (2 * (i % R) + 1) as f64 / R as f64 - 1.0;
            let t = 1.0 - (2 * (i / R) + 1) as f64 / R as f64;
            texture(s * E, -t * E)
        })
        .collect()
}

/// The RMS of the difference between a bitmap's grey and `want`, over the
/// texels whose alpha is not `0`, and how many those are.
fn rms(rgba: &[u8], want: &[f64]) -> (f64, usize) {
    let (mut sum, mut n) = (0.0, 0);
    for (k, texel) in rgba.as_chunks::<4>().0.iter().enumerate() {
        if texel[3] > 0 {
            sum += (f64::from(texel[0]) - want[k]).powi(2);
            n += 1;
        }
    }
    ((sum / n as f64).sqrt(), n)
}

/// The bitmap of the scene's patch from the camera at `centre`, through
/// `surface` (the flat render for `None`).
fn bitmap(
    photograph: &TiledPhotograph,
    pose: &RigidTransform,
    surface: Option<&BitmapSurface>,
) -> Vec<u8> {
    let camera = camera();
    let view = ProjectedImage {
        camera: &camera,
        cam_from_world: pose,
        source: photograph,
    };
    render_bitmap_on_surface(
        &patch(),
        surface,
        &view,
        &mut test_regions(photograph),
        None,
        R,
        SamplerChoice::per_view(),
        &Progress::none(),
    )
    .unwrap()
}

fn measured(scene: &Scene) -> BitmapSurface {
    BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&scene.codes(|_| false), R).unwrap(),
        visible: vec![true; R * R],
    }
}

/// From two views, the bitmap through the patch's measured surface holds the
/// texture at each texel's place on it, and the flat render does not. Each
/// `(rms_flat, rms_surface)` pair is printed for the record.
fn follows_the_surface(scene: &Scene, name: &str) {
    let want = truth();
    let surface = measured(scene);
    let mut renders = Vec::new();
    for centre in [[2.0, 0.4, 0.0], [-1.6, -0.9, 0.4]] {
        let pose = looking_at_patch(centre);
        let photograph = scene.photograph(&pose);
        let flat = bitmap(&photograph, &pose, None);
        let along = bitmap(&photograph, &pose, Some(&surface));
        let (flat_rms, flat_n) = rms(&flat, &want);
        let (along_rms, along_n) = rms(&along, &want);
        println!("{name} from {centre:?}: flat {flat_rms:.2}, surface {along_rms:.2} grey levels");
        assert_eq!((flat_n, along_n), (R * R, R * R));
        assert!(along_rms < 0.4 * flat_rms, "{along_rms} against {flat_rms}");
        assert!(along_rms < 8.0, "{along_rms}");
        renders.push((flat, along));
    }
    // The two views' surface bitmaps agree with each other, and their flat
    // ones do not.
    let grey = |rgba: &[u8]| -> Vec<f64> {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .map(|p| f64::from(p[0]))
            .collect()
    };
    let (between_flat, _) = rms(&renders[0].0, &grey(&renders[1].0));
    let (between_surface, _) = rms(&renders[0].1, &grey(&renders[1].1));
    println!("{name} between the views: flat {between_flat:.2}, surface {between_surface:.2}");
    assert!(
        between_surface < 0.4 * between_flat,
        "{between_surface} {between_flat}"
    );
}

#[test]
fn a_bitmap_through_a_tilted_plane_holds_the_texture_on_it() {
    // A plane turned 31° from the patch frame: h = −0.6·s.
    follows_the_surface(
        &Scene {
            depth: |x, _| CENTRE[2] + 0.6 * x,
        },
        "tilted plane",
    );
}

#[test]
fn a_bitmap_through_a_curved_surface_holds_the_texture_on_it() {
    // A dome rising toward the cameras: h = 0.45·(s² + t²), its centre
    // texels within a few code steps of height 0.
    follows_the_surface(
        &Scene {
            depth: |x, y| CENTRE[2] - 0.45 * E * ((x / E).powi(2) + (y / E).powi(2)),
        },
        "dome",
    );
}

#[test]
fn excluded_and_unseen_texels_carry_no_colour_and_leave_the_rest_alone() {
    let scene = Scene {
        depth: |x, _| CENTRE[2] + 0.6 * x,
    };
    let pose = looking_at_patch([1.4, 0.3, 0.0]);
    let photograph = scene.photograph(&pose);
    let whole = bitmap(&photograph, &pose, Some(&measured(&scene)));
    // Texel (3, 3) excluded, and texels (10, 2) and (12, 12) unseen by the
    // reference.
    let excluded = 3 * R + 3;
    let unseen = [10 * R + 2, 12 * R + 12];
    let mut visible = vec![true; R * R];
    visible[excluded] = false;
    for &k in &unseen {
        visible[k] = false;
    }
    let holed = BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&scene.codes(|i| i == excluded), R).unwrap(),
        visible,
    };
    let out = bitmap(&photograph, &pose, Some(&holed));
    let beside = [excluded - 1, excluded + 1, excluded - R, excluded + R];
    for k in 0..R * R {
        let (got, was) = (&out[4 * k..4 * k + 4], &whole[4 * k..4 * k + 4]);
        if k == excluded || unseen.contains(&k) {
            assert_eq!(got, [0, 0, 0, 0], "texel {k}");
        } else if beside.contains(&k) {
            // Its footprint is differenced one-sided across the surface
            // beside it, a little off the central difference.
            assert_eq!(got[3], 255);
            assert!(got[0].abs_diff(was[0]) <= 3, "texel {k}: {got:?} {was:?}");
        } else {
            assert_eq!(got, was, "texel {k}");
        }
    }
}

#[test]
fn no_surface_renders_the_flat_bitmap() {
    // `None` is the flat tile as `render_view_tile` and `bitmap_from_tile`
    // store it.
    let scene = Scene {
        depth: |x, _| CENTRE[2] + 0.6 * x,
    };
    let pose = looking_at_patch([1.4, 0.3, 0.0]);
    let photograph = scene.photograph(&pose);
    let camera = camera();
    let view = ProjectedImage {
        camera: &camera,
        cam_from_world: &pose,
        source: &photograph,
    };
    let tile = render_view_tile(
        &patch(),
        &view,
        &mut test_regions(&photograph),
        None,
        R,
        SamplerChoice::per_view(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(bitmap(&photograph, &pose, None), bitmap_from_tile(&tile));
}
