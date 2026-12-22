// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The stored bitmap through a patch surface ([`render_bitmap_on_surface`]),
//! on photographs of a textured surface whose shape is known.

use nalgebra::{Matrix3, Point3, Vector3};
use sfmtool_sfmr_format::{encode_patch_height, PATCH_HEIGHT_EXCLUDED};

use super::*;
use crate::camera::image::{Gamma, ImageU8};
use crate::camera::sampler::test_regions;
use crate::camera::{CameraIntrinsics, CameraModel, TiledPhotograph};
use crate::geometry::{RigidTransform, RotQuaternion};
use crate::patch::member_coherence::{member_zncc_matrix, MemberCoherenceParams, MemberMatrix};
use crate::patch::reference_view::render_view_tile;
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
        self.photograph_with(pose, |_, _| false)
    }

    /// [`Self::photograph`] with another texture where `stained` says, at
    /// world `(x, y)` on the surface: a stain this view alone sees.
    fn photograph_with(
        &self,
        pose: &RigidTransform,
        stained: impl Fn(f64, f64) -> bool,
    ) -> TiledPhotograph {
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
                    let d = rot_t * Vector3::from(camera.pixel_to_ray(u, v).unwrap());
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
                    sum += if stained(p.x, p.y) {
                        texture(p.x + 5.0, p.y + 3.0)
                    } else {
                        texture(p.x, p.y)
                    };
                }
                data.push((sum / 9.0).round().clamp(0.0, 255.0) as u8);
            }
        }
        TiledPhotograph::from_image(ImageU8::new(SIDE, SIDE, 1, data).unwrap(), Gamma::SRGB)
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

// ---- The observation readings through a surface ---------------------------

/// The reference observation's camera, whose render is the stored bitmap.
const REFERENCE: [f64; 3] = [2.0, 0.4, 0.0];
/// The other observations' cameras.
const OTHERS: [[f64; 3]; 2] = [[-1.6, -0.9, 0.4], [0.3, 1.8, 0.2]];

/// The tile of the scene's patch from `pose` that an observation's readings
/// are taken on, through `surface` (the flat tile for `None`).
fn observation_tile(
    photograph: &TiledPhotograph,
    pose: &RigidTransform,
    surface: Option<&BitmapSurface>,
) -> ViewTile {
    let camera = camera();
    let view = ProjectedImage {
        camera: &camera,
        cam_from_world: pose,
        source: photograph,
    };
    render_observation_tile(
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

/// The row of readings of `tile` against the stored bitmap `bitmap`.
fn reading_against(tile: &ViewTile, bitmap: &[u8]) -> crate::reconstruction::ObservationReading {
    let planes = bitmap_planes(bitmap, R).unwrap();
    let window = crate::patch::member_coherence::MemberCoherenceParams::default().window;
    let mut scorer = BitmapScorer::new(&planes, window);
    crate::patch::observation_reading::read_view_tile(tile, Some(&mut scorer), false).unwrap()
}

/// `surface` with the texels `unseen` names marked unseen.
fn with_unseen(surface: &BitmapSurface, unseen: impl Fn(usize) -> bool) -> BitmapSurface {
    let mut out = surface.clone();
    for (k, v) in out.visible.iter_mut().enumerate() {
        *v &= !unseen(k);
    }
    out
}

/// Each observation's readings through the true surface, against the stored
/// bitmap through it, come far closer to a perfect match than the flat
/// readings of the same observation, and their zoom is that of the displaced
/// mapping. Each `(flat, surface)` deficit is printed for the record.
fn readings_follow_the_surface(scene: &Scene, name: &str) {
    let surface = measured(scene);
    let reference = looking_at_patch(REFERENCE);
    let bitmap = bitmap(&scene.photograph(&reference), &reference, Some(&surface));
    for centre in OTHERS {
        let pose = looking_at_patch(centre);
        let photograph = scene.photograph(&pose);
        let flat = reading_against(&observation_tile(&photograph, &pose, None), &bitmap);
        let along = reading_against(
            &observation_tile(&photograph, &pose, Some(&surface)),
            &bitmap,
        );
        let deficit = |z: f32| 1.0 - f64::from(z);
        let (flat_d, along_d) = (
            deficit(flat.blur_matched_bitmap_zncc),
            deficit(along.blur_matched_bitmap_zncc),
        );
        println!("{name} from {centre:?}: deficit flat {flat_d:.4}, surface {along_d:.4}");
        assert!(along.is_measured() && flat.is_measured());
        assert!(flat_d > 0.05, "{flat_d}");
        assert!(along_d < 0.25 * flat_d, "{along_d} against {flat_d}");
        assert!(deficit(along.plain_bitmap_zncc) < 0.25 * deficit(flat.plain_bitmap_zncc));
        let camera = camera();
        let jacobian = crate::camera::warp_map::patch_surface_grid_jacobian(
            &patch(),
            Some(&surface.heights),
            &camera,
            &pose,
            R,
        )
        .unwrap();
        let zoom = crate::patch::observation_reading::zoom_of_jacobian(jacobian);
        assert_eq!(along.zoom, zoom.map(|z| z as f32));
        assert_ne!(along.zoom, flat.zoom);
    }
}

#[test]
fn readings_through_a_tilted_plane_match_the_bitmap_through_it() {
    readings_follow_the_surface(
        &Scene {
            depth: |x, _| CENTRE[2] + 0.6 * x,
        },
        "tilted plane",
    );
}

#[test]
fn readings_through_a_curved_surface_match_the_bitmap_through_it() {
    readings_follow_the_surface(
        &Scene {
            depth: |x, y| CENTRE[2] - 0.45 * E * ((x / E).powi(2) + (y / E).powi(2)),
        },
        "dome",
    );
}

/// A stain on the surface that one observation alone sees lowers its score
/// where its visibility bits mark the stained texels seen, and not where they
/// mark them unseen: those texels drop out of its readings.
#[test]
fn texels_an_observation_does_not_see_drop_out_of_its_readings() {
    let scene = Scene {
        depth: |x, _| CENTRE[2] + 0.6 * x,
    };
    let surface = measured(&scene);
    let reference = looking_at_patch(REFERENCE);
    let bitmap = bitmap(&scene.photograph(&reference), &reference, Some(&surface));
    // The stain covers the patch coordinates s in [-0.75, -0.125] and t in
    // [0.125, 0.75]. The texels marked unseen are those whose centres lie
    // within a texel of it, so the sampler's footprint at the stain's edge
    // falls on unseen texels too.
    let in_stain = |s: f64, t: f64, margin: f64| {
        (-0.75 - margin..=-0.125 + margin).contains(&s)
            && (0.125 - margin..=0.75 + margin).contains(&t)
    };
    let stained = |x: f64, y: f64| in_stain(x / E, -y / E, 0.0);
    let unseen = |k: usize| {
        let s = (2 * (k % R) + 1) as f64 / R as f64 - 1.0;
        let t = 1.0 - (2 * (k / R) + 1) as f64 / R as f64;
        in_stain(s, t, 2.0 / R as f64)
    };
    let masked = with_unseen(&surface, unseen);
    let pose = looking_at_patch(OTHERS[0]);
    let clean = scene.photograph(&pose);
    let dirty = scene.photograph_with(&pose, stained);
    let score = |photograph: &TiledPhotograph, surface: &BitmapSurface| {
        let tile = observation_tile(photograph, &pose, Some(surface));
        f64::from(reading_against(&tile, &bitmap).blur_matched_bitmap_zncc)
    };
    let (seen_clean, seen_dirty) = (score(&clean, &surface), score(&dirty, &surface));
    let (unseen_clean, unseen_dirty) = (score(&clean, &masked), score(&dirty, &masked));
    println!(
        "seen: clean {seen_clean:.4}, stained {seen_dirty:.4}; \
         unseen: clean {unseen_clean:.4}, stained {unseen_dirty:.4}"
    );
    // Seen, the stain multiplies the deficit many times over.
    assert!(
        1.0 - seen_dirty > 5.0 * (1.0 - seen_clean),
        "{seen_dirty} {seen_clean}"
    );
    assert!(
        (unseen_dirty - unseen_clean).abs() < 0.005,
        "{unseen_dirty} {unseen_clean}"
    );
    // The unseen texels carry no data in the tile, and the rest do.
    let tile = observation_tile(&dirty, &pose, Some(&masked));
    for k in 0..R * R {
        assert_eq!(tile.valid[k], !unseen(k), "texel {k}");
    }
}

/// A hole of excluded texels changes nothing of the tile outside it and the
/// ring of texels around it, leaves no data inside it, and does not lower
/// the tile's coverage, which is over the included texels.
#[test]
fn a_hole_changes_the_tile_only_inside_it() {
    let scene = Scene {
        depth: |x, _| CENTRE[2] + 0.6 * x,
    };
    let in_hole = |k: usize| (9..12).contains(&(k / R)) && (9..12).contains(&(k % R));
    let near_hole = |k: usize| (8..13).contains(&(k / R)) && (8..13).contains(&(k % R));
    let whole = measured(&scene);
    let holed = BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&scene.codes(in_hole), R).unwrap(),
        visible: (0..R * R).map(|k| !in_hole(k)).collect(),
    };
    let pose = looking_at_patch(OTHERS[1]);
    let photograph = scene.photograph(&pose);
    let a = observation_tile(&photograph, &pose, Some(&whole));
    let b = observation_tile(&photograph, &pose, Some(&holed));
    for k in 0..R * R {
        let (row, col) = (k / R, k % R);
        if in_hole(k) {
            assert!(!b.valid[k], "texel {k}");
            assert_eq!(b.samples[[row, col, 0]], 0);
        } else if !near_hole(k) {
            assert!(b.valid[k]);
            assert_eq!(
                b.samples[[row, col, 0]],
                a.samples[[row, col, 0]],
                "texel {k}"
            );
        }
    }
    // The excluded hole is no part of the patch, so the tile covers all of
    // it; an included texel the view does not see counts against it.
    assert_eq!(b.coverage, 1.0);
    let unseen = observation_tile(&photograph, &pose, Some(&with_unseen(&holed, |k| k == 0)));
    assert_eq!(unseen.coverage, (R * R - 10) as f64 / (R * R - 9) as f64);
}

/// An observation that sees no texel has no reading, and one that sees too
/// few texels for a score has its ellipse and no scores: the rules of a tile
/// off the photograph.
#[test]
fn an_observation_that_sees_too_little_has_no_reading_or_no_score() {
    let scene = Scene {
        depth: |x, _| CENTRE[2] + 0.6 * x,
    };
    let surface = measured(&scene);
    let reference = looking_at_patch(REFERENCE);
    let bitmap = bitmap(&scene.photograph(&reference), &reference, Some(&surface));
    let pose = looking_at_patch(OTHERS[0]);
    let photograph = scene.photograph(&pose);

    let none = with_unseen(&surface, |_| true);
    let row = reading_against(&observation_tile(&photograph, &pose, Some(&none)), &bitmap);
    assert!(!row.is_measured());
    assert!(row.plain_bitmap_zncc.is_nan() && row.blur_matched_bitmap_zncc.is_nan());
    assert!(row.zoom.iter().all(|z| z.is_nan()));
    assert_eq!(row.ellipse_axes_is_at_least, [false; 2]);

    // The four centre texels and two beside them, fewer than
    // `MIN_WINDOWED_SAMPLES` in all.
    let few = [
        7 * R + 7,
        7 * R + 8,
        8 * R + 7,
        8 * R + 8,
        6 * R + 7,
        9 * R + 8,
    ];
    assert!(few.len() < crate::patch::blur_matched::MIN_WINDOWED_SAMPLES);
    let some = with_unseen(&surface, |k| !few.contains(&k));
    let row = reading_against(&observation_tile(&photograph, &pose, Some(&some)), &bitmap);
    assert!(row.is_measured(), "{row:?}");
    assert!(row.plain_bitmap_zncc.is_nan() && row.blur_matched_bitmap_zncc.is_nan());
    assert!(row.zoom.iter().all(|z| z.is_finite()));
}

/// A patch at infinity has no heights, so its observation's tile is the flat
/// tile with its excluded and unseen texels left without data.
#[test]
fn a_patch_at_infinity_leaves_out_only_its_excluded_and_unseen_texels() {
    let scene = Scene {
        depth: |_, _| CENTRE[2],
    };
    let pose = looking_at_patch([0.4, 0.2, 0.0]);
    let photograph = scene.photograph(&pose);
    let camera = camera();
    let view = ProjectedImage {
        camera: &camera,
        cam_from_world: &pose,
        source: &photograph,
    };
    // A patch a tenth of a radian across, in the direction of the scene's
    // patch from the camera.
    let rot_t = pose.to_rotation_matrix().transpose();
    let camera_centre = -(rot_t * pose.translation);
    let direction = Vector3::from(CENTRE) - camera_centre;
    let patch = OrientedPatch::from_infinity_direction(
        Point3::from(direction.normalize()),
        -Vector3::y(),
        [0.05, 0.05],
    );
    let excluded = |k: usize| k % R < 3;
    let codes: Vec<i8> = (0..R * R)
        .map(|k| {
            if excluded(k) {
                PATCH_HEIGHT_EXCLUDED
            } else {
                0
            }
        })
        .collect();
    let surface = BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&codes, R).unwrap(),
        visible: (0..R * R).map(|k| !excluded(k) && k / R != 5).collect(),
    };
    let render = |surface: Option<&BitmapSurface>| {
        render_observation_tile(
            &patch,
            surface,
            &view,
            &mut test_regions(&photograph),
            None,
            R,
            SamplerChoice::per_view(),
            &Progress::none(),
        )
        .unwrap()
    };
    let (flat, along) = (render(None), render(Some(&surface)));
    assert_eq!(flat.coverage, 1.0);
    for k in 0..R * R {
        let (row, col) = (k / R, k % R);
        assert_eq!(along.valid[k], surface.visible[k], "texel {k}");
        if surface.visible[k] && col > 3 {
            assert_eq!(along.samples[[row, col, 0]], flat.samples[[row, col, 0]]);
        }
    }
    assert_eq!(along.jacobian, flat.jacobian);
    let row = crate::patch::observation_reading::read_view_tile(&along, None, false).unwrap();
    assert!(row.is_measured() && row.zoom.iter().all(|z| z.is_finite()));
}

/// The scores leave out the stored bitmap's texels without colour: where the
/// reference does not see a block of texels, a photograph of another
/// observation that differs only under that block, a texel and a half inside
/// it, scores the same against the bitmap, through `bitmap_planes` and
/// `stored_bitmap_planes` alike, while its own ellipse reads the difference.
#[test]
fn scores_leave_out_the_texels_the_bitmap_has_no_colour_at() {
    let scene = Scene {
        depth: |x, _| CENTRE[2] + 0.6 * x,
    };
    let surface = measured(&scene);
    // Rows and columns 3 to 8 unseen by the reference.
    let in_block = |k: usize| (3..9).contains(&(k / R)) && (3..9).contains(&(k % R));
    let reference = looking_at_patch(REFERENCE);
    let bitmap = bitmap(
        &scene.photograph(&reference),
        &reference,
        Some(&with_unseen(&surface, in_block)),
    );
    for k in 0..R * R {
        assert_eq!(bitmap[4 * k + 3] == 0, in_block(k), "texel {k}");
    }
    // The block covers s in [-0.625, 0.125] and t in [-0.125, 0.625]; the
    // stain covers it less a texel and a half (6 px or more in the
    // photograph) on every side, so no counted texel's sampler footprint
    // reaches it.
    let stained = |x: f64, y: f64| {
        let (s, t) = (x / E, -y / E);
        (-0.4375..=-0.0625).contains(&s) && (0.0625..=0.4375).contains(&t)
    };
    let pose = looking_at_patch(OTHERS[0]);
    let clean = observation_tile(&scene.photograph(&pose), &pose, Some(&surface));
    let dirty = observation_tile(
        &scene.photograph_with(&pose, stained),
        &pose,
        Some(&surface),
    );
    assert_ne!(clean.samples, dirty.samples, "the stain is in the tile");
    for k in (0..R * R).filter(|&k| !in_block(k)) {
        let at = [k / R, k % R, 0];
        assert_eq!(clean.samples[at], dirty.samples[at], "texel {k}");
    }
    let stored = ndarray::Array3::from_shape_vec((R, R, 4), bitmap.clone()).unwrap();
    let window = crate::patch::member_coherence::MemberCoherenceParams::default().window;
    for planes in [
        bitmap_planes(&bitmap, R).unwrap(),
        stored_bitmap_planes(stored.view()).unwrap(),
    ] {
        let score = |tile: &ViewTile| {
            let mut scorer = BitmapScorer::new(&planes, window);
            crate::patch::observation_reading::read_view_tile(tile, Some(&mut scorer), false)
                .unwrap()
        };
        let (a, b) = (score(&clean), score(&dirty));
        println!(
            "plain {} / {}, blur-matched {} / {}, axes {:?} / {:?}",
            a.plain_bitmap_zncc,
            b.plain_bitmap_zncc,
            a.blur_matched_bitmap_zncc,
            b.blur_matched_bitmap_zncc,
            a.ellipse_axes,
            b.ellipse_axes
        );
        assert!(a.plain_bitmap_zncc.is_finite());
        assert_eq!(a.plain_bitmap_zncc, b.plain_bitmap_zncc);
        assert_eq!(a.blur_matched_bitmap_zncc, b.blur_matched_bitmap_zncc);
        assert_ne!(
            a.ellipse_axes, b.ellipse_axes,
            "the ellipse reads the stain"
        );
    }
}

/// A sample shows the surface where the texel under it is included and seen,
/// on the surface's own grid and on another, and a render of no samples, or a
/// sample past the render's last, shows none of it rather than panicking.
#[test]
fn a_sample_shows_the_surface_where_its_texel_is_included_and_seen() {
    let mut codes = vec![0i8; 4];
    codes[0] = PATCH_HEIGHT_EXCLUDED;
    let surface = BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&codes, 2).unwrap(),
        visible: vec![false, true, false, true],
    };
    let same: Vec<bool> = (0..4).map(|k| surface.shows_sample(k, 2)).collect();
    assert_eq!(same, [false, true, false, true]);
    // At 4 a side, each texel lies under the 2 x 2 samples nearest it.
    let wide: Vec<bool> = (0..16).map(|k| surface.shows_sample(k, 4)).collect();
    let want: Vec<bool> = (0..16).map(|k| (k % 4) >= 2).collect();
    assert_eq!(wide, want);
    assert!(!surface.shows_sample(0, 0));
    assert!(!surface.shows_sample(16, 4));
}

// ---- Member coherence and the reference-view rule through a surface ---------

/// The scene's three observations, the reference camera first: each one's
/// pose and photograph.
fn observed(scene: &Scene) -> Vec<(RigidTransform, TiledPhotograph)> {
    std::iter::once(REFERENCE)
        .chain(OTHERS)
        .map(|centre| {
            let pose = looking_at_patch(centre);
            let photograph = scene.photograph(&pose);
            (pose, photograph)
        })
        .collect()
}

/// The views of `observed`, all through `camera`.
fn views_of<'a>(
    camera: &'a CameraIntrinsics,
    observed: &'a [(RigidTransform, TiledPhotograph)],
) -> Vec<ProjectedImage<'a>> {
    observed
        .iter()
        .map(|(pose, photograph)| ProjectedImage {
            camera,
            cam_from_world: pose,
            source: photograph,
        })
        .collect()
}

/// Each of `observed` as a member, image `i` read through its own regions.
fn members_of(observed: &[(RigidTransform, TiledPhotograph)]) -> Vec<(u32, ViewRegions<'_>)> {
    observed
        .iter()
        .enumerate()
        .map(|(i, (_, photograph))| (i as u32, test_regions(photograph)))
        .collect()
}

/// Member coherence's matrix of the scene's observations at the tiles'
/// resolution, each member through its surface in `surfaces` where given.
fn coherence_matrix(
    observed: &[(RigidTransform, TiledPhotograph)],
    surfaces: Option<&[Option<&BitmapSurface>]>,
) -> MemberMatrix {
    coherence_matrix_with(observed, surfaces, MemberCoherenceParams::default().window)
}

/// [`coherence_matrix`] with `window` for the members' window.
fn coherence_matrix_with(
    observed: &[(RigidTransform, TiledPhotograph)],
    surfaces: Option<&[Option<&BitmapSurface>]>,
    window: PatchWindow,
) -> MemberMatrix {
    let camera = camera();
    member_zncc_matrix(
        &patch(),
        &views_of(&camera, observed),
        &mut members_of(observed),
        None,
        |k| surfaces.and_then(|s| s[k]),
        &MemberCoherenceParams {
            resolution: R as u32,
            window,
            ..MemberCoherenceParams::default()
        },
        &Progress::none(),
    )
    .unwrap()
}

/// The matrix's off-diagonal entries, row-major.
fn pairs(matrix: &MemberMatrix) -> Vec<f64> {
    let k = matrix.len();
    (0..k)
        .flat_map(|i| (0..k).filter(move |&j| j != i).map(move |j| (i, j)))
        .map(|(i, j)| matrix.get(i, j))
        .collect()
}

/// The scene of a plane turned 31° from the patch frame: `h = −0.6·s`.
fn tilted_plane() -> Scene {
    Scene {
        depth: |x, _| CENTRE[2] + 0.6 * x,
    }
}

/// [`observed`] of [`tilted_plane`], ray cast once and shared by the tests
/// that read it, since the three photographs are most of their time.
fn tilted_observed() -> &'static [(RigidTransform, TiledPhotograph)] {
    static OBSERVED: std::sync::OnceLock<Vec<(RigidTransform, TiledPhotograph)>> =
        std::sync::OnceLock::new();
    OBSERVED.get_or_init(|| observed(&tilted_plane()))
}

/// Member coherence through the measured surface correlates each pair of
/// observations over the texture at the same places on it, so every pair
/// agrees far better than over the flat square, whose renders of a surface
/// tilted 31° from it disagree. A texel one member does not see leaves the
/// common support, so a member that sees less shrinks it. Each pair's
/// `(flat, surface)` ZNCC is printed for the record.
#[test]
fn pair_znccs_through_the_surface_follow_it() {
    let observed = tilted_observed();
    let surface = measured(&tilted_plane());
    let flat = coherence_matrix(observed, None);
    let through = coherence_matrix(observed, Some(&[Some(&surface); 3]));
    for (f, s) in pairs(&flat).into_iter().zip(pairs(&through)) {
        println!("pair ZNCC: flat {f:.4}, surface {s:.4}");
        assert!(s.is_finite() && f.is_finite(), "{f} {s}");
        assert!(1.0 - s < 0.25 * (1.0 - f), "surface {s} against flat {f}");
    }
    // The second observation does not see the left quarter of the surface.
    let partly = with_unseen(&surface, |k| k % R < R / 4);
    let less = coherence_matrix(
        observed,
        Some(&[Some(&surface), Some(&partly), Some(&surface)]),
    );
    assert!(
        0 < less.n_support && less.n_support < through.n_support,
        "{} against {}",
        less.n_support,
        through.n_support
    );
}

/// With no surface for any member, member coherence's matrix is the flat
/// square's, bit for bit. A flat surface every member sees whole renders the
/// flat square too, but the point is measured, so its matrix is the flat
/// square's read with every sample of the support weighted equally.
#[test]
fn pair_znccs_with_no_surface_or_a_flat_one_are_the_flat_squares() {
    let observed = tilted_observed();
    let flat = coherence_matrix(observed, None);
    let uniform = coherence_matrix_with(observed, None, PatchWindow::Uniform);
    let level = BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&[0; R * R], R).unwrap(),
        visible: vec![true; R * R],
    };
    let bits = |m: &MemberMatrix| -> Vec<u64> {
        m.zncc
            .iter()
            .chain(m.zncc_coarse.iter().flatten())
            .map(|z| z.to_bits())
            .collect()
    };
    for (surfaces, want) in [([None; 3], &flat), ([Some(&level); 3], &uniform)] {
        let same = coherence_matrix(observed, Some(&surfaces));
        assert_eq!(same.n_support, want.n_support);
        assert_eq!(bits(&same), bits(want));
    }
    assert_ne!(bits(&flat), bits(&uniform), "the window changes the matrix");
}

/// The reference-view rule given the views' surfaces reads each view's tile
/// through its surface and takes its pair ZNCCs from member coherence's
/// matrix through the same surfaces, and the stored bitmap is its pick's tile
/// through its surface. Without surfaces it reads the flat tiles.
#[test]
fn the_rule_reads_the_tiles_and_pair_znccs_through_the_surface() {
    let observed = tilted_observed();
    let surface = measured(&tilted_plane());
    // The second observation does not see two texels.
    let seen = [
        surface.clone(),
        with_unseen(&surface, |k| k == 3 || k == 4 * R + 9),
        surface.clone(),
    ];
    let surfaces: Vec<Option<BitmapSurface>> = seen.iter().cloned().map(Some).collect();
    let camera = camera();
    let views = views_of(&camera, observed);
    let keypoints: Vec<Option<[f64; 2]>> = vec![None; 3];
    let params = KeypointSubpixelParams {
        resolution: R as u32,
        ..Default::default()
    };
    let render = |surfaces: Option<&[Option<BitmapSurface>]>| {
        render_reference(
            &patch(),
            &views,
            &mut members_of(observed),
            &keypoints,
            |k| surfaces.and_then(|s| s[k].as_ref()),
            R as u32,
            params.sampler,
            &params.reference_view,
            &Progress::none(),
        )
        .unwrap()
    };
    let through = render(Some(&surfaces));
    let flat = render(None);
    let matrix = member_zncc_matrix(
        &patch(),
        &views,
        &mut members_of(observed),
        Some(&keypoints),
        |k| Some(&seen[k]),
        &MemberCoherenceParams {
            resolution: R as u32,
            sampler: params.sampler,
            ..MemberCoherenceParams::default()
        },
        &Progress::none(),
    )
    .unwrap();
    for v in 0..3 {
        let (pose, photograph) = &observed[v];
        assert_eq!(
            through.tiles[v],
            observation_tile(photograph, pose, Some(&seen[v]))
        );
        assert_eq!(flat.tiles[v], observation_tile(photograph, pose, None));
        let mut others: Vec<f64> = (0..3)
            .filter(|&j| j != v)
            .map(|j| matrix.get(v, j))
            .collect();
        others.sort_by(f64::total_cmp);
        // Two others: the median is their mean.
        let median = (others[0] + others[1]) / 2.0;
        let got = through.reading.pair_zncc[v].expect("a pair ZNCC");
        assert!(
            (got - median).abs() < 1e-12,
            "view {v}: {got} against {median}"
        );
        assert!(
            through.reading.pair_zncc[v] > flat.reading.pair_zncc[v],
            "view {v}: {:?} against {:?}",
            through.reading.pair_zncc,
            flat.reading.pair_zncc
        );
    }
    let pick = through.reading.choice.reference.expect("a pick");
    // The bitmap's views at each one's projection of the centre, as
    // `render_reference` renders a view with no keypoint.
    let at_centre: Vec<[f64; 2]> = observed
        .iter()
        .map(|(pose, _)| {
            let c = pose.transform_point_homogeneous(Vector3::from(CENTRE), 1.0);
            let (x, y) = camera.ray_to_pixel([c.x, c.y, c.z]).expect("in view");
            [x, y]
        })
        .collect();
    let stored = render_patch_bitmap(
        &patch(),
        &views,
        crate::camera::sampler::test_pool(),
        &[0, 1, 2],
        &at_centre,
        |k| surfaces[k].as_ref(),
        &params,
        &Progress::none(),
    )
    .unwrap()
    .expect("a bitmap");
    let (pose, photograph) = &observed[stored.reference];
    let camera_view = ProjectedImage {
        camera: &camera,
        cam_from_world: pose,
        source: photograph,
    };
    let expected = render_bitmap_on_surface(
        &patch(),
        Some(&seen[stored.reference]),
        &camera_view,
        &mut test_regions(photograph),
        Some(at_centre[stored.reference]),
        R,
        params.sampler,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(stored.rgba, expected);
    assert_eq!(
        stored.reference, pick,
        "the keypoint at the centre picks alike"
    );
}

/// A member's share of the patch is taken over the surface's included
/// texels: with the left half of the square excluded, every member still
/// passes the validity gate and every pair is scored, while a member that
/// does not see most of the included half is left unscored.
#[test]
fn a_member_s_share_is_of_the_included_texels() {
    let scene = tilted_plane();
    let observed = tilted_observed();
    let half = BitmapSurface {
        heights: PatchSurfaceHeights::from_codes(&scene.codes(|k| k % R < R / 2), R).unwrap(),
        visible: vec![true; R * R],
    };
    let scored = coherence_matrix(observed, Some(&[Some(&half); 3]));
    assert!(scored.n_support > 0);
    for z in pairs(&scored) {
        assert!(z.is_finite(), "{:?}", pairs(&scored));
    }
    // The third member sees only the top quarter of the included half.
    let little = with_unseen(&half, |k| k / R >= R / 4);
    let dropped = coherence_matrix(observed, Some(&[Some(&half), Some(&half), Some(&little)]));
    assert!(dropped.get(0, 1).is_finite());
    assert!(dropped.get(0, 2).is_nan() && dropped.get(1, 2).is_nan());
}
