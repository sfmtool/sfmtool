// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch surface the masked-plane normal measures, through
//! [`refine_normals`], on synthetic surfaces: a plane, which stays flat and
//! is seen whole by every view, and a roof whose two halves fall away from a
//! ridge through the point, which checks the sign and size of the heights
//! whichever observation the stored bitmap is rendered from.

use super::scene::{Scene, WORLD};
use super::textured_scene::{basis, camera, degrees, edited_of, four_views, texture, truth};
use super::*;
use crate::bench::{
    refine_normals, MaskedPlaneSurface, NormalTurned, RefineNormalsOptions, RefineNormalsOutcome,
    RefineNormalsStep,
};
use sfmtool_sfmr_format::{decode_patch_height, unpack_visibility_bits, PatchSurfaceStatus};

/// The patch half-extent of [`edited_of`]'s point.
const HALF: f64 = 0.25;

/// What one run left of its one point: the value, the height codes, the
/// bits of each observation, and the frame's half-vectors.
struct Measured {
    out: SfmrReconstruction,
    codes: Vec<i8>,
    bits: Vec<Vec<bool>>,
    u: Vector3<f64>,
    v: Vector3<f64>,
}

impl Measured {
    /// The included texels.
    fn included(&self) -> Vec<bool> {
        self.codes
            .iter()
            .map(|&c| decode_patch_height(c).is_some())
            .collect()
    }

    /// The share of the included texels set in each observation's bits,
    /// and whether any excluded texel has its bit set.
    fn set_shares(&self) -> (Vec<f64>, bool) {
        let included = self.included();
        let n = included.iter().filter(|&&i| i).count() as f64;
        let shares = self
            .bits
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&included)
                    .filter(|(b, i)| **b && **i)
                    .count() as f64
                    / n
            })
            .collect();
        let stray = self
            .bits
            .iter()
            .any(|row| row.iter().zip(&included).any(|(b, i)| *b && !*i));
        (shares, stray)
    }
}

/// Refine the point of `scene` facing `facing` with the masked-plane
/// normal, its stored bitmap's reference observation `reference` where
/// given, in a value that stores patch bitmaps where `bitmaps` and in one
/// that stores none otherwise, and read back its measured surface.
fn measure(scene: &Scene, facing: Vector3<f64>, reference: Option<i32>, bitmaps: bool) -> Measured {
    let mut recon = (*edited_of(scene, facing).base).clone();
    if bitmaps {
        recon = super::scene::with_columns(recon, super::BITMAP_R);
    }
    // Patch surfaces are the value's mode: it holds them, every point
    // unmeasured.
    recon = super::scene::with_unmeasured_surfaces(recon, super::BITMAP_R);
    if let Some(r) = reference {
        recon.point_set.reference_observations = Some(vec![r]);
    }
    let (out, report) = refine_normals(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &RefineNormalsOptions {
            step: RefineNormalsStep::MaskedPlane(Default::default()),
            point_indexes: None,
        },
        &Progress::none(),
    )
    .expect("the run refines");
    let surface = surface_of(&report);
    assert!(
        matches!(surface, MaskedPlaneSurface::Measured { .. }),
        "{surface:?}"
    );
    out.point_set
        .validate_patch_surface()
        .expect("the surface keeps the format's rules");
    let surface = out.point_set.patch_surface().expect("a patch surface");
    assert_eq!(surface.status_of(0), Some(PatchSurfaceStatus::Measured));
    let r = surface.resolution;
    let codes: Vec<i8> = surface
        .height_codes_y_x
        .index_axis(ndarray::Axis(0), 0)
        .iter()
        .copied()
        .collect();
    let MaskedPlaneSurface::Measured { included_texels } = surface_of(&report) else {
        unreachable!("checked above")
    };
    assert_eq!(
        included_texels as usize,
        codes
            .iter()
            .filter(|&&c| decode_patch_height(c).is_some())
            .count()
    );
    let bits = (0..surface.visibility_y_x_bits.nrows())
        .map(|k| {
            unpack_visibility_bits(
                surface.visibility_y_x_bits.row(k).as_slice().unwrap(),
                r * r,
            )
        })
        .collect();
    let f = out.point_set.stored_patch_frame(0).expect("a frame");
    let vector = |a: [f32; 3]| Vector3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
    Measured {
        codes,
        bits,
        u: vector(f.u),
        v: vector(f.v),
        out,
    }
}

fn surface_of(report: &crate::bench::RefineNormalsReport) -> MaskedPlaneSurface {
    match report.point(0).expect("a status").outcome {
        RefineNormalsOutcome::Turned {
            by: NormalTurned::MaskedPlane { surface, .. },
            ..
        } => surface.expect("a value that holds patch surfaces measures one"),
        ref other => panic!("{other:?}"),
    }
}

/// A plane, from a start 5° off it, in a value that stores no patch
/// bitmaps (a minimal file): flat within a tenth of a half-extent, nearly all
/// of the square included, the centre at 0, every observation seeing every
/// included texel and none excluded, each observation's readings read with
/// no scores, as a point with no stored bitmap has none, and the saved file
/// valid. In a value that stores bitmaps, the point's bitmap carries colour
/// at every included texel.
#[test]
fn a_plane_is_measured_flat_and_seen_whole_by_every_view() {
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        super::textured_scene::plane(truth(), 30.0, 2.0),
    );
    let start = super::textured_scene::tilted(truth(), 5.0, 30.0);
    let measured = measure(&scene, start, Some(3), false);
    let normal = measured.u.cross(&measured.v);
    assert!(
        degrees(normal, truth()) < 1.0,
        "{}",
        degrees(normal, truth())
    );
    let heights: Vec<f64> = measured
        .codes
        .iter()
        .filter_map(|&c| decode_patch_height(c))
        .map(f64::from)
        .collect();
    assert!(
        heights.len() as f64 > 0.95 * measured.codes.len() as f64,
        "{} included",
        heights.len()
    );
    let worst = heights.iter().fold(0.0f64, |m, h| m.max(h.abs()));
    assert!(worst < 0.1, "{worst}");
    let r = (measured.codes.len() as f64).sqrt() as usize;
    let centre: Vec<f64> = sfmtool_sfmr_format::centre_texels(r)
        .iter()
        .filter_map(|&(y, x)| decode_patch_height(measured.codes[y * r + x]))
        .map(f64::from)
        .collect();
    let mean = centre.iter().sum::<f64>() / centre.len() as f64;
    assert!(mean.abs() < 0.002, "{mean}");
    // Nothing hides a plane from a view in front of it.
    let (shares, stray) = measured.set_shares();
    assert!(shares.iter().all(|&s| s == 1.0), "{shares:?}");
    assert!(!stray, "a bit is set at an excluded texel");

    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join("measured.sfmr");
    measured
        .out
        .save(&path, &Progress::none())
        .expect("the value saves");
    let (valid, errors) = sfmtool_sfmr_format::verify_sfmr(&path).expect("the file reads");
    assert!(valid, "{errors:?}");
    let readings = measured
        .out
        .point_set
        .observation_readings
        .as_ref()
        .expect("the run writes readings");
    for row in &readings.rows {
        assert!(row.ellipse_axes[0].is_finite(), "{row:?}");
        assert!(row.plain_bitmap_zncc.is_nan() && row.blur_matched_bitmap_zncc.is_nan());
    }

    let measured = measure(&scene, start, Some(3), true);
    let bitmap = measured
        .out
        .point_set
        .patch_bitmaps_y_x_rgba
        .as_ref()
        .expect("a bitmap column");
    let r = bitmap.shape()[1];
    for (i, included) in measured.included().into_iter().enumerate() {
        let alpha = bitmap[[0, i / r, i % r, 3]];
        assert_eq!(alpha > 0, included, "texel {i}: alpha {alpha}");
    }
    let path = dir.path().join("with_bitmaps.sfmr");
    measured
        .out
        .save(&path, &Progress::none())
        .expect("the value saves");
    let (valid, errors) = sfmtool_sfmr_format::verify_sfmr(&path).expect("the file reads");
    assert!(valid, "{errors:?}");
}

/// Where a ray from `c` along `d` meets the plane through `WORLD` facing `n`,
/// in the coordinates of [`basis`]`(n)`, scene units from `WORLD`.
fn plane_coordinates(n: Vector3<f64>, c: [f64; 3], d: [f64; 3]) -> Option<[f64; 2]> {
    let (e1, e2) = basis(n);
    let (cv, dv) = (Vector3::from(c), Vector3::from(d));
    super::textured_scene::meet(cv, dv, n).map(|t| {
        let p = cv + dv * t - WORLD.coords;
        [p.dot(&e1), p.dot(&e2)]
    })
}

/// `surface` with two kinds of region laid over it, placed by where a ray
/// meets the plane through `WORLD` facing `n`: over `disagreeing` each camera
/// sees the texture shifted by its own amount, as where something off the
/// surface stands in front of it, and over `flat` there is no texture.
fn with_regions(
    surface: impl Fn([f64; 3], [f64; 3]) -> f64,
    n: Vector3<f64>,
    disagreeing: impl Fn([f64; 2]) -> bool,
    flat: impl Fn([f64; 2]) -> bool,
) -> impl Fn([f64; 3], [f64; 3]) -> f64 {
    move |c, d| match plane_coordinates(n, c, d) {
        Some(q) if disagreeing(q) => {
            let shift = 0.2 * (c[0] + 2.0 * c[1]);
            128.0
                + texture(q[0] + shift, q[1] - shift, 30.0, 1.0)
                + super::textured_scene::grain(c, d, 2.0)
        }
        Some(q) if flat(q) => 128.0 + super::textured_scene::grain(c, d, 2.0),
        _ => surface(c, d),
    }
}

/// The corner of the patch square past 0.4 of its half-extent along both of
/// [`basis`]'s axes, about a 7-texel square at 24 texels a side.
fn far_corner(q: [f64; 2]) -> bool {
    q[0] > 0.4 * HALF && q[1] > 0.4 * HALF
}

/// The band of the patch square past 0.6 of its half-extent the other way
/// along [`basis`]'s first axis, about 5 texels wide at 24 a side.
fn near_band(q: [f64; 2]) -> bool {
    q[0] < -0.6 * HALF
}

/// A textured plane with a corner the four views disagree over and a band
/// with no texture: membership by agreement leaves the corner out and keeps
/// the band, where the cells, which measure no height on a band with no
/// texture, would leave it out; the rest of the square is included.
#[test]
fn a_region_the_views_disagree_over_is_left_out_and_one_with_no_texture_kept() {
    let n = truth();
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        with_regions(
            super::textured_scene::plane(n, 30.0, 2.0),
            n,
            far_corner,
            near_band,
        ),
    );
    let measured = measure(&scene, n, Some(3), false);
    let r = (measured.codes.len() as f64).sqrt() as usize;
    let (e1, e2) = basis(n);
    let included = measured.included();
    // Texels clearly inside a region: a texel's width from its edge.
    let texel = 2.0 * HALF / r as f64;
    let (mut corner, mut band, mut rest) = ([0, 0], [0, 0], [0, 0]);
    for (i, &inc) in included.iter().enumerate() {
        let s = (2 * (i % r) + 1) as f64 / r as f64 - 1.0;
        let t = 1.0 - (2 * (i / r) + 1) as f64 / r as f64;
        let p = measured.u * s + measured.v * t;
        let q = [p.dot(&e1), p.dot(&e2)];
        let tally = if far_corner([q[0] - texel, q[1] - texel]) {
            &mut corner
        } else if near_band([q[0] + texel, q[1]]) {
            &mut band
        } else if !far_corner([q[0] + texel, q[1] + texel]) && !near_band([q[0] - texel, q[1]]) {
            &mut rest
        } else {
            continue;
        };
        tally[usize::from(inc)] += 1;
    }
    let share = |t: [usize; 2]| t[1] as f64 / (t[0] + t[1]) as f64;
    assert!(corner[0] + corner[1] >= 16, "{corner:?}");
    assert!(band[0] + band[1] >= 48, "{band:?}");
    // A texel at the corner's inner edge reads a window that reaches onto
    // the surface around it, which the views agree on.
    assert!(share(corner) < 0.3, "corner {corner:?}");
    assert!(share(band) > 0.9, "band {band:?}");
    assert!(share(rest) > 0.95, "rest {rest:?}");
}

/// The square about the point the four views disagree over in
/// [`a_centre_the_views_disagree_over_is_an_island_in_the_surface_around_it`],
/// about 9 texels wide at 24 a side.
fn around_centre(q: [f64; 2]) -> bool {
    q[0].abs().max(q[1].abs()) < 0.4 * HALF
}

/// A textured plane the four views agree on but over a square around the
/// point: the surface is the piece around that square, with the four centre
/// texels as an island in it and the rest of the hole excluded. The value
/// keeps the format's rules, and its file is valid.
#[test]
fn a_centre_the_views_disagree_over_is_an_island_in_the_surface_around_it() {
    let n = truth();
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        with_regions(
            super::textured_scene::plane(n, 30.0, 2.0),
            n,
            around_centre,
            |_| false,
        ),
    );
    let measured = measure(&scene, n, Some(3), false);
    let included = measured.included();
    let r = super::BITMAP_R;
    // The distance of texel `i` from the patch centre, in half texels, along
    // the farther axis.
    let out = |i: usize| {
        let from_centre = |v: usize| (2 * v + 1).abs_diff(r);
        from_centre(i % r).max(from_centre(i / r))
    };
    for (i, &inc) in included.iter().enumerate() {
        // The ring of texels around the centre ones: out, so the centre
        // texels are an island.
        if out(i) <= 3 {
            assert_eq!(inc, out(i) == 1, "texel {i}");
        }
    }
    let outside: Vec<bool> = (0..r * r)
        .filter(|&i| out(i) >= 13)
        .map(|i| included[i])
        .collect();
    let share = outside.iter().filter(|&&i| i).count() as f64 / outside.len() as f64;
    assert!(share > 0.95, "{share} of the texels outside the square");
    let (_, stray) = measured.set_shares();
    assert!(!stray, "a bit is set at an excluded texel");
    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join("island.sfmr");
    measured
        .out
        .save(&path, &Progress::none())
        .expect("the value saves");
    let (valid, errors) = sfmtool_sfmr_format::verify_sfmr(&path).expect("the file reads");
    assert!(valid, "{errors:?}");
}

/// A surface the four views agree on only to one side of the point: the patch
/// is unmeasured, with that as the reason, and faces the masked fit's answer,
/// on the bench and in a run alike. The slope of the cells at the centre is
/// within its noise here, so they give no normal of their own to turn to;
/// [`an_unmeasured_patch_is_not_turned_to_the_slope_of_its_cells`] covers a
/// point where they do.
#[test]
fn a_surface_to_one_side_of_the_centre_leaves_the_patch_unmeasured() {
    let n = truth();
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        with_regions(
            roof(n, 8f64.to_radians().tan()),
            n,
            |q| q[0] > -0.4 * HALF && q[0] < 1.1 * HALF,
            |_| false,
        ),
    );
    let recon = surface_value(&scene, n);
    let edited = EditedReconstruction::new(Arc::new(recon.clone()));
    let (turned, step) = masked(&bench_track(&edited), &edited, &scene);
    let NormalEstimate::MaskedPlane(fit) = &step.estimate else {
        panic!("a masked-plane estimate");
    };
    assert_eq!(fit.surface, Some(MaskedPlaneSurface::CentreNotSurrounded));
    let answer = Vector3::from(fit.normal);
    let facing = patch_frame_of(&turned).normal();
    assert!(
        degrees(facing, answer) < 1e-6,
        "{}",
        degrees(facing, answer)
    );
    assert!(
        step.to_string().contains(
            "; with no measured patch surface, as the surface's largest piece lies to one side \
             of the centre, turned "
        ),
        "{step}"
    );
    let (bench, row) = committed(&edited, &turned);
    let bench_rows = rows_of(&bench, row);
    assert_eq!(bench_rows.0, PatchSurfaceStatus::Unmeasured);

    let (run, report) = refine_normals(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &RefineNormalsOptions {
            step: RefineNormalsStep::MaskedPlane(Default::default()),
            point_indexes: None,
        },
        &Progress::none(),
    )
    .expect("the run refines");
    assert_eq!(surface_of(&report), MaskedPlaneSurface::CentreNotSurrounded);
    assert_eq!(rows_of(&run, 0), bench_rows);
}

/// A ramp through the point, its cells' slope at the centre well past its
/// noise and steeper than the plane of the masked fit, which the flat ground
/// on either side draws toward it. Where every view shows it, the patch is
/// measured and turned to the slope. Where one view shows something else over
/// a strip that holds the point, the cells there are measured from the other
/// views, but the largest piece all the views agree on lies to one side: the
/// patch is unmeasured and faces the masked fit's answer, not the slope.
#[test]
fn an_unmeasured_patch_is_not_turned_to_the_slope_of_its_cells() {
    let n = truth();
    let slope = 15f64.to_radians().tan();
    let elsewhere = with_regions(
        ramp(n, slope, 0.5 * HALF),
        n,
        |q| q[0] > -0.4 * HALF && q[0] < 1.1 * HALF,
        |_| false,
    );
    let ground = ramp(n, slope, 0.5 * HALF);
    let odd_view = four_views()[1];
    for hidden in [false, true] {
        let scene = Scene::looking_at(&four_views(), WORLD, camera(), |c, d| {
            if hidden && c == odd_view {
                elsewhere(c, d)
            } else {
                ground(c, d)
            }
        });
        let edited = EditedReconstruction::new(Arc::new(surface_value(&scene, n)));
        let (turned, step) = masked(&bench_track(&edited), &edited, &scene);
        let NormalEstimate::MaskedPlane(fit) = &step.estimate else {
            panic!("a masked-plane estimate");
        };
        let from_answer = degrees(patch_frame_of(&turned).normal(), Vector3::from(fit.normal));
        if hidden {
            assert_eq!(fit.surface, Some(MaskedPlaneSurface::CentreNotSurrounded));
            assert!(from_answer < 1e-6, "{from_answer}");
        } else {
            assert!(
                matches!(fit.surface, Some(MaskedPlaneSurface::Measured { .. })),
                "{:?}",
                fit.surface
            );
            assert!(from_answer > 1.0, "{from_answer}");
        }
    }
}

/// A textured ramp through `WORLD`: height `slope · x` along `n`, `x` the
/// distance along the first of [`basis`]`(n)`, held at its value at `half`
/// beyond `half` on either side.
fn ramp(n: Vector3<f64>, slope: f64, half: f64) -> impl Fn([f64; 3], [f64; 3]) -> f64 {
    let (e1, e2) = basis(n);
    // The slope and height at `x = 0` of each part, and where along `x` it
    // lies.
    let parts = [
        (0.0, -slope * half, f64::NEG_INFINITY..=-half),
        (slope, 0.0, -half..=half),
        (0.0, slope * half, half..=f64::INFINITY),
    ];
    move |c, d| {
        let (cv, dv) = (Vector3::from(c), Vector3::from(d));
        // (p - W)·(n - m·e1) = h on the part of slope `m` and height `h`.
        let nearest = (parts.iter())
            .filter_map(|(m, h, along)| {
                let normal = n - e1 * *m;
                let t = (normal.dot(&(WORLD.coords - cv)) + h) / normal.dot(&dv);
                let p = cv + dv * t - WORLD.coords;
                (t > 0.0 && along.contains(&p.dot(&e1))).then_some((t, p))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let value = nearest.map_or(128.0, |(_, p)| {
            128.0 + texture(p.dot(&e1), p.dot(&e2), 30.0, 1.0)
        });
        value + super::textured_scene::grain(c, d, 2.0)
    }
}

/// A roof through `WORLD`: height `-slope · |p · a|` along `n`, `a` the first
/// of [`basis`]`(n)`.
fn roof(n: Vector3<f64>, slope: f64) -> impl Fn([f64; 3], [f64; 3]) -> f64 {
    let (a, _) = basis(n);
    let (e1, e2) = basis(n);
    move |c, d| {
        let (cv, dv) = (Vector3::from(c), Vector3::from(d));
        let mut best: Option<f64> = None;
        for sign in [1.0, -1.0] {
            // (p - W)·(n + sign·slope·a) = 0 on the half where sign·(p - W)·a >= 0.
            let m = n + a * (sign * slope);
            let along = m.dot(&dv);
            if along.abs() < 1e-12 {
                continue;
            }
            let t = m.dot(&(WORLD.coords - cv)) / along;
            let p = cv + dv * t - WORLD.coords;
            if t > 0.0 && sign * p.dot(&a) >= -1e-12 && best.is_none_or(|b| t < b) {
                best = Some(t);
            }
        }
        let value = match best {
            Some(t) => {
                let p = cv + dv * t - WORLD.coords;
                128.0 + texture(p.dot(&e1), p.dot(&e2), 30.0, 1.0)
            }
            None => 128.0,
        };
        value + super::textured_scene::grain(c, d, 2.0)
    }
}

/// The slope of the stored heights away from the ridge (axis `a`), past a
/// quarter half-extent from it, by least squares over the included texels.
fn roof_slope(codes: &[i8], u: Vector3<f64>, v: Vector3<f64>, a: Vector3<f64>) -> f64 {
    let r = (codes.len() as f64).sqrt() as usize;
    let (mut sx, mut sy, mut sxx, mut sxy, mut count) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for y in 0..r {
        for x in 0..r {
            let Some(h) = decode_patch_height(codes[y * r + x]) else {
                continue;
            };
            let s = (2 * x + 1) as f64 / r as f64 - 1.0;
            let t = 1.0 - (2 * y + 1) as f64 / r as f64;
            let across = ((u * s + v * t).dot(&a) / HALF).abs();
            if across < 0.25 {
                continue;
            }
            let h = f64::from(h);
            sx += across;
            sy += h;
            sxx += across * across;
            sxy += across * h;
            count += 1.0;
        }
    }
    assert!(count > 200.0, "{count} texels past the ridge");
    (count * sxy - sx * sy) / (count * sxx - sx * sx)
}

/// A roof of 15° faces through the point, read with each of its four
/// observations as the stored bitmap's reference: the patch is turned to the
/// surface's normal at the ridge, the heights fall away from the ridge at 0.8
/// to 1.2 of the true slope from every one (the cells round the ridge over
/// their own width, so the fitted slope is about 0.82 of it), and the
/// reference observation, which no photometric test judges, sees every
/// included texel of the convex roof.
#[test]
fn a_roof_falls_away_from_its_ridge_whichever_observation_is_the_reference() {
    let slope = 15f64.to_radians().tan();
    let n = truth();
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), roof(n, slope));
    let (a, _) = basis(n);
    for reference in 0..4 {
        let measured = measure(&scene, n, Some(reference), false);
        // The masked fit ends on one face with three of the references, 14.6°
        // from the ridge's bisector; the frame re-fitted to the surface at
        // the centre is within 7.5° of it with every one (3.0° to 5.3° here).
        let off = degrees(measured.u.cross(&measured.v), n);
        assert!(off < 7.5, "reference {reference}: {off}° from the bisector");
        let fitted = roof_slope(&measured.codes, measured.u, measured.v, a);
        assert!(
            (fitted + slope).abs() < 0.2 * slope,
            "reference {reference}: slope {fitted} against {}",
            -slope
        );
        let (shares, stray) = measured.set_shares();
        assert_eq!(shares[reference as usize], 1.0, "{shares:?}");
        assert!(!stray, "a bit is set at an excluded texel");
    }
}

// ---- On the bench ------------------------------------------------------------

/// The value of [`edited_of`]'s one point facing `facing`, holding patch
/// surfaces, every point unmeasured.
fn surface_value(scene: &Scene, facing: Vector3<f64>) -> SfmrReconstruction {
    super::scene::with_unmeasured_surfaces(
        (*edited_of(scene, facing).base).clone(),
        super::BITMAP_R,
    )
}

/// Point `p`'s status, height codes, packed bits per observation and stored
/// frame.
type Rows = (
    PatchSurfaceStatus,
    Vec<i8>,
    Vec<Vec<u8>>,
    crate::reconstruction::StoredPatchFrame,
);

fn rows_of(recon: &SfmrReconstruction, p: usize) -> Rows {
    use crate::reconstruction::data::test_support::{surface_rows, surface_status};
    let set = &recon.point_set;
    set.validate_patch_surface().expect("valid");
    let (codes, bits) = surface_rows(set, p);
    (
        surface_status(set, p),
        codes,
        bits,
        set.stored_patch_frame(p).expect("framed"),
    )
}

/// The track of point 0 of `edited`, with point 0 as its origin.
fn bench_track(edited: &EditedReconstruction) -> EditableTrack {
    crate::bench::track_of_point(
        edited,
        0,
        Some(Origin {
            version: 0,
            point: 0,
        }),
    )
    .expect("a live point")
}

/// Run the masked-plane normal on `track` at its defaults.
fn masked(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    scene: &Scene,
) -> (EditableTrack, crate::bench::NormalReport) {
    crate::bench::masked_plane_normal(
        track,
        edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &crate::bench::MaskedPlaneNormalOptions::default(),
        &Progress::none(),
    )
    .expect("the step runs")
}

/// Commit `track` into `edited` and materialise the result, with the row
/// the point took.
fn committed(edited: &EditedReconstruction, track: &EditableTrack) -> (SfmrReconstruction, usize) {
    let (next, report) = crate::bench::commit(edited, track).expect("the commit writes");
    let (recon, map) = next.materialize();
    let row = map
        .forward(report.point)
        .expect("the committed point is live") as usize;
    (recon, row)
}

/// [`surface_value`] storing a patch bitmap column, with observation `1` as
/// the point's reference, so a commit and a run both write the point's bitmap
/// and its readings.
fn surface_value_with_bitmaps(scene: &Scene, facing: Vector3<f64>) -> SfmrReconstruction {
    let mut recon =
        super::scene::with_columns((*edited_of(scene, facing).base).clone(), super::BITMAP_R);
    recon.point_set.reference_observations = Some(vec![1]);
    super::scene::with_unmeasured_surfaces(recon, super::BITMAP_R)
}

/// Point `p`'s bitmap row, its colour, and its observations' readings and
/// confidences.
type Rendered = (
    Vec<u8>,
    [u8; 3],
    Vec<crate::reconstruction::ObservationReading>,
    Vec<u8>,
);

fn rendered_of(recon: &SfmrReconstruction, p: usize) -> Rendered {
    let set = &recon.point_set;
    let run = set.observation_offsets[p]..set.observation_offsets[p + 1];
    (
        set.patch_bitmaps_y_x_rgba
            .as_ref()
            .expect("a bitmap column")
            .index_axis(ndarray::Axis(0), p)
            .iter()
            .copied()
            .collect(),
        set.points[p].color,
        set.observation_readings.as_ref().expect("readings").rows[run.clone()].to_vec(),
        set.observation_confidence.as_ref().expect("confidences")[run].to_vec(),
    )
}

/// Two rows of readings of the same renders: equal, but for the
/// self-similarity ellipse's axes and angle and the scores the ellipse
/// decides the blur of, which may differ by float rounding: the bench reads
/// the whole tile's ellipse from the sums of its nine cells
/// ([`zncc_self_similarity_parts`]) and a writer with the photographs from
/// the whole tile's sums ([`zncc_self_similarity_radius`]), which round
/// otherwise.
///
/// [`zncc_self_similarity_parts`]: crate::patch::self_similarity::zncc_self_similarity_parts
/// [`zncc_self_similarity_radius`]: crate::patch::self_similarity::zncc_self_similarity_radius
fn assert_readings_agree(
    a: &[crate::reconstruction::ObservationReading],
    b: &[crate::reconstruction::ObservationReading],
) {
    assert_eq!(a.len(), b.len());
    let close = |x: f32, y: f32| (x - y).abs() <= 1e-4 * y.abs().max(1.0);
    for (k, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.ellipse_axes_is_at_least, b.ellipse_axes_is_at_least);
        assert_eq!(a.cos_view_angle, b.cos_view_angle, "row {k}");
        assert_eq!(a.tilt_angle, b.tilt_angle, "row {k}");
        assert_eq!(a.zoom, b.zoom, "row {k}");
        for (x, y) in [
            (a.ellipse_axes[0], b.ellipse_axes[0]),
            (a.ellipse_axes[1], b.ellipse_axes[1]),
            (a.ellipse_major_angle, b.ellipse_major_angle),
            (a.plain_bitmap_zncc, b.plain_bitmap_zncc),
            (a.blur_matched_bitmap_zncc, b.blur_matched_bitmap_zncc),
        ] {
            assert!(close(x, y), "row {k}: {x} against {y}");
        }
    }
}

/// Masked Plane Normal on a bench track, then Commit, stores what
/// `refine_normals` stores for the same point, in a value that holds patch
/// surfaces: the same status, the same height codes, the same visibility
/// bits for every observation and the same patch frame, each exactly, the
/// same bitmap and colour byte for byte, and the same readings and
/// observation confidences to within the rounding
/// [`assert_readings_agree`] allows. The two run the same step on the same
/// track of the same value; the commit writes the bitmap and the readings
/// its evaluation took through the surface it writes, and the run renders
/// and reads the point through its stored surface again after writing it,
/// so a difference is one in what the two render. The roof's two faces make
/// every part of the rows count, and its heights make the surface's render
/// differ from the flat square's.
#[test]
fn the_bench_commits_the_surface_refine_normals_stores() {
    let slope = 15f64.to_radians().tan();
    let n = truth();
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), roof(n, slope));
    let recon = surface_value_with_bitmaps(&scene, n);

    let (run, report) = refine_normals(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &RefineNormalsOptions {
            step: RefineNormalsStep::MaskedPlane(Default::default()),
            point_indexes: None,
        },
        &Progress::none(),
    )
    .expect("the run refines");
    assert!(matches!(
        surface_of(&report),
        MaskedPlaneSurface::Measured { .. }
    ));

    let edited = EditedReconstruction::new(Arc::new(recon));
    let (turned, step) = masked(&bench_track(&edited), &edited, &scene);
    let NormalEstimate::MaskedPlane(fit) = &step.estimate else {
        panic!("a masked-plane estimate");
    };
    assert_eq!(fit.surface, Some(surface_of(&report)));
    assert!(
        step.to_string()
            .contains("; with a measured patch surface of "),
        "{step}"
    );
    let (bench, row) = committed(&edited, &turned);
    let bench_rows = rows_of(&bench, row);
    assert_eq!(bench_rows.0, PatchSurfaceStatus::Measured);
    assert_eq!(bench_rows, rows_of(&run, 0));
    let bench_render = rendered_of(&bench, row);
    let run_render = rendered_of(&run, 0);
    assert_eq!(bench_render.0, run_render.0, "the bitmap");
    assert_eq!(bench_render.1, run_render.1, "the colour");
    assert!(bench_render.2.iter().all(|r| r.is_measured()));
    assert_readings_agree(&bench_render.2, &run_render.2);
    for (a, b) in bench_render.3.iter().zip(&run_render.3) {
        assert!(a.abs_diff(*b) <= 1, "confidence {a} against {b}");
    }

    // The bitmap carries colour exactly at the included texels the reference
    // observation sees, and is not the flat square's render of the same frame.
    let (_, codes, bits, _) = bench_rows;
    let r = super::BITMAP_R;
    let reference = bench
        .point_set
        .reference_observations
        .as_ref()
        .expect("held")[row] as usize;
    let seen = unpack_visibility_bits(&bits[reference], r * r);
    for (i, &code) in codes.iter().enumerate() {
        let colour = bench_render.0[i * 4 + 3] > 0;
        let shown = code != sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED && seen[i];
        assert_eq!(colour, shown, "texel {i}");
    }
    let mut flat = bench.clone();
    flat.point_set.patch_surface = None;
    let frames = crate::patch::PatchCloud::from_stored_patch_frames(&flat)
        .unwrap()
        .expect("framed");
    let views: Vec<_> = scene.views().into_iter().map(Some).collect();
    let flat_render = crate::patch::stored_bitmap::render_patch_cloud_bitmaps(
        &frames,
        &flat,
        &views,
        &RegionPool::for_kernel_call(),
        &crate::patch::keypoint_subpixel::KeypointSubpixelParams {
            resolution: r as u32,
            ..Default::default()
        },
        crate::patch::stored_bitmap::UnreferencedPoints::Skip,
        &Progress::none(),
    )
    .expect("rendered");
    assert_ne!(
        flat_render
            .bitmaps
            .index_axis(ndarray::Axis(0), row)
            .iter()
            .copied()
            .collect::<Vec<u8>>(),
        bench_render.0,
        "the surface's render is not the flat square's"
    );
}

/// A bitmap whose centre texel carries no colour, as one rendered through a
/// surface its reference does not see at the centre does, gives the
/// committed point the colour the track carries rather than the black in
/// the texel's colour bytes; a centre with colour gives its colour.
#[test]
fn a_bitmap_centre_without_colour_leaves_the_point_its_colour() {
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        super::textured_scene::plane(truth(), 30.0, 2.0),
    );
    let edited = EditedReconstruction::new(Arc::new(surface_value_with_bitmaps(&scene, truth())));
    let (turned, _) = masked(&bench_track(&edited), &edited, &scene);
    let colour_of = |alpha: u8| {
        let mut track = turned.clone();
        if let crate::bench::Stage::Track(payload) = &mut track.stage {
            let bitmap = payload.bitmap.as_mut().expect("rendered");
            let c = bitmap.shape()[0] / 2;
            for k in 0..3 {
                bitmap[[c, c, k]] = if alpha > 0 { 40 + k as u8 } else { 0 };
            }
            bitmap[[c, c, 3]] = alpha;
            payload.color = [7, 8, 9];
        }
        let (recon, row) = committed(&edited, &track);
        recon.point_set.points[row].color
    };
    assert_eq!(colour_of(0), [7, 8, 9]);
    assert_eq!(colour_of(255), [40, 41, 42]);
}

/// A track whose tiles are the flat square's reads and renders exactly as a
/// track with no patch surface: one that carries an unmeasured surface in a
/// value that holds patch surfaces, and one that carries a measured surface
/// in a value that holds none, whose commit writes none. The same measured
/// track in a value that holds patch surfaces reads through its surface, and
/// its bitmap differs.
#[test]
fn a_track_with_no_measured_surface_to_render_reads_as_one_without_a_surface() {
    let slope = 15f64.to_radians().tan();
    let n = truth();
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), roof(n, slope));
    let with = EditedReconstruction::new(Arc::new(surface_value_with_bitmaps(&scene, n)));
    let mut without = (*with.base).clone();
    without.point_set.patch_surface = None;
    let without = EditedReconstruction::new(Arc::new(without));
    let (turned, _) = masked(&bench_track(&with), &with, &scene);
    let surface = turned
        .track()
        .and_then(|p| p.patch_surface.as_deref().cloned())
        .expect("a measured surface");
    assert_eq!(surface.status, PatchSurfaceStatus::Measured);
    let carrying = |rows: Option<crate::bench::TrackPatchSurface>| {
        let mut track = turned.clone();
        if let crate::bench::Stage::Track(payload) = &mut track.stage {
            // The bitmap is rendered again by the evaluation.
            payload.drop_stale_bitmap();
            payload.patch_surface = rows.map(Box::new);
        }
        track
    };
    let read = |track: &EditableTrack, edited: &EditedReconstruction| {
        let (read, _) = crate::bench::evaluate_rendering_bitmap(
            track,
            edited,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            &EvaluateOptions::default(),
            &crate::bench::FitOptions::default(),
            &Progress::none(),
        )
        .expect("read");
        let payload = read.track().expect("a track");
        (
            payload.bitmap.clone().expect("rendered"),
            payload.color,
            read.observations
                .iter()
                .map(|o| o.track.clone())
                .collect::<Vec<_>>(),
        )
    };
    let flat = read(&carrying(None), &without);
    let unmeasured = crate::bench::TrackPatchSurface::unmeasured(surface.frame, surface.resolution);
    assert_eq!(read(&carrying(Some(unmeasured)), &with), flat);
    assert_eq!(read(&carrying(Some(surface.clone())), &without), flat);
    let through = read(&carrying(Some(surface)), &with);
    assert_ne!(through.0, flat.0);
    assert_ne!(through.2, flat.2);
}

/// In a value that holds no patch surface, Masked Plane Normal on the bench
/// measures none, puts none on the track and says nothing of one, and the
/// commit gives the value none.
#[test]
fn a_value_without_patch_surfaces_gets_none_from_the_bench() {
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        super::textured_scene::plane(truth(), 30.0, 2.0),
    );
    let start = super::textured_scene::tilted(truth(), 5.0, 30.0);
    let edited = edited_of(&scene, start);
    assert!(!edited.has_patch_surface());
    let track = bench_track(&edited);
    assert!(track.track().expect("a track").patch_surface.is_none());
    let (turned, step) = masked(&track, &edited, &scene);
    let NormalEstimate::MaskedPlane(fit) = &step.estimate else {
        panic!("a masked-plane estimate");
    };
    assert_eq!(fit.surface, None);
    assert!(!step.to_string().contains("patch surface"), "{step}");
    assert!(turned.track().expect("a track").patch_surface.is_none());
    let (recon, _) = committed(&edited, &turned);
    assert!(recon.point_set.patch_surface().is_none());
}

/// A step that moves a measured track's patch (a tilt, a fit, a slide)
/// leaves its rows stated against the frame they were measured in, and the
/// commit carries them into the frame it writes by the rule every edit of a
/// reconstruction follows: what it stores is what `replace_point` stores
/// when it carries the committed surface itself. A tilt of 6 degrees
/// resamples the surface, and a slide of three half-extents takes the patch
/// off it, which leaves it unmeasured.
#[test]
fn a_moved_track_commits_its_surface_carried_by_the_reconstruction_rule() {
    let slope = 15f64.to_radians().tan();
    let n = truth();
    let scene = Scene::looking_at(&four_views(), WORLD, camera(), roof(n, slope));
    let edited = EditedReconstruction::new(Arc::new(surface_value(&scene, n)));
    let (turned, _) = masked(&bench_track(&edited), &edited, &scene);
    let measured = turned
        .track()
        .and_then(|p| p.patch_surface.as_deref().cloned())
        .expect("a measured surface");
    assert_eq!(measured.status, PatchSurfaceStatus::Measured);

    // The measured surface as a reconstruction holds it.
    let (next, report) = crate::bench::commit(&edited, &turned).expect("written");
    let point = report.point;
    let turned = turned.with_origin(1, point);
    let held = |e: &EditedReconstruction, p: u32| {
        let (recon, map) = e.materialize();
        rows_of(&recon, map.forward(p).expect("live") as usize)
    };
    let measured_rows = held(&next, point);
    // Put on the bench again, the point carries the surface it holds.
    let reloaded = crate::bench::track_of_point(&next, point, None).expect("live");
    assert_eq!(
        reloaded.track().and_then(|p| p.patch_surface_in_frame()),
        Some(measured.clone())
    );

    // A fit moves nothing of the surface's statement.
    let (fitted, _) = crate::bench::fit(
        &turned,
        &next,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &crate::bench::FitOptions::default(),
        &Progress::none(),
    )
    .expect("the track fits");
    assert_eq!(
        fitted.track().and_then(|p| p.patch_surface.as_deref()),
        Some(&measured)
    );

    let frame = patch_frame_of(&turned);
    let (tilted, _) = crate::bench::tilt_patch(
        &turned,
        &next,
        super::textured_scene::tilted(frame.normal(), 6.0, 40.0),
    )
    .expect("a tilt");
    let (slid, _) = crate::bench::translate_patch(
        &turned,
        &next,
        frame.u_axis * (3.0 * frame.half_extent[0]),
        None,
    )
    .expect("a slide");
    for (moved, status) in [
        (&tilted, PatchSurfaceStatus::Measured),
        (&slid, PatchSurfaceStatus::Unmeasured),
    ] {
        // The bench's commit, which states the rows it carried.
        let (by_bench, written) = crate::bench::commit(&next, moved).expect("written");
        // The reconstruction's own rule, carrying the held rows.
        let mut record = crate::bench::commit::point_record(&next, moved).expect("a record");
        record.clear_patch_surface();
        let mut by_rule = next.clone();
        let replaced = by_rule.replace_point(point, record).expect("replaced");
        let bench_rows = held(&by_bench, written.point);
        assert_eq!(bench_rows.0, status);
        assert_eq!(bench_rows, held(&by_rule, replaced));
        assert_ne!(bench_rows.1, measured_rows.1, "the rows were carried");
    }
}

/// A patch carrying a measured surface in its own frame starts its next
/// masked fit from that frame, the Grown Plane stage skipped: after a Fit, a
/// slide within its own square, and a turn by hand that was committed and put
/// on the bench again. Turned or slid out of its square on the bench and not
/// committed, which leaves the surface stated against the frame before, or
/// carrying no measured surface, it runs the stage first.
#[test]
fn a_measured_patch_a_fit_moved_starts_the_masked_fit_from_its_own_frame() {
    let scene = roof_scene();
    let (edited, turned) = measured_track(&scene);
    let (fitted, _) = crate::bench::fit(
        &turned,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &crate::bench::FitOptions::default(),
        &Progress::none(),
    )
    .expect("the track fits");
    let start = |track: &EditableTrack| {
        let (_, report) = masked(track, &edited, &scene);
        let NormalEstimate::MaskedPlane(fit) = report.estimate else {
            unreachable!("the masked-plane normal reports a masked-plane estimate")
        };
        fit
    };
    let frame = patch_frame_of(&turned);
    let slid = |by: f64| {
        crate::bench::translate_patch(
            &turned,
            &edited,
            frame.u_axis * (by * frame.half_extent[0]),
            None,
        )
        .expect("a slide")
        .0
    };
    let (tilted, _) = crate::bench::tilt_patch(
        &turned,
        &edited,
        super::textured_scene::tilted(frame.normal(), 2.0, 40.0),
    )
    .expect("a tilt");
    for (track, skipped, what) in [
        (&fitted, true, "fitted"),
        (&slid(0.9), true, "slid 0.9 half-extents"),
        (&slid(1.1), false, "slid 1.1 half-extents"),
        (&tilted, false, "tilted 2°"),
        (&bench_track(&edited), false, "unmeasured"),
    ] {
        let fit = start(track);
        if skipped {
            assert_eq!(
                fit.grown_plane_skipped,
                Some(crate::bench::MaskedPlaneSkipReason::MeasuredSurface),
                "{what}: {fit}"
            );
            assert!(fit.grown_plane.is_none(), "{what}");
            assert!(
                fit.to_string()
                    .starts_with("Grown Plane skipped for the measured patch surface"),
                "{what}: {fit}"
            );
            let from = degrees(
                Vector3::from(fit.start_normal),
                patch_frame_of(track).normal(),
            );
            assert!(from.min(180.0 - from) < 1e-6, "{what}: started {from}° off");
        } else {
            assert_eq!(fit.grown_plane_skipped, None, "{what}: {fit}");
            assert!(fit.grown_plane.is_some(), "{what}");
        }
    }

    // A turn by hand, committed: the reconstruction states the surface in
    // the turned frame, and the point put on the bench again continues from
    // that frame, whatever produced its surface.
    let (turned_far, _) = crate::bench::tilt_patch(
        &turned,
        &edited,
        super::textured_scene::tilted(frame.normal(), 20.0, 40.0),
    )
    .expect("a tilt");
    // The turn drops the bitmap, which this value stores: a fit renders it.
    let (turned_far, _) = crate::bench::fit(
        &turned_far,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &crate::bench::FitOptions::default(),
        &Progress::none(),
    )
    .expect("the turned track fits");
    let (next, report) = crate::bench::commit(&edited, &turned_far).expect("written");
    let reloaded = crate::bench::track_of_point(&next, report.point, None).expect("live");
    let status = reloaded
        .track()
        .and_then(|p| p.patch_surface_in_frame())
        .map(|s| s.status);
    assert_eq!(status, Some(PatchSurfaceStatus::Measured));
    let (_, report) = masked(&reloaded, &next, &scene);
    let NormalEstimate::MaskedPlane(fit) = report.estimate else {
        unreachable!("the masked-plane normal reports a masked-plane estimate")
    };
    assert_eq!(
        fit.grown_plane_skipped,
        Some(crate::bench::MaskedPlaneSkipReason::MeasuredSurface),
        "committed turn: {fit}"
    );
    let from = degrees(
        Vector3::from(fit.start_normal),
        patch_frame_of(&reloaded).normal(),
    );
    assert!(
        from.min(180.0 - from) < 1e-6,
        "committed turn: started {from}° off"
    );
    let turned_by_hand = degrees(
        patch_frame_of(&reloaded).normal(),
        patch_frame_of(&turned).normal(),
    );
    assert!(
        (turned_by_hand.min(180.0 - turned_by_hand) - 20.0).abs() < 0.5,
        "the committed frame is the turned one: {turned_by_hand}°"
    );
}

/// The visibility bits follow the observations: an observation turned `out`
/// is not written and takes its bits with it, the others keep theirs, and an
/// observation the step did not measure, here one turned `in` after it,
/// gets the default row, `1` at every included texel. After the image of an
/// observation is deleted, the bits of every later image follow it down.
#[test]
fn the_visibility_bits_follow_the_observations() {
    use crate::bench::{set_verdict, Verdict};
    use sfmtool_sfmr_format::default_visibility_row;
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        super::textured_scene::plane(truth(), 30.0, 2.0),
    );
    let edited = EditedReconstruction::new(Arc::new(surface_value(&scene, truth())));
    let track = bench_track(&edited);
    let last = track.observations.len() - 1;
    let (without_last, _) = set_verdict(&track, last, Verdict::Out).expect("a row");
    let (turned, _) = masked(&without_last, &edited, &scene);
    let mut surface = turned
        .track()
        .and_then(|p| p.patch_surface.as_deref().cloned())
        .expect("a surface");
    assert_eq!(surface.status, PatchSurfaceStatus::Measured);
    let images: Vec<u32> = surface
        .visibility_y_x_bits
        .iter()
        .map(|(i, _)| *i)
        .collect();
    assert_eq!(images, vec![0, 1, 2], "bits for the `in` images alone");
    // A plane every view sees whole: clear one included bit of image 1, so
    // that its row is told apart from the default one.
    let included = surface
        .height_codes_y_x
        .iter()
        .position(|&c| c != sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED)
        .expect("an included texel");
    surface.visibility_y_x_bits[1].1[included / 8] &= !(1 << (included % 8));
    let mut turned = turned;
    if let crate::bench::Stage::Track(payload) = &mut turned.stage {
        payload.patch_surface = Some(Box::new(surface.clone()));
    }

    let (recon, row) = committed(&edited, &turned);
    let (_, codes, bits, _) = rows_of(&recon, row);
    assert_eq!(bits.len(), 3, "the `out` row is not written");
    for (k, (_, measured)) in surface.visibility_y_x_bits.iter().enumerate() {
        assert_eq!(&bits[k], measured, "observation {k}");
    }

    let (back_in, _) = set_verdict(&turned, last, Verdict::In).expect("a row");
    let (recon, row) = committed(&edited, &back_in);
    let (_, _, bits, _) = rows_of(&recon, row);
    assert_eq!(bits.len(), 4);
    assert_eq!(bits[1], surface.visibility_y_x_bits[1].1);
    assert_eq!(bits[3], default_visibility_row(&codes));

    let (deleted, _) = back_in.delete_image(1).expect("the track observes it");
    let after = deleted
        .track()
        .and_then(|p| p.patch_surface.as_deref())
        .expect("a surface");
    let images: Vec<u32> = after.visibility_y_x_bits.iter().map(|(i, _)| *i).collect();
    assert_eq!(images, vec![0, 1]);
    assert_eq!(
        after.visibility_y_x_bits[1].1,
        surface.visibility_y_x_bits[2].1
    );
}

// ---- Each render path through the surface --------------------------------

/// The roof scene of [`the_bench_commits_the_surface_refine_normals_stores`]
/// with a corner the views disagree over ([`far_corner`]), so that its
/// measured surface leaves texels out.
fn roof_scene() -> Scene {
    let slope = 15f64.to_radians().tan();
    let n = truth();
    Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        with_regions(roof(n, slope), n, far_corner, |_| false),
    )
}

/// The roof's value with patch bitmaps and patch surfaces, and the track of
/// its point after Masked Plane Normal, which carries a measured surface.
fn measured_track(scene: &Scene) -> (EditedReconstruction, EditableTrack) {
    let edited = EditedReconstruction::new(Arc::new(surface_value_with_bitmaps(scene, truth())));
    let (turned, _) = masked(&bench_track(&edited), &edited, scene);
    let status = turned
        .track()
        .and_then(|p| p.patch_surface_in_frame())
        .map(|s| s.status);
    assert_eq!(status, Some(PatchSurfaceStatus::Measured));
    (edited, turned)
}

/// Row `row`'s tile of `track` at `pixel`, through the track's surface in its
/// frame with that row's image's bits, rendered directly on the bitmap grid
/// with the evaluation's sampler.
fn tile_through_surface(
    track: &EditableTrack,
    scene: &Scene,
    row: usize,
    pixel: [f64; 2],
) -> crate::patch::reference_view::ViewTile {
    let payload = track.track().expect("a track");
    let rows = payload.patch_surface_in_frame().expect("a surface");
    let image = track.observations[row].image;
    let surface = crate::patch::stored_bitmap::BitmapSurface {
        heights: crate::reconstruction::PatchSurfaceHeights::from_codes(
            &rows.height_codes_y_x,
            rows.resolution,
        )
        .expect("decoded"),
        visible: rows.visible_texels(image),
    };
    let views = scene.views();
    let view = &views[image as usize];
    let pool = RegionPool::for_kernel_call();
    let tile = crate::patch::stored_bitmap::render_observation_tile(
        &payload
            .patch_frame
            .as_ref()
            .expect("framed")
            .at_stored_precision(),
        Some(&surface),
        view,
        &mut crate::camera::sampler::ViewRegions::new(view.source, &pool),
        Some(pixel),
        super::BITMAP_R,
        EvaluateOptions::default().localize.sampler,
        &Progress::none(),
    )
    .expect("rendered");
    tile
}

/// The bitmap `track` holds, as `R·R·4` RGBA.
fn held_bitmap(track: &EditableTrack) -> Vec<u8> {
    track
        .track()
        .and_then(|p| p.bitmap.as_ref())
        .expect("a bitmap")
        .iter()
        .copied()
        .collect()
}

/// Row `row`'s keypoint in `track`.
fn keypoint_of(track: &EditableTrack, row: usize) -> [f64; 2] {
    let k = track.observations[row]
        .track
        .as_ref()
        .and_then(|m| m.keypoint)
        .expect("a keypoint");
    [f64::from(k[0]), f64::from(k[1])]
}

/// A fit of a measured track renders its bitmap through the surface carried
/// into the frame the fit placed the patch in: from the reference the track
/// holds, and, with none held, from the reference-view rule's pick. Either
/// way the bitmap is that row's tile through the surface, rendered directly,
/// which leaves some texel without colour where the flat tile has none.
#[test]
fn a_fit_renders_its_bitmap_through_the_measured_surface() {
    let scene = roof_scene();
    let (edited, turned) = measured_track(&scene);
    let mut unheld = turned.clone();
    if let crate::bench::Stage::Track(payload) = &mut unheld.stage {
        payload.reference = None;
    }
    assert_eq!(unheld.held_reference(), None);
    for (track, held) in [(&turned, true), (&unheld, false)] {
        let (fitted, _) = crate::bench::fit(
            track,
            &edited,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            &crate::bench::FitOptions::default(),
            &Progress::none(),
        )
        .expect("the track fits");
        let row = fitted.track().and_then(|p| p.reference).expect("rendered");
        if held {
            assert_eq!(Some(row), turned.held_reference());
        }
        let tile = tile_through_surface(&fitted, &scene, row, keypoint_of(&fitted, row));
        let expected = crate::patch::stored_bitmap::bitmap_from_tile(&tile);
        assert_eq!(held_bitmap(&fitted), expected, "held reference: {held}");
        assert!(
            expected.chunks(4).any(|t| t[3] == 0),
            "the surface leaves some texel without colour"
        );
    }
}

/// `render_bitmap_in_place` and `score_bitmap` on a measured track render
/// its bitmap and score its rows through the surface: the bitmap is the one
/// the evaluation rendered through it, a bitmap for judging is the rule's
/// pick's tile through it, and every row's scores, and those of
/// the tile at a pixel a fit refused to walk a row to, are the scorer's on
/// the tiles through the surface, every sample that carries data weighted
/// equally, in `score_bitmap` and in the evaluation.
#[test]
fn render_in_place_score_and_walked_tiles_follow_the_measured_surface() {
    use crate::patch::stored_bitmap::{stored_bitmap_planes, BitmapScorer};
    let scene = roof_scene();
    let (edited, mut turned) = measured_track(&scene);
    let reference = turned.held_reference().expect("held");
    // A walk refused on another row, a couple of pixels from its keypoint.
    let walked = (0..turned.observations.len())
        .find(|&i| i != reference)
        .expect("another row");
    let at = keypoint_of(&turned, walked);
    let to = [at[0] + 1.5, at[1] - 1.0];
    turned.observations[walked]
        .track
        .as_mut()
        .expect("a slot")
        .walked_to = Some(to);
    let views = scene.views();
    let pool = RegionPool::for_kernel_call();

    let mut stale = turned.clone();
    if let crate::bench::Stage::Track(payload) = &mut stale.stage {
        payload.drop_stale_bitmap();
    }
    let rendered = crate::bench::render_bitmap_in_place(
        &stale,
        &edited,
        &views,
        &pool,
        &crate::bench::FitOptions::default(),
        &Progress::none(),
    )
    .expect("rendered");
    assert_eq!(held_bitmap(&rendered), held_bitmap(&turned));

    // A bitmap for judging, the rule's pick among every row with a keypoint,
    // is that row's tile through the surface: with every row `in`, it is the
    // render in place given no row, which names the pick.
    assert!(stale.observations.iter().all(|o| o.verdict == Verdict::In));
    let judged = crate::bench::fit::render_bitmap_for_judging(
        &stale,
        &edited,
        &views,
        &pool,
        &crate::bench::FitOptions::default(),
        &Progress::none(),
    )
    .expect("rendered");
    let picked = crate::bench::fit::render_bitmap_in_place_from(
        &stale,
        &edited,
        &views,
        &pool,
        &crate::bench::FitOptions::default(),
        None,
        &Progress::none(),
    )
    .expect("rendered");
    let pick = picked.track().and_then(|p| p.reference).expect("a pick");
    let tile = tile_through_surface(&picked, &scene, pick, keypoint_of(&picked, pick));
    let expected = crate::patch::stored_bitmap::bitmap_from_tile(&tile);
    assert_eq!(held_bitmap(&judged), expected, "the bitmap for judging");
    assert_eq!(held_bitmap(&picked), expected, "the rule's pick in place");

    let bitmap = rendered
        .track()
        .and_then(|p| p.bitmap.clone())
        .expect("a bitmap");
    let planes = stored_bitmap_planes(bitmap.view()).expect("planes");
    // The walked tile and the bitmap are renders through the surface, which
    // weigh every sample with data equally.
    let window = crate::patch::member_coherence::MemberCoherenceParams::default()
        .window
        .for_render(crate::patch::normal_refine::TileRender::ThroughSurface);
    let walk = tile_through_surface(&rendered, &scene, walked, to);
    let expected_walk = BitmapScorer::new(&planes, window)
        .score(&walk.planes(), None)
        .unwrap()
        .plain_zncc;
    let walked_score = |track: &EditableTrack| {
        track.observations[walked]
            .track
            .as_ref()
            .and_then(|m| m.walked_plain_zncc)
            .expect("the walked tile is scored")
    };

    let scored = crate::bench::score_bitmap(
        &rendered,
        &edited,
        &views,
        &pool,
        &EvaluateOptions::default(),
        &Progress::none(),
    )
    .expect("scored");
    let (read, _) = crate::bench::evaluate(
        &rendered,
        &edited,
        &views,
        &pool,
        &EvaluateOptions::default(),
        &Progress::none(),
    )
    .expect("read");
    for i in (0..scored.observations.len()).filter(|&i| i != reference) {
        let tile = tile_through_surface(&rendered, &scene, i, keypoint_of(&rendered, i));
        let ellipse = read.observations[i]
            .track
            .as_ref()
            .and_then(|m| m.zncc_self_similarity_ellipse)
            .map(|e| e.grid_px.matrix);
        let expected = BitmapScorer::new(&planes, window)
            .score(&tile.planes(), ellipse)
            .unwrap()
            .plain_zncc;
        let score = |t: &EditableTrack| t.observations[i].track.as_ref().and_then(|m| m.plain_zncc);
        assert_eq!(score(&scored), Some(expected), "row {i}, score_bitmap");
        assert_eq!(score(&read), Some(expected), "row {i}, evaluate");
    }
    assert_eq!(walked_score(&scored), expected_walk, "score_bitmap's walk");
    assert_eq!(walked_score(&read), expected_walk, "the evaluation's walk");
}

/// On a measured track holding no reference, the reference-view rule picks
/// among the tiles through the surface everywhere it runs: the evaluation's
/// pick, whose pair ZNCCs are member coherence's through the surface, is the
/// pick a render of the bitmap given no row makes, and the bitmap is that
/// row's tile through the surface. Committed with the reference column at
/// `-1`, the writers' render picks the same observation and stores the same
/// bitmap, byte for byte.
#[test]
fn the_evaluation_the_bench_and_the_writers_pick_through_the_measured_surface() {
    use crate::bench::patch_surface::{tile_surface, RenderSurface};
    use crate::patch::member_coherence::{member_zncc_matrix, MemberCoherenceParams};
    use crate::patch::stored_bitmap::{
        render_patch_cloud_bitmaps, BitmapSurface, UnreferencedPoints,
    };
    let scene = roof_scene();
    let (edited, turned) = measured_track(&scene);
    let mut stale = turned.clone();
    if let crate::bench::Stage::Track(payload) = &mut stale.stage {
        payload.drop_stale_bitmap();
        payload.reference = None;
    }
    assert!(stale.observations.iter().all(|o| o.verdict == Verdict::In));
    let views = scene.views();
    let pool = RegionPool::for_kernel_call();

    let (read, _) = crate::bench::evaluate(
        &stale,
        &edited,
        &views,
        &pool,
        &EvaluateOptions::default(),
        &Progress::none(),
    )
    .expect("read");
    let standing = |i: usize| read.observations[i].track.as_ref()?.reference_view;
    let evaluated: Vec<usize> = (0..read.observations.len())
        .filter(|&i| standing(i).is_some_and(|s| s.reference))
        .collect();
    assert_eq!(evaluated.len(), 1, "one row is the evaluation's pick");

    // The evaluation's pair ZNCCs are the medians of member coherence's
    // rows through the surface, which the flat square's are not.
    let r = super::BITMAP_R;
    let surface = RenderSurface::of_track(&read, &edited.base, r).expect("measured");
    let images: Vec<u32> = read.observations.iter().map(|o| o.image).collect();
    let keypoints: Vec<Option<[f64; 2]>> = (0..images.len())
        .map(|i| Some(keypoint_of(&read, i)))
        .collect();
    let surfaces: Vec<Option<BitmapSurface>> = images
        .iter()
        .map(|&image| tile_surface(Some(&surface), image))
        .collect();
    assert!(surfaces.iter().all(Option::is_some));
    let patch_frame = read
        .track()
        .and_then(|p| p.patch_frame.as_ref())
        .expect("framed")
        .at_stored_precision();
    let matrix = |through: bool| {
        let mut members: Vec<(u32, crate::camera::sampler::ViewRegions<'_>)> = images
            .iter()
            .map(|&image| {
                (
                    image,
                    crate::camera::sampler::ViewRegions::new(views[image as usize].source, &pool),
                )
            })
            .collect();
        member_zncc_matrix(
            &patch_frame,
            &views,
            &mut members,
            Some(&keypoints),
            |k| surfaces[k].as_ref().filter(|_| through),
            &MemberCoherenceParams {
                resolution: r as u32,
                sampler: EvaluateOptions::default().localize.sampler,
                ..MemberCoherenceParams::default()
            },
            &Progress::none(),
        )
        .expect("rendered")
    };
    let median_row = |m: &crate::patch::member_coherence::MemberMatrix, i: usize| {
        let mut others: Vec<f64> = (0..m.len())
            .filter(|&j| j != i)
            .map(|j| m.get(i, j))
            .collect();
        others.sort_by(f64::total_cmp);
        let n = others.len();
        if n % 2 == 1 {
            others[n / 2]
        } else {
            (others[n / 2 - 1] + others[n / 2]) / 2.0
        }
    };
    let (through, flat) = (matrix(true), matrix(false));
    for i in 0..images.len() {
        let got = read.observations[i]
            .track
            .as_ref()
            .and_then(|m| m.pair_zncc)
            .expect("a pair ZNCC");
        let want = median_row(&through, i);
        assert!((got - want).abs() < 1e-12, "row {i}: {got} against {want}");
        assert_ne!(got, median_row(&flat, i), "row {i} reads the flat square");
    }

    let picked = crate::bench::fit::render_bitmap_in_place_from(
        &stale,
        &edited,
        &views,
        &pool,
        &crate::bench::FitOptions::default(),
        None,
        &Progress::none(),
    )
    .expect("rendered");
    let pick = picked.track().and_then(|p| p.reference).expect("a pick");
    assert_eq!(pick, evaluated[0], "the bench picks as the evaluation does");
    let tile = tile_through_surface(&picked, &scene, pick, keypoint_of(&picked, pick));
    let bitmap = held_bitmap(&picked);
    assert_eq!(bitmap, crate::patch::stored_bitmap::bitmap_from_tile(&tile));

    let (mut recon, row) = committed(&edited, &picked);
    let set = &recon.point_set;
    let within = set.reference_observations.as_ref().expect("a column")[row];
    assert_eq!(within, pick as i32);
    recon
        .point_set
        .reference_observations
        .as_mut()
        .expect("a column")[row] = -1;
    let frames = crate::patch::PatchCloud::from_stored_patch_frames(&recon)
        .unwrap()
        .expect("framed");
    let wrapped: Vec<_> = views.iter().copied().map(Some).collect();
    let written = render_patch_cloud_bitmaps(
        &frames,
        &recon,
        &wrapped,
        &pool,
        &crate::patch::keypoint_subpixel::KeypointSubpixelParams {
            resolution: r as u32,
            ..Default::default()
        },
        UnreferencedPoints::Pick,
        &Progress::none(),
    )
    .expect("rendered");
    assert_eq!(
        written.reference_observations[row], within,
        "the writers' pick"
    );
    assert_eq!(
        written
            .bitmaps
            .index_axis(ndarray::Axis(0), row)
            .iter()
            .copied()
            .collect::<Vec<u8>>(),
        bitmap,
        "the writers' bitmap"
    );
}

// ---- The step that measures no surface ---------------------------------------

/// The roof's measured track turned by the grown plane normal, the step that
/// measures no surface. It answers with the point's patch the flat square of
/// the frame it turned to: the
/// track carries the unmeasured surface of that frame, the report says the
/// measured one was discarded, the bitmap carries colour at every texel
/// where the surface's render left some without, and a commit stores the
/// default rows with the bitmap a fresh flat render of the committed frame
/// gives. The masked-plane normal on the same track keeps a measured
/// surface.
#[test]
fn the_grown_plane_normal_leaves_the_flat_square_of_a_measured_surface() {
    use crate::bench::{grown_plane_normal, GrownPlaneNormalOptions};
    let scene = roof_scene();
    let (edited, measured) = measured_track(&scene);
    assert!(
        held_bitmap(&measured).chunks(4).any(|t| t[3] == 0),
        "the surface's render leaves some texel without colour"
    );
    let views = scene.views();
    let pool = RegionPool::for_kernel_call();
    let none = Progress::none();
    let (turned, report) = grown_plane_normal(
        &measured,
        &edited,
        &views,
        &pool,
        &GrownPlaneNormalOptions::default(),
        &none,
    )
    .expect("the step turns the measured track");
    assert!(report.surface_discarded, "{report}");
    assert!(
        report
            .to_string()
            .ends_with("; measured patch surface discarded, the patch is its flat square"),
        "{report}"
    );
    let carried = turned
        .track()
        .and_then(|p| p.patch_surface_in_frame())
        .expect("a surface");
    assert_eq!(carried.status, PatchSurfaceStatus::Unmeasured);
    assert!(carried.height_codes_y_x.iter().all(|&c| c == 0));
    assert!(
        held_bitmap(&turned).chunks(4).all(|t| t[3] > 0),
        "the flat square's render has colour everywhere"
    );

    let (recon, row) = committed(&edited, &turned);
    let (status, codes, bits, _) = rows_of(&recon, row);
    assert_eq!(status, PatchSurfaceStatus::Unmeasured);
    assert!(codes.iter().all(|&c| c == 0));
    let default = sfmtool_sfmr_format::default_visibility_row(&codes);
    assert!(bits.iter().all(|b| *b == default));
    let frames = crate::patch::PatchCloud::from_stored_patch_frames(&recon)
        .unwrap()
        .expect("framed");
    let wrapped: Vec<_> = views.iter().copied().map(Some).collect();
    let flat = crate::patch::stored_bitmap::render_patch_cloud_bitmaps(
        &frames,
        &recon,
        &wrapped,
        &pool,
        &crate::patch::keypoint_subpixel::KeypointSubpixelParams {
            resolution: super::BITMAP_R as u32,
            ..Default::default()
        },
        crate::patch::stored_bitmap::UnreferencedPoints::Skip,
        &none,
    )
    .expect("rendered");
    assert_eq!(
        rendered_of(&recon, row).0,
        flat.bitmaps
            .index_axis(ndarray::Axis(0), row)
            .iter()
            .copied()
            .collect::<Vec<u8>>(),
        "the committed bitmap is the flat square's"
    );

    let (again, report) = masked(&measured, &edited, &scene);
    assert!(!report.surface_discarded, "{report}");
    assert_eq!(
        again
            .track()
            .and_then(|p| p.patch_surface_in_frame())
            .map(|s| s.status),
        Some(PatchSurfaceStatus::Measured)
    );
}

/// A bench fit's refine pass and `PatchCloud.refine_keypoints` render a
/// measured point's views through the same surfaces: the surface the bench
/// carries for each image ([`crate::bench::RenderSurface::of_track`]) is the
/// one the batch reads for that observation
/// ([`crate::patch::stored_bitmap::BitmapSurface::of_point`]), so the refiner
/// moves every view to the same keypoint from either, and those keypoints are
/// not the flat square's. A bench fit of the measured track places its
/// sightings elsewhere than a fit of the same track with its surface dropped,
/// so the fit's refine pass reads the surface.
#[test]
fn the_bench_and_the_batch_refine_through_the_same_surfaces() {
    use crate::bench::{fit, FitOptions, RenderSurface};
    use crate::patch::keypoint_subpixel::{refine_patch_keypoints, KeypointSubpixelParams};
    use crate::patch::stored_bitmap::BitmapSurface;

    let n = truth();
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        roof(n, 15f64.to_radians().tan()),
    );
    let measured = measure(&scene, n, Some(0), false);
    let out = measured.out;
    let r = out.point_set.patch_surface().expect("a surface").resolution;
    let edited = EditedReconstruction::new(Arc::new(out.clone()));
    let track = bench_track(&edited);
    let bench = RenderSurface::of_track(&track, &out, r).expect("a measured track");

    let set = &out.point_set;
    let rows = set.observation_offsets[0]..set.observation_offsets[1];
    let images: Vec<u32> = rows.clone().map(|j| set.tracks[j].image_index).collect();
    let keypoints = set.keypoints_xy().expect("keypoints");
    let seeds: Vec<Option<[f64; 2]>> = rows
        .clone()
        .map(|j| Some([f64::from(keypoints[[j, 0]]), f64::from(keypoints[[j, 1]])]))
        .collect();
    let batch: Vec<Option<BitmapSurface>> = rows
        .clone()
        .map(|j| BitmapSurface::of_point(set, 0, j, r))
        .collect();
    let carried: Vec<Option<BitmapSurface>> = images
        .iter()
        .map(|&image| Some(bench.of_image(image)))
        .collect();
    assert!(
        batch.iter().all(Option::is_some),
        "every observation follows the surface"
    );
    // Compared texel by texel: an excluded texel's height is `NaN`, which
    // the fields' `==` never finds equal.
    let texels = |s: &BitmapSurface| {
        let r2 = s.heights.resolution() * s.heights.resolution();
        let heights: Vec<Option<f64>> = (0..r2).map(|k| s.heights.texel_height(k)).collect();
        (heights, s.visible.clone())
    };
    assert_eq!(
        carried.iter().flatten().map(texels).collect::<Vec<_>>(),
        batch.iter().flatten().map(texels).collect::<Vec<_>>()
    );
    assert!(
        batch
            .iter()
            .flatten()
            .any(|s| s.heights.texel_height(0).is_none()
                || (0..r * r).any(|k| s.heights.texel_height(k).is_some_and(|h| h != 0.0))),
        "the surface is not the flat square"
    );

    let views = scene.views();
    let pool = RegionPool::for_kernel_call();
    let params = KeypointSubpixelParams {
        resolution: r as u32,
        ..KeypointSubpixelParams::default()
    };
    let patch = track
        .track()
        .and_then(|payload| payload.patch_frame.clone())
        .expect("a patch frame");
    let refine = |surfaces: &[Option<BitmapSurface>]| {
        refine_patch_keypoints(
            &patch,
            &views,
            &pool,
            &images,
            Some(&seeds),
            Some(0),
            |k| surfaces.get(k).and_then(Option::as_ref),
            &params,
            &Progress::none(),
        )
        .expect("the refinement reads")
        .keypoints
    };
    let through_batch = refine(&batch);
    assert_eq!(refine(&carried), through_batch);
    assert_ne!(refine(&[]), through_batch);

    let fitted = |track: &EditableTrack| {
        let (fitted, _) = fit(
            track,
            &edited,
            &views,
            &pool,
            &FitOptions::default(),
            &Progress::none(),
        )
        .expect("the fit runs");
        fitted
            .observations
            .iter()
            .map(|o| o.track.as_ref().and_then(|m| m.keypoint))
            .collect::<Vec<_>>()
    };
    let mut flat = track.clone();
    if let crate::bench::Stage::Track(payload) = &mut flat.stage {
        payload.patch_surface = None;
    }
    assert_ne!(fitted(&track), fitted(&flat));
}

/// The localizer's sub-pixel step reads a measured point's views through the
/// same surfaces from the bench and from the batch: given the surface the
/// bench carries for each image ([`crate::bench::RenderSurface::of_track`])
/// it places every view where the batch, given the surface of each
/// observation ([`crate::patch::stored_bitmap::BitmapSurface::of_point`], as
/// `PatchCloud.localize_keypoints` reads it), places it, and not where the
/// flat square places it. The bench's evaluation and a bench fit's localize
/// pass read the surface: the evaluation's seed shifts, and the sightings of
/// a fit whose refiner takes no step, differ from those of the same track
/// with its surface dropped.
#[test]
fn the_bench_and_the_batch_localize_through_the_same_surfaces() {
    use crate::bench::{evaluate, fit, EvaluateOptions, FitOptions, RenderSurface};
    use crate::patch::keypoint_localize::{
        localize_patch_cloud_keypoints, localize_patch_keypoints,
    };
    use crate::patch::stored_bitmap::BitmapSurface;
    use crate::patch::PatchCloud;

    let n = truth();
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        roof(n, 15f64.to_radians().tan()),
    );
    let out = measure(&scene, n, Some(0), false).out;
    let r = out.point_set.patch_surface().expect("a surface").resolution;
    let edited = EditedReconstruction::new(Arc::new(out.clone()));
    let track = bench_track(&edited);
    let bench = RenderSurface::of_track(&track, &out, r).expect("a measured track");

    let set = &out.point_set;
    let rows = set.observation_offsets[0]..set.observation_offsets[1];
    let images: Vec<u32> = rows.clone().map(|j| set.tracks[j].image_index).collect();
    let keypoints = set.keypoints_xy().expect("keypoints");
    let seeds: Vec<Option<[f64; 2]>> = rows
        .clone()
        .map(|j| Some([f64::from(keypoints[[j, 0]]), f64::from(keypoints[[j, 1]])]))
        .collect();
    let batch: Vec<Option<BitmapSurface>> = rows
        .clone()
        .map(|j| BitmapSurface::of_point(set, 0, j, r))
        .collect();
    assert!(
        batch.iter().all(Option::is_some),
        "every observation follows the surface"
    );
    let carried: Vec<Option<BitmapSurface>> = images
        .iter()
        .map(|&image| Some(bench.of_image(image)))
        .collect();

    let views = scene.views();
    let pool = RegionPool::for_kernel_call();
    let params = KeypointLocalizeParams {
        resolution: r as u32,
        ..KeypointLocalizeParams::default()
    };
    let patch = track
        .track()
        .and_then(|payload| payload.patch_frame.clone())
        .expect("a patch frame");
    let kernel = |surfaces: &[Option<BitmapSurface>]| {
        localize_patch_keypoints(
            &patch,
            &views,
            &pool,
            &images,
            Some(&seeds),
            Some(0),
            |k| surfaces.get(k).and_then(Option::as_ref),
            &params,
            &Progress::none(),
        )
        .expect("the localization reads")
    };
    let cloud = PatchCloud {
        patches: vec![patch.clone()],
        point_indexes: vec![0],
    };
    let of_batch = |_: usize| batch.clone();
    let through_batch = localize_patch_cloud_keypoints(
        &cloud,
        &views,
        &pool,
        std::slice::from_ref(&images),
        Some(std::slice::from_ref(&seeds)),
        Some(&[Some(0)]),
        Some(&of_batch),
        &params,
        &Progress::none(),
    )
    .expect("the batch reads")
    .remove(0);
    let through_bench = kernel(&carried);
    assert_eq!(through_bench.keypoints, through_batch.keypoints);
    assert_eq!(through_bench.zncc, through_batch.zncc);
    assert_ne!(kernel(&[]).keypoints, through_batch.keypoints);

    let mut flat = track.clone();
    if let crate::bench::Stage::Track(payload) = &mut flat.stage {
        payload.patch_surface = None;
    }
    let shifts = |track: &EditableTrack| {
        let (read, _) = evaluate(
            track,
            &edited,
            &views,
            &pool,
            &EvaluateOptions::default(),
            &Progress::none(),
        )
        .expect("the evaluation runs");
        read.observations
            .iter()
            .map(|o| o.track.as_ref().and_then(|m| m.seed_shift_px))
            .collect::<Vec<_>>()
    };
    let measured_shifts = shifts(&track);
    assert!(
        measured_shifts.iter().filter(|s| s.is_some()).count() >= 3,
        "{measured_shifts:?}"
    );
    assert_ne!(measured_shifts, shifts(&flat));

    // With the refiner taking no step, a fit's sightings are where its
    // localize pass put them.
    let localized = |track: &EditableTrack| {
        let mut options = FitOptions::default();
        options.refine.max_gn_steps = 0;
        let (fitted, _) =
            fit(track, &edited, &views, &pool, &options, &Progress::none()).expect("the fit runs");
        fitted
            .observations
            .iter()
            .map(|o| o.track.as_ref().and_then(|m| m.keypoint))
            .collect::<Vec<_>>()
    };
    assert_ne!(localized(&track), localized(&flat));
}

/// `track` without its observation `row` and without that image's
/// visibility bits, as though it had never been seen there.
fn without_row(track: &EditableTrack, row: usize) -> EditableTrack {
    let mut held_out = track.clone();
    let image = held_out.observations.remove(row).image;
    if let crate::bench::Stage::Track(payload) = &mut held_out.stage {
        if let Some(rows) = payload.patch_surface.as_mut() {
            rows.visibility_y_x_bits.retain(|(i, _)| *i != image);
        }
        payload.reference = payload.reference.map(|r| if r > row { r - 1 } else { r });
    }
    held_out
}

/// A geometry search of a measured track renders it through its surface:
/// each reference observation with its own image's visibility bits, here
/// image 1's marked unseen over the top third of the square, and an image
/// the track has no sighting in, here the roof's fourth view with its
/// observation removed, with the default row, every included texel seen. The
/// candidate's place and score are, bit for bit, the view selection's through
/// exactly those surfaces; with every view given the default row, or on the
/// flat square, which the same track gets in a value that holds no patch
/// surfaces, the score differs. The place is also the keypoint search's own
/// through the default row, and the one it finds on the flat square differs.
/// The fourth camera is turned by 2 px after its
/// photograph was taken, and the view is found where the photograph shows the
/// patch.
#[test]
fn a_geometry_search_scores_a_measured_track_through_its_surface() {
    let mut scene = roof_scene();
    let (edited, turned) = measured_track(&scene);
    let shown_at = scene.project(3, WORLD);
    scene.misplace_camera(3, 0.01, 0.0);
    let mut track = without_row(&turned, 3);
    if let crate::bench::Stage::Track(payload) = &mut track.stage {
        let rows = payload.patch_surface.as_mut().expect("a surface");
        let r = rows.resolution;
        let (_, bits) = rows
            .visibility_y_x_bits
            .iter_mut()
            .find(|(i, _)| *i == 1)
            .expect("image 1's bits");
        let mut seen = unpack_visibility_bits(bits, r * r);
        seen[..r * r / 3].fill(false);
        *bits = sfmtool_sfmr_format::pack_visibility_bits(&seen);
    }
    // Report every image it can score.
    track.thresholds.geometry_search_min_relative_zncc = 0.0;
    let views = scene.views();
    let search = |edited: &EditedReconstruction| {
        crate::bench::search_geometry(
            &track,
            0,
            edited,
            &views,
            &RegionPool::for_kernel_call(),
            &crate::bench::GeometrySearchOptions::default(),
            &Progress::none(),
        )
        .expect("the search runs")
        .1
    };
    let report = search(&edited);
    let found = report
        .matches
        .iter()
        .find(|m| m.image == 3)
        .expect("the fourth view is scored and admitted");
    assert!(
        (1.0..3.0).contains(&found.moved_px),
        "moved {}",
        found.moved_px
    );
    let off = (found.pixel[0] - shown_at[0]).hypot(found.pixel[1] - shown_at[1]);
    assert!(off < 1.0, "found {off} px from where the image shows it");

    let payload = track.track().expect("a track");
    let rows = payload.patch_surface_in_frame().expect("a surface");
    let heights = crate::reconstruction::PatchSurfaceHeights::from_codes(
        &rows.height_codes_y_x,
        rows.resolution,
    )
    .expect("decoded");
    let included: Vec<bool> = (0..rows.resolution * rows.resolution)
        .map(|k| heights.texel_height(k).is_some())
        .collect();
    assert_eq!(rows.visible_texels(3), included, "the default row");
    assert!(
        (0..3).any(|i| rows.visible_texels(i) != included),
        "test setup: some reference view does not see every included texel"
    );
    let reference_views: Vec<u32> = track.observations.iter().map(|o| o.image).collect();
    let reference_pixels: Vec<Option<[f64; 2]>> =
        track.observations.iter().map(|o| o.site()).collect();
    let placement = crate::patch::view_selection::CandidatePlacement {
        reference: payload.reference,
        reach: track.thresholds.max_shift_px,
        min_relative_zncc_long_move: 0.0,
    };
    let select = |visible: &dyn Fn(u32) -> Vec<bool>| {
        let selection = crate::patch::view_selection::select_patch_views(
            payload.patch_frame.as_ref().expect("framed"),
            &views,
            &RegionPool::for_kernel_call(),
            &reference_views,
            Some(&reference_pixels),
            |image| {
                Some(crate::patch::stored_bitmap::BitmapSurface {
                    heights: heights.clone(),
                    visible: visible(image),
                })
            },
            Some(&placement),
            &crate::patch::view_selection::ViewSelectParams {
                min_relative_zncc: 0.0,
                ..Default::default()
            },
            &Progress::none(),
        )
        .expect("the selection runs");
        let k = selection
            .admitted
            .iter()
            .position(|&i| i == 3)
            .expect("admitted");
        let place = selection.places[k - selection.track_view_count];
        (
            selection.scores[k],
            selection.self_agreement,
            place.keypoint,
        )
    };
    let (zncc, agreement, keypoint) = select(&|image| rows.visible_texels(image));
    assert_eq!(found.pixel, keypoint);
    assert_eq!(found.zncc.to_bits(), zncc.to_bits());
    assert_eq!(report.self_agreement.to_bits(), agreement.to_bits());
    let place_through = |surface: Option<&crate::patch::stored_bitmap::BitmapSurface>| {
        use crate::camera::sampler::ViewRegions;
        let pool = RegionPool::for_kernel_call();
        let patch = payload.patch_frame.as_ref().expect("framed");
        let params = KeypointLocalizeParams {
            search: track.thresholds.max_shift_px,
            ..Default::default()
        };
        let own: Vec<_> = (0..3)
            .map(|i| crate::patch::stored_bitmap::BitmapSurface {
                heights: heights.clone(),
                visible: rows.visible_texels(i),
            })
            .collect();
        let mut references: Vec<_> = reference_views
            .iter()
            .map(|&i| (i, ViewRegions::new(views[i as usize].source, &pool)))
            .collect();
        let keypoints: Vec<_> = reference_pixels.iter().map(|k| k.expect("sited")).collect();
        let built = crate::patch::keypoint_localize::TrackReferences::build(
            patch,
            &views,
            &mut references,
            &keypoints,
            payload.reference,
            None,
            |k| Some(&own[k]),
            &params,
            &Progress::none(),
        )
        .expect("the references read")
        .expect("a template");
        let mut regions = ViewRegions::new(views[3].source, &pool);
        built
            .search(
                patch,
                &views[3],
                &mut regions,
                surface,
                None,
                false,
                &params,
                &Progress::none(),
            )
            .expect("the search reads")
            .keypoint
            .expect("found")
    };
    let default_row = crate::patch::stored_bitmap::BitmapSurface {
        heights: heights.clone(),
        visible: included.clone(),
    };
    assert_eq!(found.pixel, place_through(Some(&default_row)));
    assert_ne!(found.pixel, place_through(None));
    let (default_zncc, _, _) = select(&|_| included.clone());
    assert_ne!(found.zncc.to_bits(), default_zncc.to_bits());

    let mut flat = (*edited.base).clone();
    flat.point_set.patch_surface = None;
    let flat = EditedReconstruction::new(Arc::new(flat));
    let flat_report = search(&flat);
    let flat_found = flat_report
        .matches
        .iter()
        .find(|m| m.image == 3)
        .expect("scored on the flat square too");
    assert_ne!(flat_found.zncc.to_bits(), found.zncc.to_bits());
}

// ---- Detail phases -----------------------------------------------------------

/// Every phase that closed, as `(name, depth, note)`, and the messages.
#[derive(Default)]
struct Heard {
    phases: Vec<(String, u8, Option<String>)>,
    messages: Vec<String>,
}

impl Heard {
    /// The depths of the phases named `name`.
    fn depths(&self, name: &str) -> Vec<u8> {
        self.phases
            .iter()
            .filter(|(n, _, _)| n == name)
            .map(|(_, d, _)| *d)
            .collect()
    }
}

/// Run `call` with a `Progress` detailed or not, and what it reported.
fn heard<T>(detailed: bool, call: impl FnOnce(&Progress<'_>) -> T) -> (T, Heard) {
    use crate::progress::Event;
    use std::sync::Mutex;

    let heard = Mutex::new(Heard::default());
    let sink =
        |event: Event<'_>| match event {
            Event::Leave {
                phase, depth, note, ..
            } => heard.lock().unwrap().phases.push((
                phase.to_string(),
                depth,
                note.map(str::to_string),
            )),
            Event::Message { text, .. } => heard.lock().unwrap().messages.push(text.to_string()),
            _ => {}
        };
    let result = call(&Progress::to(&sink).detailed(detailed));
    (result, heard.into_inner().unwrap())
}

/// The masked-plane normal's detail phases, with the phase each sits under.
const MASKED_PLANE_DETAIL: [(&str, &str); 16] = [
    ("setup", "masked plane normal"),
    ("crops", "rounds"),
    ("reference cells", "rounds"),
    ("view offsets", "rounds"),
    ("cell shifts", "rounds"),
    ("classes", "rounds"),
    ("tilt fit", "rounds"),
    ("surface cells", "masked plane normal"),
    ("cell surface", "masked plane normal"),
    ("heights", "masked plane normal"),
    ("turn", "masked plane normal"),
    ("texels", "masked plane normal"),
    ("agreement renders", "texels"),
    ("membership", "texels"),
    ("visibility bits", "texels"),
    ("surface write", "masked plane normal"),
];

/// A detailed masked-plane normal, from the Grown Plane stage to the reading
/// through the surface it measured, reports each of its detail phases one
/// depth under the phase it belongs to, the reading's stages under `surface
/// cells` too, and `read again`; an overview run reports none of them. The
/// track and the report are the same either way.
#[test]
fn a_detailed_masked_plane_normal_reports_each_stage() {
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        super::textured_scene::plane(truth(), 30.0, 2.0),
    );
    let facing = super::textured_scene::tilted(truth(), 5.0, 30.0);
    let edited = EditedReconstruction::new(Arc::new(surface_value(&scene, facing)));
    let track = bench_track(&edited);
    let run = |progress: &Progress<'_>| {
        crate::bench::masked_plane_normal(
            &track,
            &edited,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            &crate::bench::MaskedPlaneNormalOptions::default(),
            progress,
        )
        .expect("the step runs")
    };
    let (overview, overview_heard) = heard(false, run);
    let (detailed, detailed_heard) = heard(true, run);
    assert_eq!(format!("{:?}", overview.0), format!("{:?}", detailed.0));
    assert_eq!(format!("{:?}", overview.1), format!("{:?}", detailed.1));

    let top = detailed_heard.depths("masked plane normal");
    assert_eq!(top, [0]);
    assert_eq!(detailed_heard.depths("rounds"), [1]);
    assert_eq!(detailed_heard.depths("grown plane normal"), [1]);
    assert_eq!(detailed_heard.depths("read again"), [1]);
    let rounds = fit_of(&detailed.1).rounds as usize;
    for (name, parent) in MASKED_PLANE_DETAIL {
        let under = detailed_heard.depths(parent)[0] + 1;
        let depths = detailed_heard.depths(name);
        assert!(!depths.is_empty(), "no {name} phase");
        assert!(
            depths.contains(&under),
            "{name} not under {parent}: {depths:?}"
        );
        assert!(
            overview_heard.depths(name).is_empty(),
            "{name} without detail"
        );
    }
    // The reading's stages run once per round read and once more under
    // `surface cells`; a tilt is fitted once per step taken.
    for name in [
        "crops",
        "reference cells",
        "view offsets",
        "cell shifts",
        "classes",
    ] {
        assert!(detailed_heard.depths(name).len() > rounds, "{name}");
        // Phases close in order: one between `rounds` closing and `surface
        // cells` closing is the surface's reading.
        let closed = |n: &str| {
            detailed_heard
                .phases
                .iter()
                .position(|(p, _, _)| p == n)
                .expect("closed")
        };
        let (after, before) = (closed("rounds"), closed("surface cells"));
        let between = detailed_heard.phases[after..before]
            .iter()
            .filter(|(p, _, _)| p == name)
            .count();
        assert_eq!(between, 1, "{name} under surface cells");
    }
    assert_eq!(detailed_heard.depths("tilt fit").len(), rounds);
    assert!(overview_heard.depths("read again").is_empty());
    assert_eq!(overview_heard.depths("masked plane normal"), [0]);
}

/// The fit of [`NormalReport`]'s masked-plane estimate.
fn fit_of(report: &crate::bench::NormalReport) -> &crate::bench::MaskedPlaneFit {
    match &report.estimate {
        NormalEstimate::MaskedPlane(fit) => fit,
        other => panic!("a masked plane estimate, not {other:?}"),
    }
}

/// A detailed refinement sends, under `refine normals`, the points' steps'
/// phases summed by path with how many times each ran, and a message saying
/// they are summed; an overview run sends neither, and the value and the
/// report are the same either way.
#[test]
fn a_detailed_refine_normals_reports_the_steps_stages_summed() {
    let scene = Scene::looking_at(
        &four_views(),
        WORLD,
        camera(),
        super::textured_scene::plane(truth(), 30.0, 2.0),
    );
    let recon = surface_value(&scene, super::textured_scene::tilted(truth(), 5.0, 30.0));
    let run = |progress: &Progress<'_>| {
        refine_normals(
            &recon,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            &RefineNormalsOptions::default(),
            progress,
        )
        .expect("the run refines")
    };
    let (overview, overview_heard) = heard(false, run);
    let (detailed, detailed_heard) = heard(true, run);
    assert_eq!(format!("{:?}", overview.1), format!("{:?}", detailed.1));
    assert_eq!(
        overview.0.content_xxh128().expect("hashes").content_xxh128,
        detailed.0.content_xxh128().expect("hashes").content_xxh128
    );

    let loop_depth = detailed_heard.depths("refine normals")[0];
    let step = detailed_heard
        .phases
        .iter()
        .find(|(n, _, _)| n == "masked plane normal")
        .expect("the step's stage is sent");
    assert_eq!(step.1, loop_depth + 1);
    assert_eq!(step.2.as_deref(), Some("1 run"));
    assert_eq!(detailed_heard.depths("rounds"), [loop_depth + 2]);
    // One point read its plane once per round and once more for its surface.
    let crops = detailed_heard
        .phases
        .iter()
        .find(|(n, d, _)| n == "crops" && *d == loop_depth + 3)
        .expect("the rounds' crops are sent");
    let runs: u64 = crops
        .2
        .as_deref()
        .and_then(|n| n.split(' ').next())
        .and_then(|k| k.parse().ok())
        .expect("a count of runs");
    assert!(runs >= 1, "{crops:?}");
    assert_eq!(detailed_heard.depths("crops").len(), 2, "one row per path");
    assert!(detailed_heard
        .messages
        .iter()
        .any(|m| m.contains("summed over 1 point ")));

    for name in ["masked plane normal", "rounds", "crops"] {
        assert!(
            overview_heard.depths(name).is_empty(),
            "{name} without detail"
        );
    }
    assert!(!overview_heard.messages.iter().any(|m| m.contains("summed")));
}
