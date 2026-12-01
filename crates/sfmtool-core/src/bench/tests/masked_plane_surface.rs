// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch surface the masked-plane normal measures, through
//! [`refine_normals`], on synthetic surfaces: a plane, which stays flat and
//! is seen whole by every view, and a roof whose two halves fall away from a
//! ridge through the point, which checks the sign and size of the heights
//! whichever observation the stored bitmap is rendered from.

use super::pairwise_flow_normal::{basis, camera, degrees, edited_of, four_views, texture, truth};
use super::scene::{Scene, WORLD};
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
            step: RefineNormalsStep::MaskedPlane(Box::default()),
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
    match report.points[0].outcome {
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
        super::pairwise_flow_normal::plane(truth(), 30.0, 2.0),
    );
    let start = super::pairwise_flow_normal::tilted(truth(), 5.0, 30.0);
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
        value + super::pairwise_flow_normal::grain(c, d, 2.0)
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
