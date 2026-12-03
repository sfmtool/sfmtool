// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The march against the surface as [`PatchSurfaceHeights::height_at`] reads
//! it, walked in fine steps along the same rays: where the brute walk finds
//! the ray passing from above the surface to below it, the march finds the
//! same place.

use super::*;
use crate::reconstruction::PatchSurfaceHeights;
use sfmtool_sfmr_format::encode_patch_height;

/// The first place along `o + σ d`, from `σ = 0` until `σ = 4`, where the ray
/// passes from above the surface to on or below it, both sides on the
/// surface, in steps of `step`: `(σ before, σ after)`.
fn brute_hit(
    heights: &PatchSurfaceHeights,
    o: [f32; 3],
    d: [f32; 3],
    step: f64,
) -> Option<(f64, f64)> {
    let mut previous: Option<f64> = None;
    let mut s = 0.0;
    while s < 4.0 {
        let p = [0, 1, 2].map(|k| o[k] as f64 + s * d[k] as f64);
        let above = heights.height_at(p[0], p[1]).map(|(h, _)| p[2] - h);
        if let (Some(before), Some(now)) = (previous, above) {
            if before > 0.0 && now <= 0.0 {
                return Some((s - step, s));
            }
        }
        previous = above;
        s += step;
    }
    None
}

/// A small deterministic generator, so the fields and rays are the same on
/// every run.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn between(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

/// An `r × r` field: a smooth surface with a ridge, and, with `holes`, about
/// one texel in seven excluded.
fn field(r: usize, rng: &mut Lcg, holes: bool) -> Vec<i8> {
    let (a, b, c) = (
        rng.between(-0.4, 0.4),
        rng.between(-0.4, 0.4),
        rng.between(1.0, 4.0),
    );
    (0..r * r)
        .map(|i| {
            let (x, y) = (i % r, i / r);
            let s = (2 * x + 1) as f32 / r as f32 - 1.0;
            let t = 1.0 - (2 * y + 1) as f32 / r as f32;
            if holes && rng.next() < 0.15 {
                return PATCH_HEIGHT_EXCLUDED;
            }
            let h = a * s * t + b * (c * s).sin() * (0.5 * c * t).cos();
            encode_patch_height(h.clamp(-1.0, 1.0) as f64).expect("a height in range")
        })
        .collect()
}

/// Rays from above and beside the patch toward a point near its square, as
/// the viewer's boxes' fragments see them: the ray starts at the camera,
/// `σ = 0`.
fn rays(rng: &mut Lcg, count: usize) -> Vec<([f32; 3], [f32; 3])> {
    (0..count)
        .map(|_| {
            let camera = [
                rng.between(-2.5, 2.5),
                rng.between(-2.5, 2.5),
                rng.between(0.6, 3.0),
            ];
            let target = [
                rng.between(-1.2, 1.2),
                rng.between(-1.2, 1.2),
                rng.between(-0.6, 0.2),
            ];
            (camera, [0, 1, 2].map(|k| target[k] - camera[k]))
        })
        .collect()
}

/// The lowest and highest included height of `codes`, padded by `10⁻³` as
/// the viewer pads its box.
fn padded_range(codes: &[i8]) -> (f32, f32) {
    let included: Vec<f32> = codes
        .iter()
        .filter_map(|&c| decode_patch_height(c))
        .collect();
    let low = included.iter().copied().fold(f32::INFINITY, f32::min);
    let high = included.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (low - 1e-3, high + 1e-3)
}

/// Run the march and the brute walk over `fields` fields and `per_field` rays
/// each; return how many rays hit and the worst disagreement in `σ` between
/// the two, after asserting that they agree on which rays hit.
fn compare(holes: bool, seed: u64, fields: usize, per_field: usize) -> (usize, f64) {
    const R: usize = 8;
    const STEP: f64 = 1e-4;
    let mut rng = Lcg(seed);
    let mut hits = 0;
    let mut worst = 0.0f64;
    for f in 0..fields {
        let codes = field(R, &mut rng, holes);
        let heights = PatchSurfaceHeights::from_codes(&codes, R).expect("a field");
        let range = padded_range(&codes);
        for (r, (o, d)) in rays(&mut rng, per_field).into_iter().enumerate() {
            let marched = march_patch_surface(&codes, R, o, d, range);
            let walked = brute_hit(&heights, o, d, STEP);
            match (marched, walked) {
                (Some(s), Some((before, after))) => {
                    hits += 1;
                    let s = s as f64;
                    let miss = if s < before {
                        before - s
                    } else if s > after {
                        s - after
                    } else {
                        0.0
                    };
                    worst = worst.max(miss);
                }
                (None, None) => {}
                (marched, walked) => panic!(
                    "field {f}, ray {r}: the march found {marched:?}, the walk {walked:?} \
                     (o {o:?}, d {d:?})"
                ),
            }
        }
    }
    (hits, worst)
}

/// On fields with every texel included, the march hits where the surface
/// is, and misses where it is not.
#[test]
fn the_march_finds_the_surface_height_at_reads() {
    let (hits, worst) = compare(false, 7, 12, 60);
    assert!(
        hits > 200,
        "only {hits} rays hit: the rays do not test the march"
    );
    assert!(worst < 2e-4, "the march's hit is {worst} off the walk's");
}

/// With excluded texels the ray passes through their squares, and the
/// surface beside them is the renormalised interpolation of the included
/// corners, as `height_at` reads it.
#[test]
fn the_march_passes_through_excluded_texels_as_height_at_reads_them() {
    let (hits, worst) = compare(true, 11, 12, 60);
    assert!(
        hits > 150,
        "only {hits} rays hit: the rays do not test the march"
    );
    assert!(worst < 2e-4, "the march's hit is {worst} off the walk's");
}

/// A ray that starts below the surface and stays there finds nothing: only
/// a crossing from above is a hit, so the underside is not drawn.
#[test]
fn the_march_finds_no_hit_from_below() {
    let codes = vec![0i8; 64];
    // From under the flat square, looking up through it.
    let hit = march_patch_surface(
        &codes,
        8,
        [0.1, 0.2, -2.0],
        [0.05, -0.1, 4.0],
        (-1e-3, 1e-3),
    );
    assert_eq!(hit, None);
    // The same ray reversed, from above, hits the square at height 0.
    let hit = march_patch_surface(
        &codes,
        8,
        [0.3, 0.0, 2.0],
        [-0.05, 0.1, -4.0],
        (-1e-3, 1e-3),
    )
    .expect("a hit from above");
    assert!((2.0 - 4.0 * hit).abs() < 1e-4, "hit at sigma {hit}");
}

/// Codes that are not `R²` long, or `R = 0`, march nothing rather than
/// reading past the row.
#[test]
fn codes_of_the_wrong_length_march_nothing() {
    let down = ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]);
    let range = (-1e-3, 1e-3);
    assert!(march_patch_surface(&[0; 4], 2, down.0, down.1, range).is_some());
    assert_eq!(march_patch_surface(&[0; 5], 2, down.0, down.1, range), None);
    assert_eq!(march_patch_surface(&[0; 3], 2, down.0, down.1, range), None);
    assert_eq!(march_patch_surface(&[], 0, down.0, down.1, range), None);
    // A NaN anywhere misses rather than panicking.
    assert_eq!(
        march_patch_surface(&[0; 4], 2, [f32::NAN, 0.0, 1.0], down.1, range),
        None
    );
}
