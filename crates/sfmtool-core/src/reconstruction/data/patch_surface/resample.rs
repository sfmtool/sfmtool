// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The geometry behind [`super::carry_patch_surface_rows`] for a patch whose
//! frame changed: how far keeping the old rows would move the surface, and
//! the old surface read again from the new frame.
//!
//! `specs/core/reconstruction/patch-surface.md` § "Resampling a moved patch"
//! states the rule. The arithmetic is `f64`: a centre is an `f64` world
//! position, the displacement compared with the keep threshold is a
//! difference of two nearby positions, and the intersection is iterated to a
//! residual far below one height code step. It runs once per texel of a moved
//! patch, a few dozen operations each, not over the pixels of an image.

use nalgebra::Vector3;
use sfmtool_sfmr_format::{centre_texels, decode_patch_height, encode_patch_height};

use super::StoredPatchFrame;

/// The secant iterations [`resample_finite`] spends on one texel's
/// intersection before it calls the texel's line a miss.
const MAX_INTERSECTION_STEPS: usize = 12;

/// The residual, in old half-extents along the old normal, at which an
/// intersection counts as found: about `1/1600` of the finest height code
/// step (`0.00163` half-extents).
const INTERSECTION_TOLERANCE: f64 = 1e-6;

/// The smallest cosine between the old and the new normal that a resample
/// reads along: below it (a turn of more than about 84°) the new normal's lines
/// graze the old surface, and the patch has no included texel.
const MIN_NORMAL_COSINE: f64 = 0.1;

fn widen(a: [f32; 3]) -> Vector3<f64> {
    Vector3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]))
}

/// A patch frame in `f64`, with what every texel's place is computed from.
pub(super) struct Frame {
    centre: Vector3<f64>,
    u: Vector3<f64>,
    v: Vector3<f64>,
    /// `normalize(u × v)`.
    normal: Vector3<f64>,
    /// `sqrt(|u × v|)`.
    half_extent: f64,
    /// The inverse of the Gram matrix of `u` and `v`, `[[a, b], [b, c]]`,
    /// which takes `(q·u, q·v)` to the `(s, t)` of a vector's part in the
    /// patch plane.
    gram_inverse: [f64; 3],
}

impl Frame {
    /// The frame of a stored patch, or `None` where any of its numbers is not
    /// finite or `u × v` is zero.
    pub(super) fn new(f: &StoredPatchFrame) -> Option<Self> {
        let (u, v) = (widen(f.u), widen(f.v));
        let centre = Vector3::from(f.position);
        let all = centre.iter().chain(u.iter()).chain(v.iter());
        if !all.into_iter().all(|c| c.is_finite()) || !f.w.is_finite() {
            return None;
        }
        let n = u.cross(&v);
        let area = n.norm();
        let (uu, uv, vv) = (u.dot(&u), u.dot(&v), v.dot(&v));
        let det = uu * vv - uv * uv;
        if !(area > 0.0 && area.is_finite() && det > 0.0 && det.is_finite()) {
            return None;
        }
        Some(Frame {
            centre,
            u,
            v,
            normal: n / area,
            half_extent: area.sqrt(),
            gram_inverse: [vv / det, -uv / det, uu / det],
        })
    }

    /// The patch coordinates `(s, t)` of `q`'s part in the patch plane.
    fn plane_coordinates(&self, q: &Vector3<f64>) -> (f64, f64) {
        let (qu, qv) = (q.dot(&self.u), q.dot(&self.v));
        let [a, b, c] = self.gram_inverse;
        (a * qu + b * qv, b * qu + c * qv)
    }
}

/// Texel `i`'s centre `(s, t)` on an `r × r` grid.
fn texel_centre(i: usize, r: usize) -> (f64, f64) {
    let (y, x) = (i / r, i % r);
    let rf = r as f64;
    ((2 * x + 1) as f64 / rf - 1.0, 1.0 - (2 * y + 1) as f64 / rf)
}

/// The largest distance, over the included texels of `heights`, between a
/// texel's place in space in the `old` frame and the place the same code
/// gives in the `new` frame, in the new frame's texel widths `2 e′ / R`.
/// `0` for a patch with no included texel.
///
/// For a finite point the part of the centre's move along the new normal is
/// left out: a resample measures its heights from the new centre
/// ([`encode_readings`]), so it gives back the same codes for a move along
/// the normal, and keeping them changes nothing a resample would correct.
/// For a point at infinity the places are directions, `d + s·u + t·v`, and
/// the heights are `0`.
pub(super) fn keep_displacement(
    old: &Frame,
    new: &Frame,
    heights: &[i8],
    r: usize,
    finite: bool,
) -> f64 {
    let mut dc = new.centre - old.centre;
    if finite {
        dc -= new.normal * dc.dot(&new.normal);
    }
    let mut largest = 0.0f64;
    for (i, &code) in heights.iter().enumerate() {
        let Some(h) = decode_patch_height(code) else {
            continue;
        };
        let h = f64::from(h);
        let (s, t) = texel_centre(i, r);
        let old_place = old.u * s + old.v * t + old.normal * (h * old.half_extent);
        let new_place = new.u * s + new.v * t + new.normal * (h * new.half_extent);
        largest = largest.max((dc + new_place - old_place).norm());
    }
    largest / (2.0 * new.half_extent / r as f64)
}

/// The old surface as [`resample_finite`] reads it: the decoded heights of an
/// `r × r` row, `NaN` at excluded texels.
struct OldSurface<'a> {
    heights: &'a [f64],
    r: usize,
}

impl OldSurface<'_> {
    /// The texel nearest `(s, t)`, or `None` outside the square.
    fn nearest(&self, s: f64, t: f64) -> Option<usize> {
        if !(s.abs() <= 1.0 && t.abs() <= 1.0) {
            return None;
        }
        let half = self.r as f64 / 2.0;
        let last = self.r - 1;
        let x = (((s + 1.0) * half).floor() as usize).min(last);
        let y = (((1.0 - t) * half).floor() as usize).min(last);
        Some(y * self.r + x)
    }

    /// The surface's height at `(s, t)` in half-extents, with the texel
    /// whose bits it takes, or `None` where the point is not on the surface:
    /// outside the square, or nearest an excluded texel. The height is the
    /// bilinear interpolation of the four texel centres around `(s, t)`,
    /// clamped to the outermost centres in the half texel between them and
    /// the square's edge, with an excluded corner's weight dropped and the
    /// rest renormalised.
    fn height(&self, s: f64, t: f64) -> Option<(f64, usize)> {
        let nearest = self.nearest(s, t)?;
        if self.heights[nearest].is_nan() {
            return None;
        }
        let r = self.r;
        if r == 1 {
            return Some((self.heights[0], 0));
        }
        let top = (r - 1) as f64;
        let fx = ((s + 1.0) * r as f64 / 2.0 - 0.5).clamp(0.0, top);
        let fy = ((1.0 - t) * r as f64 / 2.0 - 0.5).clamp(0.0, top);
        let (x0, y0) = (
            (fx.floor() as usize).min(r - 2),
            (fy.floor() as usize).min(r - 2),
        );
        let (wx, wy) = (fx - x0 as f64, fy - y0 as f64);
        let mut sum = 0.0;
        let mut weight = 0.0;
        for (dy, ky) in [(0, 1.0 - wy), (1, wy)] {
            for (dx, kx) in [(0, 1.0 - wx), (1, wx)] {
                let h = self.heights[(y0 + dy) * r + x0 + dx];
                if !h.is_nan() {
                    sum += kx * ky * h;
                    weight += kx * ky;
                }
            }
        }
        // The nearest corner is included and weighs at least 1/4.
        Some((sum / weight, nearest))
    }
}

/// Where one new texel's line meets the old surface: its height along the
/// new normal in new half-extents, before the centre is set to `0`, and the
/// old texel whose bits it takes.
pub(super) type Reading = Option<(f64, usize)>;

/// The old finite surface read from the new frame: for each new texel the
/// point where the line through its place on the new flat square, along the
/// new normal, meets the surface the old rows describe in space, found by a
/// secant iteration of at most [`MAX_INTERSECTION_STEPS`] steps. `None` where
/// the line meets no part of the old surface (it leaves the old square, comes
/// nearest an excluded texel, or the iteration does not converge).
pub(super) fn resample_finite(
    old: &Frame,
    old_heights: &[i8],
    new: &Frame,
    r: usize,
    out: &mut [Reading],
) {
    let decoded: Vec<f64> = old_heights
        .iter()
        .map(|&c| decode_patch_height(c).map_or(f64::NAN, f64::from))
        .collect();
    let surface = OldSurface {
        heights: &decoded,
        r,
    };
    out.fill(None);
    if new.normal.dot(&old.normal).abs() < MIN_NORMAL_COSINE {
        return;
    }
    let dc = new.centre - old.centre;
    // Along the line, the old frame's coordinates are affine in λ, the
    // height along the new normal in new half-extents.
    let step = new.normal * new.half_extent;
    let (sb, tb) = old.plane_coordinates(&step);
    let zb = step.dot(&old.normal) / old.half_extent;
    for (i, slot) in out.iter_mut().enumerate() {
        let (s1, t1) = texel_centre(i, r);
        let start = dc + new.u * s1 + new.v * t1;
        let (sa, ta) = old.plane_coordinates(&start);
        let za = start.dot(&old.normal) / old.half_extent;
        // f(λ): how far the line's point lies above the old surface, in old
        // half-extents along the old normal.
        let f = |lambda: f64| -> Option<(f64, usize)> {
            let (h, texel) = surface.height(sa + lambda * sb, ta + lambda * tb)?;
            Some((za + lambda * zb - h, texel))
        };
        *slot = intersect(f, -za / zb, zb);
    }
}

/// The root of `f` near `start` by the secant method, with `slope` the
/// derivative of `f` where the surface is flat (the first step's slope), or
/// `None` where an evaluation leaves the surface or the iteration does not
/// reach [`INTERSECTION_TOLERANCE`] in [`MAX_INTERSECTION_STEPS`] steps.
fn intersect(
    f: impl Fn(f64) -> Option<(f64, usize)>,
    start: f64,
    slope: f64,
) -> Option<(f64, usize)> {
    let (mut x0, (mut f0, mut texel)) = (start, f(start)?);
    if f0.abs() <= INTERSECTION_TOLERANCE {
        return Some((x0, texel));
    }
    let mut x1 = x0 - f0 / slope;
    for _ in 0..MAX_INTERSECTION_STEPS {
        let (f1, t1) = f(x1)?;
        texel = t1;
        if f1.abs() <= INTERSECTION_TOLERANCE {
            return Some((x1, texel));
        }
        let denominator = f1 - f0;
        if denominator == 0.0 || !denominator.is_finite() {
            return None;
        }
        let x2 = x1 - f1 * (x1 - x0) / denominator;
        if !x2.is_finite() {
            return None;
        }
        (x0, f0, x1) = (x1, f1, x2);
    }
    None
}

/// The inclusion of a point at infinity read from the new frame: each new
/// texel's direction `d′ + s′·u′ + t′·v′`, carried along its ray onto the old
/// patch's tangent plane, takes the old texel nearest where it lands, at
/// height `0`; `None` off the old square, nearest an excluded texel, or where
/// the ray does not meet the old plane in front.
pub(super) fn resample_at_infinity(
    old: &Frame,
    old_heights: &[i8],
    new: &Frame,
    r: usize,
    out: &mut [Reading],
) {
    out.fill(None);
    if new.normal.dot(&old.normal).abs() < MIN_NORMAL_COSINE {
        return;
    }
    let decoded: Vec<f64> = old_heights
        .iter()
        .map(|&c| decode_patch_height(c).map_or(f64::NAN, f64::from))
        .collect();
    let surface = OldSurface {
        heights: &decoded,
        r,
    };
    let plane = old.centre.dot(&old.normal);
    for (i, slot) in out.iter_mut().enumerate() {
        let (s1, t1) = texel_centre(i, r);
        let direction = new.centre + new.u * s1 + new.v * t1;
        let mu = plane / direction.dot(&old.normal);
        if !(mu > 0.0 && mu.is_finite()) {
            continue;
        }
        let (s, t) = old.plane_coordinates(&(direction * mu - old.centre));
        *slot = surface
            .nearest(s, t)
            .filter(|&j| !decoded[j].is_nan())
            .map(|j| (0.0, j));
    }
}

/// The new height row of a resampled patch from its readings, written into
/// `heights` with the old texel each new one takes its bits from in
/// `sources`, or `false` where the result cannot be stored: no included
/// centre texel. The heights are measured from the mean of the included
/// centre texels' readings, so the new point lies on its surface as the
/// format states; a texel whose height then lies outside `±1` is excluded.
pub(super) fn encode_readings(
    readings: &[Reading],
    r: usize,
    heights: &mut [i8],
    sources: &mut [Option<u32>],
) -> bool {
    let centre: Vec<f64> = centre_texels(r)
        .into_iter()
        .filter_map(|(y, x)| readings[y * r + x].map(|(h, _)| h))
        .collect();
    if centre.is_empty() {
        return false;
    }
    let gauge = centre.iter().sum::<f64>() / centre.len() as f64;
    for ((reading, code), source) in readings
        .iter()
        .zip(heights.iter_mut())
        .zip(sources.iter_mut())
    {
        match reading.and_then(|(h, j)| Some((encode_patch_height(h - gauge).ok()?, j))) {
            Some((c, j)) => {
                *code = c;
                *source = Some(j as u32);
            }
            None => {
                *code = sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED;
                *source = None;
            }
        }
    }
    centre_texels(r)
        .into_iter()
        .any(|(y, x)| sources[y * r + x].is_some())
}
