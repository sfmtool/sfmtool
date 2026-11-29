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

/// How many samples [`resample_finite`] takes on each piece of a line, a
/// piece being the stretch between two neighbouring texel edges or texel
/// centres it crosses. Within a piece the surface is one bilinear patch, so
/// the gap between the line and the surface is a quadratic (a ratio of
/// quadratics beside an excluded corner), and samples at both ends and two
/// between see every crossing but a pair that enters and leaves within a
/// third of a piece.
const SAMPLES_PER_PIECE: usize = 4;

/// The refinement steps [`refine_root`] spends on one bracketed crossing.
const MAX_REFINE_STEPS: usize = 40;

/// The residual, in old half-extents along the old normal, at which an
/// intersection counts as found: about `1/1600` of the finest height code
/// step (`0.00163` half-extents).
const INTERSECTION_TOLERANCE: f64 = 1e-6;

/// How far, in old half-extents, the height range a line is clipped to is
/// widened past the lowest and highest included heights, so that a line that
/// meets a flat part of the surface at the range's edge is not clipped away by
/// rounding.
const HEIGHT_SLACK: f64 = 1e-9;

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

/// Narrow `[lo, hi]` to the `λ` where `a + b·λ` lies in `[low, high]`.
fn clip(range: &mut (f64, f64), a: f64, b: f64, low: f64, high: f64) {
    if b == 0.0 {
        if !(low <= a && a <= high) {
            *range = (f64::INFINITY, f64::NEG_INFINITY);
        }
        return;
    }
    let (x, y) = ((low - a) / b, (high - a) / b);
    range.0 = range.0.max(x.min(y));
    range.1 = range.1.min(x.max(y));
}

/// The old finite surface read from the new frame: for each new texel the
/// point where the line through its place on the new flat square, along the
/// new normal, meets the surface the old rows describe in space. `None` where
/// the line meets no included part of it.
///
/// The search is bounded. The line is clipped to the part of it that lies
/// over the old square and between the lowest and highest included heights,
/// where alone it can meet the surface, and cut into pieces where it crosses
/// a texel edge or a texel centre (at most `4 R + 3` pieces). Each piece is
/// sampled [`SAMPLES_PER_PIECE`] times, a piece over an excluded texel
/// skipped, and a change of sign between two neighbouring samples is refined
/// by [`refine_root`]. Where the line meets the surface more than once (an
/// overhang seen along the new normal), the meeting farthest along the old
/// normal is taken: the first surface met coming from the side the surface
/// faces, where its observers are.
pub(super) fn resample_finite(
    old: &Frame,
    old_heights: &[i8],
    new: &Frame,
    r: usize,
    out: &mut [Reading],
) {
    out.fill(None);
    let decoded: Vec<f64> = old_heights
        .iter()
        .map(|&c| decode_patch_height(c).map_or(f64::NAN, f64::from))
        .collect();
    let (low, high) = decoded
        .iter()
        .filter(|h| !h.is_nan())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &x| {
            (l.min(x), h.max(x))
        });
    if low > high {
        return;
    }
    let surface = OldSurface {
        heights: &decoded,
        r,
    };
    let dc = new.centre - old.centre;
    // Along the line, the old frame's coordinates are affine in λ, the
    // height along the new normal in new half-extents.
    let step = new.normal * new.half_extent;
    let (sb, tb) = old.plane_coordinates(&step);
    let zb = step.dot(&old.normal) / old.half_extent;
    // A line crosses at most `2R + 1` grid lines in `s` and as many in `t`.
    let max_breaks = 4 * r + 4;
    let mut breaks: Vec<f64> = Vec::with_capacity(max_breaks + 2);
    for (i, slot) in out.iter_mut().enumerate() {
        let (s1, t1) = texel_centre(i, r);
        let start = dc + new.u * s1 + new.v * t1;
        let (sa, ta) = old.plane_coordinates(&start);
        let za = start.dot(&old.normal) / old.half_extent;
        let mut range = (f64::NEG_INFINITY, f64::INFINITY);
        clip(&mut range, sa, sb, -1.0, 1.0);
        clip(&mut range, ta, tb, -1.0, 1.0);
        clip(&mut range, za, zb, low - HEIGHT_SLACK, high + HEIGHT_SLACK);
        let (lo, hi) = range;
        if !(lo <= hi && lo.is_finite() && hi.is_finite()) {
            continue;
        }
        // f(λ): how far the line's point lies above the old surface, in old
        // half-extents along the old normal.
        let f = |lambda: f64| -> Option<(f64, usize)> {
            let (h, texel) = surface.height(sa + lambda * sb, ta + lambda * tb)?;
            Some((za + lambda * zb - h, texel))
        };
        // The stretch cut where `s` or `t` crosses a texel edge or a texel
        // centre: within a piece the nearest texel, and so the inclusion,
        // is one, and the surface is one bilinear patch.
        breaks.clear();
        breaks.extend([lo, hi]);
        for (a, b) in [(sa, sb), (ta, tb)] {
            if b == 0.0 {
                continue;
            }
            let (from, to) = ((a + lo * b).min(a + hi * b), (a + lo * b).max(a + hi * b));
            let first = ((from + 1.0) * r as f64).ceil() as i64;
            let last = ((to + 1.0) * r as f64).floor() as i64;
            for m in first.max(0)..=last.min(2 * r as i64) {
                breaks.push(((m as f64 / r as f64 - 1.0) - a) / b);
            }
        }
        breaks.retain(|x| x.is_finite());
        // Highest along the old normal first.
        if zb >= 0.0 {
            breaks.sort_by(|x, y| y.total_cmp(x));
        } else {
            breaks.sort_by(|x, y| x.total_cmp(y));
        }
        breaks.dedup();
        breaks.truncate(max_breaks);
        let mut previous: Option<(f64, f64)> = None;
        'pieces: for piece in breaks.windows(2) {
            let (a, b) = (piece[0], piece[1]);
            for k in 0..SAMPLES_PER_PIECE {
                // The ends taken just inside the piece, so that each sample
                // reads the piece's own nearest texel.
                let x = a
                    + (b - a)
                        * ((k as f64 / (SAMPLES_PER_PIECE - 1) as f64).clamp(1e-9, 1.0 - 1e-9));
                let Some((fx, texel)) = f(x) else {
                    previous = None;
                    continue;
                };
                if fx.abs() <= INTERSECTION_TOLERANCE {
                    *slot = Some((x, texel));
                    break 'pieces;
                }
                if let Some((xp, fp)) = previous {
                    if fp.signum() != fx.signum() {
                        if let Some(root) = refine_root(&f, (xp, fp), (x, fx)) {
                            *slot = Some(root);
                            break 'pieces;
                        }
                    }
                }
                previous = Some((x, fx));
            }
        }
    }
}

/// The root of `f` between `a` and `b`, where `f` changes sign, by the
/// Illinois form of regula falsi in at most [`MAX_REFINE_STEPS`] steps, with
/// the old texel nearest it; `None` where an evaluation leaves the surface
/// or the steps run out before the residual reaches
/// [`INTERSECTION_TOLERANCE`] or the bracket closes.
fn refine_root(
    f: &impl Fn(f64) -> Option<(f64, usize)>,
    (mut xa, mut fa): (f64, f64),
    (mut xb, mut fb): (f64, f64),
) -> Option<(f64, usize)> {
    let mut side = 0i8;
    for _ in 0..MAX_REFINE_STEPS {
        let x = if fa == fb {
            0.5 * (xa + xb)
        } else {
            xb - fb * (xb - xa) / (fb - fa)
        };
        let (fx, texel) = f(x)?;
        if fx.abs() <= INTERSECTION_TOLERANCE || (xb - xa).abs() <= 1e-12 * xa.abs().max(1.0) {
            return Some((x, texel));
        }
        if fx.signum() == fb.signum() {
            (xb, fb) = (x, fx);
            if side == -1 {
                fa *= 0.5;
            }
            side = -1;
        } else {
            (xa, fa) = (x, fx);
            if side == 1 {
                fb *= 0.5;
            }
            side = 1;
        }
    }
    None
}

/// The inclusion of a patch read from the new frame in the old patch's own
/// plane, for a finite patch whose every included code is `0`: each new
/// texel's place on the new square, carried along the new normal onto the old
/// plane, takes the old texel nearest where it lands, at height `0`, so a
/// flat patch stays flat in its new frame; `None` off the old square or
/// nearest an excluded texel.
pub(super) fn resample_flat(
    old: &Frame,
    old_heights: &[i8],
    new: &Frame,
    r: usize,
    out: &mut [Reading],
) {
    out.fill(None);
    let surface = OldSurface {
        heights: &old_heights
            .iter()
            .map(|&c| decode_patch_height(c).map_or(f64::NAN, f64::from))
            .collect::<Vec<_>>(),
        r,
    };
    let dc = new.centre - old.centre;
    let step = new.normal * new.half_extent;
    let zb = step.dot(&old.normal);
    for (i, slot) in out.iter_mut().enumerate() {
        let (s1, t1) = texel_centre(i, r);
        let start = dc + new.u * s1 + new.v * t1;
        let lambda = -start.dot(&old.normal) / zb;
        if !lambda.is_finite() {
            continue;
        }
        let (s, t) = old.plane_coordinates(&(start + step * lambda));
        *slot = surface.height(s, t).map(|(_, j)| (0.0, j));
    }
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
/// centre texel.
///
/// The heights are measured from the mean of the included centre texels'
/// readings, so the new point lies on its surface as the format states, and a
/// texel whose height then lies outside `±1` is excluded. Where that excludes
/// a centre texel, the mean is taken again over the centre texels that stay
/// included and the row encoded again, at most once per centre texel; a
/// centre texel once dropped stays excluded even where a later mean would
/// bring it back in range, so the centre height of the stored row is `0`.
pub(super) fn encode_readings(
    readings: &[Reading],
    r: usize,
    heights: &mut [i8],
    sources: &mut [Option<u32>],
) -> bool {
    let centre: Vec<usize> = centre_texels(r)
        .into_iter()
        .map(|(y, x)| y * r + x)
        .filter(|&i| readings[i].is_some())
        .collect();
    let mut kept = centre.clone();
    for _ in 0..=centre.len() {
        if kept.is_empty() {
            return false;
        }
        let gauge = kept
            .iter()
            .filter_map(|&i| readings[i].map(|(h, _)| h))
            .sum::<f64>()
            / kept.len() as f64;
        let encoded = |i: usize| {
            readings[i].and_then(|(h, j)| Some((encode_patch_height(h - gauge).ok()?, j)))
        };
        let still: Vec<usize> = kept
            .iter()
            .copied()
            .filter(|&i| encoded(i).is_some())
            .collect();
        if still.len() == kept.len() {
            for (i, (code, source)) in heights.iter_mut().zip(sources.iter_mut()).enumerate() {
                let dropped = centre.contains(&i) && !kept.contains(&i);
                match encoded(i).filter(|_| !dropped) {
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
            return true;
        }
        kept = still;
    }
    false
}
