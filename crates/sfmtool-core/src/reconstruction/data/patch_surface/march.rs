// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The march of a ray through a measured patch's height field: where a ray
//! first meets the surface [`PatchSurfaceHeights::height_at`] reads, from
//! above. `specs/core/reconstruction/patch-surface.md` § "Marching a ray
//! through the surface" is the design.
//!
//! This is the CPU copy of `fs_surface` in SfM Explorer's `patch.wgsl`, the
//! shader that draws a measured patch in the Patches point style, kept in the
//! shader's `f32` arithmetic step for step so that `sfm render-patches` and the
//! viewer draw the same surface. The viewer's `march_tests.rs` pins the
//! shader's lines that this function follows; a change to one is a change to
//! the other.

use nalgebra::Vector3;
use sfmtool_sfmr_format::{decode_patch_height, PATCH_HEIGHT_EXCLUDED};

#[cfg(doc)]
use super::PatchSurfaceHeights;

#[cfg(test)]
mod tests;

/// The bisection steps that refine a root of the cubic along a cell where a
/// corner is excluded: `ROOT_BISECTIONS` in `patch.wgsl`. Twenty halve the
/// bracket to about a millionth of the cell's span, below `f32`'s resolution
/// of the ray parameter at the box.
const ROOT_BISECTIONS: i32 = 20;

/// The padding of a patch's box along its normal, in half-extents, beyond
/// its lowest and highest included heights: `BOX_PADDING` in SfM Explorer's
/// `patch.wgsl`, so that a field of one height still gives a ray a segment to
/// cross it in.
pub(crate) const MARCH_BOX_PADDING: f64 = 1e-3;

/// `codes` with every included height negated, `PATCH_HEIGHT_EXCLUDED` kept:
/// the surface mirrored through `h = 0`, whose hits from above are the
/// surface's hits from below. Every march from below reads it.
pub(crate) fn mirrored_patch_codes(codes: &[i8]) -> Vec<i8> {
    codes
        .iter()
        .map(|&c| {
            if c == PATCH_HEIGHT_EXCLUDED {
                c
            } else {
                c.saturating_neg()
            }
        })
        .collect()
}

/// [`march_patch_surface`] for a ray in `f64` patch coordinates from any
/// distance: the `σ` of the hit along `origin + σ · direction`, or `None`
/// where the ray misses.
///
/// The `f32` march rounds a far origin, so the ray is first met with the box
/// `[-1, 1]² × height_range` in `f64`, and the march starts where it enters
/// the box, with the direction scaled to cross the box in about one unit of
/// its parameter. Every caller that marches from a camera goes through this:
/// `sfm render-patches`, a measurement endpoint and Track View's hover view.
pub(crate) fn march_patch_surface_f64(
    codes: &[i8],
    resolution: usize,
    origin: Vector3<f64>,
    direction: Vector3<f64>,
    height_range: (f64, f64),
) -> Option<f64> {
    let (lo, hi) = height_range;
    let mut s_in = 0.0f64;
    let mut s_out = f64::INFINITY;
    for (k, (a, b)) in [(-1.0, 1.0), (-1.0, 1.0), (lo, hi)].into_iter().enumerate() {
        if direction[k] == 0.0 {
            if origin[k] < a || origin[k] > b {
                return None;
            }
            continue;
        }
        let (t1, t2) = (
            (a - origin[k]) / direction[k],
            (b - origin[k]) / direction[k],
        );
        s_in = s_in.max(t1.min(t2));
        s_out = s_out.min(t1.max(t2));
    }
    if s_out.partial_cmp(&s_in) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let entry = origin + s_in * direction;
    let scale = (s_out - s_in).min(4.0 / direction.norm());
    if !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    let step = direction * scale;
    let sigma = march_patch_surface(
        codes,
        resolution,
        [entry.x as f32, entry.y as f32, entry.z as f32],
        [step.x as f32, step.y as f32, step.z as f32],
        (lo as f32, hi as f32),
    )?;
    Some(s_in + f64::from(sigma) * scale)
}

/// Where the ray `origin + σ · direction` first passes from above a patch's
/// surface to on or below it, as `σ`, or `None` where it does not within the
/// box `[-1, 1]² × [height_range.0, height_range.1]`.
///
/// Everything is in patch coordinates `(s, t, h)`: `s` and `t` from `-1` to
/// `1` across the square, `s` along the frame's `u` and `t` along its `v`,
/// and `h` in half-extents along the frame's normal. `codes` are the patch's
/// `R × R` height codes, row-major, row `y` at `t` from `1` down to `-1`, with
/// [`PATCH_HEIGHT_EXCLUDED`] at a texel the ray passes through: an excluded
/// texel, and for a caller that draws colour, one whose bitmap texel carries
/// none. The surface is the format's default reading of the codes, exactly as
/// [`PatchSurfaceHeights::height_at`] reads it; above means on the side the
/// normal points to, so a ray that meets the surface from below passes
/// through it.
///
/// The march starts where the ray enters the box, or at `origin` where that
/// is inside it, and never returns a `σ` below `0`. `height_range` is the
/// lowest and highest included height, padded by the caller so that a field
/// of one height still gives the ray a segment to cross it in (the shader
/// pads by `10⁻³` half-extents). It walks the cells between texel centres
/// the ray crosses, in order, and in each solves for the crossing in closed
/// form: a quadratic where all four corners are included, and a cubic,
/// bracketed and bisected, in each included texel's quarter of a cell where
/// one is excluded.
///
/// `None` also where `codes` is not `resolution²` long, `resolution` is `0`,
/// a coordinate is not finite or the range is empty or `NaN`. The arithmetic is `f32`, the shader's, so a caller passes an origin
/// near the box (on its face, as the shader does) rather than a far camera,
/// whose coordinates `f32` would round.
///
/// ```
/// use sfmtool_core::reconstruction::march_patch_surface;
///
/// // A flat 2 × 2 field at height 0, a ray straight down from h = 1.
/// let hit = march_patch_surface(&[0; 4], 2, [0.3, 0.2, 1.0], [0.0, 0.0, -1.0], (-1e-3, 1e-3));
/// assert!((hit.unwrap() - 1.0).abs() < 1e-6);
/// // The same ray from below finds nothing: the underside is not drawn.
/// let up = march_patch_surface(&[0; 4], 2, [0.3, 0.2, -1.0], [0.0, 0.0, 1.0], (-1e-3, 1e-3));
/// assert_eq!(up, None);
/// ```
pub fn march_patch_surface(
    codes: &[i8],
    resolution: usize,
    origin: [f32; 3],
    direction: [f32; 3],
    height_range: (f32, f32),
) -> Option<f32> {
    if resolution == 0 || resolution.checked_mul(resolution) != Some(codes.len()) {
        return None;
    }
    let finite = origin.iter().chain(&direction).all(|x| x.is_finite());
    let (low, high) = height_range;
    if !finite || low.is_nan() || high.is_nan() || low > high {
        return None;
    }
    let r = resolution;
    let o = origin;
    let d = direction.map(off_zero);
    let lo = [-1.0, -1.0, height_range.0];
    let hi = [1.0, 1.0, height_range.1];
    let mut s_in = 0.0f32;
    let mut s_out = f32::INFINITY;
    for k in 0..3 {
        let t1 = (lo[k] - o[k]) / d[k];
        let t2 = (hi[k] - o[k]) / d[k];
        s_in = s_in.max(t1.min(t2));
        s_out = s_out.min(t1.max(t2));
    }
    if s_out <= s_in {
        return None;
    }
    let side = i32::try_from(r).ok()?;
    let rf = r as f32;
    // Grid coordinates g: texel (y, x) has its centre at g = (x, y). A cell
    // is the square between four texel centres, cells -1 and R - 1 the outer
    // half texels, where the clamped corners make the surface constant.
    let g_o = [(o[0] + 1.0) * 0.5 * rf - 0.5, (1.0 - o[1]) * 0.5 * rf - 0.5];
    let dg = [d[0] * 0.5 * rf, -d[1] * 0.5 * rf];
    let g_in = [g_o[0] + s_in * dg[0], g_o[1] + s_in * dg[1]];
    let mut cell = [
        g_in[0].floor().clamp(-1.0, rf - 1.0) as i32,
        g_in[1].floor().clamp(-1.0, rf - 1.0) as i32,
    ];
    let step = [
        if dg[0] > 0.0 { 1 } else { -1 },
        if dg[1] > 0.0 { 1 } else { -1 },
    ];
    let code = |x: i32, y: i32| codes[y as usize * r + x as usize];
    let mut s_cur = s_in;
    // A ray crosses at most 2 (R + 1) cells.
    for _ in 0..2 * side + 4 {
        // Where the ray leaves this cell: the nearer of its next column and
        // row boundaries, or the box.
        let sx = ((cell[0] + i32::from(dg[0] > 0.0)) as f32 - g_o[0]) / dg[0];
        let sy = ((cell[1] + i32::from(dg[1] > 0.0)) as f32 - g_o[1]) / dg[1];
        let s_exit = sx.min(sy).min(s_out);
        let x0 = cell[0].clamp(0, side - 1);
        let x1 = (cell[0] + 1).clamp(0, side - 1);
        let y0 = cell[1].clamp(0, side - 1);
        let y1 = (cell[1] + 1).clamp(0, side - 1);
        let c = [code(x0, y0), code(x1, y0), code(x0, y1), code(x1, y1)];
        let included = c.map(|c| c != PATCH_HEIGHT_EXCLUDED);
        if included.iter().any(|&i| i) && s_exit > s_cur {
            if let Some(e) =
                cell_crossing(c, included, s_exit - s_cur, s_cur, cell, &g_o, &dg, o, d)
            {
                return Some(s_cur + e);
            }
        }
        if s_exit >= s_out {
            break;
        }
        if sx <= sy {
            cell[0] += step[0];
        } else {
            cell[1] += step[1];
        }
        if cell[0] < -1 || cell[0] > side - 1 || cell[1] < -1 || cell[1] > side - 1 {
            break;
        }
        s_cur = s_exit;
    }
    None
}

/// Where along one cell the ray first passes from above the surface to on or
/// below it, as `e` from the cell's entry at `σ = s_cur`, `0 ≤ e ≤ span`.
/// `c` are the cell's four corner codes in the order `(x0, y0)`, `(x1, y0)`,
/// `(x0, y1)`, `(x1, y1)`, and `included` which of them are included, one at
/// least.
#[allow(clippy::too_many_arguments)]
fn cell_crossing(
    c: [i8; 4],
    included: [bool; 4],
    span: f32,
    s_cur: f32,
    cell: [i32; 2],
    g_o: &[f32; 2],
    dg: &[f32; 2],
    o: [f32; 3],
    d: [f32; 3],
) -> Option<f32> {
    let m = included.map(f32::from);
    let h = [0, 1, 2, 3].map(|k| m[k] * decode_patch_height(c[k]).unwrap_or(0.0));
    // Along the ray, σ = s_cur + e: the cell's fractions fx, fy and the ray's
    // height are linear in e.
    let f0 = [
        g_o[0] + s_cur * dg[0] - cell[0] as f32,
        g_o[1] + s_cur * dg[1] - cell[1] as f32,
    ];
    let z0 = o[2] + s_cur * d[2];
    // The four bilinear weights, each quadratic in e: (1 - fx or fx) times
    // (1 - fy or fy).
    let x_lo = [1.0 - f0[0], -dg[0]];
    let x_hi = [f0[0], dg[0]];
    let y_lo = [1.0 - f0[1], -dg[1]];
    let y_hi = [f0[1], dg[1]];
    let w = [
        linear_product(x_lo, y_lo),
        linear_product(x_hi, y_lo),
        linear_product(x_lo, y_hi),
        linear_product(x_hi, y_hi),
    ];
    let sum = |k: [f32; 4]| {
        [0, 1, 2].map(|j| k[0] * w[0][j] + k[1] * w[1][j] + k[2] * w[2][j] + k[3] * w[3][j])
    };
    // The surface's height is N / W, the included corners' weighted heights
    // over their weights. The ray hits where N - z W = 0, z = z0 + d.z e: a
    // cubic of the sign of (surface - ray) wherever W > 0, so a rise through
    // zero is the ray passing below the surface, a hit from above.
    let big_n = sum(h);
    let big_w = sum(m);
    if included.iter().all(|&i| i) {
        // With all four corners included W = 1 across the cell, and N - z is
        // the quadratic of the plain bilinear surface less the ray, solved in
        // closed form: most cells take this path.
        return first_rise_quadratic([big_n[0] - z0, big_n[1] - d[2], big_n[2]], span);
    }
    let g = [
        big_n[0] - z0 * big_w[0],
        big_n[1] - z0 * big_w[1] - d[2] * big_w[0],
        big_n[2] - z0 * big_w[2] - d[2] * big_w[1],
        -d[2] * big_w[2],
    ];
    // Where a corner is excluded the cell splits at fx = 1/2 and fy = 1/2
    // into the squares of its four texels, and a hit counts only in an
    // included texel's square, where W >= 1/4.
    let cx = ((0.5 - f0[0]) / dg[0]).clamp(0.0, span);
    let cy = ((0.5 - f0[1]) / dg[1]).clamp(0.0, span);
    let mut a = 0.0;
    for b in [cx.min(cy), cx.max(cy), span] {
        if b > a {
            let mid = [f0[0] + 0.5 * (a + b) * dg[0], f0[1] + 0.5 * (a + b) * dg[1]];
            let east = mid[0] >= 0.5;
            let south = mid[1] >= 0.5;
            if included[usize::from(east) + 2 * usize::from(south)] {
                if let Some(e) = first_rise(g, a, b) {
                    return Some(e);
                }
            }
            a = b;
        }
    }
    None
}

/// `x`, moved off zero to `±10⁻³⁰` so that dividing by it gives a finite
/// number of the right sign.
fn off_zero(x: f32) -> f32 {
    if x.abs() < 1e-30 {
        if x >= 0.0 {
            1e-30
        } else {
            -1e-30
        }
    } else {
        x
    }
}

/// The product of the linear functions `a₀ + a₁ e` and `b₀ + b₁ e`, as the
/// coefficients of its quadratic, constant first.
fn linear_product(a: [f32; 2], b: [f32; 2]) -> [f32; 3] {
    [a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[1] * b[1]]
}

/// The cubic `c₀ + c₁ s + c₂ s² + c₃ s³` at `s`.
fn cubic_at(c: [f32; 4], s: f32) -> f32 {
    c[0] + s * (c[1] + s * (c[2] + s * c[3]))
}

/// The first place in `[a, b]` where the cubic `c` rises through zero, from
/// below to on or above: `first_rise` in `patch.wgsl`. The interval is cut at
/// the cubic's turning points into pieces on which it is monotone, and the
/// first piece that starts below zero and ends on or above it is bisected.
fn first_rise(c: [f32; 4], a: f32, b: f32) -> Option<f32> {
    let mut cuts = [b, b];
    let (qa, qb, qc) = (3.0 * c[3], 2.0 * c[2], c[1]);
    if qa.abs() > 1e-20 {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc > 0.0 {
            let root = disc.sqrt();
            let qq = -0.5 * (qb + if qb >= 0.0 { root } else { -root });
            let r1 = qq / qa;
            let r2 = if qq != 0.0 { qc / qq } else { b };
            cuts = [r1.min(r2), r1.max(r2)];
        }
    } else if qb.abs() > 1e-20 {
        cuts = [-qc / qb, b];
    }
    let mut lo = a;
    for hi in [cuts[0].clamp(a, b), cuts[1].clamp(a, b), b] {
        if hi > lo {
            if cubic_at(c, lo) < 0.0 && cubic_at(c, hi) >= 0.0 {
                let (mut x0, mut x1) = (lo, hi);
                for _ in 0..ROOT_BISECTIONS {
                    let mid = 0.5 * (x0 + x1);
                    if cubic_at(c, mid) < 0.0 {
                        x0 = mid;
                    } else {
                        x1 = mid;
                    }
                }
                return Some(x1);
            }
            lo = hi;
        }
    }
    None
}

/// The first place in `[0, b]` where the quadratic `c₀ + c₁ e + c₂ e²` rises
/// through zero: `first_rise_quadratic` in `patch.wgsl`. A quadratic term too
/// small to matter over the interval is dropped, and the line solved instead.
fn first_rise_quadratic(c: [f32; 3], b: f32) -> Option<f32> {
    if c[2].abs() * b <= 1e-6 * (c[1].abs() + c[0].abs() / b.max(1e-30)) {
        if c[1] > 0.0 {
            let root = -c[0] / c[1];
            if (0.0..=b).contains(&root) {
                return Some(root);
            }
        }
        return None;
    }
    let disc = c[1] * c[1] - 4.0 * c[2] * c[0];
    if disc < 0.0 {
        return None;
    }
    let root = disc.sqrt();
    let qq = -0.5 * (c[1] + if c[1] >= 0.0 { root } else { -root });
    let r1 = qq / c[2];
    let r2 = if qq != 0.0 { c[0] / qq } else { -1.0 };
    [r1.min(r2), r1.max(r2)]
        .into_iter()
        .find(|&e| (0.0..=b).contains(&e) && 2.0 * c[2] * e + c[1] > 0.0)
}
