// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch surface march, mirrored on the CPU.
//!
//! The noop device runs no shader, so `fs_surface` in `patch.wgsl` is pinned
//! by its lines and mirrored here in `f32`, the precision the shader computes
//! in. The mirror is checked against the surface as the core reads it
//! (`PatchSurfaceHeights::height_at`, the format's default reading), walked in
//! fine steps along the same rays: where the brute walk finds the ray passing
//! from above the surface to below it, the march finds the same place.

use sfmtool_core::reconstruction::PatchSurfaceHeights;

const SHADER: &str = include_str!("../../../shaders/patch.wgsl");

/// `EXCLUDED_CODE` in `patch.wgsl`.
const EXCLUDED: i8 = -128;
/// `ROOT_BISECTIONS` in `patch.wgsl`.
const ROOT_BISECTIONS: i32 = 20;

/// The lines of `fs_surface` and its helpers that the mirror below follows.
#[test]
fn the_patch_shader_declares_the_march_this_module_mirrors() {
    for line in [
        "const EXCLUDED_CODE: i32 = -128;",
        "const ROOT_BISECTIONS: i32 = 20;",
        "const BOX_PADDING: f32 = 1e-3;",
        "return c * (32.0 + abs(c)) / 20193.0;",
        "return vec3<f32>(a.x * b.x, a.x * b.y + a.y * b.x, a.y * b.y);",
        "return c.x + s * (c.y + s * (c.z + s * c.w));",
        "let s_in = max(max(max(t_near.x, t_near.y), t_near.z), 0.0);",
        "let s_out = min(min(t_far.x, t_far.y), t_far.z);",
        "let g_o = vec2<f32>((o.x + 1.0) * 0.5 * r - 0.5, (1.0 - o.y) * 0.5 * r - 0.5);",
        "let dg = vec2<f32>(d.x * 0.5 * r, -d.y * 0.5 * r);",
        "var cell = vec2<i32>(clamp(floor(g_in), vec2<f32>(-1.0), vec2<f32>(r - 1.0)));",
        "for (var i = 0; i < 2 * side + 4; i++) {",
        "let sx = (f32(cell.x + select(0, 1, dg.x > 0.0)) - g_o.x) / dg.x;",
        "let sy = (f32(cell.y + select(0, 1, dg.y > 0.0)) - g_o.y) / dg.y;",
        "let s_exit = min(min(sx, sy), s_out);",
        "let x0 = clamp(cell.x, 0, side - 1);",
        "let x1 = clamp(cell.x + 1, 0, side - 1);",
        "let y0 = clamp(cell.y, 0, side - 1);",
        "let y1 = clamp(cell.y + 1, 0, side - 1);",
        "return select(x, select(-1e-30, 1e-30, x >= 0.0), abs(x) < 1e-30);",
        "let d = vec3<f32>(off_zero(d_raw.x), off_zero(d_raw.y), off_zero(d_raw.z));",
        "let step = vec2<i32>(select(-1, 1, dg.x > 0.0), select(-1, 1, dg.y > 0.0));",
        "if any(included) && s_exit > s_cur {",
        "let f0 = g_o + s_cur * dg - vec2<f32>(cell);",
        "let x_lo = vec2<f32>(1.0 - f0.x, -dg.x);",
        "let x_hi = vec2<f32>(f0.x, dg.x);",
        "let y_lo = vec2<f32>(1.0 - f0.y, -dg.y);",
        "let y_hi = vec2<f32>(f0.y, dg.y);",
        "let w00 = linear_product(x_lo, y_lo);",
        "let w10 = linear_product(x_hi, y_lo);",
        "let w01 = linear_product(x_lo, y_hi);",
        "let w11 = linear_product(x_hi, y_hi);",
        "select(included.x, included.y, east),",
        "select(included.z, included.w, east),",
        "let qq = -0.5 * (qb + select(-root, root, qb >= 0.0));",
        "let r2 = select(b, qc / qq, qq != 0.0);",
        "hi = clamp(cuts[piece], a, b);",
        "let r2 = select(-1.0, c.x / qq, qq != 0.0);",
        "if s_exit >= s_out {",
        "if sx <= sy {",
        "if cell.x < -1 || cell.x > side - 1 || cell.y < -1 || cell.y > side - 1 {",
        "let z0 = o.z + s_cur * d.z;",
        "let big_n = h.x * w00 + h.y * w10 + h.z * w01 + h.w * w11;",
        "let big_w = m.x * w00 + m.y * w10 + m.z * w01 + m.w * w11;",
        "big_n.x - z0 * big_w.x,",
        "big_n.y - z0 * big_w.y - d.z * big_w.x,",
        "big_n.z - z0 * big_w.z - d.z * big_w.y,",
        "-d.z * big_w.z,",
        "let cx = clamp((0.5 - f0.x) / dg.x, 0.0, span);",
        "let cy = clamp((0.5 - f0.y) / dg.y, 0.0, span);",
        "let mid = f0 + 0.5 * (a + b) * dg;",
        "let east = mid.x >= 0.5;",
        "let south = mid.y >= 0.5;",
        "if g_lo < 0.0 && g_hi >= 0.0 {",
        "if all(included) {",
        "vec3<f32>(big_n.x - z0, big_n.y - d.z, big_n.z),",
        "if abs(c.z) * b <= 1e-6 * (abs(c.y) + abs(c.x) / max(b, 1e-30)) {",
        "let disc = c.y * c.y - 4.0 * c.z * c.x;",
        "let qq = -0.5 * (c.y + select(-root, root, c.y >= 0.0));",
        "if e >= 0.0 && e <= b && 2.0 * c.z * e + c.y > 0.0 {",
        "if cubic_at(c, mid) < 0.0 {",
        "let uv = clamp((g_o + s_hit * dg + 0.5) / r, vec2<f32>(0.0), vec2<f32>(1.0));",
    ] {
        assert!(
            SHADER.lines().any(|l| l.trim() == line),
            "patch.wgsl does not declare `{line}`"
        );
    }
}

fn height_of_code(code: i8) -> f32 {
    let c = code as f32;
    c * (32.0 + c.abs()) / 20193.0
}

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

fn linear_product(a: [f32; 2], b: [f32; 2]) -> [f32; 3] {
    [a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[1] * b[1]]
}

fn cubic_at(c: [f32; 4], s: f32) -> f32 {
    c[0] + s * (c[1] + s * (c[2] + s * c[3]))
}

/// `first_rise` in `patch.wgsl`.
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
    // The three pieces of the shader, ending at the two cuts and at `b`.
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

/// `first_rise_quadratic` in `patch.wgsl`.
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

/// The march's step to the next cell: across the nearer boundary.
fn advance(cell: &mut [i32; 2], s_exit: f32, sx: f32, sy: f32, step: [i32; 2]) -> f32 {
    if sx <= sy {
        cell[0] += step[0];
    } else {
        cell[1] += step[1];
    }
    s_exit
}

/// Whether the walk has left the cells of the square.
fn outside(cell: [i32; 2], side: i32) -> bool {
    cell[0] < -1 || cell[0] > side - 1 || cell[1] < -1 || cell[1] > side - 1
}

/// `fs_surface`'s march over one field of `r × r` codes, for the ray
/// `o + σ d`: the `σ` of its hit, or `None` where it misses.
fn march(codes: &[i8], r: usize, o: [f32; 3], d: [f32; 3], h_range: (f32, f32)) -> Option<f32> {
    let d = d.map(off_zero);
    let lo = [-1.0, -1.0, h_range.0];
    let hi = [1.0, 1.0, h_range.1];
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
    let side = r as i32;
    let rf = r as f32;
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
    for _ in 0..2 * side + 4 {
        let sx = ((cell[0] + i32::from(dg[0] > 0.0)) as f32 - g_o[0]) / dg[0];
        let sy = ((cell[1] + i32::from(dg[1] > 0.0)) as f32 - g_o[1]) / dg[1];
        let s_exit = sx.min(sy).min(s_out);
        let x0 = cell[0].clamp(0, side - 1);
        let x1 = (cell[0] + 1).clamp(0, side - 1);
        let y0 = cell[1].clamp(0, side - 1);
        let y1 = (cell[1] + 1).clamp(0, side - 1);
        let c = [code(x0, y0), code(x1, y0), code(x0, y1), code(x1, y1)];
        let included = c.map(|c| c != EXCLUDED);
        if included.iter().any(|&i| i) && s_exit > s_cur {
            let m = included.map(f32::from);
            let h = [0, 1, 2, 3].map(|k| m[k] * height_of_code(c[k]));
            let span = s_exit - s_cur;
            let f0 = [
                g_o[0] + s_cur * dg[0] - cell[0] as f32,
                g_o[1] + s_cur * dg[1] - cell[1] as f32,
            ];
            let z0 = o[2] + s_cur * d[2];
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
            let big_n = sum(h);
            let big_w = sum(m);
            let g = [
                big_n[0] - z0 * big_w[0],
                big_n[1] - z0 * big_w[1] - d[2] * big_w[0],
                big_n[2] - z0 * big_w[2] - d[2] * big_w[1],
                -d[2] * big_w[2],
            ];
            if included.iter().all(|&i| i) {
                if let Some(e) =
                    first_rise_quadratic([big_n[0] - z0, big_n[1] - d[2], big_n[2]], span)
                {
                    return Some(s_cur + e);
                }
                s_cur = advance(&mut cell, s_exit, sx, sy, step);
                if s_exit >= s_out || outside(cell, side) {
                    break;
                }
                continue;
            }
            let cx = ((0.5 - f0[0]) / dg[0]).clamp(0.0, span);
            let cy = ((0.5 - f0[1]) / dg[1]).clamp(0.0, span);
            let cuts = [cx.min(cy), cx.max(cy)];
            let mut a = 0.0;
            // The three pieces of the shader, ending at the two cuts and at
            // `span`.
            for b in [cuts[0], cuts[1], span] {
                if b > a {
                    let mid = [f0[0] + 0.5 * (a + b) * dg[0], f0[1] + 0.5 * (a + b) * dg[1]];
                    let east = mid[0] >= 0.5;
                    let south = mid[1] >= 0.5;
                    let own = included[usize::from(east) + 2 * usize::from(south)];
                    if own {
                        if let Some(e) = first_rise(g, a, b) {
                            return Some(s_cur + e);
                        }
                    }
                    a = b;
                }
            }
        }
        if s_exit >= s_out {
            break;
        }
        s_cur = advance(&mut cell, s_exit, sx, sy, step);
        if outside(cell, side) {
            break;
        }
    }
    None
}

/// The first place along `o + σ d`, from `σ = 0` until the ray leaves the
/// square's column, where the ray passes from above the surface to on or below
/// it, both sides on the surface, in steps of `step`: `(σ before, σ after)`.
fn brute_hit(
    heights: &PatchSurfaceHeights,
    o: [f32; 3],
    d: [f32; 3],
    step: f64,
) -> Option<(f64, f64)> {
    let at = |s: f64| {
        let p = [0, 1, 2].map(|k| o[k] as f64 + s * d[k] as f64);
        (p, heights.height_at(p[0], p[1]))
    };
    let mut previous: Option<f64> = None;
    let mut s = 0.0;
    while s < 4.0 {
        let (p, surface) = at(s);
        let above = surface.map(|(h, _)| p[2] - h);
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
                return EXCLUDED;
            }
            let h = a * s * t + b * (c * s).sin() * (0.5 * c * t).cos();
            sfmtool_sfmr_format::encode_patch_height(h.clamp(-1.0, 1.0) as f64)
                .expect("a height in range")
        })
        .collect()
}

/// Rays from above and beside the patch toward a point near its square, as
/// the boxes' fragments see them: the ray starts at the camera, `σ = 0`.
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
            let d = [0, 1, 2].map(|k| target[k] - camera[k]);
            (camera, d)
        })
        .collect()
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
        let included: Vec<f32> = codes
            .iter()
            .filter(|&&c| c != EXCLUDED)
            .map(|&c| height_of_code(c))
            .collect();
        let low = included.iter().copied().fold(f32::INFINITY, f32::min);
        let high = included.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        // The box's padding, BOX_PADDING in patch.wgsl.
        let range = (low - 1e-3, high + 1e-3);
        for (r, (o, d)) in rays(&mut rng, per_field).into_iter().enumerate() {
            let marched = march(&codes, R, o, d, range);
            let walked = brute_hit(&heights, o, d, STEP);
            match (marched, walked) {
                (Some(s), Some((before, after))) => {
                    hits += 1;
                    let miss = if (s as f64) < before {
                        before - s as f64
                    } else if (s as f64) > after {
                        s as f64 - after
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
fn the_march_finds_the_surface_the_core_reads() {
    let (hits, worst) = compare(false, 7, 12, 60);
    assert!(
        hits > 200,
        "only {hits} rays hit: the rays do not test the march"
    );
    assert!(worst < 2e-4, "the march's hit is {worst} off the walk's");
}

/// With excluded texels the ray passes through their squares, and the
/// surface beside them is the renormalised interpolation of the included
/// corners, as the core reads it.
#[test]
fn the_march_passes_through_excluded_texels_as_the_core_reads_them() {
    let (hits, worst) = compare(true, 11, 12, 60);
    assert!(
        hits > 150,
        "only {hits} rays hit: the rays do not test the march"
    );
    assert!(worst < 2e-4, "the march's hit is {worst} off the walk's");
}

/// The lines of `place_surface` that choose which faces of a box are drawn,
/// which `box_draw` below mirrors.
#[test]
fn the_patch_shader_declares_the_box_faces_this_module_mirrors() {
    for line in [
        "let lo = vec3<f32>(-1.0, -1.0, in.height_min - BOX_PADDING);",
        "let hi = vec3<f32>(1.0, 1.0, in.height_max + BOX_PADDING);",
        "let inside = all(p_cam >= lo - margin) && all(p_cam <= hi + margin);",
        "let a = face / 2u;",
        "let side = face % 2u;",
        "let beyond = select(p_cam[a] < lo[a], p_cam[a] > hi[a], side == 1u);",
    ] {
        assert!(
            SHADER.lines().any(|l| l.trim() == line),
            "patch.wgsl does not declare `{line}`"
        );
    }
}

/// `place_surface` drops a box's vertex for these reasons alone: the patch is
/// not marched in this draw, its frame is degenerate, the camera is inside
/// the box and the face is not the quad, or the camera is not beyond the face.
/// None of them is the camera's height, so a box is drawn from below as from
/// above: a ray from below the surface can still meet it from above.
#[test]
fn the_box_is_dropped_only_where_no_ray_from_the_camera_can_hit() {
    // The function's lines up to its closing brace, found by line rather than
    // by "\n}\n", which a checkout with CRLF line endings does not contain.
    let start = SHADER.find("fn place_surface(").expect("place_surface");
    let lines: Vec<&str> = SHADER[start..]
        .lines()
        .take_while(|l| *l != "}")
        .map(str::trim)
        .collect();
    // Every mention of surface_clipped is a return on a line of its own, so a
    // drop written on one line with its condition is not missed below.
    assert_eq!(
        lines
            .iter()
            .filter(|l| l.contains("surface_clipped"))
            .collect::<Vec<_>>(),
        lines
            .iter()
            .filter(|l| **l == "return surface_clipped();")
            .collect::<Vec<_>>(),
    );
    let guards: Vec<&str> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| **l == "return surface_clipped();")
        .map(|(i, _)| {
            *lines[..i]
                .iter()
                .rev()
                .find(|l| l.starts_with("if "))
                .expect("a guard")
        })
        .collect();
    assert_eq!(
        guards,
        [
            "if in.measured == 0u || recon.patch_surfaces == 0u || in.w == 0.0",
            "if area <= 0.0 {",
            "if face != 0u {",
            "if !beyond {",
        ],
    );
}

/// How `place_surface` draws a box for a camera at `p_cam` in patch
/// coordinates.
#[derive(Debug, PartialEq)]
enum BoxDraw {
    /// The camera is inside the box, or within `margin` of it: the box is
    /// replaced by a quad just past the near plane, and every ray starts its
    /// march at the camera.
    Inside,
    /// The faces drawn, in the shader's order: face `2 a + side` lies on axis
    /// `a`, at `lo` for side 0 and at `hi` for side 1.
    Faces([bool; 6]),
}

/// `place_surface`'s choice of faces, for the box `lo` to `hi` and the margin
/// within which the camera counts as inside it.
fn box_draw(p_cam: [f32; 3], lo: [f32; 3], hi: [f32; 3], margin: [f32; 3]) -> BoxDraw {
    if (0..3).all(|k| p_cam[k] >= lo[k] - margin[k] && p_cam[k] <= hi[k] + margin[k]) {
        return BoxDraw::Inside;
    }
    BoxDraw::Faces(std::array::from_fn(|face| {
        let (a, side) = (face / 2, face % 2);
        if side == 1 {
            p_cam[a] > hi[a]
        } else {
            p_cam[a] < lo[a]
        }
    }))
}

/// Where the ray `camera + σ d` enters the box `lo` to `hi`, and the face it
/// enters through, numbered as in [`BoxDraw::Faces`].
fn box_entry(camera: [f32; 3], d: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> ([f32; 3], usize) {
    let (mut s_in, mut face) = (f32::NEG_INFINITY, 0);
    for k in 0..3 {
        let (t1, t2) = ((lo[k] - camera[k]) / d[k], (hi[k] - camera[k]) / d[k]);
        if t1.min(t2) > s_in {
            s_in = t1.min(t2);
            face = 2 * k + usize::from(d[k] < 0.0);
        }
    }
    (std::array::from_fn(|k| camera[k] + s_in * d[k]), face)
}

/// A camera below the surface's lowest height still sees a part that rises
/// more steeply than its ray. The field is flat at -0.5 across most of the
/// square and climbs to 0.9 toward +s, a slope of 2.8 half-extents per unit
/// of s. Each ray below rises at less than that, starts under the lowest
/// height, and meets the climb from above: one after passing up through the
/// flat part's underside, one after entering through the side of the box
/// above the flat part, and one from a camera close enough to count as inside
/// the box. The box is drawn for each, through the face the ray enters by, and
/// the march from there hits where the brute walk does.
#[test]
fn a_camera_below_the_surface_sees_a_steep_rise_from_above() {
    const R: usize = 8;
    let column = [-0.5, -0.5, -0.5, -0.5, -0.5, 0.2, 0.9, 0.9];
    let codes: Vec<i8> = (0..R * R)
        .map(|i| sfmtool_sfmr_format::encode_patch_height(column[i % R]).expect("in range"))
        .collect();
    let heights = PatchSurfaceHeights::from_codes(&codes, R).expect("a field");
    let low = codes
        .iter()
        .map(|&c| height_of_code(c))
        .fold(f32::INFINITY, f32::min);
    let high = codes
        .iter()
        .map(|&c| height_of_code(c))
        .fold(f32::NEG_INFINITY, f32::max);
    let (lo, hi) = ([-1.0, -1.0, low - 1e-3], [1.0, 1.0, high + 1e-3]);
    let near = [0.05; 3];

    for (camera, target, entering) in [
        // Up through the underside of the flat part: the bottom face.
        ([-0.8, 0.1, -1.2], [0.2, 0.1, 0.0], Some(4)),
        // Through the side of the box at s = -1, above the flat part.
        ([-3.0, 0.1, -0.8], [0.6, 0.1, 0.6], Some(0)),
        // From just under the box, inside its margin.
        ([-0.8, 0.1, low - 0.03], [0.6, 0.1, 0.6], None),
    ] {
        assert!(camera[2] < low, "the camera is below the surface");
        let d: [f32; 3] = std::array::from_fn(|k| target[k] - camera[k]);
        let o = match (box_draw(camera, lo, hi, near), entering) {
            (BoxDraw::Faces(faces), Some(face)) => {
                let (o, entry_face) = box_entry(camera, d, lo, hi);
                assert_eq!(
                    entry_face, face,
                    "the ray from {camera:?} enters by face {face}"
                );
                assert!(
                    faces[face],
                    "face {face} is drawn for {camera:?}: {faces:?}"
                );
                o
            }
            (BoxDraw::Inside, None) => camera,
            (drawn, _) => panic!("the camera at {camera:?} draws {drawn:?}"),
        };
        let marched = march(&codes, R, o, d, (lo[2], hi[2]))
            .unwrap_or_else(|| panic!("the ray from {camera:?} misses the rise"));
        let (before, after) = brute_hit(&heights, o, d, 1e-4).expect("the walk's hit");
        assert!(
            (before - 2e-4..=after + 2e-4).contains(&(marched as f64)),
            "the march hits at {marched}, the walk between {before} and {after}"
        );
        // The hit is on the climb, not on the flat part's underside.
        let s = o[0] + marched * d[0];
        assert!(s > 0.125, "the hit is at s = {s}, not on the climb");
    }
}

/// A ray that starts below the surface and stays there finds nothing: only
/// a crossing from above is a hit, so the underside is not drawn.
#[test]
fn the_march_finds_no_hit_from_below() {
    let codes = vec![0i8; 64];
    // From under the flat square, looking up through it.
    let hit = march(
        &codes,
        8,
        [0.1, 0.2, -2.0],
        [0.05, -0.1, 4.0],
        (-1e-3, 1e-3),
    );
    assert_eq!(hit, None);
    // The same ray reversed, from above, hits the square at height 0.
    let hit = march(
        &codes,
        8,
        [0.3, 0.0, 2.0],
        [-0.05, 0.1, -4.0],
        (-1e-3, 1e-3),
    )
    .expect("a hit from above");
    assert!((2.0 - 4.0 * hit).abs() < 1e-4, "hit at sigma {hit}");
}
