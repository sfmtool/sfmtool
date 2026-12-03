// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch surface march, pinned to its CPU copy.
//!
//! The noop device runs no shader, so `fs_surface` in `patch.wgsl` is pinned
//! by its lines here, and the CPU copy of the march that follows those lines,
//! `sfmtool_core::reconstruction::march_patch_surface`, stands in for it.
//! Core checks that copy against the surface as it reads it
//! (`PatchSurfaceHeights::height_at`, the format's default reading); the
//! tests below check how the viewer's boxes start the march.

use sfmtool_core::reconstruction::{march_patch_surface, PatchSurfaceHeights};
use sfmtool_sfmr_format::decode_patch_height;

const SHADER: &str = include_str!("../../../shaders/patch.wgsl");

/// The lines of `fs_surface` and its helpers that `march_patch_surface`
/// follows.
#[test]
fn the_patch_shader_declares_the_march_the_core_copy_follows() {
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
        .filter_map(|&c| decode_patch_height(c))
        .fold(f32::INFINITY, f32::min);
    let high = codes
        .iter()
        .filter_map(|&c| decode_patch_height(c))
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
        let marched = march_patch_surface(&codes, R, o, d, (lo[2], hi[2]))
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
