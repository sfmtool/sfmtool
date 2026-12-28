// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The gain a patch takes from its point's view-direction term, mirrored on
//! the CPU.
//!
//! The noop device runs no shader, so `view_direction_gain` and `lit_texel`
//! in `patch.wgsl` are pinned line by line and mirrored here in `f32`, the
//! precision the shader computes in, and the mirror is checked against gains
//! worked out by hand.

use super::super::super::gpu_types::{PatchInstance, PatchUniforms};

const SHADER: &str = include_str!("../../../shaders/patch.wgsl");

type V3 = nalgebra::Vector3<f32>;

/// `view_direction_gain` in `patch.wgsl`, with the box ticked.
fn gain(term: [f32; 4], bounds: [f32; 2], centre: V3, u: V3, v: V3, camera_pos: V3) -> f32 {
    if bounds[0] >= bounds[1] {
        return 1.0;
    }
    let (u_axis, v_axis) = (u.normalize(), v.normalize());
    let normal = u_axis.cross(&v_axis).normalize();
    let to_eye = camera_pos - centre;
    let distance = to_eye.norm();
    let d = if distance > 0.0 {
        to_eye / distance
    } else {
        normal
    };
    let stops = V3::new(term[0], term[1], term[2]).dot(&V3::new(
        d.dot(&u_axis),
        d.dot(&v_axis),
        d.dot(&normal),
    ));
    (stops.clamp(bounds[0], bounds[1]) - term[3]).exp2()
}

/// `lit_texel` in `patch.wgsl`.
fn lit_texel(rgb: [f32; 3], gain: f32) -> [f32; 3] {
    rgb.map(|c| (c * gain).min(1.0))
}

/// The coefficients `[0.5, -0.25, 1]` with the reference square to the patch,
/// where the term is `1`.
const TERM: [f32; 4] = [0.5, -0.25, 1.0, 1.0];

/// The lowest and highest value [`TERM`] takes over views from `(0, 0, 1)`,
/// `(0.6, 0, 0.8)` and `(0, 0.8, 0.6)`: `1`, `1.1` and `0.4`.
const BOUNDS: [f32; 2] = [0.4, 1.1];

/// The gain of a patch at `(1, 2, 3)` facing `+z`, `u` along `+x`, from an eye
/// at `offset` from it.
fn gain_from(bounds: [f32; 2], offset: [f32; 3]) -> f32 {
    let centre = V3::new(1.0, 2.0, 3.0);
    let (u, v) = (V3::x() * 0.25, V3::y() * 0.25);
    gain(TERM, bounds, centre, u, v, centre + V3::from(offset))
}

fn assert_near(got: f32, expected: f32, what: &str) {
    assert!(
        (got - expected).abs() < 1e-5,
        "{what}: {got}, not {expected}"
    );
}

/// The shader's lines are the ones mirrored here, both ways a patch is drawn
/// take the gain, and both multiply the texel by it before the tint.
#[test]
fn the_patch_shader_declares_the_gain_this_module_mirrors() {
    let count = |line: &str| SHADER.lines().filter(|l| l.trim() == line).count();
    for line in [
        "if uniforms.view_direction == 0u || bounds.x >= bounds.y {",
        "let u_axis = normalize(u);",
        "let v_axis = normalize(v);",
        "let normal = normalize(cross(u_axis, v_axis));",
        "let to_eye = uniforms.camera_pos - centre;",
        "let distance = length(to_eye);",
        "let d = select(normal, to_eye / distance, distance > 0.0);",
        "let stops = dot(term.xyz, vec3<f32>(dot(d, u_axis), dot(d, v_axis), dot(d, normal)));",
        "return exp2(clamp(stops, bounds.x, bounds.y) - term.w);",
        "return min(rgb * gain, vec3<f32>(1.0));",
    ] {
        assert_eq!(count(line), 1, "`{line}`");
    }
    // The surfels' stages and the patch surfaces', each with its own.
    for line in [
        "@location(13) view_direction_term: vec4<f32>,",
        "@location(14) view_direction_bounds: vec2<f32>,",
        "out.gain = view_direction_gain(",
        "var rgb = mix(lit_texel(texel.rgb, in.gain), recon.tint_color.rgb, recon.tint_color.a);",
    ] {
        assert_eq!(count(line), 2, "`{line}`");
    }
    // Each is given the patch's centre and half-vectors in that order.
    let words = SHADER.split_whitespace().collect::<Vec<_>>().join(" ");
    for frame in ["centre, u_halfvec, v_halfvec,", "centre, u, v,"] {
        let call = format!(
            "out.gain = view_direction_gain( in.view_direction_term, \
             in.view_direction_bounds, {frame} );"
        );
        assert_eq!(words.matches(&call).count(), 1, "`{call}`");
    }
    // A surfel at infinity leaves `place` before the gain is worked out, with
    // the 1 it started with.
    let place = &SHADER[SHADER.find("fn place(").expect("place")..];
    let at = |what: &str| place.find(what).unwrap_or_else(|| panic!("`{what}`"));
    let start = at("out.gain = 1.0;");
    let infinity = at("INF_DEPTH * clip_c.w");
    let gain = at("out.gain = view_direction_gain(");
    assert!(start < infinity && infinity < gain);
}

/// The instance and the uniform block place the term, its bounds and the
/// box's flag where the pipeline and the WGSL read them.
#[test]
fn the_gains_inputs_sit_where_the_shader_reads_them() {
    use std::mem::{offset_of, size_of};
    assert_eq!(offset_of!(PatchInstance, view_direction_term), 64);
    assert_eq!(offset_of!(PatchInstance, view_direction_bounds), 80);
    assert_eq!(size_of::<PatchInstance>(), 88);
    // The WGSL block: a u32 after `camera_pos` and `pixels_per_point`, and the
    // whole rounded up to the matrix's alignment.
    assert_eq!(
        offset_of!(PatchUniforms, view_direction),
        offset_of!(PatchUniforms, camera_pos) + 16
    );
    assert_eq!(size_of::<PatchUniforms>(), 128);
}

/// From the reference's direction, at any distance, and from the patch centre
/// itself, whose direction is the normal, the gain is 1.
#[test]
fn the_gain_is_one_from_the_references_direction() {
    for offset in [[0.0, 0.0, 2.0], [0.0, 0.0, 700.0], [0.0; 3]] {
        assert_eq!(gain_from(BOUNDS, offset), 1.0, "{offset:?}");
    }
}

/// Inside the views' range the gain is `2` to the term's change from the
/// reference.
#[test]
fn the_gain_follows_the_term_inside_the_views_range() {
    assert_near(
        gain_from(BOUNDS, [3.0, 0.0, 4.0]),
        2f32.powf(0.1),
        "(0.6, 0, 0.8)",
    );
    assert_near(
        gain_from(BOUNDS, [0.0, 4.0, 3.0]),
        2f32.powf(-0.6),
        "(0, 0.8, 0.6)",
    );
    // 0.5 along u alone, 0.5 stops darker than the reference.
    assert_near(
        gain_from(BOUNDS, [9.0, 0.0, 0.0]),
        2f32.powf(-0.5),
        "along u",
    );
}

/// Past the views' range on either side, and behind the patch, the term is
/// held at the range's end.
#[test]
fn the_gain_is_held_at_the_ends_of_the_views_range() {
    // Along the coefficients themselves the term is their length, 1.146.
    assert_near(
        gain_from(BOUNDS, [0.5, -0.25, 1.0]),
        2f32.powf(0.1),
        "brightest",
    );
    // Along +v it is -0.25.
    assert_near(
        gain_from(BOUNDS, [0.0, 5.0, 0.0]),
        2f32.powf(-0.6),
        "along v",
    );
    // Behind the patch it is -1.
    assert_near(
        gain_from(BOUNDS, [0.0, 0.0, -5.0]),
        2f32.powf(-0.6),
        "behind",
    );
    // A view from behind widens the range, and the same formula holds there.
    assert_near(
        gain_from([-1.0, 1.1], [0.0, 0.0, -5.0]),
        0.25,
        "seen from behind",
    );
}

/// The direction is taken along the patch's own axes, whatever their
/// half-extents and however the node's transform turns and scales them.
#[test]
fn the_gain_reads_the_direction_in_the_patchs_frame() {
    // u along +y, v along +z, so the normal is +x: the direction (0.6, 0, 0.8)
    // of the patch's frame is (0.8, 0.6, 0) in the world.
    let centre = V3::new(-4.0, 0.0, 9.0);
    let (u, v) = (V3::y() * 30.0, V3::z() * 0.001);
    let eye = centre + V3::new(0.8, 0.6, 0.0) * 12.0;
    assert_near(
        gain(TERM, BOUNDS, centre, u, v, eye),
        2f32.powf(0.1),
        "turned",
    );
}

/// The all-zero term an instance holds where there is nothing to apply gives
/// exactly 1 from every direction, even with a frame that has no normal.
#[test]
fn a_patch_with_no_term_keeps_a_gain_of_one() {
    for (u, v) in [(V3::x(), V3::y()), (V3::x(), V3::zeros())] {
        for eye in [V3::new(1.0, 2.0, 3.0), V3::new(0.0, 0.0, -1.0), V3::zeros()] {
            assert_eq!(gain([0.0; 4], [0.0; 2], V3::zeros(), u, v, eye), 1.0);
        }
    }
}

/// A gain of 1 leaves a texel's bits, and one that takes a channel past white
/// leaves it white and the others multiplied.
#[test]
fn a_texel_is_multiplied_and_stops_at_white() {
    let texel = [0.75, 0.1, 1.0];
    assert_eq!(lit_texel(texel, 1.0), texel);
    assert_eq!(lit_texel(texel, 2.0), [1.0, 0.2, 1.0]);
    assert_eq!(lit_texel(texel, 0.5), [0.375, 0.05, 0.5]);
}
