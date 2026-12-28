// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The surfel fragment's read of a patch bitmap, mirrored on the CPU.
//!
//! The noop device runs no shader, so `patch_texel` in `patch.wgsl` is
//! pinned line by line and mirrored here in `f32`, the precision the shader
//! computes in, and the mirror is checked on small tiles with holes.

const SHADER: &str = include_str!("../../../shaders/patch.wgsl");

/// `PATCH_COVERAGE_TO_DRAW` in `patch.wgsl`.
const COVERAGE_TO_DRAW: f32 = 0.5;

/// A tile of `side` by `side` texels, row major, each `[r, g, b, a]` as the
/// shader's `textureLoad` returns it: colour in linear light, alpha as stored.
struct Tile {
    side: usize,
    texels: Vec<[f32; 4]>,
}

impl Tile {
    fn filled(side: usize, texel: [f32; 4]) -> Self {
        Self {
            side,
            texels: vec![texel; side * side],
        }
    }

    fn set(&mut self, col: usize, row: usize, texel: [f32; 4]) {
        self.texels[row * self.side + col] = texel;
    }
}

/// What `patch_texel` returns: `rgb` and `alpha` divided by `coverage`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PatchTexel {
    rgb: [f32; 3],
    alpha: f32,
    coverage: f32,
}

/// `patch_texel` in `patch.wgsl`, over one cell's tile.
fn patch_texel(tile: &Tile, uv: [f32; 2]) -> PatchTexel {
    let side = tile.side as i32;
    let p = uv.map(|c| c * side as f32 - 0.5);
    let first = p.map(|c| c.floor() as i32);
    let f = [p[0] - p[0].floor(), p[1] - p[1].floor()];
    let mut sum = [0.0f32; 4];
    let mut coverage = 0.0f32;
    for k in 0..4 {
        let tap = [k & 1, k >> 1];
        let at = [
            (first[0] + tap[0]).clamp(0, side - 1),
            (first[1] + tap[1]).clamp(0, side - 1),
        ];
        let value = tile.texels[(at[1] * side + at[0]) as usize];
        let wx = if tap[0] == 1 { f[0] } else { 1.0 - f[0] };
        let wy = if tap[1] == 1 { f[1] } else { 1.0 - f[1] };
        let weight = if value[3] > 0.0 { wx * wy } else { 0.0 };
        for c in 0..4 {
            sum[c] += value[c] * weight;
        }
        coverage += weight;
    }
    if coverage <= 0.0 {
        return PatchTexel {
            rgb: [0.0; 3],
            alpha: 0.0,
            coverage: 0.0,
        };
    }
    PatchTexel {
        rgb: [sum[0] / coverage, sum[1] / coverage, sum[2] / coverage],
        alpha: sum[3] / coverage,
        coverage,
    }
}

/// Whether `fs_main` draws a fragment off the outline band that reads `texel`,
/// at edge cutoff `cutoff`.
fn drawn(texel: PatchTexel, cutoff: f32) -> bool {
    texel.coverage >= COVERAGE_TO_DRAW && texel.alpha >= cutoff
}

/// A plain bilinear sample of `tile` at `uv`, clamped to the tile: what a
/// linear sampler gives inside one cell.
fn bilinear(tile: &Tile, uv: [f32; 2]) -> [f32; 4] {
    let side = tile.side as i32;
    let p = uv.map(|c| c * side as f32 - 0.5);
    let first = p.map(|c| c.floor() as i32);
    let f = [p[0] - p[0].floor(), p[1] - p[1].floor()];
    let mut out = [0.0f32; 4];
    for (dx, dy, w) in [
        (0, 0, (1.0 - f[0]) * (1.0 - f[1])),
        (1, 0, f[0] * (1.0 - f[1])),
        (0, 1, (1.0 - f[0]) * f[1]),
        (1, 1, f[0] * f[1]),
    ] {
        let x = (first[0] + dx).clamp(0, side - 1);
        let y = (first[1] + dy).clamp(0, side - 1);
        let value = tile.texels[(y * side + x) as usize];
        for c in 0..4 {
            out[c] += value[c] * w;
        }
    }
    out
}

/// Every fragment position on a fine grid across the tile.
fn fragments(steps: usize) -> impl Iterator<Item = [f32; 2]> {
    (0..steps).flat_map(move |j| {
        (0..steps).map(move |i| {
            [
                (i as f32 + 0.5) / steps as f32,
                (j as f32 + 0.5) / steps as f32,
            ]
        })
    })
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

/// The shader's lines are the ones mirrored here, and the fragment stage
/// discards by them.
#[test]
fn the_patch_shader_declares_the_read_this_module_mirrors() {
    for line in [
        "const PATCH_COVERAGE_TO_DRAW: f32 = 0.5;",
        "let side = i32(textureDimensions(patch_texture).x / uniforms.atlas_cols);",
        "let p = uv * f32(side) - 0.5;",
        "let first = vec2<i32>(floor(p));",
        "let f = p - floor(p);",
        "let origin = vec2<i32>(cell) * side;",
        "for (var k = 0; k < 4; k++) {",
        "let tap = vec2<i32>(k & 1, k >> 1u);",
        "let at = clamp(first + tap, vec2<i32>(0), vec2<i32>(side - 1));",
        "let value = textureLoad(patch_texture, origin + at, page, 0);",
        "let wx = select(1.0 - f.x, f.x, tap.x == 1);",
        "let wy = select(1.0 - f.y, f.y, tap.y == 1);",
        "let weight = select(0.0, wx * wy, value.a > 0.0);",
        "sum += value * weight;",
        "coverage += weight;",
        "if coverage <= 0.0 {",
        "return PatchTexel(vec3<f32>(0.0), 0.0, 0.0);",
        "let mean = sum / coverage;",
        "return PatchTexel(mean.rgb, mean.a, coverage);",
        "let texel = patch_texel(page, vec2<u32>(col, row), in.uv);",
        "let drawn = texel.coverage >= PATCH_COVERAGE_TO_DRAW && texel.alpha >= uniforms.alpha_cutoff;",
        "if !outline && (!drawn || in.back_facing != 0u || in.marched != 0u) {",
        "var rgb = mix(lit_texel(texel.rgb, in.gain), recon.tint_color.rgb, recon.tint_color.a);",
    ] {
        assert!(
            SHADER.lines().any(|l| l.trim() == line),
            "patch.wgsl does not declare `{line}`"
        );
    }
    // The sampler is gone: nothing in the shader filters the atlas.
    assert!(
        !SHADER.contains("textureSample"),
        "patch.wgsl samples the atlas"
    );
}

/// A hole in an even grey tile does not darken the texels around it: every
/// fragment drawn is the tile's grey, whether the hole's colour bytes are
/// black, as this repository writes them, or a bright red another writer
/// could leave there. Without the coverage division, a plain bilinear sample
/// next to the black hole is darker than the grey.
#[test]
fn a_hole_does_not_darken_its_neighbours() {
    let grey = [0.4, 0.4, 0.4, 1.0];
    for hole_bytes in [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]] {
        let mut tile = Tile::filled(8, grey);
        for (col, row) in [(3, 3), (4, 3), (3, 4), (4, 4)] {
            tile.set(col, row, hole_bytes);
        }
        let mut over_hole = 0;
        let mut hidden = 0;
        for uv in fragments(64) {
            let texel = patch_texel(&tile, uv);
            let in_hole = uv.map(|c| (3.0..5.0).contains(&(c * 8.0))) == [true, true];
            over_hole += usize::from(in_hole);
            if drawn(texel, 0.0) {
                for (drawn_level, grey_level) in texel.rgb.iter().zip(grey) {
                    assert!(
                        close(*drawn_level, grey_level),
                        "{texel:?} at {uv:?} with hole bytes {hole_bytes:?}"
                    );
                }
                assert!(close(texel.alpha, 1.0), "{texel:?} at {uv:?}");
            } else {
                assert!(in_hole, "{texel:?} at {uv:?} is not over the hole");
                hidden += 1;
            }
        }
        // Every fragment not drawn is over the hole, and the hole is not drawn
        // but at its four corners, which the bilinear coverage rounds: about a
        // tenth of its area there, where three of the four taps carry colour.
        assert_eq!(over_hole, 64 * 64 / 16);
        assert!(
            hidden * 100 >= over_hole * 85 && hidden < over_hole,
            "{hidden} of {over_hole} fragments over the hole are not drawn"
        );
    }
    // The plain bilinear blend beside the black hole is darker than the grey.
    let mut tile = Tile::filled(8, grey);
    tile.set(3, 3, [0.0; 4]);
    let beside = bilinear(&tile, [3.25 / 8.0, 3.5 / 8.0]);
    assert!(beside[0] < 0.39, "{beside:?}");
}

/// Along a straight hole edge, the fragments not drawn are exactly those over
/// the hole's texels: the coverage passes one half at the boundary between
/// texels.
#[test]
fn a_hole_edge_follows_the_texel_boundary() {
    let side = 6;
    let mut tile = Tile::filled(side, [0.2, 0.5, 0.7, 0.8]);
    for row in 0..side {
        for col in 0..2 {
            tile.set(col, row, [0.0; 4]);
        }
    }
    for uv in fragments(120) {
        let over_hole = uv[0] * (side as f32) < 2.0;
        let texel = patch_texel(&tile, uv);
        assert_eq!(!drawn(texel, 0.0), over_hole, "{texel:?} at {uv:?}");
    }
}

/// A tile whose every texel carries colour is read as a linear sampler reads
/// it, so a bitmap without holes draws as it did, and its alpha is what the
/// edge cutoff compares as before.
#[test]
fn a_tile_without_holes_reads_as_plain_bilinear() {
    let side = 5;
    let tile = Tile {
        side,
        texels: (0..side * side)
            .map(|k| {
                let t = k as f32 / (side * side) as f32;
                [t, 1.0 - t, (t * 7.0).fract(), 0.1 + 0.9 * (t * 3.0).fract()]
            })
            .collect(),
    };
    for uv in fragments(40) {
        let texel = patch_texel(&tile, uv);
        let plain = bilinear(&tile, uv);
        assert!(close(texel.coverage, 1.0), "{texel:?} at {uv:?}");
        for c in 0..3 {
            assert!(close(texel.rgb[c], plain[c]), "{texel:?} against {plain:?}");
        }
        assert!(close(texel.alpha, plain[3]), "{texel:?} against {plain:?}");
    }
}

/// The edge cutoff keeps its meaning for the texels that carry colour: their
/// alpha, not lowered by a hole beside them, is what it compares. A texel with
/// alpha 0 is not drawn at a cutoff of 0, where every other texel is.
#[test]
fn the_edge_cutoff_reads_the_alpha_of_the_texels_that_carry_colour() {
    let mut tile = Tile::filled(4, [0.3, 0.3, 0.3, 0.4]);
    tile.set(0, 0, [0.0; 4]);
    // Beside the hole, a quarter of the weight is on it.
    let uv = [1.0 / 4.0, 1.0 / 4.0];
    let texel = patch_texel(&tile, uv);
    assert!(close(texel.coverage, 0.75), "{texel:?}");
    assert!(close(texel.alpha, 0.4), "{texel:?}");
    assert!(drawn(texel, 0.0) && drawn(texel, 0.4));
    assert!(!drawn(texel, 0.41));
    // Over the hole's own texel centre, at the cutoff of 0.
    let over = patch_texel(&tile, [0.5 / 4.0, 0.5 / 4.0]);
    assert_eq!(over.coverage, 0.0);
    assert!(!drawn(over, 0.0), "{over:?}");
}

/// A tile with no texel that carries colour draws nothing, and its colour
/// bytes are not read into a fragment.
#[test]
fn a_tile_with_no_colour_draws_nothing() {
    let tile = Tile::filled(3, [0.9, 0.1, 0.5, 0.0]);
    for uv in fragments(30) {
        let texel = patch_texel(&tile, uv);
        assert_eq!(texel.coverage, 0.0);
        assert_eq!(texel.rgb, [0.0; 3]);
        assert!(!drawn(texel, 0.0));
    }
}

/// A noop device with or without the early depth test feature, which the noop
/// adapter offers along with every other.
fn device(features: wgpu::Features) -> wgpu::Device {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions::enabled(),
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .expect("noop adapter");
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        ..Default::default()
    }))
    .expect("noop device")
    .0
}

/// The march's fragment stage declares the early depth test exactly where the
/// device has the feature, and the shader validates either way: with the
/// declaration on a device that has it (Vulkan), and without it on one that
/// does not (DirectX 12, Metal), where the declaration would be refused.
#[test]
fn the_march_declares_its_early_depth_test_only_where_the_device_has_it() {
    let declared = super::surface_shader_source(true);
    let plain = super::surface_shader_source(false);
    assert_early_depth_test_declared_on_fs_surface(&declared, &plain);

    for features in [
        wgpu::Features::SHADER_EARLY_DEPTH_TEST,
        wgpu::Features::empty(),
    ] {
        let device = device(features);
        let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
        super::create(&device);
        let error = pollster::block_on(errors.pop());
        assert!(error.is_none(), "{features:?}: {error:?}");
    }
    // Without the feature, the declared source is refused: the check above
    // would catch a source that declared it regardless.
    let device = device(wgpu::Features::empty());
    let errors = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let _refused = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("declared without the feature"),
        source: wgpu::ShaderSource::Wgsl(declared.into()),
    });
    assert!(pollster::block_on(errors.pop()).is_some());
}

/// `declared` is `plain` with `@early_depth_test(less_equal)` added once, as
/// an attribute of `fs_surface` beside its `@fragment`, in either order and
/// with any white space between them.
fn assert_early_depth_test_declared_on_fs_surface(declared: &str, plain: &str) {
    let attribute = "@early_depth_test(less_equal)";
    assert_eq!(declared.matches("@early_depth_test").count(), 1);
    let words: Vec<&str> = declared.split_whitespace().collect();
    let at = words
        .iter()
        .position(|w| w.starts_with("fs_surface("))
        .expect("the shader has fs_surface");
    assert_eq!(words[at - 1], "fn");
    let mut attributes = [words[at - 3], words[at - 2]];
    attributes.sort();
    assert_eq!(
        attributes,
        ["@early_depth_test(less_equal)", "@fragment"],
        "fs_surface does not declare {attribute}"
    );
    let without: Vec<&str> = words.into_iter().filter(|w| *w != attribute).collect();
    assert_eq!(without, plain.split_whitespace().collect::<Vec<_>>());
}

/// The declaration lands on `fs_surface` whichever line endings `patch.wgsl`
/// was checked out with: a Windows checkout with `core.autocrlf` gives it
/// CRLF, and the shader the viewer builds must still declare the test there.
#[test]
fn the_early_depth_test_is_declared_under_either_line_ending() {
    let lf = super::SHADER.replace("\r\n", "\n");
    let crlf = lf.replace('\n', "\r\n");
    for plain in [lf, crlf] {
        let declared = super::declare_early_depth_test(&plain);
        assert_early_depth_test_declared_on_fs_surface(&declared, &plain);
    }
}
