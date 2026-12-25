// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Helper: create a simple identity warp map (each pixel maps to itself).
fn identity_warp_map(width: u32, height: u32) -> WarpMap {
    let mut data = vec![0.0f32; 2 * (width as usize) * (height as usize)];
    for row in 0..height {
        for col in 0..width {
            let idx = (row as usize * width as usize + col as usize) * 2;
            data[idx] = col as f32 + 0.5;
            data[idx + 1] = row as f32 + 0.5;
        }
    }
    WarpMap::new(width, height, data).unwrap()
}

/// Helper: create a warp map that applies a translation (dx, dy).
fn translation_warp_map(width: u32, height: u32, dx: f32, dy: f32) -> WarpMap {
    let mut data = vec![0.0f32; 2 * (width as usize) * (height as usize)];
    for row in 0..height {
        for col in 0..width {
            let idx = (row as usize * width as usize + col as usize) * 2;
            data[idx] = col as f32 + 0.5 + dx;
            data[idx + 1] = row as f32 + 0.5 + dy;
        }
    }
    WarpMap::new(width, height, data).unwrap()
}

// -----------------------------------------------------------------------
// sample_bilinear_u8 tests
// -----------------------------------------------------------------------

#[test]
fn test_sample_bilinear_at_pixel_center() {
    let data = vec![100, 200, 50, 150];
    let img = ImageU8::new(2, 2, 1, data).unwrap();

    // Pixel center of (0,0) is at (0.5, 0.5).
    let val = sample_bilinear_u8(&img, 0.5, 0.5, 0);
    assert!((val - 100.0).abs() < 1e-3, "got {}", val);

    // Pixel center of (1,0) is at (1.5, 0.5).
    let val = sample_bilinear_u8(&img, 1.5, 0.5, 0);
    assert!((val - 200.0).abs() < 1e-3, "got {}", val);

    // Pixel center of (1,1) is at (1.5, 1.5).
    let val = sample_bilinear_u8(&img, 1.5, 1.5, 0);
    assert!((val - 150.0).abs() < 1e-3, "got {}", val);
}

#[test]
fn test_sample_bilinear_interpolated() {
    let data = vec![0, 100, 0, 100];
    let img = ImageU8::new(2, 2, 1, data).unwrap();

    // Midpoint between pixel (0,0) and (1,0): x=1.0, y=0.5
    let val = sample_bilinear_u8(&img, 1.0, 0.5, 0);
    assert!((val - 50.0).abs() < 1e-3, "got {}", val);
}

#[test]
fn test_sample_bilinear_four_pixel_average() {
    let data = vec![0, 100, 200, 60];
    let img = ImageU8::new(2, 2, 1, data).unwrap();

    // Center of four pixels: (1.0, 1.0) -> average = (0+100+200+60)/4 = 90
    let val = sample_bilinear_u8(&img, 1.0, 1.0, 0);
    assert!((val - 90.0).abs() < 1e-3, "got {}", val);
}

#[test]
fn sample_bilinear_u8_all_matches_per_channel() {
    // The channel-batched gather must be bit-identical to per-channel
    // `sample_bilinear_u8` + round/clamp across every channel count and a range
    // of in-, edge-, and out-of-bounds coordinates (clamping paths included).
    for channels in [1u32, 3, 4] {
        let w = 5u32;
        let h = 4u32;
        let n = (w * h * channels) as usize;
        // Deterministic pseudo-random-ish byte pattern.
        let data: Vec<u8> = (0..n).map(|i| ((i * 37 + 11) % 256) as u8).collect();
        let img = ImageU8::new(w, h, channels, data).unwrap();

        for &y in &[-1.3f32, 0.0, 0.5, 1.7, 2.5, 3.9, 5.2] {
            for &x in &[-0.7f32, 0.0, 0.5, 1.25, 2.5, 4.5, 6.1] {
                let mut got = vec![0u8; channels as usize];
                sample_bilinear_u8_all(&img, x, y, &mut got);
                for ch in 0..channels {
                    let val = sample_bilinear_u8(&img, x, y, ch);
                    let want = (val + 0.5).clamp(0.0, 255.0) as u8;
                    assert_eq!(
                        got[ch as usize], want,
                        "channels={channels} x={x} y={y} ch={ch}"
                    );
                }
            }
        }
    }
}

#[test]
fn sample_bilinear_with_grad_u8_all_matches_per_channel() {
    // The channel-batched value+gradient gather must be bit-identical to
    // per-channel `sample_bilinear_with_grad_u8` for value AND both gradients,
    // across channel counts and in-/edge-/out-of-bounds coordinates.
    for channels in [1u32, 3, 4] {
        let w = 5u32;
        let h = 4u32;
        let n = (w * h * channels) as usize;
        let data: Vec<u8> = (0..n).map(|i| ((i * 37 + 11) % 256) as u8).collect();
        let img = ImageU8::new(w, h, channels, data).unwrap();

        for &y in &[-1.3f32, 0.0, 0.5, 1.7, 2.5, 3.9, 5.2] {
            for &x in &[-0.7f32, 0.0, 0.5, 1.25, 2.5, 4.5, 6.1] {
                let c = channels as usize;
                let mut val = vec![0f32; c];
                let mut gx = vec![0f32; c];
                let mut gy = vec![0f32; c];
                sample_bilinear_with_grad_u8_all(
                    &HeldLevel::whole(&img),
                    x,
                    y,
                    &mut val,
                    &mut gx,
                    &mut gy,
                );
                for ch in 0..channels {
                    let (wv, wgx, wgy) = sample_bilinear_with_grad_u8(&img, x, y, ch);
                    let k = ch as usize;
                    assert_eq!(
                        val[k].to_bits(),
                        wv.to_bits(),
                        "value channels={channels} x={x} y={y} ch={ch}"
                    );
                    assert_eq!(
                        gx[k].to_bits(),
                        wgx.to_bits(),
                        "grad_x channels={channels} x={x} y={y} ch={ch}"
                    );
                    assert_eq!(
                        gy[k].to_bits(),
                        wgy.to_bits(),
                        "grad_y channels={channels} x={x} y={y} ch={ch}"
                    );
                }
            }
        }
    }
}

// -----------------------------------------------------------------------
// remap_bilinear tests
// -----------------------------------------------------------------------

#[test]
fn test_remap_bilinear_identity_preserves_image() {
    // 4x4 single-channel image with gradient values.
    let data: Vec<u8> = (0..16).map(|i| (i * 16) as u8).collect();
    let src = ImageU8::new(4, 4, 1, data.clone()).unwrap();
    let map = identity_warp_map(4, 4);

    let result = remap_bilinear(&src, &map);

    assert_eq!(result.width(), 4);
    assert_eq!(result.height(), 4);
    for (i, (got, want)) in result.data().iter().zip(data.iter()).enumerate() {
        assert_eq!(got, want, "pixel {i} differs: {got} vs {want}");
    }
}

#[test]
fn test_remap_bilinear_identity_rgb() {
    // 3x3 RGB image.
    let mut data = Vec::new();
    for i in 0..9 {
        data.push((i * 10) as u8); // R
        data.push((i * 20) as u8); // G
        data.push((i * 30) as u8); // B
    }
    let src = ImageU8::new(3, 3, 3, data.clone()).unwrap();
    let map = identity_warp_map(3, 3);

    let result = remap_bilinear(&src, &map);

    assert_eq!(result.width(), 3);
    assert_eq!(result.height(), 3);
    assert_eq!(result.channels(), 3);
    for (i, (got, want)) in result.data().iter().zip(data.iter()).enumerate() {
        assert_eq!(got, want, "byte {i} differs: {got} vs {want}");
    }
}

#[test]
fn test_remap_bilinear_with_translation() {
    // 4x4 single-channel image: value = col * 50.
    #[rustfmt::skip]
        let data = vec![
            0, 50, 100, 150,
            0, 50, 100, 150,
            0, 50, 100, 150,
            0, 50, 100, 150,
        ];
    let src = ImageU8::new(4, 4, 1, data).unwrap();

    // Shift by +1 pixel in x: each output pixel samples from (col+1.5)
    // in source, i.e. one pixel to the right.
    let map = translation_warp_map(4, 4, 1.0, 0.0);
    let result = remap_bilinear(&src, &map);

    // Output col 0 should get source col 1 value (50).
    assert_eq!(result.get_pixel(0, 0, 0).unwrap(), 50);
    // Output col 1 should get source col 2 value (100).
    assert_eq!(result.get_pixel(1, 0, 0).unwrap(), 100);
    // Output col 2 should get source col 3 value (150).
    assert_eq!(result.get_pixel(2, 0, 0).unwrap(), 150);
    // Output col 3 is clamped to source col 3 (150).
    assert_eq!(result.get_pixel(3, 0, 0).unwrap(), 150);
}

#[test]
fn test_remap_bilinear_nan_gives_black() {
    let src = ImageU8::new(2, 2, 1, vec![100, 100, 100, 100]).unwrap();

    // Warp map with NaN entries.
    let data = vec![f32::NAN, f32::NAN, 1.5, 0.5, 0.5, 1.5, f32::NAN, f32::NAN];
    let map = WarpMap::new(2, 2, data).unwrap();

    let result = remap_bilinear(&src, &map);

    // NaN pixels should be black (0).
    assert_eq!(result.get_pixel(0, 0, 0).unwrap(), 0);
    assert_eq!(result.get_pixel(1, 1, 0).unwrap(), 0);
    // Valid pixels should be 100.
    assert_eq!(result.get_pixel(1, 0, 0).unwrap(), 100);
    assert_eq!(result.get_pixel(0, 1, 0).unwrap(), 100);
}

#[test]
fn test_remap_bilinear_multichannel_rgb() {
    // 2x2 RGB image.
    #[rustfmt::skip]
        let data = vec![
            255, 0, 0,      0, 255, 0,
            0, 0, 255,    128, 128, 128,
        ];
    let src = ImageU8::new(2, 2, 3, data.clone()).unwrap();
    let map = identity_warp_map(2, 2);

    let result = remap_bilinear(&src, &map);

    for (i, (got, want)) in result.data().iter().zip(data.iter()).enumerate() {
        assert_eq!(got, want, "byte {i} differs");
    }
}

// -----------------------------------------------------------------------
// remap_aniso tests
// -----------------------------------------------------------------------

#[test]
fn test_remap_aniso_isotropic_matches_bilinear() {
    // With an identity warp map and SVD indicating no compression
    // (sigma_major=1, sigma_minor=1), remap_aniso should produce the
    // same result as remap_bilinear.
    let data: Vec<u8> = (0..16).map(|i| (i * 16) as u8).collect();
    let src = ImageU8::new(4, 4, 1, data).unwrap();
    let mut map = identity_warp_map(4, 4);
    map.compute_svd();

    let bilinear_result = remap_bilinear(&src, &map);
    let aniso_result = remap_aniso(&src, &map, 16, Gamma::SRGB).unwrap();

    assert_eq!(bilinear_result.width(), aniso_result.width());
    assert_eq!(bilinear_result.height(), aniso_result.height());
    for i in 0..bilinear_result.data().len() {
        let diff = (bilinear_result.data()[i] as i32 - aniso_result.data()[i] as i32).abs();
        assert!(
            diff <= 1,
            "pixel {} differs too much: {} vs {} (diff {})",
            i,
            bilinear_result.data()[i],
            aniso_result.data()[i],
            diff
        );
    }
}

#[test]
fn every_remap_that_reads_the_svd_refuses_a_map_without_it() {
    let src = ImageU8::from_channels(4, 4, 1).unwrap();
    let pyr = ImageU8Pyramid::build(&src, 2, Gamma::SRGB).unwrap();
    let map = identity_warp_map(4, 4);
    let mut out = ImageF32WithGrad::empty();
    assert_eq!(
        remap_aniso(&src, &map, 16, Gamma::SRGB).err(),
        Some(RemapError::NoSvd)
    );
    assert_eq!(
        remap_aniso_with_pyramid(&pyr, &map, 16).err(),
        Some(RemapError::NoSvd)
    );
    assert_eq!(
        remap_aniso_with_grad(&pyr, &map, 16).err(),
        Some(RemapError::NoSvd)
    );
    assert_eq!(
        remap_aniso_with_grad_into(&pyr, &map, 16, &mut out),
        Err(RemapError::NoSvd)
    );
    assert_eq!(
        remap_bilinear_mip(&pyr, &map).err(),
        Some(RemapError::NoSvd)
    );
    assert_eq!(
        remap_bilinear_mip_with_grad(&pyr, &map).err(),
        Some(RemapError::NoSvd)
    );
    assert_eq!(
        remap_bilinear_mip_with_grad_into(&pyr, &map, &mut out),
        Err(RemapError::NoSvd)
    );
}

#[test]
fn an_anisotropy_cap_of_zero_is_refused() {
    // A compressive map, whose pixels would take more than one sample along
    // the major axis, so a cap of 0 has samples to cap.
    let src = ImageU8::from_channels(32, 32, 1).unwrap();
    let pyr = ImageU8Pyramid::build(&src, 3, Gamma::SRGB).unwrap();
    let mut map = scaled_warp_map(8, 8, 4.0, 1.0);
    map.compute_svd();
    let mut out = ImageF32WithGrad::empty();
    let zero = Some(RemapError::ZeroMaxAnisotropy);
    assert_eq!(remap_aniso(&src, &map, 0, Gamma::SRGB).err(), zero);
    assert_eq!(remap_aniso_with_pyramid(&pyr, &map, 0).err(), zero);
    assert_eq!(remap_aniso_with_grad(&pyr, &map, 0).err(), zero);
    assert_eq!(
        remap_aniso_with_grad_into(&pyr, &map, 0, &mut out).err(),
        zero
    );
    // A cap of 1 is the smallest allowed.
    assert!(remap_aniso_with_pyramid(&pyr, &map, 1).is_ok());
}

// -----------------------------------------------------------------------
// Value+gradient sampler tests (Phase 3B analytic Jacobian)
// -----------------------------------------------------------------------

/// Build a 32x32 single-channel test image with a smoothly varying sinusoidal
/// intensity. Use a low spatial frequency so a small h central difference is a
/// good approximation to the analytic bilinear gradient inside one cell.
fn smooth_test_image() -> ImageU8 {
    let w: u32 = 32;
    let h: u32 = 32;
    let mut data = Vec::with_capacity((w * h) as usize);
    for row in 0..h {
        for col in 0..w {
            let x = col as f64 / w as f64;
            let y = row as f64 / h as f64;
            let v = 128.0
                + 60.0 * (2.0 * std::f64::consts::PI * x).sin()
                + 40.0 * (2.0 * std::f64::consts::PI * y).cos();
            data.push(v.clamp(0.0, 255.0).round() as u8);
        }
    }
    ImageU8::new(w, h, 1, data).unwrap()
}

#[test]
fn sample_bilinear_with_grad_matches_value_only() {
    let img = smooth_test_image();
    // Pick a handful of interior sample points (avoid integer pixel centers
    // where the cell-boundary changes hit identically in both paths).
    let samples = [
        (10.3, 12.7),
        (5.0, 7.0),
        (15.5, 4.25),
        (20.9, 20.1),
        (1.5, 1.5),
    ];
    for &(x, y) in &samples {
        let v_only = sample_bilinear_u8(&img, x, y, 0);
        let (v_grad, _, _) = sample_bilinear_with_grad_u8(&img, x, y, 0);
        assert!(
            (v_only - v_grad).abs() < 1e-5,
            "value mismatch at ({x}, {y}): value-only={v_only}, value+grad={v_grad}"
        );
    }
}

#[test]
fn sample_bilinear_with_grad_matches_finite_difference() {
    let img = smooth_test_image();
    // Interior sample points well away from cell boundaries. Bilinear's
    // analytic gradient is piecewise-constant within one cell (pixel-center
    // grid; cells are split at integer + 0.5 coordinates). A central
    // difference must stay inside one cell to recover the analytic value
    // exactly — so pick coordinates well clear of `.5` fractional parts.
    let samples: &[(f32, f32)] = &[
        (10.3, 12.7),
        (5.4, 7.2),
        (15.2, 4.1),
        (20.9, 20.1),
        (8.6, 18.4),
    ];
    let h = 1e-3_f32;
    for &(x, y) in samples {
        let (_, gx_analytic, gy_analytic) = sample_bilinear_with_grad_u8(&img, x, y, 0);
        let vxp = sample_bilinear_u8(&img, x + h, y, 0);
        let vxm = sample_bilinear_u8(&img, x - h, y, 0);
        let vyp = sample_bilinear_u8(&img, x, y + h, 0);
        let vym = sample_bilinear_u8(&img, x, y - h, 0);
        let gx_fd = (vxp - vxm) / (2.0 * h);
        let gy_fd = (vyp - vym) / (2.0 * h);
        // Bilinear is piecewise-bilinear in (x, y); within a cell the gradient
        // is constant, so FD recovers the analytic value to within the f32
        // numerical noise of the `(v(x+h) - v(x-h)) / (2h)` evaluation on
        // u8-valued taps. 0.05 grayscale units / pixel is well below the
        // textured-image gradient magnitudes (~tens of units/pixel here).
        let tol = 0.05_f32;
        assert!(
            (gx_analytic - gx_fd).abs() < tol,
            "dI/dx mismatch at ({x}, {y}): analytic={gx_analytic}, fd={gx_fd}"
        );
        assert!(
            (gy_analytic - gy_fd).abs() < tol,
            "dI/dy mismatch at ({x}, {y}): analytic={gy_analytic}, fd={gy_fd}"
        );
    }
}

#[test]
fn remap_bilinear_with_grad_value_matches_remap_bilinear() {
    // remap_bilinear quantizes to u8 with round; remap_bilinear_with_grad
    // returns the raw f32. The two should agree to within rounding.
    let img = smooth_test_image();
    let map = translation_warp_map(20, 20, 0.37, 0.21);
    let v_only = remap_bilinear(&img, &map);
    let vg = remap_bilinear_with_grad(&img, &map);
    for row in 0..20u32 {
        for col in 0..20u32 {
            let want = v_only.get_pixel(col, row, 0).unwrap() as f32;
            let (got, _, _) = vg.get_pixel_with_grad(col, row, 0).unwrap();
            assert!(
                (want - got.round()).abs() < 1.0,
                "value mismatch at ({col}, {row}): u8={want}, f32={got}"
            );
        }
    }
}

#[test]
fn remap_aniso_with_grad_value_matches_remap_aniso_with_pyramid() {
    // Same identity warp + isotropic SVD as in
    // test_remap_aniso_isotropic_matches_bilinear: the value path should
    // agree, and the gradient path should be non-zero on the smooth image.
    let img = smooth_test_image();
    let pyr = ImageU8Pyramid::build(&img, 4, Gamma::SRGB).unwrap();
    let mut map = identity_warp_map(20, 20);
    map.compute_svd();
    let v_only = remap_aniso_with_pyramid(&pyr, &map, 16).unwrap();
    let vg = remap_aniso_with_grad(&pyr, &map, 16).unwrap();
    for row in 0..20u32 {
        for col in 0..20u32 {
            let want = v_only.get_pixel(col, row, 0).unwrap() as f32;
            let (got, _, _) = vg.get_pixel_with_grad(col, row, 0).unwrap();
            assert!(
                (want - got.round()).abs() < 1.0,
                "value mismatch at ({col}, {row}): u8={want}, f32={got}"
            );
        }
    }
}

#[test]
fn remap_aniso_with_grad_matches_finite_difference_within_lod_cell() {
    // Identity warp + isotropic SVD: sigma_major == sigma_minor == 1, which
    // triggers the non-compressive single-bilinear-sample path. So the aniso
    // gradient should match the bilinear gradient pixel-for-pixel.
    let img = smooth_test_image();
    let pyr = ImageU8Pyramid::build(&img, 4, Gamma::SRGB).unwrap();
    let mut map = identity_warp_map(20, 20);
    map.compute_svd();

    let vg_aniso = remap_aniso_with_grad(&pyr, &map, 16).unwrap();
    let vg_bi = remap_bilinear_with_grad(&img, &map);
    let (ax, ay) = (vg_aniso.grad_x(), vg_aniso.grad_y());
    let (bx, by) = (vg_bi.grad_x(), vg_bi.grad_y());
    for i in 0..(20 * 20) {
        let dx = (ax[i] - bx[i]).abs();
        let dy = (ay[i] - by[i]).abs();
        assert!(
            dx < 1e-4,
            "aniso vs bilinear dI/dx mismatch at idx {i}: aniso={}, bi={}",
            ax[i],
            bx[i]
        );
        assert!(
            dy < 1e-4,
            "aniso vs bilinear dI/dy mismatch at idx {i}: aniso={}, bi={}",
            ay[i],
            by[i]
        );
    }
}

/// Build a uniformly-compressive warp: each dest pixel `(col, row)` maps to
/// source `(scale_x * (col + 0.5), scale_y * (row + 0.5))`. The local Jacobian
/// is diagonal `[[scale_x, 0], [0, scale_y]]`, so the SVD gives
/// `sigma_major = max(scale_x, scale_y)`, `sigma_minor = min(...)`. With both
/// scales > 1 (compressive on both axes) the aniso path takes its full
/// `n`-footprint walk and active mip blend — the case the within-LOD-cell test
/// can't reach.
fn scaled_warp_map(width: u32, height: u32, scale_x: f32, scale_y: f32) -> WarpMap {
    let mut data = vec![0.0f32; 2 * (width as usize) * (height as usize)];
    for row in 0..height {
        for col in 0..width {
            let idx = (row as usize * width as usize + col as usize) * 2;
            data[idx] = scale_x * (col as f32 + 0.5);
            data[idx + 1] = scale_y * (row as f32 + 0.5);
        }
    }
    WarpMap::new(width, height, data).unwrap()
}

/// Build a 256×256 single-channel source image with a smoothly varying intensity
/// (low spatial frequency so an `h ≈ 0.5` FD is a good reference for the analytic
/// gradient at sub-pixel offsets), and the matching 5-level pyramid.
fn smooth_compressive_test_pyramid() -> ImageU8Pyramid {
    let w_src: u32 = 256;
    let mut data = Vec::with_capacity((w_src * w_src) as usize);
    for row in 0..w_src {
        for col in 0..w_src {
            let x = col as f64 / w_src as f64;
            let y = row as f64 / w_src as f64;
            let v = 128.0
                + 50.0 * (2.0 * std::f64::consts::PI * x).sin()
                + 40.0 * (2.0 * std::f64::consts::PI * y).cos();
            data.push(v.clamp(0.0, 255.0).round() as u8);
        }
    }
    ImageU8Pyramid::build(
        &ImageU8::new(w_src, w_src, 1, data).unwrap(),
        5,
        Gamma::SRGB,
    )
    .unwrap()
}

/// Drive [`remap_aniso_with_grad`] over a per-axis-scaled compressive warp and
/// compare against an FD of the value-only `remap_aniso_with_pyramid` at
/// sub-pixel source-coord offsets `±h`. Diagonal `J = diag(scale_x, scale_y)`,
/// so a dest-translation `(dx, dy)` is exactly a source-translation
/// `(scale_x·dx, scale_y·dy)` — pin `dx = h / scale_x` and `dy = h / scale_y`
/// per axis to get a uniform source-pixel step. Asserts `(min_smaj, min_smin)`
/// hold at the centre pixel so each caller picks a `(scale_x, scale_y)` that
/// genuinely engages the path being tested.
fn assert_compressive_aniso_gradient_matches_fd(
    scale_x: f32,
    scale_y: f32,
    min_smaj: f32,
    min_smin: f32,
    min_n: u32,
    why: &str,
) {
    let pyr = smooth_compressive_test_pyramid();

    // Dest grid that maps fully into the source: `dst_size * scale ≤ src_size`.
    let w_dst: u32 = 32;
    let mut map = scaled_warp_map(w_dst, w_dst, scale_x, scale_y);
    map.compute_svd();
    // Sanity: the warp is genuinely compressive in the way the caller intended.
    let (smaj, smin, _, _) = map.get_svd(w_dst / 2, w_dst / 2).unwrap();
    assert!(
        smaj >= min_smaj && smin >= min_smin,
        "fixture not compressive enough ({why}): \
         sigma_major={smaj}, sigma_minor={smin}, wanted ≥({min_smaj}, {min_smin})"
    );
    let ratio = smaj / smin.max(1.0);
    let n = (ratio.ceil() as u32).clamp(1, 16);
    assert!(
        n >= min_n,
        "fixture does not drive enough footprint samples ({why}): \
         n={n}, wanted ≥ {min_n} (sigma_major/sigma_minor={ratio})"
    );

    let vg_analytic = remap_aniso_with_grad(&pyr, &map, 16).unwrap();

    let h: f32 = 0.5; // source-pixel step; small enough vs. the smooth texture
    let h_dest_x = h / scale_x; // dest step that = h in source x
    let h_dest_y = h / scale_y;

    fn shifted_scaled_warp_map(w: u32, h: u32, sx: f32, sy: f32, dx: f32, dy: f32) -> WarpMap {
        let mut data = vec![0.0f32; 2 * (w as usize) * (h as usize)];
        for row in 0..h {
            for col in 0..w {
                let idx = (row as usize * w as usize + col as usize) * 2;
                data[idx] = sx * (col as f32 + 0.5 + dx);
                data[idx + 1] = sy * (row as f32 + 0.5 + dy);
            }
        }
        WarpMap::new(w, h, data).unwrap()
    }
    let mut map_xp = shifted_scaled_warp_map(w_dst, w_dst, scale_x, scale_y, h_dest_x, 0.0);
    let mut map_xm = shifted_scaled_warp_map(w_dst, w_dst, scale_x, scale_y, -h_dest_x, 0.0);
    let mut map_yp = shifted_scaled_warp_map(w_dst, w_dst, scale_x, scale_y, 0.0, h_dest_y);
    let mut map_ym = shifted_scaled_warp_map(w_dst, w_dst, scale_x, scale_y, 0.0, -h_dest_y);
    for m in [&mut map_xp, &mut map_xm, &mut map_yp, &mut map_ym] {
        m.compute_svd();
    }
    let v_xp = remap_aniso_with_pyramid(&pyr, &map_xp, 16).unwrap();
    let v_xm = remap_aniso_with_pyramid(&pyr, &map_xm, 16).unwrap();
    let v_yp = remap_aniso_with_pyramid(&pyr, &map_yp, 16).unwrap();
    let v_ym = remap_aniso_with_pyramid(&pyr, &map_ym, 16).unwrap();

    // Compare at the interior — skip the 2-pixel boundary band where the warp's
    // own Jacobian uses one-sided differences (and where FD on the value path
    // can pick up boundary artifacts of the source image).
    let mut max_dx_err = 0.0f32;
    let mut max_dy_err = 0.0f32;
    let mut max_grad_mag = 0.0f32;
    for row in 4..w_dst - 4 {
        for col in 4..w_dst - 4 {
            let (_, gx, gy) = vg_analytic.get_pixel_with_grad(col, row, 0).unwrap();
            let vxp = v_xp.get_pixel(col, row, 0).unwrap() as f32;
            let vxm = v_xm.get_pixel(col, row, 0).unwrap() as f32;
            let vyp = v_yp.get_pixel(col, row, 0).unwrap() as f32;
            let vym = v_ym.get_pixel(col, row, 0).unwrap() as f32;
            let gx_fd = (vxp - vxm) / (2.0 * h);
            let gy_fd = (vyp - vym) / (2.0 * h);
            max_dx_err = max_dx_err.max((gx - gx_fd).abs());
            max_dy_err = max_dy_err.max((gy - gy_fd).abs());
            max_grad_mag = max_grad_mag.max(gx.abs().max(gy.abs()));
        }
    }
    // Tolerance: the value-only path quantizes to u8 (`round`), so its FD has
    // ±1-LSB-per-sample noise on a difference, plus footprint-walk + mip-blend
    // discretization. Empirically the analytic gradient agrees to within a few
    // grayscale units / source-px on this texture; absolute tolerance is the
    // right thing to set since grads pass through zero. Sanity-check that the
    // gradient is non-trivial — a slack test on flat content would prove
    // nothing.
    assert!(
        max_grad_mag > 1.0,
        "fixture's gradient is too small to validate ({why}): max |g| = {max_grad_mag}"
    );
    assert!(
        max_dx_err < 5.0,
        "compressive aniso dI/dx vs FD ({why}): max err = {max_dx_err} (max |g| = {max_grad_mag})"
    );
    assert!(
        max_dy_err < 5.0,
        "compressive aniso dI/dy vs FD ({why}): max err = {max_dy_err} (max |g| = {max_grad_mag})"
    );
}

#[test]
fn remap_aniso_with_grad_compressive_isotropic_matches_finite_difference() {
    // Isotropic compression: `scale_x == scale_y == 3` ⇒ `sigma_major =
    // sigma_minor = 3` ⇒ `ratio = 1` ⇒ `n = 1`. Drives the mip blend
    // (`level_f = log2(3) ≈ 1.585`, `level_lo = 1`, `level_hi = 2`,
    // `frac ≈ 0.585`) — exercises that branch and the per-level `1/scale`
    // gradient scaling. **Does NOT** exercise the multi-sample footprint walk,
    // which needs `sigma_major > sigma_minor`; the anisotropic test below does.
    assert_compressive_aniso_gradient_matches_fd(3.0, 3.0, 2.5, 2.5, 1, "isotropic 3×3");
}

// -----------------------------------------------------------------------
// remap_bilinear_mip tests
// -----------------------------------------------------------------------

/// Deterministic pseudo-random single-channel texture with per-pixel detail, so
/// pyramid levels genuinely differ (a smooth texture box-averages to nearly the
/// same values, which would let a level-selection bug slip through the u8
/// rounding).
fn noisy_test_image(w: u32, h: u32) -> ImageU8 {
    let data: Vec<u8> = (0..(w as usize * h as usize))
        .map(|i| ((i * 37 + 11) % 256) as u8)
        .collect();
    ImageU8::new(w, h, 1, data).unwrap()
}

#[test]
fn remap_bilinear_mip_matches_bilinear_when_uncompressed() {
    // Identity warp (sigma_major = 1) and a mild 1.3x compression
    // (round(log2(1.3)) = 0): every pixel selects level 0, so the output is
    // bit-exact with remap_bilinear from the full-resolution image.
    let img = noisy_test_image(32, 32);
    let pyr = ImageU8Pyramid::build(&img, 4, Gamma::SRGB).unwrap();

    let mut ident = identity_warp_map(20, 20);
    ident.compute_svd();
    assert_eq!(
        remap_bilinear_mip(&pyr, &ident).unwrap().data(),
        remap_bilinear(&img, &ident).data(),
        "identity warp must be bit-exact with remap_bilinear"
    );

    let mut mild = scaled_warp_map(20, 20, 1.3, 1.3);
    mild.compute_svd();
    assert_eq!(
        remap_bilinear_mip(&pyr, &mild).unwrap().data(),
        remap_bilinear(&img, &mild).data(),
        "sub-sqrt(2) compression must still select level 0 (bit-exact)"
    );
}

#[test]
fn remap_bilinear_mip_selects_level_from_compression() {
    // A uniformly 2x- (4x-) compressing affine map has sigma_major = 2 (4), so
    // every pixel selects level 1 (2): the output must equal directly sampling
    // that pyramid level at (sx / 2^l, sy / 2^l) with remap_bilinear's rounding.
    let img = noisy_test_image(64, 64);
    let pyr = ImageU8Pyramid::build(&img, 4, Gamma::SRGB).unwrap();

    for (scale, level) in [(2.0f32, 1usize), (4.0, 2)] {
        let w_dst = (64.0 / scale) as u32 - 1;
        // The sub-pixel source offset keeps the sample points off the exact
        // 2x2 box-average positions, where a level-0 bilinear tap coincides
        // with the level-1 box downsample and the two levels are
        // indistinguishable (a pure `scaled_warp_map` at scale 2 lands
        // exactly there).
        let mut map = offset_scaled_warp_map(w_dst, w_dst, scale, 0.7, 0.7);
        map.compute_svd();
        let out = remap_bilinear_mip(&pyr, &map).unwrap();
        let lvl_scale = (1u32 << level) as f32;
        let mut differs_from_level0 = false;
        for row in 0..w_dst {
            for col in 0..w_dst {
                let (sx, sy) = map.get(col, row).unwrap();
                let val = sample_bilinear_u8(pyr.level(level), sx / lvl_scale, sy / lvl_scale, 0);
                let want = (val + 0.5).clamp(0.0, 255.0) as u8;
                assert_eq!(
                    out.get_pixel(col, row, 0).unwrap(),
                    want,
                    "scale {scale}: ({col}, {row}) should sample level {level}"
                );
                let val0 = sample_bilinear_u8(pyr.level(0), sx, sy, 0);
                if (val0 + 0.5).clamp(0.0, 255.0) as u8 != want {
                    differs_from_level0 = true;
                }
            }
        }
        // Sanity: on this texture the selected level is distinguishable from a
        // plain level-0 render, so the assertions above genuinely pin the level.
        assert!(
            differs_from_level0,
            "scale {scale}: fixture cannot distinguish level {level} from level 0"
        );
    }
}

#[test]
fn remap_bilinear_mip_clamps_to_last_level() {
    // 16x compression wants level 4, but the pyramid only has levels 0..=2:
    // the selection must clamp to the last built level.
    let img = noisy_test_image(64, 64);
    let pyr = ImageU8Pyramid::build(&img, 3, Gamma::SRGB).unwrap();
    let mut map = scaled_warp_map(4, 4, 16.0, 16.0);
    map.compute_svd();
    let out = remap_bilinear_mip(&pyr, &map).unwrap();
    let last = pyr.num_levels() - 1;
    let lvl_scale = (1u32 << last) as f32;
    for row in 0..4u32 {
        for col in 0..4u32 {
            let (sx, sy) = map.get(col, row).unwrap();
            let val = sample_bilinear_u8(pyr.level(last), sx / lvl_scale, sy / lvl_scale, 0);
            let want = (val + 0.5).clamp(0.0, 255.0) as u8;
            assert_eq!(out.get_pixel(col, row, 0).unwrap(), want, "({col}, {row})");
        }
    }
}

#[test]
fn remap_bilinear_mip_nan_gives_black() {
    let img = noisy_test_image(8, 8);
    let pyr = ImageU8Pyramid::build(&img, 3, Gamma::SRGB).unwrap();
    // Warp map with NaN entries (same layout as the remap_bilinear NaN test).
    let data = vec![f32::NAN, f32::NAN, 1.5, 0.5, 0.5, 1.5, f32::NAN, f32::NAN];
    let mut map = WarpMap::new(2, 2, data).unwrap();
    map.compute_svd();
    let result = remap_bilinear_mip(&pyr, &map).unwrap();
    assert_eq!(result.get_pixel(0, 0, 0).unwrap(), 0);
    assert_eq!(result.get_pixel(1, 1, 0).unwrap(), 0);
    // Valid pixels sample normally (identity-scale here, so level 0).
    assert_eq!(
        result.get_pixel(1, 0, 0).unwrap(),
        (sample_bilinear_u8(pyr.level(0), 1.5, 0.5, 0) + 0.5).clamp(0.0, 255.0) as u8
    );
    assert_eq!(
        result.get_pixel(0, 1, 0).unwrap(),
        (sample_bilinear_u8(pyr.level(0), 0.5, 1.5, 0) + 0.5).clamp(0.0, 255.0) as u8
    );
}

/// A uniformly `scale`-compressing warp with a constant sub-pixel source offset
/// `(ox, oy)` (full-res source px). The offset keeps the level-l sample points
/// off the bilinear cell boundaries (a pure `scaled_warp_map` at scale 2 lands
/// exactly on level-1 pixel centers, where the piecewise gradient switches
/// cells), and shifting it by ±h realizes an exact source-coordinate
/// translation for finite differencing. The linear part is unchanged, so the
/// SVD — and hence the selected mip level — is identical across shifts.
fn offset_scaled_warp_map(width: u32, height: u32, scale: f32, ox: f32, oy: f32) -> WarpMap {
    let mut data = vec![0.0f32; 2 * (width as usize) * (height as usize)];
    for row in 0..height {
        for col in 0..width {
            let idx = (row as usize * width as usize + col as usize) * 2;
            data[idx] = scale * (col as f32 + 0.5) + ox;
            data[idx + 1] = scale * (row as f32 + 0.5) + oy;
        }
    }
    WarpMap::new(width, height, data).unwrap()
}

#[test]
fn remap_bilinear_mip_with_grad_value_matches_value_only() {
    // The grad variant returns the raw f32 of the same per-level bilinear tap
    // the value-only path rounds to u8 — they must agree within rounding, on
    // both a level-0 (identity) and a level-1 (2x-compressive) map.
    let pyr = smooth_compressive_test_pyramid();
    for scale in [1.0f32, 2.0] {
        let w_dst = 20u32;
        let mut map = offset_scaled_warp_map(w_dst, w_dst, scale, 0.3, 0.37);
        map.compute_svd();
        let v_only = remap_bilinear_mip(&pyr, &map).unwrap();
        let vg = remap_bilinear_mip_with_grad(&pyr, &map).unwrap();
        for row in 0..w_dst {
            for col in 0..w_dst {
                let want = v_only.get_pixel(col, row, 0).unwrap() as f32;
                let (got, _, _) = vg.get_pixel_with_grad(col, row, 0).unwrap();
                assert!(
                    (want - got.round()).abs() < 1.0,
                    "scale {scale}: value mismatch at ({col}, {row}): u8={want}, f32={got}"
                );
            }
        }
    }
}

#[test]
fn remap_bilinear_mip_with_grad_matches_finite_difference_in_full_res_coords() {
    // Gradients must come back in FULL-RES source-pixel coords: a bilinear
    // gradient at level l is per level-pixel, so the sampler rescales it by
    // 1/2^l. Verify against central finite differences of the (unquantized)
    // value path under an exact ±h source-coordinate translation — at level 1
    // an unscaled gradient would be 2x too large, which this catches.
    let pyr = smooth_compressive_test_pyramid();
    let w_dst = 20u32;
    let h: f32 = 0.05; // full-res source px; well inside one level-1 cell
    for scale in [2.0f32, 4.0] {
        // Offset 0.3 full-res px keeps the level sample points off the
        // pixel-center cell boundaries, so the ±h probes stay inside one
        // bilinear cell where the analytic gradient is exact.
        let mk = |ox: f32, oy: f32| {
            let mut m = offset_scaled_warp_map(w_dst, w_dst, scale, ox, oy);
            m.compute_svd();
            m
        };
        let map = mk(0.3, 0.37);
        // Sanity: sigma_major >= scale means a level > 0 is engaged, so the
        // 1/2^l gradient rescale is actually exercised.
        let (smaj, _, _, _) = map.get_svd(w_dst / 2, w_dst / 2).unwrap();
        assert!(
            smaj >= scale - 0.1,
            "fixture not compressive enough: sigma_major={smaj}"
        );

        let vg = remap_bilinear_mip_with_grad(&pyr, &map).unwrap();
        let v_xp = remap_bilinear_mip_with_grad(&pyr, &mk(0.3 + h, 0.37)).unwrap();
        let v_xm = remap_bilinear_mip_with_grad(&pyr, &mk(0.3 - h, 0.37)).unwrap();
        let v_yp = remap_bilinear_mip_with_grad(&pyr, &mk(0.3, 0.37 + h)).unwrap();
        let v_ym = remap_bilinear_mip_with_grad(&pyr, &mk(0.3, 0.37 - h)).unwrap();

        let mut max_grad_mag = 0.0f32;
        for row in 2..w_dst - 2 {
            for col in 2..w_dst - 2 {
                let (_, gx, gy) = vg.get_pixel_with_grad(col, row, 0).unwrap();
                let gx_fd = (v_xp.get_pixel_with_grad(col, row, 0).unwrap().0
                    - v_xm.get_pixel_with_grad(col, row, 0).unwrap().0)
                    / (2.0 * h);
                let gy_fd = (v_yp.get_pixel_with_grad(col, row, 0).unwrap().0
                    - v_ym.get_pixel_with_grad(col, row, 0).unwrap().0)
                    / (2.0 * h);
                max_grad_mag = max_grad_mag.max(gx.abs().max(gy.abs()));
                assert!(
                    (gx - gx_fd).abs() < 0.05,
                    "scale {scale}: dI/dx at ({col}, {row}): analytic={gx}, fd={gx_fd}"
                );
                assert!(
                    (gy - gy_fd).abs() < 0.05,
                    "scale {scale}: dI/dy at ({col}, {row}): analytic={gy}, fd={gy_fd}"
                );
            }
        }
        // Sanity: the texture has real gradient signal at this level.
        assert!(
            max_grad_mag > 0.1,
            "scale {scale}: fixture gradient too small to validate ({max_grad_mag})"
        );
    }
}

#[test]
fn remap_aniso_with_grad_compressive_anisotropic_matches_finite_difference() {
    // Anisotropic compression: `scale_x = 4`, `scale_y = 1.2` ⇒ `sigma_major =
    // 4`, `sigma_minor = 1.2` ⇒ `ratio = 3.33` ⇒ `n = 4`. The for-loop in
    // `sample_aniso_with_grad` runs four times, walking four samples along the
    // major axis — this is the case the reviewer flagged as missing from the
    // isotropic-only test, where the `t * sigma_major * major_d{x,y}` step,
    // per-sample summation, and `sum / n` normalization are all exercised.
    // Mip blend is active here too (`level_f = log2(1.2) ≈ 0.263`,
    // `level_lo = 0`, `level_hi = 1`, `frac ≈ 0.263`).
    assert_compressive_aniso_gradient_matches_fd(4.0, 1.2, 3.5, 1.0, 4, "anisotropic 4×1.2");
}

// ---------------------------------------------------------------------------
// Serial / parallel row-loop selection (`parallelize_rows`)
// ---------------------------------------------------------------------------

/// Run `f` on a rayon worker thread — the nested-caller situation every
/// patch-sized remap is in. The outer range is wide enough that rayon actually
/// splits the job onto the pool (a one-element `par_iter` can run inline on the
/// non-worker calling thread).
fn on_rayon_worker<T: Send>(f: impl Fn() -> T + Sync + Send) -> T {
    use rayon::prelude::*;
    let mut out: Vec<T> = (0..64usize)
        .into_par_iter()
        .map(|_| {
            assert!(
                rayon::current_thread_index().is_some(),
                "test helper must run inside the rayon pool"
            );
            f()
        })
        .collect();
    out.pop().expect("one result")
}

/// A textured source image, big enough that the row loops really do take the
/// parallel branch from a plain caller.
fn textured_src(w: u32, h: u32, channels: u32) -> ImageU8 {
    let mut data = Vec::with_capacity((w * h * channels) as usize);
    for row in 0..h {
        for col in 0..w {
            for c in 0..channels {
                let v = 90.0
                    + 60.0 * ((col as f64) * 0.21 + (c as f64)).sin()
                    + 50.0 * ((row as f64) * 0.17).cos();
                data.push(v.clamp(0.0, 255.0) as u8);
            }
        }
    }
    ImageU8::new(w, h, channels, data).unwrap()
}

#[test]
fn remap_rows_serial_and_parallel_paths_are_bit_identical() {
    // `remap_rows` (the u8 walker behind remap_bilinear / _mip / _aniso).
    let src = textured_src(160, 120, 3);
    let map = translation_warp_map(160, 120, 3.25, -2.75);
    assert!(
        crate::camera::warp_map::parallelize_rows(
            160 * 120,
            crate::camera::warp_map::REMAP_PAR_MIN_PIXELS
        ),
        "test needs the parallel path"
    );

    let par = remap_bilinear(&src, &map);
    let ser = on_rayon_worker(|| remap_bilinear(&src, &map));
    assert_eq!(par.width(), ser.width());
    assert_eq!(par.height(), ser.height());
    assert_eq!(
        par.data(),
        ser.data(),
        "remap_rows output must be bit-identical"
    );
}

#[test]
fn remap_rows_f32x3_serial_and_parallel_paths_are_bit_identical() {
    // `remap_rows_f32x3_into` (the value+gradient walker).
    let src = textured_src(160, 120, 3);
    let map = translation_warp_map(160, 120, 1.5, 0.75);
    assert!(
        crate::camera::warp_map::parallelize_rows(
            160 * 120,
            crate::camera::warp_map::REMAP_PAR_MIN_PIXELS
        ),
        "test needs the parallel path"
    );

    let build = || {
        let mut out = ImageF32WithGrad::empty();
        remap_bilinear_with_grad_into(&src, &map, &mut out);
        (
            out.value().to_vec(),
            out.grad_x().to_vec(),
            out.grad_y().to_vec(),
        )
    };
    let par = build();
    let ser = on_rayon_worker(build);
    assert_eq!(par.0, ser.0, "values");
    assert_eq!(par.1, ser.1, "grad_x");
    assert_eq!(par.2, ser.2, "grad_y");
}

// -----------------------------------------------------------------------
// The anisotropic remap's scalar and AVX2 paths
// -----------------------------------------------------------------------

/// The anisotropic remap as it was written channel by channel, each sample's
/// corner geometry computed per channel: the reference both paths are held to.
fn aniso_per_channel_reference(pyramid: &ImageU8Pyramid, map: &WarpMap, max_aniso: u32) -> ImageU8 {
    let (w, h) = (map.width(), map.height());
    let c = pyramid.level(0).channels();
    let num_levels = pyramid.num_levels();
    let mut data = vec![0u8; (w * h * c) as usize];
    for row in 0..h {
        for col in 0..w {
            let (sx, sy) = map.get(col, row).unwrap();
            if sx.is_nan() || sy.is_nan() {
                continue;
            }
            let (sigma_major, sigma_minor, major_dx, major_dy) = map.get_svd(col, row).unwrap();
            let base = ((row * w + col) * c) as usize;
            if sigma_major <= 1.0 {
                for ch in 0..c {
                    let v = sample_bilinear_u8(pyramid.level(0), sx, sy, ch);
                    data[base + ch as usize] = (v + 0.5).clamp(0.0, 255.0) as u8;
                }
                continue;
            }
            let level_f = sigma_minor.max(1.0_f32).log2();
            let level_lo = (level_f.floor() as usize).min(num_levels - 1);
            let level_hi = (level_lo + 1).min(num_levels - 1);
            let frac = if level_lo == level_hi {
                0.0
            } else {
                level_f - level_lo as f32
            };
            let ratio = sigma_major / sigma_minor.max(1.0);
            let n = (ratio.ceil() as u32).clamp(1, max_aniso);
            let scale_lo = (1u32 << level_lo) as f32;
            let scale_hi = (1u32 << level_hi) as f32;
            for ch in 0..c {
                let mut sum_lo = 0.0f32;
                let mut sum_hi = 0.0f32;
                for i in 0..n {
                    let t = (i as f32 + 0.5) / n as f32 - 0.5;
                    let x = sx + t * sigma_major * major_dx;
                    let y = sy + t * sigma_major * major_dy;
                    sum_lo +=
                        sample_bilinear_u8(pyramid.level(level_lo), x / scale_lo, y / scale_lo, ch);
                    if frac > 0.0 {
                        sum_hi += sample_bilinear_u8(
                            pyramid.level(level_hi),
                            x / scale_hi,
                            y / scale_hi,
                            ch,
                        );
                    }
                }
                let val = sum_lo / n as f32 * (1.0 - frac) + sum_hi / n as f32 * frac;
                data[base + ch as usize] = (val + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
    }
    ImageU8::new(w, h, c, data).unwrap()
}

/// A textured `w × h` image of `channels` channels.
fn textured_image(w: u32, h: u32, channels: u32) -> ImageU8 {
    let mut data = Vec::with_capacity((w * h * channels) as usize);
    for y in 0..h {
        for x in 0..w {
            for ch in 0..channels {
                let v = (x * 7 + y * 13 + ch * 31) ^ (x * y + ch);
                data.push((v % 253) as u8);
            }
        }
    }
    ImageU8::new(w, h, channels, data).unwrap()
}

/// Warp maps that exercise every branch of the anisotropic walk: a map that
/// compresses nothing (the single-tap path), maps compressed along a turned
/// axis at several anisotropies and scales (one level and two blended levels,
/// the sample count varying across a row), one compressed past the pyramid's
/// last level, one running off every edge of the image, and NaN entries.
fn aniso_test_maps() -> Vec<WarpMap> {
    let mut maps = Vec::new();
    let (w, h) = (37u32, 21u32);
    let affine = |a: [f32; 6], nan_every: usize| {
        let mut data = vec![0.0f32; 2 * (w * h) as usize];
        for row in 0..h {
            for col in 0..w {
                let i = (row * w + col) as usize;
                let (c, r) = (col as f32 + 0.5, row as f32 + 0.5);
                // A gentle curvature, so the Jacobian varies across the map.
                let bend = 0.002 * c * c;
                data[2 * i] = a[0] * c + a[1] * r + a[2] + bend;
                data[2 * i + 1] = a[3] * c + a[4] * r + a[5] - bend;
                if nan_every > 0 && i % nan_every == 3 {
                    data[2 * i] = f32::NAN;
                    data[2 * i + 1] = f32::NAN;
                }
            }
        }
        let mut map = WarpMap::new(w, h, data).unwrap();
        map.compute_svd();
        map
    };
    // Uncompressed.
    maps.push(affine([0.8, 0.1, 20.0, -0.1, 0.7, 30.0], 0));
    // Anisotropic, turned, at several scales.
    for (major, minor, angle) in [
        (2.5f32, 1.0f32, 0.3f32),
        (3.2, 1.6, 1.1),
        (6.0, 1.3, -0.7),
        (9.0, 3.5, 0.2),
        (20.0, 2.2, 2.0),
        (40.0, 9.0, -1.3),
    ] {
        let (s, c) = angle.sin_cos();
        maps.push(affine(
            [major * c, -minor * s, 60.0, major * s, minor * c, 70.0],
            0,
        ));
    }
    // Compressed past the last level, and off every edge.
    maps.push(affine([300.0, 10.0, -50.0, -20.0, 250.0, -40.0], 0));
    maps.push(affine([30.0, 5.0, -300.0, 4.0, 25.0, -200.0], 0));
    // NaN entries among compressed pixels.
    maps.push(affine([5.0, 1.0, 40.0, -1.0, 2.0, 50.0], 7));
    maps
}

/// The scalar anisotropic path computes each sample's corner geometry once
/// for all channels, and gives the per-channel algorithm's output bit for bit,
/// for any channel count, including more than the four it sums at once.
#[test]
fn aniso_scalar_matches_the_per_channel_reference() {
    for channels in [1u32, 2, 3, 4, 5, 6, 9] {
        let pyramid =
            ImageU8Pyramid::build(&textured_image(160, 120, channels), 8, Gamma::SRGB).unwrap();
        for (m, map) in aniso_test_maps().iter().enumerate() {
            let want = aniso_per_channel_reference(&pyramid, map, 16);
            let (got, _) = remap_aniso_dispatch(&pyramid, map, 16, false);
            assert_eq!(got.data(), want.data(), "map {m}, {channels} channels");
        }
    }
}

/// The public entry takes an image of more than four channels, which the AVX2
/// kernel does not, through the scalar path.
#[test]
fn aniso_renders_more_than_four_channels() {
    let pyramid = ImageU8Pyramid::build(&textured_image(160, 120, 6), 8, Gamma::SRGB).unwrap();
    for (m, map) in aniso_test_maps().iter().enumerate() {
        let want = aniso_per_channel_reference(&pyramid, map, 16);
        let got = remap_aniso_with_pyramid(&pyramid, map, 16).unwrap();
        assert_eq!(got.data(), want.data(), "map {m}");
    }
}

/// The AVX2 kernel gives the scalar path's output bit for bit, on every map,
/// for every channel count it takes, including a pyramid whose last levels
/// hold fewer than four bytes. Skipped on a CPU without AVX2.
///
/// The kernel takes a group of eight pixels only where all of them qualify,
/// so the test also counts the groups it rendered: on the large image every
/// compressed map (maps 1 to 6) sends groups through it, and the scalar
/// dispatch sends none, so the comparison is between the two paths and not
/// the scalar path against itself.
#[test]
fn aniso_avx2_matches_scalar_bit_for_bit() {
    if !aniso_avx2::available() {
        return;
    }
    for channels in [1u32, 2, 3, 4] {
        for (w, h) in [(160u32, 120u32), (9, 7)] {
            let pyramid =
                ImageU8Pyramid::build(&textured_image(w, h, channels), 8, Gamma::SRGB).unwrap();
            let mut groups_on_image = 0;
            for (m, map) in aniso_test_maps().iter().enumerate() {
                for max_aniso in [4u32, 16] {
                    let (scalar, scalar_groups) =
                        remap_aniso_dispatch(&pyramid, map, max_aniso, false);
                    let (simd, groups) = remap_aniso_dispatch(&pyramid, map, max_aniso, true);
                    assert_eq!(scalar_groups, 0, "the scalar dispatch ran the kernel");
                    assert_eq!(
                        simd.data(),
                        scalar.data(),
                        "map {m}, {w}x{h}, {channels} channels, max {max_aniso}"
                    );
                    if w == 160 && (1..=6).contains(&m) {
                        assert!(
                            groups > 0,
                            "map {m}, {channels} channels, max {max_aniso}: \
                             the AVX2 kernel rendered no group"
                        );
                    }
                    groups_on_image += groups;
                }
            }
            assert!(
                groups_on_image > 0,
                "{w}x{h}, {channels} channels: the AVX2 kernel rendered no group"
            );
        }
    }
}

/// The kernel takes a pyramid level only where its gathers can read it: at
/// least one 32-bit word, and byte offsets that fit in an `i32`.
#[cfg(target_arch = "x86_64")]
#[test]
fn aniso_avx2_gathers_only_levels_that_fit_i32_offsets() {
    assert!(!aniso_avx2::gatherable(0));
    assert!(!aniso_avx2::gatherable(3));
    assert!(aniso_avx2::gatherable(4));
    assert!(aniso_avx2::gatherable(i32::MAX as usize));
    assert!(!aniso_avx2::gatherable(i32::MAX as usize + 1));
}

// -----------------------------------------------------------------------
// The direction of the anisotropic walk
// -----------------------------------------------------------------------

/// The Jacobian `rot(θ) · diag(major, minor) · rot(φ)ᵀ`: a destination step
/// along `(cos φ, sin φ)` moves `major` image px along `(cos θ, sin θ)`, the
/// image direction the map compresses most.
fn turned_jacobian(major: f32, minor: f32, theta: f32, phi: f32) -> [[f32; 2]; 2] {
    let (st, ct) = theta.sin_cos();
    let (sp, cp) = phi.sin_cos();
    [
        [
            ct * major * cp + st * minor * sp,
            ct * major * sp - st * minor * cp,
        ],
        [
            st * major * cp - ct * minor * sp,
            st * major * sp + ct * minor * cp,
        ],
    ]
}

/// A `size × size` warp map with the constant Jacobian `j`, whose middle maps
/// to `centre`, with its SVD computed.
fn affine_warp_map(size: u32, j: [[f32; 2]; 2], centre: [f32; 2]) -> WarpMap {
    let mut data = Vec::with_capacity(2 * (size * size) as usize);
    let half = size as f32 / 2.0;
    for row in 0..size {
        for col in 0..size {
            let (c, r) = (col as f32 + 0.5 - half, row as f32 + 0.5 - half);
            data.push(centre[0] + j[0][0] * c + j[0][1] * r);
            data.push(centre[1] + j[1][0] * c + j[1][1] * r);
        }
    }
    let mut map = WarpMap::new(size, size, data).unwrap();
    map.compute_svd();
    map
}

/// A one-channel `size × size` image of sinusoidal stripes that run along the
/// unit direction `along`: constant along it, with a period of `period` px
/// across it.
fn stripes_along(size: u32, along: [f32; 2], period: f32) -> ImageU8 {
    let across = [-along[1], along[0]];
    let mut data = Vec::with_capacity((size * size) as usize);
    for y in 0..size {
        for x in 0..size {
            let d = (x as f32 + 0.5) * across[0] + (y as f32 + 0.5) * across[1];
            let v = 128.0 + 100.0 * (std::f32::consts::TAU * d / period).sin();
            data.push(v.round() as u8);
        }
    }
    ImageU8::new(size, size, 1, data).unwrap()
}

/// Maps compressed along a turned image axis, `(major, theta, phi)` with
/// `minor = 1`, so the walk reads level 0 alone. The destination direction
/// `phi` that compresses most is turned from the image direction `theta` it
/// compresses, by 0.8 to 1.57 rad; the second and fourth have perpendicular
/// columns, a pure rotation composed with a scale along one axis.
const TURNED_WALKS: [(f32, f32, f32); 4] = [
    (6.0, 1.0, 0.2),
    (6.0, 1.0, 0.0),
    (8.0, -0.6, 0.9),
    (5.0, std::f32::consts::FRAC_PI_2, 0.0),
];

/// The largest difference between the anisotropic tile `got` and the bilinear
/// tile of the same map over stripes that run along the axis the map
/// compresses: every sample of a walk along that axis reads the same stripe,
/// so the two differ only by bilinear interpolation, while a walk turned off
/// the axis averages across the stripes.
fn max_walk_blur(got: &[f32], bilinear: &ImageU8) -> f32 {
    got.iter()
        .zip(bilinear.data())
        .map(|(&a, &b)| (a - b as f32).abs())
        .fold(0.0, f32::max)
}

/// The bound on [`max_walk_blur`] for a walk along the compressed axis. A
/// walk turned 0.8 rad off it, across stripes 12 px apart, differs by 20 or
/// more.
const WALK_BLUR_BOUND: f32 = 6.0;

/// Every anisotropic path walks along the image direction the map compresses
/// most, the left singular vector of the Jacobian, and not along the
/// destination direction that compresses most, the right one. The two differ
/// wherever the patch is turned relative to the image.
#[test]
fn aniso_walks_along_the_image_axis_the_map_compresses() {
    let size = 256u32;
    for (k, &(major, theta, phi)) in TURNED_WALKS.iter().enumerate() {
        let src = stripes_along(size, [theta.cos(), theta.sin()], 12.0);
        let pyramid = ImageU8Pyramid::build(&src, 6, Gamma::SRGB).unwrap();
        // 16 × 16 grid px reach at most 8 · 8 + 8 image px from the middle,
        // so every walk stays inside the image.
        let map = affine_warp_map(16, turned_jacobian(major, 1.0, theta, phi), [128.0, 128.0]);
        let bilinear = remap_bilinear(&src, &map);
        let as_f32 = |img: &ImageU8| img.data().iter().map(|&v| v as f32).collect::<Vec<_>>();

        let (scalar, _) = remap_aniso_dispatch(&pyramid, &map, 16, false);
        let blur = max_walk_blur(&as_f32(&scalar), &bilinear);
        assert!(blur <= WALK_BLUR_BOUND, "map {k}, scalar: {blur}");

        if aniso_avx2::available() {
            let (simd, groups) = remap_aniso_dispatch(&pyramid, &map, 16, true);
            assert!(groups > 0, "map {k}: the AVX2 kernel rendered no group");
            let blur = max_walk_blur(&as_f32(&simd), &bilinear);
            assert!(blur <= WALK_BLUR_BOUND, "map {k}, AVX2: {blur}");
        }

        let with_grad = remap_aniso_with_grad(&pyramid, &map, 16).unwrap();
        let blur = max_walk_blur(&with_grad.value, &bilinear);
        assert!(blur <= WALK_BLUR_BOUND, "map {k}, value+gradient: {blur}");
    }
}

/// Turning the photograph by 90° and the map with it turns nothing in the
/// tile: the anisotropic tile of a map compressed along the image's x axis
/// equals, within a rounding, the tile of the same map turned by 90° over the
/// photograph turned by 90°. The turned map's Jacobian has perpendicular
/// columns, the case where the major direction was read from rounding.
#[test]
fn aniso_tile_is_unchanged_when_photograph_and_map_turn_together() {
    let w = 128u32;
    let src = textured_src(w, w, 3);
    // `turned(x', y') = src(w − y', x')`: pixel (col i, row j) of the turned
    // image is pixel (col w − 1 − j, row i) of the photograph.
    let mut turned = vec![0u8; src.data().len()];
    for j in 0..w as usize {
        for i in 0..w as usize {
            let from = (i * w as usize + (w as usize - 1 - j)) * 3;
            let to = (j * w as usize + i) * 3;
            turned[to..to + 3].copy_from_slice(&src.data()[from..from + 3]);
        }
    }
    let turned = ImageU8::new(w, w, 3, turned).unwrap();
    let pyr = ImageU8Pyramid::build(&src, 6, Gamma::SRGB).unwrap();
    let pyr_turned = ImageU8Pyramid::build(&turned, 6, Gamma::SRGB).unwrap();
    for (major, minor) in [(5.0f32, 1.0f32), (6.0, 1.5), (9.0, 2.5)] {
        // The photograph's point `(x, y)` is the turned image's `(y, w − x)`.
        let j = [[major, 0.0], [0.0, minor]];
        let j_turned = [[0.0, minor], [-major, 0.0]];
        let map = affine_warp_map(32, j, [61.0, 67.0]);
        let map_turned = affine_warp_map(32, j_turned, [67.0, w as f32 - 61.0]);
        for simd in [false, true] {
            let (want, _) = remap_aniso_dispatch(&pyr, &map, 16, simd);
            let (got, _) = remap_aniso_dispatch(&pyr_turned, &map_turned, 16, simd);
            let max_d = got
                .data()
                .iter()
                .zip(want.data())
                .map(|(&a, &b)| (a as i32 - b as i32).abs())
                .max()
                .unwrap();
            assert!(
                max_d <= 1,
                "{major}x{minor}, simd {simd}: differ by {max_d}"
            );
        }
        let want = remap_aniso_with_grad(&pyr, &map, 16).unwrap();
        let got = remap_aniso_with_grad(&pyr_turned, &map_turned, 16).unwrap();
        let max_d = got
            .value
            .iter()
            .zip(&want.value)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_d <= 0.01,
            "{major}x{minor}, value+gradient: differ by {max_d}"
        );
    }
}

/// The level `remap_bilinear_mip` reads is `round(log2 max(σ, 1))` exactly,
/// checked without a logarithm: level `l` covers `2^(2l−1) ≤ σ² < 2^(2l+1)`,
/// and `σ²` of an `f32` is exact in `f64`. Every `f32` within 4096 ulps of
/// each boundary `2^(k + ½)` is checked, which is where an `f32` `log2`
/// rounded up 75 values between 1 and 2^20 before the level was computed in
/// `f64`.
#[test]
fn mip_level_for_sigma_rounds_exactly_at_every_level_boundary() {
    let num_levels = 40;
    let exact = |s: f32| -> usize {
        let s2 = f64::from(s) * f64::from(s);
        let mut l = 0;
        while s2 >= (2.0f64).powi(2 * l as i32 + 1) {
            l += 1;
        }
        l
    };
    for k in 0..30 {
        let boundary = (2.0f64).powf(k as f64 + 0.5) as f32;
        let centre = boundary.to_bits();
        for bits in centre - 4096..=centre + 4096 {
            let s = f32::from_bits(bits);
            assert_eq!(mip_level_for_sigma(s, num_levels), exact(s), "sigma {s}");
        }
    }
    // Below 1, NaN, infinity, and the clamp to the pyramid's depth.
    assert_eq!(mip_level_for_sigma(0.25, num_levels), 0);
    assert_eq!(mip_level_for_sigma(f32::NAN, num_levels), 0);
    assert_eq!(
        mip_level_for_sigma(f32::INFINITY, num_levels),
        num_levels - 1
    );
    assert_eq!(mip_level_for_sigma(1000.0, 4), 3);
}
