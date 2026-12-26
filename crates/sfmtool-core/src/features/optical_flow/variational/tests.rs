// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

#[cfg(target_arch = "x86_64")]
use super::super::tests::pseudo_random_image;
use super::super::tests::smooth_texture;
use super::*;

#[test]
fn refinement_moves_a_wrong_flow_towards_the_true_one() {
    // The initial flow is the same amount off at every pixel, so it is smooth
    // and only the image terms can correct it.
    let (w, h) = (40, 32);
    let img_a = smooth_texture(w, h, 0.0);
    let img_b = smooth_texture(w, h, 1.0);
    let n = (w * h) as usize;
    let mut flow = FlowField::from_split(w, h, vec![1.4; n], vec![-0.3; n]).unwrap();
    let params = VariationalParams {
        outer_iterations: 5,
        ..VariationalParams::for_level(&DisFlowParams::default_quality(), 0)
    };
    // The sums, over the pixels away from the edge, of the difference between
    // the first image and the warped second one, and of the flow's distance
    // from (1, 0).
    let measure = |flow: &FlowField| {
        let warped = warp_by_flow(&img_b, flow);
        let (mut residual, mut error) = (0.0, 0.0);
        for row in 4..h - 4 {
            for col in 4..w - 4 {
                residual += (warped.pixel(col, row) - img_a.pixel(col, row)).abs();
                let (dx, dy) = flow.pixel(col, row);
                error += (dx - 1.0).hypot(dy);
            }
        }
        (residual, error)
    };
    let before = measure(&flow);
    variational_refine(&img_a, &img_b, &mut flow, &params, &Progress::none());
    let after = measure(&flow);
    assert!(after.0 < 0.05 * before.0, "{before:?} to {after:?}");
    assert!(after.1 < 0.3 * before.1, "{before:?} to {after:?}");
}

/// The values of `pseudo_random_image` spread over `low..high`.
#[cfg(target_arch = "x86_64")]
fn pseudo_random_values(w: usize, h: usize, seed: u32, low: f32, high: f32) -> Vec<f32> {
    let image = pseudo_random_image(w as u32, h as u32, seed);
    let spread = |v: &f32| low + (high - low) * v;
    image.data().iter().map(spread).collect()
}

/// The SSE2 row gives each interior pixel the scalar update within rounding,
/// and leaves the two border pixels alone. The widths give no, one and two
/// groups of 4 pixels, each with every length of the scalar tail.
///
/// The two add the neighbours in different orders, so they do not agree to the
/// last bit. With flows up to 4 px and updates up to 1 px, the Laplacian is a
/// sum of 12 terms whose partial sums stay under 40, so each path rounds it by
/// at most 11 * 40 * 2^-24, about 2.6e-5. The division by at least 4 * alpha
/// leaves a quarter of that, and the other terms add about 2e-6, so the two
/// differ by less than 2e-5. Without smoothness (alpha 0) a diagonal can be
/// zero, which keeps the old update.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_sse2_jacobi_row_matches_the_scalar_pixels() {
    let h = 3;
    for w in 3..=13 {
        let n = w * h;
        let values = |seed, low, high| pseudo_random_values(w, h, seed, low, high);
        let (flow_u, flow_v) = (values(1, -4.0, 4.0), values(2, -4.0, 4.0));
        let (du, dv) = (values(3, -1.0, 1.0), values(4, -1.0, 1.0));
        let (mut a11, mut a22) = (values(5, 1.0, 30.0), values(6, 1.0, 30.0));
        let a12 = values(7, -20.0, 20.0);
        let (b1, b2) = (values(8, -30.0, 30.0), values(9, -30.0, 30.0));
        for i in 0..n {
            if i % 3 == 0 {
                a11[i] = 0.0;
            }
            if i % 5 == 0 {
                a22[i] = 0.0;
            }
        }
        for alpha in [10.0, 0.0] {
            let mut simd = [vec![f32::NAN; w], vec![f32::NAN; w]];
            let mut scalar = simd.clone();
            let [simd_u, simd_v] = &mut simd;
            // Safety: row 1 of 3 is an interior row, and the slices hold
            // w * h values, or w for a row.
            unsafe {
                jacobi_row_interior_sse2(
                    &du, &dv, simd_u, simd_v, &flow_u, &flow_v, &a11, &a12, &a22, &b1, &b2, w, 1,
                    alpha,
                );
            }
            let [scalar_u, scalar_v] = &mut scalar;
            for col in 1..w - 1 {
                jacobi_pixel_scalar_to_row(
                    &du, &dv, scalar_u, scalar_v, &flow_u, &flow_v, &a11, &a12, &a22, &b1, &b2, w,
                    h, col, 1, alpha,
                );
            }
            for (simd, scalar) in simd.iter().zip(&scalar) {
                assert!(simd[0].is_nan() && simd[w - 1].is_nan(), "width {w}");
                for col in 1..w - 1 {
                    let (got, want) = (simd[col], scalar[col]);
                    assert!(
                        (got - want).abs() < 2e-5,
                        "width {w}, alpha {alpha}, col {col}: {got}, scalar {want}"
                    );
                }
            }
        }
    }
}

/// Both paths make the same subtraction and product, so they agree to the last
/// bit. The widths are those of the Jacobi row's test.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_sse2_gradient_row_equals_the_scalar_row() {
    let h = 3;
    for w in 3..=13 {
        let data = pseudo_random_values(w, h, 11, 0.0, 1.0);
        let mut simd = [vec![f32::NAN; w * h], vec![f32::NAN; w * h]];
        let mut scalar = simd.clone();
        let [gx, gy] = &mut simd;
        // Safety: row 1 of 3 is an interior row, and the slices hold w * h
        // values.
        unsafe { gradient_row_interior_sse2(&data, gx, gy, w, 1) };
        let [gx, gy] = &mut scalar;
        gradient_row_scalar(&data, gx, gy, w, 1, 0, 2);
        for (simd, scalar) in simd.iter().zip(&scalar) {
            assert_eq!(
                simd[w + 1..2 * w - 1],
                scalar[w + 1..2 * w - 1],
                "width {w}"
            );
            // The border pixels are left to the caller.
            assert!(simd[w].is_nan() && simd[2 * w - 1].is_nan(), "width {w}");
        }
    }
}

#[test]
fn test_psi_deriv() {
    // psi_deriv(0) = 1 / (2 * sqrt(eps^2)) = 1 / (2 * eps) = 500
    let val = psi_deriv(0.0);
    assert!(val > 400.0 && val < 600.0, "psi_deriv(0) = {}", val);

    // For large values, psi_deriv should be small
    let val_large = psi_deriv(100.0);
    assert!(val_large < 0.1, "psi_deriv(100) = {}", val_large);
}

#[test]
fn an_image_under_3_pixels_on_a_side_keeps_its_flow() {
    let params = VariationalParams::for_level(&DisFlowParams::default_quality(), 0);
    let refined = |(w, h): (u32, u32)| {
        let n = (w * h) as usize;
        let flow = FlowField::from_split(w, h, vec![0.5; n], vec![-0.5; n]).unwrap();
        let (img_a, img_b) = (smooth_texture(w, h, 0.0), smooth_texture(w, h, 1.0));
        let mut result = flow.clone();
        variational_refine(&img_a, &img_b, &mut result, &params, &Progress::none());
        (
            result.u_slice() != flow.u_slice(),
            result.v_slice() != flow.v_slice(),
        )
    };
    for size in [(1, 1), (2, 2), (1, 5), (5, 1), (2, 5), (5, 2)] {
        assert_eq!(refined(size), (false, false), "{size:?}");
    }
    // The smallest image that is refined.
    assert_eq!(refined((3, 3)), (true, true));
}

/// A cancelled refinement stops before its first outer iteration, which would
/// change the flow of a shifted image.
#[test]
fn a_cancelled_refinement_leaves_the_flow_as_it_was() {
    let img = GrayImage::checkerboard(32, 32);
    let params = VariationalParams {
        delta: 5.0,
        gamma: 10.0,
        alpha: 10.0,
        jacobi_iterations: 3,
        outer_iterations: 1,
    };
    // The same pattern one pixel over.
    let shifted = GrayImage::new(
        32,
        32,
        (0..32 * 32)
            .map(|k| img.data()[(k / 32) * 32 + (k % 32 + 1) % 32])
            .collect(),
    )
    .unwrap();
    let refined = |cancel: bool| {
        let mut flow = FlowField::new(32, 32).unwrap();
        let flag = std::sync::atomic::AtomicBool::new(cancel);
        let progress = Progress::none().cancelled_by(&flag);
        variational_refine(&img, &shifted, &mut flow, &params, &progress);
        flow.u_slice().to_vec()
    };
    assert!(refined(false).iter().any(|&u| u != 0.0));
    assert!(refined(true).iter().all(|&u| u == 0.0));
}
