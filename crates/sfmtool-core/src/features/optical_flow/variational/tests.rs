// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn test_variational_refine_doesnt_crash() {
    let img = GrayImage::checkerboard(16, 16);
    let mut flow = FlowField::new(16, 16).unwrap();
    let params = VariationalParams {
        delta: 5.0,
        gamma: 10.0,
        alpha: 10.0,
        jacobi_iterations: 3,
        outer_iterations: 1,
    };
    variational_refine(&img, &img, &mut flow, &params, &Progress::none());

    // Flow should remain near zero for identical images
    let mut max_flow = 0.0f32;
    for row in 0..16 {
        for col in 0..16 {
            let (dx, dy) = flow.pixel(col, row);
            max_flow = max_flow.max(dx.abs()).max(dy.abs());
        }
    }
    assert!(
        max_flow < 0.5,
        "Expected near-zero flow, got max {}",
        max_flow
    );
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
fn test_variational_small_image_noop() {
    // Images smaller than 3x3 should be skipped
    let img = GrayImage::new_constant(2, 2, 0.5).unwrap();
    let mut flow = FlowField::new(2, 2).unwrap();
    let params = VariationalParams {
        delta: 5.0,
        gamma: 10.0,
        alpha: 10.0,
        jacobi_iterations: 5,
        outer_iterations: 1,
    };
    variational_refine(&img, &img, &mut flow, &params, &Progress::none());
    // Should not crash, flow should remain zero
    let (dx, dy) = flow.pixel(0, 0);
    assert!((dx).abs() < 1e-6);
    assert!((dy).abs() < 1e-6);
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
