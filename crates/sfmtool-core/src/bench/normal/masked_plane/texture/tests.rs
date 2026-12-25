// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The structure tensor, its significance against noise, the floor and the
//! noise estimate.

use crate::features::optical_flow::GrayImage;

use super::{floored, immerkaer_sigma, significant, structure_tensors, Sym2};

fn close(a: Sym2, b: Sym2, tol: f64) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tol)
}

/// `[[c, −s], [s, c]] · diag(l1, l2) · its transpose`.
fn rotated(l1: f64, l2: f64, angle: f64) -> Sym2 {
    let (s, c) = angle.sin_cos();
    [
        l1 * c * c + l2 * s * s,
        (l1 - l2) * c * s,
        l1 * s * s + l2 * c * c,
    ]
}

#[test]
fn a_ramp_has_its_gradient_squared_over_the_window() {
    let (w, h) = (20u32, 16u32);
    let data = (0..h)
        .flat_map(|_| (0..w).map(|c| 0.01 * c as f32))
        .collect();
    let image = GrayImage::new(w, h, data).unwrap();
    let tensors = structure_tensors(&image, &vec![true; (w * h) as usize], 5);
    let inside = tensors[8 * w as usize + 10];
    assert!((inside[0] - 25.0 * 1e-4).abs() < 1e-7, "{inside:?}");
    assert_eq!(inside[1], 0.0);
    assert_eq!(inside[2], 0.0);
    // An invalid sample gives its two neighbours no gradient: of the
    // window's columns 8 to 12, columns 10 and 12 read none beside an
    // invalid column 11, so three columns' worth is left.
    let mut valid = vec![true; (w * h) as usize];
    for r in 0..h as usize {
        valid[r * w as usize + 11] = false;
    }
    let cut = structure_tensors(&image, &valid, 5)[8 * w as usize + 10];
    assert!((cut[0] - 15.0 * 1e-4).abs() < 1e-7, "{cut:?}");
}

#[test]
fn significance_subtracts_the_threshold_from_each_eigenvalue() {
    let t = rotated(10.0, 3.0, 0.4);
    assert!(close(significant(t, 4.0), rotated(6.0, 0.0, 0.4), 1e-12));
    assert!(close(significant(t, 12.0), [0.0; 3], 1e-12));
    assert!(close(
        significant([5.0, 0.0, 5.0], 1.0),
        [4.0, 0.0, 4.0],
        1e-12
    ));
}

#[test]
fn the_floor_caps_the_information() {
    let f = 0.03;
    let strong = floored([1e9, 0.0, 1e9], f);
    assert!((strong[0] - 1.0 / (f * f)).abs() < 1e-3 * strong[0]);
    let weak = floored([2.0, 0.0, 0.5], f);
    assert!((weak[0] - 2.0 / (1.0 + f * f * 2.0)).abs() < 1e-12);
    assert!(close(floored([2.0, 0.0, 0.5], 0.0), [2.0, 0.0, 0.5], 1e-15));
}

/// Immerkaer's estimate reads the white noise on a tilted plane of grey,
/// whose slope the kernel cancels, and says nothing with too few samples
/// whose neighbourhood is valid.
#[test]
fn the_noise_estimate_reads_white_noise_on_a_slope() {
    const SIDE: usize = 128;
    const SD: f64 = 0.01;
    // Near-Gaussian noise: twelve uniform draws, less their mean.
    let mut seed = 0x2545_F491_4F6C_DD1D_u64;
    let mut uniform = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let data: Vec<f32> = (0..SIDE * SIDE)
        .map(|k| {
            let (x, y) = ((k % SIDE) as f64, (k / SIDE) as f64);
            let noise: f64 = (0..12).map(|_| uniform()).sum::<f64>() - 6.0;
            (0.2 + 0.003 * x + 0.002 * y + SD * noise) as f32
        })
        .collect();
    let image = GrayImage::new(SIDE as u32, SIDE as u32, data).unwrap();
    let sigma = immerkaer_sigma(&image, &vec![true; SIDE * SIDE]).expect("enough samples");
    assert!((sigma / SD - 1.0).abs() < 0.05, "{sigma}");
    // Only a ring of valid samples two wide: no full neighbourhood.
    let ring: Vec<bool> = (0..SIDE * SIDE)
        .map(|k| (k % SIDE) < 2 || (k / SIDE) < 2)
        .collect();
    assert_eq!(immerkaer_sigma(&image, &ring), None);
}
