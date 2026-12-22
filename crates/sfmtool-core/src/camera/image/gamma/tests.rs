// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::camera::image::{ImageU8, ImageU8Pyramid};

fn power(g: f64) -> Gamma {
    Gamma::power(g).unwrap()
}

/// Gammas over the whole range, with sRGB.
fn gammas() -> [Gamma; 8] {
    [
        Gamma::SRGB,
        power(1.0),
        power(1.001),
        power(1.8),
        power(2.0),
        power(2.2),
        power(2.8),
        power(3.0),
    ]
}

/// The one pixel four grey values reduce to.
fn reduced(values: [u8; 4], gamma: Gamma) -> u8 {
    let image = ImageU8::new(2, 2, 1, values.to_vec()).unwrap();
    image.downsample_2x(gamma).data()[0]
}

#[test]
fn a_black_and_white_checkerboard_is_half_the_light() {
    let mut checker = ImageU8::from_channels(16, 16, 3);
    for (i, pixel) in checker
        .data_mut()
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .enumerate()
    {
        pixel.fill(if (i % 16 + i / 16) % 2 == 0 { 0 } else { 255 });
    }
    // 255 (1/2)^(1/g), and 255 sRGB(1/2).
    for (gamma, half) in [
        (Gamma::SRGB, 188),
        (power(1.0), 128),
        (power(2.0), 180),
        (power(2.2), 186),
    ] {
        let pyramid = ImageU8Pyramid::build(&checker, 4, gamma).unwrap();
        assert_eq!(pyramid.num_levels(), 4);
        for level in 1..4 {
            assert!(
                pyramid.level(level).data().iter().all(|&v| v == half),
                "{gamma} level {level}: {:?}",
                pyramid.level(level).data()
            );
        }
    }
}

#[test]
fn a_constant_area_keeps_its_value_at_every_gamma() {
    for gamma in gammas() {
        for v in 0..=255 {
            assert_eq!(reduced([v; 4], gamma), v, "{gamma}");
        }
    }
}

/// Every pair of values, against the mean computed in `f64` and encoded by
/// the inverse of the transfer function: the code is the nearest, or, where
/// the exact value is too close to halfway for `f32` to tell, one of the two.
#[test]
fn a_mean_is_the_nearest_stored_value_to_the_mean_light() {
    let encode = |gamma: Gamma, light: f64| {
        255.0
            * match gamma.as_power() {
                Some(g) => light.powf(1.0 / g),
                None if light <= 0.040_45 / 12.92 => 12.92 * light,
                None => 1.055 * light.powf(1.0 / 2.4) - 0.055,
            }
    };
    let decode = |gamma: Gamma, v: u8| {
        let v = f64::from(v) / 255.0;
        match gamma.as_power() {
            Some(g) => v.powf(g),
            None if v <= 0.040_45 => v / 12.92,
            None => ((v + 0.055) / 1.055).powf(2.4),
        }
    };
    for gamma in gammas() {
        for a in 0..=255 {
            for b in a..=255 {
                let light = (3.0 * decode(gamma, a) + decode(gamma, b)) / 4.0;
                let exact = encode(gamma, light);
                let got = reduced([a, a, b, a], gamma);
                assert!(
                    (f64::from(got) - exact).abs() <= 0.5 + 1e-4,
                    "{gamma}: {a}, {a}, {b}, {a} gave {got}, and the light is stored as {exact}"
                );
            }
        }
    }
}

#[test]
fn a_gamma_of_1_is_the_rounded_mean_of_the_stored_values() {
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let v = [a, b, b ^ 0x55, a.wrapping_add(b)];
            let sum: u32 = v.iter().map(|&v| u32::from(v)).sum();
            assert_eq!(u32::from(reduced(v, power(1.0))), (sum + 2) / 4, "{v:?}");
        }
    }
}

/// Of 4 channels the last, alpha, is averaged as stored, and the first three
/// as a colour image's are; of any other number, all are light.
#[test]
fn alpha_is_averaged_as_stored() {
    for (channels, expected) in [
        (1, vec![188]),
        (3, vec![188; 3]),
        (4, vec![188, 188, 188, 128]),
        (6, vec![188; 6]),
    ] {
        let mut data = vec![0; channels];
        data.extend(vec![255; 2 * channels]);
        data.extend(vec![0; channels]);
        let image = ImageU8::new(2, 2, channels as u32, data).unwrap();
        assert_eq!(image.downsample_2x(Gamma::SRGB).data(), expected);
    }
}

#[test]
fn a_gamma_has_one_written_form() {
    for (gamma, written) in [
        (Gamma::SRGB, "sRGB"),
        (power(1.0), "1"),
        (power(2.0), "2"),
        (power(2.2), "2.2"),
        (power(2.25), "2.25"),
    ] {
        assert_eq!(gamma.to_string(), written);
        assert_eq!(Gamma::from_written(written), Some(gamma));
    }
    for other in ["srgb", "2.0", "2.20", "+2", "02", "3.5", "0.45", "NaN", ""] {
        assert_eq!(Gamma::from_written(other), None, "{other}");
    }
}

/// So a photograph turned or mirrored has its levels turned or mirrored.
#[test]
fn a_mean_does_not_depend_on_the_order_of_the_four() {
    for gamma in gammas() {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                let (c, d) = (b ^ 0x55, a.wrapping_add(b));
                let mean = reduced([a, b, c, d], gamma);
                for order in [[b, a, d, c], [c, a, d, b], [d, c, b, a], [a, c, b, d]] {
                    assert_eq!(reduced(order, gamma), mean, "{gamma}: {order:?}");
                }
            }
        }
    }
}
