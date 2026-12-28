// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The *Cameras* section's arithmetic, tested without an egui frame. What the
//! section draws is asserted a level up, in `colour_model_panel/tests.rs`.

use super::*;

/// The curves are sampled at the end of the range they were fitted on, which
/// is the last sample drawn solid, and keep their value past it.
#[test]
fn a_curve_is_sampled_at_the_end_of_its_range() {
    let vignetting = CameraVignetting {
        coefficients_rgb: [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3]],
        covered_radius: 0.5,
    };
    let curves = Curves::vignetting(&vignetting);
    assert_eq!((curves.at[0], *curves.at.last().unwrap()), (0.0, 1.0));
    assert!(curves.at.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(curves.at[curves.covered - 1], 0.5);
    let ends = |k: usize| [0, 1, 2].map(|line| curves.lines[line][k]);
    assert_eq!(ends(0), [0.0; 3]);
    assert_eq!(ends(curves.covered - 1), [-0.25, 0.0625, 0.0]);
    assert_eq!(ends(curves.at.len() - 1), [-0.25, 0.0625, 0.0]);

    // A covered level between two stored values is a sample of its own, and
    // one that is a stored value is not sampled twice.
    for (level, count) in [(200.5, 257), (200.0, 256), (255.0, 256)] {
        let curves = Curves::response(&CameraResponse {
            coefficient: -1.0,
            covered_level: level,
            calibrated: true,
        });
        assert_eq!(curves.at.len(), count, "{level}");
        assert_eq!(curves.at[curves.covered - 1], level);
        assert_eq!(curves.lines[0][128], 0.0);
        assert!(curves.lines[0][129] < 0.0);
    }

    // A radius past the corner leaves nothing to draw dotted.
    let far = Curves::vignetting(&CameraVignetting {
        covered_radius: 1.5,
        ..vignetting
    });
    assert_eq!(far.covered, far.at.len());
}

/// Names that would overlap are moved apart in the order of their heights and
/// stay on the plot; names far apart stay where they are.
#[test]
fn names_are_moved_apart_and_stay_on_the_plot() {
    let far = [70.0, 10.0, 40.0];
    assert_eq!(spread(&far, 11.0, 0.0, 96.0), far);
    assert_eq!(spread(&[50.0; 3], 11.0, 0.0, 96.0), [39.0, 50.0, 61.0]);
    assert_eq!(spread(&[2.0, 1.0, 3.0], 11.0, 0.0, 96.0), [11.0, 0.0, 22.0]);
    assert_eq!(spread(&[95.0; 3], 11.0, 0.0, 96.0), [74.0, 85.0, 96.0]);
}
