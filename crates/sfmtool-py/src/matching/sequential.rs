// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Python binding for the image pairs sequential matching matches.

use pyo3::prelude::*;

use sfmtool_core::features::feature_match::{sequential_image_pairs, SequentialPairsOptions};

/// The image pairs sequential matching matches, over `frames` in sequence
/// order, each frame a list of the indexes of its images (one image for a
/// frame of no rig, one per sensor for a rig frame).
///
/// Every two images of one frame are a pair, and every image of frame `i`
/// pairs with every image of frame `i + k`, for `k` in `1..overlap`
/// inclusive, or in `1, 2, 4, …, 2**(overlap - 1)` with `quadratic_overlap`,
/// while `i + k` is a frame. These are the pairs COLMAP's sequential pairing
/// makes from the same frame order. Returns `(a, b)` tuples, `a` from the
/// earlier frame.
///
/// Raises:
///     OverflowError: ``overlap`` or an image index is negative.
#[pyfunction]
#[pyo3(name = "sequential_image_pairs")]
#[pyo3(signature = (frames, overlap, quadratic_overlap))]
pub fn sequential_image_pairs_py(
    frames: Vec<Vec<usize>>,
    overlap: usize,
    quadratic_overlap: bool,
) -> Vec<(usize, usize)> {
    sequential_image_pairs(
        &frames,
        &SequentialPairsOptions {
            overlap,
            quadratic_overlap,
        },
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sequential_image_pairs_py, m)?)?;
    Ok(())
}
