// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Shared argument readers for the patch-kernel bindings: parameter strings,
//! the per-patch view lists and reference views, and interleaved tiles.
//!
//! Numeric helpers do not belong here: the bindings take them from
//! `sfmtool_core::numeric`, so a binding and the kernel it wraps compute
//! the same number.

use std::collections::{HashMap, HashSet};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use sfmtool_core::patch::cloud::{PatchExtent, PatchNormal, ViewReduce};
use sfmtool_core::patch::normal_refine::{PatchWindow, Sampler, SamplerChoice};
use sfmtool_core::patch::pair_sharpness::PairMatching;
use sfmtool_core::patch::self_similarity::{InterleavedTile, InterleavedTileError};
use sfmtool_core::patch::{
    track_keypoints_from_reconstruction, track_views_from_reconstruction, PatchCloud,
};
use sfmtool_core::SfmrReconstruction;

/// The [`PairMatching`] a `matching` string names, `ratio` the factor of
/// `"blur_matched_above_ratio"`.
pub(crate) fn parse_matching(name: &str, ratio: f64) -> PyResult<PairMatching> {
    if !(ratio.is_finite() && ratio >= 1.0) {
        return Err(PyValueError::new_err(format!(
            "min_ellipse_ratio must be a finite number of at least 1, not {ratio}"
        )));
    }
    PairMatching::from_name(name, ratio).ok_or_else(|| {
        PyValueError::new_err(format!(
            "matching must be \"plain\", \"blur_matched\" or \"blur_matched_above_ratio\", \
             not {name:?}"
        ))
    })
}

/// Map a window name + sigma to the shared [`PatchWindow`] kernel.
pub(crate) fn parse_patch_window(window: &str, sigma: f64) -> PyResult<PatchWindow> {
    match window {
        "uniform" => Ok(PatchWindow::Uniform),
        "gaussian" => Ok(PatchWindow::Gaussian { sigma }),
        "gaussian_disk" => Ok(PatchWindow::GaussianDisk { sigma }),
        other => Err(PyValueError::new_err(format!(
            "unknown window: {other:?} (expected uniform|gaussian|gaussian_disk)"
        ))),
    }
}

/// Map a sampler name to the shared [`SamplerChoice`] the patch kernels
/// resample through: `per_view` is the sampler rule at its default threshold,
/// and the three sampler names render every view with that sampler. The
/// companion to [`parse_patch_window`]: every binding that takes a `window`
/// takes a `sampler` beside it.
pub(crate) fn parse_sampler(sampler: &str) -> PyResult<SamplerChoice> {
    match sampler {
        "per_view" => Ok(SamplerChoice::per_view()),
        "bilinear" => Ok(Sampler::Bilinear.into()),
        "bilinear_mip" => Ok(Sampler::BilinearMip.into()),
        "anisotropic" => Ok(Sampler::Anisotropic.into()),
        other => Err(PyValueError::new_err(format!(
            "unknown sampler: {other:?} (expected per_view|bilinear|bilinear_mip|anisotropic)"
        ))),
    }
}

pub(super) fn parse_reduce(s: &str) -> PyResult<ViewReduce> {
    match s {
        "min" => Ok(ViewReduce::Min),
        "max" => Ok(ViewReduce::Max),
        "median" => Ok(ViewReduce::Median),
        "mean" => Ok(ViewReduce::Mean),
        other => Err(PyValueError::new_err(format!(
            "unknown reduce: {other:?} (expected min|max|median|mean)"
        ))),
    }
}

/// Map the binding's `normal` policy string (+ neighbor count) to [`PatchNormal`].
/// Shared by [`crate::PyPatchCloud`]'s `from_reconstruction` and `from_tracks`
/// constructors.
pub(super) fn parse_normal(normal: &str, k_neighbors: usize) -> PyResult<PatchNormal> {
    match normal {
        "stored" => Ok(PatchNormal::Stored),
        "mean_viewing" | "mean" => Ok(PatchNormal::MeanViewing),
        "geometric" => Ok(PatchNormal::Geometric { k_neighbors }),
        other => Err(PyValueError::new_err(format!(
            "unknown normal policy: {other:?} (expected stored|mean_viewing|geometric)"
        ))),
    }
}

/// Map the binding's `extent` policy string (+ value and per-axis reduces) to
/// [`PatchExtent`]. Shared by [`crate::PyPatchCloud`]'s `from_reconstruction`
/// and `from_tracks` constructors.
pub(super) fn parse_extent(
    extent: &str,
    extent_value: f64,
    pixel_reduce: &str,
    feature_reduce: &str,
) -> PyResult<PatchExtent> {
    match extent {
        "fixed" => Ok(PatchExtent::Fixed(extent_value)),
        "relative_spacing" => Ok(PatchExtent::RelativeToSpacing(extent_value)),
        "pixel_radius" => Ok(PatchExtent::PixelRadius {
            radius_px: extent_value,
            across: parse_reduce(pixel_reduce)?,
        }),
        "feature_size" => Ok(PatchExtent::FeatureSize {
            factor: extent_value,
            across: parse_reduce(feature_reduce)?,
        }),
        other => Err(PyValueError::new_err(format!(
            "unknown extent policy: {other:?} \
             (expected fixed|relative_spacing|pixel_radius|feature_size)"
        ))),
    }
}

/// The per-patch view lists a patch-kernel binding hands its kernel, with the
/// stored keypoints parallel to them and the `point_indexes` selection.
pub(super) struct PatchViewLists {
    /// The image indexes of each patch's views, parallel to the cloud's patches.
    /// A patch that `point_indexes` excludes has an empty list, which makes its
    /// kernel result trivially empty.
    pub(super) views: Vec<Vec<u32>>,
    /// Each view's stored keypoint, parallel to `views`; `None` where the
    /// observation has none or the image is not one the point's track observes.
    /// Present only when asked for and the scene is a reconstruction.
    pub(super) keypoints: Option<Vec<Vec<Option<[f64; 2]>>>>,
    /// The `point_indexes` the caller selected, or `None` for every patch.
    pub(super) selected: Option<HashSet<u32>>,
}

/// Build each patch's view list: the point's track observations in a
/// reconstruction, or an empty list in a `CameraViews` scene; then the
/// caller's `map` (`point_index -> image indexes`, the keyword `map_name`)
/// replaces the lists of the points it names; then the patches `point_indexes`
/// excludes are cleared. With `with_keypoints`, a reconstruction's stored
/// keypoints come along, and a replaced list is re-keyed against the point's
/// own track: an image the track observes keeps that observation's keypoint,
/// any other image gets `None` and is anchored at its projection.
///
/// An image index in `map` past the scene's `n_images` is a `ValueError`,
/// refused here so the kernel never indexes its views out of bounds.
/// Duplicates are left for the kernel, which removes them.
pub(super) fn patch_view_lists(
    recon: Option<&SfmrReconstruction>,
    cloud: &PatchCloud,
    map: Option<&HashMap<u32, Vec<u32>>>,
    map_name: &str,
    point_indexes: Option<Vec<u32>>,
    n_images: u32,
    with_keypoints: bool,
) -> PyResult<PatchViewLists> {
    let mut views = match recon {
        Some(recon) => track_views_from_reconstruction(recon, cloud),
        None => vec![Vec::new(); cloud.len()],
    };
    let mut keypoints = match (with_keypoints, recon) {
        (true, Some(recon)) => Some(track_keypoints_from_reconstruction(recon, cloud)),
        _ => None,
    };
    if let Some(map) = map {
        for vs in map.values() {
            if let Some(&bad) = vs.iter().find(|&&i| i >= n_images) {
                return Err(PyValueError::new_err(format!(
                    "{map_name} contains image index {bad} out of range for this \
                     scene's {n_images} views"
                )));
            }
        }
        for (i, &pid) in cloud.point_indexes.iter().enumerate() {
            let Some(vs) = map.get(&pid) else { continue };
            if let Some(kps) = keypoints.as_mut() {
                let track = &views[i];
                let own = &kps[i];
                kps[i] = vs
                    .iter()
                    .map(|img| {
                        track
                            .iter()
                            .position(|t| t == img)
                            .and_then(|at| own.get(at).copied().flatten())
                    })
                    .collect();
            }
            views[i] = vs.clone();
        }
    }
    let selected: Option<HashSet<u32>> = point_indexes.map(|ids| ids.into_iter().collect());
    if let Some(keep) = &selected {
        for (i, &pid) in cloud.point_indexes.iter().enumerate() {
            if !keep.contains(&pid) {
                views[i].clear();
                if let Some(kps) = keypoints.as_mut() {
                    kps[i].clear();
                }
            }
        }
    }
    Ok(PatchViewLists {
        views,
        keypoints,
        selected,
    })
}

/// Each patch's reference observation as a position in its patch views, from the
/// caller's `reference_images` map (`point_index -> image index`). A point
/// absent from the map, mapped to `None` or `-1`, or whose image is not in its
/// patch views, gets `None`: the kernel's reference-view rule picks one from the
/// renders at the starting keypoints.
///
/// A point index the cloud does not have (a negative one included, which is
/// why the map is keyed `i64`), a negative image index other than
/// `-1`, or an image index past the scene's `n_images` is a `ValueError`, as
/// it is for `patch_keypoints`: such an entry is a caller's mistake (an
/// observation index passed for an image index, say), not a request for the
/// rule's pick.
pub(super) fn reference_positions(
    reference_images: Option<&std::collections::HashMap<i64, Option<i64>>>,
    point_indexes: &[u32],
    patch_views: &[Vec<u32>],
    n_images: u32,
) -> PyResult<Option<Vec<Option<usize>>>> {
    let Some(map) = reference_images else {
        return Ok(None);
    };
    let known: std::collections::HashSet<i64> =
        point_indexes.iter().map(|&p| i64::from(p)).collect();
    for (&pid, &image) in map {
        if !known.contains(&pid) {
            return Err(PyValueError::new_err(format!(
                "reference_images names point {pid}, which this patch cloud does not have"
            )));
        }
        match image {
            None | Some(-1) => {}
            Some(i) if i < 0 || i >= i64::from(n_images) => {
                return Err(PyValueError::new_err(format!(
                    "reference_images[{pid}] = {i} is not an image index of this \
                     scene's {n_images} images (or -1 for none)"
                )));
            }
            Some(_) => {}
        }
    }
    Ok(Some(
        point_indexes
            .iter()
            .zip(patch_views)
            .map(|(pid, views)| {
                let image = map.get(&i64::from(*pid)).copied().flatten()?;
                let image = u32::try_from(image).ok()?;
                views.iter().position(|&v| v == image)
            })
            .collect(),
    ))
}

/// Check an interleaved `(R, R, C)` tile's shape: square, at least 3 on a
/// side, and a channel count [`InterleavedTile`]'s rule reads. `what` names
/// the argument in the message.
pub(super) fn check_square_tile(
    what: &str,
    height: usize,
    width: usize,
    channels: usize,
) -> PyResult<()> {
    if height != width || width < 3 {
        return Err(PyValueError::new_err(format!(
            "{what} must be square and at least 3 x 3, got {height} x {width}"
        )));
    }
    InterleavedTile::channel_rule(channels).map_err(|e| tile_error(what, e))?;
    Ok(())
}

/// An interleaved `(R, R, C)` tile in grey levels as colour planes and data
/// flags, by [`InterleavedTile`]'s rule, its shape checked as
/// [`check_square_tile`] does. `valid`, one flag per sample, row-major, takes
/// samples out beside alpha.
pub(super) fn square_tile(
    what: &str,
    samples: &[f32],
    [height, width, channels]: [usize; 3],
    valid: Option<&[bool]>,
) -> PyResult<InterleavedTile> {
    check_square_tile(what, height, width, channels)?;
    InterleavedTile::new(samples, width, height, channels, valid).map_err(|e| tile_error(what, e))
}

/// An [`InterleavedTileError`] as a `ValueError` naming the argument.
fn tile_error(what: &str, e: InterleavedTileError) -> PyErr {
    PyValueError::new_err(format!("{what}: {e}"))
}
