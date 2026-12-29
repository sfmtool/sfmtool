// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where one observation of a point sits in its image: the one reading of it
//! that MCP's `get_point` reports, Image Detail's `point` target centres and
//! the 3D view's track rays are cast through.
//!
//! The reconstruction's inline keypoint comes first, as the `.sfmr` format
//! states (`specs/formats/sfmr-file-format.md`, `tracks/keypoints_xy`), and the
//! `.sift` feature the observation names only where the reconstruction carries
//! no such column: a version 16 `sift_files` file written without it, opened
//! while its `.sift` files could not be read.

use std::collections::HashMap;

use sfmtool_core::progress::Progress;
use sfmtool_core::{EditedReconstruction, PointView};

use super::{ensure_sift_cached, no_sift_features, CachedSiftFeatures};
use crate::scene::{ImageRef, PointRef};

/// Read into `cache` the `.sift` features [`observation_xy`] needs for the
/// track of `point`, a point of `edited`.
///
/// Reads nothing where the reconstruction carries its keypoints, nor for an
/// image whose features are cached already.
pub(crate) fn cache_track_sift(
    cache: &mut HashMap<ImageRef, CachedSiftFeatures>,
    edited: &EditedReconstruction,
    point: PointRef,
    progress: &Progress<'_>,
) {
    if edited.has_keypoints() || !edited.has_feature_indexes() {
        return;
    }
    let recon = &*edited.base;
    for image in edited.track_image_indices(point.point) {
        let read_count = recon.point_set.max_track_feature_index[image] as usize + 1;
        ensure_sift_cached(
            cache,
            recon,
            ImageRef::new(point.recon, image),
            read_count,
            progress,
        );
    }
}

/// The pixel observation `k` of `point` sits at, in its image's own pixels.
/// `view` is `point` read out of `edited`.
///
/// The caller has filled `cache` with [`cache_track_sift`]. The error is the
/// sentence that says why there is no pixel.
pub(crate) fn observation_xy(
    cache: &HashMap<ImageRef, CachedSiftFeatures>,
    edited: &EditedReconstruction,
    point: PointRef,
    view: &PointView<'_>,
    k: usize,
) -> Result<[f32; 2], String> {
    if let Some(xy) = view.keypoint_xy(k) {
        return Ok(xy);
    }
    let index = view.observations()[k].image_index as usize;
    let name = &edited.base.image_set.images[index].name;
    let Some(features) = view.feature_indexes() else {
        return Err(format!(
            "The reconstruction holds no keypoint for its observation in {name}."
        ));
    };
    let image = ImageRef::new(point.recon, index);
    let feature = features[k];
    // An entry of an earlier, shorter read says nothing of a feature past what
    // that read asked for: the longer read failed.
    let Some(cached) = cache
        .get(&image)
        .filter(|c| c.other_extraction.is_none() && (feature as usize) < c.read_count)
    else {
        return Err(no_sift_features(cache, image, name));
    };
    cached
        .positions_xy
        .get(feature as usize)
        .copied()
        .ok_or_else(|| format!("The .sift file of {name} holds no feature {feature}."))
}
