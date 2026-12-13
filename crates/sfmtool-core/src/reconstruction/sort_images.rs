// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Put a reconstruction's images in the image name order.
//!
//! `specs/core/reconstruction/sort-images.md` is the design.
//! [`sort_images_by_name`] reorders the image table so that its names are in
//! the order [`sfmtool_archive_io::compare_image_names`] defines, every
//! per-image column and every image index moving with its image, and returns
//! where each image went. [`images_in_name_order`] answers whether there is
//! anything to do without building a value.

use std::fmt;

use sfmtool_archive_io::image_name_order;

use super::{ImageSet, SfmrReconstruction};

/// Why [`sort_images_by_name`] produced nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SortImagesError {
    /// The reconstruction groups its images into rig frames, and a frame's
    /// images would have to stay together.
    Rig,
}

impl fmt::Display for SortImagesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SortImagesError::Rig => write!(
                f,
                "the reconstruction groups its images into rig frames, and its images cannot \
                 be sorted by name: a rig frame's images have to stay together"
            ),
        }
    }
}

impl std::error::Error for SortImagesError {}

/// What [`sort_images_by_name`] returns: the reconstruction with its images in
/// the image name order, and where each image went.
#[derive(Clone)]
pub struct SortedImages {
    /// The reconstruction with its image table in the image name order.
    pub reconstruction: SfmrReconstruction,
    /// Where each image went: entry `i` is the new index of the image that
    /// was image `i`. The identity when the images were in order already.
    pub new_indexes: Vec<u32>,
}

impl SortedImages {
    /// How many images took a new index; `0` when the images were in order
    /// already.
    pub fn moved(&self) -> usize {
        self.new_indexes
            .iter()
            .enumerate()
            .filter(|&(old, &new)| old != new as usize)
            .count()
    }
}

/// Whether the images of `image_set` are in the image name order, so that
/// [`sort_images_by_name`] would move none of them.
///
/// Compares each name with the next, so it builds nothing and is cheap enough
/// to ask every frame a menu is open.
pub fn images_in_name_order(image_set: &ImageSet) -> bool {
    image_set
        .images
        .windows(2)
        .all(|pair| sfmtool_archive_io::compare_image_names(&pair[0].name, &pair[1].name).is_le())
}

/// `recon` with its images in the image name order
/// ([`sfmtool_archive_io::compare_image_names`]), the order every code path
/// that sorts image names puts them in.
///
/// Every per-image column moves with its image: the pose, the camera index,
/// the intrinsic adjustment, the readings, the image file or `.sift` hashes,
/// the thumbnail, the depth statistics and the histogram. Every image index
/// is renumbered: each observation's image, so each track is again sorted by
/// image, with every per-observation column (keypoints, feature indexes,
/// confidence, readings, patch visibility bits) and each point's reference
/// observation following their observation; the image each point constraint
/// is measured from; each distance measurement's endpoints; and the
/// feature-to-point maps. No point moves, so point indexes and the measurement
/// rows keep their places. The reorder is
/// [`SfmrReconstruction::subset_by_image_indices`] keeping every image and
/// every point.
///
/// Images already in order return `recon` unchanged, with its content hashes,
/// and the identity in [`SortedImages::new_indexes`]. A sorted value carries no
/// content hash, since its columns are no longer the file's.
///
/// # Errors
///
/// [`SortImagesError::Rig`] for a value with rig frames, in order or not.
///
/// # Example
///
/// ```
/// use sfmtool_core::reconstruction::sort_images::{images_in_name_order, sort_images_by_name};
/// use sfmtool_core::SfmrReconstruction;
///
/// let recon = SfmrReconstruction::demo(4);
/// let reversed = recon.subset_by_image_indices(&[3, 2, 1, 0], false).unwrap();
/// assert!(!images_in_name_order(&reversed.image_set));
/// let sorted = sort_images_by_name(&reversed).unwrap();
/// assert_eq!(sorted.new_indexes, [3, 2, 1, 0]);
/// assert!(images_in_name_order(&sorted.reconstruction.image_set));
/// ```
pub fn sort_images_by_name(recon: &SfmrReconstruction) -> Result<SortedImages, SortImagesError> {
    if recon.image_set.rig_frame_data.is_some() {
        return Err(SortImagesError::Rig);
    }
    let names: Vec<&str> = recon
        .image_set
        .images
        .iter()
        .map(|image| image.name.as_str())
        .collect();
    let order = image_name_order(&names);
    let mut new_indexes = vec![0u32; order.len()];
    for (new, &old) in order.iter().enumerate() {
        new_indexes[old] = new as u32;
    }
    if order.iter().enumerate().all(|(new, &old)| new == old) {
        return Ok(SortedImages {
            reconstruction: recon.clone(),
            new_indexes,
        });
    }
    let order: Vec<u32> = order.into_iter().map(|old| old as u32).collect();
    let reconstruction = recon
        .subset_by_image_indices(&order, false)
        .expect("a permutation of the images is in bounds and repeats none");
    Ok(SortedImages {
        reconstruction,
        new_indexes,
    })
}

#[cfg(test)]
mod tests;
