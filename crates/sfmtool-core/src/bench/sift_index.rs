// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT index file of a reconstruction: where it is, and what says it is
//! still an index of the reconstruction as it stands; and [`SiftIndexRows`],
//! which of the index's rows is which of the reconstruction's images.
//!
//! `specs/gui/sift-index.md` is the design. The viewer and the paths that run
//! an op from Python and `sfm xform` both go by the two rules here, so an
//! index is stale for one exactly where it is for the other.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use sfmtool_archive_io::parse_hash_bytes;

use crate::features::kdforest::{ImageKeypoints, KdfError, LazyKdForestU8};
use crate::reconstruction::data::SfmrReconstruction;

/// What a reconstruction's index file is called, after the `.sfmr`'s own stem.
pub const SIFT_INDEX_FILE_SUFFIX: &str = "-sift-index.kdf";

/// Where the SIFT index of the reconstruction file `sfmr` is: the `.sfmr`'s
/// sibling, named after its stem, `<dir>/<stem>-sift-index.kdf`. `None` for a
/// path with no file name.
///
/// Beside the reconstruction rather than beside the features, because the
/// forest is a fact about a reconstruction: two reconstructions saved in one
/// directory have two indexes, and a reconstruction whose images span several
/// image directories has one index in one place.
pub fn sift_index_path(sfmr: &Path) -> Option<PathBuf> {
    let stem = sfmr.file_stem()?;
    let mut name = stem.to_os_string();
    name.push(SIFT_INDEX_FILE_SUFFIX);
    Some(sfmr.with_file_name(name))
}

/// Why `forest` is not an index of `recon` as it stands, or `None` when it is.
///
/// **Every discrepancy is stale, an index over a superset of the node's images
/// included.** A forest query returns its nearest descriptors across the whole
/// corpus: hits from images the node no longer has would be dropped after the
/// fact, and they would already have taken the places of hits from images it
/// does have, so the answer differs from the one an index over the node's own
/// images gives.
///
/// The three tests are in cost order, and the sentence names the first that
/// fails. The third reads the content hash out of each `.sift` file's metadata
/// and decodes no feature; it compares against the file **on disk** rather than
/// against hashes held in the reconstruction, because an `embedded_patches`
/// reconstruction carries image hashes and no `.sift` hashes, and because the
/// search reads its query keypoints from the `.sift` on disk, so the file on
/// disk is the thing the index has to agree with.
pub fn sift_index_staleness(
    forest: &LazyKdForestU8,
    recon: &SfmrReconstruction,
    path: &Path,
) -> Option<String> {
    let Some(table) = forest.image_table() else {
        return Some(format!(
            "{} carries no image table, so nothing says which photograph a hit came from.",
            path.display()
        ));
    };
    let images = &recon.image_set.images;
    if table.names.len() != images.len() {
        return Some(format!(
            "{} indexes {} images and this reconstruction has {}.",
            path.display(),
            table.names.len(),
            images.len()
        ));
    }
    for (index, (indexed, image)) in table.names.iter().zip(images.iter()).enumerate() {
        if indexed != &image.name {
            return Some(format!(
                "{} has {indexed:?} as image {index} and this reconstruction has {:?}; an \
                 index has to be over this reconstruction's own images, in its own order.",
                path.display(),
                image.name
            ));
        }
    }
    for (index, image) in images.iter().enumerate() {
        let recorded = table
            .sift_content_hashes
            .get(index)
            .copied()
            .unwrap_or([0u8; 16]);
        let sift = recon.sift_path_for_image(index);
        if !sift.is_file() {
            if recorded != [0u8; 16] {
                return Some(format!(
                    "{} has no .sift file now, and this index was built from one.",
                    image.name
                ));
            }
            continue;
        }
        let hash = match sfmtool_sift_format::read_sift_metadata(&sift) {
            Ok((_, _, hashes)) => parse_hash_bytes(&hashes.content_xxh128).ok(),
            Err(e) => {
                return Some(format!("Cannot read {}: {e}", sift.display()));
            }
        };
        let Some(hash) = hash else {
            return Some(format!(
                "{} records no readable content hash, so nothing says whether this index is \
                 over the features it holds now.",
                sift.display()
            ));
        };
        if recorded == [0u8; 16] {
            return Some(format!(
                "{} has a .sift file now, and this index was built without one.",
                image.name
            ));
        }
        if hash != recorded {
            return Some(format!(
                "The features of {} were extracted again after this index was built.",
                image.name
            ));
        }
    }
    None
}

/// Which row of a SIFT index's image table is which image of a reconstruction,
/// both ways.
///
/// A hit of the index names the image it is in by its row in the file's image
/// table, and a track names an image by its index in the reconstruction, so
/// whatever reads the index goes through this. It is made by image name
/// ([`SiftIndexRows::new`]), once, where the index is opened for the
/// reconstruction, and holds for as long as the reconstruction's image names
/// and their order do.
///
/// A row and an image need not have a counterpart. A row whose image the
/// reconstruction does not hold has no image, and what the index finds in it is
/// left out. An image the index has no row of has no row, and is searched from
/// as one with no features.
///
/// ```no_run
/// # use sfmtool_core::bench::{SiftIndexRows, SiftIndexSource};
/// # use sfmtool_core::features::kdforest::{ImageKeypoints, LazyKdForestU8};
/// # fn run(
/// #     forest: &LazyKdForestU8,
/// #     recon: &sfmtool_core::SfmrReconstruction,
/// #     keypoints: &[ImageKeypoints],
/// # ) {
/// let names: Vec<&str> = recon
///     .image_set
///     .images
///     .iter()
///     .map(|image| image.name.as_str())
///     .collect();
/// let rows = SiftIndexRows::new(forest, &names);
/// let index = SiftIndexSource { forest, rows: &rows, keypoints };
/// # let _ = index;
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiftIndexRows {
    /// Per row of the index's image table, the reconstruction's image.
    image_of_row: Vec<Option<u32>>,
    /// Per image of the reconstruction, its row.
    row_of_image: Vec<Option<u32>>,
}

impl SiftIndexRows {
    /// The rows of `forest` as the images named `image_names`, which are the
    /// reconstruction's in its order. A forest with no image table has no
    /// row, so no image has one.
    pub fn new<S: AsRef<str>>(forest: &LazyKdForestU8, image_names: &[S]) -> Self {
        let table = forest.image_table().map_or(&[][..], |table| &table.names);
        let row_by_name: HashMap<&str, u32> = (0..).zip(table).map(|(r, n)| (&**n, r)).collect();
        let mut image_of_row = vec![None; table.len()];
        let row_of_image = (0..)
            .zip(image_names)
            .map(|(image, name)| {
                let row = *row_by_name.get(name.as_ref())?;
                image_of_row[row as usize].get_or_insert(image);
                Some(row)
            })
            .collect();
        Self {
            image_of_row,
            row_of_image,
        }
    }

    /// The rows of `forest` as the images of a reconstruction that has the
    /// same images in the same order, for a caller that knows that and has no
    /// names to go by.
    pub fn in_order(forest: &LazyKdForestU8) -> Self {
        let rows = forest.image_count().unwrap_or(0) as u32;
        let each: Vec<Option<u32>> = (0..rows).map(Some).collect();
        Self {
            image_of_row: each.clone(),
            row_of_image: each,
        }
    }

    /// The reconstruction's image that `row` of the index is, or `None` for one
    /// the reconstruction does not hold and for a row past the table's end.
    pub fn image(&self, row: u32) -> Option<u32> {
        *self.image_of_row.get(row as usize)?
    }

    /// The row of the index that `image` of the reconstruction is, or `None`
    /// for one the index does not hold and for an image past the end.
    pub fn row(&self, image: u32) -> Option<u32> {
        *self.row_of_image.get(image as usize)?
    }

    /// How many images the rows are matched to: the count of the names they
    /// were made with, whether or not each has a row. Zero where none has one,
    /// so that a reader that compares this with its own image count refuses an
    /// index that has nothing of the reconstruction, as one with no image table
    /// has.
    pub(crate) fn image_count(&self) -> usize {
        if self.row_of_image.iter().any(Option::is_some) {
            self.row_of_image.len()
        } else {
            0
        }
    }
}

/// The `.sift` keypoints of every image of `recon`, in its order, as a
/// search of its SIFT index queries them
/// ([`SiftIndexSource::keypoints`](super::SiftIndexSource)). An image with no
/// `.sift` file has none, which is what an index that is not stale recorded
/// of it.
///
/// It reads no descriptor. On the 85 images of `dino_dog_toy` the reads take
/// about 20 ms of files the system has cached.
///
/// # Errors
///
/// A `.sift` file that is there and cannot be read.
pub fn read_sift_index_keypoints(
    recon: &SfmrReconstruction,
) -> Result<Vec<ImageKeypoints>, KdfError> {
    (0..recon.image_set.images.len())
        .map(|image| {
            let path = recon.sift_path_for_image(image);
            if path.is_file() {
                ImageKeypoints::read(&path)
            } else {
                Ok(ImageKeypoints::default())
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
