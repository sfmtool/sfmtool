// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT index file of a reconstruction: where it is, and what says it is
//! still an index of the reconstruction as it stands.
//!
//! `specs/gui/sift-index.md` is the design. The viewer and the paths that run
//! an op from Python and `sfm xform` both go by the two rules here, so an
//! index is stale for one exactly where it is for the other.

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
