// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The key of a SIFT index: which images it holds features of, and which
//! features.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use serde::Serialize;
use sfmtool_archive_io::{canonical_json_bytes, compare_image_names, format_hash, parse_hash};
use sfmtool_sift_format::SiftError;
use xxhash_rust::xxh3::xxh3_128;

use super::build::{settle, Tally};
use super::{FoundSiftIndex, SiftIndexAbsent, SIFT_INDEX_DIR_NAME};
use crate::features::kdforest::{KdfError, KdfOpenOptions, LazyKdForestU8, KDF_FORMAT_VERSION};
use crate::progress::Progress;
use crate::reconstruction::data::SfmrReconstruction;

/// Names one SIFT index of a workspace, by the images it holds features of, the
/// content of their `.sift` files and the `.kdf` format version.
///
/// It is the XXH3-128 of a compact JSON record:
///
/// ```json
/// {"feature_prefix_dir":"features/sift-sfmtool-<hash>",
///  "images":[["frames/a.jpg","<content_xxh128>"],["frames/b.jpg","<content_xxh128>"]],
///  "kdf_version":4}
/// ```
///
/// `images` lists the images that have a `.sift` file, in the image name order
/// ([`compare_image_names`]), so two reconstructions with the same images in
/// another order have one key. An index is found by its key, so there is one
/// for exactly the features a reconstruction has or there is none, and none is
/// out of date.
///
/// It displays as 32 hexadecimal digits, the stem of the index's file name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SiftIndexKey(u128);

/// What the key is the hash of. The fields are in the order the JSON has them.
#[derive(Serialize)]
struct Record<'a> {
    feature_prefix_dir: &'a str,
    images: Vec<(&'a str, String)>,
    kdf_version: u32,
}

impl SiftIndexKey {
    /// The key of the images of `recon` that have a `.sift` file, or `None`
    /// when none has.
    ///
    /// It reads the metadata of each `.sift` file, in parallel, and decodes no
    /// feature. The content hash is read from the file on disk and not taken
    /// from the reconstruction, because an `embedded_patches` reconstruction
    /// holds none and because a search reads its query keypoints from the file
    /// on disk. `progress` counts the files and cancels the read.
    ///
    /// # Errors
    ///
    /// A `.sift` file that is there and cannot be read or records no readable
    /// content hash, by name, and a cancelled `progress`.
    pub fn of(
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Option<Self>, KdfError> {
        let sources = sift_sources(recon);
        if sources.is_empty() {
            return Ok(None);
        }
        let tally = Tally::new(progress, sources.len());
        let hashes: Vec<Result<Option<u128>, KdfError>> = sources
            .par_iter()
            .map(|(_, path)| {
                if progress.is_cancelled() {
                    return Ok(None);
                }
                let hash = content_hash(path)?;
                tally.one();
                Ok(Some(hash))
            })
            .collect();
        let hashes: Vec<u128> = settle(hashes, progress)?;
        let images = sources.iter().map(|(name, _)| *name).zip(hashes).collect();
        Ok(Some(Self::of_images(
            &recon.metadata.workspace.contents.feature_prefix_dir,
            images,
            KDF_FORMAT_VERSION,
        )))
    }

    /// The key to look for an index of `recon` by, or why there is none to look
    /// for: no image has a `.sift` file, or the workspace has no
    /// [`SIFT_INDEX_DIR_NAME`] directory. Where there is none it reads no
    /// `.sift` file and costs a stat per image at most.
    ///
    /// # Errors
    ///
    /// Those of [`Self::of`].
    pub fn to_look_for(
        recon: &SfmrReconstruction,
        progress: &Progress<'_>,
    ) -> Result<Result<Self, SiftIndexAbsent>, KdfError> {
        let has_file = |name: &str| recon.sift_path_for_image_name(name).is_file();
        if !(recon.image_set.images.iter()).any(|image| has_file(&image.name)) {
            return Ok(Err(SiftIndexAbsent::NoFeatures));
        }
        if !recon.workspace_dir.join(SIFT_INDEX_DIR_NAME).is_dir() {
            return Ok(Err(SiftIndexAbsent::NotBuilt));
        }
        Ok(Self::of(recon, progress)?.ok_or(SiftIndexAbsent::NoFeatures))
    }

    /// The index with this key in the workspace at `workspace_dir`, or `None`
    /// where it has none.
    ///
    /// The file is the one [`Self::index_path`] names. It is opened with
    /// `options`, without decoding a tree or a descriptor block. A file whose own contents give
    /// another key than its name ([`Self::of_index`]), such as a renamed one, is
    /// taken as missing, with a warning through `progress`.
    ///
    /// # Errors
    ///
    /// A file with this key's name that is damaged, by name.
    pub fn open_index(
        &self,
        workspace_dir: &Path,
        options: KdfOpenOptions,
        progress: &Progress<'_>,
    ) -> Result<Option<FoundSiftIndex>, KdfError> {
        let path = self.index_path(workspace_dir);
        if !path.is_file() {
            return Ok(None);
        }
        let forest = LazyKdForestU8::open(&path, options)?;
        if Self::of_index(&forest) != Some(*self) {
            crate::progress_warn!(
                progress,
                "{} is not the SIFT index its name says, so it is not used. A build replaces it.",
                path.display()
            );
            return Ok(None);
        }
        Ok(Some(FoundSiftIndex {
            path,
            key: *self,
            forest: Arc::new(forest),
        }))
    }

    /// The key an open index has by its own contents: the `feature_prefix_dir`,
    /// the image table and the format version the file records. A row with a
    /// zero content hash is an image that had no `.sift` file, and is left out.
    /// `None` for an index that records no `.sift` file.
    pub fn of_index(forest: &LazyKdForestU8) -> Option<Self> {
        let table = forest.image_table()?;
        let images: Vec<(&str, u128)> = table
            .names
            .iter()
            .zip(&table.sift_content_hashes)
            .map(|(name, hash)| (name.as_str(), u128::from_be_bytes(*hash)))
            .filter(|(_, hash)| *hash != 0)
            .collect();
        if images.is_empty() {
            return None;
        }
        Some(Self::of_images(
            &forest.workspace()?.contents.feature_prefix_dir,
            images,
            forest.format_version(),
        ))
    }

    /// The key of `images`, each a name and its `.sift` file's content hash, in
    /// any order.
    pub(crate) fn of_images(
        feature_prefix_dir: &str,
        mut images: Vec<(&str, u128)>,
        kdf_version: u32,
    ) -> Self {
        images.sort_by(|(a, _), (b, _)| compare_image_names(a, b));
        let record = Record {
            feature_prefix_dir,
            images: images
                .into_iter()
                .map(|(name, hash)| (name, format_hash(hash)))
                .collect(),
            kdf_version,
        };
        let json = canonical_json_bytes(&record).expect("strings and a number serialize");
        Self(xxh3_128(&json))
    }

    /// Where the index with this key is in the workspace at `workspace_dir`:
    /// `<workspace_dir>/.sfm-sift-indexes/<key>.kdf`.
    pub fn index_path(&self, workspace_dir: &Path) -> PathBuf {
        workspace_dir
            .join(SIFT_INDEX_DIR_NAME)
            .join(format!("{self}.kdf"))
    }
}

impl fmt::Display for SiftIndexKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&format_hash(self.0))
    }
}

/// The name and the `.sift` path of each image of `recon` that has a `.sift`
/// file, in the image name order, which is the order of an index's rows.
pub(super) fn sift_sources(recon: &SfmrReconstruction) -> Vec<(&str, PathBuf)> {
    let images = &recon.image_set.images;
    let mut sources: Vec<(&str, PathBuf)> = images
        .iter()
        .map(|image| {
            let path = recon.sift_path_for_image_name(&image.name);
            (image.name.as_str(), path)
        })
        .filter(|(_, path)| path.is_file())
        .collect();
    sources.sort_by(|(a, _), (b, _)| compare_image_names(a, b));
    sources
}

/// The content hash the `.sift` file at `path` records, read by
/// [`read_sift_content_hash`], its error naming the file.
fn content_hash(path: &Path) -> Result<u128, KdfError> {
    read_sift_content_hash(path).map_err(|e| match e {
        SiftError::Io(e) | SiftError::IoPath { source: e, .. } => KdfError::Io(e).in_file(path),
        // The reader's message names the file.
        other => KdfError::InvalidFormat(other.to_string()),
    })
}

/// The content hash the `.sift` file at `path` records, which is what a key
/// holds of the file. It reads the file's metadata and decodes no feature. An
/// error's message names the file.
pub(crate) fn read_sift_content_hash(path: &Path) -> Result<u128, SiftError> {
    let (_, _, hashes) = sfmtool_sift_format::read_sift_metadata(path)?;
    parse_hash(&hashes.content_xxh128)
        .map_err(|e| SiftError::InvalidFormat(format!("{}: content hash {e}", path.display())))
}
