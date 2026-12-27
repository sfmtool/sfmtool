// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT indexes of a workspace: how one is named ([`SiftIndexKey`]), found
//! ([`find_sift_index`]) and built ([`build_sift_index`]); and
//! [`SiftIndexRows`], which of an index's rows is which of a reconstruction's
//! images.
//!
//! `specs/gui/sift-index.md` is the design. The viewer and the paths that run
//! an op from Python and `sfm xform` all go by the rules here, so an index
//! that one of them builds is found by the others.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::expand_track_views::SiftIndexAbsent;
use crate::features::kdforest::{ImageKeypoints, KdfError, KdfOpenOptions, LazyKdForestU8};
use crate::progress::Progress;
use crate::reconstruction::data::SfmrReconstruction;

mod build;
mod key;

pub use build::{build_sift_index, BuildSiftIndexError, BuiltSiftIndex};
pub use key::SiftIndexKey;

/// The directory at a workspace's root that holds its SIFT indexes, each named
/// by its [`SiftIndexKey`]. It is a cache directory: deleting it, or any file
/// in it, costs a build.
pub const SIFT_INDEX_DIR_NAME: &str = ".sfm-sift-indexes";

/// A SIFT index [`find_sift_index`] opened.
pub struct FoundSiftIndex {
    /// The file.
    pub path: PathBuf,
    /// The key it was found by.
    pub key: SiftIndexKey,
    /// The file, open.
    pub forest: LazyKdForestU8,
}

/// The SIFT index of the images of `recon` that have a `.sift` file, or why
/// its workspace has none.
///
/// The file is the one [`SiftIndexKey::index_path`] names. It is opened
/// without decoding a tree or a descriptor block. A file whose own contents
/// give another key than its name ([`SiftIndexKey::of_index`]), such as a
/// renamed one, is taken as missing, with a warning through `progress`.
///
/// The key is computed only where the workspace has the directory, so in a
/// workspace without one this costs a stat per image at most. The key reads the
/// metadata of each `.sift` file, which `progress` counts.
///
/// ```no_run
/// use sfmtool_core::bench::{find_sift_index, SiftIndexAbsent};
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::SfmrReconstruction;
///
/// # fn run() -> Result<(), Box<dyn std::error::Error>> {
/// let recon = SfmrReconstruction::load("scene.sfmr".as_ref(), &Progress::none())?;
/// match find_sift_index(&recon, &Progress::none())? {
///     Ok(index) => println!("{} descriptors", index.forest.len()),
///     Err(SiftIndexAbsent::NotBuilt) => println!("not built yet"),
///     Err(SiftIndexAbsent::NoFeatures) => println!("nothing to build it from"),
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// A `.sift` file that cannot be read, since the key is not known without it;
/// an index file with this key's name that is damaged; and a cancelled
/// `progress`. Each names the file.
pub fn find_sift_index(
    recon: &SfmrReconstruction,
    progress: &Progress<'_>,
) -> Result<Result<FoundSiftIndex, SiftIndexAbsent>, KdfError> {
    let images = recon.image_set.images.len();
    if !(0..images).any(|image| recon.sift_path_for_image(image).is_file()) {
        return Ok(Err(SiftIndexAbsent::NoFeatures));
    }
    if !recon.workspace_dir.join(SIFT_INDEX_DIR_NAME).is_dir() {
        return Ok(Err(SiftIndexAbsent::NotBuilt));
    }
    let Some(key) = SiftIndexKey::of(recon, progress)? else {
        return Ok(Err(SiftIndexAbsent::NoFeatures));
    };
    let path = key.index_path(&recon.workspace_dir);
    if !path.is_file() {
        return Ok(Err(SiftIndexAbsent::NotBuilt));
    }
    let forest =
        LazyKdForestU8::open(&path, KdfOpenOptions::default()).map_err(|e| naming(&path, e))?;
    if SiftIndexKey::of_index(&forest) != Some(key) {
        crate::progress_warn!(
            progress,
            "{} is not the SIFT index its name says, so it is not used. A build replaces it.",
            path.display()
        );
        return Ok(Err(SiftIndexAbsent::NotBuilt));
    }
    Ok(Ok(FoundSiftIndex { path, key, forest }))
}

/// `error`, met reading the file at `path`, with the path in its message. It
/// stays the kind of error the reader gives; the kinds that hold no text of
/// their own become an [`KdfError::InvalidFormat`].
fn naming(path: &Path, error: KdfError) -> KdfError {
    match error {
        KdfError::Io(e) => KdfError::Io(std::io::Error::new(
            e.kind(),
            format!("{}: {e}", path.display()),
        )),
        KdfError::InvalidFormat(e) => KdfError::InvalidFormat(format!("{}: {e}", path.display())),
        KdfError::ShapeMismatch(e) => KdfError::ShapeMismatch(format!("{}: {e}", path.display())),
        KdfError::Integrity(e) => KdfError::Integrity(format!("{}: {e}", path.display())),
        KdfError::ResourceLimit(e) => KdfError::ResourceLimit(format!("{}: {e}", path.display())),
        KdfError::Zip(_) | KdfError::Json(_) | KdfError::ScalarType { .. } => {
            KdfError::InvalidFormat(format!("{}: {error}", path.display()))
        }
        other => other,
    }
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
/// `.sift` file has none, and no row in the index.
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
