// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `.sift` file format reading, writing, and verification.
//!
//! The `.sift` format stores SIFT feature descriptors extracted from images.
//! It is a ZIP archive with zstandard-compressed JSON metadata and binary
//! feature arrays (positions_xy, affine_shapes, descriptors, thumbnail_y_x_rgb).
//!
//! See `specs/formats/sift-file-format.md` for the specification.
//!
//! The functions that read, write or verify a whole file ([`read_sift`],
//! [`read_sift_partial`], [`read_sift_features`],
//! [`read_sift_positions_descriptors`], [`write_sift`] and [`verify_sift`])
//! take a `&Progress`, count the entries they handle in it and stop between
//! entries when it is cancelled. The readers of a file's metadata, thumbnail,
//! positions or keypoints read the small entries only, at most 24 bytes a
//! feature, and take none.

#[cfg(not(target_endian = "little"))]
compile_error!(
    "sfmtool-sift-format requires a little-endian target (binary arrays are stored as little-endian)"
);

mod read;
mod types;
mod verify;
mod write;

pub use read::{
    read_sift, read_sift_features, read_sift_keypoints, read_sift_metadata, read_sift_partial,
    read_sift_positions, read_sift_positions_descriptors, read_sift_thumbnail, SiftKeypoints,
    SiftPositionsDescriptors, SiftThumbnail,
};
pub use types::*;
pub use verify::verify_sift;
pub use write::{validate_image_to_gray, validate_sift_data, write_sift};

#[cfg(test)]
mod tests;
