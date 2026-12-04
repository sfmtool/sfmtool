// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `.sfmr-patch.json` file format reading, writing, and verification.
//!
//! A `.sfmr-patch.json` file holds one point of a reconstruction and its
//! patch: the point's position and colour, its patch frame, its patch surface
//! and stored bitmap where it has them, and for each photograph that sees it
//! the image name, the keypoint, the camera centre, the visibility bits and
//! the photograph pixel each texel lands on. It is a JSON text laid out for a
//! person to read.
//!
//! See `specs/formats/sfmr-patch-file-format.md` for the specification.

mod json;
mod read;
mod types;
mod verify;
mod write;

pub use read::{parse_sfmr_patch, read_sfmr_patch, read_sfmr_patch_metadata};
pub use types::*;
pub use verify::verify_sfmr_patch;
pub use write::{sfmr_patch_to_string, write_sfmr_patch};

#[cfg(test)]
mod tests;
