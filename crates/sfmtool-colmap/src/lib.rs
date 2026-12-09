// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! COLMAP format interop for sfmr reconstructions.
//!
//! This crate handles reading and writing COLMAP formats (binary reconstruction
//! files, SQLite databases) with the conventions and transformations needed for
//! sfmr interop (0-based indexing, images in the image name order, named camera
//! parameters, etc.). See `specs/formats/colmap-interop.md`.

pub mod colmap_db;
pub mod colmap_io;
