// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Camera model: SfM camera intrinsics, distortion, frustum / epipolar geometry,
//! rectification, image warping, the per-view choice of sampler ([`sampler`]),
//! the image containers it reads and writes
//! ([`image`]), the derived quantities a set of intrinsics
//! implies ([`report`]), a byte-bounded cache of decoded photographs' tiles
//! ([`PhotographCache`]), the mip level files a large photograph's levels
//! are stored in ([`mipmap`]), plus a 3D-viewport [`Camera`] for orbit-style
//! navigation in `sfm-explorer`.

pub mod distortion;
pub mod epipolar;
pub mod frustum;
pub mod image;
pub mod intrinsics;
pub mod mipmap;
pub mod photograph_cache;
pub mod photograph_read_totals;
pub mod rectification;
pub mod refit_intrinsics;
pub mod remap;
pub mod report;
pub mod sampler;
pub mod tiled_photograph;
pub mod viewport;
pub mod warp_map;

pub use distortion::PixelJacobian;
pub use image::Gamma;
pub use intrinsics::{
    CameraIntrinsics, CameraIntrinsicsError, CameraModel, CameraParameterError,
    ImageIntrinsicsList, IntrinsicAdjustment, RollingShutter, RollingShutterScanlines,
    FIXED_ARITY_CAMERA_MODELS,
};
pub use mipmap::{
    build_mipmaps, check_mipmap, photograph_layout, region_layout, BuiltMipmap, ExpectedMipLevel,
    MipLevelFile, MipLevelRecord, MipmapError, MipmapLocation, MipmapOptions, MipmapSource,
    NotRegionReadable, PyramidLayout, RegionLayout, MAX_JPEG_SIDE, MIPMAP_DIR_NAME,
    PHOTOGRAPH_TILE_SIZE,
};
pub use photograph_cache::{
    BuildReservation, CoarsestLevel, GetError, GetManyTally, MipmapBuildReport, PeekedLayout,
    PeekedPhotograph, PeekedTile, PhotographCache, PhotographCacheOptions, PhotographCacheStats,
    PhotographLayout, TileError, TryDecode, COARSEST_PUBLISHED,
};
pub use photograph_read_totals::{report_photograph_reads, PhotographReadTotals};
pub use tiled_photograph::{PhotographReadError, PhotographTile, TileKey, TiledPhotograph};
pub use viewport::Camera;
pub use warp_map::{WarpMap, WarpMapError};
