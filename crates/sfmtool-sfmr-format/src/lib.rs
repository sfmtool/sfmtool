// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `.sfmr` file format reading and writing.
//!
//! The `.sfmr` format is sfmtool's native reconstruction file format.
//! It stores SfM reconstructions as ZIP archives with zstandard-compressed
//! columnar binary data and JSON metadata.
//!
//! See `specs/formats/sfmr-file-format.md` for the specification.

#[cfg(not(target_endian = "little"))]
compile_error!(
    "sfmtool-sfmr-format requires a little-endian target (binary arrays are stored as little-endian)"
);

mod annotations;
mod colour_model;
mod depth_stats;
mod entries;
mod float16;
mod image_readings;
mod label;
mod observation_readings;
mod patch_normals;
mod patch_parents;
mod patch_surface;
mod read;
mod tied_entries;
mod types;
mod verify;
mod view_direction_terms;
mod write;

pub use annotations::distance::{
    validate_distance_annotations, DistanceAnnotationRow, DistanceAnnotationsData,
    DistanceAnnotationsMetadata, DistanceEndpoint, LengthUnit, ABSENT_ENDPOINT_IMAGE,
    LENGTH_UNIT_CM, LENGTH_UNIT_FT, LENGTH_UNIT_IN, LENGTH_UNIT_M, LENGTH_UNIT_MM,
};
pub use annotations::{
    validate_annotations, validate_edge_annotations, AnnotationsData, EdgeAnnotationRow,
    EdgeAnnotationsData, EdgeAnnotationsMetadata, EdgeVertex, EDGE_MIN_VERTEX_COUNT,
    EDGE_TANGENT_LENGTH_TOLERANCE,
};
pub use colour_model::{
    colour_response_is_increasing, colour_response_light, colour_response_log2_gain,
    colour_srgb_decode, validate_colour_model, ColourCalibrationRecord, ColourImageStatus,
    ColourModelColumns, ColourResponseStatus, ColourTestNullSource, StoredColourCalibrationOptions,
    StoredColourTest, StoredColourTestOptions, ViewDirectionTermFigures,
    COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE, COLOUR_MODEL_APPLIED_TO_NAMES, COLOUR_MODEL_APPLY,
    COLOUR_MODEL_CHANNEL_OFFSETS, COLOUR_MODEL_CLIPPED, COLOUR_MODEL_DECODE, COLOUR_MODEL_EXPOSURE,
    COLOUR_MODEL_NAN, COLOUR_MODEL_RECENTRING, COLOUR_MODEL_RESPONSE, COLOUR_MODEL_VIGNETTING,
    COLOUR_RESPONSE_START_LEVEL,
};
pub use depth_stats::{compute_depth_statistics, DepthStatsResult};
pub use image_readings::{validate_image_readings, ImageReadingColumns};
pub use label::{validate_stored_label, StoredLabelError, STORED_LABEL_MAX_CHARACTERS};
pub use observation_readings::{
    ObservationReading, ObservationReadingColumns, ObservationReadingOptions, ReadingSampler,
    ReadingWindow, HAS_OBSERVATION_READINGS, OBSERVATION_READING_OPTIONS,
};
pub use patch_normals::{patch_frame_is_stored, patch_normal};
pub use patch_parents::{point_has_patch, validate_patch_parents, NO_PATCH_PARENT};
pub use patch_surface::{
    centre_texels, decode_patch_height, default_visibility_row, encode_patch_height,
    pack_visibility_bits, point_has_patch_surface, points_with_a_patch_surface,
    unpack_visibility_bits, validate_patch_surface, visibility_row_bytes, PatchSurfaceColumns,
    PatchSurfaceContext, PatchSurfaceStatus, PATCH_HEIGHT_CODING_EXCLUDED,
    PATCH_HEIGHT_CODING_EXCLUDED_CODE, PATCH_HEIGHT_CODING_FORMULA, PATCH_HEIGHT_CODING_UNIT,
    PATCH_HEIGHT_EXCLUDED, PATCH_VISIBILITY_CODING_BIT_INDEX, PATCH_VISIBILITY_CODING_BIT_ORDER,
    PATCH_VISIBILITY_CODING_MEANING, PATCH_VISIBILITY_CODING_PADDING,
};
pub use read::{
    read_sfmr, read_sfmr_content_hash, read_sfmr_image_names, read_sfmr_metadata,
    resolve_workspace_dir,
};
pub use types::*;
pub use verify::verify_sfmr;
pub use view_direction_terms::{
    validate_view_direction_terms, ViewDirectionStatus, ViewDirectionTermColumns,
    ViewDirectionTermContext,
};
pub use write::{
    content_hash_of, ensure_tracks_sorted, is_missing_normal, write_sfmr, write_sfmr_with_options,
    WriteOptions,
};

#[cfg(test)]
mod tests;
