// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! SfM reconstruction: the [`SfmrReconstruction`] data type plus per-point
//! operations (triangulation, filtering, correspondence).

pub mod add_image_to_tracks;
pub(crate) mod bulk_point_order;
pub mod bundle_adjust;
pub(crate) mod data;
pub mod drop_image_adjustments;
mod edit;
pub mod edited;
mod embed;
pub mod image_adjustment_statistics;
mod image_file_hashes;
pub mod image_readings;
pub mod measurement_endpoint;
pub mod measurement_scale;
pub mod minimal;
pub mod move_camera;
pub mod outermost_keypoint;
pub mod patch_file;
mod patch_surfaces;
pub mod point_correspondence;
pub mod prune_covered;
pub mod repeat_observations;
pub mod switch_camera_model;
pub mod thumbnail;
pub mod triangulation;

pub use bundle_adjust::{
    bundle_adjust, BundleAdjustError, BundleAdjustOptions, BundleAdjustReport, CameraAdjustment,
};

pub use patch_surfaces::DroppedSurfaces;

pub use move_camera::{move_camera, MoveCameraError, MoveCameraReport, ReprojectionSample};

pub use prune_covered::{
    prune_covered_observations, PruneCoveredBand, PruneCoveredError, PruneCoveredOptions,
    PruneCoveredReport,
};

pub use repeat_observations::RepeatObservationsReport;

pub use triangulation::retriangulate::{
    retriangulate_points, GeometryChange, RetriangulateError, RetriangulateOptions,
    RetriangulateOutcome, RetriangulateReport, RetriangulateWhich, RetriangulatedPoint,
};

pub(crate) use data::{march_patch_surface_f64, mirrored_patch_codes, MARCH_BOX_PADDING};

pub use edited::{
    EditError, EditedReconstruction, PointMap, PointRecord, PointView, RecordObservation, RowMap,
};

pub use data::{
    carry_patch_surface_rows, carry_visibility_row, march_patch_surface,
    observation_reading_options, patch_bitmap_is_stored, patch_frame_is_stored,
    unit_quaternion_preserving, DemoScene, DemoSceneError, DemoSceneOptions, ImageSet,
    ObservationReading, ObservationReadingOptions, ObservationReadings, ObservationSource,
    OldPatchRows, PatchFrameEdit, PatchSurfaceCarry, PatchSurfaceHeights, PerImageAdjustments,
    Point3D, PointConstraintColumns, PointSet, ReadingSampler, ReadingWindow, ReconstructionError,
    SfmrImage, SfmrReconstruction, SiftKeypointFill, StoredPatchFrame, TrackObservation,
    PATCH_SURFACE_KEEP_TEXELS, PATCH_SURFACE_MIN_RESAMPLED_SHARE,
};
