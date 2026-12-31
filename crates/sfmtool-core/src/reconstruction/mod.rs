// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! SfM reconstruction: the [`SfmrReconstruction`] data type plus per-point
//! operations (triangulation, filtering, correspondence).

pub mod add_image_to_tracks;
pub mod add_images;
pub(crate) mod bulk_point_order;
pub mod bundle_adjust;
pub mod colour_model;
pub(crate) mod data;
pub mod drop_image_adjustments;
mod edit;
pub mod edited;
mod embed;
pub mod image_adjustment_statistics;
mod image_file_hashes;
pub mod image_readings;
pub mod inconsistent_colour;
pub mod measurement_endpoint;
pub mod measurement_scale;
pub mod minimal;
pub mod move_camera;
pub mod outermost_keypoint;
mod patch_surfaces;
pub mod point_correspondence;
pub mod point_subset;
pub mod prune_covered;
pub mod repeat_observations;
pub mod sort_images;
pub mod switch_camera_model;
pub mod thumbnail;
pub mod triangulation;

pub use bundle_adjust::{
    bundle_adjust, BundleAdjustError, BundleAdjustOptions, BundleAdjustPasses, BundleAdjustReport,
    CameraAdjustment,
};

pub use edit::{AnnotationSubsetReport, DistanceSubsetReport, EdgeSubsetReport};
pub use patch_surfaces::DroppedSurfaces;

pub use move_camera::{move_camera, MoveCameraError, MoveCameraReport, ReprojectionSample};

pub use prune_covered::{
    prune_covered_observations, prune_covered_preconditions, PruneCoveredBand, PruneCoveredError,
    PruneCoveredOptions, PruneCoveredReport,
};

pub use point_subset::{
    default_min_observations_per_image, PointOrder, PointSubset, PointSubsetError,
    PointSubsetOptions, PointSubsetReport, DEFAULT_MIN_OBSERVATIONS_PER_IMAGE,
};

pub use repeat_observations::RepeatObservationsReport;

pub use triangulation::retriangulate::{
    retriangulate_points, DisagreeingObservation, GeometryChange, RetriangulateError,
    RetriangulateOptions, RetriangulateOutcome, RetriangulateReport, RetriangulateWhich,
    RetriangulatedPoint,
};

pub(crate) use data::{mirrored_patch_codes, ray_box_entry, MARCH_BOX_PADDING};

pub use edited::{
    EditError, EditedReconstruction, PointMap, PointRecord, PointView, RecordObservation, RowMap,
};

pub use data::{
    carry_patch_surface_rows, carry_view_direction_term, carry_visibility_row, march_patch_surface,
    observation_reading_options, patch_bitmap_is_stored, patch_frame_is_stored,
    unit_quaternion_preserving, view_direction_in_patch_frame, view_direction_term_bounds,
    view_direction_term_mean_stops, view_direction_term_range_stops,
    view_direction_term_size_stops, view_direction_term_stops, view_direction_term_values,
    DemoScene, DemoSceneError, DemoSceneOptions, ImageSet, ObservationReading,
    ObservationReadingOptions, ObservationReadings, ObservationSource, OldPatchRows,
    PatchFrameEdit, PatchSurfaceCarry, PatchSurfaceHeights, PerImageAdjustments, Point3D,
    PointConstraintColumns, PointSet, PointSetRowError, ReadingSampler, ReadingWindow,
    ReconstructionError, SfmrImage, SfmrReconstruction, SiftKeypointFill, StoredPatchFrame,
    TrackObservation, ViewDirectionTermBounds, ViewDirectionTermValue, PATCH_SURFACE_KEEP_TEXELS,
    PATCH_SURFACE_MIN_RESAMPLED_SHARE,
};
