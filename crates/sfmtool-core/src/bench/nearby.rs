// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Finding the tracks near a pixel, [`find_nearby_tracks`], and its building
//! blocks: reading the pixel's patch along its ray, the far-field sweep built
//! on that read, the distance range a set of sightings allows along the
//! pixel's ray, the matching sources that find candidate tracks near the
//! pixel, and the depth layers that group and rank what they find.
//!
//! `specs/core/bench/nearby-tracks.md` is the design of the combined
//! operation, and `specs/core/bench/far-field-sweep.md`,
//! `specs/core/bench/distance-range.md`,
//! `specs/core/bench/nearby-sources.md` and
//! `specs/core/bench/depth-layers.md` the design of the pieces. Like
//! the rest of [`super`], nothing here writes the reconstruction: the sweep
//! reads the photographs and fits bench tracks, the sources read the
//! reconstruction and its index files, and each returns what it found.
//!
//! The photographs are read in grey, blurred ([`blurred_grey`]), each patch
//! read making grey only the rectangle of level 0 it samples, read through
//! the region pool the caller made for the call.

mod candidate;
mod clusters;
mod constellation;
mod far_field;
mod find;
mod grey;
mod guided;
mod layers;
mod patch_read;
mod points;
mod range;
mod triangulate;

#[cfg(test)]
mod find_tests;
#[cfg(test)]
mod layer_tests;
#[cfg(test)]
mod region_read_tests;
#[cfg(test)]
mod source_tests;
#[cfg(test)]
mod tests;

pub use candidate::{NearbyCandidate, NearbySource, NearbySourceError};
pub use clusters::{nearby_cluster_tracks, ClusterMembers, ClusterTracksOptions};
pub use constellation::{constellation_seeds, ConstellationAt, ConstellationSeedOptions};
pub use far_field::{
    far_field_sweep, FarFieldError, FarFieldGrouping, FarFieldMetrics, FarFieldOptions,
    FarFieldReading, FarFieldSweep, Refit, WideAmong,
};
pub use find::{
    find_nearby_tracks, nearby_group_label, nearby_track_label, BenchTrackOptions, FarFieldRun,
    FarFieldTrigger, FarFieldWhen, NearbyFinding, NearbyTrack, NearbyTrackOptions,
    NearbyTrackSources, NearbyTracks, NearbyTracksError, NearbyTracksReport, SourceReport,
    StopRule,
};
pub(in crate::bench) use grey::{bilinear, grey_values};
pub use grey::{blurred_grey, sample_grey, GreyImage, GreyImageError, GREY_BLUR_SIGMA};
pub use guided::{
    guided_matches, read_sift_files, DescriptorRowsError, GuidedOptions, GuidedSource,
    ImageDescriptors, KeypointRays, ReadSiftFilesError,
};
pub use layers::{
    depth_layers, DepthLayer, DepthLayerError, DepthLayerOptions, DepthLayers, LayerCandidate,
    LayerEvidence, LayerRankBy, LayerRanking, CONF_BIAS, CONF_MARGIN, CONF_NEAREST, CONF_SUPPORT,
    CONF_VOTES, KEY_NEAREST,
};
pub use patch_read::{
    read_patch_along_ray, PatchRead, PatchReadError, PatchSamples, RayPatch, PATCH_GRID,
};
pub use points::{nearby_points, PointsOptions};
pub use range::{
    camera_spread, classify_range, distance_range, DistanceRangeError, RangeClass, RangeOptions,
};
pub use triangulate::{triangulate_sightings, RayMeeting};
