// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Editing operations on [`super::SfmrReconstruction`] that each return a new
//! reconstruction: SE(3) transform, image subsetting, and point-mask filtering.
//!
//! Split out from `reconstruction.rs` so the parent module keeps the data
//! types, accessors, and file I/O. These are inherent methods on
//! `SfmrReconstruction`, so callers are unaffected by the move.

use std::cell::LazyCell;
use std::collections::HashMap;
use std::sync::Arc;

use nalgebra::Point3;
use ndarray::Array4;

use sfmtool_sfmr_format::{
    AnnotationsData, DepthStatistics, DistanceAnnotationRow, DistanceAnnotationsData,
    EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex, FramesMetadata, ImageDepthStats,
    RigFrameData, EDGE_MIN_VERTEX_COUNT,
};

use super::data::{compute_observation_offsets, count_points_at_infinity};
use super::measurement_endpoint::{
    move_edge_vertices, move_measurement_endpoints, MeasurementEndpointOptions,
};
use super::*;

/// What an image subset did to the stored annotations
/// ([`SfmrReconstruction::subset_by_image_indices_with_report`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AnnotationSubsetReport {
    /// What it did to the distances.
    pub distances: DistanceSubsetReport,
    /// What it did to the edges.
    pub edges: EdgeSubsetReport,
}

/// What an image subset did to the stored distances.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DistanceSubsetReport {
    /// How many endpoints of the subset's distances were in a dropped image and
    /// are now in a kept one that reads the same place. An endpoint that could
    /// move, of a distance dropped for its other one, is not counted.
    pub endpoints_moved: usize,
    /// How many distances were dropped: those with an endpoint in a dropped image
    /// and no kept image to move it to.
    pub distances_dropped: usize,
    /// Where each stored distance went: its row in the subset, or `None` for one
    /// dropped.
    pub rows: Vec<Option<u32>>,
}

impl DistanceSubsetReport {
    /// What the subset of `before` did to the stored distances, in the words `sfm
    /// xform` and SfM Explorer share: *distances: 2 endpoints moved to other
    /// images, 1 of 3 distances dropped*, or *1 endpoint moved to another image*,
    /// each part only where its count is not zero, and `None` where both are.
    pub fn text(&self, before: &SfmrReconstruction) -> Option<String> {
        let mut parts = Vec::new();
        match self.endpoints_moved {
            0 => {}
            1 => parts.push("1 endpoint moved to another image".to_string()),
            n => parts.push(format!("{n} endpoints moved to other images")),
        }
        if self.distances_dropped > 0 {
            let distances = before.annotation_distance_count();
            parts.push(format!(
                "{} dropped",
                n_of(self.distances_dropped, distances, "distance", "distances")
            ));
        }
        (!parts.is_empty()).then(|| format!("distances: {}", parts.join(", ")))
    }
}

/// *3 of 4 vertices*, the noun in the number of `total`.
fn n_of(n: usize, total: usize, one: &str, many: &str) -> String {
    format!("{n} of {total} {}", if total == 1 { one } else { many })
}

/// What an image subset did to the stored edges.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EdgeSubsetReport {
    /// How many vertices of the subset's edges were in a dropped image and are
    /// now in a kept one that sees the same place.
    pub vertices_moved: usize,
    /// How many vertices the subset no longer holds: those in a dropped image
    /// with no kept image to move to, and every vertex of an edge dropped whole.
    pub vertices_dropped: usize,
    /// How many edges were dropped whole, left with fewer than
    /// [`EDGE_MIN_VERTEX_COUNT`] vertices.
    pub edges_dropped: usize,
    /// Per edge, in the order it was stored: `None` for one dropped whole, and
    /// otherwise the new index within the edge of each of its vertices, `None`
    /// for a vertex dropped.
    pub vertex_places: Vec<Option<Vec<Option<usize>>>>,
}

impl EdgeSubsetReport {
    /// What the subset of `before` did to the stored edges, in the words `sfm
    /// xform` and SfM Explorer share: *edges: 3 of 4 vertices moved to other
    /// images, 1 dropped, 1 of 2 edges dropped*, or *moved to another image* for
    /// one, each part only where its count is not zero, and `None` where all are.
    pub fn text(&self, before: &SfmrReconstruction) -> Option<String> {
        let vertices = |n| n_of(n, before.edge_vertex_count(), "vertex", "vertices");
        let mut parts = Vec::new();
        if self.vertices_moved > 0 {
            let to = match self.vertices_moved {
                1 => "another image",
                _ => "other images",
            };
            parts.push(format!("{} moved to {to}", vertices(self.vertices_moved)));
        }
        if self.vertices_dropped > 0 {
            parts.push(if parts.is_empty() {
                format!("{} dropped", vertices(self.vertices_dropped))
            } else {
                format!("{} dropped", self.vertices_dropped)
            });
        }
        if self.edges_dropped > 0 {
            let edges = before.annotation_edge_count();
            parts.push(format!(
                "{} dropped",
                n_of(self.edges_dropped, edges, "edge", "edges")
            ));
        }
        (!parts.is_empty()).then(|| format!("edges: {}", parts.join(", ")))
    }

    /// Where each stored edge went: its row in the subset, or `None` for one
    /// dropped whole.
    pub fn edge_rows(&self) -> Vec<Option<u32>> {
        let mut next = 0;
        self.vertex_places
            .iter()
            .map(|places| {
                places.as_ref().map(|_| {
                    next += 1;
                    next - 1
                })
            })
            .collect()
    }
}

/// Select rows `idx` (along the point axis) of an optional per-point patch
/// half-vector array, preserving `None`. Used to carry a patch frame through
/// the point reindexing that subset/filter perform.
fn select_patch_rows_f32(
    arr: &Option<ndarray::Array2<f32>>,
    idx: &[usize],
) -> Option<ndarray::Array2<f32>> {
    arr.as_ref().map(|a| a.select(ndarray::Axis(0), idx))
}

/// Like [`select_patch_rows_f32`] for the `(P, R, R, 4)` patch-bitmap array.
///
/// The bitmaps are shared behind an [`Arc`], and a row selection is a different
/// array from the one it selects out of, so this reads through the input's
/// pointer and wraps a fresh one -- never writing through the shared value.
fn select_patch_rows_u8(
    arr: &Option<Arc<ndarray::Array4<u8>>>,
    idx: &[usize],
) -> Option<Arc<ndarray::Array4<u8>>> {
    arr.as_ref()
        .map(|a| Arc::new(a.select(ndarray::Axis(0), idx)))
}

/// Select rows `idx` of the optional per-OBSERVATION confidence column,
/// preserving `None`. The rows are observation rows, so this takes the same
/// selection `tracks` and `keypoints_xy` take — never the point selection.
fn select_observation_confidence(arr: &Option<Vec<u8>>, idx: &[usize]) -> Option<Vec<u8>> {
    arr.as_ref()
        .map(|c| idx.iter().map(|&i| c[i]).collect::<Vec<u8>>())
}

/// Select entries `idx` of the optional per-point normal-confidence column,
/// preserving `None`. Point-reindexing edits carry it along verbatim: a
/// confidence describes its own point's normal, so a subset or reorder neither
/// invalidates nor updates it.
fn select_normal_confidence(arr: &Option<Vec<u8>>, idx: &[usize]) -> Option<Vec<u8>> {
    arr.as_ref()
        .map(|c| idx.iter().map(|&i| c[i]).collect::<Vec<u8>>())
}

impl SfmrReconstruction {
    /// Apply an SE(3) similarity transform to this reconstruction.
    ///
    /// Transforms all 3D point positions and camera poses. Returns a new
    /// reconstruction with the transformed data; `self` is not modified.
    ///
    /// The per-image depth statistics follow the scale: every stored depth is
    /// a length, so its six length fields are multiplied by
    /// `transform.scale`, and the histogram counts are carried unchanged,
    /// which is exact because equal buckets between scaled bounds hold every
    /// scaled depth in the bucket it was already in. The statistics are not
    /// re-derived, since that re-derivation also rewrites every per-point
    /// normal.
    pub fn apply_se3_transform(&self, transform: &crate::Se3Transform) -> Self {
        use crate::geometry::RotQuaternion;

        // Transform 3D points. A finite point gets the full similarity; a
        // point at infinity is a direction, so only the rotation acts on it
        // (translation and scale do not move a point at infinity) and the
        // result is renormalised to keep the stored direction unit-length.
        let point_positions: Vec<Point3<f64>> =
            self.point_set.points.iter().map(|pt| pt.position).collect();
        let new_positions = transform.apply_to_points(&point_positions);

        let new_points: Vec<Point3D> = self
            .point_set
            .points
            .iter()
            .zip(new_positions.iter())
            .map(|(pt, &new_pos)| {
                let position = if pt.is_at_infinity() {
                    let rotated = transform.rotation.rotate_vector(&pt.position.coords);
                    let norm = rotated.norm();
                    Point3::from(if norm > 0.0 { rotated / norm } else { rotated })
                } else {
                    new_pos
                };
                // A normal is a direction: only the rotation acts on it.
                let n = nalgebra::Vector3::new(
                    pt.normal.x as f64,
                    pt.normal.y as f64,
                    pt.normal.z as f64,
                );
                let rn = transform.rotation.rotate_vector(&n);
                let normal = nalgebra::Vector3::new(rn.x as f32, rn.y as f32, rn.z as f32);
                Point3D {
                    position,
                    normal,
                    ..pt.clone()
                }
            })
            .collect();

        // Transform camera poses
        let new_images: Vec<SfmrImage> = self
            .image_set
            .images
            .iter()
            .map(|im| {
                let cam_rot = RotQuaternion::from_nalgebra(im.quaternion_wxyz);
                let (new_rot, new_t) =
                    transform.apply_to_camera_pose(&cam_rot, &im.translation_xyz);
                SfmrImage {
                    quaternion_wxyz: *new_rot.as_nalgebra(),
                    translation_xyz: new_t,
                    ..im.clone()
                }
            })
            .collect();

        // Scale rig sensor translations if needed
        let new_rig_frame_data = if let Some(ref rf) = self.image_set.rig_frame_data {
            let scale = transform.scale;
            if (scale - 1.0).abs() > f64::EPSILON {
                let mut rf = rf.clone();
                rf.sensor_translations_xyz.mapv_inplace(|v| v * scale);
                Some(rf)
            } else {
                Some(rf.clone())
            }
        } else {
            None
        };

        // A patch frame travels with its point under the similarity. The
        // in-plane half-vectors are world-space vectors: the rotation reorients
        // them and, for finite points, the scale resizes them (an infinity-point
        // patch is angular — tangent to the sphere of directions — so only the
        // rotation acts, matching the position handling above). Empty (no-patch)
        // rows stay zero. The `u × v` normal thus rotates in step with the
        // per-point `normal` rotated above.
        let transform_halfvec =
            |arr: &Option<ndarray::Array2<f32>>| -> Option<ndarray::Array2<f32>> {
                arr.as_ref().map(|a| {
                    let mut out = a.clone();
                    for (i, pt) in self.point_set.points.iter().enumerate() {
                        let v = nalgebra::Vector3::new(
                            a[[i, 0]] as f64,
                            a[[i, 1]] as f64,
                            a[[i, 2]] as f64,
                        );
                        let r = transform.rotation.rotate_vector(&v);
                        let scaled = if pt.is_at_infinity() {
                            r
                        } else {
                            r * transform.scale
                        };
                        out[[i, 0]] = scaled.x as f32;
                        out[[i, 1]] = scaled.y as f32;
                        out[[i, 2]] = scaled.z as f32;
                    }
                    out
                })
            };
        let new_patch_u = transform_halfvec(&self.point_set.patch_u_halfvec_xyz);
        let new_patch_v = transform_halfvec(&self.point_set.patch_v_halfvec_xyz);

        // A depth is a length: a similarity scales every one of them by `scale`,
        // and the order statistics of a scaled set are the scaled order
        // statistics. The counts, both the per-image ones and the histogram
        // rows, are what that leaves alone.
        let scale_depth = |z: Option<f64>| z.map(|z| z * transform.scale);
        let mut depth_statistics = self.image_set.depth_statistics.clone();
        for stats in depth_statistics.images.iter_mut() {
            stats.histogram_min_z = scale_depth(stats.histogram_min_z);
            stats.histogram_max_z = scale_depth(stats.histogram_max_z);
            let observed = &mut stats.observed;
            observed.min_z = scale_depth(observed.min_z);
            observed.max_z = scale_depth(observed.max_z);
            observed.median_z = scale_depth(observed.median_z);
            observed.mean_z = scale_depth(observed.mean_z);
        }

        let infinity_point_count = count_points_at_infinity(&new_points);
        let mut out = SfmrReconstruction {
            // All other fields are unchanged
            workspace_dir: self.workspace_dir.clone(),
            metadata: self.metadata.clone(),
            // Changed content is no longer the file the source was read
            // from, so it carries no file's hashes (`content_hash`'s rule).
            content_hash: Default::default(),
            image_set: ImageSet {
                images: new_images,
                rig_frame_data: new_rig_frame_data,
                cameras: self.image_set.cameras.clone(),
                per_image_adjustments: self.image_set.per_image_adjustments.clone(),
                // The thumbnails are pixels of the source images, which a
                // similarity of the scene does not touch, so the new value
                // shares the old one's array rather than copying it.
                thumbnails_y_x_rgb: self.image_set.thumbnails_y_x_rgb.clone(),
                // So are the readings, which travel on the images.
                image_to_gray: self.image_set.image_to_gray.clone(),
                depth_statistics,
                depth_histogram_counts: self.image_set.depth_histogram_counts.clone(),
                // The annotations are invariant under a 3D similarity
                // transform: a distance is a physical length between two
                // pixels, and each vertex of an edge is a pixel of an image,
                // with a tangent and sides in that image's pixel axes.
                annotations: self.image_set.annotations.clone(),
                // So is the colour model, which describes the photographs.
                colour_model: self.image_set.colour_model.clone(),
            },
            point_set: PointSet {
                infinity_point_count,
                points: new_points,
                patch_u_halfvec_xyz: new_patch_u,
                patch_v_halfvec_xyz: new_patch_v,
                // Bitmaps live in the patch's own (s, t) frame, so a similarity
                // of the whole scene leaves their appearance unchanged, and the
                // new value shares the old one's array.
                patch_bitmaps_y_x_rgba: self.point_set.patch_bitmaps_y_x_rgba.clone(),
                patch_bitmaps_for_display: self.point_set.patch_bitmaps_for_display,
                has_normals: self.point_set.has_normals,
                // Rotating a normal does not change how well-supported it is.
                normal_confidence: self.point_set.normal_confidence.clone(),
                // A similarity moves the cameras and the points together, so a
                // distance from a camera centre survives it up to the scale
                // factor and a reference index survives it outright. The kernel
                // resolves a reference from the poses it is handed, so scaling
                // the stored distance is what keeps the constraint saying the
                // same thing about the scene.
                point_constraints: self.point_set.point_constraints.as_ref().map(|c| {
                    let mut c = c.clone();
                    for r in c.constraint_distances.iter_mut() {
                        if r.is_finite() {
                            *r *= transform.scale;
                        }
                    }
                    c
                }),
                observation_confidence: self.point_set.observation_confidence.clone(),
                observation_readings: self.point_set.observation_readings.clone(),
                // The bitmaps are unchanged, so each is still the render of
                // the observation it was.
                reference_observations: self.point_set.reference_observations.clone(),
                display_only_references: self.point_set.display_only_references.clone(),
                // A 3D similarity leaves the 2D image keypoints, feature
                // indices, and image identity untouched, so the observation
                // source and the keypoints pass through for both modes.
                observations: self.point_set.observations.clone(),
                keypoints_xy: self.point_set.keypoints_xy.clone(),
                tracks: self.point_set.tracks.clone(),
                observation_counts: self.point_set.observation_counts.clone(),
                observation_offsets: self.point_set.observation_offsets.clone(),
                image_feature_to_point: self.point_set.image_feature_to_point.clone(),
                max_track_feature_index: self.point_set.max_track_feature_index.clone(),
                // Settled below.
                patch_surface: None,
                patch_parent_point_indexes: None,
                view_direction_terms: None,
            },
        };
        // A similarity of positive scale carries every patch's centre, u and v
        // alike, and with them its normal and half-extent, so the heights (in
        // half-extents along that normal) and the bits still describe it. One
        // of negative scale turns the normal with the rotation while it
        // negates every place, so it carries each patch with its heights
        // negated. A zero or non-finite scale leaves frames with no patch
        // surface, which the comparison leaves unmeasured.
        let edit = if transform.scale > 0.0 {
            PatchFrameEdit::PositiveSimilarity
        } else if transform.scale < 0.0 {
            PatchFrameEdit::Reflection
        } else {
            PatchFrameEdit::Compared
        };
        let _ = out.point_set.carry_patch_surface_in_place(
            &self.point_set,
            edit,
            &crate::progress::Progress::none(),
        );
        out
    }

    /// Return a new reconstruction that retains only the images at
    /// `image_indices` (0-based, in the order given). Observations whose
    /// image is not kept are dropped. Frames with no kept image are dropped;
    /// rig and sensor definitions are preserved.
    ///
    /// Each point's kept observations are sorted by their new image index, so
    /// a reordered image list still gives tracks sorted by point then image.
    /// Every per-observation column moves with its observation, and each
    /// point's reference observation is renumbered to the observation's new
    /// place in its track.
    ///
    /// A point that loses an observation gets its RMS reprojection error
    /// computed again over the observations it keeps, from the inline
    /// keypoint column; a point left with none stores `0.0`. A point that
    /// keeps every observation keeps its stored error. A `sift_files` value
    /// without the inline column has no keypoints to score against, reads no
    /// `.sift` file here, and keeps every stored error.
    ///
    /// If `drop_orphaned_points` is true, 3D points with zero remaining
    /// observations are removed and point IDs are remapped to be contiguous.
    /// Otherwise, all 3D points are kept with their original IDs (some may
    /// have `observation_count == 0`).
    ///
    /// A stored distance ([`ImageSet::annotations`]) follows the images: an
    /// endpoint in a kept image takes its image's new index, and one in a dropped
    /// image moves to a kept image that reads the same place
    /// ([`move_measurement_endpoints`]), read in the reconstruction as it was. A
    /// distance with an endpoint that has nowhere to go is dropped whole.
    ///
    /// A stored edge follows the images vertex by vertex: a vertex in a kept
    /// image takes its image's new index; a vertex in a dropped image moves to a
    /// kept image that sees the same place ([`move_edge_vertices`]), also read in
    /// the reconstruction as it was, and is dropped where there is none; and an
    /// edge left with fewer than two vertices is dropped whole.
    ///
    /// The result says nothing of what was moved or dropped;
    /// [`Self::subset_by_image_indices_with_report`] does.
    ///
    /// # Errors
    /// Returns an error if any index is out of bounds, if `image_indices`
    /// contains duplicates, or if the rig frame data has no row for a kept
    /// image or gives it a frame that is not there.
    pub fn subset_by_image_indices(
        &self,
        image_indices: &[u32],
        drop_orphaned_points: bool,
    ) -> Result<Self, String> {
        self.subset_by_image_indices_with_report(image_indices, drop_orphaned_points)
            .map(|(subset, _)| subset)
    }

    /// [`Self::subset_by_image_indices`], with what it did to the stored
    /// annotations: for a caller that tells a person, or that follows a distance,
    /// an edge or a vertex into the subset. The report is empty for a
    /// reconstruction that stores none.
    ///
    /// # Errors
    /// As [`Self::subset_by_image_indices`].
    ///
    /// ```
    /// use sfmtool_core::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex, SfmrReconstruction};
    ///
    /// let mut recon = SfmrReconstruction::demo(10);
    /// let vertex = |image| EdgeVertex {
    ///     image,
    ///     xy: [100.0, 80.0],
    ///     tangent_xy: [1.0, 0.0],
    ///     surface_left: true,
    ///     surface_right: false,
    /// };
    /// recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&[
    ///     EdgeAnnotationRow {
    ///         vertices: vec![vertex(0), vertex(1), vertex(2)],
    ///         label: "sill".into(),
    ///     },
    /// ]));
    /// // Without image 1, whose vertex reads no patch and so has nowhere to go.
    /// let (subset, report) = recon
    ///     .subset_by_image_indices_with_report(&[0, 2, 3], true)
    ///     .unwrap();
    /// assert_eq!(subset.edge_vertex_count(), 2);
    /// let edges = report.edges;
    /// assert_eq!((edges.vertices_moved, edges.vertices_dropped), (0, 1));
    /// assert_eq!(edges.vertex_places, [Some(vec![Some(0), None, Some(1)])]);
    /// ```
    pub fn subset_by_image_indices_with_report(
        &self,
        image_indices: &[u32],
        drop_orphaned_points: bool,
    ) -> Result<(Self, AnnotationSubsetReport), String> {
        // Works for both observation sources: the per-observation columns
        // (`keypoints_xy` and SiftFiles `feature_indexes` rows) are filtered in
        // lockstep with the tracks below, and the per-image hashes follow the
        // image subset.
        let old_image_count = self.image_set.images.len();
        let new_image_count = image_indices.len();

        // Validate: in bounds, no duplicates. old_to_new is None for removed
        // images, Some(new_idx) for kept images (new_idx matches the position
        // in `image_indices`).
        let mut old_to_new: Vec<Option<u32>> = vec![None; old_image_count];
        for (new_idx, &old_idx) in image_indices.iter().enumerate() {
            let old_idx_usize = old_idx as usize;
            if old_idx_usize >= old_image_count {
                return Err(format!(
                    "image index {} out of bounds (image_count={})",
                    old_idx, old_image_count
                ));
            }
            if old_to_new[old_idx_usize].is_some() {
                return Err(format!("duplicate image index {} in selection", old_idx));
            }
            old_to_new[old_idx_usize] = Some(new_idx as u32);
        }

        // Build new image-indexed data in the order given.
        let new_images: Vec<SfmrImage> = image_indices
            .iter()
            .map(|&i| self.image_set.images[i as usize].clone())
            .collect();

        // A new column of the kept rows when the input has one; a value
        // without thumbnails stays without them.
        let new_thumbnails = self.image_set.thumbnails_y_x_rgb.as_ref().map(|thumbs| {
            let mut out = Array4::<u8>::zeros((
                new_image_count,
                thumbs.shape()[1],
                thumbs.shape()[2],
                thumbs.shape()[3],
            ));
            for (new_idx, &old_idx) in image_indices.iter().enumerate() {
                let src = thumbs.slice(ndarray::s![old_idx as usize, .., .., ..]);
                out.slice_mut(ndarray::s![new_idx, .., .., ..]).assign(&src);
            }
            Arc::new(out)
        });

        let new_depth_stats_images: Vec<ImageDepthStats> = image_indices
            .iter()
            .map(|&i| self.image_set.depth_statistics.images[i as usize].clone())
            .collect();
        let new_depth_statistics = DepthStatistics {
            num_histogram_buckets: self.image_set.depth_statistics.num_histogram_buckets,
            images: new_depth_stats_images,
        };

        let new_depth_histogram_counts: Vec<Vec<u32>> = image_indices
            .iter()
            .map(|&i| self.image_set.depth_histogram_counts[i as usize].clone())
            .collect();

        // Select the kept observation rows. Input tracks are grouped by
        // point_index, so a single-pass filter preserves that grouping. A
        // reordered image list renumbers the images out of their old order,
        // so each point's kept rows are then sorted by their new image index
        // (ties kept in track order), which keeps the tracks sorted by point
        // then image. Every per-observation column, and the reference
        // observations, select by `kept_obs`, so they follow the sorted rows
        // (point-id remapping below preserves order, so they stay parallel to
        // the final tracks).
        let tracks = &self.point_set.tracks;
        let mut kept_obs: Vec<usize> = (0..tracks.len())
            .filter(|&i| old_to_new[tracks[i].image_index as usize].is_some())
            .collect();
        kept_obs.sort_by_key(|&i| {
            (
                tracks[i].point_index,
                old_to_new[tracks[i].image_index as usize],
            )
        });
        let new_tracks: Vec<TrackObservation> = kept_obs
            .iter()
            .map(|&i| TrackObservation {
                image_index: old_to_new[tracks[i].image_index as usize]
                    .expect("kept rows are in kept images"),
                point_index: tracks[i].point_index,
            })
            .collect();

        // The per-OBSERVATION confidence follows `kept_obs`, exactly as the
        // observation-source column below does — it is an observation row, not a
        // point row, and the two selections are different.
        let new_observation_confidence =
            select_observation_confidence(&self.point_set.observation_confidence, &kept_obs);
        let new_observation_readings = self
            .point_set
            .observation_readings
            .as_ref()
            .map(|r| r.select(&kept_obs));

        // Each point's surviving observation count, by its old index.
        let mut per_point_count = vec![0u32; self.point_set.points.len()];
        for obs in &new_tracks {
            per_point_count[obs.point_index as usize] += 1;
        }
        // The points that lost an observation, in the output's point order:
        // their stored error was measured over observations the subset drops,
        // so they are scored again below.
        let lost_observation: Vec<bool> = per_point_count
            .iter()
            .zip(&self.point_set.observation_counts)
            .filter(|&(&kept, _)| kept > 0 || !drop_orphaned_points)
            .map(|(&kept, &old)| kept < old)
            .collect();

        // Points + observation counts. A patch frame is per-point, so it rides
        // along: subset keeps the rows for surviving points (geometry is
        // unchanged, so the frame vectors stay valid). The per-point normal
        // confidence rides along the same way.
        let (
            new_points,
            new_observation_counts,
            new_tracks,
            new_patch_u,
            new_patch_v,
            new_patch_bitmaps,
            new_normal_confidence,
            kept_point_constraints,
            new_reference_observations,
            new_display_only_references,
        ) = if drop_orphaned_points {
            // Build a keep mask from the surviving observation counts.
            let keep_mask: Vec<bool> = per_point_count.iter().map(|&c| c > 0).collect();

            // Remap point ids to be contiguous over kept points.
            let mut point_remap = vec![u32::MAX; self.point_set.points.len()];
            let mut next_id = 0u32;
            for (old_id, &keep) in keep_mask.iter().enumerate() {
                if keep {
                    point_remap[old_id] = next_id;
                    next_id += 1;
                }
            }
            let remapped_tracks: Vec<TrackObservation> = new_tracks
                .into_iter()
                .map(|obs| TrackObservation {
                    image_index: obs.image_index,
                    point_index: point_remap[obs.point_index as usize],
                })
                .collect();

            let kept_points: Vec<Point3D> = self
                .point_set
                .points
                .iter()
                .zip(keep_mask.iter())
                .filter(|(_, &k)| k)
                .map(|(p, _)| p.clone())
                .collect();
            let kept_counts: Vec<u32> = per_point_count
                .iter()
                .zip(keep_mask.iter())
                .filter(|(_, &k)| k)
                .map(|(&c, _)| c)
                .collect();

            let keep_idx: Vec<usize> = keep_mask
                .iter()
                .enumerate()
                .filter(|(_, &k)| k)
                .map(|(i, _)| i)
                .collect();
            (
                kept_points,
                kept_counts,
                remapped_tracks,
                select_patch_rows_f32(&self.point_set.patch_u_halfvec_xyz, &keep_idx),
                select_patch_rows_f32(&self.point_set.patch_v_halfvec_xyz, &keep_idx),
                select_patch_rows_u8(&self.point_set.patch_bitmaps_y_x_rgba, &keep_idx),
                select_normal_confidence(&self.point_set.normal_confidence, &keep_idx),
                self.point_set
                    .point_constraints
                    .as_ref()
                    .map(|c| c.select(&keep_idx)),
                // A point whose reference observation was in a dropped image
                // keeps its bitmap and loses its reference.
                self.point_set
                    .select_reference_observations(&keep_idx, &kept_obs)
                    .expect("a pass selects only the set's own rows"),
                self.point_set
                    .select_display_only_references(&keep_idx)
                    .expect("a pass selects only the set's own rows"),
            )
        } else {
            // Keep all points, with the per-point counts of the filtered tracks.
            (
                self.point_set.points.clone(),
                per_point_count.clone(),
                new_tracks,
                self.point_set.patch_u_halfvec_xyz.clone(),
                self.point_set.patch_v_halfvec_xyz.clone(),
                self.point_set.patch_bitmaps_y_x_rgba.clone(),
                self.point_set.normal_confidence.clone(),
                self.point_set.point_constraints.clone(),
                self.point_set
                    .select_reference_observations(
                        &(0..self.point_set.points.len()).collect::<Vec<_>>(),
                        &kept_obs,
                    )
                    .expect("a pass selects only the set's own rows"),
                self.point_set.display_only_references.clone(),
            )
        };

        // A distance is measured from an image's camera centre, so it has to follow the
        // images through their re-indexing -- and a point whose reference image
        // this subset drops loses the statement entirely and comes back free.
        let new_point_constraints = kept_point_constraints.map(|mut c| {
            c.remap_images(&old_to_new);
            c
        });

        let new_observation_offsets = compute_observation_offsets(&new_observation_counts);

        // Rebuild the observation source: the per-observation parallel column is
        // subset by the kept-observation indices, the per-image hashes by the
        // image subset. Matches the input variant.
        let new_observations = match &self.point_set.observations {
            ObservationSource::SiftFiles {
                feature_indexes,
                feature_tool_hashes,
                sift_content_hashes,
            } => ObservationSource::SiftFiles {
                feature_indexes: kept_obs.iter().map(|&i| feature_indexes[i]).collect(),
                feature_tool_hashes: image_indices
                    .iter()
                    .map(|&i| feature_tool_hashes[i as usize])
                    .collect(),
                sift_content_hashes: image_indices
                    .iter()
                    .map(|&i| sift_content_hashes[i as usize])
                    .collect(),
            },
            ObservationSource::EmbeddedPatches { image_file_hashes } => {
                ObservationSource::EmbeddedPatches {
                    image_file_hashes: image_indices
                        .iter()
                        .map(|&i| image_file_hashes[i as usize])
                        .collect(),
                }
            }
        };
        // The inline keypoints are an observation row like the feature index,
        // so they select by `kept_obs` too.
        let new_keypoints_xy = self
            .point_set
            .keypoints_xy
            .as_ref()
            .map(|kp| kp.select(ndarray::Axis(0), &kept_obs));

        // The feature→point maps are meaningful only for SiftFiles; an
        // embedded_patches reconstruction leaves them empty.
        let mut new_image_feature_to_point = vec![HashMap::new(); new_image_count];
        let mut new_max_track_feature_index = vec![0u32; new_image_count];
        if let ObservationSource::SiftFiles {
            feature_indexes, ..
        } = &new_observations
        {
            for (obs, &feat) in new_tracks.iter().zip(feature_indexes) {
                let img = obs.image_index as usize;
                new_image_feature_to_point[img].insert(feat, obs.point_index);
                new_max_track_feature_index[img] = new_max_track_feature_index[img].max(feat);
            }
        }

        // Filter rig/frame data.
        let new_rig_frame_data = self
            .image_set
            .rig_frame_data
            .as_ref()
            .map(|rf| subset_rig_frame_data(rf, image_indices))
            .transpose()?;

        // The annotations follow the images. An endpoint or a vertex in a kept
        // image takes that image's new index, and one in a dropped image moves to
        // a kept one. A distance with an endpoint that has nowhere to go is
        // dropped; a vertex is dropped alone, and its edge with it where too few
        // are left. The searches read a value that owns its reconstruction, so
        // one copy is made for both, and only where one of them asks for it.
        let before = LazyCell::new(|| EditedReconstruction::new(Arc::new(self.clone())));
        let (new_distances, distance_report) =
            subset_distance_annotations(self, &before, &old_to_new);
        let (new_edges, edge_report) = subset_edge_annotations(self, &before, &old_to_new);
        let new_annotations = AnnotationsData {
            distance: new_distances,
            edge: new_edges,
        };
        let report = AnnotationSubsetReport {
            distances: distance_report,
            edges: edge_report,
        };

        let mut metadata = self.metadata.clone();
        new_annotations.set_metadata_counts(&mut metadata);

        // Each kept image keeps its colour record, its standard error and
        // its connected set in its new place, and each camera its curve. No
        // record changes, so nothing is recentred.
        let kept_images: Vec<Option<usize>> =
            image_indices.iter().map(|&i| Some(i as usize)).collect();
        let every_camera: Vec<Option<usize>> =
            (0..self.image_set.cameras.len()).map(Some).collect();
        let new_colour_model = self
            .image_set
            .colour_model_in_step()
            .rearranged(&kept_images, &every_camera)
            .map_err(|e| e.to_string())?;

        // The point each output point is and the observation each output row
        // is, for the patch surface.
        let surface_point_rows: Vec<Option<usize>> = if drop_orphaned_points {
            (0..self.point_set.points.len())
                .filter(|&p| per_point_count[p] > 0)
                .map(Some)
                .collect()
        } else {
            (0..self.point_set.points.len()).map(Some).collect()
        };
        let surface_observation_rows: Vec<Option<usize>> =
            kept_obs.iter().map(|&row| Some(row)).collect();

        let infinity_point_count = count_points_at_infinity(&new_points);
        let mut subset = SfmrReconstruction {
            workspace_dir: self.workspace_dir.clone(),
            metadata,
            // Changed content is no longer the file the source was read
            // from, so it carries no file's hashes (`content_hash`'s rule).
            content_hash: Default::default(),
            image_set: ImageSet {
                cameras: self.image_set.cameras.clone(),
                per_image_adjustments: self.image_set.per_image_adjustments.clone(),
                images: new_images,
                thumbnails_y_x_rgb: new_thumbnails,
                image_to_gray: self.image_set.image_to_gray.clone(),
                depth_statistics: new_depth_statistics,
                depth_histogram_counts: new_depth_histogram_counts,
                rig_frame_data: new_rig_frame_data,
                annotations: new_annotations,
                colour_model: new_colour_model,
            },
            point_set: PointSet {
                infinity_point_count,
                points: new_points,
                tracks: new_tracks,
                observation_counts: new_observation_counts,
                observation_offsets: new_observation_offsets,
                patch_u_halfvec_xyz: new_patch_u,
                patch_v_halfvec_xyz: new_patch_v,
                patch_bitmaps_y_x_rgba: new_patch_bitmaps,
                patch_bitmaps_for_display: self.point_set.patch_bitmaps_for_display,
                has_normals: self.point_set.has_normals,
                normal_confidence: new_normal_confidence,
                point_constraints: new_point_constraints,
                observation_confidence: new_observation_confidence,
                observation_readings: new_observation_readings,
                reference_observations: new_reference_observations,
                display_only_references: new_display_only_references,
                observations: new_observations,
                keypoints_xy: new_keypoints_xy,
                image_feature_to_point: new_image_feature_to_point,
                max_track_feature_index: new_max_track_feature_index,
                patch_surface: None,
                patch_parent_point_indexes: None,
                view_direction_terms: None,
            },
        };
        // No frame moves: each surviving patch keeps its rows, and each kept
        // observation its bits, in their new places.
        // The pass stops only for a cancelled progress, and `Progress::none()`
        // is never cancelled.
        let _ = subset.point_set.carry_patch_surface(
            &self.point_set,
            &surface_point_rows,
            &surface_observation_rows,
            PatchFrameEdit::Compared,
            &crate::progress::Progress::none(),
        );
        // A subset with no calibrated image has no calibration record.
        subset.drop_view_direction_terms_without_figures();
        subset.rescore_points_from_inline_keypoints(&lost_observation);
        Ok((subset, report))
    }

    /// Filter 3D points by a boolean mask, returning a new reconstruction.
    ///
    /// Points where `mask[i]` is `true` are kept; others are removed.
    /// Tracks are filtered and remapped to contiguous point IDs.
    /// Image data (poses, cameras, metadata, depth stats) is copied unchanged.
    ///
    /// # Panics
    /// Panics if `mask.len() != self.points.len()`.
    pub fn filter_points_by_mask(&self, mask: &[bool]) -> Self {
        assert_eq!(
            mask.len(),
            self.point_set.points.len(),
            "mask length ({}) must match point count ({})",
            mask.len(),
            self.point_set.points.len()
        );

        // Filter points and observation counts
        let new_points: Vec<Point3D> = self
            .point_set
            .points
            .iter()
            .zip(mask.iter())
            .filter(|(_, &keep)| keep)
            .map(|(pt, _)| pt.clone())
            .collect();

        // The patch frame is per-point: keep the rows for surviving points
        // (geometry is unchanged, so the frame vectors stay valid).
        let keep_idx: Vec<usize> = mask
            .iter()
            .enumerate()
            .filter(|(_, &k)| k)
            .map(|(i, _)| i)
            .collect();
        let new_patch_u = select_patch_rows_f32(&self.point_set.patch_u_halfvec_xyz, &keep_idx);
        let new_patch_v = select_patch_rows_f32(&self.point_set.patch_v_halfvec_xyz, &keep_idx);
        let new_patch_bitmaps =
            select_patch_rows_u8(&self.point_set.patch_bitmaps_y_x_rgba, &keep_idx);
        let new_normal_confidence =
            select_normal_confidence(&self.point_set.normal_confidence, &keep_idx);
        // A constraint describes its own point and the images are untouched, so
        // the surviving rows travel verbatim.
        let new_point_constraints = self
            .point_set
            .point_constraints
            .as_ref()
            .map(|c| c.select(&keep_idx));

        let new_observation_counts: Vec<u32> = self
            .point_set
            .observation_counts
            .iter()
            .zip(mask.iter())
            .filter(|(_, &keep)| keep)
            .map(|(&count, _)| count)
            .collect();

        // Remap surviving point ids to be contiguous, then filter observations
        // (preserving order) and the parallel observation-source column. Works
        // for both modes — keypoints are filtered in lockstep with the tracks.
        let mut point_remap = vec![u32::MAX; self.point_set.points.len()];
        let mut next_id = 0u32;
        for (old, &keep) in mask.iter().enumerate() {
            if keep {
                point_remap[old] = next_id;
                next_id += 1;
            }
        }
        let kept: Vec<usize> = (0..self.point_set.tracks.len())
            .filter(|&i| mask[self.point_set.tracks[i].point_index as usize])
            .collect();
        // The per-OBSERVATION confidence follows the observation rows `kept`,
        // never the point rows `keep_idx`.
        let new_observation_confidence =
            select_observation_confidence(&self.point_set.observation_confidence, &kept);
        let new_observation_readings = self
            .point_set
            .observation_readings
            .as_ref()
            .map(|r| r.select(&kept));
        let new_tracks: Vec<TrackObservation> = kept
            .iter()
            .map(|&i| TrackObservation {
                image_index: self.point_set.tracks[i].image_index,
                point_index: point_remap[self.point_set.tracks[i].point_index as usize],
            })
            .collect();

        // Images are unchanged, so per-image hashes pass through; the
        // per-observation columns are filtered by `kept`.
        let new_observations = match &self.point_set.observations {
            ObservationSource::SiftFiles {
                feature_indexes,
                feature_tool_hashes,
                sift_content_hashes,
            } => ObservationSource::SiftFiles {
                feature_indexes: kept.iter().map(|&i| feature_indexes[i]).collect(),
                feature_tool_hashes: feature_tool_hashes.clone(),
                sift_content_hashes: sift_content_hashes.clone(),
            },
            ObservationSource::EmbeddedPatches { image_file_hashes } => {
                ObservationSource::EmbeddedPatches {
                    image_file_hashes: image_file_hashes.clone(),
                }
            }
        };
        let new_keypoints_xy = self
            .point_set
            .keypoints_xy
            .as_ref()
            .map(|kp| kp.select(ndarray::Axis(0), &kept));

        let new_observation_offsets = compute_observation_offsets(&new_observation_counts);

        // Rebuild per-image feature→point mapping (sift_files only).
        let image_count = self.image_set.images.len();
        let mut new_image_feature_to_point = vec![HashMap::new(); image_count];
        let mut new_max_track_feature_index = vec![0u32; image_count];
        if let ObservationSource::SiftFiles {
            feature_indexes, ..
        } = &new_observations
        {
            for (obs, &feat) in new_tracks.iter().zip(feature_indexes) {
                let img = obs.image_index as usize;
                new_image_feature_to_point[img].insert(feat, obs.point_index);
                new_max_track_feature_index[img] = new_max_track_feature_index[img].max(feat);
            }
        }

        let infinity_point_count = count_points_at_infinity(&new_points);
        let mut out = SfmrReconstruction {
            workspace_dir: self.workspace_dir.clone(),
            metadata: self.metadata.clone(),
            // Changed content is no longer the file the source was read
            // from, so it carries no file's hashes (`content_hash`'s rule).
            content_hash: Default::default(),
            // A point mask touches no image, so the whole image set is the input's,
            // thumbnails shared rather than copied.
            image_set: self.image_set.clone(),
            point_set: PointSet {
                infinity_point_count,
                points: new_points,
                tracks: new_tracks,
                observation_counts: new_observation_counts,
                observation_offsets: new_observation_offsets,
                patch_u_halfvec_xyz: new_patch_u,
                patch_v_halfvec_xyz: new_patch_v,
                patch_bitmaps_y_x_rgba: new_patch_bitmaps,
                patch_bitmaps_for_display: self.point_set.patch_bitmaps_for_display,
                has_normals: self.point_set.has_normals,
                normal_confidence: new_normal_confidence,
                point_constraints: new_point_constraints,
                observation_confidence: new_observation_confidence,
                observation_readings: new_observation_readings,
                // A surviving point keeps all its observations, so its index
                // comes across unchanged.
                // `mask` matches the points, so `keep_idx` and `kept` are
                // the set's own rows.
                reference_observations: self
                    .point_set
                    .select_reference_observations(&keep_idx, &kept)
                    .expect("a pass selects only the set's own rows"),
                display_only_references: self
                    .point_set
                    .select_display_only_references(&keep_idx)
                    .expect("a pass selects only the set's own rows"),
                observations: new_observations,
                keypoints_xy: new_keypoints_xy,
                image_feature_to_point: new_image_feature_to_point,
                max_track_feature_index: new_max_track_feature_index,
                patch_surface: None,
                patch_parent_point_indexes: None,
                view_direction_terms: None,
            },
        };
        // No frame moves: each surviving patch keeps its rows and its
        // observations' bits.
        // The pass stops only for a cancelled progress, and `Progress::none()`
        // is never cancelled.
        let _ = out.point_set.carry_patch_surface(
            &self.point_set,
            &keep_idx.iter().map(|&p| Some(p)).collect::<Vec<_>>(),
            &kept.iter().map(|&row| Some(row)).collect::<Vec<_>>(),
            PatchFrameEdit::Compared,
            &crate::progress::Progress::none(),
        );
        out
    }
}

/// Build a new `RigFrameData` restricted to the given image subset.
///
/// `image_indices` gives the old image indices in their new order.
/// `old_to_new` maps old image index → new image index (None if removed).
///
/// Frames with no remaining images are dropped; surviving frame indices are
/// remapped to be contiguous. Rig and sensor definitions are preserved
/// unchanged.
///
/// # Errors
///
/// A message naming the column when `image_sensor_indexes` or
/// `image_frame_indexes` has no row for an image of the subset, when a kept
/// image's frame is past the frames, or when frames are dropped and
/// `rig_indexes` has no row for one that is kept.
fn subset_rig_frame_data(rf: &RigFrameData, image_indices: &[u32]) -> Result<RigFrameData, String> {
    use ndarray::Array1;

    let new_image_count = image_indices.len();
    let old_frame_count = rf.frames_metadata.frame_count as usize;
    for &image in image_indices {
        for (name, column) in [
            ("image_sensor_indexes", &rf.image_sensor_indexes),
            ("image_frame_indexes", &rf.image_frame_indexes),
        ] {
            if image as usize >= column.len() {
                return Err(format!(
                    "{name} has {} rows and none for image {image}",
                    column.len()
                ));
            }
        }
        let frame = rf.image_frame_indexes[image as usize];
        if frame as usize >= old_frame_count {
            return Err(format!(
                "image_frame_indexes row {image}: frame index {frame} out of range for \
                 {old_frame_count} rig frames"
            ));
        }
    }

    // Per-image arrays: reindex using image_indices order.
    let mut new_image_sensor_indexes = Array1::<u32>::zeros(new_image_count);
    let mut new_image_frame_indexes = Array1::<u32>::zeros(new_image_count);
    for (new_idx, &old_idx) in image_indices.iter().enumerate() {
        new_image_sensor_indexes[new_idx] = rf.image_sensor_indexes[old_idx as usize];
        new_image_frame_indexes[new_idx] = rf.image_frame_indexes[old_idx as usize];
    }

    // Which frames still have an image? Keep their original order.
    let mut frame_kept = vec![false; old_frame_count];
    for &f in new_image_frame_indexes.iter() {
        frame_kept[f as usize] = true;
    }

    let new_frame_count = frame_kept.iter().filter(|&&k| k).count();

    if new_frame_count == old_frame_count {
        // All frames kept; leave rig_indexes and frame indexes alone.
        return Ok(RigFrameData {
            rigs_metadata: rf.rigs_metadata.clone(),
            sensor_camera_indexes: rf.sensor_camera_indexes.clone(),
            sensor_quaternions_wxyz: rf.sensor_quaternions_wxyz.clone(),
            sensor_translations_xyz: rf.sensor_translations_xyz.clone(),
            frames_metadata: FramesMetadata {
                frame_count: new_frame_count as u32,
            },
            rig_indexes: rf.rig_indexes.clone(),
            image_sensor_indexes: new_image_sensor_indexes,
            image_frame_indexes: new_image_frame_indexes,
        });
    }

    // Build old_frame → new_frame mapping and filter rig_indexes.
    let mut frame_remap = vec![u32::MAX; old_frame_count];
    let mut new_rig_indexes_vec = Vec::with_capacity(new_frame_count);
    let mut next_frame_idx = 0u32;
    for (old_frame_idx, &keep) in frame_kept.iter().enumerate() {
        if keep {
            frame_remap[old_frame_idx] = next_frame_idx;
            let rig = rf.rig_indexes.get(old_frame_idx).ok_or_else(|| {
                format!(
                    "rig_indexes has {} rows and none for rig frame {old_frame_idx}",
                    rf.rig_indexes.len()
                )
            })?;
            new_rig_indexes_vec.push(*rig);
            next_frame_idx += 1;
        }
    }

    // Remap image_frame_indexes to the new contiguous frame space.
    for v in new_image_frame_indexes.iter_mut() {
        *v = frame_remap[*v as usize];
    }

    Ok(RigFrameData {
        rigs_metadata: rf.rigs_metadata.clone(),
        sensor_camera_indexes: rf.sensor_camera_indexes.clone(),
        sensor_quaternions_wxyz: rf.sensor_quaternions_wxyz.clone(),
        sensor_translations_xyz: rf.sensor_translations_xyz.clone(),
        frames_metadata: FramesMetadata {
            frame_count: new_frame_count as u32,
        },
        rig_indexes: Array1::from_vec(new_rig_indexes_vec),
        image_sensor_indexes: new_image_sensor_indexes,
        image_frame_indexes: new_image_frame_indexes,
    })
}

/// The distances `recon` stores, on a subset of its images, and what became of
/// them. `before` is `recon` as the search for another image reads it.
///
/// An endpoint in a surviving image (`old_to_new[img]` is `Some(new_idx)`) is
/// kept with its image's new index and its pixel. One in any other image moves to
/// a surviving one that reads the same place ([`move_measurement_endpoints`]),
/// each endpoint by itself. Where there is none its distance is dropped whole,
/// and `None` is returned when no distance survives. An absent endpoint lies in
/// no image, so it never drops its row and stays absent. The length, the unit and
/// the label are carried as they are, and the distances keep their order.
///
/// The rows are read through `DistanceAnnotationsData::rows`, so a value built
/// by hand whose columns disagree in length does not panic: a missing image
/// index reads as an absent endpoint, a missing distance as none, a missing
/// pixel as not a number, a missing unit as metres and a missing label as
/// empty. A load refuses such a value, so a row read from a file is carried
/// exactly.
fn subset_distance_annotations(
    recon: &SfmrReconstruction,
    before: &impl std::ops::Deref<Target = EditedReconstruction>,
    old_to_new: &[Option<u32>],
) -> (Option<DistanceAnnotationsData>, DistanceSubsetReport) {
    let mut report = DistanceSubsetReport::default();
    let Some(distances) = recon.image_set.annotations.distance.as_ref() else {
        return (None, report);
    };
    let new_index = |image: u32| old_to_new.get(image as usize).copied().flatten();
    let rows = distances.rows();

    // The endpoints to move, in the order the loop below meets them.
    let leaving: Vec<(u32, [f64; 2])> = rows
        .iter()
        .flat_map(|row| row.endpoints.iter().flatten())
        .filter(|endpoint| new_index(endpoint.image).is_none())
        .map(|endpoint| (endpoint.image, endpoint.xy.map(f64::from)))
        .collect();
    let mut moved = if leaving.is_empty() || recon.point_set.patch_u_halfvec_xyz.is_none() {
        vec![None; leaving.len()]
    } else {
        let kept: Vec<bool> = old_to_new.iter().map(Option::is_some).collect();
        let options = MeasurementEndpointOptions::default();
        move_measurement_endpoints(before, &leaving, &kept, &options)
    }
    .into_iter();

    let mut kept_rows: Vec<DistanceAnnotationRow> = Vec::with_capacity(rows.len());
    for mut row in rows {
        let mut moved_here = 0;
        let mut lost = false;
        for endpoint in row.endpoints.iter_mut().flatten() {
            if let Some(image) = new_index(endpoint.image) {
                endpoint.image = image;
                continue;
            }
            // Taken for every endpoint that leaves, so the answers stay in step.
            let to = moved.next().flatten();
            match to.and_then(|(image, xy)| Some((new_index(image)?, xy))) {
                Some((image, xy)) => {
                    endpoint.image = image;
                    endpoint.xy = xy.map(|c| c as f32);
                    moved_here += 1;
                }
                None => lost = true,
            }
        }
        if lost {
            report.distances_dropped += 1;
            report.rows.push(None);
            continue;
        }
        report.endpoints_moved += moved_here;
        report.rows.push(Some(kept_rows.len() as u32));
        kept_rows.push(row);
    }
    let distances = (!kept_rows.is_empty()).then(|| DistanceAnnotationsData::from_rows(&kept_rows));
    (distances, report)
}

/// The edges `recon` stores, on a subset of its images, and what became of them.
/// `before` is `recon` as the search for another image reads it.
///
/// A vertex in a surviving image (`old_to_new[img]` is `Some(new_idx)`) is
/// kept with its image's new index, its pixel, its tangent and its side
/// flags, which are all stated in that image's own pixel axes. A vertex in
/// any other image moves to a surviving one that sees the same place
/// ([`move_edge_vertices`]), found in `recon`, which still has the image and its
/// observations. Where there is none it is dropped, and the vertices before and
/// after it become neighbours. An edge left with fewer than
/// [`EDGE_MIN_VERTEX_COUNT`] vertices is dropped whole, and `None` is returned
/// when no edge survives. The edges and the vertices of each edge keep their
/// order.
///
/// The rows are read through `EdgeAnnotationsData::rows`, so a value built by
/// hand whose columns disagree in length does not panic.
fn subset_edge_annotations(
    recon: &SfmrReconstruction,
    before: &impl std::ops::Deref<Target = EditedReconstruction>,
    old_to_new: &[Option<u32>],
) -> (Option<EdgeAnnotationsData>, EdgeSubsetReport) {
    let mut report = EdgeSubsetReport::default();
    let Some(edges) = recon.image_set.annotations.edge.as_ref() else {
        return (None, report);
    };
    let new_index = |image: u32| old_to_new.get(image as usize).copied().flatten();
    let rows = edges.rows();

    // The vertices to move, in the order the loop below meets them. `before` is
    // read, and so made, only where there is one and a patch it could be on.
    let leaving: Vec<EdgeVertex> = rows
        .iter()
        .flat_map(|row| &row.vertices)
        .filter(|vertex| new_index(vertex.image).is_none())
        .copied()
        .collect();
    let mut moved = if leaving.is_empty() || recon.point_set.patch_u_halfvec_xyz.is_none() {
        vec![None; leaving.len()]
    } else {
        let kept: Vec<bool> = old_to_new.iter().map(Option::is_some).collect();
        move_edge_vertices(
            before,
            &leaving,
            &kept,
            &MeasurementEndpointOptions::default(),
        )
    }
    .into_iter();

    let mut kept_rows = Vec::with_capacity(rows.len());
    for row in rows {
        let before = row.vertices.len();
        let mut places = Vec::with_capacity(before);
        let mut vertices = Vec::with_capacity(before);
        let mut moved_here = 0;
        for vertex in row.vertices {
            let staying = new_index(vertex.image).is_some();
            let vertex = if staying {
                Some(vertex)
            } else {
                moved.next().flatten()
            };
            let vertex = vertex.and_then(|v| {
                let image = new_index(v.image)?;
                Some(EdgeVertex { image, ..v })
            });
            moved_here += usize::from(!staying && vertex.is_some());
            places.push(vertex.map(|_| vertices.len()));
            vertices.extend(vertex);
        }
        if vertices.len() < EDGE_MIN_VERTEX_COUNT {
            report.edges_dropped += 1;
            report.vertices_dropped += before;
            report.vertex_places.push(None);
            continue;
        }
        report.vertices_moved += moved_here;
        report.vertices_dropped += before - vertices.len();
        report.vertex_places.push(Some(places));
        kept_rows.push(EdgeAnnotationRow {
            vertices,
            label: row.label,
        });
    }
    let edges = (!kept_rows.is_empty()).then(|| EdgeAnnotationsData::from_rows(&kept_rows));
    (edges, report)
}

#[cfg(test)]
mod tests;
