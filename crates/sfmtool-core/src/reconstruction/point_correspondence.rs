// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Point correspondence finding between SfM reconstructions.
//!
//! Finds corresponding 3D points between two reconstructions by analyzing
//! shared feature observations across images: by feature index with
//! [`find_point_correspondences`], or by keypoint position with
//! [`find_point_correspondences_by_coordinate`]. [`merge_points_and_tracks`]
//! merges the corresponding points of several reconstructions into one,
//! [`merge_distance_annotations`] their distances and
//! [`merge_edge_annotations`] their edges. See
//! `specs/core/reconstruction/point-correspondence.md`.

use std::collections::{HashMap, HashSet};

use crate::reconstruction::{ObservationReading, ObservationReadingOptions, ObservationReadings};
use crate::SfmrReconstruction;

mod by_coordinate;
mod distance_annotations;
mod edge_annotations;

pub use by_coordinate::{
    find_point_correspondences_by_coordinate, CoordinateCorrespondenceOptions,
};
pub use distance_annotations::{
    merge_distance_annotations, MeasurementConflict, MergedDistanceAnnotations,
};
pub use edge_annotations::{merge_edge_annotations, MergedEdgeAnnotations};

/// Result of finding point correspondences between two reconstructions.
#[derive(Debug)]
pub struct PointCorrespondenceResult {
    /// Source point IDs for each correspondence.
    pub source_ids: Vec<u32>,
    /// Target point IDs for each correspondence.
    pub target_ids: Vec<u32>,
}

/// Find corresponding 3D points between two reconstructions via shared feature observations.
///
/// For each pair of shared images, finds features that appear in both, then maps
/// those features to their respective 3D points. Uses first-occurrence semantics
/// when a source point appears in multiple shared images.
///
/// # Arguments
/// * `source_track_image_indexes` - Image index for each source track observation
/// * `source_track_feature_indexes` - Feature index for each source track observation
/// * `source_track_point_indexes` - Point ID for each source track observation
/// * `target_track_image_indexes` - Image index for each target track observation
/// * `target_track_feature_indexes` - Feature index for each target track observation
/// * `target_track_point_indexes` - Point ID for each target track observation
/// * `shared_images_source` - Source image indices for shared image pairs
/// * `shared_images_target` - Target image indices for shared image pairs
///
/// # Returns
/// `PointCorrespondenceResult` with parallel `source_ids` and `target_ids` vectors.
///
/// # Errors
/// [`PointCorrespondenceError::TrackColumnLength`] when one side's three track
/// columns differ in length, and
/// [`PointCorrespondenceError::SharedImagesLength`] when the two shared-image
/// arrays do.
#[allow(clippy::too_many_arguments)]
pub fn find_point_correspondences(
    source_track_image_indexes: &[u32],
    source_track_feature_indexes: &[u32],
    source_track_point_indexes: &[u32],
    target_track_image_indexes: &[u32],
    target_track_feature_indexes: &[u32],
    target_track_point_indexes: &[u32],
    shared_images_source: &[u32],
    shared_images_target: &[u32],
) -> Result<PointCorrespondenceResult, PointCorrespondenceError> {
    for (side, image, feature, point) in [
        (
            "source",
            source_track_image_indexes,
            source_track_feature_indexes,
            source_track_point_indexes,
        ),
        (
            "target",
            target_track_image_indexes,
            target_track_feature_indexes,
            target_track_point_indexes,
        ),
    ] {
        if feature.len() != image.len() || point.len() != image.len() {
            return Err(PointCorrespondenceError::TrackColumnLength {
                side,
                image_indexes: image.len(),
                feature_indexes: feature.len(),
                point_indexes: point.len(),
            });
        }
    }
    if shared_images_source.len() != shared_images_target.len() {
        return Err(PointCorrespondenceError::SharedImagesLength {
            source: shared_images_source.len(),
            target: shared_images_target.len(),
        });
    }

    let source_map = build_feature_to_point_map(
        source_track_image_indexes,
        source_track_feature_indexes,
        source_track_point_indexes,
    );
    let target_map = build_feature_to_point_map(
        target_track_image_indexes,
        target_track_feature_indexes,
        target_track_point_indexes,
    );

    let mut correspondences: HashMap<u32, u32> = HashMap::new();

    for (&src_img, &tgt_img) in shared_images_source.iter().zip(shared_images_target.iter()) {
        let Some(src_features) = source_map.get(&src_img) else {
            continue;
        };
        let Some(tgt_features) = target_map.get(&tgt_img) else {
            continue;
        };

        for (&feat_idx, &src_point_id) in src_features {
            if let Some(&tgt_point_id) = tgt_features.get(&feat_idx) {
                correspondences.entry(src_point_id).or_insert(tgt_point_id);
            }
        }
    }

    let mut source_ids = Vec::with_capacity(correspondences.len());
    let mut target_ids = Vec::with_capacity(correspondences.len());
    for (src_id, tgt_id) in &correspondences {
        source_ids.push(*src_id);
        target_ids.push(*tgt_id);
    }

    Ok(PointCorrespondenceResult {
        source_ids,
        target_ids,
    })
}

/// Why [`find_point_correspondences`] or
/// [`find_point_correspondences_by_coordinate`] refused its input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointCorrespondenceError {
    /// One side's track columns differ in length. `side` is `"source"` or
    /// `"target"`.
    TrackColumnLength {
        side: &'static str,
        image_indexes: usize,
        feature_indexes: usize,
        point_indexes: usize,
    },
    /// One side's track columns differ in length in
    /// [`find_point_correspondences_by_coordinate`]. `side` is `"source"` or
    /// `"target"`.
    KeypointColumnLength {
        side: &'static str,
        image_indexes: usize,
        keypoints: usize,
        point_indexes: usize,
    },
    /// `shared_images_source` and `shared_images_target` differ in length.
    SharedImagesLength { source: usize, target: usize },
}

impl std::fmt::Display for PointCorrespondenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TrackColumnLength {
                side,
                image_indexes,
                feature_indexes,
                point_indexes,
            } => write!(
                f,
                "the {side} track columns differ in length: {image_indexes} image indexes, \
                 {feature_indexes} feature indexes and {point_indexes} point indexes"
            ),
            Self::KeypointColumnLength {
                side,
                image_indexes,
                keypoints,
                point_indexes,
            } => write!(
                f,
                "the {side} track columns differ in length: {image_indexes} image indexes, \
                 {keypoints} keypoints and {point_indexes} point indexes"
            ),
            Self::SharedImagesLength { source, target } => write!(
                f,
                "shared_images_source has {source} entries but shared_images_target has {target}"
            ),
        }
    }
}

impl std::error::Error for PointCorrespondenceError {}

/// Build a nested map: image_idx -> (feature_idx -> point_id).
fn build_feature_to_point_map(
    image_indexes: &[u32],
    feature_indexes: &[u32],
    point_ids: &[u32],
) -> HashMap<u32, HashMap<u32, u32>> {
    let mut map: HashMap<u32, HashMap<u32, u32>> = HashMap::new();
    for i in 0..image_indexes.len() {
        map.entry(image_indexes[i])
            .or_default()
            .insert(feature_indexes[i], point_ids[i]);
    }
    map
}

/// Result of merging 3D points and tracks from multiple reconstructions.
pub struct MergedPointsAndTracks {
    /// Homogeneous position of each merged point, `[x, y, z, w]`: a finite
    /// point stores its Euclidean position with `w = 1`, a point at infinity
    /// a unit direction with `w = 0`, as [`crate::Point3D`] does. See
    /// [`merge_points_and_tracks`] for how each is computed.
    pub positions_xyzw: Vec<[f64; 4]>,
    /// Averaged RGB colors per point.
    pub colors: Vec<[u8; 3]>,
    /// The average of the merged points' stored errors, per point. This is
    /// not the RMS reprojection error of the merged track; `sfm merge` scores
    /// every point again once the poses are refined.
    pub errors: Vec<f32>,
    /// The normal of each merged point, copied from one of the points merged
    /// into it, or zero where none of them has one. `None` when no input has
    /// normals. See [`merge_points_and_tracks`] for which point it is.
    pub normals_xyz: Option<Vec<[f32; 3]>>,
    /// The confidence of each merged point's normal, from the point the normal
    /// was copied from: `0` where that point's input has no confidences or
    /// the merged point has no normal. `None` when no input has confidences.
    pub normal_confidence: Option<Vec<u8>>,
    /// Image indexes for all track observations.
    pub track_image_indexes: Vec<u32>,
    /// Feature indexes for all track observations.
    pub track_feature_indexes: Vec<u32>,
    /// Point IDs for all track observations.
    pub track_point_indexes: Vec<u32>,
    /// The pixel of each track observation: the stored keypoint of the first
    /// input that holds the observation.
    pub track_keypoints_xy: Vec<[f32; 2]>,
    /// The readings of each track observation, from the first input that has
    /// readings and holds the observation at its merged pixel, with the two
    /// scores cleared. `None` when no input has readings. See
    /// [`merge_points_and_tracks`].
    pub track_observation_readings: Option<ObservationReadings>,
}

/// Merge 3D points and tracks from multiple aligned reconstructions.
///
/// Points listed in `correspondence_groups` are merged by averaging their
/// positions/colors/errors. Remaining unique points are added as-is.
/// A union-find pass then merges any points (across both groups and unique
/// points) that share the same observation (merged_image_idx, feature_idx).
///
/// Points at infinity (`w = 0`) are kept. A merged point is finite when any
/// of the points merged into it is finite, and its position is the average
/// of the finite points' positions alone: a finite point carries a depth that
/// a point at infinity does not contradict, only fails to measure. A merged
/// point whose points are all at infinity stays at infinity, with the
/// normalised sum of their directions as its direction, or the first point's
/// direction when that sum is zero. Colors and errors are averaged over every
/// merged point, finite or not.
///
/// A merged point's normal and its confidence are copied from one of the
/// points merged into it, not averaged, so that the confidence still describes
/// the normal beside it. Only a finite point with a nonzero normal is a
/// candidate. Among the candidates the highest confidence is taken first, an
/// input without confidences counting as `0`, which is what the format gives a
/// normal of unknown provenance; then the most observations in the point's own
/// input; then the earliest input, and the lowest point index in it. A merged
/// point with no candidate, a point at infinity among them, has a zero normal.
///
/// A merged observation is an image and a feature, and its pixel is the stored
/// keypoint of the first input that holds it, which may have been moved from
/// the detection in the `.sift` file. Its readings describe a render at one
/// input's keypoint, so they come from the first input that has readings and
/// holds the observation at that same pixel, and are not measured where there
/// is none. Only the inputs whose readings were taken under the options of the
/// first input with readings count. The two scores are cleared to `NaN`: they
/// were read against an input point's stored bitmap, which no merged point
/// has. Where one input observes a feature of an image in two points, its
/// first row counts.
///
/// Uses `observations_for_point()` for O(1) per-point track lookup.
///
/// # Arguments
/// * `reconstructions` — Slice of reconstruction references.
/// * `correspondence_groups` — Groups of (recon_idx, point_id) that represent
///   the same physical 3D point.
/// * `image_mapping` — One entry per merged image, in merged image index
///   order: the `(recon_idx, image_idx)` occurrences of that image in the
///   input reconstructions. An image that occurs under two merged indexes in
///   one reconstruction maps to the first.
///
/// # Errors
/// [`MergePointsAndTracksError::ReconstructionIndexOutOfRange`],
/// [`MergePointsAndTracksError::ImageIndexOutOfRange`] and
/// [`MergePointsAndTracksError::PointIndexOutOfRange`] when `image_mapping` or
/// `correspondence_groups` names a reconstruction, image or point that does
/// not exist; [`MergePointsAndTracksError::FeatureIndexCount`] and
/// [`MergePointsAndTracksError::MissingKeypoints`] when an input does not have
/// a feature index or an inline keypoint for each observation; and
/// [`MergePointsAndTracksError::EmbeddedPatches`] when an input reconstruction
/// is `embedded_patches`. Merge keys observations on
/// `(image, feature_index)` identity, which an `embedded_patches`
/// reconstruction has no feature index to provide; merging those is not
/// supported.
pub fn merge_points_and_tracks(
    reconstructions: &[&SfmrReconstruction],
    correspondence_groups: &[Vec<(usize, u32)>],
    image_mapping: &[Vec<(usize, u32)>],
) -> Result<MergedPointsAndTracks, MergePointsAndTracksError> {
    let reverse_image_mapping = merged_image_indexes(reconstructions, image_mapping)?;
    for &(recon_idx, point_id) in correspondence_groups.iter().flatten() {
        let num_points = reconstruction_at(reconstructions, "correspondence_groups", recon_idx)?
            .point_set
            .points
            .len();
        if point_id as usize >= num_points {
            return Err(MergePointsAndTracksError::PointIndexOutOfRange {
                recon_idx,
                point_id,
                num_points,
            });
        }
    }

    // Merge identity is `(image, feature_index)`, a sift_files notion. Refuse
    // embedded_patches up front rather than silently substituting a placeholder
    // feature index (which would collapse distinct observations in an image).
    for (recon_idx, recon) in reconstructions.iter().enumerate() {
        let Some(feature_indexes) = recon.feature_indexes() else {
            return Err(MergePointsAndTracksError::EmbeddedPatches {
                recon_idx,
                feature_source: recon.feature_source().to_string(),
            });
        };
        let observation_count = recon.point_set.tracks.len();
        if feature_indexes.len() != observation_count {
            return Err(MergePointsAndTracksError::FeatureIndexCount {
                recon_idx,
                num_feature_indexes: feature_indexes.len(),
                observation_count,
            });
        }
        if recon
            .keypoints_xy()
            .is_none_or(|xy| xy.dim() != (observation_count, 2))
        {
            return Err(MergePointsAndTracksError::MissingKeypoints { recon_idx });
        }
    }
    let keypoints = first_keypoints(reconstructions, &reverse_image_mapping);
    let readings = first_readings(reconstructions, &reverse_image_mapping, &keypoints);

    struct TempPoint {
        /// `[x, y, z, w]`, as in [`MergedPointsAndTracks::positions_xyzw`].
        position: [f64; 4],
        color: [f64; 3],
        error: f64,
        normal_source: Option<NormalSource>,
        observations: HashSet<(u32, u32)>,
    }

    let mut temp_points: Vec<TempPoint> = Vec::new();
    let mut obs_to_points: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    let mut in_group: HashSet<(usize, u32)> = HashSet::new();

    // Helper to collect observations for a point, remapping image indexes.
    let collect_observations = |recon_idx: usize, point_id: u32| -> HashSet<(u32, u32)> {
        let recon = reconstructions[recon_idx];
        let mapping = &reverse_image_mapping[recon_idx];
        // sift_files-only: guaranteed `Some` by the embedded_patches check above.
        let feature_indexes = recon
            .feature_indexes()
            .expect("embedded_patches rejected above");
        let start = recon.point_set.observation_offsets[point_id as usize];
        let mut obs = HashSet::new();
        for (k, track) in recon
            .observations_for_point(point_id as usize)
            .expect("correspondence_groups were checked against the point counts above, and the unique points run over the point set")
            .iter()
            .enumerate()
        {
            if let Some(&merged_img_idx) = mapping.get(&track.image_index) {
                obs.insert((merged_img_idx, feature_indexes[start + k]));
            }
        }
        obs
    };

    // Step 1: Create temp points from correspondence groups.
    for group in correspondence_groups {
        if group.is_empty() {
            continue;
        }
        let mut sum_pos = PositionSum::default();
        let mut sum_color = [0.0f64; 3];
        let mut sum_error = 0.0f64;
        let mut normal_source = None;
        let mut count = 0usize;
        let mut observations = HashSet::new();

        for &(recon_idx, point_id) in group {
            let point = &reconstructions[recon_idx].point_set.points[point_id as usize];
            sum_pos.add([
                point.position.x,
                point.position.y,
                point.position.z,
                point.w,
            ]);
            sum_color[0] += point.color[0] as f64;
            sum_color[1] += point.color[1] as f64;
            sum_color[2] += point.color[2] as f64;
            sum_error += point.rms_reprojection_error as f64;
            normal_source =
                normal_source.max(NormalSource::of_point(reconstructions, recon_idx, point_id));
            count += 1;
            in_group.insert((recon_idx, point_id));
            observations.extend(collect_observations(recon_idx, point_id));
        }

        let c = count as f64;
        let tp_id = temp_points.len();
        let tp = TempPoint {
            position: sum_pos.xyzw(),
            color: [sum_color[0] / c, sum_color[1] / c, sum_color[2] / c],
            error: sum_error / c,
            normal_source,
            observations,
        };
        for &obs in &tp.observations {
            obs_to_points.entry(obs).or_default().push(tp_id);
        }
        temp_points.push(tp);
    }

    // Step 2: Add unique points (not in any correspondence group).
    for (recon_idx, recon) in reconstructions.iter().enumerate() {
        for point_id in 0..recon.point_set.points.len() {
            if in_group.contains(&(recon_idx, point_id as u32)) {
                continue;
            }
            let point = &recon.point_set.points[point_id];
            let observations = collect_observations(recon_idx, point_id as u32);

            let tp_id = temp_points.len();
            for &obs in &observations {
                obs_to_points.entry(obs).or_default().push(tp_id);
            }
            temp_points.push(TempPoint {
                position: [
                    point.position.x,
                    point.position.y,
                    point.position.z,
                    point.w,
                ],
                color: [
                    point.color[0] as f64,
                    point.color[1] as f64,
                    point.color[2] as f64,
                ],
                error: point.rms_reprojection_error as f64,
                normal_source: NormalSource::of_point(reconstructions, recon_idx, point_id as u32),
                observations,
            });
        }
    }

    // Step 3: Union-find — merge temp points that share observations.
    let n = temp_points.len();
    let mut parent: Vec<usize> = (0..n).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]]; // path splitting
            x = parent[x];
        }
        x
    }

    for point_ids in obs_to_points.values() {
        if point_ids.len() > 1 {
            let root = find(&mut parent, point_ids[0]);
            for &id in &point_ids[1..] {
                let other = find(&mut parent, id);
                if root != other {
                    parent[other] = root;
                }
            }
        }
    }

    // Step 4: Group by root.
    let mut point_groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        point_groups.entry(root).or_default().push(i);
    }

    // Step 5: Create final merged points.
    let mut result = MergedPointsAndTracks {
        positions_xyzw: Vec::with_capacity(point_groups.len()),
        colors: Vec::with_capacity(point_groups.len()),
        errors: Vec::with_capacity(point_groups.len()),
        normals_xyz: reconstructions
            .iter()
            .any(|r| r.point_set.has_normals)
            .then(|| Vec::with_capacity(point_groups.len())),
        normal_confidence: reconstructions
            .iter()
            .any(|r| r.point_set.normal_confidence.is_some())
            .then(|| Vec::with_capacity(point_groups.len())),
        track_image_indexes: Vec::new(),
        track_feature_indexes: Vec::new(),
        track_point_indexes: Vec::new(),
        track_keypoints_xy: Vec::new(),
        track_observation_readings: readings
            .as_ref()
            .map(|(options, _)| ObservationReadings::not_measured(0, *options)),
    };

    for group_ids in point_groups.values() {
        let merged_point_id = result.positions_xyzw.len() as u32;
        let gc = group_ids.len() as f64;

        let mut sum_pos = PositionSum::default();
        let mut avg_color = [0.0f64; 3];
        let mut avg_error = 0.0f64;
        let mut normal_source = None;
        let mut all_observations: HashSet<(u32, u32)> = HashSet::new();

        for &tp_id in group_ids {
            let tp = &temp_points[tp_id];
            sum_pos.add(tp.position);
            avg_color[0] += tp.color[0];
            avg_color[1] += tp.color[1];
            avg_color[2] += tp.color[2];
            avg_error += tp.error;
            normal_source = normal_source.max(tp.normal_source);
            all_observations.extend(&tp.observations);
        }

        result.positions_xyzw.push(sum_pos.xyzw());
        result.colors.push([
            (avg_color[0] / gc).round() as u8,
            (avg_color[1] / gc).round() as u8,
            (avg_color[2] / gc).round() as u8,
        ]);
        result.errors.push((avg_error / gc) as f32);
        if let Some(normals) = &mut result.normals_xyz {
            normals.push(normal_source.map_or([0.0; 3], |s| s.normal(reconstructions)));
        }
        if let Some(confidences) = &mut result.normal_confidence {
            confidences.push(normal_source.map_or(0, |s| s.confidence));
        }

        for (merged_img_idx, feat_idx) in all_observations {
            result.track_image_indexes.push(merged_img_idx);
            result.track_feature_indexes.push(feat_idx);
            result.track_point_indexes.push(merged_point_id);
            let observation = (merged_img_idx, feat_idx);
            result.track_keypoints_xy.push(keypoints[&observation]);
            if let (Some(merged), Some((_, rows))) =
                (&mut result.track_observation_readings, &readings)
            {
                merged.rows.push(
                    rows.get(&observation)
                        .copied()
                        .unwrap_or(ObservationReading::NOT_MEASURED),
                );
            }
        }
    }

    Ok(result)
}

/// An observation of a merge: its merged image index and its feature index.
type ObservationKey = (u32, u32);

/// Each observation of `recon` on an image `merged_images` names: its row, its
/// key and its pixel, in row order. Empty for a reconstruction without feature
/// indexes or inline keypoints.
fn keyed_observations<'a>(
    recon: &'a SfmrReconstruction,
    merged_images: &'a HashMap<u32, u32>,
) -> impl Iterator<Item = (usize, ObservationKey, [f32; 2])> + 'a {
    let features = recon.feature_indexes().unwrap_or_default();
    let tracks = recon.point_set.tracks.iter().zip(features);
    recon
        .keypoints_xy()
        .into_iter()
        .flat_map(|xy| xy.rows())
        .zip(tracks)
        .enumerate()
        .filter_map(|(row, (xy, (track, &feature)))| {
            let image = *merged_images.get(&track.image_index)?;
            Some((row, (image, feature), [xy[0], xy[1]]))
        })
}

/// The pixel of every merged observation: the keypoint of the first input
/// that holds it.
fn first_keypoints(
    reconstructions: &[&SfmrReconstruction],
    merged_images: &[HashMap<u32, u32>],
) -> HashMap<ObservationKey, [f32; 2]> {
    let mut keypoints = HashMap::new();
    for (recon, merged_images) in reconstructions.iter().zip(merged_images) {
        for (_, key, xy) in keyed_observations(recon, merged_images) {
            keypoints.entry(key).or_insert(xy);
        }
    }
    keypoints
}

/// The readings of the merged observations at their pixels in `keypoints`, by
/// the rule [`merge_points_and_tracks`] states, and the options they stand
/// under; `None` when no input has readings.
fn first_readings(
    reconstructions: &[&SfmrReconstruction],
    merged_images: &[HashMap<u32, u32>],
    keypoints: &HashMap<ObservationKey, [f32; 2]>,
) -> Option<(
    ObservationReadingOptions,
    HashMap<ObservationKey, ObservationReading>,
)> {
    let options = reconstructions
        .iter()
        .find_map(|recon| recon.point_set.observation_readings.as_ref())?
        .options;
    let mut readings = HashMap::new();
    for (recon, merged_images) in reconstructions.iter().zip(merged_images) {
        let Some(stored) = &recon.point_set.observation_readings else {
            continue;
        };
        if stored.options != options {
            continue;
        }
        for (row, key, xy) in keyed_observations(recon, merged_images) {
            let at_merged_pixel = keypoints.get(&key) == Some(&xy);
            if let (true, Some(&reading)) = (at_merged_pixel, stored.rows.get(row)) {
                readings.entry(key).or_insert(ObservationReading {
                    plain_bitmap_zncc: f32::NAN,
                    blur_matched_bitmap_zncc: f32::NAN,
                    ..reading
                });
            }
        }
    }
    Some((options, readings))
}

/// Reconstruction `recon_idx`, which an entry of `argument` names.
fn reconstruction_at<'a>(
    reconstructions: &[&'a SfmrReconstruction],
    argument: &'static str,
    recon_idx: usize,
) -> Result<&'a SfmrReconstruction, MergePointsAndTracksError> {
    reconstructions.get(recon_idx).copied().ok_or(
        MergePointsAndTracksError::ReconstructionIndexOutOfRange {
            argument,
            recon_idx,
            num_reconstructions: reconstructions.len(),
        },
    )
}

/// Per reconstruction, the merged image index of each of its images that
/// `image_mapping` names: the first one the image is listed under.
fn merged_image_indexes(
    reconstructions: &[&SfmrReconstruction],
    image_mapping: &[Vec<(usize, u32)>],
) -> Result<Vec<HashMap<u32, u32>>, MergePointsAndTracksError> {
    let mut merged: Vec<HashMap<u32, u32>> = vec![HashMap::new(); reconstructions.len()];
    for (merged_idx, occurrences) in image_mapping.iter().enumerate() {
        for &(recon_idx, image_idx) in occurrences {
            let num_images = reconstruction_at(reconstructions, "image_mapping", recon_idx)?
                .image_set
                .images
                .len();
            if image_idx as usize >= num_images {
                return Err(MergePointsAndTracksError::ImageIndexOutOfRange {
                    recon_idx,
                    image_idx,
                    num_images,
                });
            }
            merged[recon_idx]
                .entry(image_idx)
                .or_insert(merged_idx as u32);
        }
    }
    Ok(merged)
}

/// Why [`merge_points_and_tracks`], [`merge_distance_annotations`] or
/// [`merge_edge_annotations`] refused its input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MergePointsAndTracksError {
    /// An entry of `argument` (`"image_mapping"` or
    /// `"correspondence_groups"`) names a reconstruction past the end of
    /// `reconstructions`.
    ReconstructionIndexOutOfRange {
        argument: &'static str,
        recon_idx: usize,
        num_reconstructions: usize,
    },
    /// `image_mapping` names an image past the end of its reconstruction's
    /// images.
    ImageIndexOutOfRange {
        recon_idx: usize,
        image_idx: u32,
        num_images: usize,
    },
    /// `correspondence_groups` names a point past the end of its
    /// reconstruction's points.
    PointIndexOutOfRange {
        recon_idx: usize,
        point_id: u32,
        num_points: usize,
    },
    /// An input reconstruction has no feature indexes; `feature_source` is
    /// its feature source.
    EmbeddedPatches {
        recon_idx: usize,
        feature_source: String,
    },
    /// An input has another number of feature indexes than observations.
    FeatureIndexCount {
        recon_idx: usize,
        num_feature_indexes: usize,
        observation_count: usize,
    },
    /// An input `sift_files` reconstruction does not carry an inline keypoint
    /// for each observation, as a version 16 file whose `.sift` files could
    /// not supply them does not.
    MissingKeypoints { recon_idx: usize },
}

impl std::fmt::Display for MergePointsAndTracksError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ReconstructionIndexOutOfRange {
                argument,
                recon_idx,
                num_reconstructions,
            } => write!(
                f,
                "{argument} names reconstruction {recon_idx}, out of range for \
                 {num_reconstructions} reconstructions"
            ),
            Self::ImageIndexOutOfRange {
                recon_idx,
                image_idx,
                num_images,
            } => write!(
                f,
                "image_mapping names image {image_idx} of reconstruction {recon_idx}, \
                 out of range for its {num_images} images"
            ),
            Self::PointIndexOutOfRange {
                recon_idx,
                point_id,
                num_points,
            } => write!(
                f,
                "correspondence_groups names point {point_id} of reconstruction {recon_idx}, \
                 out of range for its {num_points} points"
            ),
            Self::EmbeddedPatches {
                recon_idx,
                feature_source,
            } => write!(
                f,
                "merge_points_and_tracks is not supported for embedded_patches \
                 reconstructions (reconstruction {recon_idx} is {feature_source})"
            ),
            Self::FeatureIndexCount {
                recon_idx,
                num_feature_indexes,
                observation_count,
            } => write!(
                f,
                "reconstruction {recon_idx} has {num_feature_indexes} feature indexes for \
                 {observation_count} observations"
            ),
            Self::MissingKeypoints { recon_idx } => write!(
                f,
                "reconstruction {recon_idx} does not carry keypoints_xy for each observation, \
                 which merge_points_and_tracks takes its pixel from"
            ),
        }
    }
}

impl std::error::Error for MergePointsAndTracksError {}

/// An input point whose normal a merged point can take. The derived order
/// compares the fields in the order they are declared, so the greatest is the
/// one [`merge_points_and_tracks`] copies: it is the same whatever order the
/// merged points are visited in.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct NormalSource {
    /// The normal's confidence, `0` in an input without confidences.
    confidence: u8,
    /// Number of observations of the point in its own input.
    observation_count: usize,
    /// The input's index, reversed so that the earliest is the greatest.
    recon_idx: std::cmp::Reverse<usize>,
    /// The point's index in it, reversed for the same reason.
    point_id: std::cmp::Reverse<u32>,
}

impl NormalSource {
    /// Point `point_id` of input `recon_idx`, or `None` when it has no normal:
    /// it is at infinity, its input has no normals, or its normal is missing
    /// by the format's rule ([`sfmtool_sfmr_format::is_missing_normal`]).
    fn of_point(
        reconstructions: &[&SfmrReconstruction],
        recon_idx: usize,
        point_id: u32,
    ) -> Option<Self> {
        let set = &reconstructions[recon_idx].point_set;
        let p = point_id as usize;
        let point = &set.points[p];
        let [x, y, z]: [f32; 3] = point.normal.into();
        let has_normal =
            set.has_normals && point.w != 0.0 && !sfmtool_sfmr_format::is_missing_normal(x, y, z);
        has_normal.then(|| Self {
            confidence: set.normal_confidence.as_ref().map_or(0, |c| c[p]),
            observation_count: set.observation_offsets[p + 1] - set.observation_offsets[p],
            recon_idx: std::cmp::Reverse(recon_idx),
            point_id: std::cmp::Reverse(point_id),
        })
    }

    /// The normal it stands for.
    fn normal(&self, reconstructions: &[&SfmrReconstruction]) -> [f32; 3] {
        reconstructions[self.recon_idx.0].point_set.points[self.point_id.0 as usize]
            .normal
            .into()
    }
}

/// The positions of the points merged into one, kept apart by kind so that
/// [`merge_points_and_tracks`] can apply its rule for mixing finite points
/// with points at infinity once every point is in.
#[derive(Clone, Default)]
struct PositionSum {
    /// Sum of the finite points' Euclidean positions.
    finite: [f64; 3],
    /// Number of finite points summed.
    finite_count: usize,
    /// Sum of the points at infinity's unit directions.
    direction: [f64; 3],
    /// The first point at infinity's direction, the fallback when the
    /// directions sum to zero.
    first_direction: Option<[f64; 3]>,
}

impl PositionSum {
    /// Add one point, `[x, y, z, w]` with `w` either `1` or `0`.
    fn add(&mut self, xyzw: [f64; 4]) {
        let p = [xyzw[0], xyzw[1], xyzw[2]];
        if xyzw[3] == 0.0 {
            for (sum, v) in self.direction.iter_mut().zip(p) {
                *sum += v;
            }
            self.first_direction.get_or_insert(p);
        } else {
            for (sum, v) in self.finite.iter_mut().zip(p) {
                *sum += v;
            }
            self.finite_count += 1;
        }
    }

    /// The merged homogeneous position: the mean of the finite points when
    /// there is one, else the normalised sum of the directions.
    fn xyzw(&self) -> [f64; 4] {
        if self.finite_count > 0 {
            let c = self.finite_count as f64;
            return [
                self.finite[0] / c,
                self.finite[1] / c,
                self.finite[2] / c,
                1.0,
            ];
        }
        let d = self.direction;
        let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if norm > 0.0 && norm.is_finite() {
            return [d[0] / norm, d[1] / norm, d[2] / norm, 0.0];
        }
        let f = self
            .first_direction
            .expect("a merged point has at least one finite point or one at infinity");
        [f[0], f[1], f[2], 0.0]
    }
}

#[cfg(test)]
mod tests;
