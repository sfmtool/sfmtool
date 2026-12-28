// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Derived quantities recomputed from geometry for [`SfmrReconstruction`].
//!
//! Everything here reads observations back through the camera model and writes
//! the result onto the reconstruction: per-image observation errors, the
//! per-point error refresh for finite and infinity points, and the depth
//! statistics/histograms (which also fill in missing point normals). It also
//! holds the one lookup of where each observation sits in its image, inline or
//! from `.sift`, that the reconstruction-level analyses read. Split out of
//! [`super`] so the type definitions are not interleaved with this algebra.
//!
//! Named `recompute` rather than `errors` on purpose: the error *type*,
//! [`ReconstructionError`], is part of the data model and stays in [`super`].
//! `rebuild_derived_fields` is the one recompute that stays there too — it is
//! pure bookkeeping over the track arrays with no camera model involved.

use std::borrow::Cow;
use std::ops::Range;

use nalgebra::{Point3, UnitQuaternion, Vector3};
use ndarray::Array2;

use crate::camera::CameraIntrinsics;
use crate::progress::Progress;

use super::{ReconstructionError, SfmrReconstruction};

/// The most observations a serial loop over tracks handles between two reads of
/// its cancel flag, unless one track alone holds more: under a tenth of a
/// second at the microsecond or so an observation costs through a spline lens.
pub(crate) const OBSERVATION_BLOCK: usize = 65_536;

/// [`OBSERVATION_BLOCK`] for a loop that handles the tracks of a block in
/// parallel. It is larger because each block ends with a wait for the slowest
/// worker: over a million observations, blocks of 65,536 made the
/// point-or-bearing scores a tenth slower than one pass over all of them.
pub(crate) const PARALLEL_OBSERVATION_BLOCK: usize = 4 * OBSERVATION_BLOCK;

/// The shares of [`SfmrReconstruction::rescore_points`]'s progress range given
/// to reading `.sift` files, where it reads any, and to scoring the points.
const READ_AND_SCORE: [f32; 2] = [0.8, 0.2];

/// The tracks of `offsets` (track `t` owns rows `offsets[t]..offsets[t + 1]`)
/// in runs of consecutive tracks holding at most `block` rows each, or of one
/// track where that track alone holds more: what a loop over tracks handles
/// between two counts and two reads of its cancel flag.
pub(crate) fn track_blocks(
    offsets: &[usize],
    block: usize,
) -> impl Iterator<Item = Range<usize>> + '_ {
    let track_count = offsets.len().saturating_sub(1);
    let mut start = 0;
    std::iter::from_fn(move || {
        if start >= track_count {
            return None;
        }
        let mut end = start + 1;
        while end < track_count && offsets[end + 1] - offsets[start] <= block {
            end += 1;
        }
        let run = start..end;
        start = end;
        Some(run)
    })
}

impl SfmrReconstruction {
    /// Compute per-observation reprojection errors for a single image.
    ///
    /// Projects each observed 3D point through the camera and measures pixel
    /// distance to where that observation says it sits. Points at infinity
    /// (`w = 0`) project their stored bearing direction (translation-free), so
    /// their error is well-defined like any finite point's.
    ///
    /// The observed pixel comes from the reconstruction's inline `keypoints_xy`
    /// when it carries one, and otherwise from the image's `.sift` file -- so a
    /// `sift_files` reconstruction with the inline column needs no `.sift`
    /// companion on disk.
    ///
    /// Returns one `(id, reprojection_error_px)` pair per track observation
    /// for this image. Points behind the camera produce `f32::NAN`. What `id`
    /// names depends on the feature source:
    ///
    /// - `sift_files`: the observation's feature index in the image's `.sift`
    ///   file, the key of `image_feature_to_point`. The pairs come in that
    ///   map's order, which is unspecified.
    /// - `embedded_patches`: the observation's row in `tracks`, which is also
    ///   its row in `keypoints_xy`. This mode has no feature indexes, so its
    ///   `image_feature_to_point` maps are empty and the observations are found
    ///   by scanning `tracks` for this image instead. The pairs come in row
    ///   order.
    ///
    /// # Errors
    ///
    /// [`ReconstructionError::ImageIndexOutOfRange`] for an index past the
    /// images, and the errors of [`Self::read_sift_positions`] where the
    /// observed pixels come from the image's `.sift` file.
    pub fn compute_observation_reprojection_errors(
        &self,
        image_index: usize,
    ) -> Result<Vec<(u32, f32)>, ReconstructionError> {
        self.check_image_index(image_index)?;
        if self.feature_indexes().is_none() {
            return Ok(self.embedded_observation_reprojection_errors(image_index));
        }

        let image = &self.image_set.images[image_index];
        let intrinsics = self.image_intrinsics(image_index);
        let camera: &CameraIntrinsics = &intrinsics;

        let inline = self.keypoints_xy();
        // Feature positions from the image's `.sift` file, read only when there
        // is no inline column to answer from.
        let positions = match inline {
            Some(_) => Vec::new(),
            None => self.tracked_sift_positions(image_index)?,
        };

        // World-to-camera rotation (the stored unit quaternion rotates the point
        // into the camera frame directly, no matrix needed).
        let r = &image.quaternion_wxyz;
        let t = &image.translation_xyz;

        // Iterate all track observations for this image
        let feat_to_point = &self.point_set.image_feature_to_point[image_index];
        let mut results = Vec::with_capacity(feat_to_point.len());

        for (&feat_idx, &point_idx) in feat_to_point {
            let observed = match inline {
                Some(keypoints_xy) => {
                    match self.observation_row(image_index, point_idx, feat_idx) {
                        Some(row) => [keypoints_xy[[row, 0]] as f64, keypoints_xy[[row, 1]] as f64],
                        None => {
                            results.push((feat_idx, f32::NAN));
                            continue;
                        }
                    }
                }
                None => match positions.get(feat_idx as usize) {
                    Some(&xy) => [xy[0] as f64, xy[1] as f64],
                    None => {
                        results.push((feat_idx, f32::NAN));
                        continue;
                    }
                },
            };

            let point = &self.point_set.points[point_idx as usize];
            let error = match observation_reprojection_error(
                r,
                t,
                camera,
                &point.position,
                point.is_at_infinity(),
                observed,
            ) {
                Some(e) => e as f32,
                // Point behind the camera: no defined reprojection.
                None => f32::NAN,
            };

            results.push((feat_idx, error));
        }

        Ok(results)
    }

    /// The positions of image `image_index`'s `.sift` features, read up to the
    /// highest feature index any observation names. The one `.sift` read behind
    /// [`Self::compute_observation_reprojection_errors`] and
    /// [`Self::observation_pixels`] when there is no inline column.
    fn tracked_sift_positions(
        &self,
        image_index: usize,
    ) -> Result<Vec<[f32; 2]>, ReconstructionError> {
        let read_count = self.point_set.max_track_feature_index[image_index] as usize + 1;
        self.read_sift_positions(image_index, read_count)
    }

    /// Where each observation sits in its image, one `(u, v)` row per entry of
    /// `tracks`.
    ///
    /// The reconstruction's inline `keypoints_xy` when it carries one (every
    /// `embedded_patches` reconstruction, and a `sift_files` one that
    /// carries it), borrowed. Otherwise the `.sift` positions the feature
    /// indexes name, read only for the images where `images[i]` is true; the
    /// rows of the other images, and of a feature index past the end of its
    /// file, are NaN. `images` has one entry per image.
    ///
    /// Where it reads `.sift` files it reports through `progress` a count of
    /// the `images` read, from none up to all of them, and reads the cancel
    /// flag before each, returning [`ReconstructionError::Cancelled`]. The
    /// inline column reports nothing.
    pub(crate) fn observation_pixels(
        &self,
        images: &[bool],
        progress: &Progress<'_>,
    ) -> Result<Cow<'_, Array2<f32>>, ReconstructionError> {
        if let Some(inline) = self.keypoints_xy() {
            return Ok(Cow::Borrowed(inline));
        }
        let tracks = &self.point_set.tracks;
        let mut pixels = Array2::<f32>::from_elem((tracks.len(), 2), f32::NAN);
        let Some(feature_indexes) = self.feature_indexes() else {
            return Ok(Cow::Owned(pixels));
        };
        let mut observed = vec![false; self.image_set.images.len()];
        for obs in tracks {
            observed[obs.image_index as usize] = true;
        }
        let read: Vec<usize> = (0..observed.len())
            .filter(|&image| observed[image] && images.get(image).copied().unwrap_or(false))
            .collect();
        let total = read.len() as u64;
        let mut positions: Vec<Option<Vec<[f32; 2]>>> = vec![None; observed.len()];
        for (done, &image) in read.iter().enumerate() {
            progress.check_cancel()?;
            progress.count(done as u64, Some(total), "images");
            positions[image] = Some(self.tracked_sift_positions(image)?);
        }
        progress.count(total, Some(total), "images");
        for (row, (obs, &feature)) in tracks.iter().zip(feature_indexes).enumerate() {
            if let Some(xy) = positions[obs.image_index as usize]
                .as_ref()
                .and_then(|p| p.get(feature as usize))
            {
                pixels[[row, 0]] = xy[0];
                pixels[[row, 1]] = xy[1];
            }
        }
        Ok(Cow::Owned(pixels))
    }

    /// The `embedded_patches` case of
    /// [`Self::compute_observation_reprojection_errors`]: one
    /// `(observation_row, error_px)` pair for each row of `tracks` that lands
    /// in `image_index`, measured against that row's inline keypoint.
    ///
    /// This is a scan over every observation, O(M) per image, because the mode
    /// keeps no per-image index of its observations.
    fn embedded_observation_reprojection_errors(&self, image_index: usize) -> Vec<(u32, f32)> {
        let Some(keypoints_xy) = self.keypoints_xy() else {
            return Vec::new();
        };
        let image = &self.image_set.images[image_index];
        let intrinsics = self.image_intrinsics(image_index);
        let camera: &CameraIntrinsics = &intrinsics;
        self.point_set
            .tracks
            .iter()
            .enumerate()
            .filter(|(_, obs)| obs.image_index as usize == image_index)
            .map(|(row, obs)| {
                let point = &self.point_set.points[obs.point_index as usize];
                let error = observation_reprojection_error(
                    &image.quaternion_wxyz,
                    &image.translation_xyz,
                    camera,
                    &point.position,
                    point.is_at_infinity(),
                    [keypoints_xy[[row, 0]] as f64, keypoints_xy[[row, 1]] as f64],
                )
                // Point behind the camera: no defined reprojection.
                .map_or(f32::NAN, |e| e as f32);
                (row as u32, error)
            })
            .collect()
    }

    /// Root-mean-square reprojection error (px) per point from the
    /// reconstruction's inline `keypoints_xy` -- one entry per point, parallel
    /// to `points`. Each observation reprojects its point through the observing
    /// camera and measures pixel distance to the inline keypoint; points at
    /// infinity project their bearing (translation-free). A point with no valid
    /// (in-front) observation gets `0.0`.
    ///
    /// Returns `None` when the reconstruction carries no inline column -- a
    /// `sift_files` one without the column, whose 2D observations live in
    /// external `.sift` files and must be read via
    /// [`Self::compute_observation_reprojection_errors`] instead.
    fn inline_point_reprojection_errors(&self) -> Option<Vec<f32>> {
        let keypoints_xy = self.keypoints_xy()?;
        let intrinsics = self.image_set.all_image_intrinsics();
        let out = (0..self.point_set.points.len())
            .map(|point_idx| self.inline_point_error(keypoints_xy, &intrinsics, point_idx))
            .collect();
        Some(out)
    }

    /// The RMS reprojection error (px) of point `point_idx` against the inline
    /// `keypoints_xy` column, by [`rms_reprojection_error_px`]. `intrinsics`
    /// is [`super::ImageSet::all_image_intrinsics`] of this value.
    fn inline_point_error(
        &self,
        keypoints_xy: &Array2<f32>,
        intrinsics: &[Cow<'_, CameraIntrinsics>],
        point_idx: usize,
    ) -> f32 {
        let start = self.point_set.observation_offsets[point_idx];
        let observations = self
            .observations_for_point(point_idx)
            .expect("every caller passes a point index of the point set")
            .iter()
            .enumerate()
            .map(|(k, obs)| {
                let row = start + k;
                (
                    obs.image_index as usize,
                    [keypoints_xy[[row, 0]] as f64, keypoints_xy[[row, 1]] as f64],
                )
            });
        rms_reprojection_error_px(
            &self.image_set,
            intrinsics,
            &self.point_set.points[point_idx],
            observations,
        )
    }

    /// Set the RMS reprojection error of each point `points[i]` marks from the
    /// inline `keypoints_xy` column, leaving the other points' errors as they
    /// are. `points` has one entry per point. Only the marked points are
    /// measured, so an edit that touches a few points of a large
    /// reconstruction costs only those points' observations.
    ///
    /// For an edit that changes some points' tracks and knows which: it reads
    /// no `.sift` file, so a value without the inline column is left
    /// unchanged and the call returns `false`. Scored as
    /// [`Self::recompute_point_errors`] scores, so a point with no observation
    /// that projects stores `0.0`.
    pub(crate) fn rescore_points_from_inline_keypoints(&mut self, points: &[bool]) -> bool {
        if !points.iter().any(|&p| p) {
            return true;
        }
        let Some(keypoints_xy) = self.keypoints_xy() else {
            return false;
        };
        let intrinsics = self.image_set.all_image_intrinsics();
        let errors: Vec<(usize, f32)> = points
            .iter()
            .enumerate()
            .filter(|&(_, &rescore)| rescore)
            .map(|(p, _)| (p, self.inline_point_error(keypoints_xy, &intrinsics, p)))
            .collect();
        for (p, error) in errors {
            self.point_set.points[p].rms_reprojection_error = error;
        }
        true
    }

    /// Set the RMS reprojection error of each point `points[i]` marks, from
    /// wherever its observations' pixels are: the inline `keypoints_xy`
    /// column when the value carries one, and otherwise the `.sift` files of
    /// the images the marked points are seen in, read only for those images.
    /// The other points keep their errors. `points` has one entry per point.
    ///
    /// For an edit that removed some points' observations and knows which,
    /// whatever the value's feature source. Scored as
    /// [`Self::recompute_point_errors`] scores, so a point with no observation
    /// that projects stores `0.0`.
    ///
    /// `progress` receives a count of the `images` whose `.sift` file is read,
    /// where any is, and then a count of the marked `points` scored, each in a
    /// share of the range of its own. The cancel flag is read before each
    /// `.sift` read and between blocks of [`OBSERVATION_BLOCK`] observations.
    /// The errors are written once all are computed, so a call that fails or
    /// is cancelled leaves every point as it was.
    ///
    /// # Errors
    ///
    /// [`ReconstructionError::SiftRead`] when a `.sift` file cannot be read,
    /// and [`ReconstructionError::Cancelled`] when `progress` was cancelled.
    pub(crate) fn rescore_points(
        &mut self,
        points: &[bool],
        progress: &Progress<'_>,
    ) -> Result<(), ReconstructionError> {
        progress.check_cancel()?;
        let marked: Vec<usize> = (0..points.len()).filter(|&p| points[p]).collect();
        if marked.is_empty() {
            progress.set_fraction(1.0);
            return Ok(());
        }
        let inline = self.keypoints_xy().is_some();
        let [_, score_share] = READ_AND_SCORE;
        let [p_read, p_score] = progress.split(if inline {
            [0.0, score_share]
        } else {
            READ_AND_SCORE
        });
        let mut images = vec![false; self.image_set.images.len()];
        for observation in &self.point_set.tracks {
            if points[observation.point_index as usize] {
                images[observation.image_index as usize] = true;
            }
        }
        let pixels = self.observation_pixels(&images, &p_read)?;
        let intrinsics = self.image_set.all_image_intrinsics();
        let mut offsets = Vec::with_capacity(marked.len() + 1);
        offsets.push(0);
        let mut observation_count = 0;
        for &p in &marked {
            observation_count +=
                self.point_set.observation_offsets[p + 1] - self.point_set.observation_offsets[p];
            offsets.push(observation_count);
        }
        let total = marked.len() as u64;
        let mut errors: Vec<f32> = Vec::with_capacity(marked.len());
        for block in track_blocks(&offsets, OBSERVATION_BLOCK) {
            p_score.check_cancel()?;
            p_score.count(block.start as u64, Some(total), "points");
            errors.extend(marked[block].iter().map(|&p| {
                if inline {
                    return self.inline_point_error(&pixels, &intrinsics, p);
                }
                let start = self.point_set.observation_offsets[p];
                let observations = self
                    .observations_for_point(p)
                    .expect("points has one entry per point")
                    .iter()
                    .enumerate()
                    .map(|(k, obs)| {
                        let row = start + k;
                        (
                            obs.image_index as usize,
                            [pixels[[row, 0]] as f64, pixels[[row, 1]] as f64],
                        )
                    })
                    .filter(|(_, xy)| xy[0].is_finite() && xy[1].is_finite());
                rms_reprojection_error_px(
                    &self.image_set,
                    &intrinsics,
                    &self.point_set.points[p],
                    observations,
                )
            }));
        }
        p_score.count(total, Some(total), "points");
        drop(intrinsics);
        drop(pixels);
        for (p, error) in marked.into_iter().zip(errors) {
            self.point_set.points[p].rms_reprojection_error = error;
        }
        Ok(())
    }

    /// Recompute per-point root-mean-square reprojection errors from scratch.
    ///
    /// For each image, loads feature positions from the `.sift` file and
    /// reprojects all observed 3D points through the camera model. Each
    /// point's `rms_reprojection_error` is set to the root mean square of the
    /// pixel-space reprojection errors of all its observations: the square
    /// root of the mean of their squares. Points with no valid observations
    /// (e.g., all behind camera) get `rms_reprojection_error = 0.0`. Points
    /// at infinity are scored like finite ones, through their bearing.
    ///
    /// This replaces any errors read from COLMAP/GLOMAP binary files,
    /// which may use different coordinate conventions (the standalone GLOMAP
    /// binary stores errors in normalized image coordinates, not pixels).
    ///
    /// A reconstruction carrying inline `keypoints_xy` -- every
    /// `embedded_patches` one, and a `sift_files` one that carries it --
    /// uses those directly and reads no `.sift` file.
    pub fn recompute_point_errors(&mut self) -> Result<(), ReconstructionError> {
        if let Some(errors) = self.inline_point_reprojection_errors() {
            for (pt, error) in self.point_set.points.iter_mut().zip(errors) {
                pt.rms_reprojection_error = error;
            }
            return Ok(());
        }

        let num_points = self.point_set.points.len();
        let mut error_sums = vec![0.0f64; num_points];
        let mut error_counts = vec![0u32; num_points];

        for img_idx in 0..self.image_set.images.len() {
            let results = self.compute_observation_reprojection_errors(img_idx)?;
            let feat_to_point = &self.point_set.image_feature_to_point[img_idx];
            for (feat_idx, error) in results {
                if error.is_nan() {
                    continue;
                }
                if let Some(&point_idx) = feat_to_point.get(&feat_idx) {
                    error_sums[point_idx as usize] += (error as f64).powi(2);
                    error_counts[point_idx as usize] += 1;
                }
            }
        }

        for i in 0..num_points {
            self.point_set.points[i].rms_reprojection_error = if error_counts[i] > 0 {
                (error_sums[i] / error_counts[i] as f64).sqrt() as f32
            } else {
                0.0
            };
        }

        Ok(())
    }

    /// Recompute root-mean-square reprojection errors for points at infinity
    /// only, leaving finite points' errors untouched.
    ///
    /// For a reconstruction whose points at infinity carry errors that describe
    /// something else (set by hand, or by a pass that changes `w` without
    /// recomputing errors): finite points keep their errors and `.sift` files
    /// are read only for images that observe a point at infinity.
    /// `classify_points_at_infinity` recomputes the errors of the points it
    /// changes itself, so it needs no call to this.
    pub fn recompute_infinity_point_errors(&mut self) -> Result<(), ReconstructionError> {
        let num_points = self.point_set.points.len();
        let is_infinity: Vec<bool> = self
            .point_set
            .points
            .iter()
            .map(|p| p.is_at_infinity())
            .collect();
        if !is_infinity.iter().any(|&b| b) {
            return Ok(());
        }

        // With an inline keypoint column there is nothing to read from disk;
        // recompute the infinity points' errors from it, leaving finite points
        // untouched.
        if let Some(errors) = self.inline_point_reprojection_errors() {
            for (i, &inf) in is_infinity.iter().enumerate() {
                if inf {
                    self.point_set.points[i].rms_reprojection_error = errors[i];
                }
            }
            return Ok(());
        }

        let mut error_sums = vec![0.0f64; num_points];
        let mut error_counts = vec![0u32; num_points];

        for img_idx in 0..self.image_set.images.len() {
            let feat_to_point = &self.point_set.image_feature_to_point[img_idx];
            // Skip images observing no point at infinity — avoids reading their
            // `.sift` file just to discard every observation.
            if !feat_to_point.values().any(|&p| is_infinity[p as usize]) {
                continue;
            }
            let results = self.compute_observation_reprojection_errors(img_idx)?;
            let feat_to_point = &self.point_set.image_feature_to_point[img_idx];
            for (feat_idx, error) in results {
                if error.is_nan() {
                    continue;
                }
                if let Some(&point_idx) = feat_to_point.get(&feat_idx) {
                    if is_infinity[point_idx as usize] {
                        error_sums[point_idx as usize] += (error as f64).powi(2);
                        error_counts[point_idx as usize] += 1;
                    }
                }
            }
        }

        for i in 0..num_points {
            if is_infinity[i] {
                self.point_set.points[i].rms_reprojection_error = if error_counts[i] > 0 {
                    (error_sums[i] / error_counts[i] as f64).sqrt() as f32
                } else {
                    0.0
                };
            }
        }

        Ok(())
    }

    /// Recompute the per-image depth statistics and histograms from the current
    /// poses, points, and tracks, and fill each missing normal. Uses the same
    /// [`sfmtool_sfmr_format::compute_depth_statistics`] function that `.sfmr` file
    /// writing uses.
    ///
    /// The normals follow the writer's rule: when the reconstruction carries
    /// normals, a point's normal is kept where it is set and filled where it
    /// is missing ([`sfmtool_sfmr_format::is_missing_normal`]: the zero
    /// vector, or within `1e-6` of it in squared norm). A finite point with a
    /// patch whose frame gives a normal is filled with that normal,
    /// `normalize(u × v)` by [`sfmtool_sfmr_format::patch_normal`], the one a
    /// version 16 file derives for it; any other finite point with the
    /// point's mean-viewing normal. A point at infinity has no mean-viewing
    /// normal, so a missing one stays zero. A reconstruction without normals
    /// gets none. A caller that wants every normal computed again from the
    /// geometry zeroes them first.
    ///
    /// `progress` is passed to that function, which counts the `images` whose
    /// statistics are done and reads the cancel flag as it goes. The results
    /// are written once all are computed, so a call that fails or is cancelled
    /// leaves the reconstruction as it was.
    ///
    /// # Errors
    ///
    /// [`ReconstructionError::Cancelled`] when `progress` was cancelled, and
    /// [`ReconstructionError::Unsupported`] when a track names an image or a
    /// point the reconstruction does not have.
    pub fn recompute_depth_statistics(
        &mut self,
        progress: &Progress<'_>,
    ) -> Result<(), ReconstructionError> {
        use ndarray::Array1;

        let image_count = self.image_set.images.len();
        let points3d_count = self.point_set.points.len();
        let observation_count = self.point_set.tracks.len();

        // Build columnar arrays from the reconstruction data
        let mut quaternions_wxyz = Array2::<f64>::zeros((image_count, 4));
        let mut translations_xyz = Array2::<f64>::zeros((image_count, 3));
        for (i, im) in self.image_set.images.iter().enumerate() {
            let q = im.quaternion_wxyz.quaternion();
            quaternions_wxyz[[i, 0]] = q.w;
            quaternions_wxyz[[i, 1]] = q.i;
            quaternions_wxyz[[i, 2]] = q.j;
            quaternions_wxyz[[i, 3]] = q.k;
            translations_xyz[[i, 0]] = im.translation_xyz.x;
            translations_xyz[[i, 1]] = im.translation_xyz.y;
            translations_xyz[[i, 2]] = im.translation_xyz.z;
        }

        let mut positions_xyzw = Array2::<f64>::zeros((points3d_count, 4));
        for (i, pt) in self.point_set.points.iter().enumerate() {
            positions_xyzw[[i, 0]] = pt.position.x;
            positions_xyzw[[i, 1]] = pt.position.y;
            positions_xyzw[[i, 2]] = pt.position.z;
            positions_xyzw[[i, 3]] = pt.w;
        }

        let mut image_indexes = Array1::<u32>::zeros(observation_count);
        let mut point_indexes = Array1::<u32>::zeros(observation_count);
        for (i, obs) in self.point_set.tracks.iter().enumerate() {
            image_indexes[i] = obs.image_index;
            point_indexes[i] = obs.point_index;
        }

        let result = sfmtool_sfmr_format::compute_depth_statistics(
            &quaternions_wxyz,
            &translations_xyz,
            &positions_xyzw,
            &image_indexes,
            &point_indexes,
            progress,
        )
        .map_err(|e| match e {
            sfmtool_sfmr_format::SfmrError::Cancelled(cancelled) => cancelled.into(),
            e => ReconstructionError::Unsupported(e.to_string()),
        })?;

        // Store results back
        self.image_set.depth_statistics = result.depth_statistics;
        let num_buckets = result.observed_depth_histogram_counts.ncols();
        self.image_set.depth_histogram_counts = (0..image_count)
            .map(|i| {
                (0..num_buckets)
                    .map(|j| result.observed_depth_histogram_counts[[i, j]])
                    .collect()
            })
            .collect();
        // Only materialize normals when this reconstruction carries them, and
        // only where one is missing, as a write does.
        if self.point_set.has_normals {
            let frames = self
                .point_set
                .patch_u_halfvec_xyz
                .as_ref()
                .zip(self.point_set.patch_v_halfvec_xyz.as_ref());
            for (i, pt) in self.point_set.points.iter_mut().enumerate() {
                if !sfmtool_sfmr_format::is_missing_normal(pt.normal.x, pt.normal.y, pt.normal.z) {
                    continue;
                }
                let from_frame = frames.and_then(|(u, v)| {
                    let row = |a: &Array2<f32>| [a[[i, 0]], a[[i, 1]], a[[i, 2]]];
                    let u = row(u);
                    (pt.w != 0.0 && sfmtool_sfmr_format::patch_frame_is_stored(u))
                        .then(|| sfmtool_sfmr_format::patch_normal(u, row(v)))
                        .flatten()
                });
                if let Some([x, y, z]) = from_frame {
                    pt.normal = Vector3::new(x, y, z);
                    continue;
                }
                pt.normal = Vector3::new(
                    result.mean_viewing_normals_xyz[[i, 0]],
                    result.mean_viewing_normals_xyz[[i, 1]],
                    result.mean_viewing_normals_xyz[[i, 2]],
                );
            }
        }

        Ok(())
    }
}

/// The RMS reprojection error (px) of `point` over `observations`, each an
/// image index into `image_set` and the pixel the observation stands at: the
/// square root of the mean of the squared
/// [`observation_reprojection_error`]s. An observation the camera cannot image
/// is left out, and a point with no observation left stores `0.0`. A point at
/// infinity projects its bearing.
///
/// The one per-point statistic behind [`SfmrReconstruction::recompute_point_errors`]
/// on the inline-keypoint path and the edits that score a point again.
///
/// Each observation is projected through its image's intrinsics, read from
/// `intrinsics`, which is [`super::ImageSet::all_image_intrinsics`] of
/// `image_set`, built once by a caller that scores many points.
pub(crate) fn rms_reprojection_error_px(
    image_set: &super::ImageSet,
    intrinsics: &[Cow<'_, CameraIntrinsics>],
    point: &super::Point3D,
    observations: impl IntoIterator<Item = (usize, [f64; 2])>,
) -> f32 {
    let mut sum = 0.0f64;
    let mut count = 0u32;
    for (image_index, observed) in observations {
        let image = &image_set.images[image_index];
        let camera = &intrinsics[image_index];
        if let Some(e) = observation_reprojection_error(
            &image.quaternion_wxyz,
            &image.translation_xyz,
            camera,
            &point.position,
            point.is_at_infinity(),
            observed,
        ) {
            sum += e * e;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64).sqrt() as f32
    }
}

/// Reprojection error (pixels) of one observation, or `None` when the camera
/// cannot image the point at all.
///
/// `rotation`/`translation` are the world→camera pose; `point` is the 3D point's
/// stored coordinate. A point at infinity (`at_infinity`) projects its bearing
/// direction through rotation + intrinsics only — the camera translation is
/// negligible at infinity — while a finite point projects `R·p + t`. Shared by
/// per-image error computation and points-at-infinity discovery so the two stay
/// in sync.
///
/// **"Cannot image" is the camera model's decision, not a hard-coded
/// half-space.** The camera-frame point goes through
/// [`CameraIntrinsics::ray_to_pixel`] and that function's `None` is the
/// domain: the cheirality half-space plus the distortion polynomial's
/// invertible branch for the perspective family, the imaged sphere for an
/// equidistant map. So a fisheye observation past 90° off axis is scored like
/// any other, and a distorted perspective ray beyond the polynomial's
/// principal branch is rejected rather than scored against its ghost
/// projection.
pub(crate) fn observation_reprojection_error(
    rotation: &UnitQuaternion<f64>,
    translation: &Vector3<f64>,
    camera: &CameraIntrinsics,
    point: &Point3<f64>,
    at_infinity: bool,
    observed_xy: [f64; 2],
) -> Option<f64> {
    let [du, dv] = observation_reprojection_residual(
        rotation,
        translation,
        camera,
        point,
        at_infinity,
        observed_xy,
    )?;
    Some((du * du + dv * dv).sqrt())
}

/// The pixel offset `(du, dv)` from an observation to its point's projection,
/// whose length is [`observation_reprojection_error`]; `None` where that is.
pub(crate) fn observation_reprojection_residual(
    rotation: &UnitQuaternion<f64>,
    translation: &Vector3<f64>,
    camera: &CameraIntrinsics,
    point: &Point3<f64>,
    at_infinity: bool,
    observed_xy: [f64; 2],
) -> Option<[f64; 2]> {
    let p_cam = if at_infinity {
        rotation * point.coords
    } else {
        rotation * point.coords + translation
    };
    let (u_proj, v_proj) = camera.ray_to_pixel([p_cam.x, p_cam.y, p_cam.z])?;
    Some(camera.pixel_offset(observed_xy, [u_proj, v_proj]))
}
