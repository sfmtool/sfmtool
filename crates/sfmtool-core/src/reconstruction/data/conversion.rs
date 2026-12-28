// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The `.sfmr` file boundary for [`SfmrReconstruction`].
//!
//! Holds the round trip against [`sfmtool_sfmr_format::SfmrData`], the raw columnar I/O
//! representation: [`SfmrReconstruction::from_sfmr_data`] /
//! [`SfmrReconstruction::to_sfmr_data`] and the [`load`](SfmrReconstruction::load)
//! / [`save`](SfmrReconstruction::save) wrappers around them. Split out of
//! [`super`] so the data model and its serialization stay separable; the type
//! definitions and accessors live there.

use std::path::Path;
use std::sync::Arc;

use nalgebra::{Point3, UnitQuaternion, Vector3};

use sfmtool_archive_io::row_major_elements;
use sfmtool_sfmr_format::{
    resolve_workspace_dir, SfmrCamera, SfmrData, SfmrError, FEATURE_SOURCE_EMBEDDED_PATCHES,
    NO_REFERENCE_OBSERVATION,
};

use crate::camera::intrinsics::IntrinsicAdjustment;
use crate::camera::CameraIntrinsics;
use crate::features::sift::{ImageReadings, ImageToGray};
use crate::progress::Progress;
use crate::progress_note;
use crate::reconstruction::colour_model::StoredColourModel;

use super::{
    compute_observation_offsets, count_points_at_infinity, ImageSet, ObservationSource,
    PerImageAdjustments, Point3D, PointConstraintColumns, PointSet, SfmrImage, SfmrReconstruction,
    SiftKeypointFill, TrackObservation,
};

/// Unit quaternion from raw WXYZ components, keeping the caller's bits when
/// they are already unit.
///
/// [`UnitQuaternion::new_normalize`] divides by the computed norm even when
/// the input is a unit quaternion, and because `‖q‖` itself rounds to
/// `1 ± ε`, the division can move every component by one ULP. A
/// reconstruction that merely round-trips its poses (load → save, or
/// `clone_with_changes` fed the accessors' own arrays) would then not compare
/// bit-equal to its source. So: when every component of the normalized result
/// is within `4 ε` of the input — i.e. the input was already unit to working
/// precision — the input bits are kept verbatim; otherwise the normalized
/// value is returned exactly as before. Non-finite and zero inputs take the
/// normalize path unchanged (its NaNs fail the closeness test).
pub fn unit_quaternion_preserving(qw: f64, qx: f64, qy: f64, qz: f64) -> UnitQuaternion<f64> {
    let q = nalgebra::Quaternion::new(qw, qx, qy, qz);
    let normalized = UnitQuaternion::new_normalize(q);
    let tol = 4.0 * f64::EPSILON;
    let close = normalized
        .as_ref()
        .coords
        .iter()
        .zip(q.coords.iter())
        .all(|(a, b)| (a - b).abs() <= tol);
    if close {
        UnitQuaternion::new_unchecked(q)
    } else {
        normalized
    }
}

/// Check that every column [`SfmrReconstruction::from_sfmr_data`] reads by the
/// metadata's counts has the rows and the width they call for. The other
/// columns are checked on the value it builds.
///
/// The depth histogram may be larger: a write computes that column again rather
/// than storing the caller's, so it takes one of any shape, and only a smaller
/// one would be read past its end here.
fn check_column_shapes(data: &SfmrData) -> Result<(), SfmrError> {
    let n = data.metadata.image_count as usize;
    let p = data.metadata.point_count as usize;
    let m = data.metadata.observation_count as usize;
    let buckets = data.depth_statistics.num_histogram_buckets as usize;
    let histogram = data.observed_depth_histogram_counts.shape();
    if histogram[0] < n || histogram[1] < buckets {
        return Err(SfmrError::ShapeMismatch(format!(
            "observed_depth_histogram_counts has shape {histogram:?}, smaller than \
             {:?}, for {n} images and {buckets} buckets",
            [n, buckets]
        )));
    }
    let columns: [(&str, &[usize], &[usize]); 10] = [
        ("camera_indexes", data.camera_indexes.shape(), &[n]),
        ("quaternions_wxyz", data.quaternions_wxyz.shape(), &[n, 4]),
        ("translations_xyz", data.translations_xyz.shape(), &[n, 3]),
        ("positions_xyzw", data.positions_xyzw.shape(), &[p, 4]),
        ("colors_rgb", data.colors_rgb.shape(), &[p, 3]),
        (
            "reprojection_errors",
            data.reprojection_errors.shape(),
            &[p],
        ),
        ("observation_counts", data.observation_counts.shape(), &[p]),
        ("image_indexes", data.image_indexes.shape(), &[m]),
        ("point_indexes", data.point_indexes.shape(), &[m]),
        (
            "normals_xyz",
            data.normals_xyz.as_ref().map_or(&[], |c| c.shape()),
            if data.normals_xyz.is_some() {
                &[p, 3]
            } else {
                &[]
            },
        ),
    ];
    for (name, shape, expected) in columns {
        if shape != expected {
            return Err(SfmrError::ShapeMismatch(format!(
                "{name} has shape {shape:?}, not {expected:?}, for {n} images, {p} points and \
                 {m} observations"
            )));
        }
    }
    Ok(())
}

impl SfmrReconstruction {
    /// Load a reconstruction from a `.sfmr` file.
    ///
    /// Resolves the workspace directory using the strategy from the spec:
    /// 1. Try `workspace.relative_path` from the `.sfmr` file's directory
    /// 2. Fall back to `workspace.absolute_path`
    /// 3. Fall back to searching upward from the `.sfmr` file for `.sfm-workspace.json`
    ///
    /// A file of a version the reader no longer reads is refused with
    /// [`SfmrError::VersionNoLongerRead`], whose message names the release to
    /// upgrade it with. Every error names the file.
    ///
    /// `progress` is where this call names the stages an open divides into:
    /// `read`, the archive entries and the decompression
    /// [`sfmtool_sfmr_format::read_sfmr`] does; `derive`, the columns becoming
    /// the in-memory value and its derived indexes; and `keypoints`, below.
    /// The `read` says how much it read and the `derive` how many observations
    /// came out, both of which the code already knows. Pass
    /// `&Progress::none()` to report nothing, which is one branch per report
    /// and no behaviour change at all.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sfmtool_core::progress::Progress;
    /// use sfmtool_core::SfmrReconstruction;
    /// # fn run(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    /// let recon = SfmrReconstruction::load(path, &Progress::none())?;
    /// println!("{} points", recon.point_count());
    /// # Ok(())
    /// # }
    /// ```
    pub fn load(path: &Path, progress: &Progress<'_>) -> Result<Self, SfmrError> {
        let data = {
            let mut phase = progress.phase("read");
            let data = sfmtool_sfmr_format::read_sfmr(path)?;
            progress_note!(
                phase,
                "{} points, {} images",
                data.metadata.point_count,
                data.metadata.image_count
            );
            data
        };
        // read_sfmr resolves workspace best-effort; here we require it
        let workspace_dir = match data.workspace_dir {
            Some(ref dir) => dir.clone(),
            None => resolve_workspace_dir(path, &data.metadata)?,
        };
        let mut recon = {
            let mut phase = progress.phase("derive");
            let recon = Self::from_sfmr_data(data).map_err(|e| e.in_file(path))?;
            progress_note!(phase, "{} observations", recon.point_set.tracks.len());
            recon
        };
        recon.workspace_dir = workspace_dir;
        // A version 16 `sift_files` file written without the inline keypoint
        // column gets it here, so every consumer reads observation pixels the
        // same way. When a `.sift` is missing or is a different extraction the
        // value loads without the column, as the file has it, and `save`
        // refuses to write it.
        let mut fill = progress.phase("keypoints");
        match recon.fill_keypoints_from_sift(&fill) {
            SiftKeypointFill::Filled => drop(fill),
            SiftKeypointFill::Unavailable { reason, .. } => {
                progress_note!(fill, "not filled: {reason}");
            }
            SiftKeypointFill::AlreadyPresent
            | SiftKeypointFill::NotSiftFiles
            | SiftKeypointFill::Cancelled => fill.cancel(),
        }
        Ok(recon)
    }

    /// Save this reconstruction to a `.sfmr` file.
    ///
    /// The write preserves the in-memory `normal` of every point that
    /// has one, recomputing only the missing (zero) normals from geometry — so
    /// normals a consumer has set (e.g. `sfm xform --refine-normals`) survive the
    /// round trip. Depth statistics and histograms are still recomputed.
    ///
    /// The writer stamps the write timestamp and it is returned as the write
    /// record, so there is no second place that spells the clock. The value
    /// itself is untouched: the timestamp is about the act of writing, not the
    /// content, so a shared base can be saved without cloning it. The same
    /// goes for the readings the file stores as `float16`: the writer
    /// rounds them in the copy it writes, and this value keeps its `f32`
    /// values, which [`Self::content_xxh128`] hashes through the same
    /// rounding.
    ///
    /// The file stores every image's sharpness and gradient structure tensor.
    /// A value that does not hold them for every image, such as one a solve
    /// or an import built, has them gathered for the write by
    /// [`Self::gather_image_readings`] (its own rows first, then each image's
    /// `.sift`, then its photograph), in a phase `image readings` of
    /// `progress` that counts the images; the value is not changed. When an
    /// image has none of the three, nothing is written and the error names
    /// each such image ([`SfmrError::InvalidFormat`] carrying the
    /// [`ImageReadingsError`](crate::reconstruction::image_readings::ImageReadingsError)
    /// message). A `progress` cancelled before the file is written, during
    /// the gather or as it ends, stops the save and writes nothing, returning
    /// [`SfmrError::Io`] of kind
    /// [`Interrupted`](std::io::ErrorKind::Interrupted).
    ///
    /// The file also stores every observation's pixel in
    /// `tracks/keypoints_xy`. A `sift_files` value without that column, as
    /// one read from a version 16 file whose `.sift` files [`Self::load`]
    /// could not read, has it read for the write from the `.sift` files
    /// ([`Self::fill_keypoints_from_sift`] states when they can supply it), in
    /// a phase `keypoints` of `progress`; the value is not changed. When they
    /// cannot, nothing is written and the error
    /// ([`SfmrError::InvalidFormat`]) names the `.sift` file and why, and says
    /// to restore the `.sift` files the reconstruction was made with. Pass
    /// `&Progress::none()` to report nothing.
    pub fn save(
        &self,
        path: &Path,
        progress: &Progress<'_>,
    ) -> Result<sfmtool_sfmr_format::WriteRecord, SfmrError> {
        let mut data = self.to_sfmr_data();
        if data.image_readings.is_none() {
            let phase = progress.phase("image readings");
            let gathered = self.gather_image_readings(&phase).map_err(|e| match e {
                crate::reconstruction::image_readings::ImageReadingsError::Cancelled => {
                    SfmrError::Io(std::io::Error::new(
                        std::io::ErrorKind::Interrupted,
                        e.to_string(),
                    ))
                }
                e => SfmrError::InvalidFormat(e.to_string()),
            })?;
            data.image_readings = Some(gathered.to_columns());
        }
        if data.keypoints_xy.is_none() {
            data.keypoints_xy = self.keypoints_for_save(progress)?;
        }
        // A cancel that arrives as the gather ends, after its last check,
        // still writes nothing.
        if progress.check_cancel().is_err() {
            return Err(SfmrError::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "the save was cancelled before the file was written",
            )));
        }
        sfmtool_sfmr_format::write_sfmr(path, &mut data)?;
        Ok(sfmtool_sfmr_format::WriteRecord {
            timestamp: data.metadata.timestamp,
        })
    }

    /// The inline keypoints [`Self::save`] writes for a `sift_files` value
    /// that carries none, read from its `.sift` files in a phase `keypoints`
    /// of `progress`; `None` for a value that carries them or is
    /// `embedded_patches`. The error is the one the save returns: a
    /// cancellation, or [`SfmrError::InvalidFormat`] naming the `.sift` file
    /// that could not supply them and saying to restore the `.sift` files.
    pub(crate) fn keypoints_for_save(
        &self,
        progress: &Progress<'_>,
    ) -> Result<Option<ndarray::Array2<f32>>, SfmrError> {
        match (&self.point_set.observations, &self.point_set.keypoints_xy) {
            (ObservationSource::SiftFiles { .. }, None) => {}
            _ => return Ok(None),
        }
        let phase = progress.phase("keypoints");
        match self.sift_keypoint_column(&phase) {
            Ok(column) => Ok(Some(column)),
            Err(SiftKeypointFill::Unavailable { reason, .. }) => {
                Err(SfmrError::InvalidFormat(format!(
                    "a .sfmr file stores every observation's pixel in tracks/keypoints_xy, \
                     and this sift_files reconstruction does not carry them, so they were \
                     read from its .sift files, which could not supply them: {reason}. \
                     Restore the .sift files this reconstruction was made with, then save \
                     it again"
                )))
            }
            // Cancelled; `NotSiftFiles` and `AlreadyPresent` were answered above.
            Err(_) => Err(SfmrError::Io(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "the read of the inline keypoints from the .sift files was cancelled",
            ))),
        }
    }

    /// A copy of this value for a caller that is about to change it.
    ///
    /// [`Clone`] with the content hashes left behind. They name the file this
    /// value was read from, and a caller taking this copy is about to make it
    /// something that file does not hold; carrying them onto changed content
    /// would have `base_content_hash` name the wrong file, and every
    /// `pt3d_<hash>_<index>` minted from it would name rows in that one.
    ///
    /// Every edit that derives a new reconstruction from an existing one starts
    /// here. A plain `clone` is right only when the copy will stay equal to the
    /// original.
    pub fn clone_for_edit(&self) -> Self {
        SfmrReconstruction {
            content_hash: sfmtool_sfmr_format::ContentHash::default(),
            ..self.clone()
        }
    }

    /// The content hashes a [`save`](Self::save) of this value would write,
    /// computed from the value alone without touching the filesystem.
    ///
    /// The hash is a function of the bytes the writer emits, and this runs the
    /// writer over an in-memory archive that is then discarded, so the returned
    /// [`sfmtool_sfmr_format::ContentHash`] is byte-for-byte the one a save of this
    /// value stores -- including the normalisations a write performs on its way
    /// (tracks sorted, format version and infinity count refreshed, depth
    /// statistics and missing normals recomputed). Those normalisations happen
    /// on the temporary [`SfmrData`] copy, so `self` is unchanged.
    ///
    /// A value that lacks the image readings of some image, as one a solve or
    /// an import built does, is hashed without the reading columns,
    /// while a save gathers them first
    /// ([`Self::gather_image_readings`]), so the hash it stores is another
    /// one; call [`Self::fill_image_readings`] first for the two to agree, as
    /// SfM Explorer does before it records the version a save writes. The
    /// same goes for a `sift_files` value without its inline keypoints, as
    /// one read from a version 16 file whose `.sift` files could not supply
    /// them: it is hashed without the column, while a save reads it from the
    /// `.sift` files first; call [`Self::fill_keypoints_from_sift`] first for
    /// the two to agree.
    ///
    /// Apart from those two, the equality holds against a save that writes
    /// this value as it stands. A caller that stamps new metadata (an
    /// operation name, say) between hashing and saving changes the metadata
    /// section and so changes the hash; stamp first, then hash. The write
    /// timestamp is not such a value: the writer stamps it, and it lives
    /// outside every section digest.
    ///
    /// The cost is one serialisation of the whole value, and the hashing of the
    /// bytes it produces. Nothing is compressed: the hash is over the
    /// uncompressed bytes, so the hash-only sink drops every entry it is handed
    /// rather than deflating it.
    ///
    /// The depth statistics are **not** recomputed, which is what keeps this
    /// affordable: they cost a pass over every observation, and they are a
    /// derived section that `content_xxh128` is not taken over. Skipping them
    /// cannot change the answer. The one thing a write
    /// still does here is fill in missing normals, which are hashed, and the
    /// writer pays for that pass only when a normal is actually absent.
    pub fn content_xxh128(&self) -> Result<sfmtool_sfmr_format::ContentHash, SfmrError> {
        let mut data = self.to_sfmr_data();
        let options = sfmtool_sfmr_format::WriteOptions {
            skip_recompute_depth_stats: true,
            ..Default::default()
        };
        sfmtool_sfmr_format::content_hash_of(&mut data, &options)
    }

    /// Convert from the raw columnar I/O representation.
    ///
    /// A value that holds the patch surface ([`SfmrData::patch_surface`])
    /// gives a reconstruction that holds it ([`PointSet::patch_surface`]),
    /// checked against the format's rules, since the raw PyO3 `from_data`
    /// builder reaches here without the reader's checks.
    ///
    /// Track rows that are not in point order are sorted, as a write sorts them
    /// ([`sfmtool_sfmr_format::ensure_tracks_sorted`]). Rows that are in point
    /// order keep the order they have within each point.
    ///
    /// # Errors
    ///
    /// [`SfmrError::ShapeMismatch`] when a column does not have the rows and
    /// width that the metadata's counts call for, and
    /// [`SfmrError::InvalidFormat`] when a value breaks a rule: among them a
    /// camera index past the cameras, a track row that names an image or a
    /// point that is not there, and an observation count that is not the number
    /// of track rows that name its point. The message names the column and the
    /// row.
    ///
    /// [`PointSet::patch_surface`]: super::PointSet::patch_surface
    pub fn from_sfmr_data(mut data: SfmrData) -> Result<Self, SfmrError> {
        // Both observation sources load; the mode picks which columns the
        // `ObservationSource` enum carries (built at the end).
        let is_embedded = data.metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES;

        let image_count = data.metadata.image_count as usize;
        let point_count = data.metadata.point_count as usize;
        let observation_count = data.metadata.observation_count as usize;
        let num_buckets = data.depth_statistics.num_histogram_buckets as usize;

        // One name per image, none repeated, as the format reader checks
        // them: the raw PyO3 `from_data` builder reaches here unchecked, and
        // everything that finds an image by its name relies on there being
        // one.
        if data.image_names.len() != image_count {
            return Err(SfmrError::ShapeMismatch(format!(
                "image names count {} != image_count {image_count}",
                data.image_names.len()
            )));
        }
        sfmtool_archive_io::validate_unique_image_names(&data.image_names)
            .map_err(SfmrError::InvalidFormat)?;
        // Every loop below reads these columns by the metadata's counts, and
        // each image's camera by its index.
        check_column_shapes(&data)?;
        sfmtool_sfmr_format::validate_camera_indexes(
            &row_major_elements(&data.camera_indexes),
            data.cameras.len(),
        )
        .map_err(SfmrError::InvalidFormat)?;
        if !data.point_indexes.iter().is_sorted() {
            sfmtool_sfmr_format::ensure_tracks_sorted(&mut data);
        }

        // The per-image intrinsic adjustments, checked against the cameras that
        // list them before any row is read: the format reader has done so for
        // a file, and the raw PyO3 `from_data` builder reaches here unchecked.
        sfmtool_sfmr_format::validate_per_image_adjustments(
            &data.cameras,
            data.camera_indexes.as_standard_layout().as_slice().unwrap(),
            data.focal_adjustments.as_ref(),
            data.principal_point_adjustments_xy.as_ref(),
            data.radial_bspline_adjustments.as_ref(),
            data.rolling_shutter_rates_xyz.as_ref(),
        )
        .map_err(SfmrError::InvalidFormat)?;
        let per_image_adjustments: Vec<PerImageAdjustments> = data
            .cameras
            .iter()
            .map(|c| {
                PerImageAdjustments::from_names(&c.per_image_adjustments).map(|p| {
                    PerImageAdjustments {
                        rolling_shutter_scanlines: c.rolling_shutter_scanlines,
                        ..p
                    }
                })
            })
            .collect::<Result<_, _>>()
            .map_err(SfmrError::InvalidFormat)?;
        // The image readings, checked as the format reader checks them (the
        // raw PyO3 `from_data` builder reaches here unchecked), with the
        // conversion's formula parsed, which the format crate leaves to here.
        let (image_to_gray, image_readings) = match &data.image_readings {
            None => (None, None),
            Some(readings) => {
                sfmtool_sfmr_format::validate_image_readings(readings, image_count)
                    .map_err(SfmrError::InvalidFormat)?;
                let image_to_gray = ImageToGray::from_json(&readings.image_to_gray)
                    .map_err(|e| SfmrError::InvalidFormat(format!("images/metadata.json {e}")))?;
                (Some(image_to_gray), Some(readings))
            }
        };
        // Empty when no camera varies anything or has a scanlines setting.
        let per_image_adjustments = if per_image_adjustments.iter().any(|p| p.is_set()) {
            per_image_adjustments
        } else {
            Vec::new()
        };

        // Convert images
        let mut images = Vec::with_capacity(image_count);
        for i in 0..image_count {
            let qw = data.quaternions_wxyz[[i, 0]];
            let qx = data.quaternions_wxyz[[i, 1]];
            let qy = data.quaternions_wxyz[[i, 2]];
            let qz = data.quaternions_wxyz[[i, 3]];
            let quaternion = unit_quaternion_preserving(qw, qx, qy, qz);

            let tx = data.translations_xyz[[i, 0]];
            let ty = data.translations_xyz[[i, 1]];
            let tz = data.translations_xyz[[i, 2]];

            images.push(SfmrImage {
                name: data.image_names[i].clone(),
                camera_index: data.camera_indexes[i],
                quaternion_wxyz: quaternion,
                translation_xyz: Vector3::new(tx, ty, tz),
                // An absent column is every image at zero.
                intrinsic_adjustment: IntrinsicAdjustment {
                    focal: data.focal_adjustments.as_ref().map_or(0.0, |a| a[i]),
                    principal_point: data
                        .principal_point_adjustments_xy
                        .as_ref()
                        .map_or([0.0, 0.0], |a| [a[[i, 0]], a[[i, 1]]]),
                    radial_bspline: data
                        .radial_bspline_adjustments
                        .as_ref()
                        .map_or([0.0, 0.0], |a| [a[[i, 0]], a[[i, 1]]]),
                    rolling_shutter: data
                        .rolling_shutter_rates_xyz
                        .as_ref()
                        .map_or([0.0; 3], |a| [a[[i, 0]], a[[i, 1]], a[[i, 2]]]),
                },
                readings: image_readings.map(|r| {
                    let t = &r.gradient_structure_tensors_xx_yy_xy;
                    ImageReadings {
                        sharpness: r.sharpness[i],
                        gradient_structure_tensor_xx_yy_xy: [t[[i, 0]], t[[i, 1]], t[[i, 2]]],
                    }
                }),
            });
        }

        // Convert points. On-disk positions are homogeneous (x, y, z, w);
        // normalise into the ergonomic form — a finite point stores its
        // Euclidean position with w = 1, a point at infinity stores a
        // unit-length direction with w = 0.
        let has_normals = data.normals_xyz.is_some();
        let mut points = Vec::with_capacity(point_count);
        for i in 0..point_count {
            let x = data.positions_xyzw[[i, 0]];
            let y = data.positions_xyzw[[i, 1]];
            let z = data.positions_xyzw[[i, 2]];
            let w = data.positions_xyzw[[i, 3]];
            let (position, w) = if w != 0.0 {
                (Point3::new(x / w, y / w, z / w), 1.0)
            } else {
                let dir = Vector3::new(x, y, z);
                let norm = dir.norm();
                let unit = if norm > 0.0 { dir / norm } else { dir };
                (Point3::from(unit), 0.0)
            };
            // No normals array → leave each point's normal zero.
            let normal = match &data.normals_xyz {
                Some(n) => Vector3::new(n[[i, 0]], n[[i, 1]], n[[i, 2]]),
                None => Vector3::zeros(),
            };
            points.push(Point3D {
                position,
                w,
                color: [
                    data.colors_rgb[[i, 0]],
                    data.colors_rgb[[i, 1]],
                    data.colors_rgb[[i, 2]],
                ],
                rms_reprojection_error: data.reprojection_errors[i],
                normal,
            });
        }

        // Convert tracks (the mode-specific column is held in `observations`).
        let mut tracks = Vec::with_capacity(observation_count);
        for i in 0..observation_count {
            tracks.push(TrackObservation {
                image_index: data.image_indexes[i],
                point_index: data.point_indexes[i],
            });
        }

        // Build the observation-source columns from the mode-appropriate arrays.
        // Both modes state each observation's pixel inline, an `embedded_patches`
        // file always and a `sift_files` one in every version 17 or 18 file; a version
        // 16 `sift_files` file may not, and its `None` rides straight through.
        if is_embedded && data.keypoints_xy.is_none() {
            return Err(SfmrError::InvalidFormat(
                "embedded_patches file missing keypoints_xy".into(),
            ));
        }
        let keypoints_xy = data.keypoints_xy;
        let observations = if is_embedded {
            ObservationSource::EmbeddedPatches {
                image_file_hashes: data.image_file_hashes.ok_or_else(|| {
                    SfmrError::InvalidFormat(
                        "embedded_patches file missing image_file_hashes".into(),
                    )
                })?,
            }
        } else {
            ObservationSource::SiftFiles {
                feature_indexes: data
                    .feature_indexes
                    .ok_or_else(|| {
                        SfmrError::InvalidFormat("sift_files file missing feature_indexes".into())
                    })?
                    .to_vec(),
                feature_tool_hashes: data.feature_tool_hashes.ok_or_else(|| {
                    SfmrError::InvalidFormat("sift_files file missing feature_tool_hashes".into())
                })?,
                sift_content_hashes: data.sift_content_hashes.ok_or_else(|| {
                    SfmrError::InvalidFormat("sift_files file missing sift_content_hashes".into())
                })?,
            }
        };

        // Convert observation counts and compute prefix sum offsets
        let observation_counts = data.observation_counts.to_vec();
        let observation_offsets = compute_observation_offsets(&observation_counts);

        // Convert depth histogram counts: (N, num_buckets) array → Vec<Vec<u32>>
        let mut depth_histogram_counts = Vec::with_capacity(image_count);
        for i in 0..image_count {
            let row: Vec<u32> = (0..num_buckets)
                .map(|j| data.observed_depth_histogram_counts[[i, j]])
                .collect();
            depth_histogram_counts.push(row);
        }

        // Convert SfmrCamera (serialization type) → CameraIntrinsics (computation type)
        let cameras: Vec<CameraIntrinsics> = data
            .cameras
            .iter()
            .map(|c| {
                CameraIntrinsics::try_from(c).map_err(|e| {
                    SfmrError::InvalidFormat(format!("invalid camera intrinsics: {e}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Every image's adjustment has to be one its camera can be read
        // through. The format's rules above and the camera conversion refuse
        // every adjustment `check_adjustment` would, so this is a guard that
        // keeps a projection from panicking should the two ever disagree.
        for (i, image) in images.iter().enumerate() {
            let c = image.camera_index as usize;
            cameras[c]
                .check_adjustment(
                    &image.intrinsic_adjustment,
                    data.cameras[c].rolling_shutter_scanlines,
                )
                .map_err(|e| {
                    SfmrError::InvalidFormat(format!("image {i} ({}): {e}", image.name))
                })?;
        }

        // Physical distance measurements, checked against the images and
        // cameras before building the reconstruction: the format reader has
        // done so for a file, and the raw PyO3 `from_data` builder reaches here
        // unchecked.
        if !data.measurements.is_empty() {
            let image_camera_indexes: Vec<u32> = images.iter().map(|im| im.camera_index).collect();
            sfmtool_sfmr_format::validate_measurements(
                &data.measurements,
                &image_camera_indexes,
                &data.cameras,
            )
            .map_err(SfmrError::InvalidFormat)?;
        }
        // The annotations, for the same reason.
        if !data.annotations.is_empty() {
            let image_camera_indexes: Vec<u32> = images.iter().map(|im| im.camera_index).collect();
            sfmtool_sfmr_format::validate_annotations(
                &data.annotations,
                &image_camera_indexes,
                &data.cameras,
            )
            .map_err(SfmrError::InvalidFormat)?;
        }

        // The colour model, checked against the images and cameras: the
        // format reader has done so for a file, and the raw PyO3 `from_data`
        // builder reaches here unchecked. A value that holds none, or an
        // identity model of any counts, is the identity model with no image
        // calibrated.
        let colour_model = match &data.colour_model {
            Some(columns) if !columns.is_identity() => {
                // A caller's columns may spell a zero or a NaN another way
                // than a file does; a file's are canonical already.
                let mut columns = columns.clone();
                columns.canonicalize();
                StoredColourModel::from_columns(&columns, images.len(), cameras.len())
                    .map_err(|e| SfmrError::InvalidFormat(e.to_string()))?
            }
            // An identity model says only that nothing was fitted, whatever
            // counts it was made for.
            _ => StoredColourModel::identity(images.len(), cameras.len()),
        };

        let mut metadata = data.metadata;
        data.measurements.set_metadata_counts(&mut metadata);
        data.annotations.set_metadata_counts(&mut metadata);

        let infinity_point_count = count_points_at_infinity(&points);
        let has_patch_frame = data.patch_u_halfvec_xyz.is_some();

        let mut recon = SfmrReconstruction {
            workspace_dir: data.workspace_dir.unwrap_or_default(),
            metadata,
            content_hash: data.content_hash,
            image_set: ImageSet {
                cameras,
                per_image_adjustments,
                images,
                thumbnails_y_x_rgb: data.thumbnails_y_x_rgb.map(Arc::new),
                image_to_gray,
                depth_statistics: data.depth_statistics,
                depth_histogram_counts,
                rig_frame_data: data.rig_frame_data,
                measurements: data.measurements,
                annotations: data.annotations,
                colour_model,
            },
            point_set: PointSet {
                points,
                tracks,
                observation_counts,
                observation_offsets,
                keypoints_xy,
                patch_u_halfvec_xyz: data.patch_u_halfvec_xyz,
                patch_v_halfvec_xyz: data.patch_v_halfvec_xyz,
                patch_bitmaps_y_x_rgba: data.patch_bitmaps_y_x_rgba.map(Arc::new),
                patch_bitmaps_for_display: false,
                has_normals,
                // Rides along as stored; the convention upgrade above leaves it
                // alone because a confidence is frame-independent.
                normal_confidence: data.normal_confidence.map(|c| c.to_vec()),
                // The triple travels as a set; the format reader has already
                // checked that the three columns agree with each other and with
                // the stored `w`. The convention upgrade above leaves it alone:
                // a distance is a scalar and a reference is an index, so neither
                // depends on which handedness the file was written in.
                point_constraints: match (
                    data.point_constraints,
                    data.constraint_distances,
                    data.constraint_reference_images,
                ) {
                    (Some(constraints), Some(distances), Some(reference_images)) => {
                        Some(PointConstraintColumns {
                            point_constraints: constraints.to_vec(),
                            constraint_distances: distances.to_vec(),
                            constraint_reference_images: reference_images.to_vec(),
                        })
                    }
                    _ => None,
                },
                observation_confidence: data.observation_confidence.map(|c| c.to_vec()),
                observation_readings: data.observation_readings.map(|r| {
                    super::ObservationReadings {
                        rows: r.rows(),
                        options: r.options,
                    }
                }),
                // The format reader fills it with `-1` for an older file with
                // patch frames; a value built by hand with a frame and no
                // column gets the same.
                reference_observations: data.reference_observations.map(|r| r.to_vec()).or_else(
                    || has_patch_frame.then(|| vec![NO_REFERENCE_OBSERVATION; point_count]),
                ),
                display_only_references: None,
                patch_surface: data.patch_surface.map(Arc::new),
                // Set below, once the points and frames it is checked
                // against are in place.
                view_direction_terms: None,
                observations,
                // Filled by `rebuild_derived_fields` below, once every track
                // row is known to name an image of the image set.
                image_feature_to_point: Vec::new(),
                max_track_feature_index: Vec::new(),
                infinity_point_count,
            },
        };

        // The format reader checks a track row's image only where it reads a
        // keypoint column and does not compare the rows with the observation
        // counts, and `from_sfmr_data` is also reached from the raw PyO3
        // `from_data` builder, so confirm that every row names an image of the
        // image set and is one of its point's rows, and that the observation
        // columns are parallel, before the per-image maps are built from the
        // rows.
        recon
            .validate_observation_columns()
            .map_err(SfmrError::InvalidFormat)?;
        recon
            .validate_point_columns()
            .map_err(SfmrError::InvalidFormat)?;
        recon
            .image_set
            .validate_thumbnail_column()
            .map_err(SfmrError::InvalidFormat)?;
        recon
            .point_set
            .validate_patch_surface()
            .map_err(SfmrError::InvalidFormat)?;
        // Columns with no term say the same thing whatever their point count,
        // here as in the writer, so that a value whose points were replaced
        // after it was read still converts.
        if let Some(terms) = (data.view_direction_terms.as_ref()).filter(|t| !t.is_not_fitted()) {
            recon
                .set_view_direction_terms(terms)
                .map_err(|e| SfmrError::InvalidFormat(e.to_string()))?;
        }
        recon.rebuild_derived_fields();
        Ok(recon)
    }

    /// Convert to the raw columnar I/O representation.
    ///
    /// A patch bitmap column marked
    /// [`PointSet::patch_bitmaps_for_display`](super::PointSet::patch_bitmaps_for_display)
    /// is left out, so neither a save nor [`Self::content_xxh128`] sees it.
    pub fn to_sfmr_data(&self) -> SfmrData {
        use ndarray::{Array1, Array2};

        let image_count = self.image_set.images.len();
        let point_count = self.point_set.points.len();
        let observation_count = self.point_set.tracks.len();
        let num_buckets = self.image_set.depth_statistics.num_histogram_buckets as usize;
        // Keep the emitted metadata's discriminator in sync with the variant,
        // and its derived counts in sync with the actual arrays (in-memory
        // editors such as clone_with_changes can change the array sizes without
        // touching metadata).
        let mut metadata = self.metadata.clone();
        metadata.feature_source = self.feature_source().to_string();
        metadata.image_count = image_count as u32;
        metadata.camera_count = self.image_set.cameras.len() as u32;
        metadata.point_count = point_count as u32;
        metadata.observation_count = observation_count as u32;
        metadata.infinity_point_count = self.point_set.infinity_point_count as u32;
        self.image_set
            .measurements
            .set_metadata_counts(&mut metadata);
        self.image_set
            .annotations
            .set_metadata_counts(&mut metadata);

        let colour_model = self.colour_model_columns();

        // Images
        let image_names: Vec<String> = self
            .image_set
            .images
            .iter()
            .map(|im| im.name.clone())
            .collect();
        let mut camera_indexes = Array1::<u32>::zeros(image_count);
        let mut quaternions_wxyz = Array2::<f64>::zeros((image_count, 4));
        let mut translations_xyz = Array2::<f64>::zeros((image_count, 3));

        for (i, im) in self.image_set.images.iter().enumerate() {
            camera_indexes[i] = im.camera_index;
            let q = im.quaternion_wxyz.quaternion();
            quaternions_wxyz[[i, 0]] = q.w;
            quaternions_wxyz[[i, 1]] = q.i;
            quaternions_wxyz[[i, 2]] = q.j;
            quaternions_wxyz[[i, 3]] = q.k;
            translations_xyz[[i, 0]] = im.translation_xyz.x;
            translations_xyz[[i, 1]] = im.translation_xyz.y;
            translations_xyz[[i, 2]] = im.translation_xyz.z;
        }

        // Points. The ergonomic form is normalised — finite points have w = 1
        // and an Euclidean position, infinity points have w = 0 and a unit
        // direction — so the homogeneous row is just `(x, y, z, w)`.
        let mut positions_xyzw = Array2::<f64>::zeros((point_count, 4));
        let mut colors_rgb = Array2::<u8>::zeros((point_count, 3));
        let mut reprojection_errors = Array1::<f32>::zeros(point_count);
        // Normals are optional: `None` when this reconstruction carries none.
        let mut normals_xyz = self
            .point_set
            .has_normals
            .then(|| Array2::<f32>::zeros((point_count, 3)));

        for (i, pt) in self.point_set.points.iter().enumerate() {
            positions_xyzw[[i, 0]] = pt.position.x;
            positions_xyzw[[i, 1]] = pt.position.y;
            positions_xyzw[[i, 2]] = pt.position.z;
            positions_xyzw[[i, 3]] = pt.w;
            colors_rgb[[i, 0]] = pt.color[0];
            colors_rgb[[i, 1]] = pt.color[1];
            colors_rgb[[i, 2]] = pt.color[2];
            reprojection_errors[i] = pt.rms_reprojection_error;
            if let Some(normals) = &mut normals_xyz {
                normals[[i, 0]] = pt.normal.x;
                normals[[i, 1]] = pt.normal.y;
                normals[[i, 2]] = pt.normal.z;
            }
        }

        // Tracks (the mode-specific column comes from `observations` below).
        let mut image_indexes = Array1::<u32>::zeros(observation_count);
        let mut point_indexes = Array1::<u32>::zeros(observation_count);

        for (i, obs) in self.point_set.tracks.iter().enumerate() {
            image_indexes[i] = obs.image_index;
            point_indexes[i] = obs.point_index;
        }

        // Split the observation source back into the mode-appropriate columns.
        let (feature_indexes, feature_tool_hashes, sift_content_hashes, image_file_hashes) =
            match &self.point_set.observations {
                ObservationSource::SiftFiles {
                    feature_indexes,
                    feature_tool_hashes,
                    sift_content_hashes,
                } => (
                    Some(Array1::from_vec(feature_indexes.clone())),
                    Some(feature_tool_hashes.clone()),
                    Some(sift_content_hashes.clone()),
                    None,
                ),
                ObservationSource::EmbeddedPatches { image_file_hashes } => {
                    (None, None, None, Some(image_file_hashes.clone()))
                }
            };
        let keypoints_xy = self.point_set.keypoints_xy.clone();

        let observation_counts = Array1::from_vec(self.point_set.observation_counts.clone());

        // Depth histogram counts
        let mut observed_depth_histogram_counts = Array2::<u32>::zeros((image_count, num_buckets));
        for (i, row) in self.image_set.depth_histogram_counts.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                observed_depth_histogram_counts[[i, j]] = val;
            }
        }

        // Convert CameraIntrinsics → SfmrCamera for serialization, each with
        // the parameters it varies per image.
        let cameras: Vec<SfmrCamera> = self
            .image_set
            .cameras
            .iter()
            .enumerate()
            .map(|(c, camera)| {
                let flags = self.image_set.camera_per_image_adjustments(c);
                SfmrCamera {
                    per_image_adjustments: flags.names(),
                    rolling_shutter_scanlines: flags.rolling_shutter_scanlines,
                    ..SfmrCamera::from(camera)
                }
            })
            .collect();

        // The per-image intrinsic adjustment columns: each present when a
        // camera varies its parameter, and also when an image holds a non-zero
        // value of it under a camera that does not, so that the writer refuses
        // that value rather than a save dropping it unseen.
        let adjustments: Vec<_> = self
            .image_set
            .images
            .iter()
            .map(|im| im.intrinsic_adjustment)
            .collect();
        let flags: Vec<PerImageAdjustments> = (0..self.image_set.cameras.len())
            .map(|c| self.image_set.camera_per_image_adjustments(c))
            .collect();
        let focal_adjustments = (flags.iter().any(|f| f.focal)
            || adjustments.iter().any(|a| a.focal != 0.0))
        .then(|| {
            // `+ 0.0` turns a `-0.0` into `+0.0`, which is the zero a writer
            // stores, and leaves every other value as it is.
            adjustments
                .iter()
                .map(|a| a.focal + 0.0)
                .collect::<Array1<f64>>()
        });
        let principal_point_adjustments_xy = (flags.iter().any(|f| f.principal_point)
            || adjustments.iter().any(|a| a.principal_point != [0.0, 0.0]))
        .then(|| {
            Array2::from_shape_fn((image_count, 2), |(i, k)| {
                adjustments[i].principal_point[k] + 0.0
            })
        });
        let radial_bspline_adjustments = (flags.iter().any(|f| f.radial_bspline)
            || adjustments.iter().any(|a| a.radial_bspline != [0.0, 0.0]))
        .then(|| {
            Array2::from_shape_fn((image_count, 2), |(i, k)| {
                adjustments[i].radial_bspline[k] + 0.0
            })
        });
        let rolling_shutter_rates_xyz = (flags.iter().any(|f| f.rolling_shutter)
            || adjustments.iter().any(|a| a.rolling_shutter != [0.0; 3]))
        .then(|| {
            Array2::from_shape_fn((image_count, 3), |(i, k)| {
                adjustments[i].rolling_shutter[k] + 0.0
            })
        });

        SfmrData {
            workspace_dir: Some(self.workspace_dir.clone()),
            metadata,
            content_hash: self.content_hash.clone(),
            cameras,
            rig_frame_data: self.image_set.rig_frame_data.clone(),
            patch_u_halfvec_xyz: self.point_set.patch_u_halfvec_xyz.clone(),
            patch_v_halfvec_xyz: self.point_set.patch_v_halfvec_xyz.clone(),
            // A column rendered for display is not part of the reconstruction:
            // no save writes it and no content hash covers it.
            patch_bitmaps_y_x_rgba: if self.point_set.patch_bitmaps_for_display {
                None
            } else {
                self.point_set.patch_bitmaps_y_x_rgba.as_deref().cloned()
            },
            // Kept within the format's rules by every edit
            // (`PointSet::carry_patch_surface`), so a save writes it as held.
            patch_surface: self.point_set.patch_surface.as_deref().cloned(),
            image_names,
            camera_indexes,
            quaternions_wxyz,
            translations_xyz,
            // Each mode emits only its own columns (computed above from the
            // ObservationSource variant).
            feature_tool_hashes,
            sift_content_hashes,
            image_file_hashes,
            thumbnails_y_x_rgb: self.image_set.thumbnails_y_x_rgb.as_deref().cloned(),
            image_readings: self.image_set.image_reading_columns(),
            focal_adjustments,
            principal_point_adjustments_xy,
            radial_bspline_adjustments,
            rolling_shutter_rates_xyz,
            positions_xyzw,
            colors_rgb,
            reprojection_errors,
            normals_xyz,
            observation_confidence: self
                .point_set
                .observation_confidence
                .as_ref()
                .map(|c| Array1::from_vec(c.clone())),
            observation_readings: self.point_set.observation_readings.as_ref().map(|r| {
                sfmtool_sfmr_format::ObservationReadingColumns::from_rows(&r.rows, r.options)
            }),
            normal_confidence: self
                .point_set
                .normal_confidence
                .as_ref()
                .map(|c| Array1::from_vec(c.clone())),
            point_constraints: self
                .point_set
                .point_constraints
                .as_ref()
                .map(|c| Array1::from_vec(c.point_constraints.clone())),
            constraint_distances: self
                .point_set
                .point_constraints
                .as_ref()
                .map(|c| Array1::from_vec(c.constraint_distances.clone())),
            constraint_reference_images: self
                .point_set
                .point_constraints
                .as_ref()
                .map(|c| Array1::from_vec(c.constraint_reference_images.clone())),
            image_indexes,
            feature_indexes,
            keypoints_xy,
            point_indexes,
            observation_counts,
            // Present exactly with the patch frame, with or without the
            // bitmaps: a reference names the observation the bitmap is, or is
            // to be, rendered from. A pick only the display render made is
            // written as `-1`, as the display bitmaps are not written, and a
            // value with a frame and no column writes every point as having
            // no reference.
            reference_observations: self.point_set.patch_u_halfvec_xyz.as_ref().map(|_| {
                Array1::from_vec(
                    self.point_set
                        .saved_reference_observations()
                        .unwrap_or_else(|| {
                            vec![NO_REFERENCE_OBSERVATION; self.point_set.points.len()]
                        }),
                )
            }),
            depth_statistics: self.image_set.depth_statistics.clone(),
            observed_depth_histogram_counts,
            measurements: self.image_set.measurements.clone(),
            annotations: self.image_set.annotations.clone(),
            colour_model: Some(colour_model),
            view_direction_terms: Some(self.point_set.view_direction_term_columns()),
        }
    }
}
