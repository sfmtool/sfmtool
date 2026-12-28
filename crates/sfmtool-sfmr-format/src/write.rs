// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `.sfmr` file writing.

use std::borrow::Cow;
use std::io::{Seek, Write};
use std::path::Path;

use xxhash_rust::xxh3::Xxh3;
use zip::ZipWriter;

use sfmtool_archive_io::{
    format_hash, json_entry_bytes, row_major_bytes, row_major_elements, write_binary_entry,
    write_json_entry,
};
use sfmtool_progress::Progress;

use crate::annotations::{
    validate_annotations, AnnotationsData, EdgeAnnotationsData, EdgeAnnotationsMetadata,
};
use crate::depth_stats::{compute_depth_statistics, DepthStatsResult};
use crate::entries::{self, ReadingColumn};
use crate::measurements::{
    validate_measurements, DistanceMeasurementsData, DistanceMeasurementsMetadata, LengthUnit,
    MeasurementsData,
};
use crate::patch_normals::PatchFrameRows;
use crate::types::*;
use crate::{
    validate_colour_model, validate_image_readings, validate_view_direction_terms,
    ColourModelColumns, ViewDirectionTermColumns, ViewDirectionTermContext,
    HAS_OBSERVATION_READINGS, OBSERVATION_READING_OPTIONS,
};

/// Where one section entry's **uncompressed** bytes go.
///
/// A `.sfmr` section hash is defined over the uncompressed bytes of the
/// entries in that section, in lexicographic path order, and
/// `content_xxh128` over the section digests. So the bytes are the whole of
/// what a hash needs, and the archive container and its zstd frames are the
/// whole of what a hash does *not* need. Both consumers -- the writer, which
/// hashes each entry's bytes then compresses and stores them, and
/// [`content_hash_of`], which hashes them and drops them -- run the one
/// serialisation in [`write_sfmr_into`] through this trait, so there is one
/// rule for what the bytes are and one rule for what is hashed.
trait EntrySink {
    /// Serialise `value` as JSON, hand the entry over, and give back the
    /// uncompressed bytes so the caller can fold them into a section hash.
    fn write_json(
        &mut self,
        name: &str,
        value: &impl serde::Serialize,
    ) -> Result<Vec<u8>, SfmrError>;

    /// Hand over an entry whose bytes the caller already holds.
    fn write_binary(&mut self, name: &str, data: &[u8]) -> Result<(), SfmrError>;

    /// The record of this act of writing, or `None` when nothing is being
    /// written and so there is no act to record.
    ///
    /// It is the sink that knows, because a hash is a statement about a value
    /// and a timestamp is a statement about a save: only the sink that produces
    /// a file has one to make.
    fn write_record(&self) -> Option<WriteRecord>;

    /// Close whatever the entries went into.
    fn finish(self) -> Result<(), SfmrError>;
}

/// The sink that builds the file: every entry is zstd-compressed into the ZIP.
struct ArchiveSink<W: Write + Seek> {
    zip: ZipWriter<W>,
    zstd_level: i32,
}

impl<W: Write + Seek> EntrySink for ArchiveSink<W> {
    fn write_json(
        &mut self,
        name: &str,
        value: &impl serde::Serialize,
    ) -> Result<Vec<u8>, SfmrError> {
        Ok(write_json_entry(
            &mut self.zip,
            name,
            value,
            self.zstd_level,
        )?)
    }

    fn write_binary(&mut self, name: &str, data: &[u8]) -> Result<(), SfmrError> {
        write_binary_entry(&mut self.zip, name, data, self.zstd_level)?;
        Ok(())
    }

    fn write_record(&self) -> Option<WriteRecord> {
        Some(WriteRecord {
            timestamp: chrono::Local::now().to_rfc3339(),
        })
    }

    fn finish(self) -> Result<(), SfmrError> {
        self.zip.finish()?;
        Ok(())
    }
}

/// The sink that keeps nothing: the JSON is still serialised, because those
/// bytes are what a section hash is over, and every entry is then dropped. No
/// compression runs and no archive is built.
struct HashOnlySink;

impl EntrySink for HashOnlySink {
    fn write_json(
        &mut self,
        _name: &str,
        value: &impl serde::Serialize,
    ) -> Result<Vec<u8>, SfmrError> {
        Ok(json_entry_bytes(value)?)
    }

    fn write_binary(&mut self, _name: &str, _data: &[u8]) -> Result<(), SfmrError> {
        Ok(())
    }

    fn write_record(&self) -> Option<WriteRecord> {
        None
    }

    fn finish(self) -> Result<(), SfmrError> {
        Ok(())
    }
}

/// Hand `data` to the sink and fold its bytes into the running section hash.
///
/// The two happen together at every call site, so keeping them together is
/// what stops an entry being written without being hashed.
fn binary_hashed(
    sink: &mut impl EntrySink,
    name: &str,
    data: &[u8],
    hasher: &mut Xxh3,
) -> Result<(), SfmrError> {
    sink.write_binary(name, data)?;
    hasher.update(data);
    Ok(())
}

/// Options for writing a `.sfmr` file.
#[derive(Debug, Clone)]
pub struct WriteOptions {
    /// Zstandard compression level for all entries. Default is 3.
    pub zstd_level: i32,
    /// If true, skip recomputing depth statistics and use the values from `SfmrData` as-is.
    /// Default is false (depth statistics are always recomputed for trustworthiness).
    pub skip_recompute_depth_stats: bool,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            zstd_level: 3,
            skip_recompute_depth_stats: false,
        }
    }
}

/// Squared-norm below which a stored estimated normal counts as "missing".
///
/// A set normal is a unit vector (norm² ≈ 1); the zero vector is the
/// initializer kept for points whose normal was never estimated and for
/// degenerate / infinity points, so anything this close to zero is treated as
/// absent and filled from the recomputed mean-viewing normals.
const MISSING_NORMAL_NORM_SQ: f32 = 1e-6;

/// Whether a stored normal row counts as missing: its squared norm is at most
/// `1e-6` (`MISSING_NORMAL_NORM_SQ`), so it is the zero vector or near it. A
/// write fills such a row with the point's mean-viewing normal, and so does
/// `SfmrReconstruction::recompute_depth_statistics` in `sfmtool-core`.
pub fn is_missing_normal(x: f32, y: f32, z: f32) -> bool {
    x * x + y * y + z * z <= MISSING_NORMAL_NORM_SQ
}

/// Whether any row of `normals` is missing (see [`is_missing_normal`]), the
/// rows [`merge_preserving_normals`] fills.
///
/// Short-circuits, so the common answer on a value read from a file -- that
/// every normal is present, because the write that produced it filled them --
/// costs one row.
fn has_missing_normal(normals: &ndarray::Array2<f32>) -> bool {
    normals
        .rows()
        .into_iter()
        .any(|row| is_missing_normal(row[0], row[1], row[2]))
}

/// Merge the stored normals with the geometry-recomputed mean-viewing ones,
/// *keeping* every stored normal that is present and filling only the missing
/// (zero) rows from the recompute. Falls back to the recomputed set wholesale if
/// the stored array's shape doesn't match (e.g. a dict-built `SfmrData` that
/// never carried normals). Returns a borrow when no copy is needed.
fn merge_preserving_normals<'a>(
    stored: &'a ndarray::Array2<f32>,
    recomputed: &'a ndarray::Array2<f32>,
) -> Cow<'a, ndarray::Array2<f32>> {
    if stored.dim() != recomputed.dim() {
        return Cow::Borrowed(recomputed);
    }
    let mut merged: Option<ndarray::Array2<f32>> = None;
    for i in 0..stored.nrows() {
        if is_missing_normal(stored[[i, 0]], stored[[i, 1]], stored[[i, 2]]) {
            let out = merged.get_or_insert_with(|| stored.clone());
            out[[i, 0]] = recomputed[[i, 0]];
            out[[i, 1]] = recomputed[[i, 1]];
            out[[i, 2]] = recomputed[[i, 2]];
        }
    }
    match merged {
        Some(out) => Cow::Owned(out),
        None => Cow::Borrowed(stored),
    }
}

/// Write columnar data to a `.sfmr` file.
///
/// Recomputes depth statistics (normals, histograms, per-image stats) by default
/// to ensure they are consistent with the current poses, points, and tracks.
/// Use [`write_sfmr_with_options`] to skip recomputation if needed.
///
/// Sorts tracks by `(point_indexes, image_indexes)` if not already sorted.
/// Computes content hashes and writes all section metadata files.
/// Always writes the current format version ([`SFMR_FORMAT_VERSION`]); the
/// caller must supply data in the canonical coordinate convention. The
/// `content_hash` field in `data` is ignored on write (recomputed). The
/// per-observation and per-image columns written depend on
/// `metadata.feature_source` (`sift_files` vs `embedded_patches`).
///
/// The columns a file stores as `float16`, the sharpness and seven of the
/// observation readings, are rounded in `data` to the nearest `float16` before
/// they are written and hashed, so after the write `data` holds what a reader
/// of the file gets back.
///
/// The image readings are required ([`SfmrData::image_readings`]): a value
/// without them is refused with [`SfmrError::InvalidFormat`] and nothing is
/// written. This crate does not compute them; `SfmrReconstruction::save` in
/// `sfmtool-core` gathers them before it writes. The same holds for the
/// inline keypoints ([`SfmrData::keypoints_xy`]), which a `sift_files` value
/// read from an older file may lack and `SfmrReconstruction::save` then reads
/// from the `.sift` files.
pub fn write_sfmr(path: &Path, data: &mut SfmrData) -> Result<(), SfmrError> {
    write_sfmr_with_options(path, data, &WriteOptions::default())
}

/// Write columnar data to a `.sfmr` file with explicit options.
///
/// Sorts tracks by `(point_indexes, image_indexes)` if not already sorted.
/// See [`WriteOptions`] for available options. By default, depth statistics
/// are recomputed from the reconstruction data to ensure trustworthiness.
/// Every rule of the format is checked. The per-image intrinsic adjustments
/// (the focal scales, the principal-point offsets, the radial B-spline
/// corrections and the rolling-shutter rates) and the cameras'
/// `rolling_shutter_scanlines` settings are written as given, and so are the
/// image readings and the inline keypoints, which are required (see
/// [`write_sfmr`]).
pub fn write_sfmr_with_options(
    path: &Path,
    data: &mut SfmrData,
    options: &WriteOptions,
) -> Result<(), SfmrError> {
    if data.image_readings.is_none() {
        return Err(SfmrError::InvalidFormat(format!(
            "a version {SFMR_FORMAT_VERSION} file stores every image's sharpness and gradient \
             structure tensor with the image_to_gray they were computed through, and this value \
             has none; supply them as image_readings before writing"
        )));
    }
    // An `embedded_patches` value without them is refused by the shared
    // feature-source check, which `content_hash_of` runs too.
    if data.keypoints_xy.is_none() && data.metadata.feature_source == FEATURE_SOURCE_SIFT_FILES {
        return Err(SfmrError::InvalidFormat(format!(
            "a version {SFMR_FORMAT_VERSION} file stores every observation's pixel in \
             tracks/keypoints_xy, and this sift_files value has none; supply them as \
             keypoints_xy before writing"
        )));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| SfmrError::IoPath {
            operation: "Failed to create parent directory",
            path: parent.to_path_buf(),
            source: e,
        })?;
    }
    // Through a temporary file in the target's directory, renamed over the
    // target only once the whole archive is on disk. A save whose target is the
    // file it is replacing would otherwise truncate that file at the moment it
    // opened it, and a failure anywhere in the write would leave a partial
    // archive where the only copy was. See `sfmtool_archive_io::write_atomically`
    // and `specs/formats/archive-io-crate.md`.
    sfmtool_archive_io::write_atomically(path, |file| {
        write_sfmr_into(data, options, || {
            Ok(ArchiveSink {
                zip: ZipWriter::new(file),
                zstd_level: options.zstd_level,
            })
        })
    })?;
    Ok(())
}

/// The [`ContentHash`] a [`write_sfmr_with_options`] of `data` would write,
/// computed without touching the filesystem.
///
/// This runs the *same* serialisation and the *same* hashing the write runs
/// (through the one `EntrySink` both take), so the returned hash is the one a
/// subsequent write of `data` stores, and there is no second rule that could
/// drift from the writer's. What it does not run is the compression and the archive
/// container, which a hash defined over uncompressed section bytes has no use
/// for. `data` is normalised exactly as a write normalises it (tracks sorted,
/// format version and `infinity_point_count` refreshed, depth statistics and
/// missing normals recomputed unless the options skip them), which is why it
/// is taken by `&mut`.
///
/// A value without image readings ([`SfmrData::image_readings`]) is hashed as
/// it stands, with no reading columns and no `image_to_gray` key, although a
/// write refuses it: a value built in memory before its readings are gathered
/// still has a content hash. The hash a write stores once the readings are
/// supplied is a different one. A `sift_files` value without
/// [`SfmrData::keypoints_xy`], as one read from an older file written without
/// them, is hashed the same way, without the column.
///
/// The cost is one serialisation of the value plus one XXH128 pass over it,
/// with no compression; the patch bitmaps dominate both. A caller that asks
/// repeatedly caches the answer.
pub fn content_hash_of(
    data: &mut SfmrData,
    options: &WriteOptions,
) -> Result<ContentHash, SfmrError> {
    write_sfmr_into(data, options, || Ok(HashOnlySink))
}

/// Serialise `data` once into the sink `open_sink` returns, and give back the
/// [`ContentHash`] over what was serialised.
///
/// The sink is opened only once every validation has passed, so a rejected
/// write leaves no file behind.
fn write_sfmr_into<S: EntrySink>(
    data: &mut SfmrData,
    options: &WriteOptions,
    open_sink: impl FnOnce() -> Result<S, SfmrError>,
) -> Result<ContentHash, SfmrError> {
    // Validate the feature_source and that the mode-appropriate columns are
    // present (and the others absent) before mutating or writing anything.
    validate_feature_source(data)?;
    // The presence rules and the unit are the ones the reader and verifier
    // refuse, so a file this writes is one they accept.
    presence_of(data)
        .check()
        .map_err(SfmrError::InvalidFormat)?;
    validate_world_space_unit(data.metadata.world_space_unit.as_deref())
        .map_err(SfmrError::InvalidFormat)?;
    sfmtool_archive_io::validate_image_names(&data.image_names)
        .map_err(SfmrError::InvalidFormat)?;
    sfmtool_archive_io::validate_unique_image_names(&data.image_names)
        .map_err(SfmrError::InvalidFormat)?;
    crate::types::validate_stored_cameras(&data.cameras).map_err(SfmrError::InvalidFormat)?;
    if let Some(readings) = &data.image_readings {
        validate_image_readings(readings, data.metadata.image_count as usize)
            .map_err(SfmrError::InvalidFormat)?;
    }
    // The columns a file stores as `float16` are rounded here, in the
    // value itself, as the tracks are sorted below: the bytes written and
    // hashed are those values, and the value after the write is what a
    // reader of the file gets back.
    if let Some(readings) = data.image_readings.as_mut() {
        readings
            .round_to_stored_precision()
            .map_err(SfmrError::InvalidFormat)?;
    }
    if let Some(readings) = data.observation_readings.as_mut() {
        readings.round_to_stored_precision();
    }
    // The normal of a finite point with a patch is derived from its frame:
    // set in the value here, so it is what a reader of the
    // file gets back and the depth-statistics pass below finds no such row
    // missing; `write_points3d` stores only the other finite points' normals.
    derive_patch_normals_in_place(data);
    let is_embedded = data.metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES;

    // Ensure tracks are sorted by (point_indexes, image_indexes)
    ensure_tracks_sorted(data);

    // Always emit the current format version, and keep `infinity_point_count`
    // consistent with the actual `w` column.
    data.metadata.version = SFMR_FORMAT_VERSION;
    data.metadata.infinity_point_count = (0..data.positions_xyzw.shape()[0])
        .filter(|&i| data.positions_xyzw[[i, 3]] == 0.0)
        .count() as u32;

    // The depth-statistics pass serves two masters, and they are asked for
    // separately because a caller can want one without the other.
    //
    // It produces the statistics a write stores, and it produces the mean
    // viewing normals that fill in the *missing* normals below. Recomputing is
    // the default for the first (statistics a reader trusts should describe the
    // geometry beside them), and `skip_recompute_depth_stats` turns it off. The
    // second is not a preference: a value with a normal missing would be
    // written with that normal still missing, which is a different file.
    //
    // So a skipping caller still pays the pass when any normal is absent, and
    // pays nothing when none is -- which is every value that came from a file,
    // since the write that produced it filled them. That is what makes
    // `content_xxh128` cheap on a loaded reconstruction (see
    // [`content_hash_of`]).
    let fills_normals = data.normals_xyz.as_ref().is_some_and(has_missing_normal);
    let recomputed: Option<DepthStatsResult> =
        if options.skip_recompute_depth_stats && !fills_normals {
            None
        } else {
            Some(compute_depth_statistics(
                &data.quaternions_wxyz,
                &data.translations_xyz,
                &data.positions_xyzw,
                &data.image_indexes,
                &data.point_indexes,
                // A write takes no `Progress` to pass on.
                &Progress::none(),
            )?)
        };
    let (depth_statistics, normals_xyz, observed_depth_histogram_counts) = match &recomputed {
        None => (
            &data.depth_statistics,
            data.normals_xyz.as_ref().map(Cow::Borrowed),
            Cow::Borrowed(&data.observed_depth_histogram_counts),
        ),
        Some(r) => {
            // Depth statistics and histograms always come from the recompute so
            // they track the current geometry (e.g. after a bundle adjust). The
            // estimated normals, however, are *preserved* from the input — only
            // the missing ones (the zero vector, the initializer used before any
            // normal is set and the value left for degenerate/infinity points)
            // are filled in from the recomputed mean-viewing normals. This keeps
            // normals a consumer has set (e.g. `sfm xform --refine-normals`)
            // instead of silently overwriting them, while a freshly imported
            // reconstruction — whose normals start all-zero — still gets a full
            // set computed on its first write. A reconstruction that carries no
            // normals at all (`None`) opts out entirely: none are written.
            // The merge falls back to the recomputed set wholesale where the
            // stored shape is wrong, so the derived normals are set again on
            // what it returns: those are the normals written.
            let normals = data.normals_xyz.as_ref().map(|n| {
                with_patch_normals(
                    data,
                    merge_preserving_normals(n, &r.mean_viewing_normals_xyz),
                )
            });
            // A caller that asked to keep its statistics keeps them: the pass
            // ran only to fill the normals.
            if options.skip_recompute_depth_stats {
                (
                    &data.depth_statistics,
                    normals,
                    Cow::Borrowed(&data.observed_depth_histogram_counts),
                )
            } else {
                (
                    &r.depth_statistics,
                    normals,
                    Cow::Borrowed(&r.observed_depth_histogram_counts),
                )
            }
        }
    };

    let image_count = data.metadata.image_count as usize;
    let point_count = data.metadata.point_count as usize;
    let observation_count = data.metadata.observation_count as usize;
    let num_buckets = depth_statistics.num_histogram_buckets as usize;

    // Validate dimensions (use possibly-recomputed depth stats)
    validate_dimensions_with(
        data,
        normals_xyz.as_deref(),
        &observed_depth_histogram_counts,
        depth_statistics,
        image_count,
        point_count,
        observation_count,
        num_buckets,
    )?;
    // The reader and verifier reject a keypoint outside its image, so the
    // writer does too rather than write a file it cannot read back.
    if let Some(keypoints_xy) = &data.keypoints_xy {
        validate_keypoints(
            keypoints_xy,
            &row_major_elements(&data.image_indexes),
            &row_major_elements(&data.camera_indexes),
            &data.cameras,
        )
        .map_err(SfmrError::InvalidFormat)?;
    }
    // The per-image intrinsic adjustments, against the cameras that list
    // them: the reader and verifier refuse what this refuses.
    validate_per_image_adjustments(
        &data.cameras,
        &row_major_elements(&data.camera_indexes),
        data.focal_adjustments.as_ref(),
        data.principal_point_adjustments_xy.as_ref(),
        data.radial_bspline_adjustments.as_ref(),
        data.rolling_shutter_rates_xyz.as_ref(),
    )
    .map_err(SfmrError::InvalidFormat)?;
    // Measurements (optional): validated before opening the sink so a
    // rejected write leaves no file behind.
    validate_measurements(
        &data.measurements,
        &row_major_elements(&data.camera_indexes),
        &data.cameras,
    )
    .map_err(SfmrError::InvalidFormat)?;
    if let Some(distance) = &data.measurements.distance {
        let n = distance.len() as u32;
        if let Some(declared) = data.metadata.distance_measurement_count {
            if declared != n {
                return Err(SfmrError::ShapeMismatch(format!(
                    "metadata.distance_measurement_count ({declared}) != distance measurements \
                     len ({n})"
                )));
            }
        }
        data.metadata.distance_measurement_count = Some(n);
    } else if data.metadata.distance_measurement_count.is_some() {
        return Err(SfmrError::InvalidFormat(
            "metadata.distance_measurement_count is set, but measurements.distance is None".into(),
        ));
    }
    // Annotations (optional), validated before the sink is opened as the
    // measurements are.
    validate_annotations(
        &data.annotations,
        &row_major_elements(&data.camera_indexes),
        &data.cameras,
    )
    .map_err(SfmrError::InvalidFormat)?;
    if let Some(edge) = &data.annotations.edge {
        let n = edge.len() as u32;
        if let Some(declared) = data.metadata.annotation_edge_count {
            if declared != n {
                return Err(SfmrError::ShapeMismatch(format!(
                    "metadata.annotation_edge_count ({declared}) != edges len ({n})"
                )));
            }
        }
        data.metadata.annotation_edge_count = Some(n);
    } else if data.metadata.annotation_edge_count.is_some() {
        return Err(SfmrError::InvalidFormat(
            "metadata.annotation_edge_count is set, but annotations.edge is None".into(),
        ));
    }
    // The colour model, against the image and camera counts. A value that
    // holds none is written with the identity model, and so is a value that
    // holds an identity model of other counts, as one whose images or
    // cameras a caller replaced after reading it does: an identity model
    // says only that nothing was fitted. The value holds after the write
    // what a reader of the file gets back. A model with a fitted value and
    // other counts is refused.
    let camera_count = data.cameras.len();
    if data
        .colour_model
        .as_ref()
        .is_some_and(ColourModelColumns::is_identity)
    {
        data.colour_model = None;
    }
    let colour_model = data
        .colour_model
        .get_or_insert_with(|| ColourModelColumns::identity(image_count, camera_count));
    // One spelling for each value, set in the value itself as the float16
    // columns are rounded above: the bytes written and hashed are these.
    colour_model.canonicalize();
    validate_colour_model(colour_model, image_count, camera_count)
        .map_err(SfmrError::InvalidFormat)?;
    // The view-direction terms, against the points and their patch frame. A
    // value that holds none, or columns with no term, is written with every
    // point not fitted, as a value without a colour model is written with
    // the identity model.
    if data
        .view_direction_terms
        .as_ref()
        .is_some_and(ViewDirectionTermColumns::is_not_fitted)
    {
        data.view_direction_terms = None;
    }
    let terms = data
        .view_direction_terms
        .get_or_insert_with(|| ViewDirectionTermColumns::not_fitted(point_count));
    terms.canonicalize();
    {
        let w = data.positions_xyzw.column(3).to_vec();
        let u = data.patch_u_halfvec_xyz.as_ref().map(row_major_elements);
        let v = data.patch_v_halfvec_xyz.as_ref().map(row_major_elements);
        validate_view_direction_terms(
            terms,
            &ViewDirectionTermContext {
                w: &w,
                frame: u.as_deref().zip(v.as_deref()),
            },
            (colour_model.calibration.as_ref()).and_then(|c| c.view_direction_term.as_ref()),
        )
        .map_err(SfmrError::InvalidFormat)?;
    }
    // The patch surface (optional), against the points, the frame, the tracks
    // and the bitmaps it belongs to: the reader and verifier refuse what this
    // refuses.
    if let Some(surface) = &data.patch_surface {
        validate_patch_dimensions(data, point_count)?;
        let w = data.positions_xyzw.column(3).to_vec();
        let u = data.patch_u_halfvec_xyz.as_ref().map(row_major_elements);
        let v = data.patch_v_halfvec_xyz.as_ref().map(row_major_elements);
        let point_indexes = row_major_elements(&data.point_indexes);
        crate::patch_surface::validate_patch_surface(
            surface,
            &crate::patch_surface::PatchSurfaceContext {
                w: &w,
                frame: u.as_deref().zip(v.as_deref()),
                point_indexes: &point_indexes,
                bitmap_resolution: data.patch_bitmaps_y_x_rgba.as_ref().map(|b| b.shape()[1]),
            },
        )
        .map_err(SfmrError::InvalidFormat)?;
    }

    let mut sink = open_sink()?;
    let mut section_digests = sfmtool_archive_io::SectionDigests::new();

    // === Written (top level, outside every digest) ===
    // Stamped here, at the moment of writing, and stored before the metadata so
    // it is impossible to read the code as if the timestamp were an input to
    // the hash below. The in-memory metadata gets the same stamp, so a caller
    // that saves and then reads its own metadata sees what went to disk.
    if let Some(record) = sink.write_record() {
        sink.write_json(entries::written(), &record)?;
        data.metadata.timestamp = record.timestamp;
    }

    // === Top-level metadata ===
    // Written from a copy with the timestamp cleared: `written.json` above owns
    // it, and `SfmrMetadata::timestamp` drops out of the JSON when empty.
    let mut metadata_entry = data.metadata.clone();
    metadata_entry.timestamp = String::new();
    let metadata_bytes = sink.write_json(entries::metadata(), &metadata_entry)?;
    let metadata_hash = xxhash_rust::xxh3::xxh3_128(&metadata_bytes);
    section_digests.push(metadata_hash);

    // === Cameras ===
    let cameras_bytes = sink.write_json(entries::cameras_metadata(), &data.cameras)?;
    let cameras_hash = xxhash_rust::xxh3::xxh3_128(&cameras_bytes);
    section_digests.push(cameras_hash);

    // Fold section digests in wire order. Derived data is verified separately
    // and does not identify the reconstruction.
    let (rigs_hash, frames_hash) = if let Some(rf) = &data.rig_frame_data {
        let rigs_hash = write_rigs(&mut sink, rf)?;
        section_digests.push(rigs_hash);
        let frames_hash = write_frames(&mut sink, rf, image_count)?;
        section_digests.push(frames_hash);
        (Some(rigs_hash), Some(frames_hash))
    } else {
        (None, None)
    };
    let derived_hash = write_derived(
        &mut sink,
        depth_statistics,
        &observed_depth_histogram_counts,
        image_count,
        num_buckets,
    )?;
    let images_hash = write_images(&mut sink, data, image_count, is_embedded)?;
    section_digests.push(images_hash);
    let points3d_hash = write_points3d(
        &mut sink,
        data,
        normals_xyz.as_deref(),
        point_count,
        image_count,
    )?;
    section_digests.push(points3d_hash);
    let tracks_hash = write_tracks(&mut sink, data, observation_count, point_count, is_embedded)?;
    section_digests.push(tracks_hash);
    let measurements_hash = write_measurements(&mut sink, &data.measurements)?;
    if let Some(hash) = measurements_hash {
        section_digests.push(hash);
    }
    let annotations_hash = write_annotations(&mut sink, &data.annotations)?;
    if let Some(hash) = annotations_hash {
        section_digests.push(hash);
    }
    let colour_model = data
        .colour_model
        .as_ref()
        .expect("set before the sink was opened");
    let view_direction_terms = data
        .view_direction_terms
        .as_ref()
        .expect("set before the sink was opened");
    let colour_model_hash = write_colour_model(
        &mut sink,
        colour_model,
        view_direction_terms,
        image_count,
        camera_count,
        point_count,
    )?;
    section_digests.push(colour_model_hash);

    // === Content hash ===
    let content_hash_value = section_digests.finish();

    let content_hash = ContentHash {
        metadata_xxh128: format_hash(metadata_hash),
        cameras_xxh128: format_hash(cameras_hash),
        rigs_xxh128: rigs_hash.map(format_hash),
        frames_xxh128: frames_hash.map(format_hash),
        images_xxh128: format_hash(images_hash),
        points3d_xxh128: format_hash(points3d_hash),
        tracks_xxh128: format_hash(tracks_hash),
        measurements_xxh128: measurements_hash.map(format_hash),
        annotations_xxh128: annotations_hash.map(format_hash),
        colour_model_xxh128: Some(format_hash(colour_model_hash)),
        derived_xxh128: format_hash(derived_hash),
        content_xxh128: format_hash(content_hash_value),
    };
    sink.write_json(entries::content_hash(), &content_hash)?;

    sink.finish()?;
    Ok(content_hash)
}

fn write_rigs<S: EntrySink>(sink: &mut S, rf: &RigFrameData) -> Result<u128, SfmrError> {
    // === Rigs (optional, hashed in lexicographic path order) ===
    let sensor_count = rf.rigs_metadata.sensor_count as usize;

    let mut rigs_hasher = Xxh3::new();

    // rigs/metadata.json
    let bytes = sink.write_json(entries::rigs_metadata(), &rf.rigs_metadata)?;
    rigs_hasher.update(&bytes);

    // rigs/sensor_camera_indexes
    binary_hashed(
        sink,
        &entries::rigs_sensor_camera_indexes(sensor_count),
        &row_major_bytes(&rf.sensor_camera_indexes),
        &mut rigs_hasher,
    )?;

    // rigs/sensor_quaternions_wxyz
    binary_hashed(
        sink,
        &entries::rigs_sensor_quaternions_wxyz(sensor_count),
        &row_major_bytes(&rf.sensor_quaternions_wxyz),
        &mut rigs_hasher,
    )?;

    // rigs/sensor_translations_xyz
    binary_hashed(
        sink,
        &entries::rigs_sensor_translations_xyz(sensor_count),
        &row_major_bytes(&rf.sensor_translations_xyz),
        &mut rigs_hasher,
    )?;

    Ok(rigs_hasher.digest128())
}

fn write_frames<S: EntrySink>(
    sink: &mut S,
    rf: &RigFrameData,
    image_count: usize,
) -> Result<u128, SfmrError> {
    let frame_count = rf.frames_metadata.frame_count as usize;

    // === Frames (hashed in lexicographic path order) ===
    let mut frames_hasher = Xxh3::new();

    // frames/image_frame_indexes
    binary_hashed(
        sink,
        &entries::frames_image_frame_indexes(image_count),
        &row_major_bytes(&rf.image_frame_indexes),
        &mut frames_hasher,
    )?;

    // frames/image_sensor_indexes
    binary_hashed(
        sink,
        &entries::frames_image_sensor_indexes(image_count),
        &row_major_bytes(&rf.image_sensor_indexes),
        &mut frames_hasher,
    )?;

    // frames/metadata.json
    let bytes = sink.write_json(entries::frames_metadata(), &rf.frames_metadata)?;
    frames_hasher.update(&bytes);

    // frames/rig_indexes
    binary_hashed(
        sink,
        &entries::frames_rig_indexes(frame_count),
        &row_major_bytes(&rf.rig_indexes),
        &mut frames_hasher,
    )?;

    Ok(frames_hasher.digest128())
}

fn write_derived<S: EntrySink>(
    sink: &mut S,
    depth_statistics: &DepthStatistics,
    observed_depth_histogram_counts: &ndarray::Array2<u32>,
    image_count: usize,
    num_buckets: usize,
) -> Result<u128, SfmrError> {
    // === Derived (hashed, but outside `content_xxh128`) ===
    //
    // Computed from the poses, the positions and the tracks, every one of which
    // is hashed elsewhere in this file, so these bytes add nothing to what the
    // reconstruction *is*. Two files whose sections agree everywhere else hold
    // the same reconstruction whatever these say, and an improvement to how a
    // statistic is computed should not rename every file it touches.
    //
    // Hashed all the same, into a section digest of its own, so a corrupted
    // entry is still caught by `verify_sfmr`. The digest is simply not folded
    // into the whole-file one below.
    let mut derived_hasher = Xxh3::new();

    // derived/depth_statistics.json
    let bytes = sink.write_json(entries::depth_statistics(), depth_statistics)?;
    derived_hasher.update(&bytes);

    // derived/observed_depth_histogram_counts
    binary_hashed(
        sink,
        &entries::observed_depth_histogram_counts(image_count, num_buckets),
        &row_major_bytes(observed_depth_histogram_counts),
        &mut derived_hasher,
    )?;

    Ok(derived_hasher.digest128())
}

fn write_images<S: EntrySink>(
    sink: &mut S,
    data: &SfmrData,
    image_count: usize,
    is_embedded: bool,
) -> Result<u128, SfmrError> {
    // === Images ===
    let mut images_hasher = Xxh3::new();

    // images/camera_indexes
    binary_hashed(
        sink,
        &entries::images_camera_indexes(image_count),
        &row_major_bytes(&data.camera_indexes),
        &mut images_hasher,
    )?;

    // images/focal_adjustments (optional). It sorts after
    // feature_tool_hashes and before image_file_hashes, so its slot is after
    // the hash column in a sift_files file and before it in an
    // embedded_patches one.
    let focal_adjustments: Option<Vec<f64>> = data
        .focal_adjustments
        .as_ref()
        .map(|a| a.iter().copied().collect());
    // images/gradient_structure_tensors_xx_yy_xy sorts right after
    // focal_adjustments, so the two are written together.
    let tensors: Option<Vec<f32>> = data.image_readings.as_ref().map(|r| {
        r.gradient_structure_tensors_xx_yy_xy
            .iter()
            .copied()
            .collect()
    });
    let write_focal = |sink: &mut S, hasher: &mut Xxh3| -> Result<(), SfmrError> {
        if let Some(values) = &focal_adjustments {
            binary_hashed(
                sink,
                &entries::images_focal_adjustments(image_count),
                bytemuck::cast_slice(values),
                hasher,
            )?;
        }
        if let Some(values) = &tensors {
            binary_hashed(
                sink,
                &entries::images_gradient_structure_tensors_xx_yy_xy(image_count),
                bytemuck::cast_slice(values),
                hasher,
            )?;
        }
        Ok(())
    };

    // images/feature_tool_hashes (sift_files) or images/image_file_hashes
    // (embedded_patches). Files are emitted in lexicographic path order (see
    // spec §Hashing); both names occupy the same slot, after depth_statistics.json.
    if is_embedded {
        write_focal(sink, &mut images_hasher)?;
        let hash_bytes: Vec<u8> = data
            .image_file_hashes
            .as_ref()
            .unwrap()
            .iter()
            .flat_map(|h| h.iter().copied())
            .collect();
        binary_hashed(
            sink,
            &entries::images_image_file_hashes(image_count),
            &hash_bytes,
            &mut images_hasher,
        )?;
    } else {
        let hash_bytes: Vec<u8> = data
            .feature_tool_hashes
            .as_ref()
            .unwrap()
            .iter()
            .flat_map(|h| h.iter().copied())
            .collect();
        binary_hashed(
            sink,
            &entries::images_feature_tool_hashes(image_count),
            &hash_bytes,
            &mut images_hasher,
        )?;
        write_focal(sink, &mut images_hasher)?;
    }

    // images/metadata.json
    let has_thumbnails = data.thumbnails_y_x_rgb.is_some();
    let mut images_meta = serde_json::json!({
        "image_count": image_count,
        "has_thumbnails": has_thumbnails,
        "thumbnail_size": has_thumbnails.then_some(THUMBNAIL_SIZE),
    });
    if let Some(readings) = &data.image_readings {
        images_meta["image_to_gray"] = readings.image_to_gray.clone();
    }
    let bytes = sink.write_json(entries::images_metadata(), &images_meta)?;
    images_hasher.update(&bytes);

    // images/names.json
    let bytes = sink.write_json(entries::images_names(), &data.image_names)?;
    images_hasher.update(&bytes);

    // images/principal_point_adjustments_xy (optional; after names.json,
    // before quaternions_wxyz)
    if let Some(offsets) = &data.principal_point_adjustments_xy {
        let values: Vec<f64> = offsets.iter().copied().collect();
        binary_hashed(
            sink,
            &entries::images_principal_point_adjustments_xy(image_count),
            bytemuck::cast_slice(&values),
            &mut images_hasher,
        )?;
    }

    // images/quaternions_wxyz
    binary_hashed(
        sink,
        &entries::images_quaternions_wxyz(image_count),
        &row_major_bytes(&data.quaternions_wxyz),
        &mut images_hasher,
    )?;

    // images/radial_bspline_adjustments and images/rolling_shutter_rates_xyz
    // (optional; after quaternions_wxyz, before sift_content_hashes, in that
    // order)
    for (column, name) in [
        (
            &data.radial_bspline_adjustments,
            entries::images_radial_bspline_adjustments(image_count),
        ),
        (
            &data.rolling_shutter_rates_xyz,
            entries::images_rolling_shutter_rates_xyz(image_count),
        ),
    ] {
        if let Some(column) = column {
            let values: Vec<f64> = column.iter().copied().collect();
            binary_hashed(
                sink,
                &name,
                bytemuck::cast_slice(&values),
                &mut images_hasher,
            )?;
        }
    }

    // images/sharpness (float16; after rolling_shutter_rates_xyz, before
    // sift_content_hashes and thumbnails_y_x_rgb)
    if let Some(readings) = &data.image_readings {
        binary_hashed(
            sink,
            &entries::images_sharpness(image_count),
            &crate::float16::float16_bytes(readings.sharpness.iter()),
            &mut images_hasher,
        )?;
    }

    // images/sift_content_hashes (sift_files only; absent in embedded_patches)
    if !is_embedded {
        let hash_bytes: Vec<u8> = data
            .sift_content_hashes
            .as_ref()
            .unwrap()
            .iter()
            .flat_map(|h| h.iter().copied())
            .collect();
        binary_hashed(
            sink,
            &entries::images_sift_content_hashes(image_count),
            &hash_bytes,
            &mut images_hasher,
        )?;
    }

    // images/thumbnails_y_x_rgb (optional; absent from the digest when absent)
    if let Some(thumbnails) = &data.thumbnails_y_x_rgb {
        binary_hashed(
            sink,
            &entries::images_thumbnails_y_x_rgb(image_count),
            &row_major_bytes(thumbnails),
            &mut images_hasher,
        )?;
    }

    // images/translations_xyz
    binary_hashed(
        sink,
        &entries::images_translations_xyz(image_count),
        &row_major_bytes(&data.translations_xyz),
        &mut images_hasher,
    )?;

    Ok(images_hasher.digest128())
}

/// The `w` column and the row-major `u` and `v` of a value with the patch
/// frame, the arrays a writer derives the normals of finite
/// patched points from, or `None` where it has no frame or a shape disagrees
/// with `normals`, the normals being written (which the dimension checks
/// report).
fn patch_frame_columns(
    data: &SfmrData,
    normals: &ndarray::Array2<f32>,
) -> Option<(Vec<f64>, Vec<f32>, Vec<f32>)> {
    let (u, v) = (
        data.patch_u_halfvec_xyz.as_ref()?,
        data.patch_v_halfvec_xyz.as_ref()?,
    );
    let p = data.positions_xyzw.shape()[0];
    let shapes_agree = data.positions_xyzw.shape() == [p, 4]
        && normals.shape() == [p, 3]
        && u.shape() == [p, 3]
        && v.shape() == [p, 3];
    shapes_agree.then(|| {
        (
            data.positions_xyzw.column(3).to_vec(),
            u.iter().copied().collect(),
            v.iter().copied().collect(),
        )
    })
}

/// `normals` with the normal of every finite point with a patch in `data` set
/// to `normalize(u × v)`, the normal a file derives for it. A
/// point whose frame is degenerate keeps its normal, which the file stores.
/// Borrowed when nothing changes.
fn with_patch_normals<'a>(
    data: &SfmrData,
    normals: Cow<'a, ndarray::Array2<f32>>,
) -> Cow<'a, ndarray::Array2<f32>> {
    let Some((w, u, v)) = patch_frame_columns(data, &normals) else {
        return normals;
    };
    let given: Vec<f32> = normals.iter().copied().collect();
    let mut values = given.clone();
    PatchFrameRows {
        w: &w,
        u: &u,
        v: &v,
    }
    .fill(&mut values);
    if values == given {
        return normals;
    }
    Cow::Owned(
        ndarray::Array2::from_shape_vec(normals.raw_dim(), values).expect("the shape was checked"),
    )
}

/// [`with_patch_normals`] applied to `data`'s own normals.
fn derive_patch_normals_in_place(data: &mut SfmrData) {
    let Some(normals) = data.normals_xyz.as_ref() else {
        return;
    };
    if let Cow::Owned(derived) = with_patch_normals(data, Cow::Borrowed(normals)) {
        data.normals_xyz = Some(derived);
    }
}

fn write_points3d<S: EntrySink>(
    sink: &mut S,
    data: &SfmrData,
    normals_xyz: Option<&ndarray::Array2<f32>>,
    point_count: usize,
    image_count: usize,
) -> Result<u128, SfmrError> {
    // === Points3D (hashed in lexicographic path order) ===
    // The optional per-point patch frame (`patch_u_halfvec_xyz`,
    // `patch_v_halfvec_xyz`, and an optional `patch_bitmaps_y_x_rgba`) lives in
    // this section, beside the normal.
    validate_patch_dimensions(data, point_count)?;
    // The constraint triple is written only when it says something: a set in
    // which every point is free is exactly the absent set, and dropping it
    // keeps a file whose caller never used constraints byte-identical to one
    // written before the columns existed.
    let constraints = point_constraints_to_write(data, point_count, image_count)?;
    let mut points3d_hasher = Xxh3::new();

    // points3d/colors_rgb
    binary_hashed(
        sink,
        &entries::points3d_colors_rgb(point_count),
        &row_major_bytes(&data.colors_rgb),
        &mut points3d_hasher,
    )?;

    // points3d/constraint_distances and points3d/constraint_reference_images
    // (optional; lexicographically after colors_rgb, before metadata.json). Two of the constraint triple; the third sorts much later.
    if let Some((_, constraint_distances, constraint_reference_images)) = &constraints {
        binary_hashed(
            sink,
            &entries::points3d_constraint_distances(point_count),
            bytemuck::cast_slice(constraint_distances.as_ref()),
            &mut points3d_hasher,
        )?;
        binary_hashed(
            sink,
            &entries::points3d_constraint_reference_images(point_count),
            bytemuck::cast_slice(constraint_reference_images.as_ref()),
            &mut points3d_hasher,
        )?;
    }

    // points3d/metadata.json (records which optional per-point arrays are
    // present, and -- when the constraint columns are -- the legend their codes
    // index).
    let patch_bitmap_resolution = data.patch_bitmaps_y_x_rgba.as_ref().map(|b| b.shape()[1]);
    let mut points3d_meta = serde_json::json!({
        "point_count": point_count,
        "has_normals": normals_xyz.is_some(),
        "has_normal_confidence": data.normal_confidence.is_some(),
        "has_point_constraints": constraints.is_some(),
        "has_uv_frames": data.patch_u_halfvec_xyz.is_some(),
        "has_patch_bitmaps": data.patch_bitmaps_y_x_rgba.is_some(),
        "patch_bitmap_resolution": patch_bitmap_resolution,
        "has_patch_surface": data.patch_surface.is_some(),
        "patch_surface_resolution": data.patch_surface.as_ref().map(|s| s.resolution),
    });
    if constraints.is_some() {
        points3d_meta.as_object_mut().unwrap().insert(
            "point_constraint_names".into(),
            serde_json::json!(PointConstraint::NAMES),
        );
    }
    // With the patch surface, the legend its status codes index and the
    // coding of its height codes, exactly as the format states them.
    if data.patch_surface.is_some() {
        let object = points3d_meta.as_object_mut().unwrap();
        object.insert(
            "patch_surface_status_names".into(),
            serde_json::json!(crate::PatchSurfaceStatus::NAMES),
        );
        object.insert(
            "patch_height_coding".into(),
            crate::patch_surface::patch_height_coding(),
        );
    }
    let bytes = sink.write_json(entries::points3d_metadata(), &points3d_meta)?;
    points3d_hasher.update(&bytes);

    // points3d/normal_confidence (optional). Unlike the normals just
    // above — which are merged with the geometry recompute so missing rows get
    // filled — this array passes through *untouched*: the writer never invents
    // or adjusts a confidence value, not even for the normals it fills in. A
    // caller that supplies both is responsible for keeping them coherent.
    if let Some(normal_confidence) = &data.normal_confidence {
        binary_hashed(
            sink,
            &entries::points3d_normal_confidence(point_count),
            &row_major_bytes(normal_confidence),
            &mut points3d_hasher,
        )?;
    }

    // points3d/normals_xyz (optional), the full column of a file without the
    // patch frame. With the frame the normals the frame gives are not stored, and the rest
    // go to points3d/underived_normals_xyz, written last below.
    let underived_normals: Option<Vec<f32>> = match (&normals_xyz, &data.patch_u_halfvec_xyz) {
        (Some(normals_xyz), Some(_)) => {
            let (w, u, v) = patch_frame_columns(data, normals_xyz).ok_or_else(|| {
                SfmrError::ShapeMismatch(
                    "normals_xyz, the patch frame and positions_xyzw do not agree in their \
                     point counts"
                        .into(),
                )
            })?;
            let normals = row_major_elements(normals_xyz);
            Some(
                PatchFrameRows {
                    w: &w,
                    u: &u,
                    v: &v,
                }
                .underived_rows(&normals),
            )
        }
        (Some(normals_xyz), None) => {
            binary_hashed(
                sink,
                &entries::points3d_normals(point_count),
                &row_major_bytes(normals_xyz),
                &mut points3d_hasher,
            )?;
            None
        }
        (None, _) => None,
    };

    // Optional patch frame, in lexicographic order: bitmaps, the patch
    // surface's heights and status, u, v.
    if let Some(bitmaps) = &data.patch_bitmaps_y_x_rgba {
        let r = bitmaps.shape()[1];
        binary_hashed(
            sink,
            &entries::points3d_patch_bitmaps_y_x_rgba(point_count, r),
            &row_major_bytes(bitmaps),
            &mut points3d_hasher,
        )?;
    }
    if let Some(surface) = &data.patch_surface {
        binary_hashed(
            sink,
            &entries::points3d_patch_height_codes_y_x(point_count, surface.resolution),
            &row_major_bytes(&surface.height_codes_y_x),
            &mut points3d_hasher,
        )?;
        binary_hashed(
            sink,
            &entries::points3d_patch_surface_status(point_count),
            &row_major_bytes(&surface.status),
            &mut points3d_hasher,
        )?;
    }
    if let Some(u) = &data.patch_u_halfvec_xyz {
        binary_hashed(
            sink,
            &entries::points3d_patch_u_halfvec_xyz(point_count),
            &row_major_bytes(u),
            &mut points3d_hasher,
        )?;
    }
    if let Some(v) = &data.patch_v_halfvec_xyz {
        binary_hashed(
            sink,
            &entries::points3d_patch_v_halfvec_xyz(point_count),
            &row_major_bytes(v),
            &mut points3d_hasher,
        )?;
    }

    // points3d/point_constraints (optional; lexicographically after
    // the patch frame, before positions_xyzw). The third of the constraint
    // triple.
    if let Some((point_constraints, _, _)) = &constraints {
        binary_hashed(
            sink,
            &entries::points3d_point_constraints(point_count),
            point_constraints,
            &mut points3d_hasher,
        )?;
    }

    // points3d/positions_xyzw
    binary_hashed(
        sink,
        &entries::points3d_positions(point_count),
        &row_major_bytes(&data.positions_xyzw),
        &mut points3d_hasher,
    )?;

    // points3d/reprojection_errors
    binary_hashed(
        sink,
        &entries::points3d_reprojection_errors(point_count),
        &row_major_bytes(&data.reprojection_errors),
        &mut points3d_hasher,
    )?;

    // points3d/underived_normals_xyz (with the patch frame and normals; sorts
    // last), absent when every normal is derived or at
    // infinity.
    if let Some(rows) = underived_normals.filter(|rows| !rows.is_empty()) {
        binary_hashed(
            sink,
            &entries::points3d_underived_normals(rows.len() / 3),
            bytemuck::cast_slice(&rows),
            &mut points3d_hasher,
        )?;
    }

    Ok(points3d_hasher.digest128())
}

fn write_tracks<S: EntrySink>(
    sink: &mut S,
    data: &SfmrData,
    observation_count: usize,
    point_count: usize,
    is_embedded: bool,
) -> Result<u128, SfmrError> {
    // === Tracks (hashed in lexicographic path order) ===
    let mut tracks_hasher = Xxh3::new();
    let readings = data.observation_readings.as_ref();
    // The observation-reading columns (optional, present together), each in
    // its lexicographic slot among the other tracks entries.
    let write_readings =
        |sink: &mut S, columns: &[ReadingColumn], hasher: &mut Xxh3| -> Result<(), SfmrError> {
            if let Some(readings) = readings {
                for &column in columns {
                    binary_hashed(
                        sink,
                        &column.entry(observation_count),
                        &readings.bytes(column),
                        hasher,
                    )?;
                }
            }
            Ok(())
        };

    // tracks/blur_matched_bitmap_zncc_deficit (optional; sorts first)
    write_readings(
        sink,
        &[ReadingColumn::BlurMatchedBitmapZncc],
        &mut tracks_hasher,
    )?;

    // tracks/feature_indexes (sift_files only; lexicographically before image_indexes)
    if !is_embedded {
        binary_hashed(
            sink,
            &entries::tracks_feature_indexes(observation_count),
            &row_major_bytes(data.feature_indexes.as_ref().unwrap()),
            &mut tracks_hasher,
        )?;
    }

    // tracks/image_indexes
    binary_hashed(
        sink,
        &entries::tracks_image_indexes(observation_count),
        &row_major_bytes(&data.image_indexes),
        &mut tracks_hasher,
    )?;

    // tracks/keypoints_xy (every observation's pixel, in either mode; missing
    // only from the hash of a sift_files value read from an older file without
    // it; lexicographically after image_indexes, before metadata.json)
    if let Some(keypoints_xy) = &data.keypoints_xy {
        binary_hashed(
            sink,
            &entries::tracks_keypoints_xy(observation_count),
            &row_major_bytes(keypoints_xy),
            &mut tracks_hasher,
        )?;
    }

    // tracks/metadata.json
    let mut tracks_meta = serde_json::json!({
        "observation_count": observation_count,
        "has_feature_indexes": !is_embedded,
        "has_keypoints_xy": data.keypoints_xy.is_some(),
        "has_observation_confidence": data.observation_confidence.is_some(),
    });
    // Written only where the readings are present, so a file without them
    // keeps the bytes, and the content hash, it had before the columns
    // existed. A missing flag reads as `false`.
    if let Some(readings) = readings {
        tracks_meta[HAS_OBSERVATION_READINGS] = serde_json::Value::Bool(true);
        tracks_meta[OBSERVATION_READING_OPTIONS] = serde_json::to_value(readings.options)
            .map_err(|e| SfmrError::InvalidFormat(format!("{OBSERVATION_READING_OPTIONS}: {e}")))?;
    }
    // With the patch surface, how its visibility bits are packed, exactly as
    // the format states it.
    if data.patch_surface.is_some() {
        tracks_meta["patch_visibility_coding"] = crate::patch_surface::patch_visibility_coding();
    }
    let bytes = sink.write_json(entries::tracks_metadata(), &tracks_meta)?;
    tracks_hasher.update(&bytes);

    // tracks/observation_confidence (optional; lexicographically
    // after metadata.json, before observation_counts). Defined in both feature
    // sources, since it rates observations rather than any mode-specific
    // column. The array passes through *untouched*: the writer never invents or
    // adjusts a confidence value, it only permutes it alongside the other
    // per-observation arrays when the tracks need sorting.
    if let Some(observation_confidence) = &data.observation_confidence {
        binary_hashed(
            sink,
            &entries::tracks_observation_confidence(observation_count),
            &row_major_bytes(observation_confidence),
            &mut tracks_hasher,
        )?;
    }

    // tracks/observation_counts
    binary_hashed(
        sink,
        &entries::tracks_observation_counts(point_count),
        &row_major_bytes(&data.observation_counts),
        &mut tracks_hasher,
    )?;

    // tracks/patch_visibility_y_x_bits (optional, the patch surface; after
    // observation_counts, before plain_bitmap_zncc_deficit and point_indexes)
    if let Some(surface) = &data.patch_surface {
        let bits = &surface.visibility_y_x_bits;
        binary_hashed(
            sink,
            &entries::tracks_patch_visibility_y_x_bits(observation_count, bits.ncols()),
            &row_major_bytes(bits),
            &mut tracks_hasher,
        )?;
    }

    // tracks/plain_bitmap_zncc_deficit (optional; after observation_counts, before
    // point_indexes)
    write_readings(sink, &[ReadingColumn::PlainBitmapZncc], &mut tracks_hasher)?;

    // tracks/point_indexes
    binary_hashed(
        sink,
        &entries::tracks_point_indexes(observation_count),
        &row_major_bytes(&data.point_indexes),
        &mut tracks_hasher,
    )?;

    // tracks/reference_observations (present exactly with the patch frame;
    // lexicographically after point_indexes)
    if let Some(reference_observations) = &data.reference_observations {
        binary_hashed(
            sink,
            &entries::tracks_reference_observations(point_count),
            &row_major_bytes(reference_observations),
            &mut tracks_hasher,
        )?;
    }

    // tracks/zncc_self_similarity_* (optional; sort last)
    write_readings(sink, &ReadingColumn::ALL[2..], &mut tracks_hasher)?;

    Ok(tracks_hasher.digest128())
}

/// Write the `colour_model/` section, its thirteen entries hashed in
/// lexicographic path order, and give back the section hash.
fn write_colour_model<S: EntrySink>(
    sink: &mut S,
    columns: &ColourModelColumns,
    view_direction_terms: &ViewDirectionTermColumns,
    image_count: usize,
    camera_count: usize,
    point_count: usize,
) -> Result<u128, SfmrError> {
    let mut hasher = Xxh3::new();
    binary_hashed(
        sink,
        &entries::colour_model_camera_response_covered_levels(camera_count),
        &row_major_bytes(&columns.camera_response_covered_levels),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_camera_response_q2(camera_count),
        &row_major_bytes(&columns.camera_response_q2),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_camera_response_status(camera_count),
        &row_major_bytes(&columns.camera_response_status),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_camera_vignetting_covered_radii(camera_count),
        &row_major_bytes(&columns.camera_vignetting_covered_radii),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_camera_vignetting_rgb_r2_r4_r6(camera_count),
        &row_major_bytes(&columns.camera_vignetting_rgb_r2_r4_r6),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_image_channel_offset_standard_errors(image_count),
        &row_major_bytes(&columns.image_channel_offset_standard_errors),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_image_channel_offsets_rgb(image_count),
        &row_major_bytes(&columns.image_channel_offsets_rgb),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_image_exposure_offset_standard_errors(image_count),
        &row_major_bytes(&columns.image_exposure_offset_standard_errors),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_image_exposure_offsets(image_count),
        &row_major_bytes(&columns.image_exposure_offsets),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_image_status(image_count),
        &row_major_bytes(&columns.image_status),
        &mut hasher,
    )?;
    let bytes = sink.write_json(
        entries::colour_model_metadata(),
        &columns.metadata_json(image_count, camera_count),
    )?;
    hasher.update(&bytes);
    binary_hashed(
        sink,
        &entries::colour_model_point_view_direction_coefficients(point_count),
        &crate::float16::float16_bytes(&view_direction_terms.coefficients),
        &mut hasher,
    )?;
    binary_hashed(
        sink,
        &entries::colour_model_point_view_direction_status(point_count),
        &row_major_bytes(&view_direction_terms.status),
        &mut hasher,
    )?;
    Ok(hasher.digest128())
}

/// Write the `measurements/` section, every kind present, and return its hash
/// over all their entries in lexicographic path order; `None` when no kind is
/// present, so the file has no section.
fn write_measurements<S: EntrySink>(
    sink: &mut S,
    measurements: &MeasurementsData,
) -> Result<Option<u128>, SfmrError> {
    if measurements.is_empty() {
        return Ok(None);
    }
    // The kinds are written in the order of their directory names, so one
    // hasher sees every entry in lexicographic path order.
    let mut measurements_hasher = Xxh3::new();
    if let Some(distance) = &measurements.distance {
        write_distance_measurements(sink, distance, &mut measurements_hasher)?;
    }
    Ok(Some(measurements_hasher.digest128()))
}

/// Write the `annotations/` section, every kind present, and return its hash
/// over all their entries in lexicographic path order; `None` when no kind is
/// present, so the file has no section.
fn write_annotations<S: EntrySink>(
    sink: &mut S,
    annotations: &AnnotationsData,
) -> Result<Option<u128>, SfmrError> {
    if annotations.is_empty() {
        return Ok(None);
    }
    // The kinds are written in the order of their directory names, so one
    // hasher sees every entry in lexicographic path order.
    let mut annotations_hasher = Xxh3::new();
    if let Some(edge) = &annotations.edge {
        write_edge_annotations(sink, edge, &mut annotations_hasher)?;
    }
    Ok(Some(annotations_hasher.digest128()))
}

/// Write the edge kind's entries under `annotations/edge/`, in lexicographic
/// path order, into `annotations_hasher`.
fn write_edge_annotations<S: EntrySink>(
    sink: &mut S,
    edges: &EdgeAnnotationsData,
    annotations_hasher: &mut Xxh3,
) -> Result<(), SfmrError> {
    let n = edges.len();
    let v = edges.vertex_count();

    // annotations/edge/image_indexes
    binary_hashed(
        sink,
        &entries::edge_annotations_image_indexes(v),
        &row_major_bytes(&edges.image_indexes),
        annotations_hasher,
    )?;

    // annotations/edge/labels.json
    let bytes = sink.write_json(entries::edge_annotations_labels(), &edges.labels)?;
    annotations_hasher.update(&bytes);

    // annotations/edge/metadata.json
    let meta = EdgeAnnotationsMetadata {
        annotation_edge_count: n as u32,
        edge_vertex_count: v as u32,
    };
    let bytes = sink.write_json(entries::edge_annotations_metadata(), &meta)?;
    annotations_hasher.update(&bytes);

    // annotations/edge/vertex_counts
    binary_hashed(
        sink,
        &entries::edge_annotations_vertex_counts(n),
        &row_major_bytes(&edges.vertex_counts),
        annotations_hasher,
    )?;

    // annotations/edge/vertex_sides_left_right
    binary_hashed(
        sink,
        &entries::edge_annotations_vertex_sides_left_right(v),
        &row_major_bytes(&edges.vertex_sides_left_right),
        annotations_hasher,
    )?;

    // annotations/edge/vertex_tangents_xy
    binary_hashed(
        sink,
        &entries::edge_annotations_vertex_tangents_xy(v),
        &row_major_bytes(&edges.vertex_tangents_xy),
        annotations_hasher,
    )?;

    // annotations/edge/vertices_xy
    binary_hashed(
        sink,
        &entries::edge_annotations_vertices_xy(v),
        &row_major_bytes(&edges.vertices_xy),
        annotations_hasher,
    )?;

    Ok(())
}

/// Write the distance kind's entries under `measurements/distance/`, in
/// lexicographic path order, into `measurements_hasher`.
fn write_distance_measurements<S: EntrySink>(
    sink: &mut S,
    measurements: &DistanceMeasurementsData,
    measurements_hasher: &mut Xxh3,
) -> Result<(), SfmrError> {
    let n = measurements.len();

    // measurements/distance/distances
    binary_hashed(
        sink,
        &entries::distance_measurements_distances(n),
        &row_major_bytes(&measurements.distances),
        measurements_hasher,
    )?;

    // measurements/distance/endpoints_xy
    binary_hashed(
        sink,
        &entries::distance_measurements_endpoints_xy(n),
        &row_major_bytes(&measurements.endpoints_xy),
        measurements_hasher,
    )?;

    // measurements/distance/image_indexes
    binary_hashed(
        sink,
        &entries::distance_measurements_image_indexes(n),
        &row_major_bytes(&measurements.image_indexes),
        measurements_hasher,
    )?;

    // measurements/distance/labels.json
    let bytes = sink.write_json(
        entries::distance_measurements_labels(),
        &measurements.labels,
    )?;
    measurements_hasher.update(&bytes);

    // measurements/distance/metadata.json
    let meta = DistanceMeasurementsMetadata {
        distance_measurement_count: n as u32,
        unit_names: LengthUnit::NAMES.iter().map(|&s| s.to_string()).collect(),
    };
    let bytes = sink.write_json(entries::distance_measurements_metadata(), &meta)?;
    measurements_hasher.update(&bytes);

    // measurements/distance/units
    binary_hashed(
        sink,
        &entries::distance_measurements_units(n),
        &row_major_bytes(&measurements.units),
        measurements_hasher,
    )?;

    Ok(())
}

/// The three constraint columns in row-major order: the constraint per point,
/// the distance it is held at, and the image that distance is measured from.
type PointConstraintSlices<'a> = (Cow<'a, [u8]>, Cow<'a, [f64]>, Cow<'a, [u32]>);

/// The per-point constraint triple to write, or `None` when the file carries
/// none.
///
/// The column arrives on the canonical numbering -- what a reader hands back,
/// and what this writer states as the file's `point_constraint_names` -- so
/// resolving it through [`PointConstraint::ALL`] both refuses a code outside
/// that numbering and gives [`validate_point_constraints`] the constraints to
/// hold the rest of the triple to.
///
/// The triple is then dropped when every point is free, which is the same
/// statement as its absence: a caller that never constrained a point writes an
/// archive with no constraint columns. The slices borrow `data` when its
/// arrays are in standard layout, so the caller writes them directly.
fn point_constraints_to_write(
    data: &SfmrData,
    point_count: usize,
    image_count: usize,
) -> Result<Option<PointConstraintSlices<'_>>, SfmrError> {
    let point_constraints = data.point_constraints.as_ref().map(row_major_elements);
    let resolved = point_constraints
        .as_ref()
        .map(|c| resolve_point_constraints(c, &PointConstraint::ALL))
        .transpose()
        .map_err(SfmrError::InvalidFormat)?;
    let constraint_distances = data.constraint_distances.as_ref().map(row_major_elements);
    let constraint_reference_images = data
        .constraint_reference_images
        .as_ref()
        .map(row_major_elements);
    validate_point_constraints(
        resolved.as_deref(),
        constraint_distances.as_deref(),
        constraint_reference_images.as_deref(),
        &data.positions_xyzw,
        point_count,
        image_count,
    )
    .map_err(SfmrError::InvalidFormat)?;
    let (Some(point_constraints), Some(constraint_distances), Some(constraint_reference_images)) = (
        point_constraints,
        constraint_distances,
        constraint_reference_images,
    ) else {
        return Ok(None);
    };
    if point_constraints
        .iter()
        .all(|&k| k == POINT_CONSTRAINT_FREE)
    {
        return Ok(None);
    }
    Ok(Some((
        point_constraints,
        constraint_distances,
        constraint_reference_images,
    )))
}

/// Validate the optional per-point patch frame arrays: `patch_u_halfvec_xyz`
/// and `patch_v_halfvec_xyz` must be present together and shaped `(P, 3)`;
/// bitmaps must be shaped `(P, R, R, 4)`.
fn validate_patch_dimensions(data: &SfmrData, point_count: usize) -> Result<(), SfmrError> {
    let check = |name: &str, got: &[usize]| -> Result<(), SfmrError> {
        if got != [point_count, 3] {
            return Err(SfmrError::ShapeMismatch(format!(
                "points3d/{name} shape {got:?} != [{point_count}, 3]"
            )));
        }
        Ok(())
    };
    if data.patch_u_halfvec_xyz.is_some() != data.patch_v_halfvec_xyz.is_some() {
        return Err(SfmrError::ShapeMismatch(
            "patch_u_halfvec_xyz and patch_v_halfvec_xyz must be present together".into(),
        ));
    }
    if let Some(u) = &data.patch_u_halfvec_xyz {
        check("patch_u_halfvec_xyz", u.shape())?;
    }
    if let Some(v) = &data.patch_v_halfvec_xyz {
        check("patch_v_halfvec_xyz", v.shape())?;
    }
    // That bitmaps require the frame is a presence rule, checked with the
    // others in `presence_of`.
    if let Some(b) = &data.patch_bitmaps_y_x_rgba {
        let s = b.shape();
        if s.len() != 4 || s[0] != point_count || s[1] != s[2] || s[3] != 4 {
            return Err(SfmrError::ShapeMismatch(format!(
                "points3d/patch_bitmaps_y_x_rgba shape {s:?} != [{point_count}, R, R, 4]"
            )));
        }
    }
    Ok(())
}

/// Check if tracks are sorted by `(point_indexes, image_indexes)` and sort
/// them in-place if not, with every other per-observation column, and move
/// each reference observation with the row it names. This is a no-op when
/// tracks are already sorted.
///
/// When a per-observation column has another number of rows than
/// `point_indexes`, `data` is left as it is, for the validation that follows
/// to refuse.
///
/// Every write runs this, and so does `sfmtool-core` when it builds its
/// in-memory reconstruction from track rows that are not in point order.
pub fn ensure_tracks_sorted(data: &mut SfmrData) {
    let n = data.point_indexes.len();
    if n <= 1 {
        return;
    }
    let differs = |rows: Option<usize>| rows.is_some_and(|rows| rows != n);
    if data.image_indexes.len() != n
        || differs(data.feature_indexes.as_ref().map(|c| c.len()))
        || differs(data.keypoints_xy.as_ref().map(|c| c.nrows()))
        || differs(data.observation_confidence.as_ref().map(|c| c.len()))
        || differs(
            data.patch_surface
                .as_ref()
                .map(|s| s.visibility_y_x_bits.nrows()),
        )
        || data
            .observation_readings
            .as_ref()
            .is_some_and(|r| r.validate(n).is_err())
        || data.keypoints_xy.as_ref().is_some_and(|c| c.ncols() != 2)
    {
        return;
    }

    let p3d = row_major_elements(&data.point_indexes);
    let img = row_major_elements(&data.image_indexes);

    // Check if already sorted
    let sorted = p3d
        .windows(2)
        .zip(img.windows(2))
        .all(|(p, i)| p[0] < p[1] || (p[0] == p[1] && i[0] <= i[1]));
    if sorted {
        return;
    }

    // Build permutation indices and sort by (points3d_index, image_index)
    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_unstable_by(|&a, &b| p3d[a].cmp(&p3d[b]).then_with(|| img[a].cmp(&img[b])));
    let p3d_before: Vec<u32> = p3d.to_vec();

    // Apply permutation to every present per-observation array.
    let reorder = |arr: &mut ndarray::Array1<u32>, perm: &[usize]| {
        let old: Vec<u32> = arr.to_vec();
        for (i, &pi) in perm.iter().enumerate() {
            arr[i] = old[pi];
        }
    };
    reorder(&mut data.point_indexes, &perm);
    reorder(&mut data.image_indexes, &perm);
    if let Some(fi) = data.feature_indexes.as_mut() {
        reorder(fi, &perm);
    }
    if let Some(kp) = data.keypoints_xy.as_mut() {
        let old = kp.clone();
        for (i, &pi) in perm.iter().enumerate() {
            kp[[i, 0]] = old[[pi, 0]];
            kp[[i, 1]] = old[[pi, 1]];
        }
    }
    if let Some(oc) = data.observation_confidence.as_mut() {
        let old: Vec<u8> = oc.to_vec();
        for (i, &pi) in perm.iter().enumerate() {
            oc[i] = old[pi];
        }
    }
    if let Some(readings) = data.observation_readings.as_mut() {
        *readings = readings.select(&perm);
    }
    if let Some(surface) = data.patch_surface.as_mut() {
        surface.visibility_y_x_bits = surface.visibility_y_x_bits.select(ndarray::Axis(0), &perm);
    }
    // A reference observation counts within its point's run, so it moves with
    // the observation it names: the `k`-th of the point's observations in the
    // order they were handed in, found again in the sorted run.
    if let Some(reference) = data.reference_observations.as_mut() {
        // Per point, the input positions of its observations, in input order.
        let mut runs: Vec<Vec<usize>> = vec![Vec::new(); reference.len()];
        for (i, &p) in p3d_before.iter().enumerate() {
            if let Some(run) = runs.get_mut(p as usize) {
                run.push(i);
            }
        }
        let mut sorted_at = vec![0usize; n];
        for (i, &pi) in perm.iter().enumerate() {
            sorted_at[pi] = i;
        }
        // Where each point's run starts in the sorted arrays.
        let mut run_start = vec![usize::MAX; reference.len()];
        for (i, &p) in data.point_indexes.iter().enumerate() {
            if let Some(start) = run_start.get_mut(p as usize) {
                *start = (*start).min(i);
            }
        }
        for (p, r) in reference.iter_mut().enumerate() {
            if *r < 0 {
                continue;
            }
            // An index past its track is left as it is, for the validation
            // that follows to refuse, as it would were the tracks sorted.
            if let Some(&input) = runs[p].get(*r as usize) {
                *r = (sorted_at[input] - run_start[p]) as i32;
            }
        }
    }
}

/// What the presence rules need to know about `data`, read off its columns.
fn presence_of(data: &SfmrData) -> OptionalPresence {
    OptionalPresence {
        embedded_patches: data.metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES,
        normals: data.normals_xyz.is_some(),
        normal_confidence: data.normal_confidence.is_some(),
        patch_frame: data.patch_u_halfvec_xyz.is_some() && data.patch_v_halfvec_xyz.is_some(),
        patch_bitmaps: data.patch_bitmaps_y_x_rgba.is_some(),
        patch_surface: data.patch_surface.is_some(),
    }
}

/// Validate that `feature_source` is recognized and the mode-appropriate columns
/// are present *and the opposite-mode identity columns absent* — no file states
/// both ways of identifying an observation, so a contradictory `SfmrData` is
/// rejected rather than silently dropping the column the chosen mode does not
/// write.
///
/// `keypoints_xy` is the one column both modes carry: under `embedded_patches`
/// it is the observation coordinate, and under `sift_files` it states where
/// each observation the `feature_indexes` name sits. It identifies nothing on
/// its own, so carrying it alongside the `.sift` link is not a contradiction —
/// unlike `image_file_hashes`, which is `embedded_patches`' substitute for the
/// `.sift` hash pair and stays forbidden under `sift_files`. Its presence in a
/// `sift_files` value is checked by [`write_sfmr_with_options`] rather than
/// here, so [`content_hash_of`] still hashes a value read from an older file
/// without it.
fn validate_feature_source(data: &SfmrData) -> Result<(), SfmrError> {
    let src = data.metadata.feature_source.as_str();
    let present = |name: &str, ok: bool| -> Result<(), SfmrError> {
        if !ok {
            return Err(SfmrError::InvalidFormat(format!(
                "feature_source = {src:?} requires {name}"
            )));
        }
        Ok(())
    };
    let absent = |name: &str, ok: bool| -> Result<(), SfmrError> {
        if !ok {
            return Err(SfmrError::InvalidFormat(format!(
                "feature_source = {src:?} must not carry {name}"
            )));
        }
        Ok(())
    };
    match src {
        FEATURE_SOURCE_SIFT_FILES => {
            present("feature_indexes", data.feature_indexes.is_some())?;
            present("feature_tool_hashes", data.feature_tool_hashes.is_some())?;
            present("sift_content_hashes", data.sift_content_hashes.is_some())?;
            absent("image_file_hashes", data.image_file_hashes.is_none())?;
        }
        FEATURE_SOURCE_EMBEDDED_PATCHES => {
            present("keypoints_xy", data.keypoints_xy.is_some())?;
            present("image_file_hashes", data.image_file_hashes.is_some())?;
            absent("feature_indexes", data.feature_indexes.is_none())?;
            absent("feature_tool_hashes", data.feature_tool_hashes.is_none())?;
            absent("sift_content_hashes", data.sift_content_hashes.is_none())?;
        }
        other => {
            return Err(SfmrError::InvalidFormat(format!(
                "unknown feature_source {other:?} (expected {FEATURE_SOURCE_SIFT_FILES:?} \
                 or {FEATURE_SOURCE_EMBEDDED_PATCHES:?})"
            )));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_dimensions_with(
    data: &SfmrData,
    normals_xyz: Option<&ndarray::Array2<f32>>,
    observed_depth_histogram_counts: &ndarray::Array2<u32>,
    depth_statistics: &DepthStatistics,
    image_count: usize,
    point_count: usize,
    observation_count: usize,
    num_buckets: usize,
) -> Result<(), SfmrError> {
    macro_rules! check {
        ($cond:expr, $msg:expr) => {
            if !($cond) {
                return Err(SfmrError::ShapeMismatch($msg.into()));
            }
        };
    }

    check!(
        data.cameras.len() == data.metadata.camera_count as usize,
        format!(
            "cameras count {} != camera_count {}",
            data.cameras.len(),
            data.metadata.camera_count
        )
    );
    check!(
        data.image_names.len() == image_count,
        format!(
            "image_names count {} != image_count {image_count}",
            data.image_names.len()
        )
    );
    check!(
        data.camera_indexes.len() == image_count,
        format!(
            "camera_indexes len {} != image_count {image_count}",
            data.camera_indexes.len()
        )
    );
    validate_camera_indexes(
        &row_major_elements(&data.camera_indexes),
        data.cameras.len(),
    )
    .map_err(SfmrError::InvalidFormat)?;
    check!(
        data.quaternions_wxyz.shape() == [image_count, 4],
        format!(
            "quaternions_wxyz shape {:?} != [{image_count}, 4]",
            data.quaternions_wxyz.shape()
        )
    );
    check!(
        data.translations_xyz.shape() == [image_count, 3],
        format!(
            "translations_xyz shape {:?} != [{image_count}, 3]",
            data.translations_xyz.shape()
        )
    );
    if let Some(v) = &data.feature_tool_hashes {
        check!(
            v.len() == image_count,
            format!(
                "feature_tool_hashes len {} != image_count {image_count}",
                v.len()
            )
        );
    }
    if let Some(v) = &data.sift_content_hashes {
        check!(
            v.len() == image_count,
            format!(
                "sift_content_hashes len {} != image_count {image_count}",
                v.len()
            )
        );
    }
    if let Some(v) = &data.image_file_hashes {
        check!(
            v.len() == image_count,
            format!(
                "image_file_hashes len {} != image_count {image_count}",
                v.len()
            )
        );
    }
    if let Some(thumbnails) = &data.thumbnails_y_x_rgb {
        check!(
            thumbnails.shape() == [image_count, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3],
            format!(
                "thumbnails_y_x_rgb shape {:?} != [{image_count}, {THUMBNAIL_SIZE}, {THUMBNAIL_SIZE}, 3]",
                thumbnails.shape()
            )
        );
    }
    check!(
        data.positions_xyzw.shape() == [point_count, 4],
        format!(
            "positions_xyzw shape {:?} != [{point_count}, 4]",
            data.positions_xyzw.shape()
        )
    );
    check!(
        data.colors_rgb.shape() == [point_count, 3],
        format!(
            "colors_rgb shape {:?} != [{point_count}, 3]",
            data.colors_rgb.shape()
        )
    );
    check!(
        data.reprojection_errors.len() == point_count,
        format!(
            "reprojection_errors len {} != point_count {point_count}",
            data.reprojection_errors.len()
        )
    );
    if let Some(normals_xyz) = normals_xyz {
        check!(
            normals_xyz.shape() == [point_count, 3],
            format!(
                "normals_xyz shape {:?} != [{point_count}, 3]",
                normals_xyz.shape()
            )
        );
    }
    if let Some(normal_confidence) = &data.normal_confidence {
        check!(
            normal_confidence.len() == point_count,
            format!(
                "normal_confidence len {} != point_count {point_count}",
                normal_confidence.len()
            )
        );
    }
    check!(
        data.image_indexes.len() == observation_count,
        format!(
            "image_indexes len {} != observation_count {observation_count}",
            data.image_indexes.len()
        )
    );
    if let Some(fi) = &data.feature_indexes {
        check!(
            fi.len() == observation_count,
            format!(
                "feature_indexes len {} != observation_count {observation_count}",
                fi.len()
            )
        );
    }
    if let Some(kp) = &data.keypoints_xy {
        check!(
            kp.shape() == [observation_count, 2],
            format!(
                "keypoints_xy shape {:?} != [{observation_count}, 2]",
                kp.shape()
            )
        );
    }
    if let Some(observation_confidence) = &data.observation_confidence {
        check!(
            observation_confidence.len() == observation_count,
            format!(
                "observation_confidence len {} != observation_count {observation_count}",
                observation_confidence.len()
            )
        );
    }
    if let Some(readings) = &data.observation_readings {
        readings
            .validate(observation_count)
            .map_err(SfmrError::ShapeMismatch)?;
    }
    check!(
        data.point_indexes.len() == observation_count,
        format!(
            "point_indexes len {} != observation_count {observation_count}",
            data.point_indexes.len()
        )
    );
    check!(
        data.observation_counts.len() == point_count,
        format!(
            "observation_counts len {} != point_count {point_count}",
            data.observation_counts.len()
        )
    );
    // The reference observations are present exactly with the patch frame.
    let has_patch_frame = data.patch_u_halfvec_xyz.is_some();
    check!(
        data.reference_observations.is_some() == has_patch_frame,
        if has_patch_frame {
            "reference_observations is required with the patch frame".to_string()
        } else {
            "reference_observations requires the patch frame".to_string()
        }
    );
    if let Some(reference_observations) = &data.reference_observations {
        if let Err(e) = validate_reference_observations(
            &row_major_elements(reference_observations),
            &row_major_elements(&data.observation_counts),
        ) {
            check!(false, e);
        }
    }
    check!(
        observed_depth_histogram_counts.shape() == [image_count, num_buckets],
        format!(
            "observed_depth_histogram_counts shape {:?} != [{image_count}, {num_buckets}]",
            observed_depth_histogram_counts.shape()
        )
    );
    check!(
        depth_statistics.images.len() == image_count,
        format!(
            "depth_statistics.images len {} != image_count {image_count}",
            depth_statistics.images.len()
        )
    );

    // Validate observation_counts sum
    if point_count > 0 {
        let obs_sum: u64 = data.observation_counts.iter().map(|&c| c as u64).sum();
        if obs_sum != observation_count as u64 {
            return Err(SfmrError::ShapeMismatch(format!(
                "sum of observation_counts ({obs_sum}) != observation_count ({observation_count})"
            )));
        }
        if data.observation_counts.iter().any(|&c| c < 1) {
            return Err(SfmrError::ShapeMismatch(
                "observation_counts contains values < 1".into(),
            ));
        }
    }
    validate_track_points(
        row_major_elements(&data.point_indexes).iter().copied(),
        &row_major_elements(&data.observation_counts),
    )
    .map_err(SfmrError::InvalidFormat)?;

    // Validate rig/frame data if present
    if let Some(rf) = &data.rig_frame_data {
        let sensor_count = rf.rigs_metadata.sensor_count as usize;
        let frame_count = rf.frames_metadata.frame_count as usize;

        check!(
            rf.rigs_metadata.rigs.len() == rf.rigs_metadata.rig_count as usize,
            format!(
                "rigs array length {} != rig_count {}",
                rf.rigs_metadata.rigs.len(),
                rf.rigs_metadata.rig_count
            )
        );
        for rig in &rf.rigs_metadata.rigs {
            check!(
                rig.sensor_names.len() == rig.sensor_count as usize,
                format!(
                    "rig '{}': sensor_names length {} != sensor_count {}",
                    rig.name,
                    rig.sensor_names.len(),
                    rig.sensor_count
                )
            );
            check!(
                rig.sensor_names.contains(&rig.ref_sensor_name),
                format!(
                    "rig '{}': ref_sensor_name '{}' not found in sensor_names {:?}",
                    rig.name, rig.ref_sensor_name, rig.sensor_names
                )
            );
        }
        check!(
            rf.sensor_camera_indexes.len() == sensor_count,
            format!(
                "sensor_camera_indexes len {} != sensor_count {sensor_count}",
                rf.sensor_camera_indexes.len()
            )
        );
        check!(
            rf.sensor_quaternions_wxyz.shape() == [sensor_count, 4],
            format!(
                "sensor_quaternions_wxyz shape {:?} != [{sensor_count}, 4]",
                rf.sensor_quaternions_wxyz.shape()
            )
        );
        check!(
            rf.sensor_translations_xyz.shape() == [sensor_count, 3],
            format!(
                "sensor_translations_xyz shape {:?} != [{sensor_count}, 3]",
                rf.sensor_translations_xyz.shape()
            )
        );
        rf.rigs_metadata
            .validate_sensor_quaternions(rf.sensor_quaternions_wxyz.view())
            .map_err(SfmrError::InvalidFormat)?;
        rf.rigs_metadata
            .validate_sensor_translations(rf.sensor_translations_xyz.view())
            .map_err(SfmrError::InvalidFormat)?;
        check!(
            rf.rig_indexes.len() == frame_count,
            format!(
                "rig_indexes len {} != frame_count {frame_count}",
                rf.rig_indexes.len()
            )
        );
        check!(
            rf.image_sensor_indexes.len() == image_count,
            format!(
                "image_sensor_indexes len {} != image_count {image_count}",
                rf.image_sensor_indexes.len()
            )
        );
        check!(
            rf.image_frame_indexes.len() == image_count,
            format!(
                "image_frame_indexes len {} != image_count {image_count}",
                rf.image_frame_indexes.len()
            )
        );
    }

    Ok(())
}
