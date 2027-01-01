// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `.sfmr` file reading.

use std::fs::File;
use std::path::{Path, PathBuf};

use ndarray::{Array1, Array2, Array3, Array4};
use zip::ZipArchive;

use sfmtool_archive_io::{
    check_read_version, read_binary_array, read_json_entry, read_uint128_array,
    unsupported_version_message, with_archive, VersionRefusal,
};

use crate::annotations::distance::{
    read_distance_unit_legend, resolve_distance_units, validate_distances_of_file,
    DistanceAnnotationsData,
};
use crate::annotations::{validate_edge_annotations, AnnotationsData, EdgeAnnotationsData};
use crate::entries::{self, DistanceNames, ReadingColumn};
use crate::float16::{scores_from_deficits, widen_float16};
use crate::image_readings::image_readings_presence_error;
use crate::observation_readings::{
    observation_reading_options, observation_readings_flagged, ReadingColumnsBuilder,
};
use crate::types::*;
use crate::{
    validate_colour_model, validate_image_readings, validate_view_direction_terms,
    ColourModelColumns, ImageReadingColumns, ObservationReadingColumns, PatchSurfaceColumns,
    ViewDirectionTermColumns, ViewDirectionTermContext,
};

/// Refuse a `metadata.version` this build does not read: one below
/// [`SFMR_OLDEST_READ_VERSION`] that a release wrote, with
/// [`SfmrError::VersionNoLongerRead`], which names `path` and the last
/// release that reads it; and one of 0, which no writer has ever produced, or
/// newer than [`SFMR_FORMAT_VERSION`], whose layout is unknown so reading it
/// with current-version assumptions would misparse silently.
fn check_version(version: u64, path: &Path) -> Result<(), SfmrError> {
    check_read_version::<SFMR_OLDEST_READ_VERSION, SFMR_FORMAT_VERSION>(version).map_err(
        |refusal| match refusal {
            VersionRefusal::NoLongerRead { version } => SfmrError::VersionNoLongerRead {
                path: path.to_path_buf(),
                version,
            },
            VersionRefusal::Unsupported => SfmrError::InvalidFormat(unsupported_version_message(
                ".sfmr",
                version,
                SFMR_OLDEST_READ_VERSION,
                SFMR_FORMAT_VERSION,
            )),
        },
    )
}

/// The keys a file's `metadata.json` holds that [`SfmrMetadata`] fills in
/// when a value built in memory leaves them out.
const REQUIRED_DEFAULTED_KEYS: [&str; 2] = ["feature_source", "infinity_point_count"];

/// Parse `metadata.json` from its JSON value, checking its version with
/// [`check_version`] first, so that a file of a version this build does not
/// read is refused for its version rather than for a key that version lacks,
/// and then that it holds every key a file requires. The number of distances
/// is read from the key the file's version gives it ([`DistanceNames`]).
pub(crate) fn parse_metadata(
    mut value: serde_json::Value,
    path: &Path,
) -> Result<SfmrMetadata, SfmrError> {
    let version = value.get("version").and_then(serde_json::Value::as_u64);
    if let Some(version) = version {
        check_version(version, path)?;
    }
    if let Some(key) = REQUIRED_DEFAULTED_KEYS
        .iter()
        .find(|key| value.get(**key).is_none())
    {
        return Err(SfmrError::InvalidFormat(format!(
            "metadata.json.zst has no {key}"
        )));
    }
    if let Some(version) = version {
        settle_distance_count_key(&mut value, version as u32).map_err(SfmrError::InvalidFormat)?;
    }
    let metadata: SfmrMetadata = serde_json::from_value(value)?;
    if metadata.annotation_distance_count == Some(0) {
        return Err(SfmrError::InvalidFormat(format!(
            "metadata.json.zst {} must be >= 1 when present",
            DistanceNames::of_version(metadata.version).count_key
        )));
    }
    if metadata.version < ANNOTATIONS_FORMAT_VERSION && metadata.annotation_edge_count.is_some() {
        return Err(SfmrError::InvalidFormat(format!(
            "version {} .sfmr file must not carry annotation_edge_count (introduced in version \
             {ANNOTATIONS_FORMAT_VERSION})",
            metadata.version
        )));
    }
    if metadata.annotation_edge_count == Some(0) {
        return Err(SfmrError::InvalidFormat(
            "metadata.json.zst annotation_edge_count must be >= 1 when present".into(),
        ));
    }
    Ok(metadata)
}

/// Refuse a top-level `metadata.json` of `version` that counts its distances
/// under a key the version does not define, and rename the key an older
/// version defines to the current one, so that what follows reads one key.
fn settle_distance_count_key(value: &mut serde_json::Value, version: u32) -> Result<(), String> {
    let current = DistanceNames::CURRENT.count_key;
    let former = DistanceNames::IN_MEASUREMENTS.count_key;
    let states = |key: &str| value.get(key).is_some_and(|v| !v.is_null());
    let refuse = |key: &str, why: String| {
        Err(format!(
            "version {version} .sfmr file must not carry {key} ({why})"
        ))
    };
    if version >= ANNOTATION_DISTANCE_FORMAT_VERSION {
        if states(former) {
            return refuse(
                former,
                format!("version {ANNOTATION_DISTANCE_FORMAT_VERSION} names it {current}"),
            );
        }
        return Ok(());
    }
    if states(current) {
        return refuse(
            current,
            format!("introduced in version {ANNOTATION_DISTANCE_FORMAT_VERSION}"),
        );
    }
    if states(former) {
        if version < MEASUREMENTS_FORMAT_VERSION {
            return refuse(
                former,
                format!("introduced in version {MEASUREMENTS_FORMAT_VERSION}"),
            );
        }
        if let Some(count) = value.as_object_mut().and_then(|map| map.remove(former)) {
            value[current] = count;
        }
    }
    Ok(())
}

/// Read the top-level metadata of the archive at `path`: `metadata.json`
/// ([`parse_metadata`]), with the write timestamp put back from
/// `written.json`, which a file keeps outside the content digest.
fn read_metadata<R: std::io::Read + std::io::Seek>(
    archive: &mut zip::ZipArchive<R>,
    path: &Path,
) -> Result<SfmrMetadata, SfmrError> {
    let value: serde_json::Value = read_json_entry(archive, entries::metadata())?;
    let mut metadata = parse_metadata(value, path)?;
    refuse_entries_of_another_version(archive, metadata.version)?;
    let record: WriteRecord = read_json_entry(archive, entries::written())?;
    metadata.timestamp = record.timestamp;
    Ok(metadata)
}

/// Refuse an archive of `version` that holds an entry no writer of that
/// version wrote: an entry of the annotations where that version keeps none
/// ([`annotation_entry_errors`]), a `colour_model/` entry before
/// [`COLOUR_MODEL_FORMAT_VERSION`], a patch surface entry before
/// [`PATCH_SURFACE_FORMAT_VERSION`], or the patch parents before
/// [`PATCH_PARENTS_FORMAT_VERSION`]. Only entry names are read, so every
/// reader asks this, the cheap ones included.
fn refuse_entries_of_another_version<R: std::io::Read + std::io::Seek>(
    archive: &zip::ZipArchive<R>,
    version: u32,
) -> Result<(), SfmrError> {
    if let Some(e) = annotation_entry_errors(archive, version)?
        .into_iter()
        .next()
    {
        return Err(SfmrError::InvalidFormat(e));
    }
    if version < COLOUR_MODEL_FORMAT_VERSION
        && has_entry_under(archive, entries::colour_model_section_prefix())?
    {
        return Err(SfmrError::InvalidFormat(format!(
            "version {version} .sfmr file must not carry colour_model/ entries (introduced in \
             version {COLOUR_MODEL_FORMAT_VERSION})"
        )));
    }
    if version < COLOUR_RESPONSE_FORMAT_VERSION
        && has_entry_under(archive, entries::colour_model_camera_response_prefix())?
    {
        return Err(SfmrError::InvalidFormat(format!(
            "version {version} .sfmr file must not carry colour_model/camera_response_ entries \
             (introduced in version {COLOUR_RESPONSE_FORMAT_VERSION})"
        )));
    }
    if version < VIEW_DIRECTION_TERM_FORMAT_VERSION
        && has_entry_under(archive, entries::colour_model_point_view_direction_prefix())?
    {
        return Err(SfmrError::InvalidFormat(format!(
            "version {version} .sfmr file must not carry colour_model/point_view_direction_ \
             entries (introduced in version {VIEW_DIRECTION_TERM_FORMAT_VERSION})"
        )));
    }
    let names: Vec<String> = archive
        .file_names()
        .map(|n| n.map(|n| n.into_owned()))
        .collect::<Result<_, _>>()?;
    if let Some(e) = crate::patch_parents::parents_before_their_version(
        version,
        names.iter().map(String::as_str),
    ) {
        return Err(SfmrError::InvalidFormat(e));
    }
    if version < PATCH_SURFACE_FORMAT_VERSION {
        let keys = crate::patch_surface::PatchSurfaceKeys {
            flagged: false,
            resolution: None,
        };
        if let Some(e) = crate::patch_surface::patch_surface_entries_error(
            keys,
            version,
            0,
            0,
            names.iter().map(String::as_str),
        ) {
            return Err(SfmrError::InvalidFormat(e));
        }
    }
    Ok(())
}

/// Which of the two entry-name checks of `crate::tied_entries` to run.
#[derive(Clone, Copy)]
enum EntryNameCheck {
    /// An entry of a stem the format defines under a name other than the one
    /// the metadata gives, run before any data entry is read.
    Misnamed,
    /// An entry that the flag, `feature_source` or section its presence is
    /// tied to says the file does not hold, run after the sections.
    Stray,
}

/// Refuse an archive holding an entry that `check` finds: an entry no
/// section digest covers (see `crate::tied_entries`).
fn refuse_entries<R: std::io::Read + std::io::Seek>(
    check: EntryNameCheck,
    archive: &mut zip::ZipArchive<R>,
    metadata: &SfmrMetadata,
    cameras: &[SfmrCamera],
    images_meta: &serde_json::Value,
    points3d_meta: &serde_json::Value,
    tracks_meta: &serde_json::Value,
) -> Result<(), SfmrError> {
    let names: Vec<String> = archive
        .file_names()
        .map(|n| n.map(|n| n.into_owned()))
        .collect::<Result<_, _>>()?;
    let context = crate::tied_entries::TiedEntryContext {
        metadata,
        listed_adjustments: crate::tied_entries::listed_adjustments(cameras),
        has_rigs_metadata: archive.index_for_name(entries::rigs_metadata()).is_some(),
        images_meta,
        points3d_meta,
        tracks_meta,
        section_counts: crate::tied_entries::SectionNameCounts::read(archive, metadata.version),
    };
    let names = names.iter().map(String::as_str);
    let errors = match check {
        EntryNameCheck::Misnamed => context.misnamed_entry_errors(names),
        EntryNameCheck::Stray => context.stray_entry_errors(names),
    };
    match errors.into_iter().next() {
        Some(e) => Err(SfmrError::InvalidFormat(e)),
        None => Ok(()),
    }
}

/// Read only the top-level metadata from a `.sfmr` file (fast, no binary data).
///
/// A file of a version this build does not read is refused, as [`read_sfmr`]
/// refuses it.
pub fn read_sfmr_metadata(path: &Path) -> Result<SfmrMetadata, SfmrError> {
    with_archive(path, |archive| read_metadata(archive, path))
}

/// Read the top-level metadata and the image names of a `.sfmr` file, and no
/// binary section.
///
/// For a caller that needs only which images a file records, and in which
/// workspace, without decompressing its points and tracks: two JSON entries
/// rather than the whole archive. The version is checked, and the names
/// against the metadata's `image_count`, the image name rule and each other,
/// as [`read_sfmr`] checks them.
pub fn read_sfmr_image_names(path: &Path) -> Result<(SfmrMetadata, Vec<String>), SfmrError> {
    with_archive(path, |archive| read_image_names(archive, path))
}

/// [`read_sfmr_image_names`] over the open archive of the file at `path`.
fn read_image_names(
    archive: &mut ZipArchive<File>,
    path: &Path,
) -> Result<(SfmrMetadata, Vec<String>), SfmrError> {
    let metadata = read_metadata(archive, path)?;
    let names: Vec<String> = read_json_entry(archive, entries::images_names())?;
    if names.len() != metadata.image_count as usize {
        return Err(SfmrError::ShapeMismatch(format!(
            "image names count {} != image_count {}",
            names.len(),
            metadata.image_count
        )));
    }
    sfmtool_archive_io::validate_image_names(&names).map_err(SfmrError::InvalidFormat)?;
    sfmtool_archive_io::validate_unique_image_names(&names).map_err(SfmrError::InvalidFormat)?;
    Ok((metadata, names))
}

/// Read only the content-integrity hashes from a `.sfmr` file.
///
/// Decompresses just `content_hash.json.zst`, so it is cheap enough to scan a
/// directory of `.sfmr` files (e.g. to resolve a `pt3d_<hash>_<index>` Point ID
/// by its `content_xxh128` prefix) without loading any reconstruction data,
/// and `metadata.json.zst` for the version, so that a file of a version this
/// build does not read is refused, as [`read_sfmr`] refuses it.
pub fn read_sfmr_content_hash(path: &Path) -> Result<ContentHash, SfmrError> {
    with_archive(path, |archive| read_content_hash(archive, path))
}

/// [`read_sfmr_content_hash`] over the open archive of the file at `path`.
fn read_content_hash(
    archive: &mut ZipArchive<File>,
    path: &Path,
) -> Result<ContentHash, SfmrError> {
    let value: serde_json::Value = read_json_entry(archive, entries::metadata())?;
    let metadata = parse_metadata(value, path)?;
    refuse_entries_of_another_version(archive, metadata.version)?;
    let stored: StoredContentHash = read_json_entry(archive, entries::content_hash())?;
    if let Some(e) = annotation_hash_key_errors(metadata.version, &stored)
        .into_iter()
        .next()
    {
        return Err(SfmrError::InvalidFormat(e));
    }
    for section in AnnotationSection::of_file(
        metadata.version,
        metadata.annotation_distance_count.is_some(),
        metadata.annotation_edge_count.is_some(),
        &stored,
    ) {
        if section.present != section.stored_hash.is_some() {
            return Err(SfmrError::InvalidFormat(format!(
                "content_hash.json.zst carries {} exactly when metadata.json.zst carries {} \
                 count ({}), and this file has one without the other",
                section.hash_key, section.a_kind, section.count_keys
            )));
        }
    }
    let content_hash = stored.hash;
    check_colour_model_hash_key(&metadata, &content_hash)?;
    Ok(content_hash)
}

/// Refuse a `content_hash.json` whose `colour_model_xxh128` does not go with
/// the file's version: required from [`COLOUR_MODEL_FORMAT_VERSION`] on,
/// where every file holds the section, and not allowed before it.
fn check_colour_model_hash_key(
    metadata: &SfmrMetadata,
    content_hash: &ContentHash,
) -> Result<(), SfmrError> {
    let has_key = content_hash.colour_model_xxh128.is_some();
    if metadata.version < COLOUR_MODEL_FORMAT_VERSION && has_key {
        return Err(SfmrError::InvalidFormat(format!(
            "version {} .sfmr file must not carry colour_model_xxh128 (introduced in version \
             {COLOUR_MODEL_FORMAT_VERSION})",
            metadata.version
        )));
    }
    if metadata.version >= COLOUR_MODEL_FORMAT_VERSION && !has_key {
        return Err(SfmrError::InvalidFormat(
            "content_hash.json.zst has no colour_model_xxh128, which every file of version \
             19 or later carries"
                .into(),
        ));
    }
    Ok(())
}

/// Why a file of format version `version` that has no entry `missing` of the
/// section is refused, `since` the version whose files carry it.
///
/// A view-direction entry is also missing from a version 21 file that a
/// development build wrote before the version held the entry, so its refusal
/// says what to do about such a file.
pub(crate) fn missing_colour_model_entry(missing: &str, since: u32) -> String {
    let remedy = if missing.starts_with(entries::colour_model_point_view_direction_prefix()) {
        ". A development build wrote this file before version 21 held that entry, and no \
         reader converts it: write the reconstruction again from the file it was made from, and \
         calibrate its colour again"
    } else {
        ""
    };
    format!(
        "the file has no {missing}, which every file of version {since} or later carries{remedy}"
    )
}

/// Read the `colour_model/` section of a file of version
/// [`COLOUR_MODEL_FORMAT_VERSION`] or later, checked by
/// [`validate_colour_model`]. A file of an older version holds no section,
/// which [`refuse_entries_of_another_version`] has checked, and reads as the
/// identity model with no image calibrated. A file older than
/// [`COLOUR_RESPONSE_FORMAT_VERSION`] holds the section without the three
/// response entries, which the same check has refused, and reads with the
/// identity response on every camera. A file older than
/// [`VIEW_DIRECTION_TERM_FORMAT_VERSION`] holds no view-direction term, which
/// the same check has refused, and reads with no point fitted; the terms of a
/// later one are checked against `points` by
/// [`validate_view_direction_terms`].
fn read_colour_model_section(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
    content_hash: &ContentHash,
    points: &ViewDirectionTermContext<'_>,
) -> Result<(ColourModelColumns, ViewDirectionTermColumns), SfmrError> {
    check_colour_model_hash_key(metadata, content_hash)?;
    let n = metadata.image_count as usize;
    let c = metadata.camera_count as usize;
    let p = metadata.point_count as usize;
    if metadata.version < COLOUR_MODEL_FORMAT_VERSION {
        return Ok((
            ColourModelColumns::identity(n, c),
            ViewDirectionTermColumns::not_fitted(p),
        ));
    }
    // Every entry is named here when missing, in the order the verifier
    // checks them, rather than left to the ZIP reader's message, which does
    // not say which entry is missing.
    let with_response = metadata.version >= COLOUR_RESPONSE_FORMAT_VERSION;
    let response_entries = if with_response {
        entries::colour_model_camera_response_entries(c).to_vec()
    } else {
        Vec::new()
    };
    let with_terms = metadata.version >= VIEW_DIRECTION_TERM_FORMAT_VERSION;
    let term_entries = if with_terms {
        entries::colour_model_point_view_direction_entries(p).to_vec()
    } else {
        Vec::new()
    };
    for (names, since) in [
        (response_entries, COLOUR_RESPONSE_FORMAT_VERSION),
        (
            entries::colour_model_entries(n, c).to_vec(),
            COLOUR_MODEL_FORMAT_VERSION,
        ),
        (term_entries, VIEW_DIRECTION_TERM_FORMAT_VERSION),
    ] {
        if let Some(missing) = names
            .into_iter()
            .find(|name| archive.index_for_name(name).is_none())
        {
            return Err(SfmrError::InvalidFormat(missing_colour_model_entry(
                &missing, since,
            )));
        }
    }
    let meta: serde_json::Value = read_json_entry(archive, entries::colour_model_metadata())?;
    let parsed = crate::colour_model::parse_colour_model_metadata(&meta, n, c, metadata.version)
        .map_err(SfmrError::InvalidFormat)?;
    let reshape = |name: &str, e: ndarray::ShapeError| {
        SfmrError::ShapeMismatch(format!("colour_model/{name} reshape: {e}"))
    };
    let exposure: Vec<f32> =
        read_binary_array(archive, &entries::colour_model_image_exposure_offsets(n), n)?;
    let channels: Vec<f32> = read_binary_array(
        archive,
        &entries::colour_model_image_channel_offsets_rgb(n),
        n * 3,
    )?;
    let status_raw: Vec<u8> =
        read_binary_array(archive, &entries::colour_model_image_status(n), n)?;
    let status = crate::colour_model::resolve_status("image_status", &status_raw, &parsed.legend)
        .map_err(SfmrError::InvalidFormat)?;
    let exposure_errors: Vec<f32> = read_binary_array(
        archive,
        &entries::colour_model_image_exposure_offset_standard_errors(n),
        n,
    )?;
    let channel_errors: Vec<f32> = read_binary_array(
        archive,
        &entries::colour_model_image_channel_offset_standard_errors(n),
        n,
    )?;
    let vignetting: Vec<f32> = read_binary_array(
        archive,
        &entries::colour_model_camera_vignetting_rgb_r2_r4_r6(c),
        c * 9,
    )?;
    let radii: Vec<f32> = read_binary_array(
        archive,
        &entries::colour_model_camera_vignetting_covered_radii(c),
        c,
    )?;
    let columns = ColourModelColumns {
        image_exposure_offsets: Array1::from_vec(exposure),
        image_channel_offsets_rgb: Array2::from_shape_vec((n, 3), channels)
            .map_err(|e| reshape("image_channel_offsets_rgb", e))?,
        image_status: Array1::from_vec(status),
        image_exposure_offset_standard_errors: Array1::from_vec(exposure_errors),
        image_channel_offset_standard_errors: Array1::from_vec(channel_errors),
        camera_vignetting_rgb_r2_r4_r6: Array3::from_shape_vec((c, 3, 3), vignetting)
            .map_err(|e| reshape("camera_vignetting_rgb_r2_r4_r6", e))?,
        camera_vignetting_covered_radii: Array1::from_vec(radii),
        camera_response_q2: Array1::zeros(0),
        camera_response_covered_levels: Array1::zeros(0),
        camera_response_status: Array1::zeros(0),
        calibration: parsed.calibration,
    };
    let columns = if !with_response {
        columns.with_identity_response()
    } else {
        let response_status_raw: Vec<u8> =
            read_binary_array(archive, &entries::colour_model_camera_response_status(c), c)?;
        ColourModelColumns {
            camera_response_q2: Array1::from_vec(read_binary_array(
                archive,
                &entries::colour_model_camera_response_q2(c),
                c,
            )?),
            camera_response_covered_levels: Array1::from_vec(read_binary_array(
                archive,
                &entries::colour_model_camera_response_covered_levels(c),
                c,
            )?),
            camera_response_status: Array1::from_vec(
                crate::colour_model::resolve_status(
                    "camera_response_status",
                    &response_status_raw,
                    &parsed.response_legend,
                )
                .map_err(SfmrError::InvalidFormat)?,
            ),
            ..columns
        }
    };
    validate_colour_model(&columns, n, c).map_err(SfmrError::InvalidFormat)?;
    if !with_terms {
        return Ok((columns, ViewDirectionTermColumns::not_fitted(p)));
    }
    let coefficients: Vec<u16> = read_binary_array(
        archive,
        &entries::colour_model_point_view_direction_coefficients(p),
        p * 3,
    )?;
    let codes: Vec<u8> = read_binary_array(
        archive,
        &entries::colour_model_point_view_direction_status(p),
        p,
    )?;
    let terms = ViewDirectionTermColumns {
        coefficients: Array2::from_shape_vec((p, 3), widen_float16(&coefficients))
            .map_err(|e| reshape("point_view_direction_coefficients", e))?,
        status: Array1::from_vec(
            crate::colour_model::resolve_status(
                "point_view_direction_status",
                &codes,
                &parsed.view_direction_legend,
            )
            .map_err(SfmrError::InvalidFormat)?,
        ),
    };
    let figures = (columns.calibration.as_ref()).and_then(|c| c.view_direction_term.as_ref());
    validate_view_direction_terms(&terms, points, figures).map_err(SfmrError::InvalidFormat)?;
    Ok((columns, terms))
}

/// Read a complete `.sfmr` file into columnar data.
///
/// Every rule of the format is checked. The per-image intrinsic adjustments
/// (the focal scales, the principal-point offsets, the radial B-spline
/// corrections and the rolling-shutter rates) and the cameras'
/// `rolling_shutter_scanlines` settings are read as stored.
pub fn read_sfmr(path: &Path) -> Result<SfmrData, SfmrError> {
    with_archive(path, |archive| read_all(archive, path))
}

/// [`read_sfmr`] over the open archive of the file at `path`.
fn read_all(archive: &mut ZipArchive<File>, path: &Path) -> Result<SfmrData, SfmrError> {
    let (mut metadata, content_hash) = read_top_level(archive, path)?;
    let image_count = metadata.image_count as usize;
    let point_count = metadata.point_count as usize;
    let cameras = read_cameras(archive, &metadata)?;
    let (images_meta, points3d_meta, tracks_meta) = read_section_metadata(archive, &metadata)?;
    // From the names, before any data entry is read, so that the only entry of
    // a stem under another name is refused by name rather than as the expected
    // entry missing.
    refuse_entries(
        EntryNameCheck::Misnamed,
        archive,
        &metadata,
        &cameras,
        &images_meta,
        &points3d_meta,
        &tracks_meta,
    )?;
    let images = read_images_section(archive, &metadata, &images_meta, &cameras)?;
    let points = read_points_section(archive, &metadata, &points3d_meta)?;
    let tracks = read_tracks_section(
        archive,
        &metadata,
        &tracks_meta,
        &images.camera_indexes,
        &cameras,
        points.patch_u_halfvec_xyz.is_some(),
        points
            .patch_height_codes_y_x
            .as_ref()
            .map(|(h, _)| h.shape()[1]),
    )?;
    refuse_entries(
        EntryNameCheck::Stray,
        archive,
        &metadata,
        &cameras,
        &images_meta,
        &points3d_meta,
        &tracks_meta,
    )?;
    let patch_surface = match (
        points.patch_height_codes_y_x,
        tracks.patch_visibility_y_x_bits,
    ) {
        (Some((height_codes_y_x, status)), Some(visibility_y_x_bits)) => {
            let surface = PatchSurfaceColumns {
                resolution: height_codes_y_x.shape()[1],
                height_codes_y_x,
                visibility_y_x_bits,
                status,
            };
            let w = points.positions_xyzw.column(3).to_vec();
            let frame = match (&points.patch_u_halfvec_xyz, &points.patch_v_halfvec_xyz) {
                (Some(u), Some(v)) => Some((
                    u.as_slice().expect("read in standard layout"),
                    v.as_slice().expect("read in standard layout"),
                )),
                _ => None,
            };
            crate::patch_surface::validate_patch_surface(
                &surface,
                &crate::patch_surface::PatchSurfaceContext {
                    w: &w,
                    frame,
                    point_indexes: tracks.point_indexes.as_slice().expect("read as a vector"),
                    bitmap_resolution: points.patch_bitmaps_y_x_rgba.as_ref().map(|b| b.shape()[1]),
                },
            )
            .map_err(SfmrError::InvalidFormat)?;
            Some(surface)
        }
        _ => None,
    };
    let rig_frame_data = read_rig_frames(archive, image_count)?;
    let annotations = read_annotations_section(
        archive,
        &metadata,
        &content_hash,
        &images.camera_indexes,
        &cameras,
    )?;

    let w = points.positions_xyzw.column(3).to_vec();
    let slice = |a: &Option<Array2<f32>>| {
        a.as_ref()
            .map(|a| a.as_slice().expect("read in standard layout").to_vec())
    };
    let (u, v) = (
        slice(&points.patch_u_halfvec_xyz),
        slice(&points.patch_v_halfvec_xyz),
    );
    let (colour_model, view_direction_terms) = read_colour_model_section(
        archive,
        &metadata,
        &content_hash.hash,
        &ViewDirectionTermContext {
            w: &w,
            frame: u.as_deref().zip(v.as_deref()),
        },
    )?;

    // `infinity_point_count` is recomputed from the `w` column, so the value
    // describes the points it was read with.
    metadata.infinity_point_count = (0..point_count)
        .filter(|&i| points.positions_xyzw[[i, 3]] == 0.0)
        .count() as u32;
    let workspace_dir = resolve_workspace_dir(path, &metadata).ok();

    Ok(SfmrData {
        workspace_dir,
        metadata,
        content_hash: content_hash.hash,
        cameras,
        rig_frame_data,
        image_names: images.image_names,
        camera_indexes: images.camera_indexes,
        quaternions_wxyz: images.quaternions_wxyz,
        translations_xyz: images.translations_xyz,
        feature_tool_hashes: images.feature_tool_hashes,
        sift_content_hashes: images.sift_content_hashes,
        image_file_hashes: images.image_file_hashes,
        thumbnails_y_x_rgb: images.thumbnails_y_x_rgb,
        focal_adjustments: images.focal_adjustments,
        principal_point_adjustments_xy: images.principal_point_adjustments_xy,
        radial_bspline_adjustments: images.radial_bspline_adjustments,
        rolling_shutter_rates_xyz: images.rolling_shutter_rates_xyz,
        image_readings: Some(images.image_readings),
        depth_statistics: images.depth_statistics,
        observed_depth_histogram_counts: images.observed_depth_histogram_counts,
        positions_xyzw: points.positions_xyzw,
        colors_rgb: points.colors_rgb,
        reprojection_errors: points.reprojection_errors,
        normals_xyz: points.normals_xyz,
        normal_confidence: points.normal_confidence,
        point_constraints: points.point_constraints,
        constraint_distances: points.constraint_distances,
        constraint_reference_images: points.constraint_reference_images,
        patch_u_halfvec_xyz: points.patch_u_halfvec_xyz,
        patch_v_halfvec_xyz: points.patch_v_halfvec_xyz,
        patch_parent_point_indexes: points.patch_parent_point_indexes,
        patch_bitmaps_y_x_rgba: points.patch_bitmaps_y_x_rgba,
        patch_surface,
        image_indexes: tracks.image_indexes,
        feature_indexes: tracks.feature_indexes,
        keypoints_xy: tracks.keypoints_xy,
        observation_confidence: tracks.observation_confidence,
        observation_readings: tracks.observation_readings,
        point_indexes: tracks.point_indexes,
        observation_counts: tracks.observation_counts,
        reference_observations: tracks.reference_observations,
        annotations,
        colour_model: Some(colour_model),
        view_direction_terms: Some(view_direction_terms),
    })
}

// This call precedes all section reads, including their count checks.
fn read_top_level(
    archive: &mut zip::ZipArchive<std::fs::File>,
    path: &Path,
) -> Result<(SfmrMetadata, StoredContentHash), SfmrError> {
    // The version is checked first, before any entry whose layout depends on it.
    let metadata = read_metadata(archive, path)?;
    let content_hash: StoredContentHash = read_json_entry(archive, entries::content_hash())?;
    validate_world_space_unit(metadata.world_space_unit.as_deref())
        .map_err(SfmrError::InvalidFormat)?;

    Ok((metadata, content_hash))
}

/// Read `cameras/metadata.json`, with the camera models that a file older than
/// [`COLMAP_CAMERA_MODELS_FORMAT_VERSION`] stores another way converted to
/// their current form.
fn read_cameras(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
) -> Result<Vec<SfmrCamera>, SfmrError> {
    let mut cameras: Vec<SfmrCamera> = read_json_entry(archive, entries::cameras_metadata())?;
    if cameras.len() != metadata.camera_count as usize {
        return Err(SfmrError::InvalidFormat(format!(
            "Camera count mismatch: metadata says {}, got {}",
            metadata.camera_count,
            cameras.len()
        )));
    }
    if metadata.version < COLMAP_CAMERA_MODELS_FORMAT_VERSION {
        convert_former_cameras(&mut cameras).map_err(SfmrError::InvalidFormat)?;
    }
    validate_stored_cameras(&cameras).map_err(SfmrError::InvalidFormat)?;
    Ok(cameras)
}

// Check all three section counts before reading any image columns.
fn read_section_metadata(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
) -> Result<(serde_json::Value, serde_json::Value, serde_json::Value), SfmrError> {
    let image_count = metadata.image_count as usize;
    let point_count = metadata.point_count as usize;
    let observation_count = metadata.observation_count as usize;
    // Cross-check section metadata
    let images_meta: serde_json::Value = read_json_entry(archive, entries::images_metadata())?;
    if images_meta.get("image_count").and_then(|v| v.as_u64()) != Some(image_count as u64) {
        return Err(SfmrError::InvalidFormat(
            "images/metadata.json.zst image_count doesn't match top-level metadata".into(),
        ));
    }

    let points3d_meta: serde_json::Value = read_json_entry(archive, entries::points3d_metadata())?;
    let section_point_count = points3d_meta.get("point_count").and_then(|v| v.as_u64());
    if section_point_count != Some(point_count as u64) {
        return Err(SfmrError::InvalidFormat(
            "points3d/metadata.json.zst point count doesn't match top-level metadata".into(),
        ));
    }

    let tracks_meta: serde_json::Value = read_json_entry(archive, entries::tracks_metadata())?;
    if tracks_meta
        .get("observation_count")
        .and_then(|v| v.as_u64())
        != Some(observation_count as u64)
    {
        return Err(SfmrError::InvalidFormat(
            "tracks/metadata.json.zst observation_count doesn't match top-level metadata".into(),
        ));
    }

    Ok((images_meta, points3d_meta, tracks_meta))
}

struct ImagesSection {
    image_names: Vec<String>,
    camera_indexes: Array1<u32>,
    quaternions_wxyz: Array2<f64>,
    translations_xyz: Array2<f64>,
    feature_tool_hashes: Option<Vec<[u8; 16]>>,
    sift_content_hashes: Option<Vec<[u8; 16]>>,
    image_file_hashes: Option<Vec<[u8; 16]>>,
    thumbnails_y_x_rgb: Option<Array4<u8>>,
    focal_adjustments: Option<Array1<f64>>,
    principal_point_adjustments_xy: Option<Array2<f64>>,
    radial_bspline_adjustments: Option<Array2<f64>>,
    rolling_shutter_rates_xyz: Option<Array2<f64>>,
    image_readings: ImageReadingColumns,
    depth_statistics: DepthStatistics,
    observed_depth_histogram_counts: Array2<u32>,
}

fn read_images_section(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
    images_meta: &serde_json::Value,
    cameras: &[SfmrCamera],
) -> Result<ImagesSection, SfmrError> {
    let image_count = metadata.image_count as usize;
    // Images
    let image_names: Vec<String> = read_json_entry(archive, entries::images_names())?;
    if image_names.len() != image_count {
        return Err(SfmrError::ShapeMismatch(format!(
            "image names count {} != image_count {image_count}",
            image_names.len()
        )));
    }
    sfmtool_archive_io::validate_image_names(&image_names).map_err(SfmrError::InvalidFormat)?;
    sfmtool_archive_io::validate_unique_image_names(&image_names)
        .map_err(SfmrError::InvalidFormat)?;

    let camera_indexes_vec: Vec<u32> = read_binary_array(
        archive,
        &entries::images_camera_indexes(image_count),
        image_count,
    )?;
    let camera_indexes = Array1::from_vec(camera_indexes_vec);

    let quaternions_vec: Vec<f64> = read_binary_array(
        archive,
        &entries::images_quaternions_wxyz(image_count),
        image_count * 4,
    )?;
    let quaternions_wxyz = Array2::from_shape_vec((image_count, 4), quaternions_vec)
        .map_err(|e| SfmrError::ShapeMismatch(format!("quaternions reshape: {e}")))?;

    let translations_vec: Vec<f64> = read_binary_array(
        archive,
        &entries::images_translations_xyz(image_count),
        image_count * 3,
    )?;
    let translations_xyz = Array2::from_shape_vec((image_count, 3), translations_vec)
        .map_err(|e| SfmrError::ShapeMismatch(format!("translations reshape: {e}")))?;

    // Observation source. Reject any unrecognized value rather than silently
    // treating it as `sift_files`.
    match metadata.feature_source.as_str() {
        FEATURE_SOURCE_SIFT_FILES | FEATURE_SOURCE_EMBEDDED_PATCHES => {}
        other => {
            return Err(SfmrError::InvalidFormat(format!(
                "unknown feature_source {other:?} (expected {FEATURE_SOURCE_SIFT_FILES:?} \
                 or {FEATURE_SOURCE_EMBEDDED_PATCHES:?})"
            )));
        }
    }
    // The top-level `feature_source` is the authoritative discriminator for which
    // identity columns exist (a file links to `.sift` or carries its own image
    // hash, never both). `tracks/metadata.json`'s `has_feature_indexes` mirrors it
    // for section-local readers and is cross-checked in `verify_sfmr`; it
    // intentionally does not gate reading here the way the independent `points3d`
    // `has_*` flags do. `has_keypoints_xy` is different: a `sift_files` file
    // older than `SIFT_FILES_KEYPOINTS_FORMAT_VERSION` may lack the inline
    // keypoint column, so that flag is what says whether the entry is there, and
    // it does gate the read in `read_tracks_section`.
    let is_embedded = metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES;

    // A `sift_files` file links to `.sift` via per-image tool/content hashes; an
    // `embedded_patches` file substitutes the direct image-bytes hash instead.
    let (feature_tool_hashes, sift_content_hashes, image_file_hashes) = if is_embedded {
        let image_file_hashes = read_uint128_array(
            archive,
            &entries::images_image_file_hashes(image_count),
            image_count,
        )?;
        (None, None, Some(image_file_hashes))
    } else {
        let feature_tool_hashes = read_uint128_array(
            archive,
            &entries::images_feature_tool_hashes(image_count),
            image_count,
        )?;
        let sift_content_hashes = read_uint128_array(
            archive,
            &entries::images_sift_content_hashes(image_count),
            image_count,
        )?;
        (Some(feature_tool_hashes), Some(sift_content_hashes), None)
    };

    // Thumbnails, optional behind `has_thumbnails`.
    let thumbnails_y_x_rgb =
        if images_meta_has_thumbnails(images_meta).map_err(SfmrError::InvalidFormat)? {
            let thumbnails_vec: Vec<u8> = read_binary_array(
                archive,
                &entries::images_thumbnails_y_x_rgb(image_count),
                image_count * THUMBNAIL_SIZE * THUMBNAIL_SIZE * 3,
            )?;
            Some(
                Array4::from_shape_vec(
                    (image_count, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3),
                    thumbnails_vec,
                )
                .map_err(|e| SfmrError::ShapeMismatch(format!("thumbnails reshape: {e}")))?,
            )
        } else {
            None
        };

    let AdjustmentColumns {
        focal_adjustments,
        principal_point_adjustments_xy,
        radial_bspline_adjustments,
        rolling_shutter_rates_xyz,
    } = read_per_image_adjustments(archive, metadata, cameras, &camera_indexes)?;
    let image_readings = read_image_readings(archive, metadata, images_meta)?;

    let depth_statistics: DepthStatistics = read_json_entry(archive, entries::depth_statistics())?;
    let num_buckets = depth_statistics.num_histogram_buckets as usize;

    let histogram_vec: Vec<u32> = read_binary_array(
        archive,
        &entries::observed_depth_histogram_counts(image_count, num_buckets),
        image_count * num_buckets,
    )?;
    let observed_depth_histogram_counts =
        Array2::from_shape_vec((image_count, num_buckets), histogram_vec)
            .map_err(|e| SfmrError::ShapeMismatch(format!("histogram reshape: {e}")))?;

    Ok(ImagesSection {
        image_names,
        camera_indexes,
        quaternions_wxyz,
        translations_xyz,
        feature_tool_hashes,
        sift_content_hashes,
        image_file_hashes,
        thumbnails_y_x_rgb,
        focal_adjustments,
        principal_point_adjustments_xy,
        radial_bspline_adjustments,
        rolling_shutter_rates_xyz,
        image_readings,
        depth_statistics,
        observed_depth_histogram_counts,
    })
}

/// The image readings: both columns and the `image_to_gray` key of
/// `images/metadata.json`, all three required, checked by
/// [`validate_image_readings`]. The sharpness is stored as `float16` and
/// widened to `f32` exactly.
fn read_image_readings(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
    images_meta: &serde_json::Value,
) -> Result<ImageReadingColumns, SfmrError> {
    let image_count = metadata.image_count as usize;
    let sharpness_name = entries::images_sharpness(image_count);
    let tensors_name = entries::images_gradient_structure_tensors_xx_yy_xy(image_count);
    let image_to_gray = images_meta.get("image_to_gray");
    let stored = [
        archive.index_for_name(&sharpness_name).is_some(),
        archive.index_for_name(&tensors_name).is_some(),
        image_to_gray.is_some(),
    ];
    if let Some(e) = image_readings_presence_error(stored) {
        return Err(SfmrError::InvalidFormat(e));
    }
    let sharpness = widen_float16(&read_binary_array::<_, u16>(
        archive,
        &sharpness_name,
        image_count,
    )?);
    let tensors: Vec<f32> = read_binary_array(archive, &tensors_name, image_count * 3)?;
    let readings = ImageReadingColumns {
        // Present, as the presence check above found.
        image_to_gray: image_to_gray.cloned().unwrap_or_default(),
        sharpness: Array1::from_vec(sharpness),
        gradient_structure_tensors_xx_yy_xy: Array2::from_shape_vec((image_count, 3), tensors)
            .map_err(|e| SfmrError::ShapeMismatch(format!("{tensors_name} reshape: {e}")))?,
    };
    validate_image_readings(&readings, image_count).map_err(SfmrError::InvalidFormat)?;
    Ok(readings)
}

/// The four per-image adjustment columns, each `None` where absent.
struct AdjustmentColumns {
    focal_adjustments: Option<Array1<f64>>,
    principal_point_adjustments_xy: Option<Array2<f64>>,
    radial_bspline_adjustments: Option<Array2<f64>>,
    rolling_shutter_rates_xyz: Option<Array2<f64>>,
}

/// The per-image adjustment columns (the focal, the principal point, the
/// radial B-spline correction and the rolling-shutter rates), each present
/// exactly when some camera lists its parameter in `per_image_adjustments`,
/// checked against the format's rules. An entry that no camera's key accounts
/// for is refused, so a column is never silently ignored.
fn read_per_image_adjustments(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
    cameras: &[SfmrCamera],
    camera_indexes: &Array1<u32>,
) -> Result<AdjustmentColumns, SfmrError> {
    let image_count = metadata.image_count as usize;
    let names = [
        entries::images_focal_adjustments(image_count),
        entries::images_principal_point_adjustments_xy(image_count),
        entries::images_radial_bspline_adjustments(image_count),
        entries::images_rolling_shutter_rates_xyz(image_count),
    ];
    let stored = names
        .each_ref()
        .map(|name| archive.index_for_name(name).is_some());
    let mut listed = [false; 4];
    for (c, camera) in cameras.iter().enumerate() {
        let flags = parse_per_image_adjustment_names(&camera.per_image_adjustments)
            .map_err(|e| SfmrError::InvalidFormat(format!("camera {c}: {e}")))?;
        for (l, f) in listed.iter_mut().zip(flags) {
            *l |= f;
        }
    }
    // An entry without a listing camera is read anyway, so that the shared
    // rules below name it rather than this reader skipping it unseen.
    let focal_adjustments = if listed[0] || stored[0] {
        let values: Vec<f64> = read_binary_array(archive, &names[0], image_count)?;
        Some(Array1::from_vec(values))
    } else {
        None
    };
    let mut read_rows = |k: usize, width: usize| -> Result<Option<Array2<f64>>, SfmrError> {
        if !(listed[k] || stored[k]) {
            return Ok(None);
        }
        let values: Vec<f64> = read_binary_array(archive, &names[k], image_count * width)?;
        Array2::from_shape_vec((image_count, width), values)
            .map(Some)
            .map_err(|e| SfmrError::ShapeMismatch(format!("{} reshape: {e}", names[k])))
    };
    let principal_point_adjustments_xy = read_rows(1, 2)?;
    let radial_bspline_adjustments = read_rows(2, 2)?;
    let rolling_shutter_rates_xyz = read_rows(3, 3)?;
    validate_per_image_adjustments(
        cameras,
        camera_indexes.as_slice().unwrap(),
        focal_adjustments.as_ref(),
        principal_point_adjustments_xy.as_ref(),
        radial_bspline_adjustments.as_ref(),
        rolling_shutter_rates_xyz.as_ref(),
    )
    .map_err(SfmrError::InvalidFormat)?;
    Ok(AdjustmentColumns {
        focal_adjustments,
        principal_point_adjustments_xy,
        radial_bspline_adjustments,
        rolling_shutter_rates_xyz,
    })
}

struct PointsSection {
    positions_xyzw: Array2<f64>,
    colors_rgb: Array2<u8>,
    reprojection_errors: Array1<f32>,
    normals_xyz: Option<Array2<f32>>,
    normal_confidence: Option<Array1<u8>>,
    point_constraints: Option<Array1<u8>>,
    constraint_distances: Option<Array1<f64>>,
    constraint_reference_images: Option<Array1<u32>>,
    patch_u_halfvec_xyz: Option<Array2<f32>>,
    patch_v_halfvec_xyz: Option<Array2<f32>>,
    patch_parent_point_indexes: Option<Array1<u32>>,
    patch_bitmaps_y_x_rgba: Option<Array4<u8>>,
    /// The patch surface's height field and status, where the file flags the
    /// patch surface; its visibility bits are read with the tracks.
    patch_height_codes_y_x: Option<(Array3<i8>, Array1<u8>)>,
}

fn read_points_section(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
    points3d_meta: &serde_json::Value,
) -> Result<PointsSection, SfmrError> {
    let image_count = metadata.image_count as usize;
    let point_count = metadata.point_count as usize;
    let positions_vec: Vec<f64> = read_binary_array(
        archive,
        &entries::points3d_positions(point_count),
        point_count * 4,
    )?;
    let positions_xyzw = Array2::from_shape_vec((point_count, 4), positions_vec)
        .map_err(|e| SfmrError::ShapeMismatch(format!("positions reshape: {e}")))?;

    let colors_vec: Vec<u8> = read_binary_array(
        archive,
        &entries::points3d_colors_rgb(point_count),
        point_count * 3,
    )?;
    let colors_rgb = Array2::from_shape_vec((point_count, 3), colors_vec)
        .map_err(|e| SfmrError::ShapeMismatch(format!("colors reshape: {e}")))?;

    let reprojection_vec: Vec<f32> = read_binary_array(
        archive,
        &entries::points3d_reprojection_errors(point_count),
        point_count,
    )?;
    let reprojection_errors = Array1::from_vec(reprojection_vec);

    // The normals, their confidence, and the patch frame and bitmaps are each
    // flagged in the section metadata, `false` when the key is absent.
    let flag = |key: &str| {
        points3d_meta
            .get(key)
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    };
    let has_normals = flag("has_normals");
    let has_normal_confidence = flag("has_normal_confidence");
    let has_uv_frames = flag("has_uv_frames");
    let has_patch_bitmaps = flag("has_patch_bitmaps");
    let surface_keys = crate::patch_surface::patch_surface_keys(points3d_meta, metadata.version)
        .map_err(SfmrError::InvalidFormat)?;
    // The writer refuses a combination that breaks a presence rule, and so
    // does the reader, before reading any optional column.
    OptionalPresence {
        embedded_patches: metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES,
        normals: has_normals,
        normal_confidence: has_normal_confidence,
        patch_frame: has_uv_frames,
        patch_bitmaps: has_patch_bitmaps,
        patch_surface: surface_keys.flagged,
    }
    .check()
    .map_err(SfmrError::InvalidFormat)?;
    // A file with the patch frame stores only the normals the frame does not
    // give, read below once the frame is.
    let derives_normals = has_normals && has_uv_frames;
    let normals_xyz = if has_normals && !derives_normals {
        let normals_name = entries::points3d_normals(point_count);
        let normals_vec: Vec<f32> = read_binary_array(archive, &normals_name, point_count * 3)?;
        Some(
            Array2::from_shape_vec((point_count, 3), normals_vec)
                .map_err(|e| SfmrError::ShapeMismatch(format!("normals reshape: {e}")))?,
        )
    } else {
        None
    };

    // Optional per-point normal confidence. Absent means "no confidence
    // information", and reads as `None`.
    let normal_confidence = if has_normal_confidence {
        let confidence_vec: Vec<u8> = read_binary_array(
            archive,
            &entries::points3d_normal_confidence(point_count),
            point_count,
        )?;
        Some(Array1::from_vec(confidence_vec))
    } else {
        None
    };

    // Optional per-point constraint triple, flagged as one set and read through
    // the same metadata entry's `point_constraint_names` legend. Absent means
    // every point is free, and reads as `None`.
    let (point_constraints, constraint_distances, constraint_reference_images) = if points3d_meta
        .get("has_point_constraints")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        let legend =
            read_point_constraint_legend(points3d_meta).map_err(SfmrError::InvalidFormat)?;
        let point_constraints: Vec<u8> = read_binary_array(
            archive,
            &entries::points3d_point_constraints(point_count),
            point_count,
        )?;
        let constraint_distances: Vec<f64> = read_binary_array(
            archive,
            &entries::points3d_constraint_distances(point_count),
            point_count,
        )?;
        let constraint_reference_images: Vec<u32> = read_binary_array(
            archive,
            &entries::points3d_constraint_reference_images(point_count),
            point_count,
        )?;
        // The legend settles what each code means; the triple's own rules are
        // then checked on the constraints it named. The column is handed back on
        // the canonical numbering rather than the file's, so a consumer reads it
        // with the constants and the file's legend stops at this boundary.
        let resolved = resolve_point_constraints(&point_constraints, &legend)
            .map_err(SfmrError::InvalidFormat)?;
        validate_point_constraints(
            Some(&resolved),
            Some(&constraint_distances),
            Some(&constraint_reference_images),
            &positions_xyzw,
            point_count,
            image_count,
        )
        .map_err(SfmrError::InvalidFormat)?;
        (
            Some(Array1::from_vec(
                resolved.iter().map(|k| k.code()).collect(),
            )),
            Some(Array1::from_vec(constraint_distances)),
            Some(Array1::from_vec(constraint_reference_images)),
        )
    } else {
        (None, None, None)
    };

    // Optional per-point patch frame, stored beside the normals.
    // Takes the entry name rather than a field stem, so the name comes from
    // `entries` like every other read. The stem for the error message is
    // recovered from the name instead of being passed a second time.
    let read_vec3 = |archive: &mut zip::ZipArchive<std::fs::File>,
                     entry: &str|
     -> Result<Array2<f32>, SfmrError> {
        let v: Vec<f32> = read_binary_array(archive, entry, point_count * 3)?;
        let field = entry
            .rsplit_once('/')
            .map_or(entry, |(_, leaf)| leaf)
            .split('.')
            .next()
            .unwrap_or(entry);
        Array2::from_shape_vec((point_count, 3), v)
            .map_err(|e| SfmrError::ShapeMismatch(format!("{field} reshape: {e}")))
    };
    let (patch_u_halfvec_xyz, patch_v_halfvec_xyz) = if has_uv_frames {
        (
            Some(read_vec3(
                archive,
                &entries::points3d_patch_u_halfvec_xyz(point_count),
            )?),
            Some(read_vec3(
                archive,
                &entries::points3d_patch_v_halfvec_xyz(point_count),
            )?),
        )
    } else {
        (None, None)
    };
    // The parent of each patch, present exactly with the patch frame. A file
    // older than the column has the frame without it, and no patch of it has
    // a parent.
    let patch_parent_point_indexes = match &patch_u_halfvec_xyz {
        None => None,
        Some(_) if metadata.version < PATCH_PARENTS_FORMAT_VERSION => {
            Some(Array1::from_elem(point_count, crate::NO_PATCH_PARENT))
        }
        Some(u) => {
            let name = entries::points3d_patch_parent_point_indexes(point_count);
            if archive.index_for_name(&name).is_none() {
                return Err(SfmrError::InvalidFormat(
                    crate::patch_parents::missing_parents_entry(&name),
                ));
            }
            let parents: Vec<u32> = read_binary_array(archive, &name, point_count)?;
            crate::validate_patch_parents(&parents, u.as_slice().expect("read in standard layout"))
                .map_err(SfmrError::InvalidFormat)?;
            Some(Array1::from_vec(parents))
        }
    };
    let patch_bitmaps_y_x_rgba = if has_patch_bitmaps {
        let r = points3d_meta
            .get("patch_bitmap_resolution")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| {
                SfmrError::InvalidFormat(
                    "points3d/metadata.json.zst has_patch_bitmaps but no patch_bitmap_resolution"
                        .into(),
                )
            })? as usize;
        let bitmaps_vec: Vec<u8> = read_binary_array(
            archive,
            &entries::points3d_patch_bitmaps_y_x_rgba(point_count, r),
            point_count * r * r * 4,
        )?;
        Some(
            Array4::from_shape_vec((point_count, r, r, 4), bitmaps_vec)
                .map_err(|e| SfmrError::ShapeMismatch(format!("patch bitmaps reshape: {e}")))?,
        )
    } else {
        None
    };

    // With the patch frame, the normal of a finite point whose frame gives one
    // is derived, and only the others are stored.
    let mut normals_xyz = normals_xyz;
    let w = positions_xyzw.column(3).to_vec();
    let frame = match (&patch_u_halfvec_xyz, &patch_v_halfvec_xyz) {
        (Some(u), Some(v)) => Some(crate::patch_normals::PatchFrameRows {
            w: &w,
            u: u.as_slice().expect("read in standard layout"),
            v: v.as_slice().expect("read in standard layout"),
        }),
        _ => None,
    };
    let underived = frame
        .as_ref()
        .filter(|_| derives_normals)
        .map(|f| f.underived().len());
    let names: Vec<String> = archive
        .file_names()
        .map(|n| n.map(|n| n.into_owned()))
        .collect::<Result<_, _>>()?;
    if let Some(e) =
        crate::patch_normals::normals_entries_error(underived, names.iter().map(String::as_str))
    {
        return Err(SfmrError::InvalidFormat(e));
    }
    if surface_keys.flagged {
        if let Some(e) = crate::patch_surface::patch_height_coding_error(points3d_meta) {
            return Err(SfmrError::InvalidFormat(e));
        }
    }
    // The patch surface's three entries, named by its resolution key; the
    // height field and the status are read here and the visibility bits with
    // the tracks.
    if let Some(e) = crate::patch_surface::patch_surface_entries_error(
        surface_keys,
        metadata.version,
        point_count,
        metadata.observation_count as usize,
        names.iter().map(String::as_str),
    ) {
        return Err(SfmrError::InvalidFormat(e));
    }
    let patch_height_codes_y_x = match surface_keys.resolution {
        Some(r) => {
            let len = r
                .checked_mul(r)
                .and_then(|t| t.checked_mul(point_count))
                .ok_or_else(|| {
                    SfmrError::InvalidFormat(format!(
                        "a patch surface of {point_count} points at resolution {r} is too large"
                    ))
                })?;
            let codes: Vec<i8> = read_binary_array(
                archive,
                &entries::points3d_patch_height_codes_y_x(point_count, r),
                len,
            )?;
            let heights = Array3::from_shape_vec((point_count, r, r), codes)
                .map_err(|e| SfmrError::ShapeMismatch(format!("patch heights reshape: {e}")))?;
            let stored: Vec<u8> = read_binary_array(
                archive,
                &entries::points3d_patch_surface_status(point_count),
                point_count,
            )?;
            // Every code resolved through the file's own legend, onto the
            // canonical numbering.
            let status = crate::patch_surface::read_patch_surface_status_legend(points3d_meta)
                .and_then(|legend| {
                    crate::patch_surface::resolve_patch_surface_status(&stored, &legend)
                })
                .map_err(SfmrError::InvalidFormat)?;
            Some((heights, Array1::from_vec(status)))
        }
        None => None,
    };
    if let (Some(frame), Some(k)) = (&frame, underived) {
        let stored: Vec<f32> = if k > 0 {
            read_binary_array(archive, &entries::points3d_underived_normals(k), k * 3)?
        } else {
            Vec::new()
        };
        let values = frame.rebuild(&stored).map_err(SfmrError::InvalidFormat)?;
        normals_xyz = Some(
            Array2::from_shape_vec((point_count, 3), values)
                .map_err(|e| SfmrError::ShapeMismatch(format!("normals reshape: {e}")))?,
        );
    }

    Ok(PointsSection {
        positions_xyzw,
        colors_rgb,
        reprojection_errors,
        normals_xyz,
        normal_confidence,
        point_constraints,
        constraint_distances,
        constraint_reference_images,
        patch_u_halfvec_xyz,
        patch_v_halfvec_xyz,
        patch_parent_point_indexes,
        patch_bitmaps_y_x_rgba,
        patch_height_codes_y_x,
    })
}

struct TracksSection {
    image_indexes: Array1<u32>,
    feature_indexes: Option<Array1<u32>>,
    keypoints_xy: Option<Array2<f32>>,
    observation_confidence: Option<Array1<u8>>,
    observation_readings: Option<ObservationReadingColumns>,
    point_indexes: Array1<u32>,
    observation_counts: Array1<u32>,
    reference_observations: Option<Array1<i32>>,
    patch_visibility_y_x_bits: Option<Array2<u8>>,
}

/// `has_patch_frame` is whether the points section carries the patch frame,
/// which is what says whether `reference_observations` is there, with or
/// without the bitmaps. `patch_surface_resolution` is the patch surface's
/// `R` where the points section carries its height field, which says that the
/// visibility bits are there and how wide a row is.
fn read_tracks_section(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
    tracks_meta: &serde_json::Value,
    camera_indexes: &Array1<u32>,
    cameras: &[SfmrCamera],
    has_patch_frame: bool,
    patch_surface_resolution: Option<usize>,
) -> Result<TracksSection, SfmrError> {
    let observation_count = metadata.observation_count as usize;
    let point_count = metadata.point_count as usize;
    let is_embedded = metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES;
    if let Some(e) = crate::patch_surface::patch_visibility_coding_error(
        tracks_meta,
        patch_surface_resolution.is_some(),
        metadata.version,
    ) {
        return Err(SfmrError::InvalidFormat(e));
    }
    // Tracks
    let image_indexes_vec: Vec<u32> = read_binary_array(
        archive,
        &entries::tracks_image_indexes(observation_count),
        observation_count,
    )?;
    let image_indexes = Array1::from_vec(image_indexes_vec);

    // A `sift_files` file references `.sift` features by index; an
    // `embedded_patches` file carries the sub-pixel `(u, v)` coordinate inline.
    let feature_indexes = if is_embedded {
        None
    } else {
        let feature_indexes_vec: Vec<u32> = read_binary_array(
            archive,
            &entries::tracks_feature_indexes(observation_count),
            observation_count,
        )?;
        Some(Array1::from_vec(feature_indexes_vec))
    };

    // The inline keypoint column: every observation's pixel, in either mode.
    // Only a `sift_files` file older than `SIFT_FILES_KEYPOINTS_FORMAT_VERSION`
    // may lack it, flagged by `has_keypoints_xy`; a newer one that says it has
    // none is refused. An `embedded_patches` file always carries it, since it is
    // that mode's observation coordinate, so one whose flag says `false` is
    // refused in every version.
    let keypoints_flag = tracks_meta
        .get("has_keypoints_xy")
        .and_then(|v| v.as_bool());
    if is_embedded && keypoints_flag == Some(false) {
        return Err(SfmrError::InvalidFormat(
            "tracks/metadata.json has_keypoints_xy=false contradicts feature_source \
             \"embedded_patches\", whose keypoints_xy is the observation coordinate"
                .to_string(),
        ));
    }
    let has_keypoints_xy = is_embedded || keypoints_flag.unwrap_or(false);
    if !has_keypoints_xy && metadata.version >= SIFT_FILES_KEYPOINTS_FORMAT_VERSION {
        return Err(SfmrError::InvalidFormat(format!(
            "a version {} sift_files file must carry tracks/keypoints_xy, and \
             tracks/metadata.json does not set has_keypoints_xy",
            metadata.version
        )));
    }
    let keypoints_xy = if has_keypoints_xy {
        let kp_vec: Vec<f32> = read_binary_array(
            archive,
            &entries::tracks_keypoints_xy(observation_count),
            observation_count * 2,
        )?;
        let keypoints_xy = Array2::from_shape_vec((observation_count, 2), kp_vec)
            .map_err(|e| SfmrError::ShapeMismatch(format!("keypoints_xy reshape: {e}")))?;
        validate_keypoints(
            &keypoints_xy,
            image_indexes.as_slice().unwrap(),
            camera_indexes.as_slice().unwrap(),
            cameras,
        )
        .map_err(SfmrError::InvalidFormat)?;
        Some(keypoints_xy)
    } else {
        None
    };

    // Optional per-observation confidence. Absent means "no information at
    // all", and reads as `None`. Independent of `feature_source`.
    let observation_confidence = if tracks_meta
        .get("has_observation_confidence")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        let confidence_vec: Vec<u8> = read_binary_array(
            archive,
            &entries::tracks_observation_confidence(observation_count),
            observation_count,
        )?;
        Some(Array1::from_vec(confidence_vec))
    } else {
        None
    };

    let observation_readings = read_observation_readings(archive, tracks_meta, observation_count)?;

    let point_indexes_name = entries::tracks_point_indexes(observation_count);
    let point_indexes_vec: Vec<u32> =
        read_binary_array(archive, &point_indexes_name, observation_count)?;
    let point_indexes = Array1::from_vec(point_indexes_vec);

    let observation_counts_vec: Vec<u32> = read_binary_array(
        archive,
        &entries::tracks_observation_counts(point_count),
        point_count,
    )?;
    let observation_counts = Array1::from_vec(observation_counts_vec);

    // The reference observations, present exactly with the patch frame.
    let reference_observations = if !has_patch_frame {
        None
    } else {
        let values: Vec<i32> = read_binary_array(
            archive,
            &entries::tracks_reference_observations(point_count),
            point_count,
        )?;
        validate_reference_observations(&values, observation_counts.as_slice().unwrap())
            .map_err(SfmrError::InvalidFormat)?;
        Some(Array1::from_vec(values))
    };

    // The visibility bits, present exactly with the height field. The entry
    // name was checked against the resolution with the points section.
    let patch_visibility_y_x_bits = match patch_surface_resolution {
        Some(r) => {
            let row_bytes = crate::visibility_row_bytes(r).unwrap_or(0);
            let len = row_bytes.checked_mul(observation_count).ok_or_else(|| {
                SfmrError::InvalidFormat(format!(
                    "visibility bits of {observation_count} observations at resolution {r} are \
                     too large"
                ))
            })?;
            let bits: Vec<u8> = read_binary_array(
                archive,
                &entries::tracks_patch_visibility_y_x_bits(observation_count, row_bytes),
                len,
            )?;
            Some(
                Array2::from_shape_vec((observation_count, row_bytes), bits).map_err(|e| {
                    SfmrError::ShapeMismatch(format!("patch visibility bits reshape: {e}"))
                })?,
            )
        }
        None => None,
    };

    Ok(TracksSection {
        image_indexes,
        feature_indexes,
        keypoints_xy,
        observation_confidence,
        observation_readings,
        point_indexes,
        observation_counts,
        reference_observations,
        patch_visibility_y_x_bits,
    })
}

/// The eight observation-reading columns, where `tracks/metadata.json` flags
/// them (`has_observation_readings`), with the options recorded beside them.
/// Absent in a file without the flag.
///
/// The five self-similarity value columns are `float16`, widened to `f32`
/// exactly, and the two scores are read from their stored `float16` ZNCC
/// deficits `w` as `1 − w` in `f32`.
fn read_observation_readings(
    archive: &mut zip::ZipArchive<std::fs::File>,
    tracks_meta: &serde_json::Value,
    observation_count: usize,
) -> Result<Option<ObservationReadingColumns>, SfmrError> {
    if !observation_readings_flagged(tracks_meta) {
        return Ok(None);
    }
    let options = observation_reading_options(tracks_meta).map_err(SfmrError::InvalidFormat)?;
    let mut builder = ReadingColumnsBuilder::default();
    for column in ReadingColumn::ALL {
        let len = observation_count * column.width();
        let name = column.entry(observation_count);
        if column.element_size() == 1 {
            builder.push_flags(read_binary_array(archive, &name, len)?);
        } else {
            let bits = read_binary_array::<_, u16>(archive, &name, len)?;
            let values = if column.stores_deficit() {
                scores_from_deficits(&bits)
            } else {
                widen_float16(&bits)
            };
            builder.push_f32(column, values);
        }
    }
    builder
        .finish(observation_count, options)
        .map(Some)
        .map_err(SfmrError::InvalidFormat)
}

fn read_rig_frames(
    archive: &mut zip::ZipArchive<std::fs::File>,
    image_count: usize,
) -> Result<Option<RigFrameData>, SfmrError> {
    // Rigs and frames (optional — only present in rig-aware reconstructions)
    let rig_frame_data = if archive.index_for_name(entries::rigs_metadata()).is_some() {
        let rigs_metadata: RigsMetadata = read_json_entry(archive, entries::rigs_metadata())?;
        let sensor_count = rigs_metadata.sensor_count as usize;

        // Validate rig_count matches rigs array length
        if rigs_metadata.rigs.len() != rigs_metadata.rig_count as usize {
            return Err(SfmrError::InvalidFormat(format!(
                "rigs/metadata.json.zst rig_count {} doesn't match rigs array length {}",
                rigs_metadata.rig_count,
                rigs_metadata.rigs.len()
            )));
        }

        let sensor_camera_indexes_vec: Vec<u32> = read_binary_array(
            archive,
            &entries::rigs_sensor_camera_indexes(sensor_count),
            sensor_count,
        )?;
        let sensor_camera_indexes = Array1::from_vec(sensor_camera_indexes_vec);

        let sensor_quaternions_vec: Vec<f64> = read_binary_array(
            archive,
            &entries::rigs_sensor_quaternions_wxyz(sensor_count),
            sensor_count * 4,
        )?;
        let sensor_quaternions_wxyz =
            Array2::from_shape_vec((sensor_count, 4), sensor_quaternions_vec).map_err(|e| {
                SfmrError::ShapeMismatch(format!("sensor quaternions reshape: {e}"))
            })?;
        rigs_metadata
            .validate_sensor_quaternions(sensor_quaternions_wxyz.view())
            .map_err(SfmrError::InvalidFormat)?;

        let sensor_translations_vec: Vec<f64> = read_binary_array(
            archive,
            &entries::rigs_sensor_translations_xyz(sensor_count),
            sensor_count * 3,
        )?;
        let sensor_translations_xyz =
            Array2::from_shape_vec((sensor_count, 3), sensor_translations_vec).map_err(|e| {
                SfmrError::ShapeMismatch(format!("sensor translations reshape: {e}"))
            })?;
        rigs_metadata
            .validate_sensor_translations(sensor_translations_xyz.view())
            .map_err(SfmrError::InvalidFormat)?;

        // Frames
        let frames_metadata: FramesMetadata = read_json_entry(archive, entries::frames_metadata())?;
        let frame_count = frames_metadata.frame_count as usize;

        let rig_indexes_vec: Vec<u32> = read_binary_array(
            archive,
            &entries::frames_rig_indexes(frame_count),
            frame_count,
        )?;
        let rig_indexes = Array1::from_vec(rig_indexes_vec);

        let image_sensor_indexes_vec: Vec<u32> = read_binary_array(
            archive,
            &entries::frames_image_sensor_indexes(image_count),
            image_count,
        )?;
        let image_sensor_indexes = Array1::from_vec(image_sensor_indexes_vec);

        let image_frame_indexes_vec: Vec<u32> = read_binary_array(
            archive,
            &entries::frames_image_frame_indexes(image_count),
            image_count,
        )?;
        let image_frame_indexes = Array1::from_vec(image_frame_indexes_vec);

        Some(RigFrameData {
            rigs_metadata,
            sensor_camera_indexes,
            sensor_quaternions_wxyz,
            sensor_translations_xyz,
            frames_metadata,
            rig_indexes,
            image_sensor_indexes,
            image_frame_indexes,
        })
    } else if has_frames_entry(archive)? {
        return Err(SfmrError::InvalidFormat(
            "the frames/ section is present without a rigs/ section; the two must be \
             present together"
                .into(),
        ));
    } else {
        None
    };

    Ok(rig_frame_data)
}

/// Whether any archive entry belongs to the `frames/` section.
pub(crate) fn has_frames_entry<R: std::io::Read + std::io::Seek>(
    archive: &zip::ZipArchive<R>,
) -> Result<bool, zip::result::ZipError> {
    for name in archive.file_names() {
        if name?.starts_with(entries::frames_section_prefix()) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether any archive entry's path starts with `prefix`.
pub(crate) fn has_entry_under<R: std::io::Read + std::io::Seek>(
    archive: &zip::ZipArchive<R>,
    prefix: &str,
) -> Result<bool, zip::result::ZipError> {
    for name in archive.file_names() {
        if name?.starts_with(prefix) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Read and validate the distances, under the names the file's version gives
/// them ([`DistanceNames`]), normalizing unit codes through the file's
/// `unit_names` legend onto the canonical [`LengthUnit`](crate::LengthUnit)
/// order. `None` when the file has no distances.
fn read_distance_annotations(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
    camera_indexes: &Array1<u32>,
    cameras: &[SfmrCamera],
) -> Result<Option<DistanceAnnotationsData>, SfmrError> {
    let names = DistanceNames::of_version(metadata.version);
    let DistanceNames { prefix, count_key } = names;
    if archive.index_for_name(&names.metadata()).is_none() {
        if has_entry_under(archive, prefix)? {
            return Err(SfmrError::InvalidFormat(format!(
                "{prefix} entries are present without {prefix}metadata.json.zst"
            )));
        }
        if metadata.annotation_distance_count.is_some() {
            return Err(SfmrError::InvalidFormat(format!(
                "metadata.json.zst sets {count_key}, but the file has no {prefix} entries"
            )));
        }
        return Ok(None);
    }

    let Some(top_count) = metadata.annotation_distance_count else {
        return Err(SfmrError::InvalidFormat(format!(
            "{prefix} is present, but metadata.json.zst has no {count_key}"
        )));
    };

    let distance_meta: serde_json::Value = read_json_entry(archive, &names.metadata())?;
    let section_count =
        distance_annotation_count(&distance_meta, names).map_err(SfmrError::InvalidFormat)?;
    if section_count == 0 {
        return Err(SfmrError::InvalidFormat(format!(
            "{prefix}metadata.json.zst {count_key} must be >= 1"
        )));
    }
    if section_count != top_count {
        return Err(SfmrError::InvalidFormat(format!(
            "{prefix}metadata.json.zst {count_key} ({section_count}) doesn't match top-level \
             metadata {count_key} ({top_count})"
        )));
    }

    let legend =
        read_distance_unit_legend(&distance_meta, names).map_err(SfmrError::InvalidFormat)?;
    let n = section_count as usize;

    let distances_vec: Vec<f32> = read_binary_array(archive, &names.distances(n), n)?;
    let distances = Array1::from_vec(distances_vec);

    let endpoints_vec: Vec<f32> = read_binary_array(archive, &names.endpoints_xy(n), n * 4)?;
    let endpoints_xy = Array3::from_shape_vec((n, 2, 2), endpoints_vec)
        .map_err(|e| SfmrError::ShapeMismatch(format!("{prefix}endpoints_xy reshape: {e}")))?;

    let image_indexes_vec: Vec<u32> = read_binary_array(archive, &names.image_indexes(n), n * 2)?;
    let image_indexes = Array2::from_shape_vec((n, 2), image_indexes_vec)
        .map_err(|e| SfmrError::ShapeMismatch(format!("{prefix}image_indexes reshape: {e}")))?;

    let labels: Vec<String> = read_json_entry(archive, &names.labels())?;

    let units_raw: Vec<u8> = read_binary_array(archive, &names.units(n), n)?;
    let resolved_units =
        resolve_distance_units(&units_raw, &legend, names).map_err(SfmrError::InvalidFormat)?;
    let units = Array1::from_vec(resolved_units.iter().map(|u| u.code()).collect());

    let columns = DistanceAnnotationsData {
        distances,
        units,
        image_indexes,
        endpoints_xy,
        labels,
    };
    validate_distances_of_file(
        &columns,
        camera_indexes.as_slice().expect("read in standard layout"),
        cameras,
        names,
    )
    .map_err(SfmrError::InvalidFormat)?;

    Ok(Some(columns))
}

/// The number of distances the distance kind's own `metadata.json` states,
/// under the key `names` gives, or what is wrong with it.
pub(crate) fn distance_annotation_count(
    meta: &serde_json::Value,
    names: DistanceNames,
) -> Result<u32, String> {
    let DistanceNames { prefix, count_key } = names;
    meta.get(count_key)
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| format!("{prefix}metadata.json.zst has no u32 {count_key}"))
}

/// Whether `images/metadata.json` says the thumbnail entry is present: its
/// `has_thumbnails` key, which is required, or a message when the key is
/// missing or not a boolean.
pub(crate) fn images_meta_has_thumbnails(images_meta: &serde_json::Value) -> Result<bool, String> {
    images_meta
        .get("has_thumbnails")
        .and_then(|v| v.as_bool())
        .ok_or_else(|| "images/metadata.json.zst has no boolean has_thumbnails".to_string())
}

/// Resolve the workspace directory for a `.sfmr` file.
///
/// Strategy (from the spec), the one
/// [`sfmtool_archive_io::resolve_workspace_dir`] holds for every format that
/// records a workspace:
/// 1. Try `workspace.relative_path` from the `.sfmr` file's directory
/// 2. Fall back to `workspace.absolute_path`
/// 3. Fall back to searching upward from the `.sfmr` file for `.sfm-workspace.json`
///
/// A recorded directory counts only when it holds `.sfm-workspace.json`. An
/// empty `relative_path` or `absolute_path` means none was recorded, and its
/// step is skipped.
pub fn resolve_workspace_dir(
    sfmr_path: &Path,
    metadata: &SfmrMetadata,
) -> Result<PathBuf, SfmrError> {
    let relative_path = &metadata.workspace.relative_path;
    let absolute_path = &metadata.workspace.absolute_path;
    if let Some(dir) =
        sfmtool_archive_io::resolve_workspace_dir(sfmr_path, relative_path, absolute_path)
    {
        return Ok(dir);
    }

    Err(SfmrError::InvalidFormat(format!(
        "Could not resolve workspace directory. Tried:\n\
         1. Relative path from .sfmr: {}\n\
         2. Absolute path: {}\n\
         3. Searching upward from .sfmr file: no workspace found",
        if relative_path.is_empty() {
            "not specified"
        } else {
            relative_path
        },
        if absolute_path.is_empty() {
            "not specified"
        } else {
            absolute_path
        },
    ))
    .in_file(sfmr_path))
}

/// One message for each part of the annotations' entries that a file of
/// `version` holds and that version does not define: `measurements/` before
/// [`MEASUREMENTS_FORMAT_VERSION`] and from
/// [`ANNOTATION_DISTANCE_FORMAT_VERSION`] on, `annotations/` before
/// [`ANNOTATIONS_FORMAT_VERSION`], and `annotations/distance/` before
/// [`ANNOTATION_DISTANCE_FORMAT_VERSION`]. Only entry names are read. The
/// readers refuse the file with the first; the verifier reports them all.
pub(crate) fn annotation_entry_errors<R: std::io::Read + std::io::Seek>(
    archive: &zip::ZipArchive<R>,
    version: u32,
) -> Result<Vec<String>, zip::result::ZipError> {
    let introduced = |version: u32| format!("introduced in version {version}");
    let distance = DistanceNames::CURRENT.prefix;
    let mut undefined: Vec<(&str, String)> = Vec::new();
    if version < MEASUREMENTS_FORMAT_VERSION {
        undefined.push((
            entries::measurements_section_prefix(),
            introduced(MEASUREMENTS_FORMAT_VERSION),
        ));
    } else if version >= ANNOTATION_DISTANCE_FORMAT_VERSION {
        undefined.push((
            entries::measurements_section_prefix(),
            format!(
                "version {ANNOTATION_DISTANCE_FORMAT_VERSION} stores distances under {distance}"
            ),
        ));
    }
    if version < ANNOTATIONS_FORMAT_VERSION {
        undefined.push((
            entries::annotations_section_prefix(),
            introduced(ANNOTATIONS_FORMAT_VERSION),
        ));
    } else if version < ANNOTATION_DISTANCE_FORMAT_VERSION {
        undefined.push((distance, introduced(ANNOTATION_DISTANCE_FORMAT_VERSION)));
    }
    let mut errors = Vec::new();
    for (prefix, why) in undefined {
        if has_entry_under(archive, prefix)? {
            errors.push(format!(
                "version {version} .sfmr file must not carry {prefix} entries ({why})"
            ));
        }
    }
    Ok(errors)
}

/// One message for each section hash of the annotations that a file of
/// `version` holds and that version does not define.
pub(crate) fn annotation_hash_key_errors(version: u32, stored: &StoredContentHash) -> Vec<String> {
    let mut errors = Vec::new();
    let mut refuse = |key: &str, why: String| {
        errors.push(format!(
            "version {version} .sfmr file must not carry {key} ({why})"
        ));
    };
    if stored.measurements_xxh128.is_some() {
        if version < MEASUREMENTS_FORMAT_VERSION {
            refuse(
                "measurements_xxh128",
                format!("introduced in version {MEASUREMENTS_FORMAT_VERSION}"),
            );
        } else if version >= ANNOTATION_DISTANCE_FORMAT_VERSION {
            refuse(
                "measurements_xxh128",
                format!(
                    "from version {ANNOTATION_DISTANCE_FORMAT_VERSION} on, annotations_xxh128 \
                     covers the distances"
                ),
            );
        }
    }
    if stored.hash.annotations_xxh128.is_some() && version < ANNOTATIONS_FORMAT_VERSION {
        refuse(
            "annotations_xxh128",
            format!("introduced in version {ANNOTATIONS_FORMAT_VERSION}"),
        );
    }
    errors
}

/// One section of a file that holds annotations, and whether the file has it.
pub(crate) struct AnnotationSection<'a> {
    /// The section's directory, `annotations/` or `measurements/`.
    pub(crate) prefix: &'static str,
    /// The section's name at the start of a sentence.
    pub(crate) title: &'static str,
    /// The key of its hash in `content_hash.json`.
    pub(crate) hash_key: &'static str,
    /// What the section holds one or more kinds of, with its article.
    pub(crate) a_kind: &'static str,
    /// The top-level counts that say a kind of it is present.
    pub(crate) count_keys: &'static str,
    /// Whether the section holds distances.
    pub(crate) holds_distances: bool,
    /// Whether the section holds edges.
    pub(crate) holds_edges: bool,
    /// Whether at least one kind the section holds is present.
    pub(crate) present: bool,
    /// The hash of it that `content_hash.json` states.
    pub(crate) stored_hash: Option<&'a str>,
}

impl<'a> AnnotationSection<'a> {
    /// The sections that hold annotations in a file of `version`, in the
    /// order `content_xxh128` folds their hashes in: `annotations/` for both
    /// kinds from [`ANNOTATION_DISTANCE_FORMAT_VERSION`] on, and before it
    /// `measurements/` for the distances and then `annotations/` for the
    /// edges, each from the version that defines it. `distance` and `edge` say
    /// which kinds the file has.
    pub(crate) fn of_file(
        version: u32,
        distance: bool,
        edge: bool,
        stored: &'a StoredContentHash,
    ) -> Vec<Self> {
        let annotations_hash = stored.hash.annotations_xxh128.as_deref();
        let one_section = version >= ANNOTATION_DISTANCE_FORMAT_VERSION;
        let mut sections = Vec::new();
        if version >= MEASUREMENTS_FORMAT_VERSION && !one_section {
            sections.push(Self {
                prefix: entries::measurements_section_prefix(),
                title: "Measurements",
                hash_key: "measurements_xxh128",
                a_kind: "a measurement",
                count_keys: "distance_measurement_count",
                holds_distances: true,
                holds_edges: false,
                present: distance,
                stored_hash: stored.measurements_xxh128.as_deref(),
            });
        }
        if version >= ANNOTATIONS_FORMAT_VERSION {
            sections.push(Self {
                prefix: entries::annotations_section_prefix(),
                title: "Annotations",
                hash_key: "annotations_xxh128",
                a_kind: "an annotation",
                count_keys: if one_section {
                    "annotation_distance_count or annotation_edge_count"
                } else {
                    "annotation_edge_count"
                },
                holds_distances: one_section,
                holds_edges: true,
                present: edge || (one_section && distance),
                stored_hash: annotations_hash,
            });
        }
        sections
    }

    /// The message for a file whose `content_hash.json` states this section's
    /// hash when the file has no such section, or states none when it has.
    pub(crate) fn presence_error(&self) -> Option<String> {
        let Self {
            prefix, hash_key, ..
        } = self;
        match (self.present, self.stored_hash.is_some()) {
            (false, true) => Some(format!(
                "content_hash.json.zst sets {hash_key}, but the file has no {prefix} section (no \
                 kind of {})",
                self.a_kind.split_once(' ').map_or("", |(_, kind)| kind)
            )),
            (true, false) => Some(format!(
                "the {prefix} section is present, but content_hash.json.zst has no {hash_key}"
            )),
            _ => None,
        }
    }
}

/// Read and validate the annotations: each kind the file's version defines,
/// then the presence of each section that holds them against its hash.
fn read_annotations_section(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
    stored: &StoredContentHash,
    camera_indexes: &Array1<u32>,
    cameras: &[SfmrCamera],
) -> Result<AnnotationsData, SfmrError> {
    let version = metadata.version;
    let mut errors = annotation_hash_key_errors(version, stored).into_iter();
    if let Some(e) = errors.next() {
        return Err(SfmrError::InvalidFormat(e));
    }
    let annotations = AnnotationsData {
        distance: if version >= MEASUREMENTS_FORMAT_VERSION {
            read_distance_annotations(archive, metadata, camera_indexes, cameras)?
        } else {
            None
        },
        edge: if version >= ANNOTATIONS_FORMAT_VERSION {
            read_edge_annotations(archive, metadata, camera_indexes, cameras)?
        } else {
            None
        },
    };
    let sections = AnnotationSection::of_file(
        version,
        annotations.distance.is_some(),
        annotations.edge.is_some(),
        stored,
    );
    match sections.iter().find_map(AnnotationSection::presence_error) {
        Some(e) => Err(SfmrError::InvalidFormat(e)),
        None => Ok(annotations),
    }
}

/// The two counts of `annotations/edge/metadata.json`, the number of edges
/// and the number of their vertices, or what is wrong with them.
pub(crate) fn edge_annotation_counts(meta: &serde_json::Value) -> Result<(u32, u32), String> {
    let count = |key: &str| {
        meta.get(key)
            .and_then(|v| v.as_u64())
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("annotations/edge/metadata.json.zst has no u32 {key}"))
    };
    let edges = count("annotation_edge_count")?;
    let vertices = count("edge_vertex_count")?;
    if edges == 0 {
        return Err("annotations/edge/metadata.json.zst annotation_edge_count must be >= 1".into());
    }
    Ok((edges, vertices))
}

/// Read and validate the edge kind of the `annotations/` section, under
/// `annotations/edge/`. `None` when the file has no edges.
fn read_edge_annotations(
    archive: &mut zip::ZipArchive<std::fs::File>,
    metadata: &SfmrMetadata,
    camera_indexes: &Array1<u32>,
    cameras: &[SfmrCamera],
) -> Result<Option<EdgeAnnotationsData>, SfmrError> {
    if archive
        .index_for_name(entries::edge_annotations_metadata())
        .is_none()
    {
        if has_entry_under(archive, entries::edge_annotations_prefix())? {
            return Err(SfmrError::InvalidFormat(
                "annotations/edge/ entries are present without annotations/edge/metadata.json.zst"
                    .into(),
            ));
        }
        if metadata.annotation_edge_count.is_some() {
            return Err(SfmrError::InvalidFormat(
                "metadata.json.zst sets annotation_edge_count, but the file has no \
                 annotations/edge/ entries"
                    .into(),
            ));
        }
        return Ok(None);
    }

    let Some(top_count) = metadata.annotation_edge_count else {
        return Err(SfmrError::InvalidFormat(
            "annotations/edge/ is present, but metadata.json.zst has no annotation_edge_count"
                .into(),
        ));
    };

    let edge_meta: serde_json::Value =
        read_json_entry(archive, entries::edge_annotations_metadata())?;
    let (section_count, vertex_count) =
        edge_annotation_counts(&edge_meta).map_err(SfmrError::InvalidFormat)?;
    if section_count != top_count {
        return Err(SfmrError::InvalidFormat(format!(
            "annotations/edge/metadata.json.zst annotation_edge_count ({section_count}) doesn't \
             match top-level metadata annotation_edge_count ({top_count})"
        )));
    }
    let (n, v) = (section_count as usize, vertex_count as usize);

    let image_indexes: Vec<u32> =
        read_binary_array(archive, &entries::edge_annotations_image_indexes(v), v)?;
    let labels: Vec<String> = read_json_entry(archive, entries::edge_annotations_labels())?;
    let vertex_counts: Vec<u32> =
        read_binary_array(archive, &entries::edge_annotations_vertex_counts(n), n)?;
    let pairs = |name: &str, values| {
        Array2::from_shape_vec((v, 2), values)
            .map_err(|e| SfmrError::ShapeMismatch(format!("annotations/edge/{name} reshape: {e}")))
    };
    let sides: Vec<u8> = read_binary_array(
        archive,
        &entries::edge_annotations_vertex_sides_left_right(v),
        v * 2,
    )?;
    let vertex_sides_left_right = Array2::from_shape_vec((v, 2), sides).map_err(|e| {
        SfmrError::ShapeMismatch(format!(
            "annotations/edge/vertex_sides_left_right reshape: {e}"
        ))
    })?;
    let tangents: Vec<f32> = read_binary_array(
        archive,
        &entries::edge_annotations_vertex_tangents_xy(v),
        v * 2,
    )?;
    let vertices: Vec<f32> =
        read_binary_array(archive, &entries::edge_annotations_vertices_xy(v), v * 2)?;

    let edges = EdgeAnnotationsData {
        vertex_counts: Array1::from_vec(vertex_counts),
        image_indexes: Array1::from_vec(image_indexes),
        vertices_xy: pairs("vertices_xy", vertices)?,
        vertex_tangents_xy: pairs("vertex_tangents_xy", tangents)?,
        vertex_sides_left_right,
        labels,
    };
    check_edge_vertex_count(&edges, vertex_count).map_err(SfmrError::InvalidFormat)?;
    validate_edge_annotations(
        &edges,
        camera_indexes.as_slice().expect("read in standard layout"),
        cameras,
    )
    .map_err(SfmrError::InvalidFormat)?;

    Ok(Some(edges))
}

/// Refuse edges whose `vertex_counts` do not sum to the `edge_vertex_count`
/// their metadata states, which the per-vertex entries are named with.
pub(crate) fn check_edge_vertex_count(
    edges: &EdgeAnnotationsData,
    edge_vertex_count: u32,
) -> Result<(), String> {
    let sum: u64 = edges.vertex_counts.iter().map(|&c| u64::from(c)).sum();
    if sum != u64::from(edge_vertex_count) {
        return Err(format!(
            "annotations/edge/vertex_counts sums to {sum}, and \
             annotations/edge/metadata.json.zst gives edge_vertex_count as {edge_vertex_count}"
        ));
    }
    Ok(())
}
