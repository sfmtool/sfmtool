// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `.sfmr` file integrity verification.
//!
//! Each section helper checks its own digest and local constraints. The entry
//! point controls diagnostic order and folds section digests in content-identity
//! order. The derived data is verified but excluded from that fold.

use std::io::{Read, Seek};
use std::path::Path;

use ndarray::Array2;
use xxhash_rust::xxh3::Xxh3;
use zip::ZipArchive;

use crate::annotations::{validate_edge_annotations, EdgeAnnotationsData};
use crate::entries::{self, ReadingColumn};
use crate::float16::float16_values;
use crate::image_readings::{f32_values, image_readings_presence_error};
use crate::measurements::{
    read_measurement_unit_legend, resolve_measurement_units, validate_distance_measurements,
    DistanceMeasurementsData,
};
use crate::observation_readings::{observation_reading_options, observation_readings_flagged};
use crate::types::*;
use sfmtool_archive_io::{format_hash, raw_to_f64, raw_to_u32, read_zst_entry};

/// Verify integrity of a `.sfmr` file using content hashes.
///
/// A `metadata.version` the readers refuse (below [`SFMR_OLDEST_READ_VERSION`],
/// 0 or newer than [`SFMR_FORMAT_VERSION`]) is reported as the one error, with
/// the readers' message, and nothing else is checked.
///
/// Returns `Ok((true, []))` if all hashes match, `Ok((false, errors))` with
/// details if verification fails. Returns `Err` for an I/O error and for an
/// entry it must read that is missing or does not decode, such as a
/// `content_hash.json` without `derived_xxh128`; a `metadata.json` the
/// readers refuse is reported in the list.
pub fn verify_sfmr(path: &Path) -> Result<(bool, Vec<String>), SfmrError> {
    let file = std::fs::File::open(path).map_err(|e| SfmrError::IoPath {
        operation: "Failed to open file",
        path: path.to_path_buf(),
        source: e,
    })?;
    let mut archive = zip::ZipArchive::new(file)?;
    let mut errors = Vec::new();

    // Read metadata before anything else so a version the readers refuse stops
    // without producing misleading diagnostics.
    let metadata_raw = read_zst_entry(&mut archive, entries::metadata())?;
    let metadata = match crate::read::parse_metadata(serde_json::from_slice(&metadata_raw)?, path) {
        Ok(metadata) => metadata,
        Err(e @ (SfmrError::VersionNoLongerRead { .. } | SfmrError::InvalidFormat(_))) => {
            return Ok((false, vec![e.to_string()]));
        }
        Err(e) => return Err(e),
    };

    // Read stored hashes
    let content_hash_bytes = read_zst_entry(&mut archive, entries::content_hash())?;
    let stored: ContentHash = serde_json::from_slice(&content_hash_bytes)?;

    match metadata.feature_source.as_str() {
        FEATURE_SOURCE_SIFT_FILES | FEATURE_SOURCE_EMBEDDED_PATCHES => {}
        other => errors.push(format!(
            "unknown feature_source {other:?} (expected {FEATURE_SOURCE_SIFT_FILES:?} \
             or {FEATURE_SOURCE_EMBEDDED_PATCHES:?})"
        )),
    }

    if let Err(e) = validate_world_space_unit(metadata.world_space_unit.as_deref()) {
        errors.push(e);
    }
    // `written.json` is outside every digest, but the readers require it.
    if archive.index_for_name(entries::written()).is_none() {
        errors.push(format!("{} is missing", entries::written()));
    }

    // The content identity folds only these sections, in canonical order.
    // The derived bytes are verified before images but excluded here.
    let mut section_digests = sfmtool_archive_io::SectionDigests::new();
    section_digests.push(verify_metadata_section(&metadata_raw, &stored, &mut errors));
    let (cameras_hash, cameras) =
        verify_cameras_section(&mut archive, &metadata, &stored, &mut errors)?;
    section_digests.push(cameras_hash);

    // An entry of a defined stem under a name other than the one the metadata
    // gives, which no section digest covers. Checked from the names before any
    // data entry is read, so that the only entry of a stem under another name
    // is reported by name rather than as the expected entry missing; a file
    // with one is reported and checked no further.
    let images_meta: serde_json::Value =
        serde_json::from_slice(&read_zst_entry(&mut archive, entries::images_metadata())?)?;
    let points3d_meta: serde_json::Value =
        serde_json::from_slice(&read_zst_entry(&mut archive, entries::points3d_metadata())?)?;
    let tracks_meta: serde_json::Value =
        serde_json::from_slice(&read_zst_entry(&mut archive, entries::tracks_metadata())?)
            .unwrap_or(serde_json::Value::Null);
    let names: Vec<String> = archive
        .file_names()
        .map(|n| n.map(|n| n.into_owned()))
        .collect::<Result<_, _>>()?;
    let context = crate::tied_entries::TiedEntryContext {
        metadata: &metadata,
        listed_adjustments: crate::tied_entries::listed_adjustments(&cameras),
        has_rigs_metadata: archive.index_for_name(entries::rigs_metadata()).is_some(),
        images_meta: &images_meta,
        points3d_meta: &points3d_meta,
        tracks_meta: &tracks_meta,
        section_counts: crate::tied_entries::SectionNameCounts::read(&mut archive),
    };
    let name_errors = context.misnamed_entry_errors(names.iter().map(String::as_str));
    if !name_errors.is_empty() {
        errors.extend(name_errors);
        return Ok((false, errors));
    }
    if archive.index_for_name(entries::rigs_metadata()).is_some() {
        section_digests.push(verify_rigs_section(&mut archive, &stored, &mut errors)?);
        section_digests.push(verify_frames_section(
            &mut archive,
            &metadata,
            &stored,
            &mut errors,
        )?);
    } else if crate::read::has_frames_entry(&archive)? {
        errors.push(
            "the frames/ section is present without a rigs/ section; the two must be \
             present together"
                .to_string(),
        );
    }
    verify_derived_section(&mut archive, &metadata, &stored, &mut errors)?;
    let (images_hash, camera_indexes_raw) =
        verify_images_section(&mut archive, &metadata, &stored, &cameras, &mut errors)?;
    section_digests.push(images_hash);
    let (points3d_hash, points) =
        verify_points3d_section(&mut archive, &metadata, &stored, &mut errors)?;
    section_digests.push(points3d_hash);
    let (tracks_hash, tracks) = verify_tracks_section(
        &mut archive,
        &metadata,
        &stored,
        &camera_indexes_raw,
        &cameras,
        &points,
        &mut errors,
    )?;
    section_digests.push(tracks_hash);
    if let Err(e) = check_patch_surface(&metadata, &points, &tracks) {
        errors.push(e);
    }
    if metadata.version < MEASUREMENTS_FORMAT_VERSION {
        if crate::read::has_measurements_entry(&archive)? {
            errors.push(format!(
                "version {} .sfmr file must not carry measurements/ entries (introduced in \
                 version {MEASUREMENTS_FORMAT_VERSION})",
                metadata.version
            ));
        }
        if stored.measurements_xxh128.is_some() {
            errors.push(format!(
                "version {} .sfmr file must not carry measurements_xxh128 (introduced in \
                 version {MEASUREMENTS_FORMAT_VERSION})",
                metadata.version
            ));
        }
    } else {
        // One hash over every kind's entries in lexicographic path order, so
        // the kinds are verified in the order of their directory names.
        let mut measurements_hasher = Xxh3::new();
        let distance_present = verify_distance_measurements(
            &mut archive,
            &metadata,
            &camera_indexes_raw,
            &cameras,
            &mut measurements_hasher,
            &mut errors,
        )?;
        if distance_present {
            let measurements_hash = measurements_hasher.digest128();
            match &stored.measurements_xxh128 {
                Some(stored_meas) => {
                    if &format_hash(measurements_hash) != stored_meas {
                        errors.push(format!(
                            "Measurements hash mismatch: computed {}, stored {}",
                            format_hash(measurements_hash),
                            stored_meas
                        ));
                    }
                }
                None => errors.push(
                    "content_hash.json.zst has no measurements_xxh128, but the measurements/ \
                     section is present"
                        .to_string(),
                ),
            }
            section_digests.push(measurements_hash);
        } else if stored.measurements_xxh128.is_some() {
            errors.push(
                "content_hash.json.zst sets measurements_xxh128, but the file has no \
                 measurements/ section (no kind of measurement)"
                    .to_string(),
            );
        }
    }

    if metadata.version < ANNOTATIONS_FORMAT_VERSION {
        if crate::read::has_annotations_entry(&archive)? {
            errors.push(format!(
                "version {} .sfmr file must not carry annotations/ entries (introduced in \
                 version {ANNOTATIONS_FORMAT_VERSION})",
                metadata.version
            ));
        }
        if stored.annotations_xxh128.is_some() {
            errors.push(format!(
                "version {} .sfmr file must not carry annotations_xxh128 (introduced in \
                 version {ANNOTATIONS_FORMAT_VERSION})",
                metadata.version
            ));
        }
    } else {
        // One hash over every kind's entries in lexicographic path order.
        let mut annotations_hasher = Xxh3::new();
        let edge_present = verify_edge_annotations(
            &mut archive,
            &metadata,
            &camera_indexes_raw,
            &cameras,
            &mut annotations_hasher,
            &mut errors,
        )?;
        if edge_present {
            let annotations_hash = annotations_hasher.digest128();
            match &stored.annotations_xxh128 {
                Some(stored_hash) => {
                    if &format_hash(annotations_hash) != stored_hash {
                        errors.push(format!(
                            "Annotations hash mismatch: computed {}, stored {}",
                            format_hash(annotations_hash),
                            stored_hash
                        ));
                    }
                }
                None => errors.push(
                    "content_hash.json.zst has no annotations_xxh128, but the annotations/ \
                     section is present"
                        .to_string(),
                ),
            }
            section_digests.push(annotations_hash);
        } else if stored.annotations_xxh128.is_some() {
            errors.push(
                "content_hash.json.zst sets annotations_xxh128, but the file has no \
                 annotations/ section (no kind of annotation)"
                    .to_string(),
            );
        }
    }

    if let Some(hash) =
        verify_colour_model_section(&mut archive, &metadata, &stored, &points, &mut errors)?
    {
        section_digests.push(hash);
    }

    // An entry its flag, feature_source or section says the file does not
    // hold, which no section digest above covered.
    errors.extend(context.stray_entry_errors(names.iter().map(String::as_str)));

    // === Overall content hash ===
    let content_hash_value = section_digests.finish();
    if format_hash(content_hash_value) != stored.content_xxh128 {
        errors.push(format!(
            "Overall content hash mismatch: computed {}, stored {}",
            format_hash(content_hash_value),
            stored.content_xxh128
        ));
    }

    Ok((errors.is_empty(), errors))
}

fn verify_metadata_section(
    metadata_raw: &[u8],
    stored: &ContentHash,
    errors: &mut Vec<String>,
) -> u128 {
    // === Metadata hash (raw bytes, not re-serialized) ===
    let metadata_hash = xxhash_rust::xxh3::xxh3_128(metadata_raw);
    if format_hash(metadata_hash) != stored.metadata_xxh128 {
        errors.push(format!(
            "Metadata hash mismatch: computed {}, stored {}",
            format_hash(metadata_hash),
            stored.metadata_xxh128
        ));
    }

    metadata_hash
}

fn verify_cameras_section<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    metadata: &SfmrMetadata,
    stored: &ContentHash,
    errors: &mut Vec<String>,
) -> Result<(u128, Vec<SfmrCamera>), SfmrError> {
    // === Cameras hash ===
    let cameras_raw = read_zst_entry(archive, entries::cameras_metadata())?;
    // Parsed for the embedded-patches keypoint bounds check and the per-image
    // adjustment rules below. A cameras entry that does not parse, such as one
    // with a `rolling_shutter_scanlines` value that is neither `ROWS` nor
    // `COLUMNS`, is reported and then checked as no cameras.
    let cameras: Vec<SfmrCamera> = match serde_json::from_slice(&cameras_raw) {
        Ok(cameras) => cameras,
        Err(e) => {
            errors.push(format!("cameras/metadata.json does not parse: {e}"));
            Vec::new()
        }
    };
    let cameras_hash = xxhash_rust::xxh3::xxh3_128(&cameras_raw);
    if format_hash(cameras_hash) != stored.cameras_xxh128 {
        errors.push(format!(
            "Cameras hash mismatch: computed {}, stored {}",
            format_hash(cameras_hash),
            stored.cameras_xxh128
        ));
    }
    // The models an older file stores another way are that version's own, so its
    // cameras are converted and then checked, as the reader does. The hash above
    // is over the bytes the file stores.
    let checked = if metadata.version < COLMAP_CAMERA_MODELS_FORMAT_VERSION {
        let mut converted = cameras.clone();
        convert_former_cameras(&mut converted).and_then(|()| validate_stored_cameras(&converted))
    } else {
        validate_stored_cameras(&cameras)
    };
    errors.extend(checked.err());

    Ok((cameras_hash, cameras))
}

fn verify_rigs_section<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    stored: &ContentHash,
    errors: &mut Vec<String>,
) -> Result<u128, SfmrError> {
    // === Rigs hash (optional, lexicographic path order) ===
    let mut rigs_hasher = Xxh3::new();

    // Read rigs metadata first to get sensor_count
    let rigs_meta_raw = read_zst_entry(archive, entries::rigs_metadata())?;
    let rigs_meta: RigsMetadata = serde_json::from_slice(&rigs_meta_raw)?;
    let sensor_count = rigs_meta.sensor_count;

    // rigs/metadata.json
    rigs_hasher.update(&rigs_meta_raw);
    // rigs/sensor_camera_indexes
    rigs_hasher.update(&read_zst_entry(
        archive,
        &entries::rigs_sensor_camera_indexes(sensor_count),
    )?);
    // rigs/sensor_quaternions_wxyz
    let quaternions_raw = read_zst_entry(
        archive,
        &entries::rigs_sensor_quaternions_wxyz(sensor_count),
    )?;
    rigs_hasher.update(&quaternions_raw);
    // rigs/sensor_translations_xyz
    let translations_raw = read_zst_entry(
        archive,
        &entries::rigs_sensor_translations_xyz(sensor_count),
    )?;
    rigs_hasher.update(&translations_raw);

    let rigs_hash = rigs_hasher.digest128();
    if let Some(stored_rigs) = &stored.rigs_xxh128 {
        if &format_hash(rigs_hash) != stored_rigs {
            errors.push(format!(
                "Rigs hash mismatch: computed {}, stored {}",
                format_hash(rigs_hash),
                stored_rigs
            ));
        }
    }

    // === Validate the sensor poses ===
    // The rules are the reader's and the writer's.
    let sensor_count = sensor_count as usize;
    let expected = [sensor_count * 32, sensor_count * 24];
    if [quaternions_raw.len(), translations_raw.len()] == expected {
        let quaternions =
            Array2::from_shape_vec((sensor_count, 4), raw_to_f64(&quaternions_raw).into_owned())
                .expect("the length was checked");
        let translations = Array2::from_shape_vec(
            (sensor_count, 3),
            raw_to_f64(&translations_raw).into_owned(),
        )
        .expect("the length was checked");
        errors.extend(
            rigs_meta
                .validate_sensor_quaternions(quaternions.view())
                .err(),
        );
        errors.extend(
            rigs_meta
                .validate_sensor_translations(translations.view())
                .err(),
        );
    } else {
        errors.push(format!(
            "rigs/sensor_quaternions_wxyz and rigs/sensor_translations_xyz hold {} and {} \
             bytes, not {} and {}",
            quaternions_raw.len(),
            translations_raw.len(),
            expected[0],
            expected[1]
        ));
    }

    Ok(rigs_hash)
}

fn verify_frames_section<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    metadata: &SfmrMetadata,
    stored: &ContentHash,
    errors: &mut Vec<String>,
) -> Result<u128, SfmrError> {
    // === Frames hash (lexicographic path order) ===
    let image_count = metadata.image_count as usize;
    let mut frames_hasher = Xxh3::new();

    let frames_meta_raw = read_zst_entry(archive, entries::frames_metadata())?;
    let frames_meta: FramesMetadata = serde_json::from_slice(&frames_meta_raw)?;
    let frame_count = frames_meta.frame_count;

    // frames/image_frame_indexes
    frames_hasher.update(&read_zst_entry(
        archive,
        &entries::frames_image_frame_indexes(image_count),
    )?);
    // frames/image_sensor_indexes
    frames_hasher.update(&read_zst_entry(
        archive,
        &entries::frames_image_sensor_indexes(image_count),
    )?);
    // frames/metadata.json
    frames_hasher.update(&frames_meta_raw);
    // frames/rig_indexes
    frames_hasher.update(&read_zst_entry(
        archive,
        &entries::frames_rig_indexes(frame_count),
    )?);

    let frames_hash = frames_hasher.digest128();
    if let Some(stored_frames) = &stored.frames_xxh128 {
        if &format_hash(frames_hash) != stored_frames {
            errors.push(format!(
                "Frames hash mismatch: computed {}, stored {}",
                format_hash(frames_hash),
                stored_frames
            ));
        }
    }
    Ok(frames_hash)
}

fn verify_derived_section<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    metadata: &SfmrMetadata,
    stored: &ContentHash,
    errors: &mut Vec<String>,
) -> Result<(), SfmrError> {
    // === Derived hash ===
    //
    // Checked like every other section digest, and not folded into
    // `content_xxh128` (see the writer).
    let image_count = metadata.image_count as usize;

    // Read depth_statistics first to get num_buckets
    let depth_stats_raw = read_zst_entry(archive, entries::depth_statistics())?;
    let depth_stats: DepthStatistics = serde_json::from_slice(&depth_stats_raw)?;
    let num_buckets = depth_stats.num_histogram_buckets;
    let histogram_raw = read_zst_entry(
        archive,
        &entries::observed_depth_histogram_counts(image_count, num_buckets),
    )?;

    let mut derived_hasher = Xxh3::new();
    derived_hasher.update(&depth_stats_raw);
    derived_hasher.update(&histogram_raw);
    let derived_hash = format_hash(derived_hasher.digest128());
    if derived_hash != stored.derived_xxh128 {
        errors.push(format!(
            "Derived section hash mismatch: computed {derived_hash}, stored {}",
            stored.derived_xxh128
        ));
    }

    Ok(())
}

fn verify_images_section<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    metadata: &SfmrMetadata,
    stored: &ContentHash,
    cameras: &[SfmrCamera],
    errors: &mut Vec<String>,
) -> Result<(u128, Vec<u8>), SfmrError> {
    // === Images hash (lexicographic path order) ===
    let image_count = metadata.image_count as usize;
    let is_embedded = metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES;
    let mut images_hasher = Xxh3::new();

    // The per-image adjustment columns are hashed
    // wherever the archive holds them, so a column that no camera's key
    // accounts for still reaches the digest and the rules below name it.
    let focal_name = entries::images_focal_adjustments(image_count);
    let principal_point_name = entries::images_principal_point_adjustments_xy(image_count);
    let radial_bspline_name = entries::images_radial_bspline_adjustments(image_count);
    let rolling_shutter_name = entries::images_rolling_shutter_rates_xyz(image_count);
    let mut listed = [false; 4];
    let mut names_ok = true;
    for (c, camera) in cameras.iter().enumerate() {
        match parse_per_image_adjustment_names(&camera.per_image_adjustments) {
            Ok(flags) => {
                for (l, f) in listed.iter_mut().zip(flags) {
                    *l |= f;
                }
            }
            Err(e) => {
                names_ok = false;
                errors.push(format!("camera {c}: {e}"));
            }
        }
    }
    let read_optional = |archive: &mut ZipArchive<R>, name: &str, listed: bool| {
        if listed || archive.index_for_name(name).is_some() {
            read_zst_entry(archive, name).map(Some)
        } else {
            Ok(None)
        }
    };
    // The image readings are hashed wherever the archive holds them, and only
    // there: the presence rule below reports one that is missing.
    let sharpness_name = entries::images_sharpness(image_count);
    let tensors_name = entries::images_gradient_structure_tensors_xx_yy_xy(image_count);

    // images/camera_indexes (captured for the keypoint bounds check below)
    let camera_indexes_raw = read_zst_entry(archive, &entries::images_camera_indexes(image_count))?;
    images_hasher.update(&camera_indexes_raw);
    // images/feature_tool_hashes (sift_files) or image_file_hashes
    // (embedded_patches) — same lexicographic slot, mirrors the writer.
    // images/focal_adjustments sorts between the two.
    // images/gradient_structure_tensors_xx_yy_xy sorts right after it.
    let focal_raw;
    let tensors_raw;
    if is_embedded {
        focal_raw = read_optional(archive, &focal_name, listed[0])?;
        if let Some(raw) = &focal_raw {
            images_hasher.update(raw);
        }
        tensors_raw = read_optional(archive, &tensors_name, false)?;
        if let Some(raw) = &tensors_raw {
            images_hasher.update(raw);
        }
        images_hasher.update(&read_zst_entry(
            archive,
            &entries::images_image_file_hashes(image_count),
        )?);
    } else {
        images_hasher.update(&read_zst_entry(
            archive,
            &entries::images_feature_tool_hashes(image_count),
        )?);
        focal_raw = read_optional(archive, &focal_name, listed[0])?;
        if let Some(raw) = &focal_raw {
            images_hasher.update(raw);
        }
        tensors_raw = read_optional(archive, &tensors_name, false)?;
        if let Some(raw) = &tensors_raw {
            images_hasher.update(raw);
        }
    }
    // images/metadata.json
    let images_meta_raw = read_zst_entry(archive, entries::images_metadata())?;
    images_hasher.update(&images_meta_raw);
    let images_meta: serde_json::Value = serde_json::from_slice(&images_meta_raw)?;
    let thumbnails_name = entries::images_thumbnails_y_x_rgb(image_count);
    let has_thumbnails = match crate::read::images_meta_has_thumbnails(&images_meta) {
        Ok(has_thumbnails) => has_thumbnails,
        Err(e) => {
            // Hash whatever is there, so the missing key is the one error.
            errors.push(e);
            archive.index_for_name(&thumbnails_name).is_some()
        }
    };
    // images/names.json
    let names_raw = read_zst_entry(archive, entries::images_names())?;
    images_hasher.update(&names_raw);
    let image_names: Vec<String> = serde_json::from_slice(&names_raw)?;
    if let Err(error) = sfmtool_archive_io::validate_image_names(&image_names) {
        errors.push(error);
    }
    if let Err(error) = sfmtool_archive_io::validate_unique_image_names(&image_names) {
        errors.push(error);
    }
    // images/principal_point_adjustments_xy (after names.json, before
    // quaternions_wxyz)
    let principal_point_raw = read_optional(archive, &principal_point_name, listed[1])?;
    if let Some(raw) = &principal_point_raw {
        images_hasher.update(raw);
    }
    // images/quaternions_wxyz
    images_hasher.update(&read_zst_entry(
        archive,
        &entries::images_quaternions_wxyz(image_count),
    )?);
    // images/radial_bspline_adjustments and images/rolling_shutter_rates_xyz
    // (after quaternions_wxyz, before sift_content_hashes)
    let radial_bspline_raw = read_optional(archive, &radial_bspline_name, listed[2])?;
    if let Some(raw) = &radial_bspline_raw {
        images_hasher.update(raw);
    }
    let rolling_shutter_raw = read_optional(archive, &rolling_shutter_name, listed[3])?;
    if let Some(raw) = &rolling_shutter_raw {
        images_hasher.update(raw);
    }
    // images/sharpness (after rolling_shutter_rates_xyz, before
    // sift_content_hashes)
    let sharpness_raw = read_optional(archive, &sharpness_name, false)?;
    if let Some(raw) = &sharpness_raw {
        images_hasher.update(raw);
    }
    // images/sift_content_hashes (sift_files only)
    if !is_embedded {
        images_hasher.update(&read_zst_entry(
            archive,
            &entries::images_sift_content_hashes(image_count),
        )?);
    }
    // images/thumbnails_y_x_rgb (optional)
    if has_thumbnails {
        images_hasher.update(&read_zst_entry(archive, &thumbnails_name)?);
    }
    // images/translations_xyz
    images_hasher.update(&read_zst_entry(
        archive,
        &entries::images_translations_xyz(image_count),
    )?);

    let images_hash = images_hasher.digest128();
    if format_hash(images_hash) != stored.images_xxh128 {
        errors.push(format!(
            "Images hash mismatch: computed {}, stored {}",
            format_hash(images_hash),
            stored.images_xxh128
        ));
    }

    // === Validate the camera of every image ===
    if let Err(e) = validate_camera_indexes(
        raw_to_u32(&camera_indexes_raw).as_ref(),
        metadata.camera_count as usize,
    ) {
        errors.push(e);
    }

    // === Validate the per-image adjustments ===
    // The rules are the reader's and the writer's.
    if names_ok {
        // A malformed key has been reported above, once.
        let to_f64 = |raw: &[u8]| -> Vec<f64> {
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .collect()
        };
        let check = (|| -> Result<(), String> {
            let focal = focal_raw.as_deref().map(|raw| {
                if raw.len() != image_count * 8 {
                    return Err(format!(
                        "images/focal_adjustments holds {} bytes, not {}",
                        raw.len(),
                        image_count * 8
                    ));
                }
                Ok(ndarray::Array1::from_vec(to_f64(raw)))
            });
            let rows = |raw: &Option<Vec<u8>>, name: &str, width: usize| {
                raw.as_deref()
                    .map(|raw| {
                        if raw.len() != image_count * width * 8 {
                            return Err(format!(
                                "images/{name} holds {} bytes, not {}",
                                raw.len(),
                                image_count * width * 8
                            ));
                        }
                        Ok(
                            ndarray::Array2::from_shape_vec((image_count, width), to_f64(raw))
                                .unwrap(),
                        )
                    })
                    .transpose()
            };
            let focal = focal.transpose()?;
            let principal_point = rows(&principal_point_raw, "principal_point_adjustments_xy", 2)?;
            let radial_bspline = rows(&radial_bspline_raw, "radial_bspline_adjustments", 2)?;
            let rolling_shutter = rows(&rolling_shutter_raw, "rolling_shutter_rates_xyz", 3)?;
            if camera_indexes_raw.len() != image_count * 4 {
                return Err(format!(
                    "images/camera_indexes holds {} bytes, not {}",
                    camera_indexes_raw.len(),
                    image_count * 4
                ));
            }
            validate_per_image_adjustments(
                cameras,
                raw_to_u32(&camera_indexes_raw).as_ref(),
                focal.as_ref(),
                principal_point.as_ref(),
                radial_bspline.as_ref(),
                rolling_shutter.as_ref(),
            )
        })();
        if let Err(e) = check {
            errors.push(e);
        }
    }

    // === Validate the image readings ===
    let image_to_gray = images_meta.get("image_to_gray");
    if let Some(e) = image_readings_presence_error([
        sharpness_raw.is_some(),
        tensors_raw.is_some(),
        image_to_gray.is_some(),
    ]) {
        errors.push(e);
    } else if let (Some(image_to_gray), Some(sharpness_raw), Some(tensors_raw)) =
        (image_to_gray, &sharpness_raw, &tensors_raw)
    {
        let check = (|| -> Result<(), String> {
            let sharpness = float16_values(sharpness_raw, &sharpness_name, image_count)?;
            let tensors = f32_values(tensors_raw, &tensors_name, image_count * 3)?;
            crate::validate_image_readings(
                &crate::ImageReadingColumns {
                    image_to_gray: image_to_gray.clone(),
                    sharpness: ndarray::Array1::from_vec(sharpness),
                    gradient_structure_tensors_xx_yy_xy: ndarray::Array2::from_shape_vec(
                        (image_count, 3),
                        tensors,
                    )
                    .expect("f32_values checked the length"),
                },
                image_count,
            )
        })();
        if let Err(e) = check {
            errors.push(e);
        }
    }

    Ok((images_hash, camera_indexes_raw))
}

/// What the points section tells the rest of the verification.
struct PointsVerified {
    /// Whether the section carries the patch frame, which is what says
    /// whether the tracks section has reference observations.
    has_uv_frames: bool,
    /// The patch surface's `R`, the raw height entry and the status entry
    /// resolved through its legend onto the canonical numbering, where the
    /// section flags the patch surface and holds the entries its keys name;
    /// the statuses are `None` where the legend does not resolve every code,
    /// which is reported where it is read.
    surface: Option<(usize, Vec<u8>, Option<Vec<u8>>)>,
    /// Whether `points3d/metadata.json` flags the patch surface, which says
    /// whether `tracks/metadata.json` states the visibility coding.
    surface_flagged: bool,
    /// Each point's `w`, where `positions_xyzw` holds `point_count` rows.
    w: Option<Vec<f64>>,
    /// The patch frame `u` and `v`, row-major, where the section carries it.
    frame: Option<(Vec<f32>, Vec<f32>)>,
    /// The bitmaps' `R`, where the section flags bitmaps.
    bitmap_resolution: Option<usize>,
}

/// What the tracks section tells the rest of the verification.
struct TracksVerified {
    /// The raw `point_indexes` entry.
    point_indexes_raw: Vec<u8>,
    /// The raw visibility entry, where the points section's patch surface
    /// calls for it.
    visibility_raw: Option<Vec<u8>>,
}

/// The rules of the patch surface ([`crate::patch_surface::validate_patch_surface`]),
/// checked on the raw entries; `Ok` for a file without one.
fn check_patch_surface(
    metadata: &SfmrMetadata,
    points: &PointsVerified,
    tracks: &TracksVerified,
) -> Result<(), String> {
    let (Some((r, heights_raw, Some(status_raw))), Some(bits_raw)) =
        (&points.surface, &tracks.visibility_raw)
    else {
        return Ok(());
    };
    let Some(w) = &points.w else {
        // Reported with the positions.
        return Ok(());
    };
    let (r, point_count) = (*r, metadata.point_count as usize);
    let observation_count = metadata.observation_count as usize;
    let row_bytes = crate::visibility_row_bytes(r).unwrap_or(0);
    let expect = |name: &str, got: usize, want: Option<usize>| match want {
        Some(want) if got == want => Ok(()),
        _ => Err(format!(
            "{name} holds {got} bytes, not the {} its name gives",
            want.map_or("number".to_string(), |w| w.to_string())
        )),
    };
    expect(
        "points3d/patch_height_codes_y_x",
        heights_raw.len(),
        r.checked_mul(r).and_then(|t| t.checked_mul(point_count)),
    )?;
    expect(
        "points3d/patch_surface_status",
        status_raw.len(),
        Some(point_count),
    )?;
    expect(
        "tracks/patch_visibility_y_x_bits",
        bits_raw.len(),
        row_bytes.checked_mul(observation_count),
    )?;
    if tracks.point_indexes_raw.len() != observation_count * 4 {
        return Err(format!(
            "tracks/point_indexes holds {} bytes, not {}",
            tracks.point_indexes_raw.len(),
            observation_count * 4
        ));
    }
    let surface = crate::PatchSurfaceColumns {
        resolution: r,
        height_codes_y_x: ndarray::Array3::from_shape_vec(
            (point_count, r, r),
            bytemuck::cast_slice::<u8, i8>(heights_raw).to_vec(),
        )
        .expect("length checked above"),
        visibility_y_x_bits: ndarray::Array2::from_shape_vec(
            (observation_count, row_bytes),
            bits_raw.clone(),
        )
        .expect("length checked above"),
        status: ndarray::Array1::from_vec(status_raw.clone()),
    };
    crate::patch_surface::validate_patch_surface(
        &surface,
        &crate::patch_surface::PatchSurfaceContext {
            w,
            frame: points
                .frame
                .as_ref()
                .map(|(u, v)| (u.as_slice(), v.as_slice())),
            point_indexes: raw_to_u32(&tracks.point_indexes_raw).as_ref(),
            bitmap_resolution: points.bitmap_resolution,
        },
    )
}

/// Returns the section hash and what the rest of the verification needs from
/// the section ([`PointsVerified`]).
fn verify_points3d_section<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    metadata: &SfmrMetadata,
    stored: &ContentHash,
    errors: &mut Vec<String>,
) -> Result<(u128, PointsVerified), SfmrError> {
    // === Points3D hash (lexicographic path order) ===
    // The optional per-point patch frame (`patch_*`) lives in this section.
    let point_count = metadata.point_count as usize;
    let image_count = metadata.image_count as usize;
    let points3d_meta_raw = read_zst_entry(archive, entries::points3d_metadata())?;
    let points3d_meta: serde_json::Value = serde_json::from_slice(&points3d_meta_raw)?;
    // Each optional column is flagged, `false` when the key is absent.
    let has_normals = points3d_meta
        .get("has_normals")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let has_normal_confidence = points3d_meta
        .get("has_normal_confidence")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let has_uv_frames = points3d_meta
        .get("has_uv_frames")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let has_patch_bitmaps = points3d_meta
        .get("has_patch_bitmaps")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let patch_bitmap_r = points3d_meta
        .get("patch_bitmap_resolution")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    // The patch surface's keys; keys that are refused are reported, and the
    // file is then checked as one without a patch surface. A file that flags
    // the surface stays flagged whatever its height coding and its status
    // legend hold: each is reported once, where it is read, and only the
    // checks that need it are skipped.
    let surface_keys = crate::patch_surface::patch_surface_keys(&points3d_meta, metadata.version)
        .unwrap_or_else(|e| {
            errors.push(e);
            crate::patch_surface::PatchSurfaceKeys {
                flagged: false,
                resolution: None,
            }
        });
    // The combinations the writer and reader refuse.
    errors.extend(
        OptionalPresence {
            embedded_patches: metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES,
            normals: has_normals,
            normal_confidence: has_normal_confidence,
            patch_frame: has_uv_frames,
            patch_bitmaps: has_patch_bitmaps,
            patch_surface: surface_keys.flagged,
        }
        .presence_violations(),
    );
    if surface_keys.flagged {
        errors.extend(crate::patch_surface::patch_height_coding_error(
            &points3d_meta,
        ));
    }
    let names: Vec<String> = archive
        .file_names()
        .map(|n| n.map(|n| n.into_owned()))
        .collect::<Result<_, _>>()?;
    let surface_entries_error = crate::patch_surface::patch_surface_entries_error(
        surface_keys,
        metadata.version,
        point_count,
        metadata.observation_count as usize,
        names.iter().map(String::as_str),
    );
    // The patch surface is checked further only where its entries are the
    // ones its keys name.
    let surface_resolution = surface_keys
        .resolution
        .filter(|_| surface_entries_error.is_none());
    if let Some(e) = surface_entries_error {
        errors.push(e);
    }
    // The per-point constraint triple is optional (default `false`), and the
    // three columns are flagged together. The flag also
    // promises the `point_constraint_names` legend the codes index; a file that
    // sets the flag without a readable legend says nothing about its own column,
    // which is an error rather than a reason to guess a numbering.
    let has_point_constraints = points3d_meta
        .get("has_point_constraints")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let point_constraint_legend = if has_point_constraints {
        match read_point_constraint_legend(&points3d_meta) {
            Ok(legend) => Some(legend),
            Err(e) => {
                errors.push(e);
                None
            }
        }
    } else {
        None
    };

    let mut points3d_hasher = Xxh3::new();

    // points3d/colors_rgb
    points3d_hasher.update(&read_zst_entry(
        archive,
        &entries::points3d_colors_rgb(point_count),
    )?);
    // points3d/constraint_distances and points3d/constraint_reference_images
    // (optional; sort after colors_rgb, before metadata.json)
    let (distances_raw, reference_images_raw) = if has_point_constraints {
        let distances = read_zst_entry(
            archive,
            &entries::points3d_constraint_distances(point_count),
        )?;
        points3d_hasher.update(&distances);
        let reference_images = read_zst_entry(
            archive,
            &entries::points3d_constraint_reference_images(point_count),
        )?;
        points3d_hasher.update(&reference_images);
        (Some(distances), Some(reference_images))
    } else {
        (None, None)
    };
    // points3d/metadata.json
    points3d_hasher.update(&points3d_meta_raw);
    // points3d/normal_confidence (optional; sorts before normals_xyz)
    if has_normal_confidence {
        points3d_hasher.update(&read_zst_entry(
            archive,
            &entries::points3d_normal_confidence(point_count),
        )?);
    }
    // points3d/normals_xyz (optional). With the patch frame, only the normals
    // the frame does not give are stored, in points3d/underived_normals_xyz
    // (sorts last).
    let derives_normals = has_normals && has_uv_frames;
    if has_normals && !derives_normals {
        let normals_name = entries::points3d_normals(point_count);
        if archive.index_for_name(&normals_name).is_some() {
            points3d_hasher.update(&read_zst_entry(archive, &normals_name)?);
        } else {
            errors.push(format!(
                "points3d/metadata.json sets has_normals, and the file holds no {normals_name}"
            ));
        }
    }
    // Optional patch frame, in lexicographic order: bitmaps, the patch
    // surface's heights and status, u, v.
    if has_uv_frames && has_patch_bitmaps {
        points3d_hasher.update(&read_zst_entry(
            archive,
            &entries::points3d_patch_bitmaps_y_x_rgba(point_count, patch_bitmap_r),
        )?);
    }
    let surface = match surface_resolution {
        Some(r) => {
            let raw = read_zst_entry(
                archive,
                &entries::points3d_patch_height_codes_y_x(point_count, r),
            )?;
            points3d_hasher.update(&raw);
            let status = read_zst_entry(
                archive,
                &entries::points3d_patch_surface_status(point_count),
            )?;
            points3d_hasher.update(&status);
            match crate::patch_surface::read_patch_surface_status_legend(&points3d_meta).and_then(
                |legend| crate::patch_surface::resolve_patch_surface_status(&status, &legend),
            ) {
                Ok(status) => Some((r, raw, Some(status))),
                // Reported here; the rows are not checked against codes that
                // say nothing, and the rest of the surface is read as usual.
                Err(e) => {
                    errors.push(e);
                    Some((r, raw, None))
                }
            }
        }
        None => None,
    };
    let frame_raw = if has_uv_frames {
        let u = read_zst_entry(archive, &entries::points3d_patch_u_halfvec_xyz(point_count))?;
        points3d_hasher.update(&u);
        let v = read_zst_entry(archive, &entries::points3d_patch_v_halfvec_xyz(point_count))?;
        points3d_hasher.update(&v);
        Some((u, v))
    } else {
        None
    };
    // points3d/point_constraints (optional; sorts after the patch frame,
    // before positions_xyzw)
    let constraints_raw = if has_point_constraints {
        let raw = read_zst_entry(archive, &entries::points3d_point_constraints(point_count))?;
        points3d_hasher.update(&raw);
        Some(raw)
    } else {
        None
    };
    // points3d/positions_xyzw
    let positions_name = entries::points3d_positions(point_count);
    let positions_raw = read_zst_entry(archive, &positions_name)?;
    points3d_hasher.update(&positions_raw);
    // points3d/reprojection_errors
    points3d_hasher.update(&read_zst_entry(
        archive,
        &entries::points3d_reprojection_errors(point_count),
    )?);
    // points3d/underived_normals_xyz (with normals and the patch frame; sorts
    // last), present exactly when some finite point's normal is
    // not given by its frame.
    let underived = match (&frame_raw, derives_normals) {
        (Some((u_raw, v_raw)), true) => {
            let floats = |raw: &[u8]| -> Vec<f32> {
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            };
            let w: Vec<f64> = positions_raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| f64::from_le_bytes(*b))
                .skip(3)
                .step_by(4)
                .collect();
            let (u, v) = (floats(u_raw), floats(v_raw));
            let p = point_count;
            if w.len() == p && u.len() == 3 * p && v.len() == 3 * p {
                Some(
                    crate::patch_normals::PatchFrameRows {
                        w: &w,
                        u: &u,
                        v: &v,
                    }
                    .underived()
                    .len(),
                )
            } else {
                errors.push(format!(
                    "the patch frame or the positions do not hold {point_count} rows, so the \
                     points whose normals are stored cannot be told"
                ));
                None
            }
        }
        _ => None,
    };
    if derives_normals && underived.is_none() {
        // Reported above.
    } else if let Some(e) =
        crate::patch_normals::normals_entries_error(underived, names.iter().map(String::as_str))
    {
        errors.push(e);
    } else if let Some(k) = underived.filter(|&k| k > 0) {
        let raw = read_zst_entry(archive, &entries::points3d_underived_normals(k))?;
        if raw.len() != k * 12 {
            errors.push(format!(
                "points3d/underived_normals_xyz holds {} bytes, not {}",
                raw.len(),
                k * 12
            ));
        }
        points3d_hasher.update(&raw);
    }

    let points3d_hash = points3d_hasher.digest128();
    if format_hash(points3d_hash) != stored.points3d_xxh128 {
        errors.push(format!(
            "Points3D hash mismatch: computed {}, stored {}",
            format_hash(points3d_hash),
            stored.points3d_xxh128
        ));
    }

    // === Validate homogeneous positions ===
    // No coordinate may be NaN/infinite; a w=0 row must be a non-zero
    // direction; and the count of w=0 rows must match infinity_point_count.
    if point_count > 0 {
        if positions_raw.len() == point_count * 32 {
            let read_f64 = |off: usize| -> f64 {
                f64::from_le_bytes(positions_raw[off..off + 8].try_into().unwrap())
            };
            let mut infinity_count = 0u32;
            for i in 0..point_count {
                let base = i * 32;
                let x = read_f64(base);
                let y = read_f64(base + 8);
                let z = read_f64(base + 16);
                let w = read_f64(base + 24);
                if !x.is_finite() || !y.is_finite() || !z.is_finite() || !w.is_finite() {
                    errors.push(format!(
                        "positions_xyzw row {i} contains a NaN or infinite value"
                    ));
                } else if w == 0.0 {
                    infinity_count += 1;
                    if x == 0.0 && y == 0.0 && z == 0.0 {
                        errors.push(format!(
                            "positions_xyzw row {i} has w=0 but a zero direction"
                        ));
                    }
                }
            }
            if infinity_count != metadata.infinity_point_count {
                errors.push(format!(
                    "infinity_point_count ({}) != number of w=0 points ({infinity_count})",
                    metadata.infinity_point_count
                ));
            }
        } else {
            errors.push(format!(
                "positions_xyzw byte length {} != point_count {point_count} * 32",
                positions_raw.len()
            ));
        }
    }

    // === Validate the per-point constraint triple ===
    // The rules are the reader's and the writer's, stated once in
    // `validate_point_constraints`; here they are re-read straight off the
    // archive bytes, positions included, so a hand-edited file is caught.
    if let (Some(constraints), Some(legend), Some(distances), Some(reference_images)) = (
        &constraints_raw,
        &point_constraint_legend,
        &distances_raw,
        &reference_images_raw,
    ) {
        let expect = |name: &str, got: usize, row: usize| {
            (got == point_count * row).then_some(()).ok_or(format!(
                "points3d/{name} byte length {got} != point_count {point_count} * {row}"
            ))
        };
        let check = expect("point_constraints", constraints.len(), 1)
            .and(expect("constraint_distances", distances.len(), 8))
            .and(expect(
                "constraint_reference_images",
                reference_images.len(),
                4,
            ))
            .and(expect("positions_xyzw", positions_raw.len(), 32))
            .and_then(|()| {
                let floats: Vec<f64> = positions_raw
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| f64::from_le_bytes(*b))
                    .collect();
                let positions = ndarray::Array2::from_shape_vec((point_count, 4), floats).unwrap();
                let distances: Vec<f64> = distances
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|b| f64::from_le_bytes(*b))
                    .collect();
                let resolved = resolve_point_constraints(constraints, legend)?;
                validate_point_constraints(
                    Some(&resolved),
                    Some(&distances),
                    Some(raw_to_u32(reference_images).as_ref()),
                    &positions,
                    point_count,
                    image_count,
                )
            });
        if let Err(e) = check {
            errors.push(e);
        }
    }

    let floats = |raw: &[u8]| -> Vec<f32> {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    let w = (positions_raw.len() == point_count * 32).then(|| {
        positions_raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .skip(3)
            .step_by(4)
            .collect()
    });
    Ok((
        points3d_hash,
        PointsVerified {
            has_uv_frames,
            surface,
            surface_flagged: surface_keys.flagged,
            w,
            frame: frame_raw.map(|(u, v)| (floats(&u), floats(&v))),
            bitmap_resolution: has_patch_bitmaps.then_some(patch_bitmap_r as usize),
        },
    ))
}

fn verify_tracks_section<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    metadata: &SfmrMetadata,
    stored: &ContentHash,
    camera_indexes_raw: &[u8],
    cameras: &[SfmrCamera],
    points: &PointsVerified,
    errors: &mut Vec<String>,
) -> Result<(u128, TracksVerified), SfmrError> {
    // Whether the points section carries the patch frame, which says whether
    // there are reference observations, and the patch surface's `R`, which
    // says whether there are visibility bits.
    let has_uv_frames = points.has_uv_frames;
    let patch_surface_resolution = points.surface.as_ref().map(|(r, _, _)| *r);
    // === Tracks hash (lexicographic path order) ===
    let point_count = metadata.point_count as usize;
    let observation_count = metadata.observation_count as usize;
    let is_embedded = metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES;
    let mut tracks_hasher = Xxh3::new();

    // tracks/metadata.json is read ahead of the section — its `has_*` flags say
    // which optional columns the archive carries — but fed to the hasher below in
    // its own lexicographic slot, after `keypoints_xy`.
    let tracks_meta_raw = read_zst_entry(archive, entries::tracks_metadata())?;
    let tracks_meta: serde_json::Value =
        serde_json::from_slice(&tracks_meta_raw).unwrap_or(serde_json::Value::Null);
    if let Some(e) = crate::patch_surface::patch_visibility_coding_error(
        &tracks_meta,
        points.surface_flagged,
        metadata.version,
    ) {
        errors.push(e);
    }
    // The inline keypoint column is every observation's pixel, in either mode.
    // Only a `sift_files` file older than `SIFT_FILES_KEYPOINTS_FORMAT_VERSION`
    // may lack it, and `has_keypoints_xy` is what says whether the entry exists;
    // a newer `sift_files` file that does not set it is reported below.
    let has_keypoints_xy = is_embedded
        || tracks_meta
            .get("has_keypoints_xy")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
    // Per-observation confidence is optional (default `false`).
    let has_observation_confidence = tracks_meta
        .get("has_observation_confidence")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // The observation-reading columns (optional, present together), hashed
    // each in its lexicographic slot; the flags column is checked for 0 or 1.
    let has_observation_readings = observation_readings_flagged(&tracks_meta);
    if has_observation_readings {
        if let Err(e) = observation_reading_options(&tracks_meta) {
            errors.push(e);
        }
    }
    let hash_readings = |archive: &mut ZipArchive<R>,
                         columns: &[ReadingColumn],
                         hasher: &mut Xxh3,
                         errors: &mut Vec<String>|
     -> Result<(), SfmrError> {
        if !has_observation_readings {
            return Ok(());
        }
        for &column in columns {
            let name = column.entry(observation_count);
            let raw = read_zst_entry(archive, &name)?;
            let element = column.element_size();
            if raw.len() != observation_count * column.width() * element {
                errors.push(format!(
                    "tracks/{} holds {} bytes, not {}",
                    column.stored_stem(),
                    raw.len(),
                    observation_count * column.width() * element
                ));
            } else if column == ReadingColumn::EllipseAxesIsAtLeast && raw.iter().any(|&f| f > 1) {
                errors.push(format!(
                    "tracks/{} holds a value other than 0 or 1",
                    column.stem()
                ));
            }
            hasher.update(&raw);
        }
        Ok(())
    };
    // tracks/blur_matched_bitmap_zncc_deficit (sorts first)
    hash_readings(
        archive,
        &[ReadingColumn::BlurMatchedBitmapZncc],
        &mut tracks_hasher,
        errors,
    )?;

    // tracks/feature_indexes (sift_files only; sorts before image_indexes)
    if !is_embedded {
        tracks_hasher.update(&read_zst_entry(
            archive,
            &entries::tracks_feature_indexes(observation_count),
        )?);
    }
    // tracks/image_indexes
    let track_image_indexes_raw =
        read_zst_entry(archive, &entries::tracks_image_indexes(observation_count))?;
    tracks_hasher.update(&track_image_indexes_raw);
    // tracks/keypoints_xy (absent only from a version 16 sift_files file;
    // sorts after image_indexes)
    let keypoints_raw = if has_keypoints_xy {
        let raw = read_zst_entry(archive, &entries::tracks_keypoints_xy(observation_count))?;
        tracks_hasher.update(&raw);
        Some(raw)
    } else {
        None
    };
    // tracks/metadata.json
    tracks_hasher.update(&tracks_meta_raw);
    // tracks/observation_confidence (optional; sorts after metadata.json,
    // before observation_counts)
    if has_observation_confidence {
        tracks_hasher.update(&read_zst_entry(
            archive,
            &entries::tracks_observation_confidence(observation_count),
        )?);
    }
    // tracks/observation_counts
    let track_obs_counts_raw =
        read_zst_entry(archive, &entries::tracks_observation_counts(point_count))?;
    tracks_hasher.update(&track_obs_counts_raw);
    // tracks/patch_visibility_y_x_bits (with the patch surface; after
    // observation_counts, before plain_bitmap_zncc_deficit)
    let visibility_raw = match patch_surface_resolution {
        Some(r) => {
            let row_bytes = crate::visibility_row_bytes(r).unwrap_or(0);
            let raw = read_zst_entry(
                archive,
                &entries::tracks_patch_visibility_y_x_bits(observation_count, row_bytes),
            )?;
            tracks_hasher.update(&raw);
            Some(raw)
        }
        None => None,
    };
    // tracks/plain_bitmap_zncc_deficit (after observation_counts, before
    // point_indexes)
    hash_readings(
        archive,
        &[ReadingColumn::PlainBitmapZncc],
        &mut tracks_hasher,
        errors,
    )?;
    // tracks/point_indexes
    let point_indexes_name = entries::tracks_point_indexes(observation_count);
    let track_point_indexes_raw = read_zst_entry(archive, &point_indexes_name)?;
    tracks_hasher.update(&track_point_indexes_raw);
    // tracks/reference_observations (present exactly with the patch frame;
    // sorts after point_indexes)
    let reference_raw = if has_uv_frames {
        let raw = read_zst_entry(
            archive,
            &entries::tracks_reference_observations(point_count),
        )?;
        tracks_hasher.update(&raw);
        Some(raw)
    } else {
        None
    };
    // tracks/zncc_self_similarity_* (sort last)
    hash_readings(
        archive,
        &ReadingColumn::ALL[2..],
        &mut tracks_hasher,
        errors,
    )?;

    let tracks_hash = tracks_hasher.digest128();
    if format_hash(tracks_hash) != stored.tracks_xxh128 {
        errors.push(format!(
            "Tracks hash mismatch: computed {}, stored {}",
            format_hash(tracks_hash),
            stored.tracks_xxh128
        ));
    }

    // === Validate track sorting ===
    let mut in_order = true;
    if observation_count > 1 {
        let p3d_idxs = raw_to_u32(&track_point_indexes_raw);
        let img_idxs = raw_to_u32(&track_image_indexes_raw);
        for i in 0..observation_count - 1 {
            if p3d_idxs[i] > p3d_idxs[i + 1]
                || (p3d_idxs[i] == p3d_idxs[i + 1] && img_idxs[i] > img_idxs[i + 1])
            {
                errors.push(format!(
                    "Tracks not sorted lexicographically by (point_indexes, image_indexes) at index {i}"
                ));
                in_order = false;
                break;
            }
        }
    }

    // === Validate observation_counts ===
    if point_count > 0 {
        let obs_counts = raw_to_u32(&track_obs_counts_raw);
        let obs_sum: u64 = obs_counts.iter().map(|&c| c as u64).sum();
        if obs_sum != observation_count as u64 {
            errors.push(format!(
                "Sum of observation_counts ({obs_sum}) != observation_count ({observation_count})"
            ));
        }
        if obs_counts.iter().any(|&c| c < 1) {
            errors.push("observation_counts contains values < 1".into());
        }
        // Rows out of order and a sum that is off are reported above.
        if in_order && obs_sum == observation_count as u64 {
            if let Err(e) = validate_track_points(
                raw_to_u32(&track_point_indexes_raw).iter().copied(),
                &obs_counts,
            ) {
                errors.push(e);
            }
        }
        if let Some(raw) = &reference_raw {
            let size = std::mem::size_of::<i32>();
            if raw.len() != point_count * size {
                errors.push(format!(
                    "tracks/reference_observations holds {} bytes, expected {}",
                    raw.len(),
                    point_count * size
                ));
            } else {
                let values: Vec<i32> = raw
                    .chunks_exact(size)
                    .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                if let Err(e) = validate_reference_observations(&values, &obs_counts) {
                    errors.push(e);
                }
            }
        }
    } else if observation_count > 0 {
        errors.push(format!(
            "{observation_count} track rows for 0 points: every row must name a point"
        ));
    }

    // === Validate feature_source vs tracks-metadata flags ===
    // `has_feature_indexes` is true exactly for a `sift_files` file.
    // `has_keypoints_xy` is a presence flag rather than a mode flag: an
    // `embedded_patches` file must set it (the column is its coordinate), and so
    // must a `sift_files` file of `SIFT_FILES_KEYPOINTS_FORMAT_VERSION` or later;
    // an older `sift_files` file sets it only when it carries the column. Only
    // enforced when the flags are present, except that a newer `sift_files`
    // file without the flag is reported too.
    if let Some(hfi) = tracks_meta
        .get("has_feature_indexes")
        .and_then(|v| v.as_bool())
    {
        if hfi == is_embedded {
            errors.push(format!(
                "tracks/metadata.json has_feature_indexes={hfi} contradicts \
                 feature_source (embedded={is_embedded})"
            ));
        }
    }
    if let Some(hk) = tracks_meta
        .get("has_keypoints_xy")
        .and_then(|v| v.as_bool())
    {
        if is_embedded && !hk {
            errors.push(
                "tracks/metadata.json has_keypoints_xy=false contradicts \
                 feature_source \"embedded_patches\", whose keypoints_xy is the \
                 observation coordinate"
                    .to_string(),
            );
        }
    }
    if !is_embedded && !has_keypoints_xy && metadata.version >= SIFT_FILES_KEYPOINTS_FORMAT_VERSION
    {
        errors.push(format!(
            "a version {} sift_files file must carry tracks/keypoints_xy, and \
             tracks/metadata.json does not set has_keypoints_xy",
            metadata.version
        ));
    }

    // === Validate the inline keypoints (finite + within image bounds) ===
    // Each keypoint row is two little-endian f32s (u, v).
    const KEYPOINT_ROW_BYTES: usize = 2 * std::mem::size_of::<f32>();
    if let Some(kp_raw) = &keypoints_raw {
        if kp_raw.len() == observation_count * KEYPOINT_ROW_BYTES {
            let floats: Vec<f32> = kp_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let kp = ndarray::Array2::from_shape_vec((observation_count, 2), floats).unwrap();
            let img_idx = raw_to_u32(&track_image_indexes_raw);
            let cam_idx = raw_to_u32(camera_indexes_raw);
            if let Err(e) = validate_keypoints(&kp, img_idx.as_ref(), cam_idx.as_ref(), cameras) {
                errors.push(e);
            }
        } else {
            errors.push(format!(
                "keypoints_xy byte length {} != observation_count {observation_count} * \
                 {KEYPOINT_ROW_BYTES}",
                kp_raw.len()
            ));
        }
    }

    Ok((
        tracks_hash,
        TracksVerified {
            point_indexes_raw: track_point_indexes_raw,
            visibility_raw,
        },
    ))
}

/// Verify the `colour_model/` section: its hash over its entries in
/// lexicographic path order (eight in every version that has the section,
/// three more from [`COLOUR_RESPONSE_FORMAT_VERSION`] on and two more from
/// [`VIEW_DIRECTION_TERM_FORMAT_VERSION`] on), and the rules
/// [`crate::validate_colour_model`] and
/// [`crate::validate_view_direction_terms`] check, the latter against
/// `points`.
/// Returns the section hash, or `None` for a file older than
/// [`COLOUR_MODEL_FORMAT_VERSION`], which holds no section, and for a file
/// whose section cannot be read, which is reported.
fn verify_colour_model_section<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    metadata: &SfmrMetadata,
    stored: &ContentHash,
    points: &PointsVerified,
    errors: &mut Vec<String>,
) -> Result<Option<u128>, SfmrError> {
    if metadata.version < COLOUR_MODEL_FORMAT_VERSION {
        if crate::read::has_entry_under(archive, entries::colour_model_section_prefix())? {
            errors.push(format!(
                "version {} .sfmr file must not carry colour_model/ entries (introduced in \
                 version {COLOUR_MODEL_FORMAT_VERSION})",
                metadata.version
            ));
        }
        if stored.colour_model_xxh128.is_some() {
            errors.push(format!(
                "version {} .sfmr file must not carry colour_model_xxh128 (introduced in \
                 version {COLOUR_MODEL_FORMAT_VERSION})",
                metadata.version
            ));
        }
        return Ok(None);
    }
    let n = metadata.image_count as usize;
    let c = metadata.camera_count as usize;
    let with_response = metadata.version >= COLOUR_RESPONSE_FORMAT_VERSION;
    // The response entries sort ahead of the others; `raw` holds the others
    // from `first` on, so their places do not depend on the version.
    let mut names: Vec<String> = Vec::new();
    if with_response {
        names.extend(entries::colour_model_camera_response_entries(c));
    } else if crate::read::has_entry_under(archive, entries::colour_model_camera_response_prefix())?
    {
        errors.push(format!(
            "version {} .sfmr file must not carry colour_model/camera_response_ entries \
             (introduced in version {COLOUR_RESPONSE_FORMAT_VERSION})",
            metadata.version
        ));
    }
    let first = names.len();
    names.extend(entries::colour_model_entries(n, c));
    let first_term = names.len();
    let p = metadata.point_count as usize;
    let with_terms = metadata.version >= VIEW_DIRECTION_TERM_FORMAT_VERSION;
    if with_terms {
        names.extend(entries::colour_model_point_view_direction_entries(p));
    } else if crate::read::has_entry_under(
        archive,
        entries::colour_model_point_view_direction_prefix(),
    )? {
        errors.push(format!(
            "version {} .sfmr file must not carry colour_model/point_view_direction_ entries \
             (introduced in version {VIEW_DIRECTION_TERM_FORMAT_VERSION})",
            metadata.version
        ));
    }
    if let Some((at, missing)) = names
        .iter()
        .enumerate()
        .find(|(_, name)| archive.index_for_name(name).is_none())
    {
        errors.push(crate::read::missing_colour_model_entry(
            missing,
            if at < first {
                COLOUR_RESPONSE_FORMAT_VERSION
            } else if at < first_term {
                COLOUR_MODEL_FORMAT_VERSION
            } else {
                VIEW_DIRECTION_TERM_FORMAT_VERSION
            },
        ));
        return Ok(None);
    }
    let mut hasher = Xxh3::new();
    let mut raw = Vec::with_capacity(names.len());
    for name in &names {
        let bytes = read_zst_entry(archive, name)?;
        hasher.update(&bytes);
        raw.push(bytes);
    }
    let hash = hasher.digest128();
    match &stored.colour_model_xxh128 {
        Some(stored_hash) if &format_hash(hash) != stored_hash => errors.push(format!(
            "Colour model hash mismatch: computed {}, stored {stored_hash}",
            format_hash(hash)
        )),
        Some(_) => {}
        None => errors.push(
            "content_hash.json.zst has no colour_model_xxh128, which every file of version 19 \
             or later carries"
                .to_string(),
        ),
    }

    let check = (|| -> Result<(), String> {
        let (raw, term_raw) = raw.split_at(first_term);
        let (names, term_names) = names.split_at(first_term);
        let (response_raw, raw) = raw.split_at(first);
        let (response_names, names) = names.split_at(first);
        let meta: serde_json::Value = serde_json::from_slice(&raw[7])
            .map_err(|e| format!("colour_model/metadata.json does not parse: {e}"))?;
        let parsed =
            crate::colour_model::parse_colour_model_metadata(&meta, n, c, metadata.version)?;
        if raw[6].len() != n {
            return Err(format!(
                "{} holds {} bytes, not {n}",
                names[6],
                raw[6].len()
            ));
        }
        let status = crate::colour_model::resolve_status("image_status", &raw[6], &parsed.legend)?;
        let shape = |e: ndarray::ShapeError| e.to_string();
        let columns = crate::ColourModelColumns {
            camera_response_q2: ndarray::Array1::zeros(0),
            camera_response_covered_levels: ndarray::Array1::zeros(0),
            camera_response_status: ndarray::Array1::zeros(0),
            camera_vignetting_covered_radii: ndarray::Array1::from_vec(f32_values(
                &raw[0], &names[0], c,
            )?),
            camera_vignetting_rgb_r2_r4_r6: ndarray::Array3::from_shape_vec(
                (c, 3, 3),
                f32_values(&raw[1], &names[1], c * 9)?,
            )
            .map_err(shape)?,
            image_channel_offset_standard_errors: ndarray::Array1::from_vec(f32_values(
                &raw[2], &names[2], n,
            )?),
            image_channel_offsets_rgb: ndarray::Array2::from_shape_vec(
                (n, 3),
                f32_values(&raw[3], &names[3], n * 3)?,
            )
            .map_err(shape)?,
            image_exposure_offset_standard_errors: ndarray::Array1::from_vec(f32_values(
                &raw[4], &names[4], n,
            )?),
            image_exposure_offsets: ndarray::Array1::from_vec(f32_values(&raw[5], &names[5], n)?),
            image_status: ndarray::Array1::from_vec(status),
            calibration: parsed.calibration,
        };
        let columns = if with_response {
            if response_raw[2].len() != c {
                return Err(format!(
                    "{} holds {} bytes, not {c}",
                    response_names[2],
                    response_raw[2].len()
                ));
            }
            crate::ColourModelColumns {
                camera_response_covered_levels: ndarray::Array1::from_vec(f32_values(
                    &response_raw[0],
                    &response_names[0],
                    c,
                )?),
                camera_response_q2: ndarray::Array1::from_vec(f32_values(
                    &response_raw[1],
                    &response_names[1],
                    c,
                )?),
                camera_response_status: ndarray::Array1::from_vec(
                    crate::colour_model::resolve_status(
                        "camera_response_status",
                        &response_raw[2],
                        &parsed.response_legend,
                    )?,
                ),
                ..columns
            }
        } else {
            columns.with_identity_response()
        };
        crate::validate_colour_model(&columns, n, c)?;
        // Points whose positions could not be read are reported there.
        let Some(w) = points.w.as_ref().filter(|_| with_terms) else {
            return Ok(());
        };
        if term_raw[1].len() != p {
            return Err(format!(
                "{} holds {} bytes, not {p}",
                term_names[1],
                term_raw[1].len()
            ));
        }
        let terms = crate::ViewDirectionTermColumns {
            coefficients: ndarray::Array2::from_shape_vec(
                (p, 3),
                float16_values(&term_raw[0], &term_names[0], p * 3)?,
            )
            .map_err(shape)?,
            status: ndarray::Array1::from_vec(crate::colour_model::resolve_status(
                "point_view_direction_status",
                &term_raw[1],
                &parsed.view_direction_legend,
            )?),
        };
        crate::validate_view_direction_terms(
            &terms,
            &crate::ViewDirectionTermContext {
                w,
                frame: (points.frame.as_ref()).map(|(u, v)| (u.as_slice(), v.as_slice())),
            },
            (columns.calibration.as_ref()).and_then(|c| c.view_direction_term.as_ref()),
        )
    })();
    if let Err(e) = check {
        errors.push(e);
    }
    Ok(Some(hash))
}

/// Verify the distance kind of the `measurements/` section, feeding its
/// entries to `measurements_hasher` in lexicographic path order. Returns
/// whether the kind is present (its `metadata.json` is).
fn verify_distance_measurements<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    metadata: &SfmrMetadata,
    camera_indexes_raw: &[u8],
    cameras: &[SfmrCamera],
    measurements_hasher: &mut Xxh3,
    errors: &mut Vec<String>,
) -> Result<bool, SfmrError> {
    if archive
        .index_for_name(entries::distance_measurements_metadata())
        .is_none()
    {
        if crate::read::has_entry_under(archive, entries::distance_measurements_prefix())? {
            errors.push(
                "measurements/distance/ entries are present without \
                 measurements/distance/metadata.json.zst"
                    .to_string(),
            );
        }
        if metadata.distance_measurement_count.is_some() {
            errors.push(
                "metadata.json.zst sets distance_measurement_count, but the file has no \
                 measurements/distance/ entries"
                    .to_string(),
            );
        }
        return Ok(false);
    }

    let meas_meta_raw = read_zst_entry(archive, entries::distance_measurements_metadata())?;
    let meas_meta: serde_json::Value = serde_json::from_slice(&meas_meta_raw)?;
    let Some(section_count) = meas_meta
        .get("distance_measurement_count")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
    else {
        errors.push(
            "measurements/distance/metadata.json.zst has no u32 distance_measurement_count"
                .to_string(),
        );
        return Ok(true);
    };
    if section_count == 0 {
        errors.push(
            "measurements/distance/metadata.json.zst distance_measurement_count must be >= 1"
                .to_string(),
        );
    }
    match metadata.distance_measurement_count {
        Some(top_count) if top_count == section_count => {}
        Some(top_count) => errors.push(format!(
            "measurements/distance/metadata.json.zst distance_measurement_count \
             ({section_count}) doesn't match top-level metadata distance_measurement_count \
             ({top_count})"
        )),
        None => errors.push(
            "measurements/distance/ is present, but metadata.json.zst has no \
             distance_measurement_count"
                .to_string(),
        ),
    }

    let unit_legend = match read_measurement_unit_legend(&meas_meta) {
        Ok(legend) => Some(legend),
        Err(e) => {
            errors.push(e);
            None
        }
    };

    let n = section_count as usize;
    let distances_name = entries::distance_measurements_distances(n);
    let endpoints_name = entries::distance_measurements_endpoints_xy(n);
    let image_indexes_name = entries::distance_measurements_image_indexes(n);
    let labels_name = entries::distance_measurements_labels();
    let units_name = entries::distance_measurements_units(n);

    // Hash all six entries in lexicographic path order:
    // distances, endpoints_xy, image_indexes, labels.json, metadata.json, units.
    let distances_raw = read_zst_entry(archive, &distances_name)?;
    measurements_hasher.update(&distances_raw);
    let endpoints_raw = read_zst_entry(archive, &endpoints_name)?;
    measurements_hasher.update(&endpoints_raw);
    let meas_image_indexes_raw = read_zst_entry(archive, &image_indexes_name)?;
    measurements_hasher.update(&meas_image_indexes_raw);
    let labels_raw = read_zst_entry(archive, labels_name)?;
    measurements_hasher.update(&labels_raw);
    measurements_hasher.update(&meas_meta_raw);
    let units_raw = read_zst_entry(archive, &units_name)?;
    measurements_hasher.update(&units_raw);

    // === Validate measurement columns ===
    let labels: Option<Vec<String>> = match serde_json::from_slice(&labels_raw) {
        Ok(labels) => Some(labels),
        Err(e) => {
            errors.push(format!(
                "measurements/distance/labels.json.zst does not parse as a list of strings: {e}"
            ));
            None
        }
    };

    if section_count >= 1 {
        let image_count = metadata.image_count as usize;
        if let (Some(legend), Some(labels)) = (&unit_legend, labels) {
            let check = (|| -> Result<(), String> {
                let distances = f32_values(&distances_raw, &distances_name, n)?;
                let endpoints = f32_values(&endpoints_raw, &endpoints_name, n * 4)?;
                if meas_image_indexes_raw.len() != n * 2 * 4 {
                    return Err(format!(
                        "{image_indexes_name} holds {} bytes, not {}",
                        meas_image_indexes_raw.len(),
                        n * 2 * 4
                    ));
                }
                if units_raw.len() != n {
                    return Err(format!(
                        "{units_name} holds {} bytes, not {n}",
                        units_raw.len()
                    ));
                }
                if camera_indexes_raw.len() != image_count * 4 {
                    return Err(format!(
                        "images/camera_indexes holds {} bytes, not {}",
                        camera_indexes_raw.len(),
                        image_count * 4
                    ));
                }
                let resolved_units = resolve_measurement_units(&units_raw, legend)?;
                let measurements = DistanceMeasurementsData {
                    distances: ndarray::Array1::from_vec(distances),
                    units: ndarray::Array1::from_vec(
                        resolved_units.iter().map(|u| u.code()).collect(),
                    ),
                    image_indexes: ndarray::Array2::from_shape_vec(
                        (n, 2),
                        raw_to_u32(&meas_image_indexes_raw).into_owned(),
                    )
                    .expect("byte length checked above"),
                    endpoints_xy: ndarray::Array3::from_shape_vec((n, 2, 2), endpoints)
                        .expect("f32_values checked the length"),
                    labels,
                };
                validate_distance_measurements(
                    &measurements,
                    raw_to_u32(camera_indexes_raw).as_ref(),
                    cameras,
                )
            })();
            if let Err(e) = check {
                errors.push(e);
            }
        }
    }

    Ok(true)
}

/// Verify the edge kind of the `annotations/` section, feeding its entries
/// to `annotations_hasher` in lexicographic path order. Returns whether the
/// kind is present (its `metadata.json` is).
fn verify_edge_annotations<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    metadata: &SfmrMetadata,
    camera_indexes_raw: &[u8],
    cameras: &[SfmrCamera],
    annotations_hasher: &mut Xxh3,
    errors: &mut Vec<String>,
) -> Result<bool, SfmrError> {
    if archive
        .index_for_name(entries::edge_annotations_metadata())
        .is_none()
    {
        if crate::read::has_entry_under(archive, entries::edge_annotations_prefix())? {
            errors.push(
                "annotations/edge/ entries are present without annotations/edge/metadata.json.zst"
                    .to_string(),
            );
        }
        if metadata.annotation_edge_count.is_some() {
            errors.push(
                "metadata.json.zst sets annotation_edge_count, but the file has no \
                 annotations/edge/ entries"
                    .to_string(),
            );
        }
        return Ok(false);
    }

    let edge_meta_raw = read_zst_entry(archive, entries::edge_annotations_metadata())?;
    let edge_meta: serde_json::Value = serde_json::from_slice(&edge_meta_raw)?;
    let (section_count, vertex_count) = match crate::read::edge_annotation_counts(&edge_meta) {
        Ok(counts) => counts,
        Err(e) => {
            errors.push(e);
            return Ok(true);
        }
    };
    match metadata.annotation_edge_count {
        Some(top_count) if top_count == section_count => {}
        Some(top_count) => errors.push(format!(
            "annotations/edge/metadata.json.zst annotation_edge_count ({section_count}) doesn't \
             match top-level metadata annotation_edge_count ({top_count})"
        )),
        None => errors.push(
            "annotations/edge/ is present, but metadata.json.zst has no annotation_edge_count"
                .to_string(),
        ),
    }

    let (n, v) = (section_count as usize, vertex_count as usize);
    let image_indexes_name = entries::edge_annotations_image_indexes(v);
    let labels_name = entries::edge_annotations_labels();
    let vertex_counts_name = entries::edge_annotations_vertex_counts(n);
    let sides_name = entries::edge_annotations_vertex_sides_left_right(v);
    let tangents_name = entries::edge_annotations_vertex_tangents_xy(v);
    let vertices_name = entries::edge_annotations_vertices_xy(v);

    // Hash all seven entries in lexicographic path order: image_indexes,
    // labels.json, metadata.json, vertex_counts, vertex_sides_left_right,
    // vertex_tangents_xy, vertices_xy.
    let image_indexes_raw = read_zst_entry(archive, &image_indexes_name)?;
    annotations_hasher.update(&image_indexes_raw);
    let labels_raw = read_zst_entry(archive, labels_name)?;
    annotations_hasher.update(&labels_raw);
    annotations_hasher.update(&edge_meta_raw);
    let vertex_counts_raw = read_zst_entry(archive, &vertex_counts_name)?;
    annotations_hasher.update(&vertex_counts_raw);
    let sides_raw = read_zst_entry(archive, &sides_name)?;
    annotations_hasher.update(&sides_raw);
    let tangents_raw = read_zst_entry(archive, &tangents_name)?;
    annotations_hasher.update(&tangents_raw);
    let vertices_raw = read_zst_entry(archive, &vertices_name)?;
    annotations_hasher.update(&vertices_raw);

    let check = (|| -> Result<(), String> {
        let labels: Vec<String> = serde_json::from_slice(&labels_raw).map_err(|e| {
            format!("annotations/edge/labels.json.zst does not parse as a list of strings: {e}")
        })?;
        let byte_length = |raw: &[u8], name: &str, expected: usize| {
            if raw.len() == expected {
                Ok(())
            } else {
                Err(format!("{name} holds {} bytes, not {expected}", raw.len()))
            }
        };
        byte_length(&image_indexes_raw, &image_indexes_name, v * 4)?;
        byte_length(&vertex_counts_raw, &vertex_counts_name, n * 4)?;
        byte_length(&sides_raw, &sides_name, v * 2)?;
        byte_length(
            camera_indexes_raw,
            "images/camera_indexes",
            metadata.image_count as usize * 4,
        )?;
        let pairs = |values| {
            ndarray::Array2::from_shape_vec((v, 2), values).expect("the length was checked")
        };
        let edges = EdgeAnnotationsData {
            vertex_counts: ndarray::Array1::from_vec(raw_to_u32(&vertex_counts_raw).into_owned()),
            image_indexes: ndarray::Array1::from_vec(raw_to_u32(&image_indexes_raw).into_owned()),
            vertices_xy: pairs(f32_values(&vertices_raw, &vertices_name, v * 2)?),
            vertex_tangents_xy: pairs(f32_values(&tangents_raw, &tangents_name, v * 2)?),
            vertex_sides_left_right: ndarray::Array2::from_shape_vec((v, 2), sides_raw.clone())
                .expect("the length was checked"),
            labels,
        };
        crate::read::check_edge_vertex_count(&edges, vertex_count)?;
        validate_edge_annotations(&edges, raw_to_u32(camera_indexes_raw).as_ref(), cameras)
    })();
    if let Err(e) = check {
        errors.push(e);
    }

    Ok(true)
}
