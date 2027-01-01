// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The entries whose presence a `.sfmr` file ties to a flag, to its
//! `feature_source` or to another section, and the rule that a file holds
//! none of them where that flag, source or section says it does not.
//!
//! A reader that skipped such an entry would load the file as valid with the
//! entry outside every hash, since each section digest covers only the entries
//! its flags call for. So the reader refuses the file and the verifier reports
//! it, naming the entry and what it is tied to. An entry counts as one of these
//! by its stem, the path up to the first `.` of its last component, whatever
//! its count and dtype tokens; an entry whose stem the version does not define
//! is an unknown entry, read as absent, and is not this module's business. See
//! `specs/formats/sfmr-file-format.md` § "File Structure".
//!
//! The entries tied in this way whose rules carry more than presence are
//! checked where those rules are: the underived normals in
//! [`crate::patch_normals`], the patch surface in [`crate::patch_surface`], and
//! the `frames/` and `annotations/` sections, and the `measurements/` section of
//! an older file, in `read`. A per-image
//! adjustment column of the file's image count is read and hashed wherever it
//! is stored, so the adjustment rules name one that no camera lists; this
//! module reports an entry of that stem under another name.
//!
//! The module also holds the rule that every entry of a stem the format
//! defines has the name the metadata gives it, so that each such stem appears
//! at most once ([`TiedEntryContext::misnamed_entry_errors`]): a second entry of
//! a stem, or one under another count, shape or dtype, is outside every hash
//! too. The underived normals, and the full normals of a file with the patch
//! frame, are checked with their other rules in [`crate::patch_normals`], and
//! the patch surface's three entries in [`crate::patch_surface`], so that no
//! entry is reported twice.

use std::io::{Read, Seek};

use crate::entries::{self, DistanceNames, ReadingColumn};
use crate::types::{FEATURE_SOURCE_EMBEDDED_PATCHES, FEATURE_SOURCE_SIFT_FILES};
use sfmtool_archive_io::entry_stem as stem;

/// The counts some entry names take from a section's own metadata rather
/// than from the top level, as the reader takes them: the rigs'
/// `sensor_count`, the frames' `frame_count`, the depth statistics'
/// `num_histogram_buckets`, the distances' `annotation_distance_count` (under
/// the name the file's version gives it) and the edges' `annotation_edge_count`
/// and `edge_vertex_count`, each `None` where its entry is absent or does not
/// state it, which the section's own checks report.
pub(crate) struct SectionNameCounts {
    sensor_count: Option<u64>,
    frame_count: Option<u64>,
    histogram_buckets: Option<u64>,
    annotation_distance_count: Option<u64>,
    annotation_edge_count: Option<u64>,
    edge_vertex_count: Option<u64>,
}

impl SectionNameCounts {
    /// Read the six counts from the JSON entries of a file of `version`,
    /// decompressing no other entry.
    pub(crate) fn read<R: Read + Seek>(archive: &mut zip::ZipArchive<R>, version: u32) -> Self {
        let distance = DistanceNames::of_version(version);
        let mut count = |entry: &str, key: &str| -> Option<u64> {
            archive.index_for_name(entry)?;
            let raw = sfmtool_archive_io::read_zst_entry(archive, entry).ok()?;
            serde_json::from_slice::<serde_json::Value>(&raw)
                .ok()?
                .get(key)?
                .as_u64()
        };
        Self {
            sensor_count: count(entries::rigs_metadata(), "sensor_count"),
            frame_count: count(entries::frames_metadata(), "frame_count"),
            histogram_buckets: count(entries::depth_statistics(), "num_histogram_buckets"),
            annotation_distance_count: count(&distance.metadata(), distance.count_key),
            annotation_edge_count: count(
                entries::edge_annotations_metadata(),
                "annotation_edge_count",
            ),
            edge_vertex_count: count(entries::edge_annotations_metadata(), "edge_vertex_count"),
        }
    }
}

/// What says whether each tied entry may be present, and the name of each
/// entry: the top-level metadata, which per-image adjustments the cameras
/// list, whether `rigs/metadata.json.zst` is present, the three section
/// metadata objects and the counts other sections state.
pub(crate) struct TiedEntryContext<'a> {
    pub(crate) metadata: &'a crate::SfmrMetadata,
    /// Whether some camera lists each of the four per-image adjustments, in
    /// the order of [`crate::PER_IMAGE_ADJUSTMENT_NAMES`], or `None` where a
    /// camera's list does not parse, which is reported on its own.
    pub(crate) listed_adjustments: Option<[bool; 4]>,
    pub(crate) has_rigs_metadata: bool,
    pub(crate) images_meta: &'a serde_json::Value,
    pub(crate) points3d_meta: &'a serde_json::Value,
    pub(crate) tracks_meta: &'a serde_json::Value,
    pub(crate) section_counts: SectionNameCounts,
}

/// Whether some camera lists each per-image adjustment, or `None` where a
/// camera's `per_image_adjustments` does not parse.
pub(crate) fn listed_adjustments(cameras: &[crate::SfmrCamera]) -> Option<[bool; 4]> {
    let mut listed = [false; 4];
    for camera in cameras {
        let flags = crate::parse_per_image_adjustment_names(&camera.per_image_adjustments).ok()?;
        for (l, f) in listed.iter_mut().zip(flags) {
            *l |= f;
        }
    }
    Some(listed)
}

impl TiedEntryContext<'_> {
    /// One message for each entry in `names` whose stem the format defines
    /// but whose name is not the one the metadata gives, such as a second
    /// entry of a stem beside the expected one, or the only entry of its stem
    /// under another count, shape or dtype, in the order of `names`. An entry
    /// its flag, source or section rules out is left to
    /// [`Self::stray_entry_errors`], so no entry is reported twice. The reader
    /// refuses the file with the first; the verifier reports them all.
    ///
    /// Both call it before reading any data entry, since the reader looks
    /// each entry up by the name the metadata gives, and would otherwise
    /// report the only entry of a stem under another name as the expected
    /// entry missing, naming neither. The stray-entry check runs after the
    /// sections, so that a section's own rule on its flags is reported first.
    ///
    /// Only the names are compared, so the messages do not depend on what any
    /// entry holds. A name is checked where the counts it carries are known:
    /// the `rigs/` and `frames/` columns where their section metadata states
    /// them, the patch bitmaps where `points3d/metadata.json` gives their
    /// resolution, the distances and the edges where their
    /// section metadata gives their counts. The normals' names are checked by
    /// [`crate::patch_normals`] in a file with the patch frame, and the
    /// underived normals' in every file; the patch surface's three entries'
    /// by [`crate::patch_surface`] in every file.
    pub(crate) fn misnamed_entry_errors<'n>(
        &self,
        names: impl IntoIterator<Item = &'n str> + Clone,
    ) -> Vec<String> {
        let stray = self.stray_entries(names.clone());
        let expected = self.expected_entry_names();
        sfmtool_archive_io::misnamed_entries(&expected, names)
            .into_iter()
            .filter(|(name, _)| !stray.iter().any(|(s, _)| s == name))
            .map(|(name, expected)| {
                format!(
                    "{name} is present, and the metadata gives {expected} as the one entry of \
                     its stem (a file holds each entry the format defines at most once, under \
                     the name its metadata gives)"
                )
            })
            .collect()
    }

    /// One message for each entry in `names` that its flag, source or section
    /// says the file does not hold, in the order of `names`. The reader
    /// refuses the file with the first; the verifier reports them all.
    pub(crate) fn stray_entry_errors<'n>(
        &self,
        names: impl IntoIterator<Item = &'n str>,
    ) -> Vec<String> {
        self.stray_entries(names)
            .into_iter()
            .map(|(_, message)| message)
            .collect()
    }

    /// The name the metadata gives each entry whose counts it states, at most
    /// one per stem, leaving out the normals' where [`crate::patch_normals`]
    /// checks them and the patch surface's, which [`crate::patch_surface`]
    /// checks.
    fn expected_entry_names(&self) -> Vec<String> {
        let metadata = self.metadata;
        let n = metadata.image_count;
        let p = metadata.point_count;
        let m = metadata.observation_count;
        let distance = DistanceNames::of_version(metadata.version);
        let points_u64 = |key: &str| self.points3d_meta.get(key).and_then(|v| v.as_u64());
        let flag = |key: &str| {
            self.points3d_meta
                .get(key)
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        };
        let mut expected: Vec<String> = vec![
            entries::metadata().into(),
            entries::content_hash().into(),
            entries::written().into(),
            entries::cameras_metadata().into(),
            entries::rigs_metadata().into(),
            entries::frames_metadata().into(),
            entries::images_metadata().into(),
            entries::images_names().into(),
            entries::images_camera_indexes(n),
            entries::images_quaternions_wxyz(n),
            entries::images_translations_xyz(n),
            entries::images_image_file_hashes(n),
            entries::images_feature_tool_hashes(n),
            entries::images_sift_content_hashes(n),
            entries::images_focal_adjustments(n),
            entries::images_principal_point_adjustments_xy(n),
            entries::images_radial_bspline_adjustments(n),
            entries::images_rolling_shutter_rates_xyz(n),
            entries::images_sharpness(n),
            entries::images_gradient_structure_tensors_xx_yy_xy(n),
            entries::images_thumbnails_y_x_rgb(n),
            entries::depth_statistics().into(),
            entries::points3d_metadata().into(),
            entries::points3d_positions(p),
            entries::points3d_colors_rgb(p),
            entries::points3d_reprojection_errors(p),
            entries::points3d_normal_confidence(p),
            entries::points3d_point_constraints(p),
            entries::points3d_constraint_distances(p),
            entries::points3d_constraint_reference_images(p),
            entries::points3d_patch_u_halfvec_xyz(p),
            entries::points3d_patch_v_halfvec_xyz(p),
            entries::tracks_metadata().into(),
            entries::tracks_image_indexes(m),
            entries::tracks_feature_indexes(m),
            entries::tracks_keypoints_xy(m),
            entries::tracks_observation_confidence(m),
            entries::tracks_observation_counts(p),
            entries::tracks_reference_observations(p),
            entries::tracks_point_indexes(m),
            distance.metadata(),
            distance.labels(),
            entries::edge_annotations_metadata().into(),
            entries::edge_annotations_labels().into(),
            entries::colour_model_metadata().into(),
            entries::colour_model_image_exposure_offsets(n),
            entries::colour_model_image_channel_offsets_rgb(n),
            entries::colour_model_image_status(n),
            entries::colour_model_image_exposure_offset_standard_errors(n),
            entries::colour_model_image_channel_offset_standard_errors(n),
            entries::colour_model_camera_vignetting_rgb_r2_r4_r6(metadata.camera_count),
            entries::colour_model_camera_vignetting_covered_radii(metadata.camera_count),
            entries::colour_model_camera_response_q2(metadata.camera_count),
            entries::colour_model_camera_response_covered_levels(metadata.camera_count),
            entries::colour_model_camera_response_status(metadata.camera_count),
            entries::colour_model_point_view_direction_coefficients(p),
            entries::colour_model_point_view_direction_status(p),
        ];
        expected.extend(ReadingColumn::ALL.iter().map(|column| column.entry(m)));
        if !(flag("has_normals") && flag("has_uv_frames")) {
            expected.push(entries::points3d_normals(p));
        }
        // A file of an older version that holds one is refused for its version.
        if metadata.version >= crate::PATCH_PARENTS_FORMAT_VERSION {
            expected.push(entries::points3d_patch_parent_point_indexes(p));
        }
        if let Some(s) = self.section_counts.sensor_count {
            expected.extend([
                entries::rigs_sensor_camera_indexes(s),
                entries::rigs_sensor_quaternions_wxyz(s),
                entries::rigs_sensor_translations_xyz(s),
            ]);
        }
        if let Some(f) = self.section_counts.frame_count {
            expected.extend([
                entries::frames_rig_indexes(f),
                entries::frames_image_sensor_indexes(n),
                entries::frames_image_frame_indexes(n),
            ]);
        }
        if let Some(b) = self.section_counts.histogram_buckets {
            expected.push(entries::observed_depth_histogram_counts(n, b));
        }
        if let Some(r) = points_u64("patch_bitmap_resolution") {
            expected.push(entries::points3d_patch_bitmaps_y_x_rgba(p, r));
        }
        if let Some(d) = self.section_counts.annotation_distance_count {
            expected.extend([
                distance.distances(d),
                distance.endpoints_xy(d),
                distance.image_indexes(d),
                distance.units(d),
            ]);
        }
        if let Some(e) = self.section_counts.annotation_edge_count {
            expected.push(entries::edge_annotations_vertex_counts(e));
        }
        if let Some(v) = self.section_counts.edge_vertex_count {
            expected.extend([
                entries::edge_annotations_image_indexes(v),
                entries::edge_annotations_vertices_xy(v),
                entries::edge_annotations_vertex_tangents_xy(v),
                entries::edge_annotations_vertex_sides_left_right(v),
            ]);
        }
        expected
    }

    /// One message for each entry in `names` that its flag, source or section
    /// says the file does not hold, in the order of `names`.
    ///
    /// A flag that is not a boolean reads as `false`, as the section readers
    /// read it, except `has_thumbnails`, which is required and whose
    /// absence the images section reports itself; an unreadable one here
    /// allows the thumbnails, so that error is the one reported.
    fn stray_entries<'n>(
        &self,
        names: impl IntoIterator<Item = &'n str>,
    ) -> Vec<(&'n str, String)> {
        let rules = self.rules();
        // Checked by the per-image adjustment rules.
        let n = self.metadata.image_count;
        let adjustment_names = [
            entries::images_focal_adjustments(n),
            entries::images_principal_point_adjustments_xy(n),
            entries::images_radial_bspline_adjustments(n),
            entries::images_rolling_shutter_rates_xyz(n),
        ];
        names
            .into_iter()
            .filter(|name| !adjustment_names.iter().any(|a| a == name))
            .filter_map(|name| {
                let s = stem(name);
                rules
                    .iter()
                    .find(|(rule_stem, _)| rule_stem == s)
                    .and_then(|(_, absent_because)| absent_because.as_ref())
                    .map(|because| (name, format!("{name} is present, and {because}")))
            })
            .collect()
    }

    /// Each tied entry's stem, with why the file may not hold it, or `None`
    /// where it may.
    fn rules(&self) -> Vec<(String, Option<String>)> {
        let flag = |meta: &serde_json::Value, key: &str| {
            meta.get(key).and_then(|v| v.as_bool()).unwrap_or(false)
        };
        let unless = |allowed: bool, because: &str| (!allowed).then(|| because.to_string());
        let points_unless = |key: &str| {
            unless(
                flag(self.points3d_meta, key),
                &format!("points3d/metadata.json does not set {key}"),
            )
        };
        let tracks_unless = |key: &str| {
            unless(
                flag(self.tracks_meta, key),
                &format!("tracks/metadata.json does not set {key}"),
            )
        };
        // An unknown feature_source is reported on its own, so it ties nothing.
        let source_unless = |source: &str| {
            let known = matches!(
                self.metadata.feature_source.as_str(),
                FEATURE_SOURCE_SIFT_FILES | FEATURE_SOURCE_EMBEDDED_PATCHES
            );
            unless(
                !known || self.metadata.feature_source == source,
                &format!(
                    "the file's feature_source is {:?}, not {source:?}",
                    self.metadata.feature_source
                ),
            )
        };
        let is_embedded = self.metadata.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES;
        let has_thumbnails =
            crate::read::images_meta_has_thumbnails(self.images_meta).unwrap_or(true);
        let rigs = unless(
            self.has_rigs_metadata,
            "the file has no rigs/metadata.json.zst",
        );
        let patch_frame = unless(
            flag(self.points3d_meta, "has_uv_frames"),
            "the file has no patch frame: points3d/metadata.json does not set has_uv_frames",
        );
        let readings = unless(
            crate::observation_readings::observation_readings_flagged(self.tracks_meta),
            "tracks/metadata.json does not set has_observation_readings",
        );
        let keypoints = unless(
            is_embedded || flag(self.tracks_meta, "has_keypoints_xy"),
            "tracks/metadata.json does not set has_keypoints_xy",
        );

        let adjustment = |k: usize| {
            let parameter = crate::PER_IMAGE_ADJUSTMENT_NAMES[k];
            unless(
                self.listed_adjustments.is_none_or(|listed| listed[k]),
                &format!("no camera lists {parameter:?} in per_image_adjustments"),
            )
        };

        let mut rules: Vec<(String, Option<String>)> = vec![
            (entries::rigs_sensor_camera_indexes(0), rigs.clone()),
            (entries::rigs_sensor_quaternions_wxyz(0), rigs.clone()),
            (entries::rigs_sensor_translations_xyz(0), rigs),
            (
                entries::images_feature_tool_hashes(0),
                source_unless(FEATURE_SOURCE_SIFT_FILES),
            ),
            (
                entries::images_sift_content_hashes(0),
                source_unless(FEATURE_SOURCE_SIFT_FILES),
            ),
            (
                entries::images_image_file_hashes(0),
                source_unless(FEATURE_SOURCE_EMBEDDED_PATCHES),
            ),
            (entries::images_focal_adjustments(0), adjustment(0)),
            (
                entries::images_principal_point_adjustments_xy(0),
                adjustment(1),
            ),
            (entries::images_radial_bspline_adjustments(0), adjustment(2)),
            (entries::images_rolling_shutter_rates_xyz(0), adjustment(3)),
            (
                entries::images_thumbnails_y_x_rgb(0),
                unless(
                    has_thumbnails,
                    "images/metadata.json does not set has_thumbnails",
                ),
            ),
            (entries::points3d_normals(0), points_unless("has_normals")),
            (
                entries::points3d_normal_confidence(0),
                points_unless("has_normal_confidence"),
            ),
            (
                entries::points3d_point_constraints(0),
                points_unless("has_point_constraints"),
            ),
            (
                entries::points3d_constraint_distances(0),
                points_unless("has_point_constraints"),
            ),
            (
                entries::points3d_constraint_reference_images(0),
                points_unless("has_point_constraints"),
            ),
            (
                entries::points3d_patch_u_halfvec_xyz(0),
                patch_frame.clone(),
            ),
            (
                entries::points3d_patch_v_halfvec_xyz(0),
                patch_frame.clone(),
            ),
            (
                entries::points3d_patch_parent_point_indexes(0),
                patch_frame.clone(),
            ),
            (
                entries::points3d_patch_bitmaps_y_x_rgba(0, 0),
                points_unless("has_patch_bitmaps"),
            ),
            (
                entries::tracks_feature_indexes(0),
                source_unless(FEATURE_SOURCE_SIFT_FILES),
            ),
            (entries::tracks_keypoints_xy(0), keypoints),
            (
                entries::tracks_observation_confidence(0),
                tracks_unless("has_observation_confidence"),
            ),
            (entries::tracks_reference_observations(0), patch_frame),
        ];
        rules.extend(
            ReadingColumn::ALL
                .iter()
                .map(|column| (column.entry(0), readings.clone())),
        );
        rules
            .into_iter()
            .map(|(name, because)| (stem(&name).to_string(), because))
            .collect()
    }
}
