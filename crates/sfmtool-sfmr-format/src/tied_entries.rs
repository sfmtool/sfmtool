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
//! the `frames/` and `measurements/` sections in `read`. A per-image
//! adjustment column of the file's image count is read and hashed wherever it
//! is stored, so the adjustment rules name one that no camera lists; this
//! module reports an entry of that stem under another name.

use crate::entries::{self, ReadingColumn};
use crate::types::{FEATURE_SOURCE_EMBEDDED_PATCHES, FEATURE_SOURCE_SIFT_FILES};

/// The stem of an entry name: its path up to and including the first `.` of
/// its last component, as `tracks/reference_observations.` for every count.
fn stem(name: &str) -> &str {
    let leaf_start = name.rfind('/').map_or(0, |i| i + 1);
    match name[leaf_start..].find('.') {
        Some(dot) => &name[..leaf_start + dot + 1],
        None => name,
    }
}

/// What says whether each tied entry may be present: the top-level
/// `feature_source` and `image_count`, which per-image adjustments the
/// cameras list, whether `rigs/metadata.json.zst` is present, and the three
/// section metadata objects.
pub(crate) struct TiedEntryContext<'a> {
    pub(crate) feature_source: &'a str,
    pub(crate) image_count: usize,
    /// Whether some camera lists each of the four per-image adjustments, in
    /// the order of [`crate::PER_IMAGE_ADJUSTMENT_NAMES`], or `None` where a
    /// camera's list does not parse, which is reported on its own.
    pub(crate) listed_adjustments: Option<[bool; 4]>,
    pub(crate) has_rigs_metadata: bool,
    pub(crate) images_meta: &'a serde_json::Value,
    pub(crate) points3d_meta: &'a serde_json::Value,
    pub(crate) tracks_meta: &'a serde_json::Value,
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
    /// One message for each entry in `names` that its flag, source or section
    /// says the file does not hold, in the order of `names`. The reader
    /// refuses the file with the first; the verifier reports them all.
    ///
    /// A flag that is not a boolean reads as `false`, as the section readers
    /// read it, except `has_thumbnails`, which is required and whose
    /// absence the images section reports itself; an unreadable one here
    /// allows the thumbnails, so that error is the one reported.
    pub(crate) fn stray_entry_errors<'n>(
        &self,
        names: impl IntoIterator<Item = &'n str>,
    ) -> Vec<String> {
        let rules = self.rules();
        // Checked by the per-image adjustment rules.
        let n = self.image_count;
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
                    .map(|because| format!("{name} is present, and {because}"))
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
                self.feature_source,
                FEATURE_SOURCE_SIFT_FILES | FEATURE_SOURCE_EMBEDDED_PATCHES
            );
            unless(
                !known || self.feature_source == source,
                &format!(
                    "the file's feature_source is {:?}, not {source:?}",
                    self.feature_source
                ),
            )
        };
        let is_embedded = self.feature_source == FEATURE_SOURCE_EMBEDDED_PATCHES;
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

#[cfg(test)]
mod tests {
    use super::stem;

    #[test]
    fn stem_ends_at_the_first_dot_of_the_last_component() {
        assert_eq!(
            stem("tracks/reference_observations.12.int32.zst"),
            "tracks/reference_observations."
        );
        assert_eq!(
            stem("points3d/normals_xyz.3.3.float32.zst"),
            "points3d/normals_xyz."
        );
        assert_eq!(stem("a.b/c"), "a.b/c");
        assert_eq!(stem("metadata.json.zst"), "metadata.");
    }
}
