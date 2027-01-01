// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Archive entry names for `.sfmr` ZIP paths, one function per entry.
//!
//! Callers pass the dimension counts (`impl Display`) and the function lays
//! out the name. Why the names live here, why the parameters are `impl
//! Display` and how the tests pin them is the note "A format crate spells each
//! entry name once" in `specs/formats/archive-io-crate.md` § "Implementation
//! notes".

/// `metadata.json.zst` — the top-level `.sfmr` metadata.
///
/// Top-level entries carry no section prefix and are not part of any section
/// hash; they sit at the archive root alongside the section directories.
pub(crate) fn metadata() -> &'static str {
    "metadata.json.zst"
}

/// `content_hash.json.zst` — the top-level per-section digest record.
pub(crate) fn content_hash() -> &'static str {
    "content_hash.json.zst"
}

/// `written.json.zst` — when the file was written.
///
/// Outside every section digest, like `content_hash.json.zst`, so nothing it
/// holds reaches `content_xxh128`.
pub(crate) fn written() -> &'static str {
    "written.json.zst"
}

/// `cameras/metadata.json.zst` — the camera-intrinsics array.
pub(crate) fn cameras_metadata() -> &'static str {
    "cameras/metadata.json.zst"
}

/// `rigs/metadata.json.zst` — rig descriptors (optional section).
pub(crate) fn rigs_metadata() -> &'static str {
    "rigs/metadata.json.zst"
}

/// `rigs/sensor_camera_indexes` — camera index per rig sensor.
pub(crate) fn rigs_sensor_camera_indexes(sensor_count: impl std::fmt::Display) -> String {
    format!("rigs/sensor_camera_indexes.{sensor_count}.uint32.zst")
}

/// `rigs/sensor_quaternions_wxyz` — sensor-from-rig rotation per sensor.
pub(crate) fn rigs_sensor_quaternions_wxyz(sensor_count: impl std::fmt::Display) -> String {
    format!("rigs/sensor_quaternions_wxyz.{sensor_count}.4.float64.zst")
}

/// `rigs/sensor_translations_xyz` — sensor-from-rig translation per sensor.
pub(crate) fn rigs_sensor_translations_xyz(sensor_count: impl std::fmt::Display) -> String {
    format!("rigs/sensor_translations_xyz.{sensor_count}.3.float64.zst")
}

/// `frames/` — the directory every frame-section entry sits under.
///
/// The reader and verifier look for any entry with this prefix, not only
/// [`frames_metadata`], to refuse a `frames/` section that has no `rigs/`.
pub(crate) fn frames_section_prefix() -> &'static str {
    "frames/"
}

/// `frames/metadata.json.zst` — frame-section metadata (optional section).
pub(crate) fn frames_metadata() -> &'static str {
    "frames/metadata.json.zst"
}

/// `frames/image_frame_indexes` — frame index per image.
pub(crate) fn frames_image_frame_indexes(image_count: impl std::fmt::Display) -> String {
    format!("frames/image_frame_indexes.{image_count}.uint32.zst")
}

/// `frames/image_sensor_indexes` — rig-sensor index per image.
pub(crate) fn frames_image_sensor_indexes(image_count: impl std::fmt::Display) -> String {
    format!("frames/image_sensor_indexes.{image_count}.uint32.zst")
}

/// `frames/rig_indexes` — rig index per frame.
pub(crate) fn frames_rig_indexes(frame_count: impl std::fmt::Display) -> String {
    format!("frames/rig_indexes.{frame_count}.uint32.zst")
}

/// `images/metadata.json.zst` — image-section metadata.
pub(crate) fn images_metadata() -> &'static str {
    "images/metadata.json.zst"
}

/// `images/names.json.zst` — image file names.
pub(crate) fn images_names() -> &'static str {
    "images/names.json.zst"
}

/// `images/camera_indexes` — camera index per image.
pub(crate) fn images_camera_indexes(image_count: impl std::fmt::Display) -> String {
    format!("images/camera_indexes.{image_count}.uint32.zst")
}

/// `images/quaternions_wxyz` — world-from-camera rotation per image.
pub(crate) fn images_quaternions_wxyz(image_count: impl std::fmt::Display) -> String {
    format!("images/quaternions_wxyz.{image_count}.4.float64.zst")
}

/// `images/translations_xyz` — world-from-camera translation per image.
pub(crate) fn images_translations_xyz(image_count: impl std::fmt::Display) -> String {
    format!("images/translations_xyz.{image_count}.3.float64.zst")
}

/// `images/image_file_hashes` — XXH128 of each source image file.
pub(crate) fn images_image_file_hashes(image_count: impl std::fmt::Display) -> String {
    format!("images/image_file_hashes.{image_count}.uint128.zst")
}

/// `images/feature_tool_hashes` — XXH128 identifying the feature tool per image.
pub(crate) fn images_feature_tool_hashes(image_count: impl std::fmt::Display) -> String {
    format!("images/feature_tool_hashes.{image_count}.uint128.zst")
}

/// `images/sift_content_hashes` — XXH128 of each linked `.sift` file.
pub(crate) fn images_sift_content_hashes(image_count: impl std::fmt::Display) -> String {
    format!("images/sift_content_hashes.{image_count}.uint128.zst")
}

/// `images/focal_adjustments` — focal scale per image (optional).
pub(crate) fn images_focal_adjustments(image_count: impl std::fmt::Display) -> String {
    format!("images/focal_adjustments.{image_count}.float64.zst")
}

/// `images/principal_point_adjustments_xy` — principal-point offset per
/// image, in the short-side unit (optional).
pub(crate) fn images_principal_point_adjustments_xy(image_count: impl std::fmt::Display) -> String {
    format!("images/principal_point_adjustments_xy.{image_count}.2.float64.zst")
}

/// `images/radial_bspline_adjustments` — radial B-spline correction per
/// image, two coefficients in units of `ρ` (optional).
pub(crate) fn images_radial_bspline_adjustments(image_count: impl std::fmt::Display) -> String {
    format!("images/radial_bspline_adjustments.{image_count}.2.float64.zst")
}

/// `images/rolling_shutter_rates_xyz` — rolling-shutter rates per image, in
/// radians per short side of readout (optional).
pub(crate) fn images_rolling_shutter_rates_xyz(image_count: impl std::fmt::Display) -> String {
    format!("images/rolling_shutter_rates_xyz.{image_count}.3.float64.zst")
}

/// `images/sharpness` — sharpness per image (required), `float16`.
pub(crate) fn images_sharpness(image_count: impl std::fmt::Display) -> String {
    format!("images/sharpness.{image_count}.float16.zst")
}

/// `images/gradient_structure_tensors_xx_yy_xy` — `[Exx, Eyy, Exy]` per
/// image (required).
pub(crate) fn images_gradient_structure_tensors_xx_yy_xy(
    image_count: impl std::fmt::Display,
) -> String {
    format!("images/gradient_structure_tensors_xx_yy_xy.{image_count}.3.float32.zst")
}

/// `images/thumbnails_y_x_rgb` — fixed square RGB thumbnail per image, with
/// [`THUMBNAIL_SIZE`](crate::THUMBNAIL_SIZE) as its edge.
pub(crate) fn images_thumbnails_y_x_rgb(image_count: impl std::fmt::Display) -> String {
    let edge = crate::THUMBNAIL_SIZE;
    format!("images/thumbnails_y_x_rgb.{image_count}.{edge}.{edge}.3.uint8.zst")
}

/// `derived/depth_statistics.json.zst` — per-image observed-depth summary.
///
/// In its own section because it is computed from the poses, the positions
/// and the tracks, so it is not content the file's identity is over. See
/// [`crate::write`].
pub(crate) fn depth_statistics() -> &'static str {
    "derived/depth_statistics.json.zst"
}

/// `derived/observed_depth_histogram_counts` — per-image depth histogram.
///
/// Derived the same way as [`depth_statistics`].
pub(crate) fn observed_depth_histogram_counts(
    image_count: impl std::fmt::Display,
    num_buckets: impl std::fmt::Display,
) -> String {
    format!("derived/observed_depth_histogram_counts.{image_count}.{num_buckets}.uint32.zst")
}

/// `points3d/metadata.json.zst` — point-section metadata.
pub(crate) fn points3d_metadata() -> &'static str {
    "points3d/metadata.json.zst"
}

/// `points3d/colors_rgb` — RGB colour per point.
pub(crate) fn points3d_colors_rgb(point_count: impl std::fmt::Display) -> String {
    format!("points3d/colors_rgb.{point_count}.3.uint8.zst")
}

/// `points3d/reprojection_errors` — root-mean-square reprojection error per point, in pixels.
pub(crate) fn points3d_reprojection_errors(point_count: impl std::fmt::Display) -> String {
    format!("points3d/reprojection_errors.{point_count}.float32.zst")
}

/// `points3d/normal_confidence` — normal confidence per point.
pub(crate) fn points3d_normal_confidence(point_count: impl std::fmt::Display) -> String {
    format!("points3d/normal_confidence.{point_count}.uint8.zst")
}

/// `points3d/point_constraints` — the constraint code per point (optional).
///
/// Each of the three constraint entries is named for the [`SfmrData`] field
/// that carries it, the way every other column in this format is.
///
/// [`SfmrData`]: crate::SfmrData
pub(crate) fn points3d_point_constraints(point_count: impl std::fmt::Display) -> String {
    format!("points3d/point_constraints.{point_count}.uint8.zst")
}

/// `points3d/constraint_distances` — a ranged point's distance from its
/// reference (optional).
pub(crate) fn points3d_constraint_distances(point_count: impl std::fmt::Display) -> String {
    format!("points3d/constraint_distances.{point_count}.float64.zst")
}

/// `points3d/constraint_reference_images` — the image a finite distance is
/// measured from (optional).
pub(crate) fn points3d_constraint_reference_images(point_count: impl std::fmt::Display) -> String {
    format!("points3d/constraint_reference_images.{point_count}.uint32.zst")
}

/// `points3d/patch_u_halfvec_xyz` — patch-frame `u` half-axis per point.
pub(crate) fn points3d_patch_u_halfvec_xyz(point_count: impl std::fmt::Display) -> String {
    format!("points3d/patch_u_halfvec_xyz.{point_count}.3.float32.zst")
}

/// `points3d/patch_v_halfvec_xyz` — patch-frame `v` half-axis per point.
pub(crate) fn points3d_patch_v_halfvec_xyz(point_count: impl std::fmt::Display) -> String {
    format!("points3d/patch_v_halfvec_xyz.{point_count}.3.float32.zst")
}

/// `points3d/patch_bitmaps_y_x_rgba` — square RGBA patch bitmap per point.
///
/// `r` is the patch edge length in pixels, which appears **twice** in the name
/// (the bitmap is square).
pub(crate) fn points3d_patch_bitmaps_y_x_rgba(
    point_count: impl std::fmt::Display,
    r: impl std::fmt::Display,
) -> String {
    format!("points3d/patch_bitmaps_y_x_rgba.{point_count}.{r}.{r}.4.uint8.zst")
}

/// `points3d/patch_height_codes_y_x` — per point, one `int8` height code per texel
/// of its `r × r` patch square (optional, the patch surface).
///
/// `r` appears **twice** in the name, as in the bitmaps'.
pub(crate) fn points3d_patch_height_codes_y_x(
    point_count: impl std::fmt::Display,
    r: impl std::fmt::Display,
) -> String {
    format!("points3d/patch_height_codes_y_x.{point_count}.{r}.{r}.int8.zst")
}

/// `points3d/patch_parent_point_indexes` — per point, the index of the point
/// whose patch is the parent of this point's patch.
pub(crate) fn points3d_patch_parent_point_indexes(point_count: impl std::fmt::Display) -> String {
    format!("points3d/patch_parent_point_indexes.{point_count}.uint32.zst")
}

/// `points3d/patch_surface_status` — per point, one `uint8`
/// [`crate::PatchSurfaceStatus`] code (optional, the patch surface).
pub(crate) fn points3d_patch_surface_status(point_count: impl std::fmt::Display) -> String {
    format!("points3d/patch_surface_status.{point_count}.uint8.zst")
}

/// `points3d/positions_xyzw` — homogeneous position per point, so points at
/// infinity are representable.
pub(crate) fn points3d_positions(point_count: impl std::fmt::Display) -> String {
    format!("points3d/positions_xyzw.{point_count}.4.float64.zst")
}

/// `points3d/normals_xyz` — normal per point (optional).
pub(crate) fn points3d_normals(point_count: impl std::fmt::Display) -> String {
    format!("points3d/normals_xyz.{point_count}.3.float32.zst")
}

/// `points3d/underived_normals_xyz` — the normals of the finite points whose
/// patch frame gives none (in a file with normals and the patch frame,
/// present only when there are any), `(K, 3)` in point order.
pub(crate) fn points3d_underived_normals(underived_count: impl std::fmt::Display) -> String {
    format!("points3d/underived_normals_xyz.{underived_count}.3.float32.zst")
}

/// `tracks/metadata.json.zst` — track-section metadata.
pub(crate) fn tracks_metadata() -> &'static str {
    "tracks/metadata.json.zst"
}

/// `tracks/image_indexes` — observing image per observation.
pub(crate) fn tracks_image_indexes(observation_count: impl std::fmt::Display) -> String {
    format!("tracks/image_indexes.{observation_count}.uint32.zst")
}

/// `tracks/feature_indexes` — feature index within the observing image.
pub(crate) fn tracks_feature_indexes(observation_count: impl std::fmt::Display) -> String {
    format!("tracks/feature_indexes.{observation_count}.uint32.zst")
}

/// `tracks/keypoints_xy` — inline keypoint per observation: the coordinate in
/// an `embedded_patches` file, and where the observation the feature index
/// names sits in a `sift_files` one, which only a version 16 file may lack.
pub(crate) fn tracks_keypoints_xy(observation_count: impl std::fmt::Display) -> String {
    format!("tracks/keypoints_xy.{observation_count}.2.float32.zst")
}

/// `tracks/observation_confidence` — per-observation confidence (optional).
pub(crate) fn tracks_observation_confidence(observation_count: impl std::fmt::Display) -> String {
    format!("tracks/observation_confidence.{observation_count}.uint8.zst")
}

/// The eight per-observation reading columns (optional, present together
/// when `tracks/metadata.json`'s `has_observation_readings` is `true`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadingColumn {
    BlurMatchedBitmapZncc,
    PlainBitmapZncc,
    CosViewAngle,
    EllipseAxes,
    EllipseAxesIsAtLeast,
    EllipseMajorAngle,
    TiltAngle,
    Zoom,
}

impl ReadingColumn {
    /// Every column, in the lexicographic order of its entry name, which is
    /// the order the tracks digest folds them in.
    pub(crate) const ALL: [ReadingColumn; 8] = [
        ReadingColumn::BlurMatchedBitmapZncc,
        ReadingColumn::PlainBitmapZncc,
        ReadingColumn::CosViewAngle,
        ReadingColumn::EllipseAxes,
        ReadingColumn::EllipseAxesIsAtLeast,
        ReadingColumn::EllipseMajorAngle,
        ReadingColumn::TiltAngle,
        ReadingColumn::Zoom,
    ];

    /// The column's name under `tracks/`.
    pub(crate) fn stem(self) -> &'static str {
        match self {
            ReadingColumn::BlurMatchedBitmapZncc => "blur_matched_bitmap_zncc",
            ReadingColumn::PlainBitmapZncc => "plain_bitmap_zncc",
            ReadingColumn::CosViewAngle => "zncc_self_similarity_cos_view_angle",
            ReadingColumn::EllipseAxes => "zncc_self_similarity_ellipse_axes",
            ReadingColumn::EllipseAxesIsAtLeast => "zncc_self_similarity_ellipse_axes_is_at_least",
            ReadingColumn::EllipseMajorAngle => "zncc_self_similarity_ellipse_major_angle",
            ReadingColumn::TiltAngle => "zncc_self_similarity_tilt_angle",
            ReadingColumn::Zoom => "zncc_self_similarity_zoom",
        }
    }

    /// Values per row: `2` for the axes, their flags and the zoom, `1`
    /// otherwise.
    pub(crate) fn width(self) -> usize {
        match self {
            ReadingColumn::EllipseAxes
            | ReadingColumn::EllipseAxesIsAtLeast
            | ReadingColumn::Zoom => 2,
            _ => 1,
        }
    }

    /// Whether the column is one of the two scores, which the file stores as
    /// their ZNCC deficit `1 − ZNCC`, under a name ending `_zncc_deficit`.
    pub(crate) fn stores_deficit(self) -> bool {
        matches!(
            self,
            ReadingColumn::BlurMatchedBitmapZncc | ReadingColumn::PlainBitmapZncc
        )
    }

    /// The column's name under `tracks/`: [`Self::stem`], with `_deficit`
    /// after a score's.
    pub(crate) fn stored_stem(self) -> String {
        if self.stores_deficit() {
            format!("{}_deficit", self.stem())
        } else {
            self.stem().to_string()
        }
    }

    /// Bytes per stored value: `1` for the flags, which are `uint8`, and `2`
    /// for the seven value columns, which are `float16`: the axes, the two
    /// angles, `cos θ`, the zoom and the two scores (as their deficits,
    /// [`Self::stores_deficit`]).
    pub(crate) fn element_size(self) -> usize {
        if self == ReadingColumn::EllipseAxesIsAtLeast {
            1
        } else {
            2
        }
    }

    /// The entry name for `observation_count` rows, its dtype as
    /// [`Self::element_size`] gives it.
    pub(crate) fn entry(self, observation_count: impl std::fmt::Display) -> String {
        let shape = if self.width() == 2 { ".2" } else { "" };
        let dtype = match self.element_size() {
            1 => "uint8",
            _ => "float16",
        };
        format!(
            "tracks/{}.{observation_count}{shape}.{dtype}.zst",
            self.stored_stem()
        )
    }
}

/// `tracks/observation_counts` — observation count per point.
///
/// Sized by `point_count`, not `observation_count` — it is the per-point CSR
/// run length over the observation arrays.
pub(crate) fn tracks_observation_counts(point_count: impl std::fmt::Display) -> String {
    format!("tracks/observation_counts.{point_count}.uint32.zst")
}

/// `tracks/reference_observations` — per point, the index of its reference
/// observation within its own track, `-1` for none (present exactly with the
/// patch frame).
///
/// Sized by `point_count`, like `observation_counts`.
pub(crate) fn tracks_reference_observations(point_count: impl std::fmt::Display) -> String {
    format!("tracks/reference_observations.{point_count}.int32.zst")
}

/// `tracks/patch_visibility_y_x_bits` — per observation, one visibility bit
/// per texel of its point's patch square, packed into `row_bytes` bytes
/// (optional, the patch surface).
pub(crate) fn tracks_patch_visibility_y_x_bits(
    observation_count: impl std::fmt::Display,
    row_bytes: impl std::fmt::Display,
) -> String {
    format!("tracks/patch_visibility_y_x_bits.{observation_count}.{row_bytes}.uint8.zst")
}

/// `tracks/point_indexes` — the point each observation belongs to.
pub(crate) fn tracks_point_indexes(observation_count: impl std::fmt::Display) -> String {
    format!("tracks/point_indexes.{observation_count}.uint32.zst")
}

/// `measurements/` — the directory that holds the distance kind in a file of
/// version 17 to 21, and no entry of a later one.
///
/// The trailing slash is part of it, as in [`annotations_section_prefix`].
pub(crate) fn measurements_section_prefix() -> &'static str {
    "measurements/"
}

/// Where a file stores the distance kind and what it calls the number of
/// distances, the one thing about the kind that differs between the versions
/// that hold it. The reader, the verifier and the entry-name checks take the
/// names of the file's version and are otherwise the same for all of them; the
/// writer uses [`Self::CURRENT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DistanceNames {
    /// The directory of the kind's entries, with its trailing slash.
    pub(crate) prefix: &'static str,
    /// The key that holds the number of distances, in the top-level
    /// `metadata.json` and in the kind's own.
    pub(crate) count_key: &'static str,
}

impl DistanceNames {
    /// The names from [`ANNOTATION_DISTANCE_FORMAT_VERSION`](crate::ANNOTATION_DISTANCE_FORMAT_VERSION) on.
    pub(crate) const CURRENT: Self = Self {
        prefix: "annotations/distance/",
        count_key: "annotation_distance_count",
    };

    /// The names from [`MEASUREMENTS_FORMAT_VERSION`](crate::MEASUREMENTS_FORMAT_VERSION)
    /// up to the version before [`ANNOTATION_DISTANCE_FORMAT_VERSION`](crate::ANNOTATION_DISTANCE_FORMAT_VERSION).
    pub(crate) const IN_MEASUREMENTS: Self = Self {
        prefix: "measurements/distance/",
        count_key: "distance_measurement_count",
    };

    /// The names a file of `version` uses.
    pub(crate) fn of_version(version: u32) -> Self {
        if version < crate::ANNOTATION_DISTANCE_FORMAT_VERSION {
            Self::IN_MEASUREMENTS
        } else {
            Self::CURRENT
        }
    }

    /// `metadata.json` — the kind's metadata, whose presence says the kind is
    /// present.
    pub(crate) fn metadata(self) -> String {
        format!("{}metadata.json.zst", self.prefix)
    }

    /// `distances` — the stated physical distance of each row.
    pub(crate) fn distances(self, count: impl std::fmt::Display) -> String {
        format!("{}distances.{count}.float32.zst", self.prefix)
    }

    /// `endpoints_xy` — sub-pixel `(x, y)` coordinates of the two endpoints of
    /// each distance.
    pub(crate) fn endpoints_xy(self, count: impl std::fmt::Display) -> String {
        format!("{}endpoints_xy.{count}.2.2.float32.zst", self.prefix)
    }

    /// `image_indexes` — the image index pair of each distance.
    pub(crate) fn image_indexes(self, count: impl std::fmt::Display) -> String {
        format!("{}image_indexes.{count}.2.uint32.zst", self.prefix)
    }

    /// `labels.json` — the human-readable label of each distance.
    pub(crate) fn labels(self) -> String {
        format!("{}labels.json.zst", self.prefix)
    }

    /// `units` — the legend-indexed length unit code of each distance.
    pub(crate) fn units(self, count: impl std::fmt::Display) -> String {
        format!("{}units.{count}.uint8.zst", self.prefix)
    }
}

/// `annotations/` — the directory every annotation-section entry sits under,
/// in the subdirectory of its kind.
///
/// The reader and verifier look for any entry with this prefix to refuse a
/// file of a version before the section that carries one.
pub(crate) fn annotations_section_prefix() -> &'static str {
    "annotations/"
}

/// `annotations/edge/` — the directory of the edge kind's entries.
///
/// The reader and verifier look for any entry with this prefix to refuse a
/// partial edge kind, one without its `metadata.json`.
pub(crate) fn edge_annotations_prefix() -> &'static str {
    "annotations/edge/"
}

/// `annotations/edge/metadata.json.zst` — the edge kind's metadata, whose
/// presence makes the kind present.
pub(crate) fn edge_annotations_metadata() -> &'static str {
    "annotations/edge/metadata.json.zst"
}

/// `annotations/edge/labels.json.zst` — per-edge human-readable labels.
pub(crate) fn edge_annotations_labels() -> &'static str {
    "annotations/edge/labels.json.zst"
}

/// `annotations/edge/vertex_counts` — number of vertices per edge.
pub(crate) fn edge_annotations_vertex_counts(edge_count: impl std::fmt::Display) -> String {
    format!("annotations/edge/vertex_counts.{edge_count}.uint32.zst")
}

/// `annotations/edge/image_indexes` — per vertex, the image its pixel is in.
pub(crate) fn edge_annotations_image_indexes(vertex_count: impl std::fmt::Display) -> String {
    format!("annotations/edge/image_indexes.{vertex_count}.uint32.zst")
}

/// `annotations/edge/vertices_xy` — per vertex, its `(x, y)` pixel.
pub(crate) fn edge_annotations_vertices_xy(vertex_count: impl std::fmt::Display) -> String {
    format!("annotations/edge/vertices_xy.{vertex_count}.2.float32.zst")
}

/// `annotations/edge/vertex_tangents_xy` — per vertex, the edge's unit
/// tangent in the vertex's image.
pub(crate) fn edge_annotations_vertex_tangents_xy(vertex_count: impl std::fmt::Display) -> String {
    format!("annotations/edge/vertex_tangents_xy.{vertex_count}.2.float32.zst")
}

/// `annotations/edge/vertex_sides_left_right` — per vertex, whether there is
/// a surface to the left of the edge and to its right.
pub(crate) fn edge_annotations_vertex_sides_left_right(
    vertex_count: impl std::fmt::Display,
) -> String {
    format!("annotations/edge/vertex_sides_left_right.{vertex_count}.2.uint8.zst")
}

/// `colour_model/` — the directory every entry of the colour model sits
/// under.
///
/// The reader and verifier look for any entry with this prefix to refuse a
/// file older than version 19 carrying one.
pub(crate) fn colour_model_section_prefix() -> &'static str {
    "colour_model/"
}

/// `colour_model/metadata.json.zst` — the model's definition, the status
/// legend, the calibration record and the `applied_to` flags.
pub(crate) fn colour_model_metadata() -> &'static str {
    "colour_model/metadata.json.zst"
}

/// `colour_model/image_exposure_offsets` — exposure offset per image.
pub(crate) fn colour_model_image_exposure_offsets(image_count: impl std::fmt::Display) -> String {
    format!("colour_model/image_exposure_offsets.{image_count}.float32.zst")
}

/// `colour_model/image_channel_offsets_rgb` — three channel offsets per
/// image.
pub(crate) fn colour_model_image_channel_offsets_rgb(
    image_count: impl std::fmt::Display,
) -> String {
    format!("colour_model/image_channel_offsets_rgb.{image_count}.3.float32.zst")
}

/// `colour_model/image_status` — legend-indexed status code per image.
pub(crate) fn colour_model_image_status(image_count: impl std::fmt::Display) -> String {
    format!("colour_model/image_status.{image_count}.uint8.zst")
}

/// `colour_model/image_exposure_offset_standard_errors` — the standard
/// error of each image's exposure offset.
pub(crate) fn colour_model_image_exposure_offset_standard_errors(
    image_count: impl std::fmt::Display,
) -> String {
    format!("colour_model/image_exposure_offset_standard_errors.{image_count}.float32.zst")
}

/// `colour_model/image_channel_offset_standard_errors` — the standard error
/// of each of an image's channel offsets.
pub(crate) fn colour_model_image_channel_offset_standard_errors(
    image_count: impl std::fmt::Display,
) -> String {
    format!("colour_model/image_channel_offset_standard_errors.{image_count}.float32.zst")
}

/// `colour_model/camera_vignetting_rgb_r2_r4_r6` — three vignetting
/// coefficients per channel per camera.
///
/// Sized by `camera_count`, not `image_count`.
pub(crate) fn colour_model_camera_vignetting_rgb_r2_r4_r6(
    camera_count: impl std::fmt::Display,
) -> String {
    format!("colour_model/camera_vignetting_rgb_r2_r4_r6.{camera_count}.3.3.float32.zst")
}

/// `colour_model/camera_vignetting_covered_radii` — covered radius per
/// camera.
///
/// Sized by `camera_count`, not `image_count`.
pub(crate) fn colour_model_camera_vignetting_covered_radii(
    camera_count: impl std::fmt::Display,
) -> String {
    format!("colour_model/camera_vignetting_covered_radii.{camera_count}.float32.zst")
}

/// The eight `colour_model/` entries every file of version 19 or later
/// carries, of a file of `image_count` images and `camera_count` cameras,
/// in lexicographic path order, which is the order the section's hash takes
/// them in after the three response entries of version 20.
pub(crate) fn colour_model_entries(
    image_count: impl std::fmt::Display + Copy,
    camera_count: impl std::fmt::Display + Copy,
) -> [String; 8] {
    [
        colour_model_camera_vignetting_covered_radii(camera_count),
        colour_model_camera_vignetting_rgb_r2_r4_r6(camera_count),
        colour_model_image_channel_offset_standard_errors(image_count),
        colour_model_image_channel_offsets_rgb(image_count),
        colour_model_image_exposure_offset_standard_errors(image_count),
        colour_model_image_exposure_offsets(image_count),
        colour_model_image_status(image_count),
        colour_model_metadata().to_string(),
    ]
}

/// `colour_model/camera_response_` — what the name of each of the three
/// camera response entries starts with.
///
/// The reader and verifier look for an entry with this prefix to refuse a
/// file older than version 20 carrying one.
pub(crate) fn colour_model_camera_response_prefix() -> &'static str {
    "colour_model/camera_response_"
}

/// `colour_model/camera_response_q2` — response coefficient per camera
/// (version 20+).
///
/// Sized by `camera_count`, not `image_count`.
pub(crate) fn colour_model_camera_response_q2(camera_count: impl std::fmt::Display) -> String {
    format!("colour_model/camera_response_q2.{camera_count}.float32.zst")
}

/// `colour_model/camera_response_covered_levels` — covered level per camera
/// (version 20+).
///
/// Sized by `camera_count`, not `image_count`.
pub(crate) fn colour_model_camera_response_covered_levels(
    camera_count: impl std::fmt::Display,
) -> String {
    format!("colour_model/camera_response_covered_levels.{camera_count}.float32.zst")
}

/// `colour_model/camera_response_status` — legend-indexed response status
/// code per camera (version 20+).
///
/// Sized by `camera_count`, not `image_count`.
pub(crate) fn colour_model_camera_response_status(camera_count: impl std::fmt::Display) -> String {
    format!("colour_model/camera_response_status.{camera_count}.uint8.zst")
}

/// `colour_model/point_view_direction_` — what the name of each of the two
/// view-direction term entries starts with.
///
/// The reader and verifier look for an entry with this prefix to refuse a
/// file older than version 21 carrying one.
pub(crate) fn colour_model_point_view_direction_prefix() -> &'static str {
    "colour_model/point_view_direction_"
}

/// `colour_model/point_view_direction_coefficients` — three view-direction
/// coefficients per point (version 21+).
///
/// Sized by `point_count`, not `image_count`.
pub(crate) fn colour_model_point_view_direction_coefficients(
    point_count: impl std::fmt::Display,
) -> String {
    format!("colour_model/point_view_direction_coefficients.{point_count}.3.float16.zst")
}

/// `colour_model/point_view_direction_status` — legend-indexed status code
/// per point (version 21+).
///
/// Sized by `point_count`, not `image_count`.
pub(crate) fn colour_model_point_view_direction_status(
    point_count: impl std::fmt::Display,
) -> String {
    format!("colour_model/point_view_direction_status.{point_count}.uint8.zst")
}

/// The two `colour_model/point_view_direction_*` entries of a file of
/// `point_count` points, in lexicographic path order, which is the order the
/// section's hash takes them in, after its other entries.
pub(crate) fn colour_model_point_view_direction_entries(
    point_count: impl std::fmt::Display + Copy,
) -> [String; 2] {
    [
        colour_model_point_view_direction_coefficients(point_count),
        colour_model_point_view_direction_status(point_count),
    ]
}

/// The three `colour_model/camera_response_*` entries of a file of
/// `camera_count` cameras, in lexicographic path order, which is the order
/// the section's hash takes them in, ahead of its other entries.
pub(crate) fn colour_model_camera_response_entries(
    camera_count: impl std::fmt::Display + Copy,
) -> [String; 3] {
    [
        colour_model_camera_response_covered_levels(camera_count),
        colour_model_camera_response_q2(camera_count),
        colour_model_camera_response_status(camera_count),
    ]
}
