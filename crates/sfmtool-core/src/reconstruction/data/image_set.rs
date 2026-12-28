// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The image side of a reconstruction: the cameras, the posed images, and
//! everything measured per image.

use std::borrow::Cow;
use std::sync::Arc;

use ndarray::Array4;
use sfmtool_sfmr_format::{
    parse_per_image_adjustment_names, AnnotationsData, DepthStatistics, MeasurementsData,
    RigFrameData, PER_IMAGE_ADJUSTMENT_NAMES,
};

use crate::camera::{
    CameraIntrinsics, ImageIntrinsicsList, IntrinsicAdjustment, RollingShutterScanlines,
};
use crate::features::sift::{ImageReadings, ImageToGray};
use crate::reconstruction::colour_model::{ColourModelError, StoredColourModel};

use super::SfmrImage;

/// Which parts of one camera's intrinsics vary per image, and the camera's
/// rolling-shutter scanlines setting: the in-memory form of the camera's
/// `per_image_adjustments` and `rolling_shutter_scanlines` keys in an `.sfmr`
/// file.
///
/// A flag that is set says the camera's images carry their own adjustment of
/// that parameter, so a zero there was solved for rather than never enabled.
/// The default varies nothing and has no scanlines setting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PerImageAdjustments {
    /// Each image of the camera has its own focal scale.
    pub focal: bool,
    /// Each image of the camera has its own principal-point offset.
    pub principal_point: bool,
    /// Each image of the camera has its own radial correction, added to the
    /// camera's spline. Only an `SFMTOOL_PINHOLE` camera sets it.
    pub radial_bspline: bool,
    /// Each image of the camera has its own rolling-shutter rates, read on
    /// [`Self::rolling_shutter_scanlines`], which a camera that sets this
    /// has.
    pub rolling_shutter: bool,
    /// Whether the camera's sensor reads one row or one column at a time, or
    /// `None` where that is not known. Allowed without
    /// [`Self::rolling_shutter`], so a known setting is kept before any rates
    /// are solved.
    pub rolling_shutter_scanlines: Option<RollingShutterScanlines>,
}

impl PerImageAdjustments {
    /// Whether the camera varies anything per image. The scanlines setting
    /// alone varies nothing.
    pub fn any(&self) -> bool {
        self.focal || self.principal_point || self.radial_bspline || self.rolling_shutter
    }

    /// Whether this entry says anything a save writes: a flag, or a
    /// scanlines setting.
    pub fn is_set(&self) -> bool {
        self.any() || self.rolling_shutter_scanlines.is_some()
    }

    /// The flags a camera's stored `per_image_adjustments` list names, with
    /// no scanlines setting, or a message saying why the list is not one the
    /// format allows.
    pub fn from_names<S: AsRef<str>>(names: &[S]) -> Result<Self, String> {
        let [focal, principal_point, radial_bspline, rolling_shutter] =
            parse_per_image_adjustment_names(names)?;
        Ok(Self {
            focal,
            principal_point,
            radial_bspline,
            rolling_shutter,
            rolling_shutter_scanlines: None,
        })
    }

    /// The camera's stored `per_image_adjustments` list: the set flags'
    /// names, in the format's order, and empty when none is set.
    pub fn names(&self) -> Vec<String> {
        [
            self.focal,
            self.principal_point,
            self.radial_bspline,
            self.rolling_shutter,
        ]
        .into_iter()
        .zip(PER_IMAGE_ADJUSTMENT_NAMES)
        .filter(|&(set, _)| set)
        .map(|(_, name)| name.to_string())
        .collect()
    }
}

/// The cameras, the posed images, and the per-image columns -- one half of a
/// [`SfmrReconstruction`](super::SfmrReconstruction), the half a point never
/// belongs to.
///
/// Everything here is addressed by image index, so an operation that adds,
/// drops or reorders images works on this set and an operation that only
/// moves points leaves it alone. The columns are parallel to `images`, except
/// `cameras` and `per_image_adjustments`, which `SfmrImage::camera_index`
/// indexes into, `rig_frame_data`, which groups images into rig frames,
/// `measurements`, which records physical distances between pixel pairs in
/// `images`, `annotations`, whose edges are drawn through pixels of `images`,
/// and the colour model, which holds one record per image and one
/// vignetting curve per camera.
#[derive(Clone)]
pub struct ImageSet {
    /// Camera intrinsic parameters, indexed by `SfmrImage::camera_index`.
    pub cameras: Vec<CameraIntrinsics>,
    /// Per camera, which parts of its intrinsics vary per image and its
    /// rolling-shutter scanlines setting, parallel to `cameras`; or empty when
    /// no camera varies anything or has a setting, the way an empty
    /// `BundleAdjustOptions::releases` means every camera held. An edit that
    /// adds or removes cameras keeps it in step with `cameras`.
    ///
    /// The adjustments themselves are on the images,
    /// [`SfmrImage::intrinsic_adjustment`]; these flags say which of them a
    /// save writes as solved values, the cameras' `per_image_adjustments` key.
    pub per_image_adjustments: Vec<PerImageAdjustments>,
    /// Registered images with poses.
    pub images: Vec<SfmrImage>,
    /// `(N, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)` RGB thumbnails of the source
    /// images (see [`crate::THUMBNAIL_SIZE`]), or `None` for a reconstruction
    /// without them. Whole or absent: row `i` is a downscale of the photograph
    /// `images[i]` names, and nothing fills the column in on load.
    ///
    /// Behind an [`Arc`] because it is one of the two columns that dominate a
    /// reconstruction's memory, so two reconstructions that agree on their
    /// thumbnails share one copy. Nothing writes through it: a producer that
    /// changes the thumbnails builds a new array and wraps it.
    pub thumbnails_y_x_rgb: Option<Arc<Array4<u8>>>,
    /// The grey conversion every image's [`SfmrImage::readings`] row was
    /// computed through, the `image_to_gray` a save records; `None` when no
    /// image holds a row, as for a value a solve or an import built. One
    /// conversion covers every row, because readings computed
    /// through different conversions do not compare, so an edit that brings in
    /// an image whose row was computed through another drops that row.
    pub image_to_gray: Option<ImageToGray>,
    /// Per-image depth statistics.
    pub depth_statistics: DepthStatistics,
    /// Depth histogram counts: `depth_histogram_counts[i]` has
    /// `num_histogram_buckets` entries.
    pub depth_histogram_counts: Vec<Vec<u32>>,
    /// Rig definitions and frame groupings. `None` when no multi-camera rigs.
    pub rig_frame_data: Option<RigFrameData>,
    /// The measurements stored with the reconstruction, one field per kind:
    /// [`MeasurementsData::distance`] holds the physical distance measurements
    /// between pairs of points observed in `images`. Every kind `None` (the
    /// default) when the reconstruction carries no measurements.
    pub measurements: MeasurementsData,
    /// The geometric annotations stored with the reconstruction, one field
    /// per kind: [`AnnotationsData::edge`] holds the edges drawn in the
    /// photographs, each vertex a pixel of one of `images`. Every kind `None`
    /// (the default) when the reconstruction carries no annotations.
    ///
    /// A vertex names its image by index, so an edit that drops or reorders
    /// images gives each vertex its image's new index
    /// ([`SfmrReconstruction::subset_by_image_indices`](super::SfmrReconstruction::subset_by_image_indices)),
    /// and an edit that keeps every image at its index carries the edges as
    /// they are.
    pub annotations: AnnotationsData,
    /// The colour model: one record per image and one vignetting curve per
    /// camera, with each record's standard error and what the last joint
    /// calibration measured. The identity model, no image calibrated, until
    /// a calibration is stored.
    ///
    /// It is in step with `images` and `cameras`: an edit that adds,
    /// removes or reorders either carries it with
    /// [`StoredColourModel::rearranged`]. A value whose lists a caller
    /// replaced in place holds a model of the old counts;
    /// [`Self::colour_model_in_step`] says what that stands for, and a save
    /// refuses a model with a fitted value and another image or camera
    /// count. Read it with [`Self::colour_model`] and replace it with
    /// [`SfmrReconstruction::set_colour_model`](super::SfmrReconstruction::set_colour_model).
    pub(crate) colour_model: StoredColourModel,
}

impl ImageSet {
    /// Number of registered images.
    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    /// Number of physical distance measurements (`0` when
    /// [`MeasurementsData::distance`] is `None`).
    pub fn distance_measurement_count(&self) -> usize {
        self.measurements.distance_measurement_count()
    }

    /// Number of edges drawn in the photographs (`0` when
    /// [`AnnotationsData::edge`] is `None`).
    pub fn annotation_edge_count(&self) -> usize {
        self.annotations.annotation_edge_count()
    }

    /// Number of vertices of all the edges together (`0` when there are no
    /// edges).
    pub fn edge_vertex_count(&self) -> usize {
        self.annotations.edge_vertex_count()
    }

    /// Whether every image holds a [`SfmrImage::readings`] row under
    /// [`Self::image_to_gray`], so that a save writes the image readings as
    /// they stand. An image set with no images holds them when it records a
    /// conversion.
    pub fn has_image_readings(&self) -> bool {
        self.image_to_gray.is_some() && self.images.iter().all(|im| im.readings.is_some())
    }

    /// The `.sfmr` image-readings columns of these images, or `None` unless
    /// every image holds a row ([`Self::has_image_readings`]).
    pub fn image_reading_columns(&self) -> Option<sfmtool_sfmr_format::ImageReadingColumns> {
        if !self.has_image_readings() {
            return None;
        }
        let image_to_gray = self.image_to_gray.as_ref()?;
        let rows: Vec<ImageReadings> = self.images.iter().filter_map(|im| im.readings).collect();
        Some(crate::reconstruction::image_readings::image_reading_columns(image_to_gray, &rows))
    }

    /// Number of camera models.
    pub fn camera_count(&self) -> usize {
        self.cameras.len()
    }

    /// The colour model of these images and cameras, as held.
    pub fn colour_model(&self) -> &StoredColourModel {
        &self.colour_model
    }

    /// The colour model a save writes and an edit carries: the model held,
    /// or, where that is an identity model of other counts than this set's,
    /// the identity model of this set's counts.
    ///
    /// The fields `images` and `cameras` are public, and a caller that
    /// replaces either in place leaves the model at the old counts. An
    /// identity model says nothing was fitted whatever its counts, so it
    /// stands for the identity model of the lists as they are. A model with
    /// a calibrated image or a camera's curve does not: its rows belong to
    /// the images and cameras it was fitted for, so it is returned as held,
    /// and a save refuses it.
    pub fn colour_model_in_step(&self) -> Cow<'_, StoredColourModel> {
        let model = self.colour_model.model();
        let in_step = model.images().len() == self.images.len()
            && model.vignetting().len() == self.cameras.len();
        if in_step || !self.colour_model.is_identity() {
            Cow::Borrowed(&self.colour_model)
        } else {
            Cow::Owned(StoredColourModel::identity(
                self.images.len(),
                self.cameras.len(),
            ))
        }
    }

    /// Replace the colour model. [`SfmrReconstruction::set_colour_model`] is
    /// the call for a whole reconstruction, whose points hold view-direction
    /// terms that belong to the model.
    ///
    /// [`SfmrReconstruction::set_colour_model`]: super::SfmrReconstruction::set_colour_model
    ///
    /// # Errors
    ///
    /// [`ColourModelError::Counts`] where `model` does not hold one record
    /// per image and one vignetting curve per camera of this set; the model
    /// held is then left as it is.
    pub(crate) fn set_colour_model(
        &mut self,
        model: StoredColourModel,
    ) -> Result<(), ColourModelError> {
        let (model_images, model_cameras) = (
            model.model().images().len(),
            model.model().vignetting().len(),
        );
        if model_images != self.images.len() || model_cameras != self.cameras.len() {
            return Err(ColourModelError::Counts {
                model_images,
                model_cameras,
                images: self.images.len(),
                cameras: self.cameras.len(),
            });
        }
        self.colour_model = model;
        Ok(())
    }

    /// The intrinsics image `image_index` was taken with: its camera's, with
    /// the image's intrinsic adjustment applied, its radial correction added to
    /// the camera's spline and its rolling-shutter rates read on the camera's
    /// scanlines setting ([`CameraIntrinsics::with_adjustment`]). Borrowed
    /// when the adjustment is all zero, which is every image of a file without
    /// adjustments.
    ///
    /// # Panics
    ///
    /// Panics when `image_index` is past the images, the image's camera index
    /// past the cameras, or the adjustment is one
    /// [`CameraIntrinsics::with_adjustment`] cannot apply to the camera
    /// (`SfmrReconstruction::from_sfmr_data` refuses those).
    pub fn image_intrinsics(&self, image_index: usize) -> Cow<'_, CameraIntrinsics> {
        let image = &self.images[image_index];
        let c = image.camera_index as usize;
        let camera = &self.cameras[c];
        if image.intrinsic_adjustment.is_zero() {
            Cow::Borrowed(camera)
        } else {
            Cow::Owned(
                camera.with_adjustment(
                    &image.intrinsic_adjustment,
                    self.camera_per_image_adjustments(c)
                        .rolling_shutter_scanlines,
                ),
            )
        }
    }

    /// Whether every image can be read through its intrinsics, or a message
    /// naming the first that cannot: its camera index is past the cameras, its
    /// camera carries a rolling shutter the projection cannot apply
    /// ([`CameraIntrinsics::check_rolling_shutter`]), or its adjustment is one
    /// its camera cannot take with the camera's scanlines setting
    /// ([`CameraIntrinsics::check_adjustment`]).
    ///
    /// [`Self::image_intrinsics`] and the projection methods panic on what this
    /// refuses, so an edit that pairs images with other cameras, or changes a
    /// camera, its flags or its scanlines setting, calls this before anything
    /// projects.
    pub fn check_image_intrinsics(&self) -> Result<(), String> {
        for (c, camera) in self.cameras.iter().enumerate() {
            camera
                .check_rolling_shutter()
                .map_err(|e| format!("camera {c}: {e}"))?;
        }
        for (i, image) in self.images.iter().enumerate() {
            let c = image.camera_index as usize;
            let Some(camera) = self.cameras.get(c) else {
                return Err(format!(
                    "image {i} ({}): camera index {c} is past the {} cameras",
                    image.name,
                    self.cameras.len()
                ));
            };
            camera
                .check_adjustment(
                    &image.intrinsic_adjustment,
                    self.camera_per_image_adjustments(c)
                        .rolling_shutter_scanlines,
                )
                .map_err(|e| format!("image {i} ({}): {e}", image.name))?;
        }
        Ok(())
    }

    /// Check that no two images have the same name, or return a message
    /// naming the first repeat and the image it repeats
    /// ([`sfmtool_archive_io::validate_unique_image_names`]).
    ///
    /// An image appears in a reconstruction once, as in a `.sfmr` file, whose
    /// writer and reader refuse a repeated name, so code that finds an image
    /// by its name finds that one image. An edit that sets the names, or adds
    /// images, calls this before anything looks an image up by name.
    pub fn check_unique_image_names(&self) -> Result<(), String> {
        let names: Vec<&str> = self
            .images
            .iter()
            .map(|image| image.name.as_str())
            .collect();
        sfmtool_archive_io::validate_unique_image_names(&names)
    }

    /// Check that the thumbnail column, when there is one, is shaped
    /// `(N, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)` for `N` images: one square RGB
    /// row per image ([`crate::THUMBNAIL_SIZE`]). Returns a message naming the
    /// column, its shape and the image count when it is not.
    ///
    /// The in-memory form of the shape the `.sfmr` writer and reader check; a
    /// value read from a file always passes.
    pub fn validate_thumbnail_column(&self) -> Result<(), String> {
        let Some(thumbnails) = &self.thumbnails_y_x_rgb else {
            return Ok(());
        };
        let n = self.images.len();
        let s = crate::THUMBNAIL_SIZE;
        if thumbnails.shape() != [n, s, s, 3] {
            return Err(format!(
                "thumbnails_y_x_rgb has shape {:?}, not [{n}, {s}, {s}, 3]: one {s} x {s} RGB \
                 thumbnail per image, for {n} images",
                thumbnails.shape()
            ));
        }
        Ok(())
    }

    /// Every camera's rolling-shutter scanlines setting, one per camera: the
    /// list [`ImageIntrinsicsList::new`] and the bundle adjustment read the
    /// images' rates on.
    pub fn rolling_shutter_scanlines(&self) -> Vec<Option<RollingShutterScanlines>> {
        (0..self.cameras.len())
            .map(|c| {
                self.camera_per_image_adjustments(c)
                    .rolling_shutter_scanlines
            })
            .collect()
    }

    /// [`Self::image_intrinsics`] of every image, in image order: what a loop
    /// over observations of many images reads, so that an adjusted camera is
    /// built once per image rather than once per observation.
    pub fn all_image_intrinsics(&self) -> Vec<Cow<'_, CameraIntrinsics>> {
        (0..self.images.len())
            .map(|i| self.image_intrinsics(i))
            .collect()
    }

    /// Every image's intrinsics as a camera list and a per-image index into
    /// it, for a routine that takes a camera list and a per-image camera
    /// column. Borrows the cameras when no image has a non-zero adjustment.
    ///
    /// # Panics
    ///
    /// Panics when an image with a non-zero adjustment names a camera past the
    /// cameras.
    pub fn image_intrinsics_list(&self) -> ImageIntrinsicsList<'_> {
        let image_camera: Vec<u32> = self.images.iter().map(|i| i.camera_index).collect();
        let adjustments: Vec<IntrinsicAdjustment> =
            self.images.iter().map(|i| i.intrinsic_adjustment).collect();
        ImageIntrinsicsList::new(
            &self.cameras,
            image_camera,
            &adjustments,
            &self.rolling_shutter_scanlines(),
        )
    }

    /// Which parts of camera `camera_index`'s intrinsics vary per image, and
    /// its scanlines setting: nothing when [`Self::per_image_adjustments`] is
    /// empty or does not reach that camera.
    pub fn camera_per_image_adjustments(&self, camera_index: usize) -> PerImageAdjustments {
        self.per_image_adjustments
            .get(camera_index)
            .copied()
            .unwrap_or_default()
    }

    /// The unit world-space ray `pixel` states in image `image_index`, or
    /// `None` when the index is past the set or the camera model has no ray
    /// there.
    ///
    /// The pose and the image's intrinsics ([`Self::image_intrinsics`]) are
    /// both this set's, so every edit that
    /// triangulates a track -- a shortened one, or one whose camera moved --
    /// assembles its rays here rather than each spelling the pixel-to-world
    /// chain out again.
    pub fn world_ray(&self, image_index: usize, pixel: [f64; 2]) -> Option<nalgebra::Vector3<f64>> {
        let image = self.images.get(image_index)?;
        self.cameras.get(image.camera_index as usize)?;
        let camera = self.image_intrinsics(image_index);
        let ray = camera.pixel_to_ray(pixel[0], pixel[1])?;
        let cam = nalgebra::Vector3::new(ray[0], ray[1], ray[2]);
        if !cam.iter().all(|c| c.is_finite()) || cam.norm() <= 0.0 {
            return None;
        }
        Some((image.quaternion_wxyz.inverse() * cam).normalize())
    }

    /// The distance from the camera-cloud centroid to `position`: what a patch
    /// frame's angular extent is multiplied by to become a world one there, and
    /// what a world extent is divided by to become an angular one.
    ///
    /// The reference is the mean of **every** posed camera centre in the set
    /// rather than of the ones that see any particular point, because that is
    /// the reference
    /// [`SfmrReconstruction::materialize_points_at_infinity`](super::SfmrReconstruction::materialize_points_at_infinity)
    /// places a bearing at. Every edit that resizes a patch frame measures from
    /// here, so their conversions cancel exactly rather than to within which
    /// images happen to be in a track.
    ///
    /// Each call sums the camera centres again. A caller measuring many points
    /// against one set takes [`Self::camera_centroid`] once and measures each
    /// point with [`Self::placement_scale_from`], which gives the same number.
    pub fn placement_scale(&self, position: &nalgebra::Point3<f64>) -> f64 {
        Self::placement_scale_from(&self.camera_centroid(), position)
    }

    /// The mean of the camera centres of the set's posed images, the
    /// reference [`Self::placement_scale`] measures from; the origin for a
    /// set with no posed image.
    ///
    /// An unposed image, one whose stored rotation or translation is not
    /// finite, has no centre. Counting its placeholder would make the centroid
    /// `NaN`, and every distance measured from it with it.
    pub fn camera_centroid(&self) -> nalgebra::Point3<f64> {
        let mut centroid = nalgebra::Vector3::zeros();
        let mut posed = 0usize;
        for image in &self.images {
            if image.is_posed() {
                centroid += image.camera_center().coords;
                posed += 1;
            }
        }
        if posed > 0 {
            centroid /= posed as f64;
        }
        nalgebra::Point3::from(centroid)
    }

    /// The placement distance of `position` from a `centroid` that
    /// [`Self::camera_centroid`] gave: [`Self::placement_scale`] with the
    /// centroid computed once by the caller, so measuring every point of a
    /// value costs one pass over the images rather than one per point.
    pub fn placement_scale_from(
        centroid: &nalgebra::Point3<f64>,
        position: &nalgebra::Point3<f64>,
    ) -> f64 {
        (position.coords - centroid.coords).norm()
    }
}
