// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Add photographs of the workspace to a reconstruction as unposed images.
//!
//! `specs/core/reconstruction/add-images.md` is the design. [`choose_camera`]
//! picks the camera a new image is read through, by the camera of the nearest
//! image of its sequence; [`add_images`] appends the images, each with the
//! values its photograph gives a `.sfmr` image row. Both are pure: a
//! reconstruction goes in, and the edit returns a new one.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use ndarray::{s, Array4};
use sfmtool_archive_io::{compare_image_names, image_name_parts, validate_image_name};
use sfmtool_sfmr_format::{ImageDepthStats, ObservedDepthStats};

use super::image_readings::{concurrent_decodes_for, map_at_most};
use super::thumbnail::thumbnail_from_rgb;
use super::{ImageSet, ObservationSource, SfmrImage, SfmrReconstruction};
use crate::camera::image::{image_dimensions, ImageU8};
use crate::camera::IntrinsicAdjustment;
use crate::features::sift::{image_readings_from_rgb, ImageReadings, ImageToGray};
use crate::patch::PatchCounter;
use crate::progress::Progress;
use crate::THUMBNAIL_SIZE;

/// Which camera [`choose_camera`] gives a new image, or why it gives none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CameraChoice {
    /// The camera of `image`, the image of the new image's sequence whose file
    /// number is nearest its own among those whose camera is the
    /// photograph's size.
    Sequence {
        /// The camera's index.
        camera: u32,
        /// The index of the sequence image whose camera it is.
        image: usize,
    },
    /// No image of the sequence has a camera of the photograph's size, and
    /// this is the one camera of the reconstruction that has it.
    OnlyCameraOfSize {
        /// The camera's index.
        camera: u32,
    },
    /// No image of the sequence has a camera of the photograph's size, and
    /// several cameras have it, so the caller chooses among them.
    Ambiguous {
        /// The cameras of the photograph's size, in index order.
        cameras: Vec<u32>,
    },
    /// No camera of the reconstruction has the photograph's size.
    NoCameraOfSize,
}

impl CameraChoice {
    /// The camera chosen, or `None` when the choice is ambiguous or no camera
    /// has the size.
    pub fn camera(&self) -> Option<u32> {
        match self {
            CameraChoice::Sequence { camera, .. } | CameraChoice::OnlyCameraOfSize { camera } => {
                Some(*camera)
            }
            CameraChoice::Ambiguous { .. } | CameraChoice::NoCameraOfSize => None,
        }
    }
}

/// The camera a photograph named `name`, `width` x `height` pixels in stored
/// pixel order, is read through when it is added to `image_set`.
///
/// A camera is a candidate only when its `width` and `height` equal the
/// photograph's, since its intrinsics are in pixels. The new image's
/// **sequence** is the images of `image_set` whose name has the same prefix
/// and the same suffix as `name` ([`image_name_parts`]): the same directory
/// and the same text around the file number. Among the images of the sequence
/// whose camera is a candidate, the one whose file number is nearest the new
/// image's gives its camera ([`CameraChoice::Sequence`]). Of two equally near,
/// one before and one after, the one before wins: a capture extended by a
/// later frame takes the camera of the frame it follows. Of two with the same
/// number (`f_01.jpg` and `f_1.jpg`), the first in the image name order wins.
///
/// When no image of the sequence has a candidate camera, as for a name with no
/// file number, which has no sequence, the choice is the one candidate camera
/// ([`CameraChoice::OnlyCameraOfSize`]), [`CameraChoice::Ambiguous`] when
/// there are several and [`CameraChoice::NoCameraOfSize`] when there are none.
///
/// File numbers are compared as `u128` values; a number too large for one is
/// compared with no other, so its image is treated as outside every
/// sequence.
///
/// # Example
///
/// ```
/// use sfmtool_core::reconstruction::add_images::{choose_camera, CameraChoice};
/// use sfmtool_core::SfmrReconstruction;
///
/// let recon = SfmrReconstruction::demo(10);
/// let camera = &recon.image_set.cameras[0];
/// let choice = choose_camera(&recon.image_set, "new.jpg", camera.width, camera.height);
/// assert_eq!(choice, CameraChoice::OnlyCameraOfSize { camera: 0 });
/// ```
pub fn choose_camera(image_set: &ImageSet, name: &str, width: u32, height: u32) -> CameraChoice {
    let fits = |camera: u32| {
        image_set
            .cameras
            .get(camera as usize)
            .is_some_and(|c| c.width == width && c.height == height)
    };
    let parts = image_name_parts(name);
    if let Some(number) = parts.number.and_then(file_number_value) {
        // (distance, after, index): smallest distance, then before, then the
        // image name order.
        let mut nearest: Option<(u128, bool, usize)> = None;
        for (index, image) in image_set.images.iter().enumerate() {
            if !fits(image.camera_index) {
                continue;
            }
            let other = image_name_parts(&image.name);
            if other.prefix != parts.prefix || other.suffix != parts.suffix {
                continue;
            }
            let Some(value) = other.number.and_then(file_number_value) else {
                continue;
            };
            let key = (value.abs_diff(number), value > number, index);
            let nearer = match nearest {
                None => true,
                Some((distance, after, best)) => match (key.0, key.1).cmp(&(distance, after)) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => {
                        compare_image_names(&image.name, &image_set.images[best].name).is_lt()
                    }
                },
            };
            if nearer {
                nearest = Some(key);
            }
        }
        if let Some((_, _, image)) = nearest {
            return CameraChoice::Sequence {
                camera: image_set.images[image].camera_index,
                image,
            };
        }
    }
    let cameras: Vec<u32> = (0..image_set.cameras.len() as u32)
        .filter(|&c| fits(c))
        .collect();
    match cameras.as_slice() {
        [] => CameraChoice::NoCameraOfSize,
        [camera] => CameraChoice::OnlyCameraOfSize { camera: *camera },
        _ => CameraChoice::Ambiguous { cameras },
    }
}

/// The value of a file number's digits, or `None` when it does not fit in a
/// `u128`.
fn file_number_value(digits: &str) -> Option<u128> {
    digits.parse().ok()
}

/// One photograph for [`add_images`] to add.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageToAdd {
    /// Its image name: its path relative to the workspace directory, with `/`
    /// between its components.
    pub name: String,
    /// The camera to read it through, or `None` for the one
    /// [`choose_camera`] chooses.
    pub camera: Option<u32>,
}

/// Why [`add_images`] added nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AddImagesError {
    /// The reconstruction groups its images into rig frames, and a new frame
    /// needs an image of every sensor.
    Rig,
    /// The reconstruction's observations are `.sift` feature indexes, whose
    /// per-image hashes name `.sift` files the new images do not have yet.
    SiftFiles,
    /// The reconstruction has no workspace directory to find photographs in.
    NoWorkspace,
    /// `name` is not an image name.
    InvalidName {
        /// The name given.
        name: String,
        /// Why it is not one ([`validate_image_name`]).
        reason: String,
    },
    /// The reconstruction already holds an image of this name.
    AlreadyPresent {
        /// The name given.
        name: String,
    },
    /// The name is given more than once.
    Repeated {
        /// The name given.
        name: String,
    },
    /// The photograph is missing or cannot be read or decoded.
    Photograph {
        /// The image name.
        name: String,
        /// The path tried.
        path: PathBuf,
        /// What went wrong.
        reason: String,
    },
    /// The camera named is past the reconstruction's cameras.
    UnknownCamera {
        /// The image name.
        name: String,
        /// The index given.
        camera: u32,
        /// How many cameras the reconstruction has.
        count: usize,
    },
    /// The camera named is not the photograph's size.
    CameraSize {
        /// The image name.
        name: String,
        /// The camera's index.
        camera: u32,
        /// The camera's width and height.
        camera_size: (u32, u32),
        /// The photograph's width and height.
        photograph_size: (u32, u32),
    },
    /// No camera was named, and several cameras of the photograph's size are
    /// left to choose from ([`CameraChoice::Ambiguous`]).
    AmbiguousCamera {
        /// The image name.
        name: String,
        /// The cameras of its size.
        cameras: Vec<u32>,
    },
    /// No camera was named, and none has the photograph's size.
    NoCameraOfSize {
        /// The image name.
        name: String,
        /// The photograph's width and height.
        photograph_size: (u32, u32),
    },
    /// The reconstruction's colour model has a calibrated image or a
    /// camera's curve and is not one record per image and one curve per
    /// camera, so its records cannot be carried to the result. No operation
    /// makes such a value; a caller that changed `ImageSet::images` or
    /// `ImageSet::cameras` in place without the model does.
    ColourModel {
        /// What does not fit.
        reason: String,
    },
    /// The caller asked the edit to stop, and it did.
    Cancelled,
}

impl fmt::Display for AddImagesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AddImagesError::Rig => write!(
                f,
                "the reconstruction groups its images into rig frames, and an image cannot be \
                 added to one: a new rig frame needs an image of every sensor"
            ),
            AddImagesError::SiftFiles => write!(
                f,
                "the reconstruction's observations are .sift feature indexes, and an image \
                 cannot be added to it; convert it to embedded patches first"
            ),
            AddImagesError::NoWorkspace => write!(
                f,
                "the reconstruction has no workspace directory to find photographs in"
            ),
            AddImagesError::InvalidName { name, reason } => write!(
                f,
                "{name:?} is not a path relative to the workspace directory: {reason}"
            ),
            AddImagesError::AlreadyPresent { name } => {
                write!(f, "{name} is already an image of the reconstruction")
            }
            AddImagesError::Repeated { name } => write!(f, "{name} is given more than once"),
            AddImagesError::Photograph { name, path, reason } => write!(
                f,
                "{name}: the photograph {} {reason}",
                path.display()
            ),
            AddImagesError::UnknownCamera {
                name,
                camera,
                count,
            } => write!(
                f,
                "{name}: camera {camera} does not exist; the reconstruction has {count} camera(s)"
            ),
            AddImagesError::CameraSize {
                name,
                camera,
                camera_size: (cw, ch),
                photograph_size: (w, h),
            } => write!(
                f,
                "{name}: the photograph is {w} x {h} pixels and camera {camera} is {cw} x {ch}"
            ),
            AddImagesError::AmbiguousCamera { name, cameras } => write!(
                f,
                "{name}: no image of its sequence has a camera of its size, and cameras {cameras:?} \
                 all have it; name the camera to read it through"
            ),
            AddImagesError::NoCameraOfSize {
                name,
                photograph_size: (w, h),
            } => write!(
                f,
                "{name}: no camera of the reconstruction is {w} x {h} pixels, the photograph's size"
            ),
            AddImagesError::ColourModel { reason } => write!(
                f,
                "the reconstruction's colour model does not fit its images and cameras, so \
                 its records cannot be kept: {reason}"
            ),
            AddImagesError::Cancelled => write!(
                f,
                "adding the images was cancelled before it had an answer, so nothing was produced"
            ),
        }
    }
}

impl std::error::Error for AddImagesError {}

/// One new image, checked and with its camera settled, before its photograph
/// is decoded.
struct Planned {
    name: String,
    camera: u32,
    path: PathBuf,
    size: (u32, u32),
}

/// What one photograph gives its image row.
struct FromPhotograph {
    image_file_hash: [u8; 16],
    readings: Option<ImageReadings>,
    thumbnail: Option<Vec<u8>>,
}

/// `recon` with `images` appended as unposed images, in the order given.
///
/// Each new image is the photograph `workspace_dir` joined with its name,
/// read through the camera it names or, where it names none, the camera
/// [`choose_camera`] chooses against the images `recon` holds. Its row is:
///
/// - a pose of NaN rotation and translation, so it is unposed
///   ([`SfmrImage::is_posed`]), and no observations;
/// - a zero intrinsic adjustment, which reads it through its camera exactly;
/// - its sharpness and gradient structure tensor, computed from the
///   photograph through the reconstruction's `image_to_gray`; none where the
///   value records no conversion, as a value a solve built does not, since no
///   image of it holds one and a save gathers them all;
/// - the XXH128 of the photograph's bytes in `image_file_hashes`;
/// - its thumbnail, the photograph resized by [`thumbnail_from_rgb`], when the
///   reconstruction carries thumbnails;
/// - the depth statistics of an image that observes nothing: a count of zero,
///   no depths, and a histogram of zeros.
///
/// The existing images keep their indexes, so nothing that names an image by
/// index (the tracks, the point constraints, the endpoints of the distances and
/// the vertices of the edges) changes, and every point and observation is
/// carried over as it is.
///
/// Every refusal but a photograph whose pixels do not decode, or decode to
/// another size than its header states, is checked before any photograph is
/// decoded, from the names, the cameras and each photograph's header, and the
/// first refusal refuses the whole call, naming its image. An empty `images` returns `recon` unchanged,
/// with its content hashes.
///
/// Each photograph is decoded once, for its readings and thumbnail, at most as
/// many at once as fit in half of physical memory, the rule
/// [`SfmrReconstruction::gather_image_readings`] decodes by. `progress` counts
/// the photographs and is checked for a cancel before each.
///
/// # Errors
///
/// [`AddImagesError::Rig`] for a value with rig frames,
/// [`AddImagesError::SiftFiles`] for a `sift_files` value and
/// [`AddImagesError::NoWorkspace`] for one with no workspace directory; for
/// an image, [`AddImagesError::InvalidName`], [`AddImagesError::AlreadyPresent`],
/// [`AddImagesError::Repeated`], [`AddImagesError::Photograph`],
/// [`AddImagesError::UnknownCamera`], [`AddImagesError::CameraSize`],
/// [`AddImagesError::AmbiguousCamera`] and [`AddImagesError::NoCameraOfSize`];
/// [`AddImagesError::ColourModel`] for a value whose fitted colour model is
/// not in step with its images and cameras;
/// and [`AddImagesError::Cancelled`] when `progress` is cancelled.
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::reconstruction::add_images::{add_images, ImageToAdd};
/// # fn run(recon: &sfmtool_core::SfmrReconstruction)
/// # -> Result<(), Box<dyn std::error::Error>> {
/// let added = add_images(
///     recon,
///     &[ImageToAdd { name: "frames/frame_0042.jpg".into(), camera: None }],
///     &Progress::none(),
/// )?;
/// assert!(!added.image_set.images.last().unwrap().is_posed());
/// # Ok(())
/// # }
/// ```
pub fn add_images(
    recon: &SfmrReconstruction,
    images: &[ImageToAdd],
    progress: &Progress<'_>,
) -> Result<SfmrReconstruction, AddImagesError> {
    if images.is_empty() {
        return Ok(recon.clone());
    }
    if recon.image_set.rig_frame_data.is_some() {
        return Err(AddImagesError::Rig);
    }
    if !matches!(
        recon.point_set.observations,
        ObservationSource::EmbeddedPatches { .. }
    ) {
        return Err(AddImagesError::SiftFiles);
    }
    if recon.workspace_dir.as_os_str().is_empty() {
        return Err(AddImagesError::NoWorkspace);
    }
    let planned = plan(recon, images)?;
    // An added image is not calibrated: it holds the identity colour record
    // until a calibration fits it. Every other record and every camera's
    // curve is carried as it is. Settled before any photograph is read, so
    // a model that cannot be carried refuses the call at once.
    let old_images = recon.image_set.images.len();
    let carried: Vec<Option<usize>> = (0..old_images + planned.len())
        .map(|i| (i < old_images).then_some(i))
        .collect();
    let every_camera: Vec<Option<usize>> = (0..recon.image_set.cameras.len()).map(Some).collect();
    let colour_model = recon
        .image_set
        .colour_model_in_step()
        .rearranged(&carried, &every_camera)
        .map_err(|e| AddImagesError::ColourModel {
            reason: e.to_string(),
        })?;

    let image_to_gray = recon.image_set.image_to_gray.as_ref();
    let thumbnails = recon.image_set.thumbnails_y_x_rgb.is_some();
    let counter = PatchCounter::new(planned.len(), "image", progress);
    let k = concurrent_decodes_for(planned.iter().map(|p| Some(p.size))).clamp(1, planned.len());
    let decoded = map_at_most(&planned, k, |image| {
        if progress.is_cancelled() {
            return Err(AddImagesError::Cancelled);
        }
        let found = read_photograph(image, image_to_gray, thumbnails);
        counter.finished();
        found
    });
    progress
        .check_cancel()
        .map_err(|_| AddImagesError::Cancelled)?;
    let decoded = decoded.into_iter().collect::<Result<Vec<_>, _>>()?;

    let mut out = recon.clone_for_edit();
    let image_set = &mut out.image_set;
    let old_count = image_set.images.len();
    let new_count = old_count + planned.len();
    for (image, read) in planned.iter().zip(&decoded) {
        image_set.images.push(SfmrImage {
            name: image.name.clone(),
            camera_index: image.camera,
            quaternion_wxyz: nalgebra::UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
            )),
            translation_xyz: nalgebra::Vector3::from_element(f64::NAN),
            intrinsic_adjustment: IntrinsicAdjustment::default(),
            readings: read.readings,
        });
        image_set.depth_statistics.images.push(nothing_observed());
        image_set.depth_histogram_counts.push(vec![
            0;
            image_set.depth_statistics.num_histogram_buckets
                as usize
        ]);
    }
    image_set.colour_model = colour_model;
    if let Some(old) = &image_set.thumbnails_y_x_rgb {
        let mut column = Array4::<u8>::zeros((new_count, THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3));
        column.slice_mut(s![..old_count, .., .., ..]).assign(&**old);
        for (k, read) in decoded.iter().enumerate() {
            let pixels = read
                .thumbnail
                .as_ref()
                .expect("a row is made for every photograph when the column is present");
            let thumbnail =
                ndarray::ArrayView3::from_shape((THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3), pixels)
                    .expect("thumbnail_from_rgb makes a full square of RGB pixels");
            column
                .slice_mut(s![old_count + k, .., .., ..])
                .assign(&thumbnail);
        }
        image_set.thumbnails_y_x_rgb = Some(Arc::new(column));
    }
    if let ObservationSource::EmbeddedPatches { image_file_hashes } =
        &mut out.point_set.observations
    {
        image_file_hashes.extend(decoded.iter().map(|read| read.image_file_hash));
    }
    out.metadata.image_count = new_count as u32;
    out.rebuild_derived_fields();
    Ok(out)
}

/// Each image of `images` checked, with its camera settled, in order; or the
/// first refusal.
fn plan(recon: &SfmrReconstruction, images: &[ImageToAdd]) -> Result<Vec<Planned>, AddImagesError> {
    let present: std::collections::HashSet<&str> = recon
        .image_set
        .images
        .iter()
        .map(|image| image.name.as_str())
        .collect();
    let mut given = std::collections::HashSet::new();
    let mut planned = Vec::with_capacity(images.len());
    for image in images {
        let name = &image.name;
        validate_image_name(name).map_err(|reason| AddImagesError::InvalidName {
            name: name.clone(),
            reason,
        })?;
        if present.contains(name.as_str()) {
            return Err(AddImagesError::AlreadyPresent { name: name.clone() });
        }
        if !given.insert(name.as_str()) {
            return Err(AddImagesError::Repeated { name: name.clone() });
        }
        let path = recon.workspace_dir.join(name);
        let photograph = |reason: String| AddImagesError::Photograph {
            name: name.clone(),
            path: path.clone(),
            reason,
        };
        if !path.is_file() {
            return Err(photograph("does not exist".into()));
        }
        let size =
            image_dimensions(&path).map_err(|e| photograph(format!("cannot be read: {e}")))?;
        let cameras = &recon.image_set.cameras;
        let camera = match image.camera {
            Some(camera) => {
                let Some(intrinsics) = cameras.get(camera as usize) else {
                    return Err(AddImagesError::UnknownCamera {
                        name: name.clone(),
                        camera,
                        count: cameras.len(),
                    });
                };
                let camera_size = (intrinsics.width, intrinsics.height);
                if camera_size != size {
                    return Err(AddImagesError::CameraSize {
                        name: name.clone(),
                        camera,
                        camera_size,
                        photograph_size: size,
                    });
                }
                camera
            }
            None => match choose_camera(&recon.image_set, name, size.0, size.1) {
                CameraChoice::Sequence { camera, .. }
                | CameraChoice::OnlyCameraOfSize { camera } => camera,
                CameraChoice::Ambiguous { cameras } => {
                    return Err(AddImagesError::AmbiguousCamera {
                        name: name.clone(),
                        cameras,
                    })
                }
                CameraChoice::NoCameraOfSize => {
                    return Err(AddImagesError::NoCameraOfSize {
                        name: name.clone(),
                        photograph_size: size,
                    })
                }
            },
        };
        planned.push(Planned {
            name: name.clone(),
            camera,
            path,
            size,
        });
    }
    Ok(planned)
}

/// The photograph of `image` read once: the hash of its bytes, and from its
/// one decode its readings under `image_to_gray` when given and its thumbnail
/// when `thumbnail`.
fn read_photograph(
    image: &Planned,
    image_to_gray: Option<&ImageToGray>,
    thumbnail: bool,
) -> Result<FromPhotograph, AddImagesError> {
    let photograph = |reason: String| AddImagesError::Photograph {
        name: image.name.clone(),
        path: image.path.clone(),
        reason,
    };
    let bytes =
        std::fs::read(&image.path).map_err(|e| photograph(format!("cannot be read: {e}")))?;
    let image_file_hash = xxhash_rust::xxh3::xxh3_128(&bytes).to_be_bytes();
    let rgb =
        ImageU8::decode_rgb(&bytes).map_err(|e| photograph(format!("cannot be decoded: {e}")))?;
    drop(bytes);
    let size = (rgb.width(), rgb.height());
    // The camera was matched to the header's size; a file whose pixels differ
    // from its header would be read through a camera of another size.
    if size != image.size {
        return Err(photograph(format!(
            "decodes to {} x {} pixels, where its header says {} x {}",
            size.0, size.1, image.size.0, image.size.1
        )));
    }
    let readings = image_to_gray
        .map(|conversion| image_readings_from_rgb(size.0, size.1, rgb.data(), conversion))
        .transpose()
        .map_err(|e| photograph(format!("gives no image readings: {e}")))?;
    let thumbnail =
        thumbnail.then(|| thumbnail_from_rgb(rgb.data(), size.0 as usize, size.1 as usize));
    Ok(FromPhotograph {
        image_file_hash,
        readings,
        thumbnail,
    })
}

/// The depth statistics of an image that observes no point, as the format
/// gives them.
fn nothing_observed() -> ImageDepthStats {
    ImageDepthStats {
        histogram_min_z: None,
        histogram_max_z: None,
        observed: ObservedDepthStats {
            count: 0,
            infinity_count: 0,
            min_z: None,
            max_z: None,
            median_z: None,
            mean_z: None,
        },
    }
}

#[cfg(test)]
mod tests;
