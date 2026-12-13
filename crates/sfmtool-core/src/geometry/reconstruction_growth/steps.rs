// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The steps reconstruction growth is built from, each a function of the
//! observation arrays and the current points: count each image's observations
//! of finite points ([`count_observations_of_finite_points`]), gather one
//! image's 2D-3D correspondences ([`gather_image_correspondences`]), score a
//! pose against correspondences ([`pose_inlier_fraction`]), and triangulate
//! the points that have no row yet ([`triangulate_unplaced_points`]). See
//! `specs/core/geometry/growth-steps.md`.
//!
//! The observations are parallel arrays, one entry per observation: the point
//! observed (`point_indexes`), the image observing it (`image_indexes`) and
//! the observed pixel (`uv`, full image coordinates). The points are one row
//! per point: a row whose first coordinate is not finite (NaN, or positive or
//! negative infinity) is **unplaced**, the point having no estimate yet; any
//! other row is **placed**, and is a
//! position, or a unit world-frame direction where `point_at_infinity` marks
//! it. A placed row that is a position is a **finite point**, the only kind a
//! resection can use: a direction has no position for a camera centre to be
//! solved against.
//!
//! Each public function checks its arrays and returns a
//! [`GrowthStepError`] rather than panicking. `grow_reconstruction`
//! and `resect_images_batch` run the same loops through the unchecked
//! functions beside them, on arrays they have checked once.

use nalgebra::{Point3, UnitQuaternion, Vector3};

use crate::geometry::pose_residual::pose_residual_norm;
use crate::progress::Cancelled;
use crate::reconstruction::triangulation::triangulate_batch;
use crate::CameraIntrinsics;

/// The most images [`count_observations_of_finite_points`] counts: 2²⁷, one
/// GiB of 8-byte counts, the size
/// [`MAX_GRID_CELLS`](crate::analysis::observation_coverage::MAX_GRID_CELLS)
/// allows one coverage grid. The function refuses a larger `image_count`
/// rather than ask for the memory.
pub const MAX_COUNTED_IMAGES: usize = 1 << 27;

/// What a growth step refuses: input that does not fit, or a result it
/// cannot allocate.
#[derive(Debug, Clone, PartialEq)]
pub enum GrowthStepError {
    /// An array's length differs from that of `reference`, the array it is
    /// parallel to.
    Length {
        /// The array whose length is wrong.
        array: &'static str,
        /// Its length.
        len: usize,
        /// The array it is parallel to.
        reference: &'static str,
        /// That array's length.
        expected: usize,
    },
    /// `point_indexes[index]` is not below the number of `points` rows.
    PointIndex {
        /// The first such observation.
        index: usize,
        /// The point it names.
        point: u32,
        /// The number of `points` rows.
        point_count: usize,
    },
    /// `image_indexes[index]` is not below the number of images.
    ImageIndex {
        /// The first such observation.
        index: usize,
        /// The image it names.
        image: u32,
        /// The number of images.
        image_count: usize,
    },
    /// `point_indexes[index]` is less than the entry before it, so the
    /// observations of a point are not one contiguous run.
    PointIndexesDecrease {
        /// The first entry that decreases.
        index: usize,
    },
    /// The camera carries a rolling shutter the projection cannot apply
    /// (`CameraIntrinsics::check_rolling_shutter`), with the reason.
    Camera(String),
    /// `image_count` is more than [`MAX_COUNTED_IMAGES`].
    ImageCountTooLarge {
        /// The image count asked for.
        image_count: usize,
    },
    /// The counts of `image_count` images could not be allocated.
    OutOfMemory {
        /// The image count asked for.
        image_count: usize,
    },
    /// The covisibility covers another number of images than the poses.
    CovisibilityImageCount {
        /// The number of images the covisibility covers.
        covisibility_images: usize,
        /// The number of images the poses are given for.
        image_count: usize,
    },
    /// A posed image's quaternion or translation has a component that is not
    /// finite.
    NonFinitePose {
        /// The first such image.
        image: usize,
    },
    /// The acceptance gate is negative or not finite.
    AcceptGate {
        /// Its value.
        value: f64,
    },
    /// An accepted inlier fraction is not in `0..=1`.
    AcceptedInlierFraction {
        /// The first such entry.
        index: usize,
        /// Its value.
        value: f64,
    },
    /// The caller cancelled the `Progress`.
    Cancelled,
}

impl From<Cancelled> for GrowthStepError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

impl std::fmt::Display for GrowthStepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length {
                array,
                len,
                reference,
                expected,
            } => write!(
                f,
                "{array} has {len} entries but {reference} has {expected}"
            ),
            Self::PointIndex {
                index,
                point,
                point_count,
            } => write!(
                f,
                "point_indexes[{index}] is {point}, and there are {point_count} points"
            ),
            Self::ImageIndex {
                index,
                image,
                image_count,
            } => write!(
                f,
                "image_indexes[{index}] is {image}, and there are {image_count} images"
            ),
            Self::PointIndexesDecrease { index } => write!(
                f,
                "point_indexes must be nondecreasing, and point_indexes[{index}] is less than \
                 the entry before it"
            ),
            Self::Camera(reason) => write!(f, "camera: {reason}"),
            Self::ImageCountTooLarge { image_count } => write!(
                f,
                "image_count is {image_count}, and at most {MAX_COUNTED_IMAGES} images are counted"
            ),
            Self::OutOfMemory { image_count } => {
                write!(f, "could not allocate the counts of {image_count} images")
            }
            Self::CovisibilityImageCount {
                covisibility_images,
                image_count,
            } => write!(
                f,
                "covisibility covers {covisibility_images} images but quaternions has \
                 {image_count}"
            ),
            Self::NonFinitePose { image } => {
                write!(f, "the pose of posed image {image} is not finite")
            }
            Self::AcceptGate { value } => write!(
                f,
                "accept_gate is {value}, and must be finite and not negative"
            ),
            Self::AcceptedInlierFraction { index, value } => write!(
                f,
                "accepted_inlier_fractions[{index}] is {value}, and must be between 0 and 1"
            ),
            Self::Cancelled => write!(f, "the resection was cancelled"),
        }
    }
}

impl std::error::Error for GrowthStepError {}

/// `Err` when `len` is not `expected`, the length of `reference`.
pub(super) fn check_length(
    array: &'static str,
    len: usize,
    reference: &'static str,
    expected: usize,
) -> Result<(), GrowthStepError> {
    if len == expected {
        Ok(())
    } else {
        Err(GrowthStepError::Length {
            array,
            len,
            reference,
            expected,
        })
    }
}

/// `Err` when an entry of `point_indexes` is not below `point_count`.
pub(super) fn check_point_indexes(
    point_indexes: &[u32],
    point_count: usize,
) -> Result<(), GrowthStepError> {
    match point_indexes
        .iter()
        .position(|&p| p as usize >= point_count)
    {
        Some(index) => Err(GrowthStepError::PointIndex {
            index,
            point: point_indexes[index],
            point_count,
        }),
        None => Ok(()),
    }
}

/// `Err` when an entry of `image_indexes` is not below `image_count`.
pub(super) fn check_image_indexes(
    image_indexes: &[u32],
    image_count: usize,
) -> Result<(), GrowthStepError> {
    match image_indexes
        .iter()
        .position(|&i| i as usize >= image_count)
    {
        Some(index) => Err(GrowthStepError::ImageIndex {
            index,
            image: image_indexes[index],
            image_count,
        }),
        None => Ok(()),
    }
}

/// `Err` when `point_at_infinity` is given and is not as long as `points`.
pub(super) fn check_point_at_infinity(
    point_at_infinity: Option<&[bool]>,
    point_count: usize,
) -> Result<(), GrowthStepError> {
    match point_at_infinity {
        Some(flags) => check_length("point_at_infinity", flags.len(), "points", point_count),
        None => Ok(()),
    }
}

/// Whether a point's row can stand as the 3D half of a 2D-3D correspondence
/// in a resection: a finite point. An unplaced row has no point yet, and a
/// direction has no position for a camera centre to be solved against, so
/// neither is one.
pub(super) fn usable_for_resection(row: &[f64; 3], is_dir: bool) -> bool {
    row[0].is_finite() && !is_dir
}

/// [`count_observations_of_finite_points`] on checked arrays, added into
/// `counts`, which has one entry per image: `counted` says which images are
/// counted, and `at_infinity` which points are directions.
fn add_finite_point_observations(
    counts: &mut [usize],
    point_indexes: &[u32],
    image_indexes: &[u32],
    points: &[[f64; 3]],
    at_infinity: impl Fn(usize) -> bool,
    counted: impl Fn(usize) -> bool,
) {
    for (k, &i) in image_indexes.iter().enumerate() {
        let i = i as usize;
        let c = point_indexes[k] as usize;
        if counted(i) && usable_for_resection(&points[c], at_infinity(c)) {
            counts[i] += 1;
        }
    }
}

/// [`count_observations_of_finite_points`] on checked arrays, for a caller
/// whose `image_count` is the length of an array it holds.
pub(super) fn count_finite_point_observations(
    point_indexes: &[u32],
    image_indexes: &[u32],
    points: &[[f64; 3]],
    at_infinity: impl Fn(usize) -> bool,
    counted: impl Fn(usize) -> bool,
    image_count: usize,
) -> Vec<usize> {
    let mut counts = vec![0usize; image_count];
    add_finite_point_observations(
        &mut counts,
        point_indexes,
        image_indexes,
        points,
        at_infinity,
        counted,
    );
    counts
}

/// Count, for each image, its observations of finite points.
///
/// - `point_indexes`, `image_indexes`: the point and the image of each
///   observation, in any order.
/// - `points`: one row per point; a row whose first coordinate is not finite
///   (NaN or infinite) is unplaced.
/// - `point_at_infinity`: per point, whether its row is a direction; `None`
///   when no point is.
/// - `images`: per image, whether it is counted; an image it leaves out has a
///   count of 0. `None` counts every image.
/// - `image_count`: the length of the result, at most
///   [`MAX_COUNTED_IMAGES`].
///
/// An observation is counted when its point's row is placed and is not a
/// direction, which is when the observation can stand as a 2D-3D
/// correspondence in a resection of its image. A caller choosing which image
/// to resect next passes the images that have no pose as `images` and takes
/// the image with the largest count.
///
/// # Errors
///
/// A [`GrowthStepError`] when `image_indexes` is not as long as
/// `point_indexes`, `point_at_infinity` is not as long as `points`, `images`
/// is not `image_count` long, or an index is not below its count;
/// [`GrowthStepError::ImageCountTooLarge`] when `image_count` is more than
/// [`MAX_COUNTED_IMAGES`], and [`GrowthStepError::OutOfMemory`] when the
/// counts cannot be allocated.
pub fn count_observations_of_finite_points(
    point_indexes: &[u32],
    image_indexes: &[u32],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    images: Option<&[bool]>,
    image_count: usize,
) -> Result<Vec<usize>, GrowthStepError> {
    check_length(
        "image_indexes",
        image_indexes.len(),
        "point_indexes",
        point_indexes.len(),
    )?;
    check_point_at_infinity(point_at_infinity, points.len())?;
    if let Some(images) = images {
        check_length("images", images.len(), "image_count", image_count)?;
    }
    check_point_indexes(point_indexes, points.len())?;
    check_image_indexes(image_indexes, image_count)?;
    // `image_count` is the caller's number, not the length of an array, so
    // nothing but these two checks bounds the allocation.
    if image_count > MAX_COUNTED_IMAGES {
        return Err(GrowthStepError::ImageCountTooLarge { image_count });
    }
    let mut counts: Vec<usize> = Vec::new();
    counts
        .try_reserve_exact(image_count)
        .map_err(|_| GrowthStepError::OutOfMemory { image_count })?;
    counts.resize(image_count, 0);
    add_finite_point_observations(
        &mut counts,
        point_indexes,
        image_indexes,
        points,
        |c| point_at_infinity.is_some_and(|flags| flags[c]),
        |i| images.is_none_or(|flags| flags[i]),
    );
    Ok(counts)
}

/// One image's 2D-3D correspondences, as
/// [`gather_image_correspondences`] returns them: three parallel arrays, in
/// ascending order of observation index.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ImageCorrespondences {
    /// The index, into the observation arrays, of each correspondence's
    /// observation.
    pub observation_indexes: Vec<usize>,
    /// The observed pixels.
    pub uv: Vec<[f64; 2]>,
    /// The finite points observed.
    pub points: Vec<[f64; 3]>,
}

/// [`gather_image_correspondences`] on checked arrays, over the observation
/// `rows` of one image.
pub(crate) fn gather_rows(
    rows: impl IntoIterator<Item = usize>,
    point_indexes: &[u32],
    uv: &[[f64; 2]],
    points: &[[f64; 3]],
    at_infinity: impl Fn(usize) -> bool,
) -> ImageCorrespondences {
    let mut out = ImageCorrespondences::default();
    for k in rows {
        let c = point_indexes[k] as usize;
        if usable_for_resection(&points[c], at_infinity(c)) {
            out.observation_indexes.push(k);
            out.uv.push(uv[k]);
            out.points.push(points[c]);
        }
    }
    out
}

/// Gather the 2D-3D correspondences of one image: its observations of finite
/// points, each with its pixel and its point's position.
///
/// The arrays are those of [`count_observations_of_finite_points`], with `uv`
/// the observed pixel of each observation. The result's `uv` and `points` are
/// what [`resect_pose`](crate::geometry::resect_pose::resect_pose) and
/// [`pose_inlier_fraction`] take, and its length is the image's count from
/// [`count_observations_of_finite_points`]. An `image` that no observation
/// names gives an empty result.
///
/// # Errors
///
/// A [`GrowthStepError`] when `image_indexes` or `uv` is not as long
/// as `point_indexes`, `point_at_infinity` is not as long as `points`, or a
/// point index is not below the number of points.
pub fn gather_image_correspondences(
    image: u32,
    point_indexes: &[u32],
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    points: &[[f64; 3]],
    point_at_infinity: Option<&[bool]>,
) -> Result<ImageCorrespondences, GrowthStepError> {
    let n_obs = point_indexes.len();
    check_length("image_indexes", image_indexes.len(), "point_indexes", n_obs)?;
    check_length("uv", uv.len(), "point_indexes", n_obs)?;
    check_point_at_infinity(point_at_infinity, points.len())?;
    check_point_indexes(point_indexes, points.len())?;
    Ok(gather_rows(
        (0..n_obs).filter(|&k| image_indexes[k] == image),
        point_indexes,
        uv,
        points,
        |c| point_at_infinity.is_some_and(|flags| flags[c]),
    ))
}

/// [`pose_inlier_fraction`] on checked arrays.
pub(crate) fn inlier_fraction_within(
    cam: &CameraIntrinsics,
    r: &UnitQuaternion<f64>,
    t: &Vector3<f64>,
    uv: &[[f64; 2]],
    world: &[[f64; 3]],
    threshold_px: f64,
) -> f64 {
    if uv.is_empty() {
        return 0.0;
    }
    let n_in = uv
        .iter()
        .zip(world)
        .filter(|(o, x)| {
            pose_residual_norm(cam, r, t, x, false, o).is_some_and(|rn| rn < threshold_px)
        })
        .count();
    n_in as f64 / uv.len() as f64
}

/// The fraction of 2D-3D correspondences that reproject within
/// `threshold_px` of their observed pixel under a world-to-camera pose.
///
/// - `uv`: observed pixels (full image coordinates), one per correspondence.
/// - `points`: world positions (canonical frame), one per correspondence.
///
/// A correspondence whose point is not finite, is behind the camera or is
/// outside the camera model's domain is counted and is not an inlier. No
/// correspondences give 0. At 3 px this is the score
/// [`resect_pose`](crate::geometry::resect_pose::resect_pose) returns, for
/// any pose: a caller reads it after a bundle adjustment has moved the pose
/// and the points, to find out whether the image still fits.
///
/// # Errors
///
/// A [`GrowthStepError`] when `points` is not as long as `uv`, or
/// `camera` carries a rolling shutter the projection cannot apply.
pub fn pose_inlier_fraction(
    camera: &CameraIntrinsics,
    rotation: &UnitQuaternion<f64>,
    translation: &Vector3<f64>,
    uv: &[[f64; 2]],
    points: &[[f64; 3]],
    threshold_px: f64,
) -> Result<f64, GrowthStepError> {
    check_length("points", points.len(), "uv", uv.len())?;
    camera
        .check_rolling_shutter()
        .map_err(GrowthStepError::Camera)?;
    Ok(inlier_fraction_within(
        camera,
        rotation,
        translation,
        uv,
        points,
        threshold_px,
    ))
}

/// [`triangulate_unplaced_points`] on checked arrays. `on_written` is called
/// with the index of each point whose row it writes; the result is how many
/// of those rows are placed, which leaves out a row written with a first
/// coordinate that is not finite.
#[allow(clippy::too_many_arguments)]
pub(super) fn fill_unplaced_points(
    cam: &CameraIntrinsics,
    point_indexes: &[u32],
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    posed: &[bool],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &mut [[f64; 3]],
    mut on_written: impl FnMut(usize),
) -> usize {
    let mut dirs = Vec::new();
    let mut centers = Vec::new();
    let mut offsets = Vec::new();
    let mut track_cid: Vec<usize> = Vec::new();
    // Point indexes are nondecreasing, so a linear scan groups the rows.
    for (k, &cid) in point_indexes.iter().enumerate() {
        let cid = cid as usize;
        if points[cid][0].is_finite() {
            continue;
        }
        let i = image_indexes[k] as usize;
        if !posed[i] {
            continue;
        }
        // A keypoint the lens maps no ray to casts none.
        let Some(d) = cam.pixel_to_ray(uv[k][0], uv[k][1]) else {
            continue;
        };
        if track_cid.last() != Some(&cid) {
            offsets.push(dirs.len());
            track_cid.push(cid);
        }
        let r_inv = quats[i].inverse();
        dirs.push(r_inv * Vector3::new(d[0], d[1], d[2]));
        centers.push(Point3::from(-(r_inv * trans[i])));
    }
    offsets.push(dirs.len());

    let tris = triangulate_batch(&dirs, &centers, &offsets)
        .expect("a direction and a centre pushed together, offsets ascending over them");
    let mut placed = 0;
    for (t, tri) in tris.iter().enumerate() {
        if offsets[t + 1] - offsets[t] >= 2 {
            points[track_cid[t]] = [tri.point.x, tri.point.y, tri.point.z];
            on_written(track_cid[t]);
            placed += usize::from(tri.point.x.is_finite());
        }
    }
    placed
}

/// Triangulate the unplaced points that have two or more observations in
/// posed images, leaving every placed row as it is.
///
/// - `point_indexes`, `image_indexes`, `uv`: the observations, with
///   `point_indexes` nondecreasing, so that each point's observations are one
///   contiguous run.
/// - `quaternions`, `translations`, `posed`: one world-to-camera pose per
///   image (canonical frame) and whether the image is posed. The pose of an
///   image that is not posed is not read.
/// - `points`: one row per point, changed in place. A row whose first
///   coordinate is not finite (NaN or infinite) is unplaced.
/// - `point_at_infinity`: per point, whether its row is a direction; `None`
///   when the caller keeps no such flags.
///
/// An unplaced point is given the least-squares point of the rays of its
/// observations in posed images (`triangulate_batch`), with no cheirality,
/// angle or reprojection test; one with fewer than two such observations
/// stays unplaced. It writes the row of each unplaced point that has two or
/// more such observations and clears that row's `point_at_infinity` entry, so
/// a row it places is a position. Where the solve gives no finite point, as
/// with a posed image whose translation is not finite, the row it writes is
/// not finite and the point stays unplaced. Returns how many points it
/// placed: the rows that were unplaced before the call and are placed after
/// it.
///
/// This is the step that follows each resection, where the new image gives
/// more points a second view, and each bundle adjustment given a subset of
/// the observations, which returns the points outside that subset unplaced.
///
/// # Errors
///
/// A [`GrowthStepError`] when `image_indexes` or `uv` is not as long
/// as `point_indexes`, `translations` or `posed` is not as long as
/// `quaternions`, `point_at_infinity` is not as long as `points`, an index is
/// not below its count, `point_indexes` decreases, or `camera` carries a
/// rolling shutter the projection cannot apply.
#[allow(clippy::too_many_arguments)]
pub fn triangulate_unplaced_points(
    camera: &CameraIntrinsics,
    point_indexes: &[u32],
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    quaternions: &[UnitQuaternion<f64>],
    translations: &[Vector3<f64>],
    posed: &[bool],
    points: &mut [[f64; 3]],
    point_at_infinity: Option<&mut [bool]>,
) -> Result<usize, GrowthStepError> {
    let n_obs = point_indexes.len();
    let image_count = quaternions.len();
    check_length("image_indexes", image_indexes.len(), "point_indexes", n_obs)?;
    check_length("uv", uv.len(), "point_indexes", n_obs)?;
    check_length(
        "translations",
        translations.len(),
        "quaternions",
        image_count,
    )?;
    check_length("posed", posed.len(), "quaternions", image_count)?;
    check_point_at_infinity(point_at_infinity.as_deref(), points.len())?;
    check_point_indexes(point_indexes, points.len())?;
    check_image_indexes(image_indexes, image_count)?;
    if let Some(index) = point_indexes.windows(2).position(|w| w[0] > w[1]) {
        return Err(GrowthStepError::PointIndexesDecrease { index: index + 1 });
    }
    camera
        .check_rolling_shutter()
        .map_err(GrowthStepError::Camera)?;
    let placed = match point_at_infinity {
        Some(flags) => fill_unplaced_points(
            camera,
            point_indexes,
            image_indexes,
            uv,
            posed,
            quaternions,
            translations,
            points,
            |c| flags[c] = false,
        ),
        None => fill_unplaced_points(
            camera,
            point_indexes,
            image_indexes,
            uv,
            posed,
            quaternions,
            translations,
            points,
            |_| {},
        ),
    };
    Ok(placed)
}

#[cfg(test)]
mod tests;
