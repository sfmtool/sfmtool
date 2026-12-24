// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The shape every matching source returns: a candidate track near the pixel,
//! with its sightings, its point and how well the sightings meet there.
//!
//! `specs/core/bench/nearby-sources.md` is the design.

use nalgebra::Vector3;

use crate::analysis::track_table::compute_max_pairwise_angle;
use crate::bench::track_at_pixel::ViewCamera;
use crate::camera::CameraIntrinsics;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Cancelled;

use super::range::{distance_range, DistanceRangeError};

/// Which source found a candidate: one of the matching sources, or the
/// far-field sweep, whose readings the depth layers group beside them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NearbySource {
    /// The reconstruction's own points observed near the pixel
    /// ([`super::nearby_points`]).
    Points,
    /// The cluster-patches clusters near the pixel, vetted by triangulation
    /// ([`super::nearby_cluster_tracks`]).
    Clusters,
    /// The keypoints near the pixel matched by descriptor along their rays
    /// ([`super::guided_matches`]).
    Guided,
    /// The SIFT index's constellation query from the pixel, its seed
    /// positions triangulated ([`super::constellation_seeds`]).
    Constellation,
    /// The far-field sweep's readings of the pixel's own patch
    /// ([`super::far_field_sweep`]). Not a matching source and never on a
    /// [`NearbyCandidate`]; it names a [`super::LayerCandidate`] made from a
    /// [`super::FarFieldReading`].
    FarField,
}

impl NearbySource {
    /// The source's name, as the specs and reports spell it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Points => "points",
            Self::Clusters => "clusters",
            Self::Guided => "guided",
            Self::Constellation => "constellation",
            Self::FarField => "far_field",
        }
    }
}

impl std::fmt::Display for NearbySource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A candidate track near the pixel: a point that several photographs agree
/// on, with where each of them sees it.
///
/// Every matching source returns this shape, so the layers that compare them
/// read one kind of value whatever found it.
#[derive(Debug, Clone, PartialEq)]
pub struct NearbyCandidate {
    /// The source that found it.
    pub source: NearbySource,
    /// What the source names it by: the point for [`NearbySource::Points`],
    /// the cluster for [`NearbySource::Clusters`], the queried image's keypoint
    /// row for [`NearbySource::Guided`] and for a [`NearbySource::Constellation`]
    /// query made from a keypoint; `None` for one made from the pixel.
    pub id: Option<u32>,
    /// The point, in world coordinates: a place, or a unit direction when
    /// [`Self::at_infinity`].
    pub position: Vector3<f64>,
    /// Whether the candidate is a bearing: a point at infinity of the
    /// reconstruction, which only [`NearbySource::Points`] returns.
    pub at_infinity: bool,
    /// The sightings, `(image, pixel)`, the queried image's first.
    pub sightings: Vec<(u32, [f64; 2])>,
    /// Each sighting's reprojection error at [`Self::position`], in px, in the
    /// order of [`Self::sightings`].
    pub errors_px: Vec<f64>,
    /// Where the candidate sits in the queried image: its sighting there.
    pub query_pixel: [f64; 2],
    /// How far [`Self::query_pixel`] is from the pixel asked about, in px.
    pub distance_px: f64,
    /// The largest of [`Self::errors_px`].
    pub max_reproj_px: f64,
    /// The widest angle between two sightings' rays to the point, in degrees;
    /// zero for a bearing.
    pub max_ray_angle_deg: f64,
    /// The point's depth along the queried camera's axis, negative more than
    /// 90° off a fisheye's, or its distance from a panorama's centre; infinite
    /// for a bearing.
    pub depth: f64,
    /// The reconstruction's point the candidate is, for
    /// [`NearbySource::Points`].
    pub point: Option<u32>,
}

impl NearbyCandidate {
    /// How many images see the candidate.
    pub fn n_views(&self) -> usize {
        self.sightings.len()
    }

    /// The queried image: the first sighting's.
    pub fn image(&self) -> u32 {
        self.sightings[0].0
    }

    /// The point's distance along [`Self::query_pixel`]'s unit ray from the
    /// queried camera's centre, the distance [`distance_range`] takes;
    /// infinite for a bearing.
    ///
    /// # Errors
    ///
    /// [`DistanceRangeError::NoSuchImage`] when the queried image is not one
    /// of `views`.
    pub fn ray_distance(&self, views: &[ProjectedImage<'_>]) -> Result<f64, DistanceRangeError> {
        let view = self.query_view(views)?;
        Ok(self.distance_along_ray(view))
    }

    /// The queried image's view, or [`DistanceRangeError::NoSuchImage`].
    fn query_view<'a, 'v>(
        &self,
        views: &'a [ProjectedImage<'v>],
    ) -> Result<&'a ProjectedImage<'v>, DistanceRangeError> {
        let image = self.image();
        views
            .get(image as usize)
            .ok_or(DistanceRangeError::NoSuchImage {
                image,
                image_count: views.len(),
            })
    }

    /// [`Self::ray_distance`] in the queried image's own view.
    fn distance_along_ray(&self, view: &ProjectedImage<'_>) -> f64 {
        ray_distance(
            &ViewCamera::new(view),
            self.query_pixel,
            &self.position,
            self.at_infinity,
        )
    }

    /// The candidate's [`distance_range`] along [`Self::query_pixel`]'s ray.
    pub fn range(
        &self,
        views: &[ProjectedImage<'_>],
        tolerance_px: f64,
    ) -> Result<[f64; 2], DistanceRangeError> {
        let view = self.query_view(views)?;
        distance_range(
            views,
            self.image(),
            self.query_pixel,
            &self.sightings,
            self.distance_along_ray(view),
            tolerance_px,
        )
    }
}

/// Why a matching source could not run.
#[derive(Debug, Clone, PartialEq)]
pub enum NearbySourceError {
    /// The queried image is not one of the reconstruction's.
    NoSuchImage {
        /// The image asked about.
        image: u32,
        /// How many images the reconstruction holds.
        image_count: usize,
    },
    /// The pixel is not a place on the photograph.
    PixelOffImage {
        /// The pixel asked about.
        pixel: [f64; 2],
        /// The photograph's width, in px.
        width: u32,
        /// The photograph's height, in px.
        height: u32,
    },
    /// An input does not have one entry per image of the reconstruction.
    InputMismatch {
        /// Which input.
        input: &'static str,
        /// How many entries it has.
        got: usize,
        /// How many images the reconstruction holds.
        image_count: usize,
    },
    /// An image's descriptors are not row for row with its keypoints.
    RowMismatch {
        /// The image.
        image: u32,
        /// How many keypoints it has.
        keypoints: usize,
        /// How many descriptors it has.
        descriptors: usize,
    },
    /// The constellation query could not be made: the SIFT index could not be
    /// read, or the seed's radius gives no patch shape. Its message says which.
    ConstellationQuery(String),
    /// The progress handle was cancelled.
    Cancelled,
}

impl std::fmt::Display for NearbySourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSuchImage { image, image_count } => write!(
                f,
                "image {image} is not one of the reconstruction's {image_count} images"
            ),
            Self::PixelOffImage {
                pixel,
                width,
                height,
            } => write!(
                f,
                "the pixel ({:.1}, {:.1}) is not on the {width}x{height} photograph",
                pixel[0], pixel[1]
            ),
            Self::InputMismatch {
                input,
                got,
                image_count,
            } => write!(
                f,
                "{input} has {got} entries, but the reconstruction has {image_count} images"
            ),
            Self::RowMismatch {
                image,
                keypoints,
                descriptors,
            } => write!(
                f,
                "image {image} has {keypoints} keypoints but {descriptors} descriptors"
            ),
            Self::ConstellationQuery(message) => {
                write!(f, "the constellation query could not be made: {message}")
            }
            Self::Cancelled => write!(f, "the matching source was cancelled"),
        }
    }
}

impl std::error::Error for NearbySourceError {}

impl From<Cancelled> for NearbySourceError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// Check that every input has one entry per image, that `image` is one of
/// them and that `pixel` is on its photograph.
pub(super) fn check_query(
    image_count: usize,
    inputs: &[(&'static str, usize)],
    views: &[ProjectedImage<'_>],
    image: u32,
    pixel: [f64; 2],
) -> Result<(), NearbySourceError> {
    for &(input, got) in inputs {
        if got != image_count {
            return Err(NearbySourceError::InputMismatch {
                input,
                got,
                image_count,
            });
        }
    }
    let Some(view) = views.get(image as usize) else {
        return Err(NearbySourceError::NoSuchImage { image, image_count });
    };
    let (width, height) = (view.camera.width, view.camera.height);
    let on_photo = pixel.iter().all(|c| c.is_finite())
        && pixel[0] >= 0.0
        && pixel[1] >= 0.0
        && pixel[0] < f64::from(width)
        && pixel[1] < f64::from(height);
    if !on_photo {
        return Err(NearbySourceError::PixelOffImage {
            pixel,
            width,
            height,
        });
    }
    Ok(())
}

/// The pixel distance between `a` and `b` in `camera`'s photograph, the shorter
/// way round on a panorama.
pub(super) fn pixel_distance(camera: &CameraIntrinsics, a: [f64; 2], b: [f64; 2]) -> f64 {
    let [dx, dy] = camera.pixel_offset(b, a);
    (dx * dx + dy * dy).sqrt()
}

/// The widest angle between the rays from two of `images`' camera centres to
/// `x`, in degrees: the pairwise angle the `max_ray_angle_deg` track table column
/// is read with ([`compute_max_pairwise_angle`]).
pub(super) fn ray_angle(
    cameras: &[ViewCamera<'_>],
    x: &Vector3<f64>,
    images: impl Iterator<Item = u32>,
) -> f64 {
    let rays: Vec<[f64; 3]> = images
        .map(|i| {
            let d = (cameras[i as usize].center - x).normalize();
            [d.x, d.y, d.z]
        })
        .collect();
    compute_max_pairwise_angle(&rays)
}

/// The distance along `pixel`'s unit ray from `camera`'s centre to
/// `position`, a place, or infinite when `at_infinity`, for a bearing; `NaN`
/// where the lens maps no ray to the pixel.
pub(super) fn ray_distance(
    camera: &ViewCamera<'_>,
    pixel: [f64; 2],
    position: &Vector3<f64>,
    at_infinity: bool,
) -> f64 {
    if at_infinity {
        return f64::INFINITY;
    }
    let Some(ray) = camera.ray(pixel) else {
        return f64::NAN;
    };
    (position - camera.center).dot(&(ray / ray.norm()))
}

/// A candidate from its sightings, the queried image's first, and their
/// errors at `position`: a place, or a unit direction when `at_infinity`.
// The arguments are the candidate's own fields.
#[allow(clippy::too_many_arguments)]
pub(super) fn candidate(
    cameras: &[ViewCamera<'_>],
    source: NearbySource,
    id: Option<u32>,
    position: Vector3<f64>,
    at_infinity: bool,
    sightings: Vec<(u32, [f64; 2])>,
    errors_px: Vec<f64>,
    pixel: [f64; 2],
) -> NearbyCandidate {
    let (image, query_pixel) = sightings[0];
    let max_reproj_px = errors_px.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Every ray to a bearing is parallel and it has no depth.
    let (max_ray_angle_deg, depth) = if at_infinity {
        (0.0, f64::INFINITY)
    } else {
        (
            ray_angle(cameras, &position, sightings.iter().map(|s| s.0)),
            cameras[image as usize].depth(&position),
        )
    };
    NearbyCandidate {
        source,
        id,
        position,
        at_infinity,
        query_pixel,
        distance_px: {
            let [dx, dy] = cameras[image as usize].pixel_offset(pixel, query_pixel);
            (dx * dx + dy * dy).sqrt()
        },
        max_reproj_px,
        max_ray_angle_deg,
        depth,
        point: None,
        sightings,
        errors_px,
    }
}

/// How near, in px, two sightings in one image must be for two tracks to be
/// the same track. `specs/core/bench/far-field-sweep.md` says why it is 1 px,
/// and `specs/core/bench/nearby-tracks.md` § "Duplicates" uses the same test.
pub(super) const SAME_SIGHTING_PX: f64 = 1.0;

/// Whether `a` and `b` are the same track: sightings in the same images, one
/// each, and in every image within [`SAME_SIGHTING_PX`] of each other. The
/// order of the sightings does not matter. The images are indexes into `views`.
pub(super) fn same_sightings(
    views: &[ProjectedImage<'_>],
    a: &[(u32, [f64; 2])],
    b: &[(u32, [f64; 2])],
) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let sorted = |s: &[(u32, [f64; 2])]| {
        let mut s = s.to_vec();
        s.sort_by_key(|&(image, _)| image);
        s
    };
    let (a, b) = (sorted(a), sorted(b));
    let distinct = a.windows(2).all(|w| w[0].0 != w[1].0);
    distinct
        && a.iter().zip(&b).all(|(x, y)| {
            x.0 == y.0 && pixel_distance(views[x.0 as usize].camera, x.1, y.1) <= SAME_SIGHTING_PX
        })
}
