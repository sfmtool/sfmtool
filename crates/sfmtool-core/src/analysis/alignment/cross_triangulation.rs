// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Point correspondences between two reconstructions of the same photographs,
//! built by **cross-triangulation**: each track of one reconstruction is
//! triangulated again through the other's cameras.
//!
//! A track of the source seen in two or more of the images the two share has
//! its keypoints read as pixels of the target's images: each goes through the
//! target image's own intrinsics (its camera with the image's adjustments
//! applied) and the target's pose to a ray in the target's frame, and the rays
//! are triangulated. The source's stored point and that triangulation are the
//! same place in the two frames, one correspondence. The target's tracks are
//! carried through the source's cameras the same way, so the correspondences
//! are the same set whichever reconstruction is the source.
//!
//! A track seen in only **one** shared image gives one ray in the other
//! reconstruction, which fixes no depth. Its place there is found the way a
//! measurement endpoint's is: the keypoint is resolved against the other
//! reconstruction's patch squares, or its measured patch surfaces, in that
//! image ([`resolve_measurement_endpoints`]), and the position the resolver
//! returns is the correspondence's other side. This needs patch frames on that
//! side; a reconstruction without them places no such track.
//!
//! Every correspondence carries a 1-σ length on each side, the uncertainty of
//! that side's place at one pixel of noise per ray, for the weighted fit
//! ([`super::robust_similarity`]). The design, with how each σ is derived, is
//! `specs/core/analysis/reconstruction-alignment.md` § "Correspondences by
//! points".

use std::sync::Arc;

use nalgebra::{Matrix3, Point3, UnitQuaternion, Vector3};

use super::robust_similarity::WeightedCorrespondence;
use crate::analysis::reprojection_noise::keypoint_resolution_px;
use crate::camera::CameraIntrinsics;
use crate::numeric::median_in_place;
use crate::progress::Progress;
use crate::reconstruction::measurement_endpoint::{
    resolve_measurement_endpoints, EndpointPosition, MeasurementEndpointOptions,
};
use crate::reconstruction::triangulation::triangulate_batch;
use crate::reconstruction::EditedReconstruction;
use crate::SfmrReconstruction;

/// A cross-triangulated track is dropped when the RMS angle between its rays
/// and the triangulated point exceeds this many times the median over the
/// direction's tracks, or [`RESIDUAL_GATE_FLOOR_PX`], whichever is larger.
/// The bar follows the data: it drops the tail of tracks whose rays the other
/// reconstruction cannot make meet.
pub const RESIDUAL_GATE_FACTOR: f64 = 4.0;

/// The smallest residual gate, in pixels, so that two reconstructions whose
/// tracks meet almost exactly do not gate away tracks at a fraction of a pixel.
pub const RESIDUAL_GATE_FLOOR_PX: f64 = 1.0;

/// Which reconstruction's tracks a correspondence was carried from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackSide {
    Source,
    Target,
}

impl TrackSide {
    /// `source` or `target`.
    pub fn noun(self) -> &'static str {
        match self {
            TrackSide::Source => "source",
            TrackSide::Target => "target",
        }
    }
}

/// How a track was placed in the other reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CarriedBy {
    /// Triangulated from two or more of its keypoints through the other's
    /// cameras.
    Triangulation,
    /// Its one keypoint in a shared image resolved on the other's patch
    /// squares or surfaces.
    Surface,
}

/// One correspondence and where it came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossCorrespondence {
    /// The place in the source's frame and in the target's, with their 1-σ
    /// lengths.
    pub places: WeightedCorrespondence,
    /// Whose track it is.
    pub track_of: TrackSide,
    pub carried_by: CarriedBy,
    /// The track's point index in its own reconstruction.
    pub point: u32,
}

/// What became of one reconstruction's tracks carried into the other.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CarriedTracks {
    /// Finite points seen in two or more of the shared images.
    pub tracks: usize,
    /// Of those, the ones triangulated in front of every camera of the other
    /// reconstruction, with a finite uncertainty on both sides.
    pub triangulated: usize,
    /// Of those, the ones within the residual gate: the correspondences they
    /// give.
    pub kept: usize,
    /// The median RMS angle, in pixels, between a triangulated track's rays
    /// and its point; `None` with no triangulated track.
    pub median_residual_px: Option<f64>,
    /// Finite points seen in exactly one of the shared images.
    pub one_image_tracks: usize,
    /// Of those, the ones resolved on the other reconstruction's patch squares
    /// or surfaces: the correspondences they give.
    pub one_image_resolved: usize,
    /// The other reconstruction has no patch frames, so no track seen in one
    /// shared image could be placed.
    pub one_image_without_patch_frames: bool,
}

impl CarriedTracks {
    /// The share of the tracks seen in two or more shared images that
    /// triangulated: `None` when there are none.
    pub fn triangulated_share(&self) -> Option<f64> {
        (self.tracks > 0).then(|| self.triangulated as f64 / self.tracks as f64)
    }
}

/// The correspondences between two reconstructions, and what each one's tracks
/// gave.
#[derive(Debug, Clone)]
pub struct CrossTriangulation {
    /// Source tracks first, then target tracks.
    pub correspondences: Vec<CrossCorrespondence>,
    /// The source's tracks carried into the target.
    pub source_tracks: CarriedTracks,
    /// The target's tracks carried into the source.
    pub target_tracks: CarriedTracks,
    /// The median RMS angle, in pixels, of the source's own tracks
    /// triangulated through its own cameras by the same construction.
    pub source_own_residual_px: Option<f64>,
    /// The same for the target.
    pub target_own_residual_px: Option<f64>,
    /// The finest pixel coordinate an `f32` keypoint of either reconstruction
    /// states ([`keypoint_resolution_px`]): residuals below it are round-off.
    pub keypoint_resolution_px: f64,
    /// The image pairs whose two images are the same size, and so are used.
    pub pairs_used: usize,
    /// The image pairs whose two images differ in size, and are skipped: a
    /// keypoint of one is not a pixel of the other.
    pub pairs_of_different_size: usize,
}

impl CrossTriangulation {
    /// The larger, over the two directions, of a direction's median residual
    /// divided by the larger of the two reconstructions' own median residuals.
    /// Two reconstructions that agree up to a similarity triangulate each
    /// other's tracks about as tightly as their own, near 1. Every residual is
    /// read as at least [`Self::keypoint_resolution_px`], so that two
    /// reconstructions whose tracks meet to within round-off read 1. `None`
    /// when no track triangulated either way, or neither reconstruction's own
    /// tracks did.
    pub fn residual_ratio(&self) -> Option<f64> {
        let floor = self.keypoint_resolution_px;
        let own = match (self.source_own_residual_px, self.target_own_residual_px) {
            (Some(a), Some(b)) => a.max(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return None,
        }
        .max(floor);
        [&self.source_tracks, &self.target_tracks]
            .iter()
            .filter_map(|c| c.median_residual_px)
            .map(|r| r.max(floor) / own)
            .reduce(f64::max)
    }

    /// The smaller, over the two directions, of the share of tracks seen in
    /// two or more shared images that triangulated. `None` when neither
    /// direction has such a track.
    pub fn triangulated_share(&self) -> Option<f64> {
        [&self.source_tracks, &self.target_tracks]
            .iter()
            .filter_map(|c| c.triangulated_share())
            .reduce(f64::min)
    }
}

/// Why [`cross_triangulate`] could not build the correspondences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CrossTriangulationError {
    /// A reconstruction's keypoints could not be read: it carries no inline
    /// keypoints and its `.sift` files could not supply them.
    Keypoints { side: TrackSide, reason: String },
    /// An image pair names an image past the end of its reconstruction's
    /// images.
    PairOutOfRange {
        pair: (u32, u32),
        source_images: usize,
        target_images: usize,
    },
    /// The progress was cancelled.
    Cancelled,
}

impl std::fmt::Display for CrossTriangulationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Keypoints { side, reason } => write!(
                f,
                "the {} reconstruction has no inline keypoints, and its .sift files could \
                 not supply them: {reason}",
                side.noun()
            ),
            Self::PairOutOfRange {
                pair: (s, t),
                source_images,
                target_images,
            } => write!(
                f,
                "the image pair ({s}, {t}) names an image past the end: the source has \
                 {source_images} images and the target {target_images}"
            ),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for CrossTriangulationError {}

/// Build the correspondences between `source` and `target` through the image
/// pairs `pairs`, `(source image, target image)`.
///
/// Reads a reconstruction's `.sift` files only when it carries no inline
/// keypoints. A pair whose two
/// images differ in size is skipped. Points at infinity give no
/// correspondence: a `w = 0` point stores a direction, not a place.
///
/// # Errors
/// [`CrossTriangulationError::Keypoints`] when a reconstruction's keypoints
/// cannot be read, [`CrossTriangulationError::PairOutOfRange`] when a pair
/// names an image that does not exist, and [`CrossTriangulationError::Cancelled`] when `progress`
/// is cancelled.
pub fn cross_triangulate(
    source: &SfmrReconstruction,
    target: &SfmrReconstruction,
    pairs: &[(u32, u32)],
    progress: &Progress,
) -> Result<CrossTriangulation, CrossTriangulationError> {
    let (source_images, target_images) =
        (source.image_set.images.len(), target.image_set.images.len());
    if let Some(&pair) = pairs
        .iter()
        .find(|&&(s, t)| s as usize >= source_images || t as usize >= target_images)
    {
        return Err(CrossTriangulationError::PairOutOfRange {
            pair,
            source_images,
            target_images,
        });
    }
    let source_cameras = image_cameras(source);
    let target_cameras = image_cameras(target);
    let same_size = |&&(s, t): &&(u32, u32)| {
        let size = |cams: &[Option<ImageCamera>], i: u32| {
            cams.get(i as usize)
                .and_then(|c| c.as_ref())
                .map(|c| c.size)
        };
        let (a, b) = (size(&source_cameras, s), size(&target_cameras, t));
        a.is_some() && a == b
    };
    let used: Vec<(u32, u32)> = pairs.iter().filter(same_size).copied().collect();
    let pairs_of_different_size = pairs
        .iter()
        .filter(|&&(s, t)| {
            let posed = |cams: &[Option<ImageCamera>], i: u32| {
                cams.get(i as usize).is_some_and(|c| c.is_some())
            };
            posed(&source_cameras, s) && posed(&target_cameras, t)
        })
        .count()
        - used.len();

    let mut source_to_target = vec![None; source.image_set.images.len()];
    let mut target_to_source = vec![None; target.image_set.images.len()];
    for &(s, t) in &used {
        source_to_target[s as usize] = Some(t);
        target_to_source[t as usize] = Some(s);
    }
    let all = |recon: &SfmrReconstruction| vec![true; recon.image_set.images.len()];
    // The reads are cancelled by `progress` but report nothing: two reads
    // counting their images in one phase would each fill its share.
    let keypoints = |recon: &SfmrReconstruction, images: &[bool], side| {
        recon
            .observation_pixels(images, &progress.silenced())
            .map(|p| p.into_owned())
            .map_err(|e| match e {
                crate::reconstruction::ReconstructionError::Cancelled => {
                    CrossTriangulationError::Cancelled
                }
                e => CrossTriangulationError::Keypoints {
                    side,
                    reason: e.to_string(),
                },
            })
    };
    let cancelled = || {
        progress
            .check_cancel()
            .map_err(|_| CrossTriangulationError::Cancelled)
    };

    let [own_progress, carry_progress, resolve_progress] = progress.split([0.4, 0.4, 0.2]);
    let (source_own, target_own, source_pixels, target_pixels) = {
        let _phase = own_progress.phase("Triangulating each reconstruction's own tracks");
        let source_pixels = keypoints(source, &all(source), TrackSide::Source)?;
        let target_pixels = keypoints(target, &all(target), TrackSide::Target)?;
        let identity = |recon: &SfmrReconstruction| -> Vec<Option<u32>> {
            (0..recon.image_set.images.len() as u32).map(Some).collect()
        };
        let source_own = carry(source, &source_pixels, &source_cameras, &identity(source));
        cancelled()?;
        let target_own = carry(target, &target_pixels, &target_cameras, &identity(target));
        (source_own, target_own, source_pixels, target_pixels)
    };
    cancelled()?;

    let (source_through_target, target_through_source) = {
        let _phase = carry_progress.phase("Cross-triangulating the tracks");
        let a = carry(source, &source_pixels, &target_cameras, &source_to_target);
        cancelled()?;
        let b = carry(target, &target_pixels, &source_cameras, &target_to_source);
        (a, b)
    };
    cancelled()?;

    let source_sigma = own_sigmas(&source_own);
    let target_sigma = own_sigmas(&target_own);

    let mut correspondences = Vec::new();
    let source_tracks = triangulated_correspondences(
        source,
        &source_through_target,
        &source_sigma,
        TrackSide::Source,
        &mut correspondences,
    );
    let target_tracks = triangulated_correspondences(
        target,
        &target_through_source,
        &target_sigma,
        TrackSide::Target,
        &mut correspondences,
    );

    let _phase = resolve_progress.phase("Placing tracks seen in one shared image");
    let mut source_tracks = source_tracks;
    let mut target_tracks = target_tracks;
    let mut surface_correspondences = Vec::new();
    for (from, carried, from_sigma, onto, onto_sigma, report, side) in [
        (
            source,
            &source_through_target,
            &source_sigma,
            target,
            &target_sigma,
            &mut source_tracks,
            TrackSide::Source,
        ),
        (
            target,
            &target_through_source,
            &target_sigma,
            source,
            &source_sigma,
            &mut target_tracks,
            TrackSide::Target,
        ),
    ] {
        cancelled()?;
        one_image_correspondences(
            from,
            carried,
            from_sigma,
            onto,
            onto_sigma,
            report,
            side,
            &mut surface_correspondences,
        );
    }
    correspondences.extend(surface_correspondences);

    Ok(CrossTriangulation {
        correspondences,
        source_tracks,
        target_tracks,
        source_own_residual_px: middle_residual(&source_own),
        target_own_residual_px: middle_residual(&target_own),
        keypoint_resolution_px: keypoint_resolution_px(source).max(keypoint_resolution_px(target)),
        pairs_used: used.len(),
        pairs_of_different_size,
    })
}

// ── Cameras and rays ────────────────────────────────────────────────────

/// What a ray through one posed image needs.
struct ImageCamera {
    intrinsics: CameraIntrinsics,
    /// Camera-to-world rotation.
    world_from_camera: UnitQuaternion<f64>,
    centre: Point3<f64>,
    size: (u32, u32),
}

/// Each image's camera, `None` for an image with no pose.
fn image_cameras(recon: &SfmrReconstruction) -> Vec<Option<ImageCamera>> {
    let set = &recon.image_set;
    set.images
        .iter()
        .enumerate()
        .map(|(i, image)| {
            if !image.is_posed() {
                return None;
            }
            let camera = set.cameras.get(image.camera_index as usize)?;
            Some(ImageCamera {
                intrinsics: set.image_intrinsics(i).into_owned(),
                world_from_camera: image.quaternion_wxyz.inverse(),
                centre: image.camera_center(),
                size: (camera.width, camera.height),
            })
        })
        .collect()
}

/// One observation's ray in a reconstruction's world frame.
#[derive(Clone, Copy)]
struct Ray {
    direction: Vector3<f64>,
    centre: Point3<f64>,
    /// The angle one pixel subtends there, in radians: the angle to the ray of
    /// the pixel one to the right.
    pixel_angle: f64,
}

/// The ray of `pixel` through `camera`, or `None` where the camera model has
/// no ray there.
fn ray(camera: &ImageCamera, pixel: [f64; 2]) -> Option<Ray> {
    let read = |u: f64, v: f64| {
        let r = camera.intrinsics.pixel_to_ray(u, v)?;
        let r = Vector3::new(r[0], r[1], r[2]);
        (r.iter().all(|c| c.is_finite()) && r.norm() > 0.0).then(|| r.normalize())
    };
    let d = read(pixel[0], pixel[1])?;
    let d1 = read(pixel[0] + 1.0, pixel[1])?;
    let pixel_angle = d.cross(&d1).norm().atan2(d.dot(&d1));
    (pixel_angle > 0.0).then(|| Ray {
        direction: (camera.world_from_camera * d).normalize(),
        centre: camera.centre,
        pixel_angle,
    })
}

// ── Carrying one reconstruction's tracks ────────────────────────────────

/// A track triangulated through some reconstruction's cameras.
#[derive(Clone, Copy)]
struct Solved {
    point: Point3<f64>,
    in_front: bool,
    /// The 1-σ length along the least-constrained direction at one pixel of
    /// noise per ray.
    sigma: f64,
    /// RMS angle between the rays and the point, in pixels.
    residual_px: f64,
}

/// What one track of a reconstruction became in another's cameras.
#[derive(Clone, Copy)]
enum Carried {
    /// A point at infinity, or fewer than one shared image with a ray.
    Nothing,
    /// Seen in two or more of the shared images.
    Triangulated(Solved),
    /// Seen in exactly one: its first keypoint there.
    OneImage { image: u32, pixel: [f64; 2] },
}

/// Each point of `from`, its keypoints `pixels` read through `onto`'s cameras
/// by `image_map` (an image of `from` to an image of `onto`).
fn carry(
    from: &SfmrReconstruction,
    pixels: &ndarray::Array2<f32>,
    onto: &[Option<ImageCamera>],
    image_map: &[Option<u32>],
) -> Vec<Carried> {
    use rayon::prelude::*;

    let set = &from.point_set;
    (0..set.points.len())
        .into_par_iter()
        .map(|p| {
            if set.points[p].is_at_infinity() {
                return Carried::Nothing;
            }
            let (start, end) = (set.observation_offsets[p], set.observation_offsets[p + 1]);
            let mut rays: Vec<(u32, Ray)> = Vec::new();
            let mut first: Option<(u32, [f64; 2])> = None;
            for row in start..end {
                let obs = &set.tracks[row];
                let Some(Some(j)) = image_map.get(obs.image_index as usize) else {
                    continue;
                };
                let Some(Some(camera)) = onto.get(*j as usize) else {
                    continue;
                };
                let pixel = [f64::from(pixels[[row, 0]]), f64::from(pixels[[row, 1]])];
                if !(pixel[0].is_finite() && pixel[1].is_finite()) {
                    continue;
                }
                let Some(r) = ray(camera, pixel) else {
                    continue;
                };
                first.get_or_insert((*j, pixel));
                rays.push((*j, r));
            }
            let mut images: Vec<u32> = rays.iter().map(|(j, _)| *j).collect();
            images.sort_unstable();
            images.dedup();
            match (images.len(), first) {
                (0, _) | (_, None) => Carried::Nothing,
                (1, Some((image, pixel))) => Carried::OneImage { image, pixel },
                _ => {
                    let rays: Vec<Ray> = rays.into_iter().map(|(_, r)| r).collect();
                    Carried::Triangulated(solve(&rays))
                }
            }
        })
        .collect()
}

/// Triangulate one track's rays, with its uncertainty and residual.
///
/// The uncertainty is that of the point's information matrix at one pixel of
/// angular noise per ray, `J = Σ (I − d dᵀ) / (ρ² σθ²)`, `ρ` the range and
/// `σθ` the ray's pixel angle: its 1-σ length along its least-constrained
/// direction, `1 / sqrt(λ_min(J))`. For an ordinary track that is the depth
/// direction.
fn solve(rays: &[Ray]) -> Solved {
    let dirs: Vec<Vector3<f64>> = rays.iter().map(|r| r.direction).collect();
    let centres: Vec<Point3<f64>> = rays.iter().map(|r| r.centre).collect();
    let t = triangulate_batch(&dirs, &centres, &[0, rays.len()])
        .expect("one direction and one centre per ray, one track over all of them")[0];
    let mut information = Matrix3::<f64>::zeros();
    let mut sum_sq = 0.0;
    for r in rays {
        let to_point = t.point - r.centre;
        let range = to_point.norm();
        let angle = to_point
            .cross(&r.direction)
            .norm()
            .atan2(to_point.dot(&r.direction));
        sum_sq += (angle / r.pixel_angle).powi(2);
        let d = r.direction;
        information += (Matrix3::identity() - d * d.transpose()) / (range * r.pixel_angle).powi(2);
    }
    let smallest = information
        .symmetric_eigenvalues()
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let sigma = if smallest > 0.0 {
        1.0 / smallest.sqrt()
    } else {
        f64::INFINITY
    };
    Solved {
        point: t.point,
        in_front: t.in_front_of_all_cameras,
        sigma,
        residual_px: (sum_sq / rays.len() as f64).sqrt(),
    }
}

/// Each point's own uncertainty, from its own tracks through its own cameras:
/// infinite for a point that did not triangulate in front of them.
fn own_sigmas(own: &[Carried]) -> Vec<f64> {
    own.iter()
        .map(|c| match c {
            Carried::Triangulated(s) if s.in_front && s.point.iter().all(|v| v.is_finite()) => {
                s.sigma
            }
            _ => f64::INFINITY,
        })
        .collect()
}

/// The median residual of the tracks that triangulated in front.
fn middle_residual(carried: &[Carried]) -> Option<f64> {
    let mut residuals: Vec<f64> = carried
        .iter()
        .filter_map(|c| match c {
            Carried::Triangulated(s) if s.in_front && s.residual_px.is_finite() => {
                Some(s.residual_px)
            }
            _ => None,
        })
        .collect();
    (!residuals.is_empty()).then(|| median_in_place(&mut residuals))
}

/// The correspondence of a place `own` of the track's own reconstruction and
/// a place `other` in the other one, in source-then-target order.
fn places(
    side: TrackSide,
    own: (Point3<f64>, f64),
    other: (Point3<f64>, f64),
) -> WeightedCorrespondence {
    let ((source, source_sigma), (target, target_sigma)) = match side {
        TrackSide::Source => (own, other),
        TrackSide::Target => (other, own),
    };
    WeightedCorrespondence {
        source,
        target,
        source_sigma,
        target_sigma,
    }
}

/// The correspondences of `from`'s tracks triangulated through the other's
/// cameras, gated on their residuals, and the counts that describe them.
fn triangulated_correspondences(
    from: &SfmrReconstruction,
    carried: &[Carried],
    own_sigma: &[f64],
    side: TrackSide,
    out: &mut Vec<CrossCorrespondence>,
) -> CarriedTracks {
    let mut report = CarriedTracks::default();
    let mut valid: Vec<(usize, Solved)> = Vec::new();
    for (p, c) in carried.iter().enumerate() {
        match c {
            Carried::Triangulated(s) => {
                report.tracks += 1;
                let finite = s.point.iter().all(|v| v.is_finite()) && s.residual_px.is_finite();
                if s.in_front && finite && s.sigma.is_finite() && own_sigma[p].is_finite() {
                    valid.push((p, *s));
                }
            }
            Carried::OneImage { .. } => report.one_image_tracks += 1,
            Carried::Nothing => {}
        }
    }
    report.triangulated = valid.len();
    let mut residuals: Vec<f64> = valid.iter().map(|(_, s)| s.residual_px).collect();
    if residuals.is_empty() {
        return report;
    }
    let median = median_in_place(&mut residuals);
    report.median_residual_px = Some(median);
    let gate = (RESIDUAL_GATE_FACTOR * median).max(RESIDUAL_GATE_FLOOR_PX);
    for (p, s) in valid {
        if s.residual_px > gate {
            continue;
        }
        let own = (from.point_set.points[p].position, own_sigma[p]);
        out.push(CrossCorrespondence {
            places: places(side, own, (s.point, s.sigma)),
            track_of: side,
            carried_by: CarriedBy::Triangulation,
            point: p as u32,
        });
        report.kept += 1;
    }
    report
}

/// The correspondences of `from`'s tracks seen in one shared image, each
/// placed on `onto`'s patch squares or surfaces in that image, and the count
/// of them in `report`. A keypoint no square holds gives none: the resolver is
/// asked for no extrapolated place.
///
/// The place is the resolver's position: the texel the keypoint's ray meets,
/// on the resolved point's own patch. Its 1-σ length is the depth uncertainty
/// along the ray: the resolved point's own uncertainty `σ_q`, its 1-σ length
/// along its least-constrained direction (usually its depth along its own
/// rays), standing in for the uncertainty of where its patch plane lies,
/// which nothing measures per point, grown by the resolver's offset
/// factor `1 + w·ρ²` for a texel `ρ = max(|s|, |t|)` half-sizes from the patch
/// centre (`w` the resolver's `offset_weight`, times its
/// `placeholder_normal_factor` for a placeholder normal), since a tilt of the
/// patch moves the plane most at its edge, and divided by `|n·d|`, the cosine
/// between the ray and the patch normal, since an offset of the plane along
/// its normal moves the meeting along an oblique ray by that much more.
#[allow(clippy::too_many_arguments)]
fn one_image_correspondences(
    from: &SfmrReconstruction,
    carried: &[Carried],
    from_sigma: &[f64],
    onto: &SfmrReconstruction,
    onto_sigma: &[f64],
    report: &mut CarriedTracks,
    side: TrackSide,
    out: &mut Vec<CrossCorrespondence>,
) {
    let queries: Vec<(usize, u32, [f64; 2])> = carried
        .iter()
        .enumerate()
        .filter_map(|(p, c)| match c {
            Carried::OneImage { image, pixel } if from_sigma[p].is_finite() => {
                Some((p, *image, *pixel))
            }
            _ => None,
        })
        .collect();
    if queries.is_empty() {
        return;
    }
    if onto.point_set.patch_u_halfvec_xyz.is_none() {
        report.one_image_without_patch_frames = true;
        return;
    }
    let edited = EditedReconstruction::new(Arc::new(onto.clone()));
    let options = MeasurementEndpointOptions {
        max_past_border_patch_widths: 0.0,
        ..Default::default()
    };
    let endpoints: Vec<(u32, [f64; 2])> = queries.iter().map(|&(_, i, px)| (i, px)).collect();
    let answers = resolve_measurement_endpoints(&edited, &endpoints, &options);
    for (&(p, image, pixel), answer) in queries.iter().zip(answers) {
        let Ok(resolution) = answer else {
            continue;
        };
        let chosen = resolution.chosen();
        let EndpointPosition::Finite { position } = chosen.position else {
            continue;
        };
        let q = chosen.point as usize;
        let Some(&plane_sigma) = onto_sigma.get(q) else {
            continue;
        };
        let Some(view) = edited.point(chosen.point) else {
            continue;
        };
        let (Some(patch), Some(ray)) = (
            view.patch_frame(),
            onto.image_set.world_ray(image as usize, pixel),
        ) else {
            continue;
        };
        let placeholder = view.normal_confidence() == Some(0);
        let weight = options.offset_weight
            * if placeholder {
                options.placeholder_normal_factor
            } else {
                1.0
            };
        let [s, t] = chosen.patch_coords;
        let rho = s.abs().max(t.abs());
        let incidence = patch.normal().dot(&ray).abs();
        let sigma = plane_sigma * (1.0 + weight * rho * rho) / incidence;
        if !(sigma.is_finite() && sigma > 0.0) {
            continue;
        }
        let own = (from.point_set.points[p].position, from_sigma[p]);
        out.push(CrossCorrespondence {
            places: places(side, own, (Point3::from(position), sigma)),
            track_of: side,
            carried_by: CarriedBy::Surface,
            point: p as u32,
        });
        report.one_image_resolved += 1;
    }
}

#[cfg(test)]
mod tests;
