// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The points a cover patch starts from: which points are candidates, the
//! photographs of the points near each, the size its neighbourhood suggests,
//! and the plane, centre and reference photograph a start begins with.

use nalgebra::{Point3, Vector3};
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;
use rand::SeedableRng;
use rayon::prelude::*;

use crate::bench::track_at_pixel::ViewCamera;
use crate::numeric::median;
use crate::patch::cloud::{pca_plane_normal, OrientedPatch};
use crate::patch::normal_refine::ProjectedImage;
use crate::reconstruction::data::SfmrReconstruction;
use crate::spatial::PointCloud3;

use super::{square, MIN_FACING_COSINE};

/// How far around a start the points of its group lie, in the start's
/// half-extents.
const GROUP_RADIUS: f64 = 3.0;
/// The points a group needs for a plane to be fitted to it.
const MIN_GROUP_POINTS: usize = 5;
/// The points that must lie on a group's plane.
const MIN_PLANE_POINTS: usize = 4;
/// How far from the plane a group's point may lie and count as on it, in the
/// start's half-extents: a solve's points are off the surface by about half
/// the size of their patches.
const PLANE_TOLERANCE: f64 = 0.5;
/// The triples of points a group's plane is sought among.
const PLANE_TRIPLES: usize = 60;
/// The seed of the triples.
const PLANE_SEED: u64 = 1;
/// How many times a start's half-extent is doubled to guess the size its
/// patch reaches.
const GUESS_DOUBLINGS: i32 = 2;
/// The points a neighbourhood needs for its flatness to be judged.
const MIN_FLAT_POINTS: usize = 6;
/// The most points a flatness is judged from, taken evenly by index.
const MAX_FLAT_POINTS: usize = 400;
/// The median distance from their plane, as a share of the neighbourhood's
/// radius, past which the points are not one plane.
const MAX_FLAT_OFFSET: f64 = 0.05;

/// One photograph as the cover reads it.
pub(super) struct Photo<'a> {
    /// The photograph and its projection.
    pub(super) view: &'a ProjectedImage<'a>,
    /// The same camera, for arithmetic on single points.
    pub(super) camera: ViewCamera<'a>,
    /// Whether the image has a pose. One without is never read.
    pub(super) posed: bool,
}

impl Photo<'_> {
    /// Whether `pixel` is on the photograph.
    pub(super) fn holds(&self, pixel: [f64; 2]) -> bool {
        // A keypoint is stored as `f32`, which must not round up to the edge.
        const EDGE: f64 = 0.01;
        pixel[0] > 0.0
            && pixel[1] > 0.0
            && pixel[0] < f64::from(self.camera.width) - EDGE
            && pixel[1] < f64::from(self.camera.height) - EDGE
    }

    /// Photograph pixels per world length at `place`, facing the camera.
    pub(super) fn scale(&self, place: &Vector3<f64>) -> f64 {
        self.camera.focal / (self.camera.center - place).norm()
    }

    /// The cosine between `normal` and the direction from `place` to the
    /// camera.
    pub(super) fn facing(&self, place: &Vector3<f64>, normal: &Vector3<f64>) -> f64 {
        (self.camera.center - place)
            .try_normalize(0.0)
            .map_or(-1.0, |ray| ray.dot(normal))
    }
}

/// A point a cover patch may start from.
pub(super) struct Candidate {
    /// Its index in the input.
    pub(super) point: u32,
    /// Its position.
    pub(super) position: Vector3<f64>,
    /// Half the side of its own patch.
    pub(super) half: f64,
    /// Its patch's unit `u` axis.
    pub(super) u_axis: Vector3<f64>,
    /// Its patch's normal.
    pub(super) normal: Vector3<f64>,
    /// The images that observe it, ascending, with the keypoint in each.
    pub(super) track: Vec<(u32, [f64; 2])>,
    /// Half the side of a square one photograph pixel wide at the point, in
    /// the median photograph of its track.
    pub(super) pixel_half: f64,
}

/// Where a start begins: its square's position and axes, and its reference
/// photograph.
pub(super) struct StartFrame {
    /// The square's centre and axes, at the start's own half-extent.
    pub(super) patch: OrientedPatch,
    /// The reference image.
    pub(super) reference: u32,
    /// The start's keypoint in it.
    pub(super) keypoint: [f64; 2],
    /// The world ray through that keypoint.
    pub(super) ray: Vector3<f64>,
}

/// The candidates of a reconstruction, in the order of their points.
pub(super) struct Candidates {
    pub(super) all: Vec<Candidate>,
    /// An index of their positions.
    cloud: PointCloud3<f64>,
    /// Points at infinity.
    pub(super) at_infinity: usize,
    /// Finite points with no patch frame or fewer than two photographs.
    pub(super) unusable: usize,
    /// Per image, the finite points its photograph shows.
    pub(super) seen: Vec<Vec<Vector3<f64>>>,
}

impl Candidates {
    /// Read the candidates of `recon` through `photos`.
    pub(super) fn of(recon: &SfmrReconstruction, photos: &[Photo<'_>]) -> Self {
        let set = &recon.point_set;
        let mut seen = vec![Vec::new(); photos.len()];
        let (mut all, mut at_infinity, mut unusable) = (Vec::new(), 0, 0);
        for (p, point) in set.points.iter().enumerate() {
            if point.is_at_infinity() {
                at_infinity += 1;
                continue;
            }
            let position = point.position.coords;
            let rows = set.observation_offsets[p]..set.observation_offsets[p + 1];
            let mut track: Vec<(u32, [f64; 2])> = Vec::with_capacity(rows.len());
            for row in rows {
                let image = set.tracks[row].image_index;
                if !photos[image as usize].posed || track.iter().any(|&(i, _)| i == image) {
                    continue;
                }
                if let Some(xy) = set.keypoints_xy() {
                    track.push((image, [f64::from(xy[[row, 0]]), f64::from(xy[[row, 1]])]));
                }
            }
            track.sort_by_key(|&(image, _)| image);
            if position.iter().all(|c| c.is_finite()) {
                for &(image, _) in &track {
                    seen[image as usize].push(position);
                }
            }
            let frame = set.stored_patch_frame(p).and_then(|frame| {
                let u = Vector3::from(frame.u.map(f64::from));
                let v = Vector3::from(frame.v.map(f64::from));
                let across = u.cross(&v);
                let normal = across.try_normalize(0.0)?;
                Some((across.norm().sqrt(), u.try_normalize(0.0)?, normal))
            });
            let sizes: Vec<f64> = track
                .iter()
                .map(|&(image, _)| 0.5 / photos[image as usize].scale(&position))
                .collect();
            let pixel_half = median(&sizes);
            match frame {
                Some((half, u_axis, normal))
                    if track.len() >= 2
                        && half.is_finite()
                        && half > 0.0
                        && pixel_half.is_finite()
                        && pixel_half > 0.0
                        && position.iter().all(|c| c.is_finite()) =>
                {
                    all.push(Candidate {
                        point: p as u32,
                        position,
                        half,
                        u_axis,
                        normal,
                        track,
                        pixel_half,
                    });
                }
                _ => unusable += 1,
            }
        }
        let flat: Vec<f64> = all
            .iter()
            .flat_map(|c| [c.position.x, c.position.y, c.position.z])
            .collect();
        Self {
            cloud: PointCloud3::new(&flat, all.len()),
            all,
            at_infinity,
            unusable,
            seen,
        }
    }

    /// The candidates within `radius` of `place`, ascending.
    pub(super) fn within(&self, place: &Vector3<f64>, radius: f64) -> Vec<usize> {
        let (_, found) = self
            .cloud
            .within_radius(&[place.x, place.y, place.z], 1, radius);
        let mut found: Vec<usize> = found.into_iter().map(|k| k as usize).collect();
        // The search gives them in no order, and every sum and every choice
        // made over them must not depend on that.
        found.sort_unstable();
        found
    }

    /// The images that observe any of `candidates`, ascending.
    pub(super) fn images(&self, candidates: &[usize]) -> Vec<u32> {
        let mut images: Vec<u32> = candidates
            .iter()
            .flat_map(|&k| self.all[k].track.iter().map(|&(image, _)| image))
            .collect();
        images.sort_unstable();
        images.dedup();
        images
    }

    /// Per candidate, the images its patch is likely to be seen in: those of
    /// the points within two of its half-extents.
    pub(super) fn neighbourhood_images(&self) -> Vec<Vec<u32>> {
        self.all
            .par_iter()
            .map(|c| self.images(&self.within(&c.position, 2.0 * c.half)))
            .collect()
    }

    /// Per candidate, the half-extent its patch is likely to reach: its own,
    /// doubled up to [`GUESS_DOUBLINGS`] times while the points within it lie
    /// near one plane, and never a square wider than a quarter of the
    /// photographs' shorter side. It decides only the order of the starts.
    pub(super) fn guessed_halves(&self, photos: &[Photo<'_>]) -> Vec<f64> {
        let widest = photos
            .iter()
            .filter(|p| p.posed)
            .map(|p| f64::from(p.camera.width.min(p.camera.height)))
            .fold(f64::INFINITY, f64::min)
            / 4.0;
        self.all
            .par_iter()
            .map(|c| {
                let mut guess = c.half;
                for k in 1..=GUESS_DOUBLINGS {
                    let radius = c.half * 2f64.powi(k);
                    if radius / c.pixel_half > widest {
                        break;
                    }
                    let near = self.within(&c.position, radius);
                    if near.len() < MIN_FLAT_POINTS {
                        continue;
                    }
                    let step = near.len().div_ceil(MAX_FLAT_POINTS);
                    let points: Vec<Point3<f64>> = near
                        .iter()
                        .step_by(step)
                        .map(|&j| Point3::from(self.all[j].position))
                        .collect();
                    if flat_offset(&points) > MAX_FLAT_OFFSET * radius {
                        break;
                    }
                    guess = radius;
                }
                guess
            })
            .collect()
    }

    /// Where candidate `k` starts: the plane fitted to its group, and the
    /// place on it its keypoint in the reference photograph shows. `None`
    /// where the reference's lens gives the keypoint no ray.
    pub(super) fn start_frame(&self, k: usize, photos: &[Photo<'_>]) -> Option<StartFrame> {
        let c = &self.all[k];
        let group: Vec<Vector3<f64>> = self
            .within(&c.position, GROUP_RADIUS * c.half)
            .into_iter()
            .map(|j| self.all[j].position)
            .collect();
        let eye: Vector3<f64> = c
            .track
            .iter()
            .map(|&(image, _)| photos[image as usize].camera.center)
            .sum::<Vector3<f64>>()
            / c.track.len() as f64;
        let plane = plane_of(&group, PLANE_TOLERANCE * c.half, &eye);
        let (mut on_plane, mut normal) = plane.unwrap_or((c.position, c.normal));
        // The track's photograph that faces the plane most directly.
        let facing = |image: u32| photos[image as usize].facing(&c.position, &normal);
        let mut best = 0;
        for j in 1..c.track.len() {
            if facing(c.track[j].0) > facing(c.track[best].0) {
                best = j;
            }
        }
        let (reference, keypoint) = c.track[best];
        if facing(reference) <= MIN_FACING_COSINE {
            (on_plane, normal) = (c.position, c.normal);
        }
        let camera = &photos[reference as usize].camera;
        let ray = camera.ray(keypoint)?.try_normalize(0.0)?;
        let along = (on_plane - camera.center).dot(&normal) / ray.dot(&normal);
        let mut centre = camera.center + ray * along;
        let moved = (centre - c.position).norm();
        if !(moved <= c.half && along > 0.0) {
            // The plane puts the centre off the start, so the start's own
            // distance along the ray is kept.
            centre = camera.center + ray * (c.position - camera.center).dot(&ray);
        }
        let u_axis = (c.u_axis - normal * c.u_axis.dot(&normal))
            .try_normalize(1e-9)
            .unwrap_or_else(|| {
                let other = if normal.x.abs() < 0.9 {
                    Vector3::x()
                } else {
                    Vector3::y()
                };
                normal.cross(&other).normalize()
            });
        Some(StartFrame {
            patch: square(centre, u_axis, normal, c.half),
            reference,
            keypoint,
            ray,
        })
    }
}

/// The median distance of `points` from the plane of their normal through the
/// median of each coordinate.
fn flat_offset(points: &[Point3<f64>]) -> f64 {
    let normal = pca_plane_normal(points);
    let middle = Vector3::from_fn(|axis, _| {
        median(&points.iter().map(|p| p.coords[axis]).collect::<Vec<f64>>())
    });
    median(
        &points
            .iter()
            .map(|p| (p.coords - middle).dot(&normal).abs())
            .collect::<Vec<f64>>(),
    )
}

/// The plane most of `group` lies on, as a place on it and its normal on the
/// side of `eye`: of [`PLANE_TRIPLES`] planes through three of the points, the
/// one with the smallest sum of distances cut off at `tolerance`, fitted again
/// to the points within `tolerance` of it. `None` for a group with too few
/// points, or too few of them on the plane.
fn plane_of(
    group: &[Vector3<f64>],
    tolerance: f64,
    eye: &Vector3<f64>,
) -> Option<(Vector3<f64>, Vector3<f64>)> {
    if group.len() < MIN_GROUP_POINTS {
        return None;
    }
    let mut rng = StdRng::seed_from_u64(PLANE_SEED);
    let mut best: Option<(f64, Vector3<f64>, Vector3<f64>)> = None;
    for _ in 0..PLANE_TRIPLES {
        let triple: Vec<&Vector3<f64>> = group.sample(&mut rng, 3).collect();
        let (a, b, c) = (triple[0], triple[1], triple[2]);
        let Some(normal) = (b - a).cross(&(c - a)).try_normalize(1e-300) else {
            continue;
        };
        let cost: f64 = group
            .iter()
            .map(|x| (x - a).dot(&normal).abs().min(tolerance))
            .sum();
        if best.as_ref().is_none_or(|(least, _, _)| cost < *least) {
            best = Some((cost, *a, normal));
        }
    }
    let (_, place, normal) = best?;
    let on: Vec<Point3<f64>> = group
        .iter()
        .filter(|x| (*x - place).dot(&normal).abs() < tolerance)
        .map(|x| Point3::from(*x))
        .collect();
    if on.len() < MIN_PLANE_POINTS {
        return None;
    }
    let middle = on.iter().map(|x| x.coords).sum::<Vector3<f64>>() / on.len() as f64;
    let normal = pca_plane_normal(&on);
    let side = if (eye - middle).dot(&normal) > 0.0 {
        1.0
    } else {
        -1.0
    };
    Some((middle, normal * side))
}
