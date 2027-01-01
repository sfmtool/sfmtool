// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The vertices of the drawn edges that are in other images, projected into
//! the image shown, and the lines to and between them.
//!
//! A vertex's position comes from its reading
//! ([`crate::annotations::edge::reading`]). It is projected with the pose of
//! the image shown and that image's own intrinsics, so through its lens and its
//! rolling shutter. A line is the segment between two positions, sampled until
//! it is drawn as the curve the lens makes of it and cut off at the border of
//! the photograph. Everything is worked out once for an image
//! ([`super::EdgeLayerCache::project`]), in the image's pixels, so a pan or a
//! zoom projects nothing. See `specs/gui/annotation-view.md` § "Drawing edges".

use std::collections::BTreeMap;

use nalgebra::Vector3;
use sfmtool_core::camera::report::forward_fold_deg;
use sfmtool_core::geometry::RigidTransform;
use sfmtool_core::reconstruction::measurement_endpoint::EndpointPosition;
use sfmtool_core::reconstruction::ImageSet;
use sfmtool_core::{CameraIntrinsics, EdgeVertex};

use crate::annotations::edge::reading::VertexReading;
use crate::scene::ImageRef;

use super::EdgeLayer;

#[cfg(test)]
mod tests;

/// How far a drawn line may be from the curve it stands for, in pixels of the
/// photograph.
const TOLERANCE: f64 = 0.1;

/// How many times a line is halved at most: where it runs off the lens model's
/// domain, the place it stops at is found to a 4096th of the angle it is seen
/// across.
const MOST_HALVINGS: u32 = 12;

/// A camera-frame vector shorter than this has no direction: a vertex at the
/// camera's centre, or what is left of one direction across another that is the
/// same or opposite.
const LEAST_RAY: f64 = 1e-9;

/// How near to straight away from where it looks a fisheye shows nothing, in
/// radians. Directions that close together there are on opposite sides of the
/// picture, and the lens models put the one exactly there in the middle of it, so
/// a line through there would be drawn across the photograph. It is wider than the
/// angle between two places of a line halved [`MOST_HALVINGS`] times, which is at
/// most a 4096th of a half turn.
const BEHIND: f64 = 3e-3;

/// A vertex of a drawn edge as the edge holds it, whatever image it is in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PlacedVertex {
    /// The vertex as the file stores it.
    pub(super) vertex: EdgeVertex,
    /// Its pixel in its own image.
    pub(super) pixel: [f64; 2],
    /// Its homogeneous position in the reconstruction's own frame, `w = 0` for
    /// one at infinity, or `None` where it has none.
    position: Option<(Vector3<f64>, f64)>,
}

impl PlacedVertex {
    pub(super) fn new(
        vertex: EdgeVertex,
        pixel: [f64; 2],
        reading: Option<&VertexReading>,
    ) -> Self {
        let position = reading.and_then(|reading| reading.as_ref().ok());
        Self {
            vertex,
            pixel,
            position: position.map(|resolution| match resolution.position() {
                EndpointPosition::Finite { position } => (position.into(), 1.0),
                EndpointPosition::AtInfinity { direction } => (direction.into(), 0.0),
            }),
        }
    }
}

/// A vertex of another image where the image shown sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ProjectedVertex {
    /// Its index in the edge.
    pub(super) index: usize,
    /// The image it is in, and its pixel there.
    pub(super) own_image: u32,
    pub(super) own_pixel: [f64; 2],
    /// Where it projects in the image shown.
    pub(super) pixel: [f64; 2],
}

/// A line of an edge with an end that is in another image.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ProjectedLine {
    /// The index of the vertex it comes from; it goes to the next.
    pub(super) first: usize,
    /// Where its two ends are, in or outside the photograph: `None` where one
    /// does not project.
    pub(super) ends: [Option<[f64; 2]>; 2],
    /// The parts of it inside the photograph, each a polyline.
    pub(super) runs: Vec<Vec<[f64; 2]>>,
}

/// What one edge has of other images in the image shown.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ProjectedEdge {
    /// Its index in the layer's `drawn`.
    pub(super) drawn: usize,
    /// In the edge's order.
    pub(super) vertices: Vec<ProjectedVertex>,
    pub(super) lines: Vec<ProjectedLine>,
}

impl ProjectedEdge {
    /// The vertex at index `index` of the edge, where it is drawn.
    pub(super) fn vertex(&self, index: usize) -> Option<&ProjectedVertex> {
        let place = self
            .vertices
            .binary_search_by_key(&index, |v| v.index)
            .ok()?;
        Some(&self.vertices[place])
    }
}

/// The edges with something of another image in one image, in draw order.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct ProjectedEdges {
    /// The image they are projected into, or `None` before any.
    pub(super) image: Option<ImageRef>,
    pub(super) edges: Vec<ProjectedEdge>,
}

impl ProjectedEdges {
    /// What `layer`'s edges have of other images in `image`: every vertex and
    /// line of the focused item, and of a stored edge the vertices before and
    /// after each of its vertices in `image` with the lines to them. Nothing in
    /// an image with no pose.
    pub(super) fn of(layer: &EdgeLayer, image_set: &ImageSet, image: ImageRef) -> Self {
        let nothing = Self {
            image: Some(image),
            edges: Vec::new(),
        };
        let Some(view) = View::of(image_set, image) else {
            return nothing;
        };
        let here = layer.images.get(&view.image).map_or(&[][..], Vec::as_slice);
        let item = layer.drawn.iter().position(|drawn| drawn.stored.is_none());
        let stored = here.iter().filter(|edge| Some(edge.drawn) != item);
        let mut edges: Vec<ProjectedEdge> = stored
            .filter_map(|edge| {
                let vertices = &layer.drawn[edge.drawn].vertices;
                let lines = edge.vertices.iter().flat_map(|v| {
                    let before = v.index.checked_sub(1);
                    before.into_iter().chain([v.index])
                });
                view.edge(edge.drawn, vertices, lines)
            })
            .collect();
        // The item is drawn last.
        edges.extend(item.and_then(|drawn| {
            let vertices = &layer.drawn[drawn].vertices;
            view.edge(drawn, vertices, 0..vertices.len())
        }));
        Self { edges, ..nothing }
    }
}

/// A vertex as one image sees it.
#[derive(Debug, Clone, Copy)]
struct Seen {
    /// Whether it is one of that image's own.
    own: bool,
    /// The unit vector from the camera's centre to its position, in the camera's
    /// frame.
    ray: Option<Vector3<f64>>,
    /// Where that projects, in or outside the photograph.
    projected: Option<[f64; 2]>,
    /// Where it is drawn: its own pixel, or where it projects.
    at: Option<[f64; 2]>,
}

/// The image the edges are projected into.
struct View {
    image: u32,
    camera: CameraIntrinsics,
    cam_from_world: RigidTransform,
    /// The photograph's width and height.
    size: [f64; 2],
    /// How far from where the camera looks a direction is drawn, in radians
    /// ([`reach_of`]).
    reach: f64,
}

/// How far from where `camera` looks a direction has a place of its own in the
/// picture, in radians. A fisheye's is where its lens model folds back, past which
/// it gives directions behind the camera places nearer and nearer the middle, and
/// otherwise all but [`BEHIND`] of straight behind. The other models refuse what
/// they do not show, but for a rolling shutter's step ([`View::out_of_step`]).
fn reach_of(camera: &CameraIntrinsics) -> f64 {
    if !camera.model.needs_ray_path() || camera.model.is_equirectangular() {
        return f64::INFINITY;
    }
    let fold = forward_fold_deg(camera).map_or(f64::INFINITY, f64::to_radians);
    fold.min(std::f64::consts::PI - BEHIND)
}

impl View {
    /// `None` for an image that is not in the set or has no pose.
    fn of(image_set: &ImageSet, image: ImageRef) -> Option<Self> {
        image_set
            .images
            .get(image.index())
            .filter(|i| i.is_posed())?;
        let (camera, cam_from_world) = crate::bench::geometry::view_of(image_set, image.index())?;
        Some(Self {
            image: u32::try_from(image.index()).ok()?,
            size: [camera.width, camera.height].map(f64::from),
            reach: reach_of(&camera),
            camera,
            cam_from_world,
        })
    }

    /// What the edge `drawn` with `vertices` has here: the lines named by the
    /// vertex each comes from, those between two of the image's own vertices
    /// left out, and the vertices of other images at their ends. `None` where
    /// that is nothing.
    fn edge(
        &self,
        drawn: usize,
        vertices: &[PlacedVertex],
        lines: impl IntoIterator<Item = usize>,
    ) -> Option<ProjectedEdge> {
        let mut seen: BTreeMap<usize, Seen> = BTreeMap::new();
        let mut look = |index: usize| -> Option<Seen> {
            let vertex = vertices.get(index)?;
            Some(*seen.entry(index).or_insert_with(|| self.see(vertex)))
        };
        let mut edge = ProjectedEdge {
            drawn,
            vertices: Vec::new(),
            lines: Vec::new(),
        };
        for first in lines {
            let (Some(a), Some(b)) = (look(first), look(first + 1)) else {
                continue;
            };
            if a.own && b.own {
                continue;
            }
            let runs = self.line(&a, &b);
            if !runs.is_empty() {
                edge.lines.push(ProjectedLine {
                    first,
                    ends: [a.at, b.at],
                    runs,
                });
            }
        }
        edge.vertices = seen
            .into_iter()
            .filter(|(_, seen)| !seen.own)
            .filter_map(|(index, seen)| {
                let pixel = seen.at.filter(|at| self.holds(*at))?;
                let placed = &vertices[index];
                Some(ProjectedVertex {
                    index,
                    own_image: placed.vertex.image,
                    own_pixel: placed.pixel,
                    pixel,
                })
            })
            .collect();
        (!edge.vertices.is_empty() || !edge.lines.is_empty()).then_some(edge)
    }

    fn see(&self, placed: &PlacedVertex) -> Seen {
        let ray = placed
            .position
            .map(|(xyz, w)| self.cam_from_world.transform_point_homogeneous(xyz, w))
            .and_then(|ray| ray.try_normalize(LEAST_RAY));
        let projected = ray.and_then(|ray| self.project(ray));
        let own = placed.vertex.image == self.image;
        let pixel = Some(placed.pixel).filter(|pixel| pixel.iter().all(|v| v.is_finite()));
        Seen {
            own,
            ray,
            projected,
            at: if own { pixel } else { projected },
        }
    }

    /// Where the camera-frame direction `ray` lands, in or outside the
    /// photograph. `None` behind a camera whose lens does not see there, and
    /// outside the domain of the lens model or past its [`reach_of`], and where
    /// its rolling shutter's step means nothing ([`Self::out_of_step`]).
    fn project(&self, ray: Vector3<f64>) -> Option<[f64; 2]> {
        if ray.x.hypot(ray.y).atan2(-ray.z) > self.reach || self.out_of_step(ray) {
            return None;
        }
        self.camera
            .project_homogeneous(&RigidTransform::identity(), ray, 0.0)
            .filter(|pixel| pixel.iter().all(|v| v.is_finite()))
    }

    /// Whether `ray` would land further than the photograph's own size outside it
    /// without the camera's rolling shutter. The step of one grows with the cube of
    /// the distance from the middle, so near a right angle from where the camera
    /// looks it is longer than that distance and can lead back into the photograph.
    fn out_of_step(&self, ray: Vector3<f64>) -> bool {
        if self.camera.rolling_shutter.is_none() {
            return false;
        }
        let Some((x, y)) = self.camera.model.distort_ray(ray.into()) else {
            return true;
        };
        let (focal, middle) = (self.camera.focal_lengths(), self.camera.principal_point());
        let still = [focal.0 * x + middle.0, focal.1 * y + middle.1];
        (0..2).any(|k| !(-self.size[k]..=2.0 * self.size[k]).contains(&still[k]))
    }

    fn holds(&self, pixel: [f64; 2]) -> bool {
        (0..2).all(|k| (0.0..=self.size[k]).contains(&pixel[k]))
    }

    /// The parts inside the photograph of the line from `a` to `b`.
    ///
    /// The segment between two positions is seen along the rays between theirs,
    /// whatever their distances, so a position at infinity needs no case of its
    /// own. The places on it are taken by the angle from the first ray ([`Turn`]),
    /// since a segment that passes close to the camera turns through most of its
    /// angle in a small part of its length. An end that is the image's own vertex
    /// is at its pixel, which can be off its position's projection by the error of
    /// the keypoint its patch is seen at; the line is moved by that much there and
    /// by less toward its other end. Where a vertex of the image has no position,
    /// or one the image does not see, the line is straight to where the other is
    /// drawn.
    fn line(&self, a: &Seen, b: &Seen) -> Vec<Vec<[f64; 2]>> {
        let mut runs = Runs::new(self.size);
        let moved = |seen: &Seen| match (seen.own, seen.at, seen.projected) {
            (false, ..) => Some([0.0; 2]),
            (true, Some(at), Some(projected)) => Some(self.camera.pixel_offset(projected, at)),
            (true, ..) => None,
        };
        if let (Some(from), Some(to), Some(by_a), Some(by_b)) = (a.ray, b.ray, moved(a), moved(b)) {
            let turn = Turn::new(from, to);
            let at = |t: f64| {
                let [x, y] = self.project(turn.at(t)?)?;
                let by = |k: usize| by_a[k] * (1.0 - t) + by_b[k] * t;
                Some([x + by(0), y + by(1)])
            };
            self.sample(
                &at,
                [(0.0, at(0.0)), (1.0, at(1.0))],
                MOST_HALVINGS,
                &mut runs,
            );
        } else if let (Some(from), Some(to)) = (a.at, b.at) {
            self.chord(from, to, &mut runs);
        }
        runs.done
    }

    /// Add the curve `at` between two of its parameters to `runs`, as the
    /// chords that keep within [`TOLERANCE`] of it.
    fn sample(
        &self,
        at: &impl Fn(f64) -> Option<[f64; 2]>,
        [(t0, p0), (t1, p1)]: [(f64, Option<[f64; 2]>); 2],
        halvings: u32,
        runs: &mut Runs,
    ) {
        let inside = [0.25, 0.5, 0.75].map(|s| at(t0 + (t1 - t0) * s));
        let middle = (0.5 * (t0 + t1), inside[1]);
        let all = [p0, inside[0], inside[1], inside[2], p1];
        if all.iter().all(Option::is_none) && halvings + 2 <= MOST_HALVINGS {
            return;
        }
        if let [Some(p0), Some(q0), Some(q1), Some(q2), Some(p1)] = all {
            let beside = |pixel| self.camera.pixel_beside(p0, pixel);
            let (inside, end) = ([q0, q1, q2].map(beside), beside(p1));
            let straight = inside
                .iter()
                .all(|q| distance_to_chord(*q, p0, end) <= TOLERANCE);
            if straight || halvings == 0 || self.misses(&[p0, q0, q1, q2, p1]) {
                self.chord(p0, p1, runs);
                return;
            }
        } else if halvings == 0 {
            return;
        }
        self.sample(at, [(t0, p0), middle], halvings - 1, runs);
        self.sample(at, [middle, (t1, p1)], halvings - 1, runs);
    }

    /// Whether `pixels` are all outside the photograph on one side of it.
    fn misses(&self, pixels: &[[f64; 2]]) -> bool {
        (0..2).any(|k| {
            pixels.iter().all(|p| p[k] < 0.0) || pixels.iter().all(|p| p[k] > self.size[k])
        })
    }

    /// Add the straight line from `from` to `to`. On a panorama it takes the
    /// short way round, in two parts where that crosses the seam.
    fn chord(&self, from: [f64; 2], to: [f64; 2], runs: &mut Runs) {
        let beside = self.camera.pixel_beside(from, to);
        runs.chord(from, beside);
        if beside != to {
            let round = to[0] - beside[0];
            runs.chord([from[0] + round, from[1]], to);
        }
    }
}

/// The turn from one direction to another, the shorter way round.
struct Turn {
    from: Vector3<f64>,
    to: Vector3<f64>,
    /// The unit vector at a right angle to `from` that it turns toward, or `None`
    /// where the two are the same or opposite.
    toward: Option<Vector3<f64>>,
    /// How far it turns, in radians.
    angle: f64,
}

impl Turn {
    /// `from` and `to` are unit vectors.
    fn new(from: Vector3<f64>, to: Vector3<f64>) -> Self {
        let along = from.dot(&to);
        let across = to - from * along;
        Self {
            from,
            to,
            toward: across.try_normalize(LEAST_RAY),
            angle: across.norm().atan2(along),
        }
    }

    /// The direction a fraction `t` of the way. `None` between two opposite
    /// directions, which have no one way between them.
    fn at(&self, t: f64) -> Option<Vector3<f64>> {
        if t <= 0.0 {
            return Some(self.from);
        }
        if t >= 1.0 {
            return Some(self.to);
        }
        match self.toward {
            Some(toward) => {
                let (sin, cos) = (self.angle * t).sin_cos();
                Some(self.from * cos + toward * sin)
            }
            None => (self.from.dot(&self.to) > 0.0).then_some(self.from),
        }
    }
}

/// The polylines made of the chords given so far.
struct Runs {
    size: [f64; 2],
    done: Vec<Vec<[f64; 2]>>,
}

impl Runs {
    fn new(size: [f64; 2]) -> Self {
        Self {
            size,
            done: Vec::new(),
        }
    }

    /// Add what is inside the photograph of the chord from `from` to `to`, to the
    /// last run where it goes on from it.
    fn chord(&mut self, from: [f64; 2], to: [f64; 2]) {
        let Some([from, to]) = clipped(from, to, self.size) else {
            return;
        };
        match self.done.last_mut() {
            Some(run) if run.last() == Some(&from) => run.push(to),
            _ => self.done.push(vec![from, to]),
        }
    }
}

/// The part of the segment from `a` to `b` in the rectangle from the origin to
/// `size`, its ends as they are where they are inside.
pub(super) fn clipped(a: [f64; 2], b: [f64; 2], size: [f64; 2]) -> Option<[[f64; 2]; 2]> {
    let d = [b[0] - a[0], b[1] - a[1]];
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for k in 0..2 {
        for (p, q) in [(-d[k], a[k]), (d[k], size[k] - a[k])] {
            if p == 0.0 {
                if q < 0.0 {
                    return None;
                }
            } else if p < 0.0 {
                t0 = t0.max(q / p);
            } else {
                t1 = t1.min(q / p);
            }
        }
    }
    let at = |t: f64| [a[0] + d[0] * t, a[1] + d[1] * t];
    (t0 <= t1).then(|| {
        [
            if t0 > 0.0 { at(t0) } else { a },
            if t1 < 1.0 { at(t1) } else { b },
        ]
    })
}

/// How far `p` is from the segment from `a` to `b`.
fn distance_to_chord(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (d, v) = ([b[0] - a[0], b[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
    let length2 = d[0] * d[0] + d[1] * d[1];
    let t = if length2 > 0.0 {
        ((v[0] * d[0] + v[1] * d[1]) / length2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (v[0] - d[0] * t).hypot(v[1] - d[1] * t)
}
