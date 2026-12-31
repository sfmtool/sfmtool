// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An edge's vertex moved to another image that sees the same place, for a
//! command that drops the image the vertex is in
//! (`specs/core/reconstruction/measurement-endpoint.md` § "Moving an edge's
//! vertex to another image").

use nalgebra::{Point3, Vector3};

use crate::camera::CameraIntrinsics;
use crate::geometry::RigidTransform;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::viewing_angle;
use crate::reconstruction::{EditedReconstruction, PointView};
use crate::{EdgeVertex, RotQuaternion};

use super::edge_vertex::resolve_vertex_among;
use super::{
    meet_plane, observations_by_image, texel_sighting, EdgeSide, EndpointCandidate,
    EndpointPosition, ExtrapolatedFrom, MeasurementEndpointOptions, TexelSighting,
};

/// How far apart, in widths of the patch, the places a vertex reads before and
/// after a move may be and still be one place: a quarter of a texel at the patch
/// resolution 24. With one flag it is there for the pixel's rounding to
/// `float32`, which a square seen nearly edge-on magnifies. With both it is also
/// how closely another point the position is then read from has to agree.
const SAME_PLACE_PATCH_WIDTHS: f64 = 0.01;

/// How far to each side of the vertex, in pixels of the image it is in, the two
/// rays are that carry a direction onto the patch's plane.
const PIXEL_STEP: f64 = 0.5;

/// Move each vertex whose image is not kept to a kept image that sees the same
/// place: entry `i` is `vertices[i]` itself where `kept[vertices[i].image]` is
/// `true`, the moved vertex where another image was found, and `None` where
/// there is none. An image past the end of `kept` is not kept. The images are
/// named by their indexes in `edited` throughout.
///
/// A vertex is moved from where it reads under its side flags
/// ([`resolve_edge_vertex`](super::resolve_edge_vertex)). The images it can go
/// to are those of the other observations of the point it reads, at the pixel
/// where each one's square holds the same texel, as
/// [`endpoint_views`](super::endpoint_views) offers them. Of those it takes the
/// one with the smallest viewing angle, a tie going to the lower image index,
/// among the images that are kept and where the moved vertex, read under its
/// flags, is at the same place. With one flag it has to be read from the same
/// point there. With both it may be read from another point, on either side, and
/// a view where both sides have a position is taken before any where one has
/// none, whatever the angles; the vertex keeps both flags in each case.
///
/// The tangent is carried by the mapping that carries the pixel, through the
/// plane of the patch, and is of unit length again. The two flags are exchanged
/// where the driver's right, carried the same way, is on the left of the carried
/// tangent, which is so only between two images of opposite handedness.
///
/// The observations are gathered in one pass over the reconstruction, whatever
/// the number of vertices, and in none where every vertex's image is kept.
///
/// ```
/// use std::sync::Arc;
/// use sfmtool_core::reconstruction::measurement_endpoint::{
///     move_edge_vertices, MeasurementEndpointOptions,
/// };
/// use sfmtool_core::reconstruction::EditedReconstruction;
/// use sfmtool_core::{EdgeVertex, SfmrReconstruction};
///
/// // The demo reconstruction stores no patch frames, so no vertex has a position.
/// let edited = EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(10)));
/// let vertex = |image| EdgeVertex {
///     image,
///     xy: [960.0, 540.0],
///     tangent_xy: [1.0, 0.0],
///     surface_left: true,
///     surface_right: false,
/// };
/// let mut kept = vec![true; edited.image_count()];
/// kept[1] = false;
/// let options = MeasurementEndpointOptions::default();
/// let moved = move_edge_vertices(&edited, &[vertex(0), vertex(1)], &kept, &options);
/// assert_eq!(moved, [Some(vertex(0)), None]);
/// ```
pub fn move_edge_vertices(
    edited: &EditedReconstruction,
    vertices: &[EdgeVertex],
    kept: &[bool],
    options: &MeasurementEndpointOptions,
) -> Vec<Option<EdgeVertex>> {
    use rayon::prelude::*;

    let is_kept = |image: u32| kept.get(image as usize) == Some(&true);
    if vertices.iter().all(|v| is_kept(v.image)) {
        return vertices.iter().copied().map(Some).collect();
    }
    if !edited.has_patch_frames() {
        return vertices
            .iter()
            .map(|v| is_kept(v.image).then_some(*v))
            .collect();
    }
    let by_image = observations_by_image(edited, None);
    vertices
        .par_iter()
        .map(|vertex| {
            if is_kept(vertex.image) {
                Some(*vertex)
            } else {
                moved_vertex(edited, vertex, &is_kept, &by_image, options)
            }
        })
        .collect()
}

/// `vertex` in the best image `is_kept` accepts, or `None` where there is none.
fn moved_vertex(
    edited: &EditedReconstruction,
    vertex: &EdgeVertex,
    is_kept: &impl Fn(u32) -> bool,
    by_image: &[Vec<(u32, usize)>],
    options: &MeasurementEndpointOptions,
) -> Option<EdgeVertex> {
    let read = |v: &EdgeVertex| {
        let observed = by_image
            .get(v.image as usize)
            .map_or(&[][..], Vec::as_slice);
        resolve_vertex_among(edited, v, options, observed).ok()
    };
    let before = read(vertex)?;
    let from = before.chosen();
    let view = edited.point(from.point)?;
    let patch = view.patch_frame()?;
    let carrier = PlaneCarrier::new(edited, vertex, &view, &patch, from)?;

    let texel = from.extrapolated_from.and_then(ExtrapolatedFrom::texel);
    let mut views: Vec<(f64, u32, TexelSighting)> = view
        .observations()
        .iter()
        .enumerate()
        .filter(|(k, obs)| *k != from.observation && is_kept(obs.image_index))
        .filter_map(|(k, obs)| {
            let image = obs.image_index;
            let sighting =
                texel_sighting(edited, &view, &patch, k, image, from.patch_coords, texel)?;
            let angle = viewing_angle(&sighting.square, &sighting.cam_from_world)
                .map_or(f64::INFINITY, |a| a.angle_deg);
            Some((angle, image, sighting))
        })
        .collect();
    // Stable, so two observations of the point in one image stay in track order.
    views.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let both_flags = vertex.surface_left && vertex.surface_right;
    let mut with_one_side = None;
    for (_, image, sighting) in &views {
        let intrinsics = edited.base.image_set.image_intrinsics(*image as usize);
        let Some(moved) = carrier.carry(vertex, *image, sighting, &intrinsics) else {
            continue;
        };
        let Some(after) = read(&moved) else { continue };
        if !same_place(from, after.chosen(), &patch)
            || !(both_flags || after.chosen().point == from.point)
        {
            continue;
        }
        if !both_flags || EdgeSide::BOTH.iter().all(|&s| after.pick(s).is_some()) {
            return Some(moved);
        }
        with_one_side.get_or_insert(moved);
    }
    with_one_side
}

/// Whether two readings are of one place: within [`SAME_PLACE_PATCH_WIDTHS`] of
/// each other in widths of `patch`, which the first is on. Two directions at
/// infinity are compared as the unit vectors they are, whose patch has its width
/// on the unit sphere; a direction and a position are two places.
fn same_place(a: &EndpointCandidate, b: &EndpointCandidate, patch: &OrientedPatch) -> bool {
    let (x, y) = match (a.position, b.position) {
        (EndpointPosition::Finite { position: x }, EndpointPosition::Finite { position: y })
        | (
            EndpointPosition::AtInfinity { direction: x },
            EndpointPosition::AtInfinity { direction: y },
        ) => (x, y),
        _ => return false,
    };
    let width = 2.0 * patch.half_extent[0].min(patch.half_extent[1]);
    (Vector3::from(x) - Vector3::from(y)).norm() <= SAME_PLACE_PATCH_WIDTHS * width
}

/// Carries directions at a vertex from its image into the images of the other
/// observations of the point it reads, through the plane of the point's patch at
/// the vertex's place on it.
struct PlaneCarrier {
    /// The places `(s, t)` on the plane that the rays half a pixel before and
    /// after the vertex along its tangent meet.
    along: [[f64; 2]; 2],
    /// The same across the tangent, from the driver's left to the right.
    across: [[f64; 2]; 2],
    /// From the patch's plane to the place read, along the normal: `0` but on a
    /// measured surface, whose plane is taken at the height of the place.
    offset: Vector3<f64>,
}

impl PlaneCarrier {
    /// `None` where a ray beside the vertex does not meet the plane in front of
    /// the camera.
    fn new(
        edited: &EditedReconstruction,
        vertex: &EdgeVertex,
        view: &PointView<'_>,
        patch: &OrientedPatch,
        from: &EndpointCandidate,
    ) -> Option<Self> {
        let image_set = &edited.base.image_set;
        let i = vertex.image as usize;
        let posed = image_set.images.get(i)?;
        let cam_from_world = RigidTransform::new(
            RotQuaternion::from_nalgebra(posed.quaternion_wxyz),
            posed.translation_xyz,
        );
        let keypoint = view
            .keypoint_xy(from.observation)
            .map(|xy| xy.map(f64::from));
        let mut plane =
            patch.seen_at_keypoint(&image_set.image_intrinsics(i), &cam_from_world, keypoint);
        let [s, t] = from.patch_coords;
        let offset = from.position.finite().map_or(Vector3::zeros(), |place| {
            Point3::from(place) - patch.to_world(s, t)
        });
        plane.center += offset;

        let origin = posed.camera_center();
        let [x, y] = vertex.xy.map(f64::from);
        let [tx, ty] = vertex.tangent_xy.map(f64::from);
        let length = tx.hypot(ty);
        let place = |[dx, dy]: [f64; 2]| {
            let step = PIXEL_STEP / length;
            let ray = image_set.world_ray(i, [x + dx * step, y + dy * step])?;
            meet_plane(&plane, &origin, &ray).map(|(_, st)| st)
        };
        Some(Self {
            along: [place([-tx, -ty])?, place([tx, ty])?],
            across: [place([ty, -tx])?, place([-ty, tx])?],
            offset,
        })
    }

    /// `vertex` at the pixel of `sighting` in image `image`, with its tangent
    /// carried and its flags on the sides they were on. `None` where a direction
    /// does not carry.
    fn carry(
        &self,
        vertex: &EdgeVertex,
        image: u32,
        sighting: &TexelSighting,
        intrinsics: &CameraIntrinsics,
    ) -> Option<EdgeVertex> {
        let direction = |places: [[f64; 2]; 2]| -> Option<[f64; 2]> {
            let [from, to] = places.map(|[s, t]| {
                let (xyz, w) = sighting.square.corner_homogeneous(s, t);
                let local = sighting
                    .cam_from_world
                    .transform_point_homogeneous(xyz + self.offset, w);
                let (x, y) = intrinsics.ray_to_pixel([local.x, local.y, local.z])?;
                // On a panorama, the copy of it beside the vertex.
                Some(intrinsics.pixel_beside(sighting.pixel, [x, y]))
            });
            let ([x0, y0], [x1, y1]) = (from?, to?);
            let length = (x1 - x0).hypot(y1 - y0);
            (length.is_finite() && length > 0.0).then(|| [(x1 - x0) / length, (y1 - y0) / length])
        };
        let [tx, ty] = direction(self.along)?;
        let [rx, ry] = direction(self.across)?;
        // The carried right against the right of the carried tangent.
        let on_the_right = rx * -ty + ry * tx;
        if on_the_right.is_nan() || on_the_right == 0.0 {
            return None;
        }
        let exchanged = on_the_right < 0.0;
        let (surface_left, surface_right) = if exchanged {
            (vertex.surface_right, vertex.surface_left)
        } else {
            (vertex.surface_left, vertex.surface_right)
        };
        Some(EdgeVertex {
            image,
            xy: sighting.pixel.map(|c| c as f32),
            tangent_xy: [tx as f32, ty as f32],
            surface_left,
            surface_right,
        })
    }
}
