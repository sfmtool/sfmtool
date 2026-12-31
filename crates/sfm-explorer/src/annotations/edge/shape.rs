// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What the 3D view draws at an edge's vertex besides its mark: the tangent as
//! an arrow, and a small rectangle of surface on each flagged side, both on the
//! planes of the patches the vertex is read from.
//!
//! The tangent is a direction in the vertex's image. It is carried into the
//! scene by the camera's own rays: the rays through the pixels just before and
//! just after the vertex along the tangent are met with the plane, and the
//! arrow runs from the first place toward the second. The driver's right is
//! square to it in the plane, the right a person sees from that camera. See
//! `specs/gui/annotation-view.md` § "Edges in the 3D view".

use nalgebra::{Point3, Vector3};
use sfmtool_core::reconstruction::measurement_endpoint::{
    EdgeSide, EdgeVertexResolution, EndpointCandidate,
};
use sfmtool_core::reconstruction::EditedReconstruction;
use sfmtool_core::{RigidTransform, RotQuaternion, Se3Transform};

use crate::bench::geometry::MIN_PLANE_ANGLE_DEG;

/// The longest an arrow is, as a fraction of the distance from the vertex's
/// camera to the vertex, so that a very large patch does not give a very long
/// arrow. A twentieth is an angle of about 3 degrees as that camera sees it.
const MAX_LENGTH_PER_DISTANCE: f64 = 0.05;

/// How far a flagged side's surface reaches from the arrow, as a fraction of
/// the arrow's length.
const SIDE_WIDTH: f64 = 0.6;

/// How far before and after the vertex, in pixels, the two rays are that carry
/// the tangent onto a plane.
const PIXEL_STEP: f64 = 0.5;

/// The small surface drawn on a flagged side: the rectangle with one corner at
/// the vertex and these two sides.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SideSurface {
    /// The position read on that side.
    pub(crate) corner: Point3<f64>,
    /// Its side along the tangent.
    pub(crate) along: Vector3<f64>,
    /// Its side away from the edge, toward the flagged side.
    pub(crate) out: Vector3<f64>,
}

/// What is drawn at a vertex with a position, besides its mark.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct VertexShape {
    /// The arrow from the vertex's position to its tip; `None` where the plane
    /// is seen too near edge-on to carry the tangent onto.
    pub(crate) arrow: Option<[Point3<f64>; 2]>,
    /// The surface on each flagged side, the left first; `None` for a side not
    /// flagged, one with no finite position, and one whose plane is seen too
    /// near edge-on.
    pub(crate) sides: [Option<SideSurface>; 2],
}

impl VertexShape {
    /// The shape of a vertex at `pixel` of image `image` with the tangent
    /// `tangent`, which reads `reading` against `edited`, put through
    /// `transform` as the node's points are.
    pub(crate) fn of(
        edited: &EditedReconstruction,
        image: u32,
        pixel: [f64; 2],
        tangent: [f64; 2],
        reading: &EdgeVertexResolution,
        transform: &Se3Transform,
    ) -> Self {
        let on_plane = |candidate: &EndpointCandidate| {
            CarriedTangent::of(edited, image, pixel, tangent, candidate)
        };
        let to_world = |p: Point3<f64>| transform.apply_to_point(&p);
        let arrow = on_plane(reading.chosen())
            .map(|t| [to_world(t.position), to_world(t.position + t.along)]);
        let sides = EdgeSide::BOTH.map(|side| {
            let t = on_plane(reading.pick(side)?)?;
            let out = match side {
                EdgeSide::Left => -t.right,
                EdgeSide::Right => t.right,
            } * SIDE_WIDTH;
            let corner = to_world(t.position);
            Some(SideSurface {
                corner,
                along: to_world(t.position + t.along) - corner,
                out: to_world(t.position + out) - corner,
            })
        });
        Self { arrow, sides }
    }
}

/// A vertex's tangent on the plane of one patch it is read from, in the
/// reconstruction's own coordinates.
struct CarriedTangent {
    /// The position read on the patch.
    position: Point3<f64>,
    /// Along the tangent, as long as the arrow is.
    along: Vector3<f64>,
    /// Square to it in the plane, as long, toward the driver's right.
    right: Vector3<f64>,
}

impl CarriedTangent {
    /// `tangent` at `pixel` of image `image`, on the plane through the position
    /// of `candidate` that lies as its patch does. A measured surface is taken
    /// as its patch's plane, whatever its relief.
    ///
    /// `None` for a position at infinity, which has no plane, and where the
    /// camera sees the plane at under [`MIN_PLANE_ANGLE_DEG`]: there a small
    /// error in the patch's normal turns the arrow by a large angle.
    fn of(
        edited: &EditedReconstruction,
        image: u32,
        pixel: [f64; 2],
        tangent: [f64; 2],
        candidate: &EndpointCandidate,
    ) -> Option<Self> {
        let position = Point3::from(candidate.position.finite()?);
        let patch = edited.point(candidate.point)?.patch_frame()?;
        let normal = patch.normal().try_normalize(0.0)?;
        let image_set = &edited.base.image_set;
        let posed = image_set.images.get(image as usize)?;
        let cam_from_world = RigidTransform::new(
            RotQuaternion::from_nalgebra(posed.quaternion_wxyz),
            posed.translation_xyz,
        );
        let world_from_cam = cam_from_world.to_rotation_matrix().transpose();
        let from_eye = position - cam_from_world.inverse_translation_origin();
        let intrinsics = image_set.image_intrinsics(image as usize);
        // Where the ray through the pixel `step` from the vertex meets the
        // plane, from the camera's centre.
        let meet = |step: [f64; 2]| -> Option<Vector3<f64>> {
            let ray = intrinsics.pixel_to_ray(pixel[0] + step[0], pixel[1] + step[1])?;
            let ray = world_from_cam * Vector3::from(ray);
            let along = from_eye.dot(&normal) / ray.dot(&normal);
            (along.is_finite() && along > 0.0).then(|| ray * along)
        };
        let sine = from_eye.normalize().dot(&normal).abs();
        if sine.is_nan() || sine < MIN_PLANE_ANGLE_DEG.to_radians().sin() {
            return None;
        }
        let [tx, ty] = Vector3::new(tangent[0], tangent[1], 0.0)
            .try_normalize(0.0)
            .map(|t| [t.x * PIXEL_STEP, t.y * PIXEL_STEP])?;
        let along = (meet([tx, ty])? - meet([-tx, -ty])?).try_normalize(0.0)?;
        // A patch a position is read from faces the camera, so this is the
        // right of a driver on the side of the plane the camera sees.
        let right = along.cross(&normal);
        let [u, v] = patch.half_extent;
        let length = (u * v)
            .sqrt()
            .min(MAX_LENGTH_PER_DISTANCE * from_eye.norm());
        (length.is_finite() && length > 0.0).then(|| Self {
            position,
            along: along * length,
            right: right * length,
        })
    }
}

#[cfg(test)]
mod tests;
