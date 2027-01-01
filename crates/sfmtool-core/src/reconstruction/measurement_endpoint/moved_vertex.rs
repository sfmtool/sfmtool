// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An edge's vertex, or a distance's endpoint, moved to another image that sees
//! the same place, for a command that drops the image it is in
//! (`specs/core/reconstruction/measurement-endpoint.md` § "Moving an edge's
//! vertex to another image" and § "Moving a distance's endpoint to another
//! image").

use nalgebra::{Point3, Vector3};

use crate::camera::CameraIntrinsics;
use crate::geometry::RigidTransform;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::viewing_angle;
use crate::reconstruction::{EditedReconstruction, PointView};
use crate::{EdgeVertex, RotQuaternion};

use super::edge_vertex::{resolve_edge_vertex, resolve_vertex_among};
use super::{
    grid_resolution, meet_plane, observations_by_image, resolve_among, texel_sighting, view_at,
    EdgeSide, EdgeVertexRefusal, EndpointCandidate, EndpointPosition, EndpointResolution,
    EndpointView, ExtrapolatedFrom, MeasurementEndpointOptions, TexelSighting,
};

/// How far apart the places a vertex or an endpoint reads before and after a
/// move may be and still be one place, in widths of the patch it is read from
/// before: a quarter of a texel at the patch resolution 24. It is how closely
/// another point the position is then read from has to agree. Read from the same
/// point, the places differ only by the pixel's rounding to `float32`, which a
/// square seen nearly edge-on magnifies.
const SAME_PLACE_PATCH_WIDTHS: f64 = 0.01;

/// How far to each side of the vertex, in pixels of the image it is in, the two
/// rays are that carry a direction onto the patch's plane.
const PIXEL_STEP: f64 = 0.5;

/// How far to each side of a pixel's ray, as a fraction of the ray's length, the
/// two rays are that give a direction in space its direction at the pixel: about
/// a tenth of a pixel at a focal length of 1000 pixels.
const RAY_STEP: f64 = 1e-4;

/// The least sine of the angle between a pixel's ray and a direction in space at
/// which the direction has one in the image there, about half a degree. Nearer
/// the ray, a small error of the direction in space turns the one in the image
/// by a large angle.
const LEAST_SINE_TO_RAY: f64 = 0.01;

/// Move each vertex whose image is not kept to a kept image that sees the same
/// place: entry `i` is `vertices[i]` itself where `kept[vertices[i].image]` is
/// `true`, the moved vertex where another image was found, and `None` where
/// there is none. An image past the end of `kept` is not kept. The images are
/// named by their indexes in `edited` throughout.
///
/// A vertex is moved from where it reads under its side flags
/// ([`resolve_edge_vertex`]). The images it can go
/// to are those of the other observations of the point it reads, at the pixel
/// where each one's square holds the same texel, as
/// [`endpoint_views`](super::endpoint_views) offers them. Of those it takes the
/// one with the smallest viewing angle, a tie going to the lower image index,
/// among the images that are kept and where the moved vertex, read under its
/// flags, is at the same place, whichever point it is read from there. With both
/// flags a view where both sides have a position is taken before any where one
/// has none, whatever the angles, and the vertex keeps both flags in each case.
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
    move_each(
        edited,
        vertices,
        |v| v.image,
        kept,
        |vertex, search| moved_vertex(vertex, search, options),
    )
}

/// Move each endpoint of a distance, an image and a pixel, whose image is not
/// kept to a kept image that reads the same place: entry `i` is `endpoints[i]`
/// itself where `kept[endpoints[i].0]` is `true`, the moved endpoint where
/// another image was found, its pixel one the file's `float32` holds, and `None`
/// where there is none. An image past the end of `kept` is not kept. The images
/// are named by their indexes in `edited` throughout.
///
/// It is [`move_edge_vertices`]' search, with an endpoint read as
/// [`resolve_measurement_endpoint`](super::resolve_measurement_endpoint) reads
/// it. A view where no square is extended to the pixel is taken before any where
/// one is, whatever the angles, for an endpoint that a square holds: a reader
/// that extends none
/// ([`MeasurementEndpointOptions::max_past_border_patch_widths`] `0`) could read
/// it before, and can after.
///
/// ```
/// use std::sync::Arc;
/// use sfmtool_core::reconstruction::measurement_endpoint::{
///     move_measurement_endpoints, MeasurementEndpointOptions,
/// };
/// use sfmtool_core::reconstruction::EditedReconstruction;
/// use sfmtool_core::SfmrReconstruction;
///
/// // The demo reconstruction stores no patch frames, so no endpoint has a position.
/// let edited = EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(10)));
/// let mut kept = vec![true; edited.image_count()];
/// kept[1] = false;
/// let (staying, leaving) = ((0, [960.0, 540.0]), (1, [960.0, 540.0]));
/// let options = MeasurementEndpointOptions::default();
/// let moved = move_measurement_endpoints(&edited, &[staying, leaving], &kept, &options);
/// assert_eq!(moved, [Some(staying), None]);
/// ```
pub fn move_measurement_endpoints(
    edited: &EditedReconstruction,
    endpoints: &[(u32, [f64; 2])],
    kept: &[bool],
    options: &MeasurementEndpointOptions,
) -> Vec<Option<(u32, [f64; 2])>> {
    move_each(
        edited,
        endpoints,
        |e| e.0,
        kept,
        |endpoint, search| moved_endpoint(endpoint, search, options),
    )
}

/// A photograph an edge's vertex can move to without moving on the surface, and
/// the vertex as it would be there. What [`edge_vertex_views`] offers.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeVertexView {
    /// The observation that shows the place, and the point the vertex would read
    /// there under its flags ([`EndpointView::resolves_to`]).
    pub view: EndpointView,
    /// The vertex in [`Self::view`]'s image: at its pixel, with the edge's
    /// direction as that image shows it, and with its two flags exchanged where
    /// the image shows the surface mirrored, as [`move_edge_vertices`] moves one.
    /// `None` where the edge has no direction there; the vertex then cannot move
    /// to this view, and [`EndpointView::resolves_to`] is `None`.
    pub moved: Option<EdgeVertex>,
}

/// The photographs that show the place `vertex` is at on the surface, for a person
/// to choose one: [`endpoint_views`](super::endpoint_views) for an edge's vertex.
///
/// The candidates are those of the vertex's flagged sides
/// ([`resolve_edge_vertex`]). The views of the chosen
/// one's point come first, then those of the other candidates on its side, then
/// those on the other side where both are flagged. A view is dropped as
/// [`endpoint_views`](super::endpoint_views) drops it. Unlike
/// [`move_edge_vertices`], nothing is passed over for reading another place there:
/// the caller shows that and leaves the choice to the person.
///
/// A call costs what [`endpoint_views`](super::endpoint_views) costs.
///
/// # Errors
///
/// The refusal of [`resolve_edge_vertex`]: a vertex
/// with no position is at no place another photograph could show.
///
/// ```
/// use std::sync::Arc;
/// use sfmtool_core::reconstruction::measurement_endpoint::{
///     edge_vertex_views, EdgeVertexRefusal, MeasurementEndpointOptions,
/// };
/// use sfmtool_core::reconstruction::EditedReconstruction;
/// use sfmtool_core::{EdgeVertex, SfmrReconstruction};
///
/// // The demo reconstruction stores no patch frames, so no vertex has a position.
/// let edited = EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(10)));
/// let vertex = EdgeVertex {
///     image: 0,
///     xy: [960.0, 540.0],
///     tangent_xy: [1.0, 0.0],
///     surface_left: true,
///     surface_right: false,
/// };
/// let refused = edge_vertex_views(&edited, &vertex, &MeasurementEndpointOptions::default());
/// assert!(matches!(refused, Err(EdgeVertexRefusal::Pixel(_))));
/// ```
pub fn edge_vertex_views(
    edited: &EditedReconstruction,
    vertex: &EdgeVertex,
    options: &MeasurementEndpointOptions,
) -> Result<Vec<EdgeVertexView>, EdgeVertexRefusal> {
    use rayon::prelude::*;

    let by_image = observations_by_image(edited, None);
    let in_image = |image: u32| by_image.get(image as usize).map_or(&[][..], Vec::as_slice);
    let resolution = resolve_vertex_among(edited, vertex, options, in_image(vertex.image))?;
    let first = resolution.chosen_side();
    let sides = std::iter::once(first).chain(EdgeSide::BOTH.into_iter().filter(|&s| s != first));
    let candidates = sides
        .filter_map(|side| resolution.side(side)?.as_ref().ok())
        .flat_map(|read: &EndpointResolution| {
            let others = (0..read.candidates.len()).filter(|&i| i != read.chosen);
            std::iter::once(read.chosen)
                .chain(others)
                .map(|i| &read.candidates[i])
        });
    let grid = grid_resolution(edited);
    let mut views: Vec<EdgeVertexView> = Vec::new();
    for candidate in candidates {
        let Some(view) = edited.point(candidate.point) else {
            continue;
        };
        let Some(patch) = view.patch_frame() else {
            continue;
        };
        let carrier = PlaneCarrier::new(edited, vertex, &view, &patch, candidate);
        for (k, obs) in view.observations().iter().enumerate() {
            let image = obs.image_index;
            if k == candidate.observation {
                continue;
            }
            let Some((offer, sighting)) = view_at(edited, &view, &patch, k, image, candidate, grid)
            else {
                continue;
            };
            let intrinsics = edited.base.image_set.image_intrinsics(image as usize);
            let moved = carrier
                .as_ref()
                .and_then(|carrier| carrier.carry(vertex, image, &sighting, &intrinsics));
            views.push(EdgeVertexView { view: offer, moved });
        }
    }
    views.par_iter_mut().for_each(|offer| {
        let read = offer.moved.and_then(|moved| {
            resolve_vertex_among(edited, &moved, options, in_image(moved.image)).ok()
        });
        offer.view.resolves_to = read.map(|read| read.chosen().point);
    });
    Ok(views)
}

/// The direction an edge has at `vertex`, as image `image` shows that direction
/// at the vertex's own pixel coordinates, a unit vector: the tangent for a
/// vertex that is put in another image without another pixel being chosen for it.
///
/// The edge's direction in space is that of the vertex's tangent on the surface
/// it reads ([`resolve_edge_vertex`]), carried
/// through the plane of the patch as [`move_edge_vertices`] carries it. A line
/// along that direction runs the same way in `image` at a given pixel however
/// far from the camera it is, so what the pixel shows there does not matter. At
/// the pixel where `image` shows the vertex's place the result is the tangent
/// [`move_edge_vertices`] gives the vertex in `image`.
///
/// `None` where the vertex has no position, where `image` is not in the
/// reconstruction, has no pose or has no ray at the pixel, and where the edge
/// runs toward or away from the camera there, to within about half a degree.
///
/// ```
/// use std::sync::Arc;
/// use sfmtool_core::reconstruction::measurement_endpoint::{
///     edge_direction_in_image, MeasurementEndpointOptions,
/// };
/// use sfmtool_core::reconstruction::EditedReconstruction;
/// use sfmtool_core::{EdgeVertex, SfmrReconstruction};
///
/// // The demo reconstruction stores no patch frames, so no vertex has a position.
/// let edited = EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(10)));
/// let vertex = EdgeVertex {
///     image: 0,
///     xy: [960.0, 540.0],
///     tangent_xy: [1.0, 0.0],
///     surface_left: true,
///     surface_right: false,
/// };
/// let options = MeasurementEndpointOptions::default();
/// assert_eq!(edge_direction_in_image(&edited, &vertex, 1, &options), None);
/// ```
pub fn edge_direction_in_image(
    edited: &EditedReconstruction,
    vertex: &EdgeVertex,
    image: u32,
    options: &MeasurementEndpointOptions,
) -> Option<[f64; 2]> {
    let image_set = &edited.base.image_set;
    let i = image as usize;
    let posed = image_set.images.get(i).filter(|posed| posed.is_posed())?;
    let resolution = resolve_edge_vertex(edited, vertex, options).ok()?;
    let from = resolution.chosen();
    let view = edited.point(from.point)?;
    let patch = view.patch_frame()?;
    let along = PlaneCarrier::new(edited, vertex, &view, &patch, from)?.along_in_space;

    let pixel = vertex.xy.map(f64::from);
    let ray = image_set.world_ray(i, pixel)?;
    let across = along - ray * along.dot(&ray);
    if across.norm() < LEAST_SINE_TO_RAY * along.norm() {
        return None;
    }
    let step = across.try_normalize(0.0)? * RAY_STEP;
    let intrinsics = image_set.image_intrinsics(i);
    let [from, to] = [ray - step, ray + step].map(|ray| {
        let local = posed.quaternion_wxyz * ray;
        let (x, y) = intrinsics.ray_to_pixel([local.x, local.y, local.z])?;
        // On a panorama, the copy of it beside the vertex.
        Some(intrinsics.pixel_beside(pixel, [x, y]))
    });
    unit_direction(from?, to?)
}

/// The unit direction from pixel `from` to pixel `to`, or `None` where the two
/// are one pixel or not finite.
fn unit_direction([x0, y0]: [f64; 2], [x1, y1]: [f64; 2]) -> Option<[f64; 2]> {
    let length = (x1 - x0).hypot(y1 - y0);
    (length.is_finite() && length > 0.0).then(|| [(x1 - x0) / length, (y1 - y0) / length])
}

/// What the search for one vertex or endpoint reads.
struct Search<'a> {
    edited: &'a EditedReconstruction,
    /// By image index; an image past the end is not kept.
    kept: &'a [bool],
    /// [`observations_by_image`].
    by_image: Vec<Vec<(u32, usize)>>,
}

impl Search<'_> {
    /// The observations in `image`.
    fn observed(&self, image: u32) -> &[(u32, usize)] {
        self.by_image
            .get(image as usize)
            .map_or(&[][..], Vec::as_slice)
    }
}

/// Whether `kept` holds `true` for `image`.
fn is_kept(kept: &[bool], image: u32) -> bool {
    kept.get(image as usize) == Some(&true)
}

/// Each of `items` as it is where its image is kept, and otherwise as `moved`
/// gives it.
fn move_each<T: Copy + Send + Sync>(
    edited: &EditedReconstruction,
    items: &[T],
    image: impl Fn(&T) -> u32 + Sync,
    kept: &[bool],
    moved: impl Fn(&T, &Search<'_>) -> Option<T> + Sync,
) -> Vec<Option<T>> {
    use rayon::prelude::*;

    let stays = |item: &T| is_kept(kept, image(item));
    if items.iter().all(stays) || !edited.has_patch_frames() {
        return items.iter().map(|i| stays(i).then_some(*i)).collect();
    }
    let search = Search {
        edited,
        kept,
        by_image: observations_by_image(edited, None),
    };
    items
        .par_iter()
        .map(|item| {
            if stays(item) {
                Some(*item)
            } else {
                moved(item, &search)
            }
        })
        .collect()
}

/// A vertex or an endpoint put in one view.
struct Tried<T> {
    moved: T,
    /// Where it reads there.
    after: EndpointCandidate,
    /// Whether it is taken before every one of which this is `false`.
    preferred: bool,
}

/// The best of the views of the place `from` reads, a texel of `patch`, the
/// patch of the point `view`: the other observations of the point in kept
/// images, the smallest viewing angle first and then the lowest image index.
/// `put` puts the vertex or endpoint in one, or gives `None` where it reads no
/// position there. One that reads another place is passed over.
fn best_view<T>(
    search: &Search<'_>,
    from: &EndpointCandidate,
    view: &PointView<'_>,
    patch: &OrientedPatch,
    put: impl Fn(u32, &TexelSighting) -> Option<Tried<T>>,
) -> Option<T> {
    let texel = from.extrapolated_from.and_then(ExtrapolatedFrom::texel);
    let mut views: Vec<(f64, u32, TexelSighting)> = view
        .observations()
        .iter()
        .enumerate()
        .filter(|(k, obs)| *k != from.observation && is_kept(search.kept, obs.image_index))
        .filter_map(|(k, obs)| {
            let image = obs.image_index;
            let coords = from.patch_coords;
            let sighting = texel_sighting(search.edited, view, patch, k, image, coords, texel)?;
            let angle = viewing_angle(&sighting.square, &sighting.cam_from_world)
                .map_or(f64::INFINITY, |a| a.angle_deg);
            Some((angle, image, sighting))
        })
        .collect();
    // Stable, so two observations of the point in one image stay in track order.
    views.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut otherwise = None;
    for (_, image, sighting) in &views {
        let Some(tried) = put(*image, sighting) else {
            continue;
        };
        if !same_place(from, &tried.after, patch) {
            continue;
        }
        if tried.preferred {
            return Some(tried.moved);
        }
        otherwise.get_or_insert(tried.moved);
    }
    otherwise
}

/// `endpoint` in the best kept image, or `None` where there is none.
fn moved_endpoint(
    &(image, pixel): &(u32, [f64; 2]),
    search: &Search<'_>,
    options: &MeasurementEndpointOptions,
) -> Option<(u32, [f64; 2])> {
    let edited = search.edited;
    let read = |image: u32, pixel: [f64; 2]| {
        resolve_among(edited, image, pixel, options, search.observed(image)).ok()
    };
    let before = read(image, pixel)?;
    let from = before.chosen();
    let view = edited.point(from.point)?;
    let patch = view.patch_frame()?;
    best_view(search, from, &view, &patch, |image, sighting| {
        // The pixel the file will hold.
        let pixel = sighting.pixel.map(|c| f64::from(c as f32));
        let after = read(image, pixel)?.chosen().clone();
        Some(Tried {
            moved: (image, pixel),
            preferred: from.is_extrapolated() || !after.is_extrapolated(),
            after,
        })
    })
}

/// `vertex` in the best kept image, or `None` where there is none.
fn moved_vertex(
    vertex: &EdgeVertex,
    search: &Search<'_>,
    options: &MeasurementEndpointOptions,
) -> Option<EdgeVertex> {
    let edited = search.edited;
    let read =
        |v: &EdgeVertex| resolve_vertex_among(edited, v, options, search.observed(v.image)).ok();
    let before = read(vertex)?;
    let from = before.chosen();
    let view = edited.point(from.point)?;
    let patch = view.patch_frame()?;
    let carrier = PlaneCarrier::new(edited, vertex, &view, &patch, from)?;
    best_view(search, from, &view, &patch, |image, sighting| {
        let intrinsics = edited.base.image_set.image_intrinsics(image as usize);
        let moved = carrier.carry(vertex, image, sighting, &intrinsics)?;
        let after = read(&moved)?;
        Some(Tried {
            moved,
            // Every flagged side has a position, as the one side of one flag has.
            preferred: EdgeSide::BOTH
                .iter()
                .all(|&s| after.side(s).is_none_or(Result::is_ok)),
            after: after.chosen().clone(),
        })
    })
}

/// Whether two readings are of one place: within [`SAME_PLACE_PATCH_WIDTHS`] of
/// each other in widths of `patch`, the one `a` is read from, whichever point `b`
/// is read from. Two directions at infinity are compared as the unit vectors they
/// are, whose patch has its width on the unit sphere; a direction and a position
/// are two places.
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
    /// From the first of [`Self::along`]'s places to the second, in the world, or
    /// between the two directions they are of a patch at infinity.
    along_in_space: Vector3<f64>,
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
        let along = [place([-tx, -ty])?, place([tx, ty])?];
        let [back, ahead] = along.map(|[s, t]| plane.corner_homogeneous(s, t).0);
        Some(Self {
            along,
            across: [place([ty, -tx])?, place([-ty, tx])?],
            offset,
            along_in_space: ahead - back,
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
            unit_direction(from?, to?)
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
