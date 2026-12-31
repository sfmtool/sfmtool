// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The 3D position of an edge's vertex: the endpoint rule run on the
//! observations of one side of the edge at a time, the sides the vertex's
//! flags name (`specs/core/reconstruction/measurement-endpoint.md` § "An
//! edge's vertex").

use crate::camera::CameraIntrinsics;
use crate::geometry::RigidTransform;
use crate::reconstruction::{EditedReconstruction, PointView};
use crate::{EdgeVertex, RotQuaternion};

use nalgebra::Vector3;

use super::{
    observations_by_image, resolve_among, EndpointCandidate, EndpointPosition, EndpointRefusal,
    EndpointResolution, MeasurementEndpointOptions,
};

/// One side of an edge at a vertex, a driver's when driving along the vertex's
/// tangent on its image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeSide {
    /// The side `(ty, -tx)` of the tangent `(tx, ty)`.
    Left,
    /// The side `(-ty, tx)`.
    Right,
}

impl EdgeSide {
    /// Both sides, the left first.
    pub const BOTH: [EdgeSide; 2] = [EdgeSide::Left, EdgeSide::Right];

    /// `left` or `right`.
    pub fn name(self) -> &'static str {
        match self {
            EdgeSide::Left => "left",
            EdgeSide::Right => "right",
        }
    }

    /// Whether `vertex` flags a surface on this side.
    pub fn is_flagged(self, vertex: &EdgeVertex) -> bool {
        match self {
            EdgeSide::Left => vertex.surface_left,
            EdgeSide::Right => vertex.surface_right,
        }
    }

    fn index(self) -> usize {
        match self {
            EdgeSide::Left => 0,
            EdgeSide::Right => 1,
        }
    }
}

impl std::fmt::Display for EdgeSide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Where an edge's vertex resolved to: each flagged side's own resolution, and
/// the one of them whose pick is the vertex's position.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeVertexResolution {
    /// Each side's answer, the left first; `None` for one not flagged.
    sides: [Option<Result<EndpointResolution, EndpointRefusal>>; 2],
    chosen_side: EdgeSide,
    /// The chosen side's pick, a copy of the one in its resolution.
    chosen: EndpointCandidate,
}

impl EdgeVertexResolution {
    /// What the endpoint rule answers from the observations on `side` alone:
    /// its resolution, or the refusal where that side has no position; `None`
    /// where the vertex does not flag the side. At least one side is resolved.
    pub fn side(&self, side: EdgeSide) -> Option<&Result<EndpointResolution, EndpointRefusal>> {
        self.sides[side.index()].as_ref()
    }

    /// The pick on `side`, where it is flagged and has one.
    pub fn pick(&self, side: EdgeSide) -> Option<&EndpointCandidate> {
        self.side(side)?.as_ref().ok().map(|r| r.chosen())
    }

    /// The side whose pick is the vertex's position: the only one with a
    /// position, or the one the endpoint rule picks of the two.
    pub fn chosen_side(&self) -> EdgeSide {
        self.chosen_side
    }

    /// The candidate the vertex's position is read from.
    pub fn chosen(&self) -> &EndpointCandidate {
        &self.chosen
    }

    /// The vertex's position.
    pub fn position(&self) -> EndpointPosition {
        self.chosen.position
    }

    /// How far apart the two sides' positions are, in scene units, where both
    /// sides are flagged and have a finite one; `None` otherwise. Two surfaces
    /// that meet at the edge are near `0` apart, up to what each patch is off
    /// by there, and a surface behind the edge is as far as it lies behind it.
    pub fn distance_between_sides(&self) -> Option<f64> {
        let [a, b] = EdgeSide::BOTH.map(|side| self.pick(side)?.position.finite());
        Some((Vector3::from(a?) - Vector3::from(b?)).norm())
    }
}

/// What the endpoint rule answers for a vertex's pixel with no side flags.
#[derive(Debug, Clone, PartialEq)]
pub struct UnrestrictedResolution {
    /// The rule's resolution, with every candidate.
    pub resolution: EndpointResolution,
    /// The side its pick is on, `None` for one on the line along the tangent.
    pub side: Option<EdgeSide>,
}

/// Why no flagged side of an edge's vertex has a position.
#[derive(Debug, Clone, PartialEq)]
pub struct NoPatchOnFlaggedSides {
    /// Each side's refusal, the left first; `None` for one not flagged. Each
    /// is [`EndpointRefusal::NoSquareInReach`] or
    /// [`EndpointRefusal::AllExcluded`].
    sides: [Option<EndpointRefusal>; 2],
    /// What the endpoint rule answers for the pixel with no side flags.
    pub unrestricted: Result<UnrestrictedResolution, EndpointRefusal>,
}

impl NoPatchOnFlaggedSides {
    /// The refusal of `side`, `None` where the vertex does not flag it.
    pub fn side(&self, side: EdgeSide) -> Option<&EndpointRefusal> {
        self.sides[side.index()].as_ref()
    }
}

/// Why an edge's vertex has no position. Its `Display` is a sentence, with no
/// full stop, that a person can act on.
#[derive(Debug, Clone, PartialEq)]
pub enum EdgeVertexRefusal {
    /// The tangent is zero or not finite, so it names no sides. No stored edge
    /// has such a tangent.
    TangentNotADirection {
        /// The tangent given.
        tangent: [f32; 2],
    },
    /// Neither side is flagged. No stored edge has such a vertex.
    NoSideFlagged,
    /// The endpoint rule refuses the pixel whichever side is looked at: the
    /// image, its pose, the pixel, a reconstruction without patches, an image
    /// with no observation, or the settings.
    Pixel(EndpointRefusal),
    /// No patch on a flagged side reaches the pixel.
    NoPatchOnFlaggedSides(Box<NoPatchOnFlaggedSides>),
}

impl std::fmt::Display for EdgeVertexRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let refused = match self {
            EdgeVertexRefusal::TangentNotADirection { tangent: [x, y] } => {
                return write!(
                    f,
                    "the tangent ({x}, {y}) is not a direction, so the vertex has no left and \
                     right; give it one"
                )
            }
            EdgeVertexRefusal::NoSideFlagged => {
                return write!(
                    f,
                    "the vertex says of neither side that there is a surface; flag at least one"
                )
            }
            EdgeVertexRefusal::Pixel(refusal) => return refusal.fmt(f),
            EdgeVertexRefusal::NoPatchOnFlaggedSides(refused) => refused,
        };
        let mut separator = "";
        for side in EdgeSide::BOTH {
            match refused.side(side) {
                None => continue,
                Some(EndpointRefusal::AllExcluded { .. }) => write!(
                    f,
                    "{separator}every patch on the {side} of the edge at the pixel is seen from \
                     behind"
                )?,
                Some(refusal) => {
                    write!(
                        f,
                        "{separator}no patch on the {side} of the edge reaches the pixel"
                    )?;
                    if let EndpointRefusal::NoSquareInReach {
                        nearest: Some(nearest),
                        ..
                    } = refusal
                    {
                        write!(
                            f,
                            " (the nearest there ends {:.3} patch widths from it)",
                            nearest.past_border_patch_widths
                        )?;
                    }
                }
            }
            separator = ", and ";
        }
        if let Ok(unrestricted) = &refused.unrestricted {
            write!(f, "; without the side flags a patch on ")?;
            match unrestricted.side {
                Some(side) => write!(f, "the {side}")?,
                None => write!(f, "the line along the tangent")?,
            }
            let chosen = unrestricted.resolution.chosen();
            if chosen.is_extrapolated() {
                write!(
                    f,
                    " would answer, {:.3} patch widths past its edge",
                    chosen.past_border_patch_widths
                )?;
            } else {
                write!(f, " would answer, which holds the pixel")?;
            }
        }
        write!(
            f,
            "; check the vertex's tangent and sides, or use Create Track Here on the flagged side"
        )
    }
}

impl std::error::Error for EdgeVertexRefusal {}

/// Resolve one vertex of an edge to a 3D position: the endpoint rule
/// ([`resolve_measurement_endpoint`](super::resolve_measurement_endpoint)) run
/// on the observations of a flagged side of the edge alone.
///
/// An observation is on a side by its keypoint, the centre of its square in
/// the image, against the line through the vertex along its tangent; one
/// exactly on the line is on neither side. Where the square is centred on the
/// point itself, for lack of a keypoint or of an anchor on its ray, the pixel
/// the point projects to stands for the keypoint.
///
/// **One side flagged:** the position is the rule's pick among that side's
/// observations, held or extrapolated. A patch on the other side is not taken,
/// also where it holds the pixel.
///
/// **Both flagged:** each side is resolved by itself
/// ([`EdgeVertexResolution::side`]). The position is the pick that the rule
/// prefers of the two: one whose square holds the pixel before one
/// extrapolated, then as the rule picks among squares. Where only one side has
/// a pick it is that one. How far apart the two are is
/// [`EdgeVertexResolution::distance_between_sides`].
///
/// A side flag does not say whether the surface there meets the edge or lies
/// behind it, and nothing here tries to tell.
///
/// The vertex is read as the file stores it, its pixel a `float32`.
///
/// # Errors
///
/// An [`EdgeVertexRefusal`]. Where no flagged side has a position, it carries
/// what the rule answers with no flags.
///
/// ```
/// use std::sync::Arc;
/// use sfmtool_core::reconstruction::measurement_endpoint::{
///     resolve_edge_vertex, EdgeVertexRefusal, EndpointRefusal, MeasurementEndpointOptions,
/// };
/// use sfmtool_core::reconstruction::EditedReconstruction;
/// use sfmtool_core::{EdgeVertex, SfmrReconstruction};
///
/// // The demo reconstruction stores no patch frames, so no square holds a pixel.
/// let edited = EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(10)));
/// let vertex = EdgeVertex {
///     image: 0,
///     xy: [960.0, 540.0],
///     tangent_xy: [1.0, 0.0],
///     surface_left: true,
///     surface_right: false,
/// };
/// assert_eq!(
///     resolve_edge_vertex(&edited, &vertex, &MeasurementEndpointOptions::default()),
///     Err(EdgeVertexRefusal::Pixel(EndpointRefusal::NoPatchFrames))
/// );
/// ```
pub fn resolve_edge_vertex(
    edited: &EditedReconstruction,
    vertex: &EdgeVertex,
    options: &MeasurementEndpointOptions,
) -> Result<EdgeVertexResolution, EdgeVertexRefusal> {
    let observations = observations_by_image(edited, Some(vertex.image));
    let in_image = observations
        .get(vertex.image as usize)
        .map_or(&[][..], Vec::as_slice);
    resolve_vertex_among(edited, vertex, options, in_image)
}

/// Resolve many vertices at once: entry `i` is [`resolve_edge_vertex`]'s answer
/// for `vertices[i]`. The observations are gathered in one pass over the
/// reconstruction and the vertices are resolved in parallel, as
/// [`resolve_measurement_endpoints`](super::resolve_measurement_endpoints)
/// resolves endpoints.
pub fn resolve_edge_vertices(
    edited: &EditedReconstruction,
    vertices: &[EdgeVertex],
    options: &MeasurementEndpointOptions,
) -> Vec<Result<EdgeVertexResolution, EdgeVertexRefusal>> {
    use rayon::prelude::*;

    if vertices.is_empty() {
        return Vec::new();
    }
    let by_image = observations_by_image(edited, None);
    vertices
        .par_iter()
        .map(|vertex| {
            let in_image = by_image
                .get(vertex.image as usize)
                .map_or(&[][..], Vec::as_slice);
            resolve_vertex_among(edited, vertex, options, in_image)
        })
        .collect()
}

/// Resolve every vertex of every edge the reconstruction stores
/// ([`AnnotationsData::edge`](crate::AnnotationsData::edge)): one list per
/// edge, in stored order, with [`resolve_edge_vertex`]'s answer for each of its
/// vertices. Empty where it stores none.
pub fn resolve_edge_annotations(
    edited: &EditedReconstruction,
    options: &MeasurementEndpointOptions,
) -> Vec<Vec<Result<EdgeVertexResolution, EdgeVertexRefusal>>> {
    let Some(edges) = edited.annotations().edge.as_ref() else {
        return Vec::new();
    };
    let rows = edges.rows();
    let vertices: Vec<EdgeVertex> = rows.iter().flat_map(|r| r.vertices.clone()).collect();
    let mut resolved = resolve_edge_vertices(edited, &vertices, options).into_iter();
    rows.iter()
        .map(|row| resolved.by_ref().take(row.vertices.len()).collect())
        .collect()
}

/// [`resolve_edge_vertex`] with the observations in the vertex's image given,
/// as [`resolve_among`] takes them.
pub(super) fn resolve_vertex_among(
    edited: &EditedReconstruction,
    vertex: &EdgeVertex,
    options: &MeasurementEndpointOptions,
    observed: &[(u32, usize)],
) -> Result<EdgeVertexResolution, EdgeVertexRefusal> {
    let tangent = vertex.tangent_xy;
    if !tangent.iter().all(|c| c.is_finite()) || tangent == [0.0, 0.0] {
        return Err(EdgeVertexRefusal::TangentNotADirection { tangent });
    }
    if !EdgeSide::BOTH.iter().any(|side| side.is_flagged(vertex)) {
        return Err(EdgeVertexRefusal::NoSideFlagged);
    }
    let (image, pixel) = (vertex.image, vertex.xy.map(f64::from));
    let on_side = observations_by_side(edited, vertex, observed);
    let sides = EdgeSide::BOTH.map(|side| {
        side.is_flagged(vertex).then(|| {
            resolve_among(edited, image, pixel, options, &on_side[side.index()]).map_err(
                |refusal| match refusal {
                    // Of this side alone; where the whole image has none the
                    // unrestricted answer below says so.
                    EndpointRefusal::NoObservations { .. } => EndpointRefusal::NoSquareInReach {
                        image,
                        pixel,
                        nearest: None,
                    },
                    refusal => refusal,
                },
            )
        })
    });
    let picks = EdgeSide::BOTH.map(|side| {
        let resolution = sides[side.index()].as_ref()?.as_ref().ok()?;
        Some(resolution.chosen().clone())
    });
    let (chosen_side, chosen) = match picks {
        [Some(left), None] => (EdgeSide::Left, left),
        [None, Some(right)] => (EdgeSide::Right, right),
        [Some(left), Some(right)] => {
            // The rule on the two picks alone, so its own order decides.
            let of = |c: &EndpointCandidate| (c.point, c.observation);
            let mut two = [of(&left), of(&right)];
            two.sort_unstable();
            let first = resolve_among(edited, image, pixel, options, &two);
            if first.is_ok_and(|r| of(r.chosen()) == of(&right)) {
                (EdgeSide::Right, right)
            } else {
                (EdgeSide::Left, left)
            }
        }
        [None, None] => {
            let unrestricted = match resolve_among(edited, image, pixel, options, observed) {
                Ok(resolution) => {
                    let chosen = resolution.chosen();
                    let at = (chosen.point, chosen.observation);
                    let side = EdgeSide::BOTH
                        .into_iter()
                        .find(|side| on_side[side.index()].contains(&at));
                    Ok(UnrestrictedResolution { resolution, side })
                }
                Err(
                    refusal @ (EndpointRefusal::NoSquareInReach { .. }
                    | EndpointRefusal::AllExcluded { .. }),
                ) => Err(refusal),
                Err(refusal) => return Err(EdgeVertexRefusal::Pixel(refusal)),
            };
            return Err(EdgeVertexRefusal::NoPatchOnFlaggedSides(Box::new(
                NoPatchOnFlaggedSides {
                    sides: sides.map(|side| side.and_then(Result::err)),
                    unrestricted,
                },
            )));
        }
    };
    Ok(EdgeVertexResolution {
        sides,
        chosen_side,
        chosen,
    })
}

/// The observations of `observed` on each side of the edge at `vertex`, the
/// left first, each in the order given. Empty where the vertex's image is
/// missing or has no pose, which the rule refuses whatever it is given.
fn observations_by_side(
    edited: &EditedReconstruction,
    vertex: &EdgeVertex,
    observed: &[(u32, usize)],
) -> [Vec<(u32, usize)>; 2] {
    let mut by_side = [Vec::new(), Vec::new()];
    let image_set = &edited.base.image_set;
    let i = vertex.image as usize;
    let Some(posed) = image_set.images.get(i).filter(|image| {
        image.is_posed() && image_set.cameras.get(image.camera_index as usize).is_some()
    }) else {
        return by_side;
    };
    let cam_from_world = RigidTransform::new(
        RotQuaternion::from_nalgebra(posed.quaternion_wxyz),
        posed.translation_xyz,
    );
    let intrinsics = image_set.image_intrinsics(i);
    let at = vertex.xy.map(f64::from);
    let [tx, ty] = vertex.tangent_xy.map(f64::from);
    for &(point, k) in observed {
        let Some(centre) = edited
            .point(point)
            .and_then(|view| square_centre_pixel(&view, k, &intrinsics, &cam_from_world))
        else {
            continue;
        };
        // On a panorama, the copy of it nearest the vertex.
        let [x, y] = intrinsics.pixel_beside(at, centre);
        let across = tx * (y - at[1]) - ty * (x - at[0]);
        if across > 0.0 {
            by_side[EdgeSide::Right.index()].push((point, k));
        } else if across < 0.0 {
            by_side[EdgeSide::Left.index()].push((point, k));
        }
    }
    by_side
}

/// The pixel the centre of observation `k`'s square is seen at: its keypoint,
/// or, where [`seen_at_keypoint`](crate::patch::cloud::OrientedPatch::seen_at_keypoint)
/// leaves the square centred on the point, the point's projection. `None` for
/// a point with no patch, or one that does not project.
fn square_centre_pixel(
    view: &PointView<'_>,
    k: usize,
    intrinsics: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
) -> Option<[f64; 2]> {
    let patch = view.patch_frame()?;
    let keypoint = view.keypoint_xy(k).map(|xy| xy.map(f64::from));
    if let Some(keypoint) = keypoint {
        if patch
            .anchored_at_keypoint(intrinsics, cam_from_world, keypoint)
            .is_some()
        {
            return Some(keypoint);
        }
    }
    let local = cam_from_world.transform_point_homogeneous(patch.center.coords, patch.w);
    let (x, y) = intrinsics.ray_to_pixel([local.x, local.y, local.z])?;
    Some([x, y])
}
