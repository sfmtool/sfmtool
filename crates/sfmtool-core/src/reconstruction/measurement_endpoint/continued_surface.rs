// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A measured patch surface continued past its included texels, outside the
//! square and over the holes inside it, to a pixel whose ray does not meet
//! it: from the texel nearest the pixel as the surface projects into the
//! image, on the plane through that texel's height parallel to the patch's
//! own (`specs/core/reconstruction/measurement-endpoint.md` § "Past a measured
//! surface"). How far the place is past the surface is measured on the patch,
//! from the included texel nearest the place there, which can be another one.
//!
//! The arithmetic is `f64`, the precision of the poses, the rays and the flat
//! square's own meeting, so that a flat field with every texel included gives
//! the flat square's place and distance to within rounding.

use nalgebra::{Matrix3, Point3, Vector3};

use super::meet_plane;
use crate::camera::warp_map::surface_displacement;
use crate::camera::CameraIntrinsics;
use crate::geometry::RigidTransform;
use crate::patch::cloud::OrientedPatch;
use crate::patch::stored_bitmap::BitmapSurface;

/// The photograph an observation's surface is seen in: its camera with the
/// image's own adjustment, and its pose.
#[derive(Clone, Copy)]
pub(super) struct Photograph<'a> {
    pub(super) intrinsics: &'a CameraIntrinsics,
    pub(super) cam_from_world: &'a RigidTransform,
}

/// The place a surface is continued to.
pub(super) struct ContinuedPlace {
    /// The texel it is continued from, the nearest the pixel in the
    /// photograph, `y · R + x`.
    pub(super) texel: usize,
    /// That texel's height, in half-extents: the place's own.
    pub(super) height: f64,
    /// The distance along the pixel's ray to the place.
    pub(super) depth: f64,
    /// The place's `(s, t)`.
    pub(super) patch_coords: [f64; 2],
    /// How far the place lies on the patch from the square of the nearest
    /// included texel the observation sees, whichever that is, as a fraction of
    /// the patch's full width; `0` over such a texel.
    pub(super) past_border_patch_widths: f64,
}

/// A distance no continuation of a surface carried by `square` along the ray
/// `origin + λ·dir` is below, in patch widths, whatever its heights and
/// whichever texel it is continued from; or `None` where the ray is nowhere
/// at a height a surface can have.
///
/// It is the least `(max(|s|, |t|) − 1) / 2` on the part of the ray whose
/// height lies in `[-1, 1]` half-extents, the range the stored heights take:
/// the place found is on that part, and every texel is inside the square. It
/// decodes no surface, so it leaves out the observations out of reach before
/// any texel is looked at.
pub(super) fn least_past_border(
    square: &OrientedPatch,
    origin: &Point3<f64>,
    dir: &Vector3<f64>,
) -> Option<f64> {
    let frame = Matrix3::from_columns(&[
        square.u_axis * square.half_extent[0],
        square.v_axis * square.half_extent[1],
        surface_displacement(square)?,
    ]);
    let inverse = frame.try_inverse()?;
    let o = inverse * (origin - square.center);
    let d = inverse * dir;
    let (from, to) = if d.z == 0.0 {
        if o.z.abs() > 1.0 {
            return None;
        }
        (0.0, f64::INFINITY)
    } else {
        let (a, b) = ((-1.0 - o.z) / d.z, (1.0 - o.z) / d.z);
        (a.min(b).max(0.0), a.max(b))
    };
    if from.is_nan() || to.is_nan() || from > to {
        return None;
    }
    // max(|s|, |t|) is convex and piecewise linear along the ray, so it is
    // least at an end or where two of its four lines cross.
    let breaks = [
        from,
        to,
        -o.x / d.x,
        -o.y / d.y,
        (o.y - o.x) / (d.x - d.y),
        -(o.x + o.y) / (d.x + d.y),
    ];
    let least = breaks
        .into_iter()
        .filter(|at| at.is_finite())
        .map(|at| {
            let at = at.clamp(from, to);
            (o.x + at * d.x).abs().max((o.y + at * d.y).abs())
        })
        .fold(f64::INFINITY, f64::min);
    // Below the exact least by more than the rounding of the place's own
    // coordinates, so that a place exactly at the limit is not left out.
    least.is_finite().then(|| (least - 1.0) / 2.0 - 1e-9)
}

/// Continue the surface `surface` that `square` carries to the pixel `pixel`
/// of `photograph`, whose ray `origin + λ·dir` does not meet it; `None` where
/// the observation sees no included texel, or the ray does not meet the
/// continuation in front of the camera.
///
/// Where the square is seen from behind (`back_facing`) every included texel
/// counts, as every one does where its underside is met.
pub(super) fn continue_surface(
    square: &OrientedPatch,
    surface: &BitmapSurface,
    origin: &Point3<f64>,
    dir: &Vector3<f64>,
    pixel: [f64; 2],
    photograph: Photograph<'_>,
    back_facing: bool,
) -> Option<ContinuedPlace> {
    let texel = nearest_drawn_texel(square, surface, pixel, photograph, back_facing)?;
    let height = surface.heights.texel_height(texel)?;
    let mut raised = square.clone();
    raised.center += surface_displacement(square)? * height;
    let (depth, patch_coords) = meet_plane(&raised, origin, dir)?;
    if !patch_coords.iter().all(|c| c.is_finite()) {
        return None;
    }
    Some(ContinuedPlace {
        texel,
        height,
        depth,
        patch_coords,
        past_border_patch_widths: past_texels(surface, patch_coords, back_facing)?,
    })
}

/// Whether a surface can be continued from `texel`: included, and seen by the
/// observation unless its square is seen from behind.
fn counts(surface: &BitmapSurface, texel: usize, back_facing: bool) -> bool {
    surface.heights.texel_height(texel).is_some()
        && (back_facing || surface.visible.get(texel).copied().unwrap_or(false))
}

/// How far `(s, t)` lies on the patch from the nearest texel that
/// [`counts`], along `s` or `t`, as a fraction of the patch's full width; `0`
/// over one.
///
/// On the patch and not in the photograph: where the patch is foreshortened the
/// texel nearest in the photograph can lie further along the border, and a flat
/// surface would then be further from a pixel than its flat square is.
fn past_texels(surface: &BitmapSurface, [s, t]: [f64; 2], back_facing: bool) -> Option<f64> {
    let r = surface.heights.resolution();
    // Written so that the square's own edges are exactly ±1.
    let line = |k: usize| 2.0 * k as f64 / r as f64 - 1.0;
    let least = (0..r * r)
        .filter(|&texel| counts(surface, texel, back_facing))
        .map(|texel| {
            let (x, y) = (texel % r, texel / r);
            let past_s = (line(x) - s).max(s - line(x + 1));
            let past_t = (line(y) + t).max(-t - line(y + 1));
            past_s.max(past_t)
        })
        .fold(f64::INFINITY, f64::min);
    least.is_finite().then(|| (least / 2.0).max(0.0))
}

/// The texel that [`counts`] whose drawn outline lies nearest `pixel` in the
/// photograph, the lowest index among equals.
///
/// A texel is drawn as the quadrilateral of its four corners on the surface,
/// each at the mean height of the included texels that share it, which is
/// what the surface's reading between texel centres gives there. Neighbouring
/// texels share corners, so the surface costs `(R + 1)²` projections. A texel
/// with a corner the camera model does not project, behind the camera or outside
/// the model's domain, is skipped.
///
/// The outline and not the centre: beside a foreshortened texel, long and narrow
/// in the photograph, the centre of a texel further along can be the nearer one.
fn nearest_drawn_texel(
    square: &OrientedPatch,
    surface: &BitmapSurface,
    pixel: [f64; 2],
    photograph: Photograph<'_>,
    back_facing: bool,
) -> Option<usize> {
    let heights = &surface.heights;
    let r = heights.resolution();
    // The square's frame in the camera's.
    let to_camera = photograph.cam_from_world;
    let centre = to_camera.transform_point_homogeneous(square.center.coords, 1.0);
    let [u, v, step] = [
        square.u_axis * square.half_extent[0],
        square.v_axis * square.half_extent[1],
        surface_displacement(square)?,
    ]
    .map(|axis| to_camera.transform_point_homogeneous(axis, 0.0));

    // Corner (x, y) is at s = 2x/R − 1, t = 1 − 2y/R, shared by the texels in
    // columns x − 1 and x of rows y − 1 and y.
    let corner = |x: usize, y: usize| -> Option<[f64; 2]> {
        let (mut sum, mut count) = (0.0, 0.0);
        for row in y.saturating_sub(1)..=y.min(r - 1) {
            for column in x.saturating_sub(1)..=x.min(r - 1) {
                if let Some(h) = heights.texel_height(row * r + column) {
                    sum += h;
                    count += 1.0;
                }
            }
        }
        if count == 0.0 {
            return None;
        }
        let (s, t) = (
            2.0 * x as f64 / r as f64 - 1.0,
            1.0 - 2.0 * y as f64 / r as f64,
        );
        let at = centre + u * s + v * t + step * (sum / count);
        let (px, py) = photograph.intrinsics.ray_to_pixel([at.x, at.y, at.z])?;
        Some(photograph.intrinsics.pixel_beside(pixel, [px, py]))
    };
    let mut above: Vec<Option<[f64; 2]>> = (0..=r).map(|x| corner(x, 0)).collect();
    let mut nearest: Option<(f64, usize)> = None;
    for y in 0..r {
        let below: Vec<Option<[f64; 2]>> = (0..=r).map(|x| corner(x, y + 1)).collect();
        for x in 0..r {
            let texel = y * r + x;
            if !counts(surface, texel, back_facing) {
                continue;
            }
            let (Some(a), Some(b), Some(c), Some(d)) =
                (above[x], above[x + 1], below[x + 1], below[x])
            else {
                continue;
            };
            let distance = squared_distance_to_quad(pixel, [a, b, c, d]);
            if nearest.is_none_or(|(least, _)| distance < least) {
                nearest = Some((distance, texel));
            }
        }
        above = below;
    }
    nearest.map(|(_, texel)| texel)
}

/// The squared distance from `p` to the quadrilateral `corners`, in order
/// round it: `0` inside.
fn squared_distance_to_quad(p: [f64; 2], corners: [[f64; 2]; 4]) -> f64 {
    let mut inside = false;
    let mut least = f64::INFINITY;
    for i in 0..4 {
        let (a, b) = (corners[i], corners[(i + 1) % 4]);
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let (px, py) = (p[0] - a[0], p[1] - a[1]);
        if (a[1] > p[1]) != (b[1] > p[1]) && px < ex * py / ey {
            inside = !inside;
        }
        let along = (px * ex + py * ey) / (ex * ex + ey * ey);
        // A side of no length gives no number, and is its end point.
        let along = if along.is_nan() {
            0.0
        } else {
            along.clamp(0.0, 1.0)
        };
        let (dx, dy) = (px - along * ex, py - along * ey);
        least = least.min(dx * dx + dy * dy);
    }
    if inside {
        0.0
    } else {
        least
    }
}
