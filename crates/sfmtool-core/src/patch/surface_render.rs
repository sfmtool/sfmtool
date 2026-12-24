// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A photograph's view of a reconstruction's measured patch surfaces, ray by
//! ray: for each pixel of a canvas over the photograph, the nearest measured
//! patch surface its ray meets, with the distance to it, the surface's normal
//! there and, from the point's stored bitmap, its colour.
//! `specs/core/patch/patch-cloud.md` § "Rendering measured surfaces into a
//! photograph" is the design; `sfm render-patches` draws its texture, normal
//! and flat modes' measured patches from it.
//!
//! Each ray is marched through each measured patch it may meet with
//! [`march_patch_surface`], the CPU copy of the march SfM Explorer's Patches
//! point style draws with, so a render here and the viewer draw the same
//! surface.

use std::fmt;

use nalgebra::{Matrix3, Point3, Vector3};
use rayon::prelude::*;
use sfmtool_sfmr_format::{PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED};

use super::cloud::{HalfvecArraysError, OrientedPatch, PatchCloud};
use super::PatchCounter;
use crate::camera::CameraIntrinsics;
use crate::geometry::{RigidTransform, RotQuaternion};
use crate::progress::Progress;
use crate::reconstruction::{
    march_patch_surface, mirrored_patch_codes, ray_box_entry, PatchSurfaceHeights,
    SfmrReconstruction, MARCH_BOX_PADDING,
};

#[cfg(test)]
mod tests;

/// The points per edge of a patch's box that [`render_patch_surfaces`]
/// projects to find the pixels a patch may cover, its ends included: enough
/// that a lens's curvature along a patch-sized edge stays under a pixel.
const BOX_EDGE_SAMPLES: usize = 9;

/// How far, in photograph pixels, a pixel's ray may project back from the
/// pixel and still be the pixel's ray. The unprojections solve to far below a
/// hundredth of a pixel inside a lens model's domain; a pixel past its edge
/// projects back to another place altogether.
const RAY_ROUND_TRIP_PX: f64 = 0.01;

/// How [`render_patch_surfaces`] renders.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchSurfaceRenderOptions {
    /// The canvas's width in pixels.
    pub width: usize,
    /// The canvas's height in pixels.
    pub height: usize,
    /// Canvas pixels per photograph pixel: canvas pixel `(x, y)` is the ray
    /// through the photograph's point `((x + ½) / pixel_scale, (y + ½) /
    /// pixel_scale)`, in pixel coordinates whose pixel centres are at `½`.
    /// Finite and above `0`.
    pub pixel_scale: f64,
    /// The factor on each patch's half-extent vectors, about its point:
    /// `sfm render-patches --scale`. The heights are in half-extents, so the
    /// whole surface scales with the square. Finite and above `0`.
    pub patch_scale: f64,
    /// Whether to read each hit's colour from the point's stored bitmap. A
    /// texel whose alpha is `0` carries no colour, so the ray then passes
    /// through it as through an excluded texel. Needs stored bitmaps.
    pub color: bool,
    /// Whether a ray also meets a surface from below, the side its normal
    /// points away from. With `false` only a hit from above counts, as in the
    /// viewer, and a ray passes through the surface's underside.
    pub both_sides: bool,
}

impl Default for PatchSurfaceRenderOptions {
    /// A 640 × 480 canvas at the photograph's own pixels, the patches at
    /// their stored size, with colour, hits from above only.
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            pixel_scale: 1.0,
            patch_scale: 1.0,
            color: true,
            both_sides: false,
        }
    }
}

/// The nearest measured patch surface each covered pixel of a canvas shows:
/// what [`render_patch_surfaces`] returns.
///
/// The per-pixel columns are parallel, one entry per pixel some surface
/// covers, in ascending order of [`Self::pixels`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PatchSurfaceRender {
    /// The points the render draws as their surface: every finite point
    /// whose patch surface is measured and whose height field is not flat,
    /// ascending. A caller drawing the other patches as flat squares draws
    /// these from this render alone, also where no pixel shows them.
    pub surface_points: Vec<usize>,
    /// Each covered pixel's index on the canvas, `y · width + x`.
    pub pixels: Vec<usize>,
    /// The distance from the camera centre to the hit, in scene units.
    pub distances: Vec<f32>,
    /// The point whose surface the pixel shows.
    pub points: Vec<usize>,
    /// The surface's unit normal at the hit, in world coordinates, on the side
    /// the patch frame's normal points to.
    pub normals: Vec<[f32; 3]>,
    /// The bitmap's colour at the hit, RGB in `0` to `255`: the bilinear
    /// blend of the texels around it that carry colour, divided by their
    /// weight. Empty unless [`PatchSurfaceRenderOptions::color`].
    pub colors: Vec<[f32; 3]>,
    /// The bitmap's alpha at the hit, `0` to `1`, blended as
    /// [`Self::colors`] is. Empty unless [`PatchSurfaceRenderOptions::color`].
    pub alphas: Vec<f32>,
}

/// Why [`render_patch_surfaces`] could not render.
#[derive(Debug, Clone, PartialEq)]
pub enum PatchSurfaceRenderError {
    /// The image index is past the reconstruction's images.
    ImageIndex {
        /// The index given.
        index: usize,
        /// The reconstruction's image count.
        images: usize,
    },
    /// An option is out of its range; the text says which.
    Options(String),
    /// Colour was asked for, and the reconstruction stores no patch bitmaps.
    NoBitmaps,
    /// The reconstruction's stored patch frames are inconsistent.
    Frames(HalfvecArraysError),
    /// The render was cancelled.
    Cancelled,
}

impl fmt::Display for PatchSurfaceRenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImageIndex { index, images } => {
                write!(f, "image index {index} is past the {images} images")
            }
            Self::Options(what) => write!(f, "{what}"),
            Self::NoBitmaps => write!(
                f,
                "a colour render needs per-point patch bitmaps, and the reconstruction has none"
            ),
            Self::Frames(e) => write!(f, "patch frames: {e}"),
            Self::Cancelled => write!(f, "the patch surface render was cancelled"),
        }
    }
}

impl std::error::Error for PatchSurfaceRenderError {}

/// One measured patch as the render marches it.
struct MarchedPatch {
    point: usize,
    center: Point3<f64>,
    /// The columns `u`, `v` and `e·n`: a point at patch coordinates `(s, t, h)`
    /// is `center + frame · (s, t, h)`.
    frame: Matrix3<f64>,
    /// `frame`'s inverse.
    inverse: Matrix3<f64>,
    /// The same codes as [`Self::heights`] with every height negated, for a
    /// march from below.
    mirrored: Vec<i8>,
    /// The field the march reads: the stored codes, with a texel whose
    /// bitmap alpha is `0` stored as excluded in a colour render.
    heights: PatchSurfaceHeights,
    /// The box's heights, padded by [`MARCH_BOX_PADDING`].
    range: (f64, f64),
}

/// One pixel's hit on one patch.
struct Hit {
    pixel: usize,
    distance: f32,
    point: usize,
    normal: [f32; 3],
    color: [f32; 3],
    alpha: f32,
}

/// Render the measured patch surfaces of `recon` as image `image_index`
/// sees them: for each pixel of a canvas over that photograph, the nearest
/// measured surface the pixel's ray meets.
///
/// The patches drawn are the finite points whose patch surface is measured
/// and whose height field is not flat (every texel included at height `0`),
/// where the reconstruction stores bitmaps at the surface's resolution or
/// none: a flat field is the flat square, and a patch at infinity, an
/// unmeasured patch or one whose bitmap is at another resolution is drawn as
/// its flat square, as in SfM Explorer's Patches point style. Each pixel's ray
/// is marched through each such patch whose box it may cross
/// ([`march_patch_surface`]), and the hit nearest the camera centre is kept.
/// A pixel whose ray meets no surface is not listed.
///
/// An unposed image (a non-finite rotation or translation) shows nothing.
/// The render reports a count of the patches marched to `progress` and stops
/// with [`PatchSurfaceRenderError::Cancelled`] when it is cancelled.
///
/// # Errors
///
/// [`PatchSurfaceRenderError`] for an image index past the images, an option
/// out of its range, colour asked of a reconstruction with no bitmaps,
/// inconsistent patch frame columns, or a cancelled call.
pub fn render_patch_surfaces(
    recon: &SfmrReconstruction,
    image_index: usize,
    options: &PatchSurfaceRenderOptions,
    progress: &Progress<'_>,
) -> Result<PatchSurfaceRender, PatchSurfaceRenderError> {
    check_options(options)?;
    let images = recon.image_set.images.len();
    let image =
        recon
            .image_set
            .images
            .get(image_index)
            .ok_or(PatchSurfaceRenderError::ImageIndex {
                index: image_index,
                images,
            })?;
    let bitmaps = recon.point_set.patch_bitmaps_y_x_rgba.as_deref();
    if options.color && bitmaps.is_none() {
        return Err(PatchSurfaceRenderError::NoBitmaps);
    }
    let patches = marched_patches(recon, options)?;
    let mut render = PatchSurfaceRender {
        surface_points: patches.iter().map(|p| p.point).collect(),
        ..PatchSurfaceRender::default()
    };
    let q = image.quaternion_wxyz;
    let t = image.translation_xyz;
    if !(q.coords.iter().all(|x| x.is_finite()) && t.iter().all(|x| x.is_finite())) {
        return Ok(render);
    }
    let cam_from_world = RigidTransform::new(RotQuaternion::from_nalgebra(q), t);
    let camera = recon.image_intrinsics(image_index);
    let view = View {
        camera: &camera,
        cam_from_world: &cam_from_world,
        rotation: cam_from_world.to_rotation_matrix(),
        centre: -(q.inverse() * t),
        options,
        bitmaps,
    };

    // A patch whose box reaches over the whole canvas is marched in one pass
    // over the canvas with the others like it, so each pixel's ray is
    // unprojected once rather than once per such patch.
    let boxes: Vec<Option<[usize; 4]>> = patches.iter().map(|p| view.pixel_box(p)).collect();
    let canvas = [0, 0, options.width, options.height];
    let (whole, boxed): (Vec<usize>, Vec<usize>) = (0..patches.len())
        .filter(|&i| boxes[i].is_some())
        .partition(|&i| boxes[i] == Some(canvas));
    let counter = PatchCounter::new(patches.len(), "patches", progress);
    // A patch whose box is off the canvas or does not project is done.
    for _ in boxes.iter().filter(|b| b.is_none()) {
        counter.finished();
    }
    let per_patch: Vec<Option<Vec<Hit>>> = boxed
        .par_iter()
        .map(|&i| {
            if progress.is_cancelled() {
                return None;
            }
            let hits = boxes[i].map_or_else(Vec::new, |b| view.march(&patches[i], b));
            counter.finished();
            Some(hits)
        })
        .collect();
    let per_row: Vec<Option<Vec<Hit>>> = if whole.is_empty() {
        Vec::new()
    } else {
        (0..options.height)
            .into_par_iter()
            .map(|y| {
                if progress.is_cancelled() {
                    return None;
                }
                let mut hits = Vec::new();
                for x in 0..options.width {
                    let Some(ray) = view.ray(x, y) else {
                        continue;
                    };
                    hits.extend(
                        whole
                            .iter()
                            .filter_map(|&i| view.hit(&patches[i], x, y, &ray)),
                    );
                }
                Some(hits)
            })
            .collect()
    };
    for _ in &whole {
        counter.finished();
    }
    let mut hits: Vec<Hit> = Vec::new();
    for part in per_patch.into_iter().chain(per_row) {
        hits.extend(part.ok_or(PatchSurfaceRenderError::Cancelled)?);
    }
    // Nearest first within each pixel, ties to the lower point, so the
    // result does not depend on how the patches were split among threads.
    hits.sort_by(|a, b| {
        a.pixel
            .cmp(&b.pixel)
            .then(a.distance.total_cmp(&b.distance))
            .then(a.point.cmp(&b.point))
    });
    hits.dedup_by_key(|h| h.pixel);
    for hit in hits {
        render.pixels.push(hit.pixel);
        render.distances.push(hit.distance);
        render.points.push(hit.point);
        render.normals.push(hit.normal);
        if options.color {
            render.colors.push(hit.color);
            render.alphas.push(hit.alpha);
        }
    }
    Ok(render)
}

/// Refuse an option out of its range.
fn check_options(options: &PatchSurfaceRenderOptions) -> Result<(), PatchSurfaceRenderError> {
    let bad = |what: String| Err(PatchSurfaceRenderError::Options(what));
    if options.width == 0 || options.height == 0 {
        return bad(format!(
            "the canvas must be at least 1 x 1 pixels, got {} x {}",
            options.width, options.height
        ));
    }
    if options.width.checked_mul(options.height).is_none() {
        return bad("the canvas has more pixels than an index holds".into());
    }
    for (name, value) in [
        ("pixel_scale", options.pixel_scale),
        ("patch_scale", options.patch_scale),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return bad(format!("{name} must be finite and above 0, got {value}"));
        }
    }
    Ok(())
}

/// The patches [`render_patch_surfaces`] draws as their surface, in point
/// order.
fn marched_patches(
    recon: &SfmrReconstruction,
    options: &PatchSurfaceRenderOptions,
) -> Result<Vec<MarchedPatch>, PatchSurfaceRenderError> {
    let point_set = &recon.point_set;
    let Some(columns) = point_set.patch_surface() else {
        return Ok(Vec::new());
    };
    let Some(cloud) =
        PatchCloud::from_stored_patch_frames(recon).map_err(PatchSurfaceRenderError::Frames)?
    else {
        return Ok(Vec::new());
    };
    let r = columns.resolution;
    let bitmaps = point_set.patch_bitmaps_y_x_rgba.as_deref();
    if bitmaps.is_some_and(|b| b.shape()[1] != r || b.shape()[2] != r) {
        return Ok(Vec::new());
    }
    let rows = columns.height_codes_y_x.shape()[0];
    let mut out = Vec::new();
    for (patch, &point) in cloud.patches.iter().zip(&cloud.point_indexes) {
        let p = point as usize;
        if patch.w == 0.0 || p >= rows || columns.status_of(p) != Some(PatchSurfaceStatus::Measured)
        {
            continue;
        }
        let stored: Vec<i8> = columns
            .height_codes_y_x
            .index_axis(ndarray::Axis(0), p)
            .iter()
            .copied()
            .collect();
        let Some(stored_heights) = PatchSurfaceHeights::from_codes(&stored, r) else {
            continue;
        };
        if stored_heights.is_flat() {
            continue;
        }
        let codes: Vec<i8> = match (options.color, bitmaps) {
            (true, Some(bitmaps)) => stored
                .iter()
                .zip(bitmaps.slice(ndarray::s![p, .., .., 3]).iter())
                .map(|(&code, &alpha)| {
                    if alpha == 0 {
                        PATCH_HEIGHT_EXCLUDED
                    } else {
                        code
                    }
                })
                .collect(),
            _ => stored,
        };
        if let Some(marched) = marched_patch(patch, p, codes, r, options.patch_scale) {
            out.push(marched);
        }
    }
    Ok(out)
}

/// One measured patch's frame and codes as the march reads them, or `None`
/// where its frame gives no normal or no texel is included.
fn marched_patch(
    patch: &OrientedPatch,
    point: usize,
    codes: Vec<i8>,
    r: usize,
    scale: f64,
) -> Option<MarchedPatch> {
    let u = patch.u_axis * (patch.half_extent[0] * scale);
    let v = patch.v_axis * (patch.half_extent[1] * scale);
    let uv = u.cross(&v);
    let area = uv.norm();
    if !(area > 0.0 && area.is_finite()) {
        return None;
    }
    let normal_step = uv / area.sqrt();
    let frame = Matrix3::from_columns(&[u, v, normal_step]);
    let inverse = frame.try_inverse()?;
    let heights = PatchSurfaceHeights::from_codes(&codes, r)?;
    let (low, high) = heights.height_range()?;
    let mirrored = mirrored_patch_codes(&codes);
    Some(MarchedPatch {
        point,
        center: patch.center,
        frame,
        inverse,
        mirrored,
        heights,
        range: (low - MARCH_BOX_PADDING, high + MARCH_BOX_PADDING),
    })
}

/// One photograph's camera and the canvas over it.
struct View<'a> {
    camera: &'a CameraIntrinsics,
    cam_from_world: &'a RigidTransform,
    rotation: Matrix3<f64>,
    /// The camera centre in world coordinates.
    centre: Vector3<f64>,
    options: &'a PatchSurfaceRenderOptions,
    bitmaps: Option<&'a ndarray::Array4<u8>>,
}

impl View<'_> {
    /// The hits of the pixels in `[x0, y0, x1, y1)` whose rays meet
    /// `patch`'s surface.
    fn march(&self, patch: &MarchedPatch, [x0, y0, x1, y1]: [usize; 4]) -> Vec<Hit> {
        let mut hits = Vec::new();
        for y in y0..y1 {
            for x in x0..x1 {
                if let Some(ray) = self.ray(x, y) {
                    hits.extend(self.hit(patch, x, y, &ray));
                }
            }
        }
        hits
    }

    /// The world direction of canvas pixel `(x, y)`'s ray, or `None` where
    /// the pixel is outside the lens model's domain: the lens maps no ray to
    /// it, or its ray does not project back to it within
    /// [`RAY_ROUND_TRIP_PX`], as past the edge of a polynomial fisheye's
    /// image circle, where the unprojection has no true inverse and returns a
    /// ray the photograph does not see.
    fn ray(&self, x: usize, y: usize) -> Option<Vector3<f64>> {
        let ps = self.options.pixel_scale;
        let (u, v) = ((x as f64 + 0.5) / ps, (y as f64 + 0.5) / ps);
        let ray_cam = self.camera.pixel_to_ray(u, v)?;
        let (pu, pv) = self.camera.ray_to_pixel(ray_cam)?;
        // Written so that a NaN fails it.
        let back = (pu - u).abs() <= RAY_ROUND_TRIP_PX && (pv - v).abs() <= RAY_ROUND_TRIP_PX;
        if !back {
            return None;
        }
        Some(self.rotation.transpose() * Vector3::from(ray_cam))
    }

    /// The hit of canvas pixel `(x, y)`, whose ray has the world direction
    /// `ray`, on `patch`'s surface, or `None` where it misses.
    fn hit(&self, patch: &MarchedPatch, x: usize, y: usize, ray: &Vector3<f64>) -> Option<Hit> {
        let r = patch.heights.resolution();
        let origin = patch.inverse * (self.centre - patch.center.coords);
        let d = patch.inverse * ray;
        let st = march_both(patch, r, origin, d, self.options)?;
        let slope = patch.heights.slope_at(st.x, st.y)?;
        let world = patch.center.coords + patch.frame * st;
        let distance = (world - self.centre).norm();
        let u = patch.frame.column(0) + slope[0] * patch.frame.column(2);
        let v = patch.frame.column(1) + slope[1] * patch.frame.column(2);
        let n = u.cross(&v).normalize();
        let (color, alpha) = match (self.options.color, self.bitmaps) {
            (true, Some(bitmaps)) => bitmap_color(bitmaps, patch.point, r, st.x, st.y),
            _ => ([0.0; 3], 0.0),
        };
        Some(Hit {
            pixel: y * self.options.width + x,
            distance: distance as f32,
            point: patch.point,
            normal: [n.x as f32, n.y as f32, n.z as f32],
            color,
            alpha,
        })
    }

    /// The canvas pixels `[x0, y0, x1, y1)` whose rays may cross `patch`'s
    /// box, or `None` where no point of the box projects or the box is off
    /// the canvas. Where some points of the box project and others do not
    /// (behind a perspective camera, or out of a model's domain), the box
    /// may reach across the whole canvas, so every pixel is marched.
    fn pixel_box(&self, patch: &MarchedPatch) -> Option<[usize; 4]> {
        let ps = self.options.pixel_scale;
        let (lo, hi) = patch.range;
        let corner = |k: usize| {
            Vector3::new(
                if k & 1 == 0 { -1.0 } else { 1.0 },
                if k & 2 == 0 { -1.0 } else { 1.0 },
                if k & 4 == 0 { lo } else { hi },
            )
        };
        let (w, h) = (self.options.width as f64, self.options.height as f64);
        let (mut projected, mut missed) = (false, false);
        let (mut x_min, mut y_min) = (f64::INFINITY, f64::INFINITY);
        let (mut x_max, mut y_max) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for a in 0..8usize {
            for axis in [1usize, 2, 4] {
                if a & axis != 0 {
                    continue;
                }
                let (from, to) = (corner(a), corner(a | axis));
                for i in 0..BOX_EDGE_SAMPLES {
                    let f = i as f64 / (BOX_EDGE_SAMPLES - 1) as f64;
                    let p = patch.center.coords + patch.frame * (from + f * (to - from));
                    let Some([px, py]) = self
                        .camera
                        .project_homogeneous(self.cam_from_world, p, 1.0)
                        .filter(|[x, y]| x.is_finite() && y.is_finite())
                    else {
                        missed = true;
                        continue;
                    };
                    projected = true;
                    x_min = x_min.min(px * ps);
                    x_max = x_max.max(px * ps);
                    y_min = y_min.min(py * ps);
                    y_max = y_max.max(py * ps);
                }
            }
        }
        if !projected {
            return None;
        }
        if missed {
            return Some([0, 0, self.options.width, self.options.height]);
        }
        if let Some(period) = self.camera.x_period() {
            // A box across a panorama's seam has edges at both sides of the
            // canvas, and one that a pole's ray enters covers every longitude up
            // to that pole, past the last of its edges.
            for (pole, y) in [(1.0, 0.0), (-1.0, h)] {
                let ray = self.rotation.transpose() * Vector3::new(0.0, pole, 0.0);
                let origin = patch.inverse * (self.centre - patch.center.coords);
                let unit = (patch.inverse * ray).normalize();
                if ray_box_entry(origin, unit, patch.range).is_some() {
                    (x_min, x_max) = (0.0, w);
                    (y_min, y_max) = (y_min.min(y), y_max.max(y));
                }
            }
            if x_max - x_min > 0.5 * period * ps {
                (x_min, x_max) = (0.0, w);
            }
        }
        // A pixel whose centre is within a pixel of the projected box.
        let x0 = (x_min - 1.0).floor().max(0.0);
        let y0 = (y_min - 1.0).floor().max(0.0);
        let x1 = (x_max + 1.0).ceil().min(w);
        let y1 = (y_max + 1.0).ceil().min(h);
        (x1 > x0 && y1 > y0).then_some([x0 as usize, y0 as usize, x1 as usize, y1 as usize])
    }
}

/// The ray `origin + σ d` in `patch`'s coordinates marched through its
/// surface: the patch coordinates `(s, t, h)` of its nearest hit, or `None`
/// where it misses. A hit from below counts only where
/// `options.both_sides`, found by a march of the surface mirrored through
/// `h = 0`, whose hits from above are the surface's from below. A hit from
/// below shows the same normal and colour as one from above, as a flat
/// square seen from behind shows its own.
fn march_both(
    patch: &MarchedPatch,
    r: usize,
    origin: Vector3<f64>,
    d: Vector3<f64>,
    options: &PatchSurfaceRenderOptions,
) -> Option<Vector3<f64>> {
    // The march runs in f32 from the box entry, found in f64; with a unit
    // direction its `σ` is a distance in half-extents from the entry.
    let length = d.norm();
    let unit = d / length;
    let (entry, before) = ray_box_entry(origin, unit, patch.range)?;
    let f32s = |v: Vector3<f64>| [v.x as f32, v.y as f32, v.z as f32];
    let (lo, hi) = patch.range;
    let above = march_patch_surface(
        patch.heights.codes(),
        r,
        f32s(entry),
        f32s(unit),
        (lo as f32, hi as f32),
    );
    let below = if options.both_sides {
        let flip = Vector3::new(1.0, 1.0, -1.0);
        march_patch_surface(
            &patch.mirrored,
            r,
            f32s(entry.component_mul(&flip)),
            f32s(unit.component_mul(&flip)),
            (-hi as f32, -lo as f32),
        )
    } else {
        None
    };
    let sigma = match (above, below) {
        (Some(a), Some(b)) => a.min(b),
        (a, b) => a.or(b)?,
    };
    let sigma = (before + f64::from(sigma)) / length;
    Some(origin + sigma * d)
}

/// The bitmap of point `p` at patch coordinates `(s, t)`: the bilinear blend
/// of the four texels around it that carry colour (alpha above `0`), divided
/// by their weight, as the viewer's `patch_texel` reads it. RGB in `0` to
/// `255`, alpha in `0` to `1`; zero where no texel around it carries colour.
fn bitmap_color(
    bitmaps: &ndarray::Array4<u8>,
    p: usize,
    r: usize,
    s: f64,
    t: f64,
) -> ([f32; 3], f32) {
    let half = r as f64 / 2.0;
    let g = [(s + 1.0) * half - 0.5, (1.0 - t) * half - 0.5];
    let first = [g[0].floor(), g[1].floor()];
    // The weights and the blend are f32, as the viewer's are: four 8-bit
    // samples need under three significant digits, and the blend's rounding
    // is about 1/65,000 of a level.
    let f = [(g[0] - first[0]) as f32, (g[1] - first[1]) as f32];
    let top = r as i64 - 1;
    let mut sum = [0.0f32; 4];
    let mut coverage = 0.0f32;
    for (dy, wy) in [(0i64, 1.0 - f[1]), (1, f[1])] {
        for (dx, wx) in [(0i64, 1.0 - f[0]), (1, f[0])] {
            let x = (first[0] as i64 + dx).clamp(0, top) as usize;
            let y = (first[1] as i64 + dy).clamp(0, top) as usize;
            if bitmaps[[p, y, x, 3]] > 0 {
                let w = wx * wy;
                for (c, total) in sum.iter_mut().enumerate() {
                    *total += w * f32::from(bitmaps[[p, y, x, c]]);
                }
                coverage += w;
            }
        }
    }
    if coverage <= 0.0 {
        return ([0.0; 3], 0.0);
    }
    (
        [sum[0] / coverage, sum[1] / coverage, sum[2] / coverage],
        sum[3] / coverage / 255.0,
    )
}
