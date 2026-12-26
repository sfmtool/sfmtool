// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The crops of one round: every view rendered onto the round's plane through
//! the point, on one grid all the views share.
//!
//! [`CropGrid::new`] lays the grid on the plane and measures each view's
//! angle to it; [`render_crops`] renders the crop of each view that sees the
//! plane through its camera model with [`WarpMap::from_patch`], read with the
//! sampler rule ([`SamplerChoice::per_view`]), so a view finer than the grid
//! is read through its photograph's pyramid and one coarser is upsampled
//! bilinearly.
//!
//! **Each view is read at its keypoint.** A keypoint marks where its
//! photograph sees the patch's centre, so a view's crop is rendered through
//! the read square slid onto that view's keypoint
//! ([`OrientedPatch::seen_at_keypoint`]), the square the bench's slid patch
//! is for the read square, and the view's angle to the plane is measured at
//! that slid square. The slid square is a parallel copy of the read square,
//! so every view still reads the round's plane direction on the one grid,
//! each about the place its own keypoint names. A view with no keypoint, or
//! whose keypoint's ray gives no slid patch, is read on the square as it
//! stands, at the centre's projection, which is the same fallback
//! `seen_at_keypoint` gives a view's tile everywhere else.
//!
//! A crop's grey values are `f32`, as [`GrayImage`] holds them, with a
//! rounding far below that of the 8-bit photographs. The grid's geometry is
//! `f64`, as the camera models are.

use std::sync::{Mutex, PoisonError};

use nalgebra::{Point3, Vector3};
use rayon::prelude::*;

use crate::camera::sampler::{render_source_tile, SamplerChoice, ViewRegions};
use crate::camera::warp_map::{patch_grid_jacobian, singular_values_2x2};
use crate::camera::PhotographReadError;
use crate::camera::WarpMap;
use crate::features::optical_flow::{matcher_gray_from_rgb, GrayImage};
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::reference_view::source_clipped_samples;
use crate::progress::Progress;

use super::common_plane::CommonPlane;

/// The side, in samples, of the probe tile whose central Jacobian measures a
/// view's pixel on the plane. Its samples are a hundredth of the patch's
/// half-extent apart, so the finite difference reads the camera model over a
/// small fraction of the patch.
const PROBE_RESOLUTION: u32 = 200;

/// A patch axis within this sine of the plane's normal is too close to it to
/// give the crops' first in-plane axis; the other patch axis is used.
const MIN_AXIS_SINE: f64 = 0.1; // about 6 degrees

/// The grid one round's crops share: the plane they are rendered on, its
/// sample spacing and the crops' half-width.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CropGrid {
    /// The round's plane through the point, its axes and the grid spacing.
    pub(super) plane: CommonPlane,
    /// The crops' half-width, grid samples; a crop is twice this a side.
    pub(super) half_width: u32,
}

impl CropGrid {
    /// The grid on the plane of unit normal `normal` through `point`, of the
    /// sample `spacing` and `half_width` given, for a patch of half-extent
    /// `half_extent` whose in-plane axis `u` (and `v` where `u` is within a
    /// few degrees of `normal`) sets the crops' axes; with, for each of
    /// `views`, the degrees between its line of sight and the plane's normal,
    /// or `None` where it does not see the plane where it reads it: it is
    /// more than `max_view_angle_deg` from the normal, its centre is at that
    /// place, or the place does not project into its camera's model. A view
    /// reads the plane at the patch slid onto its keypoint, the one of
    /// `keypoints` at its index, and at the point with none
    /// ([`OrientedPatch::seen_at_keypoint`]). No grid where
    /// the inputs are not finite or the patch's axes give no in-plane axis.
    ///
    /// The crops' first axis is `u` projected onto the plane and normalised,
    /// the second `normal × u`; where `u` lies within about 6° of `normal`, `v`
    /// is projected instead and the first axis is `v × normal`. Either way the
    /// crop's `u × v` is `normal`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        point: Point3<f64>,
        normal: Vector3<f64>,
        axes: [Vector3<f64>; 2],
        half_extent: f64,
        spacing: f64,
        half_width: u32,
        views: &[ProjectedImage<'_>],
        keypoints: &[Option<[f64; 2]>],
        max_view_angle_deg: f64,
    ) -> (Option<CropGrid>, Vec<Option<f64>>) {
        let sized = spacing.is_finite() && spacing > 0.0 && half_width > 0;
        let found = angles_on(
            point,
            normal,
            axes,
            half_extent,
            views,
            keypoints,
            max_view_angle_deg,
        );
        let (Some((normal, x_axis, v_axis, angles)), true) = (found, sized) else {
            return (None, vec![None; views.len()]);
        };
        let grid = CropGrid {
            plane: CommonPlane {
                point: point.coords,
                normal,
                x_axis,
                // The rows step along `-v`, as `WarpMap::from_patch` lays them.
                y_axis: -v_axis,
                spacing,
            },
            half_width,
        };
        (Some(grid), angles)
    }

    /// The crops' side, grid samples.
    pub(super) fn side(&self) -> u32 {
        2 * self.half_width
    }

    /// The crop as an oriented patch: centred on the point, on the round's
    /// plane, half `half_width` samples a side. A view reads it slid onto
    /// its keypoint ([`render_crops`]).
    fn crop_patch(&self) -> OrientedPatch {
        let plane = &self.plane;
        let half = f64::from(self.half_width) * plane.spacing;
        OrientedPatch::new(
            Point3::from(plane.point),
            plane.x_axis,
            -plane.y_axis,
            [half, half],
        )
    }

    /// Where `view`'s photograph holds what its crop holds at each of the
    /// grid coordinates `at`, as [`render_crops`] reads it: the point of the
    /// grid slid onto `keypoint` ([`OrientedPatch::seen_at_keypoint`]) at
    /// those coordinates, projected through the view's camera model, `[x, y]`
    /// in photograph pixels as a keypoint is, with no test against the
    /// photograph's bounds. `[NaN, NaN]` for an entry of `at` that is `None`,
    /// and where the point does not project into the camera's model.
    ///
    /// The crop's sample `(col, row)` is at the grid coordinates
    /// `[col + 0.5 − half_width, row + 0.5 − half_width]`, where this gives
    /// the pixel the crop's render reads, to within the 0.02 px by which
    /// `WarpMap::from_patch` interpolates a fisheye's or a panorama's grid.
    /// The answer is `f32`: a photograph coordinate of up to 16,384 px is
    /// kept to 0.001 px, against a cell's shift that is measured to some
    /// hundredths of a sample.
    pub(super) fn photograph_positions(
        &self,
        view: &ProjectedImage<'_>,
        keypoint: Option<[f64; 2]>,
        at: impl Iterator<Item = Option<[f64; 2]>>,
    ) -> Vec<[f32; 2]> {
        let slid = self
            .crop_patch()
            .seen_at_keypoint(view.camera, view.cam_from_world, keypoint);
        let slide = slid.center.coords - self.plane.point;
        let place = |q: Option<[f64; 2]>| {
            let world = self.plane.world(q?) + slide;
            let [x, y] = view
                .camera
                .project_homogeneous(view.cam_from_world, world, 1.0)?;
            Some([x as f32, y as f32])
        };
        at.map(|q| place(q).unwrap_or([f32::NAN; 2])).collect()
    }
}

/// The unit normal, the crops' axes `(u, v)` and each view's angle to the
/// plane of `normal` through `point`, as [`CropGrid::new`] gives it; `None`
/// where the inputs are not finite or the patch's axes give no in-plane axis.
#[allow(clippy::type_complexity)]
fn angles_on(
    point: Point3<f64>,
    normal: Vector3<f64>,
    axes: [Vector3<f64>; 2],
    half_extent: f64,
    views: &[ProjectedImage<'_>],
    keypoints: &[Option<[f64; 2]>],
    max_view_angle_deg: f64,
) -> Option<(Vector3<f64>, Vector3<f64>, Vector3<f64>, Vec<Option<f64>>)> {
    let finite = point
        .coords
        .iter()
        .chain(normal.iter())
        .all(|c| c.is_finite())
        && half_extent.is_finite()
        && half_extent > 0.0;
    if !finite || normal.norm() == 0.0 {
        return None;
    }
    let normal = normal.normalize();
    let (x_axis, v_axis) = crop_axes(normal, axes)?;
    let probe = OrientedPatch::new(point, x_axis, v_axis, [half_extent, half_extent]);
    let angles = views
        .iter()
        .zip(keypoints)
        .map(|(view, &keypoint)| {
            let seen = probe.seen_at_keypoint(view.camera, view.cam_from_world, keypoint);
            view_angle_deg(&seen, normal, view, max_view_angle_deg)
        })
        .collect();
    Some((normal, x_axis, v_axis, angles))
}

/// The crops' two in-plane axes `(u, v)` with `u × v = normal`, from the
/// patch's axes as [`CropGrid::new`] says.
fn crop_axes(
    normal: Vector3<f64>,
    axes: [Vector3<f64>; 2],
) -> Option<(Vector3<f64>, Vector3<f64>)> {
    let off = |a: Vector3<f64>| a - normal * normal.dot(&a);
    let [u, v] = axes;
    let (pu, pv) = (off(u), off(v));
    if pu.norm() >= MIN_AXIS_SINE * u.norm() && pu.norm() > 0.0 {
        let x = pu.normalize();
        Some((x, normal.cross(&x)))
    } else if pv.norm() >= MIN_AXIS_SINE * v.norm() && pv.norm() > 0.0 {
        let y = pv.normalize();
        Some((y.cross(&normal), y))
    } else {
        None
    }
}

/// The degrees between `view`'s line of sight to the centre of `probe`, the
/// patch as that view sees it, and `normal`, `probe`'s own; `None` where the
/// view does not see it, as [`CropGrid::new`] says.
fn view_angle_deg(
    probe: &OrientedPatch,
    normal: Vector3<f64>,
    view: &ProjectedImage<'_>,
    max_view_angle_deg: f64,
) -> Option<f64> {
    let centre = view.cam_from_world.inverse_translation_origin().coords;
    let line = centre - probe.center.coords;
    let length = line.norm();
    if !(length.is_finite() && length > 0.0) {
        return None;
    }
    let angle_deg = line
        .normalize()
        .dot(&normal)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    if angle_deg > max_view_angle_deg {
        return None;
    }
    let jacobian = patch_grid_jacobian(
        probe,
        view.camera,
        view.cam_from_world,
        PROBE_RESOLUTION as usize,
    )?;
    // Photograph px per probe sample along the view's coarser axis on the
    // plane; the plane projects to a line where it is zero.
    let [_, minor] = singular_values_2x2(jacobian);
    (minor.is_finite() && minor > 0.0).then_some(angle_deg)
}

/// One view's crop on a round's grid.
pub(super) struct Crop {
    /// The crop's grey values, `side × side`; a
    /// sample off the photograph holds the mean of those on it.
    pub(super) image: GrayImage,
    /// Whether each sample fell on the photograph.
    pub(super) valid: Vec<bool>,
    /// Where the camera's centre stands against the crop's grid, in world
    /// space: the camera's centre less the move of the view's slid square
    /// from the plane's point, which is zero for a view read at the point.
    /// The sample at grid coordinates `q` is read along the ray from
    /// `plane.world(q)` to this, so a cell's parallax is taken at the place
    /// the view reads the cell.
    pub(super) centre: Vector3<f64>,
    /// Degrees between the view's line of sight and the plane's normal.
    pub(super) angle_deg: f64,
    /// The crop as the photograph stores it, where the caller asked for it.
    pub(super) stored: Option<StoredCrop>,
}

/// A crop's samples as its photograph stores them, for a reader that takes
/// them into the common colour space.
pub(super) struct StoredCrop {
    /// Per sample, row-major, the stored red, green and blue; a grey
    /// photograph's one channel in all three.
    pub(super) rgb: Vec<[u8; 3]>,
    /// Per sample, its place in the photograph, `[x, y]` in pixels; `None`
    /// off the photograph.
    pub(super) positions: Vec<Option<[f32; 2]>>,
    /// Per sample, whether a photograph pixel under it is clipped
    /// ([`source_clipped_samples`]).
    pub(super) clipped: Vec<bool>,
    /// Photograph pixels per grid sample at the crop's centre: the square
    /// root of the area one sample maps to. `NaN` where the centre does not
    /// project.
    pub(super) scale: f32,
}

/// Render the crop of every view `angles` has an angle for, on `grid` slid
/// onto the view's keypoint ([`OrientedPatch::seen_at_keypoint`], the grid as
/// it stands for a view with none), through its camera model, with its stored
/// samples ([`Crop::stored`]) where `keep_stored`; `None` for the others.
/// `angles` is the second half of [`CropGrid::new`]'s answer for the same
/// `views` and `keypoints`.
///
/// The views are rendered in parallel, each through its own kept regions in
/// `regions`, one per view; each crop depends on its own view alone, and they
/// are returned in the views' order.
pub(super) fn render_crops(
    grid: &CropGrid,
    views: &[ProjectedImage<'_>],
    keypoints: &[Option<[f64; 2]>],
    regions: &[Mutex<ViewRegions<'_>>],
    angles: &[Option<f64>],
    keep_stored: bool,
    progress: &Progress<'_>,
) -> Result<Vec<Option<Crop>>, PhotographReadError> {
    views
        .par_iter()
        .zip(keypoints)
        .zip(regions)
        .zip(angles)
        .map(|(((view, &keypoint), regions), angle)| {
            let Some(angle_deg) = *angle else {
                return Ok(None);
            };
            let mut regions = regions.lock().unwrap_or_else(PoisonError::into_inner);
            render_crop(
                grid,
                view,
                keypoint,
                &mut regions,
                angle_deg,
                keep_stored,
                progress,
            )
            .map(Some)
        })
        .collect()
}

fn render_crop(
    grid: &CropGrid,
    view: &ProjectedImage<'_>,
    keypoint: Option<[f64; 2]>,
    regions: &mut ViewRegions<'_>,
    angle_deg: f64,
    keep_stored: bool,
    progress: &Progress<'_>,
) -> Result<Crop, PhotographReadError> {
    let side = grid.side();
    // The read square as this view sees it: slid onto its keypoint. The
    // slide moves the centre alone, so the crop keeps the grid's axes,
    // spacing and size.
    let patch = grid
        .crop_patch()
        .seen_at_keypoint(view.camera, view.cam_from_world, keypoint);
    let slide = patch.center.coords - grid.plane.point;
    let sampler =
        SamplerChoice::per_view().for_patch_frame(&patch, view.camera, view.cam_from_world, side);
    let mut map = WarpMap::from_patch(&patch, view.camera, view.cam_from_world, side);
    let tile = render_source_tile(regions, &mut map, sampler, progress)?;
    let n = side as usize * side as usize;
    let channels = tile.channels() as usize;
    let data = tile.data();
    // The grey conversion reads interleaved RGB; a grey photograph gives its one
    // channel to all three, and an alpha channel carries no texture.
    let mut rgb = Vec::with_capacity(3 * n);
    for k in 0..n {
        let at = k * channels;
        if channels >= 3 {
            rgb.extend_from_slice(&data[at..at + 3]);
        } else {
            rgb.extend_from_slice(&[data[at]; 3]);
        }
    }
    let mut image = matcher_gray_from_rgb(side, side, &rgb)
        .expect("a grid has at least one sample a side, and rgb three bytes per sample");
    let valid: Vec<bool> = (0..side)
        .flat_map(|row| (0..side).map(move |col| (col, row)))
        .map(|(col, row)| map.is_valid(col, row))
        .collect();
    let on = valid.iter().filter(|&&v| v).count();
    let stored = if keep_stored {
        let positions: Vec<Option<[f32; 2]>> = (0..side)
            .flat_map(|row| (0..side).map(move |col| (col, row)))
            .map(|(col, row)| {
                map.is_valid(col, row).then(|| {
                    let (x, y) = map.source_xy(col, row);
                    [x, y]
                })
            })
            .collect();
        let jacobian = patch_grid_jacobian(&patch, view.camera, view.cam_from_world, side as usize);
        let clipped = source_clipped_samples(view.source, &positions, jacobian, progress)?;
        Some(StoredCrop {
            rgb: rgb.as_chunks::<3>().0.to_vec(),
            positions,
            clipped,
            scale: jacobian.map_or(f32::NAN, |j| {
                (j[0][0] * j[1][1] - j[0][1] * j[1][0]).abs().sqrt() as f32
            }),
        })
    } else {
        None
    };
    // Off the photograph the render holds nothing; filling it with the mean
    // leaves no false edge between the photograph and its outside.
    if on < n {
        // Each row summed and then the row sums, in `f32`: over a crop of at
        // most 1,024 samples a side the rounding is bounded by about
        // `(rows + columns) · 2⁻²⁴` of the sum, `1.2 · 10⁻⁴`, and the fill only
        // has to be near the crop's grey.
        let mean = if on == 0 {
            0.5
        } else {
            let row = side as usize;
            let sum: f32 = image
                .data()
                .chunks_exact(row)
                .zip(valid.chunks_exact(row))
                .map(|(grey, ok)| {
                    grey.iter()
                        .zip(ok)
                        .filter(|(_, &v)| v)
                        .map(|(&g, _)| g)
                        .sum::<f32>()
                })
                .sum();
            sum / on as f32
        };
        for (g, &v) in image.data_mut().iter_mut().zip(&valid) {
            if !v {
                *g = mean;
            }
        }
    }
    Ok(Crop {
        image,
        valid,
        centre: view.cam_from_world.inverse_translation_origin().coords - slide,
        angle_deg,
        stored,
    })
}

#[cfg(test)]
mod tests;
