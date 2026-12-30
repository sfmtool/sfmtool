// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch surface the masked-plane normal measures: its last plane read
//! once more against every `in` view, the cells of that reading made into a
//! surface, and the surface written as one point's rows of a measured patch
//! surface (`.sfmr` version 18).
//!
//! `specs/core/bench/masked-plane-normal.md` § "The measured patch surface" is
//! the design. In order:
//!
//! - **Included cells** ([`SurfaceCells::cell_surface`]). The mask (member
//!   cells connected to the centre and the unknown cells they enclose), the
//!   enclosed unknown cells' heights filled from their neighbours, then grown
//!   by every member or off cell 4-adjacent to an included cell whose height
//!   step from it is within the continuity bound.
//! - **Noise-aware heights.** Each included cell with a measured height is
//!   shrunk toward a robust plane fitted to the other included measured cells
//!   around it: onto the plane within [`SHRINK_SIGMAS`] σ, and by the
//!   non-negative garrote beyond. The included cells with no measured height
//!   take their neighbours' heights.
//! - **Enclosed regions.** A region of excluded cells that the included cells
//!   enclose is included with heights filled from its neighbours, unless a
//!   cell in it is strong evidence of an occluder.
//! - **The frame** ([`SurfaceCells::centre_plane`],
//!   [`SurfaceCells::centre_normal`]). A robust plane fitted to the included
//!   measured cells near the centre gives the height the texels are zeroed
//!   on, and the surface's normal there. The caller turns the patch to that
//!   normal where the plane's slope is significant against its noise; where
//!   it is not, the patch keeps the masked fit's answer and the slope is
//!   taken out of every cell height, so the surface's plane at the centre
//!   lies flat in that frame.
//! - **Texels** ([`SurfaceCells::heights`]). Each texel of the final frame is
//!   followed onto the cell surface, its height taken along the frame's
//!   normal, less the centre plane's height, with what the centre texels
//!   still hold taken out by a smooth bump so that they read `0`. A height
//!   outside the codes' range excludes the texel. These are the measured
//!   texels; the same is read on the cells extended by every cell with a
//!   measured height ([`SurfaceCells::extended`]).
//! - **Membership** ([`SurfaceCells::rows`], in `membership`). The texels are
//!   decided again by whether the views agree there (by the colour test's
//!   flags at a point read by colour, and by the views' shared structure
//!   otherwise), at the measured texels'
//!   heights and the extended cells' or a membrane fill elsewhere: the
//!   largest piece of them, which must hold or surround the centre, with
//!   one-texel links cut and small holes filled.
//! - **Visibility.** An observation's bit is set at an included texel that
//!   projects inside its photograph, that the stored surface does not hide
//!   from its camera, and that the third rule does not clear: for a view of
//!   an image the colour model calibrates, the colour test of clearing
//!   inconsistent colour flags the texel; for any other view, the view's
//!   measured shift is strong evidence against the surface. The stored
//!   bitmap's reference observation, the reading's reference view, a view
//!   the colour test flags over the limit and a view left out of the fit
//!   are judged on the first two alone.
//!
//! Every quantity is `f64`, as the masked fit's per-cell quantities are: a
//! point has a few hundred cells and `R²` texels, so the precision costs
//! nothing measurable, and the heights end as 8-bit codes whose step is far
//! coarser than either float's rounding.

use nalgebra::Vector3;

use sfmtool_sfmr_format::{
    centre_texels, decode_patch_height, encode_patch_height, PATCH_HEIGHT_EXCLUDED,
};

use super::cells::{components, quad, rank, Analysis, CellGrid};
use super::colour::FlaggedViewPolicy;
use super::common_plane::CommonPlane;
use super::report::MaskedPlaneCellClass as Class;
use super::{MAX_CHI2, OVERLAP};
use crate::bench::normal::NormalError;
use crate::camera::sampler::RegionPool;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::data::{surface_seen_texels, texel_world, PatchSurfaceHeights};
use crate::reconstruction::inconsistent_colour::{
    ClearInconsistentColourError, ColourTest, SurfaceFlags, SurfaceView,
};

mod membership;

pub(crate) use membership::{ObservedImage, RowsColour};

/// How many of its σ a measured cell height may lie from its local plane and
/// still be taken onto that plane. Beyond it the height keeps its distance
/// less the non-negative garrote's shrink, `d · (1 − (κσ / d)²)`, which is
/// continuous at the bar and close to `d` for relief well past the noise.
/// A first choice, not tuned.
pub(crate) const SHRINK_SIGMAS: f64 = 2.0;

/// The σ of the Gaussian, in patch half-extents, that weights the other
/// included cells in a cell's local plane. A first choice, not tuned.
pub(crate) const LOCAL_PLANE_SIGMA: f64 = 0.5;

/// The σ of the Gaussian, in patch half-extents, that weights the included
/// cells in the plane fitted for the surface's normal and height at the
/// centre: about the scale of the readings' window. A first choice, not
/// tuned.
pub(crate) const CENTRE_PLANE_SIGMA: f64 = 0.5;

/// The significance the centre plane's slope must exceed for the patch to be
/// turned to the plane's normal: the χ² of two degrees of freedom that a
/// slope of pure noise stays under with probability 99.73%, the coverage of
/// three σ in one dimension. The conventional 3σ, not tuned.
pub(crate) const CENTRE_SLOPE_SIGNIFICANCE: f64 = 11.83;

/// How many σ from its filled height a cell of an enclosed excluded region,
/// off the plane and measured in at least [`OCCLUDER_MIN_VIEWS`] views, must
/// lie to keep the region excluded as an occluder. A first choice, not tuned.
pub(crate) const OCCLUDER_SIGMAS: f64 = 5.0;

/// The views besides the reference that must have measured a cell's shift
/// for it to count as evidence of an occluder.
pub(crate) const OCCLUDER_MIN_VIEWS: usize = 2;

/// How many σ of the two heights' combined noise the continuity bound allows
/// a height step between neighbouring cells, beyond its geometric part. A
/// first choice, not tuned.
pub(crate) const CONTINUITY_SIGMAS: f64 = 2.0;

/// The widest view angle from the plane's normal, degrees, that the
/// continuity bound's geometric part is read at: the bound is the cell
/// stride times the cotangent of the widest rendered view's angle, capped
/// here so a grazing view does not make it zero.
pub(crate) const CONTINUITY_MAX_ANGLE_DEG: f64 = 85.0;

/// How many times [`MAX_CHI2`] a view's χ² per
/// degree of freedom against a cell's height must exceed for its measured
/// shift there to be strong evidence that it does not see the surface. A
/// first choice, not tuned.
pub(crate) const STRONGLY_AGAINST_FACTOR: f64 = 4.0;

/// Huber's constant, in σ, of the robust plane fits (the tilt fit's).
const HUBER: f64 = 2.0;

/// The robust plane fits' reweighting passes (the tilt fit's).
const HUBER_ITERATIONS: usize = 5;

/// The least σ, in half-extents, a cell height is weighted by, so that no
/// weight is infinite.
const SIGMA_FLOOR: f64 = 1e-3;

/// The steps of the fixed-point search that follows a texel onto the cell
/// surface.
const TEXEL_ITERATIONS: usize = 4;

/// The masked fit's last plane, read against every `in` view.
pub(crate) struct SurfaceCells {
    pub(super) grid: CellGrid,
    pub(super) plane: CommonPlane,
    /// The largest angle between the plane's normal and a rendered view's
    /// line of sight, degrees.
    pub(super) max_angle_deg: f64,
    /// The image of the reading's reference view, which the cells are cut
    /// from.
    pub(super) reference_image: u32,
    /// The image of each of the analysis's per-view entries: the views read
    /// against the reference.
    pub(super) slot_images: Vec<u32>,
    pub(super) analysis: Analysis,
}

/// The cells made into a surface: which are included, at what height.
pub(crate) struct CellSurface {
    included: Vec<bool>,
    /// Half-extents along the read plane's normal; finite where included.
    height: Vec<f64>,
}

/// The surface's plane at the patch centre.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CentrePlane {
    /// Its unit normal, facing as the read plane's.
    pub(crate) normal: Vector3<f64>,
    /// Its height at the patch centre, half-extents along the read plane's
    /// normal.
    height: f64,
    /// Its slope `[b, c]`: the height's change per half-extent along the
    /// read plane's x and y axes.
    slope: [f64; 2],
    /// How far the slope is from flat against its noise: `sᵀ C⁻¹ s`, `C`
    /// the slope's covariance scaled by [`OVERLAP`] and by the fit's χ² per
    /// degree of freedom where that is over 1; infinite where `C` is
    /// singular.
    significance: f64,
}

/// Why a point gets no measured surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NoSurface {
    /// The masked fit fitted no round, or the reference does not see its
    /// plane, so there are no cells to read.
    CellsNotRead,
    /// No centre texel is included.
    CentreExcluded,
    /// No texel is included.
    NothingIncluded,
    /// The largest piece of the texels kept by membership, once its thin
    /// links are cut, lies to one side of the patch centre: it neither holds a
    /// centre texel nor surrounds the centre.
    CentreNotSurrounded,
    /// The masked fit ended with too few member cells, so its plane is not
    /// one the cells were fitted to, and none is read.
    TooFewCells,
}

/// The surface's heights in one frame, as the visibility bits read them.
pub(crate) struct SurfaceHeights {
    /// The frame the codes are stated in.
    patch_frame: OrientedPatch,
    /// Texels a side.
    r: usize,
    /// `R²` codes, in texel order `y · R + x`.
    codes: Vec<i8>,
    /// Each included texel's place in the world.
    world: Vec<Vector3<f64>>,
    /// Each included texel's nearest cell.
    cell: Vec<usize>,
}

/// One point's measured surface.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MeasuredRows {
    /// `R²` codes, in texel order `y · R + x`.
    pub(crate) codes: Vec<i8>,
    /// Per image of the point's observations, its `R²` visibility bits.
    pub(crate) bits: Vec<(u32, Vec<bool>)>,
}

impl MeasuredRows {
    /// The included texels.
    pub(crate) fn included(&self) -> usize {
        self.codes
            .iter()
            .filter(|&&c| c != PATCH_HEIGHT_EXCLUDED)
            .count()
    }
}

/// A plane `h = a + b·x + c·y` fitted to `[x, y, h, σ, w]` cells by weighted
/// least squares with weight `w / σ²`, reweighted [`HUBER_ITERATIONS`] times
/// by Huber's rule at [`HUBER`] σ on each cell's residual. With fewer than
/// three cells or a singular fit, the weighted mean as a flat plane, and
/// `false` beside it; `None` with no cell of positive weight.
fn robust_plane(cells: &[[f64; 5]]) -> Option<([f64; 3], bool)> {
    let mut robust = vec![1.0; cells.len()];
    let mut solution = None;
    for pass in 0..=HUBER_ITERATIONS {
        let mut m = nalgebra::Matrix3::<f64>::zeros();
        let mut b = Vector3::<f64>::zeros();
        let (mut sw, mut swh) = (0.0, 0.0);
        for (c, r) in cells.iter().zip(&robust) {
            let w = c[4] * r / (c[3] * c[3]);
            let f = Vector3::new(1.0, c[0], c[1]);
            m += f * f.transpose() * w;
            b += f * (w * c[2]);
            sw += w;
            swh += w * c[2];
        }
        let fitted = if cells.len() >= 3 {
            m.try_inverse()
                .map(|inv| inv * b)
                .filter(|s| s.iter().all(|v| v.is_finite()))
                .map(|s| [s[0], s[1], s[2]])
        } else {
            None
        };
        let full = fitted.is_some();
        let Some(f) = fitted.or_else(|| (sw > 0.0).then(|| [swh / sw, 0.0, 0.0])) else {
            return solution;
        };
        solution = Some((f, full));
        if pass == HUBER_ITERATIONS {
            break;
        }
        for (c, r) in cells.iter().zip(robust.iter_mut()) {
            let z = (c[2] - f[0] - f[1] * c[0] - f[2] * c[1]).abs() / c[3];
            *r = if z <= HUBER { 1.0 } else { HUBER / z };
        }
    }
    solution
}

/// The 4-neighbours of cell `k` of a `g × g` grid.
fn neighbours(k: usize, g: usize) -> impl Iterator<Item = usize> {
    let (r, c) = (k / g, k % g);
    [
        (r > 0).then(|| k - g),
        (r + 1 < g).then(|| k + g),
        (c > 0).then(|| k - 1),
        (c + 1 < g).then(|| k + 1),
    ]
    .into_iter()
    .flatten()
}

/// Whether cell `k` of a `g × g` grid lies on its edge.
fn on_edge(k: usize, g: usize) -> bool {
    let (r, c) = (k / g, k % g);
    r == 0 || c == 0 || r + 1 == g || c + 1 == g
}

/// Fill the `targets` from their included neighbours by repeated averaging,
/// at most `4 · g` passes; a target never reached is left `NaN`.
fn fill_from_neighbours(included: &[bool], height: &mut [f64], targets: &[usize], g: usize) {
    for &k in targets {
        height[k] = f64::NAN;
    }
    for _ in 0..(4 * g) {
        let next: Vec<f64> = targets
            .iter()
            .map(|&k| {
                let (sum, count) = neighbours(k, g)
                    .filter(|&q| included[q] && height[q].is_finite())
                    .fold((0.0, 0usize), |(s, c), q| (s + height[q], c + 1));
                if count > 0 {
                    sum / count as f64
                } else {
                    height[k]
                }
            })
            .collect();
        let mut changed = false;
        for (&k, h) in targets.iter().zip(next) {
            if h.is_finite() && (!height[k].is_finite() || (h - height[k]).abs() > 1e-9) {
                changed = true;
            }
            height[k] = h;
        }
        if !changed {
            break;
        }
    }
}

impl SurfaceCells {
    /// Whether cell `k` carries a measured height: a member or off cell with
    /// a finite one.
    fn measured(&self, k: usize) -> bool {
        let a = &self.analysis;
        matches!(a.classes[k], Class::Member | Class::Off) && a.height[k].is_finite()
    }

    /// Cell `k`'s height σ, half-extents, at least [`SIGMA_FLOOR`]; the
    /// floor where it has none.
    fn sigma(&self, k: usize) -> f64 {
        let s = self.analysis.sigma[k];
        if s.is_finite() {
            s.max(SIGMA_FLOOR)
        } else {
            SIGMA_FLOOR
        }
    }

    /// The views besides the reference that measured cell `k`'s shift with
    /// information along at least one direction.
    fn views_measuring(&self, k: usize) -> usize {
        let a = &self.analysis;
        (0..a.ok.len())
            .filter(|&s| a.ok[s][k] && rank(a.information[s][k]) > 0)
            .count()
    }

    /// The cells made into a surface (see the module's documentation). A
    /// cancel, looked for at every cell and every region, leaves a surface that
    /// means nothing.
    pub(crate) fn cell_surface(&self, progress: &Progress<'_>) -> CellSurface {
        let a = &self.analysis;
        let g = self.grid.per_side;
        let n = self.grid.cells();
        let mut included = a.mask.clone();
        let mut height: Vec<f64> = (0..n)
            .map(|k| {
                if included[k] && self.measured(k) {
                    a.height[k]
                } else {
                    f64::NAN
                }
            })
            .collect();
        // The mask's enclosed unknown cells take their neighbours' heights.
        let to_fill: Vec<usize> = (0..n)
            .filter(|&k| included[k] && !height[k].is_finite())
            .collect();
        fill_from_neighbours(&included, &mut height, &to_fill, g);
        for &k in &to_fill {
            if !height[k].is_finite() {
                included[k] = false;
            }
        }

        // Grown by continuity: a measured cell joins where its step from an
        // included neighbour is one every view still sees face-on, or within
        // the two heights' noise.
        let stride = self.grid.stride as f64 * self.grid.spacing / self.grid.half_extent;
        let angle = self
            .max_angle_deg
            .clamp(1.0, CONTINUITY_MAX_ANGLE_DEG)
            .to_radians();
        let bound = stride / angle.tan();
        let noise = |k: usize| {
            let s = a.sigma[k];
            if s.is_finite() {
                s
            } else {
                0.0
            }
        };
        let mut stack: Vec<usize> = (0..n).filter(|&k| included[k]).collect();
        while let Some(k) = stack.pop() {
            for q in neighbours(k, g) {
                if included[q] || !self.measured(q) {
                    continue;
                }
                let step = (a.height[q] - height[k]).abs();
                if step <= bound + CONTINUITY_SIGMAS * noise(k).hypot(noise(q)) {
                    included[q] = true;
                    height[q] = a.height[q];
                    stack.push(q);
                }
            }
        }

        // Noise-aware heights: each included measured cell shrunk toward the
        // plane of the other included measured cells around it.
        let measured_included: Vec<usize> = (0..n)
            .filter(|&k| included[k] && self.measured(k))
            .collect();
        let at: Vec<[f64; 2]> = (0..n).map(|k| self.grid.centre_half_extents(k)).collect();
        let raw = height.clone();
        let reach = (3.0 * LOCAL_PLANE_SIGMA).powi(2);
        for &k in &measured_included {
            // Each cell reads every other.
            if progress.is_cancelled() {
                break;
            }
            let cells: Vec<[f64; 5]> = measured_included
                .iter()
                .filter(|&&j| j != k)
                .filter_map(|&j| {
                    let (dx, dy) = (at[j][0] - at[k][0], at[j][1] - at[k][1]);
                    let r2 = dx * dx + dy * dy;
                    (r2 <= reach).then(|| {
                        [
                            dx,
                            dy,
                            raw[j],
                            self.sigma(j),
                            (-r2 / (2.0 * LOCAL_PLANE_SIGMA * LOCAL_PLANE_SIGMA)).exp(),
                        ]
                    })
                })
                .collect();
            // With no neighbour, the read plane (height 0) is the local one.
            let p = robust_plane(&cells).map_or(0.0, |(f, _)| f[0]);
            let d = raw[k] - p;
            let t = SHRINK_SIGMAS * noise(k);
            height[k] = if d.abs() <= t {
                p
            } else {
                p + d * (1.0 - (t / d).powi(2))
            };
        }
        let unmeasured: Vec<usize> = (0..n)
            .filter(|&k| included[k] && !self.measured(k))
            .collect();
        fill_from_neighbours(&included, &mut height, &unmeasured, g);
        for &k in &unmeasured {
            if !height[k].is_finite() {
                included[k] = false;
            }
        }

        // Enclosed excluded regions included with filled heights, unless one
        // holds strong evidence of an occluder.
        let outside: Vec<bool> = included.iter().map(|i| !i).collect();
        let label = components(&outside, g);
        let mut regions: Vec<Vec<usize>> = Vec::new();
        for (k, &l) in label.iter().enumerate() {
            if l == 0 {
                continue;
            }
            if regions.len() < l {
                regions.resize_with(l, Vec::new);
            }
            regions[l - 1].push(k);
        }
        let base = included.clone();
        for members in regions {
            if progress.is_cancelled() {
                break;
            }
            if members.iter().any(|&k| on_edge(k, g)) {
                continue;
            }
            let mut with = base.clone();
            for &k in &members {
                with[k] = true;
            }
            let mut filled = height.clone();
            fill_from_neighbours(&with, &mut filled, &members, g);
            if members.iter().any(|&k| !filled[k].is_finite()) {
                continue;
            }
            let occluder = members.iter().any(|&k| {
                a.classes[k] == Class::Off
                    && a.height[k].is_finite()
                    && self.views_measuring(k) >= OCCLUDER_MIN_VIEWS
                    && (a.height[k] - filled[k]).abs() > OCCLUDER_SIGMAS * self.sigma(k)
            });
            if occluder {
                continue;
            }
            for &k in &members {
                included[k] = true;
                height[k] = filled[k];
            }
        }
        CellSurface { included, height }
    }

    /// `surface` with every other cell that carries a measured height
    /// added at that height: the cell surface as far as the cells measured
    /// it, which the heights of texels regained by agreement are read from.
    pub(crate) fn extended(&self, surface: &CellSurface) -> CellSurface {
        let mut out = CellSurface {
            included: surface.included.clone(),
            height: surface.height.clone(),
        };
        for k in 0..self.grid.cells() {
            if !out.included[k] && self.measured(k) {
                out.included[k] = true;
                out.height[k] = self.analysis.height[k];
            }
        }
        out
    }

    /// The surface's plane at the centre: a plane fitted to the included
    /// measured cells within three [`CENTRE_PLANE_SIGMA`] of the centre,
    /// weighted by a Gaussian of that σ and each height's inverse variance,
    /// with Huber's reweighting, and its slope's significance. `None` with
    /// fewer than four such cells or a singular fit.
    pub(crate) fn centre_plane(&self, surface: &CellSurface) -> Option<CentrePlane> {
        let sigma = CENTRE_PLANE_SIGMA;
        let cells: Vec<[f64; 5]> = (0..self.grid.cells())
            .filter(|&k| surface.included[k] && self.measured(k) && surface.height[k].is_finite())
            .filter_map(|k| {
                let [x, y] = self.grid.centre_half_extents(k);
                let r2 = x * x + y * y;
                (r2 <= (3.0 * sigma).powi(2)).then(|| {
                    [
                        x,
                        y,
                        surface.height[k],
                        self.sigma(k),
                        (-r2 / (2.0 * sigma * sigma)).exp(),
                    ]
                })
            })
            .collect();
        if cells.len() < 4 {
            return None;
        }
        let (f, full) = robust_plane(&cells)?;
        if !full {
            return None;
        }
        // The slope's covariance: the inverse of the normal matrix at the
        // fit's final weights, scaled by the overlap and by χ² per degree of
        // freedom where the cells scatter more than their σ says.
        let mut normal_matrix = nalgebra::Matrix3::<f64>::zeros();
        let mut chi2 = 0.0;
        for c in &cells {
            let residual = c[2] - f[0] - f[1] * c[0] - f[2] * c[1];
            let z = residual.abs() / c[3];
            let robust = if z <= HUBER { 1.0 } else { HUBER / z };
            let w = c[4] * robust / (c[3] * c[3]);
            let row = Vector3::new(1.0, c[0], c[1]);
            normal_matrix += row * row.transpose() * w;
            chi2 += w * residual * residual;
        }
        let dof = (cells.len() - 3) as f64;
        let inflation = OVERLAP * (chi2 / dof).max(1.0);
        let [b, c] = [f[1], f[2]];
        let significance = normal_matrix
            .try_inverse()
            .and_then(|inverse| {
                let (cbb, cbc, ccc) = (inverse[(1, 1)], inverse[(1, 2)], inverse[(2, 2)]);
                let det = cbb * ccc - cbc * cbc;
                (det > 0.0)
                    .then(|| (b * b * ccc - 2.0 * b * c * cbc + c * c * cbb) / (det * inflation))
            })
            .unwrap_or(f64::INFINITY);
        let p = &self.plane;
        Some(CentrePlane {
            normal: (p.normal - p.x_axis * b - p.y_axis * c).normalize(),
            height: f[0],
            slope: [b, c],
            significance,
        })
    }

    /// The normal the patch is turned to at the centre: `centre`'s, where
    /// its slope's significance is over [`CENTRE_SLOPE_SIGNIFICANCE`].
    /// Otherwise `None`, the patch keeping the masked fit's answer, and the
    /// slope is taken out of every height of `surface`, so that its plane at
    /// the centre lies flat in the read plane, whose normal is that answer;
    /// its height at the centre stays. `None`, and `surface` as it was, with
    /// no `centre`.
    pub(crate) fn centre_normal(
        &self,
        surface: &mut CellSurface,
        centre: Option<CentrePlane>,
    ) -> Option<Vector3<f64>> {
        let plane = centre?;
        if plane.significance > CENTRE_SLOPE_SIGNIFICANCE {
            return Some(plane.normal);
        }
        let [b, c] = plane.slope;
        for (k, height) in surface.height.iter_mut().enumerate() {
            if height.is_finite() {
                let [x, y] = self.grid.centre_half_extents(k);
                *height -= b * x + c * y;
            }
        }
        None
    }

    /// The index along one axis of the cell grid of grid coordinate `v`
    /// (samples from the read square's centre), fractional.
    fn cell_coordinate(&self, v: f64) -> f64 {
        let gr = &self.grid;
        (v + gr.side as f64 / 2.0 - gr.cell as f64 / 2.0) / gr.stride as f64
    }

    /// The nearest cell to grid point `gx`, `gy`, `None` beyond half a stride
    /// outside the cell grid.
    fn nearest_cell(&self, gx: f64, gy: f64) -> Option<usize> {
        let last = (self.grid.per_side - 1) as f64;
        let index = |v: f64| {
            let i = self.cell_coordinate(v);
            (-0.5..=last + 0.5)
                .contains(&i)
                .then(|| i.round().clamp(0.0, last) as usize)
        };
        Some(index(gy)? * self.grid.per_side + index(gx)?)
    }

    /// The surface's height at grid point `gx`, `gy`, half-extents along the
    /// read plane's normal (bilinear over the included cell centres), and
    /// the nearest cell; `None` where the nearest cell is not included.
    fn height_at(&self, surface: &CellSurface, gx: f64, gy: f64) -> Option<(f64, usize)> {
        let nearest = self.nearest_cell(gx, gy)?;
        if !surface.included[nearest] {
            return None;
        }
        let g = self.grid.per_side;
        let last = (g - 1) as f64;
        let (fx, fy) = (
            self.cell_coordinate(gx).clamp(0.0, last),
            self.cell_coordinate(gy).clamp(0.0, last),
        );
        let (x0, y0) = (
            (fx.floor() as usize).min(g.saturating_sub(2)),
            (fy.floor() as usize).min(g.saturating_sub(2)),
        );
        let (wx, wy) = (fx - x0 as f64, fy - y0 as f64);
        let (mut sum, mut weight) = (0.0, 0.0);
        for (dy, ky) in [(0, 1.0 - wy), (1, wy)] {
            for (dx, kx) in [(0, 1.0 - wx), (1, wx)] {
                let (cx, cy) = (x0 + dx, y0 + dy);
                if cx >= g || cy >= g {
                    continue;
                }
                let k = cy * g + cx;
                if surface.included[k] {
                    sum += kx * ky * surface.height[k];
                    weight += kx * ky;
                }
            }
        }
        if weight <= 0.0 {
            return Some((surface.height[nearest], nearest));
        }
        Some((sum / weight, nearest))
    }

    /// Whether the read view `slot` measured a shift at cell `k` whose
    /// whitened residual from the cell's height has a χ² per degree of
    /// freedom over [`STRONGLY_AGAINST_FACTOR`] times [`MAX_CHI2`]. A cell the
    /// view found no match at is no evidence.
    fn strongly_against(&self, surface: &CellSurface, slot: usize, k: usize) -> bool {
        let a = &self.analysis;
        if !a.ok[slot][k] || !surface.height[k].is_finite() {
            return false;
        }
        let w = a.information[slot][k];
        let dof = rank(w);
        if dof == 0 {
            return false;
        }
        let b = a.parallax[slot][k];
        let h = surface.height[k] * self.grid.half_extent;
        let e = a.residual[slot][k];
        let r = [e[0] - h * b[0], e[1] - h * b[1]];
        let chi = quad(r, w, r) / (a.scale * a.scale);
        chi / dof as f64 > STRONGLY_AGAINST_FACTOR * MAX_CHI2
    }

    /// The surface's height codes in `patch_frame` at resolution `r`, zeroed on
    /// `centre`, the surface's plane at the centre where it was fitted, and
    /// on the centre texels' mean where it was not.
    pub(crate) fn heights(
        &self,
        surface: &CellSurface,
        centre: Option<CentrePlane>,
        patch_frame: &OrientedPatch,
        r: usize,
    ) -> Result<SurfaceHeights, NoSurface> {
        let c = patch_frame.center.coords;
        let (u, v) = (patch_frame.u_axis, patch_frame.v_axis);
        let nf = patch_frame.normal();
        let e = patch_frame.half_extent[0];
        let er = self.grid.half_extent;
        let np = self.plane.normal;
        let texels = r * r;
        let texel_st = |i: usize| {
            let (x, y) = (i % r, i / r);
            (
                (2 * x + 1) as f64 / r as f64 - 1.0,
                1.0 - (2 * y + 1) as f64 / r as f64,
            )
        };
        // Each texel followed onto the cell surface, so that its place in the
        // frame is the surface point's: its height along the frame's normal,
        // its place in the world and its nearest cell.
        let mut h = vec![f64::NAN; texels];
        let mut world = vec![Vector3::zeros(); texels];
        let mut cell = vec![0usize; texels];
        for i in 0..texels {
            let (s, t) = texel_st(i);
            let mut q = c + (u * s + v * t) * e;
            let mut found = None;
            for _ in 0..TEXEL_ITERATIONS {
                let g = self.plane.grid(q);
                let Some((hh, k)) = self.height_at(surface, g[0], g[1]) else {
                    found = None;
                    break;
                };
                let sp = self.plane.world(g) + np * (hh * er);
                let ds = (sp - c).dot(&u) / e - s;
                let dt = (sp - c).dot(&v) / e - t;
                q -= (u * ds + v * dt) * e;
                found = Some((sp, k));
            }
            if let Some((sp, k)) = found {
                h[i] = (sp - c).dot(&nf) / e;
                world[i] = sp;
                cell[i] = k;
            }
        }
        let centre_texels: Vec<usize> = centre_texels(r)
            .into_iter()
            .map(|(y, x)| y * r + x)
            .collect();
        let no_centre = |h: &dyn Fn(usize) -> bool| {
            if (0..texels).any(h) {
                NoSurface::CentreExcluded
            } else {
                NoSurface::NothingIncluded
            }
        };
        let centre_h: Vec<f64> = centre_texels
            .iter()
            .map(|&i| h[i])
            .filter(|v| v.is_finite())
            .collect();
        if centre_h.is_empty() {
            return Err(no_centre(&|i| h[i].is_finite()));
        }
        let mean = centre_h.iter().sum::<f64>() / centre_h.len() as f64;
        // The zero: the centre plane's height at the patch centre, along the
        // final frame's normal; the centre texels' mean where it was not
        // fitted.
        let zero = centre.map_or(mean, |p| {
            (self.plane.point + np * (p.height * er) - c).dot(&nf) / e
        });
        // What the centre texels still hold, `mean − zero`, is taken out by a
        // Gaussian bump one cell stride wide (at least a texel) scaled to 1
        // over the centre texels, so they read 0 with no step around them.
        let width = (self.grid.stride as f64 * self.grid.spacing / er).max(2.0 / r as f64);
        let bump = |i: usize| {
            let (s, t) = texel_st(i);
            (-(s * s + t * t) / (2.0 * width * width)).exp()
        };
        let offset = mean - zero;
        let bump_at_centre = centre_texels
            .iter()
            .filter(|&&i| h[i].is_finite())
            .map(|&i| bump(i))
            .sum::<f64>()
            / centre_h.len() as f64;
        let mut codes = vec![PATCH_HEIGHT_EXCLUDED; texels];
        for i in 0..texels {
            if !h[i].is_finite() {
                continue;
            }
            let stored = h[i] - zero - offset * bump(i) / bump_at_centre;
            // A height the codes cannot hold leaves the texel excluded.
            if let Ok(code) = encode_patch_height(stored) {
                codes[i] = code;
                world[i] += nf * ((stored - h[i]) * e);
            }
        }
        if !centre_texels
            .iter()
            .any(|&i| codes[i] != PATCH_HEIGHT_EXCLUDED)
        {
            return Err(no_centre(&|i| codes[i] != PATCH_HEIGHT_EXCLUDED));
        }
        Ok(SurfaceHeights {
            patch_frame: patch_frame.clone(),
            r,
            codes,
            world,
            cell,
        })
    }

    /// The point's rows: `heights`' codes, and the visibility bits of each
    /// image of `observations`, which holds each image of the point's
    /// observations once with whether it is the image of the stored bitmap's
    /// reference observation. `views` holds one view per image of the
    /// reconstruction, and `colour` the texels the colour test flags in each
    /// observation's view ([`Self::colour_flags`]), `None` for a view it does
    /// not judge; an observation past `colour` is one it does not judge.
    ///
    /// An observation's bit is set at an included texel that projects inside
    /// its photograph and that the stored surface does not hide from its
    /// camera ([`Self::seen_row`]), and where the third rule does not clear
    /// it. For a view the colour test judges the third rule is that test: the
    /// bit is cleared where it flags the texel. For any other view it is the
    /// cell shift: the bit is cleared where the view's measured shift at the
    /// texel's cell is strong evidence against the surface. The stored
    /// bitmap's reference observation and the reading's reference view are
    /// judged on the geometry alone, whichever rule is the third for them.
    pub(crate) fn bits(
        &self,
        surface: &CellSurface,
        heights: SurfaceHeights,
        observations: &[(u32, bool)],
        views: &[ProjectedImage<'_>],
        colour: &[Option<Vec<bool>>],
    ) -> MeasuredRows {
        let seen = Self::seen_rows(&heights, observations.iter().map(|o| o.0), views);
        let bits = observations
            .iter()
            .zip(seen)
            .enumerate()
            .map(|(k, (&(image, exempt), seen))| {
                let exempt = exempt || image == self.reference_image;
                let flags = colour.get(k).and_then(Option::as_ref);
                let slot = (!exempt && flags.is_none())
                    .then(|| self.slot_images.iter().position(|&i| i == image))
                    .flatten();
                let row = seen
                    .into_iter()
                    .enumerate()
                    .map(|(i, seen)| {
                        let cleared = match (exempt, flags) {
                            (true, _) => false,
                            (false, Some(flags)) => flags[i],
                            (false, None) => slot.is_some_and(|slot| {
                                self.strongly_against(surface, slot, heights.cell[i])
                            }),
                        };
                        seen && !cleared
                    })
                    .collect();
                (image, row)
            })
            .collect();
        MeasuredRows {
            codes: heights.codes,
            bits,
        }
    }

    /// Where each of `images` sees the surface `heights`
    /// ([`Self::seen_row`]): one flag per texel. An image with no view in
    /// `views` sees nothing.
    fn seen_rows(
        heights: &SurfaceHeights,
        images: impl Iterator<Item = u32>,
        views: &[ProjectedImage<'_>],
    ) -> Vec<Vec<bool>> {
        let decoded: Vec<f64> = heights
            .codes
            .iter()
            .map(|&c| decode_patch_height(c).map_or(f64::NAN, f64::from))
            .collect();
        images
            .map(|image| match views.get(image as usize) {
                Some(view) => Self::seen_row(
                    &heights.patch_frame,
                    heights.r,
                    &decoded,
                    &heights.world,
                    view,
                ),
                None => vec![false; heights.codes.len()],
            })
            .collect()
    }

    /// The texels the colour test `test` flags in the view of each of
    /// `observations` through the surface `heights`: per observation, its
    /// flags and where it was compared, or `None` for a view the test does
    /// not judge. A view of an image in `left_out` is not read: it is not
    /// judged and gives the others no consensus.
    ///
    /// Each view is read at its keypoint through `heights`, at the texels
    /// the surface's geometry lets its camera see, in the common colour
    /// space, and flagged against the leave-one-out consensus of the other
    /// judged views, the stored bitmap's reference view among them
    /// (`ColourTest::flag_surface_views`, which `has_term` is passed to).
    /// Where the test cannot be applied to the surface, no view is judged.
    ///
    /// # Errors
    ///
    /// [`NormalError::Cancelled`] and [`NormalError::Photograph`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn colour_flags(
        test: &ColourTest,
        has_term: bool,
        heights: &SurfaceHeights,
        observations: &[ObservedImage],
        views: &[ProjectedImage<'_>],
        left_out: &[u32],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<Vec<Option<SurfaceFlags>>, NormalError> {
        let mut flags = vec![None; observations.len()];
        let Some(field) = PatchSurfaceHeights::from_codes(&heights.codes, heights.r) else {
            return Ok(flags);
        };
        let seen = Self::seen_rows(heights, observations.iter().map(|o| o.image), views);
        let mut rows: Vec<usize> = Vec::with_capacity(observations.len());
        let mut surface_views: Vec<SurfaceView<'_>> = Vec::with_capacity(observations.len());
        for (k, (o, seen)) in observations.iter().zip(seen).enumerate() {
            if left_out.contains(&o.image) {
                continue;
            }
            if let Some(view) = views.get(o.image as usize) {
                rows.push(k);
                surface_views.push(SurfaceView {
                    image: o.image,
                    view: *view,
                    keypoint: o.keypoint,
                    seen,
                });
            }
        }
        let reference = rows.iter().position(|&k| observations[k].reference);
        let flagged = match test.flag_surface_views(
            &heights.patch_frame,
            &field,
            &surface_views,
            has_term,
            reference,
            pool,
            progress,
        ) {
            Ok(flagged) => flagged,
            Err(ClearInconsistentColourError::Cancelled) => return Err(NormalError::Cancelled),
            Err(ClearInconsistentColourError::Photograph(e)) => return Err(NormalError::from(e)),
            // The test cannot be applied to this surface: no view is judged
            // by colour.
            Err(_) => return Ok(flags),
        };
        for (&k, flagged) in rows.iter().zip(flagged) {
            flags[k] = flagged;
        }
        Ok(flags)
    }

    /// The images of the views the colour test `test` flags over `policy`'s
    /// limit for a flat square on the flat square of `patch_frame`, each view of
    /// `observations` but those of `left_out` read at its keypoint as
    /// [`Self::colour_flags`] reads it through a surface. It is what a pass
    /// that measured no surface reads, so that a view that shows something
    /// else is found also where it kept the pass from measuring one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn over_limit_on_flat(
        test: &ColourTest,
        has_term: bool,
        policy: FlaggedViewPolicy,
        patch_frame: &OrientedPatch,
        observations: &[ObservedImage],
        views: &[ProjectedImage<'_>],
        left_out: &[u32],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<Vec<u32>, NormalError> {
        let r = test.resolution();
        let flat = SurfaceHeights {
            patch_frame: patch_frame.clone(),
            r,
            codes: vec![0; r * r],
            world: texel_world(patch_frame, r, &vec![0.0; r * r]),
            cell: vec![0; r * r],
        };
        let flags = Self::colour_flags(
            test,
            has_term,
            &flat,
            observations,
            views,
            left_out,
            pool,
            progress,
        )?;
        Ok(policy.over_limit_images(observations, &flags, false))
    }

    /// Where `view` sees a surface of heights `heights` (half-extents along
    /// `patch_frame`'s normal, `NaN` off the surface) whose texels lie at
    /// `world`: [`surface_seen_texels`], the rule every reader of a stored
    /// surface's geometric coverage shares.
    fn seen_row(
        patch_frame: &OrientedPatch,
        r: usize,
        decoded: &[f64],
        world: &[Vector3<f64>],
        view: &ProjectedImage<'_>,
    ) -> Vec<bool> {
        surface_seen_texels(
            patch_frame,
            r,
            decoded,
            world,
            view.camera,
            view.cam_from_world,
        )
    }
}

#[cfg(test)]
mod tests;
