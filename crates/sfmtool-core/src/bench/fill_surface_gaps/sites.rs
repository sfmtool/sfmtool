// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The sites of [`fill_surface_gaps`](super::fill_surface_gaps()): the pairs
//! of measured patches a new patch goes between, found from the stored patch
//! frames, height fields and tracks and the images' cameras and poses. No
//! photograph is read here.
//!
//! `specs/core/bench/fill-surface-gaps.md` § "Sites" is the design. All of the
//! geometry is in `f64`: a reconstruction's positions are `f64` world
//! coordinates, and the quantities compared here are differences of them a
//! few ten-thousandths of a patch half-extent in size, which an `f32` loses
//! for a patch far from the world origin.

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;
use sfmtool_sfmr_format::{decode_patch_height, PatchSurfaceColumns, PatchSurfaceStatus};

use crate::numeric::median;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::data::SfmrReconstruction;
use crate::spatial::PointCloud;

use super::{FillSurfaceGapsOptions, SiteRefusals};

/// The fewest included texels of a patch's facing third that a plane is
/// fitted to. A plane has three coefficients, and ten texels leave seven
/// residuals to estimate the fit's error from.
pub(super) const MIN_EDGE_TEXELS: usize = 10;

/// The smallest `|cos|` of the angle between a line of sight and a normal
/// that the parallax rate divides by: a view more than 78° off the normal
/// counts as one at 78°, so a grazing view does not dominate the median.
const MIN_COS: f64 = 0.2;

/// The most views the parallax rate is taken over. The rate is a median over
/// ordered pairs of views, so its cost grows with the square of their number;
/// past this many, views are taken evenly spaced through the list.
const MAX_RATE_VIEWS: usize = 32;

/// One finite point's patch as the site search reads it.
#[derive(Debug, Clone)]
pub(super) struct SurfacePatch {
    /// The patch's centre, the point's position.
    pub(super) centre: Vector3<f64>,
    /// The half-extent vector `u`.
    pub(super) u: Vector3<f64>,
    /// The half-extent vector `v`.
    pub(super) v: Vector3<f64>,
    /// The unit normal, along `u × v`.
    pub(super) normal: Vector3<f64>,
    /// The half-extent, `sqrt(|u × v|)`.
    pub(super) half_extent: f64,
    /// Whether the point holds a measured patch surface.
    pub(super) measured: bool,
}

impl SurfacePatch {
    /// The patch of a stored frame, or `None` for a point at infinity or a
    /// frame that gives no normal or is not finite.
    pub(super) fn of(
        frame: &crate::reconstruction::StoredPatchFrame,
        measured: bool,
    ) -> Option<Self> {
        if frame.w == 0.0 || !frame.has_patch_surface() {
            return None;
        }
        let centre = Vector3::from(frame.position);
        let u = Vector3::from(frame.u.map(f64::from));
        let v = Vector3::from(frame.v.map(f64::from));
        let cross = u.cross(&v);
        let area = cross.norm();
        let finite = centre.iter().chain(u.iter()).chain(v.iter());
        if !finite.into_iter().all(|c| c.is_finite()) || area <= 0.0 || !area.is_finite() {
            return None;
        }
        Some(Self {
            centre,
            u,
            v,
            normal: cross / area,
            half_extent: area.sqrt(),
            measured,
        })
    }

    /// The world position of the patch coordinates `(s, t)` at `height`
    /// half-extents along the normal.
    pub(super) fn at(&self, s: f64, t: f64, height: f64) -> Vector3<f64> {
        self.centre + self.u * s + self.v * t + self.normal * (height * self.half_extent)
    }

    /// The patch coordinates `(s, t)` of the world position `x`, projected
    /// onto the patch's plane along its normal, and its offset along the
    /// normal in scene units.
    pub(super) fn coordinates_of(&self, x: &Vector3<f64>) -> (f64, f64, f64) {
        let q = x - self.centre;
        (
            q.dot(&self.u) / self.u.norm_squared(),
            q.dot(&self.v) / self.v.norm_squared(),
            q.dot(&self.normal),
        )
    }
}

/// The patch coordinates of the centre of texel `(y, x)` of an `r × r` grid:
/// `s` grows with `x`, and row `0` is at `t = +1`.
pub(super) fn texel_coordinates(y: usize, x: usize, r: usize) -> (f64, f64) {
    let step = 2.0 / r as f64;
    ((x as f64 + 0.5) * step - 1.0, 1.0 - (y as f64 + 0.5) * step)
}

/// A place a new patch goes: between two measured patches whose surfaces
/// line up.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Site {
    /// The two patches it lies between, the lower index first.
    pub(super) neighbours: [u32; 2],
    /// Where the new patch's centre is placed.
    pub(super) centre: Vector3<f64>,
    /// The unit mean of the neighbours' normals.
    pub(super) normal: Vector3<f64>,
    /// The new patch's half-extent, the mean of the neighbours'.
    pub(super) half_extent: f64,
    /// The posed images that observe both neighbours, ascending.
    pub(super) images: Vec<u32>,
    /// How far apart the neighbours' surfaces are where they meet, as pixels
    /// of parallax.
    pub(super) gap_px: f64,
}

/// What the site search found.
#[derive(Debug, Clone, PartialEq, Default)]
pub(super) struct FoundSites {
    /// The sites, in the order the fill-ins are written: by
    /// `gap_px` ascending, then by neighbours.
    pub(super) sites: Vec<Site>,
    /// Points at infinity, which are no patch on a surface.
    pub(super) points_at_infinity: usize,
    /// Finite points with no measured patch surface.
    pub(super) unmeasured_points: usize,
    /// Pairs examined.
    pub(super) candidate_pairs: usize,
    /// Pairs refused, by reason.
    pub(super) refusals: SiteRefusals,
}

/// Why a pair is no site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refusal {
    DissimilarSize,
    TooClose,
    TooFewSharedImages,
    TooFewEdgeTexels,
    DepthEdge,
    Crease,
    Covered,
}

/// Every finite point's patch, by point index, and the counts of the points
/// the search leaves out.
pub(super) struct Patches {
    pub(super) patches: Vec<Option<SurfacePatch>>,
    points_at_infinity: usize,
    unmeasured_points: usize,
}

impl Patches {
    pub(super) fn of(recon: &SfmrReconstruction, surface: &PatchSurfaceColumns) -> Self {
        let set = &recon.point_set;
        let mut points_at_infinity = 0;
        let mut unmeasured_points = 0;
        let patches = (0..set.points.len())
            .map(|p| {
                if set.points[p].is_at_infinity() {
                    points_at_infinity += 1;
                    return None;
                }
                let measured = surface.status_of(p) == Some(PatchSurfaceStatus::Measured);
                let patch = set
                    .stored_patch_frame(p)
                    .and_then(|frame| SurfacePatch::of(&frame, measured));
                if !patch.as_ref().is_some_and(|patch| patch.measured) {
                    unmeasured_points += 1;
                }
                patch
            })
            .collect();
        Self {
            patches,
            points_at_infinity,
            unmeasured_points,
        }
    }
}

/// The posed images that observe point `p`, ascending, each once.
pub(super) fn observing_images(recon: &SfmrReconstruction, p: usize) -> Vec<u32> {
    let set = &recon.point_set;
    let images = &recon.image_set.images;
    let mut out: Vec<u32> = set.tracks[set.observation_offsets[p]..set.observation_offsets[p + 1]]
        .iter()
        .map(|o| o.image_index)
        .filter(|&i| images.get(i as usize).is_some_and(|image| image.is_posed()))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The members of both ascending lists.
pub(super) fn shared(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

/// The parallax rate at `at` for a surface with unit normal `normal`: the
/// pixels a point of the surface moves in one of `views` per scene unit the
/// surface is displaced along its normal, when the point is held on the line
/// of sight of another. The median over the ordered pairs of views, or `None`
/// where no pair gives a number.
///
/// A displacement `δ` along the normal moves the surface point seen along
/// view `i`'s line of sight by `δ / |cos θ_i|` along that line, `θ_i` the
/// angle between the line and the normal, and the rate of the pair `(i, j)`
/// is how far that moves the point's projection in view `j`, per unit `δ`. It
/// is taken by projecting the displaced point through view `j`'s own camera,
/// so it holds for any camera model. `step` is the `δ` used, in scene units.
pub(super) fn parallax_rate(
    images: &[ProjectedImage<'_>],
    views: &[u32],
    at: &Vector3<f64>,
    normal: &Vector3<f64>,
    step: f64,
) -> Option<f64> {
    let stride = views.len().div_ceil(MAX_RATE_VIEWS).max(1);
    let views: Vec<&ProjectedImage<'_>> = views
        .iter()
        .step_by(stride)
        .filter_map(|&i| images.get(i as usize))
        .collect();
    let projected: Vec<Option<[f64; 2]>> = views
        .iter()
        .map(|view| {
            view.camera
                .project_homogeneous(view.cam_from_world, *at, 1.0)
        })
        .collect();
    let mut rates = Vec::with_capacity(views.len() * views.len().saturating_sub(1));
    for (i, from) in views.iter().enumerate() {
        let eye = from.cam_from_world.inverse_translation_origin().coords;
        let Some(ray) = (at - eye).try_normalize(0.0) else {
            continue;
        };
        let moved = at + ray * (step / ray.dot(normal).abs().max(MIN_COS));
        for (j, into) in views.iter().enumerate() {
            let (true, Some(base)) = (i != j, projected[j]) else {
                continue;
            };
            let Some(pixel) = into
                .camera
                .project_homogeneous(into.cam_from_world, moved, 1.0)
            else {
                continue;
            };
            let [du, dv] = into.camera.pixel_offset(base, pixel);
            let rate = du.hypot(dv) / step;
            if rate.is_finite() {
                rates.push(rate);
            }
        }
    }
    let rate = median(&rates);
    rate.is_finite().then_some(rate)
}

/// The plane fitted to the part of a patch's measured surface that faces
/// another patch, in the frame of the midpoint between them.
struct EdgePlane {
    /// The plane's height at the midpoint, along the site's normal.
    height: f64,
    /// Its slope along the direction between the patches and across it.
    slope: [f64; 2],
    /// The sum of the variances of the two slope estimates.
    slope_variance: f64,
}

/// The least-squares plane `ζ = a + b·ξ + c·η` through the included texels of
/// the third of `patch`'s square that faces along the unit direction
/// `toward`, with `ζ` along `normal`, `ξ` along `along` and `η` along
/// `across`, all measured from `midpoint`. `None` with fewer than
/// [`MIN_EDGE_TEXELS`] such texels, or where they do not span a plane.
#[allow(clippy::too_many_arguments)]
fn edge_plane(
    patch: &SurfacePatch,
    codes: ndarray::ArrayView2<'_, i8>,
    toward: &Vector3<f64>,
    midpoint: &Vector3<f64>,
    normal: &Vector3<f64>,
    along: &Vector3<f64>,
    across: &Vector3<f64>,
) -> Option<EdgePlane> {
    let r = codes.nrows();
    // The direction to the other patch in this patch's own coordinates.
    let direction = [
        toward.dot(&patch.u) / patch.u.norm(),
        toward.dot(&patch.v) / patch.v.norm(),
    ];
    let length = direction[0].hypot(direction[1]);
    if length <= 0.0 || length.is_nan() {
        return None;
    }
    let mut points: Vec<[f64; 3]> = Vec::new();
    for y in 0..r {
        for x in 0..r {
            let Some(height) = decode_patch_height(codes[[y, x]]) else {
                continue;
            };
            let (s, t) = texel_coordinates(y, x, r);
            if (s * direction[0] + t * direction[1]) / length <= 1.0 / 3.0 {
                continue;
            }
            let q = patch.at(s, t, f64::from(height)) - midpoint;
            points.push([q.dot(along), q.dot(across), q.dot(normal)]);
        }
    }
    if points.len() < MIN_EDGE_TEXELS {
        return None;
    }
    // Normal equations of the three coefficients. At most `R²` terms of
    // magnitudes within a few half-extents of each other, so the sums lose
    // nothing an `f64` holds.
    let mut ata = Matrix3::<f64>::zeros();
    let mut atb = Vector3::<f64>::zeros();
    for &[xi, eta, zeta] in &points {
        let row = Vector3::new(1.0, xi, eta);
        ata += row * row.transpose();
        atb += row * zeta;
    }
    let inverse = ata.try_inverse()?;
    let beta = inverse * atb;
    let residual: f64 = points
        .iter()
        .map(|&[xi, eta, zeta]| (zeta - beta[0] - beta[1] * xi - beta[2] * eta).powi(2))
        .sum();
    let variance = residual / (points.len() - 3) as f64;
    let plane = EdgePlane {
        height: beta[0],
        slope: [beta[1], beta[2]],
        slope_variance: variance * (inverse[(1, 1)] + inverse[(2, 2)]),
    };
    (plane.height.is_finite()
        && plane.slope.iter().all(|s| s.is_finite())
        && plane.slope_variance.is_finite())
    .then_some(plane)
}

/// Whether a patch centred at `centre` is in the gap a site at `site_centre`
/// with unit normal `normal` and half-extent `half_extent` fills: within one
/// half-extent of the site's centre across the normal and within two along
/// it.
///
/// The one rule both the refusal of a covered pair and the acceptance of a
/// fill-in read, so that an accepted fill-in covers its own site.
pub(super) fn covers(
    centre: &Vector3<f64>,
    site_centre: &Vector3<f64>,
    normal: &Vector3<f64>,
    half_extent: f64,
) -> bool {
    let offset = centre - site_centre;
    let along = offset.dot(normal);
    let across = (offset - normal * along).norm();
    across < half_extent && along.abs() < 2.0 * half_extent
}

/// The search's working state: the patches, an index of their centres and
/// each measured point's observing images.
struct Search<'a> {
    recon: &'a SfmrReconstruction,
    surface: &'a PatchSurfaceColumns,
    images: &'a [ProjectedImage<'a>],
    options: &'a FillSurfaceGapsOptions,
    patches: &'a [Option<SurfacePatch>],
    /// The points that have a patch, ascending: the rows of `cloud`.
    members: Vec<u32>,
    cloud: PointCloud<f64, 3>,
}

impl Search<'_> {
    fn patch(&self, p: u32) -> &SurfacePatch {
        self.patches[p as usize]
            .as_ref()
            .expect("only points with a patch are named")
    }

    /// The points with a patch within `radius` of `centre`, ascending.
    fn near(&self, centre: &Vector3<f64>, radius: f64) -> Vec<u32> {
        let (_, rows) = self
            .cloud
            .within_radius(&[centre.x, centre.y, centre.z], 1, radius);
        let mut near: Vec<u32> = rows.iter().map(|&row| self.members[row as usize]).collect();
        near.sort_unstable();
        near
    }

    /// The pairs point `a` owns: every measured `b` whose centre is within
    /// `max_separation` mean half-extents of `a`'s, where `a` is the larger
    /// patch, or the lower index of two the same size. The larger patch's
    /// half-extent is at least the pair's mean, so a search of
    /// `max_separation` of its half-extents finds every such partner, and
    /// each pair is owned once.
    fn pairs_of(&self, a: u32) -> Vec<[u32; 2]> {
        let pa = self.patch(a);
        self.near(&pa.centre, self.options.max_separation * pa.half_extent)
            .into_iter()
            .filter(|&b| {
                let pb = self.patch(b);
                let owned =
                    pa.half_extent > pb.half_extent || (pa.half_extent == pb.half_extent && a < b);
                let mean = 0.5 * (pa.half_extent + pb.half_extent);
                b != a
                    && pb.measured
                    && owned
                    && (pb.centre - pa.centre).norm() <= self.options.max_separation * mean
            })
            .map(|b| [a.min(b), a.max(b)])
            .collect()
    }

    /// Whether the pair is a site, and the site.
    fn judge(&self, [a, b]: [u32; 2]) -> Result<Site, Refusal> {
        let options = self.options;
        let (pa, pb) = (self.patch(a), self.patch(b));
        let (small, large) = if pa.half_extent <= pb.half_extent {
            (pa.half_extent, pb.half_extent)
        } else {
            (pb.half_extent, pa.half_extent)
        };
        if large > options.max_size_ratio * small {
            return Err(Refusal::DissimilarSize);
        }
        let half_extent = 0.5 * (pa.half_extent + pb.half_extent);
        // Two patches facing away from each other bound no common surface.
        let Some(normal) = (pa.normal + pb.normal)
            .try_normalize(0.0)
            .filter(|_| pa.normal.dot(&pb.normal) > 0.0)
        else {
            return Err(Refusal::Crease);
        };
        let between = pb.centre - pa.centre;
        let tangential = between - normal * between.dot(&normal);
        let separation = tangential.norm();
        if separation.is_nan() || separation < options.min_separation * half_extent {
            return Err(Refusal::TooClose);
        }
        let (images_a, images_b) = (
            observing_images(self.recon, a as usize),
            observing_images(self.recon, b as usize),
        );
        let images = shared(&images_a, &images_b);
        let fewer = images_a.len().min(images_b.len());
        if images.len() < 2 || (images.len() as f64) < options.min_shared_share * fewer as f64 {
            return Err(Refusal::TooFewSharedImages);
        }

        let midpoint = 0.5 * (pa.centre + pb.centre);
        let along = tangential / separation;
        let across = normal.cross(&along);
        let codes = |p: u32| {
            self.surface
                .height_codes_y_x
                .index_axis(ndarray::Axis(0), p as usize)
        };
        let edge = |patch, p, toward: Vector3<f64>| {
            edge_plane(
                patch,
                codes(p),
                &toward,
                &midpoint,
                &normal,
                &along,
                &across,
            )
        };
        let (Some(edge_a), Some(edge_b)) = (edge(pa, a, along), edge(pb, b, -along)) else {
            return Err(Refusal::TooFewEdgeTexels);
        };
        // The midpoint seen by fewer than two of the shared images has no
        // parallax to state the gap in.
        let Some(rate) =
            parallax_rate(self.images, &images, &midpoint, &normal, 0.01 * half_extent)
        else {
            return Err(Refusal::TooFewSharedImages);
        };
        // Each surface's height at the midpoint carries the keypoint noise of
        // its own patch, so their difference carries √2 of it.
        let gap_px = (edge_a.height - edge_b.height).abs() * rate;
        let bar_px =
            options.noise_bar_sigmas * std::f64::consts::SQRT_2 * options.keypoint_sigma_px;
        if gap_px.is_nan() || gap_px > bar_px {
            return Err(Refusal::DepthEdge);
        }
        let bend = (edge_a.slope[0] - edge_b.slope[0]).hypot(edge_a.slope[1] - edge_b.slope[1]);
        let bend_sigma = (edge_a.slope_variance + edge_b.slope_variance).sqrt();
        if bend > options.noise_bar_sigmas * bend_sigma && bend > options.max_slope_difference {
            return Err(Refusal::Crease);
        }

        let centre = midpoint + normal * (0.5 * (edge_a.height + edge_b.height));
        // A covering centre is within `√5` half-extents of the site's.
        let covered = self
            .near(&centre, 5f64.sqrt() * half_extent)
            .into_iter()
            .any(|p| {
                p != a && p != b && covers(&self.patch(p).centre, &centre, &normal, half_extent)
            });
        if covered {
            return Err(Refusal::Covered);
        }
        Ok(Site {
            neighbours: [a, b],
            centre,
            normal,
            half_extent,
            images,
            gap_px,
        })
    }
}

/// Find the sites of `recon`, whose patch surface is `surface`, with the
/// cameras and poses of `images`.
///
/// The pairs are examined in parallel and the sites then chosen in one pass in
/// a fixed order, so the answer does not depend on the thread count.
pub(super) fn find_sites(
    recon: &SfmrReconstruction,
    surface: &PatchSurfaceColumns,
    images: &[ProjectedImage<'_>],
    options: &FillSurfaceGapsOptions,
    progress: &Progress<'_>,
) -> Result<FoundSites, Cancelled> {
    let mut phase = progress.phase("find sites");
    let Patches {
        patches,
        points_at_infinity,
        unmeasured_points,
    } = Patches::of(recon, surface);
    let members: Vec<u32> = (0..patches.len() as u32)
        .filter(|&p| patches[p as usize].is_some())
        .collect();
    let mut found = FoundSites {
        points_at_infinity,
        unmeasured_points,
        ..FoundSites::default()
    };
    if members.is_empty() {
        return Ok(found);
    }
    let flat: Vec<f64> = members
        .iter()
        .flat_map(|&p| {
            let c = patches[p as usize].as_ref().expect("a member").centre;
            [c.x, c.y, c.z]
        })
        .collect();
    let search = Search {
        recon,
        surface,
        images,
        options,
        patches: &patches,
        cloud: PointCloud::new(&flat, members.len()),
        members,
    };

    // The pairs, each from the member that owns it, in a fixed order.
    let measured: Vec<u32> = search
        .members
        .iter()
        .copied()
        .filter(|&p| search.patch(p).measured)
        .collect();
    let mut pairs: Vec<[u32; 2]> = measured
        .par_iter()
        .flat_map_iter(|&a| search.pairs_of(a))
        .collect();
    pairs.sort_unstable();
    phase.check_cancel()?;

    let counter = PatchCounter::new(pairs.len(), "pairs", &phase);
    let judged: Option<Vec<Result<Site, Refusal>>> = pairs
        .par_iter()
        .map(|&pair| {
            if phase.is_cancelled() {
                return None;
            }
            let verdict = search.judge(pair);
            counter.finished();
            Some(verdict)
        })
        .collect();
    let judged = judged.ok_or(Cancelled)?;

    found.candidate_pairs = pairs.len();
    let mut candidates: Vec<Site> = Vec::new();
    for verdict in judged {
        let refusals = &mut found.refusals;
        match verdict {
            Ok(site) => candidates.push(site),
            Err(Refusal::DissimilarSize) => refusals.dissimilar_size += 1,
            Err(Refusal::TooClose) => refusals.too_close += 1,
            Err(Refusal::TooFewSharedImages) => refusals.too_few_shared_images += 1,
            Err(Refusal::TooFewEdgeTexels) => refusals.too_few_edge_texels += 1,
            Err(Refusal::DepthEdge) => refusals.depth_edge += 1,
            Err(Refusal::Crease) => refusals.crease += 1,
            Err(Refusal::Covered) => refusals.covered += 1,
        }
    }

    // The best-aligned pairs first; a candidate whose centre is within its
    // half-extent of a site already chosen is left out, so no two fill-ins of
    // one run are placed on top of each other.
    candidates.sort_by(|x, y| {
        x.gap_px
            .total_cmp(&y.gap_px)
            .then(x.neighbours.cmp(&y.neighbours))
    });
    if !candidates.is_empty() {
        let flat: Vec<f64> = candidates
            .iter()
            .flat_map(|site| [site.centre.x, site.centre.y, site.centre.z])
            .collect();
        let cloud = PointCloud::<f64, 3>::new(&flat, candidates.len());
        let mut chosen = vec![false; candidates.len()];
        for (k, site) in candidates.iter().enumerate() {
            let (_, near) = cloud.within_radius(
                &[site.centre.x, site.centre.y, site.centre.z],
                1,
                site.half_extent,
            );
            // An inclusive radius, and the rule is "within": a centre exactly
            // one half-extent away does not block.
            let blocked = near.iter().any(|&other| {
                chosen[other as usize]
                    && (candidates[other as usize].centre - site.centre).norm() < site.half_extent
            });
            if blocked {
                found.refusals.next_to_site += 1;
            } else {
                chosen[k] = true;
            }
        }
        found.sites = candidates
            .into_iter()
            .zip(chosen)
            .filter_map(|(site, chosen)| chosen.then_some(site))
            .collect();
    }
    crate::progress_note!(
        phase,
        "{} sites of {} pairs",
        found.sites.len(),
        found.candidate_pairs
    );
    Ok(found)
}
