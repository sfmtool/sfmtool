// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The adjustment of an image subset: a subset of the images chosen, adjusted
//! alone by the passes, and every other image and point placed against it in
//! one pass, the images by the pose-only refinement and the points by the
//! re-triangulation the reconstruction-level adjustment places its set-aside
//! points with. The design is `specs/core/geometry/image-subset-adjustment.md`.
//!
//! Nothing here is a second implementation of a step: the adjustment is
//! [`bundle_adjust_in_passes`], the placement of the images
//! [`refine_image_poses`], the placement of the points
//! [`retriangulate_points_at`] and the final residuals [`residual_norms_at`].
//! What this module adds is the choice of the subset, the arrays each step is
//! given and the report that says how each ended.

use nalgebra::{UnitQuaternion, Vector3};

use super::{
    bundle_adjust_in_passes, check_inputs, refine_image_poses, residual_norms_at,
    retriangulate_points_at, AdjustmentPasses, AdjustmentPassesError, AdjustmentPassesOptions,
    BaCameras, BaInputError, FreePointPolicy, ImageClass, ImagePoseRefinement,
    ImagePoseRefinementEnd, ImagePoseRefinementError, ImagePoseRefinementOptions, Inclusion,
    PointInclusion, DEFAULT_PROTECTED_LOSS_SCALE,
};
use crate::numeric::splitmix64;
use crate::progress::Progress;

/// Which images [`bundle_adjust_image_subset`] adjusts together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageSubset {
    /// `size` units chosen at random from `seed`: images, or the rig frames
    /// of the call's `image_frame` column, each frame's images taken
    /// together. A `size` at or over the number of units takes every one.
    Random {
        /// How many units, images or rig frames.
        size: usize,
        /// The seed the choice is a function of.
        seed: u64,
    },
    /// These images, each once, in any order. The `image_frame` column is not
    /// read: a caller that wants whole frames names their images.
    Images(Vec<u32>),
}

/// The settings of [`bundle_adjust_image_subset`]: those of the two steps it
/// runs, each read as that step reads them.
#[derive(Clone, Debug, Default)]
pub struct ImageSubsetAdjustmentOptions {
    /// The adjustment of the subset, [`bundle_adjust_in_passes`] over the
    /// observations among the subset's images. Its `tracks.min_track` is also
    /// the count of observations the triangulation of the other points needs
    /// to change a point's representation, as the passes' own
    /// re-triangulation reads it.
    pub passes: AdjustmentPassesOptions,
    /// The placement of every other image, [`refine_image_poses`] against the
    /// points the subset's adjustment placed, at the noise level it measured.
    /// Its `inlier_sigmas` is also the bound of the report's
    /// [`ImageSubsetAdjustment::inliers`].
    pub refinement: ImagePoseRefinementOptions,
    /// Whether a free point may cross between a position and a direction: in
    /// the subset's adjustment, as the solve's [`FreePointPolicy`], and in the
    /// triangulation of the other points. [`FreePointPolicy::CROSS`] by
    /// default.
    pub free_points: FreePointPolicy,
}

/// How [`bundle_adjust_image_subset`] ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSubsetAdjustmentEnd {
    /// The three steps ran: the subset was adjusted, every other image was
    /// refined and the points the subset did not place were triangulated.
    /// How each image and point came out is in the report.
    Placed,
    /// The subset's adjustment measured no noise level: no observation among
    /// the subset's images had a valid residual, or its last solve took the
    /// degenerate exit, as when the subset's images share fewer points than a
    /// solve needs. No other image was refined and no point triangulated; the
    /// images and points outside the subset are as they were given.
    Degenerate,
    /// The call was cancelled. Each step that ran returned the state it
    /// reached; no step after the cancel ran.
    Cancelled,
}

/// How one point came out of [`bundle_adjust_image_subset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageSubsetPoint {
    /// Placed by the subset's adjustment: observed in two or more of the
    /// subset's images, included by the adjustment's last decisions, and
    /// finite at its end.
    Adjusted,
    /// Not placed by the subset's adjustment, and triangulated from its
    /// observations in the posed images: the subset's images that the
    /// adjustment classed fitting and the other images whose refinement
    /// ended fitting.
    Triangulated,
    /// Placed by neither: its row and representation are those it was given,
    /// or, for a point in the subset's adjustment that the adjustment set
    /// aside, those the adjustment left. The triangulation found fewer than
    /// two usable observations in posed images, or did not run.
    Kept,
}

/// What [`bundle_adjust_image_subset`] did. Indexes are those of the arrays
/// the call was given, except where a field says otherwise.
#[derive(Clone, Debug)]
pub struct ImageSubsetAdjustment {
    /// The images adjusted together, ascending.
    pub subset: Vec<usize>,
    /// Parallel to `subset`: each image's class at the end of the subset's
    /// adjustment, `Fitting` where the adjustment did not run.
    pub subset_classes: Vec<ImageClass>,
    /// The observations the subset's adjustment was given, ascending: those
    /// in the subset's images of points observed in two or more of them. The
    /// observation indexes of `passes` (its inclusion, its solve's residual
    /// norms and its pass reports) are positions in this list.
    pub subset_observations: Vec<usize>,
    /// The subset's adjustment, over `subset_observations`; `None` where the
    /// call was cancelled before it.
    pub passes: Option<AdjustmentPasses>,
    /// The per-axis noise level σ the subset's adjustment ended at, which the
    /// refinement of the other images read; `None` where there was none.
    pub sigma_px: Option<f64>,
    /// One entry per image outside the subset, ascending by image, as
    /// [`refine_image_poses`] reported it; empty where the refinement did not
    /// run.
    pub refined: Vec<ImagePoseRefinement>,
    /// One entry per point: how it came out.
    pub points: Vec<ImageSubsetPoint>,
    /// One entry per point: `true` where its returned row is a direction, the
    /// representation it ended with.
    pub point_at_infinity: Vec<bool>,
    /// Every observation's reprojection residual norm at the state returned,
    /// px, `+∞` where it has none (its point not finite, not in front of its
    /// camera or outside the lens's domain).
    pub residual_norms: Vec<f64>,
    /// The observations whose residual norm is within
    /// `refinement.inlier_sigmas · sigma_px` at the state returned; 0 where
    /// there is no `sigma_px`. Over every observation, so a run whose
    /// subset placed the capture badly shows as a small share.
    pub inliers: usize,
    /// How the call ended.
    pub end: ImageSubsetAdjustmentEnd,
}

impl ImageSubsetAdjustment {
    /// The points the subset's adjustment placed.
    pub fn adjusted(&self) -> usize {
        self.count(ImageSubsetPoint::Adjusted)
    }

    /// The points triangulated against the placed images.
    pub fn triangulated(&self) -> usize {
        self.count(ImageSubsetPoint::Triangulated)
    }

    /// The points neither step placed.
    pub fn kept(&self) -> usize {
        self.count(ImageSubsetPoint::Kept)
    }

    /// The images outside the subset whose refinement ended as `end`.
    pub fn refined_ending(&self, end: ImagePoseRefinementEnd) -> usize {
        self.refined.iter().filter(|r| r.end == end).count()
    }

    fn count(&self, kind: ImageSubsetPoint) -> usize {
        self.points.iter().filter(|&&p| p == kind).count()
    }
}

/// The refusals of [`bundle_adjust_image_subset`]. Nothing is written on an
/// error.
#[derive(Clone, Debug, PartialEq)]
pub enum ImageSubsetAdjustmentError {
    /// An array length, an observation's index or a camera the bundle
    /// adjuster refuses, as [`super::bundle_adjust_solve`] reports it.
    Input(BaInputError),
    /// A setting of `options.passes` out of its range.
    Passes(AdjustmentPassesError),
    /// A setting of `options.refinement` out of its range.
    Refinement(ImagePoseRefinementError),
    /// `image_frame` is not one entry per image.
    ImageFrameLength {
        /// Its length.
        len: usize,
        /// The image count.
        num_images: usize,
    },
    /// An entry of an explicit subset names an image past the poses.
    SubsetImageOutOfRange {
        /// The entry's position in the subset.
        entry: usize,
        /// The image it names.
        image: u32,
        /// How many images there are.
        num_images: usize,
    },
    /// An explicit subset names an image twice.
    SubsetImageRepeated {
        /// The image.
        image: u32,
    },
    /// The subset holds fewer than two images, so no point can be placed by
    /// it.
    SubsetTooSmall {
        /// The images it holds.
        images: usize,
    },
    /// An image has a pose with a component that is not finite.
    StartPose {
        /// The image.
        image: usize,
    },
}

impl std::fmt::Display for ImageSubsetAdjustmentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(e) => e.fmt(f),
            Self::Passes(e) => write!(f, "passes: {e}"),
            Self::Refinement(e) => write!(f, "refinement: {e}"),
            Self::ImageFrameLength { len, num_images } => write!(
                f,
                "image_frame has {len} entries, not one per image ({num_images})"
            ),
            Self::SubsetImageOutOfRange {
                entry,
                image,
                num_images,
            } => write!(
                f,
                "subset[{entry}] names image {image}, past the {num_images} images"
            ),
            Self::SubsetImageRepeated { image } => {
                write!(f, "the subset names image {image} twice")
            }
            Self::SubsetTooSmall { images } => write!(
                f,
                "the subset holds {images} images; it needs at least 2 to place a point"
            ),
            Self::StartPose { image } => write!(
                f,
                "image {image} has a pose with a component that is not finite"
            ),
        }
    }
}

impl std::error::Error for ImageSubsetAdjustmentError {}

impl From<BaInputError> for ImageSubsetAdjustmentError {
    fn from(e: BaInputError) -> Self {
        Self::Input(e)
    }
}

/// Adjusts a subset of the images alone and places every other image and
/// point against it in one pass: steps 1 to 3 of the subset pipeline of
/// `specs/drafts/bundle-adjustment-scaling.md`.
///
/// 1. **The subset.** [`ImageSubset::Random`] chooses `size` units at random
///    from `seed`: images, or, with `image_frame`, rig frames, each frame's
///    images taken together; a size at or over the units there are takes
///    every one. [`ImageSubset::Images`] names the images.
/// 2. **The subset's adjustment.** [`bundle_adjust_in_passes`], with
///    `options.passes`, over the observations in the subset's images of the
///    points two or more of them observe, every intrinsic held. Images and
///    points those observations do not reach are not moved by it.
/// 3. **The rest.** Every image outside the subset is refined by
///    [`refine_image_poses`], with `options.refinement`, against the points
///    the adjustment placed ([`ImageSubsetPoint::Adjusted`]), which do not
///    move, at the noise level σ the adjustment's last pass measured. Then
///    every other point is triangulated from its observations in the posed
///    images, the subset's images the adjustment classed fitting and the
///    other images whose refinement ended fitting, by the re-triangulation
///    the reconstruction-level adjustment places its set-aside points with.
///    A point with fewer than two usable observations there keeps its row.
///
/// The poses, the rows of `points` and the representations are written at
/// the end of a call that returns `Ok`, whatever its end; an image the
/// refinement did not refine, such as one with too few observations of
/// placed points, keeps its pose, and the report says which. Where the
/// subset's adjustment measured no σ, the call ends
/// [`ImageSubsetAdjustmentEnd::Degenerate`] after it.
///
/// **Order and threads.** The choice is a function of `seed` and the image
/// or frame indexes alone, and each step's result does not depend on the
/// thread count, so neither does the call's.
///
/// `progress` carries a phase per step, "adjust the image subset", "place
/// the other images" and "triangulate the other points", inside which the
/// steps report their own. A cancel is read before the adjustment, by the
/// adjustment and the refinement, and after each step; a cancelled call ends
/// [`ImageSubsetAdjustmentEnd::Cancelled`] with the state its steps reached.
///
/// # Errors
///
/// [`ImageSubsetAdjustmentError::Input`] for what
/// [`super::bundle_adjust_solve`] refuses of the same arrays;
/// [`ImageSubsetAdjustmentError::Passes`] and
/// [`ImageSubsetAdjustmentError::Refinement`] for settings out of range;
/// [`ImageSubsetAdjustmentError::ImageFrameLength`] for an `image_frame` not
/// one per image; [`ImageSubsetAdjustmentError::SubsetImageOutOfRange`] and
/// [`ImageSubsetAdjustmentError::SubsetImageRepeated`] for an explicit
/// subset; [`ImageSubsetAdjustmentError::SubsetTooSmall`] for a subset of
/// fewer than two images; and [`ImageSubsetAdjustmentError::StartPose`] for
/// an image whose pose is not finite. Nothing is written on an error.
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_image_subset(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    image_frame: Option<&[u32]>,
    subset: &ImageSubset,
    options: &ImageSubsetAdjustmentOptions,
    progress: &Progress<'_>,
) -> Result<ImageSubsetAdjustment, ImageSubsetAdjustmentError> {
    let (n_img, n_pt) = (quats.len(), points.len());
    let (_, is_dir_in) = check_inputs(
        cameras,
        n_img,
        trans.len(),
        n_pt,
        uv,
        obs_img,
        obs_pt,
        point_at_infinity,
        None,
        None,
        false,
    )?;
    options
        .passes
        .check()
        .map_err(ImageSubsetAdjustmentError::Passes)?;
    options
        .refinement
        .check()
        .map_err(ImageSubsetAdjustmentError::Refinement)?;
    if let Some(frames) = image_frame {
        if frames.len() != n_img {
            return Err(ImageSubsetAdjustmentError::ImageFrameLength {
                len: frames.len(),
                num_images: n_img,
            });
        }
    }
    if let Some(image) = (0..n_img).find(|&i| {
        !(quats[i].coords.iter().all(|c| c.is_finite()) && trans[i].iter().all(|c| c.is_finite()))
    }) {
        return Err(ImageSubsetAdjustmentError::StartPose { image });
    }
    let chosen = choose_subset(n_img, image_frame, subset)?;
    if chosen.len() < 2 {
        return Err(ImageSubsetAdjustmentError::SubsetTooSmall {
            images: chosen.len(),
        });
    }

    // The steps run on copies, written back once every step has run, so that
    // a refusal inside a step leaves the caller's arrays as they were.
    let mut q = quats.to_vec();
    let mut t = trans.to_vec();
    let mut rows = points.to_vec();
    let mut is_dir = is_dir_in;

    // 2. The subset's adjustment, over the observations among its images of
    // the points two or more of them observe.
    let mut in_subset = vec![false; n_img];
    for &i in &chosen {
        in_subset[i] = true;
    }
    let sub_obs = subset_observations(obs_img, obs_pt, &in_subset, n_pt);
    let sub_uv: Vec<[f64; 2]> = sub_obs.iter().map(|&o| uv[o]).collect();
    let sub_img: Vec<u32> = sub_obs.iter().map(|&o| obs_img[o]).collect();
    let sub_pt: Vec<u32> = sub_obs.iter().map(|&o| obs_pt[o]).collect();
    let [p_adjust, p_place, p_triangulate] = progress.split([0.6, 0.3, 0.1]);
    let mut points_out = vec![ImageSubsetPoint::Kept; n_pt];
    let mut end = ImageSubsetAdjustmentEnd::Placed;
    let passes = if progress.is_cancelled() {
        None
    } else {
        let phase = p_adjust.phase("adjust the image subset");
        let passes = bundle_adjust_in_passes(
            cameras,
            &mut q,
            &mut t,
            &mut rows,
            &sub_uv,
            &sub_img,
            &sub_pt,
            Some(&is_dir),
            None,
            options.free_points,
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            None,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            None,
            Inclusion::everything(sub_obs.len(), n_pt, n_img),
            &options.passes,
            &phase,
        )
        .map_err(ImageSubsetAdjustmentError::Passes)?;
        drop(phase);
        if let Some(solve) = &passes.solve {
            is_dir.clone_from(&solve.point_at_infinity);
        }
        Some(passes)
    };
    let subset_classes: Vec<ImageClass> = chosen
        .iter()
        .map(|&i| {
            passes
                .as_ref()
                .map_or(ImageClass::Fitting, |p| p.inclusion.images[i])
        })
        .collect();
    let sigma_px = passes
        .as_ref()
        .and_then(|p| p.passes.last())
        .and_then(|pass| pass.sigma_px);
    // A point is placed by the adjustment only where a solve ended with a
    // noise level: after the degenerate exit, or with no solve, it placed none.
    if let (Some(p), Some(_)) = (&passes, sigma_px) {
        let mut in_solve = vec![false; n_pt];
        for &pt in &sub_pt {
            in_solve[pt as usize] = true;
        }
        for (pt, out) in points_out.iter_mut().enumerate() {
            if in_solve[pt]
                && p.inclusion.points[pt] == PointInclusion::Included
                && rows[pt].iter().all(|c| c.is_finite())
            {
                *out = ImageSubsetPoint::Adjusted;
            }
        }
    }
    if passes.is_none() || progress.is_cancelled() {
        end = ImageSubsetAdjustmentEnd::Cancelled;
    } else if sigma_px.is_none() {
        end = ImageSubsetAdjustmentEnd::Degenerate;
    }

    // 3a. Every other image, refined against the adjusted points, held.
    let mut refined = Vec::new();
    if let (ImageSubsetAdjustmentEnd::Placed, Some(sigma)) = (end, sigma_px) {
        let others: Vec<u32> = (0..n_img)
            .filter(|&i| !in_subset[i])
            .map(|i| i as u32)
            .collect();
        let held: Vec<[f64; 3]> = rows
            .iter()
            .zip(&points_out)
            .map(|(&row, &out)| {
                if out == ImageSubsetPoint::Adjusted {
                    row
                } else {
                    [f64::NAN; 3]
                }
            })
            .collect();
        let phase = p_place.phase("place the other images");
        refined = refine_image_poses(
            cameras,
            &mut q,
            &mut t,
            &held,
            Some(&is_dir),
            uv,
            obs_img,
            obs_pt,
            &others,
            sigma,
            &options.refinement,
            &phase,
        )
        .map_err(ImageSubsetAdjustmentError::Refinement)?;
        drop(phase);
        if progress.is_cancelled() {
            end = ImageSubsetAdjustmentEnd::Cancelled;
        }
    }

    // 3b. Every point the subset did not place, triangulated from the posed
    // images.
    if end == ImageSubsetAdjustmentEnd::Placed {
        let phase = p_triangulate.phase("triangulate the other points");
        let mut inclusion = Inclusion::everything(obs_img.len(), n_pt, n_img);
        for (i, class) in inclusion.images.iter_mut().enumerate() {
            *class = if in_subset[i] {
                passes
                    .as_ref()
                    .map_or(ImageClass::Fitting, |p| p.inclusion.images[i])
            } else {
                ImageClass::Unconstrained
            };
        }
        for r in &refined {
            if r.end == ImagePoseRefinementEnd::Fitting {
                inclusion.images[r.image] = ImageClass::Fitting;
            }
        }
        let targets: Vec<bool> = points_out
            .iter()
            .map(|&out| out != ImageSubsetPoint::Adjusted)
            .collect();
        // A target starts unplaced, so that the row it came with, placed at
        // poses the call has since moved, is not weighed against the new one.
        let mut placed = rows.clone();
        let mut placed_dir = is_dir.clone();
        for (row, _) in placed.iter_mut().zip(&targets).filter(|(_, &t)| t) {
            *row = [f64::NAN; 3];
        }
        retriangulate_points_at(
            cameras,
            &q,
            &t,
            &mut placed,
            &mut placed_dir,
            uv,
            obs_img,
            obs_pt,
            None,
            &inclusion,
            &targets,
            options.free_points.cross,
            options.passes.tracks.min_track,
            &phase,
        )
        .map_err(ImageSubsetAdjustmentError::Passes)?;
        drop(phase);
        for (p, out) in points_out.iter_mut().enumerate() {
            if targets[p] && placed[p].iter().all(|c| c.is_finite()) {
                rows[p] = placed[p];
                is_dir[p] = placed_dir[p];
                *out = ImageSubsetPoint::Triangulated;
            }
        }
        if progress.is_cancelled() {
            end = ImageSubsetAdjustmentEnd::Cancelled;
        }
    }

    let residual_norms = residual_norms_at(
        cameras,
        &q,
        &t,
        &rows,
        uv,
        obs_img,
        obs_pt,
        Some(&is_dir),
        None,
    )?;
    let inliers = sigma_px.map_or(0, |sigma| {
        let bound = options.refinement.inlier_sigmas * sigma;
        residual_norms.iter().filter(|&&r| r <= bound).count()
    });
    quats.copy_from_slice(&q);
    trans.copy_from_slice(&t);
    points.copy_from_slice(&rows);
    Ok(ImageSubsetAdjustment {
        subset: chosen,
        subset_classes,
        subset_observations: sub_obs,
        passes,
        sigma_px,
        refined,
        points: points_out,
        point_at_infinity: is_dir,
        residual_norms,
        inliers,
        end,
    })
}

/// The images of the subset, ascending, or the refusal of an explicit one.
fn choose_subset(
    n_img: usize,
    image_frame: Option<&[u32]>,
    subset: &ImageSubset,
) -> Result<Vec<usize>, ImageSubsetAdjustmentError> {
    match subset {
        ImageSubset::Images(images) => {
            let mut seen = vec![false; n_img];
            for (entry, &image) in images.iter().enumerate() {
                let i = image as usize;
                if i >= n_img {
                    return Err(ImageSubsetAdjustmentError::SubsetImageOutOfRange {
                        entry,
                        image,
                        num_images: n_img,
                    });
                }
                if seen[i] {
                    return Err(ImageSubsetAdjustmentError::SubsetImageRepeated { image });
                }
                seen[i] = true;
            }
            Ok((0..n_img).filter(|&i| seen[i]).collect())
        }
        ImageSubset::Random { size, seed } => {
            // The units, images or rig frames, ordered by a key mixed from the
            // seed and the unit's index, the first `size` taken.
            let unit_of = |i: usize| image_frame.map_or(i as u64, |f| u64::from(f[i]));
            let mut units: Vec<u64> = (0..n_img).map(unit_of).collect();
            units.sort_unstable();
            units.dedup();
            let mut keyed: Vec<(u64, u64)> =
                units.iter().map(|&u| (random_key(*seed, u), u)).collect();
            keyed.sort_unstable();
            let mut take: Vec<u64> = keyed.iter().take(*size).map(|&(_, u)| u).collect();
            take.sort_unstable();
            Ok((0..n_img)
                .filter(|&i| take.binary_search(&unit_of(i)).is_ok())
                .collect())
        }
    }
}

/// A unit's place in the random order of `seed`: the order
/// `PointOrder::Random` gives points, from the same generator.
fn random_key(seed: u64, unit: u64) -> u64 {
    let mut state = seed.wrapping_add(unit.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    splitmix64(&mut state)
}

/// The observations, ascending, in the subset's images of the points that two
/// or more of its images observe.
fn subset_observations(
    obs_img: &[u32],
    obs_pt: &[u32],
    in_subset: &[bool],
    n_pt: usize,
) -> Vec<usize> {
    let candidates: Vec<usize> = (0..obs_img.len())
        .filter(|&o| in_subset[obs_img[o] as usize])
        .collect();
    // Each point's distinct images among the candidates.
    let mut pairs: Vec<(u32, u32)> = candidates
        .iter()
        .map(|&o| (obs_pt[o], obs_img[o]))
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    let mut images_of = vec![0usize; n_pt];
    for &(p, _) in &pairs {
        images_of[p as usize] += 1;
    }
    candidates
        .into_iter()
        .filter(|&o| images_of[obs_pt[o] as usize] >= 2)
        .collect()
}

#[cfg(test)]
pub(crate) mod tests;
