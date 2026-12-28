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
//! [`refine_image_poses`](super::refine_image_poses), the placement of the points
//! [`retriangulate_points_at`] and the final residuals [`residual_norms_at`].
//! What this module adds is the choice of the subset, the arrays each step is
//! given, the noise level the other images are judged at, the pose of an image
//! the refinement could not fit and the report that says how each ended.

use nalgebra::{UnitQuaternion, Vector3};

use super::{
    bundle_adjust_in_passes, check_inputs, inclusion::MEDIAN_NORM_PER_SIGMA,
    pose_refinement::refine_image_poses_judged_at, residual_norms_at, retriangulate_points_at,
    AdjustmentPasses, AdjustmentPassesError, AdjustmentPassesOptions, BaCameras, BaInputError,
    FreePointPolicy, ImageClass, ImagePoseRefinement, ImagePoseRefinementEnd,
    ImagePoseRefinementError, ImagePoseRefinementOptions, Inclusion, PointInclusion,
    DEFAULT_PROTECTED_LOSS_SCALE,
};
use crate::numeric::{median_in_place, splitmix64};
use crate::progress::{Cancelled, Progress};

mod carry;
pub(super) mod pose_sets;
use pose_sets::Poses;
mod spread;
pub use spread::{choose_spread_image_subset, SpreadImageSubset, SpreadImageSubsetError};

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
    /// `size` units, images or rig frames as for [`ImageSubset::Random`],
    /// that together see every part of the scene from several directions and
    /// are linked by the points they share, read from the call's start: the
    /// choice [`choose_spread_image_subset`] makes.
    /// [`ImageSubsetAdjustment::weakly_linked`] lists the units taken with too
    /// few shared points because no unit left had enough.
    Spread {
        /// How many units, images or rig frames.
        size: usize,
    },
    /// These images, each once, in any order. The `image_frame` column is not
    /// read for the choice: a caller that wants whole frames names their images.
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
    /// The placement of every other image,
    /// [`refine_image_poses`](super::refine_image_poses) against the points
    /// the subset's adjustment placed, at the noise level it measured, σ, but
    /// for the inlier counts and the placement test, whose `inlier_sigmas`
    /// is in units of [`ImageSubsetAdjustment::placement_sigma_px`].
    /// `inlier_sigmas` is also the bound, in σ, of the report's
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
    /// The units, images or rig frames, that an [`ImageSubset::Spread`] took
    /// though they share too few points with those chosen before them
    /// ([`SpreadImageSubset::weakly_linked`]); `None` for another choice, and
    /// where the call was cancelled during this one, whose `subset` is then
    /// empty.
    pub weakly_linked: Option<Vec<u32>>,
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
    /// The per-axis noise level the other images' inlier counts and placement
    /// test, fitting or stuck, read: that of the observations as the subset's
    /// residuals give it once each is corrected for the share of the noise
    /// its point took up, which leaves the residuals of a point few images
    /// see smaller than the noise. Never under `sigma_px`, and `None` exactly
    /// where it is.
    pub placement_sigma_px: Option<f64>,
    /// One entry per image outside the subset, ascending by image, as
    /// [`refine_image_poses`](super::refine_image_poses) reports it, its
    /// inlier counts and its end read at `placement_sigma_px`; empty where
    /// the refinement did not run. It is the report of the refinement that
    /// reached the image's returned pose, the second one for an image in
    /// `refined_from_carried`; for an image in `carried` and not in that list
    /// it is the first one's, whose pose is not the one returned, as it is for
    /// every image not fitting where no image of the subset ended fitting to
    /// carry it by.
    pub refined: Vec<ImagePoseRefinement>,
    /// The images, ascending, whose pose is **carried** or was refined from
    /// the carried one: those outside the subset whose refinement did not end
    /// fitting, but for those that keep the pose it reached. The carried pose
    /// is the one an image was given, moved as the subset's adjustment moved
    /// the subset's images nearest it. Empty where the adjustment left no
    /// image of the subset fitting, so that there is no motion to carry by and
    /// those images have the pose they were given. Empty too where the call
    /// ended before these poses were chosen, by a cancel or
    /// [`ImageSubsetAdjustmentEnd::Degenerate`]: no image then has a carried
    /// pose. A call cancelled after the choice returns the poses chosen and
    /// lists them here.
    pub carried: Vec<usize>,
    /// Of `carried`, ascending, those whose pose was refined from the carried
    /// one, so that their own observations placed them; the others' did not.
    pub refined_from_carried: Vec<usize>,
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
///    every one. [`ImageSubset::Spread`] chooses `size` units that together
///    see every part of the scene from several directions and are linked by
///    the points they share, as [`choose_spread_image_subset`] does. [`ImageSubset::Images`] names the
///    images.
/// 2. **The subset's adjustment.** [`bundle_adjust_in_passes`], with
///    `options.passes`, over the observations in the subset's images of the
///    points two or more of them observe, every intrinsic held. Images and
///    points those observations do not reach are not moved by it.
/// 3. **The rest.** Every image outside the subset is refined by
///    [`refine_image_poses`](super::refine_image_poses), with
///    `options.refinement`, against the points the adjustment placed
///    ([`ImageSubsetPoint::Adjusted`]), which do not move, at the noise level
///    σ the adjustment's last pass measured, and judged fitting or stuck at
///    σ corrected for the subset's short tracks
///    ([`ImageSubsetAdjustment::placement_sigma_px`]). An image whose
///    refinement ends otherwise than fitting is **carried**
///    ([`ImageSubsetAdjustment::carried`]): it gets the pose it was given,
///    moved as the adjustment moved the subset's images nearest it, a rig
///    frame's such images together. It is refined again from there, and is
///    given the pose either refinement reached instead of the carried one where
///    more of its observations agree with it and it lies no further from the
///    carried pose than the run's fitting images show one may. Then every
///    other point is triangulated from its observations in the posed images,
///    the subset's images the adjustment classed fitting and the other images
///    whose refinement, the first or the second, ended fitting, by the
///    re-triangulation the reconstruction-level adjustment places its
///    set-aside points with. A point with fewer than two usable observations
///    there keeps its row.
///
/// The poses, the rows of `points` and the representations are written at
/// the end of a call that returns `Ok`, whatever its end. Where the
/// subset's adjustment measured no σ, the call ends
/// [`ImageSubsetAdjustmentEnd::Degenerate`] after it.
///
/// **Order and threads.** A random choice is a function of `seed` and the
/// image or frame indexes alone, a spread one of the poses, points,
/// observations and frame indexes given, and each step's result does not depend on the
/// thread count, so neither does the call's.
///
/// `progress` carries a phase per step, "adjust the image subset", "place
/// the other images", "refine the carried images" where there are any, and
/// "triangulate the other points", inside which the steps report their own; a
/// spread choice is a phase before them, "choose the image subset". A cancel is read by a spread choice, before the
/// adjustment, by the adjustment and the refinement, and after each step; a
/// cancelled call ends [`ImageSubsetAdjustmentEnd::Cancelled`] with the state
/// its steps reached.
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
    if let Some(image) = first_pose_not_finite(quats, trans) {
        return Err(ImageSubsetAdjustmentError::StartPose { image });
    }
    // The random and the given choice take no time worth a share.
    let choice_share = match subset {
        ImageSubset::Spread { .. } => 0.02,
        ImageSubset::Random { .. } | ImageSubset::Images(_) => 0.0,
    };
    let [p_choose, p_adjust, p_place, p_again, p_triangulate] =
        progress.split([choice_share, 0.6, 0.25, 0.05, 0.1]);
    let mut weakly_linked = None;
    let mut choice_cancelled = false;
    let chosen = match subset {
        ImageSubset::Random { size, seed } => random_subset(n_img, image_frame, *size, *seed),
        ImageSubset::Spread { size } => {
            let phase = p_choose.phase("choose the image subset");
            match spread::spread_choice(
                quats,
                trans,
                points,
                obs_img,
                obs_pt,
                &is_dir_in,
                image_frame,
                *size,
                &phase,
            ) {
                Ok(choice) => {
                    weakly_linked = Some(choice.weakly_linked);
                    choice.images
                }
                Err(Cancelled) => {
                    choice_cancelled = true;
                    Vec::new()
                }
            }
        }
        ImageSubset::Images(images) => given_subset(n_img, images)?,
    };
    if chosen.len() < 2 && !choice_cancelled {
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
    let mut points_out = vec![ImageSubsetPoint::Kept; n_pt];
    let mut end = ImageSubsetAdjustmentEnd::Placed;
    let passes = if choice_cancelled || progress.is_cancelled() {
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
    let placement_sigma_px = match (&passes, sigma_px) {
        (Some(p), Some(sigma)) => Some(placement_noise(sigma, p, &sub_img, &sub_pt)),
        _ => None,
    };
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

    // 3a. Every other image, refined against the adjusted points, held, and
    // the images that did not come to fit placed by the subset's motion or by
    // a second refinement.
    let mut refined = Vec::new();
    let (mut carried, mut refined_from_carried) = (Vec::new(), Vec::new());
    if let (ImageSubsetAdjustmentEnd::Placed, Some(sigma), Some(placement_sigma)) =
        (end, sigma_px, placement_sigma_px)
    {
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
        let refine = |q: &mut [UnitQuaternion<f64>],
                      t: &mut [Vector3<f64>],
                      images: &[u32],
                      progress: &Progress<'_>| {
            refine_image_poses_judged_at(
                cameras,
                q,
                t,
                &held,
                Some(&is_dir),
                uv,
                obs_img,
                obs_pt,
                images,
                sigma,
                placement_sigma,
                &options.refinement,
                progress,
            )
            .map_err(ImageSubsetAdjustmentError::Refinement)
        };
        let others: Vec<u32> = (0..n_img)
            .filter(|&i| !in_subset[i])
            .map(|i| i as u32)
            .collect();
        let phase = p_place.phase("place the other images");
        refined = refine(&mut q, &mut t, &others, &phase)?;
        drop(phase);

        let anchors: Vec<usize> = chosen
            .iter()
            .zip(&subset_classes)
            .filter(|(_, &class)| class == ImageClass::Fitting)
            .map(|(&i, _)| i)
            .collect();
        // Positions in `refined`.
        let unfitted: Vec<usize> = (0..refined.len()).filter(|&k| !refined[k].fits()).collect();
        if !progress.is_cancelled() && !unfitted.is_empty() {
            let images: Vec<usize> = unfitted.iter().map(|&k| refined[k].image).collect();
            let mut placed = anchors.clone();
            placed.extend(refined.iter().filter(|r| r.fits()).map(|r| r.image));
            placed.sort_unstable();
            let before = Poses {
                quats: &*quats,
                trans: &*trans,
            };
            let units = image_units(n_img, image_frame);
            // The carried poses are written to the state only as they are
            // chosen, so that a cancel before that leaves the first
            // refinement's, which is what the report then describes.
            let (mut q_carried, mut t_carried) = (q.clone(), t.clone());
            let has_motion = carry::carry_poses(
                &before,
                &mut q_carried,
                &mut t_carried,
                &images,
                &anchors,
                &placed,
                &units,
            );
            if !has_motion {
                (q, t) = (q_carried, t_carried);
            } else {
                let phase = p_again.phase("refine the carried images");
                let after = Poses {
                    quats: &q_carried,
                    trans: &t_carried,
                };
                let reach = carry::carry_reach(&before, &after, &anchors, &placed, &units);
                let (mut q_again, mut t_again) = (q_carried.clone(), t_carried.clone());
                let targets: Vec<u32> = images.iter().map(|&i| i as u32).collect();
                let again = refine(&mut q_again, &mut t_again, &targets, &phase)?;
                drop(phase);
                if !progress.is_cancelled() {
                    for ((&k, &i), again) in unfitted.iter().zip(&images).zip(again) {
                        let pose_carried = (q_carried[i], t_carried[i]);
                        let pose_again = (q_again[i], t_again[i]);
                        match carry::choose_pose(
                            &pose_carried,
                            (&(q[i], t[i]), &refined[k]),
                            (&pose_again, &again),
                            reach.as_ref(),
                        ) {
                            carry::Chosen::First => {}
                            carry::Chosen::Carried => {
                                (q[i], t[i]) = pose_carried;
                                carried.push(i);
                            }
                            carry::Chosen::Again => {
                                (q[i], t[i]) = pose_again;
                                refined[k] = again;
                                carried.push(i);
                                refined_from_carried.push(i);
                            }
                        }
                    }
                }
            }
        }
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
        weakly_linked,
        subset_classes,
        subset_observations: sub_obs,
        passes,
        sigma_px,
        placement_sigma_px,
        refined,
        carried,
        refined_from_carried,
        points: points_out,
        point_at_infinity: is_dir,
        residual_norms,
        inliers,
        end,
    })
}

/// The noise level the images outside the subset are judged at
/// ([`ImageSubsetAdjustment::placement_sigma_px`]): the median, over the
/// observations the subset's last solve ran over in images left fitting, of
/// each residual norm over the median norm expected of it per unit σ
/// ([`norm_per_sigma`]), never under `sigma_px`. `sub_img` and `sub_pt`
/// are the arrays the passes were given.
fn placement_noise(
    sigma_px: f64,
    passes: &AdjustmentPasses,
    sub_img: &[u32],
    sub_pt: &[u32],
) -> f64 {
    let Some((solve, round)) = passes
        .solve
        .as_ref()
        .and_then(|s| Some((s, s.final_round.as_ref()?)))
    else {
        return sigma_px;
    };
    // Each point's observations in that solve, the ones it was fitted to.
    let mut seen = vec![0usize; solve.point_at_infinity.len()];
    for &o in &round.kept {
        seen[sub_pt[o] as usize] += 1;
    }
    let mut levels: Vec<f64> = round
        .kept
        .iter()
        .filter(|&&o| {
            solve.residual_norms[o].is_finite()
                && passes.inclusion.images[sub_img[o] as usize] == ImageClass::Fitting
        })
        .filter_map(|&o| {
            let p = sub_pt[o] as usize;
            let per_sigma = norm_per_sigma(seen[p], solve.point_at_infinity[p])?;
            Some(solve.residual_norms[o] / per_sigma)
        })
        .collect();
    if levels.is_empty() {
        sigma_px
    } else {
        median_in_place(&mut levels).max(sigma_px)
    }
}

/// The median residual norm, per unit per-axis noise, of an observation of a
/// point fitted to `observations` of them: `None` where the point fits its
/// observations exactly, so that they say nothing of the noise.
///
/// The `2k` residual components of a point seen `k` times keep `d = 2k − 3`
/// degrees of freedom, `2k − 2` for a direction, so an observation's squared
/// norm is `d/k` on average, in place of 2. With `d ≥ 2` the residual is read
/// as an isotropic one of that size. With `d = 1`, a position seen twice, each
/// residual lies along one line, across the epipolar line, and its norm is the
/// size of a one-dimensional Gaussian.
fn norm_per_sigma(observations: usize, at_infinity: bool) -> Option<f64> {
    /// The upper quartile of the standard normal distribution: the median size
    /// of a one-dimensional Gaussian of unit spread.
    const NORMAL_UPPER_QUARTILE: f64 = 0.674_489_750_196_081_7;
    let parameters = if at_infinity { 2 } else { 3 };
    let freedom = (2 * observations).checked_sub(parameters)?;
    let mean_square = freedom as f64 / observations as f64;
    match freedom {
        0 => None,
        1 => Some(NORMAL_UPPER_QUARTILE * mean_square.sqrt()),
        _ => Some(MEDIAN_NORM_PER_SIGMA * (mean_square / 2.0).sqrt()),
    }
}

/// The first image whose pose has a component that is not finite.
fn first_pose_not_finite(quats: &[UnitQuaternion<f64>], trans: &[Vector3<f64>]) -> Option<usize> {
    quats.iter().zip(trans).position(|(q, t)| {
        !(q.coords.iter().all(|c| c.is_finite()) && t.iter().all(|c| c.is_finite()))
    })
}

/// The images a caller named, ascending, or their refusal.
fn given_subset(n_img: usize, images: &[u32]) -> Result<Vec<usize>, ImageSubsetAdjustmentError> {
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

/// The images, ascending, of the first `size` units in the random order of
/// `seed`.
fn random_subset(n_img: usize, image_frame: Option<&[u32]>, size: usize, seed: u64) -> Vec<usize> {
    let units = image_units(n_img, image_frame);
    let mut order = random_order(&units.ids, seed);
    order.truncate(size);
    units.images_of(&order)
}

/// The units a subset is chosen in and an image is carried in: the images, or
/// the rig frames.
struct ImageUnits {
    /// Each unit's image or frame index, ascending.
    ids: Vec<u32>,
    /// Each image's unit, a position in `ids`.
    of_image: Vec<u32>,
}

impl ImageUnits {
    /// The images, ascending, of the units at `positions` in `ids`.
    fn images_of(&self, positions: &[usize]) -> Vec<usize> {
        let mut taken = vec![false; self.ids.len()];
        for &u in positions {
            taken[u] = true;
        }
        (0..self.of_image.len())
            .filter(|&i| taken[self.of_image[i] as usize])
            .collect()
    }
}

/// The units of `n_img` images: one per image, or one per distinct entry of
/// `image_frame`, which is as long as the images.
fn image_units(n_img: usize, image_frame: Option<&[u32]>) -> ImageUnits {
    let Some(frames) = image_frame else {
        let ids: Vec<u32> = (0..n_img as u32).collect();
        return ImageUnits {
            of_image: ids.clone(),
            ids,
        };
    };
    let mut ids = frames.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let of_image = frames
        .iter()
        .map(|f| ids.partition_point(|id| id < f) as u32)
        .collect();
    ImageUnits { ids, of_image }
}

/// The positions in `ids` in the random order of `seed`, by [`random_key`]
/// and then the index.
fn random_order(ids: &[u32], seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by_cached_key(|&u| (random_key(seed, u64::from(ids[u])), ids[u]));
    order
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
