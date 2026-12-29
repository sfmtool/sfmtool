// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Resect Image as an op: one image's pose estimated again against structure
//! held out from it, from the tracks and the workspace's cluster patches.

use sfmtool_core::geometry::{
    resect_image_in_place, resect_images_preconditions, ResectImageError, ResectImageOptions,
    ResectImageReport, ResectInPlaceError, ResectOptions, ResectSource,
};
use sfmtool_core::reconstruction::{PointMap, RowMap};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_params::{ParamPath, Params};
use sfmtool_progress::Progress;

use crate::context::OpContext;
use crate::error::OpError;
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::port::Inputs;
use crate::reconstruction::ReconstructionInput;
use crate::text::{OpText, VersionLabel};

/// The params of Resect Image.
#[derive(Debug, Clone, PartialEq, Params)]
pub struct ResectOneImageOptions {
    /// The image to resect, by its index in the reconstruction. It has to be
    /// given: no image is the default.
    pub image_index: Option<u32>,
    /// How many finite correspondences the image needs for its whole pose to be
    /// estimated. A posed image with fewer has its rotation fitted to its points
    /// at infinity and keeps its position.
    #[param(label = "Min correspondences", range = 1.., advanced)]
    pub min_obs: usize,
    /// The part of the correspondences that the new pose has to put within 3 px.
    /// A pose under it is refused, and the image keeps the one it had.
    #[param(range = 0.0..=1.0)]
    pub accept_gate: f64,
    /// The seed of the random samples that poses are proposed from. The same
    /// seed gives the same answer.
    #[param(advanced)]
    pub seed: u64,
    /// How far the position triangulated from a cluster may project from one of
    /// the cluster's members, in the images that place it. A cluster with a member
    /// farther away gives no correspondence.
    #[param(range = 0.0.., allow_non_finite, unit = "px", advanced)]
    pub max_cluster_residual_px: f64,
}

impl Default for ResectOneImageOptions {
    /// No image, and [`ResectImageOptions::default`].
    fn default() -> Self {
        let ResectImageOptions {
            resect:
                ResectOptions {
                    min_obs,
                    accept_gate,
                    seed,
                },
            max_cluster_residual_px,
        } = ResectImageOptions::default();
        Self {
            image_index: None,
            min_obs,
            accept_gate,
            seed,
            max_cluster_residual_px,
        }
    }
}

impl ResectOneImageOptions {
    /// The settings of the resection of the image.
    fn resection(&self) -> ResectImageOptions {
        ResectImageOptions {
            resect: ResectOptions {
                min_obs: self.min_obs,
                accept_gate: self.accept_gate,
                seed: self.seed,
            },
            max_cluster_residual_px: self.max_cluster_residual_px,
        }
    }
}

/// Resect Image: [`resect_image_in_place()`] on one image of a reconstruction, from
/// its tracks and the workspace's cluster patches together.
///
/// The run asks the cache of its context for the cluster patches first, which
/// builds what the workspace is missing where the cache may: the `.sift` files, the
/// SIFT index and the cluster patches. A run that gets none fails with the reason
/// ([`OpError::NoClusterPatches`]) and does not go on with the tracks alone.
///
/// A reconstruction with point edits not yet merged is materialised, and the output
/// is a reconstruction with none. A run that finishes always has a next version:
/// an estimate that is refused is an error, [`OpError::ResectionRefused`].
///
/// The resection reports nothing of its own and cannot be stopped, so a cancel is
/// read before it and after it. It takes under a second.
#[derive(Debug, Clone, Copy, Default)]
pub struct ResectImage;

impl Op for ResectImage {
    const ID: &'static str = "resect_image";
    type Params = ResectOneImageOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = ResectImageReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Resect Image",
            task_name: "Resect image",
            doc: "Estimate one image's pose again against structure triangulated without it, from \
                  its tracks and the clusters of the workspace's cluster patches, and triangulate \
                  the points it observes again at the new pose. An image with no pose is given one. \
                  The files that the clusters need and the workspace does not have are built first: \
                  the SIFT features, the SIFT index and the cluster patches.",
            good_for: "",
            // The builds poll the flag in every phase but the write of the
            // cluster patches, and the run on either side of the resection,
            // which takes under a second and cannot be stopped.
            cancellable: true,
            cost: CostClass::SlowToBuildClusterPatches,
        }
    }

    fn check_params(_params: &ResectOneImageOptions) -> Result<(), OpError> {
        Ok(())
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        params: &ResectOneImageOptions,
    ) -> Result<(), OpError> {
        target(&inputs.reconstruction.base, params).map(|_| ())
    }

    fn run(
        inputs: ReconstructionInput,
        params: &ResectOneImageOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, ResectImageReport), OpError> {
        <Self as Op>::check(&inputs, params)?;
        let base = &inputs.reconstruction.base;
        let image = target(base, params)?;
        let name = || base.image_set.images[image].name.clone();
        progress.check_cancel()?;
        let (clusters, progress) = ctx.cache.cluster_patches_and_rest(base, progress)?;
        progress.check_cancel()?;
        let clusters = clusters.map_err(OpError::NoClusterPatches)?;
        let (recon, map) = inputs.merged(&progress);
        progress.check_cancel()?;
        let resected = {
            let _phase = progress.phase("resect");
            let source = ResectSource::TracksAndClusters(&clusters);
            resect_image_in_place(&recon, image, source, &params.resection())
        };
        let (next, report) = resected.map_err(|error| match error {
            ResectInPlaceError::Refused(reason) => OpError::ResectionRefused {
                image: name(),
                reason,
            },
            ResectInPlaceError::Resect(error) => OpError::ResectionFailed {
                image: name(),
                problem: error.to_string(),
            },
        })?;
        progress.check_cancel()?;
        // The resection drops a point it can place nowhere and does not say which.
        let rows = {
            let _phase = progress.phase("row map");
            RowMap::by_scan(&recon, &next, None).map_err(|error| OpError::ResectionFailed {
                image: name(),
                problem: error.to_string(),
            })?
        };
        progress.set_fraction(1.0);
        let map = PointMap::Chain(vec![map, PointMap::Rows(rows)]);
        Ok((Replaced::next(next, map), report))
    }

    fn text(_params: &ResectOneImageOptions, report: &ResectImageReport) -> OpText {
        let name = &report.image_name;
        let basename = name.rsplit(['/', '\\']).next().unwrap_or(name);
        OpText {
            label: VersionLabel::then_name_in_parentheses(format!("Resected {basename}")),
            outcome: outcome(report),
            sentence: None,
        }
    }
}

/// The image of `recon` that `params` name, where it can be resected.
fn target(recon: &SfmrReconstruction, params: &ResectOneImageOptions) -> Result<usize, OpError> {
    let path = || ParamPath::root().key("image_index");
    let Some(image) = params.image_index else {
        return Err(OpError::NoImageGiven { path: path() });
    };
    let image = image as usize;
    match resect_images_preconditions(recon, &[image]) {
        Ok(()) => Ok(image),
        Err(ResectImageError::ImageOutOfRange { index, count }) => Err(OpError::NoSuchImage {
            path: path(),
            port: ReconstructionInput::PORTS[0].name,
            image: index,
            image_count: count,
        }),
        Err(ResectImageError::TooFewPosedImages(others)) => {
            Err(OpError::TooFewPosedImages { others })
        }
        Err(error) => Err(OpError::ResectionFailed {
            image: recon.image_set.images[image].name.clone(),
            problem: error.to_string(),
        }),
    }
}

/// What the estimate did: `214 pts (147 finite tracks, 3 tracks at infinity, 64
/// clusters), inliers 198/214 (0.93; 137 finite tracks, 3 tracks at infinity, 58
/// clusters), rotation 12.40°, translation 0.081 (scene-scale), 190
/// re-triangulated; clusters 80 considered, 12 skipped, 2 untracked, 4 failed to
/// triangulate, 6 inconsistent`.
///
/// The translation is in scene-scale units where the reconstruction has a
/// camera-to-structure distance to divide by, and in its own units where it does
/// not. An image that had no pose has none to measure the move from, so in place of
/// the rotation and the translation it is said to be `registered`.
fn outcome(report: &ResectImageReport) -> String {
    let moved = match (report.rotation_deg, report.translation) {
        (Some(rotation), Some(translation)) => {
            let translation = match report.translation_scene {
                Some(scaled) => format!("{scaled:.3} (scene-scale)"),
                None => format!("{translation:.3}"),
            };
            format!("rotation {rotation:.2}°, translation {translation}")
        }
        _ => "registered".to_string(),
    };
    format!(
        "{} pts ({} finite tracks, {} tracks at infinity, {} clusters), inliers {}/{} ({:.2}; \
         {} finite tracks, {} tracks at infinity, {} clusters), {moved}, {} re-triangulated; \
         clusters {} considered, {} skipped, {} untracked, {} failed to triangulate, {} \
         inconsistent",
        report.correspondences,
        report.track_correspondences - report.bearing_correspondences,
        report.bearing_correspondences,
        report.cluster_correspondences,
        report.inliers,
        report.correspondences,
        report.inlier_fraction,
        report.track_inliers - report.bearing_inliers,
        report.bearing_inliers,
        report.cluster_inliers,
        report.retriangulated,
        report.clusters_considered,
        report.clusters_skipped,
        report.clusters_untracked,
        report.clusters_failed,
        report.clusters_inconsistent,
    )
}
