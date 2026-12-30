// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Geometric primitives: rotations, rigid transforms, and ray geometry.

pub mod absolute_pose;
pub(crate) mod acos_poly;
pub mod affine_factorization;
pub mod baseline_direction;
pub mod batch_resection;
pub mod bundle_adjust;
pub mod convention;
pub(crate) mod damping;
pub mod epipolar_estimation;
pub mod estimate_intrinsics;
pub mod focal_vote;
pub mod homography_estimation;
pub(crate) mod null_space;
pub(crate) mod polynomial;
pub mod pose_refine;
pub(crate) mod pose_residual;
pub mod pose_verification;
pub mod reconstruction_growth;
pub mod relative_pose;
pub mod reprojection;
pub mod resect_images;
pub mod resect_pose;
pub mod resect_translation;
pub mod rigid_transform;
pub mod rot_quaternion;
pub mod rotation;
pub mod rotation_init;
pub mod rotation_only;
pub mod se3_transform;
pub(crate) mod simd;
pub mod translation_averaging;
pub mod viewing_angle;

pub use batch_resection::{
    resect_images_batch, BatchResection, BatchResectionError, ResectOptions, MAX_RESECTION_IMAGES,
};
pub use bundle_adjust::{
    bundle_adjust_image_subset, bundle_adjust_image_subset_consensus, bundle_adjust_in_passes,
    bundle_adjust_solve, choose_spread_image_subset, classify_images, decide_mismatches,
    decide_tracks, median_noise, refine_image_poses, resect_stuck_images, AdjustmentPasses,
    AdjustmentPassesError, AdjustmentPassesOptions, BaCameras, BaInputError, BundleAdjustment,
    BundleSolveOptions, CameraRelease, ConsensusFlag, ConsensusImage, ConsensusStart,
    DistanceReference, FreePointDecision, FreePointPolicy, ImageAdjustmentParameter, ImageAtBound,
    ImageClass, ImageClassOptions, ImageClassification, ImagePoseRefinement,
    ImagePoseRefinementEnd, ImagePoseRefinementError, ImagePoseRefinementOptions, ImagePrior,
    ImagePriorOptions, ImagePriorWidths, ImageSubset, ImageSubsetAdjustment,
    ImageSubsetAdjustmentEnd, ImageSubsetAdjustmentError, ImageSubsetAdjustmentOptions,
    ImageSubsetConsensus, ImageSubsetConsensusEnd, ImageSubsetConsensusError,
    ImageSubsetConsensusOptions, ImageSubsetConsensusRun, ImageSubsetPoint, Inclusion,
    InclusionInputError, MedianNoise, MedianNoiseOptions, MismatchOptions, MismatchReport,
    ObservationInclusion, PassReport, PassesEnd, PointConstraint, PointConstraints,
    PointConstraintsError, PointInclusion, RoundEnd, RoundReport, SetAsidePoseReport,
    SplineTrendOptions, SpreadImageSubset, SpreadImageSubsetError, StuckResection,
    StuckResectionEnd, StuckResectionOptions, TrackOptions, TrackReport,
    CONSENSUS_START_MAX_ROUNDS, CONSENSUS_START_QUANTILE, DEFAULT_FLAG_SPREAD_SIGMAS,
    DEFAULT_PASS_LOSS_SCALE_SIGMAS, DEFAULT_PROTECTED_LOSS_SCALE,
};
pub use estimate_intrinsics::{
    escalation_reasons, estimate_intrinsics, ColumnPolicy, EscalationReason, IntrinsicsEstimate,
    IntrinsicsOptions,
};
pub use pose_refine::{refine_absolute_pose, PoseRefinement};
pub use pose_verification::{
    repair_poses, verify_poses, PoseRepair, PoseVerification, PoseVerificationError, RepairOptions,
    VerifyOptions,
};
pub use reconstruction_growth::{
    bundle_adjust_point_subset, bundle_adjust_point_subset_at_focals,
    count_observations_of_finite_points, gather_image_correspondences, grow_reconstruction,
    pose_inlier_fraction, resect_images_most_correspondences_first, triangulate_unplaced_points,
    GrowError, GrowOptions, GrowthStepError, ImageCorrespondences, MostCorrespondencesFirstOptions,
    MostCorrespondencesFirstResection, PointSubsetAdjustment, PointSubsetAdjustmentAtFocal,
    PointSubsetAdjustmentAtFocalsError, PointSubsetAdjustmentError, PointSubsetAdjustmentOptions,
    PointSubsetPasses, ReconstructionGrowth, MAX_ADJUSTED_POINTS,
    MAX_ADJUSTED_POINTS_ACROSS_CAMERAS, MAX_COUNTED_IMAGES,
};
pub use relative_pose::{
    decompose_essential_rays, estimate_essential_rays, fit_ray_rotation, EpipolarSide,
    RayEssential, RayEssentialOptions, RayRelativePose, RayRotation, RayRotationOptions,
    MAX_RAY_SAMPLES,
};
pub use reprojection::{inlier_fraction, reprojection_residuals, ReprojectionInputError};
pub use resect_images::{
    resect_image_in_place, resect_images, resect_images_preconditions, ResectImageError,
    ResectImageOptions, ResectImageReport, ResectInPlaceError, ResectSource, ResectTotals,
    ResectedImages, DEFAULT_MAX_CLUSTER_RESIDUAL_PX, MIN_BEARINGS, MIN_OTHER_POSED_IMAGES,
};
pub use resect_pose::{resect_pose, PoseResection, ResectPoseError, ResectPoseOptions};
pub use resect_translation::{resect_translation, TranslationResection};
pub use rigid_transform::RigidTransform;
pub use rot_quaternion::RotQuaternion;
pub use rotation_init::{
    rotation_init, RotationInit, RotationInitError, RotationInitNotPosed, RotationInitOptions,
    RotationInitOutcome,
};
pub use rotation_only::{
    average_rotations, covisible_image_pairs, fit_rotation_only, homography_rotation_edges,
    ray_rotation_edges, rotation_edge_candidates_by_displacement,
    rotation_edge_candidates_by_shared_clusters, AveragedRotations, CovisibleImagePair,
    EdgeCorrespondences, HomographyRotationEdges, HomographyRotationEdgesOptions, RayRotationEdges,
    RayRotationEdgesOptions, RotationEdge, RotationEdgeCandidates,
    RotationEdgeCandidatesByDisplacementOptions, RotationEdgeCandidatesBySharedClustersOptions,
    RotationOnlyError, RotationOnlyFit, MAX_AVERAGING_SWEEPS, MAX_ROTATION_IMAGES,
    MAX_ROTATION_ONLY_CLUSTERS, PAIR_TABLE_PROGRESS_CHUNK,
};
pub use se3_transform::Se3Transform;
