// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Why an op did not run.

use std::fmt;

use sfmtool_core::analysis::covered_by_finer::CoveredByFinerError;
use sfmtool_core::bench::{
    EvaluateError, ExpandTrackViewsError, FillSurfaceGapsError, NormalError, PatchCoverError,
    RefineNormalsError, SiftIndexAbsent,
};
use sfmtool_core::reconstruction::colour_model::ColourCalibrationError;
use sfmtool_core::reconstruction::prune_covered::PruneCoveredError;
use sfmtool_core::workspace::cache::WorkspaceCacheError;
use sfmtool_params::{ParamPath, ParamsError};
use sfmtool_progress::Cancelled;

use crate::object::ObjectType;

/// Why an op refused to run, or failed.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum OpError {
    /// A param is of the wrong type, out of its range or unknown; the
    /// error names its path.
    Params(ParamsError),
    /// The op was given a different count of objects than it has ports.
    PortCount {
        /// The op's count of ports.
        expected: usize,
        /// The count of objects given.
        got: usize,
    },
    /// An object of another type was given for a port.
    WrongObjectType {
        /// The port's name.
        port: &'static str,
        /// The port's object type.
        expected: ObjectType,
        /// The object type given.
        got: ObjectType,
    },
    /// A param names a point by an index that names no live point of the
    /// input: a deleted or replaced one, or one past the last.
    NoSuchPoint {
        /// The path of the index in the params, `point_indexes[1]`.
        path: ParamPath,
        /// The input port whose object the index numbers.
        port: &'static str,
        /// The index given.
        point: u32,
    },
    /// Resect Image was given no image to resect.
    NoImageGiven {
        /// The path of the image's index in the params, `image_index`.
        path: ParamPath,
    },
    /// A param names an image by an index past the input's last.
    NoSuchImage {
        /// The path of the index in the params, `image_index`.
        path: ParamPath,
        /// The input port whose object the index numbers.
        port: &'static str,
        /// The index given.
        image: usize,
        /// How many images the object has.
        image_count: usize,
    },
    /// Resect Image was asked for an image with fewer than
    /// [`MIN_OTHER_POSED_IMAGES`](sfmtool_core::geometry::MIN_OTHER_POSED_IMAGES)
    /// other posed images.
    TooFewPosedImages {
        /// How many others are posed.
        others: usize,
    },
    /// Resect Image made no pose for the image that it accepts.
    ResectionRefused {
        /// The image's name.
        image: String,
        /// Why.
        reason: String,
    },
    /// Resect Image could not read what the resection needs, such as the
    /// `.sift` file of an observation.
    ResectionFailed {
        /// The image's name.
        image: String,
        /// What went wrong.
        problem: String,
    },
    /// The workspace has no cluster patches of the reconstruction's images, and
    /// the run could not build them.
    NoClusterPatches(SiftIndexAbsent),
    /// The workspace's cache could not answer what the op asked it for, such
    /// as a photograph that is not there. Never
    /// [`WorkspaceCacheError::Cancelled`], which converts to
    /// [`OpError::Cancelled`].
    WorkspaceCache(WorkspaceCacheError),
    /// The run was asked to stop, and it did, so it wrote nothing. Every
    /// op's own cancelled error converts to this one.
    Cancelled,
    /// A normal step refused the track or its settings, or failed.
    Normal(NormalError),
    /// Refine All Normals refused the reconstruction or its settings, or
    /// failed.
    RefineNormals(RefineNormalsError),
    /// Expand All Track Views has every source of views switched off, so
    /// there is nothing to ask for views.
    NoViewSource {
        /// The path of a source's switch in the params: `geometry.enabled`,
        /// the first of them.
        path: ParamPath,
    },
    /// Expand All Track Views refused the reconstruction or its settings, or
    /// failed.
    ExpandTrackViews(ExpandTrackViewsError),
    /// Fill Surface Gaps refused the reconstruction or its settings, or failed.
    FillSurfaceGaps(FillSurfaceGapsError),
    /// Build Patch Cover refused the reconstruction or its settings, or failed.
    PatchCover(PatchCoverError),
    /// Calibrate Colour Model or Calibrate Images Not Calibrated refused the
    /// reconstruction or its settings, or failed.
    ColourCalibration(ColourCalibrationError),
    /// Prune Covered Observations refused the reconstruction or its
    /// settings.
    PruneCovered(PruneCoveredError),
    /// Convert to Patch Surfaces was given a reconstruction that holds patch
    /// surfaces.
    HoldsPatchSurfaces,
    /// Convert to Patch Surfaces was given a reconstruction whose points have
    /// no patch frames.
    NoFramesForPatchSurfaces,
    /// Drop Patch Surfaces was given a reconstruction that holds none.
    NoPatchSurfaces,
    /// Drop Colour Model was given a reconstruction that holds the identity
    /// model.
    IdentityColourModel,
    /// Core does not support the operation on the reconstruction, in core's
    /// words.
    Unsupported(String),
    /// A photograph that the run had opened could not be read while it
    /// rendered from it, in core's words.
    Photograph(String),
    /// A run finished and gave something on an output port that the caller does
    /// not take, such as a new object where it takes the next version of a
    /// reconstruction: a fault of the op or of the caller, not of the request.
    UnexpectedOutput {
        /// The op's id.
        op: &'static str,
        /// The output port's name.
        port: &'static str,
        /// What the run gave there, in words.
        got: String,
    },
}

impl OpError {
    /// The setting the refusal names, by its path in the params, and what is
    /// wrong with it without that path, for a surface that shows the setting
    /// itself; `None` for an error that does not say which setting it is about,
    /// or is about the input.
    pub fn setting(&self) -> Option<(ParamPath, String)> {
        let path = match self {
            OpError::Params(e) => e.path().clone(),
            OpError::NoSuchPoint { path, .. }
            | OpError::NoImageGiven { path }
            | OpError::NoSuchImage { path, .. }
            | OpError::NoViewSource { path } => path.clone(),
            OpError::PruneCovered(PruneCoveredError::BadFootprintFraction(_)) => {
                ParamPath::root().key("footprint_fraction")
            }
            OpError::PruneCovered(PruneCoveredError::ZeroMinObservations) => {
                ParamPath::root().key("min_observations")
            }
            OpError::FillSurfaceGaps(FillSurfaceGapsError::BadOption { name, .. })
            | OpError::PatchCover(PatchCoverError::BadOption { name, .. }) => {
                ParamPath::root().key(name)
            }
            // The error's text says first that an option of the calibration is
            // wrong, which the setting's own place says already.
            OpError::ColourCalibration(ColourCalibrationError::Options { name, why }) => {
                return Some((ParamPath::root().key(name), why.clone()));
            }
            _ => return None,
        };
        let text = match self {
            OpError::Params(e) => e.to_string(),
            e => e.to_string(),
        };
        let named = format!("`{path}`: ");
        let text = text.strip_prefix(&named).unwrap_or(&text).to_string();
        Some((path, text))
    }

    /// What the error says of the one reconstruction the op was given, as the
    /// words that follow its name ("holds no patch surfaces"); `None` for any
    /// other error.
    fn of_the_reconstruction(&self) -> Option<&'static str> {
        match self {
            OpError::HoldsPatchSurfaces => Some("already holds patch surfaces"),
            OpError::NoFramesForPatchSurfaces => {
                Some("has no patch frames for a patch surface to be stated against")
            }
            OpError::NoPatchSurfaces => Some("holds no patch surfaces"),
            OpError::IdentityColourModel => Some(
                "holds the identity colour model: no image is calibrated and no camera has a \
                 vignetting curve or a response",
            ),
            _ => None,
        }
    }

    /// The error's text with `name` in the place of "the reconstruction", for
    /// an error whose text starts with those words and says what that
    /// reconstruction holds or lacks; `None` for any other error.
    pub fn with_name(&self, name: &str) -> Option<String> {
        let said = self.of_the_reconstruction()?;
        Some(format!("{name} {said}"))
    }

    /// Whether the op refused the request, its settings or its inputs, or a
    /// run of them that would need too much memory: the same request is refused
    /// again until one of them changes. `false` for a run that failed or was
    /// cancelled, for views that the kernel was not given, and for what the
    /// workspace's cache could not answer.
    ///
    /// The kind alone decides, not when the run found it: Refine All Normals
    /// refuses some settings only once it knows the photographs' channels.
    pub fn is_refusal(&self) -> bool {
        match self {
            OpError::Params(_)
            | OpError::PortCount { .. }
            | OpError::WrongObjectType { .. }
            | OpError::NoSuchPoint { .. }
            | OpError::NoImageGiven { .. }
            | OpError::NoSuchImage { .. }
            | OpError::TooFewPosedImages { .. }
            | OpError::ResectionRefused { .. }
            | OpError::HoldsPatchSurfaces
            | OpError::NoFramesForPatchSurfaces
            | OpError::NoPatchSurfaces
            | OpError::IdentityColourModel
            | OpError::Unsupported(_)
            | OpError::NoViewSource { .. } => true,
            OpError::WorkspaceCache(_)
            | OpError::NoClusterPatches(_)
            | OpError::ResectionFailed { .. }
            | OpError::Photograph(_)
            | OpError::UnexpectedOutput { .. }
            | OpError::Cancelled => false,
            OpError::Normal(e) => match e {
                NormalError::ClusterStage
                | NormalError::NoPatchFrame
                | NormalError::AtInfinity
                | NormalError::TooFewObservations(_)
                | NormalError::BadGrownPlaneOption(_)
                | NormalError::BadMaskedPlaneOption(_)
                | NormalError::Evaluate(EvaluateError::TooLarge { .. }) => true,
                NormalError::Tilt(_)
                | NormalError::Evaluate(_)
                | NormalError::Photograph(_)
                | NormalError::Cancelled => false,
            },
            OpError::RefineNormals(e) => match e {
                RefineNormalsError::NoKeypoints
                | RefineNormalsError::NoPatchFrames
                | RefineNormalsError::NoPosedImage
                | RefineNormalsError::ImageOutOfRange { .. }
                | RefineNormalsError::BadOption(_)
                | RefineNormalsError::TooLarge { .. }
                | RefineNormalsError::PointOutOfRange { .. } => true,
                RefineNormalsError::ViewsMissing { .. }
                | RefineNormalsError::Photograph(_)
                | RefineNormalsError::Cancelled => false,
            },
            OpError::ExpandTrackViews(e) => match e {
                ExpandTrackViewsError::NoSource
                | ExpandTrackViewsError::BadMinRelativeZncc(_)
                | ExpandTrackViewsError::BadMinRelativeZnccLongMove(_)
                | ExpandTrackViewsError::BadConstellationTarget(_)
                | ExpandTrackViewsError::BadMinInliers(_)
                | ExpandTrackViewsError::NoKeypoints
                | ExpandTrackViewsError::NoPatchFrames
                | ExpandTrackViewsError::NoPosedImage
                | ExpandTrackViewsError::ImageOutOfRange { .. } => true,
                ExpandTrackViewsError::ViewsMissing { .. }
                | ExpandTrackViewsError::SiftIndexImages { .. }
                | ExpandTrackViewsError::Photograph(_)
                | ExpandTrackViewsError::Cancelled => false,
            },
            OpError::FillSurfaceGaps(e) => match e {
                FillSurfaceGapsError::NoKeypoints
                | FillSurfaceGapsError::NoPatchFrames
                | FillSurfaceGapsError::NoPatchSurfaces
                | FillSurfaceGapsError::BadPatchSurface(_)
                | FillSurfaceGapsError::NoPosedImage
                | FillSurfaceGapsError::ImageOutOfRange { .. }
                | FillSurfaceGapsError::BadOption { .. }
                | FillSurfaceGapsError::BadMaskedPlaneOption(_) => true,
                FillSurfaceGapsError::ViewsMissing { .. }
                | FillSurfaceGapsError::Photograph(_)
                | FillSurfaceGapsError::Cancelled => false,
            },
            OpError::PatchCover(e) => match e {
                PatchCoverError::NoKeypoints
                | PatchCoverError::NoPatchFrames
                | PatchCoverError::NoPosedImage
                | PatchCoverError::ImageOutOfRange { .. }
                | PatchCoverError::BadColumns(_)
                | PatchCoverError::BadOption { .. } => true,
                PatchCoverError::ViewsMissing { .. }
                | PatchCoverError::Photograph(_)
                | PatchCoverError::Cancelled => false,
            },
            OpError::ColourCalibration(e) => match e {
                ColourCalibrationError::Options { .. }
                | ColourCalibrationError::NoInlineKeypoints
                | ColourCalibrationError::PatchFrames(_)
                | ColourCalibrationError::NoPatchFrames
                | ColourCalibrationError::NoPosedImage
                | ColourCalibrationError::ImageOutOfRange { .. }
                | ColourCalibrationError::NoSettledCalibration
                | ColourCalibrationError::EveryImageCalibrated { .. } => true,
                // What a caller of the kernel gave it beside the reconstruction,
                // or a result that the reconstruction cannot store.
                ColourCalibrationError::ViewCount { .. }
                | ColourCalibrationError::LeftOutViewCount { .. }
                | ColourCalibrationError::ModelSize { .. }
                | ColourCalibrationError::ConnectedSetCount { .. }
                | ColourCalibrationError::HeldOutLeftover { .. }
                | ColourCalibrationError::HeldOutRecordVarianceRatio { .. }
                | ColourCalibrationError::ViewDirectionTerms
                | ColourCalibrationError::Model(_)
                | ColourCalibrationError::Photograph(_)
                | ColourCalibrationError::Cancelled => false,
            },
            OpError::PruneCovered(e) => match e {
                PruneCoveredError::NoPatchFrames
                | PruneCoveredError::NoKeypoints
                | PruneCoveredError::NoPosedImages
                | PruneCoveredError::BadFootprintFraction(_)
                | PruneCoveredError::ZeroMinObservations
                | PruneCoveredError::Rule(
                    CoveredByFinerError::BadRatio(_) | CoveredByFinerError::BadMinFineRadius(_),
                ) => true,
                // Rows that the prune itself built wrongly.
                PruneCoveredError::Rule(
                    CoveredByFinerError::LengthMismatch { .. }
                    | CoveredByFinerError::OwnerOutOfRange { .. }
                    | CoveredByFinerError::Reach(_)
                    | CoveredByFinerError::Cancelled,
                )
                | PruneCoveredError::Cancelled => false,
            },
        }
    }

    /// The same error where the params are themselves at `at` in a larger
    /// value: a path it names in the params is under `at`.
    pub fn under(self, at: &ParamPath) -> Self {
        match self {
            OpError::Params(e) => OpError::Params(e.under(at)),
            OpError::NoSuchPoint { path, port, point } => OpError::NoSuchPoint {
                path: at.join(&path),
                port,
                point,
            },
            OpError::NoImageGiven { path } => OpError::NoImageGiven {
                path: at.join(&path),
            },
            OpError::NoSuchImage {
                path,
                port,
                image,
                image_count,
            } => OpError::NoSuchImage {
                path: at.join(&path),
                port,
                image,
                image_count,
            },
            OpError::NoViewSource { path } => OpError::NoViewSource {
                path: at.join(&path),
            },
            e => e,
        }
    }
}

impl fmt::Display for OpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpError::Params(e) => write!(f, "bad params: {e}"),
            OpError::PortCount { expected, got } => write!(
                f,
                "the op takes {expected} object(s), one per port, but was given {got}"
            ),
            OpError::WrongObjectType {
                port,
                expected,
                got,
            } => write!(f, "port `{port}` takes a {expected}, not a {got}"),
            OpError::NoSuchPoint { path, port, point } => write!(
                f,
                "`{path}`: the reconstruction on port `{port}` has no point {point}"
            ),
            OpError::NoImageGiven { path } => {
                write!(f, "`{path}`: no image is given; give the index of one")
            }
            OpError::NoSuchImage {
                path,
                port,
                image,
                image_count,
            } => write!(
                f,
                "`{path}`: the reconstruction on port `{port}` has {image_count} images and no \
                 image {image}"
            ),
            OpError::TooFewPosedImages { .. } => write!(
                f,
                "fewer than three other images of this reconstruction are posed. Two cameras \
                 fix structure only up to their own degenerate freedoms, so re-estimating a pose \
                 against them would measure the pair rather than the scene"
            ),
            OpError::ResectionRefused { image, reason } => {
                write!(f, "no new pose for {image}: {reason}")
            }
            OpError::ResectionFailed { image, problem } => {
                write!(f, "cannot resect {image}: {problem}")
            }
            OpError::NoClusterPatches(why) => write!(
                f,
                "the workspace has no cluster patches of these images: {}",
                match why {
                    SiftIndexAbsent::NotBuilt =>
                        "they are not built, and this run may not build them",
                    SiftIndexAbsent::NoFeatures => "no image has SIFT features to make them from",
                    SiftIndexAbsent::NotWritable =>
                        "the files they are made from cannot be written in it",
                }
            ),
            OpError::WorkspaceCache(e) => e.fmt(f),
            OpError::Cancelled => write!(
                f,
                "the operation was asked to stop before it had an answer, so nothing was written"
            ),
            OpError::Normal(e) => e.fmt(f),
            OpError::RefineNormals(e) => e.fmt(f),
            OpError::NoViewSource { path } => write!(
                f,
                "`{path}`: no source of views is switched on, so there is nothing to ask \
                 for views; switch one on"
            ),
            OpError::ExpandTrackViews(e) => e.fmt(f),
            OpError::FillSurfaceGaps(e) => e.fmt(f),
            OpError::PatchCover(e) => e.fmt(f),
            OpError::ColourCalibration(e) => e.fmt(f),
            OpError::PruneCovered(e) => e.fmt(f),
            OpError::HoldsPatchSurfaces
            | OpError::NoFramesForPatchSurfaces
            | OpError::NoPatchSurfaces
            | OpError::IdentityColourModel => write!(
                f,
                "the reconstruction {}",
                self.of_the_reconstruction().unwrap_or_default()
            ),
            OpError::Unsupported(why) | OpError::Photograph(why) => f.write_str(why),
            OpError::UnexpectedOutput { op, port, got } => write!(
                f,
                "the op {op} gave {got} on its output port `{port}`, which cannot be used here"
            ),
        }
    }
}

impl std::error::Error for OpError {}

impl From<ParamsError> for OpError {
    fn from(e: ParamsError) -> Self {
        OpError::Params(e)
    }
}

impl From<Cancelled> for OpError {
    fn from(_: Cancelled) -> Self {
        OpError::Cancelled
    }
}

impl From<WorkspaceCacheError> for OpError {
    fn from(e: WorkspaceCacheError) -> Self {
        match e {
            WorkspaceCacheError::Cancelled => OpError::Cancelled,
            e => OpError::WorkspaceCache(e),
        }
    }
}

impl From<NormalError> for OpError {
    fn from(e: NormalError) -> Self {
        match e {
            NormalError::Cancelled => OpError::Cancelled,
            e => OpError::Normal(e),
        }
    }
}

impl From<RefineNormalsError> for OpError {
    fn from(e: RefineNormalsError) -> Self {
        match e {
            RefineNormalsError::Cancelled => OpError::Cancelled,
            e => OpError::RefineNormals(e),
        }
    }
}

/// With every source of views switched off, the refusal names the switch.
impl From<ExpandTrackViewsError> for OpError {
    fn from(e: ExpandTrackViewsError) -> Self {
        match e {
            ExpandTrackViewsError::Cancelled => OpError::Cancelled,
            ExpandTrackViewsError::NoSource => OpError::NoViewSource {
                path: ParamPath::root().key("geometry").key("enabled"),
            },
            e => OpError::ExpandTrackViews(e),
        }
    }
}

impl From<FillSurfaceGapsError> for OpError {
    fn from(e: FillSurfaceGapsError) -> Self {
        match e {
            FillSurfaceGapsError::Cancelled => OpError::Cancelled,
            e => OpError::FillSurfaceGaps(e),
        }
    }
}

impl From<PatchCoverError> for OpError {
    fn from(e: PatchCoverError) -> Self {
        match e {
            PatchCoverError::Cancelled => OpError::Cancelled,
            e => OpError::PatchCover(e),
        }
    }
}

impl From<ColourCalibrationError> for OpError {
    fn from(e: ColourCalibrationError) -> Self {
        match e {
            ColourCalibrationError::Cancelled => OpError::Cancelled,
            e => OpError::ColourCalibration(e),
        }
    }
}

impl From<PruneCoveredError> for OpError {
    fn from(e: PruneCoveredError) -> Self {
        match e {
            PruneCoveredError::Cancelled => OpError::Cancelled,
            e => OpError::PruneCovered(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn under_moves_every_path_into_the_params_and_no_other() {
        let at = ParamPath::root().key("params");
        let point = |path| OpError::NoSuchPoint {
            path,
            port: "reconstruction",
            point: 7,
        };
        let index = ParamPath::root().key("point_indexes").index(1);
        assert_eq!(
            point(index.clone()).under(&at),
            point(at.key("point_indexes").index(1))
        );
        assert_eq!(
            OpError::NoViewSource {
                path: index.clone()
            }
            .under(&at),
            OpError::NoViewSource {
                path: at.join(&index)
            }
        );
        assert_eq!(OpError::Cancelled.under(&at), OpError::Cancelled);
    }

    /// A refusal of a setting gives the setting's path and the reason without
    /// it, whether the error's own text writes the path or not, and a refusal
    /// of the input gives none.
    #[test]
    fn a_refused_setting_is_named_apart_from_the_reason() {
        use crate::{
            BuildPatchCover, CalibrateColourModel, DynOp, ExpandAllTrackViews, FillSurfaceGaps,
            PruneCoveredObservations,
        };
        use sfmtool_params::serde_json::json;
        let prune: &dyn DynOp = &PruneCoveredObservations;
        let expand: &dyn DynOp = &ExpandAllTrackViews;
        let fill: &dyn DynOp = &FillSurfaceGaps;
        let cover: &dyn DynOp = &BuildPatchCover;
        let calibrate: &dyn DynOp = &CalibrateColourModel;
        for (op, params, path, why) in [
            (prune, json!({ "ratio": 0.5 }), "ratio", "0.5 is outside"),
            (
                prune,
                json!({ "footprint_fraction": 0 }),
                "footprint_fraction",
                "the footprint fraction must be",
            ),
            (
                expand,
                json!({ "geometry": { "enabled": false }, "sift_index": { "enabled": false } }),
                "geometry.enabled",
                "no source of views is switched on",
            ),
            (
                fill,
                json!({ "min_separation": 4 }),
                "max_separation",
                "max_separation is 3, and it must be min_separation or more",
            ),
            (
                cover,
                json!({ "min_zncc": 1 }),
                "min_zncc",
                "min_zncc is 1, and it must be above 0 and under 1",
            ),
            (
                calibrate,
                json!({ "trim_share": 0 }),
                "trim_share",
                "trim_share is 0; it must be greater than 0",
            ),
        ] {
            let error = op.check_params(&params).expect_err("refused");
            let (at, reason) = error.setting().expect("a setting");
            assert_eq!(at.to_string(), path);
            assert!(reason.starts_with(why), "{path}: {reason}");
        }
        assert_eq!(
            OpError::PruneCovered(PruneCoveredError::NoPatchFrames).setting(),
            None
        );
    }

    /// An error about the reconstruction reads with a name in its place, and
    /// any other has no such text.
    #[test]
    fn a_name_takes_the_place_of_the_reconstruction() {
        for error in [
            OpError::HoldsPatchSurfaces,
            OpError::NoFramesForPatchSurfaces,
            OpError::NoPatchSurfaces,
            OpError::IdentityColourModel,
        ] {
            let text = error.to_string();
            let rest = text.strip_prefix("the reconstruction ").expect(&text);
            assert_eq!(error.with_name("bull"), Some(format!("bull {rest}")));
        }
        assert_eq!(
            OpError::NoPatchSurfaces.with_name("bull").as_deref(),
            Some("bull holds no patch surfaces")
        );
        let other = OpError::PruneCovered(PruneCoveredError::NoPatchFrames);
        assert_eq!(other.with_name("bull"), None);
    }

    /// The kinds a surface has to tell apart: what the user asked for, and
    /// what went wrong while it ran.
    #[test]
    fn a_refusal_is_told_from_a_failure_by_its_kind() {
        use sfmtool_core::bench::WorkingCause;
        use sfmtool_core::camera::PhotographReadError;
        let photograph = || PhotographReadError::NotFound {
            path: "missing.jpg".into(),
        };
        for refusal in [
            OpError::RefineNormals(RefineNormalsError::TooLarge {
                cause: WorkingCause::Setting("resolution".into()),
                bytes: 2,
                budget: 1,
            }),
            OpError::RefineNormals(RefineNormalsError::NoKeypoints),
            OpError::ExpandTrackViews(ExpandTrackViewsError::NoPosedImage),
            OpError::FillSurfaceGaps(FillSurfaceGapsError::NoPatchSurfaces),
            OpError::PatchCover(PatchCoverError::NoKeypoints),
            OpError::PruneCovered(PruneCoveredError::NoPatchFrames),
            OpError::HoldsPatchSurfaces,
            OpError::NoFramesForPatchSurfaces,
            OpError::NoPatchSurfaces,
            OpError::IdentityColourModel,
            OpError::Unsupported("no".into()),
            OpError::PruneCovered(PruneCoveredError::Rule(CoveredByFinerError::BadRatio(0.5))),
            OpError::Normal(NormalError::AtInfinity),
            OpError::Normal(NormalError::Evaluate(EvaluateError::TooLarge {
                bytes: 2,
                budget: 1,
            })),
        ] {
            assert!(refusal.is_refusal(), "{refusal}");
        }
        for failure in [
            OpError::Cancelled,
            OpError::WorkspaceCache(WorkspaceCacheError::SuppliedPhotographs {
                photographs: 1,
                images: 2,
            }),
            OpError::RefineNormals(RefineNormalsError::Photograph(photograph())),
            OpError::ExpandTrackViews(ExpandTrackViewsError::Photograph(photograph())),
            OpError::ExpandTrackViews(ExpandTrackViewsError::SiftIndexImages {
                keypoints: 1,
                forest: 2,
                expected: 2,
            }),
            OpError::FillSurfaceGaps(FillSurfaceGapsError::Photograph(photograph())),
            OpError::PatchCover(PatchCoverError::Photograph(photograph())),
            OpError::Normal(NormalError::Photograph(photograph())),
            OpError::Photograph("changed".into()),
            OpError::UnexpectedOutput {
                op: "op",
                port: "mesh",
                got: "nothing".into(),
            },
            OpError::PruneCovered(PruneCoveredError::Rule(
                CoveredByFinerError::OwnerOutOfRange {
                    row: 0,
                    owner: 1,
                    owner_count: 1,
                },
            )),
            OpError::RefineNormals(RefineNormalsError::ViewsMissing {
                got: 0,
                expected: 1,
            }),
        ] {
            assert!(!failure.is_refusal(), "{failure}");
        }
    }
}
