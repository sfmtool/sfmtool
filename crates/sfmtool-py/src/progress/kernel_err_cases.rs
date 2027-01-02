// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `_kernel_err_cases`: the exception [`kernel_err`] raises for each way each
//! error type it takes reports a cancel, a failed photograph read or a refusal
//! of the caller's input, so that tests can check the mapping without
//! cancelling a kernel part-way through a run; and the one [`op_err`] raises
//! for an op's output that `sfmtool.ops.run` cannot return, which no registered
//! op gives.
//!
//! Internal (its name has a leading `_`), beside `_replay` because it exists to
//! check that a cancelled `Progress` surfaces as `InterruptedError`: a binding
//! given a `Progress` cancelled before the call refuses at entry and never
//! reaches its kernel's error, and a cancel during a run races the kernel's
//! own end. It is what `tests/rust_bindings/progress/` calls. No caller
//! outside the tests uses it.

use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::types::PyTuple;

use sfmtool_core::bench::geometry_search::GeometrySearchError;
use sfmtool_core::bench::normal::NormalError;
use sfmtool_core::bench::refine_normals::RefineNormalsError;
use sfmtool_core::bench::refit_points::RefitPointsError;
use sfmtool_core::bench::track_at_pixel::TrackAtPixelError;
use sfmtool_core::bench::{
    DepthLayerError, EvaluateError, ExpandTrackViewsError, FarFieldError, FillSurfaceGapsError,
    FitError, NearbyTracksError, PatchCoverError, PatchReadError, StageError, WorkingCause,
};
use sfmtool_core::camera::PhotographReadError;
use sfmtool_core::features::optical_flow::OpticalFlowError;
use sfmtool_core::patch::cloud::PatchCloudError;
use sfmtool_core::patch::keypoint_localize::LocalizeError;
use sfmtool_core::patch::spawn::SpawnError;
use sfmtool_core::patch::stored_bitmap::CloudRenderError;
use sfmtool_core::patch::{PatchInputError, PatchKernelError};
use sfmtool_core::reconstruction::add_image_to_tracks::AddImageToTracksError;
use sfmtool_core::reconstruction::colour_model::ColourCalibrationError;
use sfmtool_core::reconstruction::inconsistent_colour::{
    ClearInconsistentColourError, ColourResidualError,
};
use sfmtool_core::reconstruction::prune_covered::PruneCoveredError;
use sfmtool_core::spherical::consensus_atlas::ConsensusAtlasBatchError;
use sfmtool_core::spherical::per_tile_source_stack::BuildError;
use sfmtool_core::spherical::photometric_ransac::RansacPhotometricError;
use sfmtool_ops::OpError;

use crate::helpers::kernel_err;
use crate::ops::op_err;

/// A photograph read that failed for a reason other than a cancel.
/// An image index past the views, the input error the patch kernels refuse.
fn view_out_of_range() -> PatchInputError {
    PatchInputError::ViewOutOfRange {
        argument: "patch_views[0]".to_string(),
        view: 3,
        views: 2,
    }
}

fn not_found() -> PhotographReadError {
    PhotographReadError::NotFound {
        path: PathBuf::from("missing.jpg"),
    }
}

/// A list of `(type, error, expected, exception)` tuples, one per error value
/// listed here: `type` names the error type, `error` is the Rust expression
/// that built the value, `expected` is `"cancelled"`, `"photograph"` or
/// `"input"` for the way the value reports its failure, and `exception` is the
/// exception [`kernel_err`] makes of it. The last two, an
/// [`OpError::Photograph`] and one whose `expected` is `"op_fault"`, hold the
/// exception [`op_err`] makes.
///
/// The values are listed by hand from the core error enums, not from the table
/// `kernel_err`'s mapping is declared in, so a cancel that table leaves out is
/// one this list catches.
#[pyfunction(name = "_kernel_err_cases")]
pub(super) fn kernel_err_cases(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyTuple>>> {
    use PhotographReadError::Cancelled as ReadCancelled;

    let mut cases = Vec::new();
    macro_rules! case {
        ($ty:ident, $expected:literal, $e:expr) => {
            case!($ty, $expected, $e, kernel_err)
        };
        ($ty:ident, $expected:literal, $e:expr, $raise:path) => {{
            let e: $ty = $e;
            cases.push(PyTuple::new(
                py,
                [
                    stringify!($ty).into_pyobject(py)?.into_any(),
                    stringify!($e).into_pyobject(py)?.into_any(),
                    $expected.into_pyobject(py)?.into_any(),
                    $raise(e).into_value(py).into_bound(py).into_any(),
                ],
            )?);
        }};
    }

    case!(PhotographReadError, "cancelled", ReadCancelled);
    case!(PhotographReadError, "photograph", not_found());

    case!(
        DepthLayerError,
        "cancelled",
        DepthLayerError::Photograph(ReadCancelled)
    );
    case!(
        DepthLayerError,
        "photograph",
        DepthLayerError::Photograph(not_found())
    );

    case!(EvaluateError, "cancelled", EvaluateError::Cancelled);
    case!(
        EvaluateError,
        "cancelled",
        EvaluateError::Photograph(ReadCancelled)
    );
    case!(
        EvaluateError,
        "photograph",
        EvaluateError::Photograph(not_found())
    );
    case!(EvaluateError, "input", EvaluateError::NoPatchFrame);

    case!(FitError, "cancelled", FitError::Cancelled);
    case!(FitError, "cancelled", FitError::Photograph(ReadCancelled));
    case!(FitError, "photograph", FitError::Photograph(not_found()));
    case!(FitError, "input", FitError::NoPatchFrame);

    case!(
        GeometrySearchError,
        "cancelled",
        GeometrySearchError::Cancelled
    );
    case!(
        GeometrySearchError,
        "cancelled",
        GeometrySearchError::Photograph(ReadCancelled)
    );
    case!(
        GeometrySearchError,
        "photograph",
        GeometrySearchError::Photograph(not_found())
    );

    case!(
        ExpandTrackViewsError,
        "cancelled",
        ExpandTrackViewsError::Cancelled
    );
    case!(
        ExpandTrackViewsError,
        "cancelled",
        ExpandTrackViewsError::Photograph(ReadCancelled)
    );
    case!(
        ExpandTrackViewsError,
        "photograph",
        ExpandTrackViewsError::Photograph(not_found())
    );
    case!(
        ExpandTrackViewsError,
        "input",
        ExpandTrackViewsError::NoKeypoints
    );

    case!(FarFieldError, "cancelled", FarFieldError::Cancelled);
    case!(
        FarFieldError,
        "cancelled",
        FarFieldError::Photograph(ReadCancelled)
    );
    case!(
        FarFieldError,
        "photograph",
        FarFieldError::Photograph(not_found())
    );

    case!(
        FillSurfaceGapsError,
        "cancelled",
        FillSurfaceGapsError::Cancelled
    );
    case!(
        FillSurfaceGapsError,
        "cancelled",
        FillSurfaceGapsError::Photograph(ReadCancelled)
    );
    case!(
        FillSurfaceGapsError,
        "cancelled",
        FillSurfaceGapsError::BadMaskedPlaneOption(NormalError::Cancelled)
    );
    case!(
        FillSurfaceGapsError,
        "photograph",
        FillSurfaceGapsError::Photograph(not_found())
    );
    case!(
        FillSurfaceGapsError,
        "input",
        FillSurfaceGapsError::NoKeypoints
    );

    case!(PatchCoverError, "cancelled", PatchCoverError::Cancelled);
    case!(
        PatchCoverError,
        "cancelled",
        PatchCoverError::Photograph(ReadCancelled)
    );
    case!(
        PatchCoverError,
        "photograph",
        PatchCoverError::Photograph(not_found())
    );
    case!(PatchCoverError, "input", PatchCoverError::NoKeypoints);

    case!(NearbyTracksError, "cancelled", NearbyTracksError::Cancelled);
    case!(
        NearbyTracksError,
        "cancelled",
        NearbyTracksError::Photograph(ReadCancelled)
    );
    case!(
        NearbyTracksError,
        "cancelled",
        NearbyTracksError::Layers(DepthLayerError::Photograph(ReadCancelled))
    );
    case!(
        NearbyTracksError,
        "photograph",
        NearbyTracksError::Photograph(not_found())
    );

    case!(
        PatchReadError,
        "cancelled",
        PatchReadError::Photograph(ReadCancelled)
    );
    case!(
        PatchReadError,
        "photograph",
        PatchReadError::Photograph(not_found())
    );

    case!(
        RefineNormalsError,
        "cancelled",
        RefineNormalsError::Cancelled
    );
    case!(
        RefineNormalsError,
        "cancelled",
        RefineNormalsError::Photograph(ReadCancelled)
    );
    case!(
        RefineNormalsError,
        "cancelled",
        RefineNormalsError::BadOption(NormalError::Cancelled)
    );
    case!(
        RefineNormalsError,
        "photograph",
        RefineNormalsError::Photograph(not_found())
    );
    case!(RefineNormalsError, "input", RefineNormalsError::NoKeypoints);
    case!(
        RefineNormalsError,
        "input",
        RefineNormalsError::TooLarge {
            cause: WorkingCause::Setting("resolution".into()),
            bytes: 6 << 30,
            budget: 4 << 30,
        }
    );

    case!(RefitPointsError, "cancelled", RefitPointsError::Cancelled);
    case!(
        RefitPointsError,
        "cancelled",
        RefitPointsError::Photograph(ReadCancelled)
    );
    case!(
        RefitPointsError,
        "photograph",
        RefitPointsError::Photograph(not_found())
    );

    case!(TrackAtPixelError, "cancelled", TrackAtPixelError::Cancelled);
    case!(
        TrackAtPixelError,
        "cancelled",
        TrackAtPixelError::Photograph(ReadCancelled)
    );
    case!(
        TrackAtPixelError,
        "photograph",
        TrackAtPixelError::Photograph(not_found())
    );

    case!(LocalizeError, "cancelled", LocalizeError::Cancelled);
    case!(
        LocalizeError,
        "cancelled",
        LocalizeError::Photograph(ReadCancelled)
    );
    case!(
        LocalizeError,
        "photograph",
        LocalizeError::Photograph(not_found())
    );
    case!(
        LocalizeError,
        "input",
        LocalizeError::Input(view_out_of_range())
    );
    case!(
        LocalizeError,
        "input",
        LocalizeError::OutOfMemory { bytes: 1 << 40 }
    );

    case!(
        PatchKernelError,
        "cancelled",
        PatchKernelError::Photograph(ReadCancelled)
    );
    case!(
        PatchKernelError,
        "photograph",
        PatchKernelError::Photograph(not_found())
    );
    case!(
        PatchKernelError,
        "input",
        PatchKernelError::Input(view_out_of_range())
    );

    case!(OpticalFlowError, "cancelled", OpticalFlowError::Cancelled);
    case!(OpticalFlowError, "input", OpticalFlowError::PatchSizeZero);

    case!(
        RansacPhotometricError,
        "cancelled",
        RansacPhotometricError::Cancelled
    );
    case!(
        RansacPhotometricError,
        "input",
        RansacPhotometricError::SubsetSizeOutOfRange { subset_size: 0 }
    );

    case!(
        ConsensusAtlasBatchError,
        "cancelled",
        ConsensusAtlasBatchError::Cancelled
    );
    case!(
        ConsensusAtlasBatchError,
        "input",
        ConsensusAtlasBatchError::BatchSizeZero
    );

    case!(BuildError, "cancelled", BuildError::Cancelled);
    case!(BuildError, "input", BuildError::PatchSizeNotPowerOfTwo(3));

    case!(
        AddImageToTracksError,
        "cancelled",
        AddImageToTracksError::Cancelled
    );
    case!(
        AddImageToTracksError,
        "cancelled",
        AddImageToTracksError::Photograph(ReadCancelled)
    );
    case!(
        AddImageToTracksError,
        "photograph",
        AddImageToTracksError::Photograph(not_found())
    );
    case!(
        AddImageToTracksError,
        "input",
        AddImageToTracksError::NoKeypoints
    );

    case!(
        ColourCalibrationError,
        "cancelled",
        ColourCalibrationError::Cancelled
    );
    case!(
        ColourCalibrationError,
        "cancelled",
        ColourCalibrationError::Photograph(ReadCancelled)
    );
    case!(
        ColourCalibrationError,
        "photograph",
        ColourCalibrationError::Photograph(not_found())
    );
    case!(
        ColourCalibrationError,
        "input",
        ColourCalibrationError::NoSettledCalibration
    );

    case!(
        ClearInconsistentColourError,
        "cancelled",
        ClearInconsistentColourError::Cancelled
    );
    case!(
        ClearInconsistentColourError,
        "cancelled",
        ClearInconsistentColourError::Photograph(ReadCancelled)
    );
    case!(
        ClearInconsistentColourError,
        "photograph",
        ClearInconsistentColourError::Photograph(not_found())
    );
    case!(
        ClearInconsistentColourError,
        "input",
        ClearInconsistentColourError::NotCalibrated
    );

    case!(
        ColourResidualError,
        "cancelled",
        ColourResidualError::Cancelled
    );
    case!(
        ColourResidualError,
        "cancelled",
        ColourResidualError::Photograph(ReadCancelled)
    );
    case!(
        ColourResidualError,
        "photograph",
        ColourResidualError::Photograph(not_found())
    );
    case!(
        ColourResidualError,
        "input",
        ColourResidualError::NotCalibrated
    );

    case!(
        SpawnError,
        "cancelled",
        SpawnError::Photograph(ReadCancelled)
    );
    case!(
        SpawnError,
        "photograph",
        SpawnError::Photograph(not_found())
    );

    case!(PatchCloudError, "cancelled", PatchCloudError::Cancelled);

    case!(CloudRenderError, "cancelled", CloudRenderError::Cancelled);
    case!(
        CloudRenderError,
        "cancelled",
        CloudRenderError::Photograph(ReadCancelled)
    );
    case!(
        CloudRenderError,
        "photograph",
        CloudRenderError::Photograph(not_found())
    );

    case!(NormalError, "cancelled", NormalError::Cancelled);
    case!(
        NormalError,
        "cancelled",
        NormalError::Photograph(ReadCancelled)
    );
    case!(
        NormalError,
        "cancelled",
        NormalError::Evaluate(EvaluateError::Cancelled)
    );
    case!(
        NormalError,
        "cancelled",
        NormalError::Evaluate(EvaluateError::Photograph(ReadCancelled))
    );
    case!(
        NormalError,
        "photograph",
        NormalError::Photograph(not_found())
    );
    case!(
        NormalError,
        "photograph",
        NormalError::Evaluate(EvaluateError::Photograph(not_found()))
    );
    case!(NormalError, "input", NormalError::NoPatchFrame);

    case!(
        StageError,
        "cancelled",
        StageError::Fit(FitError::Cancelled)
    );
    case!(
        StageError,
        "cancelled",
        StageError::Fit(FitError::Photograph(ReadCancelled))
    );
    case!(
        StageError,
        "photograph",
        StageError::Fit(FitError::Photograph(not_found()))
    );
    case!(StageError, "input", StageError::NoPatchFrame);

    case!(OpError, "cancelled", OpError::Cancelled);
    case!(
        OpError,
        "cancelled",
        OpError::ExpandTrackViews(ExpandTrackViewsError::Photograph(ReadCancelled))
    );
    case!(
        OpError,
        "photograph",
        OpError::Normal(NormalError::Photograph(not_found()))
    );
    case!(
        OpError,
        "photograph",
        OpError::RefineNormals(RefineNormalsError::Photograph(not_found()))
    );
    case!(
        OpError,
        "photograph",
        OpError::ExpandTrackViews(ExpandTrackViewsError::Photograph(not_found()))
    );
    case!(
        OpError,
        "input",
        OpError::PruneCovered(PruneCoveredError::NoPatchFrames)
    );
    case!(
        OpError,
        "photograph",
        OpError::Photograph("changed".to_string()),
        op_err
    );
    case!(
        OpError,
        "op_fault",
        OpError::UnexpectedOutput {
            op: "op",
            port: "mesh",
            got: "nothing".to_string(),
        },
        op_err
    );

    Ok(cases)
}
