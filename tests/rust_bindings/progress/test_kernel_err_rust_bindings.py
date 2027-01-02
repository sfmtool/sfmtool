# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The exception a kernel's error becomes in Python: `InterruptedError` for
every way a kernel reports that its `Progress` was cancelled, `RuntimeError`
for a photograph it could not read, and `ValueError` for the caller's input; and
`RuntimeError` for an output of an op that `sfmtool.ops.run` cannot return.

A binding given an already-cancelled `Progress` refuses before its kernel
runs, and a cancel during a run races the kernel's own end, so the mapping is
checked through `_kernel_err_cases`, the test-support binding that builds each
error value in Rust and returns the exception the bindings raise for it.
"""

from sfmtool.progress import _kernel_err_cases

# Every error type the bindings map through `kernel_err`.
_ERROR_TYPES = {
    "PhotographReadError",
    "DepthLayerError",
    "EvaluateError",
    "FitError",
    "ExpandTrackViewsError",
    "GeometrySearchError",
    "FarFieldError",
    "FillSurfaceGapsError",
    "NearbyTracksError",
    "PatchCoverError",
    "PatchReadError",
    "RefineNormalsError",
    "RefitPointsError",
    "TrackAtPixelError",
    "LocalizeError",
    "OpticalFlowError",
    "PatchKernelError",
    "RansacPhotometricError",
    "ConsensusAtlasBatchError",
    "BuildError",
    "AddImageToTracksError",
    "ColourCalibrationError",
    "ClearInconsistentColourError",
    "ColourResidualError",
    "SpawnError",
    "PatchCloudError",
    "CloudRenderError",
    "NormalError",
    "StageError",
    "OpError",
}

_EXCEPTIONS = {
    "cancelled": InterruptedError,
    "photograph": RuntimeError,
    "input": ValueError,
    "op_fault": RuntimeError,
}


def test_every_error_type_has_a_cancel_case():
    """Each error type is listed, with at least one value reporting a
    cancel."""
    cases = _kernel_err_cases()
    assert {type_name for type_name, _, _, _ in cases} == _ERROR_TYPES
    cancelled = {
        type_name for type_name, _, expected, _ in cases if expected == "cancelled"
    }
    assert cancelled == _ERROR_TYPES


def test_each_error_raises_the_exception_for_its_failure():
    """A cancel, whether the error's own `Cancelled`, a cancelled photograph
    read or a cancel in a wrapped error, is `InterruptedError`; a failed read is
    `RuntimeError`; a refusal of the input is `ValueError`; and an output of an op
    that its caller does not take, a fault of the op, is `RuntimeError`."""
    assert {expected for _, _, expected, _ in _kernel_err_cases()} == set(_EXCEPTIONS)
    wrong = [
        f"{error}: {type(exception).__name__}, expected {_EXCEPTIONS[expected].__name__}"
        for _, error, expected, exception in _kernel_err_cases()
        if type(exception) is not _EXCEPTIONS[expected]
    ]
    assert wrong == []
