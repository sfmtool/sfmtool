# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared validation for photometric patch sampling parameters, and the patch
resolution a step renders at."""

_WINDOWS = ("gaussian_disk", "gaussian", "uniform")
# `per_view` applies the sampler rule to each view; the other three render
# every view with one sampler.
_SAMPLERS = ("per_view", "bilinear", "bilinear_mip", "anisotropic")


def validate_patch_params(*, window: str, window_sigma: float, sampler: str) -> None:
    """Validate the window and sampler parameters shared by patch operations."""
    if window not in _WINDOWS:
        raise ValueError(f"window must be one of {_WINDOWS}, got {window!r}")
    if window_sigma <= 0:
        raise ValueError(f"window_sigma must be positive, got {window_sigma}")
    if sampler not in _SAMPLERS:
        raise ValueError(f"sampler must be one of {_SAMPLERS}, got {sampler!r}")


def patch_resolution_for(recon, asked: int | None) -> int:
    """The ``R`` a step renders patch bitmaps at: ``asked`` where the caller
    names one, else the patch surface's resolution where ``recon`` holds a
    patch surface, so the bitmaps share its texel grid and the surface is
    kept, else 24, the default of ``KeypointSubpixelParams::resolution``."""
    if asked is not None:
        return asked
    return recon.patch_surface_resolution or 24
