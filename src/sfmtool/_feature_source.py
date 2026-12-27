# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Feature-source preconditions of commands and transforms.

The ``sfm xform`` steps that work on stored patches, such as
``--fill-surface-gaps``, and ``sfm render-patches`` require an
``embedded_patches`` reconstruction — the only source that carries per-point
patch frames and per-observation keypoints — and reject ``sift_files`` with a
pointer to the conversion bridge. (``compare --strips`` is deliberately *not*
gated: it stays a dual-source diagnostic; see ``specs/cli/reconstruction/compare-command.md``.)
Enforcement lives here (a command/transform-layer check); the low-level
``PatchCloud.from_reconstruction`` stays dual-mode.

``require_sift_files`` is the opposite gate, for an option that reads the
descriptors of ``.sift`` files, which only a ``sift_files`` reconstruction has.
"""

from __future__ import annotations

import click

from ._sfmtool.reconstruction import SfmrReconstruction


def require_embedded_patches(recon: SfmrReconstruction, op: str) -> None:
    """Raise :class:`click.UsageError` unless ``recon`` is ``embedded_patches``.

    Args:
        recon: The reconstruction the operation is about to run on.
        op: Human-readable name of the operation, used in the error (e.g.
            ``"sfm render-patches"``).
    """
    fs = recon.feature_source
    if fs != "embedded_patches":
        raise click.UsageError(
            f"{op} requires an embedded_patches reconstruction (this one is "
            f"{fs}); run `sfm xform --to-embedded-patches` (or `sfm embed-patches`) "
            "first."
        )


def require_sift_files(recon: SfmrReconstruction, op: str) -> None:
    """Raise :class:`click.UsageError` unless ``recon`` is ``sift_files``.

    Args:
        recon: The reconstruction the operation is about to run on.
        op: Human-readable name of the operation, used in the error (e.g.
            ``"--sweep-with-max-features"``).
    """
    fs = recon.feature_source
    if fs != "sift_files":
        raise click.UsageError(
            f"{op} requires a sift_files reconstruction, since it reads the "
            f"descriptors of .sift files (this one is {fs}, which has none)."
        )
