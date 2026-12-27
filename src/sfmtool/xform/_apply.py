# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply transformation pipeline to reconstructions."""

from .._feature_source import require_embedded_patches
from .._sfmtool.reconstruction import SfmrReconstruction
from ._interface import Transform


def apply_transforms(
    recon: SfmrReconstruction,
    transforms: list[Transform],
) -> SfmrReconstruction:
    """Apply a sequence of transformations to a reconstruction.

    The steps share one workspace cache, made for this run: a step that runs an
    op (``takes_workspace_cache``) is passed it, and any other step that reads
    photographs (``reads_photographs``) its photograph cache. So a photograph's
    tiles and mipmap and a SIFT index read by one step are there for the next.
    After the steps, the run prints the cache's whole decodes and mipmaps made,
    where a step asked it for a photograph.
    """
    from ._align_to_input import AlignToInputTransform

    if any(isinstance(t, AlignToInputTransform) for t in transforms):
        AlignToInputTransform.set_original_input(recon)

    cache = None
    print(f"\nApplying {len(transforms)} transformation(s):")
    for i, transform in enumerate(transforms, 1):
        # Per-step precondition, checked against the *current* recon so a chain
        # like `--to-embedded-patches --refine-keypoints` passes (the conversion
        # runs before the surfel op that requires it).
        if getattr(transform, "required_feature_source", None) == "embedded_patches":
            require_embedded_patches(recon, transform.description())
        print(f"  [{i}/{len(transforms)}] {transform.description()}")
        takes_cache = getattr(transform, "takes_workspace_cache", False)
        reads_photographs = getattr(transform, "reads_photographs", False)
        if cache is None and (takes_cache or reads_photographs):
            from ..workspace import WorkspaceCache

            # No step gives the reconstruction another workspace.
            cache = WorkspaceCache(recon.workspace_dir)
        if takes_cache:
            recon = transform.apply(recon, cache=cache)
        elif reads_photographs:
            recon = transform.apply(recon, cache=cache.photographs)
        else:
            recon = transform.apply(recon)

    print("\nTransformation complete!")
    if cache is not None:
        from .._photograph_cache_report import photograph_cache_lines

        for line in photograph_cache_lines(cache.photographs):
            print(f"  {line}")
    print(f"  Images: {recon.image_count}")
    print(f"  Points: {recon.point_count}")
    print(f"  Observations: {recon.observation_count}")
    print(f"  Cameras: {recon.camera_count}")

    return recon
