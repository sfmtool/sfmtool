# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The `<dataset>_colmap_<i|g>_solve_subset_v01.sfmr` files in `test-data/images/`:
each is the pipeline's own solve of its dataset, frozen as a starting point with its
defects, cut down by the agreed steps only, and opens in place beside the
dataset's ground truth."""

from pathlib import Path

import numpy as np
import pytest

from sfmtool.reconstruction import SfmrReconstruction

IMAGES_DIR = Path(__file__).parent.parent / "test-data" / "images"

# The --select-points min_per_image the files were written with: every image
# keeps at least this many observations, or all it has after the prune.
FLOOR = 80

# dataset, the file's name, the ground truth it was aligned to, images, the
# --select-points count, the points kept (the count plus the per-image top-up),
# observations, the fewest observations in one image, and the images left
# under FLOOR because the prune left them fewer to give
SOLVES = [
    (
        "seoul_bull_sculpture",
        "seoul_bull_sculpture_colmap_i_solve_subset_v01",
        "seoul_bull_sculpture_ground_truth_v02",
        17,
        600,
        623,
        1824,
        80,
        [],
    ),
    (
        "seattle_backyard",
        "seattle_backyard_colmap_g_solve_subset_v01",
        "seattle_backyard_ground_truth_v01",
        26,
        900,
        966,
        3971,
        69,
        ["seattle_backyard_26.jpg"],
    ),
    (
        "dino_dog_toy",
        "dino_dog_toy_colmap_i_solve_subset_v01",
        "dino_dog_toy_ground_truth_v01",
        85,
        6500,
        6626,
        29961,
        80,
        [],
    ),
]


@pytest.mark.parametrize(
    "dataset, name, ground_truth, images, count, points, observations, fewest, thin",
    SOLVES,
)
def test_solve_file_loads_in_place_with_its_counts(
    dataset, name, ground_truth, images, count, points, observations, fewest, thin
):
    directory = IMAGES_DIR / dataset
    recon = SfmrReconstruction.load(directory / f"{name}.sfmr")
    gt = SfmrReconstruction.load(directory / f"{ground_truth}.sfmr")

    assert recon.image_count == images
    assert recon.point_count == points
    assert recon.observation_count == observations
    per_image = np.bincount(recon.track_image_indexes, minlength=recon.image_count)
    assert per_image.min() == fewest
    assert [n for n, k in zip(recon.image_names, per_image) if k < FLOOR] == thin

    # A minimal embedded_patches file that needs no .sift file, with one
    # SFMTOOL_PINHOLE camera, no per-image adjustment and no patch surface.
    assert recon.feature_source == "embedded_patches"
    assert recon.thumbnails_y_x_rgb is None
    assert recon.patch_bitmaps is None
    assert [camera.model for camera in recon.cameras] == ["SFMTOOL_PINHOLE"]
    assert recon.per_image_adjustments == [[]]
    assert recon.patch_surface_status is None
    # Aligned to its ground truth, so in metres, and it says so.
    assert recon.world_space_unit == "m"
    metadata = recon.metadata()
    assert metadata["workspace"]["absolute_path"] == ""
    assert metadata["workspace"]["relative_path"] == "."
    # The marker beside it is the ground truth's, so the features it names
    # are the ones the ground truth names.
    assert metadata["workspace"]["contents"] == gt.metadata()["workspace"]["contents"]
    assert Path(recon.workspace_dir) == directory.resolve()

    # It reconstructs the same photographs as the ground truth beside it.
    assert recon.image_names == gt.image_names
    assert recon.find_image_file_hashes() == gt.find_image_file_hashes()

    # Only the agreed steps, in this order, made it from the solve.
    assert metadata["tool_options"]["transforms"] == [
        "Switch camera model to SFMTOOL_PINHOLE",
        "To embedded_patches (normal=mean_viewing, extent=feature_size, "
        "no photometric adaptation)",
        "Prune covered observations",
        f"Select {count} points in random order (seed 0), at least 80 per image",
        f"Align to {ground_truth}.sfmr",
        "Minimal (drop patch bitmaps and thumbnails; minimal metadata; "
        "workspace path '.')",
        'Declare the world-space unit: clone_with_changes(world_space_unit="m")',
    ]
