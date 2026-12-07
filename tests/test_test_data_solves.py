# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The `<dataset>_solve_v01.sfmr` files in `test-data/images/`: each is the
pipeline's own uncorrected solve of its dataset, pruned to a random subset of
its points, and opens in place beside the dataset's ground truth."""

from pathlib import Path

import pytest

from sfmtool.reconstruction import SfmrReconstruction

IMAGES_DIR = Path(__file__).parent.parent / "test-data" / "images"

# dataset, ground truth it sits beside, images, points, observations, the
# --select-points line that pruned it
SOLVES = [
    (
        "seoul_bull_sculpture",
        "seoul_bull_sculpture_ground_truth_v02",
        17,
        600,
        1815,
        "Select 600 points in random order (seed 0), at least 0 per image",
    ),
    (
        "seattle_backyard",
        "seattle_backyard_ground_truth_v01",
        26,
        850,
        3724,
        "Select 850 points in random order (seed 0), at least 0 per image",
    ),
    (
        "dino_dog_toy",
        "dino_dog_toy_ground_truth_v01",
        85,
        6500,
        30707,
        "Select 6500 points in random order (seed 0), at least 0 per image",
    ),
]


@pytest.mark.parametrize(
    "dataset, ground_truth, images, points, observations, selection", SOLVES
)
def test_solve_file_loads_in_place_with_its_counts(
    dataset, ground_truth, images, points, observations, selection
):
    directory = IMAGES_DIR / dataset
    recon = SfmrReconstruction.load(directory / f"{dataset}_solve_v01.sfmr")
    gt = SfmrReconstruction.load(directory / f"{ground_truth}.sfmr")

    assert recon.image_count == images
    assert recon.point_count == points
    assert recon.observation_count == observations

    # A minimal embedded_patches file that needs no .sift file.
    assert recon.feature_source == "embedded_patches"
    assert recon.thumbnails_y_x_rgb is None
    assert recon.patch_bitmaps is None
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

    # It is pruned by --select-points with no per-image top-up, not corrected.
    assert selection in metadata["tool_options"]["transforms"]
