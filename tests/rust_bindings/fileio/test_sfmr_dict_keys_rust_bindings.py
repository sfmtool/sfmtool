# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The keys of the dict that ``write_sfmr`` and ``SfmrReconstruction.from_data``
take: every key ``read_sfmr`` gives, and no other, at each level that has fixed
keys. ``full_data`` holds every optional section, so the keys the two take can
be compared with the keys a read gives."""

import ast
import copy
import re
from pathlib import Path

import numpy as np
import pytest

from sfmtool.fileio import read_sfmr, verify_sfmr, write_sfmr
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR, mixed_patch_surface
from tests.rust_bindings.fileio.test_sfmr_io_rust_bindings import (
    _constraint_columns,
    _sample_measurements_dict,
)
from tests.rust_bindings.reconstruction.test_observation_readings_rust_bindings import (
    _as_stored,
    _readings,
)
from tests.rust_bindings.reconstruction.test_sfmr_annotations_rust_bindings import (
    _sample_edges,
)
from tests.test_colour_model_sfmr import with_view_direction_terms

TEST_DATA_IMAGES = SEOUL_BULL_DIR.parent

# Has a camera with per-image adjustments of every kind and a scanlines setting.
ADJUSTED_GROUND_TRUTH = SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr"


@pytest.fixture(scope="module")
def full_data(tmp_path_factory) -> dict:
    """The dict of a file with every optional section and column that one file can hold.
    It is an ``embedded_patches`` file, so the columns of ``sift_files`` alone
    are absent. Tests share it, so each changes a copy."""
    data = with_view_direction_terms(read_sfmr(ADJUSTED_GROUND_TRUTH))
    images = len(data["image_names"])
    observations = len(data["image_indexes"])
    points = len(data["positions_xyzw"])
    resolution = 4
    data["patch_bitmaps_y_x_rgba"] = np.full(
        (points, resolution, resolution, 4), 200, dtype=np.uint8
    )
    for key, column in zip(
        ("patch_height_codes_y_x", "patch_visibility_y_x_bits", "patch_surface_status"),
        mixed_patch_surface(data, resolution),
    ):
        data[key] = column
    (constraints, distances, references), _, _ = _constraint_columns(
        data["positions_xyzw"], images
    )
    data["point_constraints"] = constraints
    data["constraint_distances"] = distances
    data["constraint_reference_images"] = references
    data["normal_confidence"] = np.full(points, 9, dtype=np.uint8)
    data["observation_confidence"] = np.full(observations, 7, dtype=np.uint8)
    data["observation_readings"] = _as_stored(_readings(observations))
    data["thumbnails_y_x_rgb"] = np.zeros((images, 128, 128, 3), dtype=np.uint8)
    data["annotations"] = {
        "distance": _sample_measurements_dict(),
        "edge": _sample_edges(),
    }
    # One sensor whose pose is the rig's, and a frame per image.
    data["rig_frame_data"] = {
        "rigs_metadata": {
            "rig_count": 1,
            "sensor_count": 1,
            "rigs": [
                {
                    "name": "rig0",
                    "sensor_count": 1,
                    "sensor_offset": 0,
                    "ref_sensor_name": "sensor0",
                    "sensor_names": ["sensor0"],
                }
            ],
        },
        "sensor_camera_indexes": np.zeros(1, dtype=np.uint32),
        "sensor_quaternions_wxyz": np.array([[1.0, 0.0, 0.0, 0.0]]),
        "sensor_translations_xyz": np.zeros((1, 3)),
        "frames_metadata": {"frame_count": images},
        "rig_indexes": np.zeros(images, dtype=np.uint32),
        "image_sensor_indexes": np.zeros(images, dtype=np.uint32),
        "image_frame_indexes": np.arange(images, dtype=np.uint32),
    }
    data["metadata"].update(rig_count=1, sensor_count=1, frame_count=images)
    path = tmp_path_factory.mktemp("full") / "full.sfmr"
    write_sfmr(path, data)
    assert verify_sfmr(path) == (True, [])
    return read_sfmr(path)


def _assert_same(got, want, at: str) -> None:
    """`got` is `want`, arrays by dtype, shape and bytes."""
    if isinstance(want, dict):
        assert got.keys() == want.keys(), at
        for key in want:
            _assert_same(got[key], want[key], f"{at}[{key!r}]")
    elif isinstance(want, np.ndarray):
        assert (got.dtype, got.shape) == (want.dtype, want.shape), at
        assert got.tobytes() == want.tobytes(), at
    else:
        assert got == want, at


def _assert_round_trips(data: dict, out: Path) -> None:
    """`write_sfmr` takes `data`, a dict `read_sfmr` gave, as it is, and the
    file holds what `data` does. The version, the time of the write and the
    content hashes are the writer's own, and the workspace found is that of the
    place the file is in."""
    write_sfmr(out, data, skip_recompute_depth_stats=True)
    assert verify_sfmr(out) == (True, [])

    def comparable(d):
        d = {k: v for k, v in d.items() if k not in ("content_hash", "workspace_dir")}
        d["metadata"] = {
            k: v for k, v in d["metadata"].items() if k not in ("version", "timestamp")
        }
        d["cameras"] = [c.to_dict() for c in d["cameras"]]
        return d

    _assert_same(comparable(read_sfmr(out)), comparable(data), "data")


def test_a_file_with_every_section_round_trips(full_data, tmp_path):
    absent = {key for key, value in full_data.items() if value is None}
    # `workspace_dir` is where the file's workspace was found.
    assert absent - {"workspace_dir"} == {
        "feature_indexes",
        "feature_tool_hashes",
        "sift_content_hashes",
    }
    _assert_round_trips(full_data, tmp_path / "again.sfmr")
    SfmrReconstruction.from_data(tmp_path, full_data)


@pytest.mark.parametrize(
    "path",
    [
        TEST_DATA_IMAGES / "kerry_park/kerry_park_ground_truth_v02.sfmr",
        TEST_DATA_IMAGES / "seattle_backyard/seattle_backyard_ground_truth_v01.sfmr",
        SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v01.sfmr",
        ADJUSTED_GROUND_TRUTH,
        SEOUL_BULL_DIR / "seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr",
    ],
    ids=["rig-v16", "distances-v17", "plain-v16", "adjusted-v16", "solve-v18"],
)
def test_a_checked_in_file_of_an_older_version_round_trips(path, tmp_path):
    data = read_sfmr(path)
    _assert_round_trips(data, tmp_path / "again.sfmr")
    SfmrReconstruction.from_data(tmp_path, data)


def test_a_sift_files_file_round_trips(seoul_bull_sfmr_only, tmp_path):
    data = read_sfmr(seoul_bull_sfmr_only)
    assert data["feature_indexes"] is not None
    _assert_round_trips(data, tmp_path / "again.sfmr")


# Each dict with fixed keys, as the path to it from the dict of `read_sfmr` and
# as the refusal names it.
_LEVELS = [
    ((), "data"),
    *(
        (steps, steps[0] + "".join(f"[{step!r}]" for step in steps[1:]))
        for steps in [
            ("metadata",),
            ("metadata", "workspace"),
            ("metadata", "workspace", "contents"),
            ("depth_statistics",),
            ("depth_statistics", "images", 1),
            ("depth_statistics", "images", 1, "observed"),
            ("rig_frame_data",),
            ("rig_frame_data", "rigs_metadata"),
            ("rig_frame_data", "rigs_metadata", "rigs", 0),
            ("rig_frame_data", "frames_metadata"),
            ("observation_readings",),
            ("observation_readings", "options"),
            ("annotations", "distance"),
            ("annotations", "edge"),
            ("colour_model",),
            ("colour_model", "calibration"),
            ("colour_model", "calibration", "options"),
            ("colour_model", "calibration", "colour_test"),
            ("colour_model", "calibration", "colour_test", "options"),
            ("colour_model", "calibration", "view_direction_term"),
        ]
    ),
]


def _with_keys(data: dict, steps: tuple, added: dict) -> dict:
    """A copy of `data` with `added` in the dict that `steps` leads to. The
    dicts and lists on the way are copied and the rest is shared."""
    out = at = dict(data)
    for step in steps:
        at[step] = copy.copy(at[step])
        at = at[step]
    at.update(added)
    return out


@pytest.mark.parametrize(("steps", "name"), _LEVELS, ids=[n for _, n in _LEVELS])
def test_an_unknown_key_is_refused_at_each_level(full_data, tmp_path, steps, name):
    """The refusal names the key and the keys taken, which are those a read
    gives, so a read's dict is always taken."""
    level = full_data
    for step in steps:
        level = level[step]
    bad = _with_keys(full_data, steps, {"bogus": 1})
    out = tmp_path / "bad.sfmr"
    with pytest.raises(ValueError) as raised:
        write_sfmr(out, bad, skip_recompute_depth_stats=True)
    message = re.fullmatch(
        re.escape(name) + r" has unexpected key 'bogus'; its keys are (\[.*\])",
        str(raised.value),
    )
    assert message, raised.value
    taken = ast.literal_eval(message[1])
    assert len(taken) == len(set(taken))
    assert set(taken) == set(level)
    assert not out.exists()

    if steps[:1] == ("depth_statistics",):
        # Not read where the statistics are computed, so not looked at.
        write_sfmr(out, bad)
        SfmrReconstruction.from_data(tmp_path, bad)
    else:
        with pytest.raises(ValueError) as from_data:
            SfmrReconstruction.from_data(tmp_path, bad)
        assert str(from_data.value) == str(raised.value)


def test_a_misspelled_optional_key_is_refused(full_data, tmp_path):
    """Every unknown key is named, a key that is no string among them."""
    bad = dict(full_data)
    bad["normals"] = bad.pop("normals_xyz")
    bad[3] = None
    message = r"data has unexpected keys 'normals', 3; its keys are \[.*\"normals_xyz\""
    with pytest.raises(ValueError, match=message):
        write_sfmr(tmp_path / "bad.sfmr", bad)

    # The two forms of a value that is not a dict of fixed columns.
    bad = _with_keys(full_data, ("annotations",), {"bogus": {}})
    with pytest.raises(ValueError, match="annotations has unexpected kind 'bogus'"):
        write_sfmr(tmp_path / "bad.sfmr", bad)
    bad = _with_keys(full_data, ("image_to_gray",), {"bogus": 1})
    for write in (
        lambda: write_sfmr(tmp_path / "bad.sfmr", bad),
        lambda: SfmrReconstruction.from_data(tmp_path, bad),
    ):
        with pytest.raises(ValueError, match="image_to_gray.*unknown key.*bogus"):
            write()


def test_the_free_form_dicts_keep_their_keys(full_data, tmp_path):
    options = {"any key": {"nested": [1, "two"]}}
    data = _with_keys(full_data, ("metadata", "tool_options"), options)
    contents = ("metadata", "workspace", "contents", "feature_options")
    data = _with_keys(data, contents, options)
    out = tmp_path / "options.sfmr"
    write_sfmr(out, data)
    metadata = read_sfmr(out)["metadata"]
    assert metadata["tool_options"]["any key"] == options["any key"]
    stored = metadata["workspace"]["contents"]["feature_options"]
    assert stored["any key"] == options["any key"]


def test_a_clone_refuses_the_same_unknown_keys(full_data, tmp_path):
    """`clone_with_changes` reads these two dicts by the same code."""
    recon = SfmrReconstruction.from_data(tmp_path, full_data)
    for name in ("rig_frame_data", "observation_readings"):
        with pytest.raises(ValueError, match=f"{name} has unexpected key 'bogus'"):
            recon.clone_with_changes(**{name: dict(full_data[name], bogus=1)})

    # So does an edit of the readings in a point's record.
    edited = EditedReconstruction(recon)
    record = edited.point(0)
    record["observation_readings"]["bogus"] = 1
    with pytest.raises(ValueError, match="readings has unexpected key 'bogus'"):
        edited.replace_point(0, record)
