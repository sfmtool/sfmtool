# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`sfm match` puts images in the image name order, so frames whose numbers
outgrow their zero padding keep their sequence.

Plain name order puts `f_10000.jpg` before `f_1018.jpg` and `f_9999.jpg`;
every test here uses names where the two orders differ, so each fails when its
code path sorts by plain name order again."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import read_matches, write_matches

from ..conftest import SEOUL_BULL_DIR

# The image name order of the three frame names, which plain name order
# would list as f_10000, f_1018, f_9999.
FRAMES = ["f_1018.jpg", "f_9999.jpg", "f_10000.jpg"]


@pytest.fixture(scope="module")
def frames_workspace(tmp_path_factory) -> Path:
    """A workspace of three consecutive seoul_bull images renamed to
    `FRAMES`, in that sequence, with their `.sift` files."""
    workspace = tmp_path_factory.mktemp("frames_workspace")
    for i, name in enumerate(FRAMES):
        shutil.copy(
            SEOUL_BULL_DIR / f"seoul_bull_sculpture_{i + 1:02d}.jpg", workspace / name
        )
    shutil.copy(SEOUL_BULL_DIR / "camera_config.json", workspace / "camera_config.json")
    runner = CliRunner()
    result = runner.invoke(main, ["ws", "init", str(workspace)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(main, ["sift", "--extract", str(workspace)])
    assert result.exit_code == 0, result.output
    return workspace


def _match(workspace: Path, out: Path, *args: str) -> dict:
    result = CliRunner().invoke(
        main, ["match", *args, "--output", str(out), str(workspace)]
    )
    assert result.exit_code == 0, result.output
    return read_matches(str(out))


def _named_pairs(data: dict) -> set[tuple[str, str]]:
    names = data["image_names"]
    return {(names[int(i)], names[int(j)]) for i, j in data["image_index_pairs"]}


def test_cluster_lists_images_in_the_image_name_order(frames_workspace, tmp_path):
    data = _match(frames_workspace, tmp_path / "c.matches", "--cluster")
    assert list(data["image_names"]) == FRAMES


def test_an_image_the_paths_name_twice_is_matched_once(frames_workspace, tmp_path):
    """The workspace directory and a file in it name that file twice; a
    `.matches` file holds each image once."""
    twice = str(frames_workspace / FRAMES[0])
    data = _match(frames_workspace, tmp_path / "c.matches", "--cluster", twice)
    assert list(data["image_names"]) == FRAMES
    data = _match(frames_workspace, tmp_path / "e.matches", "--exhaustive", twice)
    assert list(data["image_names"]) == FRAMES


def test_flow_runs_along_the_image_name_order(frames_workspace, tmp_path):
    """With a window of one image, flow matches only neighbours in its
    sequence: `f_9999` with `f_10000`, never `f_1018` with `f_10000`."""
    data = _match(
        frames_workspace, tmp_path / "f.matches", "--flow", "--flow-skip", "1"
    )
    assert list(data["image_names"]) == FRAMES
    assert _named_pairs(data) == {
        ("f_1018.jpg", "f_9999.jpg"),
        ("f_9999.jpg", "f_10000.jpg"),
    }


def test_sequential_pairs_neighbours_in_the_image_name_order(
    frames_workspace, tmp_path
):
    """COLMAP's own sequential matcher would pair `f_10000` with `f_1018`,
    its plain-order neighbour, and never `f_9999` with `f_10000`."""
    data = _match(
        frames_workspace,
        tmp_path / "s.matches",
        "--sequential",
        "--sequential-overlap",
        "1",
    )
    assert list(data["image_names"]) == FRAMES
    assert _named_pairs(data) == {
        ("f_1018.jpg", "f_9999.jpg"),
        ("f_9999.jpg", "f_10000.jpg"),
    }


def _pairwise(workspace: Path, names: list[str], pairs: list[tuple[int, int]]) -> dict:
    """A pairwise `.matches` dict over `names`, one match per pair, for a
    file written to a directory one level below `workspace`."""
    n = len(names)
    return {
        "metadata": {
            "version": 4,
            "matching_method": "sequential",
            "matching_tool": "sfmtool",
            "matching_tool_version": "0.2",
            "matching_options": {},
            "workspace": {
                "absolute_path": str(workspace),
                "relative_path": "..",
                "contents": {
                    "feature_tool": "sfmtool",
                    "feature_type": "sift",
                    "feature_options": {},
                    "feature_prefix_dir": "features/sift",
                },
            },
            "timestamp": "2026-12-06T10:00:00Z",
            "image_count": n,
            "image_pair_count": len(pairs),
            "match_count": len(pairs),
            "has_two_view_geometries": False,
        },
        "image_names": names,
        "feature_tool_hashes": [b"\x00" * 16] * n,
        "sift_content_hashes": [
            bytes([1 + int(name[2:-4]) % 200]) * 16 for name in names
        ],
        "feature_counts": np.array([10] * n, dtype=np.uint32),
        "image_dims": np.array([[640, 480]] * n, dtype=np.uint32),
        "image_index_pairs": np.array(pairs, dtype=np.uint32).reshape(-1, 2),
        "match_counts": np.ones(len(pairs), dtype=np.uint32),
        "match_feature_indexes": np.zeros((len(pairs), 2), dtype=np.uint32),
        "match_descriptor_distances": np.full(len(pairs), 1.0, dtype=np.float32),
        "has_two_view_geometries": False,
    }


def test_merge_lists_images_in_the_image_name_order(tmp_path):
    """The workspace the inputs name is `tmp_path`, so on Windows it is on
    the same drive as the output, which `--merge` needs to write the
    output's relative path to it."""
    (tmp_path / "matches").mkdir()
    a = tmp_path / "matches" / "a.matches"
    b = tmp_path / "matches" / "b.matches"
    write_matches(a, _pairwise(tmp_path, ["f_10000.jpg", "f_9999.jpg"], [(0, 1)]))
    write_matches(b, _pairwise(tmp_path, ["f_1018.jpg", "f_9999.jpg"], [(0, 1)]))
    out = tmp_path / "merged.matches"
    result = CliRunner().invoke(
        main, ["match", "--merge", str(a), str(b), "--output", str(out)]
    )
    assert result.exit_code == 0, result.output
    merged = read_matches(str(out))
    assert list(merged["image_names"]) == FRAMES
    assert _named_pairs(merged) == {
        ("f_1018.jpg", "f_9999.jpg"),
        ("f_9999.jpg", "f_10000.jpg"),
    }
    assert merged["metadata"]["workspace"]["relative_path"] == "."


def _synthetic_db(path: Path, frames: list[list[str]]) -> None:
    """A COLMAP database of `frames`, each a list of image names, every image
    with the same 60 features, so every pair COLMAP matches is stored. A frame
    of two images is a frame of a two-sensor rig."""
    import pycolmap

    rng = np.random.default_rng(0)
    keypoints = (rng.random((60, 2)) * 500).astype(np.float32)
    descriptors = pycolmap.FeatureDescriptors(
        data=rng.integers(0, 255, (60, 128)).astype(np.uint8),
        type=pycolmap.FeatureExtractorType.SIFT,
    )
    with pycolmap.Database.open(str(path)) as db:
        camera = pycolmap.Camera(
            model="PINHOLE", width=640, height=480, params=[500, 500, 320, 240]
        )
        camera_ids = [db.write_camera(camera), db.write_camera(camera)]
        rig_id = None
        if any(len(frame) > 1 for frame in frames):
            rig = pycolmap.Rig()
            rig.add_ref_sensor(
                pycolmap.sensor_t(pycolmap.SensorType.CAMERA, camera_ids[0])
            )
            rig.add_sensor(
                pycolmap.sensor_t(pycolmap.SensorType.CAMERA, camera_ids[1]),
                pycolmap.Rigid3d(),
            )
            rig_id = db.write_rig(rig)
        for frame_names in frames:
            ids = []
            for sensor, name in enumerate(frame_names):
                image_id = db.write_image(
                    pycolmap.Image(name=name, camera_id=camera_ids[sensor])
                )
                db.write_keypoints(image_id, keypoints)
                db.write_descriptors(image_id, descriptors)
                ids.append((sensor, image_id))
            if rig_id is not None:
                frame = pycolmap.Frame()
                frame.rig_id = rig_id
                for sensor, image_id in ids:
                    frame.add_data_id(
                        pycolmap.data_t(
                            pycolmap.sensor_t(
                                pycolmap.SensorType.CAMERA, camera_ids[sensor]
                            ),
                            image_id,
                        )
                    )
                db.write_frame(frame)


def _stored_pairs(path: Path) -> set[tuple[str, str]]:
    """The pairs of image names the database holds matches for."""
    import sqlite3

    import pycolmap

    with pycolmap.Database.open(str(path)) as db:
        names = {image.image_id: image.name for image in db.read_all_images()}
    con = sqlite3.connect(path)
    try:
        rows = con.execute("SELECT pair_id FROM matches WHERE rows > 0").fetchall()
    finally:
        con.close()
    out = set()
    for (pair_id,) in rows:
        a, b = divmod(pair_id, 2147483647)
        out.add(tuple(sorted((names[a], names[b]))))
    return out


@pytest.mark.parametrize(
    "frames, overlap",
    [
        ([[f"f_{i:03d}.jpg"] for i in range(20)], 4),
        ([[f"cam0/f_{i:03d}.jpg", f"cam1/f_{i:03d}.jpg"] for i in range(9)], 3),
        ([[f"my photos/f {i:03d}.jpg"] for i in range(6)], 2),
    ],
    ids=["single images", "two-sensor rig", "names with spaces"],
)
def test_sequential_pairs_are_colmaps_on_zero_padded_names(tmp_path, frames, overlap):
    """Where the image name order is plain name order, `sfm match
    --sequential` matches exactly the pairs COLMAP's own sequential matcher
    (quadratic overlap, rig images expanded) matches."""
    import pycolmap

    from sfmtool.feature_match._run import _match_sequential

    ours = tmp_path / "ours.db"
    colmaps = tmp_path / "colmap.db"
    _synthetic_db(ours, frames)
    _synthetic_db(colmaps, frames)
    _match_sequential(ours, tmp_path, overlap)
    pycolmap.match_sequential(
        str(colmaps),
        pairing_options=pycolmap.SequentialPairingOptions(
            overlap=overlap, quadratic_overlap=True
        ),
    )
    expected = _stored_pairs(colmaps)
    assert len(expected) > len(frames)
    assert _stored_pairs(ours) == expected
