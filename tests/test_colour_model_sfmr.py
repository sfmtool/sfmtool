# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The colour model of a `.sfmr` file through Python: the dict `read_sfmr`
returns and `write_sfmr` takes, a reconstruction's load and save, the rule
`clone_with_changes` carries it by, the commands that change images, and
`sfm ws upgrade`. Python has no accessor for a reconstruction's colour model,
so every test reads it back from a file it wrote under `tmp_path`. See
`specs/formats/sfmr-file-format.md` § "11. Colour model (version 19+)"."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import (
    read_sfmr,
    read_sfmr_content_hash,
    read_sfmr_metadata,
    verify_sfmr,
    write_sfmr,
)
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

IMAGES_DIR = Path(__file__).parent.parent / "test-data" / "images"

COLUMNS = [
    "image_exposure_offsets",
    "image_channel_offsets_rgb",
    "image_status",
    "image_record_standard_errors_rgb",
    "camera_vignetting_rgb_r2_r4_r6",
    "camera_vignetting_covered_radii",
]


def calibrated_model(images: int, cameras: int) -> dict:
    """A colour model with a distinct value in every place: every image
    calibrated but image 1, image 2 with a standard error that is not known,
    the images in two connected sets, and every camera with a curve."""
    step = np.arange(images, dtype=np.float32) / 64
    exposure = (0.25 - step).astype(np.float32)
    channels = np.stack([step, -0.5 * step, -0.5 * step], axis=1).astype(np.float32)
    status = np.ones(images, dtype=np.uint8)
    errors = np.tile(np.array([0.01, 0.02, 0.03], dtype=np.float32), (images, 1))
    errors += (np.arange(images, dtype=np.float32) / 1024)[:, None]
    exposure[1], channels[1], status[1] = 0.0, 0.0, 0
    errors[[1, 2]] = np.nan
    vignetting = np.zeros((cameras, 3, 3), dtype=np.float32)
    for c in range(cameras):
        for ch in range(3):
            vignetting[c, ch] = -0.125 * (c + ch + 1) + 0.03125 * np.arange(3)
    return {
        "image_exposure_offsets": exposure,
        "image_channel_offsets_rgb": channels,
        "image_status": status,
        "image_record_standard_errors_rgb": errors,
        "camera_vignetting_rgb_r2_r4_r6": vignetting,
        "camera_vignetting_covered_radii": (
            0.75 + np.arange(cameras, dtype=np.float32) / 16
        ),
        "calibration": {
            "image_connected_sets": (np.arange(images) % 2).astype(np.uint32),
            "point_count": 259,
            "observation_count": 1235,
            "held_out_leftover_stops_rgb": [0.5, 0.25, 0.125],
            "held_out_leftover_common_stops": 0.375,
            "held_out_leftover_chromatic_stops": 0.0625,
            "options": {
                "min_observations": 3,
                "min_texels": 20,
                "trim_share": 0.75,
                "max_rounds": 10,
                "tolerance_stops": 0.0078125,
                "sampler": "per_view",
                "anisotropic_threshold": 1.5,
            },
        },
    }


def assert_same_model(got: dict, want: dict):
    """Every column the same to the bit, `NaN`s included, and the same
    calibration record."""
    for key in COLUMNS:
        assert got[key].dtype == want[key].dtype, key
        assert got[key].tobytes() == want[key].tobytes(), key
    if want["calibration"] is None:
        assert got["calibration"] is None
        return
    got_record, want_record = dict(got["calibration"]), dict(want["calibration"])
    np.testing.assert_array_equal(
        got_record.pop("image_connected_sets"),
        want_record.pop("image_connected_sets"),
    )
    assert got_record == want_record


@pytest.fixture
def calibrated(tmp_path) -> tuple[Path, dict]:
    """A copy of the seoul_bull ground truth's reconstruction in a workspace
    under `tmp_path`, written with a calibrated colour model; and the model."""
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    model = calibrated_model(len(data["image_names"]), len(data["cameras"]))
    data["colour_model"] = model
    path = tmp_path / "calibrated.sfmr"
    write_sfmr(path, data)
    return path, model


def test_a_checked_in_file_reads_with_the_identity_model():
    """A file older than version 19 holds no colour model and reads, where it
    is, as the identity model with no image calibrated."""
    data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    assert data["metadata"]["version"] < 19
    model = data["colour_model"]
    images, cameras = len(data["image_names"]), len(data["cameras"])
    assert model["calibration"] is None
    assert model["image_status"].tolist() == [0] * images
    assert not model["image_exposure_offsets"].any()
    assert not model["image_channel_offsets_rgb"].any()
    assert np.isnan(model["image_record_standard_errors_rgb"]).all()
    assert model["image_record_standard_errors_rgb"].shape == (images, 3)
    assert model["camera_vignetting_rgb_r2_r4_r6"].shape == (cameras, 3, 3)
    assert not model["camera_vignetting_rgb_r2_r4_r6"].any()
    assert not model["camera_vignetting_covered_radii"].any()


@pytest.mark.parametrize(
    "path", sorted(IMAGES_DIR.glob("*/*.sfmr")), ids=lambda path: path.name
)
def test_every_checked_in_file_still_loads_in_place(path):
    """Each checked-in `.sfmr` file loads where it is, at the version it
    holds, and verifies."""
    assert read_sfmr_metadata(path)["version"] in (16, 17, 18)
    assert verify_sfmr(path) == (True, [])
    recon = SfmrReconstruction.load(path)
    assert recon.image_count > 0


def test_the_dict_round_trips_a_calibrated_model_bit_for_bit(calibrated):
    path, model = calibrated
    assert verify_sfmr(path) == (True, [])
    data = read_sfmr(path)
    assert data["metadata"]["version"] == 19
    assert_same_model(data["colour_model"], model)
    # Written again from what was read: the same content.
    again = path.with_name("again.sfmr")
    write_sfmr(again, data)
    assert read_sfmr_content_hash(again) == read_sfmr_content_hash(path)


def test_a_dict_without_the_key_writes_the_identity_model(tmp_path):
    data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    identity = data.pop("colour_model")
    path = tmp_path / "plain.sfmr"
    write_sfmr(path, data)
    assert_same_model(read_sfmr(path)["colour_model"], identity)
    # The model is part of what the file is: a fitted one is another content.
    data["colour_model"] = calibrated_model(
        len(data["image_names"]), len(data["cameras"])
    )
    fitted = tmp_path / "fitted.sfmr"
    write_sfmr(fitted, data)
    assert read_sfmr_content_hash(fitted) != read_sfmr_content_hash(path)


def test_a_model_the_format_does_not_allow_is_refused(tmp_path):
    data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    images, cameras = len(data["image_names"]), len(data["cameras"])
    path = tmp_path / "refused.sfmr"

    model = calibrated_model(images, cameras)
    model["image_exposure_offsets"][1] = 0.5
    data["colour_model"] = model
    with pytest.raises(Exception, match="image 1 is not calibrated and its record"):
        write_sfmr(path, data)

    data["colour_model"] = calibrated_model(images + 1, cameras)
    with pytest.raises(
        Exception, match="colour_model/image_exposure_offsets has shape"
    ):
        write_sfmr(path, data)

    model = calibrated_model(images, cameras)
    model["image_status"] = model["image_status"].astype(np.float32)
    data["colour_model"] = model
    with pytest.raises(TypeError, match=r"colour_model\['image_status'\] must be"):
        write_sfmr(path, data)
    assert not path.exists()


def test_a_reconstruction_loads_and_saves_the_model_unchanged(calibrated):
    path, model = calibrated
    recon = SfmrReconstruction.load(path)
    saved = path.with_name("saved.sfmr")
    recon.save(saved)
    assert_same_model(read_sfmr(saved)["colour_model"], model)
    assert read_sfmr_content_hash(saved) == read_sfmr_content_hash(path)
    assert verify_sfmr(saved) == (True, [])


def test_from_data_takes_the_model_of_the_dict(calibrated):
    path, model = calibrated
    recon = SfmrReconstruction.from_data(path.parent, read_sfmr(path))
    saved = path.with_name("from_data.sfmr")
    recon.save(saved)
    assert_same_model(read_sfmr(saved)["colour_model"], model)


def test_a_clone_that_keeps_the_images_keeps_the_model(calibrated):
    path, model = calibrated
    recon = SfmrReconstruction.load(path)
    # No change, and a change to the poses only.
    for clone in [
        recon.clone_with_changes(),
        recon.clone_with_changes(translations=np.asarray(recon.translations) + 1.0),
    ]:
        saved = path.with_name("clone.sfmr")
        clone.save(saved)
        assert_same_model(read_sfmr(saved)["colour_model"], model)


def test_a_clone_carries_each_record_with_the_image_of_its_name(calibrated):
    """Two images swapped by name take their records with them, with their
    standard errors and their connected sets."""
    path, model = calibrated
    recon = SfmrReconstruction.load(path)
    names = list(recon.image_names)
    names[0], names[3] = names[3], names[0]
    clone = recon.clone_with_changes(image_names=names)
    saved = path.with_name("swapped.sfmr")
    clone.save(saved)
    got = read_sfmr(saved)["colour_model"]
    order = list(range(len(names)))
    order[0], order[3] = 3, 0
    want = dict(model)
    for key in COLUMNS[:4]:
        want[key] = model[key][order]
    want["calibration"] = dict(model["calibration"])
    want["calibration"]["image_connected_sets"] = model["calibration"][
        "image_connected_sets"
    ][order]
    assert_same_model(got, want)


def test_a_clone_leaves_an_image_of_another_name_or_camera_not_calibrated(calibrated):
    path, model = calibrated
    recon = SfmrReconstruction.load(path)
    names = list(recon.image_names)

    def saved_model(clone, name):
        out = path.with_name(name)
        # Saved with an operation, which brings the metadata's camera count
        # to the cameras the clone has.
        clone.save(out, operation="clone")
        return read_sfmr(out)["colour_model"]

    def reset(model, image):
        """`model` with `image` not calibrated."""
        want = {key: value.copy() for key, value in model.items() if key in COLUMNS}
        want["image_exposure_offsets"][image] = 0.0
        want["image_channel_offsets_rgb"][image] = 0.0
        want["image_status"][image] = 0
        want["image_record_standard_errors_rgb"][image] = np.nan
        return want

    # A second photograph under another name takes image 4's place: the
    # record described the photograph that was there.
    shutil.copy(SEOUL_BULL_DIR / names[4], path.parent / "another.jpg")
    renamed = names.copy()
    renamed[4] = "another.jpg"
    got = saved_model(recon.clone_with_changes(image_names=renamed), "renamed.sfmr")
    want = reset(model, 4)
    for key in COLUMNS:
        assert got[key].tobytes() == want[key].tobytes(), key
    # The other images keep their sets and the calibration its figures.
    sets = got["calibration"]["image_connected_sets"]
    np.testing.assert_array_equal(
        np.delete(sets, 4),
        np.delete(model["calibration"]["image_connected_sets"], 4),
    )
    assert sets[4] not in np.delete(sets, 4)
    assert (
        got["calibration"]["held_out_leftover_stops_rgb"]
        == model["calibration"]["held_out_leftover_stops_rgb"]
    )

    # Image 5 paired with a second camera: its record was fitted with the
    # first camera's curve, so it is not calibrated, and the new camera has
    # no curve.
    cameras = list(recon.cameras)
    indexes = np.asarray(recon.camera_indexes).copy()
    indexes[5] = 1
    got = saved_model(
        recon.clone_with_changes(
            cameras=cameras + [cameras[0]], camera_indexes=indexes
        ),
        "second_camera.sfmr",
    )
    want = reset(model, 5)
    for key in COLUMNS[:4]:
        assert got[key].tobytes() == want[key].tobytes(), key
    assert (
        got["camera_vignetting_rgb_r2_r4_r6"][0].tobytes()
        == model["camera_vignetting_rgb_r2_r4_r6"][0].tobytes()
    )
    assert not got["camera_vignetting_rgb_r2_r4_r6"][1].any()
    assert got["camera_vignetting_covered_radii"].tolist() == [0.75, 0.0]


def test_a_command_that_removes_images_carries_the_model(calibrated):
    """`sfm xform` with a similarity and an image range keeps the record, the
    standard error and the connected set of each image it keeps, the
    camera's curve and the figures of the calibration."""
    path, model = calibrated
    kept = path.with_name("kept.sfmr")
    result = CliRunner().invoke(
        main,
        ["xform", str(path), str(kept), "--scale", "2.5", "--include-range", "3-9"],
    )
    assert result.exit_code == 0, result.output
    data = read_sfmr(kept)
    source = read_sfmr(path)
    rows = [source["image_names"].index(name) for name in data["image_names"]]
    assert 0 < len(rows) < len(source["image_names"])
    got = data["colour_model"]
    for key in COLUMNS[:4]:
        assert got[key].tobytes() == model[key][rows].tobytes(), key
    np.testing.assert_array_equal(
        got["calibration"]["image_connected_sets"],
        model["calibration"]["image_connected_sets"][rows],
    )
    assert got["calibration"]["point_count"] == 259
    assert (
        got["calibration"]["held_out_leftover_stops_rgb"]
        == model["calibration"]["held_out_leftover_stops_rgb"]
    )
    for key in COLUMNS[4:]:
        assert got[key].tobytes() == model[key].tobytes(), key


@pytest.mark.parametrize(
    "name",
    [
        "seoul_bull_sculpture_ground_truth_v01.sfmr",
        "seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr",
    ],
)
def test_ws_upgrade_rewrites_a_copy_of_a_checked_in_file_at_version_19(tmp_path, name):
    """A version 16 and a version 18 checked-in file, copied with their
    workspace marker: `sfm ws upgrade` rewrites each at version 19 with the
    identity model, and a calibrated version 19 file is left as it is."""
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    path = Path(shutil.copy(SEOUL_BULL_DIR / name, tmp_path / name))
    before = read_sfmr(path)
    assert before["metadata"]["version"] in (16, 18)
    current = tmp_path / "current.sfmr"
    fitted = dict(before)
    fitted["colour_model"] = calibrated_model(
        len(before["image_names"]), len(before["cameras"])
    )
    write_sfmr(current, fitted)
    current_hash = read_sfmr_content_hash(current)

    result = CliRunner().invoke(main, ["ws", "upgrade", str(tmp_path)], input="y\n")
    assert result.exit_code == 0, result.output
    after = read_sfmr(path)
    assert after["metadata"]["version"] == 19
    assert verify_sfmr(path) == (True, [])
    assert_same_model(after["colour_model"], before["colour_model"])
    assert after["colour_model"]["calibration"] is None
    np.testing.assert_array_equal(after["positions_xyzw"], before["positions_xyzw"])
    assert after["image_names"] == before["image_names"]
    assert read_sfmr_content_hash(current) == current_hash
