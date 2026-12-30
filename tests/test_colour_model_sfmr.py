# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The colour model of a `.sfmr` file through Python: the dict `read_sfmr`
returns and `write_sfmr` takes, a reconstruction's load and save, the rule
`clone_with_changes` carries it by, the commands that change images, and
`sfm ws upgrade`. Each test reads the model back from a file it wrote under
`tmp_path`, so what it checks is what the file holds; the reconstruction's
`colour_model` getter and its operations are tested in
`tests/rust_bindings/reconstruction/test_colour_model_rust_bindings.py`. See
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
from sfmtool.geometry import CameraIntrinsics
from sfmtool.patches import PatchCloud
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR, SEOUL_BULL_GROUND_TRUTH

IMAGES_DIR = Path(__file__).parent.parent / "test-data" / "images"

COLUMNS = [
    "image_exposure_offsets",
    "image_channel_offsets_rgb",
    "image_status",
    "image_exposure_offset_standard_errors",
    "image_channel_offset_standard_errors",
    "camera_vignetting_rgb_r2_r4_r6",
    "camera_vignetting_covered_radii",
    "camera_response_q2",
    "camera_response_covered_levels",
    "camera_response_status",
]

# The three per-camera response columns, the last of `COLUMNS`.
RESPONSE_COLUMNS = COLUMNS[7:]


def calibrated_model(images: int, cameras: int) -> dict:
    """A colour model with a distinct value in every place: every image
    calibrated but image 1, image 2 with a standard error that is not known,
    the images in two connected sets, and every camera with a vignetting
    curve and a calibrated response of its own."""
    step = np.arange(images, dtype=np.float32) / 64
    exposure = (0.25 - step).astype(np.float32)
    # `+ 0.0` so that image 0 holds `+0`, the spelling a file stores.
    channels = np.stack([step, -0.5 * step + 0.0, -0.5 * step + 0.0], axis=1)
    channels = channels.astype(np.float32)
    status = np.ones(images, dtype=np.uint8)
    exposure_errors = (0.01 + np.arange(images) / 1024).astype(np.float32)
    channel_errors = (0.02 + np.arange(images) / 1024).astype(np.float32)
    exposure[1], channels[1], status[1] = 0.0, 0.0, 0
    exposure_errors[[1, 2]] = np.nan
    channel_errors[[1, 2]] = np.nan
    vignetting = np.zeros((cameras, 3, 3), dtype=np.float32)
    for c in range(cameras):
        for ch in range(3):
            vignetting[c, ch] = -0.125 * (c + ch + 1) + 0.03125 * np.arange(3)
    return {
        "image_exposure_offsets": exposure,
        "image_channel_offsets_rgb": channels,
        "image_status": status,
        "image_exposure_offset_standard_errors": exposure_errors,
        "image_channel_offset_standard_errors": channel_errors,
        "camera_vignetting_rgb_r2_r4_r6": vignetting,
        "camera_vignetting_covered_radii": (
            0.75 + np.arange(cameras, dtype=np.float32) / 16
        ),
        "camera_response_q2": (-0.5 - np.arange(cameras, dtype=np.float32) / 4),
        "camera_response_covered_levels": (
            200.5 + np.arange(cameras, dtype=np.float32)
        ),
        "camera_response_status": np.ones(cameras, dtype=np.uint8),
        "calibration": {
            "image_connected_sets": (np.arange(images) % 2).astype(np.uint32),
            "point_count": 259,
            "observation_count": 1235,
            "held_out_leftover_stops_rgb": [0.5, 0.25, 0.125],
            "held_out_leftover_levels_rgb": [5.5, 4.25, 6.125],
            "held_out_leftover_common_stops": 0.375,
            "held_out_leftover_chromatic_stops": 0.0625,
            "held_out_view_spread_common_stops": 0.1875,
            "held_out_view_spread_chromatic_stops": 0.046875,
            "held_out_record_variance_ratio_common": 0.015625,
            "held_out_record_variance_ratio_chromatic": 0.03125,
            "options": {
                "min_observations": 3,
                "min_texels": 20,
                "trim_share": 0.75,
                "max_rounds": 10,
                "tolerance_stops": 0.0078125,
                "sampler": "per_view",
                "anisotropic_threshold": 1.5,
            },
            "colour_test": colour_test(),
            "view_direction_term": None,
        },
    }


def colour_test() -> dict:
    """A stored colour test with a distinct value in every place, each float
    one a `float32` holds exactly."""
    return {
        "resolution": 24,
        "noise_floor_variances_levels2": [[1.25, 0.375], [0.5, 0.0], [0.25, 0.0625]],
        "noise_floors_fitted": True,
        "bar": 31.75,
        "min_region_texels": 7,
        "null_source": "near_identical_pairs",
        "null_pair_count": 4519,
        "null_view_count": 4402,
        "options": {
            "texel_quantile": 0.9973,
            "view_quantile": 0.99,
            "min_null_pairs": 100,
            "pair_max_angle_deg": 5.0,
            "pair_max_scale_ratio": 1.15,
            "sampler": "per_view",
            "anisotropic_threshold": 1.5,
            "view_direction_term": False,
        },
    }


# The figures of view-direction terms, each float one a `float32` holds.
FIGURES = {
    "leftover_stops": 0.0625,
    "leftover_without_term_stops": 0.125,
    "coefficient_spread_stops": 0.25,
    "gain_noise_factor": 1.5,
    "min_views": 4,
    "point_count": 180,
}


def with_view_direction_terms(data: dict) -> dict:
    """`data`, of a reconstruction with patch frames, with a calibrated model
    that holds `FIGURES` and a term on every even point: values a `float16`
    holds, another for each of them."""
    model = calibrated_model(len(data["image_names"]), len(data["cameras"]))
    model["calibration"]["view_direction_term"] = dict(FIGURES)
    points = len(data["positions_xyzw"])
    fitted = np.arange(points) % 2 == 0
    fitted &= data["positions_xyzw"][:, 3] != 0
    fitted &= data["patch_u_halfvec_xyz"].any(axis=1)
    coefficients = np.zeros((points, 3), dtype=np.float32)
    steps = (np.arange(points, dtype=np.float32) % 128) / 256
    coefficients[fitted] = np.stack([steps, 0.5 - steps, steps - 0.75], 1)[fitted]
    return {
        **data,
        "colour_model": model,
        "point_view_direction_coefficients": coefficients,
        "point_view_direction_status": fitted.astype(np.uint8),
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
    for key in [
        "image_exposure_offset_standard_errors",
        "image_channel_offset_standard_errors",
    ]:
        assert np.isnan(model[key]).all()
        assert model[key].shape == (images,)
    assert model["camera_vignetting_rgb_r2_r4_r6"].shape == (cameras, 3, 3)
    assert not model["camera_vignetting_rgb_r2_r4_r6"].any()
    assert not model["camera_vignetting_covered_radii"].any()
    # Every camera with the identity response.
    for key in RESPONSE_COLUMNS:
        assert model[key].shape == (cameras,), key
        assert not model[key].any(), key
    assert model["camera_response_q2"].dtype == np.float32
    assert model["camera_response_covered_levels"].dtype == np.float32
    assert model["camera_response_status"].dtype == np.uint8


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
    assert data["metadata"]["version"] == 22
    assert_same_model(data["colour_model"], model)
    assert data["colour_model"]["calibration"]["held_out_leftover_levels_rgb"] == [
        5.5,
        4.25,
        6.125,
    ]
    assert data["colour_model"]["calibration"]["colour_test"] == colour_test()
    # Written again from what was read: the same content.
    again = path.with_name("again.sfmr")
    write_sfmr(again, data)
    assert read_sfmr_content_hash(again) == read_sfmr_content_hash(path)


def test_the_view_direction_terms_round_trip_through_a_file(tmp_path):
    """The two columns and their figures through `write_sfmr`, `read_sfmr`,
    a load, the getters and a save."""
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    plain = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    names = ["point_view_direction_coefficients", "point_view_direction_status"]
    # An older file has none: every point not fitted.
    points = len(plain["positions_xyzw"])
    assert plain[names[0]].dtype == np.float32
    assert plain[names[0]].shape == (points, 3)
    assert not plain[names[0]].any()
    assert plain[names[1]].tolist() == [0] * points

    data = with_view_direction_terms(plain)
    assert 0 < data[names[1]].sum() < points
    path, saved = tmp_path / "terms.sfmr", tmp_path / "saved.sfmr"
    write_sfmr(path, data)
    recon = SfmrReconstruction.load(path)
    recon.save(saved)
    for file in (path, saved):
        assert verify_sfmr(file) == (True, [])
        got = read_sfmr(file)
        for name in names:
            np.testing.assert_array_equal(got[name], data[name])
        assert got["colour_model"]["calibration"]["view_direction_term"] == FIGURES
    for name in names:
        value = getattr(recon, name)
        np.testing.assert_array_equal(value, data[name])
        assert not value.flags.writeable
    assert recon.colour_model["calibration"]["view_direction_term"] == FIGURES


def test_the_view_direction_terms_a_dict_holds_are_checked(tmp_path):
    plain = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    path = tmp_path / "out.sfmr"
    coefficients = "point_view_direction_coefficients"
    status = "point_view_direction_status"
    fitted = int(np.flatnonzero(with_view_direction_terms(plain)[status])[1])

    def refused(edit, error, message):
        data = with_view_direction_terms(plain)
        edit(data)
        with pytest.raises(error, match=message):
            write_sfmr(path, data)
        with pytest.raises(error, match=message):
            SfmrReconstruction.from_data(tmp_path, data)
        assert not path.exists()

    def calibration(data):
        return data["colour_model"]["calibration"]

    refused(lambda d: d.pop(status), ValueError, "together or not at all")
    refused(lambda d: d.update({status: d[status].astype(np.int32)}), TypeError, status)
    refused(lambda d: d[status].__setitem__(fitted, 0), ValueError, f"point {fitted}")
    refused(
        lambda d: d[coefficients].__setitem__((fitted, 1), np.nan),
        ValueError,
        "finite",
    )
    refused(
        lambda d: d.update({coefficients: d[coefficients][:-1]}), ValueError, "shape"
    )
    refused(
        lambda d: calibration(d).update(view_direction_term=None),
        ValueError,
        "view_direction_term",
    )
    refused(
        lambda d: calibration(d).pop("view_direction_term"),
        KeyError,
        "view_direction_term",
    )
    refused(
        lambda d: calibration(d)["view_direction_term"].update(phi=1.0),
        ValueError,
        "unexpected key 'phi'",
    )
    refused(
        lambda d: calibration(d)["view_direction_term"].update(leftover_stops=0.5),
        ValueError,
        "leftover_stops is 0.5",
    )
    refused(
        lambda d: calibration(d)["colour_test"]["options"].pop("view_direction_term"),
        KeyError,
        "view_direction_term",
    )


def test_a_dict_whose_points_were_dropped_converts_and_writes(tmp_path):
    """The dict of a file with no term, one point taken out of every column
    but the two of the terms, is taken by `from_data` as by `write_sfmr`; with
    a term, both refuse it."""
    names = ["point_view_direction_coefficients", "point_view_direction_status"]
    plain = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    points, last = len(plain["positions_xyzw"]), len(plain["positions_xyzw"]) - 1
    keep = plain["point_indexes"] != last
    rows = {points: slice(last), len(keep): keep}
    assert len(rows) == 2

    def without_last_point(data):
        out = {
            key: value[rows[len(value)]]
            if isinstance(value, np.ndarray) and key not in names and len(value) in rows
            else value
            for key, value in data.items()
        }
        out["metadata"] = {
            **data["metadata"],
            "point_count": last,
            "observation_count": int(keep.sum()),
        }
        return out

    path = tmp_path / "out.sfmr"
    data = without_last_point(plain)
    assert [len(data[name]) for name in names] == [points, points]
    recon = SfmrReconstruction.from_data(tmp_path, data)
    assert recon.point_count == last
    assert recon.point_view_direction_status.tolist() == [0] * last
    write_sfmr(path, data)
    assert read_sfmr(path)[names[0]].shape == (last, 3)

    termed = without_last_point(with_view_direction_terms(plain))
    with pytest.raises(ValueError, match="shape"):
        SfmrReconstruction.from_data(tmp_path, termed)
    with pytest.raises(ValueError, match="shape"):
        write_sfmr(path, termed)


def test_clone_with_changes_carries_the_view_direction_terms(tmp_path):
    data = with_view_direction_terms(read_sfmr(SEOUL_BULL_GROUND_TRUTH))
    terms = data["point_view_direction_coefficients"]
    status = data["point_view_direction_status"]
    recon = SfmrReconstruction.from_data(tmp_path, data)
    n = recon.point_count

    # A point whose centre moves keeps its term; each point taken from
    # another takes that one's, and one with no source has none.
    moved = recon.clone_with_changes(positions=recon.positions + 0.25)
    np.testing.assert_array_equal(moved.point_view_direction_coefficients, terms)
    np.testing.assert_array_equal(moved.point_view_direction_status, status)
    sources = np.arange(n)
    sources[0] = -1
    renamed = recon.clone_with_changes(source_point_indexes=sources)
    assert status[0] == 1
    assert renamed.point_view_direction_status[0] == 0
    np.testing.assert_array_equal(
        renamed.point_view_direction_coefficients[1:], terms[1:]
    )

    # Each frame a half turn about its normal, which negates `u` and `v`.
    u, v = data["patch_u_halfvec_xyz"], data["patch_v_halfvec_xyz"]
    centres = data["positions_xyzw"]
    turned = recon.clone_with_changes(
        patches=PatchCloud.from_halfvec_arrays(-u, -v, centres)
    )
    np.testing.assert_array_equal(turned.point_view_direction_status, status)
    np.testing.assert_allclose(
        turned.point_view_direction_coefficients,
        terms * [-1, -1, 1],
        atol=1e-5,
    )
    # Twice the size, and no frame at all: no term is left, nor a figure.
    for patches in (PatchCloud.from_halfvec_arrays(2 * u, 2 * v, centres), None):
        out = recon.clone_with_changes(patches=patches)
        assert not out.point_view_direction_status.any()
        assert not out.point_view_direction_coefficients.any()
        assert out.colour_model["calibration"]["view_direction_term"] is None

    # Another colour model takes the terms with it, the same one keeps them.
    kept = recon.clone_with_changes(colour_model=recon.colour_model)
    np.testing.assert_array_equal(kept.point_view_direction_status, status)
    plain = recon.clone_with_changes(
        colour_model=calibrated_model(recon.image_count, recon.camera_count)
    )
    assert not plain.point_view_direction_status.any()


def test_clone_with_changes_sets_and_checks_the_view_direction_terms(tmp_path):
    data = with_view_direction_terms(read_sfmr(SEOUL_BULL_GROUND_TRUTH))
    terms = data["point_view_direction_coefficients"]
    status = data["point_view_direction_status"]
    recon = SfmrReconstruction.from_data(tmp_path, data)

    def change(coefficients, codes, **kwargs):
        return recon.clone_with_changes(
            point_view_direction_coefficients=coefficients,
            point_view_direction_status=codes,
            **kwargs,
        )

    halved = change(terms / 2, status)
    np.testing.assert_array_equal(halved.point_view_direction_coefficients, terms / 2)
    dropped = change(None, None)
    assert not dropped.point_view_direction_status.any()
    # Set with the model whose figures they need.
    both = dropped.clone_with_changes(
        point_view_direction_status=status,
        point_view_direction_coefficients=terms,
        colour_model=recon.colour_model,
    )
    np.testing.assert_array_equal(both.point_view_direction_coefficients, terms)
    np.testing.assert_array_equal(both.point_view_direction_status, status)

    with pytest.raises(ValueError, match="passed together"):
        recon.clone_with_changes(point_view_direction_status=status)
    with pytest.raises(ValueError, match="passed together"):
        change(terms, None)
    with pytest.raises(ValueError, match="point 0"):
        change(terms, np.zeros_like(status))
    with pytest.raises(ValueError, match="view_direction_term"):
        change(terms, status, colour_model=None)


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

    # An identity model of other counts stands for the identity model of
    # the file's, so it is written; zeros of a shape no counts give are not
    # one and are refused, by a write and by `from_data`.
    identity = read_sfmr(SEOUL_BULL_GROUND_TRUTH)["colour_model"]
    grown = {
        key: np.concatenate([value, value[:1]]) if key != "calibration" else None
        for key, value in identity.items()
    }
    data["colour_model"] = grown
    write_sfmr(path, data)
    assert_same_model(read_sfmr(path)["colour_model"], identity)
    path.unlink()
    wide = dict(identity)
    wide["image_channel_offsets_rgb"] = np.zeros((images + 5, 7), dtype=np.float32)
    data["colour_model"] = wide
    with pytest.raises(ValueError, match="colour_model/image_channel_offsets_rgb"):
        write_sfmr(path, data)
    with pytest.raises(ValueError, match="colour_model/image_channel_offsets_rgb"):
        SfmrReconstruction.from_data(tmp_path, data)

    # A key the dict does not define, at each of its three levels.
    for edit, message in [
        (lambda m: m.update(exposure=1), "colour_model has unexpected key 'exposure'"),
        (
            lambda m: m["calibration"].update(rounds=3),
            r"colour_model\['calibration'\] has unexpected key 'rounds'",
        ),
        (
            lambda m: m["calibration"]["options"].update(seed=0),
            r"colour_model\['calibration'\]\['options'\] has unexpected key 'seed'",
        ),
    ]:
        model = calibrated_model(images, cameras)
        edit(model)
        data["colour_model"] = model
        with pytest.raises(ValueError, match=message):
            write_sfmr(path, data)
        with pytest.raises(ValueError, match=message):
            SfmrReconstruction.from_data(tmp_path, data)

    model = calibrated_model(images, cameras)
    model["image_status"] = model["image_status"].astype(np.float32)
    data["colour_model"] = model
    with pytest.raises(TypeError, match=r"colour_model\['image_status'\] must be"):
        write_sfmr(path, data)
    assert not path.exists()


def test_a_response_the_format_does_not_allow_is_refused(tmp_path):
    """A dict without a response column, or a calibration without the
    leftover in stored levels, raises `KeyError` naming it; a response
    column of another dtype `TypeError`; and a response the format refuses
    `ValueError`, from a write, from `from_data` and from
    `clone_with_changes`."""
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    images, cameras = len(data["image_names"]), len(data["cameras"])
    path = tmp_path / "refused.sfmr"
    recon = SfmrReconstruction.from_data(tmp_path, data)

    def refused(model, error, message):
        data["colour_model"] = model
        with pytest.raises(error, match=message):
            write_sfmr(path, data)
        with pytest.raises(error, match=message):
            SfmrReconstruction.from_data(tmp_path, data)
        with pytest.raises(error, match=message):
            recon.clone_with_changes(colour_model=model)
        assert not path.exists()

    for key in RESPONSE_COLUMNS:
        model = calibrated_model(images, cameras)
        del model[key]
        refused(model, KeyError, key)
    model = calibrated_model(images, cameras)
    del model["calibration"]["held_out_leftover_levels_rgb"]
    refused(model, KeyError, "held_out_leftover_levels_rgb")
    for key in (
        "held_out_view_spread_common_stops",
        "held_out_view_spread_chromatic_stops",
        "held_out_record_variance_ratio_common",
        "held_out_record_variance_ratio_chromatic",
    ):
        model = calibrated_model(images, cameras)
        del model["calibration"][key]
        refused(model, KeyError, key)
    model = calibrated_model(images, cameras)
    del model["calibration"]["colour_test"]
    refused(model, KeyError, "colour_test")
    model = calibrated_model(images, cameras)
    model["calibration"]["colour_test"]["threshold"] = 3.0
    refused(model, ValueError, "colour_test'\\] has unexpected key 'threshold'")
    model = calibrated_model(images, cameras)
    model["calibration"]["colour_test"]["null_source"] = "some_views"
    refused(model, ValueError, 'null_source\'\\] is "some_views"')
    model = calibrated_model(images, cameras)
    model["camera_response_status"] = model["camera_response_status"].astype(np.int32)
    refused(model, TypeError, r"colour_model\['camera_response_status'\] must be")
    model = calibrated_model(images, cameras)
    model["camera_response_q2"] = model["camera_response_q2"].astype(np.float64)
    refused(model, TypeError, r"colour_model\['camera_response_q2'\] must be")

    for edit, message in [
        (
            lambda m: m["camera_response_covered_levels"].__setitem__(0, 300.0),
            "colour_model/camera_response_covered_levels row 0 is 300",
        ),
        (
            lambda m: m["camera_response_q2"].__setitem__(0, np.inf),
            "colour_model/camera_response_q2 row 0 is not finite",
        ),
        (
            lambda m: m["camera_response_status"].__setitem__(0, 0),
            "camera 0's response is not calibrated and its coefficient is -0.5",
        ),
        (
            lambda m: m["camera_response_status"].__setitem__(0, 2),
            "colour_model/camera_response_status row 0 is 2",
        ),
        (
            lambda m: m["camera_response_q2"].__setitem__(0, 2.0),
            "camera 0's response, coefficient 2 to the covered level 200.5, is not "
            "strictly increasing",
        ),
        (
            lambda m: m.__setitem__(
                "camera_response_q2", np.zeros(cameras + 1, np.float32)
            ),
            r"colour_model/camera_response_q2 has shape \[2\], not \[1\]",
        ),
        (
            lambda m: m["calibration"].__setitem__(
                "held_out_leftover_levels_rgb", [5.5, -1.0, 6.0]
            ),
            "calibration.held_out_leftover_levels_rgb\\[1\\] is -1",
        ),
        (
            lambda m: m["calibration"]["colour_test"].__setitem__("bar", -1.0),
            "calibration.colour_test.bar is -1",
        ),
        (
            lambda m: m["calibration"]["colour_test"].__setitem__(
                "min_region_texels", 600
            ),
            "calibration.colour_test.min_region_texels is 600; it is from 1 to 577",
        ),
    ]:
        model = calibrated_model(images, cameras)
        edit(model)
        refused(model, ValueError, message)

    # A calibration whose leftover in stored levels was not measured holds
    # `None` there, and is written and read back so.
    model = calibrated_model(images, cameras)
    model["calibration"]["held_out_leftover_levels_rgb"] = None
    data["colour_model"] = model
    write_sfmr(path, data)
    assert_same_model(read_sfmr(path)["colour_model"], model)
    assert verify_sfmr(path) == (True, [])
    # So does a calibration that read no colour test, and a test with no bar.
    for test in [None, {**colour_test(), "bar": None, "min_region_texels": 577}]:
        model = calibrated_model(images, cameras)
        model["calibration"]["colour_test"] = test
        data["colour_model"] = model
        write_sfmr(path, data)
        assert_same_model(read_sfmr(path)["colour_model"], model)
        assert verify_sfmr(path) == (True, [])


def test_a_zero_or_a_nan_spelled_another_way_is_the_same_file_content(calibrated):
    """`-0` offsets and other `NaN` bit patterns are written as `+0` and the
    one `NaN`, so the same model has one content hash."""
    path, model = calibrated
    data = read_sfmr(path)
    other = {key: np.copy(value) for key, value in model.items() if key in COLUMNS}
    other["calibration"] = model["calibration"]
    other["image_exposure_offsets"][1] = -0.0
    other["image_channel_offsets_rgb"][1] = -0.0
    exposure_errors = other["image_exposure_offset_standard_errors"].view(np.uint32)
    channel_errors = other["image_channel_offset_standard_errors"].view(np.uint32)
    exposure_errors[1] = 0xFFC00000
    channel_errors[2] = 0x7FC00001
    for key in [
        "image_exposure_offset_standard_errors",
        "image_channel_offset_standard_errors",
    ]:
        assert np.isnan(other[key][[1, 2]]).all()
        assert other[key].tobytes() != model[key].tobytes()
    data["colour_model"] = other
    spelled = path.with_name("spelled.sfmr")
    write_sfmr(spelled, data)
    assert read_sfmr_content_hash(spelled) == read_sfmr_content_hash(path)
    assert_same_model(read_sfmr(spelled)["colour_model"], model)
    # Through a reconstruction too.
    saved = path.with_name("spelled_saved.sfmr")
    SfmrReconstruction.from_data(path.parent, data).save(saved)
    assert_same_model(read_sfmr(saved)["colour_model"], model)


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
    for key in COLUMNS[:5]:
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
        # Saved with no operation stamped: the save itself writes the camera
        # count of the clone's cameras.
        clone.save(out)
        return read_sfmr(out)["colour_model"]

    def reset(model, image):
        """`model` with `image` not calibrated."""
        want = {key: value.copy() for key, value in model.items() if key in COLUMNS}
        want["image_exposure_offsets"][image] = 0.0
        want["image_channel_offsets_rgb"][image] = 0.0
        want["image_status"][image] = 0
        want["image_exposure_offset_standard_errors"][image] = np.nan
        want["image_channel_offset_standard_errors"][image] = np.nan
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

    # Image 5 alone on a second camera of the same size: the camera takes
    # the curve image 5's record was fitted with, the first camera's, and
    # image 5 keeps its record. Each image's correction is what it was.
    cameras = list(recon.cameras)
    indexes = np.asarray(recon.camera_indexes).copy()
    indexes[5] = 1
    got = saved_model(
        recon.clone_with_changes(
            cameras=cameras + [cameras[0]], camera_indexes=indexes
        ),
        "second_camera.sfmr",
    )
    for key in COLUMNS[:5]:
        assert got[key].tobytes() == model[key].tobytes(), key
    for camera in (0, 1):
        assert (
            got["camera_vignetting_rgb_r2_r4_r6"][camera].tobytes()
            == model["camera_vignetting_rgb_r2_r4_r6"][0].tobytes()
        )
    assert got["camera_vignetting_covered_radii"].tolist() == [0.75, 0.75]
    # The response goes with the vignetting.
    assert curves(got) == [curves(model)[0]] * 2

    # Image 5 on a second camera of another size: that camera takes no
    # curve, neither the vignetting nor the response, and image 5 is not
    # calibrated.
    first = cameras[0]
    smaller = CameraIntrinsics(
        first.model, first.width - 2, first.height, dict(first.parameters)
    )
    got = saved_model(
        recon.clone_with_changes(cameras=cameras + [smaller], camera_indexes=indexes),
        "smaller_camera.sfmr",
    )
    assert curves(got)[0] == curves(model)[0]
    assert not got["camera_vignetting_rgb_r2_r4_r6"][1].any()
    for key in RESPONSE_COLUMNS:
        assert got[key][1] == 0, key
    assert got["image_status"][5] == 0


def with_cameras(data: dict, camera_indexes) -> dict:
    """`data`, a dict of a one-camera file, with as many copies of its
    camera as `camera_indexes` names, each image on the camera it gives, and
    a calibrated colour model with a curve of its own for each camera."""
    count = int(max(camera_indexes)) + 1
    out = dict(data)
    out["cameras"] = [data["cameras"][0]] * count
    out["camera_indexes"] = np.asarray(camera_indexes, dtype=np.uint32)
    out["metadata"] = {**data["metadata"], "camera_count": count}
    out["per_image_adjustments"] = [[]] * count
    out["rolling_shutter_scanlines"] = [None] * count
    out["colour_model"] = calibrated_model(len(data["image_names"]), count)
    return out


def curves(model: dict) -> list[bytes]:
    """Each camera's vignetting coefficients and covered radius, and its
    response coefficient, covered level and status, as bytes: every curve a
    camera has, which go together."""
    return [
        b"".join(model[key][camera].tobytes() for key in COLUMNS[5:])
        for camera in range(len(model["camera_vignetting_covered_radii"]))
    ]


def test_a_clone_that_renumbers_cameras_moves_each_curve_with_its_images(tmp_path):
    """Two cameras of one size swapped, with every image's index swapped:
    each curve goes with the images it was fitted with, and every image
    keeps its record. Kept by index, each camera would hold the other
    lens's curve."""
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    source = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    indexes = np.arange(len(source["image_names"])) % 2
    data = with_cameras(source, indexes)
    model = data["colour_model"]
    assert curves(model)[0] != curves(model)[1]
    path = tmp_path / "two_cameras.sfmr"
    write_sfmr(path, data)

    recon = SfmrReconstruction.load(path)
    cameras = list(recon.cameras)
    swapped = recon.clone_with_changes(
        cameras=[cameras[1], cameras[0]],
        camera_indexes=(1 - indexes).astype(np.uint32),
    )
    out = tmp_path / "swapped.sfmr"
    swapped.save(out)
    got = read_sfmr(out)["colour_model"]
    assert curves(got) == [curves(model)[1], curves(model)[0]]
    for key in COLUMNS[:5]:
        assert got[key].tobytes() == model[key].tobytes(), key
    np.testing.assert_array_equal(
        got["calibration"]["image_connected_sets"],
        model["calibration"]["image_connected_sets"],
    )

    # The cameras swapped and the images left where they were: each camera
    # now has the images of the other, so each takes the other's curve, and
    # no image is paired with a curve its record was not fitted with.
    relabelled = recon.clone_with_changes(cameras=[cameras[1], cameras[0]])
    relabelled.save(out)
    got = read_sfmr(out)["colour_model"]
    assert curves(got) == curves(model)
    for key in COLUMNS[:5]:
        assert got[key].tobytes() == model[key].tobytes(), key


def test_a_clone_that_drops_or_joins_cameras_leaves_no_curve_on_another_lens(
    tmp_path,
):
    shutil.copy(SEOUL_BULL_DIR / ".sfm-workspace.json", tmp_path)
    source = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    images = len(source["image_names"])

    # Camera 0 has no image and camera 1 every image. Camera 0 dropped: the
    # camera left, at index 0, takes the curve its images were fitted with,
    # which was camera 1's, and every image keeps its record.
    data = with_cameras(source, np.ones(images, dtype=np.uint32))
    model = data["colour_model"]
    path = tmp_path / "unused_first.sfmr"
    write_sfmr(path, data)
    recon = SfmrReconstruction.load(path)
    dropped = recon.clone_with_changes(
        cameras=[recon.cameras[1]], camera_indexes=np.zeros(images, dtype=np.uint32)
    )
    out = tmp_path / "dropped.sfmr"
    dropped.save(out, operation="clone")
    got = read_sfmr(out)["colour_model"]
    assert curves(got) == [curves(model)[1]]
    for key in COLUMNS[:5]:
        assert got[key].tobytes() == model[key].tobytes(), key

    # Two cameras that each have images joined into one: no one curve was
    # fitted with all of its images, so it has none, and its images are not
    # calibrated. No calibrated image is left, so no calibration record is.
    data = with_cameras(source, np.arange(images) % 2)
    path = tmp_path / "two_cameras.sfmr"
    write_sfmr(path, data)
    recon = SfmrReconstruction.load(path)
    joined = recon.clone_with_changes(
        cameras=[recon.cameras[0]], camera_indexes=np.zeros(images, dtype=np.uint32)
    )
    joined.save(out, operation="clone")
    got = read_sfmr(out)["colour_model"]
    assert not got["camera_vignetting_rgb_r2_r4_r6"].any()
    assert got["camera_vignetting_covered_radii"].tolist() == [0.0]
    for key in RESPONSE_COLUMNS:
        assert got[key].tolist() == [0], key
    assert got["image_status"].tolist() == [0] * images
    assert got["calibration"] is None
    assert joined.colour_model_is_identity and not recon.colour_model_is_identity


def test_a_merge_keeps_the_first_inputs_model_and_no_curve_on_another_lens(
    seoul_bull_workspace, tmp_path, capsys
):
    """The first input has cameras A, B and C; the second takes images of A
    and of B with one camera, so the merge fuses A and B and C moves from
    index 2 to index 1. C keeps its own curve, the fused camera has none,
    the images of C keep their records, and every other image, those the
    second input brings among them, is not calibrated."""
    from sfmtool.merge.reconstructions import COLOUR_MODEL_NOTE, merge_reconstructions
    from sfmtool.reconstruction import RangeExpr
    from sfmtool.xform import IncludeRangeFilter, apply_transforms

    whole = SfmrReconstruction.load(seoul_bull_workspace)
    paths = []
    for name, numbers, cameras in [
        # Images 5 to 17: 5-7 on A, 8-10 on B, 11-17 on C.
        ("first", "5-17", [0] * 3 + [1] * 3 + [2] * 7),
        # Images 1 to 9, on one camera: 5-7 are A's and 8-9 are B's.
        ("second", "1-9", [0] * 9),
    ]:
        subset = apply_transforms(whole, [IncludeRangeFilter(RangeExpr(numbers))])
        plain = tmp_path / f"{name}_plain.sfmr"
        subset.save(plain, operation="xform_test")
        data = with_cameras(read_sfmr(plain), cameras)
        path = seoul_bull_workspace.parent / f"{name}.sfmr"
        write_sfmr(path, data)
        paths.append(path)
    first, second = (read_sfmr(path) for path in paths)
    model = first["colour_model"]
    assert len({*curves(model)}) == 3

    capsys.readouterr()
    merged = merge_reconstructions(
        reconstructions=[SfmrReconstruction.load(path) for path in paths]
    )
    assert COLOUR_MODEL_NOTE in capsys.readouterr().out
    out = tmp_path / "merged.sfmr"
    merged.save(out, operation="merge_test")
    data = read_sfmr(out)
    got = data["colour_model"]

    assert len(data["cameras"]) == 2
    assert data["image_names"][:13] == first["image_names"]
    assert data["camera_indexes"].tolist() == [0] * 6 + [1] * 7 + [0] * 4
    # The fused camera has no curve, and C, now at index 1, has C's.
    assert not got["camera_vignetting_rgb_r2_r4_r6"][0].any()
    assert got["camera_vignetting_covered_radii"][0] == 0.0
    for key in RESPONSE_COLUMNS:
        assert got[key][0] == 0, key
    assert curves(got)[1] == curves(model)[2]
    # C's images keep their records; the images of A and B and the four the
    # second input brings are not calibrated.
    for key in COLUMNS[:5]:
        assert got[key][6:13].tobytes() == model[key][6:13].tobytes(), key
    assert got["image_status"].tolist() == [0] * 6 + [1] * 7 + [0] * 4
    assert not got["image_exposure_offsets"][[*range(6), *range(13, 17)]].any()
    assert got["calibration"]["point_count"] == 259
    assert second["colour_model"]["image_status"].sum() > 0


def test_a_merge_leaves_no_point_with_an_input_points_term(
    seoul_bull_workspace, monkeypatch
):
    """A merge renumbers the points, so where it gives as many as its first
    input has, no row keeps the term or the measured surface of the input's
    point of that index."""
    from sfmtool.merge import reconstructions as merge

    # The poses are not what is tested, and refining them is the slow step.
    monkeypatch.setattr(
        merge, "refine_camera_poses", lambda **kwargs: kwargs["merged_images"]
    )
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    n, m = recon.point_count, len(recon.track_point_indexes)
    axis = np.tile(np.float32([0.125, 0.0, 0.0]), (n, 1))
    model = calibrated_model(recon.image_count, recon.camera_count)
    model["calibration"]["view_direction_term"] = dict(FIGURES)
    first = recon.clone_with_changes(
        patches=PatchCloud.from_halfvec_arrays(
            axis, axis[:, [1, 0, 2]], recon.positions_xyzw
        )
    ).clone_with_changes(
        colour_model=model,
        point_view_direction_coefficients=np.full((n, 3), 0.25, np.float32),
        point_view_direction_status=np.ones(n, np.uint8),
        patch_height_codes_y_x=np.zeros((n, 4, 4), np.int8),
        patch_visibility_y_x_bits=np.full((m, 2), 255, np.uint8),
        patch_surface_status=np.ones(n, np.uint8),
    )
    assert first.point_view_direction_status.all()
    assert first.patch_surface_status.all()
    second = first.subset_by_image_indices(
        np.arange(recon.image_count - 1, dtype=np.uint32), drop_orphaned_points=True
    )

    merged = merge.merge_reconstructions([first, second])

    # As many points, in another order.
    assert merged.point_count == n
    assert (np.abs(merged.positions - first.positions).max(axis=1) > 1e-6).any()
    assert not merged.point_view_direction_status.any()
    assert not merged.point_view_direction_coefficients.any()
    assert merged.colour_model["calibration"]["view_direction_term"] is None
    assert merged.patch_surface_status is None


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
    for key in COLUMNS[:5]:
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
    for key in COLUMNS[5:]:
        assert got[key].tobytes() == model[key].tobytes(), key


@pytest.mark.parametrize(
    "name",
    [
        "seoul_bull_sculpture_ground_truth_v01.sfmr",
        "seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr",
    ],
)
def test_ws_upgrade_rewrites_a_copy_of_a_checked_in_file_at_the_current_version(
    tmp_path, name
):
    """A version 16 and a version 18 checked-in file, copied with their
    workspace marker: `sfm ws upgrade` rewrites each at version 22 with the
    identity model, and a calibrated version 22 file is left as it is."""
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
    assert after["metadata"]["version"] == 22
    assert verify_sfmr(path) == (True, [])
    assert_same_model(after["colour_model"], before["colour_model"])
    assert after["colour_model"]["calibration"] is None
    np.testing.assert_array_equal(after["positions_xyzw"], before["positions_xyzw"])
    assert after["image_names"] == before["image_names"]
    assert read_sfmr_content_hash(current) == current_hash
