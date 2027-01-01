# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The `.sfmr` versions this build reads: versions 16 to 23. A file of an older
version some release wrote is refused by every reader with one message,
raised as `OSError`, naming sfmtool 0.4.1 as the last release that reads it,
and a version above the current one is refused as unsupported. See
`specs/formats/sfmr-file-format.md` § "Format versions"."""

import json
import shutil
import zipfile
from compression import zstd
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
from tests.conftest import SEOUL_BULL_GROUND_TRUTH, mixed_patch_surface

SEATTLE_BACKYARD_DIR = (
    Path(__file__).parents[1] / "test-data" / "images" / "seattle_backyard"
)


def _rewrite(src: Path, dst: Path, version: int, widen: bool) -> Path:
    """Copy `src` to `dst` with `metadata.json`'s version set to `version`,
    and with `widen` each `float16` entry stored as the `float32` entry a
    version 15 writer stored (a score's deficit `w` as the score `1 - w`).
    For a version below 19 the `colour_model/` section and its hash key are
    left out, and for one below 23 the patch parents, since no file of such a
    version holds them."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            name, data = info.filename, zin.read(info)
            if version < 19 and name.startswith("colour_model/"):
                continue
            if version < 23 and name.startswith("points3d/patch_parent_point_"):
                continue
            if version < 19 and name == "content_hash.json.zst":
                hashes = json.loads(zstd.decompress(data))
                hashes.pop("colour_model_xxh128", None)
                data = zstd.compress(json.dumps(hashes).encode())
            if name == "metadata.json.zst":
                metadata = json.loads(zstd.decompress(data))
                metadata["version"] = version
                data = zstd.compress(json.dumps(metadata).encode())
            elif widen and ".float16." in name:
                values = np.frombuffer(zstd.decompress(data), "<f2").astype("<f4")
                if "_zncc_deficit." in name:
                    values = (1 - values).astype("<f4")
                    name = name.replace("_zncc_deficit.", "_zncc.")
                name = name.replace(".float16.", ".float32.")
                data = zstd.compress(values.tobytes())
            zout.writestr(name, data, compress_type=zipfile.ZIP_STORED)
    return dst


def _assert_the_dict_writes(data: dict, out: Path) -> None:
    """`write_sfmr` takes `data`, the dict of an older file, as it is, and
    writes its points at the current version."""
    write_sfmr(out, data)
    assert verify_sfmr(out) == (True, [])
    again = read_sfmr(out)
    assert again["metadata"]["version"] == 23
    assert again.keys() == data.keys()
    assert again["positions_xyzw"].tobytes() == data["positions_xyzw"].tobytes()


_READERS = [
    read_sfmr,
    read_sfmr_metadata,
    read_sfmr_content_hash,
    SfmrReconstruction.load,
]


def test_a_version_15_file_is_refused_naming_the_last_release_that_reads_it(
    tmp_path,
):
    """Every reader refuses a version 15 file with one message, raised as
    `OSError`, `verify_sfmr` reports it as the one error, and `sfm inspect`
    prints it."""
    path = _rewrite(SEOUL_BULL_GROUND_TRUTH, tmp_path / "v15.sfmr", 15, widen=True)
    with zipfile.ZipFile(path) as z:
        assert any(".float32." in n and "sharpness" in n for n in z.namelist())
    message = (
        f"{path} is a version 15 .sfmr file, and this sfmtool reads .sfmr files "
        "of version 16 or later. sfmtool 0.4.1 is the last release that reads "
        "version 15: install it, run `sfm ws upgrade` on the workspace, then use "
        "the file with this release."
    )
    for read in _READERS:
        with pytest.raises(OSError) as raised:
            read(path)
        assert str(raised.value) == message, read
    assert verify_sfmr(path) == (False, [message])
    result = CliRunner().invoke(main, ["inspect", str(path)])
    assert result.exit_code != 0
    assert "sfmtool 0.4.1 is the last release that reads version 15" in result.output


def test_a_version_above_the_current_one_is_refused_as_unsupported(tmp_path):
    """A version this build does not know yet is refused as unsupported,
    naming no release."""
    path = _rewrite(SEOUL_BULL_GROUND_TRUTH, tmp_path / "v24.sfmr", 24, widen=False)
    for read in _READERS:
        with pytest.raises(OSError, match="unsupported .sfmr format version 24"):
            read(path)
    ok, errors = verify_sfmr(path)
    assert not ok
    assert errors == [
        "Invalid format: unsupported .sfmr format version 24 (this build reads "
        "versions 16 to 23)"
    ]


@pytest.mark.parametrize("version", [16, 17])
def test_a_version_16_or_17_file_is_read(tmp_path, version):
    """A version 16 or 17 file (no patch surface, no colour model) is accepted
    by every reader and rewritten at version 23 on save, without a patch
    surface and with the identity colour model."""
    shutil.copy(
        SEOUL_BULL_GROUND_TRUTH.parent / ".sfm-workspace.json",
        tmp_path / ".sfm-workspace.json",
    )
    path = _rewrite(
        SEOUL_BULL_GROUND_TRUTH, tmp_path / f"v{version}.sfmr", version, widen=False
    )
    assert read_sfmr_metadata(path)["version"] == version
    data = read_sfmr(path)
    assert data["metadata"]["version"] == version
    assert data["patch_height_codes_y_x"] is None
    assert data["patch_visibility_y_x_bits"] is None
    assert data["patch_surface_status"] is None
    _assert_the_dict_writes(data, tmp_path / "dict.sfmr")
    assert len(read_sfmr_content_hash(path)) == 32
    recon = SfmrReconstruction.load(path)
    assert recon.metadata()["version"] == version
    out = tmp_path / "saved.sfmr"
    recon.save(out)
    assert read_sfmr_metadata(out)["version"] == 23
    saved = read_sfmr(out)
    assert saved["patch_height_codes_y_x"] is None
    assert saved["colour_model"]["calibration"] is None
    assert not saved["colour_model"]["image_status"].any()
    assert not saved["colour_model"]["camera_response_status"].any()
    assert verify_sfmr(out) == (True, [])


def _with_camera(src: Path, dst: Path, model: str, parameters: dict) -> Path:
    """Copy the `.sfmr` file `src` to `dst` with its one camera a `model` one
    holding `parameters`."""
    with zipfile.ZipFile(src) as z:
        entries = {name: z.read(name) for name in z.namelist()}
    key = "cameras/metadata.json.zst"
    (camera,) = json.loads(zstd.decompress(entries[key]))
    camera["model"] = model
    camera["parameters"] = parameters
    entries[key] = zstd.compress(json.dumps([camera]).encode())
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        for name, data in entries.items():
            z.writestr(name, data)
    return dst


def test_an_older_equidistant_camera_reads_under_the_current_name(tmp_path):
    """`EQUIDISTANT_FISHEYE` in a file older than version 21, as sfmtool 0.4.1
    wrote it, loads as `SIMPLE_FISHEYE` with the stored parameters and is saved
    under that name; in a file of version 21 or later it is refused."""
    shutil.copy(
        SEOUL_BULL_GROUND_TRUTH.parent / ".sfm-workspace.json",
        tmp_path / ".sfm-workspace.json",
    )
    parameters = {
        "focal_length": 312.123456789,
        "principal_point_x": 135.25,
        "principal_point_y": 239.75,
    }

    def with_old_name(src: Path, dst: Path) -> Path:
        return _with_camera(src, dst, "EQUIDISTANT_FISHEYE", parameters)

    v16 = _rewrite(SEOUL_BULL_GROUND_TRUTH, tmp_path / "gt.sfmr", 16, widen=False)
    recon = SfmrReconstruction.load(with_old_name(v16, tmp_path / "v16.sfmr"))
    (camera,) = recon.cameras
    assert (camera.model, camera.parameters) == ("SIMPLE_FISHEYE", parameters)
    assert (camera.width, camera.height) == (270, 480)
    saved = tmp_path / "saved.sfmr"
    recon.save(saved)
    assert [c.to_dict() for c in read_sfmr(saved)["cameras"]] == [camera.to_dict()]
    assert verify_sfmr(saved) == (True, [])

    wrong = with_old_name(saved, tmp_path / "wrong.sfmr")
    for read in (read_sfmr, SfmrReconstruction.load):
        with pytest.raises(OSError, match="this version names the same model"):
            read(wrong)


def test_an_older_panorama_is_read_if_it_is_the_full_sphere(tmp_path):
    """The four values of an `EQUIRECTANGULAR` camera in a file older than
    version 21, as sfmtool 0.4.1 wrote them, are dropped when they describe the
    full sphere, and the file is refused, naming the camera, when they do not.
    In a file of version 21 or later they are refused."""
    shutil.copy(
        SEOUL_BULL_GROUND_TRUTH.parent / ".sfm-workspace.json",
        tmp_path / ".sfm-workspace.json",
    )
    full = {
        "focal_length_x": 270 / (2 * np.pi),
        "focal_length_y": 480 / np.pi,
        "principal_point_x": 135.0,
        "principal_point_y": 240.0,
    }

    def panorama(src: Path, name: str, parameters: dict) -> Path:
        return _with_camera(src, tmp_path / name, "EQUIRECTANGULAR", parameters)

    v16 = _rewrite(SEOUL_BULL_GROUND_TRUTH, tmp_path / "gt.sfmr", 16, widen=False)
    recon = SfmrReconstruction.load(panorama(v16, "v16.sfmr", full))
    (camera,) = recon.cameras
    assert (camera.model, camera.parameters) == ("EQUIRECTANGULAR", {})
    assert (camera.width, camera.height) == (270, 480)
    saved = tmp_path / "saved.sfmr"
    recon.save(saved)
    assert read_sfmr(saved)["cameras"][0].to_dict() == camera.to_dict()
    assert verify_sfmr(saved) == (True, [])

    # The right half of the sphere on the same image.
    partial = panorama(
        v16,
        "partial.sfmr",
        dict(full, focal_length_x=270 / np.pi, principal_point_x=0.0),
    )
    current = panorama(saved, "current.sfmr", full)
    for path, message in (
        (partial, "camera 0 .*partial panoramas are no longer supported"),
        (current, "camera 0 .*has no parameters in this format version"),
    ):
        for read in (read_sfmr, SfmrReconstruction.load):
            with pytest.raises(OSError, match=message):
                read(path)
        ok, errors = verify_sfmr(path)
        assert not ok and any("EQUIRECTANGULAR" in e for e in errors), errors


# `model.apply` as a version 19 file states it, before the response term.
_APPLY_V19 = (
    "L_common = L / 2^(exposure_offset + channel_offset + log2_vignetting), per "
    "channel, with the exposure_offset and channel_offset of the pixel's image and "
    "the log2_vignetting of that image's camera at the pixel"
)


# The keys of a calibration, `None` where not measured, that version 21 added
# beside `colour_test`.
_NOT_MEASURED_BEFORE_21 = (
    "held_out_view_spread_common_stops",
    "held_out_view_spread_chromatic_stops",
    "held_out_record_variance_ratio_common",
    "held_out_record_variance_ratio_chromatic",
    "view_direction_term",
)


def _as_version_19(src: Path, dst: Path) -> Path:
    """Copy `src`, a current file, to `dst` as the file a version 19 writer
    wrote for the same records: no `colour_model/camera_response_*` entries,
    the version 19 `model` text, no `camera_response_status_names` legend and
    no `held_out_leftover_levels_rgb` in the calibration. No hash is
    recomputed, which the readers do not check."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            name, data = info.filename, zin.read(info)
            if name.startswith(
                (
                    "colour_model/camera_response_",
                    "colour_model/point_view_direction_",
                    "points3d/patch_parent_point_indexes.",
                )
            ):
                continue
            if name == "metadata.json.zst":
                metadata = json.loads(zstd.decompress(data))
                metadata["version"] = 19
                data = zstd.compress(json.dumps(metadata).encode())
            elif name == "colour_model/metadata.json.zst":
                meta = json.loads(zstd.decompress(data))
                del meta["camera_response_status_names"]
                del meta["point_view_direction_status_names"]
                meta["model"]["apply"] = _APPLY_V19
                assert meta["model"]["stages"].pop()["name"] == "response"
                del meta["calibration"]["held_out_leftover_levels_rgb"]
                del meta["calibration"]["colour_test"]
                for key in _NOT_MEASURED_BEFORE_21:
                    del meta["calibration"][key]
                data = zstd.compress(json.dumps(meta).encode())
            zout.writestr(name, data, compress_type=zipfile.ZIP_STORED)
    return dst


def _as_version_20(src: Path, dst: Path) -> Path:
    """Copy `src`, a current file, to `dst` as the file a version 20 writer
    wrote for the same model: no `colour_test` and none of
    `_NOT_MEASURED_BEFORE_21` in the calibration, and no view-direction
    entries. No hash is recomputed, which the readers do not check."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            name, data = info.filename, zin.read(info)
            if name.startswith(
                (
                    "colour_model/point_view_direction_",
                    "points3d/patch_parent_point_indexes.",
                )
            ):
                continue
            if name == "metadata.json.zst":
                metadata = json.loads(zstd.decompress(data))
                metadata["version"] = 20
                data = zstd.compress(json.dumps(metadata).encode())
            elif name == "colour_model/metadata.json.zst":
                meta = json.loads(zstd.decompress(data))
                del meta["point_view_direction_status_names"]
                del meta["calibration"]["colour_test"]
                for key in _NOT_MEASURED_BEFORE_21:
                    del meta["calibration"][key]
                data = zstd.compress(json.dumps(meta).encode())
            zout.writestr(name, data, compress_type=zipfile.ZIP_STORED)
    return dst


def test_a_version_20_file_reads_with_no_colour_test(tmp_path):
    """A version 20 file with a fitted model reads, through the dict and a
    reconstruction, with every value as stored and no colour test, and is
    saved at version 23 with `colour_test` `None`."""
    from tests.test_colour_model_sfmr import calibrated_model

    shutil.copy(
        SEOUL_BULL_GROUND_TRUTH.parent / ".sfm-workspace.json",
        tmp_path / ".sfm-workspace.json",
    )
    data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    model = calibrated_model(len(data["image_names"]), len(data["cameras"]))
    data["colour_model"] = model
    current = tmp_path / "current.sfmr"
    write_sfmr(current, data)
    path = _as_version_20(current, tmp_path / "v20.sfmr")

    got = read_sfmr(path)
    assert got["metadata"]["version"] == 20
    _assert_the_dict_writes(got, tmp_path / "dict.sfmr")
    stored = got["colour_model"]
    assert stored["calibration"]["colour_test"] is None
    for key in _NOT_MEASURED_BEFORE_21:
        assert stored["calibration"][key] is None
    assert not got["point_view_direction_status"].any()
    assert (
        stored["calibration"]["held_out_leftover_levels_rgb"]
        == model["calibration"]["held_out_leftover_levels_rgb"]
    )
    assert (
        stored["camera_response_q2"].tobytes() == model["camera_response_q2"].tobytes()
    )

    recon = SfmrReconstruction.load(path)
    assert recon.colour_model["calibration"]["colour_test"] is None
    out = tmp_path / "saved.sfmr"
    recon.save(out)
    assert read_sfmr_metadata(out)["version"] == 23
    assert verify_sfmr(out) == (True, [])
    assert read_sfmr(out)["colour_model"]["calibration"]["colour_test"] is None


def test_a_version_19_file_reads_with_the_identity_response(tmp_path):
    """A version 19 file with a fitted model reads, through the dict and a
    reconstruction, with every record as stored, every camera with the
    identity response and the leftover in stored levels `None`, and is
    saved at version 23."""
    from tests.test_colour_model_sfmr import calibrated_model

    shutil.copy(
        SEOUL_BULL_GROUND_TRUTH.parent / ".sfm-workspace.json",
        tmp_path / ".sfm-workspace.json",
    )
    data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    model = calibrated_model(len(data["image_names"]), len(data["cameras"]))
    data["colour_model"] = model
    current = tmp_path / "current.sfmr"
    write_sfmr(current, data)
    path = _as_version_19(current, tmp_path / "v19.sfmr")

    got = read_sfmr(path)
    assert got["metadata"]["version"] == 19
    _assert_the_dict_writes(got, tmp_path / "dict.sfmr")
    stored = got["colour_model"]
    for key in ("image_exposure_offsets", "camera_vignetting_rgb_r2_r4_r6"):
        assert stored[key].tobytes() == model[key].tobytes(), key
    for key in ("camera_response_q2", "camera_response_covered_levels"):
        assert stored[key].tolist() == [0.0], key
    assert stored["camera_response_status"].tolist() == [0]
    assert stored["calibration"]["held_out_leftover_levels_rgb"] is None
    assert (
        stored["calibration"]["held_out_leftover_stops_rgb"]
        == model["calibration"]["held_out_leftover_stops_rgb"]
    )

    recon = SfmrReconstruction.load(path)
    assert recon.colour_model["camera_response_status"].tolist() == [0]
    out = tmp_path / "saved.sfmr"
    recon.save(out)
    assert read_sfmr_metadata(out)["version"] == 23
    assert verify_sfmr(out) == (True, [])
    saved = read_sfmr(out)["colour_model"]
    assert saved["calibration"]["held_out_leftover_levels_rgb"] is None
    assert saved["camera_response_q2"].tolist() == [0.0]


@pytest.mark.parametrize("version", [18, 21])
def test_the_dict_of_a_version_18_or_21_file_writes(tmp_path, version):
    """A file with neither a colour model fitted nor a distance is the same at
    versions 18 and 21 as now, but for the sections `_rewrite` leaves out."""
    current = tmp_path / "current.sfmr"
    write_sfmr(current, read_sfmr(SEOUL_BULL_GROUND_TRUTH))
    path = _rewrite(current, tmp_path / f"v{version}.sfmr", version, widen=False)
    data = read_sfmr(path)
    assert data["metadata"]["version"] == version
    _assert_the_dict_writes(data, tmp_path / "dict.sfmr")


@pytest.mark.parametrize("version", [16, 17])
def test_a_version_16_or_17_file_with_patch_surface_keys_is_refused(tmp_path, version):
    """A current file relabelled 16 or 17 carries the patch surface keys
    (`false` and `null` here), which no writer of those versions wrote, and is
    refused for them."""
    current = tmp_path / "current.sfmr"
    write_sfmr(current, read_sfmr(SEOUL_BULL_GROUND_TRUTH))
    path = _rewrite(current, tmp_path / f"v{version}.sfmr", version, widen=False)
    message = f"version {version} .sfmr file must not carry points3d/metadata.json's"
    with pytest.raises(OSError, match=message):
        read_sfmr(path)
    ok, errors = verify_sfmr(path)
    assert not ok
    assert any(message in e for e in errors), errors


def test_a_file_with_a_patch_surface_loads_saves_and_survives_the_commands(tmp_path):
    """A reconstruction loads a file with a patch surface and a save writes
    the same content; `sfm xform --scale`, a similarity of positive scale,
    keeps every row; `sfm ws upgrade` leaves the current file as it is."""
    shutil.copy(
        SEOUL_BULL_GROUND_TRUTH.parent / ".sfm-workspace.json",
        tmp_path / ".sfm-workspace.json",
    )
    data = read_sfmr(SEOUL_BULL_GROUND_TRUTH)
    heights, bits, status = mixed_patch_surface(data, 4)
    data["patch_height_codes_y_x"], data["patch_visibility_y_x_bits"] = heights, bits
    data["patch_surface_status"] = status
    path = tmp_path / "surface.sfmr"
    write_sfmr(path, data)
    assert verify_sfmr(path) == (True, [])
    content = read_sfmr_content_hash(path)

    recon = SfmrReconstruction.load(path)
    np.testing.assert_array_equal(recon.patch_height_codes_y_x, heights)
    np.testing.assert_array_equal(recon.patch_visibility_y_x_bits, bits)
    np.testing.assert_array_equal(recon.patch_surface_status, status)
    resaved = tmp_path / "resaved.sfmr"
    recon.save(resaved)
    assert read_sfmr_content_hash(resaved) == content

    scaled = tmp_path / "scaled.sfmr"
    result = CliRunner().invoke(
        main, ["xform", str(path), str(scaled), "--scale", "2.5"]
    )
    assert result.exit_code == 0, result.output
    out = read_sfmr(scaled)
    np.testing.assert_array_equal(out["patch_height_codes_y_x"], heights)
    np.testing.assert_array_equal(out["patch_visibility_y_x_bits"], bits)
    np.testing.assert_array_equal(out["patch_surface_status"], status)
    finite = data["positions_xyzw"][:, 3] != 0.0
    np.testing.assert_allclose(
        out["positions_xyzw"][finite, :3], 2.5 * data["positions_xyzw"][finite, :3]
    )

    result = CliRunner().invoke(main, ["ws", "upgrade", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert read_sfmr_content_hash(path) == content
    np.testing.assert_array_equal(read_sfmr(path)["patch_height_codes_y_x"], heights)


def test_the_checked_in_file_is_read(tmp_path):
    """The same file at its own version reads, so the refusals above are the
    version's alone."""
    path = shutil.copy(SEOUL_BULL_GROUND_TRUTH, tmp_path / "v16.sfmr")
    assert read_sfmr_metadata(path)["version"] == 16
    assert verify_sfmr(path) == (True, [])


def _entry_names(path: Path, directory: str) -> list[str]:
    with zipfile.ZipFile(path) as z:
        return sorted(n for n in z.namelist() if n.startswith(directory))


def test_distances_stored_under_measurements_are_saved_under_annotations(tmp_path):
    """The version 17 seattle_backyard ground truth stores its three distances
    under `measurements/distance/`. It reads and verifies as it stands with
    them as the `"distance"` kind of the annotations, and `sfm ws upgrade`
    writes the same distances under `annotations/distance/`."""
    source = SEATTLE_BACKYARD_DIR / "seattle_backyard_ground_truth_v01.sfmr"
    shutil.copy(SEATTLE_BACKYARD_DIR / ".sfm-workspace.json", tmp_path)
    path = Path(shutil.copy(source, tmp_path / source.name))
    old_names = _entry_names(path, "measurements/")
    assert read_sfmr_metadata(path)["version"] == 17
    assert len(old_names) == 6 and not _entry_names(path, "annotations/")
    assert verify_sfmr(path) == (True, [])
    recon = SfmrReconstruction.load(path)
    assert recon.annotation_distance_count == 3
    before = recon.annotations
    assert set(before) == {"distance"} and len(before["distance"]["labels"]) == 3
    old_content = read_sfmr_content_hash(path)

    result = CliRunner().invoke(main, ["ws", "upgrade", str(tmp_path)], input="y\n")
    assert result.exit_code == 0, result.output
    metadata = read_sfmr_metadata(path)
    assert metadata["version"] == 23
    assert metadata["annotation_distance_count"] == 3
    assert "distance_measurement_count" not in metadata
    assert _entry_names(path, "measurements/") == []
    assert _entry_names(path, "annotations/") == [
        name.replace("measurements/", "annotations/") for name in old_names
    ]
    assert verify_sfmr(path) == (True, [])
    assert read_sfmr_content_hash(path) != old_content
    after = SfmrReconstruction.load(path).annotations
    assert set(after) == {"distance"}
    for key, column in before["distance"].items():
        np.testing.assert_array_equal(after["distance"][key], column, err_msg=key)
