# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The EQUIRECTANGULAR camera model through the Python surface.

`EQUIRECTANGULAR` is COLMAP's model of that name (ID 17): the full 360 by 180
degree panorama of its image size. It has no parameters here, and COLMAP's two,
`w` and `h`, are the image size. These tests cover the binding, `.sfmr` storage,
the crossing to and from COLMAP, and what refuses a panorama because it needs
an image a lens took.
"""

import json
import shutil

import numpy as np
import pycolmap
import pytest
from click.testing import CliRunner

from sfmtool.camera.cameras import (
    colmap_camera_from_intrinsics,
    get_intrinsic_matrix,
    pycolmap_camera_to_intrinsics,
)
from sfmtool.camera.config import CameraConfigError, load_camera_config
from sfmtool.camera.setup import (
    IntrinsicsRefitError,
    build_intrinsics_from_camera_config,
    refit_intrinsics_to_model,
)
from sfmtool.cli import main
from sfmtool.geometry import CameraIntrinsics
from sfmtool.reconstruction import SfmrReconstruction

W, H = 2000, 1000

FOUR_VALUES = {
    "focal_length_x": W / (2 * np.pi),
    "focal_length_y": H / np.pi,
    "principal_point_x": W / 2,
    "principal_point_y": H / 2,
}


def panorama(width: int = W, height: int = H) -> CameraIntrinsics:
    return CameraIntrinsics("EQUIRECTANGULAR", width, height, {})


def test_the_image_size_is_the_whole_camera():
    """The scales and the centre come from the size, to the last bit as the
    four values the model once held were computed."""
    camera = panorama()
    assert camera.parameters == {}
    assert camera.focal_lengths == (
        FOUR_VALUES["focal_length_x"],
        FOUR_VALUES["focal_length_y"],
    )
    assert camera.principal_point == (W / 2, H / 2)
    assert CameraIntrinsics.from_dict(camera.to_dict()).to_dict() == camera.to_dict()


@pytest.mark.parametrize("parameters", [FOUR_VALUES, {"w": W, "h": H}])
def test_parameters_are_refused_saying_what_to_pass(parameters):
    """The four values of the older model, and COLMAP's own two, are refused
    with a message that says to pass none."""
    with pytest.raises(ValueError, match="takes no parameters.*empty parameter map"):
        CameraIntrinsics("EQUIRECTANGULAR", W, H, parameters)


def test_an_empty_image_is_refused():
    with pytest.raises(ValueError, match="positive image width and height, not 0x"):
        panorama(0, H)


def sphere_rays() -> np.ndarray:
    """Unit rays over the whole sphere: a grid of longitudes and latitudes with
    both poles, and the seam, straight behind, from both sides."""
    lon = np.radians(np.linspace(-180.0, 180.0, 73))
    lat = np.radians(np.linspace(-90.0, 90.0, 37))
    lon, lat = (a.ravel() for a in np.meshgrid(lon, lat))
    grid = np.stack(
        [np.cos(lat) * np.sin(lon), np.sin(lat), -np.cos(lat) * np.cos(lon)], axis=1
    )
    seam = [[1e-9, 0, 1], [-1e-9, 0, 1], [1e-9, 0.7, 1], [-1e-9, -0.7, 1]]
    return np.ascontiguousarray(np.concatenate([grid, np.array(seam)]))


def test_pycolmap_projects_an_exported_panorama_as_sfmtool_does():
    """At every direction, the poles and the seam among them, and back."""
    camera = panorama()
    rays = sphere_rays()
    ours = np.asarray(camera.ray_to_pixel_batch(rays))
    colmap = colmap_camera_from_intrinsics(camera)
    # COLMAP's camera looks down +Z with +Y down.
    theirs = np.asarray(colmap.img_from_cam(rays * [1, -1, -1]))
    assert np.isfinite(ours).all()
    np.testing.assert_allclose(ours, theirs, atol=1e-9)
    # At a pole every column is right, so the rays are compared, not pixels.
    back = np.array([colmap.cam_ray_from_img(p) for p in ours]) * [1, -1, -1]
    unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    np.testing.assert_allclose(back, unit, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(camera.pixel_to_ray_batch(ours)), unit, atol=1e-12
    )


def test_a_colmap_panorama_crosses_as_its_image_size():
    camera = panorama(4096, 1999)
    colmap = colmap_camera_from_intrinsics(camera)
    assert colmap.model.name == "EQUIRECTANGULAR"
    assert colmap.params.tolist() == [4096.0, 1999.0]
    assert pycolmap_camera_to_intrinsics(colmap).to_dict() == camera.to_dict()
    scaled = colmap_camera_from_intrinsics(camera, width=800, height=400)
    assert scaled.params.tolist() == [800.0, 400.0]


def test_a_colmap_panorama_of_another_size_than_its_image_is_refused():
    """COLMAP lets `w` and `h` differ from the image size, which sfmtool's
    camera cannot say. Rounding left by COLMAP's own rescaling is accepted."""
    colmap = pycolmap.Camera(
        model="EQUIRECTANGULAR", width=W, height=H, params=[W, H - 1.0]
    )
    with pytest.raises(ValueError, match="w = 2000, h = 999 on a 2000x1000 image"):
        pycolmap_camera_to_intrinsics(colmap)
    colmap.params = [W * (1 + 1e-12), H * (1 - 1e-12)]
    assert pycolmap_camera_to_intrinsics(colmap).to_dict() == panorama().to_dict()


def test_a_database_round_trip_is_exact(tmp_path):
    """Through a COLMAP database written and read by pycolmap."""
    camera = panorama(4097, 2047)
    database = pycolmap.Database.open(str(tmp_path / "d.db"))
    try:
        camera_id = database.write_camera(colmap_camera_from_intrinsics(camera))
        stored = database.read_camera(camera_id)
    finally:
        database.close()
    assert pycolmap_camera_to_intrinsics(stored).to_dict() == camera.to_dict()


# ── What needs an image a lens took ─────────────────────────────────────────


def test_no_intrinsic_matrix_is_given_for_its_pixels():
    for camera in (panorama(), colmap_camera_from_intrinsics(panorama())):
        with pytest.raises(ValueError, match="full 360° × 180° panorama"):
            get_intrinsic_matrix(camera)


@pytest.mark.parametrize("target", ["PINHOLE", "SFMTOOL_FISHEYE"])
def test_a_panorama_is_not_refitted_to_a_lens(target):
    with pytest.raises(ValueError, match="cannot be refitted to another model"):
        panorama().refit(target)
    with pytest.raises(IntrinsicsRefitError, match="the camera of x"):
        refit_intrinsics_to_model(panorama(), target, "the camera of x")


def test_a_panorama_asked_for_as_one_is_itself(capsys):
    camera = panorama()
    same = refit_intrinsics_to_model(camera, "equirectangular", "the camera of x")
    assert same.to_dict() == camera.to_dict()
    assert capsys.readouterr().out == ""


def test_images_cannot_adjust_a_panorama():
    camera = panorama()
    assert camera.with_adjustment().to_dict() == camera.to_dict()
    with pytest.raises(ValueError, match="no focal length or principal point"):
        camera.with_adjustment(focal=0.01)
    with pytest.raises(ValueError, match="no focal length or principal point"):
        camera.with_adjustment(principal_point=(0.01, 0.0))


# ── camera_config.json and .camrig ──────────────────────────────────────────


def _config(path, **block):
    path.write_text(
        json.dumps(
            {"version": 1, "camera_intrinsics": {"model": "EQUIRECTANGULAR"} | block}
        )
    )
    return load_camera_config(path)


def test_camera_config_describes_a_panorama(tmp_path, isolated_seoul_bull_image):
    """By its model alone, or with a size of the images' aspect ratio, which
    marks it a calibration; the older model's four values are refused."""
    path = tmp_path / "camera_config.json"
    want = panorama(270, 480).to_dict()

    def built(**block):
        camera, prior = build_intrinsics_from_camera_config(
            _config(path, **block), isolated_seoul_bull_image, None
        )
        return camera.to_dict(), prior

    assert built() == (want, False)
    assert built(parameters={}) == (want, False)
    assert built(width=270, height=480) == (want, True)
    assert built(width=540, height=960, parameters={}) == (want, True)
    with pytest.raises(CameraConfigError, match="aspect mismatch"):
        built(width=2000, height=1000)
    with pytest.raises(CameraConfigError, match="takes no parameters.*remove them"):
        built(width=2000, height=1000, parameters=FOUR_VALUES)


def test_camrig_create_makes_a_panorama_from_the_image_size(
    tmp_path, isolated_seoul_bull_image
):
    from sfmtool.fileio import read_camrig

    images = tmp_path / "images"
    images.mkdir()
    shutil.copy(isolated_seoul_bull_image, images / "a_01.jpg")
    out = tmp_path / "pano.camrig"
    command = ["camrig", "create", "images/*.jpg", str(out)]
    command += ["--camera-model", "EQUIRECTANGULAR"]
    result = CliRunner().invoke(main, command)
    assert result.exit_code == 0, result.output
    assert "EQUIRECTANGULAR 270x480" in result.output
    assert "focal" not in result.output
    assert read_camrig(out)["cameras"] == [panorama(270, 480).to_dict()]
    out.unlink()
    for flags, message in (
        (["--params", "270,480"], "takes no --params"),
        (["--focal-length", "43"], "--focal-length is not a parameter"),
        (["--principal-point-x", "135"], "--principal-point-x is not a parameter"),
    ):
        result = CliRunner().invoke(main, command + flags)
        assert result.exit_code != 0 and message in result.output, result.output
        assert not out.exists()


# ── A reconstruction through a panorama ─────────────────────────────────────


@pytest.fixture
def panorama_sfmr(seoul_bull_workspace):
    """A reconstruction with its camera replaced by a panorama of the same
    size, so its keypoints are not where the points project."""
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    size = recon.cameras[0]
    camera = panorama(size.width, size.height)
    path = seoul_bull_workspace.with_name("panorama.sfmr")
    recon.clone_with_changes(cameras=[camera]).save(path)
    return path


def test_sfmr_and_colmap_binary_round_trips(panorama_sfmr, tmp_path):
    from sfmtool.colmap.io import save_colmap_binary
    from sfmtool.fileio import read_colmap_binary

    recon = SfmrReconstruction.load(panorama_sfmr)
    (camera,) = recon.cameras
    assert camera.to_dict() == panorama(camera.width, camera.height).to_dict()
    save_colmap_binary(recon, tmp_path / "model")
    (read,) = read_colmap_binary(tmp_path / "model")["cameras"]
    assert read.to_dict() == camera.to_dict()
    (theirs,) = pycolmap.Reconstruction(str(tmp_path / "model")).cameras.values()
    assert theirs.params.tolist() == [camera.width, camera.height]


def test_a_colmap_database_leaves_out_its_two_view_geometries(
    panorama_sfmr, tmp_path, capsys
):
    from sfmtool.colmap.db_export import create_colmap_db_from_reconstruction

    recon = SfmrReconstruction.load(panorama_sfmr)
    out = tmp_path / "d.db"
    create_colmap_db_from_reconstruction(recon, out, populate_two_view_geometries=True)
    assert "which have no fundamental matrix" in capsys.readouterr().out
    database = pycolmap.Database.open(str(out))
    try:
        assert database.num_images() == recon.image_count
        assert database.num_verified_image_pairs() == 0
        (camera,) = database.read_all_cameras()
    finally:
        database.close()
    assert camera.params.tolist() == [270.0, 480.0]


def test_commands_that_need_lens_images_refuse_a_panorama(panorama_sfmr, tmp_path):
    first, second = "seoul_bull_sculpture_01.jpg", "seoul_bull_sculpture_02.jpg"
    epipolar = ["epipolar", str(panorama_sfmr), first, second]
    out = tmp_path / "out.png"
    for command in (
        ["to-nerfstudio", str(panorama_sfmr), str(out)],
        [*epipolar, "--undistort", "-d", str(out)],
        [*epipolar, "--rectify", "-d", str(out)],
    ):
        result = CliRunner().invoke(main, command)
        assert result.exit_code != 0
        assert "full 360° × 180° panorama" in result.output, result.output
        assert not out.exists()
