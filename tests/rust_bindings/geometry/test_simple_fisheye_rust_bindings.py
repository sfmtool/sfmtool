# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The SIMPLE_FISHEYE and FISHEYE camera models through the Python surface.

`SIMPLE_FISHEYE` is the distortion-free equidistant map ``theta = r / f`` with
SIMPLE_PINHOLE's parameter list, which COLMAP has under the same name from 4.0.
`FISHEYE` is the same map with a focal length for each axis, `PINHOLE`'s
parameter list. These tests cover the three boundaries it crosses in Python: the generic
`CameraIntrinsics.from_dict` path, `.sfmr` storage, and the pycolmap interop
shim.
"""

import math

import numpy as np
import pytest

from sfmtool.camera.cameras import CAMERA_MODEL_NAMES
from sfmtool.geometry import CameraIntrinsics
from sfmtool.reconstruction import SfmrReconstruction

F = 130.0
W = H = 480

EQUIDISTANT = {
    "model": "SIMPLE_FISHEYE",
    "width": W,
    "height": H,
    "parameters": {
        "focal_length": F,
        "principal_point_x": W / 2.0,
        "principal_point_y": H / 2.0,
    },
}

# The same map with a focal length for each axis.
TWO_FOCAL = {
    "model": "FISHEYE",
    "width": W,
    "height": H,
    "parameters": {
        "focal_length_x": F,
        "focal_length_y": 0.8 * F,
        "principal_point_x": W / 2.0,
        "principal_point_y": H / 2.0 - 3.0,
    },
}

# The same map as a SIMPLE_RADIAL_FISHEYE.
K1_ZERO = {
    "model": "SIMPLE_RADIAL_FISHEYE",
    "width": W,
    "height": H,
    "parameters": dict(EQUIDISTANT["parameters"], radial_distortion_k1=0.0),
}


def _ray_at(theta_deg, phi_deg):
    """Canonical-frame unit ray at incidence `theta` off -Z, azimuth `phi`."""
    theta = math.radians(theta_deg)
    phi = math.radians(phi_deg)
    return [
        math.sin(theta) * math.cos(phi),
        math.sin(theta) * math.sin(phi),
        -math.cos(theta),
    ]


def test_from_dict_accepts_the_model():
    cam = CameraIntrinsics.from_dict(EQUIDISTANT)
    assert cam.model == "SIMPLE_FISHEYE"
    assert cam.width == W and cam.height == H
    assert cam.focal_lengths == (F, F)
    assert cam.principal_point == (W / 2.0, H / 2.0)
    # No distortion coefficients at all — the map is the pure theta = r/f.
    assert not cam.has_distortion
    assert set(cam.parameters) == {
        "focal_length",
        "principal_point_x",
        "principal_point_y",
    }
    # Dict round trip through the generic path.
    assert CameraIntrinsics.from_dict(cam.to_dict()).to_dict() == cam.to_dict()


def test_from_dict_rejects_a_missing_parameter():
    bad = dict(EQUIDISTANT, parameters={"principal_point_x": 0.0})
    with pytest.raises(ValueError, match="focal_length"):
        CameraIntrinsics.from_dict(bad)


def test_from_dict_rejects_a_parameter_the_model_does_not_define():
    # SIMPLE_RADIAL_FISHEYE's `k1` is refused rather than dropped.
    bad = dict(EQUIDISTANT, parameters=K1_ZERO["parameters"])
    with pytest.raises(
        ValueError,
        match="^unknown parameter 'radial_distortion_k1' for camera model "
        "'SIMPLE_FISHEYE'$",
    ):
        CameraIntrinsics.from_dict(bad)


def test_projection_is_exactly_theta_over_f_past_ninety_degrees():
    cam = CameraIntrinsics.from_dict(EQUIDISTANT)
    cx, cy = cam.principal_point
    rays = np.array(
        [
            _ray_at(d, p)
            for d in (0.0, 30.0, 89.0, 90.0, 91.0, 105.0, 130.0)
            for p in (0.0, 137.0)
        ],
        dtype=np.float64,
    )
    pixels = np.asarray(cam.ray_to_pixel_batch(np.ascontiguousarray(rays)))
    assert np.isfinite(pixels).all(), "a ray past 90 deg fell out of the domain"
    radii = np.hypot(pixels[:, 0] - cx, pixels[:, 1] - cy)
    thetas = np.arccos(np.clip(-rays[:, 2], -1.0, 1.0))
    np.testing.assert_allclose(radii, F * thetas, atol=1e-9)
    # And exactly back to the same rays.
    back = np.asarray(cam.pixel_to_ray_batch(np.ascontiguousarray(pixels)))
    np.testing.assert_allclose(back, rays, atol=1e-12)


def test_matches_the_simple_radial_fisheye_k1_zero_convention():
    """The two representations parameterize the identical map.

    They agree bit-for-bit outside the polynomial family's 90-100 deg blend
    band, where SIMPLE_RADIAL_FISHEYE lerps two identical rays and
    renormalizes; 1e-12 covers that round-off.
    """
    native = CameraIntrinsics.from_dict(EQUIDISTANT)
    legacy = CameraIntrinsics.from_dict(K1_ZERO)
    rays = np.array(
        [
            _ray_at(d, p)
            for d in (0.0, 45.0, 89.0, 95.0, 105.0, 130.0)
            for p in (0.0, 71.0, 200.0)
        ],
        dtype=np.float64,
    )
    px_n = np.asarray(native.ray_to_pixel_batch(np.ascontiguousarray(rays)))
    px_l = np.asarray(legacy.ray_to_pixel_batch(np.ascontiguousarray(rays)))
    np.testing.assert_allclose(px_n, px_l, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(native.pixel_to_ray_batch(np.ascontiguousarray(px_n))),
        np.asarray(legacy.pixel_to_ray_batch(np.ascontiguousarray(px_l))),
        atol=1e-12,
    )


def test_fisheye_scales_each_axis_by_its_focal_length_past_ninety_degrees():
    cam = CameraIntrinsics.from_dict(TWO_FOCAL)
    assert cam.focal_lengths == (F, 0.8 * F)
    assert not cam.has_distortion
    theta, phi = np.meshgrid(np.radians([0.0, 30, 89, 91, 130, 175]), np.arange(12.0))
    theta, phi = theta.ravel(), phi.ravel()
    rays = np.stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), -np.cos(theta)], 1
    )
    pixels = np.asarray(cam.ray_to_pixel_batch(np.ascontiguousarray(rays)))
    cx, cy = cam.principal_point
    # The canonical +Y is up, the image's y down.
    expected = np.stack(
        [cx + F * theta * np.cos(phi), cy - 0.8 * F * theta * np.sin(phi)], 1
    )
    np.testing.assert_allclose(pixels, expected, atol=1e-9)
    back = np.asarray(cam.pixel_to_ray_batch(np.ascontiguousarray(pixels)))
    np.testing.assert_allclose(back, rays, atol=1e-12)


@pytest.mark.parametrize("spec", [EQUIDISTANT, TWO_FOCAL], ids=lambda s: s["model"])
def test_sfmr_storage_round_trip(spec, seoul_bull_sfmr_only, tmp_path):
    """`.sfmr` stores the model name and parameters as they are."""
    recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
    cam = CameraIntrinsics.from_dict(
        dict(
            spec,
            width=recon.cameras[0].width,
            height=recon.cameras[0].height,
        )
    )
    out = tmp_path / "equidistant.sfmr"
    recon.clone_with_changes(cameras=[cam] * len(recon.cameras)).save(out)

    loaded = SfmrReconstruction.load(out)
    assert [c.model for c in loaded.cameras] == [spec["model"]] * len(recon.cameras)
    assert loaded.cameras[0].to_dict()["parameters"] == cam.to_dict()["parameters"]


# ── pycolmap interop ────────────────────────────────────────────────────────


def test_the_old_model_name_is_refused():
    """`EQUIDISTANT_FISHEYE`, the model's name in files sfmtool 0.4.1 wrote, is
    converted by the file readers only."""
    with pytest.raises(ValueError, match="EQUIDISTANT_FISHEYE"):
        CameraIntrinsics.from_dict(dict(EQUIDISTANT, model="EQUIDISTANT_FISHEYE"))


@pytest.mark.parametrize(
    "spec", [EQUIDISTANT, TWO_FOCAL, K1_ZERO], ids=lambda s: s["model"]
)
def test_pycolmap_round_trip_keeps_the_model_and_its_parameters(spec):
    """The models cross as themselves, `SIMPLE_RADIAL_FISHEYE` with
    ``k1 = 0`` too."""
    from sfmtool.camera.cameras import (
        colmap_camera_from_intrinsics,
        pycolmap_camera_to_intrinsics,
    )

    original = CameraIntrinsics.from_dict(spec)
    exported = colmap_camera_from_intrinsics(original)
    assert exported.model.name == spec["model"]
    assert (exported.width, exported.height) == (W, H)
    assert list(exported.params) == list(spec["parameters"].values())
    assert pycolmap_camera_to_intrinsics(exported).to_dict() == original.to_dict()


@pytest.mark.parametrize("spec", [EQUIDISTANT, TWO_FOCAL], ids=lambda s: s["model"])
def test_pycolmap_projects_an_exported_camera_as_sfmtool_does(spec):
    """COLMAP's SIMPLE_FISHEYE and FISHEYE are sfmtool's: the exported camera
    images points in front of it at the same pixels."""
    from sfmtool.camera.cameras import colmap_camera_from_intrinsics

    camera = CameraIntrinsics.from_dict(spec)
    rays = np.array(
        [_ray_at(d, p) for d in (0.0, 20.0, 60.0, 89.0) for p in (0.0, 137.0, 250.0)]
    )
    ours = np.asarray(camera.ray_to_pixel_batch(np.ascontiguousarray(rays)))
    # COLMAP's camera looks down +Z with +Y down.
    theirs = colmap_camera_from_intrinsics(camera).img_from_cam(rays * [1, -1, -1])
    np.testing.assert_allclose(ours, theirs, atol=1e-9)


@pytest.mark.parametrize("model", CAMERA_MODEL_NAMES)
def test_every_camera_model_choice_builds_a_starting_camera(
    model, isolated_seoul_bull_image
):
    """Each name `--camera-model` accepts, `SIMPLE_FISHEYE` among them, gives a
    camera of that model at the image's size with a centred principal point,
    from which the intrinsic matrix is read; a fisheye model starts at a focal
    length of the short side over pi, and the panorama has only its size."""
    from sfmtool.camera.cameras import get_intrinsic_matrix
    from sfmtool.camera.setup import _infer_camera

    camera = _infer_camera(isolated_seoul_bull_image, model)
    assert camera.model.name == model
    assert camera.verify_params()
    if model == "EQUIRECTANGULAR":
        assert camera.params.tolist() == [270.0, 480.0]
        return
    matrix = get_intrinsic_matrix(camera)
    assert (matrix[0, 2], matrix[1, 2]) == (135.0, 240.0)
    if "FISHEYE" in model:
        assert matrix[0, 0] == matrix[1, 1] == pytest.approx(270 / np.pi, rel=1e-5)


class TestPixelRadiusToWorldBatch:
    """`pixel_radius_to_world_batch` — the position-anchored sizing rule.

    One rule for every model (`radius_px / sigma_min`), with two exact closed
    forms: `radius_px * |z| / f` for a pinhole and `radius_px * ||p_cam|| / f`
    for the equidistant map. The pair is the whole point — the two readings
    differ by `cos(theta)`, so a sizing rule that used the range for a pinhole
    would oversize every off-axis patch by `sec(theta)`.
    """

    PINHOLE = {
        "model": "SIMPLE_PINHOLE",
        "width": W,
        "height": H,
        "parameters": {
            "focal_length": F,
            "principal_point_x": W / 2.0,
            "principal_point_y": H / 2.0,
        },
    }

    @staticmethod
    def _points(theta_deg, rng=4.0):
        th = np.radians(np.atleast_1d(np.asarray(theta_deg, dtype=np.float64)))
        # Canonical frame: -Z is forward.
        return np.ascontiguousarray(
            np.stack([rng * np.sin(th), np.zeros_like(th), -rng * np.cos(th)], axis=1)
        )

    def test_equidistant_sizes_by_the_ray_range(self):
        cam = CameraIntrinsics.from_dict(EQUIDISTANT)
        rng, radius = 4.0, 6.0
        pts = self._points([0.0, 45.0, 100.0, 130.0], rng)
        got = np.asarray(
            cam.pixel_radius_to_world_batch(pts, np.array([radius], np.float64))
        )
        assert got == pytest.approx(radius * rng / F, rel=1e-12)

    def test_pinhole_sizes_by_the_optical_axis_depth(self):
        cam = CameraIntrinsics.from_dict(self.PINHOLE)
        rng, radius = 4.0, 6.0
        thetas = np.array([0.0, 30.0, 55.0])
        pts = self._points(thetas, rng)
        got = np.asarray(
            cam.pixel_radius_to_world_batch(pts, np.array([radius], np.float64))
        )
        want = radius * rng * np.cos(np.radians(thetas)) / F
        assert got == pytest.approx(want, rel=1e-12)
        # The equidistant (range) reading would be sec(theta) larger off axis.
        assert got[-1] < 0.6 * radius * rng / F

    def test_per_point_radii_and_scalar_broadcast_agree(self):
        cam = CameraIntrinsics.from_dict(EQUIDISTANT)
        pts = self._points([10.0, 60.0, 110.0])
        scalar = np.asarray(
            cam.pixel_radius_to_world_batch(pts, np.array([3.0], np.float64))
        )
        vector = np.asarray(
            cam.pixel_radius_to_world_batch(pts, np.full(3, 3.0, np.float64))
        )
        assert scalar == pytest.approx(vector, rel=0, abs=0)
        # Linear in the pixel budget.
        doubled = np.asarray(
            cam.pixel_radius_to_world_batch(pts, np.full(3, 6.0, np.float64))
        )
        assert doubled == pytest.approx(2.0 * scalar, rel=1e-12)

    def test_shape_and_length_errors(self):
        cam = CameraIntrinsics.from_dict(EQUIDISTANT)
        with pytest.raises(ValueError, match=r"shape \(N, 3\)"):
            cam.pixel_radius_to_world_batch(
                np.zeros((2, 2)), np.array([1.0], np.float64)
            )
        with pytest.raises(ValueError, match="scalar or have length 3"):
            cam.pixel_radius_to_world_batch(
                self._points([0.0, 10.0, 20.0]), np.array([1.0, 2.0], np.float64)
            )

    def test_agrees_with_the_angular_sibling_through_the_range(self):
        # `pixel_radius_to_angle` is the same rule with the range factored out,
        # so `world = angle * range` at every theta for both families.
        rng, radius = 5.0, 4.0
        pts = self._points([5.0, 40.0, 85.0], rng)
        for spec in (EQUIDISTANT, self.PINHOLE):
            cam = CameraIntrinsics.from_dict(spec)
            world = np.asarray(
                cam.pixel_radius_to_world_batch(pts, np.array([radius], np.float64))
            )
            angle = np.asarray(
                cam.pixel_radius_to_angle_batch(pts, np.array([radius], np.float64))
            )
            assert world == pytest.approx(angle * rng, rel=1e-12)
