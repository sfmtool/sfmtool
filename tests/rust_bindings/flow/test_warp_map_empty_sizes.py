# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""An image, a warp map or a destination camera with a side of 0 is a
``ValueError`` that names the argument."""

from __future__ import annotations

import numpy as np
import pytest

from sfmtool.flow import ImagePyramid, WarpMap
from sfmtool.geometry import CameraIntrinsics, RigidTransform, RotQuaternion
from sfmtool.patches import CameraViews, ImagePyramidSet, render_consensus_atlas
from sfmtool.spherical import PerSphericalTileSourceStack, SphericalTileRig

EMPTY = [(0, 4), (4, 0), (0, 0)]


def _camera(height: int, width: int) -> CameraIntrinsics:
    return CameraIntrinsics(
        "PINHOLE",
        width,
        height,
        {
            "focal_length_x": 5.0,
            "focal_length_y": 5.0,
            "principal_point_x": 2.0,
            "principal_point_y": 2.0,
        },
    )


def _map(height: int, width: int) -> WarpMap:
    coords = np.ones((height, width), np.float32)
    return WarpMap.from_numpy(coords, coords)


def _rig() -> SphericalTileRig:
    rig = SphericalTileRig(n=4, arc_per_pixel=0.1)
    rig.set_patch_size(16)
    return rig


@pytest.mark.parametrize("shape", EMPTY)
def test_an_image_with_a_side_of_0_is_refused(shape):
    image = np.zeros((*shape, 3), np.uint8)
    warp = _map(3, 3)
    for call in (
        lambda: warp.remap_bilinear(image),
        lambda: warp.remap_bilinear(image[..., 0]),
        lambda: warp.remap_aniso(image),
        lambda: ImagePyramid(image),
    ):
        with pytest.raises(ValueError, match="^image: .*at least 1 pixel"):
            call()

    views = CameraViews(
        [_camera(*shape)], np.array([[1.0, 0.0, 0.0, 0.0]]), np.zeros((1, 3))
    )
    with pytest.raises(ValueError, match=r"^images\[0\]: .*at least 1 pixel"):
        ImagePyramidSet(views, [image])

    still = RotQuaternion(1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="source 0: .*at least 1 pixel"):
        PerSphericalTileSourceStack.build_rotation_only(
            _rig(), [(_camera(*shape), still, image)]
        )


@pytest.mark.parametrize("shape", EMPTY)
def test_a_map_with_a_side_of_0_is_refused(shape):
    with pytest.raises(ValueError, match="^map_x and map_y: .*at least 1 pixel"):
        _map(*shape)

    src, dst = _camera(4, 4), _camera(*shape)
    still = RotQuaternion(1.0, 0.0, 0.0, 0.0)
    pose = RigidTransform.from_wxyz_translation(
        np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)
    )
    rig = _rig()
    for call in (
        lambda: WarpMap.from_cameras(src, dst),
        lambda: WarpMap.from_cameras_with_rotation(src, dst, still),
        lambda: WarpMap.from_cameras_with_pose(src, dst, pose, pose, 1.0),
        lambda: rig.warp_from_atlas_with_rotation(dst, still),
    ):
        with pytest.raises(ValueError, match="^dst: .*at least 1 pixel"):
            call()


def test_a_side_past_32_bits_is_refused_rather_than_wrapped():
    # Arrays with a side of 0, so none of them allocates its other side.
    side = 2**32 + 4
    with pytest.raises(ValueError, match="^image"):
        _map(3, 3).remap_bilinear(np.zeros((side, 0), np.uint8))
    with pytest.raises(ValueError, match="^image .*channels"):
        _map(3, 3).remap_bilinear(np.zeros((0, 4, 2**32 + 1), np.uint8))
    coords = np.zeros((side, 0), np.float32)
    with pytest.raises(ValueError, match="^map_x .*4294967300"):
        WarpMap.from_numpy(coords, coords)


@pytest.mark.parametrize("patch_size", [2**31, 2**31 + 8])
def test_an_atlas_past_32_bits_is_refused_rather_than_wrapped(patch_size):
    # 2 x 2 tiles: in 32 bits the atlas would wrap to 0 x 0 and to 16 x 16.
    rig = _rig()
    rig.set_patch_size(patch_size)
    side = 2 * patch_size
    assert rig.atlas_size == (side, side)
    assert rig.tile_atlas_origin(3) == (patch_size, patch_size)
    still = RotQuaternion(1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match=f"^the rig's atlas: .*not {side} x {side}"):
        rig.warp_to_atlas_with_rotation(_camera(4, 4), still)
    with pytest.raises(ValueError, match="does not match rig atlas_size"):
        rig.resample_atlas(np.zeros((16, 16), np.float32), _camera(4, 4), still, 1)


def test_a_consensus_atlas_too_large_for_memory_is_refused():
    # Refused before anything is allocated: more values than 64 bits count.
    rig = _rig()
    rig.set_patch_size(2**31)
    with pytest.raises(ValueError, match="4294967296 x 4294967296 pixels"):
        render_consensus_atlas(rig, [])


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1)])
def test_an_image_one_pixel_on_a_side_is_sampled(shape):
    image = np.full(shape, 77, np.uint8)
    warp = WarpMap.from_numpy(
        np.array([[0.5, 0.5]], np.float32), np.array([[0.5, np.nan]], np.float32)
    )
    for out in (
        warp.remap_bilinear(image),
        warp.remap_aniso(image),
        ImagePyramid(image).remap_aniso(warp),
    ):
        np.testing.assert_array_equal(out, [[77, 0]])
