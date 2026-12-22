# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The flow bindings on arrays with no pixels, arrays whose shapes differ, and
flow and point values far outside the image."""

import numpy as np
import pytest

from sfmtool.flow import (
    advect_points,
    compose_flow,
    compute_optical_flow,
    compute_optical_flow_timed,
    compute_optical_flow_with_init,
    gpu_available,
)

_EMPTY = [(0, 4), (4, 0), (0, 0)]


def _flow(*shape: int) -> np.ndarray:
    return np.zeros(shape, np.float32)


def _image(height: int, width: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width]
    return (128 + 60 * np.sin(0.4 * x) + 60 * np.cos(0.33 * y)).astype(np.uint8)


@pytest.mark.parametrize("shape", _EMPTY)
def test_a_field_or_image_with_no_pixels_raises_value_error(shape):
    message = f"at least one pixel on each side, but this one is {shape[1]}x{shape[0]}"
    flow, image = _flow(*shape), np.zeros(shape, np.uint8)
    # With no points too: the field is refused, not the points.
    for points in (_flow(1, 2), _flow(0, 2)):
        with pytest.raises(ValueError, match=message):
            advect_points(points, flow, flow)
    with pytest.raises(ValueError, match=message):
        compose_flow(flow, flow, flow, flow)
    for compute in (compute_optical_flow, compute_optical_flow_timed):
        with pytest.raises(ValueError, match=message):
            compute(image, image, use_gpu=False)
    with pytest.raises(ValueError, match=message):
        compute_optical_flow_with_init(image, image, flow, flow, use_gpu=False)


def test_a_side_past_u32_raises_rather_than_wraps():
    """2**32 + 4 cast to a u32 is 4. The array has no columns, so it holds no
    memory."""
    flow = _flow(2**32 + 4, 0)
    with pytest.raises(ValueError, match="flow_u is 0 x 4294967300, larger than"):
        advect_points(_flow(1, 2), flow, flow)


def test_arrays_whose_shapes_differ_raise_value_error():
    """The shapes hold equal numbers of values, so only a comparison of the
    shapes tells them apart."""
    wide, tall = _flow(12, 16), _flow(16, 12)
    with pytest.raises(ValueError, match="flow_u and flow_v must have the same shape"):
        advect_points(_flow(1, 2), wide, tall)
    with pytest.raises(ValueError, match="flow_bc_u and flow_bc_v must have the same"):
        compose_flow(wide, wide, wide, tall)
    with pytest.raises(ValueError, match="differ in size: 16x12 and 12x16"):
        compose_flow(wide, wide, tall, tall)
    a, b = _image(12, 16), _image(16, 12)
    with pytest.raises(ValueError, match="images differ in size: 16x12 and 12x16"):
        compute_optical_flow(a, b, use_gpu=False)
    with pytest.raises(ValueError, match="initial flow is 12x16 but the images are"):
        compute_optical_flow_with_init(a, a, tall, tall, use_gpu=False)
    with pytest.raises(ValueError, match="initial_flow_u and initial_flow_v must"):
        compute_optical_flow_with_init(a, a, wide, tall, use_gpu=False)


def test_advect_no_points_and_points_off_the_field():
    flow_u = np.array([[1, 2], [3, 4]], np.float32)
    flow_v = _flow(2, 2)
    assert advect_points(_flow(0, 2), flow_u, flow_v).shape == (0, 2)
    points = np.array([[-5, 0.5], [np.nan, 0.5], [0.5, np.inf]], np.float32)
    moved = advect_points(points, flow_u, flow_v)
    np.testing.assert_array_equal(
        moved, np.array([[-4, 0.5], [np.nan, np.nan], [np.nan, np.nan]], np.float32)
    )


@pytest.mark.parametrize("value", [1e10, -1e10, np.inf, -np.inf, np.nan])
def test_an_initial_flow_far_outside_the_image_returns_a_flow(value):
    """An initial flow of 1e10 once made the release build read outside the
    image, which ended the process."""
    image = _image(64, 64)
    flow_u, flow_v = compute_optical_flow_with_init(
        image, image, _flow(64, 64) + np.float32(value), _flow(64, 64), use_gpu=False
    )
    assert flow_u.shape == flow_v.shape == (64, 64)


@pytest.mark.skipif(not gpu_available(), reason="no GPU adapter")
@pytest.mark.parametrize(
    ("shape", "params"),
    [
        # Levels of 4, 2 and 1 pixels, smaller than the 8-pixel patch.
        ((64, 64), {"finest_scale": 4, "coarsest_scale": 6, "gpu_min_pixels": 0}),
        # A side one pixel over the GPU's 65,535 workgroups of 16.
        (
            (8, 16 * 65535 + 1),
            {
                "finest_scale": 0,
                "coarsest_scale": 0,
                "patch_stride": 64,
                "grad_descent_iterations": 1,
                "variational_refinement": False,
            },
        ),
    ],
)
def test_a_level_the_gpu_cannot_run_gives_the_cpu_flow(shape, params):
    image = _image(*shape)
    moved = np.roll(image, 1, axis=1)
    on_gpu = compute_optical_flow(image, moved, use_gpu=True, **params)
    on_cpu = compute_optical_flow(image, moved, use_gpu=False, **params)
    np.testing.assert_array_equal(on_gpu, on_cpu)
