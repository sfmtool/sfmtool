# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `SfmrReconstruction.resolve_measurement_endpoint`,
`SfmrReconstruction.resolve_distance_measurements` and
`SfmrReconstruction.measurement_endpoint_views` on the seoul_bull ground truth,
and of a measurement of the demo scene's cube edge, whose length and corners
are known exactly."""

import numpy as np
import pytest

from sfmtool.fileio import LENGTH_UNIT_NAMES
from sfmtool.geometry import RotQuaternion
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_GROUND_TRUTH


@pytest.fixture(scope="module")
def recon():
    return SfmrReconstruction.load(SEOUL_BULL_GROUND_TRUTH)


def _finite_rows(recon, count):
    """The first `count` observation rows of finite points, each in a
    different image."""
    w = recon.positions_xyzw[:, 3]
    images = recon.track_image_indexes
    points = recon.track_point_indexes
    rows, seen = [], set()
    for j in range(len(points)):
        if w[points[j]] != 0 and images[j] not in seen:
            rows.append(j)
            seen.add(int(images[j]))
        if len(rows) == count:
            break
    return rows


def test_an_observation_keypoint_resolves_to_its_patch_centre(recon):
    (j,) = _finite_rows(recon, 1)
    image = int(recon.track_image_indexes[j])
    point = int(recon.track_point_indexes[j])
    x, y = (float(v) for v in recon.keypoints_xy[j])

    res = recon.resolve_measurement_endpoint(image, (x, y))

    assert 0 <= res["chosen"] < len(res["candidates"])
    own = [c for c in res["candidates"] if c["point"] == point]
    assert len(own) == 1
    s, t = own[0]["patch_coords"]
    assert abs(s) < 1e-4 and abs(t) < 1e-4
    assert own[0]["direction"] is None
    np.testing.assert_allclose(
        own[0]["position"], recon.positions_xyzw[point, :3], atol=1e-6
    )
    assert own[0]["standing"] in ("alone", "ranked")
    if own[0]["standing"] == "ranked":
        assert own[0]["cost"]["cost"] > 0


def test_a_refusal_raises_its_sentence(recon):
    with pytest.raises(ValueError, match="place the endpoint in one of them"):
        recon.resolve_measurement_endpoint(len(recon.image_names), (10.0, 10.0))
    with pytest.raises(ValueError, match="place the endpoint inside the image"):
        recon.resolve_measurement_endpoint(0, (-1.0, 10.0))


def test_a_pixel_past_a_square_resolves_on_its_plane_within_the_limit(recon):
    """The first pixel of a row past the squares of an image is extrapolated on
    the patch's plane; its own distance is in reach as a limit, and a smaller
    one, 0 included, refuses it."""
    for x in range(270):
        try:
            res = recon.resolve_measurement_endpoint(0, (x + 0.5, 240.5))
        except ValueError:
            continue
        found = res["candidates"][res["chosen"]]
        if found["past_border_patch_widths"] > 0:
            break
    past = found["past_border_patch_widths"]
    s, t = found["patch_coords"]
    assert 0 < past <= 0.125
    assert past == pytest.approx((max(abs(s), abs(t)) - 1) / 2, abs=1e-12)
    assert found["standing"] == "nearest"
    assert found["extrapolated_from"] == "patch_plane"
    assert found["extrapolated_from_texel"] is None
    point = found["point"]
    patches = recon.patches
    patch = patches[list(patches.point_indexes).index(point)]
    u, v = (
        half * np.asarray(axis)
        for half, axis in zip(patch.half_extent, (patch.u_axis, patch.v_axis))
    )
    np.testing.assert_allclose(
        found["position"], recon.positions_xyzw[point, :3] + s * u + t * v, atol=1e-5
    )

    xy = (x + 0.5, 240.5)
    at = recon.resolve_measurement_endpoint(0, xy, max_past_border_patch_widths=past)
    assert at["candidates"][at["chosen"]] == found
    assert all(
        v["patch_coords"] == found["patch_coords"]
        for v in recon.measurement_endpoint_views(0, xy)
        if v["point"] == point
    )
    for limit in (0.99 * past, 0.0):
        with pytest.raises(
            ValueError, match="no patch reaches the pixel .* patch widths from it"
        ):
            recon.resolve_measurement_endpoint(
                0, xy, max_past_border_patch_widths=limit
            )


def test_a_measured_surface_is_continued_to_the_same_place_as_its_flat_square(recon):
    """With every finite patch measured flat and no texel excluded, a pixel past
    a square gives the flat square's answer, said to come from the surface."""
    surfaces = recon.to_patch_surfaces()
    surfaces = surfaces.clone_with_changes(
        patch_height_codes_y_x=surfaces.patch_height_codes_y_x,
        patch_visibility_y_x_bits=surfaces.patch_visibility_y_x_bits,
        patch_surface_status=(recon.positions_xyzw[:, 3] != 0).astype(np.uint8),
    )
    side = surfaces.patch_surface_resolution
    limit = {"max_past_border_patch_widths": 0.5}
    continued = 0
    for x in range(0, 270, 5):
        xy = (x + 0.5, 240.5)
        try:
            flat = recon.resolve_measurement_endpoint(0, xy, **limit)
        except ValueError:
            continue
        flat = flat["candidates"][flat["chosen"]]
        if flat["standing"] != "nearest" or flat["position"] is None:
            continue
        if flat["past_border_patch_widths"] > 0.49:
            continue  # near the limit, where rounding could decide
        found = surfaces.resolve_measurement_endpoint(0, xy, **limit)
        found = found["candidates"][found["chosen"]]
        assert found["extrapolated_from"] == "measured_surface"
        assert 0 <= found["extrapolated_from_texel"] < side * side
        assert found["point"] == flat["point"]
        for key in ("patch_coords", "past_border_patch_widths", "position"):
            assert found[key] == pytest.approx(flat[key], abs=1e-9), key
        continued += 1
    assert continued > 5


@pytest.mark.parametrize("limit", [-0.1, float("inf"), float("nan")])
def test_a_limit_that_is_none_is_refused(recon, limit):
    calls = (
        lambda **o: recon.resolve_measurement_endpoint(0, (10.0, 10.0), **o),
        lambda **o: recon.measurement_endpoint_views(0, (10.0, 10.0), **o),
        recon.resolve_distance_measurements,
    )
    for call in calls:
        with pytest.raises(ValueError, match="finite number that is not negative"):
            call(max_past_border_patch_widths=limit)


# The demo scene's cube edge where the faces -a and -b meet, 1 m long: its
# base and top corners, and the images the demo's measurement places them in.
_CUBE_EDGE = ((-0.1, -0.7, 0.0), (-0.1, -0.7, 1.0))
_CUBE_EDGE_IMAGES = (2, 1)


def _project(recon, image, world_xyz):
    """The pixel at which ``image`` sees the world point ``world_xyz``."""
    rot = np.asarray(
        RotQuaternion.from_wxyz_array(
            recon.quaternions_wxyz[image]
        ).to_rotation_matrix()
    )
    camera_xyz = rot @ np.asarray(world_xyz) + recon.translations[image]
    return recon.image_intrinsics(image).ray_to_pixel_batch(camera_xyz[None])[0]


def test_distance_measurements_resolve_with_their_scene_distance(demo_workspace_once):
    """On the demo scene, a measurement placed at the projections of the
    cube's 1 m edge's corners resolves each endpoint to its corner, and to a
    scene distance of 1 m."""
    demo = SfmrReconstruction.load(demo_workspace_once)
    assert (
        demo.clone_with_changes(annotations=None).resolve_distance_measurements() == []
    )
    endpoints = [
        _project(demo, image, corner)
        for image, corner in zip(_CUBE_EDGE_IMAGES, _CUBE_EDGE)
    ]
    # The projections are the endpoints the demo stores, to their f32 rounding.
    np.testing.assert_allclose(
        demo.annotations["distance"]["endpoints_xy"][0], endpoints, atol=1e-4
    )
    measured = demo.clone_with_changes(
        annotations={
            "distance": {
                "distances": np.array([1.0], dtype=np.float32),
                "units": np.array([LENGTH_UNIT_NAMES.index("m")], dtype=np.uint8),
                "image_indexes": np.array([_CUBE_EDGE_IMAGES], dtype=np.uint32),
                "endpoints_xy": np.array([endpoints], dtype=np.float32),
                "labels": ["cube edge"],
            }
        }
    )

    (m,) = measured.resolve_distance_measurements(layer_depth_factor=2.0)

    assert m["refusals"] == [None, None]
    ends = [e["candidates"][e["chosen"]]["position"] for e in m["endpoints"]]
    assert m["scene_distance"] == pytest.approx(
        float(np.linalg.norm(np.subtract(ends[0], ends[1]))), rel=1e-12
    )
    # Each endpoint is its corner, to the f32 rounding of the keypoints and
    # endpoints, about 1e-5 px at 7 mm a pixel.
    np.testing.assert_allclose(ends, _CUBE_EDGE, atol=1e-6)
    assert m["scene_distance"] == pytest.approx(1.0, abs=1e-6)


def test_the_views_of_a_keypoint_are_the_other_keypoints_of_its_track(recon):
    (j,) = _finite_rows(recon, 1)
    image = int(recon.track_image_indexes[j])
    point = int(recon.track_point_indexes[j])
    x, y = (float(v) for v in recon.keypoints_xy[j])
    res = recon.resolve_measurement_endpoint(image, (x, y))
    chosen = res["candidates"][res["chosen"]]["point"]

    views = recon.measurement_endpoint_views(image, (x, y))

    assert views[0]["point"] == chosen
    own = [v for v in views if v["point"] == point]
    rows = np.flatnonzero(recon.track_point_indexes == point)
    assert 0 < len(own) <= len(rows) - 1
    for v in own:
        # The texel is the keypoint's own, (0, 0), so each other square holds
        # it at that observation's keypoint.
        row = rows[v["observation"]]
        assert v["image"] == int(recon.track_image_indexes[row])
        assert v["image"] != image
        np.testing.assert_allclose(v["pixel"], recon.keypoints_xy[row], atol=1e-2)
        assert v["resolves_elsewhere"] == (v["resolves_to"] != point)
        if not v["resolves_elsewhere"]:
            moved = recon.resolve_measurement_endpoint(v["image"], v["pixel"])
            assert moved["candidates"][moved["chosen"]]["point"] == point


def test_the_views_refuse_as_the_resolver_does(recon):
    with pytest.raises(ValueError, match="place the endpoint inside the image"):
        recon.measurement_endpoint_views(0, (-1.0, 10.0))


def test_an_edge_vertex_reads_the_patches_of_its_flagged_side(recon):
    """At a pixel just left of a keypoint, on an edge that runs up the image,
    the keypoint's point answers for the right side, and a stored edge's
    vertices read as they do one by one."""
    up = (0.0, -1.0)
    # The first row whose own point answers there without flags.
    for j in _finite_rows(recon, 10):
        image = int(recon.track_image_indexes[j])
        point = int(recon.track_point_indexes[j])
        x, y = (float(v) for v in recon.keypoints_xy[j])
        xy = (x - 0.25, y)
        alone = recon.resolve_measurement_endpoint(image, xy)
        if alone["candidates"][alone["chosen"]]["point"] == point:
            break

    def read(left, right, tangent=up):
        return recon.resolve_edge_vertex(
            image, xy, tangent, surface_left=left, surface_right=right
        )

    right = read(False, True)
    assert right["chosen_side"] == "right"
    assert right["chosen"]["point"] == point
    assert right["left"] is None
    assert right["refusals"] == {"left": None, "right": None}
    assert right["distance_between_sides"] is None
    chosen = right["right"]["candidates"][right["right"]["chosen"]]
    assert chosen == right["chosen"]
    # Down the image the same side is the left, at any length of the tangent.
    down = read(True, False, (0.0, 2.0))
    assert down["chosen_side"] == "left"
    assert down["chosen"] == right["chosen"]

    with pytest.raises(ValueError, match="flag at least one"):
        read(False, False)
    with pytest.raises(ValueError, match="is not a direction"):
        read(True, True, (0.0, 0.0))

    # Limited to the squares that hold the pixel, a corner of the image has none.
    edge = {
        "vertex_counts": np.array([2], dtype=np.uint32),
        "image_indexes": np.array([image, image], dtype=np.uint32),
        "vertices_xy": np.array([xy, [0.5, 0.5]], dtype=np.float32),
        "vertex_tangents_xy": np.array([up, up], dtype=np.float32),
        "vertex_sides_left_right": np.array([[0, 1], [1, 0]], dtype=np.uint8),
        "labels": ["rim"],
    }
    stored = recon.clone_with_changes(annotations={"edge": edge})
    (row,) = stored.resolve_edge_annotations(max_past_border_patch_widths=0.0)
    assert row["vertices"][0]["chosen"]["point"] == point
    assert row["vertices"][1] is None
    assert row["refusals"][0] is None
    assert "no patch on the left of the edge reaches the pixel" in row["refusals"][1]
    assert recon.resolve_edge_annotations() == []
