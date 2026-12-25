# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The strip montages of ``sfm compare --strips`` and ``sfm inspect --strips``
render each point in its stored patch frame, and a measured point through its
patch surface as each observation sees it, and score NCC only over the
samples both views carry image data at. See
``specs/cli/reconstruction/inspect-command.md`` § "Tiles".

The surfaces are measured by the op ``refine_all_normals`` on two
points of the seoul_bull v02 ground truth, read in place and never written."""

from types import SimpleNamespace

import numpy as np
import pytest

import sfmtool.strips._solve as solve_module
from sfmtool.fileio import read_image_rgb
from sfmtool.geometry import CameraIntrinsics, RotQuaternion
from sfmtool.patches import BitmapSurface
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool.strips._ncc import gauss_window, masked_wncc, render_track_strip
from sfmtool.strips._solve import _SolveStrips
from tests.conftest import SEOUL_BULL_DIR, refine_all_normals

# Points whose surfaces the masked-plane normal measures.
MEASURED = [2, 50]
# A point left unmeasured.
UNMEASURED = 3
# The strips' render resolution.
PATCH = 32


@pytest.fixture(scope="module")
def measured():
    """The v02 ground truth with stored bitmaps, in patch surfaces, with the
    surfaces of ``MEASURED`` measured, and observation 1 of ``MEASURED[0]``
    made to see the left half of the patch only, so the observations of that
    point see different texels."""
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    bitmaps, references = recon.patches.render_bitmaps(recon, images)
    recon = recon.clone_with_changes(
        patch_bitmaps=bitmaps, reference_observations=references
    ).to_patch_surfaces()
    recon, report = refine_all_normals(
        recon, images, normal="masked_plane_normal", point_indexes=MEASURED
    )
    assert report["measured_surfaces"] == len(MEASURED)
    assert recon.patch_surface_status[UNMEASURED] == 0

    p = MEASURED[0]
    r = recon.patch_surface_resolution
    seen = np.zeros((r, r), dtype=bool)
    seen[:, : r // 2] = True
    seen &= recon.patch_height_codes_y_x[p] != -128
    bits = recon.patch_visibility_y_x_bits.copy()
    bits[int(recon.observation_counts[:p].sum()) + 1] = np.packbits(
        seen.reshape(-1), bitorder="little"
    )
    return recon.clone_with_changes(
        patch_height_codes_y_x=recon.patch_height_codes_y_x.copy(),
        patch_visibility_y_x_bits=bits,
        patch_surface_status=recon.patch_surface_status.copy(),
    )


def _engine(recon):
    return _SolveStrips(recon, SEOUL_BULL_DIR, patch=PATCH, extent_factor=2.5)


def _strip_tiles(monkeypatch, engine, pid, **kwargs):
    """The tiles ``engine.strip`` renders for ``pid``, by image index, with
    the montage itself not drawn."""
    seen = {}

    def capture(obs_imgs, patch_of, w, **kw):
        for i in obs_imgs:
            seen[i] = patch_of(i)
        return np.zeros((1, 1, 3), np.uint8), 0.0, len(obs_imgs)

    monkeypatch.setattr(solve_module, "render_track_strip", capture)
    engine.strip(pid, tile=PATCH, max_views=None, **kwargs)
    return seen


def _frame(recon, pid):
    cloud = recon.patches
    return cloud[list(cloud.point_indexes).index(pid)]


def _observations(recon, pid):
    """``(k, image)`` for each observation ``k`` of ``pid``."""
    start = int(recon.observation_counts[:pid].sum())
    count = int(recon.observation_counts[pid])
    images = recon.track_image_indexes[start : start + count]
    return [(k, int(image)) for k, image in enumerate(images)]


def _core_tile(engine, frame, image, *, surface, resolution=PATCH):
    """``render_view_tile`` of ``frame`` in ``image``, as the strips sample."""
    images, index = engine._view(image)
    return frame.render_view_tile(
        engine.cam_of[image],
        engine.pose_of[image],
        images,
        image_index=index,
        resolution=resolution,
        sampler="bilinear",
        surface=surface,
    )


def test_a_measured_point_s_tiles_are_its_observations_renders_through_the_surface(
    measured, monkeypatch
):
    """Each view's tile is the core render of the stored frame through the
    surface that view's own observation sees: the observation that sees half
    the patch has no image data at the other half, and the surface moves the
    tile off the flat render."""
    recon = measured
    engine = _engine(recon)
    p = MEASURED[0]
    tiles = _strip_tiles(monkeypatch, engine, p)
    frame = _frame(recon, p)
    observations = _observations(recon, p)
    assert sorted(tiles) == sorted(image for _, image in observations)
    for k, image in observations:
        surface = BitmapSurface.of_observation(recon, p, k)
        assert surface is not None
        core = _core_tile(engine, frame, image, surface=surface)
        samples, valid = tiles[image]
        np.testing.assert_array_equal(samples, core["samples"].astype(np.float32))
        np.testing.assert_array_equal(valid, core["valid"])
        flat = _core_tile(engine, frame, image, surface=None)
        assert not np.array_equal(samples, flat["samples"])
    # Observation 1 sees the left half only.
    half_image = observations[1][1]
    assert not tiles[half_image][1][:, PATCH // 2 :].any()
    assert tiles[observations[0][1]][1][:, PATCH // 2 :].any()


def test_a_context_tile_is_the_plane_around_the_surface(measured, monkeypatch):
    """With context, the patch's own square is its render through the
    surface and the rest is the widened frame's flat render, sample for
    sample."""
    recon = measured
    engine = _engine(recon)
    p = MEASURED[1]
    tiles = _strip_tiles(monkeypatch, engine, p, context=2 * PATCH)
    frame = _frame(recon, p)
    wide = frame.with_half_extent([2 * h for h in frame.half_extent])
    margin = PATCH // 2
    inner = np.s_[margin : margin + PATCH, margin : margin + PATCH]
    for k, image in _observations(recon, p):
        samples, valid = tiles[image]
        assert samples.shape[:2] == (2 * PATCH, 2 * PATCH)
        surface = BitmapSurface.of_observation(recon, p, k)
        core = _core_tile(engine, frame, image, surface=surface)
        np.testing.assert_array_equal(samples[inner], core["samples"])
        np.testing.assert_array_equal(valid[inner], core["valid"])
        flat = _core_tile(engine, wide, image, surface=None, resolution=2 * PATCH)
        outside = np.ones((2 * PATCH, 2 * PATCH), bool)
        outside[inner] = False
        np.testing.assert_array_equal(samples[outside], flat["samples"][outside])
        np.testing.assert_array_equal(valid[outside], flat["valid"][outside])
        # The widened flat render's middle is the patch's own flat render, so
        # an unmeasured point's context tile holds its tight tile.
        tight = _core_tile(engine, frame, image, surface=None)
        np.testing.assert_array_equal(flat["samples"][inner], tight["samples"])


def test_an_unmeasured_point_renders_flat_in_its_stored_frame(measured, monkeypatch):
    """An unmeasured point's tiles are the flat renders of its stored patch
    frame, with no image data only off the photograph."""
    recon = measured
    engine = _engine(recon)
    tiles = _strip_tiles(monkeypatch, engine, UNMEASURED)
    frame = _frame(recon, UNMEASURED)
    for k, image in _observations(recon, UNMEASURED):
        assert BitmapSurface.of_observation(recon, UNMEASURED, k) is None
        core = _core_tile(engine, frame, image, surface=None)
        samples, valid = tiles[image]
        np.testing.assert_array_equal(samples, core["samples"].astype(np.float32))
        np.testing.assert_array_equal(valid, core["valid"])


def test_the_consensus_reference_averages_only_samples_with_image_data(measured):
    """Without a stored bitmap, the reference patch is, at each sample, the
    mean over the views that carry image data there: the view that sees half
    the patch does not darken the other half."""
    recon = measured
    engine = _engine(recon)
    engine._bitmaps = None
    p = MEASURED[0]
    frame = _frame(recon, p)
    renders = [
        _core_tile(
            engine, frame, image, surface=BitmapSurface.of_observation(recon, p, k)
        )
        for k, image in _observations(recon, p)
    ]
    samples = np.stack([r["samples"].astype(np.float64) for r in renders])
    valid = np.stack([r["valid"] for r in renders])[..., None]
    count = valid.sum(0)
    expected = np.where(count > 0, (samples * valid).sum(0) / np.maximum(count, 1), 0)
    reference = engine.reference_patch(p, tile=PATCH)
    np.testing.assert_array_equal(reference, np.clip(expected, 0, 255).astype(np.uint8))


def test_masked_ncc_ignores_samples_without_image_data():
    """Samples either tile has no image data at take no part: tiles equal
    where both carry data score 1 whatever the rest holds, the same tiles
    scored over every sample do not, and tiles that share no such sample
    have no score."""
    rng = np.random.default_rng(7)
    w = gauss_window(8)
    a = rng.uniform(0, 255, (8, 8, 3)).astype(np.float32)
    b = a.copy()
    valid_a = np.ones((8, 8), bool)
    valid_b = np.ones((8, 8), bool)
    # An excluded column in a and an unseen row in b, each with other colour.
    valid_a[:, 2] = False
    a[:, 2] = 0
    valid_b[5, :] = False
    b[5, :] = rng.uniform(0, 255, (8, 3))
    assert masked_wncc(a, b, valid_a, valid_b, w) == pytest.approx(1.0)
    everywhere = np.ones((8, 8), bool)
    assert masked_wncc(a, b, everywhere, everywhere, w) < 0.99
    assert np.isnan(masked_wncc(a, b, valid_a, ~valid_a, w))

    # The strip's score is the mean over the pairs that share a sample.
    tiles = {0: (a, valid_a), 1: (b, valid_b), 2: (b, ~valid_a)}
    _, mean, n = render_track_strip([0, 1, 2], tiles.__getitem__, w, tile=16)
    pair_12 = masked_wncc(b, b, valid_b, ~valid_a, w)
    assert n == 3
    assert mean == pytest.approx((1.0 + pair_12) / 2)
    _, none, _ = render_track_strip([0, 2], tiles.__getitem__, w, tile=16)
    assert np.isnan(none)


def test_refine_renders_a_discarded_surface_flat(measured):
    """A measured point the grown-plane normal answers for loses its surface
    in the run, so the strips render it flat, in the frame the run left it
    with."""
    recon = measured
    engine = _engine(recon)
    p = MEASURED[1]
    assert engine._surface(p, _observations(recon, p)[0][1]) is not None
    engine.refine([p])
    assert p in engine._refined_frames
    for _, image in _observations(recon, p):
        assert engine._surface(p, image) is None
    np.testing.assert_array_equal(
        engine._frame(p).normal, _frame(engine._refined, p).normal
    )


def test_refine_renders_a_point_left_unturned_as_the_run_left_it(measured, monkeypatch):
    """A point the run answered for without turning it, but whose surface it
    discarded, renders as the run left it: flat. A point the run did not
    change keeps its stored surface."""
    from sfmtool import ops

    recon = measured
    p, kept = MEASURED
    status = recon.patch_surface_status.copy()
    status[p] = 0
    codes = recon.patch_height_codes_y_x.copy()
    codes[p] = 0
    bits = recon.patch_visibility_y_x_bits.copy()
    start = int(recon.observation_counts[:p].sum())
    bits[start : start + int(recon.observation_counts[p])] = 0xFF
    left = recon.clone_with_changes(
        patch_height_codes_y_x=codes,
        patch_visibility_y_x_bits=bits,
        patch_surface_status=status,
    )

    def stand_in(op_id, edited, params, **kwargs):
        unturned = {"kind": "left_unchanged", "value": {"kind": "none_joined"}}
        points = [
            {"index": p, "outcome": unturned, "surface_discarded": True},
            {"index": kept, "outcome": unturned, "surface_discarded": False},
        ]
        return SimpleNamespace(
            reconstruction=EditedReconstruction(left),
            values={"points": points, "mean_agreement": None},
        )

    monkeypatch.setattr(ops, "run", stand_in)
    engine = _engine(recon)
    engine.refine([p, kept])
    assert sorted(engine._refined_frames) == [p]
    image = _observations(recon, p)[0][1]
    assert engine._surface(p, image) is None
    assert engine._surface(kept, _observations(recon, kept)[0][1]) is not None


# The offset each panorama keypoint is given from its point's projection, in px.
_OFF = np.array([0.3, 0.4])


def _panorama_engine(turn_wxyz):
    """The strips of the v01 ground truth with every camera a full panorama
    turned by ``turn_wxyz`` in place, and every keypoint ``_OFF`` from its
    point's projection. Returns the engine and the reconstruction."""
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v01.sfmr")
    )
    camera = CameraIntrinsics("EQUIRECTANGULAR", 2000, 1000, {})
    turn = RotQuaternion.from_wxyz_array(np.array(turn_wxyz))
    poses = [
        turn * RotQuaternion.from_wxyz_array(q)
        for q in np.asarray(recon.quaternions_wxyz)
    ]
    turn = np.asarray(turn.to_rotation_matrix())
    translations = np.asarray(recon.translations) @ turn.T
    rotations = np.stack([np.asarray(q.to_rotation_matrix()) for q in poses])
    points = np.asarray(recon.positions_xyzw)[recon.track_point_indexes]
    images = np.asarray(recon.track_image_indexes)
    rays = np.einsum("nij,nj->ni", rotations[images], points[:, :3])
    rays += translations[images] * points[:, 3:]
    keypoints = camera.ray_to_pixel_batch(rays) + _OFF
    keypoints[:, 0] %= camera.width
    recon = recon.clone_with_changes(
        cameras=[camera] * len(recon.cameras),
        quaternions_wxyz=np.stack([q.to_wxyz_array() for q in poses]),
        translations=translations,
        keypoints_xy=keypoints.astype(np.float32),
    )
    return _engine(recon), recon, rays


def test_a_panorama_s_annotations_are_the_same_behind_as_ahead():
    """A point behind a panorama, or across its seam, has the reprojection
    error, image radius and feature size it has: the annotations are the same
    with every camera turned half way round, but for the radius, which is
    measured from the image's middle."""
    # The poses look at the sculpture along ``-z``; half a turn about the
    # vertical puts it behind.
    ahead, recon, front = _panorama_engine([1.0, 0.0, 0.0, 0.0])
    behind, _, back = _panorama_engine([0.0, 0.0, 1.0, 0.0])
    assert (front[:, 2] < 0).all() and (back[:, 2] > 0).all()
    points = np.asarray(recon.track_point_indexes)
    images = np.asarray(recon.track_image_indexes)
    pixels = CameraIntrinsics("EQUIRECTANGULAR", 2000, 1000, {}).ray_to_pixel_batch(
        back
    )
    # Some keypoints are past the seam from where their points project.
    assert (pixels[:, 0] > 2000 - _OFF[0]).any()
    for engine in (ahead, behind):
        errors = [
            engine.reproj_error(int(p), int(i))
            for p, i in zip(points, images, strict=True)
        ]
        np.testing.assert_allclose(errors, 0.5, atol=1e-3)

    pid = int(points[0])
    mine = points == pid
    middle = np.hypot(1000, 500)
    want = np.median(np.hypot(*(pixels[mine] - [1000, 500]).T)) / middle
    assert behind.image_radius(pid) == pytest.approx(want, abs=1e-9)
    assert behind.image_radius(pid) > 0.7 > ahead.image_radius(pid)

    # A feature 3 px across at the point's distance, by the panorama's scale.
    image = int(images[mine][0])
    sizes = []
    for engine in (ahead, behind):
        engine.feat_obs[pid] = [(image, 0)]
        engine._feat_sizes[image] = np.array([3.0])
        sizes.append(engine.world_feature_size(pid))
    distance = np.linalg.norm(front[mine][0])
    assert sizes[0] == pytest.approx(3.0 * distance * 2 * np.pi / 2000, rel=0.1)
    assert sizes[1] == pytest.approx(sizes[0], rel=1e-9)
