# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for rendering through a measured patch's surface from Python:
``BitmapSurface.of_observation`` / ``of_new_observation``, and the
``surface=`` keyword of ``OrientedPatch.render_view_tile`` and
``WarpMap.from_patch``. A measured point's stored bitmap is its reference
observation's tile through its surface, so the tile the bindings render at
the stored frame and keypoint must be that bitmap; an unmeasured point's
render is the flat one. See ``specs/core/patch/reference-view.md`` § "The
stored bitmap" and ``specs/core/patch/patch-cloud.md`` § "Through a patch
surface".

The surfaces are measured by ``refine_normals(normal="masked_plane_normal")`` on a
few points of the seoul_bull v02 ground truth, read in place and never
written."""

import numpy as np
import pytest

from sfmtool.bench import refine_normals
from sfmtool.fileio import read_image_rgb
from sfmtool.flow import WarpMap
from sfmtool.geometry import RigidTransform
from sfmtool.patches import BitmapSurface
from sfmtool.reconstruction import SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR

# Points whose surfaces the masked-plane normal measures.
MEASURED = [2, 50, 100, 150]


@pytest.fixture(scope="module")
def measured():
    """The v02 ground truth with stored bitmaps, in patch surfaces, with the
    surfaces of ``MEASURED`` measured, and its photographs."""
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    bitmaps, references = recon.patches.render_bitmaps(recon, images)
    recon = recon.clone_with_changes(
        patch_bitmaps=bitmaps, reference_observations=references
    ).to_patch_surfaces()
    out, report = refine_normals(
        recon, images, normal="masked_plane_normal", point_indexes=MEASURED
    )
    assert report["measured_surfaces"] == len(MEASURED)
    status = np.asarray(out.patch_surface_status)
    assert status[MEASURED].all() and status.sum() == len(MEASURED)
    return out, images


class _Views:
    """Where each observation of ``recon`` was seen: its image, pose and
    keypoint, and each point's stored patch frame."""

    def __init__(self, recon):
        self.recon = recon
        self.offsets = np.concatenate([[0], np.cumsum(recon.observation_counts)])
        self.images = recon.track_image_indexes
        self.keypoints = recon.keypoints_xy
        cloud = recon.patches
        self.frames = {int(p): cloud[i] for i, p in enumerate(cloud.point_indexes)}

    def tile(self, images, p, k, **kwargs):
        """Point ``p``'s observation ``k`` rendered at its stored frame and
        keypoint, at the surface's resolution."""
        row = int(self.offsets[p] + k)
        image = int(self.images[row])
        return self.frames[p].render_view_tile(
            self.recon.image_intrinsics(image),
            self.pose(image),
            images[image],
            keypoint=tuple(self.keypoints[row]),
            resolution=self.recon.patch_surface_resolution,
            **kwargs,
        )

    def pose(self, image):
        return RigidTransform.from_wxyz_translation(
            self.recon.quaternions_wxyz[image], self.recon.translations[image]
        )

    def camera(self, p, k):
        row = int(self.offsets[p] + k)
        image = int(self.images[row])
        return self.recon.image_intrinsics(image), self.pose(image)


def _bitmap(tile):
    """A tile as a stored bitmap holds it: its colour and alpha 255 where
    valid."""
    alpha = (tile["valid"] * 255).astype(np.uint8)[..., None]
    return np.concatenate([tile["samples"][..., :3], alpha], axis=2)


def test_a_measured_point_s_tile_is_its_stored_bitmap(measured):
    """At the stored frame and the reference observation's keypoint, the
    tile through the surface ``of_observation`` gives is, byte for byte, the
    bitmap the masked-plane run stored, and the flat tile is not."""
    recon, images = measured
    views = _Views(recon)
    for p in MEASURED:
        k = int(recon.reference_observations[p])
        surface = BitmapSurface.of_observation(recon, p, k)
        assert surface is not None
        assert surface.resolution == recon.patch_surface_resolution
        np.testing.assert_array_equal(
            np.isnan(surface.heights), recon.patch_height_codes_y_x[p] == -128
        )
        tile = views.tile(images, p, k, surface=surface)
        np.testing.assert_array_equal(_bitmap(tile), recon.patch_bitmaps[p])
        assert not np.array_equal(
            _bitmap(views.tile(images, p, k)), recon.patch_bitmaps[p]
        )
        # No data where the surface is not shown, and the coverage is over the
        # included texels.
        shown = surface.shows_samples(surface.resolution)
        assert not (tile["valid"] & ~shown).any()
        assert not tile["samples"][~shown].any()
        included = ~np.isnan(surface.heights)
        assert tile["coverage"] == pytest.approx(tile["valid"].sum() / included.sum())


def test_an_unmeasured_point_renders_flat(measured):
    """An unmeasured point of a reconstruction in patch surfaces has no
    surface to follow, so its render is the flat one, and that is its stored
    bitmap."""
    recon, images = measured
    views = _Views(recon)
    unmeasured = [p for p in (3, 60, 120) if recon.patch_surface_status[p] == 0]
    assert unmeasured
    for p in unmeasured:
        k = int(recon.reference_observations[p])
        assert BitmapSurface.of_observation(recon, p, k) is None
        assert BitmapSurface.of_new_observation(recon, p) is None
        tile = views.tile(images, p, k, surface=None)
        np.testing.assert_array_equal(_bitmap(tile), recon.patch_bitmaps[p])


def test_a_reconstruction_without_surfaces_has_none():
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    assert BitmapSurface.of_observation(recon, 2, 0) is None
    assert BitmapSurface.of_new_observation(recon, 2) is None


def test_a_flat_field_renders_the_flat_tile_where_it_is_seen(measured):
    """A measured point whose field is flat still has its surface where
    every texel is seen, which renders the flat tile, and otherwise renders
    the flat tile at the samples it sees, with no data at the rest."""
    recon, images = measured
    p = MEASURED[0]
    k = int(recon.reference_observations[p])
    codes = recon.patch_height_codes_y_x.copy()
    codes[p] = 0
    bits = recon.patch_visibility_y_x_bits.copy()
    start = int(recon.observation_counts[:p].sum())
    row = start + k
    bits[start : start + int(recon.observation_counts[p])] = 0xFF
    flat = recon.clone_with_changes(
        patch_height_codes_y_x=codes,
        patch_visibility_y_x_bits=bits,
        patch_surface_status=recon.patch_surface_status.copy(),
    )
    every_texel = BitmapSurface.of_observation(flat, p, k)
    assert every_texel is not None
    assert every_texel.visible.all()
    flat_views = _Views(flat)
    np.testing.assert_array_equal(
        flat_views.tile(images, p, k, surface=every_texel)["samples"],
        flat_views.tile(images, p, k)["samples"],
    )

    # The observation sees the texels of the left half only.
    r = recon.patch_surface_resolution
    seen = np.zeros((r, r), dtype=bool)
    seen[:, : r // 2] = True
    bits[row] = np.packbits(seen.reshape(-1), bitorder="little")
    half = flat.clone_with_changes(
        patch_height_codes_y_x=codes,
        patch_visibility_y_x_bits=bits,
        patch_surface_status=recon.patch_surface_status.copy(),
    )
    surface = BitmapSurface.of_observation(half, p, k)
    assert surface is not None
    np.testing.assert_array_equal(surface.visible, seen)
    np.testing.assert_array_equal(surface.shows_samples(r), seen)
    views = _Views(half)
    whole = views.tile(images, p, k)
    tile = views.tile(images, p, k, surface=surface)
    np.testing.assert_array_equal(tile["samples"][seen], whole["samples"][seen])
    np.testing.assert_array_equal(tile["valid"], whole["valid"] & seen)
    assert not tile["samples"][~seen].any()


def test_a_new_observation_sees_every_included_texel(measured):
    recon, _ = measured
    for p in MEASURED:
        surface = BitmapSurface.of_new_observation(recon, p)
        assert surface is not None
        np.testing.assert_array_equal(surface.visible, ~np.isnan(surface.heights))
        np.testing.assert_array_equal(
            surface.heights,
            BitmapSurface.of_observation(recon, p, 0).heights,
        )


def test_shows_samples_at_another_resolution_takes_the_nearest_texel(measured):
    """The samples shown are the included texels the observation sees, so an
    observation that does not see every included texel shows fewer samples
    than the surface includes."""
    recon, _ = measured
    surfaces = [
        BitmapSurface.of_observation(recon, p, k)
        for p in MEASURED
        for k in range(int(recon.observation_counts[p]))
    ]
    surface = next(s for s in surfaces if (~s.visible & ~np.isnan(s.heights)).any())
    r = surface.resolution
    at_r = surface.shows_samples(r)
    np.testing.assert_array_equal(at_r, surface.visible & ~np.isnan(surface.heights))
    assert at_r.sum() < (~np.isnan(surface.heights)).sum()
    # At twice the resolution, each texel covers a 2 x 2 block of samples.
    np.testing.assert_array_equal(
        surface.shows_samples(2 * r), np.repeat(np.repeat(at_r, 2, axis=0), 2, axis=1)
    )


def test_the_warp_map_follows_the_surface(measured):
    """``WarpMap.from_patch`` with a surface is NaN at exactly the excluded
    texels and moves the others off the flat map; sampled bilinearly, it is
    the tile ``render_view_tile`` renders with the bilinear sampler through
    the same surface, at the samples the observation sees."""
    recon, images = measured
    views = _Views(recon)
    p = MEASURED[2]
    k = int(recon.reference_observations[p])
    surface = BitmapSurface.of_observation(recon, p, k)
    r = surface.resolution
    camera, pose = views.camera(p, k)
    frame = views.tile(images, p, k)["patch_frame"]
    flat_x, flat_y = WarpMap.from_patch(frame, camera, pose, r).to_numpy()
    none_x, none_y = WarpMap.from_patch(frame, camera, pose, r, surface=None).to_numpy()
    np.testing.assert_array_equal(none_x, flat_x)
    np.testing.assert_array_equal(none_y, flat_y)

    warp = WarpMap.from_patch(frame, camera, pose, r, surface=surface)
    map_x, map_y = warp.to_numpy()
    excluded = np.isnan(surface.heights)
    np.testing.assert_array_equal(np.isnan(map_x), excluded)
    np.testing.assert_array_equal(np.isnan(map_y), excluded)
    moved = np.hypot(map_x - flat_x, map_y - flat_y)[~excluded]
    assert moved.max() > 0.1

    image = int(views.images[int(views.offsets[p] + k)])
    tile = frame.render_view_tile(
        camera, pose, images[image], resolution=r, sampler="bilinear", surface=surface
    )
    remapped = np.asarray(warp.remap_bilinear(images[image]))
    shown = surface.shows_samples(r) & tile["valid"]
    np.testing.assert_array_equal(remapped[shown], tile["samples"][shown])


def test_bad_input_raises(measured):
    recon, images = measured
    p = MEASURED[0]
    track = int(recon.observation_counts[p])
    with pytest.raises(IndexError, match="point_index"):
        BitmapSurface.of_observation(recon, recon.point_count, 0)
    with pytest.raises(IndexError, match="point_index"):
        BitmapSurface.of_new_observation(recon, recon.point_count)
    with pytest.raises(IndexError, match="observation"):
        BitmapSurface.of_observation(recon, p, track)
    with pytest.raises(OverflowError):
        BitmapSurface.of_observation(recon, -1, 0)
    with pytest.raises(TypeError):
        BitmapSurface.of_observation("not a reconstruction", p, 0)
    with pytest.raises(TypeError):
        BitmapSurface()

    surface = BitmapSurface.of_observation(recon, p, 0)
    for resolution in (0, 1025):
        with pytest.raises(ValueError, match="resolution"):
            surface.shows_samples(resolution)
    # The arrays describe the surface and are read-only.
    with pytest.raises(ValueError):
        surface.heights[0, 0] = 1.0
    with pytest.raises(ValueError):
        surface.visible[0, 0] = False

    views = _Views(recon)
    camera, pose = views.camera(p, 0)
    with pytest.raises(TypeError):
        views.frames[p].render_view_tile(camera, pose, images[0], surface="flat")
    with pytest.raises(TypeError):
        WarpMap.from_patch(views.frames[p], camera, pose, 8, surface=np.zeros((8, 8)))
    with pytest.raises(ValueError, match="resolution"):
        views.frames[p].render_view_tile(
            camera, pose, images[0], resolution=1, surface=surface
        )


# Points of ``MEASURED``'s reconstruction left unmeasured, beside them.
UNMEASURED = [3, 60, 120]


def _keypoints(recon, images, kernel, resolution, **options):
    """Run ``kernel`` (a ``PatchCloud`` keypoint method's name) over
    ``MEASURED`` and ``UNMEASURED`` at ``resolution`` with ``options``, each
    view seeded at its stored keypoint and aligned to the point's stored
    reference, and give each point's views and keypoints."""
    offsets = np.concatenate([[0], np.cumsum(recon.observation_counts)]).astype(int)
    keypoints = recon.keypoints_xy
    track_images = recon.track_image_indexes
    points = MEASURED + UNMEASURED
    seeds = {
        p: [[float(x), float(y)] for x, y in keypoints[offsets[p] : offsets[p + 1]]]
        for p in points
    }
    references = {
        p: int(track_images[offsets[p] + recon.reference_observations[p]])
        for p in points
    }
    out = getattr(recon.patches, kernel)(
        recon,
        images,
        resolution=resolution,
        point_indexes=points,
        patch_keypoints=seeds,
        reference_images=references,
        **options,
    )
    return {
        int(d["point_index"]): (np.asarray(d["views"]), np.asarray(d["keypoints"]))
        for d in out
    }


def _assert_follows_surfaces(measured, kernel, **options):
    """At the surface's resolution, ``kernel`` places each measured point's
    keypoints elsewhere than it does with the surfaces dropped, and each
    unmeasured point's exactly where it does; at another resolution it
    follows no surface, so every point is placed as with the surfaces
    dropped."""
    recon, images = measured
    assert not recon.patch_surface_status[UNMEASURED].any()
    flat, _ = recon.drop_patch_surfaces()
    r = recon.patch_surface_resolution
    through = _keypoints(recon, images, kernel, r, **options)
    plain = _keypoints(flat, images, kernel, r, **options)
    for p in MEASURED:
        (views, kps), (plain_views, plain_kps) = through[p], plain[p]
        assert views.shape != plain_views.shape or not np.array_equal(kps, plain_kps), p
    for p in UNMEASURED:
        np.testing.assert_array_equal(through[p][0], plain[p][0])
        np.testing.assert_array_equal(through[p][1], plain[p][1])
    other = r // 2
    elsewhere = _keypoints(recon, images, kernel, other, **options)
    plain_elsewhere = _keypoints(flat, images, kernel, other, **options)
    for p in MEASURED + UNMEASURED:
        np.testing.assert_array_equal(elsewhere[p][0], plain_elsewhere[p][0])
        np.testing.assert_array_equal(elsewhere[p][1], plain_elsewhere[p][1])


def test_refine_keypoints_follows_the_surfaces_at_their_resolution(measured):
    """``PatchCloud.refine_keypoints`` renders a measured point's views through
    the surface each observation sees, only at the surface's own resolution."""
    _assert_follows_surfaces(measured, "refine_keypoints")


def test_localize_keypoints_follows_the_surfaces_at_their_resolution(measured):
    """``PatchCloud.localize_keypoints`` reads a measured point's sub-pixel
    step through the surface each observation sees, only at the surface's own
    resolution. Its gates are off, so every view of a point is kept and placed
    in both runs."""
    _assert_follows_surfaces(
        measured,
        "localize_keypoints",
        max_shift_px=1e9,
        min_relative_zncc=0.0,
        min_absolute_zncc=0.0,
        max_member_zncc_self_similarity_radius=0.0,
    )
