# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""What each xform writer does with the stored observation readings: the
writers that render read every observation again under their own options, the
ones that do not carry the rows, and a change of bitmap resolution or sampler
drops readings taken under the old one."""

import numpy as np

from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.xform import (
    AddPatchBitmapsTransform,
    DropPatchBitmapsTransform,
    FindPointsAtInfinityTransform,
    LocalizeKeypointsTransform,
    RefineKeypointsTransform,
)

OPTIONS = {
    "resolution": 24,
    "sampler": "per_view",
    "score_window": "gaussian_disk",
    "score_window_sigma": 0.6,
    "max_radius": 3,
    "flat_floor": 0.5,
    "noise": 2.0,
    "relative_tolerance": 0.05,
    "anisotropic_threshold": 1.5,
}


def _tagged(m: int, options=OPTIONS) -> dict:
    tag = np.arange(1, m + 1, dtype=np.float32)
    return {
        "zncc_self_similarity_ellipse_axes": np.stack([tag, tag / 2], axis=1),
        "zncc_self_similarity_ellipse_axes_is_at_least": np.zeros((m, 2), np.uint8),
        "zncc_self_similarity_ellipse_major_angle": np.full(m, 0.5, np.float32),
        "zncc_self_similarity_cos_view_angle": np.full(m, 0.75, np.float32),
        "zncc_self_similarity_tilt_angle": np.full(m, 1.0, np.float32),
        "zncc_self_similarity_zoom": np.tile(np.float32([0.25, 0.5]), (m, 1)),
        "plain_bitmap_zncc": (tag * 1e-4).astype(np.float32),
        "blur_matched_bitmap_zncc": (tag * 2e-4).astype(np.float32),
        "options": dict(options),
    }


def _embedded(workspace) -> SfmrReconstruction:
    return SfmrReconstruction.load(workspace).to_embedded_patches(
        normal="mean_viewing", extent_value=5.0
    )


def _measured(readings) -> np.ndarray:
    return ~np.isnan(readings["zncc_self_similarity_ellipse_axes"][:, 0])


def test_find_points_at_infinity_carries_rows_and_adds_unmeasured_ones(
    seoul_bull_workspace,
):
    original = SfmrReconstruction.load(seoul_bull_workspace)
    m = original.observation_count
    with_readings = original.clone_with_changes(observation_readings=_tagged(m))
    result = FindPointsAtInfinityTransform(0.1, 300.0, 2, max_features=1500).apply(
        with_readings
    )
    readings = result.observation_readings
    assert readings is not None
    assert len(readings["plain_bitmap_zncc"]) == result.observation_count
    assert result.observation_count > m
    # The input's rows are where they were, and the new ones are not measured.
    np.testing.assert_array_equal(
        readings["plain_bitmap_zncc"][:m], _tagged(m)["plain_bitmap_zncc"]
    )
    assert not _measured(readings)[m:].any()


def test_localize_keypoints_reads_every_observation_at_its_resolution(
    seoul_bull_workspace,
):
    recon = _embedded(seoul_bull_workspace)
    out = LocalizeKeypointsTransform(resolution=12).apply(recon)
    readings = out.observation_readings
    assert readings["options"]["resolution"] == 12
    assert readings["options"]["sampler"] == "per_view"
    assert _measured(readings).mean() > 0.9
    # No bitmap is stored, so there is nothing to score against.
    assert np.isnan(readings["plain_bitmap_zncc"]).all()


def test_refine_normals_reads_the_turned_points_again(seoul_bull_normals_refined):
    # The input has no readings column, so the run adds one: the observations
    # of each point it turned and rewrote are read at the value's patch
    # resolution, and every other row is not measured.
    recon, out = seoul_bull_normals_refined
    assert recon.observation_readings is None
    readings = out.observation_readings
    assert readings["options"]["resolution"] == 24
    assert readings["options"]["sampler"] == "per_view"
    point_of_row = np.asarray(out.track_point_indexes)
    # A point the run did not rewrite keeps its normal bit for bit.
    rewritten = (np.asarray(out.normals) != np.asarray(recon.normals)).any(axis=1)
    assert rewritten.any() and not rewritten.all()
    measured = _measured(readings)
    assert measured[rewritten[point_of_row]].mean() > 0.9
    assert not measured[~rewritten[point_of_row]].any()


def test_a_bitmap_resolution_or_sampler_change_drops_the_readings(
    seoul_bull_workspace,
):
    # Readings at R = 12, the bitmaps dropped, then added again at another
    # resolution or with another sampler: no row describes those renders.
    recon = _embedded(seoul_bull_workspace)
    refined = RefineKeypointsTransform(resolution=12, max_gn_steps=3).apply(recon)
    assert refined.observation_readings["options"]["resolution"] == 12
    dropped = DropPatchBitmapsTransform().apply(refined)
    assert dropped.observation_readings is not None

    at_8 = AddPatchBitmapsTransform(resolution=8).apply(dropped)
    assert at_8.patch_bitmap_resolution == 8
    assert at_8.observation_readings is None

    bilinear = AddPatchBitmapsTransform(resolution=12, sampler="bilinear").apply(
        dropped
    )
    assert bilinear.observation_readings is None

    # The same resolution and sampler, from the same references: the rows stay
    # as the records they are.
    same = AddPatchBitmapsTransform(resolution=12).apply(dropped)
    kept = same.observation_readings
    assert kept is not None
    np.testing.assert_array_equal(
        kept["zncc_self_similarity_ellipse_axes"],
        refined.observation_readings["zncc_self_similarity_ellipse_axes"],
    )

    # clone_with_changes(patch_bitmaps=...) at another resolution drops them.
    p = dropped.point_count
    other = dropped.clone_with_changes(
        patch_bitmaps=np.zeros((p, 8, 8, 4), dtype=np.uint8)
    )
    assert other.observation_readings is None


def test_replaced_tracks_with_a_moved_reference_clear_its_scores(
    seoul_bull_ground_truth_sfmr,
):
    # The tracks handed back (as a bundle adjustment's readback does) with one
    # point's reference on another observation: that point's scores were read
    # against another bitmap, so they are cleared; every other point's stand.
    base = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    m = base.observation_count
    recon = base.clone_with_changes(observation_readings=_tagged(m))
    pts = np.asarray(recon.track_point_indexes)
    imgs = np.asarray(recon.track_image_indexes)
    kxy = np.asarray(recon.keypoints_xy)
    counts = np.asarray(recon.observation_counts)
    refs = np.asarray(recon.reference_observations).copy()
    p = int(np.flatnonzero(counts >= 3)[0])
    refs[p] = 0 if refs[p] < 0 else (refs[p] + 1) % counts[p]
    out = recon.clone_with_changes(
        track_image_indexes=np.ascontiguousarray(imgs),
        track_feature_indexes=np.zeros(m, dtype=np.uint32),
        track_point_indexes=np.ascontiguousarray(pts),
        keypoints_xy=np.ascontiguousarray(kxy),
        reference_observations=refs.astype(np.int32),
    )
    got = out.observation_readings
    on_p = pts == p
    assert np.isnan(got["plain_bitmap_zncc"][on_p]).all()
    want = _tagged(m)["plain_bitmap_zncc"]
    np.testing.assert_array_equal(got["plain_bitmap_zncc"][~on_p], want[~on_p])
    np.testing.assert_array_equal(
        got["zncc_self_similarity_ellipse_axes"],
        _tagged(m)["zncc_self_similarity_ellipse_axes"],
    )


def _with_measured_surface(recon, measured, centre_unseen, half_unseen):
    """``recon`` with a patch surface at 24: the points ``measured`` on the
    plane ``h = 0.1·s``, the reference observation of each point in
    ``centre_unseen`` not seeing the four centre texels, and the observation
    ``half_unseen`` not seeing the right half of its point's patch; every
    other point unmeasured."""
    r = 24

    def encode_patch_height(h):
        # The format's encoder: the count of code midpoints below |h|.
        k = np.arange(127)
        return int(np.sign(h)) * int(np.sum(2 * k * k + 66 * k + 33 < 40386 * abs(h)))

    n, m = recon.point_count, recon.observation_count
    s = (2 * np.arange(r) + 1) / r - 1
    plane = np.array([encode_patch_height(0.1 * v) for v in s], dtype=np.int8)
    codes = np.zeros((n, r, r), np.int8)
    status = np.zeros(n, np.uint8)
    codes[measured] = np.tile(plane, (r, 1))
    status[measured] = 1
    bits = np.ones((m, r * r), bool)
    offsets = np.concatenate([[0], np.cumsum(recon.observation_counts)]).astype(
        np.int64
    )
    references = np.asarray(recon.reference_observations)
    for p in centre_unseen:
        j = offsets[p] + references[p]
        for y, x in [(11, 11), (11, 12), (12, 11), (12, 12)]:
            bits[j, y * r + x] = False
    if half_unseen >= 0:
        row = bits[half_unseen].reshape(r, r)
        row[:, r // 2 :] = False
        bits[half_unseen] = row.reshape(-1)
    packed = np.packbits(bits, axis=1, bitorder="little")
    return recon.clone_with_changes(
        patch_height_codes_y_x=codes,
        patch_visibility_y_x_bits=packed,
        patch_surface_status=status,
    )


def test_a_measured_points_readings_follow_its_surface_and_its_bits(
    seoul_bull_ground_truth_sfmr,
):
    """Through the extension: a measured point's observations are read on
    their tiles through its surface, so an observation that sees only half
    the patch reads otherwise than the same observation seeing all of it,
    while every unmeasured point reads as it does without a surface;
    ``--refine-normals`` with the grown plane leaves a measured point its
    flat square; and a refit keeps the colour a measured point had when its
    reference does not see its centre, instead of storing black."""
    from sfmtool.bench import refit_points
    from sfmtool.patches import ImagePyramidSet
    from sfmtool.xform import OpTransform

    recon = AddPatchBitmapsTransform().apply(
        SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    )
    counts = np.asarray(recon.observation_counts)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    references = np.asarray(recon.reference_observations)
    candidates = [
        p for p in range(recon.point_count) if counts[p] >= 4 and references[p] >= 0
    ]
    measured = candidates[:12]
    centre_unseen = measured[:6]
    p = measured[6]
    half_unseen = int(offsets[p]) + (1 if references[p] == 0 else 0)
    flat = _with_measured_surface(recon, [], [], -1)
    surfaced = _with_measured_surface(recon, measured, centre_unseen, half_unseen)
    whole = _with_measured_surface(recon, measured, centre_unseen, -1)

    images = ImagePyramidSet.read(recon)
    read = lambda r: r.patches.read_observations(r, images)  # noqa: E731
    plain = read(recon)
    for key in ("zncc_self_similarity_ellipse_axes", "plain_bitmap_zncc"):
        np.testing.assert_array_equal(read(flat)[key], plain[key])
    got, seen_whole = read(surfaced), read(whole)
    rows = np.zeros(recon.observation_count, bool)
    for q in measured:
        rows[offsets[q] : offsets[q + 1]] = True
    zoom = "zncc_self_similarity_zoom"
    np.testing.assert_array_equal(got[zoom][~rows], plain[zoom][~rows])
    assert not np.array_equal(got[zoom][rows], plain[zoom][rows])
    # Half the patch unseen: another sample set, so other readings.
    assert (
        got["plain_bitmap_zncc"][half_unseen]
        != seen_whole["plain_bitmap_zncc"][half_unseen]
    )
    axes = "zncc_self_similarity_ellipse_axes"
    np.testing.assert_array_equal(
        np.delete(got[axes], half_unseen, 0),
        np.delete(seen_whole[axes], half_unseen, 0),
    )

    # ``--refine-normals`` with the grown plane measures no surface, so each
    # measured point it answers for comes back unmeasured, its bitmap the flat
    # square's, whose centre carries colour.
    turned = OpTransform("refine_all_normals", "grown_plane_normal", "normal").apply(
        surfaced
    )
    status = np.asarray(turned.patch_surface_status)
    for q in centre_unseen:
        assert status[q] == 0
        assert np.asarray(turned.patch_bitmaps)[q, 12, 12, 3] > 0

    # A refit keeps a measured surface, and the colour a measured point had
    # when its reference does not see its centre, instead of storing black.
    # A refit moves each point's frame, and its visibility bits are carried
    # into the moved frame, so the centre texel of a point whose frame moved
    # far enough may now be one its reference sees; the points whose
    # reference still does not see it keep their colour.
    refit, _ = refit_points(surfaced, images)
    colors, expected = np.asarray(refit.colors), np.asarray(surfaced.colors)
    status = np.asarray(refit.patch_surface_status)
    seen = np.unpackbits(
        np.asarray(refit.patch_visibility_y_x_bits), axis=1, bitorder="little"
    )
    refit_references = np.asarray(refit.reference_observations)
    still_unseen = [
        q
        for q in centre_unseen
        if not seen[offsets[q] + refit_references[q], 12 * 24 + 12]
    ]
    # Five of the six stay unseen; a floor of four catches the loss of two.
    assert len(still_unseen) >= 4, still_unseen
    for q in centre_unseen:
        assert status[q] == 1
    for q in still_unseen:
        assert np.asarray(refit.patch_bitmaps)[q, 12, 12, 3] == 0
        assert tuple(colors[q]) != (0, 0, 0)
        np.testing.assert_array_equal(colors[q], expected[q])
