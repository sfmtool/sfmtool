# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``EditedReconstruction.add_image_to_tracks``.

The seoul_bull ground truth with one image's observations taken out: at the
image's ground-truth pose the operation should find the tracks it was in again,
at the keypoints it had.
"""

from pathlib import Path

import numpy as np
import pytest

from sfmtool.fileio import read_image_rgb
from sfmtool.patches import ImagePyramidSet
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction

GROUND_TRUTH = (
    Path(__file__).parents[3]
    / "test-data"
    / "images"
    / "seoul_bull_sculpture"
    / "seoul_bull_sculpture_ground_truth_v01.sfmr"
)
IMAGE = 3


@pytest.fixture(scope="module")
def ground_truth():
    return SfmrReconstruction.load(GROUND_TRUTH)


@pytest.fixture(scope="module")
def pyramids(ground_truth):
    images = [
        read_image_rgb(GROUND_TRUTH.parent / name) for name in ground_truth.image_names
    ]
    return ImagePyramidSet(ground_truth, images)


@pytest.fixture(scope="module")
def without_image(ground_truth):
    """The ground truth with IMAGE's observations removed, and what they were."""
    pts = np.asarray(ground_truth.track_point_indexes)
    imgs = np.asarray(ground_truth.track_image_indexes)
    kps = np.asarray(ground_truth.keypoints_xy)
    remaining = np.bincount(pts[imgs != IMAGE], minlength=ground_truth.point_count)
    # Only points that keep two observations, so none has to be dropped and
    # every point index stays the same.
    removable = (imgs == IMAGE) & (remaining[pts] >= 2)
    keep = ~removable
    recon = ground_truth.clone_with_changes(
        track_image_indexes=np.ascontiguousarray(imgs[keep], dtype=np.uint32),
        track_feature_indexes=np.zeros(int(keep.sum()), np.uint32),
        track_point_indexes=np.ascontiguousarray(pts[keep], dtype=np.uint32),
        keypoints_xy=np.ascontiguousarray(kps[keep], dtype=np.float32),
    )
    removed = {int(p): kps[row] for row, p in enumerate(pts) if removable[row]}
    return recon, removed


def test_removed_observations_are_found_again(without_image, pyramids):
    recon, removed = without_image
    edited = EditedReconstruction(recon)
    nxt, report = edited.add_image_to_tracks(
        IMAGE, pyramids, rule="fixed", min_zncc=0.7
    )

    cands = report["candidates"]
    assert len(cands["point"]) == len(cands["zncc"]) == len(cands["refusal"])
    assert cands["keypoint"].shape == (len(cands["point"]), 2)
    assert report["accepted"] == int(np.sum(cands["accepted"]))
    assert (
        report["observations_after"]
        == report["observations_before"] + report["accepted"]
    )
    assert nxt.point_count == recon.point_count

    found = {
        int(p): cands["keypoint"][k]
        for k, p in enumerate(cands["point"])
        if cands["accepted"][k] and int(p) in removed
    }
    # Every point here is at -1, so the reference-view rule picks each
    # template. With its default parameters 67 of the 85 removed observations
    # are found, with or without the step on a radius read at the cap (66
    # when the angle was added to the radius in quadrature);
    # with no angle factor (angle_weight 0) the rule picks other templates on
    # a few points and 68 are. The measurement that set those parameters
    # (specs/core/patch/reference-view.md, "How the values were measured")
    # found the angle factor better on the hand picks and on the ground
    # truths, so the bar stays at 75% rather than the 80% the rule of gates
    # cleared.
    assert len(found) >= 0.75 * len(removed)
    errors = [float(np.hypot(*(found[p] - removed[p]))) for p in found]
    assert np.median(errors) < 0.5


def test_existing_observations_are_untouched(without_image, pyramids):
    recon, _ = without_image
    nxt, report = EditedReconstruction(recon).add_image_to_tracks(IMAGE, pyramids)
    before, _, _ = EditedReconstruction(recon).materialize()
    after, _, _ = nxt.materialize()
    assert np.array_equal(after.positions, before.positions)
    old = np.asarray(before.track_image_indexes) != IMAGE
    new = np.asarray(after.track_image_indexes) != IMAGE
    assert np.array_equal(
        np.asarray(after.keypoints_xy)[new], np.asarray(before.keypoints_xy)[old]
    )
    assert int(np.sum(~new)) - int(np.sum(~old)) == report["accepted"]


def test_candidates_report_the_template_and_the_reference(without_image, pyramids):
    """Each candidate says what the image was aligned to and which of its
    references is the reference observation, whose own score against a
    template rendered from it is 1."""
    recon, _ = without_image
    _, report = EditedReconstruction(recon).add_image_to_tracks(IMAGE, pyramids)
    cands = report["candidates"]
    n = len(cands["point"])
    assert len(cands["template"]) == n
    assert cands["reference_observation"].shape == (n,)
    assert cands["reference_observation"].dtype == np.int64
    assert len(cands["reference_zncc"]) == n
    kinds = {"stored_bitmap", "reference_observation", None}
    seen_reference = False
    for k in range(n):
        template = cands["template"][k]
        assert template in kinds
        refs, scores = cands["references"][k], cands["reference_zncc"][k]
        assert len(scores) in (0, len(refs))
        r = int(cands["reference_observation"][k])
        assert -1 <= r < max(len(refs), 1)
        if template == "reference_observation" and r >= 0 and scores:
            assert scores[r] == 1.0
            seen_reference = True
    assert seen_reference


def test_every_rule_and_gate_is_accepted(without_image, pyramids):
    edited = EditedReconstruction(without_image[0])
    for kwargs in [
        dict(rule="track_basis", basis="median_minus_mad", basis_k=3.0),
        dict(rule="track_basis", basis="fraction_of_median", pair_statistic="max"),
        dict(rule="pooled_basis", basis="min"),
        dict(rule="pooled_or_track", track_basis="min", ascend_on_edge=True),
        dict(position_gate="image_mad", position_k=3.0),
        dict(position_gate="max_px", position_max_px=2.0),
        dict(subpixel=False, max_zncc_self_similarity_radius=0.0),
        dict(max_zncc_self_similarity_radius=2.0),
    ]:
        _, report = edited.add_image_to_tracks(IMAGE, pyramids, **kwargs)
        assert report["accepted"] >= 0
        assert set(report["refusal_counts"]) <= {
            "no_patch",
            "not_in_frame",
            "grazing",
            "back_facing",
            "too_few_references",
            "no_reference_view",
            "unlocalizable",
            "no_peak",
            "peak_at_edge",
            "unscorable",
            "below_floor",
            "below_bar",
            "too_far",
            "shared_keypoint",
        }


def test_the_default_pooled_bar_is_two_scaled_deviations(without_image, pyramids):
    """The default pooled bar is the median minus two scaled MADs: the same
    bar as ``basis_k=2`` and, where the references spread at all, higher than
    ``basis_k=3``."""
    edited = EditedReconstruction(without_image[0])
    _, default = edited.add_image_to_tracks(IMAGE, pyramids)
    _, two = edited.add_image_to_tracks(IMAGE, pyramids, basis_k=2.0)
    _, three = edited.add_image_to_tracks(IMAGE, pyramids, basis_k=3.0)
    assert default["pooled_bar"] is not None
    assert default["pooled_bar"] == two["pooled_bar"]
    assert default["pooled_bar"] >= three["pooled_bar"]


def test_the_self_similarity_gate_refuses_what_is_over_its_bar(without_image, pyramids):
    """Every searched candidate reports its core's ZNCC self-similarity radius,
    and a bar refuses as ``unlocalizable`` exactly the candidates over it: the
    default, ``2.5``, as well as a bar the caller sets. ``0`` refuses none."""
    edited = EditedReconstruction(without_image[0])
    _, off = edited.add_image_to_tracks(
        IMAGE, pyramids, max_zncc_self_similarity_radius=0.0
    )
    radius = np.asarray(off["candidates"]["zncc_self_similarity_radius"])
    refusal = off["candidates"]["refusal"]
    assert "unlocalizable" not in off["refusal_counts"]
    searched = np.isfinite(radius)
    assert searched.any()
    assert np.all((radius[searched] >= 0.0) & (radius[searched] <= 3.0))

    for bar, kwargs in [
        (2.5, {}),
        (1.0, {"max_zncc_self_similarity_radius": 1.0}),
    ]:
        _, gated = edited.add_image_to_tracks(IMAGE, pyramids, **kwargs)
        g_refusal = gated["candidates"]["refusal"]
        for k in range(len(refusal)):
            if not searched[k]:
                continue
            if radius[k] > bar:
                assert g_refusal[k] == "unlocalizable"
            else:
                assert g_refusal[k] != "unlocalizable"
        assert gated["refusal_counts"].get("unlocalizable", 0) == int(
            np.sum(radius[searched] > bar)
        )


def test_bad_arguments_raise(without_image, pyramids):
    edited = EditedReconstruction(without_image[0])
    with pytest.raises(ValueError, match="rule must be"):
        edited.add_image_to_tracks(IMAGE, pyramids, rule="loose")
    with pytest.raises(ValueError, match="basis must be"):
        edited.add_image_to_tracks(IMAGE, pyramids, basis="mean")
    with pytest.raises(ValueError, match="not one of"):
        edited.add_image_to_tracks(99, pyramids)


# --- Through a measured patch surface ---------------------------------------

# The columns of a candidate that measure the new view, rather than judge it:
# the pooled bar and the position bound are read over every candidate, so a
# verdict can move with another point's numbers.
MEASURED_COLUMNS = [
    "search_keypoint",
    "keypoint",
    "peak_zncc",
    "zncc",
    "reference_zncc",
    "reference_pair_zncc",
    "pair_zncc",
]


@pytest.fixture(scope="module")
def surfaced():
    """The seoul_bull v02 ground truth with stored bitmaps, in patch surfaces,
    with the surfaces of most of six points IMAGE observes measured by the
    masked-plane normal, and with IMAGE's observations removed from every
    point that keeps two others and whose reference observation it is not;
    the measured points and the photographs."""
    from tests.conftest import refine_all_normals

    path = GROUND_TRUTH.parent / "seoul_bull_sculpture_ground_truth_v02.sfmr"
    recon = SfmrReconstruction.load(path)
    images = [read_image_rgb(path.parent / name) for name in recon.image_names]
    bitmaps, references = recon.patches.render_bitmaps(recon, images)
    recon = recon.clone_with_changes(
        patch_bitmaps=bitmaps, reference_observations=references
    ).to_patch_surfaces()

    pts = np.asarray(recon.track_point_indexes)
    imgs = np.asarray(recon.track_image_indexes)
    refs = np.asarray(recon.reference_observations).astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(recon.observation_counts)])
    remaining = np.bincount(pts[imgs != IMAGE], minlength=recon.point_count)
    row_in_track = np.arange(len(pts)) - offsets[pts]
    removable = (imgs == IMAGE) & (remaining[pts] >= 2) & (refs[pts] != row_in_track)
    tried = sorted({int(p) for p in pts[removable]})[:6]
    recon, report = refine_all_normals(
        recon, images, normal="masked_plane_normal", point_indexes=tried
    )
    status = np.asarray(recon.patch_surface_status)
    measured = [p for p in tried if status[p]]
    assert len(measured) == report["measured_surfaces"] == status.sum() >= 4

    keep = ~removable
    new_refs = refs.copy()
    for row in np.nonzero(removable)[0]:
        p = pts[row]
        if row - offsets[p] < refs[p]:
            new_refs[p] -= 1
    readings = recon.observation_readings
    held = recon.clone_with_changes(
        track_image_indexes=np.ascontiguousarray(imgs[keep], dtype=np.uint32),
        track_feature_indexes=np.zeros(int(keep.sum()), np.uint32),
        track_point_indexes=np.ascontiguousarray(pts[keep], dtype=np.uint32),
        keypoints_xy=np.ascontiguousarray(
            np.asarray(recon.keypoints_xy)[keep], dtype=np.float32
        ),
        reference_observations=new_refs.astype(np.int32),
        observation_readings={
            k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(pts) else v)
            for k, v in readings.items()
        },
        patch_height_codes_y_x=recon.patch_height_codes_y_x,
        patch_surface_status=recon.patch_surface_status,
        patch_visibility_y_x_bits=np.ascontiguousarray(
            np.asarray(recon.patch_visibility_y_x_bits)[keep]
        ),
    )
    return held, measured, ImagePyramidSet(held, images)


def _candidates(recon, pyramids, template):
    _, report = EditedReconstruction(recon).add_image_to_tracks(
        IMAGE, pyramids, template=template
    )
    cands = report["candidates"]
    return {
        int(p): {c: cands[c][k] for c in MEASURED_COLUMNS}
        for k, p in enumerate(cands["point"])
    }


def _same(a, b):
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return bool(np.all((np.asarray(a) == np.asarray(b)) | (np.isnan(a) & np.isnan(b))))


@pytest.mark.parametrize("template", ["rendered", "stored_bitmap"])
def test_a_measured_point_is_added_through_its_surface(surfaced, template):
    """Under either template, a measured point's new view is placed and scored
    through its surface, so some of its candidates' numbers differ from those
    with the surfaces dropped (each measured point's bitmap rendered again on
    its flat square), while every unmeasured point's are the same,
    number for number."""
    recon, measured, pyramids = surfaced
    flat, _ = recon.drop_patch_surfaces(pyramids)
    through = _candidates(recon, pyramids, template)
    plain = _candidates(flat, pyramids, template)
    assert through.keys() == plain.keys()
    assert all(p in through for p in measured)
    assert any(
        not _same(through[p]["keypoint"], plain[p]["keypoint"]) for p in measured
    )
    unmeasured = [p for p in through if p not in measured]
    assert unmeasured
    for p in unmeasured:
        for c in MEASURED_COLUMNS:
            assert _same(through[p][c], plain[p][c]), (p, c)


def test_a_measured_point_s_colourless_bitmap_texels_take_no_part(surfaced):
    """Under the stored-bitmap template, a measured point's bitmap texels with
    alpha 0 (excluded, or unseen by its reference) carry no colour: whatever
    their colour bytes hold, its candidate's numbers are the same."""
    recon, measured, pyramids = surfaced
    bitmaps = np.asarray(recon.patch_bitmaps).copy()
    colourless = bitmaps[measured, :, :, 3] == 0
    assert colourless.any()
    painted = bitmaps.copy()
    block = painted[measured]
    block[..., :3][colourless] = 255
    painted[measured] = block
    repainted = recon.clone_with_changes(patch_bitmaps=painted)
    before = _candidates(recon, pyramids, "stored_bitmap")
    after = _candidates(repainted, pyramids, "stored_bitmap")
    for p in measured:
        for c in MEASURED_COLUMNS:
            assert _same(before[p][c], after[p][c]), (p, c)


def test_an_unmeasured_point_s_colourless_bitmap_texels_take_no_part(surfaced):
    """Under the stored-bitmap template, an unmeasured point's bitmap texels
    with alpha 0 carry no colour either: with a block of texels at alpha 0,
    its candidate's numbers are the same whether their colour bytes are 0 or
    not, and differ from those with the block's alpha left as it was."""
    recon, measured, pyramids = surfaced
    base = _candidates(recon, pyramids, "stored_bitmap")
    chosen = [p for p in base if p not in measured][:4]
    assert len(chosen) == 4
    bitmaps = np.asarray(recon.patch_bitmaps).copy()
    r = bitmaps.shape[1]
    block = (slice(None), slice(r // 2 - 3, r // 2 + 3), slice(1, 7))
    zeroed = bitmaps.copy()
    hole = zeroed[chosen]
    hole[block] = 0
    zeroed[chosen] = hole
    painted = zeroed.copy()
    hole = painted[chosen]
    hole[block + (slice(0, 3),)] = 255
    painted[chosen] = hole
    with_zeros = _candidates(
        recon.clone_with_changes(patch_bitmaps=zeroed), pyramids, "stored_bitmap"
    )
    with_paint = _candidates(
        recon.clone_with_changes(patch_bitmaps=painted), pyramids, "stored_bitmap"
    )
    for p in chosen:
        for c in MEASURED_COLUMNS:
            assert _same(with_zeros[p][c], with_paint[p][c]), (p, c)
    assert any(
        not _same(with_zeros[p]["keypoint"], base[p]["keypoint"]) for p in chosen
    )
