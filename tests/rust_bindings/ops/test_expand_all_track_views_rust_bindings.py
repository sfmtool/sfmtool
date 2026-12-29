# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the op Expand All Track Views run by ``sfmtool.ops.run`` on a
reconstruction, which adds to each point's track an
observation in every image that sees the point's patch and that the track's
thresholds take in.

They run on six points of the seoul_bull ground truth and its photographs,
with one observation taken out of three of the tracks. The ground truth is
read in place and never written: a run on it is given the photographs, and such
a run builds no SIFT index.
"""

from pathlib import Path

import numpy as np
import pytest

from sfmtool.fileio import read_image_rgb
from sfmtool.ops import op_help, op_info, parse_op_text, run
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from sfmtool.workspace import WorkspaceCache
from tests.conftest import (
    SEOUL_BULL_DIR,
    SEOUL_BULL_GROUND_TRUTH,
    record_feature_tool,
    sift_index_path,
    with_shortened_tracks,
)

OP = "expand_all_track_views"

POINTS = 6

SKIP_REASONS = [
    "no_observations",
    "no_patch_frame",
    "search_refused",
    "evaluation_refused",
    "observation_turned_out",
    "no_bitmap",
    "commit_refused",
]


def expand_track_views(recon, images=None, *, params=None, progress=None):
    """The op run on ``recon``: the resulting reconstruction and the values."""
    done = run(
        OP, EditedReconstruction(recon), params, images=images, progress=progress
    )
    assert done.changed == (done.values["added"] > 0)
    return done.reconstruction.materialize()[0], done.values


def _shortened():
    return with_shortened_tracks(
        SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH)), POINTS
    )


@pytest.fixture(scope="module")
def shortened():
    """Six points, and the image taken out of each of the first three
    tracks."""
    return _shortened()


@pytest.fixture(scope="module")
def images(shortened):
    """The ground truth's photographs, one per image."""
    recon, _ = shortened
    return [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]


@pytest.fixture(scope="module")
def expanded(shortened, images):
    recon, _ = shortened
    return expand_track_views(recon, images)


def _observations(recon, point):
    """Each observation of ``point``: its image and its keypoint."""
    rows = np.flatnonzero(np.asarray(recon.track_point_indexes) == point)
    images = np.asarray(recon.track_image_indexes)[rows]
    keypoints = np.asarray(recon.keypoints_xy)[rows]
    return [(int(i), tuple(k.tolist())) for i, k in zip(images, keypoints)]


def test_a_run_adds_observations_and_reports_them(shortened, expanded):
    recon, removed = shortened
    out, report = expanded
    assert isinstance(out, SfmrReconstruction)
    assert out.point_count == recon.point_count == POINTS
    assert report["added"] >= 1
    assert out.observation_count == recon.observation_count + report["added"]

    regained = 0
    for point, status in enumerate(report["points"]):
        assert status["index"] == point
        outcome = status["outcome"]
        assert outcome["kind"] == "searched"
        before = _observations(recon, point)
        after = _observations(out, point)
        # No observation the point had is gone or moved.
        assert [o for o in after if o in before] == before
        gained = [image for image, _ in after if image not in dict(before)]
        assert gained == outcome["added_images"]
        assert outcome["added"] == len(gained) <= outcome["candidates"]
        assert len(after) == len(before) + len(gained)
        if point < len(removed):
            regained += removed[point] in gained
    # A shortened track gains back the image taken out of it where the
    # geometry admits it and the thresholds take it in; not every real track
    # does.
    assert regained >= 1


def test_the_reports_totals_are_the_sums_of_its_statuses(expanded):
    _, report = expanded
    assert set(report) == {
        "points",
        "searched",
        "expanded",
        "candidates",
        "added",
        "added_by_geometry",
        "added_by_sift_index",
        "added_by_both",
        "source_disagreements",
        "added_moved",
        "largest_move_px",
        "refused_at_edge",
        "added_sift_index_moved",
        "largest_sift_index_move_px",
        "sift_index_skipped",
        "skipped",
    }
    outcomes = [p["outcome"] for p in report["points"]]
    searched = [o for o in outcomes if o["kind"] == "searched"]
    assert report["searched"] == len(searched)
    assert report["expanded"] == sum(o["added"] > 0 for o in searched)
    assert report["candidates"] == sum(o["candidates"] for o in searched)
    assert report["added"] == sum(o["added"] for o in searched)
    assert report["added_moved"] == sum(o["added_moved"] for o in searched)
    assert report["largest_move_px"] == max(o["largest_move_px"] for o in searched)
    assert 0 < report["largest_move_px"] <= 6.0
    assert report["refused_at_edge"] == sum(o["refused_at_edge"] for o in searched)
    assert list(report["skipped"]) == SKIP_REASONS
    assert report["searched"] + sum(report["skipped"].values()) == POINTS


def test_a_run_moves_no_point_and_leaves_its_input_as_it_was(shortened, expanded):
    recon, _ = shortened
    out, _ = expanded
    np.testing.assert_array_equal(
        np.asarray(out.positions_xyzw), np.asarray(recon.positions_xyzw)
    )
    # A grown point's normal is written again from its patch frame, which
    # agrees with the stored one to rounding.
    np.testing.assert_allclose(
        np.asarray(out.normals), np.asarray(recon.normals), rtol=0, atol=1e-6
    )
    fresh, _ = _shortened()
    for column in ("track_image_indexes", "track_point_indexes", "keypoints_xy"):
        np.testing.assert_array_equal(
            np.asarray(getattr(recon, column)), np.asarray(getattr(fresh, column))
        )


def test_the_geometrys_bar_reaches_the_search(shortened, images, expanded):
    """``geometry.min_relative_zncc`` is the bar an image has to reach to be a
    candidate: none reaches the whole of a track's self-agreement here, and
    at a bar of zero every image that sees a patch is one."""
    recon, _ = shortened
    _, default = expanded
    out, at_one = expand_track_views(
        recon, images, params={"geometry": {"min_relative_zncc": 1.0}}
    )
    _, at_zero = expand_track_views(
        recon, images, params={"geometry": {"min_relative_zncc": 0}}
    )
    assert at_one["candidates"] < default["candidates"] < at_zero["candidates"]
    assert at_one["added"] == 0
    # With nothing added, the tracks are the input's.
    for column in ("track_image_indexes", "track_point_indexes", "keypoints_xy"):
        np.testing.assert_array_equal(
            np.asarray(getattr(out, column)), np.asarray(getattr(recon, column))
        )


def test_a_run_that_adds_nothing_merges_the_pending_edits(shortened, images):
    """On an input with pending edits, a deleted and a replaced point: the map
    leads each live index to the point's place in the merged reconstruction, and
    ``values["points"]`` goes by the indexes there."""
    edited = EditedReconstruction(shortened[0])
    edited.delete_point(0)
    replacement = edited.replace_point(3, edited.point(3))
    live = edited.live_indexes().tolist()
    assert live == [1, 2, 4, 5, replacement]
    params = {"geometry": {"min_relative_zncc": 1.0}}
    done = run(OP, edited, params, images=images)
    assert done.values["added"] == 0
    assert done.changed is True
    out = done.reconstruction
    assert out.base_point_count == 5
    assert out.live_indexes().tolist() == list(range(5))
    # The replacement takes the place of the point it replaced.
    assert [done.map.forward(i) for i in live] == [0, 1, 3, 4, 2]
    assert done.map.forward(0) is None and done.map.forward(3) is None
    assert [p["index"] for p in done.values["points"]] == list(range(5))


@pytest.mark.parametrize(
    "params",
    [None, {}, {"geometry": {}}, {"geometry": {"enabled": True}}],
    ids=["none", "empty", "empty_group", "switch_alone"],
)
def test_settings_left_out_are_the_defaults(shortened, images, expanded, params):
    recon, _ = shortened
    _, report = expand_track_views(recon, images, params=params)
    assert report == expanded[1]


@pytest.mark.parametrize(
    "params, error, says",
    [
        (
            {"geometry": {"enabled": False}, "sift_index": {"enabled": False}},
            ValueError,
            "`params.geometry.enabled`: no source of views is switched on",
        ),
        (
            {"geometry": {"min_relative_zncc": 1.5}},
            ValueError,
            "`params.geometry.min_relative_zncc`: 1.5 is outside the range",
        ),
        (
            {"geometry": {"min_relative_zncc": float("nan")}},
            ValueError,
            "`params.geometry.min_relative_zncc`: ",
        ),
        (
            {"geometry": {"enabled": "yes"}},
            ValueError,
            "`params.geometry.enabled`: expected",
        ),
        (
            {"geometry": {"radius": 2}},
            ValueError,
            "`params.geometry.radius`: unknown key; the keys here are "
            "`enabled`, `min_relative_zncc`, `min_relative_zncc_long_move`",
        ),
        (
            {"sift": {"enabled": True}},
            ValueError,
            "`params.sift`: unknown key; the keys here are `geometry`, `sift_index`",
        ),
        (3, ValueError, "`params`: expected"),
        ({"geometry": {"enabled": object()}}, TypeError, "`params.geometry.enabled`"),
    ],
)
def test_a_setting_it_does_not_take_is_refused_by_path(
    shortened, images, params, error, says
):
    recon, _ = shortened
    with pytest.raises(error) as raised:
        expand_track_views(recon, images, params=params)
    assert says in str(raised.value)


def test_a_run_it_cannot_do_is_refused(shortened, images):
    recon, _ = shortened
    with pytest.raises(ValueError, match="17 views, got 3"):
        expand_track_views(recon, images[:3])
    # The settings are refused before the photographs are read.
    with pytest.raises(ValueError, match="geometry.enabled"):
        expand_track_views(
            recon,
            [],
            params={"geometry": {"enabled": False}, "sift_index": {"enabled": False}},
        )


def test_the_progress_receives_the_stages_and_the_points(shortened, images):
    recon, _ = shortened
    events = []
    progress = Progress(on_event=events.append)
    expand_track_views(recon, images, progress=progress)
    entered = [e.phase for e in events if isinstance(e, Event.Enter)]
    assert entered == [
        "find the SIFT index",
        "decode images",
        "expand track views",
        "write back",
        "read regions",
    ]
    counts = [e for e in events if isinstance(e, Event.Count) and e.unit != "images"]
    assert {(c.total, c.unit) for c in counts} == {(POINTS, "points")}
    done = [c.done for c in counts]
    assert done == sorted(done) and done[-1] == POINTS


def test_a_cancelled_progress_stops_the_run(shortened, images):
    recon, _ = shortened
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        expand_track_views(recon, images, progress=progress)


def test_the_text_form_reads_the_settings_it_is_given():
    assert parse_op_text(OP, "") == {}
    assert parse_op_text(OP, " , ") == {}
    assert parse_op_text(OP, "geometry.min_relative_zncc=0.5") == {
        "geometry": {"min_relative_zncc": 0.5}
    }
    defaults = {
        "geometry": {
            "enabled": True,
            "min_relative_zncc": 0.7,
            "min_relative_zncc_long_move": 0.85,
        },
        "sift_index": {"enabled": True, "constellation_target": 50, "min_inliers": 8},
    }
    assert op_info(OP)["defaults"] == defaults
    assert (
        parse_op_text(
            OP,
            "geometry.enabled=on, geometry.min_relative_zncc=0.7, "
            "geometry.min_relative_zncc_long_move=0.85, sift_index.enabled=on, "
            "sift_index.constellation_target=50, sift_index.min_inliers=8",
        )
        == defaults
    )


@pytest.mark.parametrize(
    "text, says",
    [
        (
            "geometry.enabled=off,sift_index.enabled=off",
            "`geometry.enabled`: no source of views",
        ),
        ("sift_index.min_inliers=2", "`sift_index.min_inliers`: 2"),
        ("geometry.min_relative_zncc=2", "`geometry.min_relative_zncc`: 2"),
        ("geometry.min_relative_zncc=high", "`geometry.min_relative_zncc`: "),
        ("geometry.radius=2", "`geometry.radius`: unknown key"),
        ("min_relative_zncc=0.5", "`min_relative_zncc`: unknown key"),
        ("geometry.enabled", "`geometry.enabled`: no value"),
        (
            "geometry.enabled=on,geometry.enabled=on",
            "`geometry.enabled`: given twice",
        ),
    ],
)
def test_the_text_form_refuses_what_the_op_does_not_take(text, says):
    with pytest.raises(ValueError) as raised:
        parse_op_text(OP, text)
    assert says in str(raised.value)


def test_the_help_lists_every_setting_as_the_text_form_reads_it():
    text = op_help(OP)
    assert text.startswith("expand_all_track_views: Expand All Track Views\n")
    keys = [
        line.split("  ")[0]
        for line in text.splitlines()
        if line.startswith(("geometry.", "sift_index."))
    ]
    assert keys == [
        "geometry.enabled=on",
        "geometry.min_relative_zncc=0.7",
        "geometry.min_relative_zncc_long_move=0.85",
        "sift_index.enabled=on",
        "sift_index.constellation_target=50",
        "sift_index.min_inliers=8",
    ]
    # Each line is a pair the text form reads, and together they are the
    # defaults.
    assert parse_op_text(OP, ",".join(keys)) == op_info(OP)["defaults"]


# ---- The SIFT index as a source of views ------------------------------------


@pytest.fixture(scope="module")
def indexed(seoul_bull_workspace_once, tmp_path_factory):
    """Six points of a copy of the 17-image workspace with ``.sift`` files, as
    embedded patches with three tracks shortened, and the SIFT index of its
    images. The index is written here, at the path a run looks for it at, with
    its rows in the reverse of the images' order."""
    import json
    import shutil
    from pathlib import Path

    from sfmtool.fileio import SiftFile, read_sift_metadata, write_kdf
    from sfmtool.sift.file import get_sift_path_for_image
    from sfmtool.spatial import KdForest

    copy = tmp_path_factory.mktemp("expand_index")
    shutil.copytree(seoul_bull_workspace_once.parent, copy, dirs_exist_ok=True)
    solved = SfmrReconstruction.load(copy / seoul_bull_workspace_once.name)
    embedded = solved.to_embedded_patches(normal="mean_viewing", extent_value=5.0)
    recon, _ = with_shortened_tracks(embedded, POINTS, min_observations=4)
    workspace = Path(recon.workspace_dir)
    assert workspace.samefile(copy)
    names = list(reversed(recon.image_names))
    descriptors, positions, shapes, image_of, feature_of, hashes = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for index, name in enumerate(names):
        path = get_sift_path_for_image(workspace / name)
        reader = SiftFile(path)
        rows = np.asarray(reader.read_descriptors())
        xy, affine = reader.read_positions_and_shapes()
        reader.close()
        descriptors.append(rows)
        positions.append(np.asarray(xy, dtype=np.float32))
        shapes.append(np.asarray(affine, dtype=np.float32))
        image_of.append(np.full(len(rows), index, dtype=np.uint32))
        feature_of.append(np.arange(len(rows), dtype=np.uint32))
        content = read_sift_metadata(path)["content_hash"]["content_xxh128"]
        hashes.append(bytes.fromhex(content))
    config = json.loads((workspace / ".sfm-workspace.json").read_text())
    sources = {
        "workspace": {
            "absolute_path": str(workspace),
            "relative_path": ".",
            "contents": {
                "feature_tool": config["feature_tool"],
                "feature_type": config["feature_type"],
                "feature_options": json.dumps(config["feature_options"]),
                "feature_prefix_dir": config["feature_prefix_dir"],
            },
        },
        "image_names": names,
        "feature_tool_hashes": [bytes(16)] * len(names),
        "sift_content_hashes": hashes,
        "image_indexes": np.concatenate(image_of).tolist(),
        "image_feature_indexes": np.concatenate(feature_of).tolist(),
        "positions": np.vstack(positions),
        "affine_shapes": np.vstack(shapes),
    }
    forest = KdForest(np.vstack(descriptors), num_trees=4, leaf_size=16, seed=5)
    index = sift_index_path(recon)
    index.parent.mkdir()
    write_kdf(forest, str(index), sources=sources)
    return recon, index


def test_the_index_is_a_second_source_of_views(indexed):
    """A run finds the workspace's index of the reconstruction's images, asks
    it, counts what each source added, and adds no fewer observations than the
    geometry alone."""
    recon, _ = indexed
    edited = EditedReconstruction(recon)
    geometry = run(OP, edited, {"sift_index": {"enabled": False}})
    assert geometry.values["sift_index_skipped"] is None
    assert ", all from the geometry" in geometry.outcome
    assert "SIFT index" not in geometry.outcome

    both = run(OP, edited)
    values = both.values
    assert values["sift_index_skipped"] is None
    assert "from the SIFT index" in both.outcome
    by_source = (
        values["added_by_geometry"]
        + values["added_by_sift_index"]
        + values["added_by_both"]
    )
    assert by_source == values["added"] >= geometry.values["added"] > 0
    # The index finds views here: some added observation is one it proposed.
    assert values["added_by_sift_index"] + values["added_by_both"] > 0
    for key in (
        "added_by_geometry",
        "added_by_sift_index",
        "added_by_both",
        "source_disagreements",
    ):
        per_point = sum(
            p["outcome"][key]
            for p in values["points"]
            if p["outcome"]["kind"] == "searched"
        )
        assert per_point == values[key], key

    # The index alone: every added observation is the index's, and the run of
    # both adds no fewer.
    alone = run(OP, edited, {"geometry": {"enabled": False}})
    assert 0 < alone.values["added"] == alone.values["added_by_sift_index"]
    assert values["added"] >= alone.values["added"]
    assert ", all from the SIFT index; descriptor search: " in alone.outcome
    assert alone.values["added_sift_index_moved"] >= 1
    assert 0.5 <= alone.values["largest_sift_index_move_px"] <= 12.0


def test_a_run_given_photographs_builds_no_index_and_says_why(
    indexed, shortened, images
):
    """A run given its photographs reads no file of them, so it builds nothing. A
    workspace with no index of the images and images with no ``.sift`` file are
    each reported, and the run is the geometry's; with the geometry off it changes
    nothing. An index file beside the ``.sfmr`` is not looked at."""
    recon, index = indexed
    absent = "the SIFT index was not asked: "
    edited = EditedReconstruction(recon)
    beside = index.parent.parent / "seoul_bull-sift-index.kdf"
    index.rename(beside)
    try:
        geometry = run(OP, edited, {"sift_index": {"enabled": False}}, images=images)
        done = run(OP, edited, images=images)
        alone = run(OP, edited, {"geometry": {"enabled": False}}, images=images)
    finally:
        beside.rename(index)
    assert done.values["sift_index_skipped"] == "not_built"
    assert done.values["points"] == geometry.values["points"]
    says = "the workspace has no index of these images"
    assert f"; {absent}{says}; geometry search: " in done.outcome
    assert not alone.changed
    assert alone.values["candidates"] == 0
    assert "no source was asked" in alone.outcome
    # The run made no index.
    assert list(index.parent.iterdir()) == [index]

    featureless, _ = shortened
    done = run(OP, EditedReconstruction(featureless), images=images)
    assert done.values["sift_index_skipped"] == "no_features"
    says = "no image has a .sift file"
    assert f"; {absent}{says}; geometry search: " in done.outcome


def test_a_run_builds_the_features_and_the_index_it_reads(
    seoul_bull_ground_truth_sfmr,
):
    """In a workspace with neither, the first run extracts the features and builds
    the index before it decodes a photograph, each in a phase of its own, and the
    second finds both and gives the same. A run whose cache builds nothing writes
    no file and says why it has no index, and finds the index once it is there."""
    loaded = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    recon, _ = with_shortened_tracks(loaded, POINTS)

    def expand():
        entered = []

        def note(event):
            if isinstance(event, Event.Enter) and event.depth == 0:
                entered.append(event.phase)

        done = run(OP, EditedReconstruction(recon), progress=Progress(on_event=note))
        return entered, done.values

    finds_only = WorkspaceCache(recon.workspace_dir, build_missing=False)
    before = sorted(Path(recon.workspace_dir).rglob("*"))
    without = run(OP, EditedReconstruction(recon), cache=finds_only)
    assert without.values["sift_index_skipped"] == "no_features"
    assert sorted(Path(recon.workspace_dir).rglob("*")) == before

    finds = ["find the SIFT index"]
    builds = ["build SIFT features", "build SIFT index"]
    runs = ["decode images", "expand track views", "write back", "read regions"]
    entered, first = expand()
    assert entered == finds + builds + runs
    assert first["sift_index_skipped"] is None
    index = sift_index_path(recon)
    assert list(index.parent.glob("*.kdf")) == [index]
    entered, second = expand()
    assert entered == finds + runs
    assert second == first
    found = run(OP, EditedReconstruction(recon), cache=finds_only)
    assert found.values == first


def test_features_of_another_tool_are_a_failure(seoul_bull_ground_truth_sfmr):
    """A reconstruction that records ``colmap``, none of whose ``.sift`` files are
    there, fails the run, which writes nothing."""
    record_feature_tool(seoul_bull_ground_truth_sfmr, "colmap")
    recon = SfmrReconstruction.load(seoul_bull_ground_truth_sfmr)
    before = sorted(Path(recon.workspace_dir).rglob("*"))
    with pytest.raises(
        ValueError, match="feature tool 'colmap'.*Switch SIFT"
    ) as raised:
        run(OP, EditedReconstruction(recon))
    assert type(raised.value) is ValueError
    assert sorted(Path(recon.workspace_dir).rglob("*")) == before


def test_a_run_with_the_index_off_opens_no_index_file(indexed):
    """A file that is no ``.kdf`` fails a run that reads the index, and is not
    opened by a run whose settings switch the index off."""
    recon, index = indexed
    edited = EditedReconstruction(recon)
    kept = index.read_bytes()
    index.write_bytes(b"not an index")
    try:
        with pytest.raises(OSError, match=index.name):
            run(OP, edited)
        done = run(OP, edited, {"sift_index": {"enabled": False}})
    finally:
        index.write_bytes(kept)
    assert done.values["sift_index_skipped"] is None
