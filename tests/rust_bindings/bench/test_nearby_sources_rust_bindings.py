# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the matching sources of finding the tracks near a pixel:
``bench.nearby_points``, ``bench.nearby_cluster_tracks``,
``bench.guided_matches`` and ``bench.constellation_seeds``, with
``bench.NearbyTrackSources``.

The capture is the 17-image seoul_bull fixture the other bench tests use. A
point is deleted from the version and the query is made at one of its pixels,
the way the track-at-pixel harness holds a point out.
"""

from pathlib import Path

import numpy as np
import pytest

from sfmtool import bench
from sfmtool.fileio import MatchesFile
from sfmtool.patches import ImagePyramidSet
from sfmtool.progress import Event, Progress
from sfmtool.reconstruction import EditedReconstruction

from .test_bench_rust_bindings import (  # noqa: F401 (fixtures)
    sift_index,
    embedded,
    images,
    long_track_point,
)

ANCHOR_KEYS = {
    "source",
    "id",
    "position",
    "w",
    "views",
    "query_pixel",
    "distance_px",
    "n_views",
    "max_reproj_px",
    "max_ray_angle_deg",
    "depth",
}


@pytest.fixture(scope="module")
def pyramids(embedded, images):  # noqa: F811
    return ImagePyramidSet(embedded, images)


@pytest.fixture
def query(embedded, long_track_point):  # noqa: F811
    """The longest track held out: the version without it, and its first image
    and pixel."""
    record = EditedReconstruction(embedded).point(long_track_point)
    image = int(record["image_indexes"][0])
    pixel = tuple(float(v) for v in record["keypoints_xy"][0])
    edited = EditedReconstruction(embedded)
    edited.delete_point(long_track_point)
    return edited, image, pixel


def test_the_points_near_the_pixel_are_found_without_the_held_out_one(
    pyramids,
    query,
    long_track_point,  # noqa: F811
):
    edited, image, pixel = query
    found = bench.nearby_points(edited, pyramids, image, pixel)

    assert 0 < len(found) <= 8
    for a in found:
        assert set(a) == ANCHOR_KEYS
        assert a["source"] == "tracks"
        assert a["id"] != long_track_point
        assert a["views"][0][0] == image
        assert a["query_pixel"] == a["views"][0][1:]
        assert a["n_views"] == len(a["views"]) >= 2
        assert a["max_reproj_px"] <= 2.0
        assert a["distance_px"] <= 40.0
        assert a["depth"] > 0
        # The point is the reconstruction's own, a place or a bearing.
        record = edited.point(a["id"])
        assert np.allclose(a["position"], record["position"])
        assert a["w"] == record["w"]
    distances = [a["distance_px"] for a in found]
    assert distances == sorted(distances)

    # The options narrow it.
    few = bench.nearby_points(
        edited, pyramids, image, pixel, options={"max_points": 2, "radius_px": 40.0}
    )
    assert len(few) == min(2, len(found))
    with pytest.raises(ValueError, match="unknown option"):
        bench.nearby_points(edited, pyramids, image, pixel, options={"radius": 1.0})
    with pytest.raises(ValueError):
        bench.nearby_points(edited, pyramids, 99, pixel)


def sift_paths(embedded):  # noqa: F811
    from sfmtool.sift.file import get_sift_path_for_image

    workspace = Path(embedded.workspace_dir)
    return [str(get_sift_path_for_image(workspace / n)) for n in embedded.image_names]


@pytest.fixture(scope="module")
def sources(embedded, sift_index):  # noqa: F811
    forest, _ = sift_index
    matches = sorted(Path(embedded.workspace_dir).glob("matches/*.matches"))
    assert matches, "the fixture workspace holds a clusters .matches"
    return bench.NearbyTrackSources(
        EditedReconstruction(embedded),
        forest=forest,
        matches=MatchesFile(str(matches[0])),
        sift=sift_paths(embedded),
    )


def test_the_clusters_near_the_pixel_are_vetted_by_triangulation(
    pyramids, query, sources
):
    edited, image, pixel = query
    assert sources.has_clusters
    found = bench.nearby_cluster_tracks(edited, pyramids, sources, image, pixel)

    assert found, "the fixture's clusters reach the pixel"
    for a in found:
        assert set(a) == ANCHOR_KEYS
        assert a["source"] == "clusters"
        assert a["views"][0][0] == image
        assert a["query_pixel"] == a["views"][0][1:]
        assert len({v[0] for v in a["views"]}) == a["n_views"] >= 2
        assert a["max_reproj_px"] <= 2.0
        assert a["distance_px"] <= 48.0
    assert len({a["id"] for a in found}) == len(found)

    # The stricter policy builds from the reference and the kept members.
    kept = bench.nearby_cluster_tracks(
        edited, pyramids, sources, image, pixel, options={"members": "kept"}
    )
    assert all(a["source"] == "clusters" and a["max_reproj_px"] <= 2.0 for a in kept)
    with pytest.raises(ValueError, match="kept|any"):
        bench.nearby_cluster_tracks(
            edited, pyramids, sources, image, pixel, options={"members": "all"}
        )


def test_the_keypoints_near_the_pixel_are_matched_along_their_rays(
    pyramids, query, sources
):
    edited, image, pixel = query
    assert sources.has_guided
    found = bench.guided_matches(edited, pyramids, sources, image, pixel)

    assert found, "the keypoints near the pixel match elsewhere"
    for a in found:
        assert set(a) == ANCHOR_KEYS
        assert a["source"] == "guided"
        assert a["views"][0][0] == image
        assert a["query_pixel"] == a["views"][0][1:]
        assert len({v[0] for v in a["views"]}) == a["n_views"] >= 2
        assert a["max_reproj_px"] <= 2.0
        assert a["distance_px"] <= 24.0
    assert len(found) <= 8

    # Asking for three views leaves out the keypoints matched in one image.
    three = bench.guided_matches(
        edited, pyramids, sources, image, pixel, options={"min_views": 3}
    )
    assert [a for a in found if a["n_views"] >= 3] == three


def test_the_sources_can_read_their_keypoints_from_the_sift_files(
    embedded,  # noqa: F811
    pyramids,
    query,
    sources,
):
    edited, image, pixel = query
    from sfmtool.fileio import SiftFile

    paths = sift_paths(embedded)
    keypoints = []
    for path in paths:
        reader = SiftFile(path)
        xy, affine = reader.read_positions_and_shapes()
        reader.close()
        keypoints.append((np.asarray(xy, np.float32), np.asarray(affine, np.float32)))
    given = bench.NearbyTrackSources(
        EditedReconstruction(embedded), keypoints=keypoints, sift=paths
    )
    assert bench.guided_matches(
        edited, pyramids, given, image, pixel
    ) == bench.guided_matches(edited, pyramids, sources, image, pixel)
    with pytest.raises(ValueError, match="sift has 1 entries"):
        bench.NearbyTrackSources(EditedReconstruction(embedded), sift=paths[:1])


def test_the_constellation_carries_the_pixel_into_the_images_it_matches(
    pyramids, query, sources
):
    edited, image, pixel = query
    assert sources.has_constellation
    found = bench.constellation_seeds(edited, pyramids, sources, image, pixel)

    assert len(found) <= 1
    for a in found:
        assert set(a) == ANCHOR_KEYS
        assert a["source"] == "constellation"
        assert a["id"] is None
        assert a["views"][0] == [image, *pixel]
        assert a["query_pixel"] == list(pixel)
        assert a["distance_px"] == 0.0
        assert a["max_reproj_px"] <= 3.0

    # From the keypoints near the pixel as well: each extra candidate is named
    # by its keypoint's row and sits on it.
    wide = bench.constellation_seeds(
        edited,
        pyramids,
        sources,
        image,
        pixel,
        options={"at": "keypoints", "lateral_max": 4},
    )
    assert wide[: len(found)] == found
    for a in wide[len(found) :]:
        assert isinstance(a["id"], int)
        assert 1.0 < a["distance_px"] <= 24.0
    with pytest.raises(ValueError, match="pixel|keypoints"):
        bench.constellation_seeds(
            edited, pyramids, sources, image, pixel, options={"at": "nowhere"}
        )


def test_the_index_s_images_are_matched_to_the_reconstruction_s_by_name(
    embedded,  # noqa: F811
    sift_index,  # noqa: F811
    pyramids,
    query,
):
    """An index is matched to the reconstruction by image name, so one over as
    many images of other names is refused by each class that takes one."""
    edited, image, pixel = query
    forest, keypoints = sift_index
    renamed = EditedReconstruction(
        embedded.clone_with_changes(
            image_names=[f"other/{name}" for name in embedded.image_names]
        )
    )
    keypoints = [keypoints[i] for i in range(len(embedded.image_names))]
    nearby = bench.NearbyTrackSources(renamed, forest=forest, keypoints=keypoints)
    with pytest.raises(ValueError, match="forest"):
        bench.constellation_seeds(edited, pyramids, nearby, image, pixel)

    matches = sorted(Path(embedded.workspace_dir).glob("matches/*.matches"))
    at_pixel = bench.TrackAtPixelSources(
        renamed, forest, keypoints, MatchesFile(str(matches[0]))
    )
    with pytest.raises(ValueError, match="forest"):
        bench.build_track_at_pixel(edited, pyramids, at_pixel, image, pixel)


def test_a_source_without_its_input_finds_nothing(embedded, pyramids, query):  # noqa: F811
    edited, image, pixel = query
    empty = bench.NearbyTrackSources(EditedReconstruction(embedded))
    assert not empty.has_clusters
    assert not empty.has_guided
    assert not empty.has_constellation
    assert bench.nearby_cluster_tracks(edited, pyramids, empty, image, pixel) == []
    assert bench.guided_matches(edited, pyramids, empty, image, pixel) == []
    assert bench.constellation_seeds(edited, pyramids, empty, image, pixel) == []


def test_each_source_runs_under_the_callers_progress(pyramids, query, sources):
    edited, image, pixel = query
    events = []
    bench.guided_matches(
        edited,
        pyramids,
        sources,
        image,
        pixel,
        progress=Progress(on_event=events.append),
    )
    counted = [e for e in events if isinstance(e, Event.Count)]
    assert [e.unit for e in counted] == ["image"] * edited.image_count
    assert counted[-1].done == counted[-1].total == edited.image_count - 1

    stopped = Progress()
    stopped.cancel()
    with pytest.raises(InterruptedError):
        bench.nearby_points(edited, pyramids, image, pixel, progress=stopped)
    for source in (
        bench.nearby_cluster_tracks,
        bench.guided_matches,
        bench.constellation_seeds,
    ):
        with pytest.raises(InterruptedError):
            source(edited, pyramids, sources, image, pixel, progress=stopped)


def test_the_sift_reads_count_the_images_and_stop_when_cancelled(embedded):  # noqa: F811
    """`progress` counts the `.sift` files read, one per image, in increasing
    order up to every image, and a cancelled `progress` stops the reads with
    `InterruptedError`."""
    paths = sift_paths(embedded)
    events = []
    built = bench.NearbyTrackSources(
        EditedReconstruction(embedded),
        sift=paths,
        progress=Progress(on_event=events.append),
    )
    assert built.has_guided
    counts = [(e.done, e.total, e.unit) for e in events if isinstance(e, Event.Count)]
    assert counts[-1] == (len(paths), len(paths), "image")
    assert [c[0] for c in counts] == list(range(len(paths) + 1))

    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        bench.NearbyTrackSources(
            EditedReconstruction(embedded), sift=paths, progress=progress
        )
