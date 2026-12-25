# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the constellation query bindings on both forest classes.

One real SIFT extraction from the included Seoul Bull image gives the corpus a
second "image": the same descriptors under a known affine warp. Localizing a
patch of the first image must therefore find the second, recover that warp, and
give the same answer whether the forest is resident or file-backed.
"""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.spatial import (
    KdForest,
    LazyKdForest,
    radius_for_feature_count,
)
from sfmtool.cli import main
from sfmtool.sift.file import get_sift_path_for_image
from sfmtool.fileio import SiftFile, write_kdf
from sfmtool.progress import Event, Progress
from tests.conftest import cancel_as_called

# The warp planted between image 0 and image 1, as a 2x3 row-major affine.
_WARP = np.array([[0.95, -0.2, 60.0], [0.2, 0.95, -25.0]], dtype=np.float64)
_KNOBS = {"k": 16, "max_leaf_checks": 256, "iterations": 400, "min_inliers": 6}


def _warp(positions: np.ndarray) -> np.ndarray:
    """Apply `_WARP` to an (N, 2) array of positions."""
    return (positions @ _WARP[:, :2].T + _WARP[:, 2]).astype(np.float32)


@pytest.fixture(scope="module")
def duplicated_capture(tmp_path_factory):
    """A two-image corpus, a `.kdf` over it, and the query image's `.sift`.

    Image 1 holds image 0's descriptors at warped positions, so every feature of
    a patch in image 0 has exactly one correct correspondence in image 1 and the
    fit has a right answer to find.
    """
    import shutil

    from tests.conftest import TEST_DATA_DIR

    workspace = tmp_path_factory.mktemp("constellation")
    image = workspace / "seoul_bull.jpg"
    shutil.copy(
        TEST_DATA_DIR
        / "images"
        / "seoul_bull_sculpture"
        / "seoul_bull_sculpture_01.jpg",
        image,
    )
    runner = CliRunner()
    result = runner.invoke(
        main, ["ws", "init", "--feature-tool", "sfmtool", str(workspace)]
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(main, ["sift", "--extract", str(image)])
    assert result.exit_code == 0, result.output

    sift_path = get_sift_path_for_image(image)
    reader = SiftFile(sift_path)
    descriptors = np.asarray(reader.read_descriptors())
    positions, affine_shapes = reader.read_positions_and_shapes()
    reader.close()
    positions = np.asarray(positions, dtype=np.float32)
    affine_shapes = np.asarray(affine_shapes, dtype=np.float32)
    n = len(descriptors)
    assert n > 50, "the fixture image should yield a usable number of features"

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
        "image_names": ["seoul_bull.jpg", "warped.jpg"],
        "feature_tool_hashes": [bytes(16), bytes(16)],
        "sift_content_hashes": [bytes(16), bytes([1]) * 16],
        "image_indexes": [0] * n + [1] * n,
        "image_feature_indexes": list(range(n)) * 2,
        "positions": np.vstack([positions, _warp(positions)]),
        "affine_shapes": np.vstack([affine_shapes, affine_shapes]),
    }
    forest = KdForest(
        np.vstack([descriptors, descriptors]), num_trees=4, leaf_size=16, seed=5
    )
    path = workspace / "capture.kdf"
    write_kdf(forest, str(path), descriptor_block_bytes=4096, sources=sources)
    return {
        "forest": forest,
        "lazy": LazyKdForest(str(path)),
        "path": path,
        "sift_path": sift_path,
        "sources": sources,
        "positions": positions,
        "workspace": workspace,
        "count": n,
    }


def _patch(capture, wanted=12):
    """A centre and radius holding at least `wanted` features of image 0."""
    positions = capture["positions"]
    centre = positions[len(positions) // 2]
    for radius in (30.0, 60.0, 120.0, 240.0, 480.0):
        inside = np.flatnonzero(np.hypot(*(positions - centre).T) <= radius)
        if len(inside) >= wanted:
            return centre, radius, inside
    raise AssertionError("no radius held enough features")


def _same(a, b):
    """Whether two constellation match lists are equal, arrays included."""
    if len(a) != len(b):
        return False
    for left, right in zip(a, b):
        if left["image_index"] != right["image_index"]:
            return False
        if left["inliers"] != right["inliers"]:
            return False
        if left["correspondences"] != right["correspondences"]:
            return False
        if not np.array_equal(left["affine"], right["affine"]):
            return False
        for key, value in left["inlier_correspondences"].items():
            if not np.array_equal(value, right["inlier_correspondences"][key]):
                return False
    return True


def test_the_dict_surface_names_the_rust_fields(duplicated_capture):
    """A localized patch reports the planted image, its warp and its inliers."""
    centre, radius, inside = _patch(duplicated_capture)
    found = duplicated_capture["lazy"].constellation_at_pixel(
        str(duplicated_capture["sift_path"]),
        (float(centre[0]), float(centre[1])),
        radius,
        image_index=0,
        **_KNOBS,
    )
    assert set(found) == {"feature_rows", "feature_ids", "matches"}
    # The query image is indexed first, so its `.sift` rows are its corpus IDs.
    assert np.array_equal(found["feature_rows"], inside.astype(np.uint32))
    assert np.array_equal(found["feature_ids"], inside.astype(np.uint32))

    matches = found["matches"]
    assert matches, "the warped image was not found"
    best = matches[0]
    assert set(best) == {
        "image_index",
        "affine",
        "inliers",
        "correspondences",
        "inlier_correspondences",
    }
    assert best["image_index"] == 1
    assert best["affine"].shape == (2, 3)
    np.testing.assert_allclose(best["affine"], _WARP, atol=1e-2)
    assert best["inliers"] >= len(inside) // 2
    assert best["inliers"] <= best["correspondences"]
    assert all(m["image_index"] != 0 for m in matches), "the query image matched itself"

    columns = best["inlier_correspondences"]
    assert set(columns) == {"query_index", "feature_id", "position", "affine_shape"}
    assert columns["query_index"].shape == (best["inliers"],)
    assert columns["position"].shape == (best["inliers"], 2)
    assert columns["affine_shape"].shape == (best["inliers"], 2, 2)
    # Every inlier is a feature of image 1, and its reported position is where
    # the `.sift` geometry says that feature sits.
    assert np.all(columns["feature_id"] >= duplicated_capture["count"])
    rows = columns["feature_id"] - duplicated_capture["count"]
    np.testing.assert_allclose(
        columns["position"],
        _warp(duplicated_capture["positions"])[rows],
        atol=1e-3,
    )


def test_the_two_forests_answer_identically(duplicated_capture):
    """The resident and file-backed paths are the same query, so the same answer."""
    centre, radius, inside = _patch(duplicated_capture)
    lazy = duplicated_capture["lazy"].constellation_at_pixel(
        str(duplicated_capture["sift_path"]),
        (float(centre[0]), float(centre[1])),
        radius,
        image_index=0,
        **_KNOBS,
    )
    eager = duplicated_capture["forest"].constellation_at_pixel(
        str(duplicated_capture["sift_path"]),
        (float(centre[0]), float(centre[1])),
        radius,
        duplicated_capture["sources"],
        image_index=0,
        **_KNOBS,
    )
    assert np.array_equal(eager["feature_rows"], lazy["feature_rows"])
    assert np.array_equal(eager["feature_ids"], lazy["feature_ids"])
    assert _same(eager["matches"], lazy["matches"])

    # The primitive underneath agrees too, whether it is handed IDs or vectors.
    # `constellation_at_pixel` passes its own centre into the constellation, so
    # these have to be handed the same one to be the same query at all: without
    # it the default refit has nothing to weigh distances from and fits flat.
    positions = duplicated_capture["positions"][inside]
    ids = inside.astype(np.uint32).tolist()
    at = (float(centre[0]), float(centre[1]))
    by_id = duplicated_capture["lazy"].constellation_query(
        positions, feature_ids=ids, image_index=0, center=at, **_KNOBS
    )
    by_vector = duplicated_capture["forest"].constellation_query(
        positions,
        duplicated_capture["sources"],
        descriptors=np.asarray(
            SiftFile(duplicated_capture["sift_path"]).read_descriptors()
        )[inside],
        image_index=0,
        center=at,
        **_KNOBS,
    )
    assert _same(by_id, lazy["matches"])
    assert _same(by_vector, lazy["matches"])


def test_the_same_image_ratio_collapses_repeated_hits(duplicated_capture):
    """One feature may hit an image twice, and the two knobs that stop it.

    Image 1 is image 0's descriptors again, so a feature's neighbour list holds
    its own twin there and often other features of that image beside it. Left
    alone, those are all correspondences; collapsed, an image can hold no more
    of them than the constellation has features. The collapse is the default,
    so the crowded answer is the one that has to be asked for.
    """
    centre, radius, inside = _patch(duplicated_capture, wanted=24)
    positions = duplicated_capture["positions"][inside]
    ids = inside.astype(np.uint32).tolist()

    def run(**extra):
        return duplicated_capture["lazy"].constellation_query(
            positions, feature_ids=ids, image_index=0, **_KNOBS, **extra
        )

    crowded = run(one_hit_per_image=False)
    assert max(m["correspondences"] for m in crowded) > len(inside)

    plain = run()
    assert _same(plain, run(same_image_ratio=1.0, one_hit_per_image=True))
    assert not _same(plain, crowded)

    for arm in (dict(), dict(same_image_ratio=0.8)):
        collapsed = run(**arm)
        assert collapsed, f"{arm} lost the planted image"
        assert collapsed[0]["image_index"] == 1
        np.testing.assert_allclose(collapsed[0]["affine"], _WARP, atol=1e-2)
        assert all(m["correspondences"] <= len(inside) for m in collapsed), arm
        # Each feature has exactly one right answer in image 1, and it survives.
        assert collapsed[0]["inliers"] >= len(inside) // 2, arm


def test_the_refit_modes_and_the_centre_they_weigh_from(duplicated_capture):
    """The three spellings of `refit`, the centre one of them needs, and a typo.

    Image 1 is image 0's descriptors under an exact affine, so every mode
    recovers that warp: what separates them is which arithmetic produced it, not
    which answer came back. So the checks here are that all three spell
    something the binding accepts, that none of them moves a candidate or its
    consensus, that the weighted one without a centre is the flat one, and that
    a misspelling is refused rather than quietly treated as a default.
    """
    centre, radius, inside = _patch(duplicated_capture, wanted=24)
    positions = duplicated_capture["positions"][inside]
    ids = inside.astype(np.uint32).tolist()
    lazy = duplicated_capture["lazy"]
    at = (float(centre[0]), float(centre[1]))

    def run(**extra):
        return lazy.constellation_query(
            positions, feature_ids=ids, image_index=0, **_KNOBS, **extra
        )

    default = run(center=at)
    assert _same(default, run(center=at, refit="center_weighted", refit_sigma=0.5))
    for mode in ("center_weighted", "least_squares", "none"):
        found = run(center=at, refit=mode)
        assert found, f"{mode} lost the planted image"
        assert found[0]["image_index"] == 1
        np.testing.assert_allclose(found[0]["affine"], _WARP, atol=1e-2)
        # A refit reads a consensus; it does not choose one.
        assert [m["image_index"] for m in found] == [m["image_index"] for m in default]
        assert [m["inliers"] for m in found] == [m["inliers"] for m in default]

    # With no centre there is nothing to weigh distances from, and the weighted
    # mode is the flat one rather than a different answer or an error.
    assert _same(run(), run(refit="least_squares"))
    assert _same(run(refit_sigma=0.25), run(refit="least_squares"))

    for spelling in ("centre_weighted", "weighted", "LeastSquares", ""):
        with pytest.raises(ValueError):
            run(center=at, refit=spelling)
    for sigma in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            run(center=at, refit_sigma=sigma)


def test_bad_arguments_and_a_sourceless_file_are_value_errors(
    duplicated_capture, tmp_path
):
    """A corpus with no origins cannot say which image anything came from."""
    centre, radius, inside = _patch(duplicated_capture)
    positions = duplicated_capture["positions"][inside]
    lazy = duplicated_capture["lazy"]
    with pytest.raises(ValueError):
        lazy.constellation_query(positions, image_index=0, **_KNOBS)
    with pytest.raises(ValueError):
        lazy.constellation_query(
            positions,
            feature_ids=inside.astype(np.uint32).tolist(),
            descriptors=np.zeros((len(inside), 128), dtype=np.uint8),
            image_index=0,
        )
    # One descriptor or feature ID per position; a count that disagrees is a
    # bad argument, not a damaged file.
    with pytest.raises(ValueError):
        lazy.constellation_query(
            positions,
            feature_ids=inside[:-1].astype(np.uint32).tolist(),
            image_index=0,
        )
    with pytest.raises(ValueError):
        lazy.constellation_query(
            positions,
            descriptors=np.zeros((len(inside) + 1, 128), dtype=np.uint8),
            image_index=0,
        )

    plain = tmp_path / "plain.kdf"
    write_kdf(duplicated_capture["forest"], str(plain), descriptor_block_bytes=4096)
    with pytest.raises(ValueError):
        LazyKdForest(str(plain)).constellation_query(
            positions, feature_ids=inside.astype(np.uint32).tolist(), image_index=0
        )


def test_too_many_iterations_are_a_value_error(duplicated_capture, tmp_path):
    """Both queries of both forests refuse an `iterations` above 100,000 by
    name, `constellation_at_pixel` before it opens the `.sift` file."""
    lazy = duplicated_capture["lazy"]
    forest = duplicated_capture["forest"]
    sources = duplicated_capture["sources"]
    positions = duplicated_capture["positions"][:1]
    missing = str(tmp_path / "missing.sift")
    at = (0.0, 0.0)
    calls = [
        lambda n: lazy.constellation_query(positions, feature_ids=[0], iterations=n),
        lambda n: forest.constellation_query(
            positions, sources, feature_ids=[0], iterations=n
        ),
        lambda n: lazy.constellation_at_pixel(missing, at, 1.0, iterations=n),
        lambda n: forest.constellation_at_pixel(
            missing, at, 1.0, sources, iterations=n
        ),
    ]
    for call in calls:
        for iterations in (100_001, 2**62):
            with pytest.raises(
                ValueError,
                match=f"iterations must be at most 100000, got {iterations}$",
            ):
                call(iterations)


def test_a_wrong_dtype_and_a_missing_source_key_follow_python_conventions(
    duplicated_capture,
):
    """Positions that are not float32 are a TypeError; a missing key a KeyError."""
    centre, radius, inside = _patch(duplicated_capture)
    positions = duplicated_capture["positions"][inside]
    ids = inside.astype(np.uint32).tolist()
    with pytest.raises(TypeError, match="float32"):
        duplicated_capture["lazy"].constellation_query(
            positions.astype(np.float64), feature_ids=ids, image_index=0
        )
    sources = dict(duplicated_capture["sources"])
    del sources["affine_shapes"]
    with pytest.raises(KeyError, match="affine_shapes"):
        duplicated_capture["forest"].constellation_query(
            positions, sources, feature_ids=ids, image_index=0
        )


def test_the_radius_rule_sizes_a_constellation(duplicated_capture):
    """The radius helper picks a disc that holds about the features asked for."""
    positions = duplicated_capture["positions"]
    metadata = SiftFile(duplicated_capture["sift_path"]).metadata
    width, height = metadata["image_width"], metadata["image_height"]

    radius = radius_for_feature_count(width, height, len(positions), 50)
    area = np.pi * radius * radius
    assert area == pytest.approx(50 / len(positions) * width * height, rel=1e-3)

    # Centred on a sample of keypoints, the disc holds tens of features rather
    # than a handful or most of the image: keypoints cluster on texture, so the
    # count runs above the fifty a uniform density would predict.
    counts = [
        np.count_nonzero(np.hypot(*(positions - centre).T) <= radius)
        for centre in positions[::37]
    ]
    assert 20 <= float(np.median(counts)) <= 200
    assert radius_for_feature_count(width, height, 0, 50) == 0.0


def test_progress_reaches_the_sift_read_of_an_unindexed_image(duplicated_capture):
    """For an image the corpus does not index, the descriptors are read from
    its `.sift` file under `progress`: the read counts its `entry`s and gives
    the answer a call with no `progress` gives, and a cancel set as the call
    starts stops it on either forest with `InterruptedError`."""
    centre, radius, _ = _patch(duplicated_capture)
    at = (float(centre[0]), float(centre[1]))
    sift_path = str(duplicated_capture["sift_path"])
    lazy = duplicated_capture["lazy"]
    forest = duplicated_capture["forest"]
    sources = duplicated_capture["sources"]

    events = []
    reported = lazy.constellation_at_pixel(
        sift_path, at, radius, progress=Progress(on_event=events.append), **_KNOBS
    )
    plain = lazy.constellation_at_pixel(sift_path, at, radius, **_KNOBS)
    assert _same(reported["matches"], plain["matches"])
    counts = [
        (e.done, e.total)
        for e in events
        if isinstance(e, Event.Count) and e.unit == "entry"
    ]
    assert counts and counts[-1] == (7, 7)

    calls = [
        lambda p: lazy.constellation_at_pixel(
            sift_path, at, radius, progress=p, **_KNOBS
        ),
        lambda p: forest.constellation_at_pixel(
            sift_path, at, radius, sources, progress=p, **_KNOBS
        ),
    ]
    for call in calls:
        progress = Progress()
        ended = cancel_as_called(
            "constellation_at_pixel", progress, lambda: call(progress)
        )
        assert ended == ["c_exception"]
        assert progress.is_cancelled


def test_the_query_counts_its_fits_and_stops_at_a_cancel(duplicated_capture):
    """`constellation_query` reports the count of `descriptor` queries its
    index batch answers and then of the candidate `image`s it fits, gives the
    answer a call with no `progress` gives, and a cancel set as the call
    starts stops it on either forest with `InterruptedError`."""
    centre, _, inside = _patch(duplicated_capture)
    positions = duplicated_capture["positions"][inside]
    ids = inside.astype(np.uint32).tolist()
    at = (float(centre[0]), float(centre[1]))
    lazy = duplicated_capture["lazy"]
    forest = duplicated_capture["forest"]
    sources = duplicated_capture["sources"]

    events = []
    reported = lazy.constellation_query(
        positions,
        feature_ids=ids,
        image_index=0,
        center=at,
        progress=Progress(on_event=events.append),
        **_KNOBS,
    )
    plain = lazy.constellation_query(
        positions, feature_ids=ids, image_index=0, center=at, **_KNOBS
    )
    assert reported and _same(reported, plain)
    counts = [(e.done, e.total, e.unit) for e in events if isinstance(e, Event.Count)]
    n = len(ids)
    assert (n, n, "descriptor") in counts
    # Image 1 is the only image besides the excluded query image, so it is the
    # one candidate fitted, and the fit count runs from none to it.
    assert [c for c in counts if c[2] == "image"] == [(0, 1, "image"), (1, 1, "image")]

    calls = [
        lambda p: lazy.constellation_query(
            positions, feature_ids=ids, image_index=0, progress=p, **_KNOBS
        ),
        lambda p: forest.constellation_query(
            positions, sources, feature_ids=ids, image_index=0, progress=p, **_KNOBS
        ),
    ]
    for call in calls:
        progress = Progress()
        ended = cancel_as_called(
            "constellation_query", progress, lambda: call(progress)
        )
        assert ended == ["c_exception"]
        assert progress.is_cancelled
