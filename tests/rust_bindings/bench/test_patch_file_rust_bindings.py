# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for one point's patch saved to a ``.sfmr-patch.json`` file and
loaded back as an editable track: ``sfmtool.bench``'s ``save_patch``,
``save_point_patch``, ``load_patch`` and ``load_patch_on_bench``, and the
``sfmtool.fileio`` readers, writer and verifier of the format. See
``specs/formats/sfmr-patch-file-format.md`` and
``specs/core/bench/patch-file.md``.

The patches are measured by ``refine_normals(normal="masked_plane_normal")`` on a
few points of the seoul_bull v02 ground truth, read in place and never
written; every file goes under ``tmp_path``."""

import json
import warnings

import numpy as np
import pytest

from sfmtool.bench import (
    Bench,
    commit,
    create_track,
    load_patch,
    load_patch_on_bench,
    refine_normals,
    save_patch,
    save_point_patch,
)
from sfmtool.fileio import (
    read_image_rgb,
    read_sfmr_patch,
    read_sfmr_patch_metadata,
    verify_sfmr_patch,
    write_sfmr_patch,
)
from sfmtool.geometry import RotQuaternion, Se3Transform
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import SEOUL_BULL_DIR

# Points whose surfaces the masked-plane normal measures.
MEASURED = [2, 50, 100, 150]


@pytest.fixture(scope="module")
def measured():
    """The v02 ground truth with stored bitmaps, in patch surfaces, with the
    surfaces of ``MEASURED`` measured."""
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
    return out


def _long_measured_point(recon):
    """A measured point with at least three observations, and its bits not
    all the default row."""
    counts = recon.observation_counts
    for p in MEASURED:
        if counts[p] >= 3:
            return p
    raise AssertionError("no measured point has three observations")


def _edited(recon):
    return EditedReconstruction(recon)


def _save(recon, point, path):
    """``save_point_patch`` of ``point`` of ``recon``."""
    return save_point_patch(_edited(recon), point, str(path))


def _load(target, path):
    """The bench load of ``path`` into ``target``, then the existing commit.

    The loaded track carries no origin, so the commit appends the point.
    Returns the materialised reconstruction, the load report with the
    committed point's index filled in, and the warnings the load raised."""
    edited = _edited(target)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        track, report = load_patch(edited, str(path))
        assert track.origin is None
        edited, committed = commit(edited, track)
    loaded, forward, _ = edited.materialize()
    report["point_index"] = int(forward[committed["point"]])
    return loaded, report, [str(w.message) for w in caught]


def _observation_rows(recon, p):
    start = int(np.sum(recon.observation_counts[:p]))
    return slice(start, start + int(recon.observation_counts[p]))


def test_a_saved_patch_loads_back_as_the_point_it_was(measured, tmp_path):
    """Saved and loaded into the reconstruction it came from, the new point
    is the old one: its position, colour, frame, track, keypoints, height
    field, status, visibility bits, bitmap and reference observation; the
    load measures no mismatch and warns of nothing; every other point keeps
    its rows; and saving the new point gives the same file."""
    recon = measured
    p = _long_measured_point(recon)
    path = tmp_path / "point.sfmr-patch.json"
    _save(recon, p, path)
    loaded, report, warned = _load(recon, path)
    assert warned == [] and report["warnings"] == []
    n = recon.point_count
    assert loaded.point_count == n + 1 and report["point_index"] == n
    assert report["patch_surface"] == "kept" and report["patch_bitmap"] == "kept"
    assert report["missing_image_names"] == []
    assert report["max_camera_center_distance"] == 0.0
    assert (
        report["max_reprojection_error_px"] <= report["max_reprojection_tolerance_px"]
    )

    old, new = _observation_rows(recon, p), _observation_rows(loaded, n)
    for getter in ("positions_xyzw", "colors", "patch_height_codes_y_x"):
        np.testing.assert_array_equal(
            getattr(loaded, getter)[n], getattr(recon, getter)[p]
        )
    assert loaded.patch_surface_status[n] == recon.patch_surface_status[p] == 1
    np.testing.assert_array_equal(loaded.patch_bitmaps[n], recon.patch_bitmaps[p])
    assert loaded.reference_observations[n] == recon.reference_observations[p]
    for getter in ("track_image_indexes", "keypoints_xy", "patch_visibility_y_x_bits"):
        np.testing.assert_array_equal(
            getattr(loaded, getter)[new], getattr(recon, getter)[old]
        )
    # The measured bits are the point's own: some included texel is unseen.
    heights = recon.patch_height_codes_y_x[p]
    bits = np.unpackbits(
        recon.patch_visibility_y_x_bits[old], axis=1, bitorder="little"
    )[:, : heights.size]
    assert (bits[:, heights.ravel() != -128] == 0).any()
    # Every other point keeps its rows.
    for getter in ("positions_xyzw", "patch_height_codes_y_x", "patch_bitmaps"):
        np.testing.assert_array_equal(
            getattr(loaded, getter)[:n], getattr(recon, getter)
        )
    m = recon.observation_count
    np.testing.assert_array_equal(
        loaded.patch_visibility_y_x_bits[:m], recon.patch_visibility_y_x_bits
    )

    again = tmp_path / "again.sfmr-patch.json"
    _save(loaded, n, again)
    first, second = read_sfmr_patch(path), read_sfmr_patch(again)
    assert first["source"]["point_index"] == p and second["source"]["point_index"] == n
    # An edited value was read from no file, so its patch names no source hash.
    assert recon.content_xxh128 == "" and first["source"]["content_xxh128"] is None
    for key in (
        "position_xyzw",
        "color_rgb",
        "patch_u_halfvec_xyz",
        "patch_v_halfvec_xyz",
        "patch_height_codes_y_x",
        "patch_bitmap_y_x_rgba",
        "keypoints_xy",
        "camera_centers_xyz",
        "patch_visibility_y_x",
        "texel_pixels_y_x_xy",
    ):
        np.testing.assert_array_equal(second[key], first[key], err_msg=key)
    assert second["image_names"] == first["image_names"]


def test_saving_a_benched_track_matches_saving_the_point(measured, tmp_path):
    """An existing point saved through the bench representation is the same
    file as the point saved directly: the point is read with `track_of_point`
    and written with `save_patch`, with no commit in between."""
    recon = measured
    p = _long_measured_point(recon)
    edited = _edited(recon)
    _, track = create_track(Bench(), edited, p)
    from_track = tmp_path / "from-track.sfmr-patch.json"
    from_point = tmp_path / "from-point.sfmr-patch.json"
    save_patch(edited, track, str(from_track))
    save_point_patch(edited, p, str(from_point))
    assert from_track.read_text() == from_point.read_text()


def test_loading_returns_a_track_with_source_and_no_origin(measured, tmp_path):
    """A load returns an editable track and the match report, not a new
    point: the file's source point index and content hash are provenance on
    the track, its origin is ``None`` so a commit appends a point, and saving
    the uncommitted track writes that source again. The bench operation puts
    it on a bench."""
    recon = measured
    p = _long_measured_point(recon)
    path = tmp_path / "point.sfmr-patch.json"
    _save(recon, p, path)
    edited = _edited(recon)

    track, report = load_patch(edited, str(path))
    assert report["point_index"] is None
    assert track.origin is None
    source = read_sfmr_patch(path)["source"]
    assert track.source == source
    assert source["point_index"] == p

    again = tmp_path / "again.sfmr-patch.json"
    save_patch(edited, track, str(again))
    assert read_sfmr_patch(again)["source"] == source

    loaded_bench, on_bench, on_bench_report = load_patch_on_bench(
        Bench(), edited, str(path), label="loaded"
    )
    assert loaded_bench.labels == ["loaded"]
    assert loaded_bench.track("loaded").origin is None
    assert on_bench_report["point_index"] is None
    _, committed = commit(edited, on_bench)
    assert committed["point"] == recon.point_count

    versioned, _ = load_patch(edited, str(path), origin_version=7)
    assert versioned.origin == {"version": 7, "point": p}


def test_a_load_into_a_target_without_normals_commits_zero_normals(measured, tmp_path):
    """A target with patch frames but no normals column gets zero normals
    from the load and commit, not the frame's normal."""
    recon = measured
    p = _long_measured_point(recon)
    path = tmp_path / "point.sfmr-patch.json"
    _save(recon, p, path)
    no_normals = recon.clone_with_changes(normals=None)
    assert no_normals.has_normals is False

    edited = _edited(no_normals)
    track, _ = load_patch(edited, str(path))
    edited, committed = commit(edited, track)
    record = edited.point(committed["point"])
    np.testing.assert_array_equal(record["normal"], np.zeros(3))


def test_the_file_reads_back_through_fileio(measured, tmp_path):
    """The reader, the metadata reader and the verifier agree on a saved
    file; the writer writes the reader's dict back to the same text; the
    texel pixels follow the surface and land on the photographs."""
    recon = measured
    p = _long_measured_point(recon)
    path = tmp_path / "point.sfmr-patch.json"
    _save(recon, p, path)
    data = read_sfmr_patch(path)
    r = recon.patch_surface_resolution
    m = int(recon.observation_counts[p])
    assert data["resolution"] == r and data["patch_surface_status"] == "measured"
    assert data["texel_pixels_y_x_xy"].shape == (m, r, r, 2)
    assert data["patch_visibility_y_x"].shape == (m, r, r)
    assert data["image_names"] == [
        recon.image_names[i]
        for i in recon.track_image_indexes[_observation_rows(recon, p)]
    ]
    excluded = data["patch_height_codes_y_x"] == -128
    assert np.isnan(data["texel_pixels_y_x_xy"][:, excluded]).all()
    assert np.isfinite(data["texel_pixels_y_x_xy"][:, ~excluded]).any()
    metadata = read_sfmr_patch_metadata(path)
    assert metadata["image_names"] == data["image_names"]
    assert metadata["patch_surface_status"] == "measured"
    assert verify_sfmr_patch(path) == (True, [])
    copy = tmp_path / "copy.sfmr-patch.json"
    write_sfmr_patch(copy, data)
    assert copy.read_text() == path.read_text()
    text = path.read_text()
    print(f"{len(text)} bytes for {m} observations at R = {r}")
    assert len(text) < 30_000 * m
    # A value read from a file names that file's content hash and unit.
    original = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    from_file = tmp_path / "from_file.sfmr-patch.json"
    _save(original, p, from_file)
    source = read_sfmr_patch(from_file)["source"]
    assert source["content_xxh128"] == original.content_xxh128 != ""
    assert source["world_space_unit"] == original.world_space_unit == "m"
    assert read_sfmr_patch(from_file)["patch_surface_status"] is None


def test_a_transformed_target_warns_and_loads(measured, tmp_path):
    """Loaded into the same reconstruction turned, moved and scaled, the
    patch loads at the file's coordinates, and the report and the warnings
    say how far the camera centres and the reprojections are off."""
    recon = measured
    p = _long_measured_point(recon)
    path = tmp_path / "point.sfmr-patch.json"
    _save(recon, p, path)
    moved = recon.apply_transform(
        Se3Transform(RotQuaternion(0.9, 0.1, 0.3, 0.3), [1.0, -2.0, 0.5], 1.7)
    )
    loaded, report, warned = _load(moved, path)
    n = recon.point_count
    assert loaded.point_count == n + 1
    np.testing.assert_array_equal(loaded.positions_xyzw[n], recon.positions_xyzw[p])
    assert report["max_camera_center_distance"] > report["camera_center_tolerance"]
    assert (
        report["median_reprojection_error_px"]
        > report["median_reprojection_tolerance_px"]
    )
    assert warned == report["warnings"]
    assert any("camera centres" in w for w in warned)
    assert any("projects" in w for w in warned)


def test_images_the_target_lacks_are_reported(measured, tmp_path):
    """Loaded into the reconstruction without one of the point's images, the
    observation of that image is left off and named, and the rest load."""
    recon = measured
    p = _long_measured_point(recon)
    path = tmp_path / "point.sfmr-patch.json"
    _save(recon, p, path)
    rows = _observation_rows(recon, p)
    dropped = int(recon.track_image_indexes[rows][0])
    keep = [i for i in range(recon.image_count) if i != dropped]
    target = recon.subset_by_image_indices(np.array(keep, dtype=np.uint32))
    loaded, report, warned = _load(target, path)
    assert report["missing_image_names"] == [recon.image_names[dropped]]
    assert any(recon.image_names[dropped] in w for w in warned)
    n = target.point_count
    assert loaded.observation_counts[n] == recon.observation_counts[p] - 1
    assert len(report["image_names"]) == recon.observation_counts[p] - 1


def test_a_target_without_patch_surfaces_loads_the_flat_square(measured, tmp_path):
    """A target that holds no patch surfaces gets the point without one, and
    a warning that the measured surface was left off."""
    recon = measured
    p = _long_measured_point(recon)
    path = tmp_path / "point.sfmr-patch.json"
    _save(recon, p, path)
    flat = recon.clone_with_changes(
        patch_height_codes_y_x=None,
        patch_visibility_y_x_bits=None,
        patch_surface_status=None,
    )
    loaded, report, warned = _load(flat, path)
    assert report["patch_surface"] == "not_held"
    assert loaded.patch_height_codes_y_x is None
    assert any("flat square" in w for w in warned)
    np.testing.assert_array_equal(
        loaded.patch_bitmaps[flat.point_count], recon.patch_bitmaps[p]
    )


def test_a_point_at_infinity_saves_and_loads(measured, tmp_path):
    """An unmeasured point turned into a direction saves with ``w = 0`` and
    loads as one, with no camera-centre tolerance."""
    recon = measured
    status = recon.patch_surface_status
    p = int(np.flatnonzero((status == 0) & (recon.observation_counts >= 2))[0])
    xyzw = recon.positions_xyzw.copy()
    xyzw[p, :3] /= np.linalg.norm(xyzw[p, :3])
    xyzw[p, 3] = 0.0
    bearing = recon.clone_with_changes(positions=xyzw)
    path = tmp_path / "bearing.sfmr-patch.json"
    _save(bearing, p, path)
    assert read_sfmr_patch(path)["position_xyzw"][3] == 0.0
    loaded, report, _ = _load(bearing, path)
    n = bearing.point_count
    assert loaded.point_is_at_infinity[n]
    np.testing.assert_array_equal(loaded.positions_xyzw[n], bearing.positions_xyzw[p])
    assert report["camera_center_tolerance"] is None


def test_malformed_files_raise(measured, tmp_path):
    """A file of another version, with a grid of the wrong size, a track
    shorter than a point needs, or text that is not the file's JSON, raises
    ``OSError`` on a read and a load and fails verification; data that breaks
    a rule raises ``ValueError`` on a write; a point index past the points
    raises ``IndexError`` and a point with no patch ``ValueError``."""
    recon = measured
    p = _long_measured_point(recon)
    path = tmp_path / "point.sfmr-patch.json"
    _save(recon, p, path)
    good = json.loads(path.read_text())

    def broken(edit):
        value = json.loads(json.dumps(good))
        edit(value)
        out = tmp_path / "broken.sfmr-patch.json"
        out.write_text(json.dumps(value))
        return out

    cases = [
        (lambda v: v.update(version=2), "version 2"),
        (lambda v: v["patch_surface"]["height_codes_y_x"].pop(), "rows"),
        (lambda v: v["observations"][0]["texel_pixels_y_x_xy"][0].pop(), "entries"),
        (
            lambda v: v.update(
                observations=v["observations"][:1], reference_observation=None
            ),
            "at least 2",
        ),
        (lambda v: v["point"].pop("color_rgb"), "color_rgb"),
    ]
    for edit, message in cases:
        bad = broken(edit)
        with pytest.raises(OSError, match=message):
            read_sfmr_patch(bad)
        with pytest.raises(OSError, match=message):
            load_patch(_edited(recon), str(bad))
        ok, errors = verify_sfmr_patch(bad)
        assert not ok and message in errors[0]
    # A few megabytes naming a grid of 10¹² texels is refused, not allocated.
    huge = json.loads(json.dumps(good))
    huge.update(
        resolution=1_000_000, patch_surface=None, patch_bitmap_y_x_rgba=[""] * 1_000_000
    )
    for observation in huge["observations"]:
        observation["patch_visibility_y_x"] = None
    bad = tmp_path / "huge.sfmr-patch.json"
    bad.write_text(json.dumps(huge))
    for call in (read_sfmr_patch, lambda path: load_patch(_edited(recon), str(path))):
        with pytest.raises(OSError, match="resolution is 1000000"):
            call(bad)
    assert not verify_sfmr_patch(bad)[0]
    bad = tmp_path / "text.sfmr-patch.json"
    bad.write_text("not json")
    with pytest.raises(OSError):
        read_sfmr_patch(bad)

    data = read_sfmr_patch(path)
    data["reference_observation"] = 99
    with pytest.raises(ValueError, match="reference_observation"):
        write_sfmr_patch(tmp_path / "never.sfmr-patch.json", data)
    assert not (tmp_path / "never.sfmr-patch.json").exists()
    with pytest.raises(IndexError):
        _save(recon, recon.point_count, tmp_path / "x.sfmr-patch.json")
    no_patch = recon.clone_with_changes(patches=None)
    with pytest.raises(ValueError, match="has no patch"):
        save_point_patch(_edited(no_patch), p, str(tmp_path / "x.sfmr-patch.json"))


def test_the_normal_confidence_travels_with_the_patch(measured, tmp_path):
    """A source with normal confidences writes the point's into the file, and
    a target with the column takes it; a source without the column writes
    ``None``, which a target with the column loads as 0."""
    recon = measured
    p = _long_measured_point(recon)
    assert recon.normal_confidence is None
    confident = recon.clone_with_changes(
        normal_confidence=(np.arange(recon.point_count) % 200 + 7).astype(np.uint8)
    )
    path = tmp_path / "confident.sfmr-patch.json"
    _save(confident, p, path)
    assert read_sfmr_patch(path)["normal_confidence"] == confident.normal_confidence[p]
    loaded, _, _ = _load(confident, path)
    assert loaded.normal_confidence[recon.point_count] == confident.normal_confidence[p]
    plain = tmp_path / "plain.sfmr-patch.json"
    _save(recon, p, plain)
    assert read_sfmr_patch(plain)["normal_confidence"] is None
    loaded, _, _ = _load(confident, plain)
    assert loaded.normal_confidence[recon.point_count] == 0


def test_a_changed_copy_names_no_source_file(tmp_path):
    """``clone_with_changes`` with no change is still the file it was read
    from and keeps its hash; with a change it is not, so it carries no
    hash, and a patch saved from it names no source file rather than one
    that does not hold its points."""
    recon = SfmrReconstruction.load(
        str(SEOUL_BULL_DIR / "seoul_bull_sculpture_ground_truth_v02.sfmr")
    )
    file_hash = recon.content_xxh128
    assert len(file_hash) == 32
    assert recon.clone_with_changes().content_xxh128 == file_hash

    colors = recon.colors.copy()
    colors[0] = 255 - colors[0]
    changed = recon.clone_with_changes(colors=colors)
    assert changed.content_xxh128 == ""

    from_file = tmp_path / "from-file.sfmr-patch.json"
    _save(recon, 1, from_file)
    assert read_sfmr_patch(from_file)["source"]["content_xxh128"] == file_hash
    from_copy = tmp_path / "from-copy.sfmr-patch.json"
    _save(changed, 1, from_copy)
    assert read_sfmr_patch(from_copy)["source"]["content_xxh128"] is None
