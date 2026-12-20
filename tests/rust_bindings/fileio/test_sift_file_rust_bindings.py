# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the `SiftFile` handle binding: metadata read on open, whole-file
and first-`count` column reads, the thumbnail, the error each failure raises,
and use as a context manager; and for the `progress` of its `read_*` methods,
of the module functions `read_sift`, `read_sift_partial`, `write_sift`
and `verify_sift`, and of `SiftWriteQueue`."""

import threading

import numpy as np
import numpy.testing as npt
import pytest

from sfmtool import THUMBNAIL_SIZE
from sfmtool.fileio import (
    SiftFile,
    SiftWriteQueue,
    read_sift,
    read_sift_metadata,
    read_sift_partial,
    verify_sift,
    write_sift,
)
from sfmtool.progress import Event, Progress
from tests.conftest import cancel_as_called, ctrl_c_as_called


@pytest.fixture
def sift_path(sample_sift_data, tmp_path):
    feature_tool_metadata, metadata, position, affine_shape, descriptor, thumbnail = (
        sample_sift_data
    )
    path = tmp_path / "image.jpg.sift"
    write_sift(
        path,
        {
            "feature_tool_metadata": feature_tool_metadata,
            "metadata": metadata,
            "positions_xy": position,
            "affine_shapes": affine_shape,
            "descriptors": descriptor,
            "thumbnail_y_x_rgb": thumbnail,
        },
    )
    return path


def test_metadata_matches_read_sift_metadata(sift_path, sample_sift_data):
    feature_tool_metadata, metadata = sample_sift_data[:2]
    f = SiftFile(sift_path)
    stored = read_sift_metadata(sift_path)
    assert f.metadata == metadata == stored["metadata"]
    assert f.feature_tool_metadata == feature_tool_metadata
    assert f.content_hash == stored["content_hash"]
    assert len(f.content_hash["content_xxh128"]) == 32
    assert f.feature_count == metadata["feature_count"]
    assert f.path == sift_path
    assert repr(f).startswith("SiftFile(") and "image.jpg.sift" in repr(f)


def test_reads_match_read_sift(sift_path):
    f = SiftFile(sift_path)
    whole = read_sift(sift_path)
    npt.assert_array_equal(f.read_positions(), whole["positions_xy"])
    npt.assert_array_equal(f.read_affine_shapes(), whole["affine_shapes"])
    npt.assert_array_equal(f.read_descriptors(), whole["descriptors"])
    positions, shapes = f.read_positions_and_shapes()
    npt.assert_array_equal(positions, whole["positions_xy"])
    npt.assert_array_equal(shapes, whole["affine_shapes"])
    thumbnail = f.read_thumbnail()
    assert thumbnail.shape == (THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)
    assert thumbnail.dtype == np.uint8
    npt.assert_array_equal(thumbnail, whole["thumbnail_y_x_rgb"])
    assert f.read_positions().dtype == np.float32
    assert f.read_affine_shapes().shape == (f.feature_count, 2, 2)
    assert f.read_descriptors().dtype == np.uint8


def test_count_reads_the_first_features(sift_path, sample_sift_data):
    _, _, position, affine_shape, descriptor, _ = sample_sift_data
    f = SiftFile(sift_path)
    npt.assert_array_equal(f.read_positions(10), position[:10])
    npt.assert_array_equal(f.read_affine_shapes(count=10), affine_shape[:10])
    npt.assert_array_equal(f.read_descriptors(count=0), descriptor[:0])
    positions, shapes = f.read_positions_and_shapes(count=3)
    npt.assert_array_equal(positions, position[:3])
    npt.assert_array_equal(shapes, affine_shape[:3])
    # A count past the end reads every feature.
    assert f.read_positions(count=f.feature_count + 50).shape == position.shape


def test_returned_arrays_are_the_callers_own(sift_path):
    """Writing into a returned array does not change what the next read
    returns."""
    f = SiftFile(sift_path)
    first = f.read_positions()
    expected = first.copy()
    first[:] = -1.0
    npt.assert_array_equal(f.read_positions(), expected)


def test_context_manager_and_close(sift_path):
    with SiftFile(sift_path) as f:
        before = f.read_descriptors()
    # Closing drops the kept data, not the handle: a later read reads again.
    npt.assert_array_equal(f.read_descriptors(), before)
    f.close()
    f.close()
    assert f.metadata["feature_count"] == len(before)


def test_concurrent_reads(sift_path):
    """Threads sharing one handle all see the same data (the file read runs
    without the GIL, so they really do overlap)."""
    f = SiftFile(sift_path)
    expected = read_sift(sift_path)["descriptors"]
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(f.read_descriptors()))
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 8
    for r in results:
        npt.assert_array_equal(r, expected)


def test_missing_file_is_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.sift"):
        SiftFile(tmp_path / "missing.sift")
    with pytest.raises(FileNotFoundError):
        read_sift(tmp_path / "missing.sift")


def test_unreadable_file_is_os_error(tmp_path):
    path = tmp_path / "not_a_zip.sift"
    path.write_bytes(b"this is not an archive")
    with pytest.raises(OSError) as excinfo:
        SiftFile(path)
    assert not isinstance(excinfo.value, FileNotFoundError)


def test_file_removed_after_open(sift_path):
    """The metadata stays readable; a column read reports the missing file."""
    f = SiftFile(sift_path)
    sift_path.unlink()
    assert f.feature_count > 0
    with pytest.raises(FileNotFoundError):
        f.read_positions()


def test_is_immutable(sift_path):
    f = SiftFile(sift_path)
    with pytest.raises(AttributeError):
        f.metadata = {}


def test_module_functions_count_the_entries(sift_path, sample_sift_data):
    """Each whole-file function counts the archive's seven entries in its
    `progress`."""
    data = read_sift(sift_path)
    calls = {
        "read_sift": lambda p: read_sift(sift_path, progress=p),
        "read_sift_partial": lambda p: read_sift_partial(sift_path, 2, progress=p),
        "write_sift": lambda p: write_sift(sift_path, data, progress=p),
        "verify_sift": lambda p: verify_sift(sift_path, progress=p),
    }
    for name, call in calls.items():
        events = []
        call(Progress(on_event=events.append))
        counts = [
            (e.done, e.total, e.unit) for e in events if isinstance(e, Event.Count)
        ]
        assert counts and counts[-1] == (7, 7, "entry"), name
        assert [c[0] for c in counts] == sorted(c[0] for c in counts), name
    npt.assert_array_equal(read_sift(sift_path)["descriptors"], data["descriptors"])


def test_module_functions_stop_when_cancelled(sift_path):
    """A cancel that lands after the first entry stops each call with
    `InterruptedError`, and a cancelled write leaves the file as it was."""
    before = sift_path.read_bytes()
    data = read_sift(sift_path)
    data["metadata"]["image_name"] = "other.jpg"
    calls = {
        "read_sift": lambda p: read_sift(sift_path, progress=p),
        "read_sift_partial": lambda p: read_sift_partial(sift_path, 2, progress=p),
        "write_sift": lambda p: write_sift(sift_path, data, progress=p),
        "verify_sift": lambda p: verify_sift(sift_path, progress=p),
    }
    for name, call in calls.items():
        progress = Progress()
        assert cancel_as_called(name, progress, lambda: call(progress)) == [
            "c_exception"
        ], name
        assert progress.is_cancelled
    assert sift_path.read_bytes() == before
    assert sorted(p.name for p in sift_path.parent.iterdir()) == [sift_path.name]


def _sift_file_reads(sift_path):
    """Each `SiftFile` read, on a handle of its own so that none is answered
    from data an earlier one kept."""
    return {
        "read_positions": lambda p: SiftFile(sift_path).read_positions(progress=p),
        "read_affine_shapes": lambda p: SiftFile(sift_path).read_affine_shapes(
            2, progress=p
        ),
        "read_descriptors": lambda p: SiftFile(sift_path).read_descriptors(progress=p),
        "read_positions_and_shapes": lambda p: SiftFile(
            sift_path
        ).read_positions_and_shapes(count=2, progress=p),
        "read_thumbnail": lambda p: SiftFile(sift_path).read_thumbnail(progress=p),
    }


def test_sift_file_reads_count_the_entries(sift_path):
    """A `SiftFile` read that reads the file counts the archive's seven
    entries in its `progress`; one answered from the data a whole-file read
    kept reports nothing."""
    for name, call in _sift_file_reads(sift_path).items():
        events = []
        call(Progress(on_event=events.append))
        counts = [
            (e.done, e.total, e.unit) for e in events if isinstance(e, Event.Count)
        ]
        assert counts and counts[-1] == (7, 7, "entry"), name

    f = SiftFile(sift_path)
    f.read_descriptors()
    events = []
    f.read_positions(progress=Progress(on_event=events.append))
    assert events == []


def test_sift_file_reads_stop_when_cancelled(sift_path):
    """A cancel that lands after the first entry stops each `SiftFile` read
    with `InterruptedError`, and a whole-file read that stopped keeps
    nothing, so the next read reads the file again."""
    for name, call in _sift_file_reads(sift_path).items():
        progress = Progress()
        assert cancel_as_called(name, progress, lambda: call(progress)) == [
            "c_exception"
        ], name
        assert progress.is_cancelled

    f = SiftFile(sift_path)
    progress = Progress()
    cancel_as_called(
        "read_descriptors", progress, lambda: f.read_descriptors(progress=progress)
    )
    events = []
    f.read_descriptors(progress=Progress(on_event=events.append))
    assert any(isinstance(e, Event.Count) for e in events)


def test_write_queue_counts_the_files_saved(sift_path, tmp_path):
    """Each wait of a `SiftWriteQueue` counts in its `progress` the files
    saved so far, with no total, and every file is written whole."""
    data = read_sift(sift_path)
    events = []
    targets = [tmp_path / f"saved_{i}.sift" for i in range(3)]
    with SiftWriteQueue(lookahead=1, progress=Progress(on_event=events.append)) as q:
        for target in targets:
            q.submit(target, data)
    counts = [(e.done, e.total, e.unit) for e in events if isinstance(e, Event.Count)]
    assert counts == [(1, None, "file"), (2, None, "file"), (3, None, "file")]
    for target in targets:
        npt.assert_array_equal(read_sift(target)["descriptors"], data["descriptors"])


def test_write_queue_stops_when_cancelled(sift_path, tmp_path):
    """A cancel of a queue's `progress` leaves no half-written file: each
    target is the file that was there, or a whole new one, or absent. The
    wait raises `InterruptedError` after awaiting every save, and so does
    each later `submit` and wait, writing nothing."""
    before = sift_path.read_bytes()
    data = read_sift(sift_path)
    data["metadata"]["image_name"] = "other.jpg"
    targets = [sift_path] + [tmp_path / f"new_{i}.sift" for i in range(5)]
    progress = Progress()
    queue = SiftWriteQueue(lookahead=len(targets), progress=progress)
    for target in targets:
        queue.submit(target, data)
    progress.cancel()
    with pytest.raises(InterruptedError):
        queue.join()
    assert queue.pending_count == 0

    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == sorted(t.name for t in targets if t.exists())
    for target in targets[1:]:
        if target.exists():
            assert read_sift(target)["metadata"]["image_name"] == "other.jpg"
    if sift_path.read_bytes() != before:
        assert read_sift(sift_path)["metadata"]["image_name"] == "other.jpg"

    late = tmp_path / "late.sift"
    with pytest.raises(InterruptedError):
        queue.submit(late, data)
    assert not late.exists() and queue.pending_count == 0
    with pytest.raises(InterruptedError):
        queue.join_oldest()


def test_write_queue_wait_heeds_signals(sift_path, tmp_path):
    """A wait runs Python's signal handlers: a cancel from one lands in the
    queue's `progress`, and Ctrl+C during the wait of a queue made with no
    `progress` raises from it and cancels the queue's own flag, so the next
    `submit` raises `InterruptedError`."""
    data = read_sift(sift_path)
    progress = Progress()
    queue = SiftWriteQueue(progress=progress)
    queue.submit(tmp_path / "a.sift", data)
    assert cancel_as_called("join", progress, queue.join) == ["c_exception"]
    assert progress.is_cancelled

    queue = SiftWriteQueue()
    queue.submit(tmp_path / "b.sift", data)
    assert ctrl_c_as_called("join", queue.join) == ["c_exception"]
    assert queue.pending_count == 0
    with pytest.raises(InterruptedError):
        queue.submit(tmp_path / "c.sift", data)
