# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The image readings of a ``.sfmr`` file: each image's sharpness, stored as
``float16``, and gradient structure tensor, where every writer gets them, and
how a reconstruction without them is saved. See
``specs/formats/sfmr-file-format.md`` § "Image readings"."""

import signal
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.fileio import (
    SiftFile,
    read_image_rgb,
    read_sfmr,
    write_image_rgb,
    write_sfmr,
)
from sfmtool.progress import Progress
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.sift import ImageToGray, image_readings_from_rgb
from sfmtool.sift import xxh128_of_file
from sfmtool.sift.file import get_sift_path_from_recon

from .conftest import ctrl_c_as_called


class _Interrupted(Exception):
    """What a test's SIGINT handler raises in place of KeyboardInterrupt."""


def _as_stored(sharpness: np.ndarray) -> np.ndarray:
    """``sharpness`` as a version 16 file stores it: each value rounded to the
    nearest float16, ties to even, and widened back to float32."""
    return sharpness.astype(np.float16).astype(np.float32)


def _sift_readings(recon: SfmrReconstruction) -> tuple[dict, np.ndarray, np.ndarray]:
    """The ``image_to_gray``, sharpness and tensors each image's ``.sift``
    records, in the reconstruction's image order, with the sharpness as a
    ``.sfmr`` file stores it."""
    conversions, sharpness, tensors = [], [], []
    for name in recon.image_names:
        with SiftFile(get_sift_path_from_recon(recon, name)) as reader:
            conversions.append(
                reader.feature_tool_metadata["feature_options"]["image_to_gray"]
            )
            sharpness.append(reader.metadata["sharpness"])
            tensors.append(reader.metadata["gradient_structure_tensor_xx_yy_xy"])
    assert all(c == conversions[0] for c in conversions)
    return (
        conversions[0],
        _as_stored(np.asarray(sharpness, dtype=np.float32)),
        np.asarray(tensors, dtype=np.float32),
    )


def _image_readings(recon: SfmrReconstruction, image_to_gray: dict):
    """Each image's readings computed from its image file, with the sharpness
    as a ``.sfmr`` file stores it."""
    conversion = ImageToGray.from_json(image_to_gray)
    rows = [
        image_readings_from_rgb(
            read_image_rgb(Path(recon.workspace_dir) / name), conversion
        )
        for name in recon.image_names
    ]
    return (
        _as_stored(np.asarray([r.sharpness for r in rows], dtype=np.float32)),
        np.asarray(
            [list(r.gradient_structure_tensor_xx_yy_xy) for r in rows],
            dtype=np.float32,
        ),
    )


def _assert_bits_equal(a: np.ndarray, b: np.ndarray):
    assert a.dtype == b.dtype == np.float32
    assert a.shape == b.shape
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


class TestWriters:
    def test_a_workspace_reconstruction_carries_its_sift_readings(
        self, seoul_bull_workspace
    ):
        # Built through the Python path that copies the thumbnails from the
        # .sift files, which copies the readings beside them.
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        image_to_gray, sharpness, tensors = _sift_readings(recon)
        assert recon.image_to_gray == image_to_gray
        _assert_bits_equal(recon.sharpness, sharpness)
        _assert_bits_equal(recon.gradient_structure_tensors_xx_yy_xy, tensors)

    def test_from_colmap_bin_copies_the_sift_readings(self, seoul_bull_workspace):
        workspace = seoul_bull_workspace.parent
        colmap_dir = workspace / "colmap_model"
        runner = CliRunner()
        result = runner.invoke(
            main, ["to-colmap-bin", str(seoul_bull_workspace), str(colmap_dir)]
        )
        assert result.exit_code == 0, result.output
        out = workspace / "imported.sfmr"
        result = runner.invoke(
            main,
            [
                "from-colmap-bin",
                str(colmap_dir),
                "--image-dir",
                str(workspace / "test_17_image"),
                "-o",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        imported = SfmrReconstruction.load(out)
        image_to_gray, sharpness, tensors = _sift_readings(imported)
        assert imported.image_to_gray == image_to_gray
        _assert_bits_equal(imported.sharpness, sharpness)
        _assert_bits_equal(imported.gradient_structure_tensors_xx_yy_xy, tensors)

    def test_a_merge_moves_each_row_with_its_image(
        self, seoul_bull_workspace, tmp_path
    ):
        from sfmtool.merge.reconstructions import merge_reconstructions
        from sfmtool.reconstruction import RangeExpr
        from sfmtool.xform import IncludeRangeFilter, apply_transforms

        original = SfmrReconstruction.load(seoul_bull_workspace)
        subsets = [
            apply_transforms(original, [IncludeRangeFilter(RangeExpr(spec))])
            for spec in ("1-10", "6-17")
        ]
        merged_path = tmp_path / "merged.sfmr"
        merge_reconstructions(reconstructions=subsets).save(
            merged_path, operation="merge_test"
        )
        merged = SfmrReconstruction.load(merged_path)
        by_name = dict(zip(original.image_names, original.sharpness))
        assert merged.image_to_gray == original.image_to_gray
        np.testing.assert_array_equal(
            merged.sharpness,
            np.asarray([by_name[n] for n in merged.image_names], dtype=np.float32),
        )


def _without_readings(path: Path) -> dict:
    """The ``read_sfmr`` dict of ``path`` with its image readings taken out, as
    a value built by a solve or an
    import that has not gathered them, holds none."""
    data = read_sfmr(path)
    data.update(
        sharpness=None, gradient_structure_tensors_xx_yy_xy=None, image_to_gray=None
    )
    return data


def _interrupt_the_gather(recon: SfmrReconstruction, out: Path) -> dict:
    """Save ``recon`` to ``out`` without its readings, raising SIGINT from
    another thread once four images are counted, under a handler that raises
    ``_Interrupted``, and return what happened: how the save answered
    (``"interrupted"`` or ``"saved"``), when the signal was raised, when the
    handler ran and when the gather ended, in seconds from just before the
    save's ``Progress`` was made, whether the handler ran before the gather
    ended, whether ``out`` was written, whether the ``Progress`` was
    cancelled, and the names of its phases."""
    handled = []
    sent = []
    answered = threading.Event()
    raising = threading.Lock()

    def handler(signum, frame):
        handled.append(time.perf_counter())
        raise _Interrupted

    def fire_once_the_small_ones_are_read():
        while not answered.wait(0.001):
            count = progress.collected().count()
            if count is not None and count.done >= 4:
                # Under the lock, so the signal is never raised once the
                # save has answered.
                with raising:
                    if not answered.is_set():
                        sent.append(time.perf_counter())
                        signal.raise_signal(signal.SIGINT)
                return

    previous = signal.signal(signal.SIGINT, handler)
    started = time.perf_counter()
    progress = Progress()
    watcher = threading.Thread(target=fire_once_the_small_ones_are_read)
    try:
        watcher.start()
        try:
            try:
                recon.save(str(out), progress=progress)
                answer = "saved"
            finally:
                with raising:
                    answered.set()
        except _Interrupted:
            answer = "interrupted"
    finally:
        # The signal is raised under the test's handler, however late.
        answered.set()
        watcher.join(timeout=10)
        signal.signal(signal.SIGINT, previous)
    assert not watcher.is_alive()
    phases = progress.collected().phases()
    gather_end = next(
        (p.start_s + p.duration_s for p in phases if p.name == "image readings"),
        None,
    )
    handled_at = handled[0] - started if handled else None
    return {
        "answer": answer,
        "sent_s": round(sent[0] - started, 3) if sent else None,
        "handled_s": None if handled_at is None else round(handled_at, 3),
        "gather_ended_s": None if gather_end is None else round(gather_end, 3),
        "handled_before_the_gather_ended": handled_at is not None
        and gather_end is not None
        and handled_at < gather_end,
        "written": out.exists(),
        "cancelled": progress.is_cancelled,
        "phases": [p.name for p in phases],
    }


class TestWithoutReadings:
    """On the demo scene's workspace: an embedded_patches reconstruction whose
    five photographs are the scene's, so the readings a save gathers from them
    can be checked against those the scene computed from its own decoded
    photographs."""

    def test_a_reconstruction_built_without_readings_has_none(
        self, demo_workspace_once
    ):
        recon = SfmrReconstruction.from_data(
            demo_workspace_once.parent, _without_readings(demo_workspace_once)
        )
        assert recon.sharpness is None
        assert recon.gradient_structure_tensors_xx_yy_xy is None
        assert recon.image_to_gray is None

    def test_an_embedded_patches_reconstruction_is_saved_with_readings_from_its_images(
        self, demo_workspace, demo_scene
    ):
        recon = SfmrReconstruction.from_data(
            demo_workspace.parent, _without_readings(demo_workspace)
        )
        out = demo_workspace.parent / "resaved.sfmr"
        progress = Progress()
        recon.save(out, progress=progress)
        # The gather counts every image it read, in a phase of its own.
        collected = progress.collected()
        count = collected.count()
        assert (count.done, count.total, count.unit) == (
            recon.image_count,
            recon.image_count,
            "image",
        )
        assert [p.name for p in collected.phases()] == ["image readings"]
        # The value itself is not changed by the save.
        assert recon.sharpness is None

        saved = SfmrReconstruction.load(out)
        assert read_sfmr(out)["metadata"]["version"] == 21
        sharpness, tensors = _image_readings(saved, saved.image_to_gray)
        _assert_bits_equal(saved.sharpness, sharpness)
        _assert_bits_equal(saved.gradient_structure_tensors_xx_yy_xy, tensors)
        # They are the readings of the photographs the scene rendered and
        # decoded, which the demo's own file holds too.
        conversion = ImageToGray.from_json(saved.image_to_gray)
        rows = [
            image_readings_from_rgb(np.ascontiguousarray(photograph), conversion)
            for photograph in demo_scene.photographs
        ]
        _assert_bits_equal(
            saved.sharpness,
            _as_stored(np.asarray([r.sharpness for r in rows], dtype=np.float32)),
        )
        _assert_bits_equal(
            saved.gradient_structure_tensors_xx_yy_xy,
            np.asarray(
                [list(r.gradient_structure_tensor_xx_yy_xy) for r in rows],
                dtype=np.float32,
            ),
        )
        demo = SfmrReconstruction.load(demo_workspace)
        assert saved.image_to_gray == demo.image_to_gray
        _assert_bits_equal(saved.sharpness, demo.sharpness)
        _assert_bits_equal(
            saved.gradient_structure_tensors_xx_yy_xy,
            demo.gradient_structure_tensors_xx_yy_xy,
        )

    @pytest.mark.parametrize("given", [False, True], ids=["no_progress", "progress"])
    def test_ctrl_c_stops_a_save_before_it_writes(
        self, demo_workspace_once, tmp_path, given
    ):
        """A SIGINT pending as the save starts is raised from it, with or
        without a ``Progress``: its handler runs before the save's thread
        starts, so no image is read and nothing is written."""
        recon = SfmrReconstruction.from_data(
            demo_workspace_once.parent, _without_readings(demo_workspace_once)
        )
        out = tmp_path / "resaved.sfmr"
        progress = Progress() if given else None
        # The path is given as a str, so the binding runs no Python code
        # before its own check of the signals.
        ended = ctrl_c_as_called(
            "save", lambda: recon.save(str(out), progress=progress)
        )
        assert ended == ["c_exception"]
        assert not out.exists()
        if given:
            assert progress.collected().count() is None

    def test_ctrl_c_during_the_gather_is_answered_before_it_ends(self, demo_workspace):
        """A SIGINT raised while the gather decodes a large photograph has its
        handler run before the gather ends, and then nothing is written. The
        save runs on a thread of its own while the calling thread runs the
        handlers every 50 ms, since the gather's events come from the rayon
        pool, where no handler runs. The last of the five photographs is
        replaced by a 6000 x 4500 one, which takes about 0.4 s to read on
        the development machine against a few milliseconds for each of the
        others; each trial raises the signal once those four are counted.

        A trial whose handler ran only after the gather ended says nothing
        about the gather, and is repeated, up to five trials in all, until a
        handler runs before the gather ends. On the development machine the
        handler runs about 50 ms after the signal, with the gather 0.4 s
        from its end, but nothing bounds when a busy machine runs the thread
        that raises the signal or the calling thread's next look at the
        handlers: on three cores shared with other work the save has written
        its file before the handler ran. A binding that ran the handlers only
        once the save returned would have every trial's handler run after the
        gather ended, and fail the test.

        The handler is the test's own, the signal is raised only while the
        save has not answered, and the thread that raises it is joined before
        the handler is restored, so a late signal cannot stop the test
        session."""
        workspace = demo_workspace.parent
        data = _without_readings(demo_workspace)
        large = workspace / data["image_names"][-1]
        noise = np.random.default_rng(0).integers(0, 256, (4500, 6000, 3), np.uint8)
        write_image_rgb(str(large), noise)
        data["image_file_hashes"][-1] = bytes.fromhex(xxh128_of_file(large))
        recon = SfmrReconstruction.from_data(workspace, data)

        trials = []
        for trial in range(5):
            out = workspace / f"resaved_{trial}.sfmr"
            outcome = _interrupt_the_gather(recon, out)
            trials.append(outcome)
            if outcome["handled_before_the_gather_ended"]:
                break
        last = trials[-1]
        assert last["handled_before_the_gather_ended"], (
            "no trial's handler ran before the gather ended; each trial's "
            f"outcome, with times in seconds from the save's start: {trials}"
        )
        # The handler raised its exception from the save, which set the
        # cancel flag, and the save, cancelled before its write, wrote nothing.
        assert last["answer"] == "interrupted"
        assert not last["written"]
        assert last["cancelled"]
        assert last["phases"] == ["image readings"]

    def test_a_reconstruction_without_its_images_is_not_saved(self, demo_workspace):
        workspace = demo_workspace.parent
        recon = SfmrReconstruction.from_data(
            workspace, _without_readings(demo_workspace)
        )
        missing = recon.image_names[1]
        (workspace / missing).unlink()
        changed = recon.image_names[3]
        (workspace / changed).write_bytes(b"not the photograph")
        out = workspace / "resaved.sfmr"
        with pytest.raises(ValueError) as error:
            recon.save(out)
        message = str(error.value)
        assert "2 of 5 images" in message
        assert missing in message and changed in message
        assert "do not hash" in message and "no such file" in message
        assert not out.exists()

    def test_write_sfmr_refuses_a_dict_without_readings(self, demo_workspace):
        data = _without_readings(demo_workspace)
        out = demo_workspace.parent / "rewritten.sfmr"
        with pytest.raises(ValueError, match="has none"):
            write_sfmr(out, data)
        assert not out.exists()


class TestDicts:
    def test_the_readings_round_trip_through_the_dicts(self, seoul_bull_sfmr_only):
        data = read_sfmr(seoul_bull_sfmr_only)
        assert data["sharpness"].dtype == np.float32
        assert data["gradient_structure_tensors_xx_yy_xy"].shape == (17, 3)
        out = seoul_bull_sfmr_only.parent / "rewritten.sfmr"
        write_sfmr(out, data)
        back = read_sfmr(out)
        assert back["image_to_gray"] == data["image_to_gray"]
        _assert_bits_equal(back["sharpness"], data["sharpness"])

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"sharpness": None}, "together or not at all"),
            ({"image_to_gray": None}, "together or not at all"),
            ({"image_to_gray": {"formula": "G", "bits": 8}}, "unknown key"),
        ],
    )
    def test_a_dict_with_readings_the_format_refuses(
        self, seoul_bull_sfmr_only, change, message
    ):
        data = read_sfmr(seoul_bull_sfmr_only)
        data.update(change)
        with pytest.raises(ValueError, match=message):
            write_sfmr(seoul_bull_sfmr_only.parent / "bad.sfmr", data)

    def test_a_negative_reading_is_refused(self, seoul_bull_sfmr_only):
        data = read_sfmr(seoul_bull_sfmr_only)
        data["sharpness"] = data["sharpness"].copy()
        data["sharpness"][2] = -1.0
        with pytest.raises(ValueError, match="images/sharpness row 2"):
            write_sfmr(seoul_bull_sfmr_only.parent / "bad.sfmr", data)


class TestGettersAndClone:
    def test_the_getters_are_read_only_and_gathered_once(self, seoul_bull_sfmr_only):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        for name in ("sharpness", "gradient_structure_tensors_xx_yy_xy"):
            first = getattr(recon, name)
            assert getattr(recon, name) is first
            assert not first.flags.writeable
            with pytest.raises(ValueError, match="read-only"):
                first[0] = first[0]
        assert recon.image_to_gray is not recon.image_to_gray
        assert recon.image_to_gray == read_sfmr(seoul_bull_sfmr_only)["image_to_gray"]

    def test_a_subset_and_a_reorder_keep_each_row_with_its_image(
        self, seoul_bull_sfmr_only
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        by_name = dict(zip(recon.image_names, recon.sharpness))
        subset = recon.subset_by_image_indices(np.asarray([9, 2, 4], dtype=np.uint32))
        np.testing.assert_array_equal(
            subset.sharpness, [by_name[n] for n in subset.image_names]
        )
        # Renaming the images through clone_with_changes: the rows follow the
        # names, and an image this reconstruction does not hold has none.
        names = list(recon.image_names)
        names[0], names[1] = names[1], names[0]
        names[2] = "not_in_the_reconstruction.jpg"
        renamed = recon.clone_with_changes(image_names=names)
        assert renamed.sharpness is None
        swapped = recon.clone_with_changes(
            image_names=names[:2] + list(recon.image_names[2:])
        )
        np.testing.assert_array_equal(
            swapped.sharpness, [by_name[n] for n in swapped.image_names]
        )

    def test_clone_with_changes_replaces_or_drops_the_readings(
        self, seoul_bull_sfmr_only
    ):
        recon = SfmrReconstruction.load(seoul_bull_sfmr_only)
        n = recon.image_count
        sharpness = np.linspace(0.0, 1.0, n, dtype=np.float32)
        tensors = np.tile(np.asarray([0.5, 0.25, -0.125], dtype=np.float32), (n, 1))
        image_to_gray = {"formula": "G", "quantize_bits": 8}
        replaced = recon.clone_with_changes(
            image_to_gray=image_to_gray,
            sharpness=sharpness,
            gradient_structure_tensors_xx_yy_xy=tensors,
        )
        assert replaced.image_to_gray == image_to_gray
        _assert_bits_equal(replaced.sharpness, sharpness)
        dropped = recon.clone_with_changes(
            image_to_gray=None, sharpness=None, gradient_structure_tensors_xx_yy_xy=None
        )
        assert dropped.sharpness is None and dropped.image_to_gray is None
        with pytest.raises(ValueError, match="passed together"):
            recon.clone_with_changes(sharpness=sharpness)
        with pytest.raises(ValueError, match="must be finite and not negative"):
            bad = sharpness.copy()
            bad[0] = np.nan
            recon.clone_with_changes(
                image_to_gray=image_to_gray,
                sharpness=bad,
                gradient_structure_tensors_xx_yy_xy=tensors,
            )
        with pytest.raises(ValueError, match="image_to_gray"):
            recon.clone_with_changes(
                image_to_gray={"formula": "R +"},
                sharpness=sharpness,
                gradient_structure_tensors_xx_yy_xy=tensors,
            )

    def test_a_dropped_value_is_saved_with_readings_from_its_sift_files(
        self, seoul_bull_workspace
    ):
        recon = SfmrReconstruction.load(seoul_bull_workspace)
        dropped = recon.clone_with_changes(
            image_to_gray=None, sharpness=None, gradient_structure_tensors_xx_yy_xy=None
        )
        out = seoul_bull_workspace.parent / "resaved.sfmr"
        dropped.save(out)
        saved = SfmrReconstruction.load(out)
        _assert_bits_equal(saved.sharpness, recon.sharpness)
        assert saved.image_to_gray == recon.image_to_gray
