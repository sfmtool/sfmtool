# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the walk's bindings (``sfmtool.analysis.pick_images`` with
``CaptureImage``, ``CaptureFrame`` and ``CaptureSequence``; see
``specs/core/analysis/pick-images.md``)."""

import _thread
import ctypes
import functools
import json
import shutil
import signal
import sys
import threading
import time
import weakref
from pathlib import Path

import numpy as np
import pytest

from sfmtool import init_workspace, load_workspace_config
from sfmtool.analysis import (
    CaptureFrame,
    CaptureImage,
    CaptureSequence,
    pick_images,
)
from sfmtool.fileio import read_sift, write_sift
from ...conftest import cancel_as_called, rewrite_sift_as_version_1
from sfmtool.geometry import CameraIntrinsics
from sfmtool.progress import Event, Progress
from sfmtool.sift import build_sift_files

WIDTH, HEIGHT, FOCAL = 640, 480, 500.0
# The camera's x motion per frame for a step of about 1% of the long side.
ONE_PERCENT = 0.128


class _Capture:
    """A synthetic video: a wall of points with random descriptors seen by a
    camera moving along x, with every frame's ``.sift`` file written up
    front, for the walk to read."""

    def __init__(self, folder: Path, frames: int = 150, seed: int = 0):
        rng = np.random.default_rng(seed)
        length = ONE_PERCENT * frames
        n = int((length + 24) * 80)
        self.points = np.column_stack(
            [
                rng.uniform(-12, length + 12, n),
                rng.uniform(-4, 4, n),
                rng.uniform(6, 14, n),
            ]
        )
        self.descriptors = rng.integers(0, 256, size=(n, 128), dtype=np.uint8)
        self.folder = folder
        self.sequence = CaptureSequence(
            ["frame_%04d.jpg"],
            [
                CaptureFrame(
                    t + 1,
                    [
                        CaptureImage(
                            folder / f"frame_{t + 1:04d}.jpg",
                            folder / f"frame_{t + 1:04d}.jpg.sift",
                        )
                    ],
                )
                for t in range(frames)
            ],
        )

    def write(self, t: int, path: Path) -> None:
        rng = np.random.default_rng(t + 1)
        world = self.points - [ONE_PERCENT * t, 0.0, 0.0]
        u = FOCAL * world[:, 0] / world[:, 2] + WIDTH / 2
        v = FOCAL * world[:, 1] / world[:, 2] + HEIGHT / 2
        inside = (u > 1) & (u < WIDTH - 1) & (v > 1) & (v < HEIGHT - 1)
        positions = np.column_stack([u[inside], v[inside]])
        positions += rng.normal(0, 0.2, positions.shape)
        n = len(positions)
        write_sift(
            path,
            {
                "feature_tool_metadata": {
                    "feature_tool": "sfmtool",
                    "feature_type": "sift",
                    "feature_options": {"image_to_gray": {"formula": "G"}},
                },
                "metadata": {
                    "version": 2,
                    "image_name": path.name.removesuffix(".sift"),
                    "image_file_xxh128": "0" * 32,
                    "image_file_size": 1,
                    "image_width": WIDTH,
                    "image_height": HEIGHT,
                    "feature_count": n,
                    "sharpness": 1.0 + 0.01 * (t % 5),
                    "gradient_structure_tensor_xx_yy_xy": [1.0, 1.0, 0.0],
                },
                "positions_xy": positions.astype(np.float32),
                "affine_shapes": np.tile(np.eye(2, dtype=np.float32), (n, 1, 1)),
                "descriptors": self.descriptors[inside],
                "thumbnail_y_x_rgb": np.zeros((128, 128, 3), dtype=np.uint8),
            },
        )

    def write_all(self, skip: set[int] = frozenset()) -> "_Capture":
        self.folder.mkdir(parents=True, exist_ok=True)
        for t, frame in enumerate(self.sequence.frames):
            if t not in skip:
                self.write(t, frame.images[0].sift_path)
        return self


@pytest.fixture(scope="module")
def steady(tmp_path_factory) -> _Capture:
    """One 150-frame capture with every file written, for the tests that only
    read it."""
    return _Capture(tmp_path_factory.mktemp("steady") / "frames").write_all()


def _read(report: dict) -> list[int]:
    return [f["id"]["frame"] for f in report["frames"]]


def _frames_read(progress: Progress) -> int:
    """How many frames the walk under `progress` has read so far: the newest
    count, since the walk reports counts of frames alone."""
    count = progress.collected().count()
    if count is None:
        return 0
    assert count.unit == "frames"
    return count.done


def test_a_steady_video_is_walked_from_files_that_exist(steady: _Capture):
    capture = steady
    progress = Progress()
    report = pick_images([capture.sequence], progress=progress, pilot_vote=False)
    walk = report["sequences"][0]
    chosen = walk["chosen"]
    assert chosen[0] == 0 and chosen[-1] == 149
    strides = np.diff(chosen)
    assert 8 <= np.median(strides) <= 12
    steps = [s["stats"]["step_percent"] for s in walk["steps"]]
    assert 7 <= np.median(steps) <= 13
    # The walk is given no camera and runs no pilot vote, so no pair has an
    # essential split, and the local density term is off, every step at the
    # base target.
    assert all(p["stats"]["essential_split"] is None for p in report["pairs"])
    assert walk["density_term"] == {"status": "off", "reason": "no_camera"}
    assert {json.dumps(s["density"]) for s in walk["steps"]} == {
        json.dumps(
            {
                "target_percent": 10.0,
                "gain": 1.0,
                "median_measure": 1.0,
                "essential_split": None,
                "focal_factor": 1.0,
                "measured_pair": None,
                "measure": 1.0,
            }
        )
    }
    assert walk["swaps"] == [] and walk["pilot_vote"] is None
    read = _read(report)
    assert len(set(read)) == len(read) == walk["frames_read"] < 150
    # The walk reports the frames read, inside its phase `walk`; with the
    # pilot off it opens no other.
    assert _frames_read(progress) == len(read)
    assert [p.name for p in progress.collected().phases()] == ["walk"]
    # Nothing was extracted: the files were there.
    assert report["frames_extracted"] == [False] * len(read)
    assert report["frames_extracted_unread"] == 0
    # The report is plain data that JSON writes as it is.
    assert json.loads(json.dumps(report)) == report


def test_a_missing_sift_file_is_a_file_not_found_error(tmp_path: Path):
    capture = _Capture(tmp_path / "frames", frames=40).write_all(skip={1})
    with pytest.raises(FileNotFoundError, match="frame_0002.jpg.sift"):
        pick_images([capture.sequence])


def test_options_reach_the_walk(steady: _Capture):
    capture = steady
    report = pick_images([capture.sequence], target_step_percent=20.0, pilot_vote=False)
    strides = np.diff(report["sequences"][0]["chosen"])
    assert 16 <= np.median(strides) <= 24
    # A floor above the matches of neighbouring frames keeps every frame.
    first = CaptureSequence(["frame_%04d.jpg"], capture.sequence.frames[:10])
    report = pick_images([first], min_step_matches=5000, pilot_vote=False)
    assert report["sequences"][0]["chosen"] == list(range(10))
    for name, value in [
        ("target_step_percent", 0.0),
        ("max_density_gain", 0.5),
        ("max_density_gain", float("nan")),
        ("step_band", 1.0),
        ("neighbour_blur_ratio", 1.0),
        ("pair.ratio", 0.0),
        ("min_step_matches", 0),
    ]:
        key = name.split(".")[-1]
        with pytest.raises(ValueError, match=name.replace(".", r"\.")):
            pick_images([capture.sequence], **{key: value})
    # The forest's parameters are checked as for FrameFeatures.
    with pytest.raises(ValueError, match="num_trees"):
        pick_images([capture.sequence], num_trees=0)
    with pytest.raises(ValueError, match="unknown preset"):
        pick_images([capture.sequence], preset="slow")


def _camera(scale: float) -> CameraIntrinsics:
    """The synthetic capture's pinhole camera at `scale` times its size."""
    return CameraIntrinsics(
        "SIMPLE_PINHOLE",
        int(WIDTH * scale),
        int(HEIGHT * scale),
        {
            "focal_length": FOCAL * scale,
            "principal_point_x": WIDTH / 2 * scale,
            "principal_point_y": HEIGHT / 2 * scale,
        },
    )


def test_a_sequence_s_camera_reaches_the_local_density_term(steady: _Capture):
    # A camera at twice the frames' size is scaled to them; the wall seen
    # while moving sideways has a wide parallax everywhere, so no step's
    # measure counts and the term leaves the walk as it is without it.
    frames = steady.sequence.frames
    with_camera = CaptureSequence(["frame_%04d.jpg"], frames, camera=_camera(2.0))
    assert with_camera.camera == _camera(2.0)
    assert steady.sequence.camera is None
    report = pick_images([with_camera])
    walk = report["sequences"][0]
    assert walk["density_term"] == {"status": "on", "focal_px": FOCAL}
    for step in walk["steps"]:
        split = step["density"]["essential_split"]
        assert split["status"] == "measured" and split["parallax_p50_deg"] > 0.5
        assert step["density"]["gain"] == 1.0 and step["density"]["measure"] == 1.0
    without = pick_images([steady.sequence], pilot_vote=False)["sequences"][0]
    assert walk["chosen"] == without["chosen"]
    # The pilot vote is on by default, and runs only for a sequence with no
    # camera, on the frames the walk without it chooses.
    assert walk["pilot_vote"] is None and without["pilot_vote"] is None
    short = CaptureSequence(["f_%d.jpg"], frames[:8])
    piloted = pick_images([short])["sequences"][0]
    assert (
        piloted["pilot_vote"]["frames"]
        == (pick_images([short], pilot_vote=False)["sequences"][0]["chosen"])
    )
    # A gain of 1 measures nothing; a camera of another aspect is named.
    off = pick_images([with_camera], max_density_gain=1.0)["sequences"][0]
    assert off["density_term"] == {"status": "off", "reason": "max_gain_one"}
    assert off["steps"][0]["density"]["essential_split"] is None
    tall = CameraIntrinsics(
        "SIMPLE_PINHOLE",
        HEIGHT,
        WIDTH,
        {"focal_length": FOCAL, "principal_point_x": 240, "principal_point_y": 320},
    )
    walk = pick_images([CaptureSequence(["f_%d.jpg"], frames[:20], camera=tall)])
    assert walk["sequences"][0]["density_term"] == {
        "status": "off",
        "reason": "camera_shape",
        "camera": [HEIGHT, WIDTH],
        "frames": [WIDTH, HEIGHT],
    }


def test_the_source_options_are_checked(tmp_path: Path):
    capture = _Capture(tmp_path / "frames")
    config_options = {"image_to_gray": {"formula": "G"}}
    with pytest.raises(ValueError, match="together"):
        pick_images([capture.sequence], feature_options=config_options)
    with pytest.raises(ValueError, match="together"):
        pick_images([capture.sequence], feature_prefix_dir="features")
    with pytest.raises(ValueError, match="concurrent_images"):
        pick_images([capture.sequence], concurrent_images=2)
    with pytest.raises(ValueError, match="version 1 settings"):
        pick_images(
            [capture.sequence], feature_options={}, feature_prefix_dir="features"
        )
    with pytest.raises(ValueError, match=r"params\['octave_layers'\]"):
        pick_images(
            [capture.sequence],
            feature_options={**config_options, "octave_layers": 0},
            feature_prefix_dir="features",
        )
    # Nothing was written for any of them.
    assert not capture.folder.exists()


@pytest.mark.parametrize(
    "on_event", [None, lambda event: None], ids=["no-handler", "handler"]
)
def test_a_signal_while_the_walk_runs_stops_it(steady: _Capture, on_event):
    """Ctrl+C while the walk matches, with the GIL released, raises
    ``KeyboardInterrupt`` from the walk: under a ``Progress`` with no handler,
    where the walk runs on the calling thread and runs the signal handlers at
    its events, and under one with a handler, where it runs on a thread of its
    own and the calling thread runs them while it waits."""
    capture = steady
    progress = Progress(on_event=on_event)

    def interrupt():
        # The walk's 150 frames take far longer to read and match than
        # reading the first frame does.
        deadline = time.monotonic() + 60
        while _frames_read(progress) == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        _thread.interrupt_main()

    thread = threading.Thread(target=interrupt)
    thread.start()
    with pytest.raises(KeyboardInterrupt):
        pick_images([capture.sequence], progress=progress)
    thread.join()
    assert 0 < _frames_read(progress) < 150


def test_a_signal_while_the_walk_runs_with_no_progress_stops_it(steady: _Capture):
    """Ctrl+C while the walk runs with no ``Progress`` raises
    ``KeyboardInterrupt`` from the walk, whose events run the signal handlers.
    The SIGINT is set pending from C as the profile hook returns into the
    call of ``pick_images``, as in the test below, so its handler first runs
    at the walk's first event; the hook sees the call end with an exception
    rather than return."""
    set_interrupt = ctypes.pythonapi.PyErr_SetInterruptEx
    set_interrupt.argtypes = [ctypes.c_int, ctypes.py_object]
    set_interrupt.restype = ctypes.c_int
    rearm = functools.partial(set_interrupt, signal.SIGINT)
    ended = []

    def profile(frame, event, arg):
        if getattr(arg, "__name__", None) != "pick_images":
            return
        if event in ("c_return", "c_exception"):
            ended.append(event)
        elif event == "c_call":
            token = _Token()
            ref = weakref.ref(token, rearm)  # noqa: F841
            del token

    sys.setprofile(profile)
    try:
        with pytest.raises(KeyboardInterrupt):
            pick_images([steady.sequence])
    finally:
        sys.setprofile(None)
    assert ended == ["c_exception"]


def test_a_cancelled_progress_stops_the_walk(steady: _Capture):
    """A ``Progress`` cancelled before the call raises ``InterruptedError``
    and reads no frame."""
    seen = []
    progress = Progress(on_event=seen.append)
    progress.cancel()
    with pytest.raises(InterruptedError):
        pick_images([steady.sequence], progress=progress, pilot_vote=False)
    assert seen == []
    assert _frames_read(progress) == 0


def test_a_cancel_while_the_walk_runs_stops_it(steady: _Capture):
    """A cancel that lands while the walk runs stops it, which answers
    ``Cancelled``, raised as ``InterruptedError``, before it has read every
    frame. A SIGINT pending as the call is entered runs a handler that
    cancels the ``Progress``. With no ``on_event`` the walk runs on the
    calling thread and runs the handlers at its first event, the ``walk``
    phase opening, so the cancel lands inside the walk however fast it
    is."""
    progress = Progress()
    ended = cancel_as_called(
        "pick_images",
        progress,
        lambda: pick_images([steady.sequence], progress=progress, pilot_vote=False),
    )
    assert ended == ["c_exception"]
    assert progress.is_cancelled
    assert [p.name for p in progress.collected().phases()] == ["walk"]
    assert _frames_read(progress) < 150


def test_the_pilot_vote_is_a_phase_that_ends_with_its_message(steady: _Capture):
    """The walk's events reach ``on_event`` on the calling thread as it runs: a
    pilot opens the phase ``pilot vote`` inside ``walk`` and ends it with an
    info message naming the sequence, which arrives before the walk ends; the
    phase log keeps the message under the phase. A sequence given a camera
    runs no pilot."""
    short = CaptureSequence(["f_%d.jpg"], steady.sequence.frames[:8])
    events = []
    threads = set()

    def on_event(event):
        threads.add(threading.get_ident())
        events.append(event)

    progress = Progress(on_event=on_event)
    report = pick_images([short], progress=progress)
    assert report["sequences"][0]["pilot_vote"] is not None
    assert threads == {threading.get_ident()}
    said = [
        (type(e).__name__, getattr(e, "phase", None), getattr(e, "text", None))
        for e in events
        if isinstance(e, (Event.Enter, Event.Leave, Event.Message))
    ]
    (message,) = [text for kind, _, text in said if kind == "Message"]
    assert message.startswith("pilot vote on f_%d.jpg: ")
    assert said == [
        ("Enter", "walk", None),
        ("Enter", "pilot vote", None),
        ("Message", None, message),
        ("Leave", "pilot vote", None),
        ("Leave", "walk", None),
    ]
    (info,) = [e for e in events if isinstance(e, Event.Message)]
    assert (info.level, info.depth) == ("info", 2)
    # The frames read are counted as the walk goes, the last count all of
    # them.
    counts = [e.done for e in events if isinstance(e, Event.Count)]
    assert counts == sorted(counts) and counts[-1] == len(report["frames"])
    phases = progress.collected().phases()
    assert [(p.name, p.depth) for p in phases] == [("walk", 0), ("pilot vote", 1)]
    assert phases[1].messages == [("info", message)]

    given = CaptureSequence(
        ["f_%d.jpg"], steady.sequence.frames[:8], camera=_camera(1.0)
    )
    quiet = Progress()
    pick_images([given], progress=quiet)
    assert [p.name for p in quiet.collected().phases()] == ["walk"]
    assert all(not p.messages for p in quiet.collected().phases())


class _Interrupted(Exception):
    """What the test's SIGINT handler raises in place of KeyboardInterrupt."""


class _Token:
    """An object that can be weakly referenced."""


def test_a_handler_raising_after_the_walk_s_last_check_is_raised(tmp_path: Path):
    """A signal handler that raises after the walk's last check of its cancel
    flag still has its exception raised, though the walk then returns a
    report. A one-frame capture's walk reads its frame, reports the count and
    checks for cancellation no more. SIGINT is kept pending, so every
    progress event runs its handler, until the handler sees that count and
    raises."""
    capture = _Capture(tmp_path / "frames", frames=1).write_all()
    progress = Progress()
    raised = 0
    stopped = False

    # A handler that sets SIGINT pending with a call, such as
    # signal.raise_signal, runs again at once, since the interpreter runs
    # pending handlers after each call. So it sets it from C on its way out:
    # dropping a token runs its weakref callback, PyErr_SetInterruptEx, which
    # ignores the weakref it is also called with.
    set_interrupt = ctypes.pythonapi.PyErr_SetInterruptEx
    set_interrupt.argtypes = [ctypes.c_int, ctypes.py_object]
    set_interrupt.restype = ctypes.c_int
    rearm = functools.partial(set_interrupt, signal.SIGINT)

    def handler(signum, frame):
        nonlocal raised
        if stopped:
            return
        if _frames_read(progress) == 1:
            raised += 1
            raise _Interrupted
        token = _Token()
        ref = weakref.ref(token, rearm)  # noqa: F841
        del token

    previous = signal.signal(signal.SIGINT, handler)
    try:
        signal.raise_signal(signal.SIGINT)
        with pytest.raises(_Interrupted):
            pick_images([capture.sequence], progress=progress)
    finally:
        # Run a SIGINT still pending, which now does nothing, before the
        # previous handler comes back.
        stopped = True
        time.sleep(0)
        signal.signal(signal.SIGINT, previous)
    # Raised once, inside the walk, after the frame was read.
    assert raised == 1
    assert _frames_read(progress) == 1


def test_errors_map_to_python_exceptions(tmp_path: Path):
    capture = _Capture(tmp_path / "frames", frames=40).write_all()
    with pytest.raises(ValueError, match="no sequences"):
        pick_images([])
    with pytest.raises(ValueError, match="increasing"):
        frames = capture.sequence.frames
        pick_images([CaptureSequence(["a_%d.jpg"], [frames[1], frames[0]])])
    # A file that is not a .sift file raises the OSError of the format errors,
    # with the path.
    capture.sequence.frames[0].images[0].sift_path.write_bytes(b"not a zip")
    with pytest.raises(OSError, match="frame_0001.jpg.sift"):
        pick_images([capture.sequence])
    # A version 1 file a frame reads is refused by the reader, naming the
    # last release that reads it.
    v1_folder = tmp_path / "v1"
    v1 = _Capture(v1_folder, frames=40).write_all()
    rewrite_sift_as_version_1(v1.sequence.frames[0].images[0].sift_path)
    with pytest.raises(OSError, match="is a version 1 .sift file.*sfmtool 0.4.1"):
        pick_images([v1.sequence])


def test_capture_classes():
    image = CaptureImage("a/frame_0001.jpg", Path("a/f/frame_0001.jpg.sift"))
    assert image.image_path == Path("a/frame_0001.jpg")
    assert image.sift_path == Path("a/f/frame_0001.jpg.sift")
    frame = CaptureFrame(1, [image])
    assert frame.number == 1 and frame.images == (image,)
    sequence = CaptureSequence(["frame_%04d.jpg"], [frame])
    assert sequence.patterns == ["frame_%04d.jpg"]
    assert sequence.frames == (frame,) and len(sequence) == 1
    with pytest.raises(TypeError):
        CaptureFrame(1, ["not an image"])


def test_photographs_extracted_by_the_walk_are_every_one_kept(
    isolated_seoul_bull_17_images: list[Path], tmp_path: Path
):
    """Real images extracted by the walk with the workspace's settings: the
    17 photographs of a walk around a sculpture match their neighbours with
    fewer matches than the floor, so every one is kept; each file is the one
    ``build_sift_files`` writes, and a second run extracts nothing.

    The workspace keeps 512 features an image, where the default of 8192
    keeps 1954 to 2349 of these photographs, so both extractions cut every
    image's features to the cap, and extracting and matching cost about half
    what they do at the default. Neighbouring photographs then keep at most
    144 matches, a quarter of the floor."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    images = []
    for path in isolated_seoul_bull_17_images:
        images.append(Path(shutil.copy(path, workspace / path.name)))
    init_workspace(workspace, max_num_features=512)
    config = load_workspace_config(workspace)
    features = workspace / config["feature_prefix_dir"]
    sequence = CaptureSequence(
        ["seoul_bull_sculpture_%02d.jpg"],
        [
            CaptureFrame(t + 1, [CaptureImage(p, features / f"{p.name}.sift")])
            for t, p in enumerate(images)
        ],
    )
    extract = {
        "feature_options": config["feature_options"],
        "feature_prefix_dir": config["feature_prefix_dir"],
        "concurrent_images": 4,
        "pilot_vote": False,
    }
    report = pick_images([sequence], **extract)
    walk = report["sequences"][0]
    # Every step to the next frame keeps fewer matches than the floor, so
    # every frame is chosen.
    assert all(s["stats"]["matches"] < 600 for s in walk["steps"])
    assert walk["chosen"] == list(range(17))
    read = _read(report)
    # Every frame is read, and each was extracted.
    assert sorted(read) == list(range(17))
    assert report["frames_extracted"] == [True] * 17
    assert report["frames_extracted_unread"] == 0
    assert sorted(p.name for p in features.glob("*.sift")) == sorted(
        f"{p.name}.sift" for p in images
    )

    copies = tmp_path / "copies"
    copies.mkdir()
    copied = [Path(shutil.copy(p, copies / p.name)) for p in images]
    sift_paths, _, _ = build_sift_files(
        copied, config["feature_options"], config["feature_prefix_dir"]
    )
    for image, built in zip(images, sift_paths):
        walked = read_sift(features / f"{image.name}.sift")
        expected = read_sift(built)
        assert walked["metadata"]["feature_count"] == 512
        assert walked["metadata"] == expected["metadata"]
        assert np.array_equal(walked["descriptors"], expected["descriptors"])

    # The four workers took up every frame read, and the walk's thread
    # waited for them.
    times = report["times"]
    assert times["source"]["workers"] == 4
    assert times["source"]["frames"] >= 17
    assert times["waiting_for_frames_seconds"] > 0

    again = pick_images([sequence], **extract)
    assert again["frames_extracted"] == [False] * 17
    # The times differ from run to run; the rest is the same.
    differ = {"frames_extracted", "times"}
    assert {k: v for k, v in again.items() if k not in differ} == {
        k: v for k, v in report.items() if k not in differ
    }
    # The second run's workers found every file up to date.
    assert again["times"]["source"]["seconds"] < times["source"]["seconds"]
