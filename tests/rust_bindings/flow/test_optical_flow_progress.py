# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The flow functions' ``progress``: what it receives and how it stops them."""

import numpy as np
import pytest

from sfmtool.flow import (
    compute_optical_flow,
    compute_optical_flow_timed,
    compute_optical_flow_with_init,
)
from sfmtool.progress import Event, Progress

from tests.conftest import cancel_as_called, ctrl_c_as_called

# Levels 3 to 1 of a 131 x 99 image: 16 x 12, 32 x 24 and 65 x 49 pixels.
_LEVELS = {"finest_scale": 1, "coarsest_scale": 3}
_TOTAL = 192 + 768 + 3185
_COUNTS = [(192, _TOTAL), (192 + 768, _TOTAL), (_TOTAL, _TOTAL)]


def _pair(width=131, height=99) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    a, b = (
        np.round(255 * (0.5 + 0.2 * np.sin(0.4 * (x - dx)) + 0.2 * np.cos(0.33 * y)))
        for dx in (0.0, 1.5)
    )
    return a.astype(np.uint8), b.astype(np.uint8)


def _plain(a, b, **kwargs):
    return compute_optical_flow(a, b, use_gpu=False, **_LEVELS, **kwargs)


def _timed(a, b, **kwargs):
    timing = compute_optical_flow_timed(a, b, use_gpu=False, **_LEVELS, **kwargs)
    return timing["flow_u"], timing["flow_v"]


def _with_init(a, b, **kwargs):
    zero = np.zeros(a.shape, np.float32)
    return compute_optical_flow_with_init(
        a, b, zero, zero, use_gpu=False, **_LEVELS, **kwargs
    )


# The binding each one calls, by the name a profile hook sees.
_NAMES = {
    _plain: "compute_optical_flow",
    _timed: "compute_optical_flow_timed",
    _with_init: "compute_optical_flow_with_init",
}
_FLOWS = pytest.mark.parametrize("flow", [_plain, _timed, _with_init])


@_FLOWS
def test_progress_counts_pixels_and_changes_no_flow(flow):
    a, b = _pair()
    events = []
    got = flow(a, b, progress=Progress(on_event=events.append))
    counts = [e for e in events if isinstance(e, Event.Count)]
    assert [(e.done, e.total) for e in counts] == _COUNTS
    assert {e.unit for e in counts} == {"pixels"}
    # Nothing but the counts and the fraction each one sets.
    fractions = [e.of_whole for e in events if isinstance(e, Event.Fraction)]
    assert fractions == pytest.approx([done / total for done, total in _COUNTS])
    assert len(events) == len(counts) + len(fractions)
    for with_progress, without in zip(got, flow(a, b), strict=True):
        np.testing.assert_array_equal(with_progress, without)


# A small image's flow runs on the calling thread, which runs the signal
# handlers when the first level is counted. A larger one's runs on a thread of
# its own, and the handlers run before it starts.
_SIZES = pytest.mark.parametrize(
    ("size", "counted"),
    [((131, 99), 192), ((640, 480), None)],
    ids=["calling_thread", "own_thread"],
)


def _counted(progress):
    count = progress.collected().count()
    return None if count is None else count.done


@_SIZES
@_FLOWS
def test_a_cancel_during_the_call_stops_the_flow(flow, size, counted):
    """The cancel lands after the binding's own check of it, so
    ``InterruptedError`` is the kernel's answer, given before it counts
    another level."""
    a, b = _pair(*size)
    progress = Progress()
    ended = cancel_as_called(
        _NAMES[flow], progress, lambda: flow(a, b, progress=progress)
    )
    assert ended == ["c_exception"]
    assert _counted(progress) == counted


@pytest.mark.parametrize("given", [False, True], ids=["no_progress", "progress"])
@_SIZES
@_FLOWS
def test_ctrl_c_stops_the_flow(flow, size, counted, given):
    """A SIGINT pending as the call starts has its handler's exception raised
    from the call, with or without a ``Progress``."""
    a, b = _pair(*size)
    progress = Progress() if given else None
    ended = ctrl_c_as_called(_NAMES[flow], lambda: flow(a, b, progress=progress))
    assert ended == ["c_exception"]
    if given:
        assert _counted(progress) == counted
