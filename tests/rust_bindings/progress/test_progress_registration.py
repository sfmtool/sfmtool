# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Registration coverage for `_sfmtool.progress`."""

import sfmtool._sfmtool.progress as progress

_EXPECTED_CLASSES = (
    "Collected",
    "Count",
    "Event",
    "LoggedPhase",
    "Phase",
    "Progress",
    "StageCount",
)

# Test support for `run` and `kernel_err`, which the tests of this module call.
_EXPECTED_FUNCTIONS = ("_kernel_err_cases", "_replay")

_EVENT_VARIANTS = ("Enter", "Leave", "Message", "Status", "Count", "Fraction", "Value")

_EXPECTED_METHODS = {
    "Progress": (
        "phase",
        "detail_phase",
        "message",
        "set_status_message",
        "count",
        "set_fraction",
        "value",
        "wants",
        "split",
        "split_evenly",
        "silenced",
        "tapped",
        "forward",
        "detailed",
        "cancel",
        "check_cancel",
        "collected",
    ),
    "Phase": ("__enter__", "__exit__", "note", "abandon"),
    "Collected": ("count", "counts", "fraction", "status", "values", "phases"),
}


def test_all_progress_bindings_registered():
    """Every expected class, method, function and event variant is on
    `_sfmtool.progress`, and nothing else is."""
    assert sorted(progress.__all__) == sorted(_EXPECTED_CLASSES + _EXPECTED_FUNCTIONS)
    for name in _EXPECTED_CLASSES:
        assert isinstance(getattr(progress, name), type), f"{name} is not a class"
    for name, methods in _EXPECTED_METHODS.items():
        for method in methods:
            assert callable(getattr(getattr(progress, name), method, None)), (
                f"{name}.{method} is missing"
            )
    for name in _EXPECTED_FUNCTIONS:
        assert callable(getattr(progress, name)), f"{name} is not callable"
    # `Phase` is a `Progress`, as Rust's `Phase` derefs to one, and each
    # event variant is a class of its own under `Event`.
    assert issubclass(progress.Phase, progress.Progress)
    for variant in _EVENT_VARIANTS:
        cls = getattr(progress.Event, variant)
        assert isinstance(cls, type), f"Event.{variant} is not a class"
        assert issubclass(cls, progress.Event), f"Event.{variant} is not an Event"


def test_progress_submodule_public_name():
    """The submodule reports its public `__name__` so binding objects'
    `__module__` reads `sfmtool.progress`."""
    assert progress.__name__ == "sfmtool.progress"
    for name in _EXPECTED_CLASSES + _EXPECTED_FUNCTIONS:
        assert getattr(progress, name).__module__ == "sfmtool.progress"
