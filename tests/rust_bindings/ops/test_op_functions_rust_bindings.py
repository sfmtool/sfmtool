# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the functions ``sfmtool.ops`` makes from the registry, one per op
that ``ops.run`` runs: each does what ``ops.run`` does, and says of itself what
the op's schema says. That every op has its function, or a reason, is
``tests/test_op_surfaces.py``'s.

The ground truth is read in place and never written.
"""

import _thread
import inspect
import pickle
import pydoc
import queue
import sys

import numpy as np
import pytest

from sfmtool import ops
from sfmtool.fileio import read_image_rgb
from sfmtool.progress import Progress
from sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from tests.conftest import (
    SEOUL_BULL_DIR,
    SEOUL_BULL_GROUND_TRUTH,
    with_shortened_tracks,
)

# For each op, settings that give another result than its defaults.
SETTINGS = {
    "refine_all_normals": {
        "normal": {"op": "grown_plane_normal"},
        "point_indexes": np.array([0, 2]),
    },
    "expand_all_track_views": {"geometry": {"min_relative_zncc": 1.0}},
    "prune_covered_observations": {"footprint_fraction": 2.0, "ratio": 1.5},
}

# What a function takes besides its op's settings, as `ops.run` does.
RUN_ARGUMENTS = [
    name
    for name in inspect.signature(ops.run).parameters
    if name not in ("op_id", "params")
]

FUNCTIONS = [op_id for op_id in ops.OPS if hasattr(ops, op_id)]

# The ops that take the reconstruction of `few_points` with no setting and no built
# file. Resect Image needs both and has a test module of its own, and so have Fill
# Surface Gaps, Build Patch Cover, the calibrations of the colour model and the ops with
# no settings, which are run on other reconstructions.
RUN_AT_DEFAULTS = [
    op_id
    for op_id in FUNCTIONS
    if op_id
    not in (
        "resect_image",
        "fill_surface_gaps",
        "build_patch_cover",
        "calibrate_colour_model",
        "calibrate_uncalibrated_images",
    )
    and ops.op_info(op_id)["defaults"]
]


@pytest.fixture(scope="module")
def ground_truth():
    return SfmrReconstruction.load(str(SEOUL_BULL_GROUND_TRUTH))


@pytest.fixture(scope="module")
def few_points(ground_truth):
    """Six points, and the photographs."""
    recon, _ = with_shortened_tracks(ground_truth)
    images = [read_image_rgb(SEOUL_BULL_DIR / name) for name in recon.image_names]
    return recon, images


@pytest.fixture
def edited(ground_truth):
    return EditedReconstruction(ground_truth)


@pytest.mark.parametrize("op_id", RUN_AT_DEFAULTS)
def test_a_function_gives_what_run_gives(op_id, few_points):
    recon, images = few_points
    edited = EditedReconstruction(recon)
    function = getattr(ops, op_id)
    settings = SETTINGS[op_id]

    done = function(edited, **settings, images=images)
    expected = ops.run(op_id, edited, settings, images=images)
    assert isinstance(done, ops.OpRun)
    assert done.values == expected.values
    assert done.changed == expected.changed
    assert done.outcome == expected.outcome
    assert done.label("bull") == expected.label("bull")
    out, reference = (run.reconstruction.materialize()[0] for run in (done, expected))
    for column in ("normals", "track_image_indexes", "track_point_indexes"):
        np.testing.assert_array_equal(getattr(out, column), getattr(reference, column))

    # The settings reached the op, and none given is every one at its default.
    at_defaults = function(reconstruction=edited, images=images)
    assert at_defaults.values == ops.run(op_id, edited, images=images).values
    assert at_defaults.values != done.values


@pytest.mark.parametrize("op_id", FUNCTIONS)
def test_the_signature_is_the_schemas(op_id):
    function = getattr(ops, op_id)
    parameters = inspect.signature(function).parameters
    defaults = ops.op_info(op_id)["defaults"]
    # A setting named as an argument of the run could not be given.
    assert not set(defaults) & set(RUN_ARGUMENTS)
    assert list(parameters) == ["reconstruction", *defaults, *RUN_ARGUMENTS[1:]]
    # By their text, which tells 2 from 2.0.
    shown = {name: parameters[name].default for name in defaults}
    assert repr(shown) == repr(defaults)
    assert parameters["reconstruction"].default is inspect.Parameter.empty
    for name in [*defaults, *RUN_ARGUMENTS[1:]]:
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    assert all(parameters[name].default is None for name in RUN_ARGUMENTS[1:])


@pytest.mark.parametrize("op_id", FUNCTIONS)
def test_a_function_is_one_of_the_module(op_id):
    function = getattr(ops, op_id)
    assert function.__name__ == op_id
    assert function.__module__ == "sfmtool.ops"
    assert pickle.loads(pickle.dumps(function)) is function
    # `help` shows the arguments and then the docstring, and between them no
    # "method of ... instance", as it does for a builtin bound to an object.
    shown = pydoc.plain(pydoc.render_doc(function))
    assert shown.startswith(f"Python Library Documentation: built-in function {op_id}")
    described = f"{op_id}{inspect.signature(function)}{function.__doc__}"
    assert "".join(described.split()) in "".join(shown.split())


def _squeezed(text):
    return " ".join(text.split())


def _names(defaults):
    """The name of each setting, those in a group included."""
    for name, default in defaults.items():
        yield name
        # An op choice's settings are its op's, and those of one alternative of a
        # setting, as the sampler rule's threshold is, are in the setting's own item.
        if isinstance(default, dict) and not {"op", "kind"} & set(default):
            yield from _names(default)


@pytest.mark.parametrize("op_id", FUNCTIONS)
def test_the_docstring_describes_the_op_and_each_argument(op_id):
    info = ops.op_info(op_id)
    text = getattr(ops, op_id).__doc__
    assert text.startswith(f"{info['title']}.\n\n")
    assert _squeezed(info["doc"]) in _squeezed(text)
    items = [line.strip() for line in text.splitlines()]
    # A setting's name can be in two groups, as `enabled` is, with an item in
    # each.
    names = [*_names(info["defaults"]), *RUN_ARGUMENTS]
    for name in set(names):
        described = sum(item.startswith(f"- ``{name}``") for item in items)
        assert described == names.count(name), name
    assert max(len(line) for line in text.splitlines()) <= 79


def test_the_docstrings_say_the_same_of_the_run_arguments():
    """No function says whether its op reads photographs."""
    ends = {
        getattr(ops, op_id).__doc__.split("- ``images``: ")[1] for op_id in FUNCTIONS
    }
    (end,) = ends
    assert ":class:`~sfmtool.workspace.WorkspaceCache`" in end


def test_the_docstring_gives_type_range_unit_default_and_choices():
    prune = _squeezed(ops.prune_covered_observations.__doc__)
    assert (
        "- ``min_fine_radius_px`` (float, ``0.0..``, px, default ``1.0``): "
        "The smallest projected radius" in prune
    )
    expand = _squeezed(ops.expand_all_track_views.__doc__)
    assert "- ``enabled`` (bool, default ``True``): Ask the geometry" in expand
    refine = _squeezed(ops.refine_all_normals.__doc__)
    assert "- ``point_indexes`` (list of int or None, default ``None``)" in refine
    for paragraph in ops.op_help("refine_all_normals", "normal").split("\n\n"):
        op_id, good_for = paragraph.split(": ", 1)
        op_id = op_id.removesuffix(" (the default)")
        assert f"- ``{op_id}``: {_squeezed(good_for)}" in refine


@pytest.mark.parametrize(
    "settings, says",
    [
        ({"radius": 1}, "`radius`: unknown key; the keys here"),
        ({"ratio": 0.5}, "`ratio`: 0.5 is outside the range"),
        ({"footprint_fraction": 0}, "the footprint fraction must be"),
    ],
)
def test_a_setting_the_op_refuses_is_named_by_its_keyword(edited, settings, says):
    """Before the run starts, which the cancelled progress would stop."""
    progress = Progress()
    progress.cancel()
    with pytest.raises(ops.OpRefusedError) as raised:
        ops.prune_covered_observations(edited, **settings, progress=progress)
    assert says in str(raised.value)
    assert "params" not in str(raised.value)


def test_a_setting_inside_a_group_is_named_by_its_path(edited):
    with pytest.raises(ops.OpRefusedError, match="`geometry.reach`: unknown key"):
        ops.expand_all_track_views(edited, geometry={"reach": 1})


class _Calls:
    """A settings value that calls ``then`` as it is read."""

    def __init__(self, value, then):
        self.value, self.then = value, then

    def tolist(self):
        self.then()
        return self.value


def test_a_group_that_changes_while_it_is_read_is_read_as_it_was(edited):
    group = {}
    group["min_relative_zncc"] = _Calls(2.0, lambda: group.update(a=1, b=2))
    says = "`geometry.min_relative_zncc`: 2.0 is outside the range"
    with pytest.raises(ops.OpRefusedError, match=says):
        ops.expand_all_track_views(edited, geometry=group)
    group = {}
    group["min_relative_zncc"] = _Calls(2.0, lambda: group.update(a=1, b=2))
    with pytest.raises(ops.OpRefusedError, match="outside the range"):
        ops.run("expand_all_track_views", edited, {"geometry": group})


def test_a_list_that_changes_while_it_is_read_is_read_as_it_was(edited):
    past = edited.index_bound
    indexes = []
    indexes.append(_Calls(past, lambda: indexes.append("late")))
    with pytest.raises(ops.OpRefusedError, match=f"no point {past}"):
        ops.refine_all_normals(edited, point_indexes=indexes)


def test_keywords_that_change_while_they_are_read_are_read_as_they_were(
    edited, monkeypatch
):
    """``start_new_thread`` passes on the caller's own dict, where a call with
    ``**`` makes a new one."""
    raised = queue.Queue()
    monkeypatch.setattr(sys, "unraisablehook", lambda args: raised.put(args.exc_value))
    keywords = {}
    keywords["ratio"] = _Calls(0.5, lambda: keywords.update(a=1, b=2))
    _thread.start_new_thread(ops.prune_covered_observations, (edited,), keywords)
    error = raised.get(timeout=30)
    assert isinstance(error, ops.OpRefusedError), repr(error)
    assert "`ratio`: 0.5 is outside the range" in str(error)


def test_the_run_arguments_reach_the_run(edited):
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        ops.prune_covered_observations(edited, progress=progress)
    # A run takes one image per image.
    with pytest.raises(ValueError, match="images") as given:
        ops.expand_all_track_views(edited, images=[])
    assert not isinstance(given.value, ops.OpRefusedError)
    with pytest.raises(TypeError, match="not an instance of 'WorkspaceCache'"):
        ops.expand_all_track_views(edited, cache=3)


def test_a_call_with_the_wrong_arguments_is_a_type_error(edited):
    prune = ops.prune_covered_observations
    with pytest.raises(TypeError, match=r"^prune_covered_observations\(\) missing"):
        prune()
    with pytest.raises(TypeError, match="takes 1 positional argument but 2 were"):
        prune(edited, 3)
    with pytest.raises(TypeError, match="multiple values for argument 'recon"):
        prune(edited, reconstruction=edited)
    with pytest.raises(TypeError, match="`ratio` is a object"):
        prune(edited, ratio=object())
    # The words `ops.run` has for an object of another type.
    with pytest.raises(TypeError) as from_run:
        ops.run("prune_covered_observations", 3)
    with pytest.raises(TypeError) as from_function:
        prune(3)
    assert str(from_function.value) == str(from_run.value)
    assert from_function.value.__notes__ == from_run.value.__notes__
