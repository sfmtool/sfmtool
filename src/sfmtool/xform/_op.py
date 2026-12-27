# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""An op of the registry as an ``sfm xform`` operation.

``OpTransform`` runs any op that ``sfmtool.ops.run`` takes, by its id. An
option of ``sfm xform`` that runs one names the op in ``_arg_parser.py`` and
needs no other code. See ``specs/ops.md`` § "The surfaces".
"""

import click

from .._progress import _poll_counts
from .._sfmtool.ops import OpRefusedError, op_info, parse_op_text, run
from .._sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction
from ..progress import Event


class OpTransform:
    """Run the op ``op_id`` with ``settings``, its settings in the text form
    ``[KEY=VALUE][,KEY=VALUE]...``, the defaults when empty.

    ``setting`` names the one setting of the op that ``settings`` gives, where
    its value is itself an op: ``settings`` is then ``[OP][,KEY=VALUE]...``.

    Raises ``ValueError`` for a setting the op does not take. :meth:`apply`
    raises ``click.UsageError`` where the op refuses to run on the
    reconstruction.
    """

    def __init__(self, op_id: str, settings: str = "", setting: str | None = None):
        self.op_id = op_id
        self.setting = setting
        # The settings the text gives; the op's defaults stand for the others.
        self.params = parse_op_text(op_id, settings, setting=setting)
        # `apply_transforms` passes such a step the run's photograph cache.
        self.reads_photographs = "photographs" in op_info(op_id)["reads"]

    def apply(self, recon: SfmrReconstruction, cache=None) -> SfmrReconstruction:
        # The run echoes what it counts every few seconds and the caches of the
        # workspace that it builds, and Ctrl-C stops it:
        # the binding runs Python's signal handlers while it waits, and raises
        # their KeyboardInterrupt.
        try:
            with _poll_counts(print, on_event=_print_builds) as progress:
                done = run(
                    self.op_id,
                    EditedReconstruction(recon),
                    self.params,
                    cache=cache,
                    progress=progress,
                )
        except OpRefusedError as e:
            # The chain does not fit this reconstruction, a usage error. Any
            # other exception, as for a photograph of another size, is a
            # failure of the step.
            message = str(e)
            if recon.feature_source == "sift_files":
                message += (
                    " (this is a sift_files reconstruction; "
                    "`sfm xform --to-embedded-patches` converts it)"
                )
            raise click.UsageError(message) from e
        print(f"  {done.outcome}")
        return done.reconstruction.materialize()[0] if done.changed else recon

    def description(self) -> str:
        title = op_info(self.op_id)["title"].capitalize()
        if self.setting is None:
            given = _given(self.params, op_info(self.op_id)["defaults"])
        else:
            choice = self.params[self.setting]
            defaults = op_info(choice["op"])["defaults"]
            given = [choice["op"], *_given(choice["params"], defaults)]
        return f"{title} ({', '.join(given)})" if given else title


def _print_builds(event: Event) -> None:
    """Print the start of each phase that builds a SIFT cache the workspace is
    missing, which can take longer than the run itself, and what the run warns
    of, such as why it extracts no features."""
    match event:
        case Event.Enter(phase="build SIFT features" | "build SIFT index" as phase):
            print(f"  {phase}...")
        case Event.Message(level="warn", text=text):
            print(f"  Warning: {text}")


def _given(params: dict, defaults: dict, group: str = "") -> list[str]:
    """The settings in ``params`` as the text form writes them, in the order
    of ``defaults``, a setting of a group after its group's name and a dot."""
    pairs = []
    for key in defaults:
        if key not in params:
            continue
        value = params[key]
        if isinstance(value, dict) and isinstance(defaults[key], dict):
            pairs += _given(value, defaults[key], f"{group}{key}.")
        else:
            if isinstance(value, bool):
                value = "on" if value else "off"
            elif value is None:
                value = "none"
            pairs.append(f"{group}{key}={value}")
    return pairs
