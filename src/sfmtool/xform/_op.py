# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""An op of the registry as an ``sfm xform`` operation.

``OpTransform`` runs any op that ``sfmtool.ops.run`` takes, by its id. An
option of ``sfm xform`` that runs one names the op in ``_arg_parser.py`` and
needs no other code. See ``specs/ops.md`` § "The surfaces".
"""

from .._sfmtool.ops import op_info, parse_op_text, run
from .._sfmtool.reconstruction import EditedReconstruction, SfmrReconstruction


class OpTransform:
    """Run the op ``op_id`` with ``settings``, its settings in the text form
    ``[KEY=VALUE][,KEY=VALUE]...``, the defaults when empty.

    Raises ``ValueError`` for a setting the op does not take.
    """

    def __init__(self, op_id: str, settings: str = ""):
        self.op_id = op_id
        # The settings the text gives; the op's defaults stand for the others.
        self.params = parse_op_text(op_id, settings)

    def apply(self, recon: SfmrReconstruction) -> SfmrReconstruction:
        done = run(self.op_id, EditedReconstruction(recon), self.params)
        print(f"  {done.outcome}")
        return done.reconstruction.materialize()[0] if done.changed else recon

    def description(self) -> str:
        info = op_info(self.op_id)
        title = info["title"].capitalize()
        given = [f"{k}={self.params[k]}" for k in info["defaults"] if k in self.params]
        return f"{title} ({', '.join(given)})" if given else title
