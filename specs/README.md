# Design Specifications

The authoritative design documents for sfmtool. Read the relevant spec before
making a non-trivial change, and update it when behaviour diverges.

Each directory mirrors the code it describes, so the path to a spec is
predictable from the path to its implementation.

New specs start from [TEMPLATE.md](TEMPLATE.md), whose default section order is
purpose, the public Rust interface and why it is shaped that way, the theory,
then implementation notes. It is a starting point rather than a form — depart
from it where the subject is served better. What holds either way: the opening
paragraph reads for someone who has read no other spec, a caller can find out
what to call without wading through a derivation, and a spec describes what the
code *is* — write a change proposal in `drafts/` and convert it before filing.

[GLOSSARY.md](GLOSSARY.md) holds the words this project has settled on, what
each was chosen over and why. Read it before naming a function, a wire tool, a
field or a user-facing string. A glossary entry outranks a count of which
spelling is currently more common, which is the whole reason it is written down:
a majority cannot tell a word that won on merit from one that won by being
written first, nor a migration in progress from drift.

[STANDARDS.md](STANDARDS.md) holds the quality standards every library
function, binding, Python module, source file, test and spec is held to,
from interface contracts to how names and modules are laid out and what every
build must pass: the rule, its reason, how to check code against it and what
is out of scope. `audit-hygiene` and `audit-specs`
check against it, and an implementer or auditor of a change reads it. When
code breaks a standard, the fix is in the code, not in a spec that describes the breach.

Location encodes lifecycle, so a standing spec carries no `**Status:**` line: a
draft in `drafts/` opens with `**Status:** Draft`, and everything else opens with
its purpose paragraph. A part that is specified but unbuilt is a present-tense
sentence in the standing spec plus an amendment draft it links, never an inline
marker. The pointer at the implementing code lives in the spec's interface
section, with repo paths written as relative Markdown links.

| Directory | Describes | Organized by |
|-----------|-----------|--------------|
| [cli/](cli/README.md) | Every `sfm` subcommand — flags, behaviour, output | the `--help` category the command is registered under in `cli.py` |
| [core/](core/README.md) | The algorithms in `sfmtool-core`, and the Python pipelines that drive them | one subdirectory per `crates/sfmtool-core/src/` module |
| [formats/](formats/README.md) | The on-disk file formats | one file per format crate |
| [gui/](gui/README.md) | The SfM Explorer viewer (`sfm-explorer`) | flat |
| [workspace/](workspace/README.md) | Workspace layout and its config files | flat |
| [drafts/](drafts/README.md) | Proposals, and the specified-but-unbuilt parts of standing specs | flat; an amendment draft names the spec it amends |
| [research/](research/README.md) | Background studies of how other software solves a problem sfmtool also has — not specs, and describing no code here | flat; each study names the spec it informed |

[python-bindings.md](python-bindings.md) maps each submodule of the compiled
`sfmtool._sfmtool` extension, and each source file of the `sfmtool-py` crate
that builds it, to the spec that describes what its bindings do.

[python-progress.md](python-progress.md) describes `sfmtool.progress`, the
Python binding of the `Progress` parameter: how a Python caller receives a
call's events while it runs, reads what was reported, reports from Python and
cancels, and how a binding runs its call under one.

[params.md](params.md) describes `sfmtool-params` and its `Params` derive: the
schema of a settings struct (each field's wire name, doc comment, field type,
default, unit and range), its conversion to and from JSON, its checks with
errors that name the field by its path, the JSON Schema an MCP tool
publishes, and the property sheet model, the rows a form of the settings
shows and the edits it applies to the value, the `Values` derive a report's
schema comes from, and the op choice field type. It is a built part of
[drafts/operations.md](drafts/operations.md).

[ops.md](ops.md) describes `sfmtool-ops`: an operation defined once, with
its params, its ports and their object types, and its values; the
type-erased `DynOp` a surface calls; the registry of ops and of op
families; and the ops built so far, the two bench normal steps, Refine
All Normals, which chooses one of them, Expand All Track Views, Prune
Covered Observations, Resect Image, Convert to Patch Surfaces, Drop Patch
Surfaces, Drop Colour Model, Fill Surface Gaps, Build Patch Cover, Calibrate
Colour Model and Calibrate Images Not Calibrated. It is a built
part of [drafts/operations.md](drafts/operations.md).
