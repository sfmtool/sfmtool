# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests that `sfmtool` and `sfm` load their Python submodules on first use.

`sfmtool/__init__.py` binds the names of its Python submodules on first
attribute access, and `sfm` imports a command's module only when the command is
looked up. The checks of what gets imported run in a fresh interpreter, so this
process's own imports do not count.
"""

import ast
import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import click
from click.testing import CliRunner

import sfmtool
import sfmtool._commands
from sfmtool.cli import COMMANDS, main

HEAVY = ("pycolmap", "cv2", "numpy")


def _imported_after(code: str) -> list[str]:
    """Run `code` in a fresh interpreter and return the modules among `HEAVY`
    and the `sfmtool._commands` modules that it imported."""
    script = (
        "import sys\n"
        f"{code}\n"
        f"print(sorted(m for m in sys.modules if m in {HEAVY!r} "
        "or m.startswith('sfmtool._commands.')))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    return eval(result.stdout.strip().splitlines()[-1])


def test_import_sfmtool_imports_no_heavy_library():
    assert _imported_after("import sfmtool") == []


def test_sfm_help_imports_no_command_module():
    code = (
        "from sfmtool.cli import main\n"
        "try:\n"
        "    main(['--help'])\n"
        "except SystemExit:\n"
        "    pass"
    )
    assert _imported_after(code) == []


def test_running_a_command_imports_only_its_module():
    code = (
        "from sfmtool.cli import main\n"
        "try:\n"
        "    main(['ws', '--help'])\n"
        "except SystemExit:\n"
        "    pass"
    )
    assert _imported_after(code) == ["sfmtool._commands.ws"]


def test_no_command_module_imports_another_command_s_module():
    """Importing a command's module loads no other command's module, only the
    shared helpers whose names start with `_`. All the modules are imported in
    one fresh interpreter, each after the command modules imported before it
    are dropped from `sys.modules`."""
    modules = sorted({c[2] for c in COMMANDS})
    script = (
        "import importlib, sys\n"
        "prefix = 'sfmtool._commands.'\n"
        "def commands():\n"
        "    return {m for m in sys.modules\n"
        "            if m.startswith(prefix) and not m[len(prefix):].startswith('_')}\n"
        "found = {}\n"
        f"for name in {modules!r}:\n"
        "    for m in commands():\n"
        "        del sys.modules[m]\n"
        "    importlib.import_module(prefix + name)\n"
        "    others = sorted(commands() - {prefix + name})\n"
        "    if others:\n"
        "        found[name] = others\n"
        "print(found)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    assert eval(result.stdout.strip().splitlines()[-1]) == {}


def test_reading_a_name_imports_its_submodule():
    assert "numpy" in _imported_after("from sfmtool import get_sift_path_for_image")


def test_star_import_and_sample_public_names():
    namespace = {}
    exec("from sfmtool import *", namespace)
    for name in (
        "THUMBNAIL_SIZE",
        "build_profile",
        "expand_paths",
        "get_sift_path_for_image",
        "image_files_to_sift_files",
        "extract_sift_with_colmap",
        "extract_sift_with_opencv",
        "resample_atlas_to_equirect",
    ):
        assert name in namespace, name
        assert namespace[name] is getattr(sfmtool, name)
    assert set(sfmtool.__all__) <= set(namespace)


def test_root_binds_no_binding_flat():
    """A binding is read from its module, not from the package root: once
    imported, the root binds the two root-level extension names and nothing
    else public, and `__all__` adds only the names of `_LAZY_NAMES` and the
    submodules of `_LAZY_SUBPACKAGES`. Run in a fresh interpreter, since any
    submodule imported earlier in this process is bound on the root too."""
    script = (
        "import sfmtool\n"
        "print(sorted(n for n in vars(sfmtool) if not n.startswith('_')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    bound = eval(result.stdout.strip().splitlines()[-1])
    assert bound == ["THUMBNAIL_SIZE", "build_profile"]
    assert set(sfmtool.__all__) == (
        set(bound) | set(sfmtool._LAZY) | set(sfmtool._LAZY_SUBPACKAGES)
    )
    for name in (
        "SfmrReconstruction",
        "RangeExpr",
        "read_sfmr",
        "match_image_pair",
        "SiftFile",
        "write_sift",
    ):
        assert not hasattr(sfmtool, name), name


def test_binding_modules_are_package_attributes():
    """Each public binding module is reachable as an attribute after `import
    sfmtool`, in a fresh interpreter, without importing a heavy library."""
    code = (
        "import sfmtool\n"
        "for name in ('analysis', 'bench', 'explorer', 'fileio', 'flow', 'geometry',\n"
        "             'matching', 'ops', 'patches', 'photographs', 'progress',\n"
        "             'reconstruction', 'spatial', 'spherical', 'workspace'):\n"
        "    assert getattr(sfmtool, name).__name__ == f'sfmtool.{name}', name\n"
        "assert callable(sfmtool.fileio.read_sfmr)"
    )
    assert _imported_after(code) == []


def test_lazy_names_resolve_to_their_submodules():
    from sfmtool._workspace import init_workspace
    from sfmtool.sift.extract import image_files_to_sift_files
    from sfmtool.sift.file import get_sift_path_for_image

    assert sfmtool.get_sift_path_for_image is get_sift_path_for_image
    assert sfmtool.image_files_to_sift_files is image_files_to_sift_files
    assert sfmtool.init_workspace is init_workspace
    assert sfmtool.sift.__name__ == "sfmtool.sift"
    assert sfmtool.rig.__name__ == "sfmtool.rig"


def test_dir_lists_every_public_name():
    listed = set(dir(sfmtool))
    assert set(sfmtool.__all__) <= listed
    assert {
        "draw_sift_features",
        "extract_sift_with_opencv",
        "sift",
        "fileio",
    } <= listed


def test_unknown_name_raises_attribute_error():
    assert not hasattr(sfmtool, "no_such_name")


def test_command_table_matches_the_commands():
    """Each lazily added command is defined where the table says, under the
    table's name, and the table's one-line help is the command's own."""
    ctx = click.Context(main)
    for name, _category, _module, _attribute, _short_help in COMMANDS:
        command = main.get_command(ctx, name)
        assert command is not None, name
        assert command.name == name
        for limit in (30, 45, 80, 1000):
            assert main.command_short_help(ctx, name, limit) == (
                command.get_short_help_str(limit)
            ), (name, limit)
    assert set(main.list_commands(ctx)) == {c[0] for c in COMMANDS} | {"version"}


def test_type_checking_imports_match_the_lazy_names():
    """The `if TYPE_CHECKING:` imports in `sfmtool/__init__.py`, which type
    checkers read, name the same names from the same modules as `_LAZY_NAMES`
    and `_LAZY_SUBPACKAGES`, which `__getattr__` reads."""
    tree = ast.parse(Path(sfmtool.__file__).read_text(encoding="utf-8"))
    (block,) = [
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
    ]
    imported = set()
    for node in block.body:
        assert isinstance(node, ast.ImportFrom), ast.dump(node)
        for alias in node.names:
            assert alias.asname is None, alias.name
            imported.add((node.module, alias.name))
    expected = {
        (module, name)
        for module, names in sfmtool._LAZY_NAMES.items()
        for name in names
    } | {("sfmtool", name) for name in sfmtool._LAZY_SUBPACKAGES}
    assert imported == expected


def test_every_command_module_command_has_a_row():
    """Every Click command defined at the top level of a `sfmtool._commands`
    module is a row of `COMMANDS` or a sub-command of one, so a new command
    module without a row fails here rather than going missing from `sfm`."""
    defined = {}
    for info in pkgutil.iter_modules(sfmtool._commands.__path__):
        module = importlib.import_module(f"sfmtool._commands.{info.name}")
        for attribute, value in vars(module).items():
            if (
                isinstance(value, click.Command)
                and getattr(value.callback, "__module__", None) == module.__name__
            ):
                defined[(module.__name__, attribute)] = value
    reachable = set()
    pending = [
        getattr(importlib.import_module(f"sfmtool._commands.{c[2]}"), c[3])
        for c in COMMANDS
    ]
    while pending:
        command = pending.pop()
        reachable.add(command)
        if isinstance(command, click.Group):
            pending.extend(command.commands.values())
    missing = sorted(key for key, cmd in defined.items() if cmd not in reachable)
    assert missing == []


def test_rows_category_is_the_help_section():
    """Each command is listed in `sfm --help` under its row's category."""
    output = CliRunner().invoke(main, ["--help"], terminal_width=200).output
    section = None
    listed = {}
    for line in output.splitlines():
        if line.endswith(" Commands:"):
            section = line.removesuffix(" Commands:")
        elif section and line.startswith("  ") and line.strip():
            listed[line.split()[0]] = section
    assert listed == {c[0]: c[1] for c in COMMANDS} | {"version": "Other"}


def test_unknown_command_suggests_from_every_command():
    """The suggestion for a misspelled command comes from every command name,
    not only the ones looked up so far."""
    code = "from sfmtool.cli import main\nmain(['solv'], prog_name='sfm')"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 2
    assert "Error: No such command 'solv'. Did you mean 'solve'?" in result.stderr


def _calls_run_at_import(tree: ast.Module) -> list[ast.Call]:
    """The calls in `tree` that run when the module is imported: everything
    outside function bodies, lambda bodies and decorators."""
    calls = []
    pending = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pending.extend(d for d in node.args.defaults + node.args.kw_defaults if d)
            continue
        if isinstance(node, ast.Lambda):
            pending.extend(d for d in node.args.defaults + node.args.kw_defaults if d)
            continue
        if isinstance(node, ast.ClassDef):
            pending.extend(node.bases + node.keywords + node.body)
            continue
        if isinstance(node, ast.Call):
            calls.append(node)
        pending.extend(ast.iter_child_nodes(node))
    return calls


def test_command_modules_call_nothing_at_import():
    """A `sfmtool._commands` module calls nothing at import beyond the
    decorators that define its commands, so looking up a command does no work
    before the command runs."""
    found = []
    for path in sorted(Path(sfmtool._commands.__path__[0]).glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found += [
            f"{path.name}:{call.lineno}: {ast.unparse(call)}"
            for call in _calls_run_at_import(tree)
        ]
    assert found == []
