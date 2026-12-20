# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The rule for which files are photographs, `PHOTOGRAPH_EXTENSIONS`, is stated
once, in `sfmtool_core::workspace`, and every command reads the bound tuple
rather than a copy of its own."""

import importlib
import re
from pathlib import Path

import pytest

from sfmtool._filenames import expand_paths, has_extension
from sfmtool.workspace import PHOTOGRAPH_EXTENSIONS

ROOT = Path(__file__).resolve().parents[3]

# The one file that states the rule.
RULE_FILE = Path("crates/sfmtool-core/src/workspace/photograph_files.rs")

# Two image extensions side by side in a tuple, list, set or array literal,
# with or without the leading `.`: the shape of a copy of the rule.
EXTENSION_LIST = re.compile(
    r"""["']\.?(png|jpe?g|tiff?|bmp)["']\s*,\s*["']\.?(png|jpe?g|tiff?|bmp)["']""",
    re.IGNORECASE,
)


@pytest.mark.parametrize(
    "module",
    [
        "sfmtool._commands.sift",
        "sfmtool._commands.match",
        "sfmtool._commands.solve",
        "sfmtool._commands.pick_images",
        "sfmtool._commands.estimate_intrinsics",
        "sfmtool._commands.inspect",
        "sfmtool.camrig.from_rig_config",
        "sfmtool._commands.motion",
        "sfmtool.camrig.create",
        "sfmtool._video_frames",
    ],
)
def test_each_module_reads_the_bound_rule(module):
    """The module's name for the rule is the binding's own tuple."""
    assert (
        importlib.import_module(module).PHOTOGRAPH_EXTENSIONS is PHOTOGRAPH_EXTENSIONS
    )


def test_no_source_file_holds_a_copy_of_the_rule():
    """No Python module of the package and no Rust file of the workspace but
    the one that states the rule lists image extensions side by side, so the
    viewer and the commands cannot come to disagree about which files are
    photographs."""
    copies = []
    files = [
        *sorted((ROOT / "src" / "sfmtool").rglob("*.py")),
        *sorted((ROOT / "crates").rglob("*.rs")),
    ]
    for path in files:
        relative = path.relative_to(ROOT)
        if relative == RULE_FILE:
            continue
        # The whole text at once, so a literal laid out one item per line is
        # found too.
        text = path.read_text(encoding="utf-8")
        for match in EXTENSION_LIST.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            copies.append(f"{relative.as_posix()}:{line}: {match.group(0)!r}")
    assert copies == []
    # The scan reads the file that states the rule, and finds it there.
    rule_text = (ROOT / RULE_FILE).read_text(encoding="utf-8")
    assert EXTENSION_LIST.search(rule_text) is not None


def test_the_extensions_are_the_six_image_formats():
    assert PHOTOGRAPH_EXTENSIONS == (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def test_a_photograph_is_chosen_by_its_extension_in_any_case():
    assert has_extension(Path("images/DSC_0001.JPG"), PHOTOGRAPH_EXTENSIONS)
    assert has_extension(Path("images/a.Jpeg"), PHOTOGRAPH_EXTENSIONS)
    assert has_extension(Path("images/scan.TIF"), PHOTOGRAPH_EXTENSIONS)
    assert has_extension(Path("images/scan.tiff"), PHOTOGRAPH_EXTENSIONS)
    assert has_extension(Path("images/scan.Bmp"), PHOTOGRAPH_EXTENSIONS)
    assert not has_extension(Path("images/a.jpg.sift"), PHOTOGRAPH_EXTENSIONS)
    assert not has_extension(Path("images/a.webp"), PHOTOGRAPH_EXTENSIONS)


def test_a_directory_expands_to_every_photograph_format(tmp_path):
    """The directory expansion `sfm sift`, `match`, `solve` and the rest share
    takes a `.tif`, `.tiff` and `.bmp` beside the `.png`, `.jpg` and `.jpeg`,
    and nothing else."""
    names = ["a.jpg", "b.JPEG", "c.png", "d.TIF", "e.tiff", "f.bmp"]
    for name in [*names, "g.webp", "a.jpg.sift", "notes.txt"]:
        (tmp_path / name).write_bytes(b"")
    found = expand_paths([tmp_path], extensions=PHOTOGRAPH_EXTENSIONS)
    assert sorted(p.name for p in found) == sorted(names)
