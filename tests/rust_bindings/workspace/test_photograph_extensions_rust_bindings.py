# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The two rules for which files are photographs, `PHOTOGRAPH_EXTENSIONS` and
`IMAGE_FILE_EXTENSIONS`, are stated once, in `sfmtool_core::workspace`, and
every command reads the bound tuples rather than a copy of its own."""

import importlib
import re
from pathlib import Path

import pytest

from sfmtool._filenames import has_extension
from sfmtool.workspace import IMAGE_FILE_EXTENSIONS, PHOTOGRAPH_EXTENSIONS

ROOT = Path(__file__).resolve().parents[3]

# The one file that states the rules.
RULE_FILE = Path("crates/sfmtool-core/src/workspace/photograph_files.rs")

# Two image extensions side by side in a tuple, list, set or array literal,
# with or without the leading `.`: the shape of a copy of either rule.
EXTENSION_LIST = re.compile(
    r"""["']\.?(png|jpe?g|tiff?|bmp)["']\s*,\s*["']\.?(png|jpe?g|tiff?|bmp)["']""",
    re.IGNORECASE,
)


@pytest.mark.parametrize(
    ("module", "rule"),
    [
        ("sfmtool._commands.sift", "PHOTOGRAPH_EXTENSIONS"),
        ("sfmtool._commands.match", "PHOTOGRAPH_EXTENSIONS"),
        ("sfmtool._commands.solve", "PHOTOGRAPH_EXTENSIONS"),
        ("sfmtool._commands.pick_images", "PHOTOGRAPH_EXTENSIONS"),
        ("sfmtool._commands.estimate_intrinsics", "PHOTOGRAPH_EXTENSIONS"),
        ("sfmtool._commands.inspect", "PHOTOGRAPH_EXTENSIONS"),
        ("sfmtool.camrig.from_rig_config", "PHOTOGRAPH_EXTENSIONS"),
        ("sfmtool._commands.motion", "IMAGE_FILE_EXTENSIONS"),
        ("sfmtool.camrig.create", "IMAGE_FILE_EXTENSIONS"),
        ("sfmtool._video_frames", "IMAGE_FILE_EXTENSIONS"),
    ],
)
def test_each_module_reads_the_bound_rule(module, rule):
    """The module's name for the rule is the binding's own tuple."""
    bound = {
        "PHOTOGRAPH_EXTENSIONS": PHOTOGRAPH_EXTENSIONS,
        "IMAGE_FILE_EXTENSIONS": IMAGE_FILE_EXTENSIONS,
    }[rule]
    assert getattr(importlib.import_module(module), rule) is bound


def test_no_source_file_holds_a_copy_of_the_rules():
    """No Python module of the package and no Rust file of the workspace but
    the one that states the rules lists image extensions side by side, so the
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
    # The scan reads the file that states the rules, and finds them there.
    rule_text = (ROOT / RULE_FILE).read_text(encoding="utf-8")
    assert len(EXTENSION_LIST.findall(rule_text)) >= 2


def test_a_photograph_is_chosen_by_its_extension_in_any_case():
    assert has_extension(Path("images/DSC_0001.JPG"), PHOTOGRAPH_EXTENSIONS)
    assert has_extension(Path("images/a.Jpeg"), PHOTOGRAPH_EXTENSIONS)
    assert not has_extension(Path("images/scan.TIF"), PHOTOGRAPH_EXTENSIONS)
    assert has_extension(Path("images/scan.TIF"), IMAGE_FILE_EXTENSIONS)
    assert not has_extension(Path("images/a.jpg.sift"), IMAGE_FILE_EXTENSIONS)
