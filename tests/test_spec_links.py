# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep source citations and local Markdown links pointed at existing files,
and the links' `#fragments` at existing headings or anchors."""

import re
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = {".py", ".rs", ".sh"}
SOURCE_SPEC_PATH = re.compile(
    r"(?<![\w./:-])(?:(?:\.\./|\./)+)?specs/(?:[\w.-]+/)*[\w.-]+\.md(?![\w/-]|\.[A-Za-z0-9])"
)
FENCE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
INLINE_CODE = re.compile(r"(`+).*?\1")
INLINE_LINK = re.compile(r"\]\(\s*(?:<([^>]+)>|([^\s)]+))")
REFERENCE_LINK = re.compile(r"^[ \t]{0,3}\[[^]]+\]:\s*(?:<([^>]+)>|([^\s]+))")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
HEADING = re.compile(r"^[ \t]{0,3}#{1,6}(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
HTML_TAG = re.compile(r"<[A-Za-z/][^>]*>")
HTML_ANCHOR = re.compile(r"<[A-Za-z][^>]*?\s(?:id|name)=[\"']([^\"']+)[\"']")
MARKDOWN_LINK_TEXT = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
EMPHASIS = re.compile(r"\*+|(?<![\w])_+|_+(?![\w])")
SLUG_DROP = re.compile(r"[^\w\- ]")
MARKDOWN_FILES = (
    "specs",
    "skills",
    "reports",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "README.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
)


def _source_citations():
    for directory in ("crates", "src", "scripts", "tests"):
        for path in (ROOT / directory).rglob("*"):
            if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
                continue
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1
            ):
                for match in SOURCE_SPEC_PATH.finditer(line):
                    yield path, line_number, match.group()


def _markdown_lines(path: Path):
    """Yield each line outside fenced code blocks and HTML comments."""
    text = HTML_COMMENT.sub(
        lambda match: "\n" * match.group().count("\n"),
        path.read_text(encoding="utf-8"),
    )
    fence_char = ""
    fence_length = 0
    for line_number, line in enumerate(text.splitlines(), 1):
        marker = FENCE.match(line)
        if marker:
            run = marker.group(1)
            if not fence_char:
                fence_char, fence_length = run[0], len(run)
                continue
            if (
                run[0] == fence_char
                and len(run) >= fence_length
                and not line[marker.end() :].strip()
            ):
                fence_char = ""
                continue
        if fence_char:
            continue
        yield line_number, line


def _markdown_links(path: Path):
    for line_number, line in _markdown_lines(path):
        line = INLINE_CODE.sub("", line)
        for match in INLINE_LINK.finditer(line):
            yield line_number, match.group(1) or match.group(2)
        definition = REFERENCE_LINK.match(line)
        if definition:
            yield line_number, definition.group(1) or definition.group(2)


def _heading_slug(heading: str) -> str:
    """Return the anchor GitHub gives a heading's text, before de-duplication.

    GitHub slugs the rendered text: code spans keep their content but lose
    their backticks, a link keeps its text, HTML tags and emphasis markers
    drop out. The text is lowercased, every character other than a letter,
    a digit, a space, `-` or `_` is removed, and each space becomes `-`.
    """

    def prose(part):
        part = MARKDOWN_LINK_TEXT.sub(r"\1", HTML_TAG.sub("", part))
        return EMPHASIS.sub("", part)

    rendered = []
    end = 0
    for code in INLINE_CODE.finditer(heading):
        rendered += [prose(heading[end : code.start()]), code.group()]
        rendered[-1] = rendered[-1][len(code.group(1)) : -len(code.group(1))]
        end = code.end()
    rendered.append(prose(heading[end:]))
    text = "".join(rendered).strip().lower()
    return SLUG_DROP.sub("", text).replace(" ", "-")


def _markdown_anchors(path: Path) -> set[str]:
    """Return the fragments a link into `path` can name: its heading anchors,
    with GitHub's `-1`, `-2` suffixes on repeated headings, and the `id` or
    `name` of any HTML element in it."""
    anchors = set()
    occurrences = {}
    for _, line in _markdown_lines(path):
        heading = HEADING.match(line)
        if heading:
            base = _heading_slug(heading.group(1) or "")
            slug = base
            while slug in occurrences:
                occurrences[base] += 1
                slug = f"{base}-{occurrences[base]}"
            occurrences[slug] = 0
            anchors.add(slug)
        anchors.update(HTML_ANCHOR.findall(INLINE_CODE.sub("", line)))
    return anchors


def _markdown_sources():
    for name in MARKDOWN_FILES:
        path = ROOT / name
        yield from sorted(path.rglob("*.md")) if path.is_dir() else [path]


def _local_path(source: Path, target: str) -> Path | None:
    if target.startswith(("#", "//")) or SCHEME.match(target):
        return None
    path = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not path:
        return None
    return ROOT / path.lstrip("/") if path.startswith("/") else source.parent / path


def test_markdown_links_skip_code_examples(tmp_path):
    markdown = tmp_path / "example.md"
    markdown.write_text(
        "`[example](planned.md)`\n"
        "```markdown\n"
        "[example](planned.md)\n"
        "```\n"
        "[real](existing.md)\n"
        "[reference]: existing.md\n",
        encoding="utf-8",
    )
    assert list(_markdown_links(markdown)) == [
        (5, "existing.md"),
        (6, "existing.md"),
    ]


def test_source_citation_paths_include_relative_paths_and_sentence_punctuation():
    line = (
        "See ../specs/formats/sfmr-file-format.md. "
        "Also specs/formats/matches-file-format.md."
    )
    assert [match.group() for match in SOURCE_SPEC_PATH.finditer(line)] == [
        "../specs/formats/sfmr-file-format.md",
        "specs/formats/matches-file-format.md",
    ]


def test_heading_slugs_match_github_on_real_headings():
    # Each heading is copied from a spec, beside the anchor GitHub gives it.
    cases = {
        "Pairing the images (`image_pairing.rs`)": "pairing-the-images-image_pairingrs",
        "`--drop-image-adjustments parameters=<NAME>+<NAME>...[,cameras=<I>+<J>...]`": (
            "--drop-image-adjustments-parametersnamenamecamerasij"
        ),
        "Step 0 — seed from the widest triangulation angle": (
            "step-0--seed-from-the-widest-triangulation-angle"
        ),
        "[bench/tests.rs](../../../crates/sfmtool-core/src/bench/tests.rs)": (
            "benchtestsrs"
        ),
        '<a name="companion-group-consistency"></a>6. Companion: group consistency': (
            "6-companion-group-consistency"
        ),
        "A command that uses a workspace requires version 2": (
            "a-command-that-uses-a-workspace-requires-version-2"
        ),
        "**Bold** and _emphasis_ but snake_case": "bold-and-emphasis-but-snake_case",
    }
    assert {heading: _heading_slug(heading) for heading in cases} == cases


def test_markdown_anchors_number_repeats_and_read_html_ids(tmp_path):
    markdown = tmp_path / "example.md"
    markdown.write_text(
        "# Examples\n"
        "## Examples ##\n"
        "```\n"
        "# Examples\n"
        "```\n"
        "<!--\n"
        "## Examples\n"
        "-->\n"
        "### Examples\n"
        "### Examples 1\n"
        '<a id="sfm-undistort"></a>**`sfm undistort`** writes\n'
        '`<span id="in-code">`\n',
        encoding="utf-8",
    )
    assert _markdown_anchors(markdown) == {
        "examples",
        "examples-1",
        "examples-2",
        "examples-1-1",
        "sfm-undistort",
    }


def test_source_citations_and_spec_links_resolve():
    missing = []
    citations = 0
    links = 0
    for source, line, target in _source_citations():
        citations += 1
        paths = [ROOT / target]
        if target.startswith("."):
            paths = [source.parent / target]
            crate = next(
                (
                    parent
                    for parent in source.parents
                    if (parent / "Cargo.toml").is_file()
                ),
                None,
            )
            if crate is not None:
                paths.append(crate / target)
        if not any(path.is_file() for path in paths):
            missing.append(f"{source.relative_to(ROOT).as_posix()}:{line}: {target}")
    for source in _markdown_sources():
        for line, target in _markdown_links(source):
            path = _local_path(source, target)
            if path is None:
                continue
            links += 1
            if not path.exists():
                missing.append(
                    f"{source.relative_to(ROOT).as_posix()}:{line}: {target}"
                )
    assert citations > 0 and links > 0, "expected source citations and spec links"
    assert not missing, "broken source citations or spec links:\n" + "\n".join(
        sorted(missing)
    )


def test_link_fragments_name_anchors():
    anchors = {}
    broken = []
    fragments = 0
    for source in _markdown_sources():
        for line, target in _markdown_links(source):
            if "#" not in target or target.startswith("//") or SCHEME.match(target):
                continue
            path = source if target.startswith("#") else _local_path(source, target)
            if path is None or path.suffix != ".md" or not path.is_file():
                continue
            path = path.resolve()
            if path not in anchors:
                anchors[path] = _markdown_anchors(path)
            fragments += 1
            if unquote(target.split("#", 1)[1]) not in anchors[path]:
                broken.append(f"{source.relative_to(ROOT).as_posix()}:{line}: {target}")
    assert fragments > 0, "expected links with fragments"
    assert not broken, "links to a heading or anchor that does not exist:\n" + (
        "\n".join(broken)
    )
