# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``sfm explorer-call`` that need no viewer.

The offline parts (the tool list, a schema, the refusals made before
connecting) run against no endpoint at all. The HTTP side runs against a small
JSON-RPC server in this process that serves this sfmtool's own catalog, or a
changed copy of it, as its ``tools/list`` and answers ``tools/call`` with
canned results. A live call to a real viewer is described in
``specs/cli/automation/explorer-call-command.md`` § "Testing".
"""

import base64
import copy
import importlib
import json
import re
import shlex
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import click
import pytest
from click.testing import CliRunner

from sfmtool.cli import main
from sfmtool.explorer import tool_catalog, validate_tool_call


def _closed_port():
    """A port nothing listens on, so a connection to it is refused."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(args, input=None):
    return CliRunner().invoke(main, ["explorer-call", *args], input=input)


class _FakeViewer:
    """A JSON-RPC endpoint that records each `tools/call` it is sent.

    `list_result` replaces the `tools/list` result, and `envelope=False` sends
    what `answer` returns as the whole JSON-RPC reply, without the `result` it
    is otherwise wrapped in: both stand for a server that is not an MCP
    endpoint.
    """

    def __init__(self, tools=None, answer=None, list_result=None, envelope=True):
        self.tools = (
            tools if tools is not None else [t["advertised"] for t in tool_catalog()]
        )
        self.list_result = list_result
        self.envelope = envelope
        self.answer = answer or (
            lambda name, arguments: {
                "content": [{"type": "text", "text": json.dumps(arguments)}]
            }
        )
        self.calls = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if body["method"] == "tools/list":
                    if fake.list_result is not None:
                        reply = {"result": fake.list_result}
                    else:
                        reply = {"result": {"tools": fake.tools}}
                else:
                    params = body["params"]
                    fake.calls.append((params["name"], params["arguments"]))
                    reply = fake.answer(params["name"], params["arguments"])
                    if fake.envelope and "error" not in reply:
                        reply = {"result": reply}
                data = json.dumps({"jsonrpc": "2.0", "id": body["id"], **reply})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data.encode())

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        # `shutdown` waits for the serving loop's next poll, half a second
        # apart by default, which would be most of each test's time.
        self.thread = threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        )

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


# ── Offline ──────────────────────────────────────────────────────────────


def test_list_tools_prints_every_tool_with_its_kind_under_its_category():
    result = _run(["--list-tools"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    catalog = tool_catalog()
    assert lines[-1] == f"({len(catalog)} tools)"
    # One heading per category, a blank line after each group, and a line per
    # tool under its own category's heading.
    categories = list(dict.fromkeys(entry["category"] for entry in catalog))
    assert len(lines) == len(catalog) + 2 * len(categories) + 1
    assert [
        line for line in lines if line.endswith(":") and not line.startswith(" ")
    ] == [f"{category}:" for category in categories]
    heading = None
    for line in lines[:-2]:
        if line and not line.startswith(" "):
            heading = line[:-1]
        elif line:
            name = line.split()[0]
            entry = next(t for t in catalog if t["name"] == name)
            assert line.startswith(f"  {name} ({entry['kind']}): ")
            assert entry["category"] == heading, line
    assert lines[0] == f"{catalog[0]['category']}:"
    assert "  save_reconstruction (save): " in "\n".join(lines)


def test_schema_prints_the_tool_s_advertised_entry_then_its_examples():
    result = _run(["--schema", "clear_selection"])
    assert result.exit_code == 0, result.output
    entry = next(t for t in tool_catalog() if t["name"] == "clear_selection")
    advertised, examples = result.output.split("\n\nExamples:\n", 1)
    assert json.loads(advertised) == entry["advertised"]
    assert len(entry["examples"]) > 1
    blocks = examples.strip("\n").split("\n\n")
    assert len(blocks) == len(entry["examples"])
    for example, block in zip(entry["examples"], blocks):
        caption, command = block.split("\n", 1)
        assert caption == f"  # {example['caption']}"
        assert all(line.startswith("  ") for line in command.splitlines())
        words = shlex.split(command)
        assert words[:3] == ["sfm", "explorer-call", "clear_selection"]
        assert (json.loads(words[3]) if len(words) > 3 else {}) == example["arguments"]


def test_schema_prints_each_example_s_arguments_indented_in_written_order():
    """An example's arguments are printed as JSON indented by two spaces,
    keys in the order the catalog writes them, inside one single-quoted
    argument whose lines after the first are indented under the call; one
    with no arguments prints the call alone."""
    result = _run(["--schema", "set_view"])
    assert result.exit_code == 0, result.output
    assert (
        "  # Look through camera image `images/dino_dog_toy_03.jpg`\n"
        "  sfm explorer-call set_view '{\n"
        '    "look_through": {\n'
        '      "reconstruction_label": "20261115-00-solve-dino_dog_toy_1-85",\n'
        '      "camera_image": "images/dino_dog_toy_03.jpg"\n'
        "    }\n"
        "  }'\n"
    ) in result.output
    assert (
        "  sfm explorer-call set_view '{\n"
        '    "point": 42,\n'
        '    "animate": true\n'
        "  }'\n"
    ) in result.output
    result = _run(["--schema", "get_scene"])
    assert result.exit_code == 0, result.output
    assert result.output.endswith("\n  sfm explorer-call get_scene\n")


def _examples_section(tool):
    result = _run(["--schema", tool])
    assert result.exit_code == 0, result.output
    return result.output.split("\n\nExamples:\n", 1)[1]


def test_schema_prints_a_short_array_on_one_line():
    """An array of scalars, or of arrays of scalars, that fits in 80 columns
    prints on one line; the arrays of objects in `find_points` print one
    element per line, and so do their objects."""
    assert (
        "  sfm explorer-call set_view '{\n"
        '    "position": [0.0, -4.0, 2.0],\n'
        '    "target": [0.0, 0.0, 0.0]\n'
        "  }'\n"
    ) in _examples_section("set_view")
    assert (
        '    "path_px": [[300, 300], [340, 300], [380, 300], [420, 300]]\n'
    ) in _examples_section("drag")
    assert '    "shape": [[7.1, -0.4], [0.4, 7.1]]\n' in _examples_section(
        "shape_bench_observation"
    )
    assert (
        '    "bounds": [\n'
        "      {\n"
        '        "column": "track_length",\n'
        '        "min": 5\n'
        "      }\n"
        "    ],\n"
    ) in _examples_section("find_points")


def test_schema_breaks_an_array_wider_than_80_columns(monkeypatch):
    """The one-line form is kept up to a line of 80 columns, counting the
    call's indentation, the key and a following comma, for a value of an
    object and for an element of a broken array alike; one column more puts
    each element on a line of its own, and each element that fits stays on
    one line."""
    explorer_call = importlib.import_module("sfmtool._commands.explorer_call")
    # 17 numbers of 2 digits make a one-line array of 2 + 17 * 2 + 16 * 2
    # = 68 columns, so with the indentation, the key and the comma after
    # it the line of "a" is 4 + 5 + 68 + 1 = 78 columns, that of "abc" 80
    # and that of "abcd" 81.
    fits = list(range(10, 27))
    examples = [
        {"caption": "fits", "arguments": {"a": fits, "b": 0}},
        {"caption": "fits exactly", "arguments": {"abc": fits, "b": 0}},
        {"caption": "one column over", "arguments": {"abcd": fits, "b": 0}},
        {"caption": "nested", "arguments": {"a": [fits, [1, 2]]}},
        {"caption": "deeper", "arguments": {"a": [[[1, 2]]]}},
        # A last value has no comma after it: "abcd" makes 4 + 8 + 68 = 80
        # columns and "abcde" 81.
        {"caption": "last, fits", "arguments": {"b": 0, "abcd": fits}},
        {"caption": "last, over", "arguments": {"b": 0, "abcde": fits}},
        # An element of a broken array starts after 6 columns: [100, ...]
        # is 73 columns, 80 with its comma, and [1000, ...] 74, 80 as the
        # last element, 81 with a comma.
        {"caption": "elements fit", "arguments": {"a": [[100, *fits], [1000, *fits]]}},
        {
            "caption": "elements over",
            "arguments": {"a": [[1000, *fits], [10000, *fits]]},
        },
    ]
    catalog = [dict(entry) for entry in tool_catalog()]
    catalog[0]["examples"] = examples
    monkeypatch.setattr(explorer_call, "tool_catalog", lambda: catalog)
    blocks = _examples_section(catalog[0]["name"]).strip("\n").split("\n\n")
    one_line = json.dumps(fits)
    lines = blocks[1].splitlines()
    assert lines[2] == f'    "abc": {one_line},'
    assert len(lines[2]) == 80
    assert f'    "a": {one_line},' in blocks[0].splitlines()
    assert blocks[2].splitlines()[2:6] == [
        '    "abcd": [',
        "      10,",
        "      11,",
        "      12,",
    ]
    assert blocks[3].splitlines()[2:6] == [
        '    "a": [',
        f"      {one_line},",
        "      [1, 2]",
        "    ]",
    ]
    assert blocks[4].splitlines()[2:6] == [
        '    "a": [',
        "      [[1, 2]]",
        "    ]",
        "  }'",
    ]
    assert blocks[5].splitlines()[3] == f'    "abcd": {one_line}'
    assert blocks[6].splitlines()[3] == '    "abcde": ['
    assert blocks[7].splitlines()[2:6] == [
        '    "a": [',
        f"      {json.dumps([100, *fits])},",
        f"      {json.dumps([1000, *fits])}",
        "    ]",
    ]
    assert blocks[8].splitlines()[2:5] == ['    "a": [', "      [", "        1000,"]
    assert "      [\n        10000,\n" in blocks[8]
    for example, block in zip(examples, blocks, strict=True):
        words = shlex.split(block.split("\n", 1)[1])
        assert json.loads(words[3]) == example["arguments"]


def test_every_example_call_reads_back_as_its_arguments_in_a_posix_shell():
    """Every example of every tool, printed by --schema, splits as a POSIX
    shell splits it into the tool and one argument that is its arguments,
    with their keys in the written order."""
    for entry in tool_catalog():
        result = _run(["--schema", entry["name"]])
        assert result.exit_code == 0, result.output
        blocks = result.output.split("\n\nExamples:\n", 1)[1].strip("\n").split("\n\n")
        for example, block in zip(entry["examples"], blocks, strict=True):
            words = shlex.split(block.split("\n", 1)[1])
            assert words[:3] == ["sfm", "explorer-call", entry["name"]]
            arguments = json.loads(words[3]) if len(words) > 3 else {}
            assert len(words) <= 4
            assert json.dumps(arguments) == json.dumps(example["arguments"])


def test_an_unknown_tool_is_refused_with_the_nearest_names():
    result = _run(["--mcp", str(_closed_port()), "get_scen"])
    assert result.exit_code == 1
    assert "There is no tool named 'get_scen'" in result.output
    assert "Did you mean 'get_scene'" in result.output
    result = _run(["--schema", "zzzz"])
    assert result.exit_code == 1
    assert "--list-tools lists them" in result.output


def test_a_tool_the_viewer_lacks_is_not_pointed_at_this_catalog():
    """Under --validate-tool-names-only the refusal is about the viewer's
    list, which --list-tools does not print."""
    with _FakeViewer() as viewer:
        result = _run(["--mcp", str(viewer.port), "zzzz", "--validate-tool-names-only"])
    assert result.exit_code == 1
    count = len(tool_catalog())
    assert f"None of the viewer's {count} tools has a close name." in result.output
    assert "--list-tools" not in result.output
    assert viewer.calls == []


def test_a_bad_argument_is_refused_with_the_viewer_s_own_message():
    arguments = {"offset": "soon"}
    expected = validate_tool_call("list_camera_images", arguments)
    assert expected
    result = _run(
        ["--mcp", str(_closed_port()), "list_camera_images", json.dumps(arguments)]
    )
    assert result.exit_code == 1
    assert result.output == f"Error: {expected}\n"


def _normal_call(op, **params):
    normal = {"op": op, "params": params}
    return json.dumps({"reconstruction_label": "a", "normal": normal})


def test_a_setting_of_a_normal_step_is_checked_and_sent():
    """The check reads the step's settings as the viewer does,
    though the advertised schema leaves them to ``get_choice_settings``."""
    given = _normal_call("grown_plane_normal", resolution=32)
    with _FakeViewer() as viewer:
        result = _run(["--mcp", str(viewer.port), "refine_all_normals", given])
    assert result.exit_code == 0, result.output
    assert viewer.calls == [("refine_all_normals", json.loads(given))]


@pytest.mark.parametrize(
    "arguments, says",
    [
        (
            _normal_call("grown_plane_normal", size=32),
            "refuses `normal.params.size`: unknown key",
        ),
        (
            _normal_call("grown_plane"),
            'refuses `normal.op`: unknown op "grown_plane"; expected '
            '"grown_plane_normal"',
        ),
        (
            json.dumps({"reconstruction_label": "a", "method": "grown_plane"}),
            'has no argument "method"',
        ),
    ],
)
def test_a_normal_step_that_does_not_fit_is_refused_by_path(arguments, says):
    with _FakeViewer() as viewer:
        result = _run(["--mcp", str(viewer.port), "refine_all_normals", arguments])
    assert result.exit_code == 1, result.output
    assert says in result.output
    assert viewer.calls == []


def _expand_call(**geometry):
    return json.dumps({"reconstruction_label": "a", "geometry": geometry})


def test_a_setting_of_expand_all_track_views_is_checked_and_sent():
    """The tool's arguments beside the label are its op's params, which the
    check reads as the viewer does."""
    given = _expand_call(min_relative_zncc=0.5)
    with _FakeViewer() as viewer:
        result = _run(["--mcp", str(viewer.port), "expand_all_track_views", given])
    assert result.exit_code == 0, result.output
    assert viewer.calls == [("expand_all_track_views", json.loads(given))]


@pytest.mark.parametrize(
    "arguments, says",
    [
        (
            _expand_call(bar=0.5),
            "refuses `geometry.bar`: unknown key",
        ),
        (
            _expand_call(min_relative_zncc=1.5),
            "refuses `geometry.min_relative_zncc`: ",
        ),
        (
            json.dumps(
                {
                    "reconstruction_label": "a",
                    "geometry": {"enabled": False},
                    "sift_index": {"enabled": False},
                }
            ),
            "refuses `geometry.enabled`: no source of views is switched on",
        ),
        (
            json.dumps({"reconstruction_label": "a", "min_relative_zncc": 0.5}),
            'has no argument "min_relative_zncc"',
        ),
    ],
)
def test_an_expand_setting_that_does_not_fit_is_refused_by_path(arguments, says):
    with _FakeViewer() as viewer:
        result = _run(["--mcp", str(viewer.port), "expand_all_track_views", arguments])
    assert result.exit_code == 1, result.output
    assert says in result.output
    assert viewer.calls == []


def test_get_choice_settings_refuses_an_unknown_name_without_a_viewer():
    arguments = {"tool": "refine_all_normals", "setting": "normal", "choice": "grown"}
    result = _run(
        ["--mcp", str(_closed_port()), "get_choice_settings", json.dumps(arguments)]
    )
    assert result.exit_code == 1, result.output
    assert '`normal.op`: unknown op "grown"' in result.output
    assert '"grown_plane_normal"' in result.output


def test_args_that_are_not_a_json_object_are_refused():
    result = _run(["get_scene", "[1]"])
    assert result.exit_code == 1
    assert "must be a JSON object" in result.output
    result = _run(["get_scene", "{nope"])
    assert result.exit_code == 1
    assert "ARGS is not JSON" in result.output


def test_wait_until_finished_needs_get_background_tasks():
    result = _run(["get_scene", "--wait-until-finished"])
    assert result.exit_code == 2
    assert "only with get_background_tasks" in result.output


def test_no_endpoint_exits_4():
    port = _closed_port()
    result = _run(["--mcp", str(port), "get_scene"])
    assert result.exit_code == 4
    assert f"No SfM Explorer MCP endpoint answered at http://127.0.0.1:{port}/mcp" in (
        result.output
    )


@pytest.mark.parametrize(
    "list_result", [{"other": []}, {"tools": "get_scene"}, ["get_scene"]]
)
def test_a_tools_list_result_with_no_list_of_tools_exits_4(list_result):
    with _FakeViewer(list_result=list_result) as viewer:
        result = _run(["--mcp", str(viewer.port), "get_scene"])
    assert result.exit_code == 4, result.output
    assert "is not an MCP endpoint: its tools/list result has no list of tools" in (
        result.output
    )
    assert viewer.calls == []


def test_a_reply_with_neither_result_nor_error_exits_4():
    with _FakeViewer(answer=lambda name, arguments: {}, envelope=False) as viewer:
        result = _run(["--mcp", str(viewer.port), "get_scene"])
    assert result.exit_code == 4, result.output
    assert "its reply has neither a result nor an error" in result.output
    assert viewer.calls == [("get_scene", {})]


def test_a_tools_call_result_that_is_not_an_object_exits_4():
    with _FakeViewer(
        answer=lambda name, arguments: {"result": [1]}, envelope=False
    ) as viewer:
        result = _run(["--mcp", str(viewer.port), "get_scene"])
    assert result.exit_code == 4, result.output
    assert "its tools/call result is not an object" in result.output


def test_explorer_call_help_imports_no_heavy_library():
    code = (
        "import sys\n"
        "from click.testing import CliRunner\n"
        "from sfmtool.cli import main\n"
        "r = CliRunner().invoke(main, ['explorer-call', '--list-tools'])\n"
        "assert r.exit_code == 0, r.output\n"
        "print(sorted(m for m in ('numpy', 'cv2', 'pycolmap') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"


# ── Over HTTP, against a fake viewer ─────────────────────────────────────


@pytest.mark.parametrize("form", ["inline", "file", "stdin"])
def test_args_are_read_inline_from_a_file_or_from_stdin(form, tmp_path):
    arguments = {"point": "pt3d_ab_12"}
    text = json.dumps(arguments)
    with _FakeViewer() as viewer:
        if form == "inline":
            result = _run(["--mcp", str(viewer.port), "get_point", text])
        elif form == "file":
            path = tmp_path / "args.json"
            path.write_text(text, encoding="utf-8")
            result = _run(["--mcp", str(viewer.port), "get_point", f"@{path}"])
        else:
            result = _run(["--mcp", str(viewer.port), "get_point", "-"], input=text)
    assert result.exit_code == 0, result.output
    assert viewer.calls == [("get_point", arguments)]
    assert json.loads(result.output) == arguments


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_args_written_by_windows_powershell_are_read(encoding, tmp_path):
    """Windows PowerShell 5.1 writes files as UTF-8 or UTF-16 with a byte order
    mark, and puts one before what it pipes to a program."""
    arguments = {"point": 12}
    text = json.dumps(arguments)
    path = tmp_path / "args.json"
    path.write_text(text, encoding=encoding)
    with _FakeViewer() as viewer:
        from_file = _run(["--mcp", str(viewer.port), "get_point", f"@{path}"])
        from_stdin = _run(
            ["--mcp", str(viewer.port), "get_point", "-"], input="\ufeff" + text
        )
    assert from_file.exit_code == 0, from_file.output
    assert from_stdin.exit_code == 0, from_stdin.output
    assert viewer.calls == [("get_point", arguments)] * 2


def test_no_args_sends_an_empty_object():
    with _FakeViewer() as viewer:
        result = _run(["--mcp", str(viewer.port), "get_scene"])
    assert result.exit_code == 0, result.output
    assert viewer.calls == [("get_scene", {})]


def _field_help_example():
    """The dotted path `--field`'s help gives as its example."""
    command = main.get_command(click.Context(main), "explorer-call")
    (option,) = [p for p in command.params if p.name == "field_path"]
    match = re.search(r"such as (\S+?)\.$", option.help)
    assert match, option.help
    return match.group(1)


def test_field_prints_one_field_of_the_reply():
    # A `get_point` reply cut down to the fields of its track rows, which
    # `get_point_takes_both_id_shapes` in crates/sfm-explorer/src/mcp/tests/
    # read.rs checks the viewer sends.
    rows = [
        {"camera_image_index": 0, "name": "a.jpg", "xy": [1.5, 2.5]},
        {"camera_image_index": 4, "name": "b.jpg", "xy": [3.0, 4.0]},
    ]
    for row in rows:
        row["reproj_error"] = 0.25
    reply = {"index": 1, "track": rows}

    def answer(name, arguments):
        return {"content": [{"type": "text", "text": json.dumps(reply)}]}

    example = _field_help_example()
    assert example == "track.0.name"
    with _FakeViewer(answer=answer) as viewer:
        port = str(viewer.port)
        one = _run(["--mcp", port, "get_point", '{"point": 1}', "--field", "track.1"])
        text = _run(["--mcp", port, "get_point", '{"point": 1}', "--field", example])
        missing = _run(["--mcp", port, "get_point", '{"point": 1}', "--field", "nope"])
    assert json.loads(one.output) == rows[1]
    assert text.exit_code == 0, text.output
    assert text.output == "a.jpg\n"
    assert missing.exit_code == 1 and "no field 'nope'" in missing.output


def test_an_image_is_written_to_out_dir_under_name(tmp_path):
    png = b"\x89PNG fake bytes"

    def answer(name, arguments):
        return {
            "content": [
                {"type": "text", "text": "2×2 px. The window."},
                {
                    "type": "image",
                    "data": base64.b64encode(png).decode(),
                    "mimeType": "image/png",
                },
            ]
        }

    with _FakeViewer(answer=answer) as viewer:
        result = _run(
            [
                "--mcp",
                str(viewer.port),
                "screenshot",
                "--out-dir",
                str(tmp_path / "shots"),
                "--name",
                "window",
            ]
        )
    assert result.exit_code == 0, result.output
    path = tmp_path / "shots" / "window.png"
    assert path.read_bytes() == png
    assert result.output == f"Wrote image {path.resolve()}\n2×2 px. The window.\n"


def test_a_viewer_refusal_exits_3():
    def answer(name, arguments):
        return {
            "content": [
                {"type": "text", "text": "No reconstruction is labelled gamma."}
            ],
            "isError": True,
        }

    with _FakeViewer(answer=answer) as viewer:
        result = _run(
            [
                "--mcp",
                str(viewer.port),
                "select_reconstruction",
                '{"reconstruction_label": "gamma"}',
            ]
        )
    assert result.exit_code == 3
    assert "The viewer refused the call: No reconstruction is labelled gamma." in (
        result.output
    )


def test_a_different_catalog_is_refused_and_names_the_difference_and_fallback():
    tools = copy.deepcopy([t["advertised"] for t in tool_catalog()])
    tools = [t for t in tools if t["name"] != "get_point"]
    tools[0]["description"] += " Changed."
    tools.append(
        {
            "name": "get_everything",
            "description": "New.",
            "inputSchema": {"type": "object"},
        }
    )
    first = tools[0]["name"]
    with _FakeViewer(tools=tools) as viewer:
        refused = _run(["--mcp", str(viewer.port), "get_scene"])
        names_only = _run(
            ["--mcp", str(viewer.port), "get_everything", "--validate-tool-names-only"]
        )
        unknown_there = _run(
            ["--mcp", str(viewer.port), "get_point", "--validate-tool-names-only"]
        )
        # A call refused here gets a note that the viewer differs.
        unknown_here = _run(["--mcp", str(viewer.port), "get_everything"])
    assert refused.exit_code == 1
    assert "serves a different tool catalog" in refused.output
    assert "Only the viewer has get_everything." in refused.output
    assert "Only this sfmtool has get_point." in refused.output
    assert f"The two differ in {first} (description)." in refused.output
    assert "--validate-tool-names-only" in refused.output

    assert names_only.exit_code == 0, names_only.output
    assert unknown_there.exit_code == 1
    assert "The viewer on port" in unknown_there.output
    assert "has no tool named 'get_point'" in unknown_there.output
    assert viewer.calls == [("get_everything", {})]

    assert unknown_here.exit_code == 1
    assert "There is no tool named 'get_everything'" in unknown_here.output
    assert "serves a different tool catalog" in unknown_here.output
    assert "--validate-tool-names-only" in unknown_here.output


def test_names_only_lets_the_viewer_check_the_arguments():
    def answer(name, arguments):
        return {"error": {"code": -32602, "message": "list_camera_images needs ..."}}

    with _FakeViewer(answer=answer) as viewer:
        result = _run(
            [
                "--mcp",
                str(viewer.port),
                "list_camera_images",
                '{"offset": "soon"}',
                "--validate-tool-names-only",
            ]
        )
    assert result.exit_code == 3
    assert "The viewer refused the call: list_camera_images needs ..." in result.output
    assert viewer.calls == [("list_camera_images", {"offset": "soon"})]


def test_wait_until_finished_repeats_the_call_until_nothing_runs():
    replies = iter(
        [
            {"slow": {"running": {"operation": "Bundle adjust"}, "waiting": []}},
            {"slow": {"running": None, "waiting": [{"operation": "Fit"}]}},
            {"slow": {"running": None, "waiting": [], "last_finished": {"id": 3}}},
        ]
    )

    def answer(name, arguments):
        return {"content": [{"type": "text", "text": json.dumps(next(replies))}]}

    with _FakeViewer(answer=answer) as viewer:
        result = _run(
            [
                "--mcp",
                str(viewer.port),
                "get_background_tasks",
                "--wait-until-finished",
                "--field",
                "slow.last_finished",
            ]
        )
    assert result.exit_code == 0, result.output
    assert len(viewer.calls) == 3
    assert json.loads(result.output) == {"id": 3}


def test_batch_calls_once_per_line_and_reports_each(tmp_path):
    def answer(name, arguments):
        if arguments["point"] == 2:
            return {
                "content": [{"type": "text", "text": "no live point 2"}],
                "isError": True,
            }
        return {
            "content": [
                {"type": "text", "text": json.dumps({"index": arguments["point"]})}
            ]
        }

    lines = '{"point": 1}\n\n{"point": 2}\n{"point": "a b c"}\n'
    with _FakeViewer(answer=answer) as viewer:
        result = _run(
            [
                "--mcp",
                str(viewer.port),
                "get_point",
                "--batch",
                "-",
                "--field",
                "index",
            ],
            input=lines,
        )
    assert result.exit_code == 0, result.output
    records = [json.loads(line) for line in result.output.splitlines()]
    assert records[0] == {"arguments": {"point": 1}, "reply": 1}
    assert records[1] == {"arguments": {"point": 2}, "error": "no live point 2"}
    # Refused here, so never sent.
    assert records[2]["error"] == validate_tool_call("get_point", {"point": "a b c"})
    assert [c[1] for c in viewer.calls] == [{"point": 1}, {"point": 2}]


def test_batch_reports_a_missing_field_on_its_line():
    def answer(name, arguments):
        reply = {"index": 1} if arguments["point"] == 1 else {"other": 0}
        return {"content": [{"type": "text", "text": json.dumps(reply)}]}

    with _FakeViewer(answer=answer) as viewer:
        result = _run(
            [
                "--mcp",
                str(viewer.port),
                "get_point",
                "--batch",
                "-",
                "--field",
                "index",
            ],
            input='{"point": 1}\n{"point": 2}\n',
        )
    assert result.exit_code == 0, result.output
    records = [json.loads(line) for line in result.output.splitlines()]
    assert records[0] == {"arguments": {"point": 1}, "reply": 1}
    assert records[1]["error"] == "The reply has no field 'index': no 'index'."
