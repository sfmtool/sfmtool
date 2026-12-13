# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""The viewer's tool catalog and call parse, through `sfmtool.explorer`."""

import math

import pytest

from sfmtool.explorer import tool_catalog, validate_tool_call


def test_the_catalog_lists_each_tool_with_its_kind_category_and_advertised_entry():
    catalog = tool_catalog()
    names = [tool["name"] for tool in catalog]
    assert len(names) == len(set(names))
    assert {"get_scene", "get_point", "screenshot", "save_reconstruction"} <= set(names)
    kinds = {tool["name"]: tool["kind"] for tool in catalog}
    assert kinds["get_scene"] == "read"
    assert kinds["select_point"] == "write"
    assert kinds["save_reconstruction"] == "save"
    assert kinds["click"] == "input"
    assert kinds["quit"] == "quit"
    assert kinds["close_reconstruction"] == "close"
    destructive = {
        tool["name"]
        for tool in catalog
        if tool["advertised"]["annotations"].get("destructiveHint") is True
    }
    assert {"quit", "close_reconstruction"} <= destructive
    categories = {tool["name"]: tool["category"] for tool in catalog}
    assert categories["get_scene"] == "Scene and selection"
    assert categories["undo"] == "Files and versions"
    assert categories["get_bench"] == "The bench"
    assert categories["click"] == "Screenshots and input"
    for tool in catalog:
        advertised = tool["advertised"]
        assert advertised["name"] == tool["name"]
        assert advertised["description"]
        assert advertised["inputSchema"]["type"] == "object"
        assert advertised["annotations"]["openWorldHint"] is False
        assert advertised["annotations"]["readOnlyHint"] is (tool["kind"] == "read")


def test_every_tool_has_examples_that_validate():
    """Each example is a caption and an arguments dict, and the arguments
    pass the same parse a call does."""
    for tool in tool_catalog():
        assert tool["examples"], tool["name"]
        for example in tool["examples"]:
            assert set(example) == {"caption", "arguments"}
            assert isinstance(example["caption"], str) and example["caption"]
            assert isinstance(example["arguments"], dict)
            assert validate_tool_call(tool["name"], example["arguments"]) is None


def test_example_arguments_keep_the_order_they_are_written_in():
    """An example's arguments reach Python in the order the catalog writes
    them, at every depth, not sorted."""
    set_view = next(t for t in tool_catalog() if t["name"] == "set_view")
    arguments = {e["caption"]: e["arguments"] for e in set_view["examples"]}
    look_through = arguments["Look through camera image `images/dino_dog_toy_03.jpg`"]
    assert list(look_through["look_through"]) == [
        "reconstruction_label",
        "camera_image",
    ]
    point = arguments[
        "Bring the point at index 42 to the middle of the view, easing there"
    ]
    assert list(point) == ["point", "animate"]


def test_input_schema_properties_keep_their_declaration_order():
    """A tool's `inputSchema` lists its properties in the order the catalog
    declares them, the order its description explains them in."""
    screenshot = next(t for t in tool_catalog() if t["name"] == "screenshot")
    schema = screenshot["advertised"]["inputSchema"]
    assert list(schema["properties"]) == [
        "panel_name",
        "hud",
        "max_dimension",
        "crop_px",
        "widgets",
    ]
    assert list(schema) == ["type", "properties", "required", "additionalProperties"]


def test_the_catalog_groups_its_tools_by_category():
    """Each category's tools are one run of the list, so the order the
    categories first appear in is the order they are listed in."""
    runs = [tool["category"] for tool in tool_catalog()]
    runs = [c for i, c in enumerate(runs) if i == 0 or runs[i - 1] != c]
    assert len(runs) == len(set(runs))
    assert runs[0] == "Scene and selection"
    assert runs[-1] == "Screenshots and input"


def test_arguments_that_parse_validate_to_none():
    assert validate_tool_call("get_scene") is None
    assert validate_tool_call("get_scene", None) is None
    assert validate_tool_call("get_scene", {}) is None
    assert validate_tool_call("get_point", {"point": 12}) is None


def test_arguments_that_do_not_parse_give_the_viewer_s_message():
    message = validate_tool_call("list_camera_images", {"offset": "soon"})
    assert message is not None and "offset" in message
    message = validate_tool_call("get_scene", {"labl": "x"})
    assert message.startswith('get_scene has no argument "labl"')
    message = validate_tool_call("get_scen", {})
    assert message == (
        'There is no tool named "get_scen". Call tools/list for what this '
        "viewer offers."
    )


def test_arguments_that_are_not_a_json_object_are_refused():
    with pytest.raises(ValueError, match="must be a dict"):
        validate_tool_call("get_scene", [1, 2])
    with pytest.raises(ValueError):
        validate_tool_call("get_point", {"point": math.nan})
    with pytest.raises(TypeError):
        validate_tool_call("get_point", {"point": object()})
