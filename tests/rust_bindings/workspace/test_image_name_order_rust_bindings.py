# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`sfmtool.workspace.number_from_filename`, `file_number_span` and
`image_name_order`: the number of a numbered file and the order image names
are sorted in. The rules are `sfmtool_archive_io`'s, whose own tests cover
them; these check what the bindings add: a `str` or a path, the name's last
component, a span by character, a number of any length and the order's
indexes."""

from pathlib import Path

import pytest

from sfmtool.workspace import file_number_span, image_name_order, number_from_filename


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("file1.jpg", 1),
        ("file123.jpg", 123),
        ("photo_007.png", 7),
        ("image42", 42),
        (Path("some/dir/image99.tiff"), 99),
        ("some/dir/image99.tiff", 99),
        ("file (1).jpg", 1),
        ("Conch (123).jpg", 123),
        ("photo (007).png", 7),
        ("image (42)", 42),
        (Path("some/dir/image (99).tiff"), 99),
        ("file123(456).jpg", 456),
        ("image1(2).png", 2),
        ("file(1)(2).jpg", 2),
        ("frame_123456789012345678901234567890.jpg", 123456789012345678901234567890),
        ("file.jpg", None),
        ("file1a.jpg", None),
        ("123file.txt", None),
        ("archive.123.tar.gz", None),
        ("no_extension", None),
        ("file().jpg", None),
        ("file(abc).jpg", None),
        ("", None),
    ],
)
def test_number_from_filename(filename, expected):
    assert number_from_filename(filename) == expected


def test_file_number_span_indexes_the_name_by_character():
    """The span is in the name without its directory, counted in characters,
    so it slices the Python `str` even after non-ASCII characters."""
    assert file_number_span("walk1/frame_0012.jpg") == (6, 10)
    assert file_number_span(Path("walk1") / "file (12).jpg") == (6, 8)
    name = "Straße_ü0012.jpg"
    start, end = file_number_span(name)
    assert name[start:end] == "0012"
    assert file_number_span("file.jpg") is None


def test_image_name_order_puts_numbers_in_value_order():
    """Frames past the zero padding stay in sequence, each directory's
    images stay together, and names without a number keep their plain
    order; plain name order would put `f_10000.jpg` before `f_1018.jpg`."""
    names = [
        "f_10000.jpg",
        "b/f_1.jpg",
        "f_1018.jpg",
        "notes.jpg",
        "f_9999.jpg",
        "a/f_10.jpg",
        "a/f_9.jpg",
        "cover.jpg",
    ]
    order = image_name_order(names)
    assert [names[i] for i in order] == [
        "a/f_9.jpg",
        "a/f_10.jpg",
        "b/f_1.jpg",
        "cover.jpg",
        "f_1018.jpg",
        "f_9999.jpg",
        "f_10000.jpg",
        "notes.jpg",
    ]
    assert image_name_order([]) == []
