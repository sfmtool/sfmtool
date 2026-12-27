# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the image writers ``sfmtool.fileio.write_image_rgb`` and
``write_image_rgba``, the Rust encoder that Python writes images with."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from sfmtool.fileio import (
    image_extension_problem,
    read_image_rgb,
    read_image_rgba,
    write_image_rgb,
    write_image_rgba,
)

_DATA = Path(__file__).resolve().parents[3] / "test-data" / "images"
_PHOTO = _DATA / "seoul_bull_sculpture" / "seoul_bull_sculpture_01.jpg"


def _noise(shape, seed=0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)


def test_png_round_trips_rgb_and_rgba_bit_exactly(tmp_path):
    rgb = _noise((13, 21, 3))
    rgba = _noise((13, 21, 4), seed=1)
    rgba[0, 0, 3] = 0
    write_image_rgb(tmp_path / "rgb.png", rgb)
    write_image_rgba(tmp_path / "rgba.png", rgba)

    np.testing.assert_array_equal(read_image_rgb(tmp_path / "rgb.png"), rgb)
    np.testing.assert_array_equal(read_image_rgba(tmp_path / "rgba.png"), rgba)


def test_channels_are_written_in_rgb_order(tmp_path):
    # Pure red, written by the Rust writer and read back by OpenCV, which
    # returns BGR: red lands in OpenCV's last channel.
    red = np.zeros((8, 8, 3), np.uint8)
    red[..., 0] = 255
    for name in ("red.png", "red.jpg"):
        write_image_rgb(tmp_path / name, red)
        bgr = cv2.imread(str(tmp_path / name))
        assert bgr[4, 4, 2] > 240 and bgr[4, 4, 0] < 15 and bgr[4, 4, 1] < 15


def test_a_non_contiguous_array_is_copied(tmp_path):
    rgb = _noise((10, 30, 3))
    view = rgb[:, ::2]  # every other column: not C-contiguous
    assert not view.flags.c_contiguous
    write_image_rgb(tmp_path / "view.png", view)
    np.testing.assert_array_equal(read_image_rgb(tmp_path / "view.png"), view)


@pytest.mark.parametrize(
    "writer,channels", [(write_image_rgb, 3), (write_image_rgba, 4)]
)
def test_a_fortran_ordered_array_is_written_in_row_order(tmp_path, writer, channels):
    pixels = _noise((9, 14, channels), seed=2)
    fortran = np.asfortranarray(pixels)
    assert not fortran.flags.c_contiguous and fortran.flags.f_contiguous
    writer(tmp_path / "fortran.png", fortran)
    reader = read_image_rgba if channels == 4 else read_image_rgb
    np.testing.assert_array_equal(reader(tmp_path / "fortran.png"), pixels)


def test_jpeg_is_close_to_the_source_and_to_opencv(tmp_path):
    rgb = read_image_rgb(_PHOTO)
    write_image_rgb(tmp_path / "rust.jpg", rgb)
    cv2.imwrite(str(tmp_path / "cv.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # Both files decode cleanly with our reader, and the Rust one is as close
    # to the source as OpenCV's (4:2:0 costs a little on this detailed image).
    rust_error = np.abs(read_image_rgb(tmp_path / "rust.jpg").astype(np.int16) - rgb)
    cv_error = np.abs(read_image_rgb(tmp_path / "cv.jpg").astype(np.int16) - rgb)
    assert rust_error.mean() < 2.0
    assert rust_error.mean() < 1.1 * cv_error.mean()
    # Both writers default to quality 95 and subsample chroma 4:2:0, so the
    # files come out about the same size.
    rust_size = (tmp_path / "rust.jpg").stat().st_size
    cv_size = (tmp_path / "cv.jpg").stat().st_size
    assert 0.85 * cv_size < rust_size < 1.15 * cv_size


def test_jpeg_quality_defaults_to_95(tmp_path):
    rgb = read_image_rgb(_PHOTO)
    write_image_rgb(tmp_path / "default.jpg", rgb)
    write_image_rgb(tmp_path / "q95.jpg", rgb, jpeg_quality=95)
    write_image_rgb(tmp_path / "q50.jpg", rgb, jpeg_quality=50)

    default = (tmp_path / "default.jpg").read_bytes()
    assert default == (tmp_path / "q95.jpg").read_bytes()
    assert (tmp_path / "q50.jpg").stat().st_size < len(default)


def test_rgba_to_jpeg_raises_rather_than_dropping_alpha(tmp_path):
    path = tmp_path / "alpha.jpg"
    with pytest.raises(ValueError, match="alpha.jpg"):
        write_image_rgba(path, _noise((4, 4, 4)))
    assert not path.exists()


def test_an_unknown_extension_raises_value_error(tmp_path):
    path = tmp_path / "image.notaformat"
    with pytest.raises(ValueError, match="image.notaformat"):
        write_image_rgb(path, _noise((4, 4, 3)))
    assert not path.exists()


@pytest.mark.parametrize("name", ["image.exr", "image.hdr"])
def test_a_floating_point_only_format_raises_value_error(tmp_path, name):
    # OpenEXR and Radiance HDR hold only floating-point pixels, so their
    # encoders refuse the 8-bit ones the writer has.
    with pytest.raises(ValueError, match=name):
        write_image_rgb(tmp_path / name, _noise((4, 4, 3)))
    assert list(tmp_path.iterdir()) == []


def test_the_extension_check_takes_a_path_and_gives_a_message_or_none(tmp_path):
    assert image_extension_problem(tmp_path / "new" / "a.JPEG") is None
    assert image_extension_problem("a.tif") is None
    problem = image_extension_problem(tmp_path / "a.exr")
    assert problem.startswith("has the extension .exr, which names no image format")
    assert ".png" in problem


def test_an_unwritable_path_raises_naming_it(tmp_path):
    missing = tmp_path / "no_such_dir" / "image.png"
    with pytest.raises(FileNotFoundError, match="image.png"):
        write_image_rgb(missing, _noise((4, 4, 3)))
    # A directory where the file should go cannot be written either.
    (tmp_path / "taken.png").mkdir()
    with pytest.raises(OSError, match="taken.png"):
        write_image_rgb(tmp_path / "taken.png", _noise((4, 4, 3)))


@pytest.mark.parametrize("quality", [0, 101, -5])
@pytest.mark.parametrize("name", ["q.jpg", "q.png"])
def test_a_jpeg_quality_outside_1_to_100_raises_for_every_format(
    tmp_path, quality, name
):
    with pytest.raises(ValueError, match="jpeg_quality"):
        write_image_rgb(tmp_path / name, _noise((4, 4, 3)), jpeg_quality=quality)


@pytest.mark.parametrize("shape", [(0, 4, 3), (4, 0, 3), (0, 0, 3)])
def test_an_empty_array_raises_value_error(tmp_path, shape):
    with pytest.raises(ValueError, match="non-empty"):
        write_image_rgb(tmp_path / "empty.png", np.zeros(shape, np.uint8))
    assert not (tmp_path / "empty.png").exists()


def test_a_jpeg_side_over_65535_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="65535"):
        write_image_rgb(tmp_path / "wide.jpg", np.zeros((1, 65536, 3), np.uint8))
    assert list(tmp_path.iterdir()) == []


def test_an_image_the_encoder_refuses_raises_value_error(tmp_path):
    # WebP sides are at most 16384; the WebP encoder refuses a longer one.
    with pytest.raises(ValueError, match="wide.webp"):
        write_image_rgb(tmp_path / "wide.webp", np.zeros((1, 16385, 3), np.uint8))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing")
def test_a_file_held_open_by_python_is_replaced(tmp_path):
    # Python opens a file on Windows without letting it be deleted, so the
    # rename into place is refused and the writer writes the file in place.
    path = tmp_path / "held.png"
    write_image_rgb(path, _noise((4, 4, 3)))
    second = _noise((3, 5, 3), seed=7)
    with open(path, "rb"):
        write_image_rgb(path, second)
    np.testing.assert_array_equal(read_image_rgb(path), second)
    assert [p.name for p in tmp_path.iterdir()] == ["held.png"]


def test_the_wrong_shape_or_dtype_raises(tmp_path):
    path = tmp_path / "x.png"
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        write_image_rgb(path, _noise((4, 4, 4)))
    with pytest.raises(ValueError, match=r"\(H, W, 3\)"):
        write_image_rgb(path, _noise((4, 4)))
    with pytest.raises(ValueError, match=r"\(H, W, 4\)"):
        write_image_rgba(path, _noise((4, 4, 3)))
    with pytest.raises(TypeError, match="uint8"):
        write_image_rgb(path, np.zeros((4, 4, 3), np.float32))
    assert not path.exists()
