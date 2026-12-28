# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

import json

import cv2
import numpy as np
import pytest

from sfmtool.fileio import read_image_rgb, write_image_rgb
from sfmtool.sift.file import (
    compute_orientation,
    feature_size,
    feature_size_x,
    feature_size_y,
    get_sift_path_for_image,
)
from sfmtool.sift.extract import (
    SiftExtractionError,
    image_files_to_sift_files,
    image_files_to_sift_files_opencv,
)
from sfmtool.fileio import SiftFile, verify_sift, write_sift
from sfmtool.sift.draw import draw_sift_features
from sfmtool.sift.extract_colmap import get_colmap_feature_options
from sfmtool.sift.extract_opencv import (
    get_default_opencv_feature_options,
    opencv_keypoint_to_affine_shape,
)
from sfmtool.workspace import feature_prefix_dir


# ---------------------------------------------------------------------------
# write / read roundtrip tests
# ---------------------------------------------------------------------------


def test_sift_write_read_roundtrip(sample_sift_data, tmp_path):
    """Writing a .sift file and reading it back yields the original data."""
    feature_tool_metadata, metadata, position, affine_shape, descriptor, thumbnail = (
        sample_sift_data
    )

    sift_filename = tmp_path / "test.sift"

    write_sift(
        sift_filename,
        {
            "feature_tool_metadata": feature_tool_metadata,
            "metadata": metadata,
            "positions_xy": position,
            "affine_shapes": affine_shape,
            "descriptors": descriptor,
            "thumbnail_y_x_rgb": thumbnail,
        },
    )

    with SiftFile(sift_filename) as reader:
        assert reader.metadata == metadata

        read_position, read_affine_shape = reader.read_positions_and_shapes()
        read_descriptor = reader.read_descriptors()
        read_thumbnail = reader.read_thumbnail()

        np.testing.assert_array_equal(position, read_position)
        np.testing.assert_array_equal(affine_shape, read_affine_shape)
        np.testing.assert_array_equal(descriptor, read_descriptor)
        np.testing.assert_array_equal(thumbnail, read_thumbnail)


def test_sift_reader_partial_read(sample_sift_data, tmp_path):
    """Reading a subset of features via the count parameter works."""
    feature_tool_metadata, metadata, position, affine_shape, descriptor, thumbnail = (
        sample_sift_data
    )
    read_count = 10
    assert metadata["feature_count"] > read_count

    sift_filename = tmp_path / "test.sift"
    write_sift(
        sift_filename,
        {
            "feature_tool_metadata": feature_tool_metadata,
            "metadata": metadata,
            "positions_xy": position,
            "affine_shapes": affine_shape,
            "descriptors": descriptor,
            "thumbnail_y_x_rgb": thumbnail,
        },
    )

    with SiftFile(sift_filename) as reader:
        read_position, read_affine_shape = reader.read_positions_and_shapes(
            count=read_count
        )
        read_descriptor = reader.read_descriptors(count=read_count)

        assert read_position.shape[0] == read_count
        assert read_affine_shape.shape[0] == read_count
        assert read_descriptor.shape[0] == read_count

        np.testing.assert_array_equal(position[:read_count], read_position)
        np.testing.assert_array_equal(affine_shape[:read_count], read_affine_shape)
        np.testing.assert_array_equal(descriptor[:read_count], read_descriptor)


def test_sift_reader_partial_read_oversize(sample_sift_data, tmp_path):
    """Reading more features than available truncates to the total count."""
    feature_tool_metadata, metadata, position, affine_shape, descriptor, thumbnail = (
        sample_sift_data
    )
    read_count = metadata["feature_count"] + 50

    sift_filename = tmp_path / "test.sift"
    write_sift(
        sift_filename,
        {
            "feature_tool_metadata": feature_tool_metadata,
            "metadata": metadata,
            "positions_xy": position,
            "affine_shapes": affine_shape,
            "descriptors": descriptor,
            "thumbnail_y_x_rgb": thumbnail,
        },
    )

    with SiftFile(sift_filename) as reader:
        read_position = reader.read_positions(count=read_count)
        assert read_position.shape[0] == metadata["feature_count"]
        np.testing.assert_array_equal(position, read_position)


# ---------------------------------------------------------------------------
# write_sift validation tests
# ---------------------------------------------------------------------------


def _sift_data_dict(sample_sift_data):
    feature_tool_metadata, metadata, position, affine_shape, descriptor, thumbnail = (
        sample_sift_data
    )
    return {
        "feature_tool_metadata": dict(feature_tool_metadata),
        "metadata": dict(metadata),
        "positions_xy": position,
        "affine_shapes": affine_shape,
        "descriptors": descriptor,
        "thumbnail_y_x_rgb": thumbnail,
    }


def _drop_image_width(data):
    del data["metadata"]["image_width"]


def _add_metadata_key(data):
    data["metadata"]["extra_field"] = "bad"


def _add_feature_tool_key(data):
    data["feature_tool_metadata"]["feature_version"] = 2


def _feature_count_as_str(data):
    data["metadata"]["feature_count"] = "100"


def _negative_image_width(data):
    data["metadata"]["image_width"] = -1


def _unsupported_version(data):
    data["metadata"]["version"] = 3


def _drop_sharpness(data):
    del data["metadata"]["sharpness"]


def _drop_image_to_gray(data):
    del data["feature_tool_metadata"]["feature_options"]["image_to_gray"]


def _bad_quantize_bits(data):
    data["feature_tool_metadata"]["feature_options"]["image_to_gray"][
        "quantize_bits"
    ] = 17


def _negative_sharpness(data):
    data["metadata"]["sharpness"] = -0.5


def _two_tensor_values(data):
    data["metadata"]["gradient_structure_tensor_xx_yy_xy"] = [0.1, 0.2]


def _version_1(data):
    data["metadata"]["version"] = 1


def _feature_options_list(data):
    data["feature_tool_metadata"]["feature_options"] = ["a"]


def _fewer_positions(data):
    data["positions_xy"] = data["positions_xy"][:10]


def _one_column_positions(data):
    data["positions_xy"] = np.zeros(
        (data["metadata"]["feature_count"], 1), dtype=np.float32
    )


def _count_above_rows(data):
    data["metadata"]["feature_count"] += 1


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (_drop_image_width, "metadata: missing field `image_width`"),
        (_add_metadata_key, "metadata: unknown field `extra_field`"),
        (_add_feature_tool_key, "feature_tool_metadata: unknown field"),
        (_feature_count_as_str, "metadata: invalid type: string"),
        (_negative_image_width, "metadata: invalid value: integer `-1`"),
        (_unsupported_version, "unsupported .sift format version 3"),
        (_drop_sharpness, "metadata: missing field `sharpness`"),
        (_drop_image_to_gray, "feature_options must carry 'image_to_gray'"),
        (_bad_quantize_bits, "'quantize_bits' must be an integer from 1 to 16"),
        (_negative_sharpness, "sharpness must be finite and not negative"),
        (_two_tensor_values, "expected an array of length 3"),
        (_version_1, "unsupported .sift format version 1"),
        (_feature_options_list, "feature_options must be a JSON object"),
        (_fewer_positions, r"positions_xy shape \[10, 2\] != \[100, 2\]"),
        (_one_column_positions, r"positions_xy shape \[100, 1\] != \[100, 2\]"),
        (_count_above_rows, r"positions_xy shape \[100, 2\] != \[101, 2\]"),
    ],
)
def test_write_sift_validation(sample_sift_data, tmp_path, corrupt, message):
    """write_sift raises ValueError, and writes nothing, for data the format
    does not allow."""
    data = _sift_data_dict(sample_sift_data)
    corrupt(data)
    path = tmp_path / "test.sift"
    with pytest.raises(ValueError, match=message):
        write_sift(path, data)
    assert not path.exists()


def test_write_sift_wrong_dtype_is_a_type_error(sample_sift_data, tmp_path):
    """An array of the wrong dtype raises TypeError naming its key."""
    data = _sift_data_dict(sample_sift_data)
    data["descriptors"] = data["descriptors"].astype(np.float32)
    with pytest.raises(
        TypeError, match=r"descriptors must be a \(N, 128\) uint8 .*float32"
    ):
        write_sift(tmp_path / "test.sift", data)

    data = _sift_data_dict(sample_sift_data)
    data["positions_xy"] = data["positions_xy"].tolist()
    with pytest.raises(TypeError, match="positions_xy must be a"):
        write_sift(tmp_path / "test.sift", data)


def test_write_sift_missing_key_is_a_key_error(sample_sift_data, tmp_path):
    data = _sift_data_dict(sample_sift_data)
    del data["affine_shapes"]
    with pytest.raises(KeyError, match="affine_shapes"):
        write_sift(tmp_path / "test.sift", data)


def test_write_sift_io_failure_is_an_os_error(sample_sift_data, tmp_path):
    """A write that fails for want of a directory is an OSError, not a
    ValueError."""
    data = _sift_data_dict(sample_sift_data)
    with pytest.raises(OSError):
        write_sift(tmp_path / "no_such_dir" / "test.sift", data)


# ---------------------------------------------------------------------------
# get_sift_path_for_image tests
# ---------------------------------------------------------------------------


def test_get_sift_path_for_image_with_tool(tmp_path):
    """get_sift_path_for_image returns correct path when tool is specified."""
    image_path = tmp_path / "image.jpg"
    image_path.parent.mkdir(parents=True, exist_ok=True)

    # With explicit tool and options
    opts = {"domain_size_pooling": True}
    path = get_sift_path_for_image(
        image_path, feature_tool="colmap", feature_options=opts
    )
    expected = feature_prefix_dir("colmap", "sift-colmap-dsp", opts)
    assert path.parent == image_path.parent.resolve() / expected
    assert path.name == "image.jpg.sift"


def test_get_sift_path_for_image_with_workspace(tmp_path):
    """get_sift_path_for_image uses workspace feature_prefix_dir."""
    image_path = tmp_path / "image.jpg"
    image_path.touch()

    config = {
        "version": 2,
        "feature_tool": "colmap",
        "feature_type": "sift-colmap",
        "feature_options": {"image_to_gray": {"formula": "G"}},
        "feature_prefix_dir": "features/sift-colmap-abc123",
    }
    (tmp_path / ".sfm-workspace.json").write_text(json.dumps(config))

    path = get_sift_path_for_image(image_path)
    assert "features/sift-colmap-abc123" in str(path).replace("\\", "/")
    assert path.name == "image.jpg.sift"


def test_get_sift_path_for_image_default(tmp_path):
    """get_sift_path_for_image falls back to colmap defaults."""
    image_path = tmp_path / "image.jpg"
    image_path.parent.mkdir(parents=True, exist_ok=True)

    # No workspace, no tool specified — defaults to colmap with empty options
    path = get_sift_path_for_image(image_path)
    assert "sift-colmap-" in str(path)
    assert path.name == "image.jpg.sift"


# ---------------------------------------------------------------------------
# Feature size / orientation utility tests
# ---------------------------------------------------------------------------


def test_feature_size_functions():
    """feature_size, feature_size_x, feature_size_y compute correct values."""
    # Identity-like affine shape: columns are [1,0] and [0,1] → sizes should be 1.0
    shapes = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    np.testing.assert_allclose(feature_size_x(shapes), [1.0])
    np.testing.assert_allclose(feature_size_y(shapes), [1.0])
    np.testing.assert_allclose(feature_size(shapes), [1.0])

    # Scaled: columns are [3,0] and [0,4] → sizes 3, 4, avg 3.5
    shapes2 = np.array([[[3.0, 0.0], [0.0, 4.0]]], dtype=np.float32)
    np.testing.assert_allclose(feature_size_x(shapes2), [3.0])
    np.testing.assert_allclose(feature_size_y(shapes2), [4.0])
    np.testing.assert_allclose(feature_size(shapes2), [3.5])


def test_compute_orientation():
    """compute_orientation returns correct angles."""
    # Identity matrix → atan2(0, 1) = 0
    shapes = np.array([[[1.0, 0.0], [0.0, 1.0]]], dtype=np.float32)
    np.testing.assert_allclose(compute_orientation(shapes), [0.0])

    # 90 degree rotation: [[0,-1],[1,0]] → atan2(1, 0) = pi/2
    shapes2 = np.array([[[0.0, -1.0], [1.0, 0.0]]], dtype=np.float32)
    np.testing.assert_allclose(compute_orientation(shapes2), [np.pi / 2])

    # Also works on a single (2,2) matrix
    single = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert compute_orientation(single) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# SiftExtractionError tests
# ---------------------------------------------------------------------------


def test_sift_extraction_error():
    """SiftExtractionError is a proper exception."""
    with pytest.raises(SiftExtractionError, match="test error"):
        raise SiftExtractionError("test error")

    assert issubclass(SiftExtractionError, Exception)


# ---------------------------------------------------------------------------
# OpenCV extraction utility tests
# ---------------------------------------------------------------------------


def test_opencv_keypoint_to_affine_shape():
    """Conversion of OpenCV KeyPoint to affine shape matrix."""
    kp = cv2.KeyPoint(x=100.0, y=200.0, size=10.0, angle=45.0)

    affine_shape = opencv_keypoint_to_affine_shape(kp)

    assert affine_shape.shape == (2, 2)
    assert affine_shape.dtype == np.float32

    # At 45 degrees, cos(45) = sin(45) = sqrt(2)/2
    # OpenCV size is diameter, so radius = size / 2 = 5.0
    scale = 10.0 / 2.0
    expected_cos = np.cos(np.radians(45.0))
    expected_sin = np.sin(np.radians(45.0))

    expected = np.array(
        [
            [scale * expected_cos, -scale * expected_sin],
            [scale * expected_sin, scale * expected_cos],
        ],
        dtype=np.float32,
    )

    np.testing.assert_array_almost_equal(affine_shape, expected, decimal=5)


def test_opencv_keypoint_to_affine_shape_zero_angle():
    """Affine shape at 0 degrees is a scaled identity."""
    kp = cv2.KeyPoint(x=0.0, y=0.0, size=6.0, angle=0.0)
    affine_shape = opencv_keypoint_to_affine_shape(kp)

    expected = np.array([[3.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    np.testing.assert_array_almost_equal(affine_shape, expected, decimal=5)


# ---------------------------------------------------------------------------
# COLMAP feature options tests
# ---------------------------------------------------------------------------


def test_colmap_feature_options_default():
    """Default COLMAP options have expected keys."""
    options = get_colmap_feature_options()
    assert options["domain_size_pooling"] is False
    assert options["max_num_features"] is None
    assert options["max_image_size"] == 4096
    assert "peak_threshold" in options
    assert "edge_threshold" in options


def test_colmap_feature_options_dsp():
    """DSP option can be enabled."""
    options = get_colmap_feature_options(domain_size_pooling=True)
    assert options["domain_size_pooling"] is True
    assert "dsp_min_scale" in options
    assert "dsp_max_scale" in options


def test_colmap_feature_options_max_features():
    """Max features can be set."""
    options = get_colmap_feature_options(max_num_features=500)
    assert options["max_num_features"] == 500


def test_opencv_feature_options_default():
    """Default OpenCV options have expected keys."""
    options = get_default_opencv_feature_options()
    assert options["nfeatures"] == 0
    assert options["nOctaveLayers"] == 3
    assert options["contrastThreshold"] == 0.04
    assert options["edgeThreshold"] == 10
    assert options["sigma"] == 1.6


# ---------------------------------------------------------------------------
# get_sift_path_for_image with tool-specific defaults
# ---------------------------------------------------------------------------


def test_get_sift_path_for_image_colmap_defaults(tmp_path):
    """get_sift_path_for_image with colmap tool uses colmap default options for hash."""
    image_path = tmp_path / "image.jpg"
    image_path.parent.mkdir(parents=True, exist_ok=True)

    colmap_options = get_colmap_feature_options()
    path_explicit = get_sift_path_for_image(
        image_path, feature_tool="colmap", feature_options=colmap_options
    )
    # With only feature_tool, should use same defaults
    path_default = get_sift_path_for_image(image_path, feature_tool="colmap")
    assert path_explicit == path_default


def test_get_sift_path_for_image_opencv_defaults(tmp_path):
    """get_sift_path_for_image with opencv tool uses opencv default options for hash."""
    image_path = tmp_path / "image.jpg"
    image_path.parent.mkdir(parents=True, exist_ok=True)

    opencv_options = get_default_opencv_feature_options()
    path_explicit = get_sift_path_for_image(
        image_path, feature_tool="opencv", feature_options=opencv_options
    )
    path_default = get_sift_path_for_image(image_path, feature_tool="opencv")
    assert path_explicit == path_default


# ---------------------------------------------------------------------------
# OpenCV extraction end-to-end test (synthetic image)
# ---------------------------------------------------------------------------


def _create_test_image(path, size=512):
    """Create a synthetic image with features for SIFT detection."""
    image = np.ones((size, size, 3), dtype=np.uint8) * 255
    # Checkerboard for good SIFT features
    square_size = 40
    for i in range(4, 8):
        for j in range(4, 8):
            if (i + j) % 2 == 0:
                y_start = i * square_size
                x_start = j * square_size
                image[
                    y_start : y_start + square_size, x_start : x_start + square_size
                ] = 0
    cv2.circle(image, (128, 128), 50, (100, 100, 100), -1)
    cv2.circle(image, (384, 128), 40, (80, 80, 80), -1)
    write_image_rgb(path, image)
    return image


def test_opencv_sift_extraction(tmp_path):
    """OpenCV SIFT extraction produces valid feature data."""
    from sfmtool.sift.extract_opencv import extract_sift_with_opencv

    image_path = tmp_path / "test_image.jpg"
    _create_test_image(image_path)

    feature_options = get_default_opencv_feature_options()
    results = extract_sift_with_opencv([image_path], feature_options, num_threads=1)

    assert len(results) == 1
    (
        feature_tool_metadata,
        metadata,
        positions,
        affine_shapes,
        descriptors,
        thumbnail,
    ) = results[0]

    assert feature_tool_metadata["feature_tool"] == "opencv"
    assert metadata["feature_count"] == len(positions)
    assert metadata["image_width"] == 512
    assert metadata["image_height"] == 512
    assert metadata["feature_count"] > 0

    assert positions.shape == (metadata["feature_count"], 2)
    assert affine_shapes.shape == (metadata["feature_count"], 2, 2)
    assert descriptors.shape == (metadata["feature_count"], 128)
    assert descriptors.dtype == np.uint8
    assert thumbnail.shape == (128, 128, 3)
    assert thumbnail.dtype == np.uint8


def test_opencv_features_sorted_by_size(tmp_path):
    """OpenCV features are sorted by size (largest first)."""
    from sfmtool.sift.extract_opencv import extract_sift_with_opencv

    image_path = tmp_path / "test_image.jpg"
    _create_test_image(image_path)

    feature_options = get_default_opencv_feature_options()
    results = extract_sift_with_opencv([image_path], feature_options, num_threads=1)
    _, _, _, affine_shapes, _, _ = results[0]

    if len(affine_shapes) > 1:
        sizes = feature_size(affine_shapes)
        for i in range(len(sizes) - 1):
            assert sizes[i] >= sizes[i + 1], "Features should be sorted descending"


def test_opencv_extraction_roundtrip(tmp_path):
    """OpenCV extraction → write_sift → SiftFile roundtrip."""
    from sfmtool.sift.extract_opencv import extract_sift_with_opencv

    image_path = tmp_path / "test_image.jpg"
    _create_test_image(image_path)

    feature_options = get_default_opencv_feature_options()
    results = extract_sift_with_opencv([image_path], feature_options, num_threads=1)
    (
        feature_tool_metadata,
        metadata,
        positions,
        affine_shapes,
        descriptors,
        thumbnail,
    ) = results[0]

    sift_filename = tmp_path / "opencv_test.sift"
    write_sift(
        sift_filename,
        {
            "feature_tool_metadata": feature_tool_metadata,
            "metadata": metadata,
            "positions_xy": positions,
            "affine_shapes": affine_shapes,
            "descriptors": descriptors,
            "thumbnail_y_x_rgb": thumbnail,
        },
    )

    with SiftFile(sift_filename) as reader:
        assert reader.metadata == metadata
        assert reader.feature_tool_metadata["feature_tool"] == "opencv"
        read_positions, read_affine_shapes = reader.read_positions_and_shapes()
        np.testing.assert_array_equal(positions, read_positions)
        np.testing.assert_array_equal(affine_shapes, read_affine_shapes)


# ---------------------------------------------------------------------------
# image_files_to_sift_files tests
# ---------------------------------------------------------------------------


def test_image_files_to_sift_files_opencv(tmp_path):
    """Full OpenCV extraction pipeline with file caching."""
    image_path = tmp_path / "test_image.jpg"
    _create_test_image(image_path)

    sift_files = image_files_to_sift_files_opencv([image_path], num_threads=1)

    assert len(sift_files) == 1
    assert sift_files[0].exists()
    assert sift_files[0].suffix == ".sift"
    assert "sift-opencv" in str(sift_files[0].parent)

    with SiftFile(sift_files[0]) as reader:
        assert reader.feature_tool_metadata["feature_tool"] == "opencv"
        assert reader.metadata["feature_count"] > 0

    # Second extraction should skip (cached)
    original_mtime = sift_files[0].stat().st_mtime
    sift_files_2 = image_files_to_sift_files_opencv([image_path], num_threads=1)
    assert sift_files_2[0].stat().st_mtime == original_mtime


def test_images_of_one_file_name_get_a_sift_file_each(tmp_path):
    images = [tmp_path / d / "test_image.jpg" for d in ("a", "b")]
    for image_path in images:
        image_path.parent.mkdir()
        _create_test_image(image_path)

    sift_files = image_files_to_sift_files(
        images, feature_tool="opencv", num_threads=1, feature_prefix_dir="features"
    )

    assert sift_files == [
        tmp_path / d / "features" / "test_image.jpg.sift" for d in ("a", "b")
    ]
    assert all(path.exists() for path in sift_files)


# ---------------------------------------------------------------------------
# draw_sift_features tests
# ---------------------------------------------------------------------------


def test_draw_sift_features(tmp_path):
    """draw_sift_features creates an output image."""
    image_path = tmp_path / "test_image.jpg"
    _create_test_image(image_path)

    # Extract features first
    image_files_to_sift_files_opencv([image_path], num_threads=1)

    output_path = tmp_path / "viz.png"
    draw_sift_features(str(image_path), str(output_path), feature_tool="opencv")

    assert output_path.exists()
    drawn = read_image_rgb(output_path).astype(int)
    assert drawn.shape[:2] == (512, 512)
    # The source is grey, so every saturated pixel is drawn: the ellipses are
    # green and the centres red, in RGB order.
    r, g, b = drawn[..., 0], drawn[..., 1], drawn[..., 2]
    assert ((g > 200) & (r < 60) & (b < 60)).any()
    assert ((r > 200) & (g < 60) & (b < 60)).any()
    assert not ((b > 200) & (r < 60) & (g < 60)).any()


def test_draw_sift_features_with_filter(tmp_path):
    """draw_sift_features with feature_indices filter."""
    image_path = tmp_path / "test_image.jpg"
    _create_test_image(image_path)

    image_files_to_sift_files_opencv([image_path], num_threads=1)

    output_path = tmp_path / "viz_filtered.png"
    indices = np.arange(5, dtype=np.uint32)
    draw_sift_features(
        str(image_path),
        str(output_path),
        feature_indices=indices,
        feature_tool="opencv",
    )
    assert output_path.exists()


def test_a_feature_is_drawn_on_the_pixels_that_cover_it(sample_sift_data, tmp_path):
    """The centre and the ellipse, a circle of radius 10 here."""
    feature_tool_metadata, metadata, position, affine_shape, descriptor, thumbnail = (
        sample_sift_data
    )
    position = np.zeros_like(position)
    position[0] = [50.75, 40.875]
    affine_shape = np.zeros_like(affine_shape)
    affine_shape[0] = 10.0 * np.eye(2)
    sift_path = tmp_path / "one.sift"
    write_sift(
        sift_path,
        {
            "feature_tool_metadata": feature_tool_metadata,
            "metadata": metadata,
            "positions_xy": position,
            "affine_shapes": affine_shape,
            "descriptors": descriptor,
            "thumbnail_y_x_rgb": thumbnail,
        },
    )
    image_path = tmp_path / "black.png"
    write_image_rgb(image_path, np.zeros((80, 100, 3), dtype=np.uint8))
    out = tmp_path / "drawn.png"
    draw_sift_features(image_path, out, feature_indices=[0], sift_path=sift_path)
    drawn = read_image_rgb(out)
    # A disc of radius 2 at column 50, row 40, and a ring from 40.75 to 60.75
    # across and from 30.875 to 50.875 down.
    for channel, columns, rows in ((0, (48, 52), (38, 42)), (1, (40, 60), (30, 50))):
        y, x = np.nonzero(drawn[..., channel])
        assert (x.min(), x.max()) == columns
        assert (y.min(), y.max()) == rows


def test_draw_sift_features_missing_image(tmp_path):
    """draw_sift_features raises FileNotFoundError for missing image."""
    with pytest.raises(FileNotFoundError, match="Image not found"):
        draw_sift_features("/nonexistent/image.png", str(tmp_path / "out.png"))


def test_draw_sift_features_missing_sift(tmp_path):
    """draw_sift_features raises FileNotFoundError when no .sift file exists."""
    image_path = tmp_path / "no_sift.png"
    _create_test_image(image_path)

    with pytest.raises(FileNotFoundError, match="SIFT file not found"):
        draw_sift_features(str(image_path), str(tmp_path / "out.png"))


# ---------------------------------------------------------------------------
# thumbnail size constant
# ---------------------------------------------------------------------------


def test_thumbnail_size_is_what_the_format_stores(sample_sift_data, tmp_path):
    """`THUMBNAIL_SIZE` is the edge a written .sift actually carries.

    The constant crosses a language boundary: Rust pins it in the format, and
    Python's extractors resize to it. A stale value on either side would produce
    correctly-shaped-looking data of the wrong size, which no Rust-side check
    could catch, so this asserts the exported value against a real round trip
    rather than against a literal.
    """
    from sfmtool import THUMBNAIL_SIZE

    feature_tool_metadata, metadata, position, affine_shape, descriptor, thumbnail = (
        sample_sift_data
    )
    sift_filename = tmp_path / "thumb.sift"
    write_sift(
        sift_filename,
        {
            "feature_tool_metadata": feature_tool_metadata,
            "metadata": metadata,
            "positions_xy": position,
            "affine_shapes": affine_shape,
            "descriptors": descriptor,
            "thumbnail_y_x_rgb": thumbnail,
        },
    )

    with SiftFile(sift_filename) as reader:
        assert reader.read_thumbnail().shape == (THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)


def test_thumbnail_rejects_a_size_other_than_the_constant(sample_sift_data, tmp_path):
    """A thumbnail of any other edge is refused rather than silently stored."""
    from sfmtool import THUMBNAIL_SIZE

    feature_tool_metadata, metadata, position, affine_shape, descriptor, _ = (
        sample_sift_data
    )
    wrong = np.zeros((THUMBNAIL_SIZE // 2, THUMBNAIL_SIZE, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="thumbnail_y_x_rgb shape"):
        write_sift(
            tmp_path / "wrong.sift",
            {
                "feature_tool_metadata": feature_tool_metadata,
                "metadata": metadata,
                "positions_xy": position,
                "affine_shapes": affine_shape,
                "descriptors": descriptor,
                "thumbnail_y_x_rgb": wrong,
            },
        )


def test_version_2_readings_round_trip_exactly(sample_sift_data, tmp_path):
    """A version 2 file's readings read back as the same doubles, and its
    image_to_gray as the same object."""
    data = _sift_data_dict(sample_sift_data)
    path = tmp_path / "v2.sift"
    write_sift(path, data)
    with SiftFile(path) as reader:
        assert reader.metadata["version"] == 2
        assert reader.metadata["sharpness"] == 0.0041206
        assert reader.metadata["gradient_structure_tensor_xx_yy_xy"] == [
            0.00093114,
            0.00071402,
            -0.00008351,
        ]
        assert reader.feature_tool_metadata["feature_options"]["image_to_gray"] == {
            "formula": "G",
            "quantize_bits": 8,
        }
    assert verify_sift(path) == (True, [])


def _rewrite_sift_entry(path, name, change):
    """Rewrite the entry ``name`` of the `.sift` file at ``path`` as
    ``change`` returns it from the decompressed bytes, keeping the stored
    content hashes as they are."""
    import zipfile
    from compression import zstd

    with zipfile.ZipFile(path) as source:
        entries = {entry: source.read(entry) for entry in source.namelist()}
    entries[name] = zstd.compress(change(zstd.decompress(entries[name])))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as out:
        for entry, raw in entries.items():
            out.writestr(entry, raw)


def _without_image_to_gray(raw):
    tool = json.loads(raw)
    del tool["feature_options"]["image_to_gray"]
    return json.dumps(tool).encode()


def _with_negative_sharpness(raw):
    metadata = json.loads(raw)
    metadata["sharpness"] = -0.5
    return json.dumps(metadata).encode()


@pytest.mark.parametrize(
    "entry, change, message",
    [
        (
            "feature_tool_metadata.json.zst",
            _without_image_to_gray,
            "feature_options must carry 'image_to_gray'",
        ),
        (
            "metadata.json.zst",
            _with_negative_sharpness,
            "sharpness must be finite and not negative",
        ),
    ],
)
def test_readers_refuse_content_that_breaks_the_rules(
    sample_sift_data, tmp_path, entry, change, message
):
    """Every reader raises OSError for a version 2 file with no image_to_gray
    or a negative sharpness, as the writer refuses to write one."""
    from sfmtool.fileio import read_sift, read_sift_metadata, read_sift_partial

    path = tmp_path / "bad.sift"
    write_sift(path, _sift_data_dict(sample_sift_data))
    _rewrite_sift_entry(path, entry, change)
    for read in (read_sift, read_sift_metadata, lambda p: read_sift_partial(p, 5)):
        with pytest.raises(OSError, match=message):
            read(path)
    with pytest.raises(OSError, match=message):
        SiftFile(path)
    valid, errors = verify_sift(path)
    assert not valid
    assert any(message in error for error in errors), errors


def test_verify_sift_reports_an_entry_shorter_than_its_name(sample_sift_data, tmp_path):
    """verify_sift reports a positions entry holding one row fewer than its
    name gives."""
    path = tmp_path / "short.sift"
    write_sift(path, _sift_data_dict(sample_sift_data))
    name = "features/positions_xy.100.2.float32.zst"
    _rewrite_sift_entry(path, name, lambda raw: raw[:-8])
    valid, errors = verify_sift(path)
    assert not valid
    assert f"{name} byte length 792 != expected 800" in errors, errors
