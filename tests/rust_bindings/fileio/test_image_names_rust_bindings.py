# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""An image name that is not a path relative to the workspace directory, or
that repeats another, raises.

The `.sfmr`, `.matches` and `.kdf` format crates hold every entry of
`images/names.json.zst` to the image-name rule
(`sfmtool_archive_io::validate_image_name`), whose cases are tested there, and
refuse a name that repeats another (`validate_unique_image_names`). These tests
check that the refusal reaches Python as the exception the format-error table
gives it: a `ValueError` from a writer and an `OSError` from a reader.
"""

import json
import re
import shutil
import zipfile
from compression import zstd

import numpy as np
import pytest
import xxhash

from sfmtool.fileio import (
    MatchesFile,
    read_kdf,
    read_matches,
    read_sfmr,
    verify_kdf,
    verify_matches,
    verify_sfmr,
    write_clusters_matches,
    write_kdf,
    write_matches,
    write_sfmr,
)
from sfmtool.spatial import KdForest, LazyKdForest

from tests.conftest import SEOUL_BULL_GROUND_TRUTH
from tests.rust_bindings.fileio.test_matches_file_rust_bindings import _pairwise_dict
from tests.rust_bindings.fileio.test_write_clusters_matches_rust_bindings import (
    _clusters_kwargs,
)

_REPEAT = 'image name 1 "a.jpg" repeats image name 0'


def _names_error(name: str) -> str:
    return re.escape(f"image name 1 {json.dumps(name)}")


def test_write_sfmr_refuses_a_name_outside_the_workspace(tmp_path):
    data = read_sfmr(str(SEOUL_BULL_GROUND_TRUTH))
    n = len(data["image_names"])
    # Readings any write requires; their values do not matter here.
    data["image_to_gray"] = {"formula": "0.2126*R + 0.7152*G + 0.0722*B"}
    data["sharpness"] = np.ones(n, dtype=np.float32)
    data["gradient_structure_tensors_xx_yy_xy"] = np.ones((n, 3), dtype=np.float32)
    data["image_names"][1] = "../outside.jpg"
    path = tmp_path / "bad.sfmr"
    with pytest.raises(ValueError, match=_names_error("../outside.jpg")):
        write_sfmr(str(path), data)
    assert not path.exists()


def test_read_sfmr_refuses_a_name_with_a_backslash(tmp_path):
    path = tmp_path / "bad.sfmr"
    with (
        zipfile.ZipFile(SEOUL_BULL_GROUND_TRUTH) as src,
        zipfile.ZipFile(path, "w") as dst,
    ):
        for info in src.infolist():
            data = src.read(info)
            if info.filename == "images/names.json.zst":
                names = json.loads(zstd.decompress(data))
                names[1] = "images\\b.jpg"
                data = zstd.compress(json.dumps(names).encode())
            dst.writestr(info, data)
    with pytest.raises(OSError, match=_names_error("images\\b.jpg")):
        read_sfmr(str(path))
    valid, errors = verify_sfmr(str(path))
    assert not valid
    assert any(re.search(_names_error("images\\b.jpg"), e) for e in errors), errors

    # The unchanged file reads.
    shutil.copy(SEOUL_BULL_GROUND_TRUTH, path)
    assert read_sfmr(str(path))["image_names"][1] == "seoul_bull_sculpture_02.jpg"


def test_write_matches_refuses_an_absolute_name(tmp_path):
    data = _pairwise_dict()
    data["image_names"][1] = "/abs/b.jpg"
    path = tmp_path / "bad.matches"
    with pytest.raises(ValueError, match=_names_error("/abs/b.jpg")):
        write_matches(str(path), data)
    assert not path.exists()


def _copy_with_image_names(source, target, names):
    """Copy the `.matches` or `.kdf` file `source` to `target` with its image
    names replaced by `names` and the two digests that cover them recomputed,
    so the names are the only thing the copy changes."""
    with zipfile.ZipFile(source) as src:
        stored = {info.filename: src.read(info) for info in src.infolist()}
    stored["images/names.json.zst"] = zstd.compress(json.dumps(names).encode())
    hashes = json.loads(zstd.decompress(stored["content_hash.json.zst"]))
    images = xxhash.xxh3_128()
    for name in sorted(name for name in stored if name.startswith("images/")):
        images.update(zstd.decompress(stored[name]))
    hashes["images_xxh128"] = images.hexdigest()
    sections = [v for k, v in hashes.items() if k != "content_xxh128" and v is not None]
    hashes["content_xxh128"] = xxhash.xxh3_128(
        b"".join(bytes.fromhex(digest) for digest in sections)
    ).hexdigest()
    stored["content_hash.json.zst"] = zstd.compress(json.dumps(hashes).encode())
    with zipfile.ZipFile(target, "w") as dst:
        for name, data in stored.items():
            dst.writestr(name, data)


def test_matches_writers_refuse_a_repeated_name(tmp_path):
    path = tmp_path / "bad.matches"
    data = _pairwise_dict()
    data["image_names"] = ["a.jpg", "a.jpg"]
    with pytest.raises(ValueError, match=_REPEAT):
        write_matches(path, data)
    kwargs = _clusters_kwargs()
    kwargs["image_names"] = ["a.jpg", "a.jpg", "b.jpg"]
    with pytest.raises(ValueError, match=_REPEAT):
        write_clusters_matches(path, **kwargs)
    assert not path.exists()


def test_matches_readers_and_verifier_refuse_a_repeated_name(tmp_path):
    good = tmp_path / "good.matches"
    write_matches(good, _pairwise_dict())
    path = tmp_path / "bad.matches"
    _copy_with_image_names(good, path, ["a.jpg", "c.jpg"])
    assert verify_matches(path) == (True, [])

    _copy_with_image_names(good, path, ["a.jpg", "a.jpg"])
    for read in (read_matches, MatchesFile):
        with pytest.raises(OSError, match=_REPEAT):
            read(path)
    valid, errors = verify_matches(path)
    assert not valid
    assert len(errors) == 1 and _REPEAT in errors[0], errors


def _write_kdf_of_two_images(path, image_names):
    descriptors = np.arange(4 * 128, dtype=np.uint32).astype(np.uint8).reshape(4, 128)
    sources = {
        "workspace": _pairwise_dict()["metadata"]["workspace"],
        "image_names": image_names,
        "feature_tool_hashes": [b"\x00" * 16] * 2,
        "sift_content_hashes": [b"\x01" * 16] * 2,
        "image_indexes": [0, 0, 1, 1],
        "image_feature_indexes": [0, 1, 0, 1],
        "positions": np.zeros((4, 2), dtype=np.float32),
        "affine_shapes": np.zeros((4, 2, 2), dtype=np.float32),
    }
    sources["workspace"]["contents"]["feature_options"] = "{}"
    write_kdf(KdForest(descriptors, num_trees=1), path, sources=sources)


def test_kdf_writer_readers_and_verifier_refuse_a_repeated_name(tmp_path):
    path = tmp_path / "bad.kdf"
    with pytest.raises(ValueError, match=_REPEAT):
        _write_kdf_of_two_images(path, ["a.jpg", "a.jpg"])
    assert not path.exists()

    good = tmp_path / "good.kdf"
    _write_kdf_of_two_images(good, ["a.jpg", "b.jpg"])
    _copy_with_image_names(good, path, ["a.jpg", "c.jpg"])
    assert verify_kdf(path) == (True, [])

    _copy_with_image_names(good, path, ["a.jpg", "a.jpg"])
    for read in (LazyKdForest, read_kdf):
        with pytest.raises(OSError, match=_REPEAT):
            read(path)
    valid, errors = verify_kdf(path)
    assert not valid
    assert len(errors) == 1 and _REPEAT in errors[0], errors
