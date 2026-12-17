# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""`xxh128_of_file`, the image identity hash a `.sift` file records."""

import pytest
import xxhash

from sfmtool.progress import Progress
from sfmtool.sift import xxh128_of_file


def test_xxh128_of_file_is_the_files_xxh3_128_in_hex(tmp_path):
    """The hash is XXH3-128 of the whole file as 32 lowercase hex digits, for
    a file under one 64 KiB chunk, one of exactly one chunk and one spanning
    several chunks with a partial last one."""
    for size in (11, 1 << 16, 3 * (1 << 16) + 5):
        data = bytes(i * 7 % 251 for i in range(size))
        path = tmp_path / f"data_{size}.bin"
        path.write_bytes(data)
        assert xxh128_of_file(path) == xxhash.xxh3_128_hexdigest(data), size
        assert xxh128_of_file(str(path)) == xxhash.xxh3_128_hexdigest(data), size


def test_xxh128_of_file_missing_file_raises_file_not_found(tmp_path):
    missing = tmp_path / "missing.jpg"
    with pytest.raises(FileNotFoundError, match="missing.jpg"):
        xxh128_of_file(missing)


def test_xxh128_of_file_cancelled_progress_raises_interrupted(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"hello world")
    progress = Progress()
    progress.cancel()
    with pytest.raises(InterruptedError):
        xxh128_of_file(path, progress=progress)
