# Copyright The SfM Tool Authors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for the ``sfm embed-patches`` command and the ``embed_patches``
orchestration (steps 1-7 of the sift_files -> embedded_patches pipeline).

Runs the real kernels on the ``seoul_bull_workspace`` fixture (which
carries the ``.sift`` files + source images) at a low patch resolution to keep the
end-to-end cost reasonable. See ``specs/cli/reconstruction/embed-patches-command.md`` and
``specs/core/patch/sift-to-patch-reconstruction.md``.
"""

from __future__ import annotations

import inspect
import json
import re
import zipfile
from pathlib import Path
from unittest.mock import patch as mock_patch

import numpy as np
import pytest
from click.testing import CliRunner

import sfmtool._embed_patches as ep
from sfmtool._patch_compaction import (
    image_file_hashes_from_images,
    image_file_hashes_from_sift,
)
from sfmtool.reconstruction import SfmrReconstruction
from sfmtool.fileio import verify_sfmr
from sfmtool.cli import main

from ..conftest import (
    SEOUL_BULL_POINT_STEP,
    assert_references_name_track_observations,
    every_nth_point,
)
from .conftest import rotation_matrices


def _stub_embed_patches(monkeypatch, captured: dict | None = None) -> None:
    """Stand in for ``embed_patches`` in a test of the command's own work:
    record the keyword arguments it was called with and return the baseline
    ``embedded_patches`` conversion, which costs a fraction of the full run."""

    def stub(recon, images, **kwargs):
        assert len(images) == recon.image_count
        if captured is not None:
            captured.update(kwargs)
        return recon.to_embedded_patches()

    monkeypatch.setattr(ep, "embed_patches", stub)


def _subset_at_resolution_12(monkeypatch, seoul_bull_workspace) -> Path:
    """Every eighth point of the workspace's reconstruction, saved beside it,
    with the command's run at resolution 12, which keeps it cheap."""
    real = ep.embed_patches
    monkeypatch.setattr(
        ep,
        "embed_patches",
        lambda recon, images, **kw: real(recon, images, **{**kw, "resolution": 12}),
    )
    src = seoul_bull_workspace.with_name("subset.sfmr")
    every_nth_point(
        SfmrReconstruction.load(seoul_bull_workspace), SEOUL_BULL_POINT_STEP
    ).save(str(src), operation="test subset")
    return src


def _entries(path: Path) -> dict[str, bytes]:
    """Every entry of a ``.sfmr`` but its write record, whose timestamp
    differs between two saves of one value."""
    with zipfile.ZipFile(path) as archive:
        return {
            name: archive.read(name)
            for name in archive.namelist()
            if name != "written.json.zst"
        }


def test_embed_patches_cli_round_trips(monkeypatch, seoul_bull_workspace, tmp_path):
    """The CLI converts sift_files -> embedded_patches and the output loads + verifies
    with no .sift companion. It reads every eighth point of the workspace's
    reconstruction, saved beside it."""
    src = _subset_at_resolution_12(monkeypatch, seoul_bull_workspace)
    out = tmp_path / "out.sfmr"
    args = ["embed-patches", str(src), str(out)]
    with mock_patch("sys.argv", ["sfm"] + args):
        result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert out.exists()
    # Each stage's line as it starts, its time as it ends, and each round's
    # summary, in that order, from the Progress the command prints.
    lines = result.output.splitlines()
    n = SfmrReconstruction.load(src).point_count
    start = lines.index(f"  round 1/2: selecting views ({n} pts)...")
    assert re.fullmatch(r"    \.\.\.done \(\d+\.\ds\)", lines[start + 1])
    assert sum(line.startswith("  round 2/2: normal Δ ") for line in lines) == 1

    valid, errors = verify_sfmr(str(out))
    assert valid, f"integrity check failed: {errors}"

    reloaded = SfmrReconstruction.load(str(out))
    assert reloaded.feature_source == "embedded_patches"
    assert reloaded.point_count > 0
    assert reloaded.keypoints_xy is not None
    assert reloaded.patches is not None
    # image hashes match the source .sift metadata (one per image).
    assert len(reloaded.image_file_hashes) == reloaded.image_count
    # Each stored bitmap names the observation of its own track it is the tile of.
    assert reloaded.patch_bitmaps is not None
    assert_references_name_track_observations(reloaded)


def test_embed_patches_through_the_photograph_cache_writes_the_file_the_arrays_gave(
    monkeypatch, seoul_bull_workspace, tmp_path
):
    """In core, reading the photographs through `ImagePyramidSet.read` writes
    the same file, byte for byte, as the `read_image_rgb` arrays the command
    read before, and every kernel call of the run reads through the one cache,
    which decodes each photograph once."""
    import sfmtool.patches as patches_module
    from sfmtool.fileio import read_image_rgb

    src = _subset_at_resolution_12(monkeypatch, seoul_bull_workspace)
    runner = CliRunner()
    through_cache = runner.invoke(
        main, ["embed-patches", str(src), str(tmp_path / "cache.sfmr")]
    )
    assert through_cache.exit_code == 0, through_cache.output
    assert "Photographs: 17 whole decodes, 0 mipmaps made" in through_cache.output
    assert "The cache decoded" not in through_cache.output

    class _Arrays:
        """The photographs as the command read them before: whole arrays."""

        @staticmethod
        def read(recon, cache=None, progress=None):
            workspace_dir = Path(recon.workspace_dir)
            return [read_image_rgb(workspace_dir / name) for name in recon.image_names]

    monkeypatch.setattr(patches_module, "ImagePyramidSet", _Arrays)
    from_arrays = runner.invoke(
        main, ["embed-patches", str(src), str(tmp_path / "arrays.sfmr")]
    )
    assert from_arrays.exit_code == 0, from_arrays.output
    # The arrays reached the kernels: the command's cache decoded nothing.
    assert "Photographs: 0 whole decodes" in from_arrays.output

    assert _entries(tmp_path / "cache.sfmr") == _entries(tmp_path / "arrays.sfmr")


def test_embed_patches_reads_out_of_core_photographs_from_their_mipmaps(
    monkeypatch, seoul_bull_workspace
):
    """With `mipmap_options` in the workspace, the command makes each
    photograph's mipmap once and reads it in every kernel call."""
    workspace_dir = seoul_bull_workspace.parent
    marker = workspace_dir / ".sfm-workspace.json"
    config = json.loads(marker.read_text())
    # Every 270 x 480 photograph has a side over 64 px.
    config["mipmap_options"] = {
        "out_of_core_long_side": 64,
        "jpeg_quality": 95,
        "full_resolution_jpeg_quality": 95,
    }
    marker.write_text(json.dumps(config))
    src = _subset_at_resolution_12(monkeypatch, seoul_bull_workspace)
    out = workspace_dir / "out-of-core.sfmr"

    result = CliRunner().invoke(main, ["embed-patches", str(src), str(out)])

    assert result.exit_code == 0, result.output
    assert "Photographs: 0 whole decodes, 17 mipmaps made" in result.output
    assert "The cache decoded" not in result.output
    assert SfmrReconstruction.load(out).patch_bitmaps is not None


def test_embed_patches_default_output_path(monkeypatch, seoul_bull_workspace):
    """Omitting OUTPUT writes <stem>-embedded.sfmr next to the input. The
    conversion is stubbed: this checks where the command writes."""
    _stub_embed_patches(monkeypatch)
    src = Path(seoul_bull_workspace)
    expected = src.with_name(f"{src.stem}-embedded.sfmr")
    try:
        args = ["embed-patches", str(src)]
        with mock_patch("sys.argv", ["sfm"] + args):
            result = CliRunner().invoke(main, args)
        assert result.exit_code == 0, result.output
        assert expected.exists()
        assert (
            SfmrReconstruction.load(str(expected)).feature_source == "embedded_patches"
        )
    finally:
        expected.unlink(missing_ok=True)


def test_embed_patches_rejects_already_embedded(seoul_bull_workspace, tmp_path):
    """Running on an already-embedded reconstruction errors (nothing to convert)."""
    # Build a cheap embedded_patches input via the non-photometric baseline.
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    emb = recon.to_embedded_patches()
    embedded_path = tmp_path / "embedded.sfmr"
    emb.save(str(embedded_path), operation="xform")

    args = ["embed-patches", str(embedded_path), str(tmp_path / "out.sfmr")]
    with mock_patch("sys.argv", ["sfm"] + args):
        result = CliRunner().invoke(main, args)
    assert result.exit_code != 0
    assert "already embedded_patches" in result.output


def test_image_file_hashes_from_sift_matches_metadata(seoul_bull_workspace):
    """image_file_hashes_from_sift reads the .sift image_file_xxh128 (16 bytes),
    matching the value re-hashing the image bytes would produce."""
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    from_sift = image_file_hashes_from_sift(recon)
    assert len(from_sift) == recon.image_count
    assert all(isinstance(h, bytes) and len(h) == 16 for h in from_sift)
    # Same identity hash as re-hashing the image bytes (the .sift records exactly
    # that digest).
    assert from_sift == image_file_hashes_from_images(recon)


def test_embed_patches_handles_points_at_infinity(seoul_bull_workspace):
    """The full orchestration keeps a point at infinity that two of its own
    observations fit: it stays at infinity, in its direction, keeps those two
    observations, and carries a real stored bitmap (nonzero alpha) rendered
    through the ``w = 0`` path, not a zero row. Every other kept point carries
    one too: culled points are dropped instead of kept with an all-black bitmap.

    For each pair of a point's observations, the candidate direction is the
    mean of their two viewing rays. The test takes the pair, over every point,
    whose two keypoints land closest to where that direction projects, and
    requires both within half of the localizer's ``max_shift_px``. The test
    searches rather than naming a point, because the fixture extracts SIFT on
    each platform and its point indexes differ between them. On Linux and
    Windows the search finds a background point about 50 m from cameras within
    3 m of their centroid; its third observation lands about 5 px off and the
    localizer drops it. A point on the sculpture, 2 to 3 m from the cameras,
    cannot stand in: its rays differ by tens of degrees, so no direction
    projects near its keypoints in more than one view, the localizer drops the
    other views, and with fewer than two views the point has no bitmap and is
    dropped."""
    import inspect

    from sfmtool.fileio import read_image_rgb

    max_shift_px = (
        inspect.signature(ep.embed_patches).parameters["max_shift_px"].default
    )
    recon = SfmrReconstruction.load(seoul_bull_workspace)
    pos = np.asarray(recon.positions_xyzw, dtype=np.float64).copy()
    points = np.asarray(recon.track_point_indexes)
    obs_images = np.asarray(recon.track_image_indexes)
    keypoints = np.asarray(recon.keypoints_xy, dtype=np.float64)
    rotations = rotation_matrices(recon)
    centres = -np.einsum("nji,nj->ni", rotations, np.asarray(recon.translations))
    cameras = recon.cameras
    camera_indexes = np.asarray(recon.camera_indexes)
    rays = pos[points, :3] - centres[obs_images]
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)

    def offset_px(direction, obs):
        """Pixels from observation ``obs``'s keypoint to where ``direction``
        projects in its image; infinite behind the camera."""
        image = int(obs_images[obs])
        x = rotations[image] @ direction
        if x[2] >= 0:
            return np.inf
        uv = cameras[int(camera_indexes[image])].project(x[0] / -x[2], x[1] / -x[2])
        return float(np.linalg.norm(np.asarray(uv) - keypoints[obs]))

    # (worse of the pair's two offsets, point, pair, direction)
    best = (np.inf, -1, (), None)
    for p in range(recon.point_count):
        obs = np.flatnonzero(points == p)
        for i, a in enumerate(obs):
            for b in obs[i + 1 :]:
                d = rays[a] + rays[b]
                d /= np.linalg.norm(d)
                worse = max(offset_px(d, a), offset_px(d, b))
                if worse < best[0]:
                    best = (worse, p, (int(a), int(b)), d)
    worse, pi, pair, direction = best
    assert worse <= max_shift_px / 2, f"no pair fits a point at infinity ({worse} px)"
    pair_images = {int(obs_images[o]) for o in pair}
    pos[pi] = np.append(direction, 0.0)
    recon = recon.clone_with_changes(positions=pos)
    # Every eighth point and the one at infinity.
    recon = every_nth_point(recon, SEOUL_BULL_POINT_STEP, keep=[pi])
    assert int(np.asarray(recon.point_is_at_infinity).sum()) == 1

    ws = recon.workspace_dir
    images = [read_image_rgb(f"{ws}/{name}") for name in recon.image_names]

    out = ep.embed_patches(recon, images, resolution=12)
    assert out.feature_source == "embedded_patches"
    # The point at infinity is kept (w = 0), in the direction it was given.
    inf_rows = np.flatnonzero(np.asarray(out.point_is_at_infinity))
    assert len(inf_rows) == 1, f"{len(inf_rows)} points at infinity kept, not 1"
    inf = int(inf_rows[0])
    xyzw = np.asarray(out.positions_xyzw, dtype=np.float64)[inf]
    np.testing.assert_allclose(xyzw[:3], direction, atol=1e-6)
    # Its track keeps the two observations the direction was fitted to.
    kept = set(
        np.asarray(out.track_image_indexes)[
            np.asarray(out.track_point_indexes) == inf
        ].tolist()
    )
    assert pair_images <= kept, f"kept track {sorted(kept)} lacks {pair_images}"

    # Every kept point, the one at infinity among them, has a stored bitmap
    # with cross-view agreement somewhere (alpha > 0): no all-black rows.
    bitmaps = np.asarray(out.patch_bitmaps)
    assert bitmaps.shape[0] == out.point_count
    alpha_nonzero = bitmaps[..., 3].reshape(out.point_count, -1).any(axis=1)
    assert alpha_nonzero[inf], "the point at infinity has an all-black bitmap"
    assert alpha_nonzero.all(), (
        f"{int((~alpha_nonzero).sum())} surviving points have an all-black bitmap"
    )


def test_embed_patches_sources_hashes_from_embedded_not_sift(
    default_embed_patches_run,
):
    """The re-layered pipeline's only ``.sift`` read is the ``to_embedded_patches``
    bridge; it sources image hashes from the embedded recon, not by re-reading the
    ``.sift`` files. The run spies on the sift-hash helper, which it never calls.
    """
    run = default_embed_patches_run
    recon, out = run.recon, run.out
    assert out.feature_source == "embedded_patches"
    assert run.sift_hash_reads == 0, "embed_patches re-read .sift for hashes"
    # The hashes are exactly the bridge's (images aren't culled, only points), so
    # they match what to_embedded_patches set — not a re-hash or a .sift re-read.
    expected = recon.to_embedded_patches(extent_value=5.0).image_file_hashes
    assert [bytes(h) for h in out.image_file_hashes] == [bytes(h) for h in expected]


def test_embed_patches_normal_step_is_the_grown_plane(default_embed_patches_run):
    """Each round's normal step is the grown plane (``sfmtool.bench.refine_normals``),
    at the patch resolution embed_patches was given,
    run over an embedded_patches value whose tracks carry keypoints. From round 2
    the tracks it reads hold the views view selection added. The turned frames
    are the ones view selection reads. The run is the default, two rounds."""
    run = default_embed_patches_run
    calls, selected_normals = run.refine_normals_calls, run.selected_normals
    assert run.out.feature_source == "embedded_patches"

    assert len(calls) == 2, "one grown-plane normal step per round"
    for call in calls:
        assert call["recon"].feature_source == "embedded_patches"
        assert call["recon"].keypoints_xy is not None
        # The step is named as the grown plane, which is not the binding's
        # default, and runs at the pipeline's patch resolution, its other
        # settings at their defaults.
        assert call["kwargs"].keys() <= {"method", "progress", "resolution"}
        assert call["kwargs"].get("method") == "grown_plane"
        assert call["kwargs"].get("resolution") == 12
        assert call["turned"] > 0
    # Round 2 reads the compacted tracks, which hold the views view selection
    # added, so they carry more observations than round 1's SIFT tracks.
    assert calls[1]["recon"].observation_count > calls[0]["recon"].observation_count
    # View selection reads the frames round 1's normal step turned.
    np.testing.assert_allclose(
        np.asarray(selected_normals), np.asarray(calls[0]["normals"])
    )


def test_embed_patches_cli_subpixel_and_rounds_forward(
    monkeypatch, seoul_bull_workspace, tmp_path
):
    """End-to-end CLI plumbing for the round knobs: the values parsed from the
    command line reach `embed_patches`'s kwargs. Stubbing
    the function rather than running the full pipeline keeps this test cheap
    while covering the Click choice validation + kwarg threading."""
    captured: dict = {}
    _stub_embed_patches(monkeypatch, captured)

    out = tmp_path / "out.sfmr"
    args = [
        "embed-patches",
        str(seoul_bull_workspace),
        str(out),
        "--no-subpixel",
        "--rounds",
        "3",
    ]
    with mock_patch("sys.argv", ["sfm"] + args):
        result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert captured["subpixel"] is False
    assert captured["rounds"] == 3


def test_embed_patches_default_patch_size_is_fifteen(
    monkeypatch, seoul_bull_workspace, tmp_path
):
    """With no ``--patch-size`` the command passes a full edge of 15 feature
    sizes, and ``embed_patches`` itself defaults to the same size."""
    assert inspect.signature(ep.embed_patches).parameters["patch_size"].default == 15.0

    captured: dict = {}
    _stub_embed_patches(monkeypatch, captured)
    out = tmp_path / "out.sfmr"
    args = ["embed-patches", str(seoul_bull_workspace), str(out)]
    with mock_patch("sys.argv", ["sfm"] + args):
        result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert captured["patch_size"] == 15.0


@pytest.mark.parametrize(
    "removed",
    [
        ["--max-iters", "3"],
        ["--search-resolution-multiplier", "2.0"],
        ["--localize-basis-views", "4"],
        ["--subpixel", "2"],
        ["--obliquity-weight-power", "2"],
        ["--fronto-prior-weight", "0.05"],
        ["--refine-max-views", "8"],
    ],
)
def test_embed_patches_cli_rejects_removed_options(
    seoul_bull_workspace, tmp_path, removed
):
    """The congealing options are gone: the localizer aligns every view to the
    reference render in one pass, so there are no rounds, no supersampled
    search and no consensus basis to set, and ``--subpixel`` is a flag that
    takes no count. The photometric normal search's options are gone too: the
    normal step is the grown plane on its defaults. Each errors out before any
    work happens."""
    args = [
        "embed-patches",
        str(seoul_bull_workspace),
        str(tmp_path / "out.sfmr"),
        *removed,
    ]
    with mock_patch("sys.argv", ["sfm"] + args):
        result = CliRunner().invoke(main, args)
    assert result.exit_code != 0
    assert not (tmp_path / "out.sfmr").exists()


@pytest.mark.parametrize(
    "order",
    [
        ["IN", "--subpixel", "2"],
        ["IN", "--subpixel", "2", "OUT"],
        ["IN", "OUT", "--subpixel", "2"],
    ],
)
def test_embed_patches_cli_names_a_subpixel_count(
    seoul_bull_workspace, tmp_path, order
):
    """A count left over from ``--subpixel N`` is reported as that, wherever it
    lands among the positional arguments, before any work happens."""
    out = tmp_path / "out.sfmr"
    args = ["embed-patches"] + [
        str(seoul_bull_workspace) if a == "IN" else str(out) if a == "OUT" else a
        for a in order
    ]
    with mock_patch("sys.argv", ["sfm"] + args):
        result = CliRunner().invoke(main, args)
    assert result.exit_code != 0
    assert "--subpixel no longer takes a count (got 2)" in result.output
    assert not out.exists()


def test_embed_patches_cli_rejects_extra_arguments(seoul_bull_workspace, tmp_path):
    args = [
        "embed-patches",
        str(seoul_bull_workspace),
        str(tmp_path / "out.sfmr"),
        "stray",
    ]
    with mock_patch("sys.argv", ["sfm"] + args):
        result = CliRunner().invoke(main, args)
    assert result.exit_code != 0
    assert "unexpected extra arguments (stray)" in result.output


def test_embed_patches_subpixel_must_be_a_bool(seoul_bull_workspace):
    """``subpixel`` was a count of passes; a number is refused up front rather
    than read as true."""
    from sfmtool._embed_patches import embed_patches

    recon = SfmrReconstruction.load(seoul_bull_workspace)
    with pytest.raises(ValueError, match="subpixel must be a bool, got 1"):
        embed_patches(recon, [], subpixel=1)


def test_embed_patches_stores_rgb_bitmaps(seoul_bull_workspace):
    """Regression (channel order): the stored ``patch_bitmaps_y_x_rgba`` is RGB,
    not BGR — so the GUI, which uploads channel 0 as red, shows true colours.

    Repaint the workspace images red-dominant on disk (blue heavily suppressed;
    red + green carry the grayscale texture), then drive the pipeline through
    ``ImagePyramidSet.read``, the read ``sfm embed-patches`` makes. Every
    rendered stored bitmap must then carry a much larger red channel (0) than
    blue channel (2). Under the old BGR behaviour the load handed the renderer
    blue in channel 0, so the stored channel 0 held the (suppressed) blue and
    channel 2 held the red — inverting this ratio and FAILING the test.
    """
    import cv2

    from sfmtool._embed_patches import embed_patches
    from sfmtool.flow import matcher_image_to_gray
    from sfmtool.patches import ImagePyramidSet
    from sfmtool.sift import gray_from_rgb

    recon = every_nth_point(
        SfmrReconstruction.load(seoul_bull_workspace), SEOUL_BULL_POINT_STEP
    )
    ws = recon.workspace_dir

    # Repaint each source image: red + green carry the grayscale texture, blue is
    # divided by 6 (kept nonzero so no channel is degenerate for registration, but
    # far below red). cv2.imwrite expects BGR, so write [blue, green, red].
    for name in recon.image_names:
        path = str(Path(ws) / name)
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        assert bgr is not None
        grey = gray_from_rgb(
            np.ascontiguousarray(bgr[..., ::-1]), matcher_image_to_gray()
        )
        gray = np.rint(grey * np.float32(255)).astype(np.uint8)
        repainted = np.zeros_like(bgr)
        repainted[..., 0] = gray // 6  # blue (BGR channel 0)
        repainted[..., 1] = gray  # green
        repainted[..., 2] = gray  # red (BGR channel 2)
        assert cv2.imwrite(path, repainted)

    images = ImagePyramidSet.read(recon)
    out = embed_patches(recon, images, resolution=12, patch_size=10.0)

    bitmaps = np.asarray(out.patch_bitmaps)
    assert out.point_count > 0 and bitmaps.shape[0] == out.point_count
    opaque = bitmaps[..., 3] > 0
    assert opaque.any(), "no opaque texels were rendered"
    red = bitmaps[..., 0][opaque].astype(np.float64)
    blue = bitmaps[..., 2][opaque].astype(np.float64)
    # Red carries the full texture (channel 0); blue was 1/6 of it (channel 2).
    # The ratio is scale-independent, so this locks the channel order robustly:
    # under the old BGR bug it inverts to ~1/6 and fails.
    assert red.mean() > 30.0, f"red channel unexpectedly dark ({red.mean():.1f})"
    assert red.mean() > 2.5 * blue.mean(), (
        f"stored bitmaps look BGR: red(ch0)={red.mean():.1f} "
        f"is not >> blue(ch2)={blue.mean():.1f}"
    )


def test_embed_patches_keeps_a_stored_reference_observation(
    default_embed_patches_run,
):
    """An ``embedded_patches`` input's stored reference observation is the one
    every round aligns the point's views to: where its image is still in the
    output track, the output names the same image as the reference, and its
    keypoint has not moved. A stored reference whose core does not render at
    its keypoint aligns nothing, so the views are aligned to the
    reference-view rule's pick and the output records that; few are."""
    images = default_embed_patches_run.images
    first = default_embed_patches_run.out

    # Point each reference at another observation of its point, so the test
    # does not pass on the pick the first run already made.
    counts = np.asarray(first.observation_counts, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    refs = np.asarray(first.reference_observations, dtype=np.int32).copy()
    moved = (refs >= 0) & (counts >= 3)
    refs[moved] = (refs[moved] + 1) % counts[moved]
    first = first.clone_with_changes(reference_observations=refs)
    timg = np.asarray(first.track_image_indexes)
    kxy = np.asarray(first.keypoints_xy, dtype=np.float32)
    # Points are matched across the two runs by position, so a position two
    # points share (two tracks triangulated to one place) is left out.
    positions = [tuple(p) for p in np.asarray(first.positions)]
    shared = {p for p in positions if positions.count(p) > 1}
    ref_image = {
        positions[p]: (
            int(timg[offsets[p] + refs[p]]),
            kxy[offsets[p] + refs[p]],
        )
        for p in np.flatnonzero(moved)
        if positions[p] not in shared
    }

    second = ep.embed_patches(first, images, resolution=12)

    counts2 = np.asarray(second.observation_counts, dtype=np.int64)
    offsets2 = np.concatenate([[0], np.cumsum(counts2)[:-1]])
    refs2 = np.asarray(second.reference_observations)
    timg2 = np.asarray(second.track_image_indexes)
    kxy2 = np.asarray(second.keypoints_xy, dtype=np.float32)
    checked = replaced = 0
    for p, pos in enumerate(np.asarray(second.positions)):
        hit = ref_image.get(tuple(pos))
        if hit is None:
            continue
        image, keypoint = hit
        track = timg2[offsets2[p] : offsets2[p] + counts2[p]]
        if image not in track.tolist():
            continue
        row = offsets2[p] + refs2[p]
        if refs2[p] < 0 or timg2[row] != image:
            replaced += 1
            continue
        assert np.array_equal(kxy2[row], keypoint), f"point {p}: reference moved"
        checked += 1
    assert 0 < len(ref_image) // 2 <= checked, (checked, len(ref_image))
    assert replaced <= checked // 20, (replaced, checked)


def test_embed_patches_cli_absolute_localizer_gates_forward(
    monkeypatch, seoul_bull_workspace, tmp_path
):
    """`--min-absolute-zncc`, `--max-member-zncc-self-similarity-radius` and
    `--max-zncc-self-similarity-radius` parse and reach `embed_patches` as their
    matching kwargs, and the written file records them in its own `tool_options`
    (the merge would otherwise leave only the upstream operation's options
    there). The conversion is stubbed: this checks the command's own work."""
    captured: dict = {}
    _stub_embed_patches(monkeypatch, captured)
    keys = (
        "min_absolute_zncc",
        "max_member_zncc_self_similarity_radius",
        "max_zncc_self_similarity_radius",
    )

    out = tmp_path / "gates.sfmr"
    args = [
        "embed-patches",
        str(seoul_bull_workspace),
        str(out),
        "--min-absolute-zncc",
        "0.25",
        "--max-member-zncc-self-similarity-radius",
        "0.5",
        "--max-zncc-self-similarity-radius",
        "2.75",
    ]
    with mock_patch("sys.argv", ["sfm"] + args):
        result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert {k: captured.get(k) for k in keys} == {
        "min_absolute_zncc": 0.25,
        "max_member_zncc_self_similarity_radius": 0.5,
        "max_zncc_self_similarity_radius": 2.75,
    }

    reloaded = SfmrReconstruction.load(str(out))
    opts = reloaded.metadata()["tool_options"]
    assert opts["min_absolute_zncc"] == 0.25
    assert opts["max_member_zncc_self_similarity_radius"] == 0.5
    assert opts["max_zncc_self_similarity_radius"] == 2.75
    assert "max_keypoint_uncertainty" not in opts


def test_embed_patches_self_similarity_cull_defaults_to_the_member_gates_bar():
    """The consensus cull's bar defaults to 2.5 on the command line and in
    `embed_patches`, the member gates' bar, and the old flag is gone."""
    import inspect

    command = main.get_command(None, "embed-patches")
    options = {p.name: p for p in command.params}
    assert options["max_zncc_self_similarity_radius"].default == 2.5
    assert "max_keypoint_uncertainty" not in options
    signature = inspect.signature(ep.embed_patches)
    assert signature.parameters["max_zncc_self_similarity_radius"].default == 2.5


def test_embed_patches_localizer_search_defaults_to_exhaustive():
    """The localizer scores every shift of its window by default, on the command
    line, in `embed_patches` and in the binding; the "+"-descent stays a choice."""
    import inspect

    from sfmtool.patches import PatchCloud

    command = main.get_command(None, "embed-patches")
    options = {p.name: p for p in command.params}
    option = options["localize_search_strategy"]
    assert option.default == "exhaustive"
    assert set(option.type.choices) == {"exhaustive", "plus_descent"}
    signature = inspect.signature(ep.embed_patches)
    assert signature.parameters["localize_search_strategy"].default == "exhaustive"
    assert 'search_strategy="exhaustive"' in (
        PatchCloud.localize_keypoints.__text_signature__ or ""
    )


def test_embed_patches_self_similarity_cull_drops_flat_and_edge_points():
    """The early cull drops the points whose round-1 consensus reads over the
    bar (a flat and an edge bitmap at the default), keeps a textured one and one
    with no consensus, and drops nothing at 0 or 3."""
    rng = np.random.default_rng(2)
    r = 12
    bitmaps = np.zeros((4, r, r, 4), np.uint8)
    bitmaps[0, ..., :3] = 128  # flat
    bitmaps[1, ..., :3] = np.where(np.arange(r) < r // 2, 50, 200)[None, :, None]
    bitmaps[2, ..., :3] = rng.integers(0, 256, (r, r, 3))  # texture
    bitmaps[:3, ..., 3] = 255  # row 3: no consensus
    locs = [{"point_index": p} for p in range(4)]

    kept, culled = ep._cull_by_zncc_self_similarity_radius(bitmaps, locs, 2.5)
    assert [loc["point_index"] for loc in kept] == [2, 3]
    assert culled == 2
    for bar in (0.0, 3.0):
        kept, culled = ep._cull_by_zncc_self_similarity_radius(bitmaps, locs, bar)
        assert len(kept) == 4 and culled == 0, bar
